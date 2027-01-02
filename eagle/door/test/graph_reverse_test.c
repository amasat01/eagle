// SPDX-License-Identifier: Apache-2.0
/*
 * eg_graph_reverse on the host.
 *
 *   graph_reverse_test <fixture_graph lib>
 *
 * Gradients of recorded graphs against closed forms: launches (a chain, an in-place overwrite, a plane read by two nodes), copies, sum
 * reduces, transforms and products, in a WHILE too; then every refusal by status and reason.
 */
#include "pair_util.h"

#include "plugin/graph_handoff.h"

#include <math.h>
#include <stdlib.h>

#ifdef EG_TEST_CUDA
#include <cuda_runtime_api.h>
#endif

#define N 7

/* A context, the fixture library, and (on a DEVICE context) the planes the rows made: each row builds host arrays, keeps device
 * planes beside them, and copies the arrays up before a launch and the results down after a reverse. */
struct rig {
    eg_ctx* ctx;
    const char* lib;
    const char* run_lib;     /* the library of the recorded runner's units (fixture_reverse) */
    int device;
    int64_t n_samples;       /* 0: N */
    int n_planes;
    eg_plane* handle[16];    /* the plane given to the door */
    eg_plane* host[16];      /* DEVICE: the wrapper of the host array, else NULL */
};

static eg_plane* host_plane(eg_ctx* ctx, struct tensor* t, int64_t n, double* data) {
    tensor_fill(t, n, data, kDLFloat, 64);
    t->managed.dl_tensor.device.device_type = kDLCPU;
    eg_plane* p = NULL;
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

/* A (rows, N) host plane over @p data. */
struct tensor2 {
    struct DLManagedTensorVersioned managed;
    int64_t shape[2];
};
static eg_plane* host_plane2(eg_ctx* ctx, struct tensor2* t, int64_t rows, double* data) {
    memset(t, 0, sizeof(*t));
    t->shape[0] = rows;
    t->shape[1] = N;
    t->managed.version.major = DLPACK_MAJOR_VERSION;
    t->managed.dl_tensor.data = data;
    t->managed.dl_tensor.device.device_type = kDLCPU;
    t->managed.dl_tensor.ndim = 2;
    t->managed.dl_tensor.dtype.code = kDLFloat;
    t->managed.dl_tensor.dtype.bits = 64;
    t->managed.dl_tensor.dtype.lanes = 1;
    t->managed.dl_tensor.shape = t->shape;
    eg_plane* p = NULL;
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

/* Make the plane of a row over @p data: a host plane, or on a DEVICE context a device plane of the same shape beside the host wrapper. */
static eg_plane* mk_shaped(struct rig* r, eg_plane* host, int ndim, const int64_t* shape) {
    eg_plane* handle = host;
    if (r->device) {
        struct eg_plane_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.kind = EG_MEM_DEVICE;
        d.ndim = ndim;
        d.dtype_code = kDLFloat;
        d.dtype_bits = 64;
        d.shape = shape;
        handle = NULL;
        if (eg_plane_new(r->ctx, &d, &handle) != EG_OK) return NULL;
    }
    r->handle[r->n_planes] = handle;
    r->host[r->n_planes++] = r->device ? host : NULL;
    return handle;
}
static eg_plane* mk(struct rig* r, struct tensor* t, int64_t n, double* data) {
    const int64_t shape[1] = { n };
    return mk_shaped(r, host_plane(r->ctx, t, n, data), 1, shape);
}
static eg_plane* mk2(struct rig* r, struct tensor2* t, int64_t rows, double* data) {
    const int64_t shape[2] = { rows, N };
    return mk_shaped(r, host_plane2(r->ctx, t, rows, data), 2, shape);
}
/* Copy the row's host arrays to its device planes (up) or back (down); a host context shares them. */
static void up(struct rig* r) {
    for (int i = 0; r->device && i < r->n_planes; ++i) eg_copy(r->ctx, r->host[i], r->handle[i]);
}
static void down(struct rig* r) {
    for (int i = 0; r->device && i < r->n_planes; ++i) eg_copy(r->ctx, r->handle[i], r->host[i]);
    if (r->device) eg_sync(r->ctx);
}
static void release(struct rig* r) {
    for (int i = 0; i < r->n_planes; ++i) {
        eg_plane_free(r->ctx, r->handle[i]);
        if (r->host[i] != NULL) eg_plane_free(r->ctx, r->host[i]);
    }
    r->n_planes = 0;
}
/* A check whose name says which context it ran on. */
static void verdict(struct rig* r, int ok, const char* what) {
    char name[600];
    snprintf(name, sizeof(name), "%s%s", r->device ? "on a DEVICE context: " : "", what);
    check(ok, name);
    if (!ok) reason_has(r->ctx, "\x01");    /* the door's last reason, for the row that failed */
}

static eg_unit* load(struct rig* r, const char* name, uint8_t byte) {
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = name;
    memset(ref.digest, byte, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = r->lib;
    d.unit = &ref;
    eg_unit* u = NULL;
    return eg_unit_load(r->ctx, &d, &u) == EG_OK ? u : NULL;
}

/* A plan of @p unit with the planes @p p bound at the slots 0 .. n_planes - 1 (a slot given NULL is skipped). */
static eg_plan* plan_in(struct rig* r, eg_structure structure, eg_unit* unit, int32_t n_slots, eg_plane* const* p, const double* uniform_k) {
    struct eg_plan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.unit = unit;
    d.structure = structure;
    d.policy = EG_REDUCE_COMPENSATED;
    d.n_samples = r->n_samples != 0 ? r->n_samples : N;
    eg_plan* plan = NULL;
    if (eg_plan_new(r->ctx, &d, &plan) != EG_OK) return NULL;
    int32_t slots[4];
    eg_plane* planes[4];
    int32_t k = 0;
    for (int32_t s = 0; s < n_slots; ++s)
        if (p[s] != NULL) {
            slots[k] = s;
            planes[k++] = p[s];
        }
    struct eg_bind_desc b;
    memset(&b, 0, sizeof(b));
    b.struct_size = sizeof(b);
    b.n_planes = k;
    b.plane_slots = slots;
    b.planes = planes;
    const int32_t uslot = 1;
    const eg_value uvalue     = { .r = uniform_k != NULL ? *uniform_k : 0.0 };
    const eg_value_kind ukind = EG_VALUE_REAL;
    if (uniform_k != NULL) {
        b.n_uniforms = 1;
        b.uniform_slots = &uslot;
        b.uniform_kinds  = &ukind;
        b.uniform_values = &uvalue;
    }
    return eg_bind(r->ctx, plan, &b) == EG_OK ? plan : NULL;
}

static eg_plan* plan_with(struct rig* r, eg_unit* unit, int32_t n_slots, eg_plane* const* p, const double* uniform_k) {
    return plan_in(r, r->device ? EG_STRUCTURE_DEVICE : EG_STRUCTURE_HOST_SERIAL, unit, n_slots, p, uniform_k);
}

static int refused(eg_status got, eg_status want, eg_ctx* ctx, const char* part) { return got == want && reason_has(ctx, part); }

static int close_to(const double* got, const double* want, int n) {
    for (int i = 0; i < n; ++i)
        if (fabs(got[i] - want[i]) > 1e-12 * (1.0 + fabs(want[i]))) return 0;
    return 1;
}

/* The values every row starts from. */
static void fill(double* x, double* w, double base) {
    for (int i = 0; i < N; ++i) x[i] = base + 0.3 * i;
    w[0] = 1.7;
}

/* Free the caller's references to @p n planes: the tensors behind them live on the stack of the row. */
static void drop(eg_ctx* ctx, int n, eg_plane* const* p) {
    for (int i = 0; i < n; ++i) eg_plane_free(ctx, p[i]);
}

struct units {
    eg_unit *scale, *scale_vjp, *square, *square_vjp, *mul2, *mul2_vjp, *uscale, *uscale_vjp, *tape_vjp, *open_vjp;
    eg_unit *fan, *fan_vjp, *norm2, *norm2_vjp;
    eg_unit *tick, *scatter_vjp;
    eg_unit *iscale, *iscale_vjp, *scale_vjp_comp, *cscale, *cscale_vjp, *kadd,
        *kadd_vjp;
};

static eg_status end_diff(eg_ctx* ctx, int32_t n, const struct eg_node_vjp* v, eg_graph** g) {
    struct eg_record_end_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = EG_RECORD_DIFF;
    d.n_vjps = n;
    d.vjps = v;
    return eg_record_end(ctx, &d, g);
}

static eg_status reverse(eg_ctx* ctx, eg_graph* g, eg_plane* out, eg_plane* seed, int32_t n_in, eg_plane* const* in, eg_plane* const* grads) {
    struct eg_graph_reverse_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_seeds = out != NULL;
    d.outputs = &out;
    d.seeds = &seed;
    d.n_grads = n_in;
    d.inputs = in;
    d.grads = grads;
    return eg_graph_reverse(ctx, g, &d);
}

/* Record one eg_reduce of @p in into @p out (one column) with @p op. */
static eg_status reduce_op(eg_ctx* ctx, eg_plane* in, eg_plane* out, eg_reduce_op op) {
    struct eg_reduce_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.in = in;
    d.out = out;
    d.op = op;
    d.policy = EG_REDUCE_COMPENSATED;
    return eg_reduce(ctx, &d);
}

/* y = w x, z = y^2 with J = sum z: dJ/dx = 2 w^2 x, dJ/dw = sum 2 w x^2. */
static void chain_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], z[N], w[1], one[N], gx[N], gw[1], wx[N], ww[1];
    struct tensor tx, ty, tz, tw, t1, tgx, tgw;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane* px = mk(r, &tx, N, x);
    eg_plane* py = mk(r, &ty, N, y);
    eg_plane* pz = mk(r, &tz, N, z);
    eg_plane* pw = mk(r, &tw, 1, w);
    eg_plane* p1 = mk(r, &t1, N, one);
    eg_plane* pgx = mk(r, &tgx, N, gx);
    eg_plane* pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { px, pw, py };
    eg_plane* b[] = { py, pz };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    eg_plan* g = plan_with(r, u->square, 2, b, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->square_vjp } };
    eg_graph* graph = NULL;
    up(r);
    int ok = f && g && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && eg_launch(ctx, g, NULL) == EG_OK &&
             end_diff(ctx, 2, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane* in[] = { px, pw };
    eg_plane* gr[] = { pgx, pgw };
    struct eg_graph_reverse_desc other;
    memset(&other, 0, sizeof(other));
    other.struct_size = (uint32_t)sizeof(other) - 8u;
    char text[96];
    snprintf(text, sizeof(text),
        "eg_graph_reverse_desc: size %u, this door's is %zu",
        (unsigned)other.struct_size, sizeof(other));
    int refusals = ok
        && refused(
            eg_graph_reverse(ctx, graph, &other), EG_BAD_REQUEST, ctx, text);
    for (int k = 0; k < 3; ++k) {
        memset(&other, 0, sizeof(other));
        other.struct_size = sizeof(other);
        if (k == 0)
            other.reserved0 = 1;
        if (k == 1)
            other.reserved1 = 1;
        if (k == 2)
            other.reserved2 = 1;
        snprintf(
            text, sizeof(text), "eg_graph_reverse_desc.reserved%d: not 0", k);
        refusals = refusals
            && refused(eg_graph_reverse(ctx, graph, &other), EG_BAD_REQUEST,
                ctx, text);
    }
    verdict(r, refusals,
        "eg_graph_reverse: a desc of another size is refused naming both "
        "sizes, and each non-zero "
        "reserved member naming it");
    ok = ok && reverse(ctx, graph, pz, p1, 2, in, gr) == EG_OK;
    down(r);
    ww[0] = 0.0;
    for (int i = 0; i < N; ++i) {
        wx[i] = 2.0 * w[0] * w[0] * x[i];
        ww[0] += 2.0 * w[0] * x[i] * x[i];
    }
    verdict(r, ok && close_to(gx, wx, N) && close_to(gw, ww, 1), "eg_graph_reverse of y = w x, z = y^2: dJ/dx per sample and dJ/dw (a shared parameter plane) match the closed form");
    struct eg_graph_description desc;
    memset(&desc, 0, sizeof(desc));
    desc.struct_size = sizeof(desc);
    verdict(r, eg_graph_describe(ctx, graph, &desc) == EG_OK && desc.flags == EG_RECORD_DIFF && desc.n_nodes == 2 &&
                   desc.nodes[0].kind == EG_GNODE_LAUNCH && desc.n_levels == 2,
            "eg_graph_describe of a graph ended with EG_RECORD_DIFF: the flag is set, two LAUNCH nodes on two levels");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, g);
    release(r);
}

/* The door counts no generation: after two launches of one graph the reverse is that of the LAST one, the caller's to track (hawk
 * refuses a stale record by name). The same chain as chain_row, launched on x, then on x + 5 after the caller changed it. */
static void relaunch_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], z[N], w[1], one[N], gx[N], gw[1], wx[N], ww[1];
    struct tensor tx, ty, tz, tw, t1, tgx, tgw;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane* px = mk(r, &tx, N, x);
    eg_plane* py = mk(r, &ty, N, y);
    eg_plane* pz = mk(r, &tz, N, z);
    eg_plane* pw = mk(r, &tw, 1, w);
    eg_plane* p1 = mk(r, &t1, N, one);
    eg_plane* pgx = mk(r, &tgx, N, gx);
    eg_plane* pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { px, pw, py };
    eg_plane* b[] = { py, pz };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    eg_plan* g = plan_with(r, u->square, 2, b, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->square_vjp } };
    eg_graph* graph = NULL;
    up(r);
    int ok = f && g && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && eg_launch(ctx, g, NULL) == EG_OK &&
             end_diff(ctx, 2, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    for (int i = 0; i < N; ++i) x[i] += 5.0;
    ok = ok && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane* in[] = { px, pw };
    eg_plane* gr[] = { pgx, pgw };
    ok = ok && reverse(ctx, graph, pz, p1, 2, in, gr) == EG_OK;
    down(r);
    ww[0] = 0.0;
    for (int i = 0; i < N; ++i) {
        wx[i] = 2.0 * w[0] * w[0] * x[i];
        ww[0] += 2.0 * w[0] * x[i] * x[i];
    }
    verdict(r, ok && close_to(gx, wx, N) && close_to(gw, ww, 1), "eg_graph_reverse after two launches of one graph is the reverse of the last launch: no generation is kept at the door");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, g);
    release(r);
}

/* y = w x, then x <- y^2 in place: node 0 reads x, node 1 overwrites it. J = sum x_new = sum y^2. */
static void overwrite_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], w[1], one[N], gx[N], gw[1], wx[N], ww[1];
    struct tensor tx, ty, tw, t1, tgx, tgw;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane* px = mk(r, &tx, N, x);
    eg_plane* py = mk(r, &ty, N, y);
    eg_plane* pw = mk(r, &tw, 1, w);
    eg_plane* p1 = mk(r, &t1, N, one);
    eg_plane* pgx = mk(r, &tgx, N, gx);
    eg_plane* pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { px, pw, py };
    eg_plane* b[] = { py, px };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    eg_plan* g = plan_with(r, u->square, 2, b, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->square_vjp } };
    eg_graph* graph = NULL;
    double x0[N];
    memcpy(x0, x, sizeof(x0));
    up(r);
    int ok = f && g && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && eg_launch(ctx, g, NULL) == EG_OK &&
             end_diff(ctx, 2, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane* in[] = { px, pw };
    eg_plane* gr[] = { pgx, pgw };
    ok = ok && reverse(ctx, graph, px, p1, 2, in, gr) == EG_OK;
    down(r);
    ww[0] = 0.0;
    for (int i = 0; i < N; ++i) {
        wx[i] = 2.0 * w[0] * w[0] * x0[i];
        ww[0] += 2.0 * w[0] * x0[i] * x0[i];
    }
    verdict(r, ok && close_to(gx, wx, N) && close_to(gw, ww, 1), "eg_graph_reverse with the second launch overwriting the plane the first read: the snapshot gives the gradient at the original x");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, g);
    release(r);
}

/* y = w x, z = y x: x is read by both nodes. dJ/dx = 2 w x, dJ/dw = sum x^2. A second launch with other x gives its own gradient. */
static void shared_read_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], z[N], w[1], one[N], gx[N], gw[1], wx[N], ww[1];
    struct tensor tx, ty, tz, tw, t1, tgx, tgw;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane* px = mk(r, &tx, N, x);
    eg_plane* py = mk(r, &ty, N, y);
    eg_plane* pz = mk(r, &tz, N, z);
    eg_plane* pw = mk(r, &tw, 1, w);
    eg_plane* p1 = mk(r, &t1, N, one);
    eg_plane* pgx = mk(r, &tgx, N, gx);
    eg_plane* pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { px, pw, py };
    eg_plane* b[] = { py, px, pz };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    eg_plan* g = plan_with(r, u->mul2, 3, b, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->mul2_vjp } };
    eg_graph* graph = NULL;
    up(r);
    int ok = f && g && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && eg_launch(ctx, g, NULL) == EG_OK &&
             end_diff(ctx, 2, vjps, &graph) == EG_OK;
    eg_plane* in[] = { px, pw };
    eg_plane* gr[] = { pgx, pgw };
    for (int round = 0; round < 2; ++round) {
        fill(x, w, round == 0 ? 0.5 : 1.25);
        up(r);
        ok = ok && eg_graph_launch(ctx, graph) == EG_OK && reverse(ctx, graph, pz, p1, 2, in, gr) == EG_OK;
        down(r);
        ww[0] = 0.0;
        for (int i = 0; i < N; ++i) {
            wx[i] = 2.0 * w[0] * x[i];
            ww[0] += x[i] * x[i];
        }
        verdict(r, ok && close_to(gx, wx, N) && close_to(gw, ww, 1),
              round == 0 ? "eg_graph_reverse of a plane read by two nodes: the two adjoints are summed"
                         : "a second eg_graph_launch with other inputs, then eg_graph_reverse: the gradient of the second launch");
    }
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, g);
    release(r);
}

/* A seed of N elements at stride 2 in memory of the row's side. A seed is read in memory order, so the call takes contiguous ones alone. */
static void strided_seed_row(struct rig* r, eg_graph* graph, eg_plane* out, eg_plane* const* in, eg_plane* const* grads) {
    double wide[2 * N] = { 0.0 };
    const int64_t shape[1] = { 2 * N };
    int64_t stride = 2;
    struct tensor tw, ts;
    eg_plane* backing = mk(r, &tw, shape[0], wide);
    struct DLManagedTensorVersioned* memory = NULL;
    eg_plane* seed = NULL;
    int ok = backing != NULL && eg_plane_dlpack(r->ctx, backing, &memory) == EG_OK;
    if (ok) {
        tensor_fill(&ts, N, memory->dl_tensor.data, kDLFloat, 64);
        ts.managed.dl_tensor.device = memory->dl_tensor.device;
        ts.managed.dl_tensor.strides = &stride;
        ok = eg_plane_wrap(r->ctx, &ts.managed, &seed) == EG_OK;
    }
    verdict(r, ok && refused(reverse(r->ctx, graph, out, seed, 1, in, grads), EG_BAD_REQUEST, r->ctx, "seeds[0]: the plane is not contiguous"),
            "eg_graph_reverse with a strided seed: refused BAD_REQUEST by name");
    eg_plane_free(r->ctx, seed);
    if (memory != NULL) memory->deleter(memory);
}

/* v = fan(x) = (x, 2x, 3x), o = |v|^2, J = sum o: dJ/dx = 28 x. With @p overwrite, a third launch rewrites v from z = 5x after
 * the norm read it, so the norm's vjp needs the snapshot of v. */
static void vector_row(struct rig* r, const struct units* u, int overwrite) {
    eg_ctx* ctx = r->ctx;
    double x[N], z[N], o[N], v[3 * N], one[N], gx[N], want[N];
    struct tensor tx, tz, to, t1, tgx;
    struct tensor2 tv;
    fill(x, o, 0.5);
    for (int i = 0; i < N; ++i) {
        one[i] = 1.0;
        z[i] = 5.0 * x[i];
    }
    eg_plane* px = mk(r, &tx, N, x);
    eg_plane* pz = mk(r, &tz, N, z);
    eg_plane* po = mk(r, &to, N, o);
    eg_plane* p1 = mk(r, &t1, N, one);
    eg_plane* pgx = mk(r, &tgx, N, gx);
    eg_plane* pv = mk2(r, &tv, 3, v);
    eg_plane* a[] = { px, pv };
    eg_plane* b[] = { pv, po };
    eg_plane* c[] = { pz, pv };
    eg_plan* f = plan_with(r, u->fan, 2, a, NULL);
    eg_plan* g = plan_with(r, u->norm2, 2, b, NULL);
    eg_plan* h = overwrite ? plan_with(r, u->fan, 2, c, NULL) : NULL;
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->fan_vjp },
              { sizeof(struct eg_node_vjp), 1, u->norm2_vjp } };
    eg_graph* graph = NULL;
    up(r);
    int ok = f && g && (h || !overwrite) && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && eg_launch(ctx, g, NULL) == EG_OK &&
             (!overwrite || eg_launch(ctx, h, NULL) == EG_OK) && end_diff(ctx, 2, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane* in[] = { px };
    eg_plane* gr[] = { pgx };
    ok = ok && reverse(ctx, graph, po, p1, 1, in, gr) == EG_OK;
    down(r);
    for (int i = 0; i < N; ++i) want[i] = 28.0 * x[i];
    verdict(r, ok && close_to(gx, want, N),
          overwrite ? "eg_graph_reverse through a width-3 vector plane that a later launch overwrites: the snapshot keeps the plane's shape and the gradient is right"
                    : "eg_graph_reverse through a width-3 vector plane between two launches: dJ/dx matches the closed form");
    if (!overwrite) strided_seed_row(r, graph, po, in, gr);
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, g);
    if (h) eg_plan_free(ctx, h);
    release(r);
}

static void refusal_rows(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], z[N], w[1], one[N], gx[N];
    struct tensor tx, ty, tz, tw, t1, tgx;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane* px = host_plane(ctx, &tx, N, x);
    eg_plane* py = host_plane(ctx, &ty, N, y);
    eg_plane* pz = host_plane(ctx, &tz, N, z);
    eg_plane* pw = host_plane(ctx, &tw, 1, w);
    eg_plane* p1 = host_plane(ctx, &t1, N, one);
    eg_plane* pgx = host_plane(ctx, &tgx, N, gx);
    eg_plane* a[] = { px, pw, py };
    eg_plane* b[] = { py, pz };
    eg_plane* in[] = { px };
    eg_plane* gr[] = { pgx };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    eg_plan* g = plan_with(r, u->square, 2, b, NULL);
    const struct eg_node_vjp both[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->square_vjp } };
    eg_graph *plain = NULL, *graph = NULL;

    int ok = f && g && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && eg_record_end(ctx, NULL, &plain) == EG_OK &&
             eg_graph_launch(ctx, plain) == EG_OK;
    check(ok && refused(reverse(ctx, plain, pz, p1, 1, in, gr), EG_BAD_REQUEST, ctx, "not ended with EG_RECORD_DIFF"),
          "eg_graph_reverse of a graph ended with no description: refused BAD_REQUEST by name");

    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && eg_launch(ctx, g, NULL) == EG_OK && end_diff(ctx, 2, both, &graph) == EG_OK;
    check(ok && refused(reverse(ctx, graph, pz, p1, 1, in, gr), EG_BAD_REQUEST, ctx, "never launched"),
          "eg_graph_reverse of a graph never launched: refused BAD_REQUEST by name");
    ok = eg_graph_launch(ctx, graph) == EG_OK;
    check(ok && eg_record_begin(ctx) == EG_OK &&
              refused(reverse(ctx, graph, pz, p1, 1, in, gr), EG_BAD_REQUEST, ctx, "while recording"),
          "eg_graph_reverse while recording: refused BAD_REQUEST by name");
    eg_graph* open = NULL;
    eg_record_end(ctx, NULL, &open);
    eg_graph_free(ctx, open);

    eg_graph* none = NULL;
    const struct eg_node_vjp unseen[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->square_vjp },
              { sizeof(struct eg_node_vjp), 2, u->square_vjp } };
    const struct eg_node_vjp twice[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 0, u->scale_vjp } },
        wrong[] = { { sizeof(struct eg_node_vjp), 0, u->square_vjp } };
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && eg_launch(ctx, g, NULL) == EG_OK;
    check(ok && refused(end_diff(ctx, 3, unseen, &none), EG_BAD_REQUEST, ctx, "out of range") && none == NULL &&
              refused(end_diff(ctx, 2, twice, &none), EG_BAD_REQUEST, ctx, "given twice") &&
              refused(end_diff(ctx, 1, wrong, &none), EG_BAD_REQUEST, ctx, "not a derived unit"),
          "eg_record_end with a launch ordinal out of range, given twice, or a vjp of another unit: refused BAD_REQUEST by name, the recording stays open");
    const struct eg_node_vjp tape[]
        = { { sizeof(struct eg_node_vjp), 0, u->tape_vjp } },
        open_slot[] = { { sizeof(struct eg_node_vjp), 0, u->open_vjp } };
    check(refused(end_diff(ctx, 1, tape, &none), EG_BAD_REQUEST, ctx, "no tape slot") &&
              refused(end_diff(ctx, 1, open_slot, &none), EG_BAD_REQUEST, ctx, "has no link"),
          "eg_record_end with a vjp that links a tape row, or leaves a slot unlinked: refused BAD_REQUEST by name");
    const struct eg_node_vjp one_vjp[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* partial = NULL;
    ok = end_diff(ctx, 1, one_vjp, &partial) == EG_OK && eg_graph_launch(ctx, partial) == EG_OK;
    check(ok && refused(reverse(ctx, partial, pz, p1, 1, in, gr), EG_BAD_REQUEST, ctx, "has no vjp"),
          "eg_graph_reverse through a launch with no vjp: refused BAD_REQUEST by name");
    check(ok && refused(reverse(ctx, partial, px, p1, 1, in, gr), EG_BAD_REQUEST, ctx, "not written by the graph"),
          "eg_graph_reverse seeding a plane the graph does not write: refused BAD_REQUEST by name");

    ok = eg_graph_launch(ctx, partial) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK;
    check(ok && refused(reverse(ctx, partial, py, p1, 1, in, gr), EG_BAD_REQUEST, ctx, "launched outside the graph"),
          "eg_graph_reverse after a plan of the graph was launched outside it: refused BAD_REQUEST by name");
    ok = eg_graph_launch(ctx, partial) == EG_OK;
    struct eg_bind_desc rebind;
    memset(&rebind, 0, sizeof(rebind));
    rebind.struct_size = sizeof(rebind);
    const int32_t slot_x = 0;
    rebind.n_planes = 1;
    rebind.plane_slots = &slot_x;
    rebind.planes = &px;
    check(ok && eg_bind(ctx, f, &rebind) == EG_OK && refused(reverse(ctx, partial, py, p1, 1, in, gr), EG_BAD_REQUEST, ctx, "rebound") &&
              refused(eg_graph_launch(ctx, partial), EG_BAD_REQUEST, ctx, "rebound"),
          "eg_graph_reverse and eg_graph_launch of a graph whose plan was rebound: refused BAD_REQUEST by name");
    eg_graph_free(ctx, partial);

    eg_graph_free(ctx, plain);
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, g);
    eg_plane* all[] = { px, py, pz, pw, p1, pgx };
    drop(ctx, 6, all);
}

/* A tape plan a DEVICE recording refuses leaves the recording open, as a host
 * one does (refusal_rows): y = w x and z = y^2 are recorded, then v = w y after
 * the refusal, and the plain end replays all three. */
static void device_refusal_rows(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], z[N], v[N], w[1], want_z[N], want_v[N];
    struct tensor tx, ty, tz, tv, tw;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) {
        y[i] = z[i] = v[i] = 0.0;
        want_z[i]          = (1.7 * x[i]) * (1.7 * x[i]);
        want_v[i]          = 1.7 * (1.7 * x[i]);
    }
    eg_plane* px = mk(r, &tx, N, x);
    eg_plane* py = mk(r, &ty, N, y);
    eg_plane* pz = mk(r, &tz, N, z);
    eg_plane* pv = mk(r, &tv, N, v);
    eg_plane* pw = mk(r, &tw, 1, w);
    up(r);
    eg_plane* a[] = { px, pw, py };
    eg_plane* b[] = { py, pz };
    eg_plane* c[]                    = { py, pw, pv };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    eg_plan* g = plan_with(r, u->square, 2, b, NULL);
    eg_plan* h                       = plan_with(r, u->scale, 3, c, NULL);
    const struct eg_node_vjp wrong[]
        = { { sizeof(struct eg_node_vjp), 0, u->square_vjp } };
    eg_graph *none = NULL, *plain = NULL;

    int ok = f && g && h && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, f, NULL) == EG_OK && eg_launch(ctx, g, NULL) == EG_OK;
    ok = ok
        && refused(end_diff(ctx, 1, wrong, &none), EG_BAD_REQUEST, ctx,
            "not a derived unit")
        && none == NULL && eg_launch(ctx, h, NULL) == EG_OK
        && eg_record_end(ctx, NULL, &plain) == EG_OK
        && eg_graph_launch(ctx, plain) == EG_OK;
    down(r);
    verdict(r, ok && close_to(z, want_z, N) && close_to(v, want_v, N),
        "eg_record_end with a vjp of another unit: refused BAD_REQUEST by "
        "name, the recording stays open: one more launch is recorded and the "
        "plain end replays all three");
    if (plain)
        eg_graph_free(ctx, plain);
    plain = NULL;
    ok    = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK
        && refused(end_diff(ctx, 1, wrong, &none), EG_BAD_REQUEST, ctx,
            "not a derived unit")
        && eg_record_abort(ctx) == EG_OK && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, f, NULL) == EG_OK
        && eg_record_end(ctx, NULL, &plain) == EG_OK;
    verdict(r, ok,
        "eg_record_abort after the refused device tape plan discards the "
        "recording, and a new one records and ends");
    if (plain)
        eg_graph_free(ctx, plain);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, g);
    eg_plan_free(ctx, h);
    release(r);
}

/* ---- slice 2: forks, conditionals and loops (host) ---------------------------------------------------------------------- */

/* A one-dimensional plane of @p bits wide elements of type @p code over @p data: a host plane, or on a DEVICE context a device plane beside the host wrapper. */
static eg_plane* mk_typed(struct rig* r, struct tensor* t, int64_t n, void* data, uint8_t code, uint8_t bits) {
    tensor_fill(t, n, data, code, bits);
    t->managed.dl_tensor.device.device_type = kDLCPU;
    eg_plane* host = NULL;
    if (eg_plane_wrap(r->ctx, &t->managed, &host) != EG_OK) return NULL;
    eg_plane* handle = host;
    if (r->device) {                            /* the test cell of a device recording is a device plane, copied up like the others */
        const int64_t shape[1] = { n };
        struct eg_plane_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.kind = EG_MEM_DEVICE;
        d.ndim = 1;
        d.dtype_code = code;
        d.dtype_bits = bits;
        d.shape = shape;
        handle = NULL;
        if (eg_plane_new(r->ctx, &d, &handle) != EG_OK) return NULL;
    }
    r->handle[r->n_planes] = handle;            /* released with the row, before its tensor goes out of scope */
    r->host[r->n_planes++] = r->device ? host : NULL;
    return handle;
}
static eg_plane* mk_i32(struct rig* r, struct tensor* t, int64_t n, int32_t* data) { return mk_typed(r, t, n, data, kDLInt, 32); }

static eg_status cond_open(eg_ctx* ctx, eg_cond_kind kind, uint32_t flags, eg_plane* cell, int64_t index, int64_t max_iters) {
    struct eg_cond_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = kind;
    d.flags = flags;
    d.cell = cell;
    d.cell_index = index;
    d.max_iters = max_iters;
    return eg_record_cond_begin(ctx, &d);
}

/* y1 = w1 x and y2 = w2 x in two branches, z = y1 y2: dJ/dx = 2 w1 w2 x from both paths. */
static void fork_reverse_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y1[N], y2[N], z[N], w1[1] = { 1.7 }, w2[1] = { -0.6 }, one[N], gx[N], want[N];
    struct tensor tx, t1, t2, tz, tw1, tw2, tone, tgx;
    fill(x, w1, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane *px = mk(r, &tx, N, x), *py1 = mk(r, &t1, N, y1), *py2 = mk(r, &t2, N, y2), *pz = mk(r, &tz, N, z);
    eg_plane *pw1 = mk(r, &tw1, 1, w1), *pw2 = mk(r, &tw2, 1, w2), *p1 = mk(r, &tone, N, one), *pgx = mk(r, &tgx, N, gx);
    eg_plane *a1[] = { px, pw1, py1 }, *a2[] = { px, pw2, py2 }, *b[] = { py1, py2, pz };
    eg_plan *f1 = plan_with(r, u->scale, 3, a1, NULL), *f2 = plan_with(r, u->scale, 3, a2, NULL), *m = plan_with(r, u->mul2, 3, b, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 2, u->mul2_vjp } };
    eg_graph* g = NULL;
    up(r);
    int ok = f1 && f2 && m && eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK &&
             eg_record_fork_branch(ctx) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK && eg_record_fork_end(ctx) == EG_OK &&
             eg_launch(ctx, m, NULL) == EG_OK && end_diff(ctx, 3, vjps, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK;
    eg_plane* in[] = { px };
    eg_plane* gr[] = { pgx };
    ok = ok && reverse(ctx, g, pz, p1, 1, in, gr) == EG_OK;
    down(r);
    for (int i = 0; i < N; ++i) want[i] = 2.0 * w1[0] * w2[0] * x[i];
    verdict(r, ok && close_to(gx, want, N), "a fork of two branches y1 = w1 x, y2 = w2 x then z = y1 y2: dJ/dx = 2 w1 w2 x, the sum of both paths");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    eg_plan_free(ctx, m);
    release(r);
}

/* y = w1 x always, then under a test on sample 2 of a flag array y = w2 x2 (IF), or either one (IF_ELSE): the gradient follows the arm
 * that ran, whatever the flag is when the reverse starts. */
static void if_row(struct rig* r, const struct units* u, eg_cond_kind kind, int negate, int rewrite_before_reverse) {
    eg_ctx* ctx = r->ctx;
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    if (kind == EG_COND_IF_ELSE && eg_ctx_info(ctx, &info) == EG_OK && (info.capabilities & EG_CAP_COND_IF_ELSE) == 0) {
        verdict(r, 1, "an IF_ELSE row skipped: the context has no EG_CAP_COND_IF_ELSE (the driver has no conditional arms)");
        return;
    }
    double x[N], x2[N], y[N], w1[1] = { 1.7 }, w2[1] = { -0.6 }, one[N], gx[N], gx2[N], want[N], want2[N];
    int32_t flags[4] = { 7, 7, 0, 7 };
    struct tensor tx, tx2, ty, tw1, tw2, tone, tgx, tgx2, tf;
    fill(x, w1, 0.5);
    fill(x2, w1, -1.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane *px = mk(r, &tx, N, x), *px2 = mk(r, &tx2, N, x2), *py = mk(r, &ty, N, y), *pw1 = mk(r, &tw1, 1, w1), *pw2 = mk(r, &tw2, 1, w2);
    eg_plane *p1 = mk(r, &tone, N, one), *pgx = mk(r, &tgx, N, gx), *pgx2 = mk(r, &tgx2, N, gx2), *pf = mk_i32(r, &tf, 4, flags);
    eg_plane *a1[] = { px, pw1, py }, *a2[] = { px2, pw2, py };
    eg_plan *f1 = plan_with(r, u->scale, 3, a1, NULL), *f2 = plan_with(r, u->scale, 3, a2, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->scale_vjp } };
    const uint32_t flag = negate ? EG_COND_NEGATE : 0;
    eg_graph* g = NULL;
    up(r);
    int ok = f1 && f2 && pf && eg_record_begin(ctx) == EG_OK;
    if (kind == EG_COND_IF) {
        ok = ok && eg_launch(ctx, f1, NULL) == EG_OK && cond_open(ctx, kind, flag, pf, 2, 0) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK;
    } else {
        ok = ok && cond_open(ctx, kind, flag, pf, 2, 0) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK && eg_record_cond_arm(ctx) == EG_OK &&
             eg_launch(ctx, f2, NULL) == EG_OK;
    }
    ok = ok && eg_record_cond_end(ctx) == EG_OK && end_diff(ctx, 2, vjps, &g) == EG_OK;
    eg_plane* in[] = { px, px2 };
    eg_plane* gr[] = { pgx, pgx2 };
    for (int sample = 1; ok && sample >= 0; --sample) {
        flags[2] = sample;
        up(r);
        ok = eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
        if (rewrite_before_reverse) {
            flags[2] = sample ? 0 : 1;
            up(r);
            eg_sync(ctx);
        }
        ok = ok && reverse(ctx, g, py, p1, 2, in, gr) == EG_OK;
        down(r);
        const int truth = (sample != 0) != (negate != 0);
        const int second = kind == EG_COND_IF ? truth : !truth;     /* the arm of f2 ran */
        const int first = kind == EG_COND_IF ? 1 : !second;          /* f1 ran: always for IF, else the other arm */
        const int overwritten = kind == EG_COND_IF && second;        /* f2 replaced what f1 wrote */
        for (int i = 0; i < N; ++i) {
            want[i] = first && !overwritten ? w1[0] : 0.0;
            want2[i] = second ? w2[0] : 0.0;
        }
        ok = ok && close_to(gx, want, N) && close_to(gx2, want2, N);
    }
    char what[200];
    snprintf(what, sizeof(what), "%s%s, flag sample 2 %s: the gradient follows the arm that ran, sample 1 and 0",
             kind == EG_COND_IF ? "an IF" : "an IF_ELSE", negate ? " negated" : "", rewrite_before_reverse ? "rewritten after the replay" : "set for the replay");
    verdict(r, ok, what);
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    release(r);
}

static eg_status reverse_with(eg_ctx* ctx, eg_graph* g, eg_plane* out, eg_plane* seed, int32_t n_in, eg_plane* const* in, eg_plane* const* grads,
                              uint32_t flags, uint8_t* bitwise, int32_t* passes);

/* x <- a x per pass (t = a x, x = 1 t), a counter plane ticking down: the loop stops at zero or at its cap. With @p guarded the two
 * launches sit in an IF on sample 2 of a flag array, inside the loop. */
static void while_row(struct rig* r, const struct units* u, int32_t start, int guarded, int sample, int cap, eg_unit* vjp0) {
    eg_ctx* ctx = r->ctx;
    double x[N], x0[N], t[N], a[1] = { 0.9 }, one1[1] = { 1.0 }, seed[N], gx[N], ga[1], want[N], want_a = 0.0;
    int32_t c[N], flags[4] = { 7, 7, 7, 7 };
    struct tensor tx, tt, ta, to, ts, tgx, tga, tc, tf;
    fill(x, a, 0.5);
    for (int i = 0; i < N; ++i) {
        x0[i] = x[i];
        seed[i] = 1.0;
    }
    a[0] = 0.9;
    eg_plane *px = mk(r, &tx, N, x), *pt = mk(r, &tt, N, t), *pa = mk(r, &ta, 1, a), *po = mk(r, &to, 1, one1), *ps = mk(r, &ts, N, seed);
    eg_plane *pgx = mk(r, &tgx, N, gx), *pga = mk(r, &tga, 1, ga), *pc = mk_i32(r, &tc, N, c), *pf = mk_i32(r, &tf, 4, flags);
    eg_plane *a1[] = { px, pa, pt }, *a2[] = { pt, po, px }, *a3[] = { pc };
    eg_plan *f1 = plan_with(r, u->scale, 3, a1, NULL), *f2 = plan_with(r, u->scale, 3, a2, NULL), *tk = plan_with(r, u->tick, 1, a3, NULL);
    const struct eg_node_vjp vjps[] = { { sizeof(struct eg_node_vjp), 0, vjp0 },
        { sizeof(struct eg_node_vjp), 1, u->scale_vjp } };
    eg_graph* g = NULL;
    up(r);
    int ok = f1 && f2 && tk && pf && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, cap) == EG_OK;
    if (guarded) ok = ok && cond_open(ctx, EG_COND_IF, 0, pf, 2, 0) == EG_OK;
    ok = ok && eg_launch(ctx, f1, NULL) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK;
    if (guarded) ok = ok && eg_record_cond_end(ctx) == EG_OK;
    ok = ok && eg_launch(ctx, tk, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK && end_diff(ctx, 2, vjps, &g) == EG_OK;
    for (int i = 0; i < N; ++i) c[i] = start;
    flags[2] = sample;
    up(r);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK;
    const int passes = start > cap ? cap : start;
    const int ran = guarded && sample == 0 ? 0 : passes;     /* passes that multiplied */
    eg_plane* in[] = { px, pa };
    eg_plane* gr[] = { pgx, pga };
    uint8_t bitwise[2] = { 9, 9 };
    ok = ok && reverse_with(ctx, g, px, ps, 2, in, gr, 0, bitwise, NULL) == EG_OK && bitwise[0] == (vjp0 == u->scale_vjp) && bitwise[1] == (vjp0 == u->scale_vjp);
    down(r);
    for (int i = 0; i < N; ++i) {
        want[i] = pow(a[0], ran);
        want_a += ran * pow(a[0], ran - 1) * x0[i];
    }
    ok = ok && fabs(x[0] - pow(a[0], ran) * x0[0]) < 1e-12 && close_to(gx, want, N) && close_to(ga, &want_a, 1);
    char what[200];
    snprintf(what, sizeof(what), "a WHILE with cap %d whose counter starts at %d%s%s%s: %d pass(es), dJ/dx0 = a^%d, dJ/da the closed form", cap, (int)start,
             vjp0 == u->scale_vjp ? "" : ", a scatter-add vjp (bitwise 0)",
             guarded ? ", an IF around the body, sample " : "", guarded ? (sample ? "set" : "clear") : "", ran, ran);
    verdict(r, ok, what);
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    eg_plan_free(ctx, tk);
    release(r);
}

/* The WHILE of cap 40 (windows of 16, stopping after 37 passes) against the same 37 passes written out as 74 launches: the window gives
 * the unrolled chain's gradients bit for bit. */
static void window_chain_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    enum { PASSES = 37, CAP = 40 };
    double x0[N], x[N], t[N], a[1] = { 0.9 }, one1[1] = { 1.0 }, seed[N], gx[2][N], ga[2][1];
    int32_t c[N];
    struct tensor tx, tt, ta, to, ts, tgx, tga, tc;
    fill(x, a, 0.5);
    a[0] = 0.9;
    for (int i = 0; i < N; ++i) {
        x0[i] = x[i];
        seed[i] = 1.0;
    }
    eg_plane *px = mk(r, &tx, N, x), *pt = mk(r, &tt, N, t), *pa = mk(r, &ta, 1, a), *po = mk(r, &to, 1, one1), *ps = mk(r, &ts, N, seed);
    eg_plane *pgx = mk(r, &tgx, N, gx[0]), *pga = mk(r, &tga, 1, ga[0]), *pc = mk_i32(r, &tc, N, c);
    eg_plane *a1[] = { px, pa, pt }, *a2[] = { pt, po, px }, *a3[] = { pc };
    eg_plan *f1 = plan_with(r, u->scale, 3, a1, NULL), *f2 = plan_with(r, u->scale, 3, a2, NULL), *tk = plan_with(r, u->tick, 1, a3, NULL);
    struct eg_node_vjp vjps[2 * PASSES];
    for (int i = 0; i < 2 * PASSES; ++i) {
        vjps[i].struct_size = sizeof(struct eg_node_vjp);
        vjps[i].launch = i;
        vjps[i].vjp = u->scale_vjp;
    }
    eg_graph *loop = NULL, *chain = NULL;
    int ok = f1 && f2 && tk && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, CAP) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK &&
             eg_launch(ctx, f2, NULL) == EG_OK && eg_launch(ctx, tk, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK && end_diff(ctx, 2, vjps, &loop) == EG_OK;
    if (!ok) printf("      stage: the loop recording\n");
    ok = ok && eg_record_begin(ctx) == EG_OK;
    for (int k = 0; ok && k < PASSES; ++k) ok = eg_launch(ctx, f1, NULL) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK;
    if (!ok) printf("      stage: the chain launches\n");
    ok = ok && end_diff(ctx, 2 * PASSES, vjps, &chain) == EG_OK;
    if (!ok) printf("      stage: the chain end\n");
    eg_plane* in[] = { px, pa };
    for (int which = 0; ok && which < 2; ++which) {
        eg_graph* g = which ? chain : loop;
        for (int i = 0; i < N; ++i) {
            x[i] = x0[i];
            c[i] = PASSES;
        }
        up(r);
        ok = eg_graph_launch(ctx, g) == EG_OK;
        eg_plane* gr[] = { which ? NULL : pgx, pga };
        double* gxw = gx[which];
        struct tensor tgx2, tga2;
        eg_plane* qgx = mk(r, &tgx2, N, gxw);
        eg_plane* qga = mk(r, &tga2, 1, ga[which]);
        gr[0] = qgx;
        gr[1] = qga;
        if (!ok) printf("      stage: launch of graph %d\n", which);
        eg_status rs = ok && qgx && qga ? reverse(ctx, g, px, ps, 2, in, gr) : EG_BAD_REQUEST;
        if (ok && rs != EG_OK) {
            char buf[400];
            size_t len = 0;
            eg_error(ctx, buf, sizeof(buf), &len);
            printf("      reverse of graph %d: status %d, %s\n", which, (int)rs, buf);
        }
        ok = ok && rs == EG_OK;
        down(r);
    }
    verdict(r, ok && memcmp(gx[0], gx[1], sizeof(gx[0])) == 0 && memcmp(ga[0], ga[1], sizeof(ga[0])) == 0 && fabs(gx[0][0] - pow(a[0], PASSES)) < 1e-12,
            "a WHILE of cap 40 (windows of 16) over 37 passes gives bit for bit the gradients of the same 37 passes written out as launches");
    eg_graph_free(ctx, loop);
    eg_graph_free(ctx, chain);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    eg_plan_free(ctx, tk);
    release(r);
}

/* y = w x reads x before a WHILE (cap 40, 37 passes) overwrites it: the gradient of y needs x as it was, the checkpoint at loop entry. */
static void window_reader_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], x0[N], t[N], y[N], w[1] = { 1.7 }, a[1] = { 0.9 }, one1[1] = { 1.0 }, seed[N], gx[N], gw[1], want_w = 0.0;
    int32_t c[N];
    struct tensor tx, tt, ty, tw, ta, to, ts, tgx, tgw, tc;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) {
        x0[i] = x[i];
        seed[i] = 1.0;
        want_w += x0[i];
        c[i] = 37;
    }
    eg_plane *px = mk(r, &tx, N, x), *pt = mk(r, &tt, N, t), *py = mk(r, &ty, N, y), *pw = mk(r, &tw, 1, w), *pa = mk(r, &ta, 1, a);
    eg_plane *po = mk(r, &to, 1, one1), *ps = mk(r, &ts, N, seed), *pgx = mk(r, &tgx, N, gx), *pgw = mk(r, &tgw, 1, gw), *pc = mk_i32(r, &tc, N, c);
    eg_plane *a0[] = { px, pw, py }, *a1[] = { px, pa, pt }, *a2[] = { pt, po, px }, *a3[] = { pc };
    eg_plan *f0 = plan_with(r, u->scale, 3, a0, NULL), *f1 = plan_with(r, u->scale, 3, a1, NULL), *f2 = plan_with(r, u->scale, 3, a2, NULL);
    eg_plan* tk = plan_with(r, u->tick, 1, a3, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 2, u->scale_vjp } };
    eg_graph* g = NULL;
    int ok = f0 && f1 && f2 && tk && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f0, NULL) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, 40) == EG_OK &&
             eg_launch(ctx, f1, NULL) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK && eg_launch(ctx, tk, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
             end_diff(ctx, 3, vjps, &g) == EG_OK && (up(r), eg_graph_launch(ctx, g)) == EG_OK;
    eg_plane* in[] = { px, pw };
    eg_plane* gr[] = { pgx, pgw };
    ok = ok && reverse(ctx, g, py, ps, 2, in, gr) == EG_OK;
    down(r);
    double want[N];
    for (int i = 0; i < N; ++i) want[i] = w[0];
    verdict(r, ok && close_to(gx, want, N) && close_to(gw, &want_w, 1) && fabs(x[0] - pow(a[0], 37) * x0[0]) < 1e-12,
            "a launch before a WHILE reads a plane the loop overwrites: its gradient uses the plane as it was at loop entry (dJ/dw = sum x0)");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, f0);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    eg_plan_free(ctx, tk);
    release(r);
}

/* Under a test on sample 2, a fork of y1 = w1 x and y2 = w2 x, then z = y1 y2 (y1, y2 preset): the fork's gradient flows when the arm ran. */
static void fork_in_arm_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y1[N], y2[N], z[N], w1[1] = { 1.7 }, w2[1] = { -0.6 }, one[N], gx[N], want[N];
    int32_t flags[4] = { 7, 7, 0, 7 };
    struct tensor tx, t1, t2, tz, tw1, tw2, tone, tgx, tf;
    fill(x, w1, 0.5);
    for (int i = 0; i < N; ++i) {
        one[i] = 1.0;
        y1[i] = 2.0;
        y2[i] = 3.0;
    }
    eg_plane *px = mk(r, &tx, N, x), *py1 = mk(r, &t1, N, y1), *py2 = mk(r, &t2, N, y2), *pz = mk(r, &tz, N, z), *pw1 = mk(r, &tw1, 1, w1);
    eg_plane *pw2 = mk(r, &tw2, 1, w2), *p1 = mk(r, &tone, N, one), *pgx = mk(r, &tgx, N, gx), *pf = mk_i32(r, &tf, 4, flags);
    eg_plane *a1[] = { px, pw1, py1 }, *a2[] = { px, pw2, py2 }, *b[] = { py1, py2, pz };
    eg_plan *f1 = plan_with(r, u->scale, 3, a1, NULL), *f2 = plan_with(r, u->scale, 3, a2, NULL), *m = plan_with(r, u->mul2, 3, b, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 2, u->mul2_vjp } };
    eg_graph* g = NULL;
    up(r);
    int ok = f1 && f2 && m && pf && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_IF, 0, pf, 2, 0) == EG_OK &&
             eg_record_fork_begin(ctx) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK && eg_record_fork_branch(ctx) == EG_OK &&
             eg_launch(ctx, f2, NULL) == EG_OK && eg_record_fork_end(ctx) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
             eg_launch(ctx, m, NULL) == EG_OK && end_diff(ctx, 3, vjps, &g) == EG_OK;
    eg_plane* in[] = { px };
    eg_plane* gr[] = { pgx };
    for (int sample = 1; ok && sample >= 0; --sample) {
        flags[2] = sample;
        up(r);
        ok = eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, pz, p1, 1, in, gr) == EG_OK;
        down(r);
        for (int i = 0; i < N; ++i) want[i] = sample ? 2.0 * w1[0] * w2[0] * x[i] : 0.0;
        ok = ok && close_to(gx, want, N);
    }
    verdict(r, ok, "a fork inside an IF arm: dJ/dx = 2 w1 w2 x when the arm ran, 0 when it did not (y1, y2 keep their preset values)");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    eg_plan_free(ctx, m);
    release(r);
}

/* A WHILE with no cap has no bound for the tape. */
static void while_refusal_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], t[N], a[1] = { 0.9 };
    int32_t c[N];
    struct tensor tx, tt, ta, tc;
    fill(x, a, 0.5);
    for (int i = 0; i < N; ++i) c[i] = 1;
    eg_plane *px = mk(r, &tx, N, x), *pt = mk(r, &tt, N, t), *pa = mk(r, &ta, 1, a), *pc = mk_i32(r, &tc, N, c);
    eg_plane* a1[] = { px, pa, pt };
    eg_plan* f1 = plan_with(r, u->scale, 3, a1, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph *g = NULL, *plain = NULL;
    int ok = f1 && pc && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, 0) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK &&
             eg_record_cond_end(ctx) == EG_OK;
    ok = ok && refused(end_diff(ctx, 1, vjps, &g), EG_BAD_REQUEST, ctx, "max_iters 0") && g == NULL && eg_record_end(ctx, NULL, &plain) == EG_OK;
    verdict(r, ok, "EG_RECORD_DIFF over a WHILE with max_iters 0 is refused by name; the recording stays open and ends plain");
    eg_graph_free(ctx, plain);
    eg_plan_free(ctx, f1);
    release(r);
}

/* A WHILE holding a brk is refused by EG_RECORD_DIFF by name (the reverse re-launches the body and would not stop where the forward did); the recording ends plain. */
static void while_brk_refusal_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], t[N], a[1] = { 0.9 };
    int32_t c[N];
    uint32_t word = 0;
    struct tensor tx, tt, ta, tc, tw;
    fill(x, a, 0.5);
    for (int i = 0; i < N; ++i) c[i] = 1;
    eg_plane *px = mk(r, &tx, N, x), *pt = mk(r, &tt, N, t), *pa = mk(r, &ta, 1, a), *pc = mk_i32(r, &tc, N, c), *pw = mk_typed(r, &tw, 1, &word, kDLUInt, 32);
    eg_plane* a1[] = { px, pa, pt };
    eg_plan* f1 = plan_with(r, u->scale, 3, a1, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    struct eg_cond_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = EG_COND_WHILE;
    d.cell = pc;
    d.max_iters = 4;
    d.brk = pw;
    eg_graph *g = NULL, *plain = NULL;
    int ok = f1 && pc && pw && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK &&
             eg_record_cond_end(ctx) == EG_OK && refused(end_diff(ctx, 1, vjps, &g), EG_NOT_WRITTEN, ctx, "holds a break") && g == NULL &&
             eg_record_end(ctx, NULL, &plain) == EG_OK;
    verdict(r, ok, "EG_RECORD_DIFF over a WHILE holding a brk is refused by name; the recording stays open and ends plain");
    eg_graph_free(ctx, plain);
    eg_plan_free(ctx, f1);
    release(r);
}

/* x <- (k + 1) a x in iteration k of a WHILE stopped by a limit L alone (no cell), the body reading the loop's counter k: after L iterations x = a^L L! x0.
 * Each launch + reverse pair is checked against the closed form (dJ/dx0 = a^L L!, dJ/da = L a^(L-1) L! x0) and central differences of the forward; the limit is
 * changed between the pairs, and the counter reads L again after each reverse. */
static void limit_counter_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    enum { CAP = 8 };
    double x[N], x0[N], t[N], a[1] = { 0.9 }, seed[N], gx[N], ga[1];
    uint32_t counter = 77, limit = 3;
    struct tensor tx, tt, ta, ts, tgx, tga, tn, tl;
    fill(x, a, 0.5);
    a[0] = 0.9;
    for (int i = 0; i < N; ++i) {
        x0[i] = x[i];
        seed[i] = 1.0;
    }
    eg_plane *px = mk(r, &tx, N, x), *pt = mk(r, &tt, N, t), *pa = mk(r, &ta, 1, a), *ps = mk(r, &ts, N, seed), *pgx = mk(r, &tgx, N, gx), *pga = mk(r, &tga, 1, ga);
    eg_plane *pn = mk_typed(r, &tn, 1, &counter, kDLUInt, 32), *pl = mk_typed(r, &tl, 1, &limit, kDLUInt, 32);
    eg_plane *a1[] = { px, pa, pt }, *a2[] = { pt, pn, px };
    eg_plan *f1 = plan_with(r, u->scale, 3, a1, NULL), *f2 = plan_with(r, u->cscale, 3, a2, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->cscale_vjp } };
    struct eg_cond_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = EG_COND_WHILE;
    d.max_iters = CAP;
    d.limit = pl;
    d.counter = pn;
    eg_graph* g = NULL;
    int ok = f1 && f2 && pn && pl && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK &&
             eg_launch(ctx, f2, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK && end_diff(ctx, 2, vjps, &g) == EG_OK;
    eg_plane *in[] = { px, pa }, *gr[] = { pgx, pga };
    const uint32_t limits[2] = { 3, 5 };
    for (int pass = 0; ok && pass < 2; ++pass) {
        const uint32_t L = limits[pass];
        double fact = 1.0, jsum[2] = { 0.0, 0.0 };
        for (uint32_t k = 2; k <= L; ++k) fact *= (double)k;
        const double a0 = 0.9, h = 1e-6;
        for (int side = 0; ok && side < 2; ++side) {         /* central differences of the forward in a */
            a[0] = a0 + (side ? -h : h);
            for (int i = 0; i < N; ++i) x[i] = x0[i];
            limit = L;
            up(r);
            ok = eg_graph_launch(ctx, g) == EG_OK;
            down(r);
            for (int i = 0; i < N; ++i) jsum[side] += x[i];
        }
        a[0] = a0;
        for (int i = 0; i < N; ++i) x[i] = x0[i];
        limit = L;
        up(r);
        ok = ok && eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, px, ps, 2, in, gr) == EG_OK;
        down(r);
        double want[N], want_a = 0.0;
        for (int i = 0; i < N; ++i) {
            want[i] = pow(a0, (double)L) * fact;
            want_a += (double)L * pow(a0, (double)L - 1.0) * fact * x0[i];
        }
        const double central = (jsum[0] - jsum[1]) / (2.0 * h);
        ok = ok && counter == L && close_to(gx, want, N) && close_to(ga, &want_a, 1) && fabs(central - ga[0]) < 1e-5 * fabs(ga[0]);
        if (!ok) printf("      limit %u: counter %u, dJ/da %.12g, closed form %.12g, central %.12g\n", L, counter, ga[0], want_a, central);
    }
    verdict(r, ok, "a DIFF WHILE stopped by a limit (3, then 5 between two launch + reverse pairs) whose body reads the counter, x <- (k + 1) a x: dJ/dx0 and dJ/da match the closed form and central differences, and the counter reads the count again");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    release(r);
}

static void conditional_rows(struct rig* r, const struct units* u) {
    fork_reverse_row(r, u);
    if_row(r, u, EG_COND_IF, 0, 0);
    if_row(r, u, EG_COND_IF, 1, 0);
    if_row(r, u, EG_COND_IF_ELSE, 0, 0);
    if_row(r, u, EG_COND_IF, 0, 1);
    while_row(r, u, 3, 0, 1, 4, u->scale_vjp);
    while_row(r, u, 100, 0, 1, 4, u->scale_vjp);
    while_row(r, u, 3, 1, 1, 4, u->scale_vjp);
    while_row(r, u, 3, 1, 0, 4, u->scale_vjp);
    while_row(r, u, 37, 0, 1, 40, u->scale_vjp);      /* 3 windows of 16: the loop stops inside the last */
    while_row(r, u, 100, 0, 1, 40, u->scale_vjp);     /* the cap is reached */
    while_row(r, u, 37, 1, 1, 40, u->scale_vjp);
    while_row(r, u, 3, 0, 1, 4, u->scatter_vjp);
    while_row(r, u, 37, 0, 1, 40, u->scatter_vjp);
    window_chain_row(r, u);
    window_reader_row(r, u);
    fork_in_arm_row(r, u);
    while_refusal_row(r, u);
    while_brk_refusal_row(r, u);
    limit_counter_row(r, u);
}

/* ---- reverse options: bitwise report, strict, passes, a non-float input (host) ------------------------------------------------ */

static eg_status reverse_with(eg_ctx* ctx, eg_graph* g, eg_plane* out, eg_plane* seed, int32_t n_in, eg_plane* const* in, eg_plane* const* grads,
                              uint32_t flags, uint8_t* bitwise, int32_t* passes) {
    struct eg_graph_reverse_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = flags;
    d.n_seeds = 1;
    d.outputs = &out;
    d.seeds = &seed;
    d.n_grads = n_in;
    d.inputs = in;
    d.grads = grads;
    d.bitwise = bitwise;
    d.passes = passes;
    return eg_graph_reverse(ctx, g, &d);
}

/* u = w1 x, y = w2 u: the vjp of the second launch is @p vjp1. Oracle: the closed forms dJ/dx = w1 w2, dJ/dw1 = sum w2 x,
 * dJ/dw2 = sum w1 x, and which gradients a scatter-add reaches written out by hand: the scatter vjp of launch 1 feeds the adjoint of
 * u, which launch 0 passes on to x and w1; w2 is fed by launch 1's plain reduced slot only. */
static void scatter_row(struct rig* r, const struct units* u, eg_unit* vjp1, int scatter) {
    eg_ctx* ctx = r->ctx;
    double x[N], uu[N], y[N], w1[1] = { 1.7 }, w2[1] = { -0.6 }, one[N], gx[N], gw1[1], gw2[1], want[N], sx = 0.0;
    struct tensor tx, tu, ty, tw1, tw2, tone, tgx, tgw1, tgw2;
    fill(x, w1, 0.5);
    for (int i = 0; i < N; ++i) {
        one[i] = 1.0;
        gx[i] = -999.0;
        sx += x[i];
    }
    eg_plane *px = mk(r, &tx, N, x), *pu = mk(r, &tu, N, uu), *py = mk(r, &ty, N, y), *pw1 = mk(r, &tw1, 1, w1), *pw2 = mk(r, &tw2, 1, w2);
    eg_plane *p1 = mk(r, &tone, N, one), *pgx = mk(r, &tgx, N, gx), *pgw1 = mk(r, &tgw1, 1, gw1), *pgw2 = mk(r, &tgw2, 1, gw2);
    eg_plane *a1[] = { px, pw1, pu }, *a2[] = { pu, pw2, py };
    eg_plan *f1 = plan_with(r, u->scale, 3, a1, NULL), *f2 = plan_with(r, u->scale, 3, a2, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, vjp1 } };
    eg_graph* g = NULL;
    int ok = f1 && f2 && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK &&
             end_diff(ctx, 2, vjps, &g) == EG_OK && (up(r), eg_graph_launch(ctx, g)) == EG_OK;
    eg_plane* in[] = { px, pw1, pw2 };
    eg_plane* gr[] = { pgx, pgw1, pgw2 };
    uint8_t bitwise[3] = { 9, 9, 9 };
    int32_t passes = 0;
    ok = ok && reverse_with(ctx, g, py, p1, 3, in, gr, 0, bitwise, &passes) == EG_OK;
    down(r);
    for (int i = 0; i < N; ++i) want[i] = w1[0] * w2[0];
    const double want_w1 = w2[0] * sx, want_w2 = w1[0] * sx;
    ok = ok && close_to(gx, want, N) && close_to(gw1, &want_w1, 1) && close_to(gw2, &want_w2, 1) && passes == 1;
    ok = ok && bitwise[0] == !scatter && bitwise[1] == !scatter && bitwise[2] == 1;
    if (!ok) printf("      bitwise %d %d %d, passes %d, gx %g (want %g), gw1 %g (want %g), gw2 %g (want %g)\n", bitwise[0], bitwise[1], bitwise[2], (int)passes, gx[0], want[0], gw1[0], want_w1, gw2[0], want_w2);
    verdict(r, ok, scatter ? "a scatter-add vjp taints the gradients its adjoint reaches: bitwise 0 for x and w1, 1 for w2; values are the closed forms; passes 1"
                           : "without a scatter-add every gradient is bitwise; values are the closed forms; passes 1");
    /* STRICT refuses a tainted gradient by name before anything is written, and accepts a clean graph */
    for (int i = 0; i < N; ++i) gx[i] = -999.0;
    up(r);
    const eg_status st = reverse_with(ctx, g, py, p1, 3, in, gr, EG_REVERSE_STRICT, NULL, NULL);
    down(r);
    ok = scatter ? refused(st, EG_BAD_REQUEST, ctx, "inputs[0]") && reason_has(ctx, "launch 1") && gx[0] == -999.0 : st == EG_OK && close_to(gx, want, N);
    verdict(r, ok, scatter ? "EG_REVERSE_STRICT over a scatter-add gradient is refused by name (the input and the launch) and writes no gradient"
                           : "EG_REVERSE_STRICT over a graph with no scatter-add succeeds");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    release(r);
}

/* A scatter-add inside an IF arm taints only when the arm ran. */
static void scatter_if_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], x2[N], y[N], w1[1] = { 1.7 }, w2[1] = { -0.6 }, one[N], gx[N], gx2[N];
    int32_t flags[4] = { 7, 7, 0, 7 };
    struct tensor tx, tx2, ty, tw1, tw2, tone, tgx, tgx2, tf;
    fill(x, w1, 0.5);
    fill(x2, w1, -1.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane *px = mk(r, &tx, N, x), *px2 = mk(r, &tx2, N, x2), *py = mk(r, &ty, N, y), *pw1 = mk(r, &tw1, 1, w1), *pw2 = mk(r, &tw2, 1, w2);
    eg_plane *p1 = mk(r, &tone, N, one), *pgx = mk(r, &tgx, N, gx), *pgx2 = mk(r, &tgx2, N, gx2), *pf = mk_i32(r, &tf, 4, flags);
    eg_plane *a1[] = { px, pw1, py }, *a2[] = { px2, pw2, py };
    eg_plan *f1 = plan_with(r, u->scale, 3, a1, NULL), *f2 = plan_with(r, u->scale, 3, a2, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->scatter_vjp } };
    eg_graph* g = NULL;
    int ok = f1 && f2 && pf && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK && cond_open(ctx, EG_COND_IF, 0, pf, 2, 0) == EG_OK &&
             eg_launch(ctx, f2, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK && end_diff(ctx, 2, vjps, &g) == EG_OK;
    eg_plane* in[] = { px, px2 };
    eg_plane* gr[] = { pgx, pgx2 };
    for (int sample = 1; ok && sample >= 0; --sample) {
        uint8_t bitwise[2] = { 9, 9 };
        flags[2] = sample;
        up(r);
        ok = eg_graph_launch(ctx, g) == EG_OK && reverse_with(ctx, g, py, p1, 2, in, gr, 0, bitwise, NULL) == EG_OK && bitwise[0] == 1 && bitwise[1] == !sample;
    }
    verdict(r, ok, "a scatter-add vjp under an IF arm taints x2 only when the arm ran; x, overwritten or alone, stays bitwise");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    release(r);
}

/* A non-float input has no gradient: refused by name. */
static void int_input_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], w[1] = { 1.7 }, one[N], gx[N];
    int32_t flags[4] = { 7, 7, 7, 7 };
    struct tensor tx, ty, tw, tone, tgx, tf;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y), *pw = mk(r, &tw, 1, w), *p1 = mk(r, &tone, N, one), *pgx = mk(r, &tgx, N, gx);
    eg_plane* pf = mk_i32(r, &tf, 4, flags);
    eg_plane* a1[] = { px, pw, py };
    eg_plan* f1 = plan_with(r, u->scale, 3, a1, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* g = NULL;
    int ok = f1 && pf && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_IF, 0, pf, 0, 0) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK &&
             eg_record_cond_end(ctx) == EG_OK && end_diff(ctx, 1, vjps, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK;
    eg_plane* in[] = { pf };
    eg_plane* gr[] = { pgx };
    ok = ok && refused(reverse_with(ctx, g, py, p1, 1, in, gr, 0, NULL, NULL), EG_BAD_REQUEST, ctx, "is not a float plane");
    verdict(r, ok, "an int32 plane listed in inputs is refused by name: only a float input has a gradient");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1);
    release(r);
}

static void option_rows(struct rig* r, const struct units* u) {
    scatter_row(r, u, u->scatter_vjp, 1);
    scatter_row(r, u, u->scale_vjp, 0);
    scatter_if_row(r, u);
    int_input_row(r, u);
}


/* ---- slice 3b: copies, sum reduces, transforms and products in a recording ---------------------------------------------- */

struct tensor3 {
    struct DLManagedTensorVersioned managed;
    int64_t shape[3];
};

/* A float64 plane of @p ndim axes over @p data (the row's host array): a host plane, or on a DEVICE context a device plane beside it. */
static eg_plane* mkn(struct rig* r, struct tensor3* t, int ndim, const int64_t* shape, double* data) {
    memset(t, 0, sizeof(*t));
    for (int i = 0; i < ndim; ++i) t->shape[i] = shape[i];
    t->managed.version.major = DLPACK_MAJOR_VERSION;
    t->managed.dl_tensor.data = data;
    t->managed.dl_tensor.device.device_type = kDLCPU;
    t->managed.dl_tensor.ndim = ndim;
    t->managed.dl_tensor.dtype.code = kDLFloat;
    t->managed.dl_tensor.dtype.bits = 64;
    t->managed.dl_tensor.dtype.lanes = 1;
    t->managed.dl_tensor.shape = t->shape;
    eg_plane* host = NULL;
    if (eg_plane_wrap(r->ctx, &t->managed, &host) != EG_OK) return NULL;
    return mk_shaped(r, host, ndim, shape);
}

static int close_rel(const double* got, const double* want, int n, double tol) {
    for (int i = 0; i < n; ++i)
        if (fabs(got[i] - want[i]) > tol * (1.0 + fabs(want[i]))) return 0;
    return 1;
}

/* A copy before a launch (@p after 0: z = (copy x)^2, dJ/dx = 2 x) or between two (@p after 1: y = w x, t = copy y, z = t^2). J = sum z. */
static void copy_row(struct rig* r, const struct units* u, int after) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], t[N], z[N], w[1], one[N], gx[N], gw[1], wx[N], ww[1] = { 0.0 };
    struct tensor tx, ty, tt, tz, tw, t1, tgx, tgw;
    fill(x, w, 0.5);
    memset(y, 0, sizeof(y));
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y), *pt = mk(r, &tt, N, t), *pz = mk(r, &tz, N, z), *pw = mk(r, &tw, 1, w);
    eg_plane *p1 = mk(r, &t1, N, one), *pgx = mk(r, &tgx, N, gx), *pgw = mk(r, &tgw, 1, gw);
    eg_plane *a[] = { px, pw, py }, *b[] = { pt, pz };
    eg_plan *f = plan_with(r, u->scale, 3, a, NULL), *g = plan_with(r, u->square, 2, b, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->square_vjp } },
        only_square[] = { { sizeof(struct eg_node_vjp), 0, u->square_vjp } };
    eg_graph* graph = NULL;
    up(r);
    int ok = f && g && eg_record_begin(ctx) == EG_OK;
    if (after) ok = ok && eg_launch(ctx, f, NULL) == EG_OK && eg_copy(ctx, py, pt) == EG_OK;
    else ok = ok && eg_copy(ctx, px, pt) == EG_OK;
    ok = ok && eg_launch(ctx, g, NULL) == EG_OK && end_diff(ctx, after ? 2 : 1, after ? vjps : only_square, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane *in[] = { px, pw }, *gr[] = { pgx, pgw };
    ok = ok && reverse(ctx, graph, pz, p1, after ? 2 : 1, in, gr) == EG_OK;
    down(r);
    for (int i = 0; i < N; ++i) {
        wx[i] = after ? 2.0 * w[0] * w[0] * x[i] : 2.0 * x[i];
        ww[0] += after ? 2.0 * w[0] * x[i] * x[i] : 0.0;
    }
    verdict(r, ok && close_to(gx, wx, N) && (!after || close_to(gw, ww, 1)),
            after ? "eg_graph_reverse through a copy between two launches (y = w x, t = copy y, z = t^2): dJ/dx and dJ/dw match the closed form"
                  : "eg_graph_reverse through a copy before a launch (z = (copy x)^2): dJ/dx = 2 x, the launch's own gradient");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, g);
    release(r);
}

/* The graph's own order, not the table's: a copy and a launch on the same
 * plane. J = sum c + sum x_new, x_new = w c, c = copy x (@p launch_first 0: the
 * copy reads x before the launch overwrites it, so x_in reaches J twice:
 * dJ/dx_in = 1 + w), and with @p launch_first 1 a copy writes x before the
 * launch reads it (x = copy y, z = w x, J = sum z): the gradient of x at its
 * write is w and the copy passes it on, dJ/dy = w. Each against central
 * differences of the graph's own forward. */
static void execution_order_row(
    struct rig* r, const struct units* u, int launch_first)
{
    eg_ctx* ctx = r->ctx;
    double x[N], c[N], w[1], one[N], one2[N], gx[N], gc[N], want[N], y[N], z[N],
        gy[N];
    struct tensor tx, tc, tw, t1, t2, tgx, ty, tz, tgy;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i)
        one[i] = one2[i] = 1.0, c[i] = z[i] = 0.0, y[i] = 2.0 + 0.1 * i,
        gx[i] = gc[i] = gy[i] = -7.0;
    eg_plane *px = mk(r, &tx, N, x), *pc = mk(r, &tc, N, c),
             *pw = mk(r, &tw, 1, w), *p1 = mk(r, &t1, N, one),
             *p2 = mk(r, &t2, N, one2), *pgx = mk(r, &tgx, N, gx);
    eg_plane *py = mk(r, &ty, N, y), *pz = mk(r, &tz, N, z),
             *pgy = mk(r, &tgy, N, gy);
    double x_in[N], y_in[N];
    memcpy(x_in, x, sizeof(x_in));
    memcpy(y_in, y, sizeof(y_in));
    eg_plane *launch_in[] = { pc, pw, px }, *launch_z[] = { px, pw, pz };
    eg_plan* f
        = plan_with(r, u->scale, 3, launch_first ? launch_z : launch_in, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* graph                 = NULL;
    up(r);
    int ok = f && eg_record_begin(ctx) == EG_OK;
    ok     = ok
        && (launch_first ? eg_copy(ctx, py, px) : eg_copy(ctx, px, pc)) == EG_OK
        && eg_launch(ctx, f, NULL) == EG_OK
        && end_diff(ctx, 1, vjps, &graph) == EG_OK
        && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane *outs[] = { launch_first ? pz : pc, px }, *seeds[] = { p1, p2 };
    eg_plane *ins_order[] = { px }, *ins_copy[] = { py, px },
             *grs_order[] = { pgx }, *grs_copy[] = { pgy, pgx };
    struct eg_graph_reverse_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_seeds     = launch_first ? 1 : 2;
    d.outputs     = outs;
    d.seeds       = seeds;
    d.n_grads     = launch_first ? 2 : 1;
    d.inputs      = launch_first ? ins_copy : ins_order;
    d.grads       = launch_first ? grs_copy : grs_order;
    ok            = ok && eg_graph_reverse(ctx, graph, &d) == EG_OK;
    down(r);
    int closed = ok, fd = ok;
    for (int i = 0; i < N; ++i)
        want[i] = launch_first ? w[0] : 1.0 + w[0];
    closed = closed && close_to(launch_first ? gy : gx, want, N)
        && (!launch_first || close_to(gx, want, N));
    for (int i = 0; fd && i < N;
        ++i) { /* central differences of the recorded graph: x_in (or y) moved
                  by +- h, the graph relaunched from the same start */
        double j2[2];
        const double h = 1e-3;
        for (int side = 0; side < 2; ++side) {
            memcpy(x, x_in, sizeof(x));
            memcpy(y, y_in, sizeof(y));
            (launch_first ? y : x)[i] += side == 0 ? h : -h;
            up(r);
            fd = fd && eg_graph_launch(ctx, graph) == EG_OK;
            down(r);
            j2[side] = 0.0;
            for (int k = 0; k < N; ++k)
                j2[side] += launch_first ? z[k] : c[k] + x[k];
        }
        fd = fd && fabs((j2[0] - j2[1]) / (2.0 * h) - want[i]) <= 1e-8;
    }
    verdict(r, closed,
        launch_first
            ? "a copy that writes x before a launch reads it: the gradients of "
              "x (at its write) and of the copy's source are w, the adjoint "
              "the launch left"
            : "a copy that reads x before a launch overwrites it: dJ/dx_in = 1 "
              "+ w, the order the graph runs in, not the launches first");
    verdict(r, fd,
        launch_first
            ? "a copy before a launch on the same plane: the gradient of the "
              "copy's source equals central differences of the graph"
            : "a copy before a launch that overwrites its source: dJ/dx_in "
              "equals central differences of the graph");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    release(r);
}

/* eg_reorder is a gather, out[j] = in[order[j]], and the order may repeat an
 * index (resampling). Its transpose adds: g[order[j]] += seed[j], so an index
 * taken twice collects both seeds, one that is never taken has gradient 0. Over
 * a (2, N) plane of a vector value, J = sum seed * out, against the closed form
 * and central differences of the graph (a host reorder: a device recording
 * refuses the transpose). */
static void reorder_gather_row(struct rig* r)
{
    if (r->device)
        return;
    eg_ctx* ctx = r->ctx;
    enum { ROWS = 2 };
    double x[ROWS * N], seed[ROWS * N], g[ROWS * N], want[ROWS * N];
    int32_t order[N] = { 0, 0, 1, 2, 2, 2, 6 };
    struct tensor3 tx, ts, tg;
    struct tensor to;
    const int64_t shape[2] = { ROWS, N };
    for (int i = 0; i < ROWS * N; ++i)
        x[i] = 10.0 + i, seed[i] = 1.0 + 0.5 * i, g[i] = -7.0, want[i] = 0.0;
    for (int row = 0; row < ROWS; ++row)
        for (int j = 0; j < N; ++j)
            want[row * N + order[j]] += seed[row * N + j];
    eg_plane *px = mkn(r, &tx, 2, shape, x), *ps = mkn(r, &ts, 2, shape, seed),
             *pg = mkn(r, &tg, 2, shape, g), *po = mk_i32(r, &to, N, order);
    eg_graph* graph                 = NULL;
    eg_plane* const moved[]         = { px };
    const struct eg_reorder_desc rd = { sizeof(rd), 0, 1, 0, moved, po };
    up(r);
    int ok = px && ps && pg && po && eg_record_begin(ctx) == EG_OK
        && eg_reorder(ctx, &rd) == EG_OK
        && end_diff(ctx, 0, NULL, &graph) == EG_OK;
    double x0[ROWS * N];
    memcpy(x0, x, sizeof(x0));
    ok                = ok && eg_graph_launch(ctx, graph) == EG_OK;
    const int forward = ok && x[0] == x0[0] && x[1] == x0[0] && x[2] == x0[1]
        && x[3] == x0[2] && x[6] == x0[6] && x[N + 1] == x0[N];
    eg_plane *outs[] = { px }, *seeds[] = { ps }, *ins[] = { px },
             *grs[] = { pg };
    struct eg_graph_reverse_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_seeds = 1, d.outputs = outs, d.seeds = seeds, d.n_grads = 1,
    d.inputs = ins, d.grads = grs;
    ok = ok && eg_graph_reverse(ctx, graph, &d) == EG_OK;
    down(r);
    verdict(r, forward && ok && close_to(g, want, ROWS * N),
        "eg_reorder with a repeated index (a gather, as resampling makes): the "
        "transpose adds the seeds of an index taken twice, and an index never "
        "taken has gradient 0");
    int fd = ok;
    for (int i = 0; fd && i < ROWS * N;
        ++i) { /* J(x) = sum seed * x[order]: the graph's own forward, x moved
                  by +- h */
        double j2[2];
        const double h = 1e-3;
        for (int side = 0; side < 2; ++side) {
            memcpy(x, x0, sizeof(x0));
            x[i] += side == 0 ? h : -h;
            up(r);
            fd = fd && eg_graph_launch(ctx, graph) == EG_OK;
            down(r);
            j2[side] = 0.0;
            for (int k = 0; k < ROWS * N; ++k)
                j2[side] += seed[k] * x[k];
        }
        fd = fd && fabs((j2[0] - j2[1]) / (2.0 * h) - want[i]) <= 1e-8;
    }
    verdict(r, fd,
        "the gradient of a reorder with a repeated index equals central "
        "differences of the graph's forward");
    eg_graph_free(ctx, graph);
    release(r);
}

/* y = w x, s = sum y, J = c s: every sample's adjoint is the seed c, so dJ/dx_i = c w and dJ/dw = c sum x. Then the 2-D reduces, which have no gradient. */
static void reduce_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], s[1], w[1], seed[1] = { 1.3 }, gx[N], gw[1], wx[N], ww[1] = { 0.0 };
    struct tensor tx, ty, ts, tw, tseed, tgx, tgw;
    fill(x, w, 0.5);
    memset(y, 0, sizeof(y));
    s[0] = 0.0;
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y), *ps = mk(r, &ts, 1, s), *pw = mk(r, &tw, 1, w), *pseed = mk(r, &tseed, 1, seed);
    eg_plane *pgx = mk(r, &tgx, N, gx), *pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { px, pw, py };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* graph = NULL;
    up(r);
    int ok = f && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && reduce_op(ctx, py, ps, EG_REDUCE_SUM) == EG_OK &&
             end_diff(ctx, 1, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane *in[] = { px, pw }, *gr[] = { pgx, pgw };
    ok = ok && reverse(ctx, graph, ps, pseed, 2, in, gr) == EG_OK;
    down(r);
    for (int i = 0; i < N; ++i) {
        wx[i] = seed[0] * w[0];
        ww[0] += seed[0] * x[i];
    }
    verdict(r, ok && close_to(gx, wx, N) && close_to(gw, ww, 1),
            "eg_graph_reverse through a sum reduce (y = w x, s = sum y, J = 1.3 s): every sample's adjoint is the seed, dJ/dx_i = 1.3 w and dJ/dw = 1.3 sum x");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);

    double q[2 * N], two[2];
    struct tensor2 tq;
    struct tensor tt2;
    memset(q, 0, sizeof(q));
    memset(two, 0, sizeof(two));
    eg_plane *pq = mk2(r, &tq, 2, q), *p2 = mk(r, &tt2, 2, two);
    const struct {
        eg_reduce_op op;
        const char *text, *refusal, *plain;
    } wide[] = {
        { EG_REDUCE_SUM, "only a 1-D op='sum' reduce reverses", "eg_record_end with EG_RECORD_DIFF over a 2-D sum reduce: refused NOT_WRITTEN with the 1-D text",
          "the recording left open by the 2-D sum refusal ends as a plain graph" },
        { EG_REDUCE_MAX, "only a 1-D reduce reverses", "eg_record_end with EG_RECORD_DIFF over a 2-D max reduce: refused NOT_WRITTEN with the 1-D text",
          "the recording left open by the 2-D max refusal ends as a plain graph" },
    };
    for (int c = 0; c < 2; ++c) {
        eg_graph* none = NULL;
        ok = pq && p2 && eg_record_begin(ctx) == EG_OK && reduce_op(ctx, pq, p2, wide[c].op) == EG_OK;
        verdict(r, ok && refused(end_diff(ctx, 0, NULL, &none), EG_NOT_WRITTEN, ctx, wide[c].text) && none == NULL, wide[c].refusal);
        ok = eg_record_end(ctx, NULL, &none) == EG_OK;
        verdict(r, ok, wide[c].plain);
        eg_graph_free(ctx, none);
    }
    release(r);
}

/* y = w x, s = max y, J = c s, with the largest value twice: the adjoint goes to the lower of the two samples, so dJ/dx_i = c w
 * there and 0 elsewhere, and dJ/dw = c times that x. A device recording ends and runs, and refuses the reverse by name. */
static void max_reduce_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], s[1], w[1], seed[1] = { 1.3 }, gx[N], gw[1], wx[N], ww[1];
    struct tensor tx, ty, ts, tw, tseed, tgx, tgw;
    fill(x, w, 0.5);
    x[2] = x[5] = 9.0;
    memset(y, 0, sizeof(y));
    s[0] = 0.0;
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y), *ps = mk(r, &ts, 1, s), *pw = mk(r, &tw, 1, w), *pseed = mk(r, &tseed, 1, seed);
    eg_plane *pgx = mk(r, &tgx, N, gx), *pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { px, pw, py };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* graph = NULL;
    up(r);
    int ok = f && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && reduce_op(ctx, py, ps, EG_REDUCE_MAX) == EG_OK &&
             end_diff(ctx, 1, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane *in[] = { px, pw }, *gr[] = { pgx, pgw };
    if (r->device) {
        verdict(r, ok && refused(reverse(ctx, graph, ps, pseed, 2, in, gr), EG_NOT_WRITTEN, ctx,
                                 "the transpose of a minimum or maximum eg_reduce is not written for a device recording"),
                "eg_graph_reverse through a max reduce: refused NOT_WRITTEN by name");
    } else {
        ok = ok && reverse(ctx, graph, ps, pseed, 2, in, gr) == EG_OK;
        memset(wx, 0, sizeof(wx));
        wx[2] = seed[0] * w[0];
        ww[0] = seed[0] * x[2];
        verdict(r, ok && s[0] == w[0] * x[2] && close_to(gx, wx, N) && close_to(gw, ww, 1),
                "eg_graph_reverse through a max reduce (y = w x, s = max y, J = 1.3 s) with the largest value in samples 2 and 5: dJ/dx is 1.3 w in sample 2 and 0 elsewhere, dJ/dw = 1.3 x_2");
    }
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    release(r);
}

/* The closed forms of J = <w, T x> over the interleaved floats: dJ/dx for the transform @p kind (sign @p sigma: +1 forward, -1 inverse) of length n. */
static void fft_reference(eg_fft_kind kind, double sigma, double scale, int n, const double* w, double* gx) {
    const int m = n / 2 + 1;
    const double two_pi = 8.0 * atan(1.0);
    if (kind == EG_FFT_C2C) {
        for (int j = 0; j < n; ++j) {
            gx[2 * j] = gx[2 * j + 1] = 0.0;
            for (int k = 0; k < n; ++k) {
                const double th = two_pi * ((j * k) % n) / n;
                gx[2 * j] += scale * (w[2 * k] * cos(th) - sigma * w[2 * k + 1] * sin(th));
                gx[2 * j + 1] += scale * (sigma * w[2 * k] * sin(th) + w[2 * k + 1] * cos(th));
            }
        }
    } else if (kind == EG_FFT_R2C) {
        for (int j = 0; j < n; ++j) {
            gx[j] = 0.0;
            for (int k = 0; k < m; ++k) {
                const double th = two_pi * ((j * k) % n) / n;
                gx[j] += scale * (w[2 * k] * cos(th) - w[2 * k + 1] * sin(th));
            }
        }
    } else {
        for (int k = 0; k < m; ++k) {
            const double c = k == 0 || (n % 2 == 0 && k == n / 2) ? 1.0 : 2.0;
            gx[2 * k] = gx[2 * k + 1] = 0.0;
            for (int j = 0; j < n; ++j) {
                const double th = two_pi * ((j * k) % n) / n;
                gx[2 * k] += scale * c * w[j] * cos(th);
                gx[2 * k + 1] -= scale * c * w[j] * sin(th);
            }
        }
    }
}

/* J = <w, T x> for one transform: dJ/dx from the door against the closed form and, with @p check_fd, against central differences of J through the graph. */
static void fft_row(struct rig* r, eg_fft_kind kind, int inverse, eg_fft_norm norm, int n, int check_fd, const char* name) {
    eg_ctx* ctx = r->ctx;
    const int m = n / 2 + 1;
    const int64_t nx_shape[2] = { kind == EG_FFT_C2R ? m : n, 2 }, ny_shape[2] = { kind == EG_FFT_R2C ? m : n, 2 };
    const int x_ndim = kind == EG_FFT_R2C ? 1 : 2, y_ndim = kind == EG_FFT_C2R ? 1 : 2;
    const int nx = x_ndim == 1 ? n : 2 * (int)nx_shape[0], ny = y_ndim == 1 ? n : 2 * (int)ny_shape[0];
    double x[32], y[32], w[32], gx[32], want[32], saved[32], x0[32];
    for (int i = 0; i < nx; ++i) x[i] = x0[i] = sin(0.7 * i + 0.3);
    for (int i = 0; i < ny; ++i) w[i] = cos(1.1 * i + 0.2);
    memset(y, 0, sizeof(y));
    memset(gx, 0, sizeof(gx));
    const double sigma = (kind == EG_FFT_C2C && !inverse) || kind == EG_FFT_R2C ? 1.0 : -1.0;
    const int forward = sigma > 0;
    const double scale = norm == EG_FFT_NORM_ORTHO ? 1.0 / sqrt((double)n) : (norm == EG_FFT_NORM_FORWARD) == forward ? 1.0 / n : 1.0;
    struct tensor3 tx, ty, tw, tg;
    eg_plane *px = mkn(r, &tx, x_ndim, nx_shape, x), *py = mkn(r, &ty, y_ndim, ny_shape, y), *pw = mkn(r, &tw, y_ndim, ny_shape, w);
    eg_plane* pg = mkn(r, &tg, x_ndim, nx_shape, gx);
    const int64_t shape_n = n;
    const int32_t axis = 0;
    struct eg_fft_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = inverse ? EG_FFT_INVERSE : 0;
    d.kind = kind;
    d.norm = norm;
    d.dtype_bits = 64;
    d.ndim = 1;
    d.shape = &shape_n;
    d.n_axes = 1;
    d.axes = &axis;
    eg_fft* plan = NULL;
    eg_graph* graph = NULL;
    up(r);
    int ok = px && py && pw && pg && eg_fft_new(ctx, &d, &plan) == EG_OK && eg_record_begin(ctx) == EG_OK && eg_fft_run(ctx, plan, px, py) == EG_OK &&
             end_diff(ctx, 0, NULL, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane *in[] = { px }, *gr[] = { pg };
    ok = ok && reverse(ctx, graph, py, pw, 1, in, gr) == EG_OK;
    down(r);
    fft_reference(kind, sigma, scale, n, w, want);
    memcpy(saved, gx, sizeof(gx));
    char what[300];
    snprintf(what, sizeof(what), "eg_graph_reverse through %s: dJ/dx of J = <w, T x> matches the closed form", name);
    verdict(r, ok && close_rel(saved, want, nx, 1e-11), what);
    if (check_fd) {
        const double h = 0.5;
        double fd[32];
        for (int j = 0; ok && j < nx; ++j) {
            double j_two[2];
            for (int side = 0; side < 2; ++side) {
                x[j] = x0[j] + (side == 0 ? h : -h);
                up(r);
                ok = eg_graph_launch(ctx, graph) == EG_OK;
                down(r);
                j_two[side] = 0.0;
                for (int i = 0; i < ny; ++i) j_two[side] += w[i] * y[i];
            }
            x[j] = x0[j];
            fd[j] = (j_two[0] - j_two[1]) / (2.0 * h);
        }
        snprintf(what, sizeof(what), "the same gradient of %s against central differences of J through the graph", name);
        verdict(r, ok && close_rel(saved, fd, nx, 1e-9), what);
    }
    eg_graph_free(ctx, graph);
    eg_fft_free(ctx, plan);
    release(r);
}

/* The logical matrix entries of a stored (rows, cols) matrix that is transposed when @p trans. */
static double entry(const double* p, int cols, int trans, int i, int j) { return trans ? p[j * cols + i] : p[i * cols + j]; }

/* J = <W, C> for C = op(A) op(B) (+ C0 with ACCUMULATE): dJ/dA = W op(B)^T and dJ/dB = op(A)^T W in the stored layout, dJ/dC0 = W. */
static void gemm_row(struct rig* r, uint32_t flags, const char* name) {
    eg_ctx* ctx = r->ctx;
    enum { M = 3, K = 4, NC = 5 };
    const int ta = (flags & EG_GEMM_TRANS_A) != 0, tb = (flags & EG_GEMM_TRANS_B) != 0, tc = (flags & EG_GEMM_TRANS_C) != 0, acc = (flags & EG_GEMM_ACCUMULATE) != 0;
    const int64_t as[2] = { ta ? K : M, ta ? M : K }, bs[2] = { tb ? NC : K, tb ? K : NC }, cs[2] = { tc ? NC : M, tc ? M : NC };
    double a[M * K], b[K * NC], c[M * NC], seed[M * NC], ga[M * K], gb[K * NC], gc[M * NC], want_a[M * K], want_b[K * NC];
    for (int i = 0; i < M * K; ++i) a[i] = sin(0.9 * i + 0.1);
    for (int i = 0; i < K * NC; ++i) b[i] = cos(0.7 * i + 0.4);
    for (int i = 0; i < M * NC; ++i) {
        c[i] = 0.25 * i - 1.0;
        seed[i] = sin(1.3 * i + 0.6);
    }
    memset(ga, 0, sizeof(ga));
    memset(gb, 0, sizeof(gb));
    memset(gc, 0, sizeof(gc));
    for (int i = 0; i < M; ++i)
        for (int p = 0; p < K; ++p) {
            double sum = 0.0;
            for (int j = 0; j < NC; ++j) sum += entry(seed, tc ? M : NC, tc, i, j) * entry(b, tb ? K : NC, tb, p, j);
            want_a[ta ? p * M + i : i * K + p] = sum;
        }
    for (int p = 0; p < K; ++p)
        for (int j = 0; j < NC; ++j) {
            double sum = 0.0;
            for (int i = 0; i < M; ++i) sum += entry(a, ta ? M : K, ta, i, p) * entry(seed, tc ? M : NC, tc, i, j);
            want_b[tb ? j * K + p : p * NC + j] = sum;
        }
    struct tensor3 ta3, tb3, tc3, ts3, tga, tgb, tgc;
    eg_plane *pa = mkn(r, &ta3, 2, as, a), *pb = mkn(r, &tb3, 2, bs, b), *pc = mkn(r, &tc3, 2, cs, c), *ps = mkn(r, &ts3, 2, cs, seed);
    eg_plane *pga = mkn(r, &tga, 2, as, ga), *pgb = mkn(r, &tgb, 2, bs, gb), *pgc = mkn(r, &tgc, 2, cs, gc);
    struct eg_gemm_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = flags;
    d.dtype_bits = 64;
    d.a_rows = as[0], d.a_cols = as[1], d.b_rows = bs[0], d.b_cols = bs[1], d.c_rows = cs[0], d.c_cols = cs[1];
    eg_gemm* gemm = NULL;
    eg_graph* graph = NULL;
    up(r);
    int ok = pa && pb && pc && ps && pga && pgb && pgc && eg_gemm_new(ctx, &d, &gemm) == EG_OK && eg_record_begin(ctx) == EG_OK &&
             eg_gemm_run(ctx, gemm, pa, pb, pc) == EG_OK && end_diff(ctx, 0, NULL, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane *in[] = { pa, pb, pc }, *gr[] = { pga, pgb, pgc };
    ok = ok && reverse(ctx, graph, pc, ps, acc ? 3 : 2, in, gr) == EG_OK;
    down(r);
    char what[300];
    snprintf(what, sizeof(what), "eg_graph_reverse through a product%s: dJ/dA = W op(B)^T and dJ/dB = op(A)^T W match the closed form%s", name,
             acc ? ", and dJ/dC0 = W" : "");
    verdict(r, ok && close_rel(ga, want_a, M * K, 1e-12) && close_rel(gb, want_b, K * NC, 1e-12) && (!acc || close_rel(gc, seed, M * NC, 1e-12)), what);
    eg_graph_free(ctx, graph);
    eg_gemm_free(ctx, gemm);
    release(r);
}

/* X <- X M by a product and a copy, in a WHILE of cap 40 (windows of 16) that runs 37 times, against the same 37 pairs written out: the
 * window rebuild re-runs the product and the copy, and the gradients are the written-out sequence's bit for bit. */
static void window_gemm_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    if (r->device) {    /* the body of a WHILE runs on an arm stream of the capture, and a product there needs a cuBLAS handle of that stream, which the door does not make */
        check(1, "on a DEVICE context: a WHILE with a product in its body: skipped, a device product on an arm stream has no cuBLAS handle (the copy rebuild is the next row)");
        return;
    }
    enum { PASSES = 37, CAP = 40, S = 3 };
    const int64_t sq[2] = { S, S };
    double x0[S * S], x[S * S], mm[S * S], t[S * S], seed[S * S], gx[2][S * S], gm[2][S * S], want[S * S];
    int32_t c[N];
    for (int i = 0; i < S * S; ++i) {
        x0[i] = x[i] = sin(0.8 * i + 0.2);
        mm[i] = 0.2 + 0.05 * (i % 4);
        seed[i] = cos(0.6 * i + 0.1);
        t[i] = 0.0;
    }
    struct tensor3 tx, tm, tt, ts, tgx[2], tgm[2];
    struct tensor tc;
    eg_plane *px = mkn(r, &tx, 2, sq, x), *pm = mkn(r, &tm, 2, sq, mm), *pt = mkn(r, &tt, 2, sq, t), *ps = mkn(r, &ts, 2, sq, seed);
    eg_plane *pgx[2] = { mkn(r, &tgx[0], 2, sq, gx[0]), mkn(r, &tgx[1], 2, sq, gx[1]) }, *pgm[2] = { mkn(r, &tgm[0], 2, sq, gm[0]), mkn(r, &tgm[1], 2, sq, gm[1]) };
    eg_plane* pc = mk_i32(r, &tc, N, c);
    eg_plane* a3[] = { pc };
    eg_plan* tk = plan_with(r, u->tick, 1, a3, NULL);
    struct eg_gemm_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.dtype_bits = 64;
    d.a_rows = d.a_cols = d.b_rows = d.b_cols = d.c_rows = d.c_cols = S;
    eg_gemm* gemm = NULL;
    eg_graph *loop = NULL, *chain = NULL;
    int ok = tk && eg_gemm_new(ctx, &d, &gemm) == EG_OK && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, CAP) == EG_OK &&
             eg_gemm_run(ctx, gemm, px, pm, pt) == EG_OK && eg_copy(ctx, pt, px) == EG_OK && eg_launch(ctx, tk, NULL) == EG_OK &&
             eg_record_cond_end(ctx) == EG_OK && end_diff(ctx, 0, NULL, &loop) == EG_OK;
    ok = ok && eg_record_begin(ctx) == EG_OK;
    for (int k = 0; ok && k < PASSES; ++k) ok = eg_gemm_run(ctx, gemm, px, pm, pt) == EG_OK && eg_copy(ctx, pt, px) == EG_OK;
    ok = ok && end_diff(ctx, 0, NULL, &chain) == EG_OK;
    eg_plane* in[] = { px, pm };
    for (int which = 0; ok && which < 2; ++which) {
        for (int i = 0; i < S * S; ++i) x[i] = x0[i];
        for (int i = 0; i < N; ++i) c[i] = PASSES;
        up(r);
        eg_plane* gr[] = { pgx[which], pgm[which] };
            ok = eg_graph_launch(ctx, which ? chain : loop) == EG_OK && reverse(ctx, which ? chain : loop, px, ps, 2, in, gr) == EG_OK;
        down(r);
    }
    double power[S * S], next[S * S];
    for (int i = 0; i < S * S; ++i) power[i] = i / S == i % S;    /* M^0 */
    for (int k = 0; k < PASSES; ++k) {
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < S; ++j) {
                next[i * S + j] = 0.0;
                for (int p = 0; p < S; ++p) next[i * S + j] += power[i * S + p] * mm[p * S + j];
            }
        memcpy(power, next, sizeof(power));
    }
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < S; ++j) {    /* X_37 = X_0 M^37, J = <W, X_37>: dJ/dX_0 = W (M^37)^T */
            want[i * S + j] = 0.0;
            for (int p = 0; p < S; ++p) want[i * S + j] += seed[i * S + p] * power[j * S + p];
        }
    verdict(r, ok && memcmp(gx[0], gx[1], sizeof(gx[0])) == 0 && memcmp(gm[0], gm[1], sizeof(gm[0])) == 0 && close_rel(gx[0], want, S * S, 1e-11),
            "a WHILE of cap 40 (windows of 16) with a product and a copy in its body, 37 passes: bit for bit the gradients of the same 37 pairs written out, dJ/dX_0 the closed form");
    eg_graph_free(ctx, loop);
    eg_graph_free(ctx, chain);
    eg_gemm_free(ctx, gemm);
    eg_plan_free(ctx, tk);
    release(r);
}

/* x <- a x by a launch and a copy per pass, in a WHILE of cap 40 (windows of 16) that runs 37 times, against the same 37 pairs written out: the
 * window rebuild re-runs the copy, and the gradients are the written-out sequence's bit for bit, dJ/dx_0 = a^37. */
static void window_copy_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    enum { PASSES = 37, CAP = 40 };
    double x0[N], x[N], t[N], a[1] = { 0.9 }, seed[N], gx[2][N], ga[2][1];
    int32_t c[N];
    struct tensor tx, tt, ta, ts, tgx[2], tga[2], tc;
    fill(x, a, 0.5);
    a[0] = 0.9;
    for (int i = 0; i < N; ++i) {
        x0[i] = x[i];
        seed[i] = 1.0;
        t[i] = 0.0;
    }
    eg_plane *px = mk(r, &tx, N, x), *pt = mk(r, &tt, N, t), *pa = mk(r, &ta, 1, a), *ps = mk(r, &ts, N, seed);
    eg_plane *pgx[2] = { mk(r, &tgx[0], N, gx[0]), mk(r, &tgx[1], N, gx[1]) }, *pga[2] = { mk(r, &tga[0], 1, ga[0]), mk(r, &tga[1], 1, ga[1]) };
    eg_plane* pc = mk_i32(r, &tc, N, c);
    eg_plane *a1[] = { px, pa, pt }, *a3[] = { pc };
    eg_plan *f = plan_with(r, u->scale, 3, a1, NULL), *tk = plan_with(r, u->tick, 1, a3, NULL);
    struct eg_node_vjp vjps[PASSES];
    for (int i = 0; i < PASSES; ++i) {
        vjps[i].struct_size = sizeof(struct eg_node_vjp);
        vjps[i].launch = i;
        vjps[i].vjp = u->scale_vjp;
    }
    eg_graph *loop = NULL, *chain = NULL;
    int ok = f && tk && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, CAP) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK &&
             eg_copy(ctx, pt, px) == EG_OK && eg_launch(ctx, tk, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK && end_diff(ctx, 1, vjps, &loop) == EG_OK;
    ok = ok && eg_record_begin(ctx) == EG_OK;
    for (int k = 0; ok && k < PASSES; ++k) ok = eg_launch(ctx, f, NULL) == EG_OK && eg_copy(ctx, pt, px) == EG_OK;
    ok = ok && end_diff(ctx, PASSES, vjps, &chain) == EG_OK;
    eg_plane* in[] = { px, pa };
    for (int which = 0; ok && which < 2; ++which) {
        for (int i = 0; i < N; ++i) {
            x[i] = x0[i];
            c[i] = PASSES;
        }
        up(r);
        eg_plane* gr[] = { pgx[which], pga[which] };
        ok = eg_graph_launch(ctx, which ? chain : loop) == EG_OK && reverse(ctx, which ? chain : loop, px, ps, 2, in, gr) == EG_OK;
        down(r);
    }
    verdict(r, ok && memcmp(gx[0], gx[1], sizeof(gx[0])) == 0 && memcmp(ga[0], ga[1], sizeof(ga[0])) == 0 && fabs(gx[0][0] - pow(a[0], PASSES)) < 1e-12,
            "a WHILE of cap 40 (windows of 16) with a launch and a copy in its body, 37 passes: bit for bit the gradients of the same 37 pairs written out, dJ/dx_0 = a^37");
    eg_graph_free(ctx, loop);
    eg_graph_free(ctx, chain);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, tk);
    release(r);
}

/* A WHILE of cap 40 (windows of 16), 37 passes: the body ticks the int plane n down, launches t = n x and copies t into x. The vjp of the launch reads
 * n by a Value link, so n is loop state the window checkpoints keep: dJ/dx_0 is the product of the n each pass read, n_0 - k for pass k = 1 .. 37. */
static void window_int_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    enum { PASSES = 37, CAP = 40 };
    double x[N], t[N], seed[N], gx[N], want[N];
    int32_t n[N], c[N];
    struct tensor tx, tt, ts, tg, tn, tc;
    for (int i = 0; i < N; ++i) {
        x[i] = 1.0 + 0.01 * i;
        t[i] = gx[i] = 0.0;
        seed[i] = 1.0;
        want[i] = 1.0;
        for (int k = 1; k <= PASSES; ++k) want[i] *= (double)(60 + i % 3 - k);
    }
    eg_plane *px = mk(r, &tx, N, x), *pt = mk(r, &tt, N, t), *ps = mk(r, &ts, N, seed), *pg = mk(r, &tg, N, gx);
    eg_plane *pn = mk_typed(r, &tn, N, n, kDLInt, 32), *pc = mk_i32(r, &tc, N, c);
    eg_plane *a1[] = { px, pn, pt }, *a2[] = { pn }, *a3[] = { pc };
    eg_plan *f = plan_with(r, u->iscale, 3, a1, NULL), *tn_plan = plan_with(r, u->tick, 1, a2, NULL), *tk = plan_with(r, u->tick, 1, a3, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 1, u->iscale_vjp } };
    eg_graph* g = NULL;
    int ok = f && tn_plan && tk && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, CAP) == EG_OK && eg_launch(ctx, tn_plan, NULL) == EG_OK &&
             eg_launch(ctx, f, NULL) == EG_OK && eg_copy(ctx, pt, px) == EG_OK && eg_launch(ctx, tk, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
             end_diff(ctx, 1, vjps, &g) == EG_OK;
    for (int i = 0; i < N; ++i) {
        n[i] = 60 + i % 3;
        c[i] = PASSES;
    }
    up(r);
    eg_plane *in[] = { px }, *gr[] = { pg };
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, px, ps, 1, in, gr) == EG_OK;
    down(r);
    verdict(r, ok && close_rel(gx, want, N, 1e-12),
            "a WHILE of cap 40 (windows of 16), 37 passes, whose body ticks an int plane n and launches t = n x: dJ/dx_0 = the product of the n each pass read");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, tn_plan);
    eg_plan_free(ctx, tk);
    release(r);
}

static void leaf_rows(struct rig* r, const struct units* u) {
    copy_row(r, u, 0);
    copy_row(r, u, 1);
    execution_order_row(r, u, 0);
    execution_order_row(r, u, 1);
    reorder_gather_row(r);
    reduce_row(r, u);
    max_reduce_row(r, u);
    fft_row(r, EG_FFT_C2C, 0, EG_FFT_NORM_BACKWARD, 8, 1, "a C2C forward transform (backward norm, n = 8)");
    fft_row(r, EG_FFT_C2C, 1, EG_FFT_NORM_BACKWARD, 8, 0, "a C2C inverse transform (backward norm, 1/n)");
    fft_row(r, EG_FFT_C2C, 0, EG_FFT_NORM_FORWARD, 8, 0, "a C2C forward transform (forward norm, 1/n)");
    fft_row(r, EG_FFT_C2C, 0, EG_FFT_NORM_ORTHO, 7, 0, "a C2C forward transform (ortho norm, n = 7)");
    fft_row(r, EG_FFT_R2C, 0, EG_FFT_NORM_BACKWARD, 8, 1, "an R2C transform (n = 8, half spectrum of 5 bins)");
    fft_row(r, EG_FFT_R2C, 0, EG_FFT_NORM_ORTHO, 7, 0, "an R2C transform (ortho norm, n = 7)");
    fft_row(r, EG_FFT_C2R, 0, EG_FFT_NORM_BACKWARD, 8, 1, "a C2R transform (n = 8)");
    fft_row(r, EG_FFT_C2R, 0, EG_FFT_NORM_FORWARD, 7, 0, "a C2R transform (forward norm, n = 7)");
    gemm_row(r, 0, "");
    gemm_row(r, EG_GEMM_TRANS_A | EG_GEMM_TRANS_B | EG_GEMM_TRANS_C, " with every operand transposed");
    gemm_row(r, EG_GEMM_TRANS_A, " with A transposed");
    gemm_row(r, EG_GEMM_TRANS_B | EG_GEMM_TRANS_C, " with B and C transposed");
    gemm_row(r, EG_GEMM_ACCUMULATE | EG_GEMM_TRANS_A, " that accumulates, with A transposed");
    window_gemm_row(r, u);
    window_copy_row(r, u);
}


/* ---- an int plane a vjp reads by a VALUE link: kept as a primal, never given an adjoint ----------------------------------------------- */

/* y = n x with n an int32 per-sample plane the kernel and its vjp's Value link read: dJ/dx = n, the closed form. With @p overwritten an eg_copy after the
 * launch puts other values in n: the reverse still reads the n the launch read (the graph copied it before the overwrite). An int plane in inputs is refused. */
static void int_read_row(struct rig* r, const struct units* u, int overwritten) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], seed[N], gx[N], want[N];
    int32_t n[N], later[N];
    struct tensor tx, ty, ts, tg, tn, tl;
    for (int i = 0; i < N; ++i) {
        x[i] = 0.5 + 0.25 * i;
        seed[i] = 1.0;
        n[i] = 2 + i % 5;
        later[i] = 100 + i;
        want[i] = (double)n[i];
        gx[i] = y[i] = 0.0;
    }
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y), *ps = mk(r, &ts, N, seed), *pg = mk(r, &tg, N, gx);
    eg_plane *pn = mk_typed(r, &tn, N, n, kDLInt, 32), *pl = mk_typed(r, &tl, N, later, kDLInt, 32);
    eg_plane* a[] = { px, pn, py };
    eg_plan* f = plan_with(r, u->iscale, 3, a, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->iscale_vjp } };
    eg_graph *g = NULL, *none = NULL;
    up(r);
    int ok = f && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && (!overwritten || eg_copy(ctx, pl, pn) == EG_OK) && end_diff(ctx, 1, vjps, &g) == EG_OK;
    eg_plane *in[] = { px }, *gr[] = { pg }, *int_in[] = { pn };
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, py, ps, 1, in, gr) == EG_OK;
    down(r);
    verdict(r, ok && close_to(gx, want, N) && (!overwritten || n[N - 1] == later[N - 1]),
            overwritten ? "eg_graph_reverse of y = n x with n overwritten by a later eg_copy: dJ/dx = the n the launch read (the copy kept before the overwrite)"
                        : "eg_graph_reverse of y = n x with n an int32 plane read by the kernel and by its vjp's Value link: dJ/dx = n");
    if (!overwritten)
        verdict(r, ok && refused(reverse(ctx, g, py, ps, 1, int_in, gr), EG_BAD_REQUEST, ctx, "not a float plane"),
                "an int32 plane listed in inputs is still refused BAD_REQUEST by name");
    (void)none;
    if (g) eg_graph_free(ctx, g);
    if (f) eg_plan_free(ctx, f);
    release(r);
}

/* y = w x with the vjp whose gradient of the shared parameter w is a Kahan sum over samples kept by a companion plane eagle makes (scale_vjp_comp). Through a recorded
 * graph the gradient of w is bit for bit what the same vjp unit gives launched outside any graph (same data, same code), and the closed form sum x_i within rounding. */
static void companion_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], w[1] = { 1.7 }, y[N], seed[N], gx[N], gw[1] = { 0.0 }, ox[N], ow[1] = { 0.0 }, want_x[N], want_w[1] = { 0.0 };
    struct tensor tx, tw, ty, ts, tgx, tgw, tox, tow;
    for (int i = 0; i < N; ++i) {
        x[i] = 0.1 * (i + 1) + 1e-9 * i;
        seed[i] = 1.0 + 0.5 * (i % 3);
        want_x[i] = w[0] * seed[i];
        want_w[0] += x[i] * seed[i];
        y[i] = gx[i] = ox[i] = 0.0;
    }
    eg_plane *px = mk(r, &tx, N, x), *pw = mk(r, &tw, 1, w), *py = mk(r, &ty, N, y), *ps = mk(r, &ts, N, seed), *pgx = mk(r, &tgx, N, gx), *pgw = mk(r, &tgw, 1, gw);
    eg_plane *pox = mk(r, &tox, N, ox), *pow_ = mk(r, &tow, 1, ow);
    eg_plane* a[] = { px, pw, py };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    /* the same vjp unit launched outside any graph: x, w, bar_y, bar_x, bar_w (the companion is eagle's) */
    struct eg_plan_desc pd;
    memset(&pd, 0, sizeof(pd));
    pd.struct_size = sizeof(pd);
    pd.unit = u->scale_vjp_comp;
    pd.structure = r->device ? EG_STRUCTURE_DEVICE : EG_STRUCTURE_HOST_SERIAL;
    pd.policy = EG_REDUCE_COMPENSATED;
    pd.n_samples = N;
    eg_plan* vp = NULL;
    eg_plane* vplanes[] = { px, pw, ps, pox, pow_ };
    const int32_t vslots[] = { 0, 1, 2, 3, 4 };
    struct eg_bind_desc vb;
    memset(&vb, 0, sizeof(vb));
    vb.struct_size = sizeof(vb);
    vb.n_planes = 5;
    vb.plane_slots = vslots;
    vb.planes = vplanes;
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp_comp } };
    eg_graph* g = NULL;
    eg_plane *in[] = { px, pw }, *gr[] = { pgx, pgw };
    up(r);
    int ok = f && eg_plan_new(ctx, &pd, &vp) == EG_OK && eg_bind(ctx, vp, &vb) == EG_OK && eg_launch(ctx, vp, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && end_diff(ctx, 1, vjps, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK &&
         reverse(ctx, g, py, ps, 2, in, gr) == EG_OK;
    down(r);
    verdict(r, ok && memcmp(gw, ow, sizeof(gw)) == 0 && memcmp(gx, ox, sizeof(gx)) == 0,
            "a vjp with a companion plane (a Kahan-summed gradient of a shared parameter) through a recorded DIFF graph: bit for bit the same vjp launched outside any graph");
    verdict(r, ok && close_rel(gw, want_w, 1, 1e-12) && close_rel(gx, want_x, N, 1e-14), "the same gradients equal the closed form: dJ/dw = sum x_i s_i, dJ/dx_i = w s_i");
    if (g) eg_graph_free(ctx, g);
    if (vp) eg_plan_free(ctx, vp);
    if (f) eg_plan_free(ctx, f);
    release(r);
}

/* acc[key[i]] += x[i] with the per-key sum compensated through a companion
 * plane eagle makes (kadd), recorded EG_RECORD_DIFF, replayed twice and
 * reversed: dJ/dx_i = bar[key_i]. The primal is bit for bit two eager launches
 * of a second plan of the same unit, and twice the sum of each key. */
static void keyed_companion_row(struct rig* r, const struct units* u)
{
    eg_ctx* ctx    = r->ctx;
    int32_t key[N] = { 0, 2, 1, 0, 2, 2, 1 };
    double x[N], bar[3] = { 1.25, -0.5, 3.5 }, acc[3] = { 0 }, eager[3] = { 0 },
                 sum[3] = { 0 }, gx[N], want[N];
    struct tensor tx, tk, ta, te, ts, tg;
    for (int i = 0; i < N; ++i) {
        x[i]    = 0.1 * (i + 1) + 1e-9 * i;
        want[i] = bar[key[i]];
        sum[key[i]] += 2.0 * x[i];
        gx[i] = 0.0;
    }
    eg_plane *px = mk(r, &tx, N, x), *pk = mk_i32(r, &tk, N, key),
             *pa = mk(r, &ta, 3, acc), *pe = mk(r, &te, 3, eager),
             *ps = mk(r, &ts, 3, bar), *pg = mk(r, &tg, N, gx);
    eg_plane *a1[] = { px, pk, pa }, *a2[] = { px, pk, pe };
    eg_plan *f                      = plan_with(r, u->kadd, 3, a1, NULL),
            *e                      = plan_with(r, u->kadd, 3, a2, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->kadd_vjp } };
    eg_graph* g                     = NULL;
    eg_plane *in[] = { px }, *gr[] = { pg };
    up(r);
    int ok = f && e && eg_launch(ctx, e, NULL) == EG_OK
        && eg_launch(ctx, e, NULL) == EG_OK && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, f, NULL) == EG_OK
        && end_diff(ctx, 1, vjps, &g) == EG_OK;
    if (!ok)
        reason_has(ctx, "\x01"), eg_record_abort(ctx);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK
        && eg_graph_launch(ctx, g) == EG_OK
        && reverse(ctx, g, pa, ps, 1, in, gr) == EG_OK;
    down(r);
    verdict(r, ok && memcmp(gx, want, sizeof(gx)) == 0,
        "a keyed add with a companion plane recorded EG_RECORD_DIFF, replayed "
        "twice and reversed: dJ/dx_i = bar[key_i] exactly");
    verdict(r,
        ok && memcmp(acc, eager, sizeof(acc)) == 0
            && close_rel(acc, sum, 3, 1e-14),
        "the recorded keyed add's values after two replays are bit for bit two "
        "eager launches, and twice the sum of each key");
    if (g)
        eg_graph_free(ctx, g);
    if (f)
        eg_plan_free(ctx, f);
    if (e)
        eg_plan_free(ctx, e);
    release(r);
}

/* A launch with a companion plane in a windowed WHILE is refused by
 * EG_RECORD_DIFF by name, when the tape is planned, and the recording stays
 * open: v = w x is recorded after the refusal and the plain end replays the
 * loop (4 passes, so acc[k] = 4 sum of x over key k) and v. */
static void while_companion_refusal_row(struct rig* r, const struct units* u)
{
    eg_ctx* ctx    = r->ctx;
    int32_t key[N] = { 0, 2, 1, 0, 2, 2, 1 }, c[N];
    double x[N], w[1], v[N], acc[3] = { 0 }, want_v[N], want_acc[3] = { 0 };
    struct tensor tx, tk, tw, tv, ta, tc;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) {
        c[i]      = 1;
        v[i]      = 0.0;
        want_v[i] = 1.7 * x[i];
        want_acc[key[i]] += 4.0 * x[i];
    }
    eg_plane *px = mk(r, &tx, N, x), *pk = mk_i32(r, &tk, N, key),
             *pw = mk(r, &tw, 1, w), *pv = mk(r, &tv, N, v),
             *pa = mk(r, &ta, 3, acc), *pc = mk_i32(r, &tc, N, c);
    eg_plane *a1[] = { px, pk, pa }, *a2[] = { px, pw, pv };
    eg_plan *f                      = plan_with(r, u->kadd, 3, a1, NULL),
            *h                      = plan_with(r, u->scale, 3, a2, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->kadd_vjp } };
    eg_graph *g = NULL, *plain = NULL;
    up(r);
    int ok = f && h && pc && eg_record_begin(ctx) == EG_OK
        && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, 4) == EG_OK
        && eg_launch(ctx, f, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK;
    ok = ok
        && refused(end_diff(ctx, 1, vjps, &g), EG_NOT_WRITTEN, ctx,
            "in a WHILE body has a companion plane")
        && g == NULL && eg_launch(ctx, h, NULL) == EG_OK
        && eg_record_end(ctx, NULL, &plain) == EG_OK
        && eg_graph_launch(ctx, plain) == EG_OK;
    down(r);
    verdict(r,
        ok && close_rel(acc, want_acc, 3, 1e-14) && close_to(v, want_v, N),
        "EG_RECORD_DIFF over a launch with a companion plane in a WHILE body "
        "is refused NOT_WRITTEN by name; the recording stays open, takes one "
        "more launch and the plain end replays both");
    ok = eg_record_begin(ctx) == EG_OK
        && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, 4) == EG_OK
        && eg_launch(ctx, f, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK
        && refused(end_diff(ctx, 1, vjps, &g), EG_NOT_WRITTEN, ctx,
            "in a WHILE body has a companion plane")
        && eg_record_abort(ctx) == EG_OK;
    verdict(r, ok, "eg_record_abort after that refusal discards the recording");
    if (plain)
        eg_graph_free(ctx, plain);
    if (f)
        eg_plan_free(ctx, f);
    if (h)
        eg_plan_free(ctx, h);
    release(r);
}

static void int_read_rows(struct rig* r, const struct units* u) {
    companion_row(r, u);
    keyed_companion_row(r, u);
    while_companion_refusal_row(r, u);
    int_read_row(r, u, 0);
    int_read_row(r, u, 1);
    window_int_row(r, u);
}

/* ---- slice 3c: runs of recorded runners in a recording --------------------------------------------------------------------- */

#define LN 37
#define LSTEPS 10
static const double LA = 0.5, LB = 0.25;

/* The runner fixture's step x <- a x + b, t <- t + 1, a sample finishing when t reaches its T, over LN samples, with its state planes. */
#define LNMAX 4200    /* the most samples a lin batch holds: the reorder rows run over 4100, above the reorder threshold */
struct lin {
    int n;                /* the samples of this batch (the rig's n_samples, else LN) */
    double x[LNMAX], x0[LNMAX], t[LNMAX], T[LNMAX];
    uint8_t done[LNMAX];
    struct tensor tx, tt, tT, td;
    eg_plane *px, *pt, *pT, *pd;
    eg_plan* plan;
    eg_runner* runner;
};

struct run_units {
    eg_unit *lin, *twin, *vjp;
    int active;       /* the runner reads an active set (every 4 steps) */
    int reorder;      /* ... and reorders its planes (EG_RUN_REORDER, theta 0.5) */
};

static eg_unit* load_run_unit(struct rig* r, const char* name, uint8_t byte) {
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = name;
    memset(ref.digest, byte, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = r->run_lib;
    d.unit = &ref;
    eg_unit* u = NULL;
    return eg_unit_load(r->ctx, &d, &u) == EG_OK ? u : NULL;
}

/* Put the samples back at the start of a batch: x at its first value, t at zero, none finished. */
static void lin_restart(struct lin* l, int stride_for_T) {
    for (int i = 0; i < l->n; ++i) {
        l->x[i] = l->x0[i];
        l->t[i] = 0.0;
        l->done[i] = 0;
        l->T[i] = 1.0 + (double)((i * stride_for_T) % LSTEPS);
    }
}

/* Put x and t back as they were and leave the finished marks to the run: a replay of the graph clears them itself. */
static void lin_rewind(struct lin* l) {
    for (int i = 0; i < l->n; ++i) {
        l->x[i] = l->x0[i];
        l->t[i] = 0.0;
    }
}

/* A lin batch with a runner: recorded (the twin and the step vjp derived, window 1) or plain. Its planes belong to the row's rig. */
static int lin_planes(struct rig* r, const struct run_units* ru, struct lin* l, int stride_for_T);
static int lin_runner(struct rig* r, const struct run_units* ru, struct lin* l, int recorded, eg_unit* twin, int64_t window, eg_graph* step);
static int lin_make(struct rig* r, const struct run_units* ru, struct lin* l, int stride_for_T, int recorded) {
    return lin_planes(r, ru, l, stride_for_T) && lin_runner(r, ru, l, recorded, ru->twin, 1, NULL);
}

/* The lin batch's planes and plan, with no runner yet. */
static int lin_planes(struct rig* r, const struct run_units* ru, struct lin* l, int stride_for_T) {
    l->n = r->n_samples != 0 ? (int)r->n_samples : LN;
    for (int i = 0; i < l->n; ++i) l->x0[i] = 1.0 + i / 8.0;
    lin_restart(l, stride_for_T);
    tensor_fill(&l->tx, l->n, l->x, kDLFloat, 64);
    tensor_fill(&l->tt, l->n, l->t, kDLFloat, 64);
    tensor_fill(&l->tT, l->n, l->T, kDLFloat, 64);
    tensor_fill(&l->td, l->n, l->done, kDLBool, 8);
    if (r->device) {    /* device planes beside their host arrays: the row copies up before a launch and down before it reads */
        l->px = mk(r, &l->tx, l->n, l->x);
        l->pt = mk(r, &l->tt, l->n, l->t);
        l->pT = mk(r, &l->tT, l->n, l->T);
        l->pd = mk_typed(r, &l->td, l->n, l->done, kDLBool, 8);
        if (l->px == NULL || l->pt == NULL || l->pT == NULL || l->pd == NULL) return 0;
    } else {
        struct tensor* ts[] = { &l->tx, &l->tt, &l->tT, &l->td };
        eg_plane** ps[] = { &l->px, &l->pt, &l->pT, &l->pd };
        for (int k = 0; k < 4; ++k) {
            ts[k]->managed.dl_tensor.device.device_type = kDLCPU;
            *ps[k] = NULL;
            if (eg_plane_wrap(r->ctx, &ts[k]->managed, ps[k]) != EG_OK) return 0;
            r->handle[r->n_planes] = *ps[k];
            r->host[r->n_planes++] = NULL;
        }
    }
    struct eg_plan_desc pd;
    memset(&pd, 0, sizeof(pd));
    pd.struct_size = sizeof(pd);
    pd.unit = ru->lin;
    pd.structure = r->device ? EG_STRUCTURE_DEVICE : EG_STRUCTURE_HOST_SERIAL;
    pd.policy = EG_REDUCE_COMPENSATED;
    pd.n_samples = l->n;
    if (eg_plan_new(r->ctx, &pd, &l->plan) != EG_OK) return 0;
    const int32_t slots[] = { 0, 1, 2, 4 }, us[] = { 5, 6 };
    eg_plane* const planes[] = { l->px, l->pt, l->pd, l->pT };
    const eg_value_kind uk[] = { EG_VALUE_REAL, EG_VALUE_REAL };
    const eg_value uv[]      = { { .r = LA }, { .r = LB } };
    struct eg_bind_desc b;
    memset(&b, 0, sizeof(b));
    b.struct_size = sizeof(b);
    b.n_planes = 4;
    b.plane_slots = slots;
    b.planes = planes;
    b.n_uniforms = 2;
    b.uniform_slots = us;
    b.uniform_kinds  = uk;
    b.uniform_values = uv;
    return eg_bind(r->ctx, l->plan, &b) == EG_OK;
}

/* The runner over the lin plan: recorded with @p twin (its tape window @p window) or plain, with @p step as its step graph when given. */
static int lin_runner_steps(struct rig* r, const struct run_units* ru, struct lin* l, int recorded, eg_unit* twin, int64_t window, eg_graph* step, int64_t steps) {
    struct eg_runner_desc d = runner_desc(&l->plan, steps);
    const eg_derived_role roles[2] = { EG_DERIVED_TAPE, EG_DERIVED_STEP_VJP };
    eg_unit* const units[2] = { twin, ru->vjp };
    if (recorded) {
        d.flags = EG_RUN_RECORD;
        d.n_derived = 2;
        d.derived_roles = roles;
        d.derived_units = units;
        d.window = window;
    }
    d.step_graphs
        = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, step },
        d.n_step_graphs = step != NULL;
    if (ru->active) d.every = 4;
    if (ru->reorder) d.flags |= EG_RUN_REORDER, d.reorder_theta = 0.5;
    return eg_runner_new(r->ctx, &d, &l->runner) == EG_OK;
}

static int lin_runner(struct rig* r, const struct run_units* ru, struct lin* l, int recorded, eg_unit* twin, int64_t window, eg_graph* step) {
    return lin_runner_steps(r, ru, l, recorded, twin, window, step, LSTEPS);
}

static void lin_free(struct rig* r, struct lin* l) {
    eg_runner_free(r->ctx, l->runner);
    eg_plan_free(r->ctx, l->plan);
}

/* After k steps from x0: x_k and dx_k/dx_0 = a^k. */
static void lin_closed(double x0, int steps, double* xk, double* dx0) {
    double x = x0, p = 1.0;
    for (int j = 0; j < steps; ++j) {
        x = LA * x + LB;
        p *= LA;
    }
    *xk = x;
    *dx0 = p;
}
static int lin_steps(int i, int stride_for_T) { return 1 + (i * stride_for_T) % LSTEPS; }

/* y = w x_k after a recorded run of x: the gradients of J = sum y through the run (eg_reverse of its runner) and the launch's vjp against the
 * composed closed form (dJ/dx_0 = w a^k per sample, dJ/dw = sum x_k); then a second launch of the graph from the start gives the same gradients
 * (each replay restarts the run), and the same recording ended plain also runs the run again at its second launch. */
static void run_launch_row(struct rig* r, const struct units* u, const struct run_units* ru) {
    eg_ctx* ctx = r->ctx;
    struct lin l;
    double y[LN], w[1] = { 1.7 }, seed[LN], gx[2][LN], gw[2][1], want_gx[LN], want_y[LN], want_xk[LN], want_gw = 0.0;
    struct tensor ty, tw, tseed, tgx[2], tgw[2];
    for (int i = 0; i < LN; ++i) seed[i] = 1.0;
    memset(y, 0, sizeof(y));
    r->n_samples = LN;
    int ok = lin_make(r, ru, &l, 7, 1);
    eg_plane *py = mk(r, &ty, LN, y), *pw = mk(r, &tw, 1, w), *ps = mk(r, &tseed, LN, seed);
    eg_plane *pgx[2] = { mk(r, &tgx[0], LN, gx[0]), mk(r, &tgx[1], LN, gx[1]) }, *pgw[2] = { mk(r, &tgw[0], 1, gw[0]), mk(r, &tgw[1], 1, gw[1]) };
    eg_plane* a[] = { l.px, pw, py };
    eg_plan* f = ok ? plan_with(r, u->scale, 3, a, NULL) : NULL;
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* g = NULL;
    ok = ok && f && eg_record_begin(ctx) == EG_OK && eg_run(ctx, l.runner, NULL) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && end_diff(ctx, 1, vjps, &g) == EG_OK;
    for (int i = 0; i < LN; ++i) {
        double xk, dx;
        lin_closed(l.x0[i], lin_steps(i, 7), &xk, &dx);
        want_gx[i] = w[0] * dx;
        want_y[i] = w[0] * xk;
        want_xk[i] = xk;
        want_gw += xk;
    }
    eg_plane *in[] = { l.px, pw }, *gr0[] = { pgx[0], pgw[0] }, *gr1[] = { pgx[1], pgw[1] };
    up(r);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK;
    down(r);
    ok = ok && close_to(y, want_y, LN) && reverse(ctx, g, py, ps, 2, in, gr0) == EG_OK;
    down(r);
    verdict(r, ok && close_rel(gx[0], want_gx, LN, 1e-12) && close_rel(gw[0], &want_gw, 1, 1e-12),
            "eg_graph_reverse through a recorded run then a launch (y = w x_k): dJ/dx_0 = w a^k per sample and dJ/dw = sum x_k, the composed closed form");
    lin_rewind(&l);
    up(r);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK;
    down(r);
    ok = ok && close_to(y, want_y, LN) && reverse(ctx, g, py, ps, 2, in, gr1) == EG_OK;
    down(r);
    verdict(r, ok && memcmp(gx[0], gx[1], sizeof(gx[0])) == 0 && memcmp(gw[0], gw[1], sizeof(gw[0])) == 0,
            "a second eg_graph_launch restarts the run from the start of its batch: the second eg_graph_reverse gives the first one's gradients, bit for bit");
    eg_graph_free(ctx, g);
    eg_graph* plain = NULL;
    const double xtol = r->device ? 1e-12 : 0.0;    /* the host's run is the closed form bit for bit; the device's step may fuse its multiply-add */
    lin_restart(&l, 7);
    up(r);
    ok = ok && l.runner && eg_record_begin(ctx) == EG_OK && eg_run(ctx, l.runner, NULL) == EG_OK && eg_record_end(ctx, NULL, &plain) == EG_OK &&
         eg_graph_launch(ctx, plain) == EG_OK;
    down(r);
    int ran_twice = ok;
    for (int i = 0; ran_twice && i < LN; ++i) ran_twice = fabs(l.x[i] - want_xk[i]) <= xtol * (1.0 + fabs(want_xk[i]));
    lin_rewind(&l);
    up(r);
    ran_twice = ran_twice && eg_graph_launch(ctx, plain) == EG_OK;
    down(r);
    for (int i = 0; ran_twice && i < LN; ++i) ran_twice = fabs(l.x[i] - want_xk[i]) <= xtol * (1.0 + fabs(want_xk[i])) && l.done[i];
    verdict(r, ran_twice, "a plain graph with a recorded run runs the run again at its second launch (a replay is a restart)");
    eg_graph_free(ctx, plain);
    if (f) eg_plan_free(ctx, f);
    lin_free(r, &l);
    release(r);
    r->n_samples = 0;
}

/* A recorded runner run once and then left live: eg_ctx_free (at the end of the
 * test) must free its record and its inner plans along with it. The oracle is a
 * leak checker over this binary (valgrind, or leaks --atExit): a record the
 * close does not free is reported there. */
static void run_abandoned_row(struct rig* r, const struct run_units* ru)
{
    static struct lin l; // its tensors back planes that outlive this call,
                         // until the context closes
    r->n_samples = LN;
    struct eg_run_report report;
    memset(&report, 0, sizeof(report));
    report.struct_size = sizeof(report);
    int ok             = lin_make(r, ru, &l, 7, 1)
        && eg_run(r->ctx, l.runner, &report) == EG_OK;
    if (l.plan)
        eg_plan_free(r->ctx, l.plan);
    release(r);
    r->n_samples = 0;
    verdict(r, ok,
        "a recorded runner run once and left live is closed with its context "
        "(its record is freed there)");
}

/* Two runs of two runners in one graph with a launch between: x1 -run-> scale -> x2 -run-> J = sum x2, dJ/dx1_i against central differences of J through the graph. */
static void phase_row(struct rig* r, const struct units* u, const struct run_units* ru) {
    eg_ctx* ctx = r->ctx;
    struct lin a, b;
    double w[1] = { 1.3 }, seed[LN], gx[LN], gw[1], want_fd[LN], fd_w = 0.0;
    struct tensor tw, tseed, tgx, tgw;
    for (int i = 0; i < LN; ++i) seed[i] = 1.0;
    r->n_samples = LN;
    int ok = lin_make(r, ru, &a, 7, 1) && lin_make(r, ru, &b, 3, 1);
    eg_plane *pw = mk(r, &tw, 1, w), *ps = mk(r, &tseed, LN, seed), *pgx = mk(r, &tgx, LN, gx), *pgw = mk(r, &tgw, 1, gw);
    eg_plane* sa[] = { a.px, pw, b.px };
    eg_plan* f = ok ? plan_with(r, u->scale, 3, sa, NULL) : NULL;
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* g = NULL;
    ok = ok && f && eg_record_begin(ctx) == EG_OK && eg_run(ctx, a.runner, NULL) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK &&
         eg_run(ctx, b.runner, NULL) == EG_OK && end_diff(ctx, 1, vjps, &g) == EG_OK;
    eg_plane *in[] = { a.px, pw }, *gr[] = { pgx, pgw };
    up(r);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, b.px, ps, 2, in, gr) == EG_OK;
    down(r);
    /* J(x1_i, w) through the whole graph, from the start of both batches */
    const double h = 0.5;
    for (int pass = 0; ok && pass <= LN; ++pass) {         /* passes 0 .. LN - 1: sample pass of x1; pass LN: w */
        double jp[2] = { 0.0, 0.0 };
        for (int side = 0; ok && side < 2; ++side) {
            lin_rewind(&a);
            lin_rewind(&b);
            double wv = w[0];
            if (pass < LN) a.x[pass] += side == 0 ? h : -h;
            else wv += side == 0 ? 0.25 : -0.25;
            w[0] = wv;
            up(r);
            ok = eg_graph_launch(ctx, g) == EG_OK;
            down(r);
            for (int i = 0; i < LN; ++i) jp[side] += b.x[i];
            w[0] = 1.3;
        }
        if (pass < LN) want_fd[pass] = (jp[0] - jp[1]) / (2.0 * h);
        else fd_w = (jp[0] - jp[1]) / 0.5;
    }
    verdict(r, ok && close_rel(gx, want_fd, LN, 1e-9) && close_rel(gw, &fd_w, 1, 1e-9),
            "eg_graph_reverse through run, launch, run (two recorded runners): dJ/dx_0 and dJ/dw against central differences of the whole graph");
    eg_graph_free(ctx, g);
    if (f) eg_plan_free(ctx, f);
    lin_free(r, &a);
    lin_free(r, &b);
    release(r);
    r->n_samples = 0;
}

/* A run in an IF arm: when the arm ran the gradients are the run's, when it did not they pass through the launch alone (dJ/dx = w). */
static void run_if_row(struct rig* r, const struct units* u, const struct run_units* ru) {
    eg_ctx* ctx = r->ctx;
    for (int taken = 0; taken < 2; ++taken) {
        struct lin l;
        double y[LN], w[1] = { 1.7 }, seed[LN], gx[LN], want[LN];
        int32_t flag[1] = { taken };
        struct tensor ty, tw, tseed, tgx, tf;
        for (int i = 0; i < LN; ++i) seed[i] = 1.0;
        r->n_samples = LN;
        int ok = lin_make(r, ru, &l, 7, 1);
        eg_plane *py = mk(r, &ty, LN, y), *pw = mk(r, &tw, 1, w), *ps = mk(r, &tseed, LN, seed), *pgx = mk(r, &tgx, LN, gx), *pf = mk_i32(r, &tf, 1, flag);
        eg_plane* a[] = { l.px, pw, py };
        eg_plan* f = ok ? plan_with(r, u->scale, 3, a, NULL) : NULL;
        const struct eg_node_vjp vjps[]
            = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
        eg_graph* g = NULL;
        ok = ok && f && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_IF, 0, pf, 0, 0) == EG_OK && eg_run(ctx, l.runner, NULL) == EG_OK &&
             eg_record_cond_end(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && end_diff(ctx, 1, vjps, &g) == EG_OK;
        for (int i = 0; i < LN; ++i) {
            double xk, dx;
            lin_closed(l.x0[i], lin_steps(i, 7), &xk, &dx);
            want[i] = w[0] * (taken ? dx : 1.0);
        }
        eg_plane *in[] = { l.px }, *gr[] = { pgx };
        ok = ok && eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, py, ps, 1, in, gr) == EG_OK;
        verdict(r, ok && close_rel(gx, want, LN, 1e-12),
                taken ? "a recorded run in an IF arm that ran: dJ/dx_0 = w a^k, the run's reverse"
                      : "a recorded run in an IF arm that did not run: its read planes' adjoints pass through, dJ/dx = w");
        eg_graph_free(ctx, g);
        if (f) eg_plan_free(ctx, f);
        lin_free(r, &l);
        release(r);
        r->n_samples = 0;
    }
}

/* The refusals of a run leaf, each by name; every one leaves the recording open. */
static void run_refusal_row(struct rig* r, const struct run_units* ru) {
    eg_ctx* ctx = r->ctx;
    struct lin plain, rec;
    r->n_samples = LN;
    int ok = lin_make(r, ru, &plain, 7, 0) && lin_make(r, ru, &rec, 7, 1);
    eg_graph *none = NULL, *open = NULL;
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_run(ctx, plain.runner, NULL) == EG_OK;
    verdict(r, ok && refused(end_diff(ctx, 0, NULL, &none), EG_NOT_WRITTEN, ctx, "needs EG_RUN_RECORD to be reversed") && eg_record_end(ctx, NULL, &open) == EG_OK,
            "eg_record_end with EG_RECORD_DIFF over the run of a runner made without EG_RUN_RECORD: refused NOT_WRITTEN by name");
    eg_graph_free(ctx, open);
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_run(ctx, rec.runner, NULL) == EG_OK && eg_run(ctx, rec.runner, NULL) == EG_OK;
    verdict(r, ok && refused(end_diff(ctx, 0, NULL, &none), EG_BAD_REQUEST, ctx, "record the second run with a second runner") && eg_record_end(ctx, NULL, &open) == EG_OK,
            "eg_record_end with EG_RECORD_DIFF over one runner run twice: refused BAD_REQUEST, naming the way out");
    eg_graph_free(ctx, open);
    lin_free(r, &plain);
    lin_free(r, &rec);
    release(r);
    r->n_samples = 0;
}

/* A host recording keeps a run inside a WHILE and refuses it at the end of a DIFF recording. */
static void run_while_row(struct rig* r, const struct run_units* ru) {
    eg_ctx* ctx = r->ctx;
    struct lin rec;
    int32_t cell[1] = { 1 };
    struct tensor tc;
    r->n_samples = LN;
    int ok = lin_make(r, ru, &rec, 7, 1);
    eg_plane* pc = mk_i32(r, &tc, 1, cell);
    eg_graph *none = NULL, *open = NULL;
    ok = ok && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, 3) == EG_OK && eg_run(ctx, rec.runner, NULL) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK;
    verdict(r, ok && refused(end_diff(ctx, 0, NULL, &none), EG_NOT_WRITTEN, ctx, "a phase count must be static") && eg_record_end(ctx, NULL, &open) == EG_OK,
            "eg_record_end with EG_RECORD_DIFF over a run inside a WHILE: refused NOT_WRITTEN with the static-count text");
    eg_graph_free(ctx, open);
    lin_free(r, &rec);
    release(r);
    r->n_samples = 0;
}

/* A recorded runner of host planes in a device recording is a host node of the capture, which the device tape does not cover: refused by name, the recording left open. */
static void device_run_refusal_row(struct rig* r, const struct run_units* ru) {
    eg_ctx* ctx = r->ctx;
    struct lin l;
    struct rig on_host = *r;    /* the runner of host planes on the device context */
    on_host.device = 0;
    on_host.n_planes = 0;
    r->n_samples = LN;
    on_host.n_samples = LN;
    eg_graph *none = NULL, *open = NULL;
    int ok = lin_make(&on_host, ru, &l, 7, 1) && eg_record_begin(ctx) == EG_OK && eg_run(ctx, l.runner, NULL) == EG_OK;
    verdict(r, ok && refused(end_diff(ctx, 0, NULL, &none), EG_NOT_WRITTEN, ctx, "runs on the host in a device recording") && eg_record_end(ctx, NULL, &open) == EG_OK,
            "eg_record_end with EG_RECORD_DIFF over the run of a host runner in a device recording: refused NOT_WRITTEN by name");
    eg_graph_free(ctx, open);
    lin_free(&on_host, &l);
    release(&on_host);
    r->n_samples = 0;
}

/* A run of a DEVICE runner is a step of the graph between two captures, so it cannot be a node inside a conditional arm, a fork branch or a WHILE:
 * each is refused NOT_WRITTEN by name at the call, the recording left open and usable (every arm still needs a launch of its own). */
static void device_run_scope_row(struct rig* r, const struct units* u, const struct run_units* ru) {
    eg_ctx* ctx = r->ctx;
    struct lin l;
    double x[LN], w[1] = { 1.7 }, y1[LN], y2[LN];
    int32_t flag[1] = { 1 };
    struct tensor tx, tw, ty1, ty2, tf;
    for (int i = 0; i < LN; ++i) x[i] = 1.0 + i;
    r->n_samples = LN;
    int ok = lin_make(r, ru, &l, 7, 1);
    eg_plane *px = mk(r, &tx, LN, x), *pw = mk(r, &tw, 1, w), *py1 = mk(r, &ty1, LN, y1), *py2 = mk(r, &ty2, LN, y2), *pf = mk_i32(r, &tf, 1, flag);
    eg_plane *s1[] = { px, pw, py1 }, *s2[] = { px, pw, py2 };
    eg_plan *f1 = ok ? plan_with(r, u->scale, 3, s1, NULL) : NULL, *f2 = ok ? plan_with(r, u->scale, 3, s2, NULL) : NULL;
    eg_graph* open = NULL;
    static const char scope[] = "inside a conditional arm, a fork branch or a WHILE";
    ok = ok && f1 && f2 && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_IF, 0, pf, 0, 0) == EG_OK;
    verdict(r, ok && refused(eg_run(ctx, l.runner, NULL), EG_NOT_WRITTEN, ctx, scope) && eg_launch(ctx, f1, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
                   eg_record_end(ctx, NULL, &open) == EG_OK,
            "the run of a device runner inside an IF arm: refused NOT_WRITTEN by name, the recording left open");
    eg_graph_free(ctx, open);
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK;
    verdict(r, ok && refused(eg_run(ctx, l.runner, NULL), EG_NOT_WRITTEN, ctx, scope) && eg_launch(ctx, f1, NULL) == EG_OK && eg_record_fork_branch(ctx) == EG_OK &&
                   eg_launch(ctx, f2, NULL) == EG_OK && eg_record_fork_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &open) == EG_OK,
            "the run of a device runner inside a fork branch: refused NOT_WRITTEN by name, the recording left open");
    eg_graph_free(ctx, open);
    ok = ok && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pf, 0, 3) == EG_OK;
    verdict(r, ok && refused(eg_run(ctx, l.runner, NULL), EG_NOT_WRITTEN, ctx, scope) && eg_launch(ctx, f1, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
                   eg_record_end(ctx, NULL, &open) == EG_OK,
            "the run of a device runner inside a WHILE: refused NOT_WRITTEN by name, the recording left open");
    eg_graph_free(ctx, open);
    if (f1) eg_plan_free(ctx, f1);
    if (f2) eg_plan_free(ctx, f2);
    lin_free(r, &l);
    release(r);
    r->n_samples = 0;
}

/* Run a, launch y1 = w a, run b, launch y2 = w a: a graph of three captures and two runs. Its description is the recording order on two levels (the
 * launches wait for run a, run b is free), and a plane rebound in the plans of both launches is re-applied in each capture. */
static void device_run_segments_row(struct rig* r, const struct units* u, const struct run_units* ru) {
    eg_ctx* ctx = r->ctx;
    struct lin a, b;
    double w[1] = { 1.7 }, x2[LN], y1[LN], y2[LN];
    struct tensor tw, tx2, ty1, ty2;
    r->n_samples = LN;
    int ok = lin_make(r, ru, &a, 7, 0) && lin_make(r, ru, &b, 3, 0);
    for (int i = 0; i < LN; ++i) x2[i] = 100.0 + i;
    eg_plane *pw = mk(r, &tw, 1, w), *px2 = mk(r, &tx2, LN, x2), *py1 = mk(r, &ty1, LN, y1), *py2 = mk(r, &ty2, LN, y2);
    eg_plane *s1[] = { a.px, pw, py1 }, *s2[] = { a.px, pw, py2 };
    eg_plan *f1 = ok ? plan_with(r, u->scale, 3, s1, NULL) : NULL, *f2 = ok ? plan_with(r, u->scale, 3, s2, NULL) : NULL;
    eg_graph* g = NULL;
    ok = ok && f1 && f2 && eg_record_begin(ctx) == EG_OK && eg_run(ctx, a.runner, NULL) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK &&
         eg_run(ctx, b.runner, NULL) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    struct eg_graph_description desc;
    memset(&desc, 0, sizeof(desc));
    desc.struct_size = sizeof(desc);
    const eg_gnode_kind kinds[] = { EG_GNODE_RUN, EG_GNODE_LAUNCH, EG_GNODE_RUN, EG_GNODE_LAUNCH };
    int described = ok && eg_graph_describe(ctx, g, &desc) == EG_OK && desc.n_nodes == 4 && desc.n_levels == 2;
    for (int i = 0; described && i < 4; ++i) {
        const struct eg_graph_node* n = &desc.nodes[i];
        described = n->kind == kinds[i] && n->parent == -1;
    }
    verdict(r, described, "eg_graph_describe of a device graph with two runs between launches: the four nodes in recording order (run, launch, run, launch), as for one capture");
    up(r);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK;
    down(r);
    double want1[LN], want2[LN];
    for (int i = 0; i < LN; ++i) {
        double xk, dx;
        lin_closed(a.x0[i], lin_steps(i, 7), &xk, &dx);
        want1[i] = w[0] * xk;
        want2[i] = w[0] * xk;
    }
    verdict(r, ok && close_rel(y1, want1, LN, 1e-12) && close_rel(y2, want2, LN, 1e-12),
            "a device graph of run, launch, run, launch replays in order: both launches read the state the first run left");
    struct eg_bind_desc rebind;
    memset(&rebind, 0, sizeof(rebind));
    rebind.struct_size = sizeof(rebind);
    const int32_t slot_x = 0;
    rebind.n_planes = 1;
    rebind.plane_slots = &slot_x;
    rebind.planes = &px2;
    ok = ok && eg_bind(ctx, f1, &rebind) == EG_OK && eg_bind(ctx, f2, &rebind) == EG_OK;
    lin_rewind(&a);
    lin_rewind(&b);
    up(r);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK;
    down(r);
    double wantx2[LN];
    for (int i = 0; i < LN; ++i) wantx2[i] = w[0] * x2[i];
    verdict(r, ok && close_rel(y1, wantx2, LN, 1e-12) && close_rel(y2, wantx2, LN, 1e-12),
            "a plane rebound in the plans of two captures of one device graph: the next launch reads the new plane in both");
    eg_graph_free(ctx, g);
    if (f1) eg_plan_free(ctx, f1);
    if (f2) eg_plan_free(ctx, f2);
    lin_free(r, &a);
    lin_free(r, &b);
    release(r);
    r->n_samples = 0;
}

/* ---- a runner's step graph in a recorded run, reversed per step ------------------------------------------------------------------------------ */

/* The whole run as the model: per global step the graph (x <- w x, or with @p mixing x <- (sum x) x: a graph that mixes samples), then the lin step
 * x <- a x + b for the samples still live (sample i takes T_i steps), the graph running over every sample at every step, stopped or not. */
static void step_model(const double* x0, int mixing, double w, double a, double b, double* x, int n) {
    const int steps = LSTEPS;
    static double t[LNMAX];
    for (int i = 0; i < n; ++i) x[i] = x0[i], t[i] = 0.0;
    for (int j = 0; j < steps; ++j) {
        double s = 0.0;
        if (mixing == 4)    /* two graphs: the scaling first, then the mixing one */
            for (int i = 0; i < n; ++i) x[i] *= w;
        for (int i = 0; i < n; ++i) s += (1.0 / 80.0) * x[i];
        for (int i = 0; i < n; ++i) {
            if (mixing == 3) x[i] = w * t[i];    /* the graph writes the state from the time plane */
            else x[i] = (mixing ? s : w) * x[i];
            if (j < lin_steps(i, 7)) {
                x[i] = a * x[i] + b;
                t[i] += 1.0;
            }
        }
    }
}
static double step_model_j(const double* x0, int mixing, double w, double a, double b, int n) {
    static double x[LNMAX];
    double j = 0.0;
    step_model(x0, mixing, w, a, b, x, n);
    for (int i = 0; i < n; ++i) j += x[i];
    return j;
}

/* One recorded run with a step graph (a launch y = w x then y copied into x; with @p mixing a sum of x into w first), its reverse, and the gradients against
 * central differences of the model, for the checkpoint window of @p twin; the gradients are returned for the cross-window comparison. */
static int step_case(struct rig* r, const struct units* u, const struct run_units* ru, eg_unit* twin, int64_t window, int mixing, uint64_t budget, double* gx_out, double* ga_out,
                     double* gb_out, int32_t* passes, const char* what, int n) {
    eg_ctx* ctx = r->ctx;
    const int mix = mixing == 1, two = mixing == 4 || mixing == 5;    /* modes 4 and 5: a second graph, the mixing one, runs after the scaling graph; mode 5 shares the scaling graph's temporary plane */
    struct lin l;
    static double y[LNMAX], z[LNMAX], seed[LNMAX], gx[LNMAX], gt[LNMAX];
    double w[1] = { 1.3 }, wc[1] = { 1.0 / 80.0 }, ga = 0.0, gb = 0.0;
    struct tensor ty, tw, tseed, tgx, tgt, tga, tgb, tz, twc;
    for (int i = 0; i < n; ++i) seed[i] = 1.0, y[i] = 0.0;
    r->n_samples = n;
    int fd_ok = 0;    /* the row's verdict: set where the row decides it, returned after the cleanup */
    int ok = lin_planes(r, ru, &l, 7);
    for (int i = 0; i < n; ++i) l.x0[i] = l.x[i] = 1.0 + i / 8.0;
    eg_plane *py = mk(r, &ty, n, y), *pw = mk(r, &tw, 1, w), *ps = mk(r, &tseed, n, seed);
    eg_plane *pgx = mk(r, &tgx, n, gx), *pgt = mk(r, &tgt, n, gt), *pga = mk(r, &tga, 1, &ga), *pgb = mk(r, &tgb, 1, &gb);
    eg_plane* a3[] = { mixing == 3 ? l.pt : l.px, pw, mixing == 3 ? l.px : py };    /* mode 3: the graph writes the state from the time plane (no plane only the graph touches) */
    eg_plan* f = ok ? plan_with(r, u->scale, 3, a3, NULL) : NULL;
    /* a graph that mixes samples: z = x / 80, w = sum z, then y = w x */
    eg_plane *pz = mix ? mk(r, &tz, n, z) : NULL, *pwc = mix ? mk(r, &twc, 1, wc) : NULL;
    eg_plane* a2[] = { l.px, pwc, pz };
    eg_plan* f2 = mix && ok ? plan_with(r, u->scale, 3, a2, NULL) : NULL;
    static double y2[LNMAX], z2[LNMAX];
    double wsum[1] = { 0.0 }, wc2[1] = { 1.0 / 80.0 };
    struct tensor ty2, tz2, tws, twc2;
    eg_plane *py2 = mixing == 5 ? py : two ? mk(r, &ty2, n, y2) : NULL, *pz2 = two ? mk(r, &tz2, n, z2) : NULL, *pws = two ? mk(r, &tws, 1, wsum) : NULL, *pwc2 = two ? mk(r, &twc2, 1, wc2) : NULL;
    eg_plane *b1[] = { l.px, pwc2, pz2 }, *b2[] = { l.px, pws, py2 };
    eg_plan *fb1 = two && ok ? plan_with(r, u->scale, 3, b1, NULL) : NULL, *fb2 = two && ok ? plan_with(r, u->scale, 3, b2, NULL) : NULL;
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->scale_vjp } };
    const struct eg_node_vjp vjps_plain[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph *g = NULL, *g2 = NULL;
    ok = ok && f && (!mix || f2) && eg_record_begin(ctx) == EG_OK && (!mix || (eg_launch(ctx, f2, NULL) == EG_OK && reduce_op(ctx, pz, pw, EG_REDUCE_SUM) == EG_OK)) &&
         eg_launch(ctx, f, NULL) == EG_OK && (mixing == 3 || eg_copy(ctx, py, l.px) == EG_OK) && end_diff(ctx, 1 + mix, mix ? vjps : vjps_plain, &g) == EG_OK &&
         lin_runner(r, ru, &l, 1, twin, window, g);
    ok = ok && (!two || (fb1 && fb2 && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, fb1, NULL) == EG_OK && reduce_op(ctx, pz2, pws, EG_REDUCE_SUM) == EG_OK &&
                         eg_launch(ctx, fb2, NULL) == EG_OK && eg_copy(ctx, py2, l.px) == EG_OK && end_diff(ctx, 2, vjps, &g2) == EG_OK));
    struct eg_runner_desc d;    /* the budget and the graph list are fields of the descriptor: remake the runner when either is asked for */
    const struct eg_step_graph list[2]
        = { { sizeof(struct eg_step_graph), 0, g },
              { sizeof(struct eg_step_graph), 0, g2 } };
    if (ok && mixing == 5) {    /* the temporary plane both graphs write is no carried state: the adjoint could not pass between them */
        eg_runner* refused_runner = NULL;
        d = runner_desc(&l.plan, LSTEPS);
        const eg_derived_role roles[2] = { EG_DERIVED_TAPE, EG_DERIVED_STEP_VJP };
        eg_unit* const units[2] = { twin, ru->vjp };
        d.flags = EG_RUN_RECORD, d.n_derived = 2, d.derived_roles = roles, d.derived_units = units, d.window = window, d.step_graphs = list, d.n_step_graphs = 2;
        fd_ok = eg_runner_new(ctx, &d, &refused_runner) == EG_NOT_WRITTEN && refused_runner == NULL && reason_has(ctx, "share a plane");
        verdict(r, fd_ok, what);
        goto cleanup;
    }
    if (ok && (budget != 0 || two)) {
        eg_runner_free(ctx, l.runner);
        d = runner_desc(&l.plan, LSTEPS);
        const eg_derived_role roles[2] = { EG_DERIVED_TAPE, EG_DERIVED_STEP_VJP };
        eg_unit* const units[2] = { twin, ru->vjp };
        d.flags = EG_RUN_RECORD, d.n_derived = 2, d.derived_roles = roles, d.derived_units = units, d.window = window, d.memory_budget = budget, d.step_graphs = list, d.n_step_graphs = two ? 2 : 1;
        ok = eg_runner_new(ctx, &d, &l.runner) == EG_OK;
    }
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    up(r);
    ok = ok && eg_run(ctx, l.runner, &rep) == EG_OK && (!ru->reorder || rep.reorders > 0);
    down(r);
    static double want_x[LNMAX];
    step_model(l.x0, mixing, w[0], LA, LB, want_x, n);
    for (int i = 0; ok && i < n; ++i) ok = fabs(l.x[i] - want_x[i]) <= 1e-11 * (1.0 + fabs(want_x[i]));
    const int32_t sslot[] = { 0 }, gslot[] = { 0, 1, 5, 6 };
    eg_plane* const sp[] = { ps };
    eg_plane* const gp[] = { pgx, pgt, pga, pgb };
    struct eg_bind_desc sd, gd;
    memset(&sd, 0, sizeof(sd)), memset(&gd, 0, sizeof(gd));
    sd.struct_size = gd.struct_size = sizeof(sd);
    sd.n_planes = 1, sd.plane_slots = sslot, sd.planes = sp;
    gd.n_planes = 4, gd.plane_slots = gslot, gd.planes = gp;
    ok = ok && eg_reverse(ctx, l.runner, &sd, &gd) == EG_OK;
    down(r);
    struct eg_runner_figures fg;
    memset(&fg, 0, sizeof(fg));
    fg.struct_size = sizeof(fg);
    ok = ok && eg_runner_figures(ctx, l.runner, &fg) == EG_OK && fg.reverse_bitwise == 1;
    *passes = fg.reverse_passes;
    fd_ok = ok;    /* central differences of the model: dJ/dx0 of every fourth sample, dJ/da and dJ/db */
    const double h = 1e-6;
    for (int i = 0; fd_ok && i < n; i += (n > 100 ? 61 : 4)) {
        static double xp[LNMAX], xm[LNMAX];
        memcpy(xp, l.x0, (size_t)n * sizeof(double)), memcpy(xm, l.x0, (size_t)n * sizeof(double));
        xp[i] += h * (1.0 + fabs(xp[i])), xm[i] -= h * (1.0 + fabs(xm[i]));
        const double fd = (step_model_j(xp, mixing, w[0], LA, LB, n) - step_model_j(xm, mixing, w[0], LA, LB, n)) / (xp[i] - xm[i]);
        fd_ok = fabs(gx[i] - fd) <= 1e-6 * (1.0 + fabs(fd));
        if (!fd_ok) printf("      dJ/dx0[%d] %.10g (central %.10g)\n", i, gx[i], fd);
    }
    const double fda = (step_model_j(l.x0, mixing, w[0], LA * (1 + h), LB, n) - step_model_j(l.x0, mixing, w[0], LA * (1 - h), LB, n)) / (2.0 * h * LA);
    const double fdb = (step_model_j(l.x0, mixing, w[0], LA, LB * (1 + h), n) - step_model_j(l.x0, mixing, w[0], LA, LB * (1 - h), n)) / (2.0 * h * LB);
    fd_ok = fd_ok && fabs(ga - fda) <= 1e-6 * (1.0 + fabs(fda)) && fabs(gb - fdb) <= 1e-6 * (1.0 + fabs(fdb));
    if (!fd_ok) printf("      dJ/da %.10g (central %.10g), dJ/db %.10g (central %.10g)\n", ga, fda, gb, fdb);
    verdict(r, fd_ok, what);
    memcpy(gx_out, gx, (size_t)n * sizeof(double)), *ga_out = ga, *gb_out = gb;
cleanup:
    eg_runner_free(ctx, l.runner);
    if (g) eg_graph_free(ctx, g);
    if (g2) eg_graph_free(ctx, g2);
    if (f) eg_plan_free(ctx, f);
    if (f2) eg_plan_free(ctx, f2);
    if (fb1) eg_plan_free(ctx, fb1);
    if (fb2) eg_plan_free(ctx, fb2);
    eg_plan_free(ctx, l.plan);
    release(r);
    r->n_samples = 0;
    return fd_ok;
}

/* A step graph that only READS a state: x <- w t (a launch reading the time plane, writing the state), no sample stopping within the ten steps, so the run is
 * smooth in every start value. The graph overwrites x without reading it (its adjoint is replaced by zero: dJ/dx0 = 0) and only reads t (its adjoint gets
 * w times the state's added: dJ/dt0 = a w); both against the closed form and central differences of the run. */
static void step_add_case(struct rig* r, const struct units* u, const struct run_units* ru) {
    eg_ctx* ctx = r->ctx;
    struct lin l;
    double w[1] = { 1.3 }, seed[LN], gx[LN], gt[LN], ga = 0.0, gb = 0.0;
    struct tensor tw, tseed, tgx, tgt, tga, tgb;
    for (int i = 0; i < LN; ++i) seed[i] = 1.0;
    r->n_samples = LN;
    int ok = lin_planes(r, ru, &l, 7);
    double t0[LN];
    for (int i = 0; i < LN; ++i) l.T[i] = 100.0, l.t[i] = t0[i] = 0.25 * i;
    eg_plane *pw = mk(r, &tw, 1, w), *ps = mk(r, &tseed, LN, seed);
    eg_plane *pgx = mk(r, &tgx, LN, gx), *pgt = mk(r, &tgt, LN, gt), *pga = mk(r, &tga, 1, &ga), *pgb = mk(r, &tgb, 1, &gb);
    eg_plane* a3[] = { l.pt, pw, l.px };
    eg_plan* f = ok ? plan_with(r, u->scale, 3, a3, NULL) : NULL;
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* g = NULL;
    ok = ok && f && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && end_diff(ctx, 1, vjps, &g) == EG_OK && lin_runner(r, ru, &l, 1, ru->twin, 1, g);
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    up(r);
    ok = ok && eg_run(ctx, l.runner, &rep) == EG_OK;
    const int32_t sslot[] = { 0 }, gslot[] = { 0, 1, 5, 6 };
    eg_plane* const sp[] = { ps };
    eg_plane* const gp[] = { pgx, pgt, pga, pgb };
    struct eg_bind_desc sd, gd;
    memset(&sd, 0, sizeof(sd)), memset(&gd, 0, sizeof(gd));
    sd.struct_size = gd.struct_size = sizeof(sd);
    sd.n_planes = 1, sd.plane_slots = sslot, sd.planes = sp;
    gd.n_planes = 4, gd.plane_slots = gslot, gd.planes = gp;
    ok = ok && eg_reverse(ctx, l.runner, &sd, &gd) == EG_OK;
    down(r);
    /* the closed form: x_10 = a (w (t0 + 9)) + b; dJ/dx0 = 0, dJ/dt0 = a w, dJ/da = sum w (t0 + 9), dJ/db = N */
    double want_ga = 0.0;
    for (int i = 0; i < LN; ++i) want_ga += w[0] * (t0[i] + 9.0);
    int closed = ok && fabs(ga - want_ga) <= 1e-11 * (1.0 + fabs(want_ga)) && fabs(gb - (double)LN) <= 1e-12 * LN;
    for (int i = 0; closed && i < LN; ++i) closed = gx[i] == 0.0 && fabs(gt[i] - LA * w[0]) <= 1e-12;
    verdict(r, closed, "a step graph that overwrites the state from the time plane: dJ/dx0 is zero (the written state's adjoint is replaced), dJ/dt0 = a w (the read state's adjoint gets it added), dJ/da and dJ/db, the closed form");
    int fd = ok;    /* central differences of the run: J(t0) = sum a w (t0 + 9) + b */
    for (int i = 0; fd && i < LN; i += 5) {
        const double h = 1e-4;
        fd = fabs(gt[i] - ((LA * w[0] * (t0[i] + h + 9.0) + LB) - (LA * w[0] * (t0[i] - h + 9.0) + LB)) / (2.0 * h)) <= 1e-8;
    }
    verdict(r, fd, "the same gradients dJ/dt0 equal central differences of the run");
    eg_runner_free(ctx, l.runner);
    if (g) eg_graph_free(ctx, g);
    if (f) eg_plan_free(ctx, f);
    eg_plan_free(ctx, l.plan);
    release(r);
    r->n_samples = 0;
}

/* A parameter of a recorded run is a by-value uniform: eg_bind refuses a plane
 * for its slot, so no step graph can overwrite a parameter and there is no
 * plane-carried gradient of one to lose. The gradient of a parameter is the sum
 * of the vjp's per-sample rows, which the graph never touches. */
static void parameter_plane_row(struct rig* r, const struct run_units* ru)
{
    if (r->device)
        return;
    eg_ctx* ctx = r->ctx;
    struct lin l;
    double cell[1] = { 0.5 };
    struct tensor tcell;
    r->n_samples       = LN;
    int ok             = lin_planes(r, ru, &l, 7);
    eg_plane* pcell    = mk(r, &tcell, 1, cell);
    const int32_t slot = 5; /* the uniform a */
    struct eg_bind_desc b;
    memset(&b, 0, sizeof(b));
    b.struct_size = sizeof(b);
    b.n_planes    = 1;
    b.plane_slots = &slot;
    b.planes      = &pcell;
    verdict(r,
        ok && pcell
            && refused(eg_bind(ctx, l.plan, &b), EG_BAD_REQUEST, ctx,
                "takes a uniform, not a plane"),
        "a plane bound to the slot of a by-value parameter of a run's plan is "
        "refused BAD_REQUEST by name: a step graph cannot overwrite a "
        "parameter");
    eg_plan_free(ctx, l.plan);
    release(r);
    r->n_samples = 0;
}

/* A step graph that reads a per-sample plane the run takes a gradient of: the unit adds its own read plane c to the state (x <- a x + b + c) and the graph
 * writes the state from it (x <- w c, a launch reading c). Final x = a w c + b + c, so dJ/dc = a w + 1 per sample: the plan's own share (1) and the
 * graph's (a w, added to the run's gradient of c); dJ/dx0 = 0; dJ/da = sum w c, dJ/db = N. Against the closed form and central differences. */
static void step_cplane_case(struct rig* r, const struct units* u, const struct run_units* ru) {
    eg_ctx* ctx = r->ctx;
    if (r->device) return;    /* the read-plane units carry no device image */
    struct run_units rc = { load_run_unit(r, "linc", 0xB0), load_run_unit(r, "linc", 0xB1), load_run_unit(r, "linc_vjp", 0xB2), 0, 0 };
    verdict(r, rc.lin && rc.twin && rc.vjp, "the read-plane runner fixture's step, taping twin and step vjp load");
    if (!(rc.lin && rc.twin && rc.vjp)) return;
    (void)ru;
    struct lin l;
    double w[1] = { 1.3 }, seed[LN], cvals[LN], gx[LN], gc[LN], ga = 0.0, gb = 0.0;
    struct tensor tw, tseed, tc, tgx, tgc, tga, tgb;
    for (int i = 0; i < LN; ++i) seed[i] = 1.0, cvals[i] = 0.1 * (i + 1);
    r->n_samples = LN;
    int ok = lin_planes(r, &rc, &l, 7);
    for (int i = 0; i < LN; ++i) l.T[i] = 100.0;
    eg_plane *pw = mk(r, &tw, 1, w), *ps = mk(r, &tseed, LN, seed), *pc = mk(r, &tc, LN, cvals);
    eg_plane *pgx = mk(r, &tgx, LN, gx), *pgc = mk(r, &tgc, LN, gc), *pga = mk(r, &tga, 1, &ga), *pgb = mk(r, &tgb, 1, &gb);
    {
        const int32_t slot = 7;
        eg_plane* const planes[] = { pc };
        struct eg_bind_desc b;
        memset(&b, 0, sizeof(b));
        b.struct_size = sizeof(b);
        b.n_planes = 1;
        b.plane_slots = &slot;
        b.planes = planes;
        ok = ok && eg_bind(ctx, l.plan, &b) == EG_OK;
    }
    eg_plane* a3[] = { pc, pw, l.px };
    eg_plan* f = ok ? plan_with(r, u->scale, 3, a3, NULL) : NULL;
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* g = NULL;
    ok = ok && f && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && end_diff(ctx, 1, vjps, &g) == EG_OK && lin_runner(r, &rc, &l, 1, rc.twin, 1, g);
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    up(r);
    ok = ok && eg_run(ctx, l.runner, &rep) == EG_OK;
    const int32_t sslot[] = { 0 }, gslot[] = { 0, 7, 5, 6 };
    eg_plane* const sp[] = { ps };
    eg_plane* const gp[] = { pgx, pgc, pga, pgb };
    struct eg_bind_desc sd, gd;
    memset(&sd, 0, sizeof(sd)), memset(&gd, 0, sizeof(gd));
    sd.struct_size = gd.struct_size = sizeof(sd);
    sd.n_planes = 1, sd.plane_slots = sslot, sd.planes = sp;
    gd.n_planes = 4, gd.plane_slots = gslot, gd.planes = gp;
    ok = ok && eg_reverse(ctx, l.runner, &sd, &gd) == EG_OK;
    down(r);
    double want_ga = 0.0;
    for (int i = 0; i < LN; ++i) want_ga += w[0] * cvals[i];
    int closed = ok && fabs(ga - want_ga) <= 1e-11 * (1.0 + fabs(want_ga)) && fabs(gb - (double)LN) <= 1e-12 * LN;
    for (int i = 0; closed && i < LN; ++i) closed = gx[i] == 0.0 && fabs(gc[i] - (LA * w[0] + 1.0)) <= 1e-12;
    if (!closed) printf("      dJ/dc[0] %.12g (want %.12g), dJ/dx0[0] %g, dJ/da %.12g (want %.12g), dJ/db %.12g\n", gc[0], LA * w[0] + 1.0, gx[0], ga, want_ga, gb);
    verdict(r, closed, "a step graph that reads a plane the run takes a gradient of: dJ/dc = a w + 1 (the plan's share and the graph's added), dJ/dx0 = 0, dJ/da and dJ/db, the closed form");
    int fd = ok;    /* central differences of the run: x_10 = a (w c) + b + c */
    for (int i = 0; fd && i < LN; i += 6) {
        const double h = 1e-5, cp = cvals[i] + h, cm = cvals[i] - h;
        fd = fabs(gc[i] - ((LA * (w[0] * cp) + LB + cp) - (LA * (w[0] * cm) + LB + cm)) / (2.0 * h)) <= 1e-8;
    }
    verdict(r, fd, "the gradient of the read plane equals central differences of the run");
    eg_runner_free(ctx, l.runner);
    if (g) eg_graph_free(ctx, g);
    if (f) eg_plan_free(ctx, f);
    eg_plan_free(ctx, l.plan);
    release(r);
    r->n_samples = 0;
}

static void host_overwrite_rows(struct rig* r, const struct units* u);

static void step_reverse_rows(struct rig* r, const struct units* u, const struct run_units* ru) {
    eg_unit* twin3 = r->device ? NULL : load_run_unit(r, "lin", 0xE3);    /* the three-row twin has no device image: a device run keeps one-step windows */
    eg_unit* const wide = twin3 != NULL ? twin3 : ru->twin;
    const int64_t wide_window = twin3 != NULL ? 3 : 1;
    verdict(r, r->device || twin3 != NULL, "the three-row taping twin loads");
    if (!r->device && twin3 == NULL) return;
    double g1[LN], g3[LN], gb3[LN], a1, b1, a3, b3, ab, bb;
    int32_t p1, p3, pb;
    step_case(r, u, ru, ru->twin, 1, 0, 0, g1, &a1, &b1, &p1,
              "a recorded run with a step graph (a launch scaling the state, its output copied back) over stopping samples: eg_reverse's dJ/dx0, dJ/da and dJ/db equal central differences of the whole run, window 1", LN);
    if (twin3 != NULL) {
        step_case(r, u, ru, twin3, 3, 0, 0, g3, &a3, &b3, &p3, "the same run with checkpoint windows of 3 steps: the gradients equal central differences too", LN);
        verdict(r, memcmp(g1, g3, sizeof(g1)) == 0 && memcmp(&a1, &a3, sizeof(a1)) == 0 && memcmp(&b1, &b3, sizeof(b1)) == 0,
                "the step graph's gradients are bitwise the same for two checkpoint window lengths");
    }
    step_case(r, u, ru, wide, wide_window, 1, 0, gb3, &ab, &bb, &pb,
              "a step graph that mixes samples (a sum of the state scales it): the gradients equal central differences of the whole run", LN);
    step_case(r, u, ru, wide, wide_window, 0, 300, g3, &a3, &b3, &p3,
              "a memory budget that would split the samples into passes: a step graph's reverse is one pass over all samples, with the same gradients", LN);
    verdict(r, p3 == 1 + LSTEPS && memcmp(g1, g3, sizeof(g1)) == 0 && memcmp(&a1, &a3, sizeof(a1)) == 0, "the budgeted run's gradients are the unbudgeted ones, bit for bit, in one sample pass plus one graph pass per step");
    verdict(r, p1 == 1 + LSTEPS, "eg_runner_figures' reverse_passes counts the sample pass and one step-graph pass per step of the run (10 steps: 11)");
    step_case(r, u, ru, wide, wide_window, 4, 0, g3, &a3, &b3, &p3,
              "two step graphs at position 0 (a scaling one, then a mixing one): the gradients equal central differences of the whole run, the graphs reversed last first", LN);
    verdict(r, p3 == 1 + 2 * LSTEPS, "eg_runner_figures' reverse_passes counts one pass per graph per step (10 steps, two graphs: 21)");
    step_case(r, u, ru, wide, wide_window, 5, 0, g3, &a3, &b3, &p3,
              "two step graphs of a recorded run that both write a plane which is no carried state: refused NOT_WRITTEN by name at eg_runner_new", LN);
    step_add_case(r, u, ru);
    step_cplane_case(r, u, ru);
    host_overwrite_rows(r, u);
    if (!r->device) {   /* a runner that reads an active set, then one that also reorders (over 4100 samples, above the reorder threshold) */
        static double ga_[LNMAX], gb_[LNMAX];
        double a_, b_;
        int32_t p_;
        struct run_units ra = { load_run_unit(r, "lina", 0xE5), load_run_unit(r, "lina", 0xB3), load_run_unit(r, "lina_vjp", 0xB4), 1, 0 };
        verdict(r, ra.lin && ra.twin && ra.vjp, "the active-set runner fixture's step, taping twin and step vjp load");
        if (ra.lin && ra.twin && ra.vjp) {
            step_case(r, u, &ra, ra.twin, 1, 0, 0, ga_, &a_, &b_, &p_,
                      "a recorded run over an active set (compacted every 4 steps) with a step graph over stopping samples: the gradients equal central differences of the whole run", LN);
            ra.reorder = 1;
            step_case(r, u, &ra, ra.twin, 1, 3, 0, gb_, &a_, &b_, &p_,
                      "a recorded run over a reordering active set (4100 samples, the planes permuted mid-run) with a step graph that writes the state from the time plane: the gradients equal central differences of the whole run", 4100);
        }
    }
    if (twin3 != NULL) eg_unit_free(r->ctx, twin3);
}

static void run_rows(struct rig* r, const struct units* u) {
    struct run_units ru = { load_run_unit(r, "lin", 0xE0), load_run_unit(r, "lin", 0xE1), load_run_unit(r, "lin_vjp", 0xE4), 0, 0 };
    verdict(r, ru.lin && ru.twin && ru.vjp, "the runner fixture's step, taping twin and step vjp load");
    if (!(ru.lin && ru.twin && ru.vjp)) return;
    if (r->device) {
        device_run_refusal_row(r, &ru);
        device_run_scope_row(r, u, &ru);
        device_run_segments_row(r, u, &ru);
    } else {
        run_if_row(r, u, &ru);
        run_while_row(r, &ru);
        parameter_plane_row(r, &ru);
        run_abandoned_row(r, &ru);
    }
    run_launch_row(r, u, &ru);
    phase_row(r, u, &ru);
    run_refusal_row(r, &ru);
    step_reverse_rows(r, u, &ru);
}

/* ---- the policy row: the reduced gradient of a shared parameter is the same bits on the host and on the device, run to run ---------- */

enum { M = 100000 };

/* dJ/dw of y = w x over M samples with a seed of ones: the reduced GRAD of w. Returns the sum, or NaN when a call failed. */
static double reduced_grad(struct rig* r, const struct units* u, const double* x0) {
    eg_ctx* ctx = r->ctx;
    double *x = malloc(M * sizeof(double)), *y = malloc(M * sizeof(double)), *one = malloc(M * sizeof(double)), *gx = malloc(M * sizeof(double));
    double w[1] = { 1.3 }, gw[1] = { 0.0 };
    struct tensor tx, ty, t1, tgx, tw, tgw;
    for (int i = 0; i < M; ++i) {
        x[i] = x0[i];
        one[i] = 1.0;
    }
    r->n_samples = M;
    eg_plane *px = mk(r, &tx, M, x), *py = mk(r, &ty, M, y), *p1 = mk(r, &t1, M, one), *pgx = mk(r, &tgx, M, gx), *pw = mk(r, &tw, 1, w), *pgw = mk(r, &tgw, 1, gw);
    eg_plane* a1[] = { px, pw, py };
    eg_plan* f = plan_with(r, u->scale, 3, a1, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* g = NULL;
    eg_plane* in[] = { px, pw };
    eg_plane* gr[] = { pgx, pgw };
    up(r);
    int ok = f && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && end_diff(ctx, 1, vjps, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK &&
             reverse(ctx, g, py, p1, 2, in, gr) == EG_OK;
    down(r);
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, f);
    release(r);
    r->n_samples = 0;
    free(x), free(y), free(one), free(gx);
    return ok ? gw[0] : NAN;
}

static void policy_row(struct rig* host, const struct units* uh, struct rig* dev, const struct units* ud) {
    double* x = malloc(M * sizeof(double));
    uint64_t s = 88172645463325252ull;    /* varied magnitudes and signs: an order of summation that differs shows in the bits */
    for (int i = 0; i < M; ++i) {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        x[i] = ((double)(s >> 11) / 9007199254740992.0 - 0.5) * pow(10.0, (double)(int)(s % 7) - 3.0);
    }
    const double h = reduced_grad(host, uh, x), d0 = reduced_grad(dev, ud, x), d1 = reduced_grad(dev, ud, x), d2 = reduced_grad(dev, ud, x);
    const int same_host = memcmp(&h, &d0, sizeof(h)) == 0, same_runs = memcmp(&d0, &d1, sizeof(h)) == 0 && memcmp(&d0, &d2, sizeof(h)) == 0;
    if (!same_host || !same_runs) printf("      host %.17g, device %.17g %.17g %.17g\n", h, d0, d1, d2);
    verdict(dev, same_host, "a reduced GRAD over 100000 samples: the host and the device give the same bits");
    verdict(dev, same_runs, "the same reduced GRAD on the device, 3 runs: the same bits");
    free(x);
}

/* ---- host nodes: the caller's callback and its vjp as leaves of the graph and of the reverse -------------------------------------------- */

/* Read or write @p n doubles (or int32) of a view the door hands a callback: host memory, or a device plane through the CUDA runtime. */
static void view_copy(const void* view, void* host, size_t bytes, int to_view) {
    const DLTensor* t = &((const struct DLManagedTensorVersioned*)view)->dl_tensor;
    char* data = (char*)t->data + t->byte_offset;
#ifdef EG_TEST_CUDA
    if (t->device.device_type == kDLCUDA) {
        if (to_view) cudaMemcpy(data, host, bytes, cudaMemcpyHostToDevice);
        else cudaMemcpy(host, data, bytes, cudaMemcpyDeviceToHost);
        return;
    }
#endif
    if (to_view) memcpy(data, host, bytes);
    else memcpy(host, data, bytes);
}
static void view_get(const void* view, double* out) { view_copy(view, out, N * sizeof(double), 0); }
static void view_put(const void* view, const double* in) { view_copy(view, (void*)in, N * sizeof(double), 1); }
static void view_get_i32(const void* view, int32_t* out) { view_copy(view, out, N * sizeof(int32_t), 0); }

/* What a callback records about the calls it saw. */
struct host_state {
    int calls, vjp_calls;
    int layout_ok;      /* the vjp saw NULL entries exactly where the declaration says and zeroed adjoints_out */
    int fail_code;      /* nonzero: the callback returns it */
};

/* z = y^2 over planes {y READ, z WRITE}. */
static int32_t hn_square(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct host_state* st = (struct host_state*)user;
    double y[N], z[N];
    ++st->calls;
    if (n != 2) return 1;
    view_get(planes[0], y);
    for (int i = 0; i < N; ++i) z[i] = y[i] * y[i];
    view_put(planes[1], z);
    return st->fail_code;
}
/* The vjp of hn_square: dy = 2 y dz, written into the zeroed adjoints_out[0]. */
static int32_t hn_square_vjp(void* user, int32_t n, struct DLManagedTensorVersioned* const* primals, struct DLManagedTensorVersioned* const* adjoints_in, struct DLManagedTensorVersioned* const* adjoints_out) {
    struct host_state* st = (struct host_state*)user;
    double y[N], dz[N], dy[N], zero[N];
    ++st->vjp_calls;
    st->layout_ok = n == 2 && primals[0] && !primals[1] && !adjoints_in[0] && adjoints_in[1] && adjoints_out[0] && !adjoints_out[1];
    if (!st->layout_ok) return 1;
    view_get(primals[0], y);
    view_get(adjoints_in[1], dz);
    view_get(adjoints_out[0], zero);
    for (int i = 0; i < N; ++i) {
        st->layout_ok = st->layout_ok && zero[i] == 0.0;
        dy[i] = 2.0 * y[i] * dz[i];
    }
    view_put(adjoints_out[0], dy);
    return 0;
}

/* y = y^2 in place over {y READ|WRITE}. */
static int32_t hn_square_in_place(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct host_state* st = (struct host_state*)user;
    double y[N];
    ++st->calls;
    if (n != 1) return 1;
    view_get(planes[0], y);
    for (int i = 0; i < N; ++i) y[i] *= y[i];
    view_put(planes[0], y);
    return 0;
}
/* Its vjp: the primal is the y the node read (before it overwrote it), dy = 2 y dy_out; adjoints_in and adjoints_out both name the one plane. */
static int32_t hn_square_in_place_vjp(void* user, int32_t n, struct DLManagedTensorVersioned* const* primals, struct DLManagedTensorVersioned* const* adjoints_in, struct DLManagedTensorVersioned* const* adjoints_out) {
    struct host_state* st = (struct host_state*)user;
    double y[N], dy[N];
    ++st->vjp_calls;
    st->layout_ok = n == 1 && primals[0] && adjoints_in[0] && adjoints_out[0];
    if (!st->layout_ok) return 1;
    view_get(primals[0], y);
    view_get(adjoints_in[0], dy);
    for (int i = 0; i < N; ++i) dy[i] *= 2.0 * y[i];
    view_put(adjoints_out[0], dy);
    return 0;
}

/* y = n x over {x READ, n READ (int32), y WRITE}, and its vjp dx = n dy: the int plane has no adjoint view. */
static int32_t hn_int_scale(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct host_state* st = (struct host_state*)user;
    double x[N], y[N];
    int32_t k[N];
    ++st->calls;
    if (n != 3) return 1;
    view_get(planes[0], x);
    view_get_i32(planes[1], k);
    for (int i = 0; i < N; ++i) y[i] = k[i] * x[i];
    view_put(planes[2], y);
    return 0;
}
static int32_t hn_int_scale_vjp(void* user, int32_t n, struct DLManagedTensorVersioned* const* primals, struct DLManagedTensorVersioned* const* adjoints_in, struct DLManagedTensorVersioned* const* adjoints_out) {
    struct host_state* st = (struct host_state*)user;
    double dy[N], dx[N];
    int32_t k[N];
    ++st->vjp_calls;
    st->layout_ok = n == 3 && primals[0] && primals[1] && !primals[2] && !adjoints_in[0] && !adjoints_in[1] && adjoints_in[2] && adjoints_out[0] && !adjoints_out[1] && !adjoints_out[2];
    if (!st->layout_ok) return 1;
    view_get_i32(primals[1], k);
    view_get(adjoints_in[2], dy);
    for (int i = 0; i < N; ++i) dx[i] = k[i] * dy[i];
    view_put(adjoints_out[0], dx);
    return 0;
}

/* s = 3 y over {y READ, s WRITE}, with no vjp. */
static int32_t hn_triple(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct host_state* st = (struct host_state*)user;
    double y[N], s[N];
    ++st->calls;
    if (n != 2) return 1;
    view_get(planes[0], y);
    for (int i = 0; i < N; ++i) s[i] = 3.0 * y[i];
    view_put(planes[1], s);
    return 0;
}

/* y *= 3 in place over {y READ|WRITE}. */
static int32_t hn_triple_in_place(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct host_state* st = (struct host_state*)user;
    double y[N];
    ++st->calls;
    if (n != 1) return 1;
    view_get(planes[0], y);
    for (int i = 0; i < N; ++i) y[i] *= 3.0;
    view_put(planes[0], y);
    return 0;
}

static eg_host_node* host_node(eg_ctx* ctx, const char* name, eg_host_fn fn, eg_host_vjp_fn vjp, struct host_state* st) {
    struct eg_host_node_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.name = name;
    d.fn = fn;
    d.vjp = vjp;
    d.user = st;
    eg_host_node* node = NULL;
    return eg_host_node_new(ctx, &d, &node) == EG_OK ? node : NULL;
}

static eg_status host_call(eg_ctx* ctx, eg_host_node* node, int32_t n, eg_plane* const* planes, const uint32_t* access) { return eg_host_call(ctx, node, n, planes, access); }

#define R_ EG_ACCESS_READ
#define W_ EG_ACCESS_WRITE
#define RW_ (EG_ACCESS_READ | EG_ACCESS_WRITE)

/* y = w x, then a host node z = y^2 (with a vjp), J = sum z: the node is a leaf of the reverse, and dJ/dx = 2 w^2 x, dJ/dw = sum 2 w x^2, the closed form of chain_row
 * with the second launch replaced by the caller's function. */
static void host_leaf_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], z[N], w[1], one[N], gx[N], gw[1], wx[N], ww[1] = { 0.0 };
    struct tensor tx, ty, tz, tw, t1, tgx, tgw;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y), *pz = mk(r, &tz, N, z), *pw = mk(r, &tw, 1, w), *p1 = mk(r, &t1, N, one);
    eg_plane *pgx = mk(r, &tgx, N, gx), *pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { px, pw, py };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    struct host_state st = { 0 };
    eg_host_node* node = host_node(ctx, "square", hn_square, hn_square_vjp, &st);
    eg_plane* decl[] = { py, pz };
    const uint32_t access[] = { R_, W_ };
    eg_graph* graph = NULL;
    up(r);
    int ok = f && node && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && host_call(ctx, node, 2, decl, access) == EG_OK && st.calls == 0 &&
             end_diff(ctx, 1, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane *in[] = { px, pw }, *gr[] = { pgx, pgw };
    ok = ok && reverse(ctx, graph, pz, p1, 2, in, gr) == EG_OK;
    down(r);
    for (int i = 0; i < N; ++i) {
        wx[i] = 2.0 * w[0] * w[0] * x[i];
        ww[0] += 2.0 * w[0] * x[i] * x[i];
    }
    verdict(r, ok && st.calls == 1 && st.vjp_calls == 1 && st.layout_ok && close_to(gx, wx, N) && close_to(gw, ww, 1),
            "eg_graph_reverse through a host node with a vjp (y = w x, z = host y^2): the vjp saw the primal, the adjoint of z and a zeroed adjoint_out, and dJ/dx, dJ/dw match the closed form");
    struct eg_graph_description desc;
    memset(&desc, 0, sizeof(desc));
    desc.struct_size = sizeof(desc);
    verdict(r, eg_graph_describe(ctx, graph, &desc) == EG_OK && desc.n_nodes == 2 && desc.nodes[0].kind == EG_GNODE_LAUNCH && desc.nodes[1].kind == EG_GNODE_HOST &&
                   strcmp(desc.nodes[1].unit, "square") == 0 && desc.nodes[1].n_planes == 2 && desc.nodes[1].access[0] == 1 && desc.nodes[1].access[1] == 2 && desc.n_levels == 2,
            "eg_graph_describe of a DIFF graph with a host node: EG_GNODE_HOST named 'square', a read and a written plane, two levels");
    eg_graph_free(ctx, graph);
    eg_host_node_free(ctx, node);
    eg_plan_free(ctx, f);
    release(r);
}

/* y = w x, then a host node y <- y^2 in place (read, then overwritten), J = sum y: its vjp needs the y it read, which the graph copied before the node
 * overwrote it. dJ/dx = 2 w^2 x, dJ/dw = sum 2 w x^2. */
static void host_in_place_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], w[1], one[N], gx[N], gw[1], wx[N], ww[1] = { 0.0 };
    struct tensor tx, ty, tw, t1, tgx, tgw;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y), *pw = mk(r, &tw, 1, w), *p1 = mk(r, &t1, N, one), *pgx = mk(r, &tgx, N, gx), *pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { px, pw, py };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    struct host_state st = { 0 };
    eg_host_node* node = host_node(ctx, "square_in_place", hn_square_in_place, hn_square_in_place_vjp, &st);
    eg_plane* decl[] = { py };
    const uint32_t access[] = { RW_ };
    eg_graph* graph = NULL;
    up(r);
    int ok = f && node && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && host_call(ctx, node, 1, decl, access) == EG_OK &&
             end_diff(ctx, 1, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane *in[] = { px, pw }, *gr[] = { pgx, pgw };
    ok = ok && reverse(ctx, graph, py, p1, 2, in, gr) == EG_OK;
    down(r);
    for (int i = 0; i < N; ++i) {
        wx[i] = 2.0 * w[0] * w[0] * x[i];
        ww[0] += 2.0 * w[0] * x[i] * x[i];
    }
    verdict(r, ok && st.layout_ok && close_to(gx, wx, N) && close_to(gw, ww, 1),
            "eg_graph_reverse through a host node that overwrites its input in place (y <- y^2): the vjp read the y the node read, and dJ/dx, dJ/dw match the closed form");
    eg_graph_free(ctx, graph);
    eg_host_node_free(ctx, node);
    eg_plan_free(ctx, f);
    release(r);
}

/* y = n x in a host node over {x, n (int32), y}, with n overwritten by a later eg_copy: the vjp reads the n the node read (kept before the overwrite),
 * gets NULL for the int plane's adjoints, and dJ/dx = n. */
static void host_int_row(struct rig* r) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], seed[N], gx[N], want[N];
    int32_t n[N], later[N];
    struct tensor tx, ty, ts, tg, tn, tl;
    for (int i = 0; i < N; ++i) {
        x[i] = 0.5 + 0.25 * i;
        seed[i] = 1.0;
        n[i] = 2 + i % 5;
        later[i] = 100 + i;
        want[i] = (double)n[i];
        gx[i] = y[i] = 0.0;
    }
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y), *ps = mk(r, &ts, N, seed), *pg = mk(r, &tg, N, gx);
    eg_plane *pn = mk_i32(r, &tn, N, n), *pl = mk_i32(r, &tl, N, later);
    struct host_state st = { 0 };
    eg_host_node* node = host_node(ctx, "int_scale", hn_int_scale, hn_int_scale_vjp, &st);
    eg_plane* decl[] = { px, pn, py };
    const uint32_t access[] = { R_, R_, W_ };
    eg_graph* g = NULL;
    up(r);
    int ok = node && eg_record_begin(ctx) == EG_OK && host_call(ctx, node, 3, decl, access) == EG_OK && eg_copy(ctx, pl, pn) == EG_OK && end_diff(ctx, 0, NULL, &g) == EG_OK;
    eg_plane *in[] = { px }, *gr[] = { pg };
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, py, ps, 1, in, gr) == EG_OK;
    down(r);
    verdict(r, ok && st.layout_ok && close_to(gx, want, N) && n[N - 1] == later[N - 1],
            "eg_graph_reverse through a host node reading an int32 plane that a later eg_copy overwrites: the vjp read the n the node read, the int plane has NULL adjoint entries, dJ/dx = n");
    eg_graph_free(ctx, g);
    eg_host_node_free(ctx, node);
    release(r);
}

/* A host node with no vjp: refused by name when a gradient flows through it; skipped when no seeded output depends on what it writes (y = w x, side plane s = 3 y
 * by the node: seeding y gives dJ/dx = w and the node's callback ran in the forward only; seeding s is refused). */
static void host_no_vjp_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], s[N], w[1], one[N], gx[N], gw[1], wx[N];
    struct tensor tx, ty, ts, tw, t1, tgx, tgw;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y), *ps = mk(r, &ts, N, s), *pw = mk(r, &tw, 1, w), *p1 = mk(r, &t1, N, one), *pgx = mk(r, &tgx, N, gx);
    eg_plane* pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { px, pw, py };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    struct host_state st = { 0 };
    eg_host_node* node = host_node(ctx, "triple", hn_triple, NULL, &st);
    eg_plane* decl[] = { py, ps };
    const uint32_t access[] = { R_, W_ };
    eg_graph* graph = NULL;
    up(r);
    int ok = f && node && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && host_call(ctx, node, 2, decl, access) == EG_OK &&
             end_diff(ctx, 1, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane *in[] = { px, pw }, *gr[] = { pgx, pgw };
    ok = ok && reverse(ctx, graph, py, p1, 1, in, gr) == EG_OK;
    down(r);
    for (int i = 0; i < N; ++i) wx[i] = w[0];
    verdict(r, ok && st.calls == 1 && close_to(gx, wx, N),
            "eg_graph_reverse with a host node that has no vjp and writes what no seeded output depends on: the node is skipped and dJ/dx = w");
    verdict(r, ok && refused(reverse(ctx, graph, ps, p1, 1, in, gr), EG_BAD_REQUEST, ctx, "host node 'triple'") && reason_has(ctx, "has no vjp"),
            "eg_graph_reverse seeded on what a host node with no vjp writes: refused BAD_REQUEST naming the node");
    eg_graph_free(ctx, graph);
    eg_host_node_free(ctx, node);
    eg_plan_free(ctx, f);
    release(r);
}

/* On the host, a host node that writes planes inside a WHILE body of a DIFF recording is refused NOT_WRITTEN by name at eg_record_end, the recording left open
 * (a device recording refuses the node at the call, see device_host_scope_row). */
static void host_while_refusal_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], a[1] = { 0.9 };
    int32_t c[N];
    struct tensor tx, ty, tc;
    fill(x, a, 0.5);
    for (int i = 0; i < N; ++i) c[i] = 1;
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y), *pc = mk_i32(r, &tc, N, c);
    (void)u;
    struct host_state st = { 0 };
    eg_host_node* node = host_node(ctx, "square_in_place", hn_square_in_place, hn_square_in_place_vjp, &st);
    eg_plane* decl[] = { py };
    const uint32_t access[] = { RW_ };
    eg_graph *g = NULL, *plain = NULL;
    int ok = px && node && pc && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, 3) == EG_OK && host_call(ctx, node, 1, decl, access) == EG_OK &&
             eg_record_cond_end(ctx) == EG_OK;
    ok = ok && refused(end_diff(ctx, 0, NULL, &g), EG_NOT_WRITTEN, ctx, "host node 'square_in_place'") && g == NULL && eg_record_end(ctx, NULL, &plain) == EG_OK;
    verdict(r, ok, "EG_RECORD_DIFF over a host node that writes inside a WHILE body: refused NOT_WRITTEN naming the node; the recording stays open and ends plain");
    eg_graph_free(ctx, plain);
    eg_host_node_free(ctx, node);
    release(r);
}

/* launch (y = w x) -> host node (y *= 3) -> launch (z = y^2), recorded plain and replayed twice, against the same work done eagerly: bitwise equal. On a DEVICE
 * context the host node is a segment between two captures. */
static void host_segment_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], w[1], yr[N], zr[N], yd[N], zd[N];
    struct tensor tx, tw, tyr, tzr, tyd, tzd;
    fill(x, w, 0.5);
    memset(yr, 0, sizeof(yr));
    memset(yd, 0, sizeof(yd));
    memset(zr, 0, sizeof(zr));
    memset(zd, 0, sizeof(zd));
    eg_plane *px = mk(r, &tx, N, x), *pw = mk(r, &tw, 1, w), *pyr = mk(r, &tyr, N, yr), *pzr = mk(r, &tzr, N, zr), *pyd = mk(r, &tyd, N, yd), *pzd = mk(r, &tzd, N, zd);
    eg_plane *a1[] = { px, pw, pyr }, *b1[] = { pyr, pzr }, *a2[] = { px, pw, pyd }, *b2[] = { pyd, pzd };
    eg_plan *f1 = plan_with(r, u->scale, 3, a1, NULL), *g1 = plan_with(r, u->square, 2, b1, NULL), *f2 = plan_with(r, u->scale, 3, a2, NULL), *g2 = plan_with(r, u->square, 2, b2, NULL);
    struct host_state sr = { 0 }, sd = { 0 };
    eg_host_node *nr = host_node(ctx, "triple_in_place", hn_triple_in_place, NULL, &sr), *nd = host_node(ctx, "triple_in_place", hn_triple_in_place, NULL, &sd);
    eg_plane *dr[] = { pyr }, *dd[] = { pyd };
    const uint32_t access[] = { RW_ };
    eg_graph* graph = NULL;
    up(r);
    int ok = f1 && g1 && f2 && g2 && nr && nd && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK && host_call(ctx, nr, 1, dr, access) == EG_OK &&
             eg_launch(ctx, g1, NULL) == EG_OK && eg_record_end(ctx, NULL, &graph) == EG_OK && sr.calls == 0;
    for (int rep = 0; ok && rep < 2; ++rep)
        ok = eg_graph_launch(ctx, graph) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK && host_call(ctx, nd, 1, dd, access) == EG_OK && eg_launch(ctx, g2, NULL) == EG_OK;
    down(r);
    verdict(r, ok && sr.calls == 2 && sd.calls == 2 && memcmp(yr, yd, sizeof(yr)) == 0 && memcmp(zr, zd, sizeof(zr)) == 0 && yr[1] != 0.0,
            "launch -> host node -> launch recorded and replayed twice equals the same work done eagerly, bitwise");
    eg_graph_free(ctx, graph);
    eg_host_node_free(ctx, nr);
    eg_host_node_free(ctx, nd);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, g1);
    eg_plan_free(ctx, f2);
    eg_plan_free(ctx, g2);
    release(r);
}

/* On a DEVICE context a host node is a step between two captures: refused NOT_WRITTEN by name inside an IF arm, a fork branch and a WHILE, the recording left open. */
static void device_host_scope_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], w[1], y1[N], y2[N];
    int32_t flag[1] = { 1 };
    struct tensor tx, tw, ty1, ty2, tf;
    fill(x, w, 0.5);
    eg_plane *px = mk(r, &tx, N, x), *pw = mk(r, &tw, 1, w), *py1 = mk(r, &ty1, N, y1), *py2 = mk(r, &ty2, N, y2), *pf = mk_i32(r, &tf, 1, flag);
    eg_plane *s1[] = { px, pw, py1 }, *s2[] = { px, pw, py2 };
    eg_plan *f1 = plan_with(r, u->scale, 3, s1, NULL), *f2 = plan_with(r, u->scale, 3, s2, NULL);
    struct host_state st = { 0 };
    eg_host_node* node = host_node(ctx, "square_in_place", hn_square_in_place, NULL, &st);
    eg_plane* decl[] = { py1 };
    const uint32_t access[] = { RW_ };
    eg_graph* open = NULL;
    static const char scope[] = "inside a conditional arm, a fork branch or a WHILE";
    int ok = f1 && f2 && node && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_IF, 0, pf, 0, 0) == EG_OK;
    verdict(r, ok && refused(host_call(ctx, node, 1, decl, access), EG_NOT_WRITTEN, ctx, "host node 'square_in_place'") && reason_has(ctx, scope) && eg_launch(ctx, f1, NULL) == EG_OK &&
                   eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &open) == EG_OK,
            "a host node inside an IF arm of a device recording: refused NOT_WRITTEN by name, the recording left open");
    eg_graph_free(ctx, open);
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK;
    verdict(r, ok && refused(host_call(ctx, node, 1, decl, access), EG_NOT_WRITTEN, ctx, scope) && eg_launch(ctx, f1, NULL) == EG_OK && eg_record_fork_branch(ctx) == EG_OK &&
                   eg_launch(ctx, f2, NULL) == EG_OK && eg_record_fork_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &open) == EG_OK,
            "a host node inside a fork branch of a device recording: refused NOT_WRITTEN by name, the recording left open");
    eg_graph_free(ctx, open);
    ok = ok && eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pf, 0, 3) == EG_OK;
    verdict(r, ok && refused(host_call(ctx, node, 1, decl, access), EG_NOT_WRITTEN, ctx, scope) && eg_launch(ctx, f1, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
                   eg_record_end(ctx, NULL, &open) == EG_OK,
            "a host node inside a WHILE of a device recording: refused NOT_WRITTEN by name, the recording left open");
    eg_graph_free(ctx, open);
    eg_host_node_free(ctx, node);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    release(r);
}

/* A read-only plane is declared written to a host call: refused BAD_REQUEST by the call, in a recording too, the callback never runs and the plane keeps its
 * contents. Declared read, a read-only plane is accepted and its callback runs. */
static void host_call_access_row(struct rig* r) {
    eg_ctx* ctx = r->ctx;
    double y[N], ya[N], z[N];
    for (int i = 0; i < N; ++i) y[i] = ya[i] = 1.0 + i, z[i] = 0.0;
    struct tensor ty, tya, tz;
    tensor_fill(&ty, N, y, kDLFloat, 64);
    tensor_fill(&tya, N, ya, kDLFloat, 64);
    ty.managed.dl_tensor.device.device_type = tya.managed.dl_tensor.device.device_type = kDLCPU;
    ty.managed.flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
    tya.managed.flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
    eg_plane *py = NULL, *pya = NULL, *pz = host_plane(ctx, &tz, N, z);
    struct host_state st_in_place = { 0 }, st_triple = { 0 };
    eg_host_node *in_place = host_node(ctx, "triple_in_place", hn_triple_in_place, NULL, &st_in_place), *triple = host_node(ctx, "triple", hn_triple, NULL, &st_triple);
    const int ok = eg_plane_wrap(ctx, &ty.managed, &py) == EG_OK && eg_plane_wrap(ctx, &tya.managed, &pya) == EG_OK && pz && in_place && triple;
    eg_plane* one[] = { py };
    const uint32_t read_write[] = { RW_ }, write_only[] = { W_ };
    eg_plane* pair[] = { pya, pz };
    const uint32_t read_then_write[] = { R_, W_ };
    int refusals = ok && refused(host_call(ctx, in_place, 1, one, read_write), EG_BAD_REQUEST, ctx, "read-only") &&
                   refused(host_call(ctx, in_place, 1, one, write_only), EG_BAD_REQUEST, ctx, "read-only");
    const int recording = ok && eg_record_begin(ctx) == EG_OK;
    refusals = refusals && recording && refused(host_call(ctx, in_place, 1, one, read_write), EG_BAD_REQUEST, ctx, "read-only");
    if (recording) refusals = eg_record_abort(ctx) == EG_OK && refusals;
    int unchanged = 1;
    for (int i = 0; i < N; ++i) unchanged = unchanged && y[i] == 1.0 + i;
    verdict(r, refusals && unchanged && st_in_place.calls == 0,
            "eg_host_call declaring a read-only plane written: BAD_REQUEST 'read-only' (immediate and recording), the callback never ran and the plane keeps its contents");
    int accepted = ok && host_call(ctx, triple, 2, pair, read_then_write) == EG_OK && st_triple.calls == 1;
    for (int i = 0; i < N; ++i) accepted = accepted && z[i] == 3.0 * (1.0 + i);
    verdict(r, accepted, "eg_host_call declaring a read-only plane read: accepted, and the callback wrote 3 y into the written plane");
    if (in_place) eg_host_node_free(ctx, in_place);
    if (triple) eg_host_node_free(ctx, triple);
    if (py) eg_plane_free(ctx, py);
    if (pya) eg_plane_free(ctx, pya);
    if (pz) eg_plane_free(ctx, pz);
}

/* eg_reverse of a NULL or an unknown runner, and (on a DEVICE context) eg_graph_driver_graph of a NULL or an unknown graph, are refused BAD_REQUEST by the call, as
 * every other handle is; a crash ends the run, so the row runs last. */
static void bad_handle_rows(struct rig* r) {
    struct eg_bind_desc none;
    memset(&none, 0, sizeof(none));
    none.struct_size = sizeof(none);
    int stranger[64] = { 0 };    /* an address the door never handed out */
    verdict(r, eg_reverse(r->ctx, NULL, &none, &none) == EG_BAD_REQUEST && eg_reverse(r->ctx, (eg_runner*)(void*)stranger, &none, &none) == EG_BAD_REQUEST,
            "eg_reverse of a NULL and of an unknown runner: BAD_REQUEST, no crash");
    if (r->device) {
        uint64_t raw = 0;
        verdict(r, eg_graph_driver_graph(r->ctx, NULL, &raw) == EG_BAD_REQUEST && eg_graph_driver_graph(r->ctx, (const eg_graph*)(void*)stranger, &raw) == EG_BAD_REQUEST,
                "eg_graph_driver_graph of a NULL and of an unknown graph: BAD_REQUEST, no crash");
    }
}

static void host_node_rows(struct rig* r, const struct units* u) {
    host_leaf_row(r, u);
    host_in_place_row(r, u);
    host_int_row(r);
    host_no_vjp_row(r, u);
    host_segment_row(r, u);
    host_call_access_row(r);
}

/* ---- a host step that overwrites a plane the run takes a gradient of ----------------------------------------------------------------------- */

#define OVERWRITE_K 0.25    /* the host step's scale: c <- K x + P c */
#define OVERWRITE_P 0.5     /* the share of the plane's previous value a reading host step keeps */

/* c <- K x over planes {x READ, c WRITE}; with @p keep, c <- K x + P c over {x READ, c READ|WRITE}. */
static int32_t overwrite_run(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes, int keep) {
    double x[LN], c[LN];
    ++((struct host_state*)user)->calls;
    if (n != 2) return 1;
    view_copy(planes[0], x, sizeof(x), 0);
    if (keep) view_copy(planes[1], c, sizeof(c), 0);
    for (int i = 0; i < LN; ++i) c[i] = OVERWRITE_K * x[i] + (keep ? OVERWRITE_P * c[i] : 0.0);
    view_copy(planes[1], c, sizeof(c), 1);
    return 0;
}
static int32_t hn_overwrite(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) { return overwrite_run(user, n, planes, 0); }
static int32_t hn_overwrite_keep(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) { return overwrite_run(user, n, planes, 1); }
/* Their reverse: dx = K dc, and with @p keep the plane's own adjoint, dc_in = P dc. */
static int32_t overwrite_vjp(void* user, int32_t n, struct DLManagedTensorVersioned* const* adjoints_in, struct DLManagedTensorVersioned* const* adjoints_out, int keep) {
    double dc[LN], dx[LN], dp[LN];
    ++((struct host_state*)user)->vjp_calls;
    if (n != 2 || !adjoints_in[1] || !adjoints_out[0] || (keep && !adjoints_out[1])) return 1;
    view_copy(adjoints_in[1], dc, sizeof(dc), 0);
    for (int i = 0; i < LN; ++i) dx[i] = OVERWRITE_K * dc[i], dp[i] = OVERWRITE_P * dc[i];
    view_copy(adjoints_out[0], dx, sizeof(dx), 1);
    if (keep) view_copy(adjoints_out[1], dp, sizeof(dp), 1);
    return 0;
}
static int32_t hn_overwrite_vjp(void* user, int32_t n, struct DLManagedTensorVersioned* const* primals, struct DLManagedTensorVersioned* const* adjoints_in,
                                struct DLManagedTensorVersioned* const* adjoints_out) {
    (void)primals;
    return overwrite_vjp(user, n, adjoints_in, adjoints_out, 0);
}
static int32_t hn_overwrite_keep_vjp(void* user, int32_t n, struct DLManagedTensorVersioned* const* primals, struct DLManagedTensorVersioned* const* adjoints_in,
                                     struct DLManagedTensorVersioned* const* adjoints_out) {
    (void)primals;
    return overwrite_vjp(user, n, adjoints_in, adjoints_out, 1);
}

/* The steps sample i takes: all of them, or with @p stopping the T_i of lin_restart, the host step still running on the samples that have stopped. */
static int overwrite_steps(int i, int steps, int stopping) { return stopping && 1 + (i * 7) % LSTEPS < steps ? 1 + (i * 7) % LSTEPS : steps; }

/* The model of the run: per step the host step sets c <- K x (+ P c), then the unit x <- a x + b + c; J = sum of the final x. Returns J and each sample's final x. */
static double overwrite_j(const double* x0, const double* c0, double a, double b, int steps, int stopping, int keep, double* xend) {
    double j = 0.0;
    for (int i = 0; i < LN; ++i) {
        double x = x0[i], c = c0[i];
        for (int k = 0; k < overwrite_steps(i, steps, stopping); ++k) {
            c = OVERWRITE_K * x + (keep ? OVERWRITE_P * c : 0.0);
            x = a * x + b + c;
        }
        if (xend) xend[i] = x;
        j += x;
    }
    return j;
}

/* One recorded run of @p steps steps whose step graph is one host node over {x READ, c W (or R|W with @p keep)}, c the plane the unit reads and the run takes
 * a gradient of; with @p stopping the samples stop after 1 to 10 steps. With @p refused, the runner is expected to be refused NOT_WRITTEN with @p refused in
 * the reason. Else the final state and every gradient against central differences of the model above (dJ/dx0, dJ/dc0, dJ/da, dJ/db) and, when the plane is
 * only written, its closed form: dJ/dx0 = m^n, dJ/dc0 = 0, dJ/db = (m^n - 1) / (m - 1) per sample, with m = a + K. */
static void host_overwrite_case(struct rig* r, const struct run_units* rc, int steps, int stopping, int keep, eg_host_vjp_fn vjp, const char* refused, const char* what) {
    eg_ctx* ctx = r->ctx;
    struct lin l;
    double seed[LN], cvals[LN], c0[LN], gx[LN], gc[LN], ga = 0.0, gb = 0.0;
    struct tensor tseed, tc, tgx, tgc, tga, tgb;
    for (int i = 0; i < LN; ++i) seed[i] = 1.0, cvals[i] = c0[i] = 0.1 * (i + 1);
    r->n_samples = LN;
    int ok = lin_planes(r, rc, &l, 7);
    for (int i = 0; i < LN && !stopping; ++i) l.T[i] = 1000.0;
    eg_plane *ps = mk(r, &tseed, LN, seed), *pc = mk(r, &tc, LN, cvals);
    eg_plane *pgx = mk(r, &tgx, LN, gx), *pgc = mk(r, &tgc, LN, gc), *pga = mk(r, &tga, 1, &ga), *pgb = mk(r, &tgb, 1, &gb);
    const int32_t cslot = 7;
    eg_plane* const cplanes[] = { pc };
    struct eg_bind_desc b;
    memset(&b, 0, sizeof(b));
    b.struct_size = sizeof(b);
    b.n_planes = 1;
    b.plane_slots = &cslot;
    b.planes = cplanes;
    ok = ok && eg_bind(ctx, l.plan, &b) == EG_OK;
    struct host_state st = { 0 };
    eg_host_node* node = host_node(ctx, "overwrite", keep ? hn_overwrite_keep : hn_overwrite, vjp, &st);
    eg_plane* decl[] = { l.px, pc };
    const uint32_t access[] = { R_, keep ? RW_ : W_ };
    eg_graph* g = NULL;
    ok = ok && node && eg_record_begin(ctx) == EG_OK && host_call(ctx, node, 2, decl, access) == EG_OK && end_diff(ctx, 0, NULL, &g) == EG_OK;
    if (refused != NULL) {
        struct eg_runner_desc d = runner_desc(&l.plan, steps);
        const eg_derived_role roles[2] = { EG_DERIVED_TAPE, EG_DERIVED_STEP_VJP };
        eg_unit* const units[2] = { rc->twin, rc->vjp };
        d.flags = EG_RUN_RECORD, d.n_derived = 2, d.derived_roles = roles, d.derived_units = units, d.window = 1;
        d.step_graphs
            = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, g },
            d.n_step_graphs = 1;
        eg_runner* none = NULL;
        verdict(r, ok && eg_runner_new(ctx, &d, &none) == EG_NOT_WRITTEN && none == NULL && reason_has(ctx, refused), what);
        goto cleanup;
    }
    ok = ok && lin_runner_steps(r, rc, &l, 1, rc->twin, 1, g, steps);
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    up(r);
    ok = ok && eg_run(ctx, l.runner, &rep) == EG_OK;
    const int32_t sslot[] = { 0 }, gslot[] = { 0, 7, 5, 6 };
    eg_plane* const sp[] = { ps };
    eg_plane* const gp[] = { pgx, pgc, pga, pgb };
    struct eg_bind_desc sd, gd;
    memset(&sd, 0, sizeof(sd)), memset(&gd, 0, sizeof(gd));
    sd.struct_size = gd.struct_size = sizeof(sd);
    sd.n_planes = 1, sd.plane_slots = sslot, sd.planes = sp;
    gd.n_planes = 4, gd.plane_slots = gslot, gd.planes = gp;
    ok = ok && eg_reverse(ctx, l.runner, &sd, &gd) == EG_OK;
    down(r);
    double xend[LN];
    overwrite_j(l.x0, c0, LA, LB, steps, stopping, keep, xend);
    int good = ok && st.calls == 2 * steps && st.vjp_calls == steps;    /* the run, then the reverse's recomputation of each step */
    for (int i = 0; good && i < LN; ++i) good = fabs(l.x[i] - xend[i]) <= 1e-11 * (1.0 + fabs(xend[i]));
    verdict(r, good, "the host step ran once per step in the run and once per step in the reverse's recomputation, the reverse once per step, and the run's final state is the model's");
    int closed = good && !keep;
    for (int i = 0; closed && i < LN; ++i) {
        const double m = LA + OVERWRITE_K, mn = pow(m, overwrite_steps(i, steps, stopping));
        closed = fabs(gx[i] - mn) <= 1e-12 * mn && gc[i] == 0.0;
    }
    if (!keep) {
        double want_gb = 0.0;
        for (int i = 0; i < LN; ++i) want_gb += (pow(LA + OVERWRITE_K, overwrite_steps(i, steps, stopping)) - 1.0) / (LA + OVERWRITE_K - 1.0);
        closed = closed && fabs(gb - want_gb) <= 1e-11 * (1.0 + want_gb);
        verdict(r, closed, what);
    }
    const double h = 1e-6;
    double xp[LN], xm[LN], cp[LN], cm[LN];
    int fd = good && fabs(ga - (overwrite_j(l.x0, c0, LA * (1 + h), LB, steps, stopping, keep, NULL) - overwrite_j(l.x0, c0, LA * (1 - h), LB, steps, stopping, keep, NULL)) / (2.0 * h * LA)) <= 1e-6 * (1.0 + fabs(ga)) &&
             fabs(gb - (overwrite_j(l.x0, c0, LA, LB * (1 + h), steps, stopping, keep, NULL) - overwrite_j(l.x0, c0, LA, LB * (1 - h), steps, stopping, keep, NULL)) / (2.0 * h * LB)) <= 1e-6 * (1.0 + fabs(gb));
    for (int i = 0; fd && i < LN; i += 4) {
        memcpy(xp, l.x0, sizeof(xp)), memcpy(xm, l.x0, sizeof(xm)), memcpy(cp, c0, sizeof(cp)), memcpy(cm, c0, sizeof(cm));
        xp[i] += h, xm[i] -= h, cp[i] += h, cm[i] -= h;
        fd = fabs(gx[i] - (overwrite_j(xp, c0, LA, LB, steps, stopping, keep, NULL) - overwrite_j(xm, c0, LA, LB, steps, stopping, keep, NULL)) / (2.0 * h)) <= 1e-6 * (1.0 + fabs(gx[i])) &&
             fabs(gc[i] - (overwrite_j(l.x0, cp, LA, LB, steps, stopping, keep, NULL) - overwrite_j(l.x0, cm, LA, LB, steps, stopping, keep, NULL)) / (2.0 * h)) <= 1e-6 * (1.0 + fabs(gc[i]));
    }
    if (!fd) printf("      dJ/dx0[0] %.10g, dJ/dc0[0] %.10g, dJ/da %.10g, dJ/db %.10g\n", gx[0], gc[0], ga, gb);
    verdict(r, fd, keep ? what : "the same gradients dJ/dx0, dJ/dc0, dJ/da and dJ/db equal central differences of the run");
cleanup:
    if (l.runner) eg_runner_free(ctx, l.runner);
    if (g) eg_graph_free(ctx, g);
    if (node) eg_host_node_free(ctx, node);
    eg_plan_free(ctx, l.plan);
    release(r);
    r->n_samples = 0;
}

static void host_overwrite_rows(struct rig* r, const struct units* u) {
    (void)u;
    if (r->device) return;    /* the read-plane units carry no device image */
    struct run_units rc = { load_run_unit(r, "linc", 0xB0), load_run_unit(r, "linc", 0xB1), load_run_unit(r, "linc_vjp", 0xB2), 0, 0 };
    verdict(r, rc.lin && rc.twin && rc.vjp, "the read-plane runner fixture's step, taping twin and step vjp load, for the host step that overwrites it");
    if (!(rc.lin && rc.twin && rc.vjp)) return;
    host_overwrite_case(r, &rc, 1, 0, 0, hn_overwrite_vjp, NULL,
                        "a host step that fills the plane the unit reads and the run takes a gradient of, one step: dJ/dx0 = a + K, dJ/dc0 = 0 (the start value is overwritten), dJ/db, the closed form");
    host_overwrite_case(r, &rc, LSTEPS, 0, 0, hn_overwrite_vjp, NULL,
                        "the same host step in a counted run of 10 steps: dJ/dx0 = (a + K)^10, dJ/dc0 = 0, dJ/db, the closed form");
    host_overwrite_case(r, &rc, LSTEPS, 1, 0, hn_overwrite_vjp, NULL,
                        "the same host step over samples that stop after 1 to 10 steps (it keeps running on the stopped ones): each sample's gradients are those of its own steps, the closed form");
    host_overwrite_case(r, &rc, LSTEPS, 0, 1, hn_overwrite_keep_vjp, NULL,
                        "a host step that reads the plane before it writes it (c <- K x + P c): the plane's adjoint passes from each step to the one before, and dJ/dc0 is not zero, against central differences");
    host_overwrite_case(r, &rc, LSTEPS, 1, 1, hn_overwrite_keep_vjp, NULL,
                        "the reading host step over samples that stop after 1 to 10 steps: the gradients equal central differences");
    host_overwrite_case(r, &rc, LSTEPS, 0, 0, NULL, "declares no reverse",
                        "a host step with no reverse that overwrites a plane the run takes a gradient of: refused NOT_WRITTEN by name at eg_runner_new, advising to declare it");
    eg_unit_free(r->ctx, rc.lin);
    eg_unit_free(r->ctx, rc.twin);
    eg_unit_free(r->ctx, rc.vjp);
}

#ifdef EG_TEST_CUDA
/* What the door itself captured of one launch, as another library's graph: the door's graph keeps it, @p handle is the driver's. */
static eg_graph* foreign_graph(eg_ctx* ctx, eg_plan* plan, uint64_t* handle) {
    eg_graph* g = NULL;
    const int ok = plan && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, plan, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_driver_graph(ctx, g, handle) == EG_OK;
    return ok ? g : NULL;
}

static eg_status record_child(eg_ctx* ctx, uint32_t flags, uint64_t graph, int n, eg_plane* const* planes, const uint32_t* access, uint64_t vjp, int n_vjp,
    eg_plane* const* vjp_planes, const int32_t* of, const uint32_t* role) {
    struct eg_child_graph_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = flags, d.graph = graph, d.vjp = vjp, d.name = "library";
    d.planes = planes, d.access = access, d.n_planes = n;
    d.vjp_planes = vjp_planes, d.vjp_of = of, d.vjp_role = role, d.n_vjp_planes = n_vjp;
    return eg_record_child_graph(ctx, &d);
}

/* Another handle of the context over the memory of @p plane. */
static eg_plane* second_handle(eg_ctx* ctx, eg_plane* plane) {
    struct DLManagedTensorVersioned* exported = NULL;
    eg_plane* again = NULL;
    return eg_plane_dlpack(ctx, plane, &exported) == EG_OK && eg_plane_wrap(ctx, exported, &again) == EG_OK ? again : NULL;
}

enum child_case { CHILD_CHAIN, CHILD_VALUE_OVERWRITTEN, CHILD_VALUE_ITSELF, CHILD_VALUE_ITSELF_OVERWRITTEN, CHILD_NOT_BITWISE, CHILD_NO_VJP };

/* y = w x (a launch), z = y^2 (a child graph), o = z (a copy), J = sum of o: dJ/dx = 2 w^2 x and dJ/dw = 2 w sum x^2, the closed form, at two inputs.
 * The reverse is square_vjp captured over buffers of its own: VALUE of y, COTANGENT of z, GRADIENT of y. A later launch may write 0.25 x into y: the
 * reverse then reads what the node read. The buffer may be y itself when nothing writes y later; a later write is refused as the recording ends. */
static void child_reverse_row(struct rig* r, const struct units* u, enum child_case which, const char* what) {
    eg_ctx* ctx = r->ctx;
    const int later = which == CHILD_VALUE_OVERWRITTEN || which == CHILD_VALUE_ITSELF_OVERWRITTEN;
    double x[N], w[1], w2[1] = { 0.25 }, y[N] = { 0 }, z[N] = { 0 }, o[N] = { 0 }, one[N], gx[N], gw[1], val[N], cot[N], grad[N], want_gx[N], want_gw[1];
    struct tensor tx, tw, tw2, ty, tz, to, t1, tgx, tgw, tval, tcot, tgrad;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0, gx[i] = -7.0, val[i] = cot[i] = grad[i] = 9.0;
    gw[0] = -7.0;
    eg_plane *px = mk(r, &tx, N, x), *pw = mk(r, &tw, 1, w), *pw2 = mk(r, &tw2, 1, w2), *py = mk(r, &ty, N, y), *pz = mk(r, &tz, N, z), *po = mk(r, &to, N, o), *p1 = mk(r, &t1, N, one);
    eg_plane *pgx = mk(r, &tgx, N, gx), *pgw = mk(r, &tgw, 1, gw), *pval = mk(r, &tval, N, val), *pcot = mk(r, &tcot, N, cot), *pgrad = mk(r, &tgrad, N, grad);
    eg_plane* const value = which == CHILD_VALUE_ITSELF || which == CHILD_VALUE_ITSELF_OVERWRITTEN ? py : pval;
    eg_plane *a1[] = { px, pw, py }, *a2[] = { px, pw2, py }, *fwd[] = { py, pz }, *rev[] = { value, pcot, pgrad };
    eg_plan *f1 = plan_with(r, u->scale, 3, a1, NULL), *f2 = plan_with(r, u->scale, 3, a2, NULL), *square = plan_with(r, u->square, 2, fwd, NULL);
    eg_plan* square_vjp = plan_with(r, u->square_vjp, 3, rev, NULL);
    uint64_t graph = 0, vjp = 0;
    eg_graph *theirs = foreign_graph(ctx, square, &graph), *theirs_vjp = foreign_graph(ctx, square_vjp, &vjp), *g = NULL;
    const uint32_t access[2] = { EG_ACCESS_READ, EG_ACCESS_WRITE }, role[3] = { EG_CHILD_VALUE, EG_CHILD_COTANGENT, EG_CHILD_GRADIENT };
    const int32_t of[3] = { 0, 1, 0 };
    const struct eg_node_vjp vjps[] = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp }, { sizeof(struct eg_node_vjp), 1, u->scale_vjp } };
    int ok = f1 && f2 && theirs && theirs_vjp && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK &&
             record_child(ctx, which == CHILD_NOT_BITWISE ? EG_CHILD_NOT_BITWISE : 0, graph, 2, fwd, access, which == CHILD_NO_VJP ? 0 : vjp, which == CHILD_NO_VJP ? 0 : 3, rev, of, role) == EG_OK &&
             eg_copy(ctx, pz, po) == EG_OK && (!later || eg_launch(ctx, f2, NULL) == EG_OK);
    const int itself = which == CHILD_VALUE_ITSELF_OVERWRITTEN;
    if (itself) {    /* refused, and the recording is left open: it ends plain */
        ok = ok && refused(end_diff(ctx, 2, vjps, &g), EG_NOT_WRITTEN, ctx, "eg_record_end: child graph 'library' vjp_planes[0] is the forward plane 'planes[0]', which leaf 1 writes; capture the reverse over a buffer of its own") &&
             eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK;
        verdict(r, ok, what);
    } else {
        ok = ok && end_diff(ctx, later ? 2 : 1, vjps, &g) == EG_OK;
    }
    if (!ok) reason_has(ctx, "\x01"), (void)eg_record_abort(ctx);
    if (theirs) eg_graph_free(ctx, theirs);    /* the recording took its clones */
    if (theirs_vjp) eg_graph_free(ctx, theirs_vjp);
    eg_plane *in[] = { px, pw }, *gr[] = { pgx, pgw };
    for (int round = 0; ok && !itself && round < 2; ++round) {
        want_gw[0] = 0.0;
        for (int i = 0; i < N; ++i) x[i] += 0.5 * round, want_gx[i] = 2.0 * w[0] * w[0] * x[i], want_gw[0] += 2.0 * w[0] * x[i] * x[i];
        up(r);
        ok = eg_graph_launch(ctx, g) == EG_OK;
        if (which == CHILD_NO_VJP) {
            ok = ok && refused(reverse(ctx, g, po, p1, 2, in, gr), EG_BAD_REQUEST, ctx, "a gradient flows through child graph 'library' (leaf 1), which has no vjp");
            down(r);
            ok = ok && gx[0] == -7.0 && gw[0] == -7.0;
            continue;
        }
        if (which == CHILD_NOT_BITWISE) {
            uint8_t bitwise[2] = { 9, 9 };
            struct eg_graph_reverse_desc d;
            memset(&d, 0, sizeof(d));
            d.struct_size = sizeof(d), d.n_seeds = 1, d.outputs = &po, d.seeds = &p1, d.n_grads = 2, d.inputs = in, d.grads = gr, d.bitwise = bitwise;
            d.flags = EG_REVERSE_STRICT;
            ok = ok && refused(eg_graph_reverse(ctx, g, &d), EG_BAD_REQUEST, ctx, "comes through the reverse of child graph 'library', declared not bit-reproducible");
            d.flags = 0;
            ok = ok && eg_graph_reverse(ctx, g, &d) == EG_OK && bitwise[0] == 0 && bitwise[1] == 0;
        } else {
            ok = ok && reverse(ctx, g, po, p1, 2, in, gr) == EG_OK;
        }
        down(r);
        ok = ok && close_to(gx, want_gx, N) && close_to(gw, want_gw, 1);
        for (int i = 0; i < N; ++i) ok = ok && o[i] == (w[0] * x[i]) * (w[0] * x[i]) && (!later || y[i] == 0.25 * x[i]);
    }
    if (!itself) verdict(r, ok, what);
    if (g) eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1), eg_plan_free(ctx, f2), eg_plan_free(ctx, square), eg_plan_free(ctx, square_vjp);
    release(r);
}

/* z = n x in a child graph that reads the int32 plane n, which a later copy overwrites: the reverse fills its VALUE buffer with the first contents, so
 * dJ/dx = n for J = sum z. */
static void child_int_value_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], w[1], z[N] = { 0 }, o[N] = { 0 }, one[N], gx[N], cot[N] = { 0 }, grad[N] = { 0 }, want[N];
    int32_t n[N], other[N], val[N];
    struct tensor tx, tz, to, t1, tgx, tcot, tgrad, tn, tother, tval;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0, gx[i] = -7.0, n[i] = i - 2, other[i] = 50 + i, val[i] = 0, want[i] = n[i];
    eg_plane *px = mk(r, &tx, N, x), *pz = mk(r, &tz, N, z), *po = mk(r, &to, N, o), *p1 = mk(r, &t1, N, one), *pgx = mk(r, &tgx, N, gx), *pcot = mk(r, &tcot, N, cot), *pgrad = mk(r, &tgrad, N, grad);
    eg_plane *pn = mk_i32(r, &tn, N, n), *pother = mk_i32(r, &tother, N, other), *pval = mk_i32(r, &tval, N, val);
    eg_plane *fwd[] = { px, pn, pz }, *rev[] = { pval, pcot, pgrad };
    eg_plan *forward = plan_with(r, u->iscale, 3, fwd, NULL), *back = plan_with(r, u->iscale_vjp, 3, rev, NULL);
    uint64_t graph = 0, vjp = 0;
    eg_graph *theirs = foreign_graph(ctx, forward, &graph), *theirs_vjp = foreign_graph(ctx, back, &vjp), *g = NULL;
    const uint32_t access[3] = { EG_ACCESS_READ, EG_ACCESS_READ, EG_ACCESS_WRITE }, role[3] = { EG_CHILD_VALUE, EG_CHILD_COTANGENT, EG_CHILD_GRADIENT };
    const int32_t of[3] = { 1, 2, 0 };
    up(r);
    int ok = theirs && theirs_vjp && eg_record_begin(ctx) == EG_OK && record_child(ctx, 0, graph, 3, fwd, access, vjp, 3, rev, of, role) == EG_OK && eg_copy(ctx, pz, po) == EG_OK &&
             eg_copy(ctx, pother, pn) == EG_OK && end_diff(ctx, 0, NULL, &g) == EG_OK;
    if (!ok) reason_has(ctx, "\x01"), (void)eg_record_abort(ctx);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, po, p1, 1, &px, &pgx) == EG_OK;
    down(r);
    verdict(r, ok && close_to(gx, want, N) && n[0] == 50, "the reverse of a child graph reads an int plane as the node read it, though a later copy overwrote it: dz/dx = n");
    if (g) eg_graph_free(ctx, g);
    if (theirs) eg_graph_free(ctx, theirs);
    if (theirs_vjp) eg_graph_free(ctx, theirs_vjp);
    eg_plan_free(ctx, forward), eg_plan_free(ctx, back);
    release(r);
}

/* y <- w y in place, in a child graph (declared READ | WRITE): the plane's adjoint is replaced, dJ/dy0 = w for J = sum of y after it; and what a
 * request with a reverse is refused for on a device. */
static void child_in_place_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double y0[N], w[1], y[N] = { 0 }, o[N] = { 0 }, one[N], g0[N], cot[N] = { 0 }, grad[N] = { 0 }, unused[1] = { 0 }, value[N] = { 0 }, want[N], plain[N] = { 0 };
    struct tensor t0, tw, ty, to, t1, tg0, tcot, tgrad, tun, tval, tplain, tcount;
    int32_t count[1] = { 3 };
    fill(y0, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0, g0[i] = -7.0, want[i] = w[0];
    eg_plane *p0 = mk(r, &t0, N, y0), *pw = mk(r, &tw, 1, w), *py = mk(r, &ty, N, y), *po = mk(r, &to, N, o), *p1 = mk(r, &t1, N, one), *pg0 = mk(r, &tg0, N, g0), *pcot = mk(r, &tcot, N, cot);
    eg_plane *pgrad = mk(r, &tgrad, N, grad), *pun = mk(r, &tun, 1, unused), *pval = mk(r, &tval, N, value), *pc = mk_i32(r, &tcount, 1, count), *ph = host_plane(ctx, &tplain, N, plain);
    eg_plane *fwd[] = { py, pw, py }, *rev[] = { pval, pw, pcot, pgrad, pun };
    eg_plan* forward = plan_with(r, u->scale, 3, fwd, NULL);
    uint64_t graph = 0, vjp = 0;
    /* scale_vjp has five slots, one more than plan_with binds */
    struct eg_plan_desc pd;
    memset(&pd, 0, sizeof(pd));
    pd.struct_size = sizeof(pd), pd.unit = u->scale_vjp, pd.structure = EG_STRUCTURE_DEVICE, pd.policy = EG_REDUCE_COMPENSATED, pd.n_samples = N;
    eg_plan* back = NULL;
    const int32_t slots[5] = { 0, 1, 2, 3, 4 };
    double per_sample[N] = { 0 };
    struct tensor tps;
    rev[4] = mk(r, &tps, N, per_sample);    /* bar_w, one row per sample */
    struct eg_bind_desc b;
    memset(&b, 0, sizeof(b));
    b.struct_size = sizeof(b), b.n_planes = 5, b.plane_slots = slots, b.planes = rev;
    int ok = forward && eg_plan_new(ctx, &pd, &back) == EG_OK && eg_bind(ctx, back, &b) == EG_OK;
    eg_graph *theirs = foreign_graph(ctx, forward, &graph), *theirs_vjp = foreign_graph(ctx, back, &vjp), *g = NULL;
    eg_plane *planes[2] = { py, pw }, *buffers[2] = { pcot, pgrad };
    const uint32_t access[2] = { EG_ACCESS_READ | EG_ACCESS_WRITE, EG_ACCESS_READ }, role[2] = { EG_CHILD_COTANGENT, EG_CHILD_GRADIENT };
    const int32_t of[2] = { 0, 0 };
    up(r);
    ok = ok && theirs && theirs_vjp && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, p0, py) == EG_OK && record_child(ctx, 0, graph, 2, planes, access, vjp, 2, buffers, of, role) == EG_OK &&
         eg_copy(ctx, py, po) == EG_OK && end_diff(ctx, 0, NULL, &g) == EG_OK;
    if (!ok) reason_has(ctx, "\x01"), (void)eg_record_abort(ctx);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, po, p1, 1, &p0, &pg0) == EG_OK;
    down(r);
    verdict(r, ok && close_to(g0, want, N), "a child graph that writes a plane in place: the plane's adjoint is replaced by the reverse graph's, dJ/dy0 = w");
    if (g) eg_graph_free(ctx, g);

    /* the same array under a second handle, host memory, a plane of another node, and a body of a WHILE */
    eg_plane *again = second_handle(ctx, py), *p0_again = second_handle(ctx, p0);
    ok = again && p0_again;
    eg_plane *aliased[2] = { pcot, again }, *hosted[2] = { pcot, ph }, *elsewhere[2] = { pcot, p0_again };
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, p0, po) == EG_OK &&
         refused(record_child(ctx, 0, graph, 2, planes, access, vjp, 2, aliased, of, role), EG_BAD_REQUEST, ctx, "vjp_planes[1]: the buffer is memory of the declared plane planes[0]") &&
         refused(record_child(ctx, 0, graph, 2, planes, access, vjp, 2, hosted, of, role), EG_BAD_REQUEST, ctx, "plane 'vjp_planes[1]' is not memory of this context's device 0") &&
         refused(record_child(ctx, 0, graph, 2, planes, access, vjp, 2, elsewhere, of, role), EG_BAD_REQUEST, ctx, "vjp_planes[1]: the buffer is a plane of another node of the recording") &&
         eg_record_abort(ctx) == EG_OK;
    verdict(r, ok, "a reverse buffer that is a declared plane under another handle, host memory, or a plane of another node: each refused BAD_REQUEST by name");
    if (again) eg_plane_free(ctx, again);    /* releases the export it took */
    if (p0_again) eg_plane_free(ctx, p0_again);
    ok = eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, 3) == EG_OK && record_child(ctx, 0, graph, 2, planes, access, vjp, 2, buffers, of, role) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK && refused(end_diff(ctx, 0, NULL, &g), EG_NOT_WRITTEN, ctx, "child graph 'library' inside a WHILE body writes 'planes[0]', which the tape tracks; record it outside the loop");
    (void)eg_record_abort(ctx);
    verdict(r, ok, "EG_RECORD_DIFF over a child graph that writes inside a WHILE body: refused NOT_WRITTEN by name");
    ok = eg_record_begin(ctx) == EG_OK && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, 3) == EG_OK && record_child(ctx, 0, graph, 2, planes, access, 0, 0, NULL, NULL, NULL) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK && refused(end_diff(ctx, 0, NULL, &g), EG_NOT_WRITTEN, ctx, "child graph 'library' inside a WHILE body writes 'planes[0]', which the tape tracks; record it outside the loop");
    (void)eg_record_abort(ctx);
    verdict(r, ok, "the same child graph with no vjp inside a WHILE body: EG_RECORD_DIFF refuses it NOT_WRITTEN by the same name");
    if (theirs) eg_graph_free(ctx, theirs);
    if (theirs_vjp) eg_graph_free(ctx, theirs_vjp);
    eg_plan_free(ctx, forward), eg_plan_free(ctx, back);
    eg_plane_free(ctx, ph);
    release(r);
}

/* z = x in a child graph whose reverse adds into its GRADIENT buffer (kadd over the identity key), as an accumulating reverse of another library does:
 * the door zeroes the buffer before each reverse, so dJ/dx = 1 at the first and at the second one for J = sum z. */
static void child_accumulating_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], w[1], z[N] = { 0 }, o[N] = { 0 }, one[N], gx[N], cot[N] = { 0 }, grad[N];
    int32_t n[N], key[N];
    struct tensor tx, tz, to, t1, tgx, tcot, tgrad, tn, tkey;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0, gx[i] = -7.0, grad[i] = 9.0, n[i] = 1, key[i] = i;
    eg_plane *px = mk(r, &tx, N, x), *pz = mk(r, &tz, N, z), *po = mk(r, &to, N, o), *p1 = mk(r, &t1, N, one), *pgx = mk(r, &tgx, N, gx), *pcot = mk(r, &tcot, N, cot), *pgrad = mk(r, &tgrad, N, grad);
    eg_plane *pn = mk_i32(r, &tn, N, n), *pkey = mk_i32(r, &tkey, N, key);
    eg_unit* add = load(r, "kadd_plain", 0x27);
    eg_plane *fwd[] = { px, pn, pz }, *rev[] = { pcot, pkey, pgrad };
    eg_plan *forward = plan_with(r, u->iscale, 3, fwd, NULL), *back = plan_with(r, add, 3, rev, NULL);
    uint64_t graph = 0, vjp = 0;
    eg_graph *theirs = foreign_graph(ctx, forward, &graph), *theirs_vjp = foreign_graph(ctx, back, &vjp), *g = NULL;
    const uint32_t access[3] = { EG_ACCESS_READ, EG_ACCESS_READ, EG_ACCESS_WRITE }, role[2] = { EG_CHILD_COTANGENT, EG_CHILD_GRADIENT };
    const int32_t of[2] = { 2, 0 };
    eg_plane* buffers[2] = { pcot, pgrad };
    up(r);
    int ok = theirs && theirs_vjp && eg_record_begin(ctx) == EG_OK && record_child(ctx, 0, graph, 3, fwd, access, vjp, 2, buffers, of, role) == EG_OK && eg_copy(ctx, pz, po) == EG_OK &&
             end_diff(ctx, 0, NULL, &g) == EG_OK;
    if (!ok) reason_has(ctx, "\x01"), (void)eg_record_abort(ctx);
    for (int round = 0; ok && round < 2; ++round) {
        ok = eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, po, p1, 1, &px, &pgx) == EG_OK;
        down(r);
        ok = ok && close_to(gx, one, N);
    }
    verdict(r, ok, "a child graph whose reverse adds into its GRADIENT buffer: the buffer starts at zero at each of two reverses, dJ/dx = 1");
    if (g) eg_graph_free(ctx, g);
    if (theirs) eg_graph_free(ctx, theirs);
    if (theirs_vjp) eg_graph_free(ctx, theirs_vjp);
    eg_plan_free(ctx, forward), eg_plan_free(ctx, back);
    release(r);
}

/* The buffers of a child graph's reverse are the reverse's alone, and its handle keeps them: z = x^2 with square_vjp over buffers of its own, dJ/dx = 2 x
 * for J = sum z after every refusal. */
static void child_buffer_rows(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], w[1], q[N], z[N] = { 0 }, o[N] = { 0 }, one[N], gx[N], val[N] = { 0 }, val2[N] = { 0 }, cot[N] = { 0 }, grad[N] = { 0 }, want[N];
    struct tensor tx, tw, tq, tz, to, t1, tgx, tval, tval2, tcot, tgrad;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0, gx[i] = -7.0, q[i] = 3.0, want[i] = 2.0 * x[i];
    eg_plane *px = mk(r, &tx, N, x), *pw = mk(r, &tw, 1, w), *pq = mk(r, &tq, N, q), *pz = mk(r, &tz, N, z), *po = mk(r, &to, N, o), *p1 = mk(r, &t1, N, one), *pgx = mk(r, &tgx, N, gx);
    eg_plane *pval = mk(r, &tval, N, val), *pval2 = mk(r, &tval2, N, val2), *pcot = mk(r, &tcot, N, cot), *pgrad = mk(r, &tgrad, N, grad);
    eg_plane *grad_again = second_handle(ctx, pgrad), *fwd[2] = { px, pz }, *rev[3] = { pval, pcot, pgrad }, *moved[3] = { pval2, pcot, pgrad }, *shared[3] = { pval, pcot, pcot };
    eg_plane *of_buffer[2] = { pval, po }, *elsewhere[2] = { pq, po }, *from_buffer[3] = { pcot, pw, po };
    eg_plan *square = plan_with(r, u->square, 2, fwd, NULL), *back = plan_with(r, u->square_vjp, 3, rev, NULL), *second = plan_with(r, u->square, 2, elsewhere, NULL), *third = plan_with(r, u->square, 2, of_buffer, NULL);
    eg_plan* reads_buffer = plan_with(r, u->scale, 3, from_buffer, NULL);
    uint64_t graph = 0, vjp = 0, graph2 = 0, graph3 = 0;
    eg_graph *theirs = foreign_graph(ctx, square, &graph), *theirs_vjp = foreign_graph(ctx, back, &vjp), *g = NULL, *g2 = NULL;
    eg_graph *theirs2 = foreign_graph(ctx, second, &graph2), *theirs3 = foreign_graph(ctx, third, &graph3);
    const uint32_t access[2] = { EG_ACCESS_READ, EG_ACCESS_WRITE }, role[3] = { EG_CHILD_VALUE, EG_CHILD_COTANGENT, EG_CHILD_GRADIENT };
    const int32_t of[3] = { 0, 1, 0 };
    up(r);
    const int made = theirs && theirs_vjp && theirs2 && theirs3 && grad_again && reads_buffer;
    eg_plane *over_read[3] = { pval, pcot, pq }, *over_written[3] = { pval, pcot, po };
    const int recorded = made && eg_record_begin(ctx) == EG_OK && record_child(ctx, 0, graph2, 2, elsewhere, access, 0, 0, NULL, NULL, NULL) == EG_OK;
    const int earlier = recorded && refused(record_child(ctx, 0, graph, 2, fwd, access, vjp, 3, over_read, of, role), EG_BAD_REQUEST, ctx, "child graph 'library' vjp_planes[2]: the buffer is a plane of another node of the recording") &&
                        refused(record_child(ctx, 0, graph, 2, fwd, access, vjp, 3, over_written, of, role), EG_BAD_REQUEST, ctx, "child graph 'library' vjp_planes[2]: the buffer is a plane of another node of the recording");
    const int closed = recorded && eg_record_abort(ctx) == EG_OK;
    verdict(r, earlier && closed, "a reverse buffer of a child graph that is an array an earlier child graph reads, or one it writes: each refused BAD_REQUEST by name");
    const int open = made && eg_record_begin(ctx) == EG_OK && refused(record_child(ctx, 0, graph, 2, fwd, access, vjp, 3, shared, of, role), EG_BAD_REQUEST, ctx, "child graph 'library' vjp_planes[2]: the buffer is memory of vjp_planes[1]");
    verdict(r, open, "one array as two reverse buffers of a child graph: refused BAD_REQUEST by name");
    int ok = open && record_child(ctx, 0, graph, 2, fwd, access, vjp, 3, rev, of, role) == EG_OK;
    const int write = ok && refused(eg_copy(ctx, pq, pval), EG_BAD_REQUEST, ctx, "the array is memory of vjp_planes[0] of child graph 'library', which its reverse graph alone uses");
    const int read = ok && refused(eg_copy(ctx, grad_again, po), EG_BAD_REQUEST, ctx, "the array is memory of vjp_planes[2] of child graph 'library'");
    const int launch = ok && refused(eg_launch(ctx, reads_buffer, NULL), EG_BAD_REQUEST, ctx, "the array is memory of vjp_planes[1] of child graph 'library'");
    if (!(write && read && launch)) printf("      write %d, read %d, launch %d\n", write, read, launch);
    verdict(r, write && read && launch, "a later copy into a VALUE buffer, a copy out of a GRADIENT buffer under a second handle, and a launch that reads a COTANGENT buffer: each refused BAD_REQUEST by name");
    const int reused = ok && refused(record_child(ctx, 0, graph2, 2, elsewhere, access, vjp, 3, rev, of, role), EG_BAD_REQUEST, ctx, "child graph 'library' vjp_planes[0]: the array is memory of vjp_planes[0] of child graph 'library'");
    const int forward = ok && refused(record_child(ctx, 0, graph3, 2, of_buffer, access, 0, 0, NULL, NULL, NULL), EG_BAD_REQUEST, ctx, "child graph 'library' planes[0]: the array is memory of vjp_planes[0] of child graph 'library'");
    if (!(reused && forward)) printf("      reused %d, forward %d\n", reused, forward);
    verdict(r, reused && forward, "a later child graph over the reverse buffers of an earlier one, as buffers and as a plane it reads: each refused BAD_REQUEST by name");
    ok = ok && eg_copy(ctx, pz, po) == EG_OK && end_diff(ctx, 0, NULL, &g) == EG_OK;
    if (!ok) reason_has(ctx, "\x01"), (void)eg_record_abort(ctx);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, po, p1, 1, &px, &pgx) == EG_OK;
    down(r);
    verdict(r, ok && close_to(gx, want, N), "the recording those refusals left open: it replays, and dJ/dx = 2 x");
    const int held = g && eg_record_begin(ctx) == EG_OK && refused(record_child(ctx, 0, graph, 2, fwd, access, vjp, 3, moved, of, role), EG_BAD_REQUEST, ctx,
                                                              "child graph 'library': this graph was declared before over other arrays (vjp_planes[0]); a captured graph keeps the arrays it was captured with") && eg_record_abort(ctx) == EG_OK;
    if (g) eg_graph_free(ctx, g);
    const int freed = held && eg_record_begin(ctx) == EG_OK && record_child(ctx, 0, graph, 2, fwd, access, vjp, 3, moved, of, role) == EG_OK && eg_record_abort(ctx) == EG_OK;
    verdict(r, held && freed, "a vjp handle a live graph holds, declared over other buffers: refused BAD_REQUEST by name, and taken once that graph is freed");
    if (g2) eg_graph_free(ctx, g2);
    eg_graph* const captured[4] = { theirs, theirs_vjp, theirs2, theirs3 };
    for (int i = 0; i < 4; ++i)
        if (captured[i]) eg_graph_free(ctx, captured[i]);
    if (grad_again) eg_plane_free(ctx, grad_again);
    eg_plan_free(ctx, square), eg_plan_free(ctx, back), eg_plan_free(ctx, second), eg_plan_free(ctx, third), eg_plan_free(ctx, reads_buffer);
    release(r);
}

/* y = w x (a launch), z = y^2 (a child graph held constant), o = z and p = y (copies): the gradient of sum o is zero, that of sum p is w. */
static void child_constant_row(struct rig* r, const struct units* u) {
    eg_ctx* ctx = r->ctx;
    double x[N], w[1], y[N] = { 0 }, z[N] = { 0 }, o[N] = { 0 }, p[N] = { 0 }, one[N], gx[N], gp[N], want[N], none[N] = { 0 }, cot[N] = { 0 };
    struct tensor tx, tw, ty, tz, to, tp, t1, tgx, tgp, tcot;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0, gx[i] = gp[i] = -7.0, want[i] = w[0];
    eg_plane *px = mk(r, &tx, N, x), *pw = mk(r, &tw, 1, w), *py = mk(r, &ty, N, y), *pz = mk(r, &tz, N, z), *po = mk(r, &to, N, o), *pp = mk(r, &tp, N, p), *p1 = mk(r, &t1, N, one);
    eg_plane *pgx = mk(r, &tgx, N, gx), *pgp = mk(r, &tgp, N, gp), *pcot = mk(r, &tcot, N, cot);
    eg_plane *a1[] = { px, pw, py }, *fwd[] = { py, pz };
    eg_plan *f1 = plan_with(r, u->scale, 3, a1, NULL), *square = plan_with(r, u->square, 2, fwd, NULL);
    uint64_t graph = 0;
    eg_graph *theirs = foreign_graph(ctx, square, &graph), *g = NULL;
    const uint32_t access[2] = { EG_ACCESS_READ, EG_ACCESS_WRITE }, role[1] = { EG_CHILD_COTANGENT };
    const int32_t of[1] = { 1 };
    const struct eg_node_vjp vjps[] = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    up(r);
    int ok = theirs && eg_record_begin(ctx) == EG_OK && refused(record_child(ctx, EG_CHILD_CONSTANT, graph, 2, fwd, access, graph, 1, &pcot, of, role), EG_BAD_REQUEST, ctx, "child graph 'library': EG_CHILD_CONSTANT with a vjp") &&
             refused(record_child(ctx, 4u, graph, 2, fwd, access, 0, 0, NULL, NULL, NULL), EG_BAD_REQUEST, ctx, "child graph 'library': eg_child_graph_desc.flags: unknown bits 4");
    verdict(r, ok, "a child graph with EG_CHILD_CONSTANT and a vjp, and one with an unknown flag: each refused BAD_REQUEST by name");
    ok = ok && eg_launch(ctx, f1, NULL) == EG_OK && record_child(ctx, EG_CHILD_CONSTANT, graph, 2, fwd, access, 0, 0, NULL, NULL, NULL) == EG_OK && eg_copy(ctx, pz, po) == EG_OK && eg_copy(ctx, py, pp) == EG_OK &&
         end_diff(ctx, 1, vjps, &g) == EG_OK;
    if (!ok) reason_has(ctx, "\x01"), (void)eg_record_abort(ctx);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && reverse(ctx, g, po, p1, 1, &px, &pgx) == EG_OK && reverse(ctx, g, pp, p1, 1, &px, &pgp) == EG_OK;
    down(r);
    verdict(r, ok && o[1] == (w[0] * x[1]) * (w[0] * x[1]) && close_to(gx, none, N) && close_to(gp, want, N),
            "a child graph held constant: it runs, a gradient that arrives at it ends there as zero, and the one beside it is w");
    if (g) eg_graph_free(ctx, g);
    if (theirs) eg_graph_free(ctx, theirs);
    eg_plan_free(ctx, f1), eg_plan_free(ctx, square);
    release(r);
}

static void child_reverse_rows(struct rig* r, const struct units* u) {
    child_reverse_row(r, u, CHILD_CHAIN, "eg_graph_reverse through a launch, a child graph and a copy: dJ/dx = 2 w^2 x and dJ/dw match the closed form at two inputs");
    child_reverse_row(r, u, CHILD_VALUE_OVERWRITTEN, "a later launch overwrites what the child graph read: its reverse reads the value the node read");
    child_reverse_row(r, u, CHILD_VALUE_ITSELF, "a plane that is its own VALUE buffer and is not written later: the gradients match the closed form");
    child_reverse_row(r, u, CHILD_VALUE_ITSELF_OVERWRITTEN, "a plane that is its own VALUE buffer and a later launch writes: EG_RECORD_DIFF refuses it NOT_WRITTEN by name, and the recording ends plain and replays");
    child_buffer_rows(r, u);
    child_constant_row(r, u);
    child_reverse_row(r, u, CHILD_NOT_BITWISE, "a child graph with EG_CHILD_NOT_BITWISE: its gradients are right and reported not bitwise, and EG_REVERSE_STRICT refuses them naming it");
    child_reverse_row(r, u, CHILD_NO_VJP, "a gradient through a child graph with no reverse graph: refused BAD_REQUEST by name, and no gradient is written");
    child_int_value_row(r, u);
    child_accumulating_row(r, u);
    child_in_place_row(r, u);
}

/* The host side of a row's copies: page-locked memory, which a captured copy reaches by DMA, or plain memory, which the graph stages. */
enum host_memory { PAGE_LOCKED, PLAIN };

static double* host_memory_new(enum host_memory kind) {
    void* data = NULL;
    if (kind == PLAIN) return calloc(N, sizeof(double));
    return cudaMallocHost(&data, N * sizeof(double)) == cudaSuccess ? data : NULL;
}

static void host_memory_free(enum host_memory kind, double* data) {
    if (kind == PLAIN) free(data);
    else cudaFreeHost(data);
}

/* A verdict that names the memory of the row's host planes. */
static void memory_verdict(struct rig* r, enum host_memory kind, int ok, const char* what) {
    char text[400];
    snprintf(text, sizeof(text), "%s (%s host memory)", what, kind == PLAIN ? "plain" : "page-locked");
    verdict(r, ok, text);
}

/* A host input copied to the device, scaled by a launch (y = w x), and copied back to a host plane, J = sum of the host output: the reverse runs the copies back
 * across memory kinds. dJ/dx (a host plane) = w per element and dJ/dw = sum x, the closed form. Device contexts only. */
static void host_copy_row(struct rig* r, const struct units* u, enum host_memory kind) {
    eg_ctx* ctx = r->ctx;
    double *hx = NULL, *hy = NULL;
    double w[1], x0[N], dx_host[N], dy_host[N], one[N], gx[N], gw[1] = { 0.0 }, want_gw = 0.0;
    hx = host_memory_new(kind), hy = host_memory_new(kind);
    int ok = hx && hy;
    fill(x0, w, 0.5);
    memset(dx_host, 0, sizeof(dx_host));
    memset(dy_host, 0, sizeof(dy_host));
    for (int i = 0; i < N; ++i) one[i] = 1.0, hx[i] = x0[i], hy[i] = 0.0, want_gw += x0[i];
    struct tensor thx, thy, t1, tgx, tdx, tdy, tw, tgw;
    eg_plane *phx = ok ? host_plane(ctx, &thx, N, hx) : NULL, *phy = ok ? host_plane(ctx, &thy, N, hy) : NULL, *p1 = host_plane(ctx, &t1, N, one), *pgx = host_plane(ctx, &tgx, N, gx);
    eg_plane *pdx = mk(r, &tdx, N, dx_host), *pdy = mk(r, &tdy, N, dy_host), *pw = mk(r, &tw, 1, w), *pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { pdx, pw, pdy };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* graph = NULL;
    up(r);
    ok = ok && phx && phy && f && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, phx, pdx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && eg_copy(ctx, pdy, phy) == EG_OK &&
         end_diff(ctx, 1, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK && eg_sync(ctx) == EG_OK;
    eg_plane *in[] = { phx, pw }, *gr[] = { pgx, pgw };
    ok = ok && reverse(ctx, graph, phy, p1, 2, in, gr) == EG_OK;
    down(r);
    double want_gx[N];
    int forward = ok;
    for (int i = 0; i < N; ++i) want_gx[i] = w[0], forward = forward && hy[i] == w[0] * x0[i];
    memory_verdict(r, kind, ok && forward && close_to(gx, want_gx, N) && close_to(gw, &want_gw, 1),
            "eg_graph_reverse through host->device copy, launch, device->host copy: the host output is w x, and dJ/dx (a host plane) and dJ/dw match the closed form");
    if (graph) eg_graph_free(ctx, graph);
    if (f) eg_plan_free(ctx, f);
    if (phx) eg_plane_free(ctx, phx);
    if (phy) eg_plane_free(ctx, phy);
    eg_plane_free(ctx, p1);
    eg_plane_free(ctx, pgx);
    release(r);
    host_memory_free(kind, hx);
    host_memory_free(kind, hy);
}

/* y = w1 x (a DEVICE launch), z = w2 y (a HOST launch over host planes), o = w3 z (a DEVICE launch), the data crossing memory by copies, J = sum o. The
 * launches are numbered in call order whatever their structure: the host launch is 1 and the DEVICE launch after it is 2. dJ/dx = w1 w2 w3, dJ/dw1 =
 * w2 w3 sum x, dJ/dw2 = w1 w3 sum x, dJ/dw3 = w1 w2 sum x. With @p with_after false the recording ends with the host launch and J = sum z. */
static void host_launch_row(struct rig* r, const struct units* u, int with_after, enum host_memory kind) {
    eg_ctx* ctx = r->ctx;
    double *hx = NULL, *hy = NULL, *hz = NULL;
    hx = host_memory_new(kind), hy = host_memory_new(kind), hz = host_memory_new(kind);
    int ok = hx && hy && hz;
    double x0[N], w1[1], w2[1] = { 1.5 }, w3[1] = { 0.75 }, dxd[N], dyd[N], dzd[N], dod[N], one[N], gx[N], g1[1] = { 0.0 }, g2[1] = { 0.0 }, g3[1] = { 0.0 };
    fill(x0, w1, 0.5);
    double sum_x = 0.0;
    for (int i = 0; i < N; ++i) one[i] = 1.0, hx[i] = x0[i], hy[i] = hz[i] = 0.0, dxd[i] = dyd[i] = dzd[i] = dod[i] = 0.0, sum_x += x0[i];
    struct tensor thone, thx, thy, thz, tdx, tdy, tdz, tdo, tw1, tw2, tw3, tg1, tg2, tg3, tone, tgx;
    eg_plane *phx = ok ? host_plane(ctx, &thx, N, hx) : NULL, *phy = ok ? host_plane(ctx, &thy, N, hy) : NULL, *phz = ok ? host_plane(ctx, &thz, N, hz) : NULL;
    eg_plane *pdx = mk(r, &tdx, N, dxd), *pdy = mk(r, &tdy, N, dyd), *pdz = mk(r, &tdz, N, dzd), *pdo = mk(r, &tdo, N, dod);
    eg_plane *pw1 = mk(r, &tw1, 1, w1), *pw3 = mk(r, &tw3, 1, w3), *pg1 = mk(r, &tg1, 1, g1), *pg3 = mk(r, &tg3, 1, g3), *pseed = mk(r, &tone, N, one);
    eg_plane *phone = host_plane(ctx, &thone, N, one), *pw2 = host_plane(ctx, &tw2, 1, w2), *pg2 = host_plane(ctx, &tg2, 1, g2), *pgx = host_plane(ctx, &tgx, N, gx);
    eg_plane *a1[] = { pdx, pw1, pdy }, *a2[] = { phy, pw2, phz }, *a3[] = { pdz, pw3, pdo };
    eg_plan* f1 = plan_with(r, u->scale, 3, a1, NULL);
    eg_plan* f2 = plan_in(r, EG_STRUCTURE_HOST_SERIAL, u->scale, 3, a2, NULL);
    eg_plan* f3 = plan_with(r, u->scale, 3, a3, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 2, u->scale_vjp } };
    eg_graph* graph = NULL;
    up(r);
    ok = ok && phx && phy && phz && phone && pw2 && pg2 && pgx && f1 && f2 && f3 && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, phx, pdx) == EG_OK &&
         eg_launch(ctx, f1, NULL) == EG_OK && eg_copy(ctx, pdy, phy) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK;
    if (with_after)
        ok = ok && eg_copy(ctx, phz, pdz) == EG_OK && eg_launch(ctx, f3, NULL) == EG_OK;
    ok = ok && end_diff(ctx, with_after ? 3 : 2, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK && eg_sync(ctx) == EG_OK;
    eg_plane *in[] = { phx, pw1, pw2, pw3 }, *gr[] = { pgx, pg1, pg2, pg3 };
    ok = ok && reverse(ctx, graph, with_after ? pdo : phz, with_after ? pseed : phone, with_after ? 4 : 3, in, gr) == EG_OK;
    down(r);
    int forward = ok;
    for (int i = 0; i < N; ++i) forward = forward && hz[i] == w2[0] * (w1[0] * x0[i]);
    double want_gx[N], want_g[3];
    for (int i = 0; i < N; ++i) want_gx[i] = w1[0] * w2[0] * (with_after ? w3[0] : 1.0);
    want_g[0] = w2[0] * (with_after ? w3[0] : 1.0) * sum_x;
    want_g[1] = w1[0] * (with_after ? w3[0] : 1.0) * sum_x;
    want_g[2] = w1[0] * w2[0] * sum_x;
    double got_g[3] = { g1[0], g2[0], g3[0] };
    memory_verdict(r, kind, ok && forward && close_to(gx, want_gx, N) && close_to(got_g, want_g, with_after ? 3 : 2),
            with_after ? "eg_graph_reverse through a DEVICE launch, a HOST launch and a DEVICE launch (vjps by call order 0, 1, 2): dJ/dx and the three dJ/dw match the closed form"
                       : "eg_graph_reverse through a DEVICE launch and a HOST launch of a device recording: dJ/dx and dJ/dw match the closed form");
    if (graph) eg_graph_free(ctx, graph);
    if (f1) eg_plan_free(ctx, f1);
    if (f2) eg_plan_free(ctx, f2);
    if (f3) eg_plan_free(ctx, f3);
    if (phx) eg_plane_free(ctx, phx);
    if (phy) eg_plane_free(ctx, phy);
    if (phz) eg_plane_free(ctx, phz);
    if (pw2) eg_plane_free(ctx, pw2);
    if (pg2) eg_plane_free(ctx, pg2);
    if (pgx) eg_plane_free(ctx, pgx);
    if (phone) eg_plane_free(ctx, phone);
    release(r);
    host_memory_free(kind, hx);
    host_memory_free(kind, hy);
    host_memory_free(kind, hz);
}

/* A host plane a HOST launch reads is written again by a later copy: the tape keeps its first contents (in host memory, by a host node of the capture) and the
 * reverse reads them. y = w1 x (DEVICE), hy <- y, z = w2 hy (HOST), then hy <- v where v = w3 x (a second DEVICE launch) overwrites hy; J = sum z, so
 * dJ/dx = w1 w2, dJ/dw1 = w2 sum x, dJ/dw2 = w1 sum x, and dJ/dw3 = 0. A tape that missed the copy would give dJ/dw2 = w3 sum x. */
static void host_overwrite_row(struct rig* r, const struct units* u, enum host_memory kind) {
    eg_ctx* ctx = r->ctx;
    double *hx = NULL, *hy = NULL, *hz = NULL;
    hx = host_memory_new(kind), hy = host_memory_new(kind), hz = host_memory_new(kind);
    int ok = hx && hy && hz;
    double x0[N], w1[1], w2[1] = { 1.5 }, w3[1] = { 0.25 }, dxd[N], dyd[N], dvd[N], one[N], gx[N], g1[1] = { 0.0 }, g2[1] = { 0.0 }, sum_x = 0.0;
    fill(x0, w1, 0.5);
    for (int i = 0; i < N; ++i) one[i] = 1.0, hx[i] = x0[i], hy[i] = hz[i] = 0.0, dxd[i] = dyd[i] = dvd[i] = 0.0, sum_x += x0[i];
    struct tensor thone, thx, thy, thz, tdx, tdy, tdv, tw1, tw2, tw3, tg1, tg2, tgx;
    eg_plane *phx = ok ? host_plane(ctx, &thx, N, hx) : NULL, *phy = ok ? host_plane(ctx, &thy, N, hy) : NULL, *phz = ok ? host_plane(ctx, &thz, N, hz) : NULL;
    eg_plane *pdx = mk(r, &tdx, N, dxd), *pdy = mk(r, &tdy, N, dyd), *pdv = mk(r, &tdv, N, dvd);
    eg_plane *pw1 = mk(r, &tw1, 1, w1), *pw3 = mk(r, &tw3, 1, w3), *pg1 = mk(r, &tg1, 1, g1);
    eg_plane *phone = host_plane(ctx, &thone, N, one), *pw2 = host_plane(ctx, &tw2, 1, w2), *pg2 = host_plane(ctx, &tg2, 1, g2), *pgx = host_plane(ctx, &tgx, N, gx);
    eg_plane *a1[] = { pdx, pw1, pdy }, *a2[] = { phy, pw2, phz }, *a3[] = { pdx, pw3, pdv };
    eg_plan* f1 = plan_with(r, u->scale, 3, a1, NULL);
    eg_plan* f2 = plan_in(r, EG_STRUCTURE_HOST_SERIAL, u->scale, 3, a2, NULL);
    eg_plan* f3 = plan_with(r, u->scale, 3, a3, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 2, u->scale_vjp } };
    eg_graph* graph = NULL;
    up(r);
    ok = ok && phx && phy && phz && phone && pw2 && pg2 && pgx && f1 && f2 && f3 && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, phx, pdx) == EG_OK &&
         eg_launch(ctx, f1, NULL) == EG_OK && eg_copy(ctx, pdy, phy) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK && eg_launch(ctx, f3, NULL) == EG_OK &&
         eg_copy(ctx, pdv, phy) == EG_OK && end_diff(ctx, 3, vjps, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK && eg_sync(ctx) == EG_OK;
    eg_plane *in[] = { phx, pw1, pw2 }, *gr[] = { pgx, pg1, pg2 };
    ok = ok && reverse(ctx, graph, phz, phone, 3, in, gr) == EG_OK;
    down(r);
    int forward = ok;
    for (int i = 0; i < N; ++i) forward = forward && hz[i] == w2[0] * (w1[0] * x0[i]) && hy[i] == w3[0] * x0[i];
    double want_gx[N], want_g[2] = { w2[0] * sum_x, w1[0] * sum_x }, got_g[2] = { g1[0], g2[0] };
    for (int i = 0; i < N; ++i) want_gx[i] = w1[0] * w2[0];
    memory_verdict(r, kind, ok && forward && close_to(gx, want_gx, N) && close_to(got_g, want_g, 2),
            "eg_graph_reverse through a HOST launch whose host input a later copy overwrites: the tape's host copy gives dJ/dx, dJ/dw1 and dJ/dw2 of the first contents");
    if (graph) eg_graph_free(ctx, graph);
    if (f1) eg_plan_free(ctx, f1);
    if (f2) eg_plan_free(ctx, f2);
    if (f3) eg_plan_free(ctx, f3);
    if (phx) eg_plane_free(ctx, phx);
    if (phy) eg_plane_free(ctx, phy);
    if (phz) eg_plane_free(ctx, phz);
    if (pw2) eg_plane_free(ctx, pw2);
    if (pg2) eg_plane_free(ctx, pg2);
    if (pgx) eg_plane_free(ctx, pgx);
    if (phone) eg_plane_free(ctx, phone);
    release(r);
    host_memory_free(kind, hx);
    host_memory_free(kind, hy);
    host_memory_free(kind, hz);
}
#endif

/* ---- every other refusal of a tape plan leaves the recording open
 * ------------------------------------------------------------ */

/* The planes and plans of those rows. y = w x (f) is recorded first and v = w y
 * (h) after the refusal, so v = w^2 x shows both replayed, in order. */
struct opened {
    double x[N], w[1], y[N], z[N], v[N], t[N];
    double* pinned; /* the host plane of the host-call row (device contexts) */
    int32_t ni[N], nj[N], order[N], on[N];
    struct tensor tx, tw, ty, tz, tv, tt, tni, tnj, torder, ton, tpinned;
    eg_plane *px, *pw, *py, *pz, *pv, *pt, *pni, *pnj, *porder, *pon, *phost;
    eg_plan *f, *g, *h, *twice, *ints;
    eg_host_node* node;
};

/* One refused tape plan: what is recorded after f, the description, and the
 * refusal it gets. */
struct tape_refusal {
    int (*record)(eg_ctx* ctx, struct opened* s);
    int32_t n_vjps;
    const struct eg_node_vjp* vjps;
    eg_status want;
    const char *part, *what;
};

static int record_square(eg_ctx* ctx, struct opened* s)
{
    return eg_launch(ctx, s->g, NULL) == EG_OK;
}
static int record_one_plane_twice(eg_ctx* ctx, struct opened* s)
{
    return eg_launch(ctx, s->twice, NULL) == EG_OK;
}

/* @p body inside a WHILE of cap 2 over a condition that stays set. */
static int in_while(
    eg_ctx* ctx, struct opened* s, int (*body)(eg_ctx*, struct opened*))
{
    return cond_open(ctx, EG_COND_WHILE, 0, s->pon, 0, 2) == EG_OK
        && body(ctx, s) && eg_record_cond_end(ctx) == EG_OK;
}
static int record_ints(eg_ctx* ctx, struct opened* s)
{
    return eg_launch(ctx, s->ints, NULL) == EG_OK;
}
static int record_ints_copy(eg_ctx* ctx, struct opened* s)
{
    return record_ints(ctx, s) && eg_copy(ctx, s->pnj, s->pni) == EG_OK;
}
static int record_winners(eg_ctx* ctx, struct opened* s)
{
    const struct eg_scan_desc d
        = { sizeof(d), 0, s->px, s->pt, EG_SCAN_MAX, 0, s->pni };
    return eg_scan(ctx, &d) == EG_OK;
}
static int record_int_reorder(eg_ctx* ctx, struct opened* s)
{
    eg_plane* const moved[]        = { s->pt, s->pnj };
    const struct eg_reorder_desc d = { sizeof(d), 0, 2, 0, moved, s->porder };
    return eg_reorder(ctx, &d) == EG_OK;
}
static int record_untracked_int(eg_ctx* ctx, struct opened* s)
{
    return in_while(ctx, s, record_ints);
}
static int record_while_copy(eg_ctx* ctx, struct opened* s)
{
    return in_while(ctx, s, record_ints_copy);
}
static int record_while_winners(eg_ctx* ctx, struct opened* s)
{
    return in_while(ctx, s, record_winners);
}
static int record_while_reorder(eg_ctx* ctx, struct opened* s)
{
    return in_while(ctx, s, record_int_reorder);
}

static void opened_case(
    struct rig* r, struct opened* s, const struct tape_refusal* c)
{
    eg_ctx* ctx = r->ctx;
    double want[N];
    for (int i = 0; i < N; ++i) {
        s->y[i] = s->v[i] = 0.0;
        want[i]           = 1.7 * (1.7 * s->x[i]);
    }
    up(r);
    eg_graph *none = NULL, *plain = NULL;
    int ok = eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, s->f, NULL) == EG_OK && c->record(ctx, s)
        && refused(
            end_diff(ctx, c->n_vjps, c->vjps, &none), c->want, ctx, c->part)
        && none == NULL;
    ok = ok && eg_launch(ctx, s->h, NULL) == EG_OK
        && eg_record_end(ctx, NULL, &plain) == EG_OK
        && eg_graph_launch(ctx, plain) == EG_OK;
    down(r);
    ok = ok && close_to(s->v, want, N);
    ok = ok && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, s->f, NULL) == EG_OK && c->record(ctx, s)
        && refused(
            end_diff(ctx, c->n_vjps, c->vjps, &none), c->want, ctx, c->part)
        && eg_record_abort(ctx) == EG_OK;
    char what[400];
    snprintf(what, sizeof(what),
        "EG_RECORD_DIFF over %s: refused by name; the recording stays open, "
        "takes one more launch, replays plain, and aborts",
        c->what);
    verdict(r, ok, what);
    if (!ok)
        (void)eg_record_abort(
            ctx); /* a failed case leaves no recording for the next */
    if (plain)
        eg_graph_free(ctx, plain);
}

static void opened_up(struct rig* r, const struct units* u, struct opened* s)
{
    memset(s, 0, sizeof(*s));
    fill(s->x, s->w, 0.5);
    for (int i = 0; i < N; ++i) {
        s->on[i]    = 1;
        s->order[i] = i;
    }
    s->px = mk(r, &s->tx, N, s->x), s->pw = mk(r, &s->tw, 1, s->w),
    s->py = mk(r, &s->ty, N, s->y), s->pz = mk(r, &s->tz, N, s->z);
    s->pv = mk(r, &s->tv, N, s->v), s->pt = mk(r, &s->tt, N, s->t);
    s->pni        = mk_i32(r, &s->tni, N, s->ni),
    s->pnj        = mk_i32(r, &s->tnj, N, s->nj);
    s->porder     = mk_i32(r, &s->torder, N, s->order),
    s->pon        = mk_i32(r, &s->ton, N, s->on);
    eg_plane *a[] = { s->px, s->pw, s->py }, *b[] = { s->py, s->pz },
             *c[] = { s->py, s->pw, s->pv };
    eg_plane *e[] = { s->pz, s->pw, s->pz }, *f[] = { s->px, s->pni, s->pt };
    s->f          = plan_with(r, u->scale, 3, a, NULL);
    s->g          = plan_with(r, u->square, 2, b, NULL);
    s->h          = plan_with(r, u->scale, 3, c, NULL);
    s->twice = plan_with(r, u->scale, 3, e, NULL);
    s->ints  = plan_with(r, u->iscale, 3, f, NULL);
}

static void opened_down(struct rig* r, struct opened* s)
{
    eg_plan* const all[] = { s->f, s->g, s->h, s->twice, s->ints };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i)
        if (all[i])
            eg_plan_free(r->ctx, all[i]);
    release(r);
}

static void tape_refusal_rows(struct rig* r, const struct units* u)
{
    struct opened s;
    opened_up(r, u, &s);
    verdict(r, s.f && s.g && s.h && s.twice && s.ints,
        "the plans of the refused tape plan rows are made");
    const struct eg_node_vjp past[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 7, u->square_vjp } };
    const struct eg_node_vjp doubled[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    const struct eg_node_vjp tape[]
        = { { sizeof(struct eg_node_vjp), 0, u->tape_vjp } },
        unlinked[] = { { sizeof(struct eg_node_vjp), 0, u->open_vjp } };
    const struct eg_node_vjp reads_int[]
        = { { sizeof(struct eg_node_vjp), 1, u->iscale_vjp } };
    const struct tape_refusal cases[]    = {
        { record_square, 1, NULL, EG_BAD_REQUEST, "without vjps",
            "a count of vjps with no vjps" },
        { record_square, 2, past, EG_BAD_REQUEST, "out of range",
            "a vjp of a launch ordinal out of range" },
        { record_square, 2, doubled, EG_BAD_REQUEST, "given twice",
            "a launch ordinal given twice" },
        { record_square, 1, tape, EG_BAD_REQUEST, "no tape slot",
            "a vjp that links a tape row" },
        { record_square, 1, unlinked, EG_BAD_REQUEST, "has no link",
            "a vjp with an unlinked slot" },
        { record_one_plane_twice, 0, NULL, EG_BAD_REQUEST, "name one plane",
            "a launch whose two slots name one plane" },
        { record_untracked_int, 0, NULL, EG_NOT_WRITTEN,
            "not a real plane the tape tracks",
            "a WHILE whose launch binds an int plane the tape does not track" },
        { record_while_copy, 1, reads_int, EG_NOT_WRITTEN,
            "overwrites an int plane a vjp reads",
            "a WHILE whose copy overwrites an int plane a vjp reads" },
        /* the rest are recorded on a host context only: a device context
         * refuses a scan's winner plane at the call, and a device capture of a
         * reorder inside a WHILE fails with or without the tape */
        { record_while_winners, 0, NULL, EG_NOT_WRITTEN,
            "writes a winner plane",
            "a WHILE holding a scan that writes its winners" },
        { record_while_reorder, 0, NULL, EG_NOT_WRITTEN,
            "moves an integer plane",
            "a WHILE holding a reorder of an int plane" },
    };
    for (size_t i = 0;
        i + (r->device ? 2 : 0) < sizeof(cases) / sizeof(cases[0]); ++i)
        opened_case(r, &s, &cases[i]);
    opened_down(r, &s);
}

#ifdef EG_TEST_CUDA
static int record_inner_while(eg_ctx* ctx, struct opened* s)
{
    return in_while(ctx, s, record_square);
}
static int record_two_whiles(eg_ctx* ctx, struct opened* s)
{
    return in_while(ctx, s, record_inner_while);
}

/* What only a DEVICE recording refuses when its tape is planned. */
static void device_tape_refusal_rows(struct rig* r, const struct units* u)
{
    struct opened s;
    opened_up(r, u, &s);
    struct host_state st = { 0 };
    s.node = host_node(r->ctx, "square_in_place", hn_square_in_place,
        hn_square_in_place_vjp, &st);
    int ok
        = cudaMallocHost((void**)&s.pinned, N * sizeof(double)) == cudaSuccess;
    if (ok)
        memset(s.pinned, 0, N * sizeof(double));
    s.phost = ok ? host_plane(r->ctx, &s.tpinned, N, s.pinned) : NULL;
    verdict(r, s.f && s.g && s.h && s.node && s.phost,
        "the plans, host node and host plane of the device tape refusal rows "
        "are made");
    const struct tape_refusal cases[] = {
        { record_two_whiles, 0, NULL, EG_NOT_WRITTEN, "two nested WHILE loops",
            "a launch inside two nested WHILE loops" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        opened_case(r, &s, &cases[i]);
    if (s.phost)
        eg_plane_free(r->ctx, s.phost);
    if (s.node)
        eg_host_node_free(r->ctx, s.node);
    opened_down(r, &s);
    cudaFreeHost(s.pinned);
}
#endif

/* ---- adding writes: a launch that only adds into a plane passes its adjoint
 * on ----------------------------------------------------- */

/* One program over a plane acc, the units adding into it by key. @p ops, in
 * order: '1' / '2' add x1 / x2 into acc, 'D' one launch that adds x2 once and
 * twice into acc under two slots, 'S' stores acc = w z, 'R' reads y = w acc,
 * '(' ... ')' an IF on a flag. With @p passes the program is the body of a
 * WHILE of cap @p cap that makes that many passes. J = <t, acc> + <s, y> (s
 * only with an 'R'), and the gradients are dJ/dx1 = (x1_t t + x1_s w s)[key],
 * dJ/dx2 the same with x2 (zero when its IF is skipped), dJ/dacc0 = a_t t + a_s
 * w s for the value acc held before the graph, and dJ/dz = w (z_t t + z_s w s).
 */
struct add_case {
    const char* what;
    const char* ops;
    int passes, cap;
    double x1_t, x1_s, x2_t, x2_s, a_t, a_s, z_t, z_s;
};

static const struct add_case add_cases[] = {
    { "two launches add by key into one plane", "12", 0, 0, 1, 0, 1, 0, 1, 0, 0,
        0 },
    { "add, add, then a read of the sum", "12R", 0, 0, 1, 1, 1, 1, 1, 1, 0, 0 },
    { "a read, then an add into the plane read", "R1", 0, 0, 1, 0, 0, 0, 1, 1,
        0, 0 },
    { "add, read, add", "1R2", 0, 0, 1, 1, 1, 0, 1, 1, 0, 0 },
    { "a store, then an add", "S1", 0, 0, 1, 0, 0, 0, 0, 0, 1, 0 },
    { "a store, a read, then an add", "SR1", 0, 0, 1, 0, 0, 0, 0, 0, 1, 1 },
    { "an add, then one launch adding into the plane under two slots", "1D", 0,
        0, 1, 0, 3, 0, 1, 0, 0, 0 },
    { "a WHILE body that adds, one pass", "1", 1, 4, 1, 0, 0, 0, 1, 0, 0, 0 },
    { "a WHILE body that adds, three passes", "1", 3, 4, 3, 0, 0, 0, 1, 0, 0,
        0 },
    { "a WHILE body that adds, 37 passes in windows of 16", "1", 37, 40, 37, 0,
        0, 0, 1, 0, 0, 0 },
    { "a WHILE body that adds twice, one pass", "12", 1, 4, 1, 0, 1, 0, 1, 0, 0,
        0 },
    { "a WHILE body that adds twice, three passes", "12", 3, 4, 3, 0, 3, 0, 1,
        0, 0, 0 },
    { "a WHILE body that adds and reads, three passes", "1R", 3, 4, 3, 3, 0, 0,
        1, 1, 0, 0 },
    { "a WHILE body that stores, then adds, three passes", "S1", 3, 4, 1, 0, 0,
        0, 0, 0, 1, 0 },
    { "an add, then an add under an IF that runs or is skipped", "1(2)", 0, 0,
        1, 0, 1, 0, 1, 0, 0, 0 },
    { "a store, then an add under an IF that runs or is skipped", "S(2)", 0, 0,
        0, 0, 1, 0, 0, 0, 1, 0 },
};

struct add_units {
    eg_unit *add, *add_vjp, *two, *two_vjp;
};

/* The values of one case: the forward's inputs, the seeds t (of acc) and s (of
 * y), and the planes' host arrays. */
struct add_values {
    double x1[N], x2[N], a0[N], z[N], w[1], t[N], s[N], acc[N], y[N],
        grad[4][N];
    int32_t key[N], counter[N], flags[4];
};

/* J of one launch of @p g from the initial values of @p v. */
static int add_forward(struct rig* r, eg_graph* g, const struct add_case* c,
    struct add_values* v, double* j)
{
    memcpy(v->acc, v->a0, sizeof(v->acc));
    for (int i = 0; i < N; ++i)
        v->counter[i] = c->passes;
    up(r);
    const int ok = eg_graph_launch(r->ctx, g) == EG_OK;
    down(r);
    *j = 0.0;
    for (int i = 0; i < N; ++i)
        *j += v->t[i] * v->acc[i]
            + (strchr(c->ops, 'R') != NULL ? v->s[i] * v->y[i] : 0.0);
    return ok;
}

static void add_row(struct rig* r, const struct units* u,
    const struct add_units* au, const struct add_case* c)
{
    eg_ctx* ctx         = r->ctx;
    struct add_values v = {
        .w = { 1.7 }, .key = { 0, 1, 1, 2, 6, 2, 1 }, .flags = { 7, 7, 1, 7 }
    };
    for (int i = 0; i < N; ++i) {
        v.x1[i] = 0.5 + 0.3 * i;
        v.x2[i] = -1.25 + 0.2 * i;
        v.a0[i] = 0.1 * i;
        v.z[i]  = 0.7 - 0.15 * i;
        v.t[i]  = 1.0 + 0.5 * i;
        v.s[i]  = 2.0 - 0.25 * i * i;
    }
    struct tensor tn[15];
    eg_plane *px1 = mk(r, &tn[0], N, v.x1), *px2 = mk(r, &tn[1], N, v.x2),
             *pz = mk(r, &tn[2], N, v.z), *pacc = mk(r, &tn[3], N, v.acc);
    eg_plane *py = mk(r, &tn[4], N, v.y), *pt = mk(r, &tn[5], N, v.t),
             *ps = mk(r, &tn[6], N, v.s), *pw = mk(r, &tn[7], 1, v.w);
    eg_plane* pg[4];
    for (int k = 0; k < 4; ++k)
        pg[k] = mk(r, &tn[8 + k], N, v.grad[k]);
    eg_plane *pk     = mk_i32(r, &tn[12], N, v.key),
             *pc     = mk_i32(r, &tn[13], N, v.counter),
             *pf     = mk_i32(r, &tn[14], 4, v.flags);
    eg_plane *add1[] = { px1, pk, pacc }, *add2[] = { px2, pk, pacc },
             *two[]   = { px2, pk, pacc, pacc };
    eg_plane *store[] = { pz, pw, pacc }, *read[] = { pacc, pw, py },
             *tick[]  = { pc };
    eg_plan* plans[5] = { NULL };
    struct eg_node_vjp vjps[4];
    int32_t n   = 0;
    eg_graph* g = NULL;
    for (const char* op = c->ops; *op != '\0';
        ++op) { /* the plans, bound before the recording */
        if (*op == '(' || *op == ')')
            continue;
        plans[n]       = *op == '1' ? plan_with(r, au->add, 3, add1, NULL)
                  : *op == '2'      ? plan_with(r, au->add, 3, add2, NULL)
                  : *op == 'D'      ? plan_with(r, au->two, 4, two, NULL)
                  : *op == 'S'      ? plan_with(r, u->scale, 3, store, NULL)
                                    : plan_with(r, u->scale, 3, read, NULL);
        vjps[n].struct_size = sizeof(struct eg_node_vjp);
        vjps[n].launch = n;
        vjps[n].vjp    = *op == 'D'       ? au->two_vjp
               : *op == '1' || *op == '2' ? au->add_vjp
                                          : u->scale_vjp;
        ++n;
    }
    if (c->passes > 0)
        plans[4] = plan_with(r, u->tick, 1, tick, NULL);
    up(r);
    int ok = eg_record_begin(ctx) == EG_OK;
    if (c->passes > 0)
        ok = ok && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, c->cap) == EG_OK;
    int32_t at = 0;
    for (const char* op = c->ops; ok && *op != '\0'; ++op) {
        if (*op == '(')
            ok = cond_open(ctx, EG_COND_IF, 0, pf, 2, 0) == EG_OK;
        else if (*op == ')')
            ok = eg_record_cond_end(ctx) == EG_OK;
        else
            ok = plans[at] != NULL
                && eg_launch(ctx, plans[at++], NULL) == EG_OK;
    }
    if (c->passes > 0)
        ok = ok && plans[4] != NULL && eg_launch(ctx, plans[4], NULL) == EG_OK
            && eg_record_cond_end(ctx) == EG_OK;
    ok = ok && end_diff(ctx, n, vjps, &g) == EG_OK;
    if (!ok) {
        reason_has(ctx, "\x01");
        eg_record_abort(ctx);
    }
    /* the gradients asked for: x1, x2, acc as it was before the graph (unless a
     * store comes first), z */
    double* const value[4]   = { v.x1, v.x2, v.a0, v.z };
    eg_plane* const plane[4] = { px1, px2, pacc, pz };
    const int has[4]         = { strchr(c->ops, '1') != NULL,
                strpbrk(c->ops, "2D") != NULL, c->ops[strcspn(c->ops, "12DSR")] != 'S',
                strchr(c->ops, 'S') != NULL };
    for (int sample = 1; ok && sample >= (strchr(c->ops, '(') != NULL ? 0 : 1);
        --sample) {
        v.flags[2] = sample;
        double j = 0.0, side[2], fd[4][N] = { { 0 } };
        for (int k = 0; ok && k < 4; ++k)
            for (int i = 0; ok && has[k] && i < N; ++i) {
                const double at = value[k][i], h = 1e-3;
                for (int d = 0; d < 2; ++d) {
                    value[k][i] = d == 0 ? at + h : at - h;
                    ok          = ok && add_forward(r, g, c, &v, &side[d]);
                }
                value[k][i] = at;
                fd[k][i]    = (side[0] - side[1]) / (2.0 * h);
            }
        ok                   = ok && add_forward(r, g, c, &v, &j);
        eg_plane *outputs[2] = { pacc, py }, *seeds[2] = { pt, ps }, *in[4],
                 *grads[4];
        struct eg_graph_reverse_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_seeds     = strchr(c->ops, 'R') != NULL ? 2 : 1;
        d.outputs     = outputs;
        d.seeds       = seeds;
        for (int k = 0; k < 4; ++k)
            if (has[k]) {
                in[d.n_grads]      = plane[k];
                grads[d.n_grads++] = pg[k];
            }
        d.inputs = in;
        d.grads  = grads;
        up(r);
        ok = ok && eg_graph_reverse(ctx, g, &d) == EG_OK;
        down(r);
        if (!ok)
            reason_has(ctx, "\x01");
        for (int k = 0; ok && k < 4; ++k)
            for (int i = 0; ok && has[k] && i < N; ++i) {
                const double ws = strchr(c->ops, 'R') != NULL ? v.w[0] : 0.0;
                double want     = 0.0;
                if (k < 2) {
                    const int key = v.key[i];
                    want          = (k == 0 ? c->x1_t : c->x2_t) * v.t[key]
                        + (k == 0 ? c->x1_s : c->x2_s) * ws * v.s[key];
                    if (k == 1 && sample == 0)
                        want = 0.0;
                } else {
                    want = (k == 2 ? c->a_t : c->z_t) * v.t[i]
                        + (k == 2 ? c->a_s : c->z_s) * ws * v.s[i];
                    if (k == 3)
                        want *= v.w[0];
                }
                ok = fabs(v.grad[k][i] - want) <= 1e-12 * (1.0 + fabs(want))
                    && fabs(fd[k][i] - v.grad[k][i])
                        <= 1e-8 * (1.0 + fabs(want));
                if (!ok)
                    printf("      %s [%d], flag %d: reverse %.12g, closed form "
                           "%.12g, central %.12g\n",
                        k == 0       ? "x1"
                            : k == 1 ? "x2"
                            : k == 2 ? "acc0"
                                     : "z",
                        i, sample, v.grad[k][i], want, fd[k][i]);
            }
    }
    char what[256];
    snprintf(what, sizeof(what),
        "adding writes, %s: every gradient equals its closed form and central "
        "differences of the graph",
        c->what);
    verdict(r, ok, what);
    if (g)
        eg_graph_free(ctx, g);
    for (int k = 0; k < 5; ++k)
        if (plans[k])
            eg_plan_free(ctx, plans[k]);
    release(r);
}

/* A bound plane under an EG_SLOT_ZEROED slot keeps what it holds: the launch's
 * writes fold into it. */
static void add_kept_row(struct rig* r, eg_unit* add)
{
    double x[N], acc[N], want[N];
    int32_t key[N] = { 0, 1, 1, 2, 6, 2, 1 };
    for (int i = 0; i < N; ++i) {
        x[i]   = 0.5 + 0.3 * i;
        acc[i] = want[i] = 100.0;
    }
    for (int i = 0; i < N; ++i)
        want[key[i]] += x[i];
    struct tensor tn[3];
    eg_plane* planes[] = { mk(r, &tn[0], N, x), mk_i32(r, &tn[1], N, key),
        mk(r, &tn[2], N, acc) };
    eg_plan* plan      = plan_with(r, add, 3, planes, NULL);
    up(r);
    int ok = plan != NULL && eg_launch(r->ctx, plan, NULL) == EG_OK;
    down(r);
    for (int i = 0; ok && i < N; ++i)
        ok = fabs(acc[i] - want[i]) <= 1e-12 * want[i];
    verdict(r, ok,
        "adding writes, a bound plane preset to 100: the launch folds its sums "
        "into what the plane holds");
    if (plan)
        eg_plan_free(r->ctx, plan);
    release(r);
}

static void add_rows(struct rig* r, const struct units* u)
{
    const struct add_units au
        = { load(r, "kadd_plain", 0x27), load(r, "kadd_plain_vjp", 0x28),
              load(r, "kadd_two", 0x29), load(r, "kadd_two_vjp", 0x2a) };
    verdict(r, au.add && au.add_vjp && au.two && au.two_vjp,
        "the graph fixture's adding units load");
    add_kept_row(r, au.add);
    for (size_t i = 0; i < sizeof(add_cases) / sizeof(add_cases[0]); ++i)
        add_row(r, u, &au, &add_cases[i]);
}

static struct units load_units(struct rig* r) {
    const struct units u = { load(r, "scale", 0x10), load(r, "scale_vjp", 0x11),
        load(r, "square", 0x12), load(r, "square_vjp", 0x13),
        load(r, "mul2", 0x14), load(r, "mul2_vjp", 0x15),
        load(r, "uscale", 0x16), load(r, "uscale_vjp", 0x17),
        load(r, "scale_tape_vjp", 0x18), load(r, "scale_open_vjp", 0x19),
        load(r, "fan", 0x1a), load(r, "fan_vjp", 0x1b), load(r, "norm2", 0x1c),
        load(r, "norm2_vjp", 0x1d), load(r, "tick", 0x1e),
        load(r, "scale_scatter_vjp", 0x1f), load(r, "iscale", 0x20),
        load(r, "iscale_vjp", 0x21), load(r, "scale_vjp_comp", 0x22),
        load(r, "cscale", 0x23), load(r, "cscale_vjp", 0x24),
        load(r, "kadd", 0x25), load(r, "kadd_vjp", 0x26) };
    verdict(r,
        u.scale && u.scale_vjp && u.square && u.square_vjp && u.mul2
            && u.mul2_vjp && u.uscale && u.uscale_vjp && u.tape_vjp
            && u.open_vjp && u.fan && u.fan_vjp && u.norm2 && u.norm2_vjp
            && u.tick && u.scatter_vjp && u.iscale && u.iscale_vjp
            && u.scale_vjp_comp && u.cscale && u.cscale_vjp && u.kadd
            && u.kadd_vjp,
        "the graph fixture's twenty-three units load");
    return u;
}

/* Stores that may leave elements as they were. y = a^2 (square), then a second leaf stores part of y; J = <s, y>. The second
 * leaf is mscale (y = 2 x where the mask t is clear) or kset (y[key[i]] = 2 x[i] for key[i] >= 0). Closed forms: dJ/da = 2 a s at
 * the elements the second leaf did not store, else 0; dJ/dx = 2 s of the element the sample stored, else 0. */
enum partial_case { MASKED, KEYED, MASK_REWRITTEN, MASK_RETIRED_IN_WHILE, MASK_MARKED_AFTER_WHILE, NO_EARLIER_WRITER, UNSTATED, UNSTATED_ALONE };

static void partial_store_row(struct rig* r, enum partial_case which, const char* what) {
    eg_ctx* ctx = r->ctx;
    double a[N], x[N], y[N], s[N], ga[N], gx[N], gy[N], want_a[N], want_x[N], want_y[N];
    uint8_t t[N];
    int32_t key[N] = { 4, -1, 1, 2, -1, -1, -1 }, count[N];
    double left[N] = { 1, 9, 2, 9, 3, 1, 9 };
    struct tensor ta, tx, ty, ts, tga, tgx, tgy, tt, tk, tl, tc;
    const int keyed = which == KEYED, loop = which == MASK_RETIRED_IN_WHILE || which == MASK_MARKED_AFTER_WHILE;
    const int alone = which == NO_EARLIER_WRITER || which == UNSTATED_ALONE;
    const int unstated = which == UNSTATED || which == UNSTATED_ALONE;
    for (int i = 0; i < N; ++i) {
        a[i] = 0.5 + 0.2 * i;
        x[i] = 1.0 - 0.3 * i;
        s[i] = 1.25 - 0.5 * i + 0.1 * i * i;
        t[i] = i == 1 || i == 3 || i == 6;
        count[i] = 3;
        if (which == MASK_REWRITTEN || which == MASK_MARKED_AFTER_WHILE) left[i] = 0;
        y[i] = 0.3 + i;
        ga[i] = gx[i] = gy[i] = -7.0;
    }
    for (int i = 0; i < N; ++i) {
        const int stored = keyed ? (i == 4 || i == 1 || i == 2) : !t[i];
        want_a[i] = stored ? 0.0 : 2.0 * a[i] * s[i];
        want_y[i] = stored ? 0.0 : s[i];
        want_x[i] = keyed ? (key[i] >= 0 ? 2.0 * s[key[i]] : 0.0) : (t[i] ? 0.0 : 2.0 * s[i]);
    }
    eg_plane *pa = mk(r, &ta, N, a), *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y), *ps = mk(r, &ts, N, s);
    eg_plane *pga = mk(r, &tga, N, ga), *pgx = mk(r, &tgx, N, gx), *pgy = mk(r, &tgy, N, gy);
    eg_plane *pt = mk_typed(r, &tt, N, t, kDLBool, 8), *pk = mk_i32(r, &tk, N, key), *pl = mk(r, &tl, N, left),
             *pc = mk_i32(r, &tc, N, count);
    eg_unit *square = load(r, "square", 0x12), *square_vjp = load(r, "square_vjp", 0x13), *tick = load(r, "tick", 0x1e);
    eg_unit *second = load(r, keyed ? "kset" : "mscale", keyed ? 0x2e : 0x2b);
    eg_unit *vjp = load(r, keyed ? "kset_vjp" : unstated ? "mscale_open_vjp" : "mscale_vjp", keyed ? 0x2f : unstated ? 0x2d : 0x2c);
    eg_unit* retire = load(r, "retire", 0x30);
    eg_plane *a1[] = { pa, py }, *a2[] = { px, keyed ? pk : pt, py }, *a3[] = { pl, pt }, *a4[] = { pc };
    eg_plan *f1 = plan_with(r, square, 2, a1, NULL), *f2 = plan_with(r, second, 3, a2, NULL);
    eg_plan *f3 = plan_with(r, retire, 2, a3, NULL), *f4 = plan_with(r, tick, 1, a4, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, square_vjp },
              { sizeof(struct eg_node_vjp), 1, vjp } },
        only[]  = { { sizeof(struct eg_node_vjp), 0, vjp } };
    eg_graph* g = NULL;
    up(r);
    int ok = f1 && f2 && f3 && f4 && eg_record_begin(ctx) == EG_OK && (alone || eg_launch(ctx, f1, NULL) == EG_OK);
    if (loop) ok = ok && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, 3) == EG_OK;
    ok = ok && eg_launch(ctx, f2, NULL) == EG_OK;
    if (which == MASK_RETIRED_IN_WHILE || which == MASK_REWRITTEN) ok = ok && eg_launch(ctx, f3, NULL) == EG_OK;
    if (loop) ok = ok && eg_launch(ctx, f4, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK;
    if (which == MASK_MARKED_AFTER_WHILE) ok = ok && eg_launch(ctx, f3, NULL) == EG_OK;
    ok = ok && end_diff(ctx, alone ? 1 : 2, alone ? only : vjps, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK;
    eg_plane *in[] = { px, alone ? py : pa }, *gr[] = { pgx, alone ? pgy : pga };
    if (which == UNSTATED) {
        ok = ok && refused(reverse(ctx, g, py, ps, 2, in, gr), EG_NOT_WRITTEN, ctx, "states no ADJOINT_OUT");
        down(r);
        ok = ok && gx[0] == -7.0 && ga[0] == -7.0;
    } else if (which == UNSTATED_ALONE) {
        ok = ok && reverse(ctx, g, py, ps, 1, in, gr) == EG_OK;
        down(r);
        ok = ok && close_to(gx, want_x, N);
    } else if (which == NO_EARLIER_WRITER) {
        ok = ok && reverse(ctx, g, py, ps, 2, in, gr) == EG_OK;
        down(r);
        ok = ok && close_to(gx, want_x, N) && close_to(gy, want_y, N);
    } else {
        ok = ok && reverse(ctx, g, py, ps, 2, in, gr) == EG_OK;
        down(r);
        ok = ok && close_to(gx, want_x, N) && close_to(ga, want_a, N);
    }
    verdict(r, ok, what);
    if (g) eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    eg_plan_free(ctx, f3);
    eg_plan_free(ctx, f4);
    release(r);
}

/* A mask is read by every launch that has one and written only by a finishing launch: mscale (y = 2 x where the mask t is clear)
 * reads it, retire marks it. Two readers may sit in two branches of a fork; a branch that marks beside one that reads, in either
 * order, or two that mark, race. In recording order two readers have no edge between them and each has a WAR edge to the marker. */
static void shared_mask_rows(struct rig* r) {
    eg_ctx* ctx = r->ctx;
    double x[N], y1[N] = { 0 }, y2[N] = { 0 }, z[N] = { 0 }, one[N], gx[N], want_z[N], want_g[N], left[N], left2[N];
    uint8_t t[N];
    struct tensor tx, t1, t2, tz, tone, tgx, tt, tl, tl2;
    for (int i = 0; i < N; ++i) {
        x[i] = 0.75 - 0.2 * i;
        t[i] = i == 1 || i == 4;
        one[i] = 1.0, left[i] = left2[i] = 9.0, gx[i] = -7.0;
        want_z[i] = t[i] ? 0.0 : 4.0 * x[i] * x[i];
        want_g[i] = t[i] ? 0.0 : 8.0 * x[i];
    }
    eg_plane *px = mk(r, &tx, N, x), *p1 = mk(r, &t1, N, y1), *p2 = mk(r, &t2, N, y2), *pz = mk(r, &tz, N, z);
    eg_plane *pone = mk(r, &tone, N, one), *pgx = mk(r, &tgx, N, gx), *pt = mk_typed(r, &tt, N, t, kDLBool, 8);
    eg_plane *pl = mk(r, &tl, N, left), *pl2 = mk(r, &tl2, N, left2);
    eg_unit *mscale = load(r, "mscale", 0x2b), *mscale_vjp = load(r, "mscale_vjp", 0x2c), *retire = load(r, "retire", 0x30);
    eg_unit *mul2 = load(r, "mul2", 0x14), *mul2_vjp = load(r, "mul2_vjp", 0x15);
    eg_plane *a1[] = { px, pt, p1 }, *a2[] = { px, pt, p2 }, *b[] = { p1, p2, pz }, *m1[] = { pl, pt }, *m2[] = { pl2, pt };
    eg_plan *f1 = plan_with(r, mscale, 3, a1, NULL), *f2 = plan_with(r, mscale, 3, a2, NULL), *join = plan_with(r, mul2, 3, b, NULL);
    eg_plan *mark = plan_with(r, retire, 2, m1, NULL), *mark2 = plan_with(r, retire, 2, m2, NULL);
    const int made = f1 && f2 && join && mark && mark2;
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, mscale_vjp },
              { sizeof(struct eg_node_vjp), 1, mscale_vjp },
              { sizeof(struct eg_node_vjp), 2, mul2_vjp } };
    eg_graph* g = NULL;
    up(r);
    int ok = made && eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK &&
             eg_record_fork_branch(ctx) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK && eg_record_fork_end(ctx) == EG_OK;
    if (made && !ok) (void)reason_has(ctx, "\1");    /* prints the refusal */
    ok = ok && eg_launch(ctx, join, NULL) == EG_OK && end_diff(ctx, 3, vjps, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK;
    eg_plane *in[] = { px }, *gr[] = { pgx };
    ok = ok && reverse(ctx, g, pz, pone, 1, in, gr) == EG_OK;
    down(r);
    verdict(r, ok && close_to(z, want_z, N) && close_to(gx, want_g, N),
            "two branches that only read one mask: accepted, z = 4 x^2 and dz/dx = 8 x for the live samples, 0 for the masked ones");
    if (!ok) (void)eg_record_abort(ctx);
    if (g) eg_graph_free(ctx, g);

    eg_plan* const pairs[3][2] = { { f1, mark }, { mark, f1 }, { mark, mark2 } };
    ok = made;
    for (int k = 0; k < 3; ++k) {
        ok = ok && eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_launch(ctx, pairs[k][0], NULL) == EG_OK &&
             eg_record_fork_branch(ctx) == EG_OK && eg_launch(ctx, pairs[k][1], NULL) == EG_OK &&
             refused(eg_record_fork_end(ctx), EG_BAD_REQUEST, ctx, "slot 't' of different branches");
        (void)eg_record_abort(ctx);
    }
    verdict(r, ok, "a branch that marks a mask beside one that reads it, in either order, and two that mark it: each refused as a race over slot 't'");

    ok = made && eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK &&
         eg_record_fork_branch(ctx) == EG_OK && refused(eg_record_wait(ctx, 1, &pt), EG_BAD_REQUEST, ctx, "is written by no earlier sibling branch");
    (void)eg_record_abort(ctx);
    verdict(r, ok, "a wait that names a mask the earlier branch only reads: refused, nothing writes it");

    eg_graph* line = NULL;
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    ok = made && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK &&
         eg_launch(ctx, mark, NULL) == EG_OK && eg_record_end(ctx, NULL, &line) == EG_OK && eg_graph_describe(ctx, line, &d) == EG_OK &&
         d.n_nodes == 3;
    int access[3] = { 0, 0, 0 }, war = 0, between = 0;
    for (int i = 0; ok && i < 3; ++i)
        for (int j = 0; j < d.nodes[i].n_planes; ++j)
            if (d.nodes[i].planes[j] == pt) access[i] = d.nodes[i].access[j];
    for (int e = 0; ok && e < d.n_edges; ++e) {
        between += d.edges[e].from == 0 && d.edges[e].to == 1;
        war += d.edges[e].kind == EG_GEDGE_WAR && d.edges[e].to == 2 && d.edges[e].plane == pt;
    }
    verdict(r, ok && access[0] == 1 && access[1] == 1 && access[2] == 3 && between == 0 && war == 2,
            "a description states a mask read by the launches that only read it and read and written by the one that marks it: no edge between the readers, a WAR edge from each to the marker");
    if (line) eg_graph_free(ctx, line);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    eg_plan_free(ctx, join);
    eg_plan_free(ctx, mark);
    eg_plan_free(ctx, mark2);
    release(r);
}

/* The host table of two launches whose masks are overlapping views one sample apart, each only read: no launch writes what
 * another reads, so a caller's thread may run a sample range of it. */
static void shifted_mask_range_row(struct rig* r) {
    eg_ctx* ctx = r->ctx;
    double x[N], y1[N], y2[N], want1[N], want2[N];
    uint8_t t[N + 1];
    struct tensor tx, t1, t2, ta, tb;
    for (int i = 0; i <= N; ++i) t[i] = i == 1 || i == 4;
    for (int i = 0; i < N; ++i) {
        x[i] = 0.75 - 0.2 * i, y1[i] = y2[i] = -7.0;
        want1[i] = t[i] ? -7.0 : 2.0 * x[i], want2[i] = t[i + 1] ? -7.0 : 2.0 * x[i];
    }
    eg_plane *px = mk(r, &tx, N, x), *p1 = mk(r, &t1, N, y1), *p2 = mk(r, &t2, N, y2);
    eg_plane *pa = mk_typed(r, &ta, N, t, kDLBool, 8), *pb = mk_typed(r, &tb, N, t + 1, kDLBool, 8);
    eg_unit* mscale = load(r, "mscale", 0x2b);
    eg_plane *a1[] = { px, pa, p1 }, *a2[] = { px, pb, p2 };
    eg_plan *f1 = plan_in(r, EG_STRUCTURE_HOST_TEAM, mscale, 3, a1, NULL), *f2 = plan_in(r, EG_STRUCTURE_HOST_TEAM, mscale, 3, a2, NULL);
    eg_graph* g = NULL;
    const void* table = NULL;
    int ok = f1 && f2 && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f1, NULL) == EG_OK && eg_launch(ctx, f2, NULL) == EG_OK &&
             eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_host_table(ctx, g, &table) == EG_OK;
    ok = ok && eagle_host_table_run_range((const eagle_host_table*)table, 0, N) == EAGLE_HOST_TABLE_OK;
    verdict(r, ok && close_to(y1, want1, N) && close_to(y2, want2, N),
            "the host table of two launches that only read overlapping masks one sample apart runs as a sample range");
    if (g) eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    release(r);
}

static void partial_store_rows(struct rig* r) {
    partial_store_row(r, MASKED, "a store that skips masked samples passes the adjoint of the elements it left to the earlier writer");
    partial_store_row(r, KEYED, "a keyed store passes the adjoint of the elements no key names to the earlier writer");
    partial_store_row(r, MASK_REWRITTEN, "a mask a later launch rewrites is read by the vjp as the store read it");
    partial_store_row(r, MASK_RETIRED_IN_WHILE, "samples that retire between the passes of a WHILE: every pass's vjp reads that pass's mask");
    partial_store_row(r, MASK_MARKED_AFTER_WHILE, "a mask the passes of a WHILE only read and a launch after it marks: every pass's vjp reads the mask as it was before the loop");
    partial_store_row(r, NO_EARLIER_WRITER, "a partial store with no earlier writer makes the value before the graph an input of the elements it left");
    partial_store_row(r, UNSTATED, "a vjp that states no ADJOINT_OUT of a store that may leave elements over an earlier writer is refused by name, and no gradient is written");
    partial_store_row(r, UNSTATED_ALONE, "the same vjp reverses where nothing before the store made the plane's value");
}

/* A launch over a set of samples between two plain launches: y = a^2 (square),
 * y[map[t]] = 2 x[map[t]] for the first count positions t of an unordered map
 * (sset), z = y^2 (square again); J = <s, z>. A listed element's y is 2 x, so
 * dJ/dx = 8 x s there and 0 elsewhere; an element the set did not list keeps
 * a^2, so dJ/da = 4 a^3 s there and 0 at the listed ones: the adjoint of what
 * the launch left passes to the plain launch before it, and the vjp runs the
 * listed samples alone, in the map's order. A vjp that reads no set, where its
 * launch ran over one, would differentiate every sample: refused by name. */
enum set_case {
    SET_LISTED,
    SET_EMPTY,
    SET_VJP_READS_NO_SET,
    SET_MAP_PAST_PLANE,
    SET_COUNT_PAST_MAP_REPLAY,
    SET_COUNT_PAST_MAP_REVERSE
};

static void set_row(struct rig* r, enum set_case which, const char* what)
{
    eg_ctx* ctx = r->ctx;
    double a[N], x[N], y[N], z[N], s[N], ga[N], gx[N], want_a[N], want_x[N];
    int32_t map[N]    = { 5, 1, 3, 0, 0, 0, 0 };
    uint32_t live[1]  = { which == SET_EMPTY ? 0u : 3u };
    uint8_t listed[N] = { 0 };
    struct tensor ta, tx, ty, tz, ts, tga, tgx, tm, tl;
    for (uint32_t t = 0; t < live[0]; ++t)
        listed[map[t]] = 1;
    for (int i = 0; i < N; ++i) {
        a[i] = 0.5 + 0.2 * i;
        x[i] = 1.0 - 0.3 * i;
        s[i] = 1.25 - 0.5 * i + 0.1 * i * i;
        y[i] = z[i] = 0.3 + i;
        ga[i] = gx[i] = -7.0;
        want_x[i]     = listed[i] ? 8.0 * x[i] * s[i] : 0.0;
        want_a[i]     = listed[i] ? 0.0 : 4.0 * a[i] * a[i] * a[i] * s[i];
    }
    eg_plane *pa = mk(r, &ta, N, a), *px = mk(r, &tx, N, x),
             *py = mk(r, &ty, N, y), *pz = mk(r, &tz, N, z),
             *ps  = mk(r, &ts, N, s);
    eg_plane *pga = mk(r, &tga, N, ga), *pgx = mk(r, &tgx, N, gx),
             *pm        = mk_i32(r, &tm, N, map),
             *pl        = mk_typed(r, &tl, 1, live, kDLUInt, 32);
    eg_unit *square     = load(r, "square", 0x12),
            *square_vjp = load(r, "square_vjp", 0x13),
            *set        = load(r, "sset", 0x34);
    eg_unit* set_vjp
        = load(r, which == SET_VJP_READS_NO_SET ? "sset_plain_vjp" : "sset_vjp",
            which == SET_VJP_READS_NO_SET ? 0x36 : 0x35);
    eg_plane *a1[] = { pa, py }, *a2[] = { px, py, pm, pl }, *a3[] = { py, pz };
    eg_plan *f1 = plan_with(r, square, 2, a1, NULL),
            *f2 = plan_with(r, set, 4, a2, NULL),
            *f3 = plan_with(r, square, 2, a3, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, square_vjp },
              { sizeof(struct eg_node_vjp), 1, set_vjp },
              { sizeof(struct eg_node_vjp), 2, square_vjp } };
    eg_graph* g = NULL;
    up(r);
    int ok = f1 && f2 && f3 && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, f1, NULL) == EG_OK
        && eg_launch(ctx, f2, NULL) == EG_OK
        && eg_launch(ctx, f3, NULL) == EG_OK;
    if (which == SET_VJP_READS_NO_SET) {
        ok = ok
            && refused(end_diff(ctx, 3, vjps, &g), EG_BAD_REQUEST, ctx,
                "ran over a set of samples")
            && eg_record_end(ctx, NULL, &g) == EG_OK;
        down(r);
    } else {
        eg_plane *in[] = { px, pa }, *gr[] = { pgx, pga };
        ok = ok && end_diff(ctx, 3, vjps, &g) == EG_OK
            && eg_graph_launch(ctx, g) == EG_OK;
        if (which == SET_COUNT_PAST_MAP_REPLAY
            || which == SET_COUNT_PAST_MAP_REVERSE) {
            live[0] = N + 1; /* the count is the caller's plane: raised after
                                the launch, it is read again */
            ok = ok
                && refused(which == SET_COUNT_PAST_MAP_REPLAY
                        ? eg_graph_launch(ctx, g)
                        : reverse(ctx, g, pz, ps, 2, in, gr),
                    EG_BAD_REQUEST, ctx,
                    "the index count 8 is above the map's 7 entries");
            down(r);
        } else if (which == SET_MAP_PAST_PLANE) {
            map[1] = 100; /* written after the launch: the reverse reads the map
                             as it is now */
            ok = ok
                && refused(reverse(ctx, g, pz, ps, 2, in, gr), EG_FAULT, ctx,
                    "unit 'sset_vjp'")
                && reason_has(ctx, "index 100 outside its");
            down(r);
        } else {
            ok = ok && reverse(ctx, g, pz, ps, 2, in, gr) == EG_OK;
            down(r);
            ok = ok && close_to(gx, want_x, N) && close_to(ga, want_a, N);
        }
    }
    verdict(r, ok, what);
    if (g)
        eg_graph_free(ctx, g);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    eg_plan_free(ctx, f3);
    release(r);
}

/* The same launch inside a WHILE of three passes, with a map entry written past
 * its plane after the launch: the reverse re-runs the pass's launch over its
 * saved copies before it reaches the vjp, and that re-run is refused naming the
 * launch's own unit. */
static void set_loop_row(struct rig* r, const char* what)
{
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], s[N], gx[N];
    int32_t map[N]   = { 5, 1, 3, 0, 0, 0, 0 };
    int32_t count[N] = { 3, 3, 3, 3, 3, 3, 3 };
    uint32_t live[1] = { 3u };
    struct tensor tx, ty, ts, tgx, tm, tl, tc;
    for (int i = 0; i < N; ++i) {
        x[i]  = 1.0 - 0.3 * i;
        s[i]  = 1.25 - 0.5 * i + 0.1 * i * i;
        y[i]  = 0.3 + i;
        gx[i] = -7.0;
    }
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y),
             *ps = mk(r, &ts, N, s), *pgx = mk(r, &tgx, N, gx),
             *pm = mk_i32(r, &tm, N, map),
             *pl = mk_typed(r, &tl, 1, live, kDLUInt, 32),
             *pc = mk_i32(r, &tc, N, count);
    eg_unit *set = load(r, "sset", 0x34), *set_vjp = load(r, "sset_vjp", 0x35),
            *tick  = load(r, "tick", 0x1e);
    eg_plane *a2[] = { px, py, pm, pl }, *a4[] = { pc };
    eg_plan *f2 = plan_with(r, set, 4, a2, NULL),
            *f4 = plan_with(r, tick, 1, a4, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, set_vjp } };
    eg_graph* g = NULL;
    up(r);
    int ok = f2 && f4 && eg_record_begin(ctx) == EG_OK
        && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, 3) == EG_OK
        && eg_launch(ctx, f2, NULL) == EG_OK
        && eg_launch(ctx, f4, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK
        && end_diff(ctx, 1, vjps, &g) == EG_OK
        && eg_graph_launch(ctx, g) == EG_OK;
    eg_plane *in[] = { px }, *gr[] = { pgx };
    map[1] = 100;
    ok     = ok
        && refused(
            reverse(ctx, g, py, ps, 1, in, gr), EG_FAULT, ctx, "unit 'sset': ")
        && reason_has(ctx, "index 100 outside its");
    down(r);
    verdict(r, ok, what);
    if (g)
        eg_graph_free(ctx, g);
    eg_plan_free(ctx, f2);
    eg_plan_free(ctx, f4);
    release(r);
}

static void set_rows(struct rig* r)
{
    set_row(r, SET_LISTED,
        "a launch over an unordered index set between two plain launches: the "
        "vjp runs the listed samples and the adjoint of the unlisted ones "
        "passes to the earlier launch");
    set_row(r, SET_EMPTY,
        "a launch over an empty index set reverses as no launch: every adjoint "
        "passes to the earlier one");
    set_row(r, SET_VJP_READS_NO_SET,
        "a vjp that reads no set where its launch ran over one is refused "
        "BAD_REQUEST by name");
    set_row(r, SET_MAP_PAST_PLANE,
        "a map entry written past its plane after the launch is a FAULT naming "
        "the vjp's unit and the entry when the graph is reversed");
    set_loop_row(r,
        "a map entry written past its plane after the launch is a FAULT naming "
        "the launch's unit when the graph's loop is rebuilt for the reverse");
    set_row(r, SET_COUNT_PAST_MAP_REPLAY,
        "a count raised past the index map after the launch is refused "
        "BAD_REQUEST by name when the graph is replayed");
    set_row(r, SET_COUNT_PAST_MAP_REVERSE,
        "a count raised past the index map after the launch is refused "
        "BAD_REQUEST by name when the graph is reversed");
}

/* A reverse that is a split unit and reads the plane the launch finished (FINISHED): kset stores y[key[i]] = 2 x[i] with samples that share a
 * key, and its reverse is two stages over a plane eagle makes, the first claiming each element for the lowest sample whose value has the
 * bits of the element as kset left it, the second giving only that sample the element's cotangent. A unit that gives every sample that names the
 * element its cotangent is the closed form it differs from. In a WHILE of cap 40 (windows of 16) that runs 20 passes the key plane is ticked
 * down before every store, so every pass stores other cells and an element's cotangent belongs to the last pass that stored it: each
 * pass's reverse reads y as that pass left it, the pass that ends a window included. */
static void finished_winner_row(struct rig* r, int in_loop) {
    eg_ctx* ctx = r->ctx;
    enum { PASSES = 20, CAP = 40, CELLS = 48 };
    const int cells = in_loop ? CELLS : N;
    double x[N] = { 1.0, 2.0, 1.0, 3.0, 5.0, 0.5, 9.0 }, y[CELLS], s[CELLS], gx[N], want[N] = { 0 };
    int32_t key[N] = { 1, 1, 1, 2, 2, 0, -1 }, count[N] = { PASSES };
    struct tensor tx, ty, ts, tgx, tk, tc;
    for (int c = 0; c < cells; ++c) {
        s[c] = 1.25 - 0.5 * c + 0.1 * c * c;
        y[c] = 0.3 + c;
    }
    for (int i = 0; i < N; ++i) gx[i] = -7.0;
    if (in_loop) {
        for (int i = 0; i < 6; ++i) key[i] += 2 * PASSES;    /* the store of pass p is at key - p - 1 */
        double stored[PASSES][CELLS] = { { 0 } };
        int last_pass[CELLS];
        for (int c = 0; c < cells; ++c) last_pass[c] = -1;
        for (int pass = 0; pass < PASSES; ++pass)
            for (int i = 0; i < N; ++i)    /* the samples arrive in order: the last of a cell leaves its value */
                if (key[i] - pass - 1 >= 0) {
                    stored[pass][key[i] - pass - 1] = 2.0 * x[i];
                    last_pass[key[i] - pass - 1] = pass;
                }
        /* a cell's cotangent goes to the lowest sample of the last pass that stored it whose value is the one it kept */
        for (int c = 0; c < cells; ++c) {
            const int pass = last_pass[c];
            for (int i = 0; pass >= 0 && i < N; ++i) {
                const double mine = 2.0 * x[i];
                if (key[i] - pass - 1 == c && memcmp(&stored[pass][c], &mine, sizeof(double)) == 0) {
                    want[i] += 2.0 * s[c];
                    break;
                }
            }
        }
    } else {
        /* the samples of key 1 store 2, 4, 2: the first and the last hold the value the last left; key 2 stores 6, 10; key 0 stores 1 */
        const int winner_of_cell[3] = { 5, 0, 4 };
        for (int i = 0; i < N; ++i) want[i] = key[i] >= 0 && winner_of_cell[key[i]] == i ? 2.0 * s[key[i]] : 0.0;
    }
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, cells, y), *ps = mk(r, &ts, cells, s), *pgx = mk(r, &tgx, N, gx), *pk = mk_i32(r, &tk, N, key);
    eg_plane* pc = mk_i32(r, &tc, N, count);
    eg_unit* kset = load(r, "kset", 0x2e);
    eg_unit* stages[] = { load(r, "ksw", 0x31), load(r, "ksb", 0x32) };
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = "kset_split_vjp";
    memset(ref.digest, 0x33, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = r->lib;
    d.unit = &ref;
    d.deps = stages;
    d.n_deps = 2;
    eg_unit* vjp = NULL;
    if (stages[0] == NULL || stages[1] == NULL || eg_unit_load(ctx, &d, &vjp) != EG_OK) vjp = NULL;
    eg_unit* tick = load(r, "tick", 0x1e);
    eg_plane *args[] = { px, pk, py }, *guard[] = { pc }, *keys[] = { pk };
    eg_plan* f = plan_with(r, kset, 3, args, NULL);
    eg_plan *tick_guard = plan_with(r, tick, 1, guard, NULL), *tick_keys = plan_with(r, tick, 1, keys, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), in_loop ? 2 : 0, vjp } };
    eg_graph* g = NULL;
    up(r);
    int ok = f && vjp && tick_guard && tick_keys && eg_record_begin(ctx) == EG_OK;
    if (in_loop)
        ok = ok && cond_open(ctx, EG_COND_WHILE, 0, pc, 0, CAP) == EG_OK && eg_launch(ctx, tick_keys, NULL) == EG_OK
             && eg_launch(ctx, tick_guard, NULL) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK;
    else
        ok = ok && eg_launch(ctx, f, NULL) == EG_OK;
    ok = ok && end_diff(ctx, 1, vjps, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK;
    eg_plane *in[] = { px }, *gr[] = { pgx };
    ok = ok && reverse(ctx, g, py, ps, 1, in, gr) == EG_OK;
    down(r);
    ok = ok && close_to(gx, want, N);
    verdict(r, ok, in_loop ? "a split reverse of a keyed store in a WHILE of windows reads the plane as each pass left it: a cell's cotangent goes to the lowest sample of the last pass that stored it"
                           : "a split reverse that reads the plane the launch finished gives an element's cotangent to the lowest sample whose value is the one it kept");
    if (g) eg_graph_free(ctx, g);
    if (tick_keys) eg_plan_free(ctx, tick_keys);
    if (tick_guard) eg_plan_free(ctx, tick_guard);
    if (f) eg_plan_free(ctx, f);
    release(r);
}

/* ---- the gradient of a by-value parameter (host: the unit that takes one has
 * no device image) ------------------------------------ */

/* The by-value slot of the uscale unit (y = k x). */
#define UNIFORM_SLOT 1

/* One eg_graph_reverse that seeds @p n_seeds outputs and asks the by-value
 * parameters named by @p launches and @p slots, each into the one-element plane
 * of @p cells at its place; @p bitwise receives the report of each entry. */
static eg_status reverse_values(eg_ctx* ctx, eg_graph* g, int32_t n_seeds,
    eg_plane* const* outputs, eg_plane* const* seeds, int32_t n_values,
    const int32_t* launches, const int32_t* slots, eg_plane* const* cells,
    uint8_t* bitwise, uint32_t flags)
{
    struct eg_graph_reverse_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size    = sizeof(d);
    d.flags          = flags;
    d.n_seeds        = n_seeds;
    d.outputs        = outputs;
    d.seeds          = seeds;
    d.n_value_grads  = n_values;
    d.value_launches = launches;
    d.value_slots    = slots;
    d.value_grads    = cells;
    d.value_bitwise  = bitwise;
    return eg_graph_reverse(ctx, g, &d);
}

/* J(k) = sum z for y = k x, z = y^2, run outside any graph on planes of its
 * own. */
static double square_of_scaled(struct rig* r, const struct units* u,
    eg_plane* px, eg_plane* py, eg_plane* pz, double k, const double* z)
{
    eg_plane* a[] = { px, NULL, py };
    eg_plane* b[] = { py, pz };
    eg_plan* f    = plan_with(r, u->uscale, 3, a, &k);
    eg_plan* g    = plan_with(r, u->square, 2, b, NULL);
    double sum    = 0.0;
    if (f && g && eg_launch(r->ctx, f, NULL) == EG_OK
        && eg_launch(r->ctx, g, NULL) == EG_OK && eg_sync(r->ctx) == EG_OK)
        for (int i = 0; i < N; ++i)
            sum += z[i];
    if (f)
        eg_plan_free(r->ctx, f);
    if (g)
        eg_plan_free(r->ctx, g);
    return sum;
}

/* y = k x (k by value), z = y^2 with J = sum z: dJ/dk = sum 2 k x^2 and dJ/dx =
 * 2 k^2 x in closed form, and dJ/dk by central differences of J over k, the
 * parameter's gradient asked beside an array's. The launch's report says the
 * sum over samples is reproducible. */
static void value_chain_row(struct rig* r, const struct units* u)
{
    eg_ctx* ctx    = r->ctx;
    const double k = 1.3, h = 1e-3;
    double x[N], y[N], z[N], w[1], one[N], gx[N],
        cell[1] = { -1.0 }, y2[N], z2[N], want_x[N], want_k = 0.0;
    struct tensor tx, ty, tz, t1, tgx, tc, ty2, tz2;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) {
        one[i]    = 1.0;
        want_x[i] = 2.0 * k * k * x[i];
        want_k += 2.0 * k * x[i] * x[i];
    }
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y),
             *pz = mk(r, &tz, N, z), *p1 = mk(r, &t1, N, one),
             *pgx = mk(r, &tgx, N, gx);
    eg_plane *pc = mk(r, &tc, 1, cell), *py2 = mk(r, &ty2, N, y2),
             *pz2 = mk(r, &tz2, N, z2);
    eg_plane* a[] = { px, NULL, py };
    eg_plane* b[] = { py, pz };
    eg_plan* f    = plan_with(r, u->uscale, 3, a, &k);
    eg_plan* g    = plan_with(r, u->square, 2, b, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->uscale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->square_vjp } };
    eg_graph* graph = NULL;
    int ok          = f && g && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, f, NULL) == EG_OK && eg_launch(ctx, g, NULL) == EG_OK
        && end_diff(ctx, 2, vjps, &graph) == EG_OK
        && eg_graph_launch(ctx, graph) == EG_OK;
    const int32_t launch = 0, slot = UNIFORM_SLOT;
    eg_plane *in[] = { px }, *gr[] = { pgx };
    uint8_t bitwise = 0;
    struct eg_graph_reverse_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size      = sizeof(d);
    d.n_seeds          = 1;
    d.outputs          = &pz;
    d.seeds            = &p1;
    d.n_grads          = 1;
    d.inputs           = in;
    d.grads            = gr;
    d.n_value_grads    = 1;
    d.value_launches   = &launch;
    d.value_slots      = &slot;
    d.value_grads      = &pc;
    d.value_bitwise    = &bitwise;
    ok                 = ok && eg_graph_reverse(ctx, graph, &d) == EG_OK;
    const double slope = (square_of_scaled(r, u, px, py2, pz2, k + h, z2)
                             - square_of_scaled(r, u, px, py2, pz2, k - h, z2))
        / (2.0 * h);
    verdict(r,
        ok && close_to(gx, want_x, N) && close_to(cell, &want_k, 1)
            && fabs(cell[0] - slope) <= 1e-8 * fabs(slope) && bitwise == 1,
        "eg_graph_reverse of y = k x, z = y^2 with k by value: dJ/dk matches "
        "the closed form and central differences in k, dJ/dx the closed form, "
        "and the parameter's sum over samples is reported bitwise");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, g);
    release(r);
}

/* y = k1 x, z = k2 y (two launches of the by-value unit, k1 and k2 by value):
 * dJ/dk1 = k2 sum x and dJ/dk2 = k1 sum x for J = sum z. Asked with one plane
 * for both launches, the gradient is the two contributions added, bitwise as
 * the sum of the two planes asked apart. */
static void value_two_launches_row(struct rig* r, const struct units* u)
{
    eg_ctx* ctx     = r->ctx;
    const double k1 = 2.0, k2 = 3.0;
    double x[N], y[N], z[N], w[1], one[N],
        shared[1] = { -1.0 }, first[1] = { -1.0 }, second[1] = { -1.0 },
        sum_x = 0.0, want[1];
    struct tensor tx, ty, tz, t1, ts, tf, tt;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) {
        one[i] = 1.0;
        sum_x += x[i];
    }
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y),
             *pz = mk(r, &tz, N, z), *p1 = mk(r, &t1, N, one);
    eg_plane *ps = mk(r, &ts, 1, shared), *pf = mk(r, &tf, 1, first),
             *pt  = mk(r, &tt, 1, second);
    eg_plane* a[] = { px, NULL, py };
    eg_plane* b[] = { py, NULL, pz };
    eg_plan* f    = plan_with(r, u->uscale, 3, a, &k1);
    eg_plan* g    = plan_with(r, u->uscale, 3, b, &k2);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->uscale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->uscale_vjp } };
    eg_graph* graph = NULL;
    int ok          = f && g && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, f, NULL) == EG_OK && eg_launch(ctx, g, NULL) == EG_OK
        && end_diff(ctx, 2, vjps, &graph) == EG_OK
        && eg_graph_launch(ctx, graph) == EG_OK;
    const int32_t launches[] = { 0, 1 },
                  slots[]    = { UNIFORM_SLOT, UNIFORM_SLOT };
    eg_plane* together[]     = { ps, ps };
    eg_plane* apart[]        = { pf, pt };
    uint8_t bitwise[2]       = { 0, 0 };
    ok                       = ok
        && reverse_values(ctx, graph, 1, &pz, &p1, 2, launches, slots, together,
               bitwise, 0)
            == EG_OK;
    ok = ok
        && reverse_values(
               ctx, graph, 1, &pz, &p1, 2, launches, slots, apart, NULL, 0)
            == EG_OK;
    want[0]                  = k2 * sum_x;
    const double want_second = k1 * sum_x;
    verdict(r,
        ok && close_to(first, want, 1) && close_to(second, &want_second, 1)
            && shared[0] == first[0] + second[0] && bitwise[0] == 1
            && bitwise[1] == 1,
        "eg_graph_reverse of y = k1 x, z = k2 y with both parameters by value: "
        "each gradient matches the closed form, and two launches asked with "
        "one plane give the sum of the two asked apart, bit for bit");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, g);
    release(r);
}

/* y1 = k1 x always, y2 = k2 x under a test on a flag: the arm's parameter has a
 * gradient when the arm ran, and none (zero) when it did not. */
static void value_if_row(struct rig* r, const struct units* u)
{
    eg_ctx* ctx     = r->ctx;
    const double k1 = 2.0, k2 = -0.7;
    double x[N], y1[N], y2[N], w[1], one[N], c1[1], c2[1], sum_x = 0.0,
                                                           want1[1], want2[1];
    int32_t flags[4] = { 7, 7, 0, 7 };
    struct tensor tx, t1, t2, tone, ta, tb, tf;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i) {
        one[i] = 1.0;
        sum_x += x[i];
    }
    eg_plane *px = mk(r, &tx, N, x), *py1 = mk(r, &t1, N, y1),
             *py2 = mk(r, &t2, N, y2), *p1 = mk(r, &tone, N, one);
    eg_plane *pc1 = mk(r, &ta, 1, c1), *pc2 = mk(r, &tb, 1, c2),
             *pf  = mk_i32(r, &tf, 4, flags);
    eg_plane* a[] = { px, NULL, py1 };
    eg_plane* b[] = { px, NULL, py2 };
    eg_plan* f1   = plan_with(r, u->uscale, 3, a, &k1);
    eg_plan* f2   = plan_with(r, u->uscale, 3, b, &k2);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->uscale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->uscale_vjp } };
    eg_graph* graph = NULL;
    int ok          = f1 && f2 && pf && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, f1, NULL) == EG_OK
        && cond_open(ctx, EG_COND_IF, 0, pf, 2, 0) == EG_OK
        && eg_launch(ctx, f2, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK
        && end_diff(ctx, 2, vjps, &graph) == EG_OK;
    eg_plane* outputs[]      = { py1, py2 };
    eg_plane* seeds[]        = { p1, p1 };
    const int32_t launches[] = { 0, 1 },
                  slots[]    = { UNIFORM_SLOT, UNIFORM_SLOT };
    eg_plane* cells[]        = { pc1, pc2 };
    for (int sample = 1; ok && sample >= 0; --sample) {
        flags[2] = sample;
        ok       = eg_graph_launch(ctx, graph) == EG_OK && eg_sync(ctx) == EG_OK
            && reverse_values(ctx, graph, 2, outputs, seeds, 2, launches, slots,
                   cells, NULL, 0)
                == EG_OK;
        want1[0] = sum_x;
        want2[0] = sample ? sum_x : 0.0;
        ok       = ok && close_to(c1, want1, 1) && close_to(c2, want2, 1);
    }
    verdict(r, ok,
        "eg_graph_reverse of a by-value parameter read inside an IF: its "
        "gradient is the closed form when the arm ran and zero when it did "
        "not");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f1);
    eg_plan_free(ctx, f2);
    release(r);
}

/* What a request for the gradient of a by-value parameter refuses, by name. */
static void value_refusal_rows(struct rig* r, const struct units* u)
{
    eg_ctx* ctx    = r->ctx;
    const double k = 1.3;
    double x[N], y[N], w[1], one[N], c[1], c2[1], wide[N];
    struct tensor tx, ty, t1, tc, tc2, tw;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i)
        one[i] = 1.0;
    eg_plane *px = mk(r, &tx, N, x), *py = mk(r, &ty, N, y),
             *p1 = mk(r, &t1, N, one), *pc = mk(r, &tc, 1, c),
             *pc2                       = mk(r, &tc2, 1, c2);
    eg_plane* pwide                     = mk(r, &tw, N, wide);
    eg_plane* a[]                       = { px, NULL, py };
    eg_plan *f                          = plan_with(r, u->uscale, 3, a, &k),
            *f_bare                     = plan_with(r, u->uscale, 3, a, &k);
    const struct eg_node_vjp with_vjp[]
        = { { sizeof(struct eg_node_vjp), 0, u->uscale_vjp } };
    eg_graph *graph = NULL, *bare = NULL;
    int ok = f && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, f, NULL) == EG_OK
        && end_diff(ctx, 1, with_vjp, &graph) == EG_OK
        && eg_graph_launch(ctx, graph) == EG_OK;
    ok = ok && f_bare && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, f_bare, NULL) == EG_OK
        && end_diff(ctx, 0, NULL, &bare) == EG_OK
        && eg_graph_launch(ctx, bare) == EG_OK;
    const int32_t launch[] = { 0, 0 }, slot[] = { UNIFORM_SLOT, UNIFORM_SLOT },
                  past[] = { 3 }, array_slot[] = { 0 };
    eg_plane* cells[]     = { pc, pc2 };
    eg_plane* wide_cell[] = { pwide };
    verdict(r,
        ok
            && refused(reverse_values(ctx, graph, 1, &py, &p1, 1, past, slot,
                           cells, NULL, 0),
                EG_BAD_REQUEST, ctx, "is not a launch of the graph"),
        "eg_graph_reverse asking a by-value parameter of a launch ordinal the "
        "graph does not have: refused BAD_REQUEST by name");
    verdict(r,
        ok
            && refused(reverse_values(ctx, graph, 1, &py, &p1, 1, launch,
                           array_slot, cells, NULL, 0),
                EG_BAD_REQUEST, ctx, "is not a by-value uniform"),
        "eg_graph_reverse asking the gradient of a plane slot through "
        "value_slots: refused BAD_REQUEST by name");
    verdict(r,
        ok
            && refused(reverse_values(ctx, graph, 1, &py, &p1, 2, launch, slot,
                           cells, NULL, 0),
                EG_BAD_REQUEST, ctx, "is given twice"),
        "eg_graph_reverse asking one parameter of one launch twice: refused "
        "BAD_REQUEST by name");
    verdict(r,
        ok
            && refused(reverse_values(ctx, graph, 1, &py, &p1, 1, launch, slot,
                           wide_cell, NULL, 0),
                EG_BAD_REQUEST, ctx, "one-element float plane"),
        "eg_graph_reverse writing a by-value parameter's gradient into a plane "
        "of several elements: refused BAD_REQUEST by name");
    verdict(r,
        ok
            && refused(reverse_values(ctx, bare, 1, &py, &p1, 1, launch, slot,
                           cells, NULL, 0),
                EG_BAD_REQUEST, ctx, "the launch has no vjp"),
        "eg_graph_reverse asking a by-value parameter of a launch with no vjp: "
        "refused BAD_REQUEST by name");
    if (graph)
        eg_graph_free(ctx, graph);
    if (bare)
        eg_graph_free(ctx, bare);
    if (f)
        eg_plan_free(ctx, f);
    if (f_bare)
        eg_plan_free(ctx, f_bare);
    release(r);
}

static void value_gradient_rows(struct rig* r, const struct units* u)
{
    value_chain_row(r, u);
    value_two_launches_row(r, u);
    value_if_row(r, u);
    value_refusal_rows(r, u);
}

static eg_status end_diff_constants(eg_ctx* ctx, int32_t n,
    const struct eg_node_vjp* v, int32_t n_constants, const int32_t* constants,
    eg_graph** g)
{
    struct eg_record_end_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags       = EG_RECORD_DIFF;
    d.n_vjps      = n;
    d.vjps        = v;
    d.n_constants = n_constants;
    d.constants   = constants;
    return eg_record_end(ctx, &d, g);
}

/* y = w x, z = y^2 (held constant), u = z y with J = sum u. The reverse treats
 * z as a constant of the forward pass: dJ/dy = z = y^2, so dJ/dx = w^3 x^2 and
 * dJ/dw = w^2 sum x^3; the full chain u = y^3 gives three times each, on the
 * host and on a DEVICE graph. */
static void constant_row(struct rig* r, const struct units* u)
{
    eg_ctx* ctx = r->ctx;
    double x[N], y[N], z[N], v[N], w[1], one[N], gx[N], gw[1];
    struct tensor tx, ty, tz, tv, tw, t1, tgx, tgw;
    fill(x, w, 0.5);
    for (int i = 0; i < N; ++i)
        one[i] = 1.0;
    eg_plane* px  = mk(r, &tx, N, x);
    eg_plane* py  = mk(r, &ty, N, y);
    eg_plane* pz  = mk(r, &tz, N, z);
    eg_plane* pv  = mk(r, &tv, N, v);
    eg_plane* pw  = mk(r, &tw, 1, w);
    eg_plane* p1  = mk(r, &t1, N, one);
    eg_plane* pgx = mk(r, &tgx, N, gx);
    eg_plane* pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { px, pw, py };
    eg_plane* b[] = { py, pz };
    eg_plane* c[] = { pz, py, pv };
    eg_plan* f    = plan_with(r, u->scale, 3, a, NULL);
    eg_plan* g    = plan_with(r, u->square, 2, b, NULL);
    eg_plan* h    = plan_with(r, u->mul2, 3, c, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->square_vjp },
              { sizeof(struct eg_node_vjp), 2, u->mul2_vjp } };
    const int32_t middle[] = { 1 };
    eg_graph* graph        = NULL;
    up(r);
    int ok = f && g && h && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, f, NULL) == EG_OK && eg_launch(ctx, g, NULL) == EG_OK
        && eg_launch(ctx, h, NULL) == EG_OK;
    const int32_t twice[] = { 1, 1 }, outside[] = { 3 };
    const struct eg_node_vjp all[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 1, u->square_vjp },
              { sizeof(struct eg_node_vjp), 2, u->mul2_vjp } };
    verdict(r,
        ok
            && refused(end_diff_constants(ctx, 3, all, 1, middle, &graph),
                EG_BAD_REQUEST, ctx, "also listed in constants")
            && refused(end_diff_constants(ctx, 2, vjps, 2, twice, &graph),
                EG_BAD_REQUEST, ctx, "given twice")
            && refused(end_diff_constants(ctx, 2, vjps, 1, outside, &graph),
                EG_BAD_REQUEST, ctx, "out of range"),
        "eg_record_end constants: a launch with a vjp too, a launch given "
        "twice and an ordinal out of range are refused by name");
    const struct eg_node_vjp rest[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp },
              { sizeof(struct eg_node_vjp), 2, u->mul2_vjp } };
    ok = ok && end_diff_constants(ctx, 2, rest, 1, middle, &graph) == EG_OK
        && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane* in[] = { px, pw };
    eg_plane* gr[] = { pgx, pgw };
    ok             = ok && reverse(ctx, graph, pv, p1, 2, in, gr) == EG_OK;
    down(r);
    double want_x[N], want_w[1] = { 0.0 }, full_x[N], full_w[1] = { 0.0 };
    for (int i = 0; i < N; ++i) {
        want_x[i] = w[0] * w[0] * w[0] * x[i] * x[i];
        want_w[0] += w[0] * w[0] * x[i] * x[i] * x[i];
        full_x[i] = 3.0 * want_x[i];
        full_w[0] += 3.0 * w[0] * w[0] * x[i] * x[i] * x[i];
    }
    verdict(r, ok && close_to(gx, want_x, N) && close_to(gw, want_w, 1),
        "eg_graph_reverse of y = w x, z = y^2 held constant, u = z y: "
        "dJ/dx and dJ/dw are the closed form with z a constant");
    verdict(r, !close_to(gx, full_x, N) && !close_to(gw, full_w, 1),
        "the gradient with the middle launch held constant differs from "
        "the full chain's closed form (3 w^3 x^2, 3 w^2 sum x^3)");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, g);
    eg_plan_free(ctx, h);
    release(r);
}

/* A copy, then a launch that overwrites the copied plane: c <- x, x <- w c. With @p seed_copy both results are seeded, J = sum c + sum x, and dJ/dx = 1 (through c)
 * + w (through x <- w c); otherwise J = sum x and dJ/dx = w. dJ/dw = sum c = sum x0 either way. The copy reads x BEFORE the launch writes it: which nodes read before
 * they are written follows the order the nodes ran, not the kind of node. */
static void copy_then_overwrite_row(struct rig* r, const struct units* u, int seed_copy) {
    eg_ctx* ctx = r->ctx;
    double x[N], c[N], w[1], one[N], gx[N], gw[1], x0[N], wx[N], ww[1] = { 0.0 };
    struct tensor tx, tc, tw, t1, tgx, tgw;
    fill(x, w, 0.5);
    memcpy(x0, x, sizeof(x0));
    memset(c, 0, sizeof(c));
    for (int i = 0; i < N; ++i) one[i] = 1.0;
    eg_plane *px = mk(r, &tx, N, x), *pc = mk(r, &tc, N, c), *pw = mk(r, &tw, 1, w), *p1 = mk(r, &t1, N, one), *pgx = mk(r, &tgx, N, gx), *pgw = mk(r, &tgw, 1, gw);
    eg_plane* a[] = { pc, pw, px };
    eg_plan* f = plan_with(r, u->scale, 3, a, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, u->scale_vjp } };
    eg_graph* graph = NULL;
    up(r);
    int ok = f && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, px, pc) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK && end_diff(ctx, 1, vjps, &graph) == EG_OK &&
             eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane *in[] = { px, pw }, *gr[] = { pgx, pgw }, *outs[] = { px, pc }, *seeds[] = { p1, p1 };
    struct eg_graph_reverse_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_seeds = seed_copy ? 2 : 1;
    d.outputs = outs;
    d.seeds = seeds;
    d.n_grads = 2;
    d.inputs = in;
    d.grads = gr;
    ok = ok && eg_graph_reverse(ctx, graph, &d) == EG_OK;
    down(r);
    for (int i = 0; i < N; ++i) {
        wx[i] = seed_copy ? 1.0 + w[0] : w[0];
        ww[0] += x0[i];
    }
    verdict(r, ok && close_to(gx, wx, N) && close_to(gw, ww, 1),
            seed_copy ? "eg_graph_reverse through c <- x then x <- w c, both seeded: dJ/dx = 1 + w (the copy read x before the launch wrote it) and dJ/dw = sum x0"
                      : "eg_graph_reverse through c <- x then x <- w c, only x seeded: dJ/dx = w and dJ/dw = sum x0");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, f);
    release(r);
}

#define GATHER_N 4

/* A reorder with a repeated index gathers x'[j] = x[order[j]] = x[{0, 0, 1, 2}[j]], and its adjoint accumulates: with J = sum x' the gradient of x[k] counts the
 * j with order[j] = k, dJ/dx = {2, 1, 1, 0}. A device recording refuses the transpose by name. */
static void reorder_repeated_row(struct rig* r) {
    eg_ctx* ctx = r->ctx;
    double x[GATHER_N] = { 1.0, 2.0, 3.0, 4.0 }, one[GATHER_N] = { 1.0, 1.0, 1.0, 1.0 }, gx[GATHER_N] = { 0.0, 0.0, 0.0, 0.0 };
    const double want_x[GATHER_N] = { 1.0, 1.0, 2.0, 3.0 }, want_gx[GATHER_N] = { 2.0, 1.0, 1.0, 0.0 };
    int32_t order[GATHER_N] = { 0, 0, 1, 2 };
    struct tensor tx, t1, tgx, to;
    eg_plane *px = mk(r, &tx, GATHER_N, x), *p1 = mk(r, &t1, GATHER_N, one), *pgx = mk(r, &tgx, GATHER_N, gx), *po = mk_i32(r, &to, GATHER_N, order);
    eg_plane* moved[] = { px };
    const struct eg_reorder_desc rd
        = { sizeof(struct eg_reorder_desc), 0, 1, 0, moved, po };
    eg_graph* graph = NULL;
    up(r);
    int ok = eg_record_begin(ctx) == EG_OK && eg_reorder(ctx, &rd) == EG_OK && end_diff(ctx, 0, NULL, &graph) == EG_OK && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane *in[] = { px }, *gr[] = { pgx };
    const eg_status got = ok ? reverse(ctx, graph, px, p1, 1, in, gr) : EG_FAULT;
    down(r);
    if (r->device) {
        verdict(r, ok && refused(got, EG_NOT_WRITTEN, ctx, "the transpose of eg_reorder is not written for a device recording"),
                "eg_graph_reverse of a repeated-index eg_reorder on a DEVICE recording: refused NOT_WRITTEN by name");
    } else {
        verdict(r, ok && got == EG_OK && close_to(x, want_x, GATHER_N) && close_to(gx, want_gx, GATHER_N),
                "eg_graph_reverse through eg_reorder with order {0, 0, 1, 2}: x becomes {1, 1, 2, 3} and dJ/dx = {2, 1, 1, 0}, the adjoint of a gather accumulates");
    }
    eg_graph_free(ctx, graph);
    release(r);
}

static void gradient_rows(struct rig* r, const struct units* u) {
    chain_row(r, u);
    relaunch_row(r, u);
    constant_row(r, u);
    overwrite_row(r, u);
    shared_read_row(r, u);
    vector_row(r, u, 0);
    vector_row(r, u, 1);
    copy_then_overwrite_row(r, u, 1);
    copy_then_overwrite_row(r, u, 0);
    reorder_repeated_row(r);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <fixture_graph lib> <fixture_reverse lib>\n", argv[0]);
        return 2;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);    /* a crash shows the last row that ran */
    (void)parse_digest;    /* shared helper this test does not need */
    struct eg_ctx_settings st;
    memset(&st, 0, sizeof(st));
    st.struct_size = sizeof(st);
    st.abi_major = EG_DOOR_VERSION_MAJOR;
    eg_ctx* ctx = NULL;
    check(eg_ctx_new(&st, &ctx) == EG_OK, "eg_ctx_new host context");
    struct rig host = { .ctx = ctx, .lib = argv[1], .run_lib = argv[2] };
    const struct units u = load_units(&host);
    gradient_rows(&host, &u);
    value_gradient_rows(&host, &u);
    refusal_rows(&host, &u);
    conditional_rows(&host, &u);
    option_rows(&host, &u);
    leaf_rows(&host, &u);
    int_read_rows(&host, &u);
    partial_store_rows(&host);
    shared_mask_rows(&host);
    shifted_mask_range_row(&host);
    set_rows(&host);
    finished_winner_row(&host, 0);
    finished_winner_row(&host, 1);
    add_rows(&host, &u);
    run_rows(&host, &u);
    host_node_rows(&host, &u);
    host_while_refusal_row(&host, &u);
    tape_refusal_rows(&host, &u);

    int32_t devices = 0;
    if (eg_device_count(ctx, &devices) != EG_OK || devices < 1) {
        check(1, "graph reverse rows on a DEVICE context: skipped, no device present");
    } else {
        st.flags = EG_CTX_DEVICE;
        eg_ctx* dctx = NULL;
        check(eg_ctx_new(&st, &dctx) == EG_OK, "eg_ctx_new DEVICE context");
        struct rig dev = { .ctx = dctx, .lib = argv[1], .run_lib = argv[2], .device = 1 };
        const struct units du = load_units(&dev);
        gradient_rows(&dev, &du);
        device_refusal_rows(&dev, &du);
        conditional_rows(&dev, &du);
        option_rows(&dev, &du);
        leaf_rows(&dev, &du);
        int_read_rows(&dev, &du);
        partial_store_rows(&dev);
        shared_mask_rows(&dev);
        add_rows(&dev, &du);
        run_rows(&dev, &du);
        host_node_rows(&dev, &du);
#ifdef EG_TEST_CUDA
        child_reverse_rows(&dev, &du);
        for (enum host_memory kind = PAGE_LOCKED; kind <= PLAIN; ++kind) {
            host_copy_row(&dev, &du, kind);
            host_launch_row(&dev, &du, 0, kind);
            host_launch_row(&dev, &du, 1, kind);
            host_overwrite_row(&dev, &du, kind);
        }
#endif
        device_host_scope_row(&dev, &du);
        tape_refusal_rows(&dev, &du);
#ifdef EG_TEST_CUDA
        device_tape_refusal_rows(&dev, &du);
#endif
        policy_row(&host, &u, &dev, &du);
        bad_handle_rows(&dev);
        eg_ctx_free(dctx);
    }
    bad_handle_rows(&host);
    eg_ctx_free(ctx);
    printf("%s: %d failure(s)\n", argv[0], failures);
    return failures == 0 ? 0 : 1;
}
