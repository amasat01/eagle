/* SPDX-License-Identifier: Apache-2.0 */

/*
 * A recorded device graph, switched and handed over. Its members are three launches of the unit "axpy", each writing a plane of its own
 * (y_m = fma(a, x, v0) + n * v1 over the same inputs), so a replay says by the planes which members ran.
 *
 *  - member enable: every on/off pattern of the members against the one graph, no new recording; the driver's enable bit decides;
 *    switched on again, the graph writes what a never switched twin writes.
 *  - hand over: the driver's graph of one capture is added to another CUDA graph as a child node and runs the members; after a rebind
 *    of a plan the next handle writes the new plane; a graph split into steps by a host call is refused by name.
 *
 * Usage: graph_switch_handoff_device_test <libfixture_device.so>   (run through the GPU pool)
 */
#define _POSIX_C_SOURCE 200809L
#include "row_util.h"

#include <cuda_runtime_api.h>
#include <math.h>

#define N 100
#define MEMBERS 3
#define SENTINEL (-777.0)

/* The two-component plane v: shape (2, N). */
struct tensor2 {
    struct DLManagedTensorVersioned managed;
    int64_t shape[2];
};

struct rig {
    double *dx, *dv, *dy[MEMBERS + 1];   /* dy[MEMBERS] is a spare plane for a rebind */
    struct row_tensor tx, ty[MEMBERS + 1];
    struct tensor2 tv;
    eg_plane *px, *pv, *py[MEMBERS + 1];
    eg_plan* plan[MEMBERS];
};

static double want[N];

static void rig_new(eg_ctx* ctx, eg_unit* axpy, struct rig* r) {
    double x[N], v[2 * N];
    static const double a = 2.0;
    for (int i = 0; i < N; ++i) x[i] = 0.25 * i - 7.0, v[i] = 1.5 + i, v[N + i] = 0.125 * i, want[i] = fma(a, x[i], v[i]) + (double)N * v[N + i];
    cudaMalloc((void**)&r->dx, sizeof(x)), cudaMalloc((void**)&r->dv, sizeof(v));
    cudaMemcpy(r->dx, x, sizeof(x), cudaMemcpyHostToDevice), cudaMemcpy(r->dv, v, sizeof(v), cudaMemcpyHostToDevice);
    r->px = row_plane_on(ctx, &r->tx, r->dx, N, kDLFloat, 64, kDLCUDA);
    memset(&r->tv, 0, sizeof(r->tv));
    r->tv.shape[0] = 2, r->tv.shape[1] = N;
    r->tv.managed.version.major = DLPACK_MAJOR_VERSION;
    r->tv.managed.dl_tensor.data = r->dv;
    r->tv.managed.dl_tensor.device.device_type = kDLCUDA;
    r->tv.managed.dl_tensor.ndim = 2;
    r->tv.managed.dl_tensor.dtype.code = kDLFloat;
    r->tv.managed.dl_tensor.dtype.bits = 64;
    r->tv.managed.dl_tensor.dtype.lanes = 1;
    r->tv.managed.dl_tensor.shape = r->tv.shape;
    eg_plane_wrap(ctx, &r->tv.managed, &r->pv);
    for (int m = 0; m <= MEMBERS; ++m) {
        cudaMalloc((void**)&r->dy[m], sizeof(want));
        r->py[m] = row_plane_on(ctx, &r->ty[m], r->dy[m], N, kDLFloat, 64, kDLCUDA);
    }
    for (int m = 0; m < MEMBERS; ++m) {
        eg_plane* const planes[3] = { r->py[m], r->px, r->pv };
        r->plan[m] = row_plan_bound(ctx, axpy, EG_STRUCTURE_DEVICE, N, 3, planes, 3, &a);
    }
}

static void fill(double* d, double value) {
    double h[N];
    for (int i = 0; i < N; ++i) h[i] = value;
    cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);
}

/* 1 when plane @p d holds @p value in every element, bitwise. */
static int holds(const double* d, const double* value_per_element, double constant) {
    double h[N];
    cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; ++i) {
        const double v = value_per_element ? value_per_element[i] : constant;
        if (memcmp(&h[i], &v, sizeof(v)) != 0) return 0;
    }
    return 1;
}

static eg_graph* record_members(eg_ctx* ctx, const struct rig* r) {
    eg_graph* g = NULL;
    int ok = eg_record_begin(ctx) == EG_OK;
    for (int m = 0; m < MEMBERS; ++m) ok = ok && eg_launch(ctx, r->plan[m], NULL) == EG_OK;
    return ok && eg_record_end(ctx, NULL, &g) == EG_OK ? g : NULL;
}

static int32_t no_work(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    (void)user, (void)n, (void)planes;
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: graph_switch_handoff_device_test <libfixture_device.so>\n");
        return 2;
    }
    eg_ctx* ctx = row_context_of(EG_CTX_DEVICE);
    eg_unit* axpy = ctx ? row_unit(ctx, argv[1], "axpy", 0xC1) : NULL;
    row_check(axpy != NULL, "a device context and the unit axpy");
    if (axpy == NULL) return 1;
    struct rig r;
    memset(&r, 0, sizeof(r));
    rig_new(ctx, axpy, &r);
    eg_graph* g = record_members(ctx, &r);
    row_check(g != NULL, "a graph of three launches of axpy over three output planes");
    if (g == NULL) return 1;

    int32_t nodes[MEMBERS + 1], n = 0;
    row_check(eg_graph_member_nodes(ctx, g, "axpy", MEMBERS + 1, nodes, &n) == EG_OK && n == MEMBERS && nodes[0] == 0 && nodes[1] == 1 && nodes[2] == 2,
              "the members named axpy are the graph's three nodes, in recording order");

    int exact = 1, bits_read_back = 1;
    for (int pass = 0; pass < 2; ++pass)
        for (int pattern = 0; pattern < (1 << MEMBERS); ++pattern) {
            const int bits = pass == 0 ? pattern : (1 << MEMBERS) - 1 - pattern;
            for (int m = 0; m < MEMBERS; ++m) {
                int32_t on = -1;
                const int on_wanted = (bits >> m) & 1;
                bits_read_back &= eg_graph_node_enable(ctx, g, nodes[m], on_wanted) == EG_OK && eg_graph_node_enabled(ctx, g, nodes[m], &on) == EG_OK && on == on_wanted;
                fill(r.dy[m], SENTINEL);
            }
            exact &= eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
            for (int m = 0; m < MEMBERS; ++m) exact &= ((bits >> m) & 1) ? holds(r.dy[m], want, 0) : holds(r.dy[m], NULL, SENTINEL);
        }
    row_check(bits_read_back, "eg_graph_node_enabled reads back the driver's bit that eg_graph_node_enable set, for each member");
    row_check(exact, "sixteen replays of one device graph over every on/off pattern of its members and its complement, with no new recording: a member's plane holds the closed form exactly when it was on, its sentinel when it was off");

    for (int m = 0; m < MEMBERS; ++m) eg_graph_node_enable(ctx, g, nodes[m], 1), fill(r.dy[m], SENTINEL);
    int twin_equal = eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
    for (int m = 0; m < MEMBERS; ++m) twin_equal &= holds(r.dy[m], want, 0);
    row_check(twin_equal, "switched on again after its patterns, the graph writes every plane the closed form, as a graph never switched does");

    /* hand over: the driver's graph as a child node of another CUDA graph */
    uint64_t raw = 0;
    cudaGraph_t outer = NULL;
    cudaGraphNode_t child = NULL;
    cudaGraphExec_t exec = NULL;
    int handed = eg_graph_driver_graph(ctx, g, &raw) == EG_OK && raw != 0 && cudaGraphCreate(&outer, 0) == cudaSuccess &&
                 cudaGraphAddChildGraphNode(&child, outer, NULL, 0, (cudaGraph_t)raw) == cudaSuccess && cudaGraphInstantiate(&exec, outer, 0) == cudaSuccess;
    for (int m = 0; m < MEMBERS; ++m) fill(r.dy[m], SENTINEL);
    handed = handed && cudaGraphLaunch(exec, 0) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    for (int m = 0; m < MEMBERS; ++m) handed &= holds(r.dy[m], want, 0);
    row_check(handed, "the driver's graph added as a child node of another CUDA graph writes the three planes the closed form");
    if (exec) cudaGraphExecDestroy(exec);
    if (outer) cudaGraphDestroy(outer);

    /* a rebind of member 0 to the spare plane: the next handle writes the new plane and leaves the old one alone */
    exec = NULL, outer = NULL;
    int rebound = row_bind_planes(ctx, r.plan[0], 1, &r.py[MEMBERS]) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
    rebound = rebound && eg_graph_driver_graph(ctx, g, &raw) == EG_OK && cudaGraphCreate(&outer, 0) == cudaSuccess &&
              cudaGraphAddChildGraphNode(&child, outer, NULL, 0, (cudaGraph_t)raw) == cudaSuccess && cudaGraphInstantiate(&exec, outer, 0) == cudaSuccess;
    fill(r.dy[0], SENTINEL), fill(r.dy[MEMBERS], SENTINEL);
    rebound = rebound && cudaGraphLaunch(exec, 0) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    row_check(rebound && holds(r.dy[MEMBERS], want, 0) && holds(r.dy[0], NULL, SENTINEL),
              "after a rebind of a member's plane the next driver graph writes the new plane and leaves the old one untouched");
    if (exec) cudaGraphExecDestroy(exec);
    if (outer) cudaGraphDestroy(outer);

    /* a recording split into steps by a host call has no one CUDA graph */
    struct eg_host_node_desc nd;
    memset(&nd, 0, sizeof(nd));
    nd.struct_size = sizeof(nd);
    nd.name = "idle";
    nd.fn = no_work;
    eg_host_node* node = NULL;
    eg_graph* split = NULL;
    eg_plane* const declared[1] = { r.py[1] };
    const uint32_t access = EG_ACCESS_READ;
    int made = eg_host_node_new(ctx, &nd, &node) == EG_OK && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, r.plan[1], NULL) == EG_OK &&
               eg_host_call(ctx, node, 1, declared, &access) == EG_OK && eg_launch(ctx, r.plan[2], NULL) == EG_OK && eg_record_end(ctx, NULL, &split) == EG_OK;
    row_check(made && eg_graph_driver_graph(ctx, split, &raw) == EG_NOT_WRITTEN && row_reason_has(ctx, "steps"),
              "a graph split into steps by a host call has no driver graph: NOT_WRITTEN, naming the steps");

    eg_graph_free(ctx, split);
    eg_host_node_free(ctx, node);
    eg_graph_free(ctx, g);
    for (int m = 0; m < MEMBERS; ++m) eg_plan_free(ctx, r.plan[m]);
    for (int m = 0; m <= MEMBERS; ++m) eg_plane_free(ctx, r.py[m]), cudaFree(r.dy[m]);
    eg_plane_free(ctx, r.px), eg_plane_free(ctx, r.pv), cudaFree(r.dx), cudaFree(r.dv);
    eg_unit_free(ctx, axpy);
    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
