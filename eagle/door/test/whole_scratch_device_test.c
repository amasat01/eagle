/* SPDX-License-Identifier: Apache-2.0 */

/*
 * Per-sample scratch of units without stages, on a device: the door makes the
 * planes with the plan and hands each launch path the same ones. Every value of
 * fixture_scratch.cu's kernels passes through them, so a path that hands a
 * kernel anything else faults or gives other values. The arithmetic is exact on
 * the inputs chosen, so the closed forms below are compared bit for bit.
 *
 * Usage: whole_scratch_device_test <libfixture_scratch.so>   (run through the
 * GPU pool)
 */
#define _POSIX_C_SOURCE 200809L
#include "row_util.h"

#include <cuda_runtime_api.h>
#include <math.h>
#include <stdlib.h>

#define N 1000 /* no whole number of warps */
#define MAX_PLANES 8

/* Device arrays with host copies, wrapped as planes. */
struct planes {
    int n;
    void* host[MAX_PLANES];
    void* device[MAX_PLANES];
    size_t bytes[MAX_PLANES];
    struct row_tensor tensor[MAX_PLANES];
    eg_plane* plane[MAX_PLANES];
};

/* Print the last refusal of @p ctx. */
static void print_reason(eg_ctx* ctx)
{
    char reason[1024];
    size_t length = 0;
    if (eg_error(ctx, reason, sizeof(reason), &length) == EG_OK)
        printf("      reason: %s\n", reason);
}

static eg_plane* add_plane(eg_ctx* ctx, struct planes* s, void* host, int64_t n,
    uint8_t code, uint8_t bits)
{
    const int i = s->n++;
    s->host[i]  = host;
    s->bytes[i] = (size_t)n * bits / 8;
    if (cudaMalloc(&s->device[i], s->bytes[i]) != cudaSuccess)
        return NULL;
    return s->plane[i] = row_plane_on(
               ctx, &s->tensor[i], s->device[i], n, code, bits, kDLCUDA);
}
static eg_plane* add_real(
    eg_ctx* ctx, struct planes* s, double* host, int64_t n)
{
    return add_plane(ctx, s, host, n, kDLFloat, 64);
}

static int upload(const struct planes* s)
{
    int ok = 1;
    for (int i = 0; i < s->n; ++i)
        ok &= cudaMemcpy(
                  s->device[i], s->host[i], s->bytes[i], cudaMemcpyHostToDevice)
            == cudaSuccess;
    return ok;
}
static int download(eg_ctx* ctx, const struct planes* s)
{
    int ok = eg_sync(ctx) == EG_OK;
    for (int i = 0; i < s->n; ++i)
        ok &= cudaMemcpy(
                  s->host[i], s->device[i], s->bytes[i], cudaMemcpyDeviceToHost)
            == cudaSuccess;
    return ok;
}
static void free_planes(eg_ctx* ctx, struct planes* s)
{
    for (int i = 0; i < s->n; ++i)
        eg_plane_free(ctx, s->plane[i]), cudaFree(s->device[i]);
}

static double held_value(double x)
{
    return 6.0 * x + 1.0;
}
static void ramp(double* x, double* y, double from)
{
    for (int i = 0; i < N; ++i)
        x[i] = from + i / 8.0, y[i] = -1.0;
}
/* y is the kernel's value over [from, to) and untouched elsewhere. */
static int holds(const double* x, const double* y, int from, int to)
{
    for (int i = 0; i < N; ++i)
        if (y[i] != (i >= from && i < to ? held_value(x[i]) : -1.0)) {
            printf("      sample %d: %g\n", i, y[i]);
            return 0;
        }
    return 1;
}

static eg_plan* parted_plan(eg_ctx* ctx, eg_unit* unit, int64_t parts,
    const int64_t* base, const int64_t* count)
{
    struct eg_plan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.unit = unit, d.structure = EG_STRUCTURE_DEVICE, d.n_samples = N;
    d.n_partitions = parts, d.part_base = base, d.part_count = count;
    eg_plan* p = NULL;
    return eg_plan_new(ctx, &d, &p) == EG_OK ? p : NULL;
}

/* The launches of a plan: whole, at a block the caller states, over parts, over
 * a part alone, and after a rebind. */
static void launch_rows(eg_ctx* ctx, eg_unit* unit)
{
    static double x[N], y[N], x2[N], y2[N];
    struct planes s = { 0 };
    ramp(x, y, 0.0), ramp(x2, y2, 300.0);
    eg_plane* first[2] = { add_real(ctx, &s, y, N), add_real(ctx, &s, x, N) };
    eg_plane* second[2]
        = { add_real(ctx, &s, y2, N), add_real(ctx, &s, x2, N) };
    eg_plan* plan = row_plan(ctx, unit, EG_STRUCTURE_DEVICE, N);
    int ok = plan && upload(&s) && row_bind_planes(ctx, plan, 2, first) == EG_OK
        && eg_launch(ctx, plan, NULL) == EG_OK && download(ctx, &s);
    row_check(ok && holds(x, y, 0, N),
        "a launch of a whole unit reads the scratch planes its plan holds");
    ok = plan && row_bind_planes(ctx, plan, 2, second) == EG_OK
        && eg_launch(ctx, plan, NULL) == EG_OK && download(ctx, &s);
    row_check(ok && holds(x2, y2, 0, N) && holds(x, y, 0, N),
        "after a rebind of the caller's planes the scratch planes stay the "
        "plan's");
    ramp(x, y, 0.0);
    ok = plan && upload(&s) && row_bind_planes(ctx, plan, 2, first) == EG_OK
        && eg_launch_block(ctx, plan, 64, NULL) == EG_OK && download(ctx, &s);
    row_check(ok && holds(x, y, 0, N),
        "a launch at a stated block of 64 threads reads them");
    eg_plan_free(ctx, plan);
    const int64_t base[2] = { 0, 300 }, count[2] = { 300, N - 300 },
                  part_base = 100, part_count = 333;
    ramp(x, y, 0.0);
    plan = parted_plan(ctx, unit, 2, base, count);
    ok   = plan && upload(&s) && row_bind_planes(ctx, plan, 2, first) == EG_OK
        && eg_launch(ctx, plan, NULL) == EG_OK && download(ctx, &s);
    row_check(ok && holds(x, y, 0, N), "a launch in two parts reads them");
    eg_plan_free(ctx, plan);
    ramp(x, y, 0.0);
    plan = parted_plan(ctx, unit, 1, &part_base, &part_count);
    ok   = plan && upload(&s) && row_bind_planes(ctx, plan, 2, first) == EG_OK
        && eg_launch(ctx, plan, NULL) == EG_OK && download(ctx, &s);
    row_check(ok && holds(x, y, 100, 433),
        "a launch over a part of the samples reads them and touches no other "
        "sample");
    eg_plan_free(ctx, plan);
    free_planes(ctx, &s);
}

/* A recorded launch replayed over new values, and again after a rebind of its
 * plan. */
static void replay_row(eg_ctx* ctx, eg_unit* unit)
{
    static double x[N], y[N], x2[N], y2[N];
    struct planes s = { 0 };
    ramp(x, y, 0.0), ramp(x2, y2, 300.0);
    eg_plane* first[2] = { add_real(ctx, &s, y, N), add_real(ctx, &s, x, N) };
    eg_plane* second[2]
        = { add_real(ctx, &s, y2, N), add_real(ctx, &s, x2, N) };
    eg_plan* plan   = row_plan(ctx, unit, EG_STRUCTURE_DEVICE, N);
    eg_graph* graph = NULL;
    int ok = plan && upload(&s) && row_bind_planes(ctx, plan, 2, first) == EG_OK
        && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, plan, NULL) == EG_OK
        && eg_record_end(ctx, NULL, &graph) == EG_OK;
    ok = ok && eg_graph_launch(ctx, graph) == EG_OK && download(ctx, &s)
        && holds(x, y, 0, N);
    ramp(x, y, 50.0);
    ok = ok && upload(&s) && eg_graph_launch(ctx, graph) == EG_OK
        && download(ctx, &s) && holds(x, y, 0, N);
    row_check(ok, "a recorded launch reads the scratch planes at every replay");
    ok = ok && row_bind_planes(ctx, plan, 2, second) == EG_OK
        && eg_graph_launch(ctx, graph) == EG_OK && download(ctx, &s);
    row_check(ok && holds(x2, y2, 0, N),
        "a replay after a rebind of the plan reads them too");
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, plan);
    free_planes(ctx, &s);
}

/* One run of the automatic unit over @p n samples: every value is right and the
 * runner took @p mode. */
static void fast_row(
    eg_ctx* ctx, eg_unit* unit, int64_t n, eg_run_mode mode, const char* what)
{
    double *x     = malloc((size_t)n * sizeof(double)),
           *y     = calloc((size_t)n, sizeof(double));
    uint8_t* mask = calloc((size_t)n, 1);
    for (int64_t i = 0; i < n; ++i)
        x[i] = (double)(i % 4096) / 8.0;
    struct planes s     = { 0 };
    eg_plane* planes[3] = { add_real(ctx, &s, y, n), add_real(ctx, &s, x, n),
        add_plane(ctx, &s, mask, n, kDLBool, 8) };
    eg_plan* plan       = row_plan(ctx, unit, EG_STRUCTURE_DEVICE, n);
    eg_runner* runner   = plan && row_bind_planes(ctx, plan, 3, planes) == EG_OK
          ? row_runner(ctx, &plan, 1)
          : NULL;
    struct eg_run_report rep = row_report();
    int ok = runner && upload(&s) && eg_run(ctx, runner, &rep) == EG_OK
        && download(ctx, &s) && rep.mode == mode && rep.finished == n;
    for (int64_t i = 0; ok && i < n; ++i)
        ok = y[i] == held_value(x[i]) && mask[i] == 1;
    if (!ok)
        printf("      mode %d, finished %lld of %lld\n", (int)rep.mode,
            (long long)rep.finished, (long long)n);
    row_check(ok, what);
    eg_runner_free(ctx, runner);
    eg_plan_free(ctx, plan);
    free_planes(ctx, &s);
    free(x), free(y), free(mask);
}

/* A finishing batch: k steps up to limit. */
struct stepping {
    double k[N], limit[N];
    uint8_t mask[N];
    struct planes s;
    eg_plan* plan;
};

static int stepping_new(eg_ctx* ctx, eg_unit* unit, struct stepping* b)
{
    memset(b, 0, sizeof(*b));
    eg_plane* planes[3]
        = { add_real(ctx, &b->s, b->k, N), add_real(ctx, &b->s, b->limit, N),
              add_plane(ctx, &b->s, b->mask, N, kDLBool, 8) };
    b->plan = row_plan(ctx, unit, EG_STRUCTURE_DEVICE, N);
    return b->plan && row_bind_planes(ctx, b->plan, 3, planes) == EG_OK;
}
static void stepping_free(eg_ctx* ctx, struct stepping* b)
{
    eg_plan_free(ctx, b->plan);
    free_planes(ctx, &b->s);
}

/* The runner's loop over a unit of one step per launch, run twice. */
static void loop_row(eg_ctx* ctx, eg_unit* unit)
{
    static struct stepping b;
    int ok            = stepping_new(ctx, unit, &b);
    eg_runner* runner = ok ? row_runner(ctx, &b.plan, 20) : NULL;
    for (int run = 0; run < 2; ++run) {
        for (int i = 0; i < N; ++i)
            b.k[i] = run, b.limit[i] = 2 + i % 9, b.mask[i] = 0;
        struct eg_run_report rep = row_report();
        ok                       = ok && runner && upload(&b.s)
            && (run == 0 || eg_runner_reset(ctx, runner) == EG_OK)
            && eg_run(ctx, runner, &rep) == EG_OK && download(ctx, &b.s)
            && rep.finished == N && rep.mode == EG_MODE_BAND;
        for (int i = 0; ok && i < N; ++i)
            ok = b.k[i] == b.limit[i] && b.mask[i] == 1;
    }
    row_check(ok,
        "a runner's loop reads the scratch planes in every step, in its first "
        "run and in the next");
    eg_runner_free(ctx, runner);
    stepping_free(ctx, &b);
}

static double static_step(double k, double limit)
{
    return (void)k, limit >= 6.0 ? 2.0 : 1.0;
}
static double moving_step(double k, double limit)
{
    return (void)limit, k >= 4.0 ? 0.25 : 0.125;
}

/* A SEGMENTED group whose members hold scratch planes, launched step by step
 * and by a runner, against the step rule on the host. */
static void segmented_row(
    eg_ctx* ctx, eg_unit* unit, int moving, const char* what)
{
    static struct stepping b;
    double (*const step)(double, double) = moving ? moving_step : static_step;
    int ok                               = stepping_new(ctx, unit, &b);
    for (int by_runner = 0; by_runner < 2; ++by_runner) {
        double want[N];
        int64_t launches = 0;
        for (int i = 0; i < N; ++i) {
            b.k[i]        = moving ? 3.0 + (i % 16) / 8.0 : 0.0;
            b.limit[i]    = moving ? 5.5 : 2 + i % 9;
            b.mask[i]     = 0;
            int64_t steps = 0;
            for (want[i] = b.k[i]; want[i] < b.limit[i]; ++steps)
                want[i] += step(want[i], b.limit[i]);
            if (steps > launches)
                launches = steps;
        }
        ok = ok && upload(&b.s);
        if (by_runner) {
            eg_runner* runner
                = ok ? row_runner(ctx, &b.plan, launches + 5) : NULL;
            struct eg_run_report rep = row_report();
            ok = runner && eg_run(ctx, runner, &rep) == EG_OK
                && rep.finished == N && rep.launches == launches;
            eg_runner_free(ctx, runner);
        } else {
            for (int64_t l = 0; ok && l < launches; ++l)
                ok = eg_launch(ctx, b.plan, NULL) == EG_OK;
        }
        ok = ok && download(ctx, &b.s);
        for (int i = 0; ok && i < N; ++i)
            if (b.k[i] != want[i] || b.mask[i] != 1)
                printf("      sample %d: %g, want %g\n", i, b.k[i], want[i]),
                    ok = 0;
    }
    row_check(ok, what);
    stepping_free(ctx, &b);
}

/* The branch unit @p name loaded with the group's units @p deps. */
static eg_unit* group_unit(eg_ctx* ctx, const char* lib, const char* name,
    uint8_t digest_byte, eg_unit* const* deps)
{
    struct eg_unit_ref ref = { .struct_size = sizeof(ref), .name = name };
    memset(ref.digest, digest_byte, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d = { .struct_size = sizeof(d),
        .path                                   = lib,
        .unit                                   = &ref,
        .deps                                   = deps,
        .n_deps                                 = 2 };
    eg_unit* unit              = NULL;
    return eg_unit_load(ctx, &d, &unit) == EG_OK ? unit : NULL;
}

/* A recorded run of x <- a x + b whose taping twin and step vjp hold scratch
 * planes too, reversed from J = sum of the end states: the closed form is
 * dJ/dx0 = a^k, dJ/db = the sum over samples of 1 + a + ... + a^(k - 1), exact
 * for a = 1/2. */
static void recorded_run_row(
    eg_ctx* ctx, eg_unit* unit, eg_unit* twin, eg_unit* vjp)
{
    enum { STEPS = 10 };
    static double x[N], t[N], end[N], seed[N], gx[N];
    static uint8_t mask[N];
    double gb = 0.0, want_gb = 0.0;
    struct planes s = { 0 };
    for (int i = 0; i < N; ++i)
        x[i] = 1.0 + i / 8.0, t[i] = 0.0, end[i] = 1 + (i * 7) % STEPS,
        seed[i] = 1.0, mask[i] = 0;
    eg_plane* planes[4] = { add_real(ctx, &s, x, N), add_real(ctx, &s, t, N),
        add_plane(ctx, &s, mask, N, kDLBool, 8), add_real(ctx, &s, end, N) };
    eg_plane *seeds     = add_real(ctx, &s, seed, N),
             *grads[2]
        = { add_real(ctx, &s, gx, N), add_real(ctx, &s, &gb, 1) };
    eg_plan* plan          = row_plan(ctx, unit, EG_STRUCTURE_DEVICE, N);
    const int32_t slots[4] = { 0, 1, 2, 4 }, uniform_slots[2] = { 5, 6 },
                  seed_slot = 0, grad_slots[2] = { 0, 6 };
    const eg_value_kind kinds[2]   = { EG_VALUE_REAL, EG_VALUE_REAL };
    const eg_value values[2]       = { { .r = 0.5 }, { .r = 0.25 } };
    struct eg_bind_desc b          = { .struct_size = sizeof(b),
                 .n_planes                          = 4,
                 .plane_slots                       = slots,
                 .planes                            = planes,
                 .n_uniforms                        = 2,
                 .uniform_slots                     = uniform_slots,
                 .uniform_kinds                     = kinds,
                 .uniform_values                    = values };
    const eg_derived_role roles[2] = { EG_DERIVED_TAPE, EG_DERIVED_STEP_VJP };
    eg_unit* const derived[2]      = { twin, vjp };
    struct eg_runner_desc d        = { .struct_size = sizeof(d),
               .flags                               = EG_RUN_RECORD,
               .n_plans                             = 1,
               .n_derived                           = 2,
               .plans                               = &plan,
               .derived_roles                       = roles,
               .derived_units                       = derived,
               .max_steps                           = STEPS,
               .window                              = 1,
               .steps_reverse                       = EG_STEPS_REVERSE_PER_STEP,
               .events                              = EG_EVENTS_STEP,
               .on_no_event                         = EG_NO_EVENT_REFUSE };
    eg_runner* runner              = NULL;
    const struct eg_bind_desc from = { .struct_size = sizeof(from),
        .n_planes                                   = 1,
        .plane_slots                                = &seed_slot,
        .planes                                     = &seeds };
    const struct eg_bind_desc into = { .struct_size = sizeof(into),
        .n_planes                                   = 2,
        .plane_slots                                = grad_slots,
        .planes                                     = grads };
    struct eg_run_report rep       = row_report();
    int ok = plan && upload(&s) && eg_bind(ctx, plan, &b) == EG_OK
        && eg_runner_new(ctx, &d, &runner) == EG_OK;
    row_check(ok,
        "a recording runner takes a twin and a step vjp that hold scratch "
        "planes, whose slots no link names");
    ok = ok && eg_run(ctx, runner, &rep) == EG_OK && rep.finished == N
        && eg_reverse(ctx, runner, &from, &into) == EG_OK && download(ctx, &s);
    if (!ok)
        print_reason(ctx);
    for (int i = 0; i < N; ++i) {
        double value = 1.0 + i / 8.0, slope = 1.0;
        for (int step = 0; step < (int)end[i]; ++step)
            want_gb += slope, value = 0.5 * value + 0.25, slope *= 0.5;
        if (ok && (x[i] != value || gx[i] != slope))
            printf("      sample %d: x %g, dJ/dx0 %g\n", i, x[i], gx[i]),
                ok = 0;
    }
    row_check(ok && gb == want_gb,
        "a recorded run and its reverse read the scratch planes of the step, "
        "of its twin and of its vjp: the closed form");
    eg_runner_free(ctx, runner);
    eg_plan_free(ctx, plan);
    free_planes(ctx, &s);
}

/* Scratch that does not fit the device is refused before any of it is made,
 * naming the plane that needs most: a plan whose planes take
 * @p bytes_per_sample together, over a sample count at which they pass the free
 * memory by a ninth and the planes of @p unit alone (32 bytes a sample) still
 * fit when it shares the plan with others. */
static void fit_row(eg_ctx* ctx, eg_unit* unit, int64_t bytes_per_sample,
    const char* largest, const char* what)
{
    size_t free_bytes = 0, total = 0;
    int ok        = cudaMemGetInfo(&free_bytes, &total) == cudaSuccess;
    eg_plan* plan = row_plan(ctx, unit, EG_STRUCTURE_DEVICE,
        (int64_t)(free_bytes / 9 * 10) / bytes_per_sample);
    ok            = ok && plan == NULL
        && row_reason_has(ctx, "bytes of scratch planes (held ")
        && row_reason_has(ctx, "but the device has ")
        && row_reason_has(ctx, largest);
    eg_plan_free(ctx, plan);
    row_check(ok, what);
}

int main(int argc, char** argv)
{
    if (argc != 2) {
        fprintf(stderr,
            "usage: whole_scratch_device_test <libfixture_scratch.so>\n");
        return 2;
    }
    const char* lib = argv[1];
    eg_ctx* ctx     = row_context_of(EG_CTX_DEVICE);
    row_check(ctx != NULL, "a device context");
    if (ctx == NULL)
        return 1;
    eg_unit *hold      = row_unit(ctx, lib, "hold", 0x01),
            *step      = row_unit(ctx, lib, "holdstep", 0x02),
            *automatic = row_unit(ctx, lib, "holdauto", 0x03);
    int32_t made[4] = { -1, -1, -1, -1 }, n_made = 0;
    if (hold == NULL)
        print_reason(ctx);
    row_check(hold && step && automatic
            && eg_unit_made_slots(ctx, hold, 4, made, &n_made) == EG_OK
            && n_made == 2 && made[0] == 2 && made[1] == 3,
        "units without stages that hold per-sample scratch load, and the "
        "scratch slots are the door's to make");
    if (hold)
        launch_rows(ctx, hold), replay_row(ctx, hold);
    if (hold)
        fit_row(ctx, hold, 32, "bytes free; the largest is 'held' with ",
            "scratch larger than the free memory is refused by name");
    eg_unit* grouped = row_unit(ctx, lib, "holdgroup", 0x04);
    if (grouped == NULL)
        print_reason(ctx);
    row_check(grouped != NULL,
        "a unit over groups of threads that holds scratch planes beside the "
        "group's own loads");
    if (grouped)
        fit_row(ctx, grouped, 40, ", work ",
            "the scratch of the groups counts with the scratch of the samples");
    if (step)
        loop_row(ctx, step);
    if (automatic) {
        struct cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        fast_row(ctx, automatic, 8, EG_MODE_FUSED_ONE,
            "the fused entry of an automatic unit reads the scratch planes");
        fast_row(ctx, automatic,
            8 * (int64_t)prop.multiProcessorCount
                * prop.maxThreadsPerMultiProcessor,
            EG_MODE_PERSIST, "the persistent entry reads them");
    }
    eg_unit* sorted_deps[2] = { row_unit(ctx, lib, "hs__k1", 0x12),
        row_unit(ctx, lib, "hs__cls", 0x10) };
    eg_unit* moving_deps[2] = { row_unit(ctx, lib, "hm__k1", 0x14),
        row_unit(ctx, lib, "hm__sweep", 0x15) };
    eg_unit* sorted         = sorted_deps[0] && sorted_deps[1]
                ? group_unit(ctx, lib, "hs__k0", 0x11, sorted_deps)
                : NULL;
    eg_unit* moving         = moving_deps[0] && moving_deps[1]
                ? group_unit(ctx, lib, "hm__k0", 0x13, moving_deps)
                : NULL;
    row_check(sorted && moving,
        "SEGMENTED groups whose members hold scratch planes load");
    if (sorted)
        segmented_row(ctx, sorted, 0,
            "each branch of a group sorted once reads its own scratch planes");
    if (moving)
        segmented_row(ctx, moving, 1,
            "each branch of a group whose classes move, and its sweep, reads "
            "its own scratch planes");
    if (sorted)
        fit_row(ctx, sorted, 64, "hs__k1.held ",
            "the scratch of a group's members counts together: a group that "
            "does not fit is refused by name");
    eg_unit *lin  = row_unit(ctx, lib, "holdlin", 0x20),
            *twin = row_unit(ctx, lib, "holdlin", 0x21),
            *vjp  = row_unit(ctx, lib, "holdlin_vjp", 0x22);
    row_check(lin && twin && vjp,
        "a step, its taping twin and its step vjp that hold scratch planes "
        "load");
    if (lin && twin && vjp)
        recorded_run_row(ctx, lin, twin, vjp);
    eg_unit* const units[] = { hold, grouped, step, automatic, sorted,
        sorted_deps[0], sorted_deps[1], moving, moving_deps[0], moving_deps[1],
        lin, twin, vjp };
    for (size_t i = 0; i < sizeof(units) / sizeof(units[0]); ++i)
        eg_unit_free(ctx, units[i]);
    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
