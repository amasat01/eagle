/* SPDX-License-Identifier: Apache-2.0 */

/*
 * No silent failed launch: a device launch the driver refuses (a unit that states a block of 4096 threads, a unit whose local
 * memory the card cannot hold) is a FAULT naming the unit with the driver's own words, eagerly and inside a recording; an out of
 * memory one adds the kernel's local bytes per thread, the threads asked for and the device's free and total memory. The failure
 * is not left behind: the next launch of a good unit on the same context, eagerly or recorded, succeeds and writes the closed form.
 *
 * Usage: launch_status_device_test <libfixture_launch.so>   (run through the GPU pool)
 */
#define _POSIX_C_SOURCE 200809L
#include "row_util.h"

#include <cuda_runtime_api.h>
#include <math.h>

#define N 100

static double x[N], v[2 * N], y[N];

/* The two-component plane v: shape (2, N). */
struct tensor2 {
    struct DLManagedTensorVersioned managed;
    int64_t shape[2];
};

struct rig {
    double *dx, *dv, *dy;
    struct row_tensor tx, ty;
    struct tensor2 tv;
    eg_plane *px, *pv, *py;
};

static void rig_new(eg_ctx* ctx, struct rig* r) {
    for (int i = 0; i < N; ++i) x[i] = 0.25 * i - 7.0, v[i] = 1.5 + i, v[N + i] = 0.125 * i;
    cudaMalloc((void**)&r->dx, sizeof(x)), cudaMalloc((void**)&r->dv, sizeof(v)), cudaMalloc((void**)&r->dy, sizeof(y));
    cudaMemcpy(r->dx, x, sizeof(x), cudaMemcpyHostToDevice), cudaMemcpy(r->dv, v, sizeof(v), cudaMemcpyHostToDevice);
    cudaMemset(r->dy, 0, sizeof(y));
    r->px = row_plane_on(ctx, &r->tx, r->dx, N, kDLFloat, 64, kDLCUDA);
    r->py = row_plane_on(ctx, &r->ty, r->dy, N, kDLFloat, 64, kDLCUDA);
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
    r->pv = NULL;
    eg_plane_wrap(ctx, &r->tv.managed, &r->pv);
}

/* A plan of @p unit over the rig's planes with a = 2. */
static eg_plan* plan_of(eg_ctx* ctx, eg_unit* unit, const struct rig* r) {
    static const double a = 2.0;
    eg_plane* const planes[3] = { r->py, r->px, r->pv };
    return row_plan_bound(ctx, unit, EG_STRUCTURE_DEVICE, N, 3, planes, 3, &a);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: launch_status_device_test <libfixture_launch.so>\n");
        return 2;
    }
    eg_ctx* ctx = row_context_of(EG_CTX_DEVICE);
    eg_unit* good = ctx ? row_unit(ctx, argv[1], "axpy_ok", 0xA5) : NULL;
    eg_unit* wide = ctx ? row_unit(ctx, argv[1], "axpy_wide", 0xA6) : NULL;
    eg_unit* hog = ctx ? row_unit(ctx, argv[1], "hog", 0xA7) : NULL;
    row_check(good && wide && hog, "a device context and the axpy_ok, axpy_wide and hog units");
    if (!good || !wide || !hog) return 1;
    struct rig r;
    rig_new(ctx, &r);
    eg_plan* bad_plan = plan_of(ctx, wide, &r);
    eg_plan* good_plan = plan_of(ctx, good, &r);
    eg_plan* hog_plan = plan_of(ctx, hog, &r);
    row_check(bad_plan && good_plan && hog_plan, "a plan of each unit over device planes");
    if (!bad_plan || !good_plan || !hog_plan) return 1;

    row_check(eg_launch(ctx, bad_plan, NULL) == EG_FAULT && row_reason_has(ctx, "unit 'axpy_wide'") && row_reason_has(ctx, "cuLaunchKernel failed: invalid argument"),
              "eg_launch of a unit whose block the driver refuses: FAULT, naming the unit and with the driver's own words");
    row_check(eg_launch(ctx, hog_plan, NULL) == EG_FAULT && row_reason_has(ctx, "unit 'hog'") && row_reason_has(ctx, "(out of memory)") &&
                  row_reason_has(ctx, "kernel local memory 480000 bytes per thread") && row_reason_has(ctx, "MiB free of") && row_reason_has(ctx, "blocks of"),
              "eg_launch of a unit whose local memory the card cannot hold: FAULT naming the unit, out of memory, its local bytes per thread, the threads asked for and the free and total memory");
    cudaMemset(r.dy, 0, sizeof(y));
    int clean = eg_launch(ctx, good_plan, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(y, r.dy, sizeof(y), cudaMemcpyDeviceToHost);
    int exact = clean;
    for (int i = 0; i < N; ++i) exact &= y[i] == fma(2.0, x[i], v[i]) + (double)N * v[N + i];
    row_check(clean && exact, "the next launch on the same context succeeds, and y == fma(a, x, v0) + n * v1 bitwise: the failure was not left behind");

    eg_graph* graph = NULL;
    row_check(eg_record_begin(ctx) == EG_OK && eg_launch(ctx, bad_plan, NULL) == EG_FAULT && row_reason_has(ctx, "unit 'axpy_wide'") &&
                  row_reason_has(ctx, "cuLaunchKernel failed: invalid argument") && eg_record_abort(ctx) == EG_OK,
              "the same launch inside a recording: FAULT naming the unit with the driver's words at the call, and the recording can be aborted");
    cudaMemset(r.dy, 0, sizeof(y));
    clean = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, good_plan, NULL) == EG_OK && eg_record_end(ctx, NULL, &graph) == EG_OK &&
            eg_graph_launch(ctx, graph) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(y, r.dy, sizeof(y), cudaMemcpyDeviceToHost);
    exact = clean;
    for (int i = 0; i < N; ++i) exact &= y[i] == fma(2.0, x[i], v[i]) + (double)N * v[N + i];
    row_check(exact, "a recording of the good unit made after the aborted one replays and writes the closed form");

    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, bad_plan), eg_plan_free(ctx, good_plan), eg_plan_free(ctx, hog_plan);
    eg_plane_free(ctx, r.px), eg_plane_free(ctx, r.py), eg_plane_free(ctx, r.pv);
    cudaFree(r.dx), cudaFree(r.dv), cudaFree(r.dy);
    eg_unit_free(ctx, good), eg_unit_free(ctx, wide), eg_unit_free(ctx, hog);
    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
