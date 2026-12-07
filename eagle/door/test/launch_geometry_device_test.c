/* SPDX-License-Identifier: Apache-2.0 */

/*
 * The launch geometry and the entry pick of a device runner, against facts the CUDA runtime states independently:
 *
 *  - the block of a launch over n samples, when the unit states none, is 32 * ceil(n / (2 * SMs * 32)) clamped to [32,
 *    min(256, the function's thread limit)], narrowed to the largest warp multiple that one SM can hold a block of at the
 *    function's registers (cudaOccupancyMaxActiveBlocksPerMultiprocessor, the oracle of "can hold"); the grid covers the
 *    samples. The kernel's own reading of blockDim and gridDim is the witness of what was launched.
 *  - an automatic unit takes its fused entry for a batch one wave holds with room to spare, and its persistent entry for
 *    a batch of at least eight times what the device keeps resident.
 *
 * Usage: launch_geometry_device_test <libfixture_device.so>   (run through the GPU pool)
 */
#define _POSIX_C_SOURCE 200809L
#include "row_util.h"

#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <stdlib.h>

#define MAX_ROWS 5

struct kernel_facts {
    cudaLibrary_t library;
    cudaKernel_t kernel;
    struct cudaFuncAttributes attributes;
    int ok;
};

/* The runtime's own load of the function @p name of the fixture's image. */
static struct kernel_facts kernel_facts_of(const char* path, const char* name) {
    struct kernel_facts f;
    memset(&f, 0, sizeof(f));
    void* handle = dlopen(path, RTLD_NOW);
    const void* image = handle ? dlsym(handle, "fixture__image") : NULL;
    f.ok = image != NULL && cudaLibraryLoadData(&f.library, image, NULL, NULL, 0, NULL, NULL, 0) == cudaSuccess &&
           cudaLibraryGetKernel(&f.kernel, f.library, name) == cudaSuccess &&
           cudaFuncGetAttributes(&f.attributes, (const void*)f.kernel) == cudaSuccess;
    return f;
}

/* The block the rule gives for @p n samples. */
static int expected_block(const struct kernel_facts* f, int sms, int64_t n) {
    const int warp = 32, fallback = 256;
    int upper = f->attributes.maxThreadsPerBlock / warp * warp;
    if (upper > fallback) upper = fallback;
    int64_t ideal = (int64_t)warp * ((n + 2 * (int64_t)sms * warp - 1) / (2 * (int64_t)sms * warp));
    if (ideal < warp) ideal = warp;
    if (ideal > upper) ideal = upper;
    for (int block = (int)ideal; block >= warp; block -= warp) {
        int resident = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, (const void*)f->kernel, block, 0) == cudaSuccess && resident >= 1)
            return block;
    }
    return fallback;
}

struct device_planes {
    void* d[4];
    struct row_tensor t[4];
    eg_plane* p[4];
};

static void* device_zeros(size_t bytes) {
    void* d = NULL;
    if (cudaMalloc(&d, bytes) != cudaSuccess) return NULL;
    cudaMemset(d, 0, bytes);
    return d;
}

static void geometry_rows(eg_ctx* ctx, const char* lib, int sms) {
    eg_unit* count = row_unit(ctx, lib, "dcount", 0xD7);
    const struct kernel_facts facts = kernel_facts_of(lib, "dcount");
    row_check(count != NULL && facts.ok, "the dcount unit and the runtime's own load of its function");
    if (count == NULL || !facts.ok) return;
    const int64_t sizes[MAX_ROWS] = { 1, 100, 1000, 20000, 1000000 };
    int blocks_seen[MAX_ROWS];
    for (int row = 0; row < MAX_ROWS; ++row) {
        const int64_t n = sizes[row];
        double* limit = malloc((size_t)n * sizeof(double));
        for (int64_t i = 0; i < n; ++i) limit[i] = 1.0;
        struct device_planes dp;
        memset(&dp, 0, sizeof(dp));
        dp.d[0] = device_zeros((size_t)n * sizeof(double));
        dp.d[1] = device_zeros((size_t)n * sizeof(double));
        cudaMemcpy(dp.d[1], limit, (size_t)n * sizeof(double), cudaMemcpyHostToDevice);
        dp.d[2] = device_zeros((size_t)n);
        dp.d[3] = device_zeros(2 * sizeof(double));
        const uint8_t codes[4] = { kDLFloat, kDLFloat, kDLBool, kDLFloat }, bits[4] = { 64, 64, 8, 64 };
        const int64_t extent[4] = { n, n, n, 2 };
        for (int i = 0; i < 4; ++i) dp.p[i] = row_plane_on(ctx, &dp.t[i], dp.d[i], extent[i], codes[i], bits[i], kDLCUDA);
        const int32_t slots[4] = { 0, 1, 2, 4 };
        struct eg_bind_desc b;
        memset(&b, 0, sizeof(b));
        b.struct_size = sizeof(b);
        b.n_planes = 4, b.plane_slots = slots, b.planes = dp.p;
        eg_plan* plan = row_plan(ctx, count, EG_STRUCTURE_DEVICE, n);
        eg_runner* runner = plan && eg_bind(ctx, plan, &b) == EG_OK ? row_runner(ctx, &plan, 10) : NULL;
        struct eg_run_report rep = row_report();
        struct eg_runner_figures fig;
        memset(&fig, 0, sizeof(fig));
        fig.struct_size = sizeof(fig);
        double geom[2] = { 0, 0 };
        int ok = runner && eg_run(ctx, runner, &rep) == EG_OK && eg_sync(ctx) == EG_OK && eg_runner_figures(ctx, runner, &fig) == EG_OK;
        cudaMemcpy(geom, dp.d[3], sizeof(geom), cudaMemcpyDeviceToHost);
        const int want = expected_block(&facts, sms, n);
        const int64_t want_grid = (n + want - 1) / want;
        blocks_seen[row] = fig.block;
        char what[200];
        snprintf(what, sizeof(what), "%lld samples: the kernel ran %g blocks of %g threads, the rule's %lld of %d, and eg_runner_figures says the same", (long long)n,
                 geom[1], geom[0], (long long)want_grid, want);
        row_check(ok && rep.finished == n && (int)geom[0] == want && (int64_t)geom[1] == want_grid && fig.block == want && fig.grid == want_grid, what);
        eg_runner_free(ctx, runner);
        eg_plan_free(ctx, plan);
        for (int i = 0; i < 4; ++i) eg_plane_free(ctx, dp.p[i]), cudaFree(dp.d[i]);
        free(limit);
    }
    int grows = 1;
    for (int row = 1; row < MAX_ROWS; ++row) grows &= blocks_seen[row] >= blocks_seen[row - 1];
    row_check(grows && blocks_seen[0] == 32 && blocks_seen[0] < blocks_seen[MAX_ROWS - 1], "the block grows with the batch from one warp for one sample (a constant block would fail)");
    eg_unit_free(ctx, count);
}

/* One run of the automatic unit "dauto" over @p n samples: the mode it took and the samples that were visited exactly once. */
static void auto_run(eg_ctx* ctx, eg_unit* unit, int64_t n, eg_run_mode* mode, int64_t* visited_once) {
    struct device_planes dp;
    memset(&dp, 0, sizeof(dp));
    const uint8_t codes[3] = { kDLUInt, kDLInt, kDLBool }, bits[3] = { 32, 64, 8 };
    const size_t bytes[3] = { (size_t)n * 4, (size_t)n * 8, (size_t)n };
    for (int i = 0; i < 3; ++i) {
        dp.d[i] = device_zeros(bytes[i]);
        dp.p[i] = row_plane_on(ctx, &dp.t[i], dp.d[i], n, codes[i], bits[i], kDLCUDA);
    }
    const int32_t slots[3] = { 0, 1, 2 };
    struct eg_bind_desc b;
    memset(&b, 0, sizeof(b));
    b.struct_size = sizeof(b);
    b.n_planes = 3, b.plane_slots = slots, b.planes = dp.p;
    eg_plan* plan = row_plan(ctx, unit, EG_STRUCTURE_DEVICE, n);
    eg_runner* runner = plan && eg_bind(ctx, plan, &b) == EG_OK ? row_runner(ctx, &plan, 1) : NULL;
    struct eg_run_report rep = row_report();
    *mode = -1, *visited_once = -1;
    if (runner && eg_run(ctx, runner, &rep) == EG_OK && eg_sync(ctx) == EG_OK) {
        unsigned* hits = malloc(bytes[0]);
        cudaMemcpy(hits, dp.d[0], bytes[0], cudaMemcpyDeviceToHost);
        *mode = rep.mode, *visited_once = 0;
        for (int64_t i = 0; i < n; ++i) *visited_once += hits[i] == 1;
        free(hits);
    }
    eg_runner_free(ctx, runner);
    eg_plan_free(ctx, plan);
    for (int i = 0; i < 3; ++i) eg_plane_free(ctx, dp.p[i]), cudaFree(dp.d[i]);
}

static void entry_pick_rows(eg_ctx* ctx, const char* lib, const struct cudaDeviceProp* prop) {
    eg_unit* unit = row_unit(ctx, lib, "dauto", 0xDB);
    row_check(unit != NULL, "the dauto unit (an automatic unit with a persist entry)");
    if (unit == NULL) return;
    eg_run_mode mode;
    int64_t once;
    const int64_t tiny = 8;
    auto_run(ctx, unit, tiny, &mode, &once);
    row_check(mode == EG_MODE_FUSED_ONE && once == tiny, "a batch of 8 samples runs the fused entry, each sample visited exactly once");
    /* every SM keeps at most maxThreadsPerMultiProcessor threads resident, so the device keeps at most SMs times that */
    const int64_t huge = 8 * (int64_t)prop->multiProcessorCount * prop->maxThreadsPerMultiProcessor;
    auto_run(ctx, unit, huge, &mode, &once);
    row_check(mode == EG_MODE_PERSIST && once == huge, "a batch of eight times what the device can keep resident runs the persistent entry, each sample visited exactly once");
    eg_unit_free(ctx, unit);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: launch_geometry_device_test <libfixture_device.so>\n");
        return 2;
    }
    struct cudaDeviceProp prop;
    eg_ctx* ctx = row_context_of(EG_CTX_DEVICE);
    row_check(ctx != NULL && cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "a device context and the runtime's properties of device 0");
    if (ctx) {
        geometry_rows(ctx, argv[1], prop.multiProcessorCount);
        entry_pick_rows(ctx, argv[1], &prop);
    }
    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
