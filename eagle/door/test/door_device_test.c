/* SPDX-License-Identifier: Apache-2.0 */

/*
 * The door's device rows: a device context, a device unit loaded from the device fixture (a fatbin for FIXTURE_ARCH), one
 * plain DEVICE launch against a plain-C oracle (bitwise), and every DEVICE refusal by status and reason. The
 * host fixture's units serve the refusals of the features a DEVICE plan does not run yet.
 *
 * Usage: door_device_test <libfixture_device.so> <libfixture_unit.so>  (run it through the GPU pool)
 */
#define _POSIX_C_SOURCE 200809L

#include "eagle/door/eg_door.h"
#include "plugin/dlpack.h"
#include "seg_model.h"

#ifndef EG_TEST_DIR
#define EG_TEST_DIR "test" /* the directory of the recorded decisions; the Makefile gives its absolute path */
#endif

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 1000

static int failures = 0;

static void check(int ok, const char* what) {
    printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

/* The bin of eg_run_report.launches_by_k that holds k steps per launch: floor(log2 k). */
static int k_bin(int64_t k) {
    int b = 0;
    while (b + 1 < EG_K_BINS && (k >> (b + 1)) != 0) ++b;
    return b;
}

/* True when the context's reason contains @p part (the reason is printed when it does not). */
static int reason_has(eg_ctx* ctx, const char* part) {
    char buf[1024];
    size_t len = 0;
    if (eg_error(ctx, buf, sizeof(buf), &len) != EG_OK) return 0;
    if (strstr(buf, part) != NULL) return 1;
    printf("      reason: %s\n", buf);
    return 0;
}

static int refused(eg_status got, eg_status want, eg_ctx* ctx, const char* part) {
    return got == want && reason_has(ctx, part);
}

struct tensor {
    struct DLManagedTensorVersioned managed;
    int64_t shape[2];
};

static eg_plane* wrap(eg_ctx* ctx, struct tensor* t, void* data, int ndim, int64_t d0, int64_t d1, int cuda, int device_id) {
    memset(t, 0, sizeof(*t));
    t->shape[0] = d0;
    t->shape[1] = d1;
    t->managed.version.major = DLPACK_MAJOR_VERSION;
    t->managed.dl_tensor.data = data;
    t->managed.dl_tensor.device.device_type = cuda ? kDLCUDA : kDLCPU;
    t->managed.dl_tensor.device.device_id = device_id;
    t->managed.dl_tensor.ndim = ndim;
    t->managed.dl_tensor.dtype.code = kDLFloat;
    t->managed.dl_tensor.dtype.bits = 64;
    t->managed.dl_tensor.dtype.lanes = 1;
    t->managed.dl_tensor.shape = t->shape;
    eg_plane* p = NULL;
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

static eg_ctx* context(uint32_t flags, int32_t device, eg_status* status) {
    struct eg_ctx_settings s;
    memset(&s, 0, sizeof(s));
    s.struct_size = sizeof(s);
    s.flags = flags;
    s.device = device;
    s.abi_major = EG_DOOR_VERSION_MAJOR;
    eg_ctx* ctx = NULL;
    *status = eg_ctx_new(&s, &ctx);
    return ctx;
}

static eg_status load(eg_ctx* ctx, const char* path, const char* name, uint8_t digest_byte, eg_unit** out) {
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = name;
    memset(ref.digest, digest_byte, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = path;
    d.unit = &ref;
    *out = NULL;
    return eg_unit_load(ctx, &d, out);
}

static eg_status plan_n(eg_ctx* ctx, eg_unit* unit, eg_structure s, int64_t n, int64_t parts, const int64_t* base,
                        const int64_t* count, eg_plan** out) {
    struct eg_plan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.unit = unit;
    d.structure = s;
    d.n_samples = n;
    d.n_partitions = parts;
    d.part_base = base;
    d.part_count = count;
    *out = NULL;
    return eg_plan_new(ctx, &d, out);
}

static eg_status plan(eg_ctx* ctx, eg_unit* unit, eg_structure s, int64_t parts, const int64_t* base,
                      const int64_t* count, eg_plan** out) {
    return plan_n(ctx, unit, s, N, parts, base, count, out);
}

/* A device buffer of @p count doubles holding @p values (NULL: zeros). */
static double* dev_doubles(const double* values, int count) {
    double* d = NULL;
    if (cudaMalloc((void**)&d, (size_t)count * sizeof(double)) != cudaSuccess) return NULL;
    if (values) cudaMemcpy(d, values, (size_t)count * sizeof(double), cudaMemcpyHostToDevice);
    else cudaMemset(d, 0, (size_t)count * sizeof(double));
    return d;
}

static eg_status bind_planes(eg_ctx* ctx, eg_plan* p, int n, const int32_t* slots, eg_plane* const* planes) {
    struct eg_bind_desc b;
    memset(&b, 0, sizeof(b));
    b.struct_size = sizeof(b);
    b.n_planes = n;
    b.plane_slots = slots;
    b.planes = (eg_plane**)planes;
    return eg_bind(ctx, p, &b);
}

/* A device context has one member, whose id it states: a plane asked on that id is made and one asked on another is
 * refused (a wrap of another device's plane is refused too, so no node can be given planes of two devices), and so is a
 * stream of another device. The stream rows need a second visible device; with one they print SKIP. */
static void one_member(eg_ctx* ctx) {
    const int64_t four = 4;
    struct eg_plane_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = EG_MEM_DEVICE;
    d.ndim = 1;
    d.dtype_code = kDLFloat;
    d.dtype_bits = 64;
    d.shape = &four;
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    info.member = 77;
    check(eg_ctx_info(ctx, &info) == EG_OK && info.device == 0 && info.member == info.device,
          "eg_ctx_info: a device context states its one member, the id of its device");
    d.device = info.member;
    eg_plane* on_member = NULL;
    check(eg_plane_new(ctx, &d, &on_member) == EG_OK && on_member != NULL, "eg_plane_new: a plane asked on the member id the context states is made");
    check(eg_plane_free(ctx, on_member) == EG_OK, "eg_plane_free of that plane");
    d.device = 1;
    eg_plane* p = NULL;
    check(refused(eg_plane_new(ctx, &d, &p), EG_BAD_REQUEST, ctx, "this context's only member is device 0"),
          "eg_plane_new on another device than the context's: BAD_REQUEST naming the only member");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        printf("SKIP  the two stream refusals need two visible devices (%d here)\n", devices);
        return;
    }
    uint64_t made = 0;
    check(refused(eg_stream_new(ctx, "cuda:1", &made), EG_NOT_WRITTEN, ctx,
                  "a stream of another device needs a context of that device (several devices are not written)"),
          "eg_stream_new for another device: NOT_WRITTEN by name");
    cudaStream_t foreign = NULL;
    int ok = cudaSetDevice(1) == cudaSuccess && cudaStreamCreate(&foreign) == cudaSuccess && cudaSetDevice(0) == cudaSuccess;
    check(ok && refused(eg_stream_use(ctx, (uint64_t)(uintptr_t)foreign), EG_BAD_REQUEST, ctx,
                        "the stream belongs to another context than device 0's primary context"),
          "eg_stream_use of a raw stream of another device: BAD_REQUEST by name");
    ok = ok && cudaSetDevice(1) == cudaSuccess && cudaStreamDestroy(foreign) == cudaSuccess && cudaSetDevice(0) == cudaSuccess;
    check(ok, "the other device's stream is destroyed and device 0 current again");
}

/* MIN and MAX cells over rows of 4 samples, and a companion folded after each of two launches, on the device,
 * against plain-C oracles (bitwise); the refusals of the made planes' units. */
static void made_planes(eg_ctx* ctx, const char* dev_lib) {
    static const double xv[12] = { 3.5, -1.25, 7.0, 0.5, -9.75, 2.0, 2.0, 11.5, 0.125, -0.5, 6.25, 4.0 };
    eg_unit *cells = NULL, *keyed = NULL, *keyed64 = NULL, *bad = NULL;
    check(load(ctx, dev_lib, "dcells", 0xD2, &cells) == EG_OK && load(ctx, dev_lib, "dkeyed", 0xD3, &keyed) == EG_OK &&
              load(ctx, dev_lib, "dkeyed64", 0xD6, &keyed64) == EG_OK,
          "eg_unit_load dcells, dkeyed and dkeyed64 (cells, a companion and its device fold function)");
    check(refused(load(ctx, dev_lib, "dkeyednf", 0xD4, &bad), EG_FAULT, ctx, "lacks the fold function 'absent__fold'"),
          "a device fold function the image lacks: FAULT naming it");
    eg_unit* host_fold = NULL;
    check(load(ctx, dev_lib, "dkeyedh", 0xD5, &host_fold) == EG_OK, "eg_unit_load of a unit with a host fold entry and no device fold");
    eg_plan* p = NULL;
    check(refused(plan_n(ctx, host_fold, EG_STRUCTURE_DEVICE, 12, 0, NULL, NULL, &p), EG_NOT_WRITTEN, ctx, "no device fold function"),
          "DEVICE plan of a companion with no device fold function refused NOT_WRITTEN by name");
    if (cells == NULL || keyed == NULL || keyed64 == NULL) return;
    double* dx = dev_doubles(xv, 12);
    struct tensor tx, tx10, tt, tm, ta;
    eg_plane* px = wrap(ctx, &tx, dx, 1, 12, 0, 1, 0);
    eg_plane* px10 = wrap(ctx, &tx10, dx, 1, 10, 0, 1, 0);
    /* cells over 10 samples (rows 4, 4, 2): whole, then two partitions that start on a row; x changes between runs */
    double *dt = dev_doubles(NULL, 1), *dm = dev_doubles(NULL, 1);
    eg_plane* pt = wrap(ctx, &tt, dt, 1, 1, 0, 1, 0);
    eg_plane* pm = wrap(ctx, &tm, dm, 1, 1, 0, 1, 0);
    const int64_t base[2] = { 0, 4 }, count[2] = { 4, 6 };
    int ok = px && px10 && pt && pm;
    for (int r = 0; r < 2 && ok; ++r) {
        double lo = 1e300, hi = -1e300, got[2] = { 0, 0 };
        for (int i = 0; i < 10; ++i) {
            const double v = xv[(i + 5 * r) % 12];
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
        }
        double shifted[12];
        for (int i = 0; i < 12; ++i) shifted[i] = xv[(i + 5 * r) % 12];
        cudaMemcpy(dx, shifted, sizeof(shifted), cudaMemcpyHostToDevice);
        const int32_t slots[3] = { 0, 1, 2 };
        eg_plane* planes[3] = { pt, pm, px10 };
        eg_status s = plan_n(ctx, cells, EG_STRUCTURE_DEVICE, 10, 2 * r, base, count, &p);
        if (s == EG_OK) s = bind_planes(ctx, p, 3, slots, planes);
        if (s == EG_OK) s = eg_launch(ctx, p, NULL);
        if (s == EG_OK) s = eg_sync(ctx);
        if (s != EG_OK) reason_has(ctx, "(the cells launch was refused)");
        cudaMemcpy(&got[0], dt, sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(&got[1], dm, sizeof(double), cudaMemcpyDeviceToHost);
        ok = s == EG_OK && memcmp(&got[0], &lo, sizeof(double)) == 0 && memcmp(&got[1], &hi, sizeof(double)) == 0;
        if (!ok) printf("      run %d: min %.17g (want %.17g), max %.17g (want %.17g)\n", r, got[0], lo, got[1], hi);
        if (p) eg_plan_free(ctx, p);
    }
    check(ok, "dcells: MIN and MAX of the rows folded into the caller's (1,) cells, whole and over two partitions, bitwise == the plain-C oracle");
    /* a companion over 12 samples (3 keys): two launches, the fold after each; acc keeps its value between them */
    double want[3] = { 0, 0, 0 }, comp[3] = { 0, 0, 0 };
    for (int launch = 0; launch < 2; ++launch) {
        for (int i = 0; i < 12; ++i) want[i / 4] += xv[i], comp[i / 4] += 0.5;
        for (int k = 0; k < 3; ++k) want[k] += comp[k], comp[k] = 0.125;
    }
    double* da = dev_doubles(NULL, 3);
    eg_plane* pa = wrap(ctx, &ta, da, 1, 3, 0, 1, 0);
    cudaMemcpy(dx, xv, sizeof(xv), cudaMemcpyHostToDevice);
    static const char* const rows[2] = {
        "dkeyed: the companion made zeroed at bind, folded into acc after each of two launches, bitwise == the plain-C oracle",
        "dkeyed64: the same of a unit that states block 64: its launch and its fold both run in blocks of 64 threads" };
    for (int row = 0; row < 2; ++row) {
        const int32_t slots[2] = { 0, 2 };
        eg_plane* planes[2] = { pa, px };
        double got[3] = { -1, -1, -1 };
        cudaMemset(da, 0, sizeof(got));
        eg_status s = plan_n(ctx, row == 0 ? keyed : keyed64, EG_STRUCTURE_DEVICE, 12, 0, NULL, NULL, &p);
        if (s == EG_OK) s = bind_planes(ctx, p, 2, slots, planes);
        for (int launch = 0; launch < 2 && s == EG_OK; ++launch) s = eg_launch(ctx, p, NULL);
        if (s == EG_OK) s = eg_sync(ctx);
        if (s != EG_OK) reason_has(ctx, "(the companion launch was refused)");
        cudaMemcpy(got, da, sizeof(got), cudaMemcpyDeviceToHost);
        const int match = pa != NULL && s == EG_OK && memcmp(got, want, sizeof(got)) == 0;
        if (!match) printf("      acc: %.17g %.17g %.17g, want %.17g %.17g %.17g\n", got[0], got[1], got[2], want[0], want[1], want[2]);
        if (p) eg_plan_free(ctx, p);
        p = NULL;
        check(match, rows[row]);
    }
    eg_unit_free(ctx, keyed64);
    {   /* eg_clear on the device: acc and its companion restart in stream order; a launch after the clear == the first launch of a fresh plan */
        double first[3], got[3] = { -1, -1, -1 };
        for (int k = 0; k < 3; ++k) first[k] = xv[4 * k] + xv[4 * k + 1] + xv[4 * k + 2] + xv[4 * k + 3] + 2.0;
        const int32_t slots[2] = { 0, 2 }, out[1] = { 0 }, comp_slot[1] = { 1 };
        eg_plane* planes[2] = { pa, px };
        double zeroed[3] = { -1, -1, -1 };
        cudaMemset(da, 0, sizeof(got));
        eg_status s = plan_n(ctx, keyed, EG_STRUCTURE_DEVICE, 12, 0, NULL, NULL, &p);
        if (s == EG_OK) s = bind_planes(ctx, p, 2, slots, planes);
        for (int launch = 0; launch < 2 && s == EG_OK; ++launch) s = eg_launch(ctx, p, NULL);
        if (s == EG_OK) s = eg_clear(ctx, p, 1, out);
        if (s == EG_OK) s = eg_sync(ctx);
        cudaMemcpy(zeroed, da, sizeof(zeroed), cudaMemcpyDeviceToHost);
        if (s == EG_OK) s = eg_launch(ctx, p, NULL);
        if (s == EG_OK) s = eg_sync(ctx);
        cudaMemcpy(got, da, sizeof(got), cudaMemcpyDeviceToHost);
        int ok = s == EG_OK && zeroed[0] == 0.0 && zeroed[1] == 0.0 && zeroed[2] == 0.0 && memcmp(got, first, sizeof(got)) == 0;
        ok = ok && eg_clear(ctx, p, 0, NULL) == EG_OK;
        ok = ok && refused(eg_clear(ctx, p, 1, comp_slot), EG_BAD_REQUEST, ctx, "'acc_c') is a companion or compensation plane");
        ok = ok && refused(eg_clear(ctx, p, 1, slots + 1), EG_BAD_REQUEST, ctx, "is not an output plane");
        if (!ok) printf("      cleared: %.17g %.17g %.17g, after relaunch %.17g %.17g %.17g\n", zeroed[0], zeroed[1], zeroed[2], got[0], got[1], got[2]);
        check(ok, "eg_clear on a DEVICE plan: the output zero and the companion restarted in stream order (a launch after == a fresh plan, bitwise), "
                  "n_slots 0 a no-op, a companion or an input slot refused BAD_REQUEST by reason");
        if (p) eg_plan_free(ctx, p);
    }
    {   /* the free of an eagle-made plane is stream-ordered: it returns while work queued before it still runs */
        cudaStream_t own = NULL;
        void *big_a = NULL, *big_b = NULL;
        const size_t big = (size_t)256 << 20;
        int ok = cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking) == cudaSuccess && cudaMalloc(&big_a, big) == cudaSuccess &&
                 cudaMalloc(&big_b, big) == cudaSuccess && eg_stream_use(ctx, (uint64_t)(uintptr_t)own) == EG_OK;
        const int32_t slots[2] = { 0, 2 };
        eg_plane* planes[2] = { pa, px };
        ok = ok && plan_n(ctx, keyed, EG_STRUCTURE_DEVICE, 12, 0, NULL, NULL, &p) == EG_OK && bind_planes(ctx, p, 2, slots, planes) == EG_OK;
        for (int k = 0; ok && k < 100; ++k) ok = cudaMemcpyAsync(big_b, big_a, big, cudaMemcpyDeviceToDevice, own) == cudaSuccess;
        ok = ok && cudaStreamQuery(own) == cudaErrorNotReady;   /* the queued copies are still running before the free */
        ok = ok && eg_plan_free(ctx, p) == EG_OK;
        p = NULL;
        const int returned_early = ok && cudaStreamQuery(own) == cudaErrorNotReady;
        ok = ok && cudaStreamSynchronize(own) == cudaSuccess && eg_stream_use(ctx, 0) == EG_OK;
        check(ok && returned_early, "freeing a plan's eagle-made companion plane returns while the stream's queued work still runs (stream-ordered free)");
        cudaFree(big_a);
        cudaFree(big_b);
        cudaStreamDestroy(own);
    }
    {   /* a plane allocated on stream A and used there is freed after A's work although stream B is in scope: B reuses its bytes */
        cudaStream_t sa = NULL, sb = NULL;
        void *big_a = NULL, *big_b = NULL, *reuse = NULL;
        const size_t big = (size_t)256 << 20;
        double first[3], got[3] = { -1, -1, -1 };
        for (int k = 0; k < 3; ++k) first[k] = xv[4 * k] + xv[4 * k + 1] + xv[4 * k + 2] + xv[4 * k + 3] + 2.0;
        int ok = cudaStreamCreateWithFlags(&sa, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking) == cudaSuccess && cudaMalloc(&big_a, big) == cudaSuccess &&
                 cudaMalloc(&big_b, big) == cudaSuccess && eg_stream_use(ctx, (uint64_t)(uintptr_t)sa) == EG_OK;
        const int32_t slots[2] = { 0, 2 };
        eg_plane* planes[2] = { pa, px };
        cudaMemset(da, 0, sizeof(got));
        ok = ok && plan_n(ctx, keyed, EG_STRUCTURE_DEVICE, 12, 0, NULL, NULL, &p) == EG_OK && bind_planes(ctx, p, 2, slots, planes) == EG_OK;
        for (int k = 0; ok && k < 100; ++k) ok = cudaMemcpyAsync(big_b, big_a, big, cudaMemcpyDeviceToDevice, sa) == cudaSuccess;
        ok = ok && eg_launch(ctx, p, NULL) == EG_OK;    /* on A after the copies: reads and folds the companion plane */
        ok = ok && eg_stream_use(ctx, (uint64_t)(uintptr_t)sb) == EG_OK && eg_plan_free(ctx, p) == EG_OK;
        p = NULL;
        ok = ok && cudaMallocAsync(&reuse, 24, sb) == cudaSuccess && cudaMemsetAsync(reuse, 0xFF, 24, sb) == cudaSuccess;
        ok = ok && cudaStreamSynchronize(sa) == cudaSuccess && cudaStreamSynchronize(sb) == cudaSuccess && eg_stream_use(ctx, 0) == EG_OK;
        cudaMemcpy(got, da, sizeof(got), cudaMemcpyDeviceToHost);
        check(ok && memcmp(got, first, sizeof(got)) == 0,
              "a plane made on stream A, used there and freed with stream B in scope: A's work completes with the right values (B reusing the bytes cannot corrupt them)");
        if (reuse) cudaFreeAsync(reuse, sb);
        cudaStreamSynchronize(sb);
        cudaFree(big_a);
        cudaFree(big_b);
        cudaStreamDestroy(sa);
        cudaStreamDestroy(sb);
    }
    eg_plane* cell_bad = NULL;
    struct tensor t2;
    double* d2 = dev_doubles(NULL, 2);
    cell_bad = wrap(ctx, &t2, d2, 1, 2, 0, 1, 0);
    {
        const int32_t slots[3] = { 0, 1, 2 };
        eg_plane* planes[3] = { cell_bad, pm, px10 };
        check(plan_n(ctx, cells, EG_STRUCTURE_DEVICE, 10, 0, NULL, NULL, &p) == EG_OK &&
                  refused(bind_planes(ctx, p, 3, slots, planes), EG_BAD_REQUEST, ctx, "a cell is one element"),
              "dcells: a cell of another shape than (1,) refused BAD_REQUEST by name");
        if (p) eg_plan_free(ctx, p);
    }
    {   /* a runner over a plan with a companion, or with cells, is refused by name (the loop's folds have no old-path oracle) */
        const int32_t kslots[2] = { 0, 2 };
        eg_plane* kplanes[2] = { pa, px };
        eg_plan *kp = NULL, *cp = NULL;
        struct eg_runner_desc rn;
        memset(&rn, 0, sizeof(rn));
        rn.struct_size = sizeof(rn);
        rn.n_plans = 1;
        rn.max_steps = 1;
        eg_runner* runner = NULL;
        int rok = plan_n(ctx, keyed, EG_STRUCTURE_DEVICE, 12, 0, NULL, NULL, &kp) == EG_OK &&
                  bind_planes(ctx, kp, 2, kslots, kplanes) == EG_OK;
        rn.plans = &kp;
        rok = rok && refused(eg_runner_new(ctx, &rn, &runner), EG_NOT_WRITTEN, ctx, "companion or cell folding inside a device runner loop");
        rok = rok && plan_n(ctx, cells, EG_STRUCTURE_DEVICE, 10, 0, NULL, NULL, &cp) == EG_OK;
        rn.plans = &cp;
        rok = rok && refused(eg_runner_new(ctx, &rn, &runner), EG_NOT_WRITTEN, ctx, "companion or cell folding inside a device runner loop");
        check(rok && runner == NULL, "eg_runner_new over a DEVICE plan with a companion, or with cells: NOT_WRITTEN by name");
        if (kp) eg_plan_free(ctx, kp);
        if (cp) eg_plan_free(ctx, cp);
    }
    eg_unit_free(ctx, cells);
    eg_unit_free(ctx, keyed);
    eg_unit_free(ctx, host_fold);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, px10);
    eg_plane_free(ctx, pt);
    eg_plane_free(ctx, pm);
    eg_plane_free(ctx, pa);
    eg_plane_free(ctx, cell_bad);
    cudaFree(dx);
    cudaFree(dt);
    cudaFree(dm);
    cudaFree(da);
    cudaFree(d2);
}

/* A free asked while a launch of @p keep is recorded waits for eg_record_end: the capture is not invalidated by it. The freed
 * plan holds an eagle-made companion plane, so its free reaches the device allocator. */
static void free_while_recording(eg_ctx* ctx, const char* dev_lib, eg_plan* keep) {
    static const double xv[12] = { 3.5, -1.25, 7.0, 0.5, -9.75, 2.0, 2.0, 11.5, 0.125, -0.5, 6.25, 4.0 };
    eg_unit* keyed = NULL;
    eg_plan* drop = NULL;
    eg_graph* g = NULL;
    struct tensor tx, ta;
    double *dx = dev_doubles(xv, 12), *da = dev_doubles(NULL, 3);
    eg_plane* px = wrap(ctx, &tx, dx, 1, 12, 0, 1, 0);
    eg_plane* pa = wrap(ctx, &ta, da, 1, 3, 0, 1, 0);
    const int32_t slots[2] = { 0, 2 };
    eg_plane* planes[2] = { pa, px };
    eg_status s = load(ctx, dev_lib, "dkeyed", 0xD3, &keyed);
    if (s == EG_OK) s = plan_n(ctx, keyed, EG_STRUCTURE_DEVICE, 12, 0, NULL, NULL, &drop);
    if (s == EG_OK) s = bind_planes(ctx, drop, 2, slots, planes);
    if (s == EG_OK) s = eg_record_begin(ctx);
    if (s == EG_OK) {
        s = eg_launch(ctx, keep, NULL);
        if (s == EG_OK) s = eg_plan_free(ctx, drop);
        if (s == EG_OK) drop = NULL;
        const eg_status ended = eg_record_end(ctx, NULL, &g);
        if (s == EG_OK) s = ended;
    }
    if (s == EG_OK) s = eg_graph_launch(ctx, g);
    if (s == EG_OK) s = eg_sync(ctx);
    if (s == EG_OK) s = eg_graph_free(ctx, g);
    if (s != EG_OK) reason_has(ctx, "(the recording row was refused)");
    check(s == EG_OK, "a plan with a companion freed while another launch is recorded: the free waits for eg_record_end, the graph is recorded, launched and freed OK");
    if (drop) eg_plan_free(ctx, drop);
    eg_unit_free(ctx, keyed);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, pa);
    cudaFree(dx);
    cudaFree(da);
}

/* Bind y, x, v (planes, slots 0-2) and a (slot 3). */
static eg_status bind(eg_ctx* ctx, eg_plan* p, eg_plane* y, eg_plane* x, eg_plane* v, double a) {
    eg_plane* planes[3] = { y, x, v };
    const int32_t slots[3] = { 0, 1, 2 }, uslot[1] = { 3 };
    const eg_value_kind kinds[1] = { EG_VALUE_REAL };
    const eg_value values[1]     = { { .r = a } };
    struct eg_bind_desc b;
    memset(&b, 0, sizeof(b));
    b.struct_size = sizeof(b);
    b.n_planes = 3;
    b.plane_slots = slots;
    b.planes = planes;
    b.n_uniforms = 1;
    b.uniform_slots = uslot;
    b.uniform_kinds  = kinds;
    b.uniform_values = values;
    return eg_bind(ctx, p, &b);
}

/* eg_set_count on a DEVICE prefix set: the write is queued on the stream (no sync between it and the launches); the samples below
 * the count take the new values and the rest keep theirs, against the plain-C values bitwise. */
static void set_count_device(eg_ctx* ctx, const char* dev_lib) {
    enum { SM = 64 };
    double x[SM], y0[SM], want[SM], got[SM];
    eg_unit* unit = NULL;
    check(load(ctx, dev_lib, "dprefix", 0xD6, &unit) == EG_OK, "eg_unit_load dprefix (a prefix set on the device)");
    if (unit == NULL) return;
    for (int i = 0; i < SM; ++i) x[i] = (double)i * 0.5 - 3.0, y0[i] = -1.0;
    double *dy = dev_doubles(y0, SM), *dx = dev_doubles(x, SM);
    uint32_t* dc = NULL;
    cudaMalloc((void**)&dc, sizeof(uint32_t));
    struct tensor ty, tx, tc;
    eg_plane *py = wrap(ctx, &ty, dy, 1, SM, 0, 1, 0), *px = wrap(ctx, &tx, dx, 1, SM, 0, 1, 0);
    memset(&tc, 0, sizeof(tc));
    tc.shape[0] = 1;
    tc.managed.version.major = DLPACK_MAJOR_VERSION;
    tc.managed.dl_tensor.data = dc;
    tc.managed.dl_tensor.device.device_type = kDLCUDA;
    tc.managed.dl_tensor.ndim = 1;
    tc.managed.dl_tensor.dtype.code = kDLUInt;
    tc.managed.dl_tensor.dtype.bits = 32;
    tc.managed.dl_tensor.dtype.lanes = 1;
    tc.managed.dl_tensor.shape = tc.shape;
    eg_plane* pc = NULL;
    int ok = py && px && eg_plane_wrap(ctx, &tc.managed, &pc) == EG_OK;
    eg_plan* p = NULL;
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane* planes[3] = { py, px, pc };
    ok = ok && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, SM, 0, NULL, NULL, &p) == EG_OK && bind_planes(ctx, p, 3, slots, planes) == EG_OK;
    uint32_t cell = 99;
    ok = ok && eg_set_count(ctx, p, SM) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost);
    for (int i = 0; i < SM; ++i) want[i] = 2.0 * x[i] + 1.0;
    ok = ok && memcmp(got, want, sizeof(got)) == 0;
    for (int i = 0; i < SM; ++i) x[i] = -x[i] - 7.0;
    cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice);
    ok = ok && eg_set_count(ctx, p, 21) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost);
    cudaMemcpy(&cell, dc, sizeof(cell), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 21; ++i) want[i] = 2.0 * x[i] + 1.0;
    ok = ok && cell == 21 && memcmp(got, want, sizeof(got)) == 0;
    for (int i = 0; i < SM; ++i) x[i] += 100.0;
    cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice);
    ok = ok && eg_set_count(ctx, p, 0) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost);
    ok = ok && memcmp(got, want, sizeof(got)) == 0;
    if (!ok) printf("      sample 0 %.17g (want %.17g), sample 40 %.17g (want %.17g)\n", got[0], want[0], got[40], want[40]);
    check(ok, "eg_set_count on a DEVICE prefix set: samples below the count take the new values, the others keep theirs bitwise, 0 runs nothing");
    ok = refused(eg_set_count(ctx, p, SM + 1), EG_BAD_REQUEST, ctx, "above the sample count's 64 entries");
    cudaMemcpy(&cell, dc, sizeof(cell), cudaMemcpyDeviceToHost);
    check(ok && cell == 0, "eg_set_count above the capacity on a DEVICE plan: refused BAD_REQUEST, the cell unchanged");
    {   /* a graph recorded at one count replays at each later count: the kernel reads the count plane, nothing is baked in */
        const uint32_t counts[4] = { 40, 10, 0, SM };
        eg_graph* g = NULL;
        for (int i = 0; i < SM; ++i) x[i] = 0.25 * i + 1.0;
        cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice);
        ok = eg_set_count(ctx, p, counts[0]) == EG_OK && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK &&
             eg_record_end(ctx, NULL, &g) == EG_OK;
        for (int k = 0; ok && k < 4; ++k) {
            ok = (k == 0 || eg_set_count(ctx, p, counts[k]) == EG_OK) && cudaMemcpy(dy, y0, sizeof(y0), cudaMemcpyHostToDevice) == cudaSuccess &&
                 eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
            cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost);
            for (int i = 0; i < SM; ++i) want[i] = (uint32_t)i < counts[k] ? 2.0 * x[i] + 1.0 : y0[i];
            ok = ok && memcmp(got, want, sizeof(got)) == 0;
        }
        check(ok, "a DEVICE graph of a prefix set recorded at count 40 replays at 40, 10, 0 and the capacity 64 (eg_set_count between replays, no new recording): "
                  "samples below the count new, the others old, bitwise == the plain-C values");
        eg_graph_free(ctx, g);
    }
    if (p) eg_plan_free(ctx, p);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, pc);
    eg_unit_free(ctx, unit);
}

/* ---- host steps inside a device recording ---------------------------------------------------------------------------- */

/* A one-dimensional host or device plane of @p n elements of type (@p code, @p bits) over @p data. */
static eg_plane* wrap_typed(eg_ctx* ctx, struct tensor* t, void* data, uint8_t code, uint8_t bits, int64_t n, int cuda) {
    eg_plane* p = wrap(ctx, t, data, 1, n, 0, cuda, 0);
    if (p == NULL) return NULL;
    eg_plane_free(ctx, p);    /* re-wrap with the element type: wrap() makes float64 */
    t->managed.dl_tensor.dtype.code = code;
    t->managed.dl_tensor.dtype.bits = bits;
    p = NULL;
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

/* A device plan, a host plan, a device plan recorded once: each replay runs the three in stream order. The host plan counts
 * its launches in a host cell; the device plans chain y2 = 2 (2 x + 1) + 1. A host step whose launch is refused at the replay
 * (an index count above its entries) reports FAULT naming it at the next eg_sync, once. The graph freed while replays are queued
 * waits for them: their host steps run before the references go. */
static void host_steps_in_graph(eg_ctx* ctx, const char* dev_lib, const char* host_lib) {
    enum { HN = 64, REPLAYS = 3 };
    eg_unit *dp = NULL, *tick = NULL, *prefix = NULL;
    check(load(ctx, dev_lib, "dprefix", 0xD6, &dp) == EG_OK && load(ctx, host_lib, "tick", 0xB8, &tick) == EG_OK &&
              load(ctx, host_lib, "prefix", 0x92, &prefix) == EG_OK,
          "eg_unit_load dprefix (device), tick and prefix (host) for host steps in a device graph");
    if (dp == NULL || tick == NULL || prefix == NULL) return;
    double x[HN], got[HN], want[HN];
    for (int i = 0; i < HN; ++i) x[i] = 0.5 * i - 7.0, want[i] = 2.0 * (2.0 * x[i] + 1.0) + 1.0;
    uint32_t count = HN;
    int64_t ticks = 0;
    double *dx = dev_doubles(x, HN), *d1 = dev_doubles(NULL, HN), *d2 = dev_doubles(NULL, HN);
    uint32_t* dc = NULL;
    cudaMalloc((void**)&dc, sizeof(count));
    cudaMemcpy(dc, &count, sizeof(count), cudaMemcpyHostToDevice);
    struct tensor tx, t1, t2, tc, tt;
    eg_plane *px = wrap(ctx, &tx, dx, 1, HN, 0, 1, 0), *p1 = wrap(ctx, &t1, d1, 1, HN, 0, 1, 0), *p2 = wrap(ctx, &t2, d2, 1, HN, 0, 1, 0),
             *pc = wrap_typed(ctx, &tc, dc, kDLUInt, 32, 1, 1), *pt = wrap_typed(ctx, &tt, &ticks, kDLInt, 64, 1, 0);
    eg_plan *a = NULL, *b = NULL, *h = NULL;
    const int32_t slots[3] = { 0, 1, 2 }, cell_slot[1] = { 0 };
    eg_plane* a_planes[3] = { p1, px, pc };
    eg_plane* b_planes[3] = { p2, p1, pc };
    eg_plane* h_planes[1] = { pt };
    int ok = px && p1 && p2 && pc && pt && plan_n(ctx, dp, EG_STRUCTURE_DEVICE, HN, 0, NULL, NULL, &a) == EG_OK &&
             plan_n(ctx, dp, EG_STRUCTURE_DEVICE, HN, 0, NULL, NULL, &b) == EG_OK && bind_planes(ctx, a, 3, slots, a_planes) == EG_OK &&
             bind_planes(ctx, b, 3, slots, b_planes) == EG_OK && plan_n(ctx, tick, EG_STRUCTURE_HOST_SERIAL, 1, 0, NULL, NULL, &h) == EG_OK &&
             bind_planes(ctx, h, 1, cell_slot, h_planes) == EG_OK;
    check(ok, "host steps: two device plans and a host plan made and bound on a device context");
    if (!ok) return;
    /* the eager sequence, once */
    ok = eg_launch(ctx, a, NULL) == EG_OK && eg_launch(ctx, h, NULL) == EG_OK && eg_launch(ctx, b, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, d2, sizeof(got), cudaMemcpyDeviceToHost);
    ok = ok && ticks == 1 && memcmp(got, want, sizeof(got)) == 0;
    check(ok, "host steps: the eager sequence (device plan, host plan, device plan) gives the chained values and one tick");
    ticks = 0;
    cudaMemset(d1, 0, sizeof(got));    /* settle the reset first */
    cudaMemset(d2, 0, sizeof(got));
    cudaDeviceSynchronize();
    eg_graph* g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, a, NULL) == EG_OK && eg_launch(ctx, h, NULL) == EG_OK &&
         eg_launch(ctx, b, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    if (!ok) reason_has(ctx, "(the recording was refused)");
    check(ok && ticks == 0, "host steps: a host launch recorded inside a device recording runs nothing at record time");
    for (int k = 0; ok && k < REPLAYS; ++k) ok = eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, d2, sizeof(got), cudaMemcpyDeviceToHost);
    int first_diff = -1;
    for (int i = 0; i < HN && first_diff < 0; ++i)
        if (memcmp(&got[i], &want[i], sizeof(double)) != 0) first_diff = i;
    if (ticks != REPLAYS || first_diff >= 0)
        printf("      ticks %lld (want %d), first differing value at %d: got %.17g want %.17g\n", (long long)ticks, REPLAYS, first_diff,
               first_diff >= 0 ? got[first_diff] : 0.0, first_diff >= 0 ? want[first_diff] : 0.0);
    check(ok && ticks == REPLAYS, "host steps: 3 replays of device plan, host plan, device plan: the host plan ran 3 times");
    check(ok && first_diff < 0, "host steps: after the 3 replays the values equal the eager sequence bitwise");
    struct eg_graph_description desc;
    memset(&desc, 0, sizeof(desc));
    desc.struct_size = sizeof(desc);
    check(ok && eg_graph_describe(ctx, g, &desc) == EG_OK && desc.n_nodes == 3 && desc.nodes[0].side == EG_GSIDE_DEVICE && desc.nodes[0].n_samples == 0 &&
              desc.nodes[1].kind == EG_GNODE_LAUNCH && desc.nodes[1].side == EG_GSIDE_HOST && desc.nodes[1].n_samples == 1 &&
              strcmp(desc.nodes[1].plane_names[0], "cell") == 0 && desc.nodes[1].plane_dtype[0] == (kDLInt | 64u << 8 | 1u << 16) && desc.nodes[2].side == EG_GSIDE_DEVICE,
          "eg_graph_describe: the host launch between two device launches is a LAUNCH node on the host with the samples its plan covers, its neighbours on the device");
    /* a host step in a conditional arm or a WHILE body is refused by name before the capture: the driver rejects a host function node in a body graph */
    {
        for (int loop = 0; loop < 2; ++loop) {
            struct eg_cond_desc cd;
            memset(&cd, 0, sizeof(cd));
            cd.struct_size = sizeof(cd), cd.kind = loop ? EG_COND_WHILE : EG_COND_IF, cd.cell = pc, cd.max_iters = loop ? 3 : 0;
            ticks = 0;
            int refused_by_name = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &cd) == EG_OK && eg_launch(ctx, a, NULL) == EG_OK &&
                                  refused(eg_launch(ctx, h, NULL), EG_NOT_WRITTEN, ctx, "a host step cannot be a node of the body graph of a conditional or a loop") &&
                                  reason_has(ctx, "conditional arm or a WHILE body") && reason_has(ctx, "move the step out of the body, or run the loop on the host");
            int cleaned = eg_record_abort(ctx) == EG_OK && ticks == 0;
            check(refused_by_name && cleaned, loop ? "host steps: a host launch inside a WHILE body of a device recording is refused NOT_WRITTEN by name, nothing runs, the recording aborts"
                                                   : "host steps: a host launch inside a conditional arm of a device recording is refused NOT_WRITTEN by name, nothing runs, the recording aborts");
        }
    }
    /* switching a node of a device graph: the driver's enable bit of the launch's kernel nodes */
    int32_t members[4] = { -1, -1, -1, -1 }, n_members = 0, flag = -1;
    ok = ok && desc.nodes[0].unit != NULL && eg_graph_member_nodes(ctx, g, desc.nodes[0].unit, 4, members, &n_members) == EG_OK && n_members == 2 &&
         members[0] == 0 && members[1] == 2 && eg_graph_member_nodes(ctx, g, "tick", 4, members, &n_members) == EG_OK && n_members == 1 && members[0] == 1;
    check(ok, "eg_graph_member_nodes on a device graph lists the launches of a unit and the host launch of another, by name");
    ok = ok && eg_graph_node_toggleable(ctx, g, 0, &flag) == EG_OK && flag == 1 && eg_graph_node_toggleable(ctx, g, 1, &flag) == EG_OK && flag == 0 &&
         eg_graph_node_enabled(ctx, g, 2, &flag) == EG_OK && flag == 1 && eg_graph_node_enable(ctx, g, 1, 0) == EG_NOT_WRITTEN && reason_has(ctx, "not a launch of a plan on the device");
    check(ok, "a device graph's device launch is toggleable and enabled at first; its host step is refused NOT_WRITTEN by name");
    cudaMemset(d2, 0, sizeof(got));
    cudaDeviceSynchronize();
    ticks = 0;
    ok = ok && eg_graph_node_enable(ctx, g, 2, 0) == EG_OK && eg_graph_node_enabled(ctx, g, 2, &flag) == EG_OK && flag == 0 && eg_graph_launch(ctx, g) == EG_OK &&
         eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, d2, sizeof(got), cudaMemcpyDeviceToHost);
    int idle = 1;
    for (int i = 0; i < HN; ++i) idle = idle && got[i] == 0.0;
    check(ok && idle && ticks == 1, "a device launch switched off through the driver's enable bit writes nothing at the next replay, while the nodes around it still run");
    /* a rebind of the switched-off plan, then back on: the bit survives the argument update */
    double* d3 = dev_doubles(NULL, HN);
    struct tensor t3;
    eg_plane* p3 = wrap(ctx, &t3, d3, 1, HN, 0, 1, 0);
    cudaMemset(d3, 0, sizeof(got));
    cudaDeviceSynchronize();
    ok = ok && p3 != NULL && bind_planes(ctx, b, 1, slots, &p3) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, d3, sizeof(got), cudaMemcpyDeviceToHost);
    idle = 1;
    for (int i = 0; i < HN; ++i) idle = idle && got[i] == 0.0;
    ok = ok && idle && eg_graph_node_enabled(ctx, g, 2, &flag) == EG_OK && flag == 0 && eg_graph_node_enable(ctx, g, 2, 1) == EG_OK && eg_graph_launch(ctx, g) == EG_OK &&
         eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, d3, sizeof(got), cudaMemcpyDeviceToHost);
    int same = 1;
    for (int i = 0; i < HN; ++i) same = same && memcmp(&got[i], &want[i], sizeof(double)) == 0;
    check(ok && same, "a launch switched off stays off across a rebind of its plan, and when switched on writes the rebound plane the values of the eager sequence");
    eg_plane_free(ctx, p3);
    cudaFree(d3);
    /* the raw CUDA graph: added as a child node of another graph, it runs the recorded work, host step included */
    ok = ok && bind_planes(ctx, b, 1, slots, &p2) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;    /* the graph takes the rebind at its launch: its handle reads d2 again */
    uint64_t raw = 0;
    size_t graph_nodes = 0;
    cudaGraph_t outer = NULL;
    cudaGraphNode_t child = NULL;
    cudaGraphExec_t exec = NULL;
    ok = ok && eg_graph_driver_graph(ctx, g, &raw) == EG_OK && raw != 0;
    cudaError_t cu = ok ? cudaGraphGetNodes((cudaGraph_t)raw, NULL, &graph_nodes) : cudaErrorInvalidValue;
    if (ok && (cu != cudaSuccess || graph_nodes != 3)) printf("      driver graph: %zu nodes (want 3), %s\n", graph_nodes, cudaGetErrorString(cu));
    ok = ok && cu == cudaSuccess && graph_nodes == 3;
    cu = ok ? cudaGraphCreate(&outer, 0) : cudaErrorInvalidValue;
    if (ok && cu == cudaSuccess) cu = cudaGraphAddChildGraphNode(&child, outer, NULL, 0, (cudaGraph_t)raw);
    if (ok && cu == cudaSuccess) cu = cudaGraphInstantiate(&exec, outer, 0);
    if (ok && cu != cudaSuccess) printf("      driver graph as a child: %s\n", cudaGetErrorString(cu));
    ok = ok && cu == cudaSuccess;
    cudaMemset(d2, 0, sizeof(got));
    cudaDeviceSynchronize();
    ticks = 0;
    cu = ok ? cudaGraphLaunch(exec, 0) : cudaErrorInvalidValue;
    if (ok && cu == cudaSuccess) cu = cudaDeviceSynchronize();
    if (ok && cu != cudaSuccess) printf("      driver graph launch: %s\n", cudaGetErrorString(cu));
    ok = ok && cu == cudaSuccess;
    cudaMemcpy(got, d2, sizeof(got), cudaMemcpyDeviceToHost);
    same = 1;
    for (int i = 0; i < HN; ++i) same = same && memcmp(&got[i], &want[i], sizeof(double)) == 0;
    if (ok && (!same || ticks != 1)) printf("      driver graph run: values equal %d, ticks %lld (want 1)\n", same, (long long)ticks);
    check(ok && same && ticks == 1, "eg_graph_driver_graph: the handle, added as a child node of another CUDA graph, runs the recorded kernels and the host step once");
    if (exec) cudaGraphExecDestroy(exec);
    if (outer) cudaGraphDestroy(outer);
    check(eg_graph_host_table(ctx, g, (const void**)&raw) == EG_BAD_REQUEST && reason_has(ctx, "device graph"), "the host table of a device graph is refused BAD_REQUEST by name");
    /* freed while replays are queued */
    ticks = 0;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK &&
         eg_graph_free(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
    check(ok && ticks == REPLAYS, "host steps: a graph freed with 3 replays queued is safe: its host steps ran 3 times before the references went");
    /* a failing step */
    double hx[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, hy[8] = { 0 };
    uint32_t hcount = 8;
    struct tensor thx, thy, thc;
    eg_plane *phx = wrap(ctx, &thx, hx, 1, 8, 0, 0, 0), *phy = wrap(ctx, &thy, hy, 1, 8, 0, 0, 0),
             *phc = wrap_typed(ctx, &thc, &hcount, kDLUInt, 32, 1, 0);
    eg_plane* f_planes[3] = { phy, phx, phc };
    eg_plan* f = NULL;
    eg_graph* gf = NULL;
    ok = phx && phy && phc && plan_n(ctx, prefix, EG_STRUCTURE_HOST_SERIAL, 8, 0, NULL, NULL, &f) == EG_OK &&
         bind_planes(ctx, f, 3, slots, f_planes) == EG_OK && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, f, NULL) == EG_OK &&
         eg_record_end(ctx, NULL, &gf) == EG_OK;
    hcount = 9;    /* above the 8 entries: the host launch is refused when the step runs */
    ok = ok && eg_graph_launch(ctx, gf) == EG_OK;
    check(ok && refused(eg_sync(ctx), EG_FAULT, ctx, "eg_launch of unit 'prefix'") && reason_has(ctx, "index count 9"),
          "host steps: a step refused at the replay reports FAULT at the next eg_sync, naming the step and the cause");
    check(eg_sync(ctx) == EG_OK, "host steps: the failure is cleared once reported");
    hcount = 8;
    check(ok && eg_graph_launch(ctx, gf) == EG_OK && eg_sync(ctx) == EG_OK && hy[7] == 17.0, "host steps: the graph replays OK once the cause is gone");
    if (gf) eg_graph_free(ctx, gf);
    eg_plan_free(ctx, f);
    eg_plan_free(ctx, h);
    eg_plan_free(ctx, a);
    eg_plan_free(ctx, b);
    eg_plane_free(ctx, phx), eg_plane_free(ctx, phy), eg_plane_free(ctx, phc);
    eg_plane_free(ctx, px), eg_plane_free(ctx, p1), eg_plane_free(ctx, p2), eg_plane_free(ctx, pc), eg_plane_free(ctx, pt);
    eg_unit_free(ctx, dp), eg_unit_free(ctx, tick), eg_unit_free(ctx, prefix);
    cudaFree(dx), cudaFree(d1), cudaFree(d2), cudaFree(dc);
}

/* True when @p e is cudaSuccess; otherwise print @p what and the CUDA error string (a row then fails with the cause named). */
static int cuda_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return 1;
    char msg[200];
    snprintf(msg, sizeof(msg), "%s failed: %s", what, cudaGetErrorString(e));
    check(0, msg);
    return 0;
}

/* ---- host nodes on a device context ---- */

struct node_log {
    int calls, device_views, released;
};

/* y *= 3 in place over HN device doubles, through the CUDA runtime: the view is device memory the door made ready by synchronizing the stream. */
static int32_t node_triple(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct node_log* log = (struct node_log*)user;
    const DLTensor* t = (const DLTensor*)&planes[0]->dl_tensor;
    double y[64];
    ++log->calls;
    if (n != 1) return 1;
    log->device_views += t->device.device_type == kDLCUDA;
    char* data = (char*)t->data + t->byte_offset;
    cudaMemcpy(y, data, sizeof(y), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 64; ++i) y[i] *= 3.0;
    cudaMemcpy(data, y, sizeof(y), cudaMemcpyHostToDevice);
    return 0;
}

static void node_release(void* user) { ++((struct node_log*)user)->released; }

/* launch (p1 = 2 x + 1) -> host node (p1 *= 3) -> launch (p2 = 2 p1 + 1): the node is a segment between two captures; recorded and replayed, bitwise equal to the same
 * work done eagerly; the description names it; a node inside a fork branch is refused by name; the release runs once. */
static void host_nodes_device(eg_ctx* ctx, const char* dev_lib) {
    enum { HN = 64, REPLAYS = 3 };
    eg_unit* dp = NULL;
    check(load(ctx, dev_lib, "dprefix", 0xD6, &dp) == EG_OK, "eg_unit_load dprefix for host nodes in a device graph");
    if (dp == NULL) return;
    double x[HN], got[HN], want[HN], eager[HN];
    for (int i = 0; i < HN; ++i) x[i] = 0.5 * i - 7.0, want[i] = 2.0 * (3.0 * (2.0 * x[i] + 1.0)) + 1.0;
    uint32_t count = HN;
    double *dx = dev_doubles(x, HN), *d1 = dev_doubles(NULL, HN), *d2 = dev_doubles(NULL, HN);
    uint32_t* dc = NULL;
    cuda_ok(cudaMalloc((void**)&dc, sizeof(count)), "cudaMalloc count");
    cuda_ok(cudaMemcpy(dc, &count, sizeof(count), cudaMemcpyHostToDevice), "cudaMemcpy count");
    struct tensor tx, t1, t2, tc;
    eg_plane *px = wrap(ctx, &tx, dx, 1, HN, 0, 1, 0), *p1 = wrap(ctx, &t1, d1, 1, HN, 0, 1, 0), *p2 = wrap(ctx, &t2, d2, 1, HN, 0, 1, 0),
             *pc = wrap_typed(ctx, &tc, dc, kDLUInt, 32, 1, 1);
    eg_plan *a = NULL, *b = NULL;
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane* a_planes[3] = { p1, px, pc };
    eg_plane* b_planes[3] = { p2, p1, pc };
    struct node_log log = { 0 };
    struct eg_host_node_desc nd;
    memset(&nd, 0, sizeof(nd));
    nd.struct_size = sizeof(nd);
    nd.name = "triple";
    nd.fn = node_triple;
    nd.user = &log;
    nd.release = node_release;
    eg_host_node* node = NULL;
    int ok = px && p1 && p2 && pc && plan_n(ctx, dp, EG_STRUCTURE_DEVICE, HN, 0, NULL, NULL, &a) == EG_OK && plan_n(ctx, dp, EG_STRUCTURE_DEVICE, HN, 0, NULL, NULL, &b) == EG_OK &&
             bind_planes(ctx, a, 3, slots, a_planes) == EG_OK && bind_planes(ctx, b, 3, slots, b_planes) == EG_OK && eg_host_node_new(ctx, &nd, &node) == EG_OK;
    check(ok, "host nodes: two device plans, a host node and the planes made on a device context");
    if (!ok) return;
    eg_plane* decl[1] = { p1 };
    const uint32_t rw = EG_ACCESS_READ | EG_ACCESS_WRITE;
    ok = eg_launch(ctx, a, NULL) == EG_OK && eg_host_call(ctx, node, 1, decl, &rw) == EG_OK && eg_launch(ctx, b, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
    cuda_ok(cudaMemcpy(eager, d2, sizeof(eager), cudaMemcpyDeviceToHost), "cudaMemcpy chain result");
    check(ok && log.calls == 1 && log.device_views == 1 && memcmp(eager, want, sizeof(want)) == 0,
          "an eager host call between two device launches: the callback saw a device plane with the first launch's values, and the chain equals the closed form bitwise");
    cudaMemset(d1, 0, sizeof(got));
    cudaMemset(d2, 0, sizeof(got));
    cudaDeviceSynchronize();
    log.calls = 0;
    eg_graph* g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, a, NULL) == EG_OK && eg_host_call(ctx, node, 1, decl, &rw) == EG_OK && eg_launch(ctx, b, NULL) == EG_OK &&
         eg_record_end(ctx, NULL, &g) == EG_OK && log.calls == 0;
    for (int k = 0; ok && k < REPLAYS; ++k) ok = eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
    cuda_ok(cudaMemcpy(got, d2, sizeof(got), cudaMemcpyDeviceToHost), "cudaMemcpy replay result");
    check(ok && log.calls == REPLAYS && memcmp(got, eager, sizeof(got)) == 0,
          "launch -> host node -> launch recorded on a device context and replayed 3 times: the callback ran once per replay and the values equal the eager work, bitwise");
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    ok = ok && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 3 && d.nodes[1].kind == EG_GNODE_HOST && d.nodes[1].unit != NULL && strcmp(d.nodes[1].unit, "triple") == 0 &&
         d.nodes[1].n_planes == 1 && d.nodes[1].planes[0] == p1 && d.nodes[1].access[0] == 3;
    check(ok, "eg_graph_describe of a device graph: the host node is EG_GNODE_HOST named 'triple' over its declared plane");
    const uint32_t f64 = kDLFloat | 64u << 8 | 1u << 16, u32 = kDLUInt | 32u << 8 | 1u << 16;
    ok = ok && d.nodes[0].n_planes == 3 && strcmp(d.nodes[0].plane_names[0], "y") == 0 && strcmp(d.nodes[0].plane_names[1], "x") == 0 &&
         strcmp(d.nodes[0].plane_names[2], "index_count") == 0 && d.nodes[0].plane_dtype[0] == f64 && d.nodes[0].plane_dtype[1] == f64 &&
         d.nodes[0].plane_dtype[2] == u32 && d.nodes[0].plane_ndim[0] == 1 && d.nodes[0].plane_shape[0][0] == HN && d.nodes[0].plane_shape[2][0] == 1 &&
         d.nodes[0].side == EG_GSIDE_DEVICE && d.nodes[0].n_samples == 0 && d.nodes[1].side == EG_GSIDE_HOST && d.nodes[1].n_planes == 1 &&
         d.nodes[1].plane_dtype[0] == f64 && d.nodes[1].plane_shape[0][0] == HN && d.nodes[2].side == EG_GSIDE_DEVICE;
    check(ok, "eg_graph_describe of a device graph: each node's planes carry the unit slot name, the dtype and the shape, the launches are on the device and the host node on the host");
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_launch(ctx, a, NULL) == EG_OK && eg_record_fork_branch(ctx) == EG_OK;
    check(ok && refused(eg_host_call(ctx, node, 1, decl, &rw), EG_NOT_WRITTEN, ctx, "host node 'triple'") && reason_has(ctx, "a fork branch") && eg_record_abort(ctx) == EG_OK,
          "a host node inside a fork branch of a device recording is refused NOT_WRITTEN by name");
    check(eg_host_node_free(ctx, node) == EG_OK && log.released == 0 && eg_graph_free(ctx, g) == EG_OK && log.released == 1,
          "a host node freed while a device graph holds it is released once, when the graph is freed");
    eg_plan_free(ctx, a);
    eg_plan_free(ctx, b);
    eg_plane_free(ctx, px), eg_plane_free(ctx, p1), eg_plane_free(ctx, p2), eg_plane_free(ctx, pc);
    eg_unit_free(ctx, dp);
    cudaFree(dx), cudaFree(d1), cudaFree(d2), cudaFree(dc);
}

/* ---- a host kernel between two captured device segments ---- */

/* device launch -> D2H copy into pinned memory -> HOST launch of a plan -> H2D copy from pinned memory -> device launch, recorded as one
 * device graph and replayed on changing device input: each of f(v) = 2 v + 1 is a launch, so the graph computes 8 x + 7 (the plain-C oracle). */
static void host_kernel_between_segments(eg_ctx* ctx, const char* dev_lib, const char* host_lib) {
    enum { HN = 64 };
    eg_unit *dp = NULL, *prefix = NULL;
    check(load(ctx, dev_lib, "dprefix", 0xD6, &dp) == EG_OK && load(ctx, host_lib, "prefix", 0x92, &prefix) == EG_OK,
          "eg_unit_load dprefix (device) and prefix (host) for a host kernel between device segments");
    if (dp == NULL || prefix == NULL) return;
    double x[2][HN], got[HN], want[2][HN], *hp1 = NULL, *hp2 = NULL;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < HN; ++i) x[k][i] = 0.25 * i - 5.0 + 3.0 * k, want[k][i] = 8.0 * x[k][i] + 7.0;
    uint32_t count = HN, hcount = HN, *dc = NULL;
    double *dx = dev_doubles(x[0], HN), *d1 = dev_doubles(NULL, HN), *d2 = dev_doubles(NULL, HN), *d3 = dev_doubles(NULL, HN);
    int ok = cuda_ok(cudaMallocHost((void**)&hp1, sizeof(double) * HN), "cudaMallocHost 1") && cuda_ok(cudaMallocHost((void**)&hp2, sizeof(double) * HN), "cudaMallocHost 2") &&
             cuda_ok(cudaMalloc((void**)&dc, sizeof(count)), "cudaMalloc count") && cuda_ok(cudaMemcpy(dc, &count, sizeof(count), cudaMemcpyHostToDevice), "cudaMemcpy count");
    struct tensor tx, t1, t2, t3, tc, th1, th2, thc;
    eg_plane *px = wrap(ctx, &tx, dx, 1, HN, 0, 1, 0), *p1 = wrap(ctx, &t1, d1, 1, HN, 0, 1, 0), *p2 = wrap(ctx, &t2, d2, 1, HN, 0, 1, 0),
             *p3 = wrap(ctx, &t3, d3, 1, HN, 0, 1, 0), *pc = wrap_typed(ctx, &tc, dc, kDLUInt, 32, 1, 1), *ph1 = ok ? wrap(ctx, &th1, hp1, 1, HN, 0, 0, 0) : NULL,
             *ph2 = ok ? wrap(ctx, &th2, hp2, 1, HN, 0, 0, 0) : NULL, *phc = wrap_typed(ctx, &thc, &hcount, kDLUInt, 32, 1, 0);
    eg_plan *a = NULL, *h = NULL, *b = NULL;
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane *a_planes[3] = { p1, px, pc }, *h_planes[3] = { ph2, ph1, phc }, *b_planes[3] = { p3, p2, pc };
    ok = ok && px && p1 && p2 && p3 && pc && ph1 && ph2 && phc && plan_n(ctx, dp, EG_STRUCTURE_DEVICE, HN, 0, NULL, NULL, &a) == EG_OK &&
         plan_n(ctx, dp, EG_STRUCTURE_DEVICE, HN, 0, NULL, NULL, &b) == EG_OK && plan_n(ctx, prefix, EG_STRUCTURE_HOST_SERIAL, HN, 0, NULL, NULL, &h) == EG_OK &&
         bind_planes(ctx, a, 3, slots, a_planes) == EG_OK && bind_planes(ctx, b, 3, slots, b_planes) == EG_OK && bind_planes(ctx, h, 3, slots, h_planes) == EG_OK;
    check(ok, "a host kernel between device segments: two device plans, a host plan, pinned and device planes made and bound");
    if (!ok) return;
    ok = eg_launch(ctx, a, NULL) == EG_OK && eg_copy(ctx, p1, ph1) == EG_OK && eg_sync(ctx) == EG_OK && eg_launch(ctx, h, NULL) == EG_OK && eg_copy(ctx, ph2, p2) == EG_OK &&
         eg_launch(ctx, b, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
    cuda_ok(cudaMemcpy(got, d3, sizeof(got), cudaMemcpyDeviceToHost), "cudaMemcpy eager result");
    check(ok && memcmp(got, want[0], sizeof(got)) == 0, "the eager sequence device launch, D2H copy, host launch, H2D copy, device launch equals 8 x + 7 bitwise");
    cudaMemset(d3, 0, sizeof(got));
    cudaDeviceSynchronize();
    eg_graph* g = NULL;
    ok = eg_record_begin(ctx) == EG_OK;
    ok = ok && eg_launch(ctx, a, NULL) == EG_OK && eg_copy(ctx, p1, ph1) == EG_OK && eg_launch(ctx, h, NULL) == EG_OK && eg_copy(ctx, ph2, p2) == EG_OK &&
         eg_launch(ctx, b, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    check(ok, "the same five steps recorded in one device recording");
    for (int k = 0; ok && k < 2; ++k) {    /* the device input changes between the replays */
        cudaMemcpy(dx, x[k], sizeof(x[k]), cudaMemcpyHostToDevice);
        ok = eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
        cudaMemcpy(got, d3, sizeof(got), cudaMemcpyDeviceToHost);
        ok = ok && memcmp(got, want[k], sizeof(got)) == 0;
    }
    check(ok, "the graph of device launch, D2H copy, host launch, H2D copy, device launch replayed on two device inputs equals 8 x + 7 bitwise, the host kernel running between the captured segments");
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    ok = ok && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 5 && d.nodes[0].side == EG_GSIDE_DEVICE && d.nodes[1].kind == EG_GNODE_COPY &&
         d.nodes[2].kind == EG_GNODE_LAUNCH && d.nodes[2].side == EG_GSIDE_HOST && d.nodes[2].n_samples == HN && d.nodes[3].kind == EG_GNODE_COPY && d.nodes[4].side == EG_GSIDE_DEVICE;
    int32_t flag = -1;
    ok = ok && eg_graph_node_toggleable(ctx, g, 2, &flag) == EG_OK && flag == 0;
    check(ok, "its description: the host launch is a LAUNCH node on the host over the plan's samples between two COPY nodes and two device launches");
    if (g) eg_graph_free(ctx, g);
    eg_plan_free(ctx, a), eg_plan_free(ctx, h), eg_plan_free(ctx, b);
    eg_plane_free(ctx, px), eg_plane_free(ctx, p1), eg_plane_free(ctx, p2), eg_plane_free(ctx, p3), eg_plane_free(ctx, pc);
    eg_plane_free(ctx, ph1), eg_plane_free(ctx, ph2), eg_plane_free(ctx, phc);
    eg_unit_free(ctx, dp), eg_unit_free(ctx, prefix);
    cudaFreeHost(hp1), cudaFreeHost(hp2);
    cudaFree(dx), cudaFree(d1), cudaFree(d2), cudaFree(d3), cudaFree(dc);
}

/* What a graph replays when the host side of its copies is plain memory: device x -> plain h1 (the graph stages it), a HOST launch h2 = 2 h1 + 1,
 * plain h2 -> device y. 200 replays on changing input against the closed form 2 x + 1, at a size the driver copies at once and at one it streams;
 * the plain arrays hold each replay's values after eg_sync. */
static void staged_copies(eg_ctx* ctx, const char* host_lib) {
    enum { REPLAYS = 200 };
    static const int64_t sizes[2] = { 64, 1 << 17 };
    eg_unit* prefix = NULL;
    check(load(ctx, host_lib, "prefix", 0x92, &prefix) == EG_OK, "eg_unit_load prefix (host) for copies through plain host memory");
    if (prefix == NULL) return;
    for (int si = 0; si < 2; ++si) {
        const int64_t n = sizes[si];
        const size_t bytes = (size_t)n * sizeof(double);
        double *in = malloc(bytes), *h1 = calloc((size_t)n, sizeof(double)), *h2 = calloc((size_t)n, sizeof(double)), *out = malloc(bytes);
        double *dx = dev_doubles(NULL, (int)n), *dy = dev_doubles(NULL, (int)n);
        uint32_t count = (uint32_t)n;
        struct tensor tx, ty, t1, t2, tc;
        eg_plane *px = wrap(ctx, &tx, dx, 1, n, 0, 1, 0), *py = wrap(ctx, &ty, dy, 1, n, 0, 1, 0), *p1 = wrap(ctx, &t1, h1, 1, n, 0, 0, 0),
                 *p2 = wrap(ctx, &t2, h2, 1, n, 0, 0, 0), *pc = wrap_typed(ctx, &tc, &count, kDLUInt, 32, 1, 0);
        eg_plan* h = NULL;
        eg_graph* g = NULL;
        const int32_t slots[3] = { 0, 1, 2 };
        eg_plane* planes[3] = { p2, p1, pc };
        int ok = in && h1 && h2 && out && px && py && p1 && p2 && pc && plan_n(ctx, prefix, EG_STRUCTURE_HOST_SERIAL, n, 0, NULL, NULL, &h) == EG_OK &&
                 bind_planes(ctx, h, 3, slots, planes) == EG_OK;
        ok = ok && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, px, p1) == EG_OK && eg_launch(ctx, h, NULL) == EG_OK && eg_copy(ctx, p2, py) == EG_OK &&
             eg_record_end(ctx, NULL, &g) == EG_OK;
        if (!ok) reason_has(ctx, "(copies through plain host memory)"), (void)eg_record_abort(ctx);
        struct eg_graph_description d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        const int described = ok && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 3 && d.nodes[0].kind == EG_GNODE_COPY && d.nodes[0].side == EG_GSIDE_DEVICE &&
                              d.nodes[0].planes[0] == px && d.nodes[0].planes[1] == p1 && d.nodes[1].kind == EG_GNODE_LAUNCH && d.nodes[2].kind == EG_GNODE_COPY &&
                              d.nodes[2].planes[0] == p2 && d.nodes[2].planes[1] == py;
        eg_plane_free(ctx, p1), eg_plane_free(ctx, p2);    /* the graph holds the planes its copies read and write */
        int wrong = 0;
        for (int k = 0; ok && k < REPLAYS; ++k) {
            for (int64_t i = 0; i < n; ++i) in[i] = k + 0.5 * (double)(i % 1000);
            ok = cudaMemcpy(dx, in, bytes, cudaMemcpyHostToDevice) == cudaSuccess && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK &&
                 cudaMemcpy(out, dy, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
            int same = memcmp(h1, in, bytes) == 0;
            for (int64_t i = 0; i < n; ++i) same = same && out[i] == 2.0 * in[i] + 1.0;
            wrong += !same;
        }
        char what[240];
        snprintf(what, sizeof(what), "device -> plain host memory -> HOST launch -> device, recorded in a device graph: %d replays of %lld doubles on changing input "
                 "equal 2 x + 1", REPLAYS, (long long)n);
        check(ok && wrong == 0, what);
        check(described, "its description shows each copy through plain host memory as one COPY node over the caller's planes");
        if (g) eg_graph_free(ctx, g);
        eg_plan_free(ctx, h);
        eg_plane_free(ctx, px), eg_plane_free(ctx, py), eg_plane_free(ctx, pc);
        cudaFree(dx), cudaFree(dy);
        free(in), free(h1), free(h2), free(out);
    }
    eg_unit_free(ctx, prefix);
}

/* A tensor whose release is counted: what holds a plane of it is seen by when the count moves. */
struct counted_tensor {
    struct tensor t;
    int released;
};

static void count_release(struct DLManagedTensorVersioned* tensor) { ((struct counted_tensor*)tensor->manager_ctx)->released += 1; }

static eg_plane* wrap_counted(eg_ctx* ctx, struct counted_tensor* c, double* data, int64_t n, int cuda) {
    c->released = 0;
    eg_plane* p = wrap(ctx, &c->t, data, 1, n, 0, cuda, 0);
    c->t.managed.manager_ctx = c, c->t.managed.deleter = count_release;
    return p;
}

/* What a staged copy holds: the caller's plane, from the copy to the end of the graph, or of the recording that is dropped. The caller frees its
 * handles at once; the tensors are released once each, by eg_graph_free or eg_record_abort and not before. */
static void staged_copy_holds(eg_ctx* ctx) {
    enum { HN = 64 };
    double x[HN], in[HN], out[HN];
    for (int i = 0; i < HN; ++i) x[i] = in[i] = 0.25 * i - 3.0, out[i] = 0.0;
    double *dx = dev_doubles(x, HN), *dy = dev_doubles(NULL, HN);
    struct tensor tx, ty;
    eg_plane *px = wrap(ctx, &tx, dx, 1, HN, 0, 1, 0), *py = wrap(ctx, &ty, dy, 1, HN, 0, 1, 0);
    for (int dropped = 0; dropped < 2; ++dropped) {
        struct counted_tensor ti, to;
        eg_plane *pi = wrap_counted(ctx, &ti, in, HN, 0), *po = wrap_counted(ctx, &to, out, HN, 0);
        eg_graph* g = NULL;
        int ok = px && py && pi && po && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, pi, py) == EG_OK && eg_copy(ctx, px, po) == EG_OK &&
                 eg_plane_free(ctx, pi) == EG_OK && eg_plane_free(ctx, po) == EG_OK;
        if (dropped) {
            const int held = ti.released == 0 && to.released == 0;
            ok = eg_record_abort(ctx) == EG_OK && ok && held;
        } else {
            ok = ok && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK && memcmp(out, x, sizeof(x)) == 0;
            const int held = ti.released == 0 && to.released == 0;
            ok = g != NULL && eg_graph_free(ctx, g) == EG_OK && ok && held;
        }
        if (!(ti.released == 1 && to.released == 1)) printf("      released %d and %d times\n", ti.released, to.released);
        check(ok && ti.released == 1 && to.released == 1,
              dropped ? "plain host planes of copies in a recording, freed by the caller: each tensor is released once, by eg_record_abort"
                      : "plain host planes of copies in a graph, freed by the caller: the graph runs, and each tensor is released once, by eg_graph_free");
    }
    eg_plane_free(ctx, px), eg_plane_free(ctx, py);
    cudaFree(dx), cudaFree(dy);
}

/* A copy with plain host memory in a conditional arm or a WHILE body: the driver runs no host node there, so nothing can stage it, and it is refused
 * naming the plane and the way out; the recording goes on without it and ends as a graph that runs. In a fork branch the copy is staged as anywhere
 * else, and a HOST launch of another branch that reads its array is a race. */
static void staged_copy_places(eg_ctx* ctx, const char* dev_lib, const char* host_lib) {
    enum { HN = 64 };
    double x[HN], got[HN], h[2][HN] = { { 0 } };
    for (int i = 0; i < HN; ++i) x[i] = 0.25 * i - 3.0;
    double *dx = dev_doubles(x, HN), *dy = dev_doubles(NULL, HN);
    uint32_t one = 1, count = HN, *df = NULL, *dc = NULL;
    cudaMalloc((void**)&df, sizeof(one)), cudaMalloc((void**)&dc, sizeof(count));
    cudaMemcpy(df, &one, sizeof(one), cudaMemcpyHostToDevice), cudaMemcpy(dc, &count, sizeof(count), cudaMemcpyHostToDevice);
    struct tensor tx, ty, th[2], tf, tc, thc;
    eg_plane *px = wrap(ctx, &tx, dx, 1, HN, 0, 1, 0), *py = wrap(ctx, &ty, dy, 1, HN, 0, 1, 0), *pf = wrap_typed(ctx, &tf, df, kDLUInt, 32, 1, 1),
             *pc = wrap_typed(ctx, &tc, dc, kDLUInt, 32, 1, 1), *phc = wrap_typed(ctx, &thc, &count, kDLUInt, 32, 1, 0);
    eg_plane* ph[2] = { wrap(ctx, &th[0], h[0], 1, HN, 0, 0, 0), wrap(ctx, &th[1], h[1], 1, HN, 0, 0, 0) };
    eg_unit *dp = NULL, *prefix = NULL;
    eg_plan *a = NULL, *reader = NULL;
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane *a_planes[3] = { py, px, pc }, *reader_planes[3] = { ph[1], ph[0], phc };
    const int made = px && py && pf && pc && phc && ph[0] && ph[1] && load(ctx, dev_lib, "dprefix", 0xD6, &dp) == EG_OK && load(ctx, host_lib, "prefix", 0x92, &prefix) == EG_OK &&
                     plan_n(ctx, dp, EG_STRUCTURE_DEVICE, HN, 0, NULL, NULL, &a) == EG_OK && bind_planes(ctx, a, 3, slots, a_planes) == EG_OK &&
                     plan_n(ctx, prefix, EG_STRUCTURE_HOST_SERIAL, HN, 0, NULL, NULL, &reader) == EG_OK && bind_planes(ctx, reader, 3, slots, reader_planes) == EG_OK;
    check(made, "the plans of the rows on where a copy with plain host memory may stand are made");
    for (int loop = 0; loop < 2; ++loop) {
        struct eg_cond_desc c;
        memset(&c, 0, sizeof(c));
        c.struct_size = sizeof(c);
        c.kind = loop ? EG_COND_WHILE : EG_COND_IF;
        c.cell = pf;
        c.max_iters = loop ? 2 : 0;
        eg_graph* g = NULL;
        struct eg_graph_description d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        cudaMemset(dy, 0, sizeof(got));
        int ok = made && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &c) == EG_OK && eg_launch(ctx, a, NULL) == EG_OK &&
                 refused(eg_copy(ctx, px, ph[0]), EG_NOT_WRITTEN, ctx, "the host plane (dst) is not page-locked") && reason_has(ctx, "EG_MEM_PINNED") &&
                 refused(eg_copy(ctx, ph[0], px), EG_NOT_WRITTEN, ctx, "the host plane (src) is not page-locked") && reason_has(ctx, "EG_MEM_PINNED");
        check(ok, loop ? "a copy with plain host memory inside a WHILE body is refused NOT_WRITTEN, naming the plane and EG_MEM_PINNED, either way"
                       : "a copy with plain host memory inside a conditional arm is refused NOT_WRITTEN, naming the plane and EG_MEM_PINNED, either way");
        ok = eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_describe(ctx, g, &d) == EG_OK;
        int copies = 0, launches = 0;
        for (int i = 0; ok && i < d.n_nodes; ++i) copies += d.nodes[i].kind == EG_GNODE_COPY, launches += d.nodes[i].kind == EG_GNODE_LAUNCH;
        ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK && cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int i = 0; i < HN; ++i) ok = ok && got[i] == 2.0 * x[i] + 1.0;
        check(ok && copies == 0 && launches == 1, loop ? "after that refusal the WHILE and the recording end, the graph holds its launch and no copy, and it runs"
                                                       : "after that refusal the arm and the recording end, the graph holds its launch and no copy, and it runs");
        if (g) eg_graph_free(ctx, g);
        else (void)eg_record_abort(ctx);
    }
    eg_graph* g = NULL;
    int ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_copy(ctx, px, ph[0]) == EG_OK && eg_record_fork_branch(ctx) == EG_OK &&
             eg_copy(ctx, px, ph[1]) == EG_OK && eg_record_fork_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK && memcmp(h[0], x, sizeof(x)) == 0 && memcmp(h[1], x, sizeof(x)) == 0;
    if (g == NULL) (void)eg_record_abort(ctx);
    check(ok, "copies into plain host memory in the two branches of a fork: both arrays equal the source");
    if (g) eg_graph_free(ctx, g);
    ok = made && eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_copy(ctx, px, ph[0]) == EG_OK && eg_record_fork_branch(ctx) == EG_OK &&
         eg_launch(ctx, reader, NULL) == EG_OK && refused(eg_record_fork_end(ctx), EG_BAD_REQUEST, ctx, "of different branches");
    (void)eg_record_abort(ctx);
    check(ok, "a branch that copies into a plain array beside a branch whose HOST launch reads it: refused as a race");
    eg_plan_free(ctx, a), eg_plan_free(ctx, reader);
    eg_plane_free(ctx, px), eg_plane_free(ctx, py), eg_plane_free(ctx, pf), eg_plane_free(ctx, pc), eg_plane_free(ctx, phc), eg_plane_free(ctx, ph[0]), eg_plane_free(ctx, ph[1]);
    eg_unit_free(ctx, dp), eg_unit_free(ctx, prefix);
    cudaFree(dx), cudaFree(dy), cudaFree(df), cudaFree(dc);
}

/* ---- child graphs: a graph another library captured, recorded as one node ---- */

static int64_t stream_in_scope(eg_ctx* ctx);

/* What a "library" captures over: @p stream belongs to the test, as the graphs it makes do. */
enum { CN = 64 };

struct child_rig {
    eg_ctx* ctx;
    double *dx, *dy, *dz, *dw, *dv;     /* y = 2 x + 1 (a), the captured graph z = y, w = 2 z + 1 (b) */
    uint32_t *dc, *df;
    struct tensor t[7];
    eg_plane *px, *py, *pz, *pw, *pv, *pc, *pf;
    eg_unit* unit;
    eg_plan *a, *b;
    cudaStream_t stream;
};

static int child_rig_make(eg_ctx* ctx, const char* dev_lib, struct child_rig* r) {
    memset(r, 0, sizeof(*r));
    r->ctx = ctx;
    const uint32_t count = CN, one = 1;
    r->dx = dev_doubles(NULL, CN), r->dy = dev_doubles(NULL, CN), r->dz = dev_doubles(NULL, CN), r->dw = dev_doubles(NULL, CN), r->dv = dev_doubles(NULL, CN);
    int ok = cudaMalloc((void**)&r->dc, 4) == cudaSuccess && cudaMalloc((void**)&r->df, 4) == cudaSuccess && cudaMemcpy(r->dc, &count, 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(r->df, &one, 4, cudaMemcpyHostToDevice) == cudaSuccess && cudaStreamCreateWithFlags(&r->stream, cudaStreamNonBlocking) == cudaSuccess;
    r->px = wrap(ctx, &r->t[0], r->dx, 1, CN, 0, 1, 0), r->py = wrap(ctx, &r->t[1], r->dy, 1, CN, 0, 1, 0), r->pz = wrap(ctx, &r->t[2], r->dz, 1, CN, 0, 1, 0);
    r->pw = wrap(ctx, &r->t[3], r->dw, 1, CN, 0, 1, 0), r->pv = wrap(ctx, &r->t[4], r->dv, 1, CN, 0, 1, 0);
    r->pc = wrap_typed(ctx, &r->t[5], r->dc, kDLUInt, 32, 1, 1), r->pf = wrap_typed(ctx, &r->t[6], r->df, kDLUInt, 32, 1, 1);
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane *a_planes[3] = { r->py, r->px, r->pc }, *b_planes[3] = { r->pw, r->pz, r->pc };
    return ok && r->pf && load(ctx, dev_lib, "dprefix", 0xD6, &r->unit) == EG_OK && plan_n(ctx, r->unit, EG_STRUCTURE_DEVICE, CN, 0, NULL, NULL, &r->a) == EG_OK &&
           plan_n(ctx, r->unit, EG_STRUCTURE_DEVICE, CN, 0, NULL, NULL, &r->b) == EG_OK && bind_planes(ctx, r->a, 3, slots, a_planes) == EG_OK &&
           bind_planes(ctx, r->b, 3, slots, b_planes) == EG_OK;
}

static void child_rig_free(struct child_rig* r) {
    eg_plan_free(r->ctx, r->a), eg_plan_free(r->ctx, r->b);
    eg_unit_free(r->ctx, r->unit);
    eg_plane* all[7] = { r->px, r->py, r->pz, r->pw, r->pv, r->pc, r->pf };
    for (int i = 0; i < 7; ++i) eg_plane_free(r->ctx, all[i]);
    cudaFree(r->dx), cudaFree(r->dy), cudaFree(r->dz), cudaFree(r->dw), cudaFree(r->dv), cudaFree(r->dc), cudaFree(r->df);
    cudaStreamDestroy(r->stream);
}

/* The other library's capture: @p from copied to @p to. */
static cudaGraph_t captured_copy(struct child_rig* r, double* to, const double* from) {
    cudaGraph_t g = NULL;
    const int ok = cudaStreamBeginCapture(r->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess &&
                   cudaMemcpyAsync(to, from, CN * sizeof(double), cudaMemcpyDeviceToDevice, r->stream) == cudaSuccess && cudaStreamEndCapture(r->stream, &g) == cudaSuccess;
    return ok ? g : NULL;
}

static void nothing_to_do(void* user) { (void)user; }

/* A capture with a node no conditional or loop body holds: a host function, then the copy. */
static cudaGraph_t captured_host_node(struct child_rig* r, double* to, const double* from) {
    cudaGraph_t g = NULL;
    const int ok = cudaStreamBeginCapture(r->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess && cudaLaunchHostFunc(r->stream, nothing_to_do, NULL) == cudaSuccess &&
                   cudaMemcpyAsync(to, from, CN * sizeof(double), cudaMemcpyDeviceToDevice, r->stream) == cudaSuccess && cudaStreamEndCapture(r->stream, &g) == cudaSuccess;
    return ok ? g : NULL;
}

/* eg_record_child_graph of @p graph, which reads @p in and writes @p out. */
static eg_status record_child(eg_ctx* ctx, const void* graph, const char* name, eg_plane* in, eg_plane* out) {
    eg_plane* planes[2] = { in, out };
    const uint32_t access[2] = { EG_ACCESS_READ, EG_ACCESS_WRITE };
    struct eg_child_graph_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.graph = (uint64_t)(uintptr_t)graph;
    d.name = name;
    d.planes = planes;
    d.access = access;
    d.n_planes = 2;
    return eg_record_child_graph(ctx, &d);
}

static void child_input(struct child_rig* r, int k, double* x) {
    for (int i = 0; i < CN; ++i) x[i] = k + 0.25 * i;
    cudaMemcpy(r->dx, x, CN * sizeof(double), cudaMemcpyHostToDevice);
}

/* @p replays of @p g on changing input: how many left another w than @p a x + @p b. */
static int child_wrong(struct child_rig* r, eg_graph* g, int replays, double a, double b) {
    double x[CN], w[CN];
    int wrong = 0;
    for (int k = 0; k < replays; ++k) {
        child_input(r, k, x);
        int same = eg_graph_launch(r->ctx, g) == EG_OK && eg_sync(r->ctx) == EG_OK && cudaMemcpy(w, r->dw, sizeof(w), cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int i = 0; i < CN; ++i) same = same && w[i] == a * x[i] + b;
        wrong += !same;
    }
    return wrong;
}

/* The node in a chain, in a fork and in an arm; its description; the caller's graph destroyed as soon as the call returns. */
static void child_graph_nodes(struct child_rig* r) {
    eg_ctx* ctx = r->ctx;
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    cudaGraph_t copy = captured_copy(r, r->dz, r->dy);
    eg_graph* g = NULL;
    int ok = copy && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, r->a, NULL) == EG_OK && record_child(ctx, copy, "library", r->py, r->pz) == EG_OK;
    ok = ok && cudaGraphDestroy(copy) == cudaSuccess && eg_launch(ctx, r->b, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    if (!ok) reason_has(ctx, "(a child graph between two launches)");
    check(ok && child_wrong(r, g, 200, 4.0, 3.0) == 0,
          "launch, child graph, launch: 200 replays on changing input equal 4 x + 3, the caller's graph destroyed when the call returned");
    ok = ok && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 3 && d.nodes[1].kind == EG_GNODE_CHILD && d.nodes[1].side == EG_GSIDE_DEVICE && d.nodes[1].unit &&
         strcmp(d.nodes[1].unit, "library") == 0 && d.nodes[1].n_planes == 2 && d.nodes[1].planes[0] == r->py && d.nodes[1].access[0] == EG_ACCESS_READ &&
         d.nodes[1].planes[1] == r->pz && d.nodes[1].access[1] == EG_ACCESS_WRITE && d.nodes[0].level < d.nodes[1].level && d.nodes[1].level < d.nodes[2].level;
    check(ok, "its description: one CHILD node on the device by its name, reading and writing the declared planes, after the launch before it and before the one after it");
    int32_t can = -1;
    ok = g && eg_graph_node_toggleable(ctx, g, 1, &can) == EG_OK && can == 0 && refused(eg_graph_node_enable(ctx, g, 1, 0), EG_NOT_WRITTEN, ctx, "a child graph");
    check(ok, "eg_graph_node_enable of a child graph: not toggleable, refused NOT_WRITTEN by name");
    eg_graph_free(ctx, g);

    cudaGraph_t left = captured_copy(r, r->dz, r->dx), right = captured_copy(r, r->dv, r->dx);
    g = NULL;
    ok = left && right && eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && record_child(ctx, left, "left", r->px, r->pz) == EG_OK && eg_record_fork_branch(ctx) == EG_OK &&
         record_child(ctx, right, "right", r->px, r->pv) == EG_OK && eg_record_fork_end(ctx) == EG_OK && eg_launch(ctx, r->b, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    if (g == NULL) (void)eg_record_abort(ctx);
    int same = ok && child_wrong(r, g, 20, 2.0, 1.0) == 0;
    double x[CN], v[CN];
    cudaMemcpy(x, r->dx, sizeof(x), cudaMemcpyDeviceToHost), cudaMemcpy(v, r->dv, sizeof(v), cudaMemcpyDeviceToHost);
    check(same && memcmp(x, v, sizeof(x)) == 0, "child graphs in the two branches of a fork: both run at each of 20 replays, before the launch after the join");
    if (g) eg_graph_free(ctx, g);
    cudaGraphDestroy(right);
    right = captured_copy(r, r->dy, r->dz);
    ok = right && eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && record_child(ctx, left, "left", r->px, r->pz) == EG_OK && eg_record_fork_branch(ctx) == EG_OK &&
         record_child(ctx, right, "right", r->pz, r->py) == EG_OK && refused(eg_record_fork_end(ctx), EG_BAD_REQUEST, ctx, "race between node 2 (child graph 'left') slot 'planes[1]'");
    (void)eg_record_abort(ctx);
    check(ok, "a child graph that reads what one in another branch writes: eg_record_fork_end refuses the race naming both nodes");

    struct eg_cond_desc c;
    memset(&c, 0, sizeof(c));
    c.struct_size = sizeof(c), c.kind = EG_COND_IF, c.cell = r->pf;
    g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, r->px, r->py) == EG_OK && eg_record_cond_begin(ctx, &c) == EG_OK && record_child(ctx, left, "left", r->px, r->pz) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK && eg_launch(ctx, r->b, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    if (g == NULL) (void)eg_record_abort(ctx);
    ok = ok && child_wrong(r, g, 5, 2.0, 1.0) == 0;
    const uint32_t off = 0, on = 1;
    double before[CN], after[CN];
    ok = ok && cudaMemcpy(before, r->dw, sizeof(before), cudaMemcpyDeviceToHost) == cudaSuccess && cudaMemcpy(r->df, &off, 4, cudaMemcpyHostToDevice) == cudaSuccess;
    child_input(r, 77, x);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK && cudaMemcpy(after, r->dw, sizeof(after), cudaMemcpyDeviceToHost) == cudaSuccess && memcmp(before, after, sizeof(after)) == 0;
    cudaMemcpy(r->df, &on, 4, cudaMemcpyHostToDevice);
    check(ok, "a child graph in an IF arm: it runs when the flag is set and not when it is clear");
    if (g) eg_graph_free(ctx, g);
    cudaGraphDestroy(left), cudaGraphDestroy(right);
}

/* What the driver does not take: refused by name before the recording changes, which goes on and replays without the graph. */
static void child_graph_refusals(struct child_rig* r) {
    eg_ctx* ctx = r->ctx;
    cudaGraph_t copy = captured_copy(r, r->dz, r->dy), allocs = NULL, frees = NULL, conditional = NULL, empty = NULL, host = captured_host_node(r, r->dz, r->dy);
    cudaGraphExec_t exec = NULL;
    void* inside = NULL; /* allocated by one graph, freed by the next */
    int ok = copy && host && cudaGraphInstantiate(&exec, copy, 0) == cudaSuccess && cudaStreamBeginCapture(r->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess &&
             cudaMallocAsync(&inside, 64, r->stream) == cudaSuccess && cudaStreamEndCapture(r->stream, &allocs) == cudaSuccess &&
             cudaStreamBeginCapture(r->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess && cudaFreeAsync(inside, r->stream) == cudaSuccess && cudaStreamEndCapture(r->stream, &frees) == cudaSuccess;
    cudaGraphConditionalHandle handle;
    struct cudaGraphNodeParams p;
    memset(&p, 0, sizeof(p));
    ok = ok && cudaGraphCreate(&conditional, 0) == cudaSuccess && cudaGraphConditionalHandleCreate(&handle, conditional, 1, cudaGraphCondAssignDefault) == cudaSuccess;
    p.type = cudaGraphNodeTypeConditional;
    p.conditional.handle = handle, p.conditional.type = cudaGraphCondTypeIf, p.conditional.size = 1;
    cudaGraphNode_t node;
    ok = ok && cudaGraphAddNode(&node, conditional, NULL, 0, &p) == cudaSuccess && cudaGraphCreate(&empty, 0) == cudaSuccess && cudaGraphDestroy(empty) == cudaSuccess;
    check(ok, "child graph refusals: an executable graph and graphs with an allocation, a free, a conditional, a host node and a destroyed one are made");
    const struct { const void* graph; eg_status status; const char *reason, *what; } rows[5] = {
        { exec, EG_BAD_REQUEST, "child graph 'library': the handle is not a graph the driver can add as a child (it is an executable graph); pass the captured graph", "a child graph given as its executable graph: BAD_REQUEST by name" },
        { allocs, EG_NOT_WRITTEN, "child graph 'library' holds a memory allocation node, which the driver does not take inside a child graph", "a child graph that allocates: NOT_WRITTEN naming the node" },
        { frees, EG_NOT_WRITTEN, "child graph 'library' holds a memory free node, which the driver does not take inside a child graph", "a child graph that frees: NOT_WRITTEN naming the node" },
        { conditional, EG_NOT_WRITTEN, "child graph 'library' holds a conditional node, which the driver does not take inside a child graph", "a child graph with a conditional: NOT_WRITTEN naming the node" },
        { empty, EG_BAD_REQUEST, "child graph 'library': the handle is not a graph the driver can add as a child (the driver knows no graph by it", "a child graph that was destroyed: BAD_REQUEST by name" } };
    for (int i = 0; i < 5; ++i) {
        eg_graph* g = NULL;
        struct eg_graph_description d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        int named = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, r->a, NULL) == EG_OK && refused(record_child(ctx, rows[i].graph, "library", r->py, r->pz), rows[i].status, ctx, rows[i].reason);
        /* the recording is as before the call: it takes the copy instead, and the handle may be declared over anything */
        named = named && eg_copy(ctx, r->py, r->pz) == EG_OK && eg_launch(ctx, r->b, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 3;
        named = named && child_wrong(r, g, 2, 4.0, 3.0) == 0;
        if (g == NULL) (void)eg_record_abort(ctx);
        check(named, rows[i].what);
        if (g) eg_graph_free(ctx, g);
    }
    struct eg_cond_desc c;
    memset(&c, 0, sizeof(c));
    c.struct_size = sizeof(c), c.kind = EG_COND_IF, c.cell = r->pf;
    eg_graph* g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &c) == EG_OK && eg_launch(ctx, r->a, NULL) == EG_OK &&
         refused(record_child(ctx, host, "library", r->py, r->pz), EG_NOT_WRITTEN, ctx, "child graph 'library' holds a node of type 'host', which a conditional or loop body cannot hold; record it outside the conditional") &&
         eg_record_cond_end(ctx) == EG_OK && record_child(ctx, host, "library", r->py, r->pz) == EG_OK && eg_launch(ctx, r->b, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    if (g == NULL) (void)eg_record_abort(ctx);
    check(ok && child_wrong(r, g, 3, 4.0, 3.0) == 0, "a child graph with a host node: refused NOT_WRITTEN inside a conditional arm, and it runs recorded after the arm");
    if (g) eg_graph_free(ctx, g);
    double plain[CN] = { 0 };
    struct tensor th;
    eg_plane* ph = wrap(ctx, &th, plain, 1, CN, 0, 0, 0);
    ok = ph && eg_record_begin(ctx) == EG_OK && refused(record_child(ctx, copy, "library", r->py, ph), EG_BAD_REQUEST, ctx, "child graph 'library': plane 'planes[1]' is not memory of this context's device 0; a graph another library captured works on arrays of the card it runs on") && eg_record_abort(ctx) == EG_OK;
    check(ok, "a child graph declared over host memory: BAD_REQUEST naming the plane");
    eg_plane_free(ctx, ph);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(copy), cudaGraphDestroy(allocs), cudaGraphDestroy(frees), cudaGraphDestroy(conditional), cudaGraphDestroy(host);
}

/* One handle, one set of memory, for as long as a live graph or the open recording holds it; and the planes a node holds. */
static void child_graph_memory(struct child_rig* r) {
    static const char* const moved = "child graph 'library': this graph was declared before over other arrays (planes[";
    eg_ctx* ctx = r->ctx;
    cudaGraph_t copy = captured_copy(r, r->dz, r->dy);
    eg_graph* g = NULL;
    int ok = copy && eg_record_begin(ctx) == EG_OK && record_child(ctx, copy, "library", r->py, r->pz) == EG_OK && refused(record_child(ctx, copy, "library", r->py, r->pv), EG_BAD_REQUEST, ctx, moved) &&
             record_child(ctx, copy, "library", r->py, r->pz) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    check(ok, "one driver graph recorded twice over its memory, and refused BAD_REQUEST over other memory in the same recording");
    ok = g && eg_record_begin(ctx) == EG_OK && refused(record_child(ctx, copy, "library", r->pv, r->pz), EG_BAD_REQUEST, ctx, moved) && eg_record_abort(ctx) == EG_OK;
    check(ok, "a driver graph a live graph holds, recorded over other memory in another recording: refused BAD_REQUEST");
    ok = eg_graph_free(ctx, g) == EG_OK && eg_record_begin(ctx) == EG_OK && record_child(ctx, copy, "library", r->pv, r->pz) == EG_OK && eg_record_abort(ctx) == EG_OK && eg_record_begin(ctx) == EG_OK &&
         record_child(ctx, copy, "library", r->py, r->pv) == EG_OK && eg_record_abort(ctx) == EG_OK;
    check(ok, "after eg_graph_free, and after eg_record_abort, the driver graph may be declared over other memory");
    for (int dropped = 0; dropped < 2; ++dropped) {
        struct counted_tensor ti, to;
        eg_plane *pi = wrap_counted(ctx, &ti, r->dy, CN, 1), *po = wrap_counted(ctx, &to, r->dz, CN, 1);
        g = NULL;
        ok = pi && po && eg_record_begin(ctx) == EG_OK && record_child(ctx, copy, "library", pi, po) == EG_OK && eg_plane_free(ctx, pi) == EG_OK && eg_plane_free(ctx, po) == EG_OK;
        if (!dropped) ok = ok && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
        const int held = ti.released == 0 && to.released == 0;
        ok = (dropped ? eg_record_abort(ctx) : eg_graph_free(ctx, g)) == EG_OK && ok && held && ti.released == 1 && to.released == 1;
        check(ok, dropped ? "the planes of a child graph, freed by the caller: each tensor is released once, by eg_record_abort"
                          : "the planes of a child graph, freed by the caller: the graph runs, and each tensor is released once, by eg_graph_free");
    }
    {   /* a capture the driver gives up (a wait for its stream does that): eg_record_end is a FAULT that has ended the recording and dropped what it held */
        struct counted_tensor ti, to;
        eg_plane *pi = wrap_counted(ctx, &ti, r->dy, CN, 1), *po = wrap_counted(ctx, &to, r->dz, CN, 1);
        g = NULL;
        ok = pi && po && eg_record_begin(ctx) == EG_OK && record_child(ctx, copy, "library", pi, po) == EG_OK && eg_plane_free(ctx, pi) == EG_OK && eg_plane_free(ctx, po) == EG_OK &&
             cudaStreamSynchronize((cudaStream_t)stream_in_scope(ctx)) != cudaSuccess;
        (void)cudaGetLastError();
        ok = ok && refused(eg_record_end(ctx, NULL, &g), EG_FAULT, ctx, "eg_record_end: the device capture failed") && g == NULL && ti.released == 1 && to.released == 1;
        ok = ok && eg_record_begin(ctx) == EG_OK && record_child(ctx, copy, "library", r->pv, r->pz) == EG_OK && eg_record_abort(ctx) == EG_OK;
        check(ok, "a recording with a child graph whose capture the driver gave up: FAULT, its planes released once, and the driver graph free for other memory");
    }
    cudaGraphDestroy(copy);
}

/* A recording ended with EG_RECORD_DIFF captures its calls again, after the caller destroyed its graph. */
static void child_graph_second_capture(struct child_rig* r) {
    eg_ctx* ctx = r->ctx;
    cudaGraph_t copy = captured_copy(r, r->dz, r->dy);
    struct eg_record_end_desc ed;
    memset(&ed, 0, sizeof(ed));
    ed.struct_size = sizeof(ed), ed.flags = EG_RECORD_DIFF;
    eg_graph* g = NULL;
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    int ok = copy && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, r->px, r->py) == EG_OK && record_child(ctx, copy, "library", r->py, r->pz) == EG_OK && cudaGraphDestroy(copy) == cudaSuccess &&
             eg_copy(ctx, r->pz, r->pw) == EG_OK && eg_record_end(ctx, &ed, &g) == EG_OK;
    if (!ok) reason_has(ctx, "(a child graph in an EG_RECORD_DIFF recording)"), (void)eg_record_abort(ctx);
    ok = ok && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 3 && d.nodes[1].kind == EG_GNODE_CHILD;
    check(ok && child_wrong(r, g, 20, 1.0, 0.0) == 0, "a child graph in a recording ended with EG_RECORD_DIFF: the second capture adds the door's clone, and 20 replays equal the input");
    if (g) eg_graph_free(ctx, g);
}

static void child_graphs_device(eg_ctx* ctx, const char* dev_lib) {
    struct child_rig r;
    const int made = child_rig_make(ctx, dev_lib, &r);
    check(made, "child graph rows: the planes, plans and stream are made");
    if (made) {
        child_graph_nodes(&r);
        child_graph_refusals(&r);
        child_graph_memory(&r);
        child_graph_second_capture(&r);
    }
    child_rig_free(&r);
}

/* ---- per-launch block and device capacity ---- */

/* The threads per block of the one kernel node of @p graph (read off the driver's graph); 0 when it is not one kernel. */
static unsigned graph_block(eg_ctx* ctx, eg_graph* graph) {
    /* the kernel was loaded through the driver, so the runtime cannot read its node: ask the driver, loaded as the library does */
    typedef CUresult (*get_params_fn)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS*);
    void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    get_params_fn get_params = NULL;
    if (driver) *(void**)(&get_params) = dlsym(driver, "cuGraphKernelNodeGetParams");
    uint64_t raw = 0;
    size_t n = 0;
    cudaGraphNode_t node[8];
    CUDA_KERNEL_NODE_PARAMS kp;
    if (get_params == NULL || eg_graph_driver_graph(ctx, graph, &raw) != EG_OK || cudaGraphGetNodes((cudaGraph_t)raw, NULL, &n) != cudaSuccess || n != 1 ||
        cudaGraphGetNodes((cudaGraph_t)raw, node, &n) != cudaSuccess || get_params((CUgraphNode)node[0], &kp) != CUDA_SUCCESS)
        return 0;
    return kp.blockDimX;
}

static void device_block_and_capacity(eg_ctx* ctx, const char* dev_lib) {
    enum { BN = 5000 };
    eg_unit* dp = NULL;
    check(load(ctx, dev_lib, "dprefix", 0xD6, &dp) == EG_OK, "eg_unit_load dprefix for a per-launch block and the device capacity");
    if (dp == NULL) return;
    static double x[BN], got[BN];
    for (int i = 0; i < BN; ++i) x[i] = 0.5 * i - 100.0;
    uint32_t count = BN, *dc = NULL;
    double *dx = dev_doubles(x, BN), *d1 = dev_doubles(NULL, BN);
    int ok = cuda_ok(cudaMalloc((void**)&dc, sizeof(count)), "cudaMalloc count") && cuda_ok(cudaMemcpy(dc, &count, sizeof(count), cudaMemcpyHostToDevice), "cudaMemcpy count");
    struct tensor tx, t1, tc;
    eg_plane *px = wrap(ctx, &tx, dx, 1, BN, 0, 1, 0), *p1 = wrap(ctx, &t1, d1, 1, BN, 0, 1, 0), *pc = wrap_typed(ctx, &tc, dc, kDLUInt, 32, 1, 1);
    eg_plan* a = NULL;
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane* a_planes[3] = { p1, px, pc };
    ok = ok && px && p1 && pc && plan_n(ctx, dp, EG_STRUCTURE_DEVICE, BN, 0, NULL, NULL, &a) == EG_OK && bind_planes(ctx, a, 3, slots, a_planes) == EG_OK;
    check(ok, "block and capacity: a device plan of 5000 samples made and bound");
    if (!ok) return;
    eg_graph *plain = NULL, *narrow = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, a, NULL) == EG_OK && eg_record_end(ctx, NULL, &plain) == EG_OK && eg_record_begin(ctx) == EG_OK &&
         eg_launch_block(ctx, a, 32, NULL) == EG_OK && eg_record_end(ctx, NULL, &narrow) == EG_OK;
    const unsigned block_plain = ok ? graph_block(ctx, plain) : 0, block_narrow = ok ? graph_block(ctx, narrow) : 0;
    if (!(ok && block_narrow == 32 && block_plain != 0 && block_plain != 32)) printf("      blocks: ok %d, plain %u, narrow %u\n", ok, block_plain, block_narrow);
    check(ok && block_narrow == 32 && block_plain != 0 && block_plain != 32,
          "eg_launch_block recorded in a device recording captures the kernel with 32 threads per block; a plain eg_launch of the same plan keeps the unit's own block");
    cudaMemset(d1, 0, sizeof(got));
    cudaDeviceSynchronize();
    ok = ok && eg_launch_block(ctx, a, 64, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, d1, sizeof(got), cudaMemcpyDeviceToHost);
    int same = 1;
    for (int i = 0; i < BN; ++i) same = same && got[i] == 2.0 * x[i] + 1.0;
    check(ok && same, "an eager eg_launch_block of 64 threads writes the same values as the closed form 2 x + 1 over all 5000 samples");
    ok = eg_launch_block(ctx, a, 0, NULL) == EG_BAD_REQUEST && reason_has(ctx, "block 0") && eg_launch_block(ctx, a, 1u << 20, NULL) == EG_BAD_REQUEST && reason_has(ctx, "most threads");
    check(ok, "a block of 0 or above the kernel's thread limit is refused BAD_REQUEST by name");
    int device = 0, sms = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    int64_t resident = 0, wave = 0;
    ok = eg_plan_device_capacity(ctx, a, &resident, &wave) == EG_OK && sms > 0 && resident > 0 && resident % sms == 0 && resident <= (int64_t)sms * 2048 && wave > 0 && wave <= resident;
    check(ok, "eg_plan_device_capacity: the resident samples are a whole number per SM within the SM's thread limit and the wave never exceeds them");
    if (plain) eg_graph_free(ctx, plain);
    if (narrow) eg_graph_free(ctx, narrow);
    eg_plan_free(ctx, a);
    eg_plane_free(ctx, px), eg_plane_free(ctx, p1), eg_plane_free(ctx, pc);
    eg_unit_free(ctx, dp);
    cudaFree(dx), cudaFree(d1), cudaFree(dc);
}

/* ---- a kDLCUDAHost tensor from another producer, wrapped on a device context ---- */

static void wrapped_cuda_host_tensor(eg_ctx* ctx) {
    enum { HN = 64 };
    double *hp = NULL, x[HN], got[HN];
    for (int i = 0; i < HN; ++i) x[i] = 0.5 * i - 3.0;
    double *dx = dev_doubles(x, HN), *dy = dev_doubles(NULL, HN);
    int ok = cuda_ok(cudaMallocHost((void**)&hp, sizeof(x)), "cudaMallocHost for the foreign tensor");
    struct tensor th;
    memset(&th, 0, sizeof(th));
    th.shape[0] = HN;
    th.managed.version.major = DLPACK_MAJOR_VERSION;
    th.managed.dl_tensor.data = hp;
    th.managed.dl_tensor.device.device_type = kDLCUDAHost;    /* what another producer states for page-locked memory */
    th.managed.dl_tensor.ndim = 1;
    th.managed.dl_tensor.dtype.code = kDLFloat;
    th.managed.dl_tensor.dtype.bits = 64;
    th.managed.dl_tensor.dtype.lanes = 1;
    th.managed.dl_tensor.shape = th.shape;
    struct tensor tx, ty;
    eg_plane *pin = NULL, *px = wrap(ctx, &tx, dx, 1, HN, 0, 1, 0), *py = wrap(ctx, &ty, dy, 1, HN, 0, 1, 0);
    ok = ok && px && py && eg_plane_wrap(ctx, &th.managed, &pin) == EG_OK && pin != NULL;
    check(ok, "eg_plane_wrap of a kDLCUDAHost tensor (device id 0) on a device context is accepted as page-locked host memory");
    cudaDeviceSynchronize();    /* settle the zero fill of dy first */
    ok = ok && eg_copy(ctx, px, pin) == EG_OK && eg_copy(ctx, pin, py) == EG_OK && eg_sync(ctx) == EG_OK &&
         cuda_ok(cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost), "cudaMemcpy back");
    ok = ok && memcmp(got, x, sizeof(x)) == 0 && memcmp(hp, x, sizeof(x)) == 0;
    check(ok, "device -> wrapped page-locked tensor -> device copies equal the source bitwise, the host side readable in place");
    memset(got, 0, sizeof(got));
    cudaMemset(dy, 0, sizeof(got));
    cudaDeviceSynchronize();
    eg_graph* g = NULL;
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, px, pin) == EG_OK && eg_copy(ctx, pin, py) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK &&
         eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK && cuda_ok(cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost), "cudaMemcpy replay");
    check(ok && memcmp(got, x, sizeof(x)) == 0, "the wrapped page-locked plane passes a graph's pinned-memory check: the same two copies recorded and replayed");
    struct DLManagedTensorVersioned* exported = NULL;
    check(ok && eg_plane_dlpack(ctx, pin, &exported) == EG_OK && exported->dl_tensor.device.device_type == kDLCUDAHost,
          "its export states kDLCUDAHost again, as a plane eagle made would");
    if (exported && exported->deleter) exported->deleter(exported);
    if (g) eg_graph_free(ctx, g);
    eg_plane_free(ctx, pin), eg_plane_free(ctx, px), eg_plane_free(ctx, py);
    cudaFreeHost(hp), cudaFree(dx), cudaFree(dy);
}

/* ---- host<->device copies in a device recording ---- */

/* H2D copy of x -> launch (p1 = 2 x + 1) -> D2H copy of p1, recorded and replayed twice with the host input changed between the replays, against the same
 * sequence done eagerly (bitwise); a graph ended with EG_RECORD_DIFF that holds such a copy ends and replays; the description shows the copies as COPY nodes over the host and device planes. */
static void host_device_copies(eg_ctx* ctx, const char* dev_lib) {
    enum { HN = 64 };
    eg_unit* dp = NULL;
    check(load(ctx, dev_lib, "dprefix", 0xD6, &dp) == EG_OK, "eg_unit_load dprefix for host<->device copies in a device graph");
    if (dp == NULL) return;
    double *hx = NULL, *hy = NULL;
    double want[2][HN];
    double *dx = dev_doubles(NULL, HN), *d1 = dev_doubles(NULL, HN);
    uint32_t count = HN, *dc = NULL;
    int ok = cuda_ok(cudaMallocHost((void**)&hx, sizeof(double) * HN), "cudaMallocHost in") && cuda_ok(cudaMallocHost((void**)&hy, sizeof(double) * HN), "cudaMallocHost out") &&
             cuda_ok(cudaMalloc((void**)&dc, sizeof(count)), "cudaMalloc count") && cuda_ok(cudaMemcpy(dc, &count, sizeof(count), cudaMemcpyHostToDevice), "cudaMemcpy count");
    struct tensor thx, thy, tdx, td1, tc;
    eg_plane *phx = ok ? wrap(ctx, &thx, hx, 1, HN, 0, 0, 0) : NULL, *phy = ok ? wrap(ctx, &thy, hy, 1, HN, 0, 0, 0) : NULL;
    eg_plane *pdx = wrap(ctx, &tdx, dx, 1, HN, 0, 1, 0), *pd1 = wrap(ctx, &td1, d1, 1, HN, 0, 1, 0), *pc = wrap_typed(ctx, &tc, dc, kDLUInt, 32, 1, 1);
    eg_plan* a = NULL;
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane* a_planes[3] = { pd1, pdx, pc };
    ok = ok && phx && phy && pdx && pd1 && pc && plan_n(ctx, dp, EG_STRUCTURE_DEVICE, HN, 0, NULL, NULL, &a) == EG_OK && bind_planes(ctx, a, 3, slots, a_planes) == EG_OK;
    check(ok, "host<->device copies: a pinned pair, device planes and a plan made");
    if (!ok) return;
    double inputs[2][HN];
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < HN; ++i) inputs[k][i] = 0.25 * i - 3.0 + 10.0 * k;
    for (int k = 0; k < 2; ++k) {    /* the eager sequence, once per input */
        memcpy(hx, inputs[k], sizeof(inputs[k]));
        ok = ok && eg_copy(ctx, phx, pdx) == EG_OK && eg_launch(ctx, a, NULL) == EG_OK && eg_copy(ctx, pd1, phy) == EG_OK && eg_sync(ctx) == EG_OK;
        memcpy(want[k], hy, sizeof(want[k]));
    }
    check(ok && want[0][1] == 2.0 * inputs[0][1] + 1.0 && want[1][5] == 2.0 * inputs[1][5] + 1.0, "an eager host->device copy, a launch and a device->host copy give the closed form");
    memset(hy, 0, sizeof(double) * HN);
    eg_graph* g = NULL;
    ok = eg_record_begin(ctx) == EG_OK;
    ok = ok && eg_copy(ctx, phx, pdx) == EG_OK && eg_launch(ctx, a, NULL) == EG_OK && eg_copy(ctx, pd1, phy) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    for (int k = 0; ok && k < 2; ++k) {    /* a replay reads the host input as it is when the graph runs */
        memcpy(hx, inputs[k], sizeof(inputs[k]));
        ok = eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK && memcmp(hy, want[k], sizeof(want[k])) == 0;
    }
    check(ok, "H2D copy -> launch -> D2H copy recorded in a device graph and replayed twice on changing host input: the host output equals the eager sequence, bitwise");
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    ok = ok && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 3 && d.nodes[0].kind == EG_GNODE_COPY && d.nodes[0].planes[0] == phx && d.nodes[0].planes[1] == pdx &&
         d.nodes[2].kind == EG_GNODE_COPY && d.nodes[2].planes[0] == pd1 && d.nodes[2].planes[1] == phy;
    check(ok, "eg_graph_describe: the host->device and device->host copies are COPY nodes over their host and device planes");
    ok = ok && strcmp(d.nodes[0].plane_names[0], "src") == 0 && strcmp(d.nodes[0].plane_names[1], "dst") == 0 && d.nodes[0].side == EG_GSIDE_DEVICE &&
         d.nodes[0].plane_dtype[0] == (kDLFloat | 64u << 8 | 1u << 16) && d.nodes[0].plane_shape[0][0] == HN && d.nodes[1].kind == EG_GNODE_LAUNCH &&
         d.nodes[1].side == EG_GSIDE_DEVICE && d.nodes[2].side == EG_GSIDE_DEVICE;
    check(ok, "eg_graph_describe: a copy between host and device planes is queued on the stream (side DEVICE) and names its src and dst planes by dtype and shape");
    eg_graph_free(ctx, g);
    ok = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, phx, pdx) == EG_OK;
    eg_graph* diff = NULL;
    struct eg_record_end_desc ed;
    memset(&ed, 0, sizeof(ed));
    ed.struct_size = sizeof(ed);
    ed.flags = EG_RECORD_DIFF;
    check(ok && eg_record_end(ctx, &ed, &diff) == EG_OK && eg_graph_launch(ctx, diff) == EG_OK && eg_sync(ctx) == EG_OK && eg_graph_free(ctx, diff) == EG_OK,
          "a graph ended with EG_RECORD_DIFF that holds a host->device copy ends and replays (its reverse is rowed in graph_reverse_test)");
    eg_plan_free(ctx, a);
    eg_plane_free(ctx, phx), eg_plane_free(ctx, phy), eg_plane_free(ctx, pdx), eg_plane_free(ctx, pd1), eg_plane_free(ctx, pc);
    eg_unit_free(ctx, dp);
    cudaFreeHost(hx), cudaFreeHost(hy), cudaFree(dx), cudaFree(d1), cudaFree(dc);
}

/* ---- checked units on a device context ---- */


enum { DS_LEN = 8, DS_GUARD = 2, DS_MAX = 5000 };

/* One run of "dscat" / "dscatp": host mirrors of the device planes; acc sits between guard cells that must never change. */
struct dscat_rig {
    int32_t idx[DS_MAX], jdx[DS_MAX];
    double val[DS_MAX], tbl[DS_LEN], buf[DS_LEN + 2 * DS_GUARD];
    void *d_idx, *d_jdx, *d_val, *d_buf, *d_tbl;
    struct tensor t[5];
    eg_plane* p[5];
    eg_plan* plan;
    int n;
};

static void dscat_reset(struct dscat_rig* r) {
    for (int i = 0; i < r->n; ++i) r->idx[i] = (3 * i) % DS_LEN, r->jdx[i] = (5 * i + 1) % DS_LEN, r->val[i] = 0.5 + 0.125 * i;
    for (int i = 0; i < DS_LEN; ++i) r->tbl[i] = 1.0 + 0.25 * i;
    for (int i = 0; i < DS_LEN + 2 * DS_GUARD; ++i) r->buf[i] = (i < DS_GUARD || i >= DS_LEN + DS_GUARD) ? -7.5 : 0.0;
}

/* Copy the host mirrors to the device, settled before the context reads them. */
static int dscat_up(struct dscat_rig* r) {
    int ok = cuda_ok(cudaMemcpy(r->d_idx, r->idx, sizeof(int32_t) * (size_t)r->n, cudaMemcpyHostToDevice), "cudaMemcpy idx");
    ok = ok && cuda_ok(cudaMemcpy(r->d_jdx, r->jdx, sizeof(int32_t) * (size_t)r->n, cudaMemcpyHostToDevice), "cudaMemcpy jdx");
    ok = ok && cuda_ok(cudaMemcpy(r->d_val, r->val, sizeof(double) * (size_t)r->n, cudaMemcpyHostToDevice), "cudaMemcpy val");
    ok = ok && cuda_ok(cudaMemcpy(r->d_tbl, r->tbl, sizeof(r->tbl), cudaMemcpyHostToDevice), "cudaMemcpy tbl");
    ok = ok && cuda_ok(cudaMemcpy(r->d_buf, r->buf, sizeof(r->buf), cudaMemcpyHostToDevice), "cudaMemcpy acc");
    return ok && cuda_ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

static int dscat_down(struct dscat_rig* r) {
    return cuda_ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize") && cuda_ok(cudaMemcpy(r->buf, r->d_buf, sizeof(r->buf), cudaMemcpyDeviceToHost), "cudaMemcpy acc back");
}

static int dscat_guards_hold(const struct dscat_rig* r) {
    for (int i = 0; i < DS_GUARD; ++i)
        if (r->buf[i] != -7.5 || r->buf[DS_LEN + DS_GUARD + i] != -7.5) return 0;
    return 1;
}

static int dscat_make(eg_ctx* ctx, struct dscat_rig* r, eg_unit* unit, int n) {
    r->n = n;
    dscat_reset(r);
    if (!(cuda_ok(cudaMalloc(&r->d_idx, sizeof(int32_t) * DS_MAX), "cudaMalloc idx") && cuda_ok(cudaMalloc(&r->d_jdx, sizeof(int32_t) * DS_MAX), "cudaMalloc jdx") &&
          cuda_ok(cudaMalloc(&r->d_val, sizeof(double) * DS_MAX), "cudaMalloc val") && cuda_ok(cudaMalloc(&r->d_tbl, sizeof(r->tbl)), "cudaMalloc tbl") &&
          cuda_ok(cudaMalloc(&r->d_buf, sizeof(r->buf)), "cudaMalloc acc") && dscat_up(r)))
        return 0;
    r->p[0] = wrap_typed(ctx, &r->t[0], r->d_idx, kDLInt, 32, n, 1);
    r->p[1] = wrap_typed(ctx, &r->t[1], r->d_jdx, kDLInt, 32, n, 1);
    r->p[2] = wrap(ctx, &r->t[2], r->d_val, 1, n, 0, 1, 0);
    r->p[3] = wrap(ctx, &r->t[3], (char*)r->d_buf + DS_GUARD * sizeof(double), 1, DS_LEN, 0, 1, 0);
    r->p[4] = wrap(ctx, &r->t[4], r->d_tbl, 1, DS_LEN, 0, 1, 0);
    const int32_t slots[5] = { 0, 1, 2, 3, 4 };
    r->plan = NULL;
    int ok = r->p[0] && r->p[1] && r->p[2] && r->p[3] && r->p[4] && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, n, 0, NULL, NULL, &r->plan) == EG_OK;
    return ok && bind_planes(ctx, r->plan, 5, slots, r->p) == EG_OK;
}

static void dscat_free(eg_ctx* ctx, struct dscat_rig* r) {
    eg_plan_free(ctx, r->plan);
    for (int i = 0; i < 5; ++i) eg_plane_free(ctx, r->p[i]);
    cudaFree(r->d_idx), cudaFree(r->d_jdx), cudaFree(r->d_val), cudaFree(r->d_tbl), cudaFree(r->d_buf);
}

static int dscat_reported(eg_ctx* ctx, long long* slot, long long* index) {
    char buf[512];
    size_t len = 0;
    if (eg_error(ctx, buf, sizeof(buf), &len) != EG_OK) return 0;
    const char* at = strstr(buf, "slot ");
    return at != NULL && sscanf(at, "slot %lld ('%*[^']'): index %lld outside", slot, index) == 2;
}

static void checked_units_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit *checked = NULL, *plain = NULL;
    check(load(ctx, dev_lib, "dscat", 0xF1, &checked) == EG_OK && load(ctx, dev_lib, "dscatp", 0xF2, &plain) == EG_OK, "eg_unit_load a checked device unit (dscat) and the same unit built unchecked (dscatp)");
    if (checked == NULL || plain == NULL) return;
    static struct dscat_rig c, u, m;
    int ok = dscat_make(ctx, &c, checked, DS_LEN) && dscat_make(ctx, &u, plain, DS_LEN);
    check(ok, "checked and unchecked DEVICE plans made: the door makes the device fault cell");
    if (!ok) return;
    struct eg_entry_figures f;
    memset(&f, 0, sizeof(f));
    f.struct_size = sizeof(f);
    const int info = eg_plan_entry_figures(ctx, c.plan, &f) == EG_OK && (f.flags & EG_ENTRY_CHECKED) != 0;
    memset(&f, 0, sizeof(f));
    f.struct_size = sizeof(f);
    check(info && eg_plan_entry_figures(ctx, u.plan, &f) == EG_OK && (f.flags & EG_ENTRY_CHECKED) == 0, "eg_plan_entry_figures reports EG_ENTRY_CHECKED for the checked plan and not the unchecked one");

    ok = eg_launch(ctx, c.plan, NULL) == EG_OK;
    ok = ok && eg_launch(ctx, u.plan, NULL) == EG_OK;
    dscat_down(&c);
    dscat_down(&u);
    check(ok && memcmp(c.buf, u.buf, sizeof(c.buf)) == 0 && c.buf[DS_GUARD] != 0.0, "in range: the checked device unit's plane is bitwise the unchecked unit's");

    dscat_reset(&c);
    c.idx[2] = 100;
    dscat_up(&c);
    const eg_status bad = eg_launch(ctx, c.plan, NULL);
    dscat_down(&c);
    check(bad == EG_FAULT && reason_has(ctx, "unit 'dscat': slot 3 ('acc'): index 100 outside its 8 elements") && dscat_guards_hold(&c),
          "a zeroed PLANE_OUT write index out of range on the device: FAULT naming unit, slot, index and length; the guard bytes are unchanged");
    dscat_reset(&c);
    dscat_reset(&u);
    c.jdx[1] = 9;
    dscat_up(&c);
    check(eg_launch(ctx, c.plan, NULL) == EG_FAULT && reason_has(ctx, "slot 4 ('tbl'): index 9 outside its 8 elements"), "a table read index out of range on the device: FAULT naming slot 4 ('tbl')");
    dscat_reset(&c);
    dscat_up(&c);
    dscat_up(&u);
    ok = eg_launch(ctx, c.plan, NULL) == EG_OK && eg_launch(ctx, u.plan, NULL) == EG_OK;
    dscat_down(&c);
    dscat_down(&u);
    check(ok && memcmp(c.buf, u.buf, sizeof(c.buf)) == 0, "a good launch after a bad one is OK: the cell was reset, the values are the unchecked unit's");

    /* a recorded graph replay */
    dscat_reset(&c);
    dscat_up(&c);
    eg_graph* g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, c.plan, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
    c.idx[4] = -3;
    dscat_up(&c);
    const eg_status replay_bad = ok ? eg_graph_launch(ctx, g) : EG_OK;
    const int named = replay_bad == EG_FAULT && reason_has(ctx, "unit 'dscat': slot 3 ('acc'): index -3 outside its 8 elements");
    c.idx[4] = 4;
    dscat_up(&c);
    check(ok && named && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK, "the same in a device graph replay: a good replay, a bad one FAULT by name, a good one after it OK");
    eg_graph_free(ctx, g);

    /* many samples violate at once: the reported pair is of one violation (even samples the write, odd samples the table) */
    ok = dscat_make(ctx, &m, checked, 64);
    int consistent = ok;
    for (int rep = 0; ok && rep < 40; ++rep) {
        dscat_reset(&m);
        for (int i = 0; i < 64; ++i) {
            m.idx[i] = i % 2 == 0 ? 1000 + i : i % DS_LEN;
            m.jdx[i] = i % 2 == 0 ? i % DS_LEN : 4000 + i;
        }
        dscat_up(&m);
        long long slot = -1, index = -1;
        const int faulted = eg_launch(ctx, m.plan, NULL) == EG_FAULT && dscat_reported(ctx, &slot, &index);
        consistent = consistent && faulted && ((slot == 3 && index >= 1000 && index < 1064 && index % 2 == 0) || (slot == 4 && index >= 4000 && index < 4064 && index % 2 == 1));
    }
    check(consistent, "40 device launches where every sample violates: the reported slot and index are always of one violation");
    dscat_free(ctx, &m);

    const int32_t fault_slot[1] = { 5 };
    eg_plane* fp[1] = { c.p[4] };
    check(bind_planes(ctx, c.plan, 1, fault_slot, fp) == EG_BAD_REQUEST && reason_has(ctx, "fault cell of a checked unit"), "a caller plane bound at fault_slot is refused BAD_REQUEST by name");
    dscat_free(ctx, &c);
    dscat_free(ctx, &u);
    eg_unit_free(ctx, checked);
    eg_unit_free(ctx, plain);
}

/* A launch writes each cell as the reduction over the samples it RAN: a DEVICE prefix set of live count 8, 3, 0, 5, 0 over a SUM cell of rows
 * of 4 gives the sum of the first count samples (0 for none), never the cell's old value or a stale row. */
static void cell_rows_device(eg_ctx* ctx, const char* dev_lib) {
    enum { CN = 8 };
    eg_unit* unit = NULL;
    check(load(ctx, dev_lib, "dprefixsum", 0xDB, &unit) == EG_OK, "eg_unit_load dprefixsum (a prefix set with a SUM cell of rows of 4)");
    if (unit == NULL) return;
    double x[CN], tot = 0.0;
    for (int i = 0; i < CN; ++i) x[i] = (double)(i + 1);
    const double nine = 9.0;
    double *dx = dev_doubles(x, CN), *dt = dev_doubles(&nine, 1);
    uint32_t* dc = NULL;
    cudaMalloc((void**)&dc, sizeof(uint32_t));
    struct tensor tt, tx, tc;
    eg_plane *pt = wrap(ctx, &tt, dt, 1, 1, 0, 1, 0), *px = wrap(ctx, &tx, dx, 1, CN, 0, 1, 0), *pc = wrap_typed(ctx, &tc, dc, kDLUInt, 32, 1, 1);
    const int32_t slots[3] = { 0, 2, 3 };
    eg_plane* planes[3] = { pt, px, pc };
    eg_plan* p = NULL;
    int ok = pt && px && pc && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, CN, 0, NULL, NULL, &p) == EG_OK && bind_planes(ctx, p, 3, slots, planes) == EG_OK;
    const uint32_t counts[5] = { 8, 3, 0, 5, 0 };
    for (int k = 0; ok && k < 5; ++k) {
        double want = 0.0;
        for (uint32_t i = 0; i < counts[k]; ++i) want += x[i];
        cudaMemcpy(dc, &counts[k], sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dt, &nine, sizeof(double), cudaMemcpyHostToDevice);
        ok = eg_launch(ctx, p, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
        cudaMemcpy(&tot, dt, sizeof(double), cudaMemcpyDeviceToHost);
        ok = ok && tot == want;
        if (!ok) printf("      count %u: cell %.17g, want %.17g\n", counts[k], tot, want);
    }
    check(ok, "a DEVICE SUM cell over a prefix set of live count 8, 3, 0, 5, 0: the sum of the samples that ran, 0 for none");
    if (p) eg_plan_free(ctx, p);
    eg_plane_free(ctx, pt), eg_plane_free(ctx, px), eg_plane_free(ctx, pc);
    eg_unit_free(ctx, unit);
    cudaFree(dx), cudaFree(dt), cudaFree(dc);
}

/* x[i] of replay r: exactly representable, so every sum below is exact in any order. */
static void replay_values(double* dx, double* x, int n, int r) {
    for (int i = 0; i < n; ++i) x[i] = (double)((i + 5 * r) % n) - 2.25;
    cudaMemcpy(dx, x, (size_t)n * sizeof(double), cudaMemcpyHostToDevice);
}

/* Record one eg_launch of p. */
static eg_graph* recorded_launch(eg_ctx* ctx, eg_plan* p) {
    eg_graph* g = NULL;
    eg_status s = eg_record_begin(ctx);
    if (s == EG_OK) s = eg_launch(ctx, p, NULL);
    if (s == EG_OK) s = eg_record_end(ctx, NULL, &g);
    if (s != EG_OK) reason_has(ctx, "(the recording was refused)"), eg_record_abort(ctx);
    return g;
}

static int replayed(eg_ctx* ctx, eg_graph* g) { return g != NULL && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK; }

/* A recorded companion unit: three replays with x rewritten, then the inputs and the target rebound. The oracle is the serial sum
 * of fixture_device.cu's dkeyed and its fold: per key acc += the four x, comp += 0.5, acc += comp, comp = 0.125. */
static void recorded_companion_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit* unit = NULL;
    double x[12], got[3], want[3] = { 0, 0, 0 }, comp[3] = { 0, 0, 0 };
    double *dx = dev_doubles(NULL, 12), *dx2 = dev_doubles(NULL, 12), *da = dev_doubles(NULL, 3), *db = dev_doubles(NULL, 3);
    struct tensor tx, tx2, ta, tb;
    eg_plane *px = wrap(ctx, &tx, dx, 1, 12, 0, 1, 0), *px2 = wrap(ctx, &tx2, dx2, 1, 12, 0, 1, 0);
    eg_plane *pa = wrap(ctx, &ta, da, 1, 3, 0, 1, 0), *pb = wrap(ctx, &tb, db, 1, 3, 0, 1, 0);
    const int32_t slots[2] = { 0, 2 };
    eg_plane *first[2] = { pa, px }, *input[2] = { pa, px2 }, *target[2] = { pb, px2 };
    eg_plan* p = NULL;
    int ok = load(ctx, dev_lib, "dkeyed", 0xD3, &unit) == EG_OK && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, 12, 0, NULL, NULL, &p) == EG_OK &&
             bind_planes(ctx, p, 2, slots, first) == EG_OK;
    eg_graph* g = ok ? recorded_launch(ctx, p) : NULL;
    for (int r = 0; r < 5 && ok; ++r) {
        double* at = r < 3 ? dx : dx2;
        if (r == 3) ok = bind_planes(ctx, p, 1, &slots[1], &input[1]) == EG_OK;    /* the input alone: the companion stays */
        if (r == 4) {    /* a new target: its companion starts at zero */
            ok = bind_planes(ctx, p, 2, slots, target) == EG_OK;
            for (int k = 0; k < 3; ++k) want[k] = comp[k] = 0;
        }
        replay_values(at, x, 12, r);
        for (int k = 0; k < 3; ++k) {
            want[k] += x[4 * k] + x[4 * k + 1] + x[4 * k + 2] + x[4 * k + 3];
            comp[k] += 2.0;    /* 0.5 per sample of the key */
            want[k] += comp[k];
            comp[k] = 0.125;
        }
        ok = ok && replayed(ctx, g);
        cudaMemcpy(got, r < 4 ? da : db, sizeof(got), cudaMemcpyDeviceToHost);
        ok = ok && memcmp(got, want, sizeof(got)) == 0;
        if (!ok) printf("      replay %d: acc %.17g %.17g %.17g, want %.17g %.17g %.17g\n", r, got[0], got[1], got[2], want[0], want[1], want[2]);
    }
    check(ok, "a recorded DEVICE companion unit: every replay folds into the plan's companion, and a rebound input and target replay without a new recording");
    if (g) eg_graph_free(ctx, g);
    g  = NULL;
    ok = p != NULL && eg_record_begin(ctx) == EG_OK
        && eg_launch(ctx, p, NULL) == EG_OK
        && eg_record_end(ctx,
               &(struct eg_record_end_desc){
                   .struct_size = sizeof(struct eg_record_end_desc),
                   .flags       = EG_RECORD_DIFF },
               &g)
            == EG_OK;
    check(ok && replayed(ctx, g),
        "a recorded DEVICE companion unit ends with EG_RECORD_DIFF and "
        "replays");
    if (g)
        eg_graph_free(ctx, g);
    if (p) eg_plan_free(ctx, p);
    eg_unit_free(ctx, unit);
    eg_plane_free(ctx, px), eg_plane_free(ctx, px2), eg_plane_free(ctx, pa), eg_plane_free(ctx, pb);
    cudaFree(dx), cudaFree(dx2), cudaFree(da), cudaFree(db);
}

/* Recorded cell units: dcells (MIN and MAX over 10 samples) replayed with x rewritten and its input rebound, and dprefixsum (a SUM
 * cell over a prefix set) replayed at live counts 8, 3, 0, 5. The oracle is the serial fold in the test. */
static void recorded_cells_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit *cells = NULL, *prefix = NULL;
    double x[12], lo, hi, got[2];
    double *dx = dev_doubles(NULL, 12), *dx2 = dev_doubles(NULL, 12), *dt = dev_doubles(NULL, 1), *dm = dev_doubles(NULL, 1);
    struct tensor tx, tx2, tt, tm, tm2, tc;
    eg_plane *px = wrap(ctx, &tx, dx, 1, 10, 0, 1, 0), *px2 = wrap(ctx, &tx2, dx2, 1, 10, 0, 1, 0);
    eg_plane *pt = wrap(ctx, &tt, dt, 1, 1, 0, 1, 0), *pm = wrap(ctx, &tm, dm, 1, 1, 0, 1, 0), *pm2 = wrap(ctx, &tm2, dx2 + 11, 1, 1, 0, 1, 0);
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane *first[3] = { pt, pm, px }, *input[3] = { pt, pm, px2 }, *cell[3] = { pt, pm2, px2 };
    eg_plan *p = NULL, *q = NULL;
    int ok = load(ctx, dev_lib, "dcells", 0xD2, &cells) == EG_OK && plan_n(ctx, cells, EG_STRUCTURE_DEVICE, 10, 0, NULL, NULL, &p) == EG_OK &&
             bind_planes(ctx, p, 3, slots, first) == EG_OK;
    eg_graph* g = ok ? recorded_launch(ctx, p) : NULL;
    for (int r = 0; r < 4 && ok; ++r) {
        if (r == 3) ok = bind_planes(ctx, p, 3, slots, input) == EG_OK;
        replay_values(r < 3 ? dx : dx2, x, 10, r);
        lo = hi = x[0];
        for (int i = 1; i < 10; ++i) lo = x[i] < lo ? x[i] : lo, hi = x[i] > hi ? x[i] : hi;
        ok = ok && replayed(ctx, g);
        cudaMemcpy(&got[0], dt, sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(&got[1], dm, sizeof(double), cudaMemcpyDeviceToHost);
        ok = ok && got[0] == lo && got[1] == hi;
    }
    check(ok, "a recorded DEVICE unit with MIN and MAX cells: the folds are captured, and a rebound input replays");
    check(ok && bind_planes(ctx, p, 3, slots, cell) == EG_OK && refused(eg_graph_launch(ctx, g), EG_BAD_REQUEST, ctx, "the cell a fold writes is fixed in the recording"),
          "eg_graph_launch after a recorded cell was rebound is refused BAD_REQUEST by name");
    if (g) eg_graph_free(ctx, g);
    g = NULL;
    struct tensor t0;
    eg_plane* px0 = wrap(ctx, &t0, dx, 1, 0, 0, 1, 0);
    eg_plane* none[3] = { pt, pm, px0 };
    int empty = plan_n(ctx, cells, EG_STRUCTURE_DEVICE, 0, 0, NULL, NULL, &q) == EG_OK && bind_planes(ctx, q, 3, slots, none) == EG_OK &&
                eg_record_begin(ctx) == EG_OK;
    if (empty) {
        empty = refused(eg_launch(ctx, q, NULL), EG_NOT_WRITTEN, ctx, "a cell over no samples is not recorded");
        empty = eg_record_abort(ctx) == EG_OK && empty;
    }
    check(empty, "recording a DEVICE cell unit over no samples is refused NOT_WRITTEN by name");
    if (q) eg_plan_free(ctx, q);
    q = NULL;

    uint32_t* dc = NULL;
    cudaMalloc((void**)&dc, sizeof(uint32_t));
    eg_plane* pc = wrap_typed(ctx, &tc, dc, kDLUInt, 32, 1, 1);
    eg_plane* px8 = wrap(ctx, &tx2, dx, 1, 8, 0, 1, 0);
    const int32_t psum_slots_[3] = { 0, 2, 3 };
    eg_plane* psum[3] = { pt, px8, pc };
    ok = load(ctx, dev_lib, "dprefixsum", 0xDB, &prefix) == EG_OK && plan_n(ctx, prefix, EG_STRUCTURE_DEVICE, 8, 0, NULL, NULL, &q) == EG_OK &&
         bind_planes(ctx, q, 3, psum_slots_, psum) == EG_OK;
    g = ok ? recorded_launch(ctx, q) : NULL;
    const uint32_t counts[4] = { 8, 3, 0, 5 };
    for (int r = 0; r < 4 && ok; ++r) {
        replay_values(dx, x, 8, r);
        double want = 0.0;
        for (uint32_t i = 0; i < counts[r]; ++i) want += x[i];
        cudaMemcpy(dc, &counts[r], sizeof(uint32_t), cudaMemcpyHostToDevice);
        ok = replayed(ctx, g);
        cudaMemcpy(&got[0], dt, sizeof(double), cudaMemcpyDeviceToHost);
        ok = ok && got[0] == want;
        if (!ok) printf("      count %u: cell %.17g, want %.17g\n", counts[r], got[0], want);
    }
    check(ok, "a recorded DEVICE SUM cell over a prefix set replayed at live counts 8, 3, 0, 5: the sum of the samples that ran at each replay");
    if (g) eg_graph_free(ctx, g);
    if (p) eg_plan_free(ctx, p);
    if (q) eg_plan_free(ctx, q);
    eg_plane_free(ctx, px0);
    eg_unit_free(ctx, cells), eg_unit_free(ctx, prefix);
    eg_plane_free(ctx, px), eg_plane_free(ctx, px2), eg_plane_free(ctx, px8), eg_plane_free(ctx, pt), eg_plane_free(ctx, pm), eg_plane_free(ctx, pm2), eg_plane_free(ctx, pc);
    cudaFree(dx), cudaFree(dx2), cudaFree(dt), cudaFree(dm), cudaFree(dc);
}

/* A recorded split unit (one plain stage over the axpy kernel): three replays with x rewritten against the host's fma; a rebound
 * plan is refused at the replay. */
static void recorded_split_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit* unit = NULL;
    double x[8], y[8], got[8], v[16];
    for (int i = 0; i < 16; ++i) v[i] = 0.5 * i;
    double *dx = dev_doubles(NULL, 8), *dy = dev_doubles(NULL, 8), *dv = dev_doubles(v, 16);
    struct tensor ty, tx, tv;
    eg_plane *py = wrap(ctx, &ty, dy, 1, 8, 0, 1, 0), *px = wrap(ctx, &tx, dx, 1, 8, 0, 1, 0), *pv = wrap(ctx, &tv, dv, 2, 2, 8, 1, 0);
    eg_plan* p = NULL;
    int ok = load(ctx, dev_lib, "dsplit", 0xF1, &unit) == EG_OK && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, 8, 0, NULL, NULL, &p) == EG_OK &&
             bind(ctx, p, py, px, pv, 1.5) == EG_OK;
    eg_graph* g = ok ? recorded_launch(ctx, p) : NULL;
    for (int r = 0; r < 3 && ok; ++r) {
        replay_values(dx, x, 8, r);
        for (int i = 0; i < 8; ++i) y[i] = fma(1.5, x[i], v[i]) + 8.0 * v[8 + i];
        ok = replayed(ctx, g);
        cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost);
        ok = ok && memcmp(got, y, sizeof(got)) == 0;
    }
    check(ok, "a recorded DEVICE split unit replays its stage over the planes as they are at each replay");
    check(ok && bind(ctx, p, py, px, pv, 2.5) == EG_OK && refused(eg_graph_launch(ctx, g), EG_BAD_REQUEST, ctx, "the bindings of a split unit are fixed in the recording"),
          "eg_graph_launch after a recorded split plan was rebound by value is refused BAD_REQUEST by name");
    if (g) eg_graph_free(ctx, g);
    if (p) eg_plan_free(ctx, p);
    eg_unit_free(ctx, unit);
    eg_plane_free(ctx, py), eg_plane_free(ctx, px), eg_plane_free(ctx, pv);
    cudaFree(dx), cudaFree(dy), cudaFree(dv);
}

/* Load the split unit @p name of @p dev_lib with the stage units named in deps. */
static int load_split(eg_ctx* ctx, const char* dev_lib, const char* name, uint8_t byte, int n, const char* const* stages,
                      const uint8_t* bytes, eg_unit** deps, eg_unit** out) {
    for (int k = 0; k < n; ++k)
        if (load(ctx, dev_lib, stages[k], bytes[k], &deps[k]) != EG_OK) return 0;
    struct eg_unit_load_desc d;
    struct eg_unit_ref ref = { .struct_size = sizeof(ref), .name = name };
    memset(ref.digest, byte, sizeof(ref.digest));
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.path = dev_lib, d.unit = &ref, d.n_deps = n, d.deps = deps;
    return eg_unit_load(ctx, &d, out) == EG_OK;
}

/* eg_graph_describe of a device context's open recording: the nodes and the edges so far and no schedule, and the same nodes and edges once the
 * recording ends (the device twin of the host row, whose structure it states). */
static eg_plane* wrap_device_typed(eg_ctx* ctx, struct tensor* t, void* data, int64_t n, uint8_t code, uint8_t bits);

static int describe_edge(const struct eg_graph_description* d, eg_gedge_kind kind, int32_t from, int32_t to) {
    for (int32_t i = 0; i < d->n_edges; ++i)
        if (d->edges[i].kind == kind && d->edges[i].from == from && d->edges[i].to == to) return i;
    return -1;
}

static void describe_recording_device(eg_ctx* ctx) {
    uint32_t* d[5] = { NULL };
    struct tensor t[5];
    eg_plane* p[5] = { NULL };
    int ok = 1;
    for (int i = 0; i < 5; ++i) {
        cuda_ok(cudaMalloc((void**)&d[i], sizeof(uint32_t)), "cudaMalloc describe plane");
        cudaMemset(d[i], 0, sizeof(uint32_t));
        ok = ok && (p[i] = wrap_device_typed(ctx, &t[i], d[i], 1, kDLUInt, 32)) != NULL;
    }
    if (!ok) {
        check(0, "describe an open device recording: planes wrapped");
        return;
    }
    eg_graph* g = NULL;
    struct eg_graph_description open, built;
    memset(&open, 0, sizeof(open));
    open.struct_size = sizeof(open);
    built = open;
    check(eg_graph_describe(ctx, NULL, &open) == EG_BAD_REQUEST && reason_has(ctx, "no recording is open"),
          "eg_graph_describe with a NULL graph and no recording open on a device context is refused BAD_REQUEST by name");
    ok = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, p[0], p[2]) == EG_OK && eg_copy(ctx, p[2], p[3]) == EG_OK && eg_graph_describe(ctx, NULL, &open) == EG_OK;
    ok = ok && open.flags == EG_DESCRIBE_RECORDING && open.n_nodes == 2 && open.n_levels == -1 && open.nodes[0].level == -1 && open.nodes[1].level == -1 &&
         open.n_edges == 1 && describe_edge(&open, EG_GEDGE_RAW, 0, 1) >= 0 && open.edges[0].plane == p[2];
    if (!ok) reason_has(ctx, "(the open description)");
    check(ok, "the open recording of two copies on a device context states two nodes and the RAW edge on the shared plane, and no schedule");
    ok = ok && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_describe(ctx, g, &built) == EG_OK && built.flags == 0 && built.n_levels == 2 &&
         built.n_nodes == open.n_nodes && built.n_edges == open.n_edges && describe_edge(&built, EG_GEDGE_RAW, 0, 1) >= 0 && built.edges[0].plane == p[2];
    check(ok && eg_graph_free(ctx, g) == EG_OK, "the same two copies after the end on a device context: the same nodes and edge, now with the schedule");
    /* asking changes nothing: the recording goes on and ends as if it had not been asked */
    ok = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, p[0], p[2]) == EG_OK && eg_graph_describe(ctx, NULL, &open) == EG_OK && eg_copy(ctx, p[2], p[3]) == EG_OK &&
         eg_graph_describe(ctx, NULL, &open) == EG_OK && open.n_nodes == 2 && open.n_edges == 1 && eg_record_end(ctx, NULL, &g) == EG_OK &&
         eg_graph_describe(ctx, g, &built) == EG_OK && built.n_nodes == 2 && built.n_edges == 1;
    check(ok && eg_graph_free(ctx, g) == EG_OK, "a description asked in the middle of a device recording changes nothing: the next call and the end behave as without it");
    /* a conditional and a loop, as recorded */
    struct eg_cond_desc cd;
    memset(&cd, 0, sizeof(cd));
    cd.struct_size = sizeof(cd), cd.kind = EG_COND_IF, cd.cell = p[4];
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &cd) == EG_OK && eg_copy(ctx, p[0], p[2]) == EG_OK && eg_record_cond_end(ctx) == EG_OK;
    cd.kind = EG_COND_WHILE, cd.max_iters = 4;
    ok = ok && eg_record_cond_begin(ctx, &cd) == EG_OK && eg_copy(ctx, p[2], p[3]) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
         eg_graph_describe(ctx, NULL, &open) == EG_OK;
    static const eg_gnode_kind kinds[6] = { EG_GNODE_COND, EG_GNODE_ARM, EG_GNODE_COPY, EG_GNODE_COND, EG_GNODE_ARM, EG_GNODE_COPY };
    ok = ok && open.n_nodes == 6;
    for (int i = 0; ok && i < 6; ++i) ok = open.nodes[i].kind == kinds[i];
    ok = ok && open.nodes[0].arm == EG_COND_IF && open.nodes[3].arm == EG_COND_WHILE && open.nodes[3].max_iters == 4 && open.nodes[2].parent == 1 &&
         open.nodes[5].parent == 4;
    if (!ok) {
        reason_has(ctx, "(the open conditional description)");
        printf("      n_nodes %d:", (int)open.n_nodes);
        for (int i = 0; i < open.n_nodes; ++i) printf(" [kind %d arm %d parent %d max %d]", (int)open.nodes[i].kind, (int)open.nodes[i].arm, (int)open.nodes[i].parent, (int)open.nodes[i].max_iters);
        printf("\n");
        eg_record_abort(ctx);
    }
    check(ok, "an open device recording with an IF and a WHILE of at most 4 states the tests, their arms, the body and its cap as recorded");
    ok = ok && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_describe(ctx, g, &built) == EG_OK && built.n_nodes == open.n_nodes;
    check(ok && eg_graph_free(ctx, g) == EG_OK, "the conditional and the loop keep their nodes when the device recording ends");
    for (int i = 0; i < 5; ++i) {
        eg_plane_free(ctx, p[i]);
        cudaFree(d[i]);
    }
}

/* "donce": the sample stage doubles x, then the once stage stores n + 100 into t[0], once whatever the count; with no sample the once value
 * is still n + 100 with n = 0. The device twin of the host row "stage once", bit for bit against the values the host row asserts. */
static void stage_once_device(eg_ctx* ctx, const char* dev_lib) {
    static const char* const names[2] = { "donca", "doncb" };
    static const uint8_t bytes[2] = { 0xE7, 0xE8 };
    const int64_t sizes[3] = { 0, 37, 301 };
    for (int ni = 0; ni < 3; ++ni) {
        const int64_t n = sizes[ni];
        double* x = calloc((size_t)n + 1, sizeof(double));
        double *y = calloc((size_t)n + 1, sizeof(double)), t[1] = { -1.0 };
        for (int64_t i = 0; i < n; ++i) x[i] = (double)i - 3.5;
        double *dx = dev_doubles(x, (int)n + 1), *dy = dev_doubles(NULL, (int)n + 1), *dt = dev_doubles(t, 1);
        struct tensor tx, ty, tt;
        eg_plane *px = wrap(ctx, &tx, dx, 1, n, 0, 1, 0), *py = wrap(ctx, &ty, dy, 1, n, 0, 1, 0), *pt = wrap(ctx, &tt, dt, 1, 1, 0, 1, 0);
        eg_unit *deps[2] = { NULL, NULL }, *unit = NULL;
        eg_plan* p = NULL;
        const int32_t slots[3] = { 0, 1, 2 };
        eg_plane* planes[3] = { py, px, pt };
        uint64_t tiles = 0;
        int ok = load_split(ctx, dev_lib, "donce", 0xE9, 2, names, bytes, deps, &unit) &&
                 plan_n(ctx, unit, EG_STRUCTURE_DEVICE, n, 0, NULL, NULL, &p) == EG_OK && bind_planes(ctx, p, 3, slots, planes) == EG_OK &&
                 eg_launch(ctx, p, &tiles) == EG_OK && eg_sync(ctx) == EG_OK;
        if (ok && n > 0) cudaMemcpy(y, dy, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost);
        if (ok) cudaMemcpy(t, dt, sizeof(double), cudaMemcpyDeviceToHost);
        int doubled = ok;
        for (int64_t i = 0; i < n; ++i) doubled = doubled && y[i] == 2.0 * x[i];
        char what[160];
        snprintf(what, sizeof(what), "stage once: DEVICE n=%lld: the sample stage ran over the samples and the once stage stored once, as the host row",
                 (long long)n);
        if (!ok) reason_has(ctx, "(the once stage row)");
        check(ok && doubled && t[0] == (double)n + 100.0, what);
        eg_plane_free(ctx, px), eg_plane_free(ctx, py), eg_plane_free(ctx, pt), eg_plan_free(ctx, p);
        eg_unit_free(ctx, unit), eg_unit_free(ctx, deps[0]), eg_unit_free(ctx, deps[1]);
        cudaFree(dx), cudaFree(dy), cudaFree(dt);
        free(x), free(y);
    }
}

/* The oracle of "dwin32" / "dwin64": y[i] is the least sample number j with key(x[j]) == i % 4, or -1 when no sample has that key. */
static void winners_oracle(const double* x, int64_t n, double* want) {
    for (int64_t i = 0; i < n; ++i) {
        want[i] = -1.0;
        for (int64_t j = 0; j < n; ++j)
            if ((int64_t)x[j] == i % 4) { want[i] = (double)j; break; }
    }
}

/* "dwin32" and "dwin64": the device twins of the host row "stage winners". The ONCE team plane of unsigned sample numbers (uint32 in a unit
 * of 4-byte addresses, uint64 in one of 8) is refilled all ones before every run, so the second run's larger least numbers win and a key no
 * sample reaches reads -1; equal to the oracle bitwise in both runs. */
static void stage_winners_device(eg_ctx* ctx, const char* dev_lib) {
    static const char* const names32[2] = { "dwinw32", "dwinr32" }, *const names64[2] = { "dwinw64", "dwinr64" };
    static const uint8_t bytes32[2] = { 0xB1, 0xB2 }, bytes64[2] = { 0xB3, 0xB4 };
    const int64_t n = 301;
    for (int wi = 0; wi < 2; ++wi) {
        double *x = calloc((size_t)n, sizeof(double)), *y = calloc((size_t)n, sizeof(double)), *want = calloc((size_t)n, sizeof(double));
        double *dx = dev_doubles(NULL, (int)n), *dy = dev_doubles(NULL, (int)n);
        struct tensor tx, ty;
        eg_plane *px = wrap(ctx, &tx, dx, 1, n, 0, 1, 0), *py = wrap(ctx, &ty, dy, 1, n, 0, 1, 0);
        eg_unit *deps[2] = { NULL, NULL }, *unit = NULL;
        eg_plan* p = NULL;
        const int32_t slots[2] = { 0, 1 };
        eg_plane* planes[2] = { py, px };
        int ok = load_split(ctx, dev_lib, wi ? "dwin64" : "dwin32", wi ? 0xB6 : 0xB5, 2, wi ? names64 : names32, wi ? bytes64 : bytes32, deps,
                            &unit) &&
                 plan_n(ctx, unit, EG_STRUCTURE_DEVICE, n, 0, NULL, NULL, &p) == EG_OK && bind_planes(ctx, p, 2, slots, planes) == EG_OK;
        for (int run = 0; run < 2; ++run) {
            /* run 0: keys 0, 1, 2 from sample 5 on, key 3 never; run 1: key 0 only from sample 200 on, keys 1 and 2 never */
            for (int64_t i = 0; i < n; ++i)
                x[i] = run == 0 ? (i < 5 ? -1.0 : (double)((i * 7) % 3)) : (i < 200 ? (double)(3 + i % 2) : 0.0);
            winners_oracle(x, n, want);
            uint64_t tiles = 0;
            const int ran = ok && cudaMemcpy(dx, x, (size_t)n * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
                            eg_launch(ctx, p, &tiles) == EG_OK && eg_sync(ctx) == EG_OK && cudaMemcpy(y, dy, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess;
            if (!ran) reason_has(ctx, "(the stage winners row)");
            char what[200];
            snprintf(what, sizeof(what), "stage winners: DEVICE %s run %d: the least sample number per key, all ones where none won, bitwise",
                     wi ? "uint64 (8-byte addresses)" : "uint32", run);
            check(ran && memcmp(y, want, sizeof(double) * (size_t)n) == 0, what);
        }
        eg_plane_free(ctx, px), eg_plane_free(ctx, py), eg_plan_free(ctx, p);
        eg_unit_free(ctx, unit), eg_unit_free(ctx, deps[0]), eg_unit_free(ctx, deps[1]);
        cudaFree(dx), cudaFree(dy);
        free(x), free(y), free(want);
    }
}

/* "dfill": a ONCE team plane of doubles promised 3.0 at the start of every run; the once stage overwrites it with -7 after the sample stage
 * read it, so each of two runs reads 3.0 only if the device refilled the whole double before it. */
static void stage_fill_device(eg_ctx* ctx, const char* dev_lib) {
    static const char* const names[2] = { "dfillr", "dfillw" };
    static const uint8_t bytes[2] = { 0xB7, 0xB8 };
    const int64_t n = 37;
    double* y = calloc((size_t)n, sizeof(double));
    double* dy = dev_doubles(NULL, (int)n);
    struct tensor ty;
    eg_plane* py = wrap(ctx, &ty, dy, 1, n, 0, 1, 0);
    eg_unit *deps[2] = { NULL, NULL }, *unit = NULL;
    eg_plan* p = NULL;
    const int32_t slots[1] = { 0 };
    eg_plane* planes[1] = { py };
    const int ok = load_split(ctx, dev_lib, "dfill", 0xB9, 2, names, bytes, deps, &unit) &&
                   plan_n(ctx, unit, EG_STRUCTURE_DEVICE, n, 0, NULL, NULL, &p) == EG_OK && bind_planes(ctx, p, 1, slots, planes) == EG_OK;
    for (int run = 0; run < 2; ++run) {
        uint64_t tiles = 0;
        int ran = ok && eg_launch(ctx, p, &tiles) == EG_OK && eg_sync(ctx) == EG_OK && cudaMemcpy(y, dy, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess;
        if (!ran) reason_has(ctx, "(the stage fill row)");
        for (int64_t i = 0; i < n; ++i) ran = ran && y[i] == 3.0;
        char what[160];
        snprintf(what, sizeof(what), "stage fill: DEVICE run %d: a double team plane promised 3.0 reads 3.0 in every sample", run);
        check(ran, what);
    }
    eg_plane_free(ctx, py), eg_plan_free(ctx, p);
    eg_unit_free(ctx, unit), eg_unit_free(ctx, deps[0]), eg_unit_free(ctx, deps[1]);
    cudaFree(dy);
    free(y);
}

/* eg_library_info of a library built with the device group, without a context: DLPack's CUDA device type, the name "cuda" and the door
 * version a context of it states. */
static void library_info_device(eg_ctx* ctx) {
    struct eg_library_info info;
    struct eg_ctx_info from_ctx;
    memset(&info, 0, sizeof(info));
    memset(&from_ctx, 0, sizeof(from_ctx));
    info.struct_size = sizeof(info), from_ctx.struct_size = sizeof(from_ctx);
    check(eg_library_info(&info) == EG_OK
            && eg_ctx_info(ctx, &from_ctx) == EG_OK
            && info.device_type == kDLCUDA && info.name != NULL
            && strcmp(info.name, "cuda") == 0
            && info.abi_major == from_ctx.abi_major,
        "eg_library_info of a device library: DLPack type kDLCUDA, name cuda "
        "and the door version of its context");
}

/* "dbadteamcell" is "dts" with the cell's stage run by a team: the load is refused. */
static void team_stage_cell_device(eg_ctx* ctx, const char* dev_lib) {
    static const char* const names[3] = { "dteam", "dsum", "dtread" };
    static const uint8_t bytes[3] = { 0xF5, 0xFB, 0xF6 };
    eg_unit *deps[3] = { NULL, NULL, NULL }, *unit = NULL;
    const int ok = !load_split(ctx, dev_lib, "dbadteamcell", 0xFC, 3, names, bytes, deps, &unit) && unit == NULL && deps[2] != NULL &&
                   reason_has(ctx, "is on a team stage");
    check(ok, "eg_unit_load of a device split unit with a cell on a team stage refused by name");
    for (int k = 0; k < 3; ++k) eg_unit_free(ctx, deps[k]);
}

/* A DEVICE split unit one of whose stages reads values of every sample (a once stage of "donce", a team stage of "dts") runs only over the
 * whole range: a plan of part of it is refused naming the unit, the stage and the way out, and the whole range in one partition is made
 * (the device twin of the host row "split partial"; the refusal is the plan's, before any launch). */
static void split_partial_device(eg_ctx* ctx, const char* dev_lib) {
    enum { SAMPLES = 70 };
    static const char* const once_names[2] = { "donca", "doncb" };
    static const uint8_t once_bytes[2] = { 0xE7, 0xE8 };
    static const char* const team_names[3] = { "dteam", "dsum", "dtread" };
    static const uint8_t team_bytes[3] = { 0xF5, 0xFB, 0xF6 };
    const struct { const char* name; uint8_t byte; int n; const char* const* names; const uint8_t* bytes; const char* stage; } units[2] = {
        { "donce", 0xE9, 2, once_names, once_bytes, "doncb" }, { "dts", 0xF7, 3, team_names, team_bytes, "dteam" } };
    const int64_t base[1] = { 10 }, count[1] = { 20 };
    for (int u = 0; u < 2; ++u) {
        eg_unit *deps[3] = { NULL, NULL, NULL }, *unit = NULL;
        eg_plan* p = NULL;
        char what[200];
        const int loaded = load_split(ctx, dev_lib, units[u].name, units[u].byte, units[u].n, units[u].names, units[u].bytes, deps, &unit);
        snprintf(what, sizeof(what), "split partial: a DEVICE plan of '%s' over part of the range is refused BAD_REQUEST naming its stage '%s' and the whole range",
                 units[u].name, units[u].stage);
        check(loaded && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, SAMPLES, 1, base, count, &p) == EG_BAD_REQUEST && p == NULL &&
                  reason_has(ctx, units[u].name) && reason_has(ctx, units[u].stage) && reason_has(ctx, "plan the whole range [0, 70)"),
              what);
        if (p != NULL) eg_plan_free(ctx, p), p = NULL;
        snprintf(what, sizeof(what), "split partial: a DEVICE plan of '%s' over the whole range in one partition is made", units[u].name);
        check(loaded && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, SAMPLES, 0, NULL, NULL, &p) == EG_OK && eg_plan_free(ctx, p) == EG_OK, what);
        eg_unit_free(ctx, unit);
        for (int k = 0; k < units[u].n; ++k) eg_unit_free(ctx, deps[k]);
    }
}

/* The stages of "donce" are built for the device alone: a plan of it over host memory is refused when it is made, naming the first
 * stage and the way out (a host context refuses such a unit when it is loaded, so only a device context gets this far). */
static void split_host_plan_device(eg_ctx* ctx, const char* dev_lib) {
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const char* const names[2] = { "donca", "doncb" };
    const uint8_t bytes[2] = { 0xE7, 0xE8 };
    eg_unit *deps[2] = { NULL, NULL }, *unit = NULL;
    const int loaded = load_split(ctx, dev_lib, "donce", 0xE9, 2, names, bytes, deps, &unit);
    for (int i = 0; i < 2; ++i) {
        eg_plan* p = NULL;
        const int ok = loaded
            && refused(plan_n(ctx, unit, structures[i], 8, 0, NULL, NULL, &p), EG_NOT_WRITTEN, ctx,
                "unit 'donce' stage 'donca' has no host entry: this backend's library holds none for it, so a plan over host memory cannot run it; "
                "build the kernel for the host target too, or pass device arrays")
            && p == NULL;
        check(ok, i == 0 ? "a HOST_SERIAL plan of a split unit whose stages have no host entry is refused NOT_WRITTEN naming the stage"
                         : "a HOST_TEAM plan of a split unit whose stages have no host entry is refused NOT_WRITTEN naming the stage");
        eg_plan_free(ctx, p);
    }
    eg_unit_free(ctx, unit);
    for (int i = 0; i < 2; ++i) eg_unit_free(ctx, deps[i]);
}

/* The team stage, split cell and stage fold of "dts", recorded and replayed with x rewritten. The oracle is the serial reference:
 * tot = sum 2 x, y = 2 x + tot; per replay acc += x, comp += 0.5, acc += comp, comp = 0.125. */
static void recorded_team_split_device(eg_ctx* ctx, const char* dev_lib) {
    enum { SAMPLES = 70 };
    static const char* const names[3] = { "dteam", "dsum", "dtread" };
    static const uint8_t bytes[3] = { 0xF5, 0xFB, 0xF6 };
    eg_unit *deps[3] = { NULL, NULL, NULL }, *unit = NULL;
    double x[SAMPLES], y[SAMPLES], acc[SAMPLES], comp[SAMPLES], got[SAMPLES];
    double *dy = dev_doubles(NULL, SAMPLES), *dx = dev_doubles(NULL, SAMPLES), *da = dev_doubles(NULL, SAMPLES);
    struct tensor ty, tx, ta;
    eg_plane *py = wrap(ctx, &ty, dy, 1, SAMPLES, 0, 1, 0), *px = wrap(ctx, &tx, dx, 1, SAMPLES, 0, 1, 0), *pa = wrap(ctx, &ta, da, 1, SAMPLES, 0, 1, 0);
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane* planes[3] = { py, px, pa };
    eg_plan* p = NULL;
    int ok = load_split(ctx, dev_lib, "dts", 0xF7, 3, names, bytes, deps, &unit) && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, SAMPLES, 0, NULL, NULL, &p) == EG_OK &&
             bind_planes(ctx, p, 3, slots, planes) == EG_OK;
    eg_graph* g = ok ? recorded_launch(ctx, p) : NULL;
    for (int i = 0; i < SAMPLES; ++i) acc[i] = comp[i] = 0.0;
    for (int r = 0; r < 3 && ok; ++r) {
        replay_values(dx, x, SAMPLES, r);
        double tot = 0.0;
        for (int i = 0; i < SAMPLES; ++i) tot += 2.0 * x[i];
        for (int i = 0; i < SAMPLES; ++i) {
            y[i] = 2.0 * x[i] + tot;
            acc[i] += x[i];
            comp[i] += 0.5;
            acc[i] += comp[i];
            comp[i] = 0.125;
        }
        ok = replayed(ctx, g);
        cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost);
        ok = ok && memcmp(got, y, sizeof(got)) == 0;
        cudaMemcpy(got, da, sizeof(got), cudaMemcpyDeviceToHost);
        ok = ok && memcmp(got, acc, sizeof(got)) == 0;
    }
    if (!ok) reason_has(ctx, "(the team split row)");
    check(ok, "a recorded DEVICE split unit of a team stage, a split cell and a stage fold replays to the serial reference");
    if (g) eg_graph_free(ctx, g);
    g = NULL;
    const struct eg_record_end_desc diff = { .struct_size = sizeof(struct eg_record_end_desc), .flags = EG_RECORD_DIFF };
    eg_unit* cells = NULL;
    eg_plan* q = NULL;
    double *dt = dev_doubles(NULL, 1), *dm = dev_doubles(NULL, 1);
    struct tensor tt, tm;
    eg_plane *pt = wrap(ctx, &tt, dt, 1, 1, 0, 1, 0), *pm = wrap(ctx, &tm, dm, 1, 1, 0, 1, 0);
    eg_plane* three[3] = { pt, pm, px };
    ok = ok && load(ctx, dev_lib, "dcells", 0xD2, &cells) == EG_OK && plan_n(ctx, cells, EG_STRUCTURE_DEVICE, SAMPLES, 0, NULL, NULL, &q) == EG_OK &&
         bind_planes(ctx, q, 3, slots, three) == EG_OK;
    for (int kind = 0; kind < 2; ++kind) {    /* a split unit, then a cell unit */
        int open = ok && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, kind ? q : p, NULL) == EG_OK;
        eg_graph* h = NULL;
        int good = open && eg_record_end(ctx, &diff, &h) == EG_OK && h != NULL;
        replay_values(dx, x, SAMPLES, kind);
        double tot = 0.0, hi = x[0];
        for (int i = 0; i < SAMPLES; ++i) tot += 2.0 * x[i], hi = x[i] > hi ? x[i] : hi;
        good = good && replayed(ctx, h);
        cudaMemcpy(got, kind ? dm : dy, kind ? sizeof(double) : sizeof(got), cudaMemcpyDeviceToHost);
        if (kind) good = good && got[0] == hi;
        else
            for (int i = 0; i < SAMPLES; ++i) good = good && got[i] == 2.0 * x[i] + tot;
        check(good, kind ? "a DEVICE cell unit launched inside an EG_RECORD_DIFF recording replays the cell's maximum, as the plain recording does"
                         : "a DEVICE split unit launched inside an EG_RECORD_DIFF recording replays to the serial reference, as the plain recording does");
        if (h) eg_graph_free(ctx, h);
    }
    if (p) eg_plan_free(ctx, p);
    if (q) eg_plan_free(ctx, q);
    eg_unit_free(ctx, unit), eg_unit_free(ctx, deps[0]), eg_unit_free(ctx, deps[1]), eg_unit_free(ctx, deps[2]), eg_unit_free(ctx, cells);
    eg_plane_free(ctx, py), eg_plane_free(ctx, px), eg_plane_free(ctx, pa), eg_plane_free(ctx, pt), eg_plane_free(ctx, pm);
    cudaFree(dy), cudaFree(dx), cudaFree(da), cudaFree(dt), cudaFree(dm);
}

/* The ordered scatter "dsco" recorded: replays with keys and weights rewritten against the serial adds, a replay that drops an add
 * fails by name, the next one is clean; inside a conditional it is refused. */
static void recorded_scatter_device(eg_ctx* ctx, const char* dev_lib) {
    enum { SAMPLES = 8 };
    static const char* const names[1] = { "dord" };
    static const uint8_t bytes[1] = { 0xF8 };
    eg_unit *dep = NULL, *unit = NULL;
    double w[SAMPLES], want[SAMPLES] = { 0 }, got[SAMPLES];
    int32_t key[SAMPLES];
    uint32_t* flag = NULL;
    int32_t* dk = NULL;
    cudaMalloc((void**)&dk, sizeof(key));
    cudaMalloc((void**)&flag, sizeof(uint32_t));
    cudaMemset(flag, 0, sizeof(uint32_t));
    double *dobj = dev_doubles(NULL, SAMPLES), *dw = dev_doubles(NULL, SAMPLES);
    struct tensor to, tk, tw, tf;
    eg_plane *po = wrap(ctx, &to, dobj, 1, SAMPLES, 0, 1, 0), *pk = wrap_typed(ctx, &tk, dk, kDLInt, 32, SAMPLES, 1), *pw = wrap(ctx, &tw, dw, 1, SAMPLES, 0, 1, 0);
    eg_plane* pf = wrap_typed(ctx, &tf, flag, kDLUInt, 32, 1, 1);
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane* planes[3] = { po, pk, pw };
    eg_plan* p = NULL;
    int ok = load_split(ctx, dev_lib, "dsco", 0xF9, 1, names, bytes, &dep, &unit) && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, SAMPLES, 0, NULL, NULL, &p) == EG_OK &&
             bind_planes(ctx, p, 3, slots, planes) == EG_OK;
    eg_graph* g = ok ? recorded_launch(ctx, p) : NULL;
    for (int r = 0; r < 5 && ok; ++r) {
        replay_values(dw, w, SAMPLES, r);
        for (int i = 0; i < SAMPLES; ++i) key[i] = i == r ? -1 : (i * 3 + r) % 4;
        if (r == 3) key[5] = SAMPLES + 5;    /* outside the cells: the add is dropped */
        cudaMemcpy(dk, key, sizeof(key), cudaMemcpyHostToDevice);
        for (int i = 0; i < SAMPLES; ++i)
            if (key[i] >= 0 && key[i] < SAMPLES) want[key[i]] += w[i];
        if (r == 3)
            ok = eg_graph_launch(ctx, g) == EG_OK && refused(eg_sync(ctx), EG_FAULT, ctx, "got a key outside [0, 8)");
        else
            ok = replayed(ctx, g);
        cudaMemcpy(got, dobj, sizeof(got), cudaMemcpyDeviceToHost);
        ok = ok && memcmp(got, want, sizeof(got)) == 0;
        if (!ok) reason_has(ctx, "(the ordered scatter row)");
    }
    check(ok, "a recorded DEVICE ordered scatter replays to the serial adds; a replay that drops an add fails by name and the next is clean");
    struct eg_cond_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_IF, d.cell = pf;
    int in = p != NULL && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK;
    if (in) {
        in = refused(eg_launch(ctx, p, NULL), EG_NOT_WRITTEN, ctx, "an ordered scatter inside a conditional of a device recording is not written");
        in = eg_record_abort(ctx) == EG_OK && in;
    }
    check(in, "recording a DEVICE ordered scatter inside a conditional is refused NOT_WRITTEN by name");
    if (g) eg_graph_free(ctx, g);
    if (p) eg_plan_free(ctx, p);
    eg_unit_free(ctx, unit), eg_unit_free(ctx, dep);
    eg_plane_free(ctx, po), eg_plane_free(ctx, pk), eg_plane_free(ctx, pw), eg_plane_free(ctx, pf);
    cudaFree(dobj), cudaFree(dk), cudaFree(dw), cudaFree(flag);
}

/* SUM, MIN and MAX cells over a prefix set, recorded once and replayed at live counts 16, 3, 0, 9 with the inputs rewritten, in
 * float64, float32 and banded cells; the oracle is the serial fold of the live samples. */
static void recorded_prefix_cells_device(eg_ctx* ctx, const char* dev_lib) {
    enum { SAMPLES = 16 };
    static const struct { const char* name; uint8_t byte, code, bits; int banded; const char* what; } kinds[3] = {
        { "dpall", 0xF2, kDLFloat, 64, 0, "recorded DEVICE SUM, MIN and MAX cells over a prefix set, float64: each replay folds its live samples only" },
        { "dpallf", 0xF3, kDLFloat, 32, 0, "recorded DEVICE SUM, MIN and MAX cells over a prefix set, float32: each replay folds its live samples only" },
        { "dpallb", 0xF4, kDLUInt, 64, 1, "recorded DEVICE SUM, MIN and MAX cells over a prefix set, banded: each replay folds its live samples only" } };
    for (int t = 0; t < 3; ++t) {
        const int banded = kinds[t].banded;
        const size_t width = kinds[t].bits / 8u;
        void* dev[4] = { NULL, NULL, NULL, NULL };    /* tot, mn, mx, x */
        int32_t* dik = NULL;
        uint32_t* dc = NULL;
        cudaMalloc((void**)&dik, SAMPLES * sizeof(int32_t));
        cudaMalloc((void**)&dc, sizeof(uint32_t));
        struct tensor tt[4], ti, tc;
        eg_plane* made[4];
        for (int k = 0; k < 4; ++k) {
            cudaMalloc(&dev[k], SAMPLES * 8);
            made[k] = wrap_typed(ctx, &tt[k], dev[k], kinds[t].code, kinds[t].bits, k < 3 ? 1 : SAMPLES, 1);
        }
        eg_plane *pi = wrap_typed(ctx, &ti, dik, kDLInt, 32, SAMPLES, 1), *pc = wrap_typed(ctx, &tc, dc, kDLUInt, 32, 1, 1);
        const int32_t plain_slots[5] = { 0, 2, 3, 4, 5 }, banded_slots[6] = { 0, 2, 3, 4, 5, 6 };
        eg_plane* plain[5] = { made[0], made[1], made[2], made[3], pc };
        eg_plane* with_ik[6] = { made[0], made[1], made[2], made[3], pi, pc };
        eg_unit* unit = NULL;
        eg_plan* p = NULL;
        int ok = load(ctx, dev_lib, kinds[t].name, kinds[t].byte, &unit) == EG_OK && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, SAMPLES, 0, NULL, NULL, &p) == EG_OK &&
                 bind_planes(ctx, p, banded ? 6 : 5, banded ? banded_slots : plain_slots, banded ? with_ik : plain) == EG_OK;
        eg_graph* g = ok ? recorded_launch(ctx, p) : NULL;
        const uint32_t counts[4] = { 16, 3, 0, 9 };
        for (int r = 0; r < 4 && ok; ++r) {
            double x[SAMPLES], got[3], sum = 0.0, lo = INFINITY, hi = -INFINITY;
            float xf[SAMPLES];
            int32_t ik[SAMPLES];
            uint64_t words[SAMPLES];
            for (int i = 0; i < SAMPLES; ++i) {
                x[i] = banded ? (double)(i - 3 + r) : (double)((i + 5 * r) % SAMPLES) - 2.25;
                xf[i] = (float)x[i];
                ik[i] = i + r;
            }
            if (banded) ok = eg_emulated_pack(ctx, x, SAMPLES, words, sizeof words) == EG_OK;
            cudaMemcpy(dev[3], banded ? (const void*)words : width == 4 ? (const void*)xf : (const void*)x, SAMPLES * width, cudaMemcpyHostToDevice);
            cudaMemcpy(dik, ik, sizeof(ik), cudaMemcpyHostToDevice);
            cudaMemcpy(dc, &counts[r], sizeof(uint32_t), cudaMemcpyHostToDevice);
            for (uint32_t i = 0; i < counts[r]; ++i) {
                sum += banded ? (double)ik[i] : x[i];
                lo = x[i] < lo ? x[i] : lo;
                hi = x[i] > hi ? x[i] : hi;
            }
            ok = ok && replayed(ctx, g);
            for (int k = 0; k < 3; ++k) {
                uint64_t word = 0;
                cudaMemcpy(&word, dev[k], width, cudaMemcpyDeviceToHost);
                if (banded) ok = ok && eg_emulated_unpack(ctx, &word, sizeof word, &got[k], 1) == EG_OK;
                else if (width == 4) {
                    float f;
                    memcpy(&f, &word, sizeof(f));
                    got[k] = f;
                } else
                    memcpy(&got[k], &word, sizeof(double));
            }
            ok = ok && got[0] == sum && got[1] == lo && got[2] == hi;
            if (!ok) printf("      count %u: %.17g %.17g %.17g, want %.17g %.17g %.17g\n", counts[r], got[0], got[1], got[2], sum, lo, hi);
        }
        if (!ok) reason_has(ctx, "(the prefix cells row)");
        check(ok, kinds[t].what);
        if (g) eg_graph_free(ctx, g);
        if (p) eg_plan_free(ctx, p);
        eg_unit_free(ctx, unit);
        for (int k = 0; k < 4; ++k) eg_plane_free(ctx, made[k]), cudaFree(dev[k]);
        eg_plane_free(ctx, pi), eg_plane_free(ctx, pc);
        cudaFree(dik), cudaFree(dc);
    }
    eg_unit* unit = NULL;
    eg_plan* p = NULL;
    double* d = dev_doubles(NULL, 8);
    int32_t* map = NULL;
    uint32_t* live = NULL;
    cudaMalloc((void**)&map, 8 * sizeof(int32_t));
    cudaMalloc((void**)&live, sizeof(uint32_t));
    cudaMemset(map, 0, 8 * sizeof(int32_t));
    cudaMemset(live, 0, sizeof(uint32_t));
    struct tensor tt, tx, tm, tl;
    eg_plane *pt = wrap(ctx, &tt, d, 1, 1, 0, 1, 0), *px = wrap(ctx, &tx, d, 1, 8, 0, 1, 0);
    eg_plane *pm = wrap_typed(ctx, &tm, map, kDLInt, 32, 8, 1), *pl = wrap_typed(ctx, &tl, live, kDLUInt, 32, 1, 1);
    const int32_t slots[4] = { 0, 2, 3, 4 };
    eg_plane* planes[4] = { pt, px, pm, pl };
    int ok = load(ctx, dev_lib, "dsetcells", 0xFA, &unit) == EG_OK && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, 8, 0, NULL, NULL, &p) == EG_OK &&
             bind_planes(ctx, p, 4, slots, planes) == EG_OK && eg_record_begin(ctx) == EG_OK;
    if (ok) {
        ok = refused(eg_launch(ctx, p, NULL), EG_NOT_WRITTEN, ctx, "cells over an index set or an active set with a map are not recorded");
        ok = eg_record_abort(ctx) == EG_OK && ok;
    }
    if (!ok) reason_has(ctx, "(the map set row)");
    check(ok, "recording a DEVICE cell unit over a set with a map is refused NOT_WRITTEN by name");
    if (p) eg_plan_free(ctx, p);
    eg_unit_free(ctx, unit);
    eg_plane_free(ctx, pt), eg_plane_free(ctx, px), eg_plane_free(ctx, pm), eg_plane_free(ctx, pl);
    cudaFree(d), cudaFree(map), cudaFree(live);
}

/* eg_plane_new / eg_plane_dlpack on a device context: a DEVICE plane (kDLCUDA) and a PINNED plane (kDLCUDAHost) by their export fields and
 * the driver's own reading of the pointers; a DEVICE launch on made planes against the plain-C oracle (bitwise); the refusals of the
 * device kinds. */
static void alloc_planes(eg_ctx* ctx, eg_ctx* host, eg_unit* axpy, const double* x, const double* v, const double* want, double a) {
    const int64_t shape1[1] = { N }, shape2[2] = { 2, N }, shapep[2] = { 4, 5 };
    struct eg_plane_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = EG_PLANE_ZERO;
    d.dtype_code = kDLFloat;
    d.dtype_bits = 64;
    d.kind = EG_MEM_DEVICE;
    d.ndim = 1;
    d.shape = shape1;
    eg_plane *pdev = NULL, *ppin = NULL;
    struct DLManagedTensorVersioned *edev = NULL, *epin = NULL;
    double back[N];
    memset(back, 0x5a, sizeof(back));
    int ok = eg_plane_new(ctx, &d, &pdev) == EG_OK && eg_plane_dlpack(ctx, pdev, &edev) == EG_OK && edev->dl_tensor.data != NULL &&
             edev->dl_tensor.device.device_type == kDLCUDA && edev->dl_tensor.device.device_id == 0 && edev->dl_tensor.ndim == 1 &&
             edev->dl_tensor.shape[0] == N && edev->dl_tensor.dtype.code == kDLFloat && edev->dl_tensor.dtype.bits == 64 &&
             cudaMemcpy(back, edev->dl_tensor.data, sizeof(back), cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int i = 0; i < N; ++i) ok = ok && back[i] == 0.0;
    check(ok, "eg_plane_new DEVICE with EG_PLANE_ZERO: the export is kDLCUDA of device 0 with shape (1000), float64, and the driver reads zeros back");

    d.kind = EG_MEM_PINNED;
    d.ndim = 2;
    d.shape = shapep;
    struct cudaPointerAttributes attr;
    ok = eg_plane_new(ctx, &d, &ppin) == EG_OK && eg_plane_dlpack(ctx, ppin, &epin) == EG_OK && epin->dl_tensor.data != NULL &&
         epin->dl_tensor.device.device_type == kDLCUDAHost && epin->dl_tensor.ndim == 2 && epin->dl_tensor.shape[0] == 4 &&
         epin->dl_tensor.shape[1] == 5 && epin->dl_tensor.dtype.code == kDLFloat && epin->dl_tensor.dtype.bits == 64 &&
         (epin->dl_tensor.strides == NULL || (epin->dl_tensor.strides[0] == 5 && epin->dl_tensor.strides[1] == 1)) &&
         cudaPointerGetAttributes(&attr, epin->dl_tensor.data) == cudaSuccess && attr.type == cudaMemoryTypeHost;
    for (int i = 0; ok && i < 20; ++i) ok = ((const double*)epin->dl_tensor.data)[i] == 0.0;
    check(ok, "eg_plane_new PINNED with EG_PLANE_ZERO: the export is kDLCUDAHost with shape (4, 5), float64, zeroed, and the driver reports page-locked host memory");

    const int32_t kinds[2] = { EG_MEM_DEVICE, EG_MEM_PINNED };
    const DLDeviceType place[2] = { kDLCUDA, kDLCUDAHost };
    ok = 1;
    for (int k = 0; k < 2; ++k) {    /* the first handle is freed while the one wrapped from its export still reads */
        eg_plane *owner = NULL, *again = NULL;
        struct DLManagedTensorVersioned *first = NULL, *out = NULL, *kept = NULL;
        d.kind = kinds[k];
        ok = ok && eg_plane_new(ctx, &d, &owner) == EG_OK && eg_plane_dlpack(ctx, owner, &first) == EG_OK;
        void* data = ok ? first->dl_tensor.data : NULL;
        ok = ok && eg_plane_wrap(ctx, first, &again) == EG_OK && eg_plane_dlpack(ctx, again, &out) == EG_OK &&
             out->dl_tensor.data == data && out->dl_tensor.device.device_type == place[k] && eg_plane_free(ctx, owner) == EG_OK &&
             eg_plane_dlpack(ctx, again, &kept) == EG_OK && kept->dl_tensor.data == data && eg_plane_free(ctx, again) == EG_OK;
        if (out != NULL) out->deleter(out);
        if (kept != NULL) kept->deleter(kept);
    }
    check(ok, "a device context wraps its own export of a DEVICE and of a PINNED plane: a new handle on the same memory, in the same place, that outlives the first");

    eg_plane *pm_y = NULL, *pm_x = NULL, *pm_v = NULL;
    struct DLManagedTensorVersioned *ey = NULL, *ex = NULL, *ev = NULL;
    d.kind = EG_MEM_DEVICE;
    d.ndim = 1;
    d.shape = shape1;
    ok = eg_plane_new(ctx, &d, &pm_y) == EG_OK && eg_plane_new(ctx, &d, &pm_x) == EG_OK && eg_plane_dlpack(ctx, pm_y, &ey) == EG_OK &&
         eg_plane_dlpack(ctx, pm_x, &ex) == EG_OK;
    d.ndim = 2;
    d.shape = shape2;
    ok = ok && eg_plane_new(ctx, &d, &pm_v) == EG_OK && eg_plane_dlpack(ctx, pm_v, &ev) == EG_OK;
    ok = ok && cudaMemcpy(ex->dl_tensor.data, x, N * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(ev->dl_tensor.data, v, 2 * N * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
    eg_plan* p = NULL;
    uint64_t tiles = 7;
    if (ok) ok = plan(ctx, axpy, EG_STRUCTURE_DEVICE, 0, NULL, NULL, &p) == EG_OK && bind(ctx, p, pm_y, pm_x, pm_v, a) == EG_OK &&
                 eg_launch(ctx, p, &tiles) == EG_OK && eg_sync(ctx) == EG_OK;
    memset(back, 0, sizeof(back));
    ok = ok && tiles == 0 && cudaMemcpy(back, ey->dl_tensor.data, sizeof(back), cudaMemcpyDeviceToHost) == cudaSuccess &&
         memcmp(back, want, sizeof(back)) == 0;
    check(ok, "axpy DEVICE on eg_plane_new planes: launch, eg_sync, y bitwise == the plain-C oracle (the value the caller-plane run gives)");
    eg_plan_free(ctx, p);

    eg_graph* g = NULL;
    d.ndim = 1;
    d.shape = shape1;
    eg_plane* q = NULL;
    ok = eg_record_begin(ctx) == EG_OK && refused(eg_plane_new(ctx, &d, &q), EG_BAD_REQUEST, ctx, "outside the capture") && q == NULL &&
         eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_free(ctx, g) == EG_OK;
    check(ok, "eg_plane_new inside a DEVICE recording refused BAD_REQUEST by reason; the recording still ends");
    d.kind = EG_MEM_PINNED;
    ok = refused(eg_plane_new(host, &d, &q), EG_NOT_WRITTEN, host, "PINNED memory on a host-only context");
    d.kind = EG_MEM_DEVICE;
    ok = ok && refused(eg_plane_new(host, &d, &q), EG_NOT_WRITTEN, host, "DEVICE memory on a host-only context");
    check(ok, "eg_plane_new PINNED and DEVICE on a host-only context of a CUDA build refused NOT_WRITTEN by reason");

    /* The memory survives eg_plane_free while the export is held, and goes with the last release. */
    ok = eg_plane_free(ctx, pdev) == EG_OK && eg_plane_free(ctx, ppin) == EG_OK && cudaMemcpy(back, edev->dl_tensor.data, sizeof(back), cudaMemcpyDeviceToHost) == cudaSuccess &&
         ((double*)epin->dl_tensor.data)[19] == 0.0;
    edev->deleter(edev);
    epin->deleter(epin);
    ey->deleter(ey);
    ex->deleter(ex);
    ev->deleter(ev);
    ok = ok && eg_plane_free(ctx, pm_y) == EG_OK && eg_plane_free(ctx, pm_x) == EG_OK && eg_plane_free(ctx, pm_v) == EG_OK && eg_sync(ctx) == EG_OK &&
         cudaGetLastError() == cudaSuccess;
    check(ok, "exports of device and pinned planes are readable after eg_plane_free; their release and the planes' frees leave the driver clean");
}

/* A DEVICE plane exported, the context freed: the memory is still readable, and its release then frees it on the stream it was made on. */
static void check_close_with_device_export(void) {
    eg_status s = EG_OK;
    eg_ctx* ctx = context(EG_CTX_DEVICE, 0, &s);
    const int64_t shape1[1] = { N };
    struct eg_plane_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = EG_PLANE_ZERO;
    d.dtype_code = kDLFloat;
    d.dtype_bits = 64;
    d.kind = EG_MEM_DEVICE;
    d.ndim = 1;
    d.shape = shape1;
    eg_plane* p = NULL;
    struct DLManagedTensorVersioned* e = NULL;
    double fill[N], back[N];
    for (int i = 0; i < N; ++i) fill[i] = 0.5 * i;
    memset(back, 0, sizeof(back));
    int ok = s == EG_OK && eg_plane_new(ctx, &d, &p) == EG_OK && eg_plane_dlpack(ctx, p, &e) == EG_OK &&
             cudaMemcpy(e->dl_tensor.data, fill, sizeof(fill), cudaMemcpyHostToDevice) == cudaSuccess && eg_plane_free(ctx, p) == EG_OK &&
             eg_ctx_free(ctx) == EG_OK && eg_sync(ctx) == EG_BAD_REQUEST && reason_has(ctx, "the context is closed") &&
             cudaMemcpy(back, e->dl_tensor.data, sizeof(back), cudaMemcpyDeviceToHost) == cudaSuccess && memcmp(back, fill, sizeof(back)) == 0;
    if (e != NULL) e->deleter(e);
    ok = ok && cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess;
    check(ok, "a DEVICE export outlives eg_ctx_free (closed, readable); its release frees the memory and the driver stays clean");
}

/* One attribute of the device function @p name of the fixture's image, read through the driver API on its own: the oracle
 * of the figures the door reports (-1: the image or the driver could not be read). */
static int driver_attribute(const char* dev_lib, const char* name, int attribute) {
    void* lib = dlopen(dev_lib, RTLD_NOW);
    void* driver = dlopen("libcuda.so.1", RTLD_NOW);
    int value = -1;
    if (lib != NULL && driver != NULL) {
        typedef int (*load_fn)(void**, const void*);
        typedef int (*find_fn)(void**, void*, const char*);
        typedef int (*attr_fn)(int*, int, void*);
        const void* image = dlsym(lib, "fixture__image");
        load_fn load_data;
        find_fn find;
        attr_fn get;
        *(void**)&load_data = dlsym(driver, "cuModuleLoadData");
        *(void**)&find = dlsym(driver, "cuModuleGetFunction");
        *(void**)&get = dlsym(driver, "cuFuncGetAttribute");
        void *module = NULL, *function = NULL;
        int got = 0;
        if (image != NULL && load_data(&module, image) == 0 && find(&function, module, name) == 0 && get(&got, attribute, function) == 0)
            value = got;
    }
    return value;
}

/* The CUfunction_attribute values of cuda.h, named here as this test links the runtime only. */
enum { ATTR_MAX_THREADS = 0, ATTR_SHARED_BYTES = 1, ATTR_CONST_BYTES = 2, ATTR_LOCAL_BYTES = 3, ATTR_REGS = 4 };

/* eg_plan_entry_figures against the driver's own reads of the same functions, and eg_runner_figures of a finishing unit
 * against the launch its kernel saw (dcount writes its blockDim and gridDim into geom). */
static void figures_device(eg_ctx* ctx, const char* dev_lib) {
    enum { FN = 1000 };
    eg_unit *axpy = NULL, *count = NULL;
    check(load(ctx, dev_lib, "axpy", 0xC1, &axpy) == EG_OK && load(ctx, dev_lib, "dcount", 0xD7, &count) == EG_OK,
          "eg_unit_load axpy and dcount (a finishing device unit) for the figures");
    if (axpy == NULL || count == NULL) return;
    const char* names[2] = { "axpy", "dcount" };
    eg_unit* units[2] = { axpy, count };
    int ok = 1;
    for (int u = 0; u < 2; ++u) {
        eg_plan* p = NULL;
        struct eg_entry_figures f;
        memset(&f, 0, sizeof(f));
        f.struct_size = sizeof(f);
        ok = ok && plan_n(ctx, units[u], EG_STRUCTURE_DEVICE, FN, 0, NULL, NULL, &p) == EG_OK && eg_plan_entry_figures(ctx, p, &f) == EG_OK;
        ok = ok && f.struct_size == sizeof(f) && f.flags == EG_ENTRY_DEVICE && f.persist_regs == 0 && f.persist_max_threads == 0;
        ok = ok && f.regs > 0 && f.regs == driver_attribute(dev_lib, names[u], ATTR_REGS) &&
             f.max_threads == driver_attribute(dev_lib, names[u], ATTR_MAX_THREADS) &&
             f.local_bytes == driver_attribute(dev_lib, names[u], ATTR_LOCAL_BYTES) &&
             f.shared_bytes == driver_attribute(dev_lib, names[u], ATTR_SHARED_BYTES) &&
             f.const_bytes == driver_attribute(dev_lib, names[u], ATTR_CONST_BYTES);
        if (p) eg_plan_free(ctx, p);
    }
    check(ok, "eg_plan_entry_figures on DEVICE plans: EG_ENTRY_DEVICE, registers, max threads, local, shared and constant bytes == the driver's own reads");

    static double limit[FN];
    for (int i = 0; i < FN; ++i) limit[i] = 1.0 + i % 3;
    double *dk = dev_doubles(NULL, FN), *dl = dev_doubles(limit, FN), *dg = dev_doubles(NULL, 2);
    unsigned char* dm = NULL;
    cudaMalloc((void**)&dm, FN);
    cudaMemset(dm, 0, FN);
    struct tensor tk, tl, tg, tm;
    eg_plane *pk = wrap(ctx, &tk, dk, 1, FN, 0, 1, 0), *pl = wrap(ctx, &tl, dl, 1, FN, 0, 1, 0), *pg = wrap(ctx, &tg, dg, 1, 2, 0, 1, 0);
    memset(&tm, 0, sizeof(tm));
    tm.shape[0] = FN;
    tm.managed.version.major = DLPACK_MAJOR_VERSION;
    tm.managed.dl_tensor.data = dm;
    tm.managed.dl_tensor.device.device_type = kDLCUDA;
    tm.managed.dl_tensor.ndim = 1;
    tm.managed.dl_tensor.dtype.code = kDLBool;
    tm.managed.dl_tensor.dtype.bits = 8;
    tm.managed.dl_tensor.dtype.lanes = 1;
    tm.managed.dl_tensor.shape = tm.shape;
    eg_plane* pm = NULL;
    eg_plan* p = NULL;
    eg_runner* r = NULL;
    const int32_t slots[4] = { 0, 1, 2, 4 };
    eg_plane* planes[4] = { pk, pl, NULL, pg };
    ok = pk && pl && pg && eg_plane_wrap(ctx, &tm.managed, &pm) == EG_OK;
    planes[2] = pm;
    struct eg_runner_desc rn;
    memset(&rn, 0, sizeof(rn));
    rn.struct_size = sizeof(rn);
    rn.n_plans = 1;
    rn.plans = &p;
    rn.max_steps = 10;
    ok = ok && plan_n(ctx, count, EG_STRUCTURE_DEVICE, FN, 0, NULL, NULL, &p) == EG_OK && bind_planes(ctx, p, 4, slots, planes) == EG_OK &&
         eg_runner_new(ctx, &rn, &r) == EG_OK;
    struct eg_runner_figures f;
    memset(&f, 0, sizeof(f));
    f.struct_size = sizeof(f);
    ok = ok && eg_runner_figures(ctx, r, &f) == EG_OK && f.mode == EG_MODE_BAND && f.block == -1 && f.grid == -1 && f.chunk == -1;
    check(ok, "eg_runner_figures on a DEVICE runner before its first run: mode BAND, block, grid and chunk -1");
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    double geom[2] = { 0, 0 };
    ok = ok && eg_run(ctx, r, &rep) == EG_OK && eg_sync(ctx) == EG_OK && eg_runner_figures(ctx, r, &f) == EG_OK;
    cudaMemcpy(geom, dg, sizeof(geom), cudaMemcpyDeviceToHost);
    ok = ok && rep.finished == FN && f.mode == EG_MODE_BAND && f.chunk == -1 && f.block > 0 && f.block % 32 == 0 && (double)f.block == geom[0] &&
         (double)f.grid == geom[1] && f.grid == (FN + f.block - 1) / f.block;
    if (!ok) printf("      block %d grid %lld, the kernel saw %g x %g\n", f.block, (long long)f.grid, geom[0], geom[1]);
    check(ok, "eg_runner_figures after eg_run: block and grid == the launch the kernel saw (blockDim, gridDim), grid covers the samples");
    check(rep.launches > 0 && rep.launches_by_k[k_bin(1)] == rep.launches && f.every == 1, "a device run's launches_by_k sum into the bin of its one step a launch");
    struct eg_plan_counters counters;
    int32_t n_mix = -1;
    memset(&counters, 0, sizeof(counters));
    counters.struct_size = sizeof(counters);
    check(p != NULL && eg_plan_counters(ctx, p, &counters, NULL, 0, &n_mix) == EG_OK && counters.finished == FN && counters.steps == -1 && n_mix == 0,
          "eg_plan_counters on a DEVICE plan after eg_run: the finished counter is the mask count, no steps word, no mix (a synchronous device read)");
    if (r) eg_runner_free(ctx, r);
    int64_t at[4] = { 0, 0, 0, 0 };    /* at[L]: the samples of limit L, each finished by the L-th launch from k = 0 */
    for (int i = 0; i < FN; ++i) ++at[(int)limit[i]];
    cudaMemset(dk, 0, FN * sizeof(double));
    cudaMemset(dm, 0, FN);
    ok = p != NULL;
    for (int launch = 1; ok && launch <= 3; ++launch)
        ok = eg_launch(ctx, p, NULL) == EG_OK && eg_plan_counters(ctx, p, &counters, NULL, 0, &n_mix) == EG_OK && counters.finished == at[launch];
    check(ok, "eg_plan_counters on a DEVICE plan: each of 3 eg_launch calls reads the samples that launch finished");
    cudaMemset(dk, 0, FN * sizeof(double));
    cudaMemset(dm, 0, FN);
    eg_graph* g = NULL;
    ok = p != NULL && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    for (int replay = 1; ok && replay <= 3; ++replay)
        ok = eg_graph_launch(ctx, g) == EG_OK && eg_plan_counters(ctx, p, &counters, NULL, 0, &n_mix) == EG_OK && counters.finished == at[replay];
    check(ok, "eg_plan_counters on a DEVICE plan: each replay of a recorded launch reads the samples that replay finished");
    if (g) eg_graph_free(ctx, g);
    if (p) eg_plan_free(ctx, p);
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, pl);
    eg_plane_free(ctx, pm);
    eg_plane_free(ctx, pg);
    eg_unit_free(ctx, axpy);
    eg_unit_free(ctx, count);
    cudaFree(dk);
    cudaFree(dl);
    cudaFree(dg);
    cudaFree(dm);
}

/* ---- eg_runner_reset on the device ---- */

#define DN 5000

struct dcount {
    eg_plan* plan;
    eg_runner* runner;
    double *dk, *dl;
    unsigned char* dm;
    double k[DN], limit[DN];
    unsigned char mask[DN];
    struct tensor tk, tl, tm;
    eg_plane *pk, *pl, *pm;
};

/* The id of the one member of the device context @p ctx: the device its planes are wrapped on. */
static int member_of(eg_ctx* ctx) {
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    return eg_ctx_info(ctx, &info) == EG_OK ? info.member : -1;
}

/* A plane of @p n elements of @p code / @p bits over device memory @p data. */
static eg_plane* wrap_device_rows(eg_ctx* ctx, struct tensor* t, void* data, int64_t rows, int64_t n, uint8_t code, uint8_t bits) {
    eg_plane* p = wrap(ctx, t, data, rows > 1 ? 2 : 1, rows > 1 ? rows : n, rows > 1 ? n : 0, 1, member_of(ctx));
    if (p == NULL) return NULL;
    eg_plane_free(ctx, p);
    t->managed.dl_tensor.dtype.code = code;
    t->managed.dl_tensor.dtype.bits = bits;
    p = NULL;
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

static eg_plane* wrap_device_typed(eg_ctx* ctx, struct tensor* t, void* data, int64_t n, uint8_t code, uint8_t bits) {
    return wrap_device_rows(ctx, t, data, 1, n, code, bits);
}

/* limit_i in 1..50; every 97th sample starts finished. */
static void dcount_inputs(struct dcount* c) {
    for (int i = 0; i < DN; ++i) c->k[i] = 0.0, c->limit[i] = (double)(1 + (i * 37) % 50), c->mask[i] = i % 97 == 0;
    cuda_ok(cudaMemcpy(c->dk, c->k, sizeof(c->k), cudaMemcpyHostToDevice), "cudaMemcpy k");
    cuda_ok(cudaMemcpy(c->dl, c->limit, sizeof(c->limit), cudaMemcpyHostToDevice), "cudaMemcpy limit");
    cuda_ok(cudaMemcpy(c->dm, c->mask, sizeof(c->mask), cudaMemcpyHostToDevice), "cudaMemcpy mask");
}

static eg_status dcount_new_n(eg_ctx* ctx, eg_unit* unit, int64_t every, double theta, int64_t n, struct dcount* c) {
    memset(c, 0, sizeof(*c));
    if (!(cuda_ok(cudaMalloc((void**)&c->dk, sizeof(c->k)), "cudaMalloc k") && cuda_ok(cudaMalloc((void**)&c->dl, sizeof(c->limit)), "cudaMalloc limit") &&
          cuda_ok(cudaMalloc((void**)&c->dm, sizeof(c->mask)), "cudaMalloc mask")))
        return EG_FAULT;
    c->pk = wrap(ctx, &c->tk, c->dk, 1, n, 0, 1, member_of(ctx));
    c->pl = wrap(ctx, &c->tl, c->dl, 1, n, 0, 1, member_of(ctx));
    c->pm = wrap_device_typed(ctx, &c->tm, c->dm, n, kDLBool, 8);
    if (!(c->pk && c->pl && c->pm)) return EG_FAULT;
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane* planes[3] = { c->pk, c->pl, c->pm };
    eg_status s = plan_n(ctx, unit, EG_STRUCTURE_DEVICE, n, 0, NULL, NULL, &c->plan);
    if (s == EG_OK) s = bind_planes(ctx, c->plan, 3, slots, planes);
    struct eg_runner_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_plans = 1;
    d.plans = &c->plan;
    d.max_steps = 1000;
    d.every = every;
    if (theta > 0) d.flags = EG_RUN_REORDER, d.reorder_theta = theta;
    if (s == EG_OK) s = eg_runner_new(ctx, &d, &c->runner);
    return s;
}

static eg_status dcount_new(eg_ctx* ctx, eg_unit* unit, int64_t every, double theta, struct dcount* c) {
    return dcount_new_n(ctx, unit, every, theta, DN, c);
}

static eg_status dcount_run(eg_ctx* ctx, struct dcount* c, struct eg_run_report* rep) {
    memset(rep, 0, sizeof(*rep));
    rep->struct_size = sizeof(*rep);
    eg_status s = eg_run(ctx, c->runner, rep);
    if (s == EG_OK) s = eg_sync(ctx);
    cudaMemcpy(c->k, c->dk, sizeof(c->k), cudaMemcpyDeviceToHost);
    cudaMemcpy(c->mask, c->dm, sizeof(c->mask), cudaMemcpyDeviceToHost);
    return s;
}

static void dcount_free(eg_ctx* ctx, struct dcount* c) {
    eg_runner_free(ctx, c->runner);
    eg_plan_free(ctx, c->plan);
    eg_plane_free(ctx, c->pk);
    eg_plane_free(ctx, c->pl);
    eg_plane_free(ctx, c->pm);
    cudaFree(c->dk);
    cudaFree(c->dl);
    cudaFree(c->dm);
}

static void runner_follows_scope(eg_ctx* ctx, eg_unit* active);
static void default_stream_capture_rows(eg_ctx* ctx, eg_unit* plain, eg_unit* active);

/* Run, eg_runner_reset, write the inputs again, run again: planes and report bitwise those of a fresh runner's run. */
static void reset_device_case(eg_ctx* ctx, eg_unit* unit, int64_t every, double theta, const char* what) {
    static struct dcount fresh, reused;
    struct eg_run_report rf, r1, r2;
    eg_status s = dcount_new(ctx, unit, every, theta, &fresh);
    if (s == EG_OK) dcount_inputs(&fresh), s = dcount_run(ctx, &fresh, &rf);
    if (s == EG_OK) s = dcount_new(ctx, unit, every, theta, &reused);
    if (s == EG_OK) dcount_inputs(&reused), s = dcount_run(ctx, &reused, &r1);
    if (s == EG_OK) s = eg_runner_reset(ctx, reused.runner);
    if (s == EG_OK) s = eg_sync(ctx);
    cudaMemcpy(reused.mask, reused.dm, sizeof(reused.mask), cudaMemcpyDeviceToHost);
    int cleared = 1;
    for (int i = 0; i < DN; ++i) cleared &= reused.mask[i] == 0;
    if (s == EG_OK) dcount_inputs(&reused), s = dcount_run(ctx, &reused, &r2);
    int same = memcmp(reused.k, fresh.k, sizeof(fresh.k)) == 0 && memcmp(reused.mask, fresh.mask, sizeof(fresh.mask)) == 0 &&
               r2.n == rf.n && r2.finished == rf.finished && r2.launches == rf.launches && r2.steps == rf.steps &&
               r2.mapped == rf.mapped && r2.compactions == rf.compactions && r2.reorders == rf.reorders && r2.flags == rf.flags;
    if (!same) printf("      fresh: %lld finished %lld launches %lld compactions %lld reorders; again: %lld %lld %lld %lld\n", (long long)rf.finished,
                      (long long)rf.launches, (long long)rf.compactions, (long long)rf.reorders, (long long)r2.finished,
                      (long long)r2.launches, (long long)r2.compactions, (long long)r2.reorders);
    check(s == EG_OK && cleared && same, what);
    dcount_free(ctx, &fresh);
    dcount_free(ctx, &reused);
}

/* ---- SEGMENTED groups under a runner on the device (host-stepped) ---- */

struct dset {
    double *dk, *dl, *dp;
    unsigned char* dm;
    double k[SGN], limit[SGN], pos[SGN];
    unsigned char mask[SGN];
    struct tensor t[4];
    eg_plane* pl[4];
    eg_plan* plan;
};

static void dset_upload(struct dset* q, int dynamic) {
    for (int i = 0; i < SGN; ++i) {
        q->k[i] = dynamic ? DG_K0(i) : 0.0;
        q->limit[i] = dynamic ? 7.0 : (double)(2 + i % 9);
        q->pos[i] = -1.0;
        q->mask[i] = 0;
    }
    cudaMemcpy(q->dk, q->k, sizeof(q->k), cudaMemcpyHostToDevice);
    cudaMemcpy(q->dl, q->limit, sizeof(q->limit), cudaMemcpyHostToDevice);
    cudaMemcpy(q->dp, q->pos, sizeof(q->pos), cudaMemcpyHostToDevice);
    cudaMemcpy(q->dm, q->mask, sizeof(q->mask), cudaMemcpyHostToDevice);
}

static int dset_new(eg_ctx* ctx, eg_unit* unit, int dynamic, int with_pos, struct dset* q) {
    memset(q, 0, sizeof(*q));
    cudaMalloc((void**)&q->dk, sizeof(q->k));
    cudaMalloc((void**)&q->dl, sizeof(q->limit));
    cudaMalloc((void**)&q->dp, sizeof(q->pos));
    cudaMalloc((void**)&q->dm, sizeof(q->mask));
    dset_upload(q, dynamic);
    q->pl[0] = wrap(ctx, &q->t[0], q->dk, 1, SGN, 0, 1, 0);
    q->pl[1] = wrap(ctx, &q->t[1], q->dl, 1, SGN, 0, 1, 0);
    q->pl[2] = wrap_device_typed(ctx, &q->t[2], q->dm, SGN, kDLBool, 8);
    q->pl[3] = with_pos ? wrap(ctx, &q->t[3], q->dp, 1, SGN, 0, 1, 0) : NULL;
    const int32_t slots[4] = { 0, 1, 2, 7 };
    const int n = with_pos ? 4 : 3;
    eg_status s = q->pl[0] && q->pl[1] && q->pl[2] && (q->pl[3] || !with_pos) ? plan_n(ctx, unit, EG_STRUCTURE_DEVICE, SGN, 0, NULL, NULL, &q->plan) : EG_FAULT;
    if (s == EG_OK) s = bind_planes(ctx, q->plan, n, slots, q->pl);
    return s == EG_OK;
}

static void dset_read(eg_ctx* ctx, struct dset* q) {
    eg_sync(ctx);
    cudaMemcpy(q->k, q->dk, sizeof(q->k), cudaMemcpyDeviceToHost);
    cudaMemcpy(q->pos, q->dp, sizeof(q->pos), cudaMemcpyDeviceToHost);
    cudaMemcpy(q->mask, q->dm, sizeof(q->mask), cudaMemcpyDeviceToHost);
}

static void dset_free(eg_ctx* ctx, struct dset* q) {
    eg_plan_free(ctx, q->plan);
    for (int i = 0; i < 4; ++i)
        if (q->pl[i] != NULL) eg_plane_free(ctx, q->pl[i]);
    cudaFree(q->dk), cudaFree(q->dl), cudaFree(q->dp), cudaFree(q->dm);
}

static int dset_same(const struct dset* a, const struct dset* b, int with_pos) {
    return memcmp(a->k, b->k, sizeof(a->k)) == 0 && memcmp(a->mask, b->mask, sizeof(a->mask)) == 0 &&
           (!with_pos || memcmp(a->pos, b->pos, sizeof(a->pos)) == 0);
}

/* The group's plan launched one step at a time by the caller, with the runner's finish rule. */
static int64_t dset_launch_loop(eg_ctx* ctx, struct dset* q, int64_t max_steps) {
    int64_t launches = 0;
    uint64_t tiles = 0;
    dset_read(ctx, q);
    while (launches < max_steps && seg_done(q->mask) != SGN && eg_launch(ctx, q->plan, &tiles) == EG_OK) ++launches, dset_read(ctx, q);
    return launches;
}

static eg_status dset_run(eg_ctx* ctx, struct dset* q, int64_t max_steps, eg_runner** r, struct eg_run_report* rep) {
    struct eg_runner_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_plans = 1;
    d.plans = &q->plan;
    d.max_steps = max_steps;
    memset(rep, 0, sizeof(*rep));
    rep->struct_size = sizeof(*rep);
    eg_status s = eg_runner_new(ctx, &d, r);
    if (s == EG_OK) s = eg_run(ctx, *r, rep);
    dset_read(ctx, q);
    return s;
}

/* The report of two runs is the same record (the wall time of a capture is no part of a host-stepped group's). */
static int same_report(const struct eg_run_report* a, const struct eg_run_report* b) {
    return a->n == b->n && a->finished == b->finished && a->launches == b->launches && a->steps == b->steps && a->mapped == b->mapped &&
           a->flags == b->flags && a->mode == b->mode && a->compactions == b->compactions && a->reorders == b->reorders;
}

/* The largest |fused.k - segmented.k| over the samples, against the bound n eps M. The two are different compiled units, so their k is not bitwise.
 * Derivation: every addition into k is a multiple of 0.125 of at least 0.125 and at most 0.25 and a sample stops at its first k >= limit, so a sample takes at
 * most n = Lmax / 0.125 + 1 additions over the run, each rounded once (error <= eps / 2 of a value below M) in each of the two orders:
 * |diff| <= n eps M with M = Lmax + 0.25 the cap of k, eps = DBL_EPSILON, Lmax the largest limit. @p bound and @p worst receive the two sides. */
static int fused_k_within_bound(const struct dset* fused, const struct dset* segmented, double* bound, double* worst) {
    double lmax = 0.0;
    for (int i = 0; i < SGN; ++i) lmax = fmax(lmax, segmented->limit[i]);
    *bound = (lmax / 0.125 + 1.0) * DBL_EPSILON * (lmax + 0.25);
    *worst = 0.0;
    for (int i = 0; i < SGN; ++i) *worst = fmax(*worst, fabs(fused->k[i] - segmented->k[i]));
    return *worst <= *bound;
}

/* One SEGMENTED group (static or dynamic selector) under a DEVICE runner, host-stepped: the runner against the plan launched by hand, the fused unit within the
 * derived bound, reset and a fresh runner, a cut at 3 steps, the refusals and the figures. Same code and same data are compared bitwise; the fused unit is another computation. */
static void segmented_group_rows(eg_ctx* ctx, const char* name, int dynamic, eg_unit* segmented, eg_unit* fused) {
    static struct dset hand, run, fus, fresh, cut_hand, cut_run, first;
    struct eg_run_report rep, rep2, repf, repc, repd;
    eg_runner *r = NULL, *rf = NULL, *rn = NULL, *rc = NULL;
    char what[320];
    check(dset_new(ctx, segmented, dynamic, dynamic, &hand) && dset_new(ctx, segmented, dynamic, dynamic, &run) && dset_new(ctx, fused, dynamic, 0, &fus) &&
              dset_new(ctx, segmented, dynamic, dynamic, &fresh) && dset_new(ctx, segmented, dynamic, dynamic, &cut_hand) && dset_new(ctx, segmented, dynamic, dynamic, &cut_run),
          "the SEGMENTED group's plans and the fused unit's plan on the device");
    const int64_t want = dset_launch_loop(ctx, &hand, 1000);
    snprintf(what, sizeof(what), "the %s device group launched by hand until done: %lld launches", name, (long long)want);
    check(seg_done(hand.mask) == SGN && (dynamic || want == 5), what);
    /* (a) the runner against the hand loop, report in full */
    int ok = dset_run(ctx, &run, 1000, &r, &rep) == EG_OK && dset_same(&run, &hand, dynamic);
    snprintf(what, sizeof(what), "%s: a DEVICE runner over a SEGMENTED group equals the plan launched step by step (planes bitwise) and reports launches = steps = %lld, finished = samples, mapped = launches x samples, mode BAND, DONE|EXACT_STEPS", name, (long long)want);
    check(ok && rep.launches == want && rep.steps == want && rep.finished == SGN && rep.mapped == want * SGN && rep.mode == EG_MODE_BAND &&
              rep.flags == (EG_REPORT_DONE | EG_REPORT_EXACT_STEPS), what);
    /* (b) the fused unit: mask and launches are integers, k is within the derived bound */
    double bound = 0.0, worst = 0.0;
    ok = dset_run(ctx, &fus, 1000, &rf, &repf) == EG_OK && fused_k_within_bound(&fus, &hand, &bound, &worst) && memcmp(fus.mask, hand.mask, sizeof(hand.mask)) == 0 &&
         repf.launches == want && repf.mode == EG_MODE_BAND;
    snprintf(what, sizeof(what), "%s: the fused unit (the captured loop) equals it: mask and launches exact, k within n eps M (max |diff| %.3e, bound %.3e)", name, worst, bound);
    check(ok, what);
    /* (c) reset and a second run equal the first, report included, and a fresh runner on the same data */
    memcpy(first.k, run.k, sizeof(run.k)), memcpy(first.mask, run.mask, sizeof(run.mask)), memcpy(first.pos, run.pos, sizeof(run.pos));
    dset_upload(&run, dynamic);
    memset(&rep2, 0, sizeof(rep2)), rep2.struct_size = sizeof(rep2);
    ok = eg_runner_reset(ctx, r) == EG_OK && eg_run(ctx, r, &rep2) == EG_OK && (dset_read(ctx, &run), dset_same(&run, &first, dynamic)) && same_report(&rep, &rep2);
    memset(&repc, 0, sizeof(repc)), repc.struct_size = sizeof(repc);
    ok = ok && dset_run(ctx, &fresh, 1000, &rn, &repc) == EG_OK && dset_same(&fresh, &run, dynamic) && same_report(&repc, &rep2);
    snprintf(what, sizeof(what), "%s: eg_runner_reset then a second run equals the first, report included, and a fresh runner on the same data (bitwise)", name);
    check(ok, what);
    /* (d) a cut at 3 steps */
    const int64_t cut = dset_launch_loop(ctx, &cut_hand, 3);
    ok = dset_run(ctx, &cut_run, 3, &rc, &repd) == EG_OK && dset_same(&cut_run, &cut_hand, dynamic);
    snprintf(what, sizeof(what), "%s: max_steps 3 equals the hand loop cut at 3 (planes bitwise), finished %lld < %d, flags EXACT_STEPS only", name, (long long)repd.finished, SGN);
    check(ok && cut == 3 && repd.launches == 3 && repd.finished < SGN && repd.finished == seg_done(cut_hand.mask) && repd.flags == EG_REPORT_EXACT_STEPS, what);
    /* (e) refusals, by status and sentence */
    struct eg_runner_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.n_plans = 1, d.plans = &run.plan, d.max_steps = 10;
    eg_runner* x = NULL;
    eg_plan* two[2] = { run.plan, fresh.plan };
    d.n_plans = 2, d.plans = two;
    check(refused(eg_runner_new(ctx, &d, &x), EG_NOT_WRITTEN, ctx, "is the whole step of its runner, not one plan of several") && x == NULL, "a second plan beside a SEGMENTED group: NOT_WRITTEN");
    d.n_plans = 1, d.plans = &run.plan, d.events = EG_EVENTS_REFINE;
    check(refused(eg_runner_new(ctx, &d, &x), EG_NOT_WRITTEN, ctx, "is not recorded or refined") && x == NULL, "EG_EVENTS_REFINE over a SEGMENTED group: NOT_WRITTEN");
    const eg_derived_role tape_role = EG_DERIVED_TAPE;
    eg_unit* const tape_unit = segmented;   /* a well-formed derived set: the group's own rule refuses before the units are read */
    d.events = 0, d.flags = EG_RUN_RECORD, d.n_derived = 1, d.derived_roles = &tape_role, d.derived_units = &tape_unit;
    check(refused(eg_runner_new(ctx, &d, &x), EG_NOT_WRITTEN, ctx, "is not recorded or refined") && x == NULL, "EG_RUN_RECORD over a SEGMENTED group: NOT_WRITTEN");
    d.n_derived = 0, d.derived_roles = NULL, d.derived_units = NULL;
    d.flags = EG_RUN_REORDER;
    check(refused(eg_runner_new(ctx, &d, &x), EG_BAD_REQUEST, ctx, "nothing to reorder") && x == NULL, "EG_RUN_REORDER over a SEGMENTED group: BAD_REQUEST");
    d.flags = 0, d.every = 4;
    check(refused(eg_runner_new(ctx, &d, &x), EG_BAD_REQUEST, ctx, "steps per launch") && x == NULL, "every over a SEGMENTED group: BAD_REQUEST");
    /* (f) the figures after a run: the report's mode, and no launch of its own (the runner steps the group) */
    struct eg_runner_figures fig;
    memset(&fig, 0, sizeof(fig));
    fig.struct_size = sizeof(fig);
    snprintf(what, sizeof(what), "%s: eg_runner_figures after a SEGMENTED run: mode BAND, block, chunk and grid -1; the report's launches equal the hand count %lld", name, (long long)want);
    check(eg_runner_figures(ctx, r, &fig) == EG_OK && fig.mode == EG_MODE_BAND && fig.block == -1 && fig.chunk == -1 && fig.grid == -1 && rep.launches == want, what);
    /* (g) a launch of the group reads its classes back: under a caller's own capture it is refused by name */
    cudaStream_t own = NULL;
    cudaGraph_t graph = NULL;
    dset_upload(&hand, dynamic);
    ok = cudaStreamCreate(&own) == cudaSuccess && eg_stream_use(ctx, (uint64_t)(uintptr_t)own) == EG_OK &&
         cudaStreamBeginCapture(own, cudaStreamCaptureModeRelaxed) == cudaSuccess;
    snprintf(what, sizeof(what), "%s: a launch of the group under a caller's own stream capture: BAD_REQUEST naming the capture", name);
    check(ok && refused(eg_launch(ctx, hand.plan, NULL), EG_BAD_REQUEST, ctx, "eg_launch: the stream in scope is being captured"), what);
    ok = cudaStreamEndCapture(own, &graph) == cudaSuccess && cudaGraphDestroy(graph) == cudaSuccess && eg_stream_use(ctx, 0) == EG_OK &&
         cudaStreamDestroy(own) == cudaSuccess && dset_launch_loop(ctx, &hand, 1000) == want;
    snprintf(what, sizeof(what), "%s: after that capture ends the group launches until done as before", name);
    check(ok, what);
    eg_runner_free(ctx, r), eg_runner_free(ctx, rf), eg_runner_free(ctx, rn), eg_runner_free(ctx, rc);
    dset_free(ctx, &hand), dset_free(ctx, &run), dset_free(ctx, &fus), dset_free(ctx, &fresh), dset_free(ctx, &cut_hand), dset_free(ctx, &cut_run);
}

/* A device plane asked while the caller captures: on the stream in scope, or on a blocking stream while the driver's default
 * stream is in scope, it is refused before the driver is asked and the capture lives on. */
static void alloc_under_capture_rows(eg_ctx* ctx) {
    cudaStream_t own = NULL;
    cudaGraph_t graph = NULL;
    eg_plane* q = NULL;
    const int64_t four = 4;
    struct eg_plane_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = EG_MEM_DEVICE;
    d.ndim = 1;
    d.dtype_code = kDLFloat;
    d.dtype_bits = 64;
    d.shape = &four;
    int ok = cudaStreamCreate(&own) == cudaSuccess && eg_stream_use(ctx, (uint64_t)(uintptr_t)own) == EG_OK &&
             cudaStreamBeginCapture(own, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    check(ok && refused(eg_plane_new(ctx, &d, &q), EG_BAD_REQUEST, ctx, "is recording the stream in scope") && q == NULL,
          "eg_plane_new while a caller's capture records the stream in scope: BAD_REQUEST naming the capture");
    ok = cudaStreamEndCapture(own, &graph) == cudaSuccess && cudaGraphDestroy(graph) == cudaSuccess && eg_stream_use(ctx, 0) == EG_OK;
    check(ok, "that capture ends as usual after the refusal");
    graph = NULL;
    ok = cudaStreamBeginCapture(own, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    check(ok && refused(eg_plane_new(ctx, &d, &q), EG_BAD_REQUEST, ctx, "a CUDA stream capture is open and the driver's default stream") && q == NULL,
          "eg_plane_new while a caller's capture records another stream: BAD_REQUEST naming the capture");
    ok = cudaStreamEndCapture(own, &graph) == cudaSuccess && cudaGraphDestroy(graph) == cudaSuccess && eg_plane_new(ctx, &d, &q) == EG_OK && eg_stream_sync(ctx, 0) == EG_OK && cudaStreamDestroy(own) == cudaSuccess;
    check(ok, "that capture ends as usual too, and a plane is made as before");
    eg_plane_free(ctx, q);
}

static void check_segmented_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit *cls = NULL, *k1 = NULL, *k0 = NULL, *fused = NULL, *dk1 = NULL, *dsw = NULL, *dk0 = NULL, *dgf = NULL;
    check(load(ctx, dev_lib, "dsg__cls", 0xF1, &cls) == EG_OK && load(ctx, dev_lib, "dsg__k1", 0xF3, &k1) == EG_OK &&
              load(ctx, dev_lib, "dsgf", 0xF4, &fused) == EG_OK && load(ctx, dev_lib, "ddg__k1", 0xF6, &dk1) == EG_OK &&
              load(ctx, dev_lib, "ddg__sweep", 0xF7, &dsw) == EG_OK && load(ctx, dev_lib, "ddgf", 0xF8, &dgf) == EG_OK,
          "eg_unit_load of the device SEGMENTED groups' member units and fused units");
    eg_unit* sdeps[2] = { k1, cls };
    eg_unit* ddeps[2] = { dk1, dsw };
    {
        struct eg_unit_ref r0 = { .struct_size = sizeof(r0), .name = "dsg__k0" }, r1 = { .struct_size = sizeof(r1), .name = "ddg__k0" };
        memset(r0.digest, 0xF2, EG_DIGEST_BYTES), memset(r1.digest, 0xF5, EG_DIGEST_BYTES);
        struct eg_unit_load_desc d = { .struct_size = sizeof(d), .path = dev_lib, .unit = &r0, .deps = sdeps, .n_deps = 2 };
        eg_status a = eg_unit_load(ctx, &d, &k0);
        d.unit = &r1, d.deps = ddeps;
        check(a == EG_OK && eg_unit_load(ctx, &d, &dk0) == EG_OK, "eg_unit_load of both groups' first branch units with the group's units in deps");
    }
    if (k0 == NULL || dk0 == NULL || fused == NULL || dgf == NULL) return;
    segmented_group_rows(ctx, "static", 0, k0, fused);
    segmented_group_rows(ctx, "dynamic", 1, dk0, dgf);
    struct eg_run_report rep;
    {   /* the key refresh schedule, through the position plane: a refresh at launch 1 and at launch 4, none at 2 or 3 */
        static struct dset c;
        double mk[SGN], ml[SGN], mp[SGN], runpos[4][SGN];
        unsigned char mm[SGN];
        int64_t refreshes[16];
        int n_ref = 0;
        for (int i = 0; i < SGN; ++i) mk[i] = DG_K0(i), ml[i] = 7.0, mp[i] = -1.0, mm[i] = 0;
        dg_model_device(mk, ml, mm, mp, 1000, refreshes, &n_ref);
        check(n_ref >= 2 && refreshes[0] == 1 && refreshes[1] == 4, "the device model refreshes its sort key at launch 1 and next at launch 4 (12 stale of 200 live)");
        int agree = 1;
        for (int cut = 2; cut <= 5; ++cut) {
            for (int i = 0; i < SGN; ++i) mk[i] = DG_K0(i), mp[i] = -1.0, mm[i] = 0;
            dg_model_device(mk, ml, mm, mp, cut, refreshes, &n_ref);
            eg_runner* rc = NULL;
            agree &= dset_new(ctx, dk0, 1, 1, &c) && dset_run(ctx, &c, cut, &rc, &rep) == EG_OK && memcmp(c.k, mk, sizeof(mk)) == 0 &&
                     memcmp(c.mask, mm, sizeof(mm)) == 0 && memcmp(c.pos, mp, sizeof(mp)) == 0 && rep.launches == cut;
            if (cut <= 5 && cut >= 2) memcpy(runpos[cut - 2 < 4 ? cut - 2 : 3], c.pos, sizeof(c.pos));
            eg_runner_free(ctx, rc);
            dset_free(ctx, &c);
        }
        check(agree, "the dynamic DEVICE group under a runner for 2 to 5 launches: planes and positions as the device model");
        check(memcmp(runpos[0], runpos[1], sizeof(runpos[0])) == 0 && memcmp(runpos[1], runpos[2], sizeof(runpos[0])) != 0,
              "the positions are the same after 2 and 3 launches and differ after 4: the key is refreshed at launch 4 and not before");
    }
    eg_unit_free(ctx, k0), eg_unit_free(ctx, k1), eg_unit_free(ctx, cls), eg_unit_free(ctx, fused), eg_unit_free(ctx, dk0), eg_unit_free(ctx, dk1),
        eg_unit_free(ctx, dsw), eg_unit_free(ctx, dgf);
}

/* The static and dynamic groups again as the units "dsg<twin>" and "ddg<twin>" (digest bytes @p digest + 1 ..), which differ from dsg and ddg in
 * how they are built and not in what they compute, so every row of segmented_group_rows holds for them; @p how names the difference. */
static void check_segmented_twin_device(eg_ctx* ctx, const char* dev_lib, const char* twin, int digest, const char* how) {
    static const char* const members[6] = { "dsg%s__cls", "dsg%s__k0", "dsg%s__k1", "ddg%s__k0", "ddg%s__k1", "ddg%s__sweep" };
    static const int bytes[6] = { 1, 2, 3, 5, 6, 7 };
    enum { CLS, K0, K1, DK0, DK1, SWEEP };
    char name[6][32], what[160];
    eg_unit *u[6] = { NULL }, *fused = NULL, *dgf = NULL;
    int ok = load(ctx, dev_lib, "dsgf", 0xF4, &fused) == EG_OK && load(ctx, dev_lib, "ddgf", 0xF8, &dgf) == EG_OK;
    for (int m = 0; m < 6; ++m) {
        snprintf(name[m], sizeof(name[m]), members[m], twin);
        if (m != K0 && m != DK0) ok = ok && load(ctx, dev_lib, name[m], digest + bytes[m], &u[m]) == EG_OK;
    }
    eg_unit* sdeps[2] = { u[K1], u[CLS] };
    eg_unit* ddeps[2] = { u[DK1], u[SWEEP] };
    struct eg_unit_ref r0 = { .struct_size = sizeof(r0), .name = name[K0] }, r1 = { .struct_size = sizeof(r1), .name = name[DK0] };
    memset(r0.digest, digest + bytes[K0], EG_DIGEST_BYTES), memset(r1.digest, digest + bytes[DK0], EG_DIGEST_BYTES);
    struct eg_unit_load_desc d = { .struct_size = sizeof(d), .path = dev_lib, .unit = &r0, .deps = sdeps, .n_deps = 2 };
    ok = ok && eg_unit_load(ctx, &d, &u[K0]) == EG_OK;
    d.unit = &r1, d.deps = ddeps;
    ok = ok && eg_unit_load(ctx, &d, &u[DK0]) == EG_OK;
    snprintf(what, sizeof(what), "eg_unit_load of the device SEGMENTED groups %s", how);
    check(ok, what);
    if (ok) {
        snprintf(what, sizeof(what), "static, %s", how);
        segmented_group_rows(ctx, what, 0, u[K0], fused);
        snprintf(what, sizeof(what), "dynamic, %s", how);
        segmented_group_rows(ctx, what, 1, u[DK0], dgf);
    }
    eg_unit_free(ctx, u[K0]), eg_unit_free(ctx, u[DK0]);    /* before the units they hold */
    eg_unit_free(ctx, u[CLS]), eg_unit_free(ctx, u[K1]), eg_unit_free(ctx, u[DK1]), eg_unit_free(ctx, u[SWEEP]), eg_unit_free(ctx, fused), eg_unit_free(ctx, dgf);
}

/* ---- an AUTO group that names its segmented set, on the device ---- */

/* One run's planes on the device: k, limit, how and mask of the "dsga" group (struct dset's pos plane is how: slot 5 here), the units' own slot order. */
static int dauto_new(eg_ctx* ctx, eg_unit* unit, int n1, int l1, int with_how, struct dset* q) {
    memset(q, 0, sizeof(*q));
    cudaMalloc((void**)&q->dk, sizeof(q->k));
    cudaMalloc((void**)&q->dl, sizeof(q->limit));
    cudaMalloc((void**)&q->dp, sizeof(q->pos));
    cudaMalloc((void**)&q->dm, sizeof(q->mask));
    auto_fill(q->k, q->limit, q->pos, q->mask, n1, l1);
    cudaMemcpy(q->dk, q->k, sizeof(q->k), cudaMemcpyHostToDevice);
    cudaMemcpy(q->dl, q->limit, sizeof(q->limit), cudaMemcpyHostToDevice);
    cudaMemcpy(q->dp, q->pos, sizeof(q->pos), cudaMemcpyHostToDevice);
    cudaMemcpy(q->dm, q->mask, sizeof(q->mask), cudaMemcpyHostToDevice);
    q->pl[0] = wrap(ctx, &q->t[0], q->dk, 1, SGN, 0, 1, 0);
    q->pl[1] = wrap(ctx, &q->t[1], q->dl, 1, SGN, 0, 1, 0);
    q->pl[2] = wrap_device_typed(ctx, &q->t[2], q->dm, SGN, kDLBool, 8);
    q->pl[3] = with_how ? wrap(ctx, &q->t[3], q->dp, 1, SGN, 0, 1, 0) : NULL;
    const int32_t slots[4] = { 0, 1, 2, 5 };
    eg_status s = q->pl[0] && q->pl[1] && q->pl[2] && (q->pl[3] || !with_how) ? plan_n(ctx, unit, EG_STRUCTURE_DEVICE, SGN, 0, NULL, NULL, &q->plan) : EG_FAULT;
    if (s == EG_OK) s = bind_planes(ctx, q->plan, with_how ? 4 : 3, slots, q->pl);
    return s == EG_OK;
}

static void check_auto_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit *cls = NULL, *k1 = NULL, *k0 = NULL, *fused = NULL, *auto_unit[4] = { NULL, NULL, NULL, NULL };
    const char* names[4] = { "dsga_rare", "dsga_even", "dsga_scalar", "dsga_heavy" };
    check(load(ctx, dev_lib, "dsga__cls", 0x91, &cls) == EG_OK && load(ctx, dev_lib, "dsga__k1", 0x93, &k1) == EG_OK && load(ctx, dev_lib, "dsgf", 0xF4, &fused) == EG_OK,
          "eg_unit_load of the device AUTO group's classify and second branch units");
    eg_unit* sdeps[2] = { k1, cls };
    {
        struct eg_unit_ref r0 = { .struct_size = sizeof(r0), .name = "dsga__k0" };
        memset(r0.digest, 0x92, EG_DIGEST_BYTES);
        struct eg_unit_load_desc d = { .struct_size = sizeof(d), .path = dev_lib, .unit = &r0, .deps = sdeps, .n_deps = 2 };
        check(cls && k1 && eg_unit_load(ctx, &d, &k0) == EG_OK, "eg_unit_load of the device AUTO group's first branch unit with the group's units in deps");
    }
    eg_unit* adeps[3] = { k0, k1, cls };
    for (int u = 0; u < 4 && k0 != NULL; ++u) {
        struct eg_unit_ref r = { .struct_size = sizeof(r), .name = names[u] };
        memset(r.digest, 0x94 + u, EG_DIGEST_BYTES);
        struct eg_unit_load_desc d = { .struct_size = sizeof(d), .path = dev_lib, .unit = &r, .deps = adeps, .n_deps = 3 };
        check(eg_unit_load(ctx, &d, &auto_unit[u]) == EG_OK, "eg_unit_load of a device AUTO unit naming its segmented set");
    }
    if (k0 == NULL || fused == NULL || auto_unit[3] == NULL) return;
    /* The recorded runs are the ones the old stack decides the same way on five GPUs from a P2000 to an H100 (recorded once from the old stack, eagle 0.7.5; frozen), so the expectation does
     * not depend on this one; its decision on any weights is proved equal to Dispatch.h's by tests/test_DispatchPolicy.cpp. */
    char path[512];
    snprintf(path, sizeof(path), "%s/auto_decisions_device.txt", EG_TEST_DIR);
    FILE* f = fopen(path, "r");
    check(f != NULL, "the recorded device decisions of the old stack are present");
    char line[256];
    int rows = 0, agree = 0, switched = 0, fused_from_start = 0, segmented_to_end = 0;
    while (f != NULL && fgets(line, sizeof(line), f) != NULL) {
        char name[32];
        int n1, l1, max_steps, want_seg, want_total;
        if (line[0] == '#' || sscanf(line, "%31s %d %d %d %d %d", name, &n1, &l1, &max_steps, &want_seg, &want_total) != 6) continue;
        const int u = strcmp(name, "rare") == 0 ? 0 : strcmp(name, "even") == 0 ? 1 : strcmp(name, "scalar") == 0 ? 2 : 3;
        static struct dset q, ref;
        eg_runner *r = NULL, *rf = NULL;
        struct eg_run_report rep, rep_ref;
        int ok = dauto_new(ctx, auto_unit[u], n1, l1, 1, &q) && dauto_new(ctx, fused, n1, l1, 0, &ref);
        ok = ok && dset_run(ctx, &q, max_steps, &r, &rep) == EG_OK && dset_run(ctx, &ref, max_steps, &rf, &rep_ref) == EG_OK;
        for (int i = 0; ok && i < SGN; ++i)
            ok = q.pos[i] == auto_how(q.limit, i, n1, want_seg, want_total) && q.k[i] == ref.k[i] && q.mask[i] == ref.mask[i];
        ok = ok && rep.launches == want_total && rep.steps == want_total && rep.mode == EG_MODE_BAND && rep.launches == rep_ref.launches;
        ++rows;
        agree += ok;
        switched += want_seg > 0 && want_seg < want_total;
        fused_from_start += want_seg == 0;
        segmented_to_end += want_seg > 0 && want_seg == want_total;
        if (!ok) printf("      case %s n1 %d l1 %d max_steps %d: old stack segmented %d of %d steps\n", name, n1, l1, max_steps, want_seg, want_total);
        eg_runner_free(ctx, r), eg_runner_free(ctx, rf);
        dset_free(ctx, &q), dset_free(ctx, &ref);
    }
    if (f != NULL) fclose(f);
    char what[400];
    snprintf(what, sizeof(what), "the DEVICE AUTO runner takes the old stack's decision in all %d recorded runs (%d fused from the start, %d segmented to the end, %d switched to "
             "the captured loop at a look), its values equal the plain fused unit's bitwise", rows, fused_from_start, segmented_to_end, switched);
    check(rows == 72 && agree == rows && fused_from_start > 0 && segmented_to_end > 0 && switched > 0, what);
    {   /* the same run forced segmented (the branch unit's own runner) gives the AUTO run's values */
        static struct dset a, b;
        eg_runner *ra = NULL, *rb = NULL;
        struct eg_run_report rep_a, rep_b;
        int ok = dauto_new(ctx, auto_unit[3], 20, 100, 1, &a) && dauto_new(ctx, k0, 20, 100, 1, &b);
        ok = ok && dset_run(ctx, &a, 400, &ra, &rep_a) == EG_OK && dset_run(ctx, &b, 400, &rb, &rep_b) == EG_OK;
        ok = ok && memcmp(a.k, b.k, sizeof(a.k)) == 0 && memcmp(a.mask, b.mask, sizeof(a.mask)) == 0 && rep_a.launches == rep_b.launches && rep_a.finished == SGN;
        check(ok, "a DEVICE AUTO run equals the same group forced segmented (the branch unit's runner): planes bitwise, same launches");
        eg_runner_free(ctx, ra), eg_runner_free(ctx, rb);
        dset_free(ctx, &a), dset_free(ctx, &b);
    }
    {   /* a run that switched leaves no stale captured loop: run it again at the full budget and again */
        static struct dset q;
        eg_runner* r = NULL;
        struct eg_run_report rep, rep2;
        int ok = dauto_new(ctx, auto_unit[3], 2, 100, 1, &q) && dset_run(ctx, &q, 400, &r, &rep) == EG_OK;
        auto_fill(q.k, q.limit, q.pos, q.mask, 2, 100);
        cudaMemcpy(q.dk, q.k, sizeof(q.k), cudaMemcpyHostToDevice), cudaMemcpy(q.dp, q.pos, sizeof(q.pos), cudaMemcpyHostToDevice);
        memset(&rep2, 0, sizeof(rep2));
        rep2.struct_size = sizeof(rep2);
        ok = ok && eg_runner_reset(ctx, r) == EG_OK && eg_run(ctx, r, &rep2) == EG_OK && (dset_read(ctx, &q), 1) && rep2.launches == rep.launches &&
             rep2.finished == SGN && rep2.steps == rep.steps;
        check(ok, "eg_runner_reset of a DEVICE AUTO runner then a second run equals the first (launches, steps, done)");
        eg_runner_free(ctx, r);
        dset_free(ctx, &q);
    }
    {   /* a runner made after the caller freed every unit of a second copy of the group attaches its look and runs equal to the kept group's run */
        eg_unit *fcls = NULL, *fk1 = NULL, *fk0 = NULL, *fheavy = NULL;
        int ok = load(ctx, dev_lib, "dsga__cls", 0x91, &fcls) == EG_OK && load(ctx, dev_lib, "dsga__k1", 0x93, &fk1) == EG_OK;
        eg_unit* fsdeps[2] = { fk1, fcls };
        struct eg_unit_ref r0 = { .struct_size = sizeof(r0), .name = "dsga__k0" };
        memset(r0.digest, 0x92, EG_DIGEST_BYTES);
        struct eg_unit_load_desc d0 = { .struct_size = sizeof(d0), .path = dev_lib, .unit = &r0, .deps = fsdeps, .n_deps = 2 };
        ok = ok && eg_unit_load(ctx, &d0, &fk0) == EG_OK;
        eg_unit* fadeps[3] = { fk0, fk1, fcls };
        struct eg_unit_ref rh = { .struct_size = sizeof(rh), .name = names[3] };
        memset(rh.digest, 0x94 + 3, EG_DIGEST_BYTES);
        struct eg_unit_load_desc dh = { .struct_size = sizeof(dh), .path = dev_lib, .unit = &rh, .deps = fadeps, .n_deps = 3 };
        ok = ok && eg_unit_load(ctx, &dh, &fheavy) == EG_OK;
        static struct dset kept, freed;
        eg_runner *rk = NULL, *rf = NULL;
        struct eg_run_report rep_k, rep_f;
        ok = ok && dauto_new(ctx, auto_unit[3], 20, 100, 1, &kept) && dauto_new(ctx, fheavy, 20, 100, 1, &freed);
        eg_unit* const caller_units[4] = { fheavy, fk0, fk1, fcls };    /* the plan holds the AUTO unit, which holds its segmented set */
        for (int i = 0; i < 4; ++i) ok = ok && eg_unit_free(ctx, caller_units[i]) == EG_OK;
        ok = ok && dset_run(ctx, &kept, 400, &rk, &rep_k) == EG_OK;
        const eg_status ran = ok ? dset_run(ctx, &freed, 400, &rf, &rep_f) : EG_FAULT;
        if (ok && ran != EG_OK) reason_has(ctx, "\x01");    /* prints the refusal */
        ok = ok && ran == EG_OK && memcmp(kept.k, freed.k, sizeof(kept.k)) == 0 && memcmp(kept.pos, freed.pos, sizeof(kept.pos)) == 0 &&
             memcmp(kept.mask, freed.mask, sizeof(kept.mask)) == 0 && rep_f.launches == rep_k.launches && rep_f.finished == SGN;
        check(ok, "DEVICE AUTO look: a runner made after the caller freed every unit of the group attaches its segmented plan and runs equal to the "
                  "run with the handles kept, bitwise");
        eg_plan* own = NULL;
        check(fk0 != NULL && plan_n(ctx, fk0, EG_STRUCTURE_DEVICE, SGN, 0, NULL, NULL, &own) == EG_BAD_REQUEST && own == NULL &&
                  reason_has(ctx, "freed by the caller"),
              "DEVICE AUTO look: the caller's own plan of a branch unit it freed is refused BAD_REQUEST by name while the runner holds it");
        eg_runner_free(ctx, rk), eg_runner_free(ctx, rf);
        dset_free(ctx, &kept), dset_free(ctx, &freed);
    }
    for (int u = 0; u < 4; ++u) eg_unit_free(ctx, auto_unit[u]);
    eg_unit_free(ctx, k0), eg_unit_free(ctx, k1), eg_unit_free(ctx, cls), eg_unit_free(ctx, fused);
}

/* A device run whose second plan is a checked unit: a finishing device unit (dcount1) then dscat in one step. An out-of-range write faults the run by
 * name, a clean run passes, and a good run after the bad one passes. */
static void checked_run_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit *checked = NULL, *count = NULL;
    check(load(ctx, dev_lib, "dscat", 0xF1, &checked) == EG_OK && load(ctx, dev_lib, "dcount1", 0xD9, &count) == EG_OK, "eg_unit_load dscat and dcount1 for a device run with a checked plan");
    if (checked == NULL || count == NULL) return;
    static struct dcount c;
    static struct dscat_rig r;
    int ok = dcount_new(ctx, count, 0, 0.0, &c) == EG_OK && dscat_make(ctx, &r, checked, DN);
    if (!ok) {
        reason_has(ctx, "\x01");    /* names the refused call when a plan or plane could not be made (an allocation on a busy shared card) */
        check(0, "device run with a checked plan: plans made");
        return;
    }
    eg_runner_free(ctx, c.runner);
    eg_plan* steps[2] = { c.plan, r.plan };
    struct eg_runner_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_plans = 2;
    d.plans = steps;
    d.max_steps = 1000;
    struct eg_run_report rep;
    for (int pass = 0; pass < 3; ++pass) {    /* bad, bad again is not needed: bad, then good, then good */
        c.runner = NULL;
        dscat_reset(&r);
        if (pass == 0) r.idx[9] = -1;
        dscat_up(&r);
        dcount_inputs(&c);
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        const eg_status made = eg_runner_new(ctx, &d, &c.runner);
        const eg_status run = made == EG_OK ? eg_run(ctx, c.runner, &rep) : made;
        dscat_down(&r);
        if (pass == 0) check(made == EG_OK && run == EG_FAULT && reason_has(ctx, "unit 'dscat': slot 3 ('acc'): index -1 outside its 8 elements") && dscat_guards_hold(&r),
                             "a device run with an out-of-range write in a checked plan: FAULT by name, the guard bytes unchanged");
        else check(made == EG_OK && run == EG_OK && eg_sync(ctx) == EG_OK, pass == 1 ? "a clean device run with a checked plan passes" : "a second clean device run passes");
        eg_runner_free(ctx, c.runner);
    }
    c.runner = NULL;
    dscat_free(ctx, &r);
    dcount_free(ctx, &c);
    eg_unit_free(ctx, checked);
    eg_unit_free(ctx, count);
}

/* A map fault claimed by a launch of a graph survives the runner step that comes after it in the same replay: the graph launches the checked unit
 * over an index outside its accumulator, copies a good index array over the index plane, then runs a runner over the same plan, which finds nothing
 * wrong. The replay is a FAULT naming the first launch's violation (the runner's own reset of the plan's fault cell must not erase it). */
static void checked_replay_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit *checked = NULL, *count = NULL;
    check(load(ctx, dev_lib, "dscat", 0xF1, &checked) == EG_OK && load(ctx, dev_lib, "dcount1", 0xD9, &count) == EG_OK, "eg_unit_load dscat and dcount1 for a replay with a launch then a run of a checked plan");
    if (checked == NULL || count == NULL) return;
    static struct dcount c;
    static struct dscat_rig r;
    int ok = dcount_new(ctx, count, 0, 0.0, &c) == EG_OK && dscat_make(ctx, &r, checked, DN);
    int32_t good[DS_MAX];
    int32_t* d_good = NULL;
    struct tensor tg;
    eg_plane* pgood = NULL;
    if (ok) {
        for (int i = 0; i < DN; ++i) good[i] = r.idx[i];
        r.idx[9] = -1;
        ok = dscat_up(&r) && cuda_ok(cudaMalloc((void**)&d_good, sizeof(good)), "cudaMalloc good") &&
             cuda_ok(cudaMemcpy(d_good, good, sizeof(int32_t) * DN, cudaMemcpyHostToDevice), "cudaMemcpy good");
        pgood = ok ? wrap_typed(ctx, &tg, d_good, kDLInt, 32, DN, 1) : NULL;
        ok = ok && pgood != NULL;
    }
    if (!ok) {
        reason_has(ctx, "\x01");
        check(0, "device replay with a launch then a run of a checked plan: made");
        return;
    }
    eg_runner_free(ctx, c.runner);
    eg_plan* steps[2] = { c.plan, r.plan };
    struct eg_runner_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_plans = 2;
    d.plans = steps;
    d.max_steps = 1000;
    c.runner = NULL;
    dcount_inputs(&c);
    eg_graph* g = NULL;
    int stage = 0;
    ok = eg_runner_new(ctx, &d, &c.runner) == EG_OK && eg_stream_use(ctx, EG_STREAM_DRIVER_DEFAULT) == EG_OK && (stage = 1, eg_record_begin(ctx) == EG_OK) && (stage = 2, eg_launch(ctx, r.plan, NULL) == EG_OK) &&
         (stage = 3, eg_copy(ctx, pgood, r.p[0]) == EG_OK) && (stage = 4, eg_run(ctx, c.runner, NULL) == EG_OK) && (stage = 5, eg_record_end(ctx, NULL, &g) == EG_OK);
    if (!ok) {
        printf("      DBG stage %d\n", stage);
        reason_has(ctx, "\x01");
        if (stage >= 1) eg_record_end(ctx, NULL, &g);
    }
    const eg_status first = ok ? eg_graph_launch(ctx, g) : EG_FAULT;
    check(ok && first == EG_FAULT && reason_has(ctx, "unit 'dscat': slot 3 ('acc'): index -1 outside its 8 elements"),
          "a device graph that launches a checked plan over a bad index and then runs a runner over the plan: the replay is a FAULT by name, the earlier claim is not erased");
    check(ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK, "the next replay, over the good index the graph copied in, is OK");
    if (g) eg_graph_free(ctx, g);
    eg_stream_use(ctx, 0);
    eg_runner_free(ctx, c.runner);
    c.runner = NULL;
    eg_plane_free(ctx, pgood);
    cudaFree(d_good);
    dscat_free(ctx, &r);
    dcount_free(ctx, &c);
    eg_unit_free(ctx, checked);
    eg_unit_free(ctx, count);
}

/* A wrong-shape fault_slot is refused when a device unit loads. */
static void checked_refusal_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit* bad = NULL;
    check(load(ctx, dev_lib, "dscat_badshape", 0xF3, &bad) == EG_BAD_REQUEST && bad == NULL && reason_has(ctx, "fault_slot 4") && reason_has(ctx, "SHARED int64 LOOKUP of 2 cells"),
          "a DEVICE unit whose fault_slot is not a 2-cell int64 LOOKUP is refused at load by name");
}

static void reset_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit *plain = NULL, *active = NULL;
    check(load(ctx, dev_lib, "dcount1", 0xD9, &plain) == EG_OK && load(ctx, dev_lib, "dcount1a", 0xDA, &active) == EG_OK,
          "eg_unit_load dcount1 and dcount1a (a finishing unit on the device, plain and over an active set)");
    if (plain == NULL || active == NULL) return;
    reset_device_case(ctx, plain, 0, 0.0, "eg_runner_reset on a DEVICE plain runner: run again == a fresh runner (bitwise planes, same report)");
    reset_device_case(ctx, active, 4, 0.0, "eg_runner_reset on a DEVICE active-set runner: run again == a fresh runner");
    reset_device_case(ctx, active, 4, 0.5, "eg_runner_reset on a DEVICE reordering active-set runner: run again == a fresh runner");
    struct dcount c;
    int ok = dcount_new(ctx, plain, 0, 0.0, &c) == EG_OK;
    ok = ok && refused(eg_runner_reset(ctx, NULL), EG_BAD_REQUEST, ctx, "runner");
    check(ok, "eg_runner_reset of a NULL runner refused BAD_REQUEST on a device context");
    dcount_free(ctx, &c);
    {   /* a runner's cells are freed in stream order: freeing it returns while work queued before it still runs */
        cudaStream_t own = NULL;
        void *big_a = NULL, *big_b = NULL;
        const size_t big = (size_t)256 << 20;
        struct dcount r;
        int ok = cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking) == cudaSuccess && cudaMalloc(&big_a, big) == cudaSuccess &&
                 cudaMalloc(&big_b, big) == cudaSuccess && eg_stream_use(ctx, (uint64_t)(uintptr_t)own) == EG_OK &&
                 dcount_new(ctx, active, 4, 0.5, &r) == EG_OK;
        for (int k = 0; ok && k < 100; ++k) ok = cudaMemcpyAsync(big_b, big_a, big, cudaMemcpyDeviceToDevice, own) == cudaSuccess;
        ok = ok && cudaStreamQuery(own) == cudaErrorNotReady;   /* the queued copies are still running before the free */
        ok = ok && eg_runner_free(ctx, r.runner) == EG_OK;
        r.runner = NULL;
        const int returned_early = ok && cudaStreamQuery(own) == cudaErrorNotReady;
        ok = ok && cudaStreamSynchronize(own) == cudaSuccess && eg_stream_use(ctx, 0) == EG_OK;
        check(ok && returned_early, "freeing a device runner returns while the stream's queued work still runs (its cells are freed in stream order)");
        dcount_free(ctx, &r);
        cudaFree(big_a);
        cudaFree(big_b);
        cudaStreamDestroy(own);
    }
    {   /* a runner made on stream A, run there and freed with stream B in scope: B reusing the bytes cannot corrupt A's results */
        cudaStream_t sa = NULL, sb = NULL;
        void *big_a = NULL, *big_b = NULL, *reuse = NULL;
        const size_t big = (size_t)256 << 20;
        static struct dcount fresh, r;
        struct eg_run_report rf, rr;
        int ok = cudaStreamCreateWithFlags(&sa, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking) == cudaSuccess && cudaMalloc(&big_a, big) == cudaSuccess &&
                 cudaMalloc(&big_b, big) == cudaSuccess && dcount_new(ctx, active, 4, 0.5, &fresh) == EG_OK;
        if (ok) dcount_inputs(&fresh), ok = dcount_run(ctx, &fresh, &rf) == EG_OK;
        ok = ok && eg_stream_use(ctx, (uint64_t)(uintptr_t)sa) == EG_OK && dcount_new(ctx, active, 4, 0.5, &r) == EG_OK;
        if (ok) dcount_inputs(&r);
        for (int k = 0; ok && k < 100; ++k) ok = cudaMemcpyAsync(big_b, big_a, big, cudaMemcpyDeviceToDevice, sa) == cudaSuccess;
        memset(&rr, 0, sizeof(rr)), rr.struct_size = sizeof(rr);
        ok = ok && eg_run(ctx, r.runner, &rr) == EG_OK;    /* on A after the copies: the loop reads and writes the runner's cells */
        ok = ok && eg_stream_use(ctx, (uint64_t)(uintptr_t)sb) == EG_OK && eg_runner_free(ctx, r.runner) == EG_OK;
        r.runner = NULL;
        ok = ok && cudaMallocAsync(&reuse, 4096, sb) == cudaSuccess && cudaMemsetAsync(reuse, 0xFF, 4096, sb) == cudaSuccess;
        ok = ok && cudaStreamSynchronize(sa) == cudaSuccess && cudaStreamSynchronize(sb) == cudaSuccess && eg_stream_use(ctx, 0) == EG_OK;
        cudaMemcpy(r.k, r.dk, sizeof(r.k), cudaMemcpyDeviceToHost);
        cudaMemcpy(r.mask, r.dm, sizeof(r.mask), cudaMemcpyDeviceToHost);
        check(ok && memcmp(r.k, fresh.k, sizeof(r.k)) == 0 && memcmp(r.mask, fresh.mask, sizeof(r.mask)) == 0,
              "a runner made on stream A, run there and freed with stream B in scope: A's results equal a fresh runner's (B reusing the bytes cannot corrupt them)");
        if (reuse) cudaFreeAsync(reuse, sb);
        cudaStreamSynchronize(sb);
        dcount_free(ctx, &r);
        dcount_free(ctx, &fresh);
        cudaFree(big_a);
        cudaFree(big_b);
        cudaStreamDestroy(sa);
        cudaStreamDestroy(sb);
    }
    runner_follows_scope(ctx, active);
    default_stream_capture_rows(ctx, plain, active);
    eg_unit_free(ctx, plain);
    eg_unit_free(ctx, active);
}

/* The runs of dcount over its closed forms: the captured loop's launches by steps per launch land in the bin of its steps per launch, and a
 * reordering runner reports the reorders it ran, none below the 4096-sample threshold. */
static void report_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit *plain = NULL, *active = NULL;
    if (load(ctx, dev_lib, "dcount1", 0xD9, &plain) != EG_OK || load(ctx, dev_lib, "dcount1a", 0xDA, &active) != EG_OK) {
        check(0, "report: dcount1 and dcount1a loaded");
        return;
    }
    static struct dcount c;
    struct eg_run_report rep;
    struct eg_runner_figures fg;
    int ok = dcount_new(ctx, plain, 0, 0.0, &c) == EG_OK;
    if (ok) dcount_inputs(&c), ok = dcount_run(ctx, &c, &rep) == EG_OK;
    memset(&fg, 0, sizeof(fg));
    fg.struct_size = sizeof(fg);
    ok = ok && eg_runner_figures(ctx, c.runner, &fg) == EG_OK;
    /* the longest limit among the live samples is 50: one launch a step, 50 launches, all in the bin of K = 1 */
    check(ok && rep.launches == 50 && rep.launches_by_k[k_bin(1)] == 50 && fg.every == 1 && fg.k == -1 && fg.fill == -1.0 && fg.rate == -1.0,
          "a device band run: 50 launches by closed form, all in the bin of one step a launch; the figures' every is 1, no band cells");
    dcount_free(ctx, &c);
    ok = dcount_new(ctx, active, 4, 0.0, &c) == EG_OK;
    if (ok) dcount_inputs(&c), ok = dcount_run(ctx, &c, &rep) == EG_OK;
    ok = ok && eg_runner_figures(ctx, c.runner, &fg) == EG_OK;
    /* whole intervals of 4 steps: 13 of them reach step 50 (52 steps) */
    check(ok && rep.launches == 13 && rep.launches_by_k[k_bin(4)] == 13 && fg.every == 4,
          "a device active-set run (every 4): 13 intervals by closed form, all in the bin of 4 steps; the figures' every is 4");
    dcount_free(ctx, &c);
    const int64_t sizes[3] = { 1000, 4095, 4096 };    /* the reorder threshold: below it none, at it the reorders that ran */
    for (int i = 0; i < 3; ++i) {
        ok = dcount_new_n(ctx, active, 4, 0.5, sizes[i], &c) == EG_OK;
        if (ok) dcount_inputs(&c), ok = dcount_run(ctx, &c, &rep) == EG_OK;
        const int want = sizes[i] >= 4096;
        char what[200];
        snprintf(what, sizeof(what), "a device reordering runner over %lld samples (%s the 4096 threshold) reports %s reorders", (long long)sizes[i],
                 want ? "at" : "below", want ? "some" : "no");
        check(ok && rep.finished == sizes[i] && (want ? rep.reorders > 0 : rep.reorders == 0), what);
        dcount_free(ctx, &c);
    }
    eg_unit_free(ctx, plain);
    eg_unit_free(ctx, active);
}

/* ---- step graphs on a device runner -------------------------------------- */

/* The runner's own planes (k, limit, mask) and the step work's: a second count plan (k2, limit2, mask2) and a copy of k (kc).
 * The step work is "copy k into kc, launch the second count plan" (the launch inside an IF on `cell` when conditional). */
static void nothing_to_do(void* user);
static eg_status record_child(eg_ctx* ctx, const void* graph, const char* name, eg_plane* in, eg_plane* out);

struct dsteps {
    double *dk, *dl, *dk2, *dl2, *dkc;
    unsigned char *dm, *dm2;
    int32_t* dcell;
    struct tensor t[8];
    eg_plane* pl[8];
    eg_plan *p1, *p2;
    double k[DN], k2[DN], kc[DN];
};

static eg_status dsteps_new(eg_ctx* ctx, eg_unit* unit, eg_unit* plain, int32_t flag, struct dsteps* q) {
    static double limit[DN];
    static unsigned char mask[DN], zero[DN];
    memset(q, 0, sizeof(*q));
    memset(zero, 0, sizeof(zero));
    for (int i = 0; i < DN; ++i) limit[i] = (double)(1 + (i * 37) % 50), mask[i] = i % 97 == 0;
    void** d[7] = { (void**)&q->dk, (void**)&q->dl, (void**)&q->dk2, (void**)&q->dl2, (void**)&q->dkc, (void**)&q->dm, (void**)&q->dm2 };
    const size_t bytes[7] = { sizeof(limit), sizeof(limit), sizeof(limit), sizeof(limit), sizeof(limit), DN, DN };
    for (int i = 0; i < 7; ++i) cudaMalloc(d[i], bytes[i]), cudaMemset(*d[i], 0, bytes[i]);
    cudaMalloc((void**)&q->dcell, sizeof(int32_t));
    cudaMemcpy(q->dl, limit, sizeof(limit), cudaMemcpyHostToDevice);
    cudaMemcpy(q->dl2, limit, sizeof(limit), cudaMemcpyHostToDevice);
    cudaMemcpy(q->dm, mask, DN, cudaMemcpyHostToDevice);
    cudaMemcpy(q->dcell, &flag, sizeof(flag), cudaMemcpyHostToDevice);
    q->pl[0] = wrap(ctx, &q->t[0], q->dk, 1, DN, 0, 1, 0);
    q->pl[1] = wrap(ctx, &q->t[1], q->dl, 1, DN, 0, 1, 0);
    q->pl[2] = wrap_device_typed(ctx, &q->t[2], q->dm, DN, kDLBool, 8);
    q->pl[3] = wrap(ctx, &q->t[3], q->dk2, 1, DN, 0, 1, 0);
    q->pl[4] = wrap(ctx, &q->t[4], q->dl2, 1, DN, 0, 1, 0);
    q->pl[5] = wrap_device_typed(ctx, &q->t[5], q->dm2, DN, kDLBool, 8);
    q->pl[6] = wrap(ctx, &q->t[6], q->dkc, 1, DN, 0, 1, 0);
    q->pl[7] = wrap_device_typed(ctx, &q->t[7], q->dcell, 1, kDLInt, 32);
    for (int i = 0; i < 8; ++i)
        if (q->pl[i] == NULL) return EG_FAULT;
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane* first[3] = { q->pl[0], q->pl[1], q->pl[2] };
    eg_plane* second[3] = { q->pl[3], q->pl[4], q->pl[5] };
    eg_status s = plan_n(ctx, unit, EG_STRUCTURE_DEVICE, DN, 0, NULL, NULL, &q->p1);
    if (s == EG_OK) s = bind_planes(ctx, q->p1, 3, slots, first);
    if (s == EG_OK) s = plan_n(ctx, plain, EG_STRUCTURE_DEVICE, DN, 0, NULL, NULL, &q->p2);
    if (s == EG_OK) s = bind_planes(ctx, q->p2, 3, slots, second);
    return s;
}

static void dsteps_free(eg_ctx* ctx, struct dsteps* q) {
    eg_plan_free(ctx, q->p1);
    eg_plan_free(ctx, q->p2);
    for (int i = 0; i < 8; ++i) eg_plane_free(ctx, q->pl[i]);
    cudaFree(q->dk), cudaFree(q->dl), cudaFree(q->dk2), cudaFree(q->dl2), cudaFree(q->dkc), cudaFree(q->dm), cudaFree(q->dm2),
        cudaFree(q->dcell);
}

static eg_graph* dsteps_record(eg_ctx* ctx, struct dsteps* q, int conditional) {
    eg_graph* g = NULL;
    int ok = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, q->pl[0], q->pl[6]) == EG_OK;
    if (ok && conditional) {
        struct eg_cond_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.kind = EG_COND_IF;
        d.cell = q->pl[7];
        ok = eg_record_cond_begin(ctx, &d) == EG_OK && eg_launch(ctx, q->p2, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK;
    } else if (ok) {
        ok = eg_launch(ctx, q->p2, NULL) == EG_OK;
    }
    return ok && eg_record_end(ctx, NULL, &g) == EG_OK ? g : NULL;
}

/* One batch: the step work as a step graph of a runner over `unit` (graphed), or as calls ahead of the count launch for
 * `plain_steps` steps (unit is then dcount1). Returns whether every call succeeded; k, k2 and kc are read back into q. */
static int dsteps_case(eg_ctx* ctx, eg_unit* unit, eg_unit* plain, int64_t every, int conditional, int32_t flag, int graphed,
                       int64_t plain_steps, struct dsteps* q) {
    eg_status s = dsteps_new(ctx, unit, plain, flag, q);
    if (s == EG_OK && graphed) {
        eg_graph* g = dsteps_record(ctx, q, conditional);
        eg_runner* r = NULL;
        struct eg_runner_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_plans = 1;
        d.plans = &q->p1;
        d.max_steps = 1000;
        d.every = every;
        d.step_graphs
            = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, g },
            d.n_step_graphs = 1;
        struct eg_run_report rep;
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        s = g ? eg_runner_new(ctx, &d, &r) : EG_FAULT;
        if (s == EG_OK && graphed == 2) s = eg_graph_free(ctx, g);    /* the runner's reference keeps the graph alive */
        if (s == EG_OK) s = eg_run(ctx, r, &rep);
        if (s == EG_OK) s = eg_sync(ctx);
        if (s == EG_OK) s = eg_runner_free(ctx, r);
        if (s == EG_OK && graphed != 2) s = eg_graph_free(ctx, g);
    } else if (s == EG_OK) {
        for (int64_t st = 0; s == EG_OK && st < plain_steps; ++st) {
            s = eg_copy(ctx, q->pl[0], q->pl[6]);
            if (s == EG_OK && (!conditional || flag != 0)) s = eg_launch(ctx, q->p2, NULL);
            if (s == EG_OK) s = eg_launch(ctx, q->p1, NULL);
        }
        if (s == EG_OK) s = eg_sync(ctx);
    }
    if (s != EG_OK) printf("      step graph case failed with status %d\n", (int)s), reason_has(ctx, "\1");
    cudaMemcpy(q->k, q->dk, sizeof(q->k), cudaMemcpyDeviceToHost);
    cudaMemcpy(q->k2, q->dk2, sizeof(q->k2), cudaMemcpyDeviceToHost);
    cudaMemcpy(q->kc, q->dkc, sizeof(q->kc), cudaMemcpyDeviceToHost);
    return s == EG_OK;
}

/* One batch with the copy k -> kc as one step graph and the launch of the second count plan as another, at positions among the one plan: as step
 * graphs of a runner over `plain` (graphed), or as the hand-written loop of `plain_steps` steps doing the same in the same order.
 * after: [plan, copy]; around: [copy, plan, launch]. Returns whether every call succeeded; k, k2 and kc are read back into q. */
static int dsteps_positions(eg_ctx* ctx, eg_unit* plain, int around, int graphed, int64_t plain_steps, struct dsteps* q) {
    eg_status s = dsteps_new(ctx, plain, plain, 1, q);
    if (s == EG_OK && graphed) {
        eg_graph* copy = NULL;
        eg_graph* launch = NULL;
        int ok = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, q->pl[0], q->pl[6]) == EG_OK && eg_record_end(ctx, NULL, &copy) == EG_OK;
        ok = ok && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, q->p2, NULL) == EG_OK && eg_record_end(ctx, NULL, &launch) == EG_OK;
        const struct eg_step_graph after[1]
            = { { sizeof(struct eg_step_graph), 1, copy } };
        const struct eg_step_graph surround[2]
            = { { sizeof(struct eg_step_graph), 0, copy },
                  { sizeof(struct eg_step_graph), 1, launch } };
        eg_runner* r = NULL;
        struct eg_runner_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_plans = 1;
        d.plans = &q->p1;
        d.max_steps = 1000;
        d.step_graphs = around ? surround : after;
        d.n_step_graphs = around ? 2 : 1;
        struct eg_run_report rep;
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        s = ok ? eg_runner_new(ctx, &d, &r) : EG_FAULT;
        if (s == EG_OK) s = eg_run(ctx, r, &rep);
        if (s == EG_OK) s = eg_sync(ctx);
        if (s == EG_OK) s = eg_runner_free(ctx, r);
        if (copy) eg_graph_free(ctx, copy);
        if (launch) eg_graph_free(ctx, launch);
    } else if (s == EG_OK) {
        for (int64_t st = 0; s == EG_OK && st < plain_steps; ++st) {
            if (around) s = eg_copy(ctx, q->pl[0], q->pl[6]);
            if (s == EG_OK) s = eg_launch(ctx, q->p1, NULL);
            if (s == EG_OK && around) s = eg_launch(ctx, q->p2, NULL);
            if (s == EG_OK && !around) s = eg_copy(ctx, q->pl[0], q->pl[6]);
        }
        if (s == EG_OK) s = eg_sync(ctx);
    }
    if (s != EG_OK) printf("      step graph position case failed with status %d\n", (int)s), reason_has(ctx, "\1");
    cudaMemcpy(q->k, q->dk, sizeof(q->k), cudaMemcpyDeviceToHost);
    cudaMemcpy(q->k2, q->dk2, sizeof(q->k2), cudaMemcpyDeviceToHost);
    cudaMemcpy(q->kc, q->dkc, sizeof(q->kc), cudaMemcpyDeviceToHost);
    return s == EG_OK;
}

static void step_graph_positions_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit* plain = NULL;
    if (load(ctx, dev_lib, "dcount1", 0xD9, &plain) != EG_OK) {
        check(0, "step graph positions: dcount1 loaded");
        return;
    }
    static struct dsteps g, p;
    const int64_t need = 50;    /* the longest limit among the live samples: steps the batch takes */
    for (int around = 0; around < 2; ++around) {
        int ok = dsteps_positions(ctx, plain, around, 1, 0, &g) && dsteps_positions(ctx, plain, around, 0, need, &p);
        ok = ok && memcmp(g.k, p.k, sizeof(g.k)) == 0 && memcmp(g.k2, p.k2, sizeof(g.k2)) == 0 && memcmp(g.kc, p.kc, sizeof(g.kc)) == 0;
        if (!around) ok = ok && memcmp(g.kc, g.k, sizeof(g.kc)) == 0;    /* the copy runs after the plan: it holds the final k */
        else ok = ok && memcmp(g.kc, g.k, sizeof(g.kc)) != 0;            /* the copy runs ahead of the plan: it lags the final k */
        check(ok, around ? "device [graph, plan, graph] in the captured loop body: bitwise the hand-written loop of the same order, the first copy lagging the final k"
                         : "device [plan, graph] in the captured loop body: bitwise the hand-written loop of the same order, the copy holding the final k");
        dsteps_free(ctx, &g);
        dsteps_free(ctx, &p);
    }
}

/* ---- WHILE body control on a device: counter, limit and break (eg_cond_desc.counter, .limit, .brk) ---- */

/* A one-sample dcount1 plan over device planes: k counts the launches that ran (the kernel's own tally, the oracle of the iteration count). */
struct wcount {
    double *dk, *dlimit;
    unsigned char* dmask;
    struct tensor t[3];
    eg_plane* pl[3];
    eg_plan* plan;
};

static int wcount_new(eg_ctx* ctx, eg_unit* unit, struct wcount* c) {
    memset(c, 0, sizeof(*c));
    const double limit = 1e9;
    int ok = cuda_ok(cudaMalloc((void**)&c->dk, sizeof(double)), "cudaMalloc k") && cuda_ok(cudaMalloc((void**)&c->dlimit, sizeof(double)), "cudaMalloc limit") &&
             cuda_ok(cudaMalloc((void**)&c->dmask, 1), "cudaMalloc mask") && cuda_ok(cudaMemcpy(c->dlimit, &limit, sizeof(limit), cudaMemcpyHostToDevice), "cudaMemcpy limit");
    if (!ok) return 0;
    c->pl[0] = wrap_device_typed(ctx, &c->t[0], c->dk, 1, kDLFloat, 64);
    c->pl[1] = wrap_device_typed(ctx, &c->t[1], c->dlimit, 1, kDLFloat, 64);
    c->pl[2] = wrap_device_typed(ctx, &c->t[2], c->dmask, 1, kDLBool, 8);
    const int32_t slots[3] = { 0, 1, 2 };
    return c->pl[0] && c->pl[1] && c->pl[2] && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, 1, 0, NULL, NULL, &c->plan) == EG_OK &&
           bind_planes(ctx, c->plan, 3, slots, c->pl) == EG_OK;
}

static void wcount_reset(struct wcount* c) {
    cudaMemset(c->dk, 0, sizeof(double));
    cudaMemset(c->dmask, 0, 1);
}

static double wcount_k(struct wcount* c) {
    double k = -1.0;
    cudaDeviceSynchronize();
    cudaMemcpy(&k, c->dk, sizeof(k), cudaMemcpyDeviceToHost);
    return k;
}

static void wcount_free(eg_ctx* ctx, struct wcount* c) {
    eg_plan_free(ctx, c->plan);
    for (int i = 0; i < 3; ++i) eg_plane_free(ctx, c->pl[i]);
    cudaFree(c->dk), cudaFree(c->dlimit), cudaFree(c->dmask);
}

static uint32_t device_word(const void* dev) {
    uint32_t v = 0xFFFFFFFFu;
    cudaDeviceSynchronize();
    cudaMemcpy(&v, dev, sizeof(v), cudaMemcpyDeviceToHost);
    return v;
}

static void device_set(void* dev, uint32_t v) { cudaMemcpy(dev, &v, sizeof(v), cudaMemcpyHostToDevice); }

static void while_control_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit* unit = NULL;
    struct wcount a, b;
    uint32_t *dn = NULL, *dl = NULL, *db = NULL;
    int32_t* dcell = NULL;
    int32_t* dshift = NULL;
    memset(&a, 0, sizeof(a)), memset(&b, 0, sizeof(b));
    int ok = load(ctx, dev_lib, "dcount1", 0xD9, &unit) == EG_OK && wcount_new(ctx, unit, &a) && wcount_new(ctx, unit, &b) &&
             cuda_ok(cudaMalloc((void**)&dn, 4), "cudaMalloc counter") && cuda_ok(cudaMalloc((void**)&dl, 4), "cudaMalloc limit") &&
             cuda_ok(cudaMalloc((void**)&db, 4), "cudaMalloc brk") && cuda_ok(cudaMalloc((void**)&dcell, 4), "cudaMalloc cell") &&
             cuda_ok(cudaMalloc((void**)&dshift, 5 * sizeof(int32_t)), "cudaMalloc shift cells");
    struct tensor tn, tl, tb, tc, ts[5];
    eg_plane *pn = ok ? wrap_device_typed(ctx, &tn, dn, 1, kDLUInt, 32) : NULL, *pl = ok ? wrap_device_typed(ctx, &tl, dl, 1, kDLUInt, 32) : NULL,
             *pb = ok ? wrap_device_typed(ctx, &tb, db, 1, kDLUInt, 32) : NULL, *pc = ok ? wrap_device_typed(ctx, &tc, dcell, 1, kDLInt, 32) : NULL, *psh[5] = { NULL };
    for (int i = 0; ok && i < 5; ++i) psh[i] = wrap_device_typed(ctx, &ts[i], dshift + i, 1, kDLInt, 32);
    ok = ok && pn && pl && pb && pc && psh[0] && psh[1] && psh[2] && psh[3] && psh[4];
    if (!ok) {
        check(0, "device WHILE body control: planes and plans made");
        return;
    }
    struct eg_cond_desc d;
    eg_graph* g = NULL;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_WHILE;

    /* counter: three iterations by a shifting cell test; the body's launches count them too, and the host loop of the same shifts gives the number */
    const int32_t start[5] = { 1, 1, 1, 0, 0 };
    int32_t shifted[5];
    uint32_t want_passes = 0;
    memcpy(shifted, start, sizeof(shifted));
    while (shifted[0] != 0) {
        for (int i = 0; i < 4; ++i) shifted[i] = shifted[i + 1];
        shifted[4] = 0;
        ++want_passes;
    }
    d.cell = psh[0], d.counter = pn, d.max_iters = 20;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_launch(ctx, a.plan, NULL) == EG_OK;
    for (int i = 0; ok && i < 4; ++i) ok = eg_copy(ctx, psh[i + 1], psh[i]) == EG_OK;
    ok = ok && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    wcount_reset(&a);
    cudaMemcpy(dshift, start, sizeof(start), cudaMemcpyHostToDevice);
    device_set(dn, 99);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
    check(ok && device_word(dn) == want_passes && wcount_k(&a) == (double)want_passes, "a device WHILE by its cell: the counter reads the iterations the host loop of the same shifts ran, as do the body's launches");
    eg_graph_free(ctx, g);

    /* the smallest bound wins: max_iters, limit and the cell; the kernel's own tally is the oracle */
    const struct { int64_t max; uint32_t limit; int32_t cell; int want; } bounds[] = { { 3, 5, 1, 3 }, { 6, 2, 1, 2 }, { 6, 5, 0, 0 } };
    for (size_t i = 0; i < sizeof(bounds) / sizeof(bounds[0]); ++i) {
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.cell = pc, d.max_iters = bounds[i].max, d.limit = pl, d.counter = pn;
        g = NULL;
        ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_launch(ctx, a.plan, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
             eg_record_end(ctx, NULL, &g) == EG_OK;
        wcount_reset(&a);
        device_set(dl, bounds[i].limit), device_set(dcell, (uint32_t)bounds[i].cell), device_set(dn, 99);
        ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
        char what[160];
        snprintf(what, sizeof(what), "a device WHILE with max_iters %d, limit %u and a cell test of %d runs the smallest bound (%d iterations): the kernel's tally and the counter agree",
                 (int)bounds[i].max, bounds[i].limit, bounds[i].cell, bounds[i].want);
        check(ok && wcount_k(&a) == (double)bounds[i].want && device_word(dn) == (uint32_t)bounds[i].want, what);
        eg_graph_free(ctx, g);
    }

    /* limit alone: 4 iterations, then 2 after the plane changes between two replays (the test reads it at the replay) */
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.max_iters = 9, d.limit = pl, d.counter = pn;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_launch(ctx, a.plan, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
         eg_record_end(ctx, NULL, &g) == EG_OK;
    wcount_reset(&a);
    device_set(dl, 4);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK && wcount_k(&a) == 4.0 && device_word(dn) == 4;
    wcount_reset(&a);
    device_set(dl, 2);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK && wcount_k(&a) == 2.0 && device_word(dn) == 2;
    check(ok, "a device WHILE with a limit and no cell runs limit iterations (4), and the limit changed between replays is read at the replay (2)");
    eg_graph_free(ctx, g);

    /* brk: a body kernel sets brk when the counter reads 3, so 4 iterations run; a second replay does the same (brk zeroed at entry) */
    eg_unit* brkat = NULL;
    eg_plan* brk_plan = NULL;
    const int32_t two_slots[2] = { 0, 1 };
    eg_plane* two_planes[2] = { pn, pb };
    ok = load(ctx, dev_lib, "dbrkat", 0xDE, &brkat) == EG_OK && plan_n(ctx, brkat, EG_STRUCTURE_DEVICE, 1, 0, NULL, NULL, &brk_plan) == EG_OK &&
         bind_planes(ctx, brk_plan, 2, two_slots, two_planes) == EG_OK;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.max_iters = 50, d.brk = pb, d.counter = pn;
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_launch(ctx, a.plan, NULL) == EG_OK && eg_launch(ctx, brk_plan, NULL) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    for (int rep = 0; ok && rep < 2; ++rep) {
        wcount_reset(&a);
        ok = eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK && wcount_k(&a) == 4.0 && device_word(dn) == 4 && device_word(db) == 1;
    }
    check(ok, "a device WHILE whose body kernel sets brk at iteration 3 runs 4 iterations, and a second replay runs 4 again (brk zeroed at entry)");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, brk_plan);
    eg_unit_free(ctx, brkat);

    /* mid-body break: [A, brk = counter, IF not brk { B }] under a limit of 5: B ran one time fewer than A (oracle: the same work as a host loop) */
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.limit = pl, d.brk = pb, d.counter = pn;
    struct eg_cond_desc arm;
    memset(&arm, 0, sizeof(arm));
    arm.struct_size = sizeof(arm), arm.kind = EG_COND_IF, arm.flags = EG_COND_NEGATE, arm.cell = pb;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_launch(ctx, a.plan, NULL) == EG_OK && eg_copy(ctx, pn, pb) == EG_OK &&
         eg_record_cond_begin(ctx, &arm) == EG_OK && eg_launch(ctx, b.plan, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
         eg_record_end(ctx, NULL, &g) == EG_OK;
    double want_a = 0.0, want_b = 0.0;
    for (uint32_t i = 0, host_brk; i < 5; ++i) {
        want_a += 1.0;
        host_brk = i;
        if (!host_brk) want_b += 1.0;
        if (host_brk) break;
    }
    wcount_reset(&a), wcount_reset(&b);
    device_set(dl, 5);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
    const double got_a = wcount_k(&a), got_b = wcount_k(&b);
    check(ok && memcmp(&got_a, &want_a, sizeof(got_a)) == 0 && memcmp(&got_b, &want_b, sizeof(got_b)) == 0 && got_a == got_b + 1.0,
          "a device mid-body break (the counter copied into brk, the rest of the body in an IF on brk with EG_COND_NEGATE): B ran one time fewer than A, bitwise the host loop");
    eg_graph_free(ctx, g);

    /* refusals by name: the common checks run on a device recording too */
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.max_iters = 4;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "a loop needs a cell, a limit or a brk to stop") && eg_record_abort(ctx) == EG_OK;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_IF, d.cell = pc, d.counter = pn;
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "eg_cond_desc.counter is for WHILE only") && eg_record_abort(ctx) == EG_OK;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.cell = pc, d.counter = pc;
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "uint32") && eg_record_abort(ctx) == EG_OK;
    check(ok, "a device WHILE with no way to stop, a counter on an IF and a counter that is not uint32 are each refused by name");

    wcount_free(ctx, &a), wcount_free(ctx, &b);
    eg_plane* all[] = { pn, pl, pb, pc, psh[0], psh[1], psh[2], psh[3], psh[4] };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) eg_plane_free(ctx, all[i]);
    cudaFree(dn), cudaFree(dl), cudaFree(db), cudaFree(dcell), cudaFree(dshift);
    eg_unit_free(ctx, unit);
}

static void step_graph_device(eg_ctx* ctx, const char* dev_lib) {
    eg_unit *plain = NULL, *active = NULL;
    if (load(ctx, dev_lib, "dcount1", 0xD9, &plain) != EG_OK || load(ctx, dev_lib, "dcount1a", 0xDA, &active) != EG_OK) {
        check(0, "step graph: dcount1 and dcount1a loaded");
        return;
    }
    static struct dsteps g, p;
    static double want_k2[DN], want_kc[DN];
    const int64_t need = 50;    /* the longest limit among the live samples: steps the batch takes */
    for (int i = 0; i < DN; ++i) {
        const double limit = (double)(1 + (i * 37) % 50);
        want_k2[i] = limit;     /* the second count plan counts up to its limit, one a step */
        want_kc[i] = i % 97 == 0 ? 0.0 : (limit < (double)(need - 1) ? limit : (double)(need - 1));    /* k before the last step */
    }
    const struct { int64_t every; double theta; int conditional; int32_t flag; const char* what; } rows[] = {
        { 0, 0.0, 0, 1, "a device step graph of a copy and a launch runs once per step inside the captured loop: bitwise the plain loop, and the closed form" },
    };
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        const int on = rows[i].flag != 0;
        int ok = dsteps_case(ctx, plain, plain, rows[i].every, rows[i].conditional, rows[i].flag, 1, 0, &g) &&
                 dsteps_case(ctx, plain, plain, rows[i].every, rows[i].conditional, rows[i].flag, 0, on ? need : need, &p);
        ok = ok && memcmp(g.k, p.k, sizeof(g.k)) == 0 && memcmp(g.k2, p.k2, sizeof(g.k2)) == 0 && memcmp(g.kc, p.kc, sizeof(g.kc)) == 0;
        if (on) ok = ok && memcmp(g.k2, want_k2, sizeof(g.k2)) == 0 && memcmp(g.kc, want_kc, sizeof(g.kc)) == 0;
        else for (int j = 0; ok && j < DN; ++j) ok = g.k2[j] == 0.0;
        check(ok, rows[i].what);
        dsteps_free(ctx, &g);
        dsteps_free(ctx, &p);
    }
    {   /* the graph freed by its caller before the run: the runner holds it */
        int ok = dsteps_case(ctx, plain, plain, 0, 0, 1, 2, 0, &g) && dsteps_case(ctx, plain, plain, 0, 0, 1, 0, need, &p);
        ok = ok && memcmp(g.k, p.k, sizeof(g.k)) == 0 && memcmp(g.k2, p.k2, sizeof(g.k2)) == 0 && memcmp(g.kc, p.kc, sizeof(g.kc)) == 0 &&
             memcmp(g.k2, want_k2, sizeof(g.k2)) == 0;
        check(ok, "eg_graph_free of a device step graph before the run: the runner's reference keeps it, values bitwise the plain loop");
        dsteps_free(ctx, &g);
        dsteps_free(ctx, &p);
    }
    {   /* a conditional: refused by name, nothing left held */
        eg_status s = dsteps_new(ctx, plain, plain, 1, &g);
        eg_graph* graph = s == EG_OK ? dsteps_record(ctx, &g, 1) : NULL;
        eg_runner* r = NULL;
        struct eg_runner_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_plans = 1;
        d.plans = &g.p1;
        d.max_steps = 1000;
        d.step_graphs
            = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, graph },
            d.n_step_graphs = 1;
        check(graph != NULL && refused(eg_runner_new(ctx, &d, &r), EG_NOT_WRITTEN, ctx, "a conditional inside a device step graph") && r == NULL &&
                  eg_graph_free(ctx, graph) == EG_OK,
              "a device step graph holding a conditional refused NOT_WRITTEN by name (the host takes it)");
        dsteps_free(ctx, &g);
    }
    {   /* a host node: refused by name, its function never called */
        eg_status s = dsteps_new(ctx, plain, plain, 1, &g);
        struct node_log log = { 0 };
        struct eg_host_node_desc nd;
        memset(&nd, 0, sizeof(nd));
        nd.struct_size = sizeof(nd);
        nd.name = "outside";
        nd.fn = node_triple;
        nd.user = &log;
        eg_host_node* node = NULL;
        eg_graph* graph = NULL;
        const uint32_t reads = EG_ACCESS_READ;
        int ok = s == EG_OK && eg_host_node_new(ctx, &nd, &node) == EG_OK && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, g.p2, NULL) == EG_OK &&
                 eg_host_call(ctx, node, 1, &g.pl[0], &reads) == EG_OK && eg_record_end(ctx, NULL, &graph) == EG_OK;
        eg_runner* r = NULL;
        struct eg_runner_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_plans = 1;
        d.plans = &g.p1;
        d.max_steps = 1000;
        d.step_graphs
            = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, graph },
            d.n_step_graphs = 1;
        ok = ok && refused(eg_runner_new(ctx, &d, &r), EG_BAD_REQUEST, ctx, "host node 'outside' cannot run inside the captured loop") && r == NULL && log.calls == 0;
        check(ok, "a device step graph holding a host node refused BAD_REQUEST by name, and the node's function never ran");
        eg_runner_free(ctx, r);
        eg_graph_free(ctx, graph);
        eg_host_node_free(ctx, node);
        dsteps_free(ctx, &g);
    }
    {   /* a copy with plain host memory: its host half is a host node too, the graph's only one */
        static double plain_k[DN];
        eg_status s = dsteps_new(ctx, plain, plain, 1, &g);
        struct tensor th;
        eg_plane* ph = wrap(ctx, &th, plain_k, 1, DN, 0, 0, 0);
        eg_graph* graph = NULL;
        int ok = s == EG_OK && ph != NULL && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, g.p2, NULL) == EG_OK && eg_copy(ctx, g.pl[0], ph) == EG_OK &&
                 eg_record_end(ctx, NULL, &graph) == EG_OK;
        eg_runner* r = NULL;
        struct eg_runner_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_plans = 1;
        d.plans = &g.p1;
        d.max_steps = 1000;
        d.step_graphs
            = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, graph },
            d.n_step_graphs = 1;
        ok = ok && refused(eg_runner_new(ctx, &d, &r), EG_BAD_REQUEST, ctx, "step_graphs[0]: a graph holding host nodes cannot run inside the captured loop") && r == NULL;
        check(ok, "a device step graph whose only host node is the host half of a copy into plain memory refused BAD_REQUEST by name");
        eg_runner_free(ctx, r);
        if (graph) eg_graph_free(ctx, graph);
        eg_plane_free(ctx, ph);
        dsteps_free(ctx, &g);
    }
    for (int host = 0; host < 2; ++host) {    /* a graph another library captured, in the step graph: k2 copied to kc after each step; with a host node it is refused */
        eg_status s = dsteps_new(ctx, plain, plain, 1, &g);
        cudaStream_t theirs = NULL;
        cudaGraph_t copy = NULL;
        int ok = s == EG_OK && cudaStreamCreateWithFlags(&theirs, cudaStreamNonBlocking) == cudaSuccess && cudaStreamBeginCapture(theirs, cudaStreamCaptureModeRelaxed) == cudaSuccess &&
                 (!host || cudaLaunchHostFunc(theirs, nothing_to_do, NULL) == cudaSuccess) &&
                 cudaMemcpyAsync(g.dkc, g.dk2, sizeof(g.kc), cudaMemcpyDeviceToDevice, theirs) == cudaSuccess && cudaStreamEndCapture(theirs, &copy) == cudaSuccess;
        eg_graph* graph = NULL;
        ok = ok && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, g.p2, NULL) == EG_OK && record_child(ctx, copy, "library", g.pl[3], g.pl[6]) == EG_OK && eg_record_end(ctx, NULL, &graph) == EG_OK;
        if (graph == NULL) (void)eg_record_abort(ctx);
        cudaGraphDestroy(copy), cudaStreamDestroy(theirs);
        eg_runner* r = NULL;
        struct eg_runner_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_plans = 1;
        d.plans = &g.p1;
        d.max_steps = 1000;
        d.step_graphs
            = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, graph },
            d.n_step_graphs = 1;
        if (host) {
            check(ok && refused(eg_runner_new(ctx, &d, &r), EG_BAD_REQUEST, ctx, "step_graphs[0]: child graph 'library' holds a host node, which cannot run inside the captured loop") && r == NULL,
                  "a device step graph with a child graph that holds a host node: refused BAD_REQUEST by name");
        } else {
            struct eg_run_report rep;
            memset(&rep, 0, sizeof(rep));
            rep.struct_size = sizeof(rep);
            ok = ok && eg_runner_new(ctx, &d, &r) == EG_OK && eg_run(ctx, r, &rep) == EG_OK && cudaMemcpy(g.k2, g.dk2, sizeof(g.k2), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(g.kc, g.dkc, sizeof(g.kc), cudaMemcpyDeviceToHost) == cudaSuccess && memcmp(g.k2, g.kc, sizeof(g.kc)) == 0 && g.kc[1] > 0.0;
            if (!ok) reason_has(ctx, "(a child graph in a step graph)");
            check(ok, "a device step graph with a child graph: the captured loop runs it at every step, after the launch before it");
        }
        eg_runner_free(ctx, r);
        if (graph) eg_graph_free(ctx, graph);
        dsteps_free(ctx, &g);
    }
    {   /* an active set (every 4, a reorder): the graph runs ahead of each launch */
        int ok = dsteps_case(ctx, active, plain, 4, 0, 1, 1, 0, &g) && dsteps_case(ctx, plain, plain, 0, 0, 1, 0, 52, &p);
        /* the captured loop runs whole intervals of 4 launches: 13 of them to finish at step 50, so 52 steps with the graph each */
        ok = ok && memcmp(g.k, p.k, sizeof(g.k)) == 0 && memcmp(g.k2, p.k2, sizeof(g.k2)) == 0 && memcmp(g.kc, p.kc, sizeof(g.kc)) == 0;
        check(ok, "a device step graph on a runner with an active set (every 4): bitwise the plain loop of the 52 steps of its 13 whole intervals");
        dsteps_free(ctx, &g);
        dsteps_free(ctx, &p);
    }
    {   /* refusals */
        eg_status s = dsteps_new(ctx, active, plain, 1, &g);
        eg_graph* graph = s == EG_OK ? dsteps_record(ctx, &g, 0) : NULL;
        eg_runner* r = NULL;
        struct eg_runner_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_plans = 1;
        d.plans = &g.p1;
        d.max_steps = 1000;
        d.flags = EG_RUN_REORDER;
        d.reorder_theta = 0.5;
        d.step_graphs
            = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, graph },
            d.n_step_graphs = 1;
        int ok = graph != NULL && refused(eg_runner_new(ctx, &d, &r), EG_BAD_REQUEST, ctx, "only step_graphs[0] touches") && r == NULL;
        d.flags = 0;
        d.reorder_theta = 0;
        ok = ok && eg_runner_new(ctx, &d, &r) == EG_OK && eg_graph_free(ctx, graph) == EG_OK &&
             refused(eg_graph_free(ctx, graph), EG_BAD_REQUEST, ctx, "already freed");
        ok = ok && eg_runner_free(ctx, r) == EG_OK;
        check(ok, "a device step graph: reorder refused for a per-sample plane only the graph touches, the graph freed once while its runner holds it, by name");
        dsteps_free(ctx, &g);
    }
    eg_unit_free(ctx, plain);
    eg_unit_free(ctx, active);
}

/* A device plane of @p n elements of the given DLPack type, wrapped; @p real_n of them are allocated and zeroed (a refusal
 * row never reads the plane, so it may name a length it does not own). */
static eg_plane* zero_plane(eg_ctx* ctx, struct tensor* t, int64_t n, size_t real_n, int code, int bits, void** dev) {
    cudaMalloc(dev, real_n * (size_t)(bits / 8));
    cudaMemset(*dev, 0, real_n * (size_t)(bits / 8));
    memset(t, 0, sizeof(*t));
    t->shape[0] = n;
    t->managed.version.major = DLPACK_MAJOR_VERSION;
    t->managed.dl_tensor.data = *dev;
    t->managed.dl_tensor.device.device_type = kDLCUDA;
    t->managed.dl_tensor.ndim = 1;
    t->managed.dl_tensor.dtype.code = (uint8_t)code;
    t->managed.dl_tensor.dtype.bits = (uint8_t)bits;
    t->managed.dl_tensor.dtype.lanes = 1;
    t->managed.dl_tensor.shape = t->shape;
    eg_plane* plane = NULL;
    return eg_plane_wrap(ctx, &t->managed, &plane) == EG_OK ? plane : NULL;
}

/* One automatic unit's plan over n samples (hits, geo, done bound) and a runner over it, on the DEVICE. */
struct auto_run {
    struct tensor t[3];
    void* d[3];
    eg_plane* pl[3];
    eg_plan* plan;
    eg_runner* runner;
    eg_status plan_status, runner_status;
};

static void auto_run_new(eg_ctx* ctx, eg_unit* unit, int64_t n, size_t real_n, int64_t parts, const int64_t* base,
                         const int64_t* count, struct auto_run* r) {
    memset(r, 0, sizeof(*r));
    r->pl[0] = zero_plane(ctx, &r->t[0], n, real_n, kDLUInt, 32, &r->d[0]);
    r->pl[1] = zero_plane(ctx, &r->t[1], n, real_n, kDLInt, 64, &r->d[1]);
    r->pl[2] = zero_plane(ctx, &r->t[2], n, real_n, kDLBool, 8, &r->d[2]);
    const int32_t slots[3] = { 0, 1, 2 };
    r->plan_status = plan_n(ctx, unit, EG_STRUCTURE_DEVICE, n, parts, base, count, &r->plan);
    if (r->plan_status == EG_OK) r->plan_status = bind_planes(ctx, r->plan, 3, slots, r->pl);
    if (r->plan_status != EG_OK) return;
    struct eg_runner_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_plans = 1;
    d.plans = &r->plan;
    d.max_steps = 1;
    r->runner_status = eg_runner_new(ctx, &d, &r->runner);
}

static void auto_run_free(eg_ctx* ctx, struct auto_run* r) {
    if (r->runner) eg_runner_free(ctx, r->runner);
    if (r->plan) eg_plan_free(ctx, r->plan);
    for (int i = 0; i < 3; ++i) {
        eg_plane_free(ctx, r->pl[i]);
        cudaFree(r->d[i]);
    }
}

/* The fast (persist) entry of an automatic unit: every sample visited exactly once at several batch sizes, the chunk and
 * block the door chose obey the rule, the grid fits the device, a count that would wrap the fetch counter is refused, and
 * what the door does not run (a range entry) is refused by name; several partitions run paced. The kernel's own count of visits
 * (hits, uint32 atomics) and its counter are the oracles; the entry's registers and residency come from the CUDA runtime
 * loading the fixture's own image. */
static void fast_entries(eg_ctx* ctx, const char* dev_lib) {
    eg_unit *unit = NULL, *ranged = NULL;
    check(load(ctx, dev_lib, "dauto", 0xDB, &unit) == EG_OK && load(ctx, dev_lib, "dautorange", 0xDC, &ranged) == EG_OK,
          "eg_unit_load dauto and dautorange (automatic units with a persist and a range entry)");
    if (unit == NULL || ranged == NULL) return;
    struct cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    const int64_t sizes[3] = { 100003, 600011, 4099 };
    for (int s = 0; s < 3; ++s) {
        const int64_t n = sizes[s];
        struct auto_run r;
        auto_run_new(ctx, unit, n, (size_t)n, 0, NULL, NULL, &r);
        struct eg_run_report rep;
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        unsigned* hits = (unsigned*)malloc((size_t)n * sizeof(unsigned));
        int64_t geo[3] = { 0, 0, 0 };
        int ok = r.runner_status == EG_OK && eg_run(ctx, r.runner, &rep) == EG_OK && eg_sync(ctx) == EG_OK && hits != NULL;
        if (ok) {
            cudaMemcpy(hits, r.d[0], (size_t)n * sizeof(unsigned), cudaMemcpyDeviceToHost);
            cudaMemcpy(geo, r.d[1], sizeof(geo), cudaMemcpyDeviceToHost);
            int64_t wrong = 0;
            for (int64_t i = 0; i < n; ++i) wrong += hits[i] != 1;
            ok = wrong == 0 && rep.mode == EG_MODE_PERSIST && rep.finished == n && (rep.flags & EG_REPORT_DONE) != 0;
            if (!ok)
                printf("      mode %d finished %lld of %lld, %lld samples not visited exactly once\n", (int)rep.mode,
                       (long long)rep.finished, (long long)n, (long long)wrong);
        } else {
            printf("      runner %d, plan %d\n", (int)r.runner_status, (int)r.plan_status);
            reason_has(ctx, "");
        }
        char what[200];
        snprintf(what, sizeof(what), "persist run of %lld samples (grid %lld, block %lld, chunk %lld): every sample visited exactly once, counter == n",
                 (long long)n, (long long)geo[0], (long long)geo[1], (long long)geo[2]);
        check(ok, what);
        if (ok && s == 0) {
            const int64_t chunk = geo[2];
            void* handle = dlopen(dev_lib, RTLD_NOW);
            const void* image = handle ? dlsym(handle, "fixture__image") : NULL;
            cudaLibrary_t lib;
            cudaKernel_t kernel;
            struct cudaFuncAttributes fa;
            int per_sm = 0;
            const int fit = image != NULL && cudaLibraryLoadData(&lib, image, NULL, NULL, 0, NULL, NULL, 0) == cudaSuccess &&
                            cudaLibraryGetKernel(&kernel, lib, "dauto_persist") == cudaSuccess &&
                            cudaFuncGetAttributes(&fa, (const void*)kernel) == cudaSuccess &&
                            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, (const void*)kernel, (int)geo[1], 0) == cudaSuccess;
            check(chunk >= 1 && chunk <= (1 << 20) && (chunk & (chunk - 1)) == 0 && geo[1] >= 32 && geo[1] % 32 == 0,
                  "the persist chunk is a power of two in [1, 2^20] and the block is whole warps");
            check(fit && geo[1] <= 512 && geo[1] <= fa.maxThreadsPerBlock && geo[1] * fa.numRegs <= prop.regsPerBlock &&
                      geo[0] >= 1 && geo[0] <= (int64_t)prop.multiProcessorCount * per_sm,
                  "the persist grid never exceeds the blocks that fit resident, the block is at most 512 threads within the registers");
            struct eg_runner_figures rf;
            memset(&rf, 0, sizeof(rf));
            rf.struct_size = sizeof(rf);
            check(eg_runner_figures(ctx, r.runner, &rf) == EG_OK && rf.mode == EG_MODE_PERSIST && rf.grid == geo[0] &&
                      rf.block == geo[1] && rf.chunk == geo[2],
                  "eg_runner_figures of a persist run: mode PERSIST, grid, block and chunk == the launch the kernel saw");
            check(rep.launches_by_k[k_bin(1)] == 1 && rf.fill > 0.0 && rf.fill <= 1.0 && rf.every == -1 && rf.k == -1,
                  "a persist run: one launch in the bin of its step budget (1), the step fill it was sized for in (0, 1], no band cells");
            struct eg_entry_figures ef;
            memset(&ef, 0, sizeof(ef));
            ef.struct_size = sizeof(ef);
            check(fit && eg_plan_entry_figures(ctx, r.plan, &ef) == EG_OK && (ef.flags & EG_ENTRY_PERSIST) != 0 &&
                      ef.persist_regs == fa.numRegs && ef.persist_max_threads == fa.maxThreadsPerBlock,
                  "eg_plan_entry_figures of an automatic unit: EG_ENTRY_PERSIST, persist registers and max threads == the driver's own reads");
        }
        free(hits);
        auto_run_free(ctx, &r);
    }
    /* a count that would wrap the uint32 fetch counter: n plus one overshooting
     * fetch per lane must stay below 2^32 (2^32 itself is refused by the plan:
     * the unit's finished counter is uint32) */
    struct auto_run big;
    auto_run_new(ctx, unit, (int64_t)1 << 32, 1024, 0, NULL, NULL, &big);
    check(refused(big.plan_status, EG_BAD_REQUEST, ctx,
              "n_samples 4294967296 is above 4294967295, the most its 32-bit finished counter counts"),
        "a device plan of a finishing unit over 2^32 - 1 samples is refused BAD_REQUEST naming its finished counter");
    auto_run_free(ctx, &big);
    const int64_t huge[2] = { ((int64_t)1 << 32) - 1, ((int64_t)1 << 32) - ((int64_t)1 << 21) };
    for (int i = 0; i < 2; ++i) {
        struct auto_run r;
        auto_run_new(ctx, unit, huge[i], 1024, 0, NULL, NULL, &r);
        char what[120];
        snprintf(what, sizeof(what), "a persist runner over %lld samples is %s", (long long)huge[i],
                 i == 0 ? "refused BAD_REQUEST (the fetch counter would wrap)" : "made");
        check(r.plan_status == EG_OK && (i == 0 ? refused(r.runner_status, EG_BAD_REQUEST, ctx, "fewer than 2^32 samples per launch")
                                                : r.runner_status == EG_OK),
              what);
        auto_run_free(ctx, &r);
    }
    /* the range entry is not run by the door: refused by name, no silent fallback; several partitions run paced */
    struct auto_run r;
    auto_run_new(ctx, ranged, 5000, 5000, 0, NULL, NULL, &r);
    check(r.plan_status == EG_OK && refused(r.runner_status, EG_NOT_WRITTEN, ctx, "the range entry '_range'"),
          "an automatic unit with a range entry: eg_runner_new refused NOT_WRITTEN by name");
    auto_run_free(ctx, &r);
    const int64_t base[2] = { 0, 2500 }, count[2] = { 2500, 2500 };
    auto_run_new(ctx, unit, 5000, 5000, 2, base, count, &r);
    {
        struct eg_run_report rep;
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        unsigned hits[5000];
        int ok = r.plan_status == EG_OK && r.runner_status == EG_OK && eg_run(ctx, r.runner, &rep) == EG_OK && eg_sync(ctx) == EG_OK;
        if (ok) {
            cudaMemcpy(hits, r.d[0], sizeof(hits), cudaMemcpyDeviceToHost);
            int64_t wrong = 0;
            for (int i = 0; i < 5000; ++i) wrong += hits[i] != 1;
            ok = wrong == 0 && rep.mode == EG_MODE_BAND && rep.finished == 5000 && (rep.flags & EG_REPORT_DONE) != 0;
        }
        check(ok, "an automatic unit over two partitions runs paced, each band over its partitions: every sample visited exactly once");
    }
    auto_run_free(ctx, &r);
    eg_unit_free(ctx, unit);
    eg_unit_free(ctx, ranged);
}

/* ---- The automatic oscillator "dosc" through the runner: the persistent entry against the fused launch and a plain-C oracle.
 *
 * Per sample x, v advance by a symplectic Euler step (dt 0.01, every operation rounded on its own, so the oracle below computes the
 * device's bits), k counts the steps and the sample stops at k == nstop; the budget is the runner's max_steps. A batch of at most a
 * few waves is one fused launch (mode FUSED_ONE), a larger one the persistent entry (mode PERSIST); the fused reference of a large batch
 * is a plain eg_launch of the same unit with the budget in a plane the caller binds at the steps slot. */
enum { OSC_SPREAD, OSC_UNIFORM, OSC_MIXED, OSC_ALL_DONE };

struct osc_data {
    int64_t n;
    double *x, *v;
    int32_t *k, *nstop;
    uint8_t* term;
};

static int osc_data_new(struct osc_data* o, int64_t n) {
    o->n = n;
    o->x = (double*)calloc((size_t)n, sizeof(double));
    o->v = (double*)calloc((size_t)n, sizeof(double));
    o->k = (int32_t*)calloc((size_t)n, sizeof(int32_t));
    o->nstop = (int32_t*)calloc((size_t)n, sizeof(int32_t));
    o->term = (uint8_t*)calloc((size_t)n, 1);
    return o->x && o->v && o->k && o->nstop && o->term;
}

static void osc_data_free(struct osc_data* o) {
    free(o->x), free(o->v), free(o->k), free(o->nstop), free(o->term);
}

static int osc_data_copy(struct osc_data* to, const struct osc_data* from) {
    if (!osc_data_new(to, from->n)) return 0;
    memcpy(to->x, from->x, (size_t)from->n * sizeof(double));
    memcpy(to->v, from->v, (size_t)from->n * sizeof(double));
    memcpy(to->k, from->k, (size_t)from->n * sizeof(int32_t));
    memcpy(to->nstop, from->nstop, (size_t)from->n * sizeof(int32_t));
    memcpy(to->term, from->term, (size_t)from->n);
    return 1;
}

static void osc_fill(struct osc_data* o, int kind) {
    for (int64_t i = 0; i < o->n; ++i) {
        o->x[i] = 1.0 + 0.001 * (double)(i % 97);
        o->v[i] = 0.5 - 0.01 * (double)(i % 53);
        o->nstop[i] = kind == OSC_UNIFORM ? 250 : 1 + (int32_t)((i * 37) % 300);
        o->k[i] = kind == OSC_MIXED && i % 5 == 0 ? 3 : 0;
        o->term[i] = (kind == OSC_MIXED && i % 7 == 3) || kind == OSC_ALL_DONE;
    }
}

/* The oracle: every unfinished sample steps up to @p budget (clamped to the int range) steps while k < nstop. Returns the longest trip. */
static int64_t osc_oracle(struct osc_data* o, int64_t budget) {
    const int64_t cap = budget > 2147483647LL ? 2147483647LL : budget;
    int64_t longest = 0;
    for (int64_t i = 0; i < o->n; ++i) {
        if (o->term[i]) continue;
        int64_t ran = 0;
        for (; ran < cap && o->k[i] < o->nstop[i]; ++ran) {
            const double xn = o->x[i] + 0.01 * o->v[i];
            o->v[i] = o->v[i] + (-0.01) * xn;
            o->x[i] = xn;
            o->k[i] += 1;
        }
        if (o->k[i] >= o->nstop[i]) o->term[i] = 1;
        if (ran > longest) longest = ran;
    }
    return longest;
}

struct osc_run {
    struct tensor t[6];
    void* d[6];
    eg_plane* pl[6];
    eg_plan* plan;
    eg_runner* runner;
    int64_t n;
    eg_status plan_status, runner_status;
};

static const int osc_code[5] = { kDLFloat, kDLFloat, kDLInt, kDLInt, kDLBool };
static const int osc_bits[5] = { 64, 64, 32, 32, 8 };

/* A plan of @p unit over @p data on the device and, with @p max_steps above 0, a runner over it (flags, every as given). */
static void osc_run_new(eg_ctx* ctx, eg_unit* unit, const struct osc_data* data, uint32_t flags, int64_t every, int64_t max_steps,
                        struct osc_run* r) {
    memset(r, 0, sizeof(*r));
    r->n = data->n;
    const void* host[5] = { data->x, data->v, data->k, data->nstop, data->term };
    int32_t slots[5];
    for (int j = 0; j < 5; ++j) {
        r->pl[j] = zero_plane(ctx, &r->t[j], data->n, (size_t)data->n, osc_code[j], osc_bits[j], &r->d[j]);
        cudaMemcpy(r->d[j], host[j], (size_t)data->n * (size_t)(osc_bits[j] / 8), cudaMemcpyHostToDevice);
        slots[j] = j;
    }
    r->plan_status = plan_n(ctx, unit, EG_STRUCTURE_DEVICE, data->n, 0, NULL, NULL, &r->plan);
    if (r->plan_status == EG_OK) r->plan_status = bind_planes(ctx, r->plan, 5, slots, r->pl);
    if (r->plan_status != EG_OK || max_steps <= 0) return;
    struct eg_runner_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = flags;
    d.n_plans = 1;
    d.plans = &r->plan;
    d.every = every;
    d.max_steps = max_steps;
    r->runner_status = eg_runner_new(ctx, &d, &r->runner);
}

static void osc_run_read(const struct osc_run* r, struct osc_data* out) {
    cudaMemcpy(out->x, r->d[0], (size_t)r->n * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(out->v, r->d[1], (size_t)r->n * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(out->k, r->d[2], (size_t)r->n * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out->term, r->d[4], (size_t)r->n, cudaMemcpyDeviceToHost);
}

static void osc_run_free(eg_ctx* ctx, struct osc_run* r) {
    if (r->runner) eg_runner_free(ctx, r->runner);
    if (r->plan) eg_plan_free(ctx, r->plan);
    for (int j = 0; j < 5; ++j) {
        eg_plane_free(ctx, r->pl[j]);
        cudaFree(r->d[j]);
    }
}

/* One run of the runner over @p data: its report, the planes after it in @p out, and the figures of the launch. */
static int osc_runner_run(eg_ctx* ctx, eg_unit* unit, const struct osc_data* data, uint32_t flags, int64_t max_steps,
                          struct eg_run_report* rep, struct osc_data* out, struct eg_runner_figures* fig) {
    struct osc_run r;
    osc_run_new(ctx, unit, data, flags, 0, max_steps, &r);
    memset(rep, 0, sizeof(*rep));
    rep->struct_size = sizeof(*rep);
    int ok = r.runner_status == EG_OK && osc_data_copy(out, data) && eg_run(ctx, r.runner, rep) == EG_OK && eg_sync(ctx) == EG_OK;
    if (ok) osc_run_read(&r, out);
    if (fig != NULL) {
        memset(fig, 0, sizeof(*fig));
        fig->struct_size = sizeof(*fig);
        ok = ok && eg_runner_figures(ctx, r.runner, fig) == EG_OK;
    }
    if (!ok) {
        printf("      plan %d runner %d\n", (int)r.plan_status, (int)r.runner_status);
        reason_has(ctx, "");
    }
    osc_run_free(ctx, &r);
    return ok;
}

/* The fused reference: a plain launch of the unit with @p budget bound at its steps slot. */
static int osc_fused_launch(eg_ctx* ctx, eg_unit* unit, const struct osc_data* data, int64_t budget, struct osc_data* out) {
    struct osc_run r;
    osc_run_new(ctx, unit, data, 0, 0, 0, &r);
    struct tensor tw;
    void* dw = NULL;
    eg_plane* word = zero_plane(ctx, &tw, 1, 1, kDLInt, 64, &dw);
    cudaMemcpy(dw, &budget, sizeof(budget), cudaMemcpyHostToDevice);
    const int32_t slot = 6;
    int ok = r.plan_status == EG_OK && word != NULL && bind_planes(ctx, r.plan, 1, &slot, &word) == EG_OK &&
             osc_data_copy(out, data) && eg_launch(ctx, r.plan, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
    if (ok) osc_run_read(&r, out);
    else reason_has(ctx, "");
    osc_run_free(ctx, &r);
    eg_plane_free(ctx, word);
    cudaFree(dw);
    return ok;
}

static int64_t osc_count(const struct osc_data* o) {
    int64_t c = 0;
    for (int64_t i = 0; i < o->n; ++i) c += o->term[i] != 0;
    return c;
}

/* True when k and the mask are those of @p want exactly and x, v within 8 eps per step of the largest |x| (@p steps the longest trip). */
static int osc_agree(const struct osc_data* got, const struct osc_data* want, int64_t steps, int exact) {
    double top = 0.0;
    for (int64_t i = 0; i < want->n; ++i) top = fmax(top, fabs(want->x[i]));
    const double tol = 8.0 * DBL_EPSILON * (double)(steps > 1 ? steps : 1) * top;
    int ok = memcmp(got->k, want->k, (size_t)want->n * sizeof(int32_t)) == 0 && memcmp(got->term, want->term, (size_t)want->n) == 0;
    for (int64_t i = 0; ok && i < want->n; ++i)
        ok = fabs(got->x[i] - want->x[i]) <= tol && fabs(got->v[i] - want->v[i]) <= tol &&
             (!exact || (got->x[i] == want->x[i] && got->v[i] == want->v[i]));
    return ok;
}

static int64_t osc_longest(const struct osc_data* before, const struct osc_data* after) {
    int64_t longest = 0;
    for (int64_t i = 0; i < before->n; ++i)
        if (after->k[i] - before->k[i] > longest) longest = after->k[i] - before->k[i];
    return longest;
}

/* The door sizes the persistent chunk from the unit's stated step cost (dosc: the longest chunk, dosc2: the shortest), so two units of one
 * kernel run the same samples at two chunk lengths: the bits must not depend on it. Stops sit around the chunk boundary and the budget, some
 * samples are finished on entry, and every warp claims several times. */
static void persist_chunks(eg_ctx* ctx, eg_unit* dosc, eg_unit* dosc2, int64_t big) {
    int bits_ok = 1, differ_ok = 1, oracle_ok = 1;
    int chunk_a = 0, chunk_b = 0;
    for (int bi = 0; bi < 2; ++bi) {
        struct osc_data in, want, a, b;
        if (!osc_data_new(&in, big)) return;
        osc_fill(&in, OSC_MIXED);
        const int64_t c = 32, budget = bi == 0 ? 1000 : 2 * c;
        const int64_t stops[8] = { 1, c - 1, c, c + 1, 2 * c + 1, budget - 1, budget, budget + 7 };
        for (int64_t i = 0; i < big; ++i) in.nstop[i] = (int32_t)stops[i % 8];
        osc_data_copy(&want, &in);
        const int64_t longest = osc_oracle(&want, budget);
        struct eg_run_report ra, rb;
        struct eg_runner_figures fa, fb;
        const int ran = osc_runner_run(ctx, dosc, &in, 0, budget, &ra, &a, &fa) && osc_runner_run(ctx, dosc2, &in, 0, budget, &rb, &b, &fb);
        if (!ran) {
            bits_ok = 0;
        } else {
            chunk_a = fa.chunk, chunk_b = fb.chunk;
            differ_ok &= ra.mode == EG_MODE_PERSIST && rb.mode == EG_MODE_PERSIST && fb.chunk >= 1 && fb.chunk < fa.chunk;
            bits_ok &= memcmp(a.x, b.x, (size_t)big * sizeof(double)) == 0 && memcmp(a.v, b.v, (size_t)big * sizeof(double)) == 0 &&
                       memcmp(a.k, b.k, (size_t)big * sizeof(int32_t)) == 0 && memcmp(a.term, b.term, (size_t)big) == 0 &&
                       ra.steps == rb.steps && ra.finished == rb.finished;
            oracle_ok &= osc_agree(&a, &want, longest, 0) && ra.steps == longest && ra.finished == osc_count(&want);
            osc_data_free(&a), osc_data_free(&b);
        }
        osc_data_free(&in), osc_data_free(&want);
    }
    char what[200];
    snprintf(what, sizeof(what), "dosc and dosc2 are sized at two chunk lengths (%d and %d steps), both persistent runs", chunk_a, chunk_b);
    check(differ_ok, what);
    check(bits_ok, "persist chunk: the same samples at two chunk lengths leave the same bits and the same report (stops around the chunk boundary and the budget, samples finished on entry)");
    check(oracle_ok, "persist chunk: both runs equal the plain-C oracle (k, mask exactly, x and v within rounding), their report steps its longest trip");
}

/* A budget word past the int range: the door writes all 64 bits of max_steps, so a kernel that clamps the int64 word runs every sample to its
 * own stop, and a word truncated to 32 bits (2^32 + 37 would read 37) would cut them. */
static void persist_budget_word(eg_ctx* ctx, eg_unit* dosc, int64_t small, int64_t big) {
    const int64_t words[3] = { 1000, (int64_t)1 << 33, ((int64_t)1 << 32) + 37 };
    int bits_ok = 1, steps_ok = 1, done_ok = 1;
    for (int si = 0; si < 2; ++si) {
        struct osc_data in, base;
        if (!osc_data_new(&in, si == 0 ? small : big)) return;
        osc_fill(&in, OSC_SPREAD);
        struct eg_run_report r0;
        if (!osc_runner_run(ctx, dosc, &in, 0, words[0], &r0, &base, NULL)) {
            bits_ok = 0;
            continue;
        }
        done_ok &= r0.finished == in.n;
        for (int wi = 1; wi < 3; ++wi) {
            struct osc_data got;
            struct eg_run_report r;
            const int ran = osc_runner_run(ctx, dosc, &in, 0, words[wi], &r, &got, NULL);
            bits_ok &= ran && memcmp(got.x, base.x, (size_t)in.n * sizeof(double)) == 0 && memcmp(got.k, base.k, (size_t)in.n * sizeof(int32_t)) == 0 &&
                       memcmp(got.term, base.term, (size_t)in.n) == 0;
            done_ok &= ran && r.finished == in.n && (r.flags & EG_REPORT_DONE) != 0;
            steps_ok &= ran && (si == 0 ? r.steps == words[wi] : r.steps == r0.steps);
            if (ran) osc_data_free(&got);
        }
        osc_data_free(&base), osc_data_free(&in);
    }
    check(bits_ok && done_ok, "a budget word of 2^33 and of 2^32 + 37 (fused and persistent runs): every sample runs to its own stop, the bits those of a word of 1000");
    check(steps_ok, "a budget word past the int range: a persist run reports the same longest trip as the word 1000, a fused run its word");
}

/* A runner of the fused entry run, reset, its planes rewritten and run again: the second run does the work of the first. The budget word the
 * runner wrote at its construction is the entry's only budget, so the reset must leave it standing. */
static void fused_reset_then_run(eg_ctx* ctx, eg_unit* dosc, int64_t small) {
    struct osc_data in, twin = { 0 }, again = { 0 };
    struct eg_run_report rep, rep_twin;
    if (!osc_data_new(&in, small)) return;
    osc_fill(&in, OSC_SPREAD);
    struct osc_run r;
    osc_run_new(ctx, dosc, &in, 0, 0, 1000, &r);
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    int ok = r.runner_status == EG_OK && osc_runner_run(ctx, dosc, &in, 0, 1000, &rep_twin, &twin, NULL) && osc_data_copy(&again, &in);
    ok = ok && eg_run(ctx, r.runner, &rep) == EG_OK && eg_sync(ctx) == EG_OK && eg_runner_reset(ctx, r.runner) == EG_OK;
    if (ok) {
        const void* host[5] = { in.x, in.v, in.k, in.nstop, in.term };
        for (int j = 0; j < 5; ++j) cudaMemcpy(r.d[j], host[j], (size_t)in.n * (size_t)(osc_bits[j] / 8), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        ok = eg_run(ctx, r.runner, &rep) == EG_OK && eg_sync(ctx) == EG_OK;
    }
    if (ok) osc_run_read(&r, &again);
    check(ok && rep.mode == EG_MODE_FUSED_ONE && osc_longest(&in, &twin) > 0 && memcmp(again.x, twin.x, (size_t)in.n * sizeof(double)) == 0 &&
              memcmp(again.k, twin.k, (size_t)in.n * sizeof(int32_t)) == 0 && memcmp(again.term, twin.term, (size_t)in.n) == 0,
          "a fused-entry runner run, reset and run again (planes rewritten) ends as a runner never reset: the reset leaves the budget word");
    if (!ok) reason_has(ctx, "");
    osc_run_free(ctx, &r);
    osc_data_free(&in);
    osc_data_free(&twin);
    osc_data_free(&again);
}

/* The slot fill the persistent entry counts under EG_RUN_SLOT_FILL: the lane-steps it ran over the slots it offered (32 lanes times the chunk
 * per chunk head of a warp). The report gives their ratio; the rows below know the lane-steps (the sum of each sample's steps) and the chunk. */
static void persist_slot_fill(eg_ctx* ctx, eg_unit* dosc, int64_t small, int64_t big) {
    struct osc_data in;
    struct eg_run_report rep;
    struct eg_runner_figures fig;
    struct osc_data out;
    /* a spread batch: the fill is in (0, 1] and its slots are whole chunk heads of 32 lanes */
    if (!osc_data_new(&in, big)) return;
    osc_fill(&in, OSC_SPREAD);
    int64_t active = 0;
    for (int64_t i = 0; i < big; ++i) active += in.nstop[i];
    int ok = osc_runner_run(ctx, dosc, &in, EG_RUN_SLOT_FILL, 1000, &rep, &out, &fig);
    const double slots = ok && rep.slot_fill > 0.0 ? (double)active / rep.slot_fill : 0.0;
    check(ok && (rep.flags & EG_REPORT_SLOT_FILL) != 0 && rep.slot_fill > 0.0 && rep.slot_fill <= 1.0 &&
              fabs(slots - nearbyint(slots)) < 1e-6 * slots && fmod(nearbyint(slots), 32.0 * fig.chunk) == 0.0,
          "slot fill of a spread persist run: EG_REPORT_SLOT_FILL set, the fill in (0, 1], the slots offered (lane-steps / fill) a whole number of 32-lane chunk heads");
    if (ok) osc_data_free(&out);
    /* a uniform batch of whole warps: every step counted once, each sample's last chunk partial, one sample per lane per chunk run */
    osc_fill(&in, OSC_UNIFORM);
    ok = osc_runner_run(ctx, dosc, &in, EG_RUN_SLOT_FILL, 1000, &rep, &out, &fig);
    const int64_t stop = 250, heads = (stop + fig.chunk - 1) / fig.chunk;
    check(ok && (rep.flags & EG_REPORT_SLOT_FILL) != 0 &&
              rep.slot_fill == (double)(big * stop) / (double)(big * heads * fig.chunk),
          "slot fill of a uniform batch: every step counted once over n * ceil(stop / chunk) * chunk slots");
    if (ok) osc_data_free(&out);
    /* masked lanes: every sample stops after its first step, so a lane sits masked for the rest of its chunk: a warp's chunk head
     * offers 32 lanes times the chunk slots and 32 of them step, so the fill is 1 / chunk, exactly */
    osc_fill(&in, OSC_UNIFORM);
    for (int64_t i = 0; i < big; ++i) in.nstop[i] = 1;
    ok = osc_runner_run(ctx, dosc, &in, EG_RUN_SLOT_FILL, 1000, &rep, &out, &fig);
    check(ok && (rep.flags & EG_REPORT_SLOT_FILL) != 0 && fig.chunk > 1 && rep.slot_fill == (double)big / (double)(big * fig.chunk),
          "slot fill of lanes masked after their first step: they count as empty slots, the fill is 1 / chunk");
    if (ok) osc_data_free(&out);
    osc_data_free(&in);
    /* a batch run as one fused launch has no persistent entry to count: the fill is not reported */
    if (!osc_data_new(&in, small)) return;
    osc_fill(&in, OSC_SPREAD);
    ok = osc_runner_run(ctx, dosc, &in, EG_RUN_SLOT_FILL, 1000, &rep, &out, NULL);
    check(ok && rep.mode == EG_MODE_FUSED_ONE && (rep.flags & EG_REPORT_SLOT_FILL) == 0 && rep.slot_fill == 0.0,
          "EG_RUN_SLOT_FILL on a batch the door runs as one fused launch: EG_REPORT_SLOT_FILL clear");
    if (ok) osc_data_free(&out);
    osc_data_free(&in);
}

/* What the door serves under an automatic step count is pinned above; what it does not serve is refused by name, with no silent fallback. */
static void persist_refusals(eg_ctx* ctx, const char* dev_lib, eg_unit* dosc) {
    struct osc_data in;
    if (!osc_data_new(&in, 64)) return;
    osc_fill(&in, OSC_SPREAD);
    struct osc_run r;
    osc_run_new(ctx, dosc, &in, 0, 64, 1000, &r);
    check(r.plan_status == EG_OK && refused(r.runner_status, EG_BAD_REQUEST, ctx, "the runner picks the steps of each launch"),
          "an automatic unit with a compaction cadence (every 64): eg_runner_new refused BAD_REQUEST, the runner picks the steps of each launch");
    osc_run_free(ctx, &r);
    osc_data_free(&in);
    eg_unit* active = NULL;
    check(load(ctx, dev_lib, "dautoactive", 0xE6, &active) == EG_OK, "eg_unit_load dautoactive (an automatic unit that reads an active set)");
    if (active != NULL) {
        struct auto_run a;
        auto_run_new(ctx, active, 5000, 5000, 0, NULL, NULL, &a);
        check(a.plan_status == EG_OK && refused(a.runner_status, EG_NOT_WRITTEN, ctx, "an active set with an automatic step count"),
              "an automatic unit under an active set: eg_runner_new refused NOT_WRITTEN by name");
        auto_run_free(ctx, &a);
        eg_unit_free(ctx, active);
    }
    /* EG_RUN_SLOT_FILL counts a persistent entry: a fixed-step unit has none */
    eg_unit* fixed = NULL;
    check(load(ctx, dev_lib, "dcount1", 0xD9, &fixed) == EG_OK, "eg_unit_load dcount1 for the slot-fill refusal");
    if (fixed == NULL) return;
    struct tensor t[3];
    void* d[3];
    eg_plane* pl[3] = { zero_plane(ctx, &t[0], 64, 64, kDLFloat, 64, &d[0]), zero_plane(ctx, &t[1], 64, 64, kDLFloat, 64, &d[1]),
                        zero_plane(ctx, &t[2], 64, 64, kDLBool, 8, &d[2]) };
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plan* plan = NULL;
    struct eg_runner_desc rd;
    memset(&rd, 0, sizeof(rd));
    rd.struct_size = sizeof(rd);
    rd.flags = EG_RUN_SLOT_FILL;
    rd.n_plans = 1;
    rd.plans = &plan;
    rd.max_steps = 10;
    eg_runner* runner = NULL;
    const int ok = plan_n(ctx, fixed, EG_STRUCTURE_DEVICE, 64, 0, NULL, NULL, &plan) == EG_OK && bind_planes(ctx, plan, 3, slots, pl) == EG_OK;
    check(ok && refused(eg_runner_new(ctx, &rd, &runner), EG_BAD_REQUEST, ctx, "takes a fixed step count"),
          "EG_RUN_SLOT_FILL on a fixed-step device unit: eg_runner_new refused BAD_REQUEST by name");
    eg_runner_free(ctx, runner);
    eg_plan_free(ctx, plan);
    for (int j = 0; j < 3; ++j) eg_plane_free(ctx, pl[j]), cudaFree(d[j]);
    eg_unit_free(ctx, fixed);
}

/* dosc32 (an int32 steps word) and doscwide (8-byte addresses, a uint64 finished counter) through the runner, fused and persistent:
 * the door writes each steps word and zeroes and reads each counter at the width its slot states, so both leave dosc's bits and its
 * report (dosc is the oracle: the same kernel body over the other widths). */
/* Leave all ones in the small blocks the device pool hands out next on @p stream: a cell the door then makes on that stream holds
 * zero only where the door zeroed it, so a read past the cell's stated width sees all ones instead of a zero that hides it. */
static int poison_small_blocks(cudaStream_t stream) {
    void* blocks[64] = { NULL };
    int ok = 1;
    for (int k = 0; k < 64; ++k)
        ok = ok && cudaMallocAsync(&blocks[k], 64, stream) == cudaSuccess && cudaMemsetAsync(blocks[k], 0xFF, 64, stream) == cudaSuccess;
    for (int k = 0; k < 64; ++k)
        if (blocks[k] != NULL) cudaFreeAsync(blocks[k], stream);
    return ok;
}

static void persist_widths(eg_ctx* ctx, const char* dev_lib, eg_unit* dosc, int64_t small, int64_t big) {
    eg_unit *narrow = NULL, *wide = NULL, *wide32 = NULL;
    check(load(ctx, dev_lib, "dosc32", 0xCB, &narrow) == EG_OK && load(ctx, dev_lib, "doscwide", 0xCC, &wide) == EG_OK &&
              load(ctx, dev_lib, "dosc8c32", 0xBA, &wide32) == EG_OK,
          "eg_unit_load dosc32 (an int32 steps word), doscwide (8-byte addresses, a uint64 finished counter) and dosc8c32 (8-byte "
          "addresses, a uint32 finished counter)");
    if (narrow == NULL || wide == NULL || wide32 == NULL) {
        eg_unit_free(ctx, narrow), eg_unit_free(ctx, wide), eg_unit_free(ctx, wide32);
        return;
    }
    cudaStream_t poison = NULL;
    if (cudaStreamCreateWithFlags(&poison, cudaStreamNonBlocking) != cudaSuccess) poison = NULL;
    const int64_t budgets[2] = { 1000, 37 };
    int ran_ok[3] = { 1, 1, 1 }, same_ok[3] = { 1, 1, 1 };
    for (int si = 0; si < 2; ++si)
        for (int bi = 0; bi < 2; ++bi) {
            struct osc_data in, want;
            if (!osc_data_new(&in, si == 0 ? small : big)) return;
            osc_fill(&in, OSC_MIXED);
            struct eg_run_report r0;
            if (!osc_runner_run(ctx, dosc, &in, 0, budgets[bi], &r0, &want, NULL)) {
                ran_ok[0] = ran_ok[1] = ran_ok[2] = 0;
                osc_data_free(&in);
                continue;
            }
            eg_unit* const units[3] = { narrow, wide, wide32 };
            for (int ui = 0; ui < 3; ++ui) {
                struct osc_data got;
                struct eg_run_report r;
                /* the 4-byte counter of the 8-byte unit is made on a stream whose pool blocks hold all ones: a wider read is not zero */
                const int poisoned = units[ui] != wide32 || (eg_stream_use(ctx, (uint64_t)(uintptr_t)poison) == EG_OK && poison_small_blocks(poison));
                const int ran = poisoned && osc_runner_run(ctx, units[ui], &in, 0, budgets[bi], &r, &got, NULL);
                if (units[ui] == wide32) eg_stream_use(ctx, 0);
                ran_ok[ui] &= ran;
                same_ok[ui] &= ran && memcmp(got.x, want.x, (size_t)in.n * sizeof(double)) == 0 &&
                               memcmp(got.k, want.k, (size_t)in.n * sizeof(int32_t)) == 0 && memcmp(got.term, want.term, (size_t)in.n) == 0 &&
                               r.finished == r0.finished && r.steps == r0.steps && r.mode == r0.mode && r.flags == r0.flags;
                if (ran) osc_data_free(&got);
            }
            osc_data_free(&want), osc_data_free(&in);
        }
    check(ran_ok[0] && same_ok[0], "a device runner of a unit with an int32 steps word runs (fused and persistent, budgets 1000 and 37) and leaves the bits and the report of the int64 word");
    check(ran_ok[1] && same_ok[1], "a device runner of a unit of 8-byte addresses with a uint64 finished counter runs (fused and persistent) and leaves the bits and the report of the uint32 counter");
    check(ran_ok[2] && same_ok[2], "a device runner of a unit of 8-byte addresses with a uint32 finished counter runs (fused and persistent) and leaves the bits and the report of the unit of 4-byte addresses");
    eg_plan* capped = NULL;
    check(plan_n(ctx, wide32, EG_STRUCTURE_DEVICE, (int64_t)UINT32_MAX + 1, 0, NULL, NULL, &capped) == EG_BAD_REQUEST && capped == NULL &&
              reason_has(ctx, "32-bit finished counter"),
          "eg_plan_new DEVICE of a unit of 8-byte addresses with a uint32 finished counter and 2^32 samples is refused naming the counter");
    struct osc_data in;
    if (osc_data_new(&in, small)) {
        osc_fill(&in, OSC_MIXED);
        struct osc_run r;
        osc_run_new(ctx, narrow, &in, 0, 0, (int64_t)1 << 33, &r);
        check(r.plan_status == EG_OK && refused(r.runner_status, EG_BAD_REQUEST, ctx, "reads an int32 steps word: max_steps 8589934592 is past its range"),
              "a device runner of a unit with an int32 steps word and max_steps 2^33 is refused BAD_REQUEST naming the word and the budget");
        osc_run_free(ctx, &r);
        osc_data_free(&in);
    }
    eg_unit_free(ctx, narrow);
    eg_unit_free(ctx, wide);
    eg_unit_free(ctx, wide32);
    if (poison != NULL) cudaStreamSynchronize(poison), cudaStreamDestroy(poison);
}

static void persist_rows(eg_ctx* ctx, const char* dev_lib) {
    eg_unit *dosc = NULL, *dosc2 = NULL;
    check(load(ctx, dev_lib, "dosc", 0xE4, &dosc) == EG_OK && load(ctx, dev_lib, "dosc2", 0xE5, &dosc2) == EG_OK,
          "eg_unit_load dosc and dosc2 (automatic oscillators with a fused and a persistent entry)");
    if (dosc == NULL || dosc2 == NULL) return;
    struct cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    const int64_t small = 31, big = (int64_t)prop.multiProcessorCount * 512;    /* above the wave of any unit: the persistent entry */
    const int64_t budgets[3] = { 1000, 37, 2 };
    const int kinds[4] = { OSC_SPREAD, OSC_UNIFORM, OSC_MIXED, OSC_ALL_DONE };
    const int64_t sizes[2] = { small, big };
    int modes_ok = 1, agree_ok = 1, fused_ok = 1, int_ok = 1, trip_ok = 1, count_ok = 1, cut_ok = 1, still_ok = 1;
    for (int si = 0; si < 2; ++si)
        for (int ki = 0; ki < 4; ++ki)
            for (int bi = 0; bi < 3; ++bi) {
                struct osc_data in, want, run, fused;
                memset(&run, 0, sizeof(run));
                memset(&fused, 0, sizeof(fused));
                const int made = osc_data_new(&in, sizes[si]);
                if (made) osc_fill(&in, kinds[ki]);
                const int copied = made && osc_data_copy(&want, &in);
                const int64_t longest = copied ? osc_oracle(&want, budgets[bi]) : 0;
                struct eg_run_report rep;
                struct eg_runner_figures fig;
                const int ran = copied && osc_runner_run(ctx, dosc, &in, 0, budgets[bi], &rep, &run, &fig) &&
                                osc_fused_launch(ctx, dosc, &in, budgets[bi], &fused);
                if (!ran) {
                    modes_ok = agree_ok = 0;
                    printf("      the run of size %lld kind %d budget %lld did not complete\n", (long long)sizes[si], kinds[ki], (long long)budgets[bi]);
                } else {
                    const int persist = rep.mode == EG_MODE_PERSIST;
                    modes_ok &= rep.mode == (si == 0 ? EG_MODE_FUSED_ONE : EG_MODE_PERSIST);
                    agree_ok &= osc_agree(&run, &fused, longest, 0);
                    fused_ok &= osc_agree(&fused, &want, longest, 0);
                    int_ok &= memcmp(run.k, want.k, (size_t)in.n * sizeof(int32_t)) == 0 && memcmp(run.term, want.term, (size_t)in.n) == 0;
                    count_ok &= rep.finished == osc_count(&run) && ((rep.flags & EG_REPORT_DONE) != 0) == (osc_count(&run) == in.n);
                    trip_ok &= persist ? rep.steps == longest && osc_longest(&in, &run) == longest && (rep.flags & EG_REPORT_EXACT_STEPS)
                                       : rep.steps == budgets[bi];
                    if (kinds[ki] == OSC_MIXED && budgets[bi] == 37 && in.n >= 31)
                        cut_ok &= osc_longest(&in, &run) == 37 && osc_count(&run) < in.n;
                    if (kinds[ki] == OSC_ALL_DONE)
                        still_ok &= memcmp(run.x, in.x, (size_t)in.n * sizeof(double)) == 0 && rep.finished == in.n && rep.steps == (persist ? 0 : budgets[bi]);
                }
                if (made) osc_data_free(&in);
                if (copied) osc_data_free(&want);
                if (ran) osc_data_free(&run), osc_data_free(&fused);
            }
    check(modes_ok, "dosc runner: a batch of 31 samples runs as one fused launch (mode FUSED_ONE), one of 512 per SM as the persistent entry (mode PERSIST)");
    check(agree_ok, "dosc runner: the runner's persistent entry leaves k and the mask exactly, x and v within 8 eps a step, of one fused launch with the same budget (spread, uniform, mixed stops, none unfinished, budgets 1000, 37, 2)");
    check(fused_ok && int_ok, "dosc runner: k and the mask equal the plain-C oracle's exactly, x and v its values within rounding, for the runner and the fused launch");
    check(count_ok, "dosc runner: the report's finished count equals the mask's set count, DONE is set exactly when every sample finished");
    check(trip_ok, "dosc runner: a persist run's report steps is the longest per-sample trip of the launch (the planes' own step moves), EXACT_STEPS set; a fused run reports its budget");
    check(cut_ok, "dosc runner: a budget of 37 cuts the longest samples at exactly 37 steps and leaves some unfinished (mixed stops, some samples finished on entry)");
    check(still_ok, "dosc runner: a batch finished on entry moves nothing and reports every sample finished");
    persist_chunks(ctx, dosc, dosc2, big);
    persist_budget_word(ctx, dosc, small, big);
    persist_widths(ctx, dev_lib, dosc, small, big);
    persist_slot_fill(ctx, dosc, small, big);
    fused_reset_then_run(ctx, dosc, small);
    persist_refusals(ctx, dev_lib, dosc);
    eg_unit_free(ctx, dosc);
    eg_unit_free(ctx, dosc2);
}

/* A lookup set on the DEVICE: lane i < *count writes the sample map[i]. A plain launch writes exactly the mapped samples (plain-C
 * oracle over the map); a recorded graph replays with a smaller count the caller writes into its own plane (no re-record);
 * eg_set_count is refused (the count is the caller's plane) and a count above the map's entries is refused at launch. */
static void lookup_device(eg_ctx* ctx, const char* dev_lib) {
    enum { SM = 64, ENTRIES = 16 };
    double x[SM], y0[SM], want[SM], got[SM];
    int32_t map[ENTRIES];
    eg_unit* unit = NULL;
    check(load(ctx, dev_lib, "dlookup", 0xDD, &unit) == EG_OK, "eg_unit_load dlookup (a checked lookup set on the device)");
    if (unit == NULL) return;
    {
        eg_plan* wide = NULL;
        check(refused(plan_n(ctx, unit, EG_STRUCTURE_DEVICE, (int64_t)1 << 31, 0, NULL, NULL, &wide), EG_BAD_REQUEST, ctx,
                  "unit 'dlookup': n_samples 2147483648 is above 2147483647, the most its 32-bit index map counts") && wide == NULL,
              "a device plan of a unit with a 32-bit index map over 2^31 - 1 samples is refused BAD_REQUEST naming the map");
        check(plan_n(ctx, unit, EG_STRUCTURE_DEVICE, ((int64_t)1 << 31) - 1, 0, NULL, NULL, &wide) == EG_OK && eg_plan_free(ctx, wide) == EG_OK,
              "a device plan of a unit with a 32-bit index map over 2^31 - 1 samples is made (unbound)");
    }
    for (int i = 0; i < SM; ++i) x[i] = (double)i * 0.5 - 3.0, y0[i] = -1.0;
    for (int i = 0; i < ENTRIES; ++i) map[i] = (i * 5 + 3) % SM;
    double *dy = dev_doubles(y0, SM), *dx = dev_doubles(x, SM);
    int32_t* dm = NULL;
    uint32_t* dc = NULL;
    cudaMalloc((void**)&dm, sizeof(map));
    cudaMalloc((void**)&dc, sizeof(uint32_t));
    cudaMemcpy(dm, map, sizeof(map), cudaMemcpyHostToDevice);
    struct tensor ty, tx, tm, tc;
    eg_plane *py = wrap(ctx, &ty, dy, 1, SM, 0, 1, 0), *px = wrap(ctx, &tx, dx, 1, SM, 0, 1, 0);
    eg_plane *pm = wrap_device_typed(ctx, &tm, dm, ENTRIES, kDLInt, 32), *pc = wrap_device_typed(ctx, &tc, dc, 1, kDLUInt, 32);
    int ok = py && px && pm && pc;
    eg_plan* p = NULL;
    const int32_t slots[4] = { 0, 1, 2, 3 };
    eg_plane* planes[4] = { py, px, pm, pc };
    uint32_t count = ENTRIES;
    cudaMemcpy(dc, &count, sizeof(count), cudaMemcpyHostToDevice); /* binding reads the count: it is written first */
    ok = ok && plan_n(ctx, unit, EG_STRUCTURE_DEVICE, SM, 0, NULL, NULL, &p) == EG_OK && bind_planes(ctx, p, 4, slots, planes) == EG_OK;
    ok = ok && eg_launch(ctx, p, NULL) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost);
    for (int i = 0; i < SM; ++i) want[i] = y0[i];
    for (int i = 0; i < ENTRIES; ++i) want[map[i]] = 2.0 * x[map[i]] + 1.0;
    ok = ok && memcmp(got, want, sizeof(got)) == 0;
    check(ok, "a DEVICE lookup set: a plain launch writes exactly the mapped samples, the others stay untouched (bitwise)");
    for (int i = 0; i < SM; ++i) x[i] = -x[i] - 7.0, y0[i] = -1.0;
    cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y0, sizeof(y0), cudaMemcpyHostToDevice);
    eg_graph* g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost);
    for (int i = 0; i < SM; ++i) want[i] = y0[i];
    for (int i = 0; i < ENTRIES; ++i) want[map[i]] = 2.0 * x[map[i]] + 1.0;
    ok = ok && memcmp(got, want, sizeof(got)) == 0;
    for (int i = 0; i < SM; ++i) x[i] += 100.0;
    cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice);
    count = 6;
    cudaMemcpy(dc, &count, sizeof(count), cudaMemcpyHostToDevice);
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
    cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost);
    for (int i = 0; i < (int)count; ++i) want[map[i]] = 2.0 * x[map[i]] + 1.0;
    ok = ok && memcmp(got, want, sizeof(got)) == 0;
    if (!ok) printf("      sample %d: %.17g (want %.17g)\n", map[0], got[map[0]], want[map[0]]);
    check(ok, "a DEVICE lookup set recorded once: after the caller writes a smaller count into its plane, the replay refreshes the first entries' samples and the rest keep theirs (bitwise)");
    ok = refused(eg_set_count(ctx, p, 1), EG_BAD_REQUEST, ctx, "is a lookup set: its count is the caller's plane, bind it again");
    count = ENTRIES + 1;
    cudaMemcpy(dc, &count, sizeof(count), cudaMemcpyHostToDevice);
    ok = ok && refused(eg_launch(ctx, p, NULL), EG_BAD_REQUEST, ctx, "above the map's 16 entries");
    check(ok, "a DEVICE lookup set: eg_set_count refused BAD_REQUEST (the count is the caller's plane), a count above the map's entries refused at launch by reason");
    /* a map entry that names no sample of the plan: the lane is skipped, the fault cell claims the map's slot with the entry, the launch is a FAULT by name */
    count = ENTRIES;
    cudaMemcpy(dc, &count, sizeof(count), cudaMemcpyHostToDevice);
    for (int i = 0; i < SM; ++i) y0[i] = -1.0;
    cudaMemcpy(dy, y0, sizeof(y0), cudaMemcpyHostToDevice);
    const int32_t stray = SM + 6;
    cudaMemcpy(dm + 3, &stray, sizeof(stray), cudaMemcpyHostToDevice);
    ok = eg_launch(ctx, p, NULL) == EG_FAULT && reason_has(ctx, "unit 'dlookup': slot 2 ('index_map'): index map entry 70 names no sample of the plan's 64");
    cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost);
    for (int i = 0; i < SM; ++i) want[i] = y0[i];
    for (int i = 0; i < ENTRIES; ++i)
        if (i != 3) want[map[i]] = 2.0 * x[map[i]] + 1.0;
    ok = ok && memcmp(got, want, sizeof(got)) == 0;
    check(ok, "a DEVICE lookup set with a map entry past the samples: FAULT naming the unit, the map slot and the entry; the lane is skipped, every other mapped sample is written");
    if (g) eg_graph_free(ctx, g);
    if (p) eg_plan_free(ctx, p);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, pm);
    eg_plane_free(ctx, pc);
    eg_unit_free(ctx, unit);
}

/* ---- transforms ---------------------------------------------------------- */

static void fft_move(void* dst, const void* src, size_t bytes) { cudaMemcpy(dst, src, bytes, cudaMemcpyDefault); }

#include "fft_cases.inc"

/* A device plan equals the host plan within the width's tolerance: every kind and adjoint, norm and shape. */
static void fft_cross(eg_ctx* dev, eg_ctx* host) {
    static const struct { eg_fft_kind kind; uint32_t flags; } kinds[] = {
        { EG_FFT_C2C, 0 }, { EG_FFT_C2C, EG_FFT_INVERSE }, { EG_FFT_R2C, 0 }, { EG_FFT_C2R, 0 },
        { EG_FFT_C2C, EG_FFT_ADJOINT }, { EG_FFT_R2C, EG_FFT_ADJOINT }, { EG_FFT_C2R, EG_FFT_ADJOINT } };
    for (int w = 0; w < 2; ++w) {
        const uint32_t bits = w == 0 ? 32 : 64;
        int ok = 1;
        for (int k = 0; k < 7; ++k)
            for (int g = 0; g < FFT_GEOMS && ok; ++g)
                for (int norm = EG_FFT_NORM_BACKWARD; norm <= EG_FFT_NORM_ORTHO && ok; ++norm) {
                    const struct fft_case c = fft_case_of(&fft_geoms[g], kinds[k].kind, kinds[k].flags, norm, bits);
                    int64_t is[4], os[4];
                    const size_t n_in = fft_floats(is, fft_plane(&c, 1, is)), n_out = fft_floats(os, fft_plane(&c, 0, os));
                    double* in = malloc(n_in * sizeof(double));
                    double* on_dev = malloc(n_out * sizeof(double));
                    double* on_host = malloc(n_out * sizeof(double));
                    fft_fill(in, n_in, bits);
                    ok = fft_apply(dev, 1, &c, in, on_dev) == EG_OK && fft_apply(host, 0, &c, in, on_host) == EG_OK;
                    double top = 0;
                    for (size_t i = 0; ok && i < n_out; ++i) top = fabs(on_host[i]) > top ? fabs(on_host[i]) : top;
                    const double tol = 8 * fft_eps(bits) * ((double)fft_points(&c) + 4) * (1 + top);
                    for (size_t i = 0; ok && i < n_out; ++i) ok = fabs(on_dev[i] - on_host[i]) <= tol;
                    if (!ok) printf("      kind %d flags %u geometry %d norm %d: tolerance %g\n", kinds[k].kind, kinds[k].flags, g, norm, tol);
                    free(in);
                    free(on_dev);
                    free(on_host);
                }
        char what[128];
        snprintf(what, sizeof(what), "eg_fft_run float%u: the device plan equals the host plan within 8*eps*(n+4)*(1+max), every kind, adjoint, norm and shape", bits);
        check(ok, what);
    }
}

/* A plane of @p n elements of @p code / @p bits over @p data, on the device (@p cuda) or the host. */
static eg_plane* wrap_as(eg_ctx* ctx, struct tensor* t, void* data, int64_t n, int cuda, uint8_t code, uint8_t bits) {
    memset(t, 0, sizeof(*t));
    t->shape[0] = n;
    t->managed.version.major = DLPACK_MAJOR_VERSION;
    t->managed.dl_tensor.data = data;
    t->managed.dl_tensor.device.device_type = cuda ? kDLCUDA : kDLCPU;
    t->managed.dl_tensor.ndim = 1;
    t->managed.dl_tensor.dtype.code = code;
    t->managed.dl_tensor.dtype.bits = bits;
    t->managed.dl_tensor.dtype.lanes = 1;
    t->managed.dl_tensor.shape = t->shape;
    eg_plane* p = NULL;
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

/* eg_copy across the host and the device: host -> device -> device -> host returns the input bitwise for each dtype
 * (same data, so the oracle is the input bytes); a shape or dtype mismatch and a copy inside a recording are refused by
 * status and sentence; a same-side device copy still records. */
static void copy_across(eg_ctx* ctx) {
    enum { COUNT = 1000 };
    static const struct { uint8_t code, bits; const char* name; } kinds[5] = {
        { kDLFloat, 64, "f64" }, { kDLFloat, 32, "f32" }, { kDLInt, 64, "i64" }, { kDLInt, 32, "i32" }, { kDLInt, 8, "i8" },
    };
    for (int k = 0; k < 5; ++k) {
        const size_t bytes = (size_t)COUNT * (kinds[k].bits / 8);
        unsigned char *in = malloc(bytes), *out = calloc(bytes, 1), *dev_a = NULL, *dev_b = NULL;
        unsigned state = 12345u + (unsigned)k;
        for (size_t i = 0; in && i < bytes; ++i) in[i] = (unsigned char)((state = state * 1664525u + 1013904223u) >> 24);
        cudaMalloc((void**)&dev_a, bytes);
        cudaMalloc((void**)&dev_b, bytes);
        struct tensor th_in, th_out, td_a, td_b;
        eg_plane* h_in = wrap_as(ctx, &th_in, in, COUNT, 0, kinds[k].code, kinds[k].bits);
        eg_plane* h_out = wrap_as(ctx, &th_out, out, COUNT, 0, kinds[k].code, kinds[k].bits);
        eg_plane* d_a = wrap_as(ctx, &td_a, dev_a, COUNT, 1, kinds[k].code, kinds[k].bits);
        eg_plane* d_b = wrap_as(ctx, &td_b, dev_b, COUNT, 1, kinds[k].code, kinds[k].bits);
        char what[160];
        snprintf(what, sizeof(what), "eg_copy host -> device -> device -> host returns the input bitwise (%s)", kinds[k].name);
        int ok = in && out && h_in && h_out && d_a && d_b && eg_copy(ctx, h_in, d_a) == EG_OK && eg_copy(ctx, d_a, d_b) == EG_OK &&
                 eg_copy(ctx, d_b, h_out) == EG_OK && memcmp(in, out, bytes) == 0;
        check(ok, what);
        if (k == 0) {
            eg_plane* shorter = NULL;
            struct tensor ts;
            shorter = wrap_as(ctx, &ts, dev_b, COUNT - 1, 1, kinds[0].code, 64);
            check(shorter && refused(eg_copy(ctx, h_in, shorter), EG_BAD_REQUEST, ctx, "one shape and dtype"),
                  "eg_copy host -> device of another shape: BAD_REQUEST, one shape and dtype");
            eg_plane_free(ctx, shorter);
            shorter = wrap_as(ctx, &ts, dev_b, COUNT, 1, kDLInt, 64);
            check(shorter && refused(eg_copy(ctx, shorter, h_in), EG_BAD_REQUEST, ctx, "one shape and dtype"),
                  "eg_copy device -> host of another dtype of the same width: BAD_REQUEST, one shape and dtype");
            eg_plane_free(ctx, shorter);
            eg_graph* g = NULL;
            cudaMemset(dev_b, 0, bytes);
            cudaMemset(dev_a, 0, bytes);
            memset(out, 0, bytes);
            ok = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, h_in, d_a) == EG_OK && eg_copy(ctx, d_a, d_b) == EG_OK && eg_copy(ctx, d_b, h_out) == EG_OK &&
                 eg_record_end(ctx, NULL, &g) == EG_OK;
            ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK;
            unsigned char* back = calloc(bytes, 1);
            ok = ok && back && cudaMemcpy(back, dev_b, bytes, cudaMemcpyDeviceToHost) == cudaSuccess && memcmp(back, in, bytes) == 0 && memcmp(out, in, bytes) == 0;
            if (g == NULL) (void)eg_record_abort(ctx);
            check(ok, "inside a recording plain host memory -> device -> device -> plain host memory records and replays, bitwise");
            free(back);
            if (g) eg_graph_free(ctx, g);
        }
        eg_plane_free(ctx, h_in);
        eg_plane_free(ctx, h_out);
        eg_plane_free(ctx, d_a);
        eg_plane_free(ctx, d_b);
        cudaFree(dev_a);
        cudaFree(dev_b);
        free(in);
        free(out);
    }
}


/* The graph builder on a device context: forks and joins, waits, conditionals (IF, IF_ELSE, WHILE with a cap, a negated test, a sample
 * of a flag array, a count against a baseline) and a rebound plan, each replayed and compared with the add-order run bitwise (dprefix:
 * y = 2 x + 1 over the first count samples). The race row runs on a context of its own: a refused fork_end leaves the recording open. */
enum { BN = 64 };

struct gb {
    eg_ctx* ctx;
    eg_unit* unit;
    struct tensor t[7];
    double *dx, *d1, *d2, *d3;
    uint32_t *dc, *df;
    eg_plane *px, *p1, *p2, *p3, *pc, *pf, *pd;
    eg_plan *a, *b, *c, *d;    /* a: p1 <- x, b: p2 <- x, c: p2 <- p1, d: p1 <- x again */
};

static int gb_make(struct gb* g, const char* dev_lib) {
    static double x[BN];
    for (int i = 0; i < BN; ++i) x[i] = 0.5 * i - 7.0;
    eg_status s = EG_OK;
    memset(g, 0, sizeof(*g));
    g->ctx = context(EG_CTX_DEVICE, 0, &s);
    if (s != EG_OK || load(g->ctx, dev_lib, "dprefix", 0xD6, &g->unit) != EG_OK) return 0;
    uint32_t count = BN;
    g->dx = dev_doubles(x, BN), g->d1 = dev_doubles(NULL, BN), g->d2 = dev_doubles(NULL, BN), g->d3 = dev_doubles(NULL, BN);
    cudaMalloc((void**)&g->dc, sizeof(count));
    cudaMemcpy(g->dc, &count, sizeof(count), cudaMemcpyHostToDevice);
    cudaMalloc((void**)&g->df, 4 * sizeof(uint32_t));
    cudaMemset(g->df, 0, 4 * sizeof(uint32_t));
    eg_ctx* c = g->ctx;
    g->px = wrap(c, &g->t[0], g->dx, 1, BN, 0, 1, 0), g->p1 = wrap(c, &g->t[1], g->d1, 1, BN, 0, 1, 0), g->p2 = wrap(c, &g->t[2], g->d2, 1, BN, 0, 1, 0);
    g->p3 = wrap(c, &g->t[3], g->d3, 1, BN, 0, 1, 0);
    g->pc = wrap_typed(c, &g->t[4], g->dc, kDLUInt, 32, 1, 1), g->pf = wrap_typed(c, &g->t[5], g->df, kDLUInt, 32, 4, 1);
    g->pd = wrap(c, &g->t[6], g->d3, 1, 4, 0, 1, 0);    /* a float64 plane: not a condition cell */
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane* in[4][3] = { { g->p1, g->px, g->pc }, { g->p2, g->px, g->pc }, { g->p2, g->p1, g->pc }, { g->p1, g->px, g->pc } };
    eg_plan** plans[4] = { &g->a, &g->b, &g->c, &g->d };
    int ok = g->px && g->p1 && g->p2 && g->p3 && g->pc && g->pf && g->pd;
    for (int k = 0; ok && k < 4; ++k)
        ok = plan_n(c, g->unit, EG_STRUCTURE_DEVICE, BN, 0, NULL, NULL, plans[k]) == EG_OK && bind_planes(c, *plans[k], 3, slots, in[k]) == EG_OK;
    return ok;
}

static void gb_free(struct gb* g) {
    eg_ctx_free(g->ctx);    /* the plans, planes and unit go with it; an open recording is dropped */
    cudaFree(g->dx), cudaFree(g->d1), cudaFree(g->d2), cudaFree(g->d3), cudaFree(g->dc), cudaFree(g->df);
}

static void gb_clear(struct gb* g) {
    cudaMemset(g->d1, 0, BN * sizeof(double)), cudaMemset(g->d2, 0, BN * sizeof(double)), cudaMemset(g->d3, 0, BN * sizeof(double));
    cudaDeviceSynchronize();
}

static void gb_flags(struct gb* g, uint32_t f0, uint32_t f1, uint32_t f2) {
    const uint32_t f[4] = { f0, f1, f2, 0 };
    cudaMemcpy(g->df, f, sizeof(f), cudaMemcpyHostToDevice);
}

/* 1: the plane holds 2 x + 1 (what: 1) or zeros (what: 0), bitwise. */
static int gb_holds(const double* dev, int what) {
    double got[BN];
    cudaDeviceSynchronize();
    cudaMemcpy(got, dev, sizeof(got), cudaMemcpyDeviceToHost);
    for (int i = 0; i < BN; ++i) {
        const double want = what ? 2.0 * (0.5 * i - 7.0) + 1.0 : 0.0;
        if (memcmp(&got[i], &want, sizeof(want)) != 0) return 0;
    }
    return 1;
}

static eg_status gb_cond(struct gb* g, int kind, uint32_t flags, int32_t arms, eg_plane* cell, int64_t index, eg_plane* baseline, int64_t base_index,
                         int64_t max_iters) {
    struct eg_cond_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = kind, d.flags = flags, d.n_arms = arms, d.cell = cell, d.cell_index = index;
    d.baseline = baseline, d.baseline_index = base_index, d.max_iters = max_iters;
    return eg_record_cond_begin(g->ctx, &d);
}

/* One replay of the graph, then eg_sync: OK. */
/* A description's node count, edge count and node kinds as a string, to compare two recordings. */
static int gb_shape(eg_ctx* c, const eg_graph* gr, int* n_nodes, int* n_edges, char* kinds, size_t room) {
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    if (eg_graph_describe(c, gr, &d) != EG_OK || (size_t)d.n_nodes + 1 > room) return 0;
    for (int i = 0; i < d.n_nodes; ++i)
        kinds[i] = (char)('A' + d.nodes[i].kind);
    kinds[d.n_nodes] = 0;
    *n_nodes = d.n_nodes;
    *n_edges = d.n_edges;
    return 1;
}

static int gb_replay(struct gb* g, eg_graph* gr) { return eg_graph_launch(g->ctx, gr) == EG_OK && eg_sync(g->ctx) == EG_OK; }

static int gb_edge(const struct eg_graph_description* d, int from, int to, eg_gedge_kind kind, const eg_plane* plane) {
    for (int i = 0; i < d->n_edges; ++i)
        if (d->edges[i].from == from && d->edges[i].to == to && d->edges[i].kind == kind && d->edges[i].plane == plane) return 1;
    return 0;
}

static void gb_dump(const struct eg_graph_description* d) {
    printf("      description: %d nodes, %d edges, %d levels\n", d->n_nodes, d->n_edges, d->n_levels);
    for (int i = 0; i < d->n_nodes; ++i)
        printf("      node %d: kind %d parent %d level %d arm %d unit %s\n", i, d->nodes[i].kind, d->nodes[i].parent, d->nodes[i].level, d->nodes[i].arm,
               d->nodes[i].unit ? d->nodes[i].unit : "-");
    for (int i = 0; i < d->n_edges; ++i)
        printf("      edge %d -> %d: kind %d plane %p\n", d->edges[i].from, d->edges[i].to, d->edges[i].kind, (void*)d->edges[i].plane);
}

/* A recording a failed row left open would fail every row after it: start over on a fresh context. */
#define GB_SECTION_END()                                         \
    do {                                                         \
        if (failures != mark) {                                  \
            gb_free(&g);                                         \
            if (!gb_make(&g, dev_lib)) return;                   \
            c = g.ctx, gr = NULL;                                \
        }                                                        \
        mark = failures;                                         \
    } while (0)

static void graph_builder_device(const char* dev_lib) {
    struct gb g;
    check(gb_make(&g, dev_lib), "graph builder: a device context, dprefix and its planes made");
    if (g.ctx == NULL || g.a == NULL || g.d == NULL) return;
    eg_ctx* c = g.ctx;
    eg_graph* gr = NULL;
    int ok, mark = failures;

    /* fork and join */
    gb_clear(&g);
    ok = eg_record_begin(c) == EG_OK && eg_record_fork_begin(c) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK && eg_record_fork_branch(c) == EG_OK &&
         eg_launch(c, g.b, NULL) == EG_OK && eg_record_fork_end(c) == EG_OK && eg_record_end(c, NULL, &gr) == EG_OK;
    if (!ok) reason_has(c, "(the fork recording was refused)");
    ok = ok && gb_replay(&g, gr) && gb_replay(&g, gr);
    check(ok && gb_holds(g.d1, 1) && gb_holds(g.d2, 1), "device fork/join: two branches writing disjoint planes replay to the add-order values");
    if (gr) eg_graph_free(c, gr);
    gr = NULL;
    GB_SECTION_END();

    /* wait: its refusals, then a dependent branch ordered after the producer */
    gb_clear(&g);
    eg_plane* w1[1] = { g.p1 };
    eg_plane* wx[1] = { g.px };
    eg_plane* w2[1] = { g.p2 };
    ok = eg_record_begin(c) == EG_OK && refused(eg_record_wait(c, 1, w1), EG_BAD_REQUEST, c, "no fork is open") &&
         eg_record_fork_begin(c) == EG_OK && refused(eg_record_fork_branch(c), EG_BAD_REQUEST, c, "empty") && eg_launch(c, g.a, NULL) == EG_OK &&
         refused(eg_record_wait(c, 1, w1), EG_BAD_REQUEST, c, "written by this branch") && eg_record_fork_branch(c) == EG_OK &&
         refused(eg_record_wait(c, 1, wx), EG_BAD_REQUEST, c, "written by no earlier sibling branch") && eg_record_wait(c, 1, w1) == EG_OK &&
         eg_launch(c, g.c, NULL) == EG_OK && refused(eg_record_wait(c, 1, w2), EG_BAD_REQUEST, c, "written by this branch") &&
         eg_record_fork_end(c) == EG_OK && eg_record_end(c, NULL, &gr) == EG_OK;
    if (!ok) reason_has(c, "(the wait recording was refused)");
    check(ok, "device wait: refused outside a branch, for an empty branch, for a plane this branch writes and one no earlier branch writes; accepted after its producer");
    for (int k = 0; ok && k < 3; ++k) ok = gb_replay(&g, gr);
    {
        double got[BN];
        cudaMemcpy(got, g.d2, sizeof(got), cudaMemcpyDeviceToHost);
        int same = 1;
        for (int i = 0; i < BN; ++i) {
            const double want = 2.0 * (2.0 * (0.5 * i - 7.0) + 1.0) + 1.0;
            same &= memcmp(&got[i], &want, sizeof(want)) == 0;
        }
        check(ok && same, "device wait: the dependent branch ran after its producer, 3 replays: 2 (2 x + 1) + 1 bitwise");
    }
    {   /* the description the door built at record time: a fork of two branches, a wait, a launch ordered after its producer */
        struct eg_graph_description d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        const int described = ok && eg_graph_describe(c, gr, &d) == EG_OK && d.n_nodes == 7;
        const int dumped_before = failures;
        check(described && d.nodes[0].kind == EG_GNODE_FORK && d.nodes[1].kind == EG_GNODE_BRANCH && d.nodes[1].parent == 0 && d.nodes[2].kind == EG_GNODE_LAUNCH &&
                  d.nodes[2].parent == 1 && d.nodes[3].kind == EG_GNODE_BRANCH && d.nodes[3].parent == 0 && d.nodes[4].kind == EG_GNODE_WAIT && d.nodes[4].parent == 3 &&
                  d.nodes[5].kind == EG_GNODE_LAUNCH && d.nodes[5].parent == 3 && d.nodes[6].kind == EG_GNODE_JOIN && d.nodes[6].parent == -1,
              "device description: fork, two branches, a wait, two launches and the join, with their parents");
        check(described && gb_edge(&d, 2, 4, EG_GEDGE_WAIT, g.p1) && gb_edge(&d, 4, 5, EG_GEDGE_ORDER, NULL) && gb_edge(&d, 2, 6, EG_GEDGE_JOIN, NULL) && gb_edge(&d, 5, 6, EG_GEDGE_JOIN, NULL) && d.nodes[5].level > d.nodes[2].level && d.n_levels >= 3 &&
                  d.nodes[2].unit != NULL && strcmp(d.nodes[2].unit, "dprefix") == 0,
              "device description: the WAIT edge from the producer to the wait names its plane, the reader follows the wait, both launches join, and the reader sits on a later level");
        if (failures != dumped_before && ok) {
            printf("      the planes: p1 %p\n", (void*)g.p1);
            gb_dump(&d);
        }
    }
    if (gr) eg_graph_free(c, gr);
    gr = NULL;
    GB_SECTION_END();

    /* conditionals over a sample of a flag array */
    gb_clear(&g);
    gb_flags(&g, 0, 0, 1);
    ok = eg_record_begin(c) == EG_OK && gb_cond(&g, EG_COND_IF, 0, 0, g.pf, 2, NULL, 0, 0) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK &&
         eg_record_cond_end(c) == EG_OK && eg_record_end(c, NULL, &gr) == EG_OK;
    if (!ok) reason_has(c, "(the IF recording was refused)");
    ok = ok && gb_replay(&g, gr);
    check(ok && gb_holds(g.d1, 1), "device IF on sample 2 of a flag array: set, the arm runs");
    gb_clear(&g);
    gb_flags(&g, 0, 0, 0);
    ok = ok && gb_replay(&g, gr);
    check(ok && gb_holds(g.d1, 0), "device IF: the caller rewrites sample 2 to 0 between replays, the arm does not run");
    gb_clear(&g);
    gb_flags(&g, 0, 0, 7);
    ok = ok && gb_replay(&g, gr);
    check(ok && gb_holds(g.d1, 1), "device IF: sample 2 rewritten to 7, the arm runs again (the test is read at each replay)");
    {   /* a conditional's test, its arm and the launch in it */
        struct eg_graph_description d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        check(ok && eg_graph_describe(c, gr, &d) == EG_OK && d.n_nodes == 3 && d.nodes[0].kind == EG_GNODE_COND && d.nodes[0].arm == EG_COND_IF && d.nodes[0].cell_index == 2 &&
                  d.nodes[1].kind == EG_GNODE_ARM && d.nodes[1].parent == 0 && d.nodes[2].kind == EG_GNODE_LAUNCH && d.nodes[2].parent == 1,
              "device description: a conditional's test (its kind and cell index), its arm and the launch inside it");
    }
    if (gr) eg_graph_free(c, gr);
    gr = NULL;
    GB_SECTION_END();

    gb_clear(&g);
    gb_flags(&g, 0, 0, 0);
    ok = eg_record_begin(c) == EG_OK && gb_cond(&g, EG_COND_IF, EG_COND_NEGATE, 0, g.pf, 2, NULL, 0, 0) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK &&
         eg_record_cond_end(c) == EG_OK && eg_record_end(c, NULL, &gr) == EG_OK && gb_replay(&g, gr);
    check(ok && gb_holds(g.d1, 1), "device negated IF: sample 2 is 0, the arm runs");
    gb_clear(&g);
    gb_flags(&g, 0, 0, 3);
    ok = ok && gb_replay(&g, gr);
    check(ok && gb_holds(g.d1, 0), "device negated IF: sample 2 is 3, the arm does not run");
    if (gr) eg_graph_free(c, gr);
    gr = NULL;
    GB_SECTION_END();

    /* a count against a baseline: equal skips the arm, different runs it; negated, the other way */
    for (int negate = 0; negate < 2; ++negate) {
        gb_clear(&g);
        gb_flags(&g, 5, 5, 0);
        ok = eg_record_begin(c) == EG_OK && gb_cond(&g, EG_COND_IF, negate ? EG_COND_NEGATE : 0, 0, g.pf, 0, g.pf, 1, 0) == EG_OK &&
             eg_launch(c, g.a, NULL) == EG_OK && eg_record_cond_end(c) == EG_OK && eg_record_end(c, NULL, &gr) == EG_OK && gb_replay(&g, gr);
        const int equal_runs = ok && gb_holds(g.d1, 1);
        gb_clear(&g);
        gb_flags(&g, 6, 5, 0);
        ok = ok && gb_replay(&g, gr);
        const int differ_runs = ok && gb_holds(g.d1, 1);
        check(ok && equal_runs == negate && differ_runs == !negate,
              negate ? "device negated count/baseline test: equal runs the arm, different skips it" : "device count/baseline test: equal skips the arm, different runs it");
        if (gr) eg_graph_free(c, gr);
        gr = NULL;
        GB_SECTION_END();
    }

    /* IF_ELSE: by the capability, refused by name without it */
    gb_clear(&g);
    gb_flags(&g, 0, 0, 1);
    if (eg_record_begin(c) == EG_OK && gb_cond(&g, EG_COND_IF_ELSE, 0, 0, g.pf, 2, NULL, 0, 0) == EG_NOT_WRITTEN && reason_has(c, "conditional arms")) {
        check(eg_record_end(c, NULL, &gr) == EG_OK && eg_graph_free(c, gr) == EG_OK, "device IF_ELSE refused NOT_WRITTEN by name: the driver has no conditional arms (skipped)");
        gr = NULL;
    } else {
        ok = eg_launch(c, g.a, NULL) == EG_OK && eg_record_cond_arm(c) == EG_OK && eg_launch(c, g.b, NULL) == EG_OK && eg_record_cond_end(c) == EG_OK &&
             eg_record_end(c, NULL, &gr) == EG_OK && gb_replay(&g, gr);
        check(ok && gb_holds(g.d1, 1) && gb_holds(g.d2, 0), "device IF_ELSE: sample 2 set, the first arm runs and the second does not");
        gb_clear(&g);
        gb_flags(&g, 0, 0, 0);
        ok = ok && gb_replay(&g, gr);
        check(ok && gb_holds(g.d1, 0) && gb_holds(g.d2, 1), "device IF_ELSE: sample 2 rewritten to 0, the second arm runs");
        if (gr) eg_graph_free(c, gr);
        gr = NULL;
    }

    GB_SECTION_END();

    /* WHILE: the test never changes, so only max_iters ends it; a test that is false runs nothing */
    gb_clear(&g);
    gb_flags(&g, 0, 0, 1);
    ok = eg_record_begin(c) == EG_OK && gb_cond(&g, EG_COND_WHILE, 0, 0, g.pf, 2, NULL, 0, 3) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK &&
         eg_record_cond_end(c) == EG_OK && eg_record_end(c, NULL, &gr) == EG_OK && gb_replay(&g, gr) && gb_replay(&g, gr);
    check(ok && gb_holds(g.d1, 1), "device WHILE max_iters 3 over a test that stays true: it stops at the cap without error and the body ran");
    gb_clear(&g);
    gb_flags(&g, 0, 0, 0);
    ok = ok && gb_replay(&g, gr);
    check(ok && gb_holds(g.d1, 0), "device WHILE with a false test runs no iteration");
    if (gr) eg_graph_free(c, gr);
    gr = NULL;
    GB_SECTION_END();

    /* refusals of a conditional (nothing is opened by them), then a fork inside an arm, a conditional inside a branch */
    gb_clear(&g);
    gb_flags(&g, 0, 0, 1);
    ok = eg_record_begin(c) == EG_OK &&
         refused(gb_cond(&g, EG_COND_IF, 0, 0, g.pf, 0, NULL, 0, 2), EG_BAD_REQUEST, c, "max_iters is for WHILE only") &&
         refused(gb_cond(&g, EG_COND_SWITCH, EG_COND_NEGATE, 2, g.pf, 0, NULL, 0, 0), EG_BAD_REQUEST, c, "NEGATE on a SWITCH") &&
         refused(gb_cond(&g, EG_COND_SWITCH, 0, 2, g.pf, 0, g.pf, 1, 0), EG_BAD_REQUEST, c, "SWITCH reads its arm from the cell alone") &&
         refused(gb_cond(&g, EG_COND_IF, 0, 0, g.pd, 0, NULL, 0, 0), EG_BAD_REQUEST, c, "int32 or uint32") &&
         refused(gb_cond(&g, EG_COND_IF, 0, 0, g.px, 0, NULL, 0, 0), EG_BAD_REQUEST, c, "int32 or uint32") &&
         refused(gb_cond(&g, EG_COND_IF, 0, 0, g.pf, 4, NULL, 0, 0), EG_BAD_REQUEST, c, "outside the plane") &&
         refused(gb_cond(&g, EG_COND_IF, 0, 0, g.pf, 0, g.pf, -1, 0), EG_BAD_REQUEST, c, "outside the plane") &&
         refused(eg_record_cond_arm(c), EG_BAD_REQUEST, c, "no conditional is open");
    check(ok, "device conditional refusals by name: cap off WHILE, NEGATE or a baseline on SWITCH, a double or oversized cell, an index outside it, an arm with none open");
    ok = ok && gb_cond(&g, EG_COND_IF, 0, 0, g.pf, 2, NULL, 0, 0) == EG_OK && eg_record_fork_begin(c) == EG_OK && refused(eg_record_cond_end(c), EG_BAD_REQUEST, c, "fork is still open") &&
         eg_launch(c, g.a, NULL) == EG_OK && eg_record_fork_branch(c) == EG_OK && eg_launch(c, g.b, NULL) == EG_OK &&
         refused(eg_record_end(c, NULL, &gr), EG_BAD_REQUEST, c, "is still open") && eg_record_fork_end(c) == EG_OK && eg_record_cond_end(c) == EG_OK &&
         eg_record_fork_begin(c) == EG_OK && eg_launch(c, g.d, NULL) == EG_OK && refused(eg_record_end(c, NULL, &gr), EG_BAD_REQUEST, c, "fork is still open") &&
         eg_record_fork_branch(c) == EG_OK && gb_cond(&g, EG_COND_IF, 0, 0, g.pf, 2, NULL, 0, 0) == EG_OK && refused(eg_record_fork_branch(c), EG_BAD_REQUEST, c, "conditional is still open") &&
         eg_launch(c, g.c, NULL) == EG_OK && eg_record_cond_end(c) == EG_OK;
    if (!ok) reason_has(c, "(the nested recording was refused)");
    check(ok, "device nesting: a fork inside a conditional arm and a conditional inside a fork branch recorded; the open ones refuse the end and the wrong close by name");
    if (c != NULL) {    /* the last fork's branch 1 reads p1 that branch 0 writes: a race refused at its end */
        check(ok && refused(eg_record_fork_end(c), EG_BAD_REQUEST, c, "race between node") && reason_has(c, "node ") && reason_has(c, "slot ") &&
                  eg_record_abort(c) == EG_OK,
              "device race: branches touching one plane with no wait are refused at fork_end, naming both nodes and slots; the fork stays open, as before the call");
        /* eg_record_abort from every state of a capture, each followed by a launch outside any recording and a recording that ends */
        check(refused(eg_record_abort(c), EG_BAD_REQUEST, c, "no open recording"), "device eg_record_abort with nothing open: refused BAD_REQUEST by name");
        eg_graph* ag = NULL;
        ok = eg_record_begin(c) == EG_OK && eg_record_fork_begin(c) == EG_OK && refused(eg_record_wait(c, 1, &g.p1), EG_BAD_REQUEST, c, "no earlier sibling") &&
             refused(eg_record_fork_branch(c), EG_BAD_REQUEST, c, "branch is empty") && refused(eg_record_fork_end(c), EG_BAD_REQUEST, c, "branch is empty") &&
             eg_record_abort(c) == EG_OK;
        ok = ok && eg_launch(c, g.a, NULL) == EG_OK && eg_sync(c) == EG_OK && eg_record_begin(c) == EG_OK && eg_launch(c, g.b, NULL) == EG_OK &&
             eg_record_end(c, NULL, &ag) == EG_OK && gb_replay(&g, ag) && eg_graph_free(c, ag) == EG_OK;
        if (!ok) reason_has(c, "(the abort of a fork with a refused wait failed)");
        check(ok, "device eg_record_abort of a fork whose branch holds only a refused wait: OK, then a launch outside a recording and a new recording replay");
        ok = eg_record_begin(c) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK && gb_cond(&g, EG_COND_IF, 0, 0, g.pf, 2, NULL, 0, 0) == EG_OK && eg_launch(c, g.b, NULL) == EG_OK &&
             eg_record_abort(c) == EG_OK && eg_record_begin(c) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK && eg_record_end(c, NULL, &ag) == EG_OK && gb_replay(&g, ag) &&
             eg_graph_free(c, ag) == EG_OK;
        if (!ok) reason_has(c, "(the abort inside an IF arm failed)");
        check(ok, "device eg_record_abort inside an open IF arm (a capture with a conditional woven in): OK, a new recording replays");
        ok = eg_record_begin(c) == EG_OK && gb_cond(&g, EG_COND_WHILE, 0, 0, g.pf, 2, NULL, 0, 4) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK && eg_record_abort(c) == EG_OK &&
             eg_record_begin(c) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK && eg_record_end(c, NULL, &ag) == EG_OK && gb_replay(&g, ag) && eg_graph_free(c, ag) == EG_OK;
        if (!ok) reason_has(c, "(the abort inside a WHILE body failed)");
        check(ok, "device eg_record_abort inside an open WHILE body: OK, a new recording replays");
        ok = eg_record_begin(c) == EG_OK && eg_record_abort(c) == EG_OK && eg_record_begin(c) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK && eg_record_end(c, NULL, &ag) == EG_OK &&
             eg_graph_free(c, ag) == EG_OK;
        check(ok, "device eg_record_abort of a recording of one launch and of an empty one: OK, the context records again");
        /* a refused eg_record_cond_end (an arm with no work) changes nothing: the arm takes its launch and the conditional closes */
        ok = eg_record_begin(c) == EG_OK && gb_cond(&g, EG_COND_IF, 0, 0, g.pf, 2, NULL, 0, 0) == EG_OK && refused(eg_record_cond_end(c), EG_BAD_REQUEST, c, "holds no node") &&
             eg_launch(c, g.a, NULL) == EG_OK && eg_record_cond_end(c) == EG_OK && eg_record_end(c, NULL, &ag) == EG_OK && eg_graph_free(c, ag) == EG_OK;
        if (!ok) reason_has(c, "(the refused empty-arm end failed)");
        check(ok, "device eg_record_cond_end over an empty arm: refused BAD_REQUEST by name with the recording as before; the arm takes a launch and the conditional closes");
        /* refused calls leave the shape as it was: the description equals that of the recording without them */
        eg_graph *ra = NULL, *rb = NULL;
        int n1 = 0, n2 = 0, e1 = 0, e2 = 0;
        char k1[32] = "", k2[32] = "";
        ok = eg_record_begin(c) == EG_OK && eg_record_fork_begin(c) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK && eg_record_wait(c, 1, &g.p2) == EG_BAD_REQUEST &&
             eg_record_cond_arm(c) == EG_BAD_REQUEST && eg_record_cond_end(c) == EG_BAD_REQUEST && eg_record_fork_branch(c) == EG_OK && eg_record_wait(c, 1, &g.p3) == EG_BAD_REQUEST &&
             eg_launch(c, g.b, NULL) == EG_OK && eg_record_fork_end(c) == EG_OK && eg_record_end(c, NULL, &ra) == EG_OK;
        ok = ok && eg_record_begin(c) == EG_OK && eg_record_fork_begin(c) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK && eg_record_fork_branch(c) == EG_OK && eg_launch(c, g.b, NULL) == EG_OK &&
             eg_record_fork_end(c) == EG_OK && eg_record_end(c, NULL, &rb) == EG_OK;
        ok = ok && gb_shape(c, ra, &n1, &e1, k1, sizeof(k1)) && gb_shape(c, rb, &n2, &e2, k2, sizeof(k2));
        check(ok && n1 == n2 && e1 == e2 && strcmp(k1, k2) == 0, "device refused wait, arm and conditional-end calls leave the shape as it was: the description equals that of the recording without them");
        if (ra) eg_graph_free(c, ra);
        if (rb) eg_graph_free(c, rb);
    }
    gb_free(&g);

    /* a plain graph whose plan is rebound outside the recording reads the new binding */
    if (!gb_make(&g, dev_lib)) return;
    c = g.ctx;
    gb_clear(&g);
    ok = eg_record_begin(c) == EG_OK && eg_launch(c, g.a, NULL) == EG_OK && eg_record_end(c, NULL, &gr) == EG_OK && gb_replay(&g, gr);
    check(ok && gb_holds(g.d1, 1), "device rebind: the plain graph first writes the plane it was recorded with");
    {
        const int32_t slot0[1] = { 0 };
        eg_plane* moved[1] = { g.p3 };
        gb_clear(&g);
        ok = ok && bind_planes(c, g.a, 1, slot0, moved) == EG_OK && gb_replay(&g, gr);
        const int wrote_new = gb_holds(g.d3, 1), left_old = gb_holds(g.d1, 0);
        if (!ok) reason_has(c, "(the rebound replay was refused)");
        else if (!wrote_new || !left_old) printf("      rebind: new plane written %d, old plane left %d\n", wrote_new, left_old);
        check(ok && wrote_new && left_old, "device rebind: after eg_bind the next replay writes the new plane and leaves the old one (never stale)");
    }
    if (gr) eg_graph_free(c, gr);
    gb_free(&g);
}

/* ---- streams and events ---------------------------------------------------------------------------------------------- */

#define SN 4096 /* doubles of one stream row's plane */

static volatile int gate_open;

/* Holds the stream it is queued on until the test opens the gate: work behind it cannot run. */
static void CUDART_CB wait_for_gate(void* flag) {
    const struct timespec nap = { 0, 100000 };
    while (!*(volatile int*)flag) nanosleep(&nap, NULL);
}

/* The raw stream the calling thread has in scope (eg_ctx_info reports it). */
static int64_t stream_in_scope(eg_ctx* ctx) {
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    return eg_ctx_info(ctx, &info) == EG_OK ? info.stream : -1;
}

/* A device plane of SN doubles: its memory, its tensor and the plane. */
struct splane {
    double* data;
    struct tensor t;
    eg_plane* plane;
};

static int splane_make(eg_ctx* ctx, struct splane* p, const double* values) {
    if (cudaMalloc((void**)&p->data, SN * sizeof(double)) != cudaSuccess) return 0;
    if (values != NULL) cudaMemcpy(p->data, values, SN * sizeof(double), cudaMemcpyHostToDevice);
    else cudaMemset(p->data, 0, SN * sizeof(double));
    cudaDeviceSynchronize(); /* the default stream does not order against the queues of eg_stream_new: settle the fill first */
    p->plane = wrap(ctx, &p->t, p->data, 1, SN, 0, 1, 0);
    return p->plane != NULL;
}

static void splane_free(eg_ctx* ctx, struct splane* p) {
    if (p->plane) eg_plane_free(ctx, p->plane);
    if (p->data) cudaFree(p->data);
}

/* Reads a plane through the default stream, which never waits for the queues of eg_stream_new. */
static int splane_equals(const struct splane* p, const double* want) {
    static double got[SN];
    return cudaMemcpy(got, p->data, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess && memcmp(got, want, sizeof(got)) == 0;
}

struct stream_thread {
    eg_ctx* ctx;
    uint64_t handle;
    eg_plane *src, *dst;
    pthread_barrier_t* step;
    int blocks_its_stream; /* queue the gate on the stream in scope before the copy */
    int ok;
};

/* Set a stream, wait for the other thread to set its own, then copy: the interleaving of one set-and-launch pair per thread. */
static void* use_then_copy(void* arg) {
    struct stream_thread* t = (struct stream_thread*)arg;
    const int64_t raw = eg_stream_use(t->ctx, t->handle) == EG_OK ? stream_in_scope(t->ctx) : -1;
    t->ok = raw > 0 && (!t->blocks_its_stream || cudaLaunchHostFunc((cudaStream_t)raw, wait_for_gate, (void*)&gate_open) == cudaSuccess);
    pthread_barrier_wait(t->step);
    t->ok = t->ok && eg_copy(t->ctx, t->src, t->dst) == EG_OK;
    pthread_barrier_wait(t->step);
    return NULL;
}

/* A SEGMENTED group whose branch is a team stage is refused at load on a device context too. */
static void segmented_team_branch_row(eg_ctx* ctx, const char* host_lib) {
    eg_unit *k1 = NULL, *sweep = NULL, *out = NULL;
    const int members = load(ctx, host_lib, "dgs__k1", 0x78, &k1) == EG_OK && load(ctx, host_lib, "dgs__sweep", 0x79, &sweep) == EG_OK;
    eg_unit* deps[2] = { k1, sweep };
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = "badbranch__k0";
    memset(ref.digest, 0xA2, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.path = host_lib, d.unit = &ref, d.deps = deps, d.n_deps = 2;
    check(members && refused(eg_unit_load(ctx, &d, &out), EG_NOT_WRITTEN, ctx, "the branch 'badbranch__k0' of dispatch group 'dgs' is a team stage") && out == NULL,
          "eg_unit_load of a SEGMENTED group with a team-stage branch on a device context refused NOT_WRITTEN");
    eg_unit_free(ctx, k1), eg_unit_free(ctx, sweep);
}

/* A copy launched with the driver's default stream in scope, or with nothing in scope (@p stream 0), stands in that queue, behind
 * what the caller put there: the queue CuPy and PyTorch read a result on. */
static void driver_default_stream_row(eg_ctx* ctx, uint64_t stream, const char* what) {
    double init[SN], zero[SN];
    for (int i = 0; i < SN; ++i) init[i] = 3.0 + 0.25 * i, zero[i] = 0.0;
    struct splane a = { 0 }, b = { 0 };
    cudaStream_t reader = NULL; /* non-blocking: it does not wait for the legacy stream */
    static double got[SN];
    int ok = splane_make(ctx, &a, init) && splane_make(ctx, &b, NULL) && cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking) == cudaSuccess &&
             eg_stream_use(ctx, stream) == EG_OK && stream_in_scope(ctx) == (int64_t)(intptr_t)cudaStreamLegacy;
    gate_open = 0;
    ok = ok && cudaLaunchHostFunc(cudaStreamLegacy, wait_for_gate, (void*)&gate_open) == cudaSuccess && eg_copy(ctx, a.plane, b.plane) == EG_OK;
    const int held = ok && cudaMemcpyAsync(got, b.data, sizeof(got), cudaMemcpyDeviceToHost, reader) == cudaSuccess &&
                     cudaStreamSynchronize(reader) == cudaSuccess && memcmp(got, zero, sizeof(got)) == 0;
    gate_open = 1;
    ok = ok && cudaStreamSynchronize(cudaStreamLegacy) == cudaSuccess && splane_equals(&b, init) && eg_stream_use(ctx, 0) == EG_OK;
    check(ok && held, what);
    splane_free(ctx, &a);
    splane_free(ctx, &b);
    if (reader) cudaStreamDestroy(reader);
}

/* ---- a caller's stream capture beside the door's work on the driver's default stream -------------------------------- */

/* What every entry of the rows below works on: small planes, a plan with a companion, a plan with a count, a runner, a
 * recorded copy, a transform, a product, an event. */
struct capture_env {
    eg_ctx* ctx;
    struct splane a, b;
    eg_plan *keyed, *prefix;
    struct dcount run;
    eg_plane *one, *keep, *kept, *count, *keys, *order, *starts, *wave, *bins, *mat, *product;
    eg_graph* graph;
    eg_fft* fft;
    eg_gemm* gemm;
    eg_event* event;
    eg_host_node* step;
    eg_plane *sums, *x;
    uint64_t stream;
    eg_unit* units[3];
    struct tensor t[20];
    void* data[20];
    eg_plane* planes[20];
    int made;
};

/* A device plane of @p n elements of the given type over new memory, zeroed. */
static eg_plane* env_plane(struct capture_env* v, int64_t rows, int64_t n, uint8_t code, uint8_t bits) {
    void** data = &v->data[v->made];
    if (cudaMalloc(data, (size_t)(rows * n) * bits / 8) != cudaSuccess || cudaMemset(*data, 0, (size_t)(rows * n) * bits / 8) != cudaSuccess) return NULL;
    const int at = v->made++;
    return v->planes[at] = wrap_device_rows(v->ctx, &v->t[at], *data, rows, n, code, bits);
}

static eg_status plane_of_bytes(eg_ctx* ctx, int64_t bytes, eg_plane** out) {
    struct eg_plane_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = EG_MEM_DEVICE;
    d.device = EG_DEVICE_DEFAULT;
    d.ndim = 1;
    d.dtype_code = kDLUInt;
    d.dtype_bits = 8;
    d.shape = &bytes;
    *out = NULL;
    return eg_plane_new(ctx, &d, out);
}

static eg_status real_fft(eg_ctx* ctx, eg_fft** out) {
    const int64_t shape = 16;
    const int32_t axis = 0;
    struct eg_fft_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = EG_FFT_R2C;
    d.dtype_bits = 64;
    d.ndim = d.n_axes = 1;
    d.shape = &shape;
    d.axes = &axis;
    return eg_fft_new(ctx, &d, out);
}

static int32_t env_step(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    (void)user, (void)n, (void)planes;
    return 0;
}

static int env_make(eg_ctx* ctx, const char* dev_lib, struct capture_env* v) {
    memset(v, 0, sizeof(*v));
    v->ctx = ctx;
    double init[SN];
    for (int i = 0; i < SN; ++i) init[i] = 1.0 + i;
    int ok = splane_make(ctx, &v->a, init) && splane_make(ctx, &v->b, NULL) && load(ctx, dev_lib, "dkeyed", 0xD3, &v->units[0]) == EG_OK &&
             load(ctx, dev_lib, "dprefix", 0xD6, &v->units[1]) == EG_OK && load(ctx, dev_lib, "dcount1", 0xD9, &v->units[2]) == EG_OK;
    eg_plane* sums = env_plane(v, 1, 3, kDLFloat, 64);
    eg_plane* x = env_plane(v, 1, 12, kDLFloat, 64);
    eg_plane* live = env_plane(v, 1, 1, kDLUInt, 32);
    const int32_t keyed_slots[2] = { 0, 2 }, prefix_slots[3] = { 0, 1, 2 };
    eg_plane *keyed_planes[2] = { sums, x }, *prefix_planes[3] = { env_plane(v, 1, 12, kDLFloat, 64), x, live };
    ok = ok && plan_n(ctx, v->units[0], EG_STRUCTURE_DEVICE, 12, 0, NULL, NULL, &v->keyed) == EG_OK && bind_planes(ctx, v->keyed, 2, keyed_slots, keyed_planes) == EG_OK &&
         plan_n(ctx, v->units[1], EG_STRUCTURE_DEVICE, 12, 0, NULL, NULL, &v->prefix) == EG_OK && bind_planes(ctx, v->prefix, 3, prefix_slots, prefix_planes) == EG_OK &&
         dcount_new(ctx, v->units[2], 0, 0, &v->run) == EG_OK;
    for (int i = 0; i < DN; ++i) v->run.limit[i] = 3.0;
    ok = ok && cudaMemset(v->run.dk, 0, sizeof(v->run.k)) == cudaSuccess && cudaMemset(v->run.dm, 0, sizeof(v->run.mask)) == cudaSuccess &&
         cudaMemcpy(v->run.dl, v->run.limit, sizeof(v->run.limit), cudaMemcpyHostToDevice) == cudaSuccess;
    v->sums = sums, v->x = x;
    struct eg_host_node_desc hd;
    memset(&hd, 0, sizeof(hd));
    hd.struct_size = sizeof(hd), hd.name = "step", hd.fn = env_step;
    ok = ok && eg_host_node_new(ctx, &hd, &v->step) == EG_OK;
    v->one = env_plane(v, 1, 1, kDLFloat, 64);
    v->keep = env_plane(v, 1, 16, kDLBool, 8);
    v->kept = env_plane(v, 1, 16, kDLInt, 32);
    v->count = env_plane(v, 1, 1, kDLUInt, 32);
    v->keys = env_plane(v, 1, 16, kDLInt, 32);
    v->order = env_plane(v, 1, 16, kDLInt, 32);
    v->starts = env_plane(v, 1, 5, kDLInt, 32);
    v->wave = env_plane(v, 1, 16, kDLFloat, 64);
    v->bins = env_plane(v, 9, 2, kDLFloat, 64);
    v->mat = env_plane(v, 2, 2, kDLFloat, 64);
    v->product = env_plane(v, 2, 2, kDLFloat, 64);
    struct eg_gemm_desc g;
    memset(&g, 0, sizeof(g));
    g.struct_size = sizeof(g);
    g.dtype_bits = 64;
    g.a_rows = g.a_cols = g.b_rows = g.b_cols = g.c_rows = g.c_cols = 2;
    if (!ok) reason_has(ctx, "(the plans of the open-capture rows)");
    return ok && v->mat && real_fft(ctx, &v->fft) == EG_OK && eg_gemm_new(ctx, &g, &v->gemm) == EG_OK && eg_event_new(ctx, &v->event) == EG_OK &&
           eg_record_begin(ctx) == EG_OK && eg_copy(ctx, v->a.plane, v->b.plane) == EG_OK && eg_record_end(ctx, NULL, &v->graph) == EG_OK && eg_sync(ctx) == EG_OK;
}

static void env_free(struct capture_env* v) {
    eg_graph_free(v->ctx, v->graph);
    eg_host_node_free(v->ctx, v->step);
    eg_event_free(v->ctx, v->event);
    eg_gemm_free(v->ctx, v->gemm);
    eg_fft_free(v->ctx, v->fft);
    dcount_free(v->ctx, &v->run);
    eg_plan_free(v->ctx, v->keyed), eg_plan_free(v->ctx, v->prefix);
    for (int i = 0; i < 3; ++i) eg_unit_free(v->ctx, v->units[i]);
    for (int i = 0; i < v->made; ++i) eg_plane_free(v->ctx, v->planes[i]), cudaFree(v->data[i]);
    splane_free(v->ctx, &v->a);
    splane_free(v->ctx, &v->b);
}

static eg_status on_launch(struct capture_env* v) { return eg_launch(v->ctx, v->keyed, NULL); }
static eg_status on_launch_block(struct capture_env* v) { return eg_launch_block(v->ctx, v->keyed, 64, NULL); }
static eg_status on_clear(struct capture_env* v) {
    const int32_t slot = 0;
    return eg_clear(v->ctx, v->keyed, 1, &slot);
}
static eg_status on_set_count(struct capture_env* v) { return eg_set_count(v->ctx, v->prefix, 3); }
static eg_status on_copy(struct capture_env* v) { return eg_copy(v->ctx, v->a.plane, v->b.plane); }
static eg_status on_reduce(struct capture_env* v) {
    struct eg_reduce_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.in = v->a.plane, d.out = v->one, d.op = EG_REDUCE_MAX;
    return eg_reduce(v->ctx, &d);
}
static eg_status on_scan(struct capture_env* v) {
    struct eg_scan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.in = v->a.plane, d.out = v->b.plane;
    return eg_scan(v->ctx, &d);
}
static eg_status on_compact(struct capture_env* v) {
    struct eg_compact_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.keep = v->keep, d.kept = v->kept, d.count = v->count;
    return eg_compact(v->ctx, &d);
}
static eg_status on_order(struct capture_env* v) {
    struct eg_order_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.keys = v->keys, d.order = v->order, d.starts = v->starts, d.bound = 4;
    return eg_order_by_key(v->ctx, &d);
}
static eg_status on_reorder(struct capture_env* v) {
    struct eg_reorder_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 1, d.planes = &v->kept, d.order = v->order;
    return eg_reorder(v->ctx, &d);
}
static eg_status on_fft(struct capture_env* v) { return eg_fft_run(v->ctx, v->fft, v->wave, v->bins); }
static eg_status on_gemm(struct capture_env* v) { return eg_gemm_run(v->ctx, v->gemm, v->mat, v->mat, v->product); }
static eg_status on_run(struct capture_env* v) {
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    return eg_run(v->ctx, v->run.runner, &rep);
}
static eg_status on_runner_reset(struct capture_env* v) { return eg_runner_reset(v->ctx, v->run.runner); }
/* the target of a compensated sum, whose companion the bind zeroes */
static eg_status on_bind(struct capture_env* v) {
    const int32_t slots[2] = { 0, 2 };
    eg_plane* planes[2] = { v->sums, v->x };
    return bind_planes(v->ctx, v->keyed, 2, slots, planes);
}
static eg_status on_host_call(struct capture_env* v) {
    const uint32_t access = EG_ACCESS_READ;
    return eg_host_call(v->ctx, v->step, 1, &v->x, &access);
}
static eg_status on_graph(struct capture_env* v) { return eg_graph_launch(v->ctx, v->graph); }
static eg_status on_event_record(struct capture_env* v) { return eg_event_record(v->ctx, v->event); }
static eg_status on_event_wait(struct capture_env* v) { return eg_event_wait(v->ctx, v->event); }
static eg_status on_sync(struct capture_env* v) { return eg_sync(v->ctx); }
static eg_status on_stream_sync(struct capture_env* v) { return eg_stream_sync(v->ctx, 0); }
static eg_status on_stream_free(struct capture_env* v) {
    if (v->stream == 0 && eg_stream_new(v->ctx, NULL, &v->stream) != EG_OK) return EG_FAULT;
    const eg_status s = eg_stream_free(v->ctx, v->stream);
    if (s == EG_OK) v->stream = 0;
    return s;
}
static eg_status on_plane_new(struct capture_env* v) {
    eg_plane* p = NULL;
    const eg_status s = plane_of_bytes(v->ctx, 64, &p);
    eg_plane_free(v->ctx, p);
    return s;
}
static eg_status on_record(struct capture_env* v) {
    const eg_status s = eg_record_begin(v->ctx);
    if (s == EG_OK) eg_record_abort(v->ctx);
    return s;
}

/* A capture as a framework opens one: a stream, the driver's default (global) mode, one fill recorded. */
struct caller_capture {
    cudaStream_t stream;
};

static int capture_open(struct caller_capture* c, unsigned flags) {
    static void* filled = NULL; /* kept for the program: freeing it would wait for the whole device */
    return (filled != NULL || cudaMalloc(&filled, 64) == cudaSuccess) && cudaStreamCreateWithFlags(&c->stream, flags) == cudaSuccess &&
           cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeGlobal) == cudaSuccess && cudaMemsetAsync(filled, 0, 64, c->stream) == cudaSuccess;
}

/* Ends the capture; true when the caller has the graph it recorded, its one fill and nothing else. */
static int capture_whole(struct caller_capture* c) {
    cudaGraph_t graph = NULL;
    size_t nodes = 0;
    const int ok = cudaStreamEndCapture(c->stream, &graph) == cudaSuccess && cudaGraphGetNodes(graph, NULL, &nodes) == cudaSuccess && nodes == 1;
    if (graph) cudaGraphDestroy(graph);
    (void)cudaGetLastError();
    cudaStreamDestroy(c->stream);
    return ok;
}

#define BLOCKED "a CUDA stream capture is open and the driver's default stream"

/* The bytes of the current device's stream-ordered pool in use. */
static uint64_t pool_used(void) {
    enum cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed; /* asked in the global mode, the driver ends an open capture */
    cudaMemPool_t pool = NULL;
    uint64_t used = 0;
    int device = 0;
    cudaThreadExchangeStreamCaptureMode(&mode);
    const int ok = cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess && cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess;
    cudaThreadExchangeStreamCaptureMode(&mode);
    return ok ? used : UINT64_MAX;
}

struct capture_thread {
    struct capture_env* v;
    eg_status status;
    int named;
};

static void* copy_beside_capture(void* arg) {
    struct capture_thread* t = (struct capture_thread*)arg;
    t->status = on_copy(t->v);
    t->named = t->status == EG_BAD_REQUEST && reason_has(t->v->ctx, BLOCKED);
    return NULL;
}

/* Every entry that queues on the default stream or waits for it, while a caller captures a blocking stream. */
static void open_capture_entries(eg_ctx* ctx, const char* dev_lib) {
    static const struct {
        const char* name;
        eg_status (*call)(struct capture_env*);
    } entries[] = { { "eg_launch", on_launch }, { "eg_launch_block", on_launch_block }, { "eg_clear", on_clear }, { "eg_set_count", on_set_count },
                    { "eg_copy", on_copy }, { "eg_reduce", on_reduce }, { "eg_scan", on_scan }, { "eg_compact", on_compact }, { "eg_order_by_key", on_order },
                    { "eg_reorder", on_reorder }, { "eg_fft_run", on_fft }, { "eg_gemm_run", on_gemm }, { "eg_run", on_run }, { "eg_graph_launch", on_graph },
                    { "eg_event_record", on_event_record }, { "eg_event_wait", on_event_wait }, { "eg_runner_reset", on_runner_reset }, { "eg_bind", on_bind }, { "eg_host_call", on_host_call }, { "eg_sync", on_sync }, { "eg_stream_sync", on_stream_sync },
                    { "eg_stream_free", on_stream_free }, { "eg_plane_new", on_plane_new }, { "eg_record_begin", on_record } };
    struct capture_env v;
    const int made = env_make(ctx, dev_lib, &v);
    check(made, "the planes, plans, runner, graph, transform, product and event of the open-capture rows are made");
    for (size_t i = 0; made && i < sizeof(entries) / sizeof(entries[0]); ++i) {
        char what[240];
        const int runs = entries[i].call(&v) == EG_OK && eg_sync(ctx) == EG_OK;
        struct caller_capture c;
        const int open = capture_open(&c, cudaStreamDefault);
        const int named = refused(entries[i].call(&v), EG_BAD_REQUEST, ctx, BLOCKED);
        const int whole = capture_whole(&c);
        const int again = entries[i].call(&v) == EG_OK && eg_sync(ctx) == EG_OK;
        if (!(runs && open && named && whole && again)) printf("      runs %d, open %d, named %d, capture whole %d, runs again %d\n", runs, open, named, whole, again);
        snprintf(what, sizeof(what), "%s beside a caller's capture of a blocking stream: BAD_REQUEST naming the capture, which ends with what it recorded; the call runs before and after", entries[i].name);
        check(runs && open && named && whole && again, what);
    }
    {
        struct caller_capture c;
        struct capture_thread t = { &v, EG_OK, 0 };
        pthread_t other;
        const int open = capture_open(&c, cudaStreamDefault) && pthread_create(&other, NULL, copy_beside_capture, &t) == 0;
        if (open) pthread_join(other, NULL);
        const int whole = capture_whole(&c);
        check(open && t.named && whole, "eg_copy on another thread than the caller's capture: BAD_REQUEST naming it, and the capture ends with what it recorded");
    }
    env_free(&v);
}

static void* ask_beside_capture(void* arg) {
    struct capture_thread* t = (struct capture_thread*)arg;
    int32_t blocked = -1;
    t->status = eg_stream_blocked(t->v->ctx, &blocked);
    t->named = blocked;
    return NULL;
}

/* What eg_stream_blocked answers with a capture open or not, for the stream in scope; asking never ends the capture. */
static void open_capture_question(eg_ctx* ctx) {
    static const struct {
        int scope; /* 0: the context's own stream; 1: a library stream; 2: the captured stream itself */
        unsigned flags;
        int32_t answer;
        const char* what;
    } rows[] = { { 0, cudaStreamDefault, EG_STREAM_BLOCKED, "the driver's default stream in scope, a blocking stream captured: EG_STREAM_BLOCKED" },
                 { 0, cudaStreamNonBlocking, EG_STREAM_FREE, "the driver's default stream in scope, a non-blocking stream captured: EG_STREAM_FREE" },
                 { 1, cudaStreamDefault, EG_STREAM_BESIDE_CAPTURE, "a library stream in scope, a blocking stream captured: EG_STREAM_BESIDE_CAPTURE" },
                 { 1, cudaStreamNonBlocking, EG_STREAM_FREE, "a library stream in scope, a non-blocking stream captured: EG_STREAM_FREE" },
                 { 2, cudaStreamDefault, EG_STREAM_CAPTURED, "the captured blocking stream in scope: EG_STREAM_CAPTURED" },
                 { 2, cudaStreamNonBlocking, EG_STREAM_CAPTURED, "the captured non-blocking stream in scope: EG_STREAM_CAPTURED" } };
    char what[240];
    uint64_t library = 0;
    int32_t before = -1, after = -1;
    check(eg_stream_use(ctx, 0) == EG_OK && eg_stream_blocked(ctx, NULL) == EG_BAD_REQUEST && reason_has(ctx, "eg_stream_blocked: blocked is NULL"),
          "eg_stream_blocked without a place for the answer: BAD_REQUEST by name");
    const int made = eg_stream_new(ctx, NULL, &library) == EG_OK;
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        struct caller_capture c;
        int32_t blocked = -1;
        int ok = made && capture_open(&c, rows[i].flags);
        if (rows[i].scope == 1) ok = eg_stream_use(ctx, library) == EG_OK && ok;
        if (rows[i].scope == 2) ok = eg_stream_use(ctx, (uint64_t)(uintptr_t)c.stream) == EG_OK && ok;
        ok = eg_stream_blocked(ctx, &blocked) == EG_OK && ok;
        ok = eg_stream_use(ctx, 0) == EG_OK && ok;
        const int whole = capture_whole(&c);
        if (!(ok && blocked == rows[i].answer && whole)) printf("      ok %d, answer %d, capture whole %d\n", ok, blocked, whole);
        snprintf(what, sizeof(what), "eg_stream_blocked with %s, and the capture ends with what it recorded", rows[i].what);
        check(ok && blocked == rows[i].answer && whole, what);
    }
    {
        struct capture_env v = { .ctx = ctx };
        struct capture_thread t = { &v, EG_FAULT, -1 };
        struct caller_capture c;
        pthread_t other;
        int ok = eg_stream_blocked(ctx, &before) == EG_OK && capture_open(&c, cudaStreamDefault) && pthread_create(&other, NULL, ask_beside_capture, &t) == 0;
        if (ok) pthread_join(other, NULL);
        const int whole = capture_whole(&c);
        ok = eg_stream_blocked(ctx, &after) == EG_OK && ok;
        check(ok && whole && before == EG_STREAM_FREE && t.status == EG_OK && t.named == EG_STREAM_BLOCKED && after == EG_STREAM_FREE,
              "eg_stream_blocked on another thread than the capture's: EG_STREAM_BLOCKED while it is open, EG_STREAM_FREE before and after");
    }
    {
        int32_t recording = -1;
        const int ok = eg_record_begin(ctx) == EG_OK && eg_stream_blocked(ctx, &recording) == EG_OK && eg_record_abort(ctx) == EG_OK;
        check(ok && recording == EG_STREAM_FREE, "eg_stream_blocked in a recording of the door: EG_STREAM_FREE");
    }
    check(eg_stream_free(ctx, library) == EG_OK, "the library stream of the eg_stream_blocked rows is freed");
}

/* Every entry that queues, with a stream of its own in scope: under a caller's capture, and beside one that blocks the driver's default stream. */
static void open_capture_scopes(eg_ctx* ctx, const char* dev_lib) {
    static const struct {
        const char* name;
        eg_status (*call)(struct capture_env*);
    } entries[] = { { "eg_launch", on_launch }, { "eg_launch_block", on_launch_block }, { "eg_clear", on_clear }, { "eg_set_count", on_set_count }, { "eg_copy", on_copy },
                    { "eg_reduce", on_reduce }, { "eg_scan", on_scan }, { "eg_compact", on_compact }, { "eg_order_by_key", on_order }, { "eg_reorder", on_reorder },
                    { "eg_fft_run", on_fft }, { "eg_gemm_run", on_gemm }, { "eg_run", on_run }, { "eg_graph_launch", on_graph }, { "eg_event_record", on_event_record },
                    { "eg_event_wait", on_event_wait }, { "eg_runner_reset", on_runner_reset }, { "eg_bind", on_bind }, { "eg_host_call", on_host_call }, { "eg_sync", on_sync } };
    static const struct { int beside; unsigned flags; const char* what; } scopes[] = {
        { 0, cudaStreamDefault, "with the captured blocking stream in scope" },
        { 0, cudaStreamNonBlocking, "with the captured non-blocking stream in scope" },
        { 1, cudaStreamDefault, "with a library stream in scope beside a capture of a blocking stream" } };
    struct capture_env v;
    uint64_t library = 0;
    const int made = env_make(ctx, dev_lib, &v) && eg_stream_new(ctx, NULL, &library) == EG_OK;
    for (size_t k = 0; made && k < sizeof(scopes) / sizeof(scopes[0]); ++k)
        for (size_t i = 0; i < sizeof(entries) / sizeof(entries[0]); ++i) {
            char what[280], sentence[200];
            struct caller_capture c;
            int ok = entries[i].call(&v) == EG_OK && eg_sync(ctx) == EG_OK && capture_open(&c, scopes[k].flags);
            ok = eg_stream_use(ctx, scopes[k].beside ? library : (uint64_t)(uintptr_t)c.stream) == EG_OK && ok;
            snprintf(sentence, sizeof(sentence), "%s: the stream in scope is being captured (or a capture blocks the queue it orders with), and work queued now would end that capture or run outside it", entries[i].name);
            const int named = refused(entries[i].call(&v), EG_BAD_REQUEST, ctx, sentence);
            ok = eg_stream_use(ctx, 0) == EG_OK && ok;
            const int whole = capture_whole(&c);
            const int again = entries[i].call(&v) == EG_OK && eg_sync(ctx) == EG_OK;
            if (!(ok && named && whole && again)) printf("      ok %d, named %d, capture whole %d, runs again %d\n", ok, named, whole, again);
            snprintf(what, sizeof(what), "%s %s: BAD_REQUEST naming the call, and the capture ends with what it recorded", entries[i].name, scopes[k].what);
            check(ok && named && whole && again, what);
        }
    {
        struct caller_capture c;
        int ok = made && capture_open(&c, cudaStreamNonBlocking) && eg_stream_use(ctx, (uint64_t)(uintptr_t)c.stream) == EG_OK;
        const int named = refused(eg_record_begin(ctx), EG_BAD_REQUEST, ctx, "while a CUDA stream capture is recording the stream in scope");
        if (!named) (void)eg_record_abort(ctx);
        ok = eg_stream_use(ctx, 0) == EG_OK && ok;
        check(ok && named && capture_whole(&c), "eg_record_begin with the captured stream in scope: BAD_REQUEST naming it, and the capture ends with what it recorded");
    }
    for (int k = 0; k < 2; ++k) {
        struct caller_capture c;
        int ok = made && capture_open(&c, k == 0 ? cudaStreamDefault : cudaStreamNonBlocking) && eg_stream_use(ctx, (uint64_t)(uintptr_t)c.stream) == EG_OK && eg_stream_use(ctx, 0) == EG_OK;
        const int named = refused(eg_stream_sync(ctx, (uint64_t)(uintptr_t)c.stream), EG_BAD_REQUEST, ctx, "eg_stream_sync: the stream is being captured, and a wait for it would end that capture");
        check(ok && named && capture_whole(&c), k == 0 ? "eg_stream_sync of a captured blocking stream: BAD_REQUEST by name, and the capture ends with what it recorded"
                                                      : "eg_stream_sync of a captured non-blocking stream: BAD_REQUEST by name, and the capture ends with what it recorded");
    }
    eg_stream_free(ctx, library);
    env_free(&v);
}

/* The same entries beside a capture of a non-blocking stream, which the default stream does not order with: each runs. */
static void open_capture_other_kind(eg_ctx* ctx, const char* dev_lib) {
    static const struct {
        const char* name;
        eg_status (*call)(struct capture_env*);
    } entries[] = { { "eg_launch", on_launch }, { "eg_reduce", on_reduce }, { "eg_scan", on_scan }, { "eg_compact", on_compact }, { "eg_order_by_key", on_order },
                    { "eg_gemm_run", on_gemm }, { "eg_fft_run", on_fft }, { "eg_run", on_run }, { "eg_graph_launch", on_graph }, { "eg_sync", on_sync },
                    { "eg_stream_sync", on_stream_sync }, { "eg_stream_free", on_stream_free }, { "eg_plane_new", on_plane_new }, { "eg_record_begin", on_record } };
    struct capture_env v;
    const int made = env_make(ctx, dev_lib, &v);
    for (size_t i = 0; made && i < sizeof(entries) / sizeof(entries[0]); ++i) {
        char what[240];
        struct caller_capture c;
        const int open = capture_open(&c, cudaStreamNonBlocking);
        const eg_status s = entries[i].call(&v);
        const int whole = capture_whole(&c);
        if (!(open && s == EG_OK && whole)) printf("      open %d, status %d, capture whole %d\n", open, (int)s, whole);
        snprintf(what, sizeof(what), "%s beside a caller's capture of a non-blocking stream: it runs, and the capture ends with what it recorded", entries[i].name);
        check(open && s == EG_OK && whole, what);
    }
    env_free(&v);
}

/* What makes a thing and queues nothing, beside a caller's capture of a blocking stream: it is made and the capture lives. */
static void open_capture_makers(eg_ctx* ctx, const char* dev_lib) {
    struct caller_capture c;
    eg_plane* pinned = NULL;
    const int64_t n = 64;
    struct eg_plane_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_MEM_PINNED, d.ndim = 1, d.dtype_code = kDLFloat, d.dtype_bits = 64, d.shape = &n;
    int ok = capture_open(&c, cudaStreamDefault) && eg_plane_new(ctx, &d, &pinned) == EG_OK;
    int whole = capture_whole(&c);
    check(ok && whole, "a page-locked plane made beside a caller's capture: the capture ends with what it recorded");
    ok = capture_open(&c, cudaStreamDefault) && eg_plane_free(ctx, pinned) == EG_OK;
    whole = capture_whole(&c);
    check(ok && whole, "a page-locked plane freed beside a caller's capture: the capture ends with what it recorded");
    eg_unit* unit = NULL;
    ok = capture_open(&c, cudaStreamDefault) && load(ctx, dev_lib, "dkeyed", 0xD3, &unit) == EG_OK && eg_unit_free(ctx, unit) == EG_OK;
    whole = capture_whole(&c);
    check(ok && whole, "a unit loaded and freed beside a caller's capture: the capture ends with what it recorded");
    eg_status s = EG_FAULT;
    ok = capture_open(&c, cudaStreamDefault);
    eg_ctx* other = context(EG_CTX_DEVICE, 0, &s);
    ok = ok && s == EG_OK && eg_ctx_free(other) == EG_OK;
    whole = capture_whole(&c);
    check(ok && whole, "a device context made and freed beside a caller's capture: the capture ends with what it recorded");
}

/* The working memory of a scan is made at the first scan on a stream and grows with a longer one. */
static void open_capture_working_memory(eg_ctx* ctx) {
    enum { LONG = 1 << 20 };
    double init[SN], want[SN];
    for (int i = 0; i < SN; ++i) init[i] = 1.0 + i, want[i] = init[i] + (i > 0 ? want[i - 1] : 0.0);
    struct splane a = { 0 }, b = { 0 };
    struct tensor ti, to;
    void *in = NULL, *out = NULL;
    uint64_t stream = 0;
    struct caller_capture c;
    int ok = splane_make(ctx, &a, init) && splane_make(ctx, &b, NULL) && cudaMalloc(&in, LONG * sizeof(double)) == cudaSuccess &&
             cudaMalloc(&out, LONG * sizeof(double)) == cudaSuccess && cudaMemset(in, 0, LONG * sizeof(double)) == cudaSuccess;
    eg_plane *pi = wrap(ctx, &ti, in, 1, LONG, 0, 1, 0), *po = wrap(ctx, &to, out, 1, LONG, 0, 1, 0);
    struct eg_scan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.in = a.plane, d.out = b.plane;
    ok = ok && pi && po && eg_stream_new(ctx, NULL, &stream) == EG_OK && eg_stream_use(ctx, stream) == EG_OK && capture_open(&c, cudaStreamNonBlocking);
    int ran = eg_scan(ctx, &d) == EG_OK;
    int whole = capture_whole(&c);
    ok = ok && eg_stream_sync(ctx, stream) == EG_OK;
    check(ok && ran && whole && splane_equals(&b, want), "the first scan on a library stream beside a caller's capture of a non-blocking stream: right values, and the capture ends with what it recorded");
    d.in = pi, d.out = po;
    ok = ok && capture_open(&c, cudaStreamNonBlocking);
    ran = eg_scan(ctx, &d) == EG_OK;
    whole = capture_whole(&c);
    check(ok && ran && whole, "a longer scan on that stream, which needs more working memory, beside the capture: it runs, and the capture ends with what it recorded");
    ok = ok && capture_open(&c, cudaStreamDefault) && eg_stream_use(ctx, (uint64_t)(uintptr_t)c.stream) == EG_OK;
    d.in = a.plane, d.out = b.plane;
    ran = refused(eg_scan(ctx, &d), EG_BAD_REQUEST, ctx, "eg_scan: the stream in scope is being captured");
    ok = eg_stream_use(ctx, 0) == EG_OK && ok;
    whole = capture_whole(&c);
    check(ok && ran && whole, "the first scan on the captured stream itself: BAD_REQUEST naming the capture, which ends with what it recorded");
    ok = eg_stream_free(ctx, stream) == EG_OK && eg_plane_free(ctx, pi) == EG_OK && eg_plane_free(ctx, po) == EG_OK && cudaFree(in) == cudaSuccess && cudaFree(out) == cudaSuccess;
    check(ok, "the library stream, whose working memory grew, is freed");
    splane_free(ctx, &a);
    splane_free(ctx, &b);
}

/* A host plane whose release asks whether the replay that writes it has run. */
struct late_plane {
    struct tensor t;
    double value[4];
    int released, written;
};

static void late_release(struct DLManagedTensorVersioned* tensor) {
    struct late_plane* p = (struct late_plane*)tensor->manager_ctx;
    p->released += 1;
    p->written = p->value[0] == 5.0;
}

/* A graph with a host step, replayed on @p stream behind the closed gate and with its planes held by it alone. */
static eg_graph* graph_behind_gate(eg_ctx* ctx, uint64_t stream, struct late_plane* src, struct late_plane* dst) {
    memset(src, 0, sizeof(*src)), memset(dst, 0, sizeof(*dst));
    src->value[0] = 5.0;
    eg_plane *ps = wrap(ctx, &src->t, src->value, 1, 4, 0, 0, 0), *pd = wrap(ctx, &dst->t, dst->value, 1, 4, 0, 0, 0);
    dst->t.managed.manager_ctx = dst, dst->t.managed.deleter = late_release;
    eg_graph* graph = NULL;
    const int ok = ps && pd && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, ps, pd) == EG_OK && eg_record_end(ctx, NULL, &graph) == EG_OK &&
                   eg_plane_free(ctx, ps) == EG_OK && eg_plane_free(ctx, pd) == EG_OK && eg_stream_use(ctx, stream) == EG_OK;
    gate_open = 0;
    return ok && cudaLaunchHostFunc((cudaStream_t)stream_in_scope(ctx), wait_for_gate, (void*)&gate_open) == cudaSuccess && eg_graph_launch(ctx, graph) == EG_OK ? graph : NULL;
}

static void* open_gate_soon(void* arg) {
    nanosleep(&(struct timespec){ 0, 100000000 }, NULL);
    gate_open = 1;
    return arg;
}

/* A graph freed while its replay is still queued: what its host steps hold goes after they ran. */
static void queued_replay_outlives_graph(eg_ctx* ctx) {
    static const char* const what[3] = {
        "a graph with a host step freed beside a caller's capture, its replay still queued: the step's planes are released after it ran, and the capture ends with what it recorded",
        "a context closed beside a caller's capture with such a replay queued: the same",
        "a graph with a host step replayed on a library stream and freed with another stream in scope: the step's planes are released after it ran" };
    for (int k = 0; k < 3; ++k) {
        eg_status s = EG_OK;
        eg_ctx* mine = k == 1 ? context(EG_CTX_DEVICE, 0, &s) : ctx;
        struct late_plane src, dst;
        struct caller_capture c;
        pthread_t opener;
        uint64_t stream = 0;
        int ok = s == EG_OK && (k != 2 || eg_stream_new(ctx, NULL, &stream) == EG_OK);
        eg_graph* graph = ok ? graph_behind_gate(mine, stream, &src, &dst) : NULL;
        ok = graph != NULL && eg_stream_use(mine, 0) == EG_OK && (k == 2 || capture_open(&c, cudaStreamDefault)) && dst.released == 0;
        const int started = pthread_create(&opener, NULL, open_gate_soon, NULL) == 0;
        ok = (k == 1 ? eg_ctx_free(mine) : eg_graph_free(mine, graph)) == EG_OK && ok;
        const int whole = k == 2 || capture_whole(&c);
        if (started) pthread_join(opener, NULL);
        gate_open = 1;
        ok = eg_sync(ctx) == EG_OK && ok;
        if (!(ok && whole && dst.released == 1 && dst.written)) printf("      ok %d, capture whole %d, released %d, after the step %d\n", ok, whole, dst.released, dst.written);
        check(ok && whole && dst.released == 1 && dst.written, what[k]);
        if (stream) eg_stream_free(ctx, stream);
    }
}

/* A context closed with everything it made still live gives its memory back, with a capture open or not. */
static void context_closed_with_all_live(eg_ctx* ctx, const char* dev_lib) {
    enum { BIG = 32 << 20 };
    for (int k = 0; k < 2; ++k) {
        struct capture_env v;
        struct caller_capture c;
        eg_status s = EG_OK;
        eg_plane* big = NULL;
        const uint64_t before = eg_sync(ctx) == EG_OK ? pool_used() : 0;
        eg_ctx* other = context(EG_CTX_DEVICE, 0, &s);
        int ok = s == EG_OK && env_make(other, dev_lib, &v) && on_scan(&v) == EG_OK && on_gemm(&v) == EG_OK && plane_of_bytes(other, BIG, &big) == EG_OK && eg_sync(other) == EG_OK;
        ok = ok && pool_used() >= before + BIG && (k == 0 || capture_open(&c, cudaStreamDefault));
        ok = eg_ctx_free(other) == EG_OK && ok;
        const int whole = k == 0 || capture_whole(&c);
        ok = ok && on_plane_new(&(struct capture_env){ .ctx = ctx }) == EG_OK && eg_sync(ctx) == EG_OK;
        const uint64_t after = pool_used();
        if (!(ok && whole && after == before)) printf("      ok %d, capture whole %d, pool %llu -> %llu\n", ok, whole, (unsigned long long)before, (unsigned long long)after);
        check(ok && whole && after == before,
              k == 0 ? "a context closed with its planes, plans, runner, graph, scan memory and product handle live: all its device memory is back"
                     : "such a context closed beside a caller's capture: the capture ends with what it recorded, and all its device memory is back after the next call");
        for (int i = 0; i < v.made; ++i) cudaFree(v.data[i]);
        cudaFree(v.a.data), cudaFree(v.b.data);
        cudaFree(v.run.dk), cudaFree(v.run.dm), cudaFree(v.run.dl);
    }
}

struct two_loops {
    eg_ctx* ctx;
    int ok;
};

static void* planes_in_a_loop(void* arg) {
    struct two_loops* t = (struct two_loops*)arg;
    t->ok = 1;
    for (int i = 0; i < 4000; ++i) {
        eg_plane* p = NULL;
        t->ok = plane_of_bytes(t->ctx, 256, &p) == EG_OK && eg_plane_free(t->ctx, p) == EG_OK && t->ok;
    }
    return NULL;
}

/* One thread makes and frees planes while another makes and frees streams on the same context. */
static void planes_beside_streams(eg_ctx* ctx) {
    enum { LIVE = 24 };
    struct two_loops t = { ctx, 0 };
    pthread_t other;
    const uint64_t before = eg_sync(ctx) == EG_OK ? pool_used() : 0;
    int ok = pthread_create(&other, NULL, planes_in_a_loop, &t) == 0;
    for (int r = 0; ok && r < 40; ++r) {
        uint64_t streams[LIVE];
        for (int i = 0; i < LIVE; ++i) ok = eg_stream_new(ctx, NULL, &streams[i]) == EG_OK && ok;
        for (int i = 0; i < LIVE; ++i) ok = eg_stream_free(ctx, streams[i]) == EG_OK && ok;
    }
    pthread_join(other, NULL);
    check(ok && t.ok && eg_sync(ctx) == EG_OK && pool_used() == before, "planes made and freed by one thread while another makes and frees streams on the context: every call answers and the memory is back");
}

/* Frees asked on two devices while a blocking stream of one of them is captured. */
static void held_frees_of_two_devices(void) {
    enum { BIG = 32 << 20 };
    eg_status s[2] = { EG_FAULT, EG_FAULT };
    eg_ctx* ctx[2];
    eg_plane* big[2] = { NULL, NULL };
    uint64_t before[2], held, after[2];
    struct caller_capture c;
    int ok = 1;
    for (int i = 0; i < 2; ++i) {
        ctx[i] = context(EG_CTX_DEVICE, i, &s[i]);
        ok = ok && s[i] == EG_OK && cudaSetDevice(i) == cudaSuccess && eg_sync(ctx[i]) == EG_OK;
        before[i] = pool_used();
        ok = ok && plane_of_bytes(ctx[i], BIG, &big[i]) == EG_OK && eg_sync(ctx[i]) == EG_OK;
    }
    cudaStream_t zero = NULL;
    void* filled = NULL;
    ok = ok && cudaSetDevice(0) == cudaSuccess && cudaMalloc(&filled, 64) == cudaSuccess && cudaStreamCreate(&zero) == cudaSuccess &&
         cudaStreamBeginCapture(zero, cudaStreamCaptureModeGlobal) == cudaSuccess && cudaMemsetAsync(filled, 0, 64, zero) == cudaSuccess;
    c.stream = zero;
    for (int i = 0; i < 2; ++i) ok = eg_plane_free(ctx[i], big[i]) == EG_OK && ok;
    ok = eg_sync(ctx[1]) == EG_OK && ok; /* the other device's default stream takes work */
    held = pool_used();
    ok = cudaSetDevice(1) == cudaSuccess && ok;
    after[1] = pool_used();
    ok = cudaSetDevice(0) == cudaSuccess && ok;
    const int whole = capture_whole(&c);
    ok = eg_sync(ctx[1]) == EG_OK && ok; /* a call on device 1 runs the free held for device 0 */
    ok = cudaStreamSynchronize(cudaStreamLegacy) == cudaSuccess && ok;
    after[0] = pool_used();
    check(ok && whole && held == before[0] + BIG && after[0] == before[0] && after[1] == before[1],
          "two devices: a free on the device whose blocking stream is captured is held, one on the other device is done, and a later call on that one gives the held memory back");
    for (int i = 0; i < 2; ++i) eg_ctx_free(ctx[i]);
    cudaFree(filled);
}

/* What a caller may drop while its capture is open: nothing is refused, the capture lives, the memory comes back after it. */
static void open_capture_frees(eg_ctx* ctx, const char* dev_lib) {
    enum { BIG = 32 << 20 };
    static const struct {
        unsigned flags;
        const char* name;
    } kinds[2] = { { cudaStreamDefault, "a blocking" }, { cudaStreamNonBlocking, "a non-blocking" } };
    char what[240];
    for (int k = 0; k < 2; ++k) {
        eg_unit* keyed = NULL;
        eg_plan* plan = NULL;
        eg_plane* big = NULL;
        eg_fft* fft = NULL;
        eg_graph* graph = NULL;
        struct splane a = { 0 }, b = { 0 };
        const uint64_t before = eg_sync(ctx) == EG_OK ? pool_used() : 0;
        int ok = splane_make(ctx, &a, NULL) && splane_make(ctx, &b, NULL) && load(ctx, dev_lib, "dkeyed", 0xD3, &keyed) == EG_OK &&
                 plan_n(ctx, keyed, EG_STRUCTURE_DEVICE, 12, 0, NULL, NULL, &plan) == EG_OK && plane_of_bytes(ctx, BIG, &big) == EG_OK && real_fft(ctx, &fft) == EG_OK &&
                 eg_record_begin(ctx) == EG_OK && eg_copy(ctx, a.plane, b.plane) == EG_OK && eg_record_end(ctx, NULL, &graph) == EG_OK && eg_sync(ctx) == EG_OK;
        const uint64_t held = pool_used();
        struct caller_capture c;
        ok = ok && held >= before + BIG && capture_open(&c, kinds[k].flags);
        ok = ok && eg_plane_free(ctx, big) == EG_OK && eg_plan_free(ctx, plan) == EG_OK && eg_unit_free(ctx, keyed) == EG_OK && eg_fft_free(ctx, fft) == EG_OK &&
             eg_graph_free(ctx, graph) == EG_OK;
        /* beside a blocking capture the default stream takes no work: the memory is still in use; beside the other it comes back at once */
        int waits = pool_used() == held;
        for (int i = 0; k == 1 && !(waits = pool_used() == before) && i < 20000; ++i) nanosleep(&(struct timespec){ 0, 100000 }, NULL);
        const int whole = capture_whole(&c);
        ok = ok && eg_copy(ctx, a.plane, b.plane) == EG_OK && eg_sync(ctx) == EG_OK;
        const uint64_t after = pool_used();
        if (!(ok && waits && whole && after == before)) printf("      ok %d, waits %d, capture whole %d, pool %llu -> %llu -> %llu\n", ok, waits, whole, (unsigned long long)before, (unsigned long long)held, (unsigned long long)after);
        snprintf(what, sizeof(what), "a plane, a plan, a unit, a transform and a graph freed beside a caller's capture of %s stream: the capture ends with what it recorded and the memory is back after the next call that queues work", kinds[k].name);
        check(ok && waits && whole && after == before, what);
        splane_free(ctx, &a);
        splane_free(ctx, &b);
    }
    {   /* the context goes while its frees are held: another context runs them */
        eg_status s = EG_OK;
        eg_plane* big = NULL;
        const uint64_t before = eg_sync(ctx) == EG_OK ? pool_used() : 0;
        eg_ctx* other = context(EG_CTX_DEVICE, 0, &s);
        int ok = s == EG_OK && plane_of_bytes(other, BIG, &big) == EG_OK && eg_sync(other) == EG_OK;
        struct caller_capture c;
        ok = ok && capture_open(&c, cudaStreamDefault) && eg_plane_free(other, big) == EG_OK && eg_ctx_free(other) == EG_OK;
        const int waits = pool_used() == before + BIG;
        const int whole = capture_whole(&c);
        ok = ok && on_plane_new(&(struct capture_env){ .ctx = ctx }) == EG_OK && eg_sync(ctx) == EG_OK;
        check(ok && waits && whole && pool_used() == before,
              "a context closed beside an open capture with a free held: the capture ends with what it recorded, and the next call of another context gives the memory back");
    }
    {   /* a held free still comes after the work queued on the library stream the plane was made on */
        uint64_t stream = 0;
        eg_plane* big = NULL;
        const uint64_t before = eg_sync(ctx) == EG_OK ? pool_used() : 0;
        int ok = eg_stream_new(ctx, NULL, &stream) == EG_OK && eg_stream_use(ctx, stream) == EG_OK && plane_of_bytes(ctx, BIG, &big) == EG_OK;
        const int64_t raw = stream_in_scope(ctx);
        gate_open = 0;
        ok = ok && cudaLaunchHostFunc((cudaStream_t)raw, wait_for_gate, (void*)&gate_open) == cudaSuccess && eg_stream_use(ctx, 0) == EG_OK;
        struct caller_capture c;
        ok = ok && capture_open(&c, cudaStreamDefault) && eg_plane_free(ctx, big) == EG_OK;
        const int whole = capture_whole(&c);
        eg_event* e = NULL;
        ok = ok && eg_event_new(ctx, &e) == EG_OK && eg_event_record(ctx, e) == EG_OK; /* queues: the held free goes ahead of it */
        const int behind = cudaStreamQuery(cudaStreamLegacy) == cudaErrorNotReady;
        gate_open = 1;
        ok = ok && eg_sync(ctx) == EG_OK && eg_stream_free(ctx, stream) == EG_OK && eg_event_free(ctx, e) == EG_OK;
        check(ok && whole && behind && pool_used() == before, "a held free of a plane made on a library stream waits for the work queued on that stream before the free was asked");
    }
}

enum { HOLD_ROUNDS = 25, HOLD_PLANES = 40 };

struct hold_thread {
    eg_ctx* ctx;
    pthread_barrier_t* step;
    int ok;
};

/* Make planes, free them while the main thread's capture is open, then queue work at the same moment as the other thread. */
static void* free_beside_capture(void* arg) {
    struct hold_thread* t = (struct hold_thread*)arg;
    t->ok = 1;
    for (int r = 0; r < HOLD_ROUNDS; ++r) {
        eg_plane* p[HOLD_PLANES];
        for (int i = 0; i < HOLD_PLANES; ++i) t->ok = plane_of_bytes(t->ctx, 1 << 16, &p[i]) == EG_OK && t->ok;
        pthread_barrier_wait(t->step); /* the main thread opens its capture */
        pthread_barrier_wait(t->step);
        for (int i = 0; i < HOLD_PLANES; ++i) t->ok = eg_plane_free(t->ctx, p[i]) == EG_OK && t->ok;
        pthread_barrier_wait(t->step); /* the main thread ends it */
        pthread_barrier_wait(t->step);
        t->ok = eg_stream_sync(t->ctx, 0) == EG_OK && t->ok; /* both threads run the held frees */
        pthread_barrier_wait(t->step); /* the main thread reads the pool */
        pthread_barrier_wait(t->step);
    }
    return NULL;
}

static void held_frees_of_two_threads(eg_ctx* ctx) {
    eg_status s = EG_OK;
    eg_ctx* other = context(EG_CTX_DEVICE, 0, &s); /* a context of its own per thread: the two share no lock but the held list's */
    const uint64_t before = eg_sync(ctx) == EG_OK ? pool_used() : 0;
    pthread_barrier_t step;
    pthread_t threads[2];
    struct hold_thread t[2] = { { ctx, &step, 0 }, { other, &step, 0 } };
    int ok = s == EG_OK && pthread_barrier_init(&step, NULL, 3) == 0;
    ok = ok && pthread_create(&threads[0], NULL, free_beside_capture, &t[0]) == 0 && pthread_create(&threads[1], NULL, free_beside_capture, &t[1]) == 0;
    int whole = 1, waits = 1, back = 1;
    for (int r = 0; ok && r < HOLD_ROUNDS; ++r) {
        struct caller_capture c;
        pthread_barrier_wait(&step);
        const uint64_t made = pool_used();
        whole = capture_open(&c, cudaStreamDefault) && whole;
        pthread_barrier_wait(&step);
        pthread_barrier_wait(&step);
        waits = made >= before + 2 * HOLD_PLANES * ((uint64_t)1 << 16) && pool_used() == made && waits;
        whole = capture_whole(&c) && whole;
        pthread_barrier_wait(&step);
        pthread_barrier_wait(&step);
        back = eg_sync(ctx) == EG_OK && eg_sync(other) == EG_OK && pool_used() == before && back;
        pthread_barrier_wait(&step);
    }
    if (ok) pthread_join(threads[0], NULL), pthread_join(threads[1], NULL);
    if (!(ok && whole && waits && back && t[0].ok && t[1].ok)) printf("      ok %d, captures whole %d, waits %d, back %d, threads %d %d\n", ok, whole, waits, back, t[0].ok, t[1].ok);
    check(ok && whole && waits && back && t[0].ok && t[1].ok,
          "two threads free 40 planes each beside a third's capture and then queue work together, 25 times: every capture is whole and all the memory comes back once");
    pthread_barrier_destroy(&step);
    eg_ctx_free(other);
}

struct freed_stream_thread {
    eg_ctx* ctx;
    uint64_t handle;
    eg_plane *src, *dst;
    pthread_barrier_t* step;
    int64_t before, after;
    int ok;
};

static void* scope_outlives_stream(void* arg) {
    struct freed_stream_thread* t = (struct freed_stream_thread*)arg;
    t->ok = eg_stream_use(t->ctx, t->handle) == EG_OK;
    t->before = stream_in_scope(t->ctx);
    pthread_barrier_wait(t->step); /* the other thread frees the stream */
    pthread_barrier_wait(t->step);
    t->after = stream_in_scope(t->ctx);
    t->ok = eg_copy(t->ctx, t->src, t->dst) == EG_OK && eg_sync(t->ctx) == EG_OK && t->ok;
    return NULL;
}

static void stream_freed_by_another_thread(eg_ctx* ctx) {
    double init[SN];
    for (int i = 0; i < SN; ++i) init[i] = 9.0 - 0.5 * i;
    struct splane a = { 0 }, b = { 0 };
    pthread_barrier_t step;
    pthread_t other;
    struct freed_stream_thread t = { .ctx = ctx, .step = &step };
    int ok = eg_stream_use(ctx, 0) == EG_OK && splane_make(ctx, &a, init) && splane_make(ctx, &b, NULL) && eg_stream_new(ctx, NULL, &t.handle) == EG_OK &&
             pthread_barrier_init(&step, NULL, 2) == 0;
    const int64_t own = stream_in_scope(ctx);
    t.src = a.plane, t.dst = b.plane;
    ok = ok && pthread_create(&other, NULL, scope_outlives_stream, &t) == 0;
    if (ok) {
        pthread_barrier_wait(&step);
        ok = eg_stream_free(ctx, t.handle) == EG_OK;
        pthread_barrier_wait(&step);
        pthread_join(other, NULL);
    }
    check(ok && t.ok && t.before != own && t.after == own && splane_equals(&b, init),
          "a library stream freed by one thread while another has it in scope: that thread has the context's own stream in scope, and its next copy runs there");
    pthread_barrier_destroy(&step);
    splane_free(ctx, &a);
    splane_free(ctx, &b);
}

/* eg_stream_new / eg_stream_use / eg_stream_free / eg_stream_sync and eg_sync on a device context. */
static void device_streams(eg_ctx* ctx, eg_ctx* host) {
    uint64_t ha = 0, hb = 0;
    int ok = eg_stream_new(ctx, NULL, &ha) == EG_OK && eg_stream_new(ctx, "cuda:0", &hb) == EG_OK && ha != hb && ha != 0 && (ha >> 63) != 0 &&
             (hb >> 63) != 0;
    uint64_t hc = 0;
    ok = ok && eg_stream_new(ctx, "", &hc) == EG_OK && eg_stream_free(ctx, hc) == EG_OK && eg_stream_new(ctx, "0", &hc) == EG_OK;
    check(ok, "eg_stream_new: NULL, \"\", \"0\" and \"cuda:0\" name the context's device and give distinct handles marked by bit 63");
    check(refused(eg_stream_new(ctx, NULL, NULL), EG_BAD_REQUEST, ctx, "stream is NULL") &&
              refused(eg_stream_new(ctx, "tpu:0", &hc), EG_BAD_REQUEST, ctx, "names no device") &&
              refused(eg_stream_new(ctx, "cuda:99", &hc), EG_BAD_REQUEST, ctx, "names no device"),
          "eg_stream_new refuses a NULL out, a text of another backend and a device the driver does not see, BAD_REQUEST by name");
    {
        uint64_t unused = 0;
        check(refused(eg_stream_new(host, NULL, &unused), EG_BAD_REQUEST, host, "host-only context: it has one queue") &&
                  refused(eg_stream_free(host, 1), EG_BAD_REQUEST, host, "host-only context: it has one queue") &&
                  refused(eg_stream_sync(host, 1), EG_BAD_REQUEST, host, "host-only context: it has one queue"),
              "the three stream calls refuse a host-only context BAD_REQUEST (host-only context: it has one queue)");
    }
    const uint64_t dead = hc;
    ok = eg_stream_free(ctx, hc) == EG_OK && refused(eg_stream_free(ctx, dead), EG_BAD_REQUEST, ctx, "already freed") &&
         refused(eg_stream_use(ctx, dead), EG_BAD_REQUEST, ctx, "already freed") &&
         refused(eg_stream_sync(ctx, dead), EG_BAD_REQUEST, ctx, "already freed") &&
         refused(eg_stream_free(ctx, 12345), EG_BAD_REQUEST, ctx, "not made by eg_stream_new") &&
         refused(eg_stream_sync(ctx, 12345), EG_BAD_REQUEST, ctx, "neither a handle of eg_stream_new");
    check(ok, "eg_stream_free ends a handle's life: freed twice, used, synced and a handle never made are refused BAD_REQUEST by name");
    {   /* a handle names a stream of the context that made it, however many streams another context has made */
        eg_status s = EG_OK;
        eg_ctx* other = context(EG_CTX_DEVICE, 0, &s);
        uint64_t mine = 0, theirs = 0;
        ok = s == EG_OK && eg_stream_new(ctx, NULL, &mine) == EG_OK && eg_stream_new(other, NULL, &theirs) == EG_OK && mine != theirs &&
             refused(eg_stream_use(other, mine), EG_BAD_REQUEST, other, "not made by eg_stream_new on this context") &&
             refused(eg_stream_free(other, mine), EG_BAD_REQUEST, other, "not made by eg_stream_new on this context") &&
             refused(eg_stream_use(ctx, theirs), EG_BAD_REQUEST, ctx, "not made by eg_stream_new on this context") &&
             eg_stream_free(ctx, mine) == EG_OK && eg_stream_free(other, theirs) == EG_OK;
        check(ok, "two contexts' library streams have distinct handles, and each context refuses the other's handle by name");
        eg_ctx_free(other);
    }
    {   /* eg_stream_sync waits for that stream only; eg_sync waits for every stream of the context */
        cudaStream_t own = NULL;
        void *big_a = NULL, *big_b = NULL;
        const size_t big = (size_t)128 << 20;
        ok = eg_stream_use(ctx, 0) == EG_OK && cudaMalloc(&big_a, big) == cudaSuccess && cudaMalloc(&big_b, big) == cudaSuccess;
        own = (cudaStream_t)stream_in_scope(ctx);
        for (int k = 0; ok && k < 40; ++k) ok = cudaMemcpyAsync(big_b, big_a, big, cudaMemcpyDeviceToDevice, own) == cudaSuccess;
        ok = ok && cudaStreamQuery(own) == cudaErrorNotReady && eg_stream_use(ctx, ha) == EG_OK;
        const cudaStream_t made = (cudaStream_t)stream_in_scope(ctx);
        ok = ok && made != own && eg_stream_sync(ctx, ha) == EG_OK && cudaStreamQuery(made) == cudaSuccess;
        const int others_untouched = ok && cudaStreamQuery(own) == cudaErrorNotReady; /* the context's own stream is still busy */
        for (int k = 0; ok && k < 40; ++k) ok = cudaMemcpyAsync(big_b, big_a, big, cudaMemcpyDeviceToDevice, made) == cudaSuccess;
        ok = ok && eg_sync(ctx) == EG_OK && cudaStreamQuery(own) == cudaSuccess && cudaStreamQuery(made) == cudaSuccess;
        check(ok && others_untouched,
              "eg_stream_sync of a library stream returns while another stream still runs; eg_sync then waits for the own stream and every library stream");
        cudaFree(big_a);
        cudaFree(big_b);
    }
    {   /* a library stream in scope when it is freed: the context's own stream is in scope again, and planes made on it stay valid */
        const int64_t own = (eg_stream_use(ctx, 0) == EG_OK) ? stream_in_scope(ctx) : -1;
        double init[SN];
        for (int i = 0; i < SN; ++i) init[i] = 0.5 * i - 7.0;
        struct splane a = { 0 }, b = { 0 };
        ok = eg_stream_use(ctx, hb) == EG_OK && stream_in_scope(ctx) != own && splane_make(ctx, &a, init) && splane_make(ctx, &b, NULL) &&
             eg_copy(ctx, a.plane, b.plane) == EG_OK && eg_stream_free(ctx, hb) == EG_OK && stream_in_scope(ctx) == own &&
             eg_sync(ctx) == EG_OK && splane_equals(&b, init);
        check(ok, "freeing the library stream in scope puts the context's own stream back in scope, after the copy queued on it");
        splane_free(ctx, &a);
        splane_free(ctx, &b);
    }
    {   /* the stream in scope is a fact of the calling thread: two threads set one each, then both copy; every copy lands on its own stream */
        uint64_t sa = 0, sb = 0;
        double va[SN], vb[SN], zero[SN];
        for (int i = 0; i < SN; ++i) va[i] = 1.0 + i, vb[i] = -3.0 - 2.0 * i, zero[i] = 0.0;
        struct splane src_a = { 0 }, dst_a = { 0 }, src_b = { 0 }, dst_b = { 0 };
        pthread_barrier_t step;
        ok = eg_stream_use(ctx, 0) == EG_OK && eg_stream_new(ctx, NULL, &sa) == EG_OK && eg_stream_new(ctx, NULL, &sb) == EG_OK &&
             splane_make(ctx, &src_a, va) && splane_make(ctx, &dst_a, NULL) && splane_make(ctx, &src_b, vb) && splane_make(ctx, &dst_b, NULL) &&
             pthread_barrier_init(&step, NULL, 2) == 0;
        gate_open = 0;
        struct stream_thread ta = { ctx, sa, src_a.plane, dst_a.plane, &step, 1, 0 }, tb = { ctx, sb, src_b.plane, dst_b.plane, &step, 0, 0 };
        pthread_t a, b;
        ok = ok && pthread_create(&a, NULL, use_then_copy, &ta) == 0;
        ok = ok && pthread_create(&b, NULL, use_then_copy, &tb) == 0;
        if (ok) pthread_join(a, NULL), pthread_join(b, NULL);
        ok = ok && ta.ok && tb.ok && eg_stream_sync(ctx, sb) == EG_OK && splane_equals(&dst_b, vb);
        const int a_waits_behind_its_gate = ok && splane_equals(&dst_a, zero); /* A's copy is queued behind the gate on A's stream, not on B's */
        gate_open = 1;
        ok = ok && eg_stream_sync(ctx, sa) == EG_OK && splane_equals(&dst_a, va);
        check(ok && a_waits_behind_its_gate,
              "two threads, two library streams, one door: each thread's copy runs on its own stream (B's finishes while A's gate holds A's stream; A's then equals its source)");
        pthread_barrier_destroy(&step);
        splane_free(ctx, &src_a);
        splane_free(ctx, &dst_a);
        splane_free(ctx, &src_b);
        splane_free(ctx, &dst_b);
        ok = eg_stream_free(ctx, sa) == EG_OK && eg_stream_free(ctx, sb) == EG_OK;
        check(ok, "both library streams of the two-thread row are freed");
    }
    {   /* inside a recording the stream calls are refused by name */
        uint64_t spare = 0;
        eg_graph* g = NULL;
        struct splane a = { 0 }, b = { 0 };
        ok = eg_stream_new(ctx, NULL, &spare) == EG_OK && splane_make(ctx, &a, NULL) && splane_make(ctx, &b, NULL) && eg_record_begin(ctx) == EG_OK;
        uint64_t other = 0;
        const int refusals = ok && refused(eg_stream_new(ctx, NULL, &other), EG_BAD_REQUEST, ctx, "while recording") &&
                             refused(eg_stream_use(ctx, spare), EG_BAD_REQUEST, ctx, "while recording") &&
                             refused(eg_stream_free(ctx, spare), EG_BAD_REQUEST, ctx, "while recording") &&
                             refused(eg_stream_sync(ctx, spare), EG_BAD_REQUEST, ctx, "while recording");
        ok = ok && eg_copy(ctx, a.plane, b.plane) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
        check(ok && refusals, "eg_stream_new, eg_stream_use, eg_stream_free and eg_stream_sync inside a recording are refused BAD_REQUEST (while recording)");
        if (g) eg_graph_free(ctx, g);
        ok = eg_stream_free(ctx, spare) == EG_OK;
        splane_free(ctx, &a);
        splane_free(ctx, &b);
    }
}

/* eg_event_new / record / wait / elapsed / free on a device context. */
static void device_events(eg_ctx* ctx, eg_ctx* host) {
    eg_event *e0 = NULL, *e1 = NULL;
    int ok = eg_stream_use(ctx, 0) == EG_OK && eg_event_new(ctx, &e0) == EG_OK && eg_event_new(ctx, &e1) == EG_OK && e0 != e1;
    double ms = 0.0;
    check(ok && refused(eg_event_new(ctx, NULL), EG_BAD_REQUEST, ctx, "out is NULL") &&
              refused(eg_event_wait(ctx, e0), EG_BAD_REQUEST, ctx, "never recorded") &&
              refused(eg_event_elapsed(ctx, e0, e1, &ms), EG_BAD_REQUEST, ctx, "never recorded"),
          "a device event never recorded is refused by name: wait and elapsed say \"never recorded\"");
    {   /* the milliseconds between two marks of one stream equal the CUDA runtime's own timing of the same span */
        cudaStream_t s = NULL;
        cudaEvent_t r0, r1;
        void *big_a = NULL, *big_b = NULL;
        const size_t big = (size_t)128 << 20;
        ok = eg_stream_use(ctx, 0) == EG_OK && (s = (cudaStream_t)stream_in_scope(ctx)) != NULL && cudaMalloc(&big_a, big) == cudaSuccess &&
             cudaMalloc(&big_b, big) == cudaSuccess && cudaEventCreate(&r0) == cudaSuccess && cudaEventCreate(&r1) == cudaSuccess;
        ok = ok && eg_event_record(ctx, e0) == EG_OK && cudaEventRecord(r0, s) == cudaSuccess;
        for (int k = 0; ok && k < 40; ++k) ok = cudaMemcpyAsync(big_b, big_a, big, cudaMemcpyDeviceToDevice, s) == cudaSuccess;
        ok = ok && cudaEventRecord(r1, s) == cudaSuccess && eg_event_record(ctx, e1) == EG_OK;
        float reference = 0.0f;
        double forward = 0.0, backward = 0.0;
        ok = ok && eg_event_elapsed(ctx, e0, e1, &forward) == EG_OK && eg_event_elapsed(ctx, e1, e0, &backward) == EG_OK &&
             cudaEventSynchronize(r1) == cudaSuccess && cudaEventElapsedTime(&reference, r0, r1) == cudaSuccess;
        check(ok && reference > 5.0f && fabs(forward - reference) < 0.05 * reference && backward == -forward,
              "eg_event_elapsed of two marks around 40 copies equals the CUDA runtime's timing of the same span (5%), and is negative when the marks are swapped");
        cudaEventDestroy(r0);
        cudaEventDestroy(r1);
        cudaFree(big_a);
        cudaFree(big_b);
    }
    {   /* a stream that waits on an event sees what the recording stream wrote before it: 50 rounds, no host wait between */
        uint64_t sa = 0, sb = 0;
        struct splane src = { 0 }, mid = { 0 }, out = { 0 };
        double pattern[SN];
        ok = eg_stream_new(ctx, NULL, &sa) == EG_OK && eg_stream_new(ctx, NULL, &sb) == EG_OK;
        for (int i = 0; i < SN; ++i) pattern[i] = 0.0;
        ok = ok && splane_make(ctx, &src, pattern) && splane_make(ctx, &mid, NULL) && splane_make(ctx, &out, NULL);
        void* big_a = NULL;
        void* big_b = NULL;
        const size_t big = (size_t)64 << 20;
        ok = ok && cudaMalloc(&big_a, big) == cudaSuccess && cudaMalloc(&big_b, big) == cudaSuccess;
        int rounds_ok = 0;
        for (int round = 0; ok && round < 50; ++round) {
            for (int i = 0; i < SN; ++i) pattern[i] = round * 1000.0 + i;
            ok = cudaMemcpy(src.data, pattern, sizeof(pattern), cudaMemcpyHostToDevice) == cudaSuccess && eg_stream_use(ctx, sa) == EG_OK;
            cudaStream_t raw_a = (cudaStream_t)stream_in_scope(ctx);
            for (int k = 0; ok && k < 4; ++k) ok = cudaMemcpyAsync(big_b, big_a, big, cudaMemcpyDeviceToDevice, raw_a) == cudaSuccess; /* delay A's write */
            ok = ok && eg_copy(ctx, src.plane, mid.plane) == EG_OK && eg_event_record(ctx, e0) == EG_OK && eg_stream_use(ctx, sb) == EG_OK &&
                 eg_event_wait(ctx, e0) == EG_OK && eg_copy(ctx, mid.plane, out.plane) == EG_OK && eg_stream_sync(ctx, sb) == EG_OK;
            rounds_ok += ok && splane_equals(&out, pattern);
        }
        check(ok && rounds_ok == 50, "a stream that waits on an event recorded after another stream's copy reads that copy's values in 50 of 50 rounds");
        ok = eg_sync(ctx) == EG_OK && eg_stream_free(ctx, sa) == EG_OK && eg_stream_free(ctx, sb) == EG_OK;
        splane_free(ctx, &src);
        splane_free(ctx, &mid);
        splane_free(ctx, &out);
        cudaFree(big_a);
        cudaFree(big_b);
        check(ok, "the library streams of the event rows are freed");
    }
    {   /* inside a recording: record, wait and elapsed are refused by name, new and free are not calls of the capture */
        eg_graph* g = NULL;
        struct splane a = { 0 }, b = { 0 };
        ok = splane_make(ctx, &a, NULL) && splane_make(ctx, &b, NULL) && eg_event_record(ctx, e0) == EG_OK && eg_event_record(ctx, e1) == EG_OK &&
             eg_record_begin(ctx) == EG_OK;
        const int refusals = ok && refused(eg_event_record(ctx, e0), EG_BAD_REQUEST, ctx, "an event is a mark of the eager level") &&
                             refused(eg_event_wait(ctx, e0), EG_BAD_REQUEST, ctx, "an event is a mark of the eager level") &&
                             refused(eg_event_elapsed(ctx, e0, e1, &ms), EG_BAD_REQUEST, ctx, "an event is a mark of the eager level");
        ok = ok && eg_copy(ctx, a.plane, b.plane) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
        check(ok && refusals, "eg_event_record, eg_event_wait and eg_event_elapsed inside a recording are refused by name (an event is a mark of the eager level)");
        if (g) eg_graph_free(ctx, g);
        splane_free(ctx, &a);
        splane_free(ctx, &b);
    }
    {   /* a handle's life: freed once; a second free, a use after it, and an event of another context are refused BAD_REQUEST */
        eg_event* foreign = NULL;
        ok = eg_event_new(host, &foreign) == EG_OK && eg_event_free(ctx, e1) == EG_OK && refused(eg_event_free(ctx, e1), EG_BAD_REQUEST, ctx, "event") &&
             refused(eg_event_record(ctx, e1), EG_BAD_REQUEST, ctx, "event") && refused(eg_event_record(ctx, foreign), EG_BAD_REQUEST, ctx, "event") &&
             eg_event_free(host, foreign) == EG_OK && eg_event_free(ctx, e0) == EG_OK && eg_event_free(ctx, NULL) == EG_OK;
        check(ok, "eg_event_free ends a device event's life: freed twice, used after, and an event of another context are refused BAD_REQUEST");
    }
}

/* Opens the gate after @p arg seconds, so a run that waits behind it fails the row instead of hanging the test. */
static void* open_gate_later(void* arg) {
    const struct timespec nap = { 0, 100000000 };
    for (int tenths = 0; tenths < 10 * *(const int*)arg && !gate_open; ++tenths) nanosleep(&nap, NULL);
    gate_open = 1;
    return NULL;
}

/* A runner's run to completion inside a stream scope lands on that stream: the context's own stream is held by a gate, the run is
 * made and executed with a library stream in scope, and it finishes with the values of a fresh runner's run on the own stream. */
static void runner_follows_scope(eg_ctx* ctx, eg_unit* active) {
    static struct dcount fresh, held;
    static int watchdog_seconds = 20;
    struct eg_run_report report_fresh, report_held;
    uint64_t scope = 0;
    gate_open = 0;
    int ok = eg_stream_use(ctx, 0) == EG_OK && dcount_new(ctx, active, 4, 0.5, &fresh) == EG_OK;
    if (ok) dcount_inputs(&fresh), ok = dcount_run(ctx, &fresh, &report_fresh) == EG_OK;
    const int64_t own = ok ? stream_in_scope(ctx) : -1;
    ok = ok && own > 0 && eg_stream_new(ctx, NULL, &scope) == EG_OK && eg_stream_use(ctx, scope) == EG_OK &&
         dcount_new(ctx, active, 4, 0.5, &held) == EG_OK;
    if (ok) dcount_inputs(&held);
    pthread_t watchdog = 0;
    ok = ok && cudaLaunchHostFunc((cudaStream_t)own, wait_for_gate, (void*)&gate_open) == cudaSuccess &&
         pthread_create(&watchdog, NULL, open_gate_later, &watchdog_seconds) == 0;
    memset(&report_held, 0, sizeof(report_held));
    report_held.struct_size = sizeof(report_held);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    ok = ok && eg_run(ctx, held.runner, &report_held) == EG_OK && eg_stream_sync(ctx, scope) == EG_OK;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const int finished_behind_the_gate = ok && !gate_open && t1.tv_sec - t0.tv_sec < 10;
    cudaMemcpy(held.k, held.dk, sizeof(held.k), cudaMemcpyDeviceToHost);
    cudaMemcpy(held.mask, held.dm, sizeof(held.mask), cudaMemcpyDeviceToHost);
    check(ok && finished_behind_the_gate && memcmp(held.k, fresh.k, sizeof(held.k)) == 0 && memcmp(held.mask, fresh.mask, sizeof(held.mask)) == 0,
          "a runner's run inside a library stream's scope finishes while the context's own stream is held, with the values of a fresh runner's run");
    gate_open = 1;
    if (watchdog != 0) pthread_join(watchdog, NULL);
    eg_stream_use(ctx, 0);
    dcount_free(ctx, &held);
    dcount_free(ctx, &fresh);
    check(eg_stream_free(ctx, scope) == EG_OK, "the library stream of the runner row is freed");
}

/* ---- Captures of work meant for the driver's default stream, on which CUDA begins none --------------------------------- */

/* A limit plane a slow producer writes on the default stream: gated there, then copied over the dcount limits. The watchdog opens
 * the gate after a second, so a call that blocks on the stream returns. */
static int produce_late_limits(struct dcount* c, double* late, pthread_t* watchdog) {
    static int seconds = 1;
    for (int i = 0; i < DN; ++i) late[i] = c->limit[i] + 3.0;
    gate_open = 0;
    return cudaLaunchHostFunc(cudaStreamLegacy, wait_for_gate, (void*)&gate_open) == cudaSuccess &&
           cudaMemcpyAsync(c->dl, late, DN * sizeof(double), cudaMemcpyHostToDevice, cudaStreamLegacy) == cudaSuccess &&
           pthread_create(watchdog, NULL, open_gate_later, &seconds) == 0;
}

/* The oracle: a sample that starts finished keeps k = 0, every other one stops at its limit. */
static void default_stream_run_row(eg_ctx* ctx, eg_unit* unit, int64_t every, double theta, const char* what) {
    static struct dcount c;
    static double late[DN];
    struct eg_run_report rep;
    pthread_t watchdog = 0;
    int ok = eg_stream_use(ctx, EG_STREAM_DRIVER_DEFAULT) == EG_OK && dcount_new(ctx, unit, every, theta, &c) == EG_OK;
    if (ok) dcount_inputs(&c), ok = produce_late_limits(&c, late, &watchdog) && dcount_run(ctx, &c, &rep) == EG_OK && rep.finished == DN;
    gate_open = 1;
    if (watchdog != 0) pthread_join(watchdog, NULL);
    for (int i = 0; ok && i < DN; ++i) ok = c.mask[i] == 1 && c.k[i] == (i % 97 == 0 ? 0.0 : late[i]);
    check(ok && stream_in_scope(ctx) == (int64_t)(intptr_t)cudaStreamLegacy, what);
    dcount_free(ctx, &c);
    eg_stream_use(ctx, 0);
}

/* A recorded step on the default stream, named or with nothing in scope (@p stream 0), replays behind the work queued there, and
 * leaves that stream in scope. */
static void default_stream_replay_row(eg_ctx* ctx, eg_unit* plain, uint64_t stream, const char* what) {
    static struct dcount c;
    static double late[DN], held[DN];
    cudaStream_t reader = NULL; /* non-blocking: it does not wait for the legacy stream */
    eg_graph* g = NULL;
    pthread_t watchdog = 0;
    int ok = eg_stream_use(ctx, stream) == EG_OK && dcount_new(ctx, plain, 0, 0.0, &c) == EG_OK &&
             cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking) == cudaSuccess && eg_record_begin(ctx) == EG_OK &&
             eg_launch(ctx, c.plan, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK &&
             stream_in_scope(ctx) == (int64_t)(intptr_t)cudaStreamLegacy;
    if (ok) dcount_inputs(&c), ok = produce_late_limits(&c, late, &watchdog);
    for (int r = 0; r < 3 && ok; ++r) ok = eg_graph_launch(ctx, g) == EG_OK;
    const int waited = ok && cudaMemcpyAsync(held, c.dk, sizeof(held), cudaMemcpyDeviceToHost, reader) == cudaSuccess &&
                       cudaStreamSynchronize(reader) == cudaSuccess && !gate_open && memcmp(held, c.k, sizeof(held)) == 0;
    gate_open = 1;
    if (watchdog != 0) pthread_join(watchdog, NULL);
    ok = ok && eg_sync(ctx) == EG_OK && cudaMemcpy(c.k, c.dk, sizeof(c.k), cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int i = 0; ok && i < DN; ++i) ok = c.k[i] == (i % 97 == 0 ? 0.0 : fmin(3.0, late[i]));
    check(ok && waited, what);
    if (g) eg_graph_free(ctx, g);
    if (reader) cudaStreamDestroy(reader);
    dcount_free(ctx, &c);
    eg_stream_use(ctx, 0);
}

static int32_t node_seen(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    (void)n, (void)planes;
    ++*(int*)user;
    return 0;
}

static void node_keeps(void* user) { (void)user; }

/* A recording cut by a host call and by a run begins a capture again after each, and EG_RECORD_DIFF captures all once more. */
static void default_stream_pieces_row(eg_ctx* ctx, eg_unit* plain) {
    static struct dcount c;
    static double copied[DN];
    double* dcopy = dev_doubles(NULL, DN);
    struct tensor tc;
    eg_plane* pcopy = wrap(ctx, &tc, dcopy, 1, DN, 0, 1, 0);
    int calls = 0;
    struct eg_host_node_desc nd;
    memset(&nd, 0, sizeof(nd));
    nd.struct_size = sizeof(nd), nd.name = "seen", nd.fn = node_seen, nd.user = &calls, nd.release = node_keeps;
    eg_host_node* node = NULL;
    eg_graph *cut = NULL, *taped = NULL;
    const uint32_t reads = EG_ACCESS_READ;
    int ok = eg_stream_use(ctx, EG_STREAM_DRIVER_DEFAULT) == EG_OK && dcount_new(ctx, plain, 0, 0.0, &c) == EG_OK && pcopy != NULL &&
             eg_host_node_new(ctx, &nd, &node) == EG_OK;
    if (ok) dcount_inputs(&c);
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, c.plan, NULL) == EG_OK && eg_host_call(ctx, node, 1, &c.pk, &reads) == EG_OK &&
         eg_run(ctx, c.runner, NULL) == EG_OK && eg_copy(ctx, c.pk, pcopy) == EG_OK && eg_record_end(ctx, NULL, &cut) == EG_OK &&
         eg_graph_launch(ctx, cut) == EG_OK && eg_sync(ctx) == EG_OK && calls == 1 &&
         cudaMemcpy(copied, dcopy, sizeof(copied), cudaMemcpyDeviceToHost) == cudaSuccess;
    /* the launch steps every unfinished sample once; the run resets the mask and steps every sample on to its limit */
    for (int i = 0; ok && i < DN; ++i) ok = copied[i] == (i % 97 == 0 ? c.limit[i] : fmax(2.0, c.limit[i]));
    check(ok, "a recording on the driver's default stream cut by a host call and a run: one replay == the closed form");
    ok = ok && cudaMemset(dcopy, 0, sizeof(copied)) == cudaSuccess && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, c.pk, pcopy) == EG_OK &&
         eg_record_end(ctx, &(struct eg_record_end_desc){ .struct_size = sizeof(struct eg_record_end_desc), .flags = EG_RECORD_DIFF }, &taped) == EG_OK &&
         stream_in_scope(ctx) == (int64_t)(intptr_t)cudaStreamLegacy && eg_graph_launch(ctx, taped) == EG_OK && eg_sync(ctx) == EG_OK &&
         cudaMemcpy(c.k, c.dk, sizeof(c.k), cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(copied, dcopy, sizeof(copied), cudaMemcpyDeviceToHost) == cudaSuccess && memcmp(copied, c.k, sizeof(copied)) == 0;
    check(ok, "an EG_RECORD_DIFF recording on the driver's default stream replays to the values of the eager copy");
    if (cut) eg_graph_free(ctx, cut);
    if (taped) eg_graph_free(ctx, taped);
    if (node) eg_host_node_free(ctx, node);
    dcount_free(ctx, &c);
    eg_plane_free(ctx, pcopy);
    cudaFree(dcopy);
    eg_stream_use(ctx, 0);
}

/* A device graph holds the runner whose run it recorded: after the caller frees its handle to the runner the graph still replays the run, which
 * starts the runner afresh and steps every sample to its limit (the closed form); the caller's own eg_run of the freed handle is refused by name. */
static void held_runner_after_caller_free_device(eg_ctx* ctx, eg_unit* plain) {
    static struct dcount held;
    eg_graph* g = NULL;
    int ok = dcount_new(ctx, plain, 0, 0.0, &held) == EG_OK;
    if (ok) dcount_inputs(&held);
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_run(ctx, held.runner, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK &&
         eg_runner_free(ctx, held.runner) == EG_OK;
    eg_runner* const freed = held.runner;
    held.runner = NULL;
    const eg_status replayed = ok ? eg_graph_launch(ctx, g) : EG_FAULT;
    if (ok && replayed != EG_OK) reason_has(ctx, "\x01");    /* prints the refusal */
    int stage = 0;
    ok = ok && (stage = 1, replayed == EG_OK) && (stage = 2, eg_sync(ctx) == EG_OK) &&
         (stage = 3, cudaMemcpy(held.k, held.dk, sizeof(held.k), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; ok && i < DN; ++i) ok = (stage = 4, held.k[i] == held.limit[i]);
    if (!ok) printf("      stopped at stage %d\n", stage);
    check(ok, "a device graph replays the run of a runner the caller freed: every sample at its limit, the closed form");
    check(freed != NULL && eg_run(ctx, freed, NULL) == EG_BAD_REQUEST && reason_has(ctx, "freed by the caller"),
          "the caller's own eg_run of the runner it freed is refused BAD_REQUEST by name while the graph holds it");
    if (g) eg_graph_free(ctx, g);
    dcount_free(ctx, &held);
}

/* A recording whose capture the caller breaks (a wait on the recorded stream) fails by name at its end, and the next loop, on
 * another stream, runs: the failed capture leaves nothing behind. */
static void failed_capture_row(eg_ctx* ctx, eg_unit* plain) {
    static struct dcount c;
    struct eg_run_report rep;
    eg_graph* g = NULL;
    uint64_t scope = 0;
    int ok = eg_stream_use(ctx, 0) == EG_OK && dcount_new(ctx, plain, 0, 0.0, &c) == EG_OK && eg_record_begin(ctx) == EG_OK &&
             eg_launch(ctx, c.plan, NULL) == EG_OK && cudaStreamSynchronize((cudaStream_t)stream_in_scope(ctx)) != cudaSuccess;
    (void)cudaGetLastError(); /* the caller's own failed call */
    ok = ok && refused(eg_record_end(ctx, NULL, &g), EG_FAULT, ctx, "the device capture failed") && eg_stream_new(ctx, NULL, &scope) == EG_OK &&
         eg_stream_use(ctx, scope) == EG_OK;
    if (ok) dcount_inputs(&c), ok = dcount_run(ctx, &c, &rep) == EG_OK && rep.finished == DN;
    for (int i = 0; ok && i < DN; ++i) ok = c.k[i] == (i % 97 == 0 ? 0.0 : c.limit[i]);
    check(ok, "after a recording whose capture failed, a runner's loop on another stream runs at once to the closed form");
    eg_stream_use(ctx, 0);
    dcount_free(ctx, &c);
    if (scope) eg_stream_free(ctx, scope);
}

/* A run on a stream the caller is capturing is refused before it queues anything, and runs once the capture has ended. */
static void captured_caller_row(eg_ctx* ctx, eg_unit* plain) {
    static struct dcount c;
    struct eg_run_report rep;
    uint64_t scope = 0;
    cudaGraph_t theirs = NULL;
    size_t nodes = 1;
    int ok = eg_stream_new(ctx, NULL, &scope) == EG_OK && eg_stream_use(ctx, scope) == EG_OK && dcount_new(ctx, plain, 0, 0.0, &c) == EG_OK;
    if (ok) dcount_inputs(&c);
    const cudaStream_t raw = (cudaStream_t)stream_in_scope(ctx);
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    ok = ok && cudaStreamBeginCapture(raw, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    const int named = ok && refused(eg_run(ctx, c.runner, &rep), EG_BAD_REQUEST, ctx, "eg_run: the stream in scope is being captured");
    ok = ok && cudaStreamEndCapture(raw, &theirs) == cudaSuccess && cudaGraphGetNodes(theirs, NULL, &nodes) == cudaSuccess;
    check(ok && named && nodes == 0, "eg_run on a stream the caller is capturing is refused by name and puts no node in the caller's graph");
    ok = ok && dcount_run(ctx, &c, &rep) == EG_OK && rep.finished == DN;
    for (int i = 0; ok && i < DN; ++i) ok = c.k[i] == (i % 97 == 0 ? 0.0 : c.limit[i]);
    check(ok, "the same runner runs to the closed form once the caller's capture has ended");
    if (theirs) cudaGraphDestroy(theirs);
    eg_stream_use(ctx, 0);
    dcount_free(ctx, &c);
    if (scope) eg_stream_free(ctx, scope);
}

static void default_stream_capture_rows(eg_ctx* ctx, eg_unit* plain, eg_unit* active) {
    default_stream_run_row(ctx, plain, 0, 0.0, "a runner's loop with the driver's default stream in scope sees the caller's work queued there and stops at the closed form");
    default_stream_run_row(ctx, active, 4, 0.5, "the same loop over a reordering active set on the driver's default stream");
    default_stream_replay_row(ctx, plain, EG_STREAM_DRIVER_DEFAULT,
        "a launch recorded with the driver's default stream in scope replays behind the caller's work queued there: 3 replays == the closed form");
    default_stream_replay_row(ctx, plain, 0,
        "a launch recorded with no stream in scope replays behind the caller's work queued on the driver's default stream: 3 replays == the closed form");
    default_stream_pieces_row(ctx, plain);
    held_runner_after_caller_free_device(ctx, plain);
    failed_capture_row(ctx, plain);
    captured_caller_row(ctx, plain);
}

/* ---- eg_scan on a device context ---------------------------------------------------------------------------------------- */

/* The values of a scan row: a function of the seed and the index alone, so the input is regenerated chunk by chunk and never
 * held on the host in full. A real minimum or maximum row has a NaN at every seventh value. */
static uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

/* True for a NaN (an integer converts to a number, never a NaN). */
static int scan_is_nan(double v) { return v != v; }

#define SCAN_CHUNK ((int64_t)1 << 20)

/* One element type of eg_scan: generation, the sequential fold, the comparison. Reals: an integer sum wraps, a minimum and a maximum skip a NaN. */
#define SCAN_TYPE(NAME, T, U, CODE, BITS, REAL, SIGNED)                                                                          \
    static T scan_value_##NAME(uint64_t seed, int64_t i, int nans) {                                                              \
        const uint64_t bits = mix64(seed * 0x2545F4914F6CDD1Dull + (uint64_t)i);                                                  \
        if (REAL) {                                                                                                               \
            if (nans && i % 7 == 3) return (T)NAN;                                                                                \
            return (T)((double)(bits >> 11) * (2.0 / 9007199254740992.0) - 1.0);                                                  \
        }                                                                                                                         \
        return (T)(U)bits;                                                                                                        \
    }                                                                                                                             \
    static T scan_fold_##NAME(int op, T a, T b) {                                                                                 \
        if (op == EG_SCAN_SUM) return REAL ? (T)(a + b) : (T)((U)a + (U)b);                                                       \
        if (REAL) return op == EG_SCAN_MIN ? (T)((scan_is_nan(b) || a < b) ? a : b) : (T)((scan_is_nan(b) || b < a) ? a : b);                \
        return op == EG_SCAN_MIN ? (b < a ? b : a) : (a < b ? b : a);                                                             \
    }                                                                                                                             \
    static T scan_identity_##NAME(int op) {                                                                                       \
        if (op == EG_SCAN_SUM) return (T)0;                                                                                       \
        if (REAL) return op == EG_SCAN_MIN ? (T)INFINITY : (T)-INFINITY;                                                          \
        const T lowest = SIGNED ? (T)(((U)~(U)0 >> 1) + 1u) : (T)0;                                                               \
        return op == EG_SCAN_MIN ? (T)(U)~(U)lowest : lowest;                                                                           \
    }                                                                                                                             \
    /* Wrong values of scanning @p n values with @p op in the form @p exclusive on the device through eg_scan, against the sequential loop; */ \
    /* @p status gets eg_scan's. A real sum is held to |out[i] - exact| <= (i + 1) u sum|in[0..i]| (u the unit roundoff of the type). */    \
    static int64_t scan_rows_##NAME(eg_ctx* ctx, int op, int exclusive, int64_t n, eg_status* status) {                           \
        T *din = NULL, *dout = NULL;                                                                                              \
        static T hin[SCAN_CHUNK], hout[SCAN_CHUNK];                                                                               \
        const uint64_t seed = 11 + (uint64_t)n + (uint64_t)op;                                                                    \
        const int64_t alloc = n > 0 ? n : 1;                                                                                      \
        *status = EG_FAULT;                                                                                                       \
        if (cudaMalloc((void**)&din, (size_t)alloc * sizeof(T)) != cudaSuccess || cudaMalloc((void**)&dout, (size_t)alloc * sizeof(T)) != cudaSuccess) { \
            cudaFree(din);                                                                                                        \
            return -1;                                                                                                            \
        }                                                                                                                         \
        for (int64_t at = 0; at < n; at += SCAN_CHUNK) {                                                                          \
            const int64_t c = n - at < SCAN_CHUNK ? n - at : SCAN_CHUNK;                                                          \
            for (int64_t i = 0; i < c; ++i) hin[i] = scan_value_##NAME(seed, at + i, op != EG_SCAN_SUM);                          \
            cudaMemcpy(din + at, hin, (size_t)c * sizeof(T), cudaMemcpyHostToDevice);                                             \
        }                                                                                                                         \
        cudaMemset(dout, 0x5A, (size_t)alloc * sizeof(T));                                                                        \
        cudaDeviceSynchronize();                                                                                                  \
        struct tensor ti, to;                                                                                                     \
        eg_plane* pi = wrap_device_typed(ctx, &ti, din, n, CODE, BITS);                                                           \
        eg_plane* po = wrap_device_typed(ctx, &to, dout, n, CODE, BITS);                                                          \
        int64_t bad = -1;                                                                                                         \
        if (pi && po) {                                                                                                           \
            struct eg_scan_desc d;                                                                                                \
            memset(&d, 0, sizeof(d));                                                                                             \
            d.struct_size = sizeof(d);                                                                                            \
            d.flags = exclusive ? EG_SCAN_EXCLUSIVE : 0;                                                                          \
            d.in = pi;                                                                                                            \
            d.out = po;                                                                                                           \
            d.op = op;                                                                                                            \
            *status = eg_scan(ctx, &d);                                                                                           \
            if (*status == EG_OK && eg_sync(ctx) == EG_OK) {                                                                      \
                bad = 0;                                                                                                          \
                T acc = scan_identity_##NAME(op);                                                                                 \
                long double exact = 0.0L, mag = 0.0L;                                                                             \
                const long double u = (BITS == 32) ? 0x1p-24L : 0x1p-53L;                                                         \
                for (int64_t at = 0; at < n; at += SCAN_CHUNK) {                                                                  \
                    const int64_t c = n - at < SCAN_CHUNK ? n - at : SCAN_CHUNK;                                                  \
                    cudaMemcpy(hout, dout + at, (size_t)c * sizeof(T), cudaMemcpyDeviceToHost);                                   \
                    for (int64_t i = 0; i < c; ++i) {                                                                             \
                        const T x = scan_value_##NAME(seed, at + i, op != EG_SCAN_SUM);                                           \
                        if (REAL && op == EG_SCAN_SUM) {                                                                          \
                            const long double before = exact, bmag = mag;                                                         \
                            exact += (long double)x;                                                                              \
                            mag += fabsl((long double)x);                                                                         \
                            const long double want = exclusive ? before : exact, scale = (exclusive ? bmag : mag) * (long double)(at + i + 1) * u; \
                            bad += fabsl((long double)hout[i] - want) > scale + 1e-300L;                                          \
                        } else {                                                                                                  \
                            const T before = acc;                                                                                 \
                            acc = scan_fold_##NAME(op, acc, x);                                                                   \
                            const T want = exclusive ? before : acc;                                                              \
                            bad += !(REAL ? ((scan_is_nan(want) && scan_is_nan(hout[i])) || want == hout[i]) : want == hout[i]);              \
                        }                                                                                                         \
                    }                                                                                                             \
                }                                                                                                                 \
            }                                                                                                                     \
        }                                                                                                                         \
        eg_plane_free(ctx, pi);                                                                                                   \
        eg_plane_free(ctx, po);                                                                                                   \
        cudaFree(din);                                                                                                            \
        cudaFree(dout);                                                                                                           \
        return bad;                                                                                                               \
    }

SCAN_TYPE(i32, int32_t, uint32_t, kDLInt, 32, 0, 1)
SCAN_TYPE(i64, int64_t, uint64_t, kDLInt, 64, 0, 1)
SCAN_TYPE(u32, uint32_t, uint32_t, kDLUInt, 32, 0, 0)
SCAN_TYPE(u64, uint64_t, uint64_t, kDLUInt, 64, 0, 0)
SCAN_TYPE(f32, float, uint32_t, kDLFloat, 32, 1, 0)
SCAN_TYPE(f64, double, uint64_t, kDLFloat, 64, 1, 0)

struct scan_kind {
    const char* name;
    int64_t (*rows)(eg_ctx*, int, int, int64_t, eg_status*);
    int64_t tile; /* values of one tile of the device scan: 128 threads times the items per thread of the width */
    int64_t element;
};

/* eg_scan on a device context: every element type and fold, both forms, at the sizes where a tile ends, and at the largest the card holds. */
static void device_scans(eg_ctx* ctx) {
    const struct scan_kind kinds[6] = { { "int32", scan_rows_i32, 128 * 12, 4 }, { "int64", scan_rows_i64, 128 * 8, 8 },
                                        { "uint32", scan_rows_u32, 128 * 12, 4 }, { "uint64", scan_rows_u64, 128 * 8, 8 },
                                        { "float32", scan_rows_f32, 128 * 12, 4 }, { "float64", scan_rows_f64, 128 * 8, 8 } };
    const char* const folds[3] = { "sum", "min", "max" };
    size_t free_bytes = 0, total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    int rows = 0, wrong = 0;
    for (int k = 0; k < 6; ++k) {
        const struct scan_kind* kind = &kinds[k];
        const int64_t largest = (int64_t)((double)free_bytes * 0.4 / (double)kind->element);
        const int64_t sizes[8] = { 1, kind->tile - 1, kind->tile, kind->tile + 1, 3 * kind->tile + 17, 128 * kind->tile + 5, 4000003, largest };
        for (int op = 0; op < 3; ++op)
            for (int exclusive = 0; exclusive < 2; ++exclusive) {
                int64_t bad_total = 0;
                int ok = 1;
                for (int s = 0; s < 8; ++s) {
                    eg_status status = EG_OK;
                    const int64_t bad = kind->rows(ctx, op, exclusive, sizes[s], &status);
                    ok = ok && status == EG_OK && bad == 0;
                    bad_total += bad > 0 ? bad : 0;
                    if (!(status == EG_OK && bad == 0))
                        printf("      %s %s %s n=%lld: status %d, %lld wrong\n", kind->name, folds[op], exclusive ? "exclusive" : "inclusive", (long long)sizes[s], (int)status,
                               (long long)bad);
                }
                ++rows;
                wrong += !ok;
                char what[160];
                snprintf(what, sizeof(what), "eg_scan on the device, %s %s %s: sizes 1, tile-1, tile, tile+1, 3 tiles+17, a group+5, 4000003 and %lld values equal the sequential loop",
                         kind->name, folds[op], exclusive ? "exclusive" : "inclusive", (long long)largest);
                check(ok, what);
            }
    }
    printf("      eg_scan device value rows: %d rows, %d wrong\n", rows, wrong);
    {   /* an extent of 0 writes nothing */
        double* d = NULL;
        struct tensor ti, to;
        cudaMalloc((void**)&d, 64);
        cudaMemset(d, 0x5A, 64);
        eg_plane* pi = wrap_device_typed(ctx, &ti, d, 0, kDLFloat, 64);
        eg_plane* po = wrap_device_typed(ctx, &to, d + 4, 0, kDLFloat, 64);
        struct eg_scan_desc desc
            = { sizeof(struct eg_scan_desc), 0, pi, po, EG_SCAN_SUM, 0, NULL };
        unsigned char got[32];
        const int ok = pi && po && eg_scan(ctx, &desc) == EG_OK && eg_sync(ctx) == EG_OK &&
                       cudaMemcpy(got, d + 4, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess && got[0] == 0x5A && got[31] == 0x5A;
        check(ok, "eg_scan of an extent of 0 on the device is OK and writes nothing");
        eg_plane_free(ctx, pi);
        eg_plane_free(ctx, po);
        cudaFree(d);
    }
    {   /* recorded once, replayed on two inputs: the replays own their working memory and equal the sequential loop */
        const int64_t n = 100000;
        static int32_t host_in[100000], host_out[100000];
        int32_t *din = NULL, *dout = NULL;
        int ok = cudaMalloc((void**)&din, (size_t)n * 4) == cudaSuccess && cudaMalloc((void**)&dout, (size_t)n * 4) == cudaSuccess;
        struct tensor ti, to;
        eg_plane* pi = ok ? wrap_device_typed(ctx, &ti, din, n, kDLInt, 32) : NULL;
        eg_plane* po = ok ? wrap_device_typed(ctx, &to, dout, n, kDLInt, 32) : NULL;
        struct eg_scan_desc desc
            = { sizeof(struct eg_scan_desc), 0, pi, po, EG_SCAN_SUM, 0, NULL };
        eg_graph* g = NULL;
        ok = ok && pi && po && eg_record_begin(ctx) == EG_OK && eg_scan(ctx, &desc) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
        for (int run = 0; ok && run < 2; ++run) {
            for (int64_t i = 0; i < n; ++i) host_in[i] = scan_value_i32((uint64_t)(31 + run), i, 0);
            cudaMemcpy(din, host_in, (size_t)n * 4, cudaMemcpyHostToDevice);
            cudaMemset(dout, 0x5A, (size_t)n * 4);
            cudaDeviceSynchronize();
            ok = eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK &&
                 cudaMemcpy(host_out, dout, (size_t)n * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            uint32_t acc = 0;
            for (int64_t i = 0; ok && i < n; ++i) {
                acc += (uint32_t)host_in[i];
                ok = (uint32_t)host_out[i] == acc;
            }
        }
        check(ok, "eg_scan recorded in a device graph and replayed on two inputs equals the sequential loop");
        if (g) eg_graph_free(ctx, g);
        eg_plane_free(ctx, pi);
        eg_plane_free(ctx, po);
        cudaFree(din);
        cudaFree(dout);
    }
    {   /* planes that start off a 16-byte boundary take the scalar path and equal the sequential loop */
        const int64_t n = 100003;
        static double host_in[100004], host_out[100004];
        double *din = NULL, *dout = NULL;
        int ok = cudaMalloc((void**)&din, (size_t)(n + 1) * 8) == cudaSuccess && cudaMalloc((void**)&dout, (size_t)(n + 1) * 8) == cudaSuccess;
        for (int64_t i = 0; i < n; ++i) host_in[i] = (double)(1 + i % 5);
        ok = ok && cudaMemcpy(din + 1, host_in, (size_t)n * 8, cudaMemcpyHostToDevice) == cudaSuccess;
        struct tensor ti, to;
        eg_plane* pi = ok ? wrap_device_typed(ctx, &ti, din + 1, n, kDLFloat, 64) : NULL;
        eg_plane* po = ok ? wrap_device_typed(ctx, &to, dout + 1, n, kDLFloat, 64) : NULL;
        struct eg_scan_desc desc
            = { sizeof(struct eg_scan_desc), 0, pi, po, EG_SCAN_SUM, 0, NULL };
        cudaDeviceSynchronize();
        ok = ok && pi && po && eg_scan(ctx, &desc) == EG_OK && eg_sync(ctx) == EG_OK &&
             cudaMemcpy(host_out, dout + 1, (size_t)n * 8, cudaMemcpyDeviceToHost) == cudaSuccess;
        double acc = 0.0;
        for (int64_t i = 0; ok && i < n; ++i) {
            acc += host_in[i];
            ok = host_out[i] == acc;
        }
        check(ok, "eg_scan of float64 planes that start 8 bytes off a 16-byte boundary equals the sequential loop");
        eg_plane_free(ctx, pi);
        eg_plane_free(ctx, po);
        cudaFree(din);
        cudaFree(dout);
    }
    {   /* a real sum is the same bits on every run */
        const int64_t n = 3000003;
        float* host = (float*)malloc((size_t)n * sizeof(float));
        float *din = NULL, *dout = NULL, *first = (float*)malloc((size_t)n * sizeof(float)), *again = (float*)malloc((size_t)n * sizeof(float));
        for (int64_t i = 0; i < n; ++i) host[i] = scan_value_f32(5, i, 0);
        int ok = host && first && again && cudaMalloc((void**)&din, (size_t)n * 4) == cudaSuccess && cudaMalloc((void**)&dout, (size_t)n * 4) == cudaSuccess;
        ok = ok && cudaMemcpy(din, host, (size_t)n * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        struct tensor ti, to;
        eg_plane* pi = ok ? wrap_device_typed(ctx, &ti, din, n, kDLFloat, 32) : NULL;
        eg_plane* po = ok ? wrap_device_typed(ctx, &to, dout, n, kDLFloat, 32) : NULL;
        struct eg_scan_desc desc
            = { sizeof(struct eg_scan_desc), 0, pi, po, EG_SCAN_SUM, 0, NULL };
        int same = 1;
        for (int run = 0; ok && pi && po && run < 25; ++run) {
            cudaMemset(dout, 0x5A, (size_t)n * 4);
            cudaDeviceSynchronize(); /* settle the fill first */
            ok = eg_scan(ctx, &desc) == EG_OK && eg_sync(ctx) == EG_OK && cudaMemcpy(run == 0 ? first : again, dout, (size_t)n * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            if (run > 0) same = same && memcmp(first, again, (size_t)n * 4) == 0;
        }
        check(ok && same, "a float32 sum of 3000003 values on the device is the same bits in 25 runs");
        eg_plane_free(ctx, pi);
        eg_plane_free(ctx, po);
        cudaFree(din);
        cudaFree(dout);
        free(host);
        free(first);
        free(again);
    }
}

/* ---- eg_compact on a device context ------------------------------------------------------------------------------------- */

/* The mask byte of sample @p i for the pattern @p pattern: 0 about half kept, 1 all kept, 2 none kept, 3 one sample in a thousand. A kept byte
 * is 1 or another non-zero value, because any non-zero byte keeps. */
static uint8_t compact_mask(int pattern, uint64_t seed, int64_t i) {
    const uint64_t bits = mix64(seed * 0x2545F4914F6CDD1Dull + (uint64_t)i);
    const uint8_t loud = (bits >> 40) & 1 ? 1 : 0xC3;
    if (pattern == 1) return loud;
    if (pattern == 2) return 0;
    if (pattern == 3) return bits % 1000 == 0 ? loud : 0;
    return (bits & 1) ? loud : 0;
}

/* Wrong entries when eg_compact runs over @p n samples of the pattern with a kept plane of the type @p code (kDLInt or kDLUInt): the count, the
 * first count entries of kept (the sample indices in order) and the untouched tail, against the sequential loop. -1: the call failed. */
static int64_t compact_rows(eg_ctx* ctx, uint8_t code, int pattern, int64_t n, eg_status* status) {
    static uint8_t hmask[SCAN_CHUNK];
    static uint32_t hkept[SCAN_CHUNK];
    uint8_t* dkeep = NULL;
    uint32_t *dkept = NULL, *dcount = NULL;
    const int64_t alloc = n > 0 ? n : 1;
    const uint64_t seed = 21 + (uint64_t)n + (uint64_t)pattern;
    const uint32_t sentinel = 0x5A5A5A5Au;
    *status = EG_FAULT;
    if (cudaMalloc((void**)&dkeep, (size_t)alloc) != cudaSuccess || cudaMalloc((void**)&dkept, (size_t)alloc * 4) != cudaSuccess ||
        cudaMalloc((void**)&dcount, 4) != cudaSuccess) {
        cudaFree(dkeep);
        cudaFree(dkept);
        return -1;
    }
    for (int64_t at = 0; at < n; at += SCAN_CHUNK) {
        const int64_t c = n - at < SCAN_CHUNK ? n - at : SCAN_CHUNK;
        for (int64_t i = 0; i < c; ++i) hmask[i] = compact_mask(pattern, seed, at + i);
        cudaMemcpy(dkeep + at, hmask, (size_t)c, cudaMemcpyHostToDevice);
    }
    cudaMemset(dkept, 0x5A, (size_t)alloc * 4);
    cudaMemset(dcount, 0xFF, 4);
    cudaDeviceSynchronize();
    struct tensor tk, tx, tc;
    eg_plane* pk = wrap_device_typed(ctx, &tk, dkeep, n, kDLBool, 8);
    eg_plane* px = wrap_device_typed(ctx, &tx, dkept, n, code, 32);
    eg_plane* pc = wrap_device_typed(ctx, &tc, dcount, 1, kDLUInt, 32);
    int64_t bad = -1;
    if (pk && px && pc) {
        struct eg_compact_desc d = { sizeof(struct eg_compact_desc), 0, pk, px, pc };
        *status = eg_compact(ctx, &d);
        uint32_t count = 0;
        if (*status == EG_OK && eg_sync(ctx) == EG_OK && cudaMemcpy(&count, dcount, 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
            bad = 0;
            int64_t expected = 0, chunk_at = -SCAN_CHUNK;
            for (int64_t at = 0; at < n; at += SCAN_CHUNK) {
                const int64_t c = n - at < SCAN_CHUNK ? n - at : SCAN_CHUNK;
                for (int64_t i = 0; i < c; ++i) {
                    if (compact_mask(pattern, seed, at + i) == 0) continue;
                    if (expected >= chunk_at + SCAN_CHUNK || expected < chunk_at) {
                        chunk_at = expected;
                        const int64_t m = (int64_t)alloc - chunk_at < SCAN_CHUNK ? (int64_t)alloc - chunk_at : SCAN_CHUNK;
                        cudaMemcpy(hkept, dkept + chunk_at, (size_t)m * 4, cudaMemcpyDeviceToHost);
                    }
                    bad += hkept[expected - chunk_at] != (uint32_t)(at + i);
                    ++expected;
                }
            }
            bad += (int64_t)count != expected;
            for (int64_t at = expected; at < n; at += SCAN_CHUNK) {    /* the tail holds what it held */
                const int64_t m = n - at < SCAN_CHUNK ? n - at : SCAN_CHUNK;
                cudaMemcpy(hkept, dkept + at, (size_t)m * 4, cudaMemcpyDeviceToHost);
                for (int64_t i = 0; i < m; ++i) bad += hkept[i] != sentinel;
            }
        }
    }
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, pc);
    cudaFree(dkeep);
    cudaFree(dkept);
    cudaFree(dcount);
    return bad;
}

/* eg_compact on a device context: both index types, four mask patterns, the sizes where a tile ends, and the largest the card holds. */
static void device_compactions(eg_ctx* ctx) {
    const char* const patterns[4] = { "about half kept", "all kept", "none kept", "one sample in a thousand kept" };
    size_t free_bytes = 0, total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    const int64_t tile = 128 * 16, largest = (int64_t)((double)free_bytes * 0.4 / 5.0);
    const int64_t sizes[10] = { 0, 1, 15, tile - 1, tile, tile + 1, 3 * tile + 17, 128 * tile + 5, 4000003, largest };
    for (int type = 0; type < 2; ++type)
        for (int pattern = 0; pattern < 4; ++pattern) {
            int ok = 1;
            for (int s = 0; s < 10; ++s) {
                eg_status status = EG_OK;
                const int64_t bad = compact_rows(ctx, type == 0 ? kDLInt : kDLUInt, pattern, sizes[s], &status);
                ok = ok && status == EG_OK && bad == 0;
                if (!(status == EG_OK && bad == 0))
                    printf("      %s %s n=%lld: status %d, %lld wrong\n", type == 0 ? "int32" : "uint32", patterns[pattern], (long long)sizes[s], (int)status, (long long)bad);
            }
            char what[200];
            snprintf(what, sizeof(what), "eg_compact on the device, %s kept, %s: sizes 0, 1, 15, tile-1, tile, tile+1, 3 tiles+17, a group+5, 4000003 and %lld samples equal the sequential loop",
                     type == 0 ? "int32" : "uint32", patterns[pattern], (long long)largest);
            check(ok, what);
        }
    {   /* a mask that starts off a 16-byte boundary takes the scalar path */
        const int64_t n = 50021;
        static uint8_t host_mask[50021];
        static uint32_t host_kept[50021];
        uint8_t* dkeep = NULL;
        uint32_t *dkept = NULL, *dcount = NULL;
        int ok = cudaMalloc((void**)&dkeep, (size_t)n + 1) == cudaSuccess && cudaMalloc((void**)&dkept, (size_t)n * 4) == cudaSuccess && cudaMalloc((void**)&dcount, 4) == cudaSuccess;
        for (int64_t i = 0; i < n; ++i) host_mask[i] = compact_mask(0, 5, i);
        ok = ok && cudaMemcpy(dkeep + 1, host_mask, (size_t)n, cudaMemcpyHostToDevice) == cudaSuccess;
        struct tensor tk, tx, tc;
        eg_plane* pk = ok ? wrap_device_typed(ctx, &tk, dkeep + 1, n, kDLBool, 8) : NULL;
        eg_plane* px = ok ? wrap_device_typed(ctx, &tx, dkept, n, kDLUInt, 32) : NULL;
        eg_plane* pc = ok ? wrap_device_typed(ctx, &tc, dcount, 1, kDLUInt, 32) : NULL;
        struct eg_compact_desc d = { sizeof(struct eg_compact_desc), 0, pk, px, pc };
        cudaDeviceSynchronize();
        uint32_t count = 0, expected = 0;
        ok = ok && pk && px && pc && eg_compact(ctx, &d) == EG_OK && eg_sync(ctx) == EG_OK && cudaMemcpy(&count, dcount, 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(host_kept, dkept, (size_t)n * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int64_t i = 0; ok && i < n; ++i)
            if (host_mask[i] != 0) ok = host_kept[expected++] == (uint32_t)i;
        check(ok && count == expected, "eg_compact of a mask that starts 1 byte off a 16-byte boundary equals the sequential loop");
        eg_plane_free(ctx, pk);
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, pc);
        cudaFree(dkeep);
        cudaFree(dkept);
        cudaFree(dcount);
    }
    {   /* recorded once and replayed on two masks */
        const int64_t n = 100003;
        static uint8_t host_mask[100003];
        static uint32_t host_kept[100003];
        uint8_t* dkeep = NULL;
        uint32_t *dkept = NULL, *dcount = NULL;
        int ok = cudaMalloc((void**)&dkeep, (size_t)n) == cudaSuccess && cudaMalloc((void**)&dkept, (size_t)n * 4) == cudaSuccess &&
                 cudaMalloc((void**)&dcount, 4) == cudaSuccess;
        struct tensor tk, tx, tc;
        eg_plane* pk = ok ? wrap_device_typed(ctx, &tk, dkeep, n, kDLBool, 8) : NULL;
        eg_plane* px = ok ? wrap_device_typed(ctx, &tx, dkept, n, kDLInt, 32) : NULL;
        eg_plane* pc = ok ? wrap_device_typed(ctx, &tc, dcount, 1, kDLUInt, 32) : NULL;
        struct eg_compact_desc d = { sizeof(struct eg_compact_desc), 0, pk, px, pc };
        eg_graph* g = NULL;
        ok = ok && pk && px && pc && eg_record_begin(ctx) == EG_OK && eg_compact(ctx, &d) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
        for (int run = 0; ok && run < 2; ++run) {
            for (int64_t i = 0; i < n; ++i) host_mask[i] = compact_mask(run == 0 ? 0 : 3, 77 + (uint64_t)run, i);
            cudaMemcpy(dkeep, host_mask, (size_t)n, cudaMemcpyHostToDevice);
            cudaMemset(dkept, 0x5A, (size_t)n * 4);
            cudaDeviceSynchronize();
            uint32_t count = 0;
            ok = eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK && cudaMemcpy(&count, dcount, 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(host_kept, dkept, (size_t)n * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            uint32_t expected = 0;
            for (int64_t i = 0; ok && i < n; ++i)
                if (host_mask[i] != 0) ok = host_kept[expected++] == (uint32_t)i;
            ok = ok && count == expected;
        }
        check(ok, "eg_compact recorded in a device graph and replayed on two masks equals the sequential loop");
        if (g) eg_graph_free(ctx, g);
        eg_plane_free(ctx, pk);
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, pc);
        cudaFree(dkeep);
        cudaFree(dkept);
        cudaFree(dcount);
    }
}

/* ---- eg_order_by_key on a device context -------------------------------------------------------------------------------- */

/* The key of sample @p i: uniform over [0, bound), or with the pattern 1 half the samples in key 0 and the rest uniform. */
static int64_t order_key(int pattern, uint64_t seed, int64_t i, int64_t bound) {
    const uint64_t bits = mix64(seed * 0x2545F4914F6CDD1Dull + (uint64_t)i);
    if (pattern == 1 && ((bits >> 40) & 1)) return 0;
    return (int64_t)((bits >> 1) % (uint64_t)bound);
}

/* Wrong entries when eg_order_by_key sorts @p n samples with the bound @p bound and keys of @p bits bits (signed or not): order is a permutation,
 * the keys along it do not decrease, samples of one key keep their order, and starts is the first place of every key (starts[bound] = n). The keys
 * are regenerated from the sample number, so no key array is held on the host. -1: the call failed. */
static int64_t order_rows(eg_ctx* ctx, int bits, int is_signed, int pattern, int64_t n, int64_t bound, eg_status* status) {
    static uint32_t hbuf[SCAN_CHUNK];
    static int64_t hkeys[SCAN_CHUNK];
    void* dkeys = NULL;
    uint32_t *dorder = NULL, *dstarts = NULL;
    const int64_t alloc = n > 0 ? n : 1;
    const size_t width = (size_t)bits / 8;
    const uint64_t seed = 31 + (uint64_t)n + (uint64_t)bound + (uint64_t)pattern;
    *status = EG_FAULT;
    if (cudaMalloc(&dkeys, (size_t)alloc * width) != cudaSuccess || cudaMalloc((void**)&dorder, (size_t)alloc * 4) != cudaSuccess ||
        cudaMalloc((void**)&dstarts, (size_t)(bound + 1) * 4) != cudaSuccess) {
        cudaFree(dkeys);
        cudaFree(dorder);
        return -1;
    }
    for (int64_t at = 0; at < n; at += SCAN_CHUNK) {
        const int64_t c = n - at < SCAN_CHUNK ? n - at : SCAN_CHUNK;
        uint8_t* bytes = (uint8_t*)hkeys;
        for (int64_t i = 0; i < c; ++i) {
            const int64_t k = order_key(pattern, seed, at + i, bound);
            memcpy(bytes + (size_t)i * width, &k, width); /* little endian: the low bytes are the key of the narrower type */
        }
        cudaMemcpy((char*)dkeys + (size_t)at * width, bytes, (size_t)c * width, cudaMemcpyHostToDevice);
    }
    cudaMemset(dorder, 0x5A, (size_t)alloc * 4);
    cudaMemset(dstarts, 0x5A, (size_t)(bound + 1) * 4);
    cudaDeviceSynchronize();
    struct tensor tk, to, ts;
    eg_plane* pk = wrap_device_typed(ctx, &tk, dkeys, n, is_signed ? kDLInt : kDLUInt, (uint8_t)bits);
    eg_plane* po = wrap_device_typed(ctx, &to, dorder, n, kDLUInt, 32);
    eg_plane* ps = wrap_device_typed(ctx, &ts, dstarts, bound + 1, kDLUInt, 32);
    int64_t bad = -1;
    if (pk && po && ps) {
        struct eg_order_desc d = { sizeof(struct eg_order_desc), 0, pk, po, ps, bound };
        *status = eg_order_by_key(ctx, &d);
        if (*status == EG_OK && eg_sync(ctx) == EG_OK) {
            bad = 0;
            uint8_t* seen = (uint8_t*)calloc((size_t)(n / 8 + 1), 1);
            int64_t prev_key = -1, prev_sample = -1;
            static uint32_t hstarts[SCAN_CHUNK];
            int64_t starts_at = 0, starts_have = -SCAN_CHUNK;
            for (int64_t at = 0; at < n; at += SCAN_CHUNK) {
                const int64_t c = n - at < SCAN_CHUNK ? n - at : SCAN_CHUNK;
                cudaMemcpy(hbuf, dorder + at, (size_t)c * 4, cudaMemcpyDeviceToHost);
                for (int64_t i = 0; i < c; ++i) {
                    const int64_t sample = hbuf[i], j = at + i;
                    if (sample >= n || (seen[sample >> 3] >> (sample & 7)) & 1) { ++bad; continue; }
                    seen[sample >> 3] |= (uint8_t)(1 << (sample & 7));
                    const int64_t key = order_key(pattern, seed, sample, bound);
                    if (key < prev_key || (key == prev_key && sample < prev_sample)) ++bad;
                    if (key != prev_key) { /* a run starts here: starts[key] is j, and every key skipped before it starts here too */
                        for (int64_t k = prev_key + 1; k <= key; ++k) {
                            if (k < starts_have || k >= starts_have + SCAN_CHUNK) {
                                starts_have = k;
                                const int64_t m = bound + 1 - k < SCAN_CHUNK ? bound + 1 - k : SCAN_CHUNK;
                                cudaMemcpy(hstarts, dstarts + k, (size_t)m * 4, cudaMemcpyDeviceToHost);
                            }
                            bad += hstarts[k - starts_have] != (uint32_t)j;
                        }
                        prev_key = key;
                    }
                    prev_sample = sample;
                }
            }
            for (int64_t k = prev_key + 1; k <= bound; ++k) { /* the keys above the largest: starts is n */
                if (k < starts_have || k >= starts_have + SCAN_CHUNK) {
                    starts_have = k;
                    const int64_t m = bound + 1 - k < SCAN_CHUNK ? bound + 1 - k : SCAN_CHUNK;
                    cudaMemcpy(hstarts, dstarts + k, (size_t)m * 4, cudaMemcpyDeviceToHost);
                }
                bad += hstarts[k - starts_have] != (uint32_t)n;
            }
            (void)starts_at;
            free(seen);
        }
    }
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, po);
    eg_plane_free(ctx, ps);
    cudaFree(dkeys);
    cudaFree(dorder);
    cudaFree(dstarts);
    return bad;
}

/* The element types of a scan and a reduce on a device context: a type a call does not run is refused by name with the host's text, never run
 * as a wider one; a uint64 scan is run (a modular sum). */
static void device_narrow_types(eg_ctx* ctx) {
    static const struct { uint8_t code, bits; const char* name; } narrow[4] = {
        { kDLInt, 8, "int8" }, { kDLInt, 16, "int16" }, { kDLUInt, 8, "uint8" }, { kDLUInt, 16, "uint16" } };
    void* d = NULL;
    check(cudaMalloc(&d, 256) == cudaSuccess && cudaMemset(d, 0, 256) == cudaSuccess, "narrow types: a device block");
    for (int k = 0; k < 4; ++k) {
        struct tensor ti, to, to_one;
        eg_plane* pi = wrap_device_typed(ctx, &ti, d, 8, narrow[k].code, narrow[k].bits);
        eg_plane* po = wrap_device_typed(ctx, &to, (char*)d + 128, 8, narrow[k].code, narrow[k].bits);
        eg_plane* one = wrap_device_typed(ctx, &to_one, (char*)d + 192, 1, narrow[k].code, narrow[k].bits);
        struct eg_scan_desc sd
            = { sizeof(struct eg_scan_desc), 0, pi, po, EG_SCAN_SUM, 0, NULL };
        char what[160];
        snprintf(what, sizeof(what), "eg_scan on the device of %s elements is refused NOT_WRITTEN by name", narrow[k].name);
        check(pi && po && refused(eg_scan(ctx, &sd), EG_NOT_WRITTEN, ctx, "is not one of int32, int64, uint32, uint64, float32, float64"), what);
        struct eg_reduce_desc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = sizeof(rd);
        rd.in = pi;
        rd.out = one;
        rd.op = EG_REDUCE_SUM;
        snprintf(what, sizeof(what), "eg_reduce on the device of %s elements is refused NOT_WRITTEN by name", narrow[k].name);
        check(pi && one && refused(eg_reduce(ctx, &rd), EG_NOT_WRITTEN, ctx, "is not"), what);
        eg_plane_free(ctx, pi);
        eg_plane_free(ctx, po);
        eg_plane_free(ctx, one);
    }
    {   /* uint64 scan: inclusive modular sum of 1..n, with values above 2^32 so a 32-bit run would differ */
        enum { SUMS = 1000 };
        static uint64_t host_in[SUMS], host_out[SUMS];
        for (int i = 0; i < SUMS; ++i) host_in[i] = ((uint64_t)1 << 33) + (uint64_t)i;
        uint64_t *din = NULL, *dout = NULL;
        int ok = cudaMalloc((void**)&din, sizeof(host_in)) == cudaSuccess && cudaMalloc((void**)&dout, sizeof(host_out)) == cudaSuccess &&
                 cudaMemcpy(din, host_in, sizeof(host_in), cudaMemcpyHostToDevice) == cudaSuccess;
        struct tensor ti, to;
        eg_plane* pi = ok ? wrap_device_typed(ctx, &ti, din, SUMS, kDLUInt, 64) : NULL;
        eg_plane* po = ok ? wrap_device_typed(ctx, &to, dout, SUMS, kDLUInt, 64) : NULL;
        struct eg_scan_desc sd
            = { sizeof(struct eg_scan_desc), 0, pi, po, EG_SCAN_SUM, 0, NULL };
        ok = ok && pi && po && eg_scan(ctx, &sd) == EG_OK && eg_sync(ctx) == EG_OK &&
             cudaMemcpy(host_out, dout, sizeof(host_out), cudaMemcpyDeviceToHost) == cudaSuccess;
        uint64_t run = 0;
        for (int i = 0; ok && i < SUMS; ++i) {
            run += host_in[i];
            ok = host_out[i] == run;
        }
        check(ok, "eg_scan on the device of uint64 elements is the inclusive modular sum");
        eg_plane_free(ctx, pi);
        eg_plane_free(ctx, po);
        cudaFree(din);
        cudaFree(dout);
    }
    cudaFree(d);
}

/* eg_reorder on a device context: planes of 1, 2, 4 and 8 byte elements and a plane of three rows move by a random order of every size
 * where a tile ends (the oracle is the host's rule, p[j] = old p[order[j]]); entries outside [0, n) are counted by the call and nothing
 * moves; a recorded reorder follows the order it finds at each replay. */
static uint64_t reorder_value(int plane, int64_t i) { return (uint64_t)(i + 1) * 0x9E3779B97F4A7C15ull + (uint64_t)plane * 0x1234567ull; }

static void device_reorders(eg_ctx* ctx) {
    enum { PLANES = 5, MAXN = 100003 };
    static const struct { uint8_t code, bits; int rows; } kinds[PLANES] = {
        { kDLUInt, 8, 1 }, { kDLUInt, 16, 1 }, { kDLUInt, 32, 1 }, { kDLUInt, 64, 1 }, { kDLUInt, 16, 3 } };
    const int64_t sizes[] = { 1, 255, 256, 257, 4096, MAXN };
    static uint64_t host[PLANES][3 * MAXN];
    static uint32_t order[MAXN];
    int ok = 1;
    for (size_t s = 0; ok && s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
        const int64_t n = sizes[s];
        void* dev[PLANES] = { NULL };
        uint32_t* dorder = NULL;
        struct tensor tensors[PLANES], to;
        eg_plane* planes[PLANES] = { NULL };
        for (int p = 0; p < PLANES; ++p) {
            const size_t bytes = (size_t)kinds[p].rows * (size_t)n * (kinds[p].bits / 8);
            ok = ok && cudaMalloc(&dev[p], bytes) == cudaSuccess;
            planes[p] = ok ? wrap_device_rows(ctx, &tensors[p], dev[p], kinds[p].rows, n, kinds[p].code, kinds[p].bits) : NULL;
            ok = ok && planes[p] != NULL;
            for (int64_t i = 0; i < kinds[p].rows * n; ++i) host[p][i] = reorder_value(p, i);
            uint8_t* raw = (uint8_t*)malloc(bytes);
            for (int64_t i = 0; raw && i < kinds[p].rows * n; ++i) memcpy(raw + i * (kinds[p].bits / 8), &host[p][i], kinds[p].bits / 8);
            ok = ok && raw && cudaMemcpy(dev[p], raw, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
            free(raw);
        }
        ok = ok && cudaMalloc((void**)&dorder, (size_t)n * 4) == cudaSuccess;
        eg_plane* po = ok ? wrap_device_typed(ctx, &to, dorder, n, kDLUInt, 32) : NULL;
        for (int64_t i = 0; i < n; ++i) order[i] = (uint32_t)i;
        uint64_t seed = 12345 + (uint64_t)n;
        for (int64_t i = n - 1; i > 0; --i) {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            const int64_t j = (int64_t)((seed >> 33) % (uint64_t)(i + 1));
            const uint32_t swap = order[i];
            order[i] = order[j], order[j] = swap;
        }
        ok = ok && po && cudaMemcpy(dorder, order, (size_t)n * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        struct eg_reorder_desc d
            = { sizeof(struct eg_reorder_desc), 0, PLANES, 0, planes, po };
        ok = ok && eg_reorder(ctx, &d) == EG_OK && eg_sync(ctx) == EG_OK;
        for (int p = 0; ok && p < PLANES; ++p) {
            const size_t width = kinds[p].bits / 8;
            uint8_t* raw = (uint8_t*)malloc((size_t)kinds[p].rows * (size_t)n * width);
            ok = raw && cudaMemcpy(raw, dev[p], (size_t)kinds[p].rows * (size_t)n * width, cudaMemcpyDeviceToHost) == cudaSuccess;
            for (int r = 0; ok && r < kinds[p].rows; ++r)
                for (int64_t j = 0; ok && j < n; ++j) {
                    uint64_t got = 0, want = host[p][r * n + order[j]];
                    memcpy(&got, raw + ((size_t)r * (size_t)n + (size_t)j) * width, width);
                    if (width < 8) want &= (1ull << (8 * width)) - 1;
                    ok = got == want;
                }
            free(raw);
        }
        char what[160];
        snprintf(what, sizeof(what), "eg_reorder on the device: five planes (1, 2, 4, 8 byte elements and three rows) over %lld samples hold what the order gathers", (long long)n);
        check(ok, what);
        for (int p = 0; p < PLANES; ++p) eg_plane_free(ctx, planes[p]), cudaFree(dev[p]);
        eg_plane_free(ctx, po);
        cudaFree(dorder);
    }
    {   /* entries outside [0, n): counted, the planes untouched; a recorded reorder reads the order at each replay */
        enum { SAMPLES = 4099 };
        static uint32_t keep[SAMPLES], host_order[SAMPLES], got[SAMPLES];
        uint32_t *dplane = NULL, *dorder = NULL;
        struct tensor tp, to;
        int good = cudaMalloc((void**)&dplane, SAMPLES * 4) == cudaSuccess && cudaMalloc((void**)&dorder, SAMPLES * 4) == cudaSuccess;
        eg_plane* pp = good ? wrap_device_typed(ctx, &tp, dplane, SAMPLES, kDLUInt, 32) : NULL;
        eg_plane* po = good ? wrap_device_typed(ctx, &to, dorder, SAMPLES, kDLInt, 32) : NULL;
        eg_plane* one[1] = { pp };
        struct eg_reorder_desc d
            = { sizeof(struct eg_reorder_desc), 0, 1, 0, one, po };
        for (int i = 0; i < SAMPLES; ++i) keep[i] = (uint32_t)(i * 7 + 1), host_order[i] = (uint32_t)(SAMPLES - 1 - i);
        good = good && pp && po && cudaMemcpy(dplane, keep, sizeof(keep), cudaMemcpyHostToDevice) == cudaSuccess;
        host_order[3] = SAMPLES, host_order[SAMPLES - 1] = (uint32_t)-1;
        good = good && cudaMemcpy(dorder, host_order, sizeof(host_order), cudaMemcpyHostToDevice) == cudaSuccess;
        cudaDeviceSynchronize();
        good = good && refused(eg_reorder(ctx, &d), EG_BAD_REQUEST, ctx, "reorder: 2 entries of order are outside [0, 4099)");
        good = good && cudaMemcpy(got, dplane, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess && memcmp(got, keep, sizeof(got)) == 0;
        check(good, "eg_reorder on the device with two entries outside [0, n): BAD_REQUEST by the call with the host's text, the plane untouched");
        eg_graph* g = NULL;
        good = good && eg_record_begin(ctx) == EG_OK && eg_reorder(ctx, &d) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
        for (int run = 0; good && run < 2; ++run) {
            for (int i = 0; i < SAMPLES; ++i) host_order[i] = (uint32_t)((i + 1 + run) % SAMPLES);
            if (run == 1) host_order[9] = SAMPLES + 5;
            cudaMemcpy(dplane, keep, sizeof(keep), cudaMemcpyHostToDevice);
            cudaMemcpy(dorder, host_order, sizeof(host_order), cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
            const eg_status launched = eg_graph_launch(ctx, g);
            const eg_status synced = eg_sync(ctx);
            cudaMemcpy(got, dplane, sizeof(got), cudaMemcpyDeviceToHost);
            if (run == 0) {
                int same = launched == EG_OK && synced == EG_OK;
                for (int i = 0; same && i < SAMPLES; ++i) same = got[i] == keep[(i + 1) % SAMPLES];
                check(same, "eg_reorder recorded in a device graph and replayed holds what the order gathers");
            } else {
                check((launched != EG_OK || synced != EG_OK) && reason_has(ctx, "reorder: 1 entries of order are outside [0, 4099)") && memcmp(got, keep, sizeof(got)) == 0,
                      "the replay of a recorded device reorder over one entry outside [0, n) fails at the launch or the sync with the host's text and moves nothing");
            }
        }
        if (g) eg_graph_free(ctx, g);
        eg_plane_free(ctx, pp);
        eg_plane_free(ctx, po);
        cudaFree(dplane);
        cudaFree(dorder);
    }
}

/* A scan, a compaction, a sort and a reorder recorded alone in a graph ended with EG_RECORD_DIFF: the second capture of the recording replays
 * each as itself, so the replay's result is the eager call's (the oracle is the host's rule for each). */
static void device_diff_leaves(eg_ctx* ctx) {
    enum { SAMPLES = 5000 };
    static int32_t host_in[SAMPLES], host_out[SAMPLES], host_order[SAMPLES], host_starts[17];
    static uint8_t host_mask[SAMPLES];
    static uint32_t host_kept[SAMPLES], host_keys[SAMPLES], host_plane[SAMPLES];
    void *din = NULL, *dout = NULL, *dmask = NULL, *dkept = NULL, *dcount = NULL, *dkeys = NULL, *dorder = NULL, *dstarts = NULL;
    int ok = cudaMalloc(&din, SAMPLES * 4) == cudaSuccess && cudaMalloc(&dout, SAMPLES * 4) == cudaSuccess && cudaMalloc(&dmask, SAMPLES) == cudaSuccess &&
             cudaMalloc(&dkept, SAMPLES * 4) == cudaSuccess && cudaMalloc(&dcount, 4) == cudaSuccess && cudaMalloc(&dkeys, SAMPLES * 4) == cudaSuccess &&
             cudaMalloc(&dorder, SAMPLES * 4) == cudaSuccess && cudaMalloc(&dstarts, 17 * 4) == cudaSuccess;
    struct tensor tin, tout, tmask, tkept, tcount, tkeys, torder, tstarts;
    eg_plane* pin = ok ? wrap_device_typed(ctx, &tin, din, SAMPLES, kDLInt, 32) : NULL;
    eg_plane* pout = ok ? wrap_device_typed(ctx, &tout, dout, SAMPLES, kDLInt, 32) : NULL;
    eg_plane* pmask = ok ? wrap_device_typed(ctx, &tmask, dmask, SAMPLES, kDLBool, 8) : NULL;
    eg_plane* pkept = ok ? wrap_device_typed(ctx, &tkept, dkept, SAMPLES, kDLUInt, 32) : NULL;
    eg_plane* pcount = ok ? wrap_device_typed(ctx, &tcount, dcount, 1, kDLUInt, 32) : NULL;
    eg_plane* pkeys = ok ? wrap_device_typed(ctx, &tkeys, dkeys, SAMPLES, kDLUInt, 32) : NULL;
    eg_plane* porder = ok ? wrap_device_typed(ctx, &torder, dorder, SAMPLES, kDLInt, 32) : NULL;
    eg_plane* pstarts = ok ? wrap_device_typed(ctx, &tstarts, dstarts, 17, kDLInt, 32) : NULL;
    ok = ok && pin && pout && pmask && pkept && pcount && pkeys && porder && pstarts;
    check(ok, "leaves of a DIFF recording: device planes made");
    if (!ok) return;
    int32_t want_sum = 0, kept_count = 0;
    for (int i = 0; i < SAMPLES; ++i) {
        host_in[i] = i % 7 + 1;
        host_mask[i] = (uint8_t)(i % 3 == 0);
        host_keys[i] = (uint32_t)((i * 5) % 16);
        host_plane[i] = (uint32_t)(i * 11 + 3);
    }
    cudaMemcpy(din, host_in, sizeof(host_in), cudaMemcpyHostToDevice);
    cudaMemcpy(dmask, host_mask, sizeof(host_mask), cudaMemcpyHostToDevice);
    cudaMemcpy(dkeys, host_keys, sizeof(host_keys), cudaMemcpyHostToDevice);
    struct eg_record_end_desc ed;
    memset(&ed, 0, sizeof(ed));
    ed.struct_size = sizeof(ed);
    ed.flags = EG_RECORD_DIFF;
    eg_graph* g = NULL;
    struct eg_scan_desc sd
        = { sizeof(struct eg_scan_desc), 0, pin, pout, EG_SCAN_SUM, 0, NULL };
    ok = eg_record_begin(ctx) == EG_OK && eg_scan(ctx, &sd) == EG_OK && eg_record_end(ctx, &ed, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK &&
         cudaMemcpy(host_out, dout, sizeof(host_out), cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int i = 0; ok && i < SAMPLES; ++i) {
        want_sum += host_in[i];
        ok = host_out[i] == want_sum;
    }
    check(ok, "eg_scan in a graph ended with EG_RECORD_DIFF replays as a scan: the inclusive sums of the eager call");
    if (g) eg_graph_free(ctx, g);
    g = NULL;
    uint32_t count = 0;
    struct eg_compact_desc cd = { sizeof(struct eg_compact_desc), 0, pmask, pkept, pcount };
    ok = eg_record_begin(ctx) == EG_OK && eg_compact(ctx, &cd) == EG_OK && eg_record_end(ctx, &ed, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK &&
         cudaMemcpy(&count, dcount, 4, cudaMemcpyDeviceToHost) == cudaSuccess && cudaMemcpy(host_kept, dkept, sizeof(host_kept), cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int i = 0; ok && i < SAMPLES; ++i)
        if (host_mask[i] != 0) ok = host_kept[kept_count++] == (uint32_t)i;
    check(ok && count == (uint32_t)kept_count, "eg_compact in a graph ended with EG_RECORD_DIFF replays as a compaction: the count and the kept samples of the eager call");
    if (g) eg_graph_free(ctx, g);
    g = NULL;
    struct eg_order_desc od = { sizeof(struct eg_order_desc), 0, pkeys, porder, pstarts, 16 };
    ok = eg_record_begin(ctx) == EG_OK && eg_order_by_key(ctx, &od) == EG_OK && eg_record_end(ctx, &ed, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK &&
         cudaMemcpy(host_order, dorder, sizeof(host_order), cudaMemcpyDeviceToHost) == cudaSuccess && cudaMemcpy(host_starts, dstarts, sizeof(host_starts), cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int j = 1; ok && j < SAMPLES; ++j) {
        const uint32_t a = host_keys[host_order[j - 1]], b = host_keys[host_order[j]];
        ok = a < b || (a == b && host_order[j - 1] < host_order[j]);
    }
    ok = ok && host_starts[0] == 0 && host_starts[16] == SAMPLES;
    check(ok, "eg_order_by_key in a graph ended with EG_RECORD_DIFF replays as a sort: the stable order and the starts of the eager call");
    if (g) eg_graph_free(ctx, g);
    g = NULL;
    uint32_t* dplane = NULL;
    static uint32_t got[SAMPLES];
    struct tensor tplane;
    ok = cudaMalloc((void**)&dplane, sizeof(host_plane)) == cudaSuccess && cudaMemcpy(dplane, host_plane, sizeof(host_plane), cudaMemcpyHostToDevice) == cudaSuccess;
    eg_plane* pplane = ok ? wrap_device_typed(ctx, &tplane, dplane, SAMPLES, kDLUInt, 32) : NULL;
    eg_plane* one[1] = { pplane };
    struct eg_reorder_desc rd
        = { sizeof(struct eg_reorder_desc), 0, 1, 0, one, porder };
    ok = ok && pplane && eg_record_begin(ctx) == EG_OK && eg_reorder(ctx, &rd) == EG_OK && eg_record_end(ctx, &ed, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK &&
         eg_sync(ctx) == EG_OK && cudaMemcpy(got, dplane, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int j = 0; ok && j < SAMPLES; ++j) ok = got[j] == host_plane[host_order[j]];
    check(ok, "eg_reorder in a graph ended with EG_RECORD_DIFF replays as a reorder: every sample holds what the order gathers");
    { /* a recording that holds a reorder has no device reverse: its own words
         come before any plane of the call is looked at (pin is no plane of the
         graph) */
        eg_plane* const outputs[1] = { pin };
        eg_plane* const seeds[1]   = { pin };
        struct eg_graph_reverse_desc rv;
        memset(&rv, 0, sizeof(rv));
        rv.struct_size = sizeof(rv);
        rv.n_seeds     = 1;
        rv.outputs     = outputs;
        rv.seeds       = seeds;
        check(ok && g != NULL
                && refused(eg_graph_reverse(ctx, g, &rv), EG_NOT_WRITTEN, ctx,
                    "the transpose of eg_reorder is not written for a device "
                    "recording"),
            "a reorder-only recording's reverse is refused by its own words "
            "before any plane check");
    }
    if (g) eg_graph_free(ctx, g);
    eg_plane_free(ctx, pplane);
    cudaFree(dplane);
    eg_plane_free(ctx, pin), eg_plane_free(ctx, pout), eg_plane_free(ctx, pmask), eg_plane_free(ctx, pkept);
    eg_plane_free(ctx, pcount), eg_plane_free(ctx, pkeys), eg_plane_free(ctx, porder), eg_plane_free(ctx, pstarts);
    cudaFree(din), cudaFree(dout), cudaFree(dmask), cudaFree(dkept), cudaFree(dcount), cudaFree(dkeys), cudaFree(dorder), cudaFree(dstarts);
}

/* eg_order_by_key on a device context: key widths and bounds, uniform and half-in-key-0 keys, and the sizes where a tile ends. */
static void device_orders(eg_ctx* ctx) {
    const int64_t tile = 4096;
    const int64_t sizes[7] = { 0, 1, tile - 1, tile, tile + 1, 128 * tile + 5, 4000003 };
    struct { int bits, is_signed; const char* name; int64_t bounds[4]; } types[8] = {
        { 8, 1, "int8", { 16, 100, 127, 2 } }, { 8, 0, "uint8", { 16, 100, 255, 2 } }, { 16, 1, "int16", { 16, 4096, 32767, 2 } },
        { 16, 0, "uint16", { 16, 4096, 65535, 2 } }, { 32, 1, "int32", { 16, 4096, 1 << 20, 0 } }, { 32, 0, "uint32", { 16, 4096, 1 << 20, 0 } },
        { 64, 1, "int64", { 16, 4096, 1 << 20, 0 } }, { 64, 0, "uint64", { 16, 4096, 1 << 20, 0 } } };
    for (int t = 0; t < 8; ++t)
        for (int pattern = 0; pattern < 2; ++pattern)
            for (int b = 0; b < 4; ++b) {
                int ok = 1;
                for (int s = 0; s < 7; ++s) {
                    const int64_t bound = types[t].bounds[b] != 0 ? types[t].bounds[b] : (sizes[s] > 0 ? sizes[s] : 1); /* a bound of n samples */
                    eg_status status = EG_OK;
                    const int64_t bad = order_rows(ctx, types[t].bits, types[t].is_signed, pattern, sizes[s], bound, &status);
                    ok = ok && status == EG_OK && bad == 0;
                    if (!(status == EG_OK && bad == 0))
                        printf("      %s %s bound %lld n=%lld: status %d, %lld wrong\n", types[t].name, pattern ? "half in key 0" : "uniform", (long long)bound,
                               (long long)sizes[s], (int)status, (long long)bad);
                }
                char what[200];
                snprintf(what, sizeof(what), "eg_order_by_key on the device, %s keys, %s, bound %lld: sizes 0, 1, tile-1, tile, tile+1, a group+5 and 4000003 sort stably with the right starts",
                         types[t].name, pattern ? "half the samples in key 0" : "uniform",
                         (long long)(types[t].bounds[b] != 0 ? types[t].bounds[b] : -1));
                check(ok, what);
            }

    {   /* the largest the card holds: 4-byte keys, a bound of 16 and a bound of n with half the samples in key 0 */
        size_t free_bytes = 0, total_bytes = 0;
        cudaMemGetInfo(&free_bytes, &total_bytes);
        const int64_t largest = (int64_t)((double)free_bytes * 0.35 / 34.0);
        eg_status status = EG_OK;
        const int64_t bad_small = order_rows(ctx, 32, 1, 0, largest, 16, &status);
        const int ok_small = status == EG_OK && bad_small == 0;
        const int64_t bad_wide = order_rows(ctx, 32, 0, 1, largest, largest, &status);
        check(ok_small && status == EG_OK && bad_wide == 0, "eg_order_by_key on the device over the largest the card holds: bound 16 and bound n (half the samples in key 0) sort stably with the right starts");
        printf("      eg_order_by_key largest: %lld samples\n", (long long)largest);
    }
    {   /* keys outside [0, bound): counted and reported by the call (eager), and by the sync after the replay (recorded) */
        const int64_t n = 100003, bound = 1000;
        static int32_t host_keys[100003];
        static uint32_t host_order[100003], host_starts[1001];
        int32_t* dkeys = NULL;
        uint32_t *dorder = NULL, *dstarts = NULL;
        int ok = cudaMalloc((void**)&dkeys, (size_t)n * 4) == cudaSuccess && cudaMalloc((void**)&dorder, (size_t)n * 4) == cudaSuccess &&
                 cudaMalloc((void**)&dstarts, (size_t)(bound + 1) * 4) == cudaSuccess;
        struct tensor tk, to, ts;
        eg_plane* pk = ok ? wrap_device_typed(ctx, &tk, dkeys, n, kDLInt, 32) : NULL;
        eg_plane* po = ok ? wrap_device_typed(ctx, &to, dorder, n, kDLUInt, 32) : NULL;
        eg_plane* ps = ok ? wrap_device_typed(ctx, &ts, dstarts, bound + 1, kDLUInt, 32) : NULL;
        struct eg_order_desc d = { sizeof(struct eg_order_desc), 0, pk, po, ps, bound };
        for (int64_t i = 0; i < n; ++i) host_keys[i] = (int32_t)order_key(0, 77, i, bound);
        host_keys[5] = -3, host_keys[17] = 1000, host_keys[90000] = 123456;
        ok = ok && pk && po && ps && cudaMemcpy(dkeys, host_keys, (size_t)n * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        cudaDeviceSynchronize();
        check(ok && refused(eg_order_by_key(ctx, &d), EG_BAD_REQUEST, ctx, "sort: 3 keys are outside [0, 1000)"),
              "eg_order_by_key on the device with three keys outside [0, 1000): refused BAD_REQUEST by the call with the host's text");
        /* recorded once, replayed on a good set then on a set with one key outside */
        eg_graph* g = NULL;
        ok = ok && eg_record_begin(ctx) == EG_OK;
        if (ok) {
            ok = eg_order_by_key(ctx, &d) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
        }
        for (int run = 0; ok && run < 2; ++run) {
            for (int64_t i = 0; i < n; ++i) host_keys[i] = (int32_t)order_key(0, 78 + (uint64_t)run, i, bound);
            if (run == 1) host_keys[42] = 1000;
            cudaMemcpy(dkeys, host_keys, (size_t)n * 4, cudaMemcpyHostToDevice);
            cudaMemset(dorder, 0x5A, (size_t)n * 4);
            cudaDeviceSynchronize();
            const eg_status launched = eg_graph_launch(ctx, g);
            const eg_status synced = eg_sync(ctx);
            if (run == 0) {
                ok = launched == EG_OK && synced == EG_OK && cudaMemcpy(host_order, dorder, (size_t)n * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                     cudaMemcpy(host_starts, dstarts, (size_t)(bound + 1) * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
                uint32_t counts[1001] = { 0 };
                for (int64_t i = 0; i < n; ++i) ++counts[host_keys[i] + 1];
                for (int k = 0; ok && k < bound; ++k) {
                    counts[k + 1] += counts[k];
                    ok = host_starts[k] == counts[k];
                }
                ok = ok && host_starts[bound] == (uint32_t)n;
                uint32_t next[1000];
                memcpy(next, counts, sizeof(next));
                for (int64_t i = 0; ok && i < n; ++i) ok = host_order[next[host_keys[i]]++] == (uint32_t)i;
                check(ok, "eg_order_by_key recorded in a device graph and replayed on a good key set equals the stable counting sort");
            } else {
                const int refused_replay = (launched != EG_OK || synced != EG_OK) && (reason_has(ctx, "sort: 1 keys are outside [0, 1000)"));
                check(refused_replay, "the replay of a recorded device sort over one key outside [0, 1000) fails at the launch or the sync with the host's text");
            }
        }
        if (g) eg_graph_free(ctx, g);
        eg_plane_free(ctx, pk);
        eg_plane_free(ctx, po);
        eg_plane_free(ctx, ps);
        cudaFree(dkeys);
        cudaFree(dorder);
        cudaFree(dstarts);
    }
    {   /* the host's refusals, by name, on a device context */
        float* dkeys = NULL;
        uint32_t *dorder = NULL, *dstarts = NULL;
        int ok = cudaMalloc((void**)&dkeys, 64 * 4) == cudaSuccess && cudaMalloc((void**)&dorder, 64 * 4) == cudaSuccess && cudaMalloc((void**)&dstarts, 65 * 4) == cudaSuccess;
        struct tensor tf, ti, to, ts, tw;
        eg_plane* real = ok ? wrap_device_typed(ctx, &tf, dkeys, 8, kDLFloat, 32) : NULL;
        eg_plane* integer = ok ? wrap_device_typed(ctx, &ti, dkeys, 8, kDLInt, 32) : NULL;
        eg_plane* order = ok ? wrap_device_typed(ctx, &to, dorder, 8, kDLUInt, 32) : NULL;
        eg_plane* starts = ok ? wrap_device_typed(ctx, &ts, dstarts, 5, kDLUInt, 32) : NULL;
        eg_plane* wrong = ok ? wrap_device_typed(ctx, &tw, dstarts, 7, kDLUInt, 32) : NULL;
        struct eg_order_desc rd = { sizeof(struct eg_order_desc), 0, real, order, starts, 4 };
        struct eg_order_desc zero = { sizeof(struct eg_order_desc), 0, integer, order, starts, 0 };
        struct eg_order_desc extent = { sizeof(struct eg_order_desc), 0, integer, order, wrong, 4 };
        struct eg_order_desc flags = { sizeof(struct eg_order_desc), 1u, integer, order, starts, 4 };
        check(ok && refused(eg_order_by_key(ctx, &rd), EG_NOT_WRITTEN, ctx, "real keys are not written") &&
                  refused(eg_order_by_key(ctx, &zero), EG_BAD_REQUEST, ctx, "bound is 0") &&
                  refused(eg_order_by_key(ctx, &extent), EG_BAD_REQUEST, ctx, "bound + 1") && refused(eg_order_by_key(ctx, &flags), EG_BAD_REQUEST, ctx, "unknown bits"),
              "eg_order_by_key on a device context refuses real keys NOT_WRITTEN, and a bound of 0, a starts of the wrong extent and unknown flags BAD_REQUEST, by name");
        eg_plane_free(ctx, real);
        eg_plane_free(ctx, integer);
        eg_plane_free(ctx, order);
        eg_plane_free(ctx, starts);
        eg_plane_free(ctx, wrong);
        cudaFree(dkeys);
        cudaFree(dorder);
        cudaFree(dstarts);
    }
}

/* ---- devices: selection, a context's own device, other contexts' handles ------------------------------------------------- */

/* A device context over its own device buffers for the "axpy" unit: y = fma(a, x, v0) + N v1, every value exact in double. */
struct on_device {
    eg_ctx* ctx;
    eg_unit* unit;
    eg_plan* plan;
    double *dx, *dv, *dy;
    struct tensor tx, tv, ty;
    eg_plane *px, *pv, *py;
};

static const double AXPY_A = 3.0;

static double axpy_want(int i) { return AXPY_A * (double)i + 0.5 * (double)i + (double)N * 0.25; }

/* The device the CUDA driver says the device memory at @p p lives on; -1 when it is not device memory. */
static int driver_device_of(const void* p) {
    struct cudaPointerAttributes attr;
    return cudaPointerGetAttributes(&attr, p) == cudaSuccess && attr.type == cudaMemoryTypeDevice ? attr.device : -1;
}

static int current_device(void) {
    int device = -1;
    return cudaGetDevice(&device) == cudaSuccess ? device : -1;
}

/* Zero the buffer on device @p at and leave device @p current current. */
static int zero_on(void* d, size_t bytes, int at, int current) {
    return cudaSetDevice(at) == cudaSuccess && cudaMemset(d, 0, bytes) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
           cudaSetDevice(current) == cudaSuccess;
}

/* A context on device @p at with planes there, bound to the axpy unit; device @p current is current from the context's making on. */
static int on_device_new(struct on_device* r, const char* dev_lib, int at, int current) {
    static double x[N], v[2 * N];
    for (int i = 0; i < N; ++i) x[i] = (double)i, v[i] = 0.5 * (double)i, v[N + i] = 0.25;
    memset(r, 0, sizeof(*r));
    int ok = cudaSetDevice(at) == cudaSuccess;
    r->dx = dev_doubles(x, N), r->dv = dev_doubles(v, 2 * N), r->dy = dev_doubles(NULL, N);
    ok = ok && r->dx && r->dv && r->dy && cudaDeviceSynchronize() == cudaSuccess && cudaSetDevice(current) == cudaSuccess;
    eg_status s = EG_FAULT;
    r->ctx = context(EG_CTX_DEVICE, at, &s);
    ok = ok && s == EG_OK && load(r->ctx, dev_lib, "axpy", 0xC1, &r->unit) == EG_OK;
    if (!ok) return 0;
    r->px = wrap(r->ctx, &r->tx, r->dx, 1, N, 0, 1, at);
    r->pv = wrap(r->ctx, &r->tv, r->dv, 2, 2, N, 1, at);
    r->py = wrap(r->ctx, &r->ty, r->dy, 1, N, 0, 1, at);
    return r->px && r->pv && r->py && plan(r->ctx, r->unit, EG_STRUCTURE_DEVICE, 0, NULL, NULL, &r->plan) == EG_OK &&
           bind(r->ctx, r->plan, r->py, r->px, r->pv, AXPY_A) == EG_OK;
}

static void on_device_free(struct on_device* r) {
    check(eg_ctx_free(r->ctx) == EG_OK, "devices: eg_ctx_free of a context with its unit, plan and planes live");
    cudaFree(r->dx);
    cudaFree(r->dv);
    cudaFree(r->dy);
}

/* y holds the closed form, or zeros when @p written is 0; read through the driver from whatever device is current. */
static int on_device_holds(const struct on_device* r, int written) {
    static double got[N];
    if (cudaMemcpy(got, r->dy, sizeof(got), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
    for (int i = 0; i < N; ++i)
        if (got[i] != (written ? axpy_want(i) : 0.0)) return 0;
    return 1;
}

/* What the callback of the host node saw. */
struct seen_device {
    int calls, device, plane_device;
};

static int32_t node_sees(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct seen_device* seen = (struct seen_device*)user;
    ++seen->calls;
    seen->device = current_device();
    seen->plane_device = n == 1 ? planes[0]->dl_tensor.device.device_id : -1;
    return 0;
}

/* Every kind of work of a context on device @p at runs there while device @p current is the caller's, and leaves it current. */
static void follows_its_device(const char* dev_lib, int at, int current, const char* tag) {
    char what[320];
#define ROW(ok_, text) (snprintf(what, sizeof(what), "%s: context on device %d, device %d current: %s", tag, at, current, text), check((ok_), what))
    struct on_device r;
    int ok = on_device_new(&r, dev_lib, at, current);
    ROW(ok, "a context, the axpy unit, planes of its device, a plan");
    if (!ok) return;
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    ROW(eg_ctx_info(r.ctx, &info) == EG_OK && info.device == at && info.member == at, "eg_ctx_info states that device and its member");

    const int64_t one = 1;
    struct eg_plane_desc pd;
    memset(&pd, 0, sizeof(pd));
    pd.struct_size = sizeof(pd);
    pd.kind = EG_MEM_DEVICE;
    pd.ndim = 1;
    pd.dtype_code = kDLFloat;
    pd.dtype_bits = 64;
    pd.shape = &one;
    pd.device = info.member;
    eg_plane *total = NULL, *total_host = NULL;
    struct DLManagedTensorVersioned* seen_total = NULL;
    ok = eg_plane_new(r.ctx, &pd, &total) == EG_OK && eg_plane_dlpack(r.ctx, total, &seen_total) == EG_OK;
    ROW(ok && seen_total->dl_tensor.device.device_id == at && driver_device_of(seen_total->dl_tensor.data) == at,
        "a plane eagle makes is on that device, by its DLPack device and by the driver");
    if (seen_total) seen_total->deleter(seen_total);

    ok = eg_launch(r.ctx, r.plan, NULL) == EG_OK && eg_sync(r.ctx) == EG_OK;
    ROW(ok && on_device_holds(&r, 1) && current_device() == current, "a launch gives the closed form and leaves the caller's device current");

    eg_graph* g = NULL;
    ok = zero_on(r.dy, N * sizeof(double), at, current) && eg_record_begin(r.ctx) == EG_OK && eg_launch(r.ctx, r.plan, NULL) == EG_OK &&
         eg_record_end(r.ctx, NULL, &g) == EG_OK;
    for (int k = 0; ok && k < 2; ++k)
        ok = zero_on(r.dy, N * sizeof(double), at, current) && eg_graph_launch(r.ctx, g) == EG_OK && eg_sync(r.ctx) == EG_OK && on_device_holds(&r, 1);
    ROW(ok && current_device() == current, "a graph recorded and replayed twice gives the closed form");
    eg_graph_free(r.ctx, g);

    double sum = -1.0, want_sum = 0.0;
    for (int i = 0; i < N; ++i) want_sum += axpy_want(i);
    struct tensor th;
    total_host = wrap(r.ctx, &th, &sum, 1, 1, 0, 0, 0);
    struct eg_reduce_desc rd;
    memset(&rd, 0, sizeof(rd));
    rd.struct_size = sizeof(rd);
    rd.in = r.py;
    rd.out = total;
    ok = total_host != NULL && eg_reduce(r.ctx, &rd) == EG_OK && eg_copy(r.ctx, total, total_host) == EG_OK && eg_sync(r.ctx) == EG_OK;
    ROW(ok && sum == want_sum && current_device() == current, "eg_reduce and eg_copy to the host give the exact sum");

    char name[16];
    snprintf(name, sizeof(name), "cuda:%d", at);
    uint64_t first = 0, second = 0;
    eg_event* mark = NULL;
    ok = eg_stream_new(r.ctx, name, &first) == EG_OK && eg_stream_new(r.ctx, name, &second) == EG_OK && eg_event_new(r.ctx, &mark) == EG_OK;
    ok = ok && zero_on(r.dy, N * sizeof(double), at, current) && eg_stream_use(r.ctx, first) == EG_OK && eg_launch(r.ctx, r.plan, NULL) == EG_OK &&
         eg_event_record(r.ctx, mark) == EG_OK && eg_stream_use(r.ctx, second) == EG_OK && eg_event_wait(r.ctx, mark) == EG_OK &&
         eg_reduce(r.ctx, &rd) == EG_OK && eg_copy(r.ctx, total, total_host) == EG_OK && eg_stream_sync(r.ctx, second) == EG_OK;
    ROW(ok && sum == want_sum && on_device_holds(&r, 1) && current_device() == current,
        "streams made for that device by name: a launch on one, a mark, and a reduce on the other behind it");
    ok = eg_stream_use(r.ctx, 0) == EG_OK && eg_event_free(r.ctx, mark) == EG_OK && eg_stream_free(r.ctx, first) == EG_OK &&
         eg_stream_free(r.ctx, second) == EG_OK;
    cudaStream_t raw = NULL;
    ok = ok && cudaSetDevice(at) == cudaSuccess && cudaStreamCreate(&raw) == cudaSuccess && zero_on(r.dy, N * sizeof(double), at, current);
    ok = ok && eg_stream_use(r.ctx, (uint64_t)(uintptr_t)raw) == EG_OK && eg_launch(r.ctx, r.plan, NULL) == EG_OK && eg_sync(r.ctx) == EG_OK;
    ROW(ok && on_device_holds(&r, 1) && current_device() == current, "a caller's raw stream of that device is adopted and runs the launch");
    ok = eg_stream_use(r.ctx, 0) == EG_OK && cudaSetDevice(at) == cudaSuccess && cudaStreamDestroy(raw) == cudaSuccess && cudaSetDevice(current) == cudaSuccess;

    struct seen_device seen = { 0, -1, -1 };
    struct eg_host_node_desc hd;
    memset(&hd, 0, sizeof(hd));
    hd.struct_size = sizeof(hd);
    hd.name = "sees";
    hd.fn = node_sees;
    hd.user = &seen;
    eg_host_node* node = NULL;
    const uint32_t reads = EG_ACCESS_READ;
    g = NULL;
    ok = ok && eg_host_node_new(r.ctx, &hd, &node) == EG_OK && eg_record_begin(r.ctx) == EG_OK && eg_launch(r.ctx, r.plan, NULL) == EG_OK &&
         eg_host_call(r.ctx, node, 1, &r.py, &reads) == EG_OK && eg_record_end(r.ctx, NULL, &g) == EG_OK && eg_graph_launch(r.ctx, g) == EG_OK &&
         eg_sync(r.ctx) == EG_OK;
    ROW(ok && seen.calls == 1 && seen.device == at && seen.plane_device == at && current_device() == current,
        "a host node of a replayed graph runs with that device current and sees a plane of it");
    eg_graph_free(r.ctx, g);
    eg_host_node_free(r.ctx, node);

    double ha[6] = { 1, 2, 3, 4, 5, 6 }, hb[6] = { 7, 8, 9, 10, 11, 12 }, hc[4] = { 0 };
    const double product[4] = { 58, 64, 139, 154 };    /* (2,3) @ (3,2), by hand */
    double *ga = NULL, *gb = NULL, *gc = NULL;
    ok = cudaSetDevice(at) == cudaSuccess;
    ga = dev_doubles(ha, 6), gb = dev_doubles(hb, 6), gc = dev_doubles(NULL, 4);
    ok = ok && ga && gb && gc && cudaDeviceSynchronize() == cudaSuccess && cudaSetDevice(current) == cudaSuccess;
    struct tensor ta, tb, tc;
    eg_plane *pa = wrap(r.ctx, &ta, ga, 2, 2, 3, 1, at), *pb = wrap(r.ctx, &tb, gb, 2, 3, 2, 1, at), *pc = wrap(r.ctx, &tc, gc, 2, 2, 2, 1, at);
    struct eg_gemm_desc gd = { sizeof(gd), 0, 64, 0, 2, 3, 3, 2, 2, 2 };
    eg_gemm* gemm = NULL;
    ok = ok && pa && pb && pc && eg_gemm_new(r.ctx, &gd, &gemm) == EG_OK && eg_gemm_run(r.ctx, gemm, pa, pb, pc) == EG_OK && eg_sync(r.ctx) == EG_OK &&
         cudaMemcpy(hc, gc, sizeof(hc), cudaMemcpyDeviceToHost) == cudaSuccess;
    ROW(ok && memcmp(hc, product, sizeof(hc)) == 0 && current_device() == current, "a matrix product made and run there gives the integer product");
    eg_gemm_free(r.ctx, gemm);

    eg_unit* counting = NULL;
    static struct dcount c;
    struct eg_run_report first_run, again;
    ok = load(r.ctx, dev_lib, "dcount1a", 0xDA, &counting) == EG_OK && cudaSetDevice(at) == cudaSuccess &&
         dcount_new(r.ctx, counting, 4, 0.5, &c) == EG_OK;
    int driven = ok && driver_device_of(c.dk) == at;
    for (int run = 0; ok && run < 2; ++run) {
        dcount_inputs(&c);
        ok = cudaDeviceSynchronize() == cudaSuccess && cudaSetDevice(current) == cudaSuccess && dcount_run(r.ctx, &c, run ? &again : &first_run) == EG_OK;
        for (int i = 0; ok && i < DN; ++i) ok = c.mask[i] == 1 && c.k[i] == (i % 97 == 0 ? 0.0 : c.limit[i]);
        if (ok && run == 0) ok = eg_runner_reset(r.ctx, c.runner) == EG_OK && eg_sync(r.ctx) == EG_OK && cudaSetDevice(at) == cudaSuccess;
    }
    ROW(ok && driven && first_run.compactions > 0 && first_run.reorders > 0 && again.compactions == first_run.compactions &&
            again.reorders == first_run.reorders && current_device() == current,
        "a runner over a reordering active set runs, is reset and runs again: every sample at its limit, in its own place");
    dcount_free(r.ctx, &c);

    struct eg_device_props props;
    memset(&props, 0, sizeof(props));
    props.struct_size = sizeof(props);
    int sms = 0, clock = 0, major = 0;
    struct cudaDeviceProp driver;
    ok = eg_device_props(r.ctx, at, &props) == EG_OK && cudaGetDeviceProperties(&driver, at) == cudaSuccess &&
         cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, at) == cudaSuccess &&
         cudaDeviceGetAttribute(&clock, cudaDevAttrClockRate, at) == cudaSuccess &&
         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, at) == cudaSuccess;
    ROW(ok && props.sm_count == sms && props.clock_rate_khz == clock && props.cc_major == major && strcmp(props.name, driver.name) == 0,
        "eg_device_props of that ordinal equals the CUDA runtime's attributes of it");
    eg_plane_free(r.ctx, total);
    on_device_free(&r);
    cudaFree(ga);
    cudaFree(gb);
    cudaFree(gc);
#undef ROW
}

/* Two device contexts, on @p first and @p second (one device or two): a plane or plan of one is refused by name in the other, and
 * nothing is written. */
static void refuses_other_contexts(const char* dev_lib, int first, int second, const char* tag) {
    char what[320];
#define ROW(ok_, text) (snprintf(what, sizeof(what), "%s: contexts on devices %d and %d: %s", tag, first, second, text), check((ok_), what))
    struct on_device a, b;
    int ok = on_device_new(&a, dev_lib, first, first) && on_device_new(&b, dev_lib, second, first);
    ROW(ok, "both made, each with planes of its own device and a plan");
    if (!ok) return;
    const char* foreign = "is not a live handle of this context (freed, or made by another context)";
    ROW(refused(bind(a.ctx, a.plan, b.py, a.px, a.pv, AXPY_A), EG_BAD_REQUEST, a.ctx, "eg_bind_desc.planes") && reason_has(a.ctx, foreign),
        "eg_bind of the other's plane: BAD_REQUEST");
    ROW(refused(eg_launch(a.ctx, b.plan, NULL), EG_BAD_REQUEST, a.ctx, foreign), "eg_launch of the other's plan: BAD_REQUEST");
    eg_graph* g = NULL;
    ok = eg_record_begin(a.ctx) == EG_OK;
    const int inside = ok && refused(eg_launch(a.ctx, b.plan, NULL), EG_BAD_REQUEST, a.ctx, foreign);
    ok = ok && eg_record_end(a.ctx, NULL, &g) == EG_OK && eg_graph_launch(a.ctx, g) == EG_OK && eg_sync(a.ctx) == EG_OK;
    ROW(ok && inside, "a recording refuses the other's plan and still ends");
    ROW(refused(eg_graph_launch(b.ctx, g), EG_BAD_REQUEST, b.ctx, foreign), "eg_graph_launch of the other's graph: BAD_REQUEST");
    eg_graph_free(a.ctx, g);
    ROW(refused(eg_copy(a.ctx, a.px, b.py), EG_BAD_REQUEST, a.ctx, foreign), "eg_copy into the other's plane: BAD_REQUEST (a context copies between its own planes)");
    struct eg_reduce_desc rd;
    memset(&rd, 0, sizeof(rd));
    rd.struct_size = sizeof(rd);
    rd.in = b.px;
    rd.out = a.py;
    ROW(refused(eg_reduce(a.ctx, &rd), EG_BAD_REQUEST, a.ctx, "eg_reduce_desc.in") && reason_has(a.ctx, foreign),
        "eg_reduce of the other's plane: BAD_REQUEST naming it");
    ROW(eg_sync(a.ctx) == EG_OK && eg_sync(b.ctx) == EG_OK && on_device_holds(&a, 0) && on_device_holds(&b, 0), "no refused call wrote a plane");
    if (first != second) {
        struct tensor t;
        memset(&t, 0, sizeof(t));
        eg_plane* made = NULL;
        char text[96];
        snprintf(text, sizeof(text), "a kDLCUDA plane of device %d on the context of device %d", second, first);
        made = wrap(a.ctx, &t, b.dy, 1, N, 0, 1, second);
        ROW(made == NULL && reason_has(a.ctx, text), "eg_plane_wrap of the other device's memory: refused naming both devices");
        struct DLManagedTensorVersioned* theirs = NULL;
        ok = eg_plane_dlpack(b.ctx, b.py, &theirs) == EG_OK;
        ROW(ok && refused(eg_plane_wrap(a.ctx, theirs, &made), EG_BAD_REQUEST, a.ctx, text) && made == NULL,
            "eg_plane_wrap of the other context's export: refused naming both devices");
        if (theirs) theirs->deleter(theirs);
        const int64_t four = 4;
        struct eg_plane_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.kind = EG_MEM_DEVICE;
        d.ndim = 1;
        d.dtype_code = kDLFloat;
        d.dtype_bits = 64;
        d.shape = &four;
        d.device = second;
        snprintf(text, sizeof(text), "this context's only member is device %d", first);
        ROW(refused(eg_plane_new(a.ctx, &d, &made), EG_BAD_REQUEST, a.ctx, text) && made == NULL, "eg_plane_new on the other device: refused naming the only member");
        char name[16];
        snprintf(name, sizeof(name), "cuda:%d", second);
        snprintf(text, sizeof(text), "device %d is not the context's device %d", second, first);
        uint64_t stream = 0;
        ROW(refused(eg_stream_new(a.ctx, name, &stream), EG_NOT_WRITTEN, a.ctx, text), "eg_stream_new for the other device: NOT_WRITTEN naming both");
        cudaStream_t raw = NULL;
        ok = cudaSetDevice(second) == cudaSuccess && cudaStreamCreate(&raw) == cudaSuccess && cudaSetDevice(first) == cudaSuccess;
        snprintf(text, sizeof(text), "the stream belongs to another context than device %d's primary context", first);
        ROW(ok && refused(eg_stream_use(a.ctx, (uint64_t)(uintptr_t)raw), EG_BAD_REQUEST, a.ctx, text),
            "eg_stream_use of a raw stream of the other device: refused naming the context's device");
        ok = ok && cudaSetDevice(second) == cudaSuccess && cudaStreamDestroy(raw) == cudaSuccess && cudaSetDevice(first) == cudaSuccess;
        ROW(ok && on_device_holds(&a, 0) && on_device_holds(&b, 0), "no refused call wrote a plane");
    }
    on_device_free(&a);
    on_device_free(&b);
#undef ROW
}

/* Choosing a device, on any machine with one; then the same properties across two devices, where the driver sees two. */
static void device_choice(const char* dev_lib) {
    int count = 0;
    int32_t stated = -1;
    eg_status s = EG_FAULT;
    eg_ctx* host = context(0, 0, &s);
    check(s == EG_OK && cudaGetDeviceCount(&count) == cudaSuccess && eg_device_count(host, &stated) == EG_OK && stated == count,
          "devices: eg_device_count equals the CUDA runtime's count");
    char text[128];
    eg_ctx* bad = context(EG_CTX_DEVICE, count, &s);
    snprintf(text, sizeof(text), "eg_ctx_settings.device %d: the driver sees %d device(s)", count, count);
    check(refused(s, EG_BAD_REQUEST, bad, text), "devices: a context on the first ordinal past the last is refused naming the count");
    eg_ctx_free(bad);
    bad = context(EG_CTX_DEVICE, -1, &s);
    check(refused(s, EG_BAD_REQUEST, bad, "a device ordinal is >= 0"), "devices: a context on a negative ordinal is refused by name");
    eg_ctx_free(bad);
    eg_ctx_free(host);
    follows_its_device(dev_lib, 0, 0, "one device");
    refuses_other_contexts(dev_lib, 0, 0, "one device");
    if (count < 2) {
        printf("SKIP  two devices: the rows of work and refusals across two devices need >= 2 devices (%d visible)\n", count);
    } else {
        follows_its_device(dev_lib, 1, 0, "two devices");
        follows_its_device(dev_lib, 0, 1, "two devices");
        refuses_other_contexts(dev_lib, 0, 1, "two devices");
        refuses_other_contexts(dev_lib, 1, 0, "two devices");
        held_frees_of_two_devices();
    }
    check(cudaSetDevice(0) == cudaSuccess, "devices: device 0 current again");
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <libfixture_device.so> <libfixture_unit.so>\n", argv[0]);
        return 2;
    }
    const char* dev_lib = argv[1];
    const char* host_lib = argv[2];
    static double x[N], v[2 * N], y[N], want[N];
    const double a = 1.0 / 3.0;
    for (int i = 0; i < N; ++i) {
        x[i] = 0.001 * i - 0.37;
        v[i] = 1.0 / (i + 1.0);
        v[N + i] = -0.25 * i;
    }
    for (int i = 0; i < N; ++i) want[i] = fma(a, x[i], v[i]) + (double)N * v[N + i];

    /* Contexts. */
    eg_status s = EG_OK;
    eg_ctx* host = context(0, 0, &s);
    check(s == EG_OK, "eg_ctx_new host context");
    eg_ctx* bad = context(EG_CTX_DEVICE, 99, &s);
    check(refused(s, EG_BAD_REQUEST, bad, "the driver sees"), "EG_CTX_DEVICE device 99 refused BAD_REQUEST (the driver sees fewer)");
    check(eg_ctx_free(bad) == EG_OK, "eg_ctx_free of the refused context");
    eg_ctx* ctx = context(EG_CTX_DEVICE, 0, &s);
    check(s == EG_OK, "eg_ctx_new EG_CTX_DEVICE device 0");
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    check(eg_ctx_info(ctx, &info) == EG_OK && info.device == 0 && (info.capabilities & EG_CAP_DEVICE) &&
              info.device_type == kDLCUDA && info.stream != -1 && info.stream != 0,
          "eg_ctx_info: device 0, EG_CAP_DEVICE, kDLCUDA, the context's own stream");
    check(eg_sync(host) == EG_OK && eg_sync(ctx) == EG_OK, "eg_sync on a host and an idle device context");
    check(eg_stream_use(ctx, 0) == EG_OK, "eg_stream_use 0 (eagle's own stream) on a device context");
    {   /* the device group on a host context of a door built with it */
        int32_t count = 0;
        check(eg_sync(host) == EG_OK && refused(eg_stream_use(host, 0), EG_BAD_REQUEST, host, "host-only context") &&
                  eg_device_count(host, &count) == EG_OK && count >= 1,
              "a host context of a door with the device group: eg_sync OK, eg_stream_use BAD_REQUEST (host-only context), "
              "eg_device_count OK with a count of 1 or more");
    }
    {   /* eg_device_props against the CUDA runtime's own attributes, and the derived figures against their formulas */
        struct eg_device_props p;
        memset(&p, 0, sizeof(p));
        p.struct_size = sizeof(p);
        int32_t count = 0;
        int ok = eg_device_props(host, 0, &p) == EG_OK && eg_device_count(host, &count) == EG_OK;
        int a[11];
        const enum cudaDeviceAttr attrs[11] = { cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor,
            cudaDevAttrMultiProcessorCount, cudaDevAttrWarpSize, cudaDevAttrMaxRegistersPerMultiprocessor,
            cudaDevAttrMaxRegistersPerBlock, cudaDevAttrMaxSharedMemoryPerBlock, cudaDevAttrMaxSharedMemoryPerMultiprocessor,
            cudaDevAttrClockRate, cudaDevAttrMemoryClockRate, cudaDevAttrGlobalMemoryBusWidth };
        for (int i = 0; i < 11; ++i) ok = ok && cudaDeviceGetAttribute(&a[i], attrs[i], 0) == cudaSuccess;
        struct cudaDeviceProp rp;
        ok = ok && cudaGetDeviceProperties(&rp, 0) == cudaSuccess;
        ok = ok && p.cc_major == a[0] && p.cc_minor == a[1] && p.sm_count == a[2] && p.warp_size == a[3] && p.regs_per_sm == a[4] &&
             p.regs_per_block == a[5] && p.shared_mem_per_block == a[6] && p.shared_mem_per_sm == a[7] && p.clock_rate_khz == a[8] &&
             p.memory_clock_rate_khz == a[9] && p.memory_bus_width_bits == a[10] && strcmp(p.name, rp.name) == 0;
        const double bytes = 2.0 * a[9] * 1e3 * (a[10] / 8.0);
        ok = ok && p.peak_bytes_per_s == bytes && p.fp64_ratio >= 1.0 && p.peak_flops_dp == p.peak_flops_sp / p.fp64_ratio &&
             p.ridge_flops_per_byte_sp == p.peak_flops_sp / bytes && p.ridge_flops_per_byte_dp == p.peak_flops_dp / bytes;
        if (a[0] == 6 && a[1] == 1) ok = ok && p.fp64_ratio == 32.0;    /* sm_61 runs double precision at 1/32 */
        check(ok, "eg_device_props: every raw field equals the CUDA runtime's attribute (and name); peak bandwidth, the "
                  "double-precision peak and both ridge points equal their formulas over those fields");
        struct eg_device_props small;
        memset(&small, 0x5a, sizeof(small));
        small.struct_size = 8;
        char text[96];
        snprintf(text, sizeof(text),
            "eg_device_props: size 8, this door's is %zu", sizeof(small));
        check(refused(
                  eg_device_props(host, 0, &small), EG_BAD_REQUEST, host, text)
                && small.struct_size == 8 && small.cc_major == 0x5a5a5a5a
                && refused(eg_device_props(host, count, &p), EG_BAD_REQUEST,
                    host, "the driver sees"),
            "eg_device_props: a struct of another size is refused naming both "
            "sizes and nothing is written, and an ordinal the driver does not "
            "see is refused BAD_REQUEST by name");
    }

    /* Units. */
    eg_unit *axpy = NULL, *axpy64 = NULL, *u = NULL, *fat129 = NULL, *hosted = NULL, *wide = NULL;
    check(load(ctx, dev_lib, "axpy", 0xC1, &axpy) == EG_OK && load(ctx, dev_lib, "axpy64", 0xC2, &axpy64) == EG_OK,
          "eg_unit_load axpy and axpy64 (fatbin image, module and function per unit)");
    check(load(ctx, dev_lib, "axpyhosted", 0xC7, &hosted) == EG_OK,
          "a unit with a cuda and a host record loads on a device context (its host entry is not in the library)");
    check(load(ctx, dev_lib, "axpywide", 0xC9, &wide) == EG_OK,
          "a unit of 8-byte addresses (its NSAMPLES slot UINT64) loads beside the 4-byte units of the same library");
    check(refused(load(ctx, dev_lib, "axpywrongn", 0xCA, &u), EG_BAD_REQUEST, ctx,
              "unit 'axpywrongn' slot 4 ('n'): the sample count of a unit of 4-byte addresses is UINT32") && u == NULL,
          "a unit of 4-byte addresses with a UINT64 NSAMPLES slot is refused BAD_REQUEST naming the slot and the width");
    check(refused(load(ctx, dev_lib, "axpytwocuda", 0xC8, &u), EG_BAD_REQUEST, ctx,
              "unit 'axpytwocuda' has two target records of key 'cuda'") && u == NULL,
          "a unit with two cuda records is refused BAD_REQUEST on a device context naming the unit and the key");
    {
        eg_plan *wide_plan = NULL, *big = NULL;
        check(refused(plan_n(ctx, axpy, EG_STRUCTURE_DEVICE, (int64_t)1 << 32, 0, NULL, NULL, &big), EG_BAD_REQUEST, ctx,
                  "unit 'axpy': n_samples 4294967296 is above 4294967295, the most its 32-bit NSAMPLES uniform counts") && big == NULL,
              "a device plan of a unit that reads NSAMPLES over 2^32 - 1 samples is refused BAD_REQUEST naming the uniform");
        check(plan_n(ctx, axpy, EG_STRUCTURE_DEVICE, ((int64_t)1 << 32) - 1, 0, NULL, NULL, &big) == EG_OK && eg_plan_free(ctx, big) == EG_OK,
              "a device plan of a unit that reads NSAMPLES over 2^32 - 1 samples is made (unbound)");
        check(plan_n(ctx, wide, EG_STRUCTURE_DEVICE, (int64_t)1 << 32, 0, NULL, NULL, &wide_plan) == EG_OK && eg_plan_free(ctx, wide_plan) == EG_OK,
              "a device plan of a unit of 8-byte addresses over 2^32 samples is made (unbound): its NSAMPLES slot holds the count");
    }
    check(refused(load(ctx, dev_lib, "nofn", 0xC5, &u), EG_FAULT, ctx, "lacks the function 'missing'"),
          "a device function the image lacks: FAULT naming it");
    check(refused(load(ctx, dev_lib, "noimg", 0xC6, &u), EG_FAULT, ctx, "lacks its device image 'absent__image'"),
          "a device image symbol the library lacks: FAULT naming it");
    /* R4: the driver's own answer to the image, mapped. The images are nvcc 12.9's; this driver may be older. */
    check(refused(load(ctx, dev_lib, "ptx129", 0xE2, &u), EG_BAD_REQUEST, ctx, "newer driver") && reason_has(ctx, "PTX 8.8") &&
              reason_has(ctx, "nvcc 12.9"),
          "a PTX-only image newer than the driver: BAD_REQUEST naming 'newer driver', 'PTX 8.8' and the compiler");
    check(refused(load(ctx, dev_lib, "otherarch", 0xE3, &u), EG_BAD_REQUEST, ctx, "no machine code"),
          "a fatbin with code for another architecture only and no PTX on this device: BAD_REQUEST naming 'no machine code'");
    check(load(ctx, dev_lib, "fat129", 0xE1, &fat129) == EG_OK, "eg_unit_load fat129 (nvcc 12.9 fatbin, this device's code and PTX)");
    eg_unit* on_host = NULL;
    check(load(host, dev_lib, "axpy", 0xC1, &on_host) == EG_OK, "eg_unit_load axpy on a host context (no image loaded)");
    eg_plan* p = NULL;
    check(refused(plan(host, on_host, EG_STRUCTURE_DEVICE, 0, NULL, NULL, &p), EG_BAD_REQUEST, host, "host-only context"),
          "structure DEVICE on a host-only context refused BAD_REQUEST");

    /* Device planes. */
    double *dx = NULL, *dv = NULL, *dy = NULL;
    check(cudaMalloc((void**)&dx, sizeof(x)) == cudaSuccess && cudaMalloc((void**)&dv, sizeof(v)) == cudaSuccess &&
              cudaMalloc((void**)&dy, sizeof(y)) == cudaSuccess &&
              cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dv, v, sizeof(v), cudaMemcpyHostToDevice) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess,
          "device buffers for x, v, y");
    struct tensor tx, tv, ty, tother, thost;
    eg_plane* px = wrap(ctx, &tx, dx, 1, N, 0, 1, 0);
    eg_plane* pv = wrap(ctx, &tv, dv, 2, 2, N, 1, 0);
    eg_plane* py = wrap(ctx, &ty, dy, 1, N, 0, 1, 0);
    check(px && pv && py, "eg_plane_wrap kDLCUDA planes of the context's device");
    eg_plane* other = NULL;
    memset(&tother, 0, sizeof(tother));
    tother.shape[0] = N;
    tother.managed.version.major = DLPACK_MAJOR_VERSION;
    tother.managed.dl_tensor.data = dy;
    tother.managed.dl_tensor.device.device_type = kDLCUDA;
    tother.managed.dl_tensor.device.device_id = 1;
    tother.managed.dl_tensor.ndim = 1;
    tother.managed.dl_tensor.dtype.code = kDLFloat;
    tother.managed.dl_tensor.dtype.bits = 64;
    tother.managed.dl_tensor.dtype.lanes = 1;
    tother.managed.dl_tensor.shape = tother.shape;
    check(refused(eg_plane_wrap(ctx, &tother.managed, &other), EG_BAD_REQUEST, ctx, "on the context of device 0"),
          "a kDLCUDA plane of another device refused BAD_REQUEST");
    eg_plane* hy = wrap(ctx, &thost, y, 1, N, 0, 0, 0);

    /* Launches against the plain-C oracle. */
    const int64_t base[2] = { 0, 300 }, count[2] = { 300, N - 300 };
    struct { eg_unit* unit; int64_t parts; const char* what; } runs[6] = {
        { axpy, 0, "axpy, DEVICE whole, eagle's block" },
        { axpy, 2, "axpy, DEVICE (0,300),(300,700)" },
        { fat129, 0, "fat129 (nvcc 12.9 fatbin), DEVICE whole" },
        { hosted, 0, "axpyhosted (a cuda and a host record: the device reads the cuda one), DEVICE whole" },
        { wide, 0, "axpywide (8-byte addresses, a UINT64 sample count) in the process of the 4-byte units, DEVICE whole" },
        { axpy64, 0, "axpy64, DEVICE whole, the meta's block 64" },
    };
    for (int r = 0; r < 6; ++r) {
        memset(y, 0, sizeof(y));
        cudaMemset(dy, 0, sizeof(y));
        cudaDeviceSynchronize();
        uint64_t tiles = 7;
        s = plan(ctx, runs[r].unit, EG_STRUCTURE_DEVICE, runs[r].parts, runs[r].parts ? base : NULL,
                 runs[r].parts ? count : NULL, &p);
        if (s == EG_OK) s = bind(ctx, p, py, px, pv, a);
        if (s == EG_OK) s = eg_launch(ctx, p, &tiles);
        if (s == EG_OK) s = eg_sync(ctx);
        if (s != EG_OK) reason_has(ctx, "(the launch was refused)");
        cudaMemcpy(y, dy, sizeof(y), cudaMemcpyDeviceToHost);
        char what[160];
        snprintf(what, sizeof(what), "%s: launch, eg_sync, tiles 0, y bitwise == the plain-C oracle", runs[r].what);
        check(s == EG_OK && tiles == 0 && memcmp(y, want, sizeof(y)) == 0, what);
        if (r < 5) eg_plan_free(ctx, p);
    }

    /* Binding and operation refusals (p: the axpy64 DEVICE plan, bound). */
    eg_plan* hp = NULL;
    check(plan(ctx, axpy, EG_STRUCTURE_DEVICE, 0, NULL, NULL, &hp) == EG_OK &&
              refused(bind(ctx, hp, hy, px, pv, a), EG_BAD_REQUEST, ctx, "a host plane in a DEVICE plan"),
          "a host plane in a DEVICE plan refused BAD_REQUEST");
    eg_plan_free(ctx, hp);
    eg_unit* axpb = NULL;
    check(load(ctx, host_lib, "axpb", 0xA1, &axpb) == EG_OK, "eg_unit_load axpb (host fixture) on the device context");
    check(plan(ctx, axpb, EG_STRUCTURE_HOST_TEAM, 0, NULL, NULL, &hp) == EG_OK &&
              refused(bind(ctx, hp, py, px, NULL, a), EG_BAD_REQUEST, ctx, "a device plane in a host plan"),
          "a device plane in a host plan refused BAD_REQUEST");
    eg_plan_free(ctx, hp);
    segmented_team_branch_row(ctx, host_lib);
    copy_across(ctx);
    driver_default_stream_row(ctx, EG_STREAM_DRIVER_DEFAULT,
        "EG_STREAM_DRIVER_DEFAULT: a copy on the driver's default stream waits for the caller's work queued there, then reads and writes");
    driver_default_stream_row(ctx, 0, "no stream in scope: a copy stands in the driver's default stream, behind the caller's work queued there");
    open_capture_question(ctx);
    open_capture_entries(ctx, dev_lib);
    open_capture_frees(ctx, dev_lib);
    held_frees_of_two_threads(ctx);
    stream_freed_by_another_thread(ctx);
    open_capture_scopes(ctx, dev_lib);
    open_capture_other_kind(ctx, dev_lib);
    open_capture_makers(ctx, dev_lib);
    open_capture_working_memory(ctx);
    queued_replay_outlives_graph(ctx);
    context_closed_with_all_live(ctx, dev_lib);
    planes_beside_streams(ctx);
    device_streams(ctx, host);
    device_events(ctx, host);
    device_scans(ctx);
    device_compactions(ctx);
    device_orders(ctx);
    device_reorders(ctx);
    device_diff_leaves(ctx);
    device_narrow_types(ctx);
    struct eg_reduce_desc rd;
    memset(&rd, 0, sizeof(rd));
    rd.struct_size = sizeof(rd);
    rd.in = py;
    rd.out = hy;
    check(refused(eg_reduce(ctx, &rd), EG_BAD_REQUEST, ctx, "both sides"), "eg_reduce of a device plane into a host plane: BAD_REQUEST (one side per operation)");
    struct eg_runner_desc rn;
    memset(&rn, 0, sizeof(rn));
    rn.struct_size = sizeof(rn);
    rn.n_plans = 1;
    rn.plans = &p;
    rn.max_steps = 1;
    eg_runner* runner = NULL;
    check(refused(eg_runner_new(ctx, &rn, &runner), EG_BAD_REQUEST, ctx, "has no finish") && runner == NULL,
          "eg_runner_new over a DEVICE plan without a finish: BAD_REQUEST (the device runner checks as the host one)");
    eg_graph* g = NULL;
    check(eg_record_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK &&
              eg_graph_free(ctx, g) == EG_OK,
          "recording a DEVICE launch: captured, eg_record_end and eg_graph_free OK");
    check(eg_record_begin(ctx) == EG_OK && refused(bind(ctx, p, py, px, pv, a), EG_BAD_REQUEST, ctx, "eg_bind while recording") &&
              eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_free(ctx, g) == EG_OK,
          "eg_bind inside a DEVICE recording is refused BAD_REQUEST by name; the recording still ends");
    free_while_recording(ctx, dev_lib, p);

    /* DEVICE units refused by name (no device image), and the features a DEVICE plan now takes: a thread box and a
     * BANDED scalar type (their pairs run in device_features_test). */
    struct { const char* name; uint8_t byte; const char* reason; } rows[8] = {
        { "boxdev", 0xC3, NULL },
        { "banded", 0xC4, NULL },
        { "count1", 0xD1, "the unit has no device image" },   /* a fixed-step finish runs on a device */
        { "count1a", 0xE1, "the unit has no device image" },
        { "samples", 0x91, "the unit has no device image" },
        { "keyed", 0x68, "the unit has no device image" },
        { "cells", 0x67, "the unit has no device image" },
        { "axpb", 0xA1, "the unit has no device image" },
    };
    for (int r = 0; r < 8; ++r) {
        eg_unit* unit = NULL;
        const char* path = r < 2 ? dev_lib : host_lib;
        s = load(ctx, path, rows[r].name, rows[r].byte, &unit);
        char what[160];
        eg_plan* made = NULL;
        if (rows[r].reason == NULL) {
            snprintf(what, sizeof(what), "DEVICE plan of %s accepted", rows[r].name);
            check(s == EG_OK && plan(ctx, unit, EG_STRUCTURE_DEVICE, 0, NULL, NULL, &made) == EG_OK && eg_plan_free(ctx, made) == EG_OK, what);
        } else {
            snprintf(what, sizeof(what), "DEVICE plan of %s refused NOT_WRITTEN: %s", rows[r].name, rows[r].reason);
            check(s == EG_OK && refused(plan(ctx, unit, EG_STRUCTURE_DEVICE, 0, NULL, NULL, &hp), EG_NOT_WRITTEN, ctx, rows[r].reason),
                  what);
        }
        eg_unit_free(ctx, unit);
    }

    one_member(ctx);
    made_planes(ctx, dev_lib);
    set_count_device(ctx, dev_lib);
    lookup_device(ctx, dev_lib);
    figures_device(ctx, dev_lib);
    host_steps_in_graph(ctx, dev_lib, host_lib);
    host_nodes_device(ctx, dev_lib);
    host_device_copies(ctx, dev_lib);
    wrapped_cuda_host_tensor(ctx);
    host_kernel_between_segments(ctx, dev_lib, host_lib);
    staged_copies(ctx, host_lib);
    staged_copy_holds(ctx);
    child_graphs_device(ctx, dev_lib);
    staged_copy_places(ctx, dev_lib, host_lib);
    device_block_and_capacity(ctx, dev_lib);
    checked_units_device(ctx, dev_lib);
    checked_run_device(ctx, dev_lib);
    checked_replay_device(ctx, dev_lib);
    checked_refusal_device(ctx, dev_lib);
    cell_rows_device(ctx, dev_lib);
    recorded_companion_device(ctx, dev_lib);
    recorded_cells_device(ctx, dev_lib);
    recorded_split_device(ctx, dev_lib);
    library_info_device(ctx);
    stage_once_device(ctx, dev_lib);
    stage_winners_device(ctx, dev_lib);
    stage_fill_device(ctx, dev_lib);
    describe_recording_device(ctx);
    team_stage_cell_device(ctx, dev_lib);
    recorded_team_split_device(ctx, dev_lib);
    split_partial_device(ctx, dev_lib);
    split_host_plan_device(ctx, dev_lib);
    recorded_scatter_device(ctx, dev_lib);
    recorded_prefix_cells_device(ctx, dev_lib);
    reset_device(ctx, dev_lib);
    device_choice(dev_lib);
    step_graph_device(ctx, dev_lib);
    step_graph_positions_device(ctx, dev_lib);
    while_control_device(ctx, dev_lib);
    report_device(ctx, dev_lib);
    check_segmented_device(ctx, dev_lib);
    check_segmented_twin_device(ctx, dev_lib, "32", 0xA0, "with int32 class slots");
    check_segmented_twin_device(ctx, dev_lib, "64", 0xB0, "stating block 64");
    alloc_under_capture_rows(ctx);
    check_auto_device(ctx, dev_lib);
    fast_entries(ctx, dev_lib);
    persist_rows(ctx, dev_lib);
    graph_builder_device(dev_lib);

    /* The host still runs on a device context. */
    static double hx[N], hyv[N];
    for (int i = 0; i < N; ++i) hx[i] = x[i];
    struct tensor thx, thy;
    eg_plane* phx = wrap(ctx, &thx, hx, 1, N, 0, 0, 0);
    eg_plane* phy = wrap(ctx, &thy, hyv, 1, N, 0, 0, 0);
    eg_plane* hplanes[2] = { phy, phx };
    const int32_t hslots[2] = { 0, 1 }, huslots[2] = { 2, 3 };
    const double b = 0.5;
    const eg_value_kind hkinds[2] = { EG_VALUE_REAL, EG_VALUE_REAL };
    const eg_value hvalues[2]     = { { .r = a }, { .r = b } };
    struct eg_bind_desc hb;
    memset(&hb, 0, sizeof(hb));
    hb.struct_size = sizeof(hb);
    hb.n_planes = 2;
    hb.plane_slots = hslots;
    hb.planes = hplanes;
    hb.n_uniforms = 2;
    hb.uniform_slots = huslots;
    hb.uniform_kinds  = hkinds;
    hb.uniform_values = hvalues;
    s = plan(ctx, axpb, EG_STRUCTURE_HOST_TEAM, 0, NULL, NULL, &hp);
    if (s == EG_OK) s = eg_bind(ctx, hp, &hb);
    if (s == EG_OK) s = eg_launch(ctx, hp, NULL);
    int same = 1;
    for (int i = 0; i < N; ++i) same &= hyv[i] == a * hx[i] + b;
    check(s == EG_OK && same, "axpb HOST_TEAM with host planes on the device context: y == a * x + b");

    alloc_planes(ctx, host, axpy, x, v, want, a);
    check_close_with_device_export();

    fft_values(ctx, 1);
    fft_adjoint(ctx, 1);
    fft_in_place(ctx, 1);
    fft_recorded(ctx, 1);
    fft_refusals(ctx, 1);
    fft_cross(ctx, host);

    /* Freeing with live handles: modules unloaded, stream destroyed, the primary context released. */
    check(eg_unit_free(ctx, axpy) == EG_OK && eg_unit_free(ctx, axpy64) == EG_OK && eg_unit_free(ctx, axpb) == EG_OK && eg_unit_free(ctx, hosted) == EG_OK && eg_unit_free(ctx, wide) == EG_OK &&
              eg_plane_free(ctx, px) == EG_OK,
          "eg_unit_free and eg_plane_free while plans still hold them");
    check(eg_ctx_free(ctx) == EG_OK && eg_ctx_free(host) == EG_OK, "eg_ctx_free of the device context with live handles");
    cudaFree(dx);
    cudaFree(dv);
    cudaFree(dy);
    printf("%s: %d check(s) failed\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
