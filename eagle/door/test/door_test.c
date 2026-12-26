/* SPDX-License-Identifier: Apache-2.0 */

/*
 * The door's first proof, in C11: load the fixture unit library through the
 * door, run y = a*x + b under HOST_TEAM whole, HOST_TEAM over two partitions
 * and HOST_SERIAL, and require every result BITWISE equal to a*x + b computed
 * here and to each other; then the refusals. Prints PASS/FAIL per check and
 * exits non-zero on any failure.
 *
 * Usage: door_test <fixture> <fixture: wrong size> <fixture: no size block>
 * The alternate fixture library (libfixture_alt.so) and the wide one (libfixture_wide.so, the fixture unit library built at
 * an address width of 8 bytes) are read from the directory of <fixture>.
 */
#define _POSIX_C_SOURCE 200809L
/* macOS hides dlopen's RTLD_NOLOAD under a strict POSIX request unless its own extensions are asked for too */
#define _DARWIN_C_SOURCE
/* glibc declares dl_iterate_phdr (the count of libraries the door holds) only under its own extensions */
#define _GNU_SOURCE

#include "door_layout.h"
#include "eagle/door/eg_door.h"
#include "eagle/exec/HostTableAbi.h"
#include "plugin/dlpack.h"
#include "seg_model.h"

#ifndef EG_TEST_DIR
#define EG_TEST_DIR "test" /* the directory of the recorded decisions; the Makefile gives its absolute path */
#endif

#include <dlfcn.h>
#ifdef __APPLE__
#include <malloc/malloc.h>
#else
#include <malloc.h>
#endif
#ifdef __linux__
#include <dirent.h>
#include <link.h>
#endif
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* The interface, checked when this file compiles: one counter per door, no
 * minor counter, and every struct that crosses the door starts with its
 * uint32_t size word. */
_Static_assert(EG_DOOR_VERSION_MAJOR == 11u, "the run door is major 11");
#define STARTS_WITH_SIZE(T)                                                    \
    _Static_assert(offsetof(struct T, struct_size) == 0                        \
            && _Generic(((struct T*)0)->struct_size, uint32_t: 1, default: 0), \
        #T " starts with uint32_t struct_size")
STARTS_WITH_SIZE(eg_unit_load_desc);
STARTS_WITH_SIZE(eg_ctx_settings);
STARTS_WITH_SIZE(eg_ctx_info);
STARTS_WITH_SIZE(eg_library_info);
STARTS_WITH_SIZE(eg_plan_desc);
STARTS_WITH_SIZE(eg_bind_desc);
STARTS_WITH_SIZE(eg_step_graph);
STARTS_WITH_SIZE(eg_runner_desc);
STARTS_WITH_SIZE(eg_run_report);
STARTS_WITH_SIZE(eg_runner_figures);
STARTS_WITH_SIZE(eg_entry_figures);
STARTS_WITH_SIZE(eg_plan_counters);
STARTS_WITH_SIZE(eg_reduce_desc);
STARTS_WITH_SIZE(eg_scan_desc);
STARTS_WITH_SIZE(eg_compact_desc);
STARTS_WITH_SIZE(eg_order_desc);
STARTS_WITH_SIZE(eg_reorder_desc);
STARTS_WITH_SIZE(eg_cond_desc);
STARTS_WITH_SIZE(eg_device_props);
STARTS_WITH_SIZE(eg_plane_desc);
STARTS_WITH_SIZE(eg_fft_desc);
STARTS_WITH_SIZE(eg_gemm_desc);
STARTS_WITH_SIZE(eg_host_node_desc);
STARTS_WITH_SIZE(eg_node_vjp);
STARTS_WITH_SIZE(eg_record_end_desc);
STARTS_WITH_SIZE(eg_graph_reverse_desc);
STARTS_WITH_SIZE(eg_graph_node);
STARTS_WITH_SIZE(eg_graph_edge);
STARTS_WITH_SIZE(eg_graph_description);
STARTS_WITH_SIZE(eg_unit_ref);
STARTS_WITH_SIZE(eg_unit_stage);
STARTS_WITH_SIZE(eg_unit_meta);
STARTS_WITH_SIZE(eg_library_meta);

static int failures = 0;
/* A build fact, read once from the door (main): the library carries the device group, so it answers the device calls and
 * refuses a device context for want of a device, where a door without it refuses them NOT_WRITTEN. */
static int device_group = 0;
static const char* library_path = NULL;
/* The bits of the control planes (steps word, class plane) of the units of library_path: 64, or 32 over the index32 library. */
static int index_bits = 64;

/* Opens every row's name while the rows run a second time over another library (empty otherwise). */
static const char* row_prefix = "";

static void check(int ok, const char* what) {
    printf("%s  %s%s\n", ok ? "PASS" : "FAIL", row_prefix, what);
    if (!ok) ++failures;
}

/* Every thread a row starts goes through here and prints a THREAD line naming
 * the row: test/tsan.sh runs this file under the thread sanitizer and counts
 * the rows those lines name against the rows that call start_thread. */
#define start_thread(thread, run, arg)                                         \
    start_thread_of(__func__, thread, run, arg)
static int start_thread_of(
    const char* row, pthread_t* thread, void* (*run)(void*), void* arg)
{
    printf("THREAD  %s\n", row);
    return pthread_create(thread, NULL, run, arg);
}

/* ---- DLPack tensors over test-owned buffers ------------------------------ */

struct tensor {
    struct DLManagedTensorVersioned managed;
    int64_t shape[3];
    int deleted; /* how many times the deleter ran */
};

static void count_delete(struct DLManagedTensorVersioned* self) {
    ((struct tensor*)self->manager_ctx)->deleted += 1;
}

static void tensor_init(struct tensor* t, void* data, int64_t n, uint8_t bits) {
    memset(t, 0, sizeof(*t));
    t->shape[0] = n;
    t->managed.version.major = DLPACK_MAJOR_VERSION;
    t->managed.version.minor = DLPACK_MINOR_VERSION;
    t->managed.manager_ctx = t;
    t->managed.deleter = count_delete;
    t->managed.dl_tensor.data = data;
    t->managed.dl_tensor.device.device_type = kDLCPU;
    t->managed.dl_tensor.ndim = 1;
    t->managed.dl_tensor.dtype.code = kDLFloat;
    t->managed.dl_tensor.dtype.bits = bits;
    t->managed.dl_tensor.dtype.lanes = 1;
    t->managed.dl_tensor.shape = t->shape;
}

/* ---- door helpers -------------------------------------------------------- */

static eg_ctx* make_ctx(void) {
    struct eg_ctx_settings s;
    memset(&s, 0, sizeof(s));
    s.struct_size = sizeof(s);
    s.abi_major = EG_DOOR_VERSION_MAJOR;
    eg_ctx* ctx = NULL;
    return eg_ctx_new(&s, &ctx) == EG_OK ? ctx : NULL;
}

static int reason_has(eg_ctx* ctx, const char* needle);
static void* fenced_tail(size_t bytes);
static void unfence(void* tail, size_t bytes);
static int refused_size(
    eg_ctx* ctx, const char* what, uint32_t given, size_t door);

static eg_status load_from(eg_ctx* ctx, const char* path, const char* name,
    uint8_t digest_byte, eg_unit** out)
{
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = name;
    memset(ref.digest, digest_byte, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path        = path;
    d.unit = &ref;
    return eg_unit_load(ctx, &d, out);
}

static eg_status load(
    eg_ctx* ctx, const char* name, uint8_t digest_byte, eg_unit** out)
{
    return load_from(ctx, library_path, name, digest_byte, out);
}

/* The path of the wide fixture library: the fixture unit library built at an address width of 8 bytes, beside <fixture>. */
static const char* wide_library(void) {
    static char path[4096];
    const char* slash = strrchr(library_path, '/');
    const size_t head = slash ? (size_t)(slash - library_path) + 1 : 0;
    snprintf(path, sizeof(path), "%.*slibfixture_wide.so", (int)head, library_path);
    return path;
}

/* The path of the index32 fixture library: the fixture unit library whose control planes are int32, beside <fixture>. */
static const char* index32_library(void) {
    static char path[4096];
    const char* slash = strrchr(library_path, '/');
    const size_t head = slash ? (size_t)(slash - library_path) + 1 : 0;
    snprintf(path, sizeof(path), "%.*slibfixture_index32.so", (int)head, library_path);
    return path;
}

static eg_status plan(eg_ctx* ctx, eg_unit* unit, eg_structure structure, int64_t n,
                      int64_t n_parts, const int64_t* base, const int64_t* count, eg_plan** out) {
    struct eg_plan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.unit = unit;
    d.structure = structure;
    d.n_samples = n;
    d.n_partitions = n_parts;
    d.part_base = base;
    d.part_count = count;
    return eg_plan_new(ctx, &d, out);
}

/* Bind y (slot 0) and x (slot 1) as planes, a (slot 2) and b (slot 3) as uniforms. */
static eg_status bind(eg_ctx* ctx, eg_plan* p, eg_plane* y, eg_plane* x, const double* a,
                      const double* b) {
    const int32_t plane_slots[2] = { 0, 1 };
    eg_plane* const planes[2] = { y, x };
    const int32_t uniform_slots[2] = { 2, 3 };
    const eg_value_kind kinds[2]   = { EG_VALUE_REAL, EG_VALUE_REAL };
    const eg_value values[2]       = { { .r = *a }, { .r = *b } };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 2;
    d.n_uniforms = 2;
    d.plane_slots = plane_slots;
    d.planes = planes;
    d.uniform_slots = uniform_slots;
    d.uniform_kinds  = kinds;
    d.uniform_values = values;
    return eg_bind(ctx, p, &d);
}

/* Run the unit under one plan shape into y; returns the launch status. */
static eg_status run_into(eg_ctx* ctx, eg_unit* unit, eg_structure structure, int64_t n,
                          int64_t n_parts, const int64_t* base, const int64_t* count,
                          double* x, double* y, struct tensor* tx, struct tensor* ty) {
    const double a = 2.0, b = -1.5;
    eg_plane *px = NULL, *py = NULL;
    eg_plan* p = NULL;
    tensor_init(tx, x, n, 64);
    tensor_init(ty, y, n, 64);
    eg_status s = eg_plane_wrap(ctx, &tx->managed, &px);
    if (s == EG_OK) s = eg_plane_wrap(ctx, &ty->managed, &py);
    if (s == EG_OK) s = plan(ctx, unit, structure, n, n_parts, base, count, &p);
    if (s == EG_OK) s = bind(ctx, p, py, px, &a, &b);
    uint64_t tiles = 0;
    if (s == EG_OK) s = eg_launch(ctx, p, &tiles);
    /* the caller drops its references first: the plan still holds the planes */
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, py);
    if (tx->deleted != 0 || ty->deleted != 0) s = EG_FAULT;
    eg_plan_free(ctx, p);
    return s;
}

/* ---- the oracle ---------------------------------------------------------- */

static void oracle(eg_ctx* ctx, eg_unit* unit, int64_t n, int64_t split, const char* label) {
    double* x = malloc(sizeof(double) * (size_t)n);
    double* want = malloc(sizeof(double) * (size_t)n);
    double* whole = calloc((size_t)n, sizeof(double));
    double* parted = calloc((size_t)n, sizeof(double));
    double* serial = calloc((size_t)n, sizeof(double));
    const double a = 2.0, b = -1.5;
    for (int64_t i = 0; i < n; ++i) {
        x[i] = (double)((i * 7919) % 1000) / 37.0 - 13.0;
        want[i] = a * x[i] + b;
    }
    const int64_t base[2] = { 0, split }, count[2] = { split, n - split };
    struct tensor tx[3], ty[3];
    char what[160];
    snprintf(what, sizeof(what), "%s: HOST_TEAM whole launches", label);
    check(run_into(ctx, unit, EG_STRUCTURE_HOST_TEAM, n, 0, NULL, NULL, x, whole, &tx[0], &ty[0]) == EG_OK, what);
    snprintf(what, sizeof(what), "%s: HOST_TEAM partitions (0,%lld),(%lld,%lld) launch", label,
             (long long)split, (long long)split, (long long)(n - split));
    check(run_into(ctx, unit, EG_STRUCTURE_HOST_TEAM, n, 2, base, count, x, parted, &tx[1], &ty[1]) == EG_OK, what);
    snprintf(what, sizeof(what), "%s: HOST_SERIAL launches", label);
    check(run_into(ctx, unit, EG_STRUCTURE_HOST_SERIAL, n, 0, NULL, NULL, x, serial, &tx[2], &ty[2]) == EG_OK, what);
    const size_t bytes = sizeof(double) * (size_t)n;
    snprintf(what, sizeof(what), "%s: whole bitwise == a*x+b", label);
    check(memcmp(whole, want, bytes) == 0, what);
    snprintf(what, sizeof(what), "%s: whole bitwise == partitioned", label);
    check(memcmp(whole, parted, bytes) == 0, what);
    snprintf(what, sizeof(what), "%s: whole bitwise == HOST_SERIAL", label);
    check(memcmp(whole, serial, bytes) == 0, what);
    int once = 1;
    for (int i = 0; i < 3; ++i) once = once && tx[i].deleted == 1 && ty[i].deleted == 1;
    snprintf(what, sizeof(what), "%s: each deleter ran exactly once, at plan free", label);
    check(once, what);
    free(x), free(want), free(whole), free(parted), free(serial);
}

/* ---- a rebuilt library is read afresh ------------------------------------ */

/* Copy the file @p from to @p to; 1 when every byte arrived. */
static int copy_file(const char* from, const char* to) {
    FILE* in = fopen(from, "rb");
    FILE* out = fopen(to, "wb");
    char buf[65536];
    size_t got = 0;
    int ok = in != NULL && out != NULL;
    while (ok && (got = fread(buf, 1, sizeof(buf), in)) > 0) ok = fwrite(buf, 1, got, out) == got;
    if (in != NULL) fclose(in);
    if (out != NULL && fclose(out) != 0) ok = 0;
    return ok;
}

#ifdef __linux__
static int count_one_image(struct dl_phdr_info* info, size_t size, void* total) {
    (void)size;
    if (strncmp(info->dlpi_name, "/proc/self/fd/", 14) == 0) ++*(int*)total;
    return 0;
}
#endif

/* The libraries the door holds open (Linux names each by its descriptor); -1: not countable here. */
static int door_images(void) {
#ifdef __linux__
    int total = 0;
    dl_iterate_phdr(count_one_image, &total);
    return total;
#else
    return -1;
#endif
}

/* The descriptors this process holds open (Linux); -1: not countable here. */
static int open_descriptors(void) {
#ifdef __linux__
    DIR* d = opendir("/proc/self/fd");
    int total = 0;
    if (d == NULL) return -1;
    while (readdir(d) != NULL) ++total;
    closedir(d);
    return total;
#else
    return -1;
#endif
}

/* Launch @p unit (axpb) over four samples with a = 2, b = 1 and put y[0..3] in @p y. */
static eg_status launch_axpb4(eg_ctx* ctx, eg_unit* unit, double* y) {
    double x[4] = { 1.0, 2.0, 3.0, 4.0 };
    const double a = 2.0, b = 1.0;
    struct tensor tx, ty;
    eg_plane *px = NULL, *py = NULL;
    eg_plan* p = NULL;
    tensor_init(&tx, x, 4, 64);
    tensor_init(&ty, y, 4, 64);
    eg_status s = eg_plane_wrap(ctx, &tx.managed, &px);
    if (s == EG_OK) s = eg_plane_wrap(ctx, &ty.managed, &py);
    if (s == EG_OK) s = plan(ctx, unit, EG_STRUCTURE_HOST_SERIAL, 4, 0, NULL, NULL, &p);
    if (s == EG_OK) s = bind(ctx, p, py, px, &a, &b);
    uint64_t tiles = 0;
    if (s == EG_OK) s = eg_launch(ctx, p, &tiles);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, py);
    eg_plan_free(ctx, p);
    return s;
}

/* Library A is loaded from a path, then another library (same unit name, other digest, other values) replaces the file
 * there by rename: a second load from that path reads the new file, and the first unit keeps its own library. */
/* What the destructor of a unit library finds when it runs: the status of a door call made on the context it was freed on. */
struct unload_probe {
    eg_ctx* ctx;
    eg_status status;
};

static void unload_hook(void* user) {
    struct unload_probe* probe = (struct unload_probe*)user;
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    probe->status = eg_ctx_info(probe->ctx, &info);
}

/* The lock rule: a unit library's static destructor runs after the context's lock is open, so it may call the door. */
static void check_unload_outside_lock(eg_ctx* ctx) {
    struct unload_probe probe = { ctx, EG_FAULT };
    eg_unit* unit = NULL;
    char dir[] = "/tmp/eg_door_unload_XXXXXX";                   // a copy of its own: no other unit of the test keeps the library open
    char copy[256];
    check(mkdtemp(dir) != NULL, "unload: a temporary directory");
    snprintf(copy, sizeof(copy), "%s/lib.so", dir);
    check(copy_file(library_path, copy), "unload: a copy of the fixture library");
    const char* saved = library_path;
    library_path = copy;
    check(load(ctx, "axpb", 0xA1, &unit) == EG_OK && unit != NULL, "unload: the unit loads");
    void* held = dlopen(library_path, RTLD_LAZY | RTLD_NOLOAD);
    void (**hook)(void*) = held ? (void (**)(void*))dlsym(held, "fixture_unload_hook") : NULL;
    void** arg = held ? (void**)dlsym(held, "fixture_unload_arg") : NULL;
    check(hook != NULL && arg != NULL, "unload: the loaded library exports its destructor's hook");
    if (hook != NULL && arg != NULL) {
        *hook = unload_hook;
        *arg = &probe;
    }
    if (held != NULL) dlclose(held);
    eg_unit_free(ctx, unit);
    check(probe.status == EG_OK, "unload: a unit library's destructor runs with the context's lock open (a door call from it is served)");
    library_path = saved;
    remove(copy);
    rmdir(dir);
}

static void check_fresh_load(eg_ctx* ctx) {
    char dir[] = "/tmp/eg_door_fresh_XXXXXX";
    char alt[4096], live[256], next[256], same[256];
    const char* slash = strrchr(library_path, '/');
    const size_t head = slash ? (size_t)(slash - library_path) + 1 : 0;
    snprintf(alt, sizeof(alt), "%.*slibfixture_alt.so", (int)head, library_path);
    check(mkdtemp(dir) != NULL, "fresh load: a temporary directory");
    snprintf(live, sizeof(live), "%s/lib.so", dir);
    snprintf(next, sizeof(next), "%s/lib.so.new", dir);
    snprintf(same, sizeof(same), "%s/same.so", dir);
    check(copy_file(library_path, live) && copy_file(alt, next) && copy_file(library_path, same),
          "fresh load: library A at the path, library B beside it, and a copy of A for the twice-loaded row");
    const char* saved = library_path;
    const double want_a[4] = { 3.0, 5.0, 7.0, 9.0 }, want_b[4] = { 4.0, 6.0, 8.0, 10.0 };
    double ya[4] = { 0 }, yb[4] = { 0 }, yheld[4] = { 0 };
    eg_unit *ua = NULL, *ub = NULL, *stale = NULL;
    library_path = live;
    check(load(ctx, "axpb", 0xA1, &ua) == EG_OK && launch_axpb4(ctx, ua, ya) == EG_OK && memcmp(ya, want_a, sizeof(ya)) == 0,
          "fresh load: library A loads and launches a*x + b");
    check(rename(next, live) == 0, "fresh load: library B replaces the file by rename");
    check(load(ctx, "axpb", 0xA2, &ub) == EG_OK && ub != NULL, "fresh load: the unit of the replaced file loads from the same path");
    check(ub != NULL && launch_axpb4(ctx, ub, yb) == EG_OK && memcmp(yb, want_b, sizeof(yb)) == 0,
          "fresh load: the replaced file's unit launches its own values (a*x + 2b)");
    check(ua != NULL && launch_axpb4(ctx, ua, yheld) == EG_OK && memcmp(yheld, want_a, sizeof(yheld)) == 0,
          "fresh load: the unit loaded before the replacement still launches its own values");
    check(load(ctx, "axpb", 0xA1, &stale) == EG_BAD_REQUEST && stale == NULL && reason_has(ctx, "axpb"),
          "fresh load: the old digest from the replaced path is refused BAD_REQUEST by name");
    eg_unit_free(ctx, ua);
    eg_unit_free(ctx, ub);

    library_path = same;
    const int images = door_images(), fds = open_descriptors();
    eg_unit *s1 = NULL, *s2 = NULL;
    check(load(ctx, "axpb", 0xA1, &s1) == EG_OK && load(ctx, "axpb", 0xA1, &s2) == EG_OK && s1 != NULL && s2 != NULL,
          "fresh load: one file loaded twice loads both times");
    if (images < 0) {
        void* held = dlopen(same, RTLD_LAZY | RTLD_NOLOAD);
        check(held != NULL, "fresh load: one file loaded twice is one library");
        if (held != NULL) dlclose(held);
    } else {
        check(door_images() == images + 1, "fresh load: one file loaded twice is one library");
    }
    eg_unit_free(ctx, s1);
    eg_unit_free(ctx, s2);
    if (fds >= 0)
        check(open_descriptors() == fds, "fresh load: freeing both loads of one file closes every descriptor they held");
    eg_unit* again = NULL;
    check(copy_file(alt, next) && rename(next, same) == 0 && load(ctx, "axpb", 0xA2, &again) == EG_OK,
          "fresh load: a file replaced after both were freed still loads afresh");
    eg_unit_free(ctx, again);
    library_path = saved;
    remove(live);
    remove(next);
    remove(same);
    rmdir(dir);
}

/* ---- an emulated partial sum passed between stages through a team plane ---- */

/* "bsplit" passes a 16-byte partial sum between two stages. An emulated unit runs on a device alone, so the values are proven there;
 * here the load: the unit and its stages are taken, the same split stated by a float64 unit is not. */
static void check_stage_partial(eg_ctx* ctx) {
    eg_unit *stages[2] = { NULL, NULL }, *split = NULL, *wrong = NULL;
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = "bsplit";
    memset(ref.digest, 0x53, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = library_path;
    d.unit = &ref;
    d.deps = stages;
    d.n_deps = 2;
    check(load(ctx, "partw", 0x51, &stages[0]) == EG_OK && load(ctx, "partr", 0x52, &stages[1]) == EG_OK &&
              eg_unit_load(ctx, &d, &split) == EG_OK && split != NULL,
          "stage partial: an emulated split unit with a partial-sum team plane loads, as do its stages with their partial-sum slots");
    ref.name = "bsplit64";
    memset(ref.digest, 0x54, EG_DIGEST_BYTES);
    check(eg_unit_load(ctx, &d, &wrong) == EG_BAD_REQUEST && wrong == NULL && reason_has(ctx, "which only an emulated unit has"),
          "stage partial: a partial-sum team plane in a unit that is not emulated is refused by name");
    eg_unit_free(ctx, split);
    eg_unit_free(ctx, stages[0]);
    eg_unit_free(ctx, stages[1]);
}

/* ---- a plan over host memory of a unit with no host entry ------------------
 */

/* A unit that holds a device record alone has no host entry: a plan over host
 * memory is refused when it is made, naming the unit and the way out, never
 * when it runs. */
static void check_plan_without_host_entry(eg_ctx* ctx)
{
    const eg_structure structures[2]
        = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    eg_unit* single = NULL;
    check(load(ctx, "cuda_only", 0x76, &single) == EG_OK && single != NULL,
        "no host entry: a unit with a device record alone loads");
    for (int si = 0; si < 2 && single != NULL; ++si) {
        eg_plan* p = NULL;
        check(plan(ctx, single, structures[si], 4, 0, NULL, NULL, &p)
                    == EG_NOT_WRITTEN
                && p == NULL
                && reason_has(ctx,
                    "unit 'cuda_only' has no host entry: this backend's "
                    "library holds none for it, "
                    "so a plan over host memory cannot run it; build the "
                    "kernel for the host target too, or pass device arrays"),
            "no host entry: a host plan of a unit with a device record alone "
            "is refused NOT_WRITTEN, naming the unit and the way out");
    }
    eg_unit_free(ctx, single);
}

/* ---- a vector passed between stages through a team plane ------------------ */

/* "vecsplit": stage 1 writes a width-4 plane, stage 2 reads it; y[i] = sum_j (j + 1) ((j + 1) x[i] + j), summed in that order. */
static void check_stage_vector(eg_ctx* ctx) {
    eg_unit *stages[2] = { NULL, NULL }, *split = NULL;
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = "vecsplit";
    memset(ref.digest, 0xE3, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = library_path;
    d.unit = &ref;
    d.deps = stages;
    d.n_deps = 2;
    check(load(ctx, "vecw", 0xE1, &stages[0]) == EG_OK && load(ctx, "vecr", 0xE2, &stages[1]) == EG_OK &&
              eg_unit_load(ctx, &d, &split) == EG_OK && split != NULL,
          "stage vector: the two-stage split unit loads with its stages in deps");
    if (split == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int64_t sizes[3] = { 37, 64, 301 };    /* none a multiple of the width */
    for (int si = 0; si < 2; ++si)
        for (int ni = 0; ni < 3; ++ni) {
            const int64_t n = sizes[ni];
            double* x = malloc(sizeof(double) * (size_t)n);
            double* y = calloc((size_t)n, sizeof(double));
            double* want = malloc(sizeof(double) * (size_t)n);
            for (int64_t i = 0; i < n; ++i) {
                x[i] = (double)((i * 7919) % 1000) / 37.0 - 13.0;
                want[i] = 0.0;
                for (int j = 0; j < 4; ++j) want[i] += (double)(j + 1) * ((double)(j + 1) * x[i] + (double)j);
            }
            struct tensor tx, ty;
            tensor_init(&tx, x, n, 64);
            tensor_init(&ty, y, n, 64);
            eg_plane *px = NULL, *py = NULL;
            eg_plan* p = NULL;
            const int32_t plane_slots[2] = { 0, 1 };
            eg_status s = eg_plane_wrap(ctx, &tx.managed, &px);
            if (s == EG_OK) s = eg_plane_wrap(ctx, &ty.managed, &py);
            if (s == EG_OK) s = plan(ctx, split, structures[si], n, 0, NULL, NULL, &p);
            eg_plane* const bound[2] = { py, px };
            struct eg_bind_desc b;
            memset(&b, 0, sizeof(b));
            b.struct_size = sizeof(b);
            b.n_planes = 2;
            b.plane_slots = plane_slots;
            b.planes = bound;
            uint64_t tiles = 0;
            if (s == EG_OK) s = eg_bind(ctx, p, &b);
            if (s == EG_OK) s = eg_launch(ctx, p, &tiles);
            char what[160];
            snprintf(what, sizeof(what), "stage vector: %s n=%lld: every sample of the passed vector, bitwise",
                     structures[si] == EG_STRUCTURE_HOST_SERIAL ? "HOST_SERIAL" : "HOST_TEAM", (long long)n);
            check(s == EG_OK && memcmp(y, want, sizeof(double) * (size_t)n) == 0, what);
            eg_plane_free(ctx, px);
            eg_plane_free(ctx, py);
            eg_plan_free(ctx, p);
            free(x), free(y), free(want);
        }
    check(eg_unit_free(ctx, split) == EG_OK && eg_unit_free(ctx, stages[0]) == EG_OK && eg_unit_free(ctx, stages[1]) == EG_OK,
          "stage vector: the split unit and its stages freed");
}

/* ---- an unsigned winner team plane -------------------------------------- */

/* The oracle of "winsplit": y[i] is the least sample number j with key(x[j]) == i % 4, or -1 when no sample has that key. */
static void winners_oracle(const double* x, int64_t n, double* want) {
    for (int64_t i = 0; i < n; ++i) {
        want[i] = -1.0;
        for (int64_t j = 0; j < n; ++j)
            if ((int64_t)x[j] == i % 4) { want[i] = (double)j; break; }
    }
}

/* "winsplit" from the library at @p path, whose team plane is the unsigned sample number type @p word: the plane is filled all ones before
 * every run (the second run's least numbers are larger than the first's), the team stage scatters the least sample number per key and the
 * sample stage reads it back at the plane's width; equal to the oracle bitwise. "winfill" (fill -2) is refused at load, and "win64" in the
 * library of 4-byte addresses. */
static void check_stage_winners(eg_ctx* ctx, const char* path, const char* word, int wide_library) {
    eg_unit *stages[2] = { NULL, NULL }, *split = NULL, *bad = NULL;
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = path;
    d.unit = &ref;
    d.deps = stages;
    d.n_deps = 2;
    char what[200];
    ref.name = "winsplit";
    memset(ref.digest, 0xDA, EG_DIGEST_BYTES);
    snprintf(what, sizeof(what), "stage winners: the split unit with a %s team plane filled all ones loads with its stages in deps", word);
    check(load_from(ctx, path, "winw", 0xD8, &stages[0]) == EG_OK && load_from(ctx, path, "winr", 0xD9, &stages[1]) == EG_OK &&
              eg_unit_load(ctx, &d, &split) == EG_OK && split != NULL,
          what);
    ref.name = "winfill";
    memset(ref.digest, 0xDB, EG_DIGEST_BYTES);
    snprintf(what, sizeof(what), "stage winners: a %s team plane whose fill is -2 (neither all ones nor a %s) is refused by name", word, word);
    check(eg_unit_load(ctx, &d, &bad) == EG_BAD_REQUEST && bad == NULL && reason_has(ctx, "fill -2"), what);
    ref.name = "win64";
    memset(ref.digest, 0xDC, EG_DIGEST_BYTES);
    if (wide_library) {
        check(eg_unit_load(ctx, &d, &bad) == EG_OK && bad != NULL && eg_unit_free(ctx, bad) == EG_OK,
              "stage winners: a uint64 team plane loads in a unit of 8-byte addresses");
    } else {
        check(eg_unit_load(ctx, &d, &bad) == EG_BAD_REQUEST && bad == NULL && reason_has(ctx, "8-byte addresses"),
              "stage winners: a uint64 team plane in a unit of 4-byte addresses is refused by name");
    }
    if (split == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int64_t n = 301;
    for (int si = 0; si < 2; ++si) {
        double* x = malloc(sizeof(double) * (size_t)n);
        double* y = calloc((size_t)n, sizeof(double));
        double* want = malloc(sizeof(double) * (size_t)n);
        struct tensor tx, ty;
        tensor_init(&tx, x, n, 64);
        tensor_init(&ty, y, n, 64);
        eg_plane *px = NULL, *py = NULL;
        eg_plan* p = NULL;
        const int32_t plane_slots[2] = { 0, 1 };
        eg_status s = eg_plane_wrap(ctx, &tx.managed, &px);
        if (s == EG_OK) s = eg_plane_wrap(ctx, &ty.managed, &py);
        if (s == EG_OK) s = plan(ctx, split, structures[si], n, 0, NULL, NULL, &p);
        eg_plane* const bound[2] = { py, px };
        struct eg_bind_desc b;
        memset(&b, 0, sizeof(b));
        b.struct_size = sizeof(b);
        b.n_planes = 2;
        b.plane_slots = plane_slots;
        b.planes = bound;
        if (s == EG_OK) s = eg_bind(ctx, p, &b);
        for (int run = 0; run < 2; ++run) {
            /* run 0: keys 0, 1, 2 from sample 5 on, key 3 never; run 1: key 0 only from sample 200 on, keys 1 and 2 never */
            for (int64_t i = 0; i < n; ++i)
                x[i] = run == 0 ? (i < 5 ? -1.0 : (double)((i * 7) % 3)) : (i < 200 ? (double)(3 + i % 2) : 0.0);
            winners_oracle(x, n, want);
            uint64_t tiles = 0;
            if (s == EG_OK) s = eg_launch(ctx, p, &tiles);
            snprintf(what, sizeof(what), "stage winners: %s %s run %d: the least sample number per key, all ones where none won, bitwise",
                     structures[si] == EG_STRUCTURE_HOST_SERIAL ? "HOST_SERIAL" : "HOST_TEAM", word, run);
            check(s == EG_OK && memcmp(y, want, sizeof(double) * (size_t)n) == 0, what);
        }
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, py);
        eg_plan_free(ctx, p);
        free(x), free(y), free(want);
    }
    check(eg_unit_free(ctx, split) == EG_OK && eg_unit_free(ctx, stages[0]) == EG_OK && eg_unit_free(ctx, stages[1]) == EG_OK,
          "stage winners: the split unit and its stages freed");
}

/* ---- a split unit over part of the range -------------------------------- */

/* Loads the split unit @p name (digest @p byte) with its two stages in deps. */
static eg_unit* load_split(eg_ctx* ctx, const char* name, uint8_t byte, const char* s0, uint8_t b0, const char* s1, uint8_t b1, eg_unit* stages[2]) {
    eg_unit* split = NULL;
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = name;
    memset(ref.digest, byte, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = library_path;
    d.unit = &ref;
    d.deps = stages;
    d.n_deps = 2;
    if (load(ctx, s0, b0, &stages[0]) != EG_OK || load(ctx, s1, b1, &stages[1]) != EG_OK || eg_unit_load(ctx, &d, &split) != EG_OK) return NULL;
    return split;
}

static void free_split(eg_ctx* ctx, eg_unit* split, eg_unit* stages[2]) {
    eg_unit_free(ctx, split), eg_unit_free(ctx, stages[0]), eg_unit_free(ctx, stages[1]);
}

/* A split unit one of whose stages reads values of every sample (a team, a stage over the run or the keys, a cell, a scratch plane
 * shared across samples) runs only over the whole range: a plan of part of it is refused naming the unit, the stage and the way out.
 * A split unit whose stages pass per-sample values only ("vecsplit") runs over part of the range as an unstaged unit does. */
static void check_split_partial(eg_ctx* ctx) {
    const int64_t base[2] = { 0, 100 }, count[2] = { 50, 60 };
    struct { const char *name, *s0, *s1; uint8_t byte, b0, b1; const char* stage; } refused[3] = {
        { "winsplit", "winw", "winr", 0xDA, 0xD8, 0xD9, "winw" },
        { "oncesplit", "oncea", "onceb", 0xC3, 0xC1, 0xC2, "onceb" },
        { "keyssplit", "oncea", "keysb", 0xCB, 0xC1, 0xCA, "keysb" } };
    for (int u = 0; u < 3; ++u) {
        eg_unit* stages[2] = { NULL, NULL };
        eg_unit* split = load_split(ctx, refused[u].name, refused[u].byte, refused[u].s0, refused[u].b0, refused[u].s1, refused[u].b1, stages);
        eg_plan* p = NULL;
        char what[200];
        snprintf(what, sizeof(what), "split partial: a plan of '%s' over part of the range is refused BAD_REQUEST naming its stage '%s' and the whole range",
                 refused[u].name, refused[u].stage);
        check(split != NULL && plan(ctx, split, EG_STRUCTURE_HOST_TEAM, 200, 1, &base[1], &count[1], &p) == EG_BAD_REQUEST && p == NULL &&
                  reason_has(ctx, refused[u].name) && reason_has(ctx, refused[u].stage) && reason_has(ctx, "plan the whole range [0, 200)"),
              what);
        if (p != NULL) eg_plan_free(ctx, p);
        snprintf(what, sizeof(what), "split partial: a plan of '%s' over the whole range in one partition is made", refused[u].name);
        check(split != NULL && plan(ctx, split, EG_STRUCTURE_HOST_TEAM, 200, 0, NULL, NULL, &p) == EG_OK && eg_plan_free(ctx, p) == EG_OK, what);
        free_split(ctx, split, stages);
    }
    eg_unit* stages[2] = { NULL, NULL };
    eg_unit* split = load_split(ctx, "vecsplit", 0xE3, "vecw", 0xE1, "vecr", 0xE2, stages);
    static double x[200], y[200];
    for (int i = 0; i < 200; ++i) x[i] = (double)i / 7.0 - 3.0, y[i] = -5.0;
    struct tensor tx, ty;
    tensor_init(&tx, x, 200, 64);
    tensor_init(&ty, y, 200, 64);
    eg_plane *px = NULL, *py = NULL;
    eg_plan* p = NULL;
    const int32_t plane_slots[2] = { 0, 1 };
    eg_status st = split != NULL ? eg_plane_wrap(ctx, &tx.managed, &px) : EG_FAULT;
    if (st == EG_OK) st = eg_plane_wrap(ctx, &ty.managed, &py);
    if (st == EG_OK) st = plan(ctx, split, EG_STRUCTURE_HOST_TEAM, 200, 2, base, count, &p);
    eg_plane* const bound[2] = { py, px };
    struct eg_bind_desc b;
    memset(&b, 0, sizeof(b));
    b.struct_size = sizeof(b);
    b.n_planes = 2;
    b.plane_slots = plane_slots;
    b.planes = bound;
    if (st == EG_OK) st = eg_bind(ctx, p, &b);
    if (st == EG_OK) st = eg_launch(ctx, p, NULL);
    int ok = st == EG_OK;
    for (int i = 0; ok && i < 200; ++i) {
        double want = 0.0;
        for (int j = 0; j < 4; ++j) want += (double)(j + 1) * ((double)(j + 1) * x[i] + (double)j);
        ok = (i < 50 || (i >= 100 && i < 160)) ? y[i] == want : y[i] == -5.0;
    }
    check(ok, "split partial: a split unit passing per-sample values runs two partitions of the range, every sample outside them untouched");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, px), eg_plane_free(ctx, py);
    free_split(ctx, split, stages);
}

/* ---- a stage that runs once per run -------------------------------------- */

/* "oncesplit": the sample stage doubles x, then the once stage stores n + 100 into t[0], once whatever the structure and the count, and with no sample the once value is the one of the identities (here n + 100 with n = 0).
 * "oncebad" and "onceflag" state a once stage that contradicts itself and are refused at load. */
static void check_stage_once(eg_ctx* ctx) {
    eg_unit *stages[2] = { NULL, NULL }, *split = NULL, *refused = NULL;
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = "oncesplit";
    memset(ref.digest, 0xC3, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = library_path;
    d.unit = &ref;
    d.deps = stages;
    d.n_deps = 2;
    check(load(ctx, "oncea", 0xC1, &stages[0]) == EG_OK && load(ctx, "onceb", 0xC2, &stages[1]) == EG_OK &&
              eg_unit_load(ctx, &d, &split) == EG_OK && split != NULL,
          "stage once: the split unit with a stage that runs once loads");
    const char* const bad[2] = { "oncebad", "onceflag" };
    const uint8_t bad_digest[2] = { 0xC4, 0xC5 };
    const char* const why[2] = { "ranges over the run and has a team", "has the space 3" };
    for (int k = 0; k < 2; ++k) {
        memset(&ref, 0, sizeof(ref));
        ref.struct_size = sizeof(ref);
        ref.name = bad[k];
        memset(ref.digest, bad_digest[k], EG_DIGEST_BYTES);
        check(eg_unit_load(ctx, &d, &refused) == EG_BAD_REQUEST && reason_has(ctx, why[k]),
              "stage once: a stage over the run that contradicts itself is refused at load, by name");
    }
    if (split == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int64_t sizes[3] = { 0, 37, 301 };
    for (int si = 0; si < 2; ++si)
        for (int ni = 0; ni < 3; ++ni) {
            const int64_t n = sizes[ni];
            double* x = calloc((size_t)n + 1, sizeof(double));
            double* y = calloc((size_t)n + 1, sizeof(double));
            double t[1] = { -1.0 };
            for (int64_t i = 0; i < n; ++i) x[i] = (double)i - 3.5;
            struct tensor tx, ty, tt;
            tensor_init(&tx, x, n, 64);
            tensor_init(&ty, y, n, 64);
            tensor_init(&tt, t, 1, 64);
            eg_plane *px = NULL, *py = NULL, *pt = NULL;
            eg_plan* p = NULL;
            const int32_t plane_slots[3] = { 0, 1, 2 };
            eg_status s = eg_plane_wrap(ctx, &tx.managed, &px);
            if (s == EG_OK) s = eg_plane_wrap(ctx, &ty.managed, &py);
            if (s == EG_OK) s = eg_plane_wrap(ctx, &tt.managed, &pt);
            if (s == EG_OK) s = plan(ctx, split, structures[si], n, 0, NULL, NULL, &p);
            eg_plane* const bound[3] = { py, px, pt };
            struct eg_bind_desc b;
            memset(&b, 0, sizeof(b));
            b.struct_size = sizeof(b);
            b.n_planes = 3;
            b.plane_slots = plane_slots;
            b.planes = bound;
            uint64_t tiles = 0;
            if (s == EG_OK) s = eg_bind(ctx, p, &b);
            if (s == EG_OK) s = eg_launch(ctx, p, &tiles);
            int doubled = 1;
            for (int64_t i = 0; i < n; ++i) doubled = doubled && y[i] == 2.0 * x[i];
            char what[160];
            snprintf(what, sizeof(what), "stage once: %s n=%lld: the sample stage ran over the samples and the once stage stored once",
                     structures[si] == EG_STRUCTURE_HOST_SERIAL ? "HOST_SERIAL" : "HOST_TEAM", (long long)n);
            check(s == EG_OK && doubled && t[0] == (double)n + 100.0, what);
            eg_plane_free(ctx, px);
            eg_plane_free(ctx, py);
            eg_plane_free(ctx, pt);
            eg_plan_free(ctx, p);
            free(x), free(y);
        }
    check(eg_unit_free(ctx, split) == EG_OK && eg_unit_free(ctx, stages[0]) == EG_OK && eg_unit_free(ctx, stages[1]) == EG_OK,
          "stage once: the split unit and its stages freed");
}

/* ---- a stage that ranges over the keys ------------------------------------ */

/* "keyssplit": the sample stage doubles x, then the stage over the 4 keys of its keyed record stores 10 * key + 4 into t[key], whatever the
 * structure and the sample count (a run of no sample stores them too). "keysbad" and "keysteam" state a stage over keys that contradicts itself
 * and are refused at load. */
static void check_stage_keys(eg_ctx* ctx) {
    eg_unit *stages[2] = { NULL, NULL }, *split = NULL, *refused = NULL;
    struct eg_unit_ref ref;
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = library_path;
    d.unit = &ref;
    d.deps = stages;
    d.n_deps = 2;
    const char* const names[3] = { "keyssplit", "keysbad", "keysteam" };
    const uint8_t digests[3] = { 0xCB, 0xCC, 0xCD };
    check(load(ctx, "oncea", 0xC1, &stages[0]) == EG_OK && load(ctx, "keysb", 0xCA, &stages[1]) == EG_OK,
          "stage keys: the stages load");
    const char* const why[3] = { "", "outside the keyed table", "ranges over the keys and has a team" };
    for (int k = 0; k < 3; ++k) {
        memset(&ref, 0, sizeof(ref));
        ref.struct_size = sizeof(ref);
        ref.name = names[k];
        memset(ref.digest, digests[k], EG_DIGEST_BYTES);
        if (k == 0) {
            check(eg_unit_load(ctx, &d, &split) == EG_OK && split != NULL, "stage keys: the split unit with a stage over keys loads");
        } else {
            check(eg_unit_load(ctx, &d, &refused) == EG_BAD_REQUEST && reason_has(ctx, why[k]),
                  "stage keys: a stage over keys that contradicts itself is refused at load, by name");
        }
    }
    if (split == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int64_t sizes[2] = { 0, 37 };
    for (int si = 0; si < 2; ++si)
        for (int ni = 0; ni < 2; ++ni) {
            const int64_t n = sizes[ni];
            double* x = calloc((size_t)n + 1, sizeof(double));
            double* y = calloc((size_t)n + 1, sizeof(double));
            double t[4] = { -1.0, -1.0, -1.0, -1.0 };
            for (int64_t i = 0; i < n; ++i) x[i] = (double)i - 3.5;
            struct tensor tx, ty, tt;
            tensor_init(&tx, x, n, 64);
            tensor_init(&ty, y, n, 64);
            tensor_init(&tt, t, 4, 64);
            eg_plane *px = NULL, *py = NULL, *pt = NULL;
            eg_plan* p = NULL;
            const int32_t plane_slots[3] = { 0, 1, 2 };
            eg_status s = eg_plane_wrap(ctx, &tx.managed, &px);
            if (s == EG_OK) s = eg_plane_wrap(ctx, &ty.managed, &py);
            if (s == EG_OK) s = eg_plane_wrap(ctx, &tt.managed, &pt);
            if (s == EG_OK) s = plan(ctx, split, structures[si], n, 0, NULL, NULL, &p);
            eg_plane* const bound[3] = { py, px, pt };
            struct eg_bind_desc b;
            memset(&b, 0, sizeof(b));
            b.struct_size = sizeof(b);
            b.n_planes = 3;
            b.plane_slots = plane_slots;
            b.planes = bound;
            uint64_t tiles = 0;
            if (s == EG_OK) s = eg_bind(ctx, p, &b);
            if (s == EG_OK) s = eg_launch(ctx, p, &tiles);
            int doubled = 1;
            for (int64_t i = 0; i < n; ++i) doubled = doubled && y[i] == 2.0 * x[i];
            char what[160];
            snprintf(what, sizeof(what), "stage keys: %s n=%lld: the sample stage ran over the samples and the stage over keys stored each key",
                     structures[si] == EG_STRUCTURE_HOST_SERIAL ? "HOST_SERIAL" : "HOST_TEAM", (long long)n);
            check(s == EG_OK && doubled && t[0] == 4.0 && t[1] == 14.0 && t[2] == 24.0 && t[3] == 34.0, what);
            eg_plane_free(ctx, px);
            eg_plane_free(ctx, py);
            eg_plane_free(ctx, pt);
            eg_plan_free(ctx, p);
            free(x), free(y);
        }
    check(eg_unit_free(ctx, split) == EG_OK && eg_unit_free(ctx, stages[0]) == EG_OK && eg_unit_free(ctx, stages[1]) == EG_OK,
          "stage keys: the split unit and its stages freed");
}

/* ---- refusals ------------------------------------------------------------ */

static void check_error_protocol(eg_ctx* ctx) {
    eg_unit* u = NULL;
    check(load(ctx, "no_such_unit", 0x00, &u) == EG_BAD_REQUEST && u == NULL,
          "unknown unit name refused BAD_REQUEST");
    size_t len = 0;
    check(eg_error(ctx, NULL, 0, &len) == EG_OK && len > 0, "eg_error call 1 gives the length");
    char* buf = malloc(len + 1);
    size_t len2 = 0;
    check(eg_error(ctx, buf, len, &len2) == EG_BAD_REQUEST && len2 == len,
          "eg_error with cap == len refused BAD_REQUEST");
    check(eg_error(ctx, buf, len + 1, &len2) == EG_OK && strlen(buf) == len &&
              strstr(buf, "no_such_unit") != NULL,
          "eg_error call 2 writes the reason (kept across the refused read)");
    free(buf);
}

/* Settings: zero-filled is host only; EG_CTX_DEVICE is not built; a device without the flag is refused. */
static eg_status settings_status(uint32_t size, uint32_t flags, int32_t device) {
    struct eg_ctx_settings s;
    memset(&s, 0, sizeof(s));
    s.struct_size = size;
    s.abi_major = EG_DOOR_VERSION_MAJOR;
    s.flags = flags;
    s.device = device;
    eg_ctx* c = NULL;
    const eg_status st = eg_ctx_new(&s, &c);
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    if (st == EG_OK && (eg_ctx_info(c, &info) != EG_OK || info.device != -1)) {
        eg_ctx_free(c);
        return EG_FAULT;
    }
    eg_ctx_free(c);
    return st;
}

static void check_settings(void) {
    check(settings_status(sizeof(struct eg_ctx_settings), 0, 0) == EG_OK,
        "zero-filled settings with struct_size and abi_major set: a host-only "
        "context (info.device -1)");
    const uint32_t short_size = (uint32_t)(offsetof(struct eg_ctx_settings, abi_major) + sizeof(uint32_t));
    check(settings_status(short_size, 0, 0) == EG_BAD_REQUEST,
        "settings shorter than the door's are refused BAD_REQUEST");
    if (!device_group)    /* with the group, a device context is made or refused for want of a device: check_device_count */
        check(settings_status(sizeof(struct eg_ctx_settings), EG_CTX_DEVICE, 0) == EG_NOT_WRITTEN,
              "EG_CTX_DEVICE refused NOT_WRITTEN (device group not built)");
    check(
        settings_status(sizeof(struct eg_ctx_settings), 0, 1) == EG_BAD_REQUEST,
        "device != 0 without EG_CTX_DEVICE refused BAD_REQUEST (a host-only "
        "context has one member)");
}

/* A caller built for another door major is refused by name; the same settings at the right major are accepted. */
static void check_door_version(void) {
    const uint32_t majors[] = {EG_DOOR_VERSION_MAJOR + 1u, 0u};
    for (int i = 0; i < 2; i++) {
        struct eg_ctx_settings s;
        memset(&s, 0, sizeof(s));
        s.struct_size = sizeof(s);
        s.abi_major = majors[i];
        eg_ctx* c = NULL;
        const eg_status st = eg_ctx_new(&s, &c);
        size_t len = 0;
        char text[256] = {0};
        const int named = c != NULL && eg_error(c, NULL, 0, &len) == EG_OK && len < sizeof(text) &&
                          eg_error(c, text, sizeof(text), &len) == EG_OK && strstr(text, "abi_major") != NULL &&
                          strstr(text, "eagle-door/") != NULL;
        check(st == EG_BAD_REQUEST && named, "a settings abi_major other than the door's major refused BAD_REQUEST, naming both versions");
        eg_ctx_free(c);
    }
    check(settings_status(sizeof(uint32_t), 0, 0) == EG_BAD_REQUEST,
        "settings of one member refused BAD_REQUEST");
    /* A longer struct is another door's, even with a zero tail. */
    union {
        struct eg_ctx_settings s;
        unsigned char bytes[sizeof(struct eg_ctx_settings) + 32];
    } longer;
    memset(&longer, 0, sizeof(longer));
    longer.s.struct_size = sizeof(longer);
    longer.s.abi_major = EG_DOOR_VERSION_MAJOR;
    eg_ctx* c = NULL;
    char text[160];
    snprintf(text, sizeof(text),
        "eg_ctx_settings: size %zu, this door's is %zu", sizeof(longer),
        sizeof(struct eg_ctx_settings));
    check(eg_ctx_new(&longer.s, &c) == EG_BAD_REQUEST && c != NULL
            && reason_has(c, text),
        "settings longer than the door's, with a zero tail, refused "
        "BAD_REQUEST naming both sizes");
    eg_ctx_free(c);
}

static void check_bad_input(eg_ctx* ctx, eg_unit* unit) {
    struct eg_ctx_settings s;
    memset(&s, 0, sizeof(s));
    s.struct_size = sizeof(s);
    s.abi_major = EG_DOOR_VERSION_MAJOR;
    s.flags = 1u << 7;
    eg_ctx* bad = NULL;
    const eg_status st = eg_ctx_new(&s, &bad);
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    check(st == EG_BAD_REQUEST && bad != NULL && eg_ctx_info(bad, &info) == EG_BAD_REQUEST,
          "unknown settings flag refused BAD_REQUEST; the refused context keeps refusing");
    eg_ctx_free(bad);

    struct eg_plan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = 1u << 5;
    d.unit = unit;
    d.n_samples = 4;
    eg_plan* p = NULL;
    check(eg_plan_new(ctx, &d, &p) == EG_BAD_REQUEST && p == NULL, "unknown plan flag refused BAD_REQUEST");

    const int64_t base[2] = { 0, 2 }, count[2] = { 3, 2 };
    check(plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, 4, 2, base, count, &p) == EG_BAD_REQUEST,
          "overlapping partitions refused BAD_REQUEST");
    check(plan(ctx, unit, EG_STRUCTURE_DEVICE, 4, 0, NULL, NULL, &p) == (device_group ? EG_BAD_REQUEST : EG_NOT_WRITTEN),
          "DEVICE structure on a host context refused: NOT_WRITTEN without the device group, BAD_REQUEST (host-only context) with it");

    double x32[4] = { 0 }, y[4] = { 0 };
    struct tensor tx, ty;
    tensor_init(&tx, x32, 4, 32);
    tensor_init(&ty, y, 4, 64);
    eg_plane *px = NULL, *py = NULL;
    const double a = 1.0, b = 0.0;
    eg_status s1 = eg_plane_wrap(ctx, &tx.managed, &px);
    eg_status s2 = eg_plane_wrap(ctx, &ty.managed, &py);
    eg_status s3 = plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, 4, 0, NULL, NULL, &p);
    check(s1 == EG_OK && s2 == EG_OK && s3 == EG_OK && bind(ctx, p, py, px, &a, &b) == EG_BAD_REQUEST,
          "float32 plane bound to a float64 slot refused BAD_REQUEST");
    uint64_t tiles = 0;
    check(eg_launch(ctx, p, &tiles) == EG_BAD_REQUEST, "launch with unbound slots refused BAD_REQUEST");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, py);
    check(tx.deleted == 1 && ty.deleted == 1, "refused bind takes no reference: deleters ran once");

    eg_unit* split = NULL;
    check(load(ctx, "axpb_split", 0xC3, &split) == EG_BAD_REQUEST && split == NULL && reason_has(ctx, "is not in deps"),
          "split unit with its stage missing from deps refused BAD_REQUEST naming it");
    {
        eg_unit* stage = NULL;
        struct eg_unit_ref ref;
        memset(&ref, 0, sizeof(ref));
        ref.struct_size = sizeof(ref);
        ref.name = "axpb_split";
        memset(ref.digest, 0xC3, EG_DIGEST_BYTES);
        struct eg_unit_load_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.path = library_path;
        d.unit = &ref;
        d.deps = &stage;
        d.n_deps = 1;
        check(load(ctx, "axpb", 0xA1, &stage) == EG_OK && eg_unit_load(ctx, &d, &split) == EG_OK && split != NULL,
              "split unit loaded with its stage in deps");
        check(eg_unit_free(ctx, split) == EG_OK && eg_unit_free(ctx, stage) == EG_OK, "split unit and its stage freed");
        split = NULL;
    }
    eg_unit* wrong = NULL;
    check(load(ctx, "axpb", 0xC3, &wrong) == EG_BAD_REQUEST, "right name, wrong digest refused BAD_REQUEST");
    check(eg_run(ctx, NULL, NULL) == EG_BAD_REQUEST, "eg_run of a NULL runner refused BAD_REQUEST");
    check(eg_host_threads(ctx, -1) == EG_BAD_REQUEST, "eg_host_threads(-1) refused BAD_REQUEST");
}

/* A plane of another context is refused at bind. */
static void check_foreign_handle(eg_ctx* ctx, eg_unit* unit) {
    eg_ctx* other = make_ctx();
    double x[4] = { 0 }, y[4] = { 0 };
    struct tensor tx, ty;
    tensor_init(&tx, x, 4, 64);
    tensor_init(&ty, y, 4, 64);
    eg_plane *px = NULL, *py = NULL;
    eg_plan* p = NULL;
    const double a = 1.0, b = 0.0;
    eg_plane_wrap(other, &tx.managed, &px);
    eg_plane_wrap(ctx, &ty.managed, &py);
    plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, 4, 0, NULL, NULL, &p);
    check(bind(ctx, p, py, px, &a, &b) == EG_BAD_REQUEST, "plane of another context refused BAD_REQUEST");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, py);
    eg_ctx_free(other); /* frees px: its deleter runs here */
    check(tx.deleted == 1 && ty.deleted == 1, "eg_ctx_free runs the deleter of a plane still held");
}

/* Load "axpb" from @p path; BAD_REQUEST with a reason holding @p need1 and @p need2. */
static int refused_with(eg_ctx* ctx, const char* path, const char* need1, const char* need2) {
    const char* saved = library_path;
    library_path = path;
    eg_unit* u = NULL;
    const eg_status st = load(ctx, "axpb", 0xA1, &u);
    library_path = saved;
    char buf[1024];
    size_t len = 0;
    const int read = eg_error(ctx, buf, sizeof(buf), &len) == EG_OK;
    if (st != EG_BAD_REQUEST || !read) return 0;
    printf("      reason: %s\n", buf);
    return u == NULL && strstr(buf, need1) != NULL && strstr(buf, need2) != NULL;
}

/* The exported size block beside a host entry is checked at load. */
static void check_size_block(eg_ctx* ctx, char** paths) {
    check(refused_with(ctx, paths[0], "sizeof(ScalarHandle)", "48"),
          "a wrong sizeof(ScalarHandle) in eagle_layout_sizes refused BAD_REQUEST, naming field and values");
    check(refused_with(ctx, paths[1], "eagle_layout_sizes", "does not export"),
          "a library exporting no size block refused BAD_REQUEST, naming the symbol");
}

/* The default budget reads OMP_NUM_THREADS once (eg_host_threads): a context made after the variable changes keeps the
 * budget the first read gave. Runs before any row starts a thread, so the setenv races no reader. */
static void check_default_budget_read_once(void)
{
    struct eg_ctx_info before, after;
    memset(&before, 0, sizeof(before));
    before.struct_size = sizeof(before);
    after = before;
    eg_ctx* first = make_ctx();
    const int read = first != NULL && eg_ctx_info(first, &before) == EG_OK;
    const char* old = getenv("OMP_NUM_THREADS");
    char* kept = old ? strdup(old) : NULL;
    char changed[16];
    snprintf(changed, sizeof(changed), "%d", before.host_threads + 3);
    setenv("OMP_NUM_THREADS", changed, 1);
    eg_ctx* second = make_ctx();
    const int ok = read && second != NULL && eg_ctx_info(second, &after) == EG_OK && after.host_threads == before.host_threads;
    if (kept) setenv("OMP_NUM_THREADS", kept, 1);
    else unsetenv("OMP_NUM_THREADS");
    free(kept);
    if (first) eg_ctx_free(first);
    if (second) eg_ctx_free(second);
    check(ok, "the default host budget reads OMP_NUM_THREADS once: a context made after it changes keeps the first budget");
}

/* eg_library_info answers without a context: the major the door's macro
 * states, the host's DLPack type and the library's name on a host build; a NULL
 * out and a struct of another size are refused BAD_REQUEST and nothing is
 * written. */
static void check_library_info(void)
{
    struct eg_library_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    check(eg_library_info(&info) == EG_OK && info.struct_size == sizeof(info)
            && info.abi_major == EG_DOOR_VERSION_MAJOR
            && info.device_type == kDLCPU && info.name != NULL
            && strcmp(info.name, "cpu") == 0,
        "eg_library_info: a host library states the door version, DLPack type "
        "kDLCPU and its name cpu without a context");

    struct eg_library_info ctx_free_view;
    memset(&ctx_free_view, 0, sizeof(ctx_free_view));
    ctx_free_view.struct_size = sizeof(ctx_free_view);
    eg_ctx* ctx               = make_ctx();
    struct eg_ctx_info from_ctx;
    memset(&from_ctx, 0, sizeof(from_ctx));
    from_ctx.struct_size = sizeof(from_ctx);
    check(ctx != NULL && eg_library_info(&ctx_free_view) == EG_OK
            && eg_ctx_info(ctx, &from_ctx) == EG_OK
            && from_ctx.abi_major == ctx_free_view.abi_major,
        "eg_library_info and eg_ctx_info of a context state one door major");
    eg_ctx_free(ctx);

    struct eg_library_info old;
    memset(&old, 0, sizeof(old));
    old.struct_size = (uint32_t)offsetof(struct eg_library_info, device_type);
    old.abi_major   = 77;
    old.device_type = 77;
    check(eg_library_info(&old) == EG_BAD_REQUEST
            && old.struct_size == offsetof(struct eg_library_info, device_type)
            && old.abi_major == 77 && old.device_type == 77,
        "eg_library_info of a caller whose struct ends before device_type "
        "is refused BAD_REQUEST and nothing is written");

    struct eg_library_info tiny;
    memset(&tiny, 0, sizeof(tiny));
    tiny.abi_major = 77;
    check(eg_library_info(NULL) == EG_BAD_REQUEST
            && eg_library_info(&tiny) == EG_BAD_REQUEST && tiny.struct_size == 0
            && tiny.abi_major == 77,
        "eg_library_info refuses a NULL out and a zero struct_size BAD_REQUEST "
        "and writes nothing");
    tiny.struct_size = (uint32_t)sizeof(uint32_t) - 1;
    check(eg_library_info(&tiny) == EG_BAD_REQUEST && tiny.abi_major == 77,
        "eg_library_info refuses a struct_size below the size word "
        "BAD_REQUEST");
}

/* A forked child is refused every call but eg_error and eg_ctx_free. */
static void check_fork(eg_ctx* ctx) {
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        struct eg_ctx_info info;
        memset(&info, 0, sizeof(info));
        info.struct_size = sizeof(info);
        int ok = eg_ctx_info(ctx, &info) == EG_BAD_REQUEST;
        size_t len = 0;
        ok = ok && eg_error(ctx, NULL, 0, &len) == EG_OK && len > 0;
        ok = ok && eg_ctx_free(ctx) == EG_OK;
        _exit(ok ? 0 : 1);
    }
    int status = -1;
    waitpid(pid, &status, 0);
    check(pid > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "forked child refused BAD_REQUEST (eg_error and eg_ctx_free still work)");
}

/* ---- runners: a finishing unit stepped until done, against a closed form -- */

#define RN 4099

static int reason_has(eg_ctx* ctx, const char* needle) {
    char buf[512];
    size_t len = 0;
    return eg_error(ctx, buf, sizeof(buf), &len) == EG_OK && strstr(buf, needle) != NULL;
}

static struct eg_runner_desc runner_desc(eg_plan* const* plans, int32_t n_plans, int64_t max_steps) {
    struct eg_runner_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_plans = n_plans;
    d.plans = plans;
    d.max_steps = max_steps;
    return d;
}

/* The bin of eg_run_report.launches_by_k that holds k steps per launch: floor(log2 k). */
static int k_bin(int64_t k) {
    int b = 0;
    while (b + 1 < EG_K_BINS && (k >> (b + 1)) != 0) ++b;
    return b;
}

/* True when the report's launches_by_k holds exactly want[] (a table of EG_K_BINS counts). */
static int bins_equal(const struct eg_run_report* rep, const int64_t* want) {
    for (int i = 0; i < EG_K_BINS; ++i)
        if (rep->launches_by_k[i] != want[i]) return 0;
    return 1;
}

static struct eg_runner_figures figures_of(eg_ctx* ctx, const eg_runner* r, eg_status* s) {
    struct eg_runner_figures f;
    memset(&f, 0, sizeof(f));
    f.struct_size = sizeof(f);
    *s = eg_runner_figures(ctx, r, &f);
    return f;
}

/* Bind k, limit and mask (slots 0, 1, 2) of a count plan. */
static eg_status bind_count(eg_ctx* ctx, eg_plan* p, eg_plane* k, eg_plane* limit, eg_plane* mask) {
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane* const planes[3] = { k, limit, mask };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 3;
    d.plane_slots = slots;
    d.planes = planes;
    return eg_bind(ctx, p, &d);
}

static void mask_init(struct tensor* t, unsigned char* data, int64_t n) {
    tensor_init(t, data, n, 8);
    t->managed.dl_tensor.dtype.code = kDLBool;
}

/* A count plan of `unit` over k, limit, mask; the caller's plane references are dropped. */
static eg_plan* count_plan(eg_ctx* ctx, eg_unit* unit, eg_structure structure, double* k, double* limit,
                           unsigned char* mask, struct tensor* t) {
    eg_plane *pk = NULL, *pl = NULL, *pm = NULL;
    eg_plan* p = NULL;
    tensor_init(&t[0], k, RN, 64);
    tensor_init(&t[1], limit, RN, 64);
    mask_init(&t[2], mask, RN);
    eg_status s = eg_plane_wrap(ctx, &t[0].managed, &pk);
    if (s == EG_OK) s = eg_plane_wrap(ctx, &t[1].managed, &pl);
    if (s == EG_OK) s = eg_plane_wrap(ctx, &t[2].managed, &pm);
    if (s == EG_OK) s = plan(ctx, unit, structure, RN, 0, NULL, NULL, &p);
    if (s == EG_OK) s = bind_count(ctx, p, pk, pl, pm);
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, pl);
    eg_plane_free(ctx, pm);
    return s == EG_OK ? p : NULL;
}

/* limit_i in 1..50; every 97th sample starts finished (its k stays 0). */
static void count_inputs(double* k, double* limit, unsigned char* mask) {
    for (int64_t i = 0; i < RN; ++i) {
        k[i] = 0.0;
        limit[i] = (double)(1 + (i * 37) % 50);
        mask[i] = i % 97 == 0;
    }
}

/* The closed form: a live sample needs ceil(L / K) launches; the loop runs the most of
 * them, capped at ceil(max_steps / K); k_i = min(L, launches * K). */
static void count_oracle(const double* limit, const unsigned char* mask0, int64_t steps, int64_t max_steps,
                         double* k, int64_t* launches, int64_t* finished) {
    const int64_t cap = (max_steps + steps - 1) / steps;
    int64_t need = 0, done = 0;
    for (int64_t i = 0; i < RN; ++i)
        if (!mask0[i] && ((int64_t)limit[i] + steps - 1) / steps > need) need = ((int64_t)limit[i] + steps - 1) / steps;
    *launches = need < cap ? need : cap;
    for (int64_t i = 0; i < RN; ++i) {
        const int64_t l = (int64_t)limit[i];
        k[i] = mask0[i] ? 0.0 : (double)(l < *launches * steps ? l : *launches * steps);
        done += mask0[i] || (l + steps - 1) / steps <= *launches;
    }
    *finished = done;
}

static void run_count(eg_ctx* ctx, eg_unit* unit, int64_t steps, eg_structure structure, int32_t threads,
                      int64_t max_steps) {
    static double k[RN], limit[RN], want_k[RN];
    static unsigned char mask[RN], mask0[RN];
    struct tensor t[3];
    char what[160];
    count_inputs(k, limit, mask);
    memcpy(mask0, mask, RN);
    int64_t want_launches = 0, want_finished = 0;
    count_oracle(limit, mask0, steps, max_steps, want_k, &want_launches, &want_finished);
    eg_host_threads(ctx, threads);
    eg_plan* p = count_plan(ctx, unit, structure, k, limit, mask, t);
    eg_runner* r = NULL;
    const struct eg_runner_desc d = runner_desc(&p, 1, max_steps);
    eg_status s = p ? eg_runner_new(ctx, &d, &r) : EG_FAULT;
    if (s == EG_OK) s = eg_plan_free(ctx, p); /* the runner keeps the plan alive */
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    if (s == EG_OK) s = eg_run(ctx, r, &rep);
    int planes_ok = 1;
    for (int64_t i = 0; i < RN; ++i)
        planes_ok &= memcmp(&k[i], &want_k[i], sizeof(double)) == 0 && (mask[i] != 0) == (want_k[i] >= limit[i] || mask0[i]);
    const int done = want_finished == RN;
    snprintf(what, sizeof(what), "eg_run K=%lld %s threads=%d max_steps=%lld: launches %lld finished %lld, "
             "steps, mapped, flags and k as the closed form", (long long)steps,
             structure == EG_STRUCTURE_HOST_SERIAL ? "HOST_SERIAL" : "HOST_TEAM", threads,
             (long long)max_steps, (long long)want_launches, (long long)want_finished);
    check(s == EG_OK && planes_ok && rep.struct_size == sizeof(rep) && rep.mode == EG_MODE_HOST &&
              rep.n == RN && rep.finished == want_finished && rep.launches == want_launches &&
              rep.steps == want_launches * steps && rep.mapped == want_launches * RN &&
              rep.compactions == 0 && rep.reorders == 0 && rep.build_s == 0.0 &&
              rep.flags == ((done ? EG_REPORT_DONE : 0u) | (steps == 1 ? EG_REPORT_EXACT_STEPS : 0u)),
          what);
    {   /* the launches by steps per launch (all in the bin of K) and the figures of a fixed-step runner, counted from the closed form */
        int64_t want_bins[EG_K_BINS];
        memset(want_bins, 0, sizeof(want_bins));
        want_bins[k_bin(steps)] = want_launches;
        eg_status fs = EG_FAULT;
        const struct eg_runner_figures fg = figures_of(ctx, r, &fs);
        check(s == EG_OK && bins_equal(&rep, want_bins) && fs == EG_OK && fg.every == steps && fg.k == -1 && fg.go == -1 &&
                  fg.fill == -1.0 && fg.rate == -1.0,
              "a fixed-step run: launches_by_k holds the closed form's launches in the bin of K; the figures' every is K, the band figures none");
    }
    if (done && s == EG_OK) { /* a second run re-syncs the counter to the mask: nothing to launch */
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        check(eg_run(ctx, r, &rep) == EG_OK && rep.launches == 0 && rep.finished == RN,
              "a second eg_run of a finished batch launches nothing");
    }
    check(eg_runner_free(ctx, r) == EG_OK && t[0].deleted == 1 && t[2].deleted == 1,
          "eg_runner_free drops the last plan reference: the planes' deleters run once");
}

static void check_runner(eg_ctx* ctx, eg_unit* axpb) {
    eg_unit *c1 = NULL, *c3 = NULL;
    check(load(ctx, "count1", 0xD1, &c1) == EG_OK && load(ctx, "count3", 0xD3, &c3) == EG_OK,
          "eg_unit_load count1 and count3 (TERMINATED mask, eagle-made counter, finish)");
    if (c1 == NULL || c3 == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int32_t threads[2] = { 1, 3 };
    for (int si = 0; si < 2; ++si)
        for (int ti = 0; ti < 2; ++ti) {
            run_count(ctx, c1, 1, structures[si], threads[ti], 1000);
            run_count(ctx, c3, 3, structures[si], threads[ti], 1000);
            run_count(ctx, c1, 1, structures[si], threads[ti], 20);
            run_count(ctx, c3, 3, structures[si], threads[ti], 20);
        }

    /* a two-plan step: the finishing plan, then y = a*x + b */
    static double k[RN], limit[RN], x[RN], y[RN], want_k[RN];
    static unsigned char mask[RN];
    struct tensor t[3], t3[3], tx, ty;
    count_inputs(k, limit, mask);
    int64_t want_launches = 0, want_finished = 0;
    count_oracle(limit, mask, 1, 1000, want_k, &want_launches, &want_finished);
    for (int64_t i = 0; i < RN; ++i) x[i] = (double)i, y[i] = 0.0;
    const double a = 2.0, b = -1.5;
    eg_plane *px = NULL, *py = NULL;
    eg_plan* plans[2] = { count_plan(ctx, c1, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t), NULL };
    tensor_init(&tx, x, RN, 64);
    tensor_init(&ty, y, RN, 64);
    eg_status s = eg_plane_wrap(ctx, &tx.managed, &px);
    if (s == EG_OK) s = eg_plane_wrap(ctx, &ty.managed, &py);
    if (s == EG_OK) s = plan(ctx, axpb, EG_STRUCTURE_HOST_TEAM, RN, 0, NULL, NULL, &plans[1]);
    if (s == EG_OK) s = bind(ctx, plans[1], py, px, &a, &b);
    eg_runner* r = NULL;
    struct eg_runner_desc d = runner_desc(plans, 2, 1000);
    if (s == EG_OK) s = eg_runner_new(ctx, &d, &r);
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    if (s == EG_OK) s = eg_run(ctx, r, &rep);
    int ok = s == EG_OK && rep.launches == want_launches && rep.finished == RN;
    for (int64_t i = 0; i < RN; ++i) ok &= y[i] == a * x[i] + b && k[i] == want_k[i];
    check(ok, "a two-plan step launches both plans, in order, until the first plan's finish");
    eg_runner_free(ctx, r);
    r = NULL;

    /* refusals: each status and a reason naming the feature */
    const struct { uint32_t flags; int32_t events, steps_reverse, n_derived; int64_t every, window, max_steps;
                   int graph; eg_status status; const char* reason; } bad[] = {
        { EG_RUN_RECORD, 0, 0, 0, 0, 0, 10, 0, EG_BAD_REQUEST, "needs its derived units" },
        { EG_RUN_REORDER, 0, 0, 0, 0, 0, 10, 0, EG_BAD_REQUEST, "no active set" },
        { 1u << 7, 0, 0, 0, 0, 0, 10, 0, EG_BAD_REQUEST, "unknown bits" },
        { EG_RUN_SLOT_FILL, 0, 0, 0, 0, 0, 10, 0, EG_NOT_WRITTEN, "a host runner has none" },
        { 0, EG_EVENTS_REFINE, 0, 0, 0, 0, 10, 0, EG_BAD_REQUEST, "events refine needs the" },
        { 0, 0, EG_STEPS_REVERSE_FUSED, 0, 0, 0, 10, 0, EG_BAD_REQUEST, "steps_reverse FUSED needs EG_RUN_RECORD" },
        { 0, 0, 0, 1, 0, 0, 10, 0, EG_NOT_WRITTEN, "derived units" },
        { 0, 0, 0, 0, 0, 0, 10, 1, EG_BAD_REQUEST, "step_graph" },
        { 0, 0, 0, 0, 5, 0, 10, 0, EG_BAD_REQUEST, "every" },
        { 0, 0, 0, 0, 0, 4, 10, 0, EG_BAD_REQUEST, "window" },
        { 0, 0, 0, 0, 0, 0, 0, 0, EG_BAD_REQUEST, "max_steps" },
    };
    int all = 1;
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); ++i) {
        d = runner_desc(plans, 1, bad[i].max_steps);
        d.flags = bad[i].flags;
        d.events = bad[i].events;
        d.steps_reverse = bad[i].steps_reverse;
        d.n_derived = bad[i].n_derived;
        d.every = bad[i].every;
        d.window = bad[i].window;
        d.step_graphs   = bad[i].graph
            ? &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0,
                  (eg_graph*)&d }
            : NULL;
        d.n_step_graphs = bad[i].graph;
        const int ok1 = eg_runner_new(ctx, &d, &r) == bad[i].status && r == NULL && reason_has(ctx, bad[i].reason);
        if (!ok1) printf("      refusal %zu ('%s') did not hold\n", i, bad[i].reason);
        all &= ok1;
    }
    check(all, "eg_runner_new refuses RECORD, REORDER, SLOT_FILL, unknown flags, events REFINE, steps_reverse FUSED, "
               "derived units, a step_graph, every, window and max_steps < 1, each by name");
    {   /* a refine runner's step graphs: the position and duplicate refusals come before any graph is looked at */
        struct eg_step_graph after
            = { sizeof(struct eg_step_graph), 1, (eg_graph*)&d },
            twice[2]  = { { sizeof(struct eg_step_graph), 0, (eg_graph*)&d },
                { sizeof(struct eg_step_graph), 0, (eg_graph*)&d } };
        d = runner_desc(plans, 1, 10);
        d.events = EG_EVENTS_REFINE;
        d.step_graphs = &after, d.n_step_graphs = 1;
        int ok2 = eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && r == NULL && reason_has(ctx, "put the node before the plan");
        d.step_graphs = twice, d.n_step_graphs = 2;
        ok2 = ok2 && eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && r == NULL && reason_has(ctx, "one tape per graph");
        check(ok2, "a refine runner refuses a step graph after the first plan and the same graph twice, BAD_REQUEST by name");
    }
    eg_plan* swapped[2] = { plans[1], plans[0] };
    d = runner_desc(swapped, 2, 10);
    check(eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && reason_has(ctx, "has no finish"),
          "a first plan without a finish refused BAD_REQUEST");
    eg_plan* twice[2] = { plans[0], plans[0] };
    d = runner_desc(twice, 2, 10);
    check(eg_runner_new(ctx, &d, &r) == EG_NOT_WRITTEN && reason_has(ctx, "second finishing plan"),
          "a second finishing plan in one step refused NOT_WRITTEN");
    eg_plan* p3 = count_plan(ctx, c3, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t3);
    eg_plan* k_step[2] = { p3, plans[1] };
    d = runner_desc(k_step, 2, 10);
    check(eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && reason_has(ctx, "one step per launch"),
          "a several-plan step over a K=3 unit refused BAD_REQUEST");
    const int32_t counter_slot = 3;
    struct eg_bind_desc bd;
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 1;
    bd.plane_slots = &counter_slot;
    bd.planes = &px;
    check(eg_bind(ctx, plans[0], &bd) == EG_BAD_REQUEST && reason_has(ctx, "finished counter"),
          "binding the eagle-made finished counter refused BAD_REQUEST");
    eg_plan* dev = NULL;
    check(plan(ctx, c1, EG_STRUCTURE_DEVICE, RN, 0, NULL, NULL, &dev) == (device_group ? EG_BAD_REQUEST : EG_NOT_WRITTEN) &&
              reason_has(ctx, "DEVICE"),
          "a DEVICE plan of a finishing unit on a host context refused: NOT_WRITTEN without the device group, BAD_REQUEST with it");
    d = runner_desc(plans, 1, 10);
    check(eg_runner_new(ctx, &d, &r) == EG_OK && eg_run_events(ctx, r, NULL, NULL) == EG_BAD_REQUEST &&
              reason_has(ctx, "no refine run") && eg_reverse(ctx, r, NULL, NULL) == EG_BAD_REQUEST &&
              reason_has(ctx, "not recorded"),
          "eg_run_events of a runner that never refined is refused BAD_REQUEST; eg_reverse of a runner without EG_RUN_RECORD is refused BAD_REQUEST");
    check(eg_runner_free(ctx, r) == EG_OK && eg_plan_free(ctx, plans[0]) == EG_OK &&
              eg_plan_free(ctx, plans[1]) == EG_OK && eg_plan_free(ctx, p3) == EG_OK &&
              eg_plane_free(ctx, px) == EG_OK && eg_plane_free(ctx, py) == EG_OK &&
              eg_unit_free(ctx, c1) == EG_OK && eg_unit_free(ctx, c3) == EG_OK,
          "runner, plans, planes and units freed");
    eg_host_threads(ctx, 1);
}

/* ---- reduce, copy, recording --------------------------------------------- */

static void tensor_as(struct tensor* t, uint8_t code, uint8_t bits) {
    t->managed.dl_tensor.dtype.code = code;
    t->managed.dl_tensor.dtype.bits = bits;
}

/* A 2-D (d0, d1) view over the same data (samples last). */
static void tensor_2d(struct tensor* t, int64_t d0, int64_t d1) {
    t->managed.dl_tensor.ndim = 2;
    t->shape[0] = d0;
    t->shape[1] = d1;
}

static eg_plane* wrap(eg_ctx* ctx, struct tensor* t, void* data, int64_t n, uint8_t code, uint8_t bits) {
    eg_plane* p = NULL;
    tensor_init(t, data, n, bits);
    tensor_as(t, code, bits);
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

static eg_status reduce_do(eg_ctx* ctx, eg_plane* in, eg_plane* out, eg_plane* comp, eg_reduce_op op,
                           eg_reduce_policy policy, uint32_t flags) {
    struct eg_reduce_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = flags;
    d.in = in;
    d.out = out;
    d.comp = comp;
    d.op = op;
    d.policy = policy;
    return eg_reduce(ctx, &d);
}

#define NAN_D (0.0 / 0.0)

static void check_reduce(eg_ctx* ctx) {
    enum { N = 100001, M = 20001, NCOL = 3, K = 1000 };
    static double x[N], big[K + 1], zeros[K];
    static float xf[M], bigf[K + 1];
    static int64_t xi[M];
    static int32_t xi32[M];
    static double cols[NCOL * K];
    struct tensor tx, to;
    double out = NAN_D, want_sum = 0, want_max = -1e300, want_min = 1e300;
    for (int i = 0; i < N; ++i) {
        x[i] = (double)((i * 7919) % 1000) - 500.0;
        want_sum += x[i]; /* integers: exact in any order */
        if (x[i] > want_max) want_max = x[i];
        if (x[i] < want_min) want_min = x[i];
    }
    eg_plane* in = wrap(ctx, &tx, x, N, kDLFloat, 64);
    eg_plane* po = wrap(ctx, &to, &out, 1, kDLFloat, 64);
    int ok = in && po;
    ok = ok && reduce_do(ctx, in, po, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_OK && out == want_sum;
    out = NAN_D;
    ok = ok && reduce_do(ctx, in, po, NULL, EG_REDUCE_SUM, EG_REDUCE_FIXED, 0) == EG_OK && out == want_sum;
    out = NAN_D;
    ok = ok && reduce_do(ctx, in, po, NULL, EG_REDUCE_MAX, EG_REDUCE_COMPENSATED, 0) == EG_OK && out == want_max;
    out = NAN_D;
    ok = ok && reduce_do(ctx, in, po, NULL, EG_REDUCE_MIN, EG_REDUCE_COMPENSATED, 0) == EG_OK && out == want_min;
    check(ok, "eg_reduce float64 sum (both policies), max, min over 100001 samples equal the plain loop");

    /* float32 */
    float outf = 0.0f, fsum = 0, fmax = -1e30f, fmin = 1e30f;
    for (int i = 0; i < M; ++i) {
        xf[i] = (float)(i % 13) - 6.0f;
        fsum += xf[i]; /* |partial sum| < 2^24: exact */
        if (xf[i] > fmax) fmax = xf[i];
        if (xf[i] < fmin) fmin = xf[i];
    }
    struct tensor tf, tof;
    eg_plane* pf = wrap(ctx, &tf, xf, M, kDLFloat, 32);
    eg_plane* pof = wrap(ctx, &tof, &outf, 1, kDLFloat, 32);
    ok = pf && pof;
    ok = ok && reduce_do(ctx, pf, pof, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_OK && outf == fsum;
    outf = 0.0f;
    ok = ok && reduce_do(ctx, pf, pof, NULL, EG_REDUCE_MAX, EG_REDUCE_COMPENSATED, 0) == EG_OK && outf == fmax;
    outf = 0.0f;
    ok = ok && reduce_do(ctx, pf, pof, NULL, EG_REDUCE_MIN, EG_REDUCE_COMPENSATED, 0) == EG_OK && outf == fmin;
    check(ok, "eg_reduce float32 sum, max, min equal the plain loop");

    /* a (3, n) samples-last plane reduces column by column */
    double colout[NCOL], wsum[NCOL], wmax[NCOL];
    for (int j = 0; j < NCOL; ++j) {
        wsum[j] = 0;
        wmax[j] = -1e300;
        for (int i = 0; i < K; ++i) {
            cols[j * K + i] = (double)((i * (j + 3)) % 17) - 8.0;
            wsum[j] += cols[j * K + i];
            if (cols[j * K + i] > wmax[j]) wmax[j] = cols[j * K + i];
        }
    }
    struct tensor tcols, tcout;
    eg_plane* pcols = wrap(ctx, &tcols, cols, NCOL * K, kDLFloat, 64);
    eg_plane* pcout = wrap(ctx, &tcout, colout, NCOL, kDLFloat, 64);
    tensor_2d(&tcols, NCOL, K);
    ok = pcols && pcout && reduce_do(ctx, pcols, pcout, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_OK;
    for (int j = 0; j < NCOL; ++j) ok = ok && colout[j] == wsum[j];
    ok = ok && reduce_do(ctx, pcols, pcout, NULL, EG_REDUCE_MAX, EG_REDUCE_COMPENSATED, 0) == EG_OK;
    for (int j = 0; j < NCOL; ++j) ok = ok && colout[j] == wmax[j];
    check(ok, "eg_reduce of a (3, 1000) samples-last plane: each column's sum and max equal the plain loop");

    /* compensated: 2^53 then 1000 ones. The exact sum 2^53 + 1000 is representable; a plain sum is not. */
    big[0] = 9007199254740992.0;
    for (int i = 1; i <= K; ++i) big[i] = 1.0;
    struct tensor tb, thi, tcomp;
    double hi = 0, lo = 0;
    eg_plane* pb = wrap(ctx, &tb, big, K + 1, kDLFloat, 64);
    eg_plane* phi = wrap(ctx, &thi, &hi, 1, kDLFloat, 64);
    eg_plane* plo = wrap(ctx, &tcomp, &lo, 1, kDLFloat, 64);
    ok = pb && phi && plo && reduce_do(ctx, pb, phi, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_OK &&
         hi == 9007199254741992.0;
    hi = lo = NAN_D;
    ok = ok && reduce_do(ctx, pb, phi, plo, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, EG_REDUCE_PAIR) == EG_OK &&
         (long double)hi + (long double)lo == 9007199254741992.0L;
    check(ok, "eg_reduce compensated sum is the exact 2^53 + 1000; the PAIR (hi, comp) sums to it exactly");
    float bf = 0, lf = 0;
    bigf[0] = 16777216.0f;
    for (int i = 1; i <= K; ++i) bigf[i] = 1.0f;
    struct tensor tbf, thf, tlf;
    eg_plane* pbf = wrap(ctx, &tbf, bigf, K + 1, kDLFloat, 32);
    eg_plane* phf = wrap(ctx, &thf, &bf, 1, kDLFloat, 32);
    eg_plane* plf = wrap(ctx, &tlf, &lf, 1, kDLFloat, 32);
    ok = pbf && phf && plf && reduce_do(ctx, pbf, phf, plf, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, EG_REDUCE_PAIR) == EG_OK &&
         (double)bf + (double)lf == 16778216.0;
    check(ok, "eg_reduce float32 PAIR (hi, comp) sums exactly to 2^24 + 1000");

    /* a companion input: each term is x + comp */
    for (int i = 0; i < K; ++i) zeros[i] = 0.25;
    struct tensor tz, tk, tsk;
    double sk = 0.0, want = 0.0;
    for (int i = 0; i < K; ++i) want += (double)i + 0.25;
    static double ramp[K];
    for (int i = 0; i < K; ++i) ramp[i] = (double)i;
    eg_plane* pr = wrap(ctx, &tk, ramp, K, kDLFloat, 64);
    eg_plane* pz = wrap(ctx, &tz, zeros, K, kDLFloat, 64);
    eg_plane* psk = wrap(ctx, &tsk, &sk, 1, kDLFloat, 64);
    ok = pr && pz && psk && reduce_do(ctx, pr, psk, pz, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_OK && sk == want;
    check(ok, "eg_reduce with a companion input sums x + comp (499750)");

    /* integers and ALL */
    int64_t oi = 0, wi = 0, wimax = -1;
    int32_t o32 = 0, w32max = -1000;
    for (int i = 0; i < M; ++i) {
        xi[i] = (int64_t)i * 3000000007LL % 1000003 - 400000;
        wi += xi[i];
        if (xi[i] > wimax) wimax = xi[i];
        xi32[i] = (int32_t)(i % 101) - 50;
        if (xi32[i] > w32max) w32max = xi32[i];
    }
    struct tensor ti, toi, t32, to32;
    eg_plane* pi = wrap(ctx, &ti, xi, M, kDLInt, 64);
    eg_plane* poi = wrap(ctx, &toi, &oi, 1, kDLInt, 64);
    eg_plane* p32 = wrap(ctx, &t32, xi32, M, kDLInt, 32);
    eg_plane* po32 = wrap(ctx, &to32, &o32, 1, kDLInt, 32);
    ok = pi && poi && p32 && po32 && reduce_do(ctx, pi, poi, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_OK && oi == wi;
    ok = ok && reduce_do(ctx, pi, poi, NULL, EG_REDUCE_MAX, EG_REDUCE_COMPENSATED, 0) == EG_OK && oi == wimax;
    ok = ok && reduce_do(ctx, p32, po32, NULL, EG_REDUCE_MAX, EG_REDUCE_COMPENSATED, 0) == EG_OK && o32 == w32max;
    static unsigned char mask[M];
    unsigned char mo = 7;
    memset(mask, 1, sizeof(mask));
    struct tensor tm, tmo;
    eg_plane* pm = wrap(ctx, &tm, mask, M, kDLBool, 8);
    eg_plane* pmo = wrap(ctx, &tmo, &mo, 1, kDLBool, 8);
    ok = ok && pm && pmo && reduce_do(ctx, pm, pmo, NULL, EG_REDUCE_ALL, EG_REDUCE_COMPENSATED, 0) == EG_OK && mo == 1;
    mask[M - 3] = 0;
    ok = ok && reduce_do(ctx, pm, pmo, NULL, EG_REDUCE_ALL, EG_REDUCE_COMPENSATED, 0) == EG_OK && mo == 0;
    check(ok, "eg_reduce int64 sum and max, int32 max, and ALL over a bool mask equal the plain loop");

    /* refusals */
    unsigned char dummy = 0;
    uint32_t u32[4] = { 1, 2, 3, 4 }, u32o[1] = { 0 };
    struct tensor tu, tuo, te, tbadout;
    eg_plane* pu = wrap(ctx, &tu, u32, 4, kDLUInt, 32);
    eg_plane* puo = wrap(ctx, &tuo, u32o, 1, kDLUInt, 32);
    eg_plane* pe = wrap(ctx, &te, &dummy, 0, kDLFloat, 64);
    eg_plane* pbad = wrap(ctx, &tbadout, &colout, 3, kDLFloat, 64);
    int all = pu && puo && pe && pbad;
    all = all && reduce_do(ctx, pm, pmo, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_NOT_WRITTEN && reason_has(ctx, "bool plane takes op ALL");
    all = all && reduce_do(ctx, in, po, NULL, EG_REDUCE_ALL, EG_REDUCE_COMPENSATED, 0) == EG_NOT_WRITTEN && reason_has(ctx, "ALL takes a bool plane");
    all = all && reduce_do(ctx, pu, puo, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_NOT_WRITTEN && reason_has(ctx, "dtype");
    all = all && reduce_do(ctx, in, po, plo, EG_REDUCE_MAX, EG_REDUCE_COMPENSATED, 0) == EG_NOT_WRITTEN && reason_has(ctx, "comp takes");
    all = all && reduce_do(ctx, pi, poi, poi, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, EG_REDUCE_PAIR) == EG_NOT_WRITTEN && reason_has(ctx, "comp takes");
    all = all && reduce_do(ctx, pb, phi, plf, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, EG_REDUCE_PAIR) == EG_BAD_REQUEST && reason_has(ctx, "comp dtype");
    all = all && reduce_do(ctx, pb, phi, plo, EG_REDUCE_SUM, EG_REDUCE_FIXED, EG_REDUCE_PAIR) == EG_NOT_WRITTEN && reason_has(ctx, "policy FIXED");
    all = all && reduce_do(ctx, pb, phi, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, EG_REDUCE_PAIR) == EG_BAD_REQUEST && reason_has(ctx, "comp, which is NULL");
    all = all && reduce_do(ctx, in, poi, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_BAD_REQUEST && reason_has(ctx, "out dtype");
    all = all && reduce_do(ctx, in, pbad, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_BAD_REQUEST && reason_has(ctx, "out must have shape");
    all = all && reduce_do(ctx, pe, po, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_BAD_REQUEST && reason_has(ctx, "no samples");
    all = all && reduce_do(ctx, in, in, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_BAD_REQUEST;
    all = all && reduce_do(ctx, in, po, NULL, (eg_reduce_op)9, EG_REDUCE_COMPENSATED, 0) == EG_BAD_REQUEST && reason_has(ctx, "unknown reduce op");
    all = all && reduce_do(ctx, in, po, NULL, EG_REDUCE_SUM, (eg_reduce_policy)9, 0) == EG_BAD_REQUEST && reason_has(ctx, "unknown reduce policy");
    all = all && reduce_do(ctx, in, po, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 1u << 5) == EG_BAD_REQUEST && reason_has(ctx, "unknown bits");
    all = all && reduce_do(ctx, NULL, po, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_BAD_REQUEST;
    check(all, "eg_reduce refuses each op/dtype/policy pair the host does not serve NOT_WRITTEN and each "
               "shape, dtype, flag or handle fault BAD_REQUEST, by name");
    uint64_t u64[3] = { ((uint64_t)1 << 40) + 7, ((uint64_t)1 << 33) + 1, ((uint64_t)1 << 63) + 5 }, u64_min = 0, u64_max = 0;
    struct tensor t64, t64_min, t64_max;
    eg_plane *p64 = wrap(ctx, &t64, u64, 3, kDLUInt, 64), *p64_min = wrap(ctx, &t64_min, &u64_min, 1, kDLUInt, 64),
             *p64_max = wrap(ctx, &t64_max, &u64_max, 1, kDLUInt, 64);
    check(p64 && p64_min && p64_max && reduce_do(ctx, p64, p64_min, NULL, EG_REDUCE_MIN, EG_REDUCE_COMPENSATED, 0) == EG_OK && u64_min == u64[1]
            && reduce_do(ctx, p64, p64_max, NULL, EG_REDUCE_MAX, EG_REDUCE_COMPENSATED, 0) == EG_OK && u64_max == u64[2],
        "eg_reduce uint64 min and max over values above 2^32 give the smallest and the largest element");
    eg_plane_free(ctx, p64);
    eg_plane_free(ctx, p64_min);
    eg_plane_free(ctx, p64_max);

    /* copy */
    static double src[K], dst[K];
    static float dstf[K];
    for (int i = 0; i < K; ++i) src[i] = (double)i * 0.1, dst[i] = -1.0;
    struct tensor ts, td, tdf;
    eg_plane* ps = wrap(ctx, &ts, src, K, kDLFloat, 64);
    eg_plane* pd = wrap(ctx, &td, dst, K, kDLFloat, 64);
    eg_plane* pdf = wrap(ctx, &tdf, dstf, K, kDLFloat, 32);
    ok = ps && pd && pdf && eg_copy(ctx, ps, pd) == EG_OK && memcmp(src, dst, sizeof(src)) == 0;
    ok = ok && eg_copy(ctx, ps, ps) == EG_OK;
    check(ok, "eg_copy moves a float64 plane bitwise (and onto itself does nothing)");
    td.managed.flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
    all = eg_copy(ctx, ps, pdf) == EG_BAD_REQUEST && reason_has(ctx, "one shape and dtype");
    all = all && eg_copy(ctx, ps, pe) == EG_BAD_REQUEST;
    all = all && eg_copy(ctx, ps, pd) == EG_BAD_REQUEST && reason_has(ctx, "read-only");
    all = all && eg_copy(ctx, ps, NULL) == EG_BAD_REQUEST;
    check(all, "eg_copy refuses a dtype or shape mismatch, a read-only dst and a NULL plane BAD_REQUEST");
    eg_plane* planes[] = { in, po, pf, pof, pcols, pcout, pb, phi, plo, pbf, phf, plf, pr, pz, psk, pi, poi, p32, po32,
                           pm, pmo, pu, puo, pe, pbad, ps, pd, pdf };
    all = 1;
    for (size_t i = 0; i < sizeof(planes) / sizeof(planes[0]); ++i) all &= eg_plane_free(ctx, planes[i]) == EG_OK;
    check(all, "reduce and copy planes freed");
}

/* A cell plane over one int32 of the caller's. */
static eg_plane* cell_at(eg_ctx* ctx, struct tensor* t, int32_t* p) { return wrap(ctx, t, p, 1, kDLInt, 32); }

/* Record one conditional of `kind` whose arm i copies src[i] into out; returns the graph. */
static eg_graph* record_copy_cond(eg_ctx* ctx, eg_cond_kind kind, int32_t n_arms, eg_plane* cell, eg_plane* const* src,
                                  eg_plane* out) {
    struct eg_cond_desc d;
    eg_graph* g = NULL;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = kind;
    d.n_arms = n_arms;
    d.cell = cell;
    int32_t arms = kind == EG_COND_IF_ELSE ? 2 : kind == EG_COND_SWITCH ? n_arms : 1;
    int ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK;
    for (int32_t i = 0; ok && i < arms; ++i) {
        ok = eg_copy(ctx, src[i], out) == EG_OK;
        if (ok && i + 1 < arms) ok = eg_record_cond_arm(ctx) == EG_OK;
    }
    ok = ok && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    return ok ? g : NULL;
}

/* ---- step graphs: per-step work of a runner ------------------------------ */

/* The per-step work y <- a*y + b on the host: copy y into x, then launch axpb (y = a*x + b). A step graph holds these two
 * calls (the launch inside an IF when `conditional`); the plain loop writes them as calls ahead of the count launch. */
struct step_work {
    eg_plan *pa, *pc;
    eg_plane *px, *py, *pcell;
    int32_t flag;
    int conditional;
};

static void step_work_plain(eg_ctx* ctx, const struct step_work* w, int64_t steps) {
    for (int64_t s = 0; s < steps; ++s) {
        eg_copy(ctx, w->py, w->px);
        if (!w->conditional || w->flag != 0) eg_launch(ctx, w->pa, NULL);
        eg_launch(ctx, w->pc, NULL);
    }
}

static eg_graph* step_work_record(eg_ctx* ctx, const struct step_work* w) {
    eg_graph* g = NULL;
    int ok = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, w->py, w->px) == EG_OK;
    if (ok && w->conditional) {
        struct eg_cond_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.kind = EG_COND_IF;
        d.cell = w->pcell;
        ok = eg_record_cond_begin(ctx, &d) == EG_OK && eg_launch(ctx, w->pa, NULL) == EG_OK && eg_record_cond_end(ctx) == EG_OK;
    } else if (ok) {
        ok = eg_launch(ctx, w->pa, NULL) == EG_OK;
    }
    return ok && eg_record_end(ctx, NULL, &g) == EG_OK ? g : NULL;
}

/* One batch of the count unit `cu` with the step work attached as the runner's step graph (graphed: `every` and `flags` as
 * the runner's), or written into a plain loop of `plain_steps` steps over count1's plan (`cu` is then count1). Fills y and k
 * and the runner's launch count; `ran` is 0 when a call failed. */
static void step_graph_case(eg_ctx* ctx, eg_unit* axpb, eg_unit* cu, eg_structure structure, int32_t threads, int conditional,
                            int32_t flag, int graphed, int64_t every, int64_t plain_steps, double* y_out, double* k_out,
                            int64_t* launches, int* ran) {
    static double k[RN], limit[RN], x[RN], y[RN];
    static unsigned char mask[RN];
    struct tensor t[3], tx, ty, tc;
    const double a = 1.0009765625, b = 0.5;
    count_inputs(k, limit, mask);
    for (int64_t i = 0; i < RN; ++i) x[i] = 0.0, y[i] = 1.0 + (double)(i % 7) * 0.125;
    eg_host_threads(ctx, threads);
    struct step_work w;
    memset(&w, 0, sizeof(w));
    w.flag = flag;
    w.conditional = conditional;
    w.px = wrap(ctx, &tx, x, RN, kDLFloat, 64);
    w.py = wrap(ctx, &ty, y, RN, kDLFloat, 64);
    w.pcell = cell_at(ctx, &tc, &w.flag);
    w.pc = count_plan(ctx, cu, structure, k, limit, mask, t);
    eg_status s = w.px && w.py && w.pcell && w.pc ? plan(ctx, axpb, structure, RN, 0, NULL, NULL, &w.pa) : EG_FAULT;
    if (s == EG_OK) s = bind(ctx, w.pa, w.py, w.px, &a, &b);
    *launches = plain_steps;
    if (s == EG_OK && graphed) {
        eg_graph* g = step_work_record(ctx, &w);
        eg_runner* r = NULL;
        struct eg_runner_desc d = runner_desc(&w.pc, 1, 1000);
        d.every = every;
        d.step_graphs
            = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, g },
            d.n_step_graphs = 1;
        s = g ? eg_runner_new(ctx, &d, &r) : EG_FAULT;
        if (s == EG_OK && graphed == 2) s = eg_graph_free(ctx, g);    /* the runner's reference keeps the graph alive */
        struct eg_run_report rep;
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        if (s == EG_OK) s = eg_run(ctx, r, &rep);
        *launches = rep.launches;
        if (s == EG_OK) s = eg_runner_free(ctx, r);
        if (s == EG_OK && graphed != 2) s = eg_graph_free(ctx, g);
    } else if (s == EG_OK) {
        step_work_plain(ctx, &w, plain_steps);
    }
    *ran = s == EG_OK;
    memcpy(y_out, y, sizeof(y));
    memcpy(k_out, k, sizeof(k));
    eg_plan_free(ctx, w.pa);
    eg_plan_free(ctx, w.pc);
    eg_plane_free(ctx, w.px);
    eg_plane_free(ctx, w.py);
    eg_plane_free(ctx, w.pcell);
}

/* The reorder threshold (4096 samples, as the Python active set's MIN_REORDER_SPAN): a reordering runner over n samples reports the reorders it
 * ran, 0 below the threshold, and either way leaves k in sample order, as the closed form of the plain count. */
static void reorder_threshold_case(eg_ctx* ctx, eg_unit* a1, int64_t n, int want_reorders) {
    static double k[4200], limit[4200];
    static unsigned char mask[4200];
    struct tensor t[3];
    char what[200];
    for (int64_t i = 0; i < n; ++i) k[i] = 0.0, limit[i] = (double)(1 + (i * 37) % 50), mask[i] = i % 97 == 0;
    tensor_init(&t[0], k, n, 64);
    tensor_init(&t[1], limit, n, 64);
    mask_init(&t[2], mask, n);
    eg_plane *pk = NULL, *pl = NULL, *pm = NULL;
    eg_plan* p = NULL;
    eg_status s = eg_plane_wrap(ctx, &t[0].managed, &pk);
    if (s == EG_OK) s = eg_plane_wrap(ctx, &t[1].managed, &pl);
    if (s == EG_OK) s = eg_plane_wrap(ctx, &t[2].managed, &pm);
    if (s == EG_OK) s = plan(ctx, a1, EG_STRUCTURE_HOST_TEAM, n, 0, NULL, NULL, &p);
    if (s == EG_OK) s = bind_count(ctx, p, pk, pl, pm);
    eg_runner* r = NULL;
    struct eg_runner_desc d = runner_desc(&p, 1, 1000);
    d.every = 4;
    d.flags = EG_RUN_REORDER;
    d.reorder_theta = 0.5;
    if (s == EG_OK) s = eg_runner_new(ctx, &d, &r);
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    if (s == EG_OK) s = eg_run(ctx, r, &rep);
    int ok = s == EG_OK && rep.finished == n;
    for (int64_t i = 0; i < n; ++i) ok &= k[i] == (mask[i] && i % 97 == 0 ? 0.0 : limit[i]);
    snprintf(what, sizeof(what), "a reordering runner over %lld samples (%s the 4096 threshold) reports %s reorders and leaves k in sample order",
             (long long)n, want_reorders ? "at or above" : "below", want_reorders ? "some" : "no");
    check(ok && (want_reorders ? rep.reorders > 0 : rep.reorders == 0), what);
    eg_runner_free(ctx, r);
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, pk), eg_plane_free(ctx, pl), eg_plane_free(ctx, pm);
}

static void check_reorder_threshold(eg_ctx* ctx) {
    eg_unit* a1 = NULL;
    if (load(ctx, "count1a", 0xE1, &a1) != EG_OK) {
        check(0, "reorder threshold: count1a loaded");
        return;
    }
    reorder_threshold_case(ctx, a1, 1000, 0);
    reorder_threshold_case(ctx, a1, 4095, 0);
    reorder_threshold_case(ctx, a1, 4096, 1);
}

static void check_step_graph(eg_ctx* ctx, eg_unit* axpb) {
    eg_unit *c1 = NULL, *a1 = NULL;
    if (load(ctx, "count1", 0xD1, &c1) != EG_OK || load(ctx, "count1a", 0xE1, &a1) != EG_OK) {
        check(0, "step graph: count1 and count1a loaded");
        return;
    }
    static double yg[RN], kg[RN], yp[RN], kp[RN], k0[RN], l0[RN], y0[RN], want_k[RN];
    static unsigned char m0[RN];
    count_inputs(k0, l0, m0);
    for (int64_t i = 0; i < RN; ++i) y0[i] = 1.0 + (double)(i % 7) * 0.125;
    int64_t want_launches = 0, want_finished = 0;
    count_oracle(l0, m0, 1, 1000, want_k, &want_launches, &want_finished);
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int32_t threads[2] = { 1, 3 };
    for (int si = 0; si < 2; ++si) {
        int64_t launches = 0, ignore = 0;
        int ran_g = 0, ran_p = 0;
        step_graph_case(ctx, axpb, c1, structures[si], threads[si], 0, 1, 1, 0, 0, yg, kg, &launches, &ran_g);
        step_graph_case(ctx, axpb, c1, structures[si], threads[si], 0, 1, 0, 0, launches, yp, kp, &ignore, &ran_p);
        check(ran_g && ran_p && launches == want_launches && memcmp(yg, yp, sizeof(yg)) == 0 && memcmp(kg, kp, sizeof(kg)) == 0 &&
                  memcmp(kg, want_k, sizeof(kg)) == 0 && memcmp(yg, y0, sizeof(yg)) != 0,
              "a step graph of a copy and a launch runs once per step: y and k equal the plain loop with the same work, bitwise");
        step_graph_case(ctx, axpb, c1, structures[si], threads[si], 1, 1, 1, 0, 0, yg, kg, &launches, &ran_g);
        step_graph_case(ctx, axpb, c1, structures[si], threads[si], 1, 1, 0, 0, launches, yp, kp, &ignore, &ran_p);
        check(ran_g && ran_p && memcmp(yg, yp, sizeof(yg)) == 0 && memcmp(yg, y0, sizeof(yg)) != 0,
              "a step graph with a conditional whose cell is set: bitwise the plain loop that takes the arm");
        step_graph_case(ctx, axpb, c1, structures[si], threads[si], 1, 0, 1, 0, 0, yg, kg, &launches, &ran_g);
        check(ran_g && launches == want_launches && memcmp(yg, y0, sizeof(yg)) == 0 && memcmp(kg, want_k, sizeof(kg)) == 0,
              "a step graph whose conditional cell is clear leaves y untouched and the plans' k as the closed form");
    }
    {   /* the graph freed by its caller before the run: the runner holds it */
        int64_t launches = 0, ignore = 0;
        int ran_g = 0, ran_p = 0;
        step_graph_case(ctx, axpb, c1, EG_STRUCTURE_HOST_TEAM, 3, 0, 1, 2, 0, 0, yg, kg, &launches, &ran_g);
        step_graph_case(ctx, axpb, c1, EG_STRUCTURE_HOST_TEAM, 3, 0, 1, 0, 0, launches, yp, kp, &ignore, &ran_p);
        check(ran_g && ran_p && launches == want_launches && memcmp(yg, yp, sizeof(yg)) == 0 && memcmp(kg, kp, sizeof(kg)) == 0,
              "eg_graph_free of a step graph before the run: the runner's reference keeps it, values bitwise the plain loop");
    }
    {   /* an active set: the graph runs ahead of each launch, so as often as the plain loop steps */
        int64_t launches = 0;
        int ran_g = 0;
        step_graph_case(ctx, axpb, a1, EG_STRUCTURE_HOST_TEAM, 3, 0, 1, 1, 4, 0, yg, kg, &launches, &ran_g);
        step_graph_case(ctx, axpb, c1, EG_STRUCTURE_HOST_TEAM, 3, 0, 1, 0, 0, want_launches, yp, kp, &launches, &ran_g);
        check(ran_g && memcmp(yg, yp, sizeof(yg)) == 0 && memcmp(kg, kp, sizeof(kg)) == 0,
              "a step graph on a runner with an active set (every 4) runs once per step: bitwise the plain loop");
    }
    {   /* refusals, each by name */
        static double k[RN], limit[RN], x[RN], y[RN];
        static unsigned char mask[RN];
        struct tensor t[3], t3[3], tx, ty;
        const double a = 2.0, b = 1.0;
        count_inputs(k, limit, mask);
        eg_unit* c3 = NULL;
        load(ctx, "count3", 0xD3, &c3);
        eg_plane* px = wrap(ctx, &tx, x, RN, kDLFloat, 64);
        eg_plane* py = wrap(ctx, &ty, y, RN, kDLFloat, 64);
        eg_plan* pa = NULL;
        eg_plan* pc = count_plan(ctx, c1, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t);
        eg_plan* pa1 = count_plan(ctx, a1, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t3);
        eg_plan* p3 = c3 ? count_plan(ctx, c3, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t3) : NULL;
        eg_status s = px && py && pc && pa1 && p3 ? plan(ctx, axpb, EG_STRUCTURE_HOST_TEAM, RN, 0, NULL, NULL, &pa) : EG_FAULT;
        if (s == EG_OK) s = bind(ctx, pa, py, px, &a, &b);
        struct step_work w = { pa, pc, px, py, NULL, 0, 0 };
        eg_graph* g = s == EG_OK ? step_work_record(ctx, &w) : NULL;
        eg_runner* r = NULL;
        int all = g != NULL;
        struct eg_runner_desc d = runner_desc(&pa1, 1, 1000);
        d.flags = EG_RUN_REORDER;
        d.reorder_theta = 0.5;
        d.step_graphs
            = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, g },
            d.n_step_graphs = 1;
        all = all && eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && r == NULL && reason_has(ctx, "only step_graphs[0] touches");
        d = runner_desc(&p3, 1, 1000);
        d.step_graphs
            = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, g },
            d.n_step_graphs = 1;
        all = all && eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && r == NULL && reason_has(ctx, "one step per launch");
        d = runner_desc(&pc, 1, 1000);
        d.step_graphs
            = &(struct eg_step_graph){ sizeof(struct eg_step_graph), 0, g },
            d.n_step_graphs = 1;
        all = all && eg_runner_new(ctx, &d, &r) == EG_OK && eg_graph_free(ctx, g) == EG_OK;
        all = all && eg_graph_free(ctx, g) == EG_BAD_REQUEST && reason_has(ctx, "already freed") && eg_runner_free(ctx, r) == EG_OK;
        check(all, "a step graph: reorder refused for a per-sample plane only the graph touches, a K=3 unit refused, the graph "
                   "freed once by the caller while its runner holds it, each by name");
        eg_plan_free(ctx, pa);
        eg_plan_free(ctx, pc);
        eg_plan_free(ctx, pa1);
        eg_plan_free(ctx, p3);
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, py);
    }
}

/* ---- step graphs at positions among a step's plans ----------------------- */

/* The items a step is written from: the two plans (the count plan is always first of the plans) and the copies the graphs hold. */
enum step_item { ITEM_COUNT, ITEM_AXPB, ITEM_Y_TO_X, ITEM_X_TO_KS, ITEM_K_TO_KS, ITEM_K_TO_KT, N_ITEMS };

struct pos_fix {
    eg_plan *pa, *pc;
    eg_plane *px, *py, *pk, *pks, *pkt;
};

struct pos_state {
    double x[RN], y[RN], k[RN], ks[RN], kt[RN];
};

/* The copy an item holds: its source and destination plane. */
static void item_copy(const struct pos_fix* f, enum step_item it, eg_plane** src, eg_plane** dst) {
    *src = it == ITEM_Y_TO_X ? f->py : it == ITEM_X_TO_KS ? f->px : f->pk;
    *dst = it == ITEM_Y_TO_X ? f->px : it == ITEM_K_TO_KT ? f->pkt : f->pks;
}

/* Run the step written as `items` for one batch: as a runner whose plans are the plan items in order and whose step graphs are the copy
 * items at their positions (graphed), or as the hand-written loop of `plain_steps` steps doing the items in order. Leaves the planes in `out`. */
static int run_items(eg_ctx* ctx, eg_unit* axpb, eg_unit* c1, eg_structure structure, int32_t threads, const enum step_item* items,
                     int n_items, int graphed, int64_t plain_steps, struct pos_state* out, int64_t* launches) {
    static struct pos_state st;
    static double limit[RN];
    static unsigned char mask[RN];
    struct tensor t[3], tx, ty, tk, tks, tkt;
    const double a = 1.0009765625, b = 0.5;
    count_inputs(st.k, limit, mask);
    for (int64_t i = 0; i < RN; ++i) st.x[i] = 0.0, st.y[i] = 1.0 + (double)(i % 7) * 0.125, st.ks[i] = st.kt[i] = -1.0;
    eg_host_threads(ctx, threads);
    struct pos_fix f;
    memset(&f, 0, sizeof(f));
    f.px = wrap(ctx, &tx, st.x, RN, kDLFloat, 64);
    f.py = wrap(ctx, &ty, st.y, RN, kDLFloat, 64);
    f.pk = wrap(ctx, &tk, st.k, RN, kDLFloat, 64);
    f.pks = wrap(ctx, &tks, st.ks, RN, kDLFloat, 64);
    f.pkt = wrap(ctx, &tkt, st.kt, RN, kDLFloat, 64);
    f.pc = count_plan(ctx, c1, structure, st.k, limit, mask, t);
    eg_status s = f.px && f.py && f.pk && f.pks && f.pkt && f.pc ? plan(ctx, axpb, structure, RN, 0, NULL, NULL, &f.pa) : EG_FAULT;
    if (s == EG_OK) s = bind(ctx, f.pa, f.py, f.px, &a, &b);
    if (s == EG_OK && graphed) {
        eg_plan* plans[N_ITEMS];
        struct eg_step_graph graphs[N_ITEMS];
        int n_plans = 0, n_graphs = 0;
        for (int i = 0; s == EG_OK && i < n_items; ++i) {
            if (items[i] == ITEM_COUNT || items[i] == ITEM_AXPB) {
                plans[n_plans++] = items[i] == ITEM_COUNT ? f.pc : f.pa;
                continue;
            }
            eg_plane *src, *dst;
            item_copy(&f, items[i], &src, &dst);
            graphs[n_graphs].struct_size = sizeof(struct eg_step_graph);
            graphs[n_graphs].graph = NULL;
            graphs[n_graphs].before_plan = n_plans;
            s = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, src, dst) == EG_OK && eg_record_end(ctx, NULL, &graphs[n_graphs].graph) == EG_OK ? EG_OK : EG_FAULT;
            ++n_graphs;
        }
        eg_runner* r = NULL;
        struct eg_runner_desc d = runner_desc(plans, n_plans, 1000);
        d.step_graphs = graphs;
        d.n_step_graphs = n_graphs;
        struct eg_run_report rep;
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        if (s == EG_OK) s = eg_runner_new(ctx, &d, &r);
        if (s == EG_OK) s = eg_run(ctx, r, &rep);
        *launches = rep.launches;
        if (s == EG_OK) s = eg_runner_free(ctx, r);
        for (int i = 0; i < n_graphs; ++i) eg_graph_free(ctx, graphs[i].graph);
    } else if (s == EG_OK) {
        for (int64_t step = 0; step < plain_steps; ++step)
            for (int i = 0; i < n_items; ++i) {
                eg_plane *src, *dst;
                if (items[i] == ITEM_COUNT || items[i] == ITEM_AXPB) {
                    eg_launch(ctx, items[i] == ITEM_COUNT ? f.pc : f.pa, NULL);
                } else {
                    item_copy(&f, items[i], &src, &dst);
                    eg_copy(ctx, src, dst);
                }
            }
    }
    memcpy(out, &st, sizeof(st));
    eg_plan_free(ctx, f.pa);
    eg_plan_free(ctx, f.pc);
    eg_plane_free(ctx, f.px), eg_plane_free(ctx, f.py), eg_plane_free(ctx, f.pk), eg_plane_free(ctx, f.pks), eg_plane_free(ctx, f.pkt);
    return s == EG_OK;
}

/* The step `items` as a runner against the hand-written loop of the same order: every plane bitwise equal. */
static int items_match(eg_ctx* ctx, eg_unit* axpb, eg_unit* c1, eg_structure structure, int32_t threads, const enum step_item* items, int n_items,
                       struct pos_state* graphed) {
    static struct pos_state plain;
    int64_t launches = 0, ignore = 0;
    return run_items(ctx, axpb, c1, structure, threads, items, n_items, 1, 0, graphed, &launches) &&
           run_items(ctx, axpb, c1, structure, threads, items, n_items, 0, launches, &plain, &ignore) &&
           memcmp(graphed, &plain, sizeof(plain)) == 0;
}

static void check_step_positions(eg_ctx* ctx, eg_unit* axpb) {
    eg_unit* c1 = NULL;
    if (load(ctx, "count1", 0xD1, &c1) != EG_OK) {
        check(0, "step graph positions: count1 loaded");
        return;
    }
    static struct pos_state got;
    static double k0[RN], l0[RN], want_k[RN];
    static unsigned char m0[RN];
    int64_t want_launches = 0, want_finished = 0;
    count_inputs(k0, l0, m0);
    count_oracle(l0, m0, 1, 1000, want_k, &want_launches, &want_finished);
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int32_t threads[2] = { 1, 3 };
    const enum step_item after[] = { ITEM_COUNT, ITEM_K_TO_KS };
    const enum step_item around[] = { ITEM_K_TO_KS, ITEM_COUNT, ITEM_K_TO_KT };
    const enum step_item between[] = { ITEM_COUNT, ITEM_Y_TO_X, ITEM_AXPB };
    const enum step_item last[] = { ITEM_COUNT, ITEM_AXPB, ITEM_Y_TO_X };
    const enum step_item chain[] = { ITEM_COUNT, ITEM_AXPB, ITEM_Y_TO_X, ITEM_X_TO_KS };
    for (int si = 0; si < 2; ++si) {
        check(items_match(ctx, axpb, c1, structures[si], threads[si], after, 2, &got) && memcmp(got.ks, want_k, sizeof(want_k)) == 0,
              "[plan, graph]: the graph runs after the plan (its snapshot is the final k), bitwise the hand-written loop of the same order");
        check(items_match(ctx, axpb, c1, structures[si], threads[si], around, 3, &got) && memcmp(got.kt, want_k, sizeof(want_k)) == 0 &&
                  memcmp(got.ks, want_k, sizeof(want_k)) != 0,
              "[graph, plan, graph]: the first graph runs ahead of the plan (its snapshot lags the final k), the last after it, bitwise the hand-written loop");
        static struct pos_state after_both;
        check(items_match(ctx, axpb, c1, structures[si], threads[si], between, 3, &got) &&
                  items_match(ctx, axpb, c1, structures[si], threads[si], last, 3, &after_both) && memcmp(got.y, after_both.y, sizeof(got.y)) != 0,
              "a two-plan step with a graph between the plans: bitwise the hand-written loop of the same order, and not the step with the graph after both");
        check(items_match(ctx, axpb, c1, structures[si], threads[si], chain, 4, &got) && memcmp(got.ks, got.x, sizeof(got.ks)) == 0,
              "two graphs at one position run in array order: bitwise the hand-written loop of the same order");
    }
    {   /* refusals, each by name */
        static double k[RN], limit[RN];
        static unsigned char mask[RN];
        struct tensor t[3], tx, ty;
        count_inputs(k, limit, mask);
        eg_plane* px = wrap(ctx, &tx, k, RN, kDLFloat, 64);
        eg_plane* py = wrap(ctx, &ty, limit, RN, kDLFloat, 64);
        eg_plan* pc = count_plan(ctx, c1, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t);
        eg_graph *g1 = NULL, *g2 = NULL;
        int ok = px && py && pc && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, px, py) == EG_OK && eg_record_end(ctx, NULL, &g1) == EG_OK;
        ok = ok && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, py, px) == EG_OK && eg_record_end(ctx, NULL, &g2) == EG_OK;
        struct eg_step_graph list[2]
            = { { sizeof(struct eg_step_graph), 1, g1 },
                  { sizeof(struct eg_step_graph), 0, g2 } };
        eg_runner* r = NULL;
        struct eg_runner_desc d = runner_desc(&pc, 1, 1000);
        d.step_graphs = list;
        d.n_step_graphs = 2;
        int all = ok && eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && r == NULL && reason_has(ctx, "positions must not decrease");
        list[0].before_plan = 0, list[1].before_plan = 2;
        all = all && eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && r == NULL && reason_has(ctx, "outside 0 .. n_plans");
        list[1].before_plan = -1;
        all = all && eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && r == NULL && reason_has(ctx, "outside 0 .. n_plans");
        d.step_graphs = NULL;
        all = all && eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && r == NULL && reason_has(ctx, "needs step_graphs");
        list[1].before_plan = 1;
        /* element 0 of another size, element 1 past the end of readable memory:
         * the refusal comes before element 1 is addressed, or the call faults
         */
        struct eg_step_graph* fenced
            = fenced_tail(sizeof(struct eg_step_graph));
        int arrays = fenced != NULL;
        if (fenced) {
            *fenced             = list[0];
            fenced->struct_size = (uint32_t)sizeof(struct eg_step_graph) + 8u;
            d.step_graphs       = fenced;
            arrays = eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && r == NULL
                && refused_size(ctx, "eg_step_graph[0]",
                    (uint32_t)sizeof(struct eg_step_graph) + 8u,
                    sizeof(struct eg_step_graph));
            unfence(fenced, sizeof(struct eg_step_graph));
        }
        list[1].struct_size = (uint32_t)sizeof(struct eg_step_graph) - 8u;
        d.step_graphs = list;
        arrays = arrays && eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST
            && r == NULL
            && refused_size(ctx, "eg_step_graph[1]",
                (uint32_t)sizeof(struct eg_step_graph) - 8u,
                sizeof(struct eg_step_graph));
        check(arrays,
            "an input array whose element 0 has another size is refused naming "
            "it before element 1 is read, "
            "and an element after it of another size is refused naming its "
            "index");
        list[1].struct_size = sizeof(struct eg_step_graph);
        all                 = all && eg_runner_new(ctx, &d, &r) == EG_OK;
        struct eg_runner_figures rf;
        memset(&rf, 0x5a, sizeof(rf));
        rf.struct_size = (uint32_t)sizeof(rf) - 8u;
        struct eg_run_report rep;
        memset(&rep, 0x5a, sizeof(rep));
        rep.struct_size = (uint32_t)sizeof(rep) - 8u;
        check(all && eg_runner_figures(ctx, r, &rf) == EG_BAD_REQUEST
                && refused_size(ctx, "eg_runner_figures",
                    (uint32_t)sizeof(rf) - 8u, sizeof(rf))
                && ((const unsigned char*)&rf)[sizeof(rf) - 1] == 0x5a
                && eg_run(ctx, r, &rep) == EG_BAD_REQUEST
                && refused_size(ctx, "eg_run_report",
                    (uint32_t)sizeof(rep) - 8u, sizeof(rep))
                && ((const unsigned char*)&rep)[sizeof(rep) - 1] == 0x5a,
            "eg_runner_figures and eg_run: an OUTPUT struct of another size is "
            "refused naming both sizes and nothing of "
            "it is written");
        all = all && eg_runner_free(ctx, r) == EG_OK;
        check(all, "step graphs: positions that decrease, lie outside 0 .. n_plans, or a missing array refused BAD_REQUEST by name; the last position n_plans is taken");
        if (g1) eg_graph_free(ctx, g1);
        if (g2) eg_graph_free(ctx, g2);
        eg_plan_free(ctx, pc);
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, py);
    }
}

static void check_conditionals(eg_ctx* ctx) {
    int32_t cell = 0;
    double vals[3] = { 11.0, 22.0, 33.0 }, out = 0.0;
    struct tensor tc, tv[3], to;
    eg_plane* pc = cell_at(ctx, &tc, &cell);
    eg_plane* src[3];
    for (int i = 0; i < 3; ++i) src[i] = wrap(ctx, &tv[i], &vals[i], 1, kDLFloat, 64);
    eg_plane* po = wrap(ctx, &to, &out, 1, kDLFloat, 64);
    int ok = pc && po && src[0] && src[1] && src[2];
    if (!ok) {
        check(0, "conditional planes wrapped");
        return;
    }

    eg_graph* g_if = record_copy_cond(ctx, EG_COND_IF, 0, pc, src, po);
    eg_graph* g_ie = record_copy_cond(ctx, EG_COND_IF_ELSE, 0, pc, src, po);
    eg_graph* g_sw = record_copy_cond(ctx, EG_COND_SWITCH, 3, pc, src, po);
    ok = g_if && g_ie && g_sw && out == 0.0;
    check(ok, "a recorded IF, IF_ELSE and SWITCH run nothing while recording");

    const struct { int32_t cell; double if_out, ie_out, sw_out; } rows[] = {
        { 1, 11.0, 11.0, 22.0 }, { 0, -5.0, 22.0, 11.0 }, { 7, 11.0, 11.0, -5.0 }, { 2, 11.0, 11.0, 33.0 },
        { -1, 11.0, 11.0, -5.0 }, { 3, 11.0, 11.0, -5.0 },
    };
    ok = 1;
    for (size_t i = 0; ok && i < sizeof(rows) / sizeof(rows[0]); ++i) {
        cell = rows[i].cell;
        out = -5.0;
        ok = eg_graph_launch(ctx, g_if) == EG_OK && out == rows[i].if_out;
        out = -5.0;
        ok = ok && eg_graph_launch(ctx, g_ie) == EG_OK && out == rows[i].ie_out;
        out = -5.0;
        ok = ok && eg_graph_launch(ctx, g_sw) == EG_OK && out == rows[i].sw_out;
        if (!ok) printf("      cell %d: if %g if_else %g switch %g\n", cell, rows[i].if_out, rows[i].ie_out, rows[i].sw_out);
    }
    check(ok, "IF takes its arm when the cell is nonzero; IF_ELSE arm 0 on nonzero, arm 1 on zero; SWITCH arm k "
              "on k and nothing out of range (0, 1, 2, -1, 3, 7)");

    /* WHILE: the cell is b[0] of a shift register {1,1,1,0,0}; the body shifts it left one place.
     * The body runs while b[0] != 0: three times here. */
    int32_t b[5];
    struct tensor tb[5];
    eg_plane* pb[5];
    ok = 1;
    for (int i = 0; i < 5; ++i) ok = ok && (pb[i] = cell_at(ctx, &tb[i], &b[i]));
    eg_graph* g_wh = NULL;
    if (ok) {
        struct eg_cond_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.kind = EG_COND_WHILE;
        d.cell = pb[0];
        ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK;
        for (int i = 0; ok && i < 4; ++i) ok = eg_copy(ctx, pb[i + 1], pb[i]) == EG_OK;
        ok = ok && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g_wh) == EG_OK;
    }
    if (ok) {
        const int32_t start[5] = { 1, 1, 1, 0, 0 };
        memcpy(b, start, sizeof(b));
        ok = eg_graph_launch(ctx, g_wh) == EG_OK;
        int32_t want[5] = { 0, 0, 0, 0, 0 }; /* three shifts: the ones leave, zeros fill */
        ok = ok && memcmp(b, want, sizeof(b)) == 0;
        const int32_t start2[5] = { 0, 1, 1, 1, 1 };
        memcpy(b, start2, sizeof(b));
        ok = ok && eg_graph_launch(ctx, g_wh) == EG_OK && memcmp(b, start2, sizeof(b)) == 0; /* zero cell: no pass */
        const int32_t start3[5] = { 1, 0, 1, 1, 1 };
        memcpy(b, start3, sizeof(b));
        const int32_t want3[5] = { 0, 1, 1, 1, 1 };
        ok = ok && eg_graph_launch(ctx, g_wh) == EG_OK && memcmp(b, want3, sizeof(b)) == 0; /* one pass */
    }
    check(ok, "WHILE repeats its body while the cell is nonzero (three passes, none, one)");

    /* a graph keeps its planes alive past the caller's references */
    eg_plane_free(ctx, pc);
    eg_plane_free(ctx, po);
    for (int i = 0; i < 3; ++i) eg_plane_free(ctx, src[i]);
    ok = tc.deleted == 0 && to.deleted == 0 && tv[0].deleted == 0;
    cell = 1;
    out = -5.0;
    ok = ok && eg_graph_launch(ctx, g_ie) == EG_OK && out == 11.0;
    check(ok, "a recorded graph keeps its planes alive after the caller frees them");
    ok = eg_graph_free(ctx, g_if) == EG_OK && eg_graph_free(ctx, g_ie) == EG_OK && to.deleted == 0 &&
         eg_graph_free(ctx, g_sw) == EG_OK && tc.deleted == 1 && to.deleted == 1 && tv[0].deleted == 1 &&
         tv[2].deleted == 1 && eg_graph_free(ctx, NULL) == EG_OK;
    check(ok, "eg_graph_free drops the last references: the planes' deleters run once");
    check(eg_graph_free(ctx, g_if) == EG_BAD_REQUEST && reason_has(ctx, "graph") &&
              eg_graph_launch(ctx, g_if) == EG_BAD_REQUEST,
          "a freed graph is refused BAD_REQUEST by launch and by free");
    ok = eg_graph_free(ctx, g_wh) == EG_OK;
    for (int i = 0; i < 5; ++i) ok = ok && eg_plane_free(ctx, pb[i]) == EG_OK;
    check(ok, "while graph and planes freed");
}

static void check_recording_states(eg_ctx* ctx) {
    int32_t cell = 1;
    double f = 0.0;
    struct tensor tc, tf;
    eg_plane* pc = cell_at(ctx, &tc, &cell);
    eg_plane* pf = wrap(ctx, &tf, &f, 1, kDLFloat, 64);
    eg_graph *g = NULL, *none = NULL;
    struct eg_cond_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.cell = pc;
    int all = pc && pf;
    all = all && eg_record_end(ctx, NULL, &g) == EG_BAD_REQUEST && reason_has(ctx, "not recording");
    all = all && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "not recording");
    all = all && eg_record_cond_arm(ctx) == EG_BAD_REQUEST && eg_record_cond_end(ctx) == EG_BAD_REQUEST;
    all = all && eg_record_begin(ctx) == EG_OK && eg_record_begin(ctx) == EG_BAD_REQUEST && reason_has(ctx, "already recording");
    all = all && eg_record_cond_arm(ctx) == EG_BAD_REQUEST && reason_has(ctx, "no conditional is open");
    all = all && eg_record_cond_end(ctx) == EG_BAD_REQUEST && reason_has(ctx, "no conditional is open");
    d.cell = pf;
    all = all && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "int32");
    d.cell = pc;
    d.flags = 2;
    all = all && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "unknown bits");
    d.flags = 0;
    d.kind = 9;
    all = all && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "unknown conditional kind");
    d.kind = EG_COND_IF;
    d.n_arms = 2;
    all = all && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "SWITCH only");
    d.kind = EG_COND_SWITCH;
    d.n_arms = 0;
    all = all && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "n_arms");
    d.kind = EG_COND_IF;
    d.n_arms = 0;
    all = all && eg_record_cond_begin(ctx, &d) == EG_OK;
    all = all && eg_record_cond_arm(ctx) == EG_BAD_REQUEST && reason_has(ctx, "all are open");
    all = all && eg_record_end(ctx, NULL, &g) == EG_BAD_REQUEST && reason_has(ctx, "still open") && g == NULL;
    all = all && eg_record_cond_end(ctx) == EG_OK;
    d.kind = EG_COND_IF_ELSE;
    all = all && eg_record_cond_begin(ctx, &d) == EG_OK && eg_record_cond_end(ctx) == EG_BAD_REQUEST &&
         reason_has(ctx, "1 arm(s) of the 2");
    all = all && eg_record_cond_arm(ctx) == EG_OK && eg_record_cond_arm(ctx) == EG_BAD_REQUEST;
    all = all && eg_record_cond_end(ctx) == EG_OK;
    d.kind = EG_COND_SWITCH;
    d.n_arms = 3;
    all = all && eg_record_cond_begin(ctx, &d) == EG_OK && eg_record_cond_arm(ctx) == EG_OK && eg_record_cond_arm(ctx) == EG_OK &&
         eg_record_cond_arm(ctx) == EG_BAD_REQUEST && reason_has(ctx, "takes 3 arm(s)");
    all = all && eg_record_cond_end(ctx) == EG_OK;
    d.n_arms = 0;
    /* conditionals nest: an IF inside the second arm of an IF_ELSE */
    d.kind = EG_COND_IF_ELSE;
    all = all && eg_record_cond_begin(ctx, &d) == EG_OK && eg_record_cond_arm(ctx) == EG_OK;
    d.kind = EG_COND_IF;
    all = all && eg_record_cond_begin(ctx, &d) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK;
    all = all && eg_record_end(ctx, NULL, &g) == EG_OK && g != NULL && eg_record_end(ctx, NULL, &none) == EG_BAD_REQUEST;
    check(all, "recording states: not recording, already recording, no conditional open, arm misuse, bad cell, "
               "flags, kind and n_arms, a conditional still open at end, nesting, each BAD_REQUEST by name");
    all = eg_graph_launch(ctx, g) == EG_OK && eg_graph_free(ctx, g) == EG_OK && eg_plane_free(ctx, pc) == EG_OK &&
          eg_plane_free(ctx, pf) == EG_OK;
    check(all && tc.deleted == 1 && tf.deleted == 1,
          "an empty-armed graph replays and frees its planes");
}

/* The nodes of a graph's description in order: how many, and their kinds as one string of digits for a comparison. */
static int described(eg_ctx* ctx, const eg_graph* g, int* n_nodes, int* n_edges, char* kinds, size_t room) {
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    if (eg_graph_describe(ctx, g, &d) != EG_OK || (size_t)d.n_nodes + 1 > room) return 0;
    for (int i = 0; i < d.n_nodes; ++i) {
        const struct eg_graph_node* n = &d.nodes[i];
        kinds[i] = (char)('A' + n->kind);
    }
    kinds[d.n_nodes] = 0;
    *n_nodes = d.n_nodes;
    *n_edges = d.n_edges;
    return 1;
}

/* eg_record_abort from every state, with a recording that works after it; and a refused recording call changing nothing. */
static void check_record_abort(eg_ctx* ctx) {
    int32_t v[6] = { 11, 22, 0, 0, 0, 1 };
    struct tensor t[6];
    eg_plane* p[6];
    int ok = 1;
    for (int i = 0; i < 6; ++i) ok = ok && (p[i] = cell_at(ctx, &t[i], &v[i]));
    if (!ok) {
        check(0, "record abort planes wrapped");
        return;
    }
    eg_plane *s1 = p[0], *s2 = p[1], *d1 = p[2], *d2 = p[3], *cell = p[5];
    eg_graph *g = NULL, *a = NULL, *b = NULL;
    check(eg_record_abort(ctx) == EG_BAD_REQUEST && reason_has(ctx, "no open recording"), "eg_record_abort with nothing open: refused BAD_REQUEST by name");
    /* an open fork whose branch holds only a refused wait: no way forward, abort and record again */
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_record_wait(ctx, 1, &d1) == EG_BAD_REQUEST &&
         reason_has(ctx, "no earlier sibling") && eg_record_fork_branch(ctx) == EG_BAD_REQUEST && reason_has(ctx, "branch is empty") &&
         eg_record_fork_end(ctx) == EG_BAD_REQUEST && reason_has(ctx, "branch is empty") && eg_record_abort(ctx) == EG_OK &&
         eg_record_abort(ctx) == EG_BAD_REQUEST;
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, s1, d1) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && v[2] == 11 &&
         eg_graph_free(ctx, g) == EG_OK;
    check(ok, "eg_record_abort of a fork whose branch holds only a refused wait: OK, then a new recording ends and replays; a second abort is refused");
    struct eg_cond_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.cell = cell;
    d.kind = EG_COND_IF;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_copy(ctx, s2, d2) == EG_OK && eg_record_abort(ctx) == EG_OK &&
         eg_record_begin(ctx) == EG_OK && eg_record_abort(ctx) == EG_OK;
    check(ok, "eg_record_abort inside an open IF arm and of an empty recording: OK, the context records again");
    d.kind = EG_COND_WHILE;
    d.max_iters = 3;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_copy(ctx, s2, d2) == EG_OK && eg_record_abort(ctx) == EG_OK &&
         eg_record_begin(ctx) == EG_OK && eg_copy(ctx, s2, d2) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_free(ctx, g) == EG_OK;
    check(ok, "eg_record_abort inside an open WHILE body: OK, a new recording ends");
    /* refused calls change nothing: the description equals that of the recording without them */
    int n1, n2, e1, e2;
    char k1[32], k2[32];
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_copy(ctx, s1, d1) == EG_OK && eg_record_wait(ctx, 1, &d2) == EG_BAD_REQUEST &&
         eg_record_cond_arm(ctx) == EG_BAD_REQUEST && eg_record_cond_end(ctx) == EG_BAD_REQUEST && eg_record_fork_branch(ctx) == EG_OK &&
         eg_record_wait(ctx, 1, &d2) == EG_BAD_REQUEST && eg_copy(ctx, s2, d2) == EG_OK && eg_record_fork_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &a) == EG_OK;
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_copy(ctx, s1, d1) == EG_OK && eg_record_fork_branch(ctx) == EG_OK &&
         eg_copy(ctx, s2, d2) == EG_OK && eg_record_fork_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &b) == EG_OK;
    ok = ok && described(ctx, a, &n1, &e1, k1, sizeof(k1)) && described(ctx, b, &n2, &e2, k2, sizeof(k2));
    check(ok && n1 == n2 && e1 == e2 && strcmp(k1, k2) == 0, "refused wait, arm and conditional-end calls leave the shape as it was: the description equals that of the recording without them");
    if (a) eg_graph_free(ctx, a);
    if (b) eg_graph_free(ctx, b);
    for (int i = 0; i < 6; ++i) eg_plane_free(ctx, p[i]);
}

/* Fork, join and wait over copies of int32 cells. Oracle: the same copies run in recording order, written out by hand. */
static void check_fork_join(eg_ctx* ctx) {
    int32_t v[6] = { 11, 22, 0, 0, 0, 0 };
    struct tensor t[6];
    eg_plane* p[6];
    int ok = 1;
    for (int i = 0; i < 6; ++i) ok = ok && (p[i] = cell_at(ctx, &t[i], &v[i]));
    if (!ok) {
        check(0, "fork and join planes wrapped");
        return;
    }
    eg_plane *s1 = p[0], *s2 = p[1], *d1 = p[2], *d2 = p[3], *dd = p[4];
    eg_graph *g = NULL, *none = NULL;

    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_copy(ctx, s1, d1) == EG_OK &&
         eg_record_fork_branch(ctx) == EG_OK && eg_copy(ctx, s2, d2) == EG_OK && eg_record_fork_end(ctx) == EG_OK &&
         eg_record_end(ctx, NULL, &g) == EG_OK && v[2] == 0 && v[3] == 0 && eg_graph_launch(ctx, g) == EG_OK;
    check(ok && v[2] == 11 && v[3] == 22 && eg_graph_free(ctx, g) == EG_OK,
          "two branches writing disjoint planes, then a join: the recording runs nothing and a replay gives the recording-order values");

    /* a race: two branches write one plane with no wait */
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_copy(ctx, s1, dd) == EG_OK &&
         eg_record_fork_branch(ctx) == EG_OK && eg_copy(ctx, s2, dd) == EG_OK;
    ok = ok && eg_record_fork_end(ctx) == EG_BAD_REQUEST && reason_has(ctx, "WAW race between node 2 (eg_copy) slot 'dst' and node 4 (eg_copy) slot 'dst'");
    check(ok && eg_record_end(ctx, NULL, &none) == EG_BAD_REQUEST && reason_has(ctx, "still open") && eg_record_abort(ctx) == EG_OK,
          "a race between sibling branches is refused at eg_record_fork_end naming both ordinals, both slots and the hazard; the fork stays open, as before the call");
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_copy(ctx, s1, d1) == EG_OK &&
         eg_record_fork_branch(ctx) == EG_OK && eg_copy(ctx, d1, d2) == EG_OK;
    check(ok && eg_record_fork_end(ctx) == EG_BAD_REQUEST && reason_has(ctx, "RAW race between node 2 (eg_copy) slot 'dst' and node 4 (eg_copy) slot 'src'") && eg_record_abort(ctx) == EG_OK,
          "a branch that reads what a sibling branch writes is a RAW race");

    /* the same with a wait: accepted, and the reader sees the sibling's value */
    v[2] = v[3] = 0;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_copy(ctx, s1, d1) == EG_OK &&
         eg_record_fork_branch(ctx) == EG_OK && eg_record_wait(ctx, 1, &d1) == EG_OK && eg_copy(ctx, d1, d2) == EG_OK &&
         eg_record_fork_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK;
    check(ok && v[2] == 11 && v[3] == 11 && eg_graph_free(ctx, g) == EG_OK,
          "the same two branches with eg_record_wait on the written plane: accepted, and the second branch reads the first's value");

    /* each wait refusal, then the recording is closed by its own race */
    eg_plane* nullp = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_wait(ctx, 1, &d1) == EG_BAD_REQUEST && reason_has(ctx, "no fork is open");
    ok = ok && eg_record_fork_begin(ctx) == EG_OK && eg_record_wait(ctx, 1, &d1) == EG_BAD_REQUEST && reason_has(ctx, "no earlier sibling branch") &&
         eg_copy(ctx, s1, d1) == EG_OK && eg_record_fork_branch(ctx) == EG_OK;
    ok = ok && eg_record_wait(ctx, 1, &d2) == EG_BAD_REQUEST && reason_has(ctx, "no earlier sibling branch") &&
         eg_record_wait(ctx, 0, &d1) == EG_BAD_REQUEST && eg_record_wait(ctx, 1, &nullp) == EG_BAD_REQUEST &&
         eg_copy(ctx, s2, d1) == EG_OK && eg_record_wait(ctx, 1, &d1) == EG_BAD_REQUEST && reason_has(ctx, "written by this branch");
    check(ok && eg_record_fork_end(ctx) == EG_BAD_REQUEST && eg_record_abort(ctx) == EG_OK, "eg_record_wait refused outside a fork, for a plane no earlier sibling writes, for a plane this branch writes, for no planes and for a NULL plane");

    /* fork structure */
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_branch(ctx) == EG_BAD_REQUEST && reason_has(ctx, "no fork is open") &&
         eg_record_fork_end(ctx) == EG_BAD_REQUEST && reason_has(ctx, "no fork is open") && eg_record_fork_begin(ctx) == EG_OK &&
         eg_record_fork_branch(ctx) == EG_BAD_REQUEST && reason_has(ctx, "empty") && eg_record_fork_end(ctx) == EG_BAD_REQUEST &&
         reason_has(ctx, "empty") && eg_copy(ctx, s1, d1) == EG_OK;
    int32_t cell = 1;
    struct tensor tc;
    eg_plane* pc = cell_at(ctx, &tc, &cell);
    struct eg_cond_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.cell = pc;
    ok = ok && pc && eg_record_cond_begin(ctx, &d) == EG_OK && eg_record_fork_end(ctx) == EG_BAD_REQUEST && reason_has(ctx, "conditional is still open") &&
         eg_record_cond_end(ctx) == EG_OK && eg_record_fork_branch(ctx) == EG_OK && eg_copy(ctx, s2, d2) == EG_OK &&
         eg_record_end(ctx, NULL, &none) == EG_BAD_REQUEST && reason_has(ctx, "still open") && eg_record_fork_end(ctx) == EG_OK &&
         eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_free(ctx, g) == EG_OK;
    check(ok, "fork calls refused by name: outside a fork, an empty branch, a conditional open inside the branch, the end with a fork open");

    /* a fork inside a conditional arm; a conditional inside a branch */
    ok = pc && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_record_fork_begin(ctx) == EG_OK &&
         eg_record_cond_arm(ctx) == EG_BAD_REQUEST && reason_has(ctx, "fork is still open") && eg_record_cond_end(ctx) == EG_BAD_REQUEST &&
         eg_copy(ctx, s1, d1) == EG_OK && eg_record_fork_branch(ctx) == EG_OK && eg_copy(ctx, s2, d2) == EG_OK &&
         eg_record_fork_end(ctx) == EG_OK && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    v[2] = v[3] = 0;
    cell = 0;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[2] == 0 && v[3] == 0;
    cell = 1;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[2] == 11 && v[3] == 22;
    check(ok && eg_graph_free(ctx, g) == EG_OK, "a fork nested in a conditional arm: its branches run when the arm does and not otherwise");

    /* NEGATE on IF, IF_ELSE, WHILE; refused on SWITCH */
    d.flags = EG_COND_NEGATE;
    ok = pc && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_copy(ctx, s1, d1) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    v[2] = 0;
    cell = 1;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[2] == 0;
    cell = 0;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[2] == 11;
    check(ok && eg_graph_free(ctx, g) == EG_OK, "a negated IF takes its arm when the cell is zero");
    d.kind = EG_COND_IF_ELSE;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_copy(ctx, s1, d1) == EG_OK &&
         eg_record_cond_arm(ctx) == EG_OK && eg_copy(ctx, s2, d1) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
         eg_record_end(ctx, NULL, &g) == EG_OK;
    cell = 0;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[2] == 11;
    cell = 5;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[2] == 22;
    check(ok && eg_graph_free(ctx, g) == EG_OK, "a negated IF_ELSE takes arm 0 when the cell is zero and arm 1 otherwise");
    d.kind = EG_COND_WHILE;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_copy(ctx, s1, d2) == EG_OK &&
         eg_copy(ctx, s1, pc) == EG_OK && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    v[3] = 0;
    cell = 1;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[3] == 0;
    cell = 0;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[3] == 11 && cell == 11;
    check(ok && eg_graph_free(ctx, g) == EG_OK, "a negated WHILE loops while the cell is zero");
    d.kind = EG_COND_SWITCH;
    d.n_arms = 2;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "NEGATE");
    d.flags = 0;
    d.n_arms = 0;
    d.kind = EG_COND_IF;
    d.max_iters = 3;
    ok = ok && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "max_iters");
    d.kind = EG_COND_WHILE;
    d.max_iters = -1;
    ok = ok && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "max_iters");
    d.max_iters = 0;
    check(ok && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_free(ctx, g) == EG_OK,
          "EG_COND_NEGATE on SWITCH and max_iters on another kind or below 0 are refused by name");

    /* WHILE max_iters: a shift register {1,1,1,1,0} leaves one place per pass; the cell is its first place */
    int32_t b[5];
    struct tensor tb[5];
    eg_plane* pb[5];
    ok = 1;
    for (int i = 0; i < 5; ++i) ok = ok && (pb[i] = cell_at(ctx, &tb[i], &b[i]));
    eg_graph *g_cap = NULL, *g_free = NULL;
    d.cell = pb[0];
    for (int cap = 0; ok && cap < 2; ++cap) {
        d.max_iters = cap == 0 ? 0 : 2;
        ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK;
        for (int i = 0; ok && i < 4; ++i) ok = eg_copy(ctx, pb[i + 1], pb[i]) == EG_OK;
        ok = ok && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, cap == 0 ? &g_free : &g_cap) == EG_OK;
    }
    const int32_t start[5] = { 1, 1, 1, 1, 0 }, want_free[5] = { 0, 0, 0, 0, 0 }, want_cap[5] = { 1, 1, 0, 0, 0 };
    memcpy(b, start, sizeof(b));
    ok = ok && eg_graph_launch(ctx, g_free) == EG_OK && memcmp(b, want_free, sizeof(b)) == 0;
    memcpy(b, start, sizeof(b));
    ok = ok && eg_graph_launch(ctx, g_cap) == EG_OK && memcmp(b, want_cap, sizeof(b)) == 0;
    check(ok, "a WHILE with max_iters 2 stops after two passes without error; with 0 it runs to its end");
    ok = ok && eg_graph_free(ctx, g_free) == EG_OK && eg_graph_free(ctx, g_cap) == EG_OK;
    for (int i = 0; i < 5; ++i) ok = ok && eg_plane_free(ctx, pb[i]) == EG_OK;

    /* a uint32 cell; any other dtype or size is refused */
    uint32_t u = 7, two[2] = { 1, 1 };
    struct tensor tu, t2;
    eg_plane* pu = wrap(ctx, &tu, &u, 1, kDLUInt, 32);
    eg_plane* p2 = wrap(ctx, &t2, two, 2, kDLInt, 32);
    d.cell = pu;
    d.kind = EG_COND_IF;
    d.max_iters = 0;
    ok = pu && p2 && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_copy(ctx, s1, d1) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK;
    d.cell = p2;
    d.cell_index = 2;
    ok = ok && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "cell_index") && eg_record_end(ctx, NULL, &g) == EG_OK;
    v[2] = 0;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[2] == 11;
    u = 0;
    v[2] = 0;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[2] == 0;
    d.cell_index = 0;
    check(ok && eg_graph_free(ctx, g) == EG_OK, "a uint32 cell tests like an int32 one; a cell index outside the plane is refused by name");

    /* D8: the test reads cell[cell_index] against baseline[baseline_index]; oracle: the comparison written out by hand */
    int32_t samples[4] = { 0, 0, 0, 0 }, count[1] = { 3 }, base[2] = { 0, 3 };
    struct tensor tl, tn, tbs;
    eg_plane *pl = wrap(ctx, &tl, samples, 4, kDLInt, 32), *pn = wrap(ctx, &tn, count, 1, kDLInt, 32), *pbs = wrap(ctx, &tbs, base, 2, kDLInt, 32);
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = EG_COND_IF;
    d.cell = pl;
    d.cell_index = 2;
    ok = pl && pn && pbs && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_copy(ctx, s1, d1) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    v[2] = 0;
    samples[0] = samples[1] = samples[3] = 9;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[2] == 0;
    samples[2] = 1;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && v[2] == 11;
    check(ok && eg_graph_free(ctx, g) == EG_OK, "an IF on sample 2 of a 4-sample flag array reads that sample at each replay, whatever the other samples hold");
    for (int negate = 0; negate < 2; ++negate) {
        d.cell = pn;
        d.cell_index = 0;
        d.baseline = pbs;
        d.baseline_index = 1;
        d.flags = negate ? EG_COND_NEGATE : 0;
        ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && eg_copy(ctx, s1, d1) == EG_OK &&
             eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
        for (int equal = 0; ok && equal < 2; ++equal) {
            count[0] = equal ? 3 : 4;
            v[2] = 0;
            ok = eg_graph_launch(ctx, g) == EG_OK && (v[2] == 11) == ((count[0] != 3) != negate);
        }
        check(ok && eg_graph_free(ctx, g) == EG_OK, negate ? "a negated test against a baseline element runs the arm when count == baseline"
                                                           : "a test against a baseline element runs the arm when count != baseline and skips it when equal");
    }
    d.flags = 0;
    d.kind = EG_COND_SWITCH;
    d.n_arms = 2;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "baseline");
    d.baseline = NULL;
    d.kind = EG_COND_IF;
    d.n_arms = 0;
    d.cell = pl;
    d.cell_index = -1;
    ok = ok && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "cell_index");
    d.cell_index = 0;
    d.baseline = pbs;
    d.baseline_index = 2;
    ok = ok && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "baseline_index");
    check(ok && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_free(ctx, g) == EG_OK, "a baseline on SWITCH and an index outside the cell or the baseline are refused by name");
    eg_plane_free(ctx, pl);
    eg_plane_free(ctx, pn);
    eg_plane_free(ctx, pbs);
    for (int i = 0; i < 6; ++i) eg_plane_free(ctx, p[i]);
    eg_plane_free(ctx, pc);
    eg_plane_free(ctx, pu);
    eg_plane_free(ctx, p2);
}

/* The kinds of the description's nodes in one string, the parents and levels as integers, an edge found by kind and ends. */
static int edge_at(const struct eg_graph_description* d, eg_gedge_kind kind, int from, int to) {
    for (int32_t i = 0; i < d->n_edges; ++i)
        if (d->edges[i].kind == kind && d->edges[i].from == from && d->edges[i].to == to) return i;
    return -1;
}

static int count_edges(const struct eg_graph_description* d, eg_gedge_kind kind) {
    int n = 0;
    for (int32_t i = 0; i < d->n_edges; ++i) n += d->edges[i].kind == kind;
    return n;
}

/* eg_graph_describe of the recording still open. Oracle: the edges of each
 * recording written out by hand from its calls; the built graph of the same
 * calls is the reference for what the open recording must state, minus the
 * schedule. */
static void check_graph_describe_recording(eg_ctx* ctx)
{
    int32_t v[5] = { 11, 22, 0, 0, 0 }, cell = 1;
    struct tensor t[5], tc;
    eg_plane* p[5];
    int ok = 1;
    for (int i = 0; i < 5; ++i)
        ok = ok && (p[i] = cell_at(ctx, &t[i], &v[i]));
    eg_plane* pc = cell_at(ctx, &tc, &cell);
    if (!ok || !pc) {
        check(0, "describe-recording planes wrapped");
        return;
    }
    eg_graph* g = NULL;
    struct eg_graph_description open, built;
    memset(&open, 0, sizeof(open));
    open.struct_size = sizeof(open);
    built            = open;
    check(eg_graph_describe(ctx, NULL, &open) == EG_BAD_REQUEST
            && reason_has(ctx, "no recording is open"),
        "eg_graph_describe with a NULL graph and no recording open is refused "
        "BAD_REQUEST by name");

    /* two launches-in-the-sense-of-calls sharing a plane: p0 -> p2 then p2 ->
     * p3, one RAW edge on p2, before the end and after it */
    ok = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, p[0], p[2]) == EG_OK
        && eg_copy(ctx, p[2], p[3]) == EG_OK
        && eg_graph_describe(ctx, NULL, &open) == EG_OK;
    ok = ok && open.flags == EG_DESCRIBE_RECORDING && open.n_nodes == 2
        && open.n_levels == -1 && open.nodes[0].level == -1
        && open.nodes[1].level == -1 && open.n_edges == 1
        && edge_at(&open, EG_GEDGE_RAW, 0, 1) >= 0
        && open.edges[0].plane == p[2];
    check(ok,
        "the open recording of two copies sharing a plane states two nodes and "
        "the RAW edge on that plane, and no schedule: flags, n_levels and "
        "every level say so");
    ok = ok && eg_record_end(ctx, NULL, &g) == EG_OK
        && eg_graph_describe(ctx, g, &built) == EG_OK && built.flags == 0
        && built.n_levels == 2 && built.n_nodes == open.n_nodes
        && built.n_edges == open.n_edges
        && edge_at(&built, EG_GEDGE_RAW, 0, 1) >= 0
        && built.edges[0].plane == p[2];
    check(ok && eg_graph_free(ctx, g) == EG_OK,
        "the same two copies after the end: the same nodes and the same edge, "
        "now with the schedule");

    /* describing changes nothing: the recording goes on and ends as if it had
     * not been asked */
    ok = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, p[0], p[2]) == EG_OK
        && eg_graph_describe(ctx, NULL, &open) == EG_OK
        && eg_copy(ctx, p[2], p[3]) == EG_OK
        && eg_graph_describe(ctx, NULL, &open) == EG_OK && open.n_nodes == 2
        && open.n_edges == 1 && eg_record_end(ctx, NULL, &g) == EG_OK
        && eg_graph_describe(ctx, g, &built) == EG_OK && built.n_nodes == 2
        && built.n_edges == 1;
    check(ok && eg_graph_free(ctx, g) == EG_OK,
        "a description asked in the middle of a recording changes nothing: the "
        "next call and the end behave as without it");

    /* a conditional and a loop, as recorded */
    struct eg_cond_desc cd;
    memset(&cd, 0, sizeof(cd));
    cd.struct_size = sizeof(cd);
    cd.kind        = EG_COND_IF_ELSE;
    cd.cell        = pc;
    ok             = eg_record_begin(ctx) == EG_OK
        && eg_record_cond_begin(ctx, &cd) == EG_OK
        && eg_copy(ctx, p[0], p[2]) == EG_OK && eg_record_cond_arm(ctx) == EG_OK
        && eg_copy(ctx, p[1], p[2]) == EG_OK
        && eg_record_cond_end(ctx) == EG_OK;
    cd.kind      = EG_COND_WHILE;
    cd.max_iters = 4;
    ok           = ok && eg_record_cond_begin(ctx, &cd) == EG_OK
        && eg_copy(ctx, p[2], p[3]) == EG_OK && eg_record_cond_end(ctx) == EG_OK
        && eg_graph_describe(ctx, NULL, &open) == EG_OK;
    static const eg_gnode_kind kinds[7]
        = { EG_GNODE_COND, EG_GNODE_ARM, EG_GNODE_COPY, EG_GNODE_ARM,
              EG_GNODE_COPY, EG_GNODE_COND, EG_GNODE_ARM };
    ok = ok && open.n_nodes == 8 && open.nodes[7].kind == EG_GNODE_COPY;
    for (int i = 0; ok && i < 7; ++i)
        ok = open.nodes[i].kind == kinds[i];
    ok = ok && open.nodes[0].arm == EG_COND_IF_ELSE && open.nodes[1].arm == 0
        && open.nodes[3].arm == 1 && open.nodes[5].arm == EG_COND_WHILE
        && open.nodes[5].max_iters == 4 && open.nodes[2].parent == 1
        && open.nodes[4].parent == 3 && open.nodes[7].parent == 6;
    check(ok,
        "an open recording with an IF_ELSE and a WHILE of at most 4 states the "
        "tests, their arms, the body and its cap as recorded");
    ok = ok && eg_record_end(ctx, NULL, &g) == EG_OK
        && eg_graph_describe(ctx, g, &built) == EG_OK
        && built.n_nodes == open.n_nodes && built.n_edges == open.n_edges;
    for (int i = 0; ok && i < open.n_edges; ++i)
        ok = built.edges[i].from == open.edges[i].from
            && built.edges[i].to == open.edges[i].to
            && built.edges[i].kind == open.edges[i].kind
            && built.edges[i].plane == open.edges[i].plane;
    check(ok && eg_graph_free(ctx, g) == EG_OK,
        "the same recording after the end: every edge equals the open "
        "recording's, in the same order");

    /* the open recording of a fork not yet closed is described as far as it has
     * gone */
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK
        && eg_copy(ctx, p[0], p[2]) == EG_OK
        && eg_graph_describe(ctx, NULL, &open) == EG_OK && open.n_nodes == 3
        && open.nodes[0].kind == EG_GNODE_FORK
        && open.nodes[1].kind == EG_GNODE_BRANCH
        && open.nodes[2].kind == EG_GNODE_COPY && eg_record_abort(ctx) == EG_OK;
    check(ok && eg_graph_describe(ctx, NULL, &open) == EG_BAD_REQUEST,
        "a fork still open is described as far as it has gone, and an aborted "
        "recording is no longer described");
    for (int i = 0; i < 5; ++i)
        eg_plane_free(ctx, p[i]);
    eg_plane_free(ctx, pc);
}

/* eg_graph_describe. Oracle: the nodes, parents, levels and edges of each recording written out by hand from its calls. */
/* A kDLCUDAHost tensor is page-locked host memory: a host-only context wraps it
 * as a host plane and reads it as one. Oracle: the four values written into the
 * tensor, read back through a copy into a plain host plane. */
static void check_cuda_host_tensor_wrapped(eg_ctx* ctx)
{
    double v[4] = { 1, 2, 3, 4 }, copied[4] = { 0, 0, 0, 0 };
    struct tensor t, plain;
    tensor_init(&t, v, 4, 64);
    t.managed.dl_tensor.device.device_type = kDLCUDAHost;
    tensor_init(&plain, copied, 4, 64);
    eg_plane *pinned = NULL, *host = NULL;
    int ok = eg_plane_wrap(ctx, &t.managed, &pinned) == EG_OK && pinned != NULL
        && eg_plane_wrap(ctx, &plain.managed, &host) == EG_OK;
    ok = ok && eg_copy(ctx, pinned, host) == EG_OK
        && memcmp(v, copied, sizeof(v)) == 0;
    check(ok,
        "eg_plane_wrap of a kDLCUDAHost tensor on a host-only context takes it "
        "as a host plane that a copy reads");
    if (pinned != NULL)
        eg_plane_free(ctx, pinned);
    if (host != NULL)
        eg_plane_free(ctx, host);
}

static void check_graph_describe(eg_ctx* ctx) {
    int32_t v[5] = { 11, 22, 0, 0, 0 }, cell = 1;
    struct tensor t[5], tc;
    eg_plane* p[5];
    int ok = 1;
    for (int i = 0; i < 5; ++i) ok = ok && (p[i] = cell_at(ctx, &t[i], &v[i]));
    eg_plane* pc = cell_at(ctx, &tc, &cell);
    if (!ok || !pc) {
        check(0, "describe planes wrapped");
        return;
    }
    struct eg_cond_desc cd;
    memset(&cd, 0, sizeof(cd));
    cd.struct_size = sizeof(cd);
    cd.kind = EG_COND_IF_ELSE;
    cd.cell = pc;
    eg_graph* g = NULL;
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_copy(ctx, p[0], p[2]) == EG_OK &&
         eg_record_fork_branch(ctx) == EG_OK && eg_record_wait(ctx, 1, &p[2]) == EG_OK && eg_copy(ctx, p[2], p[3]) == EG_OK &&
         eg_record_fork_end(ctx) == EG_OK && eg_record_cond_begin(ctx, &cd) == EG_OK && eg_copy(ctx, p[1], p[4]) == EG_OK &&
         eg_record_cond_arm(ctx) == EG_OK && eg_copy(ctx, p[0], p[4]) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
         eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_describe(ctx, g, &d) == EG_OK;
    static const eg_gnode_kind kinds[12] = { EG_GNODE_FORK, EG_GNODE_BRANCH, EG_GNODE_COPY, EG_GNODE_BRANCH, EG_GNODE_WAIT, EG_GNODE_COPY,
                                             EG_GNODE_JOIN, EG_GNODE_COND, EG_GNODE_ARM, EG_GNODE_COPY, EG_GNODE_ARM, EG_GNODE_COPY };
    static const int parents[12] = { -1, 0, 1, 0, 3, 3, -1, -1, 7, 8, 7, 10 };
    static const int levels[12] = { 0, 1, 2, 1, 3, 4, 5, 6, 7, 8, 7, 8 };
    ok = ok && d.n_nodes == 12 && d.n_levels == 9 && d.flags == 0;
    for (int i = 0; ok && i < 12; ++i) ok = d.nodes[i].kind == kinds[i] && d.nodes[i].parent == parents[i] && d.nodes[i].level == levels[i];
    check(ok, "a fork of two branches with a wait, then an IF_ELSE: the node kinds, parents, levels and n_levels are the recording's");
    ok = ok && d.nodes[7].arm == EG_COND_IF_ELSE && d.nodes[8].arm == 0 && d.nodes[10].arm == 1 && d.nodes[2].n_planes == 2 &&
         d.nodes[2].access[0] == 1 && d.nodes[2].access[1] == 2 && d.nodes[2].planes[1] == p[2] && d.nodes[2].unit == NULL && d.nodes[7].n_planes == 1;
    int w = edge_at(&d, EG_GEDGE_WAIT, 2, 4);
    ok = ok && w >= 0 && d.edges[w].plane == p[2] && edge_at(&d, EG_GEDGE_JOIN, 2, 6) >= 0 && edge_at(&d, EG_GEDGE_JOIN, 5, 6) >= 0 &&
         edge_at(&d, EG_GEDGE_ORDER, 6, 7) >= 0 && edge_at(&d, EG_GEDGE_ORDER, 4, 5) >= 0 && count_edges(&d, EG_GEDGE_WAIT) == 1 &&
         count_edges(&d, EG_GEDGE_RAW) == 0 && count_edges(&d, EG_GEDGE_WAW) == 0;
    check(ok, "the same description: the WAIT edge carries the plane, the joins and orders are there, the resolved race and the exclusive arms give no hazard edge");
    ok = ok && d.nodes[2].n_planes == 2 && strcmp(d.nodes[2].plane_names[0], "src") == 0 && strcmp(d.nodes[2].plane_names[1], "dst") == 0 &&
         d.nodes[2].plane_dtype[0] == (kDLInt | 32u << 8 | 1u << 16) && d.nodes[2].plane_ndim[1] == 1 && d.nodes[2].plane_shape[1][0] == 1 &&
         d.nodes[2].side == EG_GSIDE_HOST && d.nodes[2].n_samples == 0 && d.nodes[0].side == EG_GSIDE_NONE && d.nodes[1].side == EG_GSIDE_NONE &&
         d.nodes[7].side == EG_GSIDE_HOST && d.nodes[7].plane_names[0] != NULL && strcmp(d.nodes[7].plane_names[0], "cell") == 0 && d.nodes[8].side == EG_GSIDE_NONE;
    check(ok, "the same description: each node's planes name their part and carry dtype and shape; a host copy and a conditional test run on the host, a fork, branch or arm only gives structure");
    struct eg_graph_description small = d;
    small.struct_size                 = sizeof(small) - sizeof(int32_t);
    ok = ok && d.nodes[0].struct_size == sizeof(struct eg_graph_node)
        && d.edges[0].struct_size == sizeof(struct eg_graph_edge)
        && eg_graph_describe(ctx, g, &small) == EG_BAD_REQUEST
        && reason_has(ctx, "eg_graph_description: size");
    check(ok,
        "every node and edge of the description carries the door's size; a "
        "description of another size is refused by name");
    check(ok && eg_graph_free(ctx, g) == EG_OK && eg_graph_describe(ctx, g, &d) == EG_BAD_REQUEST && reason_has(ctx, "graph") &&
              eg_graph_describe(ctx, NULL, &d) == EG_BAD_REQUEST,
          "eg_graph_describe of a freed graph or NULL is refused BAD_REQUEST by name");

    /* a plain chain: levels 0..n-1 and a RAW edge per link */
    ok = eg_record_begin(ctx) == EG_OK && eg_copy(ctx, p[0], p[2]) == EG_OK && eg_copy(ctx, p[2], p[3]) == EG_OK && eg_copy(ctx, p[3], p[4]) == EG_OK &&
         eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_describe(ctx, g, &d) == EG_OK;
    ok = ok && d.n_nodes == 3 && d.n_levels == 3 && d.nodes[0].level == 0 && d.nodes[1].level == 1 && d.nodes[2].level == 2 &&
         edge_at(&d, EG_GEDGE_RAW, 0, 1) >= 0 && edge_at(&d, EG_GEDGE_RAW, 1, 2) >= 0 && d.edges[edge_at(&d, EG_GEDGE_RAW, 1, 2)].plane == p[3];
    check(ok && eg_graph_free(ctx, g) == EG_OK, "a plain chain of copies: levels 0, 1, 2 and a RAW edge per link naming the plane");
    ok = eg_record_begin(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 0 && d.n_levels == 0;
    check(ok && eg_graph_free(ctx, g) == EG_OK, "an empty graph describes with no nodes and no levels");
    /* a COND node reports what its test was opened with */
    int32_t samples[4] = { 0, 0, 3, 0 }, base[1] = { 3 };
    struct tensor tl, tb;
    eg_plane *pl = wrap(ctx, &tl, samples, 4, kDLInt, 32), *pb = wrap(ctx, &tb, base, 1, kDLInt, 32);
    cd.kind = EG_COND_WHILE;
    cd.flags = EG_COND_NEGATE;
    cd.max_iters = 3;
    cd.cell = pc;
    ok = pl && pb && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &cd) == EG_OK && eg_copy(ctx, p[0], p[2]) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK;
    memset(&cd, 0, sizeof(cd));
    cd.struct_size = sizeof(cd);
    cd.kind = EG_COND_IF;
    cd.cell = pl;
    cd.cell_index = 2;
    cd.baseline = pb;
    ok = ok && eg_record_cond_begin(ctx, &cd) == EG_OK && eg_copy(ctx, p[0], p[2]) == EG_OK && eg_record_cond_end(ctx) == EG_OK &&
         eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_describe(ctx, g, &d) == EG_OK;
    ok = ok && d.n_nodes == 6 && d.nodes[0].kind == EG_GNODE_COND && d.nodes[0].cond_flags == EG_COND_NEGATE && d.nodes[0].max_iters == 3 &&
         d.nodes[0].has_baseline == 0 && d.nodes[0].cell_index == 0 && d.nodes[3].kind == EG_GNODE_COND && d.nodes[3].cond_flags == 0 &&
         d.nodes[3].max_iters == 0 && d.nodes[3].has_baseline == 1 && d.nodes[3].cell_index == 2 && d.nodes[3].n_planes == 2 &&
         d.nodes[3].planes[0] == pl && d.nodes[3].planes[1] == pb;
    check(ok && eg_graph_free(ctx, g) == EG_OK, "COND nodes report their flags, cap, cell index and baseline: a negated WHILE capped at 3, an IF on sample 2 against a baseline");
    eg_plane_free(ctx, pl);
    eg_plane_free(ctx, pb);
    for (int i = 0; i < 5; ++i) eg_plane_free(ctx, p[i]);
    eg_plane_free(ctx, pc);
}

/* A caller's thread that runs the newest host table until told to stop,
 * counting how each run ended (it takes no door call, as the table's own thread
 * does). */
struct table_runner {
    _Atomic(const void*) table;
    atomic_int stop;
    long ran, stale, other;
};

static void* run_table_until_stopped(void* arg)
{
    struct table_runner* t = (struct table_runner*)arg;
    while (!atomic_load(&t->stop)) {
        const int status = eagle_host_table_run(
            (const eagle_host_table*)atomic_load(&t->table));
        if (status == EAGLE_HOST_TABLE_OK)
            ++t->ran;
        else if (status == EAGLE_HOST_TABLE_STALE)
            ++t->stale;
        else
            ++t->other;
    }
    return NULL;
}

/* The host table of a host graph: run through the handoff entry, stale after a rebind, refused by name for what it cannot hold. */
static void check_host_table(eg_ctx* ctx, eg_unit* axpb) {
    enum { K = RN };
    static double y[K], z[K];
    const double a = 0.5, b = 1.0;
    struct tensor ty, tz;
    for (int i = 0; i < K; ++i) y[i] = 4.0, z[i] = 4.0;
    eg_plane *py = wrap(ctx, &ty, y, K, kDLFloat, 64), *pz = wrap(ctx, &tz, z, K, kDLFloat, 64);
    eg_plan *team = NULL, *serial = NULL;
    int ok = py && pz && plan(ctx, axpb, EG_STRUCTURE_HOST_TEAM, K, 0, NULL, NULL, &team) == EG_OK &&
             plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, K, 0, NULL, NULL, &serial) == EG_OK && bind(ctx, team, py, py, &a, &b) == EG_OK &&
             bind(ctx, serial, pz, pz, &a, &b) == EG_OK;
    if (!ok) {
        check(0, "host table plans made");
        return;
    }
    eg_graph *g = NULL, *gs = NULL;
    const void* table = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, team, NULL) == EG_OK && eg_launch(ctx, team, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK &&
         eg_graph_host_table(ctx, g, &table) == EG_OK && table != NULL;
    ok = ok && eagle_host_table_run((const eagle_host_table*)table) == EAGLE_HOST_TABLE_OK && y[0] == 2.5 && y[K - 1] == 2.5;
    check(ok, "the host table of two launches of a HOST_TEAM plan, run through eagle_host_table_run outside a region, applies a*y + b twice (4 -> 2.5)");
    check(eagle_host_table_range_granule((const eagle_host_table*)table) == 8,
        "a door table's range granule is 8 samples");
    const void* again = NULL;
    ok = ok && eg_graph_host_table(ctx, g, &again) == EG_OK && again == table;
    check(ok, "a second eg_graph_host_table of an unchanged graph gives the same table");
    ok = ok && bind(ctx, team, py, py, &a, &b) == EG_OK && eagle_host_table_run((const eagle_host_table*)table) == EAGLE_HOST_TABLE_STALE && y[0] == 2.5;
    check(ok, "after a rebind of its plan the table is stale: it runs nothing and says so");
    const void* fresh = NULL;
    ok = ok && eg_graph_host_table(ctx, g, &fresh) == EG_OK && fresh != table && eagle_host_table_run((const eagle_host_table*)fresh) == EAGLE_HOST_TABLE_OK &&
         y[0] == 2.125 && eg_graph_launch(ctx, g) == EG_OK && y[0] == 2.03125;
    check(ok, "a new table is made after the rebind and runs the same two steps as the graph's own replay (2.5 -> 2.125 -> 2.03125)");
    /* eg_bind of a plan while another thread runs its table: the run reads the
     * plan's bind count and its binding storage with no door lock, so the two
     * must not overlap (a data race under the thread sanitizer). Every run ends
     * OK or STALE, and a table made after the last bind runs. */
    struct table_runner runner;
    memset(&runner, 0, sizeof(runner));
    atomic_store(&runner.table, fresh);
    pthread_t thread;
    ok = start_thread(&thread, run_table_until_stopped, &runner) == 0;
    for (int i = 0; ok && i < 200; ++i) {
        ok = bind(ctx, team, py, py, &a, &b) == EG_OK
            && eg_graph_host_table(ctx, g, &fresh) == EG_OK;
        atomic_store(&runner.table, fresh);
    }
    atomic_store(&runner.stop, 1);
    if (pthread_join(thread, NULL) != 0)
        ok = 0;
    check(ok && runner.other == 0
            && eagle_host_table_run((const eagle_host_table*)fresh)
                == EAGLE_HOST_TABLE_OK,
        "eg_bind while another thread runs the plan's host table: every run "
        "ends OK or STALE and no run overlaps a rebinding");
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, serial, NULL) == EG_OK && eg_record_end(ctx, NULL, &gs) == EG_OK;
    check(ok && eg_graph_host_table(ctx, gs, &table) == EG_NOT_WRITTEN && reason_has(ctx, "node 0") && reason_has(ctx, "HOST_TEAM"),
          "the host table of a graph with a HOST_SERIAL launch is refused NOT_WRITTEN, naming the node and the structure");
    check(eg_graph_host_table(ctx, NULL, &table) == EG_BAD_REQUEST && eg_graph_host_table(ctx, g, NULL) == EG_BAD_REQUEST, "a NULL graph or table pointer is refused BAD_REQUEST");
    uint64_t raw = 0;
    check(eg_graph_driver_graph(ctx, g, &raw) == EG_BAD_REQUEST && reason_has(ctx, "host graph"), "the CUDA graph of a host graph is refused BAD_REQUEST by name");
    check(eg_graph_driver_graph(ctx, NULL, &raw) == EG_BAD_REQUEST
            && reason_has(ctx, "graph is NULL")
            && eg_graph_driver_graph(
                   ctx, (eg_graph*)(uintptr_t)0x7f0000001000, &raw)
                == EG_BAD_REQUEST
            && reason_has(ctx, "not a live handle"),
        "the CUDA graph of a NULL or an unknown graph handle is refused "
        "BAD_REQUEST as a handle, not as a host graph");
    eg_graph_free(ctx, gs);
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, team);
    eg_plan_free(ctx, serial);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, pz);
}

/* What a plan's launch covers, read back: its partitions, its tile count against the launch's own report, the refusals by name. */
static void check_plan_reads(eg_ctx* ctx, eg_unit* axpb) {
    const double a = 0.5, b = 1.0;
    eg_plan *probe = NULL, *team = NULL, *serial = NULL;
    uint64_t tiles = 0, tile_size = 0, launched = 0;
    int ok = plan(ctx, axpb, EG_STRUCTURE_HOST_TEAM, 4, 0, NULL, NULL, &probe) == EG_OK && eg_plan_tiles(ctx, probe, &tiles, &tile_size) == EG_OK && tile_size > 0;
    if (!ok) {
        check(0, "plan reads: a probe plan and the tile size");
        return;
    }
    const int64_t n = 3 * (int64_t)tile_size + 5, base[2] = { 0, n / 2 }, count[2] = { n / 2 - 7, n - n / 2 };
    double* y = calloc((size_t)n, sizeof(double));
    struct tensor ty;
    eg_plane* py = y ? wrap(ctx, &ty, y, n, kDLFloat, 64) : NULL;
    ok = py && plan(ctx, axpb, EG_STRUCTURE_HOST_TEAM, n, 2, base, count, &team) == EG_OK && plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, n, 2, base, count, &serial) == EG_OK &&
         bind(ctx, team, py, py, &a, &b) == EG_OK && bind(ctx, serial, py, py, &a, &b) == EG_OK;
    int64_t got_base[3] = { -1, -1, -1 }, got_count[3] = { -1, -1, -1 };
    int32_t have = -1;
    ok = ok && eg_plan_partitions(ctx, team, 0, NULL, NULL, &have) == EG_OK && have == 2 && eg_plan_partitions(ctx, team, 3, got_base, got_count, &have) == EG_OK && have == 2 &&
         got_base[0] == base[0] && got_base[1] == base[1] && got_count[0] == count[0] && got_count[1] == count[1] && got_base[2] == -1 &&
         eg_plan_partitions(ctx, team, 1, got_base, got_count, &have) == EG_BAD_REQUEST && reason_has(ctx, "capacity") && eg_plan_partitions(ctx, probe, 3, got_base, got_count, &have) == EG_OK &&
         have == 1 && got_base[0] == 0 && got_count[0] == 4;
    check(ok, "eg_plan_partitions reads back the partitions a plan was made with (two-call protocol, a short capacity refused) and the single partition of a plan made with none");
    ok = ok && eg_plan_tiles(ctx, team, &tiles, &tile_size) == EG_OK && eg_launch(ctx, team, &launched) == EG_OK && launched == tiles && tiles > 2;
    check(ok, "eg_plan_tiles of a HOST_TEAM plan over two partitions equals the tiles its eg_launch reports, and is more than one per partition");
    ok = ok && eg_plan_tiles(ctx, serial, &tiles, &tile_size) == EG_OK && tile_size == 0 && eg_launch(ctx, serial, &launched) == EG_OK && launched == tiles && tiles == 2;
    check(ok, "eg_plan_tiles of a HOST_SERIAL plan counts each non-empty partition whole, with tile size 0, as its eg_launch reports");
    int64_t resident = 0, wave = 0;
    check(eg_plan_device_capacity(ctx, team, &resident, &wave) == EG_NOT_WRITTEN && reason_has(ctx, "host plan") && eg_launch_block(ctx, team, 64, NULL) == EG_NOT_WRITTEN &&
              reason_has(ctx, "host launch has no block") && eg_plan_tiles(ctx, NULL, &tiles, &tile_size) == EG_BAD_REQUEST,
          "a host plan has no device capacity and no block to override, refused NOT_WRITTEN by name; a NULL plan is refused BAD_REQUEST");
    eg_plan_free(ctx, probe), eg_plan_free(ctx, team), eg_plan_free(ctx, serial);
    eg_plane_free(ctx, py);
    free(y);
}

/* One run of a runner recorded as a graph: nothing runs at record time, a replay equals the eager run. */
static void check_runner_graph(eg_ctx* ctx) {
    eg_unit* c1 = NULL;
    if (load(ctx, "count1", 0xD1, &c1) != EG_OK) {
        check(0, "eg_unit_load count1 for a recorded runner");
        return;
    }
    static double k[2][RN], limit[2][RN], first_k[RN];
    static unsigned char mask[2][RN];
    struct tensor t[2][3];
    eg_plan* p[2];
    eg_runner* r[2] = { NULL, NULL };
    int ok = 1;
    for (int i = 0; i < 2; ++i) {
        count_inputs(k[i], limit[i], mask[i]);
        p[i] = count_plan(ctx, c1, EG_STRUCTURE_HOST_TEAM, k[i], limit[i], mask[i], t[i]);
        struct eg_runner_desc d = runner_desc(&p[i], 1, 1000);
        ok = ok && p[i] && eg_runner_new(ctx, &d, &r[i]) == EG_OK && eg_plan_free(ctx, p[i]) == EG_OK;
    }
    memcpy(first_k, k[0], sizeof(first_k));
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    eg_graph* g = NULL;
    ok = ok && eg_runner_reset(ctx, r[0]) == EG_OK && eg_run(ctx, r[0], &rep) == EG_OK && eg_runner_graph(ctx, r[1], &g) == EG_OK && g != NULL && memcmp(k[1], first_k, sizeof(first_k)) == 0 && memcmp(k[0], first_k, sizeof(first_k)) != 0;
    check(ok, "eg_runner_graph records one run of a runner as a graph and runs nothing while recording");
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && eg_sync(ctx) == EG_OK && memcmp(k[1], k[0], sizeof(k[0])) == 0 && memcmp(mask[1], mask[0], RN) == 0;
    check(ok, "a replay of the runner's graph leaves the planes an eager eg_runner_reset and eg_run of an identical runner leave (a replay runs from the start), bitwise");
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    check(ok && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 1 && d.nodes[0].kind == EG_GNODE_RUN, "the graph of a runner is one RUN node");
    eg_graph_free(ctx, g);
    eg_runner_free(ctx, r[0]), eg_runner_free(ctx, r[1]);
    eg_unit_free(ctx, c1);
}

/* Launches in branches: the slots' roles give the hazards; a plain graph reads a plan's new binding at its next replay. */
static void check_fork_launches(eg_ctx* ctx, eg_unit* axpb) {
    enum { K = RN };
    static double y1[K], y2[K];
    const double a = 0.5, b = 1.0;
    struct tensor t1, t2;
    for (int i = 0; i < K; ++i) y1[i] = 4.0, y2[i] = 8.0;
    eg_plane *p1 = wrap(ctx, &t1, y1, K, kDLFloat, 64), *p2 = wrap(ctx, &t2, y2, K, kDLFloat, 64);
    eg_plan *pl1 = NULL, *pl2 = NULL;
    int ok = p1 && p2 && plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, K, 0, NULL, NULL, &pl1) == EG_OK &&
             plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, K, 0, NULL, NULL, &pl2) == EG_OK &&
             bind(ctx, pl1, p1, p1, &a, &b) == EG_OK && bind(ctx, pl2, p2, p2, &a, &b) == EG_OK;
    if (!ok) {
        check(0, "fork launch plans made");
        return;
    }
    eg_graph* g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_launch(ctx, pl1, NULL) == EG_OK &&
         eg_record_fork_branch(ctx) == EG_OK && eg_launch(ctx, pl2, NULL) == EG_OK && eg_record_fork_end(ctx) == EG_OK &&
         eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK;
    check(ok && y1[0] == 3.0 && y2[0] == 5.0 && y1[K - 1] == 3.0 && y2[K - 1] == 5.0, "two launches of plans on disjoint planes in two branches both run once (a*y + b)");
    struct eg_graph_description fd;
    memset(&fd, 0, sizeof(fd));
    fd.struct_size = sizeof(fd);
    ok = eg_graph_describe(ctx, g, &fd) == EG_OK && fd.n_nodes == 6 && fd.nodes[2].kind == EG_GNODE_LAUNCH && fd.nodes[4].kind == EG_GNODE_LAUNCH &&
         fd.nodes[2].launch == 0 && fd.nodes[4].launch == 1 && fd.nodes[0].launch == -1 && fd.nodes[5].launch == -1;
    check(ok, "the LAUNCH nodes of two branches carry their launch ordinals 0 and 1 (nodes 2 and 4); other nodes -1");
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_launch(ctx, pl1, NULL) == EG_OK &&
         eg_record_fork_branch(ctx) == EG_OK && eg_launch(ctx, pl1, NULL) == EG_OK;
    check(ok && eg_record_fork_end(ctx) == EG_BAD_REQUEST && reason_has(ctx, "race between node 2 (eg_launch of unit") && eg_record_abort(ctx) == EG_OK,
          "two launches of a plan writing one plane in two branches are a race, named by node and unit");

    /* a launch node names its unit; the hazard edge between two launches of one plan carries the slots */
    struct eg_graph_description ld;
    memset(&ld, 0, sizeof(ld));
    ld.struct_size = sizeof(ld);
    eg_graph* gl = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, pl1, NULL) == EG_OK && eg_launch(ctx, pl1, NULL) == EG_OK && eg_record_end(ctx, NULL, &gl) == EG_OK &&
         eg_graph_describe(ctx, gl, &ld) == EG_OK && ld.n_nodes == 2 && ld.nodes[0].kind == EG_GNODE_LAUNCH && ld.nodes[0].unit != NULL &&
         ld.nodes[0].n_planes >= 1 && ld.nodes[0].slot[0] >= 0 && ld.n_levels == 2;
    int raw = -1;
    for (int32_t i = 0; ok && i < ld.n_edges; ++i)
        if (ld.edges[i].kind == EG_GEDGE_RAW && ld.edges[i].from_slot >= 0 && ld.edges[i].to_slot >= 0 && ld.edges[i].plane == p1) raw = i;
    check(ok && raw >= 0 && eg_graph_free(ctx, gl) == EG_OK, "two launches of one plan: LAUNCH nodes name the unit and slots, a RAW edge carries both slots and the plane");

    /* a plain graph reads the plan's new binding at its next launch */
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, pl1, NULL) == EG_OK;
    eg_graph* gp = NULL;
    ok = ok && eg_record_end(ctx, NULL, &gp) == EG_OK;
    y1[0] = 4.0;
    y2[0] = 8.0;
    ok = ok && eg_graph_launch(ctx, gp) == EG_OK && y1[0] == 3.0 && y2[0] == 8.0 && bind(ctx, pl1, p2, p2, &a, &b) == EG_OK &&
         eg_graph_launch(ctx, gp) == EG_OK && y1[0] == 3.0 && y2[0] == 5.0;
    check(ok, "a plan rebound after the recording: the next replay of the plain graph runs on the new plane");
    ok = eg_graph_free(ctx, g) == EG_OK && eg_graph_free(ctx, gp) == EG_OK && eg_plan_free(ctx, pl1) == EG_OK && eg_plan_free(ctx, pl2) == EG_OK &&
         eg_plane_free(ctx, p1) == EG_OK && eg_plane_free(ctx, p2) == EG_OK;
    check(ok, "fork graphs, plans and planes freed");
}

/* ---- host nodes (eg_host_node_new, eg_host_node_free, eg_host_call) ---- */

struct host_log {
    int calls, released, shape_ok;
    int32_t reentry_status;
    char reentry_reason[256];
    eg_ctx* ctx;
    eg_plane* plane;
    double factor;
};

/* y *= factor over the first plane (read then written in place). */
static int32_t host_scale(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct host_log* log = (struct host_log*)user;
    ++log->calls;
    if (n < 1) return 1;
    const DLTensor* t = (const DLTensor*)&planes[0]->dl_tensor;
    double* y = (double*)((char*)t->data + t->byte_offset);
    for (int64_t i = 0; i < t->shape[0]; ++i) y[i] *= log->factor;
    return 0;
}

/* Reads planes[0] (float64, 1-D) and writes planes[1] = planes[0] + 1; records the shapes and values it saw. */
static int32_t host_shift(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct host_log* log = (struct host_log*)user;
    ++log->calls;
    const DLTensor *in = (const DLTensor*)&planes[0]->dl_tensor, *out = (const DLTensor*)&planes[1]->dl_tensor;
    log->shape_ok = n == 2 && in->ndim == 1 && out->ndim == 1 && in->shape[0] == 4 && out->shape[0] == 4 && in->dtype.code == kDLFloat && in->device.device_type == kDLCPU;
    const double* x = (const double*)((const char*)in->data + in->byte_offset);
    double* y = (double*)((char*)out->data + out->byte_offset);
    for (int i = 0; i < 4; ++i) y[i] = x[i] + 1.0;
    return 0;
}

/* Records which of three views carry DLPACK_FLAG_BITMASK_READ_ONLY (bit i for planes[i]) and whether every deleter is NULL (calls counts the non-NULL ones). */
static int32_t host_flags(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct host_log* log = (struct host_log*)user;
    log->shape_ok = 0;
    for (int32_t i = 0; i < n; ++i) {
        log->shape_ok |= (planes[i]->flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0 ? 1 << i : 0;
        log->calls += planes[i]->deleter != NULL;
    }
    return 0;
}

/* Counts the int32 cell planes[0] down by one. */
static int32_t host_countdown(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    (void)n;
    ++((struct host_log*)user)->calls;
    const DLTensor* t = (const DLTensor*)&planes[0]->dl_tensor;
    int32_t* cell = (int32_t*)((char*)t->data + t->byte_offset);
    --*cell;
    return 0;
}

static int32_t host_fail(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    (void)n;
    (void)planes;
    ++((struct host_log*)user)->calls;
    return 7;
}

/* Calls the door on its own context from inside the callback: refused BAD_REQUEST naming this node. */
static int32_t host_reenter(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct host_log* log = (struct host_log*)user;
    (void)n;
    (void)planes;
    ++log->calls;
    log->reentry_status = eg_copy(log->ctx, log->plane, log->plane);
    size_t len = 0;
    eg_error(log->ctx, log->reentry_reason, sizeof(log->reentry_reason), &len);
    return 0;
}

static void host_release(void* user) { ++((struct host_log*)user)->released; }

static eg_host_node* host_node_make(eg_ctx* ctx, const char* name, eg_host_fn fn, struct host_log* log) {
    struct eg_host_node_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.name = name;
    d.fn = fn;
    d.user = log;
    d.release = host_release;
    eg_host_node* node = NULL;
    return eg_host_node_new(ctx, &d, &node) == EG_OK ? node : NULL;
}

static eg_status host_call1(eg_ctx* ctx, eg_host_node* node, eg_plane* plane, uint32_t access) {
    return eg_host_call(ctx, node, 1, &plane, &access);
}

/* Eager host calls: the callback sees the declared planes and writes one, a failure is FAULT by name, a door call from inside is refused by name,
 * a bad declaration is refused, and the release function runs once. */
static void check_host_node_eager(eg_ctx* ctx) {
    double x[4] = { 1, 2, 3, 4 }, y[4] = { 0, 0, 0, 0 };
    struct tensor tx, ty;
    eg_plane *px = wrap(ctx, &tx, x, 4, kDLFloat, 64), *py = wrap(ctx, &ty, y, 4, kDLFloat, 64);
    struct host_log shift = { 0 }, failing = { 0 }, again = { 0 };
    eg_host_node *ns = host_node_make(ctx, "shift", host_shift, &shift), *nf = host_node_make(ctx, "failing", host_fail, &failing);
    eg_host_node* nr = host_node_make(ctx, "reenter", host_reenter, &again);
    if (!px || !py || !ns || !nf || !nr) {
        check(0, "host node eager rows: planes and nodes made");
        return;
    }
    eg_plane* two[2] = { px, py };
    const uint32_t shift_access[2] = { EG_ACCESS_READ, EG_ACCESS_WRITE };
    check(eg_host_call(ctx, ns, 2, two, shift_access) == EG_OK && shift.calls == 1 && shift.shape_ok && y[0] == 2.0 && y[3] == 5.0 && x[3] == 4.0,
          "eg_host_call: the callback sees the declared planes (shapes, values) and writes the one declared WRITE");
    const eg_status st = host_call1(ctx, nf, py, EG_ACCESS_READ);
    check(st == EG_FAULT && failing.calls == 1 && reason_has(ctx, "host node 'failing' failed (7)"), "a nonzero return of the callback is FAULT naming the node and the code");
    again.ctx = ctx;
    again.plane = px;
    check(host_call1(ctx, nr, px, EG_ACCESS_READ) == EG_OK && again.calls == 1 && again.reentry_status == EG_BAD_REQUEST &&
              strstr(again.reentry_reason, "host node 'reenter'") != NULL,
          "a door call on the same context from inside the callback is refused BAD_REQUEST naming the host node; the outer call is OK");
    struct host_log flags = { 0 };
    eg_host_node* nfl = host_node_make(ctx, "flags", host_flags, &flags);
    eg_plane* three[3] = { px, py, px };
    eg_plane* distinct[3];
    double extra[4] = { 0, 0, 0, 0 };
    struct tensor te;
    eg_plane* pe = wrap(ctx, &te, extra, 4, kDLFloat, 64);
    distinct[0] = px, distinct[1] = py, distinct[2] = pe;
    (void)three;
    const uint32_t flag_access[3] = { EG_ACCESS_READ, EG_ACCESS_WRITE, EG_ACCESS_READ | EG_ACCESS_WRITE };
    check(nfl && pe && eg_host_call(ctx, nfl, 3, distinct, flag_access) == EG_OK && flags.shape_ok == 1 && flags.calls == 0,
          "the views a callback gets are borrowed (NULL deleter) and carry READ_ONLY exactly on the plane declared READ only, not on WRITE or READ|WRITE");
    eg_host_node_free(ctx, nfl);
    eg_plane_free(ctx, pe);
    /* A plane the caller wrapped read-only is not writable by a callback:
     * refused by name, the flag kept, the memory untouched. */
    double frozen[4] = { 1, 2, 3, 4 };
    struct tensor tfz;
    tensor_init(&tfz, frozen, 4, 64);
    tfz.managed.flags     = DLPACK_FLAG_BITMASK_READ_ONLY;
    eg_plane* pfz         = NULL;
    struct host_log scale = { 0 };
    scale.factor          = 99.0;
    eg_host_node* nsc     = host_node_make(ctx, "scale", host_scale, &scale);
    check(nsc && eg_plane_wrap(ctx, &tfz.managed, &pfz) == EG_OK
            && host_call1(ctx, nsc, pfz, EG_ACCESS_WRITE) == EG_BAD_REQUEST
            && reason_has(ctx, "a read-only plane is written")
            && host_call1(ctx, nsc, pfz, EG_ACCESS_READ | EG_ACCESS_WRITE)
                == EG_BAD_REQUEST
            && scale.calls == 0 && frozen[0] == 1.0
            && (tfz.managed.flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0,
        "eg_host_call: a plane declared WRITE that is read-only is refused by "
        "name before the callback runs, and the plane keeps its read-only "
        "flag");
    check(nsc && host_call1(ctx, nsc, pfz, EG_ACCESS_READ) == EG_OK
            && scale.calls == 1,
        "eg_host_call: a read-only plane declared READ is passed (the callback "
        "runs)");
    eg_host_node_free(ctx, nsc);
    eg_plane_free(ctx, pfz);
    eg_plane_free(ctx, pe);
    check(host_call1(ctx, ns, px, 0) == EG_BAD_REQUEST && reason_has(ctx, "access 0") && host_call1(ctx, ns, px, 4) == EG_BAD_REQUEST && reason_has(ctx, "access 4"),
          "eg_host_call: an access other than READ, WRITE or both is refused by name");
    eg_plane* dup[2] = { px, px };
    check(eg_host_call(ctx, ns, 2, dup, shift_access) == EG_BAD_REQUEST && reason_has(ctx, "declared twice"), "eg_host_call: a plane declared twice is refused by name");
    check(eg_host_call(ctx, ns, 1, NULL, shift_access) == EG_BAD_REQUEST && eg_host_call(ctx, ns, -1, two, shift_access) == EG_BAD_REQUEST &&
              eg_host_call(ctx, NULL, 0, NULL, NULL) == EG_BAD_REQUEST && reason_has(ctx, "host node is NULL"),
          "eg_host_call: planes missing, n_planes below 0, a NULL node: refused BAD_REQUEST");
    struct eg_host_node_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    eg_host_node* none = NULL;
    check(eg_host_node_new(ctx, &d, &none) == EG_BAD_REQUEST && reason_has(ctx, "name") && none == NULL, "eg_host_node_new without a name: refused");
    d.name = "nofn";
    check(eg_host_node_new(ctx, &d, &none) == EG_BAD_REQUEST && reason_has(ctx, "fn is NULL"), "eg_host_node_new without a function: refused");
    d.fn = host_shift;
    d.flags = EG_HOST_NODE_NOT_BITWISE << 1;
    check(eg_host_node_new(ctx, &d, &none) == EG_BAD_REQUEST && reason_has(ctx, "unknown bits"), "eg_host_node_new with an unknown flag: refused");
    check(eg_host_node_free(ctx, ns) == EG_OK && shift.released == 1 && eg_host_node_free(ctx, nf) == EG_OK && failing.released == 1 && eg_host_node_free(ctx, nr) == EG_OK &&
              again.released == 1 && eg_host_node_free(ctx, NULL) == EG_OK,
          "eg_host_node_free: the release function of each node ran exactly once; NULL is accepted");
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, py);
}

/* A strided array is refused by a host step, read-only or writable, eager or in a recording (the reverse replays only what a recording holds);
 * a contiguous array of the same values still runs. */
static void check_host_node_strided(eg_ctx* ctx) {
    double x[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    int64_t stride[1] = { 2 };
    struct tensor ts;
    tensor_init(&ts, x, 4, 64);
    ts.managed.dl_tensor.strides = stride;
    eg_plane* ps = NULL;
    struct host_log scale = { 0 };
    scale.factor          = 2.0;
    eg_host_node* nsc     = host_node_make(ctx, "scale", host_scale, &scale);
    const char* sentence  = "eg_host_call: planes[0]: the array must be contiguous (a host step refuses a strided array; pass a contiguous copy)";
    int ok                = nsc && eg_plane_wrap(ctx, &ts.managed, &ps) == EG_OK;
    ok = ok && host_call1(ctx, nsc, ps, EG_ACCESS_READ) == EG_BAD_REQUEST && reason_has(ctx, sentence);
    ok = ok && host_call1(ctx, nsc, ps, EG_ACCESS_READ | EG_ACCESS_WRITE) == EG_BAD_REQUEST && reason_has(ctx, sentence);
    ok = ok && eg_record_begin(ctx) == EG_OK && host_call1(ctx, nsc, ps, EG_ACCESS_WRITE) == EG_BAD_REQUEST && reason_has(ctx, sentence)
         && eg_record_abort(ctx) == EG_OK;
    check(ok && scale.calls == 0 && x[0] == 1.0 && x[2] == 3.0,
          "eg_host_call: a strided array, read-only or writable, eager or in a recording, is refused BAD_REQUEST by name with a copy as the remedy; the callback never runs");
    double dense[4] = { 1, 2, 3, 4 };
    struct tensor td;
    eg_plane* pd = wrap(ctx, &td, dense, 4, kDLFloat, 64);
    check(pd && nsc && host_call1(ctx, nsc, pd, EG_ACCESS_READ | EG_ACCESS_WRITE) == EG_OK && scale.calls == 1 && dense[3] == 8.0,
          "eg_host_call: a contiguous array still runs and is written");
    int64_t empty_strides[2] = { 6, 2 };
    struct tensor te;
    eg_plane* pe                 = wrap(ctx, &te, dense, 0, kDLFloat, 64);
    te.managed.dl_tensor.ndim    = 2;
    te.managed.dl_tensor.strides = empty_strides;
    te.shape[0]                  = 0;
    te.shape[1]                  = 3;
    check(pe && nsc && host_call1(ctx, nsc, pe, EG_ACCESS_READ) == EG_OK,
        "eg_host_call: a zero-size array with non-compact strides is accepted "
        "(it holds nothing)");
    eg_plane_free(ctx, pe);
    eg_host_node_free(ctx, nsc);
    eg_plane_free(ctx, ps);
    eg_plane_free(ctx, pd);
}

/* launch (y = a y + b) -> host node (y *= 3) -> launch, recorded and replayed twice, against the same work done eagerly (bitwise); the description
 * names the node and its hazard edges; a free while the graph holds the node is deferred and the release runs once, at the graph's free. */
static void check_host_node_recorded(eg_ctx* ctx, eg_unit* axpb) {
    enum { K = 16 };
    static double yr[K], yd[K];
    const double a = 0.5, b = 1.0;
    struct tensor tr, td;
    for (int i = 0; i < K; ++i) yr[i] = yd[i] = (double)(i % 7) * 0.37 - 1.0;
    eg_plane *pr = wrap(ctx, &tr, yr, K, kDLFloat, 64), *pd = wrap(ctx, &td, yd, K, kDLFloat, 64);
    eg_plan *plr = NULL, *pld = NULL;
    struct host_log rec = { .factor = 3.0 }, dir = { .factor = 3.0 };
    eg_host_node *nr = host_node_make(ctx, "triple", host_scale, &rec), *nd = host_node_make(ctx, "triple_eager", host_scale, &dir);
    int ok = pr && pd && nr && nd && plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, K, 0, NULL, NULL, &plr) == EG_OK &&
             plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, K, 0, NULL, NULL, &pld) == EG_OK && bind(ctx, plr, pr, pr, &a, &b) == EG_OK && bind(ctx, pld, pd, pd, &a, &b) == EG_OK;
    if (!ok) {
        check(0, "host node recorded rows: planes, plans and nodes made");
        return;
    }
    eg_graph* g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, plr, NULL) == EG_OK && host_call1(ctx, nr, pr, EG_ACCESS_READ | EG_ACCESS_WRITE) == EG_OK &&
         eg_launch(ctx, plr, NULL) == EG_OK && rec.calls == 0 && eg_record_end(ctx, NULL, &g) == EG_OK && rec.calls == 0;
    for (int rep = 0; ok && rep < 2; ++rep) {
        ok = eg_graph_launch(ctx, g) == EG_OK && eg_launch(ctx, pld, NULL) == EG_OK && host_call1(ctx, nd, pd, EG_ACCESS_READ | EG_ACCESS_WRITE) == EG_OK &&
             eg_launch(ctx, pld, NULL) == EG_OK;
    }
    check(ok && rec.calls == 2 && dir.calls == 2 && memcmp(yr, yd, sizeof(yr)) == 0,
          "launch -> host node -> launch recorded and replayed twice: the callback ran once per replay and the planes equal the same work done eagerly, bitwise");
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    int raw01 = 0, raw12 = 0;
    ok = eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 3 && d.nodes[0].kind == EG_GNODE_LAUNCH && d.nodes[1].kind == EG_GNODE_HOST &&
         d.nodes[2].kind == EG_GNODE_LAUNCH && d.nodes[1].unit != NULL && strcmp(d.nodes[1].unit, "triple") == 0 && d.nodes[1].n_planes == 1 &&
         d.nodes[1].planes[0] == pr && d.nodes[1].access[0] == 3 && d.nodes[1].slot[0] == -1;
    for (int32_t i = 0; ok && i < d.n_edges; ++i) {
        const struct eg_graph_edge* e = &d.edges[i];
        if (e->kind == EG_GEDGE_RAW && e->from == 0 && e->to == 1 && e->plane == pr && e->to_slot == -1) raw01 = 1;
        if (e->kind == EG_GEDGE_RAW && e->from == 1 && e->to == 2 && e->plane == pr && e->from_slot == -1) raw12 = 1;
    }
    check(ok && raw01 && raw12 && d.n_levels == 3, "eg_graph_describe: a HOST node with its name and declared plane, a RAW edge into it and out of it by the declaration, three levels");
    check(eg_host_node_free(ctx, nr) == EG_OK && rec.released == 0 && host_call1(ctx, nr, pr, EG_ACCESS_READ) == EG_BAD_REQUEST && reason_has(ctx, "already freed") &&
              eg_graph_launch(ctx, g) == EG_OK && rec.calls == 3 && eg_graph_free(ctx, g) == EG_OK && rec.released == 1,
          "eg_host_node_free while a graph holds the node is deferred: the graph still replays it, a new call is refused, and the release function runs once, at eg_graph_free");
    check(eg_host_node_free(ctx, nd) == EG_OK && dir.released == 1 && eg_plan_free(ctx, plr) == EG_OK && eg_plan_free(ctx, pld) == EG_OK && eg_plane_free(ctx, pr) == EG_OK &&
              eg_plane_free(ctx, pd) == EG_OK,
          "the eagerly used node released once; plans and planes freed");

    /* a failing node stops the replay; a door call from inside a replayed callback is refused by name too */
    double y[4] = { 1, 1, 1, 1 };
    struct tensor ty;
    eg_plane* py = wrap(ctx, &ty, y, 4, kDLFloat, 64);
    struct host_log fail = { 0 }, again = { .ctx = ctx }, after = { .factor = 2.0 };
    eg_host_node *nf = host_node_make(ctx, "failing", host_fail, &fail), *nre = host_node_make(ctx, "reenter", host_reenter, &again), *na = host_node_make(ctx, "after", host_scale, &after);
    again.plane = py;
    eg_graph *gf = NULL, *gr = NULL;
    ok = py && nf && nre && na && eg_record_begin(ctx) == EG_OK && host_call1(ctx, nf, py, EG_ACCESS_READ) == EG_OK &&
         host_call1(ctx, na, py, EG_ACCESS_READ | EG_ACCESS_WRITE) == EG_OK && eg_record_end(ctx, NULL, &gf) == EG_OK;
    check(ok && eg_graph_launch(ctx, gf) == EG_FAULT && reason_has(ctx, "host node 'failing' failed (7)") && after.calls == 0 && y[0] == 1.0,
          "a recorded host node that fails stops the replay there: eg_graph_launch is FAULT naming the node and no later node ran");
    ok = eg_record_begin(ctx) == EG_OK && host_call1(ctx, nre, py, EG_ACCESS_READ) == EG_OK && eg_record_end(ctx, NULL, &gr) == EG_OK && eg_graph_launch(ctx, gr) == EG_OK;
    check(ok && again.reentry_status == EG_BAD_REQUEST && strstr(again.reentry_reason, "host node 'reenter'") != NULL,
          "a door call from inside the callback of a replayed host node is refused BAD_REQUEST naming it");
    eg_graph_free(ctx, gf);
    eg_graph_free(ctx, gr);
    eg_host_node_free(ctx, nf);
    eg_host_node_free(ctx, nre);
    eg_host_node_free(ctx, na);
    eg_plane_free(ctx, py);
    check(fail.released == 1 && again.released == 1 && after.released == 1, "every node of the failure rows released once");
}

/* A host node in a fork branch, in a conditional arm and a WHILE body; a host node in one branch races a launch in the other on the planes it declares. */
static void check_host_node_structure(eg_ctx* ctx, eg_unit* axpb) {
    enum { K = 16 };
    static double y1[K], y2[K];
    const double a = 0.5, b = 1.0;
    struct tensor t1, t2, tc, tl;
    int32_t flag = 1, left = 3;
    for (int i = 0; i < K; ++i) y1[i] = 4.0, y2[i] = 8.0;
    eg_plane *p1 = wrap(ctx, &t1, y1, K, kDLFloat, 64), *p2 = wrap(ctx, &t2, y2, K, kDLFloat, 64), *pc = cell_at(ctx, &tc, &flag), *pl = cell_at(ctx, &tl, &left);
    eg_plan* pl2 = NULL;
    struct host_log log = { .factor = 2.0 }, dec = { 0 };
    eg_host_node *n1 = host_node_make(ctx, "double", host_scale, &log), *nd = host_node_make(ctx, "countdown", host_countdown, &dec);
    int ok = p1 && p2 && pc && pl && n1 && nd && plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, K, 0, NULL, NULL, &pl2) == EG_OK && bind(ctx, pl2, p2, p2, &a, &b) == EG_OK;
    if (!ok) {
        check(0, "host node structure rows: planes, plan and nodes made");
        return;
    }
    eg_graph* g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && host_call1(ctx, n1, p1, EG_ACCESS_READ | EG_ACCESS_WRITE) == EG_OK &&
         eg_record_fork_branch(ctx) == EG_OK && eg_launch(ctx, pl2, NULL) == EG_OK && eg_record_fork_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK &&
         eg_graph_launch(ctx, g) == EG_OK;
    check(ok && y1[0] == 8.0 && y2[0] == 5.0 && log.calls == 1, "a fork with a host node in one branch and a launch in the other: both ran once on their own planes");
    eg_graph_free(ctx, g);
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && host_call1(ctx, n1, p2, EG_ACCESS_WRITE) == EG_OK && eg_record_fork_branch(ctx) == EG_OK &&
         eg_launch(ctx, pl2, NULL) == EG_OK;
    check(ok && eg_record_fork_end(ctx) == EG_BAD_REQUEST && reason_has(ctx, "race between node 2 (host node 'double') slot 'planes[0]'") && eg_record_abort(ctx) == EG_OK,
          "a host node writing a plane a launch of another branch reads and writes is a race, named by the node and the declaration");
    log.calls = 0;
    struct eg_cond_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.cell = pc;
    d.kind = EG_COND_IF;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && host_call1(ctx, n1, p1, EG_ACCESS_READ | EG_ACCESS_WRITE) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK;
    ok = ok && log.calls == 1 && y1[0] == 16.0 && (flag = 0, eg_graph_launch(ctx, g) == EG_OK) && log.calls == 1 && y1[0] == 16.0;
    check(ok, "a host node in a conditional arm runs when the test holds and not when it does not");
    eg_graph_free(ctx, g);
    d.cell = pl;
    d.kind = EG_COND_WHILE;
    d.max_iters = 8;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && host_call1(ctx, nd, pl, EG_ACCESS_READ | EG_ACCESS_WRITE) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK;
    check(ok && dec.calls == 3 && left == 0, "a host node in a WHILE body runs once per iteration until the cell reads zero");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, pl2);
    eg_host_node_free(ctx, n1);
    eg_host_node_free(ctx, nd);
    eg_plane_free(ctx, p1);
    eg_plane_free(ctx, p2);
    eg_plane_free(ctx, pc);
    eg_plane_free(ctx, pl);
}

/* ---- WHILE body control: counter, limit and break (eg_cond_desc.counter, .limit, .brk) ---- */

/* planes[0] (int32) += 1. */
static int32_t host_tick(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    (void)user, (void)n;
    const DLTensor* t = (const DLTensor*)&planes[0]->dl_tensor;
    *(int32_t*)((char*)t->data + t->byte_offset) += 1;
    return 0;
}

/* out[counter] = counter: planes[0] is the loop's counter (uint32), planes[1] an int32 array. */
static int32_t host_index_out(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    (void)user, (void)n;
    const DLTensor *c = (const DLTensor*)&planes[0]->dl_tensor, *o = (const DLTensor*)&planes[1]->dl_tensor;
    const uint32_t at = *(const uint32_t*)((const char*)c->data + c->byte_offset);
    ((int32_t*)((char*)o->data + o->byte_offset))[at] = (int32_t)at;
    return 0;
}

/* brk = 1 when the counter (planes[0]) reads the log's `calls`: the iteration to break at. */
static int32_t host_brk_at(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    (void)n;
    const DLTensor *c = (const DLTensor*)&planes[0]->dl_tensor, *b = (const DLTensor*)&planes[1]->dl_tensor;
    if (*(const uint32_t*)((const char*)c->data + c->byte_offset) == (uint32_t)((const struct host_log*)user)->calls) *(uint32_t*)((char*)b->data + b->byte_offset) = 1;
    return 0;
}

static eg_status host_call2(eg_ctx* ctx, eg_host_node* node, eg_plane* a, uint32_t access_a, eg_plane* b, uint32_t access_b) {
    eg_plane* planes[2] = { a, b };
    const uint32_t access[2] = { access_a, access_b };
    return eg_host_call(ctx, node, b != NULL ? 2 : 1, planes, access);
}

/* A WHILE of `d` (its kind and planes filled by the caller) whose body ticks `ticks` and counts `cell` down; the graph, or NULL. */
static eg_graph* while_tick_graph(eg_ctx* ctx, const struct eg_cond_desc* d, eg_host_node* tick, eg_plane* ticks, eg_host_node* down, eg_plane* cell) {
    eg_graph* g = NULL;
    int ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, d) == EG_OK && host_call2(ctx, tick, ticks, EG_ACCESS_READ | EG_ACCESS_WRITE, NULL, 0) == EG_OK &&
             host_call2(ctx, down, cell, EG_ACCESS_READ | EG_ACCESS_WRITE, NULL, 0) == EG_OK && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    return ok ? g : NULL;
}

static void check_while_control(eg_ctx* ctx) {
    int32_t ticks = 0, cell = 0, ticks_b = 0, out[9];
    uint32_t counter = 99, limit = 0, brk = 0, two[2] = { 0, 0 };
    struct tensor tk, tc, tkb, to, tn, tl, tb, tt;
    struct host_log down_log = { 0 }, tick_log = { 0 }, idx_log = { 0 }, brk_log = { .calls = 3 };
    eg_plane *pk = wrap(ctx, &tk, &ticks, 1, kDLInt, 32), *pc = wrap(ctx, &tc, &cell, 1, kDLInt, 32), *pkb = wrap(ctx, &tkb, &ticks_b, 1, kDLInt, 32),
             *po = wrap(ctx, &to, out, 9, kDLInt, 32), *pn = wrap(ctx, &tn, &counter, 1, kDLUInt, 32), *pl = wrap(ctx, &tl, &limit, 1, kDLUInt, 32),
             *pb = wrap(ctx, &tb, &brk, 1, kDLUInt, 32), *pt = wrap(ctx, &tt, two, 2, kDLUInt, 32);
    eg_host_node *down = host_node_make(ctx, "down", host_countdown, &down_log), *tick = host_node_make(ctx, "tick", host_tick, &tick_log),
                 *idx = host_node_make(ctx, "index", host_index_out, &idx_log), *tick_b = host_node_make(ctx, "tick_b", host_tick, &tick_log),
                 *stop = host_node_make(ctx, "stop", host_brk_at, &brk_log);
    int ok = pk && pc && pkb && po && pn && pl && pb && pt && down && tick && idx && tick_b && stop;
    if (!ok) {
        check(0, "WHILE body control: planes and host nodes made");
        return;
    }
    struct eg_cond_desc d;
    eg_graph* g = NULL;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = EG_COND_WHILE;

    /* counter: seven iterations by the cell test; a body node writes out[counter] = counter (oracle: the index sequence) */
    d.cell = pc;
    d.counter = pn;
    cell = 7;
    for (int i = 0; i < 9; ++i) out[i] = -1;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && host_call2(ctx, down, pc, EG_ACCESS_READ | EG_ACCESS_WRITE, NULL, 0) == EG_OK &&
         host_call2(ctx, idx, pn, EG_ACCESS_READ, po, EG_ACCESS_WRITE) == EG_OK && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK &&
         eg_graph_launch(ctx, g) == EG_OK;
    for (int i = 0; i < 9; ++i) ok = ok && out[i] == (i < 7 ? i : -1);
    check(ok && counter == 7, "a WHILE of seven iterations by its cell: the counter reads 7 and the body saw the indices 0 to 6 in order");
    eg_graph_free(ctx, g);

    /* the smallest bound wins: max_iters, limit and cell; the counter holds the iterations run */
    const struct { int64_t max; int32_t limit, cell, want; } bounds[] = { { 3, 5, 100, 3 }, { 6, 2, 100, 2 }, { 6, 5, 4, 4 }, { 6, 5, 0, 0 } };
    for (size_t i = 0; i < sizeof(bounds) / sizeof(bounds[0]); ++i) {
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.cell = pc, d.max_iters = bounds[i].max, d.limit = pl, d.counter = pn;
        g = while_tick_graph(ctx, &d, tick, pk, down, pc);
        ticks = 0, limit = (uint32_t)bounds[i].limit, cell = bounds[i].cell, counter = 99;
        char what[160];
        snprintf(what, sizeof(what), "a WHILE with max_iters %d, limit %d and a cell that allows %d runs the smallest bound (%d iterations): the body and the counter agree",
                 (int)bounds[i].max, bounds[i].limit, bounds[i].cell, bounds[i].want);
        check(g != NULL && eg_graph_launch(ctx, g) == EG_OK && ticks == bounds[i].want && counter == (uint32_t)bounds[i].want, what);
        eg_graph_free(ctx, g);
    }

    /* limit alone (no cell): 4 iterations, then 2 after the plane changes between two replays (read at replay time) */
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.max_iters = 9, d.limit = pl, d.counter = pn;
    g = while_tick_graph(ctx, &d, tick, pk, down, pc);
    ticks = 0, limit = 4, cell = 100;
    ok = g != NULL && eg_graph_launch(ctx, g) == EG_OK && ticks == 4 && counter == 4;
    ticks = 0, limit = 2;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && ticks == 2 && counter == 2;
    check(ok, "a WHILE with a limit and no cell runs limit iterations (4), and the limit changed between replays is read at the replay (2)");
    eg_graph_free(ctx, g);

    /* brk: a body node sets it at iteration 3, so 4 iterations ran; a second replay starts over (the loop zeroes brk when it is entered) */
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.max_iters = 50, d.brk = pb, d.counter = pn;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && host_call2(ctx, tick, pk, EG_ACCESS_READ | EG_ACCESS_WRITE, NULL, 0) == EG_OK &&
         host_call2(ctx, stop, pn, EG_ACCESS_READ, pb, EG_ACCESS_READ | EG_ACCESS_WRITE) == EG_OK && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    for (int rep = 0; ok && rep < 2; ++rep) {
        ticks = 0;
        ok = eg_graph_launch(ctx, g) == EG_OK && ticks == 4 && counter == 4 && brk == 1;
    }
    check(ok, "a WHILE with a brk set by its body at iteration 3 runs 4 iterations, and a second replay runs 4 again (brk zeroed at entry)");
    eg_graph_free(ctx, g);

    /* mid-body break: [A, brk = counter, IF not brk { B }] under a limit of 5: B runs once fewer than A (oracle: the same work as a host loop) */
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.limit = pl, d.brk = pb, d.counter = pn;
    struct eg_cond_desc arm = { 0 };
    arm.struct_size = sizeof(arm), arm.kind = EG_COND_IF, arm.flags = EG_COND_NEGATE, arm.cell = pb;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_OK && host_call2(ctx, tick, pk, EG_ACCESS_READ | EG_ACCESS_WRITE, NULL, 0) == EG_OK &&
         eg_copy(ctx, pn, pb) == EG_OK && eg_record_cond_begin(ctx, &arm) == EG_OK && host_call2(ctx, tick_b, pkb, EG_ACCESS_READ | EG_ACCESS_WRITE, NULL, 0) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    limit = 5, ticks = ticks_b = 0;
    int32_t want_a = 0, want_b = 0;
    for (uint32_t i = 0, host_brk = 0; i < 5; ++i) {
        ++want_a;
        host_brk = i;
        if (!host_brk) ++want_b;
        if (host_brk) break;
    }
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && ticks == want_a && ticks_b == want_b && ticks == ticks_b + 1;
    check(ok, "a mid-body break (the cell copied into brk, the rest of the body in an IF on brk with EG_COND_NEGATE): B ran one time fewer than A, as in the host loop");
    eg_graph_free(ctx, g);

    /* refusals, each by name; a refused begin leaves the recording open, so it is aborted */
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.max_iters = 4;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, "a loop needs a cell, a limit or a brk to stop") && eg_record_abort(ctx) == EG_OK;
    check(ok, "a WHILE with no cell, limit or brk is refused by name");
    const struct { eg_plane* plane; const char* what; } bad[] = { { pc, "uint32" }, { pt, "one-cell" } };
    for (size_t i = 0; i < 2; ++i) {
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.cell = pc, d.counter = bad[i].plane;
        char what[120];
        snprintf(what, sizeof(what), "a counter that is not a one-cell uint32 plane is refused (%s expected)", bad[i].what);
        ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, bad[i].what) && eg_record_abort(ctx) == EG_OK;
        check(ok, what);
    }
    const struct { eg_plane* limit; int64_t limit_index; eg_plane* brk; int64_t brk_index; const char* needle; } range[] = {
        { pl, 1, NULL, 0, "limit_index 1" }, { NULL, 0, pb, -1, "brk_index -1" } };
    for (size_t i = 0; i < 2; ++i) {
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d), d.kind = EG_COND_WHILE, d.cell = pc, d.limit = range[i].limit, d.limit_index = range[i].limit_index, d.brk = range[i].brk,
        d.brk_index = range[i].brk_index;
        ok = eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, range[i].needle) && eg_record_abort(ctx) == EG_OK;
        check(ok, i == 0 ? "a limit_index outside its plane is refused by name" : "a brk_index outside its plane is refused by name");
    }
    const eg_cond_kind others[] = { EG_COND_IF, EG_COND_IF_ELSE, EG_COND_SWITCH };
    ok = 1;
    for (size_t k = 0; k < 3; ++k)
        for (int member = 0; member < 3; ++member) {
            memset(&d, 0, sizeof(d));
            d.struct_size = sizeof(d), d.kind = others[k], d.cell = pc, d.n_arms = others[k] == EG_COND_SWITCH ? 2 : 0;
            d.counter = member == 0 ? pn : NULL, d.limit = member == 1 ? pl : NULL, d.brk = member == 2 ? pb : NULL;
            const char* name = member == 0 ? "counter" : member == 1 ? "limit" : "brk";
            char needle[48];
            snprintf(needle, sizeof(needle), "eg_cond_desc.%s is for WHILE only", name);
            ok = ok && eg_record_begin(ctx) == EG_OK && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST && reason_has(ctx, needle) && eg_record_abort(ctx) == EG_OK;
        }
    check(ok, "a counter, limit or brk on an IF, IF_ELSE or SWITCH is refused by name");

    /* a struct that ends before counter, limit and brk is another door's */
    memset(&d, 0, sizeof(d));
    d.struct_size = (uint32_t)offsetof(struct eg_cond_desc, counter),
    d.kind = EG_COND_WHILE, d.cell = pc, d.max_iters = 2;
    check(eg_record_begin(ctx) == EG_OK
            && eg_record_cond_begin(ctx, &d) == EG_BAD_REQUEST
            && refused_size(ctx, "eg_cond_desc",
                (uint32_t)offsetof(struct eg_cond_desc, counter), sizeof(d))
            && eg_record_abort(ctx) == EG_OK,
        "a conditional descriptor that ends before counter, limit and brk is "
        "refused naming both sizes");

    eg_host_node_free(ctx, down), eg_host_node_free(ctx, tick), eg_host_node_free(ctx, idx), eg_host_node_free(ctx, tick_b), eg_host_node_free(ctx, stop);
    eg_plane* all[] = { pk, pc, pkb, po, pn, pl, pb, pt };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) eg_plane_free(ctx, all[i]);
}

/* A node alive when its context is freed releases its user data at that free, once. */
static void check_host_node_context_free(void) {
    eg_ctx* other = make_ctx();
    struct host_log log = { 0 };
    eg_host_node* node = other != NULL ? host_node_make(other, "kept", host_scale, &log) : NULL;
    check(node != NULL && eg_ctx_free(other) == EG_OK && log.released == 1, "a host node still alive at eg_ctx_free releases its user data once");
}

/* ---- child graphs (eg_record_child_graph): the refusals that need no device
 * ---- */

/* One request to record a child graph, over the planes it declares and, for the
 * reverse, the buffers it names. */
struct child_request {
    struct eg_child_graph_desc desc;
    eg_plane* planes[3];
    uint32_t access[3];
    eg_plane* vjp_planes[3];
    int32_t vjp_of[3];
    uint32_t vjp_role[3];
};

/* A request named "kernel" over @p n planes; every pointer member points into
 * the request itself. */
static void child_request_init(struct child_request* r, eg_plane* const* planes,
    const uint32_t* access, int32_t n)
{
    memset(r, 0, sizeof(*r));
    for (int32_t i = 0; i < n; ++i)
        r->planes[i] = planes[i], r->access[i] = access[i];
    r->desc.struct_size = sizeof(r->desc);
    r->desc.name        = "kernel";
    r->desc.graph       = 0x1000;
    r->desc.planes      = r->planes;
    r->desc.access      = r->access;
    r->desc.n_planes    = n;
}

/* Adds the reverse: its graph and n buffers, each (buffer, forward plane index,
 * role). */
static void child_request_vjp(struct child_request* r, int32_t n,
    eg_plane* const* buffers, const int32_t* of, const uint32_t* roles)
{
    r->desc.vjp          = 0x2000;
    r->desc.vjp_planes   = r->vjp_planes;
    r->desc.vjp_of       = r->vjp_of;
    r->desc.vjp_role     = r->vjp_role;
    r->desc.n_vjp_planes = n;
    for (int32_t k = 0; k < n; ++k)
        r->vjp_planes[k] = buffers[k], r->vjp_of[k] = of[k],
        r->vjp_role[k] = roles[k];
}

static int child_refused(eg_ctx* ctx, const struct eg_child_graph_desc* desc,
    eg_status want, const char* sentence)
{
    const eg_status st = eg_record_child_graph(ctx, desc);
    return st == want && reason_has(ctx, sentence);
}

static void check_child_graph_host(eg_ctx* ctx)
{
    double a[4] = { 1, 2, 3, 4 }, b[4] = { 0, 0, 0, 0 }, g[4] = { 0, 0, 0, 0 },
           s[3] = { 0, 0, 0 }, foreign_data[4] = { 0, 0, 0, 0 };
    int32_t n[4]      = { 1, 2, 3, 4 };
    float f[4]        = { 0, 0, 0, 0 };
    double strided[8] = { 0 }, frozen[4] = { 1, 2, 3, 4 };
    struct tensor ta, tb, tg, ts, tn, tf, tst, tfz, tfo, tgone;
    eg_ctx* other      = make_ctx();
    eg_plane *pa       = wrap(ctx, &ta, a, 4, kDLFloat, 64),
             *pb       = wrap(ctx, &tb, b, 4, kDLFloat, 64),
             *pg       = wrap(ctx, &tg, g, 4, kDLFloat, 64);
    eg_plane *ps       = wrap(ctx, &ts, s, 3, kDLFloat, 64),
             *pn       = wrap(ctx, &tn, n, 4, kDLInt, 32),
             *pf       = wrap(ctx, &tf, f, 4, kDLFloat, 32);
    eg_plane* pgone    = wrap(ctx, &tgone, b, 4, kDLFloat, 64);
    eg_plane* pforeign = other != NULL
        ? wrap(other, &tfo, foreign_data, 4, kDLFloat, 64)
        : NULL;
    tensor_init(&tst, strided, 4, 64);
    tst.managed.dl_tensor.dtype.code = kDLFloat;
    int64_t stride2                  = 2;
    tst.managed.dl_tensor.strides    = &stride2;
    eg_plane* pst                    = NULL;
    eg_plane* pfz                    = NULL;
    tensor_init(&tfz, frozen, 4, 64);
    tfz.managed.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
    if (!pa || !pb || !pg || !ps || !pn || !pf || !pgone || !pforeign
        || eg_plane_wrap(ctx, &tst.managed, &pst) != EG_OK
        || eg_plane_wrap(ctx, &tfz.managed, &pfz) != EG_OK
        || eg_plane_free(ctx, pgone) != EG_OK) {
        check(0, "child graph rows: planes made");
        return;
    }
    const uint32_t rd = EG_ACCESS_READ, wr = EG_ACCESS_WRITE,
                   rw       = EG_ACCESS_READ | EG_ACCESS_WRITE;
    eg_plane* ab[2]         = { pa, pb };
    const uint32_t rd_wr[2] = { rd, wr };
    struct child_request r;
    child_request_init(&r, ab, rd_wr, 2);

    check(child_refused(ctx, &r.desc, EG_BAD_REQUEST,
              "eg_record_child_graph: not recording; a graph another library "
              "captured runs only as a node of a recording (call "
              "eg_record_begin first)")
            && eg_record_child_graph(ctx, NULL) == EG_BAD_REQUEST
            && reason_has(ctx, "not recording"),
        "eg_record_child_graph: outside a recording it is refused BAD_REQUEST "
        "by name, whatever the request holds");

    check(
        eg_record_begin(ctx) == EG_OK, "child graph rows: a recording opened");
    check(eg_record_child_graph(NULL, &r.desc) == EG_BAD_REQUEST,
        "eg_record_child_graph: a NULL context is refused BAD_REQUEST");
    check(
        child_refused(ctx, NULL, EG_BAD_REQUEST, "eg_child_graph_desc is NULL"),
        "eg_record_child_graph: a NULL request is refused by name");
    r.desc.struct_size = sizeof(r.desc) - 8;
    check(child_refused(ctx, &r.desc, EG_BAD_REQUEST,
              "eg_child_graph_desc: size 72, this door's is 80"),
        "eg_record_child_graph: a request of another size is refused with both "
        "sizes");
    r.desc.struct_size = sizeof(r.desc);
    r.desc.name        = NULL;
    check(child_refused(ctx, &r.desc, EG_BAD_REQUEST,
              "eg_child_graph_desc.name: required, not empty"),
        "eg_record_child_graph: no name is refused by name");
    r.desc.name = "";
    check(child_refused(ctx, &r.desc, EG_BAD_REQUEST,
              "eg_child_graph_desc.name: required, not empty"),
        "eg_record_child_graph: an empty name is refused by name");
    r.desc.name  = "kernel";
    r.desc.graph = 0;
    check(child_refused(ctx, &r.desc, EG_BAD_REQUEST,
              "child graph 'kernel': the graph handle is 0"),
        "eg_record_child_graph: a graph handle of 0 is refused naming the "
        "node");
    r.desc.graph = 0x1000;

    int32_t counts[] = { 0, -1 };
    int counts_ok    = 1;
    for (int i = 0; i < 2; ++i) {
        r.desc.n_planes = counts[i];
        counts_ok       = counts_ok
            && child_refused(ctx, &r.desc, EG_BAD_REQUEST,
                "child graph 'kernel': declare at least one plane it reads or "
                "writes");
    }
    r.desc.n_planes = 2;
    check(counts_ok,
        "eg_record_child_graph: n_planes 0 and below 0 are refused: declare at "
        "least one plane");
    r.desc.planes       = NULL;
    const int no_planes = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "child graph 'kernel': n_planes 2 without planes and access");
    r.desc.planes       = r.planes;
    r.desc.access       = NULL;
    const int no_access = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "child graph 'kernel': n_planes 2 without planes and access");
    r.desc.access       = r.access;
    check(no_planes && no_access,
        "eg_record_child_graph: planes or access missing is refused by name");

    int access_ok = 1;
    for (uint32_t bad = 0; bad <= 4; bad += 4) {
        r.access[1] = bad;
        access_ok   = access_ok
            && child_refused(ctx, &r.desc, EG_BAD_REQUEST,
                bad == 0 ? "planes[1]: access 0 is not"
                         : "planes[1]: access 4 is not");
    }
    r.access[1] = wr;
    check(access_ok,
        "eg_record_child_graph: an access other than READ, WRITE or both is "
        "refused by name");
    r.planes[0] = NULL;
    const int null_plane
        = child_refused(ctx, &r.desc, EG_BAD_REQUEST, "planes[0] is NULL");
    r.planes[0]             = pgone;
    const int freed_plane   = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "planes[0]: plane is not a live handle of this context");
    r.planes[0]             = pforeign;
    const int foreign_plane = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "planes[0]: plane is not a live handle of this context");
    r.planes[0]             = pa;
    check(null_plane && freed_plane && foreign_plane,
        "eg_record_child_graph: a NULL, freed or foreign plane is refused by "
        "name");
    r.planes[1] = pa;
    check(child_refused(ctx, &r.desc, EG_BAD_REQUEST,
              "planes[1] is declared twice (with planes[0])"),
        "eg_record_child_graph: a plane declared twice is refused by name");
    r.planes[1] = pst;
    check(child_refused(ctx, &r.desc, EG_BAD_REQUEST,
              "planes[1]: the array must be contiguous"),
        "eg_record_child_graph: a strided plane is refused by name");
    r.planes[1] = pfz;
    check(child_refused(
              ctx, &r.desc, EG_BAD_REQUEST, "a read-only plane is written"),
        "eg_record_child_graph: a read-only plane declared WRITE is refused by "
        "name");
    r.planes[1] = pb;

    /* the reverse's members */
    eg_plane* vb[1]         = { pg };
    const int32_t of0[1]    = { 0 };
    const uint32_t value[1] = { EG_CHILD_VALUE },
                   cot[1]   = { EG_CHILD_COTANGENT },
                   grad[1]  = { EG_CHILD_GRADIENT };
    child_request_vjp(&r, 1, vb, of0, value);
    r.desc.vjp = 0;
    check(child_refused(ctx, &r.desc, EG_BAD_REQUEST,
              "child graph 'kernel': n_vjp_planes 1 without vjp"),
        "eg_record_child_graph: reverse buffers with no reverse graph are "
        "refused by name");
    r.desc.vjp          = 0x2000;
    r.desc.n_vjp_planes = -1;
    const int negative  = child_refused(
        ctx, &r.desc, EG_BAD_REQUEST, "child graph 'kernel': n_vjp_planes -1");
    r.desc.n_vjp_planes  = 1;
    r.desc.vjp_planes    = NULL;
    const int no_buffers = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "child graph 'kernel': n_vjp_planes 1 without vjp_planes, vjp_of and "
        "vjp_role");
    r.desc.vjp_planes    = r.vjp_planes;
    r.desc.vjp_role      = NULL;
    const int no_roles   = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "child graph 'kernel': n_vjp_planes 1 without vjp_planes, vjp_of and "
        "vjp_role");
    r.desc.vjp_role      = r.vjp_role;
    check(negative && no_buffers && no_roles,
        "eg_record_child_graph: a negative count, or reverse arrays missing, "
        "is refused by name");
    r.vjp_of[0]       = 2;
    const int of_high = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "child graph 'kernel' vjp_planes[0]: vjp_of 2 is outside the 2 "
        "declared planes");
    r.vjp_of[0]       = -1;
    const int of_low  = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "child graph 'kernel' vjp_planes[0]: vjp_of -1 is outside the 2 "
        "declared planes");
    r.vjp_of[0]       = 0;
    check(of_high && of_low,
        "eg_record_child_graph: vjp_of outside the declared planes is refused "
        "naming the buffer");
    int roles_ok = 1;
    for (uint32_t bad = 0; bad <= 4; bad += 4) {
        r.vjp_role[0] = bad;
        roles_ok      = roles_ok
            && child_refused(
                ctx, &r.desc, EG_BAD_REQUEST, "vjp_planes[0]: role");
    }
    r.vjp_role[0] = EG_CHILD_VALUE;
    check(roles_ok,
        "eg_record_child_graph: a role other than VALUE, COTANGENT or GRADIENT "
        "is refused naming the buffer");
    r.vjp_planes[0] = NULL;
    const int null_buffer
        = child_refused(ctx, &r.desc, EG_BAD_REQUEST, "vjp_planes[0] is NULL");
    r.vjp_planes[0]          = pgone;
    const int freed_buffer   = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "vjp_planes[0]: plane is not a live handle of this context");
    r.vjp_planes[0]          = pst;
    const int strided_buffer = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "vjp_planes[0]: the array must be contiguous");
    r.vjp_planes[0]          = pg;
    check(null_buffer && freed_buffer && strided_buffer,
        "eg_record_child_graph: a NULL, freed or strided reverse buffer is "
        "refused naming the buffer");

    /* role against how the forward plane is declared: planes[0] = pa is READ,
     * planes[1] = pb is WRITE */
    r.vjp_of[0]                   = 1;
    r.vjp_role[0]                 = EG_CHILD_VALUE;
    const int value_unread        = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "vjp_planes[0]: EG_CHILD_VALUE serves planes[1], which the graph does "
        "not read");
    r.vjp_of[0]                   = 0;
    r.vjp_role[0]                 = EG_CHILD_COTANGENT;
    const int cotangent_unwritten = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "vjp_planes[0]: EG_CHILD_COTANGENT serves planes[0], which the graph "
        "does not write");
    r.vjp_of[0]                   = 1;
    r.vjp_role[0]                 = EG_CHILD_GRADIENT;
    const int gradient_unread     = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "vjp_planes[0]: EG_CHILD_GRADIENT serves planes[1], which the graph "
        "does not read");
    check(value_unread && cotangent_unwritten && gradient_unread,
        "eg_record_child_graph: VALUE of a plane not read, COTANGENT of one "
        "not written, GRADIENT of one not read: refused naming the buffer");

    eg_plane* an[2]         = { pa, pn };
    const uint32_t rd_rw[2] = { rd, wr };
    struct child_request ri;
    child_request_init(&ri, an, rd_rw, 2);
    eg_plane* gb[1]              = { pg };
    const int32_t of_int_read[1] = { 1 };
    ri.planes[1]                 = pn;
    ri.access[1]                 = rd;
    child_request_vjp(&ri, 1, gb, of_int_read, grad);
    const int gradient_int  = child_refused(ctx, &ri.desc, EG_BAD_REQUEST,
        "vjp_planes[0]: EG_CHILD_GRADIENT serves planes[1], which is not a "
        "float plane");
    ri.access[1]            = wr;
    ri.vjp_role[0]          = EG_CHILD_COTANGENT;
    const int cotangent_int = child_refused(ctx, &ri.desc, EG_BAD_REQUEST,
        "vjp_planes[0]: EG_CHILD_COTANGENT serves planes[1], which is not a "
        "float plane");
    check(gradient_int && cotangent_int,
        "eg_record_child_graph: COTANGENT or GRADIENT of a plane that is not "
        "float is refused naming the buffer");

    /* (plane, role) once: two buffers asking the same role of the same plane */
    eg_plane* two_buffers[2]      = { pg, ps };
    const int32_t of_a_twice[2]   = { 0, 0 };
    const uint32_t value_twice[2] = { EG_CHILD_VALUE, EG_CHILD_VALUE };
    child_request_vjp(&r, 2, two_buffers, of_a_twice, value_twice);
    r.vjp_planes[1] = pb;
    check(child_refused(ctx, &r.desc, EG_BAD_REQUEST,
              "vjp_planes[1]: EG_CHILD_VALUE of planes[0] is already served by "
              "vjp_planes[0]"),
        "eg_record_child_graph: the same plane and role twice is refused "
        "naming the second buffer");

    /* dtype and shape of the buffer against the forward plane */
    eg_plane* odd[1] = { pf };
    child_request_vjp(&r, 1, odd, of0, value);
    const int dtype_differs = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "vjp_planes[0]: the buffer's dtype differs from planes[0]'s");
    odd[0]                  = ps;
    child_request_vjp(&r, 1, odd, of0, value);
    const int shape_differs = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "vjp_planes[0]: the buffer's shape differs from planes[0]'s");
    check(dtype_differs && shape_differs,
        "eg_record_child_graph: a reverse buffer of another dtype or shape "
        "than its forward plane is refused naming the buffer");

    /* a buffer that is a forward plane, except a VALUE buffer that is its own
     * read-only plane */
    eg_plane* own[1] = { pa };
    child_request_vjp(&r, 1, own, of0, cot);
    r.access[0]                  = rw;
    r.vjp_of[0]                  = 0;
    const int cotangent_is_plane = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "vjp_planes[0]: the buffer is declared plane planes[0]; capture the "
        "reverse over a buffer of its own");
    r.vjp_role[0]                = EG_CHILD_VALUE;
    const int value_is_written_plane
        = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
            "vjp_planes[0]: the buffer is declared plane planes[0]; capture "
            "the reverse over a buffer of its own");
    r.access[0]                    = rd;
    r.vjp_planes[0]                = pb;
    r.vjp_of[0]                    = 0;
    const int value_is_other_plane = child_refused(ctx, &r.desc, EG_BAD_REQUEST,
        "vjp_planes[0]: the buffer is declared plane planes[1]; capture the "
        "reverse over a buffer of its own");
    check(cotangent_is_plane && value_is_written_plane && value_is_other_plane,
        "eg_record_child_graph: a reverse buffer that is a declared plane is "
        "refused naming both, unless it is a VALUE buffer of its own plane "
        "declared read only");

    /* a buffer that another node of the recording uses */
    struct host_log log = { 0 };
    eg_host_node* node  = host_node_make(ctx, "earlier", host_scale, &log);
    eg_plane* gbuf[1]   = { pg };
    child_request_vjp(&r, 1, gbuf, of0, value);
    const int earlier = node != NULL
        && host_call1(ctx, node, pg, EG_ACCESS_READ) == EG_OK
        && child_refused(ctx, &r.desc, EG_BAD_REQUEST,
            "vjp_planes[0]: the buffer is a plane of another node of the "
            "recording; capture the reverse over a buffer of its own");
    check(earlier,
        "eg_record_child_graph: a reverse buffer that another node of the "
        "recording uses is refused naming the buffer");

    /* a request that passes every check on a host context: refused by name, and
     * the recording is as it was */
    eg_plane* own_read[1] = { pa };
    child_request_init(&r, ab, rd_wr, 2);
    child_request_vjp(&r, 1, own_read, of0, value);
    const char* host_sentence
        = "child graph 'kernel': a host context records no driver graph; a "
          "graph another library captured is device work and runs in a "
          "recording of a device context";
    const int own_value
        = child_refused(ctx, &r.desc, EG_NOT_WRITTEN, host_sentence);
    child_request_init(&r, ab, rd_wr, 2);
    const int plain
        = child_refused(ctx, &r.desc, EG_NOT_WRITTEN, host_sentence);
    eg_graph* graph = NULL;
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    check(own_value && plain && eg_record_end(ctx, NULL, &graph) == EG_OK
            && eg_graph_describe(ctx, graph, &d) == EG_OK && d.n_nodes == 1
            && d.nodes[0].kind == EG_GNODE_HOST,
        "eg_record_child_graph: on a host context a request that passes every "
        "check (a VALUE buffer that is its own read-only plane included) is "
        "refused NOT_WRITTEN by name, and the recording holds only what was "
        "recorded before");
    check(eg_graph_free(ctx, graph) == EG_OK
            && eg_host_node_free(ctx, node) == EG_OK && log.released == 1,
        "child graph rows: the graph and the node released");

    eg_record_abort(
        ctx); /* a row that failed before its end leaves nothing open */
    eg_plane_free(ctx, pa), eg_plane_free(ctx, pb), eg_plane_free(ctx, pg),
        eg_plane_free(ctx, ps), eg_plane_free(ctx, pn), eg_plane_free(ctx, pf),
        eg_plane_free(ctx, pst), eg_plane_free(ctx, pfz);
    eg_plane_free(other, pforeign);
    eg_ctx_free(other);
}

/* ---- checked units: the fault cell of the generated checks ---- */

enum { SC_N = 16, SC_LEN = 8, SC_GUARD = 2 };

/* The planes of one "scat" / "scatp" run: acc sits in the middle of a buffer whose guard cells must never change. */
struct scat_rig {
    int32_t idx[RN], jdx[RN];
    double val[RN], tbl[SC_LEN], buf[SC_LEN + 2 * SC_GUARD];
    struct tensor t[5];
    eg_plane* p[5];
    eg_plan* plan;
};

static void scat_reset(struct scat_rig* r, int n) {
    for (int i = 0; i < n; ++i) r->idx[i] = (3 * i) % SC_LEN, r->jdx[i] = (5 * i + 1) % SC_LEN, r->val[i] = 0.5 + 0.125 * i;
    for (int i = 0; i < SC_LEN; ++i) r->tbl[i] = 1.0 + 0.25 * i;
    for (int i = 0; i < SC_LEN + 2 * SC_GUARD; ++i) r->buf[i] = (i < SC_GUARD || i >= SC_LEN + SC_GUARD) ? -7.5 : 0.0;
}

static int scat_guards_hold(const struct scat_rig* r) {
    for (int i = 0; i < SC_GUARD; ++i)
        if (r->buf[i] != -7.5 || r->buf[SC_LEN + SC_GUARD + i] != -7.5) return 0;
    return 1;
}

static int scat_make(eg_ctx* ctx, struct scat_rig* r, eg_unit* unit, eg_structure structure, int n) {
    scat_reset(r, n);
    r->p[0] = wrap(ctx, &r->t[0], r->idx, n, kDLInt, 32);
    r->p[1] = wrap(ctx, &r->t[1], r->jdx, n, kDLInt, 32);
    r->p[2] = wrap(ctx, &r->t[2], r->val, n, kDLFloat, 64);
    r->p[3] = wrap(ctx, &r->t[3], r->buf + SC_GUARD, SC_LEN, kDLFloat, 64);
    r->p[4] = wrap(ctx, &r->t[4], r->tbl, SC_LEN, kDLFloat, 64);
    const int32_t slots[5] = { 0, 1, 2, 3, 4 };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 5;
    d.plane_slots = slots;
    d.planes = r->p;
    r->plan = NULL;
    return r->p[0] && r->p[1] && r->p[2] && r->p[3] && r->p[4] && plan(ctx, unit, structure, n, 0, NULL, NULL, &r->plan) == EG_OK && eg_bind(ctx, r->plan, &d) == EG_OK;
}

static void scat_free(eg_ctx* ctx, struct scat_rig* r) {
    eg_plan_free(ctx, r->plan);
    for (int i = 0; i < 5; ++i) eg_plane_free(ctx, r->p[i]);
}

/* The slot and index a FAULT reason names ("slot k ('name'): index i outside"), or -1. */
static int scat_reported(eg_ctx* ctx, long long* slot, long long* index) {
    char buf[512];
    size_t len = 0;
    if (eg_error(ctx, buf, sizeof(buf), &len) != EG_OK) return 0;
    const char* at = strstr(buf, "slot ");
    return at != NULL && sscanf(at, "slot %lld ('%*[^']'): index %lld outside", slot, index) == 2;
}

static void scat_show(eg_ctx* ctx) {
    char buf[512];
    size_t len = 0;
    if (eg_error(ctx, buf, sizeof(buf), &len) == EG_OK) printf("      reason: %s\n", buf);
}

static void check_checked_units(eg_ctx* ctx) {
    eg_unit *checked = NULL, *plain = NULL;
    check(load(ctx, "scat", 0x71, &checked) == EG_OK && load(ctx, "scatp", 0x72, &plain) == EG_OK, "eg_unit_load a checked unit (scat) and the same unit built unchecked (scatp)");
    if (checked == NULL || plain == NULL) return;
    struct scat_rig c, u;
    int ok = scat_make(ctx, &c, checked, EG_STRUCTURE_HOST_SERIAL, SC_N) && scat_make(ctx, &u, plain, EG_STRUCTURE_HOST_SERIAL, SC_N);
    check(ok, "checked and unchecked plans made: the door makes the fault cell, the caller binds slots 0..4 only");
    if (!ok) return;
    struct eg_entry_figures f;
    memset(&f, 0, sizeof(f));
    f.struct_size = sizeof(f);
    const int info = eg_plan_entry_figures(ctx, c.plan, &f) == EG_OK && (f.flags & EG_ENTRY_CHECKED) != 0;
    memset(&f, 0, sizeof(f));
    f.struct_size = sizeof(f);
    check(info && eg_plan_entry_figures(ctx, u.plan, &f) == EG_OK && (f.flags & EG_ENTRY_CHECKED) == 0, "eg_plan_entry_figures reports EG_ENTRY_CHECKED for the checked unit's plan and not for the unchecked one");

    check(eg_launch(ctx, c.plan, NULL) == EG_OK && eg_launch(ctx, u.plan, NULL) == EG_OK && memcmp(c.buf, u.buf, sizeof(c.buf)) == 0 && c.buf[SC_GUARD] != 0.0,
          "in range: the checked unit's plane is bitwise the unchecked unit's");

    int64_t* seen = (int64_t*)dlsym(dlopen(library_path, RTLD_NOW | RTLD_NOLOAD), "fixture_acc_samples");
    check(seen != NULL && *seen == SC_LEN && SC_LEN != SC_N, "an unchecked zeroed PLANE_OUT unit whose plane (8 elements) is shorter than the sample count (16) sees the plane length in its handle");
    long long slot = -1, index = -1;
    scat_reset(&c, SC_N);
    c.idx[7] = 100;
    check(eg_launch(ctx, c.plan, NULL) == EG_FAULT && reason_has(ctx, "unit 'scat': slot 3 ('acc'): index 100 outside its 8 elements") && scat_guards_hold(&c),
          "a zeroed PLANE_OUT write index out of range: FAULT naming the unit, slot, index and length; the plane's guard bytes are unchanged");
    scat_reset(&c, SC_N);
    c.jdx[3] = -4;
    check(eg_launch(ctx, c.plan, NULL) == EG_FAULT && scat_reported(ctx, &slot, &index) && slot == 4 && index == -4 && reason_has(ctx, "slot 4 ('tbl')") && scat_guards_hold(&c),
          "a table read index below zero: FAULT naming slot 4 ('tbl') and the index");
    scat_reset(&c, SC_N);
    scat_reset(&u, SC_N);
    check(eg_launch(ctx, c.plan, NULL) == EG_OK && eg_launch(ctx, u.plan, NULL) == EG_OK && memcmp(c.buf, u.buf, sizeof(c.buf)) == 0,
          "a good launch after a bad one is OK: the cell was reset, and the values are the unchecked unit's");

    /* a recorded graph replay */
    scat_reset(&c, SC_N);
    eg_graph* g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, c.plan, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_launch(ctx, g) == EG_OK;
    c.idx[2] = SC_LEN;
    const eg_status second = eg_graph_launch(ctx, g);
    const int bad = second == EG_FAULT && reason_has(ctx, "unit 'scat': slot 3 ('acc'): index 8 outside its 8 elements") && scat_guards_hold(&c);
    c.idx[2] = 6;
    if (!ok || !bad) scat_show(ctx);
    const eg_status third = eg_graph_launch(ctx, g);
    if (third != EG_OK) scat_show(ctx);
    check(ok && bad && third == EG_OK, "the same in a graph replay: a good replay, a bad one FAULT by name with the guards unchanged, a good one after it OK");
    eg_graph_free(ctx, g);

    /* a run: a finishing unit's plan, then the checked plan, in one step */
    eg_unit* c1 = NULL;
    static double k[RN], limit[RN], want_k[RN];
    static unsigned char mask[RN];
    struct tensor tk[3];
    count_inputs(k, limit, mask);
    (void)want_k;
    struct scat_rig run_rig;
    eg_plan* cp = load(ctx, "count1", 0xD1, &c1) == EG_OK ? count_plan(ctx, c1, EG_STRUCTURE_HOST_SERIAL, k, limit, mask, tk) : NULL;
    const int made = scat_make(ctx, &run_rig, checked, EG_STRUCTURE_HOST_SERIAL, RN);
    eg_plan* steps[2] = { cp, run_rig.plan };
    struct eg_runner_desc rd = runner_desc(steps, 2, 1000);
    eg_runner* run = NULL;
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    scat_reset(&run_rig, RN);
    run_rig.idx[5] = -1;
    ok = made && cp && eg_runner_new(ctx, &rd, &run) == EG_OK;
    if (!ok) scat_show(ctx);
    check(ok && eg_run(ctx, run, &rep) == EG_FAULT && reason_has(ctx, "unit 'scat': slot 3 ('acc'): index -1 outside its 8 elements") && scat_guards_hold(&run_rig),
          "the same in a run: FAULT by name after the run, the guard bytes unchanged");
    eg_runner_free(ctx, run);
    count_inputs(k, limit, mask);
    scat_reset(&run_rig, RN);
    run = NULL;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    check(ok && eg_runner_new(ctx, &rd, &run) == EG_OK && eg_run(ctx, run, &rep) == EG_OK, "a good run after a bad one is OK");
    eg_runner_free(ctx, run);
    eg_plan_free(ctx, cp);
    scat_free(ctx, &run_rig);
    eg_unit_free(ctx, c1);

    /* many samples violate at once: the reported slot and index belong to one violation (even samples break acc, odd samples break tbl) */
    struct scat_rig m;
    eg_host_threads(ctx, 4);
    ok = scat_make(ctx, &m, checked, EG_STRUCTURE_HOST_TEAM, 64);
    int consistent = ok;
    for (int rep_i = 0; ok && rep_i < 40; ++rep_i) {
        scat_reset(&m, 64);
        for (int i = 0; i < 64; ++i) {
            m.idx[i] = i % 2 == 0 ? 1000 + i : i % SC_LEN;
            m.jdx[i] = i % 2 == 0 ? i % SC_LEN : 4000 + i;
        }
        slot = index = -1;
        const int faulted = eg_launch(ctx, m.plan, NULL) == EG_FAULT && scat_reported(ctx, &slot, &index);
        consistent = consistent && faulted && ((slot == 3 && index >= 1000 && index < 1064 && index % 2 == 0) || (slot == 4 && index >= 4000 && index < 4064 && index % 2 == 1)) &&
                     scat_guards_hold(&m);
    }
    check(consistent, "40 launches where every sample violates (even samples the write, odd samples the table): the reported slot and index are always of one violation");
    eg_host_threads(ctx, 1);
    scat_free(ctx, &m);

    /* refusals */
    struct eg_bind_desc bd;
    const int32_t fslot[1] = { 5 };
    eg_plane* fp[1] = { c.p[4] };
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 1;
    bd.plane_slots = fslot;
    bd.planes = fp;
    check(eg_bind(ctx, c.plan, &bd) == EG_BAD_REQUEST && reason_has(ctx, "fault cell of a checked unit"), "a caller plane bound at fault_slot is refused BAD_REQUEST by name");
    eg_unit* bad_unit = NULL;
    check(load(ctx, "scat_badshape", 0x73, &bad_unit) == EG_BAD_REQUEST && reason_has(ctx, "fault_slot 4") && reason_has(ctx, "SHARED int64 LOOKUP of 2 cells"), "a fault_slot of the wrong shape is refused at load by name");
    check(load(ctx, "scat_badrole", 0x74, &bad_unit) == EG_BAD_REQUEST && reason_has(ctx, "fault_slot 2"), "a fault_slot naming a caller slot role is refused at load by name");
    check(load(ctx, "scat_badindex", 0x76, &bad_unit) == EG_BAD_REQUEST && reason_has(ctx, "fault_slot 5 is also its index map slot"), "a fault_slot that is also the unit's index map slot is refused at load by name");
    check(load(ctx, "scat_badslot", 0x75, &bad_unit) == EG_BAD_REQUEST && reason_has(ctx, "fault_slot 9 names no slot"), "a fault_slot that names no slot is refused at load by name");
    scat_free(ctx, &c);
    scat_free(ctx, &u);
    eg_unit_free(ctx, checked);
    eg_unit_free(ctx, plain);
}

/* y = a*y + b in place over RN samples (axpb with x = y), then sum y into s, then copy s into t:
 * recorded once and replayed N times must equal the same calls run directly N times, bitwise. */
static void check_recorded_list(eg_ctx* ctx, eg_unit* axpb, eg_unit* count1) {
    enum { N = 5, K = RN };
    static double y_rec[K], y_dir[K], k[K], limit[K], want_k[K];
    static unsigned char mask[K];
    double s_rec = 0, s_dir = 0, t_rec = 0, t_dir = 0;
    const double a = 0.5, b = 1.0;
    struct tensor ty_r, ty_d, ts_r, ts_d, tt_r, tt_d, tcnt[3];
    for (int i = 0; i < K; ++i) y_rec[i] = y_dir[i] = (double)(i % 29) * 0.37 - 3.0;
    eg_plane *pyr = wrap(ctx, &ty_r, y_rec, K, kDLFloat, 64), *pyd = wrap(ctx, &ty_d, y_dir, K, kDLFloat, 64);
    eg_plane *psr = wrap(ctx, &ts_r, &s_rec, 1, kDLFloat, 64), *psd = wrap(ctx, &ts_d, &s_dir, 1, kDLFloat, 64);
    eg_plane *ptr = wrap(ctx, &tt_r, &t_rec, 1, kDLFloat, 64), *ptd = wrap(ctx, &tt_d, &t_dir, 1, kDLFloat, 64);
    eg_plan *plr = NULL, *pld = NULL;
    int ok = pyr && pyd && psr && psd && ptr && ptd &&
             plan(ctx, axpb, EG_STRUCTURE_HOST_TEAM, K, 0, NULL, NULL, &plr) == EG_OK &&
             plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, K, 0, NULL, NULL, &pld) == EG_OK &&
             bind(ctx, plr, pyr, pyr, &a, &b) == EG_OK && bind(ctx, pld, pyd, pyd, &a, &b) == EG_OK;
    if (!ok) {
        check(0, "recorded list: planes and plans made");
        return;
    }

    /* the recorded list: launch, reduce into s, copy s into t, and a runner of the count unit */
    count_inputs(k, limit, mask);
    unsigned char mask0[K];
    memcpy(mask0, mask, sizeof(mask));
    int64_t want_launches = 0, want_finished = 0;
    count_oracle(limit, mask0, 1, 1000, want_k, &want_launches, &want_finished);
    eg_plan* cp = count_plan(ctx, count1, EG_STRUCTURE_HOST_TEAM, k, limit, mask, tcnt);
    eg_runner* rn = NULL;
    const struct eg_runner_desc rd = runner_desc(&cp, 1, 1000);
    ok = cp && eg_runner_new(ctx, &rd, &rn) == EG_OK;
    eg_graph* g = NULL;
    uint64_t tiles = 99;
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, plr, &tiles) == EG_OK && tiles == 0 &&
         reduce_do(ctx, pyr, psr, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_OK &&
         eg_copy(ctx, psr, ptr) == EG_OK && eg_run(ctx, rn, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    ok = ok && memcmp(y_rec, y_dir, sizeof(y_rec)) == 0 && s_rec == 0.0 && t_rec == 0.0 && k[1] == 0.0 &&
         limit[1] == (double)(1 + 37 % 50);
    check(ok, "while recording, eg_launch, eg_reduce, eg_copy and eg_run run nothing");
    struct eg_graph_description rund;
    memset(&rund, 0, sizeof(rund));
    rund.struct_size = sizeof(rund);
    check(ok && eg_graph_describe(ctx, g, &rund) == EG_OK && rund.n_nodes == 4 && rund.nodes[3].kind == EG_GNODE_RUN && rund.nodes[3].n_plans == 1 &&
              rund.nodes[3].unit != NULL && rund.nodes[0].launch == 0 && rund.nodes[0].n_plans == 0,
          "a RUN node reports its plan count and the first plan's unit name");
    /* the caller's references go: the graph keeps plan, runner and planes */
    ok = ok && eg_plan_free(ctx, plr) == EG_OK && eg_plan_free(ctx, cp) == EG_OK && eg_runner_free(ctx, rn) == EG_OK &&
         eg_plane_free(ctx, pyr) == EG_OK && ty_r.deleted == 0;
    for (int i = 0; ok && i < N; ++i) {
        ok = eg_graph_launch(ctx, g) == EG_OK;
        ok = ok && eg_launch(ctx, pld, NULL) == EG_OK &&
             reduce_do(ctx, pyd, psd, NULL, EG_REDUCE_SUM, EG_REDUCE_COMPENSATED, 0) == EG_OK && eg_copy(ctx, psd, ptd) == EG_OK;
        ok = ok && memcmp(y_rec, y_dir, sizeof(y_rec)) == 0 && memcmp(&s_rec, &s_dir, sizeof(double)) == 0 &&
             memcmp(&t_rec, &t_dir, sizeof(double)) == 0;
    }
    check(ok, "a recorded launch + reduce + copy replayed 5 times equals the same calls run directly 5 times, bitwise");
    eg_graph* gb = NULL;
    check(eg_record_begin(ctx) == EG_OK && bind(ctx, pld, pyd, pyd, &a, &b) == EG_BAD_REQUEST && reason_has(ctx, "eg_bind while recording") &&
              eg_record_end(ctx, NULL, &gb) == EG_OK && eg_graph_free(ctx, gb) == EG_OK && bind(ctx, pld, pyd, pyd, &a, &b) == EG_OK,
          "eg_bind between eg_record_begin and eg_record_end is refused BAD_REQUEST by name; after the end it binds again");
    /* each replay restarts the batch: the first reaches the closed-form count of a batch from its start (no sample pre-finished), each later
     * one runs the step once more over every sample */
    unsigned char none[K];
    double want_restart[K];
    int64_t restart_launches = 0, restart_finished = 0;
    memset(none, 0, sizeof(none));
    count_oracle(limit, none, 1, 1000, want_restart, &restart_launches, &restart_finished);
    int kok = 1;
    for (int i = 0; i < K; ++i) kok &= k[i] == want_restart[i] + (double)(N - 1);
    check(kok, "the recorded eg_run restarts at every replay: the closed-form count of a batch from its start, then one more step per later replay");
    ok = eg_graph_free(ctx, g) == EG_OK && ty_r.deleted == 1 && tcnt[0].deleted == 1 && tcnt[2].deleted == 1;
    check(ok, "eg_graph_free drops its plan, runner and plane references: the deleters run once");
    ok = eg_plan_free(ctx, pld) == EG_OK;
    eg_plane* rest[] = { pyd, psr, psd, ptr, ptd };
    for (int i = 0; i < 5; ++i) ok = ok && eg_plane_free(ctx, rest[i]) == EG_OK;
    check(ok, "recorded list leftovers freed");
}

/* An open recording and a live graph at eg_ctx_free are freed with the context. */
/* Two exports released together from two threads: the one that drops the count to zero frees the context. */
struct export_release {
    struct DLManagedTensorVersioned* export;
    int* go;
};

static void* release_export(void* arg) {
    struct export_release* r = arg;
    while (!__atomic_load_n(r->go, __ATOMIC_ACQUIRE))
        sched_yield();
    r->export->deleter(r->export);
    return NULL;
}

/* A wrapped tensor whose element count or byte size does not fit int64 is
 * refused (the oracle is the closed form 2^32 * 2^32 = 2^64 and 2^62 * 8 =
 * 2^65, both above INT64_MAX); the row allocates nothing it names. */
static void check_wrap_limits(eg_ctx* ctx)
{
    static double none[1];
    static const int64_t shapes[3][2]
        = { { (int64_t)1 << 32, (int64_t)1 << 32 }, { (int64_t)1 << 62, 1 },
              { (int64_t)1 << 32, 0 } };
    for (int i = 0; i < 3; ++i) {
        struct tensor t;
        tensor_init(&t, none, 1, 64);
        t.managed.dl_tensor.ndim  = 2;
        t.managed.dl_tensor.shape = (int64_t*)shapes[i];
        t.managed.dl_tensor.data  = i == 2 ? none : NULL;
        eg_plane* p               = NULL;
        const eg_status s         = eg_plane_wrap(ctx, &t.managed, &p);
        if (i < 2)
            check(s == EG_BAD_REQUEST && p == NULL
                    && reason_has(ctx, "the size overflows"),
                "eg_plane_wrap: an element count or byte size above int64 is "
                "refused BAD_REQUEST by name");
        else
            check(s == EG_OK && p != NULL && eg_plane_free(ctx, p) == EG_OK,
                "eg_plane_wrap: a zero extent beside a large one is a valid "
                "empty plane");
    }
}

static eg_unit* seg_group(eg_ctx* ctx, int dynamic);

/* Plan @p unit (samples64: an index set with a 64-bit map) over @p n samples on a host structure and run the four samples @p sample_of of its
 * map; 1 when each result is 2 * sample + 1 (the plane out holds one result per map entry, so no plane of n samples is made). */
static int run_samples64(eg_ctx* ctx, eg_unit* unit, int64_t n, const int64_t sample_of[4]) {
    static double out[4];
    static int64_t map[4];
    static uint32_t count = 4;
    struct tensor tout, tm, tc;
    memcpy(map, sample_of, sizeof(map));
    eg_plane *pout = wrap(ctx, &tout, out, 4, kDLFloat, 64), *pm = wrap(ctx, &tm, map, 4, kDLInt, 64), *pc = wrap(ctx, &tc, &count, 1, kDLUInt, 32);
    eg_plane* planes[3] = { pout, pm, pc };
    const int32_t slots[3] = { 0, 1, 2 };
    struct eg_bind_desc bd;
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 3;
    bd.plane_slots = slots;
    bd.planes = planes;
    eg_plan* p = NULL;
    int ok = unit && pout && pm && pc && plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, n, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK &&
             eg_launch(ctx, p, NULL) == EG_OK;
    for (int i = 0; ok && i < 4; ++i) ok = out[i] == 2.0 * (double)sample_of[i] + 1.0;
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, pout), eg_plane_free(ctx, pm), eg_plane_free(ctx, pc);
    return ok;
}

/* A plan counts what the structures it will use hold, by the facts of its unit: a unit with a 64-bit index map runs over more than
 * 2^31 - 1 samples; a 32-bit holder (index map, active map, segment permutation, a cell's position, the finished counter, the NSAMPLES
 * uniform) refuses a count above it by name, and accepts the count at it. The refusals come before any allocation. */
static void check_sample_limits(eg_ctx* ctx) {
    const int64_t wide_n = ((int64_t)1 << 31) + 8, most32 = INT32_MAX, most_u32 = UINT32_MAX;
    eg_unit *samples64 = NULL, *samples = NULL, *active = NULL, *finish = NULL, *vecs = NULL, *cellpos = NULL;
    check(load(ctx, "samples64", 0x93, &samples64) == EG_OK && load(ctx, "samples", 0x91, &samples) == EG_OK && load(ctx, "count1a", 0xE1, &active) == EG_OK &&
              load(ctx, "count1i", 0x81, &finish) == EG_OK && load(ctx, "vecs", 0x71, &vecs) == EG_OK && load(ctx, "cellpos", 0xF1, &cellpos) == EG_OK,
          "sample limits: eg_unit_load samples64, samples, count1a, count1i, vecs and cellpos");
    if (!samples64 || !samples || !active || !finish || !vecs || !cellpos) return;
    /* a 64-bit index map: a plan over 2^31 + 8 samples runs the four samples of its map, some past 2^31 - 1, each result 2 * sample + 1 */
    const int64_t sample_of[4] = { 3, ((int64_t)1 << 31) + 1, most32, wide_n - 1 };
    check(run_samples64(ctx, samples64, wide_n, sample_of),
          "eg_plan_new: a unit with a 64-bit index map plans 2^31 + 8 samples on a host structure and runs a four-entry map over samples past 2^31 - 1, each result 2 * sample + 1");
    eg_plan* p = NULL;
    /* the unit's own address type: a unit of 4-byte addresses counts at most 2^32 - 1 samples with no other holder, the same unit built
     * at 8 bytes plans past it and runs its map over samples past 2^32 - 1 */
    const int64_t past_u32 = most_u32 + 1;
    for (int si = 0; si < 2; ++si) {
        const eg_structure st = si ? EG_STRUCTURE_HOST_SERIAL : EG_STRUCTURE_HOST_TEAM;
        check(plan(ctx, samples64, st, past_u32, 0, NULL, NULL, &p) == EG_BAD_REQUEST && p == NULL && reason_has(ctx, "the most its 32-bit address counts"),
              "eg_plan_new: n_samples of 2^32 on a unit of 4-byte addresses with no sample-count slot and no 32-bit holder is refused BAD_REQUEST naming its 32-bit address");
    }
    check(plan(ctx, samples64, EG_STRUCTURE_HOST_TEAM, most_u32, 0, NULL, NULL, &p) == EG_OK && eg_plan_free(ctx, p) == EG_OK,
          "eg_plan_new: n_samples of 2^32 - 1 on a unit of 4-byte addresses is accepted");
    eg_unit* wide64 = NULL;
    const int64_t wide_sample_of[4] = { 3, past_u32 + 1, most_u32, past_u32 + 7 };
    check(load_from(ctx, wide_library(), "samples64", 0x93, &wide64) == EG_OK && run_samples64(ctx, wide64, past_u32 + 8, wide_sample_of),
          "eg_plan_new: the same unit built at 8-byte addresses plans 2^32 + 8 samples and runs a four-entry map over samples past 2^32 - 1, each result 2 * sample + 1");
    eg_unit_free(ctx, wide64);
    /* each narrow holder: refused above its limit by name on either host structure, accepted at it */
    const struct { eg_unit* unit; int64_t most; const char* holder; } narrow[5] = {
        { samples, most32, "32-bit index map" }, { active, most32, "32-bit active map" }, { cellpos, most32, "32-bit sample of a cell's position" },
        { finish, most_u32, "32-bit finished counter" }, { vecs, most_u32, "32-bit NSAMPLES uniform" } };
    for (int i = 0; i < 5; ++i)
        for (int si = 0; si < 2; ++si) {
            const eg_structure st = si ? EG_STRUCTURE_HOST_SERIAL : EG_STRUCTURE_HOST_TEAM;
            check(plan(ctx, narrow[i].unit, st, narrow[i].most + 1, 0, NULL, NULL, &p) == EG_BAD_REQUEST && p == NULL && reason_has(ctx, narrow[i].holder),
                  "eg_plan_new: n_samples one above a narrow holder's limit is refused BAD_REQUEST naming the holder");
            check(plan(ctx, narrow[i].unit, st, INT64_MAX, 0, NULL, NULL, &p) == EG_BAD_REQUEST && p == NULL && reason_has(ctx, narrow[i].holder),
                  "eg_plan_new: n_samples INT64_MAX is refused naming the same holder");
        }
    check(plan(ctx, samples, EG_STRUCTURE_HOST_TEAM, most32, 0, NULL, NULL, &p) == EG_OK && eg_plan_free(ctx, p) == EG_OK,
          "eg_plan_new: n_samples of 2^31 - 1 on a 32-bit index map is accepted");
    check(plan(ctx, vecs, EG_STRUCTURE_HOST_TEAM, most_u32, 0, NULL, NULL, &p) == EG_OK && eg_plan_free(ctx, p) == EG_OK,
          "eg_plan_new: n_samples of 2^32 - 1 on a unit with an NSAMPLES uniform is accepted");
    eg_unit* group = seg_group(ctx, 0);
    check(group != NULL && plan(ctx, group, EG_STRUCTURE_HOST_TEAM, most32 + 1, 0, NULL, NULL, &p) == EG_BAD_REQUEST && p == NULL &&
              reason_has(ctx, "32-bit segment permutation"),
          "eg_plan_new: n_samples above 2^31 - 1 on a segmented group is refused naming its 32-bit segment permutation");
    eg_unit_free(ctx, samples64), eg_unit_free(ctx, samples), eg_unit_free(ctx, active), eg_unit_free(ctx, finish), eg_unit_free(ctx, vecs),
        eg_unit_free(ctx, cellpos);
}

/* Every struct that crosses the door is of the door's own size: another size,
 * shorter or longer, input or output, is refused BAD_REQUEST naming the struct
 * and both sizes, and an output struct of another size is not written. */
static int refused_size(
    eg_ctx* ctx, const char* what, uint32_t given, size_t door)
{
    char text[160];
    snprintf(text, sizeof(text), "%s: size %u, this door's is %zu", what, given,
        door);
    return reason_has(ctx, text);
}

static void check_struct_sizes(eg_ctx* ctx, eg_unit* unit)
{
    const uint32_t sizes[2] = { (uint32_t)sizeof(struct eg_plan_desc) - 8u,
        (uint32_t)sizeof(struct eg_plan_desc) + 8u };
    int ok                  = 1;
    for (int i = 0; i < 2; ++i) {
        union {
            struct eg_plan_desc d;
            unsigned char bytes[sizeof(struct eg_plan_desc) + 8];
        } in;
        memset(&in, 0, sizeof(in));
        in.d.struct_size = sizes[i];
        in.d.unit        = unit;
        in.d.structure   = EG_STRUCTURE_HOST_SERIAL;
        in.d.n_samples   = 4;
        eg_plan* p       = NULL;
        ok = ok && eg_plan_new(ctx, &in.d, &p) == EG_BAD_REQUEST && p == NULL
            && refused_size(ctx, "eg_plan_desc", sizes[i], sizeof(in.d));
    }
    check(ok,
        "an INPUT struct shorter or longer than the door's is refused "
        "BAD_REQUEST naming the struct and both sizes");

    struct eg_ctx_info info;
    memset(&info, 0x5a, sizeof(info));
    info.struct_size = (uint32_t)sizeof(info) - 8u;
    ok               = eg_ctx_info(ctx, &info) == EG_BAD_REQUEST
        && refused_size(
            ctx, "eg_ctx_info", (uint32_t)sizeof(info) - 8u, sizeof(info))
        && info.struct_size == (uint32_t)sizeof(info) - 8u
        && info.abi_major == 0x5a5a5a5au;
    check(ok,
        "an OUTPUT struct of another size is refused BAD_REQUEST naming both "
        "sizes, and nothing of it is written");

    struct eg_runner_figures zero;
    memset(&zero, 0, sizeof(zero));
    check(eg_plan_entry_figures(ctx, NULL, NULL) == EG_BAD_REQUEST
            && eg_runner_figures(ctx, NULL, &zero) == EG_BAD_REQUEST,
        "an OUTPUT struct with a zero size and no handle is refused "
        "BAD_REQUEST");

    struct eg_device_props props;
    memset(&props, 0x5a, sizeof(props));
    props.struct_size = 2 * sizeof(uint32_t);
    const eg_status st = eg_device_props(ctx, 0, &props);
    check(st == EG_NOT_WRITTEN
            || (st == EG_BAD_REQUEST
                && refused_size(
                    ctx, "eg_device_props", 2 * sizeof(uint32_t), sizeof(props))
                && props.cc_major == 0x5a5a5a5a),
        "eg_device_props: a struct of another size is refused naming both "
        "sizes and left unwritten (a door without the "
        "device group answers NOT_WRITTEN first)");

    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = (uint32_t)sizeof(d) + 4u;
    ok            = eg_record_begin(ctx) == EG_OK
        && eg_graph_describe(ctx, NULL, &d) == EG_BAD_REQUEST
        && refused_size(
            ctx, "eg_graph_description", (uint32_t)sizeof(d) + 4u, sizeof(d));
    d.struct_size = sizeof(d);
    ok            = ok && eg_graph_describe(ctx, NULL, &d) == EG_OK
        && d.struct_size == sizeof(d) && eg_record_abort(ctx) == EG_OK;
    check(ok,
        "eg_graph_describe: a description of another size is refused naming "
        "both sizes; the door's own is answered");

    struct eg_library_info lib;
    memset(&lib, 0x5a, sizeof(lib));
    lib.struct_size = (uint32_t)sizeof(lib) - 8u;
    check(eg_library_info(&lib) == EG_BAD_REQUEST
            && lib.abi_major == 0x5a5a5a5au
            && lib.struct_size == (uint32_t)sizeof(lib) - 8u,
        "eg_library_info: a struct of another size is refused BAD_REQUEST (no "
        "context: the status alone) and not written");
}

/* @p bytes at the very end of a readable page whose next page is unreadable: a
 * read one byte past them faults. NULL when the pages cannot be mapped. */
static void* fenced_tail(size_t bytes)
{
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    char* base        = mmap(
        NULL, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED)
        return NULL;
    if (mprotect(base + page, page, PROT_NONE) != 0) {
        munmap(base, 2 * page);
        return NULL;
    }
    return base + page - bytes;
}

static void unfence(void* tail, size_t bytes)
{
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    munmap((char*)tail + bytes - page, 2 * page);
}

/* The size of every INPUT struct of another size than the door's, zero-filled:
 * each entry refuses it BAD_REQUEST naming the struct and both sizes, and makes
 * nothing. */
#define OTHER_SIZE(T) ((uint32_t)sizeof(struct T) - 8u)
#define SIZED_INPUT(T, var)                                                    \
    struct T var;                                                              \
    memset(&var, 0, sizeof(var));                                              \
    var.struct_size = OTHER_SIZE(T)
#define REFUSED_INPUT(T, call)                                                 \
    ((call) == EG_BAD_REQUEST                                                  \
        && refused_size(ctx, #T, OTHER_SIZE(T), sizeof(struct T)))

static void check_every_input_size(eg_ctx* ctx, eg_unit* unit)
{
    int ok = 1;
    {
        SIZED_INPUT(eg_unit_load_desc, d);
        eg_unit* u = NULL;
        ok = ok && REFUSED_INPUT(eg_unit_load_desc, eg_unit_load(ctx, &d, &u))
            && u == NULL;
    }
    {
        SIZED_INPUT(eg_unit_ref, ref);
        ref.name = "axpb";
        struct eg_unit_load_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d), d.path = library_path, d.unit = &ref;
        eg_unit* u = NULL;
        ok = ok && eg_unit_load(ctx, &d, &u) == EG_BAD_REQUEST && u == NULL
            && refused_size(ctx, "eg_unit_load_desc.unit",
                OTHER_SIZE(eg_unit_ref), sizeof(struct eg_unit_ref));
    }
    {
        SIZED_INPUT(eg_plane_desc, d);
        eg_plane* made = NULL;
        ok = ok && REFUSED_INPUT(eg_plane_desc, eg_plane_new(ctx, &d, &made))
            && made == NULL;
    }
    eg_plan* p = NULL;
    ok         = ok
        && plan(ctx, unit, EG_STRUCTURE_HOST_SERIAL, 4, 0, NULL, NULL, &p)
            == EG_OK;
    {
        SIZED_INPUT(eg_bind_desc, d);
        ok = ok && REFUSED_INPUT(eg_bind_desc, eg_bind(ctx, p, &d));
    }
    {
        SIZED_INPUT(eg_runner_desc, d);
        eg_runner* r = NULL;
        ok = ok && REFUSED_INPUT(eg_runner_desc, eg_runner_new(ctx, &d, &r))
            && r == NULL;
    }
    {
        SIZED_INPUT(eg_reduce_desc, d);
        ok = ok && REFUSED_INPUT(eg_reduce_desc, eg_reduce(ctx, &d));
    }
    {
        SIZED_INPUT(eg_scan_desc, d);
        ok = ok && REFUSED_INPUT(eg_scan_desc, eg_scan(ctx, &d));
    }
    {
        SIZED_INPUT(eg_compact_desc, d);
        ok = ok && REFUSED_INPUT(eg_compact_desc, eg_compact(ctx, &d));
    }
    {
        SIZED_INPUT(eg_order_desc, d);
        ok = ok && REFUSED_INPUT(eg_order_desc, eg_order_by_key(ctx, &d));
    }
    {
        SIZED_INPUT(eg_reorder_desc, d);
        ok = ok && REFUSED_INPUT(eg_reorder_desc, eg_reorder(ctx, &d));
    }
    {
        SIZED_INPUT(eg_fft_desc, d);
        eg_fft* f = NULL;
        ok        = ok && REFUSED_INPUT(eg_fft_desc, eg_fft_new(ctx, &d, &f))
            && f == NULL;
    }
    {
        SIZED_INPUT(eg_gemm_desc, d);
        eg_gemm* g = NULL;
        ok         = ok && REFUSED_INPUT(eg_gemm_desc, eg_gemm_new(ctx, &d, &g))
            && g == NULL;
    }
    {
        SIZED_INPUT(eg_host_node_desc, d);
        eg_host_node* h = NULL;
        ok              = ok
            && REFUSED_INPUT(eg_host_node_desc, eg_host_node_new(ctx, &d, &h))
            && h == NULL;
    }
    {
        SIZED_INPUT(eg_cond_desc, d);
        ok = ok && eg_record_begin(ctx) == EG_OK
            && REFUSED_INPUT(eg_cond_desc, eg_record_cond_begin(ctx, &d))
            && eg_record_abort(ctx) == EG_OK;
    }
    {
        SIZED_INPUT(eg_record_end_desc, d);
        eg_graph* g = NULL;
        ok          = ok && eg_record_begin(ctx) == EG_OK
            && REFUSED_INPUT(eg_record_end_desc, eg_record_end(ctx, &d, &g))
            && g == NULL && eg_record_abort(ctx) == EG_OK;
    }
    check(ok,
        "every INPUT struct of another size is refused BAD_REQUEST naming the "
        "struct and both sizes, and makes "
        "nothing");

    /* the OUTPUT structs a plan and a runner answer: another size refused,
     * nothing written */
    struct eg_entry_figures ef;
    memset(&ef, 0x5a, sizeof(ef));
    ef.struct_size = OTHER_SIZE(eg_entry_figures);
    ok             = eg_plan_entry_figures(ctx, p, &ef) == EG_BAD_REQUEST
        && refused_size(
            ctx, "eg_entry_figures", OTHER_SIZE(eg_entry_figures), sizeof(ef))
        && ef.struct_size == OTHER_SIZE(eg_entry_figures)
        && ((const unsigned char*)&ef)[sizeof(ef) - 1] == 0x5a;
    struct eg_plan_counters pc;
    memset(&pc, 0x5a, sizeof(pc));
    pc.struct_size = OTHER_SIZE(eg_plan_counters);
    int32_t n_mix  = 0;
    ok = ok && eg_plan_counters(ctx, p, &pc, NULL, 0, &n_mix) == EG_BAD_REQUEST
        && refused_size(
            ctx, "eg_plan_counters", OTHER_SIZE(eg_plan_counters), sizeof(pc))
        && ((const unsigned char*)&pc)[sizeof(pc) - 1] == 0x5a;
    check(ok,
        "eg_plan_entry_figures and eg_plan_counters: an OUTPUT struct of "
        "another size is refused naming both "
        "sizes and nothing of it is written");

    /* a non-zero reserved member of an INPUT struct of the door's size is
     * refused naming it */
#define RESERVED_SET(T, var, member)                                           \
    struct T var;                                                              \
    memset(&var, 0, sizeof(var));                                              \
    var.struct_size = sizeof(var);                                             \
    var.member      = 1
#define REFUSED_RESERVED(call, name)                                           \
    ((call) == EG_BAD_REQUEST && reason_has(ctx, name ": not 0"))
    ok = 1;
    {
        RESERVED_SET(eg_unit_load_desc, d, reserved0);
        eg_unit* u = NULL;
        ok         = ok
            && REFUSED_RESERVED(
                eg_unit_load(ctx, &d, &u), "eg_unit_load_desc.reserved0")
            && u == NULL;
    }
    {
        RESERVED_SET(eg_unit_ref, ref, reserved0);
        ref.name = "axpb";
        struct eg_unit_load_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d), d.path = library_path, d.unit = &ref;
        eg_unit* u = NULL;
        ok         = ok
            && REFUSED_RESERVED(
                eg_unit_load(ctx, &d, &u), "eg_unit_load_desc.unit.reserved0")
            && u == NULL;
    }
    {
        RESERVED_SET(eg_plane_desc, d, reserved0);
        eg_plane* made = NULL;
        ok             = ok
            && REFUSED_RESERVED(
                eg_plane_new(ctx, &d, &made), "eg_plane_desc.reserved0")
            && made == NULL;
    }
    {
        RESERVED_SET(eg_runner_desc, d, reserved0);
        eg_runner* rr = NULL;
        ok            = ok
            && REFUSED_RESERVED(
                eg_runner_new(ctx, &d, &rr), "eg_runner_desc.reserved0")
            && rr == NULL;
    }
    {
        RESERVED_SET(eg_runner_desc, d, reserved1);
        eg_runner* rr = NULL;
        ok            = ok
            && REFUSED_RESERVED(
                eg_runner_new(ctx, &d, &rr), "eg_runner_desc.reserved1")
            && rr == NULL;
    }
    {
        RESERVED_SET(eg_scan_desc, d, reserved0);
        ok = ok && REFUSED_RESERVED(eg_scan(ctx, &d), "eg_scan_desc.reserved0");
    }
    {
        RESERVED_SET(eg_reorder_desc, d, reserved0);
        ok = ok
            && REFUSED_RESERVED(
                eg_reorder(ctx, &d), "eg_reorder_desc.reserved0");
    }
    {
        RESERVED_SET(eg_fft_desc, d, reserved0);
        eg_fft* f = NULL;
        ok        = ok
            && REFUSED_RESERVED(
                eg_fft_new(ctx, &d, &f), "eg_fft_desc.reserved0")
            && f == NULL;
    }
    {
        RESERVED_SET(eg_gemm_desc, d, reserved0);
        eg_gemm* g = NULL;
        ok         = ok
            && REFUSED_RESERVED(
                eg_gemm_new(ctx, &d, &g), "eg_gemm_desc.reserved0")
            && g == NULL;
    }
    {
        RESERVED_SET(eg_record_end_desc, d, reserved0);
        eg_graph* g = NULL;
        ok          = ok && eg_record_begin(ctx) == EG_OK
            && REFUSED_RESERVED(
                eg_record_end(ctx, &d, &g), "eg_record_end_desc.reserved0")
            && g == NULL && eg_record_abort(ctx) == EG_OK;
    }
    {
        RESERVED_SET(eg_record_end_desc, d, reserved1);
        eg_graph* g = NULL;
        ok          = ok && eg_record_begin(ctx) == EG_OK
            && REFUSED_RESERVED(
                eg_record_end(ctx, &d, &g), "eg_record_end_desc.reserved1")
            && g == NULL && eg_record_abort(ctx) == EG_OK;
    }
    check(ok,
        "a non-zero reserved member of an INPUT struct is refused BAD_REQUEST "
        "naming the member");
#undef RESERVED_SET
#undef REFUSED_RESERVED

    /* element 0 of the vjp array of another size, element 1 past readable
     * memory: refused before element 1 is read */
    struct eg_node_vjp* fenced = fenced_tail(sizeof(struct eg_node_vjp));
    ok                         = fenced != NULL;
    if (fenced) {
        fenced->struct_size = (uint32_t)sizeof(struct eg_node_vjp) + 8u;
        struct eg_record_end_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d), d.flags = EG_RECORD_DIFF, d.n_vjps = 2,
        d.vjps      = fenced;
        eg_graph* g = NULL;
        ok          = eg_record_begin(ctx) == EG_OK
            && eg_record_end(ctx, &d, &g) == EG_BAD_REQUEST && g == NULL
            && refused_size(ctx, "eg_node_vjp[0]",
                (uint32_t)sizeof(struct eg_node_vjp) + 8u,
                sizeof(struct eg_node_vjp))
            && eg_record_abort(ctx) == EG_OK;
        unfence(fenced, sizeof(struct eg_node_vjp));
    }
    check(ok,
        "eg_record_end: a vjp array whose element 0 has another size is "
        "refused naming it before element 1 is "
        "read");
    eg_plan_free(ctx, p);
}
#undef SIZED_INPUT
#undef REFUSED_INPUT
#undef OTHER_SIZE

/* eg_ctx_free with exports outstanding closes the context; the last export's release frees it. The oracle of "freed" is the
 * wrapped tensors' own deleter, which runs only in the context's teardown, and valgrind's leak check over this whole test. */
static void check_free_with_exports(void) {
    double a = 1.0, b = 2.0;
    struct tensor ta, tb;
    struct DLManagedTensorVersioned *ea = NULL, *eb = NULL;
    eg_ctx* ctx = make_ctx();
    eg_plane* pa = ctx ? wrap(ctx, &ta, &a, 1, kDLFloat, 64) : NULL;
    int ok = pa != NULL && eg_plane_dlpack(ctx, pa, &ea) == EG_OK && eg_plane_free(ctx, pa) == EG_OK && eg_ctx_free(ctx) == EG_OK;
    struct eg_plane_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    eg_plane* q = NULL;
    ok = ok && eg_plane_new(ctx, &d, &q) == EG_BAD_REQUEST && q == NULL && reason_has(ctx, "the context is closed") &&
         eg_ctx_free(ctx) == EG_BAD_REQUEST && ta.deleted == 0 && ((double*)ea->dl_tensor.data)[0] == 1.0;
    if (ea != NULL) ea->deleter(ea);
    check(ok && ta.deleted == 1, "eg_ctx_free with an export outstanding returns OK, a later call is refused by reason (closed), and the consumer's release frees the context");

    ctx = make_ctx();
    eg_plane* pa2 = ctx ? wrap(ctx, &ta, &a, 1, kDLFloat, 64) : NULL;
    eg_plane* pb = ctx ? wrap(ctx, &tb, &b, 1, kDLFloat, 64) : NULL;
    ok = pa2 != NULL && pb != NULL && eg_plane_dlpack(ctx, pa2, &ea) == EG_OK && eg_plane_dlpack(ctx, pb, &eb) == EG_OK &&
         eg_ctx_free(ctx) == EG_OK;
    int go                   = 0;
    struct export_release ra = { ea, &go }, rb = { eb, &go };
    pthread_t ths[2];
    ok = ok && start_thread(&ths[0], release_export, &ra) == 0
        && start_thread(&ths[1], release_export, &rb) == 0;
    __atomic_store_n(&go, 1, __ATOMIC_RELEASE);
    if (ok) {
        pthread_join(ths[0], NULL);
        pthread_join(ths[1], NULL);
    }
    check(ok && ta.deleted == 1 && tb.deleted == 1, "two exports released on two threads after eg_ctx_free: one teardown, every tensor released once");

    ctx = make_ctx();
    pa = ctx ? wrap(ctx, &ta, &a, 1, kDLFloat, 64) : NULL;
    ok = pa != NULL && eg_plane_dlpack(ctx, pa, &ea) == EG_OK;
    if (ok) ea->deleter(ea);
    ok = ok && eg_ctx_free(ctx) == EG_OK && ta.deleted == 1;
    check(ok, "eg_ctx_free with every export already released frees at once, as without exports");
}

/* ---- caller code runs outside the context's lock -------------------------- */

/* A lock of the caller's, taken by its deleters and releases and held by a thread that calls the door. */
static pthread_mutex_t callers_lock = PTHREAD_MUTEX_INITIALIZER;

static void delete_under_callers_lock(struct DLManagedTensorVersioned* self) {
    pthread_mutex_lock(&callers_lock);
    ((struct tensor*)self->manager_ctx)->deleted += 1;
    pthread_mutex_unlock(&callers_lock);
}

static void release_under_callers_lock(void* user) {
    pthread_mutex_lock(&callers_lock);
    ++((struct host_log*)user)->released;
    pthread_mutex_unlock(&callers_lock);
}

/* The hand-over between the two threads: the main thread opens round r by storing turn = r, and the caller thread answers
 * each round with one door call under its lock, then stores done = r. Each round thus has one call of the caller thread,
 * made while the main thread is inside its own door calls, and neither thread can keep the lock from the other. */
struct lock_order {
    eg_ctx* ctx;
    int turn;
    int done;
    int stop;
    int failed;
};

/* A caller thread that keeps its own lock across every door call, as a Python thread keeps the interpreter lock. */
static void* call_door_holding_callers_lock(void* arg) {
    struct lock_order* s = arg;
    int answered = 0;
    for (;;) {
        int turn;
        while ((turn = __atomic_load_n(&s->turn, __ATOMIC_ACQUIRE)) == answered && !__atomic_load_n(&s->stop, __ATOMIC_ACQUIRE))
            sched_yield();
        if (turn == answered) return NULL;
        struct eg_ctx_info info;
        memset(&info, 0, sizeof(info));
        info.struct_size = sizeof(info);
        pthread_mutex_lock(&callers_lock);
        if (eg_ctx_info(s->ctx, &info) != EG_OK)
            __atomic_store_n(&s->failed, 1, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&callers_lock);
        answered = turn;
        __atomic_store_n(&s->done, turn, __ATOMIC_RELEASE);
    }
}

/* The deleter of a plane and the release of a host node take a lock that another thread holds while it waits for the context:
 * were they run under the context's lock, each side would wait for the other. A deadlock ends the run by the alarm. */
static void check_callers_code_runs_outside_the_lock(void) {
    enum { ROUNDS = 20000 };
    static double v = 1.0;
    struct tensor t;
    struct host_log log = { 0 };
    struct lock_order order = { make_ctx(), 0, 0, 0, 0 };
    pthread_t thread;
    int ok = order.ctx != NULL
        && start_thread(&thread, call_door_holding_callers_lock, &order) == 0;
    const int started = ok;
    alarm(60);
    for (int i = 0; ok && i < ROUNDS; ++i) {
        __atomic_store_n(&order.turn, i + 1, __ATOMIC_RELEASE);
        eg_plane* plane = wrap(order.ctx, &t, &v, 1, kDLFloat, 64);
        struct eg_host_node_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.name = "released";
        d.fn = host_shift;
        d.user = &log;
        d.release = release_under_callers_lock;
        eg_host_node* node = NULL;
        t.managed.deleter = delete_under_callers_lock;
        ok = plane != NULL && eg_host_node_new(order.ctx, &d, &node) == EG_OK && eg_plane_free(order.ctx, plane) == EG_OK && t.deleted == 1 &&
             eg_host_node_free(order.ctx, node) == EG_OK && log.released == i + 1;
        while (__atomic_load_n(&order.done, __ATOMIC_ACQUIRE) != i + 1)
            sched_yield();
    }
    alarm(0);
    __atomic_store_n(&order.stop, 1, __ATOMIC_RELEASE);
    if (started) pthread_join(thread, NULL);
    check(ok && !order.failed && eg_ctx_free(order.ctx) == EG_OK,
          "a plane's deleter and a host node's release take a lock another thread holds across its door calls: neither waits under the context's lock");
}

static void check_free_with_graph(void) {
    eg_ctx* ctx = make_ctx();
    double v = 1.0, w = 0.0;
    struct tensor tv, tw;
    eg_plane* pv = ctx ? wrap(ctx, &tv, &v, 1, kDLFloat, 64) : NULL;
    eg_plane* pw = ctx ? wrap(ctx, &tw, &w, 1, kDLFloat, 64) : NULL;
    eg_graph* g = NULL;
    int ok = pv && pw && eg_record_begin(ctx) == EG_OK && eg_copy(ctx, pv, pw) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK &&
             eg_record_begin(ctx) == EG_OK && eg_copy(ctx, pw, pv) == EG_OK;
    ok = ok && eg_ctx_free(ctx) == EG_OK && tv.deleted == 1 && tw.deleted == 1;
    check(ok, "eg_ctx_free with a live graph and an open recording runs each plane's deleter once");
}

/* ---- the active set: compaction and reorder ------------------------------- */

struct sim_out {
    int64_t iters, compactions, reorders, finished;
};

/* The old host rule on a plain model of the batch (a launch lowers `left` by one for a live slot; a
 * sample is done when it reaches 0): `every` steps per iteration, a compaction when the finished count
 * moved, the reorder when the last compaction found live < theta * 32 * live32 and live < span >= 4096. */
static void sim_active(const double* limit, const unsigned char* mask0, int steps, int64_t every, double theta,
                       int64_t max_steps, struct sim_out* o) {
    static int64_t left[RN], left2[RN];
    static unsigned char done[RN], done2[RN];
    static int32_t map[RN];
    int64_t finished = 0, count = RN, span = RN, at_last = 0;
    int fire = 0;
    const int64_t lpc = every / steps, cap = (max_steps + every - 1) / every;
    for (int64_t i = 0; i < RN; ++i) {
        done[i] = mask0[i];
        left[i] = mask0[i] ? 0 : ((int64_t)limit[i] + steps - 1) / steps;
        finished += mask0[i];
        map[i] = (int32_t)i;
    }
    memset(o, 0, sizeof(*o));
    while (o->iters < cap && finished != RN) {
        for (int64_t l = 0; l < lpc && count > 0 && finished != RN; ++l)
            for (int64_t t = 0; t < count; ++t) {
                const int64_t s = map[t];
                if (!done[s] && --left[s] == 0) done[s] = 1, ++finished;
            }
        if (finished != at_last) {
            int64_t k = 0, live32 = 0;
            for (int64_t i = 0; i < RN; ++i)
                if (!done[i]) map[k++] = (int32_t)i;
            for (int64_t g = 0; g < RN; g += 32) {
                int any = 0;
                for (int64_t i = g; i < g + 32 && i < RN; ++i) any |= !done[i];
                live32 += any;
            }
            count = k;
            ++o->compactions;
            at_last = finished;
            fire = theta > 0 && RN >= 4096 && (double)k < theta * 32.0 * (double)live32 && k < span && span >= 4096;
        }
        if (fire) { /* live slots of [0, span) to the front, stable */
            int64_t live = 0, a = 0, b;
            for (int64_t i = 0; i < span; ++i) live += !done[i];
            b = live;
            for (int64_t i = 0; i < span; ++i) {
                const int64_t d = done[i] ? b++ : a++;
                left2[d] = left[i];
                done2[d] = done[i];
            }
            for (int64_t i = 0; i < span; ++i) left[i] = left2[i], done[i] = done2[i];
            for (int64_t i = 0; i < live; ++i) map[i] = (int32_t)i;
            count = span = live;
            fire = 0;
            ++o->reorders;
        }
        ++o->iters;
    }
    o->finished = finished;
}

static int64_t sim_reorders_seen = 0;

/* One run of an active unit: planes, report and counters against the model; `every` 0 is the default. */
static void run_active_case(eg_ctx* ctx, eg_unit* unit, int64_t steps, eg_structure structure, int32_t threads,
                            int64_t every, double theta, int64_t max_steps) {
    static double k[RN], limit[RN], limit0[RN], want_k[RN];
    static unsigned char mask[RN], mask0[RN];
    struct tensor t[3];
    char what[200];
    count_inputs(k, limit, mask);
    memcpy(limit0, limit, sizeof(limit));
    memcpy(mask0, mask, RN);
    const int64_t eff = every ? every : steps * ((16 + steps - 1) / steps);
    struct sim_out sim;
    sim_active(limit, mask0, (int)steps, eff, theta, max_steps, &sim);
    int64_t launches = 0, finished = 0;
    count_oracle(limit, mask0, steps, sim.iters * eff, want_k, &launches, &finished);
    eg_host_threads(ctx, threads);
    eg_plan* p = count_plan(ctx, unit, structure, k, limit, mask, t);
    eg_runner* r = NULL;
    struct eg_runner_desc d = runner_desc(&p, 1, max_steps);
    d.every = every;
    if (theta > 0) d.flags = EG_RUN_REORDER, d.reorder_theta = theta;
    eg_status s = p ? eg_runner_new(ctx, &d, &r) : EG_FAULT;
    if (s == EG_OK) s = eg_plan_free(ctx, p);
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    if (s == EG_OK) s = eg_run(ctx, r, &rep);
    int planes_ok = 1;
    for (int64_t i = 0; i < RN; ++i)
        planes_ok &= memcmp(&k[i], &want_k[i], sizeof(double)) == 0 && memcmp(&limit[i], &limit0[i], sizeof(double)) == 0 &&
                     (mask[i] != 0) == (mask0[i] || want_k[i] >= limit[i]);
    snprintf(what, sizeof(what), "active K=%lld %s threads=%d every=%lld theta=%.2f max_steps=%lld: %lld iterations, %lld "
             "compactions, %lld reorders as the model; k, limit, mask in sample order", (long long)steps,
             structure == EG_STRUCTURE_HOST_SERIAL ? "SERIAL" : "TEAM", threads, (long long)every, theta,
             (long long)max_steps, (long long)sim.iters, (long long)sim.compactions, (long long)sim.reorders);
    check(s == EG_OK && planes_ok && rep.mode == EG_MODE_HOST && rep.n == RN && rep.finished == sim.finished &&
              rep.launches == sim.iters && rep.steps == sim.iters * eff && rep.mapped == sim.iters * RN &&
              rep.compactions == sim.compactions && rep.reorders == sim.reorders &&
              rep.flags == (sim.finished == RN ? EG_REPORT_DONE : 0u),
          what);
    sim_reorders_seen += sim.reorders;
    if (s == EG_OK && sim.finished == RN) {
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        check(eg_run(ctx, r, &rep) == EG_OK && rep.launches == 0 && rep.compactions == 0 && rep.finished == RN,
              "a second eg_run of a finished active batch launches nothing");
    }
    check(eg_runner_free(ctx, r) == EG_OK && t[0].deleted == 1, "active runner freed: the planes' deleters run once");
}

/* One run of the active unit @p unit over fresh planes with the compaction cadence @p every and reorder threshold @p theta (0: no reorder);
 * the planes it leaves are copied to @p k and @p mask. */
static int active_planes_after_run(eg_ctx* ctx, eg_unit* unit, int64_t every, double theta, double* k, unsigned char* mask) {
    static double limit[RN];
    struct tensor t[3];
    count_inputs(k, limit, mask);
    eg_plan* p = count_plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t);
    eg_runner* r = NULL;
    struct eg_runner_desc d = runner_desc(&p, 1, 1000);
    d.every = every;
    if (theta > 0) d.flags = EG_RUN_REORDER, d.reorder_theta = theta;
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    const int ok = p && eg_runner_new(ctx, &d, &r) == EG_OK && eg_plan_free(ctx, p) == EG_OK && eg_run(ctx, r, &rep) == EG_OK && rep.compactions + rep.reorders >= 0;
    if (r) eg_runner_free(ctx, r);
    return ok ? (int)(rep.compactions + rep.reorders) : -1;
}

/* After a run every plane is in sample order, whatever compaction or reordering ran: a run that compacts and reorders leaves the planes a run
 * with a cadence too long to compact again (one compaction, no reorder) leaves. */
static void check_planes_in_sample_order(eg_ctx* ctx, eg_unit* unit) {
    static double k_on[RN], k_off[RN];
    static unsigned char mask_on[RN], mask_off[RN];
    const int moved = active_planes_after_run(ctx, unit, 4, 0.5, k_on, mask_on);
    const int idle = active_planes_after_run(ctx, unit, 100000, 0.0, k_off, mask_off);
    check(moved > idle && idle >= 0 && memcmp(k_on, k_off, sizeof(k_on)) == 0 && memcmp(mask_on, mask_off, RN) == 0,
          "a run that compacts and reorders (every 4, theta 0.5) leaves every plane in sample order: k and the mask equal, bitwise, those of a run that compacts once and never reorders");
}

static void check_active_set(eg_ctx* ctx) {
    eg_unit *a1 = NULL, *a3 = NULL, *c1 = NULL;
    check(load(ctx, "count1a", 0xE1, &a1) == EG_OK && load(ctx, "count3a", 0xE3, &a3) == EG_OK &&
              load(ctx, "count1", 0xD1, &c1) == EG_OK,
          "eg_unit_load count1a and count3a (an active map and count, LOOKUP slots 4 and 5)");
    if (a1 == NULL || a3 == NULL || c1 == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int32_t threads[2] = { 1, 3 };
    const int64_t every1[3] = { 0, 4, 40 }, every3[3] = { 0, 6, 48 };
    const double thetas[3] = { 0.0, 0.5, 0.75 };
    for (int si = 0; si < 2; ++si)
        for (int ti = 0; ti < 2; ++ti)
            for (int ei = 0; ei < 3; ++ei)
                for (int hi = 0; hi < 3; ++hi) {
                    run_active_case(ctx, a1, 1, structures[si], threads[ti], every1[ei], thetas[hi], 1000);
                    run_active_case(ctx, a3, 3, structures[si], threads[ti], every3[ei], thetas[hi], 1000);
                }
    check_planes_in_sample_order(ctx, a1);
    run_active_case(ctx, a1, 1, EG_STRUCTURE_HOST_TEAM, 3, 4, 0.5, 20);
    run_active_case(ctx, a3, 3, EG_STRUCTURE_HOST_SERIAL, 1, 6, 0.0, 20);
    check(sim_reorders_seen > 0, "the reorder fired in the runs above (the model counted at least one)");

    /* refusals */
    static double k[RN], limit[RN], x[RN];
    static unsigned char mask[RN];
    struct tensor t[3], tx, t2[3];
    count_inputs(k, limit, mask);
    eg_plan* pa = count_plan(ctx, a1, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t);
    eg_plan* pa3 = count_plan(ctx, a3, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t2);
    eg_plan* pc = count_plan(ctx, c1, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t2);
    const struct { uint32_t flags; int64_t every; double theta; int use3; const char* reason; } bad[] = {
        { 0, 3, 0, 0, "below 4 steps" },
        { 0, -4, 0, 0, "< 0" },
        { 0, 7, 0, 1, "whole number of launches" },
        { EG_RUN_REORDER, 0, 0.1, 0, "is outside [" },
        { EG_RUN_REORDER, 0, 0.9, 0, "is outside [" },
    };
    int all = pa && pa3 && pc;
    for (size_t i = 0; all && i < sizeof(bad) / sizeof(bad[0]); ++i) {
        eg_plan* use = bad[i].use3 ? pa3 : pa;
        eg_runner* r = NULL;
        struct eg_runner_desc d = runner_desc(&use, 1, 100);
        d.every = bad[i].every;
        d.flags = bad[i].flags;
        d.reorder_theta = bad[i].theta;
        const int ok1 = eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && r == NULL && reason_has(ctx, bad[i].reason);
        if (!ok1) printf("      refusal %zu ('%s') did not hold\n", i, bad[i].reason);
        all &= ok1;
    }
    check(all, "eg_runner_new refuses every below 4 steps, negative or not a whole number of launches, and a "
               "theta outside [0.25, 0.75], each BAD_REQUEST by name");
    eg_unit* ax = NULL;
    eg_plan* pax = NULL;
    check(load(ctx, "axpb", 0xA1, &ax) == EG_OK && plan(ctx, ax, EG_STRUCTURE_HOST_TEAM, RN, 0, NULL, NULL, &pax) == EG_OK,
          "an axpb plan for the mixed step");
    eg_plan* mixed[2] = { pa, pax };
    eg_runner *r1 = NULL, *r2 = NULL;
    struct eg_runner_desc d = runner_desc(mixed, 2, 100);
    check(eg_runner_new(ctx, &d, &r1) == EG_BAD_REQUEST && reason_has(ctx, "all read an active set or none"),
          "plans that do and do not read an active set in one step refused BAD_REQUEST");
    d = runner_desc(&pc, 1, 100);
    d.flags = EG_RUN_REORDER;
    d.reorder_theta = 0.5;
    check(eg_runner_new(ctx, &d, &r1) == EG_BAD_REQUEST && reason_has(ctx, "active set"),
          "EG_RUN_REORDER over a unit with no active set refused BAD_REQUEST");
    d = runner_desc(&pa, 1, 100);
    eg_status s1 = eg_runner_new(ctx, &d, &r1);
    check(s1 == EG_OK && eg_runner_new(ctx, &d, &r2) == EG_BAD_REQUEST && reason_has(ctx, "another runner"),
          "a plan already reading one runner's active set refused by a second runner BAD_REQUEST");
    tensor_init(&tx, x, RN, 64);
    eg_plane *px = NULL;
    const int32_t map_slot = 4;
    struct eg_bind_desc bd;
    eg_plane_wrap(ctx, &tx.managed, &px);
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 1;
    bd.plane_slots = &map_slot;
    bd.planes = &px;
    check(eg_bind(ctx, pa, &bd) == EG_BAD_REQUEST && reason_has(ctx, "active set"),
          "binding the active map refused BAD_REQUEST");
    check(eg_launch(ctx, pa3, NULL) == EG_BAD_REQUEST && reason_has(ctx, "unbound"),
          "launching a plan that reads an active set without a runner refused BAD_REQUEST (its map is unbound)");
    all = eg_runner_free(ctx, r1) == EG_OK && eg_plan_free(ctx, pa) == EG_OK && eg_plan_free(ctx, pa3) == EG_OK &&
          eg_plan_free(ctx, pc) == EG_OK && eg_plan_free(ctx, pax) == EG_OK && eg_unit_free(ctx, ax) == EG_OK &&
          eg_plane_free(ctx, px) == EG_OK && eg_unit_free(ctx, a1) == EG_OK &&
          eg_unit_free(ctx, a3) == EG_OK && eg_unit_free(ctx, c1) == EG_OK;
    check(all, "active runner, plans, planes and units freed");
    eg_host_threads(ctx, 1);
}

/* ---- steps AUTO ------------------------------------------------------------ */

/* band_k as its doc states it: the power of two nearest sqrt(2R / h), h = newly / (live * k), in [lo, hi]. */
static int64_t model_band_k(double rate, int64_t newly, int64_t live, int64_t k, int64_t hi, int64_t lo) {
    if (newly <= 0) return hi;
    const double e2 = 2.0 * rate * (double)live * (double)k / (double)newly;
    int64_t p = 1;
    while (p < (1LL << 30) && e2 >= 2.0 * (double)p * (double)p) p *= 2;
    return p < lo ? lo : p > hi ? hi : p;
}

struct auto_out {
    int64_t iters, steps, mapped, compactions, finished, last_word;
    int64_t bins[EG_K_BINS];          /* launches by the steps each took */
    int64_t k, fin_at, go;            /* the band's cells after the last launch */
};

/* The old pacing (first launch 16 steps, then the band, the last cut to the steps left; with an active set a
 * compaction after each launch in which the finished count moved) on the plain per-slot model. */
static void model_auto(const double* limit, const unsigned char* mask0, int64_t max_steps, int active, struct auto_out* o) {
    static int64_t left[RN];
    static unsigned char done[RN];
    static int32_t map[RN];
    int64_t finished = 0, count = RN, at_last = 0, k = 16, fin_at, word = max_steps < 16 ? max_steps : 16, steps_done = 0;
    for (int64_t i = 0; i < RN; ++i) {
        done[i] = mask0[i];
        left[i] = mask0[i] ? 0 : (int64_t)limit[i]; /* steps still needed */
        finished += mask0[i];
        map[i] = (int32_t)i;
    }
    fin_at = finished;
    memset(o, 0, sizeof(*o));
    int go = finished != RN && max_steps > 0;
    const int64_t cap_iters = (max_steps + 7) / 8 + 1;
    while (o->iters < cap_iters && go) {
        const int64_t live = active ? (count < RN ? count : RN) : RN;
        for (int64_t t = 0; t < live; ++t) {
            const int64_t s = active ? map[t] : t;
            for (int64_t w = 0; w < word && !done[s]; ++w)
                if (--left[s] == 0) done[s] = 1, ++finished;
        }
        if (active && finished != at_last) {
            int64_t c = 0;
            for (int64_t i = 0; i < RN; ++i)
                if (!done[i]) map[c++] = (int32_t)i;
            count = c;
            ++o->compactions;
            at_last = finished;
        }
        ++o->bins[k_bin(word)];
        steps_done += word;
        o->mapped += RN - fin_at;
        const int64_t next = model_band_k(8.0, finished - fin_at, RN - finished, k, 64, 8);
        fin_at = finished;
        k = next;
        go = finished != RN && max_steps - steps_done > 0;
        if (go) word = next < max_steps - steps_done ? next : max_steps - steps_done;
        ++o->iters;
        o->k = k, o->fin_at = fin_at, o->go = go;
    }
    o->steps = steps_done;
    o->finished = finished;
    o->last_word = word;
}

static void run_auto_case(eg_ctx* ctx, eg_unit* unit, int active, eg_structure structure, int32_t threads, int64_t max_steps) {
    static double k[RN], limit[RN], want_k[RN];
    static unsigned char mask[RN], mask0[RN];
    struct tensor t[3];
    char what[200];
    count_inputs(k, limit, mask);
    memcpy(mask0, mask, RN);
    struct auto_out m;
    model_auto(limit, mask0, max_steps, active, &m);
    for (int64_t i = 0; i < RN; ++i) {
        const double ran = (double)m.steps; /* every live sample steps while it is live: k = min(limit, steps run) */
        want_k[i] = mask0[i] ? 0.0 : (limit[i] < ran ? limit[i] : ran);
    }
    eg_host_threads(ctx, threads);
    eg_plan* p = count_plan(ctx, unit, structure, k, limit, mask, t);
    eg_runner* r = NULL;
    const struct eg_runner_desc d = runner_desc(&p, 1, max_steps);
    eg_status s = p ? eg_runner_new(ctx, &d, &r) : EG_FAULT;
    if (s == EG_OK) s = eg_plan_free(ctx, p);
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    if (s == EG_OK) s = eg_run(ctx, r, &rep);
    int planes_ok = 1;
    for (int64_t i = 0; i < RN; ++i) planes_ok &= memcmp(&k[i], &want_k[i], sizeof(double)) == 0;
    const uint32_t flags = (m.finished == RN ? EG_REPORT_DONE : 0u) |
                           ((m.iters == 0 || m.finished != RN || m.last_word == 1) ? EG_REPORT_EXACT_STEPS : 0u);
    snprintf(what, sizeof(what), "steps AUTO%s %s threads=%d max_steps=%lld: %lld launches, %lld steps, %lld compactions as the "
             "model; k as the closed form", active ? " + active set" : "",
             structure == EG_STRUCTURE_HOST_SERIAL ? "SERIAL" : "TEAM", threads, (long long)max_steps, (long long)m.iters,
             (long long)m.steps, (long long)m.compactions);
    check(s == EG_OK && planes_ok && rep.mode == EG_MODE_HOST && rep.finished == m.finished && rep.launches == m.iters &&
              rep.steps == m.steps && rep.compactions == m.compactions && rep.flags == flags &&
              rep.mapped == (active ? m.mapped : m.iters * RN),
          what);
    {   /* the launches by steps, and the band's cells, from the model (its own count of each launch's steps) */
        eg_status fs = EG_FAULT;
        const struct eg_runner_figures fg = figures_of(ctx, r, &fs);
        int cells = fs == EG_OK && fg.every == (active ? 8 : -1);
        if (m.iters > 0)
            cells = cells && fg.rate == 8.0 && fg.k == m.k && fg.finished_at_launch == m.fin_at && fg.steps_done == m.steps &&
                    fg.max_steps == max_steps && fg.go == m.go;
        else cells = cells && fg.k == -1 && fg.go == -1;
        check(s == EG_OK && bins_equal(&rep, m.bins) && cells,
              "steps AUTO: launches_by_k and the figures (rate, k, finished_at_launch, steps_done, max_steps, go, every) as the model counted them");
    }
    check(eg_runner_free(ctx, r) == EG_OK && t[0].deleted == 1, "AUTO runner freed");
}

/* A caller's active set on a plan no runner owns: count1a over a map that is non-ascending, ends-only and longer than its count. */
static void check_caller_active_set(eg_ctx* ctx) {
    eg_unit* unit = NULL;
    check(load(ctx, "count1a", 0xE1, &unit) == EG_OK, "caller active set: eg_unit_load count1a");
    if (unit == NULL) return;
    static double k[RN], limit[RN];
    static unsigned char mask[RN];
    static int32_t map[6];
    static uint32_t live;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int32_t threads[2] = { 1, 3 };
    for (int si = 0; si < 2; ++si) {
        eg_host_threads(ctx, threads[si]);
        for (int64_t i = 0; i < RN; ++i) k[i] = 0.0, limit[i] = 1000.0, mask[i] = 0;
        map[0] = RN - 1, map[1] = 0, map[2] = RN - 2, map[3] = 1, map[4] = 7, map[5] = 8;
        live = 4;
        struct tensor t[3], tm, tc;
        eg_plan* p = count_plan(ctx, unit, structures[si], k, limit, mask, t);
        eg_plane *pm = wrap(ctx, &tm, map, 6, kDLInt, 32), *pc = wrap(ctx, &tc, &live, 1, kDLUInt, 32);
        const int32_t slots[2] = { 4, 5 };
        eg_plane* planes[2] = { pm, pc };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 2;
        bd.plane_slots = slots;
        bd.planes = planes;
        char what[160];
        snprintf(what, sizeof(what), "caller active set: the map and count bind on a plan no runner owns (%s)",
                 structures[si] == EG_STRUCTURE_HOST_SERIAL ? "HOST_SERIAL" : "HOST_TEAM");
        const int bound = p && pm && pc && eg_bind(ctx, p, &bd) == EG_OK;
        check(bound, what);
        if (!bound) {    // a red here stays a red: nothing below runs on an unbound plan
            if (p) eg_plan_free(ctx, p);
            if (pm) eg_plane_free(ctx, pm);
            if (pc) eg_plane_free(ctx, pc);
            continue;
        }
        int launched = 1;
        for (int l = 0; l < 3; ++l) launched &= eg_launch(ctx, p, NULL) == EG_OK;
        int values = 1;
        for (int64_t i = 0; i < RN; ++i) {
            const int listed = i == RN - 1 || i == 0 || i == RN - 2 || i == 1;
            values &= k[i] == (listed ? 3.0 : 0.0);
        }
        snprintf(what, sizeof(what), "caller active set: three plain launches advance exactly the listed positions (%s)",
                 structures[si] == EG_STRUCTURE_HOST_SERIAL ? "HOST_SERIAL" : "HOST_TEAM");
        check(launched && values, what);
        struct eg_runner_desc d = runner_desc(&p, 1, 100);
        eg_runner* r = NULL;
        check(eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && reason_has(ctx, "the caller bound"),
              "caller active set: eg_runner_new over a plan holding the caller's map and count refused BAD_REQUEST by name");
        live = 7;
        check(eg_launch(ctx, p, NULL) == EG_BAD_REQUEST && reason_has(ctx, "above the map's 6 entries"),
              "caller active set: a count above the map's length refused BAD_REQUEST at launch, by name");
        eg_plan_free(ctx, p);
        eg_plane_free(ctx, pm);
        eg_plane_free(ctx, pc);
    }
    eg_host_threads(ctx, 1);
    eg_unit_free(ctx, unit);
}

/* A steps AUTO finisher that reads an active set, beside a plain plan that reads it too: the K=1 compacting loop. */
static void check_auto_several_active(eg_ctx* ctx) {
    static double k[RN], limit[RN], want_k[RN], w[RN];
    static unsigned char mask[RN], mask0[RN];
    struct tensor t[3], tw;
    count_inputs(k, limit, mask);
    memset(w, 0, sizeof(w));    /* the plain plan adds into w: each run of the row starts from zero */
    memcpy(mask0, mask, RN);
    int64_t launches = 0, finished = 0;
    count_oracle(limit, mask0, 1, 100000, want_k, &launches, &finished);
    eg_unit *uaa = NULL, *ur = NULL;
    eg_plan *pa = NULL, *pr = NULL;
    eg_plane* pw = wrap(ctx, &tw, w, RN, kDLFloat, 64);
    int ok = load(ctx, "countAa", 0xF2, &uaa) == EG_OK && load(ctx, "actrow", 0xE4, &ur) == EG_OK;
    pa = ok ? count_plan(ctx, uaa, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t) : NULL;
    if (ok && pw && plan(ctx, ur, EG_STRUCTURE_HOST_TEAM, RN, 0, NULL, NULL, &pr) == EG_OK) {
        const int32_t slot = 0;
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 1;
        bd.plane_slots = &slot;
        bd.planes = &pw;
        ok = pa && eg_bind(ctx, pr, &bd) == EG_OK;
    } else {
        ok = 0;
    }
    check(ok, "steps AUTO with an active set beside a plain active plan: the two plans built");
    eg_runner* r = NULL;
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    eg_plan* two[2] = { pa, pr };
    struct eg_runner_desc d = runner_desc(two, 2, 100000);
    eg_status s = ok ? eg_runner_new(ctx, &d, &r) : EG_FAULT;
    if (s == EG_OK) s = eg_run(ctx, r, &rep);
    int rows_ok = ok && memcmp(k, want_k, sizeof(k)) == 0;
    for (int64_t i = 0; ok && i < RN; ++i)    /* a position is handed to the plain plan at every launch until a compaction drops it: a start-finished one for the first cadence at most */
        rows_ok &= mask0[i] ? w[i] <= 16.0 : w[i] >= limit[i] && w[i] <= (double)rep.steps;
    /* the K=1 compacting loop: whole cadences of the default 16 steps, so the run is ceil(need / 16) cadences of 16 steps */
    const int64_t cadences = (launches + 15) / 16;
    check(s == EG_OK && rows_ok && (rep.flags & EG_REPORT_DONE) && rep.launches == cadences && rep.steps == cadences * 16 &&
              rep.compactions > 0 && rep.finished == (uint32_t)finished,
          "steps AUTO in a several-plan step with an active set runs the K=1 compacting loop: whole cadences of 16 steps, compactions > 0, k as the closed form");
    if (r) eg_runner_free(ctx, r);
    if (pa) eg_plan_free(ctx, pa);
    if (pr) eg_plan_free(ctx, pr);
    if (pw) eg_plane_free(ctx, pw);
    if (uaa) eg_unit_free(ctx, uaa);
    if (ur) eg_unit_free(ctx, ur);
}

/* A steps AUTO finisher beside a plain plan in one step runs one step per launch. */
static void check_auto_several(eg_ctx* ctx, eg_unit* ua) {
    static double k[RN], limit[RN], want_k[RN], x[RN], y[RN], want_y[RN];
    static unsigned char mask[RN], mask0[RN];
    struct tensor t[3], tx, ty, tb[3];
    count_inputs(k, limit, mask);
    memcpy(mask0, mask, RN);
    int64_t launches = 0, finished = 0;
    count_oracle(limit, mask0, 1, 100000, want_k, &launches, &finished);
    const double a = 2.0, b = -1.5;
    for (int64_t i = 0; i < RN; ++i) x[i] = (double)(i % 13) * 0.5, want_y[i] = a * x[i] + b;
    eg_unit* ax = NULL;
    eg_plan *pa = count_plan(ctx, ua, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t), *pax = NULL;
    eg_plane *px = wrap(ctx, &tx, x, RN, kDLFloat, 64), *py = wrap(ctx, &ty, y, RN, kDLFloat, 64);
    int ok = pa && px && py && load(ctx, "axpb", 0xA1, &ax) == EG_OK && plan(ctx, ax, EG_STRUCTURE_HOST_TEAM, RN, 0, NULL, NULL, &pax) == EG_OK &&
             bind(ctx, pax, py, px, &a, &b) == EG_OK;
    check(ok, "steps AUTO beside a plain plan: the two plans built");
    if (!ok) return;
    eg_plan* two[2] = { pa, pax };
    eg_runner* r = NULL;
    struct eg_runner_desc d = runner_desc(two, 2, 100000);
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    eg_status s = eg_runner_new(ctx, &d, &r);
    if (s == EG_OK) s = eg_run(ctx, r, &rep);
    int planes_ok = memcmp(k, want_k, sizeof(k)) == 0 && memcmp(y, want_y, sizeof(y)) == 0;
    check(s == EG_OK && planes_ok && (rep.flags & EG_REPORT_DONE) && rep.launches == launches && rep.steps == launches &&
              rep.finished == (uint32_t)finished,
          "steps AUTO in a several-plan step runs to done at one step per launch: report.steps == launches, k and y as the closed form");
    eg_runner_free(ctx, r);
    /* a steps word the caller bound is refused: the runner owns it here */
    static double word[1];
    struct tensor tw;
    eg_plane* pw = wrap(ctx, &tw, word, 1, kDLInt, (uint8_t)index_bits);
    eg_plan* pb = count_plan(ctx, ua, EG_STRUCTURE_HOST_TEAM, k, limit, mask, tb);
    const int32_t steps_slot = 4;
    struct eg_bind_desc bd;
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 1;
    bd.plane_slots = &steps_slot;
    bd.planes = &pw;
    eg_plan* with_word[2] = { pb, pax };
    d = runner_desc(with_word, 2, 100);
    check(pw && pb && eg_bind(ctx, pb, &bd) == EG_OK && eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && reason_has(ctx, "steps word"),
          "steps AUTO in a several-plan step with a caller-bound steps word refused BAD_REQUEST by name");
    eg_plan_free(ctx, pa), eg_plan_free(ctx, pb), eg_plan_free(ctx, pax);
    eg_plane_free(ctx, px), eg_plane_free(ctx, py), eg_plane_free(ctx, pw);
    eg_unit_free(ctx, ax);
}

static void check_auto(eg_ctx* ctx) {
    eg_unit *ua = NULL, *uaa = NULL;
    check(load(ctx, "countA", 0xF1, &ua) == EG_OK && load(ctx, "countAa", 0xF2, &uaa) == EG_OK,
          "eg_unit_load countA and countAa (finish steps AUTO, steps_max 64, an eagle-made int64 steps word)");
    if (ua == NULL || uaa == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int32_t threads[2] = { 1, 3 };
    const int64_t caps[3] = { 1000, 40, 5 };
    for (int si = 0; si < 2; ++si)
        for (int ti = 0; ti < 2; ++ti)
            for (int ci = 0; ci < 3; ++ci) {
                run_auto_case(ctx, ua, 0, structures[si], threads[ti], caps[ci]);
                run_auto_case(ctx, uaa, 1, structures[si], threads[ti], caps[ci]);
            }
    static double k[RN], limit[RN];
    static unsigned char mask[RN];
    struct tensor t[3], t2[3], t3[3];
    count_inputs(k, limit, mask);
    eg_plan* pa = count_plan(ctx, ua, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t);
    eg_plan* pb = count_plan(ctx, ua, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t2);
    eg_plan* two[2] = { pa, pb };
    eg_runner* r = NULL;
    struct eg_runner_desc d = runner_desc(two, 2, 100);
    int ok = pa && pb;
    check(ok && eg_runner_new(ctx, &d, &r) == EG_NOT_WRITTEN && reason_has(ctx, "second finishing plan"),
          "a second finishing plan beside a steps AUTO plan refused NOT_WRITTEN");
    check_auto_several(ctx, ua);
    eg_plan* pc2 = count_plan(ctx, uaa, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t3);
    d = runner_desc(&pc2, 1, 100);
    d.every = 8;
    check(pc2 && eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && reason_has(ctx, "steps AUTO"),
          "every with a steps AUTO unit refused BAD_REQUEST");
    const int32_t steps_slot = 4;
    eg_plane* pl = NULL;
    struct tensor tl;
    static double w[RN];
    tensor_init(&tl, w, RN, 64);
    eg_plane_wrap(ctx, &tl.managed, &pl);
    struct eg_bind_desc bd;
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 1;
    bd.plane_slots = &steps_slot;
    bd.planes = &pl;
    check(eg_bind(ctx, pa, &bd) == EG_BAD_REQUEST && reason_has(ctx, "'steps'"),
          "binding a float64 plane of RN cells to the steps word refused BAD_REQUEST, naming the slot");
    ok = eg_plan_free(ctx, pa) == EG_OK && eg_plan_free(ctx, pb) == EG_OK && eg_plan_free(ctx, pc2) == EG_OK && eg_plane_free(ctx, pl) == EG_OK &&
         eg_unit_free(ctx, ua) == EG_OK && eg_unit_free(ctx, uaa) == EG_OK;
    check(ok, "AUTO plans, plane and units freed");
    eg_host_threads(ctx, 1);
}

/* ---- vector, matrix, table, int and count slots ---------------------------- */

static eg_plane* wrap_nd(eg_ctx* ctx, struct tensor* t, void* data, uint8_t code, uint8_t bits, int ndim, int64_t d0,
                         int64_t d1, int64_t d2) {
    eg_plane* p = NULL;
    tensor_init(t, data, 1, bits);
    tensor_as(t, code, bits);
    t->managed.dl_tensor.ndim = ndim;
    t->shape[0] = d0;
    t->shape[1] = d1;
    t->shape[2] = d2;
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

/* "vecs" of the library at @p path (a unit of 4-byte addresses, or of 8-byte addresses whose sample count is 64-bit). */
static void check_slot_kinds(eg_ctx* ctx, const char* path) {
    enum { M = 1000, TL = 7 };
    static double v[3 * M], v0[3 * M], w[3 * M], mm[4 * M], o[M], table[TL];
    static int32_t idx[M];
    const double s = 0.75;
    for (int i = 0; i < M; ++i) {
        idx[i] = (i * 5) % 23 - 3 + 3; /* >= 0 */
        for (int c = 0; c < 3; ++c) v[c * M + i] = v0[c * M + i] = (double)((i + c) % 9) * 0.5, w[c * M + i] = (double)(c + 1) * 0.25 + i * 1e-3;
        for (int c = 0; c < 4; ++c) mm[c * M + i] = (double)(c + 1) * 0.5 - i * 1e-3;
    }
    for (int i = 0; i < TL; ++i) table[i] = 100.0 + i;
    eg_unit* unit = NULL;
    struct tensor tv, tw, tmm, ti, tt, to, tbad;
    eg_plane *pv = wrap_nd(ctx, &tv, v, kDLFloat, 64, 2, 3, M, 0), *pw = wrap_nd(ctx, &tw, w, kDLFloat, 64, 2, 3, M, 0),
             *pmm = wrap_nd(ctx, &tmm, mm, kDLFloat, 64, 3, 2, 2, M), *pi = wrap_nd(ctx, &ti, idx, kDLInt, 32, 1, M, 0, 0),
             *pt = wrap_nd(ctx, &tt, table, kDLFloat, 64, 1, TL, 0, 0), *po = wrap_nd(ctx, &to, o, kDLFloat, 64, 1, M, 0, 0);
    int ok = pv && pw && pmm && pi && pt && po && load_from(ctx, path, "vecs", 0x71, &unit) == EG_OK;
    if (!ok) {
        check(0, "vecs: unit and planes made");
        return;
    }
    const int32_t slots[7] = { 0, 1, 2, 3, 4, 6, 0 };
    eg_plane* planes[6] = { pv, pw, pmm, pi, pt, po };
    const int32_t plane_slots[6] = { 0, 1, 2, 3, 4, 6 };
    const int32_t uslot = 7;
    const eg_value_kind ukinds[1] = { EG_VALUE_REAL };
    const eg_value uvals[1]       = { { .r = s } };
    (void)slots;
    struct eg_bind_desc bd;
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 6;
    bd.plane_slots = plane_slots;
    bd.planes = planes;
    bd.n_uniforms = 1;
    bd.uniform_slots = &uslot;
    bd.uniform_kinds  = ukinds;
    bd.uniform_values = uvals;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    for (int si = 0; si < 2; ++si) {
        for (int i = 0; i < 3 * M; ++i) v[i] = v0[i];
        eg_plan* p = NULL;
        ok = plan(ctx, unit, structures[si], M, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK &&
             eg_launch(ctx, p, NULL) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK;
        /* the plain loop, twice */
        static double want_v[3 * M], want_o[M];
        for (int i = 0; i < 3 * M; ++i) want_v[i] = v0[i];
        for (int rep = 0; rep < 2; ++rep)
            for (int i = 0; i < M; ++i) {
                const double add = table[(uint32_t)idx[i] % TL];
                for (int c = 0; c < 3; ++c) want_v[c * M + i] += w[c * M + i] * s + add;
                double m = 0.0;
                for (int c = 0; c < 4; ++c) m += mm[c * M + i];
                want_o[i] = (want_v[i] + want_v[M + i] + want_v[2 * M + i]) + m + (double)M;
            }
        ok = ok && memcmp(v, want_v, sizeof(v)) == 0 && memcmp(o, want_o, sizeof(o)) == 0;
        check(ok, "vecs: rank-1 MUTABLE and VEC_IN, rank-2 MAT_IN and rank-0 OUT as mirrors, an int32 PLANE_IN, a "
                  "LOOKUP table read by element count and eagle's NSAMPLES equal the plain loop (bitwise, twice)");
        eg_plan_free(ctx, p);
    }

    /* refusals */
    eg_plan* p = NULL;
    ok = plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, M, 0, NULL, NULL, &p) == EG_OK;
    int all = ok;
    const int32_t one_slot[1] = { 0 };
    struct eg_bind_desc b1;
    memset(&b1, 0, sizeof(b1));
    b1.struct_size = sizeof(b1);
    b1.n_planes = 1;
    b1.plane_slots = one_slot;
    eg_plane* pbad = wrap_nd(ctx, &tbad, v, kDLFloat, 64, 1, M, 0, 0); /* v as (n,): rank 1 wants (3, n) */
    b1.planes = &pbad;
    all = all && pbad && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST && reason_has(ctx, "a plane of shape (3, ");
    eg_plane_free(ctx, pbad);
    pbad = wrap_nd(ctx, &tbad, idx, kDLFloat, 64, 1, M, 0, 0);
    const int32_t idx_slot[1] = { 3 };
    b1.plane_slots = idx_slot;
    b1.planes = &pbad;
    all = all && pbad && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST && reason_has(ctx, "is not the slot's");
    eg_plane_free(ctx, pbad);
    const int32_t nn_slot[1] = { 5 };
    b1.plane_slots = nn_slot;
    b1.planes = &pi;
    all = all && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST && reason_has(ctx, "eagle passes it");
    const int32_t tab_slot[1] = { 4 };
    b1.plane_slots = tab_slot;
    b1.planes = &pi;
    all = all && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST && reason_has(ctx, "is not the slot's");
    all = all && eg_launch(ctx, p, NULL) == EG_BAD_REQUEST && reason_has(ctx, "unbound");
    check(all, "vecs refusals: a plane of the wrong rank or shape, a wrong dtype, binding the sample count, an unbound "
               "slot, each BAD_REQUEST by name");
    /* an array holding nothing is contiguous whatever its strides */
    int64_t empty_strides[2] = { 6, 2 };
    struct tensor tempty;
    eg_plane* pempty = wrap_nd(ctx, &tempty, table, kDLFloat, 64, 2, 0, 3, 0);
    tempty.managed.dl_tensor.strides = empty_strides;
    b1.plane_slots                   = tab_slot;
    b1.planes                        = &pempty;
    check(pempty && eg_bind(ctx, p, &b1) == EG_OK,
        "eg_bind: a zero-size table with non-compact strides is accepted (it "
        "holds nothing)");
    eg_plane_free(ctx, pempty);
    ok = eg_plan_free(ctx, p) == EG_OK && eg_unit_free(ctx, unit) == EG_OK;
    for (int i = 0; i < 6; ++i) ok = ok && eg_plane_free(ctx, planes[i]) == EG_OK;
    check(ok, "vecs plan, planes and unit freed");
}

/* ---- an int32 TERMINATED mask, and a finish flag the host reads and ignores ---------- */

/* count1i / count1ia over an int32 mask: planes in sample order after the run (and after a reorder), the report
 * as the closed form (plain) or the model of the old rule (active). */
static void run_i32_mask_case(eg_ctx* ctx, eg_unit* unit, int active, eg_structure structure, int32_t threads,
                              int64_t every, double theta) {
    static double k[RN], limit[RN], limit0[RN], want_k[RN];
    static unsigned char mask8[RN], mask0[RN];
    static int32_t mask[RN];
    struct tensor tk, tl, tm;
    char what[200];
    count_inputs(k, limit, mask8);
    memcpy(limit0, limit, sizeof(limit));
    memcpy(mask0, mask8, RN);
    for (int64_t i = 0; i < RN; ++i) mask[i] = mask8[i];
    struct sim_out sim;
    int64_t launches = 0, finished = 0, eff = 1;
    if (active) {
        eff = every ? every : 16;
        sim_active(limit, mask0, 1, eff, theta, 1000, &sim);
        count_oracle(limit, mask0, 1, sim.iters * eff, want_k, &launches, &finished);
    } else {
        count_oracle(limit, mask0, 1, 1000, want_k, &launches, &finished);
    }
    eg_host_threads(ctx, threads);
    eg_plane* pk = wrap(ctx, &tk, k, RN, kDLFloat, 64);
    eg_plane* pl = wrap(ctx, &tl, limit, RN, kDLFloat, 64);
    eg_plane* pm = wrap(ctx, &tm, mask, RN, kDLInt, 32);
    eg_plan* p = NULL;
    eg_runner* r = NULL;
    eg_status s = pk && pl && pm ? plan(ctx, unit, structure, RN, 0, NULL, NULL, &p) : EG_FAULT;
    if (s == EG_OK) s = bind_count(ctx, p, pk, pl, pm);
    struct eg_runner_desc d = runner_desc(&p, 1, 1000);
    d.every = every;
    if (theta > 0) d.flags = EG_RUN_REORDER, d.reorder_theta = theta;
    if (s == EG_OK) s = eg_runner_new(ctx, &d, &r);
    eg_plan_free(ctx, p);
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    if (s == EG_OK) s = eg_run(ctx, r, &rep);
    int ok = s == EG_OK;
    for (int64_t i = 0; ok && i < RN; ++i)
        ok = memcmp(&k[i], &want_k[i], sizeof(double)) == 0 && memcmp(&limit[i], &limit0[i], sizeof(double)) == 0 &&
             (mask[i] != 0) == (mask0[i] || want_k[i] >= limit[i]);
    if (active)
        ok = ok && rep.launches == sim.iters && rep.compactions == sim.compactions && rep.reorders == sim.reorders &&
             rep.finished == sim.finished;
    else
        ok = ok && rep.launches == launches && rep.finished == finished;
    snprintf(what, sizeof(what), "int32 mask%s %s threads=%d every=%lld theta=%.2f: planes in sample order, report as "
             "the model", active ? " + active set" : "", structure == EG_STRUCTURE_HOST_SERIAL ? "SERIAL" : "TEAM",
             threads, (long long)every, theta);
    check(ok, what);
    if (active) sim_reorders_seen += sim.reorders;
    eg_runner_free(ctx, r);
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, pl);
    eg_plane_free(ctx, pm);
}

static void check_mask_dtypes(eg_ctx* ctx) {
    eg_unit *ui = NULL, *uia = NULL, *ue = NULL;
    check(load(ctx, "count1i", 0x81, &ui) == EG_OK && load(ctx, "count1ia", 0x82, &uia) == EG_OK &&
              load(ctx, "count1e", 0x83, &ue) == EG_OK,
          "eg_unit_load count1i and count1ia (an int32 TERMINATED mask) and count1e (finish flag ENTRY_COUNTS)");
    if (ui == NULL || uia == NULL || ue == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int32_t threads[2] = { 1, 3 };
    const int64_t before = sim_reorders_seen;
    for (int si = 0; si < 2; ++si)
        for (int ti = 0; ti < 2; ++ti) {
            run_count(ctx, ue, 1, structures[si], threads[ti], 1000); /* the flag changes nothing on the host */
            run_i32_mask_case(ctx, ui, 0, structures[si], threads[ti], 0, 0.0);
            for (int ei = 0; ei < 2; ++ei)
                for (int hi = 0; hi < 2; ++hi)
                    run_i32_mask_case(ctx, uia, 1, structures[si], threads[ti], ei ? 4 : 0, hi ? 0.5 : 0.0);
        }
    check(sim_reorders_seen > before, "the reorder fired over the int32 mask (the model counted at least one)");
    eg_host_threads(ctx, 1);
    check(eg_unit_free(ctx, ui) == EG_OK && eg_unit_free(ctx, uia) == EG_OK && eg_unit_free(ctx, ue) == EG_OK,
          "int32-mask and ENTRY_COUNTS units freed");
}

/* ---- index sets and prefix sets ------------------------------------------- */

static void check_index_sets(eg_ctx* ctx) {
    enum { M = 1000, CAP = 400 };
    static double x[M], y[M], want[M];
    static int32_t map[CAP];
    static int64_t map64[CAP];
    uint32_t count = 0;
    eg_unit *ul = NULL, *up = NULL;
    check(load(ctx, "samples", 0x91, &ul) == EG_OK && load(ctx, "prefix", 0x92, &up) == EG_OK,
          "eg_unit_load samples (an index map and count) and prefix (a count only)");
    if (ul == NULL || up == NULL) return;
    for (int i = 0; i < M; ++i) x[i] = (double)i * 0.25 - 7.0;
    for (int i = 0; i < CAP; ++i) map[i] = (int32_t)((i * 7919 + 13) % M), map64[i] = map[i];
    /* 7919 is prime to 1000: the first 400 samples are distinct */
    struct tensor ty, tx, tm, tc, tm64;
    eg_plane *py = wrap(ctx, &ty, y, M, kDLFloat, 64), *px = wrap(ctx, &tx, x, M, kDLFloat, 64),
             *pm = wrap(ctx, &tm, map, CAP, kDLInt, 32), *pm64 = wrap(ctx, &tm64, map64, CAP, kDLInt, 64),
             *pc = wrap(ctx, &tc, &count, 1, kDLUInt, 32);
    int ok = py && px && pm && pm64 && pc;
    if (!ok) {
        check(0, "index set planes wrapped");
        return;
    }
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int32_t threads[2] = { 1, 3 };
    const uint32_t counts[4] = { 0, 1, 137, CAP };
    int all = 1;
    for (int si = 0; si < 2; ++si)
        for (int ti = 0; ti < 2; ++ti) {
            eg_host_threads(ctx, threads[ti]);
            eg_plan* p = NULL;
            const int32_t slots[4] = { 0, 1, 2, 3 };
            eg_plane* planes[4] = { py, px, pm, pc };
            struct eg_bind_desc bd;
            memset(&bd, 0, sizeof(bd));
            bd.struct_size = sizeof(bd);
            bd.n_planes = 4;
            bd.plane_slots = slots;
            bd.planes = planes;
            count = 0;
            all &= plan(ctx, ul, structures[si], M, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK;
            for (int ci = 0; all && ci < 4; ++ci) {
                count = counts[ci]; /* the count cell is read at every launch */
                for (int i = 0; i < M; ++i) y[i] = want[i] = -1.0;
                for (uint32_t t = 0; t < count; ++t) want[map[t]] = 2.0 * x[map[t]] + 1.0;
                all &= eg_launch(ctx, p, NULL) == EG_OK && memcmp(y, want, sizeof(y)) == 0;
            }
            eg_plan_free(ctx, p);
        }
    check(all,
        "an index set runs exactly the samples map[0..count) (count 0, 1, 137, "
        "400; read at each launch) and leaves "
        "every other sample alone, equal to the plain loop on SERIAL and TEAM, 1 "
        "and 3 threads");
    {
        eg_plan* p             = NULL;
        const int32_t slots[4] = { 0, 1, 2, 3 };
        eg_plane* planes[4]    = { py, px, pm, pc };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes    = 4;
        bd.plane_slots = slots;
        bd.planes      = planes;
        count          = CAP;
        const int bound
            = plan(ctx, ul, EG_STRUCTURE_HOST_TEAM, M, 0, NULL, NULL, &p)
                == EG_OK
            && eg_bind(ctx, p, &bd) == EG_OK;
        count = CAP + 1; /* the count is the caller's plane: raised after the
                            bind, it is read again at the launch */
        check(bound && eg_launch(ctx, p, NULL) == EG_BAD_REQUEST
                && reason_has(
                    ctx, "the index count 401 is above the map's 400 entries"),
            "an index count raised past its map after the bind is refused "
            "BAD_REQUEST by name at the launch");
        count              = 3;
        const int32_t kept = map[1];
        map[1] = 5000; /* an entry past the plan's samples, written after the
                          bind */
        check(eg_launch(ctx, p, NULL) == EG_FAULT
                && reason_has(ctx,
                    "unit 'samples': slot 2 ('index_map'): index map entry 5000 "
                    "names no sample of the plan's 1000"),
            "an index map entry past the plan's samples is a FAULT naming the "
            "unit, the map slot and the entry");
        map[1]                = kept;
        eg_unit* stray        = NULL;
        eg_plan* ps           = NULL;
        count                 = 3;
        const int stray_bound = load(ctx, "samples_stray", 0x95, &stray) == EG_OK
            && plan(ctx, stray, EG_STRUCTURE_HOST_TEAM, M, 0, NULL, NULL, &ps)
                == EG_OK
            && eg_bind(ctx, ps, &bd) == EG_OK;
        map[1] = 5000;
        check(stray_bound && eg_launch(ctx, ps, NULL) == EG_FAULT
                && reason_has(ctx,
                    "unit 'samples_stray': the fault cell names slot 7, which "
                    "the unit does not have"),
            "a fault cell that names a slot the unit does not have is a FAULT "
            "naming the unit and the slot");
        eg_plan_free(ctx, ps);
        eg_unit_free(ctx, stray);
        map[1] = kept;
        eg_plan_free(ctx, p);
    }
    check(all, "an index set runs exactly the samples map[0..count) (count 0, 1, 137, 400; read at each launch) and leaves "
               "every other sample alone, equal to the plain loop on SERIAL and TEAM, 1 and 3 threads");
    /* one partition is a range of POSITIONS of the set, cut at the live count: it runs map[base .. min(base + count, live)) and equals the whole run restricted to them */
    {
        const struct { int64_t base, count; } ranges[4] = { { 0, 60 }, { 50, 150 }, { 137, 50 }, { 300, 100 } };
        int in_range = 1;
        for (int si = 0; si < 2; ++si)
            for (int ci = 0; ci < 2; ++ci) {
                const int32_t slots[4] = { 0, 1, 2, 3 };
                eg_plane* planes[4] = { py, px, pm, pc };
                struct eg_bind_desc bd;
                memset(&bd, 0, sizeof(bd));
                bd.struct_size = sizeof(bd);
                bd.n_planes = 4;
                bd.plane_slots = slots;
                bd.planes = planes;
                count = counts[2 + ci];
                for (int ri = 0; ri < 4; ++ri) {
                    eg_plan* p = NULL;
                    const int64_t pb[1] = { ranges[ri].base }, pc_[1] = { ranges[ri].count };
                    in_range &= plan(ctx, ul, structures[si], M, 1, pb, pc_, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK;
                    for (int i = 0; i < M; ++i) y[i] = want[i] = -1.0;
                    for (int64_t t = ranges[ri].base; t < ranges[ri].base + ranges[ri].count && t < count; ++t)
                        want[map[t]] = 2.0 * x[map[t]] + 1.0;
                    in_range &= eg_launch(ctx, p, NULL) == EG_OK && memcmp(y, want, sizeof(y)) == 0;
                    eg_plan_free(ctx, p);
                }
            }
        check(in_range, "an index set over one partition [base, base + count) runs map[base .. min(base + count, live)) only: "
                        "ranges (0, 60), (50, 150), (137, 50), (300, 100) at live 137 and 400, SERIAL and TEAM");
        eg_plan* out = NULL;
        const int64_t past[1] = { M - 10 }, wide_count[1] = { 11 };
        check(plan(ctx, ul, EG_STRUCTURE_HOST_TEAM, M, 1, past, wide_count, &out) == EG_BAD_REQUEST && reason_has(ctx, "leaves the range"),
              "an index set partition leaving [0, n) refused BAD_REQUEST");
    }

    /* a prefix set: samples [0, count) */
    all = 1;
    for (int si = 0; si < 2; ++si) {
        eg_plan* p = NULL;
        const int32_t slots[3] = { 0, 1, 2 };
        eg_plane* planes[3] = { py, px, pc };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 3;
        bd.plane_slots = slots;
        bd.planes = planes;
        all &= plan(ctx, up, structures[si], M, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK;
        for (int ci = 0; all && ci < 4; ++ci) {
            count = ci == 3 ? M : counts[ci];
            for (int i = 0; i < M; ++i) y[i] = want[i] = -1.0;
            for (uint32_t t = 0; t < count; ++t) want[t] = 2.0 * x[t] + 1.0;
            all &= eg_launch(ctx, p, NULL) == EG_OK && memcmp(y, want, sizeof(y)) == 0;
        }
        count = M + 1;
        all &= eg_launch(ctx, p, NULL) == EG_BAD_REQUEST && reason_has(ctx, "above the sample count's");
        eg_plan_free(ctx, p);
    }
    check(all, "a prefix set runs samples [0, count) equal to the plain loop, and a count above the sample count is "
               "refused BAD_REQUEST at launch");

    /* refusals at bind and launch */
    eg_plan* p = NULL;
    all = plan(ctx, ul, EG_STRUCTURE_HOST_TEAM, M, 0, NULL, NULL, &p) == EG_OK;
    const int32_t map_slot[1] = { 2 }, count_slot[1] = { 3 }, y_slot[1] = { 0 }, x_slot[1] = { 1 };
    struct eg_bind_desc b1;
    memset(&b1, 0, sizeof(b1));
    b1.struct_size = sizeof(b1);
    b1.n_planes = 1;
    eg_plane* one[1];
    one[0] = py; b1.plane_slots = y_slot; b1.planes = one; all = all && eg_bind(ctx, p, &b1) == EG_OK;
    one[0] = px; b1.plane_slots = x_slot; all = all && eg_bind(ctx, p, &b1) == EG_OK;
    count = 3;
    one[0] = pc; b1.plane_slots = count_slot; all = all && eg_bind(ctx, p, &b1) == EG_OK;
    one[0] = pm64; b1.plane_slots = map_slot;
    all = all && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST && reason_has(ctx, "is not the slot's");
    map[1] = map[0];
    one[0] = pm;
    all = all && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST && reason_has(ctx, "repeats an earlier entry");
    map[1] = M;
    all = all && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST && reason_has(ctx, "is outside the dense samples");
    map[1] = 5;
    count = CAP + 1;
    all = all && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST && reason_has(ctx, "the index map holds");
    count = 3;
    all = all && eg_bind(ctx, p, &b1) == EG_OK;
    count = CAP + 1; /* rewritten after the bind: refused at launch, nothing runs past the map */
    all = all && eg_launch(ctx, p, NULL) == EG_BAD_REQUEST && reason_has(ctx, "above the map's");
    one[0] = pm; b1.plane_slots = count_slot; /* a map where the count goes: dtype */
    all = all && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST;
    const int64_t part_base[2] = { 0, 500 }, part_count[2] = { 500, 500 };
    eg_plan* pp = NULL;
    all = all && plan(ctx, ul, EG_STRUCTURE_HOST_TEAM, M, 2, part_base, part_count, &pp) == EG_BAD_REQUEST &&
          reason_has(ctx, "one partition (positions of the set)");
    check(all, "index set refusals by name: a map of the wrong width, a repeated sample, a sample outside the dense samples, a "
               "count above the map (at bind and at launch), a wrong plane in the count slot, two partitions");
    eg_plan_free(ctx, p);
    ok = eg_plane_free(ctx, py) == EG_OK && eg_plane_free(ctx, px) == EG_OK && eg_plane_free(ctx, pm) == EG_OK &&
         eg_plane_free(ctx, pm64) == EG_OK && eg_plane_free(ctx, pc) == EG_OK && eg_unit_free(ctx, ul) == EG_OK &&
         eg_unit_free(ctx, up) == EG_OK;
    check(ok, "index set planes and units freed");
    eg_host_threads(ctx, 1);
}

/* ---- an active set over groups of samples, and the wide roles -------------------- */

/* The old group rule on a plain model: a launch lowers `left` by one for each live lane of a live group; a
 * compaction (when the finished count moved) keeps a group while any lane of it is live and launches
 * groups * G lanes. */
static void sim_groups(const double* limit, const unsigned char* mask0, int64_t group, int64_t every, int64_t max_steps,
                       struct sim_out* o) {
    static int64_t left[RN];
    static unsigned char done[RN];
    int64_t finished = 0, at_last = 0;
    const int64_t ng = (RN + group - 1) / group, cap = (max_steps + every - 1) / every;
    int64_t live_groups = ng;
    for (int64_t i = 0; i < RN; ++i) {
        done[i] = mask0[i];
        left[i] = mask0[i] ? 0 : (int64_t)limit[i];
        finished += mask0[i];
    }
    memset(o, 0, sizeof(*o));
    while (o->iters < cap && finished != RN) {
        for (int64_t l = 0; l < every && live_groups > 0 && finished != RN; ++l) {
            for (int64_t i = 0; i < RN; ++i)
                if (!done[i] && --left[i] == 0) done[i] = 1, ++finished;
        }
        if (finished != at_last) {
            live_groups = 0;
            for (int64_t g = 0; g < ng; ++g) {
                int any = 0;
                for (int64_t i = g * group; i < (g + 1) * group && i < RN; ++i) any |= !done[i];
                live_groups += any;
            }
            ++o->compactions;
            at_last = finished;
        }
        ++o->iters;
    }
    o->finished = finished;
}

static void check_groups(eg_ctx* ctx) {
    eg_unit* unit = NULL;
    check(load(ctx, "count1g", 0x84, &unit) == EG_OK, "eg_unit_load count1g (an active set over groups of 5 lanes)");
    if (unit == NULL) return;
    void* lib = dlopen(library_path, RTLD_LAZY | RTLD_NOLOAD);
    int64_t* past = lib ? (int64_t*)dlsym(lib, "fixture_past_n") : NULL;
    if (lib != NULL) dlclose(lib);    /* the unit holds the library: the address stays valid */
    check(past != NULL, "the fixture's past-n counter is reachable");
    if (past == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int32_t threads[2] = { 1, 3 };
    const int64_t everys[3] = { 0, 4, 40 };
    for (int si = 0; si < 2; ++si)
        for (int ti = 0; ti < 2; ++ti)
            for (int ei = 0; ei < 3; ++ei) {
                static double k[RN], limit[RN], limit0[RN], want_k[RN];
                static unsigned char mask[RN], mask0[RN];
                struct tensor t[3];
                char what[200];
                count_inputs(k, limit, mask);
                memcpy(limit0, limit, sizeof(limit));
                memcpy(mask0, mask, RN);
                const int64_t every = everys[ei], eff = every ? every : 16, max_steps = 1000;
                struct sim_out sim;
                int64_t launches = 0, finished = 0;
                sim_groups(limit, mask0, 5, eff, max_steps, &sim);
                count_oracle(limit, mask0, 1, sim.iters * eff, want_k, &launches, &finished);
                eg_host_threads(ctx, threads[ti]);
                *past = 0;
                eg_plan* p = count_plan(ctx, unit, structures[si], k, limit, mask, t);
                eg_runner* r = NULL;
                struct eg_runner_desc d = runner_desc(&p, 1, max_steps);
                d.every = every;
                eg_status s = p ? eg_runner_new(ctx, &d, &r) : EG_FAULT;
                if (s == EG_OK) s = eg_plan_free(ctx, p);
                struct eg_run_report rep;
                memset(&rep, 0, sizeof(rep));
                rep.struct_size = sizeof(rep);
                if (s == EG_OK) s = eg_run(ctx, r, &rep);
                int planes_ok = 1;
                for (int64_t i = 0; i < RN; ++i)
                    planes_ok &= memcmp(&k[i], &want_k[i], sizeof(double)) == 0 && memcmp(&limit[i], &limit0[i], sizeof(double)) == 0 &&
                                 (mask[i] != 0) == (mask0[i] || want_k[i] >= limit[i]);
                /* every live group launches 5 lanes; the last group holds 4 samples, so its fifth lane is past n */
                snprintf(what, sizeof(what), "groups of 5 %s threads=%d every=%lld: %lld iterations, %lld compactions as the model, "
                         "planes as the closed form, lanes past n handed to the entry", structures[si] == EG_STRUCTURE_HOST_SERIAL ? "SERIAL" : "TEAM",
                         threads[ti], (long long)every, (long long)sim.iters, (long long)sim.compactions);
                check(s == EG_OK && planes_ok && rep.finished == sim.finished && rep.launches == sim.iters && rep.steps == sim.iters * eff &&
                          rep.compactions == sim.compactions && rep.reorders == 0 && *past > 0 &&
                          rep.flags == (sim.finished == RN ? EG_REPORT_DONE : 0u),
                      what);
                if (s == EG_OK) check(eg_runner_free(ctx, r) == EG_OK, "groups runner freed");
            }
    eg_host_threads(ctx, 1);
    static double k[RN], limit[RN];
    static unsigned char mask[RN];
    struct tensor t[3];
    count_inputs(k, limit, mask);
    eg_plan* p = count_plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t);
    eg_runner* r = NULL;
    struct eg_runner_desc d = runner_desc(&p, 1, 100);
    d.flags = EG_RUN_REORDER;
    d.reorder_theta = 0.5;
    check(p && eg_runner_new(ctx, &d, &r) == EG_BAD_REQUEST && r == NULL && reason_has(ctx, "compacts whole groups"),
          "EG_RUN_REORDER over a unit with groups of lanes refused BAD_REQUEST by name");
    check(eg_plan_free(ctx, p) == EG_OK && eg_unit_free(ctx, unit) == EG_OK, "groups plan and unit freed");
}

static void check_wide(eg_ctx* ctx) {
    enum { M = 1000 };
    static double wi[5 * M], wo[5 * M], want[5 * M], y[M], keep[5 * M];
    for (int i = 0; i < 5 * M; ++i) wi[i] = (double)(i % 13) * 0.5 - 3.0, keep[i] = -7.0;
    eg_unit* unit = NULL;
    check(load(ctx, "widemul", 0x72, &unit) == EG_OK, "eg_unit_load widemul (kept PLANE_OUT, WIDE_IN)");
    if (unit == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int64_t rows[2] = { 3, 5 };    /* the rows are the caller's: the entry reads three */
    for (int si = 0; si < 2; ++si)
        for (int ri = 0; ri < 2; ++ri) {
            struct tensor two, twi, ty;
            eg_plane *pwo = wrap_nd(ctx, &two, wo, kDLFloat, 64, 2, rows[ri], M, 0),
                     *pwi = wrap_nd(ctx, &twi, wi, kDLFloat, 64, 2, rows[ri], M, 0), *py = wrap(ctx, &ty, y, M, kDLFloat, 64);
            memcpy(wo, keep, sizeof(wo));
            memcpy(want, keep, sizeof(want));
            for (int r = 0; r < 3; ++r)
                for (int i = 0; i < M; ++i) want[r * M + i] = 2.0 * wi[r * M + i] + r;
            const int32_t slots[3] = { 0, 1, 2 };
            eg_plane* planes[3] = { pwo, pwi, py };
            struct eg_bind_desc bd;
            memset(&bd, 0, sizeof(bd));
            bd.struct_size = sizeof(bd);
            bd.n_planes = 3;
            bd.plane_slots = slots;
            bd.planes = planes;
            eg_plan* p = NULL;
            int ok = pwo && pwi && py && plan(ctx, unit, structures[si], M, 0, NULL, NULL, &p) == EG_OK &&
                     eg_bind(ctx, p, &bd) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK;
            for (int i = 0; ok && i < M; ++i) ok = y[i] == (double)M + 1000.0 * (double)M;
            check(ok && memcmp(wo, want, sizeof(wo)) == 0,
                  "wide: a kept PLANE_OUT = 2 * WIDE_IN + row over (rows, n) planes equal the plain loop (bitwise), both handles "
                  "carry the trailing extent, rows past the entry's are untouched");
            eg_plan_free(ctx, p);
            eg_plane_free(ctx, pwo);
            eg_plane_free(ctx, pwi);
            eg_plane_free(ctx, py);
        }
    /* refusals */
    struct tensor tb;
    eg_plan* p = NULL;
    int all = plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, M, 0, NULL, NULL, &p) == EG_OK;
    const int32_t one[1] = { 1 };
    struct eg_bind_desc b1;
    memset(&b1, 0, sizeof(b1));
    b1.struct_size = sizeof(b1);
    b1.n_planes = 1;
    b1.plane_slots = one;
    eg_plane* pbad = wrap_nd(ctx, &tb, wi, kDLFloat, 64, 0, 0, 0, 0);    /* no dimension */
    b1.planes = &pbad;
    all = all && pbad && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST && reason_has(ctx, "at least one dimension");
    eg_plane_free(ctx, pbad);
    pbad = wrap_nd(ctx, &tb, wo, kDLFloat, 64, 2, 3, M, 0);              /* a kept PLANE_OUT is written */
    tb.managed.flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
    const int32_t zero[1] = { 0 };
    b1.plane_slots = zero;
    b1.planes = &pbad;
    all = all && pbad && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST && reason_has(ctx, "read-only");
    eg_plane_free(ctx, pbad);
    check(all, "wide refusals: a plane without a dimension, a read-only kept PLANE_OUT, each BAD_REQUEST by name");
    check(eg_plan_free(ctx, p) == EG_OK && eg_unit_free(ctx, unit) == EG_OK, "wide plan and unit freed");
}

/* A flat wide plane longer than n: every read at e * 3 + c stays inside it (the handle carries the plane's trailing extent, not n). */
static void check_wide_flat(eg_ctx* ctx) {
    enum { N = 512, W = 3 };
    static double theta[N * W], y[N];
    eg_unit* unit = NULL;
    check(load(ctx, "widesum", 0xBB, &unit) == EG_OK, "eg_unit_load widesum (a WIDE_IN read at e * 3 + c)");
    if (unit == NULL) return;
    for (int i = 0; i < N * W; ++i) theta[i] = 0.5 * i;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    int all = 1;
    for (int si = 0; si < 2; ++si) {
        struct tensor tt, ty;
        eg_plane *pt = wrap(ctx, &tt, theta, N * W, kDLFloat, 64), *py = wrap(ctx, &ty, y, N, kDLFloat, 64);
        const int32_t slots[2] = { 0, 1 };
        eg_plane* planes[2] = { py, pt };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 2;
        bd.plane_slots = slots;
        bd.planes = planes;
        eg_plan* p = NULL;
        memset(y, 0, sizeof(y));
        all &= pt && py && plan(ctx, unit, structures[si], N, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK &&
               eg_launch(ctx, p, NULL) == EG_OK;
        for (int e = 0; e < N; ++e)    /* the closed form, from e = 0 through the e >= 171 where an n-element extent would clamp */
            all &= y[e] == 0.5 * (3.0 * e) + 10.0 * 0.5 * (3.0 * e + 1.0) + 100.0 * 0.5 * (3.0 * e + 2.0);
        eg_plan_free(ctx, p);
        eg_plane_free(ctx, pt);
        eg_plane_free(ctx, py);
    }
    check(all, "wide: a flat (1536,) plane at n = 512, W = 3 reads every member at e * 3 + c, e up to 511 (SERIAL and TEAM)");
    eg_unit_free(ctx, unit);
}

/* ---- GATHER and SHARED slots, and a host thread box ---------------------------- */

static void check_gather(eg_ctx* ctx) {
    enum { N = 40, MAXM = 12 };
    static double y[N], m[4 * MAXM], want[N];
    static const struct { const char* name; uint8_t byte; int64_t cols; } units[2] = {
        { "gathb", 0x61, 4 }, { "gatha", 0x62, 10 } };   /* m: b (4), a (n / 4) */
    eg_unit* unmasked = NULL;
    check(load(ctx, "gathn", 0x63, &unmasked) == EG_BAD_REQUEST && reason_has(ctx, "gathered without its sample mask") && reason_has(ctx, "slot 1 ('M')"),
          "gather: a GATHER slot of a launch with sample axes that states no mask is refused at load, naming the unit and the slot");
    for (int ui = 0; ui < 2; ++ui) {
        eg_unit* unit = NULL;
        const int64_t cols = units[ui].cols;
        struct tensor ty, tm, tbad;
        for (int i = 0; i < 4 * MAXM; ++i) m[i] = (double)(i % 17) * 0.25 - 1.0;
        for (int i = 0; i < N; ++i) {
            double v = 0.0, w = 1.0;
            for (int c = 0; c < 4; ++c, w *= 10.0) v += w * m[c * cols + i % cols];
            want[i] = v;
            y[i] = 0.0;
        }
        eg_plane *py = wrap(ctx, &ty, y, N, kDLFloat, 64), *pm = wrap_nd(ctx, &tm, m, kDLFloat, 64, 3, 2, 2, cols);
        const int32_t slots[2] = { 0, 1 };
        eg_plane* planes[2] = { py, pm };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 2;
        bd.plane_slots = slots;
        bd.planes = planes;
        eg_plan* p = NULL;
        int ok = py && pm && load(ctx, units[ui].name, units[ui].byte, &unit) == EG_OK &&
                 plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, N, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK &&
                 eg_launch(ctx, p, NULL) == EG_OK && memcmp(y, want, sizeof(y)) == 0;
        check(ok, "gather: a compact (2, 2, m) matrix is read at column sample % m, m the columns of the sample axes it varies along "
                  "(static axis or runtime axis), equal the plain loop (bitwise)");
        {   /* a column count other than the pattern's */
            eg_plane* pbad = wrap_nd(ctx, &tbad, m, kDLFloat, 64, 3, 2, 2, cols + 1);
            const int32_t one[1] = { 1 };
            eg_plane* bad[1] = { pbad };
            bd.n_planes = 1;
            bd.plane_slots = one;
            bd.planes = bad;
            check(pbad && eg_bind(ctx, p, &bd) == EG_BAD_REQUEST && reason_has(ctx, "is expected (m: the columns"),
                  "gather: a column count other than the sample axes' product refused BAD_REQUEST by name");
            eg_plane_free(ctx, pbad);
        }
        eg_plan_free(ctx, p);
        eg_plane_free(ctx, py);
        eg_plane_free(ctx, pm);
        eg_unit_free(ctx, unit);
    }
}

/* A broadcast vector read flat over both kept sample axes (3 x 6) is a table of 18 values: 6 are refused at bind and at the rebind of
   a bound plan, naming the count; a GATHER table that is also SHARED is refused at load. */
static void check_gather_table(eg_ctx* ctx) {
    enum { N = 36 };
    static double y[N], x18[18], x6[6];
    struct tensor ty, t18, t6;
    eg_unit* unit = NULL;
    eg_plan* p = NULL;
    eg_plane *py = wrap(ctx, &ty, y, N, kDLFloat, 64), *p18 = wrap(ctx, &t18, x18, 18, kDLFloat, 64), *p6 = wrap(ctx, &t6, x6, 6, kDLFloat, 64);
    const int32_t both[2] = { 0, 1 }, one[1] = { 1 };
    eg_plane* good[2] = { py, p18 };
    eg_plane* bad[1] = { p6 };
    struct eg_bind_desc bd;
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 1;
    bd.plane_slots = one;
    bd.planes = bad;
    int ok = py && p18 && p6 && load(ctx, "gathl", 0xEB, &unit) == EG_OK && plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, N, 0, NULL, NULL, &p) == EG_OK &&
             eg_bind(ctx, p, &bd) == EG_BAD_REQUEST && reason_has(ctx, "a table of 18 elements is expected");
    bd.n_planes = 2;
    bd.plane_slots = both;
    bd.planes = good;
    ok = ok && eg_bind(ctx, p, &bd) == EG_OK;
    bd.n_planes = 1;
    bd.plane_slots = one;
    bd.planes = bad;
    check(ok && eg_bind(ctx, p, &bd) == EG_BAD_REQUEST && reason_has(ctx, "a table of 18 elements is expected"),
          "gather: a broadcast table of 6 values for a slot that varies along both axes (18) is refused at bind and at the rebind of a bound plan, naming the count");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, p18);
    eg_plane_free(ctx, p6);
    eg_unit_free(ctx, unit);
    unit = NULL;
    check(load(ctx, "gathls", 0xEC, &unit) == EG_BAD_REQUEST && reason_has(ctx, "is GATHER (it varies along sample axes) and SHARED"),
          "gather: a GATHER table that is also SHARED contradicts itself and is refused at load");
    eg_unit_free(ctx, unit);
}

/* A gathered slot that varies along both axes (3 x 6) needs 18 columns: a 6-column plane is refused at bind and at the rebind of a bound plan. */
static void check_gather_columns(eg_ctx* ctx) {
    enum { N = 36 };
    static double y[N], m18[4 * 18], m6[4 * 6];
    struct tensor ty, t18, t6;
    eg_unit* unit = NULL;
    eg_plan* p = NULL;
    eg_plane *py = wrap(ctx, &ty, y, N, kDLFloat, 64), *p18 = wrap_nd(ctx, &t18, m18, kDLFloat, 64, 3, 2, 2, 18), *p6 = wrap_nd(ctx, &t6, m6, kDLFloat, 64, 3, 2, 2, 6);
    const int32_t both[2] = { 0, 1 }, one[1] = { 1 };
    eg_plane* good[2] = { py, p18 };
    eg_plane* bad[1] = { p6 };
    struct eg_bind_desc bd;
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 1;
    bd.plane_slots = one;
    bd.planes = bad;
    int ok = py && p18 && p6 && load(ctx, "gath18", 0xEA, &unit) == EG_OK && plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, N, 0, NULL, NULL, &p) == EG_OK &&
             eg_bind(ctx, p, &bd) == EG_BAD_REQUEST && reason_has(ctx, "(2, 2, 18) is expected");
    bd.n_planes = 2;
    bd.plane_slots = both;
    bd.planes = good;
    ok = ok && eg_bind(ctx, p, &bd) == EG_OK;
    bd.n_planes = 1;
    bd.plane_slots = one;
    bd.planes = bad;
    check(ok && eg_bind(ctx, p, &bd) == EG_BAD_REQUEST && reason_has(ctx, "(2, 2, 18) is expected"),
          "gather: a 6-column plane for a slot that varies along both axes (18 columns) is refused at bind and at the rebind of a bound plan, naming the shape");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, p18);
    eg_plane_free(ctx, p6);
    eg_unit_free(ctx, unit);
}

static void check_shared(eg_ctx* ctx) {
    enum { N = 100 };
    static double y[N], x[N], a[6];
    struct tensor ty, tx, ta;
    for (int i = 0; i < N; ++i) x[i] = (double)i * 0.5 - 3.0;
    for (int i = 0; i < 6; ++i) a[i] = 1.5 + i;
    eg_unit* unit = NULL;
    eg_plane *py = wrap(ctx, &ty, y, N, kDLFloat, 64), *px = wrap(ctx, &tx, x, N, kDLFloat, 64),
             *pa = wrap_nd(ctx, &ta, a, kDLFloat, 64, 2, 2, 2, 0);
    const int32_t slots[3] = { 0, 1, 2 };
    eg_plane* planes[3] = { py, px, pa };
    struct eg_bind_desc bd;
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 3;
    bd.plane_slots = slots;
    bd.planes = planes;
    eg_plan* p = NULL;
    int ok = py && px && pa && load(ctx, "shr", 0x66, &unit) == EG_OK &&
             plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, N, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK &&
             eg_launch(ctx, p, NULL) == EG_OK;
    for (int i = 0; ok && i < N; ++i) ok = y[i] == x[i] * a[0] + a[3];
    check(ok, "shared: a (2, 2) parameter plane with no sample axis is read flat by every sample (bitwise, N != its extent)");
    struct tensor tb;
    const int32_t two[1] = { 2 };
    int all = 1;
    const int64_t shapes[2][2] = { { 4, 0 }, { 2, 3 } };   /* flat (4,), and (2, 3) */
    for (int k = 0; k < 2; ++k) {
        eg_plane* pb = wrap_nd(ctx, &tb, a, kDLFloat, 64, k == 0 ? 1 : 2, shapes[k][0], shapes[k][1], 0);
        eg_plane* one[1] = { pb };
        struct eg_bind_desc b1 = bd;
        b1.n_planes = 1;
        b1.plane_slots = two;
        b1.planes = one;
        all = all && pb && eg_bind(ctx, p, &b1) == EG_BAD_REQUEST && reason_has(ctx, "shared parameter of its declared shape");
        eg_plane_free(ctx, pb);
    }
    check(all, "shared: a plane of another shape than the declared one refused BAD_REQUEST by name");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, pa);
    eg_unit_free(ctx, unit);
}

/* ---- a host table's sample range: the rule decided when the table is made,
 * and the range checks ---- */

/* The host table of a graph of one launch of each of the @p n plans @p plans,
 * the graph in @p g; NULL when either is refused. */
static const eagle_host_table* table_of_launches(
    eg_ctx* ctx, eg_plan* const* plans, int n, eg_graph** g)
{
    const void* table = NULL;
    *g                = NULL;
    if (eg_record_begin(ctx) != EG_OK)
        return NULL;
    int ok = 1;
    for (int i = 0; ok && i < n; ++i)
        ok = eg_launch(ctx, plans[i], NULL) == EG_OK;
    if (eg_record_end(ctx, NULL, g) != EG_OK || !ok)
        return NULL;
    return eg_graph_host_table(ctx, *g, &table) == EG_OK
        ? (const eagle_host_table*)table
        : NULL;
}

/* What a range of the first granule of @p table answers; -1 when there is no
 * table. */
static int first_granule(const eagle_host_table* table)
{
    return table != NULL ? eagle_host_table_run_range(
                               table, 0, eagle_host_table_range_granule(table))
                         : -1;
}

/* An axpb plan of @p n samples over @p y in place (y = 0.5 y + 1), HOST_TEAM;
 * NULL when refused. */
static eg_plan* axpb_in_place(
    eg_ctx* ctx, eg_unit* axpb, eg_plane* y, int64_t n)
{
    static const double a = 0.5, b = 1.0;
    eg_plan* p = NULL;
    if (y == NULL
        || plan(ctx, axpb, EG_STRUCTURE_HOST_TEAM, n, 0, NULL, NULL, &p)
            != EG_OK)
        return NULL;
    if (bind(ctx, p, y, y, &a, &b) != EG_OK) {
        eg_plan_free(ctx, p);
        return NULL;
    }
    return p;
}

/* Bind the planes @p planes to the slots 0 .. @p n - 1 of @p p. */
static eg_status bind_planes(
    eg_ctx* ctx, eg_plan* p, eg_plane* const* planes, int n)
{
    const int32_t slots[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes    = n;
    d.plane_slots = slots;
    d.planes      = planes;
    return eg_bind(ctx, p, &d);
}

/* A table of own-row launches runs a range; the range checks refuse what is not
 * whole granules inside the samples. */
static void check_table_range_plain(eg_ctx* ctx, eg_unit* axpb)
{
    enum { K = RN };
    static double whole[K], ranged[K], before[K];
    struct tensor tw, tr;
    for (int i = 0; i < K; ++i)
        whole[i] = ranged[i] = 0.25 * i - 7.0;
    eg_plane *pw = wrap(ctx, &tw, whole, K, kDLFloat, 64),
             *pr = wrap(ctx, &tr, ranged, K, kDLFloat, 64);
    eg_plan *plans_w[2], *plans_r[2];
    plans_w[0] = plans_w[1] = axpb_in_place(ctx, axpb, pw, K);
    plans_r[0] = plans_r[1] = axpb_in_place(ctx, axpb, pr, K);
    eg_graph *gw = NULL, *gr = NULL;
    const eagle_host_table *tw_
        = plans_w[0] ? table_of_launches(ctx, plans_w, 2, &gw) : NULL,
        *tr_ = plans_r[0] ? table_of_launches(ctx, plans_r, 2, &gr) : NULL;
    if (tw_ == NULL || tr_ == NULL) {
        check(0,
            "range: the tables of two launches of an in-place axpb plan are "
            "made");
        return;
    }
    /* the whole run and the same table run as four ranges, the last one ending
     * at the samples' end (4099 is no multiple of 8) */
    const long long cuts[5] = { 0, 8, 2048, 4096, K };
    int ok                  = eagle_host_table_run(tw_) == EAGLE_HOST_TABLE_OK;
    for (int k = 0; k < 4; ++k)
        ok = ok
            && eagle_host_table_run_range(tr_, cuts[k], cuts[k + 1] - cuts[k])
                == EAGLE_HOST_TABLE_OK;
    check(ok && memcmp(whole, ranged, sizeof(whole)) == 0
            && whole[0] == 0.5 * (0.5 * -7.0 + 1.0) + 1.0,
        "a table of two in-place axpb launches run as the ranges [0, 8), [8, "
        "2048), [2048, 4096), [4096, 4099) equals its whole run "
        "(the same compiled entry per sample: bitwise)");
    memcpy(before, ranged, sizeof(before));
    check(eagle_host_table_run_range(tr_, 0, 0) == EAGLE_HOST_TABLE_OK
            && eagle_host_table_run_range(tr_, 4096, 0) == EAGLE_HOST_TABLE_OK
            && memcmp(before, ranged, sizeof(before)) == 0,
        "a range of count 0 at a granule edge inside the samples is OK and "
        "runs nothing");
    const long long off[][2] = { { 4, 8 }, { 0, 12 }, { 4096, 2 }, { -8, 8 },
        { 0, -1 }, { 4104, 0 }, { 0, K + 1 }, { 4099, 0 } };
    int refused              = 1;
    for (size_t k = 0; k < sizeof(off) / sizeof(off[0]); ++k)
        refused = refused
            && eagle_host_table_run_range(tr_, off[k][0], off[k][1])
                == EAGLE_HOST_TABLE_BAD_RANGE;
    check(refused && memcmp(before, ranged, sizeof(before)) == 0,
        "a range off the granule (base 4, end 12, end 4098), negative, past "
        "the samples or starting at the last sample (not a "
        "granule edge) is refused BAD_RANGE and runs nothing");
    check(eagle_host_table_run_range(tr_, 8, LLONG_MAX - 7)
                == EAGLE_HOST_TABLE_BAD_RANGE
            && eagle_host_table_run_range(tr_, LLONG_MAX - 7, 8)
                == EAGLE_HOST_TABLE_BAD_RANGE
            && memcmp(before, ranged, sizeof(before)) == 0,
        "a count past the samples near the largest long long (base + count "
        "overflows) is refused BAD_RANGE and runs nothing");
    eg_graph_free(ctx, gw);
    eg_graph_free(ctx, gr);
    eg_plan_free(ctx, plans_w[0]);
    eg_plan_free(ctx, plans_r[0]);
    eg_plane_free(ctx, pw);
    eg_plane_free(ctx, pr);
}

/* The rule refuses a range, NOT_SAMPLE_LOCAL, for a table whose launches would
 * race or count other samples' rows. */
static void check_table_range_refused(eg_ctx* ctx, eg_unit* axpb)
{
    enum { K = 64, N = 40 };
    static double buf[K + 1], other[K], x[K];
    static uint32_t win[4];
    struct tensor tb, ts1, ts2, to, tx, tw;
    for (int i = 0; i < K; ++i)
        buf[i] = other[i] = x[i] = 0.5 * i;
    eg_graph* g       = NULL;
    eg_plan* plans[2] = { NULL, NULL };

    eg_unit* winw           = NULL;
    eg_plane *px            = wrap(ctx, &tx, x, K, kDLFloat, 64),
             *pwin          = wrap(ctx, &tw, win, 4, kDLUInt, 32);
    eg_plane* win_planes[2] = { px, pwin };
    int ok                  = load(ctx, "winw", 0xD8, &winw) == EG_OK
        && plan(ctx, winw, EG_STRUCTURE_HOST_TEAM, K, 0, NULL, NULL, &plans[0])
            == EG_OK
        && bind_planes(ctx, plans[0], win_planes, 2) == EG_OK;
    check(ok
            && first_granule(table_of_launches(ctx, plans, 1, &g))
                == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL,
        "a table of a unit whose record says CROSS_SAMPLE_WRITE refuses a "
        "range NOT_SAMPLE_LOCAL");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[0]);
    eg_plane_free(ctx, pwin);
    eg_unit_free(ctx, winw);

    eg_unit* scatp = NULL;
    static struct scat_rig rig;
    ok = load(ctx, "scatp", 0x72, &scatp) == EG_OK
        && scat_make(ctx, &rig, scatp, EG_STRUCTURE_HOST_TEAM, K);
    plans[0] = rig.plan;
    check(ok
            && first_granule(table_of_launches(ctx, plans, 1, &g))
                == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL,
        "a table of a unit with a ZEROED slot (an accumulate target) refuses a "
        "range NOT_SAMPLE_LOCAL");
    eg_graph_free(ctx, g);
    scat_free(ctx, &rig);
    eg_unit_free(ctx, scatp);

    /* the first node writes buf in place; the second binds an overlapping plane
     * to a slot that is not read at the sample's row */
    eg_plane* pbuf = wrap(ctx, &tb, buf, K, kDLFloat, 64);
    plans[0]       = axpb_in_place(ctx, axpb, pbuf, K);
    eg_unit *tick = NULL, *widesum = NULL, *shr = NULL;
    eg_plane* cell = wrap(ctx, &ts1, buf, 1, kDLInt,
        64); /* the first eight bytes of buf, as tick's int64 cell */
    ok             = plans[0] && cell && load(ctx, "tick", 0xB8, &tick) == EG_OK
        && plan(ctx, tick, EG_STRUCTURE_HOST_TEAM, K, 0, NULL, NULL, &plans[1])
            == EG_OK
        && bind_planes(ctx, plans[1], &cell, 1) == EG_OK;
    check(ok
            && first_granule(table_of_launches(ctx, plans, 2, &g))
                == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL,
        "a table whose second node reads, through a LOOKUP slot, memory its "
        "first node writes refuses a range NOT_SAMPLE_LOCAL");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[1]);
    eg_plane_free(ctx, cell);
    eg_unit_free(ctx, tick);

    eg_plane* py             = wrap(ctx, &to, other, K, kDLFloat, 64);
    eg_plane* wide_planes[2] = {
        py, pbuf
    }; /* y, and wi: the very plane the first node writes, the same view */
    ok = plans[0] && py && load(ctx, "widesum", 0xBB, &widesum) == EG_OK
        && plan(ctx, widesum, EG_STRUCTURE_HOST_TEAM, K, 0, NULL, NULL,
               &plans[1])
            == EG_OK
        && bind_planes(ctx, plans[1], wide_planes, 2) == EG_OK;
    check(ok
            && first_granule(table_of_launches(ctx, plans, 2, &g))
                == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL,
        "a table whose second node reads, through a WIDE_IN slot, the plane "
        "its first node writes (the same view) refuses a range "
        "NOT_SAMPLE_LOCAL");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[1]);
    eg_unit_free(ctx, widesum);

    eg_plane* pa            = wrap_nd(ctx, &ts2, buf + 4, kDLFloat, 64, 2, 2, 2,
        0); /* a (2, 2) shared parameter inside buf */
    eg_plane* shr_planes[3] = { py, px, pa };
    ok = plans[0] && pa && load(ctx, "shr", 0x66, &shr) == EG_OK
        && plan(ctx, shr, EG_STRUCTURE_HOST_TEAM, K, 0, NULL, NULL, &plans[1])
            == EG_OK
        && bind_planes(ctx, plans[1], shr_planes, 3) == EG_OK;
    check(ok
            && first_granule(table_of_launches(ctx, plans, 2, &g))
                == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL,
        "a table whose second node reads, through a SHARED slot, memory its "
        "first node writes refuses a range NOT_SAMPLE_LOCAL");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[1]);
    eg_plane_free(ctx, pa);
    eg_unit_free(ctx, shr);
    eg_plan_free(ctx, plans[0]);

    /* GATHER: the matrix a gathb launch reads at column sample % 4 lies inside
     * the plane the first node writes */
    eg_unit* gathb = NULL;
    struct tensor tn, tm, tyn;
    eg_plane *pn  = wrap(ctx, &tn, buf, N, kDLFloat, 64),
             *pm  = wrap_nd(ctx, &tm, buf + 8, kDLFloat, 64, 3, 2, 2, 4),
             *pyn = wrap(ctx, &tyn, other, N, kDLFloat, 64);
    eg_plane* gath_planes[2] = { pyn, pm };
    plans[0]                 = axpb_in_place(ctx, axpb, pn, N);
    ok = plans[0] && pm && load(ctx, "gathb", 0x61, &gathb) == EG_OK
        && plan(ctx, gathb, EG_STRUCTURE_HOST_TEAM, N, 0, NULL, NULL, &plans[1])
            == EG_OK
        && bind_planes(ctx, plans[1], gath_planes, 2) == EG_OK;
    check(ok
            && first_granule(table_of_launches(ctx, plans, 2, &g))
                == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL,
        "a table whose second node reads, through a GATHER slot, memory its "
        "first node writes refuses a range NOT_SAMPLE_LOCAL");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[0]);
    eg_plan_free(ctx, plans[1]);
    eg_plane_free(ctx, pn);
    eg_plane_free(ctx, pm);
    eg_plane_free(ctx, pyn);
    eg_unit_free(ctx, gathb);

    /* two shifted views of one buffer: the first node writes buf[1:], the
     * second reads buf[:-1] into other */
    static const double a = 0.5, b = 1.0;
    struct tensor th, tl;
    eg_plane *high = wrap(ctx, &th, buf + 1, K, kDLFloat, 64),
             *low  = wrap(ctx, &tl, buf, K, kDLFloat, 64);
    plans[0]       = axpb_in_place(ctx, axpb, high, K);
    ok             = plans[0] && low
        && plan(ctx, axpb, EG_STRUCTURE_HOST_TEAM, K, 0, NULL, NULL, &plans[1])
            == EG_OK
        && bind(ctx, plans[1], py, low, &a, &b) == EG_OK;
    check(ok
            && first_granule(table_of_launches(ctx, plans, 2, &g))
                == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL,
        "a table where one node writes buf[1:] and another reads buf[:-1] "
        "refuses a range NOT_SAMPLE_LOCAL");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[0]);
    eg_plan_free(ctx, plans[1]);
    eg_plane_free(ctx, high);
    eg_plane_free(ctx, low);

    /* nodes that count different samples: K and K - 8 */
    struct tensor tk;
    eg_plane* shorter = wrap(ctx, &tk, other, K - 8, kDLFloat, 64);
    plans[0]          = axpb_in_place(ctx, axpb, pbuf, K);
    plans[1]          = axpb_in_place(ctx, axpb, shorter, K - 8);
    check(plans[0] && plans[1]
            && first_granule(table_of_launches(ctx, plans, 2, &g))
                == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL,
        "a table whose nodes count different samples (64 and 56) refuses a "
        "range NOT_SAMPLE_LOCAL");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[0]);
    eg_plan_free(ctx, plans[1]);
    eg_plane_free(ctx, shorter);
    eg_plane_free(ctx, pbuf);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, px);
}

/* One caller's thread that runs one range of a table once. */
struct range_once {
    const eagle_host_table* table;
    long long base, count;
    int status;
};

static void* run_range_once(void* arg)
{
    struct range_once* r = (struct range_once*)arg;
    r->status = eagle_host_table_run_range(r->table, r->base, r->count);
    return NULL;
}

static double seconds_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* One caller's thread that runs its range of a table until told to stop or
 * until its deadline (so that a rebinding starved by the loop returns at the
 * deadline instead of never), counting how each run ended. */
struct range_loop {
    const eagle_host_table* table;
    atomic_int stop;
    double deadline;
    long long base, count;
    atomic_long ran;
    long stale, other;
};

static void* run_range_until_stopped(void* arg)
{
    struct range_loop* r = (struct range_loop*)arg;
    while (!atomic_load(&r->stop) && seconds_now() < r->deadline) {
        const int status
            = eagle_host_table_run_range(r->table, r->base, r->count);
        if (status == EAGLE_HOST_TABLE_OK)
            atomic_fetch_add(&r->ran, 1);
        else if (status == EAGLE_HOST_TABLE_STALE)
            ++r->stale;
        else
            ++r->other;
    }
    return NULL;
}

/* Ranges of one table from several caller threads at once: they equal the whole
 * run, and a rebinding is not starved by them. */
static void check_table_range_threads(eg_ctx* ctx, eg_unit* axpb)
{
    enum { K = RN, THREADS = 4, LOOPERS = 8, BINDS = 50, BIG = 1 << 20 };
    static double whole[K], ranged[K], big[BIG];
    struct tensor tw, tr;
    for (int i = 0; i < K; ++i)
        whole[i] = ranged[i] = 0.125 * i + 3.0;
    eg_plane *pw = wrap(ctx, &tw, whole, K, kDLFloat, 64),
             *pr = wrap(ctx, &tr, ranged, K, kDLFloat, 64);
    eg_plan *plans_w[2], *plans_r[2];
    plans_w[0] = plans_w[1] = axpb_in_place(ctx, axpb, pw, K);
    plans_r[0] = plans_r[1] = axpb_in_place(ctx, axpb, pr, K);
    eg_graph *gw = NULL, *gr = NULL;
    const eagle_host_table *tw_
        = plans_w[0] ? table_of_launches(ctx, plans_w, 2, &gw) : NULL,
        *tr_ = plans_r[0] ? table_of_launches(ctx, plans_r, 2, &gr) : NULL;
    if (tw_ == NULL || tr_ == NULL) {
        check(0,
            "range threads: the tables of two launches of an in-place axpb "
            "plan are made");
        return;
    }
    /* four threads, each one quarter cut on the granule (the last one ends at
     * the samples' end) */
    struct range_once once[THREADS];
    pthread_t threads[LOOPERS];
    int ok = eagle_host_table_run(tw_) == EAGLE_HOST_TABLE_OK;
    for (int k = 0; k < THREADS; ++k) {
        once[k].table = tr_;
        once[k].base  = (long long)k * 1024;
        once[k].count = k + 1 < THREADS ? 1024 : K - (long long)k * 1024;
        ok = ok && start_thread(&threads[k], run_range_once, &once[k]) == 0;
    }
    for (int k = 0; k < THREADS; ++k)
        ok = pthread_join(threads[k], NULL) == 0 && ok
            && once[k].status == EAGLE_HOST_TABLE_OK;
    check(ok && memcmp(whole, ranged, sizeof(whole)) == 0,
        "a table of own-row launches run by four threads at once on disjoint "
        "ranges equals its whole run (bitwise)");

    /* eight threads loop over their eighth of the table while another plan of
       the context is bound again and again: each eg_bind closes the context's
       gate to new runs (they answer STALE and the table stays good) and waits
       only for the runs already inside, so it returns within a bound far below
       what waiting for an idle moment takes */
    static struct range_loop loop[LOOPERS];
    struct tensor tbig;
    for (int i = 0; i < BIG; ++i)
        big[i] = 1.0;
    eg_plane* pbig        = wrap(ctx, &tbig, big, BIG, kDLFloat, 64);
    eg_plan* plans_big[1] = { axpb_in_place(ctx, axpb, pbig, BIG) };
    eg_graph* gbig        = NULL;
    const eagle_host_table* tbig_
        = plans_big[0] ? table_of_launches(ctx, plans_big, 1, &gbig) : NULL;
    ok = tbig_ != NULL;
    for (int k = 0; k < LOOPERS; ++k) {
        memset(&loop[k], 0, sizeof(loop[k]));
        loop[k].table    = tbig_;
        loop[k].deadline = seconds_now() + 5.0;
        loop[k].base     = (long long)k * (BIG / LOOPERS);
        loop[k].count    = BIG / LOOPERS;
        ok               = ok
            && start_thread(&threads[k], run_range_until_stopped, &loop[k])
                == 0;
    }
    /* the binds start once every thread runs its range in a steady loop */
    for (int k = 0; ok && k < LOOPERS; ++k)
        while (
            atomic_load(&loop[k].ran) < 100 && seconds_now() < loop[k].deadline)
            sched_yield();
    static const double a = 0.5, b = 1.0;
    double slowest = 0.0;
    for (int i = 0; ok && i < BINDS; ++i) {
        const double t0   = seconds_now();
        ok                = bind(ctx, plans_w[0], pw, pw, &a, &b) == EG_OK;
        const double took = seconds_now() - t0;
        slowest           = took > slowest ? took : slowest;
    }
    long ran = 0, other = 0;
    for (int k = 0; k < LOOPERS; ++k)
        atomic_store(&loop[k].stop, 1);
    for (int k = 0; k < LOOPERS; ++k) {
        ok = pthread_join(threads[k], NULL) == 0 && ok;
        ran += atomic_load(&loop[k].ran);
        other += loop[k].other;
    }
    printf("      %d eg_bind calls behind %d looping range threads: the "
           "slowest took %.3f ms; %ld ranges ran\n",
        BINDS, LOOPERS, slowest * 1e3, ran);
    check(ok && other == 0 && ran > 0 && slowest < 0.25,
        "eight threads looping range runs do not starve eg_bind: each of 50 "
        "binds returns within 250 ms, every run ends OK or "
        "STALE");
    eg_graph_free(ctx, gw);
    eg_graph_free(ctx, gr);
    eg_graph_free(ctx, gbig);
    eg_plan_free(ctx, plans_w[0]);
    eg_plan_free(ctx, plans_r[0]);
    eg_plan_free(ctx, plans_big[0]);
    eg_plane_free(ctx, pw);
    eg_plane_free(ctx, pr);
    eg_plane_free(ctx, pbig);
}

/* The bytes the process's heap holds in use, or -1 where the system gives no
 * such count. */
static long long heap_in_use(void)
{
#if defined(__APPLE__)
    malloc_statistics_t stats;
    malloc_zone_statistics(NULL, &stats);
    return (long long)stats.size_in_use;
#elif defined(__GLIBC__)                                                       \
    && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
    return (long long)mallinfo2().uordblks;
#else
    return -1;
#endif
}

/* A "vecs" plan of @p n samples over v (3, n), w (3, n), mm (2, 2, n), idx,
 * table and o, with s = 0.75; NULL when refused. */
static eg_plan* vecs_plan(
    eg_ctx* ctx, eg_unit* vecs, int64_t n, eg_plane* const planes[6])
{
    const int32_t plane_slots[6]  = { 0, 1, 2, 3, 4, 6 };
    const int32_t uslot           = 7;
    const eg_value_kind ukinds[1] = { EG_VALUE_REAL };
    const eg_value uvals[1]       = { { .r = 0.75 } };
    struct eg_bind_desc bd;
    memset(&bd, 0, sizeof(bd));
    bd.struct_size    = sizeof(bd);
    bd.n_planes       = 6;
    bd.plane_slots    = plane_slots;
    bd.planes         = (eg_plane**)planes;
    bd.n_uniforms     = 1;
    bd.uniform_slots  = &uslot;
    bd.uniform_kinds  = ukinds;
    bd.uniform_values = uvals;
    eg_plan* p        = NULL;
    for (int k = 0; k < 6; ++k)
        if (planes[k] == NULL)
            return NULL;
    if (plan(ctx, vecs, EG_STRUCTURE_HOST_TEAM, n, 0, NULL, NULL, &p) != EG_OK)
        return NULL;
    if (eg_bind(ctx, p, &bd) != EG_OK) {
        eg_plan_free(ctx, p);
        return NULL;
    }
    return p;
}

/* What the rule refuses when the views of a written plane match in part, what
 * it admits when no node writes a shared read, and what a refused or stale
 * table still does. */
static void check_table_range_views(eg_ctx* ctx, eg_unit* axpb)
{
    enum { K = 64, N = 40 };
    static double v[3 * K], w[3 * K], mm[4 * K], o[K], buf[3 * K],
        before[3 * K];
    static int32_t idx[K];
    for (int i = 0; i < K; ++i)
        idx[i] = i % 5;
    for (int i = 0; i < 3 * K; ++i)
        v[i] = w[i] = buf[i] = 0.25 * i;
    for (int i = 0; i < 4 * K; ++i)
        mm[i] = 0.5;
    struct tensor tv, tw, tmm, ti, to, tb, tw3;
    eg_plane *pv      = wrap_nd(ctx, &tv, v, kDLFloat, 64, 2, 3, K, 0),
             *pw      = wrap_nd(ctx, &tw, w, kDLFloat, 64, 2, 3, K, 0),
             *pmm     = wrap_nd(ctx, &tmm, mm, kDLFloat, 64, 3, 2, 2, K),
             *pi      = wrap_nd(ctx, &ti, idx, kDLInt, 32, 1, K, 0, 0),
             *po      = wrap_nd(ctx, &to, o, kDLFloat, 64, 1, K, 0, 0);
    eg_unit* vecs     = NULL;
    eg_graph* g       = NULL;
    eg_plan* plans[2] = { NULL, NULL };
    if (load(ctx, "vecs", 0x71, &vecs) != EG_OK) {
        check(0, "range views: the vecs unit loads");
        return;
    }
    /* one launch whose LOOKUP table is the very plane it writes as its output
     * o: the same view, read at a computed index */
    eg_plane* same[6] = { pv, pw, pmm, pi, po, po };
    plans[0]          = vecs_plan(ctx, vecs, K, same);
    check(plans[0]
            && first_granule(table_of_launches(ctx, plans, 1, &g))
                == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL,
        "a table whose LOOKUP slot is bound to the same view its node writes "
        "refuses a range NOT_SAMPLE_LOCAL");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[0]);

    /* the first node writes buf as (64,); the second reads buf from the same
     * base as its (3, 64) per-sample input w */
    eg_plane *pb         = wrap(ctx, &tb, buf, K, kDLFloat, 64),
             *pw3        = wrap_nd(ctx, &tw3, buf, kDLFloat, 64, 2, 3, K, 0);
    eg_plane* shifted[6] = { pv, pw3, pmm, pi, NULL, po };
    struct tensor tt;
    static double table[7];
    shifted[4] = wrap_nd(ctx, &tt, table, kDLFloat, 64, 1, 7, 0, 0);
    plans[0]   = axpb_in_place(ctx, axpb, pb, K);
    plans[1]   = vecs_plan(ctx, vecs, K, shifted);
    check(plans[0] && plans[1]
            && first_granule(table_of_launches(ctx, plans, 2, &g))
                == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL,
        "a table where one node writes a (64,) plane and another reads a (3, "
        "64) plane from the same base refuses a range "
        "NOT_SAMPLE_LOCAL");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[1]);
    eg_plane_free(ctx, shifted[4]);
    eg_plane_free(ctx, pw3);

    /* the table of the first row's refusal kind still runs whole: axpb in
     * place, then widesum reading it at e * 3 + c */
    eg_unit* widesum = NULL;
    struct tensor ty;
    static double y[K];
    eg_plane* py             = wrap(ctx, &ty, y, K, kDLFloat, 64);
    eg_plane* wide_planes[2] = { py, pb };
    int ok = plans[0] && py && load(ctx, "widesum", 0xBB, &widesum) == EG_OK
        && plan(ctx, widesum, EG_STRUCTURE_HOST_TEAM, K, 0, NULL, NULL,
               &plans[1])
            == EG_OK
        && bind_planes(ctx, plans[1], wide_planes, 2) == EG_OK;
    const eagle_host_table* refused
        = ok ? table_of_launches(ctx, plans, 2, &g) : NULL;
    ok = first_granule(refused) == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL
        && eagle_host_table_run(refused) == EAGLE_HOST_TABLE_OK;
    for (int e = 0; ok && e < K; ++e) {
        double want = 0.0, scale = 1.0;
        for (int c = 0; c < 3; ++c, scale *= 10.0) {
            const int at = 3 * e + c < K ? 3 * e + c : K - 1;
            want += scale * (0.5 * (0.25 * at) + 1.0);
        }
        ok = y[e] == want && buf[e] == 0.5 * (0.25 * e) + 1.0;
    }
    check(ok,
        "after a range is refused NOT_SAMPLE_LOCAL, the whole run of the same "
        "table runs and gives the plain loop's values "
        "(axpb, then widesum reading it, bitwise)");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[1]);
    eg_unit_free(ctx, widesum);

    /* a stale table's range runs nothing */
    const eagle_host_table* stale = table_of_launches(ctx, plans, 1, &g);
    static const double a = 0.5, b = 1.0;
    ok = stale != NULL && first_granule(stale) == EAGLE_HOST_TABLE_OK
        && bind(ctx, plans[0], pb, pb, &a, &b) == EG_OK;
    memcpy(before, buf, sizeof(buf));
    check(ok
            && eagle_host_table_run_range(stale, 0, K) == EAGLE_HOST_TABLE_STALE
            && memcmp(before, buf, sizeof(buf)) == 0,
        "a range of a stale table answers STALE and leaves its plane "
        "unchanged");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[0]);

    /* (8, -8): base on a granule edge, a negative count whose end would be a
     * granule edge */
    plans[0] = axpb_in_place(ctx, axpb, pb, K);
    const eagle_host_table* plain
        = plans[0] ? table_of_launches(ctx, plans, 1, &g) : NULL;
    memcpy(before, buf, sizeof(buf));
    check(plain
            && eagle_host_table_run_range(plain, 8, -8)
                == EAGLE_HOST_TABLE_BAD_RANGE
            && memcmp(before, buf, sizeof(buf)) == 0,
        "a range (8, -8) is refused BAD_RANGE and runs nothing");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, plans[0]);
    eg_plane_free(ctx, pb);
    eg_plane_free(ctx, py);

    /* two launches reading one GATHER matrix no node writes: the range runs and
     * equals the whole run */
    eg_unit* gathb = NULL;
    static double ya[N], yr[N], m[16];
    for (int i = 0; i < 16; ++i)
        m[i] = 0.125 * i - 0.5;
    struct tensor tya, tyr, tm;
    eg_plane *pya             = wrap(ctx, &tya, ya, N, kDLFloat, 64),
             *pyr             = wrap(ctx, &tyr, yr, N, kDLFloat, 64),
             *pm              = wrap_nd(ctx, &tm, m, kDLFloat, 64, 3, 2, 2, 4);
    eg_plane *whole_planes[2] = { pya, pm }, *ranged_planes[2] = { pyr, pm };
    eg_plan *pa = NULL, *pr = NULL;
    ok = pya && pyr && pm && load(ctx, "gathb", 0x61, &gathb) == EG_OK
        && plan(ctx, gathb, EG_STRUCTURE_HOST_TEAM, N, 0, NULL, NULL, &pa)
            == EG_OK
        && plan(ctx, gathb, EG_STRUCTURE_HOST_TEAM, N, 0, NULL, NULL, &pr)
            == EG_OK
        && bind_planes(ctx, pa, whole_planes, 2) == EG_OK
        && bind_planes(ctx, pr, ranged_planes, 2) == EG_OK;
    eg_plan *twice_a[2] = { pa, pa }, *twice_r[2] = { pr, pr };
    eg_graph *ga = NULL, *gr = NULL;
    const eagle_host_table *ta
        = ok ? table_of_launches(ctx, twice_a, 2, &ga) : NULL,
        *tr = ok ? table_of_launches(ctx, twice_r, 2, &gr) : NULL;
    ok      = ta && tr && eagle_host_table_run(ta) == EAGLE_HOST_TABLE_OK
        && eagle_host_table_run_range(tr, 0, 8) == EAGLE_HOST_TABLE_OK
        && eagle_host_table_run_range(tr, 8, N - 8) == EAGLE_HOST_TABLE_OK;
    check(ok && memcmp(ya, yr, sizeof(ya)) == 0 && ya[1] != 0.0,
        "a table of two launches reading one GATHER matrix that no node writes "
        "runs the ranges [0, 8), [8, 40) and equals its "
        "whole run (bitwise)");
    eg_graph_free(ctx, ga);
    eg_graph_free(ctx, gr);
    eg_plan_free(ctx, pa);
    eg_plan_free(ctx, pr);
    eg_plane_free(ctx, pya);
    eg_plane_free(ctx, pyr);
    eg_plane_free(ctx, pm);
    eg_unit_free(ctx, gathb);
    eg_plane_free(ctx, pv);
    eg_plane_free(ctx, pw);
    eg_plane_free(ctx, pmm);
    eg_plane_free(ctx, pi);
    eg_plane_free(ctx, po);
    eg_unit_free(ctx, vecs);
}

/* Whether heap_in_use sees an allocation (a sanitizer's own allocator may count
 * none). */
static int heap_counts_allocations(void)
{
    const long long before = heap_in_use();
    char* volatile block   = (char*)malloc(1 << 20);
    const int counted
        = before >= 0 && block != NULL && heap_in_use() - before >= (1 << 20);
    free(block);
    return counted;
}

/* A graph rebound and tabled again and again keeps one live table and, of every
 * stale one, only its head. */
static void check_table_stale_heads(eg_ctx* ctx, eg_unit* axpb)
{
    enum { K = 64, LAUNCHES = 64, REBUILDS = 1000 };
    static double y[K];
    struct tensor ty;
    for (int i = 0; i < K; ++i)
        y[i] = 1.0;
    eg_plane* py = wrap(ctx, &ty, y, K, kDLFloat, 64);
    eg_plan* p   = axpb_in_place(ctx, axpb, py, K);
    eg_plan* plans[LAUNCHES];
    for (int i = 0; i < LAUNCHES; ++i)
        plans[i] = p;
    eg_graph* g = NULL;
    const eagle_host_table* first
        = p ? table_of_launches(ctx, plans, LAUNCHES, &g) : NULL;
    if (first == NULL) {
        check(0, "stale heads: the table of 64 launches is made");
        return;
    }
    static const double a = 0.5, b = 1.0;
    /* one rebuild first, so that the vector of heads and the context's own
     * records have grown before the count starts */
    const void* fresh = NULL;
    int ok            = bind(ctx, p, py, py, &a, &b) == EG_OK
        && eg_graph_host_table(ctx, g, &fresh) == EG_OK;
    const long long before = heap_in_use();
    for (int i = 0; ok && i < REBUILDS; ++i)
        ok = bind(ctx, p, py, py, &a, &b) == EG_OK
            && eg_graph_host_table(ctx, g, &fresh) == EG_OK;
    const long long grown = heap_in_use() - before;
    check(ok && eagle_host_table_run(first) == EAGLE_HOST_TABLE_STALE
            && eagle_host_table_run_range(first, 0, 8) == EAGLE_HOST_TABLE_STALE
            && eagle_host_table_run((const eagle_host_table*)fresh)
                == EAGLE_HOST_TABLE_OK,
        "after a thousand rebinds and rebuilds the first table's pointer still "
        "answers STALE to run and run_range, and the newest "
        "table runs");
    if (!heap_counts_allocations()) {
        printf("SKIP  stale heads: this build gives no count of the heap in "
               "use, so the freed arrays are not measured\n");
    } else {
        printf("      %d rebuilds of a table of %d launches grew the heap by "
               "%lld bytes\n",
            REBUILDS, LAUNCHES, grown);
        /* a table of 64 launches holds several kilobytes of arrays; a head is a
         * few dozen bytes and a pointer */
        check(ok && grown < (long long)REBUILDS * 256,
            "a graph rebound and tabled a thousand times keeps one live table "
            "and a thousand heads: a rebuilt table frees the old "
            "table's arrays (the heap grows by less than 256 bytes a rebuild)");
    }
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, py);
}

/* The box unit over n = 100 lanes (27 threads) under @p desc: y, or NULL when the plan is refused. */
static eg_status box_run(eg_ctx* ctx, eg_unit* unit, const struct eg_plan_desc* desc, double* x, double* y) {
    struct tensor ty, tx;
    eg_plane *py = wrap(ctx, &ty, y, 100, kDLFloat, 64), *px = wrap(ctx, &tx, x, 100, kDLFloat, 64);
    const int32_t slots[2] = { 0, 1 };
    eg_plane* planes[2] = { py, px };
    struct eg_bind_desc bd;
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 2;
    bd.plane_slots = slots;
    bd.planes = planes;
    struct eg_plan_desc d = *desc;
    d.unit = unit;
    eg_plan* p = NULL;
    eg_status s = py && px ? eg_plan_new(ctx, &d, &p) : EG_FAULT;
    if (s == EG_OK) s = eg_bind(ctx, p, &bd);
    if (s == EG_OK) s = eg_launch(ctx, p, NULL);
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, px);
    return s;
}

/* A thread box's partitions count threads: explicit ones and the even split equal the whole-range result bitwise. */
static void check_box_partitions(eg_ctx* ctx, eg_unit* unit) {
    static double x[100], y[100], whole[100];
    for (int i = 0; i < 100; ++i) x[i] = (double)i * 0.25 - 9.0;
    struct eg_plan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_samples = 100;
    int all = 1;
    for (int si = 0; si < 2; ++si) {
        d.structure = si == 0 ? EG_STRUCTURE_HOST_SERIAL : EG_STRUCTURE_HOST_TEAM;
        for (int i = 0; i < 100; ++i) whole[i] = -5.0;
        all &= box_run(ctx, unit, &d, x, whole) == EG_OK;
        const int64_t one_base[1] = { 0 }, one_count[1] = { 27 };
        const int64_t three_base[3] = { 0, 9, 18 }, three_count[3] = { 9, 9, 9 };
        const int64_t gap_base[2] = { 3, 20 }, gap_count[2] = { 17, 7 };
        const struct { int64_t n; const int64_t *base, *count; uint32_t flags; } cases[4] = {
            { 1, one_base, one_count, 0 }, { 3, three_base, three_count, 0 }, { 3, NULL, NULL, EG_PLAN_SPLIT_EVENLY },
            { 4, NULL, NULL, EG_PLAN_SPLIT_EVENLY } };
        for (int c = 0; c < 4; ++c) {
            d.n_partitions = cases[c].n, d.part_base = cases[c].base, d.part_count = cases[c].count, d.flags = cases[c].flags;
            for (int i = 0; i < 100; ++i) y[i] = -5.0;
            all &= box_run(ctx, unit, &d, x, y) == EG_OK && memcmp(y, whole, sizeof(y)) == 0;
        }
        d.n_partitions = 2, d.part_base = gap_base, d.part_count = gap_count, d.flags = 0;     /* threads [3, 20) and [20, 27) only */
        for (int i = 0; i < 100; ++i) y[i] = -5.0;
        all &= box_run(ctx, unit, &d, x, y) == EG_OK;
        int served = 0;
        for (int i = 0; i < 100; ++i) {
            const int th = (i / 12) * 3 + (i % 12) % 3;       /* the lane's thread */
            served += th >= 3;
            all &= y[i] == (th >= 3 ? whole[i] : -5.0);
        }
        all &= served > 0 && served < 100;
        d.flags = 0, d.n_partitions = 0, d.part_base = d.part_count = NULL;
    }
    check(all, "box: 1 and 3 explicit thread partitions, and EG_PLAN_SPLIT_EVENLY into 3 and 4, equal the whole-range result bitwise "
               "(a partial range runs only its threads; SERIAL and TEAM)");
    eg_plan* p = NULL;
    d.structure = EG_STRUCTURE_HOST_TEAM, d.unit = unit;
    const int64_t over_base[1] = { 0 }, over_count[1] = { 28 }, late_base[1] = { 27 }, late_count[1] = { 1 };
    d.n_partitions = 1, d.part_base = over_base, d.part_count = over_count;
    check(eg_plan_new(ctx, &d, &p) == EG_BAD_REQUEST && reason_has(ctx, "thread range [0, 27)") && reason_has(ctx, "4 lanes per thread, stride 3"),
          "box: a thread partition past the thread total refused BAD_REQUEST, naming the unit, t, stride and the total");
    d.part_base = late_base, d.part_count = late_count;
    check(eg_plan_new(ctx, &d, &p) == EG_BAD_REQUEST && reason_has(ctx, "thread range [0, 27)"), "box: a thread partition starting at the total refused BAD_REQUEST");
    const int64_t lap_base[2] = { 0, 4 }, lap_count[2] = { 5, 5 };
    d.n_partitions = 2, d.part_base = lap_base, d.part_count = lap_count;
    check(eg_plan_new(ctx, &d, &p) == EG_BAD_REQUEST && reason_has(ctx, "overlap"), "box: overlapping thread partitions refused BAD_REQUEST");
}

/* EG_PLAN_SPLIT_EVENLY cuts a range as eagle's Python plan does; its refusals by name. */
static void check_even_split(eg_ctx* ctx) {
    void* lib = dlopen(library_path, RTLD_LAZY | RTLD_NOLOAD);
    int64_t* spans = lib ? (int64_t*)dlsym(lib, "fixture_spans") : NULL;
    int64_t* span_n = lib ? (int64_t*)dlsym(lib, "fixture_span_n") : NULL;
    if (lib != NULL) dlclose(lib);    /* the unit loaded next holds the library: the addresses stay valid */
    eg_unit* unit = NULL;
    check(spans != NULL && span_n != NULL && load(ctx, "spans", 0xB9, &unit) == EG_OK, "eg_unit_load spans");
    if (spans == NULL || span_n == NULL || unit == NULL) return;
    /* the Python plan's (n, parts) splits: ceil(remaining / left) each, the remainder spread early; empty parts launch nothing */
    static const int64_t want_10_3[] = { 0, 4, 4, 3, 7, 3 };
    static const int64_t want_7_7[] = { 0, 1, 1, 1, 2, 1, 3, 1, 4, 1, 5, 1, 6, 1 };
    static const int64_t want_1_4[] = { 0, 1 };
    const struct { int64_t n, parts, calls; const int64_t* want; } cases[3] = {
        { 10, 3, 3, want_10_3 }, { 7, 7, 7, want_7_7 }, { 1, 4, 1, want_1_4 } };
    int all = 1;
    for (int c = 0; c < 3; ++c) {
        int64_t cell = 0;
        struct tensor t;
        eg_plane* pc = wrap(ctx, &t, &cell, 1, kDLInt, 64);
        struct eg_plan_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.unit = unit;
        d.structure = EG_STRUCTURE_HOST_SERIAL;
        d.n_samples = cases[c].n;
        d.n_partitions = cases[c].parts;
        d.flags = EG_PLAN_SPLIT_EVENLY;
        eg_plan* p = NULL;
        const int32_t slot = 0;
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 1;
        bd.plane_slots = &slot;
        bd.planes = &pc;
        *span_n = 0;
        uint64_t tiles = 0;
        all &= pc && eg_plan_new(ctx, &d, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK && eg_launch(ctx, p, &tiles) == EG_OK &&
               *span_n == cases[c].calls && tiles == (uint64_t)cases[c].calls &&
               memcmp(spans, cases[c].want, 2 * sizeof(int64_t) * (size_t)cases[c].calls) == 0;
        eg_plan_free(ctx, p);
        eg_plane_free(ctx, pc);
    }
    check(all, "EG_PLAN_SPLIT_EVENLY: the bases and counts of the Python plan's even split for (n, parts) = (10, 3), (7, 7), (1, 4)");
    eg_plan* p = NULL;
    const int64_t base[1] = { 0 }, count[1] = { 4 };
    struct eg_plan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.unit = unit;
    d.structure = EG_STRUCTURE_HOST_SERIAL;
    d.n_samples = 10;
    d.flags = EG_PLAN_SPLIT_EVENLY;
    d.n_partitions = 1, d.part_base = base, d.part_count = count;
    check(eg_plan_new(ctx, &d, &p) == EG_BAD_REQUEST && reason_has(ctx, "takes no part_base or part_count"),
          "EG_PLAN_SPLIT_EVENLY with part_base and part_count refused BAD_REQUEST by name");
    d.part_base = d.part_count = NULL;
    d.n_partitions = 0;
    check(eg_plan_new(ctx, &d, &p) == EG_BAD_REQUEST && reason_has(ctx, "needs n_partitions >= 1"),
          "EG_PLAN_SPLIT_EVENLY with n_partitions 0 refused BAD_REQUEST by name");
    d.flags = 1u << 1, d.n_partitions = 1;
    check(eg_plan_new(ctx, &d, &p) == EG_BAD_REQUEST && reason_has(ctx, "unknown bits"), "an unknown plan flag bit refused BAD_REQUEST");
    eg_unit_free(ctx, unit);
}

static void check_box(eg_ctx* ctx) {
    void* lib = dlopen(library_path, RTLD_LAZY | RTLD_NOLOAD);
    int64_t* threads_run = lib ? (int64_t*)dlsym(lib, "fixture_box_threads") : NULL;
    if (lib != NULL) dlclose(lib);    /* the unit loaded next holds the library: the address stays valid */
    eg_unit* unit = NULL;
    check(threads_run != NULL && load(ctx, "boxed", 0x64, &unit) == EG_OK, "eg_unit_load boxed (a thread box of 4 lanes 3 apart)");
    if (threads_run == NULL || unit == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int64_t sizes[4] = { 1, 12, 1000, 1001 };
    int all = 1;
    for (int si = 0; si < 2; ++si)
        for (int zi = 0; zi < 4; ++zi) {
            enum { MAXN = 1001 };
            static double x[MAXN], y[MAXN];
            const int64_t n = sizes[zi];
            struct tensor ty, tx;
            for (int64_t i = 0; i < n; ++i) x[i] = (double)i * 0.25 - 9.0, y[i] = -5.0;
            eg_plane *py = wrap(ctx, &ty, y, n, kDLFloat, 64), *px = wrap(ctx, &tx, x, n, kDLFloat, 64);
            const int32_t slots[2] = { 0, 1 };
            eg_plane* planes[2] = { py, px };
            struct eg_bind_desc bd;
            memset(&bd, 0, sizeof(bd));
            bd.struct_size = sizeof(bd);
            bd.n_planes = 2;
            bd.plane_slots = slots;
            bd.planes = planes;
            eg_plan* p = NULL;
            eg_host_threads(ctx, 3);
            *threads_run = 0;
            all &= py && px && plan(ctx, unit, structures[si], n, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK &&
                   eg_launch(ctx, p, NULL) == EG_OK;
            all &= *threads_run == (n + 11) / 12 * 3;          /* ceil(n / (4 * 3)) * 3 threads */
            for (int64_t i = 0; i < n; ++i) all &= y[i] == 2.0 * x[i] + 1.0;
            eg_plan_free(ctx, p);
            eg_plane_free(ctx, py);
            eg_plane_free(ctx, px);
        }
    check(all, "box: ceil(n / (T * stride)) * stride threads run, and every lane is served once (y = 2x + 1 for n = 1, 12, 1000, 1001, "
               "SERIAL and TEAM)");
    check_box_partitions(ctx, unit);
    eg_unit* bad = NULL;
    check(load(ctx, "boxbad", 0x65, &bad) == EG_BAD_REQUEST && reason_has(ctx, "target 'host' box needs"),
          "box: a thread box of fewer than 2 lanes refused BAD_REQUEST by name");
    eg_unit_free(ctx, unit);
}

/* the sequential loop: the first sample of the smallest non-NaN value; sample n and NaN when none */
static void pos_oracle(const double* x, int64_t n, double* value, int64_t* sample) {
    *value = 0.0 / 0.0;
    *sample = n;
    for (int64_t i = 0; i < n; ++i)
        if (x[i] == x[i] && (*sample == n || x[i] < *value)) *value = x[i], *sample = i;
}

/* a minimum cell and the cell of its position, folded from rows of 4 samples that carry (value, sample): equal to the sequential loop */
static void check_cell_position(eg_ctx* ctx) {
    static double x[20000];
    eg_unit* unit = NULL;
    check(load(ctx, "cellpos", 0xF1, &unit) == EG_OK, "eg_unit_load a unit with a minimum cell and its position cell");
    if (unit == NULL) return;
    static const int64_t sizes[] = { 1, 4, 5, 10, 1000, 16384, 20000 };
    static const char* const words[] = { "ties", "a NaN in every third sample", "all NaN" };
    const int threads[3] = { 1, 4, 0 };
    for (int kind = 0; kind < 3; ++kind) {
        int ok = 1;
        for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
            const int64_t n = sizes[si];
            for (int64_t i = 0; i < n; ++i)
                x[i] = kind == 2 ? 0.0 / 0.0 : (kind == 1 && i % 3 == 0 ? 0.0 / 0.0 : (double)((i * 37) % 11) + 2.0);
            double want;
            int64_t sample;
            pos_oracle(x, n, &want, &sample);
            for (int t = 0; t < 3; ++t) {
                double lo = -1.0, at = -1.0;
                struct tensor tx, tl, ta;
                eg_plane* planes[3] = { wrap(ctx, &tl, &lo, 1, kDLFloat, 64), wrap(ctx, &ta, &at, 1, kDLFloat, 64), wrap(ctx, &tx, x, n, kDLFloat, 64) };
                const int32_t slots[3] = { 0, 1, 2 };
                struct eg_bind_desc bd;
                memset(&bd, 0, sizeof(bd));
                bd.struct_size = sizeof(bd);
                bd.n_planes = 3;
                bd.plane_slots = slots;
                bd.planes = planes;
                eg_plan* p = NULL;
                eg_host_threads(ctx, threads[t]);
                ok = ok && planes[0] && planes[1] && planes[2] && plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, n, 0, NULL, NULL, &p) == EG_OK &&
                     eg_bind(ctx, p, &bd) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && at == (double)sample &&
                     (want != want ? lo != lo : lo == want);
                eg_host_threads(ctx, 0);
                eg_plan_free(ctx, p);
                for (int k = 0; k < 3; ++k) eg_plane_free(ctx, planes[k]);
            }
        }
        char what[200];
        snprintf(what, sizeof(what), "cells: a minimum and its position folded from rows of 4 samples over 1 to 20000 samples with %s equal the sequential loop at 1 thread, 4 and the default", words[kind]);
        check(ok, what);
    }
    eg_unit_free(ctx, unit);
}

/* cell rows of 4 samples folded by their op, and a keyed accumulate with an eagle-made companion folded after each launch */
static void check_made(eg_ctx* ctx) {
    static double x[10], tot[1], mx[1], acc[4], xk[12];
    eg_unit* cellsum = NULL;
    struct tensor tx, tt, tm, ta, tk;
    eg_unit *cells = NULL, *keyed = NULL, *bad = NULL;
    check(load(ctx, "cells", 0x67, &cells) == EG_OK && load(ctx, "keyed", 0x68, &keyed) == EG_OK, "eg_unit_load cells and keyed");
    check(load(ctx, "keyedbad", 0x69, &bad) == EG_NOT_WRITTEN && reason_has(ctx, "has no fold entry in the records this runtime reads"),
          "companion: a unit whose companion has no fold entry in the records the runtime reads refused NOT_WRITTEN by name");
    check(load(ctx, "cellsum", 0x6a, &cellsum) == EG_NOT_WRITTEN && reason_has(ctx, "compensation slot is not stated"),
          "cells: a SUM cell, whose compensation slot the meta does not state, refused NOT_WRITTEN by name");
    if (cells == NULL || keyed == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_TEAM, EG_STRUCTURE_HOST_SERIAL };
    int all = 1;
    for (int si = 0; si < 2; ++si) {
        eg_plane *px = wrap(ctx, &tx, x, 10, kDLFloat, 64), *pt = wrap(ctx, &tt, tot, 1, kDLFloat, 64),
                 *pm = wrap(ctx, &tm, mx, 1, kDLFloat, 64);
        const int32_t slots[3] = { 2, 0, 1 };
        eg_plane* planes[3] = { px, pt, pm };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 3;
        bd.plane_slots = slots;
        bd.planes = planes;
        eg_plan* p = NULL;
        tot[0] = mx[0] = -1.0;
        for (int i = 0; i < 10; ++i) x[i] = (double)(i + 1);
        all &= px && pt && pm && plan(ctx, cells, structures[si], 10, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK &&
               eg_launch(ctx, p, NULL) == EG_OK;
        all &= tot[0] == 1.0 && mx[0] == 10.0;          /* the min of the row minima 1, 5, 9; the max of the row maxima 4, 8, 10 */
        for (int i = 0; i < 10; ++i) x[i] = (double)(2 * i + 2);
        all &= eg_launch(ctx, p, NULL) == EG_OK && tot[0] == 2.0 && mx[0] == 20.0;    /* a second launch refolds the rows */
        eg_plan_free(ctx, p);
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, pt);
        eg_plane_free(ctx, pm);
    }
    check(all, "cells: rows of 4 samples folded into the cells by their op after each launch (MIN 1, MAX 10; "
               "again 2 and 20; SERIAL and TEAM)");
    {    /* the caller frees its references once the plan holds the planes: the folds read the plan's own cell planes */
        eg_plane *px = wrap(ctx, &tx, x, 10, kDLFloat, 64), *pt = wrap(ctx, &tt, tot, 1, kDLFloat, 64), *pm = wrap(ctx, &tm, mx, 1, kDLFloat, 64);
        const int32_t slots[3] = { 2, 0, 1 };
        eg_plane* planes[3] = { px, pt, pm };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 3;
        bd.plane_slots = slots;
        bd.planes = planes;
        eg_plan *p = NULL, *other = NULL;
        tot[0] = mx[0] = -1.0;
        for (int i = 0; i < 10; ++i) x[i] = (double)(i + 1);
        int ok = px && pt && pm && plan(ctx, cells, EG_STRUCTURE_HOST_TEAM, 10, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK &&
                 eg_plane_free(ctx, px) == EG_OK && eg_plane_free(ctx, pt) == EG_OK && eg_plane_free(ctx, pm) == EG_OK;
        const eg_status first = ok ? eg_launch(ctx, p, NULL) : EG_FAULT;
        if (ok && first != EG_OK) {
            char buf[512];
            size_t len = 0;
            if (eg_error(ctx, buf, sizeof(buf), &len) == EG_OK) printf("      eg_launch: %s\n", buf);
        }
        ok = ok && first == EG_OK && tot[0] == 1.0 && mx[0] == 10.0;
        for (int i = 0; i < 10; ++i) x[i] = (double)(2 * i + 2);
        ok = ok && eg_launch(ctx, p, NULL) == EG_OK && tot[0] == 2.0 && mx[0] == 20.0;
        check(ok && tx.deleted + tt.deleted + tm.deleted == 0,
              "cells: a plan whose caller freed its references to the bound planes folds its cells into them (MIN 1, MAX 10; again 2 and "
              "20); no deleter has run");
        check(plan(ctx, cells, EG_STRUCTURE_HOST_TEAM, 10, 0, NULL, NULL, &other) == EG_OK && eg_bind(ctx, other, &bd) == EG_BAD_REQUEST &&
                  reason_has(ctx, "freed by the caller"),
              "cells: the caller's eg_bind of a plane it freed is still refused BAD_REQUEST by name while another plan holds it");
        eg_plan_free(ctx, other);
        eg_plan_free(ctx, p);
        check(tx.deleted == 1 && tt.deleted == 1 && tm.deleted == 1, "cells: eg_plan_free runs each freed plane's deleter once");
    }
    {
        double two[2] = { 0.0, 0.0 };
        eg_plane *px = wrap(ctx, &tx, x, 10, kDLFloat, 64), *pt = wrap(ctx, &tt, tot, 1, kDLFloat, 64),
                 *p2 = wrap(ctx, &tm, two, 2, kDLFloat, 64);
        eg_plan* p = NULL;
        const int64_t base[1] = { 2 }, count[1] = { 4 };
        const int32_t s1[2] = { 2, 0 }, s_two[1] = { 0 };
        eg_plane* both[2] = { px, pt };
        eg_plane* one_two[1] = { p2 };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 2;
        bd.plane_slots = s1;
        bd.planes = both;
        int ok = px && pt && p2 && plan(ctx, cells, EG_STRUCTURE_HOST_TEAM, 10, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK;
        ok = ok && eg_launch(ctx, p, NULL) == EG_BAD_REQUEST && reason_has(ctx, "'mx') is unbound");
        check(ok, "cells: a cell the caller left unbound refused BAD_REQUEST by name at the launch");
        bd.n_planes = 1;
        bd.plane_slots = s_two;
        bd.planes = one_two;
        ok = eg_bind(ctx, p, &bd) == EG_BAD_REQUEST && reason_has(ctx, "shape (1,)");
        check(ok, "cells: a cell of another shape than (1,) refused BAD_REQUEST by name");
        eg_plan* q = NULL;
        check(plan(ctx, cells, EG_STRUCTURE_HOST_TEAM, 10, 1, base, count, &q) == EG_BAD_REQUEST && reason_has(ctx, "rows of 4"),
              "cells: a partition that starts inside a row refused BAD_REQUEST by name");
        /* the even split counts the range in rows, so every part starts on a row and the cells are those of the uncut run */
        int even = 1;
        for (int parts = 2; parts <= 7 && even; parts += (parts == 3 ? 4 : 1)) {
            double mx2[1] = { -1.0 };
            struct tensor tm2;
            eg_plane* pm2 = wrap(ctx, &tm2, mx2, 1, kDLFloat, 64);
            const int32_t s3[3] = { 2, 0, 1 };
            eg_plane* three[3] = { px, pt, pm2 };
            struct eg_plan_desc pd;
            eg_plan* e = NULL;
            memset(&pd, 0, sizeof(pd));
            pd.struct_size = sizeof(pd);
            pd.unit = cells;
            pd.structure = EG_STRUCTURE_HOST_TEAM;
            pd.n_samples = 10;
            pd.n_partitions = parts;
            pd.flags = EG_PLAN_SPLIT_EVENLY;
            bd.n_planes = 3;
            bd.plane_slots = s3;
            bd.planes = three;
            tot[0] = -1.0;
            for (int i = 0; i < 10; ++i) x[i] = (double)(i + 1);
            even = pm2 && eg_plan_new(ctx, &pd, &e) == EG_OK && eg_bind(ctx, e, &bd) == EG_OK && eg_launch(ctx, e, NULL) == EG_OK &&
                   tot[0] == 1.0 && mx2[0] == 10.0;
            eg_plan_free(ctx, e);
            eg_plane_free(ctx, pm2);
        }
        check(even, "cells: EG_PLAN_SPLIT_EVENLY into 2, 3 and 7 parts of 10 samples in rows of 4 cuts on rows, the parts past the last row empty, and "
                    "folds the cells of the uncut run (MIN 1, MAX 10)");
        eg_plan_free(ctx, p);
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, pt);
        eg_plane_free(ctx, p2);
    }
    all = 1;
    for (int si = 0; si < 2; ++si) {
        eg_plane *px = wrap(ctx, &tk, xk, 12, kDLFloat, 64), *pa = wrap_nd(ctx, &ta, acc, kDLFloat, 64, 1, 3, 0, 0);
        const int32_t slots[2] = { 2, 0 };
        eg_plane* planes[2] = { px, pa };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 2;
        bd.plane_slots = slots;
        bd.planes = planes;
        eg_plan* p = NULL;
        for (int i = 0; i < 12; ++i) xk[i] = (double)(i + 1);
        acc[0] = acc[1] = acc[2] = 0.0, acc[3] = 99.0;
        all &= px && pa && plan(ctx, keyed, structures[si], 12, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK &&
               eg_launch(ctx, p, NULL) == EG_OK;
        for (int k = 0; k < 3; ++k) all &= acc[k] == (double)(16 * k + 10) + 2.0;    /* the fold added the companion's 4 x 0.5 */
        all &= eg_launch(ctx, p, NULL) == EG_OK;
        for (int k = 0; k < 3; ++k) all &= acc[k] == 2.0 * (double)(16 * k + 10) + 4.125;   /* + 4 x 0.5 on the residual 0.125 the fold left */
        all &= acc[3] == 99.0;                                                          /* the fold stays inside the target */
        eg_plan_free(ctx, p);
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, pa);
    }
    check(all, "companion: eagle makes the zeroed companion with the target, runs the unit's fold entry over the target's 3 slots after each "
               "launch (SERIAL and TEAM, two launches, the 4th element untouched)");
    {
        eg_plane *px = wrap(ctx, &tk, xk, 12, kDLFloat, 64), *pa = wrap(ctx, &ta, acc, 4, kDLFloat, 64);
        const int32_t slots[2] = { 2, 0 };
        eg_plane* planes[2] = { px, pa };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 2;
        bd.plane_slots = slots;
        bd.planes = planes;
        eg_plan* p = NULL;
        check(px && pa && plan(ctx, keyed, EG_STRUCTURE_HOST_TEAM, 12, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_BAD_REQUEST &&
                  reason_has(ctx, "the unit's named axis has 3"),
              "companion: a plane whose key axis is not the sample axis's extent (4, not 12 / 4) refused BAD_REQUEST by name");
        eg_plan_free(ctx, p);
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, pa);
    }
    eg_unit_free(ctx, cells);
    eg_unit_free(ctx, keyed);
}

/* eg_clear: an output and its eagle-made companion restart together; every refusal by status and reason. */
static void check_clear(eg_ctx* ctx, eg_unit* axpb) {
    static double x[12], acc[4], y[8], xs[8];
    struct tensor tx, ta, ty, txs;
    eg_unit* keyed = NULL;
    check(load(ctx, "keyed", 0x68, &keyed) == EG_OK, "eg_unit_load keyed for eg_clear");
    if (keyed == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    int all = 1;
    for (int si = 0; si < 2; ++si) {
        eg_plane *px = wrap(ctx, &tx, x, 12, kDLFloat, 64), *pa = wrap_nd(ctx, &ta, acc, kDLFloat, 64, 1, 3, 0, 0);
        const int32_t slots[2] = { 2, 0 }, out[1] = { 0 };
        eg_plane* planes[2] = { px, pa };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 2;
        bd.plane_slots = slots;
        bd.planes = planes;
        eg_plan* p = NULL;
        for (int i = 0; i < 12; ++i) x[i] = (double)(i + 1);
        acc[0] = acc[1] = acc[2] = 0.0, acc[3] = 99.0;
        all &= px && pa && plan(ctx, keyed, structures[si], 12, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK &&
               eg_launch(ctx, p, NULL) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK;
        all &= eg_clear(ctx, p, 1, out) == EG_OK;
        for (int k = 0; k < 3; ++k) all &= acc[k] == 0.0;
        all &= acc[3] == 99.0;    /* the plane ends at its third element */
        all &= eg_launch(ctx, p, NULL) == EG_OK;
        /* the values of the first launch of a fresh plan (a companion left at 0.125 would add 0.125 x 3 elements' worth) */
        for (int k = 0; k < 3; ++k) all &= acc[k] == (double)(16 * k + 10) + 2.0;
        all &= eg_clear(ctx, p, 0, NULL) == EG_OK && acc[0] == (double)10 + 2.0;    /* n_slots == 0 changes nothing */
        eg_plan_free(ctx, p);
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, pa);
    }
    check(all, "eg_clear: zeroes the output in place and restarts its companion (SERIAL and TEAM: a launch after the clear == the first launch of a fresh plan); "
               "n_slots 0 is a no-op");
    {
        eg_plane *px = wrap(ctx, &txs, xs, 8, kDLFloat, 64), *py = wrap(ctx, &ty, y, 8, kDLFloat, 64);
        const double a = 1.0, b = 0.0;
        eg_plan* p = NULL;
        eg_plan* kp = NULL;
        int ok = px && py && plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, 8, 0, NULL, NULL, &p) == EG_OK &&
                 bind(ctx, p, py, px, &a, &b) == EG_OK;
        const int32_t s_in[1] = { 1 }, s_unif[1] = { 2 }, s_none[1] = { 99 }, s_neg[1] = { -1 }, s_twice[2] = { 0, 0 };
        ok = ok && eg_clear(ctx, p, -1, s_in) == EG_BAD_REQUEST && reason_has(ctx, "n_slots without its array");
        ok = ok && eg_clear(ctx, p, 1, NULL) == EG_BAD_REQUEST && reason_has(ctx, "n_slots without its array");
        ok = ok && eg_clear(ctx, p, 1, s_none) == EG_BAD_REQUEST && reason_has(ctx, "unknown slot 99");
        ok = ok && eg_clear(ctx, p, 1, s_neg) == EG_BAD_REQUEST && reason_has(ctx, "unknown slot -1");
        ok = ok && eg_clear(ctx, p, 1, s_in) == EG_BAD_REQUEST && reason_has(ctx, "'x') is not an output plane");
        ok = ok && eg_clear(ctx, p, 1, s_unif) == EG_BAD_REQUEST && reason_has(ctx, "'a') is not an output plane");
        ok = ok && eg_clear(ctx, p, 2, s_twice) == EG_BAD_REQUEST && reason_has(ctx, "'y') cleared twice");
        ok = ok && plan(ctx, keyed, EG_STRUCTURE_HOST_SERIAL, 12, 0, NULL, NULL, &kp) == EG_OK;
        const int32_t s_comp[1] = { 1 }, s_acc[1] = { 0 };
        ok = ok && eg_clear(ctx, kp, 1, s_comp) == EG_BAD_REQUEST && reason_has(ctx, "'acc_c') is a companion or compensation plane");
        ok = ok && eg_clear(ctx, kp, 1, s_acc) == EG_BAD_REQUEST && reason_has(ctx, "'acc') is unbound");
        ok = ok && eg_record_begin(ctx) == EG_OK && eg_clear(ctx, p, 0, NULL) == EG_BAD_REQUEST && reason_has(ctx, "eg_clear while recording");
        eg_graph* g = NULL;
        ok = ok && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_free(ctx, g) == EG_OK;
        check(ok, "eg_clear: n_slots < 0, slots NULL, a slot out of range, an input, a uniform, a companion, an unbound slot, the same slot twice "
                  "and a call while recording each refused BAD_REQUEST by reason");
        eg_plan_free(ctx, p);
        eg_plan_free(ctx, kp);
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, py);
    }
    eg_unit_free(ctx, keyed);
}

/* eg_set_count: a prefix set and a lookup set; the samples below the count take the new values, the others keep theirs. */
static void check_set_count(eg_ctx* ctx, eg_unit* axpb) {
    enum { SM = 64, SCAP = 16 };
    static double y[SM], x[SM], want[SM];
    static int32_t map[SCAP];
    static uint32_t count;
    struct tensor ty, tx, tm, tc;
    eg_unit *up = NULL, *ul = NULL;
    check(load(ctx, "prefix", 0x92, &up) == EG_OK && load(ctx, "samples", 0x91, &ul) == EG_OK, "eg_unit_load prefix and samples for eg_set_count");
    if (up == NULL || ul == NULL) return;
    for (int i = 0; i < SM; ++i) x[i] = (double)i * 0.5 - 3.0;
    for (int i = 0; i < SCAP; ++i) map[i] = (i * 5 + 3) % SM;
    eg_plane *py = wrap(ctx, &ty, y, SM, kDLFloat, 64), *px = wrap(ctx, &tx, x, SM, kDLFloat, 64),
             *pm = wrap(ctx, &tm, map, SCAP, kDLInt, 32), *pc = wrap(ctx, &tc, &count, 1, kDLUInt, 32);
    if (!(py && px && pm && pc)) {
        check(0, "eg_set_count planes wrapped");
        return;
    }
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    int all = 1;
    for (int si = 0; si < 2; ++si) {
        eg_plan* p = NULL;
        const int32_t slots[3] = { 0, 1, 2 };
        eg_plane* planes[3] = { py, px, pc };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 3;
        bd.plane_slots = slots;
        bd.planes = planes;
        all &= plan(ctx, up, structures[si], SM, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK;
        for (int i = 0; i < SM; ++i) y[i] = -1.0;
        all &= eg_set_count(ctx, p, SM) == EG_OK && count == SM && eg_launch(ctx, p, NULL) == EG_OK;
        for (int i = 0; i < SM; ++i) want[i] = 2.0 * x[i] + 1.0;
        all &= memcmp(y, want, sizeof(y)) == 0;
        for (int i = 0; i < SM; ++i) x[i] = -x[i] - 7.0;
        all &= eg_set_count(ctx, p, 21) == EG_OK && count == 21 && eg_launch(ctx, p, NULL) == EG_OK;
        for (int i = 0; i < 21; ++i) want[i] = 2.0 * x[i] + 1.0;    /* the samples from 21 keep the first launch's values */
        all &= memcmp(y, want, sizeof(y)) == 0;
        for (int i = 0; i < SM; ++i) x[i] += 100.0;
        all &= eg_set_count(ctx, p, 0) == EG_OK && count == 0 && eg_launch(ctx, p, NULL) == EG_OK && memcmp(y, want, sizeof(y)) == 0;
        all &= eg_set_count(ctx, p, SM + 1) == EG_BAD_REQUEST && reason_has(ctx, "above the sample count's") && count == 0;
        eg_plan_free(ctx, p);
        for (int i = 0; i < SM; ++i) x[i] = (double)i * 0.5 - 3.0;
    }
    check(all, "eg_set_count on a prefix set: samples below the count take the new values, the others keep theirs bitwise, 0 runs nothing, "
               "a count above the sample count is refused BAD_REQUEST and leaves the cell (SERIAL and TEAM)");
    all = 1;
    for (int si = 0; si < 2; ++si) {    /* a list recorded at one count replays at each later count: the kernel reads the count plane at replay */
        eg_plan* p = NULL;
        eg_graph* g = NULL;
        const uint32_t counts[4] = { 40, 10, 0, SM };
        const int32_t slots[3] = { 0, 1, 2 };
        eg_plane* planes[3] = { py, px, pc };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 3;
        bd.plane_slots = slots;
        bd.planes = planes;
        all &= plan(ctx, up, structures[si], SM, 0, NULL, NULL, &p) == EG_OK && eg_bind(ctx, p, &bd) == EG_OK && eg_set_count(ctx, p, counts[0]) == EG_OK &&
               eg_record_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
        for (int k = 0; k < 4 && all; ++k) {
            all &= k == 0 || eg_set_count(ctx, p, counts[k]) == EG_OK;
            for (int i = 0; i < SM; ++i) y[i] = -1.0;
            all &= eg_graph_launch(ctx, g) == EG_OK;
            for (int i = 0; i < SM; ++i) want[i] = (uint32_t)i < counts[k] ? 2.0 * x[i] + 1.0 : -1.0;
            all &= memcmp(y, want, sizeof(y)) == 0;
        }
        eg_graph_free(ctx, g);
        eg_plan_free(ctx, p);
    }
    check(all, "eg_set_count on a prefix set recorded at count 40: the replays at 40, 10, 0 and the capacity 64 run at the count last written "
               "with no new recording, bitwise == the plain-C values (SERIAL and TEAM)");
    {
        eg_plan *p = NULL, *q = NULL, *r = NULL, *l = NULL;
        const int32_t s_part[3] = { 0, 1, 3 }, s_whole[4] = { 0, 1, 2, 3 };
        eg_plane* part[3] = { py, px, pc };
        eg_plane* whole[4] = { py, px, pm, pc };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 3;
        bd.plane_slots = s_part;
        bd.planes = part;
        count = 5;
        int ok = plan(ctx, ul, EG_STRUCTURE_HOST_TEAM, SM, 0, NULL, NULL, &q) == EG_OK;
        ok = ok && eg_set_count(ctx, q, 1) == EG_BAD_REQUEST && reason_has(ctx, "is a lookup set");
        bd.n_planes = 4;
        bd.plane_slots = s_whole;
        bd.planes = whole;
        ok = ok && plan(ctx, ul, EG_STRUCTURE_HOST_TEAM, SM, 0, NULL, NULL, &l) == EG_OK && eg_bind(ctx, l, &bd) == EG_OK;
        ok = ok && eg_set_count(ctx, l, 1) == EG_BAD_REQUEST && reason_has(ctx, "is a lookup set: its count is the caller's plane, bind it again") && count == 5;
        const int32_t s_p[3] = { 0, 1, 2 };
        bd.n_planes = 3;
        bd.plane_slots = s_p;
        bd.planes = part;
        ok = ok && plan(ctx, up, EG_STRUCTURE_HOST_SERIAL, SM, 0, NULL, NULL, &p) == EG_OK;
        ok = ok && eg_set_count(ctx, p, 1) == EG_BAD_REQUEST && reason_has(ctx, "('index_count') is unbound");
        ok = ok && plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, SM, 0, NULL, NULL, &r) == EG_OK;
        ok = ok && eg_set_count(ctx, r, 1) == EG_BAD_REQUEST && reason_has(ctx, "has no index count slot");
        ok = ok && eg_bind(ctx, p, &bd) == EG_OK && eg_record_begin(ctx) == EG_OK && eg_set_count(ctx, p, 1) == EG_BAD_REQUEST && reason_has(ctx, "eg_set_count while recording");
        eg_graph* g = NULL;
        ok = ok && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_free(ctx, g) == EG_OK;
        check(ok, "eg_set_count: a lookup set (bound or not), a unit with no index count slot, an unbound count slot and a call while "
                  "recording each refused BAD_REQUEST by reason");
        eg_plan_free(ctx, p);
        eg_plan_free(ctx, q);
        eg_plan_free(ctx, r);
        eg_plan_free(ctx, l);
    }
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, pm);
    eg_plane_free(ctx, pc);
    eg_unit_free(ctx, up);
    eg_unit_free(ctx, ul);
}

/* One door serves units of 4-byte and of 8-byte addresses side by side; the sample count's slot of each is its own address type. */
static void check_both_widths(eg_ctx* ctx) {
    eg_unit *narrow = NULL, *wide = NULL, *other = NULL;
    double y_narrow[4] = { 0 }, y_wide[4] = { 0 };
    const double want[4] = { 3.0, 5.0, 7.0, 9.0 };
    check(load(ctx, "axpb", 0xA1, &narrow) == EG_OK && load_from(ctx, wide_library(), "axpb", 0xA1, &wide) == EG_OK
            && launch_axpb4(ctx, narrow, y_narrow) == EG_OK && launch_axpb4(ctx, wide, y_wide) == EG_OK
            && memcmp(y_narrow, want, sizeof(want)) == 0 && memcmp(y_wide, want, sizeof(want)) == 0,
        "one door loads a unit of 4-byte addresses and the same unit built at 8 bytes, and runs each to y = 2 x + 1");
    eg_unit_free(ctx, narrow);
    eg_unit_free(ctx, wide);
    check(load(ctx, "vecs_nn_other", 0x7A, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "unit 'vecs_nn_other' slot 5 ('nn'): the sample count of a unit of 4-byte addresses is UINT32, its address type"),
        "a unit of 4-byte addresses whose sample count's slot is UINT64 is refused BAD_REQUEST naming the slot and its address type");
    check(load_from(ctx, wide_library(), "vecs_nn_other", 0x7A, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "unit 'vecs_nn_other' slot 5 ('nn'): the sample count of a unit of 8-byte addresses is UINT64, its address type"),
        "a unit of 8-byte addresses whose sample count's slot is UINT32 is refused BAD_REQUEST naming the slot and its address type");
    check(load(ctx, "vecs_idx64", 0x7B, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "unit 'vecs_idx64' slot 3 ('idx'): a UINT64 plane holds a sample number of a unit of 8-byte addresses, and this "
                               "unit's addresses are 4 bytes"),
        "a uint64 plane in a unit of 4-byte addresses, whose sample numbers are uint32, is refused BAD_REQUEST naming the slot");
}

/* A uint64 plane holds a sample number of a unit of 8-byte addresses: a winner plane the caller fills with all ones, folded by an
 * unsigned minimum of sample numbers, ends with each element's lowest sample that reached its finished value; a per-sample uint64 plane
 * carries values above 2^32 whole. */
static void check_uint64_planes(eg_ctx* ctx) {
    enum { WN = 40, WK = 6 };
    eg_unit* wide = NULL;
    eg_plan* pl = NULL;
    double val[WN], best[WK];
    int32_t key[WN];
    uint64_t win[WK], tag[WN], want_win[WK], want_tag[WN];
    for (int i = 0; i < WN; ++i) key[i] = (7 * i + 3) % (WK - 1), val[i] = (double)((5 * i) % 9);    /* element WK - 1: no sample */
    for (int k = 0; k < WK; ++k) best[k] = -1.0, win[k] = UINT64_MAX, want_win[k] = UINT64_MAX;
    for (int i = 0; i < WN; ++i)
        if (val[i] > best[key[i]]) best[key[i]] = val[i];    /* each element's finished value: the maximum of its samples */
    for (int i = WN - 1; i >= 0; --i)    /* the reference: walking samples down, the last match is the lowest sample */
        if (val[i] == best[key[i]]) want_win[key[i]] = (uint64_t)i;
    for (int i = 0; i < WN; ++i) tag[i] = ((uint64_t)1 << 33) + (uint64_t)i * 0x100000001ull, want_tag[i] = tag[i] + ((uint64_t)1 << 32);
    struct tensor tv, tk, tb, tw, tt;
    eg_plane* p[5] = { wrap(ctx, &tv, val, WN, kDLFloat, 64), wrap(ctx, &tk, key, WN, kDLInt, 32), wrap(ctx, &tb, best, WK, kDLFloat, 64),
                       wrap(ctx, &tw, win, WK, kDLUInt, 64), wrap(ctx, &tt, tag, WN, kDLUInt, 64) };
    const int32_t slots[5] = { 0, 1, 2, 3, 4 };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 5;
    d.plane_slots = slots;
    d.planes = p;
    const eg_status loaded = load_from(ctx, wide_library(), "winners", 0x7C, &wide);
    const int ran = loaded == EG_OK && p[0] && p[1] && p[2] && p[3] && p[4] && plan(ctx, wide, EG_STRUCTURE_HOST_TEAM, WN, 0, NULL, NULL, &pl) == EG_OK
                    && eg_bind(ctx, pl, &d) == EG_OK && eg_launch(ctx, pl, NULL) == EG_OK;
    check(ran && memcmp(win, want_win, sizeof(win)) == 0,
        "a uint64 winner plane filled with all ones and folded by an unsigned minimum of sample numbers holds each element's lowest "
        "winning sample, and all ones where no sample reached it");
    check(ran && memcmp(tag, want_tag, sizeof(tag)) == 0, "values above 2^32 survive a round trip through a per-sample uint64 plane");
    eg_plan_free(ctx, pl);
    for (int i = 0; i < 5; ++i) eg_plane_free(ctx, p[i]);
    eg_unit_free(ctx, wide);
    eg_unit* narrow = NULL;
    check(load(ctx, "winners", 0x7C, &narrow) == EG_BAD_REQUEST && narrow == NULL
            && reason_has(ctx, "unit 'winners' slot 3 ('winner'): a UINT64 plane holds a sample number of a unit of 8-byte addresses"),
        "the uint64 winner plane of a unit of 4-byte addresses, whose winner planes are uint32, is refused BAD_REQUEST naming the slot");
    eg_unit* counter64 = NULL;
    check(load_from(ctx, wide_library(), "count1_mask64", 0x7E, &counter64) == EG_NOT_WRITTEN && counter64 == NULL
            && reason_has(ctx, "unit 'count1_mask64' slot 2 ('mask'): a UINT64 mask is not written")
            && load_from(ctx, wide_library(), "count1_limit64", 0x7F, &counter64) == EG_NOT_WRITTEN && counter64 == NULL
            && reason_has(ctx, "unit 'count1_limit64' slot 1 ('limit'): a UINT64 uniform is not written"),
        "a uint64 mask and a uint64 uniform, neither a plane of sample numbers, are each refused NOT_WRITTEN naming the slot");
}

/* The target records of a unit: a host runtime reads the record of its own key and no other, and refuses what that record says wrongly by name. */
static void check_target_records(eg_ctx* ctx) {
    eg_unit *other = NULL, *plain = NULL, *ignoring = NULL;
    double y_plain[4] = { 0 }, y_ignoring[4] = { 0 };
    check(load(ctx, "axpb_two_hosts", 0xFA, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "unit 'axpb_two_hosts' has two target records of key 'host'"),
        "a unit with two records of one key is refused BAD_REQUEST naming the unit and the key");
    check(load(ctx, "axpb_address_bytes", 0xFB, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "address_bytes 8 but the library's eagle_layout_sizes states an index of 4 bytes"),
        "an address width the library's own layout block does not state is refused BAD_REQUEST naming both");
    check(load(ctx, "cell_reserved", 0x71, &other) == EG_BAD_REQUEST && other == NULL && reason_has(ctx, "reserved0: not 0"),
        "a cell whose reserved member is not 0 is refused BAD_REQUEST naming the member");
    check(load(ctx, "dispatch_reserved", 0x72, &other) == EG_BAD_REQUEST && other == NULL && reason_has(ctx, "reserved1: not 0"),
        "a dispatch whose reserved member is not 0 is refused BAD_REQUEST naming the member");
    check(load(ctx, "realisation_count", 0x73, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "and the record of target 'host' states"),
        "a record whose realisation count is not the scratch count is refused BAD_REQUEST naming both counts");
    check(load(ctx, "steps_without_finish", 0x74, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "states steps_reverse rows and the unit has no finish"),
        "steps_reverse rows on a unit with no finish are refused BAD_REQUEST");
    check(load(ctx, "targets_missing", 0x75, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "n_targets 1 without targets"),
        "n_targets above 0 with no targets is refused BAD_REQUEST, not read");
    check(load(ctx, "cuda_only_width", 0x77, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "address_bytes 8 but the library's eagle_layout_sizes states an index of 4 bytes"),
        "an address width the library does not state is refused for a record with no entry too");
    {
        /* what the host door does today with a unit that has a cuda record alone: it loads, and no plan runs on it */
        eg_plan* plan_out = NULL;
        check(load(ctx, "cuda_only", 0x76, &other) == EG_OK && other != NULL, "a unit with a cuda record alone loads on a host runtime (as it is today)");
        check(other != NULL && plan(ctx, other, EG_STRUCTURE_HOST_SERIAL, 4, 0, NULL, NULL, &plan_out) != EG_OK && plan_out == NULL,
            "a host plan of a unit with a cuda record alone is refused (as it is today)");
        eg_unit_free(ctx, other);
        other = NULL;
    }
    {
        char lib_reserved[4096];
        const char* slash = strrchr(library_path, '/');
        const size_t head = slash ? (size_t)(slash - library_path) + 1 : 0;
        snprintf(lib_reserved, sizeof(lib_reserved), "%.*slibfixture_lib_reserved.so", (int)head, library_path);
        check(load_from(ctx, lib_reserved, "axpb", 0xA1, &other) == EG_BAD_REQUEST && other == NULL && reason_has(ctx, "reserved0: not 0"),
            "a library meta whose reserved member is not 0 is refused BAD_REQUEST naming the member");
    }
    check(load(ctx, "axpb_address_width", 0xFF, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "address_bytes 2 is neither 4 nor 8"),
        "an address width of neither 4 nor 8 is refused BAD_REQUEST naming it");
    check(load(ctx, "axpb_address_16", 0xFF, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "address_bytes 16 is neither 4 nor 8"),
        "an address width of 16 is refused BAD_REQUEST naming it");
    check_both_widths(ctx);
    check_uint64_planes(ctx);
    check(load(ctx, "axpb_host_folds", 0xFC, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "target 'host' states 1 folds, the body has 0 companions"),
        "a record whose fold count disagrees with the body is refused BAD_REQUEST naming both counts");
    check(load(ctx, "axpb_host_fact", 0xFD, &other) == EG_NOT_WRITTEN && other == NULL
            && reason_has(ctx, "target 'host' states the fact 'compiler', which this runtime does not know"),
        "a fact the host runtime's key does not know is refused NOT_WRITTEN naming it");
    check(load(ctx, "axpb_host_size", 0xFE, &other) == EG_BAD_REQUEST && other == NULL
            && reason_has(ctx, "target 'host': size "),
        "a target record of another size is refused BAD_REQUEST naming the record");
    check(load(ctx, "axpb", 0xA1, &plain) == EG_OK && load(ctx, "axpb_cuda_ignored", 0xF9, &ignoring) == EG_OK
            && launch_axpb4(ctx, plain, y_plain) == EG_OK && launch_axpb4(ctx, ignoring, y_ignoring) == EG_OK
            && memcmp(y_plain, y_ignoring, sizeof(y_plain)) == 0 && y_plain[0] == 3.0,
        "a cpu runtime ignores a cuda record (a fact it does not know, an entry the library lacks) and runs the unit as one without it");
    eg_unit_free(ctx, plain);
    eg_unit_free(ctx, ignoring);
    {
        eg_unit* group = NULL;
        check(load(ctx, "grp_device_alien", 0xcf, &group) == EG_OK && group != NULL,
            "a realisation of the cuda record that the header does not name is not read by a host runtime");
        eg_unit_free(ctx, group);
    }
    {
        char other_major[4096];
        const char* slash = strrchr(library_path, '/');
        const size_t head = slash ? (size_t)(slash - library_path) + 1 : 0;
        snprintf(other_major, sizeof(other_major), "%.*slibfixture_other_major.so", (int)head, library_path);
        check(load_from(ctx, other_major, "axpb", 0xA1, &other) == EG_BAD_REQUEST && other == NULL
                && reason_has(ctx, "unit meta of schema major 7: this eagle reads major 6"),
            "a unit meta of another major is refused BAD_REQUEST naming both majors");
    }
}

/* EG_UNIT_CALLER_CARDS: a unit lowered under caller-stated cards loads as any other; an unknown unit flag is refused by name. */
static void check_unit_flags(eg_ctx* ctx) {
    eg_unit* cards = NULL;
    eg_unit* bad = NULL;
    check(load(ctx, "axpb_cards", 0xD4, &cards) == EG_OK && cards != NULL, "a unit with EG_UNIT_CALLER_CARDS loads");
    check(load(ctx, "axpb_badflag", 0xD5, &bad) == EG_NOT_WRITTEN && bad == NULL && reason_has(ctx, "unknown flag bits 4"),
          "a unit flag bit eagle does not know is refused NOT_WRITTEN, naming the bits");
    {
        eg_unit* other = NULL;
        check(load(ctx, "axpb_launch_size", 0xF6, &other) == EG_BAD_REQUEST
                && other == NULL
                && reason_has(ctx, "unit 'axpb_launch_size' launch: size ")
                && reason_has(ctx, ", this door's is "),
            "a unit meta record of another size is refused at load naming the "
            "record and both sizes");
        check(load(ctx, "axpb_derived_reserved", 0xF7, &other) == EG_BAD_REQUEST
                && other == NULL
                && reason_has(ctx,
                    "unit 'axpb_derived_reserved' derived.reserved0: not 0"),
            "a unit meta record with a non-zero reserved member is refused at "
            "load naming the member");
        check(load(ctx, "axpb_stage_reserved", 0xF8, &other) == EG_BAD_REQUEST
                && other == NULL
                && reason_has(ctx,
                    "unit 'axpb_stage_reserved' stage 0.reserved0: not 0"),
            "a stage record with a non-zero reserved member is refused "
            "BAD_REQUEST at load naming the stage and the member");
    }
    check_target_records(ctx);
    eg_unit_free(ctx, cards);
}

/* eg_emulated_*: the cells of known values are aether's own words (0, 1, -1, 0.5, 3 and 2^99 + a fraction); the precision
 * holds [2^-94, 2^126). The buffers are sized from eg_emulated_layout, never from a width of the test's own. */
static void check_emulated(eg_ctx* ctx) {
    uint32_t cell = 0, partial = 0;
    check(eg_emulated_layout(ctx, &cell, &partial) == EG_OK && cell == sizeof(uint64_t) && partial == 2 * sizeof(uint64_t),
          "eg_emulated_layout: an 8-byte cell and a 16-byte partial");
    check(eg_emulated_layout(ctx, NULL, &partial) == EG_BAD_REQUEST && reason_has(ctx, "eg_emulated_layout: cell_bytes is NULL") &&
              eg_emulated_layout(ctx, &cell, NULL) == EG_BAD_REQUEST && reason_has(ctx, "eg_emulated_layout: partial_bytes is NULL"),
          "eg_emulated_layout: a NULL width refused BAD_REQUEST by name");
    const double in[5] = {0.0, 1.0, -1.0, 0.5, 3.0};
    const uint64_t want[5] = {0x0000000000000000ull, 0x3f80000000000000ull, 0xbf80000000000000ull, 0x3f00000000000000ull, 0x4040000000000000ull};
    uint64_t cells[5], one = 7, sentinel = 0x1234;
    double back[5];
    int ok = eg_emulated_pack(ctx, in, 5, cells, 5 * cell) == EG_OK && memcmp(cells, want, sizeof(want)) == 0;
    ok = ok && eg_emulated_unpack(ctx, want, 5 * cell, back, 5) == EG_OK && memcmp(back, in, sizeof(in)) == 0;
    ok = ok && eg_emulated_pack_scalar(ctx, -1.0, &one, cell) == EG_OK && one == want[2];
    check(ok, "eg_emulated_pack / unpack / pack_scalar: known cells bitwise and the round trip");
    /* a buffer at an odd address: the door copies cells, so no alignment is asked */
    unsigned char odd[1 + 5 * sizeof(uint64_t)];
    double odd_back[5];
    check(eg_emulated_pack(ctx, in, 5, odd + 1, 5 * cell) == EG_OK && memcmp(odd + 1, want, sizeof(want)) == 0 &&
              eg_emulated_unpack(ctx, odd + 1, 5 * cell, odd_back, 5) == EG_OK && memcmp(odd_back, in, sizeof(in)) == 0,
          "eg_emulated_pack / unpack: a buffer at an odd address holds the same cells");
    const double wide = 0x1.93e5939a08ceap+99;
    uint64_t wide_cell = 0;
    check(eg_emulated_pack(ctx, &wide, 1, &wide_cell, cell) == EG_OK && wide_cell == 0x7149f2c9cd046750ull &&
              eg_emulated_unpack(ctx, &wide_cell, cell, back, 1) == EG_OK && back[0] == wide,
          "eg_emulated_pack: a value near the top of the range keeps its cell and its value");
    const double bad[3] = {1.0, 1e-30, 1e40};
    cells[1] = sentinel;
    check(eg_emulated_pack(ctx, bad, 3, cells, 3 * cell) == EG_BAD_REQUEST && reason_has(ctx, "eg_emulated_pack: element 1: "),
          "eg_emulated_pack refuses the first value the precision cannot hold by element and reason");
    one = sentinel;
    check(eg_emulated_pack_scalar(ctx, 1e40, &one, cell) == EG_BAD_REQUEST && reason_has(ctx, "eg_emulated_pack_scalar: ") && one == sentinel,
          "eg_emulated_pack_scalar refuses a value the precision cannot hold and leaves out as it was");
    /* a missing value and the infinities are held, not refused: each has a cell of its own and unpacks to what was packed */
    const double special[3] = {NAN, INFINITY, -INFINITY};
    uint64_t special_cells[3] = {0, 0, 0};
    double special_back[3] = {0.0, 0.0, 0.0};
    check(eg_emulated_pack(ctx, special, 3, special_cells, 3 * cell) == EG_OK && special_cells[0] == 0x7ffff80000000000ull &&
              special_cells[1] == 0x7ffff00000000000ull && special_cells[2] == 0xfffff00000000000ull &&
              eg_emulated_unpack(ctx, special_cells, 3 * cell, special_back, 3) == EG_OK && isnan(special_back[0]) &&
              special_back[1] == INFINITY && special_back[2] == -INFINITY,
          "eg_emulated_pack holds NaN and the infinities in cells of their own, and eg_emulated_unpack gives them back");
    one = sentinel;
    check(eg_emulated_pack_scalar(ctx, NAN, &one, cell) == EG_OK && one == 0x7ffff80000000000ull,
          "eg_emulated_pack_scalar holds NaN as eg_emulated_pack does");
    check(eg_emulated_pack(ctx, NULL, 0, NULL, 0) == EG_OK && eg_emulated_unpack(ctx, NULL, 0, NULL, 0) == EG_OK,
          "eg_emulated_pack / unpack with n == 0 and no bytes are OK");
    check(eg_emulated_pack(ctx, NULL, 1, cells, cell) == EG_BAD_REQUEST && reason_has(ctx, "in is NULL") &&
              eg_emulated_pack(ctx, in, 1, NULL, cell) == EG_BAD_REQUEST && reason_has(ctx, "out is NULL") &&
              eg_emulated_unpack(ctx, NULL, cell, back, 1) == EG_BAD_REQUEST && reason_has(ctx, "in is NULL") &&
              eg_emulated_unpack(ctx, want, cell, NULL, 1) == EG_BAD_REQUEST && reason_has(ctx, "out is NULL") &&
              eg_emulated_pack_scalar(ctx, 1.0, NULL, cell) == EG_BAD_REQUEST && reason_has(ctx, "out is NULL"),
          "eg_emulated_*: NULL with n > 0 is BAD_REQUEST by reason");
    /* the length: a short buffer is never overrun, a long one was sized from another width; both refused by name, nothing written */
    char text[160];
    cells[4] = sentinel;
    snprintf(text, sizeof text, "eg_emulated_pack: out holds %u bytes, 5 cells need %u", 5 * cell - 1, 5 * cell);
    check(eg_emulated_pack(ctx, in, 5, cells, 5 * cell - 1) == EG_BAD_REQUEST && reason_has(ctx, text) && cells[4] == sentinel,
          "eg_emulated_pack: an out buffer one byte short refused BAD_REQUEST naming its bytes and the bytes the cells need");
    snprintf(text, sizeof text, "eg_emulated_pack: out holds %u bytes, 4 cells need %u", 5 * cell, 4 * cell);
    check(eg_emulated_pack(ctx, in, 4, cells, 5 * cell) == EG_BAD_REQUEST && reason_has(ctx, text),
          "eg_emulated_pack: an out buffer longer than the cells refused by name");
    snprintf(text, sizeof text, "eg_emulated_unpack: in holds %u bytes, 5 cells need %u", 4 * cell, 5 * cell);
    back[4] = 0.25;
    check(eg_emulated_unpack(ctx, want, 4 * cell, back, 5) == EG_BAD_REQUEST && reason_has(ctx, text) && back[4] == 0.25,
          "eg_emulated_unpack: an in buffer short of the cells refused by name, out untouched");
    snprintf(text, sizeof text, "eg_emulated_pack_scalar: out holds 4 bytes, 1 cell needs %u", cell);
    one = sentinel;
    check(eg_emulated_pack_scalar(ctx, 1.0, &one, 4) == EG_BAD_REQUEST && reason_has(ctx, text) && one == sentinel,
          "eg_emulated_pack_scalar: an out of half a cell refused by name, out untouched");
    check(eg_emulated_pack(ctx, in, UINT64_MAX / 2, cells, sizeof cells) == EG_BAD_REQUEST &&
              reason_has(ctx, "eg_emulated_pack: out holds 40 bytes") && reason_has(ctx, "need more than 2^64"),
          "eg_emulated_pack: a count whose cells pass 2^64 bytes refused by name, not wrapped");
    check(eg_emulated_pack(ctx, in, 0, cells, cell) == EG_BAD_REQUEST && reason_has(ctx, "0 cells need 0"),
          "eg_emulated_pack: bytes with no cells refused by name");
}

/* Every refusal of the three emulated entries speaks of the precision, never of the type that emulates it: no "band" in any case. */
static int names_no_strategy(eg_ctx* ctx) {
    char text[4096];
    size_t len = 0;
    if (eg_error(ctx, text, sizeof text, &len) != EG_OK) return 0;
    for (char* c = text; *c; ++c) *c = (char)tolower((unsigned char)*c);
    if (strstr(text, "band") == NULL) return 1;
    printf("      reason: %s\n", text);
    return 0;
}
static void check_emulated_refusal_words(eg_ctx* ctx) {
    const double big = 1e40, tiny = 1e-30;
    uint64_t cells[2] = {0, 0};
    double back[2];
    check(eg_emulated_pack(ctx, &big, 1, cells, 8) == EG_BAD_REQUEST && names_no_strategy(ctx),
          "emulated refusal words: eg_emulated_pack of a value above the range names no emulating type");
    check(eg_emulated_pack(ctx, &tiny, 1, cells, 8) == EG_BAD_REQUEST && names_no_strategy(ctx),
          "emulated refusal words: eg_emulated_pack of a value below the range names no emulating type");
    check(eg_emulated_pack_scalar(ctx, big, cells, 8) == EG_BAD_REQUEST && names_no_strategy(ctx),
          "emulated refusal words: eg_emulated_pack_scalar of a value above the range names no emulating type");
    check(eg_emulated_pack(ctx, &big, 1, cells, 7) == EG_BAD_REQUEST && names_no_strategy(ctx) &&
              eg_emulated_unpack(ctx, cells, 9, back, 1) == EG_BAD_REQUEST && names_no_strategy(ctx) &&
              eg_emulated_unpack(ctx, NULL, 8, back, 1) == EG_BAD_REQUEST && names_no_strategy(ctx) &&
              eg_emulated_pack_scalar(ctx, 1.0, NULL, 8) == EG_BAD_REQUEST && names_no_strategy(ctx),
          "emulated refusal words: the length and NULL refusals of the three entries name no emulating type");
}

/* The names this door retired: none comes back, as a macro of the headers or as an entry of the library. */
#if defined(EG_SCALAR_FLOAT64) || defined(EG_SCALAR_FLOAT32) || defined(EG_SCALAR_BANDED) || defined(EG_DTYPE_BAND_PARTIAL)
#define RETIRED_MACRO_DEFINED 1
#else
#define RETIRED_MACRO_DEFINED 0
#endif
static void check_retired_names(void) {
    check(!RETIRED_MACRO_DEFINED, "the retired precision macros (EG_SCALAR_*, EG_DTYPE_BAND_PARTIAL) are not defined");
    static const char* const entries[] = {"eg_banded_pack", "eg_banded_unpack", "eg_banded_pack_scalar"};
    for (size_t i = 0; i < sizeof entries / sizeof entries[0]; ++i) {
        char what[96];
        snprintf(what, sizeof what, "the retired entry %s is not exported", entries[i]);
        check(dlsym(RTLD_DEFAULT, entries[i]) == NULL, what);
    }
    check(dlsym(RTLD_DEFAULT, "eg_emulated_layout") != NULL, "eg_emulated_layout is exported");
    check(EG_DOOR_VERSION_MAJOR == 11u && EG_META_SCHEMA_MAJOR == 6u,
        "the run door is major 11; the unit meta is schema major 6");
}

/* ---- typed uniforms: the conversion table, and the sentences around it ----
 */

/* A plan over the unit that holds each uniform as the wire bytes the door
 * stored (fixture "unif" and its two siblings): the held cells are read by
 * launching. */
struct held_rig {
    eg_unit* unit;
    eg_plan* plan;
    eg_plane* held;
    struct tensor th;
    int64_t cells[5];
};

static int held_open(struct held_rig* r, eg_ctx* ctx, const char* name,
    uint8_t digest, int32_t n_slots)
{
    memset(r, 0, sizeof(*r));
    const int32_t slot = 0;
    r->held            = NULL;
    if (load(ctx, name, digest, &r->unit) != EG_OK)
        return 0;
    r->held = wrap(ctx, &r->th, r->cells, n_slots == 6 ? 5 : 1, kDLInt, 64);
    if (r->held == NULL
        || plan(ctx, r->unit, EG_STRUCTURE_HOST_SERIAL, 1, 0, NULL, NULL,
               &r->plan)
            != EG_OK)
        return 0;
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes    = 1;
    d.plane_slots = &slot;
    d.planes      = &r->held;
    if (eg_bind(ctx, r->plan, &d) != EG_OK)
        return 0;
    for (int32_t u = 1; u < n_slots;
        ++u) { /* every uniform holds 0, so the plan launches */
        const eg_value_kind kind = EG_VALUE_INT;
        const eg_value zero      = { .i = 0 };
        struct eg_bind_desc z;
        memset(&z, 0, sizeof(z));
        z.struct_size    = sizeof(z);
        z.n_uniforms     = 1;
        z.uniform_slots  = &u;
        z.uniform_kinds  = &kind;
        z.uniform_values = &zero;
        if (eg_bind(ctx, r->plan, &z) != EG_OK)
            return 0;
    }
    return 1;
}

static void held_close(struct held_rig* r, eg_ctx* ctx)
{
    if (r->plan != NULL)
        eg_plan_free(ctx, r->plan);
    if (r->held != NULL)
        eg_plane_free(ctx, r->held);
    if (r->unit != NULL)
        eg_unit_free(ctx, r->unit);
}

static eg_status held_put(struct held_rig* r, eg_ctx* ctx, int32_t slot,
    eg_value_kind kind, eg_value v)
{
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size    = sizeof(d);
    d.n_uniforms     = 1;
    d.uniform_slots  = &slot;
    d.uniform_kinds  = &kind;
    d.uniform_values = &v;
    return eg_bind(ctx, r->plan, &d);
}

/* The cell the unit holds for uniform slot @p slot after a launch (cell slot -
 * 1). */
static uint64_t held_cell(struct held_rig* r, eg_ctx* ctx, int slot)
{
    r->cells[slot - 1] = -1;
    return eg_launch(ctx, r->plan, NULL) == EG_OK ? (uint64_t)r->cells[slot - 1]
                                                  : UINT64_MAX;
}

static eg_value value_i(int64_t i)
{
    eg_value v;
    memset(&v, 0, sizeof(v));
    v.i = i;
    return v;
}
static eg_value value_r(double r)
{
    eg_value v;
    memset(&v, 0, sizeof(v));
    v.r = r;
    return v;
}
static uint64_t bits64(double r)
{
    uint64_t u;
    memcpy(&u, &r, sizeof(u));
    return u;
}
static uint64_t bits32(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

/* One cell of the table: a conversion that converts (the wire bytes it stored
 * are @p cell) or refuses (the reason holds @p reason, and the held value
 * stays). */
struct convert_row {
    int32_t slot;
    eg_value_kind kind;
    eg_value value;
    int converts;
    uint64_t cell;
    const char* reason;
};

static int run_convert_rows(eg_ctx* ctx, struct held_rig* r, const char* what,
    const struct convert_row* rows, int n)
{
    int ok = 1;
    for (int i = 0; i < n; ++i) {
        const struct convert_row* c = &rows[i];
        const eg_status s = held_put(r, ctx, c->slot, c->kind, c->value);
        int row           = c->converts
            ? s == EG_OK && held_cell(r, ctx, c->slot) == c->cell
            : s == EG_BAD_REQUEST && reason_has(ctx, c->reason);
        if (!row)
            printf("      %s row %d (slot %d, kind %d) did not give its stated "
                   "result\n",
                what, i, c->slot, c->kind);
        ok = ok && row;
    }
    return ok;
}

static void check_uniform_conversion(eg_ctx* ctx)
{
    const double nan = NAN, inf = INFINITY;
    struct held_rig r;
    int ok = held_open(&r, ctx, "unif", 0xFA, 6);
    check(ok,
        "the unit that holds a uniform of every wire type loads and its held "
        "plane binds");
    /* slots: 1 int32, 2 uint32, 3 int64, 4 float64, 5 bool */
    const struct convert_row to_int[] = {
        { 1, EG_VALUE_INT, { .i = 2147483647 }, 1, 0x7fffffffu, NULL },
        { 1, EG_VALUE_INT, { .i = -2147483647 - 1 }, 1, 0x80000000u, NULL },
        { 1, EG_VALUE_INT, { .i = 2147483648LL }, 0, 0,
            "2147483648 does not fit int32" },
        { 1, EG_VALUE_INT, { .i = -2147483649LL }, 0, 0,
            "-2147483649 does not fit int32" },
        { 1, EG_VALUE_REAL, { .r = 3.0 }, 1, 3, NULL },
        { 1, EG_VALUE_REAL, { .r = -0.0 }, 1, 0, NULL },
        { 1, EG_VALUE_REAL, { .r = 3.5 }, 0, 0, "3.5 is not a whole number" },
        { 1, EG_VALUE_REAL, { .r = 3e9 }, 0, 0, "does not fit int32" },
        { 1, EG_VALUE_REAL, { .r = nan }, 0, 0, "is not finite" },
        { 1, EG_VALUE_REAL, { .r = -inf }, 0, 0, "is not finite" },
        { 1, EG_VALUE_BOOL, { .i = 1 }, 1, 1, NULL },
        { 1, EG_VALUE_BOOL, { .i = 0 }, 1, 0, NULL },
        { 1, EG_VALUE_BOOL, { .i = 2 }, 0, 0, "2 is not 0 or 1" },
        { 2, EG_VALUE_INT, { .i = 4294967295LL }, 1, 0xffffffffu, NULL },
        { 2, EG_VALUE_INT, { .i = 4294967296LL }, 0, 0, "does not fit uint32" },
        { 2, EG_VALUE_INT, { .i = -1 }, 0, 0, "-1 does not fit uint32" },
        { 2, EG_VALUE_REAL, { .r = 4294967295.0 }, 1, 0xffffffffu, NULL },
        { 2, EG_VALUE_REAL, { .r = 4294967296.0 }, 0, 0,
            "does not fit uint32" },
        { 3, EG_VALUE_INT, { .i = INT64_MIN }, 1, (uint64_t)INT64_MIN, NULL },
        { 3, EG_VALUE_INT, { .i = INT64_MAX }, 1, (uint64_t)INT64_MAX, NULL },
        { 3, EG_VALUE_REAL, { .r = -9223372036854775808.0 }, 1,
            (uint64_t)INT64_MIN, NULL },
        { 3, EG_VALUE_REAL, { .r = 9223372036854775808.0 }, 0, 0,
            "does not fit int64" },
        { 3, EG_VALUE_REAL, { .r = 1e19 }, 0, 0, "does not fit int64" },
        { 3, EG_VALUE_REAL, { .r = 0.25 }, 0, 0, "0.25 is not a whole number" },
        { 3, EG_VALUE_BOOL, { .i = 1 }, 1, 1, NULL },
    };
    check(run_convert_rows(ctx, &r, "integer slots", to_int,
              (int)(sizeof(to_int) / sizeof(to_int[0]))),
        "each cell of the conversion table for the integer wire types (int32, "
        "uint32, int64) converts or is refused with its reason");
    const struct convert_row to_float64[] = {
        { 4, EG_VALUE_INT, { .i = 1LL << 53 }, 1, bits64(9007199254740992.0),
            NULL },
        { 4, EG_VALUE_INT, { .i = (1LL << 53) + 1 }, 0, 0,
            "is not exact in float64" },
        { 4, EG_VALUE_INT, { .i = INT64_MAX }, 0, 0,
            "is not exact in float64" },
        { 4, EG_VALUE_INT, { .i = INT64_MIN }, 1,
            bits64(-9223372036854775808.0), NULL },
        { 4, EG_VALUE_INT, { .i = -7 }, 1, bits64(-7.0), NULL },
        { 4, EG_VALUE_REAL, { .r = 0.1 }, 1, bits64(0.1), NULL },
        { 4, EG_VALUE_REAL, { .r = nan }, 0, 0, "is not finite" },
        { 4, EG_VALUE_REAL, { .r = inf }, 0, 0, "is not finite" },
        { 4, EG_VALUE_BOOL, { .i = 1 }, 0, 0, "is a bool" },
    };
    check(run_convert_rows(ctx, &r, "float64 slot", to_float64,
              (int)(sizeof(to_float64) / sizeof(to_float64[0]))),
        "each cell of the conversion table for a float64 slot converts or is "
        "refused with its reason");
    const struct convert_row to_bool[] = {
        { 5, EG_VALUE_INT, { .i = 0 }, 1, 0, NULL },
        { 5, EG_VALUE_INT, { .i = 1 }, 1, 1, NULL },
        { 5, EG_VALUE_INT, { .i = 2 }, 0, 0, "2 is not 0 or 1" },
        { 5, EG_VALUE_INT, { .i = -1 }, 0, 0, "-1 is not 0 or 1" },
        { 5, EG_VALUE_REAL, { .r = 1.0 }, 0, 0, "is not a bool" },
        { 5, EG_VALUE_BOOL, { .i = 1 }, 1, 1, NULL },
        { 5, EG_VALUE_BOOL, { .i = 7 }, 0, 0, "7 is not 0 or 1" },
    };
    check(run_convert_rows(ctx, &r, "bool slot", to_bool,
              (int)(sizeof(to_bool) / sizeof(to_bool[0]))),
        "each cell of the conversion table for a bool slot converts or is "
        "refused with its reason");

    /* the sentences around the table */
    int around = held_put(&r, ctx, 4, EG_VALUE_REAL, value_r(1.25)) == EG_OK;
    around = around && held_put(&r, ctx, 4, 7, value_r(1.0)) == EG_BAD_REQUEST
        && reason_has(ctx, "value kind 7")
        && reason_has(ctx, "unit 'unif': slot 4 ('r')");
    around = around && held_put(&r, ctx, 4, -1, value_r(1.0)) == EG_BAD_REQUEST
        && reason_has(ctx, "value kind -1");
    around = around && held_cell(&r, ctx, 4) == bits64(1.25);
    check(around,
        "a kind other than the three is refused naming it, the unit and the "
        "slot, and the held value stays");

    struct eg_bind_desc d;
    const int32_t two_slots[2] = { 1, 2 }, same_slot[2] = { 1, 1 };
    const eg_value_kind two_kinds[2] = { EG_VALUE_INT, EG_VALUE_INT };
    const eg_value two_values[2]     = { { .i = 5 }, { .i = 6 } };
    memset(&d, 0, sizeof(d));
    d.struct_size    = sizeof(d);
    d.n_uniforms     = 2;
    d.uniform_slots  = two_slots;
    d.uniform_kinds  = NULL;
    d.uniform_values = two_values;
    int arrays       = eg_bind(ctx, r.plan, &d) == EG_BAD_REQUEST
        && reason_has(ctx, "uniform_kinds");
    d.uniform_kinds = two_kinds;
    d.uniform_slots = NULL;
    arrays          = arrays && eg_bind(ctx, r.plan, &d) == EG_BAD_REQUEST
        && reason_has(ctx, "uniform_slots");
    d.uniform_slots  = two_slots;
    d.uniform_values = NULL;
    arrays           = arrays && eg_bind(ctx, r.plan, &d) == EG_BAD_REQUEST
        && reason_has(ctx, "uniform_values");
    d.n_uniforms    = 0;
    d.uniform_slots = NULL;
    d.uniform_kinds = NULL;
    arrays          = arrays
        && eg_bind(ctx, r.plan, &d)
            == EG_OK; /* NULL arrays with no uniforms are accepted */
    check(arrays,
        "a uniform array that is NULL with n_uniforms > 0 is refused naming "
        "the member; NULL with 0 is accepted");

    d.n_uniforms     = 2;
    d.uniform_slots  = same_slot;
    d.uniform_kinds  = two_kinds;
    d.uniform_values = two_values;
    int named        = eg_bind(ctx, r.plan, &d) == EG_BAD_REQUEST
        && reason_has(ctx, "slot 1 bound twice");
    const int32_t plane_as_uniform[1] = { 0 }, out_of_range[1] = { 99 },
                  negative[1] = { -1 };
    d.n_uniforms              = 1;
    d.uniform_slots           = plane_as_uniform;
    named = named && eg_bind(ctx, r.plan, &d) == EG_BAD_REQUEST
        && reason_has(ctx, "takes a plane, not a uniform");
    d.uniform_slots = out_of_range;
    named           = named && eg_bind(ctx, r.plan, &d) == EG_BAD_REQUEST
        && reason_has(ctx, "unknown slot 99");
    d.uniform_slots = negative;
    named           = named && eg_bind(ctx, r.plan, &d) == EG_BAD_REQUEST
        && reason_has(ctx, "unknown slot -1");
    const int32_t uniform_as_plane[1] = { 1 };
    eg_plane* const one_plane[1]      = { r.held };
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes    = 1;
    d.plane_slots = uniform_as_plane;
    d.planes      = one_plane;
    named         = named && eg_bind(ctx, r.plan, &d) == EG_BAD_REQUEST
        && reason_has(ctx, "takes a uniform, not a plane");
    check(named,
        "a slot named twice, a plane named as a uniform, a uniform named as a "
        "plane and a slot out of range are each refused naming it");

    /* a desc that fails changes nothing: the first value is valid, the second
     * does not fit */
    int whole = held_put(&r, ctx, 1, EG_VALUE_INT, value_i(11)) == EG_OK;
    const int32_t pair_slots[2]       = { 1, 2 };
    const eg_value_kind pair_kinds[2] = { EG_VALUE_INT, EG_VALUE_INT };
    const eg_value pair_values[2]     = { { .i = 99 }, { .i = -5 } };
    memset(&d, 0, sizeof(d));
    d.struct_size    = sizeof(d);
    d.n_uniforms     = 2;
    d.uniform_slots  = pair_slots;
    d.uniform_kinds  = pair_kinds;
    d.uniform_values = pair_values;
    whole            = whole && eg_bind(ctx, r.plan, &d) == EG_BAD_REQUEST
        && reason_has(ctx, "slot 2 ('u32'): -5 does not fit uint32");
    whole = whole && held_cell(&r, ctx, 1) == 11;
    check(whole,
        "a desc whose second value is refused leaves the first slot's value as "
        "it was");

    /* the float32 and the emulated unit */
    struct held_rig f32;
    int ok32 = held_open(&f32, ctx, "unif32", 0xFB, 2);
    const struct convert_row to_float32[] = {
        { 1, EG_VALUE_INT, { .i = 1 << 24 }, 1, bits32(16777216.0f), NULL },
        { 1, EG_VALUE_INT, { .i = (1 << 24) + 1 }, 0, 0,
            "16777217 is not exact in float32" },
        { 1, EG_VALUE_INT, { .i = 1 << 30 }, 1, bits32(1073741824.0f), NULL },
        { 1, EG_VALUE_REAL, { .r = 0.1 }, 1, bits32(0.1f), NULL },
        { 1, EG_VALUE_REAL, { .r = 3.4028234663852886e38 }, 1,
            bits32(3.4028234663852886e38f), NULL },
        { 1, EG_VALUE_REAL, { .r = 3.4028235e38 }, 0, 0,
            "does not fit float32" },
        { 1, EG_VALUE_REAL, { .r = -3.4028235e38 }, 0, 0,
            "does not fit float32" },
        { 1, EG_VALUE_REAL, { .r = 1e39 }, 0, 0, "does not fit float32" },
        { 1, EG_VALUE_REAL, { .r = -1e39 }, 0, 0, "does not fit float32" },
        { 1, EG_VALUE_REAL, { .r = nan }, 0, 0, "is not finite" },
        { 1, EG_VALUE_BOOL, { .i = 0 }, 0, 0, "is a bool" },
    };
    check(ok32
            && run_convert_rows(ctx, &f32, "float32 slot", to_float32,
                (int)(sizeof(to_float32) / sizeof(to_float32[0]))),
        "each cell of the conversion table for a float32 slot converts or is "
        "refused with its reason");
    held_close(&f32, ctx);
    held_close(&r, ctx);
}

/* ---- unbind ----------------------------------------------------------------
 */

static void check_unbind(eg_ctx* ctx, eg_unit* axpb)
{
    enum { N = 8 };
    static double x[N], y[N];
    struct tensor tx, ty;
    eg_plane *px   = wrap(ctx, &tx, x, N, kDLFloat, 64),
             *py   = wrap(ctx, &ty, y, N, kDLFloat, 64);
    eg_plan* p     = NULL;
    const double a = 2.0, b = -1.5;
    int ok = px != NULL && py != NULL
        && plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, N, 0, NULL, NULL, &p)
            == EG_OK
        && bind(ctx, p, py, px, &a, &b) == EG_OK;
    check(ok && eg_launch(ctx, p, NULL) == EG_OK,
        "a plan with every slot bound launches");
    const int32_t y_slot[1] = { 0 }, a_slot[1] = { 2 }, both[2] = { 0, 99 },
                  twice[2] = { 1, 1 }, none[1] = { -1 }, past[1] = { 4 };
    int dropped = eg_plan_unbind(ctx, p, 1, y_slot) == EG_OK && ty.deleted == 0;
    eg_plane_free(ctx, py); /* the caller's reference; the plan's was dropped by
                               the unbind, so the plane is released now */
    dropped = dropped && ty.deleted != 0;
    check(dropped,
        "unbind drops the plan's reference to the plane of the slot: the "
        "plane's deleter runs once the caller's reference is gone");
    check(ok && eg_launch(ctx, p, NULL) == EG_BAD_REQUEST
            && reason_has(ctx, "slot 0 ('y') is unbound"),
        "an unbound slot is refused at launch naming it");
    check(eg_plan_unbind(ctx, p, 1, y_slot) == EG_BAD_REQUEST
            && reason_has(ctx, "slot 0 ('y') is unbound"),
        "unbind of a slot that is unbound already (unbind twice) is refused by "
        "name");
    int hostile = eg_plan_unbind(ctx, p, 1, a_slot) == EG_BAD_REQUEST
        && reason_has(ctx,
            "slot 2 ('a') is a uniform: a uniform is rebound, never unbound");
    hostile = hostile && eg_plan_unbind(ctx, p, 1, none) == EG_BAD_REQUEST
        && reason_has(ctx, "unknown slot -1");
    hostile = hostile && eg_plan_unbind(ctx, p, 1, past) == EG_BAD_REQUEST
        && reason_has(ctx, "unknown slot 4");
    hostile = hostile && eg_plan_unbind(ctx, p, 2, twice) == EG_BAD_REQUEST
        && reason_has(ctx, "unbound twice in one call");
    hostile = hostile && eg_plan_unbind(ctx, p, 1, NULL) == EG_BAD_REQUEST
        && reason_has(ctx, "n_slots without its array");
    hostile = hostile && eg_plan_unbind(ctx, p, -1, none) == EG_BAD_REQUEST
        && reason_has(ctx, "n_slots without its array");
    hostile = hostile && eg_plan_unbind(ctx, p, 0, NULL) == EG_OK;
    hostile = hostile && eg_plan_unbind(NULL, p, 1, y_slot) != EG_OK;
    hostile = hostile && eg_plan_unbind(ctx, NULL, 1, y_slot) == EG_BAD_REQUEST;
    check(hostile,
        "unbind refuses a uniform slot, a slot out of range or named twice, a "
        "missing array and a negative count by name; a count of 0 and a NULL "
        "context or plan are handled");

    /* rebind: the plan, the other planes and every uniform's value stayed valid
     */
    struct tensor ty2;
    double y2[N];
    memset(y2, 0, sizeof(y2));
    eg_plane* py2 = wrap(ctx, &ty2, y2, N, kDLFloat, 64);
    int rebound   = py2 != NULL && bind(ctx, p, py2, px, &a, &b) == EG_OK
        && eg_launch(ctx, p, NULL) == EG_OK;
    for (int i = 0; i < N; ++i)
        rebound = rebound && y2[i] == a * x[i] + b;
    check(rebound,
        "after an unbind the slot binds again and the plan launches with the "
        "other planes and values it kept");

    /* a failing call changes nothing */
    int atomic = eg_plan_unbind(ctx, p, 2, both) == EG_BAD_REQUEST
        && reason_has(ctx, "unknown slot 99")
        && eg_launch(ctx, p, NULL) == EG_OK;
    check(atomic,
        "an unbind that names one valid slot and one refused slot drops "
        "nothing");

    /* held: a graph or a runner holds the plan */
    eg_graph* g = NULL;
    int held = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK
        && eg_record_end(ctx, NULL, &g) == EG_OK;
    held = held && eg_plan_unbind(ctx, p, 1, y_slot) == EG_BAD_REQUEST
        && reason_has(
            ctx, "held by a graph or runner; unbind it after they are freed");
    held = held && eg_graph_free(ctx, g) == EG_OK
        && eg_plan_unbind(ctx, p, 1, y_slot) == EG_OK;
    check(held,
        "unbind of a held plan is refused by name while a graph holds it, and "
        "works after the graph is freed");
    int recording = eg_plan_free(ctx, p) == EG_OK;
    eg_plane_free(ctx, py2);
    eg_plane_free(ctx, px);
    check(recording, "a plan with an unbound slot frees");
}

/* Recording refuses an unbind, a launch allocates nothing. */
/* ---- a lookup set is read only by a unit whose map read is range-checked
 * ----- */

static void check_lookup_set_checked(eg_ctx* ctx)
{
    eg_unit *checked = NULL, *unchecked = NULL;
    const eg_status s_checked = load(ctx, "samples", 0x91, &checked);
    const eg_status s_unchecked
        = load(ctx, "samples_unchecked", 0x94, &unchecked);
    check(s_checked == EG_OK && checked != NULL,
        "a unit with an index map built checked loads");
    check(s_unchecked == EG_BAD_REQUEST && unchecked == NULL
            && reason_has(ctx, "unit 'samples_unchecked' reads a lookup set")
            && reason_has(ctx, "EG_UNIT_CHECKED"),
        "a unit with an index map and no range-checked map read is refused at "
        "load by name");
    if (checked != NULL)
        eg_unit_free(ctx, checked);
}

static void check_unbind_recording(eg_ctx* ctx, eg_unit* axpb)
{
    enum { N = 8 };
    static double x[N], y[N];
    struct tensor tx, ty;
    eg_plane *px   = wrap(ctx, &tx, x, N, kDLFloat, 64),
             *py   = wrap(ctx, &ty, y, N, kDLFloat, 64);
    eg_plan* p     = NULL;
    const double a = 2.0, b = -1.5;
    const int32_t y_slot[1] = { 0 };
    int ok                  = px != NULL && py != NULL
        && plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, N, 0, NULL, NULL, &p)
            == EG_OK
        && bind(ctx, p, py, px, &a, &b) == EG_OK;
    ok = ok && eg_record_begin(ctx) == EG_OK
        && eg_plan_unbind(ctx, p, 1, y_slot) == EG_BAD_REQUEST
        && reason_has(ctx, "while recording");
    eg_graph* g = NULL;
    ok          = ok && eg_record_end(ctx, NULL, &g) == EG_OK
        && eg_graph_free(ctx, g) == EG_OK;
    check(ok, "unbind while recording is refused by name");
    if (p != NULL)
        eg_plan_free(ctx, p);
    if (py != NULL)
        eg_plane_free(ctx, py);
    if (px != NULL)
        eg_plane_free(ctx, px);
}

/* ---- a launch allocates nothing -------------------------------------------
 */

/* The calls to the allocator while armed, process-wide: on macOS through the
 * system's own log hook, elsewhere through the test's definition of the
 * allocator functions, which the door library (loaded later) resolves to first.
 * The thread sanitizer owns the allocator: a definition of malloc in the test
 * would replace its own, so under it the count is not taken and its row says
 * NOT RUN. */
#if defined(__SANITIZE_THREAD__)
#define ALLOCATIONS_COUNTED 0
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define ALLOCATIONS_COUNTED 0
#endif
#endif
#ifndef ALLOCATIONS_COUNTED
#define ALLOCATIONS_COUNTED 1
#endif
#if ALLOCATIONS_COUNTED
static atomic_long alloc_events;
#ifdef __APPLE__
extern void (*malloc_logger)(
    uint32_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t);
static void count_allocator_event(uint32_t type, uintptr_t a, uintptr_t b,
    uintptr_t c, uintptr_t d, uint32_t e)
{
    (void)type, (void)a, (void)b, (void)c, (void)d, (void)e;
    atomic_fetch_add(&alloc_events, 1);
}
static void allocations_start(void)
{
    atomic_store(&alloc_events, 0);
    malloc_logger = count_allocator_event;
}
static long allocations_stop(void)
{
    malloc_logger = NULL;
    return atomic_load(&alloc_events);
}
#else
extern void* __libc_malloc(size_t);
extern void* __libc_calloc(size_t, size_t);
extern void* __libc_realloc(void*, size_t);
static atomic_int allocations_armed;
void* malloc(size_t n)
{
    if (atomic_load(&allocations_armed))
        atomic_fetch_add(&alloc_events, 1);
    return __libc_malloc(n);
}
void* calloc(size_t n, size_t m)
{
    if (atomic_load(&allocations_armed))
        atomic_fetch_add(&alloc_events, 1);
    return __libc_calloc(n, m);
}
void* realloc(void* p, size_t n)
{
    if (atomic_load(&allocations_armed))
        atomic_fetch_add(&alloc_events, 1);
    return __libc_realloc(p, n);
}
static void allocations_start(void)
{
    atomic_store(&alloc_events, 0);
    atomic_store(&allocations_armed, 1);
}
static long allocations_stop(void)
{
    atomic_store(&allocations_armed, 0);
    return atomic_load(&alloc_events);
}
#endif
#endif

static void check_launch_allocates_nothing(eg_ctx* ctx, eg_unit* axpb)
{
#if !ALLOCATIONS_COUNTED
    (void)ctx, (void)axpb;
    printf("NOT RUN  a launch allocates nothing: the thread sanitizer owns the "
           "allocator\n");
#else
    enum { N = 1024 };
    static double x[N], y[N];
    struct tensor tx, ty;
    eg_plane *px   = wrap(ctx, &tx, x, N, kDLFloat, 64),
             *py   = wrap(ctx, &ty, y, N, kDLFloat, 64);
    const double a = 2.0, b = -1.5;
    const eg_structure structures[2]
        = { EG_STRUCTURE_HOST_TEAM, EG_STRUCTURE_HOST_SERIAL };
    long events[2] = { -1, -1 };
    for (int k = 0; k < 2 && px != NULL && py != NULL; ++k) {
        eg_plan* p     = NULL;
        uint64_t tiles = 0;
        if (plan(ctx, axpb, structures[k], N, 0, NULL, NULL, &p) != EG_OK
            || bind(ctx, p, py, px, &a, &b) != EG_OK)
            break;
        eg_launch(ctx, p, &tiles); /* the first launch may start the team */
        allocations_start();
        for (int i = 0; i < 100; ++i)
            eg_launch(ctx, p, &tiles);
        events[k] = allocations_stop();
        eg_plan_free(ctx, p);
    }
    check(events[0] == 0 && events[1] == 0,
        "a launch allocates nothing: 100 launches of a bound plan, team and "
        "serial, make no call to the allocator");
    if (py != NULL)
        eg_plane_free(ctx, py);
    if (px != NULL)
        eg_plane_free(ctx, px);
#endif
}

/* eg_plane_new / eg_plane_dlpack: the made plane's export fields, its release, a launch on made planes against caller planes, every refusal by reason. */
static void check_alloc(eg_ctx* ctx, eg_unit* axpb) {
    enum { N = 8 };
    static double xc[N], yc[N];
    struct tensor txc, tyc;
    const int64_t shape[2] = { 2, 3 };
    struct eg_plane_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind = EG_MEM_HOST;
    d.ndim = 2;
    d.dtype_code = kDLFloat;
    d.dtype_bits = 64;
    d.shape = shape;
    d.flags = EG_PLANE_ZERO;
    eg_plane* p = NULL;
    struct DLManagedTensorVersioned* m = NULL;
    int ok = eg_plane_new(ctx, &d, &p) == EG_OK && p != NULL && eg_plane_dlpack(ctx, p, &m) == EG_OK && m != NULL;
    if (ok) {
        const DLTensor* t = &m->dl_tensor;
        const double* v = (const double*)t->data;
        ok = m->version.major == DLPACK_MAJOR_VERSION && t->data != NULL && t->ndim == 2 && t->shape[0] == 2 && t->shape[1] == 3 &&
             t->dtype.code == kDLFloat && t->dtype.bits == 64 && t->dtype.lanes == 1 && t->device.device_type == kDLCPU &&
             (t->strides == NULL || (t->strides[0] == 3 && t->strides[1] == 1));
        for (int i = 0; i < 6; ++i) ok = ok && v[i] == 0.0;
    }
    check(ok, "eg_plane_new HOST with EG_PLANE_ZERO: the export has its data, shape (2, 3), float64, kDLCPU, dense strides and zeroed bytes");
    struct DLManagedTensorVersioned* again = NULL;
    ok = ok && eg_plane_dlpack(ctx, p, &again) == EG_OK && again != NULL && again->dl_tensor.data == m->dl_tensor.data;
    if (m != NULL) m->deleter(m);
    if (again != NULL) again->deleter(again);
    check(ok && eg_plane_free(ctx, p) == EG_OK, "eg_plane_dlpack twice gives one memory; both exports released, then the plane freed");

    const struct { uint8_t code, bits; } dtypes[7] = { { kDLFloat, 64 }, { kDLFloat, 32 }, { kDLInt, 64 }, { kDLInt, 32 },
                                                       { kDLInt, 8 },    { kDLUInt, 32 },  { kDLBool, 8 } };
    ok = 1;
    for (int i = 0; i < 7; ++i) {
        eg_plane* q = NULL;
        struct DLManagedTensorVersioned* e = NULL;
        d.dtype_code = dtypes[i].code;
        d.dtype_bits = dtypes[i].bits;
        ok = ok && eg_plane_new(ctx, &d, &q) == EG_OK && eg_plane_dlpack(ctx, q, &e) == EG_OK && e->dl_tensor.dtype.code == dtypes[i].code &&
             e->dl_tensor.dtype.bits == dtypes[i].bits;
        if (e != NULL) e->deleter(e);
        eg_plane_free(ctx, q);
    }
    d.dtype_code = kDLFloat;
    d.dtype_bits = 64;
    check(ok, "eg_plane_new takes each dtype eg_plane_wrap takes (float64/32, int64/32/8, uint32, bool)");

    {   /* the memory outlives eg_plane_free and eg_ctx_free while an export is held */
        eg_ctx* other = make_ctx();
        eg_plane* q = NULL;
        struct DLManagedTensorVersioned* e = NULL;
        ok = other != NULL && eg_plane_new(other, &d, &q) == EG_OK && eg_plane_dlpack(other, q, &e) == EG_OK && eg_plane_free(other, q) == EG_OK;
        if (ok) ((double*)e->dl_tensor.data)[5] = 42.5;
        ok = ok && eg_ctx_free(other) == EG_OK && ((double*)e->dl_tensor.data)[5] == 42.5;
        if (e != NULL) e->deleter(e);
        check(ok, "a plane freed while exported keeps its memory, also across eg_ctx_free, until the export is released");
    }

    {   /* a launch on made planes == the same launch on caller planes, bitwise */
        eg_plane *pxc = wrap(ctx, &txc, xc, N, kDLFloat, 64), *pyc = wrap(ctx, &tyc, yc, N, kDLFloat, 64);
        eg_plane *pxm = NULL, *pym = NULL;
        struct DLManagedTensorVersioned *exm = NULL, *eym = NULL;
        const int64_t one[1] = { N };
        d.ndim = 1;
        d.shape = one;
        const double a = 1.25, b = -0.5;
        ok = pxc && pyc && eg_plane_new(ctx, &d, &pxm) == EG_OK && eg_plane_new(ctx, &d, &pym) == EG_OK && eg_plane_dlpack(ctx, pxm, &exm) == EG_OK &&
             eg_plane_dlpack(ctx, pym, &eym) == EG_OK;
        for (int i = 0; ok && i < N; ++i) xc[i] = ((double*)exm->dl_tensor.data)[i] = 0.1 * (i + 1);
        const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
        for (int si = 0; ok && si < 2; ++si) {
            eg_plan *pc = NULL, *pm = NULL;
            ok = plan(ctx, axpb, structures[si], N, 0, NULL, NULL, &pc) == EG_OK && bind(ctx, pc, pyc, pxc, &a, &b) == EG_OK &&
                 eg_launch(ctx, pc, NULL) == EG_OK && plan(ctx, axpb, structures[si], N, 0, NULL, NULL, &pm) == EG_OK &&
                 bind(ctx, pm, pym, pxm, &a, &b) == EG_OK && eg_launch(ctx, pm, NULL) == EG_OK &&
                 memcmp(yc, eym->dl_tensor.data, sizeof(yc)) == 0 && yc[N - 1] != 0.0;
            eg_plan_free(ctx, pc);
            eg_plan_free(ctx, pm);
        }
        check(ok, "a plan bound to eg_plane_new planes and launched (SERIAL and TEAM) writes the bytes a plan on caller planes writes");
        if (exm != NULL) exm->deleter(exm);
        if (eym != NULL) eym->deleter(eym);
        eg_plane_free(ctx, pxc);
        eg_plane_free(ctx, pyc);
        eg_plane_free(ctx, pxm);
        eg_plane_free(ctx, pym);
    }

    {   /* every refusal, by status and reason */
        eg_plane* q = NULL;
        const int64_t neg[2] = { 4, -1 }, big[2] = { INT64_MAX / 2, 4 }, good[1] = { 4 };
        struct eg_plane_desc r = d;
        r.ndim = 1;
        r.shape = good;
        ok = eg_plane_new(ctx, &r, NULL) == EG_BAD_REQUEST && reason_has(ctx, "out is NULL");
        r.kind = 9;
        ok = ok && eg_plane_new(ctx, &r, &q) == EG_BAD_REQUEST && reason_has(ctx, "unknown kind 9") && q == NULL;
        r.kind = EG_MEM_HOST;
        r.flags = 2;
        ok = ok && eg_plane_new(ctx, &r, &q) == EG_BAD_REQUEST && reason_has(ctx, "unknown flag bits 2");
        r.flags = 0;
        r.ndim = -1;
        ok = ok && eg_plane_new(ctx, &r, &q) == EG_BAD_REQUEST && reason_has(ctx, "ndim -1 without a shape");
        r.ndim = 1;
        r.shape = NULL;
        ok = ok && eg_plane_new(ctx, &r, &q) == EG_BAD_REQUEST && reason_has(ctx, "ndim 1 without a shape");
        r.ndim = 2;
        r.shape = neg;
        ok = ok && eg_plane_new(ctx, &r, &q) == EG_BAD_REQUEST && reason_has(ctx, "shape[1] is negative");
        r.shape = big;
        ok = ok && eg_plane_new(ctx, &r, &q) == EG_BAD_REQUEST && reason_has(ctx, "the size overflows");
        r.ndim = 1;
        r.shape = good;
        r.dtype_bits = 16;
        ok = ok && eg_plane_new(ctx, &r, &q) == EG_NOT_WRITTEN && reason_has(ctx, "dtype (code 2, bits 16) is not one eagle runs");
        r.dtype_bits = 64;
        r.kind = EG_MEM_DEVICE;
        ok = ok && eg_plane_new(ctx, &r, &q) == EG_NOT_WRITTEN && reason_has(ctx, "DEVICE memory on a host-only context");
        r.kind = EG_MEM_PINNED;
        ok = ok && eg_plane_new(ctx, &r, &q) == EG_NOT_WRITTEN && reason_has(ctx, "PINNED memory on a host-only context");
        ok = ok && eg_plane_new(ctx, NULL, &q) == EG_BAD_REQUEST && q == NULL;
        check(ok, "eg_plane_new: a NULL out, a bad kind, an unknown flag bit, a bad ndim or shape, a negative extent, an overflow, an unknown dtype, and "
                  "PINNED or DEVICE on a host-only context each refused by status and reason");
    }
    {
        eg_plane* q = NULL;
        struct DLManagedTensorVersioned* e = NULL;
        d.ndim = 1;
        d.shape = shape;
        ok = eg_plane_new(ctx, &d, &q) == EG_OK && eg_plane_dlpack(ctx, q, NULL) == EG_BAD_REQUEST && reason_has(ctx, "out is NULL");
        ok = ok && eg_plane_dlpack(ctx, NULL, &e) == EG_BAD_REQUEST && e == NULL && reason_has(ctx, "plane is NULL");
        ok = ok && eg_plane_free(ctx, q) == EG_OK && eg_plane_dlpack(ctx, q, &e) == EG_BAD_REQUEST && e == NULL;
        check(ok, "eg_plane_dlpack: a NULL out, a NULL plane and a freed plane each refused BAD_REQUEST by reason");
    }
    { /* the member a plane sits on: the default and member 0 are the host's one
         member, another is refused by name */
        eg_plane *q0 = NULL, *q1 = NULL, *q2 = NULL;
        struct eg_plane_desc m = d;
        m.device               = EG_DEVICE_DEFAULT;
        ok                     = eg_plane_new(ctx, &m, &q0) == EG_OK;
        m.device               = 0;
        ok                     = ok && eg_plane_new(ctx, &m, &q1) == EG_OK;
        check(ok,
            "eg_plane_new with device EG_DEVICE_DEFAULT and with member 0: "
            "both the host's one member");
        m.device = 1;
        ok       = eg_plane_new(ctx, &m, &q2) == EG_BAD_REQUEST && q2 == NULL
            && reason_has(ctx, "host-only context: it has one member");
        check(ok,
            "eg_plane_new on member 1 of a host-only context: BAD_REQUEST, "
            "\"host-only context: it has one member\"");
        struct eg_plane_desc old = d;
        old.struct_size = (uint32_t)offsetof(struct eg_plane_desc, device);
        eg_plane* q3    = NULL;
        check(eg_plane_new(ctx, &old, &q3) == EG_BAD_REQUEST && q3 == NULL
                && refused_size(ctx, "eg_plane_desc",
                    (uint32_t)offsetof(struct eg_plane_desc, device),
                    sizeof(old)),
            "eg_plane_new with a struct_size that stops before device: "
            "refused naming both sizes");
        eg_plane_free(ctx, q0);
        eg_plane_free(ctx, q1);
    }
    { /* a wrapped plane states its member by its DLPack device: only the host's
         is taken */
        static double w[4];
        struct tensor t;
        eg_plane* q = NULL;
        tensor_init(&t, w, 4, 64);
        t.managed.dl_tensor.device.device_id = 1;
        ok = eg_plane_wrap(ctx, &t.managed, &q) == EG_BAD_REQUEST && q == NULL
            && t.deleted == 0 && reason_has(ctx, "host memory has one member");
        check(ok,
            "eg_plane_wrap of a kDLCPU tensor of device 1: BAD_REQUEST by "
            "name, the caller keeps the tensor");
        t.managed.dl_tensor.device.device_id   = 0;
        t.managed.dl_tensor.device.device_type = kDLCUDA;
        ok = eg_plane_wrap(ctx, &t.managed, &q) != EG_OK && q == NULL
            && t.deleted == 0 && reason_has(ctx, "host-only context");
        check(ok,
            "eg_plane_wrap of a kDLCUDA tensor on a host-only context: refused "
            "by name, the caller keeps the tensor");
    }
}

/* eg_runner_figures and eg_plan_entry_figures on the host: no launch figures and no device entry, by a flag and -1, not by
 * zeros; the OUTPUT struct rule and the refusals by status and reason. */
static void check_figures(eg_ctx* ctx) {
    static double k[RN], limit[RN];
    static unsigned char mask[RN];
    struct tensor t[3];
    count_inputs(k, limit, mask);
    eg_unit* c1 = NULL;
    check(load(ctx, "count1", 0xD1, &c1) == EG_OK, "eg_unit_load count1 for the figures");
    if (c1 == NULL) return;
    eg_plan* p = count_plan(ctx, c1, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t);
    eg_runner* r = NULL;
    const struct eg_runner_desc d = runner_desc(&p, 1, 1000);
    int ok = p != NULL && eg_runner_new(ctx, &d, &r) == EG_OK;
    struct eg_runner_figures f;
    struct eg_entry_figures e;
    memset(&f, 0x55, sizeof(f));
    f.struct_size = sizeof(f);
    memset(&e, 0x55, sizeof(e));
    e.struct_size = sizeof(e);
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    for (int pass = 0; pass < 2; ++pass) { /* before and after a run: a host runner has no launch either way */
        ok = ok && eg_runner_figures(ctx, r, &f) == EG_OK && f.struct_size == sizeof(f) && f.mode == EG_MODE_HOST &&
             f.block == -1 && f.chunk == -1 && f.grid == -1 && f.steps_reverse == EG_STEPS_REVERSE_PER_STEP;
        if (pass == 0) ok = ok && eg_run(ctx, r, &rep) == EG_OK;
    }
    check(ok, "eg_runner_figures on a host runner, before and after eg_run: mode HOST, block, chunk and grid -1");
    ok = eg_plan_entry_figures(ctx, p, &e) == EG_OK && e.struct_size == sizeof(e) && e.flags == 0 && e.regs == 0 &&
         e.max_threads == 0 && e.persist_regs == 0 && e.persist_max_threads == 0 && e.local_bytes == 0 &&
         e.shared_bytes == 0 && e.const_bytes == 0;
    check(ok, "eg_plan_entry_figures on a host plan: EG_ENTRY_DEVICE clear, every figure 0");
    struct eg_runner_figures shorter;
    memset(&shorter, 0x55, sizeof(shorter));
    shorter.struct_size = 2 * sizeof(uint32_t);
    ok                  = eg_runner_figures(ctx, r, &shorter) == EG_BAD_REQUEST
        && shorter.struct_size == 2 * sizeof(uint32_t)
        && shorter.mode == (eg_run_mode)0x55555555
        && refused_size(
            ctx, "eg_runner_figures", 2 * sizeof(uint32_t), sizeof(shorter));
    check(ok,
        "eg_runner_figures of a short struct is refused naming both sizes and "
        "writes nothing");
    struct eg_runner_figures zero;
    memset(&zero, 0, sizeof(zero));
    ok = eg_runner_figures(ctx, r, NULL) == EG_BAD_REQUEST && reason_has(ctx, "eg_runner_figures is NULL");
    ok = ok && eg_runner_figures(ctx, r, &zero) == EG_BAD_REQUEST
        && refused_size(ctx, "eg_runner_figures", 0, sizeof(zero));
    ok = ok && eg_runner_figures(ctx, NULL, &f) == EG_BAD_REQUEST && reason_has(ctx, "runner is NULL");
    ok = ok && eg_plan_entry_figures(ctx, p, NULL) == EG_BAD_REQUEST && reason_has(ctx, "eg_entry_figures is NULL");
    ok = ok && eg_plan_entry_figures(ctx, NULL, &e) == EG_BAD_REQUEST && reason_has(ctx, "plan is NULL");
    check(ok, "eg_runner_figures and eg_plan_entry_figures: a NULL out, a zero struct_size and a NULL handle refused BAD_REQUEST by reason");
    check(eg_runner_free(ctx, r) == EG_OK && eg_plan_free(ctx, p) == EG_OK && eg_unit_free(ctx, c1) == EG_OK,
          "eg_runner_free, eg_plan_free and eg_unit_free after the figures");
    /* eg_reverse checks its runner at the entry like every other entry that
     * takes one: NULL, a pointer the door never made, and a freed runner. */
    struct eg_bind_desc none;
    memset(&none, 0, sizeof(none));
    none.struct_size = sizeof(none);
    ok               = eg_reverse(ctx, NULL, &none, &none) == EG_BAD_REQUEST
        && reason_has(ctx, "runner is NULL");
    ok = ok
        && eg_reverse(ctx, (eg_runner*)(uintptr_t)0x7f0000001000, &none, &none)
            == EG_BAD_REQUEST
        && reason_has(ctx, "not a live handle");
    ok = ok && eg_reverse(ctx, r, &none, &none) == EG_BAD_REQUEST
        && reason_has(ctx, "not a live handle");
    check(ok,
        "eg_reverse of a NULL, an unknown and a freed runner is refused "
        "BAD_REQUEST by name, not dereferenced");
}

/* One run of `unit` on fresh planes, the oracle of the reset rows: its report and planes. */
static eg_status reset_fresh_run(eg_ctx* ctx, eg_unit* unit, eg_structure structure, int64_t every, double theta,
                                 int64_t max_steps, double* k, double* limit, unsigned char* mask, struct eg_run_report* rep) {
    struct tensor t[3];
    count_inputs(k, limit, mask);
    eg_plan* p = count_plan(ctx, unit, structure, k, limit, mask, t);
    eg_runner* r = NULL;
    struct eg_runner_desc d = runner_desc(&p, 1, max_steps);
    d.every = every;
    if (theta > 0) d.flags = EG_RUN_REORDER, d.reorder_theta = theta;
    eg_status s = p ? eg_runner_new(ctx, &d, &r) : EG_FAULT;
    if (s == EG_OK) s = eg_plan_free(ctx, p);
    memset(rep, 0, sizeof(*rep));
    rep->struct_size = sizeof(*rep);
    if (s == EG_OK) s = eg_run(ctx, r, rep);
    return s == EG_OK ? eg_runner_free(ctx, r) : s;
}

/* Run to completion, eg_runner_reset, write the inputs again, run again: planes and report bitwise those of a fresh runner. */
static void reset_case(eg_ctx* ctx, eg_unit* unit, eg_structure structure, int64_t every, double theta, int64_t max_steps,
                       const char* what) {
    static double k[RN], limit[RN], kf[RN], limitf[RN];
    static unsigned char mask[RN], maskf[RN];
    struct tensor t[3];
    struct eg_run_report fresh, again, first;
    eg_status s = reset_fresh_run(ctx, unit, structure, every, theta, max_steps, kf, limitf, maskf, &fresh);
    count_inputs(k, limit, mask);
    eg_plan* p = count_plan(ctx, unit, structure, k, limit, mask, t);
    eg_runner* r = NULL;
    struct eg_runner_desc d = runner_desc(&p, 1, max_steps);
    d.every = every;
    if (theta > 0) d.flags = EG_RUN_REORDER, d.reorder_theta = theta;
    if (s == EG_OK) s = p ? eg_runner_new(ctx, &d, &r) : EG_FAULT;
    if (s == EG_OK) s = eg_plan_free(ctx, p);
    memset(&first, 0, sizeof(first));
    first.struct_size = sizeof(first);
    again = first;
    if (s == EG_OK) s = eg_run(ctx, r, &first);
    if (s == EG_OK) s = eg_runner_reset(ctx, r);
    int cleared = 1;
    for (int64_t i = 0; i < RN; ++i) cleared &= mask[i] == 0;    /* every sample live again, read back from the caller's plane */
    count_inputs(k, limit, mask);
    if (s == EG_OK) s = eg_run(ctx, r, &again);
    int same = memcmp(k, kf, sizeof(k)) == 0 && memcmp(limit, limitf, sizeof(limit)) == 0 && memcmp(mask, maskf, sizeof(mask)) == 0;
    same = same && again.mode == fresh.mode && again.n == fresh.n && again.finished == fresh.finished && again.launches == fresh.launches &&
           again.steps == fresh.steps && again.mapped == fresh.mapped && again.compactions == fresh.compactions &&
           again.reorders == fresh.reorders && again.flags == fresh.flags;
    check(s == EG_OK && cleared && same, what);
    eg_runner_free(ctx, r);
}

/* eg_runner_reset: plain, active-set, reordering-set and steps-AUTO runners start over; the refusals. */
static void check_reset(eg_ctx* ctx) {
    eg_unit *c1 = NULL, *a1 = NULL, *ua = NULL, *uaa = NULL;
    check(load(ctx, "count1", 0xD1, &c1) == EG_OK && load(ctx, "count1a", 0xE1, &a1) == EG_OK && load(ctx, "countA", 0xF1, &ua) == EG_OK &&
              load(ctx, "countAa", 0xF2, &uaa) == EG_OK,
          "eg_unit_load count1, count1a, countA and countAa for eg_runner_reset");
    if (c1 == NULL || a1 == NULL || ua == NULL || uaa == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    for (int si = 0; si < 2; ++si) {
        eg_host_threads(ctx, si == 0 ? 1 : 3);
        reset_case(ctx, c1, structures[si], 0, 0.0, 1000, "eg_runner_reset: a plain runner run again equals a fresh runner (bitwise planes, same report)");
        reset_case(ctx, a1, structures[si], 4, 0.0, 1000, "eg_runner_reset: an active-set runner run again equals a fresh runner");
        reset_case(ctx, a1, structures[si], 4, 0.5, 1000, "eg_runner_reset: a reordering active-set runner run again equals a fresh runner");
        reset_case(ctx, ua, structures[si], 0, 0.0, 1000, "eg_runner_reset: a steps AUTO runner run again equals a fresh runner");
        reset_case(ctx, uaa, structures[si], 0, 0.0, 1000, "eg_runner_reset: a steps AUTO runner with an active set run again equals a fresh runner");
    }
    static double k[RN], limit[RN];
    static unsigned char mask[RN];
    struct tensor t[3];
    count_inputs(k, limit, mask);
    eg_plan* p = count_plan(ctx, c1, EG_STRUCTURE_HOST_SERIAL, k, limit, mask, t);
    eg_runner* r = NULL;
    const struct eg_runner_desc d = runner_desc(&p, 1, 100);
    int ok = p != NULL && eg_runner_new(ctx, &d, &r) == EG_OK;
    ok = ok && eg_runner_reset(ctx, NULL) == EG_BAD_REQUEST && reason_has(ctx, "runner");
    ok = ok && eg_record_begin(ctx) == EG_OK && eg_runner_reset(ctx, r) == EG_BAD_REQUEST && reason_has(ctx, "eg_runner_reset while recording");
    eg_graph* g = NULL;
    ok = ok && eg_record_end(ctx, NULL, &g) == EG_OK && eg_graph_free(ctx, g) == EG_OK;
    check(ok, "eg_runner_reset: a NULL runner and a call while recording refused BAD_REQUEST by reason");
    eg_runner_free(ctx, r);
    eg_plan_free(ctx, p);
    eg_unit_free(ctx, c1);
    eg_unit_free(ctx, a1);
    eg_unit_free(ctx, ua);
    eg_unit_free(ctx, uaa);
}

/* A door built without the device group: every device-group call is NOT_WRITTEN by the same reason, but eg_sync, which is OK. */
static void check_no_device_group(eg_ctx* ctx) {
    int32_t count = -1;
    struct eg_device_props props;
    memset(&props, 0, sizeof(props));
    props.struct_size = sizeof(props);
    const char* none = "the device group is not built";
    int ok = eg_device_count(ctx, &count) == EG_OK && count == 0;
    ok = ok && eg_device_props(ctx, 0, &props) == EG_NOT_WRITTEN && reason_has(ctx, none);
    ok = ok && eg_stream_use(ctx, 0) == EG_NOT_WRITTEN && reason_has(ctx, "eg_stream_use: the device group is not built");
    ok = ok && eg_sync(ctx) == EG_OK;
    check(ok, "a door without the device group: eg_device_count OK with 0, eg_device_props and eg_stream_use "
              "NOT_WRITTEN (\"the device group is not built\"), eg_sync OK");
}

/* eg_device_count answers on a host context in either build; a device context is made when the driver sees a device and
 * refused BAD_REQUEST naming the count (or the driver) when it sees none. A door without the device group refuses it
 * NOT_WRITTEN. */
static void check_device_count(eg_ctx* ctx) {
    int32_t count = -1;
    check(eg_device_count(ctx, &count) == EG_OK && count >= 0 && eg_device_count(ctx, NULL) == EG_BAD_REQUEST,
          "eg_device_count on a host context: OK with a count of 0 or more, a NULL count BAD_REQUEST");
    const int built = device_group;
    struct eg_ctx_settings st;
    memset(&st, 0, sizeof(st));
    st.struct_size = sizeof(st);
    st.abi_major = EG_DOOR_VERSION_MAJOR;
    st.flags = EG_CTX_DEVICE;
    eg_ctx* dev = NULL;
    const eg_status made = eg_ctx_new(&st, &dev);
    int ok;
    if (!built)
        ok = made == EG_NOT_WRITTEN && reason_has(dev, "the device group is not built");
    else if (count == 0)
        ok = made == EG_BAD_REQUEST && (reason_has(dev, "the driver sees 0 device(s)") || reason_has(dev, "no CUDA driver could be opened"));
    else
        ok = made == EG_OK;
    check(ok, "a device context: made when the driver sees a device, BAD_REQUEST naming the count or the driver when it sees none, "
              "NOT_WRITTEN without the device group");
    eg_ctx_free(dev);
    eg_ctx* host = make_ctx();
    int32_t again = -1;
    check(host != NULL && eg_device_count(host, &again) == EG_OK && again == count, "host contexts work and see the same count");
    eg_ctx_free(host);
}

/* A host context is one queue: the three stream calls refuse it BAD_REQUEST by the same words, in either build of the door,
 * and a NULL stream pointer is refused after the context kind; no capture blocks that queue. */
static void check_host_streams(eg_ctx* ctx) {
    uint64_t stream = 7;
    const char* why = "host-only context: it has one queue";
    check(eg_stream_new(ctx, "cuda:0", &stream) == EG_BAD_REQUEST && reason_has(ctx, "eg_stream_new") && reason_has(ctx, why) &&
              stream == 7,
          "eg_stream_new on a host context: BAD_REQUEST (host-only context: it has one queue), the handle untouched");
    check(eg_stream_new(ctx, NULL, &stream) == EG_BAD_REQUEST && reason_has(ctx, why),
          "eg_stream_new with no device text on a host context: the same refusal");
    check(eg_stream_free(ctx, 1) == EG_BAD_REQUEST && reason_has(ctx, "eg_stream_free") && reason_has(ctx, why),
          "eg_stream_free on a host context: BAD_REQUEST (host-only context: it has one queue)");
    check(eg_stream_sync(ctx, 1) == EG_BAD_REQUEST && reason_has(ctx, "eg_stream_sync") && reason_has(ctx, why),
          "eg_stream_sync on a host context: BAD_REQUEST (host-only context: it has one queue)");
    int32_t blocked = 7;
    check(eg_stream_blocked(ctx, &blocked) == EG_OK && blocked == EG_STREAM_FREE, "eg_stream_blocked on a host context: EG_STREAM_FREE, no capture keeps its queue from taking work");
    check(eg_stream_blocked(ctx, NULL) == EG_BAD_REQUEST && reason_has(ctx, "eg_stream_blocked: blocked is NULL"), "eg_stream_blocked without a place for the answer: BAD_REQUEST by name");
}

/* Events on a host context: record stamps a steady clock, elapsed is the difference of two stamps in milliseconds, an event
 * never recorded and a NULL pointer are refused by name, and a recording refuses every event call but new and free. */
static void check_host_events(eg_ctx* ctx) {
    eg_event *a = NULL, *b = NULL, *foreign = NULL;
    double ms = -1.0;
    check(eg_event_new(ctx, &a) == EG_OK && eg_event_new(ctx, &b) == EG_OK && a != NULL && b != NULL && a != b &&
              eg_event_new(ctx, NULL) == EG_BAD_REQUEST && reason_has(ctx, "out is NULL"),
          "eg_event_new on a host context: two events, a NULL out BAD_REQUEST");
    check(eg_event_elapsed(ctx, a, b, &ms) == EG_BAD_REQUEST && reason_has(ctx, "start event was never recorded") &&
              eg_event_wait(ctx, a) == EG_BAD_REQUEST && reason_has(ctx, "never recorded"),
          "an event never recorded: eg_event_elapsed and eg_event_wait BAD_REQUEST by name");
    check(eg_event_record(ctx, a) == EG_OK && eg_event_elapsed(ctx, a, b, &ms) == EG_BAD_REQUEST &&
              reason_has(ctx, "stop event was never recorded"),
          "eg_event_elapsed with only the start recorded: BAD_REQUEST naming the stop event");
    struct timespec nap = { 0, 2000000 };
    nanosleep(&nap, NULL);
    check(eg_event_record(ctx, b) == EG_OK && eg_event_wait(ctx, a) == EG_OK && eg_event_elapsed(ctx, a, b, &ms) == EG_OK &&
              ms >= 2.0 && ms < 2000.0,
          "eg_event_record twice, eg_event_wait OK, eg_event_elapsed >= the 2 ms slept (a steady clock)");
    check(eg_event_elapsed(ctx, b, a, &ms) == EG_OK && ms <= -2.0, "eg_event_elapsed with the events swapped: negative");
    check(eg_event_elapsed(ctx, a, b, NULL) == EG_BAD_REQUEST && reason_has(ctx, "ms is NULL") &&
              eg_event_record(ctx, NULL) == EG_BAD_REQUEST && eg_event_wait(ctx, NULL) == EG_BAD_REQUEST &&
              eg_event_elapsed(ctx, NULL, b, &ms) == EG_BAD_REQUEST,
          "a NULL ms or event: BAD_REQUEST");
    check(eg_record_begin(ctx) == EG_OK && eg_event_record(ctx, a) == EG_BAD_REQUEST && reason_has(ctx, "eager level") &&
              eg_event_wait(ctx, a) == EG_BAD_REQUEST && eg_event_elapsed(ctx, a, b, &ms) == EG_BAD_REQUEST &&
              eg_record_abort(ctx) == EG_OK,
          "inside a recording: eg_event_record, eg_event_wait and eg_event_elapsed BAD_REQUEST (eager level)");
    check(eg_event_free(ctx, a) == EG_OK && eg_event_free(ctx, a) == EG_BAD_REQUEST && eg_event_free(ctx, NULL) == EG_OK &&
              eg_event_record(ctx, a) == EG_BAD_REQUEST && eg_event_free(ctx, b) == EG_OK,
          "eg_event_free: once, a second free and a freed event BAD_REQUEST, NULL OK");
    eg_ctx* other = make_ctx();
    check(other != NULL && eg_event_new(other, &foreign) == EG_OK && eg_event_record(ctx, foreign) == EG_BAD_REQUEST &&
              reason_has(ctx, "not a live handle of this context") && eg_event_free(other, foreign) == EG_OK,
          "an event of another context: BAD_REQUEST");
    eg_ctx_free(other);
}

/* ---- eg_scan ------------------------------------------------------------------ */

static eg_status scan_do(eg_ctx* ctx, eg_plane* in, eg_plane* out, eg_scan_op op, uint32_t flags) {
    struct eg_scan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = flags;
    d.in = in;
    d.out = out;
    d.op = op;
    return eg_scan(ctx, &d);
}

enum { SCAN_MAX_N = 100000 };

/* One scan over n values held as 64-bit integers, converted to and from the plane's type: the oracle is the left-to-right loop
 * in wide arithmetic, which is exact for the whole numbers used (a real sum of whole numbers below 2^24 is exact in any
 * grouping). Unsigned and signed sums wrap, so the oracle wraps to the plane's width. */
static long long scan_wrap(long long v, uint8_t code, uint8_t bits) {
    if (code == kDLFloat) return v;
    if (bits == 32) return code == kDLUInt ? (long long)(uint32_t)v : (long long)(int32_t)v;
    return v;
}

static void scan_store(void* buf, int i, long long v, uint8_t code, uint8_t bits) {
    if (code == kDLFloat) {
        if (bits == 32) ((float*)buf)[i] = (float)v; else ((double*)buf)[i] = (double)v;
    } else if (bits == 32) {
        if (code == kDLUInt) ((uint32_t*)buf)[i] = (uint32_t)v; else ((int32_t*)buf)[i] = (int32_t)v;
    } else {
        if (code == kDLUInt) ((uint64_t*)buf)[i] = (uint64_t)v; else ((int64_t*)buf)[i] = v;
    }
}

static long long scan_load(const void* buf, int i, uint8_t code, uint8_t bits) {
    if (code == kDLFloat) return bits == 32 ? (long long)((const float*)buf)[i] : (long long)((const double*)buf)[i];
    if (bits == 32) return code == kDLUInt ? (long long)((const uint32_t*)buf)[i] : (long long)((const int32_t*)buf)[i];
    return code == kDLUInt ? (long long)((const uint64_t*)buf)[i] : ((const int64_t*)buf)[i];
}

/* The value of a real plane at @p i, as stored (an infinity stays one: converting it to an integer is undefined in C). */
static double scan_load_real(const void* buf, int i, uint8_t bits) {
    return bits == 32 ? (double)((const float*)buf)[i] : ((const double*)buf)[i];
}

/* Whether @p got is a valid exclusive identity beside the input @p x: at least x for a minimum, at most x for a maximum, compared in the plane's own signedness. */
static int scan_identity_ok(long long got, long long x, uint8_t code, int minimum) {
    if (code == kDLUInt) return minimum ? (unsigned long long)got >= (unsigned long long)x : (unsigned long long)got <= (unsigned long long)x;
    return minimum ? got >= x : got <= x;
}

/* Inclusive and exclusive scans of every op over the sizes that straddle the 1024-element block, one type. The exclusive
 * identity of min and max is not a whole number a 64-bit integer holds for every type, so on an integer plane its first
 * element is checked as "at least every input" (min: the largest value, max: the smallest); on a real plane it is the
 * infinity of that sign exactly. The rest is checked by the loop. */
static int scan_type_ok(eg_ctx* ctx, uint8_t code, uint8_t bits) {
    static const int sizes[] = { 0, 1, 2, 1023, 1024, 1025, 2048, 4097, SCAN_MAX_N };
    static unsigned char in[SCAN_MAX_N * 8], out[SCAN_MAX_N * 8];
    for (int i = 0; i < SCAN_MAX_N; ++i)
        scan_store(in, i, code == kDLFloat ? (long long)((i * 7919) % 201 - 100) : (long long)((i * 2654435761u) % 100003) * 40000 - (code == kDLInt ? 2000000000 : 0), code, bits);
    int ok = 1;
    for (size_t si = 0; ok && si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        const int n = sizes[si];
        struct tensor ti, to;
        eg_plane* pi = wrap(ctx, &ti, in, n, code, bits);
        eg_plane* po = wrap(ctx, &to, out, n, code, bits);
        ok = pi && po;
        for (int op = EG_SCAN_SUM; ok && op <= EG_SCAN_MAX; ++op)
            for (int ex = 0; ok && ex < 2; ++ex) {
                memset(out, 0x55, sizeof(out));
                ok = scan_do(ctx, pi, po, op, ex ? EG_SCAN_EXCLUSIVE : 0) == EG_OK;
                long long fold = 0;
                for (int i = 0; ok && i < n; ++i) {
                    const long long x = scan_load(in, i, code, bits);
                    const long long prior = fold;
                    fold = i == 0 && op != EG_SCAN_SUM ? x : op == EG_SCAN_SUM ? scan_wrap(fold + x, code, bits) : op == EG_SCAN_MIN ? (x < fold ? x : fold) : (x > fold ? x : fold);
                    if (ex && i == 0 && op != EG_SCAN_SUM && code == kDLFloat) ok = scan_load_real(out, 0, bits) == (op == EG_SCAN_MIN ? INFINITY : -INFINITY);
                    else if (ex && i == 0) ok = op == EG_SCAN_SUM ? scan_load(out, 0, code, bits) == 0 : scan_identity_ok(scan_load(out, 0, code, bits), x, code, op == EG_SCAN_MIN);
                    else ok = scan_load(out, i, code, bits) == (ex ? prior : fold);
                }
            }
        eg_plane_free(ctx, pi);
        eg_plane_free(ctx, po);
    }
    return ok;
}

static eg_plane* wrap_2d_scan(eg_ctx* ctx, struct tensor* t) {
    static double buf[200];
    eg_plane* p = NULL;
    tensor_init(t, buf, 1, 64);
    tensor_as(t, kDLFloat, 64);
    tensor_2d(t, 10, 20);
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

/* The refusals by name, the recording, the description, the reverse, and a real sum that is the same bits at any thread count. */
static void check_scan(eg_ctx* ctx) {
    check(scan_type_ok(ctx, kDLInt, 32), "eg_scan int32: sum, min, max, both forms, sizes 0 to 100000 equal the left-to-right loop (the sum wraps)");
    check(scan_type_ok(ctx, kDLInt, 64), "eg_scan int64: sum, min, max, both forms, sizes 0 to 100000 equal the left-to-right loop");
    check(scan_type_ok(ctx, kDLUInt, 32), "eg_scan uint32: sum, min, max, both forms, sizes 0 to 100000 equal the left-to-right loop (the sum wraps)");
    check(scan_type_ok(ctx, kDLUInt, 64), "eg_scan uint64: sum, min, max, both forms, sizes 0 to 100000 equal the left-to-right loop");
    check(scan_type_ok(ctx, kDLFloat, 32), "eg_scan float32: sum, min, max, both forms, sizes 0 to 100000 equal the left-to-right loop (whole numbers)");
    check(scan_type_ok(ctx, kDLFloat, 64), "eg_scan float64: sum, min, max, both forms, sizes 0 to 100000 equal the left-to-right loop (whole numbers)");

    static double x[SCAN_MAX_N], one[SCAN_MAX_N], many[SCAN_MAX_N];
    static float xf[SCAN_MAX_N];
    for (int i = 0; i < SCAN_MAX_N; ++i) {
        x[i] = sin((double)i * 0.37) * 1.0e3 + 1.0e-3 * (i % 7);
        xf[i] = (float)x[i];
    }
    struct tensor tx, t1, tm;
    eg_plane* px = wrap(ctx, &tx, x, SCAN_MAX_N, kDLFloat, 64);
    eg_plane* p1 = wrap(ctx, &t1, one, SCAN_MAX_N, kDLFloat, 64);
    eg_plane* pm = wrap(ctx, &tm, many, SCAN_MAX_N, kDLFloat, 64);
    eg_host_threads(ctx, 1);
    int ok = px && p1 && pm && scan_do(ctx, px, p1, EG_SCAN_SUM, 0) == EG_OK;
    eg_host_threads(ctx, 4);
    ok = ok && scan_do(ctx, px, pm, EG_SCAN_SUM, 0) == EG_OK && memcmp(one, many, sizeof(one)) == 0;
    /* the bound |out[i] - exact| <= i * u * sum(|in[0..i]|), the exact value from long double */
    long double exact = 0, mag = 0;
    for (int i = 0; ok && i < SCAN_MAX_N; ++i) {
        exact += (long double)x[i];
        mag += fabsl((long double)x[i]);
        ok = fabsl((long double)many[i] - exact) <= (long double)(i + 1) * 1.1102230246251565e-16L * mag;
    }
    check(ok, "eg_scan float64 sum: the same bits with 1 and with 4 threads, within i * u * sum(|in|) of a long double sum");
    eg_host_threads(ctx, 0);

    struct tensor t2, to2, tb, tl;
    eg_plane *p2 = wrap_2d_scan(ctx, &t2), *po2 = wrap(ctx, &to2, many, SCAN_MAX_N, kDLFloat, 64);
    check(p2 && scan_do(ctx, p2, po2, EG_SCAN_SUM, 0) == EG_BAD_REQUEST && reason_has(ctx, "run-time axes") && reason_has(ctx, "g.scan"),
          "eg_scan of a plane of two axes: BAD_REQUEST naming the group over that axis as the way");
    eg_plane* pl = wrap(ctx, &tl, many, 10, kDLFloat, 64);
    tl.managed.dl_tensor.dtype.lanes = 3;
    check(pl && scan_do(ctx, pl, po2, EG_SCAN_SUM, 0) == EG_NOT_WRITTEN && reason_has(ctx, "rank above zero"),
          "eg_scan of a value of rank above zero: NOT_WRITTEN by name");
    eg_plane* pb = wrap(ctx, &tb, many, 10, kDLInt, 8);
    check(pb && scan_do(ctx, pb, pb, EG_SCAN_SUM, 0) == EG_NOT_WRITTEN && reason_has(ctx, "int32, int64, uint32, uint64, float32, float64"),
          "eg_scan of an int8 plane: NOT_WRITTEN naming the six types");
    check(scan_do(ctx, px, px, EG_SCAN_SUM, 0) == EG_BAD_REQUEST && reason_has(ctx, "overlaps"),
          "eg_scan with out the plane of in: BAD_REQUEST (overlap)");
    struct tensor ts, tshort;
    eg_plane* pf = wrap(ctx, &ts, xf, SCAN_MAX_N, kDLFloat, 32);
    eg_plane* pshort = wrap(ctx, &tshort, many, 5, kDLFloat, 64);
    check(scan_do(ctx, px, pf, EG_SCAN_SUM, 0) == EG_BAD_REQUEST && reason_has(ctx, "dtype differs") &&
              scan_do(ctx, px, pshort, EG_SCAN_SUM, 0) == EG_BAD_REQUEST && reason_has(ctx, "extent differs"),
          "eg_scan with out of another type or another extent: BAD_REQUEST");
    check(scan_do(ctx, px, pm, 9, 0) == EG_BAD_REQUEST && scan_do(ctx, px, pm, EG_SCAN_SUM, 2) == EG_BAD_REQUEST &&
              scan_do(ctx, NULL, pm, EG_SCAN_SUM, 0) == EG_BAD_REQUEST && eg_scan(ctx, NULL) == EG_BAD_REQUEST,
          "eg_scan with an unknown op, unknown flag bits, a NULL plane or a NULL descriptor: BAD_REQUEST");

    /* recorded, described and replayed over changed input */
    eg_graph* g = NULL;
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    memset(many, 0, 100 * sizeof(double));
    ok = eg_record_begin(ctx) == EG_OK && scan_do(ctx, px, pm, EG_SCAN_MAX, EG_SCAN_EXCLUSIVE) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK &&
         many[0] == 0.0 && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 1 && d.nodes[0].kind == EG_GNODE_SCAN && d.nodes[0].side == EG_GSIDE_HOST &&
         d.nodes[0].n_planes == 2 && d.nodes[0].planes[0] == px && d.nodes[0].access[0] == 1 && d.nodes[0].planes[1] == pm && d.nodes[0].access[1] == 2;
    x[0] = 5.0;
    x[1] = 9.0;
    x[2] = 1.0;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && many[0] < -1.0e300 && many[1] == 5.0 && many[2] == 9.0 && many[3] == 9.0;
    x[0] = -7.0;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && many[1] == -7.0 && many[2] == 9.0;
    check(ok, "eg_scan recorded: one EG_GNODE_SCAN reading in and writing out; a replay reads the plane as it is then (exclusive max, identity first)");
    eg_graph_free(ctx, g);

    struct eg_record_end_desc diff;
    memset(&diff, 0, sizeof(diff));
    diff.struct_size = sizeof(diff);
    diff.flags = EG_RECORD_DIFF;
    g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && scan_do(ctx, px, pm, EG_SCAN_SUM, 0) == EG_OK;
    check(ok && eg_record_end(ctx, &diff, &g) == EG_OK && g != NULL,
        "eg_scan in a DIFF recording: accepted (its reverse is the suffix scan "
        "of the adjoint, values in the reverse rows below)");
    int32_t flag = -1;
    check(g != NULL && eg_graph_node_toggleable(ctx, g, 0, &flag) == EG_OK && flag == 0 && eg_graph_node_enable(ctx, g, 0, 0) == EG_NOT_WRITTEN &&
              reason_has(ctx, "EG_RECORD_DIFF"),
          "a graph ended with EG_RECORD_DIFF is not toggleable: its reverse replays what it recorded, refused NOT_WRITTEN by name");
    if (g)
        eg_graph_free(ctx, g);

    eg_plane_free(ctx, p2);
    eg_plane_free(ctx, pl);
    eg_plane_free(ctx, pb);
    eg_plane_free(ctx, pf);
    eg_plane_free(ctx, pshort);
    eg_plane_free(ctx, po2);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, p1);
    eg_plane_free(ctx, pm);
}

/* ---- eg_scan with a running winner
 * ------------------------------------------- */

static eg_status scan_winner_do(eg_ctx* ctx, eg_plane* in, eg_plane* out,
    eg_plane* index, eg_scan_op op, uint32_t flags)
{
    struct eg_scan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags       = flags;
    d.in          = in;
    d.out         = out;
    d.op          = op;
    d.index       = index;
    return eg_scan(ctx, &d);
}

/* The value of sample @p i as a double: exact for the integers used (below 2^31)
 * and for the reals. */
static double winner_value(const void* buf, int i, uint8_t code, uint8_t bits)
{
    return code == kDLFloat ? scan_load_real(buf, i, bits)
                            : (double)scan_load(buf, i, code, bits);
}

/* The oracle: the running winner of every prefix by the loop that keeps the
 * first of equals, a NaN never a candidate, the sample count n for no sample. */
static void winner_want(const void* in, int32_t* want, int n, uint8_t code,
    uint8_t bits, eg_scan_op op, int exclusive)
{
    int best = -1;
    for (int i = 0; i < n; ++i) {
        if (exclusive)
            want[i] = best < 0 ? n : best;
        const double v = winner_value(in, i, code, bits);
        if (!isnan(v)
            && (best < 0
                || (op == EG_SCAN_MIN
                        ? v < winner_value(in, best, code, bits)
                        : v > winner_value(in, best, code, bits))))
            best = i;
        if (!exclusive)
            want[i] = best < 0 ? n : best;
    }
}

/* One scan with a winner over n samples of one type, ties everywhere and, on a
 * real type, NaN samples (a leading run included): the index equals the loop, the
 * values equal the scan without an index, byte for byte at 1, 4 and the default
 * threads. */
static int scan_winner_case(eg_ctx* ctx, uint8_t code, uint8_t bits, int n,
    eg_scan_op op, int exclusive)
{
    static unsigned char in[SCAN_MAX_N * 8], plain[SCAN_MAX_N * 8],
        out[SCAN_MAX_N * 8];
    static int32_t samples[SCAN_MAX_N], first[SCAN_MAX_N], want[SCAN_MAX_N];
    for (int i = 0; i < n; ++i) {
        const int nan = code == kDLFloat && (i < 3 || i % 13 == 5);
        if (nan) {
            if (bits == 32)
                ((float*)in)[i] = NAN;
            else
                ((double*)in)[i] = NAN;
        } else {
            scan_store(
                in, i, (long long)((i * 2654435761u) % 7) - 3, code, bits);
        }
    }
    winner_want(in, want, n, code, bits, op, exclusive);
    struct tensor ti, tp, to, tl;
    eg_plane* pi               = wrap(ctx, &ti, in, n, code, bits);
    eg_plane* pp               = wrap(ctx, &tp, plain, n, code, bits);
    eg_plane* po               = wrap(ctx, &to, out, n, code, bits);
    eg_plane* pl               = wrap(ctx, &tl, samples, n, kDLInt, 32);
    int ok                     = pi && pp && po && pl;
    static const int threads[] = { 1, 4, 0 };
    for (size_t t = 0; ok && t < 3; ++t) {
        eg_host_threads(ctx, threads[t]);
        memset(out, 0x55, (size_t)n * (bits / 8));
        memset(samples, 0x55, (size_t)n * sizeof(int32_t));
        ok = scan_do(ctx, pi, pp, op, exclusive ? EG_SCAN_EXCLUSIVE : 0)
                == EG_OK
            && scan_winner_do(
                   ctx, pi, po, pl, op, exclusive ? EG_SCAN_EXCLUSIVE : 0)
                == EG_OK
            && memcmp(samples, want, (size_t)n * sizeof(int32_t)) == 0
            && memcmp(out, plain, (size_t)n * (bits / 8)) == 0;
        if (t == 0)
            memcpy(first, samples, (size_t)n * sizeof(int32_t));
        else
            ok = ok && memcmp(first, samples, (size_t)n * sizeof(int32_t)) == 0;
    }
    eg_host_threads(ctx, 0);
    eg_plane_free(ctx, pi);
    eg_plane_free(ctx, pp);
    eg_plane_free(ctx, po);
    eg_plane_free(ctx, pl);
    return ok;
}

static void check_scan_winner(eg_ctx* ctx)
{
    static const int sizes[] = { 0, 1, 255, 256, 257, 1025, SCAN_MAX_N };
    static const struct {
        uint8_t code, bits;
        const char* name;
    } types[] = { { kDLInt, 32, "int32" }, { kDLInt, 64, "int64" },
        { kDLFloat, 32, "float32" }, { kDLFloat, 64, "float64" } };
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); ++t) {
        int ok = 1;
        for (size_t s = 0; ok && s < sizeof(sizes) / sizeof(sizes[0]); ++s)
            for (int op = EG_SCAN_MIN; ok && op <= EG_SCAN_MAX; ++op)
                for (int ex = 0; ok && ex < 2; ++ex)
                    ok = scan_winner_case(ctx, types[t].code, types[t].bits,
                        sizes[s], (eg_scan_op)op, ex);
        char what[320];
        snprintf(what, sizeof(what),
            "eg_scan %s with a winner: min and max, inclusive and exclusive, "
            "over 0, 1, 255, 256, 257, 1025 and 100000 samples with ties and NaN "
            "samples, "
            "the index equals the loop (lowest sample among equals, the sample "
            "count for none), the values equal the scan without one, same "
            "bytes at 1, 4 and the default threads",
            types[t].name);
        check(ok, what);
    }

    static double x[16], y[16], z[16];
    static int32_t samples[16];
    struct tensor tx, ty, tz, tl;
    eg_plane* px = wrap(ctx, &tx, x, 16, kDLFloat, 64);
    eg_plane* py = wrap(ctx, &ty, y, 16, kDLFloat, 64);
    eg_plane* pz = wrap(ctx, &tz, z, 16, kDLFloat, 64);
    eg_plane* pl = wrap(ctx, &tl, samples, 16, kDLInt, 32);
    int ok       = px && py && pz && pl;
    ok = ok && scan_winner_do(ctx, px, py, pl, EG_SCAN_SUM, 0) == EG_BAD_REQUEST
        && reason_has(ctx, "takes op MIN or MAX only");
    check(ok, "eg_scan with a winner and the op sum: BAD_REQUEST by name");
    struct tensor tw, tb;
    static int64_t wide[16];
    static double bigger[20];
    eg_plane* pw = wrap(ctx, &tw, wide, 16, kDLInt, 64);
    eg_plane* pb = wrap(ctx, &tb, bigger, 20, kDLFloat, 64);
    ok           = pw && pb
        && scan_winner_do(ctx, px, py, pw, EG_SCAN_MIN, 0) == EG_BAD_REQUEST
        && reason_has(ctx, "index must be an int32 plane")
        && scan_winner_do(ctx, px, py, pb, EG_SCAN_MIN, 0) == EG_BAD_REQUEST
        && scan_winner_do(ctx, px, py, px, EG_SCAN_MIN, 0) == EG_BAD_REQUEST
        && scan_winner_do(ctx, px, py, py, EG_SCAN_MIN, 0) == EG_BAD_REQUEST
        && reason_has(ctx, "index");
    check(ok,
        "eg_scan with an index that is not an int32 plane of the extent, or "
        "that is another plane of the call: BAD_REQUEST");

    for (int i = 0; i < 16; ++i)
        x[i] = (double)(5 - i % 3);
    memset(samples, 0x55, sizeof(samples));
    struct eg_scan_desc old;
    memset(&old, 0, sizeof(old));
    old.struct_size = (uint32_t)offsetof(struct eg_scan_desc, index);
    old.in          = px;
    old.out         = py;
    old.op          = EG_SCAN_MIN;
    old.index       = pl; /* beyond the struct_size: never read */
    int32_t untouched[16];
    memset(untouched, 0x55, sizeof(untouched));
    ok = eg_scan(ctx, &old) == EG_BAD_REQUEST
        && refused_size(ctx, "eg_scan_desc",
            (uint32_t)offsetof(struct eg_scan_desc, index), sizeof(old))
        && memcmp(samples, untouched, sizeof(samples)) == 0;
    check(ok,
        "eg_scan with a struct_size that stops before index: refused naming "
        "both sizes, nothing written");

    /* recorded: the node reads in and writes out and index; a replay writes the
     * winners of the plane as it is then */
    eg_graph* g = NULL;
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    ok            = eg_record_begin(ctx) == EG_OK
        && scan_winner_do(ctx, px, py, pl, EG_SCAN_MAX, EG_SCAN_EXCLUSIVE)
            == EG_OK
        && eg_record_end(ctx, NULL, &g) == EG_OK
        && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 1
        && d.nodes[0].kind == EG_GNODE_SCAN && d.nodes[0].n_planes == 3
        && d.nodes[0].planes[0] == px && d.nodes[0].access[0] == 1
        && d.nodes[0].planes[1] == py && d.nodes[0].access[1] == 2
        && d.nodes[0].planes[2] == pl && d.nodes[0].access[2] == 2;
    memset(samples, 0x55, sizeof(samples));
    x[0] = 1.0;
    x[1] = 9.0;
    x[2] = 9.0;
    x[3] = 2.0;
    ok   = ok && eg_graph_launch(ctx, g) == EG_OK && samples[0] == 16
        && samples[1] == 0 && samples[2] == 1 && samples[3] == 1 && samples[4] == 1;
    x[0] = 10.0;
    ok   = ok && eg_graph_launch(ctx, g) == EG_OK && samples[1] == 0
        && samples[2] == 0 && samples[4] == 0;
    check(ok,
        "eg_scan with a winner recorded: one EG_GNODE_SCAN reading in and "
        "writing out and index; a replay writes the winners of the plane as it "
        "is then");
    if (g)
        eg_graph_free(ctx, g);
    (void)pz;
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, pz);
    eg_plane_free(ctx, pl);
    eg_plane_free(ctx, pw);
    eg_plane_free(ctx, pb);
}

/* ---- eg_compact --------------------------------------------------------------- */

static eg_status compact_do(eg_ctx* ctx, eg_plane* keep, eg_plane* kept, eg_plane* count) {
    struct eg_compact_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.keep = keep;
    d.kept = kept;
    d.count = count;
    return eg_compact(ctx, &d);
}

enum { COMPACT_MAX_N = 1000000 };

/* One mask over n samples: kept[:count] is the ascending list of the set samples (the oracle is the plain loop), count their
 * number, and the entries from count on are what the marker left there. */
static int compact_case_ok(eg_ctx* ctx, const uint8_t* mask, int n, int32_t* kept, uint32_t* count) {
    struct tensor tk, tc, tm;
    eg_plane* pk = wrap(ctx, &tm, (void*)mask, n, kDLBool, 8);
    eg_plane* pi = wrap(ctx, &tk, kept, n, kDLInt, 32);
    eg_plane* pc = wrap(ctx, &tc, count, 1, kDLUInt, 32);
    for (int i = 0; i < n; ++i) kept[i] = -7;
    *count = 99u;
    int ok = pk && pi && pc && compact_do(ctx, pk, pi, pc) == EG_OK;
    uint32_t j = 0;
    for (int i = 0; ok && i < n; ++i) {
        if (mask[i] != 0) ok = kept[j++] == i;
    }
    ok = ok && *count == j;
    for (int i = (int)j; ok && i < n; ++i) ok = kept[i] == -7;    /* the tail is not written */
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, pi);
    eg_plane_free(ctx, pc);
    return ok;
}

static void check_compact(eg_ctx* ctx) {
    static const int sizes[] = { 0, 1, 2, 1023, 1024, 1025, 4097, COMPACT_MAX_N };
    static uint8_t mask[COMPACT_MAX_N];
    static int32_t kept[COMPACT_MAX_N];
    uint32_t count = 0;
    int ok = 1;
    for (size_t si = 0; ok && si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        const int n = sizes[si];
        for (int pattern = 0; ok && pattern < 4; ++pattern) {
            for (int i = 0; i < n; ++i)
                mask[i] = pattern == 0 ? 1 : pattern == 1 ? 0 : pattern == 2 ? (uint8_t)(i & 1) : (uint8_t)(((unsigned)i * 2654435761u >> 7) % 5 == 0 ? 3 : 0);
            ok = compact_case_ok(ctx, mask, n, kept, &count);
        }
    }
    check(ok, "eg_compact: all kept, none kept, alternating and scattered masks over sizes 0 to 1000000 give the ascending samples, the count and an untouched tail");

    /* the same result with one thread (one pass) and with four (above the size where the threads pay: the scan) */
    static int32_t one[100000], many[100000];
    for (int i = 0; i < 100000; ++i) mask[i] = (uint8_t)((i * 7) % 3 == 0);
    struct tensor tm, t1, t2, tc;
    uint32_t c1 = 0, c2 = 0;
    eg_plane* pm = wrap(ctx, &tm, mask, 100000, kDLBool, 8);
    eg_plane* p1 = wrap(ctx, &t1, one, 100000, kDLInt, 32);
    eg_plane* p2 = wrap(ctx, &t2, many, 100000, kDLInt, 32);
    eg_plane* pc = wrap(ctx, &tc, &c1, 1, kDLUInt, 32);
    eg_host_threads(ctx, 1);
    ok = pm && p1 && p2 && pc && compact_do(ctx, pm, p1, pc) == EG_OK;
    c1 = count = 0;
    eg_plane_free(ctx, pc);
    pc = wrap(ctx, &tc, &c2, 1, kDLUInt, 32);
    eg_host_threads(ctx, 4);
    ok = ok && pc && compact_do(ctx, pm, p2, pc) == EG_OK && c2 > 0 && memcmp(one, many, c2 * sizeof(int32_t)) == 0;
    eg_host_threads(ctx, 0);
    check(ok, "eg_compact: the same kept entries with 1 and with 4 threads");

    /* the refusals by name */
    struct tensor t2d, tbad, tshort, tcell2;
    static double dbuf[8];
    eg_plane* pf = wrap(ctx, &tbad, dbuf, 4, kDLFloat, 64);
    eg_plane* pshort = wrap(ctx, &tshort, many, 3, kDLInt, 32);
    eg_plane* pcell2 = wrap(ctx, &tcell2, dbuf, 2, kDLUInt, 32);
    tensor_init(&t2d, mask, 1, 8);
    tensor_as(&t2d, kDLBool, 8);
    tensor_2d(&t2d, 2, 2);
    eg_plane* p2d = NULL;
    eg_plane_wrap(ctx, &t2d.managed, &p2d);
    check(compact_do(ctx, pf, p2, pc) == EG_BAD_REQUEST && reason_has(ctx, "bool plane"), "eg_compact with a float keep: BAD_REQUEST");
    check(compact_do(ctx, pm, pf, pc) == EG_BAD_REQUEST && reason_has(ctx, "int32 or uint32"), "eg_compact with a float kept: BAD_REQUEST");
    check(compact_do(ctx, pm, pshort, pc) == EG_BAD_REQUEST && reason_has(ctx, "extent differs"), "eg_compact with a kept of another extent: BAD_REQUEST");
    check(compact_do(ctx, pm, p2, pcell2) == EG_BAD_REQUEST && reason_has(ctx, "one-element uint32"), "eg_compact with a count of two elements: BAD_REQUEST");
    check(p2d && compact_do(ctx, p2d, p2, pc) == EG_BAD_REQUEST && reason_has(ctx, "run-time axes"), "eg_compact with a keep of two axes: BAD_REQUEST naming the axes");
    struct tensor tover;
    eg_plane* pover = wrap(ctx, &tover, many, 1, kDLUInt, 32);
    check(pover && compact_do(ctx, pm, p2, pover) == EG_BAD_REQUEST && reason_has(ctx, "distinct"), "eg_compact with a count inside kept: BAD_REQUEST (distinct planes)");
    eg_plane_free(ctx, pover);
    check(compact_do(ctx, NULL, p2, pc) == EG_BAD_REQUEST && eg_compact(ctx, NULL) == EG_BAD_REQUEST, "eg_compact with a NULL plane or descriptor: BAD_REQUEST");

    /* recorded: a conditional on the count takes its arm when something is kept; replayed over a changed mask */
    double src = 11.0, out = -5.0;
    struct tensor ts, to;
    eg_plane* psrc = wrap(ctx, &ts, &src, 1, kDLFloat, 64);
    eg_plane* pout = wrap(ctx, &to, &out, 1, kDLFloat, 64);
    struct eg_cond_desc cd;
    memset(&cd, 0, sizeof(cd));
    cd.struct_size = sizeof(cd);
    cd.kind = EG_COND_IF;
    cd.cell = pc;
    eg_graph* g = NULL;
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    memset(mask, 0, 100000);
    ok = psrc && pout && eg_record_begin(ctx) == EG_OK && compact_do(ctx, pm, p2, pc) == EG_OK && eg_record_cond_begin(ctx, &cd) == EG_OK &&
         eg_copy(ctx, psrc, pout) == EG_OK && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && out == -5.0 &&
         eg_graph_describe(ctx, g, &d) == EG_OK && d.nodes[0].kind == EG_GNODE_COMPACT && d.nodes[0].n_planes == 3 && d.nodes[0].planes[0] == pm &&
         d.nodes[0].access[0] == 1 && d.nodes[0].planes[1] == p2 && d.nodes[0].access[1] == 2 && d.nodes[0].planes[2] == pc && d.nodes[0].access[2] == 2;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && c2 == 0 && out == -5.0;        /* nothing kept: the arm is not taken */
    mask[5] = mask[4000] = 1;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && c2 == 2 && many[0] == 5 && many[1] == 4000 && out == 11.0;   /* kept: taken */
    check(ok, "eg_compact recorded with a conditional on its count: one EG_GNODE_COMPACT node; a replay with nothing kept skips the arm, a changed mask takes it");
    eg_graph_free(ctx, g);

    /* the reverse of a compaction */
    struct eg_record_end_desc diff;
    memset(&diff, 0, sizeof(diff));
    diff.struct_size = sizeof(diff);
    diff.flags = EG_RECORD_DIFF;
    g = NULL;
    ok = eg_record_begin(ctx) == EG_OK && compact_do(ctx, pm, p2, pc) == EG_OK;
    check(ok && eg_record_end(ctx, &diff, &g) == EG_OK && g != NULL,
        "eg_compact in a DIFF recording: accepted as an integer leaf (kept and "
        "count carry no adjoint)");
    if (g)
        eg_graph_free(ctx, g);
    eg_plane_free(ctx, psrc);
    eg_plane_free(ctx, pout);
    eg_plane_free(ctx, p2d);
    eg_plane_free(ctx, pcell2);
    eg_plane_free(ctx, pshort);
    eg_plane_free(ctx, pf);
    eg_plane_free(ctx, pm);
    eg_plane_free(ctx, p1);
    eg_plane_free(ctx, p2);
    eg_plane_free(ctx, pc);
}

/* ---- eg_order_by_key
 * ---------------------------------------------------------- */

static eg_status order_do(eg_ctx* ctx, eg_plane* keys, eg_plane* order,
    eg_plane* starts, int64_t bound, uint32_t flags)
{
    struct eg_order_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags       = flags;
    d.keys        = keys;
    d.order       = order;
    d.starts      = starts;
    d.bound       = bound;
    return eg_order_by_key(ctx, &d);
}

enum { ORDER_MAX_N = 100000, ORDER_MAX_K = 1 << 20 };

static int32_t order_want[ORDER_MAX_N], order_got[ORDER_MAX_N];
static uint32_t order_starts_want[ORDER_MAX_K + 1],
    order_starts_got[ORDER_MAX_K + 1];

/* The oracle: a sequential stable counting sort over the plain key values
 * (counts, their exclusive scan, samples placed in sample order). It shares no code
 * with the runtime's radix passes. */
static void order_oracle(const int64_t* key, int n, int64_t bound)
{
    memset(order_starts_want, 0, (size_t)(bound + 1) * sizeof(uint32_t));
    for (int i = 0; i < n; ++i)
        ++order_starts_want[key[i] + 1];
    for (int64_t k = 0; k < bound; ++k)
        order_starts_want[k + 1] += order_starts_want[k];
    static uint32_t next[ORDER_MAX_K + 1];
    memcpy(next, order_starts_want, (size_t)(bound + 1) * sizeof(uint32_t));
    for (int i = 0; i < n; ++i)
        order_want[next[key[i]]++] = i;
}

/* Keys of one type stored from the 64-bit values; the plane over them. */
static void order_store(void* buf, int i, int64_t v, uint8_t bits)
{
    if (bits == 8)
        ((uint8_t*)buf)[i] = (uint8_t)v;
    else if (bits == 16)
        ((uint16_t*)buf)[i] = (uint16_t)v;
    else if (bits == 32)
        ((uint32_t*)buf)[i] = (uint32_t)v;
    else
        ((int64_t*)buf)[i] = v;
}

/* One sort of n keys in [0, bound) held in `key`, stored as (code, bits): the
 * permutation and the starts equal the oracle's, at 1, 4 and the default number
 * of threads. */
static int order_case_ok(eg_ctx* ctx, const int64_t* key, int n, int64_t bound,
    uint8_t code, uint8_t bits)
{
    static int64_t store[ORDER_MAX_N];
    struct tensor tk, to, ts;
    for (int i = 0; i < n; ++i)
        order_store(store, i, key[i], bits);
    eg_plane* pk = wrap(ctx, &tk, store, n, code, bits);
    eg_plane* po = wrap(ctx, &to, order_got, n, kDLInt, 32);
    eg_plane* ps = wrap(ctx, &ts, order_starts_got, bound + 1, kDLUInt, 32);
    order_oracle(key, n, bound);
    int ok                     = pk && po && ps;
    static const int threads[] = { 1, 4, 0 };
    for (size_t t = 0; ok && t < sizeof(threads) / sizeof(threads[0]); ++t) {
        eg_host_threads(ctx, threads[t]);
        memset(order_got, 0x55, (size_t)n * sizeof(int32_t));
        memset(order_starts_got, 0x55, (size_t)(bound + 1) * sizeof(uint32_t));
        ok = order_do(ctx, pk, po, ps, bound, 0) == EG_OK
            && memcmp(order_got, order_want, (size_t)n * sizeof(int32_t)) == 0
            && memcmp(order_starts_got, order_starts_want,
                   (size_t)(bound + 1) * sizeof(uint32_t))
                == 0;
    }
    eg_host_threads(ctx, 0);
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, po);
    eg_plane_free(ctx, ps);
    return ok;
}

/* n keys in [0, bound): uniform, or (skew) half of the samples in key 0. */
static void order_keys(
    int64_t* key, int n, int64_t bound, int skew, uint64_t seed)
{
    uint64_t state = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (int i = 0; i < n; ++i) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const uint64_t hi = state >> 20;
        key[i] = skew && (state & 1) ? 0 : (int64_t)(hi % (uint64_t)bound);
    }
}

static void check_order(eg_ctx* ctx)
{
    static int64_t key[ORDER_MAX_N];
    int ok = 1;
    /* the prototype's eight cases at a size a test can afford: keys 16, 4096,
     * 2^20 and one per sample; uniform and half in key 0 */
    static const int64_t bounds[] = { 16, 4096, ORDER_MAX_K, ORDER_MAX_N };
    for (size_t b = 0; ok && b < sizeof(bounds) / sizeof(bounds[0]); ++b) {
        for (int skew = 0; ok && skew < 2; ++skew) {
            order_keys(
                key, ORDER_MAX_N, bounds[b], skew, (uint64_t)(b * 2 + skew));
            ok = order_case_ok(ctx, key, ORDER_MAX_N, bounds[b], kDLInt, 32);
        }
    }
    check(ok,
        "eg_order_by_key: the eight cases (16, 4096, 2^20 and n keys; uniform "
        "and half in key 0) over 100000 samples equal a sequential stable sort, "
        "order and starts, with 1, 4 and the default number of threads");

    ok                       = 1;
    static const int sizes[] = { 0, 1, 255, 256, 257, ORDER_MAX_N };
    for (size_t si = 0; ok && si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        for (int skew = 0; ok && skew < 2; ++skew) {
            order_keys(key, sizes[si], 300, skew, 99 + si);
            ok = order_case_ok(ctx, key, sizes[si], 300, kDLInt, 32)
                && order_case_ok(ctx, key, sizes[si], 70000, kDLInt, 32);
        }
    }
    check(ok,
        "eg_order_by_key: sizes 0, 1, 255, 256, 257 and 100000 (two passes and "
        "three) equal a sequential stable sort; an empty plane gives starts of "
        "zeros");

    /* every integer type a plane can carry (int8, int32, uint32, int64), a
     * bound inside the type and one beyond it (a narrow type sorts only the
     * passes it holds) */
    static const struct {
        uint8_t code, bits;
        int64_t bound, reach;
    } types[] = { { kDLInt, 8, 100, 100 }, { kDLInt, 8, 1000, 128 },
        { kDLInt, 32, 300, 300 }, { kDLInt, 32, 70000, 70000 },
        { kDLUInt, 32, 70000, 70000 },
        { kDLUInt, 32, ORDER_MAX_K, ORDER_MAX_K }, { kDLInt, 64, 5000, 5000 },
        { kDLInt, 64, 70000, 70000 } };
    ok        = 1;
    for (size_t t = 0; ok && t < sizeof(types) / sizeof(types[0]); ++t) {
        order_keys(key, ORDER_MAX_N, types[t].reach, 0, 7 + t);
        ok = order_case_ok(ctx, key, ORDER_MAX_N, types[t].bound, types[t].code,
            types[t].bits);
    }
    check(ok,
        "eg_order_by_key: int8, int32, uint32 and int64 keys, bounds inside "
        "and beyond the type, equal a sequential stable sort");

    /* a bound of one: every sample in key 0, the identity order and starts {0, n}
     */
    for (int i = 0; i < 1000; ++i)
        key[i] = 0;
    ok = order_case_ok(ctx, key, 1000, 1, kDLInt, 8);
    check(ok,
        "eg_order_by_key with a bound of 1: the identity order and starts {0, "
        "n}");

    /* the refusals by name */
    static int32_t kbuf[16], obuf[16], sbuf[40];
    static double fbuf[16];
    for (int i = 0; i < 16; ++i)
        kbuf[i] = i % 4;
    struct tensor tk, to, ts, tf, tb, t2d, tsh, tov, ts32;
    eg_plane* pk     = wrap(ctx, &tk, kbuf, 16, kDLInt, 32);
    eg_plane* po     = wrap(ctx, &to, obuf, 16, kDLInt, 32);
    eg_plane* ps     = wrap(ctx, &ts, sbuf, 5, kDLInt, 32);
    eg_plane* pf     = wrap(ctx, &tf, fbuf, 16, kDLFloat, 64);
    eg_plane* pb     = wrap(ctx, &tb, kbuf, 16, kDLBool, 8);
    eg_plane* pshort = wrap(ctx, &tsh, obuf, 7, kDLInt, 32);
    eg_plane* pover  = wrap(ctx, &tov, kbuf + 4, 5, kDLInt, 32);
    eg_plane* pwide  = wrap(ctx, &ts32, fbuf, 5, kDLFloat, 32);
    tensor_init(&t2d, kbuf, 1, 32);
    tensor_as(&t2d, kDLInt, 32);
    tensor_2d(&t2d, 4, 4);
    eg_plane* p2d = NULL;
    eg_plane_wrap(ctx, &t2d.managed, &p2d);
    check(pk && po && ps && order_do(ctx, pf, po, ps, 4, 0) == EG_NOT_WRITTEN
            && reason_has(ctx, "real keys"),
        "eg_order_by_key with float keys: NOT_WRITTEN by name");
    check(order_do(ctx, pb, po, ps, 4, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "integer plane of 8 to 64 bits"),
        "eg_order_by_key with bool keys: BAD_REQUEST naming the integer types");
    check(order_do(ctx, pk, po, ps, 0, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "bound is 0")
            && order_do(ctx, pk, po, ps, -3, 0) == EG_BAD_REQUEST,
        "eg_order_by_key with a bound below 1: BAD_REQUEST by name");
    check(order_do(ctx, pk, po, ps, 2147483648ll, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "2^31 - 1"),
        "eg_order_by_key with a bound above 2^31 - 1: BAD_REQUEST by name");
    check(order_do(ctx, pk, po, ps, 5, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "starts has 5 elements, bound + 1 is 6"),
        "eg_order_by_key with starts of the wrong extent: BAD_REQUEST by name");
    check(order_do(ctx, pk, pshort, ps, 4, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "order extent differs"),
        "eg_order_by_key with an order of another extent: BAD_REQUEST");
    check(order_do(ctx, pk, pf, ps, 4, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "order must be an int32 or uint32 plane")
            && order_do(ctx, pk, po, pwide, 4, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "starts must be an int32 or uint32 plane"),
        "eg_order_by_key with an order or starts that is not a 32-bit integer "
        "plane: BAD_REQUEST");
    check(p2d && order_do(ctx, p2d, po, ps, 4, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "run-time axes"),
        "eg_order_by_key with keys of two axes: BAD_REQUEST naming the axes");
    check(pover && order_do(ctx, pk, po, pover, 4, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "distinct"),
        "eg_order_by_key with starts inside keys: BAD_REQUEST (distinct "
        "planes)");
    check(order_do(ctx, pk, po, ps, 4, 2) == EG_BAD_REQUEST
            && order_do(ctx, NULL, po, ps, 4, 0) == EG_BAD_REQUEST
            && eg_order_by_key(ctx, NULL) == EG_BAD_REQUEST,
        "eg_order_by_key with unknown flag bits, a NULL plane or a NULL "
        "descriptor: BAD_REQUEST");

    /* a key outside [0, K) is found in the first pass and counted: here the
     * bound is 3 and four samples hold key 3 */
    eg_plane_free(ctx, ps);
    ps = wrap(ctx, &ts, sbuf, 4, kDLInt, 32);
    check(ps && order_do(ctx, pk, po, ps, 3, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "sort: 4 keys are outside [0, 3)"),
        "eg_order_by_key with keys outside [0, K): BAD_REQUEST with the count "
        "in the text");
    kbuf[0] = -1;
    check(order_do(ctx, pk, po, ps, 3, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "sort: 5 keys are outside [0, 3)"),
        "eg_order_by_key with a negative key: counted among the keys outside "
        "[0, K)");
    for (int i = 0; i < 16; ++i)
        kbuf[i] = i % 3;

    /* recorded, described and replayed over changed keys; a replay that meets a
     * key outside [0, K) fails with the count */
    eg_graph* g = NULL;
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    ok            = ps && eg_record_begin(ctx) == EG_OK
        && order_do(ctx, pk, po, ps, 3, 0) == EG_OK
        && eg_record_end(ctx, NULL, &g) == EG_OK
        && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 1
        && d.nodes[0].kind == EG_GNODE_ORDER && d.nodes[0].n_planes == 3
        && d.nodes[0].planes[0] == pk && d.nodes[0].access[0] == 1
        && d.nodes[0].planes[1] == po && d.nodes[0].access[1] == 2
        && d.nodes[0].planes[2] == ps && d.nodes[0].access[2] == 2;
    memset(obuf, 0, sizeof(obuf));
    for (int i = 0; i < 16; ++i)
        kbuf[i] = (i * 5) % 3;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK && sbuf[0] == 0
        && sbuf[3] == 16;
    for (int j = 1; ok && j < 16; ++j)
        ok = kbuf[obuf[j - 1]] < kbuf[obuf[j]]
            || (kbuf[obuf[j - 1]] == kbuf[obuf[j]] && obuf[j - 1] < obuf[j]);
    kbuf[9] = 3;
    ok      = ok && eg_graph_launch(ctx, g) == EG_BAD_REQUEST
        && reason_has(ctx, "sort: 1 keys are outside [0, 3)");
    check(ok,
        "eg_order_by_key recorded: one EG_GNODE_ORDER node reading keys and "
        "writing order and starts; a replay reads the keys as they are then, "
        "and a key outside [0, K) at the replay fails with the count");
    eg_graph_free(ctx, g);

    struct eg_record_end_desc diff;
    memset(&diff, 0, sizeof(diff));
    diff.struct_size = sizeof(diff);
    diff.flags       = EG_RECORD_DIFF;
    g                = NULL;
    ok               = eg_record_begin(ctx) == EG_OK
        && order_do(ctx, pk, po, ps, 3, 0) == EG_OK;
    check(ok && eg_record_end(ctx, &diff, &g) == EG_OK && g != NULL,
        "eg_order_by_key in a DIFF recording: accepted as an integer leaf "
        "(order and starts carry no adjoint)");
    if (g)
        eg_graph_free(ctx, g);

    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, po);
    eg_plane_free(ctx, ps);
    eg_plane_free(ctx, pf);
    eg_plane_free(ctx, pb);
    eg_plane_free(ctx, pshort);
    eg_plane_free(ctx, pover);
    eg_plane_free(ctx, pwide);
    eg_plane_free(ctx, p2d);
}

/* ---- eg_reorder
 * ----------------------------------------------------------- */

enum { REORDER_MAX_N = 100000, REORDER_MAX_PLANES = 65 };

static eg_status reorder_do(eg_ctx* ctx, eg_plane* const* planes,
    uint32_t n_planes, eg_plane* order, uint32_t flags)
{
    struct eg_reorder_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags       = flags;
    d.n_planes    = n_planes;
    d.planes      = planes;
    d.order       = order;
    return eg_reorder(ctx, &d);
}

typedef struct {
    uint8_t code, bits;
    int rows; /* 1: a scalar value; more: a vector value, (rows, n) samples-last
               */
} reorder_type;

/* the four integer types a plane carries (int8, int32, uint32, int64), float32
 * and float64, then vector values of three float64 and of four int8 (the
 * widest element a plane carries is 8 bytes) */
static const reorder_type reorder_types[]
    = { { kDLInt, 8, 1 }, { kDLInt, 32, 1 }, { kDLUInt, 32, 1 },
          { kDLInt, 64, 1 }, { kDLFloat, 32, 1 }, { kDLFloat, 64, 1 },
          { kDLFloat, 64, 3 }, { kDLInt, 8, 4 } };

/* A plane over `data`: n samples, or (rows, n) when the value is a vector. */
static eg_plane* wrap_rows(eg_ctx* ctx, struct tensor* t, void* data, int64_t n,
    uint8_t code, uint8_t bits, int rows)
{
    eg_plane* p = NULL;
    tensor_init(t, data, n, bits);
    tensor_as(t, code, bits);
    if (rows > 1)
        tensor_2d(t, rows, n);
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

enum { ORDER_IDENTITY, ORDER_REVERSE, ORDER_SORTED, ORDER_KINDS };

/* The order: the identity, the reverse, or the output of a sort by key (so a
 * real permutation with ties kept in sample order), written into `order`. */
static int reorder_fill_order(
    eg_ctx* ctx, int32_t* order, int n, int kind, uint64_t seed)
{
    if (kind == ORDER_IDENTITY || kind == ORDER_REVERSE) {
        for (int i = 0; i < n; ++i)
            order[i] = kind == ORDER_IDENTITY ? i : n - 1 - i;
        return 1;
    }
    static int64_t key[REORDER_MAX_N];
    static int32_t keys32[REORDER_MAX_N];
    static uint32_t starts[301];
    order_keys(key, n, 300, 0, seed);
    for (int i = 0; i < n; ++i)
        keys32[i] = (int32_t)key[i];
    struct tensor tk, to, ts;
    eg_plane* pk = wrap(ctx, &tk, keys32, n, kDLInt, 32);
    eg_plane* po = wrap(ctx, &to, order, n, kDLInt, 32);
    eg_plane* ps = wrap(ctx, &ts, starts, 301, kDLUInt, 32);
    int ok       = pk && po && ps && order_do(ctx, pk, po, ps, 300, 0) == EG_OK;
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, po);
    eg_plane_free(ctx, ps);
    return ok;
}

/* n_planes planes of one type reordered by one order: every output element
 * equals `out[j] = in[order[j]]` of the loop written here, with 1, 4 and the
 * default number of threads. */
static int reorder_case_ok(eg_ctx* ctx, int n_planes, reorder_type type, int n,
    int kind, uint64_t seed)
{
    const size_t elem  = (size_t)(type.bits / 8),
                 bytes = (size_t)n * elem * (size_t)type.rows;
    static int32_t order[REORDER_MAX_N];
    static uint32_t uorder[REORDER_MAX_N];
    static struct tensor tensors[REORDER_MAX_PLANES];
    static eg_plane* planes[REORDER_MAX_PLANES];
    char *in[REORDER_MAX_PLANES], *want[REORDER_MAX_PLANES],
        *got[REORDER_MAX_PLANES];
    int ok = reorder_fill_order(ctx, order, n, kind, seed);
    memcpy(uorder, order, (size_t)n * sizeof(int32_t));
    for (int p = 0; p < n_planes; ++p) {
        in[p]   = malloc(bytes + 1);
        want[p] = malloc(bytes + 1);
        got[p]  = malloc(bytes + 1);
        for (size_t b = 0; b < bytes; ++b)
            in[p][b] = (char)((b * 131 + (size_t)p * 17 + seed) >> 3);
        for (int r = 0; r < type.rows; ++r)
            for (int j = 0; j < n; ++j)
                memcpy(want[p] + ((size_t)r * n + (size_t)j) * elem,
                    in[p] + ((size_t)r * n + (size_t)order[j]) * elem, elem);
        planes[p] = wrap_rows(
            ctx, &tensors[p], got[p], n, type.code, type.bits, type.rows);
        ok = ok && planes[p];
    }
    /* the order is an int32 plane, and (identity of the bytes) a uint32 plane
     * gives the same result */
    struct tensor to, tu;
    eg_plane* po               = wrap(ctx, &to, order, n, kDLInt, 32);
    eg_plane* pu               = wrap(ctx, &tu, uorder, n, kDLUInt, 32);
    ok                         = ok && po && pu;
    static const int threads[] = { 1, 4, 0 };
    for (size_t t = 0; ok && t < sizeof(threads) / sizeof(threads[0]); ++t) {
        eg_host_threads(ctx, threads[t]);
        for (int p = 0; p < n_planes; ++p)
            memcpy(got[p], in[p], bytes);
        ok = reorder_do(ctx, planes, (uint32_t)n_planes, t == 2 ? pu : po, 0)
            == EG_OK;
        for (int p = 0; ok && p < n_planes; ++p)
            ok = memcmp(got[p], want[p], bytes) == 0;
    }
    eg_host_threads(ctx, 0);
    for (int p = 0; p < n_planes; ++p) {
        eg_plane_free(ctx, planes[p]);
        free(in[p]);
        free(want[p]);
        free(got[p]);
    }
    eg_plane_free(ctx, po);
    eg_plane_free(ctx, pu);
    return ok;
}

static void check_reorder(eg_ctx* ctx)
{
    static const int sizes[] = { 0, 1, 255, 256, 257, REORDER_MAX_N };
    static const int few[]   = { 1, 3 };
    int ok                   = 1;
    for (size_t f = 0; ok && f < 2; ++f)
        for (size_t s = 0; ok && s < sizeof(sizes) / sizeof(sizes[0]); ++s)
            for (size_t t = 0;
                ok && t < sizeof(reorder_types) / sizeof(reorder_types[0]); ++t)
                for (int k = 0; ok && k < ORDER_KINDS; ++k)
                    ok = reorder_case_ok(
                        ctx, few[f], reorder_types[t], sizes[s], k, 5 + s);
    check(ok,
        "eg_reorder: 1 and 3 planes of int8, int32, uint32, int64, float32, "
        "float64, a vector of three float64 and a vector of four int8 over "
        "0, 1, 255, 256, 257 and 100000 samples, by the identity, the reverse "
        "and a sort's output, equal out[j] = in[order[j]] with 1, 4 and the "
        "default number of threads (an int32 and a uint32 order)");

    ok = 1;
    for (size_t s = 0; ok && s < 5; ++s)
        for (size_t t = 0;
            ok && t < sizeof(reorder_types) / sizeof(reorder_types[0]); ++t)
            for (int k = 0; ok && k < ORDER_KINDS; ++k)
                ok = reorder_case_ok(
                    ctx, 64, reorder_types[t], sizes[s], k, 9 + s);
    ok = ok
        && reorder_case_ok(
            ctx, 64, reorder_types[1], REORDER_MAX_N, ORDER_SORTED, 3)
        && reorder_case_ok(ctx, 65, reorder_types[5], 1000, ORDER_REVERSE, 4);
    check(ok,
        "eg_reorder: 64 planes of every type over 0, 1, 255, 256 and 257 "
        "samples and of int32 over 100000, and 65 planes of float64: the same "
        "result (the runtime's group of 64 planes is not a limit of the call)");

    /* the refusals by name; after each the planes are byte-identical */
    static int32_t src[16], other[16], obuf[16], wbuf[8];
    static double dbuf[16];
    static int32_t keep0[16], keep1[16];
    for (int i = 0; i < 16; ++i) {
        src[i]   = 100 + i;
        other[i] = 200 + i;
        obuf[i]  = 15 - i;
        keep0[i] = src[i];
        keep1[i] = other[i];
    }
    struct tensor ta, tb, to, tshort, tf, t2d, tov, tcell;
    eg_plane* pa     = wrap(ctx, &ta, src, 16, kDLInt, 32);
    eg_plane* pb     = wrap(ctx, &tb, other, 16, kDLInt, 32);
    eg_plane* po     = wrap(ctx, &to, obuf, 16, kDLInt, 32);
    eg_plane* pshort = wrap(ctx, &tshort, wbuf, 8, kDLInt, 32);
    eg_plane* pf     = wrap(ctx, &tf, dbuf, 16, kDLFloat, 64);
    eg_plane* pover  = wrap(ctx, &tov, src + 4, 8, kDLInt, 32);
    eg_plane* pcell  = wrap(ctx, &tcell, src, 1, kDLInt, 32);
    if (pcell)
        tcell.managed.dl_tensor.ndim = 0;
    tensor_init(&t2d, src, 4, 32);
    tensor_as(&t2d, kDLInt, 32);
    tensor_2d(&t2d, 4, 4);
    eg_plane* p2d = NULL;
    eg_plane_wrap(ctx, &t2d.managed, &p2d);
    eg_plane* two[2] = { pa, pb };
    eg_plane* one[1] = { pa };
#define UNTOUCHED                                                              \
    (memcmp(src, keep0, sizeof(src)) == 0                                      \
        && memcmp(other, keep1, sizeof(other)) == 0)
    ok = pa && pb && po && pshort && pf && pcell && pover && p2d;
    check(ok && reorder_do(ctx, one, 1, po, 0) == EG_OK && src[0] == 115
            && src[15] == 100,
        "eg_reorder: the reverse order of 16 samples, one plane");
    memcpy(src, keep0, sizeof(src));

    check(reorder_do(ctx, one, 0, po, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "n_planes is 0")
            && reorder_do(ctx, NULL, 1, po, 0) == EG_BAD_REQUEST && UNTOUCHED,
        "eg_reorder with no planes or a NULL table: BAD_REQUEST by name");
    check(reorder_do(ctx, one, 1, po, 2) == EG_BAD_REQUEST
            && reorder_do(ctx, one, 1, NULL, 0) == EG_BAD_REQUEST
            && eg_reorder(ctx, NULL) == EG_BAD_REQUEST && UNTOUCHED,
        "eg_reorder with unknown flag bits, a NULL order or a NULL descriptor: "
        "BAD_REQUEST");
    eg_plane* with_null[2] = { pa, NULL };
    check(reorder_do(ctx, with_null, 2, po, 0) == EG_BAD_REQUEST && UNTOUCHED,
        "eg_reorder with a NULL plane among the planes: BAD_REQUEST");
    check(reorder_do(ctx, one, 1, pf, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "order must be an int32 or uint32 plane")
            && reorder_do(ctx, one, 1, p2d, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "run-time axes") && UNTOUCHED,
        "eg_reorder with an order that is not an Index plane: BAD_REQUEST by "
        "name");
    check(reorder_do(ctx, one, 1, pshort, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "plane 0 has 16 samples, order has 8")
            && UNTOUCHED,
        "eg_reorder with an order of another extent than the planes: "
        "BAD_REQUEST by name");
    eg_plane* mixed[2] = { pa, pshort };
    check(reorder_do(ctx, mixed, 2, po, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "plane 1 has 8 samples, order has 16")
            && UNTOUCHED,
        "eg_reorder with planes of differing sample extents: BAD_REQUEST by "
        "name");
    eg_plane* cell_one[1] = { pcell };
    check(pcell && reorder_do(ctx, cell_one, 1, po, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "plane 0 is a cell") && UNTOUCHED,
        "eg_reorder with a plane that has no sample axis: BAD_REQUEST by name");
    eg_plane* same[2] = { pa, pa };
    check(reorder_do(ctx, same, 2, po, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "overlap; the planes must be distinct")
            && UNTOUCHED,
        "eg_reorder with one plane twice: BAD_REQUEST (distinct planes)");
    eg_plane* inside[1] = { pover };
    struct tensor tin;
    eg_plane* inside_order = wrap(ctx, &tin, src, 8, kDLInt, 32);
    check(inside_order
            && reorder_do(ctx, inside, 1, inside_order, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "overlaps order") && UNTOUCHED,
        "eg_reorder with a plane inside the order: BAD_REQUEST (distinct)");
    eg_plane_free(ctx, inside_order);
    eg_plane* flat[1] = { p2d };
    check(reorder_do(ctx, flat, 1, po, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "plane 0 has 4 samples, order has 16")
            && UNTOUCHED,
        "eg_reorder with a (4, 4) plane against an order of 16: BAD_REQUEST "
        "naming the sample extent");

    /* an entry outside [0, n) is counted in one pass and nothing moves */
    obuf[3] = 16;
    obuf[9] = -1;
    check(reorder_do(ctx, two, 2, po, 0) == EG_BAD_REQUEST
            && reason_has(
                ctx, "reorder: 2 entries of order are outside [0, 16)")
            && UNTOUCHED,
        "eg_reorder with entries outside [0, n): BAD_REQUEST with the count "
        "in the text, the planes untouched");
    for (int i = 0; i < 16; ++i)
        obuf[i] = 15 - i;

    /* recorded, described and replayed over a changed order */
    eg_graph* g = NULL;
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    ok            = eg_record_begin(ctx) == EG_OK
        && reorder_do(ctx, two, 2, po, 0) == EG_OK
        && eg_record_end(ctx, NULL, &g) == EG_OK
        && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 1
        && d.nodes[0].kind == EG_GNODE_REORDER && d.nodes[0].n_planes == 3
        && d.nodes[0].planes[0] == pa && d.nodes[0].access[0] == 3
        && d.nodes[0].planes[1] == pb && d.nodes[0].access[1] == 3
        && d.nodes[0].planes[2] == po && d.nodes[0].access[2] == 1;
    ok = ok && UNTOUCHED; /* recording moves nothing */
    for (int i = 0; i < 16; ++i)
        obuf[i] = (i + 1) % 16;
    ok = ok && eg_graph_launch(ctx, g) == EG_OK;
    for (int j = 0; ok && j < 16; ++j)
        ok = src[j] == keep0[(j + 1) % 16] && other[j] == keep1[(j + 1) % 16];
    obuf[5] = 99;
    memcpy(src, keep0, sizeof(src));
    memcpy(other, keep1, sizeof(other));
    ok = ok && eg_graph_launch(ctx, g) == EG_BAD_REQUEST
        && reason_has(ctx, "reorder: 1 entries of order are outside [0, 16)")
        && UNTOUCHED;
    check(ok,
        "eg_reorder recorded: one EG_GNODE_REORDER node reading order and "
        "reading and writing the planes; a replay reads the order as it is "
        "then, and an entry outside [0, n) at the replay fails with the count "
        "and moves nothing");
    eg_graph_free(ctx, g);

    struct eg_record_end_desc diff;
    memset(&diff, 0, sizeof(diff));
    diff.struct_size = sizeof(diff);
    diff.flags       = EG_RECORD_DIFF;
    g                = NULL;
    for (int i = 0; i < 16; ++i)
        obuf[i] = 15 - i;
    ok = eg_record_begin(ctx) == EG_OK
        && reorder_do(ctx, two, 2, po, 0) == EG_OK;
    check(ok && eg_record_end(ctx, &diff, &g) == EG_OK && g != NULL,
        "eg_reorder in a DIFF recording: accepted (its reverse is the scatter "
        "through the order, values in the reverse rows below)");
    if (g)
        eg_graph_free(ctx, g);

    eg_plane* gone[] = { pa, pb, po, pshort, pf, pcell, pover, p2d };
    for (size_t i = 0; i < sizeof(gone) / sizeof(gone[0]); ++i)
        eg_plane_free(ctx, gone[i]);
#undef UNTOUCHED
}

/* ---- the reverse of eg_reorder
 * ---------------------------------------------------------- */

/* Real values from a seed, stored as float32 or float64. */
static void fill_real(void* p, size_t count, uint8_t bits, uint64_t seed)
{
    uint64_t state = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (size_t i = 0; i < count; ++i) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const double v = (double)(int64_t)(state >> 40) / 1024.0;
        if (bits == 64)
            ((double*)p)[i] = v;
        else
            ((float*)p)[i] = (float)v;
    }
}

/* A DIFF recording of whatever `record` calls, ended into a graph, launched
 * once. */
static eg_graph* diff_graph(
    eg_ctx* ctx, int (*record)(eg_ctx*, void*), void* arg)
{
    struct eg_record_end_desc diff;
    memset(&diff, 0, sizeof(diff));
    diff.struct_size = sizeof(diff);
    diff.flags       = EG_RECORD_DIFF;
    eg_graph* g      = NULL;
    if (eg_record_begin(ctx) != EG_OK)
        return NULL;
    if (!record(ctx, arg)) {
        eg_record_abort(ctx);
        return NULL;
    }
    if (eg_record_end(ctx, &diff, &g) != EG_OK
        || eg_graph_launch(ctx, g) != EG_OK) {
        if (g)
            eg_graph_free(ctx, g);
        return NULL;
    }
    return g;
}

/* The reverse of g with the given outputs, seeds, inputs and grads. */
static eg_status reverse_do(eg_ctx* ctx, eg_graph* g, eg_plane* const* outputs,
    eg_plane* const* seeds, int n_out, eg_plane* const* inputs,
    eg_plane* const* grads, int n_in)
{
    struct eg_graph_reverse_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_seeds     = n_out;
    d.outputs     = outputs;
    d.seeds       = seeds;
    d.n_grads     = n_in;
    d.inputs      = inputs;
    d.grads       = grads;
    return eg_graph_reverse(ctx, g, &d);
}

typedef struct {
    eg_plane* const* planes;
    uint32_t n_planes;
    eg_plane* order;
} reorder_record;

static int record_reorder(eg_ctx* ctx, void* arg)
{
    const reorder_record* r = arg;
    return reorder_do(ctx, r->planes, r->n_planes, r->order, 0) == EG_OK;
}

/* n_planes real planes of `rows` rows and one int32 plane (it carries no
 * adjoint) reordered by `kind`; the reverse scatters every seed through the
 * order: grad[r][order[j]] = seed[r][j], a loop written here. */
static int reorder_reverse_case(eg_ctx* ctx, int n_planes, int rows,
    uint8_t bits, int n, int kind, uint64_t seed)
{
    const size_t es = bits / 8, elems = (size_t)rows * n;
    static int32_t order[REORDER_MAX_N], ints[REORDER_MAX_N];
    static struct tensor tp[5], tseed[4], tgrad[4], tint, to;
    void *data[4], *seeds[4], *grads[4], *want[4];
    eg_plane *planes[5], *pseed[4], *pgrad[4];
    int ok = reorder_fill_order(ctx, order, n, kind, seed);
    for (int k = 0; k < n_planes; ++k) {
        data[k]  = malloc(elems * es + 1);
        seeds[k] = malloc(elems * es + 1);
        grads[k] = malloc(elems * es + 1);
        want[k]  = malloc(elems * es + 1);
        fill_real(data[k], elems, bits, seed + 1 + (uint64_t)k);
        fill_real(seeds[k], elems, bits, seed + 50 + (uint64_t)k);
        for (size_t r = 0; r < (size_t)rows; ++r)
            for (int j = 0; j < n; ++j)
                memcpy((char*)want[k] + (r * n + (size_t)order[j]) * es,
                    (char*)seeds[k] + (r * n + (size_t)j) * es, es);
        planes[k] = wrap_rows(ctx, &tp[k], data[k], n, kDLFloat, bits, rows);
        pseed[k] = wrap_rows(ctx, &tseed[k], seeds[k], n, kDLFloat, bits, rows);
        pgrad[k] = wrap_rows(ctx, &tgrad[k], grads[k], n, kDLFloat, bits, rows);
        ok       = ok && planes[k] && pseed[k] && pgrad[k];
    }
    for (int i = 0; i < n; ++i)
        ints[i] = i;
    planes[n_planes]   = wrap(ctx, &tint, ints, n, kDLInt, 32);
    eg_plane* po       = wrap(ctx, &to, order, n, kDLInt, 32);
    ok                 = ok && planes[n_planes] && po;
    reorder_record rec = { planes, (uint32_t)n_planes + 1, po };
    eg_graph* g        = ok ? diff_graph(ctx, record_reorder, &rec) : NULL;
    ok                 = ok && g;
    static const int threads[] = { 1, 4, 0 };
    for (size_t t = 0; ok && t < 3; ++t) {
        eg_host_threads(ctx, threads[t]);
        for (int k = 0; k < n_planes; ++k)
            memset(grads[k], 0x55, elems * es);
        ok = reverse_do(
                 ctx, g, planes, pseed, n_planes, planes, pgrad, n_planes)
            == EG_OK;
        for (int k = 0; ok && k < n_planes; ++k)
            ok = memcmp(grads[k], want[k], elems * es) == 0;
    }
    eg_host_threads(ctx, 0);
    if (g)
        eg_graph_free(ctx, g);
    for (int k = 0; k < n_planes; ++k) {
        eg_plane_free(ctx, planes[k]);
        eg_plane_free(ctx, pseed[k]);
        eg_plane_free(ctx, pgrad[k]);
        free(data[k]);
        free(seeds[k]);
        free(grads[k]);
        free(want[k]);
    }
    eg_plane_free(ctx, planes[n_planes]);
    eg_plane_free(ctx, po);
    return ok;
}

static void check_reverse_reorder(eg_ctx* ctx)
{
    static const int sizes[] = { 0, 1, 257, REORDER_MAX_N };
    int ok                   = 1;
    for (size_t s = 0; ok && s < 4; ++s)
        for (int bits = 32; ok && bits <= 64; bits += 32)
            for (int kind = 0; ok && kind < ORDER_KINDS; ++kind)
                ok = reorder_reverse_case(
                         ctx, 1, 1, (uint8_t)bits, sizes[s], kind, 3 + s)
                    && reorder_reverse_case(
                        ctx, 3, 1, (uint8_t)bits, sizes[s], kind, 8 + s)
                    && reorder_reverse_case(
                        ctx, 2, 3, (uint8_t)bits, sizes[s], kind, 13 + s);
    check(ok,
        "eg_reorder reverse: the seeds of 1 and 3 planes, and of 2 planes of "
        "three rows, scatter through the order (the inverse permutation) "
        "equal a loop, float32 and float64, over 0, 1, 257 and 100000 samples "
        "by the identity, the reverse and a sort's output, with 1, 4 and the "
        "default number of threads; an int32 plane moved beside them carries "
        "none");
}

/* ---- the reverse of eg_scan
 * ---------------------------------------------------------- */

/* Multiples of 1/8 in [-4, 4) with `distinct` different values: every sum below
 * is exact in float32 and float64, so the sums equal a left-to-right loop in
 * any grouping. */
static void fill_small(
    void* p, size_t count, uint8_t bits, int distinct, uint64_t seed)
{
    uint64_t state = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (size_t i = 0; i < count; ++i) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const double v
            = (double)((int)((state >> 40) % (uint64_t)distinct) - distinct / 2)
            / 8.0;
        if (bits == 64)
            ((double*)p)[i] = v;
        else
            ((float*)p)[i] = (float)v;
    }
}

static double real_at(const void* p, size_t i, uint8_t bits)
{
    return bits == 64 ? ((const double*)p)[i] : (double)((const float*)p)[i];
}

static void real_put(void* p, size_t i, uint8_t bits, double v)
{
    if (bits == 64)
        ((double*)p)[i] = v;
    else
        ((float*)p)[i] = (float)v;
}

typedef struct {
    eg_plane *x, *y;
    eg_scan_op op;
    uint32_t flags;
    eg_plane* index; /* the winner plane the scan writes, or NULL */
} scan_record;

static int record_scan(eg_ctx* ctx, void* arg)
{
    const scan_record* r = arg;
    return scan_winner_do(ctx, r->x, r->y, r->index, r->op, r->flags) == EG_OK;
}

/* The loop the transpose of a scan is checked against: a sum gives in[i] the
 * sum of dy over the outputs that fold it; a minimum or maximum gives the dy of
 * out[k] to the running winner of k (the lowest sample among equals), summed in
 * sample order. */
static void scan_want(const void* x, const void* dy, void* want, size_t n,
    uint8_t bits, eg_scan_op op, int exclusive)
{
    for (size_t i = 0; i < n; ++i)
        real_put(want, i, bits, 0.0);
    if (op == EG_SCAN_SUM) {
        double run = 0.0;
        for (size_t i = n; i-- > 0;) {
            if (exclusive) {
                real_put(want, i, bits, run);
                run += real_at(dy, i, bits);
            } else {
                run += real_at(dy, i, bits);
                real_put(want, i, bits, run);
            }
        }
        return;
    }
    long win = -1;
    for (size_t i = 0; i < n; ++i) {
        if (exclusive && win >= 0)
            real_put(want, (size_t)win, bits,
                real_at(want, (size_t)win, bits) + real_at(dy, i, bits));
        const double v    = real_at(x, i, bits);
        const double best = win >= 0 ? real_at(x, (size_t)win, bits) : 0.0;
        if (!isnan(v) && (win < 0 || (op == EG_SCAN_MIN ? v < best : v > best)))
            win = (long)i;
        if (!exclusive && win >= 0)
            real_put(want, (size_t)win, bits,
                real_at(want, (size_t)win, bits) + real_at(dy, i, bits));
    }
}

static int scan_reverse_case(eg_ctx* ctx, uint8_t bits, int n, eg_scan_op op,
    int exclusive, uint64_t seed, int with_winners, int with_nan)
{
    const size_t es = bits / 8;
    void* x         = malloc((size_t)n * es + 1);
    void* y         = malloc((size_t)n * es + 1);
    void* dy        = malloc((size_t)n * es + 1);
    void* grad      = malloc((size_t)n * es + 1);
    void* want      = malloc((size_t)n * es + 1);
    int32_t* samples  = malloc((size_t)n * sizeof(int32_t) + 1);
    struct tensor tx, ty, td, tg, tl;
    fill_small(x, (size_t)n, bits, op == EG_SCAN_SUM ? 64 : 8, seed);
    fill_small(dy, (size_t)n, bits, 64, seed + 7);
    /* NaN samples, a leading run included: a prefix of nothing but NaN has no
     * winner */
    for (int i = 0; with_nan && i < n; ++i)
        if (i < 3 || i % 13 == 5)
            real_put(x, (size_t)i, bits, NAN);
    scan_want(x, dy, want, (size_t)n, bits, op, exclusive);
    eg_plane* px    = wrap(ctx, &tx, x, n, kDLFloat, bits);
    eg_plane* py    = wrap(ctx, &ty, y, n, kDLFloat, bits);
    eg_plane* pd    = wrap(ctx, &td, dy, n, kDLFloat, bits);
    eg_plane* pg    = wrap(ctx, &tg, grad, n, kDLFloat, bits);
    eg_plane* pl = with_winners ? wrap(ctx, &tl, samples, n, kDLInt, 32) : NULL;
    scan_record rec = { px, py, op, exclusive ? EG_SCAN_EXCLUSIVE : 0, pl };
    eg_graph* g     = px && py && pd && pg && (pl || !with_winners)
        ? diff_graph(ctx, record_scan, &rec)
        : NULL;
    int ok                     = g != NULL;
    static const int threads[] = { 1, 4, 0 };
    for (size_t t = 0; ok && t < 3; ++t) {
        eg_host_threads(ctx, threads[t]);
        memset(grad, 0x55, (size_t)n * es);
        ok = reverse_do(ctx, g, &py, &pd, 1, &px, &pg, 1) == EG_OK
            && memcmp(grad, want, (size_t)n * es) == 0;
    }
    eg_host_threads(ctx, 0);
    if (g)
        eg_graph_free(ctx, g);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, pd);
    eg_plane_free(ctx, pg);
    eg_plane_free(ctx, pl);
    free(x);
    free(y);
    free(dy);
    free(grad);
    free(want);
    free(samples);
    return ok;
}

static void check_reverse_scan(eg_ctx* ctx)
{
    static const int sizes[] = { 0, 1, 257, REORDER_MAX_N };
    int ok                   = 1;
    for (size_t s = 0; ok && s < 4; ++s)
        for (int bits = 32; ok && bits <= 64; bits += 32)
            for (int ex = 0; ok && ex < 2; ++ex)
                ok = scan_reverse_case(ctx, (uint8_t)bits, sizes[s],
                    EG_SCAN_SUM, ex, 21 + s, 0, 0);
    check(ok,
        "eg_scan sum reverse: the suffix scan of the adjoint of out "
        "(cumsum(dy[::-1])[::-1] inclusive, the same shifted by one sample "
        "exclusive) equals a loop, float32 and float64, over 0, 1, 257 and "
        "100000 samples, byte-identical at 1, 4 and the default threads");
    ok = 1;
    for (size_t s = 0; ok && s < 4; ++s)
        for (int bits = 32; ok && bits <= 64; bits += 32)
            for (int ex = 0; ok && ex < 2; ++ex)
                for (int op = EG_SCAN_MIN; ok && op <= EG_SCAN_MAX; ++op)
                    ok = scan_reverse_case(ctx, (uint8_t)bits, sizes[s],
                        (eg_scan_op)op, ex, 41 + s, 0, 0);
    check(ok,
        "eg_scan min and max reverse: the adjoint of each output goes to its "
        "running winner (the lowest sample among equals), each winner "
        "receiving one run summed in sample order, inclusive and exclusive, "
        "float32 and float64, over 0, 1, 257 and 100000 samples, "
        "byte-identical at 1, 4 and the default threads");
    ok = 1;
    for (size_t s = 0; ok && s < 4; ++s)
        for (int bits = 32; ok && bits <= 64; bits += 32)
            for (int ex = 0; ok && ex < 2; ++ex)
                for (int op = EG_SCAN_MIN; ok && op <= EG_SCAN_MAX; ++op)
                    ok = scan_reverse_case(ctx, (uint8_t)bits, sizes[s],
                        (eg_scan_op)op, ex, 41 + s, 1, 0);
    check(ok,
        "eg_scan min and max with a recorded winner plane: the reverse gives "
        "the bytes of the loop, the same as the reverse that finds the "
        "winners again, over 0, 1, 257 and 100000 samples at 1, 4 and the "
        "default threads");
    ok = 1;
    for (size_t s = 0; ok && s < 4; ++s)
        for (int bits = 32; ok && bits <= 64; bits += 32)
            for (int ex = 0; ok && ex < 2; ++ex)
                for (int op = EG_SCAN_MIN; ok && op <= EG_SCAN_MAX; ++op)
                    for (int winners = 0; ok && winners < 2; ++winners)
                        ok = scan_reverse_case(ctx, (uint8_t)bits, sizes[s],
                            (eg_scan_op)op, ex, 61 + s, winners, 1);
    check(ok,
        "eg_scan min and max reverse over samples with NaN, with and without a "
        "recorded winner plane: the cotangent of a prefix with no winner goes "
        "nowhere and that of the others to their winner, equal to a loop, "
        "float32 and float64, over 0, 1, 257 and 100000 samples at 1, 4 and the "
        "default threads");
}

/* ---- the gradient of an intermediate plane
 * ----------------------------------- x (and z) copied into a, a summed by an
 * inclusive scan into y, y seeded. The gradient asked of a is the cotangent of
 * the value the scan reads, the suffix sum of the seed, taken where the LAST
 * copy into a ends. */
typedef struct {
    eg_plane *x, *z, *a, *y;
    int stores_twice; /* z is copied into a after x */
} intermediate_record;

static int record_intermediate(eg_ctx* ctx, void* arg)
{
    const intermediate_record* r = arg;
    return eg_copy(ctx, r->x, r->a) == EG_OK
        && (!r->stores_twice || eg_copy(ctx, r->z, r->a) == EG_OK)
        && scan_winner_do(ctx, r->a, r->y, NULL, EG_SCAN_SUM, 0) == EG_OK;
}

static void check_reverse_intermediate(eg_ctx* ctx)
{
    enum { N = 64 };
    double x[N], z[N], a[N], y[N], dy[N], want[N], gx[N], gz[N], ga[N];
    struct tensor tx, tz, ta, ty, td, tgx, tgz, tga;
    double run = 0.0;
    for (int i = 0; i < N; ++i) {
        x[i]  = 0.5 + i;
        z[i]  = 2.0 - 0.25 * i;
        dy[i] = 1.0 / (1 + i);
    }
    for (int i = N; i-- > 0;) {
        run += dy[i];
        want[i] = run;
    }
    eg_plane* px   = wrap(ctx, &tx, x, N, kDLFloat, 64);
    eg_plane* pz   = wrap(ctx, &tz, z, N, kDLFloat, 64);
    eg_plane* pa   = wrap(ctx, &ta, a, N, kDLFloat, 64);
    eg_plane* py   = wrap(ctx, &ty, y, N, kDLFloat, 64);
    eg_plane* pd   = wrap(ctx, &td, dy, N, kDLFloat, 64);
    eg_plane* pgx  = wrap(ctx, &tgx, gx, N, kDLFloat, 64);
    eg_plane* pgz  = wrap(ctx, &tgz, gz, N, kDLFloat, 64);
    eg_plane* pga  = wrap(ctx, &tga, ga, N, kDLFloat, 64);
    int ok         = px && pz && pa && py && pd && pgx && pgz && pga;
    int exact_once = 0, exact_twice = 0;
    for (int twice = 0; ok && twice < 2; ++twice) {
        intermediate_record rec = { px, pz, pa, py, twice };
        eg_graph* g             = diff_graph(ctx, record_intermediate, &rec);
        eg_plane* inputs[3]     = { px, pa, pz };
        eg_plane* grads[3]      = { pgx, pga, pgz };
        memset(gx, 0x55, sizeof(gx));
        memset(ga, 0x55, sizeof(ga));
        memset(gz, 0x55, sizeof(gz));
        ok = g
            && reverse_do(ctx, g, &py, &pd, 1, inputs, grads, twice ? 3 : 2)
                == EG_OK;
        int a_ok = ok, x_ok = ok, z_ok = ok;
        for (int i = 0; ok && i < N; ++i) {
            a_ok = a_ok && ga[i] == want[i];
            x_ok = x_ok && gx[i] == (twice ? 0.0 : want[i]);
            z_ok = z_ok && (!twice || gz[i] == want[i]);
        }
        if (twice)
            exact_twice = a_ok && x_ok && z_ok;
        else
            exact_once = a_ok && x_ok && z_ok;
        if (g)
            eg_graph_free(ctx, g);
    }
    check(ok && exact_once && exact_twice,
        "the gradient of a plane the graph stores before anything reads it is "
        "the suffix sum of the seed (a loop), taken at "
        "its last store: asked beside the input it was copied from, both equal "
        "the loop (the input keeps its gradient at the graph's start); a plane "
        "copied into twice gives it at "
        "the second, and the first source gets zero");
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, pz);
    eg_plane_free(ctx, pa);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, pd);
    eg_plane_free(ctx, pgx);
    eg_plane_free(ctx, pgz);
    eg_plane_free(ctx, pga);
}

/* ---- the reverse of a scan and of a reorder inside a WHILE body -------------
 * Three bodies over eight samples, run three times: (0) a sum scan of x into y,
 * then a min or max scan of y back into x; (1) x reordered in place; (2) a sum
 * scan of x into y, y reordered, y copied into x. The reverse rebuilds each
 * window by running the body again, so the cotangent of x at entry and the
 * value x holds after the reverse (its state restored to the forward's last)
 * are each checked against the loop written here, in whole numbers that are
 * exact at either width. */

enum { WHILE_N = 8, WHILE_ITERS = 3 };

typedef struct {
    int kind;
    eg_scan_op op;
    eg_plane *x, *y, *order, *counter, *limit;
} while_record;

static int record_while_body(eg_ctx* ctx, void* arg)
{
    const while_record* r = arg;
    struct eg_cond_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.kind        = EG_COND_WHILE;
    d.max_iters   = WHILE_ITERS;
    d.counter     = r->counter;
    d.limit       = r->limit;
    int ok        = eg_record_cond_begin(ctx, &d) == EG_OK;
    if (r->kind == 0)
        ok = ok && scan_do(ctx, r->x, r->y, EG_SCAN_SUM, 0) == EG_OK
            && scan_do(ctx, r->y, r->x, r->op, 0) == EG_OK;
    else if (r->kind == 1)
        ok = ok && reorder_do(ctx, &r->x, 1, r->order, 0) == EG_OK;
    else
        ok = ok && scan_do(ctx, r->x, r->y, EG_SCAN_SUM, 0) == EG_OK
            && reorder_do(ctx, &r->y, 1, r->order, 0) == EG_OK
            && eg_copy(ctx, r->y, r->x) == EG_OK;
    return ok && eg_record_cond_end(ctx) == EG_OK;
}

/* One iteration of the body on whole numbers: out from x. */
static void while_step(
    int kind, eg_scan_op op, const int32_t* order, const double* x, double* out)
{
    double sum[WHILE_N], run = 0;
    for (int j = 0; j < WHILE_N; ++j)
        sum[j] = (run += x[j]);
    for (int j = 0; j < WHILE_N; ++j) {
        if (kind == 1)
            out[j] = x[order[j]];
        else if (kind == 2)
            out[j] = sum[order[j]];
        else
            out[j] = j == 0
                    || (op == EG_SCAN_MAX ? sum[j] > out[j - 1]
                                          : sum[j] < out[j - 1])
                ? sum[j]
                : out[j - 1];
    }
}

/* The adjoint of one iteration at the state x: bar becomes the cotangent of
 * x. A min or max scan gives each prefix's cotangent to its winner, the lowest
 * sample among equals. */
static void while_back(
    int kind, eg_scan_op op, const int32_t* order, const double* x, double* bar)
{
    double sum[WHILE_N], to_sum[WHILE_N] = { 0 }, run = 0;
    for (int j = 0; j < WHILE_N; ++j)
        sum[j] = (run += x[j]);
    if (kind == 1) {
        double moved[WHILE_N];
        for (int j = 0; j < WHILE_N; ++j)
            moved[order[j]] = bar[j];
        memcpy(bar, moved, sizeof(moved));
        return;
    }
    for (int j = 0, win = 0; j < WHILE_N; ++j) {
        if (kind == 2) {
            to_sum[order[j]] = bar[j];
            continue;
        }
        if (op == EG_SCAN_MAX ? sum[j] > sum[win] : sum[j] < sum[win])
            win = j;
        to_sum[win] += bar[j];
    }
    run = 0;
    for (int j = WHILE_N - 1; j >= 0; --j)
        bar[j] = (run += to_sum[j]);
}

static int while_scan_reorder_case(
    eg_ctx* ctx, uint8_t bits, int kind, eg_scan_op op)
{
    const size_t es = bits / 8;
    int32_t order[WHILE_N];
    uint32_t counter = 0, limit = WHILE_ITERS;
    double x0[WHILE_N], state[WHILE_ITERS + 1][WHILE_N], bar[WHILE_N],
        seed[WHILE_N];
    char *x = malloc(WHILE_N * es), *y = malloc(WHILE_N * es),
         *s = malloc(WHILE_N * es), *g = malloc(WHILE_N * es);
    for (int j = 0; j < WHILE_N; ++j) {
        order[j]    = (j * 3 + 1) % WHILE_N;
        state[0][j] = x0[j] = ((j * 7 + 3) % 11) - 5;
        bar[j] = seed[j] = (j % 3) + 1;
        real_put(x, (size_t)j, bits, x0[j]);
        real_put(s, (size_t)j, bits, seed[j]);
    }
    for (int k = 0; k < WHILE_ITERS; ++k)
        while_step(kind, op, order, state[k], state[k + 1]);
    for (int k = WHILE_ITERS - 1; k >= 0; --k)
        while_back(kind, op, order, state[k], bar);
    struct tensor tx, ty, to, tc, tl, ts, tg;
    eg_plane* px     = wrap(ctx, &tx, x, WHILE_N, kDLFloat, bits);
    eg_plane* py     = wrap(ctx, &ty, y, WHILE_N, kDLFloat, bits);
    eg_plane* po     = wrap(ctx, &to, order, WHILE_N, kDLInt, 32);
    eg_plane* pc     = wrap(ctx, &tc, &counter, 1, kDLUInt, 32);
    eg_plane* pl     = wrap(ctx, &tl, &limit, 1, kDLUInt, 32);
    eg_plane* ps     = wrap(ctx, &ts, s, WHILE_N, kDLFloat, bits);
    eg_plane* pg     = wrap(ctx, &tg, g, WHILE_N, kDLFloat, bits);
    while_record rec = { kind, op, px, py, po, pc, pl };
    int ok           = px && py && po && pc && pl && ps && pg;
    eg_graph* graph  = NULL;
    struct eg_record_end_desc diff;
    memset(&diff, 0, sizeof(diff));
    diff.struct_size = sizeof(diff);
    diff.flags       = EG_RECORD_DIFF;
    ok = ok && eg_record_begin(ctx) == EG_OK && record_while_body(ctx, &rec)
        && eg_record_end(ctx, &diff, &graph) == EG_OK
        && eg_graph_launch(ctx, graph) == EG_OK;
    static const int threads[] = { 1, 4, 0 };
    for (size_t t = 0; ok && t < 3; ++t) {
        eg_host_threads(ctx, threads[t]);
        memset(g, 0x55, WHILE_N * es);
        ok = reverse_do(ctx, graph, &px, &ps, 1, &px, &pg, 1) == EG_OK;
        for (int j = 0; ok && j < WHILE_N; ++j)
            ok = real_at(g, (size_t)j, bits) == bar[j]
                && real_at(x, (size_t)j, bits) == state[WHILE_ITERS][j];
    }
    eg_host_threads(ctx, 0);
    if (graph)
        eg_graph_free(ctx, graph);
    else
        eg_record_abort(ctx); /* a refused end leaves the recording open */
    eg_plane* all[] = { px, py, po, pc, pl, ps, pg };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i)
        eg_plane_free(ctx, all[i]);
    free(x);
    free(y);
    free(s);
    free(g);
    return ok;
}

static void check_reverse_scan_reorder_in_while(eg_ctx* ctx)
{
    int ok = 1;
    for (int bits = 32; ok && bits <= 64; bits += 32)
        for (int op = EG_SCAN_MIN; ok && op <= EG_SCAN_MAX; ++op)
            ok = while_scan_reorder_case(ctx, (uint8_t)bits, 0, (eg_scan_op)op);
    check(ok,
        "a sum scan then a min or max scan in a WHILE body, reversed: the "
        "cotangent at entry and the state restored equal the loop written "
        "here, float32 and float64, at 1, 4 and the default threads");
    ok = 1;
    for (int bits = 32; ok && bits <= 64; bits += 32)
        ok = while_scan_reorder_case(ctx, (uint8_t)bits, 1, EG_SCAN_SUM)
            && while_scan_reorder_case(ctx, (uint8_t)bits, 2, EG_SCAN_SUM);
    check(ok,
        "a reorder, and a sum scan with a reorder and a copy, in a WHILE body, "
        "reversed: the cotangent at entry and the state restored equal the "
        "loop written here, float32 and float64, at 1, 4 and the default "
        "threads");
    /* what stays refused: a scan with a winner plane, and a reorder that
     * moves an integer plane, each by name at the end of the recording */
    double x[WHILE_N] = { 0 }, y[WHILE_N] = { 0 };
    int32_t order[WHILE_N] = { 0, 1, 2, 3, 4, 5, 6, 7 }, win[WHILE_N] = { 0 };
    uint32_t counter = 0, limit = WHILE_ITERS;
    struct tensor tx, ty, to, tw, tc, tl;
    eg_plane* px = wrap(ctx, &tx, x, WHILE_N, kDLFloat, 64);
    eg_plane* py = wrap(ctx, &ty, y, WHILE_N, kDLFloat, 64);
    eg_plane* po = wrap(ctx, &to, order, WHILE_N, kDLInt, 32);
    eg_plane* pw = wrap(ctx, &tw, win, WHILE_N, kDLInt, 32);
    eg_plane* pc = wrap(ctx, &tc, &counter, 1, kDLUInt, 32);
    eg_plane* pl = wrap(ctx, &tl, &limit, 1, kDLUInt, 32);
    struct eg_record_end_desc diff;
    struct eg_scan_desc sd;
    struct eg_cond_desc cd;
    memset(&diff, 0, sizeof(diff));
    memset(&sd, 0, sizeof(sd));
    memset(&cd, 0, sizeof(cd));
    diff.struct_size = sizeof(diff);
    diff.flags       = EG_RECORD_DIFF;
    sd.struct_size   = sizeof(sd);
    sd.in            = px;
    sd.out           = py;
    sd.index         = pw;
    sd.op            = EG_SCAN_MAX;
    cd.struct_size   = sizeof(cd);
    cd.kind          = EG_COND_WHILE;
    cd.max_iters     = WHILE_ITERS;
    cd.counter       = pc;
    cd.limit         = pl;
    eg_graph* g      = NULL;
    ok = px && py && po && pw && pc && pl && eg_record_begin(ctx) == EG_OK
        && eg_record_cond_begin(ctx, &cd) == EG_OK && eg_scan(ctx, &sd) == EG_OK
        && eg_record_cond_end(ctx) == EG_OK
        && eg_record_end(ctx, &diff, &g) == EG_NOT_WRITTEN
        && reason_has(ctx, "a scan that writes a winner plane inside a WHILE");
    eg_record_abort(ctx);
    check(ok,
        "a scan with a winner plane in a WHILE body of a DIFF recording is "
        "refused by name at the end of the recording");
    eg_plane* both[] = { px, pw };
    cd.max_iters     = WHILE_ITERS;
    ok               = px && pw && eg_record_begin(ctx) == EG_OK
        && eg_record_cond_begin(ctx, &cd) == EG_OK
        && reorder_do(ctx, both, 2, po, 0) == EG_OK
        && eg_record_cond_end(ctx) == EG_OK
        && eg_record_end(ctx, &diff, &g) == EG_NOT_WRITTEN
        && reason_has(ctx, "that moves an integer plane");
    eg_record_abort(ctx);
    check(ok,
        "a reorder that moves an integer plane in a WHILE body of a DIFF "
        "recording is refused by name at the end of the recording");
    eg_plane* all[] = { px, py, po, pw, pc, pl };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i)
        eg_plane_free(ctx, all[i]);
}

/* ---- eg_reduce with a position, and ANY ---------------------------------------- */

enum { RANK_MAX_N = 1000000 };

typedef struct {
    uint8_t code, bits;
} rank_type;

static const rank_type rank_types[] = { { kDLFloat, 64 }, { kDLFloat, 32 }, { kDLInt, 32 }, { kDLUInt, 32 } };

static double rank_get(const void* data, rank_type t, int64_t i) {
    if (t.code == kDLFloat) return t.bits == 64 ? ((const double*)data)[i] : (double)((const float*)data)[i];
    return t.code == kDLInt ? (double)((const int32_t*)data)[i] : (double)((const uint32_t*)data)[i];
}

static void rank_put(void* data, rank_type t, int64_t i, double v) {
    if (t.code == kDLFloat) {
        if (t.bits == 64) ((double*)data)[i] = v;
        else ((float*)data)[i] = (float)v;
    } else if (t.code == kDLInt) {
        ((int32_t*)data)[i] = (int32_t)v;
    } else {
        ((uint32_t*)data)[i] = (uint32_t)v;
    }
}

static eg_status rank_do(eg_ctx* ctx, eg_plane* in, eg_plane* out, eg_plane* index, eg_reduce_op op) {
    struct eg_reduce_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.in = in;
    d.out = out;
    d.index = index;
    d.op = op;
    d.policy = EG_REDUCE_COMPENSATED;
    return eg_reduce(ctx, &d);
}

/* The oracle: the plain loop over the non-NaN samples, the first occurrence of the extreme; no sample: sample n and a NaN. */
static void rank_oracle(const void* data, rank_type t, int64_t n, int is_max, double* value, int64_t* sample) {
    *value = NAN_D;
    *sample = n;
    for (int64_t i = 0; i < n; ++i) {
        const double v = rank_get(data, t, i);
        if (v != v) continue;
        if (*sample == n || (is_max ? v > *value : v < *value)) {
            *value = v;
            *sample = i;
        }
    }
}

/* Fill n values of type t. 0: many ties; 1: constant; 2: the extremes repeated at both ends; 3: the extremes repeated across the
 * samples 255/256 (a slot of a leaf) and 4095/4096 (a leaf); 4: ties with a NaN in every fifth sample; 5: all NaN. */
static void rank_fill(void* data, rank_type t, int64_t n, int kind) {
    for (int64_t i = 0; i < n; ++i) {
        double v = (double)((i * 37) % 101) + 10.0;
        if (kind == 1) v = 50.0;
        if (kind == 2 || kind == 3) v = 50.0;
        if (kind == 4 && i % 5 == 0) v = NAN_D;
        if (kind == 5) v = NAN_D;
        rank_put(data, t, i, v);
    }
    if (kind == 2 && n > 0) {
        rank_put(data, t, 0, 3.0);
        rank_put(data, t, n - 1, 3.0);
        if (n > 1) rank_put(data, t, 1, 150.0);
        if (n > 2) rank_put(data, t, n - 2, 150.0);
    }
    if (kind == 3) {
        static const int64_t high[] = { 255, 256, 4095, 8191 }, low[] = { 257, 4096, 4097, 8192 };
        for (size_t k = 0; k < 4; ++k) {
            if (high[k] < n) rank_put(data, t, high[k], 150.0);
            if (low[k] < n) rank_put(data, t, low[k], 3.0);
        }
    }
}

/* One column plane of n samples of type t, folded with op: value and sample against the oracle (a NaN equals a NaN). */
static int rank_case_ok(eg_ctx* ctx, rank_type t, int64_t cols, int64_t n, int is_max, const void* data) {
    static double values[8];
    int32_t samples[8];
    struct tensor tin, tout, tidx;
    eg_plane* pin = NULL;
    tensor_init(&tin, (void*)data, cols * n, t.bits);
    tensor_as(&tin, t.code, t.bits);
    if (cols > 1) tensor_2d(&tin, cols, n);
    if (eg_plane_wrap(ctx, &tin.managed, &pin) != EG_OK) return 0;
    eg_plane* pout = wrap(ctx, &tout, values, cols, t.code, t.bits);
    eg_plane* pidx = wrap(ctx, &tidx, samples, cols, kDLInt, 32);
    if (!pout || !pidx) return 0;
    memset(values, 0, sizeof(values));
    const eg_status st = rank_do(ctx, pin, pout, pidx, is_max ? EG_REDUCE_MAX : EG_REDUCE_MIN);
    int ok = st == EG_OK;
    for (int64_t j = 0; ok && j < cols; ++j) {
        double want;
        int64_t sample;
        rank_oracle((const char*)data + j * n * (t.bits / 8), t, n, is_max, &want, &sample);
        const double got = rank_get(values, t, j);
        ok = samples[j] == sample && (want != want ? got != got : got == want);
    }
    eg_plane_free(ctx, pin);
    eg_plane_free(ctx, pout);
    eg_plane_free(ctx, pidx);
    return ok;
}

/* ---- the integer plane types int16, uint8, uint16 and uint64 ------------- */

/* The integer element types a plane gained beyond int8, int32, uint32 and
 * int64: one row per type, with the largest key range its width holds. */
static const struct int_plane_type {
    const char* name;
    uint8_t code, bits;
    int64_t reach;
} int_plane_types[] = {
    { "int16", kDLInt, 16, 32768 },
    { "uint8", kDLUInt, 8, 256 },
    { "uint16", kDLUInt, 16, 65536 },
    { "uint64", kDLUInt, 64, 70000 },
};
enum { INT_PLANE_TYPES = 4, INT_PLANE_BIG_N = 100003 };

/* Element i of a buffer of `bits`-wide integers, set to the non-negative v. */
static void int_plane_put(void* buf, int64_t i, int64_t v, uint8_t bits)
{
    switch (bits) {
    case 8:
        ((uint8_t*)buf)[i] = (uint8_t)v;
        break;
    case 16:
        ((uint16_t*)buf)[i] = (uint16_t)v;
        break;
    case 32:
        ((uint32_t*)buf)[i] = (uint32_t)v;
        break;
    default:
        ((uint64_t*)buf)[i] = (uint64_t)v;
    }
}

/* One sort of n keys in [0, bound) stored as type `t`, against the stable
 * counting order computed here from the keys: the permutation (which also
 * fixes the stability of equal keys) and the starts equal it. A key set
 * to `bound` afterwards is refused with the count of such keys. */
static int int_plane_sort_ok(eg_ctx* ctx, const struct int_plane_type* t,
    int64_t n, int64_t bound, uint64_t seed)
{
    void* keys      = calloc((size_t)n + 1, 8);
    int32_t* got    = calloc((size_t)n + 1, sizeof(int32_t));
    int32_t* want   = calloc((size_t)n + 1, sizeof(int32_t));
    uint32_t* sgot  = calloc((size_t)bound + 1, sizeof(uint32_t));
    uint32_t* swant = calloc((size_t)bound + 1, sizeof(uint32_t));
    int64_t* kv     = calloc((size_t)n + 1, sizeof(int64_t));
    uint32_t* next  = calloc((size_t)bound + 1, sizeof(uint32_t));
    uint64_t state  = seed * 6364136223846793005ull + 1442695040888963407ull;
    int ok          = keys && got && want && sgot && swant && kv && next;
    struct tensor tk, to, ts;
    eg_plane *pk = NULL, *po = NULL, *ps = NULL;
    for (int64_t i = 0; ok && i < n; ++i) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        kv[i] = (int64_t)((state >> 20) % (uint64_t)bound);
        int_plane_put(keys, i, kv[i], t->bits);
        ++swant[kv[i] + 1];
    }
    for (int64_t k = 0; ok && k < bound; ++k)
        swant[k + 1] += swant[k];
    if (ok)
        memcpy(next, swant, ((size_t)bound + 1) * sizeof(uint32_t));
    for (int64_t i = 0; ok && i < n; ++i)
        want[next[kv[i]]++] = (int32_t)i;
    if (ok) {
        pk = wrap(ctx, &tk, keys, n, t->code, t->bits);
        po = wrap(ctx, &to, got, n, kDLInt, 32);
        ps = wrap(ctx, &ts, sgot, bound + 1, kDLUInt, 32);
        ok = pk && po && ps && order_do(ctx, pk, po, ps, bound, 0) == EG_OK
            && memcmp(got, want, (size_t)n * sizeof(int32_t)) == 0
            && memcmp(sgot, swant, ((size_t)bound + 1) * sizeof(uint32_t)) == 0;
    }
    if (ok && n > 0 && bound < t->reach) {
        int_plane_put(keys, n - 1, bound, t->bits);
        ok = order_do(ctx, pk, po, ps, bound, 0) == EG_BAD_REQUEST
            && reason_has(ctx, "sort: 1 keys are outside [0, ");
    }
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, po);
    eg_plane_free(ctx, ps);
    free(keys);
    free(got);
    free(want);
    free(sgot);
    free(swant);
    free(kv);
    free(next);
    return ok;
}

static void check_integer_plane_sort(eg_ctx* ctx)
{
    static const int64_t sizes[] = { 0, 1, 1000, INT_PLANE_BIG_N };
    for (int ti = 0; ti < INT_PLANE_TYPES; ++ti) {
        const struct int_plane_type* t = &int_plane_types[ti];
        int ok                         = 1;
        for (size_t s = 0; ok && s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
            ok = int_plane_sort_ok(ctx, t, sizes[s], 200, 11 + s)
                && int_plane_sort_ok(ctx, t, sizes[s], t->reach, 21 + s);
        }
        char what[256];
        snprintf(what, sizeof(what),
            "eg_order_by_key with %s keys, bounds 200 and %lld, sizes 0, 1, "
            "1000 and %d: the order and starts equal a stable counting order "
            "computed from the keys, and a key at the bound is refused with "
            "the count",
            t->name, (long long)t->reach, INT_PLANE_BIG_N);
        check(ok, what);
    }
}

/* Write through a plane the context made, read back through a wrapped caller
 * plane by eg_copy: the bytes, and the dtype of the export, are the ones
 * written. */
static void check_integer_plane_round_trip(eg_ctx* ctx)
{
    for (int ti = 0; ti < INT_PLANE_TYPES; ++ti) {
        const struct int_plane_type* t = &int_plane_types[ti];
        enum { N = 37 };
        int64_t shape[1] = { N };
        struct eg_plane_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size                        = sizeof(d);
        d.kind                               = EG_MEM_HOST;
        d.ndim                               = 1;
        d.dtype_code                         = t->code;
        d.dtype_bits                         = t->bits;
        d.shape                              = shape;
        d.device                             = EG_DEVICE_DEFAULT;
        eg_plane* made                       = NULL;
        struct DLManagedTensorVersioned* out = NULL;
        uint64_t back[N];
        struct tensor tb;
        memset(back, 0, sizeof(back));
        int ok = eg_plane_new(ctx, &d, &made) == EG_OK && made
            && eg_plane_dlpack(ctx, made, &out) == EG_OK && out
            && out->dl_tensor.dtype.code == t->code
            && out->dl_tensor.dtype.bits == t->bits
            && out->dl_tensor.shape[0] == N;
        if (ok)
            for (int i = 0; i < N; ++i)
                int_plane_put(
                    out->dl_tensor.data, i, (int64_t)i * 3 + 1, t->bits);
        eg_plane* wrapped
            = ok ? wrap(ctx, &tb, back, N, t->code, t->bits) : NULL;
        ok = ok && wrapped && eg_copy(ctx, made, wrapped) == EG_OK;
        for (int i = 0; ok && i < N; ++i) {
            uint64_t want = 0;
            int_plane_put(&want, 0, (int64_t)i * 3 + 1, t->bits);
            ok = memcmp((char*)back + (size_t)i * (t->bits / 8), &want,
                     t->bits / 8)
                == 0;
        }
        if (out && out->deleter)
            out->deleter(out);
        eg_plane_free(ctx, made);
        eg_plane_free(ctx, wrapped);
        char what[160];
        snprintf(what, sizeof(what),
            "a plane of type %s made by the context: bytes written through its export "
            "read back through eg_copy, and the export names the dtype",
            t->name);
        check(ok, what);
    }
}

/* eg_reorder of one plane of each type by a permutation: p[j] = old
 * p[order[j]]. */
static void check_integer_plane_reorder(eg_ctx* ctx)
{
    enum { N = 1000 };
    static int32_t order[N];
    for (int i = 0; i < N; ++i)
        order[i] = (int32_t)((i * 7) % N);
    for (int ti = 0; ti < INT_PLANE_TYPES; ++ti) {
        const struct int_plane_type* t = &int_plane_types[ti];
        uint64_t data[N], old[N];
        struct tensor tp, to;
        for (int i = 0; i < N; ++i)
            int_plane_put(data, i, i % t->reach, t->bits);
        memcpy(old, data, sizeof(data));
        eg_plane* pp   = wrap(ctx, &tp, data, N, t->code, t->bits);
        eg_plane* po   = wrap(ctx, &to, order, N, kDLInt, 32);
        int ok         = pp && po && reorder_do(ctx, &pp, 1, po, 0) == EG_OK;
        const size_t w = t->bits / 8;
        for (int j = 0; ok && j < N; ++j)
            ok = memcmp(
                     (char*)data + j * w, (char*)old + (size_t)order[j] * w, w)
                == 0;
        eg_plane_free(ctx, pp);
        eg_plane_free(ctx, po);
        char what[120];
        snprintf(what, sizeof(what),
            "eg_reorder of a plane of type %s by a permutation moves each sample to the "
            "place the order names",
            t->name);
        check(ok, what);
    }
}

/* The calls that do not run an integer type refuse it by name; eg_scan runs a
 * uint64 plane, and eg_reduce runs it by MIN and MAX only. One row per call and
 * type pins which. */
static void check_integer_plane_refusals(eg_ctx* ctx)
{
    for (int ti = 0; ti < INT_PLANE_TYPES; ++ti) {
        const struct int_plane_type* t = &int_plane_types[ti];
        uint64_t out[4]                = { 0 };
        uint64_t narrow[4]             = { 0 };
        for (int i = 0; i < 4; ++i)
            int_plane_put(narrow, i, i + 1, t->bits);
        struct tensor ti_, to_, tr;
        eg_plane* pin  = wrap(ctx, &ti_, narrow, 4, t->code, t->bits);
        eg_plane* pout = wrap(ctx, &to_, out, 4, t->code, t->bits);
        eg_plane* pone = wrap(ctx, &tr, out, 1, t->code, t->bits);
        char what[160];
        int ok = pin && pout && pone
            && reduce_do(
                   ctx, pin, pone, NULL, EG_REDUCE_SUM, EG_REDUCE_FIXED, 0)
                == EG_NOT_WRITTEN
            && reason_has(ctx, t->bits == 64 ? "dtype uint64 is served by ops MIN and MAX only" : "is not one the host reduce runs");
        snprintf(what, sizeof(what),
            "eg_reduce SUM of a plane of type %s: NOT_WRITTEN naming the dtype", t->name);
        check(ok, what);
        if (t->code == kDLUInt && t->bits == 64) {
            ok = pin && pout && scan_do(ctx, pin, pout, EG_SCAN_SUM, 0) == EG_OK
                && out[0] == 1 && out[1] == 3 && out[2] == 6 && out[3] == 10;
            snprintf(what, sizeof(what), "eg_scan of a uint64 plane runs");
        } else {
            ok = pin && pout
                && scan_do(ctx, pin, pout, EG_SCAN_SUM, 0) == EG_NOT_WRITTEN
                && reason_has(
                    ctx, "is not one of int32, int64, uint32, uint64");
            snprintf(what, sizeof(what),
                "eg_scan of a plane of type %s: NOT_WRITTEN naming the dtype", t->name);
        }
        check(ok, what);
        eg_plane_free(ctx, pin);
        eg_plane_free(ctx, pout);
        eg_plane_free(ctx, pone);
    }
}

static void check_reduce_position(eg_ctx* ctx) {
    static const int64_t sizes[] = { 1, 2, 255, 256, 257, 4095, 4096, 4097, 8191, 8193, 50000, RANK_MAX_N };
    static const char* const words[] = { "many ties", "a constant plane", "the extremes repeated at both ends",
                                         "the extremes repeated across a slot and a leaf", "a NaN in every fifth sample", "all NaN" };
    static double data[RANK_MAX_N];
    for (int kind = 0; kind < 6; ++kind) {
        int ok = 1;
        for (size_t ti = 0; ti < sizeof(rank_types) / sizeof(rank_types[0]); ++ti) {
            if (kind >= 4 && rank_types[ti].code != kDLFloat) continue;
            for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
                rank_fill(data, rank_types[ti], sizes[si], kind);
                ok = ok && rank_case_ok(ctx, rank_types[ti], 1, sizes[si], 0, data) && rank_case_ok(ctx, rank_types[ti], 1, sizes[si], 1, data);
            }
        }
        char what[256];
        snprintf(what, sizeof(what),
                 "eg_reduce min and max with index over float64, float32, int32 and uint32 (the floats only for NaN) over sizes 1 to 1000000, %s: value and sample equal the plain loop (first occurrence; all NaN: sample n)",
                 words[kind]);
        check(ok, what);
    }

    /* the all-NaN value: what the reduction without a position returns there (NaN), the same as with one */
    static double nans[300];
    double plain = 0.0;
    struct tensor tn, tp;
    for (int i = 0; i < 300; ++i) nans[i] = NAN_D;
    eg_plane* pn = wrap(ctx, &tn, nans, 300, kDLFloat, 64);
    eg_plane* pp = wrap(ctx, &tp, &plain, 1, kDLFloat, 64);
    check(pn && pp && reduce_do(ctx, pn, pp, NULL, EG_REDUCE_MIN, EG_REDUCE_COMPENSATED, 0) == EG_OK && plain != plain &&
              reduce_do(ctx, pn, pp, NULL, EG_REDUCE_MAX, EG_REDUCE_COMPENSATED, 0) == EG_OK && plain != plain,
          "eg_reduce min and max without index over an all-NaN plane return NaN (the value a position leaves unchanged)");
    eg_plane_free(ctx, pn);
    eg_plane_free(ctx, pp);

    /* several columns: each its own position */
    {
        static double cols[3 * 5000];
        int ok = 1;
        for (size_t ti = 0; ti < sizeof(rank_types) / sizeof(rank_types[0]); ++ti) {
            for (int j = 0; j < 3; ++j)
                for (int i = 0; i < 5000; ++i) rank_put(cols, rank_types[ti], (int64_t)j * 5000 + i, (double)(((i + 7 * j) * 13) % 29) + 5.0);
            rank_put(cols, rank_types[ti], 5000 + 4096, 1.0);
            rank_put(cols, rank_types[ti], 5000 + 4097, 1.0);
            ok = ok && rank_case_ok(ctx, rank_types[ti], 3, 5000, 0, cols) && rank_case_ok(ctx, rank_types[ti], 3, 5000, 1, cols);
        }
        check(ok, "eg_reduce min and max with index over three columns give each column its own value and sample");
    }

    /* the same value and sample at one thread, four and the default */
    {
        double v1 = 0, v4 = 0, v0 = 0;
        int32_t l1 = -1, l4 = -1, l0 = -1;
        int ok = 1;
        struct tensor ti, tv, tl;
        for (int is_max = 0; is_max < 2; ++is_max) {
            rank_fill(data, rank_types[0], RANK_MAX_N, 0);
            eg_plane* pi = wrap(ctx, &ti, data, RANK_MAX_N, kDLFloat, 64);
            eg_plane* pv = wrap(ctx, &tv, &v1, 1, kDLFloat, 64);
            eg_plane* pl = wrap(ctx, &tl, &l1, 1, kDLInt, 32);
            const eg_reduce_op op = is_max ? EG_REDUCE_MAX : EG_REDUCE_MIN;
            eg_host_threads(ctx, 1);
            ok = ok && pi && pv && pl && rank_do(ctx, pi, pv, pl, op) == EG_OK;
            eg_plane_free(ctx, pv);
            eg_plane_free(ctx, pl);
            pv = wrap(ctx, &tv, &v4, 1, kDLFloat, 64);
            pl = wrap(ctx, &tl, &l4, 1, kDLInt, 32);
            eg_host_threads(ctx, 4);
            ok = ok && pv && pl && rank_do(ctx, pi, pv, pl, op) == EG_OK;
            eg_plane_free(ctx, pv);
            eg_plane_free(ctx, pl);
            pv = wrap(ctx, &tv, &v0, 1, kDLFloat, 64);
            pl = wrap(ctx, &tl, &l0, 1, kDLInt, 32);
            eg_host_threads(ctx, 0);
            ok = ok && pv && pl && rank_do(ctx, pi, pv, pl, op) == EG_OK && v1 == v4 && v1 == v0 && l1 == l4 && l1 == l0;
            eg_plane_free(ctx, pi);
            eg_plane_free(ctx, pv);
            eg_plane_free(ctx, pl);
        }
        check(ok, "eg_reduce min and max with index over 1000000 float64 values: the same value and sample at 1 thread, 4 threads and the default");
    }

    /* an older, shorter descriptor: it ends before index, so no position is asked for and the plane is untouched */
    {
        double xs[4] = { 5.0, 2.0, 2.0, 9.0 }, got = 0.0;
        int32_t sample = -77;
        struct tensor tx, tg, tl;
        eg_plane* px = wrap(ctx, &tx, xs, 4, kDLFloat, 64);
        eg_plane* pg = wrap(ctx, &tg, &got, 1, kDLFloat, 64);
        eg_plane* pl = wrap(ctx, &tl, &sample, 1, kDLInt, 32);
        struct eg_reduce_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = (uint32_t)offsetof(struct eg_reduce_desc, index);
        d.in = px;
        d.out = pg;
        d.index = pl;
        d.op = EG_REDUCE_MIN;
        check(px && pg && pl && eg_reduce(ctx, &d) == EG_BAD_REQUEST
                && got == 0.0 && sample == -77
                && refused_size(ctx, "eg_reduce_desc",
                    (uint32_t)offsetof(struct eg_reduce_desc, index),
                    sizeof(d)),
            "eg_reduce with a descriptor that ends before index: refused "
            "naming both sizes, nothing written");
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, pg);
        eg_plane_free(ctx, pl);
    }

    /* ANY over a bool mask, into a bool or a uint32 result; ALL into a uint32 result */
    {
        static uint8_t mask[RANK_MAX_N];
        static const int64_t any_sizes[] = { 1, 2, 4097, RANK_MAX_N };
        int ok = 1;
        for (size_t si = 0; ok && si < sizeof(any_sizes) / sizeof(any_sizes[0]); ++si) {
            const int64_t n = any_sizes[si];
            uint8_t as_bool = 7;
            uint32_t as_cell = 7, all_cell = 7;
            struct tensor tm, tb, tc, ta;
            memset(mask, 0, (size_t)n);
            eg_plane* pm = wrap(ctx, &tm, mask, n, kDLBool, 8);
            eg_plane* pb = wrap(ctx, &tb, &as_bool, 1, kDLBool, 8);
            eg_plane* pc = wrap(ctx, &tc, &as_cell, 1, kDLUInt, 32);
            eg_plane* pa = wrap(ctx, &ta, &all_cell, 1, kDLUInt, 32);
            ok = pm && pb && pc && pa && rank_do(ctx, pm, pb, NULL, EG_REDUCE_ANY) == EG_OK && as_bool == 0 &&
                 rank_do(ctx, pm, pc, NULL, EG_REDUCE_ANY) == EG_OK && as_cell == 0 &&
                 rank_do(ctx, pm, pa, NULL, EG_REDUCE_ALL) == EG_OK && all_cell == 0;
            mask[n - 1] = 1;   /* a single true at the last sample */
            ok = ok && rank_do(ctx, pm, pb, NULL, EG_REDUCE_ANY) == EG_OK && as_bool == 1 &&
                 rank_do(ctx, pm, pc, NULL, EG_REDUCE_ANY) == EG_OK && as_cell == 1 &&
                 rank_do(ctx, pm, pa, NULL, EG_REDUCE_ALL) == EG_OK && all_cell == (n == 1 ? 1u : 0u);
            memset(mask, 1, (size_t)n);
            ok = ok && rank_do(ctx, pm, pc, NULL, EG_REDUCE_ANY) == EG_OK && as_cell == 1 &&
                 rank_do(ctx, pm, pa, NULL, EG_REDUCE_ALL) == EG_OK && all_cell == 1;
            eg_plane_free(ctx, pm);
            eg_plane_free(ctx, pb);
            eg_plane_free(ctx, pc);
            eg_plane_free(ctx, pa);
        }
        check(ok, "eg_reduce ANY over a bool mask of 1 to 1000000 samples (all false, one true at the last sample, all true) equals the plain or, as a bool or a uint32 result; ALL into a uint32 result");
    }

    /* the refusals by name */
    {
        double xs[4] = { 1, 2, 3, 4 }, one = 0.0, two[2] = { 0, 0 };
        int32_t sample = 0, sample2[2] = { 0, 0 };
        float lf = 0.0f;
        uint8_t m[4] = { 0, 1, 0, 0 }, mo = 0;
        struct tensor tx, t1, t2, tl, tl2, tf, tm, tmo;
        eg_plane* px = wrap(ctx, &tx, xs, 4, kDLFloat, 64);
        eg_plane* p1 = wrap(ctx, &t1, &one, 1, kDLFloat, 64);
        eg_plane* p2 = wrap(ctx, &t2, two, 2, kDLFloat, 64);
        eg_plane* pl = wrap(ctx, &tl, &sample, 1, kDLInt, 32);
        eg_plane* pl2 = wrap(ctx, &tl2, sample2, 2, kDLInt, 32);
        eg_plane* pf = wrap(ctx, &tf, &lf, 1, kDLFloat, 32);
        eg_plane* pm = wrap(ctx, &tm, m, 4, kDLBool, 8);
        eg_plane* pmo = wrap(ctx, &tmo, &mo, 1, kDLBool, 8);
        int ok = px && p1 && p2 && pl && pl2 && pf && pm && pmo;
        ok = ok && rank_do(ctx, px, p1, pl, EG_REDUCE_SUM) == EG_BAD_REQUEST && reason_has(ctx, "index") && reason_has(ctx, "MIN or MAX");
        ok = ok && rank_do(ctx, pm, pmo, pl, EG_REDUCE_ALL) == EG_BAD_REQUEST && reason_has(ctx, "MIN or MAX");
        ok = ok && rank_do(ctx, pm, pmo, pl, EG_REDUCE_ANY) == EG_BAD_REQUEST && reason_has(ctx, "MIN or MAX");
        ok = ok && rank_do(ctx, px, p1, pf, EG_REDUCE_MIN) == EG_BAD_REQUEST && reason_has(ctx, "int32 plane");
        ok = ok && rank_do(ctx, px, p1, pl2, EG_REDUCE_MIN) == EG_BAD_REQUEST && reason_has(ctx, "index must have shape");
        ok = ok && rank_do(ctx, px, p1, p1, EG_REDUCE_MIN) == EG_BAD_REQUEST;
        ok = ok && rank_do(ctx, px, p1, NULL, EG_REDUCE_ANY) == EG_NOT_WRITTEN && reason_has(ctx, "ANY takes a bool plane");
        ok = ok && rank_do(ctx, pm, pmo, NULL, EG_REDUCE_MAX) == EG_NOT_WRITTEN && reason_has(ctx, "bool plane takes op ALL or ANY");
        ok = ok && rank_do(ctx, px, pmo, NULL, EG_REDUCE_MIN) == EG_BAD_REQUEST && reason_has(ctx, "out dtype");
        check(ok, "eg_reduce refuses an index with a sum, all or any, a float or short index, ANY over a float plane and a bool plane under a max, each by name");
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, p1);
        eg_plane_free(ctx, p2);
        eg_plane_free(ctx, pl);
        eg_plane_free(ctx, pl2);
        eg_plane_free(ctx, pf);
        eg_plane_free(ctx, pm);
        eg_plane_free(ctx, pmo);
    }

    /* recorded: a positioned minimum is one node naming index as written; a replay over a changed plane gives the new sample;
     * a conditional on a uint32 ANY cell takes its arm only while something is set */
    {
        double xs[6] = { 4, 3, 9, 3, 8, 7 }, low = 0.0, src = 11.0, out = -5.0;
        int32_t sample = -1;
        uint8_t mask[6] = { 0 };
        uint32_t found = 7;
        struct tensor tx, tv, tl, tm, tf, ts, to;
        eg_plane* px = wrap(ctx, &tx, xs, 6, kDLFloat, 64);
        eg_plane* pv = wrap(ctx, &tv, &low, 1, kDLFloat, 64);
        eg_plane* pl = wrap(ctx, &tl, &sample, 1, kDLInt, 32);
        eg_plane* pm = wrap(ctx, &tm, mask, 6, kDLBool, 8);
        eg_plane* pf = wrap(ctx, &tf, &found, 1, kDLUInt, 32);
        eg_plane* psrc = wrap(ctx, &ts, &src, 1, kDLFloat, 64);
        eg_plane* pout = wrap(ctx, &to, &out, 1, kDLFloat, 64);
        eg_graph* g = NULL;
        struct eg_graph_description d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        int ok = px && pv && pl && pm && pf && psrc && pout && eg_record_begin(ctx) == EG_OK && rank_do(ctx, px, pv, pl, EG_REDUCE_MIN) == EG_OK &&
                 eg_record_end(ctx, NULL, &g) == EG_OK && sample == -1 && eg_graph_describe(ctx, g, &d) == EG_OK && d.n_nodes == 1 &&
                 d.nodes[0].kind == EG_GNODE_REDUCE;
        int index_written = 0;
        for (int32_t k = 0; ok && k < d.nodes[0].n_planes; ++k)
            if (d.nodes[0].planes[k] == pl && d.nodes[0].access[k] == 2) index_written = 1;
        ok = ok && index_written && eg_graph_launch(ctx, g) == EG_OK && low == 3.0 && sample == 1;
        xs[5] = -1.0;   /* a changed plane */
        ok = ok && eg_graph_launch(ctx, g) == EG_OK && low == -1.0 && sample == 5;
        check(ok, "eg_reduce min with index recorded: one reduce node that writes index, a replay over a changed plane gives the new value and sample");
        eg_graph_free(ctx, g);

        struct eg_cond_desc cd;
        memset(&cd, 0, sizeof(cd));
        cd.struct_size = sizeof(cd);
        cd.kind = EG_COND_IF;
        cd.cell = pf;
        g = NULL;
        ok = eg_record_begin(ctx) == EG_OK && rank_do(ctx, pm, pf, NULL, EG_REDUCE_ANY) == EG_OK && eg_record_cond_begin(ctx, &cd) == EG_OK &&
             eg_copy(ctx, psrc, pout) == EG_OK && eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK && out == -5.0;
        ok = ok && eg_graph_launch(ctx, g) == EG_OK && found == 0 && out == -5.0;
        mask[5] = 1;
        ok = ok && eg_graph_launch(ctx, g) == EG_OK && found == 1 && out == 11.0;
        check(ok, "eg_reduce ANY into a uint32 cell recorded with a conditional on it: a replay with nothing set skips the arm, a set sample takes it");
        eg_graph_free(ctx, g);

        /* the reverse of a minimum with a position is accepted: its values are
         * in check_reverse_reduce */
        struct eg_record_end_desc diff;
        memset(&diff, 0, sizeof(diff));
        diff.struct_size = sizeof(diff);
        diff.flags = EG_RECORD_DIFF;
        g = NULL;
        ok = eg_record_begin(ctx) == EG_OK && rank_do(ctx, px, pv, pl, EG_REDUCE_MIN) == EG_OK;
        check(ok && eg_record_end(ctx, &diff, &g) == EG_OK && g != NULL,
            "eg_reduce min with index in a DIFF recording: accepted (the "
            "adjoint goes to the winner, values in the reverse rows below)");
        if (g)
            eg_graph_free(ctx, g);
        eg_plane_free(ctx, px);
        eg_plane_free(ctx, pv);
        eg_plane_free(ctx, pl);
        eg_plane_free(ctx, pm);
        eg_plane_free(ctx, pf);
        eg_plane_free(ctx, psrc);
        eg_plane_free(ctx, pout);
    }
}

/* ---- the reverse of eg_reduce min and max
 * ------------------------------------------------ */

typedef struct {
    eg_plane *x, *v, *index;
    eg_reduce_op op;
} reduce_record;

static int record_reduce(eg_ctx* ctx, void* arg)
{
    const reduce_record* r = arg;
    return rank_do(ctx, r->x, r->v, r->index, r->op) == EG_OK;
}

/* Samples with ties (eight distinct values), NaN on every seventh sample (nan 1)
 * or on all of them (nan 2); the reverse of a minimum or maximum, with the
 * position asked for or not, is the cotangent at the first winner and zero
 * elsewhere, a loop written here; a column of nothing but NaN has no winner and
 * gives zeros. */
static int reduce_reverse_case(eg_ctx* ctx, uint8_t bits, int n,
    eg_reduce_op op, int with_index, int nan, uint64_t seed)
{
    const size_t es = bits / 8;
    void* x         = malloc((size_t)n * es + 1);
    void* grad      = malloc((size_t)n * es + 1);
    void* want      = malloc((size_t)n * es + 1);
    double v[2], dy[2];
    float vf, dyf;
    int32_t sample = -1;
    struct tensor tx, tv, ti, td, tg;
    fill_small(x, (size_t)n, bits, 8, seed);
    for (int i = 0; i < n; ++i)
        if (nan == 2 || (nan == 1 && i % 7 == 3))
            real_put(x, (size_t)i, bits, (double)NAN);
    void* vbuf  = bits == 64 ? (void*)v : (void*)&vf;
    void* dybuf = bits == 64 ? (void*)dy : (void*)&dyf;
    real_put(dybuf, 0, bits, 2.5);
    memset(want, 0, (size_t)n * es);
    long win = -1;
    for (int i = 0; i < n; ++i) {
        const double xi = real_at(x, (size_t)i, bits);
        if (xi != xi)
            continue;
        if (win < 0
            || (op == EG_REDUCE_MIN ? xi < real_at(x, (size_t)win, bits)
                                    : xi > real_at(x, (size_t)win, bits)))
            win = i;
    }
    if (win >= 0)
        real_put(want, (size_t)win, bits, 2.5);
    eg_plane* px               = wrap(ctx, &tx, x, n, kDLFloat, bits);
    eg_plane* pv               = wrap(ctx, &tv, vbuf, 1, kDLFloat, bits);
    eg_plane* pi               = wrap(ctx, &ti, &sample, 1, kDLInt, 32);
    eg_plane* pd               = wrap(ctx, &td, dybuf, 1, kDLFloat, bits);
    eg_plane* pg               = wrap(ctx, &tg, grad, n, kDLFloat, bits);
    reduce_record rec          = { px, pv, with_index ? pi : NULL, op };
    eg_graph* g                = px && pv && pi && pd && pg
        ? diff_graph(ctx, record_reduce, &rec)
        : NULL;
    int ok                     = g != NULL;
    static const int threads[] = { 1, 4, 0 };
    for (size_t t = 0; ok && t < 3; ++t) {
        eg_host_threads(ctx, threads[t]);
        memset(grad, 0x55, (size_t)n * es);
        ok = reverse_do(ctx, g, &pv, &pd, 1, &px, &pg, 1) == EG_OK
            && memcmp(grad, want, (size_t)n * es) == 0;
    }
    eg_host_threads(ctx, 0);
    if (g)
        eg_graph_free(ctx, g);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, pv);
    eg_plane_free(ctx, pi);
    eg_plane_free(ctx, pd);
    eg_plane_free(ctx, pg);
    free(x);
    free(grad);
    free(want);
    return ok;
}

static void check_reverse_reduce(eg_ctx* ctx)
{
    static const int sizes[] = { 1, 2, 257, REORDER_MAX_N };
    int ok                   = 1;
    for (size_t s = 0; ok && s < 4; ++s)
        for (int bits = 32; ok && bits <= 64; bits += 32)
            for (int op = EG_REDUCE_MIN; ok && op <= EG_REDUCE_MAX; ++op)
                for (int wi = 0; ok && wi < 2; ++wi)
                    for (int nan = 0; ok && nan < 3; ++nan)
                        ok = reduce_reverse_case(ctx, (uint8_t)bits, sizes[s],
                            (eg_reduce_op)op, wi, nan, 31 + s);
    check(ok,
        "eg_reduce min and max reverse: the cotangent goes to the first winner "
        "of the column (ties to the lowest sample, a NaN never "
        "wins) and nowhere else, a column of nothing but NaN gives zeros, "
        "float32 and float64, over 1, 2, 257 and 100000 samples, with "
        "the position asked for and not, byte-identical at 1, 4 and the "
        "default threads");
}

/* ---- the reverse of a recording that sorts, reorders by the order, scans and
 * reduces ----------------------------------- */

typedef struct {
    eg_plane *keys, *order, *starts, *p, *q, *r, *keep, *kept, *count;
    int64_t bound;
} chain_record;

static int record_chain(eg_ctx* ctx, void* arg)
{
    const chain_record* c = arg;
    eg_plane* moved[1]    = { c->p };
    return order_do(ctx, c->keys, c->order, c->starts, c->bound, 0) == EG_OK
        && reorder_do(ctx, moved, 1, c->order, 0) == EG_OK
        && scan_do(ctx, c->p, c->q, EG_SCAN_SUM, 0) == EG_OK
        && rank_do(ctx, c->q, c->r, NULL, EG_REDUCE_MAX) == EG_OK
        && compact_do(ctx, c->keep, c->kept, c->count) == EG_OK;
}

/* keys -> (sort) order -> (reorder) p' = p[order] -> (scan) q = cumsum(p') ->
 * (reduce max) r = max(q), plus a compaction of a mask beside them. The seeds
 * on q and on r pull back to p by the loop composition: the one-hot of r at the
 * first sample that holds the maximum of q is added to the seed on q, the suffix
 * sums of that give p', and p[order[j]] gets p'[j]. */
static int chain_case(eg_ctx* ctx, int n, uint64_t seed)
{
    enum { BOUND = 300 };
    const int bound = BOUND;
    static int64_t key[REORDER_MAX_N];
    static int32_t keys32[REORDER_MAX_N], starts[BOUND + 1],
        order[REORDER_MAX_N], kept[REORDER_MAX_N];
    static uint8_t keep[REORDER_MAX_N];
    static double p[REORDER_MAX_N], p0[REORDER_MAX_N], q[REORDER_MAX_N],
        dq[REORDER_MAX_N], grad[REORDER_MAX_N], want[REORDER_MAX_N],
        moved[REORDER_MAX_N], bq[REORDER_MAX_N];
    double r = 0.0, dr = 1.5;
    uint32_t count = 0;
    order_keys(key, n, bound, 0, seed);
    for (int i = 0; i < n; ++i) {
        keys32[i] = (int32_t)key[i];
        keep[i]   = (uint8_t)(i % 3 == 0);
    }
    fill_small(p0, (size_t)n, 64, 64, seed + 1);
    fill_small(dq, (size_t)n, 64, 64, seed + 2);
    order_oracle(key, n, bound);
    for (int j = 0; j < n; ++j)
        moved[j] = p0[order_want[j]];
    double run = 0.0;
    long win   = -1;
    for (int j = 0; j < n; ++j) {
        run += moved[j];
        q[j] = run;
        if (win < 0 || run > q[win])
            win = j;
    }
    for (int j = 0; j < n; ++j)
        bq[j] = dq[j] + (j == win ? dr : 0.0);
    run = 0.0;
    for (int j = n; j-- > 0;) {
        run += bq[j];
        moved[j] = run; /* the adjoint of p' */
    }
    for (int j = 0; j < n; ++j)
        want[order_want[j]] = moved[j];
    struct tensor tk, to, ts, tp, tq, tr, tkeep, tkept, tcount, tdq, tdr, tg;
    eg_plane* pk     = wrap(ctx, &tk, keys32, n, kDLInt, 32);
    eg_plane* po     = wrap(ctx, &to, order, n, kDLInt, 32);
    eg_plane* ps     = wrap(ctx, &ts, starts, bound + 1, kDLInt, 32);
    eg_plane* pp     = wrap(ctx, &tp, p, n, kDLFloat, 64);
    eg_plane* pq     = wrap(ctx, &tq, q, n, kDLFloat, 64);
    eg_plane* pr     = wrap(ctx, &tr, &r, 1, kDLFloat, 64);
    eg_plane* pkeep  = wrap(ctx, &tkeep, keep, n, kDLBool, 8);
    eg_plane* pkept  = wrap(ctx, &tkept, kept, n, kDLInt, 32);
    eg_plane* pcnt   = wrap(ctx, &tcount, &count, 1, kDLUInt, 32);
    eg_plane* pdq    = wrap(ctx, &tdq, dq, n, kDLFloat, 64);
    eg_plane* pdr    = wrap(ctx, &tdr, &dr, 1, kDLFloat, 64);
    eg_plane* pg     = wrap(ctx, &tg, grad, n, kDLFloat, 64);
    chain_record rec = { pk, po, ps, pp, pq, pr, pkeep, pkept, pcnt, bound };
    int ok = pk && po && ps && pp && pq && pr && pkeep && pkept && pcnt && pdq
        && pdr && pg;
    memcpy(p, p0, (size_t)n * sizeof(double));
    eg_graph* g          = ok ? diff_graph(ctx, record_chain, &rec) : NULL;
    ok                   = g != NULL;
    eg_plane* outputs[2] = { pq, pr };
    eg_plane* seeds[2]   = { pdq, pdr };
    static const int threads[] = { 1, 4, 0 };
    for (size_t t = 0; ok && t < 3; ++t) {
        eg_host_threads(ctx, threads[t]);
        memset(grad, 0x55, (size_t)n * sizeof(double));
        ok = reverse_do(ctx, g, outputs, seeds, 2, &pp, &pg, 1) == EG_OK
            && memcmp(grad, want, (size_t)n * sizeof(double)) == 0;
    }
    eg_host_threads(ctx, 0);
    if (g)
        eg_graph_free(ctx, g);
    eg_plane* all[]
        = { pk, po, ps, pp, pq, pr, pkeep, pkept, pcnt, pdq, pdr, pg };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i)
        eg_plane_free(ctx, all[i]);
    return ok;
}

static void check_reverse_chain(eg_ctx* ctx)
{
    static const int sizes[] = { 1, 257, REORDER_MAX_N };
    int ok                   = 1;
    for (size_t s = 0; ok && s < 3; ++s)
        ok = chain_case(ctx, sizes[s], 61 + s);
    check(ok,
        "a recording that sorts by key, reorders a plane by the order, scans "
        "it, takes the maximum of the scan and compacts a mask: the "
        "gradient to the plane equals the loop composition (one-hot at the "
        "first maximum, suffix sums, the inverse permutation), "
        "byte-identical at 1, 4 and the default threads");
}

/* ---- transforms ---------------------------------------------------------- */

static void fft_move(void* dst, const void* src, size_t bytes) { memcpy(dst, src, bytes); }

#include "fft_cases.inc"

/* A context of 1 thread and one of 3 give bitwise identical outputs, for every kind, adjoints included, at both widths. */
static void check_fft_threads(void) {
    static const struct { eg_fft_kind kind; uint32_t flags; } kinds[] = {
        { EG_FFT_C2C, 0 }, { EG_FFT_C2C, EG_FFT_INVERSE | EG_FFT_ADJOINT }, { EG_FFT_R2C, 0 }, { EG_FFT_C2R, 0 },
        { EG_FFT_R2C, EG_FFT_ADJOINT }, { EG_FFT_C2R, EG_FFT_ADJOINT } };
    static const struct fft_geom geoms[] = { { 2, { 96, 40 }, 2, { 0, 1 } }, { 2, { 96, 40 }, 2, { 1, 0 } }, { 2, { 48, 36 }, 1, { 0 } } };
    eg_ctx* one = make_ctx();
    eg_ctx* three = make_ctx();
    int ok = one != NULL && three != NULL && eg_host_threads(one, 1) == EG_OK && eg_host_threads(three, 3) == EG_OK;
    for (int k = 0; ok && k < 6; ++k)
        for (int g = 0; ok && g < 3; ++g)
            for (int w = 0; ok && w < 2; ++w) {
                const struct fft_case c = fft_case_of(&geoms[g], kinds[k].kind, kinds[k].flags, EG_FFT_NORM_ORTHO, w == 0 ? 32 : 64);
                int64_t is[4], os[4];
                const size_t n_in = fft_floats(is, fft_plane(&c, 1, is)), n_out = fft_floats(os, fft_plane(&c, 0, os));
                double* in = malloc(n_in * sizeof(double));
                double* a = malloc(n_out * sizeof(double));
                double* b = malloc(n_out * sizeof(double));
                fft_fill(in, n_in, c.bits);
                ok = fft_apply(one, 0, &c, in, a) == EG_OK && fft_apply(three, 0, &c, in, b) == EG_OK && memcmp(a, b, n_out * sizeof(double)) == 0;
                free(in);
                free(a);
                free(b);
            }
    check(ok, "eg_fft_run on a context of 1 thread and one of 3 gives bitwise identical outputs (every kind and adjoint, float32 and float64)");
    eg_ctx_free(one);
    eg_ctx_free(three);
}

/* ---- SEGMENTED groups under a runner ---------------------------------------- */

static eg_status load_with(eg_ctx* ctx, const char* name, uint8_t digest_byte, eg_unit* const* deps, int32_t n_deps, eg_unit** out) {
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = name;
    memset(ref.digest, digest_byte, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = library_path;
    d.unit = &ref;
    d.deps = deps;
    d.n_deps = n_deps;
    return eg_unit_load(ctx, &d, out);
}

/* One run's planes: k, limit, mask, pos over SGN samples, wrapped and bound to slots 0, 1, 2 (and 7 when @p with_pos). */
struct seg_set {
    double k[SGN], limit[SGN], pos[SGN];
    unsigned char mask[SGN];
    struct tensor t[4];
    eg_plan* plan;
};

static void seg_inputs(struct seg_set* q, int dynamic) {
    for (int i = 0; i < SGN; ++i) {
        q->k[i] = dynamic ? DG_K0(i) : 0.0;    /* dynamic: the samples cross the class edge k = 4 one after another */
        q->limit[i] = dynamic ? 7.0 : (double)(2 + i % 9);
        q->pos[i] = -1.0;
        q->mask[i] = 0;
    }
}

static int seg_plan(eg_ctx* ctx, eg_unit* unit, struct seg_set* q, int with_pos) {
    eg_plane* pl[4] = { NULL, NULL, NULL, NULL };
    tensor_init(&q->t[0], q->k, SGN, 64);
    tensor_init(&q->t[1], q->limit, SGN, 64);
    mask_init(&q->t[2], q->mask, SGN);
    tensor_init(&q->t[3], q->pos, SGN, 64);
    eg_status s = plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, SGN, 0, NULL, NULL, &q->plan);
    for (int i = 0; i < 3 + (with_pos ? 1 : 0) && s == EG_OK; ++i) s = eg_plane_wrap(ctx, &q->t[i].managed, &pl[i]);
    const int32_t slots[4] = { 0, 1, 2, 7 };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 3 + (with_pos ? 1 : 0);
    d.plane_slots = slots;
    d.planes = pl;
    if (s == EG_OK) s = eg_bind(ctx, q->plan, &d);
    for (int i = 0; i < 4; ++i)
        if (pl[i] != NULL) eg_plane_free(ctx, pl[i]);
    return s == EG_OK;
}

static int seg_same(const struct seg_set* a, const struct seg_set* b, int with_pos) {
    return memcmp(a->k, b->k, sizeof(a->k)) == 0 && memcmp(a->mask, b->mask, sizeof(a->mask)) == 0 &&
           (!with_pos || memcmp(a->pos, b->pos, sizeof(a->pos)) == 0);
}

static int64_t seg_finished(const struct seg_set* q) { return seg_done(q->mask); }

/* The group's plan launched one step at a time by the caller, with the runner's finish rule (until every sample finished or max_steps launches). */
static int64_t seg_launch_loop(eg_ctx* ctx, struct seg_set* q, int64_t max_steps) {
    int64_t launches = 0;
    uint64_t tiles = 0;
    while (launches < max_steps && seg_finished(q) != SGN && eg_launch(ctx, q->plan, &tiles) == EG_OK) ++launches;
    return launches;
}

static eg_status seg_run(eg_ctx* ctx, struct seg_set* q, int64_t max_steps, eg_runner** out, struct eg_run_report* rep) {
    struct eg_runner_desc d = runner_desc(&q->plan, 1, max_steps);
    memset(rep, 0, sizeof(*rep));
    rep->struct_size = sizeof(*rep);
    eg_status s = eg_runner_new(ctx, &d, out);
    return s == EG_OK ? eg_run(ctx, *out, rep) : s;
}

/* The dispatch weights row is looked up once, by the class of this machine, and shown with the class key. No class row is written (a row equal to the
 * built-in one states nothing), so every machine takes the built-in row, -1; an older caller's smaller struct is filled as far as it goes. */
static void check_weight_row(eg_ctx* ctx) {
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    check(eg_ctx_info(ctx, &info) == EG_OK && info.struct_size == sizeof(info) && info.weight_vendor >= 0 && info.weight_row == -1,
          "eg_ctx_info: this machine takes the built-in weights row (-1) and states the class key it looked up");
    struct eg_ctx_info old;
    memset(&old, 0, sizeof(old));
    old.struct_size = (uint32_t)offsetof(struct eg_ctx_info, weight_vendor);
    old.weight_row = 77;
    check(eg_ctx_info(ctx, &old) == EG_BAD_REQUEST
            && old.struct_size == offsetof(struct eg_ctx_info, weight_vendor)
            && old.weight_row == 77
            && refused_size(ctx, "eg_ctx_info", old.struct_size,
                sizeof(struct eg_ctx_info)),
        "eg_ctx_info of a struct that ends before the weights members is "
        "refused naming both sizes and nothing is written");
}

/* the context states the id of its member, and a plane asked on that id is
 * made; a struct of another size is refused */
static void check_member_id(eg_ctx* ctx) {
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    info.member = 77;
    check(eg_ctx_info(ctx, &info) == EG_OK && info.member == 0 && info.device == -1,
          "eg_ctx_info: a host-only context states its one member, id 0, and no device");
    const int64_t shape[1] = { 4 };
    struct eg_plane_desc pd;
    memset(&pd, 0, sizeof(pd));
    pd.struct_size = sizeof(pd);
    pd.kind = EG_MEM_HOST;
    pd.ndim = 1;
    pd.dtype_code = kDLFloat;
    pd.dtype_bits = 64;
    pd.shape = shape;
    pd.device = info.member;
    eg_plane* made = NULL;
    check(eg_plane_new(ctx, &pd, &made) == EG_OK && made != NULL, "eg_plane_new: a plane asked on the member id the context states is made");
    eg_plane_free(ctx, made);
    struct eg_ctx_info old;
    memset(&old, 0, sizeof(old));
    old.struct_size = (uint32_t)offsetof(struct eg_ctx_info, member);
    old.member = 77;
    check(eg_ctx_info(ctx, &old) == EG_BAD_REQUEST
            && old.struct_size == offsetof(struct eg_ctx_info, member)
            && old.member == 77
            && refused_size(ctx, "eg_ctx_info", old.struct_size,
                sizeof(struct eg_ctx_info)),
        "eg_ctx_info of a struct that ends before the member id is refused "
        "naming both sizes and nothing is written");
}

/* ---- SEGMENTED state: a drifted sort, the class a group ran by, and the cut across threads ---------------------------- */

/* Load the SEGMENTED group's branch unit of @p ctx with its members in deps: the static group "sg" (classify unit) or the dynamic "dg" (sweep unit). */
static eg_unit* seg_group(eg_ctx* ctx, int dynamic) {
    eg_unit *first = NULL, *second = NULL, *top = NULL;
    const int ok = dynamic ? load(ctx, "dg__k1", 0xE6, &first) == EG_OK && load(ctx, "dg__sweep", 0xE7, &second) == EG_OK
                           : load(ctx, "sg__k1", 0xE3, &first) == EG_OK && load(ctx, "sg__cls", 0xE1, &second) == EG_OK;
    eg_unit* deps[2] = { first, second };
    if (!ok || load_with(ctx, dynamic ? "dg__k0" : "sg__k0", dynamic ? 0xE5 : 0xE2, deps, 2, &top) != EG_OK) return NULL;
    return top;
}

/* The caller changes the samples between two launches, so the group's kept sort no longer matches them: the next launch must detect it and the step complete
 * as the fused unit's, which has no sort: k and the finished marks stay bitwise equal launch by launch. The static group drifts through the key its classify
 * unit reads (limit), the dynamic one through the state its class is read from (k). */
static void check_segmented_drift(eg_ctx* ctx) {
    for (int dynamic = 0; dynamic < 2; ++dynamic) {
        eg_unit* group = seg_group(ctx, dynamic);
        eg_unit* fused = NULL;
        check(group != NULL && load(ctx, dynamic ? "dgf" : "sgf", dynamic ? 0xE8 : 0xE4, &fused) == EG_OK,
              dynamic ? "eg_unit_load of the dynamic group and its fused unit for the drift rows" : "eg_unit_load of the static group and its fused unit for the drift rows");
        if (group == NULL || fused == NULL) return;
        static struct seg_set a, f;
        seg_inputs(&a, dynamic), seg_inputs(&f, dynamic);
        int ok = seg_plan(ctx, group, &a, dynamic) && seg_plan(ctx, fused, &f, 0);
        uint64_t tiles = 0;
        int same = ok, launches = 0;
        for (; ok && launches < 400 && !(seg_finished(&a) == SGN && seg_finished(&f) == SGN); ++launches) {
            ok = eg_launch(ctx, a.plan, &tiles) == EG_OK && eg_launch(ctx, f.plan, &tiles) == EG_OK;
            same = same && ok && seg_same(&a, &f, 0);
            if (launches == 1) {    /* after the second launch: a third of the live samples change class */
                for (int i = 0; i < SGN; i += 3) {
                    if (a.mask[i] || f.mask[i]) continue;
                    if (dynamic) a.k[i] += 2.0, f.k[i] += 2.0;
                    else a.limit[i] = f.limit[i] = (double)(2 + (i * 5) % 9);
                }
            }
        }
        check(same && launches < 400 && seg_finished(&a) == SGN,
              dynamic ? "dynamic group: samples whose class changed between launches (a stale sort) are caught, every step equals the fused unit's bitwise to the end"
                      : "static group: samples whose class key changed between launches (a stale sort) are caught, every step equals the fused unit's bitwise to the end");
        eg_plan_free(ctx, a.plan), eg_plan_free(ctx, f.plan);
        eg_unit_free(ctx, fused);
    }
}

/* One launch of a fresh group from the fixture inputs: each sample's k moved by exactly the step of the class the group ran it by, once. The classes are
 * door-internal (no call reads them), so this pins them through their effect: the static group's classify unit sends limit >= 6 to the branch that steps
 * 2 and the others to the one that steps 1 (it writes no class plane for a caller); the dynamic group's class is k >= 4, stepping 0.125 (class + 1), and
 * its branches record the sample's slot in pos, so every sample was visited. */
static int one_launch_visits(eg_ctx* ctx, int dynamic, struct seg_set* q, eg_unit* group) {
    seg_inputs(q, dynamic);
    uint64_t tiles = 0;
    int ok = seg_plan(ctx, group, q, dynamic) && eg_launch(ctx, q->plan, &tiles) == EG_OK;
    for (int i = 0; ok && i < SGN; ++i) {
        const double step = dynamic ? 0.125 * ((DG_K0(i) >= 4.0 ? 1 : 0) + 1) : (q->limit[i] >= 6.0 ? 2.0 : 1.0);
        ok = q->k[i] == (dynamic ? DG_K0(i) : 0.0) + step && (!dynamic || q->pos[i] == (double)i);
    }
    return ok;
}

/* Each segmented group on contexts of 1, 4 and 7 threads: one launch visits every sample once, and the run to the end equals the 1-thread run bitwise. */
static void check_segmented_threads(void) {
    for (int dynamic = 0; dynamic < 2; ++dynamic) {
        static struct seg_set one, run;
        int visits = 1, same = 1;
        for (int ti = 0; ti < 3; ++ti) {
            const int threads[3] = { 1, 4, 7 };
            eg_ctx* ctx = make_ctx();
            eg_host_threads(ctx, threads[ti]);
            eg_unit* group = seg_group(ctx, dynamic);
            if (group == NULL) { visits = same = 0; eg_ctx_free(ctx); continue; }
            visits = visits && one_launch_visits(ctx, dynamic, &run, group);
            eg_plan_free(ctx, run.plan);
            seg_inputs(&run, dynamic);
            eg_runner* r = NULL;
            struct eg_run_report rep;
            same = same && seg_plan(ctx, group, &run, dynamic) && seg_run(ctx, &run, 1000, &r, &rep) == EG_OK && seg_finished(&run) == SGN;
            if (ti == 0) one = run;
            else same = same && seg_same(&run, &one, dynamic);
            eg_runner_free(ctx, r);
            eg_plan_free(ctx, run.plan);
            eg_ctx_free(ctx);
        }
        check(visits, dynamic ? "dynamic group on 1, 4 and 7 threads: one launch moves every sample by its class's step once and records its slot in pos"
                              : "static group on 1, 4 and 7 threads: one launch moves every sample by its class's step exactly once");
        check(same, dynamic ? "dynamic group run to the end on 1, 4 and 7 threads: planes bitwise equal to the 1-thread run"
                            : "static group run to the end on 1, 4 and 7 threads: planes bitwise equal to the 1-thread run");
    }
}

/* A plan of the two-mask group @p tag ("sgr" reads both masks, "sgm" marks skip, "sgv" reads mask as a value) over the first @p n of the caller's planes; NULL: not made. The
 * plan reads the tensors @p t, which outlive it. */
static eg_plan* two_mask_plan(eg_ctx* ctx, const char* tag, uint8_t digest, struct tensor t[4], double* k, double* limit, unsigned char* mask, unsigned char* skip, int64_t n) {
    char k0[16], k1[16];
    snprintf(k0, sizeof(k0), "%s__k0", tag), snprintf(k1, sizeof(k1), "%s__k1", tag);
    eg_unit *deps[2] = { NULL, NULL }, *top = NULL;
    if (load(ctx, k1, (uint8_t)(digest + 1), &deps[0]) != EG_OK || load(ctx, "sg__cls", 0xE1, &deps[1]) != EG_OK ||
        load_with(ctx, k0, digest, deps, 2, &top) != EG_OK) return NULL;
    tensor_init(&t[0], k, n, 64), tensor_init(&t[1], limit, n, 64);
    mask_init(&t[2], mask, n), mask_init(&t[3], skip, n);
    eg_plan* p = NULL;
    eg_plane* pl[4] = { NULL, NULL, NULL, NULL };
    eg_status s = plan(ctx, top, EG_STRUCTURE_HOST_TEAM, n, 0, NULL, NULL, &p);
    for (int i = 0; i < 4 && s == EG_OK; ++i) s = eg_plane_wrap(ctx, &t[i].managed, &pl[i]);
    const int32_t slots[4] = { 0, 1, 2, 3 };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 4;
    d.plane_slots = slots;
    d.planes = pl;
    if (s == EG_OK) s = eg_bind(ctx, p, &d);
    for (int i = 0; i < 4; ++i)
        if (pl[i] != NULL) eg_plane_free(ctx, pl[i]);
    return s == EG_OK ? p : NULL;
}

/* A SEGMENTED group's masks: every one is read in the order of the sort, and only one a unit of the group marks is written back. */
static void check_segmented_masks(void) {
    static double k[3][SGN], limit[SGN];
    static unsigned char mask[SGN], skip[SGN], other[SGN];
    static struct tensor ta[4], tb[4];
    for (int i = 0; i < SGN; ++i) limit[i] = (double)(2 + (i * 7) % 9), mask[i] = i % 5 == 1, skip[i] = i % 4 == 2, other[i] = 0;
    eg_ctx* ctx = make_ctx();
    for (int finishing = 0; finishing < 2; ++finishing) {
        unsigned char marked[SGN];
        memcpy(marked, skip, sizeof(marked));
        memset(k[0], 0, sizeof(k[0]));
        eg_plan* p = two_mask_plan(ctx, finishing ? "sgm" : "sgr", finishing ? 0x33 : 0x31, ta, k[0], limit, mask, marked, SGN);
        int ok = p != NULL && eg_launch(ctx, p, NULL) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK;
        for (int i = 0; ok && i < SGN; ++i) {
            const double step = limit[i] >= 6.0 ? 2.0 : 1.0;
            const int left = mask[i] || skip[i], reaches = finishing && 2.0 * step >= limit[i];
            ok = k[0][i] == (left ? 0.0 : 2.0 * step) && marked[i] == (skip[i] || (!left && reaches));
        }
        check(ok, finishing ? "a segmented group of two masks that marks the second: samples set in either are left alone, and the marks are its own samples'"
                            : "a segmented group of two masks it only reads: samples set in either are left alone, and both masks keep their bytes");
        if (p) eg_plan_free(ctx, p);
    }

    {
        unsigned char kept[SGN];
        memcpy(kept, skip, sizeof(kept));
        memset(k[0], 0, sizeof(k[0]));
        eg_plan* p = two_mask_plan(ctx, "sgv", 0x35, ta, k[0], limit, mask, kept, SGN);
        int ok = p != NULL && eg_launch(ctx, p, NULL) == EG_OK;
        for (int i = 0; ok && i < SGN; ++i) ok = k[0][i] == (skip[i] ? 0.0 : (limit[i] >= 6.0 ? 2.0 : 1.0) + (mask[i] ? 0.5 : 0.0));
        check(ok, "a segmented group whose units read a mask as a value launches the samples set in it");
        if (p) eg_plan_free(ctx, p);
    }

    /* forks: the launches write planes of their own and share masks */
    struct { const char *a, *b; int share_mask, share_skip, races; const char* what; } forks[] = {
        { "sgr", "sgr", 1, 1, 0, "two segmented groups that only read the masks they share, in two branches of a fork: accepted" },
        { "sgm", "sgr", 1, 0, 0, "a segmented group that marks one mask beside a reader of its other mask alone: accepted" },
        { "sgm", "sgr", 0, 1, 1, "a segmented group that marks a mask beside a reader of it: refused as a race over slot 'skip'" },
        { "sgr", "sgm", 0, 1, 1, "a reader of a mask beside a segmented group that marks it: refused as a race over slot 'skip'" },
    };
    static unsigned char mask2[SGN], skip2[SGN];
    for (size_t f = 0; f < sizeof(forks) / sizeof(forks[0]); ++f) {
        eg_plan* a = two_mask_plan(ctx, forks[f].a, forks[f].a[2] == 'm' ? 0x33 : 0x31, ta, k[1], limit, mask, other, SGN);
        eg_plan* b = two_mask_plan(ctx, forks[f].b, forks[f].b[2] == 'm' ? 0x33 : 0x31, tb, k[2], limit, forks[f].share_mask ? mask : mask2,
                                   forks[f].share_skip ? other : skip2, SGN);
        int ok = a && b && eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_launch(ctx, a, NULL) == EG_OK &&
                 eg_record_fork_branch(ctx) == EG_OK && eg_launch(ctx, b, NULL) == EG_OK;
        const eg_status s = ok ? eg_record_fork_end(ctx) : EG_BAD_REQUEST;
        ok = ok && (forks[f].races ? s == EG_BAD_REQUEST && reason_has(ctx, "slot 'skip' of different branches") : s == EG_OK);
        (void)eg_record_abort(ctx);
        check(ok, forks[f].what);
        if (a) eg_plan_free(ctx, a);
        if (b) eg_plan_free(ctx, b);
    }
    eg_ctx_free(ctx);

    /* A write of an unchanged byte leaves no trace in the values, so the masks stand on pages that cannot be written: a child process launches over them. */
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        const size_t page = (size_t)sysconf(_SC_PAGESIZE);
        unsigned char* fixed = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (fixed == MAP_FAILED) _exit(2);
        fixed[1] = fixed[page + 2] = 1;
        eg_ctx* own = make_ctx();
        eg_host_threads(own, 1);
        memset(k[0], 0, sizeof(k[0]));
        eg_plan* p = two_mask_plan(own, "sgr", 0x31, ta, k[0], limit, fixed, fixed + page, SGN);
        if (p == NULL || mprotect(fixed, 2 * page, PROT_READ) != 0) _exit(3);
        _exit(eg_launch(own, p, NULL) == EG_OK && k[0][0] != 0.0 && k[0][1] == 0.0 && k[0][2] == 0.0 ? 0 : 4);
    }
    int status = -1;
    waitpid(pid, &status, 0);
    check(pid > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "a segmented launch whose group marks no mask writes none: it runs over masks in read-only memory");
}

/* ---- a recorded graph over a SEGMENTED group and over cells
 * ----------------------------------------------------------------------------------------------
 */

/* A graph ended with EG_RECORD_DIFF takes a launch of a SEGMENTED group and of
 * a unit with cells: its replay stores what the direct launch of the same plan
 * stores, bit for bit, and a second replay over changed samples again equals a
 * second direct launch. */
static void check_recorded_segmented_and_cells(void)
{
    struct eg_record_end_desc diff;
    memset(&diff, 0, sizeof(diff));
    diff.struct_size = sizeof(diff);
    diff.flags       = EG_RECORD_DIFF;
    eg_ctx* ctx      = make_ctx();
    {
        static struct seg_set direct, recorded;
        eg_unit* group = seg_group(ctx, 0);
        eg_graph* g    = NULL;
        seg_inputs(&direct, 0);
        seg_inputs(&recorded, 0);
        int ok = group != NULL && seg_plan(ctx, group, &direct, 0)
            && seg_plan(ctx, group, &recorded, 0);
        ok = ok && eg_launch(ctx, direct.plan, NULL) == EG_OK
            && eg_record_begin(ctx) == EG_OK
            && eg_launch(ctx, recorded.plan, NULL) == EG_OK
            && eg_record_end(ctx, &diff, &g) == EG_OK && g != NULL;
        ok = ok && eg_graph_launch(ctx, g) == EG_OK
            && seg_same(&direct, &recorded, 0) && direct.k[0] != 0.0;
        ok = ok && eg_launch(ctx, direct.plan, NULL) == EG_OK
            && eg_graph_launch(ctx, g) == EG_OK
            && seg_same(&direct, &recorded, 0);
        check(ok,
            "a SEGMENTED group launched inside an EG_RECORD_DIFF recording: "
            "the record is accepted and each replay equals the direct launch "
            "bitwise");
        if (g)
            eg_graph_free(ctx, g);
        if (direct.plan)
            eg_plan_free(ctx, direct.plan);
        if (recorded.plan)
            eg_plan_free(ctx, recorded.plan);
    }
    {
        static double x[10], tot[2],
            mx[2]; /* [0]: the direct launch, [1]: the replay */
        eg_unit* cells = NULL;
        struct tensor tx, tt[2], tm[2];
        eg_plane *px    = wrap(ctx, &tx, x, 10, kDLFloat, 64),
                 *pt[2] = { NULL, NULL }, *pm[2] = { NULL, NULL };
        eg_plan* p[2]          = { NULL, NULL };
        const int32_t slots[3] = { 2, 0, 1 };
        int ok = px != NULL && load(ctx, "cells", 0x67, &cells) == EG_OK;
        for (int i = 0; i < 2 && ok; ++i) {
            pt[i]               = wrap(ctx, &tt[i], &tot[i], 1, kDLFloat, 64);
            pm[i]               = wrap(ctx, &tm[i], &mx[i], 1, kDLFloat, 64);
            eg_plane* planes[3] = { px, pt[i], pm[i] };
            struct eg_bind_desc bd;
            memset(&bd, 0, sizeof(bd));
            bd.struct_size = sizeof(bd);
            bd.n_planes    = 3;
            bd.plane_slots = slots;
            bd.planes      = planes;
            ok             = pt[i] && pm[i]
                && plan(ctx, cells, EG_STRUCTURE_HOST_TEAM, 10, 0, NULL, NULL,
                       &p[i])
                    == EG_OK
                && eg_bind(ctx, p[i], &bd) == EG_OK;
        }
        eg_graph* g = NULL;
        for (int i = 0; i < 10; ++i)
            x[i] = (double)(i + 1);
        tot[0] = tot[1] = mx[0] = mx[1] = -1.0;
        ok = ok && eg_launch(ctx, p[0], NULL) == EG_OK
            && eg_record_begin(ctx) == EG_OK
            && eg_launch(ctx, p[1], NULL) == EG_OK
            && eg_record_end(ctx, &diff, &g) == EG_OK && g != NULL;
        ok = ok && eg_graph_launch(ctx, g) == EG_OK
            && memcmp(&tot[0], &tot[1], sizeof(double)) == 0
            && memcmp(&mx[0], &mx[1], sizeof(double)) == 0 && tot[1] == 1.0
            && mx[1] == 10.0;
        for (int i = 0; i < 10; ++i)
            x[i] = (double)(2 * i + 2);
        ok = ok && eg_launch(ctx, p[0], NULL) == EG_OK
            && eg_graph_launch(ctx, g) == EG_OK
            && memcmp(&tot[0], &tot[1], sizeof(double)) == 0
            && memcmp(&mx[0], &mx[1], sizeof(double)) == 0 && tot[1] == 2.0
            && mx[1] == 20.0;
        check(ok,
            "a unit with cells launched inside an EG_RECORD_DIFF recording: "
            "the record is accepted and each replay folds the cells as the "
            "direct launch does, bitwise");
        if (g)
            eg_graph_free(ctx, g);
        for (int i = 0; i < 2; ++i) {
            if (p[i])
                eg_plan_free(ctx, p[i]);
            if (pt[i])
                eg_plane_free(ctx, pt[i]);
            if (pm[i])
                eg_plane_free(ctx, pm[i]);
        }
        if (px)
            eg_plane_free(ctx, px);
    }
    eg_ctx_free(ctx);
}

/* ---- an AUTO group that names its segmented set ---------------------------- */

/* The planes of one run of the "sga" group: k, limit, mask and how (the path each step took: 1 segmented, 1000 fused) over SGN samples, wrapped and bound to
 * slots 0, 1, 2 and 5 (both the AUTO units and the branch units hold them there). */
struct auto_set {
    double k[SGN], limit[SGN], how[SGN];
    unsigned char mask[SGN];
    struct tensor t[4];
    eg_plan* plan;
};

static void auto_inputs(struct auto_set* q, int n1, int l1) { auto_fill(q->k, q->limit, q->how, q->mask, n1, l1); }

static int auto_plan(eg_ctx* ctx, eg_unit* unit, struct auto_set* q, int with_how) {
    eg_plane* pl[4] = { NULL, NULL, NULL, NULL };
    tensor_init(&q->t[0], q->k, SGN, 64);
    tensor_init(&q->t[1], q->limit, SGN, 64);
    mask_init(&q->t[2], q->mask, SGN);
    tensor_init(&q->t[3], q->how, SGN, 64);
    eg_status s = plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, SGN, 0, NULL, NULL, &q->plan);
    for (int i = 0; i < 3 + with_how && s == EG_OK; ++i) s = eg_plane_wrap(ctx, &q->t[i].managed, &pl[i]);
    const int32_t slots[4] = { 0, 1, 2, 5 };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 3 + with_how;
    d.plane_slots = slots;
    d.planes = pl;
    if (s == EG_OK) s = eg_bind(ctx, q->plan, &d);
    for (int i = 0; i < 4; ++i)
        if (pl[i] != NULL) eg_plane_free(ctx, pl[i]);
    return s == EG_OK;
}

/* The samples of class 0 and of class 1 still live after @p steps steps of the
 * group auto_fill makes: class 0 sample i finishes after its limit, a class 1
 * sample after half of its limit rounded up (auto_how). The oracle for the mix
 * at a look, counted from the limits and not from the door. */
static void auto_live_after(int n1, int l1, int steps, long long live[2])
{
    double limit[SGN], k[SGN], how[SGN];
    unsigned char mask[SGN];
    auto_fill(k, limit, how, mask, n1, l1);
    live[0] = live[1] = 0;
    for (int i = 0; i < SGN; ++i)
        live[i < SGN - n1 ? 0 : 1]
            += (i < SGN - n1 ? (int)limit[i] : ((int)limit[i] + 1) / 2) > steps;
}

/* A group with an unpriced branch is never looked at: the runner runs the fused
 * unit, makes no segmented plan and no sort, and the report says unpriced. The
 * same counts with the loop stated at its maximum ("sga_heavy": the heavy
 * branch priced at its trips) are looked at on the same inputs. */
static void check_auto_unpriced(eg_ctx* ctx)
{
    eg_unit *cls = NULL, *k1 = NULL, *k0 = NULL, *unpriced = NULL,
            *stated = NULL, *fused = NULL;
    check(load(ctx, "sga__cls", 0xC1, &cls) == EG_OK
            && load(ctx, "sga__k1", 0xC3, &k1) == EG_OK
            && load(ctx, "sgf", 0xE4, &fused) == EG_OK,
        "eg_unit_load of the group's classify and second branch units and the "
        "fused unit");
    eg_unit* sdeps[2] = { k1, cls };
    check(cls && k1 && load_with(ctx, "sga__k0", 0xC2, sdeps, 2, &k0) == EG_OK,
        "eg_unit_load of the first branch unit with the group's units in deps");
    eg_unit* adeps[3] = { k0, k1, cls };
    check(
        k0 && load_with(ctx, "sga_unpriced", 0xC8, adeps, 3, &unpriced) == EG_OK
            && load_with(ctx, "sga_heavy", 0xC7, adeps, 3, &stated) == EG_OK,
        "eg_unit_load of the AUTO unit with an unpriced branch and of the same "
        "group with its loop stated");
    if (unpriced == NULL || stated == NULL)
        return;
    /* the runs of test/auto_decisions.txt where the priced group splits at step
     * 0 and stays split to the end: "heavy 20 20 4 4 4" and the two beside it
     */
    const int rows[3][3] = { { 20, 20, 4 }, { 20, 20, 64 }, { 2, 20, 64 } };
    int unpriced_ok = 0, values_ok = 0, stated_ok = 0;
    for (int i = 0; i < 3; ++i) {
        const int n1 = rows[i][0], l1 = rows[i][1], max_steps = rows[i][2];
        static struct auto_set q, ref, sq;
        auto_inputs(&q, n1, l1), auto_inputs(&ref, n1, l1),
            auto_inputs(&sq, n1, l1);
        eg_runner *r = NULL, *rf = NULL, *rs = NULL;
        struct eg_run_report rep, rep_ref, rep_stated;
        memset(&rep, 0, sizeof(rep)), memset(&rep_ref, 0, sizeof(rep_ref)),
            memset(&rep_stated, 0, sizeof(rep_stated));
        rep.struct_size = rep_ref.struct_size = rep_stated.struct_size
            = sizeof(rep);
        int ok = auto_plan(ctx, unpriced, &q, 1)
            && auto_plan(ctx, fused, &ref, 0) && auto_plan(ctx, stated, &sq, 1);
        struct eg_runner_desc d  = runner_desc(&q.plan, 1, max_steps),
                              dr = runner_desc(&ref.plan, 1, max_steps),
                              ds = runner_desc(&sq.plan, 1, max_steps);
        ok                       = ok && eg_runner_new(ctx, &d, &r) == EG_OK
            && eg_run(ctx, r, &rep) == EG_OK
            && eg_runner_new(ctx, &dr, &rf) == EG_OK
            && eg_run(ctx, rf, &rep_ref) == EG_OK
            && eg_runner_new(ctx, &ds, &rs) == EG_OK
            && eg_run(ctx, rs, &rep_stated) == EG_OK;
        /* the unpriced run is the fused run: the same planes bitwise (how holds
         * 1000 a fused step, 1 a segmented one), launches and steps */
        int same = ok && memcmp(q.k, ref.k, sizeof(q.k)) == 0
            && memcmp(q.mask, ref.mask, sizeof(q.mask)) == 0
            && rep.launches == rep_ref.launches && rep.steps == rep_ref.steps
            && rep.finished == rep_ref.finished && rep.mapped == rep_ref.mapped;
        for (int s = 0; same && s < SGN; ++s)
            same = q.how[s] == auto_how(q.limit, s, n1, 0, (int)rep.steps);
        values_ok += same;
        long long mix_sum = 0;
        for (int j = 0; j < EG_DISPATCH_MAX_BRANCHES; ++j)
            mix_sum += rep.dispatch_mix[j];
        unpriced_ok += ok && (rep.flags & EG_REPORT_DISPATCH) != 0
            && rep.dispatch_policy == EG_DISPATCH_POLICY_UNPRICED
            && rep.dispatch_gain == 0.0 && rep.dispatch_entries == 0
            && rep.dispatch_leaves == 0 && rep.class_sorts == 0 && mix_sum == 0;
        /* the priced group on the same inputs: looked at, split at step 0, one
         * sort per segmented launch */
        stated_ok += ok && (rep_stated.flags & EG_REPORT_DISPATCH) != 0
            && rep_stated.dispatch_policy == EG_DISPATCH_POLICY_SEGMENTED
            && rep_stated.dispatch_entries == 1 && rep_stated.class_sorts > 0
            && rep_stated.dispatch_gain >= 1.15;
        eg_runner_free(ctx, r), eg_runner_free(ctx, rf),
            eg_runner_free(ctx, rs);
        eg_plan_free(ctx, q.plan), eg_plan_free(ctx, ref.plan),
            eg_plan_free(ctx, sq.plan);
    }
    check(unpriced_ok == 3,
        "an AUTO group with an unpriced branch reports the policy unpriced "
        "with gain, mix, entries, leaves and class sorts all 0");
    check(values_ok == 3,
        "an AUTO group with an unpriced branch runs the fused path: its "
        "planes, launches and steps equal the plain fused unit's bitwise");
    check(stated_ok == 3,
        "the same group with the loop stated at its maximum is priced: looked "
        "at, entered at step 0, sorted, its gain at or above the entry gain");
    eg_unit_free(ctx, unpriced), eg_unit_free(ctx, stated),
        eg_unit_free(ctx, fused), eg_unit_free(ctx, k0), eg_unit_free(ctx, k1),
        eg_unit_free(ctx, cls);
}

/* Loads the "sga" group (classify, both branches, the AUTO unit "sga_heavy") into @p units: [0] classify, [1] branch 1, [2] branch 0, [3] AUTO. */
static int load_auto_group(eg_ctx* ctx, eg_unit* units[4]) {
    memset(units, 0, 4 * sizeof(units[0]));
    if (load(ctx, "sga__cls", 0xC1, &units[0]) != EG_OK || load(ctx, "sga__k1", 0xC3, &units[1]) != EG_OK) return 0;
    eg_unit* sdeps[2] = { units[1], units[0] };
    if (load_with(ctx, "sga__k0", 0xC2, sdeps, 2, &units[2]) != EG_OK) return 0;
    eg_unit* adeps[3] = { units[2], units[1], units[0] };
    return load_with(ctx, "sga_heavy", 0xC7, adeps, 3, &units[3]) == EG_OK;
}

/* A runner made after the caller freed its handles to every unit of an AUTO group (the AUTO unit, its segmented set's branch units and
 * classify unit) attaches its look, whose segmented plan the runner holds, and runs equal to the run with the handles kept; a plan of the
 * caller on a freed unit is still refused by name. "heavy 20 20 4" of test/auto_decisions.txt splits at step 0, so the segmented plan runs. */
static void check_auto_look_after_caller_free(eg_ctx* ctx) {
    static struct auto_set kept, freed;
    eg_unit *kept_units[4], *freed_units[4];
    eg_runner *r_kept = NULL, *r_freed = NULL;
    struct eg_run_report rep_kept, rep_freed;
    memset(&rep_kept, 0, sizeof(rep_kept)), memset(&rep_freed, 0, sizeof(rep_freed));
    rep_kept.struct_size = rep_freed.struct_size = sizeof(rep_kept);
    auto_inputs(&kept, 20, 20), auto_inputs(&freed, 20, 20);
    int ok = load_auto_group(ctx, kept_units) && load_auto_group(ctx, freed_units) && auto_plan(ctx, kept_units[3], &kept, 1) &&
             auto_plan(ctx, freed_units[3], &freed, 1);
    for (int i = 0; i < 4; ++i)    /* the caller lets go of every unit; the plan holds the AUTO unit, which holds its segmented set */
        if (freed_units[i] != NULL) ok = ok && eg_unit_free(ctx, freed_units[i]) == EG_OK;
    struct eg_runner_desc dk = runner_desc(&kept.plan, 1, 4), df = runner_desc(&freed.plan, 1, 4);
    ok = ok && eg_runner_new(ctx, &dk, &r_kept) == EG_OK && eg_run(ctx, r_kept, &rep_kept) == EG_OK;
    const eg_status made = ok ? eg_runner_new(ctx, &df, &r_freed) : EG_BAD_REQUEST;
    if (made != EG_OK) {
        char buf[512];
        size_t len = 0;
        if (eg_error(ctx, buf, sizeof(buf), &len) == EG_OK) printf("      runner_new: %s\n", buf);
    }
    ok = ok && made == EG_OK && eg_run(ctx, r_freed, &rep_freed) == EG_OK;
    ok = ok && memcmp(kept.k, freed.k, sizeof(kept.k)) == 0 && memcmp(kept.how, freed.how, sizeof(kept.how)) == 0 &&
         memcmp(kept.mask, freed.mask, sizeof(kept.mask)) == 0 && rep_freed.launches == rep_kept.launches &&
         rep_freed.class_sorts == rep_kept.class_sorts && rep_kept.class_sorts > 0 && rep_freed.dispatch_policy == rep_kept.dispatch_policy;
    check(ok, "AUTO look: a runner made after the caller freed every unit of the group attaches its segmented plan and runs equal to the run "
              "with the handles kept, bitwise");
    eg_plan* own = NULL;
    check(freed_units[2] != NULL && plan(ctx, freed_units[2], EG_STRUCTURE_HOST_TEAM, SGN, 0, NULL, NULL, &own) == EG_BAD_REQUEST && own == NULL &&
              reason_has(ctx, "freed by the caller"),
          "AUTO look: the caller's own plan of a branch unit it freed is refused BAD_REQUEST by name while the runner holds it");
    eg_runner_free(ctx, r_freed), eg_runner_free(ctx, r_kept);
    eg_plan_free(ctx, freed.plan), eg_plan_free(ctx, kept.plan);
    for (int i = 0; i < 4; ++i)
        if (kept_units[i] != NULL) eg_unit_free(ctx, kept_units[i]);
}

static void check_auto_look(eg_ctx* ctx) {
    eg_unit *cls = NULL, *k1 = NULL, *k0 = NULL, *auto_unit[4] = { NULL, NULL, NULL, NULL }, *fused = NULL;
    const char* names[4] = { "sga_rare", "sga_even", "sga_scalar", "sga_heavy" };
    check(load(ctx, "sga__cls", 0xC1, &cls) == EG_OK && load(ctx, "sga__k1", 0xC3, &k1) == EG_OK && load(ctx, "sgf", 0xE4, &fused) == EG_OK,
          "eg_unit_load of the AUTO group's classify and second branch units");
    eg_unit* sdeps[2] = { k1, cls };
    check(cls && k1 && load_with(ctx, "sga__k0", 0xC2, sdeps, 2, &k0) == EG_OK, "eg_unit_load of its first branch unit with the group's units in deps");
    eg_unit* adeps[3] = { k0, k1, cls };
    for (int u = 0; u < 4 && k0 != NULL; ++u)
        check(load_with(ctx, names[u], (uint8_t)(0xC4 + u), adeps, 3, &auto_unit[u]) == EG_OK, "eg_unit_load of an AUTO unit naming its segmented set");
    if (k0 == NULL || auto_unit[3] == NULL) return;

    /* The runs of test/auto_decisions.txt are the ones the old stack (eagle 0.7.5; recorded once, frozen) decides the same way on every machine of a grid of core counts and
     * cache sizes, so no machine's weights enter the expectation: the segmented steps and the total steps of each run, and so the path of each step in how.
     * The old stack's decision on any weights is proved equal to Dispatch.h's by tests/test_DispatchPolicy.cpp. */
    char path[512];
    snprintf(path, sizeof(path), "%s/auto_decisions.txt", EG_TEST_DIR);
    FILE* f = fopen(path, "r");
    check(f != NULL, "the recorded decisions of the old stack are present");
    char line[256];
    int rows = 0, agree = 0, switched = 0, fused_from_start = 0,
        segmented_to_end = 0, dispatch_agree = 0, counts_agree = 0,
        left_rows = 0, left_empty_class = 0;
    while (f != NULL && fgets(line, sizeof(line), f) != NULL) {
        char name[32];
        int n1, l1, max_steps, want_seg, want_total;
        if (line[0] == '#' || sscanf(line, "%31s %d %d %d %d %d", name, &n1, &l1, &max_steps, &want_seg, &want_total) != 6) continue;
        const int u = strcmp(name, "rare") == 0 ? 0 : strcmp(name, "even") == 0 ? 1 : strcmp(name, "scalar") == 0 ? 2 : 3;
        static struct auto_set q, ref;
        auto_inputs(&q, n1, l1);
        auto_inputs(&ref, n1, l1);
        eg_runner *r = NULL, *rf = NULL;
        struct eg_run_report rep, rep_ref;
        memset(&rep_ref, 0, sizeof(rep_ref));
        rep_ref.struct_size = sizeof(rep_ref);
        int ok = auto_plan(ctx, auto_unit[u], &q, 1) && auto_plan(ctx, fused, &ref, 0);
        struct eg_runner_desc d = runner_desc(&q.plan, 1, max_steps);
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        ok = ok && eg_runner_new(ctx, &d, &r) == EG_OK && eg_run(ctx, r, &rep) == EG_OK;
        struct eg_runner_desc dr = runner_desc(&ref.plan, 1, max_steps);
        ok = ok && eg_runner_new(ctx, &dr, &rf) == EG_OK && eg_run(ctx, rf, &rep_ref) == EG_OK;
        for (int i = 0; ok && i < SGN; ++i)    /* the path of every sample's steps is the old stack's decision, its values the plain fused unit's */
            ok = q.how[i] == auto_how(q.limit, i, n1, want_seg, want_total) && q.k[i] == ref.k[i] && q.mask[i] == ref.mask[i];
        ok = ok && rep.launches == want_total && rep.steps == want_total && rep.mode == EG_MODE_HOST && rep.launches == rep_ref.launches;
        /* the report's dispatch fields: decided when the run looked at all; segmented at the end iff the old stack stayed segmented to the end;
         * one class sort per segmented launch (a launch classifies again, then sorts; the units here take one step a launch, so the old stack's
         * segmented steps are its segmented launches) */
        /* the mix of the last look: the live samples by branch, at most all of them, and all of them at the one look of a run that stayed fused */
        long long mix_sum = 0;
        for (int j = 0; j < EG_DISPATCH_MAX_BRANCHES; ++j) mix_sum += rep.dispatch_mix[j];
        const int mix_ok = mix_sum > 0 && mix_sum <= SGN && (want_seg != 0 || mix_sum == SGN);
        const int dispatch_ok = mix_ok && (rep.flags & EG_REPORT_DISPATCH) != 0 && rep.dispatch_gain > 0.0 && rep.class_sorts == want_seg &&
                                rep.dispatch_policy == (want_seg > 0 && want_seg == want_total ? EG_DISPATCH_POLICY_SEGMENTED : EG_DISPATCH_POLICY_SWITCH);
        if (!dispatch_ok)
            printf("      case %s n1 %d l1 %d: flags %x policy %d gain %g sorts %lld (old stack segmented %d of %d)\n", name, n1, l1, rep.flags,
                   rep.dispatch_policy, rep.dispatch_gain, (long long)rep.class_sorts, want_seg, want_total);
        dispatch_agree += dispatch_ok;
        /* the changes of policy: a run that never pays enters nothing; one that
         * splits at step 0 enters once; one that goes back to fused at a look
         * (it was segmented for want_seg steps, then fused) leaves once, and
         * the mix of that look is the live count of the classes after want_seg
         * steps */
        const int want_in  = want_seg > 0,
                  want_out = want_seg > 0 && want_seg < want_total;
        long long live[2];
        auto_live_after(n1, l1, want_seg, live);
        const int counts_ok = rep.dispatch_entries == want_in
            && rep.dispatch_leaves == want_out
            && (!want_out
                || (rep.dispatch_mix[0] == live[0]
                    && rep.dispatch_mix[1] == live[1]));
        if (!counts_ok)
            printf("      case %s n1 %d l1 %d: entries %lld leaves %lld mix "
                   "%lld %lld (want %d %d, live %lld %lld)\n",
                name, n1, l1, (long long)rep.dispatch_entries,
                (long long)rep.dispatch_leaves, (long long)rep.dispatch_mix[0],
                (long long)rep.dispatch_mix[1], want_in, want_out, live[0],
                live[1]);
        counts_agree += counts_ok;
        left_rows += want_out;
        left_empty_class
            += want_out && rep.dispatch_mix[0] == 0 && live[0] == 0;
        ++rows;
        agree += ok;
        switched += want_seg > 0 && want_seg < want_total;
        fused_from_start += want_seg == 0;
        segmented_to_end += want_seg > 0 && want_seg == want_total;
        if (!ok) printf("      case %s n1 %d l1 %d max_steps %d: old stack segmented %d of %d steps\n", name, n1, l1, max_steps, want_seg, want_total);
        eg_runner_free(ctx, r);
        eg_runner_free(ctx, rf);
        eg_plan_free(ctx, q.plan);
        eg_plan_free(ctx, ref.plan);
    }
    if (f != NULL) fclose(f);
    {   /* the same run forced segmented (the branch unit's own runner) gives the AUTO run's values; reset then a second run equals the first */
        static struct auto_set a, b, first;
        auto_inputs(&a, 20, 100), auto_inputs(&b, 20, 100);
        eg_runner *ra = NULL, *rb = NULL;
        struct eg_run_report rep_a, rep_b, rep2;
        memset(&rep_a, 0, sizeof(rep_a)), memset(&rep_b, 0, sizeof(rep_b)), memset(&rep2, 0, sizeof(rep2));
        rep_a.struct_size = rep_b.struct_size = rep2.struct_size = sizeof(rep_a);
        struct eg_runner_desc da, db;
        int ok = auto_plan(ctx, auto_unit[0], &a, 1) && auto_plan(ctx, k0, &b, 1);
        da = runner_desc(&a.plan, 1, 400), db = runner_desc(&b.plan, 1, 400);
        ok = ok && eg_runner_new(ctx, &da, &ra) == EG_OK && eg_run(ctx, ra, &rep_a) == EG_OK && eg_runner_new(ctx, &db, &rb) == EG_OK && eg_run(ctx, rb, &rep_b) == EG_OK;
        ok = ok && memcmp(a.k, b.k, sizeof(a.k)) == 0 && memcmp(a.mask, b.mask, sizeof(a.mask)) == 0 && rep_a.launches == rep_b.launches && rep_a.finished == SGN;
        check(ok, "an AUTO run equals the same group forced segmented (the branch unit's runner): planes bitwise, same launches");
        check(rep_b.mapped > 0 && (rep_b.flags & EG_REPORT_DISPATCH) == 0
                && rep_b.dispatch_entries == 0 && rep_b.dispatch_leaves == 0,
            "a forced split run counts no entry and no leave (a forced form is "
            "not a look)");
        memcpy(&first, &a, sizeof(a));
        auto_inputs(&a, 20, 100);
        ok = eg_runner_reset(ctx, ra) == EG_OK && eg_run(ctx, ra, &rep2) == EG_OK && memcmp(a.k, first.k, sizeof(a.k)) == 0 &&
             memcmp(a.how, first.how, sizeof(a.how)) == 0 && rep2.launches == rep_a.launches && rep2.steps == rep_a.steps && rep2.flags == rep_a.flags;
        check(ok, "eg_runner_reset of an AUTO runner then a second run equals the first, how included");
        eg_runner_free(ctx, ra), eg_runner_free(ctx, rb);
        eg_plan_free(ctx, a.plan), eg_plan_free(ctx, b.plan);
    }
    char what[400];
    snprintf(what, sizeof(what), "the AUTO runner takes the old stack's decision in all %d recorded runs (%d fused from the start, %d segmented to the end, %d switched to fused at a look), "
             "its values equal the plain fused unit's bitwise", rows, fused_from_start, segmented_to_end, switched);
    check(rows == 36 && agree == rows && fused_from_start > 0 && segmented_to_end > 0 && switched > 0, what);
    check(rows == 36 && counts_agree == rows && left_rows > 0
            && left_empty_class == left_rows,
        "the AUTO runs count their changes of policy: 0 and 0 where the split "
        "never pays, 1 and 0 where it stays to the end, 1 and 1 where a look "
        "leaves it (and then the last look's mix has no live light class, as "
        "the limits say)");
    check(rows == 36 && dispatch_agree == rows,
          "the AUTO runs report the decided policy (segmented only where the old stack stayed segmented to the end), a gain above 0, one class sort per segmented launch and the live mix of the last look");
    /* the refusals of a runner over an AUTO group with a segmented set */
    {
        eg_unit *steps_auto = NULL, *k3 = NULL;
        eg_runner* rr = NULL;
        eg_plan *ps = NULL, *pk = NULL, *pp = NULL;
        const int64_t base[2] = { 0, SGN / 2 }, count[2] = { SGN / 2, SGN / 2 };
        check(load_with(ctx, "auto_steps", 0xB6, adeps, 3, &steps_auto) == EG_OK && load_with(ctx, "auto_k3", 0xB7, adeps, 3, &k3) == EG_OK,
              "eg_unit_load of the AUTO units with steps AUTO and with 3 steps a launch");
        struct eg_runner_desc d;
        check(steps_auto && plan(ctx, steps_auto, EG_STRUCTURE_HOST_TEAM, SGN, 0, NULL, NULL, &ps) == EG_OK && (d = runner_desc(&ps, 1, 10), 1) &&
                  eg_runner_new(ctx, &d, &rr) == EG_NOT_WRITTEN && reason_has(ctx, "needs a fixed step count per launch"),
              "a runner over an AUTO group with a segmented set and steps AUTO: NOT_WRITTEN");
        check(k3 && plan(ctx, k3, EG_STRUCTURE_HOST_TEAM, SGN, 0, NULL, NULL, &pk) == EG_OK && (d = runner_desc(&pk, 1, 10), 1) &&
                  eg_runner_new(ctx, &d, &rr) == EG_NOT_WRITTEN && reason_has(ctx, "needs a fixed step count per launch"),
              "a runner over an AUTO group whose steps per launch differ from its segmented set's: NOT_WRITTEN");
        check(plan(ctx, auto_unit[0], EG_STRUCTURE_HOST_TEAM, SGN, 2, base, count, &pp) == EG_OK && (d = runner_desc(&pp, 1, 10), 1) &&
                  eg_runner_new(ctx, &d, &rr) == EG_NOT_WRITTEN && reason_has(ctx, "runs one whole partition"),
              "a runner over an AUTO group with a segmented set and two partitions: NOT_WRITTEN");
        eg_plan_free(ctx, ps), eg_plan_free(ctx, pk), eg_plan_free(ctx, pp);
        eg_unit_free(ctx, steps_auto), eg_unit_free(ctx, k3);
    }
    /* the refusals of an AUTO record, by status and reason */
    {
        struct { const char* name; uint8_t byte; const char* reason; } bad[5] = {
            { "auto_nocls", 0xB1, "is AUTO and names branches without a classify unit" },
            { "auto_nobr", 0xB2, "is AUTO and names a classify unit without branches" },
            { "auto_sweep", 0xB3, "is AUTO with a sweep: a dynamic selector runs fused" },
            { "auto_nocost", 0xB4, "names its segmented set but states no branch costs: the choice cannot be priced" },
            { "auto_group", 0xB5, "branch 0's record is group 'sg' k 2, the AUTO record says 'sga' k 2" } };
        eg_unit *sg_cls = NULL, *sg_k1 = NULL, *sg_k0 = NULL;
        load(ctx, "sg__cls", 0xE1, &sg_cls), load(ctx, "sg__k1", 0xE3, &sg_k1);
        eg_unit* gdeps[2] = { sg_k1, sg_cls };
        load_with(ctx, "sg__k0", 0xE2, gdeps, 2, &sg_k0);
        eg_unit* bdeps[3] = { sg_k0, sg_k1, sg_cls };
        for (int b = 0; b < 5; ++b) {
            eg_unit* out = NULL;
            char what[200];
            snprintf(what, sizeof(what), "eg_unit_load of '%s' refused BAD_REQUEST: %s", bad[b].name, bad[b].reason);
            check(load_with(ctx, bad[b].name, bad[b].byte, b == 4 ? bdeps : adeps, 3, &out) == EG_BAD_REQUEST &&
                      out == NULL && reason_has(ctx, bad[b].reason),
                  what);
        }
        eg_unit_free(ctx, sg_k0), eg_unit_free(ctx, sg_k1), eg_unit_free(ctx, sg_cls);
    }
    for (int u = 0; u < 4; ++u) eg_unit_free(ctx, auto_unit[u]);
    eg_unit_free(ctx, k0), eg_unit_free(ctx, k1), eg_unit_free(ctx, cls), eg_unit_free(ctx, fused);
}

/* A group is refused at load for a member no segmented launch serves. */
static void check_team_stage_cell(eg_ctx* ctx) {
    eg_unit *cells = NULL, *out = NULL;
    check(load(ctx, "cells", 0x67, &cells) == EG_OK && load_with(ctx, "badteamcell", 0xA9, &cells, 1, &out) == EG_NOT_WRITTEN && out == NULL &&
              reason_has(ctx, "is on a team stage"),
          "eg_unit_load of a split unit with a cell on a team stage refused NOT_WRITTEN by name");
    eg_unit_free(ctx, cells);
}

static void check_segmented_members(eg_ctx* ctx) {
    eg_unit *k1 = NULL, *sweep = NULL, *badsweep = NULL, *sk1 = NULL,
            *cls = NULL, *split = NULL, *boxed = NULL, *run = NULL,
            *keys = NULL;
    check(load(ctx, "dgs__k1", 0x78, &k1) == EG_OK
            && load(ctx, "dgs__sweep", 0x79, &sweep) == EG_OK
            && load(ctx, "badgrid__sweep", 0xA4, &badsweep) == EG_OK
            && load(ctx, "sg__k1", 0xE3, &sk1) == EG_OK
            && load(ctx, "sg__cls", 0xE1, &cls) == EG_OK
            && load(ctx, "badsplit__cls", 0xA6, &split) == EG_OK
            && load(ctx, "badbox__cls", 0xA8, &boxed) == EG_OK
            && load(ctx, "badrun__cls", 0x86, &run) == EG_OK
            && load(ctx, "badkeys__cls", 0x88, &keys) == EG_OK,
        "eg_unit_load of the members of the groups that are refused");
    const struct {
        const char* head;
        uint8_t byte;
        eg_unit* deps[2];
        const char* reason;
    } bad[] = {
        { "badbranch__k0", 0xA2, { k1, sweep },
            "the branch 'badbranch__k0' of dispatch group 'dgs' is a team "
            "stage" },
        { "badgrid__k0", 0xA3, { k1, badsweep },
            "the sweep unit 'badgrid__sweep' of dispatch group 'dgs' is a team "
            "stage over a grid that is not the lanes'" },
        { "badsplit__k0", 0xA5, { sk1, split },
            "the classify unit 'badsplit__cls' of dispatch group 'sg' is "
            "split" },
        { "badbox__k0", 0xA7, { sk1, boxed },
            "the classify unit 'badbox__cls' of dispatch group 'sg' has a "
            "thread box" },
        { "badrun__k0", 0x85, { sk1, run },
            "the classify unit 'badrun__cls' of dispatch group 'sg' runs once "
            "per run" },
        { "badkeys__k0", 0x87, { sk1, keys },
            "the classify unit 'badkeys__cls' of dispatch group 'sg' runs once "
            "per key" },
    };
    for (int b = 0; b < 6; ++b) {
        eg_unit* out = NULL;
        char what[240];
        snprintf(what, sizeof(what), "eg_unit_load of a SEGMENTED group refused NOT_WRITTEN: %s", bad[b].reason);
        check(load_with(ctx, bad[b].head, bad[b].byte, bad[b].deps, 2, &out) == EG_NOT_WRITTEN && out == NULL && reason_has(ctx, bad[b].reason), what);
    }
    eg_unit_free(ctx, k1), eg_unit_free(ctx, sweep), eg_unit_free(ctx, badsweep), eg_unit_free(ctx, sk1);
    eg_unit_free(ctx, cls), eg_unit_free(ctx, split), eg_unit_free(ctx, boxed),
        eg_unit_free(ctx, run), eg_unit_free(ctx, keys);
}

/* The sort of a SEGMENTED group takes samples out by one mask, so branches that
 * finish different masks are refused at load. The masks are compared as the
 * group joins them, by name: both branches finish their slot 2, which is "mask"
 * in one and "skip" in the other. */
static void check_segmented_one_mask(eg_ctx* ctx)
{
    eg_unit *k1 = NULL, *cls = NULL, *out = NULL;
    check(load(ctx, "sgx__k1", 0x3E, &k1) == EG_OK
            && load(ctx, "sg__cls", 0xE1, &cls) == EG_OK,
        "eg_unit_load of the members of the group 'sgx'");
    eg_unit* deps[2] = { k1, cls };
    check(load_with(ctx, "sgx__k0", 0x3D, deps, 2, &out) == EG_BAD_REQUEST
            && out == NULL
            && reason_has(ctx,
                "meta that contradicts itself: unit 'sgx__k0': the members "
                "'sgx__k0' and 'sgx__k1' of dispatch group 'sg' finish "
                "different masks ('mask', 'skip'); a SEGMENTED group finishes "
                "one mask"),
        "a SEGMENTED group whose branches finish different masks is refused at "
        "load, naming both members and both masks");
    eg_unit_free(ctx, k1), eg_unit_free(ctx, cls);
}

/* ---- per-sample scratch of a unit without stages ---- */

/* k after @p steps steps of the scratch fixtures from k0: step j (from 1) is k
 * <- 2 k + j, the count the sample's own slice keeps. */
static double scratch_steps(double k, int steps)
{
    for (int j = 1; j <= steps; ++j)
        k = 2.0 * k + (double)j;
    return k;
}

/* A plan of "whs" over @p n samples (@p n_parts partitions from @p base, of @p
 * count) with k bound; NULL: not made. */
static eg_plan* whs_plan(eg_ctx* ctx, eg_unit* unit, eg_structure structure,
    int64_t n, int64_t n_parts, const int64_t* base, const int64_t* count,
    double* k, struct tensor* t)
{
    eg_plan* p   = NULL;
    eg_plane* pk = NULL;
    tensor_init(t, k, n, 64);
    const int32_t slots[1] = { 0 };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes    = 1;
    d.plane_slots = slots;
    d.planes      = &pk;
    eg_status s   = plan(ctx, unit, structure, n, n_parts, base, count, &p);
    if (s == EG_OK)
        s = eg_plane_wrap(ctx, &t->managed, &pk);
    if (s == EG_OK)
        s = eg_bind(ctx, p, &d);
    eg_plane_free(ctx, pk);
    if (s != EG_OK)
        eg_plan_free(ctx, p);
    return s == EG_OK ? p : NULL;
}

/* A unit without stages holds a SAMPLE team plane in its slot of that name:
 * eagle makes the plane with the plan, binds it into the entry's arguments,
 * keeps each sample's slice between launches, and refuses a caller's plane for
 * it. Every path that launches the plan reads the sample's own slice: a plain
 * launch on either structure, a partial range, a host table and a runner. */
static void check_whole_scratch(eg_ctx* ctx)
{
    enum { N = 37 };
    eg_unit *whs = NULL, *whsr = NULL, *bad = NULL;
    check(load(ctx, "whs", 0x3A, &whs) == EG_OK
            && load(ctx, "whsr", 0x3B, &whsr) == EG_OK,
        "eg_unit_load of a unit without stages whose SAMPLE team plane joins "
        "its LOOKUP slot of that name");
    check(load(ctx, "whonce", 0x3C, &bad) == EG_BAD_REQUEST && bad == NULL
            && reason_has(ctx,
                "has no stages and the team plane 'hd0' of KEY, TARGET or ONCE "
                "units"),
        "a unit without stages and a ONCE team plane is refused at load by "
        "name");
    check(load(ctx, "whfill", 0x3F, &bad) == EG_BAD_REQUEST && bad == NULL
            && reason_has(
                ctx, "has no stages and the team plane 'hd0' promises a fill"),
        "a unit without stages and a team plane that promises a fill is "
        "refused at load by name");
    check(load(ctx, "whnone", 0x2C, &bad) == EG_BAD_REQUEST && bad == NULL
            && reason_has(
                ctx, "the team plane 'hd1' joins no slot of that name"),
        "a unit without stages and a team plane no slot is named for is "
        "refused at load by name");
    if (whs == NULL || whsr == NULL)
        return;
    int32_t made[2] = { -1, -1 }, n_made = -1;
    check(eg_unit_made_slots(ctx, whs, 2, made, &n_made) == EG_OK && n_made == 1
            && made[0] == 1,
        "eg_unit_made_slots of a unit without stages lists its scratch slot "
        "(slot 1, 'hd0')");
    static double k[N], want[N];
    struct tensor t;
    const eg_structure structures[2]
        = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    for (int si = 0; si < 2; ++si) {
        for (int i = 0; i < N; ++i)
            k[i] = 0.25 * i, want[i] = scratch_steps(0.25 * i, 2);
        eg_plan* p
            = whs_plan(ctx, whs, structures[si], N, 0, NULL, NULL, k, &t);
        const int ok = p != NULL && eg_launch(ctx, p, NULL) == EG_OK
            && eg_launch(ctx, p, NULL) == EG_OK
            && memcmp(k, want, sizeof(k)) == 0;
        check(ok,
            si ? "two HOST_TEAM launches of a unit with per-sample scratch: "
                 "each sample steps through its own slice, kept between "
                 "launches"
               : "two HOST_SERIAL launches of a unit with per-sample scratch: "
                 "each sample steps through its own slice, kept between "
                 "launches");
        if (si == 1 && p != NULL) {
            eg_plane* pk          = NULL;
            const int32_t slot[1] = { 1 };
            struct eg_bind_desc d;
            memset(&d, 0, sizeof(d));
            d.struct_size = sizeof(d);
            d.n_planes    = 1;
            d.plane_slots = slot;
            d.planes      = &pk;
            struct tensor tk;
            tensor_init(&tk, want, N, 64);
            check(eg_plane_wrap(ctx, &tk.managed, &pk) == EG_OK
                    && eg_bind(ctx, p, &d) == EG_BAD_REQUEST
                    && reason_has(ctx,
                        "slot 1 ('hd0') is a per-sample scratch plane: eagle "
                        "makes it, do not pass it"),
                "a caller's plane for the scratch slot of a unit without "
                "stages is refused by name");
            eg_plane_free(ctx, pk);
        }
        eg_plan_free(ctx, p);
    }
    { /* a partial range: the samples of [10, 30) step through their slices, the
         others are untouched */
        const int64_t base[1] = { 10 }, count[1] = { 20 };
        for (int i = 0; i < N; ++i)
            k[i]    = 0.25 * i,
            want[i] = i >= 10 && i < 30 ? scratch_steps(0.25 * i, 1) : 0.25 * i;
        eg_plan* p = whs_plan(
            ctx, whs, EG_STRUCTURE_HOST_TEAM, N, 1, base, count, k, &t);
        check(p != NULL && eg_launch(ctx, p, NULL) == EG_OK
                && memcmp(k, want, sizeof(k)) == 0,
            "a plan over a partial range of a unit with per-sample scratch: "
            "the range's samples step through their own slices");
        eg_plan_free(ctx, p);
    }
    { /* a host table of three launches */
        for (int i = 0; i < N; ++i)
            k[i] = 0.25 * i, want[i] = scratch_steps(0.25 * i, 3);
        eg_plan* p = whs_plan(
            ctx, whs, EG_STRUCTURE_HOST_TEAM, N, 0, NULL, NULL, k, &t);
        eg_plan* const three[3] = { p, p, p };
        eg_graph* g             = NULL;
        const eagle_host_table* table
            = p != NULL ? table_of_launches(ctx, three, 3, &g) : NULL;
        for (int i = 0; i < N; ++i)
            k[i] = 0.25 * i; /* recording launched nothing; the table runs the
                                three launches */
        check(table != NULL
                && eagle_host_table_run(table) == EAGLE_HOST_TABLE_OK
                && memcmp(k, want, sizeof(k)) == 0,
            "the host table of three launches of a unit with per-sample "
            "scratch: each sample steps through its own slice");
        eg_graph_free(ctx, g);
        eg_plan_free(ctx, p);
    }
    { /* a runner: sample i finishes after 1 + i % 4 steps, counted in its slice
       */
        static double limit[N];
        static unsigned char mask[N];
        struct tensor tk, tl, tm;
        for (int i = 0; i < N; ++i)
            k[i] = 0.25 * i, limit[i] = 1.0 + i % 4, mask[i] = 0,
            want[i] = scratch_steps(0.25 * i, 1 + i % 4);
        eg_plan* p      = NULL;
        eg_plane* pl[3] = { NULL, NULL, NULL };
        tensor_init(&tk, k, N, 64), tensor_init(&tl, limit, N, 64),
            mask_init(&tm, mask, N);
        eg_status s
            = plan(ctx, whsr, EG_STRUCTURE_HOST_TEAM, N, 0, NULL, NULL, &p);
        if (s == EG_OK)
            s = eg_plane_wrap(ctx, &tk.managed, &pl[0]);
        if (s == EG_OK)
            s = eg_plane_wrap(ctx, &tl.managed, &pl[1]);
        if (s == EG_OK)
            s = eg_plane_wrap(ctx, &tm.managed, &pl[2]);
        const int32_t slots[3] = { 0, 1, 2 };
        struct eg_bind_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_planes    = 3;
        d.plane_slots = slots;
        d.planes      = pl;
        if (s == EG_OK)
            s = eg_bind(ctx, p, &d);
        for (int i = 0; i < 3; ++i)
            eg_plane_free(ctx, pl[i]);
        eg_runner* r             = NULL;
        struct eg_runner_desc rd = runner_desc(&p, 1, 100);
        struct eg_run_report rep;
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        if (s == EG_OK)
            s = eg_runner_new(ctx, &rd, &r);
        if (s == EG_OK)
            s = eg_run(ctx, r, &rep);
        check(s == EG_OK && rep.finished == N && rep.launches == 4
                && memcmp(k, want, sizeof(k)) == 0,
            "a runner over a unit with per-sample scratch: each sample steps "
            "through its own slice until it finishes (4 launches)");
        eg_runner_free(ctx, r);
        eg_plan_free(ctx, p);
    }
    { /* the fit check names the largest plane, on the host too */
        eg_unit* big = NULL;
        eg_plan* p   = NULL;
        check(load(ctx, "whbig", 0x2D, &big) == EG_OK
                && plan(ctx, big, EG_STRUCTURE_HOST_TEAM, (int64_t)1 << 20, 0,
                       NULL, NULL, &p)
                    == EG_BAD_REQUEST
                && p == NULL
                && reason_has(ctx,
                    "unit 'whbig' needs 8,796,093,022,208 bytes of scratch "
                    "planes (hd0 8,796,093,022,208) at 1,048,576 samples, but "
                    "the host has")
                && reason_has(ctx,
                    "bytes free; the largest is 'hd0' with 8,796,093,022,208")
                && !reason_has(ctx, "alone needs"),
            "a plan whose scratch planes do not fit the host is refused at "
            "plan creation, naming the largest plane and no stage");
        eg_unit_free(ctx, big);
    }
    eg_unit_free(ctx, whs), eg_unit_free(ctx, whsr);
}

/* The bytes free a host fit refusal states ("... the host has <F> bytes free
 * ..."), or -1. */
static int64_t refused_free_bytes(eg_ctx* ctx)
{
    char why[1024];
    size_t len = 0;
    if (eg_error(ctx, why, sizeof(why), &len) != EG_OK)
        return -1;
    const char* at = strstr(why, "the host has ");
    if (at == NULL)
        return -1;
    int64_t v = 0;
    for (at += strlen("the host has ");
        (*at >= '0' && *at <= '9') || *at == ','; ++at)
        if (*at != ',')
            v = v * 10 + (*at - '0');
    return v;
}

/* Scratch planes of every dtype a held value has, and vector slots: a BOOL and
 * an INT64 plane are made, zeroed and bound by their element size; a vector
 * slot takes the plane whose slice has its components, and one of another width
 * is refused; the fit sentence counts each plane in its own element bytes and
 * sums the planes of a group's members, so members that fit alone are refused
 * together. */
static void check_typed_scratch(eg_ctx* ctx)
{
    enum { N = 37 };
    static double k[N], want[N];
    struct tensor t;
    const char* const names[3] = { "whb", "whi", "whv" };
    const uint8_t bytes[3]     = { 0x2E, 0x2F, 0x1A };
    const char* const what[3]
        = { "two launches of a unit with a BOOL scratch plane: each sample "
            "counts its steps in its own slice's bytes",
              "two launches of a unit with an INT64 scratch plane: each sample "
              "counts its steps in its own slice",
              "two launches of a unit whose scratch plane is joined to a "
              "vector slot of its slice's components" };
    for (int u = 0; u < 3; ++u) {
        eg_unit* unit = NULL;
        for (int i = 0; i < N; ++i)
            k[i] = 0.25 * i, want[i] = scratch_steps(0.25 * i, 2);
        eg_plan* p = load(ctx, names[u], bytes[u], &unit) == EG_OK
            ? whs_plan(
                  ctx, unit, EG_STRUCTURE_HOST_TEAM, N, 0, NULL, NULL, k, &t)
            : NULL;
        check(p != NULL && eg_launch(ctx, p, NULL) == EG_OK
                && eg_launch(ctx, p, NULL) == EG_OK
                && memcmp(k, want, sizeof(k)) == 0,
            what[u]);
        eg_plan_free(ctx, p);
        eg_unit_free(ctx, unit);
    }
    eg_unit *bad = NULL, *big = NULL, *cls = NULL, *k1 = NULL, *head = NULL;
    eg_plan* p = NULL;
    check(load(ctx, "whvbad", 0x1B, &bad) == EG_BAD_REQUEST && bad == NULL
            && reason_has(ctx,
                "slot 'hd0' has 3 components but the team plane it joins has "
                "size 2"),
        "a vector slot whose components are not its scratch plane's slice is "
        "refused at load by name");
    check(load(ctx, "whbi", 0x1C, &big) == EG_OK
            && plan(ctx, big, EG_STRUCTURE_HOST_TEAM, (int64_t)1 << 20, 0, NULL,
                   NULL, &p)
                == EG_BAD_REQUEST
            && reason_has(ctx,
                "needs 9,895,604,649,984 bytes of scratch planes (hb "
                "1,099,511,627,776, hi 8,796,093,022,208) at 1,048,576 samples")
            && reason_has(ctx, "the largest is 'hi' with 8,796,093,022,208"),
        "the fit sentence counts a BOOL plane in bytes and an INT64 plane in "
        "eight-byte elements");
    eg_unit_free(ctx, big);
    const int64_t free_bytes = load(ctx, "whbig", 0x2D, &big) == EG_OK
            && plan(ctx, big, EG_STRUCTURE_HOST_TEAM, (int64_t)1 << 20, 0, NULL,
                   NULL, &p)
                == EG_BAD_REQUEST
        ? refused_free_bytes(ctx)
        : -1;
    eg_unit_free(ctx, big);
    /* each branch of "sgw" holds 16 bytes a sample: at 0.6 F / 16 samples
     * either plane fits the host alone, the two do not */
    const int64_t n  = free_bytes / 16 * 6 / 10;
    eg_unit* deps[2] = { NULL, NULL };
    const int loaded = load(ctx, "sg__cls", 0xE1, &cls) == EG_OK
        && load(ctx, "sgw__k1", 0x2B, &k1) == EG_OK;
    deps[0] = k1, deps[1] = cls;
    check(free_bytes > 0 && loaded
            && load_with(ctx, "sgw__k0", 0x2A, deps, 2, &head) == EG_OK
            && plan(ctx, head, EG_STRUCTURE_HOST_TEAM, n, 0, NULL, NULL, &p)
                == EG_BAD_REQUEST
            && p == NULL && reason_has(ctx, "bytes of scratch planes (hd0 ")
            && reason_has(ctx, ", sgw__k1.hd0 ")
            && reason_has(ctx, "the largest is 'hd0' with ")
            && reason_has(ctx, "bytes free"),
        "the scratch planes of a SEGMENTED group's branches that each fit the "
        "host alone are refused together, naming both and the largest");
    eg_unit_free(ctx, head), eg_unit_free(ctx, k1), eg_unit_free(ctx, cls);
}

/* A whole branch of a SEGMENTED group on the host reads its own scratch plane:
 * "sgw" runs as "sg" does, every branch's step taken from its slice at the
 * sorted position. */
static void check_segmented_whole_scratch(eg_ctx* ctx)
{
    eg_unit *cls = NULL, *k1 = NULL, *head = NULL, *sk1 = NULL, *sk0 = NULL;
    check(load(ctx, "sg__cls", 0xE1, &cls) == EG_OK
            && load(ctx, "sgw__k1", 0x2B, &k1) == EG_OK
            && load(ctx, "sg__k1", 0xE3, &sk1) == EG_OK,
        "eg_unit_load of the members of the groups 'sgw' and 'sg'");
    eg_unit* deps[2]  = { k1, cls };
    eg_unit* sdeps[2] = { sk1, cls };
    check(load_with(ctx, "sgw__k0", 0x2A, deps, 2, &head) == EG_OK
            && load_with(ctx, "sg__k0", 0xE2, sdeps, 2, &sk0) == EG_OK,
        "eg_unit_load of a SEGMENTED group whose branches hold per-sample "
        "scratch, and of the same group without");
    static struct seg_set ref, run;
    seg_inputs(&ref, 0), seg_inputs(&run, 0);
    eg_runner *r = NULL, *rr = NULL;
    struct eg_run_report rep, rrep;
    const int ok = head != NULL && sk0 != NULL && seg_plan(ctx, sk0, &ref, 0)
        && seg_plan(ctx, head, &run, 0)
        && seg_run(ctx, &ref, 1000, &rr, &rrep) == EG_OK
        && seg_run(ctx, &run, 1000, &r, &rep) == EG_OK;
    check(ok && seg_finished(&run) == SGN && seg_same(&run, &ref, 0)
            && rep.launches == rrep.launches,
        "a host SEGMENTED group whose branches hold per-sample scratch: each "
        "branch reads its own plane, as the group without scratch runs");
    eg_runner_free(ctx, r), eg_runner_free(ctx, rr);
    if (ok)
        eg_plan_free(ctx, run.plan), eg_plan_free(ctx, ref.plan);
    eg_unit_free(ctx, head), eg_unit_free(ctx, sk0), eg_unit_free(ctx, k1),
        eg_unit_free(ctx, sk1), eg_unit_free(ctx, cls);
}

static void check_segmented_runner(eg_ctx* ctx) {
    eg_unit *cls = NULL, *k1 = NULL, *k0 = NULL, *fused = NULL;
    check(load(ctx, "sg__cls", 0xE1, &cls) == EG_OK && load(ctx, "sg__k1", 0xE3, &k1) == EG_OK && load(ctx, "sgf", 0xE4, &fused) == EG_OK,
          "eg_unit_load of the static group's classify and second branch unit, and its fused unit");
    eg_unit* deps[2] = { k1, cls };
    check(cls && k1 && load_with(ctx, "sg__k0", 0xE2, deps, 2, &k0) == EG_OK, "eg_unit_load of the first branch unit with the group's units in deps");
    if (k0 == NULL || fused == NULL) return;
    static struct seg_set ref, run, fus, again;
    struct eg_run_report rep, rep2;
    eg_runner *r = NULL, *rf = NULL;
    seg_inputs(&ref, 0), seg_inputs(&run, 0), seg_inputs(&fus, 0), seg_inputs(&again, 0);
    check(seg_plan(ctx, k0, &ref, 0) && seg_plan(ctx, k0, &run, 0) && seg_plan(ctx, fused, &fus, 0), "the group's plans and the fused unit's plan");
    const int64_t want = seg_launch_loop(ctx, &ref, 1000);
    check(want == 5 && seg_finished(&ref) == SGN, "the group launched by hand until done: 5 launches (limit 10 at 2 per step)");
    check(seg_run(ctx, &run, 1000, &r, &rep) == EG_OK && seg_same(&run, &ref, 0) && rep.launches == want && rep.steps == want &&
              rep.finished == SGN && rep.mapped == want * SGN && rep.mode == EG_MODE_HOST &&
              rep.flags == (EG_REPORT_DONE | EG_REPORT_EXACT_STEPS),
          "a runner over a SEGMENTED group: its planes and report equal the plan launched step by step");
    check(seg_run(ctx, &fus, 1000, &rf, &rep2) == EG_OK && seg_same(&fus, &ref, 0) && rep2.launches == want,
          "the same run of the fused unit (the same per-sample steps) equals it bitwise");
    memset(run.k, 0, sizeof(run.k));
    memset(run.mask, 0, sizeof(run.mask));
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    check(eg_runner_reset(ctx, r) == EG_OK && eg_run(ctx, r, &rep) == EG_OK && seg_same(&run, &ref, 0) && rep.launches == want && rep.finished == SGN,
          "eg_runner_reset then a second run equals the first run, report included");
    check(eg_runner_free(ctx, r) == EG_OK && eg_runner_free(ctx, rf) == EG_OK, "the group's runners freed");
    {   /* a run cut short by max_steps: the same cut as the hand-launched loop */
        static struct seg_set cut_ref, cut;
        seg_inputs(&cut_ref, 0), seg_inputs(&cut, 0);
        seg_plan(ctx, k0, &cut_ref, 0), seg_plan(ctx, k0, &cut, 0);
        const int64_t part = seg_launch_loop(ctx, &cut_ref, 3);
        eg_runner* rc = NULL;
        check(seg_run(ctx, &cut, 3, &rc, &rep) == EG_OK && seg_same(&cut, &cut_ref, 0) && rep.launches == part && rep.finished < SGN &&
                  rep.flags == EG_REPORT_EXACT_STEPS,
              "max_steps 3 stops a SEGMENTED run after 3 launches, not done, as the hand-launched loop");
        eg_runner_free(ctx, rc);
        eg_plan_free(ctx, cut_ref.plan);
    }
    /* the refusals, by status and reason */
    {
        eg_unit* axpb = NULL;
        eg_plan* two[2] = { run.plan, NULL };
        struct eg_runner_desc d = runner_desc(two, 2, 10);
        eg_runner* rr = NULL;
        check(load(ctx, "axpb", 0xA1, &axpb) == EG_OK && plan(ctx, axpb, EG_STRUCTURE_HOST_TEAM, SGN, 0, NULL, NULL, &two[1]) == EG_OK &&
                  eg_runner_new(ctx, &d, &rr) == EG_NOT_WRITTEN && reason_has(ctx, "the whole step of its runner"),
              "a SEGMENTED group beside another plan: NOT_WRITTEN, it is the whole step");
        d = runner_desc(&run.plan, 1, 10);
        d.flags = EG_RUN_REORDER;
        check(eg_runner_new(ctx, &d, &rr) == EG_BAD_REQUEST && reason_has(ctx, "nothing to reorder"), "EG_RUN_REORDER over a SEGMENTED group: BAD_REQUEST");
        d.flags = 0, d.every = 4;
        check(eg_runner_new(ctx, &d, &rr) == EG_BAD_REQUEST && reason_has(ctx, "compaction does not apply"), "every over a SEGMENTED group: BAD_REQUEST");
        d.every = 0, d.events = EG_EVENTS_REFINE;
        check(eg_runner_new(ctx, &d, &rr) != EG_OK && rr == NULL, "events REFINE over a SEGMENTED group is refused");
        eg_plan_free(ctx, two[1]);
        eg_unit_free(ctx, axpb);
    }
    eg_plan_free(ctx, ref.plan), eg_plan_free(ctx, run.plan), eg_plan_free(ctx, fus.plan), eg_plan_free(ctx, again.plan);
    eg_unit_free(ctx, fused);

    /* the dynamic selector: re-sorts at the model's launches and not before; the fused unit's run equals it bitwise */
    eg_unit *dk1 = NULL, *dsw = NULL, *dk0 = NULL, *dgf = NULL;
    check(load(ctx, "dg__k1", 0xE6, &dk1) == EG_OK && load(ctx, "dg__sweep", 0xE7, &dsw) == EG_OK && load(ctx, "dgf", 0xE8, &dgf) == EG_OK,
          "eg_unit_load of the dynamic group's second branch, sweep and fused units");
    eg_unit* ddeps[2] = { dk1, dsw };
    check(dk1 && dsw && load_with(ctx, "dg__k0", 0xE5, ddeps, 2, &dk0) == EG_OK, "eg_unit_load of the dynamic group's first branch unit");
    if (dk0 == NULL || dgf == NULL) return;
    static struct seg_set model, a, b, f;
    int64_t sorts[16];
    int n_sorts = 0;
    seg_inputs(&model, 1);
    const int64_t total = dg_model(model.k, model.limit, model.mask, model.pos, 1000, sorts, &n_sorts);
    /* Launch L steps the samples of run 0 whose k (k0 + 0.125 (L - 1) while in run 0) is still below 4 and marks the rest stale: 6 samples
     * (0.02 * ((37 i) mod 200) >= 3.875) in launch 2, 12 in launch 3. The sort is kept while the stale are at most 5% of the 200 live (10), so launch 3 keeps
     * it (6 stale) and launch 4 sorts again (12 stale): the sorts are at launches 1 and 4. */
    check(n_sorts >= 2 && sorts[0] == 1 && sorts[1] == 4, "the model sorts at launch 1 and next at launch 4 (12 stale of 200 live), not at launch 2 or 3");
    for (int64_t cut = sorts[1] - 1; cut <= sorts[1] + 1; ++cut) {
        seg_inputs(&model, 1), seg_inputs(&a, 1);
        int64_t m_sorts[16];
        int m_n = 0;
        dg_model(model.k, model.limit, model.mask, model.pos, cut, m_sorts, &m_n);
        eg_runner* rd = NULL;
        char what[160];
        snprintf(what, sizeof(what), "dynamic group, run of %lld launches (the second sort at launch %lld): planes, positions and report as the model",
                 (long long)cut, (long long)sorts[1]);
        check(seg_plan(ctx, dk0, &a, 1) && seg_run(ctx, &a, cut, &rd, &rep) == EG_OK && seg_same(&a, &model, 1) && rep.launches == cut, what);
        eg_runner_free(ctx, rd);
        eg_plan_free(ctx, a.plan);
    }
    seg_inputs(&model, 1), seg_inputs(&b, 1), seg_inputs(&f, 1);
    dg_model(model.k, model.limit, model.mask, model.pos, 1000, sorts, &n_sorts);
    eg_runner *rb = NULL, *rfu = NULL;
    check(seg_plan(ctx, dk0, &b, 1) && seg_plan(ctx, dgf, &f, 0) && seg_run(ctx, &b, 1000, &rb, &rep) == EG_OK && seg_run(ctx, &f, 1000, &rfu, &rep2) == EG_OK &&
              seg_same(&b, &model, 1) && memcmp(b.k, f.k, sizeof(b.k)) == 0 && rep.launches == total && rep2.launches == total,
          "the dynamic group to completion equals the model and the fused unit bitwise");
    memset(b.k, 0, sizeof(b.k));
    for (int i = 0; i < SGN; ++i) b.k[i] = DG_K0(i), b.pos[i] = -1.0;
    memset(b.mask, 0, sizeof(b.mask));
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    check(eg_runner_reset(ctx, rb) == EG_OK && eg_run(ctx, rb, &rep) == EG_OK && seg_same(&b, &model, 1) && rep.launches == total,
          "eg_runner_reset of a dynamic group, then a second run equals the first (the sort starts over)");
    eg_runner_free(ctx, rb), eg_runner_free(ctx, rfu);
    eg_plan_free(ctx, b.plan), eg_plan_free(ctx, f.plan);
    eg_unit_free(ctx, k0), eg_unit_free(ctx, k1), eg_unit_free(ctx, cls), eg_unit_free(ctx, dk0), eg_unit_free(ctx, dk1), eg_unit_free(ctx, dsw), eg_unit_free(ctx, dgf);
}

/* ---- calls on one context queue; a reason belongs to its thread -------- */

struct queued {
    eg_ctx* ctx;
    eg_plan* plan;
    eg_status status;
    int done;
};

static void* queued_launch(void* arg) {
    struct queued* r = arg;
    uint64_t tiles = 0;
    r->status = eg_launch(r->ctx, r->plan, &tiles);
    return NULL;
}

static void* queued_info(void* arg) {
    struct queued* r = arg;
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    r->status = eg_ctx_info(r->ctx, &info);
    __atomic_store_n(&r->done, 1, __ATOMIC_SEQ_CST);
    return NULL;
}

/* A second thread entering a context while a launch runs waits for it, then runs. */
static void check_second_thread(eg_ctx* ctx) {
    eg_unit* wait = NULL;
    double x[2] = { 0, 0 }, y[2] = { 0, 0 };
    struct tensor tx, ty;
    tensor_init(&tx, x, 2, 64);
    tensor_init(&ty, y, 2, 64);
    eg_plane *px = NULL, *py = NULL;
    eg_plan* p = NULL;
    const double a = 1.0, b = 0.0;
    int ready = load(ctx, "wait", 0xB2, &wait) == EG_OK && eg_plane_wrap(ctx, &tx.managed, &px) == EG_OK &&
                eg_plane_wrap(ctx, &ty.managed, &py) == EG_OK &&
                plan(ctx, wait, EG_STRUCTURE_HOST_SERIAL, 2, 0, NULL, NULL, &p) == EG_OK &&
                bind(ctx, p, py, px, &a, &b) == EG_OK;
    check(ready, "queue fixture: wait unit loaded, planned and bound");
    if (!ready) return;
    double* flag        = y;
    double one          = 1.0;
    struct queued first = { ctx, p, -1, 0 }, second = { ctx, NULL, -1, 0 };
    pthread_t th, th2;
    start_thread(&th, queued_launch, &first);
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int entered = 0;
    for (;;) {
        double entered_flag;
        __atomic_load(&flag[1], &entered_flag, __ATOMIC_SEQ_CST);
        if (entered_flag != 0.0) {
            entered = 1;
            break;
        }
        clock_gettime(CLOCK_MONOTONIC, &t);
        if (t.tv_sec - t0.tv_sec > 10) break;
    }
    start_thread(&th2, queued_info, &second);
    const struct timespec pause = { 0, 200 * 1000 * 1000 };
    nanosleep(&pause, NULL);
    const int waited = __atomic_load_n(&second.done, __ATOMIC_SEQ_CST) == 0;
    __atomic_store(&flag[0], &one, __ATOMIC_SEQ_CST);
    pthread_join(th, NULL);
    pthread_join(th2, NULL);
    check(entered && waited && second.status == EG_OK, "a second thread waits for the running call, then runs OK");
    check(first.status == EG_OK, "the first thread's launch finished OK");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, py);
    eg_unit_free(ctx, wait);
}

enum { ARGS_SAMPLES = 64, ARGS_BINDS = 400, ARGS_LAUNCHES = 400 };

struct rebinding {
    eg_ctx* ctx;
    eg_plan* plan;
    eg_plane *y, *x[2];
    double a[2];
    double b;
    int stop;
    int failed;
};

/* Moves the plan's whole argument set between two states, x[0] with a[0] and x[1] with a[1], as fast as it can. */
static void* rebind_between(void* arg) {
    struct rebinding* r = arg;
    for (int i = 0;
        i < ARGS_BINDS && !__atomic_load_n(&r->stop, __ATOMIC_ACQUIRE); ++i)
        if (bind(r->ctx, r->plan, r->y, r->x[i & 1], &r->a[i & 1], &r->b) != EG_OK) ++r->failed;
    return NULL;
}

/* Launching while another thread rebinds: every launch reads one whole argument set, never planes of one bind with uniforms of the
   other. The two states give different results for every sample, so a mixed set is told apart from both. */
static void check_launch_amid_rebind(eg_ctx* ctx) {
    eg_unit* axpb = NULL;
    double xa[ARGS_SAMPLES], xb[ARGS_SAMPLES], y[ARGS_SAMPLES], want[2][ARGS_SAMPLES];
    struct tensor tx[2], ty;
    struct rebinding r = { .ctx = ctx, .a = { 2.0, -3.0 }, .b = 1.0 };
    for (int i = 0; i < ARGS_SAMPLES; ++i) {
        xa[i] = 1.0 + i;
        xb[i] = 100.0 + 2.0 * i;
        want[0][i] = r.a[0] * xa[i] + r.b;
        want[1][i] = r.a[1] * xb[i] + r.b;
    }
    tensor_init(&tx[0], xa, ARGS_SAMPLES, 64);
    tensor_init(&tx[1], xb, ARGS_SAMPLES, 64);
    tensor_init(&ty, y, ARGS_SAMPLES, 64);
    int ready = load(ctx, "axpb", 0xA1, &axpb) == EG_OK && eg_plane_wrap(ctx, &tx[0].managed, &r.x[0]) == EG_OK &&
                eg_plane_wrap(ctx, &tx[1].managed, &r.x[1]) == EG_OK && eg_plane_wrap(ctx, &ty.managed, &r.y) == EG_OK &&
                plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, ARGS_SAMPLES, 0, NULL, NULL, &r.plan) == EG_OK &&
                bind(ctx, r.plan, r.y, r.x[0], &r.a[0], &r.b) == EG_OK;
    check(ready, "rebind race fixture: axpb loaded, planned and bound");
    if (!ready) return;
    pthread_t th;
    start_thread(&th, rebind_between, &r);
    int torn = 0, launches = 0;
    for (int i = 0; i < ARGS_LAUNCHES; ++i) {
        uint64_t tiles = 0;
        if (eg_launch(ctx, r.plan, &tiles) != EG_OK) break;
        ++launches;
        torn += memcmp(y, want[0], sizeof(y)) != 0 && memcmp(y, want[1], sizeof(y)) != 0;
    }
    __atomic_store_n(&r.stop, 1, __ATOMIC_RELEASE);
    pthread_join(th, NULL);
    check(launches == ARGS_LAUNCHES && r.failed == 0 && torn == 0,
          "400 launches while another thread rebinds planes and uniforms: every launch read one whole argument set");
    eg_plan_free(ctx, r.plan);
    for (int i = 0; i < 2; ++i) eg_plane_free(ctx, r.x[i]);
    eg_plane_free(ctx, r.y);
    eg_unit_free(ctx, axpb);
}

enum { CHURN_THREADS = 3, CHURN_ROUNDS = 150, CHURN_LAUNCHES = 300 };

struct churn {
    eg_ctx* ctx;
    const char* refused_path; ///< a library the door opens and then refuses:
                              ///< its close is owed through the unit record
    int failed;
};

/* Loads a unit and frees it, then loads from a library the door refuses after
 * it opened it, as fast as it can. */
static void* load_and_free_units(void* arg)
{
    struct churn* c = arg;
    for (int i = 0; i < CHURN_ROUNDS; ++i) {
        eg_unit* u       = NULL;
        eg_unit* refused = NULL;
        if (load_from(c->ctx, library_path, "axpb", 0xA1, &u) != EG_OK
            || eg_unit_free(c->ctx, u) != EG_OK)
            ++c->failed;
        if (load_from(c->ctx, c->refused_path, "axpb", 0xA1, &refused)
                != EG_BAD_REQUEST
            || refused != NULL)
            ++c->failed;
    }
    return NULL;
}

/* The thread sanitizer's runtime on macOS walks the loader's list of images
   without a lock whenever a library is opened or closed, so two threads doing
   either at once crash inside the runtime itself, whatever the door does. Under
   the sanitizer there the row therefore keeps every library open from the main
   thread while the others load and free units: every door path of load, launch
   and close still races, and only the real mapping and unmapping of a library
   does not happen; the unsanitized stress row (test/unit_churn_stress_test.c)
   covers that on every system. Everywhere else the churn is whole. */
#if defined(__APPLE__) && !ALLOCATIONS_COUNTED
#define CHURN_HOLDS_LIBRARIES_OPEN 1
#else
#define CHURN_HOLDS_LIBRARIES_OPEN 0
#endif

/* Units loaded and freed from several threads, closing their libraries as they
   go, while one thread launches: every launch is the closed form, and no
   thread's call fails. */
static void check_unit_churn_amid_launch(eg_ctx* ctx, const char* refused_path)
{
    eg_unit* axpb = NULL;
    double x[ARGS_SAMPLES], y[ARGS_SAMPLES];
    const double a = 2.0, b = 1.0;
    struct tensor tx, ty;
    for (int i = 0; i < ARGS_SAMPLES; ++i)
        x[i] = 1.0 + i;
    tensor_init(&tx, x, ARGS_SAMPLES, 64);
    tensor_init(&ty, y, ARGS_SAMPLES, 64);
    eg_plane *px = NULL, *py = NULL;
    eg_plan* p = NULL;
    int ready  = load(ctx, "axpb", 0xA1, &axpb) == EG_OK
        && eg_plane_wrap(ctx, &tx.managed, &px) == EG_OK
        && eg_plane_wrap(ctx, &ty.managed, &py) == EG_OK
        && plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, ARGS_SAMPLES, 0, NULL,
               NULL, &p)
            == EG_OK
        && bind(ctx, p, py, px, &a, &b) == EG_OK;
    check(ready, "unit churn fixture: axpb loaded, planned and bound");
    if (!ready)
        return;
    void* held[2] = { NULL, NULL };
    if (CHURN_HOLDS_LIBRARIES_OPEN) {
        held[0] = dlopen(library_path, RTLD_LAZY);
        held[1] = dlopen(refused_path, RTLD_LAZY);
        check(held[0] != NULL && held[1] != NULL,
            "unit churn: both libraries held open by the main thread for the row");
    }
    struct churn churn[CHURN_THREADS];
    pthread_t th[CHURN_THREADS];
    int started = 0;
    for (int i = 0; i < CHURN_THREADS; ++i) {
        churn[i] = (struct churn){ ctx, refused_path, 0 };
        started += start_thread(&th[i], load_and_free_units, &churn[i]) == 0;
    }
    int wrong = 0, launches = 0;
    for (int i = 0; i < CHURN_LAUNCHES; ++i) {
        uint64_t tiles = 0;
        if (eg_launch(ctx, p, &tiles) != EG_OK)
            break;
        ++launches;
        for (int j = 0; j < ARGS_SAMPLES; ++j)
            wrong += y[j] != a * x[j] + b;
    }
    int failed = 0;
    for (int i = 0; i < started; ++i) {
        pthread_join(th[i], NULL);
        failed += churn[i].failed;
    }
    for (int i = 0; i < 2; ++i)
        if (held[i] != NULL)
            dlclose(held[i]);
    check(started == CHURN_THREADS && launches == CHURN_LAUNCHES && wrong == 0
            && failed == 0,
        "units loaded, refused and freed on three threads while a fourth "
        "launches: every launch is a*x+b, every load and free answers as "
        "alone");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, py);
    eg_unit_free(ctx, axpb);
}

enum { TICK_THREADS = 8, TICK_LAUNCHES = 250 };

struct ticking {
    eg_ctx* ctx;
    eg_plan* plan;
    int failed;
};

static void* tick_launches(void* arg) {
    struct ticking* r = arg;
    for (int i = 0; i < TICK_LAUNCHES; ++i) {
        uint64_t tiles = 0;
        if (eg_launch(r->ctx, r->plan, &tiles) != EG_OK) ++r->failed;
    }
    return NULL;
}

/* A plan of "tick" on @p ctx over @p cell (one int64 cell); NULL when it cannot be made. */
static eg_plan* tick_plan(eg_ctx* ctx, eg_unit* tick, struct tensor* t, int64_t* cell) {
    eg_plane* pc = wrap(ctx, t, cell, 1, kDLInt, 64);
    eg_plan* p = NULL;
    const int32_t slot = 0;
    eg_plane* const planes[1] = { pc };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 1;
    d.plane_slots = &slot;
    d.planes = planes;
    const int ok = pc != NULL && plan(ctx, tick, EG_STRUCTURE_HOST_SERIAL, 1, 0, NULL, NULL, &p) == EG_OK &&
                   eg_bind(ctx, p, &d) == EG_OK;
    eg_plane_free(ctx, pc);
    if (!ok) {
        eg_plan_free(ctx, p);
        return NULL;
    }
    return p;
}

/* Switching the nodes of a host graph: a switched-off node is skipped by the replay, structure and a conditional's test refuse by name. */
static void check_graph_switch(eg_ctx* ctx) {
    eg_unit* tick = NULL;
    int64_t cell = 0;
    int32_t gate = 1;
    struct tensor t, tg;
    eg_plan* p = NULL;
    eg_plane* pg = cell_at(ctx, &tg, &gate);
    if (load(ctx, "tick", 0xB8, &tick) != EG_OK || (p = tick_plan(ctx, tick, &t, &cell)) == NULL || pg == NULL) {
        check(0, "graph switch: a tick plan and a gate cell");
        return;
    }
    eg_graph* g = NULL;
    int32_t nodes[4] = { -1, -1, -1, -1 }, n = -1, flag = -1;
    int ok = eg_record_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK &&
             eg_record_end(ctx, NULL, &g) == EG_OK;
    ok = ok && eg_graph_member_nodes(ctx, g, "tick", 0, NULL, &n) == EG_OK && n == 3 && eg_graph_member_nodes(ctx, g, "tick", 4, nodes, &n) == EG_OK && n == 3 &&
         nodes[0] == 0 && nodes[1] == 1 && nodes[2] == 2 && eg_graph_member_nodes(ctx, g, "tick", 2, nodes, &n) == EG_BAD_REQUEST && reason_has(ctx, "capacity") &&
         eg_graph_member_nodes(ctx, g, "other", 0, NULL, &n) == EG_OK && n == 0;
    check(ok, "eg_graph_member_nodes lists the nodes that launch a unit by name in recording order: two-call protocol, a short capacity refused, an unnamed unit gives none");
    ok = ok && eg_graph_node_toggleable(ctx, g, 1, &flag) == EG_OK && flag == 1 && eg_graph_node_enabled(ctx, g, 1, &flag) == EG_OK && flag == 1 &&
         eg_graph_launch(ctx, g) == EG_OK && cell == 3 && eg_graph_node_enable(ctx, g, 1, 0) == EG_OK && eg_graph_node_enabled(ctx, g, 1, &flag) == EG_OK &&
         flag == 0 && eg_graph_launch(ctx, g) == EG_OK && cell == 5 && eg_graph_node_enable(ctx, g, 1, 1) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && cell == 8;
    check(ok, "a host graph's launch node switched off is skipped by the next replay (3 ticks become 2) and counts again when switched on");
    ok = ok && eg_graph_node_enable(ctx, g, 3, 0) == EG_BAD_REQUEST && reason_has(ctx, "outside") && eg_graph_node_toggleable(ctx, g, -1, &flag) == EG_BAD_REQUEST &&
         eg_graph_node_enable(ctx, NULL, 0, 0) == EG_BAD_REQUEST && eg_graph_node_enabled(ctx, g, 0, NULL) == EG_BAD_REQUEST;
    check(ok, "a node out of range, a NULL graph and a NULL answer are refused BAD_REQUEST by name");
    check(ok && eg_graph_free(ctx, g) == EG_OK && eg_graph_node_enable(ctx, g, 0, 0) == EG_BAD_REQUEST && reason_has(ctx, "graph"), "a switch on a freed graph is refused by name");

    /* a fork and a conditional: the structure and the test refuse, a launch inside an arm or a branch switches */
    struct eg_cond_desc cd;
    memset(&cd, 0, sizeof(cd));
    cd.struct_size = sizeof(cd);
    cd.kind = EG_COND_IF;
    cd.cell = pg;
    cell = 0;
    ok = eg_record_begin(ctx) == EG_OK && eg_record_fork_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_record_fork_branch(ctx) == EG_OK &&
         eg_launch(ctx, p, NULL) == EG_OK && eg_record_fork_end(ctx) == EG_OK && eg_record_cond_begin(ctx, &cd) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK &&
         eg_record_cond_end(ctx) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    /* nodes: 0 fork, 1 branch, 2 launch, 3 branch, 4 launch, 5 join, 6 cond, 7 arm, 8 launch */
    ok = ok && eg_graph_member_nodes(ctx, g, "tick", 4, nodes, &n) == EG_OK && n == 3 && nodes[0] == 2 && nodes[1] == 4 && nodes[2] == 8;
    for (int i = 0; ok && i < 9; ++i) {
        const int work = i == 2 || i == 4 || i == 8;
        ok = eg_graph_node_toggleable(ctx, g, i, &flag) == EG_OK && flag == work;
    }
    ok = ok && eg_graph_node_enable(ctx, g, 0, 0) == EG_BAD_REQUEST && reason_has(ctx, "structure") && eg_graph_node_enable(ctx, g, 6, 0) == EG_BAD_REQUEST &&
         reason_has(ctx, "conditional") && eg_graph_node_enable(ctx, g, 7, 0) == EG_BAD_REQUEST;
    check(ok, "a fork's launches and an arm's launch are toggleable; a fork, a branch, a join, a conditional's test and its arm refuse by name");
    ok = ok && eg_graph_node_enable(ctx, g, 4, 0) == EG_OK && eg_graph_node_enable(ctx, g, 8, 0) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && cell == 1 &&
         eg_graph_node_enable(ctx, g, 8, 1) == EG_OK && eg_graph_launch(ctx, g) == EG_OK && cell == 3;
    check(ok && eg_graph_free(ctx, g) == EG_OK, "launches switched off inside a fork's branch and a conditional's arm are skipped by the replay, and count again when switched on");
    eg_plane_free(ctx, pg);
    eg_plan_free(ctx, p);
    eg_unit_free(ctx, tick);
}

struct reasoner {
    eg_ctx* ctx;
    int step;     /* 0 none, 1: A has failed, 2: B has finished, 3: A may read */
    char text[256];
};

static void failing_call(eg_ctx* ctx, int variant) {
    eg_plane* out = NULL;
    if (variant == 0) eg_plane_wrap(ctx, NULL, &out);
    else eg_plane_wrap(ctx, NULL, NULL);
}

static void wait_step(struct reasoner* r, int step) {
    while (__atomic_load_n(&r->step, __ATOMIC_SEQ_CST) < step) sched_yield();
}

static void* reason_a(void* arg) {
    struct reasoner* r = arg;
    failing_call(r->ctx, 0);
    __atomic_store_n(&r->step, 1, __ATOMIC_SEQ_CST);
    wait_step(r, 3);
    size_t len = 0;
    r->text[0] = '\0';
    if (eg_error(r->ctx, r->text, sizeof(r->text), &len) != EG_OK) r->text[0] = '\0';
    return NULL;
}

static void* reason_b(void* arg) {
    struct reasoner* r = arg;
    wait_step(r, 1);
    failing_call(r->ctx, 1);
    __atomic_store_n(&r->step, 2, __ATOMIC_SEQ_CST);
    return NULL;
}

/* The data pointer an export of @p pl states, or NULL; the export is released again. */
static void* exported_data(eg_ctx* ctx, eg_plane* pl) {
    struct DLManagedTensorVersioned* e = NULL;
    if (eg_plane_dlpack(ctx, pl, &e) != EG_OK) return NULL;
    void* data = e->dl_tensor.data;
    e->deleter(e);
    return data;
}

/* A context wraps its own export as a new handle on the exported plane. The oracle of the references is the deleter of the
 * wrapped tensor under the plane, which runs once and only when the last handle is gone (valgrind covers the records). */
static void check_own_export(eg_ctx* ctx, eg_ctx* other) {
    double v[2] = { 3, 4 };
    struct tensor t;
    eg_plane* pl = wrap(ctx, &t, v, 2, kDLFloat, 64);
    struct DLManagedTensorVersioned* exported = NULL;
    eg_plane* again = NULL;
    int ok = pl != NULL && eg_plane_dlpack(ctx, pl, &exported) == EG_OK && eg_plane_wrap(ctx, exported, &again) == EG_OK;
    check(ok && again != NULL && again != pl && exported_data(ctx, again) == v,
          "wrapping a context's own export gives a new handle on the same memory");
    ok = ok && eg_plane_free(ctx, again) == EG_OK && t.deleted == 0 && exported_data(ctx, pl) == v;
    check(ok, "freeing the new handle leaves the plane and its first handle");
    ok = ok && eg_plane_dlpack(ctx, pl, &exported) == EG_OK && eg_plane_wrap(ctx, exported, &again) == EG_OK &&
         eg_plane_free(ctx, pl) == EG_OK && t.deleted == 0 && exported_data(ctx, again) == v;
    check(ok, "the first handle freed, the new handle still reads the same bytes");
    ok = ok && eg_plane_free(ctx, again) == EG_OK && t.deleted == 1;
    check(ok, "both handles freed: the wrapped tensor's deleter has run once");

    pl = wrap(ctx, &t, v, 2, kDLFloat, 64);
    eg_plane* abroad = NULL;
    ok = pl != NULL && eg_plane_dlpack(ctx, pl, &exported) == EG_OK && eg_plane_wrap(other, exported, &abroad) == EG_OK &&
         eg_plane_free(ctx, pl) == EG_OK && t.deleted == 0 && eg_plane_free(other, abroad) == EG_OK && t.deleted == 1;
    check(ok, "an export of another context is a foreign tensor there: that plane's release runs the export's");

    eg_ctx* own = make_ctx();
    pl = own ? wrap(own, &t, v, 2, kDLFloat, 64) : NULL;
    eg_plane* second = NULL;
    ok = pl != NULL && eg_plane_dlpack(own, pl, &exported) == EG_OK && eg_plane_wrap(own, exported, &again) == EG_OK &&
         eg_plane_dlpack(own, again, &exported) == EG_OK && eg_plane_wrap(own, exported, &second) == EG_OK &&
         eg_ctx_free(own) == EG_OK && t.deleted == 1;
    check(ok, "eg_ctx_free with handles wrapped from own exports left over runs the wrapped tensor's deleter once");
}

static void check_queued_calls(eg_ctx* ctx, eg_ctx* other) {
    eg_unit *tick = NULL, *tick_other = NULL;
    check(load(ctx, "tick", 0xB8, &tick) == EG_OK && load(other, "tick", 0xB8, &tick_other) == EG_OK, "eg_unit_load tick on two contexts");
    if (tick == NULL || tick_other == NULL) return;
    int64_t cell = 0, cell_other = 0;
    struct tensor t, t_other;
    eg_plan* p = tick_plan(ctx, tick, &t, &cell);
    eg_plan* p_other = tick_plan(other, tick_other, &t_other, &cell_other);
    check(p != NULL && p_other != NULL, "tick plans bound on two contexts");
    if (p == NULL || p_other == NULL) return;
    struct ticking many[TICK_THREADS], lone[2];
    pthread_t th[TICK_THREADS], th_lone[2];
    for (int i = 0; i < TICK_THREADS; ++i) many[i] = (struct ticking){ ctx, p, 0 };
    for (int i = 0; i < TICK_THREADS; ++i)
        start_thread(&th[i], tick_launches, &many[i]);
    for (int i = 0; i < TICK_THREADS; ++i) pthread_join(th[i], NULL);
    int failed = 0;
    for (int i = 0; i < TICK_THREADS; ++i) failed += many[i].failed;
    check(failed == 0 && cell == (int64_t)TICK_THREADS * TICK_LAUNCHES,
          "8 threads x 250 launches on one context: every launch ran alone, the cell holds exactly 2000");
    cell = 0;
    lone[0] = (struct ticking){ ctx, p, 0 };
    lone[1] = (struct ticking){ other, p_other, 0 };
    for (int i = 0; i < 2; ++i)
        start_thread(&th_lone[i], tick_launches, &lone[i]);
    for (int i = 0; i < 2; ++i) pthread_join(th_lone[i], NULL);
    check(lone[0].failed == 0 && lone[1].failed == 0 && cell == TICK_LAUNCHES && cell_other == TICK_LAUNCHES,
          "two contexts launched at once from two threads both count exactly");
    struct reasoner r = { ctx, 0, "" };
    pthread_t ta, tb;
    start_thread(&ta, reason_a, &r);
    start_thread(&tb, reason_b, &r);
    wait_step(&r, 2);
    __atomic_store_n(&r.step, 3, __ATOMIC_SEQ_CST);
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    check(strstr(r.text, "tensor is NULL") != NULL, "a thread's reason survives another thread's failing call with another reason");
    check_own_export(ctx, other);
    eg_plan_free(ctx, p);
    eg_plan_free(other, p_other);
    eg_unit_free(ctx, tick);
    eg_unit_free(other, tick_other);
}

/* ---- a plan's counters, and a steps word the caller binds ---------------- */

static eg_status counters_of(eg_ctx* ctx, eg_plan* p, struct eg_plan_counters* c, uint32_t* mix, int32_t cap, int32_t* n_mix) {
    memset(c, 0, sizeof(*c));
    c->struct_size = sizeof(*c);
    return eg_plan_counters(ctx, p, c, mix, cap, n_mix);
}

/* Bind the int64 steps word (slot 4 of countA) to the caller's cell. */
static eg_status bind_steps(eg_ctx* ctx, eg_plan* p, eg_plane* cell) {
    const int32_t slot = 4;
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 1;
    d.plane_slots = &slot;
    d.planes = &cell;
    return eg_bind(ctx, p, &d);
}

static int64_t count_at_most(const double* limit, double bound) {
    int64_t n = 0;
    for (int64_t i = 0; i < RN; ++i) n += limit[i] <= bound;
    return n;
}

/* The finished counter after launches of count1, and a launch of countA over the caller's steps word. */
static void check_counters_finished(eg_ctx* ctx) {
    static double k[RN], limit[RN];
    static unsigned char mask[RN];
    eg_unit *c1 = NULL, *ua = NULL, *axpb = NULL;
    check(load(ctx, "count1", 0xD1, &c1) == EG_OK && load(ctx, "countA", 0xF1, &ua) == EG_OK && load(ctx, "axpb", 0xA1, &axpb) == EG_OK,
          "eg_unit_load count1, countA and axpb for eg_plan_counters");
    if (c1 == NULL || ua == NULL || axpb == NULL) return;
    struct tensor t[3];
    struct eg_plan_counters c;
    int32_t n_mix = -1;
    count_inputs(k, limit, mask);
    memset(mask, 0, sizeof(mask));
    eg_plan* p = count_plan(ctx, c1, EG_STRUCTURE_HOST_SERIAL, k, limit, mask, t);
    int ok = p != NULL;
    for (int launch = 1; ok && launch <= 3; ++launch) {
        int64_t masked = 0;
        ok = eg_launch(ctx, p, NULL) == EG_OK && counters_of(ctx, p, &c, NULL, 0, &n_mix) == EG_OK;
        for (int64_t i = 0; i < RN; ++i) masked += mask[i] != 0;
        ok = ok && masked == count_at_most(limit, launch) && c.finished == masked - count_at_most(limit, launch - 1) &&
             c.steps == -1 && n_mix == 0 && c.struct_size == sizeof(c);
    }
    check(ok, "eg_plan_counters: each of 3 launches reads the samples that launch finished (limit in (launch - 1, launch]), no steps word, no mix");
    eg_plan_free(ctx, p);

    count_inputs(k, limit, mask);    /* every 97th sample's mask set before the first launch */
    int64_t preset = 0, summed = 0, masked = 0;
    for (int64_t i = 0; i < RN; ++i) preset += mask[i] != 0;
    p = count_plan(ctx, c1, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t);
    ok = p != NULL && preset > 0;
    for (int launch = 1; ok && launch <= 50; ++launch) {
        ok = eg_launch(ctx, p, NULL) == EG_OK && counters_of(ctx, p, &c, NULL, 0, &n_mix) == EG_OK;
        summed += c.finished;
    }
    for (int64_t i = 0; i < RN; ++i) masked += mask[i] != 0;
    check(ok && masked == RN && summed == RN - preset,
          "eg_plan_counters: samples masked before the first launch are not counted; the 50 per-launch figures add up to the rest");
    eg_plan_free(ctx, p);

    count_inputs(k, limit, mask);
    memset(mask, 0, sizeof(mask));
    p = count_plan(ctx, c1, EG_STRUCTURE_HOST_SERIAL, k, limit, mask, t);
    eg_graph* g = NULL;
    ok = p != NULL && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    for (int replay = 1; ok && replay <= 3; ++replay)
        ok = eg_graph_launch(ctx, g) == EG_OK && counters_of(ctx, p, &c, NULL, 0, &n_mix) == EG_OK &&
             c.finished == count_at_most(limit, replay) - count_at_most(limit, replay - 1);
    check(ok, "eg_plan_counters: each replay of a recorded launch reads the samples that replay finished");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, p);

    int64_t word = 2;
    struct tensor tw;
    eg_plane* pw = wrap(ctx, &tw, &word, 1, kDLInt, 64);
    count_inputs(k, limit, mask);
    memset(mask, 0, sizeof(mask));
    p = count_plan(ctx, ua, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t);
    ok = p != NULL && pw != NULL && counters_of(ctx, p, &c, NULL, 0, &n_mix) == EG_OK && c.finished == 0 && c.steps == 0;
    check(ok, "eg_plan_counters: an unbound steps word of a fresh AUTO plan reads 0");
    ok = ok && bind_steps(ctx, p, pw) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && counters_of(ctx, p, &c, NULL, 0, &n_mix) == EG_OK;
    for (int64_t i = 0; ok && i < RN; ++i) ok = k[i] == (limit[i] < 2.0 ? limit[i] : 2.0);
    check(ok && c.steps == 2 && c.finished == count_at_most(limit, 2.0),
          "a bound steps word: a plain launch steps every sample by the caller's 2, and the counters read it back");
    word = 5;
    ok = eg_launch(ctx, p, NULL) == EG_OK && counters_of(ctx, p, &c, NULL, 0, &n_mix) == EG_OK && c.steps == 5 &&
         c.finished == count_at_most(limit, 7.0) - count_at_most(limit, 2.0);
    check(ok, "a bound steps word is read at each launch (5 more steps: this launch finished limit in (2, 7])");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, pw);

    int64_t two[2] = { 1, 1 };
    struct tensor t2;
    eg_plane* p2 = wrap(ctx, &t2, two, 2, kDLInt, 64);
    p = count_plan(ctx, ua, EG_STRUCTURE_HOST_SERIAL, k, limit, mask, t);
    ok = p != NULL && p2 != NULL && bind_steps(ctx, p, p2) == EG_BAD_REQUEST && reason_has(ctx, "one cell");
    check(ok, "a steps word of two cells refused BAD_REQUEST by name");
    eg_plane_free(ctx, p2);
    int64_t ro = 1;
    struct tensor tr;
    eg_plane* pr = NULL;
    tensor_init(&tr, &ro, 1, 64);
    tensor_as(&tr, kDLInt, 64);
    tr.managed.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
    eg_plane_wrap(ctx, &tr.managed, &pr);
    ok = p != NULL && pr != NULL && bind_steps(ctx, p, pr) == EG_BAD_REQUEST && reason_has(ctx, "read-only");
    check(ok, "a read-only steps word refused BAD_REQUEST (the runner writes it)");
    eg_plane_free(ctx, pr);
    struct tensor tf;
    eg_plane* pf = wrap(ctx, &tf, k, 1, kDLFloat, 64);
    ok = p != NULL && pf != NULL && bind_steps(ctx, p, pf) == EG_BAD_REQUEST;
    check(ok, "a steps word of another element type refused BAD_REQUEST");
    eg_plane_free(ctx, pf);
    eg_plan_free(ctx, p);

    p = NULL;
    double x[4] = { 0 }, y[4] = { 0 };
    const double a = 1.0, b = 0.0;
    struct tensor tx, ty;
    eg_plane *px = wrap(ctx, &tx, x, 4, kDLFloat, 64), *py = wrap(ctx, &ty, y, 4, kDLFloat, 64);
    ok = px && py && plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, 4, 0, NULL, NULL, &p) == EG_OK && bind(ctx, p, py, px, &a, &b) == EG_OK &&
         counters_of(ctx, p, &c, NULL, 0, &n_mix) == EG_OK && c.finished == -1 && c.steps == -1 && n_mix == 0;
    check(ok, "eg_plan_counters: a unit with no finish reads -1 and -1, no mix");
    check(eg_plan_counters(ctx, p, &c, NULL, 0, NULL) == EG_BAD_REQUEST && reason_has(ctx, "n_mix is NULL") &&
              eg_plan_counters(ctx, p, NULL, NULL, 0, &n_mix) == EG_BAD_REQUEST && eg_plan_counters(ctx, NULL, &c, NULL, 0, &n_mix) == EG_BAD_REQUEST,
          "eg_plan_counters: n_mix NULL, out NULL and a NULL plan refused BAD_REQUEST");
    c.struct_size = 2;
    check(eg_plan_counters(ctx, p, &c, NULL, 0, &n_mix) == EG_BAD_REQUEST
            && refused_size(ctx, "eg_plan_counters", 2, sizeof(c)),
        "eg_plan_counters: a struct of another size refused BAD_REQUEST naming "
        "both sizes");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, py);
    eg_unit_free(ctx, c1);
    eg_unit_free(ctx, ua);
    eg_unit_free(ctx, axpb);
}

/* eg_run over a bound steps word writes its budgets there as into its own: the planes and the counters agree. */
static void check_counters_run(eg_ctx* ctx) {
    static double k[RN], limit[RN], k_own[RN];
    static unsigned char mask[RN];
    eg_unit* ua = NULL;
    check(load(ctx, "countA", 0xF1, &ua) == EG_OK, "eg_unit_load countA for a run over a bound steps word");
    if (ua == NULL) return;
    int64_t steps_seen[2] = { -1, -1 };
    int ok = 1;
    for (int bound = 0; bound < 2; ++bound) {
        struct tensor t[3], tw;
        int64_t word64 = 7;
        int32_t word32 = 7;
        eg_plane* pw = wrap(ctx, &tw, index_bits == 32 ? (void*)&word32 : (void*)&word64, 1, kDLInt, (uint8_t)index_bits);
        count_inputs(k, limit, mask);
        memset(mask, 0, sizeof(mask));
        eg_plan* p = count_plan(ctx, ua, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t);
        eg_runner* r = NULL;
        const struct eg_runner_desc d = runner_desc(&p, 1, 1000);
        struct eg_run_report rep;
        memset(&rep, 0, sizeof(rep));
        rep.struct_size = sizeof(rep);
        struct eg_plan_counters c;
        ok = ok && p && pw && (!bound || bind_steps(ctx, p, pw) == EG_OK) && eg_runner_new(ctx, &d, &r) == EG_OK && eg_run(ctx, r, &rep) == EG_OK &&
             counters_of(ctx, p, &c, NULL, 0, &(int32_t){ 0 }) == EG_OK && c.finished == RN && rep.finished == RN && (!bound || (index_bits == 32 ? word32 : word64) == c.steps);
        steps_seen[bound] = c.steps;
        if (!bound) memcpy(k_own, k, sizeof(k));
        else ok = ok && memcmp(k, k_own, sizeof(k)) == 0;
        eg_runner_free(ctx, r);
        eg_plan_free(ctx, p);
        eg_plane_free(ctx, pw);
    }
    check(ok && steps_seen[0] > 0 && steps_seen[0] == steps_seen[1],
          "eg_run over a caller-bound steps word: the planes, the last budget and the finished count equal the run over eagle's own word");
    eg_unit_free(ctx, ua);
}

/* One run of a finishing unit to done over the count inputs: its planes in k, its finished counter and the report's count. */
static int run_finishing(eg_ctx* ctx, eg_unit* unit, double* k, int64_t* counter, int64_t* reported) {
    static double limit[RN];
    static unsigned char mask[RN];
    struct tensor t[3];
    count_inputs(k, limit, mask);
    eg_plan* p = unit ? count_plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t) : NULL;
    eg_runner* r = NULL;
    const struct eg_runner_desc d = runner_desc(&p, 1, 1000);
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    struct eg_plan_counters c;
    const int ok = p && eg_runner_new(ctx, &d, &r) == EG_OK && eg_run(ctx, r, &rep) == EG_OK && counters_of(ctx, p, &c, NULL, 0, &(int32_t){ 0 }) == EG_OK;
    *counter = ok ? c.finished : -1;
    *reported = ok ? rep.finished : -1;
    eg_runner_free(ctx, r);
    eg_plan_free(ctx, p);
    return ok;
}

/* The finished counter is a count of samples, read and set at the width its slot states: uint32 or uint64. A uint32 counter limits a plan
 * to 2^32 - 1 samples whatever the address width; a uint64 counter is refused in a unit of 4-byte addresses, which counts no more. */
static void check_finish_counter_widths(eg_ctx* ctx) {
    static double k_narrow[RN], k_wide[RN], k_other[RN];
    eg_unit *narrow = NULL, *wide = NULL, *other = NULL;
    int64_t counter_narrow = 0, counter_wide = 0, reported_narrow = 0, reported_wide = 0;
    const int loaded = load(ctx, "count1", 0xD1, &narrow) == EG_OK && load_from(ctx, wide_library(), "count1", 0xD1, &wide) == EG_OK;
    const int ran = loaded && run_finishing(ctx, narrow, k_narrow, &counter_narrow, &reported_narrow) && run_finishing(ctx, wide, k_wide, &counter_wide, &reported_wide);
    check(ran && memcmp(k_narrow, k_wide, sizeof(k_narrow)) == 0 && counter_wide == counter_narrow && reported_wide == reported_narrow && reported_wide > 0,
        "a unit of 8-byte addresses counts finished samples in its uint64 counter: the planes, the counter and the report equal the "
        "unit of 4-byte addresses'");
    eg_plan* big = NULL;
    check(wide && plan(ctx, wide, EG_STRUCTURE_HOST_TEAM, (int64_t)1 << 32, 0, NULL, NULL, &big) == EG_OK && big != NULL,
        "a plan of a finishing unit of 8-byte addresses counts 2^32 samples: its uint64 finished counter holds them");
    eg_plan_free(ctx, big);
    big = NULL;
    check(narrow && plan(ctx, narrow, EG_STRUCTURE_HOST_TEAM, (int64_t)1 << 32, 0, NULL, NULL, &big) == EG_BAD_REQUEST && big == NULL
            && reason_has(ctx, "32-bit finished counter"),
        "a plan of 2^32 samples of a finishing unit of 4-byte addresses is refused BAD_REQUEST naming its uint32 finished counter");
    int64_t counter_other = 0, reported_other = 0;
    check(load_from(ctx, wide_library(), "count1_counter_other", 0x7D, &other) == EG_OK && other != NULL
            && run_finishing(ctx, other, k_other, &counter_other, &reported_other) && memcmp(k_other, k_narrow, sizeof(k_other)) == 0
            && counter_other == counter_narrow && reported_other == reported_narrow,
        "a uint32 finished counter in a unit of 8-byte addresses loads and runs: the planes, the counter and the report equal the unit "
        "of 4-byte addresses'");
    big = NULL;
    check(other && plan(ctx, other, EG_STRUCTURE_HOST_TEAM, (int64_t)1 << 32, 0, NULL, NULL, &big) == EG_BAD_REQUEST && big == NULL
            && reason_has(ctx, "32-bit finished counter"),
        "a plan of 2^32 samples of a unit of 8-byte addresses with a uint32 finished counter is refused BAD_REQUEST naming the counter");
    eg_unit_free(ctx, other);
    other = NULL;
    check(load(ctx, "count1_counter_other", 0x7D, &other) == EG_BAD_REQUEST && other == NULL && reason_has(ctx, "'finished'")
            && reason_has(ctx, "8-byte addresses"),
        "a uint64 finished counter in a unit of 4-byte addresses is refused BAD_REQUEST naming the counter slot and the width");
    eg_unit_free(ctx, narrow);
    eg_unit_free(ctx, wide);
}

/* The units whose steps word and class planes are int32 (the width a unit states for an index) run every row of the AUTO steps,
 * the counters and the SEGMENTED groups to the results the int64 units give, each against the same reference; a steps plane of
 * the other width is refused naming the slot. */
static void check_index32_control_planes(eg_ctx* ctx) {
    const char* int64_library = library_path;
    library_path = index32_library();
    index_bits = 32;
    row_prefix = "int32 control planes: ";
    check_auto(ctx);
    check_auto_several_active(ctx);
    check_counters_run(ctx);
    check_auto_look(ctx);
    check_segmented_runner(ctx);
    check_segmented_drift(ctx);
    eg_unit* ua = NULL;
    static double k[RN], limit[RN];
    static unsigned char mask[RN];
    struct tensor t[3], tw;
    int64_t wide = 7;
    count_inputs(k, limit, mask);
    eg_plan* p = load(ctx, "countA", 0xF1, &ua) == EG_OK ? count_plan(ctx, ua, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t) : NULL;
    eg_plane* pw = wrap(ctx, &tw, &wide, 1, kDLInt, 64);
    check(p && pw && bind_steps(ctx, p, pw) == EG_BAD_REQUEST && reason_has(ctx, "slot 4 ('steps'): dtype (code 0, bits 64) is not the slot's"),
        "an int64 plane bound at an int32 steps slot is refused BAD_REQUEST naming the slot");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, pw);
    eg_unit_free(ctx, ua);
    row_prefix = "";
    index_bits = 64;
    library_path = int64_library;
}

/* The mix counters of a two-group AUTO unit, eagle's and the caller's. */
static void check_counters_mix(eg_ctx* ctx) {
    static double k[RN], limit[RN];
    static unsigned char mask[RN];
    eg_unit* um = NULL;
    check(load(ctx, "mix2", 0xBA, &um) == EG_OK, "eg_unit_load mix2 (two AUTO dispatch groups)");
    if (um == NULL) return;
    struct tensor t[3];
    count_inputs(k, limit, mask);
    memset(mask, 0, sizeof(mask));
    uint32_t want[5] = { 0, 0, 0, 0, 0 };    /* group a: limit < 6, >= 6; group b: limit mod 3 */
    for (int64_t i = 0; i < RN; ++i) {
        ++want[limit[i] >= 6.0 ? 1 : 0];
        ++want[2 + (int64_t)limit[i] % 3];
    }
    eg_plan* p = count_plan(ctx, um, EG_STRUCTURE_HOST_TEAM, k, limit, mask, t);
    struct eg_plan_counters c;
    uint32_t mix[5] = { 9, 9, 9, 9, 9 };
    int32_t n_mix = -1;
    int ok = p != NULL && eg_launch(ctx, p, NULL) == EG_OK && counters_of(ctx, p, &c, mix, 0, &n_mix) == EG_OK && n_mix == 5 && mix[0] == 9;
    check(ok, "eg_plan_counters: mix_cap 0 reports the count (2 + 3) and writes nothing");
    ok = p != NULL && counters_of(ctx, p, &c, mix, 4, &n_mix) == EG_BAD_REQUEST && n_mix == 5 && reason_has(ctx, "mix_cap 4") && mix[0] == 9;
    check(ok, "eg_plan_counters: mix_cap below the count refused BAD_REQUEST, the count still reported, nothing written");
    ok = p != NULL && counters_of(ctx, p, &c, mix, 5, &n_mix) == EG_OK && n_mix == 5 && memcmp(mix, want, sizeof(want)) == 0 &&
         c.finished == count_at_most(limit, 1.0);
    check(ok, "eg_plan_counters: the two groups' mix counters, concatenated in group order, equal the counts of the branch choices");
    ok = p != NULL && counters_of(ctx, p, &c, NULL, 5, &n_mix) == EG_BAD_REQUEST && reason_has(ctx, "mix is NULL");
    check(ok, "eg_plan_counters: a NULL mix with mix_cap > 0 refused BAD_REQUEST");
    eg_plan_free(ctx, p);

    /* the second group's counters bound by the caller: read from there, and the launch fills them (eagle zeroes only its own) */
    uint32_t own_b[3] = { 100, 100, 100 };
    struct tensor tb;
    eg_plane* pb = wrap(ctx, &tb, own_b, 3, kDLUInt, 32);
    count_inputs(k, limit, mask);
    memset(mask, 0, sizeof(mask));
    p = count_plan(ctx, um, EG_STRUCTURE_HOST_SERIAL, k, limit, mask, t);
    const int32_t slot = 5;
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 1;
    d.plane_slots = &slot;
    d.planes = &pb;
    ok = p != NULL && pb != NULL && eg_bind(ctx, p, &d) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK &&
         counters_of(ctx, p, &c, mix, 5, &n_mix) == EG_OK && mix[0] + mix[1] == (uint32_t)RN && mix[2] == own_b[0] && mix[3] == own_b[1] &&
         mix[4] == own_b[2] && own_b[0] + own_b[1] + own_b[2] == 300u + RN;
    check(ok, "eg_plan_counters reads a caller-bound mix counter from the caller's plane");
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, pb);
    eg_unit_free(ctx, um);
}

static void check_counters(eg_ctx* ctx) {
    check_counters_finished(ctx);
    check_counters_run(ctx);
    check_counters_mix(ctx);
}

/* A launch writes each cell as the reduction over the samples it RAN: a prefix set of live count 8, then 3, 0 and 5, over a SUM cell of
 * rows of 4, gives the sum of the first count samples each time (the identity 0 for none), never the cell's old value or a stale row. */
static void check_cell_rows(eg_ctx* ctx) {
    enum { N = 8 };
    eg_unit* unit = NULL;
    check(load(ctx, "prefixsum", 0xBC, &unit) == EG_OK, "eg_unit_load prefixsum (a prefix set with a SUM cell of rows of 4)");
    if (unit == NULL) return;
    double x[N], tot = 0.0;
    uint32_t count = 0;
    for (int i = 0; i < N; ++i) x[i] = (double)(i + 1);
    struct tensor tt, tx, tc;
    eg_plane *pt = wrap(ctx, &tt, &tot, 1, kDLFloat, 64), *px = wrap(ctx, &tx, x, N, kDLFloat, 64), *pc = wrap(ctx, &tc, &count, 1, kDLUInt, 32);
    const int32_t slots[3] = { 0, 2, 3 };
    eg_plane* planes[3] = { pt, px, pc };
    struct eg_bind_desc bd;
    memset(&bd, 0, sizeof(bd));
    bd.struct_size = sizeof(bd);
    bd.n_planes = 3;
    bd.plane_slots = slots;
    bd.planes = planes;
    const uint32_t counts[5] = { 8, 3, 0, 5, 0 };
    for (int si = 0; si < 2; ++si) {
        eg_plan* p = NULL;
        int ok = pt && px && pc && plan(ctx, unit, si == 0 ? EG_STRUCTURE_HOST_SERIAL : EG_STRUCTURE_HOST_TEAM, N, 0, NULL, NULL, &p) == EG_OK &&
                 eg_bind(ctx, p, &bd) == EG_OK;
        for (int k = 0; ok && k < 5; ++k) {
            count = counts[k];
            tot = 9.0;    /* what the cell held: never part of the result */
            double want = 0.0;
            for (uint32_t i = 0; i < count; ++i) want += x[i];
            ok = eg_launch(ctx, p, NULL) == EG_OK && tot == want;
            if (!ok) printf("      count %u: cell %.17g, want %.17g\n", count, tot, want);
        }
        check(ok, si == 0 ? "a SUM cell over a prefix set of live count 8, 3, 0, 5, 0 (SERIAL): the sum of the samples that ran, 0 for none"
                          : "a SUM cell over a prefix set of live count 8, 3, 0, 5, 0 (TEAM): the sum of the samples that ran, 0 for none");
        eg_plan_free(ctx, p);
    }
    eg_plane_free(ctx, pt), eg_plane_free(ctx, px), eg_plane_free(ctx, pc);
    eg_unit_free(ctx, unit);
}

/* ---- named plane axes ------------------------------------------------------------ */

/* A unit that states named axes (static extents 2, 3, 4, 5) on a PLANE_OUT, a PLANE_IN, a WIDE_IN and a LOOKUP slot loads, and eg_bind
   holds each plane to its slot's stated extent: the exact plane binds, one of another extent is refused naming the stated one. */
static void check_plane_axes_roles(eg_ctx* ctx) {
    static const char* const roles[4] = { "PLANE_OUT", "PLANE_IN", "WIDE_IN", "LOOKUP" };
    static double data[8];
    eg_unit* unit = NULL;
    eg_plan* p = NULL;
    const int loaded = load(ctx, "ax_all", 0xF3, &unit) == EG_OK && plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, 8, 0, NULL, NULL, &p) == EG_OK;
    check(loaded, "plane axes: a unit stating axes on a PLANE_OUT, a PLANE_IN, a WIDE_IN and a LOOKUP slot loads and plans");
    for (int slot = 0; loaded && slot < 4; ++slot) {
        struct tensor tgood, tbad;
        char want[64];
        snprintf(want, sizeof(want), "the unit's named axis has %d", slot + 2);
        eg_plane *good = wrap(ctx, &tgood, data, slot + 2, kDLFloat, 64), *bad = wrap(ctx, &tbad, data, slot + 3, kDLFloat, 64);
        const int32_t slots[1] = { slot };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        bd.n_planes = 1;
        bd.plane_slots = slots;
        eg_plane* planes[1] = { bad };
        bd.planes = planes;
        const int refused = bad && eg_bind(ctx, p, &bd) == EG_BAD_REQUEST && reason_has(ctx, want);
        planes[0] = good;
        const int accepted = good && eg_bind(ctx, p, &bd) == EG_OK;
        char name[160];
        snprintf(name, sizeof(name), "plane axes: a %s slot binds a plane of its stated extent %d and refuses one of %d, naming the stated extent",
                 roles[slot], slot + 2, slot + 3);
        check(refused && accepted, name);
        eg_plane_free(ctx, good);
        eg_plane_free(ctx, bad);
    }
    eg_plan_free(ctx, p);
    eg_unit_free(ctx, unit);
}

/* Axes stated on a slot of another role are refused NOT_WRITTEN naming the slot; a record that contradicts itself (a slot the unit does
   not have, no axis, no labels, no extents) and a slot that states its axes twice are refused BAD_REQUEST by name. */
static void check_plane_axes_refusals(eg_ctx* ctx) {
    static const struct { const char* name; uint8_t byte; eg_status status; const char* stem; const char* what; } rows[] = {
        { "ax_uniform", 0xF4, EG_NOT_WRITTEN, "named plane axes on slot 'a'", "axes on a UNIFORM slot" },
        { "ax_badslot", 0xF5, EG_BAD_REQUEST, "plane axes of slot 9", "axes of a slot the unit does not have" },
        { "ax_noaxis", 0xF6, EG_BAD_REQUEST, "plane axes of slot 0", "a record of no axis" },
        { "ax_nolabels", 0xF7, EG_BAD_REQUEST, "plane axes of slot 0", "a record without labels" },
        { "ax_noextents", 0xF8, EG_BAD_REQUEST, "plane axes of slot 0", "a record without extents" },
        { "ax_twice", 0xF9, EG_BAD_REQUEST, "states the axes of slot 'axo' twice", "a slot that states its axes twice" },
    };
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        eg_unit* unit = NULL;
        char name[160];
        snprintf(name, sizeof(name), "plane axes: %s is refused at load with %s by name", rows[i].what,
                 rows[i].status == EG_NOT_WRITTEN ? "NOT_WRITTEN" : "BAD_REQUEST");
        check(load(ctx, rows[i].name, rows[i].byte, &unit) == rows[i].status && reason_has(ctx, rows[i].stem), name);
        eg_unit_free(ctx, unit);
    }
}

/* ---- groups ----------------------------------------------------------------------- */

/* A unit that states a group loads once per membership kind (COUNT with two scratch planes, AXES over a sample axis of static and of run-time
   extent, KEY with and without a stated bound). A COUNT, AXES or KEY unit launches on the host: its entry is called over a range of GROUPS and
   every lane is written by its own group (see check_group_launch and check_group_key_launch); a KEY unit is refused on the device,
   NOT_WRITTEN, naming the unit. */
static void check_group_accepted(eg_ctx* ctx) {
    static const struct { const char* name; uint8_t byte; const char* what; int keyed; } rows[] = {
        { "grp_count", 0x41, "COUNT of 8 lanes with two scratch planes", 0 },
        { "grp_axes", 0x42, "AXES over a sample axis of extent 4 with a scratch plane", 0 },
        { "grp_axes_rt", 0x43, "AXES over a run-time sample axis, no scratch", 0 },
        { "grp_key", 0x44, "KEY with a stated bound of 16 and a scratch plane", 1 },
        { "grp_key_open", 0x45, "KEY with no stated bound, no scratch", 1 },
    };
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        eg_unit* unit = NULL;
        eg_plan* p = NULL;
        char name[160];
        snprintf(name, sizeof(name), "group: a unit with membership %s loads", rows[i].what);
        const int loaded = load(ctx, rows[i].name, rows[i].byte, &unit) == EG_OK && unit != NULL;
        check(loaded, name);
        if (rows[i].keyed) {
            snprintf(name, sizeof(name), "group: a host plan of the %s unit is made", rows[i].name);
            check(loaded && plan(ctx, unit, EG_STRUCTURE_HOST_SERIAL, 8, 0, NULL, NULL, &p) == EG_OK && p != NULL, name);
            eg_plan_free(ctx, p);
            p = NULL;
        }
        eg_unit_free(ctx, unit);
    }
}

/* Launch a group unit over n samples on `structure`, the groups in `n_parts` partitions (0: the whole range), into y (the plane the fixture
   entries write); returns the launch status. */
static eg_status group_run(eg_ctx* ctx, eg_unit* unit, eg_structure structure, int64_t n, int64_t n_parts, const int64_t* base,
                           const int64_t* count, double* x, int32_t* key, double* y) {
    struct tensor tx, tk, ty;
    eg_plane* px = wrap(ctx, &tx, x, n, kDLFloat, 64);
    eg_plane* pk = wrap(ctx, &tk, key, n, kDLInt, 32);
    eg_plane* py = wrap(ctx, &ty, y, n, kDLFloat, 64);
    const double u = 0.0;
    eg_plan* p = NULL;
    uint64_t tiles = 0;
    eg_status s = px && pk && py ? plan(ctx, unit, structure, n, n_parts, base, count, &p) : EG_FAULT;
    if (s == EG_OK) {
        const int32_t plane_slots[3] = { 0, 1, 2 }, uniform_slots[1] = { 3 };
        eg_plane* const planes[3] = { px, pk, py };
        const eg_value_kind kinds[1] = { EG_VALUE_REAL };
        const eg_value values[1]     = { { .r = u } };
        struct eg_bind_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_planes = 3;
        d.n_uniforms = 1;
        d.plane_slots = plane_slots;
        d.planes = planes;
        d.uniform_slots = uniform_slots;
        d.uniform_kinds  = kinds;
        d.uniform_values = values;
        s = eg_bind(ctx, p, &d);
    }
    if (s == EG_OK) s = eg_launch(ctx, p, &tiles);
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, py);
    eg_plan_free(ctx, p);
    return s;
}

/* The accepted group units RUN: the entry is called over groups, the runtime computes the groups from the launch's samples (a partial last
   group of a COUNT unit, a leading or a trailing spanned axis) and every lane holds the value of its own group. Oracle: the value each
   lane must hold, computed here from the lane's position (1000 * its group + its group's lanes); a launch whose samples the static axes do
   not divide, and a partition past the groups, are refused BAD_REQUEST by name. */
static void check_group_launch(eg_ctx* ctx) {
    static const struct { const char* name; uint8_t byte; int64_t n; int kind; } rows[] = {
        { "grp_count", 0x41, 24, 0 }, { "grp_count", 0x41, 19, 0 }, { "grp_count", 0x41, 5, 0 },
        { "grp_axes", 0x42, 24, 1 },  { "grp_axes_rt", 0x43, 24, 2 },
    };
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        eg_unit* unit = NULL;
        const int64_t n = rows[i].n;
        const int loaded = load(ctx, rows[i].name, rows[i].byte, &unit) == EG_OK;
        for (int s = 0; loaded && s < 2; ++s) {
            double x[32] = { 0 }, y[32];
            int32_t key[32] = { 0 };
            int ok = 1;
            for (int64_t l = 0; l < n; ++l) y[l] = -1.0;
            ok = group_run(ctx, unit, structures[s], n, 0, NULL, NULL, x, key, y) == EG_OK;
            for (int64_t l = 0; ok && l < n; ++l) {
                const double want = rows[i].kind == 0 ? 1000.0 * (double)(l / 8) + (double)(n - l / 8 * 8 < 8 ? n - l / 8 * 8 : 8)
                                    : rows[i].kind == 1 ? 1000.0 * (double)(l / 4) + 4.0
                                                        : 1000.0 * (double)(l % 4) + (double)(n / 4);
                ok = y[l] == want;
            }
            char what[160];
            snprintf(what, sizeof(what), "group: %s over %lld samples on structure %d writes every lane from its own group", rows[i].name,
                     (long long)n, s);
            check(ok, what);
        }
        if (loaded && rows[i].kind == 0 && n == 24) {
            /* the groups in two partitions: the range the partitions share is the 3 groups, not the 24 samples */
            double x[32] = { 0 }, y[32];
            int32_t key[32] = { 0 };
            const int64_t base[2] = { 0, 1 }, count[2] = { 1, 2 }, past[1] = { 3 }, one[1] = { 1 };
            for (int l = 0; l < 32; ++l) y[l] = -1.0;
            int ok = group_run(ctx, unit, EG_STRUCTURE_HOST_TEAM, n, 2, base, count, x, key, y) == EG_OK;
            for (int64_t l = 0; ok && l < n; ++l) ok = y[l] == 1000.0 * (double)(l / 8) + 8.0;
            check(ok, "group: two partitions of the groups of grp_count together write every lane");
            check(group_run(ctx, unit, EG_STRUCTURE_HOST_TEAM, n, 1, past, one, x, key, y) == EG_BAD_REQUEST && reason_has(ctx, "the groups [0, 3)"),
                  "group: a partition past the groups is refused BAD_REQUEST, naming the range of groups");
        }
        if (loaded && rows[i].kind == 1) {
            double x[32] = { 0 }, y[32] = { 0 };
            int32_t key[32] = { 0 };
            check(group_run(ctx, unit, EG_STRUCTURE_HOST_SERIAL, 18, 0, NULL, NULL, x, key, y) == EG_BAD_REQUEST &&
                      reason_has(ctx, "is not a whole number of the 4 lanes its static sample axes hold"),
                  "group: a launch of samples the static sample axes do not divide is refused BAD_REQUEST by name");
        }
        eg_unit_free(ctx, unit);
    }
}

/* A KEY unit runs a group per key over the lanes of that key in sample order. Oracle (computed here from the keys alone, one pass per key in lane
   order): lane l of a key's run gets 1000 * (the fold f = 3 * f + x over the run up to l) + the run's sum of x. A key no lane holds is an empty
   group. A key outside [0, key_bound) is refused with the sort's message, and a run longer than max_size by name, before any body runs. */
static int key_group_matches(const double* x, const int32_t* key, int64_t n, const double* y) {
    double fold[8] = { 0 }, total[8] = { 0 }, want[32];
    for (int64_t l = 0; l < n; ++l) total[key[l]] += x[l];
    for (int64_t l = 0; l < n; ++l) {
        fold[key[l]] = 3.0 * fold[key[l]] + x[l];
        want[l] = 1000.0 * fold[key[l]] + total[key[l]];
    }
    for (int64_t l = 0; l < n; ++l)
        if (y[l] != want[l]) return 0;
    return 1;
}

static void check_group_key_launch(eg_ctx* ctx) {
    eg_unit *unit = NULL, *small = NULL;
    check(load(ctx, "grp_key", 0x44, &unit) == EG_OK && load(ctx, "grp_key_small", 0xc8, &small) == EG_OK, "group by key: the units load");
    if (unit == NULL || small == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int64_t n = 21;
    double x[32], y[32];
    int32_t key[32];
    for (int64_t l = 0; l < n; ++l) {
        x[l] = (double)(l % 5 + 1);
        key[l] = (int32_t)((l * 5) % 8 & ~1);    /* keys 0, 2, 4, 6 only: 1, 3, 5, 7 are empty groups */
    }
    for (int s = 0; s < 2; ++s) {
        for (int64_t l = 0; l < n; ++l) y[l] = -1.0;
        const int ok = group_run(ctx, unit, structures[s], n, 0, NULL, NULL, x, key, y) == EG_OK && key_group_matches(x, key, n, y);
        char what[160];
        snprintf(what, sizeof(what), "group by key: %lld samples on structure %d: every lane holds the fold and the sum of its key's run in sample order", (long long)n, s);
        check(ok, what);
    }
    const int64_t base[2] = { 0, 5 }, count[2] = { 5, 3 };
    for (int64_t l = 0; l < n; ++l) y[l] = -1.0;
    check(group_run(ctx, unit, EG_STRUCTURE_HOST_TEAM, n, 2, base, count, x, key, y) == EG_OK && key_group_matches(x, key, n, y),
          "group by key: two partitions of the keys together write every lane");
    key[3] = 9;
    key[7] = -1;
    check(group_run(ctx, unit, EG_STRUCTURE_HOST_SERIAL, n, 0, NULL, NULL, x, key, y) == EG_BAD_REQUEST && reason_has(ctx, "sort: 2 keys are outside [0, 8)"),
          "group by key: keys outside [0, key_bound) are refused BAD_REQUEST with the sort's message");
    for (int64_t l = 0; l < n; ++l) key[l] = 0;
    check(group_run(ctx, small, EG_STRUCTURE_HOST_SERIAL, n, 0, NULL, NULL, x, key, y) == EG_BAD_REQUEST &&
              reason_has(ctx, "the group of key 0 holds 21 lanes, more than the max_size 3 the group states"),
          "group by key: a run longer than max_size is refused BAD_REQUEST by name");
    for (int64_t l = 0; l < n; ++l) key[l] = (int32_t)(l % 8);
    check(group_run(ctx, small, EG_STRUCTURE_HOST_SERIAL, n, 0, NULL, NULL, x, key, y) == EG_OK && key_group_matches(x, key, n, y),
          "group by key: runs of at most max_size lanes launch");
    eg_unit_free(ctx, unit);
    eg_unit_free(ctx, small);
}

/* A plan reads the planes it binds after the caller frees its own references: a KEY group's launch sorts the bound key plane (the
 * plan's own until eg_plan_free) and writes the values the kept handles give; every plane's deleter runs once, at eg_plan_free. */
static void check_group_key_after_caller_free(eg_ctx* ctx) {
    eg_unit* unit = NULL;
    check(load(ctx, "grp_key", 0x44, &unit) == EG_OK, "plan-held planes: the KEY group unit loads");
    if (unit == NULL) return;
    const int64_t n = 21;
    double x[32], y[32];
    int32_t key[32];
    for (int64_t l = 0; l < n; ++l) {
        x[l] = (double)(l % 5 + 1);
        key[l] = (int32_t)((l * 5) % 8 & ~1);
        y[l] = -1.0;
    }
    struct tensor tx, tk, ty;
    eg_plane *px = wrap(ctx, &tx, x, n, kDLFloat, 64), *pk = wrap(ctx, &tk, key, n, kDLInt, 32), *py = wrap(ctx, &ty, y, n, kDLFloat, 64);
    eg_plan* p = NULL;
    eg_status s = px && pk && py ? plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, n, 0, NULL, NULL, &p) : EG_FAULT;
    const int32_t plane_slots[3] = { 0, 1, 2 }, uniform_slots[1] = { 3 };
    eg_plane* const planes[3] = { px, pk, py };
    const eg_value_kind kinds[1] = { EG_VALUE_REAL };
    const eg_value values[1] = { { .r = 0.0 } };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 3;
    d.n_uniforms = 1;
    d.plane_slots = plane_slots;
    d.planes = planes;
    d.uniform_slots = uniform_slots;
    d.uniform_kinds = kinds;
    d.uniform_values = values;
    if (s == EG_OK) s = eg_bind(ctx, p, &d);
    if (s == EG_OK) s = eg_plane_free(ctx, px) == EG_OK && eg_plane_free(ctx, pk) == EG_OK && eg_plane_free(ctx, py) == EG_OK ? EG_OK : EG_FAULT;
    if (s == EG_OK) s = eg_launch(ctx, p, NULL);
    check(s == EG_OK && key_group_matches(x, key, n, y) && tx.deleted + tk.deleted + ty.deleted == 0,
          "plan-held planes: a KEY group launch after the caller freed its key, input and output planes sorts the plan's key plane and "
          "writes every lane's fold; no deleter has run");
    eg_plan_free(ctx, p);
    check(tx.deleted == 1 && tk.deleted == 1 && ty.deleted == 1, "plan-held planes: eg_plan_free runs each freed plane's deleter once");
    eg_unit_free(ctx, unit);
}

/* A group unit's record states the planes it assumes distinct memory (its host text reaches them through restrict pointers). A bind that
   gives two of them, one written, the same or overlapping memory is refused BAD_REQUEST naming the kernel and both parameters; disjoint
   slices of one array pass and the launch writes right values; two planes that are only read may share memory. */
static eg_status distinct_bind(eg_ctx* ctx, eg_unit* unit, double* x, int64_t nx, double* y, int64_t ny, int32_t* key) {
    struct tensor tx, tk, ty;
    eg_plan* p = NULL;
    eg_plane* px = wrap(ctx, &tx, x, nx, kDLFloat, 64);
    eg_plane* pk = wrap(ctx, &tk, key, 16, kDLInt, 32);
    eg_plane* py = wrap(ctx, &ty, y, ny, kDLFloat, 64);
    const double u = 0.0;
    eg_status s = px && pk && py ? plan(ctx, unit, EG_STRUCTURE_HOST_SERIAL, 16, 0, NULL, NULL, &p) : EG_FAULT;
    if (s == EG_OK) {
        const int32_t plane_slots[3] = { 0, 1, 2 }, uniform_slots[1] = { 3 };
        eg_plane* const planes[3] = { px, pk, py };
        const eg_value_kind kinds[1] = { EG_VALUE_REAL };
        const eg_value values[1]     = { { .r = u } };
        struct eg_bind_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_planes = 3;
        d.n_uniforms = 1;
        d.plane_slots = plane_slots;
        d.planes = planes;
        d.uniform_slots = uniform_slots;
        d.uniform_kinds  = kinds;
        d.uniform_values = values;
        s = eg_bind(ctx, p, &d);
    }
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, py);
    eg_plan_free(ctx, p);    /* the planes' tensors live in this frame: the plan releases them before it returns */
    return s;
}

static void check_group_distinct(eg_ctx* ctx) {
    eg_unit *unit = NULL, *reads = NULL;
    check(load(ctx, "grp_distinct", 0x57, &unit) == EG_OK && load(ctx, "grp_distinct_reads", 0x58, &reads) == EG_OK,
          "group distinct: the units that state distinct planes load");
    if (unit == NULL || reads == NULL) return;
    double buf[40];
    int32_t own_key[16] = { 0 };
    for (int k = 0; k < 40; ++k) buf[k] = 0.0;
    check(distinct_bind(ctx, unit, buf, 16, buf, 16, own_key) == EG_BAD_REQUEST &&
              reason_has(ctx, "kernel 'grp_distinct': 'x' and 'y' are the same memory; this kernel needs distinct arrays for them"),
          "group distinct: one array bound to a read and a written plane is refused BAD_REQUEST naming the kernel and both parameters");
    check(distinct_bind(ctx, unit, buf, 16, buf + 8, 16, own_key) == EG_BAD_REQUEST && reason_has(ctx, "are the same memory"),
          "group distinct: two overlapping slices of one array are refused the same way");
    check(distinct_bind(ctx, unit, buf, 16, buf + 16, 16, own_key) == EG_OK,
          "group distinct: two adjacent slices of one array that do not overlap pass");
    check(distinct_bind(ctx, reads, buf, 16, buf + 16, 16, (int32_t*)buf) == EG_OK,
          "group distinct: two planes that are only read may share one array");
    eg_unit_free(ctx, unit);
    eg_unit_free(ctx, reads);
}

/* Every inconsistent group record is refused at load by name: an unknown membership, a count below 1, AXES naming none or an axis the launch
   does not have or a bound that is not the spanned lanes, KEY naming a slot that is not a rank-0 integer plane of the unit, a scratch whose bytes
   are not elements x width or that is larger than the bound or has no bound or a type a scratch never holds, a scratch declared twice, a total
   that is not the sum, a phase count below 1, an operand of another membership (a key slot or a key bound), a KEY key bound below 1, and a group on a unit that has a thread box. */
static void check_group_refusals(eg_ctx* ctx) {
    static const struct { const char* name; uint8_t byte; eg_status status; const char* stem; const char* what; } rows[] = {
        { "grp_unknown", 0x46, EG_NOT_WRITTEN, "unknown membership 7", "an unknown membership" },
        { "grp_count0", 0x47, EG_BAD_REQUEST, "membership COUNT takes count >= 1", "a COUNT of no lanes" },
        { "grp_no_axis", 0x48, EG_BAD_REQUEST, "membership AXES names no sample axis", "AXES naming no axis" },
        { "grp_axis_out", 0x49, EG_BAD_REQUEST, "the sample axis 2, which the launch does not have", "AXES naming an axis outside the launch" },
        { "grp_bound", 0x55, EG_BAD_REQUEST, "max_size 5 is not the 4 lanes", "a bound that is not the spanned lanes" },
        { "grp_key_range", 0x4a, EG_BAD_REQUEST, "key_slot 9, outside the 4 slots", "a KEY slot the unit does not have" },
        { "grp_key_uniform", 0x4b, EG_BAD_REQUEST, "key_slot 3 ('u'), which is not a rank-0 integer PLANE_IN", "a KEY slot that is a UNIFORM" },
        { "grp_key_real", 0x4c, EG_BAD_REQUEST, "key_slot 0 ('x'), which is not a rank-0 integer PLANE_IN", "a KEY slot that is a real plane" },
        { "grp_bytes", 0x4d, EG_BAD_REQUEST, "bytes 63 is not its 8 elements of 8 bytes", "scratch bytes that are not elements x width" },
        { "grp_total", 0x4e, EG_BAD_REQUEST, "scratch_bytes 100 is not the 64 bytes", "a scratch total that is not the sum" },
        { "grp_larger", 0x4f, EG_BAD_REQUEST, "holds 9 values but a group holds at most 8 lanes", "a scratch larger than the size bound" },
        { "grp_unbounded", 0x52, EG_BAD_REQUEST, "needs a size bound of the group", "a scratch with no size bound" },
        { "grp_twice", 0x53, EG_BAD_REQUEST, "is declared twice", "a scratch declared twice" },
        { "grp_bad_dtype", 0x54, EG_NOT_WRITTEN, "a scratch array of wire dtype 3 is not written", "a scratch of a type a scratch never holds" },
        { "grp_phases0", 0x50, EG_BAD_REQUEST, "phases 0 (>= 1)", "a phase count below 1" },
        { "grp_alien", 0x51, EG_BAD_REQUEST, "key_slot 1, an operand of membership KEY", "an operand of another membership" },
        { "grp_key_bound0", 0x6d, EG_BAD_REQUEST, "membership KEY takes key_bound >= 1, got 0", "a KEY group whose key bound is below 1" },
        { "grp_alien_bound", 0x6e, EG_BAD_REQUEST, "key_bound 5, an operand of membership KEY", "a key bound on another membership" },
        { "grp_key_noorder", 0xc9, EG_BAD_REQUEST, "is a KEY order plane whose slot -1 names no slot", "a KEY group that names no order plane" },
        { "grp_alien_order", 0xca, EG_BAD_REQUEST, "states an order or starts slot, operands of membership KEY", "an order slot on another membership" },
        { "grp_planed_out", 0x5c, EG_BAD_REQUEST, "is a PLANE whose slot 9 names no slot (the unit has 5)", "a planed scratch whose slot the unit does not have" },
        { "grp_planed_x", 0x5d, EG_BAD_REQUEST, "is a PLANE whose slot 'x' is not a LOOKUP of the plane's element type", "a planed scratch whose slot is no lookup" },
        { "grp_planed_int", 0x5e, EG_BAD_REQUEST, "is a PLANE whose slot 'scr' is not a LOOKUP of the plane's element type", "a planed scratch whose slot has another element type" },
        { "grp_plane_no_slot", 0xcd, EG_BAD_REQUEST, "is a PLANE whose slot -1 names no slot", "a scratch a target holds in a plane without a made slot" },
        { "grp_host_alien", 0xce, EG_BAD_REQUEST, "realisation 2 of target 'host' is neither LOCAL nor PLANE", "a host realisation the header does not name" },
        { "grp_work_rank1", 0x6b, EG_BAD_REQUEST, "is a WORK array of rank 1 (one scalar per lane: rank 0)", "a work array that is not a scalar per lane" },
        { "grp_work_kind", 0x6c, EG_BAD_REQUEST, "kind 9 is neither AUTHORED nor WORK", "a scratch entry of a kind the header does not name" },
        { "grp_boxed", 0x56, EG_NOT_WRITTEN, "a group on a unit with a thread box is not written", "a group on a unit with a thread box" },
        { "grp_distinct_uniform", 0x59, EG_BAD_REQUEST, "distinct_slots[1] 3 is not a plane slot", "a distinct slot that is a UNIFORM" },
        { "grp_distinct_unordered", 0x5a, EG_BAD_REQUEST, "distinct_slots[1] 0 is not a plane slot above the one before it", "distinct slots out of order" },
    };
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        eg_unit* unit = NULL;
        char name[160];
        snprintf(name, sizeof(name), "group: %s is refused at load with %s by name", rows[i].what, rows[i].status == EG_NOT_WRITTEN ? "NOT_WRITTEN" : "BAD_REQUEST");
        check(load(ctx, rows[i].name, rows[i].byte, &unit) == rows[i].status && unit == NULL && reason_has(ctx, rows[i].stem), name);
        eg_unit_free(ctx, unit);
    }
}

/* A group scratch the runtime holds: eg_plan_new makes the plane, one slice of 8 doubles per group of the launch (a partial last group takes
   its slice too), and the entry reads it through the unit's own slot. Oracle: the values the entry is documented to write (100 * group + rank,
   plus 0.001 times the plane's length: the groups of the launch times 8). A second plan of the unit makes a plane of its own and a plan over
   other lanes one of its own size; a caller that binds the plane's slot is refused by name; every plan is freed with its planes (the leak check
   of the whole run sees a plane left behind). */
static void check_group_scratch_plane(eg_ctx* ctx) {
    eg_unit* unit = NULL;
    check(load(ctx, "grp_planed", 0x5b, &unit) == EG_OK, "group scratch plane: eg_unit_load of a unit whose scratch is a plane");
    if (unit == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int64_t counts[3] = { 24, 19, 5 };
    for (int s = 0; s < 2; ++s)
        for (int i = 0; i < 3; ++i) {
            const int64_t n = counts[i], groups = (n + 7) / 8;
            double x[32] = { 0 }, y[32];
            int32_t key[32] = { 0 };
            for (int l = 0; l < 32; ++l) y[l] = -1.0;
            int ok = group_run(ctx, unit, structures[s], n, 0, NULL, NULL, x, key, y) == EG_OK;
            for (int64_t l = 0; ok && l < n; ++l) {
                const double want = 100.0 * (double)(l / 8) + (double)(l % 8) + 0.001 * (double)(groups * 8);
                ok = y[l] == want;
            }
            char what[160];
            snprintf(what, sizeof(what), "group scratch plane: %lld samples on structure %d: every lane reads its own group's slice of a plane of %lld values",
                     (long long)n, s, (long long)(groups * 8));
            check(ok, what);
        }
    struct tensor tx, tk, ty, ts;
    double x[8] = { 0 }, y[8] = { 0 }, scr[8] = { 0 };
    int32_t key[8] = { 0 };
    eg_plane* px = wrap(ctx, &tx, x, 8, kDLFloat, 64);
    eg_plane* pk = wrap(ctx, &tk, key, 8, kDLInt, 32);
    eg_plane* py = wrap(ctx, &ty, y, 8, kDLFloat, 64);
    eg_plane* ps = wrap(ctx, &ts, scr, 8, kDLFloat, 64);
    eg_plan* p = NULL;
    const double u = 0.0;
    eg_status s = px && pk && py && ps ? plan(ctx, unit, EG_STRUCTURE_HOST_SERIAL, 8, 0, NULL, NULL, &p) : EG_FAULT;
    if (s == EG_OK) {
        const int32_t plane_slots[4] = { 0, 1, 2, 4 }, uniform_slots[1] = { 3 };
        eg_plane* const planes[4] = { px, pk, py, ps };
        const eg_value_kind kinds[1] = { EG_VALUE_REAL };
        const eg_value values[1]     = { { .r = u } };
        struct eg_bind_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d);
        d.n_planes = 4;
        d.n_uniforms = 1;
        d.plane_slots = plane_slots;
        d.planes = planes;
        d.uniform_slots = uniform_slots;
        d.uniform_kinds  = kinds;
        d.uniform_values = values;
        s = eg_bind(ctx, p, &d);
    }
    check(s == EG_BAD_REQUEST && reason_has(ctx, "slot 4 ('scr') is a companion or compensation plane: eagle makes it, do not pass it"),
          "group scratch plane: a caller that binds the slot of the plane is refused BAD_REQUEST by name");
    eg_plane_free(ctx, px);
    eg_plane_free(ctx, pk);
    eg_plane_free(ctx, py);
    eg_plane_free(ctx, ps);
    eg_plan_free(ctx, p);
    check(eg_unit_free(ctx, unit) == EG_OK, "group scratch plane: the unit is freed once its plans are");
}

/* A group whose scratch plane and work array are both held by the runtime: eg_plan_new makes one plane for each, one slice of 8 doubles per group
   of the launch, and the entry reads them through the unit's own slots. Oracle: the values the entry is documented to write (100 * group + rank,
   1000 * group + 2 * rank, and 0.001 times the work plane's length, the groups of the launch times 8). A work array the unit's text holds loads
   too, and the record's total counts both entries. */
static void check_group_work_plane(eg_ctx* ctx) {
    eg_unit *unit = NULL, *local = NULL;
    check(load(ctx, "grp_work", 0x5f, &unit) == EG_OK && load(ctx, "grp_work_local", 0x60, &local) == EG_OK,
          "group work array: eg_unit_load of a unit whose work array is a plane and of one whose work array is local");
    eg_unit_free(ctx, local);
    if (unit == NULL) return;
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_SERIAL, EG_STRUCTURE_HOST_TEAM };
    const int64_t counts[3] = { 24, 19, 5 };
    for (int s = 0; s < 2; ++s)
        for (int i = 0; i < 3; ++i) {
            const int64_t n = counts[i], groups = (n + 7) / 8;
            double x[32] = { 0 }, y[32];
            int32_t key[32] = { 0 };
            for (int l = 0; l < 32; ++l) y[l] = -1.0;
            int ok = group_run(ctx, unit, structures[s], n, 0, NULL, NULL, x, key, y) == EG_OK;
            for (int64_t l = 0; ok && l < n; ++l) {
                const double want = 100.0 * (double)(l / 8) + (double)(l % 8) + 1000.0 * (double)(l / 8) + 2.0 * (double)(l % 8)
                    + 0.001 * (double)(groups * 8);
                ok = y[l] == want;
            }
            char what[160];
            snprintf(what, sizeof(what), "group work array: %lld samples on structure %d: every lane reads its group's slices of the planes of %lld values",
                     (long long)n, s, (long long)(groups * 8));
            check(ok, what);
        }
    check(eg_unit_free(ctx, unit) == EG_OK, "group work array: the unit is freed once its plans are");
}

/* The slots the library makes, as the unit answers them: the list is exactly
   the slots eg_bind refuses by name ("eagle makes it", "eagle passes it",
   "eagle reads it") plus the optional ones it leaves to the caller (AUTO mix
   counters). The oracle is eg_bind itself, run on every slot of the unit with a
   plane the slot would otherwise take; one query, two calls (count, then fill).
 */
static int made_slot_listed(const int32_t* list, int32_t n, int32_t slot)
{
    for (int32_t i = 0; i < n; ++i)
        if (list[i] == slot)
            return 1;
    return 0;
}

static void check_made_slots_of(eg_ctx* ctx, eg_unit* unit, const char* what,
    int32_t want_n, const int32_t* want)
{
    int32_t n = -1, list[16] = { 0 };
    int ok = eg_unit_made_slots(ctx, unit, 0, NULL, &n) == EG_OK && n == want_n
        && n <= 16 && eg_unit_made_slots(ctx, unit, n, list, &n) == EG_OK;
    for (int32_t i = 0; ok && i < want_n; ++i)
        ok = list[i] == want[i];
    char text[200];
    snprintf(text, sizeof(text),
        "unit made slots: %s lists %d slots, in slot order", what, (int)want_n);
    check(ok, text);
    struct tensor t;
    double cell[8]  = { 0 };
    eg_plane* plane = wrap(ctx, &t, cell, 8, kDLFloat, 64);
    eg_plan* p      = NULL;
    int agree       = plane != NULL
        && plan(ctx, unit, EG_STRUCTURE_HOST_SERIAL, 8, 0, NULL, NULL, &p)
            == EG_OK;
    int32_t refused = 0;
    for (int32_t slot = 0; agree && slot < 32; ++slot) {
        struct eg_bind_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size      = sizeof(d);
        d.n_planes         = 1;
        d.plane_slots      = &slot;
        d.planes           = &plane;
        const eg_status st = eg_bind(ctx, p, &d);
        if (st == EG_BAD_REQUEST && reason_has(ctx, "unknown slot"))
            break;
        const int by_library = st == EG_BAD_REQUEST
            && (reason_has(ctx, "eagle makes it")
                || reason_has(ctx, "eagle passes it")
                || reason_has(ctx, "eagle reads it"));
        refused += by_library;
        agree = by_library == made_slot_listed(list, n, slot);
    }
    snprintf(text, sizeof(text),
        "unit made slots: %s: eg_bind refuses exactly the listed slots (%d of "
        "the %d)",
        what, (int)refused, (int)n);
    check(agree && refused == n, text);
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, plane);
}

/* The two targets of a record state their own realisation, and a host plan follows the host's. Oracle: the values the two entries are documented
   to write over groups of 8 lanes: the one over a plane reads its own group's slice of a plane of 8 values per group (100 * group + rank, plus 0.001
   times the plane's length), the one that holds the scratch in its own text writes 1000 * group + the group's size. Either way the slot is eagle's. */
static void check_group_scratch_targets(eg_ctx* ctx) {
    eg_unit *plane = NULL, *local = NULL;
    check(load(ctx, "grp_host_plane", 0xcb, &plane) == EG_OK && load(ctx, "grp_device_plane", 0xcc, &local) == EG_OK,
          "group scratch targets: eg_unit_load of a unit the host planes and one the device planes");
    if (plane == NULL || local == NULL) return;
    const int64_t n = 19, groups = 3;
    double x[32] = { 0 }, planed[32] = { 0 }, own[32] = { 0 };
    int32_t key[32] = { 0 };
    int ok = group_run(ctx, plane, EG_STRUCTURE_HOST_SERIAL, n, 0, NULL, NULL, x, key, planed) == EG_OK
        && group_run(ctx, local, EG_STRUCTURE_HOST_SERIAL, n, 0, NULL, NULL, x, key, own) == EG_OK;
    for (int64_t l = 0; ok && l < n; ++l)
        ok = planed[l] == 100.0 * (double)(l / 8) + (double)(l % 8) + 0.001 * (double)(groups * 8)
            && own[l] == 1000.0 * (double)(l / 8) + (double)(l / 8 < 2 ? 8 : 3);
    check(ok, "group scratch targets: a host plan reads a plane where the host's realisation says PLANE and leaves the slot empty where it says LOCAL");
    const int32_t scratch[1] = { 4 };
    check_made_slots_of(ctx, local, "a unit whose group scratch only the device holds in a plane", 1, scratch);
    check(eg_unit_free(ctx, plane) == EG_OK && eg_unit_free(ctx, local) == EG_OK, "group scratch targets: the units are freed once their plans are");
}

static void check_made_slots(eg_ctx* ctx)
{
    eg_unit *plain = NULL, *planed = NULL, *vw = NULL, *vr = NULL,
            *split = NULL;
    check(load(ctx, "axpb", 0xA1, &plain) == EG_OK
            && load(ctx, "grp_planed", 0x5b, &planed) == EG_OK
            && load(ctx, "vecw", 0xE1, &vw) == EG_OK
            && load(ctx, "vecr", 0xE2, &vr) == EG_OK,
        "unit made slots: the plain, group scratch and stage units load");
    if (plain == NULL || planed == NULL || vw == NULL || vr == NULL)
        return;
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name        = "vecsplit";
    memset(ref.digest, 0xE3, EG_DIGEST_BYTES);
    eg_unit* stages[2] = { vw, vr };
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path        = library_path;
    d.unit        = &ref;
    d.deps        = stages;
    d.n_deps      = 2;
    check(eg_unit_load(ctx, &d, &split) == EG_OK,
        "unit made slots: the split unit loads");
    const int32_t scratch[1] = { 4 };
    check_made_slots_of(ctx, plain, "a plain unit", 0, NULL);
    check_made_slots_of(
        ctx, planed, "a unit whose group scratch is a plane", 1, scratch);
    if (split != NULL) {
        const int32_t none[1] = { 0 };
        check_made_slots_of(ctx, split,
            "a split unit (its team plane is no slot of the source)", 0, none);
    }
    check(eg_unit_made_slots(ctx, plain, 0, NULL, NULL) == EG_BAD_REQUEST
            && reason_has(ctx, "n is NULL"),
        "unit made slots: a NULL count is refused");
    int32_t n = 0, small[1];
    check(eg_unit_made_slots(ctx, planed, 0, NULL, &n) == EG_OK
            && eg_unit_made_slots(ctx, planed, -1, small, &n) == EG_BAD_REQUEST,
        "unit made slots: a negative capacity is refused");
    if (split != NULL)
        eg_unit_free(ctx, split);
    eg_unit_free(ctx, vw);
    eg_unit_free(ctx, vr);
    eg_unit_free(ctx, plain);
    eg_unit_free(ctx, planed);
}

/* The slot table a unit states (eg_unit_slot_names), and a SEGMENTED group whose sweep is one stage of itself over a scratch plane of its own ("dgs"):
 * the plane is no slot of the group, the slots the library makes are the dynamic group "dg"'s, and the run equals "dg"'s and the model's bitwise. */
static int slot_names_are(eg_ctx* ctx, eg_unit* unit, int32_t want_n, const char* const* want) {
    int32_t n = -1;
    const char* names[16] = { NULL };
    int ok = eg_unit_slot_names(ctx, unit, 0, NULL, &n) == EG_OK && n == want_n && n <= 16 && eg_unit_slot_names(ctx, unit, n, names, &n) == EG_OK;
    for (int32_t i = 0; ok && i < want_n; ++i) ok = names[i] != NULL && strcmp(names[i], want[i]) == 0;
    return ok;
}

static int made_slots_are(eg_ctx* ctx, eg_unit* unit, int32_t want_n, const int32_t* want) {
    int32_t n = -1, list[16] = { 0 };
    int ok = eg_unit_made_slots(ctx, unit, 0, NULL, &n) == EG_OK && n == want_n && n <= 16 && eg_unit_made_slots(ctx, unit, n, list, &n) == EG_OK;
    for (int32_t i = 0; ok && i < want_n; ++i) ok = list[i] == want[i];
    return ok;
}

static void check_slot_names(eg_ctx* ctx) {
    static const char* const count_names[4] = { "k", "limit", "mask", "finished" };
    eg_unit* plain = NULL;
    check(load(ctx, "count1", 0xD1, &plain) == EG_OK && slot_names_are(ctx, plain, 4, count_names),
          "unit slot names: a plain unit states its slots by name, in slot order");
    int32_t n = 0;
    const char* one[1];
    check(eg_unit_slot_names(ctx, plain, 0, NULL, NULL) == EG_BAD_REQUEST && reason_has(ctx, "n is NULL"), "unit slot names: a NULL count is refused");
    check(eg_unit_slot_names(ctx, plain, 1, NULL, &n) == EG_BAD_REQUEST && n == 4 && reason_has(ctx, "names is NULL"),
          "unit slot names: NULL names with a capacity is refused, the count still reported");
    check(eg_unit_slot_names(ctx, plain, -1, one, &n) == EG_BAD_REQUEST, "unit slot names: a negative capacity is refused");
    check(eg_unit_slot_names(ctx, plain, 1, one, &n) == EG_BAD_REQUEST && reason_has(ctx, "below the 4 slots"), "unit slot names: a capacity below the count is refused");
    eg_ctx* other = make_ctx();
    check(eg_unit_slot_names(other, plain, 0, NULL, &n) == EG_BAD_REQUEST, "unit slot names: a unit of another context is refused");
    eg_ctx_free(other);

    eg_unit *dk1 = NULL, *dsw = NULL, *dk0 = NULL, *sk1 = NULL, *ssw = NULL, *sk0 = NULL;
    check(load(ctx, "dg__k1", 0xE6, &dk1) == EG_OK && load(ctx, "dg__sweep", 0xE7, &dsw) == EG_OK && load(ctx, "dgs__k1", 0x78, &sk1) == EG_OK &&
              load(ctx, "dgs__sweep", 0x79, &ssw) == EG_OK,
          "eg_unit_load of the dynamic group's members and of the group whose sweep keeps a scratch plane");
    eg_unit* ddeps[2] = { dk1, dsw };
    eg_unit* sdeps[2] = { sk1, ssw };
    check(dk1 && dsw && sk1 && ssw && load_with(ctx, "dg__k0", 0xE5, ddeps, 2, &dk0) == EG_OK && load_with(ctx, "dgs__k0", 0x77, sdeps, 2, &sk0) == EG_OK,
          "eg_unit_load of both groups' first branch units");
    if (dk0 == NULL || sk0 == NULL) return;
    static const char* const group_names[8] = { "k", "limit", "mask", "finished", "dg_offsets", "dg_class", "dg_stale", "pos" };
    static const char* const sweep_names[7] = { "k", "limit", "mask", "finished", "active_map", "active_count", "scr" };
    static const int32_t group_made[4] = { 3, 4, 5, 6 };
    check(slot_names_are(ctx, dk0, 8, group_names) && slot_names_are(ctx, sk0, 8, group_names),
          "unit slot names: the group whose sweep keeps a scratch plane has the slot table of the group without it: the plane has no slot");
    check(slot_names_are(ctx, ssw, 7, sweep_names), "unit slot names: the sweep alone lists the scratch plane it makes for itself, as its last slot");
    check(made_slots_are(ctx, dk0, 4, group_made) && made_slots_are(ctx, sk0, 4, group_made),
          "unit made slots: the scratch plane of a segmented member adds none to the slots the library makes");
    static struct seg_set model, a, b;
    int64_t sorts[16];
    int n_sorts = 0, ran = 0;
    seg_inputs(&model, 1), seg_inputs(&a, 1), seg_inputs(&b, 1);
    const int64_t total = dg_model(model.k, model.limit, model.mask, model.pos, 1000, sorts, &n_sorts);
    eg_runner *ra = NULL, *rb = NULL;
    struct eg_run_report rep_a, rep_b;
    ran = seg_plan(ctx, sk0, &a, 1) && seg_plan(ctx, dk0, &b, 1) && seg_run(ctx, &a, 1000, &ra, &rep_a) == EG_OK && seg_run(ctx, &b, 1000, &rb, &rep_b) == EG_OK;
    check(ran && seg_same(&a, &b, 1) && seg_same(&a, &model, 1) && rep_a.launches == total && rep_b.launches == total,
          "a segmented group whose sweep keeps a scratch plane runs to the end bitwise as the group without it and as the model, planes and positions");
    eg_runner_free(ctx, ra), eg_runner_free(ctx, rb);
    eg_plan_free(ctx, a.plan), eg_plan_free(ctx, b.plan);
    eg_unit* all[7] = { plain, dk0, dk1, dsw, sk0, sk1, ssw };
    for (int i = 0; i < 7; ++i) eg_unit_free(ctx, all[i]);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <fixture> <wrong size> <no size block>\n", argv[0]);
        return 2;
    }
    library_path = argv[1];
    eg_ctx* ctx = make_ctx();
    check(ctx != NULL, "eg_ctx_new host context");
    if (ctx == NULL) return 1;
    device_group = eg_stream_use(ctx, 0) != EG_NOT_WRITTEN;    /* a host context has no stream: BAD_REQUEST with the group built */
    struct eg_ctx_info info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    check(eg_ctx_info(ctx, &info) == EG_OK
            && info.abi_major == EG_DOOR_VERSION_MAJOR && info.device == -1
            && (info.capabilities & EG_CAP_HOST) && info.host_threads >= 1
            && info.struct_size == sizeof(info) && info.platform != NULL
            && strcmp(info.platform, EG_PLATFORM_HOST) == 0
            && info.device_type == kDLCPU && info.reserved0 == 0
            && info.reserved1 == 0,
        "eg_ctx_info: major 3, host only, threads >= 1, platform cpu, device "
        "type kDLCPU, reserved members 0");
    check(eg_host_threads(ctx, 4) == EG_OK && eg_ctx_info(ctx, &info) == EG_OK && info.host_threads == 4,
          "eg_host_threads(4) is in effect for this context");
    check_default_budget_read_once();
    eg_unit* unit = NULL;
    check(load(ctx, "axpb", 0xA1, &unit) == EG_OK && unit != NULL, "eg_unit_load axpb");
    if (unit == NULL) return 1;

    oracle(ctx, unit, 64, 32, "n=64");
    oracle(ctx, unit, 100001, 50000, "n=100001");
    eg_host_threads(ctx, 1);
    oracle(ctx, unit, 100001, 50000, "n=100001 threads=1");
    check_runner(ctx, unit);
    check_step_graph(ctx, unit);
    check_step_positions(ctx, unit);
    check_reorder_threshold(ctx);
    check_weight_row(ctx);
    check_member_id(ctx);
    check_auto_look(ctx);
    check_auto_look_after_caller_free(ctx);
    check_auto_unpriced(ctx);
    check_segmented_members(ctx);
    check_segmented_one_mask(ctx);
    check_whole_scratch(ctx);
    check_typed_scratch(ctx);
    check_segmented_whole_scratch(ctx);
    check_team_stage_cell(ctx);
    check_segmented_runner(ctx);
    check_segmented_drift(ctx);
    check_slot_names(ctx);
    check_segmented_threads();
    check_segmented_masks();
    check_recorded_segmented_and_cells();
    check_active_set(ctx);
    check_auto(ctx);
    check_auto_several_active(ctx);
    check_index32_control_planes(ctx);
    check_finish_counter_widths(ctx);
    check_caller_active_set(ctx);
    check_counters(ctx);
    check_cell_rows(ctx);
    check_slot_kinds(ctx, library_path);
    check_slot_kinds(ctx, wide_library());
    check_mask_dtypes(ctx);
    check_index_sets(ctx);
    check_groups(ctx);
    check_wide(ctx);
    check_wide_flat(ctx);
    check_gather(ctx);
    check_gather_columns(ctx);
    check_plane_axes_roles(ctx);
    check_plane_axes_refusals(ctx);
    check_group_accepted(ctx);
    check_group_launch(ctx);
    check_group_key_launch(ctx);
    check_group_key_after_caller_free(ctx);
    check_group_distinct(ctx);
    check_group_scratch_plane(ctx);
    check_group_work_plane(ctx);
    check_group_scratch_targets(ctx);
    check_made_slots(ctx);
    check_group_refusals(ctx);
    check_gather_table(ctx);
    check_shared(ctx);
    check_box(ctx);
    check_even_split(ctx);
    check_fresh_load(ctx);
    check_unload_outside_lock(ctx);
    check_stage_vector(ctx);
    check_plan_without_host_entry(ctx);
    check_split_partial(ctx);
    check_stage_winners(ctx, library_path, "uint32", 0);
    check_stage_winners(ctx, wide_library(), "uint64", 1);
    check_stage_once(ctx);
    check_stage_keys(ctx);
    check_stage_partial(ctx);
    check_made(ctx);
    check_alloc(ctx, unit);
    check_uniform_conversion(ctx);
    check_unbind(ctx, unit);
    check_unbind_recording(ctx, unit);
    check_launch_allocates_nothing(ctx, unit);
    check_lookup_set_checked(ctx);
    check_clear(ctx, unit);
    check_set_count(ctx, unit);
    check_unit_flags(ctx);
    check_emulated(ctx);
    check_emulated_refusal_words(ctx);
    check_retired_names();
    check_figures(ctx);
    check_reset(ctx);
    if (!device_group) check_no_device_group(ctx);
    check_device_count(ctx);
    check_host_streams(ctx);
    check_host_events(ctx);
    check_scan(ctx);
    check_scan_winner(ctx);
    check_compact(ctx);
    check_order(ctx);
    check_reorder(ctx);
    check_integer_plane_sort(ctx);
    check_integer_plane_round_trip(ctx);
    check_integer_plane_reorder(ctx);
    check_integer_plane_refusals(ctx);
    check_reverse_reorder(ctx);
    check_reverse_scan(ctx);
    check_reverse_intermediate(ctx);
    check_reverse_scan_reorder_in_while(ctx);
    check_reduce_position(ctx);
    check_reverse_reduce(ctx);
    check_reverse_chain(ctx);
    check_cell_position(ctx);

    check_reduce(ctx);
    fft_values(ctx, 0);
    fft_adjoint(ctx, 0);
    fft_in_place(ctx, 0);
    fft_recorded(ctx, 0);
    fft_refusals(ctx, 0);
    check_fft_threads();
    check_conditionals(ctx);
    check_recording_states(ctx);
    check_while_control(ctx);
    check_fork_join(ctx);
    check_record_abort(ctx);
    check_cuda_host_tensor_wrapped(ctx);
    check_graph_describe(ctx);
    check_graph_describe_recording(ctx);
    check_graph_switch(ctx);
    check_runner_graph(ctx);
    {
        eg_unit *c1 = NULL;
        check(load(ctx, "count1", 0xD1, &c1) == EG_OK, "eg_unit_load count1 for the recorded list");
        if (c1 != NULL) {
            eg_host_threads(ctx, 3);
            check_recorded_list(ctx, unit, c1);
            check_fork_launches(ctx, unit);
            check_host_table(ctx, unit);
            check_table_range_plain(ctx, unit);
            check_table_range_refused(ctx, unit);
            check_table_range_threads(ctx, unit);
            check_table_stale_heads(ctx, unit);
            check_table_range_views(ctx, unit);
            check_plan_reads(ctx, unit);
            check_host_node_eager(ctx);
            check_host_node_strided(ctx);
            check_host_node_recorded(ctx, unit);
            check_host_node_structure(ctx, unit);
            check_host_node_context_free();
            check_child_graph_host(ctx);
            check_checked_units(ctx);
            eg_host_threads(ctx, 1);
            eg_unit_free(ctx, c1);
        }
    }
    check_wrap_limits(ctx);
    check_sample_limits(ctx);
    check_struct_sizes(ctx, unit);
    check_every_input_size(ctx, unit);
    check_free_with_graph();
    check_free_with_exports();
    check_callers_code_runs_outside_the_lock();
    check_settings();
    check_door_version();
    check_error_protocol(ctx);
    check_bad_input(ctx, unit);
    check_foreign_handle(ctx, unit);
    check_second_thread(ctx);
    check_launch_amid_rebind(ctx);
    check_unit_churn_amid_launch(ctx, argv[2]);
    {
        eg_ctx* other = make_ctx();
        check(other != NULL, "eg_ctx_new second host context");
        if (other != NULL) check_queued_calls(ctx, other);
        eg_ctx_free(other);
    }
    check_size_block(ctx, argv + 2);
    check_library_info();
    check_fork(ctx);

    check(eg_unit_free(ctx, unit) == EG_OK && eg_ctx_free(ctx) == EG_OK, "eg_unit_free and eg_ctx_free");
    printf("%s: %d check(s) failed\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
