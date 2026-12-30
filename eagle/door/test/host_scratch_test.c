/* SPDX-License-Identifier: Apache-2.0 */

/*
 * The host scratch at the door: a unit whose "host" record does not state the
 * scratch its host functions take is refused at load NOT_WRITTEN as built
 * before, and one whose figure is not the one its library exports is refused
 * BAD_REQUEST naming both; a unit whose bodies keep their values in scratch
 * runs from a thread of 512 KiB of stack under both host structures, and from
 * the host table of its graph, with the main thread's values; and a unit whose
 * scratch reservation the system refuses fails each launch by name, and each
 * table run with EAGLE_HOST_TABLE_NO_SCRATCH, before any body runs. A host
 * record that states no stack, a negative one or one past a host worker's
 * stack is refused at load; a unit stating a stack of 256 KiB is refused by
 * name, running no body, when launched from a thread of 128 KiB, and runs from
 * a thread of 8 MiB, and is refused from a thread of 288 KiB (its stack but not
 * the reserve beside it) and from a signal handler on an alternate stack,
 * whose stack cannot be measured. The table of that unit answers
 * EAGLE_HOST_TABLE_THREAD_STACK from a thread of 128 KiB and runs from one of
 * 8 MiB.
 *
 * Usage: host_scratch_test <fixture_unit library>
 */
#define _POSIX_C_SOURCE 200809L
#define _XOPEN_SOURCE 700 /* sigaltstack */

#include "row_util.h"

#include "eagle/exec/HostTableAbi.h"

#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>

#define N 65536

/* Load and free the unit @p name of the library @p path: the load's status. */
static eg_status load(
    eg_ctx* ctx, const char* path, const char* name, uint8_t digest_byte)
{
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name        = name;
    memset(ref.digest, digest_byte, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size     = sizeof(d);
    d.path            = path;
    d.unit            = &ref;
    eg_unit* unit     = NULL;
    const eg_status s = eg_unit_load(ctx, &d, &unit);
    if (unit != NULL)
        eg_unit_free(ctx, unit);
    return s;
}

static double xa[N], y_main[N], y_short[N];

struct launch {
    eg_ctx* ctx;
    eg_unit* unit;
    eg_structure structure;
    double* y;
    eg_status status;
    char reason[512]; /* the refusal's words, read on the launching thread */
};

/* Plan, bind and launch axpb over x into the launch's y with a = 2 and b = 1.
 */
static void* run_axpb(void* arg)
{
    struct launch* l = arg;
    struct row_tensor ty, tx;
    eg_plane* y = row_plane(l->ctx, &ty, l->y, N, kDLFloat, 64);
    eg_plane* x = row_plane(l->ctx, &tx, xa, N, kDLFloat, 64);
    eg_plan* p  = y && x ? row_plan(l->ctx, l->unit, l->structure, N) : NULL;
    eg_plane* planes[2]          = { y, x };
    const int32_t plane_slots[2] = { 0, 1 }, uniform_slots[2] = { 2, 3 };
    const eg_value_kind kinds[2] = { EG_VALUE_REAL, EG_VALUE_REAL };
    const eg_value values[2]     = { { .r = 2.0 }, { .r = 1.0 } };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 2, d.plane_slots = plane_slots, d.planes = planes;
    d.n_uniforms = 2, d.uniform_slots = uniform_slots, d.uniform_kinds = kinds,
    d.uniform_values = values;
    l->status        = p ? eg_bind(l->ctx, p, &d) : EG_BAD_REQUEST;
    if (l->status == EG_OK)
        l->status = eg_launch(l->ctx, p, NULL);
    size_t len = 0;
    if (l->status != EG_OK
        && eg_error(l->ctx, l->reason, sizeof(l->reason), &len) != EG_OK)
        l->reason[0] = '\0';
    eg_plan_free(l->ctx, p);
    eg_plane_free(l->ctx, x);
    eg_plane_free(l->ctx, y);
    return NULL;
}

/* Runs @p body(@p arg) on a new thread whose stack is a block of exactly
 * @p stack bytes owned here, and joins it: 0 when the thread could not be
 * made. The block is the thread's own because a system may hand a thread
 * that only asks for a size a larger stack left by an earlier thread. */
static int on_thread(void* (*body)(void*), void* arg, size_t stack)
{
    pthread_attr_t attr;
    pthread_t thread;
    void* block = NULL;
    if (posix_memalign(&block, (size_t)sysconf(_SC_PAGESIZE), stack) != 0)
        return 0;
    if (pthread_attr_init(&attr) != 0) {
        free(block);
        return 0;
    }
    const int made = pthread_attr_setstack(&attr, block, stack) == 0
        && pthread_create(&thread, &attr, body, arg) == 0;
    pthread_attr_destroy(&attr);
    if (made)
        pthread_join(thread, NULL);
    free(block);
    return made;
}

static struct launch* g_on_alternate; /* the launch the handler makes */

static void launch_in_handler(int number)
{
    (void)number;
    run_axpb(g_on_alternate);
}

/* Runs the launch @p l from a SIGUSR1 handler on an alternate stack of its own
 * block, outside the stack the system states for this thread: 0 when the
 * alternate stack or the handler could not be set. */
static int on_alternate_stack(struct launch* l)
{
    const size_t bytes = (size_t)1 << 20;
    stack_t alternate, before;
    memset(&alternate, 0, sizeof(alternate));
    alternate.ss_sp   = malloc(bytes);
    alternate.ss_size = bytes;
    struct sigaction act, old;
    memset(&act, 0, sizeof(act));
    act.sa_handler = launch_in_handler;
    act.sa_flags   = SA_ONSTACK;
    sigemptyset(&act.sa_mask);
    const int made = alternate.ss_sp != NULL
        && sigaltstack(&alternate, &before) == 0
        && sigaction(SIGUSR1, &act, &old) == 0;
    if (made) {
        g_on_alternate = l;
        raise(SIGUSR1);
        sigaction(SIGUSR1, &old, NULL);
        sigaltstack(&before, NULL);
    }
    free(alternate.ss_sp);
    return made;
}

struct table_call {
    const eagle_host_table* table;
    int range; /* run_range over the whole run, else run */
    int status;
};

static void* call_table(void* arg)
{
    struct table_call* c = arg;
    c->status            = c->range ? eagle_host_table_run_range(c->table, 0, N)
                                    : eagle_host_table_run(c->table);
    return NULL;
}

/* The host table of one HOST_TEAM launch of @p name (y = 2x + 1), run whole
 * and over a range from a thread of @p stack bytes: the status each gives, and
 * whether y then holds @p want (the main thread's values). */
static void check_table(eg_ctx* ctx, const char* path, const char* name,
    uint8_t digest_byte, size_t stack, int want_status, const double* want)
{
    eg_unit* unit = row_unit(ctx, path, name, digest_byte);
    struct row_tensor ty, tx;
    eg_plane* y         = row_plane(ctx, &ty, y_short, N, kDLFloat, 64);
    eg_plane* x         = row_plane(ctx, &tx, xa, N, kDLFloat, 64);
    eg_plane* planes[2] = { y, x };
    eg_plan* p = unit && y && x ? row_plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, N)
                                : NULL;
    const int32_t plane_slots[2] = { 0, 1 }, uniform_slots[2] = { 2, 3 };
    const eg_value_kind kinds[2] = { EG_VALUE_REAL, EG_VALUE_REAL };
    const eg_value values[2]     = { { .r = 2.0 }, { .r = 1.0 } };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 2, d.plane_slots = plane_slots, d.planes = planes;
    d.n_uniforms = 2, d.uniform_slots = uniform_slots, d.uniform_kinds = kinds,
    d.uniform_values  = values;
    eg_graph* g       = NULL;
    const void* table = NULL;
    /* recording runs nothing, so the table's runs are the only writes of y */
    const int ok = p && eg_bind(ctx, p, &d) == EG_OK
        && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK
        && eg_record_end(ctx, NULL, &g) == EG_OK
        && eg_graph_host_table(ctx, g, &table) == EG_OK && table != NULL;
    const char* names[2] = { "run", "run_range" };
    for (int range = 0; range < 2; ++range) {
        for (int32_t i = 0; i < N; ++i)
            y_short[i] = -2.0;
        struct table_call c = { (const eagle_host_table*)table, range, -1 };
        const int made      = ok && on_thread(call_table, &c, stack);
        int same            = 1;
        for (int32_t i = 0; i < N && same; ++i)
            same = want != NULL ? y_short[i] == want[i] : y_short[i] == -2.0;
        char what[300];
        snprintf(what, sizeof(what),
            "the host table's %s of %s from a thread of %zu KiB returns %d "
            "(%s) and %s",
            names[range], name, stack / 1024, want_status,
            eagle_host_table_message(want_status),
            want != NULL ? "gives the main thread's values" : "runs no body");
        row_check(made && c.status == want_status && same, what);
    }
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, x);
    eg_plane_free(ctx, y);
    eg_unit_free(ctx, unit);
}

int main(int argc, char** argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: host_scratch_test <fixture_unit library>\n");
        return 2;
    }
    eg_ctx* ctx = row_context();
    row_check(ctx != NULL, "a host context is made");
    if (ctx == NULL)
        return 1;

    row_check(load(ctx, argv[1], "axpb_scratch_none", 0x57) == EG_NOT_WRITTEN
            && row_reason_has(ctx,
                "target 'host' states no 'host_scratch_bytes': it was built "
                "before this runtime's host scratch (its host functions take "
                "no "
                "scratch argument); build it again with this runtime's "
                "backend"),
        "a host record stating no scratch figure is refused NOT_WRITTEN as "
        "built before the scratch argument, with the way out");
    row_check(load(ctx, argv[1], "axpb_scratch_other", 0x55) == EG_BAD_REQUEST
            && row_reason_has(ctx,
                "target 'host': the library's host functions were compiled for "
                "1048576 bytes of scratch per thread and its meta states 4096; "
                "build it again"),
        "a host record stating another scratch figure than its library "
        "exports is refused BAD_REQUEST naming both");
    row_check(
        load(ctx, argv[1], "axpb_scratch_unexported", 0x5C) == EG_BAD_REQUEST
            && row_reason_has(
                ctx, "the library exports no 'axpb_bare_host_scratch_bytes'"),
        "a library that exports no scratch figure for its host entry is "
        "refused BAD_REQUEST naming the symbol");
    row_check(load(ctx, argv[1], "axpb_scratch_code", 0x5D) == EG_BAD_REQUEST
            && row_reason_has(ctx,
                "the library's 'axpb_kind_host_scratch_bytes' is not a data "
                "object of 8 bytes"),
        "a scratch figure the library exports as code is refused BAD_REQUEST "
        "naming the symbol, never read");
#if defined(__linux__)
    row_check(load(ctx, argv[1], "axpb_scratch_narrow", 0x5E) == EG_BAD_REQUEST
            && row_reason_has(ctx,
                "the library's 'axpb_narrow_host_scratch_bytes' is not a data "
                "object of 8 bytes (it is 4 bytes)"),
        "a scratch figure of 4 bytes is refused BAD_REQUEST naming its size, "
        "never read past");
#else
    printf("SKIP  a scratch figure of 4 bytes: this object format states no "
           "symbol sizes, so only the section bounds the read\n");
#endif
    row_check(
        load(ctx, argv[1], "axpb_scratch_entryless", 0x5F) == EG_BAD_REQUEST
            && row_reason_has(ctx,
                "target 'host' names no host entry and states "
                "'host_scratch_bytes' 8"),
        "a host record with no entry that states scratch is refused "
        "BAD_REQUEST by name");
    row_check(
        load(ctx, argv[1], "axpb_scratch_negative", 0x5B) == EG_BAD_REQUEST
            && row_reason_has(ctx,
                "states 'host_scratch_bytes' -1, which is not a count of "
                "bytes"),
        "a negative scratch figure is refused BAD_REQUEST");
    row_check(load(ctx, argv[1], "axpb_scratch_text", 0x58) == EG_BAD_REQUEST
            && row_reason_has(ctx,
                "the fact 'host_scratch_bytes' is of kind 0, this runtime "
                "reads "
                "kind 1"),
        "a scratch figure stated as text is refused BAD_REQUEST naming the "
        "kind");
    row_check(load(ctx, argv[1], "axpb_rows", 0x59) == EG_OK,
        "a host record stating the figure its library exports loads");

    for (int32_t i = 0; i < N; ++i)
        xa[i] = 0.25 * i;
    eg_unit* rows = row_unit(ctx, argv[1], "axpb_rows", 0x59);
    eg_unit* huge = row_unit(ctx, argv[1], "axpb_huge", 0x5A);
    const eg_structure structures[2]
        = { EG_STRUCTURE_HOST_TEAM, EG_STRUCTURE_HOST_SERIAL };
    const char* names[2] = { "team", "serial" };
    for (int k = 0; k < 2; ++k) {
        for (int32_t i = 0; i < N; ++i)
            y_main[i] = -1.0, y_short[i] = -2.0;
        struct launch on_main  = { .ctx = ctx,
            .unit                      = rows,
            .structure                 = structures[k],
            .y                         = y_main,
            .status                    = EG_BAD_REQUEST };
        struct launch on_short = { .ctx = ctx,
            .unit                       = rows,
            .structure                  = structures[k],
            .y                          = y_short,
            .status                     = EG_BAD_REQUEST };
        run_axpb(&on_main);
        char what[200];
        snprintf(what, sizeof(what),
            "a %s launch of a body that keeps its values in 1 MiB of scratch, "
            "from a thread of 512 KiB of stack, gives the main thread's values",
            names[k]);
        row_check(rows != NULL && on_main.status == EG_OK
                && on_thread(run_axpb, &on_short, 512 * 1024)
                && on_short.status == EG_OK && y_main[1] == 1.5
                && memcmp(y_main, y_short, sizeof(y_main)) == 0,
            what);
        struct launch failing = { .ctx = ctx,
            .unit                      = huge,
            .structure                 = structures[k],
            .y                         = y_short,
            .status                    = EG_BAD_REQUEST };
        for (int32_t i = 0; i < N; ++i)
            y_short[i] = -2.0;
        run_axpb(&failing);
        snprintf(what, sizeof(what),
            "a %s launch of a unit whose scratch reservation the system "
            "refuses fails "
            "EG_FAULT by name and runs no body",
            names[k]);
        row_check(huge != NULL && failing.status == EG_FAULT
                && row_reason_has(ctx,
                    "host scratch: axpb_huge needs 4611686018427387904 bytes "
                    "for "
                    "each host thread and this thread could not reserve them")
                && y_short[0] == -2.0 && y_short[N - 1] == -2.0,
            what);
    }
    eg_unit_free(ctx, huge);
    eg_unit_free(ctx, rows);

    row_check(load(ctx, argv[1], "axpb_stack_none", 0x60) == EG_NOT_WRITTEN
            && row_reason_has(ctx,
                "target 'host' states no 'host_stack_bytes': it was built "
                "before this runtime's host stack bound (the stack a call into "
                "its host functions takes); build it again with this runtime's "
                "backend"),
        "a host record stating no stack is refused NOT_WRITTEN as built "
        "before, with the way out");
    row_check(load(ctx, argv[1], "axpb_stack_negative", 0x61) == EG_BAD_REQUEST
            && row_reason_has(ctx,
                "states 'host_stack_bytes' -1, which is not a count of bytes"),
        "a negative stack is refused BAD_REQUEST");
    row_check(load(ctx, argv[1], "axpb_stack_huge", 0x62) == EG_BAD_REQUEST
            && row_reason_has(ctx,
                "its host functions need a stack of 8323073 bytes and a "
                "host worker holds 8323072"),
        "a stack past what a host worker's stack holds is refused BAD_REQUEST "
        "naming both");
    void* library   = dlopen(argv[1], RTLD_NOW);
    int* calls       = library ? dlsym(library, "axpb_stack_calls") : NULL;
    eg_unit* stacked = row_unit(ctx, argv[1], "axpb_stack_large", 0x63);
    for (int k = 0; k < 2; ++k) {
        char what[200];
        struct launch shallow = { .ctx = ctx,
            .unit                      = stacked,
            .structure                 = structures[k],
            .y                         = y_short,
            .status                    = EG_BAD_REQUEST };
        snprintf(what, sizeof(what),
            "a %s launch of a unit stating a stack of 256 KiB from a thread "
            "of 128 KiB is refused EG_FAULT by name and runs no body",
            names[k]);
        row_check(calls != NULL && stacked != NULL
                && on_thread(run_axpb, &shallow, 128 * 1024)
                && shallow.status == EG_FAULT
                && strstr(shallow.reason,
                    "axpb_stack_large: its host functions need 327680 "
                    "bytes of stack and this thread has ")
                && strstr(shallow.reason,
                    " left; launch it from a thread with more stack")
                && *calls == 0,
            what);
        /* 288 KiB holds the stated 256 KiB but not the reserve beside it */
        struct launch between = { .ctx = ctx,
            .unit                      = stacked,
            .structure                 = structures[k],
            .y                         = y_short,
            .status                    = EG_BAD_REQUEST };
        snprintf(what, sizeof(what),
            "a %s launch of that unit from a thread of 288 KiB, more than "
            "its stack and less than its stack and the reserve, is refused",
            names[k]);
        row_check(calls != NULL && stacked != NULL
                && on_thread(run_axpb, &between, 288 * 1024)
                && between.status == EG_FAULT
                && strstr(between.reason, "this thread has ") && *calls == 0,
            what);
        struct launch aside = { .ctx = ctx,
            .unit                    = stacked,
            .structure               = structures[k],
            .y                       = y_short,
            .status                  = EG_BAD_REQUEST };
        snprintf(what, sizeof(what),
            "a %s launch from a signal handler on an alternate stack is "
            "refused: that stack cannot be measured",
            names[k]);
        row_check(calls != NULL && stacked != NULL && on_alternate_stack(&aside)
                && aside.status == EG_FAULT
                && strstr(aside.reason,
                    "axpb_stack_large: its host functions need 327680 bytes "
                    "of stack and this thread's stack could not be measured")
                && *calls == 0,
            what);
        struct launch deep = { .ctx = ctx,
            .unit                   = stacked,
            .structure              = structures[k],
            .y                      = y_short,
            .status                 = EG_BAD_REQUEST };
        snprintf(what, sizeof(what),
            "the same %s launch from a thread of 8 MiB runs", names[k]);
        row_check(calls != NULL && stacked != NULL
                && on_thread(run_axpb, &deep, (size_t)8 << 20)
                && deep.status == EG_OK && *calls > 0 && y_short[1] == 1.5,
            what);
        if (calls != NULL)
            *calls = 0;
    }
    eg_unit_free(ctx, stacked);
    if (library != NULL)
        dlclose(library);
    check_table(ctx, argv[1], "axpb_rows", 0x59, 512 * 1024,
        EAGLE_HOST_TABLE_OK, y_main);
    check_table(ctx, argv[1], "axpb_huge", 0x5A, 512 * 1024,
        EAGLE_HOST_TABLE_NO_SCRATCH, NULL);
    check_table(ctx, argv[1], "axpb_stack_large", 0x63, 128 * 1024,
        EAGLE_HOST_TABLE_THREAD_STACK, NULL);
    /* 288 KiB holds the stated 256 KiB but not the reserve beside it */
    check_table(ctx, argv[1], "axpb_stack_large", 0x63, 288 * 1024,
        EAGLE_HOST_TABLE_THREAD_STACK, NULL);
    check_table(ctx, argv[1], "axpb_stack_large", 0x63, (size_t)8 << 20,
        EAGLE_HOST_TABLE_OK, y_main);
    eg_ctx_free(ctx);
    printf("host_scratch_test: %d failed\n", row_failures);
    return row_failures != 0;
}
