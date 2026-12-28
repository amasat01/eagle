/* SPDX-License-Identifier: Apache-2.0 */

/*
 * The host stack rule at the door: a unit whose "host" record does not state
 * the stack its host functions were written for, or states another figure than
 * this runtime's, is refused at load NOT_WRITTEN naming both figures and the
 * way out; and a unit launched from a thread whose stack cannot hold a host
 * body (512 KiB) runs, under both host structures, and gives the values the
 * main thread gives.
 *
 * Usage: host_stack_test <fixture_unit library>
 */
#include "row_util.h"

#include "eagle/exec/HostTableAbi.h"

#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/wait.h>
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
    eg_plan_free(l->ctx, p);
    eg_plane_free(l->ctx, x);
    eg_plane_free(l->ctx, y);
    return NULL;
}

/* The launch on a new thread of @p stack bytes of stack, joined. */
static eg_status run_on_thread(struct launch* l, size_t stack)
{
    pthread_attr_t attr;
    pthread_t thread;
    if (pthread_attr_init(&attr) != 0
        || pthread_attr_setstacksize(&attr, stack) != 0)
        return EG_BAD_REQUEST;
    const int made = pthread_create(&thread, &attr, run_axpb, l);
    pthread_attr_destroy(&attr);
    if (made != 0)
        return EG_BAD_REQUEST;
    pthread_join(thread, NULL);
    return l->status;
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

static atomic_int go_on;

static void* call_table_when_told(void* arg)
{
    while (!atomic_load(&go_on))
        sched_yield();
    return call_table(arg);
}

static void* sleep_forever(void* arg)
{
    (void)arg;
    for (;;)
        pause();
    return NULL;
}

/* Starts sleeping threads until the system refuses one: 1 when it did (within a
 * bound). */
static int exhaust_threads(void)
{
#if defined(__linux__)
    const struct rlimit none = { 0, 0 };
    setrlimit(RLIMIT_NPROC,
        &none); /* counts threads here; ignored for a privileged user */
#endif
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, PTHREAD_STACK_MIN);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    int refused = 0;
    for (int i = 0; i < 100000 && !refused; ++i) {
        pthread_t thread;
        refused = pthread_create(&thread, &attr, sleep_forever, NULL) != 0;
    }
    pthread_attr_destroy(&attr);
    return refused;
}

/* In a forked child, whose pool has no worker yet: a thread of 512 KiB made
 * before the threads run out runs @p table after, when no worker can start. The
 * child's exit: 0 for EAGLE_HOST_TABLE_SHORT_STACK, 77 when the system refused
 * no thread, else 1. */
static int short_caller_with_no_worker(const eagle_host_table* table)
{
    fflush(NULL);
    const pid_t pid = fork();
    if (pid == 0) {
        struct table_call c = { table, 0, -1 };
        pthread_attr_t attr;
        pthread_t thread;
        if (pthread_attr_init(&attr) != 0
            || pthread_attr_setstacksize(&attr, 512 * 1024) != 0
            || pthread_create(&thread, &attr, call_table_when_told, &c) != 0)
            _exit(1);
        pthread_attr_destroy(&attr);
        if (!exhaust_threads())
            _exit(77);
        atomic_store(&go_on, 1);
        pthread_join(thread, NULL);
        _exit(c.status == EAGLE_HOST_TABLE_SHORT_STACK ? 0 : 1);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

/* The host table of one HOST_TEAM launch of axpb_frame (y = 2x + 1), run whole
 * and over a range from a thread of 512 KiB: its body's 1 MiB array does not
 * fit there, so that thread runs none of it, and the values are the main
 * thread's. */
static void check_tables(eg_ctx* ctx, const char* path)
{
    eg_unit* unit = row_unit(ctx, path, "axpb_frame", 0x59);
    for (int32_t i = 0; i < N; ++i)
        y_main[i] = -1.0;
    struct launch on_main
        = { ctx, unit, EG_STRUCTURE_HOST_TEAM, y_main, EG_BAD_REQUEST };
    if (unit != NULL)
        run_axpb(&on_main);
    row_check(unit != NULL && on_main.status == EG_OK && y_main[1] == 1.5,
        "a host body with a 1 MiB local array runs from the main thread");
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
    const int ok      = p && eg_bind(ctx, p, &d) == EG_OK
        && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK
        && eg_record_end(ctx, NULL, &g) == EG_OK
        && eg_graph_host_table(ctx, g, &table) == EG_OK && table != NULL;
    const char* names[2] = { "run", "run_range" };
    for (int range = 0; range < 2; ++range) {
        for (int32_t i = 0; i < N; ++i)
            y_short[i] = -2.0;
        struct table_call c = { (const eagle_host_table*)table, range, -1 };
        pthread_attr_t attr;
        pthread_t thread;
        if (pthread_attr_init(&attr) != 0)
            break;
        const int made = ok && pthread_attr_setstacksize(&attr, 512 * 1024) == 0
            && pthread_create(&thread, &attr, call_table, &c) == 0;
        pthread_attr_destroy(&attr);
        if (made)
            pthread_join(thread, NULL);
        char what[200];
        snprintf(what, sizeof(what),
            "the host table's %s from a thread of 512 KiB runs a body of a 1 "
            "MiB array and gives the main thread's values",
            names[range]);
        row_check(made && c.status == EAGLE_HOST_TABLE_OK
                && memcmp(y_main, y_short, sizeof(y_main)) == 0,
            what);
    }
    const int child
        = ok ? short_caller_with_no_worker((const eagle_host_table*)table) : 1;
    if (child == 77)
        printf("SKIP  a short caller's table run with no worker to take it: "
               "the system refused no thread\n");
    else
        row_check(child == 0,
            "a table run from a thread of 512 KiB when no worker can start "
            "returns EAGLE_HOST_TABLE_SHORT_STACK");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, x);
    eg_plane_free(ctx, y);
    eg_unit_free(ctx, unit);
}

int main(int argc, char** argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: host_stack_test <fixture_unit library>\n");
        return 2;
    }
    eg_ctx* ctx = row_context();
    row_check(ctx != NULL, "a host context is made");
    if (ctx == NULL)
        return 1;

    row_check(load(ctx, argv[1], "axpb_stack_other", 0x55) == EG_NOT_WRITTEN
            && row_reason_has(ctx,
                "target 'host' was written for host bodies of 1048576 bytes of "
                "stack arrays; "
                "this runtime's threads hold 2097152; build it again with the "
                "matching backend"),
        "a host record stating another stack figure is refused NOT_WRITTEN "
        "naming both figures and the way out");
    row_check(load(ctx, argv[1], "axpb_stack_none", 0x57) == EG_NOT_WRITTEN
            && row_reason_has(ctx,
                "target 'host' states no 'host_stack_bytes': it was built "
                "before this runtime's stack rule")
            && row_reason_has(
                ctx, "build it again with this runtime's backend"),
        "a host record stating no stack figure is refused NOT_WRITTEN as built "
        "before the rule, with the way out");
    row_check(load(ctx, argv[1], "axpb_stack_text", 0x58) == EG_BAD_REQUEST
            && row_reason_has(ctx,
                "the fact 'host_stack_bytes' is of kind 0, this runtime reads "
                "kind 1"),
        "a stack figure stated as text is refused BAD_REQUEST naming the kind");
    row_check(load(ctx, argv[1], "axpb", 0xA1) == EG_OK,
        "a host record stating this runtime's stack figure loads");

    eg_unit* axpb = row_unit(ctx, argv[1], "axpb", 0xA1);
    for (int32_t i = 0; i < N; ++i)
        xa[i] = 0.25 * i;
    const eg_structure structures[2]
        = { EG_STRUCTURE_HOST_TEAM, EG_STRUCTURE_HOST_SERIAL };
    const char* names[2] = { "team", "serial" };
    for (int k = 0; k < 2; ++k) {
        for (int32_t i = 0; i < N; ++i)
            y_main[i] = -1.0, y_short[i] = -2.0;
        struct launch on_main
            = { ctx, axpb, structures[k], y_main, EG_BAD_REQUEST };
        struct launch on_short
            = { ctx, axpb, structures[k], y_short, EG_BAD_REQUEST };
        run_axpb(&on_main);
        char what[200];
        snprintf(what, sizeof(what),
            "a %s launch from a thread of 512 KiB of stack runs and gives the "
            "main thread's values",
            names[k]);
        row_check(axpb != NULL && on_main.status == EG_OK
                && run_on_thread(&on_short, 512 * 1024) == EG_OK
                && y_main[1] == 1.5
                && memcmp(y_main, y_short, sizeof(y_main)) == 0,
            what);
    }
    eg_unit_free(ctx, axpb);
    check_tables(ctx, argv[1]);
    eg_ctx_free(ctx);
    printf("host_stack_test: %d failed\n", row_failures);
    return row_failures != 0;
}
