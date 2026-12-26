/* SPDX-License-Identifier: Apache-2.0 */

/*
 * A host node of a device context runs its function on the thread that made the call (the eager call, the replay of a
 * recorded graph), never on a driver thread, and the wait for the stream before it holds nothing the function needs.
 * So a caller that holds a lock of its own across the call, as an interpreter holds its lock, and whose function takes
 * the same lock again on its own thread cannot deadlock: the lock here is a recursive mutex, which a second thread would
 * wait on for ever, and a watchdog turns that wait into a failure.
 *
 * Usage: host_node_thread_device_test <libfixture_device.so>   (run through the GPU pool)
 */
#define _POSIX_C_SOURCE 200809L
#include "row_util.h"

#include <cuda_runtime_api.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>

#define N 64
#define REPLAYS 3
#define WATCHDOG_SECONDS 20

static pthread_mutex_t caller_lock;

struct node_log {
    int calls;
    pthread_t thread[REPLAYS + 1];
};

/* Take the caller's lock on whatever thread this runs on, and say which thread that was. */
static int32_t node_note(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    struct node_log* log = (struct node_log*)user;
    (void)n, (void)planes;
    pthread_mutex_lock(&caller_lock);
    if (log->calls < REPLAYS + 1) log->thread[log->calls] = pthread_self();
    ++log->calls;
    pthread_mutex_unlock(&caller_lock);
    return 0;
}

static void on_watchdog(int sig) {
    (void)sig;
    static const char message[] = "FAIL  the host node's function did not run: the call deadlocked on the caller's lock\n";
    if (write(1, message, sizeof(message) - 1) < 0) _exit(2);
    _exit(1);
}

struct rig {
    eg_ctx* ctx;
    double *d1, *dx;
    uint32_t* dc;
    struct row_tensor t1, tx, tc;
    eg_plane *p1, *px, *pc;
    eg_plan *a, *b;
    eg_host_node* node;
    struct node_log log;
    eg_graph* graph;
};

static void* replay_on_this_thread(void* arg) {
    struct rig* r = (struct rig*)arg;
    pthread_mutex_lock(&caller_lock);
    const int ok = eg_graph_launch(r->ctx, r->graph) == EG_OK && eg_sync(r->ctx) == EG_OK;
    pthread_mutex_unlock(&caller_lock);
    return ok ? arg : NULL;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: host_node_thread_device_test <libfixture_device.so>\n");
        return 2;
    }
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&caller_lock, &attr);
    signal(SIGALRM, on_watchdog);
    alarm(WATCHDOG_SECONDS);

    struct rig r;
    memset(&r, 0, sizeof(r));
    r.ctx = row_context_of(EG_CTX_DEVICE);
    eg_unit* prefix = r.ctx ? row_unit(r.ctx, argv[1], "dprefix", 0xD6) : NULL;
    row_check(r.ctx && prefix, "a device context and the dprefix unit");
    if (!prefix) return 1;
    double x[N];
    uint32_t count = N;
    for (int i = 0; i < N; ++i) x[i] = 0.5 * i - 7.0;
    cudaMalloc((void**)&r.dx, sizeof(x)), cudaMalloc((void**)&r.d1, sizeof(x)), cudaMalloc((void**)&r.dc, sizeof(count));
    cudaMemcpy(r.dx, x, sizeof(x), cudaMemcpyHostToDevice), cudaMemset(r.d1, 0, sizeof(x)), cudaMemcpy(r.dc, &count, sizeof(count), cudaMemcpyHostToDevice);
    r.px = row_plane_on(r.ctx, &r.tx, r.dx, N, kDLFloat, 64, kDLCUDA), r.p1 = row_plane_on(r.ctx, &r.t1, r.d1, N, kDLFloat, 64, kDLCUDA);
    r.pc = row_plane_on(r.ctx, &r.tc, r.dc, 1, kDLUInt, 32, kDLCUDA);
    eg_plane* const a_planes[3] = { r.p1, r.px, r.pc };
    r.a = row_plan_bound(r.ctx, prefix, EG_STRUCTURE_DEVICE, N, 3, a_planes, 0, NULL);
    struct eg_host_node_desc nd;
    memset(&nd, 0, sizeof(nd));
    nd.struct_size = sizeof(nd);
    nd.name = "note";
    nd.fn = node_note;
    nd.user = &r.log;
    row_check(r.a && eg_host_node_new(r.ctx, &nd, &r.node) == EG_OK, "a plan of the unit and a host node that takes the caller's lock");
    if (!r.a || !r.node) return 1;
    eg_plane* const declared[1] = { r.p1 };
    const uint32_t access = EG_ACCESS_READ | EG_ACCESS_WRITE;
    const pthread_t main_thread = pthread_self();

    pthread_mutex_lock(&caller_lock);
    int ok = eg_launch(r.ctx, r.a, NULL) == EG_OK && eg_host_call(r.ctx, r.node, 1, declared, &access) == EG_OK && eg_sync(r.ctx) == EG_OK;
    row_check(ok && r.log.calls == 1 && pthread_equal(r.log.thread[0], main_thread),
              "an eager host call, made while holding the caller's lock: the function ran, on the calling thread");

    r.log.calls = 0;
    ok = eg_record_begin(r.ctx) == EG_OK && eg_launch(r.ctx, r.a, NULL) == EG_OK && eg_host_call(r.ctx, r.node, 1, declared, &access) == EG_OK &&
         eg_record_end(r.ctx, NULL, &r.graph) == EG_OK;
    for (int k = 0; ok && k < REPLAYS; ++k) ok = eg_graph_launch(r.ctx, r.graph) == EG_OK && eg_sync(r.ctx) == EG_OK;
    int same_thread = ok && r.log.calls == REPLAYS;
    for (int k = 0; k < REPLAYS && same_thread; ++k) same_thread = pthread_equal(r.log.thread[k], main_thread);
    row_check(same_thread, "a recorded graph with a host node replayed 3 times, each under the caller's lock: the function ran once per replay, on the calling thread");
    pthread_mutex_unlock(&caller_lock);

    r.log.calls = 0;
    pthread_t worker;
    void* result = NULL;
    const int started = pthread_create(&worker, NULL, replay_on_this_thread, &r) == 0;
    if (started) pthread_join(worker, &result);
    row_check(started && result != NULL && r.log.calls == 1 && pthread_equal(r.log.thread[0], worker) && !pthread_equal(worker, main_thread),
              "the same graph replayed from another thread: the function ran on that thread");

    alarm(0);
    eg_graph_free(r.ctx, r.graph);
    eg_host_node_free(r.ctx, r.node);
    eg_plan_free(r.ctx, r.a);
    eg_plane_free(r.ctx, r.px), eg_plane_free(r.ctx, r.p1), eg_plane_free(r.ctx, r.pc);
    cudaFree(r.dx), cudaFree(r.d1), cudaFree(r.dc);
    eg_unit_free(r.ctx, prefix);
    eg_ctx_free(r.ctx);
    return row_failures ? 1 : 0;
}
