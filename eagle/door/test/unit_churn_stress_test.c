/* SPDX-License-Identifier: Apache-2.0 */

/*
 * Units loaded, launched and freed from several threads with nothing held open, round after round: every library is really
 * mapped and unmapped while other threads load, launch and close. The row is red on a crash, on a hang (a bounded wait on the
 * threads, never a sleep) and on a launch whose result is not a*x + b. It runs without the thread sanitizer, whose runtime on
 * macOS cannot take this load; the sanitized row (door_test.c) holds the libraries open there.
 *
 * Usage: unit_churn_stress_test <fixture_unit library> <a library the door opens and then refuses>
 */
#define _POSIX_C_SOURCE 200809L

#include "row_util.h"

#include <pthread.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

enum { THREADS = 4, ROUNDS = 12000, LAUNCHES = 12000, SAMPLES = 16, WAIT_SECONDS = 60 };

struct worker {
    eg_ctx* ctx;
    const char* path;
    const char* refused_path;
    int failed;
};

static pthread_mutex_t finished_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t finished_changed = PTHREAD_COND_INITIALIZER;
static int finished = 0;

static void* load_and_free_units(void* arg) {
    struct worker* w = arg;
    for (int i = 0; i < ROUNDS; ++i) {
        eg_unit* unit = row_unit(w->ctx, w->path, "axpb", 0xA1);
        w->failed += unit == NULL || eg_unit_free(w->ctx, unit) != EG_OK;
        w->failed += row_unit(w->ctx, w->refused_path, "axpb", 0xA1) != NULL;
    }
    pthread_mutex_lock(&finished_lock);
    ++finished;
    pthread_cond_broadcast(&finished_changed);
    pthread_mutex_unlock(&finished_lock);
    return NULL;
}

/* True when every worker finished within WAIT_SECONDS. */
static int wait_for_workers(void) {
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += WAIT_SECONDS;
    pthread_mutex_lock(&finished_lock);
    while (finished < THREADS && pthread_cond_timedwait(&finished_changed, &finished_lock, &deadline) == 0) {}
    const int done = finished == THREADS;
    pthread_mutex_unlock(&finished_lock);
    return done;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <fixture unit library> <refused library>\n", argv[0]);
        return 2;
    }
    eg_ctx* ctx = row_context();
    eg_unit* axpb = ctx ? row_unit(ctx, argv[1], "axpb", 0xA1) : NULL;
    double x[SAMPLES], y[SAMPLES];
    const double a = 2.0, b = 1.0;
    for (int i = 0; i < SAMPLES; ++i) x[i] = 1.0 + i;
    struct row_tensor tx, ty;
    eg_plane* planes[2] = { NULL, NULL };
    eg_plan* p = NULL;
    if (axpb) {
        planes[0] = row_plane(ctx, &ty, y, SAMPLES, kDLFloat, 64);
        planes[1] = row_plane(ctx, &tx, x, SAMPLES, kDLFloat, 64);
        p = planes[0] && planes[1] ? row_plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, SAMPLES) : NULL;
    }
    const int32_t plane_slots[2] = { 0, 1 }, uniform_slots[2] = { 2, 3 };
    const eg_value_kind kinds[2] = { EG_VALUE_REAL, EG_VALUE_REAL };
    const eg_value values[2] = { { .r = a }, { .r = b } };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 2, d.n_uniforms = 2;
    d.plane_slots = plane_slots, d.planes = planes;
    d.uniform_slots = uniform_slots, d.uniform_kinds = kinds, d.uniform_values = values;
    const int ready = p != NULL && eg_bind(ctx, p, &d) == EG_OK;
    row_check(ready, "unit churn stress fixture: axpb loaded, planned and bound");
    if (!ready) return 1;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    struct worker workers[THREADS];
    pthread_t threads[THREADS];
    int started = 0;
    for (int i = 0; i < THREADS; ++i) {
        workers[i] = (struct worker){ ctx, argv[1], argv[2], 0 };
        started += pthread_create(&threads[i], NULL, load_and_free_units, &workers[i]) == 0;
    }
    int launches = 0, wrong = 0;
    for (int i = 0; i < LAUNCHES; ++i) {
        if (eg_launch(ctx, p, NULL) != EG_OK) break;
        ++launches;
        for (int j = 0; j < SAMPLES; ++j) wrong += y[j] != a * x[j] + b;
    }
    const int in_time = started == THREADS && wait_for_workers();
    if (!in_time && started == THREADS) {
        row_check(0, "unit churn stress: every thread finished within the bounded wait");
        fflush(stdout);
        _exit(1); /* a hung thread cannot be joined */
    }
    int failed = 0;
    for (int i = 0; i < started; ++i) {
        pthread_join(threads[i], NULL);
        failed += workers[i].failed;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    row_check(started == THREADS && launches == LAUNCHES && wrong == 0 && failed == 0,
              "units loaded, refused and freed on four threads with no library held open while a fifth launches: every launch is a*x+b, every load and free answers as alone");
    printf("INFO  %d rounds of two loads per thread on %d threads, %d launches, %.2f s\n", ROUNDS, THREADS, LAUNCHES,
           (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec));
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, planes[0]);
    eg_plane_free(ctx, planes[1]);
    eg_unit_free(ctx, axpb);
    eg_ctx_free(ctx);
    printf(row_failures == 0 ? "PASS: 0 check(s) failed\n" : "FAIL: %d check(s) failed\n", row_failures);
    return row_failures != 0;
}
