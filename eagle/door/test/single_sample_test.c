/* SPDX-License-Identifier: Apache-2.0 */

/*
 * One sample through the same unit as a batch: a plan over a single sample, whose planes are zero-copy views of one
 * element of a batch's arrays, gives that sample's batch result bit for bit, under the team and the serial structure,
 * for a sample-local launch (y = a*x + b) and for a finishing run (k stepped to its own limit, with its own step count).
 * The oracles are a*x + b computed here (no fused multiply-add) and the closed form of the count unit.
 *
 * Usage: single_sample_test <fixture_unit library>
 */
#include "row_util.h"

#include <stdlib.h>

#define N 64

static double y_batch[N], y_one[N], x_in[N];

/* y = a*x + b over @p count samples starting at element @p first of x_in, written at the same place of @p y. */
static eg_status launch_axpb(eg_ctx* ctx, eg_unit* axpb, eg_structure structure, int64_t first, int64_t count, double* y) {
    const double a = 2.0, b = -1.5;
    struct row_tensor tx, ty;
    eg_plane* planes[2] = { row_plane(ctx, &ty, y + first, count, kDLFloat, 64), row_plane(ctx, &tx, x_in + first, count, kDLFloat, 64) };
    eg_plan* p = planes[0] && planes[1] ? row_plan(ctx, axpb, structure, count) : NULL;
    const int32_t uniform_slots[2] = { 2, 3 };
    const eg_value_kind kinds[2]   = { EG_VALUE_REAL, EG_VALUE_REAL };
    const eg_value values[2]       = { { .r = a }, { .r = b } };
    const int32_t plane_slots[2] = { 0, 1 };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = 2, d.n_uniforms = 2;
    d.plane_slots = plane_slots, d.planes = planes;
    d.uniform_slots = uniform_slots, d.uniform_kinds = kinds,
    d.uniform_values = values;
    eg_status s = p ? eg_bind(ctx, p, &d) : EG_FAULT;
    if (s == EG_OK) s = eg_launch(ctx, p, NULL);
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, planes[0]);
    eg_plane_free(ctx, planes[1]);
    return s;
}

static void sample_local_rows(eg_ctx* ctx, eg_unit* axpb) {
    const double a = 2.0, b = -1.5;
    for (int64_t i = 0; i < N; ++i) x_in[i] = (double)((i * 7919) % 1000) / 37.0 - 13.0;
    eg_host_threads(ctx, 4);
    const eg_structure structures[2] = { EG_STRUCTURE_HOST_TEAM, EG_STRUCTURE_HOST_SERIAL };
    const char* names[2] = { "HOST_TEAM", "HOST_SERIAL" };
    for (int s = 0; s < 2; ++s) {
        char what[200];
        memset(y_batch, 0, sizeof(y_batch));
        memset(y_one, 0, sizeof(y_one));
        eg_status st = launch_axpb(ctx, axpb, structures[s], 0, N, y_batch);
        for (int64_t i = 0; i < N && st == EG_OK; ++i) st = launch_axpb(ctx, axpb, structures[s], i, 1, y_one);
        int equal = 1, distinct = 1, oracle = 1;
        for (int64_t i = 0; i < N; ++i) {
            equal &= memcmp(&y_one[i], &y_batch[i], sizeof(double)) == 0;
            oracle &= y_one[i] == a * x_in[i] + b;
            for (int64_t j = 0; j < N; ++j) distinct &= j == i || y_one[i] != y_batch[j];
        }
        snprintf(what, sizeof(what), "%s: each of %d samples run alone through a one-element view equals its batch column bitwise and a*x + b", names[s], N);
        row_check(st == EG_OK && equal && oracle, what);
        snprintf(what, sizeof(what), "%s: a sample's result differs from every other sample's (a call that returned another row would fail)", names[s]);
        row_check(st == EG_OK && distinct, what);
    }
}

static double k_batch[N], k_one[N], limit[N];
static unsigned char mask_batch[N], mask_one[N];

/* The count unit over @p count samples from element @p first of the shared arrays, run to its end; the report is kept. */
static eg_status run_count(eg_ctx* ctx, eg_unit* unit, int64_t first, int64_t count, double* k, unsigned char* mask,
                           struct eg_run_report* rep) {
    struct row_tensor tk, tl, tm;
    eg_plane* planes[3] = { row_plane(ctx, &tk, k + first, count, kDLFloat, 64), row_plane(ctx, &tl, limit + first, count, kDLFloat, 64),
                            row_plane(ctx, &tm, mask + first, count, kDLBool, 8) };
    eg_plan* p = planes[0] && planes[1] && planes[2] ? row_plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, count) : NULL;
    eg_status s = p ? row_bind_planes(ctx, p, 3, planes) : EG_FAULT;
    eg_runner* r = s == EG_OK ? row_runner(ctx, &p, 1000) : NULL;
    *rep = row_report();
    if (r) s = eg_run(ctx, r, rep);
    else s = EG_FAULT;
    eg_runner_free(ctx, r);
    eg_plan_free(ctx, p);
    for (int i = 0; i < 3; ++i) eg_plane_free(ctx, planes[i]);
    return s;
}

static void finishing_rows(eg_ctx* ctx, eg_unit* count1) {
    for (int64_t i = 0; i < N; ++i) limit[i] = (double)(1 + (i * 37) % 50);
    struct eg_run_report rep = row_report();
    int ok = run_count(ctx, count1, 0, N, k_batch, mask_batch, &rep) == EG_OK && rep.finished == N;
    int64_t longest = 0;
    for (int64_t i = 0; i < N; ++i) longest = (int64_t)limit[i] > longest ? (int64_t)limit[i] : longest;
    ok = ok && rep.steps == longest;
    row_check(ok, "a batch of finishing samples runs for as many steps as its longest sample needs, each k at its limit");
    int equal = 1, steps_match = 1;
    for (int64_t i = 0; i < N; ++i) {
        struct eg_run_report one = row_report();
        const eg_status s = run_count(ctx, count1, i, 1, k_one, mask_one, &one);
        equal &= s == EG_OK && k_one[i] == k_batch[i] && k_one[i] == limit[i] && one.finished == 1 && (one.flags & EG_REPORT_DONE) != 0;
        steps_match &= one.steps == (int64_t)limit[i] && one.launches == (int64_t)limit[i];
    }
    row_check(equal, "each sample run alone as a trajectory ends at its batch column's k, which is its own limit");
    row_check(steps_match, "each sample run alone takes exactly its own limit in steps and launches, not the batch's longest");
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: single_sample_test <fixture_unit library>\n");
        return 2;
    }
    eg_ctx* ctx = row_context();
    eg_unit* axpb = ctx ? row_unit(ctx, argv[1], "axpb", 0xA1) : NULL;
    eg_unit* count1 = ctx ? row_unit(ctx, argv[1], "count1", 0xD1) : NULL;
    row_check(ctx && axpb && count1, "a host context and the axpb and count1 units of the fixture library");
    if (ctx && axpb && count1) {
        sample_local_rows(ctx, axpb);
        finishing_rows(ctx, count1);
    }
    eg_unit_free(ctx, axpb);
    eg_unit_free(ctx, count1);
    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
