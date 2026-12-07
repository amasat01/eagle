/* SPDX-License-Identifier: Apache-2.0 */

/*
 * A per-step state history: a runner with a budget of one step, run again and again without a reset, advances the planes
 * in place by one launch per call, so the history a caller copies after each call is the state of the same batch run in
 * one go to that many launches. Each sample that finished early keeps its final state. The oracle is the closed form of
 * the count unit: after j calls a live sample's k is min(limit, j * steps per launch), a finished one's is unchanged.
 *
 * Usage: step_history_test <fixture_unit library>
 */
#include "row_util.h"

#define N 16
#define CALLS 12

static double k[N], limit[N];
static unsigned char mask[N], mask0[N];

/* Run @p unit (steps per launch @p steps) CALLS times with a budget of one step each, no reset between, and compare the
 * state after each call with the closed form. */
static void history_rows(eg_ctx* ctx, eg_unit* unit, int64_t steps, const char* what_unit) {
    for (int64_t i = 0; i < N; ++i) {
        k[i] = 0.0;
        limit[i] = (double)(1 + (i * 5) % 9);
        mask0[i] = mask[i] = i % 5 == 0;   // these start finished and must stay at k = 0
    }
    struct row_tensor tk, tl, tm;
    eg_plane* planes[3] = { row_plane(ctx, &tk, k, N, kDLFloat, 64), row_plane(ctx, &tl, limit, N, kDLFloat, 64),
                            row_plane(ctx, &tm, mask, N, kDLBool, 8) };
    eg_plan* p = planes[0] && planes[1] && planes[2] ? row_plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, N) : NULL;
    eg_runner* r = p && row_bind_planes(ctx, p, 3, planes) == EG_OK ? row_runner(ctx, &p, 1) : NULL;
    int rows_equal = r != NULL, one_launch_each = r != NULL, finished_keep = r != NULL;
    for (int j = 1; j <= CALLS && r; ++j) {
        struct eg_run_report rep = row_report();
        const eg_status s = eg_run(ctx, r, &rep);
        rows_equal &= s == EG_OK;
        int64_t live = 0;
        for (int64_t i = 0; i < N; ++i) {
            const int64_t want = mask0[i] ? 0 : (int64_t)limit[i] < (int64_t)j * steps ? (int64_t)limit[i] : (int64_t)j * steps;
            rows_equal &= k[i] == (double)want;
            live += !mask0[i] && (int64_t)limit[i] > (int64_t)(j - 1) * steps;
            finished_keep &= !mask0[i] || k[i] == 0.0;
        }
        one_launch_each &= rep.launches == (live > 0 ? 1 : 0);
    }
    char what[200];
    snprintf(what, sizeof(what), "%s: after each of %d one-step calls the planes equal the closed form of that many launches", what_unit, CALLS);
    row_check(rows_equal, what);
    snprintf(what, sizeof(what), "%s: each call launches once while any sample is live and not at all after the batch finished", what_unit);
    row_check(one_launch_each, what);
    snprintf(what, sizeof(what), "%s: a sample that was finished keeps its state through every call", what_unit);
    row_check(finished_keep, what);
    eg_runner_free(ctx, r);
    eg_plan_free(ctx, p);
    for (int i = 0; i < 3; ++i) eg_plane_free(ctx, planes[i]);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: step_history_test <fixture_unit library>\n");
        return 2;
    }
    eg_ctx* ctx = row_context();
    eg_unit* count1 = ctx ? row_unit(ctx, argv[1], "count1", 0xD1) : NULL;
    eg_unit* count3 = ctx ? row_unit(ctx, argv[1], "count3", 0xD3) : NULL;
    row_check(ctx && count1 && count3, "a host context and the count1 and count3 units of the fixture library");
    if (ctx && count1 && count3) {
        history_rows(ctx, count1, 1, "count1 (one step per launch)");
        history_rows(ctx, count3, 3, "count3 (three steps per launch)");
    }
    eg_unit_free(ctx, count1);
    eg_unit_free(ctx, count3);
    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
