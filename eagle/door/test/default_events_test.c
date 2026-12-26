/* SPDX-License-Identifier: Apache-2.0 */

/*
 * The default event mode costs nothing: a runner made with the zeroed descriptor (events STEP, no record) runs bit for
 * bit as one that states every default, holds no refine results and no record, and says so by name when asked for them
 * or for a reverse.
 *
 * Usage: default_events_test <fixture_unit library>
 */
#include "row_util.h"

#define N 32

static double k[2][N], limit[N];
static unsigned char mask[2][N];

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: default_events_test <fixture_unit library>\n");
        return 2;
    }
    eg_ctx* ctx = row_context();
    eg_unit* unit = ctx ? row_unit(ctx, argv[1], "count1", 0xD1) : NULL;
    row_check(ctx && unit, "a host context and the count1 unit of the fixture library");
    if (!ctx || !unit) return 1;
    for (int64_t i = 0; i < N; ++i) limit[i] = (double)(1 + (i * 37) % 50);
    struct row_tensor tk[2], tl[2], tm[2];
    eg_plane* planes[2][3];
    eg_plan* plan[2];
    eg_runner* runner[2] = { NULL, NULL };
    for (int v = 0; v < 2; ++v) {
        planes[v][0] = row_plane(ctx, &tk[v], k[v], N, kDLFloat, 64);
        planes[v][1] = row_plane(ctx, &tl[v], limit, N, kDLFloat, 64);
        planes[v][2] = row_plane(ctx, &tm[v], mask[v], N, kDLBool, 8);
        plan[v] = row_plan(ctx, unit, EG_STRUCTURE_HOST_TEAM, N);
        if (plan[v] && row_bind_planes(ctx, plan[v], 3, planes[v]) != EG_OK) plan[v] = NULL;
    }
    /* variant 0: the zeroed descriptor; variant 1: every default stated */
    struct eg_runner_desc zeroed;
    memset(&zeroed, 0, sizeof(zeroed));
    zeroed.struct_size = sizeof(zeroed);
    zeroed.n_plans = 1, zeroed.plans = &plan[0], zeroed.max_steps = 1000;
    row_check(plan[0] && plan[1] && eg_runner_new(ctx, &zeroed, &runner[0]) == EG_OK, "eg_runner_new of the zeroed descriptor");
    runner[1] = plan[1] ? row_runner(ctx, &plan[1], 1000) : NULL;
    row_check(runner[1] != NULL, "eg_runner_new of the descriptor that states every default");
    if (!runner[0] || !runner[1]) return 1;
    struct eg_run_report rep[2] = { row_report(), row_report() };
    row_check(eg_run(ctx, runner[0], &rep[0]) == EG_OK && eg_run(ctx, runner[1], &rep[1]) == EG_OK, "eg_run of both runners");
    int same_state = memcmp(k[0], k[1], sizeof(k[0])) == 0 && memcmp(mask[0], mask[1], sizeof(mask[0])) == 0;
    int closed_form = 1;
    for (int64_t i = 0; i < N; ++i) closed_form &= k[0][i] == limit[i] && mask[0][i] != 0;
    row_check(same_state && closed_form, "the zeroed descriptor and the stated defaults give the same planes bitwise, each k at its limit");
    row_check(rep[0].finished == N && rep[0].steps == rep[1].steps && rep[0].launches == rep[1].launches && rep[0].reorders == 0 &&
                  rep[0].compactions == 0,
              "the same report: every sample finished, equal steps and launches, no reorder or compaction");
    struct eg_runner_figures fig;
    memset(&fig, 0, sizeof(fig));
    fig.struct_size = sizeof(fig);
    row_check(eg_runner_figures(ctx, runner[0], &fig) == EG_OK && fig.steps_reverse == EG_STEPS_REVERSE_PER_STEP && fig.reverse_passes == 0 &&
                  fig.reverse_bitwise == 0,
              "the figures of the default runner: per-step reverse mode and no reverse pass made");
    row_check(eg_run_events(ctx, runner[0], NULL, NULL) == EG_BAD_REQUEST && row_reason_has(ctx, "no refine run"),
              "eg_run_events of the default runner after a run: BAD_REQUEST, no refine run");
    row_check(eg_reverse(ctx, runner[0], NULL, NULL) == EG_BAD_REQUEST && row_reason_has(ctx, "the runner is not recorded"),
              "eg_reverse of the default runner after a run: BAD_REQUEST, the runner is not recorded");
    for (int v = 0; v < 2; ++v) {
        eg_runner_free(ctx, runner[v]);
        eg_plan_free(ctx, plan[v]);
        for (int i = 0; i < 3; ++i) eg_plane_free(ctx, planes[v][i]);
    }
    eg_unit_free(ctx, unit);
    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
