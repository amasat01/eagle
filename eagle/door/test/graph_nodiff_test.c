/* SPDX-License-Identifier: Apache-2.0 */

/*
 * A launch that is not differentiated: a controller that rewrites a parameter's cell gets no vjp. Run after the model it
 * leaves the gradient of the model as it would be were the controller not there, the cell read at the value the model saw.
 * Run before the model, the adjoint of the cell it wrote reaches the controller, and the reverse is refused by name rather
 * than answered without it: the door has no statement that a cell takes no gradient.
 *
 * The model is y = w x (the "scale" unit, w a one-cell plane) with J = sum y, so dJ/dx = w and dJ/dw = sum x; the
 * controller is the same unit over one sample, w <- 0.5 * base with base = 3, so the cell holds 1.5 after the controller has
 * run (a graph that can be reversed refuses a launch whose input and output are one plane, so the controller reads another
 * cell). The oracles are those closed forms.
 *
 * Usage: graph_nodiff_test <fixture_graph library>
 */
#include "row_util.h"

#include <math.h>

#define N 16
#define REPLAYS 3

struct rig {
    double x[N], y[N], w[1], base[1], half[1], one[N], gx[N];
    struct row_tensor tx, ty, tw, tb, th, t1, tg;
    eg_plane *px, *py, *pw, *pb, *ph, *p1, *pg;
};

static void rig_new(eg_ctx* ctx, struct rig* r) {
    memset(r, 0, sizeof(*r));
    for (int i = 0; i < N; ++i) r->x[i] = 0.5 + 0.3 * i, r->one[i] = 1.0;
    r->w[0] = 0.8, r->base[0] = 3.0, r->half[0] = 0.5;
    r->px = row_plane(ctx, &r->tx, r->x, N, kDLFloat, 64), r->py = row_plane(ctx, &r->ty, r->y, N, kDLFloat, 64);
    r->pw = row_plane(ctx, &r->tw, r->w, 1, kDLFloat, 64), r->ph = row_plane(ctx, &r->th, r->half, 1, kDLFloat, 64);
    r->pb = row_plane(ctx, &r->tb, r->base, 1, kDLFloat, 64);
    r->p1 = row_plane(ctx, &r->t1, r->one, N, kDLFloat, 64), r->pg = row_plane(ctx, &r->tg, r->gx, N, kDLFloat, 64);
}

static void rig_free(eg_ctx* ctx, struct rig* r) {
    eg_plane* const all[] = { r->px, r->py, r->pw, r->pb, r->ph, r->p1, r->pg };
    for (int i = 0; i < 7; ++i) eg_plane_free(ctx, all[i]);
}

/* The cell the controller writes is an intermediate plane: its gradient is the cotangent at the controller's write, the sum of x
 * (the model's reduced gradient of w), which does not need the controller reversed. Asked beside x, which only the model reads,
 * the same call also gives dJ/dx = 1.5; asked beside base, which the controller reads, the sweep must pass through the controller
 * and is refused by name. */
static void cell_rows(eg_ctx* ctx, struct rig* r, eg_graph* graph) {
    double gw[1] = { -999.0 }, gb[1] = { -999.0 }, sum = 0.0;
    struct row_tensor tgw, tgb;
    eg_plane* const pgw = row_plane(ctx, &tgw, gw, 1, kDLFloat, 64);
    eg_plane* const pgb = row_plane(ctx, &tgb, gb, 1, kDLFloat, 64);
    for (int i = 0; i < N; ++i) sum += r->x[i];
    int ok = pgw && pgb && eg_graph_launch(ctx, graph) == EG_OK;
    eg_plane* const at[] = { r->pw }, * const at_grad[] = { pgw };
    ok = ok && row_reverse(ctx, graph, r->py, r->p1, 1, at, at_grad) == EG_OK && fabs(gw[0] - sum) < 1e-12;
    row_check(ok, "the cotangent at a cell a launch with no vjp writes is the sum of x, the controller not reversed");
    eg_plane* const both[] = { r->pw, r->px }, * const both_grads[] = { pgw, r->pg };
    gw[0] = -999.0;
    ok = ok && row_reverse(ctx, graph, r->py, r->p1, 2, both, both_grads) == EG_OK && fabs(gw[0] - sum) < 1e-12;
    for (int i = 0; i < N; ++i) ok &= r->gx[i] == 1.5;
    row_check(ok, "asked beside x, which only the model reads, the same cotangent and dJ/dx = 1.5 come back");
    eg_plane* const upstream[] = { r->pw, r->pb }, * const upstream_grads[] = { pgw, pgb };
    ok = ok && row_reverse(ctx, graph, r->py, r->p1, 2, upstream, upstream_grads) == EG_BAD_REQUEST && row_reason_has(ctx, "a gradient flows through launch 0")
        && row_reason_has(ctx, "has no vjp");
    row_check(ok, "asked beside base, which the controller reads, the reverse is refused by name: the sweep must pass through it");
    eg_plane_free(ctx, pgw), eg_plane_free(ctx, pgb);
}

/* Record the model and the controller in the order @p controller_first; only the model gets a vjp. Replay and reverse
 * REPLAYS times; the gradient of x each time must be the cell's value as the model read it. */
static void controller_rows(eg_ctx* ctx, eg_unit* scale, eg_unit* scale_vjp, int controller_first, const char* order) {
    struct rig r;
    rig_new(ctx, &r);
    eg_plane* const model_planes[] = { r.px, r.pw, r.py };
    eg_plane* const control_planes[] = { r.pb, r.ph, r.pw };   /* w <- 0.5 * base, over one sample */
    eg_plan* model = row_plan_bound(ctx, scale, EG_STRUCTURE_HOST_SERIAL, N, 3, model_planes, 0, NULL);
    eg_plan* control = row_plan_bound(ctx, scale, EG_STRUCTURE_HOST_SERIAL, 1, 3, control_planes, 0, NULL);
    int ok = model && control && eg_record_begin(ctx) == EG_OK;
    if (controller_first) ok = ok && eg_launch(ctx, control, NULL) == EG_OK;
    ok = ok && eg_launch(ctx, model, NULL) == EG_OK;
    if (!controller_first) ok = ok && eg_launch(ctx, control, NULL) == EG_OK;
    const struct eg_node_vjp vjps[] = { { sizeof(struct eg_node_vjp),
        controller_first ? 1 : 0, scale_vjp } };
    eg_graph* graph = NULL;
    ok = ok && row_end_diff(ctx, 1, vjps, &graph) == EG_OK;
    int gradient = ok, y_read = ok, refused = ok;
    for (int replay = 0; replay < REPLAYS && ok; ++replay) {
        const double before = r.w[0];
        eg_plane* const in[] = { r.px };
        eg_plane* const gr[] = { r.pg };
        const int launched = eg_graph_launch(ctx, graph) == EG_OK;
        const double read = controller_first ? 1.5 : before;
        for (int i = 0; i < N; ++i) y_read &= launched && r.y[i] == read * r.x[i];
        const eg_status reversed = row_reverse(ctx, graph, r.py, r.p1, 1, in, gr);
        if (controller_first) {
            refused &= reversed == EG_BAD_REQUEST && row_reason_has(ctx, "a gradient flows through launch 0") && row_reason_has(ctx, "has no vjp");
            continue;
        }
        gradient &= reversed == EG_OK;
        for (int i = 0; i < N; ++i) gradient &= r.gx[i] == read;
        gradient &= r.w[0] == 1.5;   /* the controller ran in this replay */
    }
    char what[240];
    snprintf(what, sizeof(what), "controller %s with no vjp: the model's output is the cell as it read it times x", order);
    row_check(y_read, what);
    if (controller_first)
        row_check(refused, "controller before the model with no vjp: eg_graph_reverse refused BAD_REQUEST, naming launch 0 which has no vjp, every replay");
    else {
        snprintf(what, sizeof(what), "controller %s with no vjp: each of %d replays and reverses gives dJ/dx = the cell as the model read it", order, REPLAYS);
        row_check(gradient, what);
    }
    if (controller_first)
        cell_rows(ctx, &r, graph);
    eg_graph_free(ctx, graph);
    eg_plan_free(ctx, model), eg_plan_free(ctx, control);
    rig_free(ctx, &r);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: graph_nodiff_test <fixture_graph library>\n");
        return 2;
    }
    eg_ctx* ctx = row_context();
    eg_unit* scale = ctx ? row_unit(ctx, argv[1], "scale", 0x10) : NULL;
    eg_unit* scale_vjp = ctx ? row_unit(ctx, argv[1], "scale_vjp", 0x11) : NULL;
    row_check(scale && scale_vjp, "a host context and the scale unit with its vjp of the graph fixture library");
    if (scale && scale_vjp) {
        controller_rows(ctx, scale, scale_vjp, 0, "after the model");
        controller_rows(ctx, scale, scale_vjp, 1, "before the model");
    }
    eg_unit_free(ctx, scale), eg_unit_free(ctx, scale_vjp);
    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
