/* SPDX-License-Identifier: Apache-2.0 */

/*
 * A parameter a graph reads through a one-cell plane: writing the cell is the whole update. The next replay of the same
 * recorded graph reads the new value, a graph that took the parameter by value keeps its bound value, a hundred
 * replays and reverses of one graph with a new parameter each time equal a graph recorded afresh at that parameter, bit
 * for bit, and the plane form costs no more than the by-value form of the same launch.
 *
 * The oracles are the closed forms of the fixture units: y = w x, z = y^2 with J = sum z gives dJ/dx = 2 w^2 x and
 * dJ/dw = sum 2 w x^2; and y = k x computed here.
 *
 * Usage: graph_param_update_test <fixture_graph library>
 */
#include "row_util.h"

#include <math.h>
#include <time.h>

#define N 16
#define BIG (1 << 18)
#define ITERATIONS 100
#define COST_FLOOR 1.10
#define COST_REPS 41

struct chain {
    double x[N], y[N], z[N], w[1], one[N], gx[N], gw[1];
    struct row_tensor tx, ty, tz, tw, t1, tgx, tgw;
    eg_plane *px, *py, *pz, *pw, *p1, *pgx, *pgw;
    eg_plan *scale, *square;
    eg_graph* graph;
};

/* y = w x, z = y^2 recorded as one reversible graph and replayed once at the parameter @p w. */
static int chain_new(eg_ctx* ctx, eg_unit* scale, eg_unit* scale_vjp, eg_unit* square, eg_unit* square_vjp, double w, struct chain* c) {
    memset(c, 0, sizeof(*c));
    for (int i = 0; i < N; ++i) c->x[i] = 0.5 + 0.3 * i, c->one[i] = 1.0;
    c->w[0] = w;
    c->px = row_plane(ctx, &c->tx, c->x, N, kDLFloat, 64), c->py = row_plane(ctx, &c->ty, c->y, N, kDLFloat, 64);
    c->pz = row_plane(ctx, &c->tz, c->z, N, kDLFloat, 64), c->pw = row_plane(ctx, &c->tw, c->w, 1, kDLFloat, 64);
    c->p1 = row_plane(ctx, &c->t1, c->one, N, kDLFloat, 64), c->pgx = row_plane(ctx, &c->tgx, c->gx, N, kDLFloat, 64);
    c->pgw = row_plane(ctx, &c->tgw, c->gw, 1, kDLFloat, 64);
    eg_plane* const a[] = { c->px, c->pw, c->py };
    eg_plane* const b[] = { c->py, c->pz };
    c->scale = row_plan_bound(ctx, scale, EG_STRUCTURE_HOST_SERIAL, N, 3, a, 0, NULL);
    c->square = row_plan_bound(ctx, square, EG_STRUCTURE_HOST_SERIAL, N, 2, b, 0, NULL);
    const struct eg_node_vjp vjps[]
        = { { sizeof(struct eg_node_vjp), 0, scale_vjp },
              { sizeof(struct eg_node_vjp), 1, square_vjp } };
    return c->scale && c->square && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, c->scale, NULL) == EG_OK &&
           eg_launch(ctx, c->square, NULL) == EG_OK && row_end_diff(ctx, 2, vjps, &c->graph) == EG_OK;
}

static void chain_free(eg_ctx* ctx, struct chain* c) {
    eg_graph_free(ctx, c->graph);
    eg_plan_free(ctx, c->scale), eg_plan_free(ctx, c->square);
    eg_plane* const all[] = { c->px, c->py, c->pz, c->pw, c->p1, c->pgx, c->pgw };
    for (int i = 0; i < 7; ++i) eg_plane_free(ctx, all[i]);
}

/* Replay and reverse (seed 1 on z) the graph of @p c at its current parameter. */
static int chain_step(eg_ctx* ctx, struct chain* c) {
    eg_plane* const in[] = { c->px, c->pw };
    eg_plane* const gr[] = { c->pgx, c->pgw };
    return eg_graph_launch(ctx, c->graph) == EG_OK && row_reverse(ctx, c->graph, c->pz, c->p1, 2, in, gr) == EG_OK;
}

static int close_to(const double* got, const double* want, int n) {
    for (int i = 0; i < n; ++i)
        if (fabs(got[i] - want[i]) > 1e-12 * (1.0 + fabs(want[i]))) return 0;
    return 1;
}

static void update_loop_rows(eg_ctx* ctx, eg_unit* const u[4]) {
    struct chain c;
    int built = chain_new(ctx, u[0], u[1], u[2], u[3], 0.3, &c);
    int closed_form = built, fresh_equal = built, one_graph = built, y_exact = built;
    for (int it = 0; it < ITERATIONS && built; ++it) {
        const double w = 0.3 + 0.01 * it;
        c.w[0] = w;                                      /* the update: a write to the parameter's cell */
        one_graph &= chain_step(ctx, &c);
        double want_gx[N], want_gw = 0.0;
        for (int i = 0; i < N; ++i) {
            want_gx[i] = 2.0 * w * w * c.x[i];
            want_gw += 2.0 * w * c.x[i] * c.x[i];
            y_exact &= c.y[i] == w * c.x[i];
        }
        closed_form &= close_to(c.gx, want_gx, N) && close_to(c.gw, &want_gw, 1);
        struct chain fresh;
        const int ok = chain_new(ctx, u[0], u[1], u[2], u[3], w, &fresh) && chain_step(ctx, &fresh);
        fresh_equal &= ok && memcmp(c.gx, fresh.gx, sizeof(c.gx)) == 0 && memcmp(c.gw, fresh.gw, sizeof(c.gw)) == 0;
        chain_free(ctx, &fresh);
    }
    row_check(built && one_graph, "one recorded graph replays and reverses 100 times, the parameter's cell rewritten before each");
    row_check(y_exact, "each replay reads the cell's new value: y == w * x bitwise at that iteration's w");
    row_check(closed_form, "each reverse gives dJ/dx = 2 w^2 x and dJ/dw = sum 2 w x^2 at that iteration's w");
    row_check(fresh_equal, "each gradient of the reused graph equals the one of a graph recorded afresh at that parameter, bit for bit");
    if (built) chain_free(ctx, &c);
}

static void by_value_rows(eg_ctx* ctx, eg_unit* uscale) {
    double x[N], y[N], k = 0.5;
    struct row_tensor tx, ty;
    for (int i = 0; i < N; ++i) x[i] = 0.5 + 0.3 * i;
    eg_plane* px = row_plane(ctx, &tx, x, N, kDLFloat, 64);
    eg_plane* py = row_plane(ctx, &ty, y, N, kDLFloat, 64);
    eg_plane* const planes[] = { px, NULL, py };
    eg_plan* p = row_plan_bound(ctx, uscale, EG_STRUCTURE_HOST_SERIAL, N, 3, planes, 1, &k);
    eg_graph* g = NULL;
    int ok = p && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, p, NULL) == EG_OK && eg_record_end(ctx, NULL, &g) == EG_OK;
    k = 2.0;   /* the caller's variable changes; the plan holds the value it was bound with */
    memset(y, 0, sizeof(y));
    ok = ok && eg_graph_launch(ctx, g) == EG_OK;
    int bound_value = 1;
    for (int i = 0; i < N; ++i) bound_value &= y[i] == 0.5 * x[i];
    row_check(ok && bound_value, "a graph that took the parameter by value keeps the value it was bound with: y == 0.5 x after the caller's variable became 2");
    eg_graph_free(ctx, g);
    eg_plan_free(ctx, p);
    eg_plane_free(ctx, px), eg_plane_free(ctx, py);
}

/* The best wall of each of two launches, taken alternately so that machine load meets both. */
static void paired_best(eg_ctx* ctx, eg_plan* a, eg_plan* b, double best[2]) {
    eg_plan* const arms[2] = { a, b };
    best[0] = best[1] = 1e30;
    for (int rep = 0; rep < COST_REPS; ++rep)
        for (int arm = 0; arm < 2; ++arm) {
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            eg_launch(ctx, arms[arm], NULL);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            const double s = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
            if (s < best[arm]) best[arm] = s;
        }
}

static void cost_row(eg_ctx* ctx, eg_unit* scale, eg_unit* uscale) {
    static double x[BIG], y_cell[BIG], y_value[BIG];
    double w[1] = { 0.5 }, k = 0.5;
    for (int i = 0; i < BIG; ++i) x[i] = -1.0 + 2.0 * (double)i / BIG;
    struct row_tensor tx, tc, tw, tv;
    eg_plane *px = row_plane(ctx, &tx, x, BIG, kDLFloat, 64), *pc = row_plane(ctx, &tc, y_cell, BIG, kDLFloat, 64);
    eg_plane *pw = row_plane(ctx, &tw, w, 1, kDLFloat, 64), *pv = row_plane(ctx, &tv, y_value, BIG, kDLFloat, 64);
    eg_plane* const cell[] = { px, pw, pc };
    eg_plane* const value[] = { px, NULL, pv };
    eg_plan* by_cell = row_plan_bound(ctx, scale, EG_STRUCTURE_HOST_SERIAL, BIG, 3, cell, 0, NULL);
    eg_plan* by_value = row_plan_bound(ctx, uscale, EG_STRUCTURE_HOST_SERIAL, BIG, 3, value, 1, &k);
    double best[2] = { 0.0, 0.0 };
    const int built = by_cell && by_value;
    if (built) {
        eg_launch(ctx, by_cell, NULL), eg_launch(ctx, by_value, NULL);   /* warm both arms */
        paired_best(ctx, by_cell, by_value, best);
    }
    printf("      %d samples: parameter plane %.0f us, by value %.0f us, ratio %.3f\n", BIG, best[0] * 1e6, best[1] * 1e6, best[0] / best[1]);
    row_check(built && memcmp(y_cell, y_value, sizeof(y_cell)) == 0 && best[0] / best[1] <= COST_FLOOR,
              "the same launch reading its parameter from a one-cell plane gives the by-value result bitwise and costs at most 1.10 of it");
    eg_plan_free(ctx, by_cell), eg_plan_free(ctx, by_value);
    eg_plane* const all[] = { px, pc, pw, pv };
    for (int i = 0; i < 4; ++i) eg_plane_free(ctx, all[i]);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: graph_param_update_test <fixture_graph library>\n");
        return 2;
    }
    eg_ctx* ctx = row_context();
    eg_unit* u[5] = { NULL, NULL, NULL, NULL, NULL };
    if (ctx) {
        u[0] = row_unit(ctx, argv[1], "scale", 0x10), u[1] = row_unit(ctx, argv[1], "scale_vjp", 0x11);
        u[2] = row_unit(ctx, argv[1], "square", 0x12), u[3] = row_unit(ctx, argv[1], "square_vjp", 0x13);
        u[4] = row_unit(ctx, argv[1], "uscale", 0x16);
    }
    row_check(u[0] && u[1] && u[2] && u[3] && u[4], "a host context and the scale, square, uscale units with their vjps of the graph fixture library");
    if (u[0] && u[1] && u[2] && u[3] && u[4]) {
        update_loop_rows(ctx, u);
        by_value_rows(ctx, u[4]);
        cost_row(ctx, u[0], u[4]);
    }
    for (int i = 0; i < 5; ++i) eg_unit_free(ctx, u[i]);
    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
