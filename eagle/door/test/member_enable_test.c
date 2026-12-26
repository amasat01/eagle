/* SPDX-License-Identifier: Apache-2.0 */

/*
 * Member enable on a host graph: the members of a recorded graph (the launches of a unit, found by name) are switched on and off
 * between replays without recording again. The members are three launches of the unit "tick", each over a cell of its own, so a
 * replay's effect on a cell says which members ran: the cell grows by one when its member ran and stays when it did not.
 *
 * Usage: member_enable_test <libfixture_unit.so>
 */
#define _POSIX_C_SOURCE 200809L
#include "row_util.h"

#define MEMBERS 3

struct rig {
    int64_t cell[MEMBERS];
    struct row_tensor tensor[MEMBERS];
    eg_plane* plane[MEMBERS];
    eg_plan* plan[MEMBERS];
};

/* A graph of one launch per member, in order, over the rig's cells. */
static eg_graph* record_members(eg_ctx* ctx, struct rig* r) {
    eg_graph* g = NULL;
    int ok = eg_record_begin(ctx) == EG_OK;
    for (int m = 0; m < MEMBERS; ++m) ok = ok && eg_launch(ctx, r->plan[m], NULL) == EG_OK;
    return ok && eg_record_end(ctx, NULL, &g) == EG_OK ? g : NULL;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: member_enable_test <libfixture_unit.so>\n");
        return 2;
    }
    eg_ctx* ctx = row_context();
    eg_unit* tick = ctx ? row_unit(ctx, argv[1], "tick", 0xB8) : NULL;
    row_check(tick != NULL, "a host context and the unit tick");
    if (tick == NULL) return 1;
    struct rig r;
    memset(&r, 0, sizeof(r));
    int built = 1;
    for (int m = 0; m < MEMBERS; ++m) {
        r.plane[m] = row_plane(ctx, &r.tensor[m], &r.cell[m], 1, kDLInt, 64);
        r.plan[m] = row_plan_bound(ctx, tick, EG_STRUCTURE_HOST_SERIAL, 1, 1, &r.plane[m], 0, NULL);
        built = built && r.plan[m] != NULL;
    }
    eg_graph* g = built ? record_members(ctx, &r) : NULL;
    row_check(g != NULL, "a graph of three launches of tick over three cells");
    if (g == NULL) return 1;

    int32_t nodes[MEMBERS + 1], n = 0, n_nodes = 0;
    struct eg_graph_description d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    const int listed = eg_graph_member_nodes(ctx, g, "tick", MEMBERS + 1, nodes, &n) == EG_OK && eg_graph_describe(ctx, g, &d) == EG_OK;
    n_nodes = (int32_t)d.n_nodes;
    row_check(listed && n == MEMBERS && n_nodes == MEMBERS && nodes[0] == 0 && nodes[1] == 1 && nodes[2] == 2,
              "the members named tick are the graph's three nodes, disjoint and covering it, in recording order");

    /* every on/off pattern of the three members, in an order that turns each member on and off more than once, against the one graph */
    int exact = 1, states_read_back = 1;
    for (int pass = 0; pass < 2; ++pass)
        for (int pattern = 0; pattern < (1 << MEMBERS); ++pattern) {
            const int bits = pass == 0 ? pattern : (1 << MEMBERS) - 1 - pattern;
            int64_t before[MEMBERS];
            for (int m = 0; m < MEMBERS; ++m) {
                int32_t on = -1;
                const int on_wanted = (bits >> m) & 1;
                states_read_back &= eg_graph_node_enable(ctx, g, nodes[m], on_wanted) == EG_OK && eg_graph_node_enabled(ctx, g, nodes[m], &on) == EG_OK && on == on_wanted;
                before[m] = r.cell[m];
            }
            exact &= eg_graph_launch(ctx, g) == EG_OK;
            for (int m = 0; m < MEMBERS; ++m) exact &= r.cell[m] - before[m] == ((bits >> m) & 1);
        }
    row_check(states_read_back, "eg_graph_node_enabled reads back what eg_graph_node_enable set, for each member");
    row_check(exact, "sixteen replays of one graph over every on/off pattern of its members and its complement, with no new recording: a member's cell grows by one exactly when it was on");

    /* everything back on: the graph is the one never switched, replayed as often */
    for (int m = 0; m < MEMBERS; ++m) eg_graph_node_enable(ctx, g, nodes[m], 1);
    struct rig twin;
    memset(&twin, 0, sizeof(twin));
    for (int m = 0; m < MEMBERS; ++m) {
        twin.plane[m] = row_plane(ctx, &twin.tensor[m], &twin.cell[m], 1, kDLInt, 64);
        twin.plan[m] = row_plan_bound(ctx, tick, EG_STRUCTURE_HOST_SERIAL, 1, 1, &twin.plane[m], 0, NULL);
    }
    eg_graph* never_switched = record_members(ctx, &twin);
    int64_t before[MEMBERS];
    memcpy(before, r.cell, sizeof(before));
    int equal = never_switched != NULL;
    for (int k = 0; equal && k < 5; ++k) equal = eg_graph_launch(ctx, g) == EG_OK && eg_graph_launch(ctx, never_switched) == EG_OK;
    for (int m = 0; m < MEMBERS; ++m) equal &= r.cell[m] - before[m] == twin.cell[m] && twin.cell[m] == 5;
    row_check(equal, "a graph switched on again after its patterns does what a never switched twin does: five replays add five to every cell, both");

    eg_graph_free(ctx, never_switched);
    eg_graph_free(ctx, g);
    for (int m = 0; m < MEMBERS; ++m) {
        eg_plan_free(ctx, r.plan[m]), eg_plane_free(ctx, r.plane[m]);
        eg_plan_free(ctx, twin.plan[m]), eg_plane_free(ctx, twin.plane[m]);
    }
    eg_unit_free(ctx, tick);
    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
