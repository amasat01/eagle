/* SPDX-License-Identifier: Apache-2.0 */

/*
 * Every entry that takes a handle refuses a handle that was never made and a handle the caller freed, of each kind, BAD_REQUEST
 * naming the kind; and a context the caller freed is refused as freed. The never-made handle points at zeroed memory that
 * looks like nothing the door made, so an entry that read it before checking it would not crash but would not refuse either.
 *
 * Usage: handle_rows_test <fixture_unit library>
 */
#include "row_util.h"

#include <stdlib.h>

#define N 8

static void probe(eg_ctx* ctx, const char* entry, const char* kind, const char* variant, eg_status status) {
    char what[240], needle[64];
    snprintf(what, sizeof(what), "%s on a %s %s handle: BAD_REQUEST, the reason names the %s", entry, variant, kind, kind);
    snprintf(needle, sizeof(needle), "%s is not a live handle", kind);
    row_check(status == EG_BAD_REQUEST && row_reason_has(ctx, needle), what);
}

/* One row per entry and kind and variant: @p call is the entry's call with the bad handle named h. */
#define ROW(entry, kind, type, never, freed, call) \
    do {                                           \
        type h = (never);                          \
        probe(ctx, entry, kind, "never-made", (call)); \
        h = (freed);                               \
        probe(ctx, entry, kind, "freed", (call));  \
    } while (0)

static int32_t host_fn(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes) {
    (void)user, (void)n, (void)planes;
    return 0;
}

static double ya[N], xa[N], ka[N], limit[N];
static unsigned char mask[N];
static int32_t order_words[N];

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: handle_rows_test <fixture_unit library>\n");
        return 2;
    }
    eg_ctx* ctx = row_context();
    eg_unit* axpb = ctx ? row_unit(ctx, argv[1], "axpb", 0xA1) : NULL;
    eg_unit* count1 = ctx ? row_unit(ctx, argv[1], "count1", 0xD1) : NULL;
    eg_unit* spare = ctx ? row_unit(ctx, argv[1], "axpb", 0xA1) : NULL;
    struct row_tensor ty, tx, tk, tl, tm, ts, to;
    eg_plane* y = ctx ? row_plane(ctx, &ty, ya, N, kDLFloat, 64) : NULL;
    eg_plane* x = ctx ? row_plane(ctx, &tx, xa, N, kDLFloat, 64) : NULL;
    eg_plane* k = ctx ? row_plane(ctx, &tk, ka, N, kDLFloat, 64) : NULL;
    eg_plane* l = ctx ? row_plane(ctx, &tl, limit, N, kDLFloat, 64) : NULL;
    eg_plane* m = ctx ? row_plane(ctx, &tm, mask, N, kDLBool, 8) : NULL;
    eg_plane* order_plane = ctx ? row_plane(ctx, &to, order_words, N, kDLInt, 32) : NULL;
    eg_plane* spare_plane = ctx ? row_plane(ctx, &ts, ya, N, kDLFloat, 64) : NULL;
    const double a = 2.0;
    eg_plane* axpb_planes[2] = { y, x };
    eg_plan* plan = axpb && y && x ? row_plan_bound(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, N, 2, axpb_planes, 2, &a) : NULL;
    {
        const int32_t slot = 3;
        const eg_value_kind kind = EG_VALUE_REAL;
        const eg_value value = { .r = 0.5 };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd), bd.n_uniforms = 1, bd.uniform_slots = &slot, bd.uniform_kinds = &kind, bd.uniform_values = &value;
        if (plan) eg_bind(ctx, plan, &bd);
    }
    eg_plane* count_planes[3] = { k, l, m };
    eg_plan* count_plan = count1 && k && l && m ? row_plan(ctx, count1, EG_STRUCTURE_HOST_TEAM, N) : NULL;
    eg_runner* runner = count_plan && row_bind_planes(ctx, count_plan, 3, count_planes) == EG_OK ? row_runner(ctx, &count_plan, 4) : NULL;
    struct eg_record_end_desc end_desc;
    memset(&end_desc, 0, sizeof(end_desc));
    end_desc.struct_size = sizeof(end_desc);
    eg_graph* graph = NULL;
    if (plan && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, plan, NULL) == EG_OK) eg_record_end(ctx, &end_desc, &graph);
    const int64_t shape[1] = { 8 };
    const int32_t axes[1] = { 0 };
    struct eg_fft_desc fd;
    memset(&fd, 0, sizeof(fd));
    fd.struct_size = sizeof(fd), fd.kind = EG_FFT_C2C, fd.norm = EG_FFT_NORM_BACKWARD, fd.dtype_bits = 64, fd.ndim = 1;
    fd.shape = shape, fd.n_axes = 1, fd.axes = axes;
    eg_fft* fft = NULL;
    eg_fft_new(ctx, &fd, &fft);
    struct eg_gemm_desc gd;
    memset(&gd, 0, sizeof(gd));
    gd.struct_size = sizeof(gd), gd.dtype_bits = 64, gd.a_rows = gd.a_cols = gd.b_rows = gd.b_cols = gd.c_rows = gd.c_cols = 2;
    eg_gemm* gemm = NULL;
    eg_gemm_new(ctx, &gd, &gemm);
    struct eg_host_node_desc nd;
    memset(&nd, 0, sizeof(nd));
    nd.struct_size = sizeof(nd), nd.name = "node", nd.fn = host_fn;
    eg_host_node* node = NULL;
    eg_host_node_new(ctx, &nd, &node);
    eg_event* event = NULL;
    eg_event_new(ctx, &event);
    row_check(ctx && axpb && count1 && y && x && plan && runner && graph && fft && gemm && node && event,
              "a context with a unit, planes, a plan, a runner, a graph, an fft, a gemm, a host node and an event to probe around");
    if (!(ctx && axpb && count1 && y && x && plan && runner && graph && fft && gemm && node && event)) return 1;

    /* One live handle of each kind is freed to give the "freed" handle; the never-made one is zeroed memory. */
    eg_unit* never_unit = calloc(1, 8192);
    eg_plane* never_plane = calloc(1, 8192);
    eg_plan* never_plan = calloc(1, 8192);
    eg_runner* never_runner = calloc(1, 8192);
    eg_graph* never_graph = calloc(1, 8192);
    eg_fft* never_fft = calloc(1, 8192);
    eg_gemm* never_gemm = calloc(1, 8192);
    eg_host_node* never_node = calloc(1, 8192);
    eg_event* never_event = calloc(1, 8192);
    eg_unit* freed_unit = spare;
    eg_plane* freed_plane = spare_plane;
    eg_plan* freed_plan = row_plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, N);
    eg_runner* freed_runner = NULL;
    {
        eg_plan* p = row_plan(ctx, count1, EG_STRUCTURE_HOST_TEAM, N);
        freed_runner = p && row_bind_planes(ctx, p, 3, count_planes) == EG_OK ? row_runner(ctx, &p, 4) : NULL;
        eg_runner_free(ctx, freed_runner);
        eg_plan_free(ctx, p);
    }
    eg_graph* freed_graph = NULL;
    if (eg_record_begin(ctx) == EG_OK && eg_launch(ctx, plan, NULL) == EG_OK) eg_record_end(ctx, &end_desc, &freed_graph);
    eg_fft* freed_fft = NULL;
    eg_fft_new(ctx, &fd, &freed_fft);
    eg_gemm* freed_gemm = NULL;
    eg_gemm_new(ctx, &gd, &freed_gemm);
    eg_host_node* freed_node = NULL;
    eg_host_node_new(ctx, &nd, &freed_node);
    eg_event* freed_event = NULL;
    eg_event_new(ctx, &freed_event);
    eg_unit_free(ctx, freed_unit);
    eg_plane_free(ctx, freed_plane);
    eg_plan_free(ctx, freed_plan);
    eg_graph_free(ctx, freed_graph);
    eg_fft_free(ctx, freed_fft);
    eg_gemm_free(ctx, freed_gemm);
    eg_host_node_free(ctx, freed_node);
    eg_event_free(ctx, freed_event);
    row_check(freed_plan && freed_runner && freed_graph && freed_fft && freed_gemm && freed_node && freed_event, "a handle of each kind made and freed to probe with");

    const int32_t slot0[1] = { 0 };
    int32_t i32 = 0, i32s[4];
    int64_t i64[4];
    uint64_t u64[2];
    double ms = 0;
    const void* table = NULL;
    uint32_t access[1] = { EG_ACCESS_READ };

    /* units */
    ROW("eg_unit_made_slots", "unit", eg_unit*, never_unit, freed_unit, eg_unit_made_slots(ctx, h, 4, i32s, &i32));
    ROW("eg_unit_slot_names", "unit", eg_unit*, never_unit, freed_unit, eg_unit_slot_names(ctx, h, 0, NULL, &i32));
    ROW("eg_unit_free", "unit", eg_unit*, never_unit, freed_unit, eg_unit_free(ctx, h));
    {
        struct eg_plan_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d), d.structure = EG_STRUCTURE_HOST_SERIAL, d.n_samples = N;
        eg_plan* out = NULL;
        d.unit = never_unit;
        probe(ctx, "eg_plan_new", "unit", "never-made", eg_plan_new(ctx, &d, &out));
        d.unit = freed_unit;
        probe(ctx, "eg_plan_new", "unit", "freed", eg_plan_new(ctx, &d, &out));
    }
    /* planes */
    ROW("eg_plane_free", "plane", eg_plane*, never_plane, freed_plane, eg_plane_free(ctx, h));
    ROW("eg_plane_dlpack", "plane", eg_plane*, never_plane, freed_plane, eg_plane_dlpack(ctx, h, (struct DLManagedTensorVersioned**)&table));
    ROW("eg_copy src", "plane", eg_plane*, never_plane, freed_plane, eg_copy(ctx, h, y));
    ROW("eg_copy dst", "plane", eg_plane*, never_plane, freed_plane, eg_copy(ctx, x, h));
    ROW("eg_bind", "plane", eg_plane*, never_plane, freed_plane, row_bind_planes(ctx, plan, 1, &h));
    ROW("eg_fft_run in", "plane", eg_plane*, never_plane, freed_plane, eg_fft_run(ctx, fft, h, y));
    ROW("eg_fft_run out", "plane", eg_plane*, never_plane, freed_plane, eg_fft_run(ctx, fft, x, h));
    ROW("eg_gemm_run a", "plane", eg_plane*, never_plane, freed_plane, eg_gemm_run(ctx, gemm, h, y, x));
    ROW("eg_gemm_run b", "plane", eg_plane*, never_plane, freed_plane, eg_gemm_run(ctx, gemm, y, h, x));
    ROW("eg_gemm_run c", "plane", eg_plane*, never_plane, freed_plane, eg_gemm_run(ctx, gemm, y, x, h));
    ROW("eg_host_call", "plane", eg_plane*, never_plane, freed_plane, eg_host_call(ctx, node, 1, &h, access));
    eg_record_begin(ctx);
    ROW("eg_record_wait", "plane", eg_plane*, never_plane, freed_plane, eg_record_wait(ctx, 1, &h));
    eg_record_abort(ctx);
    ROW("eg_run_events t_stop", "plane", eg_plane*, never_plane, freed_plane, eg_run_events(ctx, runner, h, y));
    ROW("eg_run_events status", "plane", eg_plane*, never_plane, freed_plane, eg_run_events(ctx, runner, y, h));
    {
        struct eg_reduce_desc d;
        memset(&d, 0, sizeof(d));
        d.struct_size = sizeof(d), d.in = x, d.out = y;
        ROW("eg_reduce in", "plane", eg_plane*, never_plane, freed_plane, (d.in = h, eg_reduce(ctx, &d)));
        d.in = x;
        ROW("eg_reduce out", "plane", eg_plane*, never_plane, freed_plane, (d.out = h, eg_reduce(ctx, &d)));
        struct eg_scan_desc s;
        memset(&s, 0, sizeof(s));
        s.struct_size = sizeof(s), s.in = x, s.out = y;
        ROW("eg_scan in", "plane", eg_plane*, never_plane, freed_plane, (s.in = h, eg_scan(ctx, &s)));
        s.in = x;
        ROW("eg_scan out", "plane", eg_plane*, never_plane, freed_plane, (s.out = h, eg_scan(ctx, &s)));
        struct eg_compact_desc c;
        memset(&c, 0, sizeof(c));
        c.struct_size = sizeof(c), c.keep = m, c.kept = y, c.count = k;
        ROW("eg_compact keep", "plane", eg_plane*, never_plane, freed_plane, (c.keep = h, eg_compact(ctx, &c)));
        struct eg_order_desc o;
        memset(&o, 0, sizeof(o));
        o.struct_size = sizeof(o), o.keys = x, o.order = y, o.starts = k;
        ROW("eg_order_by_key keys", "plane", eg_plane*, never_plane, freed_plane, (o.keys = h, eg_order_by_key(ctx, &o)));
        struct eg_reorder_desc r;
        memset(&r, 0, sizeof(r));
        r.struct_size = sizeof(r), r.planes = &x, r.n_planes = 1, r.order = y;
        ROW("eg_reorder order", "plane", eg_plane*, never_plane, freed_plane, (r.order = h, eg_reorder(ctx, &r)));
        eg_plane* listed[1];
        ROW("eg_reorder planes", "plane", eg_plane*, never_plane, freed_plane, (listed[0] = h, r.order = order_plane, r.planes = listed, eg_reorder(ctx, &r)));
    }
    /* plans */
    ROW("eg_plan_free", "plan", eg_plan*, never_plan, freed_plan, eg_plan_free(ctx, h));
    ROW("eg_bind", "plan", eg_plan*, never_plan, freed_plan, row_bind_planes(ctx, h, 1, &x));
    ROW("eg_plan_unbind", "plan", eg_plan*, never_plan, freed_plan, eg_plan_unbind(ctx, h, 1, slot0));
    ROW("eg_clear", "plan", eg_plan*, never_plan, freed_plan, eg_clear(ctx, h, 1, slot0));
    ROW("eg_set_count", "plan", eg_plan*, never_plan, freed_plan, eg_set_count(ctx, h, 4));
    ROW("eg_launch", "plan", eg_plan*, never_plan, freed_plan, eg_launch(ctx, h, NULL));
    ROW("eg_launch_block", "plan", eg_plan*, never_plan, freed_plan, eg_launch_block(ctx, h, 0, NULL));
    ROW("eg_plan_partitions", "plan", eg_plan*, never_plan, freed_plan, eg_plan_partitions(ctx, h, 0, NULL, NULL, &i32));
    ROW("eg_plan_tiles", "plan", eg_plan*, never_plan, freed_plan, eg_plan_tiles(ctx, h, u64, u64 + 1));
    ROW("eg_plan_device_capacity", "plan", eg_plan*, never_plan, freed_plan, eg_plan_device_capacity(ctx, h, i64, i64 + 1));
    {
        struct eg_entry_figures ef;
        memset(&ef, 0, sizeof(ef));
        ef.struct_size = sizeof(ef);
        ROW("eg_plan_entry_figures", "plan", eg_plan*, never_plan, freed_plan, eg_plan_entry_figures(ctx, h, &ef));
        struct eg_plan_counters pc;
        memset(&pc, 0, sizeof(pc));
        pc.struct_size = sizeof(pc);
        ROW("eg_plan_counters", "plan", eg_plan*, never_plan, freed_plan, eg_plan_counters(ctx, h, &pc, NULL, 0, &i32));
        struct eg_runner_desc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = sizeof(rd), rd.n_plans = 1, rd.max_steps = 4;
        eg_runner* out = NULL;
        ROW("eg_runner_new", "plan", eg_plan*, never_plan, freed_plan, (rd.plans = &h, eg_runner_new(ctx, &rd, &out)));
    }
    /* runners */
    ROW("eg_runner_free", "runner", eg_runner*, never_runner, freed_runner, eg_runner_free(ctx, h));
    ROW("eg_runner_reset", "runner", eg_runner*, never_runner, freed_runner, eg_runner_reset(ctx, h));
    {
        struct eg_run_report rep = row_report();
        ROW("eg_run", "runner", eg_runner*, never_runner, freed_runner, eg_run(ctx, h, &rep));
        eg_graph* out = NULL;
        ROW("eg_runner_graph", "runner", eg_runner*, never_runner, freed_runner, eg_runner_graph(ctx, h, &out));
        struct eg_runner_figures rf;
        memset(&rf, 0, sizeof(rf));
        rf.struct_size = sizeof(rf);
        ROW("eg_runner_figures", "runner", eg_runner*, never_runner, freed_runner, eg_runner_figures(ctx, h, &rf));
        ROW("eg_run_events", "runner", eg_runner*, never_runner, freed_runner, eg_run_events(ctx, h, y, x));
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd);
        ROW("eg_reverse", "runner", eg_runner*, never_runner, freed_runner, eg_reverse(ctx, h, &bd, &bd));
    }
    /* graphs */
    ROW("eg_graph_launch", "graph", eg_graph*, never_graph, freed_graph, eg_graph_launch(ctx, h));
    {
        struct eg_graph_reverse_desc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = sizeof(rd);
        ROW("eg_graph_reverse", "graph", eg_graph*, never_graph, freed_graph, eg_graph_reverse(ctx, h, &rd));
        struct eg_graph_description gdsc;
        memset(&gdsc, 0, sizeof(gdsc));
        gdsc.struct_size = sizeof(gdsc);
        ROW("eg_graph_describe", "graph", eg_graph*, never_graph, freed_graph, eg_graph_describe(ctx, h, &gdsc));
    }
    ROW("eg_graph_member_nodes", "graph", eg_graph*, never_graph, freed_graph, eg_graph_member_nodes(ctx, h, "tick", 0, NULL, &i32));
    ROW("eg_graph_node_toggleable", "graph", eg_graph*, never_graph, freed_graph, eg_graph_node_toggleable(ctx, h, 0, &i32));
    ROW("eg_graph_node_enabled", "graph", eg_graph*, never_graph, freed_graph, eg_graph_node_enabled(ctx, h, 0, &i32));
    ROW("eg_graph_node_enable", "graph", eg_graph*, never_graph, freed_graph, eg_graph_node_enable(ctx, h, 0, 1));
    ROW("eg_graph_host_table", "graph", eg_graph*, never_graph, freed_graph, eg_graph_host_table(ctx, h, &table));
    ROW("eg_graph_driver_graph", "graph", eg_graph*, never_graph, freed_graph, eg_graph_driver_graph(ctx, h, u64));
    ROW("eg_graph_free", "graph", eg_graph*, never_graph, freed_graph, eg_graph_free(ctx, h));
    /* ffts, gemms, host nodes, events */
    ROW("eg_fft_run", "fft", eg_fft*, never_fft, freed_fft, eg_fft_run(ctx, h, x, y));
    ROW("eg_fft_free", "fft", eg_fft*, never_fft, freed_fft, eg_fft_free(ctx, h));
    ROW("eg_gemm_run", "gemm", eg_gemm*, never_gemm, freed_gemm, eg_gemm_run(ctx, h, y, x, y));
    ROW("eg_gemm_free", "gemm", eg_gemm*, never_gemm, freed_gemm, eg_gemm_free(ctx, h));
    ROW("eg_host_call", "host node", eg_host_node*, never_node, freed_node, eg_host_call(ctx, h, 1, &x, access));
    ROW("eg_host_node_free", "host node", eg_host_node*, never_node, freed_node, eg_host_node_free(ctx, h));
    ROW("eg_event_free", "event", eg_event*, never_event, freed_event, eg_event_free(ctx, h));
    ROW("eg_event_record", "event", eg_event*, never_event, freed_event, eg_event_record(ctx, h));
    ROW("eg_event_wait", "event", eg_event*, never_event, freed_event, eg_event_wait(ctx, h));
    ROW("eg_event_elapsed start", "event", eg_event*, never_event, freed_event, eg_event_elapsed(ctx, h, event, &ms));
    ROW("eg_event_elapsed stop", "event", eg_event*, never_event, freed_event, eg_event_elapsed(ctx, event, h, &ms));

    /* a handle the caller freed that a holder keeps is refused to the caller by name; the holder still runs it */
    {
        eg_plane* hy = row_plane(ctx, &ty, ya, N, kDLFloat, 64);
        eg_plane* hx = row_plane(ctx, &tx, xa, N, kDLFloat, 64);
        eg_plane* held_planes[2] = { hy, hx };
        eg_plan* held = hy && hx ? row_plan_bound(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, N, 2, held_planes, 2, &a) : NULL;
        const int32_t slot = 3;
        const eg_value_kind kind = EG_VALUE_REAL;
        const eg_value value = { .r = 0.5 };
        struct eg_bind_desc bd;
        memset(&bd, 0, sizeof(bd));
        bd.struct_size = sizeof(bd), bd.n_uniforms = 1, bd.uniform_slots = &slot, bd.uniform_kinds = &kind, bd.uniform_values = &value;
        eg_graph* running = NULL;
        const int made = held && eg_bind(ctx, held, &bd) == EG_OK && eg_record_begin(ctx) == EG_OK && eg_launch(ctx, held, NULL) == EG_OK &&
                         eg_record_end(ctx, &end_desc, &running) == EG_OK;
        row_check(made, "a graph that records a launch of a plan, to hold it");
        eg_plan_free(ctx, held);
        eg_plane_free(ctx, hy);
        eg_unit_free(ctx, axpb);
        row_check(eg_launch(ctx, held, NULL) == EG_BAD_REQUEST && row_reason_has(ctx, "plan: freed by the caller"),
                  "a plan the caller freed is refused while a graph runs it: eg_launch names it freed by the caller");
        row_check(eg_plane_dlpack(ctx, hy, (struct DLManagedTensorVersioned**)&table) == EG_BAD_REQUEST && row_reason_has(ctx, "plane: freed by the caller"),
                  "a plane the caller freed is refused while a plan binds it");
        row_check(row_plan(ctx, axpb, EG_STRUCTURE_HOST_SERIAL, N) == NULL && row_reason_has(ctx, "unit: freed by the caller"),
                  "a unit the caller freed is refused for a new plan while a plan holds it");
        row_check(eg_graph_launch(ctx, running) == EG_OK, "the graph still runs the plan the caller freed");
        row_check(eg_plan_free(ctx, held) == EG_BAD_REQUEST && row_reason_has(ctx, "plan: already freed by the caller"), "a second free of the plan names it already freed by the caller");
        eg_graph_free(ctx, running);
    }

    /* a failed load gives back every reference it took: the dependency freed once by the caller is then gone, not kept */
    {
        eg_unit* dep = row_unit(ctx, argv[1], "axpb", 0xA1);
        struct eg_unit_ref ref;
        memset(&ref, 0, sizeof(ref));
        ref.struct_size = sizeof(ref), ref.name = "sga_staged";
        memset(ref.digest, 0xC9, EG_DIGEST_BYTES);
        eg_unit* const deps[1] = { dep };
        struct eg_unit_load_desc ld;
        memset(&ld, 0, sizeof(ld));
        ld.struct_size = sizeof(ld), ld.path = argv[1], ld.unit = &ref, ld.n_deps = 1, ld.deps = deps;
        eg_unit* staged = NULL;
        const eg_status load = eg_unit_load(ctx, &ld, &staged);
        row_check(dep && load != EG_OK && staged == NULL, "a unit with a stage and an AUTO set that is not in deps fails to load");
        row_check(eg_unit_free(ctx, dep) == EG_OK && eg_unit_free(ctx, dep) == EG_BAD_REQUEST && row_reason_has(ctx, "unit is not a live handle"),
                  "a failed load leaves every dependency's count as before: freed by its caller once, the dependency is gone (no reference of the failed load keeps it)");
    }

    /* a context the caller freed is refused as freed, by every entry, and says so */
    eg_ctx* gone = row_context();
    eg_ctx_free(gone);
    char text[128];
    size_t len = 0;
    row_check(eg_ctx_info(gone, &(struct eg_ctx_info){ .struct_size = sizeof(struct eg_ctx_info) }) == EG_BAD_REQUEST &&
                  eg_error(gone, text, sizeof(text), &len) == EG_OK && strcmp(text, "context: freed by the caller") == 0,
              "a context the caller freed is refused as freed: eg_ctx_info BAD_REQUEST, eg_error says \"context: freed by the caller\"");
    row_check(eg_ctx_free(gone) == EG_BAD_REQUEST, "eg_ctx_free of a freed context is refused");
    row_check(eg_launch(gone, plan, NULL) == EG_BAD_REQUEST && eg_host_threads(gone, 1) == EG_BAD_REQUEST, "other entries refuse a freed context too");

    eg_ctx_free(ctx);
    return row_failures ? 1 : 0;
}
