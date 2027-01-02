// SPDX-License-Identifier: Apache-2.0

// The extern "C" shims of eagle-door/1: each enters the context through
// `door::call` (thread, process and refusal checks; no exception crosses)
// and runs its body. The functions this build does not have yet are defined
// too, refusing EG_NOT_WRITTEN with a reason naming them, so the library
// links whole.
#include "eagle/door/Context.h"
#include "eagle/door/device/Seam.h"
#include "eagle/door/host/Graph.h"
#include "eagle/door/host/Shape.h"

#define EG_EXPORT extern "C" __attribute__((visibility("default")))

namespace door = eagle::door;

// ---- context ---------------------------------------------------------------

EG_EXPORT eg_status eg_ctx_new(const struct eg_ctx_settings* settings, eg_ctx** out) {
    return door::ctx_new(settings, out);
}

EG_EXPORT eg_status eg_ctx_free(eg_ctx* ctx) {
    if (ctx == nullptr) return EG_OK;
    bool deferred = false;
    const eg_status status = door::call(
        ctx, [&deferred](door::Context& c) { deferred = door::ctx_close(c); },
        true, true);
    if (status != EG_OK
        && (door::head_kind(ctx) != door::HeadKind::Live
            || !door::forked(*ctx->body)))
        return status;
    if (!deferred)
        door::ctx_delete(*ctx->body);
    return EG_OK;
}

EG_EXPORT eg_status eg_error(eg_ctx* ctx, char* buf, size_t cap, size_t* len) {
    return door::error_read(ctx, buf, cap, len);
}

EG_EXPORT eg_status eg_ctx_info(eg_ctx* ctx, struct eg_ctx_info* out) {
    return door::call(ctx, [out](door::Context& c) { door::ctx_info(c, out); });
}

EG_EXPORT eg_status eg_library_info(struct eg_library_info* out) {
    if (out == nullptr || out->struct_size != sizeof(*out))
        return EG_BAD_REQUEST;
    struct eg_library_info info{};
    info.struct_size = sizeof(info);
    info.abi_major = EG_DOOR_VERSION_MAJOR;
    door::device_library_facts(info.name, info.device_type);
    *out = info;
    return EG_OK;
}

EG_EXPORT eg_status eg_host_threads(eg_ctx* ctx, int32_t threads) {
    return door::call(ctx, [threads](door::Context& c) {
        if (threads < 0)
            door::refuse(EG_BAD_REQUEST, "eg_host_threads: threads " + std::to_string(threads) + " < 0");
        c.host_threads = threads;
    });
}

// ---- units, planes, plans --------------------------------------------------

EG_EXPORT eg_status eg_unit_load(eg_ctx* ctx, const struct eg_unit_load_desc* desc, eg_unit** out) {
    door::LibraryOpening opening(ctx, desc,
        out); // before the context's lock, closed after it if not taken
    return door::call(
        ctx, [&](door::Context& c) { door::unit_load(c, desc, out, opening); });
}

EG_EXPORT eg_status eg_unit_made_slots(
    eg_ctx* ctx, const eg_unit* unit, int32_t cap, int32_t* slots, int32_t* n)
{
    return door::call(ctx, [&](door::Context& c) {
        door::unit_made_slots(c, unit, cap, slots, n);
    });
}

EG_EXPORT eg_status eg_unit_slot_names(eg_ctx* ctx, const eg_unit* unit,
    int32_t cap, const char** names, int32_t* n)
{
    return door::call(ctx, [&](door::Context& c) {
        door::unit_slot_names(c, unit, cap, names, n);
    });
}

EG_EXPORT eg_status eg_unit_free(eg_ctx* ctx, eg_unit* unit) {
    if (unit == nullptr) return EG_OK;
    return door::call(ctx, [unit](door::Context& c) {
        door::check_member(c.units, unit, "unit");
        if (!unit->caller_ref)
            door::refuse(EG_BAD_REQUEST, "unit: already freed by the caller");
        unit->caller_ref = false;
        door::unit_release(c, unit);
    });
}

EG_EXPORT eg_status eg_plane_wrap(eg_ctx* ctx, struct DLManagedTensorVersioned* tensor, eg_plane** out) {
    return door::call(
        ctx, [&](door::Context& c) { door::plane_wrap(c, tensor, out); });
}

EG_EXPORT eg_status eg_plane_free(eg_ctx* ctx, eg_plane* plane) {
    if (plane == nullptr) return EG_OK;
    return door::call(ctx, [plane](door::Context& c) {
        door::check_member(c.planes, plane, "plane");
        if (!plane->caller_ref)
            door::refuse(EG_BAD_REQUEST, "plane: already freed by the caller");
        plane->caller_ref = false;
        door::plane_release(c, plane);
    });
}

EG_EXPORT eg_status eg_plane_new(eg_ctx* ctx, const struct eg_plane_desc* desc, eg_plane** out) {
    return door::call(
        ctx, [&](door::Context& c) { door::plane_new(c, desc, out); });
}

EG_EXPORT eg_status eg_plane_dlpack(eg_ctx* ctx, eg_plane* plane, struct DLManagedTensorVersioned** out) {
    return door::call(
        ctx, [&](door::Context& c) { door::plane_dlpack(c, plane, out); });
}

EG_EXPORT eg_status eg_plan_new(eg_ctx* ctx, const struct eg_plan_desc* desc, eg_plan** out) {
    return door::call(ctx, [&](door::Context& c) {
        door::device_quiet(c, "eg_plan_new", EG_BAD_REQUEST, "a plan's cells are made outside the capture; make it first");
        door::plan_new(c, desc, out);
    });
}

EG_EXPORT eg_status eg_plan_free(eg_ctx* ctx, eg_plan* plan) {
    if (plan == nullptr) return EG_OK;
    return door::call(ctx, [plan](door::Context& c) {
        door::check_member(c.plans, plan, "plan");
        if (!plan->caller_ref)
            door::refuse(EG_BAD_REQUEST, "plan: already freed by the caller");
        plan->caller_ref = false;
        door::plan_release(c, plan);
    });
}

EG_EXPORT eg_status eg_bind(eg_ctx* ctx, eg_plan* plan, const struct eg_bind_desc* desc) {
    return door::call(
        ctx, [&](door::Context& c) { door::bind(c, plan, desc); });
}

EG_EXPORT eg_status eg_plan_unbind(
    eg_ctx* ctx, eg_plan* plan, int32_t n_slots, const int32_t* slots)
{
    return door::call(
        ctx, [&](door::Context& c) { door::unbind(c, plan, n_slots, slots); });
}

EG_EXPORT eg_status eg_clear(eg_ctx* ctx, eg_plan* plan, int32_t n_slots, const int32_t* slots) {
    return door::call(
        ctx, [&](door::Context& c) { door::clear(c, plan, n_slots, slots); });
}

EG_EXPORT eg_status eg_set_count(eg_ctx* ctx, eg_plan* plan, uint32_t m) {
    return door::call(
        ctx, [&](door::Context& c) { door::set_count(c, plan, m); });
}

EG_EXPORT eg_status eg_emulated_layout(eg_ctx* ctx, uint32_t* cell_bytes, uint32_t* partial_bytes) {
    return door::call(
        ctx, [&](door::Context& c) { door::emulated_layout(c, cell_bytes, partial_bytes); });
}

EG_EXPORT eg_status eg_emulated_pack(eg_ctx* ctx, const double* in, uint64_t n, void* out, uint64_t out_bytes) {
    return door::call(
        ctx, [&](door::Context& c) { door::emulated_pack(c, in, n, out, out_bytes); });
}

EG_EXPORT eg_status eg_emulated_unpack(eg_ctx* ctx, const void* in, uint64_t in_bytes, double* out, uint64_t n) {
    return door::call(
        ctx, [&](door::Context& c) { door::emulated_unpack(c, in, in_bytes, out, n); });
}

EG_EXPORT eg_status eg_emulated_pack_scalar(eg_ctx* ctx, double x, void* out, uint64_t out_bytes) {
    return door::call(
        ctx, [&](door::Context& c) { door::emulated_pack_scalar(c, x, out, out_bytes); });
}

EG_EXPORT eg_status eg_plan_entry_figures(eg_ctx* ctx, const eg_plan* plan, struct eg_entry_figures* out) {
    return door::call(
        ctx, [&](door::Context& c) { door::plan_entry_figures(c, plan, out); });
}

EG_EXPORT eg_status eg_plan_counters(eg_ctx* ctx, const eg_plan* plan, struct eg_plan_counters* out, uint32_t* mix, int32_t mix_cap,
                                     int32_t* n_mix) {
    return door::call(ctx, [&](door::Context& c) {
        door::plan_counters(c, plan, out, mix, mix_cap, n_mix);
    });
}

EG_EXPORT eg_status eg_launch_block(eg_ctx* ctx, eg_plan* plan, uint32_t block, uint64_t* tiles) {
    return door::call(ctx, [&](door::Context& c) {
        door::launch_with_block(c, plan, block, tiles);
    });
}

EG_EXPORT eg_status eg_plan_device_capacity(eg_ctx* ctx, const eg_plan* plan, int64_t* resident, int64_t* wave) {
    return door::call(ctx, [&](door::Context& c) {
        door::plan_device_capacity(c, plan, resident, wave);
    });
}

EG_EXPORT eg_status eg_plan_partitions(eg_ctx* ctx, const eg_plan* plan, int32_t cap, int64_t* base, int64_t* count, int32_t* n) {
    return door::call(ctx, [&](door::Context& c) {
        door::plan_partitions(c, plan, cap, base, count, n);
    });
}

EG_EXPORT eg_status eg_plan_tiles(eg_ctx* ctx, const eg_plan* plan, uint64_t* tiles, uint64_t* tile_size) {
    return door::call(ctx,
        [&](door::Context& c) { door::plan_tiles(c, plan, tiles, tile_size); });
}

EG_EXPORT eg_status eg_runner_graph(eg_ctx* ctx, eg_runner* runner, eg_graph** graph) {
    return door::call(
        ctx, [&](door::Context& c) { door::runner_graph(c, runner, graph); });
}

EG_EXPORT eg_status eg_launch(eg_ctx* ctx, eg_plan* plan, uint64_t* tiles) {
    return door::call(
        ctx, [&](door::Context& c) { door::launch(c, plan, tiles); });
}

// ---- graph operations and recording ----------------------------------------

EG_EXPORT eg_status eg_reduce(eg_ctx* ctx, const struct eg_reduce_desc* desc) {
    return door::call(ctx, [&](door::Context& c) {
        const eg_reduce_desc d = door::read_input(desc, "eg_reduce_desc");
        if (door::device_planes(c, "eg_reduce", { d.in, d.out, d.comp, d.index })) {
            door::device_refuse_in_capture(c, "eg_reduce");
            door::device_reduce(c, d);
        } else {
            door::reduce(c, desc);
        }
    });
}
EG_EXPORT eg_status eg_scan(eg_ctx* ctx, const struct eg_scan_desc* desc) {
    return door::call(ctx, [&](door::Context& c) {
        const eg_scan_desc d = door::read_input(desc, "eg_scan_desc");
        if (door::device_planes(c, "eg_scan", { d.in, d.out, d.index })) {
            door::device_refuse_in_capture(c, "eg_scan");
            door::device_scan(c, d);
        } else {
            door::scan(c, desc);
        }
    });
}
EG_EXPORT eg_status eg_compact(eg_ctx* ctx, const struct eg_compact_desc* desc) {
    return door::call(ctx, [&](door::Context& c) {
        const eg_compact_desc d = door::read_input(desc, "eg_compact_desc");
        if (door::device_planes(c, "eg_compact", { d.keep, d.kept, d.count })) {
            door::device_refuse_in_capture(c, "eg_compact");
            door::device_compact(c, d);
        } else {
            door::compact(c, desc);
        }
    });
}
EG_EXPORT eg_status eg_order_by_key(
    eg_ctx* ctx, const struct eg_order_desc* desc)
{
    return door::call(ctx, [&](door::Context& c) {
        const eg_order_desc d = door::read_input(desc, "eg_order_desc");
        if (door::device_planes(
                c, "eg_order_by_key", { d.keys, d.order, d.starts })) {
            door::device_refuse_in_capture(c, "eg_order_by_key");
            door::device_order_by_key(c, d);
        } else {
            door::order_by_key(c, desc);
        }
    });
}
EG_EXPORT eg_status eg_reorder(eg_ctx* ctx, const struct eg_reorder_desc* desc)
{
    return door::call(ctx, [&](door::Context& c) {
        const eg_reorder_desc d = door::read_input(desc, "eg_reorder_desc");
        // One side for the order and every plane: each plane is tested against
        // the first, so a mix on any pair is refused.
        bool device = door::device_planes(c, "eg_reorder", { d.order });
        if (d.planes != nullptr && d.n_planes > 0) {
            device = door::device_planes(
                c, "eg_reorder", { d.planes[0], d.order });
            for (uint32_t i = 1; i < d.n_planes; ++i)
                door::device_planes(
                    c, "eg_reorder", { d.planes[0], d.planes[i], d.order });
        }
        if (device) {
            door::device_refuse_in_capture(c, "eg_reorder");
            door::device_reorder(c, d);
        } else {
            door::reorder(c, desc);
        }
    });
}
EG_EXPORT eg_status eg_copy(eg_ctx* ctx, eg_plane* src, eg_plane* dst) {
    return door::call(ctx, [&](door::Context& c) {
        if (door::planes_cross_sides(c, src, dst)
            || door::device_planes(c, "eg_copy", { src, dst }, true)) {
            door::device_refuse_in_capture(c, "eg_copy");
            door::device_copy(c, src, dst);
        } else {
            door::copy(c, src, dst);
        }
    });
}
EG_EXPORT eg_status eg_fft_new(eg_ctx* ctx, const struct eg_fft_desc* desc, eg_fft** out) {
    return door::call(
        ctx, [&](door::Context& c) { door::fft_new(c, desc, out); });
}
EG_EXPORT eg_status eg_fft_run(eg_ctx* ctx, eg_fft* plan, eg_plane* in, eg_plane* out) {
    return door::call(
        ctx, [&](door::Context& c) { door::fft_run(c, plan, in, out); });
}
EG_EXPORT eg_status eg_fft_free(eg_ctx* ctx, eg_fft* plan) {
    if (plan == nullptr) return EG_OK;
    return door::call(ctx, [plan](door::Context& c) {
        door::check_member(c.ffts, plan, "fft");
        if (!plan->caller_ref)
            door::refuse(EG_BAD_REQUEST, "fft: already freed by the caller");
        plan->caller_ref = false;
        door::fft_release(c, plan);
    });
}
EG_EXPORT eg_status eg_gemm_new(eg_ctx* ctx, const struct eg_gemm_desc* desc, eg_gemm** out) {
    return door::call(
        ctx, [&](door::Context& c) { door::gemm_new(c, desc, out); });
}
EG_EXPORT eg_status eg_gemm_run(eg_ctx* ctx, eg_gemm* gemm, eg_plane* a, eg_plane* b, eg_plane* c) {
    return door::call(
        ctx, [&](door::Context& x) { door::gemm_run(x, gemm, a, b, c); });
}
EG_EXPORT eg_status eg_gemm_free(eg_ctx* ctx, eg_gemm* gemm) {
    if (gemm == nullptr) return EG_OK;
    return door::call(ctx, [gemm](door::Context& c) {
        door::check_member(c.gemms, gemm, "gemm");
        if (!gemm->caller_ref)
            door::refuse(EG_BAD_REQUEST, "gemm: already freed by the caller");
        gemm->caller_ref = false;
        door::gemm_release(c, gemm);
    });
}
EG_EXPORT eg_status eg_host_node_new(eg_ctx* ctx, const struct eg_host_node_desc* desc, eg_host_node** out) {
    return door::call(
        ctx, [&](door::Context& c) { door::host_node_new(c, desc, out); });
}
EG_EXPORT eg_status eg_host_node_free(eg_ctx* ctx, eg_host_node* node) {
    if (node == nullptr) return EG_OK;
    return door::call(ctx, [node](door::Context& c) {
        door::check_member(c.host_nodes, node, "host node");
        if (!node->caller_ref)
            door::refuse(
                EG_BAD_REQUEST, "host node: already freed by the caller");
        node->caller_ref = false;
        door::host_node_release(c, node);
    });
}
EG_EXPORT eg_status eg_host_call(eg_ctx* ctx, eg_host_node* node, int32_t n_planes, eg_plane* const* planes, const uint32_t* access) {
    return door::call(ctx, [&](door::Context& c) {
        door::host_call(c, node, n_planes, planes, access);
    });
}
EG_EXPORT eg_status eg_record_child_graph(
    eg_ctx* ctx, const struct eg_child_graph_desc* desc)
{
    return door::call(
        ctx, [desc](door::Context& c) { door::record_child_graph(c, desc); });
}
EG_EXPORT eg_status eg_record_begin(eg_ctx* ctx) {
    return door::call(ctx, [](door::Context& c) {
        if (c.dev.ordinal >= 0)
            door::device_record_begin(c); // a device context records by capture
        else
            door::record_begin(c);
    });
}
EG_EXPORT eg_status eg_record_abort(eg_ctx* ctx) {
    return door::call(ctx, [](door::Context& c) {
        if (c.dev_rec != nullptr)
            door::device_record_abort(c);
        else if (c.rec != nullptr)
            door::record_abort(c);
        else
            door::refuse(EG_BAD_REQUEST, "eg_record_abort: no open recording");
    });
}
EG_EXPORT eg_status eg_record_cond_begin(eg_ctx* ctx, const struct eg_cond_desc* desc) {
    return door::call(ctx, [desc](door::Context& c) {
        if (c.dev_rec != nullptr)
            door::device_record_cond_begin(c, desc);
        else
            door::record_cond_begin(c, desc);
    });
}
EG_EXPORT eg_status eg_record_fork_begin(eg_ctx* ctx) {
    return door::call(ctx, [](door::Context& c) {
        if (c.dev_rec != nullptr)
            door::device_record_fork_begin(c);
        else
            door::record_fork_begin(c);
    });
}
EG_EXPORT eg_status eg_record_fork_branch(eg_ctx* ctx) {
    return door::call(ctx, [](door::Context& c) {
        if (c.dev_rec != nullptr)
            door::device_record_fork_branch(c);
        else
            door::record_fork_branch(c);
    });
}
EG_EXPORT eg_status eg_record_fork_end(eg_ctx* ctx) {
    return door::call(ctx, [](door::Context& c) {
        if (c.dev_rec != nullptr)
            door::device_record_fork_end(c);
        else
            door::record_fork_end(c);
    });
}
EG_EXPORT eg_status eg_record_wait(eg_ctx* ctx, int32_t n_planes, eg_plane* const* planes) {
    return door::call(ctx, [n_planes, planes](door::Context& c) {
        if (c.dev_rec != nullptr)
            door::device_record_wait(c, n_planes, planes);
        else
            door::record_wait(c, n_planes, planes);
    });
}
EG_EXPORT eg_status eg_record_cond_arm(eg_ctx* ctx) {
    return door::call(ctx, [](door::Context& c) {
        if (c.dev_rec != nullptr)
            door::device_record_cond_arm(c);
        else
            door::record_cond_arm(c);
    });
}
EG_EXPORT eg_status eg_record_cond_end(eg_ctx* ctx) {
    return door::call(ctx, [](door::Context& c) {
        if (c.dev_rec != nullptr)
            door::device_record_cond_end(c);
        else
            door::record_cond_end(c);
    });
}
EG_EXPORT eg_status eg_record_end(eg_ctx* ctx, const struct eg_record_end_desc* desc, eg_graph** out) {
    return door::call(ctx, [desc, out](door::Context& c) {
        if (c.dev_rec != nullptr) {
            door::device_record_end(c, desc, out);
        } else {
            door::record_end(c, desc, out);
        }
    });
}
EG_EXPORT eg_status eg_graph_reverse(eg_ctx* ctx, eg_graph* graph, const struct eg_graph_reverse_desc* desc) {
    return door::call(ctx, [graph, desc](door::Context& c) {
        door::graph_reverse(c, graph, desc);
    });
}
EG_EXPORT eg_status eg_graph_launch(eg_ctx* ctx, eg_graph* graph) {
    return door::call(ctx, [graph](door::Context& c) {
        if (door::device_graph(c, graph))
            door::device_graph_launch(c, graph);
        else
            door::graph_launch(c, graph);
    });
}
EG_EXPORT eg_status eg_graph_describe(eg_ctx* ctx, const eg_graph* graph, struct eg_graph_description* out) {
    return door::call(ctx, [graph, out](door::Context& c) {
        if (graph == nullptr ? c.dev_rec != nullptr : door::device_graph(c, graph))
            door::device_graph_describe(c, graph, out);
        else
            door::graph_describe(c, graph, out);
    });
}
EG_EXPORT eg_status eg_graph_member_nodes(eg_ctx* ctx, const eg_graph* graph, const char* name, int32_t cap, int32_t* nodes, int32_t* n) {
    return door::call(ctx, [&](door::Context& c) {
        if (name == nullptr || n == nullptr)
            door::refuse(
                EG_BAD_REQUEST, "eg_graph_member_nodes: name or n is NULL");
        if (cap < 0 || (cap > 0 && nodes == nullptr))
            door::refuse(EG_BAD_REQUEST,
                "eg_graph_member_nodes: cap is negative, or nodes is NULL with "
                "a capacity");
        const door::GraphShape& shape = door::device_graph(c, graph) ? door::device_graph_shape(graph) : door::graph_shape(c, graph);
        const std::vector<int> found = shape.named(name);
        *n = static_cast<int32_t>(found.size());
        if (cap == 0)
            return;
        if (cap < *n)
            door::refuse(EG_BAD_REQUEST,
                "eg_graph_member_nodes: " + std::to_string(*n)
                    + " nodes are named '" + name + "' and the capacity is "
                    + std::to_string(cap));
        std::copy(found.begin(), found.end(), nodes);
    });
}
static void node_switch(door::Context& c, eg_graph* graph, int32_t node,
    door::NodeSwitch op, int32_t* value)
{
    if (door::device_graph(c, graph)) door::device_graph_node_switch(c, graph, node, op, value);
    else door::graph_node_switch(c, graph, node, op, value);
}
EG_EXPORT eg_status eg_graph_node_toggleable(eg_ctx* ctx, const eg_graph* graph, int32_t node, int32_t* toggleable) {
    return door::call(ctx, [&](door::Context& c) {
        node_switch(c, const_cast<eg_graph*>(graph), node,
            door::NodeSwitch::Toggleable, toggleable);
    });
}
EG_EXPORT eg_status eg_graph_node_enabled(eg_ctx* ctx, const eg_graph* graph, int32_t node, int32_t* on) {
    return door::call(ctx, [&](door::Context& c) {
        node_switch(c, const_cast<eg_graph*>(graph), node,
            door::NodeSwitch::Enabled, on);
    });
}
EG_EXPORT eg_status eg_graph_node_enable(eg_ctx* ctx, eg_graph* graph, int32_t node, int32_t on) {
    return door::call(ctx, [&](door::Context& c) {
        node_switch(c, graph, node, door::NodeSwitch::Set, &on);
    });
}
EG_EXPORT eg_status eg_graph_host_table(eg_ctx* ctx, eg_graph* graph, const void** table) {
    return door::call(ctx, [&](door::Context& c) {
        if (door::device_graph(c, graph))
            door::refuse(EG_BAD_REQUEST,
                "eg_graph_host_table: a device graph has no host table: it "
                "holds no CPU stages");
        door::graph_host_table(c, graph, table);
    });
}
EG_EXPORT eg_status eg_graph_driver_graph(eg_ctx* ctx, const eg_graph* graph, uint64_t* handle) {
    return door::call(ctx, [&](door::Context& c) {
        if (handle == nullptr)
            door::refuse(EG_BAD_REQUEST,
                "eg_graph_driver_graph: the handle pointer is NULL");
        if (!door::device_graph(c, graph)) {
            door::check_handle(c.graphs, graph, "graph");
            door::refuse(EG_BAD_REQUEST,
                "eg_graph_driver_graph: a host graph has no CUDA graph");
        }
        *handle = door::device_graph_cuda_graph(graph);
    });
}
EG_EXPORT eg_status eg_graph_free(eg_ctx* ctx, eg_graph* graph) {
    if (graph == nullptr) return EG_OK;
    return door::call(ctx, [graph](door::Context& c) {
        if (door::device_graph(c, graph))
            door::device_graph_free(c, graph);
        else
            door::graph_free(c, graph);
    });
}

// ---- runs ------------------------------------------------------------------

EG_EXPORT eg_status eg_runner_new(eg_ctx* ctx, const struct eg_runner_desc* desc, eg_runner** out) {
    return door::call(ctx, [&](door::Context& c) {
        door::device_quiet(c, "eg_runner_new", EG_BAD_REQUEST, "a runner's cells are made outside the capture; make it first");
        door::look_check(c, door::read_input(desc, "eg_runner_desc"));
        if (door::device_plans(c, desc))
            door::device_runner_new(c, desc, out);
        else
            door::runner_new(c, desc, out);
        try {
            door::look_attach(c, **out);
        } catch (...) {
            door::runner_release(c, *out);
            *out = nullptr;
            throw;
        }
    });
}

EG_EXPORT eg_status eg_runner_free(eg_ctx* ctx, eg_runner* runner) {
    if (runner == nullptr) return EG_OK;
    return door::call(ctx, [runner](door::Context& c) {
        door::check_member(c.runners, runner, "runner");
        if (!runner->caller_ref)
            door::refuse(EG_BAD_REQUEST, "runner: already freed by the caller");
        runner->caller_ref = false;
        door::runner_release(c, runner);
    });
}

EG_EXPORT eg_status eg_runner_reset(eg_ctx* ctx, eg_runner* runner) {
    return door::call(ctx, [&](door::Context& c) {
        door::runner_reset(c, runner);
        if (runner->look != nullptr)
            door::look_reset(c, *runner);
    });
}

EG_EXPORT eg_status eg_run(eg_ctx* ctx, eg_runner* runner, struct eg_run_report* report) {
    return door::call(ctx, [&](door::Context& c) {
        door::check_handle(c.runners, runner, "runner");
        // a recorded run is kept as nodes: its fault cells are reset and read
        // by each replay, not on the host while the call is captured
        const bool recording = c.dev_rec != nullptr;
        if (runner->dev.ctx != nullptr)
            door::device_refuse_in_capture(c, "eg_run");
        if (!recording) door::fault_reset(c, *runner);
        if (runner->look != nullptr)
            door::look_run(c, runner, report);
        else if (runner->dev.ctx != nullptr)
            door::device_run(c, runner, report);
        else {
            door::run(c, runner, report);
        }
        if (!recording) door::fault_check(c, *runner);
    });
}

EG_EXPORT eg_status eg_runner_figures(eg_ctx* ctx, const eg_runner* runner, struct eg_runner_figures* out) {
    return door::call(
        ctx, [&](door::Context& c) { door::runner_figures(c, runner, out); });
}

EG_EXPORT eg_status eg_reverse(eg_ctx* ctx, eg_runner* runner, const struct eg_bind_desc* seeds,
                               const struct eg_bind_desc* grads) {
    return door::call(ctx, [&](door::Context& c) {
        door::check_handle(c.runners, runner, "runner");
        door::device_quiet(c, "eg_reverse", EG_NOT_WRITTEN, door::kHostWorkInGraph);
        if (runner->dev.ctx != nullptr)
            door::device_refuse_in_capture(c, "eg_reverse");
        door::reverse(c, runner, seeds, grads);
    });
}

EG_EXPORT eg_status eg_sync(eg_ctx* ctx) {
    return door::call(ctx, [](door::Context& c) {
        door::device_quiet(c, "eg_sync", EG_BAD_REQUEST, "a capture cannot wait; call it after eg_record_end");
        door::device_sync(c);
    });
}
EG_EXPORT eg_status eg_stream_use(eg_ctx* ctx, uint64_t stream) {
    return door::call(ctx,
        [stream](door::Context& c) { door::device_stream_use(c, stream); });
}

/** A host context is one queue, so there is no stream to make, name or wait for: the three stream calls refuse it alike. */
static void refuse_host_queue(const door::Context& c, const char* call)
{
    if (c.dev.ordinal < 0) door::refuse(EG_BAD_REQUEST, std::string(call) + ": host-only context: it has one queue");
}
EG_EXPORT eg_status eg_stream_new(eg_ctx* ctx, const char* device, uint64_t* stream) {
    return door::call(ctx, [device, stream](door::Context& c) {
        refuse_host_queue(c, "eg_stream_new");
        if (stream == nullptr)
            door::refuse(EG_BAD_REQUEST, "eg_stream_new: stream is NULL");
        door::device_stream_new(c, device != nullptr ? device : "", stream);
    });
}
EG_EXPORT eg_status eg_stream_free(eg_ctx* ctx, uint64_t stream) {
    return door::call(ctx, [stream](door::Context& c) {
        refuse_host_queue(c, "eg_stream_free");
        door::device_stream_free(c, stream);
    });
}
EG_EXPORT eg_status eg_stream_sync(eg_ctx* ctx, uint64_t stream) {
    return door::call(ctx, [stream](door::Context& c) {
        refuse_host_queue(c, "eg_stream_sync");
        door::device_stream_sync(c, stream);
    });
}
EG_EXPORT eg_status eg_stream_blocked(eg_ctx* ctx, int32_t* blocked) {
    return door::call(ctx, [blocked](door::Context& c) {
        if (blocked == nullptr) door::refuse(EG_BAD_REQUEST, "eg_stream_blocked: blocked is NULL");
        *blocked = c.dev.ordinal >= 0 ? door::device_stream_blocked(c) : EG_STREAM_FREE;
    });
}

EG_EXPORT eg_status eg_event_new(eg_ctx* ctx, eg_event** out) {
    return door::call(ctx, [out](door::Context& c) {
        if (c.dev.ordinal >= 0)
            return door::device_event_new(c, out);
        door::event_new(c, out);
    });
}
EG_EXPORT eg_status eg_event_free(eg_ctx* ctx, eg_event* event) {
    if (event == nullptr) return EG_OK;
    return door::call(ctx, [event](door::Context& c) {
        if (c.dev.ordinal >= 0)
            return door::device_event_free(c, event);
        door::event_free(c, event);
    });
}
EG_EXPORT eg_status eg_event_record(eg_ctx* ctx, eg_event* event) {
    return door::call(ctx, [event](door::Context& c) {
        if (c.dev.ordinal >= 0)
            return door::device_event_record(c, event);
        door::event_record(c, event);
    });
}
EG_EXPORT eg_status eg_event_wait(eg_ctx* ctx, eg_event* event) {
    return door::call(ctx, [event](door::Context& c) {
        if (c.dev.ordinal >= 0)
            return door::device_event_wait(c, event);
        door::event_wait(c, event);
    });
}
EG_EXPORT eg_status eg_event_elapsed(eg_ctx* ctx, const eg_event* start, const eg_event* stop, double* ms) {
    return door::call(ctx, [=](door::Context& c) {
        if (c.dev.ordinal >= 0)
            return door::device_event_elapsed(c, start, stop, ms);
        door::event_elapsed(c, start, stop, ms);
    });
}

EG_EXPORT eg_status eg_device_count(eg_ctx* ctx, int32_t* count) {
    return door::call(ctx, [count](door::Context& c) {
        if (count == nullptr)
            door::refuse(EG_BAD_REQUEST, "eg_device_count: count is NULL");
        *count = door::device_count(c);
    });
}

EG_EXPORT eg_status eg_run_events(eg_ctx* ctx, eg_runner* runner, eg_plane* t_stop, eg_plane* status) {
    return door::call(ctx,
        [=](door::Context& c) { door::run_events(c, runner, t_stop, status); });
}
EG_EXPORT eg_status eg_device_props(eg_ctx* ctx, int32_t device, struct eg_device_props* out) {
    return door::call(ctx, [=](door::Context&) {
        if (out == nullptr)
            door::refuse(EG_BAD_REQUEST, "eg_device_props: out is NULL");
        door::check_struct_size<struct eg_device_props>(
            out->struct_size, "eg_device_props");
        struct eg_device_props props{ };
        props.struct_size = sizeof(props);
        door::device_props(device, props);
        door::write_output(out, props, "eg_device_props");
    });
}
