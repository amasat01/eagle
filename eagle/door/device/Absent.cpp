// SPDX-License-Identifier: Apache-2.0

// The device seam of a library without a device group: every function of
// device/Seam.h, answering "not written" by name (or nothing, where the core
// only asks). A library built from the core, host and this group loads the same
// as one with a device.
#include "eagle/door/Context.h"
#include "eagle/door/device/Seam.h"
#include "eagle/door/eg_unit_meta.h"
#include "eagle/door/host/Graph.h"
#include "eagle/door/host/Ops.h"
#include "eagle/door/host/Segment.h"

namespace eagle {
namespace door {

void device_open(Context&, std::int32_t device)
{
    refuse(EG_NOT_WRITTEN,
        "eg_ctx_settings EG_CTX_DEVICE (device " + std::to_string(device)
            + "): the device group is not built");
}
void device_close(Context&) noexcept
{
}
void device_library_facts(const char*& name, std::int32_t& device_type) noexcept
{
    name        = "cpu";
    device_type = kDLCPU;
}
std::int32_t device_count(Context&)
{
    return 0;
}
void device_props(std::int32_t, struct eg_device_props&)
{
    refuse(EG_NOT_WRITTEN, "eg_device_props: the device group is not built");
}
void device_unit_load(eg_unit_s&, const eg_unit_target&, void*)
{
}
void device_unit_free(eg_unit_s&) noexcept
{
}
void device_plan_check(const Context&, const eg_unit_s&)
{
    refuse(EG_NOT_WRITTEN, "structure DEVICE: the device group is not built");
}
void device_gemm_ready(Context&)
{
}
void device_gemm_run(
    Context&, const eg_gemm_s&, eg_plane_s*, eg_plane_s*, eg_plane_s*)
{
}
void device_launch(eg_plan_s&)
{
}
void device_launch_call(eg_plan_s&)
{
}
void device_classify(eg_plan_s&)
{
}
void device_loop_drop(eg_runner_s&)
{
}
void device_sync(Context&)
{
}
void device_plan_cells(eg_plan_s&)
{
}
void device_plan_free(eg_plan_s&) noexcept
{
}
void* device_alloc(Context&, std::size_t, bool)
{
    return nullptr;
}
void device_free(Context&, void*) noexcept
{
}
void* pinned_alloc(Context&, std::size_t, bool)
{
    return nullptr;
}
void pinned_free(Context&, void*) noexcept
{
}
void device_cell_work(eg_plan_s&)
{
}
void device_read(Context&, const void*, void*, std::size_t)
{
}
void device_write(Context&, void*, const void*, std::size_t)
{
}
void device_copy_bytes(Context&, void*, const void*, std::size_t)
{
}
void device_zero(Context&, void*, std::size_t)
{
}
void device_runner_initial(Context&, eg_runner_s&)
{
}
void device_columns(Context&, int, void*, std::int64_t, const void*,
    std::int64_t, const std::int64_t*, std::int64_t, std::int64_t, unsigned,
    std::int64_t)
{
}
void device_launch_prefix(eg_plan_s&, std::int64_t, std::int64_t)
{
}
void device_mask_count(
    Context&, const eg_plan_s&, const void*, std::int64_t, unsigned)
{
}
std::int64_t device_finished(Context&, const eg_plan_s&)
{
    refuse(EG_NOT_WRITTEN, "structure DEVICE: the device group is not built");
}
void device_pair_sum(Context&, bool, const void*, std::int64_t, void*, void*)
{
}
bool device_active_compact(
    Context&, eg_runner_s&, const void*, const std::vector<Owned>&, bool)
{
    return false;
}
void device_active_restore(
    Context&, eg_runner_s&, const void*, const std::vector<Owned>&)
{
}
std::int64_t device_free_bytes(Context&)
{
    return 0;
}
void device_event_op(Context&, unsigned, unsigned, const void*)
{
}
void device_reduce(Context&, const eg_reduce_desc&)
{
}
void device_scan(Context&, const eg_scan_desc&)
{
    device_group_check("eg_scan");
}
void device_compact(Context&, const eg_compact_desc&)
{
    device_group_check("eg_compact");
}
void device_order_by_key(Context&, const eg_order_desc&)
{
    device_group_check("eg_order_by_key");
}
void device_reorder(Context&, const eg_reorder_desc&)
{
    device_group_check("eg_reorder");
}
void device_reduce_leaf(Context&, const host::ReduceOp&)
{
}
void device_copy(Context&, eg_plane_s*, eg_plane_s*)
{
}
void device_fft_new(Context&, eg_fft_s&)
{
}
void device_fft_run(Context&, eg_fft_s&, eg_plane_s*, eg_plane_s*)
{
}
void device_fft_free(Context&, eg_fft_s&) noexcept
{
}
void device_runner_new(Context&, const eg_runner_desc*, eg_runner**)
{
    refuse(EG_NOT_WRITTEN, "structure DEVICE: the device group is not built");
}
void device_run(Context&, eg_runner_s*, eg_run_report*)
{
}
DeviceRun::~DeviceRun() = default;
void device_record_begin(Context&)
{
}
void device_record_launch(Context&, eg_plan_s&)
{
}
void device_record_run(Context&, eg_runner_s*)
{
}
void device_record_host_node(Context&, Node&&)
{
}
void device_refuse_in_capture(const Context&, const char*) { }
void device_record_child_graph(Context&, const ChildGraph& child)
{
    refuse_child_graph_on_host(child.name);
}
void device_child_reverse(Context&, const ChildNode& child)
{
    refuse_child_graph_on_host(child.request.name);
}
void device_record_host_step(Context&, void (*)(void*, StepFailure&) noexcept,
    void*, void (*)(Context&, void*))
{
}
void device_refuse_host_in_body(Context&, const std::string&)
{
}
void device_note_host_launch(Context&, eg_plan_s&)
{
}
void device_record_end(Context&, const eg_record_end_desc*, eg_graph**)
{
}
void device_record_abort(Context&)
{
}
void device_record_cond_begin(Context&, const eg_cond_desc*)
{
}
void device_record_cond_arm(Context&)
{
}
void device_record_cond_end(Context&)
{
}
void device_record_fork_begin(Context&)
{
}
void device_record_fork_branch(Context&)
{
}
void device_record_fork_end(Context&)
{
}
void device_record_wait(Context&, std::int32_t, eg_plane_s* const*)
{
}
bool device_cond_arms_supported()
{
    return false;
}
void device_diff_read_saved(Context&, GraphDiff&)
{
}
GraphShape& device_shape(Context&)
{
    refuse(EG_NOT_WRITTEN, "the device group is not built");
}
void device_graph_describe(Context&, const eg_graph*, eg_graph_description*)
{
}
void device_graph_node_switch(
    Context&, eg_graph*, std::int32_t, NodeSwitch, std::int32_t*)
{
}
void device_capacity(const eg_plan_s&, std::int64_t*, std::int64_t*)
{
    refuse(EG_NOT_WRITTEN, "the device group is not built");
}
const GraphShape& device_graph_shape(const eg_graph*)
{
    refuse(EG_NOT_WRITTEN, "the device group is not built");
}
std::uint64_t device_graph_cuda_graph(const eg_graph*)
{
    refuse(EG_NOT_WRITTEN, "the device group is not built");
}
GraphDiff* device_graph_diff(Context&, eg_graph*)
{
    return nullptr;
}
bool device_graph(const Context&, const eg_graph*)
{
    return false;
}
void device_graph_launch(Context&, eg_graph*)
{
}
void device_graph_free(Context&, eg_graph*)
{
}
void device_graph_retain(eg_graph*)
{
}
void device_graph_release(Context&, eg_graph*)
{
}
void device_graphs_drop(Context&) noexcept
{
}
void device_stream_use(Context&, std::uint64_t)
{
    device_group_check("eg_stream_use");
}
void device_stream_new(Context&, const std::string&, std::uint64_t*)
{
    device_group_check("eg_stream_new");
}
void device_stream_free(Context&, std::uint64_t)
{
    device_group_check("eg_stream_free");
}
void device_stream_sync(Context&, std::uint64_t)
{
    device_group_check("eg_stream_sync");
}
std::int32_t device_stream_blocked(const Context&)
{
    return EG_STREAM_FREE;
}
void device_event_new(Context&, eg_event**)
{
    device_group_check("eg_event_new");
}
void device_event_free(Context&, eg_event*)
{
    device_group_check("eg_event_free");
}
void device_event_record(Context&, eg_event*)
{
    device_group_check("eg_event_record");
}
void device_event_wait(Context&, eg_event*)
{
    device_group_check("eg_event_wait");
}
void device_event_elapsed(Context&, const eg_event*, const eg_event*, double*)
{
    device_group_check("eg_event_elapsed");
}
void device_group_check(const char* call)
{
    refuse(
        EG_NOT_WRITTEN, std::string(call) + ": the device group is not built");
}
void device_quiet(const Context&, const char*, eg_status, const char*)
{
}

} // namespace door
} // namespace eagle
