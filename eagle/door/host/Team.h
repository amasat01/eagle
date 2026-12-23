// SPDX-License-Identifier: Apache-2.0

// The host team of a door launch: eagle's one process pool with the thread
// count the context states, passed per launch. The door never reads or
// writes the process-wide host thread setting or a thread's own team.
#pragma once

#include "eagle/door/Context.h"
#include "eagle/door/eg_unit_meta.h"
#include "eagle/door/host/Ops.h"
#include "eagle/door/host/Segment.h"
#include "eagle/exec/HostTeam.h"

#include <algorithm>

namespace eagle {
namespace door {
namespace host {

/** @brief The threads a launch of @p ctx uses: the context's cap (eg_host_threads), else
 *  the default budget (``OMP_NUM_THREADS`` read once, else the cores, capped by the cgroup). */
inline int team_threads(const Context& ctx)
{
    if (ctx.host_threads > 0) return ctx.host_threads;
    const int env = exec::detail::omp_num_threads_env();
    return env > 0 ? env : exec::detail::host_default_threads();
}

/** @brief The bytes of working set one group of @p unit has, which sizes the tiles a team splits the groups into: the scratch of the
 *  group and the planes its lanes touch (a scalar each). */
inline std::size_t group_bytes(const eg_unit_s& unit) {
    const GroupFacts& g = unit.group_record;
    return static_cast<std::size_t>(g.scratch_bytes + std::max<std::int64_t>(g.max_size, 1) * 8);
}

/** @brief Run @p plan once over the samples [@p base, @p end) of its set (an active set's live slots, or positions of an index set). */
inline void run_prefix(const eg_plan_s& plan, int threads, std::int64_t end, std::int64_t base = 0) {
    const exec::Partition part{ base, end - base, plan.n_samples };
    if (plan.structure == EG_STRUCTURE_HOST_SERIAL)
        exec::HostTeam::run_serial(plan.unit->host_entry, plan.params.data(), part);
    else
        exec::HostTeam::run_team(plan.unit->host_entry, plan.params.data(), part, threads);
    const auto rows = rows_written(plan, base, end);
    fold_plan(plan, threads, rows.first, rows.second);
}

/** @brief After a launch: refuse by name an ordered scatter that dropped adds, from the status planes of its stages. */
inline void check_scatter_status(const eg_plan_s& plan) {
    for (const StageFacts& st : plan.unit->stages) {
        if (st.grid != EG_GRID_CHUNKS || st.status_plane < 0) continue;
        const DLTensor& d = plan.team[static_cast<std::size_t>(st.status_plane)]->tensor->dl_tensor;
        const std::string why = dropped_adds(plan, st, static_cast<const std::int32_t*>(d.data), elements(d));
        if (!why.empty()) refuse(EG_FAULT, why);
    }
}

/** @brief A split unit: its stages in order over the plan's bindings, each with its own argument list (the source slot or
 *  the team plane each stage slot joined at load). A team stage runs ONE serial call over (0, blocks, n), never tiled;
 *  a plain stage runs as the unit would over the plan's partitions. Planes with a promised fill are refilled first. */
inline std::uint64_t run_split(const eg_plan_s& plan, int threads) {
    for (std::size_t k = 0; k < plan.unit->team_planes.size(); ++k) {
        const TeamPlaneFacts& t = plan.unit->team_planes[k];
        if (!t.fill_promised || t.wide != EG_WIDE_NONE) continue;
        const DLTensor& d = plan.team[k]->tensor->dl_tensor;
        const std::int64_t count = elements(d);
        if (t.dtype == EG_DTYPE_INT32)
            std::fill_n(static_cast<std::int32_t*>(d.data), count, static_cast<std::int32_t>(t.fill));
        else if (t.dtype == EG_DTYPE_UINT32)    // -1 is all ones (the load allows no other negative fill)
            std::fill_n(static_cast<std::uint32_t*>(d.data), count, static_cast<std::uint32_t>(t.fill));
        else if (t.dtype == EG_DTYPE_UINT64)
            std::fill_n(static_cast<std::uint64_t*>(d.data), count, static_cast<std::uint64_t>(t.fill));
        else if (plan.unit->precision == EG_PRECISION_FLOAT32)
            std::fill_n(static_cast<float*>(d.data), count, static_cast<float>(t.fill));
        else
            std::fill_n(static_cast<double*>(d.data), count, static_cast<double>(t.fill));
    }
    std::uint64_t tiles = 0;
    for (const StageFacts& st : plan.unit->stages) {
        const std::size_t n_slots = st.unit->slots.size();
        std::vector<void*> params(n_slots);
        std::vector<plugin::ScalarHandle> handles(n_slots);
        std::vector<plugin::GRefMirror> mirrors(n_slots);
        // the stage's sample count (its key count for a stage over keys) in either width: an NSAMPLES slot reads its own
        std::uint32_t n32 = static_cast<std::uint32_t>(plan.n_samples);
        std::uint64_t n64 = static_cast<std::uint64_t>(plan.n_samples);
        for (std::size_t j = 0; j < n_slots; ++j) {
            if (st.row_of[j] >= 0 || st.comp_of[j] >= 0) {    // the rows this stage writes into a cell: eagle's
                const std::size_t c = static_cast<std::size_t>(st.row_of[j] >= 0 ? st.row_of[j] : st.comp_of[j]);
                const DLTensor& d = (st.row_of[j] >= 0 ? plan.rows[c] : plan.comps[c])->tensor->dl_tensor;
                plugin::ScalarHandle& h = handles[j];
                h.data = static_cast<char*>(d.data) + d.byte_offset;
                h.samples = static_cast<std::uint64_t>(plan.n_samples);
                h.stride = 1;
                h.deviceType = plugin::kEagleAbiDeviceCPU;
                h.deviceId = 0;
                params[j] = &h;
            } else if (st.read_of[j] >= 0) {    // a cell an earlier stage folded: the caller's plane or eagle's, read as a table
                const std::size_t c = static_cast<std::size_t>(st.read_of[j]);
                const eg_plane_s* p = plan.unit->split_cells[c].source >= 0 ? plan.bindings[static_cast<std::size_t>(plan.unit->split_cells[c].source)].plane : plan.outs[c];
                const DLTensor& d = p->tensor->dl_tensor;
                plugin::ScalarHandle& h = handles[j];
                h.data = static_cast<char*>(d.data) + d.byte_offset;
                h.samples = static_cast<std::uint64_t>(elements(d));
                h.stride = 1;
                h.deviceType = plugin::kEagleAbiDeviceCPU;
                h.deviceId = 0;
                params[j] = &h;
            } else if (st.source_of[j] >= 0) {
                params[j] = plan.params[static_cast<std::size_t>(st.source_of[j])];
            } else if (st.plane_of[j] >= 0 && st.unit->slots[j].mirror) {    // a vector plane: the generated code reads the plane's own pitches
                mirrors[j] = team_mirror(plan.team[static_cast<std::size_t>(st.plane_of[j])]->tensor->dl_tensor,
                                         plan.unit->team_planes[static_cast<std::size_t>(st.plane_of[j])], plugin::kEagleAbiDeviceCPU);
                params[j] = &mirrors[j];
            } else if (st.plane_of[j] >= 0) {
                const DLTensor& d = plan.team[static_cast<std::size_t>(st.plane_of[j])]->tensor->dl_tensor;
                const int role = st.unit->slots[j].role;
                plugin::ScalarHandle& h = handles[j];
                h.data = static_cast<char*>(d.data) + d.byte_offset;
                h.samples = static_cast<std::uint64_t>(role == EG_ROLE_LOOKUP ? elements(d)
                                                       : role == EG_ROLE_WIDE_IN || kept_out(st.unit->slots[j]) ? d.shape[d.ndim - 1] : plan.n_samples);
                h.stride = 1;
                h.deviceType = plugin::kEagleAbiDeviceCPU;
                h.deviceId = 0;
                params[j] = &h;
            } else {
                params[j] = st.unit->slots[j].dtype == EG_DTYPE_UINT64 ? static_cast<void*>(&n64) : static_cast<void*>(&n32);
            }
        }
        if (st.space == EG_STAGE_RUN) {    // a run-wide value: one call, after the folds of the stages before it, whatever the sample count (a call
                                           // of count 0 is not made, so the one call is stated as a range of one)
            exec::HostTeam::run_serial(st.unit->host_entry, params.data(), exec::Partition{ 0, 1, plan.n_samples });
            ++tiles;
            continue;
        }
        if (st.space == EG_STAGE_KEYS) {    // a value per key: one serial call over the keys of the keyed plane, whose index is the key's, after its fold
            const std::int64_t keys = key_count(*plan.unit, plan.unit->keyed[static_cast<std::size_t>(st.keyed)], plan.n_samples);
            n32 = static_cast<std::uint32_t>(keys);
            n64 = static_cast<std::uint64_t>(keys);
            if (keys > 0) {
                exec::HostTeam::run_serial(st.unit->host_entry, params.data(), exec::Partition{ 0, keys, keys });
                ++tiles;
            }
            continue;
        }
        if (st.team) {
            const std::int64_t blocks = team_blocks(plan, st);
            if (blocks > 0) {
                exec::HostTeam::run_serial(st.unit->host_entry, params.data(), exec::Partition{ 0, blocks, plan.n_samples });
                ++tiles;
            }
            continue;
        }
        for (const exec::Partition& part : plan.parts) {
            if (plan.structure == EG_STRUCTURE_HOST_SERIAL) {
                exec::HostTeam::run_serial(st.unit->host_entry, params.data(), part);
                tiles += part.count > 0 ? 1 : 0;
            } else {
                tiles += exec::HostTeam::run_team(st.unit->host_entry, params.data(), part, threads);
            }
        }
        for (const StageFacts::Fold& f : st.folds) {    // the stage's companions folded into their targets, with the stage's own arguments
            const DLTensor& target = (f.source >= 0 ? plan.bindings[static_cast<std::size_t>(f.source)].plane : plan.team[static_cast<std::size_t>(f.plane)])->tensor->dl_tensor;
            const std::int64_t size = elements(target);
            exec::HostTeam::run_serial(st.unit->companions[f.companion].fold, params.data(), exec::Partition{ 0, size, size });
        }
        if (plan.n_samples == 0) continue;
        for (std::size_t c = 0; c < plan.unit->split_cells.size(); ++c) {    // this stage's cell rows folded into their cells before the next stage reads them
            const SplitCell& sc = plan.unit->split_cells[c];
            if (sc.stage != static_cast<std::int32_t>(&st - plan.unit->stages.data())) continue;
            eg_reduce_desc rd{};
            rd.struct_size = sizeof(rd);
            rd.in = plan.rows[c];
            rd.out = sc.source >= 0 ? plan.bindings[static_cast<std::size_t>(sc.source)].plane : plan.outs[c];
            rd.comp = plan.comps[c];
            rd.op = sc.op;
            reduce_exec(cell_reduce_check(rd, sc.position, plan.n_samples), threads);
        }
    }
    check_scatter_status(plan);
    return tiles;
}

/** @brief The pre-phase of a launch of a unit with a group by key: the samples put in the stable order of their keys (``order``) with
 *  the first place of each key's run (``starts``), by the runtime's own sort, so a key outside [0, key_bound) is refused with the
 *  sort's message. The groups are the runs, so a run longer than the bound the group states is refused here, before any body runs. */
inline void order_groups(const eg_plan_s& plan, int threads) {
    const GroupFacts& g = plan.unit->group_record;
    const DLTensor& starts = plan.key_starts->tensor->dl_tensor;
    std::int32_t* first = static_cast<std::int32_t*>(starts.data);
    if (plan.n_samples == 0) {    // the sort's extent 0 writes starts all zero; the order plane holds no place
        std::fill_n(first, g.key_bound + 1, 0);
        return;
    }
    order_exec(order_of(key_order_desc(plan)), threads);    // the plan's own key plane (Context.h: plan-held planes)
    const std::string why = long_key_run(*plan.unit, first);
    if (!why.empty()) refuse(EG_BAD_REQUEST, why);
}

/** @brief Run @p plan once over each of its partitions on at most @p threads threads
 *  (HOST_SERIAL: one serial call per partition); returns the tiles run. */
inline std::uint64_t run_plan(const eg_plan_s& plan, int threads) {
    std::size_t group = 0;
    for (const DispatchFacts& f : plan.unit->dispatches) {    // an AUTO group's counters eagle made: zero at every launch (nothing reads them)
        if (f.strategy != EG_DISPATCH_AUTO) continue;
        const eg_plane_s* mix = plan.mix[group++];
        if (plan.bindings[static_cast<std::size_t>(f.mix)].plane == nullptr)
            std::memset(static_cast<char*>(mix->tensor->dl_tensor.data) + mix->tensor->dl_tensor.byte_offset, 0, static_cast<std::size_t>(f.k) * sizeof(std::uint32_t));
    }
    if (plan.unit->group_record.membership == EG_GROUP_KEY) order_groups(plan, threads);
    if (plan.unit->seg.present) return run_segmented(plan, threads);
    if (!plan.unit->stages.empty()) return run_split(plan, threads);
    std::uint64_t tiles = 0;
    if (set_count_slot(plan) >= 0) {    // an index set or a caller's active set: its positions [base, base + count) of the plan's one partition, cut at the live count; the entry maps them itself
        const eg_plane_s& c = *plan.bindings[static_cast<std::size_t>(set_count_slot(plan))].plane;
        const std::uint64_t live = *reinterpret_cast<const std::uint32_t*>(static_cast<const char*>(c.tensor->dl_tensor.data) +
                                                                          c.tensor->dl_tensor.byte_offset);
        check_index_live(plan, live);
        const exec::Partition& range = plan.parts[0];
        const std::int64_t end = std::min<std::int64_t>(range.base + range.count, static_cast<std::int64_t>(live));
        if (end > range.base) run_prefix(plan, threads, end, range.base);
        else fold_plan(plan, threads, 0, 0);    // no position ran: a cell is the reduction over no sample
        return end > range.base ? 1 : 0;
    }
    for (const exec::Partition& part : plan.parts) {
        if (plan.structure == EG_STRUCTURE_HOST_SERIAL) {
            exec::HostTeam::run_serial(plan.unit->host_entry, plan.params.data(), part);
            tiles += part.count > 0 ? 1 : 0;
        } else {
            tiles += exec::HostTeam::run_team(plan.unit->host_entry, plan.params.data(), part, threads,
                                              plan.unit->group_record.present ? group_bytes(*plan.unit) : 0);
        }
    }
    std::int64_t lo = plan.n_samples, hi = 0;    // the span of the partitions: the rows a launch wrote lie in it
    for (const exec::Partition& part : plan.parts)
        if (part.count > 0) lo = std::min(lo, part.base), hi = std::max(hi, part.base + part.count);
    const auto rows = plan.unit->cell_row > 0 ? rows_written(plan, lo, hi) : std::pair<std::int64_t, std::int64_t>{ 0, 0 };
    fold_plan(plan, threads, rows.first, rows.second);
    return tiles;
}

}  // namespace host
}  // namespace door
}  // namespace eagle
