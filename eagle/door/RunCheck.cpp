// SPDX-License-Identifier: Apache-2.0

// What a host and a DEVICE runner check alike: the runner description, the
// step's plans, and the report eg_run fills.
#include "eagle/door/Context.h"
#include "eagle/door/device/Seam.h"
#include "eagle/door/eg_unit_meta.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <tuple>

namespace eagle {
namespace door {

namespace {

/** @brief Refuse what this build of the runner does not run, by name. */
void check_desc(const eg_runner_desc& d) {
    if (d.flags & ~(EG_RUN_RECORD | EG_RUN_REORDER | EG_RUN_SLOT_FILL))
        refuse(EG_BAD_REQUEST, "eg_runner_desc.flags: unknown bits " + std::to_string(d.flags));
    const bool record = (d.flags & EG_RUN_RECORD) != 0;
    const bool refine = d.events == EG_EVENTS_REFINE;
    if (d.events != EG_EVENTS_STEP && !refine) refuse(EG_BAD_REQUEST, "unknown events " + std::to_string(d.events));
    if (d.on_no_event != EG_NO_EVENT_REFUSE && d.on_no_event != EG_NO_EVENT_ZERO)
        refuse(EG_BAD_REQUEST, "unknown on_no_event " + std::to_string(d.on_no_event));
    if (d.steps_reverse == EG_STEPS_REVERSE_FUSED && !record)
        refuse(EG_BAD_REQUEST, "steps_reverse FUSED needs EG_RUN_RECORD");
    if (d.steps_reverse != EG_STEPS_REVERSE_PER_STEP && d.steps_reverse != EG_STEPS_REVERSE_FUSED &&
        d.steps_reverse != EG_STEPS_REVERSE_AUTO)
        refuse(EG_BAD_REQUEST, "unknown steps_reverse " + std::to_string(d.steps_reverse));
    if (d.n_derived < 0) refuse(EG_BAD_REQUEST, "n_derived " + std::to_string(d.n_derived) + " < 0");
    if (d.n_derived > 0 && !record && !refine)
        refuse(EG_NOT_WRITTEN, "derived units without EG_RUN_RECORD (the refine roles) are not "
               "written in this build of the door");
    if (record && (d.n_derived == 0 || d.derived_roles == nullptr || d.derived_units == nullptr))
        refuse(EG_BAD_REQUEST, "EG_RUN_RECORD needs its derived units: n_derived, derived_roles and derived_units");
    if (!record && (d.window != 0 || d.memory_budget != 0))
        refuse(EG_BAD_REQUEST, "window and memory_budget set how a recorded run is reversed: without "
               "EG_RUN_RECORD both are 0");
    if (d.max_steps < 1) refuse(EG_BAD_REQUEST, "max_steps " + std::to_string(d.max_steps) + " < 1");
    if (d.n_plans < 1 || d.plans == nullptr)
        refuse(EG_BAD_REQUEST, "eg_runner_desc: n_plans " + std::to_string(d.n_plans) + " needs plans");
}

/** @brief Check the step's plans: the first finishes, no other does, one sample count. */
void check_plans(const eg_ctx& ctx, const eg_runner_desc& d) {
    for (int i = 0; i < d.n_plans; ++i) check_handle(ctx.plans, d.plans[i], "eg_runner_desc.plans[i]");
    for (int i = 0; i < d.n_plans; ++i) {    // a SEGMENTED group is a runner's whole step, launched once per step and never recorded
        const eg_unit_s& u = *d.plans[i]->unit;
        if (!u.seg.present) continue;
        if (d.n_plans > 1)
            refuse(EG_NOT_WRITTEN, "unit '" + u.name + "': a SEGMENTED dispatch group is the whole step of its runner, not one plan of several");
        if ((d.flags & EG_RUN_RECORD) || d.events == EG_EVENTS_REFINE)
            refuse(EG_NOT_WRITTEN, "unit '" + u.name + "': a SEGMENTED dispatch group is not recorded or refined (its launch reads the classes back)");
    }
    const eg_plan_s& first = *d.plans[0];
    const FinishFacts& f = first.unit->finish;
    if (!f.present)
        refuse(EG_BAD_REQUEST, "plans[0] (unit '" + first.unit->name + "') has no finish: the first plan "
               "of a runner carries the finish mask");
    if (first.n_samples > std::numeric_limits<std::uint32_t>::max())
        refuse(EG_BAD_REQUEST, "n_samples " + std::to_string(first.n_samples) + ": the finished counter "
               "is uint32");
    if (d.n_plans > 1 && f.steps == EG_STEPS_AUTO) {    // one step per launch: the runner owns the steps word
        if (first.bindings[static_cast<std::size_t>(f.steps_slot)].plane != nullptr)
            refuse(EG_BAD_REQUEST, "unit '" + first.unit->name + "': finish steps AUTO in a several-plan step runs one step per launch, "
                   "the runner writes the steps word: do not bind it");
        if ((d.flags & EG_RUN_RECORD) || d.events == EG_EVENTS_REFINE)
            refuse(EG_NOT_WRITTEN, "unit '" + first.unit->name + "': finish steps AUTO in a several-plan step is not recorded or refined "
                   "in this build of the door");
    }
    for (int i = 1; i < d.n_plans; ++i) {
        const eg_plan_s& p = *d.plans[i];
        if (p.n_samples != first.n_samples)
            refuse(EG_BAD_REQUEST, "plans[" + std::to_string(i) + "] runs " + std::to_string(p.n_samples) +
                   " samples, plans[0] runs " + std::to_string(first.n_samples));
        if (p.unit->finish.present)
            refuse(EG_NOT_WRITTEN, "plans[" + std::to_string(i) + "] (unit '" + p.unit->name + "'): a second "
                   "finishing plan in one step is not written in this build of the door");
    }
    if (d.n_plans > 1 && f.steps != 1 && f.steps != EG_STEPS_AUTO)
        refuse(EG_BAD_REQUEST, "unit '" + first.unit->name + "' advances " + std::to_string(f.steps) +
               " steps per launch, but each plan of a several-plan step takes one step per launch");
}

/** @brief Whether FUSED won in the row of @p table nearest (@p width, @p k) by log2 distance, at @p regime; ties go to the
 *  smaller (width, k, lo, hi) as the old path's min over row tuples did. */
bool fused_wins(const StepsTable& table, std::int64_t width, std::int64_t k, double regime) {
    const auto key = [&](const StepsRow& r) {
        const double distance = std::fabs(std::log2(static_cast<double>(width) / static_cast<double>(r.width))) +
                                std::fabs(std::log2(static_cast<double>(k) / static_cast<double>(r.k)));
        return std::make_tuple(distance, r.width, r.k, r.lo, r.hi);
    };
    const StepsRow& row = *std::min_element(table.rows.begin(), table.rows.end(),
                                            [&](const StepsRow& a, const StepsRow& b) { return key(a) < key(b); });
    return row.lo <= regime && regime <= row.hi;
}

/** @brief Resolve steps_reverse AUTO in @p d to PER_STEP or FUSED (see eg_runner_desc); a FUSED choice makes the window K,
 *  a PER_STEP one drops the K-step vjp from the derived units into @p kept. */
void resolve_steps_reverse(const eg_ctx& ctx, eg_runner_desc& d, bool device, KeptDerived& kept) {
    if (d.steps_reverse != EG_STEPS_REVERSE_AUTO) return;
    const eg_unit_s& unit = *d.plans[0]->unit;
    const std::int64_t k = unit.finish.steps;
    const StepsTable& table = device ? unit.finish.device_reverse : unit.finish.host_reverse;
    const bool fits = (d.flags & EG_RUN_RECORD) && k > 1 && (d.window == 0 || d.window == k) &&
                      d.events != EG_EVENTS_REFINE && !table.rows.empty();
    bool fused = false;
    if (fits) {
        const std::int64_t resident = device ? static_cast<std::int64_t>(ctx.dev.sms) * ctx.dev.threads_per_sm : 0;
        const bool per_resident = table.per_resident;
        if (per_resident && resident <= 0)
            refuse(EG_BAD_REQUEST, "steps_reverse AUTO: unit '" + unit.name + "' states a per-resident table, but this runner's "
                   "device states no SM count or resident threads per SM");
        const std::int64_t width = std::count_if(unit.slots.begin(), unit.slots.end(),
                                                 [](const SlotFacts& s) { return s.role == EG_ROLE_MUTABLE; });
        fused = fused_wins(table, width, k, static_cast<double>(d.plans[0]->n_samples) / (per_resident ? resident : 1));
    }
    if (fused) {
        d.steps_reverse = EG_STEPS_REVERSE_FUSED;
        d.window = k;
        return;
    }
    d.steps_reverse = EG_STEPS_REVERSE_PER_STEP;
    for (std::int32_t i = 0; i < d.n_derived; ++i)
        if (d.derived_roles[i] != EG_DERIVED_FUSED_VJP) {
            kept.roles.push_back(d.derived_roles[i]);
            kept.units.push_back(d.derived_units[i]);
        }
    if (static_cast<std::int32_t>(kept.roles.size()) == d.n_derived) return;
    d.n_derived = static_cast<std::int32_t>(kept.roles.size());
    d.derived_roles = kept.roles.data();
    d.derived_units = kept.units.data();
}

/** @brief Refuse a step graph @p graph (entry @p index of the array) the runner cannot run once per step, by name: a graph of another context or
 *  side, a unit that advances more or fewer than one step per launch, one holding a run, a tape or a host node, a recorded run's graph not ended with EG_RECORD_DIFF, and (with EG_RUN_REORDER) a per-sample
 *  plane that only the graph touches, which the reorder would leave in sample order while the plans' move. */
void check_step_graph(eg_ctx& ctx, const eg_runner_desc& d, bool device, eg_graph_s* graph, std::int32_t index) {
    const std::string name = "step_graphs[" + std::to_string(index) + "]";
    const bool on_device = ctx.dev_graphs.count(reinterpret_cast<DeviceGraph*>(graph)) != 0;
    if (!on_device && ctx.graphs.count(graph) == 0)
        refuse(EG_BAD_REQUEST, name + ": not a graph recorded on this context");
    if (on_device != device)
        refuse(EG_BAD_REQUEST, name + ": a " + (on_device ? "device" : "host") + " graph in a " +
               (device ? "device" : "host") + " runner; a runner runs graphs recorded on its own side");
    const bool recording = (d.flags & EG_RUN_RECORD) != 0;
    if (recording && (d.flags & EG_RUN_REORDER) && device)
        refuse(EG_NOT_WRITTEN, name + " in a recorded run with EG_RUN_REORDER on a device: the reverse replays the reorders on the host; this is not written in "
               "this build of the door");
    const std::int64_t f1 = d.plans[0]->unit->finish.steps;
    if (f1 != 1)
        refuse(EG_BAD_REQUEST, name + ": the graph runs once per step, so each plan must advance exactly one step per launch (unit '" +
               d.plans[0]->unit->name + "' takes " + (f1 == EG_STEPS_AUTO ? "an automatic count of" : std::to_string(f1)) + " steps)");
    eg_graph_description desc{};
    desc.struct_size = sizeof(desc);
    if (on_device) device_graph_describe(ctx, graph, &desc);
    else graph_describe(ctx, graph, &desc);
    if (recording && (desc.flags & EG_RECORD_DIFF) == 0)
        refuse(EG_BAD_REQUEST, name + ": a recording runner's step graph is reversed per step: end it with EG_RECORD_DIFF");
    std::set<const eg_plane_s*> bound;
    for (int i = 0; i < d.n_plans; ++i)
        for (const eg_plan_s::Binding& b : d.plans[i]->bindings) bound.insert(b.plane);
    for (int i = 0; i < desc.n_nodes; ++i) {
        const eg_graph_node& n = *reinterpret_cast<const eg_graph_node*>(reinterpret_cast<const char*>(desc.nodes) + static_cast<std::size_t>(i) * desc.node_size);
        if (n.kind == EG_GNODE_RUN) refuse(EG_BAD_REQUEST, name + ": a graph that runs a runner cannot be a step: a run is not per-step work");
        if (on_device && n.kind == EG_GNODE_COND)
            refuse(EG_NOT_WRITTEN, name + ": a conditional inside a device step graph is not written in this build of the door (the driver "
                   "refuses a conditional node in the child graph of the loop's own conditional body)");
        if ((d.flags & EG_RUN_REORDER) == 0) continue;
        for (int j = 0; j < n.n_planes; ++j)
            if (bound.count(reinterpret_cast<const eg_plane_s*>(n.planes[j])) == 0 && elements(reinterpret_cast<const eg_plane_s*>(n.planes[j])->tensor->dl_tensor) >= d.plans[0]->n_samples)
                refuse(EG_BAD_REQUEST, "EG_RUN_REORDER cannot move a per-sample plane only " + name + " touches (node " + std::to_string(i) +
                       ", plane " + std::to_string(j) + "): drop EG_RUN_REORDER or bind the plane to a plan of the runner");
    }
}

/** @brief Refuse the step graphs of @p d the runner cannot run once per step, by name: a malformed array, positions that decrease or lie past
 *  the last plan, a recorded or refined run with a graph after the first plan or one graph twice (its tape is the graph's own), then each
 *  graph (check_step_graph). */
void check_step_graphs(eg_ctx& ctx, const eg_runner_desc& d, bool device) {
    if (d.n_step_graphs < 0 || (d.n_step_graphs > 0 && d.step_graphs == nullptr))
        refuse(EG_BAD_REQUEST, "eg_runner_desc: n_step_graphs " + std::to_string(d.n_step_graphs) + " needs step_graphs");
    if (d.n_step_graphs == 0) return;
    const bool recorded = (d.flags & EG_RUN_RECORD) != 0 || d.events == EG_EVENTS_REFINE;
    for (std::int32_t i = 0; i < d.n_step_graphs; ++i) {
        const std::int32_t at = d.step_graphs[i].before_plan;
        const std::string name = "step_graphs[" + std::to_string(i) + "]";
        if (at < 0 || at > d.n_plans)
            refuse(EG_BAD_REQUEST, name + ": before_plan " + std::to_string(at) + " is outside 0 .. n_plans (" + std::to_string(d.n_plans) + ")");
        if (i > 0 && at < d.step_graphs[i - 1].before_plan)
            refuse(EG_BAD_REQUEST, name + ": before_plan " + std::to_string(at) + " is before the previous graph's " +
                   std::to_string(d.step_graphs[i - 1].before_plan) + "; the array is the step's order, so positions must not decrease");
        if (recorded && at > 0)
            refuse(EG_BAD_REQUEST, name + ": before_plan " + std::to_string(at) + " comes after a plan in a recorded or refined step; "
                   "put the node before the plan (before_plan 0)");
        for (std::int32_t j = 0; recorded && j < i; ++j)
            if (d.step_graphs[j].graph == d.step_graphs[i].graph)
                refuse(EG_BAD_REQUEST, name + ": the graph is also step_graphs[" + std::to_string(j) + "]; a recorded or refined step keeps one tape per graph");
    }
    for (std::int32_t i = 0; i < d.n_step_graphs; ++i) check_step_graph(ctx, d, device, d.step_graphs[i].graph, i);
}

constexpr std::int64_t kMinEvery = 4;            ///< the fewest steps between two compactions
constexpr std::int64_t kDefaultEvery = 16;       ///< the cadence when ``every`` is 0, rounded up to whole launches
constexpr double kThetaLow = 0.25, kThetaHigh = 0.75;

}  // namespace

/** @brief Refuse EG_RUN_SLOT_FILL where there is no persistent entry to count: a host runner, a fixed-step unit, a recorded run. */
void check_slot_fill(const eg_runner_desc& d, bool device) {
    if ((d.flags & EG_RUN_SLOT_FILL) == 0) return;
    const eg_unit_s& u = *d.plans[0]->unit;
    if (!device)
        refuse(EG_NOT_WRITTEN, "EG_RUN_SLOT_FILL: the slot fill is counted by a device persistent entry; a host runner has none");
    if (u.finish.steps != EG_STEPS_AUTO)
        refuse(EG_BAD_REQUEST, "EG_RUN_SLOT_FILL: unit '" + u.name + "' takes a fixed step count; only a unit with automatic steps has a persistent entry");
    if (d.flags & EG_RUN_RECORD)
        refuse(EG_NOT_WRITTEN, "EG_RUN_SLOT_FILL with EG_RUN_RECORD: a recorded run of an automatic unit runs its K-step twin, which has no persistent entry");
}

/** @brief eg_runner_new's checks of @p d both runners share (@p device: a DEVICE runner); steps_reverse AUTO is
 *  resolved in @p d (@p kept holds a derived set it had to shorten). */
void check_runner(eg_ctx& ctx, eg_runner_desc& d, bool device, KeptDerived& kept) {
    check_desc(d);
    check_plans(ctx, d);
    check_slot_fill(d, device);
    check_step_graphs(ctx, d, device);
    resolve_steps_reverse(ctx, d, device, kept);
}

void step_graph_retain(const eg_ctx& ctx, eg_graph_s* graph) {
    if (device_graph(ctx, graph)) device_graph_retain(graph);
    else graph_retain(graph);
}

void step_graph_release(eg_ctx& ctx, eg_graph_s* graph) {
    if (device_graph(ctx, graph)) device_graph_release(ctx, graph);
    else graph_release(ctx, graph);
}

/** @brief The active set the plans read, or none: all of them or none must read one. */
bool check_active(const eg_runner_desc& d) {
    int reading = 0;
    for (int i = 0; i < d.n_plans; ++i) reading += d.plans[i]->unit->active_map_slot >= 0;
    if (reading == 0) {
        if (d.every != 0)
            refuse(EG_BAD_REQUEST, "every " + std::to_string(d.every) + ": the plans read no active set, so "
                   "compaction does not apply; pass 0");
        if (d.flags & EG_RUN_REORDER)
            refuse(EG_BAD_REQUEST, "EG_RUN_REORDER: the plans read no active set, so there is nothing to "
                   "reorder; build the unit with one");
        return false;
    }
    if (reading != d.n_plans)
        refuse(EG_BAD_REQUEST, "the plans of one step must all read an active set or none: " +
               std::to_string(reading) + " of " + std::to_string(d.n_plans) + " do");
    for (int i = 0; i < d.n_plans; ++i) {
        const eg_plan_s& p = *d.plans[i];
        if (p.parts.size() != 1 || p.parts[0].base != 0 || p.parts[0].count != p.n_samples)
            refuse(EG_BAD_REQUEST, "plans[" + std::to_string(i) + "]: a plan that reads an active set runs "
                   "one whole partition");
        if (p.active_owner != nullptr)
            refuse(EG_BAD_REQUEST, "plans[" + std::to_string(i) + "] already reads the active set of another "
                   "runner");
        if (p.bindings[static_cast<std::size_t>(p.unit->active_map_slot)].plane != nullptr ||
            p.bindings[static_cast<std::size_t>(p.unit->active_count_slot)].plane != nullptr)
            refuse(EG_BAD_REQUEST, "plans[" + std::to_string(i) + "] has an active map or count the caller bound: "
                   "the runner makes the active set, so a plan it runs binds neither");
    }
    const std::int64_t group = d.plans[0]->unit->group;
    for (int i = 1; i < d.n_plans; ++i)
        if (d.plans[i]->unit->group != group)
            refuse(EG_BAD_REQUEST, "plans[" + std::to_string(i) + "] compacts groups of " +
                   std::to_string(d.plans[i]->unit->group) + " lanes, plans[0] groups of " + std::to_string(group));
    if (group > 1 && (d.flags & EG_RUN_REORDER))
        refuse(EG_BAD_REQUEST, "EG_RUN_REORDER: an active set over groups of " + std::to_string(group) +
               " lanes compacts whole groups, which a reorder would split");
    const std::int64_t k = launch_steps(d.plans[0]->unit->finish, static_cast<std::size_t>(d.n_plans));
    if (k == EG_STEPS_AUTO) {
        if (d.every != 0)
            refuse(EG_BAD_REQUEST, "every " + std::to_string(d.every) + ": a unit with steps AUTO compacts after "
                   "every launch in which a sample finished; pass 0");
    } else {
        if (d.every < 0) refuse(EG_BAD_REQUEST, "every " + std::to_string(d.every) + " < 0");
        if (d.every % k != 0)
            refuse(EG_BAD_REQUEST, "every " + std::to_string(d.every) + " is not a whole number of launches of " +
                   std::to_string(k) + " step(s)");
        if (d.every != 0 && d.every < kMinEvery)
            refuse(EG_BAD_REQUEST, "every " + std::to_string(d.every) + " is below " + std::to_string(kMinEvery) +
                   " steps: a compaction scans every sample, so a shorter cadence costs more than it saves");
    }
    if (d.flags & EG_RUN_REORDER)
        if (!(d.reorder_theta >= kThetaLow && d.reorder_theta <= kThetaHigh))
            refuse(EG_BAD_REQUEST, "reorder_theta " + std::to_string(d.reorder_theta) + " is outside [" +
                   std::to_string(kThetaLow) + ", " + std::to_string(kThetaHigh) + "]");
    return true;
}

std::vector<Owned> owned_planes(const eg_runner_s& runner) {
    std::vector<Owned> out;
    const auto add = [&](const eg_plane_s* plane) {
        const DLTensor& t = plane->tensor->dl_tensor;
        char* data = static_cast<char*>(t.data) + t.byte_offset;
        for (const Owned& o : out)
            if (o.data == data) return;
        const std::size_t bytes = static_cast<std::size_t>(t.dtype.bits / 8);
        std::int64_t rows = 1;               // a (components, n) plane moves one row of n samples at a time
        for (int i = 0; i + 1 < t.ndim; ++i) rows *= t.shape[i];
        for (std::int64_t r = 0; r < rows; ++r)
            out.push_back({ data + static_cast<std::size_t>(r * t.shape[t.ndim - 1]) * bytes, bytes });
    };
    const eg_plan_s& first = *runner.plans[0];
    add(first.bindings[first.unit->finish.mask_slot].plane);
    for (const eg_plan_s* p : runner.plans)
        for (std::size_t s = 0; s < p->bindings.size(); ++s) {
            const std::int32_t role = p->unit->slots[s].role;
            if (p->bindings[s].plane != nullptr && !p->unit->slots[s].gathered &&    // a gathered matrix's columns are not lanes
                (role == EG_ROLE_MUTABLE || role == EG_ROLE_PLANE_IN || role == EG_ROLE_TERMINATED || role == EG_ROLE_OUT ||
                 role == EG_ROLE_WIDE_IN || kept_out(p->unit->slots[s])))
                add(p->bindings[s].plane);
        }
    return out;
}

/** @brief Refuse an index set's live count above the entries its plan holds: the map's, else the sample count's. */
void check_index_live(const eg_plan_s& plan, std::uint64_t live) {
    std::uint64_t limit = static_cast<std::uint64_t>(plan.n_samples);   // a prefix set: up to the sample count
    const std::int32_t map = set_map_slot(plan);
    if (map >= 0) {
        const DLTensor& m = plan.bindings[static_cast<std::size_t>(map)].plane->tensor->dl_tensor;
        limit = static_cast<std::uint64_t>(m.shape[0]);
    }
    if (live > limit)
        refuse(EG_BAD_REQUEST, "the index count " + std::to_string(live) + " is above the " +
               (map >= 0 ? "map's " : "sample count's ") + std::to_string(limit) + " entries");
}

/** @brief The steps between two compactions of a fixed-step active set: @p d's ``every``, else the smallest
 *  whole number of launches of at least kDefaultEvery steps. */
std::int64_t active_every_steps(const eg_runner_desc& d) {
    const std::int64_t k = launch_steps(d.plans[0]->unit->finish, static_cast<std::size_t>(d.n_plans));
    return d.every != 0 ? d.every : k * ((kDefaultEvery + k - 1) / k);
}

/** @brief Refuse a NULL report or one too small to hold its struct_size. */
void check_report(const eg_run_report* report) {
    if (report == nullptr) refuse(EG_BAD_REQUEST, "eg_run: report is NULL");
    if (report->struct_size < sizeof(std::uint32_t))
        refuse(EG_BAD_REQUEST, "eg_run_report.struct_size " + std::to_string(report->struct_size) + " is too small");
}

/** @brief Write @p r into @p report per the OUTPUT struct rule (the bytes its struct_size covers). */
void note_launches_by_k(eg_run_report& report, std::int64_t k, std::int64_t launches) {
    if (k < 1 || launches < 1) return;
    int bin = 0;
    while (bin + 1 < EG_K_BINS && (k >> (bin + 1)) != 0) ++bin;
    report.launches_by_k[bin] += launches;
}

void write_report(eg_run_report* report, eg_run_report r) {
    const std::uint32_t size = std::min<std::uint32_t>(report->struct_size, sizeof(r));
    r.struct_size = size;
    std::memcpy(static_cast<void*>(report), static_cast<const void*>(&r), size);
}

}  // namespace door
}  // namespace eagle
