// SPDX-License-Identifier: Apache-2.0

// Host recording: between eg_record_begin and eg_record_end the recordable
// calls (eg_launch, eg_run, eg_reduce, eg_copy, eg_fft_run, eg_gemm_run, eg_host_call) and conditionals are kept as
// an ordered tree of nodes instead of running; eg_graph_launch replays it in
// C. A node holds a reference to each plan, runner and plane it names (the
// plan, runner, transform plan and plane counts of slice 1), so a recorded graph outlives the
// caller's handles; eg_graph_free drops them. In a device recording the same nodes become host nodes of the capture
// (record_host_step): the graph holds them and their references until it is freed.
#include "eagle/door/Context.h"
#include "eagle/door/host/Graph.h"
#include "eagle/door/host/Ops.h"
#include "eagle/door/device/Seam.h"
#include "eagle/door/host/Team.h"
#include "eagle/door/host/Shape.h"
#include "eagle/exec/HostTable.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <memory>

namespace eagle {
namespace door {

namespace {

/** @brief The planes a node names directly. */
std::vector<eg_plane_s*> planes_of(const Node& n) {
    switch (n.kind) {
        case Node::Reduce: return { n.reduce.in, n.reduce.out, n.reduce.comp, n.reduce.index };
        case Node::Scan:
            return { n.scan.in, n.scan.out, n.scan.index };
        case Node::Compact: return { n.compact.keep, n.compact.kept, n.compact.count };
        case Node::Order:
            return { n.order.keys, n.order.order, n.order.starts };
        case Node::Reorder: {
            std::vector<eg_plane_s*> all = n.reorder.planes;
            all.push_back(n.reorder.order);
            return all;
        }
        case Node::Copy:
        case Node::Fft: return { n.src, n.dst };
        case Node::Gemm: return { n.src, n.rhs, n.dst };
        case Node::Cond: return { n.cell, n.baseline, n.counter, n.limit, n.brk };
        case Node::Child:
        case Node::Host: return n.hplanes;
        default: return {};
    }
}

void retain(const Node& n) {
    if (n.plan != nullptr) ++n.plan->refs;
    if (n.runner != nullptr) ++n.runner->refs;
    if (n.fft != nullptr) ++n.fft->refs;
    if (n.gemm != nullptr) ++n.gemm->refs;
    if (n.host != nullptr) ++n.host->refs;
    for (eg_plane_s* p : planes_of(n))
        if (p != nullptr) ++p->refs;
}

void release(Context& ctx, const std::vector<Node>& nodes)
{
    for (const Node& n : nodes) {
        if (n.plan != nullptr) plan_release(ctx, n.plan);
        if (n.runner != nullptr) runner_release(ctx, n.runner);
        if (n.fft != nullptr) fft_release(ctx, n.fft);
        if (n.gemm != nullptr) gemm_release(ctx, n.gemm);
        if (n.host != nullptr) host_node_release(ctx, n.host);
        for (eg_plane_s* p : planes_of(n))
            if (p != nullptr) plane_release(ctx, p);
        for (const std::vector<Node>& arm : n.arms) release(ctx, arm);
    }
}

}  // namespace
}  // namespace door
}  // namespace eagle

/** @brief What a recording keeps besides the node tree: the open conditionals (their arm lists take the next call) and the shape. */
struct eg_recording_s {
    std::vector<eagle::door::Node> top;
    std::vector<eagle::door::Node*> conds;      ///< the open conditionals, outermost first
    eagle::door::GraphShape shape;
    eagle::door::DescribeStore
        described; ///< the arrays of the last description of this recording

    /** @brief The list the next call is recorded into. */
    std::vector<eagle::door::Node>& current() { return conds.empty() ? top : conds.back()->arms.back(); }
};

namespace eagle {
namespace door {

bool marks_finished(const eg_unit_s& u, std::size_t slot)
{
    if (u.slots[slot].role != EG_ROLE_TERMINATED)
        return false;
    if (u.finish.present
        && u.finish.mask_slot == static_cast<std::int32_t>(slot))
        return true;
    if (!u.seg.present)
        return false;
    // a member's own finish record names a slot of the member: joined, it is a
    // slot of the group (the branches first, then the classify or sweep unit)
    const auto marks = [&](const eg_unit_s* m, std::size_t member) {
        return m != nullptr && m->finish.present
            && u.seg.join[member][static_cast<std::size_t>(m->finish.mask_slot)]
            == static_cast<std::int32_t>(slot);
    };
    const std::size_t k = u.seg.branches.size();
    for (std::size_t j = 0; j < k; ++j)
        if (marks(u.seg.branches[j], j))
            return true;
    return marks(u.seg.dynamic ? u.seg.sweep : u.seg.classify, k);
}

int slot_access(const eg_unit_s& u, std::size_t slot)
{
    const std::int32_t role = u.slots[slot].role;
    if (role == EG_ROLE_TERMINATED)
        return marks_finished(u, slot) ? 2 : 0;
    if (role == EG_ROLE_MUTABLE)
        return 2;
    if (reads_role(role))
        return 0;
    return writes_role(role) ? 1 : -1;
}

namespace {

/** @brief What a replay of an EG_RECORD_DIFF graph keeps for the reverse: the copies before each leaf and what each test saw. */
struct Tape {
    GraphDiff* diff;
    std::vector<int> iters;                     ///< the iteration of each enclosing WHILE, outermost first
};

void replay(Context& ctx, const std::vector<Node>& nodes, Tape* tape = nullptr);
void run_node(Context& ctx, const Node& n, Tape* tape);

/** @brief One host step of a device graph: the recorded node, what it is called in a failure, and its context. */
struct HostStep {
    Context* ctx = nullptr;
    std::vector<Node> node;                     ///< the one node it runs
    std::string name;
};

/** @brief The step's words in a failure: the call that was recorded. */
std::string describe(const Node& n) {
    switch (n.kind) {
        case Node::Launch: return "eg_launch of unit '" + n.plan->unit->name + "'";
        case Node::Run: return "eg_run";
        case Node::Reduce: return "eg_reduce";
        case Node::Scan: return "eg_scan";
        case Node::Compact: return "eg_compact";
        case Node::Order:
            return "eg_order_by_key";
        case Node::Reorder:
            return "eg_reorder";
        case Node::Copy: return "eg_copy";
        case Node::Fft: return "eg_fft_run";
        case Node::Gemm: return "eg_gemm_run";
        case Node::Cond: return "a conditional";
        case Node::Host: return host_node_label(n);
        case Node::Child: return child_label(n.child->request.name);
    }
    return "a host step";
}

/** @brief The planes @p n touches: one per bound plane of each launch, and the named planes of the other calls. */
std::vector<PlaneUse> uses_of(const Node& n) {
    std::vector<PlaneUse> uses;
    const auto add = [&](eg_plane_s* p, const char* name, int access, int slot = -1) {
        if (p != nullptr && access >= 0) uses.push_back({ p, access, slot, name });
    };
    const auto add_plan = [&](const eg_plan_s& plan) {
        for (std::size_t s = 0; s < plan.bindings.size(); ++s)
            add(plan.bindings[s].plane, plan.unit->slots[s].name.c_str(), slot_access(*plan.unit, s), static_cast<int>(s));
    };
    switch (n.kind) {
        case Node::Launch: add_plan(*n.plan); break;
        case Node::Run:
            for (const eg_plan_s* plan : n.runner->plans) add_plan(*plan);
            break;
        case Node::Reduce:
            add(n.reduce.in, "in", 0);
            add(n.reduce.out, "out", 1);
            add(n.reduce.comp, "comp", n.reduce.pair ? 1 : 0);
            add(n.reduce.index, "index", 1);
            break;
        case Node::Compact:
            add(n.compact.keep, "keep", 0);
            add(n.compact.kept, "kept", 1);
            add(n.compact.count, "count", 1);
            break;
        case Node::Order:
            add(n.order.keys, "keys", 0);
            add(n.order.order, "order", 1);
            add(n.order.starts, "starts", 1);
            break;
        case Node::Reorder:
            for (eg_plane_s* p : n.reorder.planes)
                add(p, "plane", 2);
            add(n.reorder.order, "order", 0);
            break;
        case Node::Scan:
            add(n.scan.in, "in", 0);
            add(n.scan.out, "out", 1);
            add(n.scan.index, "index", 1);
            break;
        case Node::Copy:
        case Node::Fft:
            add(n.src, "src", 0);
            add(n.dst, "dst", 1);
            break;
        case Node::Gemm:
            add(n.src, "a", 0);
            add(n.rhs, "b", 0);
            add(n.dst, "c", 1);
            break;
        case Node::Cond:
            add(n.cell, "cell", 0);
            add(n.baseline, "baseline", 0);
            add(n.counter, "counter", 1);
            add(n.limit, "limit", 0);
            add(n.brk, "brk", 2);
            break;
        case Node::Child:
        case Node::Host: return host_node_uses(n);
    }
    return uses;
}

/** @brief The unit a launch runs, or a run's first plan's; empty for the other calls. */
std::string unit_name(const Node& n) {
    if (n.plan != nullptr) return n.plan->unit->name;
    if (n.host != nullptr) return n.host->name;
    return n.runner != nullptr && !n.runner->plans.empty() ? n.runner->plans.front()->unit->name : std::string();
}

/** @brief What a conditional's test and a run report beyond their planes. */
NodeFacts facts_of(const Node& n) {
    NodeFacts f;
    if (n.kind == Node::Cond) {
        f.cond_flags = n.negate ? EG_COND_NEGATE : 0;
        f.has_baseline = n.baseline != nullptr;
        f.max_iters = n.max_iters;
        f.cell_index = n.cell_index;
        f.has_brk = n.brk != nullptr;
        f.counter = n.counter;
    } else if (n.kind == Node::Run) {
        f.n_plans = static_cast<std::int32_t>(n.runner->plans.size());
        f.n_samples = n.runner->plans.front()->n_samples;
    } else if (n.kind == Node::Launch) {
        f.n_samples = n.plan->n_samples;
    }
    return f;
}

/** @brief The description kind of a recorded node. */
eg_gnode_kind gnode_kind(const Node& n) {
    switch (n.kind) {
        case Node::Launch: return EG_GNODE_LAUNCH;
        case Node::Run: return EG_GNODE_RUN;
        case Node::Reduce: return EG_GNODE_REDUCE;
        case Node::Scan: return EG_GNODE_SCAN;
        case Node::Compact: return EG_GNODE_COMPACT;
        case Node::Order:
            return EG_GNODE_ORDER;
        case Node::Reorder:
            return EG_GNODE_REORDER;
        case Node::Copy: return EG_GNODE_COPY;
        case Node::Fft: return EG_GNODE_FFT;
        case Node::Gemm: return EG_GNODE_GEMM;
        case Node::Cond: return EG_GNODE_COND;
        case Node::Host: return EG_GNODE_HOST;
        case Node::Child: return EG_GNODE_CHILD;
    }
    return EG_GNODE_LAUNCH;
}

/** @brief What the driver's host node runs at each replay, on a driver thread: the recorded step on the context's host
 *  team. It makes no CUDA call (the driver forbids it inside a host node; the host steps make none) and never throws;
 *  a failure is stored for the next eg_graph_launch or eg_sync. */
void run_host_step(void* user, StepFailure& failure) noexcept {
    const auto* step = static_cast<const HostStep*>(user);
    try {
        replay(*step->ctx, step->node);
    } catch (const std::exception& e) {
        failure.set(step->name + ": " + e.what());
    } catch (...) {
        failure.set(step->name + ": an unknown failure inside eagle");
    }
}

/** @brief The graph is freed: drop the references the step holds. */
void release_host_step(Context& ctx, void* user)
{
    const std::unique_ptr<HostStep> step(static_cast<HostStep*>(user));
    release(ctx, step->node);
}

/** @brief Keep @p node as a host node of the device recording in scope, holding a reference to what it names. */
void record_host_step(Context& ctx, Node&& node)
{
    auto step = std::make_unique<HostStep>();
    step->ctx = &ctx;
    step->name = describe(node);
    step->node.push_back(std::move(node));
    retain(step->node.front());
    try {
        device_record_host_step(ctx, run_host_step, step.get(), release_host_step);
    } catch (...) {
        release(ctx, step->node);
        throw;
    }
    step.release();
}

/** @brief Record @p node when @p ctx is recording; false when it is not (the caller runs it). A device recording keeps
 *  it as a host node of the capture. */
bool record(Context& ctx, Node&& node)
{
    if (ctx.dev_rec != nullptr && node.kind == Node::Host) {
        device_record_host_node(ctx, std::move(node));
        return true;
    }
    if (ctx.dev_rec != nullptr) {
        device_refuse_host_in_body(ctx, describe(node));
        if (node.kind == Node::Launch) device_note_host_launch(ctx, *node.plan);
        device_shape(ctx).add(gnode_kind(node), describe(node), unit_name(node), uses_of(node), facts_of(node));
        record_host_step(ctx, std::move(node));
        return true;
    }
    if (ctx.rec == nullptr) return false;
    std::vector<Node>& list = ctx.rec->current();
    list.push_back(std::move(node));
    retain(list.back());
    list.back().ordinal = ctx.rec->shape.add(gnode_kind(list.back()), describe(list.back()), unit_name(list.back()), uses_of(list.back()), facts_of(list.back()));
    return true;
}

/** @brief The bytes of element @p index of the one-dimensional 32-bit plane @p p. */
char* element_bytes(const eg_plane_s& p, std::int64_t index) {
    const DLTensor& t = p.tensor->dl_tensor;
    const std::int64_t stride = t.strides != nullptr ? t.strides[0] : 1;
    return static_cast<char*>(t.data) + t.byte_offset + index * stride * 4;
}

/** @brief Element @p index of the one-dimensional 32-bit plane @p p, read now. */
std::int32_t element(const eg_plane_s& p, std::int64_t index) {
    std::int32_t v;
    std::memcpy(&v, element_bytes(p, index), sizeof(v));
    return v;
}

/** @brief Write @p value into element @p index of the one-dimensional 32-bit plane @p p. */
void set_element(const eg_plane_s& p, std::int64_t index, std::uint32_t value) {
    std::memcpy(element_bytes(p, index), &value, sizeof(value));
}

/** @brief Run @p nodes in order; each conditional reads its cell now. */
void replay(Context& ctx, const std::vector<Node>& nodes, Tape* tape)
{
    for (const Node& n : nodes) run_node(ctx, n, tape);
}

/** @brief Iteration @p k of the WHILE at node @p cond starts: when it opens a window, copy the planes the body writes. */
void keep_window_start(GraphDiff& diff, int cond, int k) {
    const auto it = diff.plan.loop_of_cond.find(cond);
    if (it == diff.plan.loop_of_cond.end()) return;
    const int w = diff.plan.loops[static_cast<std::size_t>(it->second)].w;
    if (k % w != 0) return;
    LoopTape& tape = diff.loops[static_cast<std::size_t>(it->second)];
    std::vector<Bytes>& group = tape.ckpt[static_cast<std::size_t>(k / w)];
    for (std::size_t q = 0; q < tape.planes.size(); ++q) {
        const DLTensor& t = diff.planes[static_cast<std::size_t>(tape.planes[q])]->tensor->dl_tensor;
        std::memcpy(group[q].data(), static_cast<const char*>(t.data) + t.byte_offset, static_cast<std::size_t>(elements(t)) * (t.dtype.bits / 8));
    }
}

/** @brief The key of node @p n under the loops @p tape is in, then @p extra (a WHILE's own iteration) when given. */
std::vector<int> tape_key(const Tape& tape, const Node& n, int extra = -1) {
    std::vector<int> key{ n.ordinal };
    key.insert(key.end(), tape.iters.begin(), tape.iters.end());
    if (extra >= 0) key.push_back(extra);
    return key;
}

/** @brief Copy the planes leaf @p n overwrites, as they are before it, into the tape's snapshots of the leaf. */
void keep_leaf_copies(Tape& tape, const Node& n) {
    const int leaf = tape.diff->plan.leaf_of.at(tape_key(tape, n));
    if (tape.diff->plan.leaves[static_cast<std::size_t>(leaf)].loop >= 0) return;   // a windowed WHILE's copies are rebuilt by the reverse
    for (Snapshot& s : tape.diff->snapshots)
        if (s.node == static_cast<std::size_t>(leaf)) {
            const DLTensor& t = tape.diff->planes[static_cast<std::size_t>(s.plane)]->tensor->dl_tensor;
            std::memcpy(s.bytes.data(), static_cast<const char*>(t.data) + t.byte_offset, s.size);
        }
}

/** @brief Run one recorded node. */
void run_node(Context& ctx, const Node& n, Tape* tape)
{
    if (!n.enabled) return;
    if (tape != nullptr && n.kind != Node::Cond) keep_leaf_copies(*tape, n);
    switch (n.kind) {
        case Node::Launch:
            check_bound(*n.plan);
            n.plan->finished = 0;    // a replayed launch counts from zero, as eg_launch does
            fault_reset(ctx, *n.plan);
            host::run_plan(*n.plan, host::team_threads(ctx));
            fault_check(ctx, *n.plan);
            break;
        case Node::Run:
            fault_reset(ctx, *n.runner);
            run_from_start(ctx, n.runner);
            fault_check(ctx, *n.runner);
            break;
        case Node::Reduce: host::reduce_exec(n.reduce, host::team_threads(ctx)); break;
        case Node::Scan: host::scan_exec(n.scan, host::team_threads(ctx)); break;
        case Node::Compact: host::compact_exec(n.compact, host::team_threads(ctx)); break;
        case Node::Order:
            host::order_exec(n.order, host::team_threads(ctx));
            break;
        case Node::Reorder:
            host::reorder_exec(n.reorder, host::team_threads(ctx));
            break;
        case Node::Copy: host::copy_exec(*n.src, *n.dst); break;
        case Node::Fft: host::fft_exec(*n.fft, *n.src, *n.dst, host::team_threads(ctx)); break;
        case Node::Gemm: host::gemm_exec(*n.gemm, *n.src, *n.rhs, *n.dst); break;
        case Node::Host: host_node_run(ctx, n); break;
        case Node::Child: refuse_child_graph_on_host(n.child->request.name);
        case Node::Cond: {
            // int32 or uint32: equal or not, or an arm index, reads the same bits
            const auto cell = [&] { return element(*n.cell, n.cell_index); };
            const auto base = [&] { return n.baseline != nullptr ? element(*n.baseline, n.baseline_index) : 0; };
            const auto truth = [&] { return (cell() != base()) != n.negate; };
            const auto save = [&](int extra) {      // what the test sees, for the reverse
                if (tape == nullptr) return;
                TestSave& t = tape->diff->saved[static_cast<std::size_t>(tape->diff->plan.test_of.at(tape_key(*tape, n, extra)))];
                t = { true, n.cell != nullptr ? cell() : 1, base() };
            };
            if (n.cond == EG_COND_IF) {
                save(-1);
                if (truth()) replay(ctx, n.arms[0], tape);
            } else if (n.cond == EG_COND_IF_ELSE) {
                save(-1);
                replay(ctx, n.arms[truth() ? 0 : 1], tape);
            } else if (n.cond == EG_COND_WHILE) {
                if (n.brk != nullptr) set_element(*n.brk, n.brk_index, 0);
                std::int64_t i = 0;
                for (; n.max_iters == 0 || i < n.max_iters; ++i) {
                    if (n.limit != nullptr && i >= static_cast<std::uint32_t>(element(*n.limit, n.limit_index))) break;
                    save(static_cast<int>(i));
                    if (n.cell != nullptr && !truth()) break;
                    if (n.counter != nullptr) set_element(*n.counter, 0, static_cast<std::uint32_t>(i));
                    if (tape != nullptr && tape->iters.empty()) keep_window_start(*tape->diff, n.ordinal, static_cast<int>(i));
                    if (tape != nullptr) tape->iters.push_back(static_cast<int>(i));
                    replay(ctx, n.arms[0], tape);
                    if (tape != nullptr) tape->iters.pop_back();
                    if (n.brk != nullptr && element(*n.brk, n.brk_index) != 0) {
                        ++i;
                        break;
                    }
                }
                if (n.counter != nullptr) set_element(*n.counter, 0, static_cast<std::uint32_t>(i));
            } else {
                save(-1);
                const std::int32_t arm = cell();
                if (arm >= 0 && static_cast<std::size_t>(arm) < n.want) replay(ctx, n.arms[static_cast<std::size_t>(arm)], tape);
            }
            break;
        }
    }
}

eg_recording_s& recording(Context& ctx)
{
    if (ctx.rec == nullptr) refuse(EG_BAD_REQUEST, "not recording: call eg_record_begin first");
    return *ctx.rec;
}

}  // namespace

/** @brief eg_launch while recording: keep the launch (the caller has checked the plan is bound). */
bool record_launch(Context& ctx, eg_plan_s* plan)
{
    Node n;
    n.kind = Node::Launch;
    n.plan = plan;
    return record(ctx, std::move(n));
}

/** @brief eg_run while recording: keep the run. */
bool record_run(Context& ctx, eg_runner_s* runner)
{
    Node n;
    n.kind = Node::Run;
    n.runner = runner;
    return record(ctx, std::move(n));
}

/** @brief eg_reduce: check, then keep it while recording, else run it. */
void reduce(Context& ctx, const eg_reduce_desc* desc)
{
    const eg_reduce_desc d = read_input(desc, "eg_reduce_desc");
    Node n;
    n.kind = Node::Reduce;
    n.reduce = host::reduce_check(ctx, d);
    if (!record(ctx, std::move(n))) host::reduce_exec(n.reduce, host::team_threads(ctx));
}

/** @brief eg_scan: check, then keep it while recording, else run it. */
void scan(Context& ctx, const eg_scan_desc* desc)
{
    const eg_scan_desc d = read_input(desc, "eg_scan_desc");
    Node n;
    n.kind = Node::Scan;
    n.scan = host::scan_check(ctx, d);
    if (!record(ctx, std::move(n))) host::scan_exec(n.scan, host::team_threads(ctx));
}

/** @brief eg_compact: check, then keep it while recording, else run it. */
void compact(Context& ctx, const eg_compact_desc* desc)
{
    const eg_compact_desc d = read_input(desc, "eg_compact_desc");
    Node n;
    n.kind = Node::Compact;
    n.compact = host::compact_check(ctx, d);
    if (!record(ctx, std::move(n))) host::compact_exec(n.compact, host::team_threads(ctx));
}

/** @brief eg_order_by_key: check, then keep it while recording, else run it. */
void order_by_key(Context& ctx, const eg_order_desc* desc)
{
    const eg_order_desc d = read_input(desc, "eg_order_desc");
    Node n;
    n.kind  = Node::Order;
    n.order = host::order_check(ctx, d);
    if (!record(ctx, std::move(n)))
        host::order_exec(n.order, host::team_threads(ctx));
}

/** @brief eg_reorder: check, then keep it while recording, else run it. */
void reorder(Context& ctx, const eg_reorder_desc* desc)
{
    const eg_reorder_desc d = read_input(desc, "eg_reorder_desc");
    Node n;
    n.kind    = Node::Reorder;
    n.reorder = host::reorder_check(ctx, d);
    if (!record(ctx, std::move(n)))
        host::reorder_exec(n.reorder, host::team_threads(ctx));
}

/** @brief eg_copy: check, then keep it while recording, else run it. */
void copy(Context& ctx, eg_plane_s* src, eg_plane_s* dst)
{
    host::copy_check(ctx, src, dst);
    Node n;
    n.kind = Node::Copy;
    n.src = src;
    n.dst = dst;
    if (!record(ctx, std::move(n))) host::copy_exec(*src, *dst);
}

/** @brief eg_fft_run while recording: keep the checked run. */
bool record_fft(Context& ctx, eg_fft_s* plan, eg_plane_s* in, eg_plane_s* out)
{
    Node n;
    n.kind = Node::Fft;
    n.fft = plan;
    n.src = in;
    n.dst = out;
    return record(ctx, std::move(n));
}

/** @brief eg_gemm_run while recording: keep the checked run. */
bool record_gemm(
    Context& ctx, eg_gemm_s* gemm, eg_plane_s* a, eg_plane_s* b, eg_plane_s* c)
{
    Node n;
    n.kind = Node::Gemm;
    n.gemm = gemm;
    n.src = a;
    n.rhs = b;
    n.dst = c;
    return record(ctx, std::move(n));
}

/** @brief eg_host_call: check, then keep it while recording, else run it. */
void host_call(Context& ctx, eg_host_node_s* node, std::int32_t n_planes,
    eg_plane_s* const* planes, const std::uint32_t* access)
{
    Node n = host_node_check(ctx, node, n_planes, planes, access);
    if (record(ctx, std::move(n))) return;
    if (ctx.dev.ordinal >= 0) device_refuse_in_capture(ctx, "eg_host_call");    // it waits for the stream, and its function may queue there
    host_node_run(ctx, n);
}

void node_hold(const Node& n) { retain(n); }

void node_drop(Context& ctx, const Node& n)
{
    release(ctx, std::vector<Node>{ n });
}

void record_begin(Context& ctx)
{
    if (ctx.rec != nullptr) refuse(EG_BAD_REQUEST, "eg_record_begin: already recording");
    ctx.rec = new eg_recording_s;
}

/** @brief Refuse a uint32 plane ``what`` that is not one-dimensional, whose element @p index is out of range, or (@p one_cell) that is longer than one element. */
static void check_control_plane(Context& ctx, eg_plane_s* plane,
    std::int64_t index, bool one_cell, const std::string& what)
{
    check_handle(ctx.planes, plane, what.c_str());
    const DLTensor& t = plane->tensor->dl_tensor;
    if (t.dtype.code != kDLUInt || t.dtype.bits != 32 || t.dtype.lanes != 1 || t.ndim != 1)
        refuse(EG_BAD_REQUEST, what + ": a one-dimensional uint32 plane is expected");
    if (one_cell && t.shape[0] != 1) refuse(EG_BAD_REQUEST, what + ": a one-cell plane is expected, not " + std::to_string(t.shape[0]) + " elements");
    if (index < 0 || index >= t.shape[0])
        refuse(EG_BAD_REQUEST, what + "_index " + std::to_string(index) + " is outside the plane's " + std::to_string(t.shape[0]) + " element(s)");
}

void check_loop_control(Context& ctx, const eg_cond_desc& d)
{
    if (d.kind != EG_COND_WHILE) {
        if (d.counter != nullptr) refuse(EG_BAD_REQUEST, "eg_cond_desc.counter is for WHILE only: pass NULL");
        if (d.limit != nullptr) refuse(EG_BAD_REQUEST, "eg_cond_desc.limit is for WHILE only: pass NULL");
        if (d.brk != nullptr) refuse(EG_BAD_REQUEST, "eg_cond_desc.brk is for WHILE only: pass NULL");
        return;
    }
    if (d.cell == nullptr && d.limit == nullptr && d.brk == nullptr)
        refuse(EG_BAD_REQUEST, "eg_record_cond_begin: a loop needs a cell, a limit or a brk to stop");
    if (d.cell == nullptr && d.baseline != nullptr) refuse(EG_BAD_REQUEST, "eg_cond_desc.baseline: needs a cell to compare with");
    if (d.cell == nullptr && (d.flags & EG_COND_NEGATE) != 0) refuse(EG_BAD_REQUEST, "eg_cond_desc.flags: EG_COND_NEGATE needs a cell to invert");
    if (d.counter != nullptr) check_control_plane(ctx, d.counter, 0, true, "eg_cond_desc.counter");
    if (d.limit != nullptr) check_control_plane(ctx, d.limit, d.limit_index, false, "eg_cond_desc.limit");
    if (d.brk != nullptr) check_control_plane(ctx, d.brk, d.brk_index, false, "eg_cond_desc.brk");
}

void record_cond_begin(Context& ctx, const eg_cond_desc* desc)
{
    eg_recording_s& rec = recording(ctx);
    const eg_cond_desc d = read_input(desc, "eg_cond_desc");
    if ((d.flags & ~EG_COND_NEGATE) != 0)
        refuse(EG_BAD_REQUEST, "eg_cond_desc.flags: unknown bits " + std::to_string(d.flags & ~EG_COND_NEGATE));
    std::size_t want = 1;
    switch (d.kind) {
        case EG_COND_IF:
        case EG_COND_WHILE:
            break;
        case EG_COND_IF_ELSE: want = 2; break;
        case EG_COND_SWITCH:
            if (d.n_arms < 1) refuse(EG_BAD_REQUEST, "eg_cond_desc.n_arms " + std::to_string(d.n_arms) + " < 1");
            want = static_cast<std::size_t>(d.n_arms);
            break;
        default: refuse(EG_BAD_REQUEST, "unknown conditional kind " + std::to_string(d.kind));
    }
    if (d.kind != EG_COND_SWITCH && d.n_arms != 0)
        refuse(EG_BAD_REQUEST, "eg_cond_desc.n_arms is for SWITCH only: pass 0");
    if (d.kind == EG_COND_SWITCH && (d.flags & EG_COND_NEGATE) != 0)
        refuse(EG_BAD_REQUEST, "eg_cond_desc.flags: EG_COND_NEGATE is not for SWITCH, whose cell is an arm index");
    if (d.max_iters < 0 || (d.kind != EG_COND_WHILE && d.max_iters != 0))
        refuse(EG_BAD_REQUEST, "eg_cond_desc.max_iters " + std::to_string(d.max_iters) + ": WHILE only, 0 or more");
    if (d.kind == EG_COND_SWITCH && d.baseline != nullptr)
        refuse(EG_BAD_REQUEST, "eg_cond_desc.baseline: not for SWITCH, whose cell is an arm index");
    check_loop_control(ctx, d);
    const auto check_element = [](const DLTensor& plane, std::int64_t index, const char* what) {
        if (index < 0 || index >= plane.shape[0])
            refuse(EG_BAD_REQUEST, std::string(what) + "_index " + std::to_string(index) + " is outside the plane's " + std::to_string(plane.shape[0]) + " element(s)");
    };
    if (d.cell != nullptr || d.kind != EG_COND_WHILE) {     // a WHILE may be stopped by its limit or break alone
        check_handle(ctx.planes, d.cell, "eg_cond_desc.cell");
        const DLTensor& t = d.cell->tensor->dl_tensor;
        if ((t.dtype.code != kDLInt && t.dtype.code != kDLUInt) || t.dtype.bits != 32 || t.dtype.lanes != 1 || t.ndim != 1)
            refuse(EG_BAD_REQUEST, "eg_cond_desc.cell: a one-dimensional int32 or uint32 plane is expected");
        check_element(t, d.cell_index, "eg_cond_desc.cell");
        if (d.baseline != nullptr) {
            check_handle(ctx.planes, d.baseline, "eg_cond_desc.baseline");
            const DLTensor& b = d.baseline->tensor->dl_tensor;
            if (b.dtype.code != t.dtype.code || b.dtype.bits != 32 || b.dtype.lanes != 1 || b.ndim != 1)
                refuse(EG_BAD_REQUEST, "eg_cond_desc.baseline: a one-dimensional plane of the dtype of the cell is expected");
            check_element(b, d.baseline_index, "eg_cond_desc.baseline");
        }
    }
    Node n;
    n.kind = Node::Cond;
    n.cond = d.kind;
    n.cell = d.cell;
    n.cell_index = d.cell_index;
    n.baseline = d.baseline;
    n.baseline_index = d.baseline_index;
    n.want = want;
    n.negate = (d.flags & EG_COND_NEGATE) != 0;
    n.max_iters = d.max_iters;
    n.counter = d.counter;
    n.limit = d.limit;
    n.limit_index = d.limit_index;
    n.brk = d.brk;
    n.brk_index = d.brk_index;
    n.arms.emplace_back();                      // the first arm is being recorded
    record(ctx, std::move(n));
    Node* test = &rec.current().back();
    rec.shape.cond_begin(d.kind, want);
    rec.conds.push_back(test);
}

void record_cond_arm(Context& ctx)
{
    eg_recording_s& rec = recording(ctx);
    rec.shape.cond_arm();
    rec.conds.back()->arms.emplace_back();
}

void record_cond_end(Context& ctx)
{
    eg_recording_s& rec = recording(ctx);
    rec.shape.cond_end();
    rec.conds.pop_back();
}

void record_fork_begin(Context& ctx)
{
    recording(ctx).shape.fork_begin();
}

void record_fork_branch(Context& ctx)
{
    recording(ctx).shape.fork_branch();
}

void record_fork_end(Context& ctx)
{
    eg_recording_s& rec = recording(ctx);
    const std::string race = rec.shape.fork_end();
    if (!race.empty()) refuse(EG_BAD_REQUEST, race);    // the fork stays open, as before the call
}

void record_abort(Context& ctx)
{
    release(ctx, recording(ctx).top);
    delete ctx.rec;
    ctx.rec = nullptr;
}

void record_wait(Context& ctx, std::int32_t n_planes, eg_plane_s* const* planes)
{
    eg_recording_s& rec = recording(ctx);
    if (n_planes < 1 || planes == nullptr) refuse(EG_BAD_REQUEST, "eg_record_wait: n_planes " + std::to_string(n_planes) + " without planes");
    for (std::int32_t k = 0; k < n_planes; ++k) check_handle(ctx.planes, planes[k], ("eg_record_wait: planes[" + std::to_string(k) + "]").c_str());
    rec.shape.wait(std::vector<eg_plane_s*>(planes, planes + n_planes));
}

void record_end(Context& ctx, const eg_record_end_desc* desc, eg_graph** out)
{
    if (out == nullptr) refuse(EG_BAD_REQUEST, "eg_record_end: out is NULL");
    *out = nullptr;
    eg_recording_s& rec = recording(ctx);
    if (rec.shape.open()) refuse(EG_BAD_REQUEST, "eg_record_end: a conditional or fork is still open");
    std::unique_ptr<GraphDiff> diff;
    if (desc != nullptr) {
        const eg_record_end_desc d = read_input(desc, "eg_record_end_desc");
        if ((d.flags & ~EG_RECORD_DIFF) != 0) refuse(EG_BAD_REQUEST, "eg_record_end_desc.flags: unknown bits " + std::to_string(d.flags & ~EG_RECORD_DIFF));
        if ((d.flags & EG_RECORD_DIFF) != 0) {      // a refusal leaves the recording open
            std::vector<eg_plan_s*> launches;       // by launch ordinal: the tree's launches in recording order
            std::vector<const Node*> others;        // the copies, reduces, transforms and products, in recording order
            const std::function<void(const std::vector<Node>&)> collect = [&](const std::vector<Node>& nodes) {
                for (const Node& n : nodes) {
                    if (n.kind == Node::Launch) launches.push_back(n.plan);
                    else if (n.kind != Node::Cond) others.push_back(&n);
                    for (const std::vector<Node>& arm : n.arms) collect(arm);
                }
            };
            collect(rec.top);
            diff = diff_plan(ctx, launches, others, rec.shape.reverse_plan(), d);
            try {
                diff_allocate(ctx, *diff);
            } catch (...) {
                diff_free(ctx, *diff);
                throw;
            }
        }
        else if (d.n_vjps != 0) refuse(EG_BAD_REQUEST, "eg_record_end_desc.n_vjps: vjps without EG_RECORD_DIFF");
        else if (d.n_constants != 0)
            refuse(EG_BAD_REQUEST,
                "eg_record_end_desc.n_constants: constants without "
                "EG_RECORD_DIFF");
    }
    auto graph = std::make_unique<eg_graph_s>();
    graph->nodes = std::move(rec.top);
    graph->shape = std::move(rec.shape);
    graph->diff = std::move(diff);
    ctx.graphs.insert(graph.get());
    delete ctx.rec;
    ctx.rec = nullptr;
    *out = graph.release();
}

void graph_launch(Context& ctx, eg_graph_s* graph)
{
    check_handle(ctx.graphs, graph, "graph");
    const Replay replaying;
    if (graph->diff == nullptr) {
        replay(ctx, graph->nodes);
        return;
    }
    GraphDiff& diff = *graph->diff;
    diff_check_launch(diff);
    diff.launched = false;
    for (TestSave& t : diff.saved) t = TestSave();
    Tape tape{ &diff, {} };
    replay(ctx, graph->nodes, &tape);
    diff_launched(diff);
}

namespace {

/** @brief The recorded node of ordinal @p ordinal, searched through the arms; null for a node that only gives structure. */
Node* find_node(std::vector<Node>& nodes, int ordinal) {
    for (Node& n : nodes) {
        if (n.ordinal == ordinal) return &n;
        for (std::vector<Node>& arm : n.arms)
            if (Node* inner = find_node(arm, ordinal)) return inner;
    }
    return nullptr;
}

}  // namespace

void graph_node_switch(Context& ctx, eg_graph_s* graph, std::int32_t node,
    NodeSwitch op, std::int32_t* value)
{
    check_handle(ctx.graphs, graph, "graph");
    if (value == nullptr) refuse(EG_BAD_REQUEST, "eg_graph_node: the value pointer is NULL");
    if (node < 0 || node >= graph->shape.size())
        refuse(EG_BAD_REQUEST, "graph node " + std::to_string(node) + " is outside the graph's 0 .. " + std::to_string(graph->shape.size() - 1));
    Node* n = find_node(graph->nodes, node);
    eg_status status = EG_BAD_REQUEST;
    std::string why;
    if (n == nullptr) why = "only gives structure (a fork, branch, join, wait or arm): switch the calls inside it";
    else if (n->kind == Node::Cond) why = "is a conditional's test: switch the calls of its arms";
    else if (graph->diff != nullptr) {
        status = EG_NOT_WRITTEN;
        why = "belongs to a graph ended with EG_RECORD_DIFF, which replays what it recorded for its reverse: record a plain graph to switch nodes";
    }
    if (op == NodeSwitch::Toggleable) {
        *value = why.empty() ? 1 : 0;
        return;
    }
    if (!why.empty()) refuse(status, "eg_graph_node_enable: graph node " + std::to_string(node) + " " + why);
    if (op == NodeSwitch::Enabled) *value = n->enabled ? 1 : 0;
    else n->enabled = *value != 0;
}

namespace {

/** @brief What a host table runs: its launches as plain data, and what the
 * range rule decided when it was made. */
struct TableBody {
    std::vector<exec::HostBranch>
        stage; // one branch of every launch in
               // recording order: a barrier after each
    std::vector<std::pair<const eg_plan_s*, std::uint64_t>>
        bound; // each plan and its count of binds when the table was made
    std::int64_t n_samples
        = 0; // the one sample count every partition of every node counts
    bool range_ok = false; // decided once when the table is made
                           // (range_rule): a range may run on its own

    bool stale() const
    {
        for (const auto& [plan, binds] : bound)
            if (plan->binds != binds)
                return true;
        return false;
    }
    /** @brief Whether [@p base, @p base + @p count) is whole granules inside
     * the samples; no sum is formed, so no signed overflow at the largest
     * counts. */
    bool range_fits(long long base, long long count) const
    {
        const long long granule = exec::detail::LANE_PACKET;
        if (base < 0 || count < 0 || base > n_samples
            || count > n_samples - base || base % granule != 0)
            return false;
        return count % granule == 0 || count == n_samples - base;
    }
};

/** @brief The launches of a host graph as plain data, for another runtime to
 * run from its own threads (``eagle_host_table``). A stale table keeps only
 * this head once a newer table of its graph is made: a caller may still hold
 * its pointer, and it answers STALE while the graph lives. */
struct GraphTable {
    eagle_host_table head{ &GraphTable::run, &GraphTable::run_range,
        &GraphTable::range_granule }; // first member: the handle is the
                                      // table's address
    TableGate* gate = nullptr; // the context's: keeps eg_bind and eg_clear off
                               // the plans while a run is inside (the graph,
                               // and so the context, outlives the table)
    std::unique_ptr<TableBody> body; // null once stale and freed: the dead
                                     // mark; set and cleared only while the
                                     // gate is closed with no run inside

    /** @brief The body of a table that may run, read after entering the gate (a
     * rebinding cannot start now, and one that finished has moved a count):
     * null when the table is dead or stale. */
    const TableBody* live() const
    {
        const TableBody* b = body.get();
        return b != nullptr && !b->stale() ? b : nullptr;
    }
    /** @brief Run the samples [@p base, @p base + @p count) on the calling
     * thread; refused when the table's rule does not admit a range
     * (EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL) or the range does not fit
     * (EAGLE_HOST_TABLE_BAD_RANGE). */
    static int run_range(
        const eagle_host_table* table, long long base, long long count) noexcept
    {
        const auto* self = reinterpret_cast<const GraphTable*>(table);
        if (!self->gate->enter())
            return EAGLE_HOST_TABLE_STALE;
        const TableBody* b = self->live();
        int status;
        if (b == nullptr)
            status = EAGLE_HOST_TABLE_STALE;
        else if (!b->range_ok)
            status = EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL;
        else if (!b->range_fits(base, count))
            status = EAGLE_HOST_TABLE_BAD_RANGE;
        else if (count == 0)
            status = EAGLE_HOST_TABLE_OK;
        else {
            try {
                exec::runHostStageRange(b->stage, base, count);
                status = EAGLE_HOST_TABLE_OK;
            } catch (const exec::HostStackRefused&) {
                status = EAGLE_HOST_TABLE_THREAD_STACK;
            } catch (const exec::HostScratchShort&) {
                status = EAGLE_HOST_TABLE_NO_SCRATCH;
            } catch (...) {
                status = EAGLE_HOST_TABLE_FAILED;
            }
        }
        self->gate->leave();
        return status;
    }
    /** @brief The granule a range aligns to, in samples: the pool's packet, the same for every table. */
    static long long range_granule(const eagle_host_table*) noexcept { return exec::detail::LANE_PACKET; }
    static int run(const eagle_host_table* table) noexcept {
        const auto* self = reinterpret_cast<const GraphTable*>(table);
        if (!self->gate->enter())
            return EAGLE_HOST_TABLE_STALE;
        int status = EAGLE_HOST_TABLE_STALE;
        if (const TableBody* b = self->live()) {
            try {
                exec::runHostStageShared(b->stage);
                status = EAGLE_HOST_TABLE_OK;
            } catch (const exec::HostStackRefused&) {
                status = EAGLE_HOST_TABLE_THREAD_STACK;
            } catch (const exec::HostScratchShort&) {
                status = EAGLE_HOST_TABLE_NO_SCRATCH;
            } catch (...) {
                status = EAGLE_HOST_TABLE_FAILED;
            }
        }
        self->gate->leave();
        return status;
    }
};

/** @brief One plane a launch of a table binds, as the range rule reads it. */
struct BoundPlane {
    const DLTensor* tensor;
    bool written;    // the unit writes it (MUTABLE, OUT, PLANE_OUT, TERMINATED)
    bool per_sample; // read or written only at the launch's own sample rows:
                     // MUTABLE, PLANE_IN, PLANE_OUT, OUT with no flag
};

/** @brief Whether slot @p s reads or writes only the rows of the samples it
 * runs. A LOOKUP or WIDE_IN slot is read at a computed index, and a SHARED,
 * PARAM_PLANE, GATHER or ZEROED slot is read or written at rows that are not
 * the sample's. */
bool per_sample_slot(const SlotFacts& s)
{
    const bool own_rows = s.role == EG_ROLE_MUTABLE
        || s.role == EG_ROLE_PLANE_IN || s.role == EG_ROLE_PLANE_OUT
        || s.role == EG_ROLE_OUT;
    return own_rows && !s.shared && !s.param_plane && !s.gathered && !s.zeroed;
}

/** @brief Whether the bound planes of @p a and @p b, both bound in a table, can
 * make two disjoint ranges race: they share memory, one is written, and they
 * are not one view (base, shape and element; every bound plane is compact) read
 * and written only at each sample's own rows. A written plane under a
 * computed-index or flagged slot is never per sample, so it always races. */
bool planes_race(const BoundPlane& a, const BoundPlane& b)
{
    if (!(a.written || b.written) || !host::overlaps(*a.tensor, *b.tensor))
        return false;
    if (!a.per_sample || !b.per_sample)
        return true;
    const DLTensor &ta = *a.tensor, &tb = *b.tensor;
    if (ta.data != tb.data || ta.byte_offset != tb.byte_offset
        || ta.dtype.bits != tb.dtype.bits || ta.dtype.lanes != tb.dtype.lanes
        || ta.ndim != tb.ndim)
        return true;
    return !std::equal(ta.shape, ta.shape + ta.ndim, tb.shape);
}

/** @brief Whether the launches @p plans of a table may run a sample range on
 * each caller's thread: no unit writes other samples' rows (CROSS_SAMPLE_WRITE)
 * or accumulates (a ZEROED slot), no two bound planes race (planes_race), and
 * every partition counts the one sample count @p n_samples. The unit's access
 * class only refuses: it never admits a plane. */
bool range_rule(
    const std::vector<const eg_plan_s*>& plans, std::int64_t& n_samples)
{
    std::vector<BoundPlane> planes;
    bool counted = false;
    for (const eg_plan_s* plan : plans) {
        const eg_unit_s& u = *plan->unit;
        if (u.access == EG_ACCESS_CROSS_SAMPLE_WRITE)
            return false;
        for (std::size_t s = 0; s < u.slots.size(); ++s) {
            const SlotFacts& slot = u.slots[s];
            if (slot.zeroed)
                return false;
            const eg_plane_s* plane = plan->bindings[s].plane;
            const int access        = slot_access(u, s);
            if (plane != nullptr && access >= 0)
                planes.push_back({ &plane->tensor->dl_tensor, access >= 1,
                    per_sample_slot(slot) });
        }
        for (const exec::Partition& part : plan->parts) {
            if (counted && part.nSamples != n_samples)
                return false;
            n_samples = part.nSamples;
            counted   = true;
        }
    }
    for (std::size_t i = 0; i < planes.size(); ++i)
        for (std::size_t j = i + 1; j < planes.size(); ++j)
            if (planes_race(planes[i], planes[j]))
                return false;
    return true;
}

/** @brief Why @p plan is not a launch a table can run (empty: it is): the table runs the unit's host entry over the plan's partitions, nothing
 *  of what a launch adds around it (counters, folds, scratch, a live count). */
std::string table_refusal(const eg_plan_s& plan) {
    const eg_unit_s& u = *plan.unit;
    if (plan.structure != EG_STRUCTURE_HOST_TEAM) return "its plan is not HOST_TEAM (a table shares tiles across the caller's threads)";
    if (!u.stages.empty()) return "its unit is split into stages";
    if (u.seg.present) return "its unit is segmented";
    if (u.group_record.present) return "its unit has groups";
    if (!u.dispatches.empty()) return "its unit dispatches by class";
    if (!u.cells.empty() || !u.companions.empty()) return "its unit folds cells";
    if (plan.fault != nullptr) return "its unit is checked";
    if (set_count_slot(plan) >= 0) return "its plan reads a live count";
    if (u.host_entry == nullptr) return "its unit has no host entry";
    return "";
}

/** @brief Free the body of every stale table of @p graph that still has one,
 * keeping its head: the gate is closed the way a rebinding closes it, so no run
 * is inside any table while the bodies go. A table is only ever made when the
 * newest one is stale, so every table of the graph is stale here. */
void free_stale_bodies(Context& ctx, eg_graph_s& graph)
{
    const auto holds_body = [](const std::shared_ptr<void>& t) {
        return static_cast<const GraphTable*>(t.get())->body != nullptr;
    };
    if (std::none_of(graph.tables.begin(), graph.tables.end(), holds_body))
        return;
    const TableRebinding closed(ctx.table_gate);
    for (const std::shared_ptr<void>& t : graph.tables)
        static_cast<GraphTable*>(t.get())->body.reset();
}

}  // namespace

void graph_host_table(Context& ctx, eg_graph_s* graph, const void** out)
{
    check_handle(ctx.graphs, graph, "graph");
    if (out == nullptr) refuse(EG_BAD_REQUEST, "eg_graph_host_table: the table pointer is NULL");
    if (graph->diff != nullptr)
        refuse(EG_NOT_WRITTEN, "eg_graph_host_table: the graph was ended with EG_RECORD_DIFF, which replays what it recorded for its reverse");
    if (!graph->tables.empty()) {
        const auto* newest
            = static_cast<const GraphTable*>(graph->tables.back().get());
        if (newest->body != nullptr && !newest->body->stale()) {
            *out = &newest->head;
            return;
        }
    }
    auto table = std::make_shared<GraphTable>();
    table->gate = &ctx.table_gate;
    table->body     = std::make_unique<TableBody>();
    TableBody& body = *table->body;
    exec::HostBranch branch;
    std::vector<const eg_plan_s*> plans;
    for (std::size_t i = 0; i < graph->nodes.size(); ++i) {
        const Node& n = graph->nodes[i];
        const std::string why = n.kind == Node::Launch ? table_refusal(*n.plan) : "it is not a launch of a plan";
        if (!why.empty()) refuse(EG_NOT_WRITTEN, "eg_graph_host_table: node " + std::to_string(i) + " (" + describe(n) + ") cannot be in a table: " + why +
                                 "; a table holds the launches of HOST_TEAM plans of plain units");
        branch.push_back({ n.plan->unit->host_entry, n.plan->params,
            n.plan->parts, n.plan->unit->host_scratch_bytes,
            n.plan->unit->host_stack_bytes });
        body.bound.emplace_back(n.plan, n.plan->binds);
        plans.push_back(n.plan);
    }
    body.stage.push_back(std::move(branch));
    body.range_ok = range_rule(plans, body.n_samples);
    free_stale_bodies(ctx, *graph);
    graph->tables.push_back(table);
    *out = &table->head;
}

const GraphShape& graph_shape(Context& ctx, const eg_graph_s* graph)
{
    check_handle(ctx.graphs, const_cast<eg_graph_s*>(graph), "graph");
    return graph->shape;
}

void graph_describe(
    Context& ctx, const eg_graph_s* graph, eg_graph_description* out)
{
    if (out == nullptr) refuse(EG_BAD_REQUEST, "eg_graph_describe: out is NULL");
    check_struct_size<eg_graph_description>(
        out->struct_size, "eg_graph_description");
    eg_graph_description d;
    if (graph == nullptr) { // the recording in progress: the calls so far, with
                            // no schedule
        if (ctx.rec == nullptr)
            refuse(EG_BAD_REQUEST,
                "eg_graph_describe: graph is NULL and no recording is open; "
                "pass a graph, or call it between eg_record_begin and "
                "eg_record_end");
        ctx.rec->shape.describe(ctx.rec->described, EG_DESCRIBE_RECORDING, d);
    } else {
        check_handle(ctx.graphs, const_cast<eg_graph_s*>(graph), "graph");
        if (graph->described == nullptr)
            graph->described = std::make_unique<DescribeStore>();
        graph->shape.describe(
            *graph->described, graph->diff != nullptr ? EG_RECORD_DIFF : 0, d);
    }
    write_output(out, d, "eg_graph_description");
}

void graph_free(Context& ctx, eg_graph_s* graph)
{
    check_member(ctx.graphs, graph, "graph");
    if (!graph->caller_ref) refuse(EG_BAD_REQUEST, "graph: already freed by the caller");
    graph->caller_ref = false;
    graph_release(ctx, graph);
}

void graph_retain(eg_graph_s* graph) { ++graph->refs; }

void graph_release(Context& ctx, eg_graph_s* graph)
{
    if (--graph->refs > 0) return;
    ctx.graphs.erase(graph);
    release(ctx, graph->nodes);
    if (graph->diff != nullptr) diff_free(ctx, *graph->diff);
    delete graph;
}

/** @brief Delete the open recording and every graph without releasing their references
 *  (the context frees every plan, runner and plane itself right after). */
void record_drop_all(Context& ctx)
{
    delete ctx.rec;
    ctx.rec = nullptr;
    for (eg_graph_s* g : ctx.graphs) delete g;
    ctx.graphs.clear();
}


namespace {

/** @brief Whether a node of @p nodes, or of the arms inside them, touches plane
 * @p p. */
bool touched_by(const std::vector<Node>& nodes, const eg_plane_s* p)
{
    for (const Node& n : nodes) {
        for (const PlaneUse& use : uses_of(n))
            if (use.plane == p)
                return true;
        for (const std::vector<Node>& arm : n.arms)
            if (touched_by(arm, p))
                return true;
    }
    return false;
}

bool is_float(const eg_plane_s& p)
{
    return p.tensor->dl_tensor.dtype.code == kDLFloat;
}

bool same_layout(const DLTensor& a, const DLTensor& b)
{
    return std::equal(a.shape, a.shape + a.ndim, b.shape, b.shape + b.ndim);
}

const char* role_word(std::uint32_t role)
{
    return role == EG_CHILD_VALUE    ? "EG_CHILD_VALUE"
        : role == EG_CHILD_COTANGENT ? "EG_CHILD_COTANGENT"
                                     : "EG_CHILD_GRADIENT";
}

/** @brief The planes the node declares: each a live contiguous handle of the
 * context, declared once, with a known access, and writable where declared
 * written. */
void check_child_planes(Context& ctx, const ChildGraph& c)
{
    for (std::size_t i = 0; i < c.planes.size(); ++i) {
        const std::string at
            = "eg_record_child_graph: planes[" + std::to_string(i) + "]";
        check_handle(ctx.planes, c.planes[i], at);
        if (c.access[i] < EG_ACCESS_READ
            || c.access[i] > (EG_ACCESS_READ | EG_ACCESS_WRITE))
            refuse(EG_BAD_REQUEST,
                at + ": access " + std::to_string(c.access[i])
                    + " is not EG_ACCESS_READ (1), EG_ACCESS_WRITE (2) or both "
                      "(3)");
        if (!compact(c.planes[i]->tensor->dl_tensor))
            refuse(EG_BAD_REQUEST,
                at
                    + ": the array must be contiguous (a host step refuses a "
                      "strided array; pass a contiguous copy)");
        host::check_access(
            *c.planes[i], (c.access[i] & EG_ACCESS_WRITE) != 0, at.c_str());
        for (std::size_t k = 0; k < i; ++k)
            if (c.planes[k] == c.planes[i])
                refuse(EG_BAD_REQUEST,
                    at + " is declared twice (with planes[" + std::to_string(k)
                        + "])");
    }
}

/** @brief What role @p role asks of the forward plane it serves: read for VALUE
 * and GRADIENT, written for COTANGENT, float for the last two. */
void check_role_fits(const ChildGraph& c, std::size_t k, const std::string& at)
{
    const std::uint32_t role = c.vjp_role[k];
    const std::string of     = "planes[" + std::to_string(c.vjp_of[k]) + "]";
    const eg_plane_s& plane  = *c.planes[static_cast<std::size_t>(c.vjp_of[k])];
    const std::uint32_t used = c.access[static_cast<std::size_t>(c.vjp_of[k])];
    const bool needs_write   = role == EG_CHILD_COTANGENT;
    if ((used & (needs_write ? EG_ACCESS_WRITE : EG_ACCESS_READ)) == 0)
        refuse(EG_BAD_REQUEST,
            at + ": " + role_word(role) + " serves " + of
                + ", which the graph does not "
                + (needs_write ? "write" : "read"));
    if (role != EG_CHILD_VALUE && !is_float(plane))
        refuse(EG_BAD_REQUEST,
            at + ": " + role_word(role) + " serves " + of
                + ", which is not a float plane");
}

/** @brief Reverse buffer @p k: a live contiguous handle with a known role,
 * serving a declared plane it fits, and no other plane the recording holds. */
void check_vjp_plane(Context& ctx, const ChildGraph& c, std::size_t k)
{
    const std::string at
        = "child graph '" + c.name + "' vjp_planes[" + std::to_string(k) + "]";
    const eg_plane_s* buffer = c.vjp_planes[k];
    check_handle(ctx.planes, buffer, at);
    if (!compact(buffer->tensor->dl_tensor))
        refuse(EG_BAD_REQUEST,
            at + ": the array must be contiguous (pass a contiguous copy)");
    const std::uint32_t role = c.vjp_role[k];
    if (role < EG_CHILD_VALUE || role > EG_CHILD_GRADIENT)
        refuse(EG_BAD_REQUEST,
            at + ": role " + std::to_string(role)
                + " is not EG_CHILD_VALUE (1), EG_CHILD_COTANGENT (2) or "
                  "EG_CHILD_GRADIENT (3)");
    const std::int32_t of = c.vjp_of[k];
    if (of < 0 || static_cast<std::size_t>(of) >= c.planes.size())
        refuse(EG_BAD_REQUEST,
            at + ": vjp_of " + std::to_string(of) + " is outside the "
                + std::to_string(c.planes.size()) + " declared planes");
    check_role_fits(c, k, at);
    for (std::size_t m = 0; m < k; ++m)
        if (c.vjp_of[m] == of && c.vjp_role[m] == role)
            refuse(EG_BAD_REQUEST,
                at + ": " + role_word(role) + " of planes[" + std::to_string(of)
                    + "] is already served by vjp_planes[" + std::to_string(m)
                    + "]");
    const eg_plane_s& forward = *c.planes[static_cast<std::size_t>(of)];
    const DLTensor& want      = forward.tensor->dl_tensor;
    const std::string serves  = "planes[" + std::to_string(of) + "]'s";
    if (buffer->tensor->dl_tensor.dtype.code != want.dtype.code
        || buffer->tensor->dl_tensor.dtype.bits != want.dtype.bits
        || buffer->tensor->dl_tensor.dtype.lanes != want.dtype.lanes)
        refuse(
            EG_BAD_REQUEST, at + ": the buffer's dtype differs from " + serves);
    if (!same_layout(buffer->tensor->dl_tensor, want))
        refuse(
            EG_BAD_REQUEST, at + ": the buffer's shape differs from " + serves);
    for (std::size_t j = 0; j < c.planes.size(); ++j) {
        const bool own_read_only = role == EG_CHILD_VALUE
            && static_cast<std::int32_t>(j) == of
            && c.access[j] == EG_ACCESS_READ;
        if (c.planes[j] == buffer && !own_read_only)
            refuse(EG_BAD_REQUEST,
                at + ": the buffer is declared plane planes["
                    + std::to_string(j)
                    + "]; capture the reverse over a buffer of its own");
    }
    if (ctx.rec != nullptr && touched_by(ctx.rec->top, buffer))
        refuse(EG_BAD_REQUEST,
            at
                + ": the buffer is a plane of another node of the recording; "
                  "capture the reverse over a buffer of its own");
}

/** @brief The request @p d, copied and checked as far as no driver is needed.
 */
ChildGraph check_child_graph(Context& ctx, const eg_child_graph_desc& d)
{
    if (d.name == nullptr || d.name[0] == '\0')
        refuse(EG_BAD_REQUEST, "eg_child_graph_desc.name: required, not empty");
    ChildGraph c;
    c.name               = d.name;
    c.flags              = d.flags;
    c.graph              = d.graph;
    c.vjp                = d.vjp;
    const std::string at = "child graph '" + c.name + "'";
    const std::uint32_t known = EG_CHILD_NOT_BITWISE | EG_CHILD_CONSTANT;
    if ((d.flags & ~known) != 0)
        refuse(EG_BAD_REQUEST,
            at + ": eg_child_graph_desc.flags: unknown bits "
                + std::to_string(d.flags & ~known));
    if ((d.flags & EG_CHILD_CONSTANT) != 0 && d.vjp != 0)
        refuse(EG_BAD_REQUEST,
            at
                + ": EG_CHILD_CONSTANT with a vjp; a child graph has a reverse "
                  "or is held constant");
    if (d.graph == 0)
        refuse(EG_BAD_REQUEST, at + ": the graph handle is 0");
    if (d.n_planes < 1)
        refuse(EG_BAD_REQUEST,
            at + ": declare at least one plane it reads or writes");
    if (d.planes == nullptr || d.access == nullptr)
        refuse(EG_BAD_REQUEST,
            at + ": n_planes " + std::to_string(d.n_planes)
                + " without planes and access");
    c.planes.assign(d.planes, d.planes + d.n_planes);
    c.access.assign(d.access, d.access + d.n_planes);
    check_child_planes(ctx, c);
    if (d.n_vjp_planes < 0)
        refuse(EG_BAD_REQUEST,
            at + ": n_vjp_planes " + std::to_string(d.n_vjp_planes)
                + " is below 0");
    if (d.n_vjp_planes > 0 && d.vjp == 0)
        refuse(EG_BAD_REQUEST,
            at + ": n_vjp_planes " + std::to_string(d.n_vjp_planes)
                + " without vjp");
    if (d.n_vjp_planes > 0
        && (d.vjp_planes == nullptr || d.vjp_of == nullptr
            || d.vjp_role == nullptr))
        refuse(EG_BAD_REQUEST,
            at + ": n_vjp_planes " + std::to_string(d.n_vjp_planes)
                + " without vjp_planes, vjp_of and vjp_role");
    if (d.n_vjp_planes > 0) {
        c.vjp_planes.assign(d.vjp_planes, d.vjp_planes + d.n_vjp_planes);
        c.vjp_of.assign(d.vjp_of, d.vjp_of + d.n_vjp_planes);
        c.vjp_role.assign(d.vjp_role, d.vjp_role + d.n_vjp_planes);
    }
    for (std::size_t k = 0; k < c.vjp_planes.size(); ++k)
        check_vjp_plane(ctx, c, k);
    return c;
}

} // namespace

void refuse_child_graph_on_host(const std::string& name)
{
    refuse(EG_NOT_WRITTEN,
        "child graph '" + name
            + "': a host context records no driver graph; a graph another "
              "library captured is device work and runs in a recording of a "
              "device context");
}

void record_child_graph(Context& ctx, const eg_child_graph_desc* desc)
{
    if (ctx.rec == nullptr && ctx.dev_rec == nullptr)
        refuse(EG_BAD_REQUEST,
            "eg_record_child_graph: not recording; a graph another library "
            "captured runs only as a node of a recording (call eg_record_begin "
            "first)");
    const eg_child_graph_desc d = read_input(desc, "eg_child_graph_desc");
    const ChildGraph child      = check_child_graph(ctx, d);
    if (ctx.dev.ordinal < 0)
        refuse_child_graph_on_host(child.name);
    device_record_child_graph(ctx, child);
}

}  // namespace door
}  // namespace eagle
