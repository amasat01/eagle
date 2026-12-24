// SPDX-License-Identifier: Apache-2.0

// The reverse of a recorded graph (EG_RECORD_DIFF, eg_graph_reverse), on the
// host and the device. At eg_record_end the door keeps, per leaf (a launch,
// copy, sum reduce, transform or product), the planes it reads and writes and
// what reverses it: a launch's vjp links, the adjoint transform of a transform,
// the two gradient products of a product. It plans the copies the reverse needs
// (a plane a later leaf overwrites is copied just before it, at each
// eg_graph_launch, host/Record.cpp). The leaves are the recording's in forward
// order with WHILE bodies unrolled (host/Shape.h ReversePlan); a leaf under a
// conditional runs in the reverse only if the tests the replay saved say so.
// eg_graph_reverse then reverses the leaves in reverse node order over the
// planes each node read, summing the adjoints of a plane read by several nodes
// in node order, the seed first (the order of eagle::diff::transpose). A leaf
// that stores a plane ends the plane's adjoint; a leaf that only adds into it
// (out = in + f(reads)) passes it on to the earlier writers. A launch that may
// leave elements of a plane unstored (a keyed store, a finished sample) has a
// vjp that states which: through an ADJOINT_OUT link it zeroes, in a copy of the
// adjoint, the elements the launch stored, and the rest passes on.
#include "eagle/diff/Transpose.h"
#include "eagle/door/Context.h"
#include "eagle/door/host/Graph.h"
#include "eagle/door/host/Ops.h"
#include "eagle/door/host/Team.h"
#include "eagle/exec/HostTeam.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <new>
#include <set>
#include <string>
#include <tuple>

namespace eagle {
namespace door {

namespace {

/** @brief One adjoint of a plane: what the vjp of node ``node`` produced, or
 * (node -1, summed first) the seed or what a later leaf that only adds into the
 * plane passed on. */
struct Contribution {
    int node = -1;
    int taint = -1;                             ///< the launch ordinal of the scatter-add vjp that fed it (or fed what it came from); -1: none
    Bytes bytes;
};

const DLTensor& tensor(const eg_plane_s& p) { return p.tensor->dl_tensor; }
char* live(const eg_plane_s& p) { return static_cast<char*>(tensor(p).data) + tensor(p).byte_offset; }
std::size_t element_bytes(const eg_plane_s& p) { return static_cast<std::size_t>(tensor(p).dtype.bits / 8); }
std::size_t byte_count(const eg_plane_s& p) { return static_cast<std::size_t>(elements(tensor(p))) * element_bytes(p); }
/** @brief The bytes of one real of @p u: what its vjp writes a by-value
 * uniform's per-sample gradient rows in. */
std::size_t scalar_bytes(const eg_unit_s& u)
{
    return u.precision == EG_PRECISION_FLOAT32 ? 4 : 8;
}

/** @brief The slots a unit reads the set of samples it runs through: an index
 * set's, else an active set's. A slot a form has none of (a prefix set has a
 * count and no map) is -1; both are -1 for a unit that runs every sample. */
struct SetSlots {
    std::int32_t map = -1, count = -1;
};
SetSlots set_slots(const eg_unit_s& u)
{
    if (u.index_count_slot >= 0)
        return { u.index_map_slot, u.index_count_slot };
    return { u.active_map_slot, u.active_count_slot };
}

/** @brief The bound plane of slot @p slot of @p plan, null for no slot. */
eg_plane_s* bound_plane(const eg_plan_s& plan, std::int32_t slot)
{
    return slot < 0 ? nullptr
                    : plan.bindings[static_cast<std::size_t>(slot)].plane;
}

int find_plane(const GraphDiff& d, const eg_plane_s* p) {
    const auto it = std::find(d.planes.begin(), d.planes.end(), p);
    return it == d.planes.end() ? -1 : static_cast<int>(it - d.planes.begin());
}

/** @brief Link the set slots of @p vjp to the set its launch of @p plan ran
 * over: a vjp over the samples a launch listed visits the same ones, so its map
 * and count are the launch's own, read as the planes were at the launch (the
 * tape keeps them like any plane a vjp reads by value). A vjp that reads a set
 * the launch does not, or none where the launch does, would differentiate other
 * samples than the launch ran: refused. */
void link_set(const GraphDiff& d, const eg_plan_s& plan, const eg_unit_s& vjp,
    const std::string& at, std::vector<VjpLink>& out, std::vector<int>& linked)
{
    const SetSlots own = set_slots(*plan.unit), theirs = set_slots(vjp);
    if ((own.count >= 0) != (theirs.count >= 0)
        || (own.map >= 0) != (theirs.map >= 0))
        refuse(EG_BAD_REQUEST,
            at + ": unit '" + vjp.name + "' "
                + (theirs.count >= 0 ? "reads a set of samples"
                                     : "reads every sample")
                + ", and the launch of unit '" + plan.unit->name + "' "
                + (own.count >= 0 ? "ran over a set of samples"
                                  : "ran over every sample")
                + "; a vjp runs the samples its launch ran");
    for (const auto& [from, to] : { std::pair{ own.map, theirs.map },
             std::pair{ own.count, theirs.count } }) {
        if (from < 0)
            continue;
        VjpLink k;
        k.kind   = VjpLink::VALUE_PLANE;
        k.slot   = to;
        k.primal = from;
        k.plane  = find_plane(d, bound_plane(plan, from));
        if (k.plane < 0)
            refuse(EG_BAD_REQUEST,
                at + ": the set of the launch is no plane the graph tracks");
        ++linked[static_cast<std::size_t>(to)];
        out.push_back(k);
    }
}

/** @brief The links of @p vjp (the vjp of node @p at, a launch of @p plan) in terms of the launch, refusing what is not written. */
std::vector<VjpLink> link_vjp(const GraphDiff& d, const DiffNode& node, const eg_plan_s& plan, const eg_unit_s& vjp, const std::string& at) {
    const eg_unit_s& pu = *plan.unit;
    if (!vjp.derived.present) refuse(EG_BAD_REQUEST, at + ": unit '" + vjp.name + "' has no derived record");
    if (vjp.derived.of_unit != pu.index || vjp.library != pu.library)
        refuse(EG_BAD_REQUEST, at + ": unit '" + vjp.name + "' is not a derived unit of '" + pu.name + "'");
    std::vector<VjpLink> out;
    std::vector<int> linked(vjp.slots.size(), 0);
    link_set(d, plan, vjp, at, out, linked);
    for (std::size_t i = 0; i < vjp.derived.links.size(); ++i) {
        const DerivedFacts::Link& l = vjp.derived.links[i];
        const std::string where = at + ": unit '" + vjp.name + "' links[" + std::to_string(i) + "]";
        if (l.slot < 0 || l.slot >= static_cast<std::int32_t>(vjp.slots.size())) refuse(EG_BAD_REQUEST, where + ".slot is out of range");
        if (linked[static_cast<std::size_t>(l.slot)]++ != 0) refuse(EG_BAD_REQUEST, where + ": slot " + std::to_string(l.slot) + " has a second link");
        if (l.what != EG_WHAT_PRIMAL_SLOT)
            refuse(EG_BAD_REQUEST, where + ": a graph vjp has no tape slot, step plane or time start copy (what " + std::to_string(l.what) + ")");
        if (l.form != EG_FORM_VALUE && l.form != EG_FORM_ADJOINT_IN && l.form != EG_FORM_ADJOINT_OUT && l.form != EG_FORM_GRAD && l.form != EG_FORM_FINISHED)
            refuse(EG_NOT_WRITTEN, where + ": form " + std::to_string(l.form) + " is not written in a graph vjp (VALUE, ADJOINT_IN, ADJOINT_OUT, GRAD and FINISHED are)");
        if (l.of_slot < 0 || l.of_slot >= static_cast<std::int32_t>(pu.slots.size())) refuse(EG_BAD_REQUEST, where + ".of_slot is out of range");
        const SlotFacts& ps = pu.slots[static_cast<std::size_t>(l.of_slot)];
        if (ps.optional_made
            && plan.bindings[static_cast<std::size_t>(l.of_slot)].plane
                == nullptr)
            continue; // the mix counters of an AUTO group the primal left to
                      // eagle: the vjp's plan makes and fills its own, nothing
                      // reads the primal's
        VjpLink k;
        k.slot = l.slot;
        k.primal = l.of_slot;
        const auto is = [&](const std::vector<int>& slots_of_node) { return std::find(slots_of_node.begin(), slots_of_node.end(), k.plane) != slots_of_node.end(); };
        if (l.form == EG_FORM_VALUE && ps.role == EG_ROLE_UNIFORM) {
            k.kind = VjpLink::VALUE_UNIFORM;
        } else if (l.form == EG_FORM_GRAD && ps.role == EG_ROLE_UNIFORM) {
            if (l.reduced == 0)
                refuse(EG_BAD_REQUEST,
                    where + ": the gradient of the by-value uniform '" + ps.name
                        + "' is summed over samples (reduced 1)");
            if (zeroed_out(vjp.slots[static_cast<std::size_t>(l.slot)]))
                refuse(EG_BAD_REQUEST,
                    where + ": the gradient of the by-value uniform '" + ps.name
                        + "' is one row per sample, not a zeroed plane");
            k.kind    = VjpLink::GRAD_VALUE;
            k.reduced = true;
        } else {
            const eg_plane_s* bound = plan.bindings[static_cast<std::size_t>(l.of_slot)].plane;
            k.plane = bound == nullptr ? -1 : find_plane(d, bound);
            if (k.plane < 0) refuse(EG_BAD_REQUEST, where + ": '" + ps.name + "' of '" + pu.name + "' is no plane the graph tracks (a plane no leaf reads or writes)");
            if (l.form == EG_FORM_VALUE) {
                k.kind = VjpLink::VALUE_PLANE;
            } else if (l.form == EG_FORM_FINISHED) {
                k.kind = VjpLink::FINISHED_PLANE;
            } else if (l.form == EG_FORM_ADJOINT_IN) {
                if (!is(node.writes)) refuse(EG_BAD_REQUEST, where + ": ADJOINT_IN of '" + ps.name + "', which the launch does not write");
                if (vjp.slots[static_cast<std::size_t>(l.slot)].role
                        == EG_ROLE_UNIFORM
                    && elements(
                           tensor(*d.planes[static_cast<std::size_t>(k.plane)]))
                        != 1)
                    refuse(EG_BAD_REQUEST,
                        where
                            + ": a cotangent the vjp reads by value is the "
                              "adjoint of a one-element plane (a cell); '"
                            + ps.name + "' is not one");
                k.kind = VjpLink::ADJOINT_IN;
            } else if (l.form == EG_FORM_ADJOINT_OUT) {
                if (!is(node.writes) || std::find(node.adds.begin(), node.adds.end(), k.plane) != node.adds.end())
                    refuse(EG_BAD_REQUEST, where + ": ADJOINT_OUT of '" + ps.name + "', which the launch does not store (an accumulated plane passes its adjoint whole)");
                const SlotFacts& vs = vjp.slots[static_cast<std::size_t>(l.slot)];
                if (!writes_role(vs.role) || zeroed_out(vs))
                    refuse(EG_BAD_REQUEST, where + ": ADJOINT_OUT is stored into the copy eagle gives; slot '" + vs.name + "' is no store target");
                if (std::any_of(out.begin(), out.end(), [&](const VjpLink& o) { return o.kind == VjpLink::ADJOINT_OUT && o.plane == k.plane; }))
                    refuse(EG_BAD_REQUEST, where + ": a second ADJOINT_OUT of '" + ps.name + "'");
                k.kind = VjpLink::ADJOINT_OUT;
            } else {
                if (!is(node.reads)) refuse(EG_BAD_REQUEST, where + ": GRAD of '" + ps.name + "', which the launch does not read");
                k.kind = VjpLink::GRAD;
                k.reduced = l.reduced != 0;
                k.scatter = zeroed_out(vjp.slots[static_cast<std::size_t>(l.slot)]);
                if (k.reduced && elements(tensor(*d.planes[static_cast<std::size_t>(k.plane)])) != 1)
                    refuse(EG_BAD_REQUEST, where + ": a reduced gradient is the sum over samples into a one-element plane; '" + ps.name + "' is not one");
            }
        }
        out.push_back(k);
    }
    for (std::size_t i = 0; i < vjp.slots.size(); ++i)
        if (linked[i] == 0 && vjp.slots[i].role != EG_ROLE_NSAMPLES
            && !vjp.slots[i].made
            && !vjp.slots[i]
                .optional_made) // a companion plane or a mix counter is
                                // eagle's: the reverse makes it
            refuse(EG_BAD_REQUEST, at + ": unit '" + vjp.name + "' slot " + std::to_string(i) + " ('" + vjp.slots[i].name + "') has no link");
    for (const CompanionFacts& c : vjp.companions) {    // the compensation of a gradient the vjp accumulates itself
        const auto it = std::find_if(out.begin(), out.end(), [&](const VjpLink& k) { return k.slot == c.target; });
        if (it == out.end() || it->kind != VjpLink::GRAD || it->reduced)
            refuse(EG_BAD_REQUEST, at + ": unit '" + vjp.name + "': the companion '" + vjp.slots[static_cast<std::size_t>(c.slot)].name + "' compensates slot " + std::to_string(c.target) +
                   ", which must be linked as a GRAD the vjp accumulates itself (not reduced)");
    }
    return out;
}

/** @brief ((src[0] + src[1]) + ...) over @p count elements of @p es bytes, in the order of @p src, on the host or queued on @p dev. */
Bytes ordered_sum(Context* dev, std::vector<Contribution>& src,
    std::size_t count, std::size_t es)
{
    if (dev != nullptr) {
        Bytes out(count * es, dev);
        copy_bytes(dev, out.data(), src.front().bytes.data(), count * es);
        for (std::size_t k = 1; k < src.size(); ++k)
            device_columns(*dev, 1, out.data(), static_cast<std::int64_t>(count), src[k].bytes.data(), static_cast<std::int64_t>(count), nullptr,
                           static_cast<std::int64_t>(count), 1, static_cast<unsigned>(es), 0);
        return out;
    }
    Bytes out(count * es);
    const auto go = [&](auto tag) {
        using T = decltype(tag);
        std::vector<const T*> in;
        for (const Contribution& c : src) in.push_back(reinterpret_cast<const T*>(c.bytes.data()));
        diff::orderedSum<T>(reinterpret_cast<T*>(out.data()), in, static_cast<std::ptrdiff_t>(count));
    };
    if (es == 8) go(double{});
    else go(float{});
    return out;
}

/** @brief The sum over the first @p count samples of @p x, a compensated pair in sample order, as a one-element plane. */
Bytes sum_over_samples(Context* dev, const Bytes& x, std::int64_t count,
    std::size_t es, int threads)
{
    Bytes out(es, dev);
    if (dev != nullptr) {
        Bytes pair(2 * es, dev);
        device_pair_sum(*dev, es == 8, x.data(), count, pair.data(), pair.data() + es);
        double hd[2];
        float hf[2];
        device_read(*dev, pair.data(), es == 8 ? static_cast<void*>(hd) : static_cast<void*>(hf), 2 * es);
        const double h = es == 8 ? hd[0] : hf[0], c = es == 8 ? hd[1] : hf[1];
        const double v = std::isfinite(h) ? h + c : h;    // the value of the compensated pair
        const float vf = static_cast<float>(v);
        device_write(*dev, out.data(), es == 8 ? static_cast<const void*>(&v) : static_cast<const void*>(&vf), es);
    } else if (es == 8) {
        const double v = sample_sum(reinterpret_cast<const double*>(x.data()), count, threads);
        std::memcpy(out.data(), &v, es);
    } else {
        const float v = sample_sum(reinterpret_cast<const float*>(x.data()), count, threads);
        std::memcpy(out.data(), &v, es);
    }
    return out;
}

/** @brief A plane over the memory @p data with the shape and dtype of @p like: for the calls that take planes, run over a buffer of the tape. */
class View {
public:
    View(const eg_plane_s& like, void* data) : managed_(*like.tensor) {
        managed_.dl_tensor.data = data;
        managed_.dl_tensor.byte_offset = 0;
        plane_.ctx = like.ctx;
        plane_.tensor = &managed_;
        plane_.caller_ref = false;
    }
    View(const View&) = delete;
    View& operator=(const View&) = delete;
    eg_plane_s* get() { return &plane_; }
    /** @brief The view as a borrowed managed tensor: no deleter, READ_ONLY set or cleared. */
    DLManagedTensorVersioned* borrowed(bool read_only) {
        managed_.manager_ctx = nullptr;
        managed_.deleter = nullptr;
        managed_.flags = read_only ? managed_.flags | DLPACK_FLAG_BITMASK_READ_ONLY : managed_.flags & ~DLPACK_FLAG_BITMASK_READ_ONLY;
        return &managed_;
    }

private:
    DLManagedTensorVersioned managed_;
    eg_plane_s plane_;
};

/** @brief Whether the vjp of @p n states the adjoint plane @p p had before the launch (an ADJOINT_OUT link). */
bool states_prior_adjoint(const DiffNode& n, int p) {
    return std::any_of(n.links.begin(), n.links.end(), [&](const VjpLink& l) { return l.kind == VjpLink::ADJOINT_OUT && l.plane == p; });
}

/** @brief Whether the record of the launch @p primal allows it to leave
 * elements of plane @p p unstored: a unit with a TERMINATED mask skips finished
 * samples, a unit over a set of samples skips the unlisted ones, and a
 * PLANE_OUT slot that is not zeroed is addressed by the unit. A gemm unit
 * stores its product whole. */
bool may_leave_unstored(const eg_plan_s& primal, const eg_plane_s* p) {
    const eg_unit_s& u = *primal.unit;
    if (u.gemm.present) return false;
    // a unit with a TERMINATED mask or a set of samples leaves the others as
    // they were
    const bool masked = set_slots(u).count >= 0
        || std::any_of(u.slots.begin(), u.slots.end(),
            [](const SlotFacts& s) { return s.role == EG_ROLE_TERMINATED; });
    for (std::size_t s = 0; s < u.slots.size(); ++s)
        if (primal.bindings[s].plane == p && writes_role(u.slots[s].role) && (masked || kept_out(u.slots[s]))) return true;
    return false;
}

/** @brief Per plane of @p d: whether its value from before the graph reaches
 * it, because the first node that touches the plane reads it, only adds into
 * it or may keep elements of it (its vjp states ADJOINT_OUT). "First" is in
 * the order the forward runs the leaves (``plan.leaves``), not the order of
 * ``d.nodes``, which lists every launch before every other leaf. A leaf under
 * a conditional counts as running: the tests are not evaluated yet when a step
 * graph is asked. */
std::vector<char> graph_inputs(const GraphDiff& d)
{
    std::vector<char> input(d.planes.size(), 0), seen(d.planes.size(), 0);
    for (const RLeaf& leaf : d.plan.leaves) {
        const DiffNode& n = d.nodes[static_cast<std::size_t>(leaf.node)];
        for (const std::vector<int>* uses : { &n.reads, &n.adds })
            for (int p : *uses)
                if (seen[static_cast<std::size_t>(p)] == 0)
                    input[static_cast<std::size_t>(p)] = 1;
        for (int p : n.writes)
            if (seen[static_cast<std::size_t>(p)] == 0 && states_prior_adjoint(n, p))
                input[static_cast<std::size_t>(p)] = 1;
        for (const std::vector<int>* touched : { &n.reads, &n.writes })
            for (int p : *touched)
                seen[static_cast<std::size_t>(p)] = 1;
    }
    return input;
}

/** @brief How a leaf that is not a launch registers its planes: ``(plane, writes, who, at)`` returns its index in GraphDiff::planes. */
using Track = std::function<int(eg_plane_s*, bool, const std::string&, const std::string&)>;

/** @brief The words that name the run, copy, reduce, transform or product leaf @p n (the @p ordinal-th of them) in a refusal. */
std::string leaf_name(const Node& n, std::size_t ordinal) {
    const char* const what = n.kind == Node::Run ? "eg_run"
        : n.kind == Node::Copy                   ? "eg_copy"
        : n.kind == Node::Reduce                 ? "eg_reduce"
        : n.kind == Node::Scan                   ? "eg_scan"
        : n.kind == Node::Compact                ? "eg_compact"
        : n.kind == Node::Order                  ? "eg_order_by_key"
        : n.kind == Node::Reorder                ? "eg_reorder"
        : n.kind == Node::Fft                    ? "eg_fft_run"
        : n.kind == Node::Host                   ? "eg_host_call"
        : n.kind == Node::Child                  ? "eg_record_child_graph"
                                                 : "eg_gemm_run";
    return std::string("eg_record_end: ") + what + " (leaf " + std::to_string(ordinal) + ")";
}

/** @brief The first declared plane of the child graph @p node that it writes and the tape tracks, as the caller's array names it. */
std::string tracked_write(const DiffNode& node)
{
    std::size_t j = 0;
    while (node.args[j].plane < 0 || (node.args[j].access & EG_ACCESS_WRITE) == 0) ++j;
    return "planes[" + std::to_string(j) + "]";
}

/** @brief What the non-launch leaf @p n reads and writes, and what reverses it, into @p dn. @p ordinal is its place among those leaves.
 *  Only a float plane has an adjoint: a call with none is left with no accesses; a reduce that is not a 1-D sum has no gradient to pull back. */
void other_leaf(const Node& n, DiffNode& dn, std::size_t ordinal,
    const Track& track, const std::set<const eg_plane_s*>& kept)
{
    const std::string at = leaf_name(n, ordinal);
    const auto floats = [](const eg_plane_s* p) { return tensor(*p).dtype.code == kDLFloat; };
    const auto read = [&](eg_plane_s* p, const char* name) { dn.reads.push_back(track(p, false, at + " " + name, at + " " + name)); };
    const auto write = [&](eg_plane_s* p, const char* name) { dn.writes.push_back(track(p, true, at + " " + name, at + " " + name)); };
    dn.kind = n.kind;
    switch (n.kind) {
        case Node::Run: {
            dn.runner = n.runner;
            const RunSlots run = recorded_run_slots(*n.runner);
            const eg_plan_s& primal = *n.runner->plans[0];
            const auto plane_at = [&](int slot) { return primal.bindings[static_cast<std::size_t>(slot)].plane; };
            for (int slot : run.states) {
                dn.slots.push_back(slot);
                read(plane_at(slot), primal.unit->slots[static_cast<std::size_t>(slot)].name.c_str());
            }
            for (int slot : run.states) write(plane_at(slot), primal.unit->slots[static_cast<std::size_t>(slot)].name.c_str());
            for (int slot : run.reads) {
                dn.slots.push_back(slot);
                read(plane_at(slot), primal.unit->slots[static_cast<std::size_t>(slot)].name.c_str());
            }
            return;
        }
        case Node::Child:
        case Node::Host: {
            // A float plane has an adjoint: read in, written out; a plane with no adjoint is tracked only for its value (a read, kept for the vjp) or for the copy a later overwrite needs.
            dn.host = n.host;
            dn.child = n.child;
            // a child graph held constant is not reversed: what it reads is neither tracked nor kept, only what it writes is
            dn.constant = n.kind == Node::Child && (n.child->request.flags & EG_CHILD_CONSTANT) != 0;
            for (std::size_t j = 0; j < n.hplanes.size(); ++j) {
                eg_plane_s* p = n.hplanes[j];
                const bool reads = !dn.constant && (n.haccess[j] & EG_ACCESS_READ) != 0, writes = (n.haccess[j] & EG_ACCESS_WRITE) != 0;
                const std::string who = at + " planes[" + std::to_string(j) + "]";
                HostArg arg;
                arg.access = n.haccess[j];
                arg.real = floats(p);
                if ((arg.real && (reads || writes)) || reads || (writes && kept.count(p) != 0)) arg.plane = track(p, writes, who, who);
                if (arg.real) {
                    if (reads) dn.reads.push_back(arg.plane);
                    if (writes) dn.writes.push_back(arg.plane);
                } else {
                    if (reads) dn.kept_reads.push_back(arg.plane);
                    if (writes && arg.plane >= 0) dn.overwrites.push_back(arg.plane);
                }
                dn.args.push_back(arg);
            }
            if (n.kind == Node::Child) {    // its reverse reads the values it was captured with a buffer for, and no other
                for (std::size_t k = 0; k < n.child->request.vjp_planes.size(); ++k)
                    if (n.child->request.vjp_role[k] == EG_CHILD_VALUE) dn.valued.push_back(dn.args[static_cast<std::size_t>(n.child->request.vjp_of[k])].plane);
                return;
            }
            dn.valued = dn.reads;
            dn.valued.insert(dn.valued.end(), dn.kept_reads.begin(), dn.kept_reads.end());
            return;
        }
        case Node::Copy:
            if (!floats(n.src)) {    // no adjoint; but a kept plane it overwrites is copied before it, for the vjp that read it
                if (kept.count(n.dst) != 0) dn.overwrites.push_back(track(n.dst, true, at + " dst", at + " dst"));
                return;
            }
            read(n.src, "src");
            write(n.dst, "dst");
            return;
        case Node::Reduce:
            if (!floats(n.reduce.in)) {
                if (kept.count(n.reduce.out) != 0) dn.overwrites.push_back(track(n.reduce.out, true, at + " out", at + " out"));
                if (kept.count(n.reduce.index) != 0) dn.overwrites.push_back(track(n.reduce.index, true, at + " index", at + " index"));
                return;
            }
            dn.reduce = n.reduce;
            read(n.reduce.in, "in");
            write(n.reduce.out, "out");
            if (n.reduce.op != EG_REDUCE_SUM)
                dn.valued = dn.reads; // a minimum or maximum pulls back to the
                                      // sample index it chose over the values it read
            if (n.reduce.index != nullptr && kept.count(n.reduce.index) != 0)
                dn.overwrites.push_back(
                    track(n.reduce.index, true, at + " index", at + " index"));
            return;
        case Node::Order: // integer results and keys: no adjoint flows; a kept
                          // plane it overwrites is copied before it
            for (eg_plane_s* p : { n.order.order, n.order.starts })
                if (kept.count(p) != 0)
                    dn.overwrites.push_back(
                        track(p, true, at + " result", at + " result"));
            return;
        case Node::Compact: // an index list and a count: integers, no adjoint;
                            // a real plane read through ``kept`` is an indexed
                            // read
            for (eg_plane_s* p : { n.compact.kept, n.compact.count })
                if (kept.count(p) != 0)
                    dn.overwrites.push_back(
                        track(p, true, at + " result", at + " result"));
            return;
        case Node::Scan:
            if (!floats(n.scan.in)) { // no adjoint; a kept plane it overwrites
                                      // is copied before it
                for (eg_plane_s* p : { n.scan.out, n.scan.index })
                    if (kept.count(p) != 0)
                        dn.overwrites.push_back(
                            track(p, true, at + " result", at + " result"));
                return;
            }
            dn.scan = n.scan;
            read(n.scan.in, "in");
            write(n.scan.out, "out");
            if (n.scan.op != EG_SCAN_SUM)
                dn.valued = dn.reads; // a minimum or maximum pulls back through
                                      // the winners of the values it read
            if (n.scan.index != nullptr) { // or through the winners it wrote
                dn.kept_reads.push_back(
                    track(n.scan.index, false, at + " index", at + " index"));
                dn.valued.insert(dn.valued.end(), dn.kept_reads.begin(),
                    dn.kept_reads.end());
            }
            return;
        case Node::Reorder: {
            // A plane moves in place: its adjoint is read as the adjoint of
            // what it became and written as that of what it was. The order is
            // read by the transpose (kept, so a later leaf that overwrites it
            // is preceded by a copy); a plane with no adjoint only notes a kept
            // plane it moves.
            dn.reorder = n.reorder;
            bool real = false;
            for (eg_plane_s* p : n.reorder.planes) {
                if (floats(p)) {
                    read(p, "plane");
                    write(p, "plane");
                    real = true;
                } else if (kept.count(p) != 0) {
                    dn.overwrites.push_back(
                        track(p, true, at + " plane", at + " plane"));
                }
            }
            if (real) {
                dn.kept_reads.push_back(track(
                    n.reorder.order, false, at + " order", at + " order"));
                dn.valued = dn.kept_reads;
            }
            return;
        }
        case Node::Fft:
            read(n.src, "in");
            write(n.dst, "out");
            dn.fft = n.fft;
            ++dn.fft->refs;
            return;
        default:
            read(n.src, "a");
            read(n.rhs, "b");
            dn.valued = dn.reads;
            write(n.dst, "c");
            if ((n.gemm->call.flags & EG_GEMM_ACCUMULATE) != 0)
                dn.adds.push_back(dn.writes.back());
            dn.gemm = *n.gemm;
            std::tie(dn.gemm_a, dn.gemm_b) = gemm_adjoints(dn.gemm);
            return;
    }
}

}  // namespace

void leaf_checks(const std::vector<const Node*>& others) {
    for (std::size_t j = 0; j < others.size(); ++j) {
        const Node& n = *others[j];
        const std::string at = leaf_name(n, j);
        if (n.kind == Node::Run) {
            if (!run_reversible(*n.runner))
                refuse(EG_NOT_WRITTEN, at + ": the run of runner " + std::to_string(j) + " in a DIFF recording needs EG_RUN_RECORD to be reversed");
            for (std::size_t i = 0; i < j; ++i)
                if (others[i]->kind == Node::Run && others[i]->runner == n.runner)
                    refuse(EG_BAD_REQUEST, at + ": its runner is run twice in the recording and its record holds one run: record the second run with a second runner");
        }
        if (n.kind != Node::Reduce
            || tensor(*n.reduce.in).dtype.code != kDLFloat)
            continue; // a mask or integer reduce carries no adjoint
        if (n.reduce.cols != 1 || n.reduce.comp != nullptr)
            refuse(EG_NOT_WRITTEN,
                at
                    + ": a 2-D or companion reduce: eagle does not pull back "
                      "yet; only a 1-D "
                    + (n.reduce.op == EG_REDUCE_SUM ? "op='sum' " : "")
                    + "reduce reverses");
    }
}

bool leaf_ran(const GraphDiff& diff, std::size_t leaf) {
    for (const RGate& g : diff.plan.leaves[leaf].gates)
        if (!took(diff.plan.tests[static_cast<std::size_t>(g.test)], diff.saved[static_cast<std::size_t>(g.test)], g.arm)) return false;
    return true;
}

std::unique_ptr<GraphDiff> diff_plan(Context& ctx,
    const std::vector<eg_plan_s*>& launches,
    const std::vector<const Node*>& others, const ReversePlan& plan,
    const eg_record_end_desc& desc)
{
    if (desc.n_vjps < 0 || (desc.n_vjps > 0 && desc.vjps == nullptr)) refuse(EG_BAD_REQUEST, "eg_record_end_desc.n_vjps without vjps");
    check_input_array(desc.vjps, desc.n_vjps, "eg_node_vjp");
    if (desc.n_constants < 0
        || (desc.n_constants > 0 && desc.constants == nullptr))
        refuse(
            EG_BAD_REQUEST, "eg_record_end_desc.n_constants without constants");
    leaf_checks(others);
    auto diff = std::make_unique<GraphDiff>();
    diff->nodes.resize(launches.size() + others.size());
    diff->plan = plan;
    diff->saved.resize(plan.tests.size());
    // the side of the first leaf that names a plane: a host call may name none
    const auto leaf_plane = [](const Node& n) -> const eg_plane_s* {
        switch (n.kind) {
        case Node::Reduce: return n.reduce.out;
        case Node::Scan: return n.scan.out;
        case Node::Compact: return n.compact.kept;
        case Node::Order: return n.order.order;
        case Node::Reorder: return n.reorder.order;
        case Node::Child:
        case Node::Host: return n.hplanes.empty() ? nullptr : n.hplanes.front();
        default: return n.dst;
        }
    };
    const bool device = !launches.empty() ? std::any_of(launches.begin(), launches.end(), [](const eg_plan_s* l) { return l->structure == EG_STRUCTURE_DEVICE; })
                                          : !others.empty() && leaf_plane(*others.front()) != nullptr && tensor(*leaf_plane(*others.front())).device.device_type != kDLCPU;
    if (device) diff->dev = &ctx;
    for (std::int32_t k = 0; k < desc.n_constants; ++k) {
        const std::string at
            = "eg_record_end_desc.constants[" + std::to_string(k) + "]";
        const std::int32_t ordinal = desc.constants[k];
        if (ordinal < 0 || static_cast<std::size_t>(ordinal) >= launches.size())
            refuse(EG_BAD_REQUEST,
                at + " (launch " + std::to_string(ordinal)
                    + ") is out of range");
        DiffNode& node = diff->nodes[static_cast<std::size_t>(ordinal)];
        if (node.constant)
            refuse(EG_BAD_REQUEST,
                at + ": launch " + std::to_string(ordinal) + " is given twice");
        node.constant = true;
    }
    try {
        std::vector<std::string> first_user;       // per plane: who named it first, for the overlap reason
        const Track track = [&](eg_plane_s* p, bool writes, const std::string& who, const std::string& at) {
            int idx = find_plane(*diff, p);
            if (idx < 0) {
                ++p->refs;
                diff->planes.push_back(p);
                first_user.push_back(who);
                idx = static_cast<int>(diff->planes.size()) - 1;
                host::check_access(*p, writes, at.c_str());
            }
            return idx;
        };
        // The planes with no adjoint whose values a vjp reads (a VALUE link on a plane that is not a real slot of its launch): the graph keeps
        // them like any primal, so a leaf that overwrites one later is preceded by a copy of it.
        std::set<const eg_plane_s*> kept;
        for (std::int32_t k = 0; k < desc.n_vjps; ++k) {
            const eg_node_vjp v = desc.vjps[k];
            if (v.launch < 0 || static_cast<std::size_t>(v.launch) >= launches.size() || v.vjp == nullptr) continue;    // refused below, by name
            const eg_plan_s& lp = *launches[static_cast<std::size_t>(v.launch)];
            for (const std::int32_t slot : { set_slots(*lp.unit).map,
                     set_slots(*lp.unit).count }) // the set the vjp runs over
                if (bound_plane(lp, slot) != nullptr)
                    kept.insert(bound_plane(lp, slot));
            for (const DerivedFacts::Link& l : v.vjp->derived.links) {
                if (l.form != EG_FORM_VALUE || l.what != EG_WHAT_PRIMAL_SLOT || l.of_slot < 0 || l.of_slot >= static_cast<std::int32_t>(lp.bindings.size())) continue;
                const SlotFacts& sf = lp.unit->slots[static_cast<std::size_t>(l.of_slot)];
                if (sf.dtype != EG_DTYPE_REAL && sf.role != EG_ROLE_UNIFORM && lp.bindings[static_cast<std::size_t>(l.of_slot)].plane != nullptr)
                    kept.insert(lp.bindings[static_cast<std::size_t>(l.of_slot)].plane);
            }
        }
        for (const Node* o : others)    // a host call's vjp reads the values of its int planes: they are kept like a vjp's
            if (o->kind == Node::Host && o->host->vjp != nullptr)
                for (std::size_t j = 0; j < o->hplanes.size(); ++j)
                    if (tensor(*o->hplanes[j]).dtype.code != kDLFloat && (o->haccess[j] & EG_ACCESS_READ) != 0) kept.insert(o->hplanes[j]);
        for (const Node* o : others)    // the values the reverse of a child graph has a buffer for
            if (o->kind == Node::Child)
                for (std::size_t k = 0; k < o->child->request.vjp_planes.size(); ++k) {
                    eg_plane_s* const p = o->child->request.planes[static_cast<std::size_t>(o->child->request.vjp_of[k])];
                    if (o->child->request.vjp_role[k] == EG_CHILD_VALUE && tensor(*p).dtype.code != kDLFloat) kept.insert(p);
                }
        for (const Node* o : others) // the order a reorder's transpose scatters
                                     // through is kept like a vjp's int planes
            if (o->kind == Node::Reorder)
                kept.insert(o->reorder.order);
            else if (o->kind == Node::Scan && o->scan.index != nullptr)
                kept.insert(o->scan.index);
        for (std::size_t i = 0; i < launches.size(); ++i) {
            const eg_plan_s& plan = *launches[i];
            const std::string at = "eg_record_end: launch " + std::to_string(i);
            diff->nodes[i].plan = launches[i];
            if (plan.structure == EG_STRUCTURE_DEVICE
                && set_slots(*plan.unit).count >= 0)
                refuse(EG_NOT_WRITTEN,
                    at + " (unit '" + plan.unit->name
                        + "'): an index set or an active set is not written in "
                          "a DEVICE EG_RECORD_DIFF graph; launch the unit "
                          "outside the recorded graph");
            if (!device && plan.structure == EG_STRUCTURE_DEVICE)
                refuse(EG_NOT_WRITTEN, at + ": a DEVICE plan in a host EG_RECORD_DIFF graph is not written");
            std::map<int, std::size_t>
                named; // plane -> the first slot of this node that names it
            for (std::size_t s = 0; s < plan.bindings.size(); ++s) {
                const SlotFacts& sf = plan.unit->slots[s];
                eg_plane_s* p = plan.bindings[s].plane;
                // a constant launch is not reversed: what it reads is neither
                // tracked nor kept, only what it writes is
                const bool reads
                    = reads_role(sf.role) && !diff->nodes[i].constant,
                    writes = writes_role(sf.role);
                if (p != nullptr && !sf.made && sf.dtype != EG_DTYPE_REAL && kept.count(p) != 0) {    // no adjoint: its value is kept, a write of it is noted
                    const int kept_idx = track(p, writes, "launch " + std::to_string(i) + " slot '" + sf.name + "'", at + " slot '" + sf.name + "'");
                    if (reads || sf.role == EG_ROLE_TERMINATED) diff->nodes[i].kept_reads.push_back(kept_idx);    // every launch reads its mask at entry
                    if (writes || marks_finished(*plan.unit, s)) diff->nodes[i].overwrites.push_back(kept_idx);
                    continue;
                }
                if (p == nullptr || sf.made || sf.dtype != EG_DTYPE_REAL || (!reads && !writes)) continue;
                const int idx = track(p, writes, "launch " + std::to_string(i) + " slot '" + sf.name + "'", at + " slot '" + sf.name + "'");
                const auto [first, fresh] = named.emplace(idx, s);
                if (!fresh) { // a launch may add into one plane through several
                              // slots: each gets the plane's one adjoint
                    const SlotFacts& other = plan.unit->slots[first->second];
                    if (!zeroed_out(sf) || !zeroed_out(other))
                        refuse(EG_BAD_REQUEST,
                            at + ": slots '" + other.name + "' and '" + sf.name
                                + "' name one plane");
                    continue;
                }
                (writes ? diff->nodes[i].writes : diff->nodes[i].reads).push_back(idx);
                if (zeroed_out(sf))
                    diff->nodes[i].adds.push_back(idx);
            }
            diff->nodes[i].valued = diff->nodes[i].reads;
            diff->nodes[i].valued.insert(diff->nodes[i].valued.end(), diff->nodes[i].kept_reads.begin(), diff->nodes[i].kept_reads.end());
        }
        for (std::size_t j = 0; j < others.size(); ++j)
            other_leaf(
                *others[j], diff->nodes[launches.size() + j], j, track, kept);
        for (std::size_t a = 0; a < diff->planes.size(); ++a)
            for (std::size_t b = a + 1; b < diff->planes.size(); ++b)
                if (host::overlaps(tensor(*diff->planes[a]), tensor(*diff->planes[b])))
                    refuse(EG_BAD_REQUEST, "eg_record_end: the planes of " + first_user[a] + " and " + first_user[b] + " are views of overlapping memory");
        for (std::int32_t k = 0; k < desc.n_vjps; ++k) {
            const eg_node_vjp v = desc.vjps[k];
            const std::string at = "eg_record_end_desc.vjps[" + std::to_string(k) + "]";
            if (v.launch < 0 || static_cast<std::size_t>(v.launch) >= launches.size()) refuse(EG_BAD_REQUEST, at + ".launch " + std::to_string(v.launch) + " is out of range");
            DiffNode& node = diff->nodes[static_cast<std::size_t>(v.launch)];
            if (node.vjp != nullptr) refuse(EG_BAD_REQUEST, at + ".launch " + std::to_string(v.launch) + " is given twice");
            if (node.constant)
                refuse(EG_BAD_REQUEST,
                    at + ".launch " + std::to_string(v.launch)
                        + " is also listed in constants; a launch has a vjp or "
                          "is held constant");
            check_handle(ctx.units, v.vjp, (at + ".vjp").c_str());
            node.links = link_vjp(*diff, node, *launches[static_cast<std::size_t>(v.launch)], *v.vjp, at);
            for (const VjpLink& l : node.links)
                if (l.kind == VjpLink::FINISHED_PLANE) node.finished.push_back(l.plane);
            node.vjp = v.vjp;
            ++v.vjp->refs;
        }
        // The planes the body of each windowed WHILE writes: its forward keeps
        // copies of them at the start of every w-th iteration.
        diff->loops.resize(plan.loops.size());
        for (std::size_t L = 0; L < plan.loops.size(); ++L) {
            const RLoop& loop = plan.loops[L];
            LoopTape& tape = diff->loops[L];
            if (loop.counter != nullptr) tape.counter = find_plane(*diff, loop.counter);
            for (int m = loop.first_leaf; m < loop.first_leaf + loop.cap * loop.per_iter; ++m) {
                const DiffNode& node = diff->nodes[static_cast<std::size_t>(plan.leaves[static_cast<std::size_t>(m)].node)];
                if (node.writes.empty() && node.overwrites.empty()) continue;
                // Its winners would be one plane every iteration overwrites;
                // the reverse finds them again from the values.
                if (node.kind == Node::Scan && node.scan.index != nullptr)
                    refuse(EG_NOT_WRITTEN,
                        "eg_record_end: a scan that writes a winner plane "
                        "inside a WHILE body is not written in EG_RECORD_DIFF; "
                        "record the scan without one, and the reverse finds "
                        "the winners again from the values the window "
                        "rebuilds");
                // A plane the reorder moves without an adjoint would be moved
                // again by the re-run, out of the tape's reach.
                if (node.kind == Node::Reorder)
                    for (const eg_plane_s* p : node.reorder.planes)
                        if (tensor(*p).dtype.code != kDLFloat)
                            refuse(EG_NOT_WRITTEN,
                                "eg_record_end: a reorder inside a WHILE body "
                                "that moves an integer plane is not written in "
                                "EG_RECORD_DIFF; "
                                "the loop's window re-runs the reorder over "
                                "the real planes only");
                if (node.kind == Node::Host)
                    refuse(EG_NOT_WRITTEN, "eg_record_end: host node '" + node.host->name + "' writes planes the tape tracks inside a WHILE body; the loop's window rebuilds its states by "
                           "re-running the body and does not call a host node again");
                if (node.kind == Node::Child)
                    refuse(EG_NOT_WRITTEN, "eg_record_end: " + child_label(node.child->request.name) + " inside a WHILE body writes '" + tracked_write(node)
                           + "', which the tape tracks; record it outside the loop");
                // The window rebuild re-launches plans; it has no re-run of an
                // int copy, a sort or a compaction.
                if (node.kind != Node::Launch && !node.overwrites.empty())
                    refuse(EG_NOT_WRITTEN, "eg_record_end: leaf " + std::to_string(plan.leaves[static_cast<std::size_t>(m)].node) + " overwrites an int plane a vjp reads inside a WHILE body; "
                           "only a launch may write it there (the loop's window rebuilds its states by re-launching the body)");
                if (node.kind == Node::Launch) {
                    const eg_plan_s& primal = *node.plan;
                    if (!primal.unit->companions.empty())
                        refuse(EG_NOT_WRITTEN, "eg_record_end: launch " + std::to_string(plan.leaves[static_cast<std::size_t>(m)].node) + " (unit '" + primal.unit->name +
                               "') in a WHILE body has a companion plane; the loop's window re-launches its body over private copies and does not make one");
                    for (std::size_t sl = 0; sl < primal.bindings.size(); ++sl)     // the rebuild re-runs this launch: every plane it binds must be tracked
                        if (primal.bindings[sl].plane != nullptr && find_plane(*diff, primal.bindings[sl].plane) < 0)
                            refuse(EG_NOT_WRITTEN, "eg_record_end: launch " + std::to_string(plan.leaves[static_cast<std::size_t>(m)].node) + " (unit '" + primal.unit->name +
                                   "') in a WHILE body binds the plane of slot '" + primal.unit->slots[sl].name + "', which is not a real plane the tape tracks; the loop's window cannot rebuild it");
                }
                for (const std::vector<int>* written : { &node.writes, &node.overwrites })    // an int plane a vjp reads is loop state like any other
                    for (int p : *written)
                        if (std::find(tape.planes.begin(), tape.planes.end(), p) == tape.planes.end()) tape.planes.push_back(p);
            }
        }
        // A run's reverse reads the planes it only reads as they are live (its record keeps its states, not those): no later leaf may overwrite one.
        for (std::size_t i = 0; i < plan.leaves.size(); ++i) {
            const DiffNode& run = diff->nodes[static_cast<std::size_t>(plan.leaves[i].node)];
            if (run.kind != Node::Run) continue;
            for (std::size_t k = run.writes.size(); k < run.reads.size(); ++k)
                for (std::size_t m = i + 1; m < plan.leaves.size(); ++m) {
                    const std::vector<int>& w = diff->nodes[static_cast<std::size_t>(plan.leaves[m].node)].writes;
                    if (std::find(w.begin(), w.end(), run.reads[k]) != w.end())
                        refuse(EG_NOT_WRITTEN, "eg_record_end: leaf " + std::to_string(plan.leaves[m].node) + " overwrites the plane of slot '" +
                               run.runner->plans[0]->unit->slots[static_cast<std::size_t>(run.slots[k])].name + "', which a run before it reads and its reverse needs as it was");
                }
        }
        // The copies the reverse needs: for each plane a leaf reads, the first leaf at or after it that writes the plane, and
        // the next ones while that writer may not run (it sits under a conditional). A leaf copy of a windowed WHILE shares the
        // buffer of its body leaf in iteration (k mod w), which the reverse refills window by window; a reader outside the loop
        // reads the loop's start-of-loop checkpoint instead.
        const auto writes = [&](const RLeaf& l, int p) {
            const DiffNode& n = diff->nodes[static_cast<std::size_t>(l.node)];
            return std::find(n.writes.begin(), n.writes.end(), p) != n.writes.end() || std::find(n.overwrites.begin(), n.overwrites.end(), p) != n.overwrites.end();
        };
        for (std::size_t i = 0; i < plan.leaves.size(); ++i) {    // a value buffer that is its own plane keeps no copy of what the graph read
            const DiffNode& node = diff->nodes[static_cast<std::size_t>(plan.leaves[i].node)];
            if (node.kind != Node::Child) continue;
            const ChildGraph& child = node.child->request;
            for (std::size_t k = 0; k < child.vjp_planes.size(); ++k) {
                const auto of = static_cast<std::size_t>(child.vjp_of[k]);
                if (child.vjp_role[k] != EG_CHILD_VALUE || live(*child.vjp_planes[k]) != live(*child.planes[of])) continue;
                for (std::size_t m = i + 1; m < plan.leaves.size(); ++m)
                    if (writes(plan.leaves[m], node.args[of].plane))
                        refuse(EG_NOT_WRITTEN, "eg_record_end: " + child_label(child.name) + " vjp_planes[" + std::to_string(k) + "] is the forward plane 'planes[" + std::to_string(of)
                               + "]', which leaf " + std::to_string(plan.leaves[m].node) + " writes; capture the reverse over a buffer of its own");
            }
        }
        const std::function<int(std::size_t, int)> snapshot_of = [&](std::size_t m, int p) {
            for (std::size_t k = 0; k < diff->snapshots.size(); ++k)
                if (diff->snapshots[k].node == m && diff->snapshots[k].plane == p) return static_cast<int>(k);
            Snapshot snap;
            snap.node = m;
            snap.plane = p;
            snap.size = byte_count(*diff->planes[static_cast<std::size_t>(p)]);
            const RLeaf& lm = plan.leaves[m];
            if (lm.loop >= 0 && lm.iter >= plan.loops[static_cast<std::size_t>(lm.loop)].w) {
                const RLoop& loop = plan.loops[static_cast<std::size_t>(lm.loop)];
                const std::size_t local = (m - static_cast<std::size_t>(loop.first_leaf)) % static_cast<std::size_t>(loop.per_iter);
                snap.alias = snapshot_of(static_cast<std::size_t>(loop.first_leaf) + static_cast<std::size_t>(lm.iter % loop.w) * static_cast<std::size_t>(loop.per_iter) + local, p);
            }
            diff->snapshots.push_back(std::move(snap));
            return static_cast<int>(diff->snapshots.size()) - 1;
        };
        for (std::size_t i = 0; i < plan.leaves.size(); ++i)
            for (int p : diff->nodes[static_cast<std::size_t>(plan.leaves[i].node)].valued)
                for (std::size_t m = i; m < plan.leaves.size(); ++m) {
                    if (!writes(plan.leaves[m], p)) continue;
                    if (plan.leaves[m].loop < 0 || plan.leaves[m].loop == plan.leaves[i].loop) snapshot_of(m, p);
                    if (plan.leaves[m].gates.empty()) break;
                }
        // The planes a launch finishes that its vjp reads: the copy the first later writer takes before it runs (none: the plane is live). In a WHILE the
        // later writer is the next pass's launch or another leaf of the body, so the copy holds the plane as that pass left it.
        for (std::size_t i = 0; i < plan.leaves.size(); ++i)
            for (int p : diff->nodes[static_cast<std::size_t>(plan.leaves[i].node)].finished)
                for (std::size_t m = i + 1; m < plan.leaves.size(); ++m) {
                    if (!writes(plan.leaves[m], p)) continue;
                    if (plan.leaves[m].loop < 0 || plan.leaves[m].loop == plan.leaves[i].loop) snapshot_of(m, p);
                    if (plan.leaves[m].gates.empty()) break;
                }
        for (eg_plan_s* plan : launches) {
            const auto same = [&](const GraphDiff::PlanMark& m) { return m.plan == plan; };
            if (std::none_of(diff->marks.begin(), diff->marks.end(), same)) diff->marks.push_back({ plan, plan->binds, plan->launches });
        }
    } catch (...) {
        diff_free(ctx, *diff);
        throw;
    }
    return diff;
}

void diff_allocate(Context& ctx, GraphDiff& diff)
{
    for (DiffNode& n : diff.nodes)
        if (n.fft != nullptr)
            n.adjoint = fft_adjoint(ctx, *n.fft);
    for (std::size_t L = 0; L < diff.plan.loops.size(); ++L) {
        const RLoop& loop = diff.plan.loops[L];
        LoopTape& tape    = diff.loops[L];
        tape.ckpt.resize(static_cast<std::size_t>(loop.groups));
        for (std::vector<Bytes>& group : tape.ckpt)
            for (int p : tape.planes) {
                try {
                    group.emplace_back(
                        byte_count(*diff.planes[static_cast<std::size_t>(p)]),
                        diff.dev);
                } catch (const std::exception&) {
                    refuse(EG_FAULT,
                        "eg_record_end: no memory for the window checkpoints "
                        "of the WHILE of node "
                            + std::to_string(loop.cond));
                }
            }
    }
    for (Snapshot& snap : diff.snapshots) {
        if (snap.alias >= 0)
            continue; // it shares another entry's buffer
        try {
            // a host plane's copy lives in host memory: a host node of the capture makes it, and the capture may not copy from pageable memory
            snap.bytes = Bytes(snap.size, tensor(*diff.planes[static_cast<std::size_t>(snap.plane)]).device.device_type == kDLCUDA ? diff.dev : nullptr);
        } catch (const std::exception&) {
            refuse(EG_FAULT,
                "eg_record_end: no memory for the copy of a plane before leaf "
                    + std::to_string(snap.node) + " of the tape");
        }
    }
}

void diff_free(Context& ctx, GraphDiff& diff)
{
    for (eg_plane_s* p : diff.planes) plane_release(ctx, p);
    for (const DiffNode& n : diff.nodes) {
        if (n.vjp != nullptr) unit_release(ctx, n.vjp);
        if (n.fft != nullptr) fft_release(ctx, n.fft);
        if (n.adjoint != nullptr) fft_release(ctx, n.adjoint);
    }
    diff.planes.clear();
    diff.nodes.clear();
}

void diff_check_launch(const GraphDiff& diff) {
    for (const GraphDiff::PlanMark& m : diff.marks)
        if (m.plan->binds != m.binds)
            refuse(EG_BAD_REQUEST, "eg_graph_launch: a plan of this EG_RECORD_DIFF graph was rebound (eg_bind, eg_clear) since eg_record_end; "
                   "its tape holds the planes it was recorded with");
}

void diff_launched(GraphDiff& diff) {
    for (GraphDiff::PlanMark& m : diff.marks) m.launches = m.plan->launches;
    diff.launched = true;
}

/** @brief Refuse by name every node of @p tape whose transpose is not written
 * for its side (a device recording): this runs before any plane of the call is
 * looked at, so the refusal is the tape's own words, not a plane's. */
void reversible(const GraphDiff& tape)
{
    if (tape.dev == nullptr)
        return;
    for (const DiffNode& n : tape.nodes) {
        if (n.kind == Node::Reduce && n.reduce.op != EG_REDUCE_SUM)
            refuse(EG_NOT_WRITTEN,
                "eg_graph_reverse: the transpose of a minimum or maximum "
                "eg_reduce is not written for a device recording");
        if (n.kind == Node::Scan)
            refuse(EG_NOT_WRITTEN,
                "eg_graph_reverse: the transpose of eg_scan is not written for "
                "a device recording");
        if (n.kind == Node::Reorder)
            refuse(EG_NOT_WRITTEN,
                "eg_graph_reverse: the transpose of eg_reorder is not written "
                "for a device recording");
    }
}

void graph_reverse(Context& ctx, eg_graph_s* graph,
    const eg_graph_reverse_desc* desc, bool from_step)
{
    if (ctx.rec != nullptr || ctx.dev_rec != nullptr) refuse(EG_BAD_REQUEST, "eg_graph_reverse while recording (eg_record_begin .. eg_record_end)");
    GraphDiff* tape = nullptr;
    if (device_graph(ctx, graph)) {
        device_refuse_in_capture(ctx, "eg_graph_reverse");
        tape = device_graph_diff(ctx, graph);
    } else {
        check_handle(ctx.graphs, graph, "graph");
        tape = graph->diff.get();
    }
    if (tape == nullptr) refuse(EG_BAD_REQUEST, "eg_graph_reverse: the graph was not ended with EG_RECORD_DIFF");
    GraphDiff& d = *tape;
    Context* const D = d.dev; // a DEVICE graph: its buffers, vjp launches and
                              // sums are queued on the context's stream
    if (!d.launched) refuse(EG_BAD_REQUEST, "eg_graph_reverse: the graph was never launched (eg_graph_launch)");
    reversible(d);
    if (D != nullptr && !from_step) device_diff_read_saved(*D, d);    // the tests the last replay saw: one read-back (a step graph's reverse restores them)
    for (const GraphDiff::PlanMark& m : d.marks) {
        if (m.plan->binds != m.binds)
            refuse(EG_BAD_REQUEST, "eg_graph_reverse: a plan of the graph (unit '" + m.plan->unit->name + "') was rebound (eg_bind, eg_clear) after its last launch");
        if (m.plan->launches != m.launches)
            refuse(EG_BAD_REQUEST, "eg_graph_reverse: a plan of the graph (unit '" + m.plan->unit->name + "') was launched outside the graph after its last launch");
    }
    const eg_graph_reverse_desc r = read_input(desc, "eg_graph_reverse_desc");
    if ((r.flags & ~EG_REVERSE_STRICT) != 0) refuse(EG_BAD_REQUEST, "eg_graph_reverse_desc.flags: unknown bits " + std::to_string(r.flags & ~EG_REVERSE_STRICT));
    if (r.n_seeds < 0 || (r.n_seeds > 0 && (r.outputs == nullptr || r.seeds == nullptr)) ||
        r.n_grads < 0 || (r.n_grads > 0 && (r.inputs == nullptr || r.grads == nullptr)))
        refuse(EG_BAD_REQUEST, "eg_graph_reverse_desc: a count without its arrays");

    const std::size_t n_leaves = d.plan.leaves.size();
    // A DEVICE graph may hold host planes (the ends of a host<->device copy): their adjoints live in host memory, the device planes' in device memory.
    const auto is_host = [](const eg_plane_s& p) { return tensor(p).device.device_type == kDLCPU || tensor(p).device.device_type == kDLCUDAHost; };
    const auto dev_of  = [&](const eg_plane_s& p) -> Context* {
        return D != nullptr && !is_host(p) ? D : nullptr;
    };
    const auto cross
        = [&](Context* dst_dev, Context* src_dev, void* dst, const void* src,
              std::size_t bytes) { // a copy between buffers of either side
              if (dst_dev != nullptr && src_dev != nullptr)
                  copy_bytes(D, dst, src, bytes);
              else if (dst_dev != nullptr)
                  device_write(*D, dst, src, bytes);
              else if (src_dev != nullptr)
                  device_read(*D, src, dst, bytes);
              else
                  std::memcpy(dst, src, bytes);
          };
    const auto checked = [&](eg_plane_s* given, int k, const char* what, bool write) {
        const std::string at = std::string("eg_graph_reverse_desc.") + what + "[" + std::to_string(k) + "]";
        check_handle(ctx.planes, given, at.c_str());
        const int idx = find_plane(d, given);
        if (idx < 0) refuse(EG_BAD_REQUEST, at + " is no plane of the graph");
        host::check_access(*given, write, at.c_str());
        if (D == nullptr ? !is_host(*given) : is_host(*given) != is_host(*d.planes[static_cast<std::size_t>(idx)]))
            refuse(EG_BAD_REQUEST, at + (D != nullptr ? ": a plane of the other side (host or device) than the graph's plane it names" : ": a host graph takes host planes"));
        return idx;
    };
    const auto same_shape = [&](const eg_plane_s& a, const eg_plane_s& b, const std::string& at) {
        if (tensor(a).dtype.code != tensor(b).dtype.code || tensor(a).dtype.bits != tensor(b).dtype.bits || elements(tensor(a)) != elements(tensor(b)))
            refuse(EG_BAD_REQUEST, at + ": the dtype or element count differs from the graph plane");
    };
    std::vector<std::vector<Contribution>> pending(d.planes.size());
    std::vector<std::vector<Contribution>>
        value_pending; // per entry of ``values``: what each launch of its node
                       // added
    std::vector<char> written(d.planes.size(), 0);
    for (const DiffNode& n : d.nodes)
        for (int p : n.writes) written[static_cast<std::size_t>(p)] = 1;
    for (std::int32_t k = 0; k < r.n_seeds; ++k) {
        if (!from_step) check_handle(ctx.planes, r.seeds[k], "eg_graph_reverse_desc.seeds");
        const int p = checked(r.outputs[k], k, "outputs", false);
        if (written[static_cast<std::size_t>(p)] == 0)
            refuse(EG_BAD_REQUEST, "eg_graph_reverse_desc.outputs[" + std::to_string(k) + "] is not written by the graph");
        if (!pending[static_cast<std::size_t>(p)].empty()) refuse(EG_BAD_REQUEST, "eg_graph_reverse_desc.outputs[" + std::to_string(k) + "] is given twice");
        const std::string at = "eg_graph_reverse_desc.seeds[" + std::to_string(k) + "]";
        host::check_access(*r.seeds[k], false, at.c_str());    // read below in memory order
        same_shape(*d.planes[static_cast<std::size_t>(p)], *r.seeds[k], at);
        Contribution seed;
        seed.bytes = Bytes(byte_count(*r.seeds[k]), dev_of(*d.planes[static_cast<std::size_t>(p)]));
        cross(dev_of(*d.planes[static_cast<std::size_t>(p)]), dev_of(*r.seeds[k]), seed.bytes.data(), live(*r.seeds[k]), byte_count(*r.seeds[k]));
        pending[static_cast<std::size_t>(p)].push_back(std::move(seed));
    }
    const std::vector<char> input = graph_inputs(d);
    std::vector<char> at_write(d.planes.size(), 0);    // per plane: its gradient is asked where the graph writes it last, not at the graph's start
    std::vector<int> wanted;
    for (std::int32_t k = 0; k < r.n_grads; ++k) {
        if (!from_step) check_handle(ctx.planes, r.grads[k], "eg_graph_reverse_desc.grads");
        check_handle(ctx.planes, r.inputs[k], "eg_graph_reverse_desc.inputs");
        if (tensor(*r.inputs[k]).dtype.code != kDLFloat)
            refuse(EG_BAD_REQUEST, "eg_graph_reverse_desc.inputs[" + std::to_string(k) + "] is not a float plane: only a float input has a gradient");
        const int p = checked(r.inputs[k], k, "inputs", false);
        if (input[static_cast<std::size_t>(p)] == 0) at_write[static_cast<std::size_t>(p)] = 1;    // written before anything reads it: its gradient is at its last write
        host::check_access(*r.grads[k], true, ("eg_graph_reverse_desc.grads[" + std::to_string(k) + "]").c_str());
        same_shape(*d.planes[static_cast<std::size_t>(p)], *r.grads[k], "eg_graph_reverse_desc.grads[" + std::to_string(k) + "]");
        wanted.push_back(p);
    }
    // The gradients of by-value parameters: entry k is the by-value slot
    // ``slot`` of launch ``node``, whose gradient goes into the one-cell plane
    // ``out``. Entries that name one plane add up there; ``leader`` is the
    // first of them.
    struct ValueGrad {
        int node, slot;
        eg_plane_s* out;
        std::size_t leader;
    };
    std::vector<ValueGrad> values;
    if (r.n_value_grads < 0
        || (r.n_value_grads > 0
            && (r.value_launches == nullptr || r.value_slots == nullptr
                || r.value_grads == nullptr)))
        refuse(EG_BAD_REQUEST,
            "eg_graph_reverse_desc: n_value_grads without its arrays");
    for (std::int32_t k = 0; k < r.n_value_grads; ++k) {
        const std::string at = "eg_graph_reverse_desc.value_launches["
            + std::to_string(k) + "] / value_slots / value_grads";
        const int node = r.value_launches[k], slot = r.value_slots[k];
        if (node < 0 || static_cast<std::size_t>(node) >= d.nodes.size()
            || d.nodes[static_cast<std::size_t>(node)].kind != Node::Launch)
            refuse(EG_BAD_REQUEST,
                at + ": launch " + std::to_string(node)
                    + " is not a launch of the graph");
        const DiffNode& dn  = d.nodes[static_cast<std::size_t>(node)];
        const eg_unit_s& pu = *dn.plan->unit;
        if (slot < 0 || static_cast<std::size_t>(slot) >= pu.slots.size()
            || pu.slots[static_cast<std::size_t>(slot)].role != EG_ROLE_UNIFORM)
            refuse(EG_BAD_REQUEST,
                at + ": slot " + std::to_string(slot) + " of launch "
                    + std::to_string(node) + " (unit '" + pu.name
                    + "') is not a by-value uniform");
        const std::string named = at + ": '"
            + pu.slots[static_cast<std::size_t>(slot)].name + "' of launch "
            + std::to_string(node) + " (unit '" + pu.name + "')";
        if (dn.vjp == nullptr)
            refuse(EG_BAD_REQUEST,
                named
                    + (dn.constant ? ": the launch is held constant, it has no "
                                     "gradient"
                                   : ": the launch has no vjp"));
        if (std::none_of(
                dn.links.begin(), dn.links.end(), [&](const VjpLink& l) {
                    return l.kind == VjpLink::GRAD_VALUE && l.primal == slot;
                }))
            refuse(EG_BAD_REQUEST,
                named + ": the vjp '" + dn.vjp->name
                    + "' states no gradient of it");
        if (std::any_of(values.begin(), values.end(), [&](const ValueGrad& v) {
                return v.node == node && v.slot == slot;
            }))
            refuse(EG_BAD_REQUEST, named + " is given twice");
        eg_plane_s* out = r.value_grads[k];
        if (!from_step)
            check_handle(ctx.planes, out, "eg_graph_reverse_desc.value_grads");
        host::check_access(*out, true, at.c_str());
        if (tensor(*out).dtype.code != kDLFloat
            || tensor(*out).dtype.bits != 8 * scalar_bytes(*dn.vjp)
            || elements(tensor(*out)) != 1)
            refuse(EG_BAD_REQUEST,
                named
                    + ": its gradient goes into a one-element float plane of "
                      "the unit's width ("
                    + std::to_string(8 * scalar_bytes(*dn.vjp)) + " bits)");
        if (D == nullptr && !is_host(*out))
            refuse(EG_BAD_REQUEST,
                named + ": a host graph takes a host plane for its gradient");
        std::size_t leader = values.size();
        for (std::size_t j = 0; j < values.size(); ++j)
            if (values[j].out == out) {
                leader = values[j].leader;
                break;
            }
        values.push_back({ node, slot, out, leader });
    }

    value_pending.resize(values.size());
    // The adjoint a plane has accumulated: the seed first, then the nodes in node order; none: nullopt-like empty vector.
    // @p origin gets the first scatter-add launch ordinal among the contributions, or -1.
    const auto collect = [&](int p, bool& any, int& origin) {
        std::vector<Contribution> src = std::move(pending[static_cast<std::size_t>(p)]);
        pending[static_cast<std::size_t>(p)].clear();
        const eg_plane_s& plane = *d.planes[static_cast<std::size_t>(p)];
        any = !src.empty();
        origin = -1;
        for (const Contribution& c : src)
            if (origin < 0) origin = c.taint;
        if (!any) return Bytes(byte_count(plane), dev_of(plane));
        std::stable_sort(src.begin(), src.end(), [](const Contribution& a, const Contribution& b) { return a.node < b.node; });
        if (src.size() == 1) return std::move(src.front().bytes);
        return ordered_sum(dev_of(plane), src, static_cast<std::size_t>(elements(tensor(plane))), element_bytes(plane));
    };
    // The adjoint an at_write plane has when the sweep reaches the leaf that wrote it last (the first writer that ran, going backwards):
    // the seed and what every later leaf read of the value that write made, summed: the gradient with respect to that value.
    std::vector<Bytes> delivered(d.planes.size());
    std::vector<int> delivered_taint(d.planes.size(), -1);
    std::vector<char> delivered_done(d.planes.size(), 0);
    const int threads = host::team_threads(ctx);
    // The buffer a snapshot entry reads and fills: a windowed WHILE's later iterations share the first window's.
    const auto store = [&](Snapshot& s) -> Bytes& { return s.alias >= 0 ? d.snapshots[static_cast<std::size_t>(s.alias)].bytes : s.bytes; };
    const auto position = [](const LoopTape& tape, int plane) { return static_cast<std::size_t>(std::find(tape.planes.begin(), tape.planes.end(), plane) - tape.planes.begin()); };
    // The value plane @p plane had when leaf @p i read it: before the first leaf at or after it that ran and overwrites it, else live. With
    // @p after, the value it has once leaf @p i has run: before the first leaf after it, the windows of a loop counted from @p i's own.
    const auto value_of = [&](int plane, std::size_t i, bool after = false) {
        const eg_plane_s& p = *d.planes[static_cast<std::size_t>(plane)];
        char* data = live(p);
        for (std::size_t m = i + (after ? 1 : 0); m < n_leaves; ++m) {
            const DiffNode& wn = d.nodes[static_cast<std::size_t>(d.plan.leaves[m].node)];
            if ((std::find(wn.writes.begin(), wn.writes.end(), plane) == wn.writes.end() && std::find(wn.overwrites.begin(), wn.overwrites.end(), plane) == wn.overwrites.end()) ||
                !leaf_ran(d, m))
                continue;
            const RLeaf &lm = d.plan.leaves[m], &li = d.plan.leaves[i];
            if (lm.loop >= 0 && !(li.loop == lm.loop && li.iter / d.plan.loops[static_cast<std::size_t>(lm.loop)].w == lm.iter / d.plan.loops[static_cast<std::size_t>(lm.loop)].w)) {
                // the writer is in a window the reader is not in: the plane is as the checkpoint after the reader's window (or at loop entry) kept it
                const LoopTape& tape = d.loops[static_cast<std::size_t>(lm.loop)];
                const std::size_t group = li.loop == lm.loop ? static_cast<std::size_t>(li.iter / d.plan.loops[static_cast<std::size_t>(lm.loop)].w) + 1 : 0;
                data = const_cast<char*>(tape.ckpt[group][position(tape, plane)].data());
            } else {
                for (Snapshot& s : d.snapshots)
                    if (s.node == m && s.plane == plane) data = store(s).data();
            }
            break;
        }
        return data;
    };
    const auto run_fft = [&](eg_fft_s& plan, View& in, View& out) {
        if (D != nullptr) device_fft_run(*D, plan, in.get(), out.get());
        else host::fft_exec(plan, *in.get(), *out.get(), threads);
    };
    const auto run_gemm = [&](const eg_gemm_s& product, View& a, View& b, View& c) {
        if (D != nullptr) device_gemm_run(*D, product, a.get(), b.get(), c.get());
        else host::gemm_exec(product, *a.get(), *b.get(), *c.get());
    };
    const auto plane_of = [&](int idx) -> const eg_plane_s& { return *d.planes[static_cast<std::size_t>(idx)]; };
    // Run the forward of the copy, reduce, scan, reorder, transform or product
    // @p node again over the buffers @p data_at names for its planes.
    const auto rerun = [&](const DiffNode& node, const auto& data_at) {
        const int in = node.reads.front(), out = node.writes.front();
        switch (node.kind) {
            case Node::Copy:
                if (data_at(in) != data_at(out)) copy_bytes(D, data_at(out), data_at(in), byte_count(plane_of(out)));
                break;
            case Node::Reduce: {
                View x(plane_of(in), data_at(in)), y(plane_of(out), data_at(out));
                host::ReduceOp r = node.reduce;
                r.in = x.get();
                r.out = y.get();
                if (D != nullptr) device_reduce_leaf(*D, r);
                else host::reduce_exec(r, threads);
                break;
            }
            case Node::Scan: { // its winner plane is refused at the record's
                               // end, so there is none to write
                View x(plane_of(in), data_at(in)),
                    y(plane_of(out), data_at(out));
                host::ScanOp s = node.scan;
                s.in           = x.get();
                s.out          = y.get();
                host::scan_exec(s, threads);
                break;
            }
            case Node::Reorder: { // every plane moves in place, through the
                                  // order as the window has it
                std::vector<std::unique_ptr<View>> moved;
                host::ReorderOp r = node.reorder;
                for (eg_plane_s*& p : r.planes) {
                    const int idx = find_plane(d, p);
                    moved.push_back(
                        std::make_unique<View>(plane_of(idx), data_at(idx)));
                    p = moved.back()->get();
                }
                View order(plane_of(node.kept_reads.front()),
                    data_at(node.kept_reads.front()));
                r.order = order.get();
                host::reorder_exec(r, threads);
                break;
            }
            case Node::Fft: {
                View x(plane_of(in), data_at(in)), y(plane_of(out), data_at(out));
                run_fft(*node.fft, x, y);
                break;
            }
            default: {
                View a(plane_of(node.reads[0]), data_at(node.reads[0])), b(plane_of(node.reads[1]), data_at(node.reads[1])), c(plane_of(out), data_at(out));
                run_gemm(node.gemm, a, b, c);
            }
        }
    };
    // Make the counter plane of @p tape read @p value, for the body launches the reverse re-runs or pulls back (none when no launch binds it).
    const auto write_counter = [&](LoopTape& tape, int value) {
        if (tape.counter < 0 || tape.shown == value) return;
        const std::uint32_t word = static_cast<std::uint32_t>(value);
        char* at = live(*d.planes[static_cast<std::size_t>(tape.counter)]);
        if (D != nullptr) device_write(*D, at, &word, sizeof(word));
        else std::memcpy(at, &word, sizeof(word));
        tape.shown = value;
    };
    // Rebuild window @p group of loop @p index: re-launch its body's plans over private copies, from the window's checkpoint, saving
    // each leaf's pre-write copies where the snapshot entries share their buffers.
    const auto rebuild = [&](int index, int group) {
        LoopTape& tape = d.loops[static_cast<std::size_t>(index)];
        const RLoop& loop = d.plan.loops[static_cast<std::size_t>(index)];
        if (tape.built == group) return;
        std::vector<Bytes> state;
        for (std::size_t q = 0; q < tape.planes.size(); ++q) {
            const std::size_t size = byte_count(*d.planes[static_cast<std::size_t>(tape.planes[q])]);
            state.emplace_back(size, D);
            copy_bytes(D, state.back().data(), tape.ckpt[static_cast<std::size_t>(group)][q].data(), size);
        }
        // Where leaf plane @p idx lives while this window is rebuilt: its private copy when the loop writes it, else its value before the loop.
        const auto data_at = [&](int idx) {
            const std::size_t at = position(tape, idx);
            return at < tape.planes.size() ? state[at].data() : value_of(idx, static_cast<std::size_t>(loop.first_leaf));
        };
        for (int k = group * loop.w; k < std::min(loop.cap, (group + 1) * loop.w); ++k) {
            write_counter(tape, k);
            for (int local = 0; local < loop.per_iter; ++local) {
                const std::size_t m = static_cast<std::size_t>(loop.first_leaf + k * loop.per_iter + local);
                if (!leaf_ran(d, m)) continue;
                const DiffNode& node = d.nodes[static_cast<std::size_t>(d.plan.leaves[m].node)];
                for (Snapshot& s : d.snapshots)
                    if (s.node == m) copy_bytes(D, store(s).data(), state[position(tape, s.plane)].data(), s.size);
                if (node.writes.empty() && node.overwrites.empty()) continue;    // it writes nothing the tape tracks: nothing reads what it makes
                if (node.kind != Node::Launch) {
                    rerun(node, data_at);
                    continue;
                }
                const eg_plan_s& primal = *node.plan;
                eg_plan_s* rp = inner_plan(ctx, primal.unit, primal.structure, primal.n_samples);
                std::vector<std::unique_ptr<View>>
                    views; // the planes of the re-run over the tape's memory: a
                           // cell folds into its plane, a SEGMENTED launch
                           // sorts by its planes
                try {
                    for (std::size_t sl = 0; sl < primal.bindings.size(); ++sl) {
                        const eg_plan_s::Binding& b = primal.bindings[sl];
                        eg_plan_s::Binding& r       = rp->bindings[sl];
                        if (primal.unit->slots[sl].role == EG_ROLE_UNIFORM) {
                            bind_value(*rp, static_cast<int>(sl), b.value, sizeof(b.value));
                        } else if (b.plane != nullptr) {
                            char* data = data_at(find_plane(d, b.plane));
                            views.push_back(
                                std::make_unique<View>(*b.plane, data));
                            r.plane = views.back()->get();
                            if (primal.unit->slots[sl].cell)
                                r.bound = true; // the kernel reads eagle's
                                                // rows; the plane receives the
                                                // folded cell
                            else
                                bind_raw(*rp, static_cast<int>(sl), data,
                                    bound_count(*rp, static_cast<int>(sl),
                                        tensor(*b.plane)));
                        }
                    }
                    fault_reset(ctx, *rp);
                    if (D != nullptr) device_launch_prefix(*rp, primal.n_samples, primal.n_samples);
                    else host::run_plan(*rp, threads);
                    fault_check(ctx, *rp);
                } catch (...) {
                    inner_free(ctx, rp);
                    throw;
                }
                inner_free(ctx, rp);
            }
        }
        tape.built = group;
    };
    // The adjoints @p adjoint of the planes the run, copy, sum reduce, transform or product @p node (leaf @p i) wrote, pulled back to what it read.
    const auto transpose = [&](const DiffNode& node, std::size_t i, std::vector<Bytes>& adjoint, int taint) {
        // a host node or a child graph declared not bit-reproducible taints what it passes on, as a cross-sample scatter-add does
        const bool not_bitwise = (node.kind == Node::Host && node.host->not_bitwise)
            || (node.kind == Node::Child && (node.child->request.flags & EG_CHILD_NOT_BITWISE) != 0);
        const int origin = not_bitwise ? d.plan.leaves[i].node : taint;
        const auto give = [&](int plane, Bytes bytes) {
            Contribution c;
            c.node = static_cast<int>(i);
            c.taint = origin;
            c.bytes = std::move(bytes);
            pending[static_cast<std::size_t>(plane)].push_back(std::move(c));
        };
        if (node.kind == Node::Host) {          // the caller's vjp over the primals as read, the adjoints of what it wrote, and zeroed adjoints for what it read
            const eg_host_node_s& host = *node.host;
            if (host.vjp == nullptr) refuse(EG_BAD_REQUEST, "eg_graph_reverse: a gradient flows through host node '" + host.name + "' (leaf " + std::to_string(d.plan.leaves[i].node) + "), which has no vjp");
            const std::size_t n = node.args.size();
            std::vector<DLManagedTensorVersioned*> primals(n, nullptr), adjoints_in(n, nullptr), adjoints_out(n, nullptr);
            std::vector<std::unique_ptr<View>> views;
            std::vector<Bytes> grads(n);
            const auto view = [&](int plane, void* data, bool read_only) {
                views.push_back(std::make_unique<View>(plane_of(plane), data));
                return views.back()->borrowed(read_only);
            };
            for (std::size_t j = 0; j < n; ++j) {
                const HostArg& a = node.args[j];
                if (a.plane < 0) continue;
                if ((a.access & EG_ACCESS_READ) != 0) primals[j] = view(a.plane, value_of(a.plane, i), true);
                if (!a.real) continue;
                if ((a.access & EG_ACCESS_WRITE) != 0) {
                    const std::size_t at = static_cast<std::size_t>(std::find(node.writes.begin(), node.writes.end(), a.plane) - node.writes.begin());
                    adjoints_in[j] = view(a.plane, adjoint[at].data(), true);
                }
                if ((a.access & EG_ACCESS_READ) != 0) {
                    grads[j] = Bytes(byte_count(plane_of(a.plane)), D);
                    adjoints_out[j] = view(a.plane, grads[j].data(), false);
                }
            }
            if (D != nullptr) device_sync(*D);  // the primals and adjoints are ready before the caller's code reads them
            host_vjp_run(ctx, host, static_cast<std::int32_t>(n), primals.data(), adjoints_in.data(), adjoints_out.data());
            for (std::size_t j = 0; j < n; ++j)
                if (adjoints_out[j] != nullptr) give(node.args[j].plane, std::move(grads[j]));
            return;
        }
        if (node.kind == Node::Child) {
            const ChildGraph& child = node.child->request;
            if (node.child->vjp_exec == 0)
                refuse(EG_BAD_REQUEST, "eg_graph_reverse: a gradient flows through " + child_label(child.name) + " (leaf " + std::to_string(d.plan.leaves[i].node) + "), which has no vjp");
            for (std::size_t k = 0; k < child.vjp_planes.size(); ++k) {
                const int plane = node.args[static_cast<std::size_t>(child.vjp_of[k])].plane;
                char* const buffer = live(*child.vjp_planes[k]);
                const std::size_t bytes = byte_count(*child.vjp_planes[k]);
                if (child.vjp_role[k] == EG_CHILD_VALUE) {
                    // a buffer that is its own plane holds the value: no later node writes it (eg_record_end)
                    if (buffer != live(plane_of(plane))) copy_bytes(D, buffer, value_of(plane, i), bytes);
                } else if (child.vjp_role[k] == EG_CHILD_COTANGENT) {
                    const std::size_t at = static_cast<std::size_t>(std::find(node.writes.begin(), node.writes.end(), plane) - node.writes.begin());
                    copy_bytes(D, buffer, adjoint[at].data(), bytes);
                } else {
                    zero_memory(ctx, true, buffer, bytes);
                }
            }
            device_child_reverse(ctx, *node.child);
            for (std::size_t k = 0; k < child.vjp_planes.size(); ++k) {
                if (child.vjp_role[k] != EG_CHILD_GRADIENT) continue;
                Bytes grad(byte_count(*child.vjp_planes[k]), D);
                copy_bytes(D, grad.data(), live(*child.vjp_planes[k]), byte_count(*child.vjp_planes[k]));
                give(node.args[static_cast<std::size_t>(child.vjp_of[k])].plane, std::move(grad));
            }
            return;
        }
        Bytes& dy = adjoint.front();
        const int in = node.reads.front(), out = node.writes.front();
        switch (node.kind) {
            case Node::Copy: {          // the adjoint of a copy is the copy back: across memory kinds when the copy was a transfer
                if (dev_of(plane_of(in)) == dev_of(plane_of(out))) {
                    give(in, std::move(dy));
                    break;
                }
                Bytes back(byte_count(plane_of(in)), dev_of(plane_of(in)));
                cross(dev_of(plane_of(in)), dev_of(plane_of(out)), back.data(), dy.data(), byte_count(plane_of(in)));
                give(in, std::move(back));
                break;
            }
            case Node::Reduce: { // every sample of the sum gets the adjoint of
                                 // the sum; a minimum or maximum gives it to
                                 // its winner
                if (node.reduce.op != EG_REDUCE_SUM) {
                    // The winner is found again by the forward's own reduce
                    // over the values it read, asked for its position: one
                    // sample index, the lowest among equals, none (the sample count n) for a
                    // column of NaN.
                    Bytes chosen(byte_count(plane_of(out))),
                        winner_bytes(byte_count(plane_of(out)));
                    View x(plane_of(in), value_of(in, i)),
                        y(plane_of(out), chosen.data()),
                        w(plane_of(out), winner_bytes.data());
                    host::ReduceOp r = node.reduce;
                    r.in             = x.get();
                    r.out            = y.get();
                    r.index          = w.get();
                    host::reduce_exec(r, threads);
                    const std::int32_t winner
                        = *reinterpret_cast<const std::int32_t*>(winner_bytes.data());
                    Bytes bar(byte_count(plane_of(in)));
                    if (winner >= 0 && winner < r.n) {
                        const std::size_t es = element_bytes(plane_of(in));
                        std::memcpy(bar.data()
                                + static_cast<std::size_t>(r.first + winner)
                                    * es,
                            dy.data(), es);
                    }
                    give(in, std::move(bar));
                    break;
                }
                const std::size_t es = element_bytes(plane_of(in));
                const std::int64_t n = node.reduce.n;
                Bytes spread(byte_count(plane_of(in)), D);
                if (D != nullptr) {
                    Bytes first(static_cast<std::size_t>(n) * sizeof(std::int64_t), D);     // the sample 0 of every column
                    device_columns(*D, 0, spread.data(), n, dy.data(), 1, reinterpret_cast<const std::int64_t*>(first.data()), n, 1, static_cast<unsigned>(es), 0);
                } else {
                    for (std::int64_t k = 0; k < n; ++k) std::memcpy(spread.data() + static_cast<std::size_t>(k) * es, dy.data(), es);
                }
                give(in, std::move(spread));
                break;
            }
            case Node::Scan: { // the suffix scan of the adjoint of out
                Bytes bar(byte_count(plane_of(in)));
                const std::int32_t* winners
                    = nullptr; // the forward's own, when it wrote them
                if (!node.kept_reads.empty())
                    winners = reinterpret_cast<const std::int32_t*>(
                        value_of(node.kept_reads.front(), i));
                host::scan_pullback(node.scan,
                    node.valued.empty() ? nullptr : value_of(in, i), dy.data(),
                    bar.data(), threads, winners);
                give(in, std::move(bar));
                break;
            }
            case Node::Reorder: { // the transpose of the forward's gather
                                  // p'[j] = p[order[j]], which accepts a
                                  // repeated index: the scatter-add through
                                  // the order the forward ran with,
                                  // bar_p[order[j]] += bar_p'[j]
                const int order_plane = node.kept_reads.front();
                const std::int64_t n  = elements(tensor(plane_of(order_plane)));
                const std::uint32_t* order
                    = reinterpret_cast<const std::uint32_t*>(
                        value_of(order_plane, i));
                for (std::int64_t j = 0; j < n; ++j)
                    if (order[j] >= static_cast<std::uint64_t>(n))
                        refuse(EG_BAD_REQUEST,
                            "eg_graph_reverse: an entry of the order of "
                            "eg_reorder is outside [0, "
                                + std::to_string(n)
                                + "): the order plane changed after the "
                                  "launch");
                for (std::size_t k = 0; k < node.writes.size(); ++k) {
                    const eg_plane_s& plane = plane_of(node.writes[k]);
                    const std::int64_t rows
                        = n == 0 ? 0 : elements(tensor(plane)) / n;
                    Bytes bar(byte_count(plane));
                    const auto scatter = [&](auto tag) {
                        using T = decltype(tag);
                        const T* from
                            = reinterpret_cast<const T*>(adjoint[k].data());
                        T* to = reinterpret_cast<T*>(bar.data());
                        // One thread owns a row of the plane: the adds into
                        // an element come in increasing j, so a repeated
                        // index sums in the same order on every run.
                        exec::hostFor(rows, threads, [&](std::int64_t r) {
                            for (std::int64_t j = 0; j < n; ++j)
                                to[r * n + order[j]] += from[r * n + j];
                        });
                    };
                    if (element_bytes(plane) == 8)
                        scatter(double{ });
                    else
                        scatter(float{ });
                    give(node.reads[k], std::move(bar));
                }
                break;
            }
            case Node::Fft: {
                Bytes back(byte_count(plane_of(in)), D);
                View y(plane_of(out), dy.data()), x(plane_of(in), back.data());
                run_fft(*node.adjoint, y, x);
                give(in, std::move(back));
                break;
            }
            case Node::Run: {                   // eg_reverse of the runner, seeded with the adjoints of the states it overwrote
                const std::size_t n_states = node.writes.size();
                std::vector<std::unique_ptr<View>> views;
                std::vector<Bytes> grads;
                std::vector<eg_plane_s*> seed_planes, grad_planes;
                for (std::size_t k = 0; k < n_states; ++k) {
                    views.push_back(std::make_unique<View>(plane_of(node.writes[k]), adjoint[k].data()));
                    seed_planes.push_back(views.back()->get());
                }
                for (int plane : node.reads) {
                    grads.emplace_back(byte_count(plane_of(plane)), D);
                    views.push_back(std::make_unique<View>(plane_of(plane), grads.back().data()));
                    grad_planes.push_back(views.back()->get());
                }
                eg_bind_desc seeds{}, outs{};
                seeds.struct_size = outs.struct_size = sizeof(eg_bind_desc);
                seeds.n_planes = static_cast<std::int32_t>(n_states);
                seeds.plane_slots = node.slots.data();
                seeds.planes = seed_planes.data();
                outs.n_planes = static_cast<std::int32_t>(node.reads.size());
                outs.plane_slots = node.slots.data();
                outs.planes = grad_planes.data();
                reverse(ctx, node.runner, &seeds, &outs, false);
                for (std::size_t k = 0; k < node.reads.size(); ++k) give(node.reads[k], std::move(grads[k]));
                break;
            }
            default: {
                const int a = node.reads[0], b = node.reads[1];
                Bytes grad_a(byte_count(plane_of(a)), D), grad_b(byte_count(plane_of(b)), D);
                View dc(plane_of(out), dy.data()), ga(plane_of(a), grad_a.data()), gb(plane_of(b), grad_b.data());
                View va(plane_of(a), value_of(a, i)), vb(plane_of(b), value_of(b, i));
                run_gemm(node.gemm_a, dc, vb, ga);
                run_gemm(node.gemm_b, va, dc, gb);
                give(a, std::move(grad_a));
                give(b, std::move(grad_b));
            }
        }
    };
    // Whether a leaf before leaf @p i that ran stored or added into plane @p p.
    // Whether an asked gradient needs the sweep to pass through leaf @p i: an input first touched at or before it, or an at-plane whose
    // last write is not reached yet. When the call asks the gradient at some plane (at_write) and none of these does, the adjoint that
    // arrived at the leaf is only delivered, and a leaf that cannot reverse (no vjp) is not an obstacle; a call that asks inputs alone
    // keeps the refusal wherever an adjoint reaches a leaf with no vjp.
    const bool asks_at_write = std::find(at_write.begin(), at_write.end(), 1) != at_write.end();
    const auto upstream_asked = [&](std::size_t i) {
        if (!asks_at_write) return true;
        for (int q : wanted) {
            if (at_write[static_cast<std::size_t>(q)] != 0) {
                if (delivered_done[static_cast<std::size_t>(q)] == 0) return true;
                continue;
            }
            for (std::size_t m = 0; m <= i; ++m) {
                const DiffNode& t = d.nodes[static_cast<std::size_t>(d.plan.leaves[m].node)];
                const auto has = [&](const std::vector<int>& v) { return std::find(v.begin(), v.end(), q) != v.end(); };
                if ((has(t.reads) || has(t.adds) || has(t.writes)) && leaf_ran(d, m)) return true;
            }
        }
        return false;
    };
    const auto written_before = [&](int p, std::size_t i) {
        for (std::size_t m = 0; m < i; ++m) {
            const std::vector<int>& w = d.nodes[static_cast<std::size_t>(d.plan.leaves[m].node)].writes;
            if (std::find(w.begin(), w.end(), p) != w.end() && leaf_ran(d, m)) return true;
        }
        return false;
    };
    for (LoopTape& tape : d.loops) {
        tape.built = -1;
        tape.shown = -1;
        if (tape.counter < 0) continue;
        std::uint32_t word = 0;
        const char* at = live(*d.planes[static_cast<std::size_t>(tape.counter)]);
        if (D != nullptr) device_read(*D, at, &word, sizeof(word));
        else std::memcpy(&word, at, sizeof(word));
        tape.final_count = static_cast<int>(word);
    }
    for (std::size_t back = 0; back < n_leaves; ++back) {
        const std::size_t i = n_leaves - 1 - back;
        if (!leaf_ran(d, i)) continue;         // a leaf that did not run is the identity: what it would write keeps its adjoint
        if (d.plan.leaves[i].loop >= 0) {
            rebuild(d.plan.leaves[i].loop, d.plan.leaves[i].iter / d.plan.loops[static_cast<std::size_t>(d.plan.leaves[i].loop)].w);
            write_counter(d.loops[static_cast<std::size_t>(d.plan.leaves[i].loop)], d.plan.leaves[i].iter);
        }
        const DiffNode& node = d.nodes[static_cast<std::size_t>(d.plan.leaves[i].node)];
        std::vector<Bytes> adjoint;
        std::vector<char> arrived;              // per write: an adjoint reached it
        std::vector<int> origins;               // per write: its taint
        bool flows = false;
        int incoming = -1;                      // a scatter-add behind any adjoint this leaf reverses
        for (int w : node.writes) {
            bool any = false;
            int origin = -1;
            adjoint.push_back(collect(w, any, origin));
            if (at_write[static_cast<std::size_t>(w)] != 0 && delivered_done[static_cast<std::size_t>(w)] == 0) {
                delivered[static_cast<std::size_t>(w)] = Bytes(byte_count(plane_of(w)), dev_of(plane_of(w)));
                copy_bytes(D, delivered[static_cast<std::size_t>(w)].data(), adjoint.back().data(), byte_count(plane_of(w)));
                delivered_taint[static_cast<std::size_t>(w)] = origin;
                delivered_done[static_cast<std::size_t>(w)] = 1;
            }
            arrived.push_back(any);
            origins.push_back(origin);
            if (any
                && std::find(node.adds.begin(), node.adds.end(), w)
                    != node.adds.end()) { // the earlier writers get it too
                const eg_plane_s& plane = plane_of(w);
                Contribution passed;
                passed.taint = origin;
                passed.bytes = Bytes(byte_count(plane), dev_of(plane));
                cross(dev_of(plane), dev_of(plane), passed.bytes.data(),
                    adjoint.back().data(), byte_count(plane));
                pending[static_cast<std::size_t>(w)].push_back(
                    std::move(passed));
            }
            flows = flows || any;
            if (incoming < 0) incoming = origin;
        }
        if (node.kind != Node::Launch) {
            if (!node.constant && flows && upstream_asked(i)) transpose(node, i, adjoint, incoming);
            continue;
        }
        const eg_plan_s& primal = *node.plan;
        Context* const LD       = primal.structure == EG_STRUCTURE_DEVICE
            ? D
            : nullptr; // a host launch's vjp runs on the host over host memory
        if (D != nullptr && LD == nullptr) device_sync(*D);                          // what the device leaves it reads is ready first
        if (node.vjp == nullptr && !node.constant) {
            if (flows && upstream_asked(i)) refuse(EG_BAD_REQUEST, "eg_graph_reverse: a gradient flows through launch " + std::to_string(d.plan.leaves[i].node) + " (unit '" + primal.unit->name + "'), which has no vjp");
            continue;
        }
        // A store the vjp states nothing about ends the adjoint whole: refused where the launch may have kept elements of a value
        // something before it made, or the caller asks the gradient of.
        for (std::size_t at = 0; at < node.writes.size(); ++at) {
            const int w = node.writes[at];
            if (arrived[at] == 0 || std::find(node.adds.begin(), node.adds.end(), w) != node.adds.end() || states_prior_adjoint(node, w) ||
                !may_leave_unstored(primal, d.planes[static_cast<std::size_t>(w)]))
                continue;
            if (from_step || (at_write[static_cast<std::size_t>(w)] == 0 && std::find(wanted.begin(), wanted.end(), w) != wanted.end()) || written_before(w, i))
                refuse(EG_NOT_WRITTEN,
                    "eg_graph_reverse: launch "
                        + std::to_string(d.plan.leaves[i].node) + " (unit '"
                        + primal.unit->name
                        + "') may leave elements of a plane it stores as they "
                          "were, and "
                        + (node.constant
                                ? std::string("the launch is held constant")
                                : "vjp '" + node.vjp->name
                                    + "' states no ADJOINT_OUT of it")
                        + ": the gradient of the value before the launch "
                          "cannot be made");
        }
        if (node.constant)
            continue; // its writes' adjoints were collected above and end here:
                      // a constant of the forward pass
        const std::size_t n = static_cast<std::size_t>(primal.n_samples);
        const auto write_at = [&](int plane) { return static_cast<std::size_t>(std::find(node.writes.begin(), node.writes.end(), plane) - node.writes.begin()); };
        eg_plan_s* vp = inner_plan(ctx, node.vjp, primal.structure, primal.n_samples);
        std::vector<Bytes> grads(node.links.size());
        std::vector<Bytes> compensation;                        // the companion planes of a compensated vjp: zeroed, eagle's own, and what they fold into
        std::vector<std::unique_ptr<View>> owned_views;
        try {
            for (std::size_t k = 0; k < node.links.size(); ++k) {
                const VjpLink& l = node.links[k];
                if (l.kind == VjpLink::VALUE_UNIFORM) {
                    bind_value(*vp, l.slot, primal.bindings[static_cast<std::size_t>(l.primal)].value, sizeof(primal.bindings[0].value));
                    continue;
                }
                if (l.kind
                    == VjpLink::GRAD_VALUE) { // one row per sample, summed once
                                              // the vjp has run
                    grads[k] = Bytes(n * scalar_bytes(*node.vjp), LD);
                    bind_raw(*vp, l.slot, grads[k].data(), n);
                    continue;
                }
                const eg_plane_s& plane = *d.planes[static_cast<std::size_t>(l.plane)];
                char* data = nullptr;
                if (l.kind == VjpLink::VALUE_PLANE) {
                    data = value_of(l.plane, i);
                } else if (l.kind == VjpLink::FINISHED_PLANE) {
                    data = value_of(l.plane, i, true);
                } else if (l.kind == VjpLink::ADJOINT_IN) {
                    data = adjoint[write_at(l.plane)].data();
                } else if (l.kind == VjpLink::ADJOINT_OUT) {
                    grads[k] = Bytes(byte_count(plane), LD);
                    copy_bytes(LD, grads[k].data(), adjoint[write_at(l.plane)].data(), byte_count(plane));
                    data = grads[k].data();
                } else {
                    grads[k] = Bytes(l.reduced ? n * element_bytes(plane) : byte_count(plane), LD);
                    data = grads[k].data();
                }
                if (node.vjp->slots[static_cast<std::size_t>(l.slot)].role
                    == EG_ROLE_UNIFORM) { // the cotangent of a cell, read by
                                          // value
                    bind_value(*vp, l.slot, data, element_bytes(plane));
                    continue;
                }
                bind_raw(*vp, l.slot, data, l.kind == VjpLink::GRAD && l.reduced ? n : bound_count(*vp, l.slot, tensor(plane)));
                renew_target_scratch(ctx, *vp, l.slot, tensor(plane));
                // the plane over the tape's memory: a SEGMENTED vjp sorts by its planes, as the re-run of a launch does
                owned_views.push_back(std::make_unique<View>(plane, data));
                vp->bindings[static_cast<std::size_t>(l.slot)].plane = owned_views.back()->get();
            }
            for (const CompanionFacts& c : node.vjp->companions) {    // the plane the fold reads its size from, and a zeroed companion of the same shape
                const auto target = std::find_if(node.links.begin(), node.links.end(), [&](const VjpLink& l) { return l.slot == c.target; });
                const eg_plane_s& plane = *d.planes[static_cast<std::size_t>(target->plane)];
                compensation.emplace_back(byte_count(plane), LD);
                owned_views.push_back(std::make_unique<View>(plane, grads[static_cast<std::size_t>(target - node.links.begin())].data()));
                vp->bindings[static_cast<std::size_t>(c.target)].plane = owned_views.back()->get();
                bind_raw(*vp, c.slot, compensation.back().data(), bound_count(*vp, c.slot, tensor(plane)));
                owned_views.push_back(std::make_unique<View>(plane, compensation.back().data()));
                vp->bindings[static_cast<std::size_t>(c.slot)].plane = owned_views.back()->get();
            }
            fault_reset(ctx, *vp);
            if (LD != nullptr) device_launch_prefix(*vp, primal.n_samples, primal.n_samples);
            else host::run_plan(*vp, threads);
            fault_check(ctx, *vp);
        } catch (...) {
            inner_free(ctx, vp);
            throw;
        }
        inner_free(ctx, vp);
        for (std::size_t k = 0; k < node.links.size(); ++k) {
            const VjpLink& l = node.links[k];
            if (l.kind == VjpLink::ADJOINT_OUT && arrived[write_at(l.plane)] != 0) {    // the elements the launch kept: earlier writers get them
                Contribution kept;
                kept.taint = origins[write_at(l.plane)];
                kept.bytes = std::move(grads[k]);
                pending[static_cast<std::size_t>(l.plane)].push_back(std::move(kept));
            }
            if (l.kind == VjpLink::GRAD_VALUE) {
                const auto asked = std::find_if(
                    values.begin(), values.end(), [&](const ValueGrad& v) {
                        return v.node == d.plan.leaves[i].node
                            && v.slot == l.primal;
                    });
                if (asked == values.end())
                    continue;
                Contribution c;
                c.node  = static_cast<int>(i);
                c.taint = incoming;
                c.bytes = sum_over_samples(LD, grads[k], primal.n_samples,
                    scalar_bytes(*node.vjp), threads);
                value_pending[static_cast<std::size_t>(asked - values.begin())]
                    .push_back(std::move(c));
                continue;
            }
            if (l.kind != VjpLink::GRAD) continue;
            const eg_plane_s& plane = *d.planes[static_cast<std::size_t>(l.plane)];
            Contribution c;
            c.node = static_cast<int>(i);
            c.taint = l.scatter ? d.plan.leaves[i].node : incoming;
            c.bytes = l.reduced ? sum_over_samples(LD, grads[k], primal.n_samples, element_bytes(plane), threads) : std::move(grads[k]);
            pending[static_cast<std::size_t>(l.plane)].push_back(std::move(c));
        }
    }
    for (LoopTape& tape : d.loops) write_counter(tape, tape.final_count);    // the counter reads the forward's count again
    // Under EG_REVERSE_STRICT a gradient a not bit-reproducible node feeds is
    // refused by name; ``what`` names the gradient asked.
    const auto refuse_taint = [&](int origin, const std::string& what,
                                  const std::string& bitwise) {
        const DiffNode& source  = d.nodes[static_cast<std::size_t>(origin)];
        const std::string where = source.kind == Node::Host
            ? "the reverse of host node '" + source.host->name
                + "', declared not bit-reproducible"
            : source.kind == Node::Child
            ? "the reverse of " + child_label(source.child->request.name)
                + ", declared not bit-reproducible"
            : "a cross-sample scatter-add in the vjp of launch "
                + std::to_string(origin) + ", whose summing order is not fixed";
        refuse(EG_BAD_REQUEST,
            "eg_graph_reverse: EG_REVERSE_STRICT, but the gradient of " + what
                + " comes through " + where
                + "; drop EG_REVERSE_STRICT to accept it (" + bitwise
                + " is 0)");
    };
    std::vector<Bytes> result;                  // every gradient is known before any is written, so a refusal writes none
    std::vector<int> taints;
    for (std::int32_t k = 0; k < r.n_grads; ++k) {
        bool any = false;
        int origin = -1;
        const int p = wanted[static_cast<std::size_t>(k)];
        if (at_write[static_cast<std::size_t>(p)] != 0 && delivered_done[static_cast<std::size_t>(p)] != 0) {    // else no writer ran: the value is the caller's, what was read of it is pending
            result.emplace_back(byte_count(plane_of(p)), dev_of(plane_of(p)));
            copy_bytes(D, result.back().data(), delivered[static_cast<std::size_t>(p)].data(), byte_count(plane_of(p)));
            origin = delivered_taint[static_cast<std::size_t>(p)];
        } else {
            result.push_back(collect(p, any, origin));
        }
        taints.push_back(origin);
        if (origin >= 0 && (r.flags & EG_REVERSE_STRICT) != 0)
            refuse_taint(origin, "inputs[" + std::to_string(k) + "]",
                "bitwise[" + std::to_string(k) + "]");
    }
    // A by-value parameter's gradient: what its launches added, summed in leaf
    // order (the plane gradients' order), into the cell of the first entry that
    // names the plane.
    std::vector<Bytes> value_result(values.size());
    std::vector<int> value_taints(values.size(), -1);
    for (std::size_t k = 0; k < values.size(); ++k) {
        for (const Contribution& c : value_pending[k])
            if (value_taints[k] < 0)
                value_taints[k] = c.taint;
        if (value_taints[k] >= 0 && (r.flags & EG_REVERSE_STRICT) != 0)
            refuse_taint(value_taints[k],
                "value_grads[" + std::to_string(k) + "]",
                "value_bitwise[" + std::to_string(k) + "]");
    }
    for (std::size_t k = 0; k < values.size(); ++k) {
        if (values[k].leader != k)
            continue;
        const std::size_t width = scalar_bytes(
            *d.nodes[static_cast<std::size_t>(values[k].node)].vjp);
        std::vector<Contribution> all;
        for (std::size_t j = k; j < values.size(); ++j)
            if (values[j].leader == k)
                for (Contribution& c : value_pending[j])
                    all.push_back(std::move(c));
        std::stable_sort(all.begin(), all.end(),
            [](const Contribution& a, const Contribution& b) {
                return a.node < b.node;
            });
        if (all.empty())
            value_result[k] = Bytes(width, D);
        else if (all.size() == 1)
            value_result[k] = std::move(all.front().bytes);
        else
            value_result[k] = ordered_sum(D, all, 1, width);
    }
    for (std::int32_t k = 0; k < r.n_grads; ++k) {
        cross(dev_of(*r.grads[k]), dev_of(*d.planes[static_cast<std::size_t>(wanted[static_cast<std::size_t>(k)])]), live(*r.grads[k]), result[static_cast<std::size_t>(k)].data(), byte_count(*r.grads[k]));
        if (r.bitwise != nullptr) r.bitwise[k] = taints[static_cast<std::size_t>(k)] < 0;
    }
    for (std::size_t k = 0; k < values.size(); ++k) {
        if (values[k].leader == k)
            cross(dev_of(*values[k].out), D, live(*values[k].out),
                value_result[k].data(), byte_count(*values[k].out));
        if (r.value_bitwise != nullptr)
            r.value_bitwise[k] = value_taints[k] < 0;
    }
    if (r.passes != nullptr) *r.passes = 1;
    if (D != nullptr) device_sync(ctx);     // the gradients land before eg_graph_reverse returns
}


namespace {

GraphDiff& step_tape_of(Context& ctx, eg_graph_s* graph)
{
    GraphDiff* tape = device_graph(ctx, graph) ? device_graph_diff(ctx, graph) : (check_handle(ctx.graphs, graph, "graph"), graph->diff.get());
    if (tape == nullptr) refuse(EG_BAD_REQUEST, "step_graph: the graph was not ended with EG_RECORD_DIFF");
    return *tape;
}

Bytes clone(Context* D, const void* from, std::size_t bytes)
{
    Bytes out(bytes, D);
    copy_bytes(D, out.data(), from, bytes);
    return out;
}

}  // namespace

void step_tape_save(Context& ctx, eg_graph_s* graph, StepTape& out)
{
    GraphDiff& d = step_tape_of(ctx, graph);
    Context* const D = d.dev;
    if (D != nullptr) device_diff_read_saved(*D, d);
    out = StepTape();
    out.saved = d.saved;
    for (Snapshot& s : d.snapshots) out.snapshots.push_back(s.alias >= 0 ? Bytes() : clone(D, s.bytes.data(), s.size));
    for (const LoopTape& t : d.loops) {
        out.ckpt.emplace_back();    // one buffer per plane of the loop, window after window
        std::vector<Bytes>& flat = out.ckpt.back();
        for (const std::vector<Bytes>& group : t.ckpt)
            for (std::size_t p = 0; p < group.size(); ++p)
                flat.push_back(clone(D, group[p].data(), byte_count(*d.planes[static_cast<std::size_t>(t.planes[p])])));
    }
    for (eg_plane_s* p : d.planes) out.planes.push_back(clone(D, live(*p), byte_count(*p)));
}

void step_tape_restore(Context& ctx, eg_graph_s* graph, const StepTape& tape)
{
    GraphDiff& d = step_tape_of(ctx, graph);
    Context* const D = d.dev;
    d.saved = tape.saved;
    for (std::size_t i = 0; i < d.snapshots.size(); ++i)
        if (d.snapshots[i].alias < 0) copy_bytes(D, d.snapshots[i].bytes.data(), tape.snapshots[i].data(), d.snapshots[i].size);
    for (std::size_t l = 0; l < d.loops.size(); ++l) {
        std::size_t at = 0;
        for (std::vector<Bytes>& group : d.loops[l].ckpt)
            for (std::size_t p = 0; p < group.size(); ++p, ++at)
                copy_bytes(D, group[p].data(), tape.ckpt[l][at].data(), byte_count(*d.planes[static_cast<std::size_t>(d.loops[l].planes[p])]));
    }
    for (std::size_t i = 0; i < d.planes.size(); ++i) copy_bytes(D, live(*d.planes[i]), tape.planes[i].data(), byte_count(*d.planes[i]));
    d.launched = true;
}

std::vector<StepPlane> step_graph_planes(Context& ctx, eg_graph_s* graph)
{
    GraphDiff& d = step_tape_of(ctx, graph);
    std::vector<StepPlane> out(d.planes.size());
    const std::vector<char> input = graph_inputs(d);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i].plane = d.planes[i];
        out[i].input = input[i] != 0;
    }
    for (const DiffNode& n : d.nodes)
        for (int p : n.writes) {
            out[static_cast<std::size_t>(p)].written = true;
            if (n.kind == Node::Host && n.host->vjp == nullptr) out[static_cast<std::size_t>(p)].unreversed = "host step '" + n.host->name + "'";
            if (n.kind == Node::Child && n.child->vjp_exec == 0 && !n.constant) out[static_cast<std::size_t>(p)].unreversed = child_label(n.child->request.name);
        }
    return out;
}

void graph_reverse_step(Context& ctx, eg_graph_s* graph,
    const std::vector<StepAdjoint>& states, StepReverseInfo& info)
{
    GraphDiff& d = step_tape_of(ctx, graph);
    Context* const D                             = d.dev;
    const std::vector<StepPlane> planes_of_graph = step_graph_planes(ctx, graph);
    struct Entry {
        const StepAdjoint* state;
        bool input, written;
        Bytes grad;
        std::unique_ptr<View> seed_view, grad_view;
    };
    std::vector<Entry> entries;
    std::vector<eg_plane_s *> outputs, seeds, inputs, grads;
    for (const StepAdjoint& s : states) {
        const int p = find_plane(d, s.plane);
        if (p < 0) continue;
        Entry e;
        e.state = &s;
        e.input = planes_of_graph[static_cast<std::size_t>(p)].input;
        e.written = planes_of_graph[static_cast<std::size_t>(p)].written;
        if (!e.input && !e.written) continue;
        entries.push_back(std::move(e));
    }
    for (Entry& e : entries) {
        const eg_plane_s& plane = *e.state->plane;
        if (e.written) {
            e.seed_view = std::make_unique<View>(plane, e.state->adjoint);
            outputs.push_back(e.state->plane);
            seeds.push_back(e.seed_view->get());
        }
        if (e.input) {
            e.grad = Bytes(byte_count(plane), D);
            e.grad_view = std::make_unique<View>(plane, e.grad.data());
            inputs.push_back(e.state->plane);
            grads.push_back(e.grad_view->get());
        }
    }
    eg_graph_reverse_desc desc{};
    desc.struct_size = sizeof(desc);
    desc.n_seeds = static_cast<std::int32_t>(outputs.size());
    desc.outputs = outputs.data();
    desc.seeds = seeds.data();
    desc.n_grads = static_cast<std::int32_t>(inputs.size());
    desc.inputs = inputs.data();
    desc.grads = grads.data();
    std::vector<std::uint8_t> bitwise(inputs.size(), 1);
    std::int32_t passes = 0;
    desc.bitwise = bitwise.data();
    desc.passes = &passes;
    graph_reverse(ctx, graph, &desc, true);
    info.passes += passes;
    for (std::uint8_t b : bitwise) info.bitwise = info.bitwise && b != 0;
    for (Entry& e : entries) {
        const eg_plane_s& plane = *e.state->plane;
        const std::size_t bytes = byte_count(plane), width = element_bytes(plane);
        if (e.written) zero_memory(ctx, D != nullptr, e.state->adjoint, bytes);
        if (!e.input) continue;
        if (e.written) {
            copy_bytes(D, e.state->adjoint, e.grad.data(), bytes);
        } else if (D != nullptr) {
            device_columns(*D, 1, e.state->adjoint, static_cast<std::int64_t>(bytes / width), e.grad.data(), static_cast<std::int64_t>(bytes / width), nullptr,
                           static_cast<std::int64_t>(bytes / width), 1, static_cast<unsigned>(width), 0);
        } else if (width == 8) {
            for (std::size_t i = 0; i < bytes / 8; ++i) reinterpret_cast<double*>(e.state->adjoint)[i] += reinterpret_cast<const double*>(e.grad.data())[i];
        } else {
            for (std::size_t i = 0; i < bytes / 4; ++i) reinterpret_cast<float*>(e.state->adjoint)[i] += reinterpret_cast<const float*>(e.grad.data())[i];
        }
    }
}

}  // namespace door
}  // namespace eagle
