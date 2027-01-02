// SPDX-License-Identifier: Apache-2.0

// eg_unit_load: open the unit library, read its constant meta, check it, and
// keep the facts eg_bind and eg_launch need (on a device context the device
// image is loaded too, device/Device.cpp). Every record is of this door's
// size, or the unit is refused.
#include "eagle/door/Context.h"
#include "eagle/door/device/Seam.h"
#include "eagle/door/eg_unit_meta.h"
#include "eagle/exec/HostScratch.h"
#include "plugin/gref_abi.h"

#include <aether/emulated.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#if defined(__APPLE__)
#include <mach-o/loader.h>
#elif defined(__linux__)
#include <elf.h>
#include <link.h>
#endif
#include <limits>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>

#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace eagle {
namespace door {

namespace {

/** @brief The reserved members of the unit meta records: 0, or the unit is
 * refused naming the member. */
using door::check_reserved_members;
void check_reserved_members(const eg_unit_slot& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_slot>() == 1);
}
void check_reserved_members(const eg_unit_keyed& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_keyed>() == 1);
}
void check_reserved_members(
    const eg_unit_team_plane& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_team_plane>() == 1);
}
void check_reserved_members(const eg_unit_dispatch& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    check_reserved(r.reserved1, what + ".reserved1");
    static_assert(reserved_count<eg_unit_dispatch>() == 2);
}
void check_reserved_members(const eg_unit_group_scratch& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_group_scratch>() == 1);
}
void check_reserved_members(const eg_unit_cell& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_cell>() == 1);
}
void check_reserved_members(const eg_library_meta& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_library_meta>() == 1);
}
void check_reserved_members(
    const eg_unit_plane_axes& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_plane_axes>() == 1);
}
void check_reserved_members(
    const eg_unit_steps_table& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_steps_table>() == 1);
}
void check_reserved_members(const eg_unit_finish& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    check_reserved(r.reserved1, what + ".reserved1");
    static_assert(reserved_count<eg_unit_finish>() == 2);
}
void check_reserved_members(const eg_unit_stage& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_stage>() == 1);
}
void check_reserved_members(const eg_unit_meta& r, const std::string& what)
{
    check_reserved(r.reserved1, what + ".reserved1");
    check_reserved(r.reserved2, what + ".reserved2");
    static_assert(reserved_count<eg_unit_meta>() == 2);
}
void check_reserved_members(const eg_unit_group& r, const std::string& what)
{
    check_reserved(r.reserved1, what + ".reserved1");
    static_assert(reserved_count<eg_unit_group>() == 1);
}
void check_reserved_members(const eg_unit_derived& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_derived>() == 1);
}
void check_reserved_members(const eg_unit_gemm_call& r, const std::string& what)
{
    check_reserved(r.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_gemm_call>() == 1);
}

/** @brief Read a meta record, refused unless it is of this door's size with its
 * reserved members 0. */
template<class T>
T read_record(const T* in, const std::string& what)
{
    if (in == nullptr) refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + what + " is NULL");
    check_struct_size<T>(
        in->struct_size, "meta that contradicts itself: " + what);
    check_reserved_members(*in, "meta that contradicts itself: " + what);
    return *in;
}

/** @brief Check one slot of a unit of @p address_bytes addresses and copy its facts (the roles and dtypes this slice runs). */
SlotFacts read_slot(const eg_unit_slot* in, const std::string& unit, int index, std::int32_t address_bytes) {
    const std::string what = "unit '" + unit + "' slot " + std::to_string(index);
    const eg_unit_slot s    = read_record(in, what);
    const std::string named = what + " ('" + (s.name ? s.name : "?") + "')";
    if (s.flags & ~(EG_SLOT_PRIOR | EG_SLOT_PARAM_PLANE | EG_SLOT_GATHER | EG_SLOT_SHARED | EG_SLOT_ZEROED))
        refuse(EG_NOT_WRITTEN, named + ": unknown flag bits " + std::to_string(s.flags));
    if ((s.flags & EG_SLOT_GATHER) && !((s.role == EG_ROLE_PLANE_IN && s.rank == 2) || s.role == EG_ROLE_LOOKUP))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + named + " is GATHER but neither a rank-2 PLANE_IN nor a LOOKUP");
    if ((s.flags & EG_SLOT_GATHER) && (s.flags & (EG_SLOT_SHARED | EG_SLOT_PARAM_PLANE)))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + named + " is GATHER (it varies along sample axes) and SHARED or PARAM_PLANE (it has none)");
    if ((s.flags & EG_SLOT_SHARED) && s.role != EG_ROLE_LOOKUP)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + named + " is SHARED but not a LOOKUP");
    if ((s.flags & EG_SLOT_PARAM_PLANE) && s.role != EG_ROLE_LOOKUP)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + named + " is PARAM_PLANE but not a LOOKUP");
    if (s.n_gather < 0 || (s.n_gather > 0 && (s.gather == nullptr || !(s.flags & EG_SLOT_GATHER))))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + named + " n_gather " + std::to_string(s.n_gather) +
               " without a gather pattern on a GATHER slot");
    if (s.role < EG_ROLE_MUTABLE || s.role > EG_ROLE_EXTENT)
        refuse(EG_NOT_WRITTEN, named + ": unknown role " + std::to_string(s.role));
    if (s.dtype < EG_DTYPE_REAL || s.dtype > EG_DTYPE_UINT64)
        refuse(EG_NOT_WRITTEN, named + ": unknown dtype " + std::to_string(s.dtype));
    if (s.dtype == EG_DTYPE_UINT64 && (s.role == EG_ROLE_UNIFORM || s.role == EG_ROLE_TERMINATED))    // uint64 is a plane row
        refuse(EG_NOT_WRITTEN, named + ": a UINT64 " + (s.role == EG_ROLE_UNIFORM ? "uniform" : "mask") +
               " is not written: a UINT64 slot is a plane of sample numbers or the sample count");
    if (s.dtype == EG_DTYPE_UINT64 && s.role != EG_ROLE_NSAMPLES && address_bytes != 8)    // a sample number is the unit's index width
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + named + ": a UINT64 plane holds a sample number of a unit of 8-byte "
               "addresses, and this unit's addresses are " + std::to_string(address_bytes) + " bytes");
    if (s.rank < 0 || (s.rank > 0 && s.shape == nullptr))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + named + " rank " +
               std::to_string(s.rank));
    const bool plane = s.role == EG_ROLE_MUTABLE || s.role == EG_ROLE_PLANE_IN || s.role == EG_ROLE_OUT;
    if (!plane && s.role != EG_ROLE_UNIFORM && s.role != EG_ROLE_TERMINATED
        && s.role != EG_ROLE_LOOKUP && s.role != EG_ROLE_PLANE_OUT
        && s.role != EG_ROLE_NSAMPLES && s.role != EG_ROLE_EXTENT
        && s.role != EG_ROLE_WIDE_IN)
        refuse(EG_NOT_WRITTEN,
            named + ": role " + std::to_string(s.role)
                + " is not written yet (this build binds "
                  "MUTABLE, PLANE_IN, OUT, WIDE_IN, "
                  "PLANE_OUT, LOOKUP, UNIFORM, NSAMPLES, EXTENT and "
                  "TERMINATED)");
    if (s.rank != 0 && !plane && !(s.flags & EG_SLOT_SHARED) && s.role != EG_ROLE_LOOKUP && s.role != EG_ROLE_PLANE_OUT)
        refuse(EG_NOT_WRITTEN, named + ": a slot of rank > 0 outside the plane roles is not written yet");
    if ((s.flags & EG_SLOT_ZEROED) && s.role != EG_ROLE_PLANE_OUT)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + named + " states EG_SLOT_ZEROED, which only a PLANE_OUT slot may");
    if (s.role == EG_ROLE_NSAMPLES && s.dtype != (address_bytes == 8 ? EG_DTYPE_UINT64 : EG_DTYPE_UINT32))    // the unit's address type
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + named + ": the sample count of a unit of " + std::to_string(address_bytes) +
               "-byte addresses is " + (address_bytes == 8 ? "UINT64" : "UINT32") + ", its address type");
    if (s.role == EG_ROLE_EXTENT && s.dtype != EG_DTYPE_INT64)
        refuse(EG_NOT_WRITTEN,
            named
                + ": an EXTENT slot of a dtype other than INT64 is not "
                  "written");
    if (s.role == EG_ROLE_TERMINATED && (s.dtype == EG_DTYPE_REAL || s.dtype == EG_DTYPE_EMULATED_PARTIAL))
        refuse(EG_NOT_WRITTEN, named + ": a TERMINATED mask of a floating dtype is not written (BOOL, INT32, UINT32 "
               "and INT64 are)");
    if (s.dtype == EG_DTYPE_EMULATED_PARTIAL && s.role != EG_ROLE_MUTABLE && s.role != EG_ROLE_PLANE_IN && s.role != EG_ROLE_PLANE_OUT)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + named + " states EMULATED_PARTIAL, which only a plane holds");
    SlotFacts facts;
    facts.role = s.role;
    facts.dtype = s.dtype;
    facts.name = s.name ? s.name : "";
    facts.like = s.like_slot;
    facts.rank = s.rank;
    for (int i = 0; i < s.rank; ++i) {
        if (s.shape[i] < 1)
            refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + named + " extent " + std::to_string(s.shape[i]));
        facts.shape.push_back(s.shape[i]);
    }
    facts.mirror = s.role == EG_ROLE_OUT || ((s.role == EG_ROLE_MUTABLE || s.role == EG_ROLE_PLANE_IN) && s.rank > 0);
    facts.gathered = (s.flags & EG_SLOT_GATHER) != 0;
    facts.shared = (s.flags & EG_SLOT_SHARED) != 0;
    facts.param_plane = (s.flags & EG_SLOT_PARAM_PLANE) != 0;
    facts.zeroed = (s.flags & EG_SLOT_ZEROED) != 0;
    if (facts.gathered) facts.keep.assign(s.gather, s.gather + s.n_gather);
    return facts;
}

/** @brief Copy a measured table of steps_reverse AUTO (NULL: none); every row's width and K are >= 1. */
StepsTable read_steps_table(const eg_unit_steps_table* in, const std::string& what) {
    StepsTable out;
    if (in == nullptr) return out;
    const eg_unit_steps_table t = read_record(in, what);
    if (t.regime != EG_REGIME_SAMPLES && t.regime != EG_REGIME_PER_RESIDENT)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + what + " regime " + std::to_string(t.regime));
    if (t.n_rows < 0 || (t.n_rows > 0 && (t.widths == nullptr || t.ks == nullptr || t.lo == nullptr || t.hi == nullptr)))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + what + " n_rows " + std::to_string(t.n_rows) + " without its columns");
    out.per_resident = t.regime == EG_REGIME_PER_RESIDENT;
    for (std::int32_t i = 0; i < t.n_rows; ++i) {
        if (t.widths[i] < 1 || t.ks[i] < 1)
            refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + what + " row " + std::to_string(i) + " has a width or K below 1");
        out.rows.push_back({ t.widths[i], t.ks[i], t.lo[i], t.hi[i] });
    }
    return out;
}

/** @brief Check the finish record against the slots and copy it into @p unit; every
 *  LOOKUP slot must be the finished counter (the one LOOKUP eagle makes so far). */
void read_finish(const eg_unit_meta& m, eg_unit_s& unit) {
    const int n_slots = static_cast<int>(unit.slots.size());
    const auto role_of = [&](std::int32_t slot) { return slot >= 0 && slot < n_slots ? unit.slots[slot].role : -1; };
    if (m.finish != nullptr) {
        const eg_unit_finish f
            = read_record(m.finish, "unit '" + unit.name + "' finish");
        const std::string what = "meta that contradicts itself: unit '" + unit.name + "' finish ";
        if (f.flags & ~EG_FINISH_ENTRY_COUNTS)
            refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "' finish: unknown flag bits " + std::to_string(f.flags));
        if (role_of(f.mask_slot) != EG_ROLE_TERMINATED)
            refuse(EG_BAD_REQUEST, what + "mask_slot " + std::to_string(f.mask_slot) + " is not a TERMINATED slot");
        // a count of samples at the width its slot states: a uint32 counter limits the plan (most_samples), a uint64 one is a unit of
        // 8-byte addresses' (read_slot refuses it elsewhere)
        if (role_of(f.counter_slot) != EG_ROLE_LOOKUP ||
            (unit.slots[f.counter_slot].dtype != EG_DTYPE_UINT32 && unit.slots[f.counter_slot].dtype != EG_DTYPE_UINT64))
            refuse(EG_BAD_REQUEST, what + "counter_slot " + std::to_string(f.counter_slot) + " is not a uint32 or uint64 LOOKUP slot (the finished counter)");
        if (f.steps == EG_STEPS_AUTO) {
            if (role_of(f.steps_slot) != EG_ROLE_LOOKUP || !index_dtype(unit.slots[f.steps_slot].dtype) ||
                f.steps_slot == f.counter_slot)
                refuse(EG_BAD_REQUEST, what + "steps_slot " + std::to_string(f.steps_slot) +
                       " is not an int32 or int64 LOOKUP slot (steps AUTO)");
            if (f.steps_max < 1) refuse(EG_BAD_REQUEST, what + "steps_max " + std::to_string(f.steps_max) + " (>= 1 with steps AUTO)");
        } else {
            if (f.steps < 1) refuse(EG_BAD_REQUEST, what + "steps " + std::to_string(f.steps) + " (>= 1 or AUTO)");
            if (f.steps_slot != -1)
                refuse(EG_BAD_REQUEST, what + "steps_slot " + std::to_string(f.steps_slot) + " with fixed steps");
        }
        if (f.n_events < 0) refuse(EG_BAD_REQUEST, what + "n_events " + std::to_string(f.n_events) + " (>= 0)");
        unit.finish = FinishFacts{ true, f.mask_slot, f.counter_slot, f.steps, f.steps_slot, f.steps_max, f.flags,
                                   f.fp64_ops_ir > 0 ? f.fp64_ops_ir : f.step_ops > 0 ? f.step_ops : 0, f.n_events, {}, {} };
    }
}

/** @brief A checked unit (eg_unit_meta.fault_slot): the slot must be the SHARED int64 LOOKUP of two cells the door makes, and no slot another record owns. */
void read_fault(const eg_unit_meta& m, eg_unit_s& unit) {
    if ((m.flags & EG_UNIT_CHECKED) == 0) return;
    const int n_slots = static_cast<int>(unit.slots.size());
    const std::string what = "meta that contradicts itself: unit '" + unit.name + "' fault_slot " + std::to_string(m.fault_slot);
    if (m.fault_slot < 0 || m.fault_slot >= n_slots) refuse(EG_BAD_REQUEST, what + " names no slot (the unit has " + std::to_string(n_slots) + ")");
    SlotFacts& s = unit.slots[static_cast<std::size_t>(m.fault_slot)];
    if (s.role != EG_ROLE_LOOKUP || s.dtype != EG_DTYPE_INT64 || !s.shared || s.rank != 1 || s.shape.front() != 2 || s.gathered || s.param_plane)
        refuse(EG_BAD_REQUEST, what + " ('" + s.name + "') is not a SHARED int64 LOOKUP of 2 cells (slot ordinal, index)");
    if (s.made || s.like != -1 || (unit.finish.present && (m.fault_slot == unit.finish.counter_slot || m.fault_slot == unit.finish.steps_slot || m.fault_slot == unit.finish.mask_slot)))
        refuse(EG_BAD_REQUEST, what + " ('" + s.name + "') is a slot another record of the unit already owns");
    s.made = true;    // eagle's own cell: a caller binding is refused by name
    unit.fault_slot = m.fault_slot;
}

/** @brief Read the companions and cells of @p body: the slots eagle makes, the fold entries and the rows' fold. */
void read_made(const eg_unit_body& body, eg_unit_s& unit) {
    const std::string who = "meta that contradicts itself: unit '" + unit.name + "' ";
    const std::int32_t n = static_cast<std::int32_t>(unit.slots.size());
    const auto accum = [&](std::int32_t slot, const char* what) -> SlotFacts& {
        if (slot < 0 || slot >= n || !zeroed_out(unit.slots[slot]) || unit.slots[slot].dtype != EG_DTYPE_REAL)
            refuse(EG_BAD_REQUEST, who + what + " slot " + std::to_string(slot) + " is not a float zeroed PLANE_OUT slot");
        return unit.slots[slot];
    };
    if (body.n_companions < 0 || (body.n_companions > 0 && body.companions == nullptr) || body.n_cells < 0 ||
        (body.n_cells > 0 && body.cells == nullptr))
        refuse(EG_BAD_REQUEST, who + "counts a companion or cell list it does not carry");
    for (int i = 0; i < body.n_companions; ++i) {
        const eg_unit_companion c = read_record(
            body.companions[i], "unit '" + unit.name + "' companion");
        SlotFacts& comp = accum(c.slot, "companion");
        accum(c.target_slot, "companion target");
        if (c.slot == c.target_slot || comp.made)
            refuse(EG_BAD_REQUEST, who + "companion slot " + std::to_string(c.slot) + " is its own target or listed twice");
        comp.made = true;
        unit.companions.push_back({ c.slot, c.target_slot, nullptr, "", 0 });
    }
    if (body.n_cells > 0 && (unit.stages.empty() || body.cell_row != 0)) {    // a split unit's cells have no rows of its own: its stages state theirs
        if (body.cell_row < 1) refuse(EG_BAD_REQUEST, who + "cell_row " + std::to_string(body.cell_row) + " with cells");
        unit.cell_row = body.cell_row;
    }
    for (int i = 0; i < body.n_cells; ++i) {
        const eg_unit_cell cell
            = read_record(body.cells[i], "unit '" + unit.name + "' cell");
        const std::string name = cell.name ? cell.name : "?";
        if (cell.op != EG_REDUCE_SUM && cell.op != EG_REDUCE_MAX && cell.op != EG_REDUCE_MIN)
            refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': cell '" + name + "' folds with op " + std::to_string(cell.op) +
                   ", which is not written (SUM, MAX and MIN are)");
        if (cell.slots == nullptr && !unit.stages.empty() && cell.columns >= 1) {    // a split unit's cell: its stages own the rows
            unit.source_cells.push_back(name);
            continue;
        }
        if (cell.columns < 1 || cell.slots == nullptr)
            refuse(EG_BAD_REQUEST, who + "cell '" + name + "' has " + std::to_string(cell.columns) + " columns and no row slots");
        if (cell.op == EG_REDUCE_SUM && cell.comp_slots == nullptr)
            refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': the cell '" + name + "' sums, and the cell's compensation slot is not stated in the unit meta (comp_slots is NULL)");
        if (cell.position != 0 && (cell.op == EG_REDUCE_SUM || cell.comp_slots == nullptr))
            refuse(EG_BAD_REQUEST, who + "cell '" + name + "' takes a position, which needs a MAX or MIN fold and the rows of the winners' indices (comp_slots)");
        for (int c = 0; c < cell.columns; ++c) {
            SlotFacts& row = accum(cell.slots[c], "cell");
            if (row.made || row.cell) refuse(EG_BAD_REQUEST, who + "cell slot " + std::to_string(cell.slots[c]) + " is listed twice");
            std::int32_t comp = -1;
            if (cell.comp_slots != nullptr) {
                comp = cell.comp_slots[c];
                SlotFacts& cs = accum(comp, "cell compensation");
                if (cs.made || cs.cell || comp == cell.slots[c]) refuse(EG_BAD_REQUEST, who + "cell compensation slot " + std::to_string(comp) + " is listed twice");
                cs.made = true;
            }
            row.cell = true;
            unit.cells.push_back({ cell.slots[c], cell.op, comp, cell.position != 0, name });
        }
    }
}

/** @brief Check the dispatch groups of the unit and keep them. PREDICATED and SWITCH run as plain kernels; AUTO runs fused over mix counters eagle makes
 *  unless the caller binds some; a SEGMENTED group is a branch unit's record (it names the group's units, resolved against deps by
 *  resolve_segmented) or a classify unit's record (its class slot). */
void read_dispatch(const eg_unit_body& body, eg_unit_s& unit) {
    const std::string who = "meta that contradicts itself: unit '" + unit.name + "' ";
    if (body.n_dispatches < 0 || (body.n_dispatches > 0 && body.dispatches == nullptr))
        refuse(EG_BAD_REQUEST, who + "n_dispatches " + std::to_string(body.n_dispatches));
    const auto slot_is = [&](std::int32_t slot, bool written, std::int32_t dtype) {
        if (slot < 0 || slot >= static_cast<std::int32_t>(unit.slots.size())) return false;
        const SlotFacts& s = unit.slots[static_cast<std::size_t>(slot)];
        const bool role = written ? (s.role == EG_ROLE_MUTABLE || s.role == EG_ROLE_OUT) : s.role == EG_ROLE_LOOKUP;
        return role && s.dtype == dtype && s.rank == 0;
    };
    const auto class_slot_is = [&](std::int32_t slot) {    // a class plane: per sample, written, in an index width the unit states
        return slot_is(slot, true, EG_DTYPE_INT32) || slot_is(slot, true, EG_DTYPE_INT64);
    };
    const auto ref_of = [](const eg_unit_ref* r) {
        RefFacts f;
        f.name = r->name != nullptr ? r->name : "";
        std::memcpy(f.digest.data(), r->digest, EG_DIGEST_BYTES);
        return f;
    };
    for (int i = 0; i < body.n_dispatches; ++i) {
        const eg_unit_dispatch d = read_record(
            body.dispatches[i], "unit '" + unit.name + "' dispatch");
        if (d.name == nullptr) refuse(EG_BAD_REQUEST, who + "has a dispatch group without a name");
        const std::string group = d.name;
        const std::string at = who + "dispatch group '" + group + "' ";
        const bool plain = d.strategy == EG_DISPATCH_PREDICATED || d.strategy == EG_DISPATCH_SWITCH;
        if (!plain && d.strategy != EG_DISPATCH_SEGMENTED && d.strategy != EG_DISPATCH_AUTO)
            refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': dispatch group '" + group + "' has strategy " + std::to_string(d.strategy) +
                   ", which is not written");
        const bool seg = d.strategy == EG_DISPATCH_SEGMENTED;
        if (d.k < 2) refuse(EG_BAD_REQUEST, at + "has k " + std::to_string(d.k) + ", a group has at least 2 branches");
        const bool automatic = d.strategy == EG_DISPATCH_AUTO;
        if (automatic) {    // an AUTO group may name the segmented set it can run as: its branch units and its classify unit, both or neither
            if (d.sweep != nullptr) refuse(EG_BAD_REQUEST, at + "is AUTO with a sweep: a dynamic selector runs fused");
            if ((d.branches != nullptr) != (d.classify != nullptr))
                refuse(EG_BAD_REQUEST, at + "is AUTO and names " + (d.branches != nullptr ? "branches" : "a classify unit") + " without " +
                       (d.branches != nullptr ? "a classify unit" : "branches"));
            if (d.branches != nullptr && d.branch_costs == nullptr)
                refuse(EG_BAD_REQUEST, at + "names its segmented set but states no branch costs: the choice cannot be priced");
        } else if (!seg && (d.branches != nullptr || d.sweep != nullptr)) {
            refuse(EG_BAD_REQUEST, at + "names branches or a sweep and is not SEGMENTED");
        }
        const bool cls_record = seg && d.branches == nullptr && d.classify == nullptr && d.sweep == nullptr && d.stale_slot == -1 &&
                                d.offsets_slot == -1 && d.class_slot != -1;
        if (seg && !cls_record && !((d.stale_slot == -1 && d.classify != nullptr && d.sweep == nullptr) ||
                                    (d.stale_slot != -1 && d.classify == nullptr && d.sweep != nullptr)))
            refuse(EG_BAD_REQUEST, at + "is SEGMENTED with neither a static selector (no stale slot, a classify "
                   "unit, no sweep) nor a dynamic one (a stale slot and a sweep, no classify unit)");
        if ((d.mix_slot != -1) != (d.strategy == EG_DISPATCH_AUTO))
            refuse(EG_BAD_REQUEST, at + "has a mix slot unless it is AUTO, and AUTO has one");
        if (!seg && (d.class_slot != -1 || d.stale_slot != -1 || d.offsets_slot != -1 || (d.classify != nullptr && !automatic)))
            refuse(EG_BAD_REQUEST, at + "names SEGMENTED members and is not SEGMENTED");
        if (d.mix_slot != -1 && !slot_is(d.mix_slot, false, EG_DTYPE_UINT32))
            refuse(EG_BAD_REQUEST, at + "mix slot " + std::to_string(d.mix_slot) + " is not a uint32 LOOKUP slot");
        DispatchFacts f;
        f.strategy = d.strategy, f.k = d.k, f.mix = d.mix_slot, f.name = group;
        if (automatic && d.branches != nullptr) {
            for (std::int32_t j = 0; j < d.k; ++j) {
                if (d.branches[j] == nullptr || d.branches[j]->name == nullptr || d.branch_costs[j] == nullptr)
                    refuse(EG_BAD_REQUEST, at + "names a branch " + std::to_string(j) + " without a unit or a cost");
                f.branches.push_back(ref_of(d.branches[j]));
                f.costs.push_back(read_record(
                    d.branch_costs[j], "unit '" + unit.name + "' branch cost"));
            }
            f.classify = ref_of(d.classify);
            f.has_classify = true;
            f.names_set = true;
            f.cost_flags = d.cost_flags;
        }
        if (d.strategy == EG_DISPATCH_AUTO) {    // fused; the counters are eagle's unless the caller binds some
            SlotFacts& m = unit.slots[static_cast<std::size_t>(d.mix_slot)];
            m.optional_made = true;
            m.min_elements = d.k;
        }
        if (cls_record) {
            if (!class_slot_is(d.class_slot))
                refuse(EG_BAD_REQUEST, at + "classify record: class slot " + std::to_string(d.class_slot) + " is not a per-sample int32 or int64 MUTABLE or OUT slot");
            unit.slots[static_cast<std::size_t>(d.class_slot)].made = true;
            f.classify_record = true;
            f.cls = d.class_slot;
        } else if (seg) {
            if (d.branches == nullptr) refuse(EG_BAD_REQUEST, at + "is SEGMENTED and names no branches (k refs)");
            for (std::int32_t j = 0; j < d.k; ++j) {
                if (d.branches[j] == nullptr || d.branches[j]->name == nullptr) refuse(EG_BAD_REQUEST, at + "names a branch " + std::to_string(j) + " without a unit");
                f.branches.push_back(ref_of(d.branches[j]));
            }
            if (!slot_is(d.offsets_slot, false, EG_DTYPE_INT64))
                refuse(EG_BAD_REQUEST, at + "offsets slot " + std::to_string(d.offsets_slot) + " is not an int64 LOOKUP slot");
            const bool dynamic = d.stale_slot != -1;
            if (dynamic) {
                if (!class_slot_is(d.class_slot))
                    refuse(EG_BAD_REQUEST, at + "class slot " + std::to_string(d.class_slot) + " is not a per-sample int32 or int64 MUTABLE or OUT slot");
                if (!slot_is(d.stale_slot, true, EG_DTYPE_BOOL))
                    refuse(EG_BAD_REQUEST, at + "stale slot " + std::to_string(d.stale_slot) + " is not a per-sample bool MUTABLE or OUT slot");
                if (d.class_slot == d.stale_slot || d.class_slot == d.offsets_slot)
                    refuse(EG_BAD_REQUEST, at + "gives one slot two of its class, stale and offsets planes");
                unit.slots[static_cast<std::size_t>(d.class_slot)].made = true;
                unit.slots[static_cast<std::size_t>(d.stale_slot)].made = true;
                f.has_sweep = true;
                f.sweep = ref_of(d.sweep);
            } else {
                if (d.class_slot != -1) refuse(EG_BAD_REQUEST, at + "has a static selector and a class slot (the classify unit owns it)");
                f.has_classify = true;
                f.classify = ref_of(d.classify);
            }
            unit.slots[static_cast<std::size_t>(d.offsets_slot)].made = true;
            f.branch_record = true;
            f.cls = d.class_slot, f.stale = d.stale_slot, f.offsets = d.offsets_slot;
        }
        unit.dispatches.push_back(std::move(f));
    }
    for (const DispatchFacts& f : unit.dispatches)
        if ((f.branch_record || f.classify_record) && unit.dispatches.size() > 1)
            refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': a SEGMENTED dispatch group beside a second dispatch group is not written");
}

/** @brief Copy and check the keyed table of the body: the keys a block sum or a KEY team plane runs over. A record names no plane of its own here:
 *  whether eagle makes one is decided where the stages are joined. */
void read_keyed(const eg_unit_body& body, eg_unit_s& unit) {
    const std::string who = "meta that contradicts itself: unit '" + unit.name + "' ";
    if (body.n_keyed < 0 || (body.n_keyed > 0 && body.keyed == nullptr)) refuse(EG_BAD_REQUEST, who + "n_keyed " + std::to_string(body.n_keyed));
    for (int i = 0; i < body.n_keyed; ++i) {
        const eg_unit_keyed k
            = read_record(body.keyed[i], "unit '" + unit.name + "' keyed");
        const std::string at = who + "keyed record " + std::to_string(i);
        if (k.name == nullptr) refuse(EG_BAD_REQUEST, at + " has no name");
        if (k.n_axes < 0 || (k.n_axes > 0 && k.axis_extents == nullptr)) refuse(EG_BAD_REQUEST, at + " n_axes " + std::to_string(k.n_axes));
        if (k.width < 1) refuse(EG_BAD_REQUEST, at + " width " + std::to_string(k.width));
        KeyedFacts f;
        f.width = k.width;
        f.name = k.name;
        for (int a = 0; a < k.n_axes; ++a) {
            if (k.axis_extents[a] < 1 && k.axis_extents[a] != -1) refuse(EG_BAD_REQUEST, at + " extent " + std::to_string(k.axis_extents[a]));
            f.extents.push_back(k.axis_extents[a]);
        }
        unit.keyed.push_back(std::move(f));
    }
}

/** @brief Copy and check the team planes of the body (a split unit's scratch). Only the planes a host plan makes are written. */
void read_team_planes(const eg_unit_body& body, eg_unit_s& unit) {
    const std::string who = "meta that contradicts itself: unit '" + unit.name + "' ";
    if (body.n_team_planes < 0 || (body.n_team_planes > 0 && body.team_planes == nullptr))
        refuse(EG_BAD_REQUEST, who + "n_team_planes " + std::to_string(body.n_team_planes));
    unit.scatter_chunks = std::max<std::int64_t>(0, body.scatter_chunks);
    for (int i = 0; i < body.n_team_planes; ++i) {
        const eg_unit_team_plane t = read_record(
            body.team_planes[i], "unit '" + unit.name + "' team plane");
        if (t.name == nullptr) refuse(EG_BAD_REQUEST, who + "has a team plane without a name");
        const std::string name = t.name;
        const std::string at = "unit '" + unit.name + "': team plane '" + name + "'";
        if (t.dtype != EG_DTYPE_REAL && t.dtype != EG_DTYPE_INT32
            && t.dtype != EG_DTYPE_EMULATED_PARTIAL
            && t.dtype != EG_DTYPE_UINT32 && t.dtype != EG_DTYPE_UINT64
            && t.dtype != EG_DTYPE_BOOL && t.dtype != EG_DTYPE_INT64)
            refuse(EG_BAD_REQUEST, who + "team plane '" + name + "' has dtype " + std::to_string(t.dtype));
        if (t.fill_promised != 0
            && (t.dtype == EG_DTYPE_BOOL
                || t.dtype == EG_DTYPE_INT64)) // a held value's plane: zeroed
                                               // once, never refilled
            refuse(EG_NOT_WRITTEN,
                at
                    + " is a BOOL or INT64 plane with a promised fill, which "
                      "is not written");
        if (t.dtype == EG_DTYPE_UINT64 && unit.address_bytes != 8)    // a sample number is the unit's index width
            refuse(EG_BAD_REQUEST, who + "team plane '" + name + "': a UINT64 plane holds a sample number of a unit of 8-byte addresses, and this unit's "
                   "addresses are " + std::to_string(unit.address_bytes) + " bytes");
        if (t.fill_promised != 0 && t.wide == EG_WIDE_NONE && (t.dtype == EG_DTYPE_UINT32 || t.dtype == EG_DTYPE_UINT64) &&
            (t.fill < -1 || (t.dtype == EG_DTYPE_UINT32 && t.fill > std::int64_t{ std::numeric_limits<std::uint32_t>::max() })))
            refuse(EG_BAD_REQUEST, who + "team plane '" + name + "' of unsigned dtype " + std::to_string(t.dtype) + " has fill " + std::to_string(t.fill) +
                   ": an unsigned fill is -1 (all ones) or a value of the plane's width");
        if (t.dtype == EG_DTYPE_EMULATED_PARTIAL && (unit.precision != EG_PRECISION_EMULATED || (t.fill_promised != 0 && t.fill != 0)))
            refuse(EG_BAD_REQUEST, who + "team plane '" + name + "' holds EMULATED_PARTIAL elements, which only an emulated unit has, with no fill but zero");
        if (t.unit < EG_UNIT_SAMPLE || t.unit > EG_UNIT_ONCE || t.layout < EG_LAYOUT_FLAT || t.layout > EG_LAYOUT_PLANE_MAJOR)
            refuse(EG_NOT_WRITTEN, at + " has an unknown unit or layout");
        if (t.wide == 1) refuse(EG_BAD_REQUEST, who + "team plane '" + name + "' is wide value 1, which is retired (a placed wide value is WARP_TILED)");
        if (t.wide != EG_WIDE_NONE && t.wide != EG_WIDE_WARP_TILED) refuse(EG_NOT_WRITTEN, at + " has an unknown wide layout " + std::to_string(t.wide));
        if (t.size < 1) refuse(EG_BAD_REQUEST, who + "team plane '" + name + "' size " + std::to_string(t.size));
        if (t.unit == EG_UNIT_TARGET) {
            if (t.target_slot < 0 || t.target_slot >= static_cast<std::int32_t>(unit.slots.size()))
                refuse(EG_BAD_REQUEST, who + "team plane '" + name + "' has TARGET units and target_slot " + std::to_string(t.target_slot) + ", outside the " +
                       std::to_string(unit.slots.size()) + " slots of the unit");
            if (t.target_stage != -1) refuse(EG_NOT_WRITTEN, at + " has TARGET units whose target is a slot of the unit of stage " + std::to_string(t.target_stage) + ", which is not written");
            if (body.scatter_chunks < 1) refuse(EG_BAD_REQUEST, who + "has TARGET units and no chunk cap (scatter_chunks " + std::to_string(body.scatter_chunks) + ")");
        }
        if (t.unit == EG_UNIT_KEY && (t.keyed < 0 || t.keyed >= static_cast<std::int32_t>(unit.keyed.size())))
            refuse(EG_BAD_REQUEST, who + "team plane '" + name + "' has KEY units and keyed " + std::to_string(t.keyed) + ", outside the keyed table of " +
                   std::to_string(unit.keyed.size()));
        unit.team_planes.push_back({ t.dtype, t.unit, t.layout, t.wide, t.size, t.fill, t.fill_promised != 0, name, t.unit == EG_UNIT_KEY ? t.keyed : -1,
                                     t.unit == EG_UNIT_TARGET ? t.target_slot : -1 });
    }
}

/** @brief A unit without stages: join each of its team planes to the one slot
 * of its name, and mark that slot eagle's. Such a plane is the unit's own
 * per-sample scratch, bound into its argument list at plan creation; only a
 * split unit's stages take the planes of other units, refills, or one slice for
 * more than one sample. */
void join_whole_scratch(eg_unit_s& unit)
{
    const std::string who
        = "meta that contradicts itself: unit '" + unit.name + "' ";
    for (std::size_t k = 0; k < unit.team_planes.size(); ++k) {
        const TeamPlaneFacts& t = unit.team_planes[k];
        const std::string at    = "unit '" + unit.name
            + "' has no stages and the team plane '" + t.name + "'";
        if (t.unit != EG_UNIT_SAMPLE)
            refuse(EG_BAD_REQUEST,
                who + "has no stages and the team plane '" + t.name
                    + "' of KEY, TARGET or ONCE units: a unit without stages "
                      "holds one slice per sample");
        if (t.fill_promised)
            refuse(EG_BAD_REQUEST,
                who + "has no stages and the team plane '" + t.name
                    + "' promises a fill: only a split unit's stages refill");
        if (t.wide != EG_WIDE_NONE)
            refuse(EG_NOT_WRITTEN,
                at + " is a placed wide value, which is not written");
        std::int32_t joined = -1;
        for (std::size_t j = 0; j < unit.slots.size(); ++j)
            if (unit.slots[j].name == t.name) {
                if (joined >= 0)
                    refuse(EG_BAD_REQUEST,
                        who + "has two slots named '" + t.name
                            + "', the name of its team plane");
                joined = static_cast<std::int32_t>(j);
            }
        if (joined < 0)
            refuse(EG_BAD_REQUEST,
                who + "has no stages and the team plane '" + t.name
                    + "' joins no slot of that name");
        SlotFacts& sl = unit.slots[static_cast<std::size_t>(joined)];
        if (sl.role != EG_ROLE_LOOKUP || sl.dtype != t.dtype || sl.made
            || sl.like != -1)
            refuse(EG_BAD_REQUEST,
                who + "slot '" + sl.name
                    + "' joins its team plane and is not a LOOKUP slot of the "
                      "plane's dtype that eagle "
                      "makes nothing else for");
        if (sl.rank > 0) { // a vector slot reads the plane's slice as its
                           // components: the widths must agree
            std::int64_t width = 1;
            for (std::int64_t e : sl.shape)
                width *= e;
            if (width != t.size)
                refuse(EG_BAD_REQUEST,
                    who + "slot '" + sl.name + "' has " + std::to_string(width)
                        + " components but the team plane it joins has size "
                        + std::to_string(t.size));
        }
        sl.made          = true;
        sl.scratch_plane = static_cast<std::int32_t>(k);
    }
}

/** @brief Copy the stages of a split unit and check their records; the units are resolved against deps by unit_load. */
void read_stages(const eg_unit_meta& m, eg_unit_s& unit) {
    for (int i = 0; i < m.n_stages; ++i) {
        const std::string at = "unit '" + unit.name + "' stage " + std::to_string(i);
        const eg_unit_stage st = read_record(m.stages[i], at);
        if (st.unit == nullptr || st.unit->name == nullptr) refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " names no unit");
        if (st.n_cells_in < 0 || st.n_cells_out < 0 || (st.n_cells_in > 0 && st.cells_in == nullptr) || (st.n_cells_out > 0 && st.cells_out == nullptr))
            refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " counts cells it does not carry");
        StageFacts f;
        for (int k = 0; k < st.n_cells_in; ++k) f.cells_in.push_back(st.cells_in[k] ? st.cells_in[k] : "?");
        for (int k = 0; k < st.n_cells_out; ++k) f.cells_out.push_back(st.cells_out[k] ? st.cells_out[k] : "?");
        if (st.space < EG_STAGE_SAMPLES || st.space > EG_STAGE_KEYS) refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " has the space " + std::to_string(st.space));
        if (st.space != EG_STAGE_SAMPLES && st.team != nullptr) refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " ranges over the " + (st.space == EG_STAGE_RUN ? "run" : "keys") + " and has a team");
        f.space = st.space;
        if (st.space == EG_STAGE_KEYS) f.keyed = st.keyed;    // checked against the keyed table once the body is read
        f.ref_name = st.unit->name;
        std::memcpy(f.ref_digest.data(), st.unit->digest, EG_DIGEST_BYTES);
        if (st.team != nullptr) {
            const eg_unit_team t = read_record(st.team, at + " team");
            if (t.grid < EG_GRID_LANES || t.grid > EG_GRID_TARGETS) refuse(EG_NOT_WRITTEN, at + ": unknown team grid " + std::to_string(t.grid));
            if (t.threads < 1 || t.warps < 1 || t.lanes < 1 || t.groups < 1)
                refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " team has threads/warps/lanes/groups below 1");
            f.team = true;
            f.grid = t.grid, f.threads = t.threads, f.warps = t.warps, f.lanes = t.lanes, f.groups = t.groups;
            if (t.grid == EG_GRID_KEYS) f.keyed = t.keyed;    // checked against the keyed table once the body is read
            if (t.grid == EG_GRID_CHUNKS || t.grid == EG_GRID_TARGETS) {    // checked against the slots and the team planes once the body is read
                if (t.of_stage != -1) refuse(EG_NOT_WRITTEN, at + ": a team of grid " + std::string(t.grid == EG_GRID_CHUNKS ? "CHUNKS" : "TARGETS") +
                                                                " into a slot of the unit of stage " + std::to_string(t.of_stage) + " is not written");
                f.of_slot = t.of_slot;
                if (t.grid == EG_GRID_CHUNKS) f.status_plane = t.status_plane;
            }
        }
        unit.stages.push_back(std::move(f));
    }
}

/** @brief Check the body and launch records and copy the slot facts into @p unit. */
void read_body(const eg_unit_meta& m, eg_unit_s& unit) {
    const eg_unit_body body
        = read_record(m.body, "unit '" + unit.name + "' body");
    if (body.access < EG_ACCESS_SAMPLE_LOCAL || body.access > EG_ACCESS_CROSS_SAMPLE_WRITE)
        refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': unknown access " + std::to_string(body.access));
    unit.access = body.access;
    read_keyed(body, unit);
    if (body.n_slots < 0 || (body.n_slots > 0 && body.slots == nullptr))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' n_slots " +
               std::to_string(body.n_slots));
    for (int i = 0; i < body.n_slots; ++i) unit.slots.push_back(read_slot(body.slots[i], unit.name, i, unit.address_bytes));
    for (int i = 0; i < body.n_slots; ++i) {    // a plane sized like another slot's: that slot is a LOOKUP of this unit
        const SlotFacts& s = unit.slots[static_cast<std::size_t>(i)];
        if (s.like == -1) continue;
        const std::string at = "meta that contradicts itself: unit '" + unit.name + "' slot " + std::to_string(i) + " ('" + s.name + "') like_slot " + std::to_string(s.like);
        if (s.like < 0 || s.like >= body.n_slots) refuse(EG_BAD_REQUEST, at + " names no slot (the unit has " + std::to_string(body.n_slots) + ")");
        const SlotFacts& l = unit.slots[static_cast<std::size_t>(s.like)];
        if (l.role != EG_ROLE_LOOKUP) refuse(EG_BAD_REQUEST, at + " names slot '" + l.name + "', role " + std::to_string(l.role) + ", which is not a LOOKUP");
    }
    read_made(body, unit);
    read_dispatch(body, unit);
    read_team_planes(body, unit);
    if (unit.stages.empty())
        join_whole_scratch(unit); // eagle's slots before the finish and derived
                                  // records name slots
    read_finish(m, unit);
    read_fault(m, unit);
    if (m.launch == nullptr) return;
    const eg_unit_launch launch
        = read_record(m.launch, "unit '" + unit.name + "' launch");
    if (launch.block < 0)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' block " + std::to_string(launch.block));
    unit.block = launch.block;
    if (launch.index_map_slot != -1 && launch.index_count_slot == -1)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' names an index map without its count");
    if (launch.index_count_slot != -1) {
        const auto lookup = [&](std::int32_t slot, bool wide_ok, std::int32_t dtype, const char* what) {
            if (slot < 0 || slot >= static_cast<std::int32_t>(unit.slots.size()) ||
                unit.slots[slot].role != EG_ROLE_LOOKUP ||
                !(unit.slots[slot].dtype == dtype || (wide_ok && unit.slots[slot].dtype == EG_DTYPE_INT64)))
                refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' " + what + " slot " +
                       std::to_string(slot) + " is not a LOOKUP slot of its dtype");
        };
        lookup(launch.index_count_slot, false, EG_DTYPE_UINT32, "index count");
        if (launch.index_map_slot != -1) lookup(launch.index_map_slot, true, EG_DTYPE_INT32, "index map");
        if (launch.active_map_slot != -1)
            refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': an index set and an active set in one unit is not written");
        if (launch.group > 1)
            refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': an index set over groups of lanes is not written yet");
        unit.index_map_slot = launch.index_map_slot;
        unit.index_count_slot = launch.index_count_slot;
    }
    if ((launch.active_map_slot == -1) != (launch.active_count_slot == -1))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name +
               "' names an active map without its count (or the count without the map)");
    if (launch.active_map_slot != -1) {
        const auto lookup = [&](std::int32_t slot, std::int32_t dtype, const char* what) {
            if (slot < 0 || slot >= static_cast<std::int32_t>(unit.slots.size()) ||
                unit.slots[slot].role != EG_ROLE_LOOKUP || unit.slots[slot].dtype != dtype)
                refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' " + what +
                       " slot " + std::to_string(slot) + " is not a LOOKUP slot of its dtype");
        };
        lookup(launch.active_map_slot, EG_DTYPE_INT32, "active map");
        lookup(launch.active_count_slot, EG_DTYPE_UINT32, "active count");
        if (launch.active_map_slot == launch.active_count_slot || launch.active_map_slot == unit.finish.counter_slot ||
            launch.active_count_slot == unit.finish.counter_slot)
            refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name +
                   "' gives one slot two of the finished counter, the active map and the active count");
        if (launch.group < 1)
            refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' group " + std::to_string(launch.group));
        unit.group = launch.group;
        unit.active_map_slot = launch.active_map_slot;
        unit.active_count_slot = launch.active_count_slot;
    }
    if (unit.index_map_slot >= 0 && unit.fault_slot < 0)
        refuse(EG_BAD_REQUEST,
            "unit '" + unit.name + "' reads a lookup set (index map slot "
                + std::to_string(unit.index_map_slot)
                + ") the caller binds, and its generated map read is not "
                  "range-checked: build it checked (EG_UNIT_CHECKED with a "
                  "fault_slot)");
    if (unit.fault_slot >= 0) {    // the fault cell is the door's own: no launch record may name it
        const std::pair<std::int32_t, const char*> named[] = { { launch.active_map_slot, "active map" }, { launch.active_count_slot, "active count" },
                                                               { launch.index_map_slot, "index map" }, { launch.index_count_slot, "index count" } };
        for (const auto& slot : named)
            if (slot.first == unit.fault_slot)
                refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' fault_slot " + std::to_string(unit.fault_slot) + " is also its " + slot.second + " slot");
    }
    if (launch.n_sample_axes < 0 || (launch.n_sample_axes > 0 && launch.sample_extents == nullptr))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' n_sample_axes " +
               std::to_string(launch.n_sample_axes) + " without sample_extents");
    for (int i = 0; i < launch.n_sample_axes; ++i)
        unit.sample_extents.push_back(launch.sample_extents[i]);
    for (std::size_t k = 0; k < unit.slots.size(); ++k) {
        const SlotFacts& f = unit.slots[k];
        if (!f.gathered || launch.n_sample_axes == 0) continue;
        if (f.keep.empty())
            refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' slot " + std::to_string(k) + " ('" + f.name +
                   "') is gathered without its sample mask: state which of the launch's " + std::to_string(launch.n_sample_axes) + " sample axes it varies along");
        if (static_cast<std::int32_t>(f.keep.size()) != launch.n_sample_axes)
            refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' slot '" + f.name +
                   "' has a gather pattern of " + std::to_string(f.keep.size()) + " axes, the launch has " +
                   std::to_string(launch.n_sample_axes));
    }
    if (launch.n_plane_axes < 0 || (launch.n_plane_axes > 0 && launch.plane_axes == nullptr))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' n_plane_axes " +
               std::to_string(launch.n_plane_axes) + " without plane_axes");
    for (int i = 0; i < launch.n_plane_axes; ++i) {
        const eg_unit_plane_axes pa = read_record(
            launch.plane_axes[i], "unit '" + unit.name + "' plane axes");
        if (pa.slot < 0 || pa.slot >= static_cast<std::int32_t>(unit.slots.size()) || pa.n_axes < 1 || pa.labels == nullptr ||
            pa.extents == nullptr)
            refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' plane axes of slot " + std::to_string(pa.slot) +
                   " (a slot of the unit, one axis or more, with labels and extents)");
        SlotFacts& f = unit.slots[pa.slot];
        if (f.role != EG_ROLE_PLANE_OUT && f.role != EG_ROLE_PLANE_IN
            && f.role != EG_ROLE_WIDE_IN && f.role != EG_ROLE_LOOKUP)
            refuse(EG_NOT_WRITTEN,
                "unit '" + unit.name + "': named plane axes on slot '" + f.name
                    + "' (not a PLANE_OUT, PLANE_IN, WIDE_IN or LOOKUP slot) "
                      "are not written");
        if (!f.axes.empty())
            refuse(EG_BAD_REQUEST,
                "meta that contradicts itself: unit '" + unit.name
                    + "' states the axes of slot '" + f.name + "' twice");
        for (int a = 0; a < pa.n_axes; ++a) {
            SlotFacts::Axis axis;
            axis.extent = pa.extents[a];
            axis.label  = pa.labels[a] != nullptr ? pa.labels[a] : "";
            // a runtime axis named like a sample axis is that sample axis's extent; an axis that states its own extent never is
            for (int l = 0; axis.extent < 0 && pa.labels[a] != nullptr && launch.sample_labels != nullptr && l < launch.n_sample_axes; ++l)
                if (launch.sample_labels[l] != nullptr && std::strcmp(launch.sample_labels[l], pa.labels[a]) == 0) axis.sample_axis = l;
            if (pa.extent_slots != nullptr
                && pa.extent_slots[a]
                    >= 0) { // the argument that carries a runtime extent
                const std::int32_t at = pa.extent_slots[a];
                if (axis.extent >= 0
                    || at >= static_cast<std::int32_t>(unit.slots.size())
                    || unit.slots[at].role != EG_ROLE_EXTENT)
                    refuse(EG_BAD_REQUEST,
                        "meta that contradicts itself: unit '" + unit.name
                            + "' axis " + std::to_string(a) + " of slot '"
                            + f.name + "' names extent slot "
                            + std::to_string(at)
                            + " (a runtime axis, and an EXTENT slot of the "
                              "unit)");
                axis.extent_slot = at;
            }
            f.axes.push_back(axis);
        }
    }
}

/** @brief Find the unit named by @p ref (name AND digest) in the library's tree. */
eg_unit_meta find_unit(const eg_library_meta* lib, const eg_unit_ref& ref, std::int32_t& index) {
    const eg_library_meta top = read_record(lib, "eg_library_meta");
    if (top.schema_major != EG_META_SCHEMA_MAJOR)
        refuse(EG_BAD_REQUEST, "unit meta of schema major " + std::to_string(top.schema_major) +
               ": this eagle reads major " + std::to_string(EG_META_SCHEMA_MAJOR));
    if (top.n_units > 0 && top.units == nullptr)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: n_units without units");
    for (std::uint32_t i = 0; i < top.n_units; ++i) {
        const eg_unit_meta m
            = read_record(top.units[i], "unit " + std::to_string(i));
        if (m.name != nullptr && std::strcmp(m.name, ref.name) == 0 &&
            std::memcmp(m.digest, ref.digest, EG_DIGEST_BYTES) == 0) {
            index = static_cast<std::int32_t>(i);
            return m;
        }
    }
    refuse(EG_BAD_REQUEST, std::string("no unit named '") + ref.name +
           "' with the given digest in the library");
}

/**
 * @brief Check the size block the unit's library exports beside a host entry:
 * ``eagle_layout_sizes`` must equal eagle's own layout sizes, field by field
 * (the check ``plugin/gref_abi.h`` states), its index field the unit's own
 * @p address_bytes and not the door's. A missing symbol or a mismatch is
 * refused BAD_REQUEST, naming the symbol or the field and both values. What a
 * unit library exports is versioned by the meta's schema major (find_unit).
 */
void check_size_block(void* library, const std::string& unit, std::int32_t address_bytes) {
    const auto* sizes = static_cast<const std::uint64_t*>(::dlsym(library, plugin::kEagleLayoutSymbol));
    if (sizes == nullptr)
        refuse(EG_BAD_REQUEST, "unit '" + unit + "': the library does not export '" +
               plugin::kEagleLayoutSymbol + "'");
    try {
        plugin::check_layout_sizes(sizes, "unit '" + unit + "'", static_cast<std::uint64_t>(address_bytes));
    } catch (const std::runtime_error& e) {
        refuse(EG_BAD_REQUEST, e.what());
    }
}

/**
 * @brief The unit's address_bytes must be the index field of the library's ``eagle_layout_sizes``, for every record this
 * runtime reads, with or without an entry. A library that exports no block (a device image alone) has nothing to compare.
 */
void check_address_bytes(void* library, const std::string& unit, std::int32_t address_bytes) {
    const auto* sizes = static_cast<const std::uint64_t*>(::dlsym(library, plugin::kEagleLayoutSymbol));
    if (sizes != nullptr && static_cast<std::uint64_t>(address_bytes) != sizes[3])    // the index field of eagle_layout_sizes
        refuse(EG_BAD_REQUEST, "unit '" + unit + "': address_bytes " + std::to_string(address_bytes) +
               " but the library's eagle_layout_sizes states an index of " + std::to_string(sizes[3]) + " bytes");
}

/** @brief The one table of valid (role, what, form) links: EG_LINK_RULES, expanded, never copied. */
struct LinkRule { std::int32_t role, what, form; };
constexpr LinkRule kLinkRules[] = {
#define EG_LINK_ROW(role, what, form) { role, what, form },
    EG_LINK_RULES(EG_LINK_ROW)
#undef EG_LINK_ROW
};

/** @brief Refuse a link whose (role, what, form) is not a row of EG_LINK_RULES, or whose ``reduced`` is set off GRAD. */
void check_link(const std::string& unit, std::int32_t role, std::int32_t index, const eg_unit_link& l) {
    const std::string at = "unit '" + unit + "' links[" + std::to_string(index) + "]";
    bool role_has_rows = false;
    for (const LinkRule& r : kLinkRules) {
        if (r.role != role) continue;
        role_has_rows = true;
        if (r.what == l.what && r.form == l.form) {
            if (l.reduced != 0 && l.form != EG_FORM_GRAD)
                refuse(EG_BAD_REQUEST, at + ".reduced " + std::to_string(l.reduced) + ": only a GRAD link is reduced");
            return;
        }
    }
    if (!role_has_rows) refuse(EG_NOT_WRITTEN, at + ": derived role " + std::to_string(role) + " takes no links in this build of the door");
    refuse(EG_BAD_REQUEST, at + ": role " + std::to_string(role) + " takes no link of what " + std::to_string(l.what) +
           " in form " + std::to_string(l.form) + " (not a row of EG_LINK_RULES)");
}

/** @brief Copy the derived record (eg_unit_derived); eg_runner_new checks it against the primal. */
void read_derived(const eg_unit_meta& m, eg_unit_s& unit) {
    if (m.derived == nullptr) return;
    const eg_unit_derived d
        = read_record(m.derived, "unit '" + unit.name + "' derived");
    const std::string what = "meta that contradicts itself: unit '" + unit.name + "' derived ";
    if (d.n_taped < 0 || (d.n_taped > 0 && d.taped == nullptr)) refuse(EG_BAD_REQUEST, what + "n_taped without taped");
    if (d.n_links < 0 || (d.n_links > 0 && d.links == nullptr)) refuse(EG_BAD_REQUEST, what + "n_links without links");
    DerivedFacts& f = unit.derived;
    f.present = true;
    f.role = d.role;
    f.of_unit = d.of_unit;
    f.tape_slot = d.tape_slot;
    f.tape_rows = d.tape_rows;
    f.steps_slot = d.steps_slot;
    f.tape_on_slot = d.tape_on_slot;
    f.time0_slot = d.time0_slot;
    f.fused_steps_slot = d.fused_steps_slot;
    for (std::int32_t i = 0; i < d.n_taped; ++i) {
        const eg_unit_taped t = read_record(
            d.taped[i], what + "taped[" + std::to_string(i) + "]");
        f.taped.push_back({ t.slot, t.row0, t.rows });
    }
    int time0_values = 0, time_steps = 0;
    for (std::int32_t i = 0; i < d.n_links; ++i) {
        const eg_unit_link l = read_record(
            d.links[i], what + "links[" + std::to_string(i) + "]");
        check_link(unit.name, d.role, i, l);
        if (l.what == EG_WHAT_TIME0 && l.form == EG_FORM_VALUE && ++time0_values > 1)
            refuse(EG_BAD_REQUEST, "unit '" + unit.name + "' links[" + std::to_string(i) + "]: a second (TIME0, VALUE) link");
        if (d.role == EG_DERIVED_REFINE_NEWTON && l.what == EG_WHAT_TIME_STEP && ++time_steps > 1)
            refuse(EG_BAD_REQUEST, "unit '" + unit.name + "' links[" + std::to_string(i) + "]: a second (TIME_STEP, VALUE) link (a Newton unit takes exactly one)");
        f.links.push_back({ l.slot, l.what, l.of_slot, l.reduced, l.form });
    }
}

/** @brief Copy the gemm record (eg_unit_gemm) and check it against the unit's slots; eg_plan_new checks it against the shapes. */
void read_gemm(const eg_unit_meta& m, eg_unit_s& unit) {
    if (m.gemm == nullptr) return;
    const std::string who = "unit '" + unit.name + "' gemm";
    const std::string bad = "meta that contradicts itself: " + who + " ";
    if (unit.precision == EG_PRECISION_EMULATED)
        refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': an emulated unit with a gemm record is not written (the library never states one)");
    const eg_unit_gemm g = read_record(m.gemm, who);
    if (g.n_calls < 1 || g.calls == nullptr) refuse(EG_BAD_REQUEST, bad + "n_calls " + std::to_string(g.n_calls) + " without calls");
    if (g.sample_fanin < 0) refuse(EG_BAD_REQUEST, bad + "sample_fanin " + std::to_string(g.sample_fanin));
    GemmFacts& f = unit.gemm;
    f.sample_fanin = g.sample_fanin;
    for (std::int32_t i = 0; i < g.n_calls; ++i) {
        const std::string at = who + " calls[" + std::to_string(i) + "]";
        const eg_unit_gemm_call c = read_record(g.calls[i], at);
        const std::uint32_t known = EG_GEMM_TRANS_A | EG_GEMM_TRANS_B | EG_GEMM_TRANS_C | EG_GEMM_ACCUMULATE;
        if (c.flags & ~known) refuse(EG_NOT_WRITTEN, at + ": unknown flag bits " + std::to_string(c.flags & ~known));
        const auto plane_slot = [&](std::int32_t slot, const char* which) -> const SlotFacts& {
            if (slot < 0 || slot >= static_cast<std::int32_t>(unit.slots.size()))
                refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " " + which + "_slot " + std::to_string(slot) + " is outside the " +
                       std::to_string(unit.slots.size()) + " slots of the unit");
            const SlotFacts& s = unit.slots[static_cast<std::size_t>(slot)];
            if (s.role == EG_ROLE_UNIFORM || s.role == EG_ROLE_NSAMPLES || s.made)
                refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " " + which + "_slot " + std::to_string(slot) + " ('" + s.name + "') takes no plane");
            if (s.dtype != EG_DTYPE_REAL)
                refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " " + which + "_slot " + std::to_string(slot) + " ('" + s.name +
                       "') is not of the unit's precision");
            return s;
        };
        plane_slot(c.a_slot, "a");
        plane_slot(c.b_slot, "b");
        const SlotFacts& out = plane_slot(c.c_slot, "c");
        if (out.role != EG_ROLE_MUTABLE && out.role != EG_ROLE_OUT && out.role != EG_ROLE_PLANE_OUT)
            refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " c_slot " + std::to_string(c.c_slot) + " ('" + out.name + "') is not a written role");
        const std::int64_t extents[6] = { c.a_rows, c.a_cols, c.b_rows, c.b_cols, c.c_rows, c.c_cols };
        for (std::int64_t e : extents) {
            if (e < 1 && e != EG_GEMM_PER_SAMPLE)
                refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " has the extent " + std::to_string(e) + " (each is 1 or more, or EG_GEMM_PER_SAMPLE)");
            if (e == EG_GEMM_PER_SAMPLE && g.sample_fanin == 0)
                refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " has an EG_GEMM_PER_SAMPLE extent and sample_fanin 0");
        }
        f.calls.push_back({ c.flags, c.a_slot, c.b_slot, c.c_slot, c.a_rows, c.a_cols, c.b_rows, c.b_cols, c.c_rows, c.c_cols, 0, 0, 0 });
    }
    f.present = true;
}

/** @brief The bytes of one scalar of a group's scratch plane of wire type @p
 * dtype in a unit of @p precision; 0 for a type a scratch plane never holds.
 */
std::int64_t scratch_width(std::int32_t dtype, std::int32_t precision)
{
    switch (dtype) {
    case EG_DTYPE_REAL:
        return precision == EG_PRECISION_EMULATED ? aether::emulated::cell_bytes : precision == EG_PRECISION_FLOAT32 ? 4 : 8;
    case EG_DTYPE_INT64:
        return 8;
    case EG_DTYPE_INT32:
        return 4;
    case EG_DTYPE_BOOL:
        return 1;
    default:
        return 0;
    }
}

/** @brief The slot eagle makes for a plane of element type @p dtype: a LOOKUP of that type that no other record of the unit owns.
 * Marks it made, so a caller binding it is refused by name; returns its index. @p named opens the reason. */
std::int32_t made_lookup_slot(std::int32_t at, eg_wire_dtype dtype, eg_unit_s& unit, const std::string& named, const char* what)
{
    const std::int32_t n_slots = static_cast<std::int32_t>(unit.slots.size());
    if (at < 0 || at >= n_slots)
        refuse(EG_BAD_REQUEST,
            named + "is a " + what + " whose slot " + std::to_string(at) + " names no slot (the unit has "
                + std::to_string(n_slots) + ")");
    SlotFacts& slot = unit.slots[static_cast<std::size_t>(at)];
    if (slot.role != EG_ROLE_LOOKUP || slot.dtype != dtype || slot.gathered || slot.param_plane)
        refuse(EG_BAD_REQUEST,
            named + "is a " + what + " whose slot '" + slot.name + "' is not a LOOKUP of the plane's element type");
    if (slot.made || slot.like != -1)
        refuse(EG_BAD_REQUEST,
            named + "is a " + what + " whose slot '" + slot.name + "' is a slot another record of the unit already owns");
    slot.made = true;
    return at;
}

/** @brief The product of @p extents, 1 for none; refuses a product that does
 * not fit 64 bits. */
std::int64_t extent_product(
    const std::vector<std::int64_t>& extents, const std::string& what)
{
    std::int64_t product = 1;
    for (std::int64_t e : extents)
        if (__builtin_mul_overflow(product, e, &product))
            refuse(EG_BAD_REQUEST,
                "meta that contradicts itself: " + what
                    + " has extents whose product does not fit 64 bits");
    return product;
}

/** @brief Check the membership of the group record @p g against the unit's
 * launch and slots, and return the size bound of a group (-1: not stated). */
std::int64_t check_membership(
    const eg_unit_group& g, const eg_unit_s& unit, const std::string& who)
{
    const std::string bad = "meta that contradicts itself: " + who + " ";
    if (g.membership != EG_GROUP_COUNT && g.count != 0)
        refuse(EG_BAD_REQUEST,
            bad + "states count " + std::to_string(g.count)
                + ", an operand of membership COUNT");
    if (g.membership != EG_GROUP_AXES && g.n_axes != 0)
        refuse(
            EG_BAD_REQUEST, bad + "states axes, an operand of membership AXES");
    if (g.membership != EG_GROUP_KEY && g.key_slot != -1)
        refuse(EG_BAD_REQUEST,
            bad + "states key_slot " + std::to_string(g.key_slot)
                + ", an operand of membership KEY");
    if (g.membership != EG_GROUP_KEY && g.key_bound != 0)
        refuse(EG_BAD_REQUEST,
            bad + "states key_bound " + std::to_string(g.key_bound)
                + ", an operand of membership KEY");
    if (g.membership == EG_GROUP_COUNT) {
        if (g.count < 1)
            refuse(EG_BAD_REQUEST,
                bad + "membership COUNT takes count >= 1, got "
                    + std::to_string(g.count));
        if (g.max_size != g.count)
            refuse(EG_BAD_REQUEST,
                bad + "max_size " + std::to_string(g.max_size)
                    + " is not the count " + std::to_string(g.count)
                    + " of membership COUNT");
        return g.count;
    }
    if (g.membership == EG_GROUP_AXES) {
        const std::int32_t n_sample_axes
            = static_cast<std::int32_t>(unit.sample_extents.size());
        if (g.n_axes < 1 || g.axes == nullptr)
            refuse(EG_BAD_REQUEST,
                bad + "membership AXES names no sample axis (n_axes "
                    + std::to_string(g.n_axes) + ")");
        std::vector<std::int64_t> spanned;
        bool runtime = false;
        for (std::int32_t i = 0; i < g.n_axes; ++i) {
            const std::int32_t axis = g.axes[i];
            if (axis < 0 || axis >= n_sample_axes)
                refuse(EG_BAD_REQUEST,
                    bad + "membership AXES names the sample axis "
                        + std::to_string(axis)
                        + ", which the launch does not have (it has "
                        + std::to_string(n_sample_axes) + ")");
            for (std::int32_t j = 0; j < i; ++j)
                if (g.axes[j] == axis)
                    refuse(EG_BAD_REQUEST,
                        bad + "membership AXES names the sample axis "
                            + std::to_string(axis) + " twice");
            const std::int64_t extent
                = unit.sample_extents[static_cast<std::size_t>(axis)];
            if (extent < 0)
                runtime = true;
            else
                spanned.push_back(extent);
        }
        const std::int64_t bound = runtime ? -1 : extent_product(spanned, who);
        if (g.max_size != bound)
            refuse(EG_BAD_REQUEST,
                bad + "max_size " + std::to_string(g.max_size) + " is not the "
                    + std::to_string(bound) + " lanes the spanned axes give");
        return bound;
    }
    const std::int32_t n_slots = static_cast<std::int32_t>(unit.slots.size());
    if (g.key_slot < 0 || g.key_slot >= n_slots)
        refuse(EG_BAD_REQUEST,
            bad + "membership KEY names key_slot " + std::to_string(g.key_slot)
                + ", outside the " + std::to_string(n_slots)
                + " slots of the unit");
    const SlotFacts& key = unit.slots[static_cast<std::size_t>(g.key_slot)];
    if (key.role != EG_ROLE_PLANE_IN || key.rank != 0
        || (key.dtype != EG_DTYPE_INT32 && key.dtype != EG_DTYPE_INT64))
        refuse(EG_BAD_REQUEST,
            bad + "membership KEY names key_slot " + std::to_string(g.key_slot)
                + " ('" + key.name
                + "'), which is not a rank-0 integer PLANE_IN slot");
    if (g.max_size < 1 && g.max_size != -1)
        refuse(EG_BAD_REQUEST,
            bad + "max_size " + std::to_string(g.max_size)
                + " (>= 1, or -1: not stated)");
    if (g.key_bound < 1)
        refuse(EG_BAD_REQUEST,
            bad + "membership KEY takes key_bound >= 1, got "
                + std::to_string(g.key_bound));
    return g.max_size;
}

/** @brief The records of the target keys this runtime reads: "host" always, "cuda" on a device context. */
struct OwnTargets {
    std::optional<eg_unit_target> host, device;
};

/** @brief Copy the group record (eg_unit_group) and check it against the unit's
 * launch and slots; eg_plan_new refuses a unit that has one. */
void read_group(const eg_unit_meta& m, const OwnTargets& own, eg_unit_s& unit)
{
    if (m.group == nullptr)
        return;
    const std::string who = "unit '" + unit.name + "' group";
    const std::string bad = "meta that contradicts itself: " + who + " ";
    const eg_unit_group g = read_record(m.group, who);
    const char* held      = !unit.stages.empty() ? "stages"
        : unit.derived.present                   ? "a derived role"
        : unit.gemm.present                      ? "a gemm record"
        : unit.finish.present                    ? "a finish record"
        : !unit.dispatches.empty()               ? "dispatch groups"
        : (unit.active_map_slot >= 0 || unit.index_count_slot >= 0)
        ? "an active or index set"
        : (unit.box_t > 0 || unit.dev_box_t > 0) ? "a thread box"
                                                 : nullptr;
    if (held != nullptr)
        refuse(EG_NOT_WRITTEN,
            "unit '" + unit.name + "': a group on a unit with " + held
                + " is not written");
    if (g.membership < EG_GROUP_COUNT || g.membership > EG_GROUP_KEY)
        refuse(EG_NOT_WRITTEN,
            who + ": unknown membership " + std::to_string(g.membership)
                + " of unit '" + unit.name + "'");
    if (g.phases < 1)
        refuse(EG_BAD_REQUEST,
            bad + "phases " + std::to_string(g.phases) + " (>= 1)");
    const std::int64_t bound = check_membership(g, unit, who);
    if (g.n_scratch < 0 || (g.n_scratch > 0 && g.scratch == nullptr))
        refuse(EG_BAD_REQUEST,
            bad + "n_scratch " + std::to_string(g.n_scratch)
                + " without scratch");
    for (const std::optional<eg_unit_target>* t : { &own.host, &own.device })
        if (t->has_value() && (*t)->n_realisations != g.n_scratch)
            refuse(EG_BAD_REQUEST,
                bad + "has " + std::to_string(g.n_scratch) + " scratch entries and the record of target '" + (*t)->key
                    + "' states " + std::to_string((*t)->n_realisations) + " realisations");
    GroupFacts& f      = unit.group_record;
    std::int64_t total = 0;
    for (std::int32_t i = 0; i < g.n_scratch; ++i) {
        const std::string at = who + " scratch[" + std::to_string(i) + "]";
        const eg_unit_group_scratch s = read_record(g.scratch[i], at);
        if (s.name == nullptr || *s.name == '\0')
            refuse(EG_BAD_REQUEST,
                "meta that contradicts itself: " + at + " has no name");
        const std::string named
            = "meta that contradicts itself: " + at + " ('" + s.name + "') ";
        for (const GroupScratchFacts& before : f.scratch)
            if (before.name == s.name)
                refuse(EG_BAD_REQUEST, named + "is declared twice");
        if (s.dtype < EG_DTYPE_REAL || s.dtype > EG_DTYPE_UINT64)
            refuse(EG_NOT_WRITTEN,
                at + ": unknown dtype " + std::to_string(s.dtype));
        const std::int64_t width = scratch_width(s.dtype, unit.precision);
        if (width == 0)
            refuse(EG_NOT_WRITTEN,
                at + " ('" + s.name + "'): a scratch array of wire dtype "
                    + std::to_string(s.dtype) + " is not written");
        if (s.rank < 0 || (s.rank > 0 && s.shape == nullptr))
            refuse(EG_BAD_REQUEST,
                named + "rank " + std::to_string(s.rank) + " without shape");
        std::vector<std::int64_t> shape(s.shape, s.shape + s.rank);
        for (std::int64_t e : shape)
            if (e < 1)
                refuse(EG_BAD_REQUEST,
                    named + "has the extent " + std::to_string(e)
                        + " (each is 1 or more)");
        const std::int64_t value = extent_product(shape, at);
        if (s.elements < 1 || s.elements % value != 0)
            refuse(EG_BAD_REQUEST,
                named + "elements " + std::to_string(s.elements)
                    + " is not a whole number (>= 1) of values of "
                    + std::to_string(value) + " scalars");
        if (bound < 1)
            refuse(EG_BAD_REQUEST,
                named
                    + "needs a size bound of the group, and the record states "
                      "none");
        if (s.elements / value > bound)
            refuse(EG_BAD_REQUEST,
                named + "holds " + std::to_string(s.elements / value)
                    + " values but a group holds at most "
                    + std::to_string(bound) + " lanes");
        std::int64_t bytes = 0;
        if (__builtin_mul_overflow(s.elements, width, &bytes)
            || s.bytes != bytes)
            refuse(EG_BAD_REQUEST,
                named + "bytes " + std::to_string(s.bytes) + " is not its "
                    + std::to_string(s.elements) + " elements of "
                    + std::to_string(width) + " bytes");
        if (__builtin_add_overflow(total, s.bytes, &total))
            refuse(EG_BAD_REQUEST, bad + "scratch bytes do not fit 64 bits");
        if (s.kind != EG_SCRATCH_AUTHORED && s.kind != EG_SCRATCH_WORK)
            refuse(EG_BAD_REQUEST,
                named + "kind " + std::to_string(s.kind)
                    + " is neither AUTHORED nor WORK");
        if (s.kind == EG_SCRATCH_WORK && s.rank != 0)
            refuse(EG_BAD_REQUEST,
                named + "is a WORK array of rank " + std::to_string(s.rank)
                    + " (one scalar per lane: rank 0)");
        std::int32_t realised[2] = { EG_SCRATCH_LOCAL, EG_SCRATCH_LOCAL };
        for (const bool device : { false, true }) {
            const std::optional<eg_unit_target>& t = device ? own.device : own.host;
            if (!t.has_value()) continue;
            if (t->n_realisations > 0 && t->realisations == nullptr)
                refuse(EG_BAD_REQUEST, bad + "target '" + t->key + "' counts realisations it does not carry");
            const std::int32_t value = t->realisations[i];
            if (value != EG_SCRATCH_LOCAL && value != EG_SCRATCH_PLANE)
                refuse(EG_BAD_REQUEST,
                    named + "realisation " + std::to_string(value) + " of target '" + t->key
                        + "' is neither LOCAL nor PLANE");
            realised[device ? 1 : 0] = value;
        }
        GroupScratchFacts plane{ s.name, s.dtype, s.elements, s.bytes,
            realised[0], realised[1], s.kind, -1 };
        if (s.slot != -1 || plane.in_plane(false) || plane.in_plane(true))
            plane.slot = made_lookup_slot(s.slot, s.dtype, unit, named,
                plane.in_plane(false) || plane.in_plane(true) ? "PLANE" : "LOCAL scratch entry");
        f.scratch.push_back(plane);
    }
    if (g.scratch_bytes != total)
        refuse(EG_BAD_REQUEST,
            bad + "scratch_bytes " + std::to_string(g.scratch_bytes)
                + " is not the " + std::to_string(total)
                + " bytes of its scratch planes");
    f.present       = true;
    f.membership    = g.membership;
    f.phases        = g.phases;
    f.key_slot      = g.key_slot;
    f.count         = g.count;
    f.max_size      = g.max_size;
    f.key_bound     = g.key_bound;
    if (g.membership == EG_GROUP_KEY) {
        f.order_slot  = made_lookup_slot(g.order_slot, EG_DTYPE_INT32, unit, bad, "KEY order plane");
        f.starts_slot = made_lookup_slot(g.starts_slot, EG_DTYPE_INT32, unit, bad, "KEY starts plane");
    } else if (g.order_slot != -1 || g.starts_slot != -1) {
        refuse(EG_BAD_REQUEST, bad + "states an order or starts slot, operands of membership KEY");
    }
    f.scratch_bytes = g.scratch_bytes;
    if (g.membership == EG_GROUP_AXES)
        f.axes.assign(g.axes, g.axes + g.n_axes);
    if (g.n_distinct < 0 || (g.n_distinct > 0 && g.distinct_slots == nullptr))
        refuse(EG_BAD_REQUEST,
            bad + "n_distinct " + std::to_string(g.n_distinct)
                + " without slots");
    std::int32_t previous = -1;
    for (std::int32_t i = 0; i < g.n_distinct; ++i) {
        const std::int32_t slot = g.distinct_slots[i];
        const bool plane        = slot >= 0
            && slot < static_cast<std::int32_t>(unit.slots.size())
            && unit.slots[static_cast<std::size_t>(slot)].role
                != EG_ROLE_UNIFORM;
        if (!plane || slot <= previous)
            refuse(EG_BAD_REQUEST,
                bad + "distinct_slots[" + std::to_string(i) + "] "
                    + std::to_string(slot)
                    + " is not a plane slot above the one before it");
        previous = slot;
        f.distinct.push_back(slot);
    }
}

/** @brief The facts a runtime's key may state, each with its kind (the host runtime's key states none). */
struct FactRule {
    const char* name;
    std::int32_t kind;
};
constexpr FactRule kDeviceFacts[] = { { EG_FACT_IMAGE, EG_FACT_TEXT }, { EG_FACT_IMAGE_SIZE, EG_FACT_TEXT },
    { EG_FACT_IMAGE_FORMAT, EG_FACT_NUMBER }, { EG_FACT_COMPILER, EG_FACT_TEXT }, { EG_FACT_FLAGS, EG_FACT_TEXT },
    { EG_FACT_PTX_ISA, EG_FACT_NUMBER }, { EG_FACT_PERSIST_FUNCTION, EG_FACT_TEXT }, { EG_FACT_RANGE_FUNCTION, EG_FACT_TEXT } };
/** The facts of the host key, stated by every host record: the largest stack
 * bound of the unit's host functions and the bytes of scratch one host thread
 * holds for them. */
constexpr FactRule kHostFacts[] = { { exec::kHostStackFact, EG_FACT_NUMBER },
    { exec::kHostScratchFact, EG_FACT_NUMBER } };

/** @brief Refuse a host record @p t that does not state the scratch its host
 * functions take, or states a negative figure: its functions were built for
 * another entry form, or the figure means nothing. */
void check_host_scratch(const eg_unit_target& t, const std::string& at)
{
    const eg_unit_fact* f = find_fact(t, exec::kHostScratchFact);
    if (f == nullptr)
        refuse(EG_NOT_WRITTEN,
            at + " states no '" + exec::kHostScratchFact
                + "': it was built before this runtime's host scratch (its "
                  "host "
                  "functions take no scratch argument); build it again with "
                  "this "
                  "runtime's backend");
    if (f->number < 0)
        refuse(EG_BAD_REQUEST,
            "meta that contradicts itself: " + at + " states '"
                + exec::kHostScratchFact + "' " + std::to_string(f->number)
                + ", which is not a count of bytes");
}

/** @brief The stack a call into a host record @p t's functions takes. Refused
 * when the record does not state it (built before this runtime measured it),
 * states a negative figure, or states a stack that a pool worker's stack
 * cannot hold beside the reserve. */
std::size_t host_stack(const eg_unit_target& t, const std::string& at)
{
    const eg_unit_fact* f = find_fact(t, exec::kHostStackFact);
    if (f == nullptr)
        refuse(EG_NOT_WRITTEN,
            at + " states no '" + exec::kHostStackFact
                + "': it was built before this runtime's host stack bound (the "
                  "stack a call into its host functions takes); build it again "
                  "with this runtime's backend");
    if (f->number < 0)
        refuse(EG_BAD_REQUEST,
            "meta that contradicts itself: " + at + " states '"
                + exec::kHostStackFact + "' " + std::to_string(f->number)
                + ", which is not a count of bytes");
    constexpr std::size_t fits
        = exec::kHostWorkerStackBytes - exec::kHostStackReserve;
    if (static_cast<std::uint64_t>(f->number) > fits)
        refuse(EG_BAD_REQUEST,
            at + ": its host functions need a stack of "
                + std::to_string(f->number) + " bytes and a host worker holds "
                + std::to_string(fits) + "; build it in smaller kernels");
    return static_cast<std::size_t>(f->number);
}

/** @brief Refuse, naming @p symbol, an exported figure at @p address that is
 * not 8 bytes of data in its library. ELF states each symbol's kind and size,
 * so both are checked. Mach-O states neither: there the symbol must lie in a
 * section that holds no instructions and has 8 bytes from it, which bounds
 * the read to that section; an object of fewer bytes followed by other data in
 * the same section cannot be told apart. */
void check_figure_symbol(
    const void* address, const std::string& symbol, const std::string& at)
{
    const std::string refused = at + ": the library's '" + symbol
        + "' is not a data object of 8 bytes";
#if defined(__linux__)
    Dl_info info;
    ElfW(Sym)* entry = nullptr;
    if (::dladdr1(
            address, &info, reinterpret_cast<void**>(&entry), RTLD_DL_SYMENT)
            == 0
        || entry == nullptr)
        refuse(EG_BAD_REQUEST,
            refused + " (the system names no symbol there); build it again");
    if (ELF64_ST_TYPE(entry->st_info) != STT_OBJECT)
        refuse(EG_BAD_REQUEST,
            refused + " (it is not a data object); build it again");
    if (entry->st_size != sizeof(std::uint64_t))
        refuse(EG_BAD_REQUEST,
            refused + " (it is " + std::to_string(entry->st_size)
                + " bytes); build it again");
#elif defined(__APPLE__)
    Dl_info info;
    if (::dladdr(address, &info) == 0 || info.dli_fbase == nullptr)
        refuse(EG_BAD_REQUEST,
            refused + " (the system names no image there); build it again");
    const auto* header    = static_cast<const mach_header_64*>(info.dli_fbase);
    const auto at_address = reinterpret_cast<std::uintptr_t>(address);
    std::uintptr_t slide  = 0;
    const auto commands   = [&](auto&& visit) {
        const auto* command = reinterpret_cast<const load_command*>(header + 1);
        for (std::uint32_t c = 0; c < header->ncmds; ++c) {
            if (command->cmd == LC_SEGMENT_64)
                visit(*reinterpret_cast<const segment_command_64*>(command));
            command = reinterpret_cast<const load_command*>(
                reinterpret_cast<const char*>(command) + command->cmdsize);
        }
    };
    commands([&](const segment_command_64& segment) {
        if (std::strcmp(segment.segname, SEG_TEXT) == 0)
            slide = reinterpret_cast<std::uintptr_t>(header) - segment.vmaddr;
    });
    bool data = false;
    commands([&](const segment_command_64& segment) {
        const auto* sections
            = reinterpret_cast<const section_64*>(&segment + 1);
        for (std::uint32_t k = 0; k < segment.nsects; ++k) {
            const std::uintptr_t first = sections[k].addr + slide,
                                 end   = first + sections[k].size;
            if (at_address >= first && at_address < end)
                data = at_address + sizeof(std::uint64_t) <= end
                    && (sections[k].flags
                           & (S_ATTR_PURE_INSTRUCTIONS
                               | S_ATTR_SOME_INSTRUCTIONS))
                        == 0;
        }
    });
    if (!data)
        refuse(EG_BAD_REQUEST,
            refused
                + " (it lies in code, or ends its section early); build it "
                  "again");
#else
#error "eagle reads a library's exported figures on Linux and macOS only"
#endif
}

/** @brief The scratch figure the library exports beside the host entry @p
 * entry (`<entry>_scratch_bytes`), compared with the record's fact @p stated:
 * the library's functions were compiled for its own figure. */
std::size_t library_scratch(void* library, const char* entry,
    std::int64_t stated, const std::string& at)
{
    const std::string symbol = std::string(entry) + "_scratch_bytes";
    const void* address      = ::dlsym(library, symbol.c_str());
    if (address == nullptr)
        refuse(EG_BAD_REQUEST,
            at + ": the library exports no '" + symbol
                + "', the scratch its host functions were compiled for; build "
                  "it again");
    check_figure_symbol(address, symbol, at);
    const std::uint64_t compiled = *static_cast<const std::uint64_t*>(address);
    if (compiled != static_cast<std::uint64_t>(stated))
        refuse(EG_BAD_REQUEST,
            at + ": the library's host functions were compiled for "
                + std::to_string(compiled)
                + " bytes of scratch per thread and its meta states "
                + std::to_string(stated) + "; build it again");
    return static_cast<std::size_t>(compiled);
}

/** @brief Refuse, naming it, a fact of record @p t that its key does not know, of the wrong kind or stated twice, and an
 *  image that is not whole (its size, its format and its function are all stated) or facts without an image. */
void check_facts(const eg_unit_target& t, bool device, const std::string& at) {
    if (t.n_facts < 0 || (t.n_facts > 0 && t.facts == nullptr))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " n_facts " + std::to_string(t.n_facts) + " without facts");
    std::vector<std::string> seen;
    for (std::int32_t i = 0; i < t.n_facts; ++i) {
        const eg_unit_fact f = read_record(t.facts[i], at + " fact " + std::to_string(i));
        if (f.name == nullptr) refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " fact " + std::to_string(i) + " has no name");
        const FactRule* rule = nullptr;
        for (const FactRule& r : device
                ? std::span<const FactRule>(kDeviceFacts)
                : std::span<const FactRule>(kHostFacts))
            if (std::strcmp(r.name, f.name) == 0)
                rule = &r;
        if (rule == nullptr) refuse(EG_NOT_WRITTEN, at + " states the fact '" + f.name + "', which this runtime does not know");
        if (f.kind != rule->kind || (f.kind == EG_FACT_TEXT && f.text == nullptr))
            refuse(EG_BAD_REQUEST, at + ": the fact '" + f.name + "' is of kind " + std::to_string(f.kind) + ", this runtime reads kind " +
                   std::to_string(rule->kind) + (f.kind == rule->kind ? " with its text" : ""));
        for (const std::string& n : seen)
            if (n == f.name) refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " states the fact '" + f.name + "' twice");
        seen.push_back(f.name);
    }
    if (!device) {
        check_host_scratch(t, at);
        return;
    }
    if (t.n_facts == 0)
        return;
    const auto number = [&](const char* name) { const eg_unit_fact* f = find_fact(t, name); return f != nullptr ? f->number : 0; };
    if (find_fact(t, EG_FACT_IMAGE) == nullptr)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " states facts of a device image and no 'image'");
    if (find_fact(t, EG_FACT_IMAGE_SIZE) == nullptr || t.entry == nullptr)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " names a device image and no 'image_size' or no entry (its function)");
    if (find_fact(t, EG_FACT_IMAGE_FORMAT) == nullptr || number(EG_FACT_IMAGE_FORMAT) < EG_FACT_IMAGE_FORMAT_PTX ||
        number(EG_FACT_IMAGE_FORMAT) > EG_FACT_IMAGE_FORMAT_FATBIN)
        refuse(EG_NOT_WRITTEN, at + ": 'image_format' is " + (find_fact(t, EG_FACT_IMAGE_FORMAT) == nullptr ? std::string("not stated") : std::to_string(number(EG_FACT_IMAGE_FORMAT))) +
               " (PTX 1, CUBIN 2 and FATBIN 3 are written)");
}

/** @brief Find the records of this runtime's keys among the unit's target records; refuse two records of one key (any key).
 *  Another key's record is never read beyond its key. */
OwnTargets find_own_targets(const eg_unit_meta& m, const eg_unit_s& unit) {
    const std::string who = "meta that contradicts itself: unit '" + unit.name + "' ";
    if (m.n_targets < 0 || (m.n_targets > 0 && m.targets == nullptr))
        refuse(EG_BAD_REQUEST, who + "n_targets " + std::to_string(m.n_targets) + " without targets");
    OwnTargets own;
    std::vector<std::string> keys;
    for (std::int32_t i = 0; i < m.n_targets; ++i) {
        const eg_unit_target* in = m.targets[i];
        if (in == nullptr || in->struct_size < offsetof(eg_unit_target, key) + sizeof(in->key) || in->key == nullptr)
            refuse(EG_BAD_REQUEST, who + "target record " + std::to_string(i) + " is NULL, too short to name its key or names none");
        for (const std::string& k : keys)
            if (k == in->key) refuse(EG_BAD_REQUEST, who + "has two target records of key '" + in->key + "'");
        keys.push_back(in->key);
        const bool host = std::strcmp(in->key, EG_TARGET_KEY_HOST) == 0;
        const bool device = std::strcmp(in->key, EG_TARGET_KEY_CUDA) == 0 && unit.ctx->dev.ordinal >= 0;
        if (!host && !device) continue;
        const std::string at = "unit '" + unit.name + "' target '" + in->key + "'";
        (host ? own.host : own.device) = read_record(in, at);
        check_facts(*(host ? own.host : own.device), !host, at);
    }
    return own;
}

/** @brief The thread box one record states: the unit's box of that side. */
void read_box(const eg_unit_target& t, bool device, eg_unit_s& unit) {
    if (t.box == nullptr) return;
    const std::string at = "unit '" + unit.name + "' target '" + t.key + "' box";
    const eg_unit_box box = read_record(t.box, at);
    if (box.axis < 0 || box.t < 2 || box.stride < 1)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " needs axis >= 0, t >= 2 and stride >= 1, got " +
               std::to_string(box.axis) + ", " + std::to_string(box.t) + ", " + std::to_string(box.stride));
    if (unit.active_map_slot != -1 || unit.index_count_slot != -1)
        refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': a " + t.key + " thread box with an active set or an index set is not written");
    (device ? unit.dev_box_t : unit.box_t) = box.t;
    (device ? unit.dev_box_stride : unit.box_stride) = box.stride;
}

/** @brief Read one own record into @p unit: its entry, thread box, steps_reverse rows and the fold of each companion.
 *  @p named_fold gets, per companion, whether this record names a fold. */
void read_target(const eg_unit_target& t, bool device, bool device_only, void* library,
                 std::vector<bool>& named_fold, eg_unit_s& unit) {
    const std::string at = "unit '" + unit.name + "' target '" + t.key + "'";
    if (!device)
        unit.host_stack_bytes = host_stack(t, at);
    if (!device && t.entry == nullptr
        && find_fact(t, exec::kHostScratchFact)->number != 0)
        refuse(EG_BAD_REQUEST,
            "meta that contradicts itself: " + at
                + " names no host entry and states '" + exec::kHostScratchFact
                + "' "
                + std::to_string(find_fact(t, exec::kHostScratchFact)->number)
                + ": no library figure to compare it with");
    if (!device && t.entry != nullptr) {
        void* sym = ::dlsym(library, t.entry);
        if (sym == nullptr && !device_only)
            refuse(EG_FAULT, "unit '" + unit.name + "': the library lacks its host entry '" + t.entry + "'");
        unit.host_entry = reinterpret_cast<exec::HostBody>(sym);
        if (sym != nullptr) {
            check_size_block(library, unit.name, unit.address_bytes);
            unit.host_scratch_bytes = library_scratch(library, t.entry,
                find_fact(t, exec::kHostScratchFact)->number, at);
        }
    }
    read_box(t, device, unit);
    if (t.steps_reverse != nullptr && !unit.finish.present)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " states steps_reverse rows and the unit has no finish");
    (device ? unit.finish.device_reverse : unit.finish.host_reverse) = read_steps_table(t.steps_reverse, at + " steps_reverse");
    const std::int32_t companions = static_cast<std::int32_t>(unit.companions.size());
    if (t.n_folds != companions || (t.n_folds > 0 && t.folds == nullptr))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " states " + std::to_string(t.n_folds) + " folds, the body has " +
               std::to_string(companions) + " companions");
    for (std::int32_t i = 0; i < t.n_folds; ++i) {
        if (t.folds[i] == nullptr) continue;
        named_fold[static_cast<std::size_t>(i)] = true;
        CompanionFacts& c = unit.companions[static_cast<std::size_t>(i)];
        if (device) {
            c.device_fold_name = t.folds[i];
            continue;
        }
        void* sym = ::dlsym(library, t.folds[i]);
        if (sym == nullptr && !device_only)
            refuse(EG_FAULT, "unit '" + unit.name + "': the library lacks the fold entry '" + t.folds[i] + "'");
        c.fold = reinterpret_cast<exec::HostBody>(sym);
    }
}

/** @brief Read the records of this runtime's own keys (``eg_unit_meta.targets``) into @p unit. A library built for the
 *  device alone (an image, no host code) loads on a device context; a host plan of it is refused at eg_plan_new. */
OwnTargets read_targets(const eg_unit_meta& m, void* library, eg_unit_s& unit) {
    const OwnTargets own = find_own_targets(m, unit);
    const bool device_only = own.device && find_fact(*own.device, EG_FACT_IMAGE) != nullptr;
    if (own.host || own.device) check_address_bytes(library, unit.name, m.address_bytes);
    std::vector<bool> named_fold(unit.companions.size(), false);
    if (own.host) read_target(*own.host, false, device_only, library, named_fold, unit);
    if (own.device) read_target(*own.device, true, device_only, library, named_fold, unit);
    if (own.host || own.device)
        for (std::size_t i = 0; i < named_fold.size(); ++i)
            if (!named_fold[i])
                refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': the companion '" + unit.slots[static_cast<std::size_t>(unit.companions[i].slot)].name +
                       "' has no fold entry in the records this runtime reads");
    return own;
}

/** @brief Check the unit-level members and resolve the host entry. */
void read_unit(const eg_unit_meta& m, void* library, eg_unit_s& unit) {
    if ((m.flags & ~(EG_UNIT_CALLER_CARDS | EG_UNIT_CHECKED)) != 0)
        refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': unknown flag bits " + std::to_string(m.flags & ~(EG_UNIT_CALLER_CARDS | EG_UNIT_CHECKED)));
    if (m.pattern != EG_PATTERN_PURE)
        refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': pattern " + std::to_string(m.pattern) +
               " is not written");
    if (m.precision < EG_PRECISION_FLOAT64 || m.precision > EG_PRECISION_EMULATED)
        refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': unknown precision " +
               std::to_string(m.precision));
    unit.precision = m.precision;
    if (m.address_bytes != 4 && m.address_bytes != 8)
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' address_bytes " + std::to_string(m.address_bytes) +
               " is neither 4 nor 8");
    unit.address_bytes = m.address_bytes;
    if (m.n_stages < 0 || (m.n_stages > 0 && m.stages == nullptr))
        refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' n_stages " +
               std::to_string(m.n_stages));
    read_stages(m, unit);
    read_body(m, unit);
    for (std::size_t i = 0; i < unit.stages.size(); ++i)
        if ((unit.stages[i].grid == EG_GRID_KEYS || unit.stages[i].space == EG_STAGE_KEYS) && (unit.stages[i].keyed < 0 || unit.stages[i].keyed >= static_cast<std::int32_t>(unit.keyed.size())))
            refuse(EG_BAD_REQUEST, "meta that contradicts itself: unit '" + unit.name + "' stage " + std::to_string(i) + " ranges over keys (a team grid KEYS or a stage space KEYS) and has keyed " +
                   std::to_string(unit.stages[i].keyed) + ", outside the keyed table of " + std::to_string(unit.keyed.size()));
    for (std::size_t i = 0; i < unit.stages.size(); ++i) {
        const StageFacts& st = unit.stages[i];
        if (st.grid != EG_GRID_CHUNKS && st.grid != EG_GRID_TARGETS) continue;
        const std::string at = "meta that contradicts itself: unit '" + unit.name + "' stage " + std::to_string(i) + " team has grid " + (st.grid == EG_GRID_CHUNKS ? "CHUNKS" : "TARGETS");
        if (st.of_slot < 0 || st.of_slot >= static_cast<std::int32_t>(unit.slots.size()))
            refuse(EG_BAD_REQUEST, at + " and of_slot " + std::to_string(st.of_slot) + ", outside the " + std::to_string(unit.slots.size()) + " slots of the unit");
        if (st.grid != EG_GRID_CHUNKS) continue;
        if (unit.scatter_chunks < 1) refuse(EG_BAD_REQUEST, at + " and no chunk cap (scatter_chunks " + std::to_string(unit.scatter_chunks) + ")");
        if (st.status_plane < 0 || st.status_plane >= static_cast<std::int32_t>(unit.team_planes.size()) || unit.team_planes[static_cast<std::size_t>(st.status_plane)].dtype != EG_DTYPE_INT32)
            refuse(EG_BAD_REQUEST, at + " and status_plane " + std::to_string(st.status_plane) + ", which is not an INT32 team plane");
    }
    if (!unit.stages.empty() && !unit.cells.empty())
        refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': a split unit with cell rows of its own is not written");
    read_derived(m, unit);
    if (!unit.stages.empty() && unit.derived.present && unit.derived.role != EG_DERIVED_STEP_VJP)
        refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': a split unit with a derived role other than a step vjp is not written");
    read_gemm(m, unit);
    const OwnTargets own = read_targets(m, library, unit);
    read_group(m, own, unit);
    if (own.device && find_fact(*own.device, EG_FACT_IMAGE) != nullptr) device_unit_load(unit, *own.device, library);
}

/** @brief Check the load description (flags, path, unit reference, deps). */
eg_unit_ref read_desc(const eg_unit_load_desc& d) {
    if (d.flags != 0)
        refuse(EG_BAD_REQUEST, "eg_unit_load_desc.flags: unknown bits " + std::to_string(d.flags));
    if (d.path == nullptr) refuse(EG_BAD_REQUEST, "eg_unit_load_desc.path is NULL");
    if (d.n_deps < 0 || (d.n_deps > 0 && d.deps == nullptr))
        refuse(EG_BAD_REQUEST, "eg_unit_load_desc: n_deps " + std::to_string(d.n_deps) +
               " without deps");
    if (d.unit == nullptr) refuse(EG_BAD_REQUEST, "eg_unit_load_desc.unit is NULL");
    const eg_unit_ref ref = read_input(d.unit, "eg_unit_load_desc.unit");
    if (ref.name == nullptr) refuse(EG_BAD_REQUEST, "eg_unit_load_desc.unit names no unit");
    return ref;
}

/** @brief Resolve the stages of the split unit @p unit against @p deps (or the unit itself) and join the slot names ONCE: per stage slot the
 *  source slot, the team plane, the cell rows (or their compensation) it is, or the cell it reads; the sample count has none. */
/**
 * @brief Every reference a load takes on another unit (a stage, a branch, the
 * planned set), kept in one place: a load that does not reach ``commit`` gives
 * them all back, so a failure at any step leaves each dependency's count as it
 * was. The loaded unit's own fields (``StageFacts::held``, ``SegFacts::held``,
 * ``auto_seg``) say what it releases when it is freed after a commit.
 */
class Loading {
public:
    explicit Loading(Context& ctx)
        : ctx_(ctx)
    {
    }
    ~Loading()
    {
        for (eg_unit_s* dep : taken_)
            unit_release(ctx_, dep);
    }
    Loading(const Loading&)            = delete;
    Loading& operator=(const Loading&) = delete;
    /** @brief Take one reference on @p dep until ``commit``. */
    void take(eg_unit_s* dep)
    {
        taken_.reserve(taken_.size() + 1);
        ++dep->refs;
        taken_.push_back(dep);
    }
    /** @brief The load succeeded: the loaded unit owns the references now. */
    void commit() noexcept { taken_.clear(); }

private:
    Context& ctx_;
    std::vector<eg_unit_s*> taken_;
};

void resolve_stages(
    Context& ctx, const eg_unit_load_desc& d, eg_unit_s& unit, Loading& loading)
{
    const std::string who = "meta that contradicts itself: unit '" + unit.name + "' ";
    try {
        for (std::size_t i = 0; i < unit.stages.size(); ++i) {
            StageFacts& st = unit.stages[i];
            const std::string at = "unit '" + unit.name + "' stage " + std::to_string(i) + " ('" + st.ref_name + "')";
            if (st.ref_name == unit.name && st.ref_digest == unit.digest) {
                if (unit.host_entry == nullptr && unit.function == 0) refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " is the unit itself, which has no entry to run");
                st.unit = &unit;
                st.self = true;
            } else {
                for (std::int32_t k = 0; k < d.n_deps; ++k) {
                    check_handle(ctx.units, d.deps[k], "eg_unit_load_desc.deps[i]");
                    if (d.deps[k]->name == st.ref_name && d.deps[k]->digest == st.ref_digest) st.unit = d.deps[k];
                }
                if (st.unit == nullptr) {
                    std::string hex;
                    for (std::uint8_t b : st.ref_digest) { static const char* h = "0123456789abcdef"; hex += h[b >> 4]; hex += h[b & 15]; }
                    refuse(EG_BAD_REQUEST, at + " (digest " + hex + ") is not in deps");
                }
                eg_unit_s& su = *st.unit;
                if (su.host_entry == nullptr && su.function == 0) refuse(EG_BAD_REQUEST, at + " has no entry to run (no host entry, no device function)");
                if (!su.stages.empty() || su.derived.present)
                    refuse(EG_NOT_WRITTEN, at + ": a stage that is itself split or a derived unit is not written");
                if (su.finish.present) {    // the source's finish is the unit's: a stage's own record must name the same mask and counter slots (joined by name below), and is not read again
                    const auto slot_name = [](const eg_unit_s& x, std::int32_t i) { return i >= 0 ? x.slots[static_cast<std::size_t>(i)].name : std::string(); };
                    if (!unit.finish.present || slot_name(su, su.finish.mask_slot) != slot_name(unit, unit.finish.mask_slot) ||
                        slot_name(su, su.finish.counter_slot) != slot_name(unit, unit.finish.counter_slot) || su.finish.steps != unit.finish.steps)
                        refuse(EG_NOT_WRITTEN, at + ": a finishing stage whose finish (mask slot, counter slot, steps) is not the source unit's is not written");
                }
                loading.take(&su);
                st.held = true;
            }
            const eg_unit_s& su = *st.unit;
            if (st.team && !su.cells.empty())    // a cell's rows are samples: a team's grid (keys, chunks, targets) defines none
                refuse(EG_NOT_WRITTEN, at + ": the cell '" + su.slots[static_cast<std::size_t>(su.cells[0].slot)].name + "' is on a team stage, which is not written");
            st.cell_row = su.cell_row;
            for (const CellFacts& c : su.cells) {    // the cell columns this stage writes: where each folds is joined below
                SplitCell sc;
                sc.stage = static_cast<std::int32_t>(i);
                sc.row_slot = c.slot;
                sc.comp_slot = c.comp;
                sc.position = c.position;
                sc.op = c.op;
                sc.name = su.slots[static_cast<std::size_t>(c.slot)].name;
                for (std::size_t k = 0; k < unit.slots.size(); ++k)
                    if (unit.slots[k].name == sc.name) sc.source = static_cast<std::int32_t>(k);
                unit.split_cells.push_back(sc);
            }
        }
        for (std::size_t k = 0; k < unit.keyed.size(); ++k) {    // a keyed record is eagle's plane iff its name is no slot of the unit and is a slot of a stage; else a key spec
            const KeyedFacts& kf = unit.keyed[k];
            bool of_unit = false, of_stage = false;
            for (const SlotFacts& sl : unit.slots) of_unit = of_unit || sl.name == kf.name;
            for (const StageFacts& st : unit.stages)
                for (const SlotFacts& sl : st.unit->slots) {
                    if (sl.name != kf.name) continue;
                    of_stage = true;
                    if (sl.dtype != EG_DTYPE_REAL)
                        refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': the keyed plane '" + kf.name + "' that eagle makes is read or written as a slot that is not of the unit's scalar type");
                }
            if (of_unit || !of_stage) continue;
            bool as_plane = false;    // the record names its own KEY team plane: that plane is the one (made once, zeroed or filled as it says)
            for (const TeamPlaneFacts& t : unit.team_planes) {
                if (t.name != kf.name) continue;
                if (t.unit != EG_UNIT_KEY || t.keyed != static_cast<std::int32_t>(k))
                    refuse(EG_BAD_REQUEST, who + "the keyed record '" + kf.name + "' names a team plane that is not its KEY plane");
                as_plane = true;
            }
            if (as_plane) continue;
            // eagle's plane: width entries per key, zeroed at the start of every launch, bound by name to the stages that name it (a team plane of KEY units)
            TeamPlaneFacts t;
            t.dtype = EG_DTYPE_REAL, t.unit = EG_UNIT_KEY, t.layout = EG_LAYOUT_FLAT, t.wide = EG_WIDE_NONE;
            t.size = kf.width, t.fill = 0, t.fill_promised = true, t.name = kf.name, t.keyed = static_cast<std::int32_t>(k);
            unit.team_planes.push_back(t);
            for (const StageFacts& st : unit.stages)    // the compensation companion of that plane (a stage's companion whose target it is): eagle's too, of the same shape, zeroed with it
                for (const CompanionFacts& c : st.unit->companions) {
                    const std::string& cn = st.unit->slots[static_cast<std::size_t>(c.slot)].name;
                    bool named = false;
                    for (const SlotFacts& sl : unit.slots) named = named || sl.name == cn;
                    for (const TeamPlaneFacts& tp : unit.team_planes) named = named || tp.name == cn;
                    if (st.unit->slots[static_cast<std::size_t>(c.target)].name != kf.name || named) continue;
                    t.name = cn;
                    unit.team_planes.push_back(t);
                }
        }
        for (std::size_t i = 0; i < unit.stages.size(); ++i) {
            StageFacts& st = unit.stages[i];
            const std::string at = "unit '" + unit.name + "' stage " + std::to_string(i) + " ('" + st.ref_name + "')";
            const eg_unit_s& su = *st.unit;
            const std::size_t n_slots = su.slots.size();
            st.source_of.assign(n_slots, -1);
            st.plane_of.assign(n_slots, -1);
            st.row_of.assign(n_slots, -1);
            st.comp_of.assign(n_slots, -1);
            st.read_of.assign(n_slots, -1);
            for (std::size_t c = 0; c < unit.split_cells.size(); ++c) {
                const SplitCell& sc = unit.split_cells[c];
                if (sc.stage != static_cast<std::int32_t>(i)) continue;
                st.row_of[static_cast<std::size_t>(sc.row_slot)] = static_cast<std::int32_t>(c);
                if (sc.comp_slot >= 0) st.comp_of[static_cast<std::size_t>(sc.comp_slot)] = static_cast<std::int32_t>(c);
            }
            for (std::size_t j = 0; j < n_slots; ++j) {
                const std::string& nm = su.slots[j].name;
                if (st.row_of[j] >= 0) continue;
                if (st.comp_of[j] >= 0) {    // a compensation row: eagle's; a source slot of that name is hidden from the caller
                    for (std::size_t k = 0; k < unit.slots.size(); ++k)
                        if (unit.slots[k].name == nm) unit.slots[k].made = true;
                    continue;
                }
                for (std::size_t c = 0; c < unit.split_cells.size(); ++c)    // a slot that reads a cell an earlier stage folds
                    if (unit.split_cells[c].name == nm && unit.split_cells[c].stage < static_cast<std::int32_t>(i)) st.read_of[j] = static_cast<std::int32_t>(c);
                if (st.read_of[j] >= 0) continue;
                for (std::size_t k = 0; k < unit.slots.size(); ++k)
                    if (unit.slots[k].name == nm) st.source_of[j] = static_cast<std::int32_t>(k);
                for (std::size_t k = 0; k < unit.team_planes.size(); ++k)
                    if (unit.team_planes[k].name == nm) st.plane_of[j] = static_cast<std::int32_t>(k);
                if (st.source_of[j] >= 0 && st.plane_of[j] >= 0) {    // a stage that is the unit itself lists its scratch as a slot: eagle's, never the caller's
                    unit.slots[static_cast<std::size_t>(st.source_of[j])].made = true;
                    st.source_of[j] = -1;
                }
                if (st.source_of[j] < 0 && st.plane_of[j] < 0 && su.slots[j].role != EG_ROLE_NSAMPLES)
                    refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " slot '" + nm + "' joins no source slot, no team plane and no cell");
                if (st.plane_of[j] >= 0 && su.slots[j].mirror) {    // a vector slot reads the plane as components: the widths must agree
                    std::int64_t width = 1;
                    for (std::int64_t e : su.slots[j].shape) width *= e;
                    const std::int64_t slice = unit.team_planes[static_cast<std::size_t>(st.plane_of[j])].size;
                    if (width != slice)
                        refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " slot '" + nm + "' has " + std::to_string(width) +
                               " components but the team plane it joins has size " + std::to_string(slice));
                }
            }
            for (const std::string& out : st.cells_out) {    // the cells the stage says it folds are cells its unit has
                bool found = false;
                for (const CellFacts& c : su.cells) found = found || c.name == out;
                if (!found) refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " folds the cell '" + out + "', which its unit does not have");
            }
            for (const std::string& in : st.cells_in) {    // the cells it reads are source cells an earlier stage folds
                bool found = false;
                for (const std::string& s : unit.source_cells) found = found || s == in;
                if (!found) refuse(EG_BAD_REQUEST, "meta that contradicts itself: " + at + " reads the cell '" + in + "', which the unit does not declare");
            }
        }
        bool self = false;
        for (const StageFacts& st : unit.stages) self = self || st.self;
        if (!unit.companions.empty() && !self)
            refuse(EG_BAD_REQUEST, who + "lists companions, and none of its stages is the unit itself that would fold them");
        for (std::size_t i = 0; i < unit.stages.size(); ++i) {    // the companions of a stage's unit: each is folded into its target after the stage runs
            StageFacts& st = unit.stages[i];
            const eg_unit_s& su = *st.unit;
            for (std::size_t ci = 0; ci < su.companions.size(); ++ci) {
                const CompanionFacts& c = su.companions[ci];
                const std::string of = "the companion '" + su.slots[static_cast<std::size_t>(c.slot)].name + "' of '" + su.slots[static_cast<std::size_t>(c.target)].name + "'";
                const std::string at = "unit '" + unit.name + "' stage " + std::to_string(i) + " ('" + st.ref_name + "'): " + of;
                if (st.team) refuse(EG_NOT_WRITTEN, at + " is on a team stage, which is not written");
                const std::int32_t cs = st.source_of[static_cast<std::size_t>(c.slot)], ts = st.source_of[static_cast<std::size_t>(c.target)];
                const std::int32_t cp = st.plane_of[static_cast<std::size_t>(c.slot)], tp = st.plane_of[static_cast<std::size_t>(c.target)];
                if (cs >= 0 && ts >= 0) {    // the caller's plane and the slot eagle makes beside it at eg_bind: the unit's own companion, as a plain unit's
                    unit.slots[static_cast<std::size_t>(cs)].made = true;
                    if (!st.self) unit.companions.push_back({ cs, ts, c.fold, c.device_fold_name, c.device_fold });
                    st.folds.push_back({ ci, ts, -1 });
                } else if (cp >= 0 && tp >= 0) {    // a keyed plane eagle makes and the plane beside it, both zeroed at the start of every launch
                    const TeamPlaneFacts& cpf = unit.team_planes[static_cast<std::size_t>(cp)];
                    const TeamPlaneFacts& tpf = unit.team_planes[static_cast<std::size_t>(tp)];
                    if (tpf.unit != EG_UNIT_KEY || cpf.unit != EG_UNIT_KEY || tpf.keyed != cpf.keyed || tpf.size != cpf.size)
                        refuse(EG_BAD_REQUEST, who + of + " and its target are team planes that do not hold the same keys");
                    if (!tpf.fill_promised || tpf.fill != 0 || !cpf.fill_promised || cpf.fill != 0 || tpf.dtype != EG_DTYPE_REAL || cpf.dtype != EG_DTYPE_REAL)
                        refuse(EG_NOT_WRITTEN, at + " is beside a team plane that is not a float plane zeroed at every launch");
                    st.folds.push_back({ ci, -1, tp });
                } else {
                    refuse(EG_NOT_WRITTEN, at + ": its target and it are not both slots of the unit, nor both planes eagle makes for a keyed record");
                }
            }
        }
        for (const StageFacts& st : unit.stages) {    // a block sum's output: the kept PLANE_OUT slot a KEYS stage writes holds that stage's keys (when the source slot is itself kept)
            if (st.grid != EG_GRID_KEYS) continue;
            for (std::size_t j = 0; j < st.unit->slots.size(); ++j) {
                if (st.source_of[j] < 0 || !kept_out(st.unit->slots[j])) continue;
                SlotFacts& src = unit.slots[static_cast<std::size_t>(st.source_of[j])];
                if (!kept_out(src)) continue;    // a block sum's output is a kept plane of the source too; a zeroed plane the stage writes by index is not
                if (src.keys_of >= 0 && src.keys_of != st.keyed)
                    refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': slot '" + src.name + "' is written by KEYS stages of two keyed records, which is not written");
                src.keys_of = st.keyed;
            }
        }
        for (std::size_t k = 0; k < unit.slots.size(); ++k) {
            bool joined = unit.slots[k].made || unit.slots[k].role == EG_ROLE_NSAMPLES
                          || unit.slots[k].role == EG_ROLE_EXTENT;    // the sample count and an axis's extent join no stage slot of their own
            for (const StageFacts& st : unit.stages)
                for (std::int32_t s : st.source_of) joined = joined || s == static_cast<std::int32_t>(k);
            for (const SplitCell& c : unit.split_cells) joined = joined || c.source == static_cast<std::int32_t>(k);
            if (!joined) refuse(EG_BAD_REQUEST, who + "slot '" + unit.slots[k].name + "' joins no stage slot");
        }
        for (std::size_t k = 0; k < unit.team_planes.size(); ++k) {
            bool joined = false;
            for (const StageFacts& st : unit.stages)
                for (std::int32_t p : st.plane_of) joined = joined || p == static_cast<std::int32_t>(k);
            if (!joined) refuse(EG_BAD_REQUEST, who + "team plane '" + unit.team_planes[k].name + "' joins no stage slot");
        }
    } catch (...) {
        unit.stages.clear();
        unit.split_cells.clear();
        throw;
    }
}

/** @brief An AUTO group that names its segmented set: the first branch unit must be in deps with the group's units resolved (it is the plan the
 *  runner steps while the group runs segmented), every branch unit's own record must be that group's (name and k), and the set must be the one
 *  that unit resolved: the same branch units in order and the same classify unit, a static selector. One AUTO group per unit may name a set. */
void resolve_auto(
    Context& ctx, const eg_unit_load_desc& d, eg_unit_s& unit, Loading& loading)
{
    const DispatchFacts* group = nullptr;
    for (const DispatchFacts& f : unit.dispatches)
        if (f.strategy == EG_DISPATCH_AUTO && f.names_set) {
            if (group != nullptr)
                refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': several AUTO dispatch groups name a segmented set, which is not written (one group is decided per run)");
            group = &f;
        }
    if (group == nullptr) return;
    const std::string who = "meta that contradicts itself: unit '" + unit.name + "' dispatch group '" + group->name + "' ";
    const auto find = [&](const RefFacts& r, const char* what) -> eg_unit_s* {
        for (std::int32_t k = 0; k < d.n_deps; ++k) {
            check_handle(ctx.units, d.deps[k], "eg_unit_load_desc.deps[i]");
            if (d.deps[k]->name == r.name && d.deps[k]->digest == r.digest) return d.deps[k];
        }
        refuse(EG_BAD_REQUEST, who + "names the " + what + " '" + r.name + "', which is not in deps");
    };
    std::vector<eg_unit_s*> branches;
    for (std::size_t j = 0; j < group->branches.size(); ++j) {
        eg_unit_s* b = find(group->branches[j], "branch unit");
        const DispatchFacts* rec = nullptr;
        for (const DispatchFacts& f : b->dispatches)
            if (f.branch_record) rec = &f;
        if (rec == nullptr || rec->name != group->name || rec->k != group->k)
            refuse(EG_BAD_REQUEST, "branch " + std::to_string(j) + "'s record is group '" + (rec != nullptr ? rec->name : std::string("(none)")) + "' k " +
                   std::to_string(rec != nullptr ? rec->k : 0) + ", the AUTO record says '" + group->name + "' k " + std::to_string(group->k));
        branches.push_back(b);
    }
    eg_unit_s* classify = find(group->classify, "classify unit");
    eg_unit_s* planned = branches[0];
    const SegFacts& S = planned->seg;
    if (!S.present)
        refuse(EG_BAD_REQUEST, who + "names the branch unit '" + planned->name + "' first: load it with the group's units in deps to plan the group");
    if (S.dynamic || S.classify != classify || S.branches != branches)
        refuse(EG_BAD_REQUEST, who + "names a segmented set that '" + planned->name + "' does not run: a static selector over the same classify unit and branch units in order");
    loading.take(planned);
    unit.auto_seg = planned;
}

/** @brief A branch unit loaded with its group's units in deps: resolve the references (a branch may be the unit itself), check every unit's own
 *  record against the group's (name and k), and join the units' slots to the plan's: the branch unit's slots, then each other unit's slot that no
 *  earlier slot names, in unit order (branches, then the classify unit or the sweep). Eagle's own planes (offsets, class, stale, the sweep's map
 *  and count) join no caller slot. A branch loaded with no deps stays a plain unit (it is one of another unit's deps); planning it is refused. */
void resolve_segmented(
    Context& ctx, const eg_unit_load_desc& d, eg_unit_s& unit, Loading& loading)
{
    const DispatchFacts* group = nullptr;
    for (const DispatchFacts& f : unit.dispatches)
        if (f.branch_record) group = &f;
    if (group == nullptr || d.n_deps == 0) return;
    const std::string who = "meta that contradicts itself: unit '" + unit.name + "' dispatch group '" + group->name + "' ";
    SegFacts& S = unit.seg;
    try {
        const auto find = [&](const RefFacts& r, const char* what) -> eg_unit_s* {
            if (r.name == unit.name && r.digest == unit.digest) return &unit;
            for (std::int32_t k = 0; k < d.n_deps; ++k) {
                check_handle(ctx.units, d.deps[k], "eg_unit_load_desc.deps[i]");
                if (d.deps[k]->name == r.name && d.deps[k]->digest == r.digest) return d.deps[k];
            }
            refuse(EG_BAD_REQUEST, "unit '" + unit.name + "': the " + what + " '" + r.name + "' of dispatch group '" + group->name + "' is not in deps");
        };
        const auto member = [&](eg_unit_s* m, const char* what) {
            if (m != &unit) {
                loading.take(m);
                S.held.push_back(m);
            }
            for (const SlotFacts& sl : m->slots)
                if (m != &unit && sl.like >= 0)
                    refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': the " + what + " '" + m->name + "' of dispatch group '" + group->name +
                           "' has the slot '" + sl.name + "' sized like another slot: not written in a SEGMENTED group");
            // the planned unit alone may be a derived unit: the group's other units are the plan's own, never a unit of a runner
            if (!m->companions.empty() || !m->cells.empty() || (m != &unit && m->derived.present) || m->index_count_slot >= 0 || m->finish.steps_slot >= 0)
                refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': the " + what + " '" + m->name + "' of dispatch group '" + group->name +
                       "' has cells, companions, a derived role, an index set or a steps word: not written in a SEGMENTED group");
            if (m != &unit && (m->box_t > 0 || m->dev_box_t > 0))    // the group's own box is refused with its plan; a member's is read by no launcher
                refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': the " + what + " '" + m->name + "' of dispatch group '" + group->name +
                       "' has a thread box: not written in a SEGMENTED group");
            if (!m->stages.empty() && (m->stages.size() != 1 || !m->stages[0].self))    // a member that is one stage of itself, over its own scratch planes
                refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': the " + what + " '" + m->name + "' of dispatch group '" + group->name +
                       "' is split in stages that are not itself alone (a group whose branches are stages of one unit sharing its scratch planes): "
                       "each unit of a SEGMENTED group is one stage of itself with its own scratch planes");
            if (!m->stages.empty()
                && m->stages[0].space
                    != EG_STAGE_SAMPLES) // a member launches over the samples of
                                       // the group's launch, never one call
                refuse(EG_NOT_WRITTEN,
                    "unit '" + unit.name + "': the " + what + " '" + m->name
                        + "' of dispatch group '" + group->name
                        + "' runs once per "
                        + (m->stages[0].space == EG_STAGE_RUN ? "run" : "key")
                        + ": a member of a SEGMENTED group runs over the samples "
                          "of its launch");
            for (const TeamPlaneFacts& t : m->team_planes)
                if (t.unit == EG_UNIT_KEY || t.fill_promised)
                    refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': the " + what + " '" + m->name + "' of dispatch group '" + group->name +
                           "' has the keyed or refilled scratch plane '" + t.name + "': not written in a SEGMENTED group");
        };
        const auto record_of = [&](const eg_unit_s& m, bool branch, bool classify, std::int32_t strategy) -> const DispatchFacts* {
            for (const DispatchFacts& f : m.dispatches)
                if (f.name == group->name && f.k == group->k && f.strategy == strategy && f.branch_record == branch && f.classify_record == classify) return &f;
            return nullptr;
        };
        S.name = group->name;
        S.k = group->k;
        S.dynamic = group->has_sweep;
        S.offsets_slot = group->offsets;
        S.class_slot = group->cls;
        S.stale_slot = group->stale;
        S.access = unit.access;
        S.own_slots = unit.slots.size();
        std::vector<const DispatchFacts*> records;
        for (std::int32_t j = 0; j < group->k; ++j) {
            eg_unit_s* b = find(group->branches[static_cast<std::size_t>(j)], "branch");
            const DispatchFacts* r = record_of(*b, true, false, EG_DISPATCH_SEGMENTED);
            if (r == nullptr || r->has_sweep != S.dynamic)
                refuse(EG_BAD_REQUEST, who + "names branch '" + b->name + "', whose own record is not that group's (its name, k or selector kind differ)");
            member(b, "branch");
            if (!b->stages.empty() && b->stages[0].team)
                refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': the branch '" + b->name + "' of dispatch group '" + group->name + "' is a team stage, which is not written in a SEGMENTED group");
            S.branches.push_back(b);
            records.push_back(r);
            S.access = std::max(S.access, b->access);
        }
        eg_unit_s* other = nullptr;
        const DispatchFacts* other_rec = nullptr;
        if (S.dynamic) {
            other = S.sweep = find(group->sweep, "sweep unit");
            other_rec = record_of(*other, false, false, EG_DISPATCH_SWITCH);
            if (other_rec == nullptr)
                refuse(EG_BAD_REQUEST, who + "names sweep unit '" + other->name + "', which carries no SWITCH record of that name and k");
            if (other->active_map_slot < 0)
                refuse(EG_BAD_REQUEST, who + "names sweep unit '" + other->name + "', which has no active set (it runs over the stale samples)");
        } else {
            other = S.classify = find(group->classify, "classify unit");
            other_rec = record_of(*other, false, true, EG_DISPATCH_SEGMENTED);
            if (other_rec == nullptr)
                refuse(EG_BAD_REQUEST, who + "names classify unit '" + other->name + "', which carries no classify record of that name and k");
        }
        member(other, S.dynamic ? "sweep unit" : "classify unit");
        if (!S.dynamic && !other->stages.empty())    // the classify unit is launched over its own slots alone
            refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': the classify unit '" + other->name + "' of dispatch group '" + group->name + "' is split, which is not written in a SEGMENTED group");
        if (S.dynamic && !other->stages.empty() && other->stages[0].team && other->stages[0].grid != EG_GRID_LANES)
            refuse(EG_NOT_WRITTEN, "unit '" + unit.name + "': the sweep unit '" + other->name + "' of dispatch group '" + group->name +
                   "' is a team stage over a grid that is not the lanes', which is not written in a SEGMENTED group");
        S.access = std::max(S.access, other->access);
        const auto compatible = [&](const SlotFacts& a, const SlotFacts& b, const eg_unit_s& m) {
            if (a.role != b.role || a.dtype != b.dtype || a.rank != b.rank || a.shape != b.shape)
                refuse(EG_BAD_REQUEST, who + "slot '" + b.name + "' of '" + m.name + "' is not the slot of that name in '" + unit.name + "' (role, dtype or shape differ)");
        };
        std::vector<eg_unit_s*> members = S.branches;
        members.push_back(other);
        const eg_unit_s* first_finisher = nullptr;
        for (std::size_t mi = 0; mi < members.size(); ++mi) {
            const eg_unit_s& m = *members[mi];
            const DispatchFacts* rec = mi < records.size() ? records[mi] : other_rec;
            std::vector<std::int32_t> join(m.slots.size(), -1);
            for (std::size_t j = 0; j < m.slots.size(); ++j) {
                const std::int32_t js = static_cast<std::int32_t>(j);
                if (&m == &unit) {
                    join[j] = js;
                    continue;
                }
                if (mi >= records.size() && S.dynamic && js == m.active_map_slot) { join[j] = SegFacts::kMap; continue; }
                if (mi >= records.size() && S.dynamic && js == m.active_count_slot) { join[j] = SegFacts::kCount; continue; }
                if (mi < records.size() && js == rec->offsets) { join[j] = S.offsets_slot; continue; }
                if (mi < records.size() && S.dynamic && js == rec->cls) {
                    compatible(unit.slots[static_cast<std::size_t>(S.class_slot)], m.slots[j], m);    // one class plane, read at one width
                    join[j] = S.class_slot;
                    continue;
                }
                if (mi < records.size() && S.dynamic && js == rec->stale) { join[j] = S.stale_slot; continue; }
                if (mi >= records.size() && !S.dynamic && js == rec->cls) {    // the classify unit's class plane: one for the group, eagle's
                    if (S.class_slot < 0) {
                        SlotFacts cs = m.slots[j];
                        cs.made = true;
                        unit.slots.push_back(std::move(cs));
                        S.class_slot = static_cast<std::int32_t>(unit.slots.size()) - 1;
                    }
                    compatible(unit.slots[static_cast<std::size_t>(S.class_slot)], m.slots[j], m);    // one class plane, read at one width
                    join[j] = S.class_slot;
                    continue;
                }
                const SlotFacts& sl = m.slots[j];
                if (sl.made && &m != &unit) continue;    // the member's own plane (the scratch of its split): eagle makes it per member, no caller slot
                for (std::size_t u = 0; u < unit.slots.size() && join[j] < 0; ++u)
                    if (unit.slots[u].name == sl.name && !(sl.role == EG_ROLE_NSAMPLES && unit.slots[u].role != EG_ROLE_NSAMPLES)) {
                        compatible(unit.slots[u], sl, m);
                        join[j] = static_cast<std::int32_t>(u);
                    }
                if (join[j] < 0) {    // a slot only this unit has: the group's too, after the branch unit's own
                    unit.slots.push_back(sl);
                    unit.slots.back().made = false;
                    join[j] = static_cast<std::int32_t>(unit.slots.size()) - 1;
                }
            }
            // the mask that takes a sample out of the sort is one a member finishes samples in: it stops them in every launch. Another mask
            // may be a value the units read, so its samples are launched and each unit applies its own guard
            if (m.finish.present) {
                const std::int32_t finished
                    = join[static_cast<std::size_t>(m.finish.mask_slot)];
                if (S.mask_slot < 0) {
                    S.mask_slot    = finished;
                    first_finisher = &m;
                } else if (finished != S.mask_slot) {
                    // the sort takes samples out by one mask: ones finished in
                    // a second would stay in it
                    refuse(EG_BAD_REQUEST,
                        "meta that contradicts itself: unit '" + unit.name
                            + "': the members '" + first_finisher->name
                            + "' and '" + m.name + "' of dispatch group '"
                            + group->name + "' finish different masks ('"
                            + unit.slots[static_cast<std::size_t>(S.mask_slot)]
                                .name
                            + "', '"
                            + unit.slots[static_cast<std::size_t>(finished)]
                                .name
                            + "'); a SEGMENTED group finishes one mask");
                }
            }
            S.join.push_back(std::move(join));
        }
        for (std::size_t mi = 0; mi < members.size(); ++mi)    // the unit itself: its slots now include the group's extra ones
            if (members[mi] == &unit) {
                S.join[mi].resize(unit.slots.size());
                std::iota(S.join[mi].begin(), S.join[mi].end(), 0);
            }
        S.present = true;
    } catch (...) {
        S = SegFacts{};
        throw;
    }
}

/** @brief A unit library the door holds: its handle (null until its first load
 * returns), the descriptor it was loaded under, and its holds: the door loads
 * of it plus the loader calls (dlopen, dlclose) on it in flight. The entry and
 * its descriptor live while it has a hold, so a load and a close of one file,
 * or two loads, never see the descriptor closed or its number reused under
 * them. */
struct OpenLibrary {
    void* handle;
    int fd;
    int holds;
};

/**
 * @brief Every unit library the door holds across contexts, by the identity
 * (device, inode) of its file.
 *
 * LOCK ORDER: `library_lock` covers the edits of `open_libraries` only. It is
 * never held across dlopen or dlclose, and never taken under a context's lock
 * (`Context::lock`): eg_unit_load opens the library before it takes the
 * context's lock, and a library is closed after that lock is open. A library's
 * constructors and destructors are foreign code that may call the door, from
 * any thread.
 */
std::mutex library_lock;
std::map<std::pair<dev_t, ino_t>, OpenLibrary> open_libraries;
using LibraryEntry = std::map<std::pair<dev_t, ino_t>, OpenLibrary>::iterator;

#if defined(__linux__)
/** @brief The name the loader is given for the library file open as @p fd. */
std::string fd_spelling(int fd) { return "/proc/self/fd/" + std::to_string(fd); }
#endif

/**
 * @brief Drop one hold of @p entry, under `library_lock` (held by @p guard);
 * the last one removes the entry, releases the lock and closes its descriptor,
 * unless the loader still holds the object by that descriptor's name.
 */
void drop_hold(std::unique_lock<std::mutex>& guard, LibraryEntry entry)
{
    if (--entry->second.holds > 0)
        return;
    const int fd = entry->second.fd;
    open_libraries.erase(entry);
    guard.unlock();
#if defined(__linux__)
    // An object that outlives its dlclose (a handle another caller leaked, a
    // pinned library) keeps the name it was loaded under; closing the
    // descriptor would let a later file reuse that name and be answered by the
    // old object.
    if (void* lingering
        = ::dlopen(fd_spelling(fd).c_str(), RTLD_LAZY | RTLD_NOLOAD)) {
        ::dlclose(lingering);
        return;
    }
#endif
    ::close(fd);
}

/**
 * @brief Load the library file at @p path and count this load.
 *
 * dlopen answers an object already loaded under the same path name without reading the file, so a library rebuilt
 * in place would come back as the old one. On Linux the loader is given the name of an open descriptor instead: no
 * loaded object carries it while the door holds the descriptor, and a replaced file is another file, read afresh.
 * The loader adds every new name that reaches an object by its file identity to that object, so a file the door
 * holds already is reloaded under the name it has (no second name to keep alive). The descriptor of a library stays
 * open while the library lives, so its name cannot be reused. Elsewhere the loader reads the file at @p path itself.
 */
void* open_library(const char* path) {
    int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    struct stat identity;
    if (fd < 0 || ::fstat(fd, &identity) != 0) {
        const std::string why = std::strerror(errno);
        if (fd >= 0) ::close(fd);
        refuse(EG_FAULT, std::string("the unit library '") + path + "' does not load: " + why);
    }
    std::unique_lock<std::mutex> guard(library_lock);
    const LibraryEntry entry
        = open_libraries
              .try_emplace({ identity.st_dev, identity.st_ino },
                  OpenLibrary{ nullptr, fd, 0 })
              .first;
    if (entry->second.fd != fd)
        ::close(fd); // the door holds this file already, under the entry's
                     // descriptor
    ++entry->second.holds;
#if defined(__linux__)
    const std::string spelling = fd_spelling(entry->second.fd);
    const char* name = spelling.c_str();
#else
    const char* name = path;
#endif
    guard.unlock();
    void* library = ::dlopen(name, RTLD_NOW | RTLD_LOCAL);
    const char* why          = library == nullptr ? ::dlerror() : nullptr;
    const std::string reason = why ? why : "unknown";
    guard.lock();
    if (library != nullptr) {
        entry->second.handle = library;
        return library;
    }
    drop_hold(guard, entry);
    refuse(EG_FAULT,
        std::string("the unit library '") + path
            + "' does not load: " + reason);
}

}  // namespace

void close_library(void* library) {
    std::unique_lock<std::mutex> guard(library_lock);
    const LibraryEntry entry = std::find_if(open_libraries.begin(),
        open_libraries.end(),
        [library](const auto& open) { return open.second.handle == library; });
    if (entry == open_libraries.end())
        return; // a handle this door did not open: not its to close
    guard.unlock(); // the load being dropped is the entry's hold until dlclose
                    // returns
    ::dlclose(library);
    guard.lock();
    drop_hold(guard, entry);
}

namespace {

/** @brief The request of an eg_unit_load: @p out cleared and the descriptor
 * read, or the refusal. */
eg_unit_ref read_load_request(const eg_unit_load_desc* desc, eg_unit** out)
{
    if (out == nullptr) refuse(EG_BAD_REQUEST, "eg_unit_load: out is NULL");
    *out = nullptr;
    return read_desc(read_input(desc, "eg_unit_load_desc"));
}

} // namespace

LibraryOpening::LibraryOpening(
    eg_ctx* head, const eg_unit_load_desc* desc, eg_unit** out) noexcept
{
    if (head_kind(head) != HeadKind::Live)
        return;
    const Context& ctx = *head->body;
    if (forked(ctx)
        || ctx.holder.load(std::memory_order_relaxed)
            == std::this_thread::get_id())
        return;
    try {
        read_load_request(desc, out);
    } catch (...) {
        return; // the call's body refuses the request again, under the lock,
                // where the reason is written
    }
    try {
        library_ = open_library(desc->path);
    } catch (const Refusal& r) {
        refusal_.emplace(r);
    } catch (const std::exception& e) {
        refusal_.emplace(EG_FAULT, e.what());
    }
}

LibraryOpening::~LibraryOpening()
{
    if (library_ != nullptr)
        close_library(library_);
}

void* LibraryOpening::take()
{
    if (refusal_)
        throw *refusal_;
    if (library_ == nullptr)
        refuse(EG_FAULT,
            "eg_unit_load: the unit library was not opened before the call "
            "took the context");
    return std::exchange(library_, nullptr);
}

/** @brief eg_unit_load: find, check, resolve the library @p opening opened; the
 * library stays open while referenced. */
void unit_load(Context& ctx, const eg_unit_load_desc* desc, eg_unit** out,
    LibraryOpening& opening)
{
    const eg_unit_ref ref = read_load_request(desc, out);
    // The unit record is made before it takes the library: a failed load owes
    // the library's close through it (``Owed``).
    std::unique_ptr<eg_unit_s> unit(new eg_unit_s);
    unit->ctx     = &ctx;
    void* library = opening.take();
    unit->library = library;
    Loading loading(ctx);
    try {
        void* sym = ::dlsym(library, EG_UNIT_LIBRARY_META_SYMBOL);
        if (sym == nullptr)
            refuse(EG_FAULT, std::string("the unit library '") + desc->path + "' lacks " +
                   EG_UNIT_LIBRARY_META_SYMBOL +
                   ": it was built by an earlier release; build it again with this release");
        const eg_library_meta* lib = reinterpret_cast<eg_unit_library_meta_fn>(sym)();
        std::int32_t index = -1;
        const eg_unit_meta m = find_unit(lib, ref, index);
        unit->name = ref.name;
        unit->path = desc->path;
        unit->index = index;
        std::memcpy(unit->digest.data(), m.digest, EG_DIGEST_BYTES);
        read_unit(m, library, *unit);
        if (!unit->stages.empty())
            resolve_stages(
                ctx, read_input(desc, "eg_unit_load_desc"), *unit, loading);
        resolve_segmented(
            ctx, read_input(desc, "eg_unit_load_desc"), *unit, loading);
        resolve_auto(
            ctx, read_input(desc, "eg_unit_load_desc"), *unit, loading);
        ctx.units.insert(unit.get());
        loading.commit();
        *out = unit.release();
    } catch (...) {
        device_unit_free(*unit);
        ctx.owed.add(unit.release());
        throw;
    }
}

const char* made_reason(const eg_unit_s& unit, std::int32_t slot)
{
    const SlotFacts& s = unit.slots[static_cast<std::size_t>(slot)];
    if (slot == unit.finish.counter_slot)
        return "is the finished counter: eagle makes it, do not pass it";
    if (slot == unit.fault_slot)
        return "is the fault cell of a checked unit: eagle makes it, do not "
               "pass it";
    if (s.role == EG_ROLE_NSAMPLES)
        return "is the sample count: eagle passes it, do not bind it";
    if (s.role == EG_ROLE_EXTENT)
        return "is the extent of a plane's runtime axis: eagle reads it from "
               "that plane, do not bind it";
    if (s.scratch_plane >= 0)
        return "is a per-sample scratch plane: eagle makes it, do not pass it";
    if (s.made)
        return "is a companion or compensation plane: eagle makes it, do not "
               "pass it";
    return nullptr;
}

std::vector<std::int32_t> made_slots(const eg_unit_s& unit)
{
    std::vector<std::int32_t> made;
    for (std::int32_t i = 0; i < static_cast<std::int32_t>(unit.slots.size());
        ++i)
        if (made_reason(unit, i) != nullptr
            || unit.slots[static_cast<std::size_t>(i)].optional_made)
            made.push_back(i);
    return made;
}

/** @brief eg_unit_made_slots: the slots the library supplies, counted then
 * filled. */
void unit_made_slots(Context& ctx, const eg_unit_s* unit, std::int32_t cap,
    std::int32_t* slots, std::int32_t* n)
{
    check_handle(ctx.units, unit, "unit");
    if (n == nullptr)
        refuse(EG_BAD_REQUEST, "eg_unit_made_slots: n is NULL");
    const std::vector<std::int32_t> made = made_slots(*unit);
    *n = static_cast<std::int32_t>(made.size());
    if (cap > 0 && slots == nullptr)
        refuse(
            EG_BAD_REQUEST, "eg_unit_made_slots: slots is NULL with cap > 0");
    if (cap < 0 || (cap > 0 && cap < *n))
        refuse(EG_BAD_REQUEST,
            "eg_unit_made_slots: cap " + std::to_string(cap) + " is below the "
                + std::to_string(*n) + " slots the library makes");
    if (cap > 0)
        std::copy(made.begin(), made.end(), slots);
}

/** @brief eg_unit_slot_names: the slot table of the unit, counted then filled.
 */
void unit_slot_names(Context& ctx, const eg_unit_s* unit, std::int32_t cap,
    const char** names, std::int32_t* n)
{
    check_handle(ctx.units, unit, "unit");
    if (n == nullptr)
        refuse(EG_BAD_REQUEST, "eg_unit_slot_names: n is NULL");
    *n = static_cast<std::int32_t>(unit->slots.size());
    if (cap > 0 && names == nullptr)
        refuse(
            EG_BAD_REQUEST, "eg_unit_slot_names: names is NULL with cap > 0");
    if (cap < 0 || (cap > 0 && cap < *n))
        refuse(EG_BAD_REQUEST,
            "eg_unit_slot_names: cap " + std::to_string(cap) + " is below the "
                + std::to_string(*n) + " slots of the unit");
    for (std::int32_t i = 0; cap > 0 && i < *n; ++i)
        names[i] = unit->slots[static_cast<std::size_t>(i)].name.c_str();
}

/** @brief Drop one reference to @p unit; the last one owes the close of its
 * library (``Owed``). */
void unit_release(Context& ctx, eg_unit_s* unit)
{
    if (--unit->refs > 0) return;
    ctx.units.erase(unit);
    for (StageFacts& st : unit->stages)
        if (st.held) unit_release(ctx, st.unit);
    for (eg_unit_s* h : unit->seg.held) unit_release(ctx, h);
    if (unit->auto_seg != nullptr) unit_release(ctx, unit->auto_seg);
    device_unit_free(*unit);
    ctx.owed.add(unit); // the library's static destructors are foreign code:
                        // closed once the lock is open
}

}  // namespace door
}  // namespace eagle
