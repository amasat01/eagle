// SPDX-License-Identifier: Apache-2.0

// The door's internal state: the context and the handles made from it.
//
// Every exported function of eg_door.h is a shim in abi.cpp that enters the
// context through `call` below. The shim queues a second thread, and refuses a forked
// child and a context refused at creation BEFORE the body runs; the body
// refuses by throwing `Refusal`, and `call` turns every exception into a
// status plus the reason text in the context. No exception leaves `call`.
#pragma once

#include "eagle/cpu/DeviceProps.h"
#include "eagle/door/CellElement.h"
#include "eagle/door/Refusal.h"
#include "eagle/door/eg_door.h"
#include "eagle/door/eg_unit_meta.h"
#include "eagle/exec/HostScratch.h"
#include "eagle/exec/Partition.h"
#include "eagle/policy/Dispatch.h"
#include "plugin/dlpack.h"
#include "plugin/gref_layout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <unistd.h>

namespace eagle {
namespace door {
struct Context;
} // namespace door
} // namespace eagle
using eagle::door::Context;

namespace eagle {
namespace door {

/**
 * @brief Refuse a struct whose @p size is not this door's ``sizeof(T)``: the
 * door reads and writes only structs of its own size (eg_door.h, STRUCTS).
 */
template<class T>
void check_struct_size(std::uint32_t size, const std::string& what)
{
    if (size != sizeof(T))
        refuse(EG_BAD_REQUEST,
            what + ": size " + std::to_string(size) + ", this door's is "
                + std::to_string(sizeof(T)));
}

/** @brief Refuse a non-zero reserved member @p value named @p what (eg_door.h,
 * RESERVED). */
template<class V>
void check_reserved(V value, const std::string& what)
{
    if (value != 0)
        refuse(EG_BAD_REQUEST, what + ": not 0");
}

/** @brief How many of ``reserved0`` .. ``reserved7`` struct @p T has. Each
 * overload below asserts that it checks exactly that many, so a struct with a
 * reserved member no overload checks does not compile. */
template<class T>
constexpr int reserved_count()
{
    int n = 0;
    if constexpr (requires(const T& d) { d.reserved0; })
        ++n;
    if constexpr (requires(const T& d) { d.reserved1; })
        ++n;
    if constexpr (requires(const T& d) { d.reserved2; })
        ++n;
    if constexpr (requires(const T& d) { d.reserved3; })
        ++n;
    if constexpr (requires(const T& d) { d.reserved4; })
        ++n;
    if constexpr (requires(const T& d) { d.reserved5; })
        ++n;
    if constexpr (requires(const T& d) { d.reserved6; })
        ++n;
    if constexpr (requires(const T& d) { d.reserved7; })
        ++n;
    return n;
}

/** @brief The reserved members of each INPUT struct that has them. A struct
 * with a reserved member and no overload does not compile (the template
 * below); the unit meta records have theirs beside their reader (Unit.cpp). */
inline void check_reserved_members(
    const eg_unit_ref& d, const std::string& what)
{
    check_reserved(d.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_ref>() == 1);
}
/** @brief Refuse BAD_REQUEST a non-zero reserved member of @p d, naming it after @p what. */
inline void check_reserved_members(
    const eg_unit_load_desc& d, const std::string& what)
{
    check_reserved(d.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_unit_load_desc>() == 1);
}
/** @brief Refuse BAD_REQUEST a non-zero reserved member of @p d, naming it after @p what. */
inline void check_reserved_members(
    const eg_runner_desc& d, const std::string& what)
{
    check_reserved(d.reserved0, what + ".reserved0");
    check_reserved(d.reserved1, what + ".reserved1");
    static_assert(reserved_count<eg_runner_desc>() == 2);
}
/** @brief Refuse BAD_REQUEST a non-zero reserved member of @p d, naming it after @p what. */
inline void check_reserved_members(
    const eg_scan_desc& d, const std::string& what)
{
    check_reserved(d.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_scan_desc>() == 1);
}
/** @brief Refuse BAD_REQUEST a non-zero reserved member of @p d, naming it after @p what. */
inline void check_reserved_members(
    const eg_reorder_desc& d, const std::string& what)
{
    check_reserved(d.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_reorder_desc>() == 1);
}
/** @brief Refuse BAD_REQUEST a non-zero reserved member of @p d, naming it after @p what. */
inline void check_reserved_members(
    const eg_plane_desc& d, const std::string& what)
{
    check_reserved(d.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_plane_desc>() == 1);
}
/** @brief Refuse BAD_REQUEST a non-zero reserved member of @p d, naming it after @p what. */
inline void check_reserved_members(
    const eg_fft_desc& d, const std::string& what)
{
    check_reserved(d.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_fft_desc>() == 1);
}
/** @brief Refuse BAD_REQUEST a non-zero reserved member of @p d, naming it after @p what. */
inline void check_reserved_members(
    const eg_gemm_desc& d, const std::string& what)
{
    check_reserved(d.reserved0, what + ".reserved0");
    static_assert(reserved_count<eg_gemm_desc>() == 1);
}
/** @brief Refuse BAD_REQUEST a non-zero reserved member of @p d, naming it after @p what. */
inline void check_reserved_members(
    const eg_record_end_desc& d, const std::string& what)
{
    check_reserved(d.reserved0, what + ".reserved0");
    check_reserved(d.reserved1, what + ".reserved1");
    static_assert(reserved_count<eg_record_end_desc>() == 2);
}
/** @brief Refuse BAD_REQUEST a non-zero reserved member of @p d, naming it after @p what. */
inline void check_reserved_members(
    const eg_graph_reverse_desc& d, const std::string& what)
{
    check_reserved(d.reserved0, what + ".reserved0");
    check_reserved(d.reserved1, what + ".reserved1");
    check_reserved(d.reserved2, what + ".reserved2");
    static_assert(reserved_count<eg_graph_reverse_desc>() == 3);
}
template<class T>
    requires(reserved_count<T>() == 0)
/** @brief Refuse BAD_REQUEST a non-zero reserved member of @p d, naming it after @p what. */
void check_reserved_members(const T&, const std::string&)
{
}

/** @brief Read the INPUT struct @p in, refused unless it is of this door's
 * size and its reserved members are 0. */
template<class T>
T read_input(const T* in, const char* what)
{
    if (in == nullptr) refuse(EG_BAD_REQUEST, std::string(what) + " is NULL");
    check_struct_size<T>(in->struct_size, what);
    check_reserved_members(*in, what);
    return *in;
}

/** @brief Check the INPUT array @p array of @p n structs named @p what: element
 * 0's size before any other element is addressed, then each element's size and
 * reserved members in order (eg_door.h, ARRAYS). */
template<class T>
void check_input_array(const T* array, std::int32_t n, const std::string& what)
{
    for (std::int32_t k = 0; k < n; ++k) {
        const std::string at = what + "[" + std::to_string(k) + "]";
        check_struct_size<T>(array[k].struct_size, at);
        check_reserved_members(array[k], at);
    }
}

/** @brief Write @p value into the OUTPUT struct @p out, whole, refused unless
 * it is of this door's size. */
template <class T>
void write_output(T* out, T value, const char* what) {
    if (out == nullptr) refuse(EG_BAD_REQUEST, std::string(what) + " is NULL");
    check_struct_size<T>(out->struct_size, what);
    value.struct_size = sizeof(T);
    *out              = value;
}

/** @brief One argument slot of a loaded unit, as eg_bind and eg_launch read it. */
struct SlotFacts {
    std::int32_t role = 0;  ///< EG_ROLE_*, as in the meta (what the slot holds)
    std::int32_t dtype = 0;  ///< EG_DTYPE_*: the element type on the wire
    std::string name;  ///< the declared name; refusals quote it
    std::int32_t rank = 0;  ///< the rank of the per-sample component
    std::vector<std::int64_t> shape;          ///< ``rank`` extents; the plane is (*shape, n)
    bool mirror = false;                      ///< passed as the 40-byte GRefMirror, else the 32-byte handle
    bool gathered = false;                    ///< a compact (rows, cols, m) matrix read at sample indices: m is not the sample count
    std::vector<std::uint8_t> keep;           ///< gathered: 1 for each sample axis the matrix varies along (empty: m unchecked)
    bool shared = false;                      ///< a LOOKUP with no sample axis: one value for every sample, bound flat
    bool param_plane = false;                 ///< a LOOKUP read at index 0 only (a parameter in a one-cell plane); validated, not acted on
    /** @brief One named axis of a zeroed PLANE_OUT plane: a static extent, or -1 and the sample axis whose extent it shares. */
    struct Axis {
        std::string label;  ///< the axis name, empty: unnamed
        std::int64_t extent      = -1;  ///< the static extent, -1: runtime
        int sample_axis          = -1;  ///< the sample axis whose extent a runtime axis shares, else -1
        std::int32_t extent_slot = -1;  ///< the EG_ROLE_EXTENT slot eagle fills with this axis's extent, else -1
    };
    std::vector<Axis> axes; ///< a plane with named axes: they follow its
                            ///< payload extents (empty: any compact plane)
    bool made = false;                        ///< eagle's own plane (a companion): never bound by the caller
    bool cell = false;                        ///< a cell's slot: the caller binds the finished (1,) cell, the kernel reads eagle's rows
    bool zeroed = false;                      ///< a PLANE_OUT slot whose writes only accumulate (EG_SLOT_ZEROED)
    std::int32_t keys_of = -1;                ///< a kept PLANE_OUT slot a KEYS stage writes (a block sum's output): the keyed record whose keys it holds, else -1
    std::int32_t like = -1;                   ///< a plane sized like the bound plane of this LOOKUP slot (its ndim and extents), else -1
    bool optional_made = false;               ///< eagle makes the plane unless the caller binds one (the AUTO mix counters)
    std::int64_t min_elements = 0;            ///< a caller's plane of an optional_made slot holds at least this many elements
    std::int32_t scratch_plane
        = -1; ///< a unit without stages: the SAMPLE team plane this made slot
              ///< is (eagle binds it at plan creation), else -1
};

/** @brief A written plane whose writes only accumulate: made zeroed when the runtime makes it, folded into when bound. */
inline bool zeroed_out(const SlotFacts& s) { return s.role == EG_ROLE_PLANE_OUT && s.zeroed; }
/** @brief A written plane the caller's own values stay in (a store target). */
inline bool kept_out(const SlotFacts& s) { return s.role == EG_ROLE_PLANE_OUT && !s.zeroed; }

/** @brief Whether @p dtype is a signed index width a control plane (a steps word or plane, a class plane, the tape switch) may
 *  state: its table row's, int32, or int64. */
inline bool index_dtype(std::int32_t dtype) { return dtype == EG_DTYPE_INT32 || dtype == EG_DTYPE_INT64; }
/** @brief The bytes of one element of a control plane of index dtype @p dtype (index_dtype): 4 or 8. */
inline std::size_t index_bytes(std::int32_t dtype) { return dtype == EG_DTYPE_INT32 ? 4 : 8; }
/** @brief Element @p i of a signed integer plane of @p bytes (4 or 8) per element at @p data, widened to 64 bits. */
inline std::int64_t index_at(const void* data, std::size_t bytes, std::size_t i) {
    const char* at = static_cast<const char*>(data) + i * bytes;
    if (bytes == 4) {
        std::int32_t v = 0;
        std::memcpy(&v, at, sizeof(v));
        return v;
    }
    std::int64_t v = 0;
    std::memcpy(&v, at, sizeof(v));
    return v;
}
/** @brief Store @p v as element @p i of a signed integer plane of @p bytes (4 or 8) per element at @p data; the caller holds
 *  @p v in the plane's range. */
inline void put_index(void* data, std::size_t bytes, std::size_t i, std::int64_t v) {
    char* at = static_cast<char*>(data) + i * bytes;
    if (bytes == 4) {
        const std::int32_t narrow = static_cast<std::int32_t>(v);
        std::memcpy(at, &narrow, sizeof(narrow));
    } else {
        std::memcpy(at, &v, sizeof(v));
    }
}

/** @brief The fact of target record @p t named @p name, nullptr: it states none. */
inline const eg_unit_fact* find_fact(const eg_unit_target& t, const char* name)
{
    for (std::int32_t i = 0; i < t.n_facts; ++i)
        if (std::strcmp(t.facts[i]->name, name) == 0) return t.facts[i];
    return nullptr;
}

/** @brief A compensation companion eagle makes beside the target the caller binds, and the fold it runs after each launch. */
struct CompanionFacts {
    std::int32_t slot = -1, target = -1;  ///< the companion's slot (eagle-made), and the slot it compensates
    eagle::exec::HostBody fold = nullptr; ///< the host fold entry, nullptr: the
                                          ///< unit's library has none
    std::string device_fold_name;             ///< the fold function's name in the device image, empty: none
    std::uint64_t device_fold = 0;            ///< that function (a CUfunction) once the image is loaded, 0: none
};

/** @brief What the rows of a cell folded by @p op hold in a unit of @p precision: the one place that decides it. */
CellElement cell_element(std::int32_t precision, eg_reduce_op op);

/** @brief The element type of a row plane holding @p element: one emulated partial is one unsigned element of its width. */
DLDataType cell_row_dtype(CellElement element);

/** @brief One component of a cell: its row slot and the fold (SUM is refused: the meta states no compensation slot). */
struct CellFacts {
    std::int32_t slot = -1;  ///< the cell's row slot
    eg_reduce_op op = EG_REDUCE_SUM;  ///< the fold of the cell's rows
    std::int32_t comp = -1;                   ///< SUM: the row slot of its compensation; MAX, MIN: of the winners' indices; else -1
    bool position = false;                    ///< MAX, MIN: the cell takes the index of the winner, not its value
    std::string name;                         ///< the cell's name (a column's slot is named <cell>_<k> when the cell has several)
};

/** @brief One cell column of a split unit's stages: the rows its stage writes and where they fold (a source slot of the caller's, or a
 *  cell plane eagle makes and later stages read by this name). */
struct SplitCell {
    bool position = false;                    ///< MAX, MIN: the cell takes the index of the winner, not its value (see CellFacts)
    std::int32_t stage = 0, row_slot = -1, comp_slot = -1, source = -1;  ///< the stage whose rows these are; the row slot, the compensation row slot and the source slot they fold into, -1: none
    eg_reduce_op op = EG_REDUCE_SUM;  ///< the fold, EG_REDUCE_*
    std::string name;  ///< the cell's name, joined by the stages' cells_in and cells_out
};

/** @brief One measured row of steps_reverse AUTO: the narrowest and widest regime where FUSED won at (width, k). */
struct StepsRow {
    std::int64_t width = 0, k = 0;  ///< the state width and the K (steps per fused launch) of the row
    double lo = 0.0, hi = 0.0;  ///< the narrowest and widest regime of the row
};

/** @brief A target's measured rows of steps_reverse AUTO, copied from eg_unit_steps_table; no rows: AUTO picks PER_STEP. */
struct StepsTable {
    bool per_resident = false;       ///< the regime is n / (SMs * resident threads per SM), else the sample count n
    std::vector<StepsRow> rows;  ///< the measured rows
};

/** @brief A unit's finish record, as eg_runner_new and eg_run read it. */
struct FinishFacts {
    bool present = false;  ///< whether the unit states a finish record
    std::int32_t mask_slot = -1;     ///< the TERMINATED slot it marks
    std::int32_t counter_slot = -1;  ///< the uint32 LOOKUP cell eagle makes
    std::int64_t steps = 0;          ///< steps one launch takes, >= 1; EG_STEPS_AUTO
    std::int32_t steps_slot = -1;    ///< AUTO: the int64 LOOKUP word the runner sets per launch
    std::int64_t steps_max = 0;      ///< AUTO: the most steps one launch takes
    std::uint32_t flags = 0;         ///< EG_FINISH_*
    std::int64_t ops = 0;            ///< one step's operation count the launch rules read (fp64_ops_ir, else step_ops), 0: none
    std::int32_t n_events = 0;       ///< the stop rule's comparisons (a GUARD link's event is below it)
    StepsTable host_reverse, device_reverse;   ///< the measured rows of steps_reverse AUTO, per target
};

/** @brief A derived unit's record (eg_unit_derived), copied at eg_unit_load; eg_runner_new checks it
 *  against the runner's primal. */
struct DerivedFacts {
    struct Taped { std::int32_t slot = -1, row0 = 0, rows = 0; };   ///< the primal slot, and the tape rows [row0, row0 + rows) that hold it
    struct Link { std::int32_t slot = -1, what = -1, of_slot = -1; std::uint32_t reduced = 0; std::int32_t form = -1; };   ///< slot (in this unit), what (EG_WHAT_*), of_slot (the slot it refers to), reduced (GRAD only: 1 when summed over samples), form (EG_FORM_*)
    bool present = false;  ///< whether the unit states a derived record
    std::int32_t role = -1, of_unit = -1, tape_slot = -1, tape_rows = 0, steps_slot = -1, tape_on_slot = -1;  ///< EG_DERIVED_*, the primal's unit index, the tape slot, rows per recorded step, the steps slot and the tape switch slot (the members of eg_unit_derived); -1 or 0: none
    std::int32_t time0_slot = -1, fused_steps_slot = -1;  ///< the time plane's start copy slot, and the fused-steps word slot; -1: none
    std::vector<Taped> taped;  ///< the taped primal slots
    std::vector<Link> links;  ///< every linked slot of the unit
};
/** @brief One matrix product of a unit's gemm record (eg_unit_gemm_call), copied at eg_unit_load. A plan holds its own copy
 *  with the extents resolved and ``m``, ``n``, ``k`` set (op(A) is (m, k), op(B) is (k, n)). */
struct GemmCall {
    std::uint32_t flags = 0;  ///< EG_GEMM_*
    std::int32_t a = -1, b = -1, c = -1;      ///< slots of the unit
    std::int64_t a_rows = 0, a_cols = 0, b_rows = 0, b_cols = 0, c_rows = 0, c_cols = 0;   ///< stored shapes; -1 until a plan resolves it
    std::int64_t m = 0, n = 0, k = 0;  ///< rows of op(A) and C, columns of op(B) and C, and the contracted extent, as resolved
};

/** @brief A unit's gemm record (eg_unit_meta.gemm): the products a DEVICE plan runs instead of a kernel. */
struct GemmFacts {
    bool present = false;  ///< whether the unit states a gemm record
    std::int64_t sample_fanin = 0;  ///< the other operand's free extent (eg_unit_gemm.sample_fanin), 0: none
    std::vector<GemmCall> calls;  ///< the products, run in order
};

/** @brief A scratch entry of a unit's group (eg_unit_group_scratch), copied at
 * eg_unit_load. */
struct GroupScratchFacts {
    std::string name;  ///< the entry's name
    std::int32_t dtype    = 0;  ///< the element type, EG_DTYPE_*
    std::int64_t elements = 0, bytes = 0; ///< per group
    std::int32_t host_realisation   = 0; ///< EG_SCRATCH_LOCAL or EG_SCRATCH_PLANE
    std::int32_t device_realisation = 0; ///< EG_SCRATCH_LOCAL or EG_SCRATCH_PLANE
    std::int32_t kind               = 0; ///< EG_SCRATCH_AUTHORED or EG_SCRATCH_WORK
    std::int32_t slot = -1; ///< the slot eagle makes and binds, -1 for none

    /** @brief Whether a plan of the host or, with @p device, of the device holds the entry in a plane. */
    bool in_plane(bool device) const { return (device ? device_realisation : host_realisation) == EG_SCRATCH_PLANE; }
};

/** @brief A unit's group record (eg_unit_meta.group), checked at eg_unit_load; the device launch reads it
 * (a block per group, its scratch in dynamic shared memory); the host launch reads it for the groups of a range. */
struct GroupFacts {
    bool present            = false;  ///< whether the unit states a group
    std::int32_t membership = 0; ///< EG_GROUP_*
    std::int32_t phases     = 0;  ///< the phases of the body, >= 1
    std::int32_t key_slot = -1; ///< KEY: the slot of the per-sample key, else -1
    std::int64_t count    = 0;  ///< COUNT: the lanes of a group, else 0
    std::int64_t max_size
        = -1; ///< the size bound of a group in lanes, -1: not stated
    std::int64_t key_bound
        = 0; ///< KEY: every key lies in [0, key_bound), else 0
    std::int32_t order_slot  = -1; ///< KEY: the slot of the made order plane, else -1
    std::int32_t starts_slot = -1; ///< KEY: the slot of the made starts plane, else -1
    std::int64_t scratch_bytes
        = 0; ///< the bytes of all scratch entries of one group
    std::vector<std::int32_t> axes; ///< AXES: the sample axes that span a group
    std::vector<GroupScratchFacts> scratch;  ///< the scratch entries of one group
    std::vector<std::int32_t>
        distinct; ///< the slots the unit assumes are distinct memory, ascending
};

/** @brief A team plane of a split unit (eg_unit_team_plane), copied at eg_unit_load. */
struct TeamPlaneFacts {
    std::int32_t dtype = 0, unit = 0, layout = 0, wide = 0;  ///< as the meta states them: EG_DTYPE_*, what a slice stands for (EG_UNIT_*), EG_LAYOUT_*, EG_WIDE_*
    std::int64_t size = 1, fill = 0;  ///< elements of one slice; the value at the start of every run, read only with ``fill_promised``
    bool fill_promised = false;  ///< whether ``fill`` is promised at the start of every run
    std::string name;  ///< joins the stage slot of that name; refusals quote it
    std::int32_t keyed = -1;                  ///< unit KEY: the record in the unit's keyed table, else -1
    std::int32_t target = -1;                 ///< unit TARGET: the source slot whose cells the slices stand for, else -1
};

/** @brief A record of the keyed table (eg_unit_keyed): ``width`` payload entries over the kept sample axes. */
struct KeyedFacts {
    std::int64_t width = 1;  ///< payload entries of one key
    std::vector<std::int64_t> extents;        ///< per kept axis, -1: runtime
    std::string name;  ///< joins the stage slot of that name
};

/** @brief One stage of a split unit: its unit, its team (LANES grid only on the host) and the join of its slots, made once at load. */
struct StageFacts {
    eg_unit_s* unit = nullptr;                ///< the stage's unit; a reference held unless ``self``
    bool self = false;                        ///< the stage is the source unit itself
    bool held = false;                        ///< a reference to ``unit`` is held (a dep)
    std::string ref_name;                     ///< the stage reference, resolved against deps at load
    std::array<std::uint8_t, EG_DIGEST_BYTES> ref_digest{};  ///< the digest of the stage reference, resolved against deps at load
    std::int32_t space = EG_STAGE_SAMPLES;    ///< what the stage ranges over: the samples, the run (one call after the folds before it) or the keys of ``keyed``
    bool team = false;  ///< whether the stage runs on a team
    std::int32_t grid = 0, threads = 1, warps = 1, lanes = 1, groups = 1;  ///< the team: EG_GRID_*, threads of one team, warps, lanes one block serves, blocks per key (as eg_unit_team)
    std::int32_t keyed = -1;                  ///< grid KEYS or space KEYS: the record in the source unit's keyed table, else -1
    std::int32_t of_slot = -1;                ///< grids CHUNKS, TARGETS: the source slot the ordered scatter adds into, else -1
    std::int32_t status_plane = -1;           ///< grid CHUNKS: the team plane of out-of-range flags checked after a launch, else -1
    std::vector<std::int32_t> source_of;      ///< per stage slot: the source slot it joins, else -1
    std::vector<std::int32_t> plane_of;       ///< per stage slot: the team plane it joins, else -1 (both -1: the sample count)
    std::vector<std::int32_t> row_of, comp_of, read_of;   ///< per stage slot: the split cell whose rows / compensation rows it is, or whose plane it reads
    std::int64_t cell_row = 0;                ///< samples per row of the stage's cells
    std::vector<std::string> cells_in, cells_out;  ///< the names of the cells the stage reads and writes
    /** @brief A companion of the stage's unit, folded after the stage runs: its index in that unit's companions, and the plane it folds
     *  into (its target's source slot, or its team plane). */
    struct Fold { std::size_t companion = 0; std::int32_t source = -1, plane = -1; };   ///< companion: its index in the stage unit's companions; source, plane: the source slot or the team plane it folds into, the other -1
    std::vector<Fold> folds;  ///< the companions folded after the stage runs
};

/** @brief A unit reference of a dispatch record, resolved against deps by unit_load. */
struct RefFacts {
    std::string name;  ///< the referenced unit's name
    std::array<std::uint8_t, EG_DIGEST_BYTES> digest{};  ///< the referenced unit's digest
};

/** @brief A dispatch group of a unit (eg_unit_dispatch), copied at eg_unit_load. */
struct DispatchFacts {
    std::int32_t strategy = 0, k = 2, mix = -1, cls = -1, stale = -1, offsets = -1;  ///< EG_DISPATCH_*, the group's branch count, then the slots of the mix counters, the class plane, the stale mask and the run offsets, -1: none
    std::string name;  ///< the group's name
    bool classify_record = false;             ///< SEGMENTED: a classify unit's own record (``cls`` is its class slot)
    bool branch_record = false;               ///< SEGMENTED: a branch unit's record (it names the group's units)
    std::vector<RefFacts> branches;  ///< the k branch units named, in class order
    RefFacts classify, sweep;  ///< the classify unit named, when ``has_classify``
    bool has_classify = false, has_sweep = false;  ///< whether ``classify`` is named
    std::vector<eg_branch_cost> costs;        ///< AUTO: the cost of each branch (k entries), or empty: not stated
    std::uint32_t cost_flags = 0;             ///< AUTO: EG_DISPATCH_FUSED_VECTORISED, EG_DISPATCH_VECTOR_STATED
    bool names_set = false;                   ///< AUTO: the record names its segmented set (``branches`` and ``classify``)
};

/** @brief The segmented group a branch unit loaded with its group's units in deps runs: the units, and per unit the join of its
 *  slots to the plan's (the branch unit's slots, then the slots of the other units no earlier slot names). */
struct SegFacts {
    static constexpr std::int32_t kMap = -2, kCount = -3;   ///< a sweep's active map and count: eagle's own, joined to no plan slot
    bool present = false;  ///< whether the unit is a branch unit loaded with its group
    bool dynamic = false;                     ///< a stale slot and a sweep, no classify unit
    std::size_t own_slots = 0;                ///< the planned unit's own slot count: its kernel takes that many arguments, not the group's extra slots
    std::int32_t k = 0, class_slot = -1, stale_slot = -1, offsets_slot = -1, mask_slot = -1;   ///< plan slots; mask: the slot a member's finish record names, -1: every sample is launched
    std::string name;  ///< the group's name
    std::vector<eg_unit_s*> branches;         ///< k units in class order; a reference may be the unit itself
    eg_unit_s* classify = nullptr;  ///< the classify unit of a static selector, else NULL
    eg_unit_s* sweep = nullptr;  ///< the sweep unit of a dynamic selector, else NULL
    std::vector<eg_unit_s*> held;             ///< the units a reference is held on (deps)
    std::vector<std::vector<std::int32_t>> join;   ///< per member (branches, then classify or sweep), per its slot: the plan slot, or kMap / kCount
    std::int32_t access = 0;                  ///< the strictest access of the units launched over the same partitions
};

/** @brief The element count of @p t (the product of its shape). */
inline std::int64_t elements(const DLTensor& t) {
    std::int64_t n = 1;
    for (int i = 0; i < t.ndim; ++i) n *= t.shape[i];
    return n;
}

/** @brief The sample count a 32-byte handle of a team plane @p t states for
 * slot @p s of the unit that reads it: every element for a LOOKUP or a zeroed
 * PLANE_OUT, the trailing extent for a WIDE_IN or a kept PLANE_OUT, else the
 * plan's @p n_samples. */
inline std::uint64_t team_handle_samples(
    const SlotFacts& s, const DLTensor& t, std::int64_t n_samples)
{
    if (s.role == EG_ROLE_LOOKUP || zeroed_out(s))
        return static_cast<std::uint64_t>(elements(t));
    if (s.role == EG_ROLE_WIDE_IN || kept_out(s))
        return static_cast<std::uint64_t>(t.shape[t.ndim - 1]);
    return static_cast<std::uint64_t>(n_samples);
}

/** @brief The bytes one sample takes in the SAMPLE team planes of @p unit (the
 * per-sample scratch a plan of it makes). */
std::int64_t sample_scratch_bytes(const eg_unit_s& unit);

/** @brief The bytes the system reports available to this process (Linux: free
 * pages; macOS: free and inactive pages), or -1 where there is no such query.
 */
std::int64_t host_available_bytes();

/** @brief The 40-byte mirror of the team plane @p d (made by eagle for @p t) that a mirror slot reads: the plane's own pitches,
 *  plane-major (size, units) or unit-major (units, size). */
inline plugin::GRefMirror team_mirror(const DLTensor& d, const TeamPlaneFacts& t, std::int32_t device_type) {
    const std::uint64_t units = static_cast<std::uint64_t>(elements(d) / t.size);
    plugin::GRefMirror m;
    m.data_ = reinterpret_cast<double*>(static_cast<char*>(d.data) + d.byte_offset);
    m.samples_ = units;
    m.compStride_ = t.layout == EG_LAYOUT_PLANE_MAJOR ? units : 1;
    m.sampleStride_ = t.layout == EG_LAYOUT_PLANE_MAJOR ? 1 : static_cast<std::uint64_t>(t.size);
    m.deviceType_ = device_type;
    m.deviceId_ = 0;
    return m;
}

/** @brief True when @p t is one compact row-major range (no strides, or the
 * compact ones; an array holding nothing is compact). */
inline bool compact(const DLTensor& t) {
    if (t.strides == nullptr) return true;
    for (int i = 0; i < t.ndim; ++i)
        if (t.shape[i] == 0)
            return true;
    std::int64_t expect = 1;
    for (int i = t.ndim - 1; i >= 0; --i) {
        if (t.shape[i] > 1 && t.strides[i] != expect) return false;
        expect *= t.shape[i];
    }
    return true;
}

}  // namespace door
}  // namespace eagle

/** @brief One loaded unit: its library, its entry and the slot facts copied from its meta. */
struct eg_unit_s {
    Context* ctx  = nullptr;  ///< the owning context
    void* library = nullptr;                  ///< dlopen handle, closed when ``refs`` drops to 0
    eg_unit_s* owed_next
        = nullptr; ///< while the unit waits in ``eagle::door::Owed`` for its
                   ///< library to be closed
    eagle::exec::HostBody host_entry = nullptr;
    std::size_t host_stack_bytes
        = 0; ///< the stack a call into its host functions takes (its host
             ///< record's fact)
    std::size_t host_scratch_bytes
        = 0; ///< the scratch one host thread holds for its host functions (its
             ///< host record's fact)
    std::string name;
    std::string path;                         ///< the library file the unit was loaded from, named by a refusal of its device image
    std::int32_t precision = 0;  ///< EG_PRECISION_*
    std::int32_t access = 0;  ///< EG_ACCESS_*, of the unit's body
    std::int32_t address_bytes = 4;           ///< 4 or 8: the width of the unit's own addresses (its build's, eg_unit_meta.address_bytes),
                                              ///< not the door's: it sets the most samples a plan of the unit counts and its NSAMPLES type
    std::vector<eagle::door::SlotFacts> slots;
    eagle::door::FinishFacts finish;  ///< the unit's finish record, when present
    eagle::door::DerivedFacts derived;        ///< a derived unit (eg_unit_meta.derived), else not present
    eagle::door::GemmFacts gemm;              ///< a dense-contraction unit (eg_unit_meta.gemm), else not present
    eagle::door::GroupFacts
        group_record; ///< a unit with a group (eg_unit_meta.group), else not
                      ///< present
    std::int32_t index = -1;                  ///< the unit index in its library table
    std::int32_t fault_slot = -1;             ///< a checked unit: the two-cell int64 LOOKUP the door makes per plan for the generated checks, else -1
    std::array<std::uint8_t, EG_DIGEST_BYTES> digest{};  ///< the unit's digest
    std::vector<eagle::door::TeamPlaneFacts> team_planes;  ///< the team planes of a split unit
    std::int64_t scatter_chunks = 0;          ///< the most chunks of an ordered scatter (body.scatter_chunks), 0: none
    std::vector<eagle::door::KeyedFacts> keyed;    ///< the keyed table of a split unit's body
    std::vector<std::string> source_cells;    ///< a split unit's cells (no row slots: the stages own the rows)
    std::vector<eagle::door::SplitCell> split_cells;  ///< the cell columns of a split unit's stages
    std::vector<eagle::door::StageFacts> stages;   ///< non-empty: a split unit, run stage by stage
    std::vector<eagle::door::DispatchFacts> dispatches;   ///< the unit's dispatch groups
    eagle::door::SegFacts seg;                ///< a branch unit loaded with its group's units in deps
    eg_unit_s* auto_seg = nullptr;            ///< an AUTO group that names its segmented set: the branch-0 unit loaded with the set in deps (a reference held)
    std::vector<eagle::door::CompanionFacts> companions;  ///< the compensation companions eagle makes
    std::vector<eagle::door::CellFacts> cells;  ///< the cells of the unit, one per component
    std::int64_t cell_row = 0;                ///< samples per row of a cell's rows, 0: no cells
    std::int32_t active_map_slot = -1;        ///< the int32 LOOKUP of live sample slots a runner makes, -1: none
    std::int32_t active_count_slot = -1;      ///< the uint32 LOOKUP count of its live prefix
    std::int64_t group = 1;                   ///< lanes per group of the active set: the map holds group indices
    std::vector<std::int64_t> sample_extents; ///< one per sample axis, -1: runtime (the launch's n over the static ones)
    std::int64_t box_t = 0, box_stride = 1;   ///< a host thread box: each thread serves box_t lanes box_stride apart; 0: none
    std::int32_t index_map_slot = -1;         ///< the caller's int32/int64 LOOKUP of samples to run (an index set), -1: none
    std::int32_t index_count_slot = -1;       ///< the caller's uint32 LOOKUP count: samples run (with no map: the prefix)
    std::int32_t block = 0;                   ///< device threads per block the meta states, 0: eagle's choice
    std::int64_t dev_box_t = 0, dev_box_stride = 1;   ///< a device thread box: each thread serves dev_box_t lanes dev_box_stride apart; 0: none
    std::uint64_t module = 0;                 ///< the loaded device image (a CUmodule), 0: none
    std::uint64_t function = 0;               ///< its device function (a CUfunction), 0: none
    int regs = 0, max_threads = 0;            ///< the device function's registers per thread and most threads per block
    std::uint64_t persist_fn = 0, range_fn = 0;   ///< AUTO: the image's ``<function>_persist`` / ``_range`` entries, 0: absent
    int persist_regs = 0, persist_max_threads = 0;  ///< registers per thread and most threads per block of the persist entry
    int local_bytes = 0, shared_bytes = 0, const_bytes = 0;   ///< the device function's local (per thread), static shared and constant memory
    int refs = 1;                             ///< the caller's reference plus one per plan
    bool caller_ref = true;  ///< whether the caller still holds its reference (counted in ``refs`` until its free drops it)
};

namespace eagle {
namespace door {

/** @brief The keys of keyed record @p k over @p n samples: the product of the kept axes' extents, a runtime axis as long as the first sample
 *  axis (``n`` over the static extents of the other sample axes). */
inline std::int64_t key_count(const eg_unit_s& unit, const KeyedFacts& k, std::int64_t n) {
    std::int64_t rest = 1;
    for (std::size_t i = 1; i < unit.sample_extents.size(); ++i) rest *= std::max<std::int64_t>(1, unit.sample_extents[i]);
    const std::int64_t runtime = n / rest;
    std::int64_t keys = 1;
    for (std::int64_t e : k.extents) keys *= e < 0 ? runtime : e;
    return keys;
}

/** @brief The chunks an ordered scatter of @p n samples into @p cells cells adds in: ``clamp(n / cells, 1, cap)``. */
inline std::int64_t chunks_of(std::int64_t n, std::int64_t cells, std::int64_t cap) {
    return std::min(cap, std::max<std::int64_t>(1, n / std::max<std::int64_t>(cells, 1)));
}

}  // namespace door
}  // namespace eagle

/** @brief A handle on one DLPack tensor eagle holds: reference-counted, the tensor's deleter called once. */
struct eg_plane_s {
    Context* ctx                     = nullptr;  ///< the owning context
    DLManagedTensorVersioned* tensor = nullptr;  ///< the DLPack tensor the plane holds; its deleter is called once, when the last reference drops
    int refs = 1;                             ///< the caller's reference plus one per binding and one per unreleased export
    bool caller_ref = true;  ///< whether the caller still holds its reference (counted in ``refs`` until its free drops it)
    bool pinned = false;                      ///< eagle-made page-locked host memory: the tensor says kDLCPU, an export kDLCUDAHost
    eg_plane_s* source = nullptr;             ///< a handle wrapped from this context's own export: the plane it holds a reference
                                              ///< of and whose tensor it shares; the deleter is that plane's to call
    eg_plane_s* owed_next = nullptr;          ///< while the plane waits in ``eagle::door::Owed`` for its deleter to run
};

namespace eagle {
namespace door {

/** @brief The finished counter eagle makes for a finishing unit: one cell of the width the unit's counter slot states (4 bytes:
 *  UINT32, a unit of 4-byte addresses; 8: UINT64, a unit of 8-byte addresses). The unit adds into it; the door reads and sets it
 *  at that width. */
class FinishCell {
public:
    /** @brief The cell's width: 4 or 8 bytes. */
    void set_bytes(std::size_t bytes) { bytes_ = bytes; }
    std::size_t bytes() const { return bytes_; }
    void* data() { return cell_; }
    const void* data() const { return cell_; }
    /** @brief The count, read at the cell's width. */
    operator std::int64_t() const {
        if (bytes_ == 8) {
            std::uint64_t v = 0;
            std::memcpy(&v, cell_, sizeof(v));
            return static_cast<std::int64_t>(v);
        }
        std::uint32_t v = 0;
        std::memcpy(&v, cell_, sizeof(v));
        return v;
    }
    /** @brief Set the count to @p count (0 up to the cell's range), written at the cell's width. */
    FinishCell& operator=(std::int64_t count) {
        if (bytes_ == 8) {
            const std::uint64_t v = static_cast<std::uint64_t>(count);
            std::memcpy(cell_, &v, sizeof(v));
        } else {
            const std::uint32_t v = static_cast<std::uint32_t>(count);
            std::memcpy(cell_, &v, sizeof(v));
        }
        return *this;
    }

private:
    alignas(8) unsigned char cell_[8] = {};
    std::size_t bytes_ = 4;
};

/** @brief What a SEGMENTED plan keeps between launches: the planes eagle makes for the group and the sort of the last launch. */
struct SegState {
    std::vector<std::int64_t> offsets;        ///< the k+1 run offsets of the live samples
    std::vector<unsigned char> cls;           ///< the class of the sample at each slot of the arrangement, cls_bytes each
    std::size_t cls_bytes = 8;                ///< the width of the class slot the unit states: 4 (int32) or 8 (int64)
    /** @brief The class at slot @p i of the arrangement. */
    std::int64_t cls_at(std::size_t i) const { return index_at(cls.data(), cls_bytes, i); }
    std::vector<std::uint8_t> stale;          ///< dynamic: the samples whose branch moved, by slot of the arrangement
    std::vector<std::int32_t> perm;           ///< slot -> sample of the kept sort (empty: the identity)
    std::vector<std::int32_t> map;            ///< dynamic: the stale live slots the sweep runs over
    std::vector<std::int64_t> run_len;        ///< per class: its run in the sort
    std::uint32_t count = 0;                  ///< the live prefix of ``map``
    std::int64_t stale_now = 0;               ///< stale live samples after the last launch
    std::int64_t sorts = 0;                   ///< sorts of the samples by class made since the plan was made (a launch re-sorts when the batch went stale)
    bool sorted = false;  ///< whether the samples have been sorted by class
    plugin::ScalarHandle map_h{}, count_h{};  ///< the handles of the sweep's active map and count planes
    std::vector<std::uint8_t> sortkey;        ///< DEVICE dynamic: the class of each sample (sample order) at the last sort
    std::vector<void*> dev_bufs;              ///< DEVICE: the device memory of the sort and the sorted copies, made at the first launch, freed with the plan
};

}  // namespace door
}  // namespace eagle

namespace eagle {
namespace door {
/**
 * @brief The first failure of a host step that runs inside a device graph. Such a step cannot return to a caller: it
 * stores its failure here, on the graph, and the next ``eg_graph_launch`` or ``eg_sync`` of the context returns it.
 */
struct StepFailure {
    std::mutex lock;
    bool failed = false;
    std::string reason;

    /** @brief Keep @p text unless an earlier failure is kept. Never throws. */
    void set(const std::string& text) noexcept {
        try {
            const std::lock_guard<std::mutex> guard(lock);
            if (!failed) failed = true, reason = text;
        } catch (...) {
        }
    }
    /** @brief Move the kept failure into @p out and clear it; false when there is none. */
    bool take(std::string& out) {
        const std::lock_guard<std::mutex> guard(lock);
        if (!failed) return false;
        out = std::move(reason);
        failed = false;
        reason.clear();
        return true;
    }
};
}  // namespace door
}  // namespace eagle

/** @brief A unit under one structure over fixed partitions, plus its bindings. */
struct eg_plan_s {
    /** @brief One slot's binding: a plane (by handle) or a uniform (by value). */
    struct Binding {
        eg_plane_s* plane = nullptr;  ///< the bound plane (a reference held); null for a uniform
        bool bound = false;  ///< whether the slot has a binding
        eagle::plugin::ScalarHandle handle{};  ///< the 32-byte handle of a plane bound to a handle slot
        eagle::plugin::GRefMirror mirror{};  ///< the 40-byte mirror of a plane bound to a mirror slot
        alignas(8) unsigned char value[16] = {};  ///< the bytes of a uniform, at the slot's width
    };
    Context* ctx           = nullptr;  ///< the owning context
    eg_unit_s* unit = nullptr;  ///< the plan's unit; a reference is held
    eg_structure structure = EG_STRUCTURE_HOST_TEAM;  ///< EG_STRUCTURE_*
    std::int64_t n_samples = 0;  ///< the samples the plan covers
    std::uint32_t samples32 = 0;              ///< n_samples as a UINT32 NSAMPLES slot (a unit of 4-byte addresses) holds it: set by
                                              ///< eg_plan_new for a unit that reads one, after refusing a count above 2^32 - 1
    std::uint64_t samples64 = 0;              ///< n_samples as a UINT64 NSAMPLES slot (a unit of 8-byte addresses) holds it: set by
                                              ///< eg_plan_new after the holder check
    std::vector<eagle::exec::Partition> parts;
    std::vector<eagle::door::GemmCall> gemm;  ///< the unit's gemm calls with this plan's extents (empty: not a gemm unit)
    std::vector<Binding> bindings;            ///< one per slot; never resized after eg_plan_new
    std::vector<void*> params;                ///< the entry's argument list, into ``bindings``
    std::vector<eg_plane_s*> rows;            ///< one eagle-made row plane per cell component (``unit->cells``), one reference each
    std::vector<eagle::door::CellElement> row_elements;    ///< what each row plane of ``rows`` holds
    std::vector<eg_plane_s*> comps;           ///< the compensation rows of each cell column (nullptr: none), parallel to ``rows``
    std::vector<eg_plane_s*> outs;            ///< a split unit: the cell plane eagle makes for each internal cell column (nullptr: the caller's)
    std::vector<eg_plane_s*> team;            ///< one eagle-made scratch plane per team plane of a split unit, one reference each
    std::vector<eg_plane_s*> group_scratch;   ///< one eagle-made plane per group scratch plane realised as a plane (``unit->group_record.scratch``, in order, the others skipped), one reference each
    eg_plane_s* key_order = nullptr;          ///< a KEY group: the made int32 plane of the samples in the stable order of their keys, one reference
    eg_plane_s* key_starts = nullptr;         ///< a KEY group: the made int32 plane of the first place of each key in ``key_order``, one reference
    eg_plane_s* fault = nullptr;              ///< a checked unit: the two int64 cells (slot ordinal, index) of the generated checks, one reference
    std::vector<eg_plane_s*> work;            ///< DEVICE: the two reduction work buffers of each cell component, one reference each
    std::vector<std::vector<eg_plane_s*>> segteam;   ///< a SEGMENTED plan: the scratch planes of each member that is a split unit other than the planned unit (by member index)
    std::vector<std::vector<Binding>>
        segmade; ///< a SEGMENTED plan: per member other than the planned unit,
                 ///< per its slot, the binding of a made scratch slot
                 ///< (``SlotFacts::scratch_plane``) to that member's plane in
                 ///< ``segteam``; unbound elsewhere
    std::vector<eg_plane_s*> segdev;          ///< a DEVICE SEGMENTED plan: the offsets and class planes eagle makes in device memory
    std::vector<eg_plane_s*> mix;             ///< the eagle-made mix counters of each AUTO group (``unit->dispatches`` order), one reference each
    mutable eagle::door::SegState seg;        ///< a SEGMENTED plan: its planes and sort
    /** @brief DEVICE: the scratch planes of SEGMENTED member @p mi, the unit @p m: the planned unit's are ``team``, another member's ``segteam``. */
    const std::vector<eg_plane_s*>& seg_team(const eg_unit_s& m, std::size_t mi) const { return &m == unit ? team : segteam[mi]; }
    eagle::door::FinishCell finished;         ///< the eagle-made finished counter of a finishing unit, at its counter slot's width
    std::int64_t steps_word = 0;              ///< eagle's own steps word of an AUTO unit, read when the caller binds none (`steps_cell`)
    std::uint64_t device_counter = 0;         ///< DEVICE with a finish: the device cell of the finished counter
    std::uint64_t device_steps = 0;           ///< DEVICE with steps AUTO: eagle's own device int64 steps word (`steps_cell`)
    eg_runner_s* active_owner = nullptr;      ///< the runner whose active set the plan reads
    int refs = 1;                             ///< the caller's reference plus one per runner
    bool caller_ref = true;  ///< whether the caller still holds its reference (counted in ``refs`` until its free drops it)
    std::atomic<std::uint64_t> binds{
        0
    }; ///< eg_bind and eg_clear calls on this plan; read by a host table from
       ///< threads outside the context lock
    std::uint64_t launches = 0;               ///< eg_launch calls on this plan (a replay of a graph is not one)
    std::uint32_t block_override = 0;         ///< the threads per block of the launch in progress (eg_launch_block); 0: the unit's own
};

namespace eagle {
namespace door {

/** @brief The sample count an NSAMPLES slot @p slot of a unit @p plan runs reads, in the slot's own width: the 64-bit count for a
 *  UINT64 slot (a unit of 8-byte addresses), else the checked 32-bit one (a UINT32 slot, a unit of 4-byte addresses). */
inline const void* nsamples_param(const eg_plan_s& plan, const SlotFacts& slot) {
    return slot.dtype == EG_DTYPE_UINT64 ? static_cast<const void*>(&plan.samples64) : static_cast<const void*>(&plan.samples32);
}

/** @brief The cells of the plane an ordered scatter stage @p st adds into: the elements of the caller's plane bound to its target slot. */
inline std::int64_t scatter_cells(const eg_plan_s& plan, const StageFacts& st) {
    return elements(plan.bindings[static_cast<std::size_t>(st.of_slot)].plane->tensor->dl_tensor);
}

/** @brief The blocks team stage @p st of the split plan @p plan is launched over, on the host and the device: one per group of
 *  each key, one per cell or per chunk of an ordered scatter, else as many as hold the samples. */
inline std::int64_t team_blocks(const eg_plan_s& plan, const StageFacts& st) {
    if (st.grid == EG_GRID_KEYS) return key_count(*plan.unit, plan.unit->keyed[static_cast<std::size_t>(st.keyed)], plan.n_samples) * st.groups;
    if (st.grid == EG_GRID_TARGETS) return scatter_cells(plan, st);
    if (st.grid == EG_GRID_CHUNKS) return chunks_of(plan.n_samples, scatter_cells(plan, st), plan.unit->scatter_chunks);
    const std::int64_t per_block = static_cast<std::int64_t>(st.lanes) * st.warps;
    return (plan.n_samples + per_block - 1) / per_block;
}

}  // namespace door
}  // namespace eagle

/** @brief The slots a plain launch of @p p reads as its set of positions: an index set's, or the active set of a plan no runner owns
 *  (the caller binds the map and the count); -1: none (a prefix set has a count and no map). */
inline std::int32_t set_map_slot(const eg_plan_s& p) {
    return p.unit->index_count_slot >= 0 ? p.unit->index_map_slot : p.active_owner == nullptr ? p.unit->active_map_slot : -1;
}
/** @brief The slot that holds the live count of the set of positions of @p p (see set_map_slot); -1: none. */
inline std::int32_t set_count_slot(const eg_plan_s& p) {
    return p.unit->index_count_slot >= 0 ? p.unit->index_count_slot : p.active_owner == nullptr ? p.unit->active_count_slot : -1;
}

/** @brief The steps one launch advances the finisher of a step of @p n_plans plans: its own, but one when its steps are AUTO and the step has
 *  several plans (the runner writes 1 into the steps word at every launch). */
inline std::int64_t launch_steps(const eagle::door::FinishFacts& f, std::size_t n_plans) {
    return f.steps == EG_STEPS_AUTO && n_plans > 1 ? 1 : f.steps;
}

namespace eagle {
namespace door {

/** @brief The active set of a runner whose units read one: the live-slot map and its count,
 *  the compaction counters, and (EG_RUN_REORDER) the permutation of the bound planes. */
struct ActiveState {
    std::int64_t n = 0;  ///< the samples the set covers
    std::int64_t group = 1;                   ///< lanes per group: a group is live while any of its lanes is
    std::int64_t every_launches = 1;          ///< launches of the step between two compactions
    std::int64_t every_steps = 1;             ///< steps between two compactions
    std::vector<std::int32_t> map;            ///< ascending live slots; never resized (plans point into it)
    std::uint32_t count = 0;                  ///< the live prefix launched
    std::int64_t done_at_last = 0;            ///< the finished count at the last compaction
    bool reorder = false;                     ///< EG_RUN_REORDER over at least MIN_REORDER_SPAN samples
    double theta = 0.0;  ///< the reorder threshold (``eg_runner_desc.reorder_theta``)
    std::vector<std::int32_t> perm, inv;      ///< slot -> sample and sample -> slot, while reordered
    std::int64_t span = 0;                    ///< slots a reorder may still move
    bool fire = false;                        ///< the last compaction found a reorder worth running
    std::int64_t compactions = 0, reorders = 0, restored_at = 0;  ///< compactions and reorders made since the runner started; the value of ``reorders`` when the planes were last put back in sample order
    int threads = 0;                          ///< the host threads a compaction uses, set by the run; 0: the default budget
    std::vector<std::uint64_t> scratch;       ///< the compaction's working memory, kept between compactions and grown with the sample count
    std::vector<std::uint8_t> narrowed;       ///< a mask wider than a byte, one byte per sample, kept between compactions
};

}  // namespace door
}  // namespace eagle

namespace eagle {
namespace door {

struct DeviceLoop;
struct DeviceFft;         ///< the cuFFT plans of a device transform (device/Fft.cpp)
struct DeviceRecording;   ///< a capture in progress on the context's stream (device/Device.cpp)
struct GraphDiff;         ///< the tape of a graph ended with EG_RECORD_DIFF (host/Graph.h)
struct DeviceGraph;       ///< a recorded device graph: the instantiated capture and the plans it launched
struct RunRecord;         ///< an EG_RUN_RECORD runner: its derived plans and last record (host/Reverse.cpp)

/** @brief The device part of a DEVICE runner (device/Device.cpp): its captured loop and the device
 *  cells it reads; freed with the runner (no device call in a forked child). */
struct DeviceRun {
    Context* ctx     = nullptr;               ///< set: a DEVICE runner
    DeviceLoop* loop = nullptr;               ///< captured at the first eg_run
    std::uint64_t cells = 0;                  ///< device [remaining, ran, total, live count, finished at last compaction, compactions] (uint32)
    std::uint64_t perm = 0, inv = 0, rcells = 0, rscratch = 0;   ///< a reordering set's permutation, [live32, span, fire, reorders, zero] and scratch
    std::size_t rscratch_bytes = 0;           ///< the bytes rscratch holds (a recorded run grows it for its own planes)
    std::uint64_t map = 0, scratch = 0;       ///< an active set's device live-slot map (int32) and its compaction scratch
    double build_s = 0.0;                     ///< the capture's wall
    int mode = EG_MODE_BAND;                  ///< steps AUTO: EG_MODE_FUSED_ONE, EG_MODE_PERSIST (no graph) or EG_MODE_BAND with ``paced``
    bool paced = false;                       ///< steps AUTO over a batch above one wave with no persist entry: one host-paced launch of the fused entry per band
    bool stepped = false;                     ///< a SEGMENTED group: no captured loop, one host-driven launch of the group per step
    unsigned block = 0, grid = 0, chunk = 0;  ///< the persist launch
    double fill = -1.0;                       ///< the step fill the persist launch was sized for; -1: none
    std::uint64_t fast = 0;                   ///< the persist entry's device [next, steps] (uint32) and, from byte 8, [active, slots] (uint64)
    bool slot_fill = false;                   ///< EG_RUN_SLOT_FILL: the persist entry counts its slot fill into the last two cells of ``fast``
    std::vector<unsigned char> bound;         ///< the plans' argument bytes the loop was captured over
    DeviceRun() = default;
    DeviceRun(const DeviceRun&) = delete;
    DeviceRun& operator=(const DeviceRun&) = delete;
    ~DeviceRun();
};

/** @brief The figures of the band policy after a host run of an automatic unit: what ``eg_runner_figures`` reads (the cells of ``Runner.policy``). */
struct BandFigures {
    double rate = -1.0;  ///< the finishing-rate weight of the last compaction, -1: none
    std::int64_t k = -1, finished_at_launch = -1, steps_done = -1, max_steps = -1;  ///< in order: the steps of the next launch, the finished count the band last read, the steps launched so far, the step budget; -1 for each: none
    int go = -1;  ///< 1 if the policy would launch again, else 0; -1: none
};

/** @brief Add @p launches to the bin of ``eg_run_report.launches_by_k`` that holds @p k steps per launch. */
void note_launches_by_k(eg_run_report& report, std::int64_t k, std::int64_t launches);

/** @brief What a runner over an AUTO group that names its segmented set keeps (the look): the plan of the segmented set, stepped while the group
 *  runs segmented, and the band's state. */
struct AutoLook {
    eg_plan_s* seg = nullptr;                 ///< the segmented set's plan over the runner's planes, one reference
    const DispatchFacts* group = nullptr;     ///< the AUTO record
    eagle::policy::CostVector cost;           ///< its branch costs as the rule reads them
    eagle::policy::HysteresisState state;     ///< the policy in force; fused again after a look that leaves the band
    double gain = 1.0;                        ///< the gain of the last look
    std::int64_t looks = 0;                   ///< looks made in the last run
    std::int64_t entries = 0; ///< looks of the last run that changed the policy
                              ///< into the segmented form
    std::int64_t leaves = 0;  ///< looks of the last run that changed the policy
                              ///< out of the segmented form
};

}  // namespace door
}  // namespace eagle

/** @brief A run-until-done loop over bound plans (the first carries the finish). */
struct eg_runner_s {
    std::vector<eg_plan_s*> plans;            ///< one reference each
    std::int64_t max_steps = 0;  ///< the step budget of the batch
    int refs = 1;                             ///< the caller's reference plus one per recorded graph
    bool caller_ref = true;  ///< whether the caller still holds its reference (counted in ``refs`` until its free drops it)
    bool active = false;                      ///< the plans read an active set
    std::int32_t reverse_passes = 0;          ///< the memory passes of the last eg_reverse (a step graph's reverse of each step adds one); 0 before one
    bool reverse_not_bitwise = false;         ///< a step graph's reverse of the last eg_reverse wrote an adjoint a cross-sample scatter-add feeds
    eg_steps_reverse steps_reverse = EG_STEPS_REVERSE_PER_STEP;   ///< a recorded runner's reverse mode, AUTO resolved
    eagle::door::ActiveState act;  ///< the active set of the runner's plans (``active``)
    eagle::door::DeviceRun dev;               ///< a DEVICE runner's loop and cells
    eagle::door::RunRecord* record = nullptr; ///< EG_RUN_RECORD: the derived plans and the last record
    eagle::door::AutoLook* look = nullptr;    ///< a runner over an AUTO group that names its segmented set: the look that decides each run
    eagle::door::BandFigures band;            ///< the band policy's cells after the last host run of an automatic unit
    std::vector<eg_step_graph> step_graphs;   ///< the graphs run once per step, in step order (one reference held to each, released with the runner)
};

namespace eagle {
namespace door {

/** @brief Marks a handle of eg_stream_new: bit 63, which no driver pointer has. */
inline constexpr std::uint64_t kMadeStreamTag = std::uint64_t{ 1 } << 63;

/**
 * @brief The stream in scope of one context: a fact of the calling thread, so two threads that each call eg_stream_use
 * and then launch never put a launch on each other's stream. A thread that has not set one reads the context's own
 * stream. Assigning the context's own stream (or 0) puts the thread back on the default. A stream the library made is kept
 * by its handle and looked up when read: once any thread has freed it, every thread that had it in scope reads the
 * context's own stream. A thread's entry for a context stays until it sets that context's default again; it holds two
 * integers.
 */
class ThreadStream {
public:
    ThreadStream();
    operator std::uint64_t() const;
    ThreadStream& operator=(std::uint64_t stream);
    /** The stream a thread reads before it sets one (the context's own); also drops the calling thread's entry. */
    void set_default(std::uint64_t stream);

    std::unordered_map<std::uint64_t, std::uint64_t> made;    ///< eg_stream_new handle (kMadeStreamTag set) -> its CUstream, while it lives

private:
    std::uint64_t serial_;                    ///< names this context's entry in every thread's table
    std::uint64_t default_ = 0;
};

/** @brief The device of a device context and the facts a launch reads (device/Device.cpp). */
struct DeviceState {
    std::int32_t ordinal = -1;                ///< -1: a host-only context
    int handle = 0;                           ///< the driver's device (a CUdevice)
    std::uint64_t context = 0;                ///< its primary context (a CUcontext), retained while the context lives
    ThreadStream stream;                      ///< the stream in scope for the calling thread (a CUstream): the context's own, a queue of eg_stream_new, or the caller's (eg_stream_use)
    std::uint64_t capture_stream = 0;         ///< made on the first capture of work on the driver's default stream, destroyed with the context
    std::uint64_t own_stream = 0;             ///< the stream with nothing in scope: the driver's default stream, never destroyed
    std::unordered_set<std::uint64_t> adopted_streams;               ///< raw streams the caller passed to eg_stream_use (never destroyed here)
    std::unordered_map<const void*, std::uint64_t> events;           ///< eg_event handle -> its CUevent (device/Device.cpp)
    struct ScanState {
        void* data = nullptr;  ///< the working memory
        std::size_t bytes = 0;  ///< its size in bytes
        std::size_t clean = 0;    ///< the first ``clean`` bytes are zero (what a scan, a compaction or a sort asks of its working memory)
    };
    std::unordered_map<std::uint64_t, ScanState> scan_state;         ///< stream -> the working memory of its eager scans, grown on demand (device/Device.cpp)
    int sms = 0, regs_per_sm = 0, smem_per_sm = 0, smem_per_block = 0, threads_per_sm = 0, cc_major = 0, cc_minor = 0;  ///< multiprocessors, registers per SM, shared memory per SM and per block, threads per SM, compute capability major and minor of the device
    int clock_khz = 0, memory_clock_khz = 0, bus_bits = 0, l2_bytes = 0;   ///< the device's clocks, memory bus and L2: what its peak rates are derived from
    int fp64_ratio = 1;                       ///< FP32:FP64 throughput ratio (1 when not reported)
    std::unordered_map<void*, std::uint64_t> alloc_stream;   ///< each live device_alloc block -> the stream it was allocated on
    /** The memory a driver graph was declared over when it was recorded as a child graph, and how many recorded nodes hold the entry. */
    struct ChildMemory {
        std::vector<std::pair<const void*, std::size_t>> planes;    ///< address and bytes, sorted
        std::size_t holders = 0;
    };
    std::unordered_map<std::uint64_t, ChildMemory> child_graphs;     ///< the driver graphs live graphs and the open recording hold as child graphs (device/Device.cpp)
    std::unordered_map<std::uint64_t, std::uint64_t> gemm_handles;   ///< stream -> its cuBLAS handle, made when a gemm unit is planned (device/Gemm.cpp)
};

}  // namespace door
}  // namespace eagle

struct eg_graph_s;      // a recorded list of door calls (host/Record.cpp)
struct eg_recording_s;  // the recording in progress on a context (host/Record.cpp)

/**
 * @brief A transform plan as it RUNS: an EG_FFT_ADJOINT descriptor is resolved at eg_fft_new into the kind, direction and
 * norm of the transform that computes it, plus the Hermitian weight of the bins along the halved axis.
 */
struct eg_fft_s {
    Context* ctx     = nullptr;  ///< the owning context
    bool device = false;                      ///< the context's target: cuFFT, else pocketfft
    eg_fft_kind kind = EG_FFT_C2C;            ///< as run: R2C^H runs C2R and C2R^H runs R2C
    bool forward = true;                      ///< the c2c direction (R2C is forward, C2R inverse)
    eg_fft_norm norm = EG_FFT_NORM_BACKWARD;  ///< as run
    std::uint32_t bits = 64;                  ///< the float width of both planes
    std::vector<std::int64_t> shape;          ///< complex for C2C, the real side's for R2C and C2R
    std::vector<std::int32_t> axes;           ///< the last is the halved axis of a real transform
    std::int64_t bins = 0, edge = 0, run = 0; ///< real kinds: m = n/2+1, last (bins 0 < k < last are interior), floats of one bin
    double weight = 1.0;                      ///< factor on the interior bins: C2R scales its input by it, R2C its output
    eagle::door::DeviceFft* dev = nullptr;    ///< a device plan's cuFFT plans
    void* work = nullptr;                     ///< a device C2R's copy of its input (cuFFT's c2r destroys it)
    int refs = 1;                             ///< the caller's reference plus one per recording that runs it
    bool caller_ref = true;  ///< whether the caller still holds its reference (counted in ``refs`` until its free drops it)
};

/** @brief A direct matrix product (eg_gemm_new): one GemmCall with its extents resolved, the width and the target. */
/** One event (eg_event_new): the steady-clock time it was last recorded at; ``recorded`` says whether it ever was. */
struct eg_event_s {
    std::chrono::steady_clock::time_point stamp;  ///< the time of the last record
    bool recorded = false;  ///< whether the event has a recorded time
};

/** @brief The matrix product behind an ``eg_gemm`` handle: its context, side, stored shapes and flags. */
struct eg_gemm_s {
    Context* ctx = nullptr;  ///< the owning context
    bool device = false;                      ///< the context's target: cuBLAS, else the reference loop
    bool f32 = false;                         ///< the float width of the three planes
    eagle::door::GemmCall call;               ///< the stored shapes, flags and m, n, k; its slots are unused
    int refs = 1;                             ///< the caller's reference plus one per recording that runs it
    bool caller_ref = true;  ///< whether the caller still holds its reference (counted in ``refs`` until its free drops it)
};

/** @brief A caller's callback the door runs as one node (eg_host_node_new). */
struct eg_host_node_s {
    Context* ctx = nullptr;  ///< the owning context
    std::string name;  ///< shown by descriptions and refusals
    eg_host_fn fn = nullptr;  ///< the caller's function
    eg_host_vjp_fn vjp = nullptr;             ///< NULL: no reverse
    bool not_bitwise = false;                 ///< EG_HOST_NODE_NOT_BITWISE: the gradients through its vjp are reported not bitwise
    void* user = nullptr;  ///< handed back to every callback
    eg_host_release_fn release = nullptr;     ///< called once with ``user`` when the last reference drops
    int refs = 1;                             ///< the caller's reference plus one per recorded graph that runs it
    bool caller_ref = true;  ///< whether the caller still holds its reference (counted in ``refs`` until its free drops it)
    eg_host_node_s* owed_next = nullptr;      ///< while the node waits in ``eagle::door::Owed`` for its ``release`` to run
};

namespace eagle {
namespace door {
/**
 * @brief The foreign code a call owes, kept until the context's lock is open.
 *
 * What the caller handed the door (a plane's DLPack deleter, a host node's
 * ``release``) and what a unit library runs when it is unloaded (its static
 * destructors) is code the door does not know: it may take any lock, among them
 * one that a thread waiting for this context's lock holds. A call that drops
 * the last reference to such a thing links it here (no allocation, so it cannot
 * fail), and ``Hold`` runs it after the unlock.
 */
struct Owed {
    eg_plane_s* planes = nullptr;
    eg_host_node_s* nodes = nullptr;
    eg_unit_s* units      = nullptr;

    void add(eg_plane_s* plane) noexcept { plane->owed_next = planes, planes = plane; }
    void add(eg_host_node_s* node) noexcept { node->owed_next = nodes, nodes = node; }
    void add(eg_unit_s* unit) noexcept
    {
        unit->owed_next = units, units = unit;
    }
    /** @brief Run every deleter and release, close every library, then free the
     * plane, node and unit records. The context's lock must not be held. */
    void run() noexcept;
};

/**
 * @brief Keeps a host table's runs (``eagle_host_table_run`` and
 * ``eagle_host_table_run_range``, from any thread, outside the context lock)
 * and a rebinding of a plan (``eg_bind``, ``eg_clear``, under the lock) from
 * overlapping: the binding storage a table's launches read is rewritten in
 * place.
 *
 * One word holds both: the high bit closes the gate, the low bits count the
 * runs inside. A rebinding first closes the gate (one atomic or), so a run
 * that tries to enter after that fails and answers STALE; then it waits for
 * the runs already inside to leave. So it waits for at most one run per
 * thread, never behind a stream of new ones. Only one rebinding runs at a
 * time: each runs under the context lock. No run waits for another (the door
 * is built without OpenMP, so a run is no team barrier), so a run refused at
 * the closed gate leaves no thread inside waiting for it.
 */
class TableGate {
public:
    /** @brief Enter a run: false while the gate is closed. */
    bool enter() noexcept
    {
        std::uint32_t s = state_.load(std::memory_order_relaxed);
        while ((s & closed_) == 0)
            if (state_.compare_exchange_weak(s, s + 1,
                    std::memory_order_acquire, std::memory_order_relaxed))
                return true;
        return false;
    }
    void leave() noexcept { state_.fetch_sub(1, std::memory_order_release); }
    /** @brief Keep new runs out, then wait until no run is inside. */
    void close() noexcept
    {
        state_.fetch_or(closed_, std::memory_order_relaxed);
        while (state_.load(std::memory_order_acquire) != closed_)
            std::this_thread::yield();
    }
    /** @brief Let runs in again. */
    void open() noexcept { state_.store(0, std::memory_order_release); }

private:
    static constexpr std::uint32_t closed_ = 1u << 31;
    std::atomic<std::uint32_t> state_{ 0 };
};

/** @brief A rebinding of a plan's slots in progress: no table run overlaps it.
 */
class TableRebinding {
public:
    explicit TableRebinding(TableGate& gate) noexcept
        : gate_(gate)
    {
        gate_.close();
    }
    ~TableRebinding() { gate_.open(); }
    TableRebinding(const TableRebinding&)            = delete;
    TableRebinding& operator=(const TableRebinding&) = delete;

private:
    TableGate& gate_;
};

/** @brief The last non-OK reason of one calling thread; @c lost when its text could not be stored (out of memory). */
struct Reason {
    std::string text;  ///< the reason text
    bool lost = false;  ///< whether the reason text could not be stored (out of memory)
};
}  // namespace door
}  // namespace eagle

/** @brief All door state of one caller. The caller's ``eg_ctx*`` points at its
 * head (``eg_ctx_s``), never at this. */
struct eagle::door::Context {
    eg_ctx_s* head = nullptr; ///< the caller's handle of this context;
                              ///< ``eg_ctx_free`` tombstones it
    long pid = 0;                             ///< the process that made the context
    /// One call runs at a time; a second thread waits here (never taken in a
    /// forked child).
    ///
    /// The lock rule, stated once: the door never runs code a caller gave it
    /// while it holds `lock`, except the callback of a host node, which is the
    /// work of the call that runs it. A deleter or a ``release`` is not work of
    /// the call: it is linked into `owed` and run by `Hold` after the unlock. A
    /// thread that waits for `lock` may hold any lock the caller's code takes
    /// (the interpreter lock of a Python caller), and the deleter may wait for
    /// exactly that lock.
    ///
    /// LOCK ORDER: `lock` is never held with the unit library table's lock
    /// (``library_lock``, Unit.cpp), and neither is held across dlopen or
    /// dlclose: a unit library is opened before ``eg_unit_load`` takes `lock`
    /// (``LibraryOpening``) and closed through `owed`, so its constructors and
    /// destructors may call the door.
    std::mutex lock;
    eagle::door::TableGate
        table_gate; ///< host table runs against eg_bind and eg_clear: the one
                    ///< door state read outside `lock`
    std::atomic<std::thread::id> holder;      ///< the thread inside `lock`, else the null id: a re-entry on that thread is refused, not waited for
    eg_status refused = EG_OK;                ///< a refused eg_ctx_new: every call returns it
    std::int32_t host_threads = 0;            ///< 0: the default budget
    std::unordered_map<std::thread::id, eagle::door::Reason> reasons;   ///< each calling thread's last non-OK reason, under `lock`
    bool reason_lost = false;                 ///< a thread's first reason could not even get an entry (out of memory)
    std::unordered_set<eg_unit_s*> units;
    std::unordered_set<eg_plane_s*> planes;
    std::unordered_set<eg_plan_s*> plans;
    std::unordered_set<eg_runner_s*> runners;
    std::unordered_set<eg_graph_s*> graphs;
    std::unordered_set<eg_fft_s*> ffts;
    std::unordered_set<eg_gemm_s*> gemms;
    std::unordered_set<eg_host_node_s*> host_nodes;
    std::unordered_set<eg_event_s*> events;
    const std::string* in_host_node = nullptr;   ///< the name of the host node whose callback is running on this context, else null
    eagle::door::Owed owed;                   ///< deleters and releases to run once `lock` is open; changed under `lock`
    int exports = 0;                          ///< the DLPack exports (eg_plane_dlpack) not yet released by their consumers; changed under `lock`
    bool closed = false;                      ///< eg_ctx_free ran with exports outstanding: the last export's release frees the context
    eg_recording_s* rec = nullptr;            ///< between eg_record_begin and eg_record_end
    eagle::door::DeviceState dev;             ///< EG_CTX_DEVICE: the device and its stream
    eagle::door::DeviceRecording* dev_rec = nullptr;              ///< a device context between eg_record_begin and eg_record_end
    std::unordered_set<eagle::door::DeviceGraph*> dev_graphs;     ///< the device graphs eg_record_end made
    eagle::policy::Weights weights;           ///< the dispatch rule's weights: the row of this machine's class (-1: built-in) on its live facts
    eagle::DeviceProps props;                 ///< the properties the rule reads: the host's documented ones, or the device's from the driver
    std::int32_t weight_vendor = 0, weight_family = 0, weight_model = 0, weight_row = -1;   ///< the class key read and the row index taken
    bool gemm_by_cublas[2] = { true, true };  ///< DEVICE: whether this device class routes a routable gemm unit of a 32-bit (0) or 64-bit (1) scalar to cuBLAS

    /** @brief Store @p text as the calling thread's reason, never throwing. */
    void set_reason(const char* text) noexcept {
        try {
            eagle::door::Reason& r = reasons[std::this_thread::get_id()];
            try {
                r.text = text;
                r.lost = false;
            } catch (...) {
                r.lost = true;
            }
        } catch (...) {
            reason_lost = true;
        }
    }
};

/**
 * @brief What the caller's ``eg_ctx*`` points at: a head of its own, never the
 * context object. ``stamp`` is the address of a constant private to this
 * library copy, set by ``eg_ctx_new`` and never cleared; ``eg_ctx_free`` marks
 * the head freed and frees the body but keeps the head for the process (a
 * tombstone), so a freed context is still checkable by the next call. ``stamp``
 * stays the first member: it is the one word read before anything else.
 */
struct eg_ctx_s {
    const void* stamp;                        ///< the address that marks this library copy's contexts (kCopyStamp)
    std::atomic<std::uint32_t> state;         ///< kHeadLive, or kHeadFreed once the caller freed the context
    std::uint32_t reserved0;                  ///< reserved: 0
    Context* body; ///< null once freed
};
static_assert(
    std::is_standard_layout_v<eg_ctx_s> && offsetof(eg_ctx_s, stamp) == 0,
    "the stamp is the head's first member");

namespace eagle {
namespace door {

/** @brief The address that marks the contexts of this library copy (defined
 * once, hidden: another copy's differs). */
extern const char kCopyStamp;
inline constexpr std::uint32_t kHeadLive = 1, kHeadFreed = 2;

/** @brief What a caller's @p head is: absent, made by another library copy (its
 * memory is not this copy's to read past the stamp), freed by the caller, or
 * live. */
enum class HeadKind { Absent, Foreign, Freed, Live };
/** @brief Classify the caller's @p head; see HeadKind. */
inline HeadKind head_kind(const eg_ctx* head) noexcept
{
    if (head == nullptr)
        return HeadKind::Absent;
    if (head->stamp != &kCopyStamp)
        return HeadKind::Foreign;
    return head->state.load(std::memory_order_acquire) == kHeadFreed
        ? HeadKind::Freed
        : HeadKind::Live;
}

/** @brief The reason a freed context gives (``eg_error``), the one text that
 * needs no body. */
inline constexpr const char* kContextFreed = "context: freed by the caller";

} // namespace door
} // namespace eagle

/** @brief The id of the one member of @p ctx (``eg_ctx_info.member``, the value ``eg_plane_desc.device`` takes): the host
 *  member of a host-only context is 0; a device context's member carries the ordinal of the device it was made on. */
inline std::int32_t member_id(const Context& ctx)
{
    return ctx.dev.ordinal < 0 ? 0 : ctx.dev.ordinal;
}

namespace eagle {
namespace door {

/** @brief True in a process other than the one that made @p ctx. */
inline bool forked(const Context& ctx)
{
    return ctx.pid != static_cast<long>(::getpid());
}

/**
 * @brief The context's call lock, held for a scope. A forked child holds nothing: it has one thread, and a lock
 * that another thread of the parent held at the fork would never open. A thread that already holds the lock (a
 * host node's callback calling the door again) is not waited for: it would wait on itself, so
 * `reentered()` is true and the lock is neither taken nor released here.
 */
class Hold {
public:
    explicit Hold(Context& ctx)
        : ctx_(ctx)
    {
        if (forked(ctx)) return;
        const std::thread::id self = std::this_thread::get_id();
        if (ctx.holder.load(std::memory_order_relaxed) == self) {
            reentered_ = true;
            return;
        }
        ctx.lock.lock();
        ctx.holder.store(self, std::memory_order_relaxed);
        held_ = true;
    }
    ~Hold() { release(); }
    Hold(const Hold&) = delete;
    Hold& operator=(const Hold&) = delete;
    /** @brief True when this thread already held the context's lock. */
    bool reentered() const { return reentered_; }
    /** @brief Release before the context may be freed, then run what the call
     * owes (the lock rule at ``Context::lock``). */
    void release() {
        if (!held_) return;
        held_ = false;
        Owed owed = std::exchange(ctx_.owed, Owed{});
        ctx_.holder.store(std::thread::id{}, std::memory_order_relaxed);
        ctx_.lock.unlock();
        owed.run();
    }

private:
    Context& ctx_;
    bool held_ = false;
    bool reentered_ = false;
};

/**
 * @brief Run @p body on @p ctx under the door's rules and return its status.
 *
 * A second thread waits until the running call returns. Refused before
 * @p body runs: a NULL context, one made by another library copy, one the
 * caller freed, a call made from inside a call on the same thread, a forked
 * child unless @p in_child, and a context refused at creation unless @p
 * in_refused.
 */
template<class F>
eg_status call(eg_ctx* head, F&& body, bool in_child = false,
    bool in_refused = false) noexcept
{
    if (head_kind(head) != HeadKind::Live)
        return EG_BAD_REQUEST; // the reason of a freed one is ``eg_error``'s;
                               // another copy's is not ours to write
    Context* const ctx = head->body;
    Hold hold(*ctx);
    eg_status status = EG_OK;
    if (hold.reentered()) {
        status = EG_BAD_REQUEST;
        if (ctx->in_host_node != nullptr)
            ctx->set_reason(
                ("this context is busy inside the callback of host node '"
                    + *ctx->in_host_node
                    + "': a host node's callback must not launch on its own "
                      "context")
                    .c_str());
        else
            ctx->set_reason("this context is already inside a call on this thread");
    } else if (!in_child && forked(*ctx)) {
        status = EG_BAD_REQUEST;
        ctx->set_reason("this context belongs to another process: a forked child may only call "
                        "eg_error and eg_ctx_free");
    } else if (!in_refused && ctx->refused != EG_OK) {
        status = ctx->refused;
    } else if (ctx->closed) {
        status = EG_BAD_REQUEST;
        ctx->set_reason("the context is closed: eg_ctx_free ran while an export was outstanding");
    } else {
        try {
            body(*ctx);
        } catch (const Refusal& r) {
            status = r.status;
            ctx->set_reason(r.what());
        } catch (const std::bad_alloc&) {
            status = EG_FAULT;
            ctx->set_reason("out of memory");
        } catch (const std::exception& e) {
            status = EG_FAULT;
            ctx->set_reason(e.what());
        } catch (...) {
            status = EG_FAULT;
            ctx->set_reason("an unknown failure inside eagle");
        }
    }
    return status;
}

/** @brief The rows of a unit's cells that a launch over the samples [@p base, @p end) wrote: [first, end) in rows of
 *  ``cell_row`` samples; empty when the launch ran no sample. A cell is the reduction over the rows written. */
inline std::pair<std::int64_t, std::int64_t> rows_written(const eg_plan_s& plan, std::int64_t base, std::int64_t end) {
    const std::int64_t row = plan.unit->cell_row;
    if (end <= base || row < 1) return { 0, 0 };
    return { base / row, (end + row - 1) / row };
}

/** @brief The word a refusal uses for the handle kind @p H. */
template<class H>
constexpr const char* kind_word();
template<>
constexpr const char* kind_word<eg_unit_s>()
{
    return "unit";
}
template<>
constexpr const char* kind_word<eg_plane_s>()
{
    return "plane";
}
template<>
constexpr const char* kind_word<eg_plan_s>()
{
    return "plan";
}
template<>
constexpr const char* kind_word<eg_runner_s>()
{
    return "runner";
}
template<>
constexpr const char* kind_word<eg_graph_s>()
{
    return "graph";
}
template<>
constexpr const char* kind_word<eg_fft_s>()
{
    return "fft";
}
template<>
constexpr const char* kind_word<eg_gemm_s>()
{
    return "gemm";
}
template<>
constexpr const char* kind_word<eg_host_node_s>()
{
    return "host node";
}
template<>
constexpr const char* kind_word<eg_event_s>()
{
    return "event";
}

/** @brief Refuse @p handle, named @p where in the refusal, unless @p set (a
 * context's registry) holds it. A freed handle is no longer in the set; a
 * handle the caller freed that a holder keeps is still in it and is refused by
 * ``check_handle``. */
template<class H>
void check_member(const std::unordered_set<H*>& set, const H* handle,
    const std::string& where)
{
    const std::string kind   = kind_word<H>();
    const std::string prefix = where == kind ? kind : where + ": " + kind;
    if (handle == nullptr)
        refuse(EG_BAD_REQUEST, where + " is NULL");
    if (set.count(const_cast<H*>(handle)) == 0)
        refuse(EG_BAD_REQUEST,
            prefix
                + " is not a live handle of this context (freed, or made by "
                  "another context)");
}

/** @brief How many calls by holders (a runner's loop, a graph's launch, the plans
 * a runner or a reverse makes of the units it holds) this thread is inside: a
 * handle the caller freed that a holder keeps is refused to a caller's entry,
 * never to the holder's own call on it. */
inline thread_local int replay_depth = 0;
/** @brief Marks the thread as inside a replay for the life of the object: a handle the caller freed that a holder keeps is then still
 *  run. */
struct Replay {
    Replay() { ++replay_depth; }
    ~Replay() { --replay_depth; }
    Replay(const Replay&)            = delete;
    Replay& operator=(const Replay&) = delete;
};

/** @brief ``check_member``, and refuse a handle the caller freed that a holder
 * (a graph, a runner, a plan) still keeps alive: every entry of the caller
 * checks its handles with this; the holders' own replays do not go through it.
 *
 * Plan-held planes: a plane bound into a plan is the plan's own until
 * ``eg_plan_free`` or a rebind of that slot, so the plan's launches, folds,
 * key sorts, waits and counters read it whatever the caller's reference, and
 * never through this check (host::reduce_of, host::order_of); only a handle a
 * caller hands to an entry is checked here.
 */
template<class H>
void check_handle(const std::unordered_set<H*>& set, const H* handle,
    const std::string& where)
{
    check_member(set, handle, where);
    if constexpr (requires { handle->caller_ref; }) {
        if (!handle->caller_ref && replay_depth == 0)
            refuse(EG_BAD_REQUEST,
                std::string(kind_word<H>())
                    + ": freed by the caller; what holds it still runs it, a "
                      "call of the caller is refused ("
                    + where + ")");
    }
}

/** @brief ``eg_ctx_new``'s body (Context.cpp); a context is made also when it refuses, so the reason can be read. The bodies that follow are those of the exported functions (Context.cpp, Unit.cpp, Plane.cpp, Plan.cpp). */
eg_status ctx_new(const eg_ctx_settings* settings, eg_ctx** out) noexcept;
/** @brief ``eg_ctx_free``'s last step: tombstone the head of @p ctx and free
 * the context. */
void ctx_delete(Context& ctx) noexcept;
/** @brief Body of ``eg_error``: copy the context's last reason into @p buf (capacity @p cap), its length into @p len. */
eg_status error_read(eg_ctx* ctx, char* buf, std::size_t cap, std::size_t* len) noexcept;
/** @brief Free everything the context holds; in a forked child only eagle's own memory is freed. */
void ctx_free_all(Context& ctx);
/** @brief ``eg_ctx_free``'s body: with exports outstanding mark @p ctx closed and return true (the last export's release frees it); otherwise free everything now and return false. */
bool ctx_close(Context& ctx);
/** @brief Body of ``eg_ctx_info``. */
void ctx_info(Context& ctx, struct eg_ctx_info* out);
/**
 * @brief The unit library of one eg_unit_load, opened before the call takes the
 * context's lock: a library's constructors are foreign code that may call the
 * door (the lock order at ``library_lock``, Unit.cpp). It opens only when the
 * call will run its body (a live context this thread is not inside, not a
 * forked child's, a request that reads); the body takes the library or the
 * open's refusal, and a library it did not take is closed when this object
 * ends, after the call has opened the context's lock.
 */
class LibraryOpening {
public:
    LibraryOpening(
        eg_ctx* head, const eg_unit_load_desc* desc, eg_unit** out) noexcept;
    ~LibraryOpening();
    LibraryOpening(const LibraryOpening&)            = delete;
    LibraryOpening& operator=(const LibraryOpening&) = delete;
    /** @brief The opened library, from now on the caller's to close; else the
     * open's refusal. */
    void* take();

private:
    void* library_ = nullptr;
    std::optional<Refusal> refusal_;
};
/** @brief Body of ``eg_unit_load``, with the library @p opening opened before the context's lock is taken. */
void unit_load(Context& ctx, const eg_unit_load_desc* desc, eg_unit** out,
    LibraryOpening& opening);
/** @brief Drop one reference to @p unit; the last frees it. */
void unit_release(Context& ctx, eg_unit_s* unit);
/** @brief Why the caller may not bind slot @p slot of @p unit: the tail of the
 * refusal ("is the finished counter: ..."), or NULL when the caller may bind
 * it. The one place that decides it, read by eg_bind and by eg_unit_made_slots.
 */
const char* made_reason(const eg_unit_s& unit, std::int32_t slot);
/** @brief The slots the library supplies: those the caller may not bind and
 * those it may leave unbound (the AUTO mix counters), in slot order. */
std::vector<std::int32_t> made_slots(const eg_unit_s& unit);
/** @brief Body of ``eg_unit_made_slots``: the slots of @p unit the library supplies, by the two-call array protocol. */
void unit_made_slots(Context& ctx, const eg_unit_s* unit, std::int32_t cap,
    std::int32_t* slots, std::int32_t* n);
/** @brief eg_unit_slot_names: the names of the slots of @p unit, in slot order,
 * counted then filled. */
void unit_slot_names(Context& ctx, const eg_unit_s* unit, std::int32_t cap,
    const char** names, std::int32_t* n);
/** @brief Drop one load of a unit library; the last one unloads it and closes the file it was read from. */
void close_library(void* library);
/** @brief Body of ``eg_plane_wrap``: take a reference to a DLPack tensor as a plane. */
void plane_wrap(Context& ctx, DLManagedTensorVersioned* tensor, eg_plane** out);
/** @brief Drop one reference to @p plane; the last frees its memory. */
void plane_release(Context& ctx, eg_plane_s* plane);
/** @brief End @p plane, which has left the context's set: the memory of a plane eagle made is freed here; a caller's tensor owes its deleter, run after the call releases the context's lock. */
void plane_end(Context& ctx, eg_plane_s* plane);
/** @brief A plane eagle owns, of dtype @p dtype and @p shape, in host, pinned (@p pinned) or device (@p device) memory, zeroed when @p
 *  zero. */
eg_plane_s* make_plane(Context& ctx, const DLDataType& dtype,
    std::vector<std::int64_t> shape, bool device = false, bool pinned = false,
    bool zero = true);
/** @brief Body of ``eg_plane_new``. */
void plane_new(Context& ctx, const eg_plane_desc* desc, eg_plane** out);
/** @brief ``eg_plane_dlpack``: a DLPack tensor over the plane's memory that keeps the plane alive until the consumer releases it. */
void plane_dlpack(
    Context& ctx, eg_plane_s* plane, DLManagedTensorVersioned** out);
/** @brief Body of ``eg_plan_new``. */
void plan_new(Context& ctx, const eg_plan_desc* desc, eg_plan** out);
/** @brief The caller's drop of its reference to @p plan. */
void plan_free(Context& ctx, eg_plan_s* plan);

/** @brief Make again the scratch planes sized by the target bound at @p slot (plane @p t). */
void renew_target_scratch(
    Context& ctx, eg_plan_s& plan, int slot, const DLTensor& t);
/** @brief Drop one reference to @p plan; the last frees it. */
void plan_release(Context& ctx, eg_plan_s* plan);
/** @brief ``eg_plan_counters``: the finished counter, the steps word and every AUTO group's mix counters, read at the call. */
void plan_counters(Context& ctx, const eg_plan_s* plan,
    struct eg_plan_counters* out, std::uint32_t* mix, std::int32_t mix_cap,
    std::int32_t* n_mix);
/** @brief The steps word of an AUTO plan (its unit has ``finish.steps_slot``): the caller's bound plane, else eagle's own cell (a DEVICE plan's is a device address). */
void* steps_cell(const eg_plan_s& plan);
/** @brief The value of a host plan's steps word, read at the width its steps slot states. */
std::int64_t steps_of(const eg_plan_s& plan);
/** @brief Set a host plan's steps word to @p steps, written at the width its steps slot states. */
void set_steps(eg_plan_s& plan, std::int64_t steps);
/** @brief Refuse BAD_REQUEST, naming the slot, a plan with an unbound slot. */
void check_bound(const eg_plan_s& plan);
/** @brief Body of ``eg_bind``. */
void bind(Context& ctx, eg_plan_s* plan, const eg_bind_desc* desc);
/** @brief ``eg_plan_unbind``: drop the planes of the @p n_slots named slots; every check runs before the first plane is dropped. */
void unbind(Context& ctx, eg_plan_s* plan, std::int32_t n_slots,
    const std::int32_t* slots);
/** @brief Writes the emulated cell of @p x (``cell_bytes`` bytes, no alignment) at @p out; a value the precision cannot
 * hold is refused with aether's reason, after @p what. */
void emulated_cell(double x, const std::string& what, void* out);
/** @brief Body of ``eg_clear``. */
void clear(Context& ctx, eg_plan_s* plan, std::int32_t n_slots,
    const std::int32_t* slots);
/** @brief ``eg_set_count``: write @p m into the bound index count plane. */
void set_count(Context& ctx, eg_plan_s* plan, std::uint32_t m);
/** @brief Body of ``eg_emulated_layout``. */
void emulated_layout(Context& ctx, std::uint32_t* cell_bytes, std::uint32_t* partial_bytes);
/** @brief Body of ``eg_emulated_pack``. */
void emulated_pack(Context& ctx, const double* in, std::uint64_t n, void* out, std::uint64_t out_bytes);
/** @brief Body of ``eg_emulated_unpack``. */
void emulated_unpack(Context& ctx, const void* in, std::uint64_t in_bytes, double* out, std::uint64_t n);
/** @brief Body of ``eg_emulated_pack_scalar``. */
void emulated_pack_scalar(Context& ctx, double x, void* out, std::uint64_t out_bytes);
/** @brief Bind @p count elements at @p data to @p slot of @p plan without a plane handle. */
void bind_raw(eg_plan_s& plan, int slot, void* data, std::uint64_t count);
/** @brief The sample count the plane @p t bound at @p slot of @p plan states in its handle or mirror (eg_bind's rule). */
std::uint64_t bound_count(const eg_plan_s& plan, int slot, const DLTensor& t);
/** @brief Copy @p bytes on one side: host memory, or device to device on @p dev (host/Reverse.cpp). */
void copy_bytes(Context* dev, void* dst, const void* src, std::size_t bytes);
/** @brief Body of ``eg_launch``; the tiles it ran into @p tiles when not NULL. */
void launch(Context& ctx, eg_plan_s* plan, std::uint64_t* tiles);
/** @brief ``eg_launch_block``: one launch of DEVICE plan @p plan with @p block threads per block in place of the unit's. */
void launch_with_block(
    Context& ctx, eg_plan_s* plan, std::uint32_t block, std::uint64_t* tiles);
/** @brief ``eg_plan_device_capacity``: the lanes @p plan's unit keeps resident on the card (``*resident``) and the wave a run launches at once (``*wave``). */
void plan_device_capacity(Context& ctx, const eg_plan_s* plan,
    std::int64_t* resident, std::int64_t* wave);
/** @brief ``eg_plan_partitions``: the plan's partitions as made, by the two-call array protocol. */
void plan_partitions(Context& ctx, const eg_plan_s* plan, std::int32_t cap,
    std::int64_t* base, std::int64_t* count, std::int32_t* n);
/** @brief ``eg_plan_tiles``: the tiles one launch of a host plan runs and the tile size of its team. */
void plan_tiles(Context& ctx, const eg_plan_s* plan, std::uint64_t* tiles,
    std::uint64_t* tile_size);
/** @brief ``eg_runner_graph``: one run of @p runner recorded as a graph. */
void runner_graph(Context& ctx, eg_runner_s* runner, eg_graph** out);
/** @brief Body of ``eg_runner_new``. */
void runner_new(Context& ctx, const eg_runner_desc* desc, eg_runner** out);
/** @brief The caller's drop of its reference to @p runner. */
void runner_free(Context& ctx, eg_runner_s* runner);
/** @brief ``eg_runner_new`` with EG_RUN_RECORD: check the derived record against the primal and keep the twin and the vjp. */
void record_new(Context& ctx, eg_runner_s& runner, const eg_runner_desc& d);
/** @brief Free the record of @p runner. */
void record_free(Context& ctx, eg_runner_s& runner);
/** @brief Drop what the last run left to read: its record (``eg_reverse`` then refuses) and its refine results. */
void record_reset(eg_runner_s& runner);
/** @brief ``eg_runner_reset``: the state ``eg_runner_new`` left, so the next ``eg_run`` starts the batch over. */
void runner_reset(Context& ctx, eg_runner_s* runner);
/** @brief Put the counters of the active set @p a back to those of a runner that has not run. */
void active_counters(ActiveState& a);
/** @brief Make @p a the active set of a new runner: every sample live, the map and (reordering) the permutation the identity, the counters zero. */
void active_identity(ActiveState& a);
/** @brief The recording forward run of an EG_RUN_RECORD runner, into @p report. */
void record_forward(Context& ctx, eg_runner_s& runner, eg_run_report* report);
/** @brief eg_run_events (host/Reverse.cpp). */
void run_events(
    Context& ctx, eg_runner_s* runner, eg_plane_s* t_stop, eg_plane_s* status);
/** @brief eg_reverse; with @p handles false its planes need not be handles of the context (a graph's reverse binds buffers of its tape). */
void reverse(Context& ctx, eg_runner_s* runner, const eg_bind_desc* seeds,
    const eg_bind_desc* grads, bool handles = true);
/** @brief The primal slots of recorded runner @p runner (EG_RUN_RECORD, or refine with it) that carry a float plane: the taped states, which the
 *  run reads and overwrites, and the other planes it reads and gives a gradient for. */
struct RunSlots {
    std::vector<int> states, reads;  ///< the taped state slots
};
/** @brief The slots of recorded runner @p runner described by RunSlots. */
RunSlots recorded_run_slots(const eg_runner_s& runner);
/** @brief Whether @p runner's run can be reversed: an EG_RUN_RECORD runner (events refine included, when it was made with the flag). */
bool run_reversible(const eg_runner_s& runner);
/** @brief The run a recorded graph replays: the runner back at its start (eg_runner_reset), then its run, taped when it is an EG_RUN_RECORD runner. */
void run_from_start(Context& ctx, eg_runner_s* runner);
/** @brief Drop one reference to @p runner; the last frees it. */
void runner_release(Context& ctx, eg_runner_s* runner);
/** @brief Body of ``eg_run``. */
void run(Context& ctx, eg_runner_s* runner, eg_run_report* report);
/** @brief The host loop of ``run``, filling @p report. */
void run_loop(Context& ctx, eg_runner_s* runner, eg_run_report* report);
/** @brief The look of a runner over an AUTO group with a segmented set (Look.cpp): check the request, attach the look to a new runner, run, reset, free. */
void look_check(const Context& ctx, const eg_runner_desc& desc);
/** @brief Attach the look to the new runner @p runner. */
void look_attach(Context& ctx, eg_runner_s& runner);
/** @brief Run @p runner with its look, into @p report. */
void look_run(Context& ctx, eg_runner_s* runner, eg_run_report* report);
/** @brief Reset the look of @p runner. */
void look_reset(Context& ctx, eg_runner_s& runner);
/** @brief Free the look of @p runner. */
void look_free(Context& ctx, eg_runner_s& runner);
/** @brief A plan's SEGMENTED state back to a new plan's: sorts again at its next launch, from zero classes and stale marks. */
void seg_reset(Context& ctx, eg_plan_s& plan);
/** @brief Body of ``eg_reduce``. */
void reduce(Context& ctx, const eg_reduce_desc* desc);
/** @brief Body of ``eg_scan``. */
void scan(Context& ctx, const eg_scan_desc* desc);
/** @brief Body of ``eg_compact``. */
void compact(Context& ctx, const eg_compact_desc* desc);
/** @brief Body of ``eg_order_by_key``. */
void order_by_key(Context& ctx, const eg_order_desc* desc);
/** @brief Body of ``eg_reorder``. */
void reorder(Context& ctx, const eg_reorder_desc* desc);
/** @brief Body of ``eg_copy``. */
void copy(Context& ctx, eg_plane_s* src, eg_plane_s* dst);
/** @brief Body of ``eg_fft_new``. */
void fft_new(Context& ctx, const eg_fft_desc* desc, eg_fft** out);
/** @brief Body of ``eg_fft_run``. */
void fft_run(Context& ctx, eg_fft_s* plan, eg_plane_s* in, eg_plane_s* out);
/** @brief Drop one reference to transform plan @p plan; the last frees it. */
void fft_release(Context& ctx, eg_fft_s* plan);
/** @brief Free every transform plan of @p ctx (the context is closing). */
void fft_free_all(Context& ctx);
/** @brief The transform that is the adjoint of @p plan as run, made on the same target and owned by the caller's reference alone (EG_RECORD_DIFF's tape frees it). */
eg_fft_s* fft_adjoint(Context& ctx, const eg_fft_s& plan);
/** @brief eg_fft_run while recording: keep the run, false when the context is not recording. */
bool record_fft(Context& ctx, eg_fft_s* plan, eg_plane_s* in, eg_plane_s* out);

/** @brief The largest extent or row stride cuBLAS takes (a C int). */
constexpr std::int64_t kGemmMaxExtent = 2147483647;
/** @brief Set @p c's m, n, k from its stored shapes and flags; refuse (BAD_REQUEST, naming @p at) shapes whose contracted extents disagree or whose C is stored differently. */
void gemm_shape(GemmCall& c, const std::string& at);
/** @brief Refuse (BAD_REQUEST, naming @p at) a plane @p t that is not a view of @p rows rows whose row stride (its elements / @p rows) covers @p cols and that cuBLAS takes. */
void check_gemm_plane(const std::string& at, std::int64_t rows, std::int64_t cols, const DLTensor& t);
/** @brief The products that give the gradient of A and of B for the product @p g: dA from dC and B, dB from A and dC, each over the stored planes of the forward. */
std::pair<eg_gemm_s, eg_gemm_s> gemm_adjoints(const eg_gemm_s& g);
/** @brief Whether a DEVICE plan of @p plan's unit queues the cuBLAS products (a gemm unit the door can route, see eg_door.h). */
bool gemm_routed(const eg_plan_s& plan);
/** @brief Read the gemm route of @p ctx's device class from @p rows (a device context; refused EG_FAULT when the table is malformed). Run once at eg_ctx_new. */
void resolve_gemm_routes(
    Context& ctx, const eagle::policy::GemmRouteRow* rows, int count);
/** @brief Body of ``eg_gemm_new``. */
void gemm_new(Context& ctx, const eg_gemm_desc* desc, eg_gemm** out);
/** @brief Body of ``eg_gemm_run``. */
void gemm_run(
    Context& ctx, eg_gemm_s* gemm, eg_plane_s* a, eg_plane_s* b, eg_plane_s* c);
/** @brief Drop one reference to product @p gemm; the last frees it. */
void gemm_release(Context& ctx, eg_gemm_s* gemm);
/** @brief eg_gemm_run while recording on the host: keep the checked run, false when the context is not recording. */
bool record_gemm(
    Context& ctx, eg_gemm_s* gemm, eg_plane_s* a, eg_plane_s* b, eg_plane_s* c);
/** @brief ``eg_launch`` while recording: keep @p plan in the recording; false when the context is not recording. */
bool record_launch(Context& ctx, eg_plan_s* plan);
/** @brief ``eg_run`` while recording: keep the run of @p runner; false when the context is not recording. */
bool record_run(Context& ctx, eg_runner_s* runner);
/** @brief Body of ``eg_record_begin``. */
void record_begin(Context& ctx);
/** @brief Body of ``eg_record_cond_begin``. */
void record_cond_begin(Context& ctx, const eg_cond_desc* desc);
/** @brief Refuse the counter, limit and brk of @p d (and a WHILE that has no way to stop) as eg_record_cond_begin does on host and device. */
void check_loop_control(Context& ctx, const eg_cond_desc& d);
/** @brief Body of ``eg_record_cond_arm``. */
void record_cond_arm(Context& ctx);
/** @brief Body of ``eg_record_cond_end``. */
void record_cond_end(Context& ctx);
/** @brief Body of ``eg_record_fork_begin``. */
void record_fork_begin(Context& ctx);
/** @brief Body of ``eg_record_fork_branch``. */
void record_fork_branch(Context& ctx);
/** @brief Body of ``eg_record_fork_end``. */
void record_fork_end(Context& ctx);
/** @brief Body of ``eg_record_wait``. */
void record_wait(
    Context& ctx, std::int32_t n_planes, eg_plane_s* const* planes);
/** @brief Body of ``eg_record_end``. */
void record_end(Context& ctx, const eg_record_end_desc* desc, eg_graph** out);
/** @brief Body of ``eg_record_abort``. */
void record_abort(Context& ctx);
/** @brief eg_graph_reverse; @p from_step: the seeds and gradients are planes of the caller's own (views over its buffers, not handles) and the
 *  tests of the replay were restored by step_tape_restore, not read from the device (a runner's step graph, host/Reverse.cpp). */
void graph_reverse(Context& ctx, eg_graph_s* graph,
    const eg_graph_reverse_desc* desc, bool from_step = false);
/** @brief Zero @p bytes at @p data, on the context's stream for device memory. */
void zero_memory(Context& ctx, bool device, void* data, std::size_t bytes);
/** @brief A plan of a derived unit over eagle's memory: one whole partition of @p n samples (host/Reverse.cpp). */
eg_plan_s* inner_plan(
    Context& ctx, eg_unit_s* unit, eg_structure structure, std::int64_t n);
/** @brief Free the plan @p p made by inner_plan and set it to null. */
void inner_free(Context& ctx, eg_plan_s*& p);
/** @brief The sum of @p x[0, count) as a canonical compensated pair in sample order, on @p threads threads (host/Reverse.cpp). */
double sample_sum(const double* x, std::int64_t count, int threads);
/** @brief The float overload of sample_sum. */
float sample_sum(const float* x, std::int64_t count, int threads);
/** @brief Bind the by-value uniform of @p slot of @p p. */
void bind_value(eg_plan_s& p, int slot, const void* value, std::size_t bytes);
/** @brief eg_host_node_new / eg_host_node_release / eg_host_call (host/HostNode.cpp, host/Record.cpp). */
void host_node_new(
    Context& ctx, const eg_host_node_desc* desc, eg_host_node** out);
/** @brief Drop one reference to host node @p node; the last runs its release function and frees it. */
void host_node_release(Context& ctx, eg_host_node_s* node);
/** @brief Body of ``eg_host_call``. */
void host_call(Context& ctx, eg_host_node_s* node, std::int32_t n_planes,
    eg_plane_s* const* planes, const std::uint32_t* access);
/** @brief Checked units (host/Fault.cpp): set the fault cell of @p plan (or of every plan of a runner) to -1 before a launch, replay or run; read it after
 *  (a device plan: after the work queued on the stream) and refuse EG_FAULT "unit 'u': slot k ('name'): index i outside its N elements" when a check fired.
 *  Both are no-ops for a plan of an unchecked unit. */
void fault_reset(Context& ctx, const eg_plan_s& plan);
/** @brief Read the fault cell after the work and refuse EG_FAULT naming the slot and index when a check fired (a no-op for an unchecked unit). */
void fault_check(Context& ctx, const eg_plan_s& plan);
/** @brief Set the fault cell to -1 before a launch, replay or run (a no-op for an unchecked unit). */
void fault_reset(Context& ctx, const eg_runner_s& runner);
/** @brief Read the fault cell after the work and refuse EG_FAULT naming the slot and index when a check fired (a no-op for an unchecked unit). */
void fault_check(Context& ctx, const eg_runner_s& runner);
/** @brief The five event calls on a host context (Context.cpp); a device context never reaches them (device_events_check). */
void event_new(Context& ctx, eg_event** out);
/** @brief Body of ``eg_event_free`` on a host context. */
void event_free(Context& ctx, eg_event* event);
/** @brief Body of ``eg_event_record`` on a host context. */
void event_record(Context& ctx, eg_event* event);
/** @brief Body of ``eg_event_wait`` on a host context. */
void event_wait(Context& ctx, eg_event* event);
/** @brief Body of ``eg_event_elapsed`` on a host context. */
void event_elapsed(
    Context& ctx, const eg_event* start, const eg_event* stop, double* ms);
/** @brief Body of ``eg_graph_launch`` on a host graph. */
void graph_launch(Context& ctx, eg_graph_s* graph);
/** @brief Body of ``eg_graph_free`` on a host graph. */
void graph_free(Context& ctx, eg_graph_s* graph);
/** @brief A reference to host graph @p graph for a runner that runs it per step, and its release (the last one frees the graph). */
void graph_retain(eg_graph_s* graph);
/** @brief Drop one reference to host graph @p graph; the last frees it. */
void graph_release(Context& ctx, eg_graph_s* graph);
/** @brief Hold and release a step graph, host or device (a graph freed by its caller lives until its last runner is freed). */
void step_graph_retain(const Context& ctx, eg_graph_s* graph);
/** @brief Release a step graph, host or device. */
void step_graph_release(Context& ctx, eg_graph_s* graph);
/** @brief Run the step's graphs and plans in step order: each graph of @p runner ahead of the plan it names, through @p run_graph and @p run_plan. */
template <class GraphFn, class PlanFn>
void run_step(const eg_runner_s& runner, GraphFn run_graph, PlanFn run_plan) {
    std::size_t g = 0;
    for (std::size_t p = 0; p <= runner.plans.size(); ++p) {
        for (; g < runner.step_graphs.size() && static_cast<std::size_t>(runner.step_graphs[g].before_plan) == p; ++g) run_graph(runner.step_graphs[g].graph);
        if (p < runner.plans.size()) run_plan(runner.plans[p]);
    }
}
/** @brief Body of ``eg_graph_describe`` on a host graph. */
void graph_describe(
    Context& ctx, const eg_graph_s* graph, eg_graph_description* out);
class GraphShape;
/** @brief What a call on one node of a built graph asks (``eg_graph_node_toggleable``, ``_enabled``, ``_enable``). */
enum class NodeSwitch { Toggleable, Enabled, Set };
/** @brief The three calls on node @p node of host graph @p graph: ``*value`` is the answer (Toggleable, Enabled) or the request (Set: 0 off, else on). Set refuses by name a node that cannot be switched. */
void graph_node_switch(Context& ctx, eg_graph_s* graph, std::int32_t node,
    NodeSwitch op, std::int32_t* value);
/** @brief ``eg_graph_host_table`` on host graph @p graph: the table of its launches, made again when the one held is stale. */
void graph_host_table(Context& ctx, eg_graph_s* graph, const void** table);
/** @brief The shape of host graph @p graph (the recorded nodes' tree). */
const GraphShape& graph_shape(Context& ctx, const eg_graph_s* graph);
/** @brief Drop every recording and graph state the context holds (at close). */
void record_drop_all(Context& ctx);
/** @brief Whether @p op runs on device planes: the planes of @p ctx among @p planes are all device planes (true) or all host planes (false). A mix, a device plane on a host-only context, or device planes of two members (unless @p across_members) are refused. */
bool device_planes(const Context& ctx, const char* op,
    std::initializer_list<const eg_plane_s*> planes,
    bool across_members = false);
/** @brief Whether @p src and @p dst of @p ctx are one host plane and one device plane (eg_copy's only mixed case). */
bool planes_cross_sides(
    const Context& ctx, const eg_plane_s* src, const eg_plane_s* dst);
/** @brief Whether @p desc names a DEVICE plan (the runner then runs on the device). */
bool device_plans(const Context& ctx, const eg_runner_desc* desc);
/** @brief The derived units of an AUTO runner that chose PER_STEP: the caller's set without the K-step vjp. */
struct KeptDerived {
    std::vector<eg_derived_role> roles;  ///< the roles kept, one per entry of ``units``
    std::vector<eg_unit*> units;  ///< the derived units kept
};
/** @brief Check runner request @p d on a @p device or host context; the derived units it keeps into @p kept. */
void check_runner(
    Context& ctx, eg_runner_desc& d, bool device, KeptDerived& kept);
/** @brief A plane the reorder moves: its first byte and element size. */
struct Owned {
    char* data;  ///< the first byte
    std::size_t bytes;  ///< the bytes of one element
};
/** @brief The per-sample planes a reorder of @p runner moves (the mask first, a (D, n) plane as D rows), each once. */
std::vector<Owned> owned_planes(const eg_runner_s& runner);
/** @brief Refuse an index set's live count @p live above the entries its plan holds: the map's, else the sample count's. */
void check_index_live(const eg_plan_s& plan, std::uint64_t live);
/** @brief The fewest samples a reorder is built for and fires over. */
inline constexpr std::int64_t kMinReorderSpan = 4096;
/** @brief Whether the plans of @p d read an active set (all or none must); refuses a request that does not fit one. */
bool check_active(const eg_runner_desc& d);
/** @brief The steps between two compactions of a fixed-step active set (``every``, else the default cadence). */
std::int64_t active_every_steps(const eg_runner_desc& d);
/** @brief Recompute the active map and count of @p a from the mask plane (@p mask, elements of @p bytes): the plain loop's compaction. */
void active_compact(ActiveState& a, const char* mask, std::size_t bytes);
/** @brief Move the live slots of the span to the front, every plane of @p owned (the mask first) and ``perm`` with them. */
void active_reorder(ActiveState& a, const std::vector<Owned>& owned);
/** @brief Put every plane of @p owned back in sample order and ``perm`` / ``inv`` to the identity. */
void active_restore(ActiveState& a, const std::vector<Owned>& owned);
/** @brief Refuse a NULL report or one of another size. */
void check_report(const eg_run_report* report);
/** @brief Write @p r into @p report. */
void write_report(eg_run_report* report, eg_run_report r);

/** @brief eg_runner_figures: fill @p out with the mode and the resolved launch of @p runner. */
void runner_figures(
    Context& ctx, const eg_runner_s* runner, struct eg_runner_figures* out);
/** @brief eg_plan_entry_figures: fill @p out with the device entries of the unit of @p plan. */
void plan_entry_figures(
    Context& ctx, const eg_plan_s* plan, eg_entry_figures* out);

}  // namespace door
}  // namespace eagle
