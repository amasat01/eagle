// SPDX-License-Identifier: Apache-2.0

// The recordable host operations that are not launches: reduce, copy, fft and gemm. Each
// is checked once (`*_check`, which refuses as eg_door.h states) and then run
// any number of times (`*_exec`): a recording keeps the checked form.
#pragma once

#include "eagle/door/Context.h"

#include <string>
#include <utility>
#include <vector>

namespace eagle {
namespace door {
namespace host {

/** @brief A checked reduce: the planes, the op and the shape (columns, n samples-last). */
struct ReduceOp {
    eg_plane_s* in = nullptr;  ///< the plane folded
    eg_plane_s* out = nullptr;  ///< the result
    eg_plane_s* comp = nullptr;   ///< input companion, or (with ``pair``) the output compensation
    eg_plane_s* index = nullptr;  ///< min and max only: receives the index of each column's winner, or nullptr
    eg_plane_s* winners = nullptr;  ///< min and max over the rows of a cell: the index of the sample that won each row (same type as ``in``), or nullptr
    bool position = false;        ///< with ``winners``: the cell takes the index of the overall winner instead of its value
    std::int64_t samples = 0;     ///< with ``winners``: the sample count, the index of "no winner"
    eg_reduce_op op = EG_REDUCE_SUM;  ///< how the samples are folded
    bool pair = false;  ///< write the (sum, compensation) pair (EG_REDUCE_PAIR)
    std::int32_t code = 0;        ///< the element type, see Ops.cpp
    std::int64_t n = 0, cols = 0;  ///< samples per column, and the columns
    std::int64_t first = 0;       ///< a one-column reduce reads the samples [first, first + n) of ``in`` (and ``comp``)
};

/** @brief Check @p desc against @p ctx's planes and make the reduce op; refuses as eg_reduce states. */
ReduceOp reduce_check(const Context& ctx, const eg_reduce_desc& desc);
/** @brief Check a reduce over planes that are known handles (the caller's, checked, or a plan's own); refuses as eg_reduce states. */
ReduceOp reduce_of(const eg_reduce_desc& desc);
/** @brief Run a checked reduce on at most @p threads threads: each column's canonical tree into ``out[column]``. */
void reduce_exec(const ReduceOp& r, int threads);

/** @brief Check the fold of the rows of a cell: ``desc.comp`` holds the compensation rows of a sum, or the rows of the winners' indices (@p winners
 *  is then the same plane) of a minimum or maximum, which folds pairs (value, index) and writes the value, or with @p position the index of the
 *  winner (@p samples when there is none). */
ReduceOp cell_reduce_check(eg_reduce_desc desc,
    bool position, std::int64_t samples);

/** @brief A checked scan: the two planes, the op, the form and the element type (see Ops.cpp). */
struct ScanOp {
    eg_plane_s* in = nullptr;  ///< the plane scanned
    eg_plane_s* out = nullptr;  ///< the running fold, same extent
    eg_plane_s* index = nullptr; ///< the running winner's index, or none
    eg_scan_op op = EG_SCAN_SUM;  ///< what is folded
    bool exclusive = false;  ///< whether ``out[i]`` folds ``in[0..i-1]`` (EG_SCAN_EXCLUSIVE)
    std::int32_t code = 0;  ///< the element type, see Ops.cpp
    std::int64_t n = 0;  ///< the extent
};

/** @brief Check @p desc against @p ctx's planes and make the scan op; refuses as eg_scan states. */
ScanOp scan_check(const Context& ctx, const eg_scan_desc& desc);
/** @brief Run the checked scan @p s on at most @p threads threads: the blocks and the order of their totals depend on
 *  the extent alone, so every result is the same bits at any thread count. */
void scan_exec(const ScanOp& s, int threads);

/** @brief The adjoint of the real scan @p s: @p bar (the extent of ``in``) from
 * @p dy, the adjoint of ``out``, and @p in, the values the scan read (not read
 * for a sum). A sum is the suffix scan of @p dy, inclusive for an inclusive
 * scan and exclusive for an exclusive one, run by the forward's own machinery
 * over the reversed adjoint, so the bits are the same at any @p threads. A
 * minimum or maximum goes to the winners the forward wrote (@p winners, int32,
 * the extent of ``in``), or when that is null to the winners of the forward's
 * own scan over @p in. */
void scan_pullback(const ScanOp& s, const char* in, const char* dy, char* bar,
    int threads, const std::int32_t* winners = nullptr);

/** @brief A checked compaction: the three planes and the extent. */
struct CompactOp {
    eg_plane_s* keep = nullptr;  ///< the mask of samples to keep
    eg_plane_s* kept = nullptr;  ///< receives the indices of the kept samples
    eg_plane_s* count = nullptr;  ///< receives the number kept
    std::int64_t n = 0;  ///< the extent
};

/** @brief Check @p desc against @p ctx's planes and make the compaction op; refuses as eg_compact states. */
CompactOp compact_check(const Context& ctx, const eg_compact_desc& desc);
/** @brief Run a checked compaction on at most @p threads threads. */
void compact_exec(const CompactOp& c, int threads);

/** @brief A checked sort by key: the three planes, the key bound and the
 * extent. */
struct OrderOp {
    eg_plane_s* keys   = nullptr;  ///< the keys, each in [0, ``bound``)
    eg_plane_s* order  = nullptr;  ///< receives the stable permutation
    eg_plane_s* starts = nullptr;  ///< receives where each key's run begins
    std::int64_t bound = 0;  ///< the key bound
    std::int64_t n     = 0;  ///< the extent
};

/** @brief Check @p desc against @p ctx's planes and make the sort op; refuses as eg_order_by_key states. */
OrderOp order_check(const Context& ctx, const eg_order_desc& desc);
/** @brief Check a sort over planes that are known handles (the caller's, checked, or a plan's own); refuses as eg_order_by_key states. */
OrderOp order_of(const eg_order_desc& desc);
/** @brief Run the checked sort @p o on at most @p threads threads: the stable
 * permutation is one value, so every thread count gives the same bits. Refuses
 * (EG_BAD_REQUEST) with the number of keys outside [0, bound). */
void order_exec(const OrderOp& o, int threads);
/** @brief The sort a launch of @p plan, whose unit groups by key, runs before
 * its bodies: the unit's key plane into the order and starts planes eagle made.
 */
eg_order_desc key_order_desc(const eg_plan_s& plan);
/** @brief Why the runs of a group by key, held in @p starts, cannot be launched:
 * the first run longer than the max_size @p unit states, worded as the refusal;
 * empty when every run fits or no size is stated. */
std::string long_key_run(const eg_unit_s& unit, const std::int32_t* starts);
/** @brief Why the ordered scatter stage @p st of @p plan, whose status plane
 * holds @p count @p flags, dropped adds: a flag past element 0 says a key outside
 * its cells that was not the skip key -1; empty when none is set. */
std::string dropped_adds(const eg_plan_s& plan, const StageFacts& st,
    const std::int32_t* flags, std::int64_t count);

/** @brief A checked reorder: the planes to move, the order and the extent. */
struct ReorderOp {
    std::vector<eg_plane_s*> planes;  ///< the planes moved in place
    eg_plane_s* order = nullptr;  ///< the permutation
    std::int64_t n    = 0;  ///< the extent
};

/** @brief Check @p desc against @p ctx's planes and make the reorder op; refuses as eg_reorder states. */
ReorderOp reorder_check(const Context& ctx, const eg_reorder_desc& desc);
/** @brief Run the checked reorder @p r on at most @p threads threads:
 * afterwards ``p[j]`` holds what ``p[order[j]]`` held, the same bytes at any
 * thread count. Refuses (EG_BAD_REQUEST) with the number of entries outside [0,
 * n), found before anything moves. */
void reorder_exec(const ReorderOp& r, int threads);

/** @brief The one compaction of the host runtime: the indices of the samples of @p mask that are kept (a set byte keeps, or with
 *  @p drop drops) into @p kept[0, count), ascending, and their number into @p count; the entries from @p count on are left as
 *  they were. The same result at any @p threads. @p scratch is the working memory: grown when @p n needs more, kept by a caller that compacts again. */
void compact_samples(const std::uint8_t* mask, bool drop, std::int32_t* kept, std::uint32_t* count, std::int64_t n, int threads,
                   std::vector<std::uint64_t>& scratch);

/** @brief After one launch of @p plan: run each companion's fold entry over its target, then fold each cell's rows
 *  [@p first_row, @p end_row) into the cell the caller bound (the cell's op). A cell is the reduction over the samples
 *  the launch ran: with no row written it takes the op's identity (0, +inf, -inf, true), never what it held. */
void fold_plan(const eg_plan_s& plan, int threads, std::int64_t first_row, std::int64_t end_row);

/** @brief One serial call of @p fn, a host function of @p unit, over @p part
 * with the scratch the unit states. A thread that cannot reserve it fails the
 * launch by name (EG_FAULT) before the call. */
void host_serial(const eg_unit_s& unit, eagle::exec::HostBody fn,
    void* const* args, const eagle::exec::Partition& part);

/** @brief The host entry of @p unit over @p part as a team of at most @p
 * threads threads (``exec::HostTeam::run_team``), with the scratch the unit
 * states; returns the tiles run. A thread that cannot reserve it fails the
 * launch by name (EG_FAULT) before any tile. */
std::size_t host_team(const eg_unit_s& unit, void* const* args,
    const eagle::exec::Partition& part, int threads,
    std::size_t bytesPerSample = 0);

/** @brief Whether the memory of @p a and @p b overlaps. */
bool overlaps(const DLTensor& a, const DLTensor& b);

/** @brief Refuse @p plane unless it is compact and (when @p write) writable; @p what names it in the reason. */
void check_access(const eg_plane_s& plane, bool write, const char* what);

/** @brief Check a copy request against @p ctx's planes; refuses as eg_copy states. */
void copy_check(const Context& ctx, eg_plane_s* src, eg_plane_s* dst);
/** @brief Run a checked copy (nothing when both planes are one range of memory). */
void copy_exec(const eg_plane_s& src, const eg_plane_s& dst);

/** @brief Run the checked transform @p plan once, @p in -> @p out, on at most @p threads threads (host/Fft.cpp):
 *  pocketfft, then the plan's Hermitian weight. The result is bitwise the same for any thread count. */
void fft_exec(const eg_fft_s& plan, const eg_plane_s& in, const eg_plane_s& out, int threads);

/** @brief Run the checked product @p gemm once, C (+)= op(@p a) op(@p b) into @p c (host/Gemm.cpp): an ordered triple loop. */
void gemm_exec(const eg_gemm_s& gemm, const eg_plane_s& a, const eg_plane_s& b, const eg_plane_s& c);

}  // namespace host
}  // namespace door
}  // namespace eagle
