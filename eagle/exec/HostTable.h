// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// The host stage runners a host table is built on: the caller's team, and a
// sample range on the calling thread (`plugin/graph_handoff.h`).
#pragma once

#include "eagle/exec/HostSchedule.h"
#include "eagle/exec/HostTableAbi.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace eagle {
namespace exec {

/**
 * @brief Run the nodes in order over the CALLER's team: the same loop as
 *        `runHostStage`, with the tile loop left orphaned so it binds to the
 *        region the caller is already in. Every thread of that region must
 *        call. Outside any region this is `runHostStage`. Inside one, every
 *        thread compares its stack left with the stage's need and opens its
 *        own scratch for the stage's widest node, then the region's threads
 *        agree at a barrier: when any of them is short of stack every thread
 *        throws `HostStackRefused`, else when any could not reserve the
 *        scratch every thread throws `HostScratchShort`, and no node runs.
 *        Outside a region the calling thread compares its stack first.
 */
inline void runHostStageShared(const std::vector<HostBranch>& branches)
{
#ifdef _OPENMP
    if (omp_get_level() > 0) {
        detail::checkEntries(branches, "runHostStageShared");
        const std::size_t bytes = detail::scratchOf(branches);
        // What this thread cannot do: 0 nothing, 1 reserve the scratch,
        // 2 hold the stage's stack (the stronger refusal).
        int refusal = 0;
        std::string why;
        std::optional<HostScratchDepth> scratch;
        try {
            detail::checkStack(branches);
            scratch.emplace(bytes);
        } catch (const HostStackRefused& e) {
            refusal = 2, why = e.what();
        } catch (const HostScratchShort& e) {
            refusal = 1, why = e.what();
        }
        // One word for the region: the address of the single thread's own,
        // which lives until the closing barrier below.
        std::atomic<int> worstHere{ 0 };
        std::atomic<int>* worst = &worstHere;
#pragma omp single copyprivate(worst)
        {
        }
        if (refusal != 0)
            worst->fetch_or(refusal, std::memory_order_relaxed);
#pragma omp barrier
        const int agreed = worst->load(std::memory_order_relaxed);
#pragma omp barrier
        if ((agreed & 2) != 0)
            throw HostStackRefused(refusal == 2
                    ? why
                    : "host table: another thread of the parallel region has "
                      "less stack left than the "
                        + std::to_string(detail::stackOf(branches))
                        + " bytes a host body needs; nothing ran");
        if (agreed != 0)
            throw HostScratchShort(refusal == 1
                    ? why
                    : "host scratch: another thread of the parallel region "
                      "could not reserve the "
                        + std::to_string(bytes)
                        + " bytes a host body needs; nothing ran");
        const std::int64_t tile = static_cast<std::int64_t>(HostTeam::tile_size(0));
        for (const HostBranch& branch : branches)
            for (const HostBranchNode& node : branch) {
                for (const Partition& part : node.parts) {
                    if (part.count <= 0) continue;
                    const std::int64_t ntiles = (part.count + tile - 1) / tile;
#pragma omp for schedule(dynamic)
                    for (std::int64_t t = 0; t < ntiles; ++t) {
                        const std::int64_t base = part.base + t * tile;
                        const std::int64_t count = (t + 1 == ntiles)
                            ? (part.base + part.count - base) : tile;
                        node.entry(node.params.data(), base, count,
                            part.nSamples, scratch->base());
                    }
                }
            }
        return;
    }
#endif
    detail::checkStack(branches);
    runHostStage(branches);
}

/**
 * @brief Run the nodes in order on the CALLING thread, with its own scratch
 * for the stage's widest node, over the samples [@p base, @p base + @p count)
 * only: each partition is intersected with the range and the intersection runs
 * ascending in tiles of at most `HostTeam::tile_size(0)` samples from the
 * range's base (the L2 rule is a cap, not an alignment). No OpenMP construct,
 * no shared state. Throws `HostStackRefused` before any node when the
 * thread's stack left cannot hold the stage's need, and `HostScratchShort`
 * when it cannot reserve the scratch.
 */
inline void runHostStageRange(const std::vector<HostBranch>& branches,
    std::int64_t base, std::int64_t count)
{
    detail::checkEntries(branches, "runHostStageRange");
    detail::checkStack(branches);
    const HostScratchDepth scratch(detail::scratchOf(branches));
    const std::int64_t tile = static_cast<std::int64_t>(HostTeam::tile_size(0));
    for (const HostBranch& branch : branches)
        for (const HostBranchNode& node : branch)
            for (const Partition& part : node.parts) {
                const std::int64_t end
                    = std::min(part.base + part.count, base + count);
                for (std::int64_t at = std::max(part.base, base); at < end;
                    at += tile)
                    node.entry(node.params.data(), at, std::min(tile, end - at),
                        part.nSamples, scratch.base());
            }
}

}  // namespace exec
}  // namespace eagle
