// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// The host stage runners a host table is built on: the caller's team, and a
// sample range on the calling thread (`plugin/graph_handoff.h`).
#pragma once

#include "eagle/exec/HostSchedule.h"
#include "eagle/exec/HostTableAbi.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace eagle {
namespace exec {

/**
 * @brief Run the nodes in order over the CALLER's team: the same loop as
 *        `runHostStage`, with the tile loop left orphaned so it binds to the
 *        region the caller is already in. Every thread of that region must
 * call. Outside any region this is `runHostStage`. Inside one, a thread short
 *        of stack (`detail::stack_short`) cannot hand its tiles over and throws
 *        `HostStackShort` before it runs any.
 */
inline void runHostStageShared(const std::vector<HostBranch>& branches)
{
#ifdef _OPENMP
    if (omp_get_level() > 0) {
        if (const auto left = detail::stack_short())
            throw HostStackShort(detail::stack_short_words(*left,
                "it is inside a parallel region, whose shared loop cannot hand "
                "its tiles to eagle's workers; give the region's threads a "
                "larger stack (OMP_STACKSIZE)"));
        const std::int64_t tile = static_cast<std::int64_t>(HostTeam::tile_size(0));
        for (const HostBranch& branch : branches)
            for (const HostBranchNode& node : branch) {
                if (node.entry == nullptr)
                    throw std::runtime_error("runHostStageShared: null host entry");
                for (const Partition& part : node.parts) {
                    if (part.count <= 0) continue;
                    const std::int64_t ntiles = (part.count + tile - 1) / tile;
#pragma omp for schedule(dynamic)
                    for (std::int64_t t = 0; t < ntiles; ++t) {
                        const std::int64_t base = part.base + t * tile;
                        const std::int64_t count = (t + 1 == ntiles)
                            ? (part.base + part.count - base) : tile;
                        node.entry(node.params.data(), base, count, part.nSamples);
                    }
                }
            }
        return;
    }
#endif
    runHostStage(branches);
}

/**
 * @brief Run the nodes in order on the CALLING thread (on one pool worker,
 * while the caller waits, when the caller is short of stack) over the samples
 * [@p base, @p base + @p count) only: each partition is intersected with the
 * range and the intersection runs ascending in tiles of at most
 * `HostTeam::tile_size(0)` samples from the range's base (the L2 rule is a cap,
 * not an alignment). No OpenMP construct, no shared state.
 */
inline void runHostStageRange(const std::vector<HostBranch>& branches,
    std::int64_t base, std::int64_t count)
{
    detail::checkEntries(branches, "runHostStageRange");
    struct Range {
        const std::vector<HostBranch>* branches;
        std::int64_t base, count;
    };
    const auto runRange = [](const void* ctx, std::uint32_t) {
        const Range& r = *static_cast<const Range*>(ctx);
        const std::int64_t tile
            = static_cast<std::int64_t>(HostTeam::tile_size(0));
        for (const HostBranch& branch : *r.branches)
            for (const HostBranchNode& node : branch)
                for (const Partition& part : node.parts) {
                    const std::int64_t end
                        = std::min(part.base + part.count, r.base + r.count);
                    for (std::int64_t at = std::max(part.base, r.base);
                        at < end; at += tile)
                        node.entry(node.params.data(), at,
                            std::min(tile, end - at), part.nSamples);
                }
    };
    const Range range{ &branches, base, count };
    const detail::HostPool::Job job{ 1, nullptr, runRange, &range };
    // A short caller hands the whole range to one worker and waits.
    if (const auto left = detail::stack_short())
        detail::HostPool::instance().hand_over(job, 1, *left);
    else
        detail::HostPool::run_in_place(job);
}

}  // namespace exec
}  // namespace eagle
