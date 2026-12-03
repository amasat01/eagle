// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// The host table of a graph: its CPU stages frozen as plain data, run from
// inside another runtime's OpenMP region (`plugin/graph_handoff.h`).
#pragma once

#include "eagle/exec/HostSchedule.h"
#include "eagle/exec/HostTableAbi.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace eagle {
namespace exec {

/** @brief Count of binds and rebuilds of a graph; a table made at one value is stale at another. */
using HostVersion = std::shared_ptr<std::atomic<std::int64_t>>;

/**
 * @brief Run the nodes in order over the CALLER's team: the same loop as
 *        `runHostStage`, with the tile loop left orphaned so it binds to the
 *        region the caller is already in. Every thread of that region must call.
 *        Outside any region this is `runHostStage`.
 */
inline void runHostStageShared(const std::vector<HostBranch>& branches)
{
#ifdef _OPENMP
    if (omp_get_level() > 0) {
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
 * @brief Run the nodes in order on the CALLING thread over the samples [@p
 * base, @p base + @p count) only: each partition is intersected with the range
 * and the intersection runs ascending in tiles of at most
 * `HostTeam::tile_size(0)` samples from the range's base (the L2 rule is a cap,
 * not an alignment). No OpenMP construct, no shared state.
 */
inline void runHostStageRange(const std::vector<HostBranch>& branches,
    std::int64_t base, std::int64_t count)
{
    const std::int64_t tile = static_cast<std::int64_t>(HostTeam::tile_size(0));
    for (const HostBranch& branch : branches)
        for (const HostBranchNode& node : branch) {
            if (node.entry == nullptr)
                throw std::runtime_error("runHostStageRange: null host entry");
            for (const Partition& part : node.parts) {
                const std::int64_t end
                    = std::min(part.base + part.count, base + count);
                for (std::int64_t at = std::max(part.base, base); at < end;
                    at += tile)
                    node.entry(node.params.data(), at, std::min(tile, end - at),
                        part.nSamples);
            }
        }
}

/** @brief The table behind an `eagle_host_table*`: stages in order, and the version it was made at. */
struct HostTable {
    eagle_host_table head{
        &HostTable::runEntry, &HostTable::runRangeEntry,
        &HostTable::rangeGranuleEntry
    }; // first member: the handle is the table's address
    std::vector<std::vector<HostBranch>> stages;
    HostVersion version;
    std::int64_t madeAt = 0;
    /// Stated by whoever builds the table: every node reads and writes only
    /// rows of its own samples, and every partition of every node is indexed by
    /// sample over the same sample count. `false` is the safe side.
    bool sampleLocal = false;

    HostTable(std::vector<std::vector<HostBranch>> s, HostVersion v,
        bool local = false)
        : stages(std::move(s))
        , version(std::move(v))
        , madeAt(version->load())
        , sampleLocal(local)
    {
    }

    bool stale() const { return version->load() != madeAt; }

    static int runEntry(const eagle_host_table* t) noexcept
    {
        const auto* self = reinterpret_cast<const HostTable*>(t);
        if (self->stale()) return EAGLE_HOST_TABLE_STALE;
        try {
            for (const auto& stage : self->stages) runHostStageShared(stage);
        } catch (...) {
            return EAGLE_HOST_TABLE_FAILED;
        }
        return EAGLE_HOST_TABLE_OK;
    }

    /// A node entry takes any base and count (its tail is masked); eagle's own
    /// pool already cuts at multiples of `LANE_PACKET`, one cache line of
    /// doubles, which also keeps two threads off one line.
    static constexpr std::int64_t granule = detail::LANE_PACKET;

    /// Whole granules, inside the samples: `base` on a granule boundary, the
    /// end on one or at the last sample.
    bool rangeFits(std::int64_t base, std::int64_t count) const
    {
        if (base < 0 || count < 0 || base % granule != 0)
            return false;
        for (const auto& stage : stages)
            for (const HostBranch& branch : stage)
                for (const HostBranchNode& node : branch)
                    for (const Partition& part : node.parts) {
                        const std::int64_t end = base + count;
                        if (end > part.nSamples
                            || (end % granule != 0 && end != part.nSamples))
                            return false;
                    }
        return true;
    }

    static long long rangeGranuleEntry(const eagle_host_table*) noexcept
    {
        return granule;
    }

    static int runRangeEntry(
        const eagle_host_table* t, long long base, long long count) noexcept
    {
        const auto* self = reinterpret_cast<const HostTable*>(t);
        if (self->stale())
            return EAGLE_HOST_TABLE_STALE;
        if (!self->sampleLocal)
            return EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL;
        if (!self->rangeFits(base, count))
            return EAGLE_HOST_TABLE_BAD_RANGE;
        try {
            for (const auto& stage : self->stages)
                runHostStageRange(stage, base, count);
        } catch (...) {
            return EAGLE_HOST_TABLE_FAILED;
        }
        return EAGLE_HOST_TABLE_OK;
    }
};

}  // namespace exec
}  // namespace eagle
