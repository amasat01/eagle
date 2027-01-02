// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// `eagle::exec::HostTeam` — the HOST execution structure of the heterogeneous
// execution contract (aether-abi/2).
//
// WHAT MOVED. Under aether-abi/1 the plugin owned its own threading: the
// generator emitted
// `{name}_host(void* const* params, int32_t n)` with an INTERNAL
// `#pragma omp parallel for`, and eagle's host
// registry just called it once. Under v2 the entry is a SERIAL range over
// `[base, base+count)` and the threading is EAGLE'S: this class cuts the
// partition into contiguous TILES and calls the entry once per tile, each tile
// carrying its OWN triple: with the plugin's own loop removed but the plane
// addressing left alone, every tile would have re-based its `t` at 0 and every
// tile would have written accum/wide column `t`. A per-tile triple makes the
// global index `base + local` on every tile, so the columns are disjoint by
// construction.
//
// Deliberately minimal: team + contiguous tiles ONLY. No barrier/single,
// no `nowait` chaining, no SIMD-inner arm -- those arrive when a downstream DSL
// rework consumes this API.
//
// SCHEDULE is dynamic: a thread takes the next tile when it finishes its last,
// so a tile that runs long (its samples take more steps, or its thread was
// descheduled on a shared machine) does not hold the team's one barrier while
// the others idle. Tiles are still contiguous and each still gets its own
// triple, so which thread ran a tile changes no result.
//
// TILE SIZE is the `Host::launch` rule, not a new one:
// `aether::optimalTileSize<T> (bytesPerSample)` (aether `backend/cpu/Tiled.h`),
// the same L2-derived sizing `eagle::cpu::Host::launch` passes through — pass
// the SAME `bytesPerSample` across every host kernel in a step for cross-kernel
// L2 residency, exactly as documented on `Host::launch` above.
//
// SCRATCH. A generated body (`HostBody`) takes the scratch of the thread that
// runs its tile as its fifth argument: the caller's own tiles use the launch
// depth it opens on its thread, a worker's tiles its slot's (HostPool.h). A
// plugin registry's four-argument entry (`HostEntryV2`) takes none and is run
// through the same tiles.
#pragma once

#include "eagle/exec/HostPool.h"
#include "eagle/exec/Partition.h"
#include "eagle/typedefs.h"

#include <aether/backend/cpu/Tiled.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace eagle {
namespace exec {

/**
 * @brief The host execution structure: eagle's host pool over contiguous tiles
 *        of one partition, each tile driving the SAME body through its own triple.
 */
struct HostTeam {

    /** @brief How long the caller runs the first tiles itself to learn what a tile costs (microseconds). */
    static constexpr double HOST_PROBE_US = 2.0;
    /** @brief The least work one claim of a team thread carries (microseconds). */
    static constexpr double HOST_LANE_US = 5.0;

    /** @brief What one tile of an entry cost when this thread last probed it. */
    struct Cost {
        /** @brief Address of the entry the cost belongs to. */
        std::uintptr_t entry   = 0;
        /** @brief Tile size in samples the cost is measured at. */
        std::int64_t tile = 0;
        /** @brief Measured cost of one tile in microseconds. */
        double perTileUs = 0.0;
        /** @brief Launches counted since the last measurement. */
        std::uint32_t launches = 0;
    };

    /** @brief The thread's remembered cost of the entry at @p entry: a small
     * table keyed by its address. */
    static Cost& remembered(std::uintptr_t entry)
    {
        static thread_local Cost table[16];
        return table[(entry >> 4) & 15];
    }

    /** @brief The tile size (in samples) this team would use for @p bytesPerSample
     *  — `Host::launch`'s own L2-derived rule (`aether::optimalTileSize<double>`),
     *  exposed so a test can fix the schedule rather than infer it. `0` falls back
     *  to aether's compile-time `DEFAULT_TILE_SIZE`, exactly as `Host::launch` does. */
    static std::size_t tile_size(std::size_t bytesPerSample = 0) {
        return aether::optimalTileSize<double>(bytesPerSample);
    }

    /** @brief How many tiles @p part would be cut into. */
    static std::size_t tile_count(const Partition& part,
                                  std::size_t bytesPerSample = 0) {
        if (part.count <= 0) return 0;
        const std::size_t tile = tile_size(bytesPerSample);
        return (static_cast<std::size_t>(part.count) + tile - 1) / tile;
    }

    /**
     * @brief Run @p fn over @p part as a team of contiguous tiles.
     *
     * @param fn              the generated SERIAL body.
     * @param args            the packed role args (`params[]`), passed WHOLE to
     *                        every tile — eagle does NO pointer arithmetic on
     *                        them (L2); the body slices by its own triple.
     * @param part            the partition this team covers.
     * @param bytesPerSample  the caller's per-sample working-set estimate,
     * driving the L2-derived tile size (`Host::launch`'s rule).
     * @param scratchBytes    the scratch one thread needs for @p fn (its unit's
     *                        `host_scratch_bytes`).
     * @return the number of tiles actually run.
     * @throws HostScratchShort before any tile when the calling thread cannot
     *         reserve @p scratchBytes.
     */
    static std::size_t run(HostBody fn, void* const* args,
        const Partition& part, std::size_t bytesPerSample,
        std::size_t scratchBytes)
    {
        return run_team(
            fn, args, part, host_max_threads(), bytesPerSample, scratchBytes);
    }

    /** @brief :func:`run` on at most @p threads threads of the process pool,
     * whatever the process-wide or thread-local setting (a caller that states
     * its own count). */
    static std::size_t run_team(HostBody fn, void* const* args,
        const Partition& part, int threads, std::size_t bytesPerSample,
        std::size_t scratchBytes)
    {
        return runTiles(fn, args, part, threads, bytesPerSample, scratchBytes);
    }

    /**
     * @brief Run @p fn SERIALLY over @p part — one call, one triple, with the
     *        scratch of a launch depth the calling thread opens.
     *
     * The correctness REFERENCE the band rows are judged against (the
     * generator's eagle-free host runtime becomes exactly this), and the shape
     * a legacy whole-view launch takes.
     */
    static void run_serial(HostBody fn, void* const* args,
        const Partition& part, std::size_t scratchBytes)
    {
        if (fn == nullptr)
            throw std::runtime_error("HostTeam::run_serial: null host entry");
        if (part.count <= 0)
            return;
        const HostScratchDepth scratch(scratchBytes);
        fn(args, part.base, part.count, part.nSamples, scratch.base());
    }

    /** @brief :func:`run` of a plugin registry's four-argument entry, which
     * takes no scratch. */
    static std::size_t run(HostEntryV2 fn, void* const* args,
        const Partition& part, std::size_t bytesPerSample = 0)
    {
        return runTiles(fn, args, part, host_max_threads(), bytesPerSample, 0);
    }

    /** @brief Vector-args twin of the four-argument :func:`run`. */
    static std::size_t run(HostEntryV2 fn, const std::vector<void*>& args,
                           const Partition& part, std::size_t bytesPerSample = 0) {
        return run(fn, args.data(), part, bytesPerSample);
    }

    /** @brief :func:`run_serial` of a plugin registry's four-argument entry. */
    static void run_serial(HostEntryV2 fn, void* const* args, const Partition& part) {
        if (fn == nullptr)
            throw std::runtime_error("HostTeam::run_serial: null host entry");
        if (part.count <= 0) return;
        fn(args, part.base, part.count, part.nSamples);
    }

private:
    /// The tiles of one launch: lane `i` runs tiles `[first + i * grain, first
    /// + (i + 1) * grain)`.
    template<class Entry>
    struct Tiles {
        /** @brief The body each tile runs. */
        Entry fn;
        /** @brief The packed arguments of the body. */
        void* const* args;
        /** @brief The partition the tiles cut up. */
        Partition part;
        std::int64_t tile, /**< samples per tile */
            ntiles, /**< number of tiles of the partition */
            first, /**< index of the first tile of lane 0 */
            grain; /**< tiles per lane */
    };

    static void call(HostBody fn, void* const* args, std::int64_t base,
        std::int64_t count, std::int64_t nSamples, void* scratch)
    {
        fn(args, base, count, nSamples, scratch);
    }
    static void call(HostEntryV2 fn, void* const* args, std::int64_t base,
        std::int64_t count, std::int64_t nSamples, void*)
    {
        fn(args, base, count, nSamples);
    }

    /** @brief Run tile @p t of @p s, with its own triple and @p scratch. */
    template<class Entry>
    static void oneTile(const Tiles<Entry>& s, std::int64_t t, void* scratch)
    {
        const std::int64_t base  = s.part.base + t * s.tile;
        const std::int64_t count = (t + 1 == s.ntiles)
            ? (s.part.base + s.part.count - base)
            : s.tile;
        call(s.fn, s.args, base, count, s.part.nSamples, scratch);
    }

    /** @brief Run the tiles of lane @p lane of the launch at @p ctx (a
     * `Tiles`) with the scratch of the thread running it. */
    template<class Entry>
    static void runLane(const void* ctx, std::uint32_t lane, void* scratch)
    {
        const auto& s           = *static_cast<const Tiles<Entry>*>(ctx);
        const std::int64_t from = s.first + lane * s.grain;
        const std::int64_t to   = std::min(s.ntiles, from + s.grain);
        for (std::int64_t t = from; t < to; ++t)
            oneTile(s, t, scratch);
    }

    template<class Entry>
    static std::size_t runTiles(Entry fn, void* const* args,
        const Partition& part, int threads, std::size_t bytesPerSample,
        std::size_t scratchBytes)
    {
        if (fn == nullptr)
            throw std::runtime_error("HostTeam::run: null host entry");
        if (part.count <= 0)
            return 0;
        const std::int64_t tile
            = static_cast<std::int64_t>(tile_size(bytesPerSample));
        const std::int64_t ntiles = (part.count + tile - 1) / tile;
        Tiles<Entry> tiles{ fn, args, part, tile, ntiles, 0, 1 };
        std::int64_t done = 0;
        double perTile    = 0.0;
        { // the tiles the caller runs before the pool: its scratch, closed
          // again before the pool reopens it
            const HostScratchDepth scratch(scratchBytes);
            // One tile or a one-thread team runs in place: no thread to wake
            // (the wake-up is most of an N=1 launch).
            if (ntiles == 1 || threads <= 1) {
                for (std::int64_t t = 0; t < ntiles; ++t)
                    oneTile(tiles, t, scratch.base());
                return static_cast<std::size_t>(ntiles);
            }
            // COST. What a tile costs is not known before it runs: a tile of a
            // cheap kernel is tens of nanoseconds, of a heavy one tens of
            // microseconds. The calling thread remembers it per entry; with
            // none remembered (and again every 64th launch, since a kernel's
            // cost can move with its data) it PROBES: it runs the first tiles
            // itself, in order, 1 then 2 then 4 ..., until HOST_PROBE_US is
            // spent. The tiles and their triples never change, only who runs
            // them, so no result depends on any of this.
            const auto entry = reinterpret_cast<std::uintptr_t>(fn);
            Cost& cost       = remembered(entry);
            if (cost.entry != entry || cost.tile != tile
                || (++cost.launches & 63) == 0) {
                using clock   = std::chrono::steady_clock;
                const auto t0 = clock::now();
                double spent  = 0.0;
                for (std::int64_t step = 1;
                    done < ntiles && spent < HOST_PROBE_US; step *= 2) {
                    const std::int64_t stop = std::min(ntiles, done + step);
                    for (; done < stop; ++done)
                        oneTile(tiles, done, scratch.base());
                    spent = std::chrono::duration<double, std::micro>(
                        clock::now() - t0)
                                .count();
                }
                cost
                    = Cost{ entry, tile, spent / static_cast<double>(done), 0 };
            }
            perTile = cost.perTileUs;
            if (perTile * static_cast<double>(ntiles - done)
                < 2 * detail::HOST_FLOOR_US) { // waking the team costs more
                                               // than it saves
                for (; done < ntiles; ++done)
                    oneTile(tiles, done, scratch.base());
                return static_cast<std::size_t>(ntiles);
            }
        }
        // GRAIN. A thread takes `grain` consecutive tiles per claim, so the
        // claim (two shared atomics) is paid once per HOST_LANE_US of work and
        // not once per tile; never fewer than 4 claims per thread, so a long
        // tile still cannot hold the team.
        const std::int64_t rest = ntiles - done;
        tiles.first             = done;
        tiles.grain             = std::clamp<std::int64_t>(
            static_cast<std::int64_t>(HOST_LANE_US / perTile) + 1, 1,
            std::max<std::int64_t>(
                1, rest / (4 * static_cast<std::int64_t>(threads))));
        const std::int64_t lanes = (rest + tiles.grain - 1) / tiles.grain;
        const detail::HostPool::Job job{ static_cast<std::uint32_t>(lanes),
            nullptr, &runLane<Entry>, &tiles, scratchBytes };
        detail::HostPool::instance().run(job, threads);
        return static_cast<std::size_t>(ntiles);
    }
};

}  // namespace exec
}  // namespace eagle
