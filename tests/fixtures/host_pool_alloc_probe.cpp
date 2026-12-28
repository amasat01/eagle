// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// A program that fails one chosen allocation, then one chosen scratch mapping,
// inside a host pool launch and then uses the pool again: a failed allocation
// must leave the pool free and every worker reachable, and a worker slot whose
// scratch could not be mapped must end the team there while the job still
// completes on the threads before it. It replaces the global operator new and
// mmap, which a test binary cannot do for one row, so tests/test_HostPool.cpp
// runs it as a child process. Exit 0 when the pool stays usable; 2 when a later
// launch did not get its team, 3 when no launch failed, 5 when a failed launch
// left a worker slot without its worker, 6 when a slot that could not map its
// scratch did not end the team or the job did not complete. Run as
// `host_pool_alloc_probe region`, it fails the scratch mapping of one thread of
// an OpenMP region of four that runs a host table stage: exit 0 when every
// thread of the region threw and no body ran, then a run without the failure
// ran on every thread; 7 when a thread ran on or a body ran, 8 when the next
// run did not run on every thread, 77 without OpenMP.
#include "eagle/exec/HostPool.h"
#include "eagle/exec/HostTable.h"

#include <dlfcn.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <new>
#include <thread>

namespace {
std::atomic<long> g_fail_at{
    -1
}; // the allocation (counted from 0) that fails; -1: none
std::atomic<long> g_allocations{ 0 };
std::size_t g_planted_bytes = 0; // the length of the mappings counted below
std::atomic<long> g_fail_map_at{
    -1
}; // the mapping of that length (counted from 0) that fails; -1: none
std::atomic<long> g_planted_maps{ 0 };

// The threads that took a call of the last launch, written without allocating
// (an allocation in a call could be the one that fails).
std::thread::id g_seen[64];
std::atomic<int> g_arrived{ 0 };

// Notes this thread, then waits until the whole team arrived (at most a
// second), so each thread of the team takes exactly one call.
void noteThread(const void* ctx, std::uint32_t, void*)
{
    g_seen[g_arrived.fetch_add(1)] = std::this_thread::get_id();
    const int team = *static_cast<const int*>(ctx);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (g_arrived.load() < team && std::chrono::steady_clock::now() < end) {
    }
}

// The threads a launch of a team of @p team ran on.
std::size_t threadsOfLaunch(int team)
{
    g_arrived.store(0);
    const eagle::exec::detail::HostPool::Job job{
        static_cast<std::uint32_t>(team), nullptr, &noteThread, &team
    };
    eagle::exec::detail::HostPool::instance().run(job, team);
    const int calls      = g_arrived.load();
    std::size_t distinct = 0;
    for (int i = 0; i < calls; ++i)
        distinct += std::find(g_seen, g_seen + i, g_seen[i]) == g_seen + i;
    return distinct;
}

} // namespace

extern "C" void* mmap(
    void* addr, std::size_t len, int prot, int flags, int fd, off_t offset)
{
    using Map = void* (*)(void*, std::size_t, int, int, int, off_t);
    static const Map system = reinterpret_cast<Map>(dlsym(RTLD_NEXT, "mmap"));
    if (len == g_planted_bytes
        && g_planted_maps.fetch_add(1) == g_fail_map_at.load()) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    return system(addr, len, prot, flags, fd, offset);
}

namespace {
// The memory the replaced operator new hands out: one static arena taken in
// order and never given back, so the replaced pair owns its memory alone (no
// C allocator behind it that a compiler could pair with the wrong release).
// The probe makes a few thousand small allocations at most.
constexpr std::size_t kArenaBytes = std::size_t{ 64 } << 20;
alignas(__STDCPP_DEFAULT_NEW_ALIGNMENT__) unsigned char g_arena[kArenaBytes];
std::atomic<std::size_t> g_arena_used{ 0 };
} // namespace

void* operator new(std::size_t bytes)
{
    const long at = g_fail_at.load();
    if (at >= 0 && g_allocations.fetch_add(1) == at)
        throw std::bad_alloc();
    constexpr std::size_t align = __STDCPP_DEFAULT_NEW_ALIGNMENT__;
    const std::size_t rounded
        = (std::max<std::size_t>(bytes, 1) + align - 1) / align * align;
    const std::size_t first = g_arena_used.fetch_add(rounded);
    if (first + rounded > kArenaBytes)
        throw std::bad_alloc();
    return g_arena + first;
}
void operator delete(void*) noexcept
{
}
void operator delete(void*, std::size_t) noexcept
{
}

namespace {
// A tile of the region rows: notes its thread, then waits (at most a second)
// until four tiles started, so each thread of a region of four takes one.
void noteTile(void* const*, std::int64_t, std::int64_t, std::int64_t, void*)
{
    g_seen[g_arrived.fetch_add(1)] = std::this_thread::get_id();
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (g_arrived.load() < 4 && std::chrono::steady_clock::now() < end) { }
}

int regionRows()
{
#if defined(_OPENMP)
    // Each of the four threads maps its scratch once: mapping 1 fails.
    g_planted_bytes = (std::size_t{ 5 } << 20)
        + 3 * static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    const auto tile
        = static_cast<std::int64_t>(eagle::exec::HostTeam::tile_size(0));
    const std::vector<eagle::exec::HostBranch> branches{
        eagle::exec::HostBranch{ eagle::exec::HostBranchNode{ &noteTile, { },
            { eagle::exec::Partition::whole(4 * tile) }, g_planted_bytes } }
    };
    const auto runRegion = [&](int& threads, int& refused) {
        threads = refused = 0;
        g_arrived.store(0);
#pragma omp parallel num_threads(4) reduction(+ : threads, refused)
        {
            threads = 1;
            try {
                eagle::exec::runHostStageShared(branches);
            } catch (const eagle::exec::HostScratchShort&) {
                refused = 1;
            }
        }
    };
    int threads = 0, refused = 0;
    g_planted_maps.store(0);
    g_fail_map_at.store(1);
    runRegion(threads, refused);
    g_fail_map_at.store(-1);
    if (threads != 4 || refused != 4 || g_arrived.load() != 0)
        return 7;
    runRegion(threads, refused);
    std::size_t distinct = 0;
    for (int i = 0; i < g_arrived.load(); ++i)
        distinct += std::find(g_seen, g_seen + i, g_seen[i]) == g_seen + i;
    return refused == 0 && g_arrived.load() == 4 && distinct == 4 ? 0 : 8;
#else
    return 77;
#endif
}
} // namespace

int main(int argc, char** argv)
{
    alarm(60); // a pool left busy makes a later launch wait: the signal ends
               // the probe
    if (argc == 2 && std::strcmp(argv[1], "region") == 0)
        return regionRows();
    // Each round starts one new worker and fails each of its first allocations
    // in turn, so the worker's own record and its slot both meet a failure.
    auto& pool = eagle::exec::detail::HostPool::instance();
    int failed = 0;
    for (int round = 0; round < 6; ++round) {
        const int team = 2 + round;
        for (long at = 0; at < 4; ++at) {
            g_allocations.store(0);
            g_fail_at.store(at);
            try {
                threadsOfLaunch(team);
            } catch (const std::bad_alloc&) {
                ++failed;
            }
            g_fail_at.store(-1);
            if (!pool.slots_match_workers())
                return 5;
        }
        if (threadsOfLaunch(team) != static_cast<std::size_t>(team))
            return 2;
    }
    if (failed == 0)
        return 3;
    // The caller maps its scratch first (mapping 0), then the launcher maps
    // slot 0 and slot 1 (mapping 2, which fails): the team ends before slot 1.
    g_planted_bytes = (std::size_t{ 3 } << 20)
        + 7 * static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    g_planted_maps.store(0);
    g_fail_map_at.store(2);
    g_arrived.store(0);
    const int pair = 2;
    const eagle::exec::detail::HostPool::Job wide{ 8, nullptr, &noteThread,
        &pair, g_planted_bytes };
    pool.run(wide, 8);
    g_fail_map_at.store(-1);
    std::size_t distinct = 0;
    for (int i = 0; i < g_arrived.load(); ++i)
        distinct += std::find(g_seen, g_seen + i, g_seen[i]) == g_seen + i;
    if (g_arrived.load() != 8 || distinct != 2)
        return 6;
    if (threadsOfLaunch(8) != 8)
        return 2;
    return 0;
}
