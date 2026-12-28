// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// A program that fails one chosen allocation inside a host pool launch and then
// uses the pool again: a failed allocation must leave the pool free and every
// worker reachable. It replaces the global operator new, which a test binary
// cannot do for one row, so tests/test_HostPool.cpp runs it as a child process.
// Exit 0 when the pool stays usable; 2 when a later launch did not get its
// team, 3 when no launch failed, 4 when a short caller's hand-over failed, 5
// when a failed launch left a worker slot without its worker.
#include "eagle/exec/HostPool.h"

#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <new>
#include <thread>

namespace {
std::atomic<long> g_fail_at{
    -1
}; // the allocation (counted from 0) that fails; -1: none
std::atomic<long> g_allocations{ 0 };

// The threads that took a call of the last launch, written without allocating
// (an allocation in a call could be the one that fails).
std::thread::id g_seen[64];
std::atomic<int> g_arrived{ 0 };

// Notes this thread, then waits until the whole team arrived (at most a
// second), so each thread of the team takes exactly one call.
void noteThread(const void* ctx, std::uint32_t)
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

void* handOverFromShortThread(void* done)
{
    const int team = 1;
    const eagle::exec::detail::HostPool::Job job{ 1, nullptr, &noteThread,
        &team };
    eagle::exec::detail::HostPool::instance().hand_over(job, 1, 0);
    *static_cast<bool*>(done) = true;
    return nullptr;
}
} // namespace

void* operator new(std::size_t bytes)
{
    const long at = g_fail_at.load();
    if (at >= 0 && g_allocations.fetch_add(1) == at)
        throw std::bad_alloc();
    if (void* p = std::malloc(bytes != 0 ? bytes : 1))
        return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept
{
    std::free(p);
}
void operator delete(void* p, std::size_t) noexcept
{
    std::free(p);
}

int main()
{
    alarm(60); // a pool left busy makes the hand-over below wait: the signal
               // ends the probe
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
    bool done = false;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 512 * 1024);
    pthread_t thread;
    if (pthread_create(&thread, &attr, &handOverFromShortThread, &done) != 0)
        return 4;
    pthread_attr_destroy(&attr);
    pthread_join(thread, nullptr);
    return done ? 0 : 4;
}
