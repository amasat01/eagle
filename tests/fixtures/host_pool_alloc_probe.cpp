// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// A program that fails one chosen allocation inside a host pool launch and then
// uses the pool again: a failed allocation must leave the pool free and every
// worker reachable. It replaces the global operator new, which a test binary
// cannot do for one row, so tests/test_HostPool.cpp runs it as a child process.
// Exit 0 when the pool stays usable; 2 when a later launch did not get its
// team, 3 when no launch failed, 4 when a short caller's hand-over failed.
#include "eagle/exec/HostPool.h"

#include <pthread.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <new>
#include <set>
#include <thread>

namespace {
std::atomic<long> g_fail_at{
    -1
}; // the allocation (counted from 0) that fails; -1: none
std::atomic<long> g_allocations{ 0 };

std::mutex g_seen_mu;
std::set<std::thread::id> g_seen;
std::atomic<int> g_arrived{ 0 };

// Notes this thread, then waits until the whole team arrived (at most a
// second), so each thread of the team takes exactly one call.
void noteThread(const void* ctx, std::uint32_t)
{
    {
        std::lock_guard<std::mutex> lock(g_seen_mu);
        g_seen.insert(std::this_thread::get_id());
    }
    const int team = *static_cast<const int*>(ctx);
    g_arrived.fetch_add(1);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (g_arrived.load() < team && std::chrono::steady_clock::now() < end) {
    }
}

// The threads a launch of a team of @p team ran on.
std::size_t threadsOfLaunch(int team)
{
    g_seen.clear();
    g_arrived.store(0);
    const eagle::exec::detail::HostPool::Job job{
        static_cast<std::uint32_t>(team), nullptr, &noteThread, &team
    };
    eagle::exec::detail::HostPool::instance().run(job, team);
    return g_seen.size();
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
    int failed = 0;
    for (int round = 0; round < 4; ++round) {
        const int team = 2 + 2 * round; // each round starts new workers
        g_allocations.store(0);
        g_fail_at.store(round % 2);
        try {
            threadsOfLaunch(team);
        } catch (const std::bad_alloc&) {
            ++failed;
        }
        g_fail_at.store(-1);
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
