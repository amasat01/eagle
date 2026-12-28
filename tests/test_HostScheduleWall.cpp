// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/* The wall of the host schedules: in its regime (a small batch and several independent branches) running the branches
 * as tasks, one per thread, is faster than sharing every node of every branch over the whole team, which is the
 * work_share arm the same stage would otherwise take. The team runs a cheap node in place once it has measured it, so
 * the two arms are close: measured on a quiet ten-core machine the stage takes about 6 us as tasks and 11 us shared
 * (ratio 1.6 to 1.95 over ten runs); the wall is set below the smallest ratio seen, since both arms are a few
 * microseconds and any other load moves them. The regime rule itself is pinned in test_HostSchedule.cpp.
 * CUDA-free; compiled by CXX in BOTH build modes with EAGLE_CPU_ONLY forced on this one source. */
#include <gtest/gtest.h>

#include "eagle/exec/HostSchedule.h"
#include "eagle/exec/HostTeam.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <vector>

namespace eagle_tests {
namespace HostScheduleWallTest {

using namespace eagle::exec;

namespace {

constexpr std::int64_t SAMPLES = 1024;
constexpr int BRANCHES = 8, NODES_PER_BRANCH = 16, REPEATS = 7;
constexpr double MIN_SPEEDUP = 1.3;
constexpr int MIN_THREADS = 4;

struct Planes { const double* in; double* out; };

void step(void* const* params, std::int64_t base, std::int64_t count,
    std::int64_t, void*)
{
    const auto* p = static_cast<const Planes*>(params[0]);
    for (std::int64_t i = base; i < base + count; ++i) p->out[i] = p->in[i] * 2.0 + 1.0;
}

// The best of REPEATS wall times of @p run, in seconds.
template <class Run>
double bestOf(Run&& run)
{
    double best = std::numeric_limits<double>::infinity();
    for (int r = 0; r < REPEATS; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        run();
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

}  // namespace

TEST(HostScheduleWall, BranchTasksIsFasterThanWorkShareInItsRegime)
{
    if (host_max_threads() < MIN_THREADS) GTEST_SKIP() << "needs a host team of at least " << MIN_THREADS << " threads";
    ASSERT_EQ(resolve(SAMPLES, BRANCHES, host_max_threads(), true), Schedule::BranchTasks);

    std::vector<std::vector<double>> a(BRANCHES), b(BRANCHES);
    std::vector<Planes> ab(BRANCHES), ba(BRANCHES);
    std::vector<HostBranch> branches(BRANCHES);
    for (int k = 0; k < BRANCHES; ++k) {
        a[k].assign(SAMPLES, 0.5 + k);
        b[k].assign(SAMPLES, 0.0);
        ab[k] = { a[k].data(), b[k].data() };
        ba[k] = { b[k].data(), a[k].data() };
        for (int d = 0; d < NODES_PER_BRANCH; ++d)
            branches[k].push_back({ &step, { d % 2 ? &ba[k] : &ab[k] }, { Partition::whole(SAMPLES) } });
    }
    const auto workShare = [&] {
        for (const HostBranch& branch : branches)
            for (const HostBranchNode& node : branch)
                HostTeam::run(node.entry, node.params.data(), node.parts[0], 0,
                    node.scratchBytes);
    };
    runHostBranches(branches);
    workShare();  // warm both arms
    const double tasks = bestOf([&] { runHostBranches(branches); });
    const double shared = bestOf(workShare);
    EXPECT_GE(shared / tasks, MIN_SPEEDUP) << "tasks " << tasks * 1e6 << " us, work_share " << shared * 1e6 << " us";
}

}  // namespace HostScheduleWallTest
}  // namespace eagle_tests
