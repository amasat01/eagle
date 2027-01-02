// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/* The entry rules the device runner reads, beyond the rows test_Launch.cpp and test_Residency.cpp already pin: a register
 * count no edge is within reach of is never recompiled, a launch that asks for more threads than the entry holds tries
 * the bound, and the cost model that prices the persistent entry against the fused one answers "unknown" (0) without
 * a clock or a step cost instead of a number. CUDA-free; compiled by CXX in BOTH build modes. */
#include <gtest/gtest.h>

#include <algorithm>

#include "eagle/policy/Launch.h"

namespace eagle_tests {
namespace EntryPolicyRowsTest {

using namespace eagle::policy;

namespace {

const ResidencyDevice A100 = { 8, 0, 65536, 2048 };
const LaunchDevice H100 = { { 9, 0, 65536, 2048 }, 132, 2, 1980000 };

}  // namespace

TEST(EntryPolicyRows, ARegisterCountNoEdgeIsWithinReachOfIsNeverRecompiled)
{
    // Hand-derived from the grant rule (units of 8 registers, 64 units per sub-partition on a 65536-register SM):
    //   128 regs = 16 units -> 4 warps per sub-partition; the edge below, 120 regs = 15 units, also 4 (64 / 15 = 4)
    //   255 regs = 32 units -> 2 warps;                    the edge below, 248 regs = 31 units, also 2 (64 / 31 = 2)
    // so dropping to either edge gains no residency and there is no edge to recompile for.
    EXPECT_EQ(residentThreads(A100, 120), residentThreads(A100, 128));
    EXPECT_EQ(registerEdge(A100, 128), 0);
    EXPECT_EQ(residentThreads(A100, 248), residentThreads(A100, 255));
    EXPECT_EQ(registerEdge(A100, 255), 0);
}

TEST(EntryPolicyRows, ALaunchAsksForTheBoundOnlyWhenItWantsMoreThanTheEntryHolds)
{
    // The A100 oscillator persist entry (36 registers) holds 1536 threads per SM; at the edge below (32) it would hold 2048.
    ASSERT_EQ(residentThreads(A100, 36), 1536);
    ASSERT_EQ(residentThreads(A100, registerEdge(A100, 36)), 2048);
    EXPECT_FALSE(boundDemanded(640, residentThreads(A100, 36)));
    EXPECT_TRUE(boundDemanded(2048, residentThreads(A100, 36)));
    // A hardware-scheduled entry (46 registers, 1280 threads) demands what its edge (40 registers) holds: 1536.
    ASSERT_EQ(residentThreads(A100, 46), 1280);
    EXPECT_TRUE(boundDemanded(residentThreads(A100, registerEdge(A100, 46)), residentThreads(A100, 46)));
}

TEST(EntryPolicyRows, ThePersistToFusedPriceIsUnknownWithoutAClockOrAStepCost)
{
    const long long resident = 202752, n = 100000, steps = 1000;
    EXPECT_GT(persistOverFused(H100, true, resident, n, steps, 1.0, 41.0), 0.0);
    LaunchDevice noClock = H100;
    noClock.clockKhz = 0;
    EXPECT_EQ(persistOverFused(noClock, true, resident, n, steps, 1.0, 41.0), 0.0);
    EXPECT_EQ(persistOverFused(H100, true, resident, n, steps, 1.0, 0.0), 0.0);
}

TEST(EntryPolicyRows, TheBlockOfAnUnstatedLaunchGrowsWithTheBatchAndIsNarrowedToWhatAnSmHolds)
{
    // 108 SMs: one block step covers 2 * 108 * 32 = 6912 samples. 32 registers hold 256-thread blocks on an A100.
    const LaunchDevice a100 = { { 8, 0, 65536, 2048 }, 108, 2, 1410000 };
    EXPECT_EQ(resolvedBlock(a100, 1024, 32, 1), 32);        // ceil(1 / 6912) = 1 step of 32
    EXPECT_EQ(resolvedBlock(a100, 1024, 32, 6912), 32);     // exactly one step
    EXPECT_EQ(resolvedBlock(a100, 1024, 32, 6913), 64);     // ceil(6913 / 6912) = 2 steps
    EXPECT_EQ(resolvedBlock(a100, 1024, 32, 20000), 96);    // ceil(20000 / 6912) = 3 steps
    EXPECT_EQ(resolvedBlock(a100, 1024, 32, 1000000), 256); // 145 steps, cut at 256
    EXPECT_EQ(resolvedBlock(a100, 96, 32, 1000000), 96);    // a function that launches 96 threads at most
    // A 16384-register SM (16 units per sub-partition): 128 registers = 16 units hold one warp per sub-partition, so 4 warps = 128
    // threads, and a 256-thread block does not fit.
    const LaunchDevice small = { { 8, 0, 16384, 2048 }, 108, 2, 1410000 };
    EXPECT_EQ(resolvedBlock(small, 1024, 128, 1000000), 128);
    EXPECT_EQ(resolvedBlock(small, 1024, 64, 1000000), 256);
    // A missing fact gives 256.
    EXPECT_EQ(resolvedBlock(a100, 1024, 0, 100), 256);
    EXPECT_EQ(resolvedBlock(a100, 0, 32, 100), 256);
    EXPECT_EQ(resolvedBlock(LaunchDevice{}, 1024, 32, 100), 256);
}

TEST(EntryPolicyRows, TheBlockOfAnUnstatedLaunchIsTheLargestWarpMultipleThatAnSmHoldsWithinTheSizingRuleOverAGrid)
{
    // The property over devices, register counts, batch sizes and thread limits: the block is a warp multiple within [32, 256]
    // and the function's limit; one block fits an SM at those registers; and the next warp multiple is either past the sizing
    // rule's ideal (32 * ceil(n / (2 * SMs * 32))) or past what the SM holds. A warp of up to 255 registers a thread always
    // fits, so the fallback 256 of a missing fact is not reached here.
    // The occupancy calculator behind residentBlocks is pinned against the CUDA calculator in test_Residency.cpp.
    const int ccs[][2] = { { 6, 1 }, { 8, 0 }, { 8, 9 }, { 9, 0 } };
    for (const auto& cc : ccs) {
        const LaunchDevice dev = { { cc[0], cc[1], 65536, cc[0] == 8 && cc[1] == 9 ? 1536 : 2048 }, 108, 2, 1410000 };
        for (const int maxThreads : { 64, 96, 1024 })
            for (int regs = 16; regs <= 255; regs += 13)
                for (const long long n : { 1LL, 100LL, 6913LL, 1000000LL }) {
                    const int block = resolvedBlock(dev, maxThreads, regs, n);
                    const int upper = std::min(256, maxThreads / 32 * 32);
                    const long long ideal = 32 * ((n + 2 * 108 * 32 - 1) / (2 * 108 * 32));
                    const int wanted = static_cast<int>(std::min<long long>(std::max<long long>(ideal, 32), upper));
                    const bool fits = residentBlocks(dev.residency, regs, block) >= 1;
                    ASSERT_EQ(block % 32, 0) << "cc " << cc[0] << "." << cc[1] << " regs " << regs << " n " << n;
                    ASSERT_TRUE(fits) << "cc " << cc[0] << "." << cc[1] << " regs " << regs << " n " << n;
                    ASSERT_LE(block, wanted);
                    ASSERT_TRUE(block + 32 > wanted || residentBlocks(dev.residency, regs, block + 32) < 1)
                        << "cc " << cc[0] << "." << cc[1] << " regs " << regs << " n " << n << ": " << block + 32 << " also fits";
                }
    }
}

}  // namespace EntryPolicyRowsTest
}  // namespace eagle_tests
