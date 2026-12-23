// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/* The host schedules: the pure rule that picks one, the branch runner, and the
 * one-team-region-never-nested guarantee. CUDA-free; compiled by CXX in BOTH
 * build modes with EAGLE_CPU_ONLY forced on this one source. */
#include <gtest/gtest.h>

#include "eagle/exec/HostSchedule.h"
#include "eagle/exec/HostTable.h"
#include "eagle/exec/HostTeam.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace eagle_tests {
namespace HostScheduleTest {

using namespace eagle::exec;

namespace {

// One node: out[i] = in[i] * 2 + 1 over [base, base+count), serial.
struct Planes { const double* in; double* out; };

void step(void* const* params, std::int64_t base, std::int64_t count, std::int64_t)
{
    const auto* p = static_cast<const Planes*>(params[0]);
    for (std::int64_t i = base; i < base + count; ++i) p->out[i] = p->in[i] * 2.0 + 1.0;
}

std::atomic<int> g_deepest_level{ 0 };

void noteLevel(void* const*, std::int64_t, std::int64_t, std::int64_t)
{
#ifdef _OPENMP
    int seen = omp_get_level(), prev = g_deepest_level.load();
    while (seen > prev && !g_deepest_level.compare_exchange_weak(prev, seen)) {}
#endif
}

// `branches` independent chains of `depth` nodes ping-ponging between two planes.
struct Fork {
    std::vector<std::vector<double>> a, b;
    std::vector<Planes> ab, ba;
    Fork(int branches, int n) : a(branches), b(branches), ab(branches), ba(branches)
    {
        for (int k = 0; k < branches; ++k) {
            a[k].resize(n); b[k].assign(n, 0.0);
            for (int i = 0; i < n; ++i) a[k][i] = 0.001 * i + k;
            ab[k] = { a[k].data(), b[k].data() };
            ba[k] = { b[k].data(), a[k].data() };
        }
    }
    std::vector<HostBranch> branches(int depth, std::int64_t n) const
    {
        std::vector<HostBranch> out;
        for (std::size_t k = 0; k < a.size(); ++k) {
            HostBranch br;
            for (int d = 0; d < 2 * depth; ++d)
                br.push_back({ &step, { const_cast<Planes*>(d % 2 ? &ba[k] : &ab[k]) },
                               { Partition::whole(n) } });
            out.push_back(std::move(br));
        }
        return out;
    }
};

}  // namespace

TEST(HostScheduleTest, ResolveIsPinnedAtItsBoundaries)
{
    EXPECT_EQ(resolve(BRANCH_TASKS_MAX_SAMPLES, 2, 2, true), Schedule::BranchTasks);
    EXPECT_EQ(resolve(BRANCH_TASKS_MAX_SAMPLES + 1, 2, 2, true), Schedule::WorkShare);
    EXPECT_EQ(resolve(1024, 1, 8, true), Schedule::WorkShare);   // one branch
    EXPECT_EQ(resolve(1024, 2, 1, true), Schedule::WorkShare);   // one thread
    EXPECT_EQ(resolve(1024, 2, 2, false), Schedule::WorkShare);  // a non-native node
    EXPECT_EQ(resolve(1024, 8, 8, true), Schedule::BranchTasks);
}

TEST(HostScheduleTest, BranchesEqualASerialRunBitwise)
{
    const int n = 1000, depth = 4;
    Fork serial(6, n), tasked(6, n);
    for (const HostBranch& branch : serial.branches(depth, n))
        for (const HostBranchNode& node : branch)
            HostTeam::run_serial(node.entry, node.params.data(), node.parts[0]);
    runHostBranches(tasked.branches(depth, n));
    for (std::size_t k = 0; k < 6; ++k)
        EXPECT_EQ(serial.a[k], tasked.a[k]);
}

TEST(HostScheduleTest, EachBranchRunsItsNodesInOrder)
{
    Fork f(4, 64);
    runHostBranches(f.branches(1, 64));   // a -> b -> a: a' = 2*(2a+1)+1
    for (int k = 0; k < 4; ++k)
        for (int i = 0; i < 64; ++i)
            ASSERT_EQ(f.a[k][i], 2.0 * (2.0 * (0.001 * i + k) + 1.0) + 1.0);
}

TEST(HostScheduleTest, NoNestedRegionIsOpened)
{
    std::vector<HostBranch> branches(4, HostBranch{ { &noteLevel, {}, { Partition::whole(8) } } });
    g_deepest_level = 0;
    runHostBranches(branches);
    EXPECT_LE(g_deepest_level.load(), 1);

    // inside a caller's own parallel region everything runs in place
    g_deepest_level = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(2)
#endif
    {
        runHostBranches(branches);
        HostTeam::run(&noteLevel, static_cast<void* const*>(nullptr), Partition::whole(8));
    }
    EXPECT_LE(g_deepest_level.load(), 1);
}

TEST(HostScheduleTest, NullEntryIsRefused)
{
    std::vector<HostBranch> branches(2, HostBranch{ { nullptr, {}, { Partition::whole(4) } } });
    EXPECT_THROW(runHostBranches(branches), std::runtime_error);
}

// --- the host table: a graph's stages run from the caller's region ---

namespace {

// Two stages over Fork's planes: a -> b, then b -> a, several tiles wide.
HostTable makeTable(Fork& f, int n, const HostVersion& version)
{
    std::vector<std::vector<HostBranch>> stages;
    for (const HostBranch& branch : f.branches(1, n)) stages.push_back({ branch });
    return HostTable(std::move(stages), version);
}

HostVersion newVersion() { return std::make_shared<std::atomic<std::int64_t>>(0); }

}  // namespace

TEST(HostTableTest, EveryThreadOfTheCallersRegionRunsItOnceBitwise)
{
    const int n = 50000;   // many tiles
    Fork serial(1, n), shared(1, n);
    for (const HostBranch& branch : serial.branches(1, n))
        for (const HostBranchNode& node : branch)
            HostTeam::run_serial(node.entry, node.params.data(), node.parts[0]);
    HostVersion version = newVersion();
    HostTable table = makeTable(shared, n, version);
    int bad = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(4)
#endif
    {
        const int status = eagle_host_table_run(&table.head);
#ifdef _OPENMP
#pragma omp atomic
#endif
        bad += status;
    }
    EXPECT_EQ(bad, 0);
    EXPECT_EQ(serial.a[0], shared.a[0]);
    EXPECT_EQ(serial.b[0], shared.b[0]);
}

TEST(HostTableTest, OutsideAnyRegionItOpensItsOwn)
{
    const int n = 50000;
    Fork serial(1, n), alone(1, n);
    for (const HostBranch& branch : serial.branches(1, n))
        for (const HostBranchNode& node : branch)
            HostTeam::run_serial(node.entry, node.params.data(), node.parts[0]);
    HostVersion version = newVersion();
    HostTable table = makeTable(alone, n, version);
    EXPECT_EQ(eagle_host_table_run(&table.head), EAGLE_HOST_TABLE_OK);
    EXPECT_EQ(serial.a[0], alone.a[0]);
}

TEST(HostTableTest, AStaleTableIsRefusedAndRunsNothing)
{
    Fork f(1, 64);
    HostVersion version = newVersion();
    HostTable table = makeTable(f, 64, version);
    const std::vector<double> before = f.a[0];
    version->fetch_add(1);   // a bind or rebuild
    EXPECT_EQ(eagle_host_table_run(&table.head), EAGLE_HOST_TABLE_STALE);
    EXPECT_STRNE(eagle_host_table_message(EAGLE_HOST_TABLE_STALE), "ok");
    EXPECT_EQ(f.a[0], before);
}

// --- the host table over a sample range: the calling thread, no work-sharing
// construct ---

namespace {

// Two stages of two branches each over Fork's planes, so every sample passes
// four nodes in order.
HostTable makeForkTable(
    Fork& f, int n, const HostVersion& version, bool sampleLocal)
{
    std::vector<std::vector<HostBranch>> stages;
    for (int stage = 0; stage < 2; ++stage)
        stages.push_back(f.branches(1, n));
    return HostTable(std::move(stages), version, sampleLocal);
}

// The shared run of a Fork table, the oracle of the range runs.
void runShared(Fork& f, int n)
{
    HostVersion version = newVersion();
    HostTable table     = makeForkTable(f, n, version, true);
    ASSERT_EQ(eagle_host_table_run(&table.head), EAGLE_HOST_TABLE_OK);
}

} // namespace

TEST(HostTableRangeTest, TheWholeRangeEqualsTheSharedRunBitwise)
{
    const int n = 50000;
    Fork shared(2, n), ranged(2, n);
    runShared(shared, n);
    HostVersion version = newVersion();
    HostTable table     = makeForkTable(ranged, n, version, true);
    EXPECT_EQ(
        eagle_host_table_run_range(&table.head, 0, n), EAGLE_HOST_TABLE_OK);
    for (int k = 0; k < 2; ++k) {
        EXPECT_EQ(shared.a[k], ranged.a[k]);
        EXPECT_EQ(shared.b[k], ranged.b[k]);
    }
}

TEST(HostTableRangeTest, DisjointRangesRunAtOnceEqualTheSharedRunBitwise)
{
    const int n = 50000, threads = 4;
    const int tile = static_cast<int>(HostTeam::tile_size(0));
    Fork shared(2, n), ranged(2, n);
    runShared(shared, n);
    HostVersion version = newVersion();
    HostTable table     = makeForkTable(ranged, n, version, true);
    const int tiles     = (n + tile - 1) / tile;
    std::vector<int> status(threads, -1);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            const int first = t * tiles / threads * tile,
                      last  = std::min(n, (t + 1) * tiles / threads * tile);
            status[t]
                = eagle_host_table_run_range(&table.head, first, last - first);
        });
    for (std::thread& th : pool)
        th.join();
    for (int t = 0; t < threads; ++t)
        EXPECT_EQ(status[t], EAGLE_HOST_TABLE_OK);
    for (int k = 0; k < 2; ++k) {
        EXPECT_EQ(shared.a[k], ranged.a[k]);
        EXPECT_EQ(shared.b[k], ranged.b[k]);
    }
}

TEST(HostTableRangeTest, ARangeThatIsNotWholeTilesIsRefusedAndWritesNothing)
{
    const int n = 50000, tile = static_cast<int>(HostTeam::tile_size(0));
    Fork f(1, n);
    HostVersion version         = newVersion();
    HostTable table             = makeForkTable(f, n, version, true);
    const std::vector<double> a = f.a[0], b = f.b[0];
    EXPECT_EQ(eagle_host_table_run_range(&table.head, 1, tile),
        EAGLE_HOST_TABLE_BAD_RANGE); // base off a tile
    EXPECT_EQ(eagle_host_table_run_range(&table.head, 0, tile + 1),
        EAGLE_HOST_TABLE_BAD_RANGE); // end off a tile
    EXPECT_EQ(eagle_host_table_run_range(&table.head, 0, n + tile),
        EAGLE_HOST_TABLE_BAD_RANGE); // past the samples
    EXPECT_EQ(eagle_host_table_run_range(&table.head, -tile, tile),
        EAGLE_HOST_TABLE_BAD_RANGE);
    EXPECT_STRNE(eagle_host_table_message(EAGLE_HOST_TABLE_BAD_RANGE), "ok");
    EXPECT_EQ(f.a[0], a);
    EXPECT_EQ(f.b[0], b);
}

TEST(HostTableRangeTest, TheGranuleTheTableReportsIsWhatARangeAlignsTo)
{
    const int n = 5000;
    Fork f(1, n);
    HostVersion version     = newVersion();
    HostTable table         = makeForkTable(f, n, version, true);
    const long long granule = eagle_host_table_range_granule(&table.head);
    ASSERT_GT(granule, 0);
    EXPECT_EQ(eagle_host_table_run_range(&table.head, granule, granule),
        EAGLE_HOST_TABLE_OK);
    EXPECT_EQ(eagle_host_table_run_range(&table.head, granule + 1, granule),
        EAGLE_HOST_TABLE_BAD_RANGE);
}

// A small table cut into ranges below one tile, as a caller with a few hundred
// samples per thread would.
static void expectSplitEqualsSharedRun(
    int n, const std::vector<std::pair<int, int>>& cuts)
{
    Fork shared(2, n), ranged(2, n);
    runShared(shared, n);
    HostVersion version = newVersion();
    HostTable table     = makeForkTable(ranged, n, version, true);
    std::vector<std::thread> pool;
    std::vector<int> status(cuts.size(), -1);
    for (std::size_t t = 0; t < cuts.size(); ++t)
        pool.emplace_back([&, t] {
            status[t] = eagle_host_table_run_range(
                &table.head, cuts[t].first, cuts[t].second);
        });
    for (std::thread& th : pool)
        th.join();
    for (int code : status)
        EXPECT_EQ(code, EAGLE_HOST_TABLE_OK);
    for (int k = 0; k < 2; ++k) {
        EXPECT_EQ(shared.a[k], ranged.a[k]);
        EXPECT_EQ(shared.b[k], ranged.b[k]);
    }
}

TEST(HostTableRangeTest, FourRangesOf128SamplesEqualTheSharedRunBitwise)
{
    expectSplitEqualsSharedRun(
        512, { { 0, 128 }, { 128, 128 }, { 256, 128 }, { 384, 128 } });
}

TEST(HostTableRangeTest, AnOddSplitOnGranuleBoundariesEqualsTheSharedRunBitwise)
{
    expectSplitEqualsSharedRun(512, { { 0, 8 }, { 8, 248 }, { 256, 256 } });
}

TEST(HostTableRangeTest, ATableThatIsNotSampleLocalRefusesARangeAndStillRuns)
{
    const int n = 5000;
    Fork f(1, n), shared(1, n);
    runShared(shared, n);
    HostVersion version              = newVersion();
    HostTable table                  = makeForkTable(f, n, version, false);
    const std::vector<double> before = f.a[0];
    EXPECT_EQ(eagle_host_table_run_range(&table.head, 0, n),
        EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL);
    EXPECT_STRNE(
        eagle_host_table_message(EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL), "ok");
    EXPECT_EQ(f.a[0], before);
    EXPECT_EQ(eagle_host_table_run(&table.head), EAGLE_HOST_TABLE_OK);
    EXPECT_EQ(f.a[0], shared.a[0]);
}

TEST(HostTableRangeTest, AStaleTableRefusesARangeAndRunsNothing)
{
    Fork f(1, 64);
    HostVersion version              = newVersion();
    HostTable table                  = makeForkTable(f, 64, version, true);
    const std::vector<double> before = f.a[0];
    version->fetch_add(1);
    EXPECT_EQ(
        eagle_host_table_run_range(&table.head, 0, 64), EAGLE_HOST_TABLE_STALE);
    EXPECT_EQ(f.a[0], before);
}

}  // namespace HostScheduleTest
}  // namespace eagle_tests
