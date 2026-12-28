// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/* eagle's host pool and stage sizing: bitwise equality with a serial run at every
 * team size, the floor that keeps light stages in place, the thread budget, and the
 * safety rows (no nesting, concurrent callers, a forked child). Every row runs under
 * a deadline, so a hang fails the row instead of holding the cores. CUDA-free;
 * compiled by CXX in BOTH build modes with EAGLE_CPU_ONLY forced on this one source. */
#include <gtest/gtest.h>

#include "eagle/exec/HostPool.h"
#include "eagle/exec/HostSchedule.h"
#include "eagle/exec/HostTable.h"
#include "eagle/exec/HostTeam.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace eagle_tests {
namespace HostPoolTest {

using namespace eagle::exec;
using namespace eagle::exec::detail;

namespace {

// Runs @p body on a new thread made with @p stack bytes of stack, and joins it.
void onThreadOf(std::size_t stack, const std::function<void()>& body);

// Ends the process when a row outlives its deadline: a hang is a failure, never a stall.
class Deadline {
public:
    explicit Deadline(int seconds) : done_(std::make_shared<std::atomic<bool>>(false)) {
        std::thread([done = done_, seconds] {
            for (int i = 0; i < seconds * 20 && !done->load(); ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            if (!done->load()) {
                std::fprintf(stderr, "HostPoolTest: deadline of %d s passed (hang)\n", seconds);
                std::_Exit(124);
            }
        }).detach();
    }
    ~Deadline() { done_->store(true); }

private:
    std::shared_ptr<std::atomic<bool>> done_;
};

// One node: out[i] = f(in[i]) with `work` fma rounds per sample over [base, base+count).
struct Planes { const double* in; double* out; long work; };

void node(void* const* params, std::int64_t base, std::int64_t count, std::int64_t)
{
    const auto* p = static_cast<const Planes*>(params[0]);
    for (std::int64_t i = base; i < base + count; ++i) {
        double x = p->in[i];
        for (long k = 0; k < p->work; ++k) x = std::fma(x, 0.999999, 1e-7);
        p->out[i] = x * 2.0 + 1.0;
    }
}

// `branches` independent chains of `depth` node pairs ping-ponging between two planes.
struct Fork {
    std::vector<std::vector<double>> a, b;
    std::vector<Planes> ab, ba;
    Fork(int branches, std::int64_t n, long work) : a(branches), b(branches), ab(branches), ba(branches)
    {
        for (int k = 0; k < branches; ++k) {
            a[k].resize(n);
            b[k].resize(n);
            ab[k] = { a[k].data(), b[k].data(), work };
            ba[k] = { b[k].data(), a[k].data(), work };
        }
        reset();
    }
    void reset()   // in place: a built stage keeps pointing at these planes
    {
        for (std::size_t k = 0; k < a.size(); ++k)
            for (std::size_t i = 0; i < a[k].size(); ++i) {
                a[k][i] = 0.001 * static_cast<double>(i) + static_cast<double>(k);
                b[k][i] = 0.0;
            }
    }
    std::vector<HostBranch> branches(int depth) const
    {
        std::vector<HostBranch> out;
        for (std::size_t k = 0; k < a.size(); ++k) {
            HostBranch br;
            for (int d = 0; d < 2 * depth; ++d)
                br.push_back({ &node, { const_cast<Planes*>(d % 2 ? &ba[k] : &ab[k]) },
                               { Partition::whole(static_cast<std::int64_t>(a[k].size())) } });
            out.push_back(std::move(br));
        }
        return out;
    }
    void runSerial(int depth) const
    {
        for (const HostBranch& br : branches(depth))
            for (const HostBranchNode& nd : br) HostTeam::run_serial(nd.entry, nd.params.data(), nd.parts[0]);
    }
};

// Restores the process-wide thread setting when a row ends.
struct Threads {
    int saved = host_threads_setting().load();
    explicit Threads(int n) { host_threads_setting().store(n); }
    ~Threads() { host_threads_setting().store(saved); }
};

}  // namespace

TEST(HostPoolTest, EveryTeamEqualsASerialRunBitwise)
{
    Deadline deadline(120);
    for (const std::int64_t n : { std::int64_t{ 1 }, std::int64_t{ 1024 }, std::int64_t{ 10000 } })
        for (const int team : { 1, 2, host_default_threads() })
            for (const bool tasks : { true, false }) {
                Threads threads(team);
                Fork want(9, n, 200), got(9, n, 200);
                want.runSerial(2);
                HostStage stage(got.branches(2), tasks);
                for (int launch = 0; launch < 3; ++launch) {   // launches 1-2 in place, then sized
                    got.reset();
                    stage.run();
                }
                for (std::size_t k = 0; k < 9; ++k)
                    EXPECT_EQ(want.a[k], got.a[k]) << "n=" << n << " team=" << team << " tasks=" << tasks;
            }
}

/** @brief hostFor entered from inside a body of another hostFor, and from several threads at once, runs the entered
 *  loop in place as a team of one, so each element is written once and the bits equal a serial run for every team. */
TEST(HostPoolTest, ANestedOrConcurrentHostForRunsInPlaceWithTheSerialBits)
{
    Deadline deadline(120);
    constexpr std::int64_t kOuter = 24, kInner = 1000;
    std::vector<std::int64_t> want(kOuter * kInner);
    for (std::int64_t o = 0; o < kOuter; ++o)
        for (std::int64_t i = 0; i < kInner; ++i) want[o * kInner + i] = o * 31 + i * 7;
    for (const int team : { 1, 2, 7 }) {
        std::vector<std::int64_t> nested(want.size(), -1);
        hostFor(kOuter, team, [&](std::int64_t o) {
            hostFor(kInner, team, [&](std::int64_t i) { nested[o * kInner + i] = o * 31 + i * 7; });
        });
        EXPECT_EQ(nested, want) << "nested, team=" << team;
        std::vector<std::int64_t> concurrent(want.size(), -1);
        std::vector<std::thread> callers;
        for (std::int64_t o = 0; o < kOuter; ++o)
            callers.emplace_back([&, o] {
                hostFor(kInner, team, [&](std::int64_t i) { concurrent[o * kInner + i] = o * 31 + i * 7; });
            });
        for (std::thread& t : callers) t.join();
        EXPECT_EQ(concurrent, want) << "concurrent, team=" << team;
    }
}

/** @brief A team of one runs the loop on the caller without the pool: a floating-point block sum, its blocks fixed, gives
 *  the same bits at team 1 as through the pool at team 7. */
TEST(HostPoolTest, ATeamOfOneGivesThePoolBitsOfAFloatingPointBlockSum)
{
    Deadline deadline(120);
    constexpr std::int64_t kBlocks = 97, kBlock = 1000;
    std::vector<double> in(kBlocks * kBlock);
    for (std::size_t i = 0; i < in.size(); ++i) in[i] = 1.0 / (1.0 + double(i % 977)) - 0.37;
    const auto total = [&](int team) {
        std::vector<double> sums(kBlocks);
        hostFor(kBlocks, team, [&](std::int64_t b) {
            double acc = 0.0;
            for (std::int64_t i = b * kBlock; i < (b + 1) * kBlock; ++i) acc += in[i];
            sums[b] = acc;
        });
        double sum = 0.0;
        for (double s : sums) sum += s;
        return sum;
    };
    const double one = total(1), seven = total(7);
    EXPECT_EQ(std::memcmp(&one, &seven, sizeof one), 0) << one << " vs " << seven;
}

TEST(HostPoolTest, TheFloorKeepsLightStagesInPlace)
{
    // the caller runs stages in place here: on a thread of a stated stack
    onThreadOf(8 << 20, [&] {
        Deadline deadline(60);
        Threads threads(4);
        Fork light(9, 1, 0), heavy(9, 1, 20000), wide(1, 10000, 2000);
        HostStage lightStage(light.branches(1), true),
            heavyStage(heavy.branches(1), true),
            wideStage(wide.branches(1), false);
        for (HostStage* s : { &lightStage, &heavyStage, &wideStage }) {
            EXPECT_EQ(s->lanes(), 1); // launch 1 runs in place
            s->run();
            s->run();
            s->run();
        }
        EXPECT_EQ(lightStage.lanes(), 1);
        EXPECT_GT(heavyStage.lanes(), 1);
        EXPECT_GT(wideStage.lanes(),
            1); // a compute-heavy node is cut by its cost, not by bytes alone
        EXPECT_LE(heavyStage.lanes(), 4);
    });
}

namespace {
std::mutex g_threads_mu;
std::set<std::thread::id> g_threads;

// Notes the calling thread, then spins for `params[0]` microseconds (none when it is null).
void noteThread(void* const* params, std::int64_t, std::int64_t, std::int64_t)
{
    {
        std::lock_guard<std::mutex> lock(g_threads_mu);
        g_threads.insert(std::this_thread::get_id());
    }
    if (params == nullptr || params[0] == nullptr) return;
    const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
    while (std::chrono::steady_clock::now() < end) {}
}

// A stage of 16 tiles (`work_share`) or 16 branches (`branch_tasks`) of `noteThread`, spinning when @p heavy.
HostStage noteStage(bool tasks, bool heavy, void*& spin)
{
    std::vector<void*> params{ heavy ? &spin : nullptr };
    std::vector<HostBranch> branches;
    if (tasks)
        for (int k = 0; k < 16; ++k) branches.push_back(HostBranch{ { &noteThread, params, { Partition::whole(1) } } });
    else
        branches.push_back(HostBranch{ { &noteThread, params, { Partition::whole(16 * 256) } } });
    return HostStage(std::move(branches), tasks);
}

std::size_t threadsOfLaunch(HostStage& stage)
{
    g_threads.clear();
    stage.run();
    return g_threads.size();
}
}  // namespace

TEST(HostPoolTest, AHeavyStageIsSharedFromItsFirstLaunch)
{
    // the caller runs stages in place here: on a thread of a stated stack
    onThreadOf(8 << 20, [&] {
        Deadline deadline(60);
        Threads threads(4);
        void* spin = &spin;
        for (const bool tasks : { false, true }) {
            HostStage stage = noteStage(tasks, true, spin);
            EXPECT_GT(threadsOfLaunch(stage), 1u)
                << "tasks=" << tasks << " launch 1";
            EXPECT_GT(threadsOfLaunch(stage), 1u)
                << "tasks=" << tasks << " launch 2";
            EXPECT_GT(stage.lanes(), 1) << "tasks=" << tasks;
        }
    });
}

TEST(HostPoolTest, ACheapStageNeverLeavesTheCaller)
{
    // the caller runs stages in place here: on a thread of a stated stack
    onThreadOf(8 << 20, [&] {
        Deadline deadline(60);
        Threads threads(4);
        void* spin = nullptr;
        for (const bool tasks : { false, true }) {
            HostStage stage = noteStage(tasks, false, spin);
            for (int launch = 1; launch <= 4; ++launch)
                EXPECT_EQ(threadsOfLaunch(stage), 1u)
                    << "tasks=" << tasks << " launch " << launch;
            EXPECT_EQ(stage.lanes(), 1);
        }
    });
}

namespace {
std::atomic<std::int64_t> g_smallest_call{ 0 };

// A heavy node that notes the smallest range it was handed.
void noteRange(void* const* params, std::int64_t base, std::int64_t count, std::int64_t)
{
    auto* out = static_cast<double*>(params[0]);
    for (std::int64_t i = base; i < base + count; ++i) {
        double x = 1.0;
        for (int k = 0; k < 2000; ++k) x = std::fma(x, 0.999999, 1e-7);   // ~1 us a sample: the stage sizes past
        out[i] = x;                                                         // the 256-sample tile cap
    }
    std::int64_t seen = g_smallest_call.load();
    while (count < seen && !g_smallest_call.compare_exchange_weak(seen, count)) {}
}
}  // namespace

TEST(HostPoolTest, AHeavyNodeIsCutIntoTilesNotPackets)
{
    // the caller runs stages in place here: on a thread of a stated stack
    onThreadOf(8 << 20, [&] {
        Deadline deadline(60);
        Threads threads(4);
        const std::int64_t n = 1 << 14;
        std::vector<double> out(n);
        HostStage stage({ HostBranch{ { &noteRange, { out.data() },
                            { Partition::whole(n) } } } },
            false);
        stage.run(); // launch 1: in place, cold
        stage.run(); // launch 2: in place, measured
        ASSERT_GT(stage.lanes(), 1);
        g_smallest_call.store(n);
        stage.run();
        // sized for a lane per packet, the tiles would be one packet (8
        // samples) each
        EXPECT_GE(g_smallest_call.load(),
            std::min<std::int64_t>(256, n / physical_cores()));
    });
}

namespace {
std::atomic<int> g_calls{ 0 };

// Its first call (the cold one) takes 200 us; later calls return at once.
void slowFirst(void* const*, std::int64_t, std::int64_t, std::int64_t)
{
    if (g_calls.fetch_add(1) == 0) std::this_thread::sleep_for(std::chrono::microseconds(200));
}
}  // namespace

TEST(HostPoolTest, ASlowFirstCallDoesNotSetTheTeam)
{
    Deadline deadline(60);
    Threads threads(4);
    g_calls.store(0);
    std::vector<HostBranch> branches;
    for (int k = 0; k < 9; ++k) branches.push_back(HostBranch{ { &slowFirst, {}, { Partition::whole(1) } } });
    HostStage stage(std::move(branches), true);
    for (int launch = 0; launch < 3; ++launch) stage.run();
    EXPECT_EQ(stage.lanes(), 1);   // launch 2 measured the steady cost, not the cold one
}

namespace {
// A steady entry: nine of them make a ~120 us stage.
void worthAWake(void* const*, std::int64_t, std::int64_t, std::int64_t)
{
    const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(13);
    while (std::chrono::steady_clock::now() < end) {}
}
}  // namespace

TEST(HostPoolTest, AStageWorthAWakeTakesItsWholeBudget)
{
    // the caller runs stages in place here: on a thread of a stated stack
    onThreadOf(8 << 20, [&] {
        Deadline deadline(60);
        Threads threads(4);
        std::vector<HostBranch> branches;
        for (int k = 0; k < 9; ++k)
            branches.push_back(
                HostBranch{ { &worthAWake, { }, { Partition::whole(1) } } });
        HostStage stage(std::move(branches), true);
        for (int launch = 0; launch < 3; ++launch)
            stage.run();
        EXPECT_EQ(stage.lanes(),
            host_max_threads()); // 120 us is past 2 * HOST_FLOOR_US: not the 3
                                 // that us / floor gives
    });
}

namespace {
#if defined(__linux__)
using Mask = cpu_set_t;
void readMask(Mask& mask) { sched_getaffinity(0, sizeof(mask), &mask); }
#else
struct Mask {};   // this system has no thread affinity masks: only which threads ran is recorded
void readMask(Mask&) {}
#endif

std::mutex g_masks_mu;
std::map<std::thread::id, Mask> g_masks;
std::atomic<int> g_started{ 0 };

// Notes this thread's affinity, and holds the lane until every lane of the job has started (or a second passes),
// so each lane runs on a thread of its own.
void noteMask(const void* ctx, std::uint32_t)
{
    Mask mask;
    readMask(mask);
    {
        std::lock_guard<std::mutex> lock(g_masks_mu);
        g_masks[std::this_thread::get_id()] = mask;
    }
    const int all = *static_cast<const int*>(ctx);
    g_started.fetch_add(1);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (g_started.load() < all && std::chrono::steady_clock::now() < end) {}
}

// The affinity masks of the workers (not the caller) that ran a job of @p lanes lanes on a team of @p lanes.
std::map<std::thread::id, Mask> workerMasks(int lanes)
{
    g_masks.clear();
    g_started.store(0);
    HostPool::Job job;
    job.lanes = static_cast<std::uint32_t>(lanes);
    job.run = &noteMask;
    job.ctx = &lanes;
    HostPool::instance().run(job, lanes);
    auto masks = g_masks;
    masks.erase(std::this_thread::get_id());
    return masks;
}
}  // namespace

TEST(HostPoolTest, EachWorkerHasOnePhysicalCoreToItself)
{
#if defined(__linux__)
    Deadline deadline(60);
    const int cores = physical_cores();
    if (cores < 3) GTEST_SKIP() << "needs three physical cores";
    const std::vector<CoreMask> sets = core_masks();
    ASSERT_EQ(static_cast<int>(sets.size()), cores);
    cpu_set_t whole;
    sched_getaffinity(0, sizeof(whole), &whole);
    auto masks = workerMasks(cores);
    // workers past the cores (made by other tests) keep the whole mask: the pinned ones are what this checks
    for (auto it = masks.begin(); it != masks.end();)
        it = CPU_EQUAL(&whole, &it->second) ? masks.erase(it) : std::next(it);
    ASSERT_GE(masks.size(), 2u);
    for (auto a = masks.begin(); a != masks.end(); ++a) {
        const bool isCore = std::any_of(sets.begin(), sets.end(), [&](const CoreMask& s) { return CPU_EQUAL(&s.cpus, &a->second); });
        EXPECT_TRUE(isCore) << "a worker's mask is not one core's sibling set";
        for (auto b = std::next(a); b != masks.end(); ++b) {
            cpu_set_t both;
            CPU_AND(&both, &a->second, &b->second);
            EXPECT_EQ(CPU_COUNT(&both), 0) << "two workers share a physical core";
        }
    }
#else
    GTEST_SKIP() << "this system has no thread affinity masks";
#endif
}

TEST(HostPoolTest, AWorkerBeyondTheCoresKeepsTheWholeMask)
{
#if defined(__linux__)
    Deadline deadline(60);
    const int cores = physical_cores();
    if (cores < 3) GTEST_SKIP() << "needs three physical cores";
    cpu_set_t whole;
    sched_getaffinity(0, sizeof(whole), &whole);
    const auto masks = workerMasks(cores + 1);
    const bool any = std::any_of(masks.begin(), masks.end(), [&](const auto& m) { return CPU_EQUAL(&whole, &m.second); });
    EXPECT_TRUE(any) << "no worker ran with the whole mask";
#else
    GTEST_SKIP() << "this system has no thread affinity masks";
#endif
}

TEST(HostPoolTest, ALaunchWakesOnlyTheWorkersOfItsTeam)
{
    Deadline deadline(60);
    constexpr int big = 6, small = 3;   // workers 0..1 are the small team's; 2..4 must sleep through its launches
    HostPool& pool = HostPool::instance();
    workerMasks(big);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));   // every worker asleep
    std::uint64_t before[big];
    for (int k = small - 1; k < big - 1; ++k) before[k] = pool.wakeups(k);
    for (int i = 0; i < 20; ++i) {
        workerMasks(small);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    for (int k = small - 1; k < big - 1; ++k)
        EXPECT_EQ(pool.wakeups(k), before[k]) << "worker " << k << " was woken by a team of " << small;
}

TEST(HostPoolTest, AfterABiggerTeamASmallerOneStillHasACorePerWorker)
{
#if defined(__linux__)
    Deadline deadline(60);
    const int cores = physical_cores();
    if (cores < 3) GTEST_SKIP() << "needs three physical cores";
    const std::vector<CoreMask> sets = core_masks();
    workerMasks(2 * cores);   // the pool now holds more workers than the cores
    const auto masks = workerMasks(cores);
    ASSERT_GE(masks.size(), 2u);
    for (auto a = masks.begin(); a != masks.end(); ++a) {
        const bool isCore = std::any_of(sets.begin(), sets.end(), [&](const CoreMask& s) { return CPU_EQUAL(&s.cpus, &a->second); });
        EXPECT_TRUE(isCore) << "a worker of the smaller team is not on one core's sibling set";
        for (auto b = std::next(a); b != masks.end(); ++b) {
            cpu_set_t both;
            CPU_AND(&both, &a->second, &b->second);
            EXPECT_EQ(CPU_COUNT(&both), 0) << "two workers share a physical core";
        }
    }
#else
    GTEST_SKIP() << "this system has no thread affinity masks";
#endif
}

TEST(HostPoolTest, TheBudgetFollowsTheSettingTheEnvironmentAndTheCores)
{
    EXPECT_EQ(detail::cgroup_cpu_cap("max 100000"), 0);
    EXPECT_EQ(detail::cgroup_cpu_cap("250000 100000"), 3);
    EXPECT_EQ(detail::cgroup_cpu_cap("100000 100000"), 1);
    EXPECT_EQ(detail::cgroup_cpu_cap(""), 0);
    EXPECT_GE(physical_cores(), 1);
    EXPECT_LE(physical_cores(), static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
    EXPECT_LE(host_default_threads(), physical_cores());
    EXPECT_EQ(detail::omp_num_threads_value("3,2"), 3);
    EXPECT_EQ(detail::omp_num_threads_value("zero"), 0);
    EXPECT_EQ(detail::omp_num_threads_value(nullptr), 0);
    const int first = detail::omp_num_threads_env();
    const char* saved = std::getenv("OMP_NUM_THREADS");
    const std::string keep = saved ? saved : "";
    ::setenv("OMP_NUM_THREADS", std::to_string(first + 3).c_str(), 1);
    EXPECT_EQ(detail::omp_num_threads_env(), first);    // read once: a later change is not seen
    if (saved) ::setenv("OMP_NUM_THREADS", keep.c_str(), 1); else ::unsetenv("OMP_NUM_THREADS");
    Threads threads(2);
    EXPECT_EQ(host_max_threads(), 2);
}

namespace {
std::atomic<int> g_inner_runs{ 0 };

// A lane that launches a whole stage itself: from a worker and from the launching thread. A launch
// from inside a lane runs in place, so planes per thread keep the lanes race-free.
void launchInside(void* const*, std::int64_t, std::int64_t, std::int64_t)
{
    thread_local Fork planes(1, 64, 0);
    HostStage inner(planes.branches(1), true);
    inner.run();
    runHostBranches(planes.branches(1));
    g_inner_runs.fetch_add(1);
}

std::mutex g_noted_mu;
// A number each thread noted while running its lane.
std::map<std::thread::id, std::size_t> g_noted;
std::atomic<int> g_arrived{ 0 };

// The stack size of the calling thread, as the system reports it.
std::size_t ownStackBytes()
{
#if defined(__APPLE__)
    return pthread_get_stacksize_np(pthread_self());
#else
    std::size_t bytes = 0;
    pthread_attr_t attr;
    if (pthread_getattr_np(pthread_self(), &attr) == 0) {
        pthread_attr_getstacksize(&attr, &bytes);
        pthread_attr_destroy(&attr);
    }
    return bytes;
#endif
}

// Notes @p value for this thread, then holds the lane until the whole team
// arrived: a thread that holds its lane takes no other, so every thread of the
// team runs exactly one lane.
void noteAndAwaitTeam(const void* ctx, std::size_t value)
{
    {
        std::lock_guard<std::mutex> lock(g_noted_mu);
        g_noted[std::this_thread::get_id()] = value;
    }
    const int team = *static_cast<const int*>(ctx);
    g_arrived.fetch_add(1);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (g_arrived.load() < team && std::chrono::steady_clock::now() < end) {
    }
}

void noteStack(const void* ctx, std::uint32_t)
{
    noteAndAwaitTeam(ctx, ownStackBytes());
}

// Writes a 1 MiB local array from its last byte to its first, so on a smaller
// stack the first write past it lands on the guard page and the process takes a
// signal.
void touchMebibyte(const void* ctx, std::uint32_t)
{
    volatile unsigned char local[std::size_t{ 1 } << 20];
    for (std::size_t i = sizeof local; i-- > 0;)
        local[i] = static_cast<unsigned char>(i);
    noteAndAwaitTeam(ctx, sizeof local);
}

// What each worker (not the caller) noted while running one lane of a job of @p
// team lanes on a team of @p team.
std::map<std::thread::id, std::size_t> perWorker(
    void (*body)(const void*, std::uint32_t), int team)
{
    g_noted.clear();
    g_arrived.store(0);
    HostPool::Job job;
    job.lanes = static_cast<std::uint32_t>(team);
    job.run   = body;
    job.ctx   = &team;
    HostPool::instance().run(job, team);
    auto noted = g_noted;
    noted.erase(std::this_thread::get_id());
    return noted;
}
}  // namespace

TEST(HostPoolTest, EveryWorkerHasTheStatedStack)
{
    Deadline deadline(60);
    constexpr int team = 8;
    const auto stacks  = perWorker(&noteStack, team);
    ASSERT_EQ(stacks.size(), static_cast<std::size_t>(team - 1));
    for (const auto& [worker, bytes] : stacks)
        EXPECT_GE(bytes, kHostWorkerStackBytes)
            << "a worker's stack holds " << bytes << " bytes";
}

TEST(HostPoolTest, EveryWorkerRunsABodyWithAMebibyteLocalArray)
{
    Deadline deadline(60);
    onThreadOf(8 << 20,
        [] { // the caller runs a lane too: on a thread of a stated stack
            constexpr int team = 8;
            const auto touched = perWorker(&touchMebibyte, team);
            ASSERT_EQ(touched.size(), static_cast<std::size_t>(team - 1));
            for (const auto& [worker, bytes] : touched)
                EXPECT_EQ(bytes, std::size_t{ 1 } << 20);
        });
}

namespace {
std::mutex g_ran_mu;
std::set<std::thread::id>
    g_ran; // the threads that ran a tile of the last launch

// One sample: `work` fma rounds from its own index, so every thread computes
// the same bits.
struct Spin {
    double* out;
    long work;
};

void spinTiles(
    void* const* params, std::int64_t base, std::int64_t count, std::int64_t)
{
    const auto* s = static_cast<const Spin*>(params[0]);
    for (std::int64_t i = base; i < base + count; ++i) {
        double x = 0.001 * static_cast<double>(i);
        for (long k = 0; k < s->work; ++k)
            x = std::fma(x, 0.999999, 1e-7);
        s->out[i] = x;
    }
    std::lock_guard<std::mutex> lock(g_ran_mu);
    g_ran.insert(std::this_thread::get_id());
}

// Runs @p body on a new thread made with @p stack bytes of stack, and joins it.
void onThreadOf(std::size_t stack, const std::function<void()>& body)
{
    pthread_attr_t attr;
    ASSERT_EQ(pthread_attr_init(&attr), 0);
    ASSERT_EQ(pthread_attr_setstacksize(&attr, stack), 0);
    pthread_t thread;
    const int made = pthread_create(
        &thread, &attr,
        [](void* arg) -> void* {
            (*static_cast<const std::function<void()>*>(arg))();
            return nullptr;
        },
        const_cast<std::function<void()>*>(&body));
    pthread_attr_destroy(&attr);
    ASSERT_EQ(made, 0);
    pthread_join(thread, nullptr);
}

// One launch of every kind a caller can make, each as `serial` (one call) or a
// team of `threads`.
struct Path {
    const char* name;
    std::int64_t tiles;
    int threads;
    long work;
    bool serial;
};

// Runs @p path from the calling thread; the threads that ran its tiles, and
// whether its values equal one serial call.
std::set<std::thread::id> runPath(const Path& path, bool& sameValues)
{
    const std::int64_t n = std::max<std::int64_t>(
        1, path.tiles * static_cast<std::int64_t>(HostTeam::tile_size()) - 3);
    std::vector<double> got(n, -1.0), want(n, -2.0);
    Spin spin{ got.data(), path.work }, reference{ want.data(), path.work };
    void* args[1]          = { &spin };
    void* referenceArgs[1] = { &reference };
    {
        std::lock_guard<std::mutex> lock(g_ran_mu);
        g_ran.clear();
    }
    if (path.serial)
        HostTeam::run_serial(&spinTiles, args, Partition::whole(n));
    else
        HostTeam::run_team(&spinTiles, args, Partition::whole(n), path.threads);
    std::set<std::thread::id> ran;
    {
        std::lock_guard<std::mutex> lock(g_ran_mu);
        ran = g_ran;
    }
    spinTiles(referenceArgs, 0, n, n);
    sameValues = got == want;
    return ran;
}

const Path kPaths[] = {
    { "one tile", 1, 4, 0, false },
    { "a team of one", 64, 1, 0, false },
    { "the cost probe and cheap work", 4, 4, 0, false },
    { "the cost probe and the pool's drain", 64, 4, 4000, false },
    { "a serial launch", 3, 1, 0, true },
};
} // namespace

TEST(HostPoolTest, AThreadShortOfStackRunsNoTileItselfOnEveryPath)
{
    Deadline deadline(120);
    onThreadOf(512 * 1024, [] {
        EXPECT_LT(detail::stack_left(), kHostCallerStackBytes);
        for (const Path& path : kPaths) {
            bool same                           = false;
            const std::set<std::thread::id> ran = runPath(path, same);
            EXPECT_EQ(ran.count(std::this_thread::get_id()), 0u)
                << path.name << ": the short caller ran a tile";
            EXPECT_FALSE(ran.empty()) << path.name << ": no thread ran a tile";
            EXPECT_TRUE(same)
                << path.name << ": the values differ from one serial call";
        }
    });
}

TEST(HostPoolTest, AThreadOfFourOrEightMebibytesStillRunsTiles)
{
    Deadline deadline(60);
    const Path alone{ "a team of one", 64, 1, 0, false };
    for (const std::size_t stack :
        { std::size_t{ 4 } << 20, std::size_t{ 8 } << 20 })
        onThreadOf(stack, [&] {
            bool same = false;
            EXPECT_EQ(runPath(alone, same),
                std::set<std::thread::id>{ std::this_thread::get_id() })
                << "a thread of " << stack << " bytes handed its tiles over";
            EXPECT_TRUE(same);
        });
}

namespace {
std::atomic<std::size_t> g_left_on_signal{ 1 };
void noteStackLeft(int)
{
    g_left_on_signal.store(detail::stack_left());
}
} // namespace

TEST(HostPoolTest, AFrameOutsideTheReportedStackCountsAsShort)
{
    onThreadOf(8 << 20, [] {
        EXPECT_GE(detail::stack_left(),
            kHostCallerStackBytes); // this thread; its bounds are now read
        std::vector<char> alternate(1 << 16);
        stack_t ss{ }, old{ };
        ss.ss_sp   = alternate.data();
        ss.ss_size = alternate.size();
        ASSERT_EQ(sigaltstack(&ss, &old), 0);
        struct sigaction on{ }, before{ };
        on.sa_handler = &noteStackLeft;
        on.sa_flags   = SA_ONSTACK;
        ASSERT_EQ(sigaction(SIGUSR1, &on, &before), 0);
        raise(SIGUSR1);
        sigaction(SIGUSR1, &before, nullptr);
        sigaltstack(&old, nullptr);
        EXPECT_EQ(g_left_on_signal.load(), 0u)
            << "a handler on an alternate signal stack is short";
    });
}

namespace {
// Reads the stack left on the calling thread, then writes the lowest byte that
// reading claims: a reading that counted the guard, or bounds that were not
// this thread's, would put that byte past the stack and the process takes a
// signal.
void* writeLowestClaimedByte(void* arg)
{
    const std::size_t left = detail::stack_left();
    auto* frame
        = static_cast<volatile unsigned char*>(__builtin_frame_address(0));
    if (left > 0)
        frame[-static_cast<std::ptrdiff_t>(left)] = 1;
    *static_cast<std::size_t*>(arg) = left;
    return nullptr;
}
} // namespace

TEST(HostPoolTest, TheStackLeftIsMemoryTheThreadCanWrite)
{
    // The system may give a thread a larger stack than asked (glibc reuses a
    // cached stack up to four times the size), so the reading is bounded below
    // by the request and checked above by writing the memory it claims, never
    // by the request.
    constexpr std::size_t stack = 1 << 20, guard = 256 << 10;
    std::size_t left = 0;
    pthread_attr_t attr;
    ASSERT_EQ(pthread_attr_init(&attr), 0);
    ASSERT_EQ(pthread_attr_setstacksize(&attr, stack), 0);
    ASSERT_EQ(pthread_attr_setguardsize(&attr, guard), 0);
    pthread_t thread;
    ASSERT_EQ(
        pthread_create(&thread, &attr, &writeLowestClaimedByte, &left), 0);
    pthread_attr_destroy(&attr);
    pthread_join(thread, nullptr);
    EXPECT_GE(left, stack - 2 * guard - (64 << 10))
        << "the reading is short of the stack the thread was made with";
}

namespace {
// The schedule and table runs of one branch of one node: `spinTiles` over @p n
// samples into @p spin.
std::vector<HostBranch> spinBranches(Spin& spin, std::int64_t n)
{
    return { HostBranch{
        HostBranchNode{ &spinTiles, { &spin }, { Partition::whole(n) } } } };
}

// Runs @p run, which writes through spinTiles into @p got, and says whether a
// thread other than the caller ran it with the values of one serial call.
void expectHandedOver(const char* what, const std::function<void()>& run,
    const std::vector<double>& got, long work)
{
    {
        std::lock_guard<std::mutex> lock(g_ran_mu);
        g_ran.clear();
    }
    run();
    std::set<std::thread::id> ran;
    {
        std::lock_guard<std::mutex> lock(g_ran_mu);
        ran = g_ran;
    }
    std::vector<double> want(got.size());
    Spin reference{ want.data(), work };
    void* args[1] = { &reference };
    spinTiles(args, 0, static_cast<std::int64_t>(want.size()), 0);
    EXPECT_EQ(ran.count(std::this_thread::get_id()), 0u)
        << what << ": the short caller ran a body";
    EXPECT_FALSE(ran.empty()) << what << ": no thread ran a body";
    EXPECT_EQ(got, want) << what << ": the values differ from one serial call";
}
} // namespace

TEST(HostPoolTest, AShortCallerHandsEveryScheduleAndTableRunToTheWorkers)
{
    Deadline deadline(120);
    onThreadOf(512 * 1024, [] {
        const std::int64_t n
            = 40 * static_cast<std::int64_t>(HostTeam::tile_size());
        std::vector<double> got(n);
        Spin spin{ got.data(), 200 };
        const std::vector<HostBranch> branches = spinBranches(spin, n);
        expectHandedOver(
            "runHostBranches", [&] { runHostBranches(branches); }, got,
            spin.work);
        expectHandedOver(
            "runHostStage", [&] { runHostStage(branches); }, got, spin.work);
        HostStage stage(branches, false);
        for (int launch = 0; launch < 3; ++launch) // cold, measured, then sized
            expectHandedOver(
                "a HostStage launch", [&] { stage.run(); }, got, spin.work);
        expectHandedOver(
            "a table run outside a region",
            [&] { runHostStageShared(branches); }, got, spin.work);
        expectHandedOver(
            "a table range", [&] { runHostStageRange(branches, 0, n); }, got,
            spin.work);
    });
}

#ifdef _OPENMP
TEST(HostPoolTest, InsideARegionAShortCallerOfATableIsRefusedByName)
{
    Deadline deadline(60);
    onThreadOf(512 * 1024, [] {
        std::vector<double> got(64, -1.0);
        Spin spin{ got.data(), 0 };
        const std::vector<HostBranch> branches = spinBranches(spin, 64);
        std::string refusal;
        {
            std::lock_guard<std::mutex> lock(g_ran_mu);
            g_ran.clear();
        }
#pragma omp parallel num_threads(1)
        {
            try {
                runHostStageShared(branches);
            } catch (const HostStackShort& e) {
                refusal = e.what();
            }
        }
        EXPECT_NE(refusal.find("bytes of stack left, under the 3145728 a host "
                               "body needs, and it is inside a "
                               "parallel region"),
            std::string::npos)
            << refusal;
        EXPECT_NE(refusal.find("OMP_STACKSIZE"), std::string::npos) << refusal;
        EXPECT_TRUE(g_ran.empty()) << "a refused table run ran a body";
    });
}
#endif

namespace {
std::atomic<bool> g_free_the_pool{ false };
std::atomic<int> g_holding{ 0 };
void holdThePool(const void*, std::uint32_t)
{
    g_holding.fetch_add(1);
    while (!g_free_the_pool.load())
        std::this_thread::yield();
}
} // namespace

TEST(HostPoolTest, AShortCallerWaitingForABusyPoolSleepsUntilItIsFree)
{
    Deadline deadline(60);
    HostPool& pool = HostPool::instance();
    g_free_the_pool.store(false);
    g_holding.store(0);
    const HostPool::Job hold{ 2, nullptr, &holdThePool, nullptr };
    std::thread holder([&] { pool.run(hold, 2); });
    while (g_holding.load() == 0)
        std::this_thread::yield(); // the pool is busy with the holder's launch
    std::vector<double> got(64, -1.0);
    std::thread waiter([&] {
        onThreadOf(512 * 1024, [&] {
            Spin spin{ got.data(), 0 };
            void* args[1] = { &spin };
            HostTeam::run_serial(&spinTiles, args, Partition::whole(64));
        });
    });
    // The short caller spins the pool's own bound, then sleeps: a million
    // yields of this thread are far past that bound, so one that still spins
    // fails here.
    constexpr long kYields = 1000000;
    long yields            = 0;
    for (; pool.sleeping_takers() == 0 && yields < kYields; ++yields)
        std::this_thread::yield();
    EXPECT_EQ(pool.sleeping_takers(), 1)
        << "the short caller did not sleep within " << kYields
        << " yields: it spins";
    EXPECT_EQ(got[1], -1.0) << "the short caller ran while the pool was busy";
    g_free_the_pool.store(true);
    holder.join();
    waiter.join();
    EXPECT_EQ(pool.sleeping_takers(), 0);
    EXPECT_NE(got[1], -1.0)
        << "the short caller's launch did not run once the pool was free";
}

TEST(HostPoolTest, AFailedAllocationInALaunchLeavesThePoolUsable)
{
    const int status = std::system(
        (std::string("\"") + HOST_POOL_ALLOC_PROBE + "\"").c_str());
    EXPECT_EQ(
        WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status), 0)
        << "2: a later launch did not get its team, 3: no launch failed, 4: a "
           "short caller's hand-over failed, 5: a failed launch left a slot "
           "without its worker";
}

namespace {
// Starts sleeping threads until the system refuses one; true when it did
// (within a bound).
bool exhaustThreads()
{
#if defined(__linux__)
    const rlimit none{ 0, 0 };
    setrlimit(RLIMIT_NPROC,
        &none); // counts threads here; ignored for a privileged user
#endif
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, PTHREAD_STACK_MIN);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    bool refused = false;
    for (int i = 0; i < 100000 && !refused; ++i) {
        pthread_t thread;
        refused = pthread_create(
                      &thread, &attr,
                      [](void*) -> void* {
                          pause();
                          return nullptr;
                      },
                      nullptr)
            != 0;
    }
    pthread_attr_destroy(&attr);
    return refused;
}

// Exit status of a forked child running @p body: 77 when the child could not
// exhaust its threads, 5 when the body threw.
int inChild(int (*body)())
{
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        int code = 5;
        try {
            code = body();
        } catch (...) {
        }
        std::_Exit(code);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
} // namespace

TEST(HostPoolTest, AFailedThreadStartRunsWithTheWorkersMade)
{
    Deadline deadline(120);
    const int status = inChild([] {
        bool same = false;
        runPath({ "two workers", 64, 3, 4000, false },
            same); // the fresh pool starts two workers
        if (!same)
            return 1;
        if (!exhaustThreads())
            return 77;
        const auto ran
            = runPath({ "a team of eight", 64, 8, 4000, false }, same);
        return same && ran.size() <= 3 ? 0 : 2;
    });
    if (status == 77)
        GTEST_SKIP() << "the system did not refuse a thread";
    EXPECT_EQ(status, 0) << "1: the first launch's values, 2: the launch after "
                            "the refusal, 5: it threw";
}

TEST(HostPoolTest, AShortCallerWithNoWorkerGetsTheErrorByName)
{
    Deadline deadline(120);
    const int status = inChild([] {
        // the short thread is made before the threads run out, and launches
        // after
        static int code = 3;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 512 * 1024);
        static std::atomic<int> go{ 0 };
        pthread_t shortThread;
        if (pthread_create(
                &shortThread, &attr,
                [](void*) -> void* {
                    while (go.load() == 0)
                        std::this_thread::yield();
                    try {
                        bool same = false;
                        runPath({ "one tile", 1, 4, 0, false }, same);
                        code = 1;
                    } catch (const std::runtime_error& e) {
                        code = std::strstr(e.what(),
                                   "bytes of stack left, under the 3145728 a "
                                   "host body needs, and no host worker could "
                                   "be started")
                            ? 0
                            : 2;
                    }
                    return nullptr;
                },
                nullptr)
            != 0)
            return 4;
        pthread_attr_destroy(&attr);
        if (!exhaustThreads())
            return 77;
        go.store(1);
        pthread_join(shortThread, nullptr);
        return code;
    });
    if (status == 77)
        GTEST_SKIP() << "the system did not refuse a thread";
    EXPECT_EQ(status, 0) << "1: it ran with no worker, 2: the error named "
                            "something else, 5: it threw";
}

TEST(HostPoolTest, ALaunchFromInsideALaneRunsInPlace)
{
    Deadline deadline(60);
    Threads threads(4);
    g_inner_runs.store(0);
    std::vector<HostBranch> outer(9, HostBranch{ { &launchInside, {}, { Partition::whole(1) } } });
    for (int i = 0; i < 1000; ++i) runHostBranches(outer);
    EXPECT_EQ(g_inner_runs.load(), 9000);
#ifdef _OPENMP
    Fork want(4, 512, 50), got(4, 512, 50);
    want.runSerial(1);
#pragma omp parallel num_threads(2)
    {
#pragma omp masked   // the main thread: its write and the check below are ordered without the runtime's barrier
        runHostBranches(got.branches(1));   // inside a caller's region: no second team is opened
    }
    for (std::size_t k = 0; k < 4; ++k) EXPECT_EQ(want.a[k], got.a[k]);
#endif
}

TEST(HostPoolTest, ConcurrentCallersEqualASerialRunBitwise)
{
    Deadline deadline(300);
    Threads threads(host_default_threads());
    constexpr int callers = 4, launches = 10000;
    for (const std::int64_t n : { std::int64_t{ 1 }, std::int64_t{ 10000 } })
        for (const bool tasks : { true, false }) {
            const int reps = launches;
            std::vector<Fork> want, got;
            for (int t = 0; t < callers; ++t) {
                want.emplace_back(tasks ? 4 : 1, n, 0);
                got.emplace_back(tasks ? 4 : 1, n, 0);
                for (int r = 0; r < reps; ++r) want.back().runSerial(1);
            }
            std::vector<std::thread> pool;
            for (int t = 0; t < callers; ++t)
                pool.emplace_back([&, t] {
                    const auto branches = got[t].branches(1);
                    for (int r = 0; r < reps; ++r)
                        tasks ? runHostBranches(branches) : runHostStage(branches);
                });
            for (std::thread& th : pool) th.join();
            for (int t = 0; t < callers; ++t)
                for (std::size_t k = 0; k < got[t].a.size(); ++k)
                    EXPECT_EQ(want[t].a[k], got[t].a[k]) << "n=" << n << " tasks=" << tasks << " caller=" << t;
        }
}

#if defined(__unix__) || defined(__APPLE__)
TEST(HostPoolTest, AForkedChildLaunchesOnAFreshPool)
{
    Deadline deadline(60);
    Threads threads(4);
    Fork warm(9, 1, 20000);
    runHostBranches(warm.branches(1));   // the parent's pool is up
    std::atomic<bool> stop{ false };
    std::atomic<long> parentLaunches{ 0 };
    std::thread hammer([&] {
        Fork mine(9, 1, 3000);
        const auto branches = mine.branches(1);
        while (!stop.load()) { runHostBranches(branches); parentLaunches.fetch_add(1); }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    const pid_t child = ::fork();
    if (child == 0) {
        Fork want(9, 1, 3000), got(9, 1, 3000);
        for (int i = 0; i < 1000; ++i) { want.runSerial(1); runHostBranches(got.branches(1)); }
        std::_Exit(want.a == got.a ? 0 : 3);
    }
    int status = -1;
    ::waitpid(child, &status, 0);
    stop.store(true);
    hammer.join();
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << status;
    EXPECT_GT(parentLaunches.load(), 0);
}
#endif

#if defined(__unix__) || defined(__APPLE__)
/** @brief Runs host_noomp_probe, the host runtime built without OpenMP (tests/fixtures/host_noomp_probe.cpp), and
 *  returns its exit status: 0 when its results equal a serial run, a build without OpenMP being a build of its own. */
static int runWithoutOpenMP(const char* what)
{
    const int status = std::system((std::string("\"") + HOST_NOOMP_PROBE + "\" " + what).c_str());
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

TEST(HostPoolTest, WithoutOpenMPAPoolLoopEqualsASerialRunBitwise)
{
    EXPECT_EQ(runWithoutOpenMP("loop"), 0);
}

TEST(HostPoolTest, WithoutOpenMPAHostStageEqualsASerialRunBitwise)
{
    EXPECT_EQ(runWithoutOpenMP("stage"), 0);
}
#endif

}  // namespace HostPoolTest
}  // namespace eagle_tests
