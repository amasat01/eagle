// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/* eagle's host scratch: one buffer per thread per launch depth, grown before
 * any body runs by mapping the new region before the old is released, aligned
 * to kHostScratchAlign, and handed to a body as the fifth argument of HostBody.
 * CUDA-free; compiled by CXX in BOTH build modes with EAGLE_CPU_ONLY forced on
 * this one source. */

#include <gtest/gtest.h>

#include "eagle/exec/HostScratch.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>

namespace {

using eagle::exec::HostBody;
using eagle::exec::HostScratchDepth;
using eagle::exec::HostScratchShort;
using eagle::exec::kHostScratchAlign;

/// More bytes than any 64-bit address space maps.
constexpr std::size_t kUnmappableBytes = std::size_t{ 1 } << 62;

/// True when the page holding @p at is mapped in this process: msync answers
/// ENOMEM for an address no mapping covers, without touching the page.
bool isMapped(const void* at)
{
    const auto page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
    auto* start     = reinterpret_cast<void*>(
        reinterpret_cast<std::uintptr_t>(at) / page * page);
    return ::msync(start, static_cast<std::size_t>(page), MS_ASYNC) == 0;
}

TEST(HostScratchTest, ANestedWiderLaunchLeavesTheOuterBufferMappedAndIntact)
{
    HostScratchDepth outer(4096);
    auto* outerRows = static_cast<unsigned char*>(outer.base());
    ASSERT_NE(outerRows, nullptr);
    std::memset(outerRows, 0x3c, 4096);
    {
        HostScratchDepth inner(std::size_t{ 1 } << 20);
        ASSERT_NE(inner.base(), nullptr);
        EXPECT_NE(inner.base(), outer.base());
        std::memset(inner.base(), 0x5a, std::size_t{ 1 } << 20);
        ASSERT_TRUE(isMapped(outerRows))
            << "the inner growth released the outer buffer";
        EXPECT_EQ(outer.base(), outerRows);
    }
    for (std::size_t i = 0; i < 4096; ++i)
        ASSERT_EQ(outerRows[i], 0x3c)
            << "byte " << i << " of the outer rows changed";
}

TEST(HostScratchTest, AFailedGrowthKeepsTheOldBufferAndOpensNoDepth)
{
    void* kept = nullptr;
    {
        HostScratchDepth first(8192);
        kept = first.base();
        std::memset(kept, 0x21, 8192);
    }
    try {
        HostScratchDepth wide(kUnmappableBytes);
        FAIL() << "a reservation of 2^62 bytes succeeded";
    } catch (const HostScratchShort& e) {
        EXPECT_NE(std::string(e.what()).find(
                      std::to_string(kUnmappableBytes) + " bytes"),
            std::string::npos)
            << e.what();
        EXPECT_NE(
            std::string(e.what()).find("could not reserve"), std::string::npos)
            << e.what();
    }
    ASSERT_TRUE(isMapped(kept)) << "the failed growth released the old buffer";
    HostScratchDepth again(8192);
    EXPECT_EQ(again.base(), kept)
        << "the failed growth left a depth open or moved the buffer";
    for (std::size_t i = 0; i < 8192; ++i)
        ASSERT_EQ(static_cast<unsigned char*>(kept)[i], 0x21)
            << "byte " << i << " of the old buffer changed";
}

TEST(HostScratchTest, ABufferRefusesAnUnmappableSizeAndKeepsItsMapping)
{
    eagle::exec::HostScratchBuffer buffer;
    ASSERT_TRUE(buffer.reserve(100));
    void* kept                  = buffer.base();
    const std::size_t keptBytes = buffer.bytes();
    EXPECT_FALSE(buffer.reserve(kUnmappableBytes));
    EXPECT_FALSE(buffer.reserve(SIZE_MAX));
    EXPECT_EQ(buffer.base(), kept);
    EXPECT_EQ(buffer.bytes(), keptBytes);
    EXPECT_TRUE(isMapped(kept));
    EXPECT_TRUE(buffer.reserve(keptBytes))
        << "a size the buffer holds needs no growth";
    EXPECT_EQ(buffer.base(), kept);
}

TEST(HostScratchTest, ALaunchThatThrowsClosesItsDepth)
{
    void* outermost = nullptr;
    {
        HostScratchDepth first(4096);
        outermost = first.base();
    }
    try {
        HostScratchDepth thrown(4096);
        throw std::runtime_error("a body failed");
    } catch (const std::runtime_error&) {
    }
    HostScratchDepth next(4096);
    EXPECT_EQ(next.base(), outermost)
        << "the next launch did not open the outermost depth";
}

TEST(HostScratchTest, EveryBufferIsAlignedToTheStatedAlignment)
{
    static_assert(kHostScratchAlign == 64);
    for (const std::size_t bytes : { std::size_t{ 1 }, std::size_t{ 63 },
             std::size_t{ 65 }, std::size_t{ 4097 }, std::size_t{ 1 } << 20,
             (std::size_t{ 1 } << 22) + 3 }) {
        HostScratchDepth outer(bytes);
        HostScratchDepth inner(bytes + 1);
        EXPECT_EQ(
            reinterpret_cast<std::uintptr_t>(outer.base()) % kHostScratchAlign,
            0u)
            << bytes;
        EXPECT_EQ(
            reinterpret_cast<std::uintptr_t>(inner.base()) % kHostScratchAlign,
            0u)
            << bytes + 1;
    }
}

TEST(HostScratchTest, EachOfFourThreadsHoldsABufferOfItsOwn)
{
    constexpr int kThreads       = 4;
    constexpr std::size_t kBytes = 3 * 4096;
    std::mutex mutex;
    std::condition_variable turned;
    int turn = 0;
    std::vector<std::uintptr_t> bases(kThreads, 0);
    std::vector<int> intact(kThreads, 0);
    std::vector<std::thread> threads;
    for (int id = 0; id < kThreads; ++id) {
        threads.emplace_back([&, id] {
            std::unique_lock<std::mutex> lock(mutex);
            turned.wait(lock, [&] { return turn == id; });
            {
                HostScratchDepth depth(kBytes);
                std::memset(depth.base(), id + 1, kBytes);
                bases[id] = reinterpret_cast<std::uintptr_t>(depth.base());
            }
            ++turn;
            turned.notify_all();
            turned.wait(lock, [&] { return turn == kThreads; });
            HostScratchDepth reopened(kBytes);
            const auto* rows
                = static_cast<const unsigned char*>(reopened.base());
            bool same = reinterpret_cast<std::uintptr_t>(rows) == bases[id];
            for (std::size_t i = 0; same && i < kBytes; ++i)
                same = rows[i] == id + 1;
            intact[id] = same ? 1 : 0;
        });
    }
    for (std::thread& thread : threads)
        thread.join();
    for (int a = 0; a < kThreads; ++a) {
        EXPECT_EQ(intact[a], 1)
            << "thread " << a << " lost its buffer to another thread";
        for (int b = a + 1; b < kThreads; ++b)
            EXPECT_TRUE(
                bases[a] + kBytes <= bases[b] || bases[b] + kBytes <= bases[a])
                << "threads " << a << " and " << b << " share scratch";
    }
}

/// A five-argument body: each sample's square goes through a row of the
/// scratch, then the row's sum is the body's result.
void squareSumBody(void* const* params, std::int64_t base, std::int64_t count,
    std::int64_t /*nSamples*/, void* scratch)
{
    const auto* in = static_cast<const double*>(params[0]);
    auto* out      = static_cast<double*>(params[1]);
    auto* row      = static_cast<double*>(scratch);
    for (std::int64_t i = 0; i < count; ++i)
        row[i] = in[base + i] * in[base + i];
    double sum = 0.0;
    for (std::int64_t i = 0; i < count; ++i)
        sum += row[i];
    out[0] = sum;
}

TEST(HostScratchTest,
    AFiveArgumentBodyCalledThroughHostBodyWritesItsRowsToTheScratch)
{
    constexpr std::int64_t kSamples = 64;
    std::vector<double> in(kSamples);
    for (std::int64_t i = 0; i < kSamples; ++i)
        in[static_cast<std::size_t>(i)] = static_cast<double>(i + 1);
    double out          = -1.0;
    void* params[]      = { in.data(), &out };
    const HostBody body = &squareSumBody;
    HostScratchDepth depth(kSamples * sizeof(double));
    auto* row = static_cast<double*>(depth.base());
    std::memset(row, 0, kSamples * sizeof(double));
    body(params, 0, kSamples, kSamples, depth.base());
    // Independent reference: the sum of the first n squares is n(n+1)(2n+1)/6,
    // exact in double.
    EXPECT_EQ(out,
        static_cast<double>(
            kSamples * (kSamples + 1) * (2 * kSamples + 1) / 6));
    EXPECT_EQ(row[kSamples - 1], static_cast<double>(kSamples * kSamples))
        << "the body's row is not in the scratch";
}

} // namespace
