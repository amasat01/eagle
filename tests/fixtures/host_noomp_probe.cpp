// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// A program built WITHOUT OpenMP that runs eagle's host pool and a host stage
// and compares each with a serial run. tests/test_HostPool.cpp runs it as a
// child process: the headers hold inline functions that differ with
// `_OPENMP`, so a source built without OpenMP cannot share a binary with
// sources built with it.
//
//   host_noomp_probe loop    hostFor over a range, at several team sizes
//   host_noomp_probe stage   runHostStage over independent branches of host
//   nodes
//
// Exit 0: the results equal the serial ones; 1: a result differs or the call is
// unknown.
#include "eagle/exec/HostPool.h"
#include "eagle/exec/HostSchedule.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#error "host_noomp_probe is the build without OpenMP"
#endif

using namespace eagle::exec;

namespace {

constexpr std::int64_t kSamples = 10000;
constexpr int kBranches = 6, kNodes = 5;

double value(std::int64_t i)
{
    return 0.25 * static_cast<double>(i % 97) + 1.0;
}

int loopMatchesSerial()
{
    std::vector<double> want(kSamples);
    for (std::int64_t i = 0; i < kSamples; ++i)
        want[i] = value(i) * 3.0;
    for (const int team : { 1, 2, 4 }) {
        host_threads_setting().store(team);
        if (host_max_threads() != team)
            return 1; // no region exists, so the setting is the team
        std::vector<double> got(kSamples, -1.0);
        hostFor(kSamples, host_max_threads(),
            [&](std::int64_t i) { got[i] = value(i) * 3.0; });
        if (got != want)
            return 1;
    }
    return 0;
}

struct Planes {
    const double* in;
    double* out;
};

void step(void* const* params, std::int64_t base, std::int64_t count,
    std::int64_t, void*)
{
    const auto* p = static_cast<const Planes*>(params[0]);
    for (std::int64_t i = base; i < base + count; ++i)
        p->out[i] = p->in[i] * 2.0 + 1.0;
}

int stageMatchesSerial()
{
    std::vector<std::vector<double>> a(kBranches), b(kBranches),
        want(kBranches);
    std::vector<Planes> ab(kBranches), ba(kBranches);
    std::vector<HostBranch> branches(kBranches);
    for (int k = 0; k < kBranches; ++k) {
        a[k].resize(kSamples);
        for (std::int64_t i = 0; i < kSamples; ++i)
            a[k][i] = value(i) + k;
        b[k].assign(kSamples, 0.0);
        want[k] = a[k];
        for (int d = 0; d < kNodes;
            ++d) // the serial run applies the same node as many times
            for (double& x : want[k])
                x = x * 2.0 + 1.0;
        ab[k] = { a[k].data(), b[k].data() };
        ba[k] = { b[k].data(), a[k].data() };
        for (int d = 0; d < kNodes; ++d)
            branches[k].push_back({ &step, { d % 2 ? &ba[k] : &ab[k] },
                { Partition::whole(kSamples) } });
    }
    for (const int team : { 1, 2, 4 }) {
        host_threads_setting().store(team);
        for (int k = 0; k < kBranches;
            ++k) // the nodes alternate planes, so reset the input plane
            for (std::int64_t i = 0; i < kSamples; ++i)
                a[k][i] = value(i) + k;
        runHostStage(branches);
        for (int k = 0; k < kBranches; ++k)
            if ((kNodes % 2 ? b[k] : a[k]) != want[k])
                return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
        return 1;
    if (std::strcmp(argv[1], "loop") == 0)
        return loopMatchesSerial();
    if (std::strcmp(argv[1], "stage") == 0)
        return stageMatchesSerial();
    return 1;
}
