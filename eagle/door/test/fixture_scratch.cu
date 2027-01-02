// SPDX-License-Identifier: Apache-2.0

// The device functions of fixture_scratch.c: kernels of units without stages
// that hold per-sample scratch planes (built to a fatbin for FIXTURE_ARCH and
// embedded in libfixture_scratch.so). Every value a kernel gives passes through
// both planes: `held`, three values per sample, those of sample i at data + 3
// i, and `spare`, one value per sample. The threads of a block meet between the
// store and the read, so planes whose samples overlap give wrong values.
#include "plugin/gref_layout.h"

using eagle::plugin::GRefMirror;
using eagle::plugin::ScalarHandle;

namespace {

__device__ double* real(const ScalarHandle& h)
{
    return static_cast<double*>(h.data);
}
__device__ unsigned char* flag(const ScalarHandle& h)
{
    return static_cast<unsigned char*>(h.data);
}

/** @brief a * x + b of sample @p i, its terms stored in the scratch planes and
 * read back. */
__device__ double through(const ScalarHandle& held, const ScalarHandle& spare,
    long long i, double a, double x, double b)
{
    volatile double* h = real(held) + 3 * i;
    volatile double* s = real(spare) + i;
    h[0]               = a;
    h[1]               = x;
    h[2]               = b;
    s[0]               = 1.0;
    __syncthreads();
    return (h[0] * h[1] + h[2]) * s[0];
}

__device__ long long flatThread()
{
    return static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
}

/** @brief Mark sample @p i finished and count it once @p value reached @p
 * limit. */
__device__ void finish(const ScalarHandle& mask, const ScalarHandle& finished,
    long long i, double value, double limit)
{
    if (value < limit)
        return;
    flag(mask)[i] = 1;
    atomicAdd(static_cast<unsigned*>(finished.data), 1u);
}

} // namespace

#define HELD ScalarHandle held, ScalarHandle spare
#define TRIPLE long long base, long long count, long long nSamples
#define SAMPLE(i)                                                              \
    const long long flat_ = flatThread();                                      \
    if (flat_ >= count)                                                        \
        return;                                                                \
    const long long i = base + flat_;                                          \
    (void)nSamples

extern "C" {

// y = 6 x + 1
__global__ void hold(ScalarHandle y, ScalarHandle x, HELD, TRIPLE)
{
    SAMPLE(i);
    real(y)[i] = through(held, spare, i, 6.0, real(x)[i], 1.0);
}

// one step k <- k + 1 of a live sample
__global__ void holdStep(ScalarHandle k, ScalarHandle limit, ScalarHandle mask,
    ScalarHandle finished, HELD, TRIPLE)
{
    SAMPLE(i);
    if (flag(mask)[i] != 0)
        return;
    real(k)[i] = through(held, spare, i, 1.0, real(k)[i], 1.0);
    finish(mask, finished, i, real(k)[i], real(limit)[i]);
}

// an automatic unit of one step, y = 6 x + 1: one thread per sample, or threads
// that claim chunks of samples from `next`
__global__ void holdAuto(ScalarHandle y, ScalarHandle x, ScalarHandle mask,
    ScalarHandle finished, ScalarHandle stepWord, HELD, TRIPLE)
{
    SAMPLE(i);
    (void)stepWord;
    if (flag(mask)[i] != 0)
        return;
    real(y)[i] = through(held, spare, i, 6.0, real(x)[i], 1.0);
    finish(mask, finished, i, 1.0, 1.0);
}
__global__ void holdAutoPersist(ScalarHandle y, ScalarHandle x,
    ScalarHandle mask, ScalarHandle finished, ScalarHandle stepWord, HELD,
    TRIPLE, unsigned* next, unsigned* util, unsigned* steps, unsigned* stepsum,
    unsigned chunk)
{
    (void)stepWord, (void)util, (void)stepsum, (void)nSamples;
    volatile double* h = real(held);
    volatile double* s = real(spare);
    for (;;) {
        const long long head
            = static_cast<long long>(atomicAdd(next, 1u)) * chunk;
        if (head >= count)
            break;
        const long long end = head + chunk < count ? head + chunk : count;
        for (long long i = base + head; i < base + end; ++i)
            h[3 * i] = 6.0, h[3 * i + 1] = real(x)[i], h[3 * i + 2] = 1.0,
                  s[i] = 1.0;
        for (long long i = base + head; i < base + end; ++i) {
            if (flag(mask)[i] != 0)
                continue;
            real(y)[i] = (h[3 * i] * h[3 * i + 1] + h[3 * i + 2]) * s[i];
            finish(mask, finished, i, 1.0, 1.0);
        }
    }
    atomicMax(steps, 1u);
}

// a group sorted once by class (limit >= 6): branch j steps k by j + 1
__global__ void holdClass(ScalarHandle limit, ScalarHandle cls, TRIPLE)
{
    SAMPLE(i);
    static_cast<long long*>(cls.data)[i] = real(limit)[i] >= 6.0 ? 1 : 0;
}
#define STATIC_BRANCH(name, j)                                                 \
    __global__ void name(ScalarHandle k, ScalarHandle limit,                   \
        ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets, HELD,  \
        TRIPLE)                                                                \
    {                                                                          \
        (void)base, (void)nSamples;                                            \
        const long long* off = static_cast<const long long*>(offsets.data);    \
        const long long i    = off[j] + flatThread();                          \
        if (flatThread() >= count || i >= off[j + 1] || flag(mask)[i] != 0)    \
            return;                                                            \
        real(k)[i] = through(held, spare, i, 1.0, real(k)[i], j + 1.0);        \
        finish(mask, finished, i, real(k)[i], real(limit)[i]);                 \
    }
STATIC_BRANCH(holdK0, 0)
STATIC_BRANCH(holdK1, 1)

// a group whose class (k >= 4) moves: branch j steps its own samples by (j + 1)
// / 8 and marks the others stale; the sweep steps those
#define MOVING_BRANCH(name, j)                                                 \
    __global__ void name(ScalarHandle k, ScalarHandle limit,                   \
        ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,        \
        ScalarHandle cls, ScalarHandle stale, HELD, TRIPLE)                    \
    {                                                                          \
        (void)base, (void)nSamples;                                            \
        const long long* off = static_cast<const long long*>(offsets.data);    \
        const long long i    = off[j] + flatThread();                          \
        if (flatThread() >= count || i >= off[j + 1] || flag(mask)[i] != 0)    \
            return;                                                            \
        const int c                          = real(k)[i] >= 4.0 ? 1 : 0;      \
        static_cast<long long*>(cls.data)[i] = c;                              \
        flag(stale)[i]                       = c != j;                         \
        if (c != j)                                                            \
            return;                                                            \
        real(k)[i] = through(held, spare, i, 0.125, j + 1.0, real(k)[i]);      \
        finish(mask, finished, i, real(k)[i], real(limit)[i]);                 \
    }
MOVING_BRANCH(holdM0, 0)
MOVING_BRANCH(holdM1, 1)
__global__ void holdSweep(ScalarHandle k, ScalarHandle limit, ScalarHandle mask,
    ScalarHandle finished, ScalarHandle map, ScalarHandle live, HELD, TRIPLE)
{
    SAMPLE(t);
    if (t >= static_cast<long long>(*static_cast<const unsigned*>(live.data)))
        return;
    const long long i = static_cast<const int*>(map.data)[t];
    if (flag(mask)[i] != 0)
        return;
    real(k)[i] = through(
        held, spare, i, 0.125, real(k)[i] >= 4.0 ? 2.0 : 1.0, real(k)[i]);
    finish(mask, finished, i, real(k)[i], real(limit)[i]);
}

// the recorded step x <- a x + b, t <- t + 1, its one-step taping twin (tape
// rows: t, x) and its step vjp
__global__ void holdLin(ScalarHandle x, ScalarHandle t, ScalarHandle mask,
    ScalarHandle finished, ScalarHandle end, double a, double b, HELD, TRIPLE)
{
    SAMPLE(i);
    if (flag(mask)[i] != 0)
        return;
    real(x)[i] = through(held, spare, i, a, real(x)[i], b);
    real(t)[i] += 1.0;
    finish(mask, finished, i, real(t)[i], real(end)[i]);
}
__global__ void holdLinTape(ScalarHandle steps, ScalarHandle x, ScalarHandle t,
    GRefMirror tape, ScalarHandle end, ScalarHandle finished, ScalarHandle mask,
    double a, double b, long long on, HELD, TRIPLE)
{
    SAMPLE(i);
    if (flag(mask)[i] != 0)
        return;
    if (on != 0) {
        tape.data_[i]                                            = real(t)[i];
        tape.data_[static_cast<long long>(tape.compStride_) + i] = real(x)[i];
    }
    real(x)[i] = through(held, spare, i, a, real(x)[i], b);
    real(t)[i] += 1.0;
    static_cast<long long*>(steps.data)[i] += 1;
    finish(mask, finished, i, real(t)[i], real(end)[i]);
}
__global__ void holdLinVjp(ScalarHandle ga, ScalarHandle gb, ScalarHandle gx,
    ScalarHandle gt, ScalarHandle gxNext, ScalarHandle gtNext, ScalarHandle x,
    double a, double b, HELD, TRIPLE)
{
    SAMPLE(i);
    (void)b;
    const double seed = real(gxNext)[i];
    real(ga)[i]       = real(x)[i] * seed;
    real(gb)[i]       = seed;
    real(gt)[i]       = real(gtNext)[i];
    real(gx)[i]       = through(held, spare, i, a, seed, 0.0);
}
}
