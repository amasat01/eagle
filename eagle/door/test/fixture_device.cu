// SPDX-License-Identifier: Apache-2.0

// The device fixture's kernel (built to a fatbin for FIXTURE_ARCH and embedded in libfixture_device.so):
// y = fma(a, x, v[0]) + n * v[1], every operation rounded on its own (the test's plain-C oracle
// computes the same), over the partition triple a DEVICE launch appends.
#include "plugin/gref_layout.h"

using eagle::plugin::GRefMirror;
using eagle::plugin::ScalarHandle;

extern "C" __global__ void axpy(ScalarHandle y, ScalarHandle x, GRefMirror v, double a, unsigned n,
                                long long base, long long count, long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    (void)nSamples;
    const double* xs = static_cast<const double*>(x.data);
    const double* vs = v.data_;
    static_cast<double*>(y.data)[i] =
        __dadd_rn(__fma_rn(a, xs[i], vs[i]), __dmul_rn(static_cast<double>(n), vs[v.compStride_ + i]));
}

// axpy_wide: axpy of a unit of 8-byte addresses, whose sample count crosses as an unsigned 64-bit value.
extern "C" __global__ void axpy_wide(ScalarHandle y, ScalarHandle x, GRefMirror v, double a, unsigned long long n,
                                     long long base, long long count, long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    (void)nSamples;
    const double* xs = static_cast<const double*>(x.data);
    const double* vs = v.data_;
    static_cast<double*>(y.data)[i] =
        __dadd_rn(__fma_rn(a, xs[i], vs[i]), __dmul_rn(static_cast<double>(n), vs[v.compStride_ + i]));
}

// hog: the axpy signature over a local array of 480000 bytes per thread, more than a card has for the threads it holds resident:
// a launch of it runs the card out of memory, for the rows that pin what such a refusal says.
extern "C" __global__ void hog(ScalarHandle y, ScalarHandle x, GRefMirror v, double a, unsigned n,
                               long long base, long long count, long long nSamples) {
    double local[60000];
    for (int k = 0; k < 60000; ++k) local[k] = a * k;
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    (void)x, (void)v, (void)nSamples;
    static_cast<double*>(y.data)[base + flat] = local[(base + flat + n) % 60000];
}

// dcells: the rows of 4 samples hold the min (tot) and the max (mx) of x (the row's first sample resets them).
extern "C" __global__ void dcells(ScalarHandle tot, ScalarHandle mx, ScalarHandle x, long long base, long long count,
                                  long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    (void)nSamples;
    if (i % 4 != 0) return;
    double* t = static_cast<double*>(tot.data);
    double* m = static_cast<double*>(mx.data);
    const double* xs = static_cast<const double*>(x.data);
    t[i / 4] = 1e300;
    m[i / 4] = -1e300;
    for (long long j = i; j < i + 4 && j < nSamples; ++j) {
        if (xs[j] < t[i / 4]) t[i / 4] = xs[j];
        if (xs[j] > m[i / 4]) m[i / 4] = xs[j];
    }
}

// dprefixsum: the row of 4 samples a live sample leads sums the live samples of the row (tot) and has no compensation (tot_comp).
extern "C" __global__ void dprefixsum(ScalarHandle tot, ScalarHandle comp, ScalarHandle x, ScalarHandle cnt, long long base,
                                      long long count, long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    const long long live = static_cast<long long>(*static_cast<const unsigned*>(cnt.data));
    if (i % 4 != 0 || i >= live) return;
    const double* xs = static_cast<const double*>(x.data);
    double sum = 0.0;
    for (long long j = i; j < i + 4 && j < live && j < nSamples; ++j) sum += xs[j];
    static_cast<double*>(tot.data)[i / 4] = sum;
    static_cast<double*>(comp.data)[i / 4] = 0.0;
}

__device__ static void keyedBody(ScalarHandle acc, ScalarHandle comp, ScalarHandle x, long long base, long long count, long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    if (i % 4 != 0) return;
    const double* xs = static_cast<const double*>(x.data);
    for (long long j = i; j < i + 4 && j < nSamples; ++j) {
        static_cast<double*>(acc.data)[i / 4] += xs[j];
        static_cast<double*>(comp.data)[i / 4] += 0.5;
    }
}
__device__ static void keyedFold(ScalarHandle acc, ScalarHandle comp, long long base, long long count) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    static_cast<double*>(acc.data)[i] += static_cast<double*>(comp.data)[i];
    static_cast<double*>(comp.data)[i] = 0.125;
}

// dkeyed: acc[i / 4] += x[i] and comp[i / 4] += 0.5 for the 4 samples of the key the sample leads; the fold:
// acc += comp, comp = 0.125 over the target's slots.
extern "C" __global__ void dkeyed(ScalarHandle acc, ScalarHandle comp, ScalarHandle x, long long base, long long count,
                                  long long nSamples) {
    keyedBody(acc, comp, x, base, count, nSamples);
}

extern "C" __global__ void dkeyed__fold_acc(ScalarHandle acc, ScalarHandle comp, ScalarHandle x, long long base,
                                            long long count, long long nSamples) {
    (void)x;
    (void)nSamples;
    keyedFold(acc, comp, base, count);
}

// The bounded twins (dkeyed64, sgCls64, sgK0_64, sgK1_64, dgK0_64, dgK1_64, dgSweep64): the same bodies compiled for at most 64 threads per block,
// as a unit whose meta states block 64 is. A block of any other size does no work, so a launch that does not take the stated block is seen.
#define BOUNDED extern "C" __global__ __launch_bounds__(64, 1) void
#define STATED_BLOCK_ONLY if (blockDim.x != 64) return;
BOUNDED dkeyed64(ScalarHandle acc, ScalarHandle comp, ScalarHandle x, long long base, long long count, long long nSamples) {
    STATED_BLOCK_ONLY
    keyedBody(acc, comp, x, base, count, nSamples);
}
BOUNDED dkeyed64__fold_acc(ScalarHandle acc, ScalarHandle comp, ScalarHandle x, long long base, long long count, long long nSamples) {
    STATED_BLOCK_ONLY
    (void)x;
    (void)nSamples;
    keyedFold(acc, comp, base, count);
}

// dcount: a finishing unit stepping k += 1 until k >= limit, then marking the sample and counting it; the first thread
// states the launch it runs in (geom[0] = threads per block, geom[1] = blocks).
extern "C" __global__ void dcount(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished,
                                  ScalarHandle geom, long long base, long long count, long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    (void)nSamples;
    if (flat == 0) {
        static_cast<double*>(geom.data)[0] = blockDim.x;
        static_cast<double*>(geom.data)[1] = gridDim.x;
    }
    if (flat >= count) return;
    const long long i = base + flat;
    char* done = static_cast<char*>(mask.data);
    if (done[i] != 0) return;
    double* ks = static_cast<double*>(k.data);
    ks[i] += 1.0;
    if (ks[i] >= static_cast<const double*>(limit.data)[i]) {
        done[i] = 1;
        atomicAdd(static_cast<unsigned*>(finished.data), 1u);
    }
}

// dprefix: the first *cnt samples (the live prefix count, a uint32 cell) hold y = 2 x + 1.
extern "C" __global__ void dprefix(ScalarHandle y, ScalarHandle x, ScalarHandle cnt, long long base, long long count,
                                   long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    (void)nSamples;
    if (i >= static_cast<long long>(*static_cast<const unsigned*>(cnt.data))) return;
    static_cast<double*>(y.data)[i] = 2.0 * static_cast<const double*>(x.data)[i] + 1.0;
}

// dcount1 / dcount1a: one step k += 1 of every live sample until k >= limit, which sets the mask and counts it in
// `finished`; the active variant serves the sample map[t] of each thread t below the live count.
extern "C" __global__ void dcount1(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished,
                                   long long base, long long count, long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    (void)nSamples;
    unsigned char* m = static_cast<unsigned char*>(mask.data);
    if (m[i]) return;
    double* kk = static_cast<double*>(k.data);
    kk[i] += 1.0;
    if (kk[i] >= static_cast<const double*>(limit.data)[i]) {
        m[i] = 1;
        atomicAdd(static_cast<unsigned*>(finished.data), 1u);
    }
}

extern "C" __global__ void dcount1a(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished,
                                    ScalarHandle map, ScalarHandle live, long long base, long long count,
                                    long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long t = base + flat;
    (void)nSamples;
    if (t >= static_cast<long long>(*static_cast<const unsigned*>(live.data))) return;
    const long long i = static_cast<const int*>(map.data)[t];
    unsigned char* m = static_cast<unsigned char*>(mask.data);
    if (m[i]) return;
    double* kk = static_cast<double*>(k.data);
    kk[i] += 1.0;
    if (kk[i] >= static_cast<const double*>(limit.data)[i]) {
        m[i] = 1;
        atomicAdd(static_cast<unsigned*>(finished.data), 1u);
    }
}

// dauto: an automatic unit (finish steps AUTO) with the fast entries. A launch visits each sample once: hits[i] += 1,
// done[i] = 1, count += 1 for a sample not yet done. The persist entry claims chunks of `chunk` samples from the
// uint32 cell `next` (one fetch per chunk) and writes its geometry into geo[0..2] = grid, block, chunk.
__device__ void dautoVisit(unsigned* hits, unsigned char* done, unsigned* finished, long long i) {
    atomicAdd(&hits[i], 1u);
    if (done[i] == 0) {
        done[i] = 1;
        atomicAdd(finished, 1u);
    }
}

#define DAUTO_SLOTS ScalarHandle hits, ScalarHandle geo, ScalarHandle done, ScalarHandle finished, ScalarHandle stepWord

#define DAUTO_FUSED(name)                                                                                        \
    extern "C" __global__ void name(DAUTO_SLOTS, long long base, long long count, long long nSamples) {          \
        const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;                    \
        (void)geo; (void)stepWord; (void)nSamples;                                                               \
        if (flat >= count) return;                                                                               \
        dautoVisit(static_cast<unsigned*>(hits.data), static_cast<unsigned char*>(done.data),                    \
                   static_cast<unsigned*>(finished.data), base + flat);                                          \
    }

DAUTO_FUSED(dauto)
DAUTO_FUSED(dautorange)
DAUTO_FUSED(dautorange_range)

extern "C" __global__ void dauto_persist(DAUTO_SLOTS, long long base, long long count, long long nSamples,
                                         unsigned* next, unsigned* util, unsigned* steps, unsigned* stepsum,
                                         unsigned chunk) {
    (void)stepWord; (void)util; (void)stepsum;
    if (blockIdx.x == 0 && threadIdx.x == 0 && nSamples >= 3) {
        long long* g = static_cast<long long*>(geo.data);
        g[0] = gridDim.x;
        g[1] = blockDim.x;
        g[2] = chunk;
    }
    for (;;) {
        const unsigned long long head = static_cast<unsigned long long>(atomicAdd(next, 1u)) * chunk;
        if (head >= static_cast<unsigned long long>(count)) break;
        const long long end = static_cast<long long>(head + chunk < static_cast<unsigned long long>(count) ? head + chunk : count);
        for (long long i = static_cast<long long>(head); i < end; ++i)
            dautoVisit(static_cast<unsigned*>(hits.data), static_cast<unsigned char*>(done.data),
                       static_cast<unsigned*>(finished.data), base + i);
    }
    atomicMax(steps, 1u);
}

// dosc: an automatic oscillator unit. Per sample x, v advance by a symplectic Euler step of 0.01 (every operation rounded on its
// own, so the test's plain-C oracle computes the same bits), the step count k rises by one, and the sample stops when k reaches
// nstop. The steps word is an int64 budget: both entries clamp it to the int range. The fused entry runs a thread per sample up to
// the budget steps; the persistent entry is warp-converged: a warp claims samples for its idle lanes from the uint32 cell `next`
// (one atomic per claim), every lane then runs up to `chunk` steps of its sample, and a lane whose sample ended (or hit the budget)
// sits masked until the next head, where it commits and claims again. It counts the samples finished on entry itself, writes the
// longest per-sample trip into `steps`, and when `util` is set adds the lane-steps run to util[0] and the slots offered (32 lanes
// times the chunk, per head a warp ran) to util[1]. dosc32 reads an int32 steps word; doscwide is a unit of 8-byte addresses, whose
// finished counter is a uint64.
#define DOSC_SLOTS ScalarHandle x, ScalarHandle v, ScalarHandle k, ScalarHandle nstop, ScalarHandle term,       \
                   ScalarHandle finished, ScalarHandle stepWord

__device__ void doscStep(double* x, double* v, int* k, long long i) {
    const double xn = __dadd_rn(x[i], __dmul_rn(0.01, v[i]));
    v[i] = __dadd_rn(v[i], __dmul_rn(-0.01, xn));
    x[i] = xn;
    k[i] += 1;
}

template <typename WordT>
__device__ long long doscBudget(const ScalarHandle& stepWord) {
    const long long w = *static_cast<const WordT*>(stepWord.data);
    return w > 2147483647LL ? 2147483647LL : w;
}

/** @brief Add one finished sample to the counter, a uint32 or (a unit of 8-byte addresses) a uint64. */
template <typename CountT>
__device__ void doscFinished(const ScalarHandle& finished) {
    atomicAdd(static_cast<CountT*>(finished.data), static_cast<CountT>(1));
}

template <typename WordT, typename CountT>
__device__ void doscFused(DOSC_SLOTS, long long base, long long count) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    unsigned char* t = static_cast<unsigned char*>(term.data);
    if (t[i]) return;
    double* xs = static_cast<double*>(x.data);
    double* vs = static_cast<double*>(v.data);
    int* ks = static_cast<int*>(k.data);
    const int* stop = static_cast<const int*>(nstop.data);
    const long long budget = doscBudget<WordT>(stepWord);
    for (long long ran = 0; ran < budget && ks[i] < stop[i]; ++ran) doscStep(xs, vs, ks, i);
    if (ks[i] >= stop[i]) {
        t[i] = 1;
        doscFinished<CountT>(finished);
    }
}

template <typename WordT, typename CountT>
__device__ void doscPersist(DOSC_SLOTS, long long base, long long count, unsigned* next, unsigned long long* util, unsigned* steps,
                            unsigned chunk) {
    constexpr unsigned kFull = 0xFFFFFFFFu;
    const unsigned lane = threadIdx.x & 31u;
    unsigned char* t = static_cast<unsigned char*>(term.data);
    double* xs = static_cast<double*>(x.data);
    double* vs = static_cast<double*>(v.data);
    int* ks = static_cast<int*>(k.data);
    const int* stop = static_cast<const int*>(nstop.data);
    const long long budget = doscBudget<WordT>(stepWord);
    long long sample = -1, trips = 0;
    bool exhausted = false;
    for (;;) {
        for (;;) {    // idle lanes claim samples, one atomic for the warp; a sample finished on entry is counted and claimed past
            const unsigned need = __ballot_sync(kFull, sample < 0 && !exhausted);
            if (need == 0) break;
            const unsigned leader = __ffs(need) - 1;
            unsigned first = 0;
            if (lane == leader) first = atomicAdd(next, static_cast<unsigned>(__popc(need)));
            first = __shfl_sync(kFull, first, leader);
            if ((need >> lane) & 1u) {
                const long long at = static_cast<long long>(first) + __popc(need & ((1u << lane) - 1u));
                if (at >= count) {
                    exhausted = true;
                } else if (t[base + at]) {
                    doscFinished<CountT>(finished);
                } else {
                    sample = base + at;
                    trips = 0;
                }
            }
        }
        if (__ballot_sync(kFull, sample >= 0) == 0) break;
        if (lane == 0 && util != nullptr) atomicAdd(util + 1, 32ull * chunk);
        unsigned ran = 0;
        if (sample >= 0) {
            while (ran < chunk && trips < budget && ks[sample] < stop[sample]) {
                doscStep(xs, vs, ks, sample);
                ++ran;
                ++trips;
            }
            const bool ended = ks[sample] >= stop[sample];
            if (ended) {
                t[sample] = 1;
                doscFinished<CountT>(finished);
            }
            if (ended || trips >= budget) {
                atomicMax(steps, static_cast<unsigned>(trips));
                sample = -1;
            }
        }
        unsigned total = ran;
        for (unsigned off = 16; off > 0; off >>= 1) total += __shfl_down_sync(kFull, total, off);
        if (lane == 0 && util != nullptr) atomicAdd(util, static_cast<unsigned long long>(total));
    }
}

#define DOSC_ARGS x, v, k, nstop, term, finished, stepWord
#define DOSC_ENTRIES(name_, WordT, CountT)                                                                              \
    extern "C" __global__ void name_(DOSC_SLOTS, long long base, long long count, long long nSamples) {                         \
        (void)nSamples;                                                                                                     \
        doscFused<WordT, CountT>(DOSC_ARGS, base, count);                                                                   \
    }                                                                                                                       \
    extern "C" __global__ void name_##_persist(DOSC_SLOTS, long long base, long long count, long long nSamples, unsigned* next,  \
                                               unsigned long long* util, unsigned* steps, unsigned* stepsum, unsigned chunk) { \
        (void)nSamples, (void)stepsum;                                                                                      \
        doscPersist<WordT, CountT>(DOSC_ARGS, base, count, next, util, steps, chunk);                                       \
    }
DOSC_ENTRIES(dosc, long long, unsigned)
DOSC_ENTRIES(dosc32, int, unsigned)
DOSC_ENTRIES(doscwide, long long, unsigned long long)

// dbrkat: *stop = 1 once the iteration index *counter reads 3 (the break of the fourth iteration of a WHILE).
extern "C" __global__ void dbrkat(ScalarHandle counter, ScalarHandle stop, long long base, long long count, long long nSamples) {
    (void)base, (void)nSamples;
    if (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x >= count) return;
    if (*static_cast<const unsigned*>(counter.data) == 3u) *static_cast<unsigned*>(stop.data) = 1u;
}

// dlookup: the first *cnt lanes (a uint32 cell the caller owns) write y at the sample map[lane]: y[s] = 2 x[s] + 1. It is a CHECKED unit: a map
// entry that names no sample of y skips the lane and claims the fault cell (scat_claim, below) for the map's slot, 2, with the entry as the word.
__device__ inline void scat_claim(ScalarHandle fault, long long slot, long long index);
extern "C" __global__ void dlookup(ScalarHandle y, ScalarHandle x, ScalarHandle map, ScalarHandle cnt, ScalarHandle fault, long long base,
                                   long long count, long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    (void)nSamples;
    if (i >= static_cast<long long>(*static_cast<const unsigned*>(cnt.data))) return;
    const long long s = static_cast<const int*>(map.data)[i];
    if (s < 0 || s >= static_cast<long long>(y.samples)) { scat_claim(fault, 2, s); return; }
    static_cast<double*>(y.data)[s] = 2.0 * static_cast<const double*>(x.data)[s] + 1.0;
}

// SEGMENTED groups (the host fixture's "sg" and "dg", test/fixture_unit.c): slots k, limit, mask, finished, then the group's own;
// thread t of branch j serves the slot offsets[j] + t. The sweep reads the live prefix of its active map.
#define SEG_HEAD(first)                                                                                      \
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;                    \
    if (flat >= count) return;                                                                               \
    const long long i = first;
__device__ static void segStep(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, long long i, double step) {
    double* ks = static_cast<double*>(k.data);
    ks[i] += step;
    if (ks[i] >= static_cast<const double*>(limit.data)[i]) {
        static_cast<char*>(mask.data)[i] = 1;
        atomicAdd(static_cast<unsigned*>(finished.data), 1u);
    }
}

// The class plane is an int64 (sgCls) or an int32 (sgCls32: the twin groups dsg32 and ddg32 state int32 class slots).
template <typename ClassT>
__device__ static void sgClassify(ScalarHandle limit, ScalarHandle cls, long long base, long long count) {
    SEG_HEAD(base + flat)
    static_cast<ClassT*>(cls.data)[i] = static_cast<const double*>(limit.data)[i] >= 6.0 ? 1 : 0;
}

extern "C" __global__ void sgCls(ScalarHandle limit, ScalarHandle cls, long long base, long long count, long long nSamples) {
    (void)nSamples;
    sgClassify<long long>(limit, cls, base, count);
}
extern "C" __global__ void sgCls32(ScalarHandle limit, ScalarHandle cls, long long base, long long count, long long nSamples) {
    (void)nSamples;
    sgClassify<int>(limit, cls, base, count);
}

__device__ static void sgBranch(int j, ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,
                                long long count) {
    const long long* off = static_cast<const long long*>(offsets.data);
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = off[j] + flat;
    if (i >= off[j + 1] || static_cast<char*>(mask.data)[i] != 0) return;
    segStep(k, limit, mask, finished, i, j + 1.0);
}

extern "C" __global__ void sgK0(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,
                                long long base, long long count, long long nSamples) { (void)base; (void)nSamples; sgBranch(0, k, limit, mask, finished, offsets, count); }
extern "C" __global__ void sgK1(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,
                                long long base, long long count, long long nSamples) { (void)base; (void)nSamples; sgBranch(1, k, limit, mask, finished, offsets, count); }

extern "C" __global__ void sgf(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, long long base,
                               long long count, long long nSamples) {
    SEG_HEAD(base + flat)
    (void)nSamples;
    if (static_cast<char*>(mask.data)[i] != 0) return;
    segStep(k, limit, mask, finished, i, static_cast<const double*>(limit.data)[i] >= 6.0 ? 2.0 : 1.0);
}

// dg: slots k, limit, mask, finished, offsets (4), class (5), stale (6), pos (7); the class of a sample is k >= 4.
template <typename ClassT>
__device__ static void dgBranch(int j, ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,
                                ScalarHandle cls, ScalarHandle stale, ScalarHandle pos, long long count) {
    const long long* off = static_cast<const long long*>(offsets.data);
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = off[j] + flat;
    if (i >= off[j + 1] || static_cast<char*>(mask.data)[i] != 0) return;
    const int c = static_cast<const double*>(k.data)[i] >= 4.0 ? 1 : 0;
    static_cast<ClassT*>(cls.data)[i] = c;
    static_cast<char*>(stale.data)[i] = c != j;
    static_cast<double*>(pos.data)[i] = static_cast<double>(i);
    if (c == j) segStep(k, limit, mask, finished, i, 0.125 * (j + 1));
}

extern "C" __global__ void dgK0(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,
                                ScalarHandle cls, ScalarHandle stale, ScalarHandle pos, long long base, long long count, long long nSamples) {
    (void)base; (void)nSamples;
    dgBranch<long long>(0, k, limit, mask, finished, offsets, cls, stale, pos, count);
}
extern "C" __global__ void dgK1(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,
                                ScalarHandle cls, ScalarHandle stale, ScalarHandle pos, long long base, long long count, long long nSamples) {
    (void)base; (void)nSamples;
    dgBranch<long long>(1, k, limit, mask, finished, offsets, cls, stale, pos, count);
}
extern "C" __global__ void dgK0_32(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,
                                   ScalarHandle cls, ScalarHandle stale, ScalarHandle pos, long long base, long long count, long long nSamples) {
    (void)base; (void)nSamples;
    dgBranch<int>(0, k, limit, mask, finished, offsets, cls, stale, pos, count);
}
extern "C" __global__ void dgK1_32(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,
                                   ScalarHandle cls, ScalarHandle stale, ScalarHandle pos, long long base, long long count, long long nSamples) {
    (void)base; (void)nSamples;
    dgBranch<int>(1, k, limit, mask, finished, offsets, cls, stale, pos, count);
}

__device__ static void dgSweepBody(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle map,
                                   ScalarHandle live, long long base, long long count) {
    SEG_HEAD(base + flat)
    if (i >= static_cast<long long>(static_cast<const unsigned*>(live.data)[0])) return;
    const long long s = static_cast<const int*>(map.data)[i];
    if (static_cast<char*>(mask.data)[s] != 0) return;
    segStep(k, limit, mask, finished, s, 0.125 * ((static_cast<const double*>(k.data)[s] >= 4.0 ? 1 : 0) + 1));
}

extern "C" __global__ void dgSweep(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle map,
                                   ScalarHandle live, long long base, long long count, long long nSamples) {
    (void)nSamples;
    dgSweepBody(k, limit, mask, finished, map, live, base, count);
}

BOUNDED sgCls64(ScalarHandle limit, ScalarHandle cls, long long base, long long count, long long nSamples) {
    STATED_BLOCK_ONLY
    (void)nSamples;
    sgClassify<long long>(limit, cls, base, count);
}
BOUNDED sgK0_64(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets, long long base,
                long long count, long long nSamples) {
    STATED_BLOCK_ONLY
    (void)base; (void)nSamples;
    sgBranch(0, k, limit, mask, finished, offsets, count);
}
BOUNDED sgK1_64(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets, long long base,
                long long count, long long nSamples) {
    STATED_BLOCK_ONLY
    (void)base; (void)nSamples;
    sgBranch(1, k, limit, mask, finished, offsets, count);
}
BOUNDED dgK0_64(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets, ScalarHandle cls,
                ScalarHandle stale, ScalarHandle pos, long long base, long long count, long long nSamples) {
    STATED_BLOCK_ONLY
    (void)base; (void)nSamples;
    dgBranch<long long>(0, k, limit, mask, finished, offsets, cls, stale, pos, count);
}
BOUNDED dgK1_64(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets, ScalarHandle cls,
                ScalarHandle stale, ScalarHandle pos, long long base, long long count, long long nSamples) {
    STATED_BLOCK_ONLY
    (void)base; (void)nSamples;
    dgBranch<long long>(1, k, limit, mask, finished, offsets, cls, stale, pos, count);
}
BOUNDED dgSweep64(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle map, ScalarHandle live,
                  long long base, long long count, long long nSamples) {
    STATED_BLOCK_ONLY
    (void)nSamples;
    dgSweepBody(k, limit, mask, finished, map, live, base, count);
}

extern "C" __global__ void dgf(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, long long base,
                               long long count, long long nSamples) {
    SEG_HEAD(base + flat)
    (void)nSamples;
    if (static_cast<char*>(mask.data)[i] != 0) return;
    segStep(k, limit, mask, finished, i, 0.125 * ((static_cast<const double*>(k.data)[i] >= 4.0 ? 1 : 0) + 1));
}

// The AUTO group "dsga" (test/fixture_unit.c's "sga"): slots k, limit, mask, finished, then offsets or mix (4) and how (5); a step adds 1 to how
// in a branch unit and 1000 in the fused unit. Its classify unit is sgCls.
__device__ static void sgaBranch(int j, ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,
                                 ScalarHandle how, long long count) {
    const long long* off = static_cast<const long long*>(offsets.data);
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = off[j] + flat;
    if (i >= off[j + 1] || static_cast<char*>(mask.data)[i] != 0) return;
    static_cast<double*>(how.data)[i] += 1.0;
    segStep(k, limit, mask, finished, i, j + 1.0);
}

extern "C" __global__ void sgaK0(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,
                                 ScalarHandle how, long long base, long long count, long long nSamples) { (void)base; (void)nSamples; sgaBranch(0, k, limit, mask, finished, offsets, how, count); }
extern "C" __global__ void sgaK1(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle offsets,
                                 ScalarHandle how, long long base, long long count, long long nSamples) { (void)base; (void)nSamples; sgaBranch(1, k, limit, mask, finished, offsets, how, count); }

extern "C" __global__ void sga(ScalarHandle k, ScalarHandle limit, ScalarHandle mask, ScalarHandle finished, ScalarHandle mix, ScalarHandle how,
                               long long base, long long count, long long nSamples) {
    SEG_HEAD(base + flat)
    (void)nSamples;
    if (static_cast<char*>(mask.data)[i] != 0) return;
    const double l = static_cast<const double*>(limit.data)[i];
    atomicAdd(static_cast<unsigned*>(mix.data) + (l >= 6.0 ? 1 : 0), 1u);
    static_cast<double*>(how.data)[i] += 1000.0;
    segStep(k, limit, mask, finished, i, l >= 6.0 ? 2.0 : 1.0);
}

// dscat / dscatp: acc[idx[i]] += val[i] * tbl[jdx[i]] with a data-indexed zeroed PLANE_OUT write (acc) and table read (tbl). dscat is the CHECKED build: an
// index outside its slot's length skips the sample and claims the fault cell with one atomic compare-and-swap of cell 0 (the slot), the winner writing
// cell 1 (the index), as the lowering will emit it; dscatp is the same unit built unchecked.
__device__ inline void scat_claim(ScalarHandle fault, long long slot, long long index) {
    auto* cell = static_cast<unsigned long long*>(fault.data);
    if (atomicCAS(cell, static_cast<unsigned long long>(-1LL), static_cast<unsigned long long>(slot)) == static_cast<unsigned long long>(-1LL))
        cell[1] = static_cast<unsigned long long>(index);
}

template <bool Checked>
__device__ inline void scat_body(ScalarHandle idx, ScalarHandle jdx, ScalarHandle val, ScalarHandle acc, ScalarHandle tbl, ScalarHandle fault, long long base,
                                 long long count) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    const long long k = static_cast<const int*>(idx.data)[i], j = static_cast<const int*>(jdx.data)[i];
    if (Checked && (k < 0 || k >= static_cast<long long>(acc.samples))) { scat_claim(fault, 3, k); return; }
    if (Checked && (j < 0 || j >= static_cast<long long>(tbl.samples))) { scat_claim(fault, 4, j); return; }
    static_cast<double*>(acc.data)[k] += static_cast<const double*>(val.data)[i] * static_cast<const double*>(tbl.data)[j];
}

extern "C" __global__ void dscat(ScalarHandle idx, ScalarHandle jdx, ScalarHandle val, ScalarHandle acc, ScalarHandle tbl, ScalarHandle fault, long long base,
                                 long long count, long long nSamples) {
    (void)nSamples;
    scat_body<true>(idx, jdx, val, acc, tbl, fault, base, count);
}

extern "C" __global__ void dscatp(ScalarHandle idx, ScalarHandle jdx, ScalarHandle val, ScalarHandle acc, ScalarHandle tbl, long long base,
                                  long long count, long long nSamples) {
    (void)nSamples;
    const ScalarHandle none{};
    scat_body<false>(idx, jdx, val, acc, tbl, none, base, count);
}

// dpall, dpallf: the row of 4 samples a live sample leads holds the sum (tot, no compensation), min and max of the row's live samples.
template <class T>
__device__ void prefix_row(ScalarHandle tot, ScalarHandle comp, ScalarHandle mn, ScalarHandle mx, ScalarHandle x, ScalarHandle cnt,
                           long long base, long long count, long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    const long long live = static_cast<long long>(*static_cast<const unsigned*>(cnt.data));
    if (i % 4 != 0 || i >= live) return;
    const T* xs = static_cast<const T*>(x.data);
    T sum = 0, lo = xs[i], hi = xs[i];
    for (long long j = i; j < i + 4 && j < live && j < nSamples; ++j) {
        sum += xs[j];
        lo = xs[j] < lo ? xs[j] : lo;
        hi = xs[j] > hi ? xs[j] : hi;
    }
    static_cast<T*>(tot.data)[i / 4] = sum;
    static_cast<T*>(comp.data)[i / 4] = 0;
    static_cast<T*>(mn.data)[i / 4] = lo;
    static_cast<T*>(mx.data)[i / 4] = hi;
}

extern "C" __global__ void dpall(ScalarHandle tot, ScalarHandle comp, ScalarHandle mn, ScalarHandle mx, ScalarHandle x,
                                 ScalarHandle cnt, long long base, long long count, long long nSamples) {
    prefix_row<double>(tot, comp, mn, mx, x, cnt, base, count, nSamples);
}

extern "C" __global__ void dpallf(ScalarHandle tot, ScalarHandle comp, ScalarHandle mn, ScalarHandle mx, ScalarHandle x,
                                  ScalarHandle cnt, long long base, long long count, long long nSamples) {
    prefix_row<float>(tot, comp, mn, mx, x, cnt, base, count, nSamples);
}

// dpallb: the banded twin. A sum row is a partial of four floats (hi, lo, tail, error) holding the sum of the small integers ik;
// the min and max rows copy the 8-byte cells of the first and last live sample of the row (x rises along a row).
extern "C" __global__ void dpallb(ScalarHandle tot, ScalarHandle comp, ScalarHandle mn, ScalarHandle mx, ScalarHandle x,
                                  ScalarHandle ik, ScalarHandle cnt, long long base, long long count, long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    const long long live = static_cast<long long>(*static_cast<const unsigned*>(cnt.data));
    (void)comp;
    if (i % 4 != 0 || i >= live) return;
    float sum = 0.0f;
    long long last = i;
    for (long long j = i; j < i + 4 && j < live && j < nSamples; ++j) {
        sum += static_cast<float>(static_cast<const int*>(ik.data)[j]);
        last = j;
    }
    float* partial = static_cast<float*>(tot.data) + 4 * (i / 4);
    partial[0] = sum;
    partial[1] = partial[2] = partial[3] = 0.0f;
    const unsigned long long* cells = static_cast<const unsigned long long*>(x.data);
    static_cast<unsigned long long*>(mn.data)[i / 4] = cells[i];
    static_cast<unsigned long long*>(mx.data)[i / 4] = cells[last];
}

// dteam: a team of 32 lanes; its first thread writes cross = 2 x over the block's lanes.
extern "C" __global__ void dteam(ScalarHandle x, ScalarHandle cross, long long base, long long count, long long nSamples) {
    (void)base;
    (void)count;
    if (threadIdx.x != 0) return;
    const long long first = 32ll * blockIdx.x;
    for (long long j = first; j < first + 32 && j < nSamples; ++j)
        static_cast<double*>(cross.data)[j] = 2.0 * static_cast<const double*>(x.data)[j];
}

// donca: y = 2 x over the range.
extern "C" __global__ void donca(ScalarHandle y, ScalarHandle x, long long base, long long count, long long nSamples) {
    (void)nSamples;
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    static_cast<double*>(y.data)[base + flat] = 2.0 * static_cast<const double*>(x.data)[base + flat];
}

// doncb: a stage that runs once, one lane over the range (0, 1): t[0] = the sample count + 100, whatever the count.
extern "C" __global__ void doncb(ScalarHandle t, long long base, long long count, long long nSamples) {
    if (base != 0 || count != 1) return;
    static_cast<double*>(t.data)[0] = static_cast<double>(nSamples) + 100.0;
}

// dsum: the row of 4 samples a sample leads holds the sum of cross over the row (tot, no compensation).
extern "C" __global__ void dsum(ScalarHandle tot, ScalarHandle comp, ScalarHandle cross, long long base, long long count,
                                long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    if (i % 4 != 0) return;
    double sum = 0.0;
    for (long long j = i; j < i + 4 && j < nSamples; ++j) sum += static_cast<const double*>(cross.data)[j];
    static_cast<double*>(tot.data)[i / 4] = sum;
    static_cast<double*>(comp.data)[i / 4] = 0.0;
}

// dtread: y = cross + the folded cell tot, and acc += x with 0.5 into its companion; the fold: acc += comp, comp = 0.125.
extern "C" __global__ void dtread(ScalarHandle acc, ScalarHandle comp, ScalarHandle x, ScalarHandle cross, ScalarHandle tot,
                                  ScalarHandle y, long long base, long long count, long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    (void)nSamples;
    static_cast<double*>(acc.data)[i] += static_cast<const double*>(x.data)[i];
    static_cast<double*>(comp.data)[i] += 0.5;
    static_cast<double*>(y.data)[i] = static_cast<const double*>(cross.data)[i] + static_cast<const double*>(tot.data)[0];
}

extern "C" __global__ void dtread__fold(ScalarHandle acc, ScalarHandle comp, ScalarHandle x, ScalarHandle cross, ScalarHandle tot,
                                        ScalarHandle y, long long base, long long count, long long nSamples) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    (void)x;
    (void)cross;
    (void)tot;
    (void)y;
    (void)nSamples;
    static_cast<double*>(acc.data)[i] += static_cast<double*>(comp.data)[i];
    static_cast<double*>(comp.data)[i] = 0.125;
}

// dord: an ordered scatter of one chunk per block: o[key] += v in sample order; key -1 is skipped, another key outside the cells of o
// drops the add and sets flag 1.
extern "C" __global__ void dord(ScalarHandle o, ScalarHandle key, ScalarHandle v, ScalarHandle status, long long base,
                                long long chunks, long long nSamples) {
    (void)base;
    if (threadIdx.x != 0) return;
    const long long cells = static_cast<long long>(o.samples);
    for (long long j = nSamples * blockIdx.x / chunks; j < nSamples * (blockIdx.x + 1) / chunks; ++j) {
        const int k = static_cast<const int*>(key.data)[j];
        if (k == -1) continue;
        if (k < 0 || k >= cells) {
            static_cast<int*>(status.data)[1] = 1;
            continue;
        }
        static_cast<double*>(o.data)[k] += static_cast<const double*>(v.data)[j];
    }
}

// dwinw: the team stage of "dwin32" / "dwin64": each sample offers its number to the winner of its key (x read as an
// integer, keys 0 to 3); the least number wins. A plane refilled with anything but all ones keeps that value where no sample won.
template <typename WordT>
__device__ void winScatter(ScalarHandle x, ScalarHandle win, long long nSamples) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nSamples) return;
    const long long key = static_cast<long long>(static_cast<const double*>(x.data)[i]);
    if (key >= 0 && key < 4) atomicMin(static_cast<WordT*>(win.data) + key, static_cast<WordT>(i));
}

// dwinr: the sample stage: y[i] is the winner of key i % 4, -1 where the plane holds all ones (no sample won).
template <typename WordT>
__device__ void winRead(ScalarHandle y, ScalarHandle win, long long base, long long count) {
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    const long long i = base + flat;
    const WordT w = static_cast<const WordT*>(win.data)[i % 4];
    static_cast<double*>(y.data)[i] = w == static_cast<WordT>(~WordT{ 0 }) ? -1.0 : static_cast<double>(w);
}

extern "C" __global__ void dwinw32(ScalarHandle x, ScalarHandle win, long long base, long long count, long long nSamples) {
    (void)base, (void)count;
    winScatter<unsigned>(x, win, nSamples);
}
extern "C" __global__ void dwinw64(ScalarHandle x, ScalarHandle win, long long base, long long count, long long nSamples) {
    (void)base, (void)count;
    winScatter<unsigned long long>(x, win, nSamples);
}
extern "C" __global__ void dwinr32(ScalarHandle y, ScalarHandle win, long long base, long long count, long long nSamples) {
    (void)nSamples;
    winRead<unsigned>(y, win, base, count);
}
extern "C" __global__ void dwinr64(ScalarHandle y, ScalarHandle win, long long base, long long count, long long nSamples) {
    (void)nSamples;
    winRead<unsigned long long>(y, win, base, count);
}

// dfillr: the sample stage of "dfill": y[i] = f[i % 4], the team plane refilled with 3.0 at the start of every run.
extern "C" __global__ void dfillr(ScalarHandle y, ScalarHandle f, long long base, long long count, long long nSamples) {
    (void)nSamples;
    const long long flat = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (flat >= count) return;
    static_cast<double*>(y.data)[base + flat] = static_cast<const double*>(f.data)[(base + flat) % 4];
}

// dfillw: the once stage of "dfill": overwrites the plane with -7, so a run that skipped the refill would read -7.
extern "C" __global__ void dfillw(ScalarHandle f, long long base, long long count, long long nSamples) {
    (void)nSamples;
    if (base != 0 || count != 1) return;
    for (int k = 0; k < 4; ++k) static_cast<double*>(f.data)[k] = -7.0;
}
