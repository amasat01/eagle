// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// Fused or split? The pure rule that picks how a K-way dispatch group runs.
//
//   switch     one kernel; each sample runs its own branch inline. Always
//              correct, and the default.
//   segmented  samples are sorted into K runs by branch and each run executes
//              one branch alone, so no lane pays for a branch it does not take.
//   unpriced   a branch holds a loop whose trip count is not known, so the
//              counts are no price: the group stays a switch and is not looked
//              at.
//
// The rule compares the predicted time of the two over the branch mix actually
// seen (`Mix`) and the structural cost of each branch (`CostVector`, counted
// from the kernel's IR). It enters `segmented` when the predicted gain reaches
// ENTER_GAIN and leaves it when the gain falls under LEAVE_GAIN; in between it
// keeps what it has, so a mix hovering at the threshold does not flip every
// time it is looked at. Everything here is plain arithmetic: no allocation, no
// state beyond the arguments, identical on host and device builds.
#pragma once

#include "eagle/DeviceProps.h"
#include "eagle/policy/Residency.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace eagle {
namespace policy {

/** @brief Most branches one dispatch group may have. */
inline constexpr int MAX_BRANCHES = 16;
/** @brief Switch to `segmented` once the predicted gain reaches this. */
inline constexpr double ENTER_GAIN = 1.15;
/** @brief Fall back to `switch` once the predicted gain drops below this. */
inline constexpr double LEAVE_GAIN = 1.05;
/** @brief Steps between two looks at the mix. */
inline constexpr int DECISION_EVERY = 16;
/** @brief Lanes that run in lockstep on a device. */
inline constexpr int WARP_LANES = 32;

// Host compute is the slower of two limits: the throughput of the operations
// (`ops / rate`) and the dependent chain through them (`chain * chainSeconds`):
// a core cannot start an operation before the one it reads has finished, so work
// that is one long chain runs at the latency of its operations however many
// there are. A loop over samples the compiler vectorises runs its operations
// `vectorWidth` times faster and hides the chain across its lanes, so it pays none;
// one it leaves scalar pays the chain in full.
//
// The weights are rows of the door's row table, picked by the machine class (see weightRowIndex); the host rows were fitted by
// benchmarks/reproduce/fit_profile.py to the calibration of a 4-core Xeon W-2125 (relative RMS 0.19 over the isolated groups). The device
// built-in row is a conservative prior until a device calibration fits within 0.20.
/// Warps per SM above which the issue pipe stays busy: a kernel resident in fewer runs the lanes slower.
/// 8 is the knee measured on a P2000 (1:32 FP64 rate).
inline constexpr int ISSUE_KNEE_WARPS = 8;

/** @brief How a K-way dispatch group runs: Switch (one fused kernel, each sample runs its own branch), Segmented (samples are grouped by branch and each group runs alone) or Unpriced (a branch has a loop of unknown trip count, so the group stays a switch). */
enum class Policy { Switch, Segmented, Unpriced };
/** @brief Where a dispatch group runs: Host or Device. */
enum class Target { Host, Device };

/** @brief Work of one branch, per sample: counts of operations by class. */
struct BranchCost {
    double arith32 = 0;    ///< add/mul/compare/select ... on 32-bit or integer values
    double arith64 = 0;    ///< the same on 64-bit floats
    double special32 = 0;  ///< transcendental / library calls on 32-bit values
    double special64 = 0;  ///< the same on 64-bit floats
    double loads = 0;      ///< plane elements read
    double gathers = 0;    ///< indexed (scattered) plane reads
    double chain32 = 0;         ///< longest dependent path of arith32 ops
    double chain64 = 0;         ///< the same for arith64
    double chainSpecial32 = 0;  ///< dependent special32 ops on that path
    double chainSpecial64 = 0;  ///< the same for special64
    bool vectorised = false;    ///< a host loop over samples running only this branch is vectorised
    /// plane elements written; negative: not counted, and every plane read is taken to be written too
    double stores = -1;
    /// the counts leave out a loop whose trip count is a run-time value with no
    /// stated maximum: they are not a price
    bool unpriced = false;
};

/** @brief The branches of one dispatch group, as counted from its IR. */
struct CostVector {
    /// Number of branches of the dispatch group; the first ``count`` entries of
    /// ``branch`` are used.
    int count = 0;
    /// The fused host loop is vectorised: it evaluates every branch and selects,
    /// so it costs the sum of the branches whatever the mix (and its chain is the
    /// longest branch's: the branches are independent). Otherwise it is a scalar
    /// switch that runs each sample's own branch.
    bool fusedVectorised = false;
    int regsPerThread = 0;  ///< registers the compiled kernel needs per thread; 0 when unknown (full rate)
    /// Work of each branch per sample, indexed by branch.
    std::array<BranchCost, MAX_BRANCHES> branch{};
};

/** @brief Whether every branch of @p cost is priced: a group with an unpriced
 * branch is not looked at. */
inline bool priced(const CostVector& cost)
{
    return std::none_of(cost.branch.begin(), cost.branch.begin() + cost.count,
        [](const BranchCost& b) { return b.unpriced; });
}

/** @brief How many samples took each branch (exact integer counts), and the run around them. */
struct Mix {
    /// Number of samples that took each branch, indexed by branch.
    std::array<std::int64_t, MAX_BRANCHES> counts{};
    std::int64_t fusedSteps = 1;      ///< steps one fused launch covers; the split path launches per step
    std::int64_t remainingSteps = DECISION_EVERY;  ///< steps left to pay one class sort over
    double mixed32 = -1;              ///< measured fraction of 32-lane groups holding two or more
                                      ///< branches; negative when unmeasured (the iid prior is used)

    /** @brief Samples counted over the first @p branches branches. */
    std::int64_t total(int branches) const {
        std::int64_t sum = 0;
        for (int j = 0; j < branches; ++j) sum += counts[j];
        return sum;
    }
};

/** @brief Per-target constants; the built-in rows of the door hold the numbers. */
struct Weights {
    /// Where the weights apply: the host or the device.
    Target target = Target::Host;
    double arith32 = 1;       ///< one 32-bit operation, in 64-bit operations
    double special32 = 20;    ///< one 32-bit transcendental, in 64-bit operations
    double special64 = 20;    ///< one 64-bit transcendental, in 64-bit operations
    double elemBytes = 8;     ///< bytes of one plane element
    double launchSeconds = 5e-6;          ///< device: one kernel launch / host: one team barrier
    double splitSeconds = 0;              ///< per sample, per split step: run bounds, guard, skipped lanes
    double sortSeconds = 0;               ///< per sample: one class sort
    double laneRate = 0;                  ///< 64-bit operations per second; 0 takes half the device's
                                          ///< peak single-precision flop rate (an FMA is two flops)
    double memoryRate = 0;                ///< bytes per second; 0 takes the device's peak
    double cacheBytes = 0;                ///< cache that holds a gathered plane; 0 treats every gather as memory
    double cacheRatio = 4;                ///< a gather served from that cache runs this much faster
    double chainSeconds = 0;              ///< host: one dependent operation, across all cores; 0 ignores chains
    double vectorWidth = 1;               ///< host: speed-up of a vectorised loop over a scalar one
};

/** @brief What the rule remembers between two looks. */
struct HysteresisState {
    /// The path the rule chose at its last decision.
    Policy current = Policy::Switch;
    /// Steps run since the last decision; reset to 0 when the next decision is
    /// due.
    int sinceDecision = 0;
};

/** @brief One row of the door's EG_WEIGHT_ROWS. */
struct WeightRow {
    int target, /**< Target of the class, as an integer */
        vendor, /**< vendor of the class; 0 in the built-in row */
        family, /**< family of the class; 0 in the built-in row */
        model;  /**< model of the class; 0 in the built-in row */
    double arith32, /**< as Weights::arith32 */
        special32, /**< as Weights::special32 */
        special64, /**< as Weights::special64 */
        launchSeconds, /**< as Weights::launchSeconds */
        splitSeconds, /**< as Weights::splitSeconds */
        sortSeconds, /**< as Weights::sortSeconds */
        laneRatePerCore, /**< 64-bit operations per second of one physical core */
        memoryRate, /**< as Weights::memoryRate */
        cacheRatio, /**< as Weights::cacheRatio */
        chainSecondsPerCore, /**< seconds of one dependent operation on one core */
        vectorWidth; /**< as Weights::vectorWidth */
};

/** @brief The row of the class (@p vendor, @p family, @p model) of @p target among @p rows, or -1 for the built-in row: an unknown class takes it, nothing
 *         nearer, and a row of the other target never answers. The table is an argument so a test can pass its own. */
inline int weightRowIndex(const WeightRow* rows, int count, Target target, int vendor, int family, int model) {
    for (int i = 0; i < count; ++i) {
        const WeightRow& r = rows[i];
        if (r.target == static_cast<int>(target) && (r.vendor || r.family || r.model) && r.vendor == vendor && r.family == family && r.model == model)
            return i;
    }
    return -1;
}

/** @brief One row of the door's EG_GEMM_ROUTE_ROWS. */
struct GemmRouteRow {
    int target, /**< Target of the class, as an integer; only the device is valid */
        family, /**< device family; the built-in row of the width has family 0 and model 0 */
        model, /**< device model; the built-in row of the width has family 0 and model 0 */
        dtypeBits, /**< element width in bits, 32 or 64 */
        route; /**< 0 for the direct route, 1 for the gemm route */
};

/** @brief What is wrong with the route table @p rows (nullptr: nothing): a row that is not device, 32 or 64 bits, route 0 or 1; two rows of one
 *         class and width; a width with no built-in row (class all zero). A table that fails must not route. */
inline const char* gemmRouteRowsFault(const GemmRouteRow* rows, int count) {
    for (const int bits : { 32, 64 }) {
        bool builtin = false;
        for (int i = 0; i < count; ++i) builtin = builtin || (rows[i].dtypeBits == bits && !rows[i].family && !rows[i].model);
        if (!builtin) return "EG_GEMM_ROUTE_ROWS: a float width has no built-in row (family 0, model 0)";
    }
    for (int i = 0; i < count; ++i) {
        const GemmRouteRow& r = rows[i];
        if (r.target != 1 || (r.dtypeBits != 32 && r.dtypeBits != 64) || (r.route != 0 && r.route != 1))
            return "EG_GEMM_ROUTE_ROWS: a row is not device (target 1), 32 or 64 bits, route 0 or 1";
        for (int j = 0; j < i; ++j)
            if (rows[j].family == r.family && rows[j].model == r.model && rows[j].dtypeBits == r.dtypeBits)
                return "EG_GEMM_ROUTE_ROWS: two rows have one class and width";
    }
    return nullptr;
}

/** @brief The route (0 direct, 1 gemm) of the device class (@p family, @p model) at @p bits among the valid @p rows: its own row, else the built-in
 *         row of the width (an unknown class takes it, nothing nearer; the all-zero class is never looked up as a class). The table is an
 *         argument so a test can pass its own. */
inline int gemmRoute(const GemmRouteRow* rows, int count, int family, int model, int bits) {
    int builtin = 1;
    for (int i = 0; i < count; ++i) {
        const GemmRouteRow& r = rows[i];
        if (r.dtypeBits != bits) continue;
        if (!r.family && !r.model) builtin = r.route;
        else if (r.family == family && r.model == model) return r.route;
    }
    return builtin;
}

/** @brief The facts of the live machine a row does not hold: physical cores (host; 1 on a device) and the bytes of cache a gathered plane may sit in. */
struct Machine {
    /// Number of physical cores of the host; 1 on a device.
    double physicalCores = 1;
    /// Bytes of cache in which a gathered plane may sit.
    double cacheBytes = 0;
};

/** @brief The weights of @p row on @p machine: the per-core rates scaled by the physical cores. */
inline Weights weightsOfRow(const WeightRow& row, const Machine& machine) {
    Weights w;
    w.target = static_cast<Target>(row.target);
    w.arith32 = row.arith32;
    w.special32 = row.special32;
    w.special64 = row.special64;
    w.launchSeconds = row.launchSeconds;
    w.splitSeconds = row.splitSeconds;
    w.sortSeconds = row.sortSeconds;
    w.laneRate = row.laneRatePerCore * machine.physicalCores;
    w.memoryRate = row.memoryRate;
    w.cacheBytes = machine.cacheBytes;
    w.cacheRatio = row.cacheRatio;
    w.chainSeconds = row.chainSecondsPerCore / machine.physicalCores;
    w.vectorWidth = row.vectorWidth;
    return w;
}

namespace detail {

/** @brief What one branch costs one sample, per step: lane operations, dependent-chain seconds, state bytes, gathered bytes. */
struct Work { double ops; double chain; double stateBytes; double gatherBytes; };

/** @brief Speed-up of a host loop that is @p vectorised; a device (and a scalar loop) has none. */
inline double hostWidth(bool vectorised, const Weights& w) {
    return (w.target == Target::Host && vectorised) ? std::max(w.vectorWidth, 1.0) : 1.0;
}

inline Work branchWork(const BranchCost& b, const Weights& w, const DeviceProps& props, bool vectorised) {
    // A 64-bit op costs fp64_ratio plain ones on a device; a host core has no such penalty.
    const double wide = (w.target == Target::Device && props.fp64_ratio > 1.0) ? props.fp64_ratio : 1.0;
    const double width = hostWidth(vectorised, w);
    const double path = b.chain32 + b.chain64 + b.chainSpecial32 * w.special32 + b.chainSpecial64 * w.special64;
    return { (b.arith32 * w.arith32 + b.arith64 * wide + b.special32 * w.special32 + b.special64 * w.special64 * wide) / width,
             // A vectorised loop overlaps the chain across its lanes; a scalar one pays it in full.
             (w.target == Target::Host && !vectorised) ? path * w.chainSeconds : 0.0,
             // Planes read are read once; planes written are written once (an uncounted write count
             // assumes every plane read is also written).
             (b.stores < 0.0 ? 2.0 * b.loads : b.loads + b.stores) * w.elemBytes,
             b.gathers * w.elemBytes };
}

/** @brief Lane operations per second: the configured rate, slowed when too few warps are resident. */
inline double laneRate(const CostVector& cost, const DeviceProps& props, const Weights& w) {
    double rate = w.laneRate > 0.0 ? w.laneRate : 0.5 * props.peak_flops_sp;
    if (w.target == Target::Device && cost.regsPerThread > 0) {
        const ResidencyDevice dev{ props.cc_major, props.cc_minor, props.regs_per_sm, 0 };
        const int warps = residentWarps(dev, cost.regsPerThread);
        if (warps > 0 && warps < ISSUE_KNEE_WARPS) rate *= static_cast<double>(warps) / ISSUE_KNEE_WARPS;
    }
    return rate;
}

/** @brief Seconds per byte of state traffic and of gathered traffic over @p n samples. */
struct ByteRates { double state; double gather; };

inline ByteRates byteRates(double n, const DeviceProps& props, const Weights& w) {
    const double memory = w.memoryRate > 0.0 ? w.memoryRate : props.peak_bytes_per_s;
    if (memory <= 0.0) return { 0.0, 0.0 };
    const bool cached = w.cacheBytes > 0.0 && n * w.elemBytes <= w.cacheBytes;
    return { 1.0 / memory, 1.0 / (cached ? memory * w.cacheRatio : memory) };
}

/** @brief One launch over @p n samples: the slowest of its arithmetic, its dependent chain and its memory traffic, plus the launch. */
inline double launchSeconds(double n, const Work& work, double rate, const ByteRates& bytes, double launch) {
    const double compute = rate > 0.0 ? n * work.ops / rate : 0.0;
    const double traffic = n * (work.stateBytes * bytes.state + work.gatherBytes * bytes.gather);
    return std::max({ compute, n * work.chain, traffic }) + launch;
}

}  // namespace detail

/**
 * @brief Share of 32-lane groups that execute branch @p j, taken by a share
 *        @p p of the samples: a group runs every branch any of its lanes takes.
 *
 * With a measured mixed-group share `m`, the mixed groups are taken to run
 * every branch and the pure ones to split as the samples do; without one,
 * lanes are drawn independently: `1 - (1 - p)^32`.
 */
inline double warpShare(double p, double mixed32) {
    if (p <= 0.0) return 0.0;
    if (mixed32 < 0.0) return 1.0 - std::pow(1.0 - p, WARP_LANES);
    return std::min(1.0, p * (1.0 - mixed32) + mixed32);
}

/** @brief Seconds per step of the two paths for one mix. */
struct PathSeconds { /** Seconds per step of the fused path. */ double fused; /** Seconds per step of the split path. */ double split; };

/**
 * @brief Predicted seconds per step of the fused `switch` kernel and of the
 *        split one for this mix.
 *
 * A launch takes the slowest of its arithmetic, its dependent chain (host only) and
 * its memory traffic, plus the launch itself. Per sample and step, in lane operations and bytes:
 * - fused: one kernel of `fusedSteps` steps. Its carried planes are read and
 *   written once per launch, so their traffic is divided by `fusedSteps`;
 *   gathered reads cost every step, at memory speed or, when the gathered plane
 *   fits the cache, at the cache's. On a device a 32-lane group pays for every
 *   branch any of its lanes takes (warpShare); a vectorised host loop
 *   evaluates every branch and selects, so it costs the sum whatever the mix; a
 *   scalar one runs each sample's own branch.
 * - split: one launch per branch over its own samples, every step, state
 *   traffic included, plus `splitSeconds` per sample and one class sort paid
 *   over the remaining steps.
 * The lane rate is the device's, slowed when the kernel's registers leave fewer
 * than ISSUE_KNEE_WARPS warps resident.
 *
 * @return both zero when the mix is empty
 */
inline PathSeconds predictedSeconds(const CostVector& cost, const Mix& mix, const DeviceProps& props,
                                    const Weights& w) {
    if (cost.count < 2 || cost.count > MAX_BRANCHES)
        throw std::invalid_argument("predictedSeconds: a dispatch group has 2 to 16 branches");
    const std::int64_t total = mix.total(cost.count);
    if (total <= 0) return { 0.0, 0.0 };

    const double n = static_cast<double>(total);
    const double fusedSteps = static_cast<double>(std::max<std::int64_t>(mix.fusedSteps, 1));
    const double remaining = static_cast<double>(std::max<std::int64_t>(mix.remainingSteps, 1));
    const double rate = detail::laneRate(cost, props, w);
    const detail::ByteRates bytes = detail::byteRates(n, props, w);

    detail::Work fused{ 0, 0, 0, 0 };
    double split = n * (w.splitSeconds + w.sortSeconds / remaining);
    for (int j = 0; j < cost.count; ++j) {
        const double p = static_cast<double>(mix.counts[j]) / static_cast<double>(total);
        const detail::Work work = detail::branchWork(cost.branch[j], w, props, cost.branch[j].vectorised);
        // The fused loop has one width for every branch: its own flag, not the branch's.
        const detail::Work inFused = detail::branchWork(cost.branch[j], w, props, cost.fusedVectorised);
        const double share = w.target == Target::Device ? warpShare(p, mix.mixed32)
                           : cost.fusedVectorised ? 1.0 : p;
        fused.ops += share * inFused.ops;
        fused.chain = cost.fusedVectorised ? std::max(fused.chain, inFused.chain) : fused.chain + share * inFused.chain;
        fused.stateBytes += share * inFused.stateBytes;
        fused.gatherBytes += share * inFused.gatherBytes;
        const detail::ByteRates own = detail::byteRates(p * n, props, w);
        split += detail::launchSeconds(p * n, work, rate, own, w.launchSeconds);
    }
    fused.stateBytes /= fusedSteps;
    const double fusedTime = detail::launchSeconds(n, fused, rate, bytes, 0.0)
                           + w.launchSeconds / fusedSteps;
    return { fusedTime, split };
}

/**
 * @brief Predicted time of the fused `switch` kernel over the split one for
 *        this mix (see predictedSeconds); above 1 the split wins.
 *
 * @return 1 when the mix is empty (nothing to compare)
 */
inline double predictedGain(const CostVector& cost, const Mix& mix, const DeviceProps& props,
                            const Weights& w) {
    const PathSeconds t = predictedSeconds(cost, mix, props, w);
    return t.split > 0.0 ? t.fused / t.split : 1.0;
}

/** @brief The band: enter at ENTER_GAIN, leave under LEAVE_GAIN, otherwise keep @p current. */
inline Policy decide(double gain, Policy current) {
    if (gain >= ENTER_GAIN) return Policy::Segmented;
    if (gain < LEAVE_GAIN) return Policy::Switch;
    return current;
}

/** @brief The policy for this mix: `predictedGain` through the hysteresis band
 *         (an empty mix says nothing, so the current policy stays); a group
 *         that is not priced is Unpriced whatever the mix. */
inline Policy resolve(const CostVector& cost, const Mix& mix, const DeviceProps& props,
                      const Weights& w, const HysteresisState& state) {
    if (!priced(cost))
        return Policy::Unpriced;
    if (mix.total(cost.count) <= 0) return state.current;
    return decide(predictedGain(cost, mix, props, w), state.current);
}

/**
 * @brief Count @p steps more steps; true when it is time to look at the mix
 *        again (every DECISION_EVERY steps), restarting the count.
 */
inline bool due(HysteresisState& state, int steps = 1) {
    state.sinceDecision += steps;
    if (state.sinceDecision < DECISION_EVERY) return false;
    state.sinceDecision = 0;
    return true;
}

}  // namespace policy
}  // namespace eagle
