// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file WarpShuffle.h
 * @brief Warp-shuffle transport generic over the reduction/scan operand type.
 *
 * CUDA's `__shfl_*_sync` intrinsics cover built-in scalars only. The values of
 * the emulated precision's folds (`aether::emulated::SumFold::Value`, and the
 * value `MaxFold` and `MinFold` share) move through the fold's own
 * `shuffle_down`, `shuffle_up` and `shuffle_xor`, which move a whole value bit
 * for bit; every other type moves through the intrinsic itself.
 */

#include <type_traits>

#include <aether/emulated.h>

#ifndef EAGLE_CPU_ONLY

namespace eagle {
namespace cuda {

/** @brief `__shfl_down_sync` for any reduction operand type. */
template<typename T>
AETHER_DEVICE() inline T shflDown(unsigned int mask, T val, unsigned int offset)
{
    if constexpr (std::is_same_v<T, aether::emulated::SumFold::Value>) {
        return aether::emulated::SumFold::shuffle_down(mask, val, offset);
    } else if constexpr (std::is_same_v<T, aether::emulated::MaxFold::Value>) {
        return aether::emulated::MaxFold::shuffle_down(mask, val, offset);
    } else {
        return __shfl_down_sync(mask, val, offset);
    }
}

/** @brief `__shfl_up_sync` twin (inclusive-scan warp stage). */
template<typename T>
AETHER_DEVICE() inline T shflUp(unsigned int mask, T val, unsigned int offset)
{
    if constexpr (std::is_same_v<T, aether::emulated::SumFold::Value>) {
        return aether::emulated::SumFold::shuffle_up(mask, val, offset);
    } else if constexpr (std::is_same_v<T, aether::emulated::MaxFold::Value>) {
        return aether::emulated::MaxFold::shuffle_up(mask, val, offset);
    } else {
        return __shfl_up_sync(mask, val, offset);
    }
}

/** @brief `__shfl_xor_sync` twin (butterfly warp reduce). */
template<typename T>
AETHER_DEVICE() inline T shflXor(unsigned int mask, T val, int laneMask)
{
    if constexpr (std::is_same_v<T, aether::emulated::SumFold::Value>) {
        return aether::emulated::SumFold::shuffle_xor(mask, val, laneMask);
    } else if constexpr (std::is_same_v<T, aether::emulated::MaxFold::Value>) {
        return aether::emulated::MaxFold::shuffle_xor(mask, val, laneMask);
    } else {
        return __shfl_xor_sync(mask, val, laneMask);
    }
}

} // namespace cuda
} // namespace eagle

#endif // EAGLE_CPU_ONLY
