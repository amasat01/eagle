// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "eagle/typedefs.h"
#include "eagle/util/DeviceError.h"
#include "eagle/util/log.h"
#include "eagle/util/throw.h"
#include <deque>
#include <list>

#ifndef EAGLE_CPU_ONLY

namespace eagle {
namespace cuda {

/** @brief Whether a dependency argument of type `IdxT` names several dependencies. False unless specialised. */
template<typename IdxT>
struct IsMultipleDependency {
    /** @brief False: this type names a single dependency. */
    static constexpr bool value = false;
};
/** @brief True: a std::vector of dependencies names several. */
template<typename T>
struct IsMultipleDependency<std::vector<T>> {
    /** @brief True: this type names several dependencies. */
    static constexpr bool value = true;
};
/** @brief True: a std::initializer_list of dependencies names several. */
template<typename T>
struct IsMultipleDependency<std::initializer_list<T>> {
    /** @brief True: this type names several dependencies. */
    static constexpr bool value = true;
};
/** @brief True: a std::list of dependencies names several. */
template<typename T>
struct IsMultipleDependency<std::list<T>> {
    /** @brief True: this type names several dependencies. */
    static constexpr bool value = true;
};
/** @brief True: a std::deque of dependencies names several. */
template<typename T>
struct IsMultipleDependency<std::deque<T>> {
    /** @brief True: this type names several dependencies. */
    static constexpr bool value = true;
};

} // namespace cuda
} // namespace eagle

#endif
