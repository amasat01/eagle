// SPDX-License-Identifier: Apache-2.0
#pragma once

// The refusal a door call raises, for the host and the CUDA translation units alike.

#include "eagle/door/eg_door.h"

#include <stdexcept>
#include <string>

namespace eagle {
namespace door {

/** @brief A refusal of the request: the status kind and the reason text. */
struct Refusal : std::runtime_error {
    eg_status status;
    Refusal(eg_status s, const std::string& reason) : std::runtime_error(reason), status(s) {}
};

/** @brief Refuse with @p status and @p reason (never returns). */
[[noreturn]] inline void refuse(eg_status status, const std::string& reason) {
    throw Refusal(status, reason);
}

}  // namespace door
}  // namespace eagle
