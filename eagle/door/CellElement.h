// SPDX-License-Identifier: Apache-2.0

// What the rows of a reduction over samples hold: one plain type, shared by the core and the device group.
#pragma once

namespace eagle {
namespace door {

/** @brief What a row of a reduction over samples holds, which decides how the rows are folded. */
enum class CellElement {
    Float32,      ///< a float
    Float64,      ///< a double
    EmulatedSum,  ///< an emulated unit's partial sum, carrying its own compensation; the cell takes it rounded once
    EmulatedValue ///< an emulated unit's cell, of a maximum or a minimum
};

}  // namespace door
}  // namespace eagle
