// SPDX-License-Identifier: Apache-2.0

// The one place the device group opens a vendor library (cuFFT, cuBLAS): first from the vendor wheels installed beside this
// library, then by bare name through the loader, so that a machine with the wheels uses the versions the release was tested with
// and a machine with a toolkit and no wheels uses the toolkit's.
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace eagle {
namespace door {

/** @brief Open the first of @p names that loads and that @p usable accepts, and return its handle (never closed), or null.
 *
 * The rule, in this order: (1) the folder this library was loaded from has a parent holding `nvidia/<package>/lib`, which a
 * vendor wheel installs, and each such folder (packages in sorted order), each name in turn, is tried by its full path; (2) each
 * name is tried bare, through the loader's search. A source build, whose folder's parent holds no `nvidia`, skips (1).
 * A handle @p usable refuses is closed and the search goes on. @p tried is filled with every place looked in and why it failed,
 * for the caller's refusal. */
void* open_vendor_library(const std::vector<std::string>& names, const std::function<bool(void*)>& usable, std::string& tried);

} // namespace door
} // namespace eagle
