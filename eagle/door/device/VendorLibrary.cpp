// SPDX-License-Identifier: Apache-2.0

// The rule of device/VendorLibrary.h. The same rule is stated in aerie's toolkit (components/toolkit/src/dl.rs), which opens the
// runtime compiler: change the two together.
#include "eagle/door/device/VendorLibrary.h"

#include <algorithm>
#include <filesystem>
#include <system_error>

#include <dlfcn.h>

namespace eagle {
namespace door {

namespace {

namespace fs = std::filesystem;

/** @brief The `nvidia/<package>/lib` folders of the vendor wheels installed beside the library this code was loaded from, packages
 * in sorted order; empty when the library's folder has no sibling `nvidia`. */
std::vector<fs::path> wheel_folders()
{
    Dl_info info{};
    if (::dladdr(reinterpret_cast<void*>(&open_vendor_library), &info) == 0 || info.dli_fname == nullptr)
        return {};
    const fs::path nvidia = fs::absolute(fs::path(info.dli_fname)).parent_path().parent_path() / "nvidia";
    std::error_code ec;
    std::vector<fs::path> folders;
    for (const auto& package : fs::directory_iterator(nvidia, ec)) {
        const fs::path lib = package.path() / "lib";
        if (fs::is_directory(lib, ec))
            folders.push_back(lib);
    }
    std::sort(folders.begin(), folders.end());
    return folders;
}

/** @brief Open @p path or the bare name @p path; the handle if it loads and is usable, else null with the reason added to @p tried. */
void* try_open(const std::string& path, const std::function<bool(void*)>& usable, std::string& tried)
{
    void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* why = ::dlerror();
        tried += "\n  " + path + ": " + (why != nullptr ? why : "not loadable");
        return nullptr;
    }
    if (usable(handle))
        return handle;
    ::dlclose(handle);
    tried += "\n  " + path + ": lacks calls the door makes";
    return nullptr;
}

} // namespace

void* open_vendor_library(const std::vector<std::string>& names, const std::function<bool(void*)>& usable, std::string& tried)
{
    std::error_code ec;
    for (const fs::path& folder : wheel_folders())
        for (const std::string& name : names) {
            const fs::path file = folder / name;
            if (!fs::exists(file, ec))
                continue;
            if (void* handle = try_open(file.string(), usable, tried))
                return handle;
        }
    for (const std::string& name : names)
        if (void* handle = try_open(name, usable, tried))
            return handle;
    return nullptr;
}

} // namespace door
} // namespace eagle
