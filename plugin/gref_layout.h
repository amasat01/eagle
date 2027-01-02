// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// Device-clean half of the AETHER array-view ABI mirrors.
//
// This header holds the layout only; `gref_abi.h` adds the host-only
// validation functions (`std::string`, `std::runtime_error`). Under the NVRTC
// profile a device translation unit reaches every payload header from memory
// and NVRTC's EDG front end
// has no host standard library at all, so a device TU may never REACH
// `<stdexcept>`/`<string>` even behind an unused function — a HAWK-emitted
// kernel and eagle's own device-side plugin fixtures now include ONLY this
// file. `gref_abi.h` still exists, `#include`s this file, and adds the
// host-only validation surface (`abi_version_of`, `check_aether_abi`,
// `check_layout_sizes`) — nothing here is renamed, so every existing host
// caller of those functions is unaffected.
//
// Deliberately includes **no aether headers** — the whole point of the
// precompiled host is that accepting a kernelized plugin needs only the
// binary ABI (these PODs), the PTX, and its metadata sidecar; not the aether
// source, nvcc, or CuPy.
//
// The layouts are pinned by static_asserts here and cross-checked against the
// real aether types by tests/test_gref_layout.py and tests/test_handle_layout.py.
//
// PORT NOTE (one-way). These PODs used to mirror
// a two-tier view family -- a vector view (32 B) and
// a scalar view (a bare 8-byte device pointer).
// aether collapsed that family into ONE `aether::View<T, Extents, Layout>`
// (`aether/view/View.h`): the View IS the descriptor, and it carries its own
// mapping (extents + per-mode strides) and its own `Device` tag. There is no
// HandleT any more, so a per-sample scalar plane is a rank-1 View — 32 B, not
// 8. The sizes below are MEASURED off the installed aether, never carried
// over: 32 -> 40 for the vector mirror, 8 -> 32 for the scalar one.
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "raptor_integers.h"

namespace eagle {
namespace plugin {

// The index width the WIRE silently depends on. `nsamples` is
// packed as `aether::idx_t` and read back as `aether::idx_t` in the
// kernel prologue, so a build of aether with a 64-bit index shifts the whole
// parameter block — and a GRefMirror/ScalarHandle/IntHandle size triple would NOT
// catch it. It therefore enters the layout self-check as its own field.
//
// The width is the IR contract's address type (`raptor_integers.h`, the one
// switch `RAPTOR_ADDRESS_BITS`), the type aether's index takes too: no aether
// header is read for it.
/// The IR contract's address type, which names the wire index width. The
/// registries pack `nsamples` as a 32-bit unsigned.
#define EAGLE_ABI_INDEX_T raptor_address_t

// The DLPack device-type codes a mirror's `Device` tag carries. Spelled as
// plain integers so this header keeps its "no dependencies" property (the
// DLPack enum itself lives in plugin/dlpack.h, whose own static_assert already
// pins kDLCUDA == 2); aether's `Device` is a thin `DLDevice` wrapper
// (aether/device/Device.h), so these ARE the values it stores.
/// DLPack device-type code of host memory (kDLCPU).
inline constexpr std::int32_t kEagleAbiDeviceCPU  = 1;  // kDLCPU
/// DLPack device-type code of CUDA device memory (kDLCUDA).
inline constexpr std::int32_t kEagleAbiDeviceCUDA = 2;  // kDLCUDA

/// Plain-data mirror of a rank-2 (W, N) double view (a 40-byte POD).
/// The sample count is the one dynamic extent; each mode has a stride. For a
/// contiguous buffer the component stride is N whatever the vector width W, which
/// only changes indexing inside the kernel. The device code is a DLPack device
/// type (kEagleAbiDeviceCPU or kEagleAbiDeviceCUDA).
struct GRefMirror {
    /// Pointer to the first element of the buffer (component 0, sample 0).
    double*       data_        = nullptr;              // 0  device pointer to the SoA buffer
    /// Sample count N, the one dynamic extent.
    std::uint64_t samples_     = 0;                    // 8  extents<N,dyn>'s ONE dynamic extent
    /// Elements between the starts of consecutive components.
    std::uint64_t compStride_  = 0;                    // 16 mapping().stride(0): component pitch
    /// Elements between consecutive samples; 1 for a contiguous buffer.
    std::uint64_t sampleStride_= 1;                    // 24 mapping().stride(1): sample pitch
    /// DLPack device-type code of the memory `data_` points into.
    std::int32_t  deviceType_  = kEagleAbiDeviceCUDA;  // 32 Device::raw.device_type
    /// Device ordinal within that device type.
    std::int32_t  deviceId_    = 0;                    // 36 Device::raw.device_id
};
static_assert(sizeof(GRefMirror) == 40, "GRefMirror must match aether View<double,extents<N,dyn>,layout_stride> (40 B)");
static_assert(alignof(GRefMirror) == 8, "GRefMirror alignment");
// offsetof is NOT a constant expression under NVRTC (no __builtin_offsetof):
// these layout pins are host-only. sizeof/alignof/is_standard_layout
// above and below stay unconditional — they ARE constant expressions under
// NVRTC and are exactly what a device TU needs to trust the ABI.
#ifndef __CUDACC_RTC__
static_assert(offsetof(GRefMirror, data_) == 0, "data_ offset");
static_assert(offsetof(GRefMirror, samples_) == 8, "samples_ offset");
static_assert(offsetof(GRefMirror, compStride_) == 16, "compStride_ offset");
static_assert(offsetof(GRefMirror, sampleStride_) == 24, "sampleStride_ offset");
static_assert(offsetof(GRefMirror, deviceType_) == 32, "deviceType_ offset");
static_assert(offsetof(GRefMirror, deviceId_) == 36, "deviceId_ offset");
#endif
static_assert(std::is_standard_layout<GRefMirror>::value, "GRefMirror layout");
static_assert(std::is_trivially_copyable<GRefMirror>::value, "GRefMirror POD");

/// Plain-data mirror of a rank-1 view (a 32-byte POD): one extent, one stride
/// and a device code. Carries per-sample scalars and the termination mask, so the
/// kernel knows the sample count without another argument.
struct ScalarHandle {
    /// Pointer to the first element.
    void*         data       = nullptr;              // 0
    /// Number of samples, the one extent.
    std::uint64_t samples    = 0;                    // 8
    /// Elements between consecutive samples; make_handle sets 1.
    std::uint64_t stride     = 1;                    // 16
    /// DLPack device-type code of the memory `data` points into.
    std::int32_t  deviceType = kEagleAbiDeviceCUDA;  // 24
    /// Device ordinal within that device type.
    std::int32_t  deviceId   = 0;                    // 28
};
static_assert(sizeof(ScalarHandle) == 32, "ScalarHandle must match aether View<T,extents<dyn>,layout_stride> (32 B)");
static_assert(alignof(ScalarHandle) == 8, "ScalarHandle alignment");
#ifndef __CUDACC_RTC__
static_assert(offsetof(ScalarHandle, data) == 0, "ScalarHandle data offset");
static_assert(offsetof(ScalarHandle, samples) == 8, "ScalarHandle samples offset");
static_assert(offsetof(ScalarHandle, stride) == 16, "ScalarHandle stride offset");
static_assert(offsetof(ScalarHandle, deviceType) == 24, "ScalarHandle deviceType offset");
static_assert(offsetof(ScalarHandle, deviceId) == 28, "ScalarHandle deviceId offset");
#endif
static_assert(std::is_standard_layout<ScalarHandle>::value, "ScalarHandle layout");
static_assert(std::is_trivially_copyable<ScalarHandle>::value, "ScalarHandle POD");

/// Plain-data mirror of a rank-1 integer view, structurally identical to
/// ScalarHandle but a distinct type for an integer-valued slot (a pure kernel's
/// integer `mutable` state).
struct IntHandle {
    /// Pointer to the first integer.
    void*         data       = nullptr;
    /// Number of integers, the one extent.
    std::uint64_t samples    = 0;
    /// Elements between consecutive integers; make_int_handle sets 1.
    std::uint64_t stride     = 1;
    /// DLPack device-type code of the memory `data` points into.
    std::int32_t  deviceType = kEagleAbiDeviceCUDA;
    /// Device ordinal within that device type.
    std::int32_t  deviceId   = 0;
};
static_assert(sizeof(IntHandle) == 32, "IntHandle must match aether View<Int,extents<dyn>,layout_stride> (32 B)");
#ifndef __CUDACC_RTC__
static_assert(offsetof(IntHandle, data) == 0, "IntHandle data offset");
static_assert(offsetof(IntHandle, samples) == 8, "IntHandle samples offset");
static_assert(offsetof(IntHandle, stride) == 16, "IntHandle stride offset");
static_assert(offsetof(IntHandle, deviceType) == 24, "IntHandle deviceType offset");
static_assert(offsetof(IntHandle, deviceId) == 28, "IntHandle deviceId offset");
#endif
static_assert(std::is_standard_layout<IntHandle>::value, "IntHandle layout");
static_assert(std::is_trivially_copyable<IntHandle>::value, "IntHandle POD");

/// Build the mirror of a contiguous (W, N) buffer of `n` samples on device code
/// `dev`. The device code is explicit at every call site: the device registry
/// binds device buffers, the host registry host buffers, and the tag must agree
/// with the memory.
inline GRefMirror make_gref(double* data, std::uint64_t n, std::int32_t dev) {
    GRefMirror g;
    g.data_ = data;
    g.samples_ = n;
    // A contiguous (W, N) SoA buffer: component c starts at data + c * N and
    // successive samples are adjacent — exactly what packedSpanView<W> builds.
    g.compStride_ = n;
    g.sampleStride_ = 1;
    g.deviceType_ = dev;
    return g;
}

/// Build a ScalarHandle over `n` samples at `ptr` (unit stride) on device code `dev`.
inline ScalarHandle make_handle(void* ptr, std::uint64_t n, std::int32_t dev) {
    ScalarHandle h;
    h.data = ptr;
    h.samples = n;
    h.stride = 1;
    h.deviceType = dev;
    return h;
}

/// Build an IntHandle over `n` integers at `ptr` (unit stride) on device code `dev`.
inline IntHandle make_int_handle(void* ptr, std::uint64_t n, std::int32_t dev) {
    IntHandle h;
    h.data = ptr;
    h.samples = n;
    h.stride = 1;
    h.deviceType = dev;
    return h;
}

// ---------------------------------------------------------------------------
// THE LAYOUT SELF-CHECK's WIRE SHAPE;
// the PartitionTriple struct and the field-count
// constants are device-clean (no std::string); the comparison FUNCTIONS that
// read and report them (`expected_layout_sizes`, `layout_field_name`,
// `check_layout_sizes`) stay in `gref_abi.h`, the host-only half, because a
// mismatch message is built with `std::string`/`std::to_string`.
// ---------------------------------------------------------------------------
// A tag says "this artifact was built against the same CONTRACT". It cannot say
// "…and against the same LAYOUT": every POD above is a mirror of an aether type
// whose size is a build-time fact, and `aether::idx_t`'s width is a compile-time
// SWITCH (`RAPTOR_ADDRESS_BITS`). A plugin built against a differently-configured
// aether carries a perfectly correct `aether-abi/2` tag and then decodes the
// parameter block at the wrong offsets — silently, arithmetically wrong.
//
// So every aether-abi/2 artifact MUST export an array of five unsigned 64-bit
// sizes under the fixed symbol `eagle_layout_sizes` (below), and the loader
// reads it BEFORE binding anything:
//
//   [0] sizeof(GRefMirror)        the (W, N) vector-view mirror        (40)
//   [1] sizeof(ScalarHandle)      the rank-1 per-sample view mirror    (32)
//   [2] sizeof(IntHandle)         its int-valued twin                  (32)
//   [3] sizeof(aether::idx_t)     the WIRE INDEX WIDTH     (4)
//   [4] sizeof(partition triple)  three int64s, L2's `{base,count,n}`  (24)
//
// HOW IT IS READ differs per target and is NOT incidental:
// a host plugin is a `.so`, so the loader `dlsym`s the symbol and reads the
// array directly; a device plugin is a PTX module with no dlsym at all, so the
// loader resolves it with `cuModuleGetGlobal` and stages the 40 bytes to the
// host. That staging is a DRIVER-MODULE global read, not a transfer on aether
// data, so it is outside the "no raw memcpy on aether data" rule —
// nothing in the plugin's own buffers is touched, and
// the read happens before any binding exists to touch.

// The fixed export symbol every aether-abi/2 plugin carries.
/// Symbol under which a plugin exports its array of layout sizes.
inline constexpr const char* kEagleLayoutSymbol = "eagle_layout_sizes";

// How many fields the array carries.
/// Number of unsigned 64-bit entries in that array.
inline constexpr std::size_t kEagleLayoutFieldCount = 5;

/// The int64 partition triple `{base, count, nSamples}` a version 2 plugin takes
/// after its role arguments. Declared here so its size is measured by this build;
/// device fixtures build their layout-size export from `sizeof(PartitionTriple)`,
/// so the struct is free of host-only types.
struct PartitionTriple {
    /// First sample of the partition.
    std::int64_t base     = 0;
    /// Number of samples in the partition.
    std::int64_t count    = 0;
    /// Total sample count of the run, not the partition's count.
    std::int64_t nSamples = 0;
};
static_assert(sizeof(PartitionTriple) == 24, "the L2 partition triple is three int64s");

}  // namespace plugin
}  // namespace eagle
