// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file DType.h
 * @brief eagle's dtype truth: one enum whose codes ARE the seam's ``EAGLE_BACKEND_DTYPE_*``.
 *
 * Codes 0-9 are the dtypes the ops run on (append-only; 8 and 9 are float16 and bfloat16). Codes 10-12 are
 * named (interop tables); code 13 is ``emulated``, an opaque 8-byte cell of the emulated precision (kind ``V``) packed and unpacked only by
 * the explicit codec, never run by an op; ``kName``, ``kItemsize``, ``kKind`` and ``kTypestr`` are the one place a name,
 * a size, a kind letter (``b u i f V``) or an ``__array_interface__`` / CAI typestr is spelled.
 * Dependency-free (no aether, no CUDA) so a host TU and a device TU share it.
 */

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace eagle::array {

/// The element types of an Array, with stable numeric codes (the order below). The
/// first kComputeDTypes (codes 0 to 9) are the types ops run on; the others
/// (int8, int16, uint16, emulated, emulated_partial) are storage only.
/// EmulatedPartial is the 16-byte partial sum of the emulated precision and is
/// never a user dtype.
enum class DType : std::uint8_t {
    Bool = 0, U8 = 1, I32 = 2, U32 = 3, I64 = 4, U64 = 5, F32 = 6, F64 = 7,
    F16 = 8, BF16 = 9, I8 = 10, I16 = 11, U16 = 12, Emulated = 13,
    EmulatedPartial = 14,   ///< the 16-byte partial sum of the emulated precision (a partials plane): never a user dtype, zero = 16 zero bytes
};

/// Number of dtype codes; the size of every per-dtype table below.
inline constexpr int kDTypeCount = 15;
/// Dtypes the ops run on: codes below this.
inline constexpr int kComputeDTypes = 10;

/// Size in bytes of one element, indexed by dtype code.
inline constexpr std::size_t kItemsize[kDTypeCount] = { 1, 1, 4, 4, 8, 8, 4, 8, 2, 2, 1, 2, 2, 8, 16 };
/// Canonical dtype names such as "float32", indexed by dtype code.
inline constexpr const char* kName[kDTypeCount] = { "bool", "uint8", "int32", "uint32", "int64", "uint64",
    "float32", "float64", "float16", "bfloat16", "int8", "int16", "uint16", "emulated", "emulated_partial" };
/// One-letter kind per dtype code in the array-interface convention: 'b' bool,
/// 'u' unsigned, 'i' signed, 'f' float, 'V' opaque.
inline constexpr char kKind[kDTypeCount] = { 'b', 'u', 'i', 'u', 'i', 'u', 'f', 'f', 'f', 'f', 'i', 'i', 'u', 'V', 'V' };
/// CAI / ``__array_interface__`` typestr (bfloat16 has none in the standard: ``<V2``; emulated is an opaque 8-byte cell: ``|V8``).
inline constexpr const char* kTypestr[kDTypeCount] = { "|b1", "|u1", "<i4", "<u4", "<i8", "<u8", "<f4", "<f8",
    "<f2", "<V2", "|i1", "<i2", "<u2", "|V8", "|V16" };
/// Buffer-protocol format characters (``struct`` module spelling; bfloat16 has none: ``H``; emulated shows its 8-byte cell word: ``Q``).
inline constexpr char kFormat[kDTypeCount] = { '?', 'B', 'i', 'I', 'q', 'Q', 'f', 'd', 'e', 'H', 'b', 'h', 'H', 'Q', 'Q' };

/// The size in bytes of one element of `d`.
inline constexpr std::size_t itemsize(DType d) { return kItemsize[static_cast<int>(d)]; }
/// The canonical name of `d`, for example "float64".
inline constexpr const char* name(DType d) { return kName[static_cast<int>(d)]; }
/// The one-letter kind of `d` in the array-interface convention: 'b' bool, 'u' unsigned, 'i' signed, 'f' float, 'V' opaque.
inline constexpr char kind(DType d) { return kKind[static_cast<int>(d)]; }
/// Whether `d` is a floating-point type (float16, bfloat16, float32, float64).
inline constexpr bool is_float(DType d) { return kind(d) == 'f'; }
/// Whether `d` is a signed integer type.
inline constexpr bool is_signed_int(DType d) { return d == DType::I32 || d == DType::I64 || d == DType::I8 || d == DType::I16; }
/// Whether ops run on `d` (its code is below kComputeDTypes).
inline constexpr bool is_compute(DType d) { return static_cast<int>(d) < kComputeDTypes; }

/// The DType with numeric `code`. Throws std::invalid_argument for a code outside [0, kDTypeCount).
inline DType from_code(int code)
{
    if (code < 0 || code >= kDTypeCount) throw std::invalid_argument("eagle dtype code " + std::to_string(code) + " is unknown");
    return static_cast<DType>(code);
}

/// The DType named `s`: a canonical name, or one of the aliases float, double,
/// float_ (float64), int, int_ (int64), bool_ (bool) and half (float16).
/// Throws std::invalid_argument for any other name.
inline DType from_name(const std::string& s)
{
    for (int i = 0; i < kDTypeCount; ++i)
        if (s == kName[i]) return static_cast<DType>(i);
    if (s == "float" || s == "double" || s == "float_") return DType::F64;
    if (s == "int" || s == "int_") return DType::I64;
    if (s == "bool_") return DType::Bool;
    if (s == "half") return DType::F16;
    throw std::invalid_argument("eagle dtype '" + s + "' is unknown");
}

/// Result type of a binary op over the compute set (numpy's ``result_type`` restricted to it).
inline DType promote(DType a, DType b)
{
    if (a == b) return a;
    if (!is_compute(a) || !is_compute(b)) throw std::invalid_argument("eagle promote: only the compute dtypes promote");
    // rank within each family, then the cross-family rules numpy uses for these eight
    auto bits = [](DType d) { return static_cast<int>(itemsize(d)) * 8; };
    if (a == DType::Bool) return b;
    if (b == DType::Bool) return a;
    const auto small = [](DType d) { return d == DType::F16 || d == DType::BF16; };
    if (is_float(a) || is_float(b)) {
        if (is_float(a) && is_float(b)) return (small(a) && small(b)) ? DType::F32 : (bits(a) >= bits(b) ? a : b);
        const DType f = is_float(a) ? a : b, i = is_float(a) ? b : a;
        if (small(f)) return bits(i) <= 8 ? f : DType::F64;     // numpy: float16 with a 32-bit integer is float64
        return (f == DType::F32 && bits(i) >= 32) ? DType::F64 : f;
    }
    if (is_signed_int(a) == is_signed_int(b)) return bits(a) >= bits(b) ? a : b;
    const DType s = is_signed_int(a) ? a : b, u = is_signed_int(a) ? b : a;
    if (bits(s) > bits(u)) return s;
    if (bits(u) >= 64) return DType::F64;       // uint64 with a signed int: numpy gives float64
    return bits(u) >= 32 ? DType::I64 : DType::I32;
}

}  // namespace eagle::array
