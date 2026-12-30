/* SPDX-License-Identifier: Apache-2.0 */

/**
 * @file target_rows.h
 * @brief Target records of the test units' meta, written as designated
 *        initializers: a unit states its records of the keys "host" and
 *        "cuda" through these macros, so no fixture spells a record out.
 */
#ifndef EG_TEST_TARGET_ROWS_H
#define EG_TEST_TARGET_ROWS_H

#include "eagle/door/eg_unit_meta.h"

/** The address width the test libraries state in their units and in ``eagle_layout_sizes``: 4 unless the
 *  build states 8 (the wide fixture library is the same source built with ``-DEG_TEST_ADDRESS_BYTES=8``). */
#ifndef EG_TEST_ADDRESS_BYTES
#define EG_TEST_ADDRESS_BYTES 4
#endif

/** The sample count's slot dtype and C type at that width (the unit's address type), and the other width's dtype. */
#if EG_TEST_ADDRESS_BYTES == 8
#define EG_TEST_ADDRESS_DTYPE EG_DTYPE_UINT64
#define EG_TEST_OTHER_ADDRESS_DTYPE EG_DTYPE_UINT32
typedef uint64_t eg_test_address;
#elif EG_TEST_ADDRESS_BYTES == 4
#define EG_TEST_ADDRESS_DTYPE EG_DTYPE_UINT32
#define EG_TEST_OTHER_ADDRESS_DTYPE EG_DTYPE_UINT64
typedef uint32_t eg_test_address;
#else
#error "EG_TEST_ADDRESS_BYTES is 4 or 8"
#endif

/** The width the test libraries state for their control planes (the steps word and plane, the class plane, the tape switch):
 *  8 unless the build states 4 (the index32 fixture libraries are the same sources built with ``-DEG_TEST_INDEX_BYTES=4``). */
#ifndef EG_TEST_INDEX_BYTES
#define EG_TEST_INDEX_BYTES 8
#endif
#if EG_TEST_INDEX_BYTES == 8
#define EG_TEST_INDEX_DTYPE EG_DTYPE_INT64
typedef int64_t eg_test_index;
#elif EG_TEST_INDEX_BYTES == 4
#define EG_TEST_INDEX_DTYPE EG_DTYPE_INT32
typedef int32_t eg_test_index;
#else
#error "EG_TEST_INDEX_BYTES is 4 or 8"
#endif

/** One record of key @p key_ and the members after it. */
#define EG_TEST_TARGET(key_, ...) \
    (&(const struct eg_unit_target){ .struct_size = sizeof(struct eg_unit_target), .key = key_, __VA_ARGS__ })

/** The address width and the records of a unit that has one record. */
#define EG_TEST_ONE_TARGET(key_, ...) \
    .address_bytes = EG_TEST_ADDRESS_BYTES, .n_targets = 1, \
    .targets = (const struct eg_unit_target* const[]){ EG_TEST_TARGET(key_, __VA_ARGS__) }

#define EG_TEST_FACT(kind_, name_, ...) \
    (&(const struct eg_unit_fact){ .struct_size = sizeof(struct eg_unit_fact), .kind = kind_, .name = name_, __VA_ARGS__ })

/** The facts of a host record: the stack a call into its host functions takes and the scratch one host thread holds for them. */
#define HOST_FACTS(stack_, scratch_) \
    .n_facts = 2, .facts = (const struct eg_unit_fact* const[]){ EG_TEST_FACT(EG_FACT_NUMBER, "host_stack_bytes", .number = stack_), \
        EG_TEST_FACT(EG_FACT_NUMBER, "host_scratch_bytes", .number = scratch_) }

/** The figure a host library exports beside its host entry `entry_`: the scratch its host functions were compiled for. */
#define EG_TEST_HOST_SCRATCH_EXPORT(entry_, bytes_) \
    __attribute__((visibility("default"))) const uint64_t entry_##_scratch_bytes = bytes_;

/** A "host" record whose functions take no scratch and no stated stack, and the members after it. */
#define EG_TEST_HOST_RECORD(...) EG_TEST_TARGET(EG_TARGET_KEY_HOST, HOST_FACTS(0, 0), __VA_ARGS__)

/** A unit with a "host" record (``HOST_TARGET(.entry = "f_host")``). */
#define HOST_TARGET(...) \
    .address_bytes = EG_TEST_ADDRESS_BYTES, .n_targets = 1, \
    .targets = (const struct eg_unit_target* const[]){ EG_TEST_HOST_RECORD(__VA_ARGS__) }

/** The facts of a device image: its bytes' symbol, its size's symbol and its format, sorted by name. */
#define IMAGE_FACTS(image_, size_, format_) \
    .n_facts = 3, \
    .facts = (const struct eg_unit_fact* const[]){ EG_TEST_FACT(EG_FACT_TEXT, EG_FACT_IMAGE, .text = image_), \
        EG_TEST_FACT(EG_FACT_NUMBER, EG_FACT_IMAGE_FORMAT, .number = format_), \
        EG_TEST_FACT(EG_FACT_TEXT, EG_FACT_IMAGE_SIZE, .text = size_) }


#define EG_TEST_UNPAREN(...) __VA_ARGS__

/** A unit with a "cuda" and a "host" record, each given as a parenthesised list of its members, in key order. */
#define CUDA_AND_HOST_TARGETS(cuda_, host_) \
    .address_bytes = EG_TEST_ADDRESS_BYTES, .n_targets = 2, \
    .targets = (const struct eg_unit_target* const[]){ EG_TEST_TARGET(EG_TARGET_KEY_CUDA, EG_TEST_UNPAREN cuda_), \
        EG_TEST_HOST_RECORD(EG_TEST_UNPAREN host_) }

/** A unit with a "host" record and a device image: the "cuda" record names the function and the image's facts. */
#define HOST_AND_IMAGE_TARGETS(entry_, function_, image_, size_) \
    CUDA_AND_HOST_TARGETS((.entry = function_, IMAGE_FACTS(image_, size_, EG_FACT_IMAGE_FORMAT_FATBIN)), (.entry = entry_))

/** A unit with a "cuda" record alone. */
#define CUDA_TARGET(...) EG_TEST_ONE_TARGET(EG_TARGET_KEY_CUDA, __VA_ARGS__)

#endif
