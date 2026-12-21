/* SPDX-License-Identifier: Apache-2.0 */

/*
 * The launch-status fixture's meta: three units over the kernels of fixture_device.cu, whose fatbin the build embeds here
 * as launch__image / launch__image_size.
 *
 *   axpy_ok    y = fma(a, x, v[0]) + n * v[1], no block stated (eagle's choice).
 *   axpy_wide  the same stating a block of 4096 threads, more than any device launches: the driver refuses its launch.
 *   hog        the same over the kernel "hog", whose local memory per thread is more than the card has for its resident threads:
 *              the launch runs out of memory.
 */
#include "eagle/door/eg_door.h"
#include "eagle/door/eg_unit_meta.h"
#include "target_rows.h"

#define SLOT(var, role_, dtype_, rank_, shape_, name_)                                                      \
    static const struct eg_unit_slot var = { .struct_size = sizeof(struct eg_unit_slot), .role = role_,    \
                                             .dtype = dtype_, .rank = rank_, .like_slot = -1,             \
                                             .shape = shape_, .name = name_ }

static const int64_t v_shape[] = { 2 };
SLOT(slot_y, EG_ROLE_MUTABLE, EG_DTYPE_REAL, 0, NULL, "y");
SLOT(slot_x, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, 0, NULL, "x");
SLOT(slot_v, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, 1, v_shape, "v");
SLOT(slot_a, EG_ROLE_UNIFORM, EG_DTYPE_REAL, 0, NULL, "a");
SLOT(slot_n, EG_ROLE_NSAMPLES, EG_DTYPE_UINT32, 0, NULL, "n");

static const struct eg_unit_slot* const slots[] = { &slot_y, &slot_x, &slot_v, &slot_a, &slot_n };

static const struct eg_unit_body body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 5, .slots = slots,
};

#define LAUNCH(var, block_)                                                                                 \
    static const struct eg_unit_launch var = { .struct_size = sizeof(struct eg_unit_launch), .block = block_, \
                                               .active_map_slot = -1, .active_count_slot = -1,             \
                                               .index_map_slot = -1, .index_count_slot = -1, .group = 1 }
LAUNCH(launch_any, 0);
LAUNCH(launch_wide, 4096);

#define DIGEST(c) { c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c }

#define UNIT(var, name_, byte, function_, launch_)                                                        \
    static const struct eg_unit_meta var = {                                                                \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                 \
        .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64,                                   \
        CUDA_TARGET(.entry = function_, IMAGE_FACTS("launch__image", "launch__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), \
        .body = &body, .launch = &launch_ }
UNIT(unit_hog, "hog", 0xA7, "hog", launch_any);
UNIT(unit_ok, "axpy_ok", 0xA5, "axpy", launch_any);
UNIT(unit_wide, "axpy_wide", 0xA6, "axpy", launch_wide);

static const struct eg_unit_meta* const units[] = { &unit_ok, &unit_wide, &unit_hog };

static const struct eg_library_meta library = {
    .struct_size = sizeof(struct eg_library_meta), .schema_major = EG_META_SCHEMA_MAJOR, .n_units = 3, .units = units,
};

__attribute__((visibility("default"))) const struct eg_library_meta* eg_unit_library_meta(void) { return &library; }
