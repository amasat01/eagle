/* SPDX-License-Identifier: Apache-2.0 */

/*
 * The device fixture's meta: units over the one kernel of fixture_device.cu, whose fatbin (for FIXTURE_ARCH) the build
 * embeds as fixture__image / fixture__image_size.
 *
 *   axpy     y = fma(a, x, v[0]) + n * v[1]: MUTABLE y, PLANE_IN x, VEC_IN v (2 components), UNIFORM a,
 *            NSAMPLES n; no block stated (eagle's choice).
 *   axpy64   the same with launch.block 64.
 *   boxdev   the same with a device thread box (refused on DEVICE).
 *   banded   the same as a BANDED unit (refused on DEVICE).
 *   nofn     a device function the image does not have (eg_unit_load: FAULT).
 *   noimg    a device image symbol the library does not export (eg_unit_load: FAULT).
 *   dpall, dpallf, dpallb  SUM, MIN and MAX cells over a prefix set (float64, float32, banded).
 *   dsetcells  a SUM cell over a set with a map.
 *   dts      a split unit: a team stage, a stage with a SUM cell, then a stage that reads both and folds a companion.
 *   dsco     an ordered scatter over chunks, with its drop flags.
 *   dsplit   the "axpy" body as a split unit of one stage, itself.
 *   dwin32, dwin64  a winner split unit whose ONCE team plane of sample numbers (uint32; uint64 with 8-byte addresses) is filled all ones.
 *   dfill    a split unit whose ONCE team plane of doubles is filled 3.0 and overwritten by its once stage.
 *   dcells   MIN and MAX cells over rows of 4 samples (slots tot, mx, x).
 *   dkeyed   a keyed accumulate with a companion and its device fold function (slots acc, acc_c, x).
 *   dkeyed64 dkeyed stating block 64, its kernel and its fold compiled for at most 64 threads per block.
 *   dkeyednf the same naming a fold function the image does not have (eg_unit_load: FAULT).
 *   dauto    an automatic unit with a persist entry; dautorange the same with a range entry; dautoactive the same under an active set.
 *   dosc     an automatic oscillator with a fused and a persistent entry; dosc2 the same stating a costly step (the shortest persistent chunk);
 *            dosc8c32 dosc with 8-byte addresses and its uint32 finished counter.
 *   dkeyedh  the same with a host fold entry and no device fold function (a DEVICE plan: NOT_WRITTEN).
 *   dcount   a finishing unit, one step per launch (slots k, limit, mask, finished, geom); geom holds the launch's
 *            threads per block and blocks as the kernel saw them.
 */
#include "eagle/door/eg_door.h"
#include "eagle/door/eg_unit_meta.h"
#include "target_rows.h"
#include "auto_costs.h"

#define SLOT(var, role_, dtype_, rank_, shape_, name_)                                                      \
    static const struct eg_unit_slot var = { .struct_size = sizeof(struct eg_unit_slot), .role = role_,    \
                                             .dtype = dtype_, .rank = rank_, .like_slot = -1,             \
                                             .shape = shape_, .name = name_ }

/* a written plane whose writes only accumulate */
#define ZSLOT(var, dtype_, rank_, shape_, name_)                                                            \
    static const struct eg_unit_slot var = { .struct_size = sizeof(struct eg_unit_slot), .flags = EG_SLOT_ZEROED, \
                                             .role = EG_ROLE_PLANE_OUT, .dtype = dtype_, .rank = rank_,    \
                                             .like_slot = -1, .shape = shape_, .name = name_ }

static const int64_t v_shape[] = { 2 };
SLOT(slot_y, EG_ROLE_MUTABLE, EG_DTYPE_REAL, 0, NULL, "y");
SLOT(slot_x, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, 0, NULL, "x");
SLOT(slot_v, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, 1, v_shape, "v");
SLOT(slot_a, EG_ROLE_UNIFORM, EG_DTYPE_REAL, 0, NULL, "a");
SLOT(slot_n, EG_ROLE_NSAMPLES, EG_DTYPE_UINT32, 0, NULL, "n");

static const struct eg_unit_slot* const slots[] = { &slot_y, &slot_x, &slot_v, &slot_a, &slot_n };
/* the same slots with the sample count as an 8-byte unit's address type */
SLOT(slot_n64, EG_ROLE_NSAMPLES, EG_DTYPE_UINT64, 0, NULL, "n");
static const struct eg_unit_slot* const wide_slots[] = { &slot_y, &slot_x, &slot_v, &slot_a, &slot_n64 };

static const struct eg_unit_body body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 5, .slots = slots,
};

static const struct eg_unit_body wide_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 5, .slots = wide_slots,
};

static const struct eg_unit_box box = { .struct_size = sizeof(struct eg_unit_box), .axis = 0, .t = 2, .stride = 1 };

#define LAUNCH(var, block_)                                                                  \
    static const struct eg_unit_launch var = { .struct_size = sizeof(struct eg_unit_launch), .block = block_, \
                                               .active_map_slot = -1, .active_count_slot = -1,             \
                                               .index_map_slot = -1, .index_count_slot = -1, .group = 1 }
LAUNCH(launch_any, 0);
LAUNCH(launch_64, 64);
LAUNCH(launch_box, 0);

#define DIGEST(c) { c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c }

#define UNIT(var, name_, byte, scalar_, image_, function_, launch_, box_)                                       \
    static const struct eg_unit_meta var = {                                                                \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                 \
        .pattern = EG_PATTERN_PURE, .precision = scalar_, CUDA_TARGET(.entry = function_, .box = box_, IMAGE_FACTS(image_ "__image", image_ "__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), \
        .body = &body, .launch = &launch_, \
        }
UNIT(unit_axpy, "axpy", 0xC1, EG_PRECISION_FLOAT64, "fixture", "axpy", launch_any, NULL);
UNIT(unit_axpy64, "axpy64", 0xC2, EG_PRECISION_FLOAT64, "fixture", "axpy", launch_64, NULL);
UNIT(unit_boxdev, "boxdev", 0xC3, EG_PRECISION_FLOAT64, "fixture", "axpy", launch_box, &box);
UNIT(unit_banded, "banded", 0xC4, EG_PRECISION_EMULATED, "fixture", "axpy", launch_any, NULL);
UNIT(unit_nofn, "nofn", 0xC5, EG_PRECISION_FLOAT64, "fixture", "missing", launch_any, NULL);
UNIT(unit_noimg, "noimg", 0xC6, EG_PRECISION_FLOAT64, "absent", "axpy", launch_any, NULL);
/* axpy with a "cuda" and a "host" record, the host entry absent from this library; and axpy with two "cuda" records */
static const struct eg_unit_meta unit_axpyhosted = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpyhosted", .digest = DIGEST(0xC7), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    CUDA_AND_HOST_TARGETS((.entry = "axpy", IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)),
        (.entry = "axpy_host")),
    .body = &body, .launch = &launch_any };
/* axpy of 8-byte addresses (its NSAMPLES slot is UINT64), and a unit of 4-byte addresses that states a UINT64 NSAMPLES slot */
#define WIDE_UNIT(var, name_, byte, bytes_, body_, entry_)                                                                      \
    static const struct eg_unit_meta var = {                                                                                   \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE,         \
        .precision = EG_PRECISION_FLOAT64, .address_bytes = bytes_, .n_targets = 1,                                              \
        .targets = (const struct eg_unit_target* const[]){ EG_TEST_TARGET(EG_TARGET_KEY_CUDA, .entry = entry_,                  \
            IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)) },                               \
        .body = &body_, .launch = &launch_any }
WIDE_UNIT(unit_axpywide, "axpywide", 0xC9, 8, wide_body, "axpy_wide");
WIDE_UNIT(unit_axpywrongn, "axpywrongn", 0xCA, 4, wide_body, "axpy_wide");
static const struct eg_unit_meta unit_axpytwocuda = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpytwocuda", .digest = DIGEST(0xC8), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .address_bytes = EG_TEST_ADDRESS_BYTES, .n_targets = 2,
    .targets = (const struct eg_unit_target* const[]){
        EG_TEST_TARGET(EG_TARGET_KEY_CUDA, .entry = "axpy", IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)),
        EG_TEST_TARGET(EG_TARGET_KEY_CUDA, .entry = "axpy", IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)) },
    .body = &body, .launch = &launch_any };

static const struct eg_unit_ref split_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "dsplit", .digest = DIGEST(0xF1) };
static const struct eg_unit_stage split_stage = { .struct_size = sizeof(struct eg_unit_stage), .unit = &split_ref };
static const struct eg_unit_stage* const split_stages[] = { &split_stage };
static const struct eg_unit_meta unit_dsplit = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "dsplit", .digest = DIGEST(0xF1), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = "axpy", IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), .n_stages = 1, .stages = split_stages, .body = &body, .launch = &launch_any,
    };

/* cells and a companion: zeroed PLANE_OUT slots, cell rows of 4 samples, a keyed accumulate over the sample axis "key" */
#define ACC(var, name_) ZSLOT(var, EG_DTYPE_REAL, 0, NULL, name_)
ACC(slot_tot, "tot");
ACC(slot_mx, "mx");
ACC(slot_acc, "acc");
ACC(slot_acc_c, "acc_c");
static const int32_t cell_tot_slots[] = { 0 }, cell_mx_slots[] = { 1 };
static const struct eg_unit_cell cell_tot = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_MIN, .columns = 1,
                                              .slots = cell_tot_slots, .name = "tot" };
static const struct eg_unit_cell cell_mx = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_MAX, .columns = 1,
                                             .slots = cell_mx_slots, .name = "mx" };
static const struct eg_unit_cell* const cell_list[] = { &cell_tot, &cell_mx };
static const struct eg_unit_slot* const cells_slots[] = { &slot_tot, &slot_mx, &slot_x };
static const struct eg_unit_body cells_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 3, .n_cells = 2, .cell_row = 4, .slots = cells_slots, .cells = cell_list };
#define COMP(var) static const struct eg_unit_companion var = { .struct_size = sizeof(struct eg_unit_companion), .slot = 1, .target_slot = 0 }
COMP(comp_ok);
COMP(comp_nofn);
COMP(comp_host);
static const struct eg_unit_companion* const comp_ok_list[] = { &comp_ok };
static const struct eg_unit_companion* const comp_nofn_list[] = { &comp_nofn };
static const struct eg_unit_companion* const comp_host_list[] = { &comp_host };
static const struct eg_unit_slot* const keyed_slots[] = { &slot_acc, &slot_acc_c, &slot_x };
#define KEYED_BODY(var, list_) static const struct eg_unit_body var = { .struct_size = sizeof(struct eg_unit_body), \
    .access = EG_ACCESS_CROSS_SAMPLE_WRITE, .n_slots = 3, .n_companions = 1, .slots = keyed_slots, .companions = list_ }
KEYED_BODY(keyed_ok_body, comp_ok_list);
KEYED_BODY(keyed_nofn_body, comp_nofn_list);
KEYED_BODY(keyed_host_body, comp_host_list);
static const char* const key_sample_labels[] = { "key", NULL };
static const int64_t key_sample_extents[] = { -1, 4 };
static const char* const key_axis_labels[] = { "key" };
static const int64_t key_axis_extents[] = { -1 };
static const struct eg_unit_plane_axes key_axes = { .struct_size = sizeof(struct eg_unit_plane_axes), .slot = 0, .n_axes = 1,
                                                    .labels = key_axis_labels, .extents = key_axis_extents };
static const struct eg_unit_plane_axes* const key_axes_list[] = { &key_axes };
#define LAUNCH_KEYED(var, block_) static const struct eg_unit_launch var = {                                                \
    .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 2, .block = block_, .active_map_slot = -1, .active_count_slot = -1, \
    .index_map_slot = -1, .index_count_slot = -1, .n_plane_axes = 1, .group = 1, .sample_labels = key_sample_labels,       \
    .sample_extents = key_sample_extents, .plane_axes = key_axes_list }
LAUNCH_KEYED(launch_keyed, 0);
LAUNCH_KEYED(launch_keyed64, 64);
#define MADE_UNIT_OF(var, name_, byte, targets_, body_, launch_)                                           \
    static const struct eg_unit_meta var = {                                                                \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                 \
        .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, targets_,                             \
        .body = &body_, .launch = &launch_ }
#define MADE_UNIT(var, name_, byte, function_, body_, launch_)                                              \
    MADE_UNIT_OF(var, name_, byte, CUDA_TARGET(.entry = function_, IMAGE_FACTS("fixture__image", "fixture__image_size", \
        EG_FACT_IMAGE_FORMAT_FATBIN)), body_, launch_)
/* a unit with one companion: the cuda record names the fold function, and, when given, the host record a fold entry */
#define FOLD_UNIT(var, name_, byte, function_, body_, launch_, device_fold_)                                \
    MADE_UNIT_OF(var, name_, byte, CUDA_TARGET(.entry = function_, .n_folds = 1,                          \
        .folds = (const char* const[]){ device_fold_ },                                                    \
        IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), body_, launch_)
/* The images of nvcc 12.9 (the R4 rows): a fatbin (FIXTURE_ARCH code and PTX) that loads, PTX only (the 12.6 driver refuses
 * it: PTX 8.8), and code for FIXTURE_OTHER_ARCH alone (no machine code for the test device). Same kernel, function "axpy". */
#define IMAGE_FACT_ROWS(sym, format_)                                                                        \
    EG_TEST_FACT(EG_FACT_TEXT, EG_FACT_COMPILER, .text = "nvcc 12.9"), EG_TEST_FACT(EG_FACT_TEXT, EG_FACT_IMAGE, .text = sym "__image"), \
    EG_TEST_FACT(EG_FACT_NUMBER, EG_FACT_IMAGE_FORMAT, .number = format_),                                    \
    EG_TEST_FACT(EG_FACT_TEXT, EG_FACT_IMAGE_SIZE, .text = sym "__image_size")
#define IMAGE_UNIT(var, name_, byte, sym, format_, isa_)                                                    \
    static const struct eg_unit_meta var = {                                                                \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                 \
        .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64,                                        \
        CUDA_TARGET(.entry = "axpy", .n_facts = 5,                                                          \
            .facts = (const struct eg_unit_fact* const[]){ IMAGE_FACT_ROWS(sym, format_),                    \
                EG_TEST_FACT(EG_FACT_NUMBER, EG_FACT_PTX_ISA, .number = isa_) }),                            \
        .body = &body, .launch = &launch_any }
/* the same without PTX: no ISA is stated */
#define IMAGE_UNIT_NO_PTX(var, name_, byte, sym, format_)                                                   \
    static const struct eg_unit_meta var = {                                                                \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                 \
        .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64,                                        \
        CUDA_TARGET(.entry = "axpy", .n_facts = 4,                                                          \
            .facts = (const struct eg_unit_fact* const[]){ IMAGE_FACT_ROWS(sym, format_) }),                 \
        .body = &body, .launch = &launch_any }
IMAGE_UNIT(unit_fat129, "fat129", 0xE1, "fat129", EG_FACT_IMAGE_FORMAT_FATBIN, 88);
IMAGE_UNIT(unit_ptx129, "ptx129", 0xE2, "ptx129", EG_FACT_IMAGE_FORMAT_PTX, 88);
IMAGE_UNIT_NO_PTX(unit_otherarch, "otherarch", 0xE3, "otherarch", EG_FACT_IMAGE_FORMAT_FATBIN);

MADE_UNIT(unit_dcells, "dcells", 0xD2, "dcells", cells_body, launch_any);
FOLD_UNIT(unit_dkeyed, "dkeyed", 0xD3, "dkeyed", keyed_ok_body, launch_keyed, "dkeyed__fold_acc");
FOLD_UNIT(unit_dkeyed64, "dkeyed64", 0xD6, "dkeyed64", keyed_ok_body, launch_keyed64, "dkeyed64__fold_acc");
FOLD_UNIT(unit_dkeyednf, "dkeyednf", 0xD4, "dkeyed", keyed_nofn_body, launch_keyed, "absent__fold");
MADE_UNIT_OF(unit_dkeyedh, "dkeyedh", 0xD5,
    CUDA_AND_HOST_TARGETS((.entry = "dkeyed", .n_folds = 1, .folds = (const char* const[]){ NULL },
                              IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)),
        (.n_folds = 1, .folds = (const char* const[]){ "absent__fold_host" })),
    keyed_host_body, launch_keyed);

SLOT(slot_icount, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, 0, NULL, "index_count");
static const struct eg_unit_slot* const prefix_slots[] = { &slot_y, &slot_x, &slot_icount };
static const struct eg_unit_body prefix_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 3, .slots = prefix_slots };
static const struct eg_unit_launch launch_prefix = {
    .struct_size = sizeof(struct eg_unit_launch), .active_map_slot = -1, .active_count_slot = -1, .index_map_slot = -1,
    .index_count_slot = 2, .group = 1 };
MADE_UNIT(unit_dprefix, "dprefix", 0xD6, "dprefix", prefix_body, launch_prefix);

/* dprefixsum: a prefix set with a SUM cell of rows of 4 samples (slots tot, tot_comp, x, index_count). */
ACC(slot_tot_c, "tot_comp");
static const int32_t cell_psum_comp[] = { 1 };
static const struct eg_unit_cell cell_psum = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_SUM, .columns = 1,
                                               .slots = cell_tot_slots, .name = "tot", .comp_slots = cell_psum_comp };
static const struct eg_unit_cell* const cell_psum_list[] = { &cell_psum };
static const struct eg_unit_slot* const psum_slots[] = { &slot_tot, &slot_tot_c, &slot_x, &slot_icount };
static const struct eg_unit_body psum_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 4, .n_cells = 1, .cell_row = 4, .slots = psum_slots, .cells = cell_psum_list };
static const struct eg_unit_launch launch_psum = {
    .struct_size = sizeof(struct eg_unit_launch), .active_map_slot = -1, .active_count_slot = -1, .index_map_slot = -1,
    .index_count_slot = 3, .group = 1 };
MADE_UNIT(unit_dprefixsum, "dprefixsum", 0xDB, "dprefixsum", psum_body, launch_psum);

SLOT(slot_k, EG_ROLE_MUTABLE, EG_DTYPE_REAL, 0, NULL, "k");
SLOT(slot_limit, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, 0, NULL, "limit");
SLOT(slot_mask, EG_ROLE_TERMINATED, EG_DTYPE_BOOL, 0, NULL, "mask");
SLOT(slot_finished, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, 0, NULL, "finished");
SLOT(slot_geom, EG_ROLE_LOOKUP, EG_DTYPE_REAL, 0, NULL, "geom");
static const struct eg_unit_slot* const count_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_geom };
static const struct eg_unit_body count_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 5, .slots = count_slots };
static const struct eg_unit_finish count_finish = {
    .struct_size = sizeof(struct eg_unit_finish), .flags = 0, .mask_slot = 2, .counter_slot = 3, .steps_slot = -1,
    .steps = 1, .steps_max = 0, .step_ops = -1, .fp64_ops_ir = -1 };
static const struct eg_unit_meta unit_dcount = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "dcount", .digest = DIGEST(0xD7), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = "dcount", IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), .body = &count_body, .launch = &launch_any, .finish = &count_finish,
    };

SLOT(slot_map, EG_ROLE_LOOKUP, EG_DTYPE_INT32, 0, NULL, "active_map");
SLOT(slot_live, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, 0, NULL, "active_count");
static const struct eg_unit_slot* const count1_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished };
static const struct eg_unit_slot* const count1_active_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_map, &slot_live };
static const struct eg_unit_body count1_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 4, .slots = count1_slots };
static const struct eg_unit_body count_active_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 6, .slots = count1_active_slots };
#define LAUNCH_COUNT_ACTIVE(var, block_) static const struct eg_unit_launch var = {                                         \
    .struct_size = sizeof(struct eg_unit_launch), .block = block_, .active_map_slot = 4, .active_count_slot = 5,           \
    .index_map_slot = -1, .index_count_slot = -1, .group = 1 }
LAUNCH_COUNT_ACTIVE(launch_count_active, 0);
LAUNCH_COUNT_ACTIVE(launch_count_active64, 64);
static const struct eg_unit_finish finish_one = {
    .struct_size = sizeof(struct eg_unit_finish), .mask_slot = 2, .counter_slot = 3, .steps_slot = -1, .steps = 1,
    .step_ops = -1, .fp64_ops_ir = -1 };
#define COUNT_UNIT(var, name_, byte, function_, body_, launch_)                                             \
    static const struct eg_unit_meta var = {                                                                \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                 \
        .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = function_, IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), \
        .body = &body_, .launch = &launch_, \
        .finish = &finish_one, }
COUNT_UNIT(unit_dcount1, "dcount1", 0xD9, "dcount1", count1_body, launch_any);
COUNT_UNIT(unit_dcount1a, "dcount1a", 0xDA, "dcount1a", count_active_body, launch_count_active);

/** The facts of a device image that also names one fast entry of an automatic unit (@p fact_ is EG_FACT_PERSIST_FUNCTION or
 *  EG_FACT_RANGE_FUNCTION), sorted by name. */
#define IMAGE_AND_ENTRY_FACTS(fact_, function_) \
    .n_facts = 4, \
    .facts = (const struct eg_unit_fact* const[]){ EG_TEST_FACT(EG_FACT_TEXT, EG_FACT_IMAGE, .text = "fixture__image"), \
        EG_TEST_FACT(EG_FACT_NUMBER, EG_FACT_IMAGE_FORMAT, .number = EG_FACT_IMAGE_FORMAT_FATBIN), \
        EG_TEST_FACT(EG_FACT_TEXT, EG_FACT_IMAGE_SIZE, .text = "fixture__image_size"), \
        EG_TEST_FACT(EG_FACT_TEXT, fact_, .text = function_) }

/* dauto / dautorange: an automatic unit (finish steps AUTO) with a persist entry (dauto), and with a range entry (dautorange).
 * Slots: hits (uint32 per sample), geo (int64 per sample: the persist launch's grid, block, chunk), done (the mask), the
 * finished counter and the steps word (eagle-made). */
SLOT(slot_hits, EG_ROLE_MUTABLE, EG_DTYPE_UINT32, 0, NULL, "hits");
SLOT(slot_geo, EG_ROLE_MUTABLE, EG_DTYPE_INT64, 0, NULL, "geo");
SLOT(slot_done, EG_ROLE_TERMINATED, EG_DTYPE_BOOL, 0, NULL, "done");
SLOT(slot_stepword, EG_ROLE_LOOKUP, EG_DTYPE_INT64, 0, NULL, "step_word");
static const struct eg_unit_slot* const auto_slots[] = { &slot_hits, &slot_geo, &slot_done, &slot_finished, &slot_stepword };
static const struct eg_unit_body auto_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 5, .slots = auto_slots };
static const struct eg_unit_finish auto_finish = {
    .struct_size = sizeof(struct eg_unit_finish), .flags = EG_FINISH_ENTRY_COUNTS, .mask_slot = 2, .counter_slot = 3,
    .steps_slot = 4, .steps = EG_STEPS_AUTO, .steps_max = 1, .step_ops = -1, .fp64_ops_ir = -1 };
#define AUTO_UNIT(var, name_, byte, function_, fact_, fast_)                                                              \
    static const struct eg_unit_meta var = {                                                                \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                 \
        .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = function_, IMAGE_AND_ENTRY_FACTS(fact_, fast_)), \
        .body = &auto_body,           \
        .launch = &launch_any, .finish = &auto_finish, }
AUTO_UNIT(unit_dauto, "dauto", 0xDB, "dauto", EG_FACT_PERSIST_FUNCTION, "dauto_persist");
AUTO_UNIT(unit_dautorange, "dautorange", 0xDC, "dautorange", EG_FACT_RANGE_FUNCTION, "dautorange_range");

/* dautoactive: dauto's slots with an active set (map and live count), its entry never launched: the door refuses an active set under an
 * automatic step count when the runner is made. */
static const struct eg_unit_slot* const auto_active_slots[] = { &slot_hits, &slot_geo, &slot_done, &slot_finished, &slot_stepword, &slot_map, &slot_live };
static const struct eg_unit_body auto_active_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 7, .slots = auto_active_slots };
static const struct eg_unit_launch launch_auto_active = {
    .struct_size = sizeof(struct eg_unit_launch), .active_map_slot = 5, .active_count_slot = 6, .index_map_slot = -1,
    .index_count_slot = -1, .group = 1 };
static const struct eg_unit_meta unit_dautoactive = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "dautoactive", .digest = DIGEST(0xE6), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = "dauto", IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), .body = &auto_active_body, .launch = &launch_auto_active, .finish = &auto_finish, };

/* dosc and dosc2: an automatic oscillator (slots x, v, k, nstop, term, finished, step_word) with a fused and a persistent entry; dosc2
 * states a step so costly that the door sizes the persistent chunk at its shortest, dosc at its longest. */
SLOT(slot_ox, EG_ROLE_MUTABLE, EG_DTYPE_REAL, 0, NULL, "x");
SLOT(slot_ov, EG_ROLE_MUTABLE, EG_DTYPE_REAL, 0, NULL, "v");
SLOT(slot_ok, EG_ROLE_MUTABLE, EG_DTYPE_INT32, 0, NULL, "k");
SLOT(slot_onstop, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, 0, NULL, "nstop");
static const struct eg_unit_slot* const osc_slots[] = { &slot_ox, &slot_ov, &slot_ok, &slot_onstop, &slot_done, &slot_finished, &slot_stepword };
static const struct eg_unit_body osc_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 7, .slots = osc_slots };
#define OSC_FINISH(var, step_ops_)                                                                                  \
    static const struct eg_unit_finish var = {                                                                      \
        .struct_size = sizeof(struct eg_unit_finish), .flags = EG_FINISH_ENTRY_COUNTS, .mask_slot = 4, .counter_slot = 5, \
        .steps_slot = 6, .steps = EG_STEPS_AUTO, .steps_max = 1, .step_ops = step_ops_, .fp64_ops_ir = -1 }
OSC_FINISH(osc_finish, -1);
OSC_FINISH(osc_costly_finish, 1000000000000000000LL);
#define OSC_UNIT(var, name_, byte, finish_)                                                                         \
    static const struct eg_unit_meta var = {                                                                        \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE, \
        .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = "dosc", IMAGE_AND_ENTRY_FACTS(EG_FACT_PERSIST_FUNCTION, "dosc_persist")), \
        .body = &osc_body, .launch = &launch_any, .finish = &finish_,        \
        }
OSC_UNIT(unit_dosc, "dosc", 0xE4, osc_finish);
OSC_UNIT(unit_dosc2, "dosc2", 0xE5, osc_costly_finish);

/* dosc32: dosc with an int32 steps word. doscwide: dosc as a unit of 8-byte addresses, whose finished counter is a uint64. */
SLOT(slot_stepword32, EG_ROLE_LOOKUP, EG_DTYPE_INT32, 0, NULL, "step_word");
SLOT(slot_finished64, EG_ROLE_LOOKUP, EG_DTYPE_UINT64, 0, NULL, "finished");
static const struct eg_unit_slot* const osc32_slots[] = { &slot_ox, &slot_ov, &slot_ok, &slot_onstop, &slot_done, &slot_finished, &slot_stepword32 };
static const struct eg_unit_slot* const oscwide_slots[] = { &slot_ox, &slot_ov, &slot_ok, &slot_onstop, &slot_done, &slot_finished64, &slot_stepword };
static const struct eg_unit_body osc32_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 7, .slots = osc32_slots };
static const struct eg_unit_body oscwide_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 7, .slots = oscwide_slots };
#define OSC_WIDTH_UNIT(var, name_, byte, bytes_, body_, function_, persist_)                                          \
    static const struct eg_unit_meta var = {                                                                         \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE, \
        .precision = EG_PRECISION_FLOAT64, .address_bytes = bytes_, .n_targets = 1,                                     \
        .targets = (const struct eg_unit_target* const[]){ EG_TEST_TARGET(EG_TARGET_KEY_CUDA, .entry = function_,      \
            IMAGE_AND_ENTRY_FACTS(EG_FACT_PERSIST_FUNCTION, persist_)) },                                              \
        .body = &body_, .launch = &launch_any, .finish = &osc_finish, }
OSC_WIDTH_UNIT(unit_dosc32, "dosc32", 0xCB, EG_TEST_ADDRESS_BYTES, osc32_body, "dosc32", "dosc32_persist");
OSC_WIDTH_UNIT(unit_doscwide, "doscwide", 0xCC, 8, oscwide_body, "doscwide", "doscwide_persist");
/* dosc8c32: "dosc" in a unit of 8-byte addresses: its uint32 finished counter is read at its stated width and caps the plan at 2^32 - 1. */
OSC_WIDTH_UNIT(unit_dosc8c32, "dosc8c32", 0xBA, 8, osc_body, "dosc", "dosc_persist");

SLOT(slot_imap, EG_ROLE_LOOKUP, EG_DTYPE_INT32, 0, NULL, "index_map");
static const int64_t lookup_fault_shape[] = { 2 };
static const struct eg_unit_slot slot_lfault = { .struct_size = sizeof(struct eg_unit_slot), .flags = EG_SLOT_SHARED, .role = EG_ROLE_LOOKUP, .dtype = EG_DTYPE_INT64,
                                                 .rank = 1, .like_slot = -1, .shape = lookup_fault_shape, .name = "active_fault" };
static const struct eg_unit_slot* const lookup_slots[] = { &slot_y, &slot_x, &slot_imap, &slot_icount, &slot_lfault };
static const struct eg_unit_body lookup_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 5, .slots = lookup_slots };
static const struct eg_unit_launch launch_lookup = {
    .struct_size = sizeof(struct eg_unit_launch), .active_map_slot = -1, .active_count_slot = -1, .index_map_slot = 2,
    .index_count_slot = 3, .group = 1 };
/* dlookup is checked: a map entry past the samples claims the fault cell (slot 4) for the map's slot, 2 (see fixture_device.cu). */
static const struct eg_unit_meta unit_dlookup = {
    .struct_size = sizeof(struct eg_unit_meta), .flags = EG_UNIT_CHECKED, .name = "dlookup", .digest = DIGEST(0xDD), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = "dlookup", IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), .body = &lookup_body,
    .launch = &launch_lookup, .fault_slot = 4 };


/* SEGMENTED groups, as the host fixture's "sg" (static selector) and "dg" (dynamic selector, class = k >= 4): see test/fixture_unit.c. */
SLOT(slot_sg_offsets, EG_ROLE_LOOKUP, EG_DTYPE_INT64, 0, NULL, "sg_offsets");
SLOT(slot_sg_class, EG_ROLE_MUTABLE, EG_DTYPE_INT64, 0, NULL, "sg_class");
SLOT(slot_dg_offsets, EG_ROLE_LOOKUP, EG_DTYPE_INT64, 0, NULL, "dg_offsets");
SLOT(slot_dg_class, EG_ROLE_MUTABLE, EG_DTYPE_INT64, 0, NULL, "dg_class");
SLOT(slot_dg_stale, EG_ROLE_MUTABLE, EG_DTYPE_BOOL, 0, NULL, "dg_stale");
SLOT(slot_pos, EG_ROLE_MUTABLE, EG_DTYPE_REAL, 0, NULL, "pos");
static const struct eg_unit_slot* const sg_k_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_sg_offsets };
static const struct eg_unit_slot* const sg_cls_slots[] = { &slot_limit, &slot_sg_class };
static const struct eg_unit_slot* const dg_k_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_dg_offsets,
                                                         &slot_dg_class, &slot_dg_stale, &slot_pos };
static const struct eg_unit_slot* const dg_sweep_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_map, &slot_live };
#define SEG_REF(var, name_, byte) static const struct eg_unit_ref var = { .struct_size = sizeof(struct eg_unit_ref), .name = name_, .digest = DIGEST(byte) }
SEG_REF(ref_sg_cls, "dsg__cls", 0xF1);
SEG_REF(ref_sg_k0, "dsg__k0", 0xF2);
SEG_REF(ref_sg_k1, "dsg__k1", 0xF3);
SEG_REF(ref_dg_k0, "ddg__k0", 0xF5);
SEG_REF(ref_dg_k1, "ddg__k1", 0xF6);
SEG_REF(ref_dg_sweep, "ddg__sweep", 0xF7);
static const struct eg_unit_ref* const sg_branches[] = { &ref_sg_k0, &ref_sg_k1 };
static const struct eg_unit_ref* const dg_branches[] = { &ref_dg_k0, &ref_dg_k1 };
#define DISPATCH(var, strategy_, class_, stale_, offsets_, classify_, name_, branches_, sweep_)                     \
    static const struct eg_unit_dispatch var = { .struct_size = sizeof(struct eg_unit_dispatch), .strategy = strategy_, \
        .mix_slot = -1, .class_slot = class_, .stale_slot = stale_, .offsets_slot = offsets_, .classify = classify_,   \
        .name = name_, .k = 2, .branches = branches_, .sweep = sweep_ }
DISPATCH(disp_sg_cls, EG_DISPATCH_SEGMENTED, 1, -1, -1, NULL, "dsg", NULL, NULL);
DISPATCH(disp_sg_branch, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_sg_cls, "dsg", sg_branches, NULL);
DISPATCH(disp_dg_branch, EG_DISPATCH_SEGMENTED, 5, 6, 4, NULL, "ddg", dg_branches, &ref_dg_sweep);
DISPATCH(disp_dg_sweep, EG_DISPATCH_SWITCH, -1, -1, -1, NULL, "ddg", NULL, NULL);
static const struct eg_unit_dispatch* const sg_cls_list[] = { &disp_sg_cls };
static const struct eg_unit_dispatch* const sg_branch_list[] = { &disp_sg_branch };
static const struct eg_unit_dispatch* const dg_branch_list[] = { &disp_dg_branch };
static const struct eg_unit_dispatch* const dg_sweep_list[] = { &disp_dg_sweep };
#define SEG_BODY(var, slots_, n_, list_) static const struct eg_unit_body var = { .struct_size = sizeof(struct eg_unit_body), \
    .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = n_, .slots = slots_, .n_dispatches = 1, .dispatches = list_ }
SEG_BODY(sg_cls_body, sg_cls_slots, 2, sg_cls_list);
SEG_BODY(sg_branch_body, sg_k_slots, 5, sg_branch_list);
SEG_BODY(dg_branch_body, dg_k_slots, 8, dg_branch_list);
SEG_BODY(dg_sweep_body, dg_sweep_slots, 6, dg_sweep_list);
#define SEG_UNIT(var, name_, byte, function_, body_, launch_, finish_)                                              \
    static const struct eg_unit_meta var = {                                                                       \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                        \
        .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = function_, IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), \
        .body = &body_, .launch = &launch_, \
        .finish = finish_, }
SEG_UNIT(unit_sg_cls, "dsg__cls", 0xF1, "sgCls", sg_cls_body, launch_any, NULL);
SEG_UNIT(unit_sg_k0, "dsg__k0", 0xF2, "sgK0", sg_branch_body, launch_any, &finish_one);
SEG_UNIT(unit_sg_k1, "dsg__k1", 0xF3, "sgK1", sg_branch_body, launch_any, &finish_one);
COUNT_UNIT(unit_sgf, "dsgf", 0xF4, "sgf", count1_body, launch_any);
SEG_UNIT(unit_dg_k0, "ddg__k0", 0xF5, "dgK0", dg_branch_body, launch_any, &finish_one);
SEG_UNIT(unit_dg_k1, "ddg__k1", 0xF6, "dgK1", dg_branch_body, launch_any, &finish_one);
SEG_UNIT(unit_dg_sweep, "ddg__sweep", 0xF7, "dgSweep", dg_sweep_body, launch_count_active, &finish_one);
COUNT_UNIT(unit_dgf, "ddgf", 0xF8, "dgf", count1_body, launch_any);

/* dsg64 and ddg64: dsg and ddg stating block 64, every kernel compiled for at most 64 threads per block and idle in a block of another size. */
SEG_REF(ref_sg64_cls, "dsg64__cls", 0xB1);
SEG_REF(ref_sg64_k0, "dsg64__k0", 0xB2);
SEG_REF(ref_sg64_k1, "dsg64__k1", 0xB3);
SEG_REF(ref_dg64_k0, "ddg64__k0", 0xB5);
SEG_REF(ref_dg64_k1, "ddg64__k1", 0xB6);
SEG_REF(ref_dg64_sweep, "ddg64__sweep", 0xB7);
static const struct eg_unit_ref* const sg64_branches[] = { &ref_sg64_k0, &ref_sg64_k1 };
static const struct eg_unit_ref* const dg64_branches[] = { &ref_dg64_k0, &ref_dg64_k1 };
DISPATCH(disp_sg64_cls, EG_DISPATCH_SEGMENTED, 1, -1, -1, NULL, "dsg64", NULL, NULL);
DISPATCH(disp_sg64_branch, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_sg64_cls, "dsg64", sg64_branches, NULL);
DISPATCH(disp_dg64_branch, EG_DISPATCH_SEGMENTED, 5, 6, 4, NULL, "ddg64", dg64_branches, &ref_dg64_sweep);
DISPATCH(disp_dg64_sweep, EG_DISPATCH_SWITCH, -1, -1, -1, NULL, "ddg64", NULL, NULL);
static const struct eg_unit_dispatch* const sg64_cls_list[] = { &disp_sg64_cls };
static const struct eg_unit_dispatch* const sg64_branch_list[] = { &disp_sg64_branch };
static const struct eg_unit_dispatch* const dg64_branch_list[] = { &disp_dg64_branch };
static const struct eg_unit_dispatch* const dg64_sweep_list[] = { &disp_dg64_sweep };
SEG_BODY(sg64_cls_body, sg_cls_slots, 2, sg64_cls_list);
SEG_BODY(sg64_branch_body, sg_k_slots, 5, sg64_branch_list);
SEG_BODY(dg64_branch_body, dg_k_slots, 8, dg64_branch_list);
SEG_BODY(dg64_sweep_body, dg_sweep_slots, 6, dg64_sweep_list);
SEG_UNIT(unit_sg64_cls, "dsg64__cls", 0xB1, "sgCls64", sg64_cls_body, launch_64, NULL);
SEG_UNIT(unit_sg64_k0, "dsg64__k0", 0xB2, "sgK0_64", sg64_branch_body, launch_64, &finish_one);
SEG_UNIT(unit_sg64_k1, "dsg64__k1", 0xB3, "sgK1_64", sg64_branch_body, launch_64, &finish_one);
SEG_UNIT(unit_dg64_k0, "ddg64__k0", 0xB5, "dgK0_64", dg64_branch_body, launch_64, &finish_one);
SEG_UNIT(unit_dg64_k1, "ddg64__k1", 0xB6, "dgK1_64", dg64_branch_body, launch_64, &finish_one);
SEG_UNIT(unit_dg64_sweep, "ddg64__sweep", 0xB7, "dgSweep64", dg64_sweep_body, launch_count_active64, &finish_one);

/* dsg32 and ddg32: dsg and ddg with int32 class slots (the class plane eagle makes is then int32); the same branch kernels, the classes
 * written as int by sgCls32, dgK0_32 and dgK1_32. */
SLOT(slot_sg32_class, EG_ROLE_MUTABLE, EG_DTYPE_INT32, 0, NULL, "sg_class");
SLOT(slot_dg32_class, EG_ROLE_MUTABLE, EG_DTYPE_INT32, 0, NULL, "dg_class");
static const struct eg_unit_slot* const sg32_cls_slots[] = { &slot_limit, &slot_sg32_class };
static const struct eg_unit_slot* const dg32_k_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_dg_offsets,
                                                           &slot_dg32_class, &slot_dg_stale, &slot_pos };
SEG_REF(ref_sg32_cls, "dsg32__cls", 0xA1);
SEG_REF(ref_sg32_k0, "dsg32__k0", 0xA2);
SEG_REF(ref_sg32_k1, "dsg32__k1", 0xA3);
SEG_REF(ref_dg32_k0, "ddg32__k0", 0xA5);
SEG_REF(ref_dg32_k1, "ddg32__k1", 0xA6);
SEG_REF(ref_dg32_sweep, "ddg32__sweep", 0xA7);
static const struct eg_unit_ref* const sg32_branches[] = { &ref_sg32_k0, &ref_sg32_k1 };
static const struct eg_unit_ref* const dg32_branches[] = { &ref_dg32_k0, &ref_dg32_k1 };
DISPATCH(disp_sg32_cls, EG_DISPATCH_SEGMENTED, 1, -1, -1, NULL, "dsg32", NULL, NULL);
DISPATCH(disp_sg32_branch, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_sg32_cls, "dsg32", sg32_branches, NULL);
DISPATCH(disp_dg32_branch, EG_DISPATCH_SEGMENTED, 5, 6, 4, NULL, "ddg32", dg32_branches, &ref_dg32_sweep);
DISPATCH(disp_dg32_sweep, EG_DISPATCH_SWITCH, -1, -1, -1, NULL, "ddg32", NULL, NULL);
static const struct eg_unit_dispatch* const sg32_cls_list[] = { &disp_sg32_cls };
static const struct eg_unit_dispatch* const sg32_branch_list[] = { &disp_sg32_branch };
static const struct eg_unit_dispatch* const dg32_branch_list[] = { &disp_dg32_branch };
static const struct eg_unit_dispatch* const dg32_sweep_list[] = { &disp_dg32_sweep };
SEG_BODY(sg32_cls_body, sg32_cls_slots, 2, sg32_cls_list);
SEG_BODY(sg32_branch_body, sg_k_slots, 5, sg32_branch_list);
SEG_BODY(dg32_branch_body, dg32_k_slots, 8, dg32_branch_list);
SEG_BODY(dg32_sweep_body, dg_sweep_slots, 6, dg32_sweep_list);
SEG_UNIT(unit_sg32_cls, "dsg32__cls", 0xA1, "sgCls32", sg32_cls_body, launch_any, NULL);
SEG_UNIT(unit_sg32_k0, "dsg32__k0", 0xA2, "sgK0", sg32_branch_body, launch_any, &finish_one);
SEG_UNIT(unit_sg32_k1, "dsg32__k1", 0xA3, "sgK1", sg32_branch_body, launch_any, &finish_one);
SEG_UNIT(unit_dg32_k0, "ddg32__k0", 0xA5, "dgK0_32", dg32_branch_body, launch_any, &finish_one);
SEG_UNIT(unit_dg32_k1, "ddg32__k1", 0xA6, "dgK1_32", dg32_branch_body, launch_any, &finish_one);
SEG_UNIT(unit_dg32_sweep, "ddg32__sweep", 0xA7, "dgSweep", dg32_sweep_body, launch_count_active, &finish_one);


/* The AUTO group "dsga": the host fixture's "sga" on the device (see test/fixture_unit.c). */
SLOT(slot_sga_offsets, EG_ROLE_LOOKUP, EG_DTYPE_INT64, 0, NULL, "sga_offsets");
SLOT(slot_sga_class, EG_ROLE_MUTABLE, EG_DTYPE_INT64, 0, NULL, "sga_class");
SLOT(slot_sga_mix, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, 0, NULL, "sga_mix");
SLOT(slot_how, EG_ROLE_MUTABLE, EG_DTYPE_REAL, 0, NULL, "how");
static const struct eg_unit_slot* const sga_k_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_sga_offsets, &slot_how };
static const struct eg_unit_slot* const sga_cls_slots[] = { &slot_limit, &slot_sga_class };
static const struct eg_unit_slot* const sga_auto_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_sga_mix, &slot_how };
SEG_REF(ref_sga_cls, "dsga__cls", 0x91);
SEG_REF(ref_sga_k0, "dsga__k0", 0x92);
SEG_REF(ref_sga_k1, "dsga__k1", 0x93);
static const struct eg_unit_ref* const sga_branches[] = { &ref_sga_k0, &ref_sga_k1 };
DISPATCH(disp_sga_cls, EG_DISPATCH_SEGMENTED, 1, -1, -1, NULL, "dsga", NULL, NULL);
DISPATCH(disp_sga_branch, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_sga_cls, "dsga", sga_branches, NULL);
static const struct eg_unit_dispatch* const sga_cls_list[] = { &disp_sga_cls };
static const struct eg_unit_dispatch* const sga_branch_list[] = { &disp_sga_branch };
SEG_BODY(sga_cls_body, sga_cls_slots, 2, sga_cls_list);
SEG_BODY(sga_branch_body, sga_k_slots, 6, sga_branch_list);
SEG_UNIT(unit_sga_cls, "dsga__cls", 0x91, "sgCls", sga_cls_body, launch_any, NULL);
SEG_UNIT(unit_sga_k0, "dsga__k0", 0x92, "sgaK0", sga_branch_body, launch_any, &finish_one);
SEG_UNIT(unit_sga_k1, "dsga__k1", 0x93, "sgaK1", sga_branch_body, launch_any, &finish_one);
#define COST(var, ...) static const struct eg_branch_cost var = { sizeof(struct eg_branch_cost), __VA_ARGS__ }
#define AUTO_SET(name_, byte)                                                                                            \
    COST(cost_##name_##_0, AUTO_COST_##name_##_0);                                                                       \
    COST(cost_##name_##_1, AUTO_COST_##name_##_1);                                                                       \
    static const struct eg_branch_cost* const costs_##name_[] = { &cost_##name_##_0, &cost_##name_##_1 };                 \
    static const struct eg_unit_dispatch disp_sga_##name_ = { .struct_size = sizeof(struct eg_unit_dispatch),           \
        .strategy = EG_DISPATCH_AUTO, .mix_slot = 4, .class_slot = -1, .stale_slot = -1, .offsets_slot = -1,           \
        .classify = &ref_sga_cls, .name = "dsga", .k = 2, .branches = sga_branches, .branch_costs = costs_##name_,      \
        .cost_flags = AUTO_FLAGS_##name_ };                                                                              \
    static const struct eg_unit_dispatch* const sga_##name_##_list[] = { &disp_sga_##name_ };                            \
    SEG_BODY(sga_##name_##_body, sga_auto_slots, 6, sga_##name_##_list);                                                 \
    SEG_UNIT(unit_sga_##name_, "dsga_" #name_, byte, "sga", sga_##name_##_body, launch_any, &finish_one)
AUTO_SET(rare, 0x94);
AUTO_SET(even, 0x95);
AUTO_SET(scalar, 0x96);
AUTO_SET(heavy, 0x97);

/* dscat / dscatp: the checked and unchecked builds of one data-indexed accumulate (slots idx, jdx, val, acc, tbl, fault; see fixture_device.cu). */
static const int64_t scat_tbl_shape[] = { 8 }, scat_fault_shape[] = { 2 };
SLOT(slot_sidx, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, 0, NULL, "idx");
SLOT(slot_sjdx, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, 0, NULL, "jdx");
SLOT(slot_sval, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, 0, NULL, "val");
ZSLOT(slot_sacc, EG_DTYPE_REAL, 0, NULL, "acc");
static const struct eg_unit_slot slot_stbl = { .struct_size = sizeof(struct eg_unit_slot), .flags = EG_SLOT_SHARED, .role = EG_ROLE_LOOKUP, .dtype = EG_DTYPE_REAL,
                                               .rank = 1, .like_slot = -1, .shape = scat_tbl_shape, .name = "tbl" };
static const struct eg_unit_slot slot_sfault = { .struct_size = sizeof(struct eg_unit_slot), .flags = EG_SLOT_SHARED, .role = EG_ROLE_LOOKUP, .dtype = EG_DTYPE_INT64,
                                                 .rank = 1, .like_slot = -1, .shape = scat_fault_shape, .name = "fault" };
static const struct eg_unit_slot* const scat_slots[] = { &slot_sidx, &slot_sjdx, &slot_sval, &slot_sacc, &slot_stbl, &slot_sfault };
static const struct eg_unit_body scat_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 6, .slots = scat_slots };
static const struct eg_unit_body scatp_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 5, .slots = scat_slots };
MADE_UNIT(unit_dscatp, "dscatp", 0xF2, "dscatp", scatp_body, launch_any);
static const struct eg_unit_meta unit_dscat = {
    .struct_size = sizeof(struct eg_unit_meta), .flags = EG_UNIT_CHECKED, .name = "dscat", .digest = DIGEST(0xF1), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = "dscat", IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), .body = &scat_body,
    .launch = &launch_any, .fault_slot = 5 };
static const struct eg_unit_meta unit_dscat_badshape = {
    .struct_size = sizeof(struct eg_unit_meta), .flags = EG_UNIT_CHECKED, .name = "dscat_badshape", .digest = DIGEST(0xF3), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = "dscat", IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), .body = &scat_body,
    .launch = &launch_any, .fault_slot = 4 };

/* dbrkat: sets the uint32 cell `stop` to 1 when the uint32 cell `counter` (a WHILE's iteration index) reads 3. */
SLOT(slot_ctr, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, 0, NULL, "counter");
SLOT(slot_stop, EG_ROLE_MUTABLE, EG_DTYPE_UINT32, 0, NULL, "stop");
static const struct eg_unit_slot* const brkat_slots[] = { &slot_ctr, &slot_stop };
static const struct eg_unit_body brkat_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .slots = brkat_slots };
MADE_UNIT(unit_dbrkat, "dbrkat", 0xDE, "dbrkat", brkat_body, launch_any);

/* Cells of every op over a prefix set (rows of 4): slots tot, tot_comp, mn, mx, x, (ik,) index_count; float64, float32, banded. */
ACC(slot_mn, "mn");
static const int32_t pall_tot[] = { 0 }, pall_comp[] = { 1 }, pall_mn[] = { 2 }, pall_mx[] = { 3 };
static const struct eg_unit_cell pall_sum = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_SUM, .columns = 1,
                                              .slots = pall_tot, .name = "tot", .comp_slots = pall_comp };
static const struct eg_unit_cell pall_min = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_MIN, .columns = 1,
                                              .slots = pall_mn, .name = "mn" };
static const struct eg_unit_cell pall_max = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_MAX, .columns = 1,
                                              .slots = pall_mx, .name = "mx" };
static const struct eg_unit_cell* const pall_cells[] = { &pall_sum, &pall_min, &pall_max };
SLOT(slot_ik, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, 0, NULL, "ik");
static const struct eg_unit_slot* const pall_slots[] = { &slot_tot, &slot_tot_c, &slot_mn, &slot_mx, &slot_x, &slot_icount };
static const struct eg_unit_slot* const pallb_slots[] = { &slot_tot, &slot_tot_c, &slot_mn, &slot_mx, &slot_x, &slot_ik, &slot_icount };
#define PALL_BODY(var, n_, slots_) static const struct eg_unit_body var = { .struct_size = sizeof(struct eg_unit_body), \
    .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = n_, .n_cells = 3, .cell_row = 4, .slots = slots_, .cells = pall_cells }
PALL_BODY(pall_body, 6, pall_slots);
PALL_BODY(pallb_body, 7, pallb_slots);
#define PREFIX_LAUNCH(var, count_) static const struct eg_unit_launch var = { .struct_size = sizeof(struct eg_unit_launch), \
    .active_map_slot = -1, .active_count_slot = -1, .index_map_slot = -1, .index_count_slot = count_, .group = 1 }
PREFIX_LAUNCH(launch_pall, 5);
PREFIX_LAUNCH(launch_pallb, 6);
#define TYPED_UNIT(var, name_, byte, scalar_, body_, launch_)                                               \
    static const struct eg_unit_meta var = {                                                                \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                 \
        .pattern = EG_PATTERN_PURE, .precision = scalar_, CUDA_TARGET(.entry = name_, IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), \
        .body = &body_, .launch = &launch_ }
TYPED_UNIT(unit_dpall, "dpall", 0xF2, EG_PRECISION_FLOAT64, pall_body, launch_pall);
TYPED_UNIT(unit_dpallf, "dpallf", 0xF3, EG_PRECISION_FLOAT32, pall_body, launch_pall);
TYPED_UNIT(unit_dpallb, "dpallb", 0xF4, EG_PRECISION_EMULATED, pallb_body, launch_pallb);

/* dsetcells: the SUM cell over a set with a map and a count (refused in a recording before any launch). */
static const struct eg_unit_slot* const setcells_slots[] = { &slot_tot, &slot_tot_c, &slot_x, &slot_map, &slot_live };
static const struct eg_unit_body setcells_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 5, .n_cells = 1, .cell_row = 4, .slots = setcells_slots, .cells = cell_psum_list };
static const struct eg_unit_launch launch_setcells = { .struct_size = sizeof(struct eg_unit_launch), .active_map_slot = 3,
    .active_count_slot = 4, .index_map_slot = -1, .index_count_slot = -1, .group = 1 };
static const struct eg_unit_meta unit_dsetcells = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "dsetcells", .digest = DIGEST(0xFA), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = "dprefixsum", IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)), .body = &setcells_body, .launch = &launch_setcells,
    };

/* dts: a split unit of a team stage "dteam" that writes the plane "cross", a stage "dsum" with a SUM cell "tot" of rows of 4 over it,
 * and a stage "dtread" that reads both and folds its companion into the caller's acc. */
SLOT(slot_cross_w, EG_ROLE_MUTABLE, EG_DTYPE_REAL, 0, NULL, "cross");
SLOT(slot_cross_r, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, 0, NULL, "cross");
SLOT(slot_tot_r, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, 0, NULL, "tot");
static const struct eg_unit_slot* const team_slots[] = { &slot_x, &slot_cross_w };
static const struct eg_unit_body team_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 2, .slots = team_slots };
static const struct eg_unit_slot* const sum_slots[] = { &slot_tot, &slot_tot_c, &slot_cross_r };
static const struct eg_unit_body sum_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 3, .n_cells = 1, .cell_row = 4, .slots = sum_slots, .cells = cell_psum_list };
static const struct eg_unit_slot* const tread_slots[] = { &slot_acc, &slot_acc_c, &slot_x, &slot_cross_r, &slot_tot_r, &slot_y };
COMP(comp_tread);
static const struct eg_unit_companion* const comp_tread_list[] = { &comp_tread };
static const struct eg_unit_body tread_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 6, .n_companions = 1, .slots = tread_slots, .companions = comp_tread_list };
TYPED_UNIT(unit_dteam, "dteam", 0xF5, EG_PRECISION_FLOAT64, team_body, launch_any);
TYPED_UNIT(unit_dsum, "dsum", 0xFB, EG_PRECISION_FLOAT64, sum_body, launch_any);
static const struct eg_unit_meta unit_dtread = { .struct_size = sizeof(struct eg_unit_meta), .name = "dtread", .digest = DIGEST(0xF6),
    .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64,
    CUDA_TARGET(.entry = "dtread", .n_folds = 1, .folds = (const char* const[]){ "dtread__fold" },
        IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)),
    .body = &tread_body, .launch = &launch_any };
static const struct eg_unit_team team_lanes32 = { .struct_size = sizeof(struct eg_unit_team), .grid = EG_GRID_LANES, .threads = 32,
    .warps = 1, .lanes = 32, .groups = 1, .keyed = -1, .of_slot = -1, .status_plane = -1, .of_stage = -1 };
static const struct eg_unit_ref dteam_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "dteam", .digest = DIGEST(0xF5) };
static const struct eg_unit_ref dtread_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "dtread", .digest = DIGEST(0xF6) };
static const char* const tot_names[] = { "tot" };
static const struct eg_unit_ref dsum_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "dsum", .digest = DIGEST(0xFB) };
static const struct eg_unit_stage dts_stage0 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &dteam_ref, .team = &team_lanes32 };
static const struct eg_unit_stage dts_stage2 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &dsum_ref, .n_cells_out = 1,
    .cells_out = tot_names };
static const struct eg_unit_stage dts_stage1 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &dtread_ref, .n_cells_in = 1,
    .cells_in = tot_names };
static const struct eg_unit_stage* const dts_stages[] = { &dts_stage0, &dts_stage2, &dts_stage1 };
static const struct eg_unit_cell dts_cell = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_SUM, .internal = 1,
                                              .columns = 1, .name = "tot" };
static const struct eg_unit_cell* const dts_cells[] = { &dts_cell };
static const struct eg_unit_team_plane dts_cross = { .struct_size = sizeof(struct eg_unit_team_plane), .dtype = EG_DTYPE_REAL,
    .unit = EG_UNIT_SAMPLE, .layout = EG_LAYOUT_PLANE_MAJOR, .wide = EG_WIDE_NONE, .keyed = -1, .target_slot = -1, .size = 1,
    .name = "cross", .target_stage = -1 };
static const struct eg_unit_team_plane* const dts_planes[] = { &dts_cross };
static const struct eg_unit_slot* const dts_slots[] = { &slot_y, &slot_x, &slot_acc, &slot_acc_c };
static const struct eg_unit_body dts_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 4, .n_cells = 1, .n_team_planes = 1, .slots = dts_slots, .cells = dts_cells, .team_planes = dts_planes };
static const struct eg_unit_meta unit_dts = {
    .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, .name = "dts", .digest = DIGEST(0xF7), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .n_stages = 3, .stages = dts_stages, .body = &dts_body,
    .launch = &launch_any };

/* dbadteamcell: "dts" with its SUM cell's stage run by a team, which the loader refuses. */
static const struct eg_unit_stage dbadteamcell_stage2 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &dsum_ref, .team = &team_lanes32,
    .n_cells_out = 1, .cells_out = tot_names };
static const struct eg_unit_stage* const dbadteamcell_stages[] = { &dts_stage0, &dbadteamcell_stage2, &dts_stage1 };
static const struct eg_unit_meta unit_dbadteamcell = {
    .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, .name = "dbadteamcell", .digest = DIGEST(0xFC), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .n_stages = 3, .stages = dbadteamcell_stages, .body = &dts_body,
    .launch = &launch_any };

/* donce: a split unit of a sample stage "donca" (y = 2 x) and a stage "doncb" that runs once and stores the sample count plus 100 into the
 * plane "t": the device twin of the host fixture "oncesplit". */
SLOT(slot_once_t, EG_ROLE_PLANE_OUT, EG_DTYPE_REAL, 0, NULL, "t");
static const struct eg_unit_slot* const donca_slots[] = { &slot_y, &slot_x };
static const struct eg_unit_slot* const doncb_slots[] = { &slot_once_t };
static const struct eg_unit_slot* const donce_slots[] = { &slot_y, &slot_x, &slot_once_t };
static const struct eg_unit_body donca_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 2, .slots = donca_slots };
static const struct eg_unit_body doncb_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 1, .slots = doncb_slots };
static const struct eg_unit_body donce_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 3, .slots = donce_slots };
TYPED_UNIT(unit_donca, "donca", 0xE7, EG_PRECISION_FLOAT64, donca_body, launch_any);
TYPED_UNIT(unit_doncb, "doncb", 0xE8, EG_PRECISION_FLOAT64, doncb_body, launch_any);
static const struct eg_unit_ref donca_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "donca", .digest = DIGEST(0xE7) };
static const struct eg_unit_ref doncb_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "doncb", .digest = DIGEST(0xE8) };
static const struct eg_unit_stage donce_stage0 = { .struct_size = sizeof(struct eg_unit_stage), .keyed = -1, .unit = &donca_ref };
static const struct eg_unit_stage donce_stage1 = { .struct_size = sizeof(struct eg_unit_stage), .space = EG_STAGE_RUN, .keyed = -1, .unit = &doncb_ref };
static const struct eg_unit_stage* const donce_stages[] = { &donce_stage0, &donce_stage1 };
static const struct eg_unit_meta unit_donce = {
    .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, .name = "donce", .digest = DIGEST(0xE9), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .n_stages = 2, .stages = donce_stages, .body = &donce_body,
    .launch = &launch_any };

/* dsco: an ordered scatter, a team stage "dord" over chunks of the samples; its drop flags are the team plane "status". */
SLOT(slot_o, EG_ROLE_MUTABLE, EG_DTYPE_REAL, 0, NULL, "o");
SLOT(slot_key, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, 0, NULL, "key");
SLOT(slot_w, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, 0, NULL, "w");
SLOT(slot_status, EG_ROLE_MUTABLE, EG_DTYPE_INT32, 0, NULL, "status");
static const struct eg_unit_slot* const dord_slots[] = { &slot_o, &slot_key, &slot_w, &slot_status };
static const struct eg_unit_body dord_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_CROSS_SAMPLE_WRITE,
    .n_slots = 4, .slots = dord_slots };
TYPED_UNIT(unit_dord, "dord", 0xF8, EG_PRECISION_FLOAT64, dord_body, launch_any);
static const struct eg_unit_team team_chunks = { .struct_size = sizeof(struct eg_unit_team), .grid = EG_GRID_CHUNKS, .threads = 32,
    .warps = 1, .lanes = 32, .groups = 1, .keyed = -1, .of_slot = 0, .status_plane = 0, .of_stage = -1 };
static const struct eg_unit_ref dord_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "dord", .digest = DIGEST(0xF8) };
static const struct eg_unit_stage dsco_stage = { .struct_size = sizeof(struct eg_unit_stage), .unit = &dord_ref, .team = &team_chunks };
static const struct eg_unit_stage* const dsco_stages[] = { &dsco_stage };
static const struct eg_unit_team_plane dsco_status = { .struct_size = sizeof(struct eg_unit_team_plane), .dtype = EG_DTYPE_INT32,
    .unit = EG_UNIT_SAMPLE, .layout = EG_LAYOUT_PLANE_MAJOR, .wide = EG_WIDE_NONE, .keyed = -1, .target_slot = -1, .size = 1,
    .fill_promised = 1, .name = "status", .target_stage = -1 };
static const struct eg_unit_team_plane* const dsco_planes[] = { &dsco_status };
static const struct eg_unit_slot* const dsco_slots[] = { &slot_o, &slot_key, &slot_w };
static const struct eg_unit_body dsco_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_CROSS_SAMPLE_WRITE,
    .n_slots = 3, .n_team_planes = 1, .scatter_chunks = 4, .slots = dsco_slots, .team_planes = dsco_planes };
static const struct eg_unit_meta unit_dsco = {
    .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, .name = "dsco", .digest = DIGEST(0xF9), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .n_stages = 1, .stages = dsco_stages, .body = &dsco_body,
    .launch = &launch_any };

/* dwin32 / dwin64: the device twins of the host "winsplit": a team stage "dwinw.." offers each sample number to the winner of its key
 * through the ONCE team plane "win" of 4 sample numbers (uint32 in a unit of 4-byte addresses, uint64 in one of 8), promised all ones at
 * the start of every run; the sample stage "dwinr.." reads key i % 4 back as y[i], -1 where no sample won. */
SLOT(slot_win32, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, 0, NULL, "win");
SLOT(slot_win64, EG_ROLE_LOOKUP, EG_DTYPE_UINT64, 0, NULL, "win");
static const struct eg_unit_slot* const dwinw32_slots[] = { &slot_x, &slot_win32 };
static const struct eg_unit_slot* const dwinw64_slots[] = { &slot_x, &slot_win64 };
static const struct eg_unit_slot* const dwinr32_slots[] = { &slot_y, &slot_win32 };
static const struct eg_unit_slot* const dwinr64_slots[] = { &slot_y, &slot_win64 };
static const struct eg_unit_body dwinw32_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_CROSS_SAMPLE_WRITE,
    .n_slots = 2, .slots = dwinw32_slots };
static const struct eg_unit_body dwinw64_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_CROSS_SAMPLE_WRITE,
    .n_slots = 2, .slots = dwinw64_slots };
static const struct eg_unit_body dwinr32_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 2, .slots = dwinr32_slots };
static const struct eg_unit_body dwinr64_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 2, .slots = dwinr64_slots };
/* A stage unit of @p bytes_ addresses whose kernel is its own name. */
#define WIDTH_STAGE_UNIT(var, name_, byte, bytes_, body_)                                                              \
    static const struct eg_unit_meta var = {                                                                         \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE, \
        .precision = EG_PRECISION_FLOAT64, .address_bytes = bytes_, .n_targets = 1,                                     \
        .targets = (const struct eg_unit_target* const[]){ EG_TEST_TARGET(EG_TARGET_KEY_CUDA, .entry = name_,          \
            IMAGE_FACTS("fixture__image", "fixture__image_size", EG_FACT_IMAGE_FORMAT_FATBIN)) },                     \
        .body = &body_, .launch = &launch_any }
WIDTH_STAGE_UNIT(unit_dwinw32, "dwinw32", 0xB1, EG_TEST_ADDRESS_BYTES, dwinw32_body);
WIDTH_STAGE_UNIT(unit_dwinr32, "dwinr32", 0xB2, EG_TEST_ADDRESS_BYTES, dwinr32_body);
WIDTH_STAGE_UNIT(unit_dwinw64, "dwinw64", 0xB3, 8, dwinw64_body);
WIDTH_STAGE_UNIT(unit_dwinr64, "dwinr64", 0xB4, 8, dwinr64_body);
#define WIN_REF(var, name_, byte) \
    static const struct eg_unit_ref var = { .struct_size = sizeof(struct eg_unit_ref), .name = name_, .digest = DIGEST(byte) }
WIN_REF(dwinw32_ref, "dwinw32", 0xB1);
WIN_REF(dwinr32_ref, "dwinr32", 0xB2);
WIN_REF(dwinw64_ref, "dwinw64", 0xB3);
WIN_REF(dwinr64_ref, "dwinr64", 0xB4);
static const struct eg_unit_stage dwin32_stage0 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &dwinw32_ref, .team = &team_lanes32 };
static const struct eg_unit_stage dwin32_stage1 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &dwinr32_ref };
static const struct eg_unit_stage dwin64_stage0 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &dwinw64_ref, .team = &team_lanes32 };
static const struct eg_unit_stage dwin64_stage1 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &dwinr64_ref };
static const struct eg_unit_stage* const dwin32_stages[] = { &dwin32_stage0, &dwin32_stage1 };
static const struct eg_unit_stage* const dwin64_stages[] = { &dwin64_stage0, &dwin64_stage1 };
#define ONCE_PLANE(var, dtype_, fill_, name_)                                                                                 \
    static const struct eg_unit_team_plane var = { .struct_size = sizeof(struct eg_unit_team_plane), .dtype = dtype_,         \
        .unit = EG_UNIT_ONCE, .layout = EG_LAYOUT_FLAT, .wide = EG_WIDE_NONE, .keyed = -1, .target_slot = -1, .size = 4,  \
        .fill = fill_, .name = name_, .target_stage = -1, .fill_promised = 1 };                                               \
    static const struct eg_unit_team_plane* const var##_list[] = { &var }
ONCE_PLANE(dwin32_plane, EG_DTYPE_UINT32, -1, "win");
ONCE_PLANE(dwin64_plane, EG_DTYPE_UINT64, -1, "win");
static const struct eg_unit_slot* const dwin_slots[] = { &slot_y, &slot_x };
#define WIN_SPLIT_UNIT(var, name_, byte, bytes_, plane_, stages_)                                                              \
    static const struct eg_unit_body var##_body = { .struct_size = sizeof(struct eg_unit_body),                               \
        .access = EG_ACCESS_CROSS_SAMPLE_WRITE, .n_slots = 2, .slots = dwin_slots, .n_team_planes = 1, .team_planes = plane_##_list }; \
    static const struct eg_unit_meta var = { .struct_size = sizeof(struct eg_unit_meta), .address_bytes = bytes_, .name = name_, \
        .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, .n_stages = 2, .stages = stages_, \
        .body = &var##_body, .launch = &launch_any }
WIN_SPLIT_UNIT(unit_dwin32, "dwin32", 0xB5, EG_TEST_ADDRESS_BYTES, dwin32_plane, dwin32_stages);
WIN_SPLIT_UNIT(unit_dwin64, "dwin64", 0xB6, 8, dwin64_plane, dwin64_stages);

/* dfill: a split unit of a sample stage "dfillr" (y[i] = f[i % 4]) and a once stage "dfillw" that overwrites the ONCE team plane "f"
 * of 4 doubles with -7; "f" is promised 3.0 at the start of every run, so every run reads 3.0. */
SLOT(slot_fill_r, EG_ROLE_LOOKUP, EG_DTYPE_REAL, 0, NULL, "f");
SLOT(slot_fill_w, EG_ROLE_MUTABLE, EG_DTYPE_REAL, 0, NULL, "f");
static const struct eg_unit_slot* const dfillr_slots[] = { &slot_y, &slot_fill_r };
static const struct eg_unit_slot* const dfillw_slots[] = { &slot_fill_w };
static const struct eg_unit_body dfillr_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 2, .slots = dfillr_slots };
static const struct eg_unit_body dfillw_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 1, .slots = dfillw_slots };
TYPED_UNIT(unit_dfillr, "dfillr", 0xB7, EG_PRECISION_FLOAT64, dfillr_body, launch_any);
TYPED_UNIT(unit_dfillw, "dfillw", 0xB8, EG_PRECISION_FLOAT64, dfillw_body, launch_any);
WIN_REF(dfillr_ref, "dfillr", 0xB7);
WIN_REF(dfillw_ref, "dfillw", 0xB8);
static const struct eg_unit_stage dfill_stage0 = { .struct_size = sizeof(struct eg_unit_stage), .keyed = -1, .unit = &dfillr_ref };
static const struct eg_unit_stage dfill_stage1 = { .struct_size = sizeof(struct eg_unit_stage), .space = EG_STAGE_RUN, .keyed = -1,
    .unit = &dfillw_ref };
static const struct eg_unit_stage* const dfill_stages[] = { &dfill_stage0, &dfill_stage1 };
ONCE_PLANE(dfill_plane, EG_DTYPE_REAL, 3, "f");
static const struct eg_unit_slot* const dfill_slots[] = { &slot_y };
static const struct eg_unit_body dfill_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 1, .slots = dfill_slots, .n_team_planes = 1, .team_planes = dfill_plane_list };
static const struct eg_unit_meta unit_dfill = {
    .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, .name = "dfill", .digest = DIGEST(0xB9),
    .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, .n_stages = 2, .stages = dfill_stages, .body = &dfill_body,
    .launch = &launch_any };

static const struct eg_unit_meta* const units[] = { &unit_dpall, &unit_dpallf, &unit_dpallb, &unit_dsetcells, &unit_dteam, &unit_dsum,
                                                    &unit_dtread, &unit_dts, &unit_donca, &unit_doncb, &unit_donce, &unit_dbadteamcell, &unit_dord, &unit_dsco, &unit_axpy, &unit_axpy64, &unit_axpyhosted, &unit_axpytwocuda, &unit_axpywide, &unit_axpywrongn, &unit_boxdev, &unit_banded, &unit_nofn,
                                                    &unit_noimg, &unit_dcells, &unit_dkeyed, &unit_dkeyed64, &unit_dkeyednf, &unit_dkeyedh, &unit_dsplit, &unit_fat129, &unit_ptx129, &unit_otherarch, &unit_dprefix, &unit_dprefixsum, &unit_dcount, &unit_dcount1, &unit_dcount1a, &unit_dauto, &unit_dautorange, &unit_dautoactive, &unit_dosc, &unit_dosc2, &unit_dosc32, &unit_doscwide, &unit_dosc8c32, &unit_dwinw32, &unit_dwinr32, &unit_dwinw64, &unit_dwinr64, &unit_dwin32, &unit_dwin64, &unit_dfillr, &unit_dfillw, &unit_dfill, &unit_sg64_cls, &unit_sg64_k0, &unit_sg64_k1, &unit_dg64_k0, &unit_dg64_k1, &unit_dg64_sweep, &unit_sg32_cls, &unit_sg32_k0, &unit_sg32_k1, &unit_dg32_k0, &unit_dg32_k1, &unit_dg32_sweep, &unit_dlookup,
                                                    &unit_sg_cls, &unit_sg_k0, &unit_sg_k1, &unit_sgf, &unit_dg_k0, &unit_dg_k1, &unit_dg_sweep, &unit_dgf,
                                                    &unit_sga_cls, &unit_sga_k0, &unit_sga_k1, &unit_sga_rare, &unit_sga_even, &unit_sga_scalar, &unit_sga_heavy, &unit_dscat, &unit_dscatp, &unit_dscat_badshape, &unit_dbrkat };

static const struct eg_library_meta library = {
    .struct_size = sizeof(struct eg_library_meta), .schema_major = EG_META_SCHEMA_MAJOR, .n_units = sizeof(units) / sizeof(units[0]), .units = units,
};

__attribute__((visibility("default"))) const struct eg_library_meta* eg_unit_library_meta(void) { return &library; }
