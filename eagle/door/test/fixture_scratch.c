/* SPDX-License-Identifier: Apache-2.0 */

/*
 * Units without stages that hold per-sample scratch: each lists the LOOKUP
 * slots "held" (three values per sample) and "spare" (one) and two SAMPLE
 * scratch planes of those names, which the door makes with the plan and hands
 * to the kernel. The kernels are fixture_scratch.cu's.
 *
 * - hold: y = 6 x + 1 (slots y, x).
 *
 * - holdstep: a finishing unit, k <- k + 1 up to limit (slots k, limit, mask,
 *   finished).
 *
 * - holdauto: an automatic unit with a fused and a persistent entry,
 *   y = 6 x + 1 in one step (slots y, x, mask, finished, step_word).
 *
 * - holdgroup: hold over groups of 8 threads, whose own scratch "work" (one value
 *   per thread) the door makes too; planned and never launched.
 *
 * - hs__k0, hs__k1, hs__cls: a SEGMENTED group sorted once, two branches and
 *   the classify unit.
 *
 * - hm__k0, hm__k1, hm__sweep: a SEGMENTED group whose classes move, two
 *   branches and the sweep.
 *
 * - holdlin (digest byte 0x20), its taping twin (0x21) and its step vjp
 *   holdlin_vjp (0x22): a recorded step x <- a x + b.
 */
#include "eagle/door/eg_door.h"
#include "eagle/door/eg_unit_meta.h"
#include "target_rows.h"

#define DIGEST(c)                                                              \
    { c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c,  \
        c, c, c, c, c, c, c, c }
#define COUNT_OF(list_) ((int32_t)(sizeof(list_) / sizeof((list_)[0])))

#define SLOT_OF(var, role_, dtype_, rank_, shape_, name_)                      \
    static const struct eg_unit_slot var                                       \
        = { .struct_size = sizeof(struct eg_unit_slot),                        \
              .role      = role_,                                              \
              .dtype     = dtype_,                                             \
              .rank      = rank_,                                              \
              .like_slot = -1,                                                 \
              .shape     = shape_,                                             \
              .name      = name_ }
#define SLOT(var, role_, dtype_, name_)                                        \
    SLOT_OF(var, role_, dtype_, 0, NULL, name_)

static const int64_t held_shape[] = { 3 }, tape_shape[] = { 2 };
SLOT_OF(s_held, EG_ROLE_LOOKUP, EG_DTYPE_REAL, 1, held_shape, "held");
SLOT(s_spare, EG_ROLE_LOOKUP, EG_DTYPE_REAL, "spare");
SLOT(s_work, EG_ROLE_LOOKUP, EG_DTYPE_REAL, "work");
SLOT(s_y, EG_ROLE_MUTABLE, EG_DTYPE_REAL, "y");
SLOT(s_x, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, "x");
SLOT(s_k, EG_ROLE_MUTABLE, EG_DTYPE_REAL, "k");
SLOT(s_limit, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, "limit");
SLOT(s_mask, EG_ROLE_TERMINATED, EG_DTYPE_BOOL, "mask");
SLOT(s_finished, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, "finished");
SLOT(s_word, EG_ROLE_LOOKUP, EG_DTYPE_INT64, "step_word");
SLOT(s_offsets, EG_ROLE_LOOKUP, EG_DTYPE_INT64, "offsets");
SLOT(s_class, EG_ROLE_MUTABLE, EG_DTYPE_INT64, "class");
SLOT(s_stale, EG_ROLE_MUTABLE, EG_DTYPE_BOOL, "stale");
SLOT(s_map, EG_ROLE_LOOKUP, EG_DTYPE_INT32, "active_map");
SLOT(s_live, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, "active_count");
SLOT(s_state, EG_ROLE_MUTABLE, EG_DTYPE_REAL, "x");
SLOT(s_t, EG_ROLE_MUTABLE, EG_DTYPE_REAL, "t");
SLOT(s_end, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, "end");
SLOT(s_a, EG_ROLE_UNIFORM, EG_DTYPE_REAL, "a");
SLOT(s_b, EG_ROLE_UNIFORM, EG_DTYPE_REAL, "b");
SLOT(s_steps, EG_ROLE_MUTABLE, EG_DTYPE_INT64, "applied_steps");
SLOT_OF(s_tape, EG_ROLE_OUT, EG_DTYPE_REAL, 1, tape_shape, "tape");
SLOT(s_on, EG_ROLE_UNIFORM, EG_DTYPE_INT64, "tape_on");
SLOT(s_ga, EG_ROLE_MUTABLE, EG_DTYPE_REAL, "bar_a");
SLOT(s_gb, EG_ROLE_MUTABLE, EG_DTYPE_REAL, "bar_b");
SLOT(s_gx, EG_ROLE_MUTABLE, EG_DTYPE_REAL, "bar_x");
SLOT(s_gt, EG_ROLE_MUTABLE, EG_DTYPE_REAL, "bar_t");
SLOT(s_gx_next, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, "bar_x_next");
SLOT(s_gt_next, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, "bar_t_next");

static const struct eg_unit_slot* const hold_slots[]
    = { &s_y, &s_x, &s_held, &s_spare };
static const struct eg_unit_slot* const group_slots[]
    = { &s_y, &s_x, &s_held, &s_spare, &s_work };
static const struct eg_unit_slot* const step_slots[]
    = { &s_k, &s_limit, &s_mask, &s_finished, &s_held, &s_spare };
static const struct eg_unit_slot* const auto_slots[]
    = { &s_y, &s_x, &s_mask, &s_finished, &s_word, &s_held, &s_spare };
static const struct eg_unit_slot* const class_slots[] = { &s_limit, &s_class };
static const struct eg_unit_slot* const sorted_slots[]
    = { &s_k, &s_limit, &s_mask, &s_finished, &s_offsets, &s_held, &s_spare };
static const struct eg_unit_slot* const moving_slots[] = { &s_k, &s_limit,
    &s_mask, &s_finished, &s_offsets, &s_class, &s_stale, &s_held, &s_spare };
static const struct eg_unit_slot* const sweep_slots[]  = { &s_k, &s_limit,
     &s_mask, &s_finished, &s_map, &s_live, &s_held, &s_spare };
static const struct eg_unit_slot* const lin_slots[] = { &s_state, &s_t, &s_mask,
    &s_finished, &s_end, &s_a, &s_b, &s_held, &s_spare };
static const struct eg_unit_slot* const twin_slots[]
    = { &s_steps, &s_state, &s_t, &s_tape, &s_end, &s_finished, &s_mask, &s_a,
          &s_b, &s_on, &s_held, &s_spare };
static const struct eg_unit_slot* const vjp_slots[] = { &s_ga, &s_gb, &s_gx,
    &s_gt, &s_gx_next, &s_gt_next, &s_x, &s_a, &s_b, &s_held, &s_spare };

#define SCRATCH(var, size_, name_)                                             \
    static const struct eg_unit_team_plane var                                 \
        = { .struct_size    = sizeof(struct eg_unit_team_plane),               \
              .dtype        = EG_DTYPE_REAL,                                   \
              .unit         = EG_UNIT_SAMPLE,                                  \
              .layout       = EG_LAYOUT_FLAT,                                  \
              .wide         = EG_WIDE_NONE,                                    \
              .keyed        = -1,                                              \
              .target_slot  = -1,                                              \
              .size         = size_,                                           \
              .name         = name_,                                           \
              .target_stage = -1 }
SCRATCH(p_held, 3, "held");
SCRATCH(p_spare, 1, "spare");
static const struct eg_unit_team_plane* const scratch[] = { &p_held, &p_spare };

#define REF(var, name_, byte_)                                                 \
    static const struct eg_unit_ref var                                        \
        = { .struct_size = sizeof(struct eg_unit_ref),                         \
              .name      = name_,                                              \
              .digest    = DIGEST(byte_) }
REF(ref_sorted_class, "hs__cls", 0x10);
REF(ref_sorted_k0, "hs__k0", 0x11);
REF(ref_sorted_k1, "hs__k1", 0x12);
REF(ref_moving_k0, "hm__k0", 0x13);
REF(ref_moving_k1, "hm__k1", 0x14);
REF(ref_moving_sweep, "hm__sweep", 0x15);
static const struct eg_unit_ref* const sorted_branches[]
    = { &ref_sorted_k0, &ref_sorted_k1 };
static const struct eg_unit_ref* const moving_branches[]
    = { &ref_moving_k0, &ref_moving_k1 };
#define DISPATCH(var, strategy_, class_, stale_, offsets_, classify_, name_,   \
    branches_, sweep_)                                                         \
    static const struct eg_unit_dispatch var                                   \
        = { .struct_size    = sizeof(struct eg_unit_dispatch),                 \
              .strategy     = strategy_,                                       \
              .mix_slot     = -1,                                              \
              .class_slot   = class_,                                          \
              .stale_slot   = stale_,                                          \
              .offsets_slot = offsets_,                                        \
              .classify     = classify_,                                       \
              .name         = name_,                                           \
              .k            = 2,                                               \
              .branches     = branches_,                                       \
              .sweep        = sweep_ };                                               \
    static const struct eg_unit_dispatch* const var##_list[] = { &var }
DISPATCH(d_class, EG_DISPATCH_SEGMENTED, 1, -1, -1, NULL, "hs", NULL, NULL);
DISPATCH(d_sorted, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_sorted_class, "hs",
    sorted_branches, NULL);
DISPATCH(d_moving, EG_DISPATCH_SEGMENTED, 5, 6, 4, NULL, "hm", moving_branches,
    &ref_moving_sweep);
DISPATCH(d_sweep, EG_DISPATCH_SWITCH, -1, -1, -1, NULL, "hm", NULL, NULL);

#define BODY(var, slots_, ...)                                                 \
    static const struct eg_unit_body var                                       \
        = { .struct_size = sizeof(struct eg_unit_body),                        \
              .access    = EG_ACCESS_SAMPLE_LOCAL,                             \
              .n_slots   = COUNT_OF(slots_),                                   \
              .slots     = slots_,                                             \
              __VA_ARGS__ }
#define HOLDS .n_team_planes = COUNT_OF(scratch), .team_planes = scratch
#define IN_GROUP(list_) .n_dispatches = 1, .dispatches = list_
BODY(hold_body, hold_slots, HOLDS);
BODY(group_body, group_slots, HOLDS);
BODY(step_body, step_slots, HOLDS);
BODY(auto_body, auto_slots, HOLDS);
BODY(class_body, class_slots, IN_GROUP(d_class_list));
BODY(sorted_body, sorted_slots, HOLDS, IN_GROUP(d_sorted_list));
BODY(moving_body, moving_slots, HOLDS, IN_GROUP(d_moving_list));
BODY(sweep_body, sweep_slots, HOLDS, IN_GROUP(d_sweep_list));
BODY(lin_body, lin_slots, HOLDS);
BODY(twin_body, twin_slots, HOLDS);
BODY(vjp_body, vjp_slots, HOLDS);

#define LAUNCH(var, map_, live_)                                               \
    static const struct eg_unit_launch var                                     \
        = { .struct_size         = sizeof(struct eg_unit_launch),              \
              .active_map_slot   = map_,                                       \
              .active_count_slot = live_,                                      \
              .index_map_slot    = -1,                                         \
              .index_count_slot  = -1,                                         \
              .group             = 1 }
LAUNCH(launch_any, -1, -1);
LAUNCH(launch_sweep, 4, 5);
static const struct eg_unit_launch launch_group
    = { .struct_size         = sizeof(struct eg_unit_launch),
          .active_map_slot   = -1,
          .active_count_slot = -1,
          .index_map_slot    = -1,
          .index_count_slot  = -1,
          .group             = 8 };

#define FINISH(var, mask_, counter_, word_, steps_, steps_max_, flags_)        \
    static const struct eg_unit_finish var                                     \
        = { .struct_size    = sizeof(struct eg_unit_finish),                   \
              .flags        = flags_,                                          \
              .mask_slot    = mask_,                                           \
              .counter_slot = counter_,                                        \
              .steps_slot   = word_,                                           \
              .steps        = steps_,                                          \
              .steps_max    = steps_max_,                                      \
              .step_ops     = -1,                                              \
              .fp64_ops_ir  = -1 }
FINISH(finish_step, 2, 3, -1, 1, 0, 0);
FINISH(finish_auto, 2, 3, 4, EG_STEPS_AUTO, 1, 0);
FINISH(finish_twin, 6, 5, -1, 1, 0, 0);

#define LINK(var, slot_, what_, form_, of_, reduced_)                          \
    static const struct eg_unit_link var                                       \
        = { .struct_size = sizeof(struct eg_unit_link),                        \
              .slot      = slot_,                                              \
              .what      = EG_WHAT_##what_,                                    \
              .of_slot   = of_,                                                \
              .reduced   = reduced_,                                           \
              .form      = EG_FORM_##form_ }
LINK(tl_x, 1, PRIMAL_SLOT, VALUE, 0, 0);
LINK(tl_t, 2, PRIMAL_SLOT, VALUE, 1, 0);
LINK(tl_end, 4, PRIMAL_SLOT, VALUE, 4, 0);
LINK(tl_mask, 6, PRIMAL_SLOT, VALUE, 2, 0);
LINK(tl_a, 7, PRIMAL_SLOT, VALUE, 5, 0);
LINK(tl_b, 8, PRIMAL_SLOT, VALUE, 6, 0);
static const struct eg_unit_link* const twin_links[]
    = { &tl_x, &tl_t, &tl_end, &tl_mask, &tl_a, &tl_b };
LINK(vl_ga, 0, PRIMAL_SLOT, GRAD, 5, 1);
LINK(vl_gb, 1, PRIMAL_SLOT, GRAD, 6, 1);
LINK(vl_gx, 2, PRIMAL_SLOT, ADJOINT_OUT, 0, 0);
LINK(vl_gt, 3, PRIMAL_SLOT, ADJOINT_OUT, 1, 0);
LINK(vl_gx_next, 4, PRIMAL_SLOT, ADJOINT_IN, 0, 0);
LINK(vl_gt_next, 5, PRIMAL_SLOT, ADJOINT_IN, 1, 0);
LINK(vl_x, 6, TAPE_ROW, VALUE, 0, 0);
LINK(vl_a, 7, PRIMAL_SLOT, VALUE, 5, 0);
LINK(vl_b, 8, PRIMAL_SLOT, VALUE, 6, 0);
static const struct eg_unit_link* const vjp_links[] = { &vl_ga, &vl_gb, &vl_gx,
    &vl_gt, &vl_gx_next, &vl_gt_next, &vl_x, &vl_a, &vl_b };
static const struct eg_unit_taped taped_t           = {
              .struct_size = sizeof(struct eg_unit_taped), .slot = 1, .row0 = 0, .rows = 1
};
static const struct eg_unit_taped taped_x = {
    .struct_size = sizeof(struct eg_unit_taped), .slot = 0, .row0 = 1, .rows = 1
};
static const struct eg_unit_taped* const taped[] = { &taped_t, &taped_x };
/* The position of "holdlin" in the table of units. */
#define LIN_INDEX 9
static const struct eg_unit_derived twin_derived
    = { .struct_size        = sizeof(struct eg_unit_derived),
          .role             = EG_DERIVED_TAPE,
          .of_unit          = LIN_INDEX,
          .tape_slot        = 3,
          .n_taped          = 2,
          .tape_rows        = 2,
          .steps_slot       = 0,
          .tape_on_slot     = 9,
          .time0_slot       = -1,
          .fused_steps_slot = -1,
          .n_links          = COUNT_OF(twin_links),
          .taped            = taped,
          .links            = twin_links };
static const struct eg_unit_derived vjp_derived
    = { .struct_size        = sizeof(struct eg_unit_derived),
          .role             = EG_DERIVED_STEP_VJP,
          .of_unit          = LIN_INDEX,
          .tape_slot        = -1,
          .steps_slot       = -1,
          .tape_on_slot     = -1,
          .time0_slot       = -1,
          .fused_steps_slot = -1,
          .n_links          = COUNT_OF(vjp_links),
          .links            = vjp_links };

#define UNIT_OF(var, name_, byte_, target_, body_, launch_, finish_, derived_) \
    static const struct eg_unit_meta var                                       \
        = { .struct_size = sizeof(struct eg_unit_meta),                        \
              .name      = name_,                                              \
              .digest    = DIGEST(byte_),                                      \
              .pattern   = EG_PATTERN_PURE,                                    \
              .precision = EG_PRECISION_FLOAT64,                               \
              target_,                                                         \
              .body    = &body_,                                               \
              .launch  = &launch_,                                             \
              .finish  = finish_,                                              \
              .derived = derived_ }
#define IMAGE(function_)                                                       \
    CUDA_TARGET(.entry = function_,                                            \
        IMAGE_FACTS("scratch__image", "scratch__image_size",                   \
            EG_FACT_IMAGE_FORMAT_FATBIN))
#define UNIT(var, name_, byte_, function_, body_, launch_, finish_, derived_)  \
    UNIT_OF(var, name_, byte_, IMAGE(function_), body_, launch_, finish_,      \
        derived_)
/* the facts of the image and of the persistent entry, sorted by name */
#define PERSIST_IMAGE(function_, persist_)                                     \
    CUDA_TARGET(.entry = function_, .n_facts = 4,                              \
        .facts = (const struct eg_unit_fact* const[]){                         \
            EG_TEST_FACT(                                                      \
                EG_FACT_TEXT, EG_FACT_IMAGE, .text = "scratch__image"),        \
            EG_TEST_FACT(EG_FACT_NUMBER, EG_FACT_IMAGE_FORMAT,                 \
                .number = EG_FACT_IMAGE_FORMAT_FATBIN),                        \
            EG_TEST_FACT(EG_FACT_TEXT, EG_FACT_IMAGE_SIZE,                     \
                .text = "scratch__image_size"),                                \
            EG_TEST_FACT(                                                      \
                EG_FACT_TEXT, EG_FACT_PERSIST_FUNCTION, .text = persist_) })
UNIT(u_hold, "hold", 0x01, "hold", hold_body, launch_any, NULL, NULL);
static const struct eg_unit_group_scratch group_work
    = { .struct_size = sizeof(struct eg_unit_group_scratch),
          .dtype     = EG_DTYPE_REAL,
          .elements  = 8,
          .bytes     = 64,
          .name      = "work",
          .slot      = 4 };
static const struct eg_unit_group_scratch* const group_scratch[]
    = { &group_work };
static const eg_scratch_realisation in_plane[] = { EG_SCRATCH_PLANE };
static const struct eg_unit_group group_of_8
    = { .struct_size     = sizeof(struct eg_unit_group),
          .membership    = EG_GROUP_COUNT,
          .phases        = 1,
          .key_slot      = -1,
          .order_slot    = -1,
          .starts_slot   = -1,
          .n_scratch     = 1,
          .count         = 8,
          .max_size      = 8,
          .scratch_bytes = 64,
          .scratch       = group_scratch };
static const struct eg_unit_meta u_group = { .struct_size
    = sizeof(struct eg_unit_meta),
    .name      = "holdgroup",
    .digest    = DIGEST(0x04),
    .pattern   = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    CUDA_TARGET(.entry = "hold", .n_realisations = 1, .realisations = in_plane,
        IMAGE_FACTS("scratch__image", "scratch__image_size",
            EG_FACT_IMAGE_FORMAT_FATBIN)),
    .body   = &group_body,
    .launch = &launch_group,
    .group  = &group_of_8 };
UNIT(u_step, "holdstep", 0x02, "holdStep", step_body, launch_any, &finish_step,
    NULL);
UNIT_OF(u_auto, "holdauto", 0x03, PERSIST_IMAGE("holdAuto", "holdAutoPersist"),
    auto_body, launch_any, &finish_auto, NULL);
UNIT(u_sorted_class, "hs__cls", 0x10, "holdClass", class_body, launch_any, NULL,
    NULL);
UNIT(u_sorted_k0, "hs__k0", 0x11, "holdK0", sorted_body, launch_any,
    &finish_step, NULL);
UNIT(u_sorted_k1, "hs__k1", 0x12, "holdK1", sorted_body, launch_any,
    &finish_step, NULL);
UNIT(u_moving_k0, "hm__k0", 0x13, "holdM0", moving_body, launch_any,
    &finish_step, NULL);
UNIT(u_moving_k1, "hm__k1", 0x14, "holdM1", moving_body, launch_any,
    &finish_step, NULL);
UNIT(u_moving_sweep, "hm__sweep", 0x15, "holdSweep", sweep_body, launch_sweep,
    &finish_step, NULL);
UNIT(u_lin, "holdlin", 0x20, "holdLin", lin_body, launch_any, &finish_step,
    NULL);
UNIT(u_lin_twin, "holdlin", 0x21, "holdLinTape", twin_body, launch_any,
    &finish_twin, &twin_derived);
UNIT(u_lin_vjp, "holdlin_vjp", 0x22, "holdLinVjp", vjp_body, launch_any, NULL,
    &vjp_derived);

static const struct eg_unit_meta* const units[] = { &u_hold, &u_step, &u_auto,
    &u_sorted_class, &u_sorted_k0, &u_sorted_k1, &u_moving_k0, &u_moving_k1,
    &u_moving_sweep, &u_lin, &u_lin_twin, &u_lin_vjp, &u_group };
static const struct eg_library_meta library
    = { .struct_size    = sizeof(struct eg_library_meta),
          .schema_major = EG_META_SCHEMA_MAJOR,
          .n_units      = COUNT_OF(units),
          .units        = units };
__attribute__((visibility("default"))) const struct eg_library_meta*
eg_unit_library_meta(void)
{
    return &library;
}
