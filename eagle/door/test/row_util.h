/* SPDX-License-Identifier: Apache-2.0 */

/*
 * What the runtime-property rows share: the PASS/FAIL tally, a host context, a unit of the fixture library, host planes
 * over caller-owned arrays, and plans and runners over them. Every function is static inline so a row that does not use
 * one builds warning-free.
 */
#pragma once

#include "eagle/door/eg_door.h"
#include "plugin/dlpack.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int row_failures = 0;

static inline void row_check(int ok, const char* what) {
    printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++row_failures;
}

/* A host context. */
static inline eg_ctx* row_context(void) {
    struct eg_ctx_settings s;
    memset(&s, 0, sizeof(s));
    s.struct_size = sizeof(s);
    s.abi_major = EG_DOOR_VERSION_MAJOR;
    eg_ctx* ctx = NULL;
    return eg_ctx_new(&s, &ctx) == EG_OK ? ctx : NULL;
}

/* The unit @p name of the fixture library @p path, whose digest is 32 copies of @p digest_byte. */
static inline eg_unit* row_unit(eg_ctx* ctx, const char* path, const char* name, uint8_t digest_byte) {
    struct eg_unit_ref ref;
    memset(&ref, 0, sizeof(ref));
    ref.struct_size = sizeof(ref);
    ref.name = name;
    memset(ref.digest, digest_byte, EG_DIGEST_BYTES);
    struct eg_unit_load_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.path = path;
    d.unit = &ref;
    eg_unit* unit = NULL;
    return eg_unit_load(ctx, &d, &unit) == EG_OK ? unit : NULL;
}

/* A one-dimensional host tensor over @p data: @p n elements of the DLPack type (@p code, @p bits). */
struct row_tensor {
    struct DLManagedTensorVersioned managed;
    int64_t shape[1];
};

static inline eg_plane* row_plane(eg_ctx* ctx, struct row_tensor* t, void* data, int64_t n, uint8_t code, uint8_t bits) {
    memset(t, 0, sizeof(*t));
    t->shape[0] = n;
    t->managed.version.major = DLPACK_MAJOR_VERSION;
    t->managed.version.minor = DLPACK_MINOR_VERSION;
    t->managed.dl_tensor.data = data;
    t->managed.dl_tensor.device.device_type = kDLCPU;
    t->managed.dl_tensor.ndim = 1;
    t->managed.dl_tensor.dtype.code = code;
    t->managed.dl_tensor.dtype.bits = bits;
    t->managed.dl_tensor.dtype.lanes = 1;
    t->managed.dl_tensor.shape = t->shape;
    eg_plane* p = NULL;
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

/* A plan of @p unit over @p n samples under @p structure, whole. */
static inline eg_plan* row_plan(eg_ctx* ctx, eg_unit* unit, eg_structure structure, int64_t n) {
    struct eg_plan_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.unit = unit;
    d.structure = structure;
    d.n_samples = n;
    eg_plan* p = NULL;
    return eg_plan_new(ctx, &d, &p) == EG_OK ? p : NULL;
}

/* Bind @p n planes to the slots 0 .. n - 1 of @p p. */
static inline eg_status row_bind_planes(eg_ctx* ctx, eg_plan* p, int32_t n, eg_plane* const* planes) {
    int32_t slots[8];
    for (int32_t i = 0; i < n; ++i) slots[i] = i;
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = n;
    d.plane_slots = slots;
    d.planes = planes;
    return eg_bind(ctx, p, &d);
}

/* A runner over the one plan @p p stepping at most @p max_steps steps, the defaults of everything else. */
static inline eg_runner* row_runner(eg_ctx* ctx, eg_plan* const* p, int64_t max_steps) {
    struct eg_runner_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_plans = 1;
    d.plans = p;
    d.max_steps = max_steps;
    d.steps_reverse = EG_STEPS_REVERSE_PER_STEP;
    d.events = EG_EVENTS_STEP;
    d.on_no_event = EG_NO_EVENT_REFUSE;
    eg_runner* r = NULL;
    return eg_runner_new(ctx, &d, &r) == EG_OK ? r : NULL;
}

static inline struct eg_run_report row_report(void) {
    struct eg_run_report rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = sizeof(rep);
    return rep;
}

/* True when the last refusal of @p ctx names @p part. */
static inline int row_reason_has(eg_ctx* ctx, const char* part) {
    char buf[1024];
    size_t len = 0;
    if (eg_error(ctx, buf, sizeof(buf), &len) != EG_OK) return 0;
    if (strstr(buf, part) != NULL) return 1;
    printf("      reason: %s\n", buf);
    return 0;
}
