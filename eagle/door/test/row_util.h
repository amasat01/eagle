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

/* A context: a host one with @p flags 0, a device one on device 0 with EG_CTX_DEVICE. */
static inline eg_ctx* row_context_of(uint32_t flags) {
    struct eg_ctx_settings s;
    memset(&s, 0, sizeof(s));
    s.struct_size = sizeof(s);
    s.flags = flags;
    s.abi_major = EG_DOOR_VERSION_MAJOR;
    eg_ctx* ctx = NULL;
    return eg_ctx_new(&s, &ctx) == EG_OK ? ctx : NULL;
}

static inline eg_ctx* row_context(void) { return row_context_of(0); }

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

/* A one-dimensional tensor of @p device_type over @p data: @p n elements of the DLPack type (@p code, @p bits). */
struct row_tensor {
    struct DLManagedTensorVersioned managed;
    int64_t shape[1];
};

static inline eg_plane* row_plane_on(eg_ctx* ctx, struct row_tensor* t, void* data, int64_t n, uint8_t code, uint8_t bits,
                                     int32_t device_type) {
    memset(t, 0, sizeof(*t));
    t->shape[0] = n;
    t->managed.version.major = DLPACK_MAJOR_VERSION;
    t->managed.version.minor = DLPACK_MINOR_VERSION;
    t->managed.dl_tensor.data = data;
    t->managed.dl_tensor.device.device_type = (DLDeviceType)device_type;
    t->managed.dl_tensor.ndim = 1;
    t->managed.dl_tensor.dtype.code = code;
    t->managed.dl_tensor.dtype.bits = bits;
    t->managed.dl_tensor.dtype.lanes = 1;
    t->managed.dl_tensor.shape = t->shape;
    eg_plane* p = NULL;
    return eg_plane_wrap(ctx, &t->managed, &p) == EG_OK ? p : NULL;
}

/* A host plane over @p data. */
static inline eg_plane* row_plane(eg_ctx* ctx, struct row_tensor* t, void* data, int64_t n, uint8_t code, uint8_t bits) {
    return row_plane_on(ctx, t, data, n, code, bits, kDLCPU);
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

/* A plan of @p unit over @p n samples under @p structure with the planes @p planes bound at the slots 0 .. n_slots - 1 (a NULL
 * entry is skipped) and, when @p uniform is not NULL, the real by value at slot @p uniform_slot. NULL when a call refused. */
static inline eg_plan* row_plan_bound(eg_ctx* ctx, eg_unit* unit, eg_structure structure, int64_t n, int32_t n_slots,
                                      eg_plane* const* planes, int32_t uniform_slot, const double* uniform) {
    eg_plan* p = row_plan(ctx, unit, structure, n);
    if (p == NULL) return NULL;
    int32_t slots[8];
    eg_plane* bound[8];
    int32_t count = 0;
    for (int32_t s = 0; s < n_slots; ++s)
        if (planes[s] != NULL) slots[count] = s, bound[count++] = planes[s];
    const eg_value_kind kind = EG_VALUE_REAL;
    const eg_value value     = { .r = uniform != NULL ? *uniform : 0.0 };
    struct eg_bind_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_planes = count;
    d.plane_slots = slots;
    d.planes = bound;
    if (uniform != NULL)
        d.n_uniforms = 1, d.uniform_slots = &uniform_slot,
        d.uniform_kinds = &kind, d.uniform_values = &value;
    if (eg_bind(ctx, p, &d) == EG_OK) return p;
    eg_plan_free(ctx, p);
    return NULL;
}

/* End the open recording as a graph that can be reversed, with the vjps @p vjps of the launches they name. */
static inline eg_status row_end_diff(eg_ctx* ctx, int32_t n, const struct eg_node_vjp* vjps, eg_graph** graph) {
    struct eg_record_end_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.flags = EG_RECORD_DIFF;
    d.n_vjps = n;
    d.vjps = vjps;
    return eg_record_end(ctx, &d, graph);
}

/* Reverse @p graph from the cotangent @p seed of the output @p out into the gradients @p grads of the inputs @p in. */
static inline eg_status row_reverse(eg_ctx* ctx, eg_graph* graph, eg_plane* out, eg_plane* seed, int32_t n_in,
                                    eg_plane* const* in, eg_plane* const* grads) {
    struct eg_graph_reverse_desc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = sizeof(d);
    d.n_seeds = 1;
    d.outputs = &out;
    d.seeds = &seed;
    d.n_grads = n_in;
    d.inputs = in;
    d.grads = grads;
    return eg_graph_reverse(ctx, graph, &d);
}
