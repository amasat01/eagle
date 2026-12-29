/* SPDX-License-Identifier: Apache-2.0 */

/*
 * A hand-written unit library for the door test: three units and their meta
 * as constant data, reached through eg_unit_library_meta (declared in
 * eg_door.h, so this definition is checked against it).
 *
 *  - "axpb": y = a*x + b, sample-local, the serial v2 host entry eagle's
 *    HostTeam drives (params: y and x as 32-byte scalar handles, a and b by
 *    address).
 *  - "wait": the same slots; its entry marks y[1] = 1 on entry and returns
 *    once the test sets y[0] (or after a few seconds): it holds a context for a call to queue behind.
 *  - "scat", "scatp": acc[idx[i]] += val[i] * tbl[jdx[i]] with a data-indexed zeroed PLANE_OUT write (acc) and table read (tbl of 8 cells); "scat" is the CHECKED build
 *    (fault_slot 5, the checks written as the lowering emits them: an index outside its slot's length claims the cell with one atomic CAS and skips the
 *    sample), "scatp" the same unit built unchecked; "scat_badshape", "scat_badrole", "scat_badslot" state a fault_slot that is no 2-cell int64 LOOKUP.
 *  - "tick": adds 1 to its one LOOKUP cell (a plain, non-atomic increment): exact only when launches never overlap.
 *  - "spans": logs the (base, count) of each non-empty serial call into fixture_spans, counted by fixture_span_n.
 *  - "mix2": count1 over two AUTO dispatch groups (k 2 and 3) whose mix counters the entry fills: group a counts the live samples
 *    with limit >= 6 (cell 1) or below (cell 0), group b the live samples by limit mod 3.
 *  - "widesum": y[e] = theta[3e] + 10 theta[3e + 1] + 100 theta[3e + 2], each read clamped to the WIDE_IN handle's extent.
 *  - "prefixsum": a prefix set (the live count is its last slot) with a SUM cell of rows of 4 samples: row r holds the sum of the
 *    samples 4r .. 4r + 3 it ran.
 *  - "axpb_split": the "axpb" body named as a one-stage split unit.
 *  - "count1a", "count3a": the same finishing units reading an active set: the
 *    two LOOKUP slots after the counter hold the live sample slots (int32)
 *    and the live prefix length (uint32); thread t serves sample map[t].
 *  - "countA", "countAa": finishing units with steps AUTO: each launch steps every live sample up to
 *    the int64 word eagle sets in slot 4 (countAa also reads the active set, slots 5 and 6).
 *  - "vecs": every plane role the door binds beyond the scalar ones: a rank-1 MUTABLE and VEC_IN, a rank-2
 *    MAT_IN, an int32 PLANE_IN, a LOOKUP table, the NSAMPLES count, a rank-0 OUT and a uniform.
 *  - "vecs_nn_other": "vecs" with its sample count's slot in the other address width's type, refused at load; "vecs_idx64":
 *    "vecs" with an unsigned 64-bit int plane, refused at load in the library of 4-byte addresses.
 *  - "winners": each sample whose value equals its element's finished value (best[key]) takes an unsigned minimum of its sample number
 *    into the uint64 winner plane (a zeroed PLANE_OUT the caller fills with all ones: an element no sample reaches keeps that), and
 *    adds 2^32 to its element of the per-sample uint64 MUTABLE plane "tag"; "count1_counter_other": "count1" whose finished counter
 *    is of the other address width's type (a uint32 counter loads at 8 bytes, a uint64 one is refused at 4), "count1_mask64" whose
 *    mask is uint64 and "count1_limit64" whose limit is a uint64 uniform, each refused at load. Every other finishing unit's finished counter is of its address type (uint32 at 4 bytes, uint64 at 8).
 *  - "samples64": an index set with a 64-bit map (slots out, map, count): thread t writes out[t] = 2 * map[t] + 1.
 *  - "count1g": count1 with an active set over groups of 5 lanes (the map holds group indices).
 *  - "widemul": a kept PLANE_OUT and a WIDE_IN plane of three rows each beside a MUTABLE plane.
 *  - "cells": two cells of rows of 4 samples (a MIN and a MAX); "cellsum": a SUM cell, which the meta cannot complete; "keyed": a keyed
 *    accumulate whose companion eagle makes and whose fold entry runs after each launch; "keyedbad": the same
 *    with no fold entry.
 *  - "vecsplit": a split unit of two stages, "vecw" and "vecr", that pass a width-4 vector through an eagle-made plane "cross":
 *    stage 1 writes cross[j, i] = (j + 1) * x[i] + j, stage 2 reads it as y[i] = sum_j (j + 1) * cross[j, i]; both read the
 *    plane through its 40-byte mirror (the component and sample pitches it states).
 *  - "oncesplit": a split unit of a sample stage "oncea" (y = 2 x) and a stage "onceb" that runs once and stores the sample count plus
 *    100 into the plane t; "oncebad" states once on a stage that has a team and "onceflag" the once flag 2: both are refused at load.
 *  - "winsplit": a split unit whose own team plane "win" holds one sample number per key of WIN_KEYS in the unit's address type (uint32,
 *    uint64 in the library of 8-byte addresses), filled all ones: the team stage "winw" scatters the least sample number whose key
 *    (x[i] read as an integer) is that key, and the sample stage "winr" reads key i % WIN_KEYS back as y[i] (-1 for all ones).
 *    "winfill" states the fill -2 on that plane and, in the library of 4-byte addresses, "win64" a uint64 plane: both are refused at load.
 *  - "actrow": an active set (slots 1 and 2) and no finish; each launch adds 1 to w[map[t]] for the live positions, the plain
 *    plan that shares a step with a finishing unit.
 *  - "count1", "count3": a finishing unit that steps k += 1 until k >= limit,
 *    then marks the sample and counts it into the finished counter; one or
 *    three steps per launch (slots: k, limit, mask, the counter).
 *
 *  - "sg": a SEGMENTED group of two branches with a static selector (the classify unit "sg__cls" reads only limit; branch j of
 *    "sg__k0" / "sg__k1" steps k by j + 1 until k >= limit) and "sgf", the fused unit computing the same steps per sample.
 *  - "sga_rare", "sga_even", "sga_scalar": AUTO units over "sg"'s static selector (the fused kernel counts its mix into sga_mix), each naming the
 *    segmented set "sga__cls", "sga__k0", "sga__k1" and stating the branch costs of test/auto_costs.h. Every step also adds to the plane "how": 1 in a
 *    branch unit, 1000 in the fused unit, so a run's path shows in it.
 *  - "dg": the same with a dynamic selector: the class is k >= 4, a state the step writes, so a branch unit marks the samples
 *    of its run whose class is not its own, the sweep unit "dg__sweep" steps those by their class, and "dgf" is the fused unit.
 *    Branch j steps k by 0.125 * (j + 1); a branch also writes the slot of its sample into the plane "pos".
 *
 * The size block beside the host entries (``eagle_layout_sizes``) follows FIXTURE_BLOCK: 0 (default) the real one,
 * 1 a wrong sizeof(ScalarHandle), 2 none exported. 4 is the real block under a unit meta of another major, 5 under a library meta whose reserved member is not 0.
 * 3 is the real block with "axpb"
 * rebuilt as another library of the same unit: digest 0xA2 and y = a*x + 2b.
 * The whole library is built at the address width EG_TEST_ADDRESS_BYTES (target_rows.h): 4 by default, 8 for the wide library.
 */
#define _POSIX_C_SOURCE 200809L

#include "eagle/door/eg_door.h"
#include "eagle/door/eg_unit_meta.h"
#include "auto_costs.h"
#include "target_rows.h"

#include <math.h>
#include <stdint.h>
#include <time.h>

#define EG_FIXTURE_EXPORT __attribute__((visibility("default")))

#ifndef FIXTURE_BLOCK
#define FIXTURE_BLOCK 0
#endif

/* "axpb" of the alternate library (FIXTURE_BLOCK 3) differs in digest and in value. */
#if FIXTURE_BLOCK == 3
#define AXPB_DIGEST_BYTE 0xA2
#define AXPB_B_FACTOR 2.0
#else
#define AXPB_DIGEST_BYTE 0xA1
#define AXPB_B_FACTOR 1.0
#endif

/* The scalar handle of the v2 host ABI (plugin/gref_layout.h, 32 bytes). */
struct fixture_handle {
    void* data;
    uint64_t samples;
    uint64_t stride;
    int32_t device_type;
    int32_t device_id;
};

/* The 40-byte mirror of a (components, n) plane (plugin/gref_layout.h's GRefMirror). */
struct fixture_mirror {
    double* data;
    uint64_t samples, comp_stride, sample_stride;
    int32_t device_type, device_id;
};

EG_FIXTURE_EXPORT void axpb_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void axpb_rows_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void axpb_huge_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void axpb_kind_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void axpb_narrow_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void axpb_bare_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void wait_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void tick_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void scat_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void scatp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void winners_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT int64_t fixture_acc_samples;
int64_t fixture_acc_samples;
EG_FIXTURE_EXPORT void spans_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void mix2_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void widesum_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void prefixsum_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void vecw_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void vecr_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void oncea_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void onceb_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void keysb_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void winw_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void winr_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void actrow_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void count1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void count1_other_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void count3_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void count1a_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void count3a_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void countA_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void countAa_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void count1i_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void count1ia_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void samples_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void unif_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void unif32_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void prefix_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void samples64_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void samples_stray_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void vecs_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void count1g_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void grp_count_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void grp_cols_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void grp_rows_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void grp_planed_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void grp_work_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void grp_key_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void widemul_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void gath_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void boxed_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void shr_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void cells_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void cellpos_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void keyed_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void keyed__fold_acc_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sg_cls_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void whb_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void whi_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void whs_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void whsr_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sgw_k0_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sgw_k1_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sg_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sg_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sgr_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sgr_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sgm_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sgm_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sgv_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sgv_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sgf_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void dg_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void dg_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void dg_sweep_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void dgs_sweep_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void dgf_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sga_cls_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sga_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sga_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT void sga_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_FIXTURE_EXPORT const struct eg_library_meta* eg_unit_library_meta(void);

/* Lanes of a partial last group a count1g launch was handed (the entry skips them). */
EG_FIXTURE_EXPORT int64_t fixture_past_n;
EG_FIXTURE_EXPORT int64_t fixture_box_threads;
int64_t fixture_past_n;

EG_TEST_HOST_SCRATCH_EXPORT(axpb_host, 0)
void axpb_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = (double*)((const struct fixture_handle*)params[0])->data;
    const double* x = (const double*)((const struct fixture_handle*)params[1])->data;
    const double a = *(const double*)params[2];
    const double b = *(const double*)params[3];
    (void)n;
    for (int64_t i = base; i < base + count; ++i) y[i] = a * x[i] + AXPB_B_FACTOR * b;
}

/* The scratch of axpb_rows: 1 MiB, every byte written from the last to the first before the tile's values go through its
 * first row, so a body handed less (or no scratch) takes a signal or writes wrong values. */
#define AXPB_ROWS_BYTES ((uint64_t)1 << 20)
EG_TEST_HOST_SCRATCH_EXPORT(axpb_rows_host, AXPB_ROWS_BYTES)
void axpb_rows_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    volatile unsigned char* bytes = (volatile unsigned char*)scratch;
    for (size_t i = AXPB_ROWS_BYTES; i-- > 0;) bytes[i] = (unsigned char)i;
    double* row = (double*)scratch;
    double* y = (double*)((const struct fixture_handle*)params[0])->data;
    const double* x = (const double*)((const struct fixture_handle*)params[1])->data;
    const double a = *(const double*)params[2];
    const double b = *(const double*)params[3];
    (void)n;
    for (int64_t at = base; at < base + count;) {    /* in rows of at most a scratch's worth of doubles */
        const int64_t len = base + count - at < (int64_t)(AXPB_ROWS_BYTES / sizeof(double)) ? base + count - at : (int64_t)(AXPB_ROWS_BYTES / sizeof(double));
        for (int64_t i = 0; i < len; ++i) row[i] = a * x[at + i] + AXPB_B_FACTOR * b;
        for (int64_t i = 0; i < len; ++i) y[at + i] = row[i];
        at += len;
    }
}

/* The scratch of axpb_huge: more than any address space maps, so the system refuses every reservation of it. */
#define AXPB_HUGE_BYTES ((uint64_t)1 << 62)
EG_TEST_HOST_SCRATCH_EXPORT(axpb_huge_host, AXPB_HUGE_BYTES)
void axpb_huge_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    axpb_host(params, base, count, n, scratch);
}

/* axpb from a library whose scratch figure for it is code, and one whose figure is 4 bytes. */
EG_FIXTURE_EXPORT void axpb_kind_host_scratch_bytes(void);
void axpb_kind_host_scratch_bytes(void) {}
void axpb_kind_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    axpb_host(params, base, count, n, scratch);
}
EG_FIXTURE_EXPORT const uint32_t axpb_narrow_host_scratch_bytes;
const uint32_t axpb_narrow_host_scratch_bytes = 0;
void axpb_narrow_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    axpb_host(params, base, count, n, scratch);
}

/* axpb from a library that exports no scratch figure for it. */
void axpb_bare_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    axpb_host(params, base, count, n, scratch);
}

/* axpb that counts its calls, for a unit stating a frame of 256 KiB. */
EG_FIXTURE_EXPORT int axpb_frame_calls;
int axpb_frame_calls;
EG_FIXTURE_EXPORT void axpb_frame_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EG_TEST_HOST_SCRATCH_EXPORT(axpb_frame_host, 0)
void axpb_frame_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    ++axpb_frame_calls;
    axpb_host(params, base, count, n, scratch);
}

/* The entries of the group units: the call's range is a range of groups, and lane l of group g gets 1000 * g + the number of lanes of
 * its group, so a test reads from the plane which group ran each lane and what size it was given. The slots are x, key, y, u. */
static double* grp_out(void* const* params) { return (double*)((const struct fixture_handle*)params[2])->data; }

/* Groups of 8 consecutive lanes; the last may be partial. */
EG_TEST_HOST_SCRATCH_EXPORT(grp_count_host, 0)
void grp_count_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = grp_out(params);
    for (int64_t g = base; g < base + count; ++g) {
        const int64_t first = g * 8, size = n - first < 8 ? n - first : 8;
        for (int64_t r = 0; r < size; ++r) y[first + r] = 1000.0 * (double)g + (double)size;
    }
}

/* One group per row of a grid of 4 columns: the lanes along the trailing axis, which are consecutive. */
EG_TEST_HOST_SCRATCH_EXPORT(grp_cols_host, 0)
void grp_cols_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = grp_out(params);
    (void)n;
    for (int64_t g = base; g < base + count; ++g)
        for (int64_t r = 0; r < 4; ++r) y[g * 4 + r] = 1000.0 * (double)g + 4.0;
}

/* One group per column of a grid of 4 columns: the lanes along the leading axis, 4 apart. */
EG_TEST_HOST_SCRATCH_EXPORT(grp_rows_host, 0)
void grp_rows_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = grp_out(params);
    const int64_t rows = n / 4;
    for (int64_t g = base; g < base + count; ++g)
        for (int64_t r = 0; r < rows; ++r) y[g + r * 4] = 1000.0 * (double)g + (double)rows;
}

/* Groups of 8 consecutive lanes whose scratch is the plane eagle makes (the LOOKUP slot 4): group g keeps its lanes' values at 8 * g on. Each lane
 * stores 100 * g + its rank there, and then reads it back into y with 0.001 times the plane's length added, so a test sees the slice of every
 * group and the length the plane was made with. */
EG_TEST_HOST_SCRATCH_EXPORT(grp_planed_host, 0)
void grp_planed_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = grp_out(params);
    const struct fixture_handle* plane = (const struct fixture_handle*)params[4];
    double* scr = (double*)plane->data;
    for (int64_t g = base; g < base + count; ++g) {
        const int64_t first = g * 8, size = n - first < 8 ? n - first : 8;
        for (int64_t r = 0; r < size; ++r) scr[g * 8 + r] = 100.0 * (double)g + (double)r;
        for (int64_t r = 0; r < size; ++r) y[first + r] = scr[g * 8 + r] + 0.001 * (double)plane->samples;
    }
}

/* Groups of 8 consecutive lanes with a scratch plane (the LOOKUP slot 4) and the work array of a reduce (the LOOKUP slot 5), both made by the
 * runtime: each lane stores 100 * g + its rank in the first and 1000 * g + 2 * its rank in the second, and reads both back into y with 0.001
 * times the work plane's length added. */
EG_TEST_HOST_SCRATCH_EXPORT(grp_work_host, 0)
void grp_work_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = grp_out(params);
    const struct fixture_handle* plane = (const struct fixture_handle*)params[4];
    const struct fixture_handle* work = (const struct fixture_handle*)params[5];
    double* scr = (double*)plane->data;
    double* wrk = (double*)work->data;
    for (int64_t g = base; g < base + count; ++g) {
        const int64_t first = g * 8, size = n - first < 8 ? n - first : 8;
        for (int64_t r = 0; r < size; ++r) {
            scr[first + r] = 100.0 * (double)g + (double)r;
            wrk[first + r] = 1000.0 * (double)g + 2.0 * (double)r;
        }
        for (int64_t r = 0; r < size; ++r) y[first + r] = scr[first + r] + wrk[first + r] + 0.001 * (double)work->samples;
    }
}

/* One group per key: the lanes of key g are order[starts[g]] up to order[starts[g + 1]] (the LOOKUP slots 4 and 5 eagle makes), in sample order. Lane r
 * of the run gets 1000 * (the fold of x over the run's lanes up to and including it, f = 3 * f + x) + the sum of x over the whole run, so a test
 * reads from the plane both a group-wide result and the sample order inside a key. */
EG_TEST_HOST_SCRATCH_EXPORT(grp_key_host, 0)
void grp_key_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = grp_out(params);
    const double* x = (const double*)((const struct fixture_handle*)params[0])->data;
    const int32_t* order = (const int32_t*)((const struct fixture_handle*)params[4])->data;
    const int32_t* starts = (const int32_t*)((const struct fixture_handle*)params[5])->data;
    (void)n;
    for (int64_t g = base; g < base + count; ++g) {
        double total = 0.0;
        for (int32_t r = starts[g]; r < starts[g + 1]; ++r) total += x[order[r]];
        double fold = 0.0;
        for (int32_t r = starts[g]; r < starts[g + 1]; ++r) {
            fold = 3.0 * fold + x[order[r]];
            y[order[r]] = 1000.0 * fold + total;
        }
    }
}

/* The width of the "cross" vector the "vecsplit" stages pass. */
#define VEC_WIDTH 4

/* Element (component j, sample i) of a 40-byte mirror: the pitches are the plane's own. */
static double* mirror_at(const struct fixture_mirror* m, int64_t j, int64_t i) {
    return m->data + j * (int64_t)m->comp_stride + i * (int64_t)m->sample_stride;
}

EG_TEST_HOST_SCRATCH_EXPORT(vecw_host, 0)
void vecw_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const struct fixture_mirror* cross = (const struct fixture_mirror*)params[0];
    const double* x = (const double*)((const struct fixture_handle*)params[1])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i)
        for (int64_t j = 0; j < VEC_WIDTH; ++j) *mirror_at(cross, j, i) = (double)(j + 1) * x[i] + (double)j;
}

EG_TEST_HOST_SCRATCH_EXPORT(vecr_host, 0)
void vecr_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = (double*)((const struct fixture_handle*)params[0])->data;
    const struct fixture_mirror* cross = (const struct fixture_mirror*)params[1];
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        double sum = 0.0;
        for (int64_t j = 0; j < VEC_WIDTH; ++j) sum += (double)(j + 1) * *mirror_at(cross, j, i);
        y[i] = sum;
    }
}

/* "oncesplit": stage "oncea" doubles x into y per sample; stage "onceb" runs once and stores the sample count plus 100 into t[0]. */
EG_TEST_HOST_SCRATCH_EXPORT(oncea_host, 0)
void oncea_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = (double*)((const struct fixture_handle*)params[0])->data;
    const double* x = (const double*)((const struct fixture_handle*)params[1])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) y[i] = 2.0 * x[i];
}

EG_TEST_HOST_SCRATCH_EXPORT(onceb_host, 0)
void onceb_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* t = (double*)((const struct fixture_handle*)params[0])->data;
    (void)base, (void)count;
    t[0] = (double)n + 100.0;
}

/* "keyssplit": stage "keysb" ranges over the 4 keys and stores 10 * key + the key count into t[key]. */
EG_TEST_HOST_SCRATCH_EXPORT(keysb_host, 0)
void keysb_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* t = (double*)((const struct fixture_handle*)params[0])->data;
    for (int64_t k = base; k < base + count; ++k) t[k] = 10.0 * (double)k + (double)n;
}

/* "winsplit": the sample number a key's winner holds is the unit's address type; all ones is "no sample won". */
#define WIN_KEYS 4
#if EG_TEST_ADDRESS_BYTES == 8
typedef uint64_t win_word;
#define WIN_DTYPE EG_DTYPE_UINT64
#else
typedef uint32_t win_word;
#define WIN_DTYPE EG_DTYPE_UINT32
#endif

/* The team stage: one serial call over every sample; a key outside [0, WIN_KEYS) scatters nothing. */
EG_TEST_HOST_SCRATCH_EXPORT(winw_host, 0)
void winw_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const double* x = (const double*)((const struct fixture_handle*)params[0])->data;
    win_word* win = (win_word*)((const struct fixture_handle*)params[1])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        const int64_t key = (int64_t)x[i];
        if (key >= 0 && key < WIN_KEYS && (win_word)i < win[key]) win[key] = (win_word)i;
    }
}

EG_TEST_HOST_SCRATCH_EXPORT(winr_host, 0)
void winr_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = (double*)((const struct fixture_handle*)params[0])->data;
    const win_word* win = (const win_word*)((const struct fixture_handle*)params[1])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        const win_word w = win[i % WIN_KEYS];
        y[i] = w == (win_word)-1 ? -1.0 : (double)w;
    }
}

/* "actrow": adds 1 to w[map[t]] for each position t it is given (an active set, no finish). */
EG_TEST_HOST_SCRATCH_EXPORT(actrow_host, 0)
void actrow_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* w = (double*)((const struct fixture_handle*)params[0])->data;
    const int32_t* map = (const int32_t*)((const struct fixture_handle*)params[1])->data;
    (void)n;
    for (int64_t t = base; t < base + count; ++t) w[map[t]] += 1.0;
}

/* "wait": raises the entered flag y[1], then spins until the caller raises the
 * release flag y[0] (or ten seconds pass). The two flags are the handshake with
 * another thread, so each is read and written atomically. */
EG_TEST_HOST_SCRATCH_EXPORT(wait_host, 0)
void wait_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y  = (double*)((const struct fixture_handle*)params[0])->data;
    double one = 1.0;
    struct timespec t0, t;
    (void)base;
    (void)count;
    (void)n;
    __atomic_store(&y[1], &one, __ATOMIC_SEQ_CST);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        double release;
        __atomic_load(&y[0], &release, __ATOMIC_SEQ_CST);
        if (release != 0.0)
            return;
        clock_gettime(CLOCK_MONOTONIC, &t);
        if (t.tv_sec - t0.tv_sec > 10) return;
    }
}

/* The write contract of the fault cell: claim cell 0 (the violated slot) with one atomic compare-and-swap from -1, and only the winner writes the index. */
static void scat_claim(int64_t* cell, int64_t slot, int64_t index) {
    int64_t unclaimed = -1;
    if (__atomic_compare_exchange_n(&cell[0], &unclaimed, slot, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) __atomic_store_n(&cell[1], index, __ATOMIC_RELEASE);
}

/* acc[idx[i]] += val[i] * tbl[jdx[i]]; with CHECKED, an index outside the slot's plane skips the sample and is recorded as the lowering will emit it. */
#define SCAT_BODY(CHECKED)                                                                                                      \
    const struct fixture_handle *idx = params[0], *jdx = params[1], *val = params[2], *acc = params[3], *tbl = params[4];       \
    (void)n;                                                                                                                    \
    for (int64_t i = base; i < base + count; ++i) {                                                                             \
        const int64_t k = ((const int32_t*)idx->data)[i], j = ((const int32_t*)jdx->data)[i];                                   \
        if (CHECKED && (k < 0 || k >= (int64_t)acc->samples)) { scat_claim((int64_t*)((const struct fixture_handle*)params[5])->data, 3, k); continue; } \
        if (CHECKED && (j < 0 || j >= (int64_t)tbl->samples)) { scat_claim((int64_t*)((const struct fixture_handle*)params[5])->data, 4, j); continue; } \
        ((double*)acc->data)[k] += ((const double*)val->data)[i] * ((const double*)tbl->data)[j];                               \
    }

EG_TEST_HOST_SCRATCH_EXPORT(scat_host, 0)
void scat_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; SCAT_BODY(1) }

/* The winner pass of a minimum in sample order: an unsigned minimum of sample numbers, exact in any arrival order. */
EG_TEST_HOST_SCRATCH_EXPORT(winners_host, 0)
void winners_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const struct fixture_handle *val = params[0], *key = params[1], *best = params[2], *win = params[3], *tag = params[4];
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        const int32_t k = ((const int32_t*)key->data)[i];
        ((uint64_t*)tag->data)[i] += (uint64_t)1 << 32;
        if (((const double*)val->data)[i] != ((const double*)best->data)[k]) continue;
        uint64_t* cell = (uint64_t*)win->data + k;
        uint64_t seen = __atomic_load_n(cell, __ATOMIC_RELAXED);
        while ((uint64_t)i < seen && !__atomic_compare_exchange_n(cell, &seen, (uint64_t)i, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        }
    }
}
EG_TEST_HOST_SCRATCH_EXPORT(scatp_host, 0)
void scatp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    fixture_acc_samples = (int64_t)((const struct fixture_handle*)params[3])->samples;    /* what an unchecked unit sees as its accumulate target's length */
    SCAT_BODY(0)
}

EG_TEST_HOST_SCRATCH_EXPORT(tick_host, 0)
void tick_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)base;
    (void)count;
    (void)n;
    ++*(int64_t*)((const struct fixture_handle*)params[0])->data;
}

EG_FIXTURE_EXPORT int64_t fixture_spans[64];
EG_FIXTURE_EXPORT int64_t fixture_span_n;

/* The library's static destructor, foreign code that runs when its last unit is freed: it calls the hook the test set, if any. */
EG_FIXTURE_EXPORT void (*fixture_unload_hook)(void*);
EG_FIXTURE_EXPORT void* fixture_unload_arg;
void (*fixture_unload_hook)(void*);
void* fixture_unload_arg;

__attribute__((destructor)) static void fixture_unload(void) {
    if (fixture_unload_hook != NULL) fixture_unload_hook(fixture_unload_arg);
}
int64_t fixture_spans[64];
int64_t fixture_span_n;

EG_TEST_HOST_SCRATCH_EXPORT(spans_host, 0)
void spans_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)params;
    (void)n;
    fixture_spans[2 * fixture_span_n] = base;
    fixture_spans[2 * fixture_span_n + 1] = count;
    ++fixture_span_n;
}

/* Up to `steps` steps of every live sample served by threads [base, base + count); `map` is the
 * sample of each thread, or NULL: thread t serves sample t. */
/* @p counter_bytes: the width the finished counter's slot states (4: uint32, 8: uint64). */
static void count_steps_w(void* const* params, int64_t base, int64_t count, int steps, const int32_t* map, int mask_bytes, int counter_bytes) {
    double* k = (double*)((const struct fixture_handle*)params[0])->data;
    const double* limit = (const double*)((const struct fixture_handle*)params[1])->data;
    char* mask = (char*)((const struct fixture_handle*)params[2])->data;
    void* finished = ((const struct fixture_handle*)params[3])->data;
    for (int64_t t = base; t < base + count; ++t) {
        const int64_t i = map ? map[t] : t;
        for (int s = 0; s < steps && !(mask_bytes == 4 ? ((int32_t*)mask)[i] != 0 : mask[i] != 0); ++s) {
            k[i] += 1.0;
            if (k[i] >= limit[i]) {
                if (mask_bytes == 4) ((int32_t*)mask)[i] = 1; else mask[i] = 1;
                if (counter_bytes == 4) __atomic_fetch_add((uint32_t*)finished, 1u, __ATOMIC_RELAXED);
                else __atomic_fetch_add((uint64_t*)finished, 1u, __ATOMIC_RELAXED);
            }
        }
    }
}

static void count_steps(void* const* params, int64_t base, int64_t count, int steps, const int32_t* map) {
    count_steps_w(params, base, count, steps, map, 1, (int)sizeof(eg_test_address));
}

EG_TEST_HOST_SCRATCH_EXPORT(count1_host, 0)
void count1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    count_steps(params, base, count, 1, NULL);
}

/* count1 whose finished counter is of the other address width's type (count1_counter_other). */
EG_TEST_HOST_SCRATCH_EXPORT(count1_other_host, 0)
void count1_other_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    count_steps_w(params, base, count, 1, NULL, 1, EG_TEST_ADDRESS_BYTES == 8 ? 4 : 8);
}

EG_TEST_HOST_SCRATCH_EXPORT(mix2_host, 0)
void mix2_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const double* limit = (const double*)((const struct fixture_handle*)params[1])->data;
    const char* mask = (const char*)((const struct fixture_handle*)params[2])->data;
    uint32_t* mix_a = (uint32_t*)((const struct fixture_handle*)params[4])->data;
    uint32_t* mix_b = (uint32_t*)((const struct fixture_handle*)params[5])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        if (mask[i] != 0) continue;
        __atomic_fetch_add(&mix_a[limit[i] >= 6.0 ? 1 : 0], 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&mix_b[(int64_t)limit[i] % 3], 1u, __ATOMIC_RELAXED);
    }
    count_steps(params, base, count, 1, NULL);
}

EG_TEST_HOST_SCRATCH_EXPORT(count3_host, 0)
void count3_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    count_steps(params, base, count, 3, NULL);
}

EG_TEST_HOST_SCRATCH_EXPORT(count1a_host, 0)
void count1a_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    count_steps(params, base, count, 1, (const int32_t*)((const struct fixture_handle*)params[4])->data);
}

EG_TEST_HOST_SCRATCH_EXPORT(count3a_host, 0)
void count3a_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    count_steps(params, base, count, 3, (const int32_t*)((const struct fixture_handle*)params[4])->data);
}

EG_TEST_HOST_SCRATCH_EXPORT(countA_host, 0)
void countA_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    count_steps(params, base, count, (int)*(const eg_test_index*)((const struct fixture_handle*)params[4])->data, NULL);
}

EG_TEST_HOST_SCRATCH_EXPORT(countAa_host, 0)
void countAa_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    count_steps(params, base, count, (int)*(const eg_test_index*)((const struct fixture_handle*)params[4])->data,
                (const int32_t*)((const struct fixture_handle*)params[5])->data);
}

/* The int32-mask variants of count1 and count1a. */
EG_TEST_HOST_SCRATCH_EXPORT(count1i_host, 0)
void count1i_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    count_steps_w(params, base, count, 1, NULL, 4, (int)sizeof(eg_test_address));
}

EG_TEST_HOST_SCRATCH_EXPORT(count1ia_host, 0)
void count1ia_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    count_steps_w(params, base, count, 1, (const int32_t*)((const struct fixture_handle*)params[4])->data, 4, (int)sizeof(eg_test_address));
}

/* An active set over groups of 5 lanes: thread t serves lane map[t / 5] * 5 + t % 5; a lane past n is skipped. */
enum { GROUP = 5 };
EG_TEST_HOST_SCRATCH_EXPORT(count1g_host, 0)
void count1g_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* k = (double*)((const struct fixture_handle*)params[0])->data;
    const double* limit = (const double*)((const struct fixture_handle*)params[1])->data;
    char* mask = (char*)((const struct fixture_handle*)params[2])->data;
    eg_test_address* finished = (eg_test_address*)((const struct fixture_handle*)params[3])->data;
    const int32_t* map = (const int32_t*)((const struct fixture_handle*)params[4])->data;
    for (int64_t t = base; t < base + count; ++t) {
        const int64_t i = (int64_t)map[t / GROUP] * GROUP + t % GROUP;
        if (i >= n) {
            __atomic_fetch_add(&fixture_past_n, 1, __ATOMIC_RELAXED);
            continue;
        }
        if (mask[i] != 0) continue;
        k[i] += 1.0;
        if (k[i] >= limit[i]) {
            mask[i] = 1;
            __atomic_fetch_add(finished, 1u, __ATOMIC_RELAXED);
        }
    }
}

EG_TEST_HOST_SCRATCH_EXPORT(widesum_host, 0)
void widesum_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = (double*)((const struct fixture_handle*)params[0])->data;
    const struct fixture_handle* theta = (const struct fixture_handle*)params[1];
    (void)n;
    for (int64_t e = base; e < base + count; ++e) {
        double v = 0.0, w = 1.0;
        for (int64_t c = 0; c < 3; ++c, w *= 10.0) {
            const int64_t at = 3 * e + c;
            v += w * ((const double*)theta->data)[at < (int64_t)theta->samples ? at : (int64_t)theta->samples - 1];
        }
        y[e] = v;
    }
}

/* Wide planes of 3 rows: wo[r][i] = 2 * wi[r][i] + r; y[i] records both handles' extents. */
EG_TEST_HOST_SCRATCH_EXPORT(widemul_host, 0)
void widemul_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const struct fixture_handle* wo = (const struct fixture_handle*)params[0];
    const struct fixture_handle* wi = (const struct fixture_handle*)params[1];
    double* y = (double*)((const struct fixture_handle*)params[2])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        for (int r = 0; r < 3; ++r)
            ((double*)wo->data)[r * wo->samples + i] = 2.0 * ((const double*)wi->data)[r * wi->samples + i] + r;
        y[i] = (double)wi->samples + 1000.0 * (double)wo->samples;
    }
}

/* A gathered 2x2 matrix of m columns: y[i] = M00 + 10 M01 + 100 M10 + 1000 M11 at column i % m. */
EG_TEST_HOST_SCRATCH_EXPORT(gath_host, 0)
void gath_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = (double*)((const struct fixture_handle*)params[0])->data;
    const struct fixture_mirror* m = (const struct fixture_mirror*)params[1];
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        const uint64_t col = (uint64_t)i % m->samples;
        double v = 0.0, w = 1.0;
        for (int c = 0; c < 4; ++c, w *= 10.0) v += w * m->data[c * m->comp_stride + col * m->sample_stride];
        y[i] = v;
    }
}

/* A thread box (4 lanes 3 apart): thread th serves lanes (th / 3) * 12 + th % 3 + 3 j, j < 4, below n: y = 2x + 1. */
int64_t fixture_box_threads;
EG_TEST_HOST_SCRATCH_EXPORT(boxed_host, 0)
void boxed_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = (double*)((const struct fixture_handle*)params[0])->data;
    const double* x = (const double*)((const struct fixture_handle*)params[1])->data;
    __atomic_fetch_add(&fixture_box_threads, count, __ATOMIC_RELAXED);
    for (int64_t th = base; th < base + count; ++th)
        for (int64_t j = 0; j < 4; ++j) {
            const int64_t sample = (th / 3) * 12 + th % 3 + 3 * j;
            if (sample < n) y[sample] = 2.0 * x[sample] + 1.0;
        }
}

/* A shared parameter plane read flat: y = x * A[0] + A[3]. */
EG_TEST_HOST_SCRATCH_EXPORT(shr_host, 0)
void shr_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = (double*)((const struct fixture_handle*)params[0])->data;
    const double* x = (const double*)((const struct fixture_handle*)params[1])->data;
    const double* a = (const double*)((const struct fixture_handle*)params[2])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) y[i] = x[i] * a[0] + a[3];
}

/* Index sets: thread t serves sample map[t] (samples) or sample t (prefix): y[sample] = 2 * x[sample] + 1. */
/* thread t serves sample t: tot[t / 4] sums the samples of its row that ran; params tot, tot_c, x, count */
EG_TEST_HOST_SCRATCH_EXPORT(prefixsum_host, 0)
void prefixsum_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* tot = (double*)((const struct fixture_handle*)params[0])->data;
    double* comp = (double*)((const struct fixture_handle*)params[1])->data;
    const double* x = (const double*)((const struct fixture_handle*)params[2])->data;
    (void)n;
    for (int64_t t = base; t < base + count; ++t) {
        if (t % 4 == 0) tot[t / 4] = 0.0, comp[t / 4] = 0.0;
        tot[t / 4] += x[t];
    }
}

/* rows of 4 samples: tot[r] = min of x, mx[r] = max of x; params tot, mx, x */
EG_TEST_HOST_SCRATCH_EXPORT(cells_host, 0)
void cells_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* tot = (double*)((const struct fixture_handle*)params[0])->data;
    double* mx = (double*)((const struct fixture_handle*)params[1])->data;
    const double* x = (const double*)((const struct fixture_handle*)params[2])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        const int64_t r = i / 4;
        if (i % 4 == 0) tot[r] = 1e300, mx[r] = -1e300;
        if (x[i] < tot[r]) tot[r] = x[i];
        if (x[i] > mx[r]) mx[r] = x[i];
    }
}

/* rows of 4 samples of a minimum with its position: lo[r] and at[r] hold the smallest non-NaN x of the row, lo_comp[r] and at_comp[r] the sample
 * that has it (the first of equals; n when every x of the row is NaN); params lo, at, x, lo_comp, at_comp */
EG_TEST_HOST_SCRATCH_EXPORT(cellpos_host, 0)
void cellpos_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* lo = (double*)((const struct fixture_handle*)params[0])->data;
    double* at = (double*)((const struct fixture_handle*)params[1])->data;
    const double* x = (const double*)((const struct fixture_handle*)params[2])->data;
    double* lo_sample = (double*)((const struct fixture_handle*)params[3])->data;
    double* at_sample = (double*)((const struct fixture_handle*)params[4])->data;
    for (int64_t i = base; i < base + count; i += 4) {
        const int64_t r = i / 4;
        double best = 0.0 / 0.0;
        int64_t sample = n;
        for (int64_t j = i; j < i + 4 && j < base + count; ++j)
            if (x[j] == x[j] && (sample == n || x[j] < best)) best = x[j], sample = j;
        lo[r] = at[r] = best;
        lo_sample[r] = at_sample[r] = (double)sample;
    }
}

/* acc[i / 4] += x[i], acc_c[i / 4] += 0.5; the fold: acc += acc_c, acc_c = 0.125 over the target's slots; params acc, acc_c, x */
EG_TEST_HOST_SCRATCH_EXPORT(keyed_host, 0)
void keyed_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* acc = (double*)((const struct fixture_handle*)params[0])->data;
    double* comp = (double*)((const struct fixture_handle*)params[1])->data;
    const double* x = (const double*)((const struct fixture_handle*)params[2])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) acc[i / 4] += x[i], comp[i / 4] += 0.5;
}

EG_TEST_HOST_SCRATCH_EXPORT(keyed__fold_acc_host, 0)
void keyed__fold_acc_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* acc = (double*)((const struct fixture_handle*)params[0])->data;
    double* comp = (double*)((const struct fixture_handle*)params[1])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) acc[i] += comp[i], comp[i] = 0.125;
}

EG_TEST_HOST_SCRATCH_EXPORT(samples_host, 0)
void samples_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = (double*)((const struct fixture_handle*)params[0])->data;
    const double* x = (const double*)((const struct fixture_handle*)params[1])->data;
    const int32_t* map = (const int32_t*)((const struct fixture_handle*)params[2])->data;
    const int64_t samples
        = (int64_t)((const struct fixture_handle*)params[1])->samples;
    (void)n;
    for (int64_t t = base; t < base + count; ++t) {
        if (map[t] < 0
            || map[t] >= samples) { /* a checked unit: an entry that names no sample
                                     skips and is claimed (slot 2, the map) */
            scat_claim(
                (int64_t*)((const struct fixture_handle*)params[4])->data, 2,
                map[t]);
            continue;
        }
        y[map[t]] = 2.0 * x[map[t]] + 1.0;
    }
}

/* samples whose check names a slot the unit does not have (it has 5): a sample
 * outside the plane claims slot 7. */
EG_TEST_HOST_SCRATCH_EXPORT(samples_stray_host, 0)
void samples_stray_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    const int32_t* map
        = (const int32_t*)((const struct fixture_handle*)params[2])->data;
    const int64_t samples
        = (int64_t)((const struct fixture_handle*)params[1])->samples;
    (void)n;
    for (int64_t t = base; t < base + count; ++t)
        if (map[t] < 0 || map[t] >= samples)
            scat_claim(
                (int64_t*)((const struct fixture_handle*)params[4])->data, 7,
                map[t]);
}

/* An index set with a 64-bit map over samples that need not exist in memory:
 * thread t writes out[t] = 2 * map[t] + 1. The map is read as a number, never
 * as a place in a plane, so no read of it can leave a plane (the unit is
 * checked all the same, as every index set's is). */
EG_TEST_HOST_SCRATCH_EXPORT(samples64_host, 0)
void samples64_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* out = (double*)((const struct fixture_handle*)params[0])->data;
    const int64_t* map = (const int64_t*)((const struct fixture_handle*)params[1])->data;
    (void)n;
    for (int64_t t = base; t < base + count; ++t) out[t] = 2.0 * (double)map[t] + 1.0;
}

/* The uniforms a unit holds, as the wire bytes the door stored for them, one
 * 64-bit cell each in the LOOKUP plane (slot 0): params out, i32, u32, i64, r,
 * b (a float64 unit), and out, r (the float32 unit). */
EG_TEST_HOST_SCRATCH_EXPORT(unif_host, 0)
void unif_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    uint64_t* out = (uint64_t*)((const struct fixture_handle*)params[0])->data;
    (void)base, (void)count, (void)n;
    out[0] = *(const uint32_t*)params[1];
    out[1] = *(const uint32_t*)params[2];
    out[2] = *(const uint64_t*)params[3];
    out[3] = *(const uint64_t*)params[4];
    out[4] = *(const uint8_t*)params[5];
}

EG_TEST_HOST_SCRATCH_EXPORT(unif32_host, 0)
void unif32_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    uint64_t* out = (uint64_t*)((const struct fixture_handle*)params[0])->data;
    (void)base, (void)count, (void)n;
    out[0] = *(const uint32_t*)params[1];
}

EG_TEST_HOST_SCRATCH_EXPORT(prefix_host, 0)
void prefix_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    double* y = (double*)((const struct fixture_handle*)params[0])->data;
    const double* x = (const double*)((const struct fixture_handle*)params[1])->data;
    (void)n;
    for (int64_t t = base; t < base + count; ++t) y[t] = 2.0 * x[t] + 1.0;
}

/* v[c] += w[c]*s + table[idx % tlen] (c < 3); o = v0 + v1 + v2 + (mm0 + mm1 + mm2 + mm3) + n. */
EG_TEST_HOST_SCRATCH_EXPORT(vecs_host, 0)
void vecs_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const struct fixture_mirror* v = (const struct fixture_mirror*)params[0];
    const struct fixture_mirror* w = (const struct fixture_mirror*)params[1];
    const struct fixture_mirror* mm = (const struct fixture_mirror*)params[2];
    const int32_t* idx = (const int32_t*)((const struct fixture_handle*)params[3])->data;
    const struct fixture_handle* table = (const struct fixture_handle*)params[4];
    const eg_test_address nn = *(const eg_test_address*)params[5];
    const struct fixture_mirror* o = (const struct fixture_mirror*)params[6];
    const double s = *(const double*)params[7];
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        const double add = ((const double*)table->data)[(uint64_t)idx[i] % table->samples];
        for (int c = 0; c < 3; ++c)
            v->data[c * v->comp_stride + i * v->sample_stride] += w->data[c * w->comp_stride + i * w->sample_stride] * s + add;
        double m = 0.0;
        for (int c = 0; c < 4; ++c) m += mm->data[c * mm->comp_stride + i * mm->sample_stride];
        o->data[i * o->sample_stride] = (v->data[i * v->sample_stride] + v->data[v->comp_stride + i * v->sample_stride] +
                                         v->data[2 * v->comp_stride + i * v->sample_stride]) + m + (double)nn;
    }
}

/* ---- the size block (plugin/gref_layout.h's field order) ------------------ */

/* ---- SEGMENTED groups: slots k, limit, mask, finished, then the group's own; thread t of branch j serves the slot offsets[j] + t ---- */
static void seg_step(void* const* params, int j, int64_t i, double step) {
    double* k = (double*)((const struct fixture_handle*)params[0])->data;
    const double* limit = (const double*)((const struct fixture_handle*)params[1])->data;
    char* mask = (char*)((const struct fixture_handle*)params[2])->data;
    eg_test_address* finished = (eg_test_address*)((const struct fixture_handle*)params[3])->data;
    (void)j;
    k[i] += step;
    if (k[i] >= limit[i]) {
        mask[i] = 1;
        __atomic_fetch_add(finished, 1u, __ATOMIC_RELAXED);
    }
}

static int is_dead(void* const* params, int64_t i) { return ((const char*)((const struct fixture_handle*)params[2])->data)[i] != 0; }

static double sg_step_of(const double* limit, int64_t i) { return limit[i] >= 6.0 ? 2.0 : 1.0; }

EG_TEST_HOST_SCRATCH_EXPORT(sg_cls_host, 0)
void sg_cls_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const double* limit = (const double*)((const struct fixture_handle*)params[0])->data;
    eg_test_index* cls = (eg_test_index*)((const struct fixture_handle*)params[1])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) cls[i] = limit[i] >= 6.0 ? 1 : 0;
}

static void sg_branch(void* const* params, int j, int64_t base, int64_t count) {
    const int64_t* offsets = (const int64_t*)((const struct fixture_handle*)params[4])->data;
    for (int64_t t = base; t < base + count; ++t) {
        const int64_t i = offsets[j] + t;
        if (i >= offsets[j + 1]) break;
        if (!is_dead(params, i)) seg_step(params, j, i, j + 1.0);
    }
}

EG_TEST_HOST_SCRATCH_EXPORT(sg_k0_host, 0)
void sg_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; sg_branch(params, 0, base, count); }

/* ---- units without stages that hold per-sample scratch: the plane "hd0", two
 * reals a sample, made and bound by eagle ---- */
/* Sample i's slice of the scratch plane at params[@p slot], or NULL when its
 * handle does not hold two reals for each of @p n samples. */
static double* scratch_slice(
    void* const* params, int slot, int64_t i, int64_t n)
{
    const struct fixture_handle* h = (const struct fixture_handle*)params[slot];
    return h->samples == (uint64_t)(2 * n) ? (double*)h->data + 2 * i : NULL;
}

/* One step through the slice: s[1] counts the steps sample i has taken, so a
 * slice that is not the sample's own, or is not kept between launches, gives
 * another value. k <- 2 k + steps; a bad handle gives NaN. */
static void scratch_step(double* k, double* s)
{
    if (s == NULL) {
        *k = NAN;
        return;
    }
    s[1] += 1.0;
    s[0] = 2.0 * *k;
    *k   = s[0] + s[1];
}

/* "whs": slots k, hd0. */
/* "whb": slots k, hb, a BOOL plane of three bytes a sample: byte 2 counts the
 * sample's steps. "whi": slots k, hi, an INT64 plane of two a sample: element 1
 * counts them. Both give scratch_step's k; a handle that does not hold the
 * plane's elements gives NaN. */
EG_TEST_HOST_SCRATCH_EXPORT(whb_host, 0)
void whb_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    double* k = (double*)((const struct fixture_handle*)params[0])->data;
    const struct fixture_handle* h = (const struct fixture_handle*)params[1];
    for (int64_t i = base; i < base + count; ++i) {
        if (h->samples != (uint64_t)(3 * n)) {
            k[i] = NAN;
            continue;
        }
        uint8_t* s = (uint8_t*)h->data + 3 * i;
        s[2]       = (uint8_t)(s[2] + 1);
        k[i]       = 2.0 * k[i] + (double)s[2];
    }
}
EG_TEST_HOST_SCRATCH_EXPORT(whi_host, 0)
void whi_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    double* k = (double*)((const struct fixture_handle*)params[0])->data;
    const struct fixture_handle* h = (const struct fixture_handle*)params[1];
    for (int64_t i = base; i < base + count; ++i) {
        if (h->samples != (uint64_t)(2 * n)) {
            k[i] = NAN;
            continue;
        }
        int64_t* s = (int64_t*)h->data + 2 * i;
        s[1] += 1;
        k[i] = 2.0 * k[i] + (double)s[1];
    }
}

EG_TEST_HOST_SCRATCH_EXPORT(whs_host, 0)
void whs_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    double* k = (double*)((const struct fixture_handle*)params[0])->data;
    for (int64_t i = base; i < base + count; ++i)
        scratch_step(&k[i], scratch_slice(params, 1, i, n));
}

/* "whsr": slots k, limit, mask, finished, hd0; a sample finishes once it has
 * taken limit steps. */
EG_TEST_HOST_SCRATCH_EXPORT(whsr_host, 0)
void whsr_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    double* k = (double*)((const struct fixture_handle*)params[0])->data;
    const double* limit
        = (const double*)((const struct fixture_handle*)params[1])->data;
    char* mask = (char*)((const struct fixture_handle*)params[2])->data;
    eg_test_address* finished
        = (eg_test_address*)((const struct fixture_handle*)params[3])->data;
    for (int64_t i = base; i < base + count; ++i) {
        if (mask[i])
            continue;
        double* s = scratch_slice(params, 4, i, n);
        scratch_step(&k[i], s);
        if (s == NULL || s[1] >= limit[i]) {
            mask[i] = 1;
            __atomic_fetch_add(finished, 1u, __ATOMIC_RELAXED);
        }
    }
}

/* "sgw": the static group "sg" (slots k, limit, mask, finished, sg_offsets,
 * hd0) whose branches step through their own scratch slice at the sorted
 * position, each by its class's step: the same k as "sg" when every slice is
 * the branch's own. */
static void sgw_branch(
    void* const* params, int j, int64_t base, int64_t count, int64_t n)
{
    const int64_t* offsets
        = (const int64_t*)((const struct fixture_handle*)params[4])->data;
    for (int64_t t = base; t < base + count; ++t) {
        const int64_t i = offsets[j] + t;
        if (i >= offsets[j + 1])
            break;
        if (is_dead(params, i))
            continue;
        double* s = scratch_slice(params, 5, i, n);
        if (s != NULL)
            s[0] = j + 1.0;
        seg_step(params, j, i, s != NULL ? s[0] : NAN);
    }
}
EG_TEST_HOST_SCRATCH_EXPORT(sgw_k0_host, 0)
void sgw_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    sgw_branch(params, 0, base, count, n);
}
EG_TEST_HOST_SCRATCH_EXPORT(sgw_k1_host, 0)
void sgw_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    sgw_branch(params, 1, base, count, n);
}
EG_TEST_HOST_SCRATCH_EXPORT(sg_k1_host, 0)
void sg_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; sg_branch(params, 1, base, count); }

/* The branches of the two-mask groups, over the masks mask and skip: a sample set in skip is left alone. "sgr" leaves alone those set in mask too
 * and marks neither; "sgm" does the same and sets skip of the samples that reach their limit; "sgv" reads mask as a value, a half step more. */
enum two_mask_use { MASKS_READ, SKIP_MARKED, MASK_A_VALUE };
static void two_mask_branch(void* const* params, int j, int64_t base, int64_t count, enum two_mask_use use) {
    double* k = (double*)((const struct fixture_handle*)params[0])->data;
    const double* limit = (const double*)((const struct fixture_handle*)params[1])->data;
    const char* mask = (const char*)((const struct fixture_handle*)params[2])->data;
    char* skip = (char*)((const struct fixture_handle*)params[3])->data;
    const int64_t* offsets = (const int64_t*)((const struct fixture_handle*)params[4])->data;
    for (int64_t t = base; t < base + count; ++t) {
        const int64_t i = offsets[j] + t;
        if (i >= offsets[j + 1]) break;
        if (skip[i] || (mask[i] && use != MASK_A_VALUE)) continue;
        k[i] += j + 1.0 + (mask[i] ? 0.5 : 0.0);
        if (use != SKIP_MARKED || k[i] < limit[i]) continue;
        skip[i] = 1;
        __atomic_fetch_add((eg_test_address*)((const struct fixture_handle*)params[5])->data, 1u, __ATOMIC_RELAXED);
    }
}

EG_TEST_HOST_SCRATCH_EXPORT(sgr_k0_host, 0)
void sgr_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; two_mask_branch(params, 0, base, count, MASKS_READ); }
EG_TEST_HOST_SCRATCH_EXPORT(sgr_k1_host, 0)
void sgr_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; two_mask_branch(params, 1, base, count, MASKS_READ); }
EG_TEST_HOST_SCRATCH_EXPORT(sgm_k0_host, 0)
void sgm_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; two_mask_branch(params, 0, base, count, SKIP_MARKED); }
EG_TEST_HOST_SCRATCH_EXPORT(sgm_k1_host, 0)
void sgm_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; two_mask_branch(params, 1, base, count, SKIP_MARKED); }
EG_TEST_HOST_SCRATCH_EXPORT(sgv_k0_host, 0)
void sgv_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; two_mask_branch(params, 0, base, count, MASK_A_VALUE); }
EG_TEST_HOST_SCRATCH_EXPORT(sgv_k1_host, 0)
void sgv_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; two_mask_branch(params, 1, base, count, MASK_A_VALUE); }

EG_TEST_HOST_SCRATCH_EXPORT(sgf_host, 0)
void sgf_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const double* limit = (const double*)((const struct fixture_handle*)params[1])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i)
        if (!is_dead(params, i)) seg_step(params, 0, i, sg_step_of(limit, i));
}


/* sga: slots k, limit, mask, finished, then sga_offsets / sga_mix (4) and how (5); a step adds `path` to how */
static void sga_step(void* const* params, int64_t i, double step, double path) {
    ((double*)((const struct fixture_handle*)params[5])->data)[i] += path;
    seg_step(params, 0, i, step);
}

EG_TEST_HOST_SCRATCH_EXPORT(sga_cls_host, 0)
void sga_cls_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; sg_cls_host(params, base, count, n, scratch); }

static void sga_branch(void* const* params, int j, int64_t base, int64_t count) {
    const int64_t* offsets = (const int64_t*)((const struct fixture_handle*)params[4])->data;
    for (int64_t t = base; t < base + count; ++t) {
        const int64_t i = offsets[j] + t;
        if (i >= offsets[j + 1]) break;
        if (!is_dead(params, i)) sga_step(params, i, j + 1.0, 1.0);
    }
}

EG_TEST_HOST_SCRATCH_EXPORT(sga_k0_host, 0)
void sga_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; sga_branch(params, 0, base, count); }
EG_TEST_HOST_SCRATCH_EXPORT(sga_k1_host, 0)
void sga_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; sga_branch(params, 1, base, count); }

EG_TEST_HOST_SCRATCH_EXPORT(sga_host, 0)
void sga_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const double* limit = (const double*)((const struct fixture_handle*)params[1])->data;
    uint32_t* mix = (uint32_t*)((const struct fixture_handle*)params[4])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i)
        if (!is_dead(params, i)) {
            __atomic_fetch_add(&mix[limit[i] >= 6.0 ? 1 : 0], 1u, __ATOMIC_RELAXED);
            sga_step(params, i, sg_step_of(limit, i), 1000.0);
        }
}

/* dg: slots k, limit, mask, finished, offsets (4), class (5), stale (6), pos (7); the class of a sample is k >= 4 */
static int dg_class(const double* k, int64_t i) { return k[i] >= 4.0 ? 1 : 0; }

static void dg_branch(void* const* params, int j, int64_t base, int64_t count) {
    const double* k = (const double*)((const struct fixture_handle*)params[0])->data;
    const int64_t* offsets = (const int64_t*)((const struct fixture_handle*)params[4])->data;
    eg_test_index* cls = (eg_test_index*)((const struct fixture_handle*)params[5])->data;
    char* stale = (char*)((const struct fixture_handle*)params[6])->data;
    double* pos = (double*)((const struct fixture_handle*)params[7])->data;
    for (int64_t t = base; t < base + count; ++t) {
        const int64_t i = offsets[j] + t;
        if (i >= offsets[j + 1]) break;
        if (is_dead(params, i)) continue;
        const int c = dg_class(k, i);
        cls[i] = c;
        stale[i] = c != j;
        pos[i] = (double)i;
        if (c == j) seg_step(params, j, i, 0.125 * (j + 1));
    }
}

EG_TEST_HOST_SCRATCH_EXPORT(dg_k0_host, 0)
void dg_k0_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; dg_branch(params, 0, base, count); }
EG_TEST_HOST_SCRATCH_EXPORT(dg_k1_host, 0)
void dg_k1_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) { (void)scratch; (void)n; dg_branch(params, 1, base, count); }

/* the sweep: slots k, limit, mask, finished, active map (4), active count (5); it steps each stale slot by its class */
EG_TEST_HOST_SCRATCH_EXPORT(dg_sweep_host, 0)
void dg_sweep_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const double* k = (const double*)((const struct fixture_handle*)params[0])->data;
    const int32_t* map = (const int32_t*)((const struct fixture_handle*)params[4])->data;
    const int64_t live = ((const uint32_t*)((const struct fixture_handle*)params[5])->data)[0];
    const int64_t stop = base + count < live ? base + count : live;
    (void)n;
    for (int64_t t = base; t < stop; ++t) {
        const int64_t i = map[t];
        if (!is_dead(params, i)) seg_step(params, 0, i, 0.125 * (dg_class(k, i) + 1));
    }
}

/* dgs: the group "dg" whose sweep keeps each sample's step in a scratch plane the library makes (slot 6, "scr"); its branches are dg's. */
EG_TEST_HOST_SCRATCH_EXPORT(dgs_sweep_host, 0)
void dgs_sweep_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const double* k = (const double*)((const struct fixture_handle*)params[0])->data;
    const int32_t* map = (const int32_t*)((const struct fixture_handle*)params[4])->data;
    const int64_t live = ((const uint32_t*)((const struct fixture_handle*)params[5])->data)[0];
    double* scr = (double*)((const struct fixture_handle*)params[6])->data;
    const int64_t stop = base + count < live ? base + count : live;
    (void)n;
    for (int64_t t = base; t < stop; ++t) {
        const int64_t i = map[t];
        scr[i] = 0.125 * (dg_class(k, i) + 1);
        if (!is_dead(params, i)) seg_step(params, 0, i, scr[i]);
    }
}

EG_TEST_HOST_SCRATCH_EXPORT(dgf_host, 0)
void dgf_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    const double* k = (const double*)((const struct fixture_handle*)params[0])->data;
    (void)n;
    for (int64_t i = base; i < base + count; ++i)
        if (!is_dead(params, i)) seg_step(params, 0, i, 0.125 * (dg_class(k, i) + 1));
}

#if FIXTURE_BLOCK != 2
EG_FIXTURE_EXPORT extern const uint64_t eagle_layout_sizes[5];
/* GRefMirror, ScalarHandle, IntHandle, the index type (the library's address width), the partition triple */
const uint64_t eagle_layout_sizes[5] = {
    40, FIXTURE_BLOCK == 1 ? 48 : sizeof(struct fixture_handle), 32, EG_TEST_ADDRESS_BYTES, 3 * sizeof(int64_t) };
#endif

/* ---- the meta ------------------------------------------------------------ */

#define SLOT_OF(var, role_, dtype_, name_)                                     \
    static const struct eg_unit_slot var = {                                   \
        .struct_size = sizeof(struct eg_unit_slot), .flags = 0, .role = role_, \
        .dtype = dtype_, .rank = 0, .like_slot = -1, .n_gather = 0,            \
        .shape = NULL, .gather = NULL, .name = name_ }
#define SLOT(var, role_, name_) SLOT_OF(var, role_, EG_DTYPE_REAL, name_)
/* the two int64 cells (violated slot, index) a checked unit's generated checks
 * claim */
static const int64_t fault_cells_shape[] = { 2 };
#define SLOT_FAULT(var)                                                        \
    static const struct eg_unit_slot var                                       \
        = { .struct_size = sizeof(struct eg_unit_slot),                        \
              .flags     = EG_SLOT_SHARED,                                     \
              .role      = EG_ROLE_LOOKUP,                                     \
              .dtype     = EG_DTYPE_INT64,                                     \
              .rank      = 1,                                                  \
              .like_slot = -1,                                                 \
              .shape     = fault_cells_shape,                                  \
              .name      = "fault" }
/* a written plane whose writes only accumulate */
#define ZSLOT_OF(var, dtype_, name_)                                           \
    static const struct eg_unit_slot var = {                                   \
        .struct_size = sizeof(struct eg_unit_slot), .flags = EG_SLOT_ZEROED,   \
        .role = EG_ROLE_PLANE_OUT, .dtype = dtype_, .rank = 0, .like_slot = -1, \
        .n_gather = 0, .shape = NULL, .gather = NULL, .name = name_ }

SLOT(slot_y, EG_ROLE_MUTABLE, "y");
SLOT(slot_x, EG_ROLE_PLANE_IN, "x");
SLOT(slot_a, EG_ROLE_UNIFORM, "a");
SLOT(slot_b, EG_ROLE_UNIFORM, "b");

static const struct eg_unit_slot* const slots[] = { &slot_y, &slot_x, &slot_a, &slot_b };

static const struct eg_unit_body body = {
    .struct_size = sizeof(struct eg_unit_body),
    .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 4,
    .slots = slots,
};

/* Every slot or table index is written: -1 is absent, the zero a C
 * initializer leaves would name slot 0. */
static const struct eg_unit_launch launch = {
    .struct_size = sizeof(struct eg_unit_launch),
    .n_sample_axes = 0,
    .block = 0,
    .active_map_slot = -1,
    .active_count_slot = -1,
    .index_map_slot = -1,
    .index_count_slot = -1,
    .n_plane_axes = 0,
    .group = 1,
};

#define DIGEST(c) { c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, \
                    c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c }

static const struct eg_unit_meta unit_axpb = {
    .struct_size = sizeof(struct eg_unit_meta),
    .name = "axpb",
    .digest = DIGEST(AXPB_DIGEST_BYTE),
    .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    HOST_TARGET(.entry = "axpb_host"),
    .body = &body,
    .launch = &launch,
};

/* axpb lowered under caller-stated cards (loads as axpb does), and axpb with a flag bit eagle does not know (refused). */
static const struct eg_unit_meta unit_axpb_cards = {
    .struct_size = sizeof(struct eg_unit_meta),
    .flags = EG_UNIT_CALLER_CARDS,
    .name = "axpb_cards",
    .digest = DIGEST(0xD4),
    .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    HOST_TARGET(.entry = "axpb_host"),
    .body = &body,
    .launch = &launch,
};

static const struct eg_unit_meta unit_axpb_badflag = {
    .struct_size = sizeof(struct eg_unit_meta),
    .flags = 1u << 2,
    .name = "axpb_badflag",
    .digest = DIGEST(0xD5),
    .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    HOST_TARGET(.entry = "axpb_host"),
    .body = &body,
    .launch = &launch,
};

/* axpb whose launch record is of another size, and axpb whose derived record
 * has a non-zero reserved member: both refused at load, naming the record. */
static const struct eg_unit_launch launch_other_size = {
    .struct_size       = sizeof(struct eg_unit_launch) - 8u,
    .active_map_slot   = -1,
    .active_count_slot = -1,
    .index_map_slot    = -1,
    .index_count_slot  = -1,
    .group             = 1,
};
static const struct eg_unit_derived derived_reserved = {
    .struct_size = sizeof(struct eg_unit_derived),
    .reserved0   = 1,
};
static const struct eg_unit_meta unit_axpb_launch_size = {
    .struct_size         = sizeof(struct eg_unit_meta),
    .name                = "axpb_launch_size",
    .digest              = DIGEST(0xF6),
    .pattern             = EG_PATTERN_PURE,
    .precision         = EG_PRECISION_FLOAT64,
    HOST_TARGET(.entry = "axpb_host"),
    .body                = &body,
    .launch              = &launch_other_size,
};
static const struct eg_unit_meta unit_axpb_derived_reserved = {
    .struct_size         = sizeof(struct eg_unit_meta),
    .name                = "axpb_derived_reserved",
    .digest              = DIGEST(0xF7),
    .pattern             = EG_PATTERN_PURE,
    .precision         = EG_PRECISION_FLOAT64,
    HOST_TARGET(.entry = "axpb_host"),
    .body                = &body,
    .launch              = &launch,
    .derived             = &derived_reserved,
};

static const struct eg_unit_ref ref_axpb_stage_reserved = {
    .struct_size = sizeof(struct eg_unit_ref), .name = "axpb_stage_reserved", .digest = DIGEST(0xF8) };
static const struct eg_unit_stage stage_reserved = {
    .struct_size = sizeof(struct eg_unit_stage), .unit = &ref_axpb_stage_reserved, .keyed = -1, .reserved0 = 1 };
static const struct eg_unit_stage* const stage_reserved_list[] = { &stage_reserved };
static const struct eg_unit_meta unit_axpb_stage_reserved = {
    .struct_size         = sizeof(struct eg_unit_meta),
    .name                = "axpb_stage_reserved",
    .digest              = DIGEST(0xF8),
    .pattern             = EG_PATTERN_PURE,
    .precision         = EG_PRECISION_FLOAT64,
    HOST_TARGET(.entry = "axpb_host"),
    .n_stages            = 1,
    .stages              = stage_reserved_list,
    .body                = &body,
    .launch              = &launch,
};

/* axpb with an address width that is neither 4 nor 8: 2, and 16 */
static const struct eg_unit_meta unit_axpb_address_width = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_address_width", .digest = DIGEST(0xFF), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .address_bytes = 2, .n_targets = 1,
    .targets = (const struct eg_unit_target* const[]){ EG_TEST_HOST_RECORD(.entry = "axpb_host") },
    .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_address_16 = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_address_16", .digest = DIGEST(0xFF), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .address_bytes = 16, .n_targets = 1,
    .targets = (const struct eg_unit_target* const[]){ EG_TEST_HOST_RECORD(.entry = "axpb_host") },
    .body = &body, .launch = &launch };
/* axpb with a "cuda" record no host door reads (a fact it does not know, in a record of the key's own shape), and the unit's own "host" record. */
static const struct eg_unit_meta unit_axpb_cuda_ignored = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_cuda_ignored", .digest = DIGEST(0xF9), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    CUDA_AND_HOST_TARGETS((.entry = "absent_device_entry", .n_facts = 1,
                              .facts = (const struct eg_unit_fact* const[]){ EG_TEST_FACT(7, "unknown", .number = 3) }),
        (.entry = "axpb_host")),
    .body = &body, .launch = &launch };
/* axpb with two "host" records, and with an address width other than its library's */
static const struct eg_unit_meta unit_axpb_two_hosts = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_two_hosts", .digest = DIGEST(0xFA), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .address_bytes = EG_TEST_ADDRESS_BYTES, .n_targets = 2,
    .targets = (const struct eg_unit_target* const[]){ EG_TEST_HOST_RECORD(.entry = "axpb_host"),
        EG_TEST_HOST_RECORD(.entry = "axpb_host") },
    .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_address_bytes = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_address_bytes", .digest = DIGEST(0xFB), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .address_bytes = 12 - EG_TEST_ADDRESS_BYTES, .n_targets = 1,
    .targets = (const struct eg_unit_target* const[]){ EG_TEST_HOST_RECORD(.entry = "axpb_host") },
    .body = &body, .launch = &launch };
/* axpb whose "host" record states a fold for a body of no companion, a fact the host runtime does not know, and a record of another size */
static const struct eg_unit_meta unit_axpb_host_folds = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_host_folds", .digest = DIGEST(0xFC), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    HOST_TARGET(.entry = "axpb_host", .n_folds = 1, .folds = (const char* const[]){ "axpb_host" }), .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_host_fact = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_host_fact", .digest = DIGEST(0xFD), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, .entry = "axpb_host", .n_facts = 1,
        .facts = (const struct eg_unit_fact* const[]){ EG_TEST_FACT(EG_FACT_TEXT, EG_FACT_COMPILER, .text = "cc") }),
    .body = &body, .launch = &launch };
/* axpb whose host body keeps its values in 1 MiB of scratch, and one whose scratch reservation the system refuses */
static const struct eg_unit_meta unit_axpb_rows = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_rows", .digest = DIGEST(0x59), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, .entry = "axpb_rows_host", HOST_FACTS(0, AXPB_ROWS_BYTES)), .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_huge = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_huge", .digest = DIGEST(0x5A), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, .entry = "axpb_huge_host", HOST_FACTS(0, AXPB_HUGE_BYTES)), .body = &body, .launch = &launch };
/* axpb whose "host" record states another scratch figure than its library exports, states none, states it as text, states
 * a negative figure, and names an entry its library exports no figure for */
static const struct eg_unit_meta unit_axpb_scratch_other = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_scratch_other", .digest = DIGEST(0x55), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, .entry = "axpb_rows_host", HOST_FACTS(0, 4096)), .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_scratch_none = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_scratch_none", .digest = DIGEST(0x57), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, .entry = "axpb_host"), .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_scratch_text = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_scratch_text", .digest = DIGEST(0x58), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, .entry = "axpb_host", .n_facts = 1,
        .facts = (const struct eg_unit_fact* const[]){ EG_TEST_FACT(EG_FACT_TEXT, "host_scratch_bytes", .text = "0") }),
    .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_scratch_negative = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_scratch_negative", .digest = DIGEST(0x5B), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, .entry = "axpb_host", HOST_FACTS(0, -1)), .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_scratch_code = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_scratch_code", .digest = DIGEST(0x5D), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "axpb_kind_host"), .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_scratch_narrow = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_scratch_narrow", .digest = DIGEST(0x5E), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "axpb_narrow_host"), .body = &body, .launch = &launch };
/* a "host" record that names no entry and states scratch */
static const struct eg_unit_meta unit_axpb_scratch_entryless = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_scratch_entryless", .digest = DIGEST(0x5F), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, HOST_FACTS(0, 8)), .body = &body, .launch = &launch };
/* axpb stating a frame of 256 KiB; records stating no frame, a negative one, and one past what a host worker holds (8 MiB less 64 KiB) */
static const struct eg_unit_meta unit_axpb_frame_large = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_frame_large", .digest = DIGEST(0x63), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, .entry = "axpb_frame_host", HOST_FACTS(256 * 1024, 0)), .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_frame_none = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_frame_none", .digest = DIGEST(0x60), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, .entry = "axpb_host", .n_facts = 1,
        .facts = (const struct eg_unit_fact* const[]){ EG_TEST_FACT(EG_FACT_NUMBER, "host_scratch_bytes", .number = 0) }),
    .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_frame_negative = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_frame_negative", .digest = DIGEST(0x61), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, .entry = "axpb_host", HOST_FACTS(-1, 0)), .body = &body,
    .launch = &launch };
static const struct eg_unit_meta unit_axpb_frame_huge = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_frame_huge", .digest = DIGEST(0x62), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    EG_TEST_ONE_TARGET(EG_TARGET_KEY_HOST, .entry = "axpb_host", HOST_FACTS((8 << 20) - (64 << 10) + 1, 0)), .body = &body,
    .launch = &launch };
static const struct eg_unit_meta unit_axpb_scratch_unexported = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_scratch_unexported", .digest = DIGEST(0x5C), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "axpb_bare_host"), .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_axpb_host_size = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "axpb_host_size", .digest = DIGEST(0xFE), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .address_bytes = EG_TEST_ADDRESS_BYTES, .n_targets = 1,
    .targets = (const struct eg_unit_target* const[]){ &(const struct eg_unit_target){ .struct_size = sizeof(struct eg_unit_target) - 8u,
        .key = EG_TARGET_KEY_HOST, .entry = "axpb_host" } },
    .body = &body, .launch = &launch };

static const struct eg_unit_meta unit_wait = {
    .struct_size = sizeof(struct eg_unit_meta),
    .name = "wait",
    .digest = DIGEST(0xB2),
    .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    HOST_TARGET(.entry = "wait_host"),
    .body = &body,
    .launch = &launch,
};

SLOT_OF(slot_cell, EG_ROLE_LOOKUP, EG_DTYPE_INT64, "cell");
static const struct eg_unit_slot* const tick_slots[] = { &slot_cell };
static const struct eg_unit_body tick_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 1, .slots = tick_slots };
static const struct eg_unit_meta unit_tick = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "tick", .digest = DIGEST(0xB8), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "tick_host"),
    .body = &tick_body, .launch = &launch };

static const struct eg_unit_meta unit_spans = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "spans", .digest = DIGEST(0xB9), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "spans_host"),
    .body = &tick_body, .launch = &launch };

static const struct eg_unit_ref stage_ref = {
    .struct_size = sizeof(struct eg_unit_ref), .name = "axpb", .digest = DIGEST(0xA1) };
static const struct eg_unit_stage stage0 = {
    .struct_size = sizeof(struct eg_unit_stage), .unit = &stage_ref };
static const struct eg_unit_stage* const stages[] = { &stage0 };

static const struct eg_unit_meta unit_split = {
    .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES,
    .name = "axpb_split",
    .digest = DIGEST(0xC3),
    .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64,
    .n_stages = 1,
    .stages = stages,
    .body = &body,
    .launch = &launch,
};

SLOT(slot_k, EG_ROLE_MUTABLE, "k");
SLOT(slot_limit, EG_ROLE_PLANE_IN, "limit");
SLOT_OF(slot_mask, EG_ROLE_TERMINATED, EG_DTYPE_BOOL, "mask");
SLOT_OF(slot_finished, EG_ROLE_LOOKUP, EG_TEST_ADDRESS_DTYPE, "finished");    /* a count of samples: the address width */

static const struct eg_unit_slot* const count_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished };

static const struct eg_unit_body count_body = {
    .struct_size = sizeof(struct eg_unit_body),
    .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 4,
    .slots = count_slots,
};

#define FINISH(var, steps_)                                                         \
    static const struct eg_unit_finish var = {                                      \
        .struct_size = sizeof(struct eg_unit_finish), .flags = 0, .mask_slot = 2,   \
        .counter_slot = 3, .steps_slot = -1, .steps = steps_, .steps_max = 0,       \
        .step_ops = -1, .fp64_ops_ir = -1, }
#define COUNT_UNIT(var, name_, byte, symbol_, finish_)                     \
    static const struct eg_unit_meta var = {                             \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_,       \
        .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE,              \
        .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = symbol_),           \
    .body = &count_body,       \
        .launch = &launch, .finish = &finish_ }

FINISH(finish1, 1);
FINISH(finish3, 3);
COUNT_UNIT(unit_count1, "count1", 0xD1, "count1_host", finish1);
COUNT_UNIT(unit_count3, "count3", 0xD3, "count3_host", finish3);
/* count1 whose finished counter is of the other address width's type than the unit's: a uint32 counter loads in a unit of 8-byte
 * addresses, a uint64 one is refused in a unit of 4-byte addresses */
SLOT_OF(slot_finished_other, EG_ROLE_LOOKUP, EG_TEST_OTHER_ADDRESS_DTYPE, "finished");
static const struct eg_unit_slot* const count_other_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished_other };
static const struct eg_unit_body count_other_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 4, .slots = count_other_slots };
static const struct eg_unit_meta unit_count1_counter_other = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "count1_counter_other", .digest = DIGEST(0x7D), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "count1_other_host"), .body = &count_other_body, .launch = &launch, .finish = &finish1 };
/* count1 whose mask is uint64, and one whose limit is a uint64 uniform: uint64 is neither */
SLOT_OF(slot_mask64, EG_ROLE_TERMINATED, EG_DTYPE_UINT64, "mask");
SLOT_OF(slot_limit64, EG_ROLE_UNIFORM, EG_DTYPE_UINT64, "limit");
static const struct eg_unit_slot* const mask64_slots[] = { &slot_k, &slot_limit, &slot_mask64, &slot_finished };
static const struct eg_unit_slot* const limit64_slots[] = { &slot_k, &slot_limit64, &slot_mask, &slot_finished };
static const struct eg_unit_body mask64_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 4, .slots = mask64_slots };
static const struct eg_unit_body limit64_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 4, .slots = limit64_slots };
static const struct eg_unit_meta unit_count1_mask64 = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "count1_mask64", .digest = DIGEST(0x7E), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "count1_host"), .body = &mask64_body, .launch = &launch, .finish = &finish1 };
static const struct eg_unit_meta unit_count1_limit64 = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "count1_limit64", .digest = DIGEST(0x7F), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "count1_host"), .body = &limit64_body, .launch = &launch, .finish = &finish1 };

/* The active-set variants: the map and the live count are LOOKUP slots 4 and 5. */
SLOT_OF(slot_map, EG_ROLE_LOOKUP, EG_DTYPE_INT32, "active_map");
SLOT_OF(slot_live, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, "active_count");
static const struct eg_unit_slot* const active_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished,
                                                           &slot_map, &slot_live };
static const struct eg_unit_body active_body = {
    .struct_size = sizeof(struct eg_unit_body),
    .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 6,
    .slots = active_slots,
};
static const struct eg_unit_launch launch_active = {
    .struct_size = sizeof(struct eg_unit_launch),
    .n_sample_axes = 0,
    .block = 0,
    .active_map_slot = 4,
    .active_count_slot = 5,
    .index_map_slot = -1,
    .index_count_slot = -1,
    .n_plane_axes = 0,
    .group = 1,
};
#define ACTIVE_UNIT(var, name_, byte, symbol_, finish_)                    \
    static const struct eg_unit_meta var = {                             \
        .struct_size = sizeof(struct eg_unit_meta), .name = name_,       \
        .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE,              \
        .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = symbol_),           \
    .body = &active_body,      \
        .launch = &launch_active, .finish = &finish_ }
ACTIVE_UNIT(unit_count1a, "count1a", 0xE1, "count1a_host", finish1);
ACTIVE_UNIT(unit_count3a, "count3a", 0xE3, "count3a_host", finish3);

/* steps AUTO: the int64 steps word is LOOKUP slot 4 (up to 64 steps a launch) */
SLOT_OF(slot_steps, EG_ROLE_LOOKUP, EG_TEST_INDEX_DTYPE, "steps");
static const struct eg_unit_slot* const auto_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_steps };
static const struct eg_unit_slot* const auto_active_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished,
                                                                &slot_steps, &slot_map, &slot_live };
static const struct eg_unit_body auto_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 5, .slots = auto_slots };
static const struct eg_unit_body auto_active_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 7, .slots = auto_active_slots };
static const struct eg_unit_launch launch_auto_active = {
    .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 0, .block = 0, .active_map_slot = 5,
    .active_count_slot = 6, .index_map_slot = -1, .index_count_slot = -1, .n_plane_axes = 0, .group = 1 };
static const struct eg_unit_finish finish_auto = {
    .struct_size = sizeof(struct eg_unit_finish), .flags = 0, .mask_slot = 2, .counter_slot = 3, .steps_slot = 4,
    .steps = EG_STEPS_AUTO, .steps_max = 64, .step_ops = -1, .fp64_ops_ir = -1, };
static const struct eg_unit_meta unit_countA = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "countA", .digest = DIGEST(0xF1), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "countA_host"),
    .body = &auto_body, .launch = &launch, .finish = &finish_auto };
static const struct eg_unit_meta unit_countAa = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "countAa", .digest = DIGEST(0xF2), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "countAa_host"),
    .body = &auto_active_body, .launch = &launch_auto_active, .finish = &finish_auto };

/* "vecs": rank-1 and rank-2 slots */
static const int64_t shape3[1] = { 3 };
static const int64_t shape22[2] = { 2, 2 };
#define SLOT_R(var, role_, dtype_, rank_, shape_, name_)                       \
    static const struct eg_unit_slot var = {                                   \
        .struct_size = sizeof(struct eg_unit_slot), .flags = 0, .role = role_, \
        .dtype = dtype_, .rank = rank_, .like_slot = -1, .n_gather = 0,        \
        .shape = shape_, .gather = NULL, .name = name_ }
SLOT_R(slot_v, EG_ROLE_MUTABLE, EG_DTYPE_REAL, 1, shape3, "v");
SLOT_R(slot_w, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, 1, shape3, "w");
SLOT_R(slot_mm, EG_ROLE_PLANE_IN, EG_DTYPE_REAL, 2, shape22, "mm");
SLOT_R(slot_idx, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, 0, NULL, "idx");
SLOT_R(slot_table, EG_ROLE_LOOKUP, EG_DTYPE_REAL, 0, NULL, "table");
SLOT_R(slot_nn, EG_ROLE_NSAMPLES, EG_TEST_ADDRESS_DTYPE, 0, NULL, "nn");
SLOT_R(slot_nn_other, EG_ROLE_NSAMPLES, EG_TEST_OTHER_ADDRESS_DTYPE, 0, NULL, "nn");
SLOT_R(slot_idx64, EG_ROLE_PLANE_IN, EG_DTYPE_UINT64, 0, NULL, "idx");
SLOT_R(slot_o, EG_ROLE_OUT, EG_DTYPE_REAL, 0, NULL, "o");
static const struct eg_unit_slot* const vecs_slots[] = { &slot_v, &slot_w, &slot_mm, &slot_idx, &slot_table,
                                                         &slot_nn, &slot_o, &slot_a };
static const struct eg_unit_body vecs_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 8, .slots = vecs_slots };
static const struct eg_unit_meta unit_vecs = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "vecs", .digest = DIGEST(0x71), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "vecs_host"),
    .body = &vecs_body, .launch = &launch };
/* "vecs" whose sample count's slot is of the other address width's type than the unit's, and one whose int plane is unsigned 64-bit */
static const struct eg_unit_slot* const vecs_nn_other_slots[] = { &slot_v, &slot_w, &slot_mm, &slot_idx, &slot_table,
                                                                  &slot_nn_other, &slot_o, &slot_a };
static const struct eg_unit_body vecs_nn_other_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 8, .slots = vecs_nn_other_slots };
static const struct eg_unit_meta unit_vecs_nn_other = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "vecs_nn_other", .digest = DIGEST(0x7A), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "vecs_host"),
    .body = &vecs_nn_other_body, .launch = &launch };
static const struct eg_unit_slot* const vecs_idx64_slots[] = { &slot_v, &slot_w, &slot_mm, &slot_idx64, &slot_table,
                                                               &slot_nn, &slot_o, &slot_a };
static const struct eg_unit_body vecs_idx64_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 8, .slots = vecs_idx64_slots };
static const struct eg_unit_meta unit_vecs_idx64 = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "vecs_idx64", .digest = DIGEST(0x7B), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "vecs_host"),
    .body = &vecs_idx64_body, .launch = &launch };

/* count1 with an int32 mask (plain and with the active set), and count1 carrying EG_FINISH_ENTRY_COUNTS */
SLOT_OF(slot_mask32, EG_ROLE_TERMINATED, EG_DTYPE_INT32, "mask");
static const struct eg_unit_slot* const i_slots[] = { &slot_k, &slot_limit, &slot_mask32, &slot_finished };
static const struct eg_unit_slot* const ia_slots[] = { &slot_k, &slot_limit, &slot_mask32, &slot_finished, &slot_map, &slot_live };
static const struct eg_unit_body i_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 4, .slots = i_slots };
static const struct eg_unit_body ia_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 6, .slots = ia_slots };
static const struct eg_unit_meta unit_count1i = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "count1i", .digest = DIGEST(0x81), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "count1i_host"),
    .body = &i_body, .launch = &launch, .finish = &finish1 };
static const struct eg_unit_meta unit_count1ia = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "count1ia", .digest = DIGEST(0x82), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "count1ia_host"),
    .body = &ia_body, .launch = &launch_active, .finish = &finish1 };
static const struct eg_unit_finish finish1e = {
    .struct_size = sizeof(struct eg_unit_finish), .flags = EG_FINISH_ENTRY_COUNTS, .mask_slot = 2, .counter_slot = 3,
    .steps_slot = -1, .steps = 1, .steps_max = 0, .step_ops = -1, .fp64_ops_ir = -1, };
static const struct eg_unit_meta unit_count1e = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "count1e", .digest = DIGEST(0x83), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "count1_host"),
    .body = &count_body, .launch = &launch, .finish = &finish1e };

/* an index set (slots y, x, map, count) and a prefix set (slots y, x, count) */
SLOT_OF(slot_imap, EG_ROLE_LOOKUP, EG_DTYPE_INT32, "index_map");
SLOT_OF(slot_icount, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, "index_count");
SLOT_FAULT(slot_lfault);
static const struct eg_unit_slot* const sample_slots[]
    = { &slot_y, &slot_x, &slot_imap, &slot_icount, &slot_lfault };
static const struct eg_unit_slot* const prefix_slots[] = { &slot_y, &slot_x, &slot_icount };
static const struct eg_unit_body sample_body
    = { .struct_size = sizeof(struct eg_unit_body),
          .access    = EG_ACCESS_SAMPLE_LOCAL,
          .n_slots   = 5,
          .slots     = sample_slots };
static const struct eg_unit_body prefix_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 3, .slots = prefix_slots };
static const struct eg_unit_launch launch_samples = {
    .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 0, .block = 0, .active_map_slot = -1,
    .active_count_slot = -1, .index_map_slot = 2, .index_count_slot = 3, .n_plane_axes = 0, .group = 1 };
static const struct eg_unit_launch launch_prefix = {
    .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 0, .block = 0, .active_map_slot = -1,
    .active_count_slot = -1, .index_map_slot = -1, .index_count_slot = 2, .n_plane_axes = 0, .group = 1 };
static const struct eg_unit_meta unit_samples
    = { .struct_size   = sizeof(struct eg_unit_meta),
          .name        = "samples",
          .digest      = DIGEST(0x91),
          .pattern     = EG_PATTERN_PURE,
          .precision = EG_PRECISION_FLOAT64,
          HOST_TARGET(.entry = "samples_host"),
          .body       = &sample_body,
          .launch     = &launch_samples,
          .flags      = EG_UNIT_CHECKED,
          .fault_slot = 4 };
/* the same index set built without the checks of its generated code: its map
 * read is not range-checked, so the door refuses to load it */
static const struct eg_unit_meta unit_samples_unchecked
    = { .struct_size   = sizeof(struct eg_unit_meta),
          .name        = "samples_unchecked",
          .digest      = DIGEST(0x94),
          .pattern     = EG_PATTERN_PURE,
          .precision = EG_PRECISION_FLOAT64,
          HOST_TARGET(.entry = "samples_host"),
          .body   = &sample_body,
          .launch = &launch_samples };
/* the same checked index set whose entry claims a slot the unit does not have
 */
static const struct eg_unit_meta unit_samples_stray
    = { .struct_size   = sizeof(struct eg_unit_meta),
          .name        = "samples_stray",
          .digest      = DIGEST(0x95),
          .pattern     = EG_PATTERN_PURE,
          .precision = EG_PRECISION_FLOAT64,
          HOST_TARGET(.entry = "samples_stray_host"),
          .body       = &sample_body,
          .launch     = &launch_samples,
          .flags      = EG_UNIT_CHECKED,
          .fault_slot = 4 };
static const struct eg_unit_meta unit_prefix = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "prefix", .digest = DIGEST(0x92), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "prefix_host"),
    .body = &prefix_body, .launch = &launch_prefix };

/* a unit that holds uniforms of every wire type (a float64 unit: int32, uint32,
 * int64, real, bool), and a float32 unit holding a real */
static const int64_t unif_out_shape[] = { 5 }, unif1_out_shape[] = { 1 };
#define UNIF_OUT(var, shape_)                                                  \
    static const struct eg_unit_slot var                                       \
        = { .struct_size = sizeof(struct eg_unit_slot),                        \
              .flags     = EG_SLOT_SHARED,                                     \
              .role      = EG_ROLE_LOOKUP,                                     \
              .dtype     = EG_DTYPE_INT64,                                     \
              .rank      = 1,                                                  \
              .like_slot = -1,                                                 \
              .shape     = shape_,                                             \
              .name      = "held" }
UNIF_OUT(slot_uout5, unif_out_shape);
UNIF_OUT(slot_uout1, unif1_out_shape);
SLOT_OF(slot_ui32, EG_ROLE_UNIFORM, EG_DTYPE_INT32, "i32");
SLOT_OF(slot_uu32, EG_ROLE_UNIFORM, EG_DTYPE_UINT32, "u32");
SLOT_OF(slot_ui64, EG_ROLE_UNIFORM, EG_DTYPE_INT64, "i64");
SLOT_OF(slot_ur, EG_ROLE_UNIFORM, EG_DTYPE_REAL, "r");
SLOT_OF(slot_ub, EG_ROLE_UNIFORM, EG_DTYPE_BOOL, "b");
static const struct eg_unit_slot* const unif_slots[]
    = { &slot_uout5, &slot_ui32, &slot_uu32, &slot_ui64, &slot_ur, &slot_ub };
static const struct eg_unit_slot* const unif1_slots[]
    = { &slot_uout1, &slot_ur };
static const struct eg_unit_body unif_body
    = { .struct_size = sizeof(struct eg_unit_body),
          .access    = EG_ACCESS_SAMPLE_LOCAL,
          .n_slots   = 6,
          .slots     = unif_slots };
static const struct eg_unit_body unif1_body
    = { .struct_size = sizeof(struct eg_unit_body),
          .access    = EG_ACCESS_SAMPLE_LOCAL,
          .n_slots   = 2,
          .slots     = unif1_slots };
static const struct eg_unit_meta unit_unif
    = { .struct_size   = sizeof(struct eg_unit_meta),
          .name        = "unif",
          .digest      = DIGEST(0xFA),
          .pattern     = EG_PATTERN_PURE,
          .precision = EG_PRECISION_FLOAT64,
          HOST_TARGET(.entry = "unif_host"),
          .body   = &unif_body,
          .launch = &launch };
static const struct eg_unit_meta unit_unif32
    = { .struct_size   = sizeof(struct eg_unit_meta),
          .name        = "unif32",
          .digest      = DIGEST(0xFB),
          .pattern     = EG_PATTERN_PURE,
          .precision = EG_PRECISION_FLOAT32,
          HOST_TARGET(.entry = "unif32_host"),
          .body   = &unif1_body,
          .launch = &launch };

/* an index set with a 64-bit map (slots out, map, count): its samples may pass 2^31 - 1 */
SLOT_OF(slot_imap64, EG_ROLE_LOOKUP, EG_DTYPE_INT64, "index_map");
SLOT_OF(slot_lout, EG_ROLE_LOOKUP, EG_DTYPE_REAL, "out");    /* one result per map entry, not per sample: a dense plane would not fit the samples */
static const struct eg_unit_slot* const sample64_slots[]
    = { &slot_lout, &slot_imap64, &slot_icount, &slot_lfault };
static const struct eg_unit_body sample64_body
    = { .struct_size = sizeof(struct eg_unit_body),
          .access    = EG_ACCESS_SAMPLE_LOCAL,
          .n_slots   = 4,
          .slots     = sample64_slots };
static const struct eg_unit_launch launch_samples64 = {
    .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 0, .block = 0, .active_map_slot = -1,
    .active_count_slot = -1, .index_map_slot = 1, .index_count_slot = 2, .n_plane_axes = 0, .group = 1 };
static const struct eg_unit_meta unit_samples64
    = { .struct_size   = sizeof(struct eg_unit_meta),
          .name        = "samples64",
          .digest      = DIGEST(0x93),
          .pattern     = EG_PATTERN_PURE,
          .precision = EG_PRECISION_FLOAT64,
          HOST_TARGET(.entry = "samples64_host"),
          .body       = &sample64_body,
          .launch     = &launch_samples64,
          .flags      = EG_UNIT_CHECKED,
          .fault_slot = 3 };

/* count1 over groups of 5 lanes with an active set (map and count: LOOKUP slots 4 and 5) */
static const struct eg_unit_launch launch_group = {
    .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 0, .block = 0, .active_map_slot = 4,
    .active_count_slot = 5, .index_map_slot = -1, .index_count_slot = -1, .n_plane_axes = 0, .group = GROUP };
static const struct eg_unit_meta unit_count1g = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "count1g", .digest = DIGEST(0x84), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "count1g_host"),
    .body = &active_body, .launch = &launch_group, .finish = &finish1 };

/* wide roles: slots wo (kept PLANE_OUT), wi (WIDE_IN), y (MUTABLE) */
SLOT(slot_wo, EG_ROLE_PLANE_OUT, "wo");
SLOT(slot_wi, EG_ROLE_WIDE_IN, "wi");
static const struct eg_unit_slot* const wide_slots[] = { &slot_wo, &slot_wi, &slot_y };
static const struct eg_unit_body wide_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 3, .slots = wide_slots };
static const struct eg_unit_meta unit_widemul = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "widemul", .digest = DIGEST(0x72), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "widemul_host"),
    .body = &wide_body, .launch = &launch };

static const struct eg_unit_slot* const widesum_slots[] = { &slot_y, &slot_wi };
static const struct eg_unit_body widesum_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .slots = widesum_slots };
static const struct eg_unit_meta unit_widesum = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "widesum", .digest = DIGEST(0xBB), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "widesum_host"),
    .body = &widesum_body, .launch = &launch };

/* gather: y (MUTABLE) and a GATHER 2x2 MAT_IN over a two-axis launch (runtime a, static b = 4) */
static const uint8_t keep_b[2] = { 0, 1 }, keep_a[2] = { 1, 0 };
static const int64_t gath_shape[2] = { 2, 2 }, gath_extents[2] = { -1, 4 };
#define GATH_SLOT(var, flags_, n_, pattern_)                                                                 \
    static const struct eg_unit_slot var = {                                                                 \
        .struct_size = sizeof(struct eg_unit_slot), .flags = flags_, .role = EG_ROLE_PLANE_IN,                 \
        .dtype = EG_DTYPE_REAL, .rank = 2, .like_slot = -1, .n_gather = n_, .shape = gath_shape,            \
        .gather = pattern_, .name = "M" }
GATH_SLOT(slot_gb, EG_SLOT_GATHER, 2, keep_b);
GATH_SLOT(slot_ga, EG_SLOT_GATHER, 2, keep_a);
GATH_SLOT(slot_gn, EG_SLOT_GATHER, 0, NULL);
static const struct eg_unit_slot* const gb_slots[] = { &slot_y, &slot_gb };
static const struct eg_unit_slot* const ga_slots[] = { &slot_y, &slot_ga };
static const struct eg_unit_slot* const gn_slots[] = { &slot_y, &slot_gn };
#define GATH_BODY(var, slots_) static const struct eg_unit_body var = { .struct_size = sizeof(struct eg_unit_body), \
    .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .slots = slots_ }
GATH_BODY(gb_body, gb_slots);
GATH_BODY(ga_body, ga_slots);
GATH_BODY(gn_body, gn_slots);
static const struct eg_unit_launch launch_two_axes = {
    .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 2, .block = 0, .active_map_slot = -1,
    .active_count_slot = -1, .index_map_slot = -1, .index_count_slot = -1, .n_plane_axes = 0, .group = 1,
    .sample_extents = gath_extents };
#define GATH_UNIT(var, name_, byte, body_) static const struct eg_unit_meta var = {                            \
    .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE, \
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "gath_host"),         \
    .body = &body_, .launch = &launch_two_axes }
GATH_UNIT(unit_gathb, "gathb", 0x61, gb_body);
GATH_UNIT(unit_gatha, "gatha", 0x62, ga_body);
GATH_UNIT(unit_gathn, "gathn", 0x63, gn_body);
/* both sample axes kept: static extents 3 and 6, so 18 columns */
static const uint8_t keep_both[2] = { 1, 1 };
static const int64_t gath_extents_18[2] = { 3, 6 };
GATH_SLOT(slot_g18, EG_SLOT_GATHER, 2, keep_both);
static const struct eg_unit_slot* const g18_slots[] = { &slot_y, &slot_g18 };
GATH_BODY(g18_body, g18_slots);
static const struct eg_unit_launch launch_18 = {
    .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 2, .block = 0, .active_map_slot = -1,
    .active_count_slot = -1, .index_map_slot = -1, .index_count_slot = -1, .n_plane_axes = 0, .group = 1,
    .sample_extents = gath_extents_18 };
static const struct eg_unit_meta unit_gath18 = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "gath18", .digest = DIGEST(0xEA), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "gath_host"),
    .body = &g18_body, .launch = &launch_18 };
/* a broadcast vector read flat over both kept sample axes (a LOOKUP): 3 x 6 = 18 values; and a GATHER LOOKUP that also
   claims to be SHARED, which contradicts itself */
#define GATH_LOOKUP(var, flags_) static const struct eg_unit_slot var = {                                        \
    .struct_size = sizeof(struct eg_unit_slot), .flags = flags_, .role = EG_ROLE_LOOKUP, .dtype = EG_DTYPE_REAL, \
    .rank = 0, .like_slot = -1, .n_gather = 2, .gather = keep_both, .name = "x" }
GATH_LOOKUP(slot_gl, EG_SLOT_GATHER);
GATH_LOOKUP(slot_gls, EG_SLOT_GATHER | EG_SLOT_SHARED);
static const struct eg_unit_slot* const gl_slots[] = { &slot_y, &slot_gl };
static const struct eg_unit_slot* const gls_slots[] = { &slot_y, &slot_gls };
GATH_BODY(gl_body, gl_slots);
GATH_BODY(gls_body, gls_slots);
static const struct eg_unit_meta unit_gathl = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "gathl", .digest = DIGEST(0xEB), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "gath_host"),
    .body = &gl_body, .launch = &launch_18 };
static const struct eg_unit_meta unit_gathls = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "gathls", .digest = DIGEST(0xEC), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "gath_host"),
    .body = &gls_body, .launch = &launch_18 };

/* a thread box and a shared parameter */
static const struct eg_unit_box box_4_3 = { .struct_size = sizeof(struct eg_unit_box), .axis = 0, .t = 4, .stride = 3 };
static const struct eg_unit_box box_bad = { .struct_size = sizeof(struct eg_unit_box), .axis = 0, .t = 1, .stride = 3 };
static const struct eg_unit_slot* const xy_slots[] = { &slot_y, &slot_x };
static const struct eg_unit_body xy_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .slots = xy_slots };
static const struct eg_unit_launch launch_plain = { .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 0, .block = 0,
    .active_map_slot = -1, .active_count_slot = -1, .index_map_slot = -1, .index_count_slot = -1, .n_plane_axes = 0, .group = 1 };
#define BOX_UNIT(var, name_, byte, box_) static const struct eg_unit_meta var = {                            \
    .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE, \
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "boxed_host", .box = box_),                       \
    .body = &xy_body, .launch = &launch_plain }
BOX_UNIT(unit_boxed, "boxed", 0x64, &box_4_3);
BOX_UNIT(unit_boxbad, "boxbad", 0x65, &box_bad);
static const struct eg_unit_slot slot_shared = {
    .struct_size = sizeof(struct eg_unit_slot), .flags = EG_SLOT_SHARED, .role = EG_ROLE_LOOKUP, .dtype = EG_DTYPE_REAL,
    .rank = 2, .like_slot = -1, .n_gather = 0, .shape = gath_shape, .gather = NULL, .name = "A" };
static const struct eg_unit_slot* const shr_slots[] = { &slot_y, &slot_x, &slot_shared };
static const struct eg_unit_body shr_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 3, .slots = shr_slots };
static const struct eg_unit_meta unit_shr = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "shr", .digest = DIGEST(0x66), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "shr_host"),
    .body = &shr_body, .launch = &launch };

/* cells and companions: zeroed PLANE_OUT slots, cell rows of 4 samples, a keyed accumulate over a sample-axis plane axis */
ZSLOT_OF(slot_tot, EG_DTYPE_REAL, "tot");
ZSLOT_OF(slot_tot_c, EG_DTYPE_REAL, "tot_comp");
ZSLOT_OF(slot_mx, EG_DTYPE_REAL, "mx");
SLOT_OF(slot_icount_ps, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, "index_count");
ZSLOT_OF(slot_acc, EG_DTYPE_REAL, "acc");
ZSLOT_OF(slot_acc_c, EG_DTYPE_REAL, "acc_c");
static const int32_t cell_tot_slots[] = { 0 }, cell_mx_slots[] = { 1 };
static const struct eg_unit_cell cell_tot = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_MIN, .internal = 0,
                                              .columns = 1, .slots = cell_tot_slots, .name = "tot" };
static const struct eg_unit_cell cell_sum = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_SUM, .internal = 0,
                                              .columns = 1, .slots = cell_tot_slots, .name = "tot" };
static const struct eg_unit_cell cell_mx = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_MAX, .internal = 0,
                                             .columns = 1, .slots = cell_mx_slots, .name = "mx" };
static const struct eg_unit_cell* const cell_list[] = { &cell_tot, &cell_mx };
static const struct eg_unit_cell* const cell_sum_list[] = { &cell_sum };
static const struct eg_unit_slot* const cells_slots[] = { &slot_tot, &slot_mx, &slot_x };
static const struct eg_unit_slot* const cellsum_slots[] = { &slot_tot, &slot_tot_c, &slot_mx, &slot_x };
static const struct eg_unit_body cells_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 3, .n_cells = 2, .cell_row = 4, .slots = cells_slots, .cells = cell_list };
static const struct eg_unit_body cellsum_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 4, .n_cells = 1, .cell_row = 4, .slots = cellsum_slots, .cells = cell_sum_list };
static const struct eg_unit_meta unit_cells = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "cells", .digest = DIGEST(0x67), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "cells_host"),
    .body = &cells_body, .launch = &launch };
/* a minimum and its position over rows of 4 samples: the value cell and the position cell fold the same pairs */
ZSLOT_OF(slot_lo, EG_DTYPE_REAL, "lo");
ZSLOT_OF(slot_at, EG_DTYPE_REAL, "at");
ZSLOT_OF(slot_lo_c, EG_DTYPE_REAL, "lo_comp");
ZSLOT_OF(slot_at_c, EG_DTYPE_REAL, "at_comp");
static const int32_t cellpos_lo_slots[] = { 0 }, cellpos_at_slots[] = { 1 }, cellpos_lo_comp[] = { 3 }, cellpos_at_comp[] = { 4 };
static const struct eg_unit_cell cell_lo = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_MIN, .columns = 1,
                                             .slots = cellpos_lo_slots, .name = "lo", .comp_slots = cellpos_lo_comp };
static const struct eg_unit_cell cell_at = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_MIN, .columns = 1,
                                             .slots = cellpos_at_slots, .name = "at", .comp_slots = cellpos_at_comp, .position = 1 };
static const struct eg_unit_cell* const cellpos_list[] = { &cell_lo, &cell_at };
static const struct eg_unit_slot* const cellpos_slots[] = { &slot_lo, &slot_at, &slot_x, &slot_lo_c, &slot_at_c };
static const struct eg_unit_body cellpos_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 5, .n_cells = 2, .cell_row = 4, .slots = cellpos_slots, .cells = cellpos_list };
static const struct eg_unit_meta unit_cellpos = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "cellpos", .digest = DIGEST(0xF1), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "cellpos_host"),
    .body = &cellpos_body, .launch = &launch };
static const struct eg_unit_meta unit_cellsum = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "cellsum", .digest = DIGEST(0x6a), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "cells_host"),
    .body = &cellsum_body, .launch = &launch };
static const int32_t cell_prefix_comp[] = { 1 };
static const struct eg_unit_cell cell_prefix_sum = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_SUM, .internal = 0,
                                                     .columns = 1, .slots = cell_tot_slots, .name = "tot", .comp_slots = cell_prefix_comp };
static const struct eg_unit_cell* const cell_prefix_list[] = { &cell_prefix_sum };
static const struct eg_unit_slot* const prefixsum_slots[] = { &slot_tot, &slot_tot_c, &slot_x, &slot_icount_ps };
static const struct eg_unit_body prefixsum_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 4, .n_cells = 1, .cell_row = 4, .slots = prefixsum_slots, .cells = cell_prefix_list };
static const struct eg_unit_launch launch_prefixsum = {
    .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 0, .block = 0, .active_map_slot = -1,
    .active_count_slot = -1, .index_map_slot = -1, .index_count_slot = 3, .n_plane_axes = 0, .group = 1 };
static const struct eg_unit_meta unit_prefixsum = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "prefixsum", .digest = DIGEST(0xBC), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "prefixsum_host"),
    .body = &prefixsum_body, .launch = &launch_prefixsum };
static const struct eg_unit_companion comp_acc = { .struct_size = sizeof(struct eg_unit_companion), .slot = 1, .target_slot = 0 };
static const struct eg_unit_companion comp_none = { .struct_size = sizeof(struct eg_unit_companion), .slot = 1, .target_slot = 0 };
static const struct eg_unit_companion* const comp_list[] = { &comp_acc };
static const struct eg_unit_companion* const comp_none_list[] = { &comp_none };
static const struct eg_unit_slot* const keyed_slots[] = { &slot_acc, &slot_acc_c, &slot_x };
#define KEYED_BODY(var, list_) static const struct eg_unit_body var = { .struct_size = sizeof(struct eg_unit_body),   \
    .access = EG_ACCESS_CROSS_SAMPLE_WRITE, .n_slots = 3, .n_companions = 1, .slots = keyed_slots, .companions = list_ }
KEYED_BODY(keyed_body, comp_list);
KEYED_BODY(keyedbad_body, comp_none_list);
static const char* const key_sample_labels[] = { "key", NULL };
static const int64_t key_sample_extents[] = { -1, 4 };
static const char* const key_axis_labels[] = { "key" };
static const int64_t key_axis_extents[] = { -1 };
static const struct eg_unit_plane_axes key_axes = { .struct_size = sizeof(struct eg_unit_plane_axes), .slot = 0, .n_axes = 1,
                                                    .labels = key_axis_labels, .extents = key_axis_extents };
static const struct eg_unit_plane_axes* const key_axes_list[] = { &key_axes };
static const struct eg_unit_launch launch_keyed = {
    .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 2, .block = 0, .active_map_slot = -1, .active_count_slot = -1,
    .index_map_slot = -1, .index_count_slot = -1, .n_plane_axes = 1, .group = 1, .sample_labels = key_sample_labels,
    .sample_extents = key_sample_extents, .plane_axes = key_axes_list };
#define KEYED_UNIT(var, name_, byte, body_, fold_) static const struct eg_unit_meta var = {                         \
    .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE,    \
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "keyed_host", .n_folds = 1, .folds = (const char* const[]){ fold_ }),   \
    .body = &body_, .launch = &launch_keyed }
KEYED_UNIT(unit_keyed, "keyed", 0x68, keyed_body, "keyed__fold_acc_host");
KEYED_UNIT(unit_keyedbad, "keyedbad", 0x69, keyedbad_body, NULL);

/* ---- SEGMENTED group units ---- */
SLOT_OF(slot_sg_offsets, EG_ROLE_LOOKUP, EG_DTYPE_INT64, "sg_offsets");
SLOT_OF(slot_sg_class, EG_ROLE_MUTABLE, EG_TEST_INDEX_DTYPE, "sg_class");
SLOT_OF(slot_dg_offsets, EG_ROLE_LOOKUP, EG_DTYPE_INT64, "dg_offsets");
SLOT_OF(slot_dg_class, EG_ROLE_MUTABLE, EG_TEST_INDEX_DTYPE, "dg_class");
SLOT_OF(slot_dg_stale, EG_ROLE_MUTABLE, EG_DTYPE_BOOL, "dg_stale");
SLOT(slot_pos, EG_ROLE_MUTABLE, "pos");
static const struct eg_unit_slot* const sg_k_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_sg_offsets };
static const struct eg_unit_slot* const sg_cls_slots[] = { &slot_limit, &slot_sg_class };
static const struct eg_unit_slot* const dg_k_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_dg_offsets,
                                                         &slot_dg_class, &slot_dg_stale, &slot_pos };
static const struct eg_unit_slot* const dg_sweep_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_map, &slot_live };

#define SEG_REF(var, name_, byte) static const struct eg_unit_ref var = { .struct_size = sizeof(struct eg_unit_ref), .name = name_, .digest = DIGEST(byte) }
SEG_REF(ref_sg_cls, "sg__cls", 0xE1);
SEG_REF(ref_sg_k0, "sg__k0", 0xE2);
SEG_REF(ref_sg_k1, "sg__k1", 0xE3);
SEG_REF(ref_dg_k0, "dg__k0", 0xE5);
SEG_REF(ref_dg_k1, "dg__k1", 0xE6);
SEG_REF(ref_dg_sweep, "dg__sweep", 0xE7);
static const struct eg_unit_ref* const sg_branches[] = { &ref_sg_k0, &ref_sg_k1 };
static const struct eg_unit_ref* const dg_branches[] = { &ref_dg_k0, &ref_dg_k1 };

/* "dgs": the dynamic group again, its sweep a unit that is one stage of itself over a scratch plane of its own ("scr", slot 6). */
SEG_REF(ref_dgs_k0, "dgs__k0", 0x77);
SEG_REF(ref_dgs_k1, "dgs__k1", 0x78);
SEG_REF(ref_dgs_sweep, "dgs__sweep", 0x79);
static const struct eg_unit_ref* const dgs_branches[] = { &ref_dgs_k0, &ref_dgs_k1 };

#define DISPATCH(var, strategy_, class_, stale_, offsets_, classify_, name_, branches_, sweep_)                     \
    static const struct eg_unit_dispatch var = { .struct_size = sizeof(struct eg_unit_dispatch), .strategy = strategy_, \
        .mix_slot = -1, .class_slot = class_, .stale_slot = stale_, .offsets_slot = offsets_, .classify = classify_,   \
        .name = name_, .k = 2, .branches = branches_, .sweep = sweep_ }
DISPATCH(disp_sg_cls, EG_DISPATCH_SEGMENTED, 1, -1, -1, NULL, "sg", NULL, NULL);
DISPATCH(disp_sg_branch, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_sg_cls, "sg", sg_branches, NULL);
DISPATCH(disp_dg_branch, EG_DISPATCH_SEGMENTED, 5, 6, 4, NULL, "dg", dg_branches, &ref_dg_sweep);
DISPATCH(disp_dg_sweep, EG_DISPATCH_SWITCH, -1, -1, -1, NULL, "dg", NULL, NULL);
DISPATCH(disp_dgs_branch, EG_DISPATCH_SEGMENTED, 5, 6, 4, NULL, "dgs", dgs_branches, &ref_dgs_sweep);
DISPATCH(disp_dgs_sweep, EG_DISPATCH_SWITCH, -1, -1, -1, NULL, "dgs", NULL, NULL);
static const struct eg_unit_dispatch* const sg_cls_list[] = { &disp_sg_cls };
static const struct eg_unit_dispatch* const sg_branch_list[] = { &disp_sg_branch };
static const struct eg_unit_dispatch* const dg_branch_list[] = { &disp_dg_branch };
static const struct eg_unit_dispatch* const dg_sweep_list[] = { &disp_dg_sweep };
static const struct eg_unit_dispatch* const dgs_branch_list[] = { &disp_dgs_branch };
static const struct eg_unit_dispatch* const dgs_sweep_list[] = { &disp_dgs_sweep };

#define SEG_BODY(var, slots_, n_, list_) static const struct eg_unit_body var = { .struct_size = sizeof(struct eg_unit_body), \
    .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = n_, .slots = slots_, .n_dispatches = 1, .dispatches = list_ }
SEG_BODY(sg_cls_body, sg_cls_slots, 2, sg_cls_list);
SEG_BODY(sg_branch_body, sg_k_slots, 5, sg_branch_list);
SEG_BODY(dg_branch_body, dg_k_slots, 8, dg_branch_list);
SEG_BODY(dg_sweep_body, dg_sweep_slots, 6, dg_sweep_list);
SEG_BODY(dgs_branch_body, dg_k_slots, 8, dgs_branch_list);
SLOT(slot_scr, EG_ROLE_MUTABLE, "scr");
static const struct eg_unit_slot* const dgs_sweep_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_map, &slot_live, &slot_scr };
static const struct eg_unit_team_plane scr_plane = {
    .struct_size = sizeof(struct eg_unit_team_plane), .dtype = EG_DTYPE_REAL, .unit = EG_UNIT_SAMPLE, .layout = EG_LAYOUT_PLANE_MAJOR,
    .wide = EG_WIDE_NONE, .keyed = -1, .target_slot = -1, .size = 1, .name = "scr", .target_stage = -1 };
static const struct eg_unit_team_plane* const scr_planes[] = { &scr_plane };
static const struct eg_unit_stage dgs_self_stage = { .struct_size = sizeof(struct eg_unit_stage), .unit = &ref_dgs_sweep };
static const struct eg_unit_stage* const dgs_stages[] = { &dgs_self_stage };
static const struct eg_unit_body dgs_sweep_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 7,
    .slots = dgs_sweep_slots, .n_team_planes = 1, .team_planes = scr_planes, .n_dispatches = 1, .dispatches = dgs_sweep_list };
static const struct eg_unit_launch launch_sweep = {
    .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 0, .block = 0, .active_map_slot = 4, .active_count_slot = 5,
    .index_map_slot = -1, .index_count_slot = -1, .n_plane_axes = 0, .group = 1 };

#define SEG_UNIT(var, name_, byte, symbol_, body_, launch_, finish_)                                                    \
    static const struct eg_unit_meta var = { .struct_size = sizeof(struct eg_unit_meta), .name = name_,              \
        .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = symbol_),   \
    .body = &body_, .launch = &launch_, .finish = finish_ }
SEG_UNIT(unit_sg_cls, "sg__cls", 0xE1, "sg_cls_host", sg_cls_body, launch, NULL);
SEG_UNIT(unit_sg_k0, "sg__k0", 0xE2, "sg_k0_host", sg_branch_body, launch, &finish1);
SEG_UNIT(unit_sg_k1, "sg__k1", 0xE3, "sg_k1_host", sg_branch_body, launch, &finish1);
COUNT_UNIT(unit_sgf, "sgf", 0xE4, "sgf_host", finish1);
SEG_UNIT(unit_dg_k0, "dg__k0", 0xE5, "dg_k0_host", dg_branch_body, launch, &finish1);
SEG_UNIT(unit_dg_k1, "dg__k1", 0xE6, "dg_k1_host", dg_branch_body, launch, &finish1);
SEG_UNIT(unit_dg_sweep, "dg__sweep", 0xE7, "dg_sweep_host", dg_sweep_body, launch_sweep, &finish1);
COUNT_UNIT(unit_dgf, "dgf", 0xE8, "dgf_host", finish1);
SEG_UNIT(unit_dgs_k0, "dgs__k0", 0x77, "dg_k0_host", dgs_branch_body, launch, &finish1);
SEG_UNIT(unit_dgs_k1, "dgs__k1", 0x78, "dg_k1_host", dgs_branch_body, launch, &finish1);
static const struct eg_unit_meta unit_dgs_sweep = { .struct_size = sizeof(struct eg_unit_meta), .name = "dgs__sweep", .digest = DIGEST(0x79),
    .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "dgs_sweep_host"),
    .n_stages = 1, .stages = dgs_stages, .body = &dgs_sweep_body, .launch = &launch_sweep, .finish = &finish1 };

/* "sgr", "sgm" and "sgv": static groups over two masks (two_mask_branch); each branch of "sgm" marks the second, skip, and no other unit marks one. */
SLOT_OF(slot_skip, EG_ROLE_TERMINATED, EG_DTYPE_BOOL, "skip");
static const struct eg_unit_slot* const two_mask_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_skip, &slot_sg_offsets, &slot_finished };
static const struct eg_unit_finish finish_skip = { .struct_size = sizeof(struct eg_unit_finish), .mask_slot = 3, .counter_slot = 5,
    .steps_slot = -1, .steps = 1, .step_ops = -1, .fp64_ops_ir = -1 };
#define TWO_MASK_GROUP(tag, byte, n_slots_, finish_)                                                                \
    SEG_REF(ref_##tag##_k0, #tag "__k0", byte);                                                                     \
    SEG_REF(ref_##tag##_k1, #tag "__k1", byte + 1);                                                                 \
    static const struct eg_unit_ref* const tag##_branches[] = { &ref_##tag##_k0, &ref_##tag##_k1 };                 \
    DISPATCH(disp_##tag, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_sg_cls, "sg", tag##_branches, NULL);                \
    static const struct eg_unit_dispatch* const tag##_list[] = { &disp_##tag };                                     \
    SEG_BODY(tag##_body, two_mask_slots, n_slots_, tag##_list);                                                     \
    SEG_UNIT(unit_##tag##_k0, #tag "__k0", byte, #tag "_k0_host", tag##_body, launch, finish_);                     \
    SEG_UNIT(unit_##tag##_k1, #tag "__k1", byte + 1, #tag "_k1_host", tag##_body, launch, finish_)
TWO_MASK_GROUP(sgr, 0x31, 5, NULL);
TWO_MASK_GROUP(sgm, 0x33, 6, &finish_skip);
TWO_MASK_GROUP(sgv, 0x35, 5, NULL);

/* "sgx": a static group whose branches finish different masks at one slot
 * index: "sgx__k0" finishes mask, "sgx__k1" (mask and skip swapped) skip. Its
 * load is refused. */
static const struct eg_unit_slot* const swapped_mask_slots[] = { &slot_k,
    &slot_limit, &slot_skip, &slot_mask, &slot_sg_offsets, &slot_finished };
static const struct eg_unit_finish finish_at_two
    = { .struct_size    = sizeof(struct eg_unit_finish),
          .mask_slot    = 2,
          .counter_slot = 5,
          .steps_slot   = -1,
          .steps        = 1,
          .step_ops     = -1,
          .fp64_ops_ir  = -1 };
SEG_REF(ref_sgx_k0, "sgx__k0", 0x3D);
SEG_REF(ref_sgx_k1, "sgx__k1", 0x3E);
static const struct eg_unit_ref* const sgx_branches[]
    = { &ref_sgx_k0, &ref_sgx_k1 };
DISPATCH(disp_sgx, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_sg_cls, "sg",
    sgx_branches, NULL);
static const struct eg_unit_dispatch* const sgx_list[] = { &disp_sgx };
SEG_BODY(sgx_k0_body, two_mask_slots, 6, sgx_list);
SEG_BODY(sgx_k1_body, swapped_mask_slots, 6, sgx_list);
SEG_UNIT(unit_sgx_k0, "sgx__k0", 0x3D, "sgm_k0_host", sgx_k0_body, launch,
    &finish_at_two);
SEG_UNIT(unit_sgx_k1, "sgx__k1", 0x3E, "sgm_k1_host", sgx_k1_body, launch,
    &finish_at_two);

/* Units without stages that hold the per-sample scratch plane "hd0" (two reals
 * a sample) in their slot of that name: "whs" (k, hd0), "whsr" (k, limit, mask,
 * finished, hd0, finishing), the group "sgw" (as "sg", its branches with hd0);
 * then the planes such a unit may not hold: ONCE units ("whonce"), a promised
 * fill ("whfill"), and a plane no slot is named for ("whnone"); "whbig" is
 * "whs" with a slice of 2^20 reals, more than a host holds at 2^20 samples. */
SLOT(slot_hd0, EG_ROLE_LOOKUP, "hd0");
#define SCRATCH_PLANE(var, unit_, fill_promised_, fill_, name_)                \
    static const struct eg_unit_team_plane var                                 \
        = { .struct_size     = sizeof(struct eg_unit_team_plane),              \
              .dtype         = EG_DTYPE_REAL,                                  \
              .unit          = unit_,                                          \
              .layout        = EG_LAYOUT_FLAT,                                 \
              .wide          = EG_WIDE_NONE,                                   \
              .keyed         = -1,                                             \
              .target_slot   = -1,                                             \
              .size          = 2,                                              \
              .name          = name_,                                          \
              .target_stage  = -1,                                             \
              .fill_promised = fill_promised_,                                 \
              .fill          = fill_ }
SCRATCH_PLANE(plane_hd0, EG_UNIT_SAMPLE, 0, 0, "hd0");
SCRATCH_PLANE(plane_hd0_once, EG_UNIT_ONCE, 0, 0, "hd0");
SCRATCH_PLANE(plane_hd0_fill, EG_UNIT_SAMPLE, 1, 0, "hd0");
SCRATCH_PLANE(plane_hd1, EG_UNIT_SAMPLE, 0, 0, "hd1");
static const struct eg_unit_team_plane plane_hd0_big
    = { .struct_size    = sizeof(struct eg_unit_team_plane),
          .dtype        = EG_DTYPE_REAL,
          .unit         = EG_UNIT_SAMPLE,
          .layout       = EG_LAYOUT_FLAT,
          .wide         = EG_WIDE_NONE,
          .keyed        = -1,
          .target_slot  = -1,
          .size         = 1 << 20,
          .name         = "hd0",
          .target_stage = -1 }; /* "whbig": 8 MiB a sample */
static const struct eg_unit_team_plane* const hd0_big_planes[]
    = { &plane_hd0_big };
static const struct eg_unit_team_plane* const hd0_planes[] = { &plane_hd0 };
static const struct eg_unit_team_plane* const hd0_once_planes[]
    = { &plane_hd0_once };
static const struct eg_unit_team_plane* const hd0_fill_planes[]
    = { &plane_hd0_fill };
static const struct eg_unit_team_plane* const hd1_planes[] = { &plane_hd1 };
static const struct eg_unit_slot* const whs_slots[] = { &slot_k, &slot_hd0 };
static const struct eg_unit_slot* const whsr_slots[]
    = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_hd0 };
static const struct eg_unit_slot* const sgw_slots[] = { &slot_k, &slot_limit,
    &slot_mask, &slot_finished, &slot_sg_offsets, &slot_hd0 };
#define WHOLE_BODY(var, slots_, n_, planes_, dispatches_)                      \
    static const struct eg_unit_body var                                       \
        = { .struct_size     = sizeof(struct eg_unit_body),                    \
              .access        = EG_ACCESS_SAMPLE_LOCAL,                         \
              .n_slots       = n_,                                             \
              .slots         = slots_,                                         \
              .n_team_planes = 1,                                              \
              .team_planes   = planes_,                                        \
              .n_dispatches  = (dispatches_) == NULL ? 0 : 1,                  \
              .dispatches    = dispatches_ }
WHOLE_BODY(whs_body, whs_slots, 2, hd0_planes, NULL);
WHOLE_BODY(whonce_body, whs_slots, 2, hd0_once_planes, NULL);
WHOLE_BODY(whfill_body, whs_slots, 2, hd0_fill_planes, NULL);
WHOLE_BODY(whnone_body, whs_slots, 2, hd1_planes, NULL);
WHOLE_BODY(whsr_body, whsr_slots, 5, hd0_planes, NULL);
WHOLE_BODY(whbig_body, whs_slots, 2, hd0_big_planes, NULL);
SEG_REF(ref_sgw_k0, "sgw__k0", 0x2A);
SEG_REF(ref_sgw_k1, "sgw__k1", 0x2B);
static const struct eg_unit_ref* const sgw_branches[]
    = { &ref_sgw_k0, &ref_sgw_k1 };
DISPATCH(disp_sgw, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_sg_cls, "sg",
    sgw_branches, NULL);
static const struct eg_unit_dispatch* const sgw_list[] = { &disp_sgw };
WHOLE_BODY(sgw_body, sgw_slots, 6, hd0_planes, sgw_list);
#define WHOLE_UNIT(var, name_, byte, symbol_, body_, finish_)                  \
    static const struct eg_unit_meta var                                       \
        = { .struct_size = sizeof(struct eg_unit_meta),                        \
              .name      = name_,                                              \
              .digest    = DIGEST(byte),                                       \
              .pattern   = EG_PATTERN_PURE,                                    \
              .precision = EG_PRECISION_FLOAT64,                               \
              HOST_TARGET(.entry = symbol_),                                   \
              .body   = &body_,                                                \
              .launch = &launch,                                               \
              .finish = finish_ }
WHOLE_UNIT(unit_whs, "whs", 0x3A, "whs_host", whs_body, NULL);
WHOLE_UNIT(unit_whsr, "whsr", 0x3B, "whsr_host", whsr_body, &finish1);
WHOLE_UNIT(unit_whonce, "whonce", 0x3C, "whs_host", whonce_body, NULL);
WHOLE_UNIT(unit_whfill, "whfill", 0x3F, "whs_host", whfill_body, NULL);
WHOLE_UNIT(unit_whnone, "whnone", 0x2C, "whs_host", whnone_body, NULL);
WHOLE_UNIT(unit_whbig, "whbig", 0x2D, "whs_host", whbig_body, NULL);
/* "whb", "whi": a BOOL and an INT64 plane; "whv": the plane of "whs" in a
 * vector slot of its two components, and "whvbad" in one of three; "whbi": a
 * BOOL and an INT64 plane of 2^20 elements a sample, for the fit sentence. */
#define TYPED_PLANE(var, dtype_, size_, name_)                                 \
    static const struct eg_unit_team_plane var                                 \
        = { .struct_size    = sizeof(struct eg_unit_team_plane),               \
              .dtype        = dtype_,                                          \
              .unit         = EG_UNIT_SAMPLE,                                  \
              .layout       = EG_LAYOUT_FLAT,                                  \
              .wide         = EG_WIDE_NONE,                                    \
              .keyed        = -1,                                              \
              .target_slot  = -1,                                              \
              .size         = size_,                                           \
              .name         = name_,                                           \
              .target_stage = -1 }
TYPED_PLANE(plane_hb, EG_DTYPE_BOOL, 3, "hb");
TYPED_PLANE(plane_hi, EG_DTYPE_INT64, 2, "hi");
TYPED_PLANE(plane_hb_big, EG_DTYPE_BOOL, 1 << 20, "hb");
TYPED_PLANE(plane_hi_big, EG_DTYPE_INT64, 1 << 20, "hi");
SLOT_OF(slot_hb, EG_ROLE_LOOKUP, EG_DTYPE_BOOL, "hb");
SLOT_OF(slot_hi, EG_ROLE_LOOKUP, EG_DTYPE_INT64, "hi");
static const int64_t two_shape[] = { 2 }, three_shape[] = { 3 };
static const struct eg_unit_slot slot_hd0_vec2
    = { .struct_size = sizeof(struct eg_unit_slot),
          .role      = EG_ROLE_LOOKUP,
          .dtype     = EG_DTYPE_REAL,
          .rank      = 1,
          .like_slot = -1,
          .shape     = two_shape,
          .name      = "hd0" };
static const struct eg_unit_slot slot_hd0_vec3
    = { .struct_size = sizeof(struct eg_unit_slot),
          .role      = EG_ROLE_LOOKUP,
          .dtype     = EG_DTYPE_REAL,
          .rank      = 1,
          .like_slot = -1,
          .shape     = three_shape,
          .name      = "hd0" };
static const struct eg_unit_team_plane* const hb_planes[] = { &plane_hb };
static const struct eg_unit_team_plane* const hi_planes[] = { &plane_hi };
static const struct eg_unit_team_plane* const hbi_big_planes[]
    = { &plane_hb_big, &plane_hi_big };
static const struct eg_unit_slot* const whb_slots[] = { &slot_k, &slot_hb };
static const struct eg_unit_slot* const whi_slots[] = { &slot_k, &slot_hi };
static const struct eg_unit_slot* const whbi_slots[]
    = { &slot_k, &slot_hb, &slot_hi };
static const struct eg_unit_slot* const whv_slots[]
    = { &slot_k, &slot_hd0_vec2 };
static const struct eg_unit_slot* const whvbad_slots[]
    = { &slot_k, &slot_hd0_vec3 };
WHOLE_BODY(whb_body, whb_slots, 2, hb_planes, NULL);
WHOLE_BODY(whi_body, whi_slots, 2, hi_planes, NULL);
WHOLE_BODY(whv_body, whv_slots, 2, hd0_planes, NULL);
WHOLE_BODY(whvbad_body, whvbad_slots, 2, hd0_planes, NULL);
static const struct eg_unit_body whbi_body
    = { .struct_size     = sizeof(struct eg_unit_body),
          .access        = EG_ACCESS_SAMPLE_LOCAL,
          .n_slots       = 3,
          .slots         = whbi_slots,
          .n_team_planes = 2,
          .team_planes   = hbi_big_planes };
WHOLE_UNIT(unit_whb, "whb", 0x2E, "whb_host", whb_body, NULL);
WHOLE_UNIT(unit_whi, "whi", 0x2F, "whi_host", whi_body, NULL);
WHOLE_UNIT(unit_whv, "whv", 0x1A, "whs_host", whv_body, NULL);
WHOLE_UNIT(unit_whvbad, "whvbad", 0x1B, "whs_host", whvbad_body, NULL);
WHOLE_UNIT(unit_whbi, "whbi", 0x1C, "whs_host", whbi_body, NULL);
WHOLE_UNIT(unit_sgw_k0, "sgw__k0", 0x2A, "sgw_k0_host", sgw_body, &finish1);
WHOLE_UNIT(unit_sgw_k1, "sgw__k1", 0x2B, "sgw_k1_host", sgw_body, &finish1);

/* Members a SEGMENTED group cannot launch, each in a group of "sg" or "dgs" members where it alone is wrong: a branch that is a team
 * stage ("badbranch__k0"), a sweep whose team runs over a scatter's targets ("badgrid__sweep"), a split classify unit ("badsplit__cls")
 * and a classify unit with a thread box ("badbox__cls"). Each "..__k0" is the head that names its bad member. */
static const struct eg_unit_team team_of_lanes = { .struct_size = sizeof(struct eg_unit_team), .grid = EG_GRID_LANES, .threads = 1,
    .warps = 1, .lanes = 1, .groups = 1, .keyed = -1, .of_slot = -1, .status_plane = -1, .of_stage = -1 };
static const struct eg_unit_team team_of_targets = { .struct_size = sizeof(struct eg_unit_team), .grid = EG_GRID_TARGETS, .threads = 1,
    .warps = 1, .lanes = 1, .groups = 1, .keyed = -1, .of_slot = 0, .status_plane = -1, .of_stage = -1 };
#define ONE_STAGE(var, ref_, team_)                                                                                  \
    static const struct eg_unit_stage var = { .struct_size = sizeof(struct eg_unit_stage), .unit = &ref_, .team = team_ }; \
    static const struct eg_unit_stage* const var##_list[] = { &var }
#define STAGED_UNIT(var, name_, byte, symbol_, body_, launch_, finish_, stage_)                                         \
    static const struct eg_unit_meta var = { .struct_size = sizeof(struct eg_unit_meta), .name = name_,              \
        .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = symbol_),   \
    .n_stages = 1, .stages = stage_##_list, .body = &body_,                \
        .launch = &launch_, .finish = finish_ }

SEG_REF(ref_badbranch_k0, "badbranch__k0", 0xA2);
static const struct eg_unit_ref* const badbranch_branches[] = { &ref_badbranch_k0, &ref_dgs_k1 };
DISPATCH(disp_badbranch, EG_DISPATCH_SEGMENTED, 5, 6, 4, NULL, "dgs", badbranch_branches, &ref_dgs_sweep);
static const struct eg_unit_dispatch* const badbranch_list[] = { &disp_badbranch };
SEG_BODY(badbranch_body, dg_k_slots, 8, badbranch_list);
ONE_STAGE(badbranch_stage, ref_badbranch_k0, &team_of_lanes);
STAGED_UNIT(unit_badbranch_k0, "badbranch__k0", 0xA2, "dg_k0_host", badbranch_body, launch, &finish1, badbranch_stage);

SEG_REF(ref_badgrid_k0, "badgrid__k0", 0xA3);
SEG_REF(ref_badgrid_sweep, "badgrid__sweep", 0xA4);
static const struct eg_unit_ref* const badgrid_branches[] = { &ref_badgrid_k0, &ref_dgs_k1 };
DISPATCH(disp_badgrid, EG_DISPATCH_SEGMENTED, 5, 6, 4, NULL, "dgs", badgrid_branches, &ref_badgrid_sweep);
static const struct eg_unit_dispatch* const badgrid_list[] = { &disp_badgrid };
SEG_BODY(badgrid_body, dg_k_slots, 8, badgrid_list);
SEG_UNIT(unit_badgrid_k0, "badgrid__k0", 0xA3, "dg_k0_host", badgrid_body, launch, &finish1);
ONE_STAGE(badgrid_stage, ref_badgrid_sweep, &team_of_targets);
SEG_BODY(badgrid_sweep_body, dg_sweep_slots, 6, dgs_sweep_list);
STAGED_UNIT(unit_badgrid_sweep, "badgrid__sweep", 0xA4, "dg_sweep_host", badgrid_sweep_body, launch_sweep, &finish1, badgrid_stage);

SEG_REF(ref_badsplit_k0, "badsplit__k0", 0xA5);
SEG_REF(ref_badsplit_cls, "badsplit__cls", 0xA6);
static const struct eg_unit_ref* const badsplit_branches[] = { &ref_badsplit_k0, &ref_sg_k1 };
DISPATCH(disp_badsplit, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_badsplit_cls, "sg", badsplit_branches, NULL);
static const struct eg_unit_dispatch* const badsplit_list[] = { &disp_badsplit };
SEG_BODY(badsplit_body, sg_k_slots, 5, badsplit_list);
SEG_UNIT(unit_badsplit_k0, "badsplit__k0", 0xA5, "sg_k0_host", badsplit_body, launch, &finish1);
ONE_STAGE(badsplit_stage, ref_badsplit_cls, NULL);
STAGED_UNIT(unit_badsplit_cls, "badsplit__cls", 0xA6, "sg_cls_host", sg_cls_body, launch, NULL, badsplit_stage);

SEG_REF(ref_badbox_k0, "badbox__k0", 0xA7);
SEG_REF(ref_badbox_cls, "badbox__cls", 0xA8);
static const struct eg_unit_ref* const badbox_branches[] = { &ref_badbox_k0, &ref_sg_k1 };
DISPATCH(disp_badbox, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_badbox_cls, "sg", badbox_branches, NULL);
static const struct eg_unit_dispatch* const badbox_list[] = { &disp_badbox };
SEG_BODY(badbox_body, sg_k_slots, 5, badbox_list);
SEG_UNIT(unit_badbox_k0, "badbox__k0", 0xA7, "sg_k0_host", badbox_body, launch, &finish1);
static const struct eg_unit_box member_box = { .struct_size = sizeof(struct eg_unit_box), .axis = 0, .t = 4, .stride = 3 };
static const struct eg_unit_meta unit_badbox_cls = { .struct_size = sizeof(struct eg_unit_meta), .name = "badbox__cls", .digest = DIGEST(0xA8),
    .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "sg_cls_host", .box = &member_box),
    .body = &sg_cls_body, .launch = &launch };

/* "badteamcell": a split unit whose one stage, the unit "cells" with its two cells, is a team stage: no producer defines the rows of a
 * team's cell. */
static const struct eg_unit_body badteamcell_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 3, .slots = cells_slots };
SEG_REF(ref_cells_of_a_team, "cells", 0x67);
ONE_STAGE(badteamcell_stage, ref_cells_of_a_team, &team_of_lanes);
STAGED_UNIT(unit_badteamcell, "badteamcell", 0xA9, "cells_host", badteamcell_body, launch, NULL, badteamcell_stage);


/* ---- the AUTO group "sga" ---- */
SLOT_OF(slot_sga_offsets, EG_ROLE_LOOKUP, EG_DTYPE_INT64, "sga_offsets");
SLOT_OF(slot_sga_class, EG_ROLE_MUTABLE, EG_TEST_INDEX_DTYPE, "sga_class");
SLOT_OF(slot_sga_mix, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, "sga_mix");
SLOT(slot_how, EG_ROLE_MUTABLE, "how");
static const struct eg_unit_slot* const sga_k_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_sga_offsets, &slot_how };
static const struct eg_unit_slot* const sga_cls_slots[] = { &slot_limit, &slot_sga_class };
static const struct eg_unit_slot* const sga_auto_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_sga_mix, &slot_how };
SEG_REF(ref_sga_cls, "sga__cls", 0xC1);
SEG_REF(ref_sga_k0, "sga__k0", 0xC2);
SEG_REF(ref_sga_k1, "sga__k1", 0xC3);
static const struct eg_unit_ref* const sga_branches[] = { &ref_sga_k0, &ref_sga_k1 };
DISPATCH(disp_sga_cls, EG_DISPATCH_SEGMENTED, 1, -1, -1, NULL, "sga", NULL, NULL);
DISPATCH(disp_sga_branch, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_sga_cls, "sga", sga_branches, NULL);
static const struct eg_unit_dispatch* const sga_cls_list[] = { &disp_sga_cls };
static const struct eg_unit_dispatch* const sga_branch_list[] = { &disp_sga_branch };
SEG_BODY(sga_cls_body, sga_cls_slots, 2, sga_cls_list);
SEG_BODY(sga_branch_body, sga_k_slots, 6, sga_branch_list);
SEG_UNIT(unit_sga_cls, "sga__cls", 0xC1, "sga_cls_host", sga_cls_body, launch, NULL);
SEG_UNIT(unit_sga_k0, "sga__k0", 0xC2, "sga_k0_host", sga_branch_body, launch, &finish1);
SEG_UNIT(unit_sga_k1, "sga__k1", 0xC3, "sga_k1_host", sga_branch_body, launch, &finish1);

#define COST(var, ...) static const struct eg_branch_cost var = { sizeof(struct eg_branch_cost), __VA_ARGS__ }
#define AUTO_SET(name_, byte)                                                                                            \
    COST(cost_##name_##_0, AUTO_COST_##name_##_0);                                                                       \
    COST(cost_##name_##_1, AUTO_COST_##name_##_1);                                                                       \
    static const struct eg_branch_cost* const costs_##name_[] = { &cost_##name_##_0, &cost_##name_##_1 };                 \
    static const struct eg_unit_dispatch disp_sga_##name_ = { .struct_size = sizeof(struct eg_unit_dispatch),           \
        .strategy = EG_DISPATCH_AUTO, .mix_slot = 4, .class_slot = -1, .stale_slot = -1, .offsets_slot = -1,           \
        .classify = &ref_sga_cls, .name = "sga", .k = 2, .branches = sga_branches, .branch_costs = costs_##name_,       \
        .cost_flags = AUTO_FLAGS_##name_ };                                                                              \
    static const struct eg_unit_dispatch* const sga_##name_##_list[] = { &disp_sga_##name_ };                            \
    SEG_BODY(sga_##name_##_body, sga_auto_slots, 6, sga_##name_##_list);                                                 \
    SEG_UNIT(unit_sga_##name_, "sga_" #name_, byte, "sga_host", sga_##name_##_body, launch, &finish1)
AUTO_SET(rare, 0xC4);
AUTO_SET(even, 0xC5);
AUTO_SET(scalar, 0xC6);
AUTO_SET(heavy, 0xC7);
AUTO_SET(unpriced, 0xC8);

/* "sga_staged": a unit of one stage ("axpb") that is also an AUTO unit over a segmented set it is not given: eg_unit_load takes the
 * stage's reference, then refuses the set by name (a failed load gives the reference back). */
static const struct eg_unit_meta unit_sga_staged = { .struct_size = sizeof(struct eg_unit_meta), .name = "sga_staged",
    .digest = DIGEST(0xC9), .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "sga_host"),
    .n_stages = 1, .stages = stages, .body = &sga_rare_body, .launch = &launch, .finish = &finish1 };


/* AUTO records that contradict themselves (eg_unit_load refuses each by name): branches without a classify unit, a classify unit without branches, a sweep,
 * branches without costs, and a segmented set of another group. */
#define BAD_AUTO(var, name_, byte, group_, classify_, branches_, costs_, sweep_)                                          \
    static const struct eg_unit_dispatch disp_##var = { .struct_size = sizeof(struct eg_unit_dispatch),                \
        .strategy = EG_DISPATCH_AUTO, .mix_slot = 4, .class_slot = -1, .stale_slot = -1, .offsets_slot = -1,           \
        .classify = classify_, .name = group_, .k = 2, .branches = branches_, .sweep = sweep_, .branch_costs = costs_ }; \
    static const struct eg_unit_dispatch* const var##_list[] = { &disp_##var };                                           \
    SEG_BODY(var##_body, sga_auto_slots, 6, var##_list);                                                                  \
    SEG_UNIT(unit_##var, name_, byte, "sga_host", var##_body, launch, &finish1)
SEG_REF(ref_sg_cls_a, "sg__cls", 0xE1);
SEG_REF(ref_sg_k0_a, "sg__k0", 0xE2);
SEG_REF(ref_sg_k1_a, "sg__k1", 0xE3);
static const struct eg_unit_ref* const sg_branches_a[] = { &ref_sg_k0_a, &ref_sg_k1_a };
BAD_AUTO(auto_nocls, "auto_nocls", 0xB1, "sga", NULL, sga_branches, costs_rare, NULL);
BAD_AUTO(auto_nobr, "auto_nobr", 0xB2, "sga", &ref_sga_cls, NULL, NULL, NULL);
BAD_AUTO(auto_sweep, "auto_sweep", 0xB3, "sga", &ref_sga_cls, sga_branches, costs_rare, &ref_dg_sweep);
BAD_AUTO(auto_nocost, "auto_nocost", 0xB4, "sga", &ref_sga_cls, sga_branches, NULL, NULL);
BAD_AUTO(auto_group, "auto_group", 0xB5, "sga", &ref_sg_cls_a, sg_branches_a, costs_rare, NULL);


/* AUTO units the runner refuses: one with steps AUTO, one that steps 3 a launch where its segmented set steps 1 (both name the set of "sga"). */
static const struct eg_unit_slot* const sga_steps_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_steps, &slot_sga_mix, &slot_how };
#define OTHER_AUTO(var, name_, byte, slots_, n_, mix_, finish_)                                                           \
    static const struct eg_unit_dispatch disp_##var = { .struct_size = sizeof(struct eg_unit_dispatch),                \
        .strategy = EG_DISPATCH_AUTO, .mix_slot = mix_, .class_slot = -1, .stale_slot = -1, .offsets_slot = -1,         \
        .classify = &ref_sga_cls, .name = "sga", .k = 2, .branches = sga_branches, .branch_costs = costs_rare,           \
        .cost_flags = AUTO_FLAGS_rare };                                                                                 \
    static const struct eg_unit_dispatch* const var##_list[] = { &disp_##var };                                           \
    SEG_BODY(var##_body, slots_, n_, var##_list);                                                                         \
    SEG_UNIT(unit_##var, name_, byte, "sga_host", var##_body, launch_auto_active_none, &finish_)
static const struct eg_unit_launch launch_auto_active_none = { .struct_size = sizeof(struct eg_unit_launch), .group = 1, .active_map_slot = -1,
    .active_count_slot = -1, .index_map_slot = -1, .index_count_slot = -1 };
OTHER_AUTO(auto_steps, "auto_steps", 0xB6, sga_steps_slots, 7, 5, finish_auto);
OTHER_AUTO(auto_k3, "auto_k3", 0xB7, sga_auto_slots, 6, 4, finish3);

/* "mix2": two AUTO groups of no segmented set; their mix slots are 4 and 5 */
SLOT_OF(slot_mix_b, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, "mix_b");
static const struct eg_unit_slot* const mix2_slots[] = { &slot_k, &slot_limit, &slot_mask, &slot_finished, &slot_sga_mix, &slot_mix_b };
#define MIX_GROUP(var, name_, mix_, k_)                                                                                  \
    static const struct eg_unit_dispatch var = { .struct_size = sizeof(struct eg_unit_dispatch), .strategy = EG_DISPATCH_AUTO, \
        .mix_slot = mix_, .class_slot = -1, .stale_slot = -1, .offsets_slot = -1, .name = name_, .k = k_ }
MIX_GROUP(disp_mix_a, "a", 4, 2);
MIX_GROUP(disp_mix_b, "b", 5, 3);
static const struct eg_unit_dispatch* const mix2_list[] = { &disp_mix_a, &disp_mix_b };
static const struct eg_unit_body mix2_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 6,
    .slots = mix2_slots, .n_dispatches = 2, .dispatches = mix2_list };
SEG_UNIT(unit_mix2, "mix2", 0xBA, "mix2_host", mix2_body, launch, &finish1);

/* "vecsplit": stage "vecw" writes the width-4 plane "cross", stage "vecr" reads it. */
static const int64_t vec_shape[1] = { VEC_WIDTH };
static const struct eg_unit_slot slot_cross_out = {
    .struct_size = sizeof(struct eg_unit_slot), .role = EG_ROLE_MUTABLE, .dtype = EG_DTYPE_REAL, .rank = 1,
    .like_slot = -1, .shape = vec_shape, .name = "cross" };
static const struct eg_unit_slot slot_cross_in = {
    .struct_size = sizeof(struct eg_unit_slot), .role = EG_ROLE_PLANE_IN, .dtype = EG_DTYPE_REAL, .rank = 1,
    .like_slot = -1, .shape = vec_shape, .name = "cross" };
static const struct eg_unit_slot* const vecw_slots[] = { &slot_cross_out, &slot_x };
static const struct eg_unit_slot* const vecr_slots[] = { &slot_y, &slot_cross_in };
static const struct eg_unit_body vecw_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .slots = vecw_slots };
static const struct eg_unit_body vecr_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .slots = vecr_slots };
static const struct eg_unit_meta unit_vecw = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "vecw", .digest = DIGEST(0xE1), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "vecw_host"),
    .body = &vecw_body, .launch = &launch };
static const struct eg_unit_meta unit_vecr = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "vecr", .digest = DIGEST(0xE2), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "vecr_host"),
    .body = &vecr_body, .launch = &launch };
static const struct eg_unit_ref vecw_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "vecw", .digest = DIGEST(0xE1) };
static const struct eg_unit_ref vecr_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "vecr", .digest = DIGEST(0xE2) };
static const struct eg_unit_stage vec_stage0 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &vecw_ref };
static const struct eg_unit_stage vec_stage1 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &vecr_ref };
static const struct eg_unit_stage* const vec_stages[] = { &vec_stage0, &vec_stage1 };
static const struct eg_unit_team_plane vec_cross = {
    .struct_size = sizeof(struct eg_unit_team_plane), .dtype = EG_DTYPE_REAL, .unit = EG_UNIT_SAMPLE,
    .layout = EG_LAYOUT_PLANE_MAJOR, .wide = EG_WIDE_NONE, .keyed = -1, .target_slot = -1, .size = VEC_WIDTH,
    .name = "cross", .target_stage = -1 };
static const struct eg_unit_team_plane* const vec_planes[] = { &vec_cross };
static const struct eg_unit_slot* const vecsplit_slots[] = { &slot_y, &slot_x };
static const struct eg_unit_body vecsplit_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .n_team_planes = 1,
    .slots = vecsplit_slots, .team_planes = vec_planes };
static const struct eg_unit_meta unit_vecsplit = {
    .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, .name = "vecsplit", .digest = DIGEST(0xE3), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .n_stages = 2, .stages = vec_stages, .body = &vecsplit_body, .launch = &launch };

/* "oncesplit": a sample stage "oncea" and a stage "onceb" that runs once (its meta states the space RUN). "oncebad" states the space RUN
 * on a stage that also has a team and "onceflag" a space that is none, which the meta cannot mean. */
static const struct eg_unit_slot slot_once_t = {
    .struct_size = sizeof(struct eg_unit_slot), .role = EG_ROLE_PLANE_OUT, .dtype = EG_DTYPE_REAL, .like_slot = -1, .name = "t" };
static const struct eg_unit_slot* const oncea_slots[] = { &slot_y, &slot_x };
static const struct eg_unit_slot* const onceb_slots[] = { &slot_once_t };
static const struct eg_unit_slot* const oncesplit_slots[] = { &slot_y, &slot_x, &slot_once_t };
static const struct eg_unit_body oncea_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .slots = oncea_slots };
static const struct eg_unit_body onceb_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 1, .slots = onceb_slots };
static const struct eg_unit_body oncesplit_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 3, .slots = oncesplit_slots };
static const struct eg_unit_meta unit_oncea = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "oncea", .digest = DIGEST(0xC1), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "oncea_host"),
    .body = &oncea_body, .launch = &launch };
static const struct eg_unit_meta unit_onceb = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "onceb", .digest = DIGEST(0xC2), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "onceb_host"),
    .body = &onceb_body, .launch = &launch };
static const struct eg_unit_ref oncea_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "oncea", .digest = DIGEST(0xC1) };
static const struct eg_unit_ref onceb_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "onceb", .digest = DIGEST(0xC2) };
static const struct eg_unit_team once_team = { .struct_size = sizeof(struct eg_unit_team), .grid = EG_GRID_LANES, .threads = 1, .warps = 1,
    .lanes = 1, .groups = 1, .keyed = -1, .of_slot = -1, .status_plane = -1, .of_stage = -1 };
static const struct eg_unit_stage once_stage0 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &oncea_ref };
static const struct eg_unit_stage once_stage1 = { .struct_size = sizeof(struct eg_unit_stage), .space = EG_STAGE_RUN, .unit = &onceb_ref };
static const struct eg_unit_stage once_stage_bad = { .struct_size = sizeof(struct eg_unit_stage), .space = EG_STAGE_RUN, .unit = &onceb_ref, .team = &once_team };
static const struct eg_unit_stage once_stage_flag = { .struct_size = sizeof(struct eg_unit_stage), .space = 3, .unit = &onceb_ref };
static const struct eg_unit_stage* const once_stages[] = { &once_stage0, &once_stage1 };
static const struct eg_unit_stage* const oncebad_stages[] = { &once_stage0, &once_stage_bad };
static const struct eg_unit_stage* const onceflag_stages[] = { &once_stage0, &once_stage_flag };
#define ONCE_SPLIT(var, name_, digest_, stages_)                                                                                      \
    static const struct eg_unit_meta var = {                                                                                         \
        .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, .name = name_, .digest = DIGEST(digest_), .pattern = EG_PATTERN_PURE,            \
        .precision = EG_PRECISION_FLOAT64, .n_stages = 2, .stages = stages_, \
        .body = &oncesplit_body, .launch = &launch }
ONCE_SPLIT(unit_oncesplit, "oncesplit", 0xC3, once_stages);
ONCE_SPLIT(unit_oncebad, "oncebad", 0xC4, oncebad_stages);
ONCE_SPLIT(unit_onceflag, "onceflag", 0xC5, onceflag_stages);

/* "keyssplit": the sample stage "oncea" and a stage "keysb" that ranges over the 4 keys of one keyed record. "keysbad" names a keyed record
 * the table does not hold and "keysteam" a stage over keys that also has a team: both are refused at load. */
static const char* const keys_labels[] = { "a" };
static const int64_t keys_extents[] = { 4 };
static const struct eg_unit_keyed keys_record = {
    .struct_size = sizeof(struct eg_unit_keyed), .n_axes = 1, .width = 1, .axis_labels = keys_labels, .axis_extents = keys_extents, .name = "kp" };
static const struct eg_unit_keyed* const keys_table[] = { &keys_record };
static const struct eg_unit_body keyssplit_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 3, .slots = oncesplit_slots, .n_keyed = 1, .keyed = keys_table };
static const struct eg_unit_meta unit_keysb = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "keysb", .digest = DIGEST(0xCA), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "keysb_host"),
    .body = &onceb_body, .launch = &launch };
static const struct eg_unit_ref keysb_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "keysb", .digest = DIGEST(0xCA) };
static const struct eg_unit_stage keys_stage1 = { .struct_size = sizeof(struct eg_unit_stage), .space = EG_STAGE_KEYS, .unit = &keysb_ref, .keyed = 0 };
static const struct eg_unit_stage keys_stage_outside = { .struct_size = sizeof(struct eg_unit_stage), .space = EG_STAGE_KEYS, .unit = &keysb_ref, .keyed = 3 };
static const struct eg_unit_stage keys_stage_team = { .struct_size = sizeof(struct eg_unit_stage), .space = EG_STAGE_KEYS, .unit = &keysb_ref, .team = &once_team, .keyed = 0 };
static const struct eg_unit_stage* const keys_stages[] = { &once_stage0, &keys_stage1 };
static const struct eg_unit_stage* const keysbad_stages[] = { &once_stage0, &keys_stage_outside };
static const struct eg_unit_stage* const keysteam_stages[] = { &once_stage0, &keys_stage_team };
#define KEYS_SPLIT(var, name_, digest_, stages_)                                                                                      \
    static const struct eg_unit_meta var = {                                                                                         \
        .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, .name = name_, .digest = DIGEST(digest_), .pattern = EG_PATTERN_PURE,            \
        .precision = EG_PRECISION_FLOAT64, .n_stages = 2, .stages = stages_, \
        .body = &keyssplit_body, .launch = &launch }
KEYS_SPLIT(unit_keyssplit, "keyssplit", 0xCB, keys_stages);
KEYS_SPLIT(unit_keysbad, "keysbad", 0xCC, keysbad_stages);
KEYS_SPLIT(unit_keysteam, "keysteam", 0xCD, keysteam_stages);

/* "winsplit": the team stage "winw" over the samples, then the sample stage "winr", joined by the team plane "win" of WIN_KEYS
 * sample numbers in one slice, filled all ones at the start of every run. */
static const struct eg_unit_slot slot_win = {
    .struct_size = sizeof(struct eg_unit_slot), .role = EG_ROLE_LOOKUP, .dtype = WIN_DTYPE, .like_slot = -1, .name = "win" };
static const struct eg_unit_slot* const winw_slots[] = { &slot_x, &slot_win };
static const struct eg_unit_slot* const winr_slots[] = { &slot_y, &slot_win };
static const struct eg_unit_body winw_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_CROSS_SAMPLE_WRITE, .n_slots = 2, .slots = winw_slots };
static const struct eg_unit_body winr_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .slots = winr_slots };
static const struct eg_unit_meta unit_winw = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "winw", .digest = DIGEST(0xD8), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "winw_host"), .body = &winw_body, .launch = &launch };
static const struct eg_unit_meta unit_winr = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "winr", .digest = DIGEST(0xD9), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "winr_host"), .body = &winr_body, .launch = &launch };
static const struct eg_unit_ref winw_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "winw", .digest = DIGEST(0xD8) };
static const struct eg_unit_ref winr_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "winr", .digest = DIGEST(0xD9) };
static const struct eg_unit_stage win_stage0 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &winw_ref, .team = &once_team };
static const struct eg_unit_stage win_stage1 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &winr_ref };
static const struct eg_unit_stage* const win_stages[] = { &win_stage0, &win_stage1 };
#define WIN_PLANE(var, dtype_, fill_)                                                                                         \
    static const struct eg_unit_team_plane var = { .struct_size = sizeof(struct eg_unit_team_plane), .dtype = dtype_,         \
        .unit = EG_UNIT_ONCE, .layout = EG_LAYOUT_FLAT, .wide = EG_WIDE_NONE, .keyed = -1, .target_slot = -1,                \
        .size = WIN_KEYS, .fill = fill_, .name = "win", .target_stage = -1, .fill_promised = 1 };                         \
    static const struct eg_unit_team_plane* const var##_list[] = { &var }
WIN_PLANE(win_plane, WIN_DTYPE, -1);
WIN_PLANE(win_plane_fill, WIN_DTYPE, -2);
WIN_PLANE(win_plane_64, EG_DTYPE_UINT64, -1);
static const struct eg_unit_slot* const winsplit_slots[] = { &slot_y, &slot_x };
#define WIN_SPLIT(var, name_, digest_, plane_)                                                                                \
    static const struct eg_unit_body var##_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_CROSS_SAMPLE_WRITE, \
        .n_slots = 2, .slots = winsplit_slots, .n_team_planes = 1, .team_planes = plane_##_list };                           \
    static const struct eg_unit_meta var = { .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, \
        .name = name_, .digest = DIGEST(digest_), .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, .n_stages = 2, \
        .stages = win_stages, .body = &var##_body, .launch = &launch }
WIN_SPLIT(unit_winsplit, "winsplit", 0xDA, win_plane);
WIN_SPLIT(unit_winfill, "winfill", 0xDB, win_plane_fill);
WIN_SPLIT(unit_win64, "win64", 0xDC, win_plane_64);

/* Members of one stage of themselves that is not over the samples: a classify
 * unit whose stage runs once per run ("badrun__cls") and one whose stage runs
 * once per key of a keyed record ("badkeys__cls"). Each "..__k0" is the head
 * that names its bad member. */
static const struct eg_unit_body badkeys_cls_body
    = { .struct_size    = sizeof(struct eg_unit_body),
          .access       = EG_ACCESS_SAMPLE_LOCAL,
          .n_slots      = 2,
          .slots        = sg_cls_slots,
          .n_dispatches = 1,
          .dispatches   = sg_cls_list,
          .n_keyed      = 1,
          .keyed        = keys_table };
#define SPACE_MEMBER(tag, byte, space_, keyed_, body_)                         \
    SEG_REF(ref_##tag##_k0, #tag "__k0", byte);                                \
    SEG_REF(ref_##tag##_cls, #tag "__cls", byte + 1);                          \
    static const struct eg_unit_ref* const tag##_branches[]                    \
        = { &ref_##tag##_k0, &ref_sg_k1 };                                     \
    DISPATCH(disp_##tag, EG_DISPATCH_SEGMENTED, -1, -1, 4, &ref_##tag##_cls,   \
        "sg", tag##_branches, NULL);                                           \
    static const struct eg_unit_dispatch* const tag##_list[]                   \
        = { &disp_##tag };                                                     \
    SEG_BODY(tag##_body, sg_k_slots, 5, tag##_list);                           \
    SEG_UNIT(unit_##tag##_k0, #tag "__k0", byte, "sg_k0_host", tag##_body,     \
        launch, &finish1);                                                     \
    static const struct eg_unit_stage tag##_stage                              \
        = { .struct_size = sizeof(struct eg_unit_stage),                       \
              .space     = space_,                                             \
              .unit      = &ref_##tag##_cls,                                   \
              .keyed     = keyed_ };                                           \
    static const struct eg_unit_stage* const tag##_stage_list[]                \
        = { &tag##_stage };                                                    \
    STAGED_UNIT(unit_##tag##_cls, #tag "__cls", byte + 1, "sg_cls_host",       \
        body_, launch, NULL, tag##_stage)
SPACE_MEMBER(badrun, 0x85, EG_STAGE_RUN, -1, sg_cls_body);
SPACE_MEMBER(badkeys, 0x87, EG_STAGE_KEYS, 0, badkeys_cls_body);

/* "bsplit": an emulated split unit; stage "partw" writes the partial-sum plane "part", stage "partr" reads it. "bsplit64" is the same
 * split stated by a float64 unit, which has no partial sums. An emulated unit has no host structure, so no entry of theirs ever runs. */
static const struct eg_unit_slot slot_part_out = {
    .struct_size = sizeof(struct eg_unit_slot), .role = EG_ROLE_PLANE_OUT, .dtype = EG_DTYPE_EMULATED_PARTIAL, .like_slot = -1, .name = "part" };
static const struct eg_unit_slot slot_part_in = {
    .struct_size = sizeof(struct eg_unit_slot), .role = EG_ROLE_PLANE_IN, .dtype = EG_DTYPE_EMULATED_PARTIAL, .like_slot = -1, .name = "part" };
static const struct eg_unit_slot* const partw_slots[] = { &slot_part_out, &slot_x };
static const struct eg_unit_slot* const partr_slots[] = { &slot_y, &slot_part_in };
static const struct eg_unit_body partw_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .slots = partw_slots };
static const struct eg_unit_body partr_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .slots = partr_slots };
static const struct eg_unit_meta unit_partw = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "partw", .digest = DIGEST(0x51), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_EMULATED, HOST_TARGET(.entry = "vecw_host"),
    .body = &partw_body, .launch = &launch };
static const struct eg_unit_meta unit_partr = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "partr", .digest = DIGEST(0x52), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_EMULATED, HOST_TARGET(.entry = "vecr_host"),
    .body = &partr_body, .launch = &launch };
static const struct eg_unit_ref partw_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "partw", .digest = DIGEST(0x51) };
static const struct eg_unit_ref partr_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "partr", .digest = DIGEST(0x52) };
static const struct eg_unit_stage part_stage0 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &partw_ref };
static const struct eg_unit_stage part_stage1 = { .struct_size = sizeof(struct eg_unit_stage), .unit = &partr_ref };
static const struct eg_unit_stage* const part_stages[] = { &part_stage0, &part_stage1 };
static const struct eg_unit_team_plane part_plane = {
    .struct_size = sizeof(struct eg_unit_team_plane), .dtype = EG_DTYPE_EMULATED_PARTIAL, .unit = EG_UNIT_SAMPLE,
    .layout = EG_LAYOUT_FLAT, .wide = EG_WIDE_NONE, .keyed = -1, .target_slot = -1, .size = 1, .name = "part", .target_stage = -1 };
static const struct eg_unit_team_plane* const part_planes[] = { &part_plane };
static const struct eg_unit_body bsplit_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 2, .n_team_planes = 1,
    .slots = vecsplit_slots, .team_planes = part_planes };
static const struct eg_unit_meta unit_bsplit = {
    .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, .name = "bsplit", .digest = DIGEST(0x53), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_EMULATED, .n_stages = 2, .stages = part_stages, .body = &bsplit_body, .launch = &launch };
static const struct eg_unit_meta unit_bsplit64 = {
    .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, .name = "bsplit64", .digest = DIGEST(0x54), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .n_stages = 2, .stages = part_stages, .body = &bsplit_body, .launch = &launch };

static const struct eg_unit_slot* const actrow_slots[] = { &slot_k, &slot_map, &slot_live };
static const struct eg_unit_body actrow_body = {
    .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 3, .slots = actrow_slots };
static const struct eg_unit_launch launch_actrow = {
    .struct_size = sizeof(struct eg_unit_launch), .active_map_slot = 1, .active_count_slot = 2, .index_map_slot = -1,
    .index_count_slot = -1, .group = 1 };
static const struct eg_unit_meta unit_actrow = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "actrow", .digest = DIGEST(0xE4), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "actrow_host"),
    .body = &actrow_body, .launch = &launch_actrow };

static const int64_t scat_tbl_shape[] = { 8 };
SLOT_OF(slot_sidx, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, "idx");
SLOT_OF(slot_sjdx, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, "jdx");
SLOT(slot_sval, EG_ROLE_PLANE_IN, "val");
ZSLOT_OF(slot_sacc, EG_DTYPE_REAL, "acc");
static const struct eg_unit_slot slot_stbl = { .struct_size = sizeof(struct eg_unit_slot), .flags = EG_SLOT_SHARED, .role = EG_ROLE_LOOKUP, .dtype = EG_DTYPE_REAL,
                                              .rank = 1, .like_slot = -1, .shape = scat_tbl_shape, .name = "tbl" };
SLOT_FAULT(slot_sfault);
static const struct eg_unit_slot* const scat_slots[] = { &slot_sidx, &slot_sjdx, &slot_sval, &slot_sacc, &slot_stbl, &slot_sfault };
static const struct eg_unit_body scat_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 6, .slots = scat_slots };
static const struct eg_unit_body scatp_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 5, .slots = scat_slots };
#define SCAT_UNIT(var, name_, byte, entry_, body_, checked_, fault_)                                                                                       \
    static const struct eg_unit_meta var = { .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE, \
        .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = entry_), .body = &body_, .launch = &launch, .flags = checked_ ? EG_UNIT_CHECKED : 0u, .fault_slot = fault_ }
SCAT_UNIT(unit_scat, "scat", 0x71, "scat_host", scat_body, 1, 5);
SCAT_UNIT(unit_scatp, "scatp", 0x72, "scatp_host", scatp_body, 0, 0);
SCAT_UNIT(unit_scat_badshape, "scat_badshape", 0x73, "scat_host", scat_body, 1, 4);
SCAT_UNIT(unit_scat_badrole, "scat_badrole", 0x74, "scat_host", scat_body, 1, 2);
SLOT_OF(slot_scount, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, "count");
static const struct eg_unit_slot* const scati_slots[] = { &slot_sidx, &slot_sjdx, &slot_sval, &slot_sacc, &slot_stbl, &slot_sfault, &slot_scount };
static const struct eg_unit_body scati_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 7, .slots = scati_slots };
static const struct eg_unit_launch launch_scati = { .struct_size = sizeof(struct eg_unit_launch), .active_map_slot = -1, .active_count_slot = -1, .index_map_slot = 5,
                                                    .index_count_slot = 6, .group = 1 };
/* the fault cell named as the index map of the unit's launch record: refused at load */
static const struct eg_unit_meta unit_scat_badindex = { .struct_size = sizeof(struct eg_unit_meta), .flags = EG_UNIT_CHECKED, .name = "scat_badindex", .digest = DIGEST(0x76),
    .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "scat_host"), .body = &scati_body, .launch = &launch_scati,
    .fault_slot = 5 };
SCAT_UNIT(unit_scat_badslot, "scat_badslot", 0x75, "scat_host", scat_body, 1, 9);

SLOT(slot_wval, EG_ROLE_PLANE_IN, "val");
SLOT_OF(slot_wkey, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, "key");
SLOT_OF(slot_wbest, EG_ROLE_LOOKUP, EG_DTYPE_REAL, "best");
ZSLOT_OF(slot_wwin, EG_DTYPE_UINT64, "winner");
SLOT_OF(slot_wtag, EG_ROLE_MUTABLE, EG_DTYPE_UINT64, "tag");
static const struct eg_unit_slot* const winners_slots[] = { &slot_wval, &slot_wkey, &slot_wbest, &slot_wwin, &slot_wtag };
static const struct eg_unit_body winners_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 5, .slots = winners_slots };
static const struct eg_unit_meta unit_winners = { .struct_size = sizeof(struct eg_unit_meta), .name = "winners", .digest = DIGEST(0x7C), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "winners_host"), .body = &winners_body, .launch = &launch };

/* Named plane axes on a slot of each role that admits them (PLANE_OUT, PLANE_IN, WIDE_IN, LOOKUP), with static extents 2, 3, 4, 5; and the
 * records the loader refuses: axes on a slot of another role, a record that contradicts itself, a slot that states its axes twice. */
SLOT(slot_axo, EG_ROLE_PLANE_OUT, "axo");
SLOT(slot_axi, EG_ROLE_PLANE_IN, "axi");
SLOT(slot_axw, EG_ROLE_WIDE_IN, "axw");
SLOT(slot_axt, EG_ROLE_LOOKUP, "axt");
static const struct eg_unit_slot* const ax_slots[] = { &slot_axo, &slot_axi, &slot_axw, &slot_axt };
static const struct eg_unit_body ax_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 4, .slots = ax_slots };
static const char* const ax_labels[] = { "cols" };
static const int64_t ax_extents[4][1] = { { 2 }, { 3 }, { 4 }, { 5 } };
#define AX_RECORD(var, slot_, n_axes_, labels_, extents_)                                                              \
    static const struct eg_unit_plane_axes var = { .struct_size = sizeof(struct eg_unit_plane_axes), .slot = slot_,    \
        .n_axes = n_axes_, .labels = labels_, .extents = extents_ }
AX_RECORD(ax_rec0, 0, 1, ax_labels, ax_extents[0]);
AX_RECORD(ax_rec1, 1, 1, ax_labels, ax_extents[1]);
AX_RECORD(ax_rec2, 2, 1, ax_labels, ax_extents[2]);
AX_RECORD(ax_rec3, 3, 1, ax_labels, ax_extents[3]);
AX_RECORD(ax_rec_uniform, 2, 1, ax_labels, ax_extents[0]);          /* slot 2 of the plain axpb body is a UNIFORM */
AX_RECORD(ax_rec_badslot, 9, 1, ax_labels, ax_extents[0]);
AX_RECORD(ax_rec_noaxis, 0, 0, ax_labels, ax_extents[0]);
AX_RECORD(ax_rec_nolabels, 0, 1, NULL, ax_extents[0]);
AX_RECORD(ax_rec_noextents, 0, 1, ax_labels, NULL);
static const struct eg_unit_plane_axes* const ax_all_list[] = { &ax_rec0, &ax_rec1, &ax_rec2, &ax_rec3 };
static const struct eg_unit_plane_axes* const ax_uniform_list[] = { &ax_rec_uniform };
static const struct eg_unit_plane_axes* const ax_badslot_list[] = { &ax_rec_badslot };
static const struct eg_unit_plane_axes* const ax_noaxis_list[] = { &ax_rec_noaxis };
static const struct eg_unit_plane_axes* const ax_nolabels_list[] = { &ax_rec_nolabels };
static const struct eg_unit_plane_axes* const ax_noextents_list[] = { &ax_rec_noextents };
static const struct eg_unit_plane_axes* const ax_twice_list[] = { &ax_rec0, &ax_rec0 };
#define AX_UNIT(var, name_, byte, body_, list_, n_)                                                                    \
    static const struct eg_unit_launch launch_##var = { .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 0, \
        .active_map_slot = -1, .active_count_slot = -1, .index_map_slot = -1, .index_count_slot = -1,                  \
        .n_plane_axes = n_, .group = 1, .plane_axes = list_ };                                                         \
    static const struct eg_unit_meta var = { .struct_size = sizeof(struct eg_unit_meta), .name = name_,                \
        .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "axpb_host"), \
    .body = &body_, .launch = &launch_##var }
AX_UNIT(unit_ax_all, "ax_all", 0xF3, ax_body, ax_all_list, 4);
AX_UNIT(unit_ax_uniform, "ax_uniform", 0xF4, body, ax_uniform_list, 1);
AX_UNIT(unit_ax_badslot, "ax_badslot", 0xF5, ax_body, ax_badslot_list, 1);
AX_UNIT(unit_ax_noaxis, "ax_noaxis", 0xF6, ax_body, ax_noaxis_list, 1);
AX_UNIT(unit_ax_nolabels, "ax_nolabels", 0xF7, ax_body, ax_nolabels_list, 1);
AX_UNIT(unit_ax_noextents, "ax_noextents", 0xF8, ax_body, ax_noextents_list, 1);
AX_UNIT(unit_ax_twice, "ax_twice", 0xF9, ax_body, ax_twice_list, 2);

/* The group record (eg_unit_group): one accepted unit per membership kind, and the records the loader refuses. Slots of every group unit:
 * 0 x (REAL PLANE_IN), 1 key (INT32 PLANE_IN), 2 y (PLANE_OUT), 3 u (UNIFORM). A group unit is loaded but never planned: eg_plan_new refuses it. */
SLOT(slot_grp_x, EG_ROLE_PLANE_IN, "x");
SLOT_OF(slot_grp_key, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, "key");
SLOT(slot_grp_y, EG_ROLE_PLANE_OUT, "y");
SLOT(slot_grp_u, EG_ROLE_UNIFORM, "u");
static const struct eg_unit_slot* const grp_slots[] = { &slot_grp_x, &slot_grp_key, &slot_grp_y, &slot_grp_u };
static const struct eg_unit_body grp_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 4, .slots = grp_slots };
static const char* const grp_sample_labels[] = { "row", "col" };
static const int64_t grp_sample_extents[] = { -1, 4 };
static const struct eg_unit_launch grp_launch_flat = { .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 0, .active_map_slot = -1,
    .active_count_slot = -1, .index_map_slot = -1, .index_count_slot = -1, .group = 1 };
static const struct eg_unit_launch grp_launch_grid = { .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 2, .active_map_slot = -1,
    .active_count_slot = -1, .index_map_slot = -1, .index_count_slot = -1, .group = 1, .sample_labels = grp_sample_labels, .sample_extents = grp_sample_extents };
static const struct eg_unit_box grp_box = { .struct_size = sizeof(struct eg_unit_box), .axis = 0, .t = 2, .stride = 1 };

static const int64_t grp_shape3[] = { 3 };
#define GRP_SCRATCH(var, dtype_, rank_, shape_, elements_, bytes_, name_)                                                                         \
    static const struct eg_unit_group_scratch var = { .struct_size = sizeof(struct eg_unit_group_scratch), .dtype = dtype_, .rank = rank_,    \
        .shape = shape_, .elements = elements_, .bytes = bytes_, .name = name_, .slot = -1 };         \
    static const eg_scratch_realisation var##_host = EG_SCRATCH_LOCAL
GRP_SCRATCH(grp_t8, EG_DTYPE_REAL, 0, NULL, 8, 64, "t");              /* 8 doubles */
GRP_SCRATCH(grp_t8_short, EG_DTYPE_REAL, 0, NULL, 8, 63, "t");        /* bytes that are not elements x width */
GRP_SCRATCH(grp_t9, EG_DTYPE_REAL, 0, NULL, 9, 72, "t");              /* more values than a group of 8 holds */
GRP_SCRATCH(grp_m3, EG_DTYPE_INT32, 1, grp_shape3, 24, 96, "m");      /* 8 values of 3 int32 */
GRP_SCRATCH(grp_t4, EG_DTYPE_REAL, 0, NULL, 4, 32, "t");
GRP_SCRATCH(grp_t16, EG_DTYPE_REAL, 0, NULL, 16, 128, "t");
GRP_SCRATCH(grp_u8, EG_DTYPE_UINT32, 0, NULL, 8, 32, "t");            /* a type a scratch plane never holds */
/* the same 8 doubles held by the plane eagle makes at the slot given: the fifth slot of the planed units, a slot the unit does not have, a plane
 * that is no lookup (x), and a lookup of another element type (the slot is REAL, the scratch int32) */
#define GRP_SCRATCH_PLANE(var, dtype_, bytes_, slot_)                                                                                            \
    static const struct eg_unit_group_scratch var = { .struct_size = sizeof(struct eg_unit_group_scratch), .dtype = dtype_, .rank = 0,         \
        .elements = 8, .bytes = bytes_, .name = "t",         \
        .slot = slot_ };                                                                                                                           \
    static const eg_scratch_realisation var##_host = EG_SCRATCH_PLANE
GRP_SCRATCH_PLANE(grp_t8_plane, EG_DTYPE_REAL, 64, 4);
GRP_SCRATCH_PLANE(grp_t8_plane_out, EG_DTYPE_REAL, 64, 9);
GRP_SCRATCH_PLANE(grp_t8_plane_x, EG_DTYPE_REAL, 64, 0);
GRP_SCRATCH_PLANE(grp_t8_plane_int, EG_DTYPE_INT32, 32, 4);
/* the same 8 doubles where the two targets differ, and where a member contradicts the record */
#define GRP_SCRATCH_TARGETS(var, host_, device_, slot_)                                                                                            \
    static const struct eg_unit_group_scratch var = { .struct_size = sizeof(struct eg_unit_group_scratch), .dtype = EG_DTYPE_REAL, .rank = 0, \
        .elements = 8, .bytes = 64, .name = "t", .slot = slot_ };                                                                    \
    static const eg_scratch_realisation var##_host = host_
GRP_SCRATCH_TARGETS(grp_t8_host_plane, EG_SCRATCH_PLANE, EG_SCRATCH_LOCAL, 4);
GRP_SCRATCH_TARGETS(grp_t8_device_plane, EG_SCRATCH_LOCAL, EG_SCRATCH_PLANE, 4);
GRP_SCRATCH_TARGETS(grp_t8_plane_no_slot, EG_SCRATCH_PLANE, EG_SCRATCH_LOCAL, -1);
GRP_SCRATCH_TARGETS(grp_t8_host_alien, 2, EG_SCRATCH_LOCAL, 4);
GRP_SCRATCH_TARGETS(grp_t8_device_alien, EG_SCRATCH_LOCAL, 2, 4);
/* the work array of a reduce over 8 lanes: held by the runtime at the slot given, local, of rank 1 (refused), and of a kind the header does not name (refused) */
#define GRP_SCRATCH_WORK(var, rank_, shape_, elements_, bytes_, realisation_, slot_, kind_)                                                       \
    static const struct eg_unit_group_scratch var = { .struct_size = sizeof(struct eg_unit_group_scratch), .dtype = EG_DTYPE_REAL, .rank = rank_, \
        .shape = shape_, .elements = elements_, .bytes = bytes_,      \
        .name = "hawk_work_7", .slot = slot_, .kind = kind_ };                                                                                   \
    static const eg_scratch_realisation var##_host = realisation_
GRP_SCRATCH_WORK(grp_w8_plane, 0, NULL, 8, 64, EG_SCRATCH_PLANE, 5, EG_SCRATCH_WORK);
GRP_SCRATCH_WORK(grp_w8_local, 0, NULL, 8, 64, EG_SCRATCH_LOCAL, -1, EG_SCRATCH_WORK);
GRP_SCRATCH_WORK(grp_w8_rank1, 1, grp_shape3, 24, 192, EG_SCRATCH_LOCAL, -1, EG_SCRATCH_WORK);
GRP_SCRATCH_WORK(grp_w8_kind, 0, NULL, 8, 64, EG_SCRATCH_LOCAL, -1, 9);
static const struct eg_unit_group_scratch* const grp_list_work[] = { &grp_t8_plane, &grp_w8_plane };
static const eg_scratch_realisation grp_list_work_host[] = { grp_t8_plane_host, grp_w8_plane_host };
static const struct eg_unit_group_scratch* const grp_list_work_local[] = { &grp_w8_local };
static const eg_scratch_realisation grp_list_work_local_host[] = { grp_w8_local_host };
static const struct eg_unit_group_scratch* const grp_list_work_rank1[] = { &grp_w8_rank1 };
static const eg_scratch_realisation grp_list_work_rank1_host[] = { grp_w8_rank1_host };
static const struct eg_unit_group_scratch* const grp_list_work_kind[] = { &grp_w8_kind };
static const eg_scratch_realisation grp_list_work_kind_host[] = { grp_w8_kind_host };
static const struct eg_unit_group_scratch* const grp_list_plane[] = { &grp_t8_plane };
static const eg_scratch_realisation grp_list_plane_host[] = { grp_t8_plane_host };
static const struct eg_unit_group_scratch* const grp_list_plane_out[] = { &grp_t8_plane_out };
static const eg_scratch_realisation grp_list_plane_out_host[] = { grp_t8_plane_out_host };
static const struct eg_unit_group_scratch* const grp_list_plane_x[] = { &grp_t8_plane_x };
static const eg_scratch_realisation grp_list_plane_x_host[] = { grp_t8_plane_x_host };
static const struct eg_unit_group_scratch* const grp_list_plane_int[] = { &grp_t8_plane_int };
static const eg_scratch_realisation grp_list_plane_int_host[] = { grp_t8_plane_int_host };
static const struct eg_unit_group_scratch* const grp_list_host_plane[] = { &grp_t8_host_plane };
static const eg_scratch_realisation grp_list_host_plane_host[] = { grp_t8_host_plane_host };
static const struct eg_unit_group_scratch* const grp_list_device_plane[] = { &grp_t8_device_plane };
static const eg_scratch_realisation grp_list_device_plane_host[] = { grp_t8_device_plane_host };
static const struct eg_unit_group_scratch* const grp_list_plane_no_slot[] = { &grp_t8_plane_no_slot };
static const eg_scratch_realisation grp_list_plane_no_slot_host[] = { grp_t8_plane_no_slot_host };
static const struct eg_unit_group_scratch* const grp_list_host_alien[] = { &grp_t8_host_alien };
static const eg_scratch_realisation grp_list_host_alien_host[] = { grp_t8_host_alien_host };
static const struct eg_unit_group_scratch* const grp_list_device_alien[] = { &grp_t8_device_alien };
static const eg_scratch_realisation grp_list_device_alien_host[] = { grp_t8_device_alien_host };
static const struct eg_unit_group_scratch* const grp_list_t8[] = { &grp_t8 };
static const eg_scratch_realisation grp_list_t8_host[] = { grp_t8_host };
static const struct eg_unit_group_scratch* const grp_list_t8_short[] = { &grp_t8_short };
static const eg_scratch_realisation grp_list_t8_short_host[] = { grp_t8_short_host };
static const struct eg_unit_group_scratch* const grp_list_t9[] = { &grp_t9 };
static const eg_scratch_realisation grp_list_t9_host[] = { grp_t9_host };
static const struct eg_unit_group_scratch* const grp_list_t8m3[] = { &grp_t8, &grp_m3 };
static const eg_scratch_realisation grp_list_t8m3_host[] = { grp_t8_host, grp_m3_host };
static const struct eg_unit_group_scratch* const grp_list_twice[] = { &grp_t8, &grp_t8 };
static const eg_scratch_realisation grp_list_twice_host[] = { grp_t8_host, grp_t8_host };
static const struct eg_unit_group_scratch* const grp_list_t4[] = { &grp_t4 };
static const eg_scratch_realisation grp_list_t4_host[] = { grp_t4_host };
static const struct eg_unit_group_scratch* const grp_list_t16[] = { &grp_t16 };
static const eg_scratch_realisation grp_list_t16_host[] = { grp_t16_host };
static const struct eg_unit_group_scratch* const grp_list_u8[] = { &grp_u8 };
static const eg_scratch_realisation grp_list_u8_host[] = { grp_u8_host };
#define NULL_host NULL
/* the "host" record of a unit with a group: its entry and the realisation of each scratch entry */
#define GRP_TARGET(entry_, group_) \
    HOST_TARGET(.entry = entry_, .n_realisations = group_##_n, .realisations = group_##_realisations)
static const int32_t grp_axes_col[] = { 1 };
static const int32_t grp_axes_row[] = { 0 };
static const int32_t grp_axes_out[] = { 2 };
#define GRP_RECORD(var, membership_, phases_, n_axes_, axes_, key_, count_, max_, bytes_, n_scratch_, scratch_, bound_)                               \
    static const struct eg_unit_group var = { .struct_size = sizeof(struct eg_unit_group), .membership = membership_, .phases = phases_,       \
        .n_axes = n_axes_, .key_slot = key_, .n_scratch = n_scratch_, .count = count_, .max_size = max_, .key_bound = bound_, .scratch_bytes = bytes_,  \
        .axes = axes_, .scratch = scratch_, .order_slot = -1, .starts_slot = -1 };                                                \
    enum { var##_n = n_scratch_ };                                                                                                                      \
    __attribute__((unused)) static const eg_scratch_realisation* const var##_realisations = scratch_##_host
/* a KEY record over the unit's key slot 1 whose made planes are the LOOKUP slots 4 (order) and 5 (starts) */
#define GRP_RECORD_KEY(var, phases_, max_, bytes_, n_scratch_, scratch_)                                                                           \
    static const struct eg_unit_group var = { .struct_size = sizeof(struct eg_unit_group), .membership = EG_GROUP_KEY, .phases = phases_,       \
        .key_slot = 1, .n_scratch = n_scratch_, .max_size = max_, .key_bound = 8, .scratch_bytes = bytes_, .scratch = scratch_,                 \
        .order_slot = 4, .starts_slot = 5 };                                                \
    enum { var##_n = n_scratch_ };                                                                                                                      \
    __attribute__((unused)) static const eg_scratch_realisation* const var##_realisations = scratch_##_host
/* the slots the unit assumes distinct: x and y; x and key (both read); a UNIFORM slot (refused); slots out of order (refused) */
static const int32_t grp_distinct_xy[] = { 0, 2 };
static const int32_t grp_distinct_xk[] = { 0, 1 };
static const int32_t grp_distinct_u[] = { 0, 3 };
static const int32_t grp_distinct_unordered[] = { 2, 0 };
#define GRP_RECORD_DISTINCT(var, slots_, n_)                                                                                                       \
    static const struct eg_unit_group var = { .struct_size = sizeof(struct eg_unit_group), .membership = EG_GROUP_COUNT, .phases = 2,            \
        .n_axes = 0, .key_slot = -1, .n_scratch = 2, .count = 8, .max_size = 8, .scratch_bytes = 160, .axes = NULL, .scratch = grp_list_t8m3,   \
        .distinct_slots = slots_, .n_distinct = n_, .order_slot = -1, .starts_slot = -1 };                                                \
    enum { var##_n = 2 };                                                                                                                      \
    __attribute__((unused)) static const eg_scratch_realisation* const var##_realisations = grp_list_t8m3_host
GRP_RECORD_DISTINCT(grp_rec_distinct_xy, grp_distinct_xy, 2);
GRP_RECORD_DISTINCT(grp_rec_distinct_xk, grp_distinct_xk, 2);
GRP_RECORD_DISTINCT(grp_rec_distinct_u, grp_distinct_u, 2);
GRP_RECORD_DISTINCT(grp_rec_distinct_unordered, grp_distinct_unordered, 2);
/* accepted: one per membership kind */
GRP_RECORD(grp_rec_count, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 160, 2, grp_list_t8m3, 0);
GRP_RECORD(grp_rec_axes, EG_GROUP_AXES, 2, 1, grp_axes_col, -1, 0, 4, 32, 1, grp_list_t4, 0);
GRP_RECORD(grp_rec_axes_rt, EG_GROUP_AXES, 1, 1, grp_axes_row, -1, 0, -1, 0, 0, NULL, 0);
GRP_RECORD_KEY(grp_rec_key, 2, 16, 128, 1, grp_list_t16);
GRP_RECORD_KEY(grp_rec_key_open, 1, -1, 0, 0, NULL);
GRP_RECORD_KEY(grp_rec_key_small, 1, 3, 0, 0, NULL);
/* refused */
GRP_RECORD(grp_rec_unknown, 7, 1, 0, NULL, -1, 0, -1, 0, 0, NULL, 0);
GRP_RECORD(grp_rec_count0, EG_GROUP_COUNT, 1, 0, NULL, -1, 0, 0, 0, 0, NULL, 0);
GRP_RECORD(grp_rec_no_axis, EG_GROUP_AXES, 1, 0, NULL, -1, 0, 4, 0, 0, NULL, 0);
GRP_RECORD(grp_rec_axis_out, EG_GROUP_AXES, 1, 1, grp_axes_out, -1, 0, 4, 0, 0, NULL, 0);
GRP_RECORD(grp_rec_key_range, EG_GROUP_KEY, 1, 0, NULL, 9, 0, -1, 0, 0, NULL, 8);
GRP_RECORD(grp_rec_key_uniform, EG_GROUP_KEY, 1, 0, NULL, 3, 0, -1, 0, 0, NULL, 8);
GRP_RECORD(grp_rec_key_real, EG_GROUP_KEY, 1, 0, NULL, 0, 0, -1, 0, 0, NULL, 8);
GRP_RECORD(grp_rec_bytes, EG_GROUP_COUNT, 1, 0, NULL, -1, 8, 8, 63, 1, grp_list_t8_short, 0);
GRP_RECORD(grp_rec_total, EG_GROUP_COUNT, 1, 0, NULL, -1, 8, 8, 100, 1, grp_list_t8, 0);
GRP_RECORD(grp_rec_larger, EG_GROUP_COUNT, 1, 0, NULL, -1, 8, 8, 72, 1, grp_list_t9, 0);
GRP_RECORD(grp_rec_phases0, EG_GROUP_COUNT, 0, 0, NULL, -1, 8, 8, 0, 0, NULL, 0);
GRP_RECORD(grp_rec_alien, EG_GROUP_COUNT, 1, 0, NULL, 1, 8, 8, 0, 0, NULL, 0);
GRP_RECORD(grp_rec_key_noorder, EG_GROUP_KEY, 1, 0, NULL, 1, 0, -1, 0, 0, NULL, 8);
GRP_RECORD(grp_rec_key_bound0, EG_GROUP_KEY, 1, 0, NULL, 1, 0, -1, 0, 0, NULL, 0);
GRP_RECORD(grp_rec_alien_bound, EG_GROUP_COUNT, 1, 0, NULL, -1, 8, 8, 0, 0, NULL, 5);
static const struct eg_unit_group grp_rec_alien_order = { .struct_size = sizeof(struct eg_unit_group), .membership = EG_GROUP_COUNT, .phases = 1,
    .key_slot = -1, .count = 8, .max_size = 8, .order_slot = 4, .starts_slot = -1 };
enum { grp_rec_alien_order_n = 0 };
__attribute__((unused)) static const eg_scratch_realisation* const grp_rec_alien_order_realisations = NULL;
GRP_RECORD(grp_rec_unbounded, EG_GROUP_KEY, 1, 0, NULL, 1, 0, -1, 64, 1, grp_list_t8, 8);
GRP_RECORD(grp_rec_twice, EG_GROUP_COUNT, 1, 0, NULL, -1, 8, 8, 128, 2, grp_list_twice, 0);
GRP_RECORD(grp_rec_bad_dtype, EG_GROUP_COUNT, 1, 0, NULL, -1, 8, 8, 32, 1, grp_list_u8, 0);
GRP_RECORD(grp_rec_bound, EG_GROUP_AXES, 1, 1, grp_axes_col, -1, 0, 5, 0, 0, NULL, 0);
GRP_RECORD(grp_rec_planed, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 64, 1, grp_list_plane, 0);
GRP_RECORD(grp_rec_planed_out, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 64, 1, grp_list_plane_out, 0);
GRP_RECORD(grp_rec_planed_x, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 64, 1, grp_list_plane_x, 0);
GRP_RECORD(grp_rec_planed_int, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 32, 1, grp_list_plane_int, 0);
GRP_RECORD(grp_rec_host_plane, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 64, 1, grp_list_host_plane, 0);
GRP_RECORD(grp_rec_device_plane, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 64, 1, grp_list_device_plane, 0);
GRP_RECORD(grp_rec_plane_no_slot, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 64, 1, grp_list_plane_no_slot, 0);
GRP_RECORD(grp_rec_host_alien, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 64, 1, grp_list_host_alien, 0);
GRP_RECORD(grp_rec_device_alien, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 64, 1, grp_list_device_alien, 0);
GRP_RECORD(grp_rec_work, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 128, 2, grp_list_work, 0);
GRP_RECORD(grp_rec_work_local, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 64, 1, grp_list_work_local, 0);
GRP_RECORD(grp_rec_work_rank1, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 192, 1, grp_list_work_rank1, 0);
GRP_RECORD(grp_rec_work_kind, EG_GROUP_COUNT, 2, 0, NULL, -1, 8, 8, 64, 1, grp_list_work_kind, 0);
/* the slots of a unit with a planed scratch: x, key, y, u, and the plane eagle makes */
SLOT(slot_grp_scr, EG_ROLE_LOOKUP, "scr");
static const struct eg_unit_slot* const grp_planed_slots[] = { &slot_grp_x, &slot_grp_key, &slot_grp_y, &slot_grp_u, &slot_grp_scr };
static const struct eg_unit_body grp_planed_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 5, .slots = grp_planed_slots };
#define GRP_PLANED_UNIT(var, name_, byte, group_)                                                                                                 \
    static const struct eg_unit_meta var = { .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                  \
        .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, GRP_TARGET("grp_planed_host", group_),      \
        .body = &grp_planed_body, .launch = &grp_launch_flat, .group = &group_ }
GRP_PLANED_UNIT(unit_grp_planed, "grp_planed", 0x5b, grp_rec_planed);
GRP_PLANED_UNIT(unit_grp_planed_out, "grp_planed_out", 0x5c, grp_rec_planed_out);
GRP_PLANED_UNIT(unit_grp_planed_x, "grp_planed_x", 0x5d, grp_rec_planed_x);
GRP_PLANED_UNIT(unit_grp_planed_int, "grp_planed_int", 0x5e, grp_rec_planed_int);
GRP_PLANED_UNIT(unit_grp_host_plane, "grp_host_plane", 0xcb, grp_rec_host_plane);
/* a host entry that holds the scratch in its own text never reads the slot the runtime leaves empty */
static const struct eg_unit_meta unit_grp_device_plane = { .struct_size = sizeof(struct eg_unit_meta), .name = "grp_device_plane", .digest = DIGEST(0xcc),
    .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, GRP_TARGET("grp_count_host", grp_rec_device_plane),
    .body = &grp_planed_body, .launch = &grp_launch_flat, .group = &grp_rec_device_plane };
GRP_PLANED_UNIT(unit_grp_plane_no_slot, "grp_plane_no_slot", 0xcd, grp_rec_plane_no_slot);
GRP_PLANED_UNIT(unit_grp_host_alien, "grp_host_alien", 0xce, grp_rec_host_alien);
/* a record of the "cuda" key that holds a realisation no host door reads (the "host" record is whole) */
static const eg_scratch_realisation grp_device_alien_cuda[] = { 2 };
static const struct eg_unit_meta unit_grp_device_alien = { .struct_size = sizeof(struct eg_unit_meta), .name = "grp_device_alien",
    .digest = DIGEST(0xcf), .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64,
    CUDA_AND_HOST_TARGETS((.entry = "absent_device_entry", .n_realisations = 1, .realisations = grp_device_alien_cuda),
        (.entry = "grp_planed_host", .n_realisations = grp_rec_device_alien_n, .realisations = grp_rec_device_alien_realisations)),
    .body = &grp_planed_body, .launch = &grp_launch_flat, .group = &grp_rec_device_alien };
/* the slots of a unit with a planed scratch and a planed work array: the planed unit's, and the work plane eagle makes */
SLOT(slot_grp_wrk, EG_ROLE_LOOKUP, "wrk");
static const struct eg_unit_slot* const grp_work_slots[] = { &slot_grp_x, &slot_grp_key, &slot_grp_y, &slot_grp_u, &slot_grp_scr, &slot_grp_wrk };
static const struct eg_unit_body grp_work_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 6, .slots = grp_work_slots };
#define GRP_WORK_UNIT(var, name_, byte, group_)                                                                                                   \
    static const struct eg_unit_meta var = { .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                  \
        .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, GRP_TARGET("grp_work_host", group_),        \
        .body = &grp_work_body, .launch = &grp_launch_flat, .group = &group_ }
GRP_WORK_UNIT(unit_grp_work, "grp_work", 0x5f, grp_rec_work);
GRP_WORK_UNIT(unit_grp_work_local, "grp_work_local", 0x60, grp_rec_work_local);
GRP_WORK_UNIT(unit_grp_work_rank1, "grp_work_rank1", 0x6b, grp_rec_work_rank1);
GRP_WORK_UNIT(unit_grp_work_kind, "grp_work_kind", 0x6c, grp_rec_work_kind);
/* the slots of a KEY unit: x, key, y, u, and the order and starts planes eagle makes */
SLOT_OF(slot_grp_ord, EG_ROLE_LOOKUP, EG_DTYPE_INT32, "ord");
SLOT_OF(slot_grp_sta, EG_ROLE_LOOKUP, EG_DTYPE_INT32, "sta");
static const struct eg_unit_slot* const grp_key_slots[] = { &slot_grp_x, &slot_grp_key, &slot_grp_y, &slot_grp_u, &slot_grp_ord, &slot_grp_sta };
static const struct eg_unit_body grp_key_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = 6, .slots = grp_key_slots };
#define GRP_KEY_UNIT(var, name_, byte, group_)                                                                                                    \
    static const struct eg_unit_meta var = { .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                  \
        .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, GRP_TARGET("grp_key_host", group_),         \
        .body = &grp_key_body, .launch = &grp_launch_flat, .group = &group_ }
#define GRP_UNIT_RUN(var, name_, byte, entry_, launch_, group_)                                                                                   \
    static const struct eg_unit_meta var = { .struct_size = sizeof(struct eg_unit_meta), .name = name_, .digest = DIGEST(byte),                  \
        .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, GRP_TARGET(entry_, group_),              \
        .body = &grp_body, .launch = &launch_, .group = &group_ }
#define GRP_UNIT(var, name_, byte, launch_, group_) GRP_UNIT_RUN(var, name_, byte, "axpb_host", launch_, group_)
GRP_UNIT_RUN(unit_grp_count, "grp_count", 0x41, "grp_count_host", grp_launch_flat, grp_rec_count);
GRP_UNIT_RUN(unit_grp_axes, "grp_axes", 0x42, "grp_cols_host", grp_launch_grid, grp_rec_axes);
GRP_UNIT_RUN(unit_grp_axes_rt, "grp_axes_rt", 0x43, "grp_rows_host", grp_launch_grid, grp_rec_axes_rt);
GRP_KEY_UNIT(unit_grp_key, "grp_key", 0x44, grp_rec_key);
GRP_KEY_UNIT(unit_grp_key_open, "grp_key_open", 0x45, grp_rec_key_open);
GRP_KEY_UNIT(unit_grp_key_small, "grp_key_small", 0xc8, grp_rec_key_small);
GRP_KEY_UNIT(unit_grp_key_noorder, "grp_key_noorder", 0xc9, grp_rec_key_noorder);
GRP_UNIT(unit_grp_alien_order, "grp_alien_order", 0xca, grp_launch_flat, grp_rec_alien_order);
GRP_UNIT(unit_grp_unknown, "grp_unknown", 0x46, grp_launch_flat, grp_rec_unknown);
GRP_UNIT(unit_grp_count0, "grp_count0", 0x47, grp_launch_flat, grp_rec_count0);
GRP_UNIT(unit_grp_no_axis, "grp_no_axis", 0x48, grp_launch_grid, grp_rec_no_axis);
GRP_UNIT(unit_grp_axis_out, "grp_axis_out", 0x49, grp_launch_grid, grp_rec_axis_out);
GRP_UNIT(unit_grp_key_range, "grp_key_range", 0x4a, grp_launch_flat, grp_rec_key_range);
GRP_UNIT(unit_grp_key_uniform, "grp_key_uniform", 0x4b, grp_launch_flat, grp_rec_key_uniform);
GRP_UNIT(unit_grp_key_real, "grp_key_real", 0x4c, grp_launch_flat, grp_rec_key_real);
GRP_UNIT(unit_grp_bytes, "grp_bytes", 0x4d, grp_launch_flat, grp_rec_bytes);
GRP_UNIT(unit_grp_total, "grp_total", 0x4e, grp_launch_flat, grp_rec_total);
GRP_UNIT(unit_grp_larger, "grp_larger", 0x4f, grp_launch_flat, grp_rec_larger);
GRP_UNIT(unit_grp_phases0, "grp_phases0", 0x50, grp_launch_flat, grp_rec_phases0);
GRP_UNIT(unit_grp_alien, "grp_alien", 0x51, grp_launch_flat, grp_rec_alien);
GRP_UNIT(unit_grp_key_bound0, "grp_key_bound0", 0x6d, grp_launch_flat, grp_rec_key_bound0);
GRP_UNIT(unit_grp_alien_bound, "grp_alien_bound", 0x6e, grp_launch_flat, grp_rec_alien_bound);
GRP_UNIT(unit_grp_unbounded, "grp_unbounded", 0x52, grp_launch_flat, grp_rec_unbounded);
GRP_UNIT(unit_grp_twice, "grp_twice", 0x53, grp_launch_flat, grp_rec_twice);
GRP_UNIT(unit_grp_bad_dtype, "grp_bad_dtype", 0x54, grp_launch_flat, grp_rec_bad_dtype);
GRP_UNIT(unit_grp_bound, "grp_bound", 0x55, grp_launch_grid, grp_rec_bound);
static const struct eg_unit_meta unit_grp_boxed = { .struct_size = sizeof(struct eg_unit_meta), .name = "grp_boxed", .digest = DIGEST(0x56),
    .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64,
    HOST_TARGET(.entry = "axpb_host", .box = &grp_box, .n_realisations = grp_rec_count_n, .realisations = grp_rec_count_realisations),
    .body = &grp_body, .launch = &grp_launch_flat, .group = &grp_rec_count };
GRP_UNIT_RUN(unit_grp_distinct, "grp_distinct", 0x57, "grp_count_host", grp_launch_flat, grp_rec_distinct_xy);
GRP_UNIT_RUN(unit_grp_distinct_reads, "grp_distinct_reads", 0x58, "grp_count_host", grp_launch_flat, grp_rec_distinct_xk);
GRP_UNIT(unit_grp_distinct_uniform, "grp_distinct_uniform", 0x59, grp_launch_flat, grp_rec_distinct_u);
GRP_UNIT(unit_grp_distinct_unordered, "grp_distinct_unordered", 0x5a, grp_launch_flat, grp_rec_distinct_unordered);

/* units that break one rule of the record each: a cell, a dispatch with a non-zero reserved member; a record whose realisation count
 * differs from the scratch; steps_reverse rows on a unit with no finish; targets stated and not given; a cuda record alone */
static const struct eg_unit_cell cell_reserved = { .struct_size = sizeof(struct eg_unit_cell), .op = EG_REDUCE_MIN, .internal = 0,
                                                   .columns = 1, .slots = cell_tot_slots, .name = "tot", .reserved0 = 1 };
static const struct eg_unit_cell* const cell_reserved_list[] = { &cell_reserved };
static const struct eg_unit_body cell_reserved_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL,
    .n_slots = 3, .n_cells = 1, .cell_row = 4, .slots = cells_slots, .cells = cell_reserved_list };
static const struct eg_unit_meta unit_cell_reserved = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "cell_reserved", .digest = DIGEST(0x71), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "cells_host"),
    .body = &cell_reserved_body, .launch = &launch };
static const struct eg_unit_dispatch disp_reserved = { .struct_size = sizeof(struct eg_unit_dispatch), .strategy = EG_DISPATCH_SEGMENTED,
    .mix_slot = -1, .class_slot = 1, .stale_slot = -1, .offsets_slot = -1, .classify = NULL, .name = "sg", .k = 2, .reserved1 = 1 };
static const struct eg_unit_dispatch* const disp_reserved_list[] = { &disp_reserved };
SEG_BODY(dispatch_reserved_body, sg_cls_slots, 2, disp_reserved_list);
static const struct eg_unit_meta unit_dispatch_reserved = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "dispatch_reserved", .digest = DIGEST(0x72), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "sg_cls_host"),
    .body = &dispatch_reserved_body, .launch = &launch };
static const struct eg_unit_meta unit_realisation_count = { .struct_size = sizeof(struct eg_unit_meta), .name = "realisation_count",
    .digest = DIGEST(0x73), .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64,
    HOST_TARGET(.entry = "grp_planed_host", .n_realisations = grp_rec_device_alien_n + 1, .realisations = grp_rec_device_alien_realisations),
    .body = &grp_planed_body, .launch = &grp_launch_flat, .group = &grp_rec_device_alien };
static const struct eg_unit_steps_table steps_without_finish = { .struct_size = sizeof(struct eg_unit_steps_table) };
static const struct eg_unit_meta unit_steps_without_finish = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "steps_without_finish", .digest = DIGEST(0x74), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, HOST_TARGET(.entry = "axpb_host", .steps_reverse = &steps_without_finish),
    .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_targets_missing = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "targets_missing", .digest = DIGEST(0x75), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .address_bytes = EG_TEST_ADDRESS_BYTES, .n_targets = 1, .targets = NULL,
    .body = &body, .launch = &launch };
static const struct eg_unit_meta unit_cuda_only = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "cuda_only", .digest = DIGEST(0x76), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, CUDA_TARGET(.entry = "axpb_device", IMAGE_FACTS("axpb__image", "axpb__image_size", EG_FACT_IMAGE_FORMAT_PTX)),
    .body = &body, .launch = &launch };
/* an address width other than the library's stated for a unit with no host entry */
static const struct eg_unit_meta unit_cuda_only_width = {
    .struct_size = sizeof(struct eg_unit_meta), .name = "cuda_only_width", .digest = DIGEST(0x77), .pattern = EG_PATTERN_PURE,
    .precision = EG_PRECISION_FLOAT64, .address_bytes = 12 - EG_TEST_ADDRESS_BYTES, .n_targets = 1,
    .targets = (const struct eg_unit_target* const[]){ EG_TEST_HOST_RECORD(.entry = NULL) },
    .body = &body, .launch = &launch };

static const struct eg_unit_meta* const units[] = { &unit_axpb, &unit_wait,
    &unit_tick, &unit_spans, &unit_prefixsum, &unit_widesum, &unit_mix2,
    &unit_split, &unit_count1, &unit_count3, &unit_count1a, &unit_count3a,
    &unit_countA, &unit_countAa, &unit_vecs, &unit_count1i, &unit_count1ia,
    &unit_count1e, &unit_samples, &unit_samples_unchecked, &unit_samples_stray,
    &unit_samples64, &unit_unif, &unit_unif32, &unit_prefix, &unit_count1g,
    &unit_widemul, &unit_gathb, &unit_gatha, &unit_gathn, &unit_gath18,
    &unit_boxed, &unit_boxbad, &unit_shr, &unit_cells, &unit_keyed,
    &unit_cellpos, &unit_keyedbad, &unit_cellsum, &unit_axpb_cards,
    &unit_axpb_badflag, &unit_axpb_launch_size, &unit_axpb_derived_reserved,
    &unit_axpb_stage_reserved, &unit_axpb_cuda_ignored, &unit_axpb_two_hosts,
    &unit_axpb_address_bytes, &unit_axpb_address_width, &unit_axpb_address_16,
    &unit_cell_reserved, &unit_vecs_nn_other, &unit_vecs_idx64,
    &unit_dispatch_reserved, &unit_realisation_count,
    &unit_steps_without_finish, &unit_targets_missing, &unit_cuda_only,
    &unit_cuda_only_width, &unit_axpb_host_folds, &unit_axpb_host_fact, &unit_axpb_rows, &unit_axpb_huge, &unit_axpb_scratch_other, &unit_axpb_scratch_none, &unit_axpb_scratch_text, &unit_axpb_scratch_negative, &unit_axpb_scratch_unexported, &unit_axpb_scratch_code, &unit_axpb_scratch_narrow, &unit_axpb_scratch_entryless, &unit_axpb_frame_large, &unit_axpb_frame_none, &unit_axpb_frame_negative, &unit_axpb_frame_huge,
    &unit_axpb_host_size, &unit_sg_cls, &unit_sg_k0, &unit_sg_k1, &unit_sgf,
    &unit_sgr_k0, &unit_sgr_k1, &unit_sgm_k0, &unit_sgm_k1, &unit_sgv_k0,
    &unit_sgv_k1, &unit_whs, &unit_whsr, &unit_whonce, &unit_whfill,
    &unit_whnone, &unit_whbig, &unit_whb, &unit_whi, &unit_whv, &unit_whvbad,
    &unit_whbi, &unit_sgw_k0, &unit_sgw_k1, &unit_sgx_k0, &unit_sgx_k1,
    &unit_dg_k0, &unit_dg_k1, &unit_dg_sweep, &unit_dgf, &unit_dgs_k0,
    &unit_dgs_k1, &unit_dgs_sweep, &unit_badbranch_k0, &unit_badgrid_k0,
    &unit_badgrid_sweep, &unit_badsplit_k0, &unit_badsplit_cls, &unit_badbox_k0,
    &unit_badbox_cls, &unit_badrun_k0, &unit_badrun_cls, &unit_badkeys_k0,
    &unit_badkeys_cls, &unit_badteamcell, &unit_sga_cls, &unit_sga_k0,
    &unit_sga_k1, &unit_sga_rare, &unit_sga_even, &unit_sga_scalar,
    &unit_sga_heavy, &unit_sga_unpriced, &unit_sga_staged, &unit_auto_nocls,
    &unit_auto_nobr, &unit_auto_sweep, &unit_auto_nocost, &unit_auto_group,
    &unit_auto_steps, &unit_auto_k3, &unit_vecw, &unit_vecr, &unit_vecsplit,
    &unit_oncea, &unit_onceb, &unit_oncesplit, &unit_oncebad, &unit_onceflag,
    &unit_keysb, &unit_keyssplit, &unit_keysbad, &unit_keysteam, &unit_winw,
    &unit_winr, &unit_winsplit, &unit_winfill, &unit_win64, &unit_partw,
    &unit_partr, &unit_bsplit, &unit_bsplit64, &unit_actrow, &unit_gathl,
    &unit_gathls, &unit_scat, &unit_scatp, &unit_scat_badshape,
    &unit_scat_badrole, &unit_scat_badslot, &unit_scat_badindex, &unit_winners,
    &unit_count1_counter_other, &unit_count1_mask64, &unit_count1_limit64,
    &unit_ax_all, &unit_ax_uniform, &unit_ax_badslot, &unit_ax_noaxis,
    &unit_ax_nolabels, &unit_ax_noextents, &unit_ax_twice, &unit_grp_count,
    &unit_grp_axes, &unit_grp_axes_rt, &unit_grp_key, &unit_grp_key_open,
    &unit_grp_unknown, &unit_grp_count0, &unit_grp_no_axis, &unit_grp_axis_out,
    &unit_grp_key_range, &unit_grp_key_uniform, &unit_grp_key_real,
    &unit_grp_bytes, &unit_grp_total, &unit_grp_larger, &unit_grp_phases0,
    &unit_grp_alien, &unit_grp_unbounded, &unit_grp_twice, &unit_grp_bad_dtype,
    &unit_grp_bound, &unit_grp_boxed, &unit_grp_distinct,
    &unit_grp_distinct_reads, &unit_grp_distinct_uniform,
    &unit_grp_distinct_unordered, &unit_grp_planed, &unit_grp_planed_out,
    &unit_grp_planed_x, &unit_grp_planed_int, &unit_grp_work,
    &unit_grp_work_local, &unit_grp_work_rank1, &unit_grp_work_kind,
    &unit_grp_key_bound0, &unit_grp_alien_bound, &unit_grp_key_small,
    &unit_grp_key_noorder, &unit_grp_alien_order, &unit_grp_host_plane,
    &unit_grp_device_plane, &unit_grp_plane_no_slot, &unit_grp_host_alien,
    &unit_grp_device_alien };

static const struct eg_library_meta library = {
    .struct_size = sizeof(struct eg_library_meta),
#if FIXTURE_BLOCK == 4
    .schema_major = EG_META_SCHEMA_MAJOR + 1u,
#else
    .schema_major = EG_META_SCHEMA_MAJOR,
#endif
#if FIXTURE_BLOCK == 5
    .reserved0 = 1u,
#endif
    .n_units = sizeof(units) / sizeof(units[0]),
    .units = units,
};

const struct eg_library_meta* eg_unit_library_meta(void) { return &library; }
