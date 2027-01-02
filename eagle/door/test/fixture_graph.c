// SPDX-License-Identifier: Apache-2.0
/*
 * A unit library for eg_graph_reverse with gradients known in closed form. Each
 * primal has a vjp unit whose derived record links its slots to the primal's:
 *
 *   0 scale   y = w * x        (x per sample, w a one-cell shared parameter
 * plane)   1 scale_vjp 2 square  o = a * a 3 square_vjp 4 mul2    o = a * b 5
 * mul2_vjp 6 uscale  y = k * x        (k a by-value uniform) 7 uscale_vjp
 * (reduced GRAD of the uniform) 10 fan     v[c] = (c + 1) x  (a width-3 vector
 * plane out)                         11 fan_vjp 12 norm2   o = sum_c v[c]^2
 * (the vector plane in)                                13 norm2_vjp 15
 * scale_scatter_vjp   scale's vjp with bar_x a zeroed PLANE_OUT slot: a
 * cross-sample scatter-add feeds the gradient of x 14 tick    c[i] -= 1 (an
 * int32 per-sample counter plane in place; a loop's stop, no gradient) 8
 * scale_tape_vjp   scale's vjp reading a tape row (a link a graph vjp does not
 * take) 9 scale_open_vjp   scale's vjp with a slot no link names 18
 * scale_vjp_comp  scale's vjp whose bar_w is a zeroed PLANE_OUT slot summed
 * over samples with Kahan compensation: a companion plane eagle makes, folded
 * after the launch 19 cscale  y = (c + 1) * x  (c a uint32 one-cell plane: a
 * WHILE's counter)             20 cscale_vjp (c bound by a VALUE link: no
 * adjoint) 21 kadd  acc[key[i]] += x[i] (key an int32 per-sample plane, acc a
 * zeroed PLANE_OUT slot summed with Kahan compensation: a companion plane eagle
 * makes, folded after the launch) 22 kadd_vjp  bar_x[i] = bar_acc[key[i]] (key
 * bound by a VALUE link) 16 iscale  y = n * x        (n an int32 per-sample
 * plane read by the kernel)          17 iscale_vjp (n bound by a VALUE link: no
 * adjoint)
 * 23 kadd_plain  kadd without a companion (a WHILE body takes it) 24
 * kadd_plain_vjp 25 kadd_two  acc[key[i]] += x[i] and acc2[key[i]] += 2 x[i],
 * two accumulate slots a caller may bind to one plane 26 kadd_two_vjp
 * 27 mscale  y = 2 x for the samples whose mask t is clear, else y untouched
 * 28 mscale_vjp  bar_x = 2 bar_y (0 for a masked sample), kept (ADJOINT_OUT of
 * y) zeroed where mscale stored 29 mscale_open_vjp  mscale_vjp without kept
 * 30 kset  y[key[i]] = 2 x[i] for key[i] >= 0, y a PLANE_OUT slot that is not
 * zeroed 31 kset_vjp  bar_x[i] = 2 bar_y[key[i]], kept zeroed at the keys
 * 32 retire  (finishing, steps 1) for a sample whose mask is clear: left -= 1, and the mask is set
 * once left <= 0
 * 33 kset_split_vjp  kset_vjp as a split unit: stage ksw 34 ksw  claims each
 * element for the lowest sample whose value has the bits of the element as kset
 * left it (FINISHED), into eagle's winner plane "win" 35 ksb  bar_x[i] = 2
 * bar_y[key[i]] for the sample that won its element, else 0; kept zeroed at the
 * keys 36 sset  y[map[t]] = 2 x[map[t]] for the first count positions t of an
 * index set (map, count: lookups of its own) 37 sset_vjp  bar_x[map[t]] = 2
 * bar_y[map[t]], kept zeroed at the listed samples; its set slots are the
 * launch's own 38 sset_plain_vjp  sset_vjp that reads no set
 *
 * Slots of scale: x, w, y. vjp of scale: x, w, bar_y, bar_x, bar_w.
 */
#include "eagle/door/eg_door.h"
#include "eagle/door/eg_unit_meta.h"
#include "target_rows.h"

#include <stdint.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

struct handle {
    void* data;
    uint64_t samples;
    uint64_t stride;
    int32_t device_type;
    int32_t device_id;
};

#define H(i) ((double*)((const struct handle*)params[i])->data)

/* A (components, n) plane through its 40-byte mirror. */
struct mirror {
    double* data;
    uint64_t samples, comp_stride, sample_stride;
    int32_t device_type, device_id;
};
#define V(i, c, s) (((const struct mirror*)params[i])->data[(c) * ((const struct mirror*)params[i])->comp_stride + (s)])
#define WIDTH 3

EXPORT void scale_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void scale_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void square_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void square_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void mul2_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void mul2_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void uscale_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void uscale_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void fan_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void fan_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void norm2_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void norm2_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void tick_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void cscale_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void cscale_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void iscale_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void sset_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void sset_vjp_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void sset_plain_vjp_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void mscale_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void mscale_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void mscale_open_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void kset_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void kset_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void retire_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void ksw_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void ksb_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void iscale_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void scale_vjp_comp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void scale_vjp_comp_fold_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void kadd_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void kadd_fold_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void kadd_vjp_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void kadd_plain_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void kadd_two_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT void kadd_two_vjp_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch);
EXPORT const struct eg_library_meta* eg_unit_library_meta(void);

/* slots: x, w, y */
EG_TEST_HOST_SCRATCH_EXPORT(scale_host, 0)
void scale_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) H(2)[i] = H(1)[0] * H(0)[i];
}
/* slots: x, w, bar_y, bar_x, bar_w (zeroed PLANE_OUT: the running Kahan sum), bar_w_c (its companion: the running compensation). One call sums its samples in order. */
EG_TEST_HOST_SCRATCH_EXPORT(scale_vjp_comp_host, 0)
void scale_vjp_comp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    double sum = H(4)[0], c = H(5)[0];
    for (int64_t i = base; i < base + count; ++i) {
        H(3)[i] = H(1)[0] * H(2)[i];
        const double term = H(0)[i] * H(2)[i] - c, t = sum + term;
        c = (t - sum) - term;
        sum = t;
    }
    H(4)[0] = sum;
    H(5)[0] = c;
}
/* the fold after the launch: the sum minus its compensation, over the elements of the target */
EG_TEST_HOST_SCRATCH_EXPORT(scale_vjp_comp_fold_host, 0)
void scale_vjp_comp_fold_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) H(4)[i] -= H(5)[i];
}
/* slots: x, key (int32), acc (the running sum per key), acc_c (its companion:
 * the running compensation). One call sums its samples in order. */
EG_TEST_HOST_SCRATCH_EXPORT(kadd_host, 0)
void kadd_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        const int32_t k
            = ((const int32_t*)((const struct handle*)params[1])->data)[i];
        const double term = H(0)[i] - H(3)[k], t = H(2)[k] + term;
        H(3)[k] = (t - H(2)[k]) - term;
        H(2)[k] = t;
    }
}
/* the fold after the launch: the sum minus its compensation, which restarts at
 * zero */
EG_TEST_HOST_SCRATCH_EXPORT(kadd_fold_host, 0)
void kadd_fold_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        H(2)[i] -= H(3)[i];
        H(3)[i] = 0.0;
    }
}
/* slots: key (int32), bar_acc, bar_x */
EG_TEST_HOST_SCRATCH_EXPORT(kadd_vjp_host, 0)
void kadd_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i)
        H(2)
        [i] = H(
            1)[((const int32_t*)((const struct handle*)params[0])->data)[i]];
}
#define KEY(i, at)                                                             \
    (((const int32_t*)((const struct handle*)params[i])->data)[at])
/* slots: x, key (int32), acc. One call adds its samples in order. */
EG_TEST_HOST_SCRATCH_EXPORT(kadd_plain_host, 0)
void kadd_plain_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i)
        H(2)[KEY(1, i)] += H(0)[i];
}
/* slots: x, key (int32), acc, acc2 */
EG_TEST_HOST_SCRATCH_EXPORT(kadd_two_host, 0)
void kadd_two_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        H(2)[KEY(1, i)] += H(0)[i];
        H(3)[KEY(1, i)] += 2.0 * H(0)[i];
    }
}
/* slots: key (int32), bar_acc, bar_acc2, bar_x */
EG_TEST_HOST_SCRATCH_EXPORT(kadd_two_vjp_host, 0)
void kadd_two_vjp_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i)
        H(3)[i] = H(1)[KEY(0, i)] + 2.0 * H(2)[KEY(0, i)];
}
/* slots: x, c (uint32 cell), y */
EG_TEST_HOST_SCRATCH_EXPORT(cscale_host, 0)
void cscale_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) H(2)[i] = (double)(*(const uint32_t*)((const struct handle*)params[1])->data + 1u) * H(0)[i];
}
/* slots: c (uint32 cell), bar_y, bar_x */
EG_TEST_HOST_SCRATCH_EXPORT(cscale_vjp_host, 0)
void cscale_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) H(2)[i] = (double)(*(const uint32_t*)((const struct handle*)params[0])->data + 1u) * H(1)[i];
}
/* slots: x, n (int32), y */
EG_TEST_HOST_SCRATCH_EXPORT(iscale_host, 0)
void iscale_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) H(2)[i] = (double)((const int32_t*)((const struct handle*)params[1])->data)[i] * H(0)[i];
}
/* slots: n (int32), bar_y, bar_x */
EG_TEST_HOST_SCRATCH_EXPORT(iscale_vjp_host, 0)
void iscale_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) H(2)[i] = (double)((const int32_t*)((const struct handle*)params[0])->data)[i] * H(1)[i];
}
#define I32(i) ((int32_t*)((const struct handle*)params[i])->data)
#define MASK(i) ((uint8_t*)((const struct handle*)params[i])->data)
/* slots: x, t, y */
EG_TEST_HOST_SCRATCH_EXPORT(mscale_host, 0)
void mscale_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i)
        if (!MASK(1)[i]) H(2)[i] = 2.0 * H(0)[i];
}
/* slots: t, bar_y, bar_x, kept */
EG_TEST_HOST_SCRATCH_EXPORT(mscale_vjp_host, 0)
void mscale_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        H(2)[i] = MASK(0)[i] ? 0.0 : 2.0 * H(1)[i];
        if (!MASK(0)[i]) H(3)[i] = 0.0;
    }
}
/* slots: t, bar_y, bar_x */
EG_TEST_HOST_SCRATCH_EXPORT(mscale_open_vjp_host, 0)
void mscale_open_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) H(2)[i] = MASK(0)[i] ? 0.0 : 2.0 * H(1)[i];
}
/* The write contract of the fault cell of a checked unit: claim cell 0 (the
 * violated slot) with one atomic compare-and-swap from -1, and only the winner
 * writes the index. */
static void claim(void* cells, int64_t slot, int64_t index)
{
    int64_t* cell     = cells;
    int64_t unclaimed = -1;
    if (__atomic_compare_exchange_n(
            &cell[0], &unclaimed, slot, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        __atomic_store_n(&cell[1], index, __ATOMIC_RELEASE);
}
#define SAMPLE(i) ((int64_t)((const struct handle*)params[i])->samples)
/* slots: x, y, map, count, fault; the entry maps the positions of the set to
 * samples itself, and a sample outside the plane it names skips and is claimed in
 * the fault cell */
EG_TEST_HOST_SCRATCH_EXPORT(sset_host, 0)
void sset_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    (void)n;
    for (int64_t t = base; t < base + count; ++t) {
        const int64_t i = I32(2)[t];
        if (i < 0 || i >= SAMPLE(0)) {
            claim(((const struct handle*)params[4])->data, 0, i);
            continue;
        }
        H(1)[i] = 2.0 * H(0)[i];
    }
}
/* slots: bar_y, bar_x, kept, map, count, fault */
EG_TEST_HOST_SCRATCH_EXPORT(sset_vjp_host, 0)
void sset_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    (void)n;
    for (int64_t t = base; t < base + count; ++t) {
        const int64_t i = I32(3)[t];
        if (i < 0 || i >= SAMPLE(0)) {
            claim(((const struct handle*)params[5])->data, 0, i);
            continue;
        }
        H(1)[i] = 2.0 * H(0)[i];
        H(2)[i] = 0.0;
    }
}
/* slots: bar_y, bar_x, kept */
EG_TEST_HOST_SCRATCH_EXPORT(sset_plain_vjp_host, 0)
void sset_plain_vjp_host(
    void* const* params, int64_t base, int64_t count, int64_t n, void* scratch)
{
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        H(1)[i] = 2.0 * H(0)[i];
        H(2)[i] = 0.0;
    }
}
/* slots: x, key, y */
EG_TEST_HOST_SCRATCH_EXPORT(kset_host, 0)
void kset_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i)
        if (I32(1)[i] >= 0) H(2)[I32(1)[i]] = 2.0 * H(0)[i];
}
/* slots: key, bar_y, bar_x, kept */
EG_TEST_HOST_SCRATCH_EXPORT(kset_vjp_host, 0)
void kset_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        const int32_t k = I32(0)[i];
        H(2)[i] = k >= 0 ? 2.0 * H(1)[k] : 0.0;
        if (k >= 0) H(3)[k] = 0.0;
    }
}
/* slots: left, t, finished */
EG_TEST_HOST_SCRATCH_EXPORT(retire_host, 0)
void retire_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    eg_test_address* finished = (eg_test_address*)((const struct handle*)params[2])->data;
    for (int64_t i = base; i < base + count; ++i)
        if (!MASK(1)[i] && (H(0)[i] -= 1.0) <= 0.0) {
            MASK(1)[i] = 1;
            __atomic_fetch_add(finished, 1u, __ATOMIC_RELAXED);
        }
}
static int same_bits(double a, double b) { return memcmp(&a, &b, sizeof(a)) == 0; }
/* stage ksw, slots: key, x, y (as kset left it), win; win holds the lowest sample that claimed the element, unsigned, all ones before */
EG_TEST_HOST_SCRATCH_EXPORT(ksw_host, 0)
void ksw_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        const int32_t k = I32(0)[i];
        if (k >= 0 && same_bits(2.0 * H(1)[i], H(2)[k]) && (uint32_t)I32(3)[k] > (uint32_t)i) I32(3)[k] = (int32_t)i;
    }
}
/* stage ksb, slots: key, win, bar_y, bar_x, kept */
EG_TEST_HOST_SCRATCH_EXPORT(ksb_host, 0)
void ksb_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        const int32_t k = I32(0)[i];
        H(3)[i] = k >= 0 && I32(1)[k] == (int32_t)i ? 2.0 * H(2)[k] : 0.0;
        if (k >= 0) H(4)[k] = 0.0;
    }
}
/* slots: x, w, bar_y, bar_x, bar_w */
EG_TEST_HOST_SCRATCH_EXPORT(scale_vjp_host, 0)
void scale_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        H(3)[i] = H(1)[0] * H(2)[i];
        H(4)[i] = H(0)[i] * H(2)[i];
    }
}
/* slots: a, o */
EG_TEST_HOST_SCRATCH_EXPORT(square_host, 0)
void square_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) H(1)[i] = H(0)[i] * H(0)[i];
}
/* slots: a, bar_o, bar_a */
EG_TEST_HOST_SCRATCH_EXPORT(square_vjp_host, 0)
void square_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) H(2)[i] = 2.0 * H(0)[i] * H(1)[i];
}
/* slots: a, b, o */
EG_TEST_HOST_SCRATCH_EXPORT(mul2_host, 0)
void mul2_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) H(2)[i] = H(0)[i] * H(1)[i];
}
/* slots: a, b, bar_o, bar_a, bar_b */
EG_TEST_HOST_SCRATCH_EXPORT(mul2_vjp_host, 0)
void mul2_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        H(3)[i] = H(1)[i] * H(2)[i];
        H(4)[i] = H(0)[i] * H(2)[i];
    }
}
/* slots: x, k (uniform), y */
EG_TEST_HOST_SCRATCH_EXPORT(uscale_host, 0)
void uscale_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) H(2)[i] = *(const double*)params[1] * H(0)[i];
}
/* slots: x, k (uniform), bar_y, bar_x, bar_k */
EG_TEST_HOST_SCRATCH_EXPORT(uscale_vjp_host, 0)
void uscale_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        H(3)[i] = *(const double*)params[1] * H(2)[i];
        H(4)[i] = H(0)[i] * H(2)[i];
    }
}

/* slots: x, v */
EG_TEST_HOST_SCRATCH_EXPORT(fan_host, 0)
void fan_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i)
        for (int c = 0; c < WIDTH; ++c) V(1, c, i) = (c + 1) * H(0)[i];
}
/* slots: bar_v, bar_x */
EG_TEST_HOST_SCRATCH_EXPORT(fan_vjp_host, 0)
void fan_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        double g = 0.0;
        for (int c = 0; c < WIDTH; ++c) g += (c + 1) * V(0, c, i);
        H(1)[i] = g;
    }
}
/* slots: v, o */
EG_TEST_HOST_SCRATCH_EXPORT(norm2_host, 0)
void norm2_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i) {
        double t = 0.0;
        for (int c = 0; c < WIDTH; ++c) t += V(0, c, i) * V(0, c, i);
        H(1)[i] = t;
    }
}
/* slots: v, bar_o, bar_v */
EG_TEST_HOST_SCRATCH_EXPORT(norm2_vjp_host, 0)
void norm2_vjp_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    for (int64_t i = base; i < base + count; ++i)
        for (int c = 0; c < WIDTH; ++c) V(2, c, i) = 2.0 * V(0, c, i) * H(1)[i];
}

/* slots: c (int32) */
EG_TEST_HOST_SCRATCH_EXPORT(tick_host, 0)
void tick_host(void* const* params, int64_t base, int64_t count, int64_t n, void* scratch) {
    (void)scratch;
    (void)n;
    int32_t* c = (int32_t*)((const struct handle*)params[0])->data;
    for (int64_t i = base; i < base + count; ++i) c[i] -= 1;
}

EXPORT extern const uint64_t eagle_layout_sizes[5];
const uint64_t eagle_layout_sizes[5] = { 40, sizeof(struct handle), 32, 4, 3 * sizeof(int64_t) };

#define SLOT_F(var, role_, name_, flags_)                                                                         \
    static const struct eg_unit_slot var = { .struct_size = sizeof(struct eg_unit_slot), .flags = flags_,        \
                                             .role = role_, .dtype = EG_DTYPE_REAL, .rank = 0, .like_slot = -1,  \
                                             .n_gather = 0, .shape = NULL, .gather = NULL, .name = name_ }
#define SLOT(var, role_, name_) SLOT_F(var, role_, name_, 0)
SLOT(s_x, EG_ROLE_PLANE_IN, "x");
SLOT(s_a, EG_ROLE_PLANE_IN, "a");
SLOT(s_b, EG_ROLE_PLANE_IN, "b");
SLOT_F(s_w, EG_ROLE_LOOKUP, "w", EG_SLOT_PARAM_PLANE | EG_SLOT_SHARED);
SLOT(s_k, EG_ROLE_UNIFORM, "k");
SLOT(s_y, EG_ROLE_OUT, "y");
SLOT(s_o, EG_ROLE_OUT, "o");
SLOT(s_bar_y, EG_ROLE_PLANE_IN, "bar_y");
SLOT(s_bar_o, EG_ROLE_PLANE_IN, "bar_o");
SLOT(s_bar_x, EG_ROLE_OUT, "bar_x");
SLOT(s_bar_a, EG_ROLE_OUT, "bar_a");
SLOT(s_bar_b, EG_ROLE_OUT, "bar_b");
SLOT(s_bar_w, EG_ROLE_OUT, "bar_w");
SLOT(s_bar_k, EG_ROLE_OUT, "bar_k");
static const struct eg_unit_slot s_c = { .struct_size = sizeof(struct eg_unit_slot), .flags = 0, .role = EG_ROLE_MUTABLE, .dtype = EG_DTYPE_INT32,
                                         .rank = 0, .like_slot = -1, .n_gather = 0, .shape = NULL, .gather = NULL, .name = "c" };
static const struct eg_unit_slot s_n = { .struct_size = sizeof(struct eg_unit_slot), .flags = 0, .role = EG_ROLE_PLANE_IN, .dtype = EG_DTYPE_INT32,
                                        .rank = 0, .like_slot = -1, .n_gather = 0, .shape = NULL, .gather = NULL, .name = "n" };
static const struct eg_unit_slot s_cnt = { .struct_size = sizeof(struct eg_unit_slot), .flags = EG_SLOT_SHARED, .role = EG_ROLE_LOOKUP, .dtype = EG_DTYPE_UINT32,
                                           .rank = 0, .like_slot = -1, .n_gather = 0, .shape = NULL, .gather = NULL, .name = "c" };
static const struct eg_unit_slot s_bar_w_acc = { .struct_size = sizeof(struct eg_unit_slot), .flags = EG_SLOT_ZEROED, .role = EG_ROLE_PLANE_OUT, .dtype = EG_DTYPE_REAL,
                                                 .rank = 0, .like_slot = -1, .n_gather = 0, .shape = NULL, .gather = NULL, .name = "bar_w" };
static const struct eg_unit_slot s_bar_w_c = { .struct_size = sizeof(struct eg_unit_slot), .flags = EG_SLOT_ZEROED, .role = EG_ROLE_PLANE_OUT, .dtype = EG_DTYPE_REAL,
                                               .rank = 0, .like_slot = -1, .n_gather = 0, .shape = NULL, .gather = NULL, .name = "bar_w_c" };
static const struct eg_unit_slot s_bar_x_acc = { .struct_size = sizeof(struct eg_unit_slot), .flags = EG_SLOT_ZEROED, .role = EG_ROLE_PLANE_OUT, .dtype = EG_DTYPE_REAL,
                                                 .rank = 0, .like_slot = -1, .n_gather = 0, .shape = NULL, .gather = NULL, .name = "bar_x" };
static const struct eg_unit_slot s_key
    = { .struct_size = sizeof(struct eg_unit_slot),
          .flags     = 0,
          .role      = EG_ROLE_PLANE_IN,
          .dtype     = EG_DTYPE_INT32,
          .rank      = 0,
          .like_slot = -1,
          .n_gather  = 0,
          .shape     = NULL,
          .gather    = NULL,
          .name      = "key" };
SLOT_F(s_acc, EG_ROLE_PLANE_OUT, "acc", EG_SLOT_ZEROED);
SLOT_F(s_acc_c, EG_ROLE_PLANE_OUT, "acc_c", EG_SLOT_ZEROED);
SLOT_F(s_bar_acc, EG_ROLE_LOOKUP, "bar_acc", EG_SLOT_SHARED);
SLOT_F(s_acc2, EG_ROLE_PLANE_OUT, "acc2", EG_SLOT_ZEROED);
SLOT_F(s_bar_acc2, EG_ROLE_LOOKUP, "bar_acc2", EG_SLOT_SHARED);
static const int64_t width_shape[] = { 3 };
#define SLOT_V(var, role_, name_)                                                                                 \
    static const struct eg_unit_slot var = { .struct_size = sizeof(struct eg_unit_slot), .flags = 0,             \
                                             .role = role_, .dtype = EG_DTYPE_REAL, .rank = 1, .like_slot = -1,  \
                                             .n_gather = 0, .shape = width_shape, .gather = NULL, .name = name_ }
SLOT_V(s_v_out, EG_ROLE_OUT, "v");
SLOT_V(s_v_in, EG_ROLE_PLANE_IN, "v");
SLOT_V(s_bar_v_in, EG_ROLE_PLANE_IN, "bar_v");
SLOT_V(s_bar_v_out, EG_ROLE_OUT, "bar_v");

static const struct eg_unit_slot* const scale_slots[] = { &s_x, &s_w, &s_y };
static const struct eg_unit_slot* const scale_vjp_slots[] = { &s_x, &s_w, &s_bar_y, &s_bar_x, &s_bar_w };
static const struct eg_unit_slot* const square_slots[] = { &s_a, &s_o };
static const struct eg_unit_slot* const square_vjp_slots[] = { &s_a, &s_bar_o, &s_bar_a };
static const struct eg_unit_slot* const mul2_slots[] = { &s_a, &s_b, &s_o };
static const struct eg_unit_slot* const mul2_vjp_slots[] = { &s_a, &s_b, &s_bar_o, &s_bar_a, &s_bar_b };
static const struct eg_unit_slot* const uscale_slots[] = { &s_x, &s_k, &s_y };
static const struct eg_unit_slot* const uscale_vjp_slots[] = { &s_x, &s_k, &s_bar_y, &s_bar_x, &s_bar_k };

static const struct eg_unit_slot* const fan_slots[] = { &s_x, &s_v_out };
static const struct eg_unit_slot* const fan_vjp_slots[] = { &s_bar_v_in, &s_bar_x };
static const struct eg_unit_slot* const norm2_slots[] = { &s_v_in, &s_o };
static const struct eg_unit_slot* const norm2_vjp_slots[] = { &s_v_in, &s_bar_o, &s_bar_v_out };
static const struct eg_unit_slot* const tick_slots[] = { &s_c };
static const struct eg_unit_slot* const scale_scatter_vjp_slots[] = { &s_x, &s_w, &s_bar_y, &s_bar_x_acc, &s_bar_w };

#define BODY(var, slots_, n_) \
    static const struct eg_unit_body var = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_SAMPLE_LOCAL, .n_slots = n_, .slots = slots_ }
static const struct eg_unit_slot* const iscale_slots[] = { &s_x, &s_n, &s_y };
static const struct eg_unit_slot* const iscale_vjp_slots[] = { &s_n, &s_bar_y, &s_bar_x };
#define SLOT_T(var, role_, dtype_, name_)                                                                        \
    static const struct eg_unit_slot var = { .struct_size = sizeof(struct eg_unit_slot), .flags = 0, .role = role_, \
                                             .dtype = dtype_, .rank = 0, .like_slot = -1, .n_gather = 0,         \
                                             .shape = NULL, .gather = NULL, .name = name_ }
SLOT_T(s_t, EG_ROLE_TERMINATED, EG_DTYPE_BOOL, "t");
SLOT(s_left, EG_ROLE_MUTABLE, "left");
SLOT_T(s_at, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, "key");
SLOT(s_kept, EG_ROLE_OUT, "kept");
SLOT(s_ky, EG_ROLE_PLANE_OUT, "y");
SLOT(s_kbar, EG_ROLE_LOOKUP, "bar_y");
SLOT(s_kkept, EG_ROLE_PLANE_OUT, "kept");
SLOT_T(s_map, EG_ROLE_LOOKUP, EG_DTYPE_INT32, "active_map");
SLOT_T(s_live, EG_ROLE_LOOKUP, EG_DTYPE_UINT32, "active_count");
static const int64_t fault_shape[] = { 2 };
static const struct eg_unit_slot s_fault
    = { .struct_size = sizeof(struct eg_unit_slot),
          .flags     = EG_SLOT_SHARED,
          .role      = EG_ROLE_LOOKUP,
          .dtype     = EG_DTYPE_INT64,
          .rank      = 1,
          .like_slot = -1,
          .shape     = fault_shape,
          .name      = "fault" };
static const struct eg_unit_slot* const sset_slots[]
    = { &s_x, &s_ky, &s_map, &s_live, &s_fault };
static const struct eg_unit_slot* const sset_vjp_slots[]
    = { &s_bar_y, &s_bar_x, &s_kept, &s_map, &s_live, &s_fault };
static const struct eg_unit_slot* const mscale_slots[] = { &s_x, &s_t, &s_y };
static const struct eg_unit_slot* const mscale_vjp_slots[] = { &s_t, &s_bar_y, &s_bar_x, &s_kept };
static const struct eg_unit_slot* const kset_slots[] = { &s_x, &s_at, &s_ky };
static const struct eg_unit_slot* const kset_vjp_slots[] = { &s_at, &s_kbar, &s_bar_x, &s_kkept };
SLOT_T(s_finished, EG_ROLE_LOOKUP, EG_TEST_ADDRESS_DTYPE, "finished");
static const struct eg_unit_slot* const retire_slots[] = { &s_left, &s_t, &s_finished };
static const struct eg_unit_finish retire_finish
    = { .struct_size     = sizeof(struct eg_unit_finish),
          .mask_slot     = 1,
          .counter_slot  = 2,
          .steps_slot    = -1,
          .steps         = 1,
          .step_ops      = -1,
          .fp64_ops_ir   = -1 };
SLOT_T(s_win, EG_ROLE_MUTABLE, EG_DTYPE_INT32, "win");
SLOT_T(s_win_in, EG_ROLE_PLANE_IN, EG_DTYPE_INT32, "win");
SLOT(s_fin, EG_ROLE_LOOKUP, "y");
static const struct eg_unit_slot* const ksw_slots[] = { &s_at, &s_x, &s_fin, &s_win };
static const struct eg_unit_slot* const ksb_slots[] = { &s_at, &s_win_in, &s_kbar, &s_bar_x, &s_kkept };
static const struct eg_unit_slot* const kset_split_slots[] = { &s_at, &s_x, &s_fin, &s_kbar, &s_bar_x, &s_kkept };
static const struct eg_unit_slot* const cscale_slots[] = { &s_x, &s_cnt, &s_y };
static const struct eg_unit_slot* const cscale_vjp_slots[] = { &s_cnt, &s_bar_y, &s_bar_x };
BODY(cscale_body, cscale_slots, 3);
BODY(cscale_vjp_body, cscale_vjp_slots, 3);
BODY(iscale_body, iscale_slots, 3);
BODY(sset_body, sset_slots, 5);
BODY(sset_vjp_body, sset_vjp_slots, 6);
BODY(sset_plain_vjp_body, sset_vjp_slots, 3);
BODY(mscale_body, mscale_slots, 3);
BODY(mscale_vjp_body, mscale_vjp_slots, 4);
BODY(mscale_open_vjp_body, mscale_vjp_slots, 3);
BODY(retire_body, retire_slots, 3);
#define CROSS_BODY(var, slots_, n_) \
    static const struct eg_unit_body var = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_CROSS_SAMPLE_WRITE, .n_slots = n_, .slots = slots_ }
CROSS_BODY(kset_body, kset_slots, 3);
CROSS_BODY(kset_vjp_body, kset_vjp_slots, 4);
CROSS_BODY(ksw_body, ksw_slots, 4);
CROSS_BODY(ksb_body, ksb_slots, 5);
BODY(iscale_vjp_body, iscale_vjp_slots, 3);
static const struct eg_unit_slot* const scale_vjp_comp_slots[] = { &s_x, &s_w, &s_bar_y, &s_bar_x, &s_bar_w_acc, &s_bar_w_c };
static const struct eg_unit_companion comp_bar_w = { .struct_size = sizeof(struct eg_unit_companion), .slot = 5, .target_slot = 4 };
static const struct eg_unit_companion* const comp_list[] = { &comp_bar_w };
static const struct eg_unit_body scale_vjp_comp_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_CROSS_SAMPLE_WRITE, .n_slots = 6,
                                                         .n_companions = 1, .slots = scale_vjp_comp_slots, .companions = comp_list };
static const struct eg_unit_slot* const kadd_slots[]
    = { &s_x, &s_key, &s_acc, &s_acc_c };
static const struct eg_unit_companion comp_acc
    = { .struct_size            = sizeof(struct eg_unit_companion),
          .slot                 = 3,
          .target_slot          = 2 };
static const struct eg_unit_companion* const kadd_companions[] = { &comp_acc };
static const struct eg_unit_body kadd_body
    = { .struct_size    = sizeof(struct eg_unit_body),
          .access       = EG_ACCESS_CROSS_SAMPLE_WRITE,
          .n_slots      = 4,
          .n_companions = 1,
          .slots        = kadd_slots,
          .companions   = kadd_companions };
static const struct eg_unit_slot* const kadd_vjp_slots[]
    = { &s_key, &s_bar_acc, &s_bar_x };
BODY(kadd_vjp_body, kadd_vjp_slots, 3);
static const struct eg_unit_slot* const kadd_two_slots[]
    = { &s_x, &s_key, &s_acc, &s_acc2 };
static const struct eg_unit_slot* const kadd_two_vjp_slots[]
    = { &s_key, &s_bar_acc, &s_bar_acc2, &s_bar_x };
#define KEYED_BODY(var, slots_, n_)                                            \
    static const struct eg_unit_body var                                       \
        = { .struct_size = sizeof(struct eg_unit_body),                        \
              .access    = EG_ACCESS_CROSS_SAMPLE_WRITE,                       \
              .n_slots   = n_,                                                 \
              .slots     = slots_ }
KEYED_BODY(kadd_plain_body, kadd_slots, 3);
KEYED_BODY(kadd_two_body, kadd_two_slots, 4);
BODY(kadd_two_vjp_body, kadd_two_vjp_slots, 4);
BODY(scale_body, scale_slots, 3);
BODY(scale_vjp_body, scale_vjp_slots, 5);
BODY(square_body, square_slots, 2);
BODY(square_vjp_body, square_vjp_slots, 3);
BODY(mul2_body, mul2_slots, 3);
BODY(mul2_vjp_body, mul2_vjp_slots, 5);
BODY(uscale_body, uscale_slots, 3);
BODY(uscale_vjp_body, uscale_vjp_slots, 5);

BODY(fan_body, fan_slots, 2);
BODY(fan_vjp_body, fan_vjp_slots, 2);
BODY(norm2_body, norm2_slots, 2);
BODY(norm2_vjp_body, norm2_vjp_slots, 3);
BODY(tick_body, tick_slots, 1);
BODY(scale_scatter_vjp_body, scale_scatter_vjp_slots, 5);

static const struct eg_unit_launch launch = { .struct_size = sizeof(struct eg_unit_launch), .n_sample_axes = 0, .block = 0,
                                              .active_map_slot = -1, .active_count_slot = -1, .index_map_slot = -1,
                                              .index_count_slot = -1, .n_plane_axes = 0, .group = 1 };

#define LINK(var, slot_, what_, form_, of_, reduced_) \
    static const struct eg_unit_link var = { .struct_size = sizeof(struct eg_unit_link), .slot = slot_, .what = EG_WHAT_##what_, \
                                             .of_slot = of_, .reduced = reduced_, .form = EG_FORM_##form_ }
/* kadd_two_vjp: key, bar_acc, bar_acc2, bar_x */
LINK(tv_key, 0, PRIMAL_SLOT, VALUE, 1, 0);
LINK(tv_ba, 1, PRIMAL_SLOT, ADJOINT_IN, 2, 0);
LINK(tv_ba2, 2, PRIMAL_SLOT, ADJOINT_IN, 3, 0);
LINK(tv_bx, 3, PRIMAL_SLOT, GRAD, 0, 0);
static const struct eg_unit_link* const kadd_two_vjp_links[]
    = { &tv_key, &tv_ba, &tv_ba2, &tv_bx };
/* scale_vjp: x, w, bar_y, bar_x, bar_w */
LINK(sv_x, 0, PRIMAL_SLOT, VALUE, 0, 0);
LINK(sv_w, 1, PRIMAL_SLOT, VALUE, 1, 0);
LINK(sv_by, 2, PRIMAL_SLOT, ADJOINT_IN, 2, 0);
LINK(sv_bx, 3, PRIMAL_SLOT, GRAD, 0, 0);
LINK(sv_bw, 4, PRIMAL_SLOT, GRAD, 1, 1);
LINK(sv_x_tape, 0, TAPE_ROW, VALUE, 0, 0);
/* sset_vjp: bar_y, bar_x, kept (the set slots are the runtime's own and take no
 * link) */
LINK(ss_by, 0, PRIMAL_SLOT, ADJOINT_IN, 1, 0);
LINK(ss_bx, 1, PRIMAL_SLOT, GRAD, 0, 0);
LINK(ss_kept, 2, PRIMAL_SLOT, ADJOINT_OUT, 1, 0);
static const struct eg_unit_link* const sset_vjp_links[]
    = { &ss_by, &ss_bx, &ss_kept };
/* mscale_vjp: t, bar_y, bar_x, kept; kset_vjp: key, bar_y, bar_x, kept (one table: the same slots in the same forms) */
LINK(xv_t, 0, PRIMAL_SLOT, VALUE, 1, 0);
LINK(xv_by, 1, PRIMAL_SLOT, ADJOINT_IN, 2, 0);
LINK(xv_bx, 2, PRIMAL_SLOT, GRAD, 0, 0);
LINK(xv_kept, 3, PRIMAL_SLOT, ADJOINT_OUT, 2, 0);
static const struct eg_unit_link* const partial_vjp_links[] = { &xv_t, &xv_by, &xv_bx, &xv_kept };
/* kset_split_vjp: key, x, y, bar_y, bar_x, kept */
LINK(sp_key, 0, PRIMAL_SLOT, VALUE, 1, 0);
LINK(sp_x, 1, PRIMAL_SLOT, VALUE, 0, 0);
LINK(sp_y, 2, PRIMAL_SLOT, FINISHED, 2, 0);
LINK(sp_by, 3, PRIMAL_SLOT, ADJOINT_IN, 2, 0);
LINK(sp_bx, 4, PRIMAL_SLOT, GRAD, 0, 0);
LINK(sp_kept, 5, PRIMAL_SLOT, ADJOINT_OUT, 2, 0);
static const struct eg_unit_link* const kset_split_links[] = { &sp_key, &sp_x, &sp_y, &sp_by, &sp_bx, &sp_kept };
/* iscale_vjp: n, bar_y, bar_x */
LINK(iv_n, 0, PRIMAL_SLOT, VALUE, 1, 0);
LINK(iv_by, 1, PRIMAL_SLOT, ADJOINT_IN, 2, 0);
LINK(iv_bx, 2, PRIMAL_SLOT, GRAD, 0, 0);
LINK(cv_c, 0, PRIMAL_SLOT, VALUE, 1, 0);
LINK(cv_by, 1, PRIMAL_SLOT, ADJOINT_IN, 2, 0);
LINK(cv_bx, 2, PRIMAL_SLOT, GRAD, 0, 0);
LINK(sc_bw, 4, PRIMAL_SLOT, GRAD, 1, 0);
/* kadd_vjp: key, bar_acc, bar_x */
LINK(kv_key, 0, PRIMAL_SLOT, VALUE, 1, 0);
LINK(kv_ba, 1, PRIMAL_SLOT, ADJOINT_IN, 2, 0);
LINK(kv_bx, 2, PRIMAL_SLOT, GRAD, 0, 0);
static const struct eg_unit_link* const kadd_vjp_links[]
    = { &kv_key, &kv_ba, &kv_bx };
static const struct eg_unit_link* const scale_vjp_comp_links[] = { &sv_x, &sv_w, &sv_by, &sv_bx, &sc_bw };
static const struct eg_unit_link* const cscale_vjp_links[] = { &cv_c, &cv_by, &cv_bx };
static const struct eg_unit_link* const iscale_vjp_links[] = { &iv_n, &iv_by, &iv_bx };
static const struct eg_unit_link* const scale_vjp_links[] = { &sv_x, &sv_w, &sv_by, &sv_bx, &sv_bw };
static const struct eg_unit_link* const scale_tape_links[] = { &sv_x_tape, &sv_w, &sv_by, &sv_bx, &sv_bw };
static const struct eg_unit_link* const scale_open_links[] = { &sv_x, &sv_w, &sv_by, &sv_bx };
/* square_vjp: a, bar_o, bar_a */
LINK(qv_a, 0, PRIMAL_SLOT, VALUE, 0, 0);
LINK(qv_bo, 1, PRIMAL_SLOT, ADJOINT_IN, 1, 0);
LINK(qv_ba, 2, PRIMAL_SLOT, GRAD, 0, 0);
static const struct eg_unit_link* const square_vjp_links[] = { &qv_a, &qv_bo, &qv_ba };
/* mul2_vjp: a, b, bar_o, bar_a, bar_b */
LINK(mv_a, 0, PRIMAL_SLOT, VALUE, 0, 0);
LINK(mv_b, 1, PRIMAL_SLOT, VALUE, 1, 0);
LINK(mv_bo, 2, PRIMAL_SLOT, ADJOINT_IN, 2, 0);
LINK(mv_ba, 3, PRIMAL_SLOT, GRAD, 0, 0);
LINK(mv_bb, 4, PRIMAL_SLOT, GRAD, 1, 0);
static const struct eg_unit_link* const mul2_vjp_links[] = { &mv_a, &mv_b, &mv_bo, &mv_ba, &mv_bb };
/* uscale_vjp: x, k, bar_y, bar_x, bar_k */
LINK(uv_k, 1, PRIMAL_SLOT, VALUE, 1, 0);
LINK(uv_bk, 4, PRIMAL_SLOT, GRAD, 1, 1);
static const struct eg_unit_link* const uscale_vjp_links[] = { &sv_x, &uv_k, &sv_by, &sv_bx, &uv_bk };

/* fan_vjp: bar_v, bar_x. norm2_vjp: v, bar_o, bar_v. */
LINK(fv_bv, 0, PRIMAL_SLOT, ADJOINT_IN, 1, 0);
LINK(fv_bx, 1, PRIMAL_SLOT, GRAD, 0, 0);
static const struct eg_unit_link* const fan_vjp_links[] = { &fv_bv, &fv_bx };
LINK(nv_v, 0, PRIMAL_SLOT, VALUE, 0, 0);
LINK(nv_bo, 1, PRIMAL_SLOT, ADJOINT_IN, 1, 0);
LINK(nv_bv, 2, PRIMAL_SLOT, GRAD, 0, 0);
static const struct eg_unit_link* const norm2_vjp_links[] = { &nv_v, &nv_bo, &nv_bv };

#define VJP_OF(var, of_, n_, links_)                                                                                    \
    static const struct eg_unit_derived var = { .struct_size = sizeof(struct eg_unit_derived), .role = EG_DERIVED_STEP_VJP, \
                                                .of_unit = of_, .tape_slot = -1, .n_taped = 0, .tape_rows = 0,            \
                                                .steps_slot = -1, .tape_on_slot = -1, .time0_slot = -1,                  \
                                                .fused_steps_slot = -1, .n_links = n_, .taped = NULL, .links = links_ }
VJP_OF(d_scale_vjp, 0, 5, scale_vjp_links);
VJP_OF(d_sset_vjp, 36, 3, sset_vjp_links);
VJP_OF(d_iscale_vjp, 16, 3, iscale_vjp_links);
VJP_OF(d_mscale_vjp, 27, 4, partial_vjp_links);
VJP_OF(d_mscale_open_vjp, 27, 3, partial_vjp_links);
VJP_OF(d_kset_vjp, 30, 4, partial_vjp_links);
VJP_OF(d_kset_split_vjp, 30, 6, kset_split_links);
VJP_OF(d_cscale_vjp, 19, 3, cscale_vjp_links);
VJP_OF(d_scale_vjp_comp, 0, 5, scale_vjp_comp_links);
VJP_OF(d_kadd_vjp, 21, 3, kadd_vjp_links);
VJP_OF(d_kadd_plain_vjp, 23, 3, kadd_vjp_links);
VJP_OF(d_kadd_two_vjp, 25, 4, kadd_two_vjp_links);
VJP_OF(d_square_vjp, 2, 3, square_vjp_links);
VJP_OF(d_mul2_vjp, 4, 5, mul2_vjp_links);
VJP_OF(d_uscale_vjp, 6, 5, uscale_vjp_links);
VJP_OF(d_fan_vjp, 10, 2, fan_vjp_links);
VJP_OF(d_norm2_vjp, 12, 3, norm2_vjp_links);
VJP_OF(d_scale_tape_vjp, 0, 5, scale_tape_links);
VJP_OF(d_scale_open_vjp, 0, 4, scale_open_links);

#define DIGEST(c) { c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c }
/* The records of a unit: "host" with its entry and, with a device image, "cuda" with the image's function (and the fold of each companion). */
#ifdef EG_GRAPH_IMAGE
#define UNIT_TARGETS(symbol_, function_) HOST_AND_IMAGE_TARGETS(symbol_, function_, "graph__image", "graph__image_size")
#define UNIT_FOLD_TARGETS(symbol_, function_, host_fold_, device_fold_)                                                      \
    CUDA_AND_HOST_TARGETS((.entry = function_, IMAGE_FACTS("graph__image", "graph__image_size", EG_FACT_IMAGE_FORMAT_FATBIN), \
                              .n_folds = 1, .folds = (const char* const[]){ device_fold_ }),                                 \
        (.entry = symbol_, .n_folds = 1, .folds = (const char* const[]){ host_fold_ }))
#else
#define UNIT_TARGETS(symbol_, function_) HOST_TARGET(.entry = symbol_)
#define UNIT_FOLD_TARGETS(symbol_, function_, host_fold_, device_fold_) \
    HOST_TARGET(.entry = symbol_, .n_folds = 1, .folds = (const char* const[]){ host_fold_ })
#endif
#define UNIT_OF(var, name_, byte, targets_, body_, derived_)                                                          \
    static const struct eg_unit_meta var = { .struct_size = sizeof(struct eg_unit_meta), .name = name_,             \
                                             .digest = DIGEST(byte), .pattern = EG_PATTERN_PURE,                    \
                                             .precision = EG_PRECISION_FLOAT64, targets_,                            \
                                             .body = &body_, .launch = &launch, .finish = NULL, .derived = derived_ }
#define UNIT(var, name_, byte, symbol_, body_, derived_, function_) \
    UNIT_OF(var, name_, byte, UNIT_TARGETS(symbol_, function_), body_, derived_)
#define UNIT_HOST(var, name_, byte, symbol_, body_, derived_) \
    UNIT_OF(var, name_, byte, HOST_TARGET(.entry = symbol_), body_, derived_)
UNIT(u_scale, "scale", 0x10, "scale_host", scale_body, NULL, "scale");
UNIT(u_scale_vjp, "scale_vjp", 0x11, "scale_vjp_host", scale_vjp_body, &d_scale_vjp, "scale_vjp");
UNIT(u_square, "square", 0x12, "square_host", square_body, NULL, "square");
UNIT(u_square_vjp, "square_vjp", 0x13, "square_vjp_host", square_vjp_body, &d_square_vjp, "square_vjp");
UNIT(u_mul2, "mul2", 0x14, "mul2_host", mul2_body, NULL, "mul2");
UNIT(u_mul2_vjp, "mul2_vjp", 0x15, "mul2_vjp_host", mul2_vjp_body, &d_mul2_vjp, "mul2_vjp");
UNIT_HOST(u_uscale, "uscale", 0x16, "uscale_host", uscale_body, NULL);
UNIT_HOST(u_uscale_vjp, "uscale_vjp", 0x17, "uscale_vjp_host", uscale_vjp_body, &d_uscale_vjp);
UNIT_HOST(u_scale_tape_vjp, "scale_tape_vjp", 0x18, "scale_vjp_host", scale_vjp_body, &d_scale_tape_vjp);
UNIT_HOST(u_scale_open_vjp, "scale_open_vjp", 0x19, "scale_vjp_host", scale_vjp_body, &d_scale_open_vjp);

UNIT(u_fan, "fan", 0x1a, "fan_host", fan_body, NULL, "fan");
UNIT(u_fan_vjp, "fan_vjp", 0x1b, "fan_vjp_host", fan_vjp_body, &d_fan_vjp, "fan_vjp");
UNIT(u_norm2, "norm2", 0x1c, "norm2_host", norm2_body, NULL, "norm2");
UNIT(u_norm2_vjp, "norm2_vjp", 0x1d, "norm2_vjp_host", norm2_vjp_body, &d_norm2_vjp, "norm2_vjp");
UNIT(u_tick, "tick", 0x1e, "tick_host", tick_body, NULL, "tick");
UNIT(u_scale_scatter_vjp, "scale_scatter_vjp", 0x1f, "scale_vjp_host", scale_scatter_vjp_body, &d_scale_vjp, "scale_vjp");

UNIT(u_iscale, "iscale", 0x20, "iscale_host", iscale_body, NULL, "iscale");
UNIT(u_iscale_vjp, "iscale_vjp", 0x21, "iscale_vjp_host", iscale_vjp_body, &d_iscale_vjp, "iscale_vjp");

UNIT(u_cscale, "cscale", 0x23, "cscale_host", cscale_body, NULL, "cscale");
UNIT(u_cscale_vjp, "cscale_vjp", 0x24, "cscale_vjp_host", cscale_vjp_body, &d_cscale_vjp, "cscale_vjp");

UNIT_OF(u_kadd, "kadd", 0x25, UNIT_FOLD_TARGETS("kadd_host", "kadd", "kadd_fold_host", "kadd_fold"), kadd_body, NULL);
UNIT(u_kadd_vjp, "kadd_vjp", 0x26, "kadd_vjp_host", kadd_vjp_body, &d_kadd_vjp,
    "kadd_vjp");
UNIT(u_kadd_plain, "kadd_plain", 0x27, "kadd_plain_host", kadd_plain_body, NULL,
    "kadd_plain");
UNIT(u_kadd_plain_vjp, "kadd_plain_vjp", 0x28, "kadd_vjp_host", kadd_vjp_body,
    &d_kadd_plain_vjp, "kadd_vjp");
UNIT(u_kadd_two, "kadd_two", 0x29, "kadd_two_host", kadd_two_body, NULL,
    "kadd_two");
UNIT(u_kadd_two_vjp, "kadd_two_vjp", 0x2a, "kadd_two_vjp_host",
    kadd_two_vjp_body, &d_kadd_two_vjp, "kadd_two_vjp");

UNIT(u_mscale, "mscale", 0x2b, "mscale_host", mscale_body, NULL, "mscale");
UNIT(u_mscale_vjp, "mscale_vjp", 0x2c, "mscale_vjp_host", mscale_vjp_body, &d_mscale_vjp, "mscale_vjp");
UNIT(u_mscale_open_vjp, "mscale_open_vjp", 0x2d, "mscale_open_vjp_host", mscale_open_vjp_body, &d_mscale_open_vjp,
    "mscale_open_vjp");
UNIT(u_kset, "kset", 0x2e, "kset_host", kset_body, NULL, "kset");
UNIT(u_kset_vjp, "kset_vjp", 0x2f, "kset_vjp_host", kset_vjp_body, &d_kset_vjp, "kset_vjp");
static const struct eg_unit_launch set_launch
    = { .struct_size         = sizeof(struct eg_unit_launch),
          .n_sample_axes       = 0,
          .block             = 0,
          .active_map_slot   = -1,
          .active_count_slot = -1,
          .index_map_slot    = 2,
          .index_count_slot  = 3,
          .n_plane_axes      = 0,
          .group             = 1 };
static const struct eg_unit_launch set_vjp_launch
    = { .struct_size         = sizeof(struct eg_unit_launch),
          .n_sample_axes       = 0,
          .block             = 0,
          .active_map_slot   = -1,
          .active_count_slot = -1,
          .index_map_slot    = 3,
          .index_count_slot  = 4,
          .n_plane_axes      = 0,
          .group             = 1 };
#define SET_UNIT(                                                              \
    var, name_, byte, symbol_, body_, launch_, derived_, flags_, fault_)       \
    static const struct eg_unit_meta var                                       \
        = { .struct_size   = sizeof(struct eg_unit_meta),                      \
              .name        = name_,                                            \
              .digest      = DIGEST(byte),                                     \
              .pattern     = EG_PATTERN_PURE,                                  \
              .precision = EG_PRECISION_FLOAT64,                                \
              HOST_TARGET(.entry = symbol_),                                   \
              .body       = &body_,                                            \
              .launch     = &launch_,                                          \
              .finish     = NULL,                                              \
              .derived    = derived_,                                          \
              .flags      = flags_,                                            \
              .fault_slot = fault_ }
SET_UNIT(u_sset, "sset", 0x34, "sset_host", sset_body, set_launch, NULL,
    EG_UNIT_CHECKED, 4);
SET_UNIT(u_sset_vjp, "sset_vjp", 0x35, "sset_vjp_host", sset_vjp_body,
    set_vjp_launch, &d_sset_vjp, EG_UNIT_CHECKED, 5);
SET_UNIT(u_sset_plain_vjp, "sset_plain_vjp", 0x36, "sset_plain_vjp_host",
    sset_plain_vjp_body, launch, &d_sset_vjp, 0u, 0);
static const struct eg_unit_meta u_retire
    = { .struct_size   = sizeof(struct eg_unit_meta),
          .name        = "retire",
          .digest      = DIGEST(0x30),
          .pattern     = EG_PATTERN_PURE,
          .precision   = EG_PRECISION_FLOAT64,
          UNIT_TARGETS("retire_host", "retire"),
          .body        = &retire_body,
          .launch      = &launch,
          .finish      = &retire_finish };

/* the split reverse of kset: the two stages are units of their own over the slots they name, "win" the plane eagle makes beside the
 * target "bar_y" (slot 3) and fills with all ones at the start of every launch */
UNIT_HOST(u_ksw, "ksw", 0x31, "ksw_host", ksw_body, NULL);
UNIT_HOST(u_ksb, "ksb", 0x32, "ksb_host", ksb_body, NULL);
static const struct eg_unit_ref ksw_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "ksw", .digest = DIGEST(0x31) };
static const struct eg_unit_ref ksb_ref = { .struct_size = sizeof(struct eg_unit_ref), .name = "ksb", .digest = DIGEST(0x32) };
static const struct eg_unit_stage ksw_stage = { .struct_size = sizeof(struct eg_unit_stage), .unit = &ksw_ref };
static const struct eg_unit_stage ksb_stage = { .struct_size = sizeof(struct eg_unit_stage), .unit = &ksb_ref };
static const struct eg_unit_stage* const kset_split_stages[] = { &ksw_stage, &ksb_stage };
static const struct eg_unit_team_plane win_plane = {
    .struct_size = sizeof(struct eg_unit_team_plane), .dtype = EG_DTYPE_INT32, .unit = EG_UNIT_TARGET, .layout = EG_LAYOUT_PLANE_MAJOR,
    .wide = EG_WIDE_NONE, .keyed = -1, .target_slot = 3, .size = 1, .fill = -1, .name = "win", .target_stage = -1, .fill_promised = 1 };
static const struct eg_unit_team_plane* const kset_split_planes[] = { &win_plane };
static const struct eg_unit_body kset_split_body = { .struct_size = sizeof(struct eg_unit_body), .access = EG_ACCESS_CROSS_SAMPLE_WRITE,
    .n_slots = 6, .n_team_planes = 1, .scatter_chunks = 1, .slots = kset_split_slots, .team_planes = kset_split_planes };
static const struct eg_unit_meta u_kset_split_vjp = { .struct_size = sizeof(struct eg_unit_meta), .address_bytes = EG_TEST_ADDRESS_BYTES, .name = "kset_split_vjp", .digest = DIGEST(0x33),
    .pattern = EG_PATTERN_PURE, .precision = EG_PRECISION_FLOAT64, .n_stages = 2, .stages = kset_split_stages,
    .body = &kset_split_body, .launch = &launch, .derived = &d_kset_split_vjp };

UNIT_OF(u_scale_vjp_comp, "scale_vjp_comp", 0x22,
    UNIT_FOLD_TARGETS("scale_vjp_comp_host", "scale_vjp_comp", "scale_vjp_comp_fold_host", "scale_vjp_comp_fold"), scale_vjp_comp_body, &d_scale_vjp_comp);

static const struct eg_unit_meta* const units[] = { &u_scale, &u_scale_vjp,
    &u_square, &u_square_vjp, &u_mul2, &u_mul2_vjp, &u_uscale, &u_uscale_vjp,
    &u_scale_tape_vjp, &u_scale_open_vjp, &u_fan, &u_fan_vjp, &u_norm2,
    &u_norm2_vjp, &u_tick, &u_scale_scatter_vjp, &u_iscale, &u_iscale_vjp,
    &u_scale_vjp_comp, &u_cscale, &u_cscale_vjp, &u_kadd, &u_kadd_vjp,
    &u_kadd_plain, &u_kadd_plain_vjp, &u_kadd_two, &u_kadd_two_vjp, &u_mscale,
    &u_mscale_vjp, &u_mscale_open_vjp, &u_kset, &u_kset_vjp, &u_retire, &u_ksw,
    &u_ksb, &u_kset_split_vjp, &u_sset, &u_sset_vjp, &u_sset_plain_vjp };
static const struct eg_library_meta library
    = { .struct_size    = sizeof(struct eg_library_meta),
          .schema_major = EG_META_SCHEMA_MAJOR,
          .n_units      = 39,
          .units        = units };
const struct eg_library_meta* eg_unit_library_meta(void) { return &library; }
