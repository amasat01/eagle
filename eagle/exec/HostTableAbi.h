// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/* The host table's C ABI: the handle a runtime receives and the call it makes. The handoff contract is in
 * plugin/graph_handoff.h, installed as eagle/plugin/graph_handoff.h. Plain C: no aether, no CUDA, no Python. */
#ifndef EAGLE_EXEC_HOST_TABLE_ABI_H
#define EAGLE_EXEC_HOST_TABLE_ABI_H

#ifdef __cplusplus
extern "C" {
#endif

#define EAGLE_HOST_TABLE_OK 0
#define EAGLE_HOST_TABLE_STALE 1    /* the graph was bound again or rebuilt since the table was made */
#define EAGLE_HOST_TABLE_FAILED 2   /* a node threw; the planes are partly written */
#define EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL                                      \
    3 /* run_range: a node reads or writes other samples' rows, or the nodes   \
         count different samples; use run */
#define EAGLE_HOST_TABLE_BAD_RANGE                                             \
    4 /* run_range: not whole granules, or outside the samples */
#define EAGLE_HOST_TABLE_NO_SCRATCH                                            \
    5 /* a thread that runs the table could not reserve the scratch its host   \
         bodies need; nothing ran */
#define EAGLE_HOST_TABLE_THREAD_STACK                                          \
    6 /* a thread that runs the table has less stack left than its host        \
         bodies need, or its stack could not be measured; nothing ran */

/** The handle of a built host table: its entry points, called through the inline helpers below. A table pointer is never NULL: the entries do not check it. */
typedef struct eagle_host_table {
    /** Runs the whole graph once; see eagle_host_table_run. */
    int (*run)(const struct eagle_host_table*);
    /**
     * Runs the graph over a range of samples; see eagle_host_table_run_range.
     */
    int (*run_range)(
        const struct eagle_host_table*, long long base, long long count);
    /** Returns the range granule; see eagle_host_table_range_granule. */
    long long (*range_granule)(const struct eagle_host_table*);
} eagle_host_table;

/** Run the whole graph once. Returns 0 on success, else an EAGLE_HOST_TABLE_* code.
 * It runs on the calling thread: one thread calls it. Every thread of a team that calls it
 * makes a whole run of its own over the same arrays at once, a data race the
 * table does not detect. Each thread that runs host bodies holds the scratch
 * they need; when one cannot reserve it the call returns
 * EAGLE_HOST_TABLE_NO_SCRATCH and nothing runs. Each thread that runs host
 * bodies compares its stack left with what the table's bodies need first;
 * when one has less, or its stack cannot be measured, the call returns
 * EAGLE_HOST_TABLE_THREAD_STACK and nothing runs. */
static inline int eagle_host_table_run(const eagle_host_table* table) { return table->run(table); }

/** Run every node of every stage over a range of samples. Returns 0 on success,
 * else an EAGLE_HOST_TABLE_* code. It runs on the CALLING thread, with that thread's scratch, over the samples
 * [base, base + count) only, with no OpenMP construct: several threads may call
 * it at once on disjoint ranges. A thread that cannot reserve the scratch gets
 * EAGLE_HOST_TABLE_NO_SCRATCH and nothing runs; a thread whose stack left
 * cannot hold what the table's bodies need, or cannot be measured, gets
 * EAGLE_HOST_TABLE_THREAD_STACK and nothing runs. `base` must be a multiple of
 * the range granule and the range must end on a granule boundary or at the last
 * sample, else EAGLE_HOST_TABLE_BAD_RANGE and nothing runs. A table with a node
 * that reads or writes rows of other samples, or whose nodes count different
 * samples, refuses with EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL and nothing runs. */
static inline int eagle_host_table_run_range(
    const eagle_host_table* table, long long base, long long count)
{
    return table->run_range(table, base, count);
}

/** The range granule of the table, in samples (one cache line of doubles): `base` of a range
 * must be a multiple of it. Positive, and the same for the whole life of the
 * table. */
static inline long long eagle_host_table_range_granule(
    const eagle_host_table* table)
{
    return table->range_granule(table);
}

/** The message for the status code `status`: "ok" for zero, else the words that explain the failure. */
static inline const char* eagle_host_table_message(int status)
{
    return status == EAGLE_HOST_TABLE_OK ? "ok"
        : status == EAGLE_HOST_TABLE_STALE
        ? "eagle host table: the graph was bound again or rebuilt since the "
          "table was made; call host_table() again"
        : status == EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL
        ? "eagle host table: a node of the table reads or writes rows of other "
          "samples, or its nodes count different samples, so the table cannot "
          "run a sample range; use eagle_host_table_run"
        : status == EAGLE_HOST_TABLE_NO_SCRATCH
        ? "eagle host table: the scratch a host body needs could not be "
          "reserved on a thread that runs it; nothing ran"
        : status == EAGLE_HOST_TABLE_THREAD_STACK
        ? "eagle host table: a thread that runs it has less stack left than "
          "its host bodies need, or its stack could not be measured; nothing "
          "ran; run it from a thread with more stack"
        : status == EAGLE_HOST_TABLE_BAD_RANGE
        ? "eagle host table: the range is not whole granules, or lies outside "
          "the "
          "samples"
        : "eagle host table: a node failed";
}

#ifdef __cplusplus
}
#endif
#endif
