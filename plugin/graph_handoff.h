// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/* Handing a CPU graph to another runtime: the host table.
 *
 * `Graph.host_table()` builds an immutable table of the graph's host stages;
 * its `.handle` is a `const eagle_host_table*`. A runtime that already has an
 * OpenMP parallel region calls `eagle_host_table_run` from EVERY thread of that
 * region: the stages' tiles are shared across those threads, with the barrier
 * of a worksharing loop after each node. Called from only some of the threads
 * it deadlocks. Called outside any region, it opens its own.
 *
 * A caller that already owns one sample range per thread calls
 * `eagle_host_table_run_range(table, base, count)` instead, from each thread on
 * its own range: it runs on the calling thread only, with no OpenMP construct,
 * every node in order, so a sample's step k precedes its step k + 1 in that
 * thread. `eagle_host_table_range_granule(table)` reads the range granule in
 * samples (8, one cache line of doubles); `base` must be a multiple of it and
 * the range ends on a granule boundary or at the last sample, else it returns EAGLE_HOST_TABLE_BAD_RANGE
 * and runs nothing. A table with a node that couples samples (a
 * `wide_out` or `accum_out` plane, or a `lookup` or `wide_in` plane that a
 * node of the table writes) returns
 * EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL; `eagle_host_table_run` still runs it.
 * The struct grew: `run` is still its first member, so an older caller is
 * unaffected, but a caller built against this header may call `run_range` and
 * `range_granule` only on a table made by an eagle that has them.
 *
 * The table holds the pointers of the planes bound when it was made (a
 * snapshot). `bind` or a rebuild of the graph makes it stale; a stale table
 * is refused, never run. Keep the handle (or the Graph) alive while it runs.
 * The entry never takes the GIL.
 *
 * Plain C: no aether, no CUDA, no Python. */
#ifndef EAGLE_PLUGIN_GRAPH_HANDOFF_H
#define EAGLE_PLUGIN_GRAPH_HANDOFF_H

#include "eagle/exec/HostTableAbi.h"

#endif
