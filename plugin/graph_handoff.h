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
 * the range ends on a granule boundary or at the last sample, else it returns
 * EAGLE_HOST_TABLE_BAD_RANGE and runs nothing; a count of 0 is OK and runs
 * nothing. The backend decides once, when it makes the table, from each
 * launch's compiled unit and the planes it binds, whether a range may run: a
 * node that writes rows of other samples or accumulates, a written plane that
 * another read (at a computed index, a shared or gathered parameter) or an
 * overlapping view of it shares, or nodes that count different samples make
 * the table return EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL and run nothing;
 * `eagle_host_table_run` still runs it.
 * The struct grew: `run` is still its first member, so an older caller is
 * unaffected, but a caller built against this header may call `run_range` and
 * `range_granule` only on a table made by an eagle that has them.
 *
 * The table holds the pointers of the planes bound when it was made (a
 * snapshot). `bind` or a rebuild of the graph makes it stale; a stale table
 * is refused, never run, and its pointer answers EAGLE_HOST_TABLE_STALE as
 * long as the graph lives (a newer table frees its arrays). A `bind` of any
 * plan of the same context makes a run that starts meanwhile return
 * EAGLE_HOST_TABLE_STALE: call `host_table()` again, which hands back the same
 * table while it is not stale. The entry never takes the GIL.
 *
 * The caller's obligations, which the table does not check:
 *  - concurrent `eagle_host_table_run_range` calls name disjoint ranges;
 *  - no `eagle_host_table_run` of a table while a range of it runs;
 *  - no launch, graph launch or reverse of a plan the table runs while a run
 *    of the table is inside;
 *  - the graph (the handle or the Graph) is not freed while a run of its
 *    table is inside.
 *
 * Plain C: no aether, no CUDA, no Python. */
#ifndef EAGLE_PLUGIN_GRAPH_HANDOFF_H
#define EAGLE_PLUGIN_GRAPH_HANDOFF_H

#include "eagle/exec/HostTableAbi.h"

#endif
