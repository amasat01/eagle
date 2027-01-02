# Changelog

Releases after 0.6.4 are on [GitHub](https://github.com/amasat01/eagle/releases): the notes are the pull request body.

## 0.8.0 (unreleased)

This section covers what changes from 0.7.3. eagle is no longer a Python package: its runtime is a C door that the backend libraries carry and hawk calls. Host launches get their own thread pool, so small stages stop paying for threads they cannot use.

### Breaking

- **The `eagle` Python package is deleted.** `import eagle` no longer works and no wheel is published. Launching, planning, graphs, runners, recording and reverse are hawk calls (`hawk.deploy`, `plan.bind`, `hawk.Graph`, `hawk.simulate`, `hawk.reverse`); the hawk migration page gives the call that replaces each old one. The C door (`eagle/door/eg_door.h`) is the interface of the runtime; it is not a Python API.
- **The sidecar `scalar_type` `softdouble` is now `banded`** (dtype code 13). Write `banded` in a hand-made sidecar.
- **The run door and the unit record say sample for one of the N inputs** (door major 7, unit meta schema major 6): `EG_UNIT_SAMPLE`, `EG_STAGE_SAMPLES`, `EG_REGIME_SAMPLES`, `EG_GEMM_PER_SAMPLE`, `eg_unit_gemm.sample_fanin`, `eg_graph_node.n_samples`, and the team plane's `size` (was `per_lane`); a reduce or scan's `index` is the index of the winning sample. Values and layouts are unchanged; a unit library built for an earlier schema is refused by its major.
- **One thread calls a host table's whole run.** `eagle_host_table_run` runs the whole graph once on the calling thread and shares no work with a parallel region the caller is in. A caller that called it from every thread of a region now gives each thread its own sample range with `eagle_host_table_run_range`.

### Removed

- The Python package with its tests, benchmarks, examples and build files, the wheel and Python suite legs of the Makefile, and the free-threading and Kaggle legs that ran through the wheel.
- The OpenMP runtime from eagle's host launches and from the door build: the door's symbol check refuses a build that links one. Set the host thread count through the door (`hawk.set_host_threads` in hawk).

### Changed

**Host launches no longer ask the OpenMP runtime anything.** A launch issued from inside your own OpenMP parallel region is no longer run in place: the thread that takes the pool fans out and the others run in place; values are unchanged. Launching from a forked child no longer touches the OpenMP runtime.

- **Host stages run on an eagle-owned thread pool.** Each stage is sized from its own first launch, one thread per 40 microseconds of serial time up to the budget, so a cheap stage stays on the calling thread and wakes nothing. Workers are pinned one per physical core, a launch wakes only the workers of its team, and a graph runs its host stages in one native call. `g.host_lanes` reports the threads per stage; rebinding measures again. The budget is still `eagle.exec.set_host_threads(N)`, else `OMP_NUM_THREADS`, else the physical cores the process may use.
- CI runs the ThreadSanitizer rows with clang, and takes the release version from the top heading of `CHANGELOG.md`.
- Door: a SEGMENTED dispatch group whose finishing units finish different masks is refused at load (`EG_BAD_REQUEST`), naming both units and both masks: the group's sort takes samples out by one mask. Two TERMINATED slots on one unit stay legal.
- Door: a wait in a fork branch orders behind the earlier sibling branches that write the planes it names; a plane no earlier sibling branch writes is refused by name (`eg_record_wait: planes[k] is written by no earlier sibling branch`). Drop a wait that names only a mask the branches read.

### Added

- **Host bodies keep their working rows in scratch eagle owns, not on the stack.** A host function takes a fifth argument, the scratch of the thread that runs it, and its stack holds only the function's frames. Each thread holds one buffer per launch depth, grown before a launch runs any body and reused by later launches; there is no ceiling. A reservation of a unit's scratch that the system refuses fails the launch before any body runs (`EG_FAULT`, naming the unit and the bytes); memory itself is taken at first write and is not promised; a host table run returns the new `EAGLE_HOST_TABLE_NO_SCRATCH`. A unit loads only when its host record states `host_scratch_bytes` and its library exports the same figure; a unit built before is refused by name: build it again. A host record also states `host_stack_bytes`, the sum of the frames of every function of the unit's object (a bound of the stack a call into the unit takes): every pool worker runs on 8 MiB of stack, a unit stating more than 8 MiB less 64 KiB is refused at load, and a launch from a thread whose stack left is less than that figure plus 64 KiB is refused by name (`EG_FAULT`) before any body runs. A host table's `run` and `run_range` make the same compare on every thread that runs its bodies, with the largest figure of its units, and answer the new `EAGLE_HOST_TABLE_THREAD_STACK` (6) when one is short; a thread whose stack cannot be measured (a signal handler on an alternate stack, a context on a block of its own) is refused the same way.
- **Door: a CUDA stream capture of yours survives the door's calls.** A call that would end a capture you have open is refused by name first, a free is held until the capture ends, and beside a capture of a non-blocking stream every call runs. `eg_door.h` states what the door cannot do for a capture. A graph with host steps freed while its replay is queued keeps what the steps use until they have run, a context closed with planes still live gives their memory back, and planes may be freed on one thread while another makes or frees streams.
- **Door: ask whether a capture is in the way.** `eg_stream_blocked` answers whether a CUDA stream capture is in the way of the stream in scope: not at all, the driver's default stream takes no work, the stream is itself under capture, or it runs beside a capture that holds the default stream. A caller can ask before it hands that stream to another library, whose call would end the capture.
- **Door: planes are in sample order after a run.** The door states that after a run every plane is in sample order whatever compaction or reordering ran, and a row pins it: a run that compacts and reorders leaves the planes of a run that never reorders, bitwise.
- **Door: read a launch before it runs, and shape it.** `eg_plan_partitions`, `eg_plan_tiles` and `eg_plan_device_capacity` read a plan's partitions, the tiles of its host launch and the lanes its unit keeps resident on the card; `eg_launch_block` launches a device plan with another block for that launch (also recorded); `eg_runner_graph` records one run of a runner as a graph.
- **Door: a host kernel between device segments of one graph.** A host plan launched inside a device recording is a host node between the captured segments, its inputs and outputs crossing through pinned memory by the copy nodes (a pageable plane is refused by name); a device row pins device launch, copy down, host launch, copy up, device launch bitwise against a plain-C oracle.
- **Door: hand a built graph to another runtime.** `eg_graph_host_table` gives a host graph of plain HOST_TEAM launches as the `eagle_host_table` of `plugin/graph_handoff.h` (stale after a rebind, anything else refused by name); `eg_graph_driver_graph` gives the driver's graph handle of a device graph that is one capture. The C++ handoff is unchanged.
- **Door: switch the nodes of a built graph.** `eg_graph_member_nodes` lists the nodes that launch a unit, `eg_graph_node_toggleable` / `eg_graph_node_enabled` / `eg_graph_node_enable` read and set a node's enable bit: a host graph skips a switched-off node in its replay, a device graph clears the driver's node enable bit without capturing again; a node that cannot be switched is refused by name.
- **Door: a graph description with planes and lanes.** `eg_graph_describe` nodes now carry, per plane, its name, dtype and shape, and per node the side it runs on (`EG_GSIDE_*`) and the host lanes it covers, for host and device graphs alike.
- **Door: the slot fill of a persistent run.** `EG_RUN_SLOT_FILL` makes a device runner over an automatic unit pass its persistent entry a two-cell `util` array and report the ratio of lane-steps run to slots offered in `eg_run_report.slot_fill`; the door rows now pin the persistent entry against a fused launch, the chunk, the 64-bit budget word, the longest trip and the refusals by name.
- A team plane whose spec says `plane_major` is made `(per_lane, lanes)` and bound like a caller's plane, so a value can pass from one stage of a fused kernel sequence to the next.
- The CPU performance card runs on macOS, naming the CPU from `sysctl` and counting cores without an affinity mask.

### Fixed

- A host step refuses a strided array by name, in the forward pass and in a recording that gets a reverse, and says a contiguous copy is the way; `eg_host_call` and `eg_bind` list the refusal in their Status.
- A lookup table carries its own element count on every launch path, so a read clamps to the table and not to the run's sample count.

## 0.7.11 (2026-12-03)

### Added

**A host table runs a sample range on the calling thread.** `eagle_host_table_run_range(table, base, count)` runs every node of the table over `[base, base + count)` on the calling thread, with no OpenMP construct, so several threads can each run their own range of one table at the same moment. A range that is not whole granules of 8 samples returns `EAGLE_HOST_TABLE_BAD_RANGE`; a table with a node that couples samples (a `wide_out` or `accum_out` plane, or a `lookup` or `wide_in` plane that a node of the table writes) returns `EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL`. `eagle_host_table_run` is unchanged. The `eagle_host_table` struct gains the `run_range` and `range_granule` members after `run`; `eagle_host_table_range_granule(table)` reads the granule a range must align to.

### Fixed

**A scan or slice called inside a region of one thread opens no team.** `cpu::Scan` and `util::slice::OMPscatter` asked for their own parallel region unconditionally, and inside a region of one thread (where `omp_in_parallel()` is false) that ran a nested full team on every call; they now open one only when the caller is in no region at all.

## 0.7.10 (2026-12-01)

### Fixed

**A refused kernel image is named.** When the driver refused to load a built image, the error was a bare driver code. It now also names the image file and the CUDA device, and says what to do.

## 0.7.9 (2026-11-18)

### Fixed

**A host node whose function reaches back to its graph is freed when the graph is dropped.** The object that holds a host node's Python function was invisible to Python's garbage collector, so a function that referred back to the object owning the node (directly or through its closure) formed a cycle nothing collected: the graph and its arrays stayed alive until the interpreter exited, and an exit hook only hid that from nanobind's leak report. The garbage collector now sees that function (and the callables a `GraphComposer` keeps), so such a cycle is collected while the program runs, and the exit hook is gone. Graphs built through eagle's own API did not form this cycle.

**A host function enqueued outside a graph can no longer crash the process.** `eagle._core.HostFunc.enqueue` outside a capture handed the backend a borrowed reference to its function: dropping the `HostFunc` before the call ran freed the function under it (a segmentation fault), and an interpreter that exited first ran the call after finalization (an abort). The call now holds its own reference until it has run, and interpreter exit waits for pending calls. eagle's public calls already waited for their host functions before returning, so only code driving the binding directly was exposed.

**A shared parameter given as an eagle array binds in a graph.** A `Param[Vector[n]]` or `Param[Matrix[r, c]]` value passed as an `eagle.Array` failed with a `TypeError` when the graph was built, because it was flattened with NumPy's `reshape(-1)`. Shared values are now flattened with `ravel()`, which NumPy, CuPy, torch and eagle arrays all provide; a non-contiguous value, such as a transposed view, is copied first.

**A subclass of hawk's kernel type deploys.** `eagle.deploy`, `eagle.plan.auto` and `eagle.simulate` recognised a hawk kernel by the module its type was defined in, so a `Kernel` subclass defined in another package was taken for a built plugin and failed. They now check for an instance of hawk's `Kernel` (still without importing hawk); an object that is not a kernel is refused as before.

### Tests

**A shared shaped value through a built graph.** New rows pass a `Param[Matrix[r, c]]` and a `Param[Vector[n]]` through an `eagle.Graph` on the CPU and on the GPU backend, against NumPy within the rounding bound of each dot product.

**The Python gate runs on Python 3.9.** `make gate-py` installed nanobind 3, which needs Python 3.10; it now installs the nanobind the package's build selects for the interpreter (nanobind 2 on 3.9).

## 0.7.8 (2026-11-17)

### Fixed

**A prebuilt kernel built in stages runs every stage.** A plugin from `hawk.artifact.plugins(bundle)` whose kernel is built in stages (a wide value in the warp form, a reduction over samples that a later part reads, a long chain cut in parts) ran its first stage alone through `eagle.plan.auto` and `eagle.plan.plan`, and returned wrong values with no error: on a GPU, a wide value in the warp form wrote 16 of 2048 samples. The plan now attaches the stages, as `eagle.deploy` does; a plugin whose sidecar lists stages but that does not carry the plugin of each is refused by name. It needs hawk 0.7.8, whose plugins carry what the plan reads; the `torch` and `jax` extras now require it.

**Code that includes eagle's host thread pool compiles with nvcc 12.9 again.** Since 0.7.5, a `.cu` file that includes `eagle/exec/HostPool.h` (directly, or through `eagle/exec/HostTeam.h` or `eagle/array/host.h`) stopped nvcc 12.9 with an internal compiler error when built as C++20 against GCC 14's standard library. The pool now keeps its per-core CPU sets in a named type that nvcc compiles.

### Added

**CI compiles the CUDA test suite.** A new job builds the C++ tests in CUDA mode for one architecture with GCC 14 (`make gate-cpp-cuda-build`, the build half of `make gate-cpp-cuda`), so a suite that no longer compiles is caught on every pull request. The tests themselves still run in the local GPU gate.

## 0.7.5 (2026-11-10)

This section covers what changes from 0.7.3. Host launches get their own thread pool, so small stages stop paying for threads they cannot use; banded arrays (double precision on GPUs with weak or no FP64) get pack and unpack calls.

### Changed

**Host launches no longer ask the OpenMP runtime anything.** A launch issued from inside your own OpenMP parallel region is no longer run in place: the thread that takes the pool fans out and the others run in place; values are unchanged. Launching from a forked child no longer touches the OpenMP runtime.

- **Host stages run on an eagle-owned thread pool.** Each stage is sized from its own first launch, one thread per 40 microseconds of serial time up to the budget, so a cheap stage stays on the calling thread and wakes nothing. Workers are pinned one per physical core, a launch wakes only the workers of its team, and a graph runs its host stages in one native call. `g.host_lanes` reports the threads per stage; rebinding measures again. The budget is still `eagle.exec.set_host_threads(N)`, else `OMP_NUM_THREADS`, else the physical cores the process may use.
- **A cheap kernel no longer runs slower on several threads than on one.** The host team learns what a tile costs from the first tiles it runs, finishes small launches on the calling thread, and hands the rest out a few tiles per claim, so the shared counters are paid once per few microseconds of work and not once per tile. The tiles are unchanged, so values are unchanged. On a Xeon W-2125 with 6 threads, `y = a*x + b` over 10,000 samples went from 0.23x to 0.91x of one thread, and over 1,000,000 samples from 1.66x to 2.68x.
- `eagle._core.omp_threads` and `eagle._core.omp_set_threads` are deprecated and warn; eagle's host launches no longer use OpenMP. Migration: use `eagle.exec.set_host_threads` and `eagle.exec.host_threads`.
- The sidecar `scalar_type` `softdouble` is now `banded` (dtype code 13). Migration: nothing in the family produced `softdouble`; write `banded` in a hand-made sidecar.
- A banded deploy or host plan is refused up front, naming the float64 path: banded is a device feature.
- CI runs the ThreadSanitizer rows with clang, and takes the release version from the top heading of `CHANGELOG.md`.

### Added

- **Banded arrays.** `eagle.banded_pack` and `eagle.banded_unpack` convert between float64 and 8-byte banded cells; the device path carries banded planes and warp shuffles, and `eagle.dtypes.scratch_dtype("band_partial")` names the 16-byte partial of a banded block reduction.
- A team plane whose spec says `plane_major` is made `(per_lane, lanes)` and bound like a caller's plane, so a value can pass from one stage of a fused kernel sequence to the next.
- A Best practices page: build once then launch, leave thread counts to eagle, choose the device explicitly.
- The CPU performance card runs on macOS, naming the CPU from `sysctl` and counting cores without an affinity mask.

### Fixed

- A rebind on the CPU lowers the host stages again, so a swapped table or view is read.
- A lookup table carries its own element count on every launch path, so a read clamps to the table and not to the run's sample count.
- A deploy's cache folder is keyed by the kernel's lane group; two groups of one kernel no longer share a folder.
- The slow coercion path reads the bool dtype by name and accepts a NumPy scalar type as the target dtype.

## 0.7.3 (2026-11-05)

This section covers what changes from 0.7.2. Names that left are in the table at the end.

### Added

**Work runs on the GPU its arrays live on.** The CUDA backend decides the device for each call: an explicit device wins, then the device of the stream, then the device of the memory the call touches. Launch, memset, copy and graph calls no longer need the caller to select the GPU, whatever another library left current (JAX does this at start-up). A call whose device memory sits on two GPUs is refused by name, and a loaded device function launches only on the device it was loaded on, refusing a stream of another. A failed call now consumes the runtime error it reported, so the next launch is never blamed for it.

**Warp-form kernels from hawk run as one launch.** A warp per lane (the form hawk chooses for wide per-sample values) is one launch of `ceil(lanes / serves)` blocks through `simulate`, `until_done` and the stepping doors; a kernel whose only cut is its wide-value scratch needs no sequencing.

**Fused K-step reverse on host and device.** `steps_reverse="fused"` (or `"auto"`) runs a window of `K` steps as one `vjp` launch. See the autodiff guide.

**Hand a built graph to another runtime.** `Graph.cuda_graph()` returns a `CudaGraphHandle` holding an owned clone of the built GPU graph, to add as a child node of another CUDA graph; `bind` now updates the graph the clone is taken from too. `Graph.host_table()` gives a built CPU graph as a table that another runtime runs from its own OpenMP region through `eagle_host_table_run` (`eagle/plugin/graph_handoff.h`). Graphs that cannot be handed over are refused by name. See "Handing a graph to another runtime" in the graph guide.

**`plane_meta`.** Notes that a kernel's author attached to a plane with `hawk.Meta` are read back by plane name from the loaded kernel.

**Host threads and run-time information.** `exec.set_host_threads` sets the threads for host stages, which run in one OpenMP region per stage; broadcast `Param` values work in `run` and `bind`; a direct call returns NumPy arrays; and out-of-memory failures name their context.

**Opt-in matrix-multiply route for contraction kernels.** A hawk kernel built under `hawk.emit.policy.using(contraction="gemm")` that is one dense two-operand contraction runs as one GEMM on the GPU, forward and in `eagle.diff.reverse`, written straight into its lane plane; the host keeps the direct kernel. Values are within a few ulp of the kernel's loop; the default is unchanged. See the `eagle.gemm` how-to.

**New how-to pages.** Running a kernel across several GPUs with `RankPartition`, `eagle.stream`, `eagle.gemm` and `eagle.fft`.

**New benchmark cards.** One adaptive RKF7(8) ensemble card, its CPU twin, an 11-row feature card (wide values, lane and team linear algebra, rays, index sets, keyed sums, rank partitions, early termination, FFT, zero-copy and the gradient row against torch) and a 6-stage profile kit. Each arm times in its own process, and rows that do not fit are labelled out of memory or over budget. `--smoke` runs a quick pass. See the performance pages for results.

### Changed

- `simulate(..., history=True | k)` returns `res.history[name]`, the state before the first step and after every k-th. `record=` must now be `True` or `False`.
- `returns=` hands back every result array as the asked type, including the planes you passed in (before, a CuPy state plane came back as your CuPy array under `returns="numpy"`).
- The performance pages, README and prose claims read the new ensemble card, and the coverage page lists what each claim rests on.
- Dispatch refuses a fused runner over sorted planes; index planes narrow once at entry, and `bind` refuses a wrong width. Grouped and segmented kernels are placed.
- Scratch arenas only plan: each graph owns its scratch buffer.
- macOS wheels need macOS 15 or newer. CPython 3.13t is dropped: nine wheels per platform, and the free-threading tests run on 3.14t.
- The CUDA toolchain for CI and local gates is NVIDIA's pinned 12.9 redist archives. CI runs on `ubuntu-24.04`; `make gate`, `make gate-gpu` and `make gate-all` are what CI runs.
- The `neural_block` pattern is now `graph_block`, and the `NEURAL_*` field constants are `BLOCK_*`. Schema version stays 1; the old pattern name is refused by name. The table at the end lists the names.
- The "Reverse mode over a graph" page moved into the tutorial "Gradients through a graph"; the old address redirects there.
- Host array ops (fill, copy, elementwise, `cumsum`, `count_nonzero`, `flatnonzero`) run in place up to one tile and use `min(tiles, host threads)` above it, so `exec.set_host_threads` reaches them. Values are unchanged.

### Fixed

- A direct call takes a number or 0-d value for a per-lane `Scalar` beside a batch, as that value on every lane, and a `Param` given an array is refused by name instead of a `TypeError`.
- A memset on the legacy stream runs on the array's device, not on whichever device another library left current.
- The JAX bridge registers a kernel on the GPU a function is called under, and the plugin memo is per device.
- A builder allocates an omitted vector output (`Mutable[Vector[w]]`) as `(w, N)`, not a flat `(N,)` plane.
- A `Graph.builder` call (a builder or a block) takes `layout="samples_first"` or `"samples_last"` for every kernel call it records, as the other doors do; a `samples_first`/`samples_last` marker passed to it is refused with that remedy.
- An array imported through `__cuda_array_interface__` with no stream (`"stream": None` or no key) exports through DLPack without a stream wait, so `cupy.from_dlpack` works on it inside a CUDA graph capture.

### Removed

| Gone | Use instead |
|---|---|
| the RK4 and oscillator demo cards, the old committed cards, the compare card and the calibration kit | the RKF7(8) ensemble card, its CPU twin and the feature card |
| the 16-stage profile kit | the 6-stage kit: `sol_probe`, `wide_sweep`, `ncu_corpus`, `ncu_ensemble`, `chunk_residency`, `launch_shape` |
| the `cuda` install extra (a copy of `cuda12`) | `raptor-eagle[cuda12]` or `raptor-eagle[cuda13]` |
| `Pipeline.introspection_available()` | nothing: introspection works as soon as `build()` has run; call `num_nodes()` / `node_labels()` |
| `eagle.roles.NEURAL_REQUIRED_FIELDS`, `NEURAL_EXEC_REF_FIELDS`, `NEURAL_FORBIDDEN_FIELDS` | `BLOCK_REQUIRED_FIELDS`, `BLOCK_EXEC_REF_FIELDS`, `BLOCK_FORBIDDEN_FIELDS` |
| the pattern value `"neural_block"` (sidecar, manifest, `raptor.pattern_loaders` key) and the C++ `kNeuralBlockPattern`, `kNeural*Fields` | `"graph_block"`, `kGraphBlockPattern`, `kBlock*Fields` |

## 0.7.2 (2026-10-29)

This section covers what changes from 0.7.1; the notes for 0.7.0 and 0.7.1 are on the [GitHub releases page](https://github.com/amasat01/eagle/releases). Names that left are in the table at the end.

### Added

**eagle no longer needs numpy or cupy.** Planes are `eagle.Array`, eagle's own array over aether memory, on the CPU and the GPU. The array layer is eagle's own C++ (host and device allocation, fill, copy, the array operations eagle's graphs use), so the CPU route needs no CUDA toolkit or driver. NumPy, CuPy, torch, JAX and Warp stay what they were: libraries you can hand arrays to and take arrays from, through DLPack, `__cuda_array_interface__` and the buffer protocol.

**`Array.to(framework)` and `returns=`.** `a.to("numpy" | "cupy" | "torch" | "jax" | "warp")` gives the array in that library, sharing memory where the library can. `plan.run(..., returns="numpy")` does it for every result. If the library is missing, `to()` raises `ImportError` with the install line, and `returns=` warns once and returns `eagle.Array`.

**`with eagle.stream(s):`** sets the stream eagle works on. With none open, eagle uses the default stream; it never reads CuPy's or torch's current stream. `s` is a raw handle or any stream object with `__cuda_stream__`, `.cuda_stream` or `.ptr`; `stream=` does the same for one call, where a door takes one. A raw int handle is yours to keep valid: eagle does not check it.

**`eagle.fft`.** Batched C2C, R2C and C2R transforms as graph steps, on the CPU and the GPU, legal inside a capture. Complex data is a float array with a trailing axis of 2 (re, im). The transforms take NumPy, CuPy, torch or any DLPack array as well as an `eagle.Array`, and write the output in place (a read-only output is refused by name). `eagle.fft.vjp` and `jvp` are graph steps too, and `eagle.diff.Reverse` pulls an FFT back. The GPU needs cuFFT (`pip install aether-dsc[cufft12]` or `[cufft13]`); without it the call says so. Needs `aether-dsc>=0.7.2`.

**Lane sets from the host.** `eagle.IndexSet.planes(mask_or_ids, extent)` builds the `active_map` and `active_count` planes of a kernel declared with `lanes=IndexSet()`, 32-bit, or 64-bit past `2**31 - 1` lanes. `eagle.check_index_set(map, count, extent)` checks them: every id in range, none twice. `plan.run` and `bind` run it; run it yourself after rewriting a bound map in place, because a captured graph replays without checking.

**A batch size that changes between launches.** `bind(..., capacity=n_max)` on a kernel built with `IndexSet(prefix=True)` makes the count plane for you; `bound.set_count(m)` then runs the first `m` lanes of the same bind and the same captured graph. A count above the capacity is refused by name.

**Large matrices and keyed sums in one plan.** Kernels that hawk splits into team stages (LU and Cholesky solves past 32 by 32, QR least squares, keyed block sums, ordered scatter) run through `Plan.run`, `bind` and graphs. The stages are captured and replayed bit for bit. A bind whose scratch is larger than the free device memory is refused with the byte sum and the stage. Keyed outputs come back as `(*payload, keys)`.

**Ordered scatter.** eagle refills an ordered scatter's key log on every launch, graph replays included, and reports a key outside the target by name. The error is raised at eagle's next wait: stream synchronise, eagle read-back, device synchronise or the next launch. No device synchronise is added.

**Launch failures are named.** eagle reads the launch status after every device launch (eager, graph instantiate and replay) and raises a failure that names the kernel. A bind whose per-thread local memory cannot fit the device is refused by name.

**GPU plugin on Linux aarch64.** The aarch64 wheels carry the CUDA plugin, built and load-tested without a GPU; it has not run on one. `python -m eagle.cuda --selftest` prints what your machine can do (exit 0 pass, 1 fail, 2 no driver); paste its report in an issue. CuPy's own wheels stop at Python 3.14 on aarch64, so the CuPy extras do not resolve on 3.15 and 3.15t there.

**GEMM through the plugin.** The GEMM node loads cuBLAS at run time (`EAGLE_CUBLAS_LIBRARY` names the library) and has an OpenMP twin on the CPU.

### Changed

- `numpy` is no longer a dependency. Install `raptor-eagle[numpy]` for the NumPy bridge. `aether-dsc>=0.7.2`; the `torch` and `jax` extras ask for `raptor-hawk>=0.7.2`.
- Results are `eagle.Array`: what `plan.run` returns, and the fields of `Simulation`, `Record` and `Gradients`. Use `.to("numpy")` or `returns=` for another type, or hand the result to a library through DLPack.
- A complex array is refused by name; pass its `(re, im)` pairs as a float array with a trailing axis of 2.
- The seam is 1.7: `device_synchronize`, `set_device`, `device_count`, `stream_is_capturing`, `module_load`, `module_function`, `module_release`, `launch_raw`, `cell_op`, `memcpy_strided`, plus the event and GEMM entries.
- The C++ registries read the sidecar's box partition; a partition that cuts a box is refused by name.

### Removed

| Gone | Use instead |
|---|---|
| `eagle.to_cupy(x)` | `eagle.to_array(x)` for an `eagle.Array`, then `a.to("cupy")` or `cupy.from_dlpack(a)` |
| `eagle.np_dtype(name)` | `eagle.dtypes.dtype_of(scalar_type)` (an `eagle.DType`) or `eagle.DType` |
| elementwise comparisons on `eagle.Array` (`==`, `<`, ...) | compare on `np.asarray(a)` or `a.to("numpy")` |
| a NumPy or CuPy array as the result of `plan.run`, `simulate`, `Record`, `Gradients` | `eagle.Array`; `.to("numpy")`, `.to("cupy")` or `returns=` |
| `numpy` installed with eagle | `pip install raptor-eagle[numpy]` |
| eagle following CuPy's current stream | `with eagle.stream(s):` or `stream=s` |
| `Adapter.to_cupy`, `from_cupy`, `from_numpy` (`eagle.origin_adapter`) | `to_array`, `from_array` |
| `eagle.interop.external_stream(ptr)` | `eagle.stream(ptr)`, or `eagle.interop.scoped_stream(ptr)` |

## 0.6.4 (2026-10-22)

**A run follows its arrays' GPU.** `plan.run`, `Plan.bind(...).launch()`, plan graphs and `eagle.reduce` run on the GPU their arrays live on, whatever device is current or the kernel was loaded on (before, a kernel loaded on one GPU failed with `invalid resource handle` while another was current, and a correct run on the second GPU was refused). Arrays on two GPUs are refused by name, as is a pipeline given a plan of another GPU. `device=n` on `plan.run`, `Plan.bind`, `Graph.build` and `eagle.reduce` is checked against the arrays and never moves them. A JAX function is kept per GPU, so one function per GPU coexist. Smaller changes: `_core.run_device` and `DeviceKernel.run` take `device=-1` (a stream of another GPU is refused by name), `LoadedKernel.function(device)` loads the kernel per GPU (`.fn` and `.device_id` stay), `GraphPipeline(device=-1)`, and `refence` and `device_props` default to `device=-1`, the current GPU (it was 0; the same on one GPU).

**`until_done` takes any DLPack array.** JAX, torch, CuPy and NumPy planes are read in place; a host plane runs on the host, a device plane on the device, and a mix is refused by name. An array of another framework is never written: `Runner.result(name)` returns the answer as a new array of the caller's type (a NumPy or CuPy plane is still written in place).

**The CPU host runs float32 plugins.** `eagle::cpu::PluginRegistry32` (and `HostPluginLibrary` for `scalar_type: float32`), for C++ users running plugins on the CPU, runs float32 plugins beside the float64 `PluginRegistry`; a real uniform is narrowed once at bind, and a sidecar whose `scalar_type` is the other one is refused by name.

**The C++ registries own the finished counter.** A kernel that counts finished samples (`finished_count`) needs no table from you: the host and device registries allocate it, zero it at the start of each run and bind it; `consolidate("finished_count", ...)` is refused by name, as `until_done` refuses the plane.

**Host plugin manifests.** A manifest entry may name `"format": "host"` (a host shared library); `eagle::cpu::PluginRegistry::load(manifest, dir)` loads it, and the device registries refuse it by name.

**Cells fold across MPI ranks.** A kernel that reduces over samples runs under `eagle.exec.RankPartition`: the ranks are cut at whole rows of 32 samples and the rows are gathered, so every rank gets the single rank's cell bit for bit. `eagle.plan(..., policy=)` sets how the cells are finished, as in `eagle.reduce`.

**The JAX, torch and Warp bridges take `policy=`** (`"compensated"`, `"ordered"` or `"auto"`, as `eagle.reduce`) for how a sum over samples is finished.

**`grad=False` marks a node as not differentiated.** `Graph.add(..., grad=False)` and `eagle.graph.opaque(..., grad=False)` (a controller that writes a step size, say): a recorded run and `eagle.diff.Reverse` skip it, so it needs no vjp and no gradient goes back through its outputs. A `repeat_while` body may be a tuple of parts, including a `skippable`; a reverse skips a loop of `grad=False` parts and refuses a differentiated part inside a loop by name.

**A node in a recorded loop reads more.** It can read a plane an earlier node writes (the reverse runs the nodes last first and passes the cotangent back) and a `Param` (its gradient sums over the steps). A loop with a node takes `events="refine"`: the node runs from the state before each sample's stop step, and the reverse takes its vjp there.

**Fixed: wrong answers when a torch `CUDAGraph` is a node of a recorded run on the GPU.** It was replayed on a stream not ordered against eagle's launches, so a run that did this on a 0.6 release may have given wrong results; re-run it. A node after the plan stays refused; the `[node, plan]` form covers it.

**Fixed: CuPy could not compile after JAX started on CUDA 13.** With NVIDIA's pip wheels, starting JAX's CUDA plugin before CuPy's first kernel compile made NVRTC fail with "failed to open libnvrtc-builtins.so.13.0". `import eagle` now loads the wheels' NVRTC builtins library first, so the order no longer matters.

**Fixed: wrong torch gradients in 0.6.3.** If you trained through the torch bridge with a kernel that carries state and some samples finish early, the gradient of its `Param` was too large (it also summed the steps a finished sample never took); it now matches finite differences. Re-run any training done on 0.6.3 that used this.

**`vmap` over a batch of `Param` values is one launch** in the JAX and torch bridges: each sample reads its entry of a table, and the gradient of an entry is the sum over the samples that read it. A kernel that reduces over samples itself, or has a `jump=` plan, still runs one launch per entry.

**Forward mode through a kernel that carries state.** `jvp` and `jacfwd` now work in the JAX and torch bridges on a kernel with state.

**`Guard(active_set=True)` in the JAX bridge.** A kernel built with it runs on every sample.

**Wheels.** Linux aarch64 and macOS arm64 wheels, and Python 3.15 and 3.15t wheels for every platform (the other versions are CPython 3.9-3.14 and free-threaded 3.13t and 3.14t). The GPU plugin ships in the x86_64 wheels only.

## 0.6.3 (2026-10-20)

**Cells are the only record of a reduction over samples.** A hawk kernel that stores `hawk.all_samples(x).sum()` (or `.mean()`, `.max()`, `.min()`) to a `Mutable` output writes rows, one partial per 32 samples, and every door finishes them into the cell with `eagle.reduce`: `eagle.deploy(...).run` and `eagle.simulate` return the cell as a one-element array (one element per column for a vector cell), and the JAX bridge finishes it inside the same XLA call under `jit`. The row scratch is made once per kernel and sample count, so it is safe inside a captured graph. The doors read a sidecar's `cells` and no longer its `sample_sums`.

**Kernels split in stages run in every door.** A hawk kernel that reads a value reduced over samples arrives as stages, `<name>`, `<name>_2`, ...; eagle runs them in sequence with the cells finished between them, in `deploy`, `simulate`, the graph loops, the vjp doors and the torch, Warp and JAX bridges. A cell only a later stage reads stays internal. Supplying a cell the kernel computes itself is refused by name.

**`eagle.reduce` takes `policy=`.** `"compensated"` (the default) is an accurate sum; on the GPU its bits can differ from run to run. `"ordered"` combines the leaves pairwise, level by level: the same bits on every run, thread count, CPU and GPU. `"auto"` is `"compensated"` in this release. `op=` adds `"min"`, and a 2-D plane reduces per column. Integer sums, `"max"`, `"min"` and `"all"` are exact and ignore the policy.

**Exact float64 sums on GPUs with slow FP64.** There a float64 sum adds each term exactly into a wide integer with integer instructions only and combines the leaves in the fixed pairwise order under both policies: the same bits on every run, host and device agree, and it is about 2.5 times faster on those GPUs.

**Gradients through cells and stages.** The vjp doors and the JAX bridge differentiate kernels with cells and kernels split in stages.

**Sidecar schema v3.** `cells` replaces `sample_sums`, and a split kernel adds `stages`. eagle loads v1 to v3 and needs `raptor-core>=0.3.3`; the `torch` and `jax` extras ask for `raptor-hawk>=0.6.3`. An eagle that predates v3 refuses a v3 artifact.

**A captured plugin launch goes through `Graph::addNode`.** A kernel launched through the driver API (a plugin's `CUfunction`) used to fail `addNode` with `cudaErrorInvalidDeviceFunction`; it is now read and patched through the driver, so `Launcher::setLogicalSize` resizes it like any other kernel. The C++ examples now wrap a capture as `addNode(eagle::cuda::CapturedGraph{ capturer.end() })`; the bare `addNode(capturer.end())` they showed does not compile.

**A JAX node on a multi-GPU host reads on its own device** even when an earlier JAX call left another device current.

**Limits.** Inside `jit` a cell is finished with the default policy; the bridge has no `policy=` yet (0.6.4). Finish the rows yourself with `eagle.reduce(policy="ordered")` where the bits must be fixed. A rank fold of cells is refused by name (0.6.4). Five recorded-loop limits (`run-vjps-*`: a node after the plan, a node reading another node's plane, a node reading a `Param`, `events="refine"` with a node, a captured node vjp) move from 0.6.3 to 0.6.4.

## 0.6.2 (2026-10-18)

**Graphs run on the GPU their planes live on.** On a machine with several GPUs, a graph now builds and launches on its planes' device from any thread, and a JAX call between eagle launches no longer moves it (before, a launch from another thread could fail with `cudaErrorInvalidResourceHandle`, and a JAX node could hit a capture error).

**JAX is certified.** Five rows (`JX-IN-CUDA-ALIAS`, `JX-IN-WRITE-REFUSED`, `JX-OUT-CUDA-ALIAS`, `JX-IN-CPU-COPY`, `STREAM-JAX-PRODUCER-ORDER`) cover JAX arrays: zero-copy in for read-only roles, zero-copy out (the JAX array is eagle's own result buffer, never written again), and a device-side wait for a JAX operation still running. JAX arrays are immutable, so a JAX array passed as `out=`, as `terminated` (unless the plugin declares it read-only), as a `Mutable` plane, or as a written host buffer (`host_ptr(..., writable=True)`) is refused by name instead of copied. A CPU result for a CPU JAX input is now placed on the CPU device. JAX publishes wheels for Python 3.12 and newer, and no 3.13 free-threaded build; install it with the new `jax` extra on those, plus JAX's own `jax[cuda12]` or `jax[cuda13]` for GPU arrays.

**JAX FFI rows.** Four rows certify `eagle.frameworks.jax`: `JX-FFI-CPU-ALIAS`, `JX-OUT-XLA-OWNED`, `JX-JIT-INVARIANCE` and `STREAM-JAX-FFI-ORDER`, each on the CPU and CUDA legs it declares. The completeness gate now counts a row only if its test ran and passed on every leg (a deselected or skipped row is red), which needs `raptor-core>=0.3.2`.

**hawk kernels are JAX functions.** `eagle.frameworks.jax` runs a hawk kernel under `jit`, `vmap`, `grad`, `jacfwd` and `jacrev` to any order, on the CPU and the GPU, with outputs XLA owns, `donate_argnums` honoured, and the kernel on XLA's own stream (no host wait). Carried-state planes alias input to output, `wrt=()` runs forward-only, a kernel that finishes its own samples needs no `steps=1`, and refusals name your kernel. It needs `jax>=0.11.2` (the `jax` extra also asks for `raptor-hawk>=0.5.1`) and, as for the certified rows, Python 3.12 or newer. Refusals say the way out: mixed float32 and float64 planes (cast to one), forward mode of a kernel that carries state (use reverse mode), and `function()` on an `active_set` kernel (run it with eagle). A new small library, `libeagle_xla.so`, carries the call.

**A carried-state kernel under `vmap` no longer reads zeros.** XLA can hand a batched call a result buffer other than its operand; the handler now copies the operand into the result itself, so the kernel starts from the right state and finishes. The copy is the new seam entry `eagle_backend_memcpy_device` (minor 4).

**`eagle.frameworks.jax.node(fn, reads=, writes=, name=)`.** Runs a JAX step between eagle launches, ordered on the stream, and keeps its results until their copy has run; carried state differentiates through the step's vjp. On the CPU it no longer needs cupy: cupy is imported only for device arrays. On a GPU a JAX node runs between launches, not inside `until_done`'s graph (XLA owns its memory): drive the loop yourself, or put the batch inside `jit`.

**The backend seam is at minor 4.** Minor 2 added `eagle_backend_memset_device` (zero an XLA output without a sync, capture-legal), minor 3 `eagle_backend_capture_add_child` (insert a framework's CUDA graph as one child node) and minor 4 `eagle_backend_memcpy_device`. Each is bound by symbol, so the presence of a symbol is the capability.

**The torch bridge covers more.** One generic launch op gives derivatives to any order, `torch.func`, float32, and `Param` values read from a device plane, loop bodies included; a carried-state kernel steps in place and differentiates through the step vjp; and the op works inside `torch.compile` (first-order reverse mode there; run forward mode and double backward outside it). `torch.compile` needs torch 2.4 or newer (the floor stays 2.2: on an older torch run the step eagerly). A kernel that finishes its own samples returns a fresh `Terminated` mask and leaves yours untouched: keep the returned mask as the next step's.

**Warp programs call hawk kernels.** A hawk kernel runs inside a Warp program: stream-ordered, capturable in `wp.capture_begin` (call `fn.prepare(mode, device)` first, since a build cannot happen inside a capture), writing into Warp arrays given as `out=`. State kernels run in a loop and differentiate through `wp.Tape` (reverse mode only; use the JAX bridge for forward mode). A Warp program that moves its tape fails by name.

**CuPy and NumPy.** `Plan.run` follows the current CuPy or torch stream. An `out=` that is non-contiguous, of the wrong dtype or on the wrong device is now refused by name instead of written back through a copy: pass a contiguous array of the right dtype and device. NumPy calls still block, since host arrays have no stream.

**Your own code in a graph, by name.** `opaque()` and `child()`, and `Graph.add` and `add_node`, take `name=`; a recorded step refuses two nodes with one label. A node declares its tier (captured, stream-ordered or host), and a child graph carrying a node type a loop body forbids is refused by name. `until_done` accepts captured per-step nodes in its step list, and refuses cadence, reorder, tier and record shapes it cannot honour by name. A stream or host node cannot run inside a stepping loop's device graph: capture it, or call `runner.run()` with `max_steps=k` and run your code between.

**Gradients through a recorded run that runs your model.** `reverse(record, seeds, vjps=)` differentiates a recorded stepping loop whose step runs your model before the kernel, through your vjp; the result matches pure torch autograd. A recorded run also accepts stream-ordered and host nodes. In a recorded loop write the step as `[node, plan]`, give a node per-sample planes (not a `Param`) and no plane another node writes, and use `events="step"`; these lift in 0.6.3.

**The shipped CUDA plugin covers every architecture.** `libeagle_cuda` is built for all 15 architectures from sm_60, plus `compute_100` PTX for newer GPUs, for about 130 KB more; the build-info string and the ship-build check agree on that list.

**Performance cards.** Cards kept in git hold the summaries, fits and metadata; the raw rows are release assets. CI downloads the full rows and fails on a missing or altered one. Slim cards keep the top SM clock.

**Interop guides, tutorials and demos.** Guides for JAX, torch, CuPy/NumPy and Warp, tutorials 12 to 18 (torch net in a stepping loop, a Warp kernel inside a graph, a JAX model between launches, the eagle batch inside `jit`), and the early-termination and zero-copy interop demos with notebooks and cards, which moved here from raptor-core. The matching certification rows are in raptor-core 0.3.2.

**Build warnings fixed.** The build-info architectures string now lists SASS and PTX in a short form (`61,70,90/90`) so the full list fits its buffer, with a compile check (before, it was cut at 127 characters); the build links libgomp; test markers are registered; Doxygen builds under strict warnings; the Pages actions use the Node 24 releases.

**Kaggle GPU workflow.** A Kaggle T4 workflow runs the GPU interop rows and the notebooks, from a copy of the suite outside the checkout, and reports results even when the kernel ends in error.

**Efficiency table.** The table quotes `eagle.simulate`, the same arm as the landing site.

**NumPy and torch floors.** `numpy>=1.26` and `torch>=2.2` are declared, with a floor lock and a test that keeps the two in step. `raptor-core>=0.3.2` carries the JAX rows.

**docs-fresh tells its failures apart.** `tools/docs_fresh.sh` exits with a different code for stale docs, a missing card and a missing tool.

**Profiling kit.** The card kit gains a short `nsys` and `ncu` profiling run: launch and chunk sweeps, comparison of every eagle path with Warp, slot fill and crossover reports, clocks locked and chunk lengths pinned, FP64 and FP32 kernels. It supports aarch64 (toolchain and cards-cpu locks picked by `uname -m`) and CUDA 13 (`--cuda 13`); the CUDA 12 profile runs on 12.9 and `--cuda 12.6` keeps the lock for pre-Turing parts. Band captures are profiled as an eager loop, counters are `uint32`, a test guards the locks, and split card runs load the card scripts of the eagle source they measure. The bootstrap uses a conda frontend from `PATH` only when it answers like one.

**Reproduction locks.** The `pypi-*` locks pin eagle 0.6.2 and hawk 0.5.1.

## 0.6.1 (2026-10-15)

**Torch tensors on the CPU under older NumPy.** With NumPy older than 2.2 (Colab ships 2.1), NumPy imports every torch tensor read-only, so `eagle.simulate` refused CPU torch outputs as not writable. The torch bridge now checks the tensor as before and then works on torch's own NumPy view of the same memory, which is always writable. A test makes NumPy's import read-only and checks the outputs are written.

**Colab and Kaggle setup cell.** The first cell of every docs notebook installs the CUDA 12 or CUDA 13 extras to match the runtime (Colab's GPU runtime is CUDA 13) and says plainly when it runs on the CPU and how to get a GPU. It installs the family's own packages with `--upgrade`, so a runtime that kept an older release gets the current one.

**Notebooks checked the way a Colab user runs them.** `make nbcheck-hosted` (and `nbcheck-floor`, `nbcheck-hosted-gpu`) runs every docs notebook against the built wheels in a pinned copy of Colab's environment, setup cell included.

## 0.6.0 (2026-10-14)

**Register gate by toolkit.** The card register gate holds its register and arithmetic pins per CUDA release (12.6, 12.9 and 13.4 measured), compares each build with the pins of the `nvcc` that compiled it, and skips with a reason when that release has no pins.

**Grouped reorder kernels.** `reorderDevice` moves planes in groups: one stage kernel and one place kernel per group of up to 64 planes that fit the staging area (the widest plane's size per sample by default, so existing scratch stays valid), plus a final words kernel, instead of two kernels per plane. Each kernel's grid is `min(ceil(n / 256), 4 * multiprocessors)` blocks striding over `[0, span)`, and `ReorderPlane` order and results are unchanged byte for byte. Passing `stageBytesPerSample` to `reorderDevice` / `reorderHost` and sizing the scratch with the new `reorderScratchBytes(n, planes, nPlanes, stageBytesPerSample)` overload makes the groups larger; the host face processes the same groups.

**Mapped pinned host planes.** A reorder or restore plane may live in mapped pinned host memory (SoA, at most 16 bytes per element, results identical to device memory); `eagle::filtering::classifyPointer` and `checkPlanesResident` classify a pointer for a device and refuse pageable or other-device planes by plane index (per call only under `EAGLE_DEBUG_MODE`), exposed as the plugin symbol `eagle_backend_pointer_residency` (seam minor 1, additive) and `eagle._core.pointer_residency`, and `ActiveSet.own` on a device set accepts a numpy plane that is mapped pinned memory and names the fix for a pageable one.

**resetDevice.** `eagle::filtering::resetDevice(perm, inv, indexMap, count, span, n, stream)` gives `perm`, `inv` and (when non-null) `indexMap` the identity and sets `*count = *span = n` in one capture-legal kernel, with the host twin `resetHost`; it is bound as `eagle._core.reset_device` and the plugin symbol `eagle_backend_reset_device` (seam minor 0 to 1, additive), and `ActiveSet.reset` on a reordering device set uses it.

**Blackwell in the wheel.** The wheel's CUDA plugin carries SASS for Blackwell (sm_100, sm_103, sm_120, sm_121) beside the older architectures, so B200 and RTX PRO 6000 find native code and need no first-use JIT (sm_120 measured: the RTX PRO 6000 Blackwell Server Edition has full RK4 and RK7(8) cards; sm_100, sm_103 and sm_121 are not yet run on hardware), and PTX at compute_100 beside compute_121 so Jetson Thor under a CUDA 13 driver (sm_110) JITs instead of failing; the publish workflow fails a wheel whose plugin does not list `100-real`, `120-real` and `100-virtual`; the install and build-options pages gain a driver-requirements table.

**Launch sizing and cadence.** The persistent launch puts `ceil(1 + 16 / issue)` warps per scheduler partition on each SM (5 on a full-rate FP64 part, 2 on a 1:32 or 1:64 one), held between two warps and the smaller of the register-limited residency and the drain limit `n * f / (2 * SMs)`, where `f` is the step fill read back from the previous run (0.5 on the first); a residency under the saturation count is taken whole as one block. Between the sure fused and sure persist batches (see Automatic entry pick) the fused and persistent entries are timed against each other: a spread batch is where a persistent launch's refills can cost more than the fused entry's idle lanes, and only the wall says which. A banded run compacts every `2^round(log2 sqrt(2R / h))` steps, `R` being a compaction's cost in steps of a full-live launch (priced by the cost model on a device) and `h` the rate samples finish at; a launch in which nothing finished runs the longest allowed. A register bound is attached to an entry only when its launch asks for more threads per SM than it holds, and kept only when it spills nothing new, fits the edge and grows the code by at most 4 %: the oscillator persist entry on an A100 (36 registers, 640 asked, 1536 held) is no longer recompiled. `BoundPlan.entry_reports()` gained `text_bytes` and `demand`, and `Runner.launch_policy` reports the persist block and grid, chunk, fill, `R` and `k`. A persist entry is launched with a chunk length of the power of two nearest `sqrt(8 * m * SMs * claim / (ops * issue))` steps held to 2..32 (a claim-cost model scaled by the SM count; `claim` is the cycles one warp's claim holds the chip, a device-class constant: 12 on Pascal, 1 on later parts; no clock term), `m` being the previous run's mean steps, `ops` the step's floating-point operation count from the artifact's sidecar and `issue` the cycles one warp instruction of the precision takes; once the chunk is known the threads per SM gain one warp per partition for a chunk head's fetch latency. A probed runner refits only when the step fill (to 0.01) or the steps change, and drops the persist entry's stored wall when the refit changes the launch, so it is timed again on the new geometry. The internal runner keyword `_chunk` pins the chunk and turns off its refit. The new rules are plain C++ (`eagle/policy/Launch.h`) and bound as `eagle._core.persist_threads_per_sm`, `persist_chunk` (taking the compute capability, SM count, FP64 ratio, precision, `ops` and mean steps), `band_k`, `band_rate` and `bound_demanded`.
`BoundPlan.launch_persist`/`prepare_persist` take `chunk` (default 32), the steps
between the warp-converged persist entry's chunk heads, a power of two from 1 to
2**20, and refuse a block that is not a multiple of 32. `RunReport.lane_utilisation`
is now `RunReport.slot_fill`: the steps run over the entry's chunk slots (a lane
waiting masked for the next head is an empty slot).

**Compaction cadence.** A banded run's compaction cost now carries the graph gap between a compaction's kernels, and the memory traffic of a step is priced against the device's bandwidth (`memoryClockRate * memoryBusWidth * 2 / 8`, from the owned planes' bytes per sample): a step bound by memory hides most of the arithmetic dead lanes would waste, so the run compacts less often, while a compute-bound step is priced as before. `eagle._core.band_rate` takes the optional `mem_clock_khz`, `bus_width_bits` and `bytes_per_sample`; the band and the persist chunk now read one step operation count (`eagle._until_done.ops_per_step`).

**Automatic entry pick.** A batch of at least eight times the threads the persistent entry keeps resident across the device takes the persistent entry, and one of at most a quarter of what one fused wave holds takes the fused entry, from the first run and without timing the other (`PICK_PERSIST_MULTIPLE` = 8, `PICK_FUSED_DIVISOR` = 4): the entry the size rule names is the one expected to win there by a wide margin. In between, the runner times both entries (the first run takes the size pick, the second the other entry, the 2 % hysteresis keeps the pick on a tie). The other entry is timed again only when the readback moves to another regime (`S` to the nearest power of two below, `f` to one decimal), no longer every 64 runs, so a settled run never repeats the slower entry. A runner that times both entries leaves its pick in a process-wide cache keyed on the device, the kernel, the precision, the batch size and the readback regime, and a later runner with the same key takes it untimed; nothing is written to disk. A model of the persistent entry's wall over the fused entry's (`eagle._core.entry_ratio`) is recorded with each readback in the runner's pick state, for study; it does not pick. A runner's pick is one immutable value replaced whole, so reading it from another thread needs no lock. `RunReport.mapped` counts the samples the launches ran over, summed over the launches, so the bytes a run issued can be computed exactly.

**Host dispatch cost.** On the host a launch now costs the slowest of its arithmetic, its dependent chain and its memory traffic: a branch's longest chain of dependent operations is counted per precision, a loop the compiler leaves scalar pays that chain at `HOST_CHAIN_SECONDS` per operation, and a vectorised loop runs its arithmetic `HOST_VECTOR_WIDTH` times faster and pays no chain. A dispatch rendered as a switch keeps the fused loop scalar. Plane writes are counted apart from reads when hawk reports them (otherwise every plane read is taken to be written), and a float32 calibration keeps the step's own vectorised flag. `benchmarks/reproduce/calibrate.py` writes schema 2: the chain lengths per branch, a four-chain unit that separates chain latency from throughput, and the host profile hawk compiled with, so the fit can be refreshed. The fit was refused on every machine tried, so 0.6.0 ships the default host cost constants; no per-machine calibration is shipped.

**Card scripts.** The perf and RK78 cards write schema 3: the bytes a run issued come from its own report (`RunReport.mapped`), a library that is not installed is listed in `arms_not_run` instead of failing the card, and each arm records `tail_floor_ms` and `first_call_ms`. Counter planes are integers, the slot-fill column uses the `slot_fill` name, and the memory baseline is taken before the warm-up.

**Plane dtype check.** `Plan.bind` (and `rebind`, and `Plan.run` for integer and bool planes) now compares every plane's dtype with the one the artifact's sidecar declares in `arg_dtypes`. Before, an int32 array bound to an `Index` plane declared int64 was accepted and the launch read past the plane and crashed. It is now refused at bind time, naming the plane, both dtypes and the fix (`pass where as int64: where.astype(np.int64)`); nothing is cast silently, and the launch path pays nothing.

## 0.5.1

**Graph-handle leak fix.** `Graph::addNode` rejects borrowed temporaries at compile time; wrap `end()`/`Scan::graph()` in `CapturedGraph` (`addNode(CapturedGraph{ capturer.end() })`). The borrowed `cudaGraph_t` overload never destroyed its input, so a temporary handle leaked; it now takes `const cudaGraph_t&` and the rvalue form is deleted. Lvalue borrows and `CapturedGraph` calls are unchanged. `StreamCapturer::end()` and `Scan::graph()` are now `[[nodiscard]]`, and the internal call sites that leaked (`Scanner`, `Slice`, `Scan::launch`) are fixed. The owned `CapturedGraph` overload of `addNode` gained a scalar `idealBlockSize` (default 0) applied to every kernel when the graph carries no per-kernel table.

**Sanitizer gate.** A CI job runs the CPU suite under AddressSanitizer and UndefinedBehaviorSanitizer, and `tests/sanitize/sanitize_gate.sh` runs the CUDA suite under compute-sanitizer (memcheck, racecheck, synccheck, initcheck) and valgrind. Planted canaries must trip every tool, so a gate that stops instrumenting goes red (`tests/sanitize/README.md`).

## 0.5.0 (2026-10-09)

**Free-threaded CPython, GIL-free.** The compiled core now declares free-threading
support, so on 3.13t and 3.14t eagle runs without the GIL and the GIL stays off after
import. Python-side state is thread-safe: any number of threads may build, plan and
cache concurrently, distinct objects need no synchronisation, and one stateful object
(a stream, capture, launcher, graph, plan and so on) shared between threads is
memory-safe with its calls serialised; the order of those calls is the caller's, as
for a NumPy array or a CuPy stream. CUDA graph capture is per thread: a nested capture
on one thread raises, and two threads may capture concurrently. GPU routes are
supported on free-threaded 3.14; on 3.13t the CPU route runs. CI gained
free-threading stress legs, and `raptor-core>=0.3,<0.4` is now required for the
shared conformance harness.

**Wheel GPU code.** The wheel now ships GPU code for every architecture the CUDA 12.9
toolkit compiles from sm_60 up (Pascal through Blackwell), plus PTX for newer GPUs.

A per-sample plane whose shape reads both as component-major `(w, N)` and as
sample-major `(N, w)` (a `(w, w)` array, or a square matrix head with
`N == R == C`) is now refused, naming the argument, its shape, both readings
and the fix; before, it was silently taken as component-major, which transposed
a C-contiguous sample-major array. Say which axis holds the samples, zero-copy:
per call with `layout="samples_first"` or `layout="samples_last"` on
`Plan.run`, `Plan.bind`, `BoundPlan.rebind`, `eagle.until_done`,
`eagle.run_until_done`, `eagle.simulate`/`eagle.simulation`, the `Loaded*`
kernels and the torch bridge, or per array with the new `eagle.samples_first(x)`
/ `eagle.samples_last(x)` markers, which work for any shape, are refused when
they contradict the shape, and win over the call's `layout=`. hawk's markers are
accepted too (they share a small protocol, `__raptor_samples_axis__` plus
`.array`). Shapes that are not ambiguous behave as before. A plane literally
named `layout` can no longer be passed by keyword to these doors.

## 0.4.1

Wheels now cover CPython 3.9 to 3.14, plus the free-threaded builds 3.13t and
3.14t (manylinux_2_28 x86_64); the package requires Python 3.9 or newer. The
free-threaded wheels first appeared here; 0.5.0 declares GIL-free support for them.
The `cuda12` / `cuda13` extras pick CuPy by Python version (CuPy 14 on 3.10 and
newer, CuPy 13.6 on 3.9); on 3.13t CuPy 14 has no wheel, so those extras do not
resolve there and eagle runs on the CPU route. The package's own code no longer
uses `zip(strict=True)` directly, which needs Python 3.10.
Stream wrapping uses `Stream.from_external` on CuPy 14 (no more `ExternalStream`
DeprecationWarning), falling back to `ExternalStream` on CuPy 13.
Host buffer import on NumPy older than 2.1 (no DLPack read-only signalling, e.g. the
last NumPy for Python 3.9) now reads access from `__array_interface__`, so read-only
arrays import as read-only instead of raising or reporting `unknown`.

## 0.4.0 (first public release)

eagle is the RAPTOR family's GPU execution layer: kernel launch, CUDA
graph capture, a plugin registry, and a host/device dual mode, with a
Python package built on aether.

Adds the generic DLPack layer. `eagle.interop.import_buffer` turns any
DLPack, `__cuda_array_interface__` or `__array_interface__` producer
(numpy, cupy, torch, NVIDIA Warp, ...) into a zero-copy `BufferView` that
reports its `access`, `owner`, `producer` and `stream`, validates
`Requirements` with one named refusal per failed check, keeps the producer
alive, and re-exports through `__dlpack__` under the DLPack 1.0 stream
contract: an event record plus a stream wait, never a host synchronization.
The C++ half is `plugin/interop.h` over aether 0.2.0's
`aether/interop/Buffer.h`; `plugin/dlpack_bridge.h` now accepts CPU and
CUDA tensors of either DLPack generation and carries the read-only flag.
See the documentation's interoperability contract page.

Adds `eagle.frameworks.torch.function`: a hawk per-sample kernel as a
`torch.autograd.Function`. The forward pass runs the kernel, the backward pass
the reverse-mode kernel hawk derives from it, and forward-mode AD
(`torch.autograd.forward_ad`) the derived tangent kernel. CUDA tensors run
through eagle's launch path on torch's current stream, CPU tensors through
hawk's host runtime; planes cross zero-copy through `import_buffer`. A sample
marked by the kernel's `Terminated` mask contributes zero gradient. torch is
an optional extra (`raptor-eagle[torch]`); `import eagle` stays torch-free.

Splits the compiled package in two. `eagle._core` is now plain C++ with no
CUDA toolkit, runtime or driver dependency, so `import eagle` and every host
structure work on a machine without an NVIDIA driver. All CUDA work lives in
`eagle/libeagle_cuda.so`, a plugin that the core loads on first use through the
`eagle-backend/1` C seam (`python/src/seam/eagle_backend.h`). The plugin bundles
no CUDA runtime: the only CUDA library it loads is the NVIDIA driver's
`libcuda.so.1`, it shares the device's primary context with torch, CuPy or any
other CUDA user in the process, and one build serves CUDA 12 and newer drivers
(a capability group whose driver entry points are missing, such as conditional
graph nodes before a 12.3 driver, is reported unavailable on its own). `$EAGLE_BACKEND_CUDA` names a plugin file
to load instead. Without a usable plugin, a device call raises the new
`eagle.BackendUnavailable` (a `RuntimeError`) and states why;
`eagle._core.cuda_backend()` describes what was loaded. The Python API is
unchanged. The creators (`Stream`, `StreamCapturer`, `CaptureFork`,
`CaptureConditional`, `Graph`, `GraphComposer`) gain an optional `device`
argument; the default, -1, keeps today's behaviour: the device of the stream
passed in, or the current device.

Adds active-set compaction. `eagle.ActiveSet` gathers the samples a
`terminated` mask has not finished into an ascending index map and a count, on
the device (the CUDA backend's new `filtering` capability group, one symbol,
`eagle_backend_compact_device`: enqueue-only, so it records into a graph) or on
the host; a hawk kernel built with `Guard(active_set=True)` reads the map, so
live samples share warps while every plane stays in place. A bound host plan
over such a kernel runs only the live range. `eagle.compaction_body` builds the
`repeat_while` body that compacts every 16 steps (fewer than 4 is refused) when
a sample finished since the last compaction, and a `repeat_while` body may now
be a tuple of parts run in order, each a callable or a `Skippable`. The C++
twin is `eagle/filtering/Compact.h`; `cuda::Scan::enqueue` issues the scan
without capturing it.

Renames `GraphPipeline.stream_ptr` to `GraphPipeline.stream`, the family's
shared name for a stream handle. There is no alias.

Requires aether 0.2.

### Earlier development

Before this release, development built the header-only C++23/CUDA launch engine (graph capture,
plugin registry, host/device dual mode, conditional and forked capture, reductions and scans) and its
Python package on aether. This is eagle's first public release.

The finished count of a fast run is a word of the run's counter block: one
memset zeroes every counter and one transfer reads them back, with no
device-to-device copy, and `Simulation.run` no longer synchronises again after
a fast run's own blocking readback.

`EAGLE_CUDA_ARCHS` picks the CUDA architectures when `CMAKE_CUDA_ARCHITECTURES`
is not given: `native` (the default; with no GPU, PTX for the oldest
architecture nvcc compiles, at least `sm_60`), `all` (every architecture from
Pascal to Blackwell that nvcc compiles), or one architecture or a list.
Test fixtures follow the toolkit's oldest architecture, `cudaGraphGetEdges` goes
through the CUDA 13 compatibility shim, and device clocks are read as device
attributes. The Python package requires Python 3.10, and the `cuda12` and
`cuda13` extras pick the matching CuPy (`cuda` stays an alias of `cuda12`).

A fast run on an artifact whose entries count the samples finished on entry
(`entry_counts_finished`) zeroes the finished counter instead of launching the
mask-count kernel: one launch per run, as for a hand-written kernel. The
captured GEMM binds the CUDA 13 cuBLAS (`libcublas.so.13`) as well as CUDA
12's, and the C++ plugin host example uses the device's primary context, so it
builds on CUDA 13.

Above the device's resident capacity, a fast run picks its device entry per
run: the first run takes the size rule (the persistent entry), and when the
batch keeps most lanes busy -- its step fill, the steps run over the batch
times its longest sample, is at least `max(FUSED_MIN_STEP_RATIO, 1 - 12 /
step_ops)` -- the second run measures the one-launch fused entry and the
faster one is kept; a batch whose step fill is lower stays on the persistent
entry without a probe. The fill is read from the kernel's own step-sum
report on every run that decides and on one settled run in
`STEP_FILL_EVERY`; a change of the readback or of the fill re-opens the choice,
and the slower entry is measured again every 64 runs. `RunReport.mode` names
the entry a run took and `RunReport.probe` says whether it was a measuring
run; `_fast_mode=` still pins one entry. Settled runs are not timed, the
launch arguments are packed once per runner, `reset()` clears with two
memsets, and a fast-path runner allocates its active-set map only when a
graph path first needs it (4 MiB less at a million samples).

eagle's default CUDA architecture list keeps only the architectures the
installed `nvcc` still compiles, and the native module links the C++ runtime
statically only when the toolchain has a static `libstdc++`.

A host run's first call no longer rescans the system libraries for `dladdr`
on every entry lookup: it is found once per process, so the first
`until_done(...).run()` in a process is several milliseconds faster.

eagle builds with CUDA 13 as well as CUDA 12: the graph and capture calls whose
signatures CUDA 13 changed go through one wrapper each
(`eagle/cuda/detail/RuntimeCompat.h`), the device clock rates are read as
device attributes, and the driver-only CUDA plugin provides CUDA 13's
kernel-launch entry points and signatures.

With a usable GPU, `eagle.deploy` (and `eagle.simulate`) returns once the
device side is built; the host side builds on its own thread and the first
host run waits for it, raising its error if it failed. The loop's own small
CuPy kernels compile during the deploy too, beside the device build, so the
first device run compiles nothing. Explicit `targets=` build as before. A
default deploy now keeps its device and host builds in two cache folders, so a
cache filled by an earlier version builds once more. A process exits only
after a host build it started has finished, and a child forked while one runs
builds its own. `ActiveSet.reset` writes the identity map in place on the
device, so no batch-sized temporary is left in CuPy's pool.

The persistent launch sizes its threads per SM from the device's issue rate for
the step's precision (its FP32:FP64 ratio and SM layout), the batch size and the
step budget, instead of a fixed 256: float32 runs and short step budgets fill
the GPU, and a small batch keeps enough samples per lane for the drain.

A host run of an automatic artifact picks its pacing from the artifact:
`Runner.host_policy` defaults to `"auto"`, which is `"tiled"` when the host
entry's fused side is HAWK's tiled loop (its shared object exports
`<entry>_tile`, read by `eagle._host_loop.host_tile`) and `"measured"`
otherwise. `"tiled"` launches `steps_max` steps from the first launch, the last
cut to `max_steps`, with no one-step sweep phase and no probe; `"measured"` and
`"band"` are unchanged and can still be set. `HostTeam` hands out its tiles
with `schedule(dynamic)`, so one slow tile no longer holds the team's barrier
while the other threads idle; tiles and their triples are unchanged, so
results are too.

The public surface is trimmed before the first release. `eagle.__all__` drops
the names nothing outside eagle's own tests used: `from_dlpack` (use
`eagle.to_cupy`), `LaunchPlan`, `launch_plan`, `LaunchMixin`, `pure_origin` and
`DEFAULT_BLOCK` (still in `eagle.launch`), and `MemberHandle`, `RecordedSchedule`,
`NonToggleableMemberError` and `UnknownMemberError` (still importable from
`eagle.pipeline`). The empty `eagle.cpu` placeholder is gone; `eagle.cuda` now also
carries `CaptureFork`, `capture_snapshot_nodes` and `is_node_toggleable`. The
cache counters and resets used by eagle's tests are private (`_launch_plan_stats`,
`_coercion_stats`, ...), as are `plan()`'s test seams (`_gather`, `_exec_access`,
`_exec_op`). Removed with no callers: `eagle.exec.abi_version_of` (use
`eagle.abi.abi_version_of`), `HostTeam.tile_size`, `GraphPipeline.is_member_enabled`
and the `eagle.gemm.plan` dtype-name cache hooks. `eagle.dtypes`,
`eagle.roles.RECOGNIZED_PATTERNS`/`MANIFEST_FORMATS` and `eagle.launch.KERNEL_NAME`
are raptor's own objects, re-exported. The role groups live in `eagle.roles`
(`OUTPUT_ROLES`, `INPUT_ROLES`, `PER_SAMPLE_ROLES`, `STATE_ROLES`), and
`eagle.plan.residency(planes)` / `eagle.plan.device_resident(value)` are the one
residency rule `AutoPlan` and `eagle.simulate` share.

`eagle.until_done` takes a list of plans as ONE step that launches each in order
over one namespace of planes; `eagle.simulate` runs a several-kernel model
through it, so `Simulation.runner` is always the `Runner`. A compacting loop checks
`max_steps` once per `every` steps (documented; `RunReport.steps` counts every
step that ran). The plugin schema page moved to raptor's docs; eagle links it.

One sample runs through the same kernel as a batch. A value whose shape is a
plane's per-sample head (a Python number or 0-d array for a scalar plane,
`(w,)` for a vector, `(R, C)` or `(R*C,)` for a matrix) is one sample:
`Plan.run`, `Plan.bind`, `eagle.until_done` and `eagle.run_until_done` run it
as a batch of one through its zero-copy view, and `Plan.run` returns every
output in its head shape (a `numpy.float64` for a scalar, cupy arrays for
device inputs; a supplied head-shaped output is written in place and returned
itself). A shape that is also a batch stays a batch (`(1,)`, `(w, 1)`,
`(w, w)`), and batch calls are unchanged. Refused, naming the argument: a call
mixing one sample with a batch, a Python number under an output name, and a
number for a plane the bind doors would have to allocate (one sample is bound
as 0-d/`(w,)` arrays, written in place; the `terminated` mask is a 0-d bool
array or omitted). `eagle._layout.classify` answers `"single"` for one sample.

`eagle.plan.auto(plugin, **plan_kw)` returns an `AutoPlan` that runs where the
data lives: `.run`/`.bind` select the `HostTeam` plan (`.host`) when every
per-sample value is host-resident and the `DeviceKernel` plan (`.device`)
when any is device-resident, never by sample count. Data on both sides, and a
side the plugin carries no entry for, are refused naming the fix.
`eagle.until_done` and `eagle.run_until_done` accept an `AutoPlan`.

`eagle.deploy` (the same function as `eagle.plan.auto`, bound on first use so
`import eagle` still imports neither `eagle.plan` nor hawk) takes hawk kernels
directly. `deploy(kernel)` returns its `AutoPlan`; `deploy([k1, k2, k3])` builds the kernels into ONE bundle and
returns a tuple of plans in the same order. The build goes through hawk's
build and compile cache under `cache_dir` (default: hawk's cache), so a
repeat call, in the same process or a new one, compiles nothing; `targets`
defaults to `("host", "cuda")` when a CUDA device and a device compiler are
usable, else `("host",)`. Derived kernels (`jvp`/`vjp` built with their
primal, `steps=K`, a default automatic kernel and its `.step`) are inputs
like any other. hawk is imported only inside the call, so eagle imports without
it. Refused, naming the fix: an empty list, a list mixing a kernel and a
plugin, and `targets=`/`cache_dir=` on a built plugin. A built plugin is
taken as before. Tutorial 4 builds its three plans with one `eagle.deploy`
call.

`eagle.simulate(model, *, state, params=None, until=None, max_steps)` runs a
model on every sample until each one finishes, in the model's own words: the
`state` it updates (its `Mutable` planes: the caller's arrays, written in place
and returned; a `Mutable` left out is allocated zero-filled unless a kernel
reads its `.prior`), the `params` it reads (a `Param` takes one value shared by
every sample, a `Scalar`/`Vector` plane one value per sample, as the kernel
declares; the other kind is refused naming the fix, never broadcast) and a
required step cap. `model` is a hawk kernel, a list of hawk kernels (one step
in list order over one namespace of planes) or plans from `eagle.deploy`;
`until=` is the finishing kernel, placed last. One kernel runs through
`eagle.until_done` unchanged; several run as tutorial 4's composition
(`compaction_body` and `repeat_while`, one CUDA graph on the device), one step
per launch of each. The data decides where it runs (numpy and numbers on the
CPU, cupy on the GPU), and plain numbers are one trajectory, returned
head-shaped. The `SimResult` carries the state (as attributes and items),
`finished` per sample, `done`, `steps`, `status` (`"finished"` or
`"max_steps"`: the cap is a result, not an exception) and the `RunReport`;
`eagle.simulation(...)` is the prepared form (`.run()`, `.reset()`). Refused,
each in the caller's words: a name in both dicts or in the wrong one, an array
for a `Param` or a number for a per-sample plane in a batch, the names the door
allocates, a model with no finishing kernel, one name declared two ways across
kernels, kernels under different guards, a string, number or Python function
as `until=`, a state plane named like a result field, and a `.prior`-read
plane without an initial value. Recording along the way, fixed-horizon runs
without a finishing kernel and fusing a list of kernels into one launch are
not part of this release. The Python quickstart opens with it, and tutorial 4
opens with the one call and keeps the explicit loop as what it builds.

Breaking: a Mutable is a plain variable in a kernel body; `x.prior` and
`x[...] = e` are replaced by reading and assigning `x` (the old spellings
raise with the rewrite).
