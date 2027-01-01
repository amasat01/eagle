# Glossary

The words eagle's C++ documentation and headers use, each in a sentence. Terms shared by the
whole RAPTOR family (manifest, DLPack and so on) are defined once in
the [family glossary](https://amasat01.github.io/raptor/content/glossary.html). The words a Python user
meets (cells, gradients, seeds, events, memory budgets and the like) are in
[hawk's glossary](https://amasat01.github.io/hawk/content/glossary.html).

```{glossary}
active set
: The samples still running; the door's ``eg_compact`` keeps them as an index map instead of moving data.
bitwise
: Bit-for-bit reproducible: the same inputs give the same bits on every run and every thread count. Every sum over samples that eagle makes with the canonical tree is bitwise.
canonical tree
: The one fixed grouping of additions eagle uses for sums, so a total has the same bits for any thread count.
compaction
: Shrinking a per-sample array to just the samples that are still active, so later kernels launch over a smaller count; also called stream compaction.
dual-mode
: A source file that compiles both against CUDA and as plain C++ with OpenMP, with no change to the calling code.
generation
: Which launch a Record belongs to: 1 for the first launch, 2 for the second, and so on. It is how a reverse knows its Record is still the newest one.
graph
: A recorded, dependency-ordered set of launches (a CUDA graph on the GPU, a host executor on the CPU) that is built once and replayed many times.
graph capture
: Recording the kernel launches issued on a stream, instead of running them, into a graph that can be replayed.
guard
: The cell a conditional node reads: a skippable region runs its step only while the cell is non-zero. A recorded graph saves the value each launch saw, and the reverse replays it.
lane
: One execution slot: a position in the hardware or in a launch's sizing, such as a thread of a team, a lane of a warp or a slot of a packet on the CPU. A lane runs the work of one sample at a time. It is not a sample.
launch
: One submission of work: a single kernel call, or one replay of a whole graph.
Launcher (C++)
: ``eagle::cuda::Launcher``, the instantiated, replayable form of a graph; calling its ``launch()`` repeats the recorded work with no per-launch setup.
mask
: A per-packet record of which lanes are still active, so inactive lanes (or whole packets) can be skipped.
packet
: A fixed-size group of samples that the host launcher processes together with one SIMD instruction stream.
plan
: In eagle, a plan is a kernel bound to its data and ready to launch (``eg_plan`` in the door). The general meaning, shared by the family, is in the [family glossary](https://amasat01.github.io/raptor/content/glossary.html#term-plan).
Record
: What one launch of a recording run keeps for its reverse (``diff/Record.h``). Most of it is the run's own arrays, so it is only valid until the run goes again.
reduction policy
: How a floating-point sum over samples adds its leaf results (``eg_reduce_policy``): compensated (the default, accurate, not bitwise on the GPU) or fixed (a plain sum in a fixed leaf order, the same bits every run).
registry
: The table that resolves a compiled kernel by name so it can be called, streamed or put in a graph (``eagle::cuda::PluginRegistry``).
sample
: One of the N independent inputs of a batch: a particle, a trajectory, a row of a table. The same kernel runs over every sample, and eagle runs every sample through the same step. The slots that do the running are lanes.
```
