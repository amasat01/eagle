# Glossary

The words eagle's documentation uses, each in a sentence. Terms shared by the
whole RAPTOR family (manifest, DLPack and so on) are defined once in
the [family glossary](https://amasat01.github.io/raptor/content/glossary.html).

```{glossary}
active set
: The samples still running; the door's ``eg_compact`` keeps them as an index map instead of moving data.
adjoint
: The quantity flowing backwards through the graph: for an array ``p``, ``∂J/∂p``. A seed is the adjoint of an output; a gradient is the adjoint of an input. Where two nodes read one array, the array's adjoint is the sum of what flows back from each.
bitwise
: Bit-for-bit reproducible: the same inputs give the same bits on every run and every thread count. Every gradient eagle sums is bitwise.
canonical tree
: The one fixed grouping of additions eagle uses for sums, so a total has the same bits for any thread count.
cell
: One value for the whole batch, made by a hawk kernel that stores a reduction over samples (`hawk.sum(x)`) to a `Mutable` output. The kernel writes rows; eagle finishes them into the cell with the door's ``eg_reduce``.
compaction
: Shrinking a per-sample array to just the samples that are still active, so later kernels launch over a smaller count; also called stream compaction.
dual-mode
: A source file that compiles both against CUDA and as plain C++ with OpenMP, with no change to the calling code.
event refinement
: Locating a stop *inside* the step where its rule fires (``events="refine"``), so the stop time is a real number with a derivative instead of a multiple of the step.
generation
: Which launch a Record belongs to: 1 for the first launch, 2 for the second, and so on. It is how a reverse knows its Record is still the newest one.
gradient
: What comes back: ``∂J/∂input``. For a per-sample input, one value per sample (in sample order); for a parameter shared by every sample, one value, summed over the samples.
graph
: A recorded, dependency-ordered set of launches (a CUDA graph on the GPU, a host executor on the CPU) that is built once and replayed many times.
graph capture
: Recording the kernel launches issued on a stream, instead of running them, into a graph that can be replayed.
group
: A count of consecutive lanes, the unit in which finished samples are compacted away; a kernel that needs it declares it in its description's `launch.sample_space`.
guard
: The cell a conditional node reads: a skippable region runs its step only while the cell is non-zero. A recorded graph saves the value each launch saw, and the reverse replays it.
lane
: One execution slot: a position in the hardware or in a launch's sizing, such as a thread of a team, a lane of a warp or a slot of a packet on the CPU. A lane runs the work of one sample at a time. It is not a sample.
sample space
: The shape a hawk kernel gives its flat sample axis, as an ordered list of axes. Memory stays flat; eagle reads the shape from the kernel's description at bind to take the sample count by axis label.
launch
: One submission of work: a single kernel call, or one replay of a whole graph.
Launcher (C++)
: ``eagle::cuda::Launcher``, the instantiated, replayable form of a graph; calling its ``launch()`` repeats the recorded work with no per-launch setup. Not the same as the family's *launcher* protocol (see the family glossary).
mask
: A per-packet record of which lanes are still active, so inactive lanes (or whole packets) can be skipped.
memory budget
: The bytes a recorded run's reverse may hold (``memory_budget=``). Over it, the reverse runs the batch in passes with the same bits.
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
rows
: What a kernel that reduces over samples writes: one partial per 32 samples, plus a `_comp` row of rounding corrections for a sum. Finishing them gives the {term}`cell`.
reverse mode
: Computing derivatives by running the program's steps backwards, each step turning "how the objective moves with my outputs" into "how it moves with my inputs". One backward sweep gives the gradient with respect to *every* input at once, which is why it is the method of choice when you have one objective and many inputs. Also called the adjoint method (optimal control, PDE-constrained optimisation) or backpropagation (machine learning).
stage
: One launch of a kernel that reads a value reduced over samples: the read is a launch boundary, so eagle runs the stages in sequence with the finish of the cells between them.
sample
: One of the N independent inputs of a batch: a particle, a trajectory, a network input. The same kernel runs over every sample, and eagle runs every sample through the same step. The slots that do the running are lanes.
seed
: What you hand the reverse pass: the gradient of your objective ``J`` with respect to an output array, ``∂J/∂output``, one value per sample. If ``J`` is the sum of the outputs, every seed is ``1``; if ``J`` is a weighted sum, the seed is the weights; if ``J`` is a terminal cost ``φ(x(T))``, the seed is ``∂φ/∂x(T)``. It is per sample because each sample has its own output, so each has its own ``∂J/∂output``. Also called a cotangent (JAX), ``grad_outputs`` (PyTorch), ``adj_seed`` (CasADi), or the terminal costate ``λ(T)`` (optimal control).
vjp
: Vector-Jacobian product: the kernel that pulls a seed back through one step, from the adjoints of the step's outputs to the adjoints of its inputs. ``hawk.diff.vjp(kernel)`` makes one from a kernel. Each launch node of a graph is reversed by its kernel's vjp.
wrt
: "With respect to": which inputs you want gradients for. ``wrt=None`` (the default) returns them all.
```
