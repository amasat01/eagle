# Explanation

The ideas behind eagle, grouped by topic. Read [Foundations](foundations) first; the rest can be read in any order. The [glossary](../glossary) defines the words.

## Build and control graphs

How a step becomes a graph, how it replays, and how to look at one.

```{toctree}
:maxdepth: 1
:hidden:

cuda_graphs
graph_view
```

- [CUDA graphs](cuda_graphs): record once, replay many times; the execution model.
- [Graph view](graph_view): draw any graph as ASCII, Mermaid or DOT.

## Run kernels

What a launch is and what runs under it.

```{toctree}
:maxdepth: 1
:hidden:

foundations
parallel_execution
under_the_hood
threading
why_infrastructure
```

- [Foundations](foundations): the words the documentation uses, with an example each.
- [Parallel execution](parallel_execution): one body of code run across many items, on a GPU or a CPU.
- [How eagle runs a graph](under_the_hood): from the decorator to a replay.
- [Threading](threading): what is safe, and how it is checked. The contract is [raptor's threading page](https://amasat01.github.io/raptor/content/threading.html).
- [Why scheduling is infrastructure](why_infrastructure): what eagle owns so applications do not.

## Library structure

- `eagle/`: the C++ library and the C door.
- `plugin/`: the C++ plugin registry. `tests/`: the tests.
- `docs/content/`: the pages; `docs/examples/`: examples the docs gate compiles.
