Concepts: graphs, host dispatch, threads
========================================

.. contents:: On this page
   :local:
   :depth: 1

eagle runs the same per-sample work on two kinds of device. On a GPU it records a launch once and
replays it. On the host it runs the work through OpenMP and SIMD, with eagle's own thread pool for
the stages that need one. This page is the model behind both. The calls are in the
:doc:`C++ API reference <cpp-api-reference>`.

Record once, replay many times
------------------------------

A GPU launch has a fixed cost on the host side. When the same sequence of launches runs thousands of
times, that cost adds up. A CUDA graph moves it out of the loop: you capture the launches one time,
and every later run is a single submit.

Four classes do the job:

``eagle::cuda::Stream``
   Owns a ``cudaStream_t``. ``cuda()`` gives you the raw handle.

``eagle::cuda::StreamCapturer``
   ``begin()`` starts recording what you launch on the stream. ``end()`` stops and returns a
   ``cudaGraph_t``.

``eagle::cuda::Graph``
   Collects the captured pieces, with their dependencies, into one graph. ``addNode`` takes a
   captured child graph, ``addKernelNode`` a kernel node, ``addHostNode`` a function that runs on the
   host between GPU nodes. ``launcher()`` turns the graph into a ``Launcher``.

``eagle::cuda::Launcher``
   The instantiated graph. ``launch()`` submits it and ``synchronize()`` waits for the stream.

.. code-block:: cpp

   #include <eagle/eagle.h>

   eagle::cuda::Stream stream;
   eagle::cuda::Graph  graph;
   graph.stream(stream.cuda());

   eagle::cuda::StreamCapturer capturer(stream.cuda());
   capturer.begin();
   myKernel<<<grid, block, 0, stream.cuda()>>>(args);
   graph.addNode(eagle::cuda::CapturedGraph{ capturer.end() });

   eagle::cuda::Launcher launcher = graph.launcher();
   launcher.launch();
   launcher.synchronize();

Capture happens once. The loop that follows only calls ``launch()``.

Changing the number of samples without capturing again
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``Launcher::setLogicalSize(n)`` changes how many samples the next replay covers. It patches the
launch dimensions of each recorded kernel node inside the instantiated graph, so nothing is captured
again. It is meant for loops where some samples finish early and later replays can shrink. A size of
0 changes nothing. A kernel whose layout is fixed at capture, such as a level of a scan tree, opts out
and keeps its dimensions.

Ordering between streams
^^^^^^^^^^^^^^^^^^^^^^^^

``eagle::cuda::Event`` marks a point in one stream. ``Stream::waitFor(event)`` makes another stream
wait for that point on the device, with no host wait on either stream:

.. code-block:: cpp

   eagle::cuda::Stream streamA, streamB;
   eagle::cuda::Event  doneOnA;
   // ... launch work on streamA ...
   doneOnA.record(streamA);
   streamB.waitFor(doneOnA);
   // ... launch work on streamB that needs streamA's result ...

eagle compiles with ``CUDA_API_PER_THREAD_DEFAULT_STREAM=1``, so stream 0 means each thread's own
default stream.

Native nodes
^^^^^^^^^^^^

A native node is a unit of work that knows how to build itself into a graph on either device.
It gives ``reserveScratch(arena)`` to ask for working memory and ``buildInto(graph, deps)`` to
capture itself. eagle's reductions, scans and filtering steps are native nodes. You add one with
``Graph::addNative(node, deps)``, which returns the node's index for later ``deps``, and call
``finalize()`` once after the last one and before ``launcher()``.

Scratch memory is planned across the whole graph. A node may reuse the slot of an earlier node only
when that node is one of its ancestors, so two nodes that could run at the same time never share
memory. The graph needs the peak of the live slots, not their sum.

Skippable regions
^^^^^^^^^^^^^^^^^

A ``conditional::ConditionalGroup`` is a native node whose body runs only when a guard says so. The
guard is a ``CountGuard``: the body runs when ``*count`` differs from ``*baseline`` (from 0 when
``baseline`` is null). Change the word between replays and the body runs or is skipped, with no
rebuild. The pointers must stay valid for every replay. On the GPU the group needs CUDA 12.3 or
newer, and the words live in device memory. On the host the same group reads them from host memory
when it runs.

The same graph on the host
--------------------------

``eagle::cpu::Graph`` is the host twin of ``eagle::cuda::Graph``. It takes the same native nodes
through ``addNative``, commits the scratch with ``finalize()``, and ``run()`` executes the nodes in the
order you added them. That order is always a valid order for the dependencies, because a node can
only depend on a node that already exists. There is nothing to capture on the host, so there is no
launch cost to save.

``setBytesPerSample(n)`` tells the graph how much memory one sample touches. Every node uses it to
size its tiles, so the tiles of a sample stay in the cache from one node to the next.

Host dispatch: ``cpu::Host``
----------------------------

``eagle::cpu::Host`` is the host counterpart of a kernel launch. You give it a size and a function of
one sample:

.. code-block:: cpp

   eagle::cpu::Host::launch(nSamples, [&](eagle::SampleIndex i) {
       // the work of one sample
   });

Inside, samples are cut into packets of ``W`` samples, where ``W`` is the SIMD width. A lane is one
sample's slot in a packet. A ``PacketMask`` says which lanes are active, so the variants skip work:

``launchIf`` and ``launchIfNot``
   Run the function only where a flag array is true (or false). A packet with no active lane is
   skipped whole.

``packetLaunch`` and ``packetLaunchIfNot``
   Hand the function the whole ``PacketIndex``, for code that loads and stores packets itself with
   ``packetLoad`` and ``packetStore``.

``Host::launch`` never opens an OpenMP region of its own. Called inside your ``#pragma omp parallel``
region, it shares the samples among that region's threads. Called outside one, it runs in a single
thread, with SIMD. It compiles and gives correct values either way, so a missing region shows only as
lost speed. Calls made in one region have no barrier between them: if the order matters, put a
``#pragma omp barrier`` between them. Pass the same ``bytesPerSample`` to every call of a step and the
tiles stay cache-resident across the kernels.

Compaction
^^^^^^^^^^

When many samples are finished, skipping them still touches them. Compaction packs the active ones
into a shorter array: scan the flags to get each active sample's new position, then scatter. With the
flags ``[1,0,1,1,0,0,1,0]``, samples 0, 2, 3 and 6 move to a four-element array. The scan and filtering
classes under ``eagle::filtering`` do this on both devices.

Threads
-------

eagle owns the host threads that a graph stage uses. The pieces are these.

One pool per process
^^^^^^^^^^^^^^^^^^^^

The pool is made at the first launch that needs a team. Its workers are plain threads. After a launch
they spin for 30 microseconds, then sleep, so back-to-back launches find them awake and an idle machine
gets its cores back. On Linux each worker is pinned to one physical core. A child made by ``fork`` sees a
new process id and builds its own pool at its first launch.

Only one launch uses the pool at a time. A launch that cannot take it runs in place on its own thread:
this covers a launch from inside another launch, from a pool worker, or while another thread holds the
pool. Launches therefore never nest and never wait for each other.

How many threads
^^^^^^^^^^^^^^^^

The budget is one number. ``eagle::exec::host_max_threads()`` reads it and takes the first of these
that applies:

1. one, when called from inside an OpenMP region;
2. the process-wide setting, ``eagle::exec::host_threads_setting()`` (0 means unset);
3. the team of the calling thread, when it has set one;
4. the ``OMP_NUM_THREADS`` variable, read once;
5. the physical cores this process may use, capped by the container's CPU quota when there is one.

Which schedule a stage uses
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A stage runs under one of two schedules, and ``exec::resolve`` picks one with a pure rule:

``work_share``
   Nodes run one after another, each cut into tiles that the team shares. Right when a node has
   enough samples to keep every core busy.

``branch_tasks``
   The independent branches of the stage run at once, one per thread, each branch's nodes in order
   on one thread. Right for small batches, where waiting between nodes costs more than the node.

``branch_tasks`` is chosen when the stage has at least two independent branches, the team has at
least two threads, there are at most ``BRANCH_TASKS_MAX_SAMPLES`` (4096) samples, and every node is a
native host node. Both schedules give the same bits, because each node is a per-sample function and a
branch's nodes always run in order.

A stage whose work is smaller than the cost of waking a thread (``HOST_FLOOR_US``, 40 microseconds)
runs on the calling thread. eagle times the first launches of a stage to find out.

One caller at a time
^^^^^^^^^^^^^^^^^^^^

An object that owns a run is used by one caller at a time. Separate objects run in parallel without
care. ``eagle::util::BusyGuard`` is the small guard that enforces this and you can use it for your own
objects. It never blocks and never queues:

.. code-block:: cpp

   eagle::util::BusyGuard guard("my.Engine");
   {
       auto held = guard.scope("launch");   // throws eagle::util::Busy if another call holds it
   }

The second caller gets an ``eagle::util::Busy`` that names the owner, the method it tried, and the
advice to give each thread its own object or to wait.

Seeing a graph
--------------

A graph you cannot see is hard to trust. The headers under ``eagle/graph/`` turn a graph into plain
data and draw it. They are header-only, need no CUDA and cost nothing unless you include them.

``eagle::graph::describe`` reads the dependencies a graph already keeps. It takes a ``cpu::Graph``, a
``cuda::Graph``, a ``compose::GraphComposer``, or a ``conditional::ConditionalGroup`` with a
description of its body. The result is a ``Description``: ``nodes``, ``edges`` and ``frames``. An edge
carries a plane name and a kind:

``RAW``
   read after write: data flows from ``src`` to ``dst``.

``WAR``
   write after read: ``dst`` must wait before it overwrites.

``WAW``
   write after write: both write the same output.

A frame wraps nodes: ``"if"`` for a skippable region, ``"while"`` for a loop, ``"stage"`` for a plain
band. ``Description::validate()`` throws ``std::invalid_argument`` that names the first defect: an id
that is not its position, an edge or frame that points nowhere, a self edge, or a cycle.

``layout(description, sweeps)`` places every node on a layer, its longest path from a source, and orders
the nodes in each layer to cut crossings. The same description always gives the same layout.

.. code-block:: cpp

   const eagle::graph::Description d = eagle::graph::describe(g);
   const eagle::graph::Layout lay    = eagle::graph::layout(d);
   std::cout << eagle::graph::ascii(d, lay);   // a box diagram
   std::cout << eagle::graph::mermaid(d);      // Mermaid flowchart
   std::cout << eagle::graph::dot(d);          // Graphviz

``ascii`` takes ``unicode = false`` for ``+ - |`` only, and cuts labels longer than ``maxLabel`` (24)
cells. If you can tell eagle which memory each node touches, ``deriveEdges`` works the dependencies
out from the bytes, and ``siblingConflicts`` returns every overlap between branches that run at the
same time when one of them writes: those are races. An overlap check that would take more than
``kOverlapMaxWork`` search steps reports an overlap.
