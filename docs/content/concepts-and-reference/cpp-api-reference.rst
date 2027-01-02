C++ API reference
=================

.. This page is written by docs/_tools/gen_cpp_api.py; edit the script, not the page.

Every public class and function of the header-only C++ core, rendered from the doxygen comments.
Include ``<eagle/eagle.h>`` for all of it, or the header of one folder, such as ``<eagle/graph.h>``.
How the pieces fit together is on :doc:`graphs-host-dispatch-threads`.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Namespace
     - Holds
   * - ``eagle::cuda``
     - Graph capture and launch (Stream, StreamCapturer, Graph, Launcher, Event), the GPU scan and reduction.
   * - ``eagle::cpu``
     - The host side: the OpenMP and SIMD dispatcher, the host graph, the host scan and reduction.
   * - ``eagle::exec``
     - How host stages run: the thread budget, the two schedules, partitions and tiles.
   * - ``eagle::graph``
     - Describe, lay out and print a graph; derive dependencies from the memory each node touches.
   * - ``eagle::conditional``
     - Skippable regions of a graph.
   * - ``eagle::compose``
     - Dual-mode composition of independently built launchable pieces.
   * - ``eagle::filtering``
     - Compaction, reordering and scans over flags.
   * - ``eagle::reduce``
     - Reduction nodes and the canonical fixed-order reduction tree.
   * - ``eagle::diff``
     - Reversing a stepped run: the forward records, the window driver, the transpose of a static graph.
   * - ``eagle::events``
     - Locating each sample's event inside its stop step, and the sensitivity of that stop.
   * - ``eagle::policy``
     - Pure rules for how launches are grouped and sized (fused or split dispatch, residency).
   * - ``eagle::launch``
     - Compile-time launch-bounds model of a kernel.
   * - ``eagle::array``
     - A runtime-typed strided array view and its element kinds.
   * - ``eagle::util``
     - Errors, logging, observers, slices, the busy guard.

Shared types and error codes
----------------------------

.. doxygenfile:: typedefs.h
   :project: EAGLE

.. doxygenenum:: eagle::err::EagleErrorTypes
   :project: EAGLE

``eagle::cuda``
---------------

Graph capture and launch (Stream, StreamCapturer, Graph, Launcher, Event), the GPU scan and reduction.

.. doxygennamespace:: eagle::cuda
   :project: EAGLE
   :members:

``eagle::cpu``
--------------

The host side: the OpenMP and SIMD dispatcher, the host graph, the host scan and reduction.

.. doxygenstruct:: eagle::cpu::Host
   :project: EAGLE
   :members: launch, launchIf, launchIfNot, packetLaunch, packetLaunchIfNot, dispatchMasked, applyTail

.. doxygenclass:: eagle::cpu::Graph
   :project: EAGLE
   :members:

.. doxygenstruct:: eagle::cpu::Reduction
   :project: EAGLE
   :members:

.. doxygenstruct:: eagle::cpu::Scan
   :project: EAGLE
   :members:

``eagle::exec``
---------------

How host stages run: the thread budget, the two schedules, partitions and tiles.

.. doxygenenum:: eagle::exec::Schedule
   :project: EAGLE

.. doxygenvariable:: eagle::exec::BRANCH_TASKS_MAX_SAMPLES
   :project: EAGLE

.. doxygenfunction:: eagle::exec::host_max_threads
   :project: EAGLE

.. doxygenfunction:: eagle::exec::host_threads_setting
   :project: EAGLE

.. doxygenfunction:: eagle::exec::resolve
   :project: EAGLE

.. doxygenstruct:: eagle::exec::HostBranchNode
   :project: EAGLE
   :members:

.. doxygenfunction:: eagle::exec::runHostBranches
   :project: EAGLE

``eagle::graph``
----------------

Describe, lay out and print a graph; derive dependencies from the memory each node touches.

.. doxygennamespace:: eagle::graph
   :project: EAGLE
   :members:

``eagle::conditional``
----------------------

Skippable regions of a graph.

.. doxygennamespace:: eagle::conditional
   :project: EAGLE
   :members:

``eagle::compose``
------------------

Dual-mode composition of independently built launchable pieces.

.. doxygennamespace:: eagle::compose
   :project: EAGLE
   :members:

``eagle::filtering``
--------------------

Compaction, reordering and scans over flags.

.. doxygennamespace:: eagle::filtering
   :project: EAGLE
   :members:

``eagle::reduce``
-----------------

Reduction nodes and the canonical fixed-order reduction tree.

.. doxygennamespace:: eagle::reduce
   :project: EAGLE
   :members:

``eagle::diff``
---------------

Reversing a stepped run: the forward records, the window driver, the transpose of a static graph.

.. doxygennamespace:: eagle::diff
   :project: EAGLE
   :members:

``eagle::events``
-----------------

Locating each sample's event inside its stop step, and the sensitivity of that stop.

.. doxygennamespace:: eagle::events
   :project: EAGLE
   :members:

``eagle::policy``
-----------------

Pure rules for how launches are grouped and sized (fused or split dispatch, residency).

.. doxygennamespace:: eagle::policy
   :project: EAGLE
   :members:

``eagle::launch``
-----------------

Compile-time launch-bounds model of a kernel.

.. doxygennamespace:: eagle::launch
   :project: EAGLE
   :members:

``eagle::array``
----------------

A runtime-typed strided array view and its element kinds.

.. doxygennamespace:: eagle::array
   :project: EAGLE
   :members:

``eagle::util``
---------------

Errors, logging, observers, slices, the busy guard.

.. doxygennamespace:: eagle::util
   :project: EAGLE
   :members:
