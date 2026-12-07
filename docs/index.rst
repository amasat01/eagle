.. eagle documentation master file

.. raw:: html

   <div class="raptor-hero">
     <img class="raptor-reveal dark-light" src="_static/brand/wide_family_eagle.svg" alt="eagle">
   </div>

eagle
=====

**One loop, recorded once, replayed until every sample is done.** eagle
runs a kernel over any number of samples without a launch per sample: write
the step once, and eagle captures it into a single replayable launch, a CUDA
graph on the GPU or an OpenMP + SIMD host loop on the CPU. A header-only C++
core with a pure C door.

Python users: the Python interface is `hawk <https://amasat01.github.io/hawk/>`__; its
documentation holds the user guide, the tutorials and the how-to pages.

.. raw:: html
   :file: _static/ecosystem/ecosystem_cards_eagle.html

.. raw:: html
   :file: content/_generated/perf_glimpse.html

.. image:: _static/capmap.svg
   :alt: Which tool has a documented way to do each block of work, on the CPU and the GPU
   :width: 100%

Squares are filled where a tool's own documentation shows a designed way to do the work. How the tools compare on speed and
fit is on the `family site <https://amasat01.github.io/where_raptor_fits.html>`__.

.. grid:: 1
   :gutter: 2

   .. grid-item-card:: :octicon:`terminal` C++ users start here
      :link: content/userguide/foundations
      :link-type: doc

      eagle is a header-only C++23 library first: capture a CUDA graph,
      dispatch dual-mode CPU/GPU work, and more, with no Python runtime at
      all. :doc:`Foundations <content/userguide/foundations>` defines the
      vocabulary (``Stream``, ``Graph``, ``Launcher``); the
      :doc:`C++ quickstart <content/userguide/quickstart>` and
      :doc:`tutorials <content/userguide/tutorials>` build up from there —
      record a launch once, assemble it into a CUDA graph, and replay it,
      the pattern hawk builds on.

Where eagle sits
-----------------

eagle is the execution layer of the RAPTOR family — it launches what
`aether <https://amasat01.github.io/aether/>`__ lays out in memory, and what
`raptor <https://amasat01.github.io/raptor/>`__'s manifest schema describes:

.. code-block:: text

   aether (array layout)  --->  eagle (THIS: launch, graphs, host dispatch)  <---  raptor (manifest / interop contracts)
                                          ^
                                          |
                                        hawk (kernel compiler, consumes eagle to run what it compiles)

.. grid:: 2
   :gutter: 2

   .. grid-item-card:: :octicon:`desktop-download` Install
      :link: content/userguide/installation
      :link-type: doc

      C++ (header-only, CMake).

   .. grid-item-card:: :octicon:`rocket` C++ quickstart
      :link: content/userguide/quickstart
      :link-type: doc

      Capture a launch and replay it, end to end. Start here.

   .. grid-item-card:: :octicon:`mortar-board` Tutorials
      :link: content/userguide/tutorials
      :link-type: doc

      Build up eagle's core patterns step by step in C++.

   .. grid-item-card:: :octicon:`code-square` API reference
      :link: content/api/api_reference
      :link-type: doc

      Complete C++ (Doxygen/breathe) API reference.

.. toctree::
   :maxdepth: 1
   :caption: Start here
   :hidden:

   content/userguide/installation
   content/userguide/quickstart

.. toctree::
   :maxdepth: 1
   :caption: Tutorials
   :hidden:

   content/userguide/tutorials

.. toctree::
   :maxdepth: 1
   :caption: How-to guides
   :hidden:

   content/userguide/howto

.. toctree::
   :maxdepth: 1
   :caption: Explanation
   :hidden:

   content/userguide/concepts

.. toctree::
   :maxdepth: 1
   :caption: Performance
   :hidden:

   content/performance

.. toctree::
   :maxdepth: 1
   :caption: Reference
   :hidden:

   content/api/api_reference
   content/userguide/build_options
   content/devguide/plugin_schema
   content/glossary

.. toctree::
   :maxdepth: 1
   :caption: Contributing
   :hidden:

   content/contributing

The RAPTOR family
------------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Repository
     - Role
   * - `raptor <https://github.com/amasat01/raptor>`__
     - The shared contracts: manifest schema, engine/launcher/provider
       contracts, the interop certification matrix. No hard dependencies.
   * - `aether <https://github.com/amasat01/aether>`__
     - Zero-cost array layout and GPU memory management (SoA containers).
   * - **eagle** (this repository)
     - GPU execution layer: kernel launch, graph capture, plugin registry,
       host/device dual mode.
   * - `hawk <https://github.com/amasat01/hawk>`__
     - Symbolic/numeric DSL and kernel compiler: hawk compiles kernels
       eagle runs; neither imports the other.
