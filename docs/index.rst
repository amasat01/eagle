.. eagle documentation master file

.. raw:: html

   <div class="raptor-hero">
     <img class="raptor-reveal dark-light" src="_static/brand/wide_family_eagle.svg" alt="eagle">
   </div>

eagle
=====

**One loop, recorded once, replayed until every sample is done.** eagle runs a kernel over any number
of samples without a launch per sample. You write the step once. On a GPU, eagle captures it into a
CUDA graph and replays it. On the CPU, it runs the same step through OpenMP and SIMD. The core is
header-only C++23, and a plain C door lets other languages use the same engine.

If you use Python, you do not need this site for that: the Python interface is
`hawk <https://amasat01.github.io/hawk/>`__, and its documentation holds the user guide, the tutorials
and the how-to pages. This site is for people who write C++ against eagle.

.. raw:: html
   :file: _static/ecosystem/ecosystem_cards_eagle.html

.. raw:: html
   :file: content/_generated/perf_glimpse.html

.. image:: _static/capmap.svg
   :alt: Which tool has a documented way to do each block of work, on the CPU and the GPU
   :width: 100%

Squares are filled where a tool's own documentation shows a designed way to do the work. How the tools
compare on speed and fit is on the `family site <https://amasat01.github.io/where_raptor_fits.html>`__.

.. grid:: 1
   :gutter: 2

   .. grid-item-card:: :octicon:`terminal` C++ users start here
      :link: content/userguide/foundations
      :link-type: doc

      eagle is a header-only C++23 library: capture a CUDA graph, dispatch the same work on the CPU
      or the GPU, reduce, scan and compact, with no Python runtime at all.
      :doc:`Concepts <content/concepts-and-reference/graphs-host-dispatch-threads>` explains the model
      (``Stream``, ``Graph``, ``Launcher``, ``cpu::Host``, threads). The
      :doc:`C++ quickstart <content/userguide/quickstart>` and
      :doc:`tutorials <content/userguide/tutorials>` build up from there.

Where eagle sits
----------------

eagle is the run layer of the RAPTOR family. It builds on `aether <https://amasat01.github.io/aether/>`__,
which lays out the arrays eagle launches over. Python users reach eagle through
`hawk <https://amasat01.github.io/hawk/>`__: the backend libraries hawk loads carry eagle's C door.

.. code-block:: text

   aether (array layout)  --->  eagle (THIS: launch, graphs, host dispatch)  --- C door --->  backend libraries  --->  hawk (Python)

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
      :link: content/concepts-and-reference/cpp-api-reference
      :link-type: doc

      Every public C++ class and function.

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
   content/concepts-and-reference/graphs-host-dispatch-threads

.. toctree::
   :maxdepth: 1
   :caption: Performance
   :hidden:

   content/performance

.. toctree::
   :maxdepth: 1
   :caption: Reference
   :hidden:

   content/concepts-and-reference/cpp-api-reference
   content/concepts-and-reference/c-door-reference
   content/userguide/build_options
   content/devguide/plugin_schema
   content/glossary

.. toctree::
   :maxdepth: 1
   :caption: Contributing
   :hidden:

   content/contributing/contributing

The RAPTOR family
------------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Repository
     - Role
   * - `raptor <https://github.com/amasat01/raptor>`__
     - The shared contracts, and the rules every repository of the family follows.
   * - `aether <https://github.com/amasat01/aether>`__
     - Zero-cost array layout and GPU memory management (SoA containers).
   * - **eagle** (this repository)
     - Run layer: CUDA graph capture and replay, host dispatch with OpenMP and SIMD,
       reductions and scans, a C door.
   * - `hawk <https://github.com/amasat01/hawk>`__
     - The Python front end. Its backend libraries carry eagle's C door.
