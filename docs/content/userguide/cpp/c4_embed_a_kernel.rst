C4 Embed a kernel
=================

    Load a compiled plugin manifest straight into a C++/CUDA host through
    eagle's binary ABI — no aether headers, no Python, no code generator at
    build or run time.

**Time:** ~5 min · **Runs on:** CUDA GPU, or CPU only · **You need:** CMake,
and a CUDA toolchain for the GPU arm (its own standalone build, separate from
C1–C3's compile lines)

The examples above show eagle's own core facilities (graph, host, reduce). A
separate, larger example shows the *other* side of eagle: **embedding** a
plugin deployment in a C++/CUDA host through nothing but eagle's binary ABI
(``plugin/*.h``) — no aether headers, no Python, no code generator at build
or run time. It lives under ``examples/cpp_embed_plugin/`` (its
own standalone CMake project, because it stages a multi-artifact manifest + fixture PTX
rather than compiling one ``NN_topic.cu``; ``docs/examples/run_examples.sh`` builds and runs its CPU arm) and is the stable C++ embedding entry point
for deploying a plugin this way.

``embedding_demo.cu`` loads a 3-plugin manifest through
``eagle::cuda::PluginRegistry`` and captures all three as nodes in one CUDA
graph opening, proving two capabilities together:

* a matrix (``mat_in``) input, bound through the device registry's
  ``bind_matrix`` (``plugin/plugin_registry/registry.h``) — a batch
  ``out[i] = trace(M[i])`` over 3x3 matrices;
* a derivative (VJP) artifact carrying the optional ``derivative`` description
  block (``plugin/sidecar.h``) — a primal ``e = p * exp(-0.5*|x|^2)`` and its
  custom VJP, checked against a host **central-difference** reference (a
  check independent of the analytic formula the VJP kernel itself
  evaluates), the same shape of check
  the code generator's own test suite runs on the Python producer/consumer
  side.

See ``examples/cpp_embed_plugin/README.rst`` for the full
walkthrough (why it is a separate directory from ``plugin/``'s three
Driver-API demos, build/run instructions, expected output) and
:doc:`../../devguide/plugin_schema` for the ``mat_in`` role and the
``derivative`` block's schema.

.. dropdown:: embedding_demo.cu
   :icon: code

   .. literalinclude:: ../../../../examples/cpp_embed_plugin/embedding_demo.cu
      :language: cuda
      :linenos:

The same program on a CPU
^^^^^^^^^^^^^^^^^^^^^^^^^

No GPU? ``eagle::cpu::PluginRegistry`` (``plugin/host_registry.h``) is the
host twin of the registry above: same descriptions, same ``arg_spec`` roles, same
binding calls, and each plugin is a shared object exporting ``<kernel>_host``
that runs its own OpenMP loop. ``embedding_demo_cpu.cpp`` runs the same three
plugins on the same inputs and holds them to the same references; there is no
CUDA in the build.

.. code-block:: bash

   cmake -S examples/cpp_embed_plugin -B build_cpu -DEMBED_CPU_ONLY=ON \
         -DCMAKE_CXX_FLAGS="-I$CONDA_PREFIX/include"
   cmake --build build_cpu && build_cpu/embedding_demo_cpu     # prints PASS

``-I$CONDA_PREFIX/include`` is the prefix where aether is installed: the plugin headers
include its ``raptor_integers.h``. The compiler must support OpenMP; on macOS add
``-DCMAKE_CXX_COMPILER=<a Homebrew LLVM clang++>``.

``PluginRegistry`` runs float64 plugins and ``PluginRegistry32`` float32 ones (the demo
runs one of each): a description whose ``scalar_type`` is the other one is refused at load by name. A host artifact is a ``.so``, so its manifest entries carry
``"format": "host"`` (``fixtures/host_manifest.json``) and the demo loads them
with ``load(manifest, dir)``, as on the device. The device registry refuses
a ``host`` entry.

.. dropdown:: embedding_demo_cpu.cpp
   :icon: code

   .. literalinclude:: ../../../../examples/cpp_embed_plugin/embedding_demo_cpu.cpp
      :language: cpp
      :linenos:

What just happened
^^^^^^^^^^^^^^^^^^^

- ``eagle::cuda::PluginRegistry`` loaded three independently compiled
  artifacts from one manifest and captured all three as nodes in a single
  CUDA graph opening — the host program never recompiles or links against
  the kernels themselves.
- The matrix input (``mat_in``) crossed the ABI boundary through the
  registry's own ``bind_matrix``, with no aether header on the C++ side.
- The VJP artifact's output matched a central-difference reference built
  from the host's own closed form — a check independent of the analytic
  formula the deployed kernel evaluates, not a second copy of the same
  formula.

Try this
^^^^^^^^

Pass a different ``<artifact_dir>`` on the command line (the README shows
the baked-in default): the same host program loads whatever manifest it
finds there, with no rebuild.

Next
^^^^

:doc:`../tutorials` — the three smaller C++ patterns (capture/replay, host
dispatch, reduction) this example builds on. deeper:
:doc:`../../devguide/plugin_schema` — the full manifest and description schema
``embedding_demo.cu`` reads.
