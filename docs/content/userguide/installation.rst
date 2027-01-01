Installation
============

Python
------

Python users install `hawk <https://amasat01.github.io/hawk/>`__: ``pip install raptor-hawk`` brings the backend libraries
that run its kernels. Its installation page lists the extras, platforms and drivers.

C++ library
-----------

eagle is a header-only library.  Installation copies the headers and a CMake
config file so that downstream projects can consume it with
``find_package(eagle CONFIG REQUIRED)``.

Prerequisites
-------------

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Dependency
     - Version
     - Notes
   * - aether
     - ≥ 0.7.1
     - Required; must be installed first (see below).
   * - CUDA Toolkit
     - 12.6 or newer (each performance card records its toolkit)
     - Required for GPU mode; not needed for ``EAGLE_CPP_MODE``.
   * - OpenMP
     - any
     - Required for the ``eagle::cpu::Host`` dispatcher.
   * - GoogleTest
     - 1.14.0
     - Test-only; fetched automatically by CMake when ``EAGLE_BUILD_TESTS=ON``.
   * - CMake
     - ≥ 3.20
     - Build system.
   * - C++ compiler
     - C++23
     - GCC ≥ 12 or Clang ≥ 16; for GPU mode, also no newer than your CUDA
       Toolkit's own supported host-compiler ceiling (nvcc rejects a newer one).
       The compiler must support OpenMP: Apple's clang does not, so on macOS use
       a clang with OpenMP (for example Homebrew's LLVM ``clang++``) and pass it as
       ``-DCMAKE_CXX_COMPILER``.

Installing aether first
------------------------

eagle depends only on aether, which must be installed into the same prefix.
aether's configure step takes two inputs: ``AETHER_FACTS_DIR``, the directory that holds the
generated facts header ``raptor_facts.h`` of your target, and ``AETHER_INTEGERS_DIR``, the
directory that holds ``raptor_integers.h`` (``rs/core/include`` in the raptor repository).
The commands below write them as ``<facts-dir>`` and ``<integers-dir>``:

.. code-block:: bash

   git clone https://github.com/amasat01/aether.git
   cd aether
   cmake -DAETHER_FACTS_DIR=<facts-dir> \
         -DAETHER_INTEGERS_DIR=<integers-dir> \
         -DAETHER_DEBUG_MODE=OFF \
         -DCMAKE_INSTALL_PREFIX=${CONDA_PREFIX} \
         -B build .
   cmake --install build

For a CPU-only aether build (required for ``EAGLE_CPP_MODE``):

.. code-block:: bash

   cmake -DAETHER_FACTS_DIR=<facts-dir> \
         -DAETHER_INTEGERS_DIR=<integers-dir> \
         -DAETHER_DEBUG_MODE=OFF \
         -DAETHER_CPP_MODE=ON \
         -DCMAKE_INSTALL_PREFIX=${CONDA_PREFIX} \
         -B build .
   cmake --install build

Building and installing eagle
-----------------------------

.. code-block:: bash

   cd eagle
   cmake -B build \
         -DCMAKE_PREFIX_PATH=${CONDA_PREFIX} \
         -DCMAKE_INSTALL_PREFIX=${CONDA_PREFIX} \
         .
   cmake --install build

For a build with no CUDA (after the CPU-only aether build above), add the mode flag:

.. code-block:: bash

   cd eagle
   cmake -B build \
         -DEAGLE_CPP_MODE=ON \
         -DCMAKE_PREFIX_PATH=${CONDA_PREFIX} \
         -DCMAKE_INSTALL_PREFIX=${CONDA_PREFIX} \
         .
   cmake --install build

See :doc:`build_options` for all available CMake options.

Using eagle in your project
---------------------------

After installation, add to your ``CMakeLists.txt``:

.. code-block:: cmake

   find_package(eagle CONFIG REQUIRED)
   target_link_libraries(your_target PRIVATE eagle::eagle)

Then include the library with a single header:

.. code-block:: cpp

   #include <eagle/eagle.h>

.. seealso::

   :doc:`build_options` — all CMake flags and their defaults.
   :doc:`quickstart` — a minimal working C++ capture-and-launch example.
