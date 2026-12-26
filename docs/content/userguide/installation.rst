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
     - ≥ 0.2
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

Installing aether first
------------------------

eagle depends only on aether, which must be installed into the same prefix:

.. code-block:: bash

   git clone https://github.com/amasat01/aether.git
   cd aether
   cmake -DAETHER_DEBUG_MODE=OFF \
         -DCMAKE_INSTALL_PREFIX=${CONDA_PREFIX} \
         -B build .
   cmake --install build

For a CPU-only aether build (required for ``EAGLE_CPP_MODE``):

.. code-block:: bash

   cmake -DAETHER_DEBUG_MODE=OFF \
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
