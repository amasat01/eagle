Contributing
============

.. contents:: On this page
   :local:
   :depth: 1

This page shows how to build eagle, run its gate and add the two things contributors add most: an
error code and a door function. The rules every pull request in the family is read against are in
`How we build <https://amasat01.github.io/raptor/content/principles.html>`__. Read them first.

eagle is the execution layer: a header-only C++ core and a C door. The same code runs on the host and
on the GPU.

Build and run the gate
----------------------

aether is a sibling checkout and eagle builds against its install. aether's configure takes the
directory with the facts header ``raptor_facts.h`` and the directory with ``raptor_integers.h``
(``rs/core/include`` in the raptor repository); ``make gate-cpp`` reads them from ``CPU_FACTS_DIR``
and ``INTEGERS_DIR``. This is the CPU build with warnings as errors. Leave out ``-DAETHER_CPP_MODE=ON`` and ``-DEAGLE_CPP_MODE=ON`` for a CUDA build.

.. code-block:: bash

   cmake -DAETHER_FACTS_DIR=<facts-dir> -DAETHER_INTEGERS_DIR=<integers-dir> \
         -DAETHER_CPP_MODE=ON -DCMAKE_INSTALL_PREFIX=$PWD/__install -B ../aether/build -S ../aether
   cmake --install ../aether/build
   cmake -B build -DCMAKE_PREFIX_PATH=$PWD/__install -DEAGLE_BUILD_TESTS=ON \
         -DEAGLE_DEBUG_MODE=ON -DEAGLE_WARN_AS_ERR=ON -DEAGLE_CPP_MODE=ON .
   cmake --build build --parallel
   tests/check_gate.sh cpp build/tests/eagle_tests     # or: cuda

Run the suite through ``tests/check_gate.sh``, never the test binary alone. A test run that finds
nothing to run exits 0, so the exit code cannot tell a pass from an empty run. The script compares the
run and the listing with the committed manifest ``tests/expected_tests_<mode>.txt``. If you add or
remove a test, mint the manifest again from your build on your own machine (``--remint``, with
``--allow-removals`` when a test goes; CI refuses it) and commit the change with the test.

The door has its own build: configure with ``-DEAGLE_BUILD_DOOR=ON`` and build the ``eagle_door``
target.

The whole gate
^^^^^^^^^^^^^^

The ``Makefile`` runs the same legs as CI. ``make help`` prints its header.

``make gate``
   The legs that need no GPU, in this order: ``gate-lint`` (ruff and the manifesto copy), ``gate-cpp``
   (the C++ suite in host mode with ``-Werror``, every header on its own with two compilers, the
   consumer flags), ``gate-door-cmake`` (the door builds and exports exactly the names
   ``eagle/door/eg_door.h`` declares), ``gate-tools`` and ``gate-docs``.

``make gate-gpu``
   The leg that needs a GPU: the suite in CUDA mode with ``-Werror``.

``make gate-all``
   Both.

The inputs are explicit. ``AETHER_SRC`` is the aether checkout, ``CPU_FACTS_DIR`` and ``CPU_FACTS`` name
the facts header aether's configure reads, ``CXX`` and ``CLANGXX`` are the compilers, ``SITE_SRC`` is the
documentation tooling checkout, and ``GPU_RUN`` is the prefix the GPU runs are launched with. A missing
tool stops the gate by name.

The documentation leg needs ``doxygen`` 1.10 or newer on the path. ``cd docs && make strict`` builds
the pages with no warnings allowed.

Where things live
-----------------

``eagle/``
   The header-only C++ core, one folder per idea: ``cuda/`` (stream, capture, graph, launcher),
   ``cpu/`` (the host side of the same ideas), ``graph/`` (the picture of a graph), ``exec/`` (the host
   pool, schedules, partitions), ``filtering/`` (compaction, reordering, scans), ``reduce/``,
   ``conditional/``, ``compose/``, ``diff/``, ``events/``, ``policy/`` and ``util/`` (errors, threads).

``eagle/door/``
   The C door. ``eg_door.h`` declares it and the sources beside it implement it.

``tests/``
   The C++ tests, the gate manifests and ``tests/conformance/``, a set of language-neutral fixtures
   with an expectation file each, which ``tests/test_ConformanceCorpus.cpp`` reads.

``docs/``
   The pages (``docs/content/``) and the examples the docs gate builds (``docs/examples/``).

The test files are many and change often, so this page does not list them. The manifests are the
record.

What a pull request must show
-----------------------------

* Host and device agree. Guard CUDA-only code with ``#ifndef EAGLE_CPU_ONLY`` and give it a host
  counterpart.
* A door change is declared. A new or changed door function is declared in ``eagle/door/eg_door.h``,
  has a test, and has a line in ``CHANGELOG.md``. Any change to a function, struct, enum value or flag
  moves ``EG_DOOR_VERSION_MAJOR``: nothing is appended within a major.
* The family checklist from How we build, and nothing more.

Style
-----

* Classes are ``PascalCase``, functions ``camelCase``, private data ``member_``, template parameters
  ``DataT`` or ``KernelFunc``.
* Format headers with the repository's ``.clang-format``:
  ``find eagle -name '*.h' -print0 | xargs -0 clang-format -i``.
* ``AETHER_DEVICEHOST()`` marks a function that runs on host and device, ``AETHER_KERNEL()`` marks a
  ``__global__`` kernel. Internal helpers go in a ``detail`` namespace, wrapped in ``/// @cond INTERNAL``
  and ``/// @endcond``.

Add a thing
-----------

An error code
   Add an enumerator, a power of two, to ``eagle::err::EagleErrorTypes`` and its message to
   ``eagle::err::errorMessages``, both in ``eagle/util/DeviceError.h``. Raise it with
   ``EAGLE_GPU_THROW`` or ``EAGLE_GPU_ASSERT``.

A door function
   Declare it in ``eagle/door/eg_door.h`` and implement it beside the others. Add its row to the door
   tests. If it checks a manifest or a description, add a fixture and its expectation file to
   ``tests/conformance/``.

Release
-------

Every pull request to main carries one label: ``release:patch``, ``release:minor``,
``release:major``, ``release:rc``, or ``release:none`` for a change to documentation only. The version
is the top heading of ``CHANGELOG.md`` (``## X.Y.Z (date)``, or ``## Unreleased`` for a development
build), and the gate checks it against the latest ``vX.Y.Z`` tag and the label. The pull request
description is the release note. ``tools/release_gate.sh`` checks that the label, the diff, the
description and the tag agree.

.. toctree::
   :maxdepth: 1
   :hidden:

   ../devguide/docs_guide
