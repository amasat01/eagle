Developer guide
===============

How to build eagle, run its tests, find your way around the source and add the three things contributors add most:
an error code or a door function. The pull-request rules are in :doc:`../contributing`.

Build and gate
--------------

The commands are in :doc:`../contributing`. Two points worth knowing before you run them:

* The C++ suite runs through ``tests/check_gate.sh <cpu|cuda> <binary>``, never the bare binary: an empty run
  exits 0. The script compares the test listing and the run against the committed name manifest
  ``tests/expected_tests_<mode>.txt``. Added or removed a test? Re-mint the manifest from your build and commit the
  diff with the test.

Where things live
-----------------

``eagle/`` is the header-only C++ core, one folder per idea: ``cuda/`` (stream, capture, graph, launcher),
``cpu/`` (the host twin of ``cuda/``), ``graph/`` (the picture ``print(graph)`` draws), ``exec/`` (launch geometry,
the host team), ``filtering/`` (compaction, reorder, scans), ``reduce/``, ``conditional/``, ``diff/``, ``events/``,
``policy/`` (host or device) and ``util/`` (errors, threads).

``eagle/door/`` is the C door: ``eg_door.h`` declares it, the sources beside it implement it.

``plugin/`` is the C++ plugin registry. ``tests/`` holds the C++ tests.

Tests
-----

The test files are many and change often, so this guide does not list them; the manifests under ``tests/`` are the
record. Two things hold the design together:

* **The gate** (above) makes a missing or swapped test a failure instead of a smaller number.
* **The conformance corpus**, ``tests/conformance/``, is a set of language-neutral fixtures, each with an expectation
  file. ``tests/test_ConformanceCorpus.cpp`` reads it.

Add a thing
-----------

**An error code.** Add an enumerator (a power of two) to ``eagle::err::EagleErrorTypes`` and its message to
``eagle::err::errorMessages`` in ``eagle/util/DeviceError.h``. Raise it with ``EAGLE_GPU_THROW`` or
``EAGLE_GPU_ASSERT``.

**A door function.** Declare it in ``eagle/door/eg_door.h``, implement it beside the others, and add its row to the door
tests. If it validates a manifest or sidecar, add a fixture and its expectation file to ``tests/conformance/``.
