C++ quickstart
==============

.. contents:: On this page
   :local:
   :depth: 2

This page walks through a minimal eagle program in both modes. With CUDA, it captures a kernel
launch into a CUDA graph, instantiates a launcher and replays it (``eagle_demo.cu``). With no GPU,
it dispatches a loop through the OpenMP and SIMD host dispatcher (``eagle_demo.cpp``), which runs on
Linux and macOS.

.. note::

   New to eagle's vocabulary? :doc:`/content/concepts-and-reference/graphs-host-dispatch-threads` introduces ``Stream``,
   ``Graph``, ``StreamCapturer``, and ``Launcher`` one at a time before this
   page puts them together. This page's code block is a working confirmation
   of that walkthrough, not a first introduction.

A minimal program with no GPU (pure C++)
----------------------------------------

Install eagle in ``EAGLE_CPP_MODE`` (see :doc:`installation`). ``cpu::Host::launch`` runs the body once
per sample, ``i.global()`` is the sample index, and a bare call runs on the calling thread (threads
join in only inside an ``omp parallel`` region of the caller):

.. literalinclude:: ../../../eagle_demo.cpp
   :language: cpp
   :start-after: #include <eagle/eagle.h>

Build it with this ``CMakeLists.txt`` (the compiler must support OpenMP) and run it:

.. code-block:: cmake

   cmake_minimum_required(VERSION 3.20)
   project(eagle_demo LANGUAGES CXX)
   find_package(eagle CONFIG REQUIRED)
   add_executable(demo eagle_demo.cpp)
   target_link_libraries(demo PRIVATE eagle::eagle)

.. code-block:: bash

   cmake -S . -B build -DCMAKE_PREFIX_PATH=${CONDA_PREFIX}
   cmake --build build
   ./build/demo

.. code-block:: text

   eagle_demo (C++): OK

``docs/examples/run_examples.sh`` compiles and runs this program with the other host examples.

A minimal capture-and-launch (CUDA)
-----------------------------------

The four objects below are introduced in full in :doc:`/content/concepts-and-reference/graphs-host-dispatch-threads`; in
short, here's what each does in the program that follows:

- ``Stream`` — an RAII wrapper around a ``cudaStream_t``, the ordered queue
  of GPU work a kernel launch goes onto.
- ``StreamCapturer`` — turns launch recording on (``begin()``) and off
  (``end()``), handing back a ``cudaGraph_t``.
- ``Graph`` — collects captured recordings into a runnable dependency graph.
- ``Launcher`` — the instantiated, replayable graph; ``launch()`` submits it
  again, ``synchronize()`` waits for it to finish.

.. code-block:: cpp

   #include <cstdio>
   #include <vector>
   #include <eagle/eagle.h>

   __global__ void addOne(int* buf, int n)
   {
       int tid = threadIdx.x + blockIdx.x * blockDim.x;
       if (tid < n)
           buf[tid] += 1;
   }

   int main()
   {
       constexpr int N = 64;
       int* dBuf = nullptr;
       cudaMalloc(&dBuf, N * sizeof(int));
       cudaMemset(dBuf, 0, N * sizeof(int));

       // RAII stream + graph builder
       eagle::cuda::Stream stream;
       eagle::cuda::Graph  graph;
       graph.stream(stream.cuda());

       // Capture the kernel launch into the graph
       eagle::cuda::StreamCapturer capturer(stream.cuda());
       capturer.begin();
       addOne<<<1, N, 0, stream.cuda()>>>(dBuf, N);
       graph.addNode(eagle::cuda::CapturedGraph{ capturer.end() });

       // Instantiate and replay
       eagle::cuda::Launcher launcher = graph.launcher();
       launcher.launch();
       launcher.synchronize();

       std::vector<int> host(N, -1);
       cudaMemcpy(host.data(), dBuf, N * sizeof(int), cudaMemcpyDeviceToHost);
       cudaFree(dBuf);
       std::printf("eagle_demo: %s\n", host[0] == 1 ? "OK" : "FAIL");
       return 0;
   }

Building the CUDA example
-------------------------

.. code-block:: cmake

   find_package(eagle CONFIG REQUIRED)
   add_executable(demo demo.cu)
   target_link_libraries(demo PRIVATE eagle::eagle)

This arm needs eagle installed in CUDA mode and a GPU to run; it is shown here and not run by the
documentation gate. The CUDA graph launchers do not exist in ``EAGLE_CPP_MODE``: there, use the
``eagle::cpu::Host`` dispatcher as above. See the
:doc:`API reference </content/concepts-and-reference/cpp-api-reference>`.

Next steps
----------

* :doc:`/content/concepts-and-reference/graphs-host-dispatch-threads` — the graph execution model in depth.
* :doc:`API reference </content/concepts-and-reference/cpp-api-reference>` — a tour of every module.

.. seealso::

   :doc:`installation` — install eagle and its aether dependency.
