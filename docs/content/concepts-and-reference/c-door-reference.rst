The run door (C)
================

.. contents:: On this page
   :local:
   :depth: 1

The door is eagle's C API: one header, ``eagle/door/eg_door.h``, and one library, ``libeagle_door``. It is
plain C11, so any language that can call C can run eagle through it. Arrays cross it as DLPack tensors, and
nothing from C++ does. Bindings and backend libraries call it. If you write C++, the
:doc:`C++ API reference <cpp-api-reference>` is the shorter way in. If you use Python,
`hawk <https://amasat01.github.io/hawk/>`__ calls the door for you.

Build and link the library
--------------------------

The library is off by default. Turn it on when you configure eagle, in the same prefix as aether (see
:doc:`../userguide/installation`). The door's sources include aether's facts header first, and aether
installs it as ``include/raptor_facts.h``:

.. code-block:: bash

   cmake -B build \
         -DCMAKE_PREFIX_PATH=${PREFIX} \
         -DCMAKE_INSTALL_PREFIX=${PREFIX} \
         -DEAGLE_CPP_MODE=ON \
         -DEAGLE_BUILD_DOOR=ON \
         -DEAGLE_DOOR_FACTS=${PREFIX}/include/raptor_facts.h
   cmake --build build
   cmake --install build

This builds the host group. Without ``-DEAGLE_CPP_MODE=ON`` eagle builds in CUDA mode, which adds the
device group and also needs ``-DEAGLE_DOOR_CUDA_FACTS`` set to the facts header of the device loop.

Your project then links the imported target ``eagle::door``:

.. code-block:: cmake

   find_package(eagle REQUIRED)
   target_link_libraries(my_program PRIVATE eagle::door)

The door reads arrays as ``DLManagedTensorVersioned``, so your program also includes the DLPack header,
version 1.0 or newer, from the `DLPack project <https://github.com/dmlc/dlpack>`__.

A first program
---------------

This program makes a host-only context and two arrays of five ``float64`` values. An array the door
holds is a plane, ``eg_plane``. The program writes 1 to 5 into
the first, runs a running sum into the second, and reads it back. Last, it makes one call wrong on
purpose, to show how a refusal reads.

.. code-block:: c

   #include <eagle/door/eg_door.h>
   #include <dlpack/dlpack.h>
   #include <stdio.h>

   /* Print the reason the calling thread's last call on ctx was refused. */
   static void printReason(eg_ctx* ctx) {
       char text[256];
       size_t len = 0;
       eg_error(ctx, text, sizeof text, &len);
       printf("refused: %s\n", len < sizeof text ? text : "(longer than the buffer)");
   }

   /* Make a one-axis float64 plane of n elements, owned by eagle. */
   static eg_plane* newPlane(eg_ctx* ctx, int64_t n) {
       struct eg_plane_desc desc = {0};
       desc.struct_size = sizeof desc;
       desc.kind = EG_MEM_HOST;
       desc.ndim = 1;
       desc.dtype_code = kDLFloat;
       desc.dtype_bits = 64;
       desc.shape = &n;
       desc.device = EG_DEVICE_DEFAULT;
       eg_plane* plane = NULL;
       if (eg_plane_new(ctx, &desc, &plane) != EG_OK) printReason(ctx);
       return plane;
   }

   int main(void) {
       struct eg_ctx_settings settings = {0};
       settings.struct_size = sizeof settings;
       settings.abi_major = EG_DOOR_VERSION_MAJOR;
       eg_ctx* ctx = NULL;
       if (eg_ctx_new(&settings, &ctx) != EG_OK) {
           printReason(ctx);
           eg_ctx_free(ctx);
           return 1;
       }

       struct eg_ctx_info info = {0};
       info.struct_size = sizeof info;
       eg_ctx_info(ctx, &info);
       printf("platform %s, door %u\n", info.platform, info.abi_major);

       eg_plane* in = newPlane(ctx, 5);
       eg_plane* out = newPlane(ctx, 5);

       /* Write the input through a DLPack view, then release the view. */
       struct DLManagedTensorVersioned* view = NULL;
       eg_plane_dlpack(ctx, in, &view);
       double* values = view->dl_tensor.data;
       for (int i = 0; i < 5; ++i) values[i] = i + 1;
       view->deleter(view);

       struct eg_scan_desc scan = {0};
       scan.struct_size = sizeof scan;
       scan.in = in;
       scan.out = out;
       scan.op = EG_SCAN_SUM;
       if (eg_scan(ctx, &scan) != EG_OK) printReason(ctx);

       eg_plane_dlpack(ctx, out, &view);
       const double* sums = view->dl_tensor.data;
       for (int i = 0; i < 5; ++i) printf("%g ", sums[i]);
       printf("\n");
       view->deleter(view);

       scan.struct_size = 4; /* not this door's size: refused before any member is read */
       if (eg_scan(ctx, &scan) != EG_OK) printReason(ctx);

       eg_plane_free(ctx, in);
       eg_plane_free(ctx, out);
       eg_ctx_free(ctx);
       return 0;
   }

It prints:

.. code-block:: text

   platform cpu, door 11
   1 3 6 10 15
   refused: eg_scan_desc: size 4, this door's is 40

The rules you just met
----------------------

Every function follows the same few rules, so the program above shows most of them:

- Every call takes the context first and returns an ``eg_status``: ``EG_OK``, or one of three refusal
  kinds. ``EG_NOT_WRITTEN`` means this build of eagle does not do it. ``EG_BAD_REQUEST`` means the input
  is wrong. ``EG_FAULT`` means a valid request failed while it ran.
- A refusal keeps its reason, as text for a person, for the thread that made the call. ``eg_error`` is
  the one function that reads it.
- Every struct starts with ``struct_size``, set to your ``sizeof``. The door takes only its own size and
  writes nothing when the size differs. Members named ``reservedN`` stay 0.
- ``abi_major`` names the door version you built against, ``EG_DOOR_VERSION_MAJOR``. Any other value is
  refused, and the reason names both versions. Any change to the door moves this number.
- A list of unknown length comes in two calls: once with a NULL buffer to learn the length, then again
  with a buffer of that size.
- Each handle belongs to the context that made it. Every ``*_free`` accepts NULL, and ``eg_ctx_free`` frees
  every handle that is still open.

The full list, threads and ``fork`` included, opens the listing below.

What the door covers
--------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Group
     - What it does
   * - Context
     - Make and free a context; read what it is (``eg_ctx_info``) and what the library is (``eg_library_info``); cap its host threads.
   * - Units and plans
     - Load a unit from a unit library (``eg_unit_load``), bind arrays to it in a plan, and launch it.
   * - Planes
     - Take a DLPack tensor (``eg_plane_wrap``), make an array eagle owns (``eg_plane_new``), and hand one back out as DLPack (``eg_plane_dlpack``).
   * - Runs
     - Repeat a plan's step until every sample is done (``eg_runner_new``, ``eg_run``), and run it in reverse.
   * - Operations
     - Reduce, scan, compact, order by key, reorder and copy; matrix products; Fourier transforms.
   * - Host nodes
     - Run a function of yours as one node.
   * - Recording
     - Record a sequence of door calls once, with conditionals and fork and join, and replay it as one graph (``eg_record_begin``, ``eg_graph_launch``).
   * - Devices and streams
     - Count devices, read their properties, and order work with streams and events.

Running on a GPU
----------------

.. note::

   Needs a GPU and a library built in CUDA mode.

For a device context, the first program changes two settings before ``eg_ctx_new``:
``settings.flags = EG_CTX_DEVICE`` and ``settings.device``, the driver ordinal of the device (0 for the
first). ``eg_plane_new`` with ``EG_MEM_DEVICE`` then makes an array in the device's memory. A library built without the device group refuses this with ``EG_NOT_WRITTEN``, and ``eg_error`` reads
``eg_ctx_settings EG_CTX_DEVICE (device 0): the device group is not built``.

Every entry
-----------

The handle types, as the header declares them:

.. literalinclude:: ../../../eagle/door/eg_door.h
   :language: c
   :start-at: typedef struct eg_ctx_s eg_ctx;
   :end-at: typedef struct eg_host_node_s eg_host_node;

The three function types a host node takes, with their text, as the header declares them:

.. literalinclude:: ../../../eagle/door/eg_door.h
   :language: c
   :start-after: /* ---- host nodes
   :end-at: typedef void (*eg_host_release_fn)(void* user);

The defines and enumerations of the header:

.. doxygenfile:: eg_door.h
   :project: EAGLE
   :sections: briefdescription detaileddescription define enum

The functions:

.. doxygenfile:: eg_door.h
   :project: EAGLE
   :sections: func

The union:

.. doxygenunion:: eg_value
   :project: EAGLE

The structs. Five of them share a name with the function that fills them, and the C domain keeps one
entry per name, so those five are shown as the header declares them, member comments included:

.. doxygenstruct:: eg_unit_load_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_ctx_settings
   :project: EAGLE
   :members:

.. literalinclude:: ../../../eagle/door/eg_door.h
   :language: c
   :start-at: struct eg_ctx_info {
   :end-at: };

.. literalinclude:: ../../../eagle/door/eg_door.h
   :language: c
   :start-at: struct eg_library_info {
   :end-at: };

.. doxygenstruct:: eg_plan_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_bind_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_step_graph
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_runner_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_run_report
   :project: EAGLE
   :members:

.. literalinclude:: ../../../eagle/door/eg_door.h
   :language: c
   :start-at: struct eg_runner_figures {
   :end-at: };

.. doxygenstruct:: eg_entry_figures
   :project: EAGLE
   :members:

.. literalinclude:: ../../../eagle/door/eg_door.h
   :language: c
   :start-at: struct eg_plan_counters {
   :end-at: };

.. doxygenstruct:: eg_reduce_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_scan_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_compact_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_order_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_reorder_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_cond_desc
   :project: EAGLE
   :members:

.. literalinclude:: ../../../eagle/door/eg_door.h
   :language: c
   :start-at: struct eg_device_props {
   :end-at: };

.. doxygenstruct:: eg_plane_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_fft_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_gemm_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_host_node_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_child_graph_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_node_vjp
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_record_end_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_graph_reverse_desc
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_graph_node
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_graph_edge
   :project: EAGLE
   :members:

.. doxygenstruct:: eg_graph_description
   :project: EAGLE
   :members:
