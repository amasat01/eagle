// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/**
 * @file eagle_core.cpp
 * @brief nanobind binding of the ``eagle::cuda`` CUDA-graph core.
 *
 * The compiled module of the EAGLE Python package. It exposes exactly the
 * host-side graph primitives the Python ``GraphPipeline`` needs to capture a
 * sequence of externally-issued launches, instantiate the resulting graph, and
 * replay it — the SAME ``eagle::cuda`` classes a native C++ consumer uses, so
 * Python and C++ share one graph implementation.
 *
 * Two images: this module is plain C++ (g++, ``EAGLE_CPU_ONLY``), with no CUDA
 * runtime, toolkit or driver dependency; every CUDA object lives in the backend
 * plugin ``libeagle_cuda.so`` behind the ``eagle-backend/1`` C seam
 * (``src/seam/eagle_backend.h``), loaded on the first call that needs it. The
 * classes below own opaque handles into it. Without a usable backend (no plugin,
 * an incompatible one, no driver or device) those calls raise
 * ``eagle.BackendUnavailable``; the host structures and loader facts never need it.
 *
 * Design boundary: the core owns *capture / instantiate / replay*; the kernels
 * themselves are always issued by the caller (cupy ``RawKernel``, a torch/jax
 * launch, …) onto the stream this module hands out as a raw ``uintptr_t``.
 *
 * Bound surface (minimal, parity-driven):
 *   Stream          — owns a ``cudaStream_t``; ``ptr()`` exposes it to Python.
 *   StreamCapturer  — ``begin()`` / ``end()`` around the captured launches.
 *   CaptureFork     — ``fork()`` / ``join()`` around independent branch work,
 *                     so one capture records siblings instead of a chain.
 *   CaptureConditional — ``begin()`` / ``end()`` weaving a device-evaluated
 *                     IF node around a skippable region's
 *                     launches, on the origin stream OR a CaptureFork branch.
 *   CapturedGraph   — move-only owner of the captured ``cudaGraph_t``;
 *                     ``debug_dot()`` for node introspection (matches cupy).
 *   Graph           — parent container; ``add_node`` folds in the capture and
 *                     harvests its kernel records; ``launcher()`` instantiates.
 *   Launcher        — ``launch()`` / ``synchronize()`` / ``set_logical_size()`` /
 *                     ``set_node_enabled()``.
 *   capture_snapshot_nodes / is_node_toggleable — free functions backing
 *                     ``GraphPipeline.build()``'s per-member node attribution
 *                     (the member-enable "mode=enabled" graph-runtime
 *                     control plane; see ``eagle::cuda::CaptureAttribution.h``).
 *   capture_guard_depth / capture_guard_pending_count — test/diagnostic-only
 *                     introspection of ``eagle::util::CaptureGuardState``
 *                     (STOP-THE-LINE incident fix: a process-wide
 *                     capture-depth counter + deferred-destroy queue so a
 *                     GC-triggered teardown never invalidates an unrelated
 *                     active capture; see ``eagle/util/CaptureGuard.h``).
 *   device_props    — ``eagle::cuda::deviceProps(device)`` as a plain
 *                     dict, every raw + derived field, zero Python-side
 *                     computation (see ``eagle/DeviceProps.h``).
 *   InteropBuffer / fence / event_pool_created — the generic DLPack layer
 *                     (``plugin/interop.h``), see ``interop_binding.h``.
 *   GraphComposer   — the C++-native
 *                     ``eagle::compose::GraphComposer`` parity surface
 *                     (construct/register/build/set_routing/launch/fired/
 *                     reset + introspection; see
 *                     ``eagle/compose/GraphComposer.h``). ``compose.py``'s
 *                     own Python ``GraphComposer`` stays byte-frozen this
 *                     package — folding its launch path onto this engine is
 *                     the named post-boundary follow-on, not this binding.
 */

// Python.h (through nanobind) first: it defines feature-test macros the standard headers also set
#include <nanobind/nanobind.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <initializer_list>
#include <iterator>
#include <mutex>
#include <thread>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include <nanobind/stl/optional.h>  // std::optional <-> None (GraphComposer named args)
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>  // std::vector<uintptr_t> <-> list[int] (capture_snapshot_nodes)
#include <nanobind/stl/pair.h>  // (address, element bytes) plane pairs (reorder_device)
#include <nanobind/stl/array.h>  // launch_raw grid and block triples
#include <nanobind/stl/tuple.h>  // graph-view rows (nodes, edges, plane refs)
#include <nanobind/stl/function.h>  // the recording forward's checkpoint callback

// The heterogeneous execution contract's C++ half.
// `eagle.plan` (Python) decides a Plan; these are the structures it drives, plus
// the loader facts the plan must agree with (the ABI tags and the layout
// self-check sizes). All of it is host code: this module is compiled without a
// device runtime (EAGLE_CPU_ONLY) and reaches the GPU only through the backend
// plugin (src/seam/).
#include "eagle/diff/Record.h"
#include "eagle/diff/Reverse.h"
#include "eagle/diff/Transpose.h"
#include "eagle/diff/Window.h"
#include "eagle/array/host.h"
#include "eagle/events/Sensitivity.h"
#include "eagle/exec/HostSchedule.h"
#include "eagle/exec/HostTeam.h"
#include "eagle/exec/HostTable.h"
#include "eagle/exec/Partition.h"
#include "eagle/exec/TimeLaunch.h"
#include "eagle/exec/Transfer.h"
#include "eagle/filtering/ReorderClasses.h"
#include "eagle/graph/Edges.h"
#include "eagle/graph/Layout.h"
#include "eagle/graph/Render.h"
#include "eagle/cpu/DeviceProps.h"
#include "eagle/policy/Dispatch.h"
#include "eagle/policy/Launch.h"
#include "eagle/policy/Residency.h"
#include "eagle/reduce/canonical.h"
#include "eagle/util/Busy.h"
#include "plugin/gref_abi.h"
#include "plugin/roles.h"

#include "interop_binding.h"  // the generic DLPack layer (eagle.interop)
#include "seam/DeviceKernel.h"
#include "seam/Groups.h"
#include "seam/Loader.h"
#include "seam/Status.h"

const char* eagle_python_version();   // src/eagle_version.cpp

namespace nb = nanobind;

using eagle::exec::HostTeam;
using eagle::exec::Partition;

namespace {

// The documented FT-2 instrument: a counter that is DELIBERATELY plain, so a
// free-threading run can prove its schedule is adversarial enough to lose
// updates before it certifies anything else. Nothing real reads or writes it.
// The read-modify-write is split by a short busy gap so the lost-update window
// is wide enough to expose on every free-threaded build. The gap yields to the
// scheduler: an optimiser may delete a busy loop (clang removes empty ones and
// relaxed atomic stores alike), never a call into the OS.
volatile std::uint64_t g_unsynchronised = 0;

inline void unsynchronisedBump()
{
    const std::uint64_t seen = g_unsynchronised;
    for (int gap = 0; gap < 4; ++gap) std::this_thread::yield();
    g_unsynchronised = seen + 1;
}

/** @brief Turn a Python list of integer pointers into the ``params[]`` array a
 *  plugin entry receives. The caller owns every pointer; this only re-types the
 *  list, exactly as ``eagle.host_launch``'s ctypes marshalling does. */
inline std::vector<void*> asParams(const std::vector<std::uintptr_t>& args)
{
    std::vector<void*> params;
    params.reserve(args.size());
    for (std::uintptr_t a : args) params.push_back(reinterpret_cast<void*>(a));
    return params;
}

/** @brief The CUDA backend (loaded on first use; see src/seam/Loader.h). */
inline eagle_seam::Backend& cuda()
{
    return eagle_seam::backend(eagle_seam::kCuda);
}

/** @brief Raise the Python exception a nonzero status of the CUDA backend means. */
inline void ck_cuda(eagle_backend_status status)
{
    eagle_seam::check(cuda(), status);
}

// The CUDA backend's symbols, for CUDA facilities and for calls that act on CUDA data.
#define EB_CUDA(group, sym) EAGLE_SEAM_CUDA_FN(group, sym)
#define EBX_CUDA(sym) EAGLE_SEAM_CUDA_XFN(sym)

/** @brief The backend named @p kind: the one a data-driven call's data lives on (refused by name when unknown). */
inline eagle_seam::Backend& backendFor(const std::string& kind)
{
    eagle_seam::kindSlot(kind.c_str());
    return eagle_seam::backend(kind);
}

/** @brief Raise the Python exception a nonzero status of @p kind's backend means. */
inline void ck_on(const std::string& kind, eagle_backend_status status)
{
    if (status == EAGLE_BACKEND_OK)
        return;   // the common case looks no backend up
    eagle_seam::check(backendFor(kind), status);
}

// A data-driven call names its backend. EBX_ON resolves the symbol in that backend; CALL_ON also
// checks the status against the same backend, so the error text is always the right one's.
#define EB_ON(kind, group, sym) EAGLE_SEAM_FN_ON((kind).c_str(), group, sym)
#define EBX_ON(kind, sym) EAGLE_SEAM_XFN_ON((kind).c_str(), sym)
#define CALL_ON(kind, sym, ...) ck_on((kind), EBX_ON((kind), sym)(__VA_ARGS__))

/** @brief A raw host pointer as an ``in(i)`` accessor of the canonical tree. */
template <class T>
struct HostPtr {
    const T* p;
    T operator()(eagle::idx_t i) const { return p[i]; }
};

/** @brief A backend-allocated node buffer as a list of ints (the buffer is freed). */
inline std::vector<std::uintptr_t> takeNodes(std::uint64_t* nodes, std::int64_t count)
{
    std::vector<std::uintptr_t> out(nodes, nodes + count);
    cuda().meta().free(nodes);
    return out;
}

/** @brief A zero-filled, size-prefixed desc naming device @p device. */
template <class D>
D makeDesc(std::int32_t device)
{
    D d{};
    d.struct_size = sizeof(D);
    d.device = device;
    return d;
}

// -- Owning wrappers of the backend's opaque handles ------------------------
// Each Python object owns one handle and releases it with its own lifetime. A
// handle CONSUMED by another call (Graph.from_captured / add_node take a
// CapturedGraph, GraphComposer.register_launcher takes a Launcher) is nulled
// here, and any later use raises instead of touching a moved-from object.

struct PyStream {
    eagle_backend_stream h = nullptr;
    PyStream() = default;
    PyStream(const PyStream&) = delete;
    PyStream& operator=(const PyStream&) = delete;
    ~PyStream() { if (h) EB_CUDA("stream", eagle_backend_stream_release)(h); }
};

struct PyCaptured {
    eagle_backend_captured h = nullptr;
    PyCaptured() = default;
    PyCaptured(const PyCaptured&) = delete;
    PyCaptured& operator=(const PyCaptured&) = delete;
    ~PyCaptured() { if (h) EB_CUDA("captured", eagle_backend_captured_release)(h); }
};

struct PyCapturer {
    eagle_backend_capturer h = nullptr;
    PyCapturer() = default;
    PyCapturer(const PyCapturer&) = delete;
    PyCapturer& operator=(const PyCapturer&) = delete;
    ~PyCapturer() { if (h) EB_CUDA("capturer", eagle_backend_capturer_release)(h); }
};

struct PyFork {
    eagle_backend_fork h = nullptr;
    PyFork() = default;
    PyFork(const PyFork&) = delete;
    PyFork& operator=(const PyFork&) = delete;
    ~PyFork() { if (h) EB_CUDA("fork", eagle_backend_fork_release)(h); }
};

struct PyConditional {
    eagle_backend_conditional h = nullptr;
    PyConditional() = default;
    PyConditional(const PyConditional&) = delete;
    PyConditional& operator=(const PyConditional&) = delete;
    ~PyConditional() { if (h) EB_CUDA("conditional", eagle_backend_conditional_release)(h); }
};

struct PyLauncher {
    eagle_backend_launcher h = nullptr;
    PyLauncher() = default;
    PyLauncher(const PyLauncher&) = delete;
    PyLauncher& operator=(const PyLauncher&) = delete;
    ~PyLauncher() { if (h) EB_CUDA("launcher", eagle_backend_launcher_release)(h); }
};

struct PyGraph {
    eagle_backend_graph h = nullptr;
    PyGraph() = default;
    PyGraph(const PyGraph&) = delete;
    PyGraph& operator=(const PyGraph&) = delete;
    ~PyGraph() { if (h) EB_CUDA("graph", eagle_backend_graph_release)(h); }
};

struct PyComposer {
    eagle_backend_composer h = nullptr;
    // Python callables and nested composers the backend calls back into: kept
    // alive here for as long as this composer can launch them.
    std::vector<nb::object> keep;
    PyComposer() = default;
    PyComposer(const PyComposer&) = delete;
    PyComposer& operator=(const PyComposer&) = delete;
    ~PyComposer() { if (h) EBX_CUDA(eagle_backend_x_composer_release)(h); }
};

/** The handle of a wrapper, or a RuntimeError naming the consumed object. */
template <class H>
H need(H h, const char* what)
{
    if (h == nullptr)
        throw std::runtime_error(std::string("eagle: this ") + what
            + " was consumed by an earlier call (moved into a Graph or GraphComposer) and can no longer be used");
    return h;
}

// -- Callback trampolines: Python callables the backend calls back into ------
// They run on the calling thread inside the seam call; a Python exception is
// stored, the call unwinds inside the backend, and eagle_seam::check re-raises it.

std::int32_t stepTrampoline(void* ctx, std::uint64_t stream)
{
    nb::gil_scoped_acquire gil;
    try {
        nb::handle(static_cast<PyObject*>(ctx))(static_cast<std::uintptr_t>(stream));
        return 0;
    } catch (nb::python_error& e) {
        eagle_seam::storeCallbackError(std::move(e));
        return 1;
    } catch (...) {
        return 1;
    }
}

std::int32_t voidTrampoline(void* ctx)
{
    nb::gil_scoped_acquire gil;
    try {
        nb::handle(static_cast<PyObject*>(ctx))();
        return 0;
    } catch (nb::python_error& e) {
        eagle_seam::storeCallbackError(std::move(e));
        return 1;
    } catch (...) {
        return 1;
    }
}

// A host node's function runs on a backend thread, not inside a seam call: it calls the
// Python callable with the GIL held, never touches the backend, and cannot raise into the
// caller, so an exception it raises is reported as unraisable.
void callHostFunc(PyObject* fn)
{
    try {
        const nb::handle callable(fn);
        callable();
    } catch (nb::python_error& e) {
        e.discard_as_unraisable("eagle host node");
    } catch (...) {
    }
}

// Inside a capture the node's function is borrowed: the graph owns the node, and a graph
// with a host node waits for its launches before returning.
void hostFuncTrampoline(void* ctx)
{
    nb::gil_scoped_acquire gil;
    callHostFunc(static_cast<PyObject*>(ctx));
}

// Outside a capture the function runs once, later: it owns a reference until it has run,
// so dropping its HostFunc first frees nothing under it, and interpreter exit waits for it
// (a call that reached Python after finalization would abort the process).
std::mutex pendingHostFuncsMutex;
std::condition_variable pendingHostFuncsDone;
std::size_t pendingHostFuncs = 0;

void ownedHostFuncTrampoline(void* ctx)
{
    {
        nb::gil_scoped_acquire gil;
        callHostFunc(static_cast<PyObject*>(ctx));
        Py_DECREF(static_cast<PyObject*>(ctx));
    }
    const std::lock_guard lock(pendingHostFuncsMutex);
    if (--pendingHostFuncs == 0)
        pendingHostFuncsDone.notify_all();
}

void waitForPendingHostFuncs()
{
    const nb::gil_scoped_release release;    // the pending calls need the GIL to finish
    std::unique_lock lock(pendingHostFuncsMutex);
    pendingHostFuncsDone.wait(lock, [] { return pendingHostFuncs == 0; });
}

// Whether host functions enqueued on @p stream become nodes of a capture. A backend that
// predates the capture query is taken as capturing: its host functions keep the borrowed
// reference they always had.
bool isCapturing(std::uintptr_t stream)
{
    using Query = decltype(&::eagle_backend_stream_is_capturing);
    void* symbol = cuda().optional("eagle_backend_stream_is_capturing");
    if (symbol == nullptr)
        return true;
    Query query = nullptr;
    std::memcpy(&query, &symbol, sizeof query);
    std::int32_t capturing = 0;
    ck_cuda(query(stream, &capturing));
    return capturing != 0;
}

void enqueueOwnedHostFunc(decltype(&::eagle_backend_host_func) hostFunc, std::uintptr_t stream, PyObject* fn)
{
    {
        const std::lock_guard lock(pendingHostFuncsMutex);
        ++pendingHostFuncs;
    }
    Py_INCREF(fn);
    const eagle_backend_status status = hostFunc(stream, &ownedHostFuncTrampoline, fn);
    if (status != EAGLE_BACKEND_OK) {    // never enqueued: undo, then raise
        Py_DECREF(fn);
        const std::lock_guard lock(pendingHostFuncsMutex);
        --pendingHostFuncs;
    }
    ck_cuda(status);
}

/** @brief A Python callable the backend may call from a stream: the owner of the reference. */
struct PyHostFunc {
    nb::object fn;
};

// The garbage collector must see the callables a binding object owns: a callable that
// reaches back to its owner (a host node's function closing over its graph) otherwise
// forms a cycle nothing collects. Clearing is safe because only unreachable objects are
// cleared, and a graph with a host node waits for its launches before returning.
int hostFuncTraverse(PyObject* self, visitproc visit, void* arg)
{
    Py_VISIT(Py_TYPE(self));
    if (!nb::inst_ready(self))
        return 0;
    Py_VISIT(nb::inst_ptr<PyHostFunc>(self)->fn.ptr());
    return 0;
}

int hostFuncClear(PyObject* self)
{
    nb::inst_ptr<PyHostFunc>(self)->fn.reset();
    return 0;
}

PyType_Slot hostFuncSlots[] = { { Py_tp_traverse, reinterpret_cast<void*>(hostFuncTraverse) },
    { Py_tp_clear, reinterpret_cast<void*>(hostFuncClear) }, { 0, nullptr } };

int composerTraverse(PyObject* self, visitproc visit, void* arg)
{
    Py_VISIT(Py_TYPE(self));
    if (!nb::inst_ready(self))
        return 0;
    for (const nb::object& kept : nb::inst_ptr<PyComposer>(self)->keep)
        Py_VISIT(kept.ptr());
    return 0;
}

int composerClear(PyObject* self)
{
    nb::inst_ptr<PyComposer>(self)->keep.clear();
    return 0;
}

PyType_Slot composerSlots[] = { { Py_tp_traverse, reinterpret_cast<void*>(composerTraverse) },
    { Py_tp_clear, reinterpret_cast<void*>(composerClear) }, { 0, nullptr } };

/**
 * @brief Write a captured graph to Graphviz ``dot`` and return the text.
 *
 * Mirrors cupy's ``Graph.debug_dot_str``: both call
 * ``cudaGraphDebugDotPrint`` on the captured ``cudaGraph_t``, so the Python
 * ``num_nodes()`` / ``node_labels()`` parsers produce byte-identical results
 * whichever implementation captured the graph. Called on the CapturedGraph
 * *before* it is consumed by ``Graph::add_node``.
 */
std::string capturedDebugDot(const PyCaptured& c, const std::string& path, unsigned int flags)
{
    if (c.h == nullptr)
        throw std::runtime_error("CapturedGraph is empty (no handle to dot)");
    ck_cuda(EBX_CUDA(eagle_backend_x_captured_debug_dot)(c.h, path.c_str(), flags));
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("could not read dot file: " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// -- The backends' fences, as the interop layer's provider per DLPack device type --

/** Order @p producer before @p consumer on a buffer of DLPack device type @p type, through backend @p kind. */
void fenceOn(const std::string& kind, std::int32_t type, std::int32_t device, std::optional<std::intptr_t> producer,
    std::optional<std::intptr_t> consumer)
{
    eagle_seam::Backend& b = backendFor(kind);
    b.require();
    if (!b.servesDeviceType(type))
        throw eagle_seam::Unavailable("eagle: the " + b.label() + " does not serve DLPack device type "
            + std::to_string(type));
    const auto code = [](std::optional<std::intptr_t> s) {
        return s ? static_cast<std::int64_t>(*s) : static_cast<std::int64_t>(EAGLE_BACKEND_STREAM_NONE);
    };
    ck_on(kind, EB_ON(kind, "interop", eagle_backend_fence)(type, device, code(producer), code(consumer)));
}

void cudaFence(std::int32_t type, std::int32_t device, std::optional<std::intptr_t> producer,
    std::optional<std::intptr_t> consumer)
{
    fenceOn(eagle_seam::kCuda, type, device, producer, consumer);
}

void metalFence(std::int32_t type, std::int32_t device, std::optional<std::intptr_t> producer,
    std::optional<std::intptr_t> consumer)
{
    fenceOn(eagle_seam::kMetal, type, device, producer, consumer);
}

/** A buffer of a device type no eagle backend routes. */
void noBackendFence(std::int32_t type, std::int32_t, std::optional<std::intptr_t>, std::optional<std::intptr_t>)
{
    throw eagle_seam::Unavailable("eagle: no eagle backend serves DLPack device type " + std::to_string(type)
        + " (the backends serve CUDA, 2/3/13, and Metal, 8)");
}


// -- The graph view (eagle/graph/*.h): rows in, text and numbers out --
namespace eg = eagle::graph;

using NodeRow  = std::tuple<std::string, std::string, std::string, std::int64_t, bool>;
using EdgeRow  = std::tuple<std::int64_t, std::int64_t, std::string, std::string>;
using FrameRow = std::tuple<std::string, std::string, std::int64_t>;
using RefRow   = std::tuple<std::string, std::int64_t, std::uint64_t,
    std::vector<std::int64_t>, std::vector<std::int64_t>, std::int64_t, int>;

eg::PlaneRef planeRefOf(const RefRow& r)
{
    const auto& [name, node, base, shape, strides, itemsize, access] = r;
    if (shape.size() != strides.size())
        throw std::invalid_argument("plane '" + name + "': shape and strides differ in length");
    if (access < 0 || access > 2)
        throw std::invalid_argument("plane '" + name + "': access must be 0 (read), 1 (write) or 2 (in place)");
    return { name, node, base, shape, strides, itemsize, access };
}

std::vector<eg::PlaneRef> planeRefsOf(const std::vector<RefRow>& rows)
{
    std::vector<eg::PlaneRef> out;
    out.reserve(rows.size());
    for (const RefRow& r : rows) out.push_back(planeRefOf(r));
    return out;
}

std::vector<eg::SiblingGroup> groupsOf(const std::vector<std::vector<std::vector<std::int64_t>>>& g)
{
    std::vector<eg::SiblingGroup> out;
    for (const auto& branches : g) out.push_back({ branches });
    return out;
}

/** @brief An immutable Description (built once from rows, validated). */
struct PyDescription {
    eg::Description d;
};

} // namespace

#include "array_binding.h"  // eagle.Array / eagle.DType (uses ck and EBX above)

// Column-major batched GEMM on the host (plain loops, parallel over the columns of C): the twin of the device
// seam call, so a plan's host and device forms agree to rounding.
template <class T>
void gemm_host(int op_a, int op_b, std::int64_t m, std::int64_t n, std::int64_t k, const T* a, std::int64_t lda, const T* b,
               std::int64_t ldb, T* c, std::int64_t ldc, std::int64_t batch, std::int64_t sa, std::int64_t sb,
               std::int64_t sc, T alpha, T beta)
{
    for (std::int64_t i = 0; i < batch; ++i) {
        const T* A = a + i * sa;
        const T* B = b + i * sb;
        T* C = c + i * sc;
#pragma omp parallel for schedule(static)
        for (std::int64_t j = 0; j < n; ++j)
            for (std::int64_t r = 0; r < m; ++r) {
                T acc = 0;
                for (std::int64_t l = 0; l < k; ++l) {
                    const T x = op_a ? A[l + r * lda] : A[r + l * lda];
                    const T y = op_b ? B[j + l * ldb] : B[l + j * ldb];
                    acc += x * y;
                }
                C[r + j * ldc] = alpha * acc + (beta == T(0) ? T(0) : beta * C[r + j * ldc]);
            }
    }
}

NB_MODULE(_core, m)
{
    m.doc() = "eagle._core — nanobind binding of the eagle::cuda CUDA-graph "
              "core (capture / instantiate / replay).";
    nb::module_::import_("atexit").attr("register")(nb::cpp_function(&waitForPendingHostFuncs));

    m.def("_unsynchronised_bump", [] { unsynchronisedBump(); },
          "Free-threading canary: increments a deliberately PLAIN counter. "
          "Concurrent calls lose updates; a run that cannot observe the loss "
          "cannot certify the real counters. An instrument, not an API.");
    m.def("_unsynchronised_count", [] { return std::uint64_t{g_unsynchronised}; },
          "The canary counter `_unsynchronised_bump` increments.");

    // The generic DLPack layer: buffer import/validation/export and the
    // stream contract (plugin/interop.h). See interop_binding.h.
    eagle_interop_binding::bind(m);
    eagle_array_binding::bind(m);

    // -- The device backend (eagle-backend/1 seam, see src/seam/) -------------
    eagle_seam::registerTranslators();
    m.attr("BackendUnavailable") = eagle_seam::unavailableType();
    m.attr("CAP_CONDITIONAL_IF_ELSE") = EAGLE_BACKEND_CAP_CONDITIONAL_IF_ELSE;
    m.attr("CAP_CONDITIONAL_SWITCH") = EAGLE_BACKEND_CAP_CONDITIONAL_SWITCH;
    m.attr("LOOP_UNCAPPED") = 0xFFFFFFFFu;
    m.def(
        "memset_device",
        [](std::uintptr_t ptr, std::uint64_t nbytes, std::uintptr_t stream, const std::string& backend) {
            CALL_ON(backend, eagle_backend_memset_device, ptr, nbytes, stream);
        },
        nb::arg("ptr"), nb::arg("nbytes"), nb::arg("stream"), nb::kw_only(), nb::arg("backend"),
        "Stream-ordered, capture-legal zero of `nbytes` of device memory (a captured memset node inside a capture).");
    m.def(
        "memcpy_device",
        [](std::uintptr_t dst, std::uintptr_t src, std::uint64_t nbytes, std::uintptr_t stream) {
            ck_cuda(EBX_CUDA(eagle_backend_memcpy_device)(dst, src, nbytes, stream));
        },
        nb::arg("dst"), nb::arg("src"), nb::arg("nbytes"), nb::arg("stream"),
        "Stream-ordered, capture-legal device copy of `nbytes` (a captured "
        "memcpy node inside a capture): e.g. the decision-cell copy at the "
        "head of an if/elif chain.");
    // Copies, pinned memory and host functions: the backend's when one is loaded, the same
    // call on plain host memory otherwise (a core-only build).
    m.attr("COPY_H2D") = EAGLE_BACKEND_COPY_H2D;
    m.attr("COPY_D2H") = EAGLE_BACKEND_COPY_D2H;
    m.attr("COPY_D2D") = EAGLE_BACKEND_COPY_D2D;
    m.attr("COPY_H2H") = EAGLE_BACKEND_COPY_H2H;
    m.def(
        "memcpy",
        [](std::uintptr_t dst, std::uintptr_t src, std::uint64_t nbytes, std::int32_t kind, std::uintptr_t stream,
           const std::string& backend) {
            if (backendFor(backend).loaded()) {
                CALL_ON(backend, eagle_backend_memcpy, dst, src, nbytes, kind, stream);
                return;
            }
            if (!eagle::exec::validCopyKind(kind))
                throw std::invalid_argument("memcpy: unknown copy kind " + std::to_string(kind));
            eagle::exec::memcpyAsync(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), nbytes,
                static_cast<eagle::exec::CopyKind>(kind), nullptr);
        },
        nb::arg("dst"), nb::arg("src"), nb::arg("nbytes"), nb::arg("kind"), nb::arg("stream") = 0, nb::kw_only(),
        nb::arg("backend"),
        "Stream-ordered, capture-legal copy of `nbytes` in direction `kind` (COPY_H2D, COPY_D2H, "
        "COPY_D2D, COPY_H2H): a memcpy node inside a capture. The ranges are distinct or the same "
        "address, which is a no-op. Without a backend it is a plain memcpy.");
    m.def(
        "host_alloc",
        [](std::uint64_t nbytes) {
            if (cuda().loaded()) {
                std::uint64_t p = 0;
                ck_cuda(EBX_CUDA(eagle_backend_host_alloc)(nbytes, &p));
                return static_cast<std::uintptr_t>(p);
            }
            return nbytes == 0 ? std::uintptr_t(0)
                               : reinterpret_cast<std::uintptr_t>(eagle::exec::hostAlloc(nbytes));
        },
        nb::arg("nbytes"),
        "Address of `nbytes` of page-locked host memory (0 for none); free it with `host_free`. "
        "Without a backend it is aligned plain memory.");
    m.def(
        "host_free",
        [](std::uintptr_t ptr) {
            if (cuda().loaded())
                ck_cuda(EBX_CUDA(eagle_backend_host_free)(ptr));
            else
                eagle::exec::hostFree(reinterpret_cast<void*>(ptr));
        },
        nb::arg("ptr"), "Free an address from `host_alloc` (0 is fine).");
    nb::class_<PyHostFunc>(m, "HostFunc", nb::type_slots(hostFuncSlots))
        .def("__init__", [](PyHostFunc* self, nb::callable fn) { new (self) PyHostFunc{nb::object(fn)}; }, nb::arg("fn"),
            "Holds the Python callable `fn` for the backend to call from a stream. Keep this object "
            "alive for as long as the graph that captured it can replay.")
        .def(
            "enqueue",
            [](PyHostFunc& h, std::uintptr_t stream) {
                if (cuda().loaded()) {
                    const auto hostFunc = EBX_CUDA(eagle_backend_host_func);   // refused by name when absent
                    if (isCapturing(stream))
                        ck_cuda(hostFunc(stream, &hostFuncTrampoline, h.fn.ptr()));
                    else
                        enqueueOwnedHostFunc(hostFunc, stream, h.fn.ptr());
                    return;
                }
                h.fn();  // no stream to wait for: a direct call, its exception raised here
            },
            nb::arg("stream") = 0,
            "Call `fn()` once the work enqueued before it on `stream` is done; inside a capture, a "
            "host node that runs on every replay. `fn` runs on a backend thread with the GIL, must not "
            "call CUDA, and an exception it raises is reported as unraisable. Outside a capture the call "
            "keeps `fn` alive until it has run, and interpreter exit waits for it. Without a backend it "
            "is called now and its exception propagates.");
    // Seam minor 7: device scope, modules, raw launch, built-in cell ops, strided copy. Each is
    // bound on its own: a backend without one raises BackendUnavailable naming it.
    m.def(
        "device_count", [](const std::string& backend) {
            std::int32_t n = 0;
            CALL_ON(backend, eagle_backend_device_count, &n);
            return n;
        },
        nb::kw_only(), nb::arg("backend"), "How many devices `backend` sees.");
    m.def(
        "set_device", [](std::int32_t device, const std::string& backend) { CALL_ON(backend, eagle_backend_set_device, device); },
        nb::arg("device"), nb::kw_only(), nb::arg("backend"),
        "Make `device` this thread's current device (its primary context).");
    m.def(
        "launch_status",
        [](std::int32_t device, const std::string& backend) {
            if (backendFor(backend).loaded())  // no backend loaded: no device launch was ever issued, so nothing is pending
                CALL_ON(backend, eagle_backend_launch_status, device);
        },
        nb::arg("device") = -1, nb::kw_only(), nb::arg("backend"),
        "Raise RuntimeError naming the CUDA error when a launch issued on `device` (-1: the current one) left one "
        "pending (and clear it). A query of the launch error, not a wait.");
    m.def(
        "get_device", [](const std::string& backend) {
            std::int32_t d = 0;
            CALL_ON(backend, eagle_backend_get_device, &d);
            return d;
        },
        nb::kw_only(), nb::arg("backend"),
        "This thread's current device ordinal (no device properties read, no context made).");
    m.def(
        "device_synchronize",
        [](std::int32_t device, const std::string& backend) {
            eagle_array_binding::run_sync_hook(-1);
            const auto sync = EBX_ON(backend, eagle_backend_device_synchronize);
            eagle_backend_status status;
            {
                nb::gil_scoped_release release;
                status = sync(device);
            }
            ck_on(backend, status);           // raising needs the GIL back
        },
        nb::arg("device") = -1, nb::kw_only(), nb::arg("backend"),
        "Block the host until every stream of `device` (-1: the current one) of `backend` is idle.");
    m.def("set_sync_hook", [](nb::object fn) { eagle_array_binding::sync_hook() = fn; }, nb::arg("fn"),
          "Run `fn(stream)` before eagle waits on the device (`fn(-1)`) or a stream, or reads "
          "device data back to the host (`get`, `tolist`). `None` unsets it.");
    m.def(
        "stream_is_capturing",
        [](std::uintptr_t stream) {
            std::int32_t capturing = 0;
            ck_cuda(EBX_CUDA(eagle_backend_stream_is_capturing)(stream, &capturing));
            return capturing != 0;
        },
        nb::arg("stream") = 0, "Is `stream` (0: the legacy default stream) inside a capture?");
    m.def(
        "device_mem_info",
        [](std::int32_t device) {
            struct eagle_backend_device_props p {};
            p.struct_size = sizeof p;
            ck_cuda(EB_CUDA("device", eagle_backend_device_props)(device, &p));
            if (p.struct_size < offsetof(struct eagle_backend_device_props, free_mem_bytes) + sizeof p.free_mem_bytes)
                throw std::runtime_error("device_mem_info: the backend reports no memory fields (seam older than 1.7)");
            return std::make_pair(p.total_mem_bytes, p.free_mem_bytes);
        },
        nb::arg("device") = -1, "`(total_bytes, free_bytes)` of `device` (-1: the current one).");
    m.def(
        "module_load",
        [](nb::bytes image, std::int32_t device, const std::string& backend) {
            std::uint64_t module = 0;
            CALL_ON(backend, eagle_backend_module_load, image.c_str(), image.size(), device, &module);
            return static_cast<std::uintptr_t>(module);
        },
        nb::arg("image"), nb::arg("device") = -1, nb::kw_only(), nb::arg("backend"),
        "Load a module image (bytes) into `device` of `backend`: a cubin, fatbin or PTX text for CUDA, MSL "
        "source for Metal. The module handle, as an int; free it with `module_release` on the same backend.");
    m.def(
        "module_load_jit",
        [](nb::bytes image, std::uint32_t max_registers, std::int32_t device) {
            std::uint64_t module = 0;
            ck_cuda(EBX_CUDA(eagle_backend_module_load_jit)(image.c_str(), image.size(), device, max_registers, &module));
            return static_cast<std::uintptr_t>(module);
        },
        nb::arg("image"), nb::arg("max_registers") = 0, nb::arg("device") = -1,
        "`module_load` of PTX text compiled under a cap of `max_registers` registers per thread (0: no cap).");
    m.def(
        "gemm",
        [](std::uint32_t dtype, std::uint32_t op_a, std::uint32_t op_b, std::int64_t mm, std::int64_t nn, std::int64_t kk,
           std::uintptr_t a, std::int64_t lda, std::uintptr_t b, std::int64_t ldb, std::uintptr_t c, std::int64_t ldc,
           std::int64_t batch, std::int64_t sa, std::int64_t sb, std::int64_t sc, double alpha, double beta,
           std::uintptr_t stream, std::int32_t device, bool host) {
            if (host) {
                nb::gil_scoped_release release;
                if (dtype == EAGLE_BACKEND_GEMM_F32)
                    gemm_host<float>(op_a, op_b, mm, nn, kk, reinterpret_cast<const float*>(a), lda, reinterpret_cast<const float*>(b), ldb,
                                     reinterpret_cast<float*>(c), ldc, batch, sa, sb, sc, static_cast<float>(alpha), static_cast<float>(beta));
                else
                    gemm_host<double>(op_a, op_b, mm, nn, kk, reinterpret_cast<const double*>(a), lda, reinterpret_cast<const double*>(b), ldb,
                                      reinterpret_cast<double*>(c), ldc, batch, sa, sb, sc, alpha, beta);
                return;
            }
            eagle_backend_gemm_desc d {};
            d.struct_size = sizeof d; d.dtype = dtype; d.device = device; d.op_a = op_a; d.op_b = op_b; d.stream = stream;
            d.m = mm; d.n = nn; d.k = kk; d.lda = lda; d.ldb = ldb; d.ldc = ldc; d.a = a; d.b = b; d.c = c;
            d.batch = batch; d.stride_a = sa; d.stride_b = sb; d.stride_c = sc; d.alpha = alpha; d.beta = beta;
            ck_cuda(EBX_CUDA(eagle_backend_gemm)(&d));
        },
        nb::arg("dtype"), nb::arg("op_a"), nb::arg("op_b"), nb::arg("m"), nb::arg("n"), nb::arg("k"), nb::arg("a"), nb::arg("lda"),
        nb::arg("b"), nb::arg("ldb"), nb::arg("c"), nb::arg("ldc"), nb::arg("batch") = 1, nb::arg("stride_a") = 0,
        nb::arg("stride_b") = 0, nb::arg("stride_c") = 0, nb::arg("alpha") = 1.0, nb::arg("beta") = 0.0, nb::arg("stream") = 0,
        nb::arg("device") = -1, nb::arg("host") = false,
        "Batched column-major GEMM on raw addresses: C = alpha op(A) op(B) + beta C. `host`: plain loops (OpenMP); else "
        "cuBLAS through the backend (raises BackendUnavailable when cuBLAS is absent).");
    m.def(
        "gemm_release", [](std::uintptr_t stream, std::int32_t device) { EBX_CUDA(eagle_backend_gemm_release)(device, stream); },
        nb::arg("stream"), nb::arg("device") = -1, "Destroy the cuBLAS handle kept for (device, stream), if any.");
    m.def(
        "link_ptx",
        [](nb::bytes image, std::uint32_t max_registers, std::int32_t device) {
            std::uint64_t size = 0;
            ck_cuda(EBX_CUDA(eagle_backend_link_ptx)(image.c_str(), image.size(), device, max_registers, nullptr, 0, &size));
            std::string cubin(size, '\0');
            ck_cuda(EBX_CUDA(eagle_backend_link_ptx)(image.c_str(), image.size(), device, max_registers, cubin.data(), size, &size));
            return nb::bytes(cubin.data(), cubin.size());
        },
        nb::arg("image"), nb::arg("max_registers") = 0, nb::arg("device") = -1,
        "Link PTX text for `device` under a cap of `max_registers` registers per thread (0: no cap): the cubin, as bytes.");
    m.def(
        "module_function",
        [](std::uintptr_t module, const std::string& name, const std::string& backend) {
            std::uint64_t f = 0;
            CALL_ON(backend, eagle_backend_module_function, module, name.c_str(), &f);
            return static_cast<std::uintptr_t>(f);
        },
        nb::arg("module"), nb::arg("name"), nb::kw_only(), nb::arg("backend"),
        "The function `name` of a module `backend` loaded (a raw handle, as an int).");
    m.def(
        "module_release",
        [](std::uintptr_t module, std::int32_t device, const std::string& backend) {
            EBX_ON(backend, eagle_backend_module_release)(module, device);
        },
        nb::arg("module"), nb::arg("device") = -1, nb::kw_only(), nb::arg("backend"), "Unload a module (0 is fine).");
    m.def(
        "function_attribute",
        [](std::uintptr_t function, std::int32_t attribute) {
            std::int32_t value = 0;
            ck_cuda(EBX_CUDA(eagle_backend_function_attribute)(function, attribute, &value));
            return value;
        },
        nb::arg("function"), nb::arg("attribute"),
        "One CUfunction attribute (0 max threads per block, 1 static shared, 2 const, 3 local, 4 registers) of a raw function.");
    m.def(
        "launch_raw",
        [](std::uintptr_t function, std::array<std::uint32_t, 3> grid, std::array<std::uint32_t, 3> block,
           const std::vector<std::uintptr_t>& args, std::uintptr_t stream, std::uint32_t shared, std::int32_t device) {
            std::vector<void*> a = asParams(args);
            eagle_backend_launch_raw_desc d {};
            d.struct_size = sizeof d;
            d.device = device;
            d.shared_bytes = shared;
            d.function = function;
            d.stream = stream;
            std::copy(grid.begin(), grid.end(), d.grid);
            std::copy(block.begin(), block.end(), d.block);
            d.args = reinterpret_cast<std::uintptr_t>(a.data());
            d.arg_count = static_cast<std::uint32_t>(a.size());
            ck_cuda(EBX_CUDA(eagle_backend_launch_raw)(&d));
        },
        nb::arg("function"), nb::arg("grid"), nb::arg("block"), nb::arg("args"), nb::arg("stream") = 0,
        nb::arg("shared") = 0, nb::arg("device") = -1,
        "One kernel launch of a raw function on `stream` (capture-legal). `grid` and `block` are 3-tuples; "
        "`args` is a list of integers, each the ADDRESS of one argument value, which the caller keeps alive "
        "until the call returns.");
    for (const auto& [name, code] : std::initializer_list<std::pair<const char*, std::uint32_t>> {
             { "CELL_BUMP", EAGLE_BACKEND_CELL_BUMP }, { "CELL_MASK_COUNT", EAGLE_BACKEND_CELL_MASK_COUNT },
             { "CELL_POLICY", EAGLE_BACKEND_CELL_POLICY }, { "CELL_IDENTITY", EAGLE_BACKEND_CELL_IDENTITY },
             { "CELL_COUNT_FIRED", EAGLE_BACKEND_CELL_COUNT_FIRED }, { "CELL_GROUP_AND", EAGLE_BACKEND_CELL_GROUP_AND },
             { "CELL_SCALE_COUNT", EAGLE_BACKEND_CELL_SCALE_COUNT }, { "CELL_CAST", EAGLE_BACKEND_CELL_CAST },
             { "CELL_CONTIGUOUS_GATHER", EAGLE_BACKEND_CELL_CONTIGUOUS_GATHER },
             { "CELL_ADD", EAGLE_BACKEND_CELL_ADD }, { "CELL_FILL", EAGLE_BACKEND_CELL_FILL },
             { "CELL_SUB", EAGLE_BACKEND_CELL_SUB }, { "CELL_MUL", EAGLE_BACKEND_CELL_MUL },
             { "CELL_MAX", EAGLE_BACKEND_CELL_MAX }, { "CELL_EQ", EAGLE_BACKEND_CELL_EQ },
             { "CELL_NE", EAGLE_BACKEND_CELL_NE }, { "CELL_GT", EAGLE_BACKEND_CELL_GT },
             { "CELL_WHERE", EAGLE_BACKEND_CELL_WHERE }, { "CELL_CLIP", EAGLE_BACKEND_CELL_CLIP },
             { "CELL_ARANGE", EAGLE_BACKEND_CELL_ARANGE }, { "CELL_LINSPACE", EAGLE_BACKEND_CELL_LINSPACE },
             { "CELL_TAKE", EAGLE_BACKEND_CELL_TAKE }, { "CELL_CUMSUM", EAGLE_BACKEND_CELL_CUMSUM },
             { "CELL_SCATTER", EAGLE_BACKEND_CELL_SCATTER }, { "CELL_COUNT_NONZERO", EAGLE_BACKEND_CELL_COUNT_NONZERO },
             { "CELL_FLATNONZERO", EAGLE_BACKEND_CELL_FLATNONZERO }, { "CELL_ADDS", EAGLE_BACKEND_CELL_ADDS },
             { "CELL_SUBS", EAGLE_BACKEND_CELL_SUBS }, { "CELL_MULS", EAGLE_BACKEND_CELL_MULS },
             { "CELL_MAXS", EAGLE_BACKEND_CELL_MAXS }, { "CELL_EQS", EAGLE_BACKEND_CELL_EQS },
             { "CELL_NES", EAGLE_BACKEND_CELL_NES }, { "CELL_GTS", EAGLE_BACKEND_CELL_GTS },
             { "CELL_RSUBS", EAGLE_BACKEND_CELL_RSUBS }, { "CELL_LTS", EAGLE_BACKEND_CELL_LTS },
             { "CELL_STRIDED_COPY", EAGLE_BACKEND_CELL_STRIDED_COPY } })
        m.attr(name) = code;
    for (const auto& [name, code] : std::initializer_list<std::pair<const char*, int>> {
             { "DTYPE_BOOL", EAGLE_BACKEND_DTYPE_BOOL }, { "DTYPE_UINT8", EAGLE_BACKEND_DTYPE_UINT8 },
             { "DTYPE_INT32", EAGLE_BACKEND_DTYPE_INT32 }, { "DTYPE_UINT32", EAGLE_BACKEND_DTYPE_UINT32 },
             { "DTYPE_INT64", EAGLE_BACKEND_DTYPE_INT64 }, { "DTYPE_UINT64", EAGLE_BACKEND_DTYPE_UINT64 },
             { "DTYPE_FLOAT32", EAGLE_BACKEND_DTYPE_FLOAT32 }, { "DTYPE_FLOAT64", EAGLE_BACKEND_DTYPE_FLOAT64 },
             { "DTYPE_FLOAT16", EAGLE_BACKEND_DTYPE_FLOAT16 }, { "DTYPE_BFLOAT16", EAGLE_BACKEND_DTYPE_BFLOAT16 } })
        m.attr(name) = code;
    m.def(
        "cell_op",
        [](std::uint32_t op, std::uintptr_t stream, std::int64_t n, const std::vector<std::uintptr_t>& p,
           const std::vector<std::int64_t>& i, std::int32_t device, const std::vector<double>& f,
           const std::string& backend) {
            eagle_backend_cell_op_desc d {};
            d.struct_size = sizeof d;
            d.op = op;
            d.device = device;
            d.stream = stream;
            d.n = n;
            if (p.size() > std::size(d.p) || i.size() > std::size(d.i))
                throw std::invalid_argument("cell_op: at most 6 addresses and 10 integers");
            std::copy(p.begin(), p.end(), d.p);
            std::copy(i.begin(), i.end(), d.i);
            if (f.size() > std::size(d.f))
                throw std::invalid_argument("cell_op: at most 2 floats");
            std::copy(f.begin(), f.end(), d.f);
            CALL_ON(backend, eagle_backend_cell_op, &d);
        },
        nb::arg("op"), nb::arg("stream"), nb::arg("n") = 0, nb::arg("p") = std::vector<std::uintptr_t> {},
        nb::arg("i") = std::vector<std::int64_t> {}, nb::arg("device") = -1, nb::arg("f") = std::vector<double> {},
        nb::kw_only(), nb::arg("backend"),
        "Enqueue one built-in op (the CELL_* codes) on `stream`: capture-legal, integer kernels, no JIT. "
        "`p` are device addresses and `i` integer arguments, per op (see eagle_backend.h).");
    m.def(
        "cumsum_scratch_bytes", [](std::int64_t n) { return eagle::array::cumsum_scratch_bytes(n); }, nb::arg("n"),
        "Bytes of scratch `cell_op(CELL_CUMSUM, ...)` needs (as `p[2]`) for `n` elements; the op zeroes it itself.");
    m.def(
        "host_op",
        [](std::uint32_t op, std::int64_t n, const std::vector<std::uintptr_t>& p, const std::vector<std::int64_t>& i,
           const std::vector<double>& f) {
            if (p.size() > 4 || i.size() > 10 || f.size() > 2)
                throw std::invalid_argument("host_op: at most 4 addresses, 10 integers, 2 floats");
            eagle::array::Args a;
            auto at = [&](std::size_t k) { return k < p.size() ? reinterpret_cast<void*>(p[k]) : nullptr; };
            a.p0 = at(0); a.p1 = at(1); a.p2 = at(2); a.p3 = at(3);
            a.n = n;
            a.i0 = i.size() > 0 ? i[0] : 0;
            a.i1 = i.size() > 1 ? i[1] : 0;
            a.f0 = f.size() > 0 ? f[0] : 0.0;
            a.f1 = f.size() > 1 ? f[1] : 0.0;
            a.dtype = i.size() > 9 ? static_cast<int>(i[9]) : 7;
            eagle::array::host::run(static_cast<eagle::array::Op>(op), a);
        },
        nb::arg("op"), nb::arg("n"), nb::arg("p"), nb::arg("i") = std::vector<std::int64_t> {},
        nb::arg("f") = std::vector<double> {},
        "The host twin of `cell_op` for the array ops 10-23 (OpenMP + SIMD over the same body), on host memory.");
    m.attr("MEM_DEVICE") = EAGLE_BACKEND_MEM_DEVICE;
    m.attr("MEM_PINNED") = EAGLE_BACKEND_MEM_PINNED;
    m.def(
        "mem_alloc",
        [](std::int32_t kind, std::int32_t device, std::uint64_t nbytes, std::uintptr_t stream, const std::string& backend) {
            std::uint64_t chunk = 0, ptr = 0;
            CALL_ON(backend, eagle_backend_mem_alloc, kind, device, nbytes, stream, &chunk, &ptr);
            return std::make_pair(static_cast<std::uintptr_t>(chunk), static_cast<std::uintptr_t>(ptr));
        },
        nb::arg("kind"), nb::arg("device") = -1, nb::arg("nbytes"), nb::arg("stream") = 0, nb::kw_only(), nb::arg("backend"),
        "`(chunk, address)` of `nbytes` of MEM_DEVICE (stream-ordered on `stream`) or MEM_PINNED memory; refused by "
        "name inside a capture. Free with `mem_release(chunk)`.");
    m.def(
        "mem_release", [](std::uintptr_t chunk, const std::string& backend) { EBX_ON(backend, eagle_backend_mem_release)(chunk); },
        nb::arg("chunk"), nb::kw_only(), nb::arg("backend"),
        "Free a `mem_alloc` chunk (0 is fine); stream-ordered, deferred while its stream is capturing.");
    m.def(
        "mem_drain",
        [] {
            std::int64_t left = 0;
            ck_cuda(EBX_CUDA(eagle_backend_mem_drain)(&left));
            return left;
        },
        "Run the deferred frees now; the number still queued.");
    m.def(
        "stream_sync",
        [](std::uintptr_t stream, std::int32_t device, const std::string& backend) {
            const auto sync = EBX_ON(backend, eagle_backend_stream_sync);
            eagle_backend_status status;
            {
                nb::gil_scoped_release release;
                status = sync(device, stream);
            }
            ck_on(backend, status);
        },
        nb::arg("stream") = 0, nb::arg("device") = -1, nb::kw_only(), nb::arg("backend"),
        "Block the host until `stream` (0: the legacy default stream) is idle; only that stream. Fails inside a capture.");
    m.def(
        "event_create",
        [](std::int32_t device) {
            std::uint64_t e = 0;
            ck_cuda(EBX_CUDA(eagle_backend_event_create)(device, &e));
            return static_cast<std::uintptr_t>(e);
        },
        nb::arg("device") = -1, "A timing-free event on `device` (a raw handle, as an int).");
    m.def(
        "event_create_timed",
        [](std::int32_t device) {
            std::uint64_t e = 0;
            ck_cuda(EBX_CUDA(eagle_backend_event_create_timed)(device, &e));
            return static_cast<std::uintptr_t>(e);
        },
        nb::arg("device") = -1, "An event that keeps its timestamp, on `device` (a raw handle, as an int).");
    m.def(
        "event_elapsed",
        [](std::uintptr_t start, std::uintptr_t end) {
            float ms = 0.f;
            ck_cuda(EBX_CUDA(eagle_backend_event_elapsed)(start, end, &ms));
            return ms;
        },
        nb::arg("start"), nb::arg("end"), "Milliseconds between two completed timed events.");
    m.def(
        "event_record",
        [](std::uintptr_t event, std::uintptr_t stream) { ck_cuda(EBX_CUDA(eagle_backend_event_record)(event, stream)); },
        nb::arg("event"), nb::arg("stream") = 0, "Record `event` on `stream` (0: the legacy default). Capture-legal.");
    m.def(
        "event_wait",
        [](std::uintptr_t stream, std::uintptr_t event) { ck_cuda(EBX_CUDA(eagle_backend_event_wait)(stream, event)); },
        nb::arg("stream"), nb::arg("event"), "Make `stream` wait for what `event` last recorded. Capture-legal.");
    m.def(
        "event_release",
        [](std::uintptr_t event, std::int32_t device) { EBX_CUDA(eagle_backend_event_release)(event, device); },
        nb::arg("event"), nb::arg("device") = -1, "Destroy an event (0 is fine).");
    m.def(
        "pointer_device",
        [](std::uintptr_t ptr, const std::string& backend) {
            std::int32_t dev = -1;
            CALL_ON(backend, eagle_backend_pointer_device, ptr, &dev);
            return dev;
        },
        nb::arg("ptr"), nb::kw_only(), nb::arg("backend"),
        "The device ordinal of `backend` holding `ptr`, or -1 for host / unknown memory.");
    m.def(
        "memcpy_strided",
        [](std::uintptr_t dst, std::uint64_t dstPitch, std::uintptr_t src, std::uint64_t srcPitch,
           std::uint64_t widthBytes, std::uint64_t height, std::int32_t kind, std::uintptr_t stream) {
            ck_cuda(EBX_CUDA(eagle_backend_memcpy_strided)(dst, dstPitch, src, srcPitch, widthBytes, height, kind, stream));
        },
        nb::arg("dst"), nb::arg("dst_pitch"), nb::arg("src"), nb::arg("src_pitch"), nb::arg("width_bytes"),
        nb::arg("height"), nb::arg("kind"), nb::arg("stream") = 0,
        "Stream-ordered, capture-legal copy of `height` rows of `width_bytes` bytes, row starts `dst_pitch` / "
        "`src_pitch` bytes apart, direction `kind` (COPY_H2D, COPY_D2H, COPY_D2D).");
    // The interop layer re-fences a device buffer through a provider per DLPack
    // device type: the CUDA types route to the cuda backend and kDLMetal to the metal
    // backend (each loaded on that first use); every other device type raises
    // BackendUnavailable naming it.
    for (std::int32_t type = 2; type < 64; ++type)
        eagle::interop::set_fence_provider(type, &noBackendFence);
    for (std::int32_t type : { std::int32_t(kDLCUDA), std::int32_t(kDLCUDAHost), std::int32_t(kDLCUDAManaged) })
        eagle::interop::set_fence_provider(type, &cudaFence);
    eagle::interop::set_fence_provider(std::int32_t(kDLMetal), &metalFence);
    m.def(
        "event_pool_created",
        [] {
            std::int64_t n = 0;
            ck_cuda(EB_CUDA("interop", eagle_backend_event_pool_created)(&n));
            return n;
        },
        "How many events the fence pool has created.");
    m.def(
        "cuda_backend",
        [](const std::string& kind) {
            eagle_seam::Backend& b = eagle_seam::backend(kind);
            nb::dict d;
            d["kind"] = b.kind();
            d["loaded"] = b.loaded();
            d["path"] = b.path();
            d["version"] = b.loaded()
                ? std::to_string(b.version() >> 16) + "." + std::to_string(b.version() & 0xffffu)
                : std::string();
            d["error"] = b.error();
            d["capabilities"] = b.capabilities();
            d["device_types"] = b.deviceTypes();
            nb::dict info;
            if (b.loaded()) {
                // Fields past the size the backend wrote back are ABSENT.
                const auto& i = b.buildInfo();
                const auto has = [&](std::size_t end) { return i.struct_size >= end; };
                using BI = struct eagle_backend_build_info;
                info["struct_size"] = i.struct_size;
                if (has(offsetof(BI, abi_version) + sizeof i.abi_version))
                    info["abi_version"] = i.abi_version;
                if (has(offsetof(BI, cudart_version) + sizeof i.cudart_version))
                    info["cudart_version"] = i.cudart_version;
                if (has(offsetof(BI, eagle_version) + sizeof i.eagle_version)) {
                    // a plugin built once for every commit carries no version ("unknown"): the core's stands for it
                    std::string version(i.eagle_version);
                    info["eagle_version"] = version == "unknown" ? std::string(eagle_python_version()) : version;
                }
                if (has(offsetof(BI, archs) + sizeof i.archs))
                    info["archs"] = std::string(i.archs);
                if (has(offsetof(BI, backend_kind) + sizeof i.backend_kind))
                    info["backend_kind"] = std::string(i.backend_kind);
            }
            d["build_info"] = info;
            nb::dict groups;
            for (const eagle_seam::GroupSpec& g : eagle_seam::groups())
                groups[g.name] = b.groupError(g);
            d["groups"] = groups;
            nb::dict experimental;
            for (const char* s : eagle_seam::experimentalSymbols())
                experimental[s] = b.optional(s) != nullptr;
            d["experimental"] = experimental;
            return d;
        },
        nb::arg("kind") = eagle_seam::kCuda,
        "Load (once) and describe the backend plugin of `kind` (CUDA by default): whether it loaded, "
        "from where, its seam version and capability bits, its build info, "
        "and per capability group the reason it is unavailable ('' when "
        "bound). Diagnostics only; never raises.");

    // -----------------------------------------------------------------------
    // The HETEROGENEOUS EXECUTION CONTRACT (aether-abi/2).
    //
    // The plan goes in Python and the execution in C++:
    // `eagle.plan` maps (manifest execution axis x residency x structures) to a
    // Plan, and these are what it drives. Nothing here decides anything -- the
    // placement RULES are here only so the Python planner and the C++ loader
    // cannot disagree about them (one spelling, `eagle/exec/Partition.h`).
    // -----------------------------------------------------------------------
    nb::class_<Partition>(m, "Partition")
        .def(nb::init<>())
        .def("__init__",
            [](Partition* self, std::int64_t base, std::int64_t count,
               std::int64_t n_samples) {
                new (self) Partition{ base, count, n_samples };
            },
            nb::arg("base"), nb::arg("count"), nb::arg("n_samples"),
            "The launch partition {base, count, nSamples}. `base` is this "
            "partition's first global sample, `count` how many it covers, and "
            "`n_samples` the TRUE total the run spans -- the number every wide / "
            "accumulate plane is addressed against, whatever the cut.")
        .def_static("whole", &Partition::whole, nb::arg("n"),
            "The legacy shape: one partition covering everything.")
        .def_rw("base", &Partition::base)
        .def_rw("count", &Partition::count)
        .def_rw("n_samples", &Partition::nSamples)
        .def("is_whole", &Partition::is_whole,
            "Is this the whole view -- the only shape a legacy aether-abi/1 "
            "plugin may be handed?")
        .def("__repr__", [](const Partition& p) {
            return "Partition(base=" + std::to_string(p.base) + ", count=" +
                   std::to_string(p.count) + ", n_samples=" +
                   std::to_string(p.nSamples) + ")";
        });

    m.def("check_placement",
        [](const std::string& access, const std::string& structure,
           int npartitions) {
            eagle::exec::check_placement(access, structure, npartitions);
        },
        nb::arg("access"), nb::arg("structure"), nb::arg("npartitions") = 1,
        "Is running a body of declared `access` under `structure` over "
        "`npartitions` partitions LEGAL? Raises naming the rule. "
        "`access` is the manifest's exec_access; `structure` is one of "
        "device_kernel / host_team / rank_partition / device_group.");

    m.def("compact_device",
        [](std::uintptr_t mask, std::uintptr_t index_map, std::uintptr_t count, std::uintptr_t scratch,
           std::int64_t n, std::uintptr_t stream, std::uint32_t flags, std::int32_t device,
           std::uintptr_t live32, std::uintptr_t span, std::uintptr_t fire, float theta) {
            auto d = makeDesc<eagle_backend_compact_desc>(device);
            d.flags = flags;
            d.mask = mask;
            d.index_map = index_map;
            d.count = count;
            d.scratch = scratch;
            d.n = n;
            d.stream = stream;
            d.live32 = live32;
            d.span = span;
            d.fire = fire;
            d.theta = theta;
            ck_cuda(EB_CUDA("filtering", eagle_backend_compact_device)(&d));
            return static_cast<std::int64_t>(d.scratch_bytes);
        },
        nb::arg("mask"), nb::arg("index_map"), nb::arg("count"), nb::arg("scratch"), nb::arg("n"),
        nb::arg("stream") = 0, nb::arg("flags") = 0, nb::arg("device") = -1, nb::arg("live32") = 0,
        nb::arg("span") = 0, nb::arg("fire") = 0, nb::arg("theta") = 0.0f,
        "Active-set compaction (the `filtering` group): enqueue predicate -> scan -> "
        "scatter of `n` samples on `stream`, writing the ascending kept indices to "
        "`index_map` (int32) and their number to `count` (uint32); every buffer is a "
        "device address as an integer. With `live32` (and `span`, `fire`, `theta`) the "
        "compaction also computes the reorder trigger: `live32` the 32-sample groups "
        "holding a kept sample, `fire` = count < theta * 32 * live32, count < span and "
        "span >= 4096. "
        "With `scratch == 0` nothing is enqueued and the "
        "return value is the scratch size in bytes the call needs; otherwise it returns 0.");

    // A reorder entry: the plane table crosses as (address, element bytes) pairs.
    auto reorderDesc = [](const std::vector<std::pair<std::uintptr_t, std::uint32_t>>& planes,
                           std::vector<eagle_backend_reorder_plane>& table, std::int64_t n, std::uintptr_t scratch,
                           std::uintptr_t stream, std::uint32_t flags, std::int32_t device) {
        table.clear();
        for (const auto& [data, bytes] : planes) {
            eagle_backend_reorder_plane p{};
            p.data = data;
            p.elem_bytes = bytes;
            table.push_back(p);
        }
        auto d = makeDesc<eagle_backend_reorder_desc>(device);
        d.flags = flags;
        d.n_planes = static_cast<std::uint32_t>(table.size());
        d.planes = reinterpret_cast<std::uint64_t>(table.data());
        d.n = n;
        d.scratch = scratch;
        d.stream = stream;
        return d;
    };

    m.def("reorder_device",
        [reorderDesc](const std::vector<std::pair<std::uintptr_t, std::uint32_t>>& planes, std::uintptr_t mask,
            std::uintptr_t perm, std::uintptr_t inv, std::uintptr_t index_map, std::uintptr_t count,
            std::uintptr_t span, std::uintptr_t fire, std::uintptr_t scratch, std::int64_t n, std::uintptr_t stream,
            std::uint32_t flags, std::int32_t device) {
            // the group first, so a backend without `filtering` names the group
            (void)EB_CUDA("filtering", eagle_backend_compact_device);
            std::vector<eagle_backend_reorder_plane> table;
            auto d = reorderDesc(planes, table, n, scratch, stream, flags, device);
            d.mask = mask;
            d.perm = perm;
            d.inv = inv;
            d.index_map = index_map;
            d.count = count;
            d.span = span;
            d.fire = fire;
            ck_cuda(EBX_CUDA(eagle_backend_reorder_device)(&d));
            return static_cast<std::int64_t>(d.scratch_bytes);
        },
        nb::arg("planes"), nb::arg("mask"), nb::arg("perm"), nb::arg("inv"), nb::arg("index_map"),
        nb::arg("count"), nb::arg("span"), nb::arg("fire"), nb::arg("scratch"), nb::arg("n"),
        nb::arg("stream") = 0, nb::arg("flags") = 0, nb::arg("device") = -1,
        "Physical reorder (the `filtering` group): enqueue the in-place permutation of "
        "every plane in `planes` ((address, element bytes) pairs; the mask among them) "
        "over [0, *span) so the kept samples come first, in order; `perm`/`inv` follow, "
        "`index_map` becomes the identity over [0, *count), `*span = *count`. With "
        "`fire` != 0 the kernels exit while *fire == 0 and the call clears it. With "
        "`scratch == 0` nothing is enqueued and the return value is the scratch size "
        "in bytes; otherwise it returns 0.");

    m.def(
        "backend_has",
        [](const std::string& symbol, const std::string& kind) {
            return eagle_seam::backend(kind).optional(symbol.c_str()) != nullptr;
        },
        nb::arg("symbol"), nb::arg("kind") = eagle_seam::kCuda,
        "Whether the loaded backend `kind` resolves the seam symbol `symbol` (a symbol bound "
        "one by one: its presence is the capability). False when the backend is not loaded.");

    m.def("compact_classes_device",
        [](std::uintptr_t mask, std::uintptr_t index_map, std::uintptr_t count, std::uintptr_t scratch,
           std::int64_t n, std::uintptr_t stream, std::uint32_t flags, std::int32_t device,
           std::uintptr_t live32, std::uintptr_t span, std::uintptr_t fire, float theta,
           std::uintptr_t class_plane, std::uint32_t classes, float class_theta, std::uintptr_t mixed32,
           std::uintptr_t stale_count, std::uintptr_t class_fire) {
            auto d = makeDesc<eagle_backend_compact_classes_desc>(device);
            d.flags = flags;
            d.mask = mask;
            d.index_map = index_map;
            d.count = count;
            d.scratch = scratch;
            d.n = n;
            d.stream = stream;
            d.live32 = live32;
            d.span = span;
            d.fire = fire;
            d.theta = theta;
            d.class_plane = class_plane;
            d.classes = classes;
            d.class_theta = class_theta;
            d.mixed32 = mixed32;
            d.stale_count = stale_count;
            d.class_fire = class_fire;
            ck_cuda(EBX_CUDA(eagle_backend_compact_classes_device)(&d));
            return static_cast<std::int64_t>(d.scratch_bytes);
        },
        nb::arg("mask"), nb::arg("index_map"), nb::arg("count"), nb::arg("scratch"), nb::arg("n"),
        nb::arg("stream"), nb::arg("flags"), nb::arg("device"), nb::arg("live32"), nb::arg("span"),
        nb::arg("fire"), nb::arg("theta"), nb::arg("class_plane"), nb::arg("classes"), nb::arg("class_theta"),
        nb::arg("mixed32"), nb::arg("stale_count") = 0, nb::arg("class_fire") = 0,
        "K-class compaction (the `filtering` group, bound per symbol): `compact_device` with the "
        "liveness trigger plus `mixed32` and `class_fire`. With `scratch == 0` nothing is enqueued "
        "and the return value is the scratch size in bytes; otherwise it returns 0.");

    m.def("reorder_classes_device",
        [reorderDesc](const std::vector<std::pair<std::uintptr_t, std::uint32_t>>& planes, std::uintptr_t mask,
            std::uintptr_t perm, std::uintptr_t inv, std::uintptr_t index_map, std::uintptr_t count,
            std::uintptr_t span, std::uintptr_t fire, std::uintptr_t scratch, std::int64_t n,
            std::uintptr_t stream, std::uint32_t flags, std::int32_t device, std::uintptr_t class_plane,
            std::uint32_t classes, std::uintptr_t offsets, std::uintptr_t class_sorts) {
            std::vector<eagle_backend_reorder_plane> table;
            auto b = reorderDesc(planes, table, n, scratch, stream, flags, device);
            auto d = makeDesc<eagle_backend_reorder_classes_desc>(device);
            d.flags = b.flags;
            d.n_planes = b.n_planes;
            d.planes = b.planes;
            d.mask = mask;
            d.perm = perm;
            d.inv = inv;
            d.index_map = index_map;
            d.count = count;
            d.span = span;
            d.fire = fire;
            d.scratch = scratch;
            d.n = n;
            d.stream = stream;
            d.class_plane = class_plane;
            d.classes = classes;
            d.offsets = offsets;
            d.class_sorts = class_sorts;
            ck_cuda(EBX_CUDA(eagle_backend_reorder_classes_device)(&d));
            return static_cast<std::int64_t>(d.scratch_bytes);
        },
        nb::arg("planes"), nb::arg("mask"), nb::arg("perm"), nb::arg("inv"), nb::arg("index_map"),
        nb::arg("count"), nb::arg("span"), nb::arg("fire"), nb::arg("scratch"), nb::arg("n"),
        nb::arg("stream"), nb::arg("flags"), nb::arg("device"), nb::arg("class_plane"), nb::arg("classes"),
        nb::arg("offsets"), nb::arg("class_sorts"),
        "K-class stable sort (the `filtering` group, bound per symbol): the in-place permutation of "
        "every plane in `planes` (the mask and the class plane among them) by (live, class) over "
        "[0, *span), or by class over [0, *count) with flags bit 1 (WITHIN_LIVE); `offsets` is the "
        "live class prefix, `class_sorts` is incremented. With `scratch == 0` nothing is enqueued "
        "and the return value is the scratch size in bytes; otherwise it returns 0.");

    m.def("reset_device",
        [reorderDesc](std::uintptr_t perm, std::uintptr_t inv, std::uintptr_t index_map, std::uintptr_t count,
            std::uintptr_t span, std::int64_t n, std::uintptr_t stream, std::int32_t device) {
            (void)EB_CUDA("filtering", eagle_backend_compact_device);
            std::vector<eagle_backend_reorder_plane> table;
            auto d = reorderDesc({}, table, n, 0, stream, 0u, device);
            d.perm = perm;
            d.inv = inv;
            d.index_map = index_map;
            d.count = count;
            d.span = span;
            ck_cuda(EBX_CUDA(eagle_backend_reset_device)(&d));
        },
        nb::arg("perm"), nb::arg("inv"), nb::arg("index_map"), nb::arg("count"), nb::arg("span"),
        nb::arg("n"), nb::arg("stream") = 0, nb::arg("device") = -1,
        "Reset to the identity (the `filtering` group, symbol `eagle_backend_reset_device`): "
        "one kernel gives `perm`, `inv` and, when `index_map` is not 0, the map the identity "
        "0..n-1 and sets `*count = *span = n`. Enqueue only, capture-legal; no scratch and "
        "no `fire` word.");

    m.def("pointer_residency",
        [](std::uintptr_t ptr, std::int32_t device) {
            (void)EB_CUDA("filtering", eagle_backend_compact_device);
            std::int32_t cls = 0;
            ck_cuda(EBX_CUDA(eagle_backend_pointer_residency)(device, ptr, &cls));
            return cls;
        },
        nb::arg("ptr"), nb::arg("device") = -1,
        "Classify a raw address as seen from `device` (-1 = current), symbol "
        "`eagle_backend_pointer_residency`: 0 host, 1 device, 2 managed, 3 mapped pinned host "
        "(device-addressable), 4 pageable (not device-addressable), 5 another device's memory. "
        "A setup-time query.");

    m.def("restore_device",
        [reorderDesc](const std::vector<std::pair<std::uintptr_t, std::uint32_t>>& planes, std::uintptr_t perm,
            std::uintptr_t inv, std::uintptr_t scratch, std::int64_t n, std::uintptr_t stream,
            std::int32_t device) {
            (void)EB_CUDA("filtering", eagle_backend_compact_device);
            std::vector<eagle_backend_reorder_plane> table;
            auto d = reorderDesc(planes, table, n, scratch, stream, 0u, device);
            d.perm = perm;
            d.inv = inv;
            ck_cuda(EBX_CUDA(eagle_backend_x_restore_device)(&d));
            return static_cast<std::int64_t>(d.scratch_bytes);
        },
        nb::arg("planes"), nb::arg("perm"), nb::arg("inv"), nb::arg("scratch"), nb::arg("n"),
        nb::arg("stream") = 0, nb::arg("device") = -1,
        "Undo every reorder since the last restore (experimental at the seam: "
        "`eagle_backend_x_restore_device`): each plane back in sample order, `perm` "
        "and `inv` the identity. Enqueue only; the scratch query as for reorder_device.");

    // -- canonical reduction (eagle/reduce/canonical.h): host tree + device seam symbol --
    m.def("reduce_canonical_host",
        [](std::uintptr_t in, std::int64_t n, std::uint32_t dtype, std::uint32_t op, std::uintptr_t out,
            std::int64_t columns, std::uintptr_t comp, bool pair, bool fixed) {
            if (n < 1 || columns < 1)
                throw std::invalid_argument("reduce_canonical_host: n and columns must be >= 1");
            if (op > EAGLE_BACKEND_REDUCE_OP_MIN || dtype > EAGLE_BACKEND_REDUCE_U8
                || (op == EAGLE_BACKEND_REDUCE_OP_ALL) != (dtype == EAGLE_BACKEND_REDUCE_U8))
                throw std::invalid_argument("reduce_canonical_host: unknown dtype/op, or U8 not paired with OP_ALL");
            const bool fsum = op == EAGLE_BACKEND_REDUCE_OP_SUM
                && (dtype == EAGLE_BACKEND_REDUCE_F32 || dtype == EAGLE_BACKEND_REDUCE_F64);
            if ((comp != 0 || pair) && !fsum)
                throw std::invalid_argument("reduce_canonical_host: comp and pair take a float32/float64 sum");
            namespace canon = eagle::reduce::canonical;
            auto columnsOf = [&](auto tag, auto opTag) {
                using T  = decltype(tag);
                using OP = decltype(opTag);
                const auto cols = eagle::idx_t(columns), rows = eagle::idx_t(n);
                auto* o = reinterpret_cast<T*>(out);
                for (eagle::idx_t j = 0; j < cols; ++j) {
                    const canon::Column<HostPtr<T>> x{ { reinterpret_cast<const T*>(in) }, cols, j };
                    if constexpr (std::is_same_v<T, double> && canon::compensated_v<T, OP>) {
                        if (fixed && !pair) {
                            const canon::Column<HostPtr<T>> c{ { reinterpret_cast<const T*>(comp) }, cols, j };
                            o[j] = (comp != 0 ? canon::partialRange<T, OP, canon::FixedPartial>(x, 0, rows, c)
                                              : canon::partialRange<T, OP, canon::FixedPartial>(x, 0, rows))
                                       .value();
                            continue;
                        }
                    }
                    canon::Partial<T, OP> p;
                    if constexpr (canon::compensated_v<T, OP>) {
                        if (comp != 0) {
                            const canon::Column<HostPtr<T>> c{ { reinterpret_cast<const T*>(comp) }, cols, j };
                            p = canon::partialRange<T, OP>(x, 0, rows, c);
                        } else {
                            p = canon::partialRange<T, OP>(x, 0, rows);
                        }
                        if (pair) {
                            o[j]        = p.h;
                            o[cols + j] = p.c;
                            continue;
                        }
                    } else {
                        p = canon::partialRange<T, OP>(x, 0, rows);
                    }
                    o[j] = p.value();
                }
            };
            auto go = [&](auto tag) {
                using T = decltype(tag);
                if (op == EAGLE_BACKEND_REDUCE_OP_SUM)
                    columnsOf(tag, aether::SumOp<T>{});
                else if (op == EAGLE_BACKEND_REDUCE_OP_MAX)
                    columnsOf(tag, aether::MaxOp<T>{});
                else
                    columnsOf(tag, canon::MinOp<T>{});
            };
            switch (dtype) {
            case EAGLE_BACKEND_REDUCE_F32: go(float{}); break;
            case EAGLE_BACKEND_REDUCE_F64: go(double{}); break;
            case EAGLE_BACKEND_REDUCE_I32: go(std::int32_t{}); break;
            case EAGLE_BACKEND_REDUCE_I64: go(std::int64_t{}); break;
            default: columnsOf(std::uint8_t{}, aether::LogicalAndOp{});
            }
        },
        nb::arg("in"), nb::arg("n"), nb::arg("dtype"), nb::arg("op"), nb::arg("out"), nb::arg("columns") = 1,
        nb::arg("comp") = 0, nb::arg("pair") = false, nb::arg("fixed") = false,
        "The canonical fixed-order reduction (leaves of 256 slots by 16 strided samples, an in-leaf "
        "tree, then pairwise levels) of each column of the row-major (n, columns) host plane at "
        "`in` into out[column]. dtype: 0 f32, 1 f64, 2 i32, 3 i64, 4 u8 (OP_ALL only); op: 0 sum, "
        "1 max, 2 all, 3 min. Float sums: `comp` is the companion plane (each term is in + comp) and "
        "`pair` writes hi[columns] then comp[columns] unrounded. `fixed`: a float64 sum without "
        "`pair` uses the fixed-point leaf (the device's arithmetic where `reduce_fixed_leaf` holds). "
        "The host runs the ordered policy for every policy; bitwise independent of the OpenMP "
        "thread count.");
    m.def("reduce_fixed_leaf", &eagle::reduce::canonical::fixedLeaf, nb::arg("fp32_per_fp64"),
        "True when a device with this FP32:FP64 throughput ratio reduces float64 sums with the "
        "fixed-point leaf.");

    m.def("reduce_canonical_device",
        [](std::uintptr_t in, std::int64_t n, std::uint32_t dtype, std::uint32_t op, std::uintptr_t out,
            std::uintptr_t work_a, std::uintptr_t work_b, std::uintptr_t stream, std::int32_t device,
            std::uint32_t policy, std::int64_t columns, std::uintptr_t comp, bool pair) {
            auto d = makeDesc<eagle_backend_reduce_desc>(device);
            d.dtype = dtype;
            d.op = op;
            d.in = in;
            d.out = out;
            d.work_a = work_a;
            d.work_b = work_b;
            d.n = n;
            d.stream = stream;
            d.policy = policy;
            d.flags = pair ? EAGLE_BACKEND_REDUCE_PAIR_OUT : 0u;
            d.columns = columns;
            d.comp_in = comp;
            ck_cuda(EBX_CUDA(eagle_backend_x_reduce_canonical)(&d));
            return static_cast<std::int64_t>(d.work_elems);
        },
        nb::arg("in"), nb::arg("n"), nb::arg("dtype"), nb::arg("op"), nb::arg("out"), nb::arg("work_a"),
        nb::arg("work_b"), nb::arg("stream") = 0, nb::arg("device") = -1,
        nb::arg("policy") = EAGLE_BACKEND_REDUCE_ORDERED, nb::arg("columns") = 1, nb::arg("comp") = 0,
        nb::arg("pair") = false,
        "The same reduction on the device (experimental at the seam: "
        "`eagle_backend_x_reduce_canonical`), enqueued on `stream` and capturable. With `work_a == 0` "
        "nothing is enqueued and the return value is the element count EACH of the two work buffers "
        "must hold; otherwise it returns 0. policy: 0 compensated, 1 ordered, 2 auto (float sums; "
        "the rest are exact). Under ordered the result equals `reduce_canonical_host` bit for bit.");

    // How run_device binds each param, for a backend that binds by kind (param_kinds).
    m.attr("PARAM_BUFFER") = EAGLE_BACKEND_PARAM_BUFFER;
    m.attr("PARAM_BYTES") = EAGLE_BACKEND_PARAM_BYTES;
    m.def("run_device",
        [](std::uintptr_t function, const std::vector<std::uintptr_t>& params,
           const Partition& part, std::uintptr_t stream, unsigned block, int device, const std::string& backend,
           const std::vector<std::uint64_t>& paramSizes, const std::vector<std::uint32_t>& paramKinds) {
            std::vector<std::uint64_t> p(params.begin(), params.end());
            if ((!paramSizes.empty() && paramSizes.size() != p.size()) || (!paramKinds.empty() && paramKinds.size() != p.size()))
                throw std::invalid_argument("run_device: param_sizes and param_kinds, when given, have one entry per param");
            auto d = makeDesc<eagle_backend_launch_desc>(device);
            d.block = block;
            d.function = function;
            d.params = p.data();
            d.param_sizes = paramSizes.empty() ? nullptr : paramSizes.data();
            d.param_kinds = paramKinds.empty() ? nullptr : paramKinds.data();
            d.nparams = static_cast<std::int64_t>(p.size());
            d.base = part.base;
            d.count = part.count;
            d.n_samples = part.nSamples;
            d.stream = stream;
            std::int32_t launched = 0;
            ck_on(backend, EB_ON(backend, "exec", eagle_backend_run_device)(&d, &launched));
            return static_cast<int>(launched);
        },
        nb::arg("function"), nb::arg("params"), nb::arg("partition"),
        nb::arg("stream") = 0, nb::arg("block") = 256, nb::arg("device") = -1, nb::kw_only(), nb::arg("backend"),
        nb::arg("param_sizes") = std::vector<std::uint64_t> {}, nb::arg("param_kinds") = std::vector<std::uint32_t> {},
        "ONE launch of `backend` over one partition, with the int64 triple appended "
        "after the role args and the grid derived from the partition's `count`. "
        "`function` is a function handle of `backend` and `params` a list of "
        "pointers, both as integers. `device` -1 is the stream's device, else the current one; "
        "a stream of another device is refused by name. `param_sizes` and `param_kinds` "
        "(PARAM_BUFFER, PARAM_BYTES), when given, have one entry per param, for a backend that "
        "binds each argument by kind. Returns 1, or 0 for an empty partition.");

    m.def("time_launch",
        [](std::uintptr_t entry, const std::vector<std::uintptr_t>& params, const Partition& part,
           int reps, bool device, std::uintptr_t stream, unsigned block, int ordinal) {
            if (!device) {
                const std::vector<void*> p = asParams(params);
                return eagle::exec::timeHostLaunch(reinterpret_cast<eagle::exec::HostEntryV2>(entry),
                                                   p.data(), part, reps);
            }
            if (reps < 1) throw std::invalid_argument("time_launch: reps must be at least 1");
            std::vector<std::uint64_t> p(params.begin(), params.end());
            auto d = makeDesc<eagle_backend_launch_desc>(ordinal);
            d.block = block;
            d.function = entry;
            d.params = p.data();
            d.nparams = static_cast<std::int64_t>(p.size());
            d.base = part.base;
            d.count = part.count;
            d.n_samples = part.nSamples;
            d.stream = stream;
            std::vector<double> seconds(static_cast<std::size_t>(reps));
            ck_cuda(EBX_CUDA(eagle_backend_x_time_launch)(&d, reps, seconds.data()));
            return seconds;
        },
        nb::arg("entry"), nb::arg("params"), nb::arg("partition"), nb::arg("reps"),
        nb::arg("device") = false, nb::arg("stream") = 0, nb::arg("block") = 256, nb::arg("ordinal") = -1,
        "Seconds of each of `reps` launches of one entry over one partition, every repetition "
        "kept: the host team run timed with steady_clock, or (device=True; `entry` a CUfunction) "
        "a CUDA event pair around each launch on `stream` (experimental at the seam: "
        "`eagle_backend_x_time_launch`; one stream sync after the last). For calibration.");

    m.def("reorder_classes_host",
        [](const std::vector<std::pair<std::uintptr_t, std::uint32_t>>& planes, std::uintptr_t mask,
           std::uintptr_t perm, std::uintptr_t inv, std::uintptr_t index_map, std::uintptr_t count,
           std::uintptr_t span, std::uintptr_t fire, std::int64_t n, std::uint32_t flags,
           std::uintptr_t class_plane, std::uint32_t classes, std::uintptr_t offsets,
           std::uintptr_t class_sorts) {
            std::vector<eagle::filtering::ReorderPlane> table;
            table.reserve(planes.size());
            for (const auto& [address, bytes] : planes)
                table.push_back({ reinterpret_cast<void*>(address), bytes });
            eagle::filtering::reorderClassesHost(table.data(), static_cast<std::uint32_t>(table.size()),
                reinterpret_cast<const std::uint8_t*>(mask), flags, classes,
                reinterpret_cast<const std::uint8_t*>(class_plane), reinterpret_cast<std::int32_t*>(perm),
                reinterpret_cast<std::int32_t*>(inv), reinterpret_cast<std::int32_t*>(index_map),
                reinterpret_cast<std::uint32_t*>(count), reinterpret_cast<std::uint32_t*>(span),
                reinterpret_cast<std::uint32_t*>(fire), reinterpret_cast<std::uint32_t*>(offsets),
                reinterpret_cast<std::uint32_t*>(class_sorts), n);
        },
        nb::arg("planes"), nb::arg("mask"), nb::arg("perm"), nb::arg("inv"), nb::arg("index_map"),
        nb::arg("count"), nb::arg("span"), nb::arg("fire"), nb::arg("n"), nb::arg("flags"),
        nb::arg("class_plane"), nb::arg("classes"), nb::arg("offsets"), nb::arg("class_sorts"),
        "The host face of reorder_classes_device: the same stable counting sort by (live, class), "
        "in place, now; the planes are (address, element bytes) pairs of host memory.");

    m.def("device_grid", &eagle::exec::launch_grid,
        nb::arg("count"), nb::arg("block"),
        "The grid eagle derives from a partition's `count` (never nSamples).");

    m.def("run_host",
        [](std::uintptr_t entry, const std::vector<std::uintptr_t>& params,
           const Partition& part, std::size_t bytes_per_sample) {
            const std::vector<void*> p = asParams(params);
            return HostTeam::run(
                reinterpret_cast<eagle::exec::HostEntryV2>(entry), p.data(), part,
                bytes_per_sample);
        },
        nb::arg("entry"), nb::arg("params"), nb::arg("partition"),
        nb::arg("bytes_per_sample") = 0,
        "Run a v2 host entry over one partition as an OpenMP team of contiguous "
        "tiles, each tile carrying its OWN triple. "
        "Returns the number of tiles run.");

    m.def("run_host_serial",
        [](std::uintptr_t entry, const std::vector<std::uintptr_t>& params,
           const Partition& part) {
            const std::vector<void*> p = asParams(params);
            HostTeam::run_serial(
                reinterpret_cast<eagle::exec::HostEntryV2>(entry), p.data(), part);
        },
        nb::arg("entry"), nb::arg("params"), nb::arg("partition"),
        "One call, one triple -- the SERIAL arm, and the correctness oracle the "
        "band rows are judged against (fork F-c).");

    m.def("host_threads", [] { return eagle::exec::host_max_threads(); },
        "The most threads a host launch uses right now: the process-wide setting, else this "
        "thread's team, else OMP_NUM_THREADS, else the physical cores this process may run on "
        "(capped by the cgroup CPU quota).");
    m.def("set_host_threads",
        [](int threads) {
            if (threads < 0)
                throw std::invalid_argument("set_host_threads: threads must be >= 0 (0 = the default)");
            eagle::exec::host_threads_setting().store(threads, std::memory_order_relaxed);
        },
        nb::arg("threads"),
        "Cap the threads of every host launch of this process (all Python threads); 0 restores the "
        "default.");
    m.def("set_thread_host_team",
        [](int threads) {
            const int before = eagle::exec::detail::host_thread_team();
            eagle::exec::detail::host_thread_team() = std::max(threads, 0);
            return before;
        },
        nb::arg("threads"),
        "Set the CALLING thread's host team (0 = unset); returns the previous value. The "
        "process-wide setting still wins.");
    m.def("physical_cores", &eagle::exec::detail::physical_cores,
        "The physical cores among the CPUs this process may run on (sibling lists of the "
        "affinity mask; the logical count where those are unreadable).");
    m.def("omp_threads",
        [] {
            PyErr_WarnEx(PyExc_DeprecationWarning,
                         "eagle._core.omp_threads is deprecated: eagle's host launches no longer use "
                         "OpenMP threads; see eagle.exec.host_threads", 1);
#ifdef _OPENMP
            return omp_get_max_threads();
#else
            return 1;
#endif
        },
        "Deprecated: omp_get_max_threads() of the OpenMP runtime this extension links.");
    m.def("omp_set_threads",
        [](int threads) {
            PyErr_WarnEx(PyExc_DeprecationWarning,
                         "eagle._core.omp_set_threads is deprecated: eagle's host launches no longer use "
                         "OpenMP threads; see eagle.exec.set_host_threads", 1);
#ifdef _OPENMP
            omp_set_num_threads(threads);
#else
            (void)threads;
#endif
        },
        nb::arg("threads"),
        "Deprecated: omp_set_num_threads() on the OpenMP runtime this extension links.");

    m.attr("BRANCH_TASKS_MAX_SAMPLES") = eagle::exec::BRANCH_TASKS_MAX_SAMPLES;

    m.def("resolve_host_schedule",
        [](std::int64_t n, std::int64_t branches, std::int64_t threads, bool native_only) {
            return eagle::exec::resolve(n, branches, threads, native_only) ==
                           eagle::exec::Schedule::BranchTasks
                       ? "branch_tasks" : "work_share";
        },
        nb::arg("n"), nb::arg("branches"), nb::arg("threads"), nb::arg("native_only"),
        "How the host runs a stage: 'branch_tasks' iff it has >= 2 independent "
        "branches, a team of >= 2 threads, n <= BRANCH_TASKS_MAX_SAMPLES and only "
        "native nodes; else 'work_share'. Pure.");

    // -- the splitting rule (eagle/policy/Dispatch.h) ------------------------------
    {
        namespace pol = eagle::policy;
        using BranchRow = std::vector<double>;   // 6 counts, then optionally the 4 chain lengths

        // Only the derived fields the rule reads cross the boundary.
        auto propsOf = [](const nb::dict& d) {
            eagle::DeviceProps p;
            p.peak_flops_sp = nb::cast<double>(d["peak_flops_sp"]);
            p.peak_bytes_per_s = nb::cast<double>(d["peak_bytes_per_s"]);
            p.fp64_ratio = nb::cast<double>(d["fp64_ratio"]);
            return p;
        };
        auto targetOf = [](const std::string& name) {
            if (name == "host") return pol::Target::Host;
            if (name == "device") return pol::Target::Device;
            throw std::invalid_argument("target must be 'host' or 'device', got '" + name + "'");
        };
        // `vectorised`: one flag per branch, or none (every branch takes the fused loop's).
        auto costOf = [](const std::vector<BranchRow>& rows, int regsPerThread, bool fusedVectorised,
                         const std::vector<bool>& vectorised) {
            if (rows.size() < 2 || rows.size() > static_cast<std::size_t>(pol::MAX_BRANCHES))
                throw std::invalid_argument("a dispatch group has 2 to 16 branches, got " +
                                            std::to_string(rows.size()));
            pol::CostVector c;
            c.regsPerThread = regsPerThread;
            c.fusedVectorised = fusedVectorised;
            if (!vectorised.empty() && vectorised.size() != rows.size())
                throw std::invalid_argument("branch_vectorised needs one flag per branch (" +
                                            std::to_string(rows.size()) + "), got " +
                                            std::to_string(vectorised.size()));
            for (const auto& row : rows) {
                if (row.size() != 6 && row.size() != 10 && row.size() != 11)
                    throw std::invalid_argument("a branch row has 6 counts, optionally followed by 4 chain lengths and a store count, got " +
                                                std::to_string(row.size()) + " values");
                pol::BranchCost b{ row[0], row[1], row[2], row[3], row[4], row[5] };
                if (row.size() >= 10) {
                    b.chain32 = row[6]; b.chain64 = row[7]; b.chainSpecial32 = row[8]; b.chainSpecial64 = row[9];
                }
                if (row.size() == 11) b.stores = row[10];
                b.vectorised = vectorised.empty() ? fusedVectorised : static_cast<bool>(vectorised[c.count]);
                c.branch[c.count++] = b;
            }
            return c;
        };
        auto mixOf = [](const std::vector<std::int64_t>& counts, std::int64_t fusedSteps,
                        std::int64_t remainingSteps, double mixed32) {
            pol::Mix mix;
            for (std::size_t j = 0; j < counts.size() && j < pol::MAX_BRANCHES; ++j)
                mix.counts[j] = counts[j];
            mix.fusedSteps = fusedSteps;
            mix.remainingSteps = remainingSteps;
            mix.mixed32 = mixed32;
            return mix;
        };

        // Default weights for the target, with any named field replaced (a fitted profile).
        auto weightsOf = [targetOf](const std::string& target, const nb::object& overrides) {
            pol::Weights w = pol::defaultWeights(targetOf(target));
            if (overrides.is_none()) return w;
            const nb::dict d = nb::cast<nb::dict>(overrides);
            const std::pair<const char*, double pol::Weights::*> fields[] = {
                { "arith32", &pol::Weights::arith32 },       { "special32", &pol::Weights::special32 },
                { "special64", &pol::Weights::special64 },   { "elem_bytes", &pol::Weights::elemBytes },
                { "launch_seconds", &pol::Weights::launchSeconds },
                { "split_seconds", &pol::Weights::splitSeconds },
                { "sort_seconds", &pol::Weights::sortSeconds }, { "lane_rate", &pol::Weights::laneRate },
                { "memory_rate", &pol::Weights::memoryRate },   { "cache_bytes", &pol::Weights::cacheBytes },
                { "cache_ratio", &pol::Weights::cacheRatio },
                { "chain_seconds", &pol::Weights::chainSeconds }, { "vector_width", &pol::Weights::vectorWidth } };
            for (auto item : d) {
                const std::string key = nb::cast<std::string>(item.first);
                bool known = false;
                for (const auto& [name, field] : fields)
                    if (key == name) { w.*field = nb::cast<double>(item.second); known = true; }
                if (!known) throw std::invalid_argument("unknown cost-model weight '" + key + "'");
            }
            return w;
        };

        m.attr("DISPATCH_ENTER_GAIN") = pol::ENTER_GAIN;
        m.attr("DISPATCH_LEAVE_GAIN") = pol::LEAVE_GAIN;
        m.attr("DISPATCH_EVERY") = pol::DECISION_EVERY;

        m.def("cpu_device_props",
            [] {
                const eagle::DeviceProps p = eagle::cpu::deviceProps();
                nb::dict d;
                d["peak_flops_sp"] = p.peak_flops_sp;
                d["peak_bytes_per_s"] = p.peak_bytes_per_s;
                d["fp64_ratio"] = p.fp64_ratio;
                return d;
            },
            "The host's documented device properties, in the dict form the splitting rule reads.");

        m.def("default_dispatch_weights",
            [=](const std::string& target) {
                const pol::Weights w = pol::defaultWeights(targetOf(target));
                nb::dict d;
                d["arith32"] = w.arith32; d["special32"] = w.special32; d["special64"] = w.special64;
                d["elem_bytes"] = w.elemBytes; d["launch_seconds"] = w.launchSeconds;
                d["split_seconds"] = w.splitSeconds; d["sort_seconds"] = w.sortSeconds;
                d["lane_rate"] = w.laneRate; d["memory_rate"] = w.memoryRate;
                d["cache_bytes"] = w.cacheBytes; d["cache_ratio"] = w.cacheRatio;
                d["chain_seconds"] = w.chainSeconds; d["vector_width"] = w.vectorWidth;
                return d;
            },
            nb::arg("target"), "The default cost-model weights of 'host' or 'device', by name. Pure.");

        m.def("dispatch_seconds",
            [=](const std::vector<BranchRow>& branches, const std::vector<std::int64_t>& counts,
                const nb::dict& props, const std::string& target, std::int64_t fused_steps,
                int regs_per_thread, bool fused_vectorised, std::int64_t remaining_steps,
                double mixed32, const nb::object& weights,
                const std::vector<bool>& branch_vectorised) {
                const pol::PathSeconds t = pol::predictedSeconds(
                    costOf(branches, regs_per_thread, fused_vectorised, branch_vectorised),
                    mixOf(counts, fused_steps, remaining_steps, mixed32), propsOf(props),
                    weightsOf(target, weights));
                // A Python tuple, not std::pair<double, double>: returning that pair by value
                // makes GCC on aarch64 note that its passing convention changed in GCC 10.1.
                return nb::make_tuple(t.fused, t.split);
            },
            nb::arg("branches"), nb::arg("counts"), nb::arg("props"), nb::arg("target"),
            nb::arg("fused_steps") = 1, nb::arg("regs_per_thread") = 0, nb::arg("fused_vectorised") = false,
            nb::arg("remaining_steps") = pol::DECISION_EVERY, nb::arg("mixed32") = -1.0,
            nb::arg("weights") = nb::none(), nb::arg("branch_vectorised") = std::vector<bool>{},
            "(fused, split) predicted seconds per step for this branch mix. branches: per branch "
            "(arith32, arith64, special32, special64, loads, gathers), optionally followed by the four chain "
            "lengths (chain32, chain64, chainSpecial32, chainSpecial64) and then the plane elements written (stores; omitted: every plane read is also written); branch_vectorised: one flag per "
            "branch (default: every branch takes fused_vectorised); counts: samples that took each "
            "branch; target: 'host' or 'device'; regs_per_thread: the kernel's registers (0: unknown); "
            "remaining_steps: steps a class sort is paid over; mixed32: measured share of 32-lane "
            "groups holding two or more branches (negative: unmeasured); weights: a dict replacing "
            "named default weights (a fitted profile). Pure.");

        m.def("dispatch_gain",
            [=](const std::vector<BranchRow>& branches, const std::vector<std::int64_t>& counts,
                const nb::dict& props, const std::string& target, std::int64_t fused_steps,
                int regs_per_thread, bool fused_vectorised, std::int64_t remaining_steps,
                double mixed32, const nb::object& weights,
                const std::vector<bool>& branch_vectorised) {
                return pol::predictedGain(costOf(branches, regs_per_thread, fused_vectorised, branch_vectorised),
                                          mixOf(counts, fused_steps, remaining_steps, mixed32),
                                          propsOf(props), weightsOf(target, weights));
            },
            nb::arg("branches"), nb::arg("counts"), nb::arg("props"), nb::arg("target"),
            nb::arg("fused_steps") = 1, nb::arg("regs_per_thread") = 0, nb::arg("fused_vectorised") = false,
            nb::arg("remaining_steps") = pol::DECISION_EVERY, nb::arg("mixed32") = -1.0,
            nb::arg("weights") = nb::none(), nb::arg("branch_vectorised") = std::vector<bool>{},
            "Predicted time of the fused switch kernel over the split one for this branch mix "
            "(above 1 the split wins); arguments as dispatch_seconds. Pure.");

        m.def("resolve_dispatch_policy",
            [=](const std::vector<BranchRow>& branches, const std::vector<std::int64_t>& counts,
                const nb::dict& props, const std::string& target, const std::string& current,
                std::int64_t fused_steps, int regs_per_thread, bool fused_vectorised,
                std::int64_t remaining_steps, double mixed32, const nb::object& weights,
                const std::vector<bool>& branch_vectorised) {
                if (current != "switch" && current != "segmented")
                    throw std::invalid_argument("current must be 'switch' or 'segmented', got '" + current + "'");
                pol::HysteresisState state;
                state.current = current == "segmented" ? pol::Policy::Segmented : pol::Policy::Switch;
                return pol::resolve(costOf(branches, regs_per_thread, fused_vectorised, branch_vectorised),
                                    mixOf(counts, fused_steps, remaining_steps, mixed32), propsOf(props),
                                    weightsOf(target, weights), state) == pol::Policy::Segmented
                           ? "segmented" : "switch";
            },
            nb::arg("branches"), nb::arg("counts"), nb::arg("props"), nb::arg("target"),
            nb::arg("current") = "switch", nb::arg("fused_steps") = 1, nb::arg("regs_per_thread") = 0, nb::arg("fused_vectorised") = false,
            nb::arg("remaining_steps") = pol::DECISION_EVERY, nb::arg("mixed32") = -1.0,
            nb::arg("weights") = nb::none(), nb::arg("branch_vectorised") = std::vector<bool>{},
            "'segmented' once the predicted gain reaches DISPATCH_ENTER_GAIN, 'switch' once it falls "
            "under DISPATCH_LEAVE_GAIN, else `current`; an empty mix keeps `current`. Pure.");

        m.def("dispatch_decide",
            [](double gain, const std::string& current) {
                if (current != "switch" && current != "segmented")
                    throw std::invalid_argument("current must be 'switch' or 'segmented', got '" + current + "'");
                return pol::decide(gain, current == "segmented" ? pol::Policy::Segmented
                                                                : pol::Policy::Switch) == pol::Policy::Segmented
                           ? "segmented" : "switch";
            },
            nb::arg("gain"), nb::arg("current"),
            "The band alone: 'segmented' at gain >= DISPATCH_ENTER_GAIN, 'switch' under DISPATCH_LEAVE_GAIN, "
            "else `current`. Pure.");

        m.def("dispatch_due",
            [](std::int64_t since, std::int64_t steps) {
                pol::HysteresisState state;
                state.sinceDecision = static_cast<int>(since);
                const bool look = pol::due(state, static_cast<int>(steps));
                return std::make_pair(look, static_cast<std::int64_t>(state.sinceDecision));
            },
            nb::arg("since"), nb::arg("steps") = 1,
            "(look, since): count `steps` more steps after `since`; look is True every DISPATCH_EVERY steps.");
    }

    // -- residency and the bounded recompile (eagle/policy/Residency.h) ------------
    {
        namespace pol = eagle::policy;
        m.attr("REGISTER_UNIT") = pol::REGISTER_UNIT;

        m.def("resident_warps",
            [](int major, int minor, int regs_per_sm, int max_threads_per_sm, int regs) {
                return pol::residentWarps({ major, minor, regs_per_sm, max_threads_per_sm }, regs);
            },
            nb::arg("major"), nb::arg("minor"), nb::arg("regs_per_sm"),
            nb::arg("max_threads_per_sm"), nb::arg("regs"),
            "Warps one SM holds at `regs` registers per thread: registers are granted per warp in "
            "units of 256, shared equally by the SM's sub-partitions (4; 2 on cc 6.0). A zero "
            "max_threads_per_sm leaves the register file as the only limit. 0 when unknown. Pure.");

        m.def("resident_blocks",
            [](int major, int minor, int regs_per_sm, int max_threads_per_sm, int regs, int block) {
                return pol::residentBlocks({ major, minor, regs_per_sm, max_threads_per_sm }, regs, block);
            },
            nb::arg("major"), nb::arg("minor"), nb::arg("regs_per_sm"),
            nb::arg("max_threads_per_sm"), nb::arg("regs"), nb::arg("block"),
            "Blocks of `block` threads one SM holds at `regs` registers per thread (0: none fits, so "
            "a launch of that block size is refused). Pure.");

        m.def("register_edge",
            [](int major, int minor, int regs_per_sm, int max_threads_per_sm, int regs) {
                return pol::registerEdge({ major, minor, regs_per_sm, max_threads_per_sm }, regs);
            },
            nb::arg("major"), nb::arg("minor"), nb::arg("regs_per_sm"),
            nb::arg("max_threads_per_sm"), nb::arg("regs"),
            "The register count `regs` could drop to for a larger residency when it is at most "
            "REGISTER_UNIT registers away (41..48 -> 40, 169..176 -> 168), else 0. Pure.");

        m.def("keep_bounded",
            [](int free_regs, int free_local, long long free_text, int bounded_regs, int bounded_local,
               long long bounded_text, int edge, double free_ms, double bounded_ms) {
                return pol::keepBounded({ free_regs, free_local, free_text },
                                        { bounded_regs, bounded_local, bounded_text }, edge, free_ms, bounded_ms);
            },
            nb::arg("free_regs"), nb::arg("free_local_bytes"), nb::arg("free_text_bytes"),
            nb::arg("bounded_regs"), nb::arg("bounded_local_bytes"), nb::arg("bounded_text_bytes"),
            nb::arg("edge"), nb::arg("free_ms") = 0.0, nb::arg("bounded_ms") = 0.0,
            "True when a kernel recompiled under a register bound of `edge` spills no more than the "
            "unbounded one (local size unchanged), fits the bound, grew its code by at most "
            "BOUND_TEXT_GROWTH_PERCENT (a text size of 0 is not judged) and, when both launches were "
            "timed (ms above 0), is not slower. Pure.");

        m.def("bound_demanded",
            [](int demand_threads, int resident_unbounded) {
                return pol::boundDemanded(demand_threads, resident_unbounded);
            },
            nb::arg("demand_threads"), nb::arg("resident_unbounded"),
            "True when a launch asking for `demand_threads` per SM would not fit at the unbounded "
            "residency, so a register bound is worth trying. Pure.");

        m.attr("BOUND_TEXT_GROWTH_PERCENT") = pol::BOUND_TEXT_GROWTH_PERCENT;
        m.attr("PERSIST_FIRST_FILL") = pol::PERSIST_FIRST_FILL;
        m.attr("ENTRY_PERSIST_BELOW") = pol::ENTRY_PERSIST_BELOW;
        m.attr("ENTRY_FUSED_ABOVE") = pol::ENTRY_FUSED_ABOVE;

        // -- launch sizing and cadence (eagle/policy/Launch.h) ---------------------
        m.def("persist_demand",
            [](int major, int minor, int fp64_ratio, bool fp64) {
                return pol::persistDemand({ { major, minor, 0, 0 }, 0, fp64_ratio, 0 }, fp64);
            },
            nb::arg("major"), nb::arg("minor"), nb::arg("fp64_ratio"), nb::arg("fp64") = true,
            "Threads per SM a persistent launch asks for before the batch size and the registers cut it: "
            "the count at which a step's dependent chain keeps the issue pipe busy (5 warps per "
            "partition on a full-rate FP64 part, 2 on a 1:32 or 1:64 one) plus one warp per partition "
            "for a chunk head's fetch. Pure.");

        m.def("persist_threads_per_sm",
            [](int major, int minor, int regs_per_sm, int max_threads_per_sm, int sms, int fp64_ratio,
               bool fp64, int regs, long long n, double fill, int chunk, double ops) {
                return pol::persistThreads(
                    { { major, minor, regs_per_sm, max_threads_per_sm }, sms, fp64_ratio, 0 }, fp64, regs, n, fill,
                    chunk, ops);
            },
            nb::arg("major"), nb::arg("minor"), nb::arg("regs_per_sm"), nb::arg("max_threads_per_sm"),
            nb::arg("sms"), nb::arg("fp64_ratio"), nb::arg("fp64"), nb::arg("regs"), nb::arg("n"),
            nb::arg("fill"), nb::arg("chunk") = 0, nb::arg("ops") = 0.0,
            "Threads per SM of a persistent launch of `n` samples at `regs` registers and step fill "
            "`fill`: the saturation count (plus one warp per partition for a chunk head's fetch "
            "latency, up to three, when `chunk` and `ops` are known) held between two warps per partition and "
            "min(residency ceiling, n * fill / (2 * SMs)). 0 when the SM count is unknown. Pure.");

        m.def("persist_chunk",
            [](int major, int minor, int sms, int fp64_ratio, bool fp64, double ops, double mean_steps) {
                return pol::persistChunk({ { major, minor, 0, 0 }, sms, fp64_ratio, 0 }, fp64, ops, mean_steps);
            },
            nb::arg("major"), nb::arg("minor"), nb::arg("sms"), nb::arg("fp64_ratio"), nb::arg("fp64"),
            nb::arg("ops"), nb::arg("mean_steps"),
            "Steps one work-stealing chunk runs for samples taking `mean_steps` on average with `ops` "
            "floating-point operations a step: the power of two nearest sqrt(8 * mean_steps * sms * "
            "claim cycles / (ops * issue cycles)), held to [2, 32], where a claim holds the chip 12 cycles "
            "on a Pascal part and 1 on a later one; 32 when `ops` or `sms` is unknown (0). Pure.");

        m.def("band_k",
            [](double rate, long long newly, long long live, long long k, long long k_max, long long k_min) {
                return pol::bandK(rate, newly, live, k, k_max, k_min);
            },
            nb::arg("rate"), nb::arg("newly"), nb::arg("live"), nb::arg("k"), nb::arg("k_max"),
            nb::arg("k_min"),
            "Steps to the next compaction: the power of two nearest sqrt(2R / h) held to [k_min, k_max], "
            "with R = `rate` (a compaction's cost in full-live steps) and h = newly / (live * k). The "
            "host twin of the device policy kernel. Pure.");

        m.def("band_rate",
            [](int major, int minor, int sms, int fp64_ratio, int clock_khz, bool fp64, long long live,
               double step_ops, int mem_clock_khz, int bus_width_bits, double bytes_per_sample) {
                return pol::bandRate({ { major, minor, 0, 0 }, sms, fp64_ratio, clock_khz, mem_clock_khz,
                                       bus_width_bits },
                                     fp64, live, step_ops, bytes_per_sample);
            },
            nb::arg("major"), nb::arg("minor"), nb::arg("sms"), nb::arg("fp64_ratio"), nb::arg("clock_khz"),
            nb::arg("fp64"), nb::arg("live"), nb::arg("step_ops"), nb::arg("mem_clock_khz") = 0,
            nb::arg("bus_width_bits") = 0, nb::arg("bytes_per_sample") = 0.0,
            "R from the cost model: one compaction of `live` samples (its fixed cost, its per-sample "
            "cost and the graph gap) over the arithmetic of one step of a full-live launch of "
            "`step_ops` issue slots per sample. When the memory clock, bus width and `bytes_per_sample` "
            "are given and the step is bound by memory, only the share of the arithmetic dead lanes "
            "expose is counted. 0 when the clock or SM count is unknown. Pure.");
        m.def("entry_ratio",
            [](int major, int minor, int sms, int fp64_ratio, int clock_khz, bool fp64, long long resident_threads,
               long long n, long long steps, double fill, double ops) {
                return pol::persistOverFused({ { major, minor, 0, 0 }, sms, fp64_ratio, clock_khz }, fp64,
                                             resident_threads, n, steps, fill, ops);
            },
            nb::arg("major"), nb::arg("minor"), nb::arg("sms"), nb::arg("fp64_ratio"), nb::arg("clock_khz"),
            nb::arg("fp64"), nb::arg("resident_threads"), nb::arg("n"), nb::arg("steps"), nb::arg("fill"),
            nb::arg("ops"),
            "Predicted wall of the persistent entry over the fused entry for `n` samples whose longest ran "
            "`steps` steps and whose steps fill a fraction `fill` of that, each step `ops` operations, on a "
            "device that holds `resident_threads` threads at the fused entry's registers. Below "
            "ENTRY_PERSIST_BELOW the persistent entry wins, above ENTRY_FUSED_ABOVE the fused one. "
            "0 when the clock, SM count or any argument is unknown. Pure.");

    }

    m.def("run_host_branches",
        [](const std::vector<std::vector<std::tuple<std::uintptr_t,
               std::vector<std::uintptr_t>, std::vector<Partition>>>>& stage) {
            std::vector<eagle::exec::HostBranch> branches;
            for (const auto& branch : stage) {
                auto& out = branches.emplace_back();
                for (const auto& [entry, params, parts] : branch)
                    out.push_back({ reinterpret_cast<eagle::exec::HostEntryV2>(entry),
                                    asParams(params), parts });
            }
            nb::gil_scoped_release release;
            eagle::exec::runHostBranches(branches);
        },
        nb::arg("stage"),
        "Run one stage's independent branches at once, one per thread, with the GIL "
        "released. `stage` is a list of branches; a branch is a list of "
        "(entry, params, partitions) host nodes run in order on one thread.");

    m.def("run_host_stage",
        [](const std::vector<std::vector<std::tuple<std::uintptr_t,
               std::vector<std::uintptr_t>, std::vector<Partition>>>>& stage) {
            std::vector<eagle::exec::HostBranch> branches;
            for (const auto& branch : stage) {
                auto& out = branches.emplace_back();
                for (const auto& [entry, params, parts] : branch)
                    out.push_back({ reinterpret_cast<eagle::exec::HostEntryV2>(entry),
                                    asParams(params), parts });
            }
            nb::gil_scoped_release release;
            eagle::exec::runHostStage(branches);
        },
        nb::arg("stage"),
        "Run one stage's nodes in order, each over the whole host team, as ONE launch of "
        "eagle's host pool (the GIL released). Same shape as run_host_branches; same values "
        "as a run_host per node.");

    nb::class_<eagle::exec::detail::HostStage>(m, "HostStage")
        .def("__init__",
            [](eagle::exec::detail::HostStage* self,
               const std::vector<std::vector<std::tuple<std::uintptr_t,
                   std::vector<std::uintptr_t>, std::vector<Partition>>>>& stage, bool tasks) {
                std::vector<eagle::exec::HostBranch> branches;
                for (const auto& branch : stage) {
                    auto& out = branches.emplace_back();
                    for (const auto& [entry, params, parts] : branch)
                        out.push_back({ reinterpret_cast<eagle::exec::HostEntryV2>(entry),
                                        asParams(params), parts });
                }
                new (self) eagle::exec::detail::HostStage(std::move(branches), tasks);
            },
            nb::arg("stage"), nb::arg("tasks"))
        .def("run", [](eagle::exec::detail::HostStage& self) {
                nb::gil_scoped_release release;
                self.run();
            },
            "Run the stage (the GIL released). Launch 1 runs in place and is timed; later "
            "launches use one thread per 40 us of that time, within the host budget.")
        .def_prop_ro("lanes", &eagle::exec::detail::HostStage::lanes,
            "The threads the next launch uses; 1 = in place (also before launch 1).");

    nb::class_<eagle::exec::detail::HostSequence>(m, "HostSequence")
        .def("__init__",
            [](eagle::exec::detail::HostSequence* self, eagle::util::BusyGuard& guard,
               const std::vector<eagle::exec::detail::HostStage*>& stages) {
                new (self) eagle::exec::detail::HostSequence(&guard, stages);
            },
            nb::arg("guard"), nb::arg("stages"), nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())
        .def("launch", [](eagle::exec::detail::HostSequence& self, std::int64_t n) {
                auto scope = self.guard().scope("launch");   // taken with the GIL, held across its release
                nb::gil_scoped_release release;
                self.run(n);
            },
            nb::arg("n"),
            "Run every stage n times under the graph's busy guard (eagle.Busy when another call "
            "holds it), the GIL released.");

    // -- The host table: a graph's CPU stages for another runtime's OpenMP region ----
    nb::class_<eagle::exec::HostVersion>(m, "HostVersion")
        .def("__init__", [](eagle::exec::HostVersion* self) {
            new (self) eagle::exec::HostVersion(std::make_shared<std::atomic<std::int64_t>>(0));
        })
        .def("bump", [](eagle::exec::HostVersion& self) { self->fetch_add(1); },
             "Mark every table made at the current value stale.");

    nb::class_<eagle::exec::HostTable>(m, "HostTable")
        .def("__init__",
            [](eagle::exec::HostTable* self, const eagle::exec::HostVersion& version,
               const std::vector<std::vector<std::vector<std::tuple<std::uintptr_t,
                   std::vector<std::uintptr_t>, std::vector<Partition>>>>>& stages) {
                std::vector<std::vector<eagle::exec::HostBranch>> out;
                for (const auto& stage : stages) {
                    auto& branches = out.emplace_back();
                    for (const auto& branch : stage) {
                        auto& b = branches.emplace_back();
                        for (const auto& [entry, params, parts] : branch) {
                            if (entry == 0) throw std::runtime_error("host table: null host entry");
                            b.push_back({ reinterpret_cast<eagle::exec::HostEntryV2>(entry),
                                          asParams(params), parts });
                        }
                    }
                }
                new (self) eagle::exec::HostTable(std::move(out), version);
            },
            nb::arg("version"), nb::arg("stages"))
        .def_prop_ro("handle", [](eagle::exec::HostTable& self) {
            return reinterpret_cast<std::uintptr_t>(&self.head);
        }, "Address of the `eagle_host_table` (plugin/graph_handoff.h).")
        .def("stale", &eagle::exec::HostTable::stale);

    m.def("host_tile_size", &HostTeam::tile_size, nb::arg("bytes_per_sample") = 0,
        "The team's tile size in samples -- `Host::launch`'s own rule "
        "(aether::optimalTileSize); 0 falls back to aether's DEFAULT_TILE_SIZE.");
    m.def("host_tile_count", &HostTeam::tile_count, nb::arg("partition"),
        nb::arg("bytes_per_sample") = 0,
        "How many tiles a partition would be cut into.");

    m.def("host_op_team", &eagle::array::host::op_team, nb::arg("n"),
        "How many threads a host array op over n elements uses (1 = in place, no OpenMP region).");

    m.def("fold",
        [](const std::string& op, const std::vector<double>& values) {
            return eagle::exec::fold(eagle::exec::op_from_string(op),
                                     values.data(), values.size());
        },
        nb::arg("op"), nb::arg("values"),
        "Combine partials in eagle's FIXED ascending order -- never "
        "atomics, so the deterministic arm is reproducible. `op` is the "
        "manifest's exec_op (sum|times|max|land).");

    // -- Loader facts the Python plan surface must agree with -----------------
    m.attr("ABI_TAG_V1") = EAGLE_AETHER_ABI;
    m.attr("ABI_TAG_V2") = EAGLE_AETHER_ABI_V2;
    m.attr("SCHEMA_VERSION") = eagle::plugin::kPluginSchemaVersion;
    m.attr("MAX_SCHEMA_VERSION") = eagle::plugin::kPluginMaxSchemaVersion;
    m.attr("LAYOUT_SYMBOL") = eagle::plugin::kEagleLayoutSymbol;

    m.def("abi_version_of", &eagle::plugin::abi_version_of, nb::arg("tag"),
        "1 for 'aether-abi/1', 2 for 'aether-abi/2', 0 for anything else.");

    m.def("layout_sizes", [] {
        std::uint64_t want[eagle::plugin::kEagleLayoutFieldCount];
        eagle::plugin::expected_layout_sizes(want);
        return std::vector<std::uint64_t>(
            want, want + eagle::plugin::kEagleLayoutFieldCount);
    },
        "This build's aether-abi/2 layout self-check sizes, in field order: "
        "sizeof(GRefMirror), sizeof(ScalarHandle), sizeof(IntHandle), "
        "sizeof(aether::idx_t), sizeof(partition triple). An artifact exporting "
        "'eagle_layout_sizes' must match these exactly.");

    m.def("layout_field_name", [](std::size_t i) {
        return std::string(eagle::plugin::layout_field_name(i));
    },
        nb::arg("index"), "The human name of layout field `index`.");

    m.def("arg_roles", [] {
        std::vector<std::string> roles;
        for (const char* r : eagle::plugin::kPluginArgRoles) roles.push_back(r);
        return roles;
    },
        "The canonical arg-spec role vocabulary (the C++ half of the register).");

    // -- Stream: owns a cudaStream_t, hands its raw handle to Python ----------
    // Every CUDA object below lives in the backend plugin behind an opaque
    // handle; these classes own the handle. `device` (default -1) names the
    // device the object is created on: -1 is the device of the stream passed
    // in or, for an object created without one, the calling thread's current
    // device (the one cupy/torch made current).
    nb::class_<PyStream>(m, "Stream")
        .def(
            "__init__",
            [](PyStream* self, bool non_blocking, int device) {
                auto d = makeDesc<eagle_backend_stream_desc>(device);
                d.flags = non_blocking ? EAGLE_BACKEND_STREAM_NON_BLOCKING : 0u;
                eagle_backend_stream h = nullptr;
                ck_cuda(EB_CUDA("stream", eagle_backend_stream_create)(&d, &h));
                new (self) PyStream();
                self->h = h;
            },
            nb::arg("non_blocking") = false, nb::arg("device") = -1,
            "Create a stream; non_blocking=True (recommended for graph "
            "capture) avoids an implicit dependency on the legacy default "
            "stream that cupy/torch launch on.")
        .def(
            "ptr",
            [](const PyStream& s) {
                std::uint64_t p = 0;
                ck_cuda(EB_CUDA("stream", eagle_backend_stream_ptr)(need(s.h, "Stream"), &p));
                return static_cast<std::uintptr_t>(p);
            }, nb::lock_self(),
            "Raw cudaStream_t as a Python int (wrap with "
            "cupy.cuda.ExternalStream).")
        .def("synchronize", [](PyStream& s) {
            auto h = need(s.h, "Stream");
            {
                std::uint64_t p = 0;
                ck_cuda(EB_CUDA("stream", eagle_backend_stream_ptr)(h, &p));
                eagle_array_binding::run_sync_hook(static_cast<std::int64_t>(p));
            }
            eagle_backend_status status;
            {
                nb::gil_scoped_release release;  // waits on host nodes that need the GIL
                status = EB_CUDA("stream", eagle_backend_stream_synchronize)(h);
            }
            ck_cuda(status);
        }, nb::lock_self());

    // -- CapturedGraph: move-only owner of the captured cudaGraph_t -----------
    nb::class_<PyCaptured>(m, "CapturedGraph")
        .def("__bool__", [](const PyCaptured& c) {
            if (c.h == nullptr)
                return false;
            std::int32_t valid = 0;
            ck_cuda(EB_CUDA("captured", eagle_backend_captured_is_valid)(c.h, &valid));
            return valid != 0;
        }, nb::lock_self())
        .def("debug_dot", &capturedDebugDot, nb::lock_self(), nb::arg("path"),
            nb::arg("flags") = 0u,
            "Write this captured graph to Graphviz dot at `path` and return "
            "the text (matches cupy Graph.debug_dot_str).");

    // -- StreamCapturer: begin()/end() around the captured launches ----------
    nb::class_<PyCapturer>(m, "StreamCapturer")
        .def(
            "__init__",
            [](PyCapturer* self, std::uintptr_t stream, int device) {
                auto d = makeDesc<eagle_backend_capturer_desc>(device);
                d.stream = stream;
                eagle_backend_capturer h = nullptr;
                ck_cuda(EB_CUDA("capturer", eagle_backend_capturer_create)(&d, &h));
                new (self) PyCapturer();
                self->h = h;
            },
            nb::arg("stream"), nb::arg("device") = -1)
        .def("begin", [](PyCapturer& c) {
            ck_cuda(EB_CUDA("capturer", eagle_backend_capturer_begin)(need(c.h, "StreamCapturer")));
        }, nb::lock_self())
        .def(
            "end",
            [](PyCapturer& c) {
                eagle_backend_captured g = nullptr;
                ck_cuda(EB_CUDA("capturer", eagle_backend_capturer_end)(need(c.h, "StreamCapturer"), &g));
                auto* out = new PyCaptured();
                out->h = g;
                return out;
            }, nb::lock_self(),
            nb::rv_policy::take_ownership,
            "End capture and return a CapturedGraph owning the cudaGraph_t.")
        .def(
            "graph",
            [](const PyCapturer& c) {
                std::uint64_t g = 0;
                ck_cuda(EBX_CUDA(eagle_backend_capturer_graph)(need(c.h, "StreamCapturer"), &g));
                return static_cast<std::uintptr_t>(g);
            }, nb::lock_self(),
            "The cudaGraph_t the in-flight capture records into, as an int (0 "
            "when no capture is active).");

    // -- CaptureFork: sibling branches inside one capture --------------------
    // Mirrors the C++ contract exactly: forking grants the scheduler PERMISSION
    // to co-execute the branches, never an obligation, and the relative order
    // among branches is unobservable. Branch streams are handed to Python as
    // raw integer handles (same convention as Stream.ptr()), to be wrapped in
    // cupy.cuda.ExternalStream — the caller issues the branch work, exactly as
    // it issues the origin-stream work.
    nb::class_<PyFork>(m, "CaptureFork")
        .def(
            "__init__",
            [](PyFork* self, std::uintptr_t origin, std::size_t branch_count, int device, std::size_t waits) {
                auto d = makeDesc<eagle_backend_fork_desc>(device);
                d.origin = origin;
                d.branch_count = branch_count;
                d.wait_count = waits;
                eagle_backend_fork h = nullptr;
                ck_cuda(EB_CUDA("fork", eagle_backend_fork_create)(&d, &h));
                new (self) PyFork();
                self->h = h;
            },
            nb::arg("origin"), nb::arg("branch_count"), nb::arg("device") = -1, nb::arg("waits") = 0,
            "Create branch streams/events for a later fork. MUST be "
            "constructed BEFORE StreamCapturer.begin(): stream and event "
            "creation is illegal while a capture is in flight. `waits` is the "
            "number of mark() calls the capture will make.")
        .def(
            "mark",
            [](PyFork& f, std::size_t producer) {
                std::uint64_t m = 0;
                ck_cuda(EBX_CUDA(eagle_backend_fork_mark)(need(f.h, "CaptureFork"), producer, &m));
                return static_cast<std::size_t>(m);
            }, nb::lock_self(),
            nb::arg("producer"),
            "Mark branch `producer`'s tip (after its last launch so far) and "
            "return the mark index for wait(). At most `waits` marks.")
        .def(
            "wait",
            [](PyFork& f, std::size_t waiter, std::size_t mark) {
                ck_cuda(EBX_CUDA(eagle_backend_fork_wait)(need(f.h, "CaptureFork"), waiter, mark));
            }, nb::lock_self(),
            nb::arg("waiter"), nb::arg("mark"),
            "Branch `waiter` waits for `mark`: one captured edge, no node.")
        .def("fork", [](PyFork& f) { ck_cuda(EB_CUDA("fork", eagle_backend_fork_fork)(need(f.h, "CaptureFork"))); }, nb::lock_self(),
            "Open the fork: every branch becomes a sibling of every other, and "
            "everything captured so far becomes a predecessor of all branches. "
            "Calling twice is a no-op.")
        .def("join", [](PyFork& f) { ck_cuda(EB_CUDA("fork", eagle_backend_fork_join)(need(f.h, "CaptureFork"))); }, nb::lock_self(),
            "Close the fork: the origin waits for every branch, so work issued "
            "after the join depends on all of them. Idempotent. An unjoined "
            "branch makes StreamCapturer.end() fail and discard the graph.")
        .def(
            "branch",
            [](const PyFork& f, std::size_t index) {
                std::uint64_t s = 0;
                ck_cuda(EB_CUDA("fork", eagle_backend_fork_branch)(need(f.h, "CaptureFork"), index, &s));
                return static_cast<std::uintptr_t>(s);
            }, nb::lock_self(),
            nb::arg("index"),
            "Raw cudaStream_t of branch `index` as a Python int (wrap with "
            "cupy.cuda.ExternalStream). Only meaningful between fork() and "
            "join().")
        .def(
            "origin",
            [](const PyFork& f) {
                std::uint64_t s = 0;
                ck_cuda(EB_CUDA("fork", eagle_backend_fork_origin)(need(f.h, "CaptureFork"), &s));
                return static_cast<std::uintptr_t>(s);
            }, nb::lock_self(),
            "Raw cudaStream_t of the origin stream this fork branches from.")
        .def(
            "forked",
            [](const PyFork& f) {
                std::int32_t v = 0;
                ck_cuda(EB_CUDA("fork", eagle_backend_fork_forked)(need(f.h, "CaptureFork"), &v));
                return v != 0;
            }, nb::lock_self(),
            "True once fork() has run and join() has not.")
        .def("__len__",
            [](const PyFork& f) {
                std::uint64_t n = 0;
                ck_cuda(EB_CUDA("fork", eagle_backend_fork_size)(need(f.h, "CaptureFork"), &n));
                return static_cast<std::size_t>(n);
            }, nb::lock_self())
        .def(
            "size",
            [](const PyFork& f) {
                std::uint64_t n = 0;
                ck_cuda(EB_CUDA("fork", eagle_backend_fork_size)(need(f.h, "CaptureFork"), &n));
                return static_cast<std::size_t>(n);
            }, nb::lock_self(),
            "Number of branches.");

    // -- CaptureConditional: weave a device-evaluated IF node into capture ---
    // The Python surface's mechanism (see eagle._conditional):
    // SkipGuard computes two raw device uint32 pointers (count/baseline,
    // CountGuard, 0 == nullptr == "no baseline") and GraphPipeline.build
    // constructs one of these per Skippable, in the same pre-capture pass
    // that builds CaptureFork -- both create resources illegal mid-capture.
    // A RepeatWhile (eagle._conditional) adds the two loop keywords:
    // `loop_cap` (>= 1, frozen at build) and `counter_ptr` (the raw device
    // pointer of its uint32[2] [remaining, ran] cell). counter_ptr == 0 keeps
    // the IF kind, so every existing 3-argument call site is unchanged.
    nb::class_<PyConditional>(m, "CaptureConditional")
        .def(
            "__init__",
            [](PyConditional* self, std::uintptr_t origin, std::uintptr_t count_ptr, std::uintptr_t baseline_ptr,
                unsigned int loop_cap, std::uintptr_t counter_ptr, int device, const std::string& kind,
                unsigned int arms, bool negate, std::uintptr_t brk_ptr, std::uintptr_t limit_ptr) {
                auto d = makeDesc<eagle_backend_conditional_desc>(device);
                d.origin = origin;
                d.count_ptr = count_ptr;
                d.baseline_ptr = baseline_ptr;
                d.loop_cap = loop_cap;
                d.counter_ptr = counter_ptr;
                if (kind == "if")
                    d.kind = EAGLE_BACKEND_COND_IF;
                else if (kind == "if_else")
                    d.kind = EAGLE_BACKEND_COND_IF_ELSE;
                else if (kind == "while")
                    d.kind = EAGLE_BACKEND_COND_WHILE;
                else if (kind == "switch")
                    d.kind = EAGLE_BACKEND_COND_SWITCH;
                else if (!kind.empty())
                    throw nb::value_error(("CaptureConditional: unknown kind '" + kind
                        + "' (if, if_else, while, switch)").c_str());
                d.arms = arms;
                d.negate = negate ? 1u : 0u;
                d.brk_ptr = brk_ptr;
                d.limit_ptr = limit_ptr;
                // A minor-4 backend reads only the fields it knows: refuse rather
                // than let it drop the new ones silently.
                const bool extended = d.kind || arms || negate || brk_ptr || limit_ptr;
                if (extended && (cuda().version() & 0xffffu) < 5u)
                    throw eagle_seam::Unavailable("the " + cuda().label()
                        + " predates CaptureConditional kind/arms/negate/brk_ptr/limit_ptr (seam minor 5)");
                eagle_backend_conditional h = nullptr;
                ck_cuda(EB_CUDA("conditional", eagle_backend_conditional_create)(&d, &h));
                new (self) PyConditional();
                self->h = h;
            },
            nb::arg("origin"), nb::arg("count_ptr"), nb::arg("baseline_ptr") = 0,
            nb::arg("loop_cap") = 0, nb::arg("counter_ptr") = 0, nb::arg("device") = -1, nb::arg("kind") = "",
            nb::arg("arms") = 0, nb::arg("negate") = false, nb::arg("brk_ptr") = 0, nb::arg("limit_ptr") = 0,
            "Create the guarded region's body stream. MUST be constructed "
            "BEFORE StreamCapturer.begin() -- stream creation is illegal "
            "while a capture is in flight on the calling thread. `origin` is the "
            "stream the region would have been captured on directly (the "
            "pipeline's main stream, a CaptureFork branch, or another "
            "CaptureConditional's body_stream()); `count_ptr` / "
            "`baseline_ptr` are raw device uint32 pointers (0 == nullptr == "
            "no baseline, reads as 0). With `counter_ptr` (raw device pointer "
            "of a uint32[2] [remaining, ran] cell) the weave is a WHILE loop "
            "capped at `loop_cap` (>= 1, LOOP_UNCAPPED for none) iterations "
            "per replay; without it, an IF. `kind` ('if', 'if_else', 'while', "
            "'switch'; '' = from counter_ptr) and `arms` (0 = the kind's own; "
            "SWITCH: the arm count) pick the node form; `negate` inverts the "
            "guard; a WHILE also takes `limit_ptr` (uint32 trip count, "
            "ran < *limit) and `brk_ptr` (uint32 break cell, reset to 0 by the "
            "head, stops the loop once nonzero). 'if_else'/'switch' need "
            "driver >= 12.8 and are refused at construction below it.")
        .def(
            "begin",
            [](PyConditional& c) {
                std::uint64_t s = 0;
                ck_cuda(EB_CUDA("conditional", eagle_backend_conditional_begin)(need(c.h, "CaptureConditional"), &s));
                return static_cast<std::uintptr_t>(s);
            }, nb::lock_self(),
            "Weave the setter kernel + conditional node (IF, or WHILE for a "
            "loop) at the origin's current capture tip and open capture of "
            "the body on the pre-created body stream. Returns the body "
            "stream as a raw int -- wrap with cupy.cuda.ExternalStream and "
            "launch the guarded region's work on it.")
        .def(
            "body_stream",
            [](const PyConditional& c) {
                std::uint64_t s = 0;
                ck_cuda(EB_CUDA("conditional", eagle_backend_conditional_body_stream)(need(c.h, "CaptureConditional"), &s));
                return static_cast<std::uintptr_t>(s);
            }, nb::lock_self(),
            "The pre-created body stream as a raw int, valid from "
            "construction: the `origin` a NESTED weave (a skippable region "
            "inside a loop body) must be constructed against, before "
            "capture begins.")
        .def(
            "is_loop",
            [](const PyConditional& c) {
                std::int32_t v = 0;
                ck_cuda(EB_CUDA("conditional", eagle_backend_conditional_is_loop)(need(c.h, "CaptureConditional"), &v));
                return v != 0;
            }, nb::lock_self(),
            "True for a WHILE (loop) weave, False for an IF weave.")
        .def(
            "end",
            [](PyConditional& c) {
                ck_cuda(EB_CUDA("conditional", eagle_backend_conditional_end)(need(c.h, "CaptureConditional")));
            }, nb::lock_self(),
            "Close the body capture. Idempotent, dtor-safe.")
        .def(
            "arm_stream",
            [](const PyConditional& c, std::uint64_t k) {
                std::uint64_t s = 0;
                ck_cuda(EBX_CUDA(eagle_backend_conditional_arm_stream)(need(c.h, "CaptureConditional"), k, &s));
                return static_cast<std::uintptr_t>(s);
            }, nb::lock_self(),
            nb::arg("k"),
            "Arm `k`'s pre-created stream as a raw int (arm 0 = body_stream()).")
        .def(
            "body_nodes",
            [](const PyConditional& c, std::int64_t arm) {
                std::uint64_t* nodes = nullptr;
                std::int64_t count = 0;
                ck_cuda(EBX_CUDA(eagle_backend_conditional_nodes)(need(c.h, "CaptureConditional"), arm, &nodes, &count));
                return takeNodes(nodes, count);
            }, nb::lock_self(),
            nb::arg("arm") = 0,
            "Node handles (ints) of arm `arm`'s body graph, valid from begin(); "
            "after end() a WHILE body ends with eagle's tail setter.")
        .def(
            "setter_nodes",
            [](const PyConditional& c) {
                std::uint64_t* nodes = nullptr;
                std::int64_t count = 0;
                ck_cuda(EBX_CUDA(eagle_backend_conditional_nodes)(need(c.h, "CaptureConditional"), -1, &nodes, &count));
                return takeNodes(nodes, count);
            }, nb::lock_self(),
            "eagle's setter nodes: [head] (from begin()), plus the tail of a "
            "WHILE (from end()) -- the nodes reading the guard and loop cells.");

    // -- Capture attribution (member-enable "mode=enabled"): mid- ------
    // capture node-set snapshotting + toggleability classification. Free
    // functions (no owned state), thin wrappers 1:1 over
    // eagle::cuda::CaptureAttribution.h -- GraphPipeline.build() calls
    // capture_snapshot_nodes() immediately before and after each registered
    // member's launches and diffs the two snapshots to attribute that
    // member's contributed nodes, then classifies each with
    // is_node_toggleable() to decide whether the member may later be
    // toggled via Launcher.set_node_enabled(). Deliberately never touches
    // cudaGraphKernelNodeGetParams (the templated-kernel trap).
    m.def(
        "capture_snapshot_nodes",
        [](std::uintptr_t stream) {
            std::uint64_t* nodes = nullptr;
            std::int64_t count = 0;
            ck_cuda(EB_CUDA("attribution", eagle_backend_capture_snapshot_nodes)(stream, &nodes, &count));
            return takeNodes(nodes, count);
        },
        nb::arg("stream"),
        "Node handles (as ints) of the graph currently being captured "
        "into, as seen from `stream` -- which must be part of an ACTIVE "
        "ThreadLocal-mode capture (the pipeline's main stream, or a "
        "CaptureFork branch). Diff two snapshots taken immediately before "
        "and after one member's launches to attribute its contributed "
        "nodes.");
    m.def(
        "is_node_toggleable",
        [](std::uintptr_t node) {
            std::int32_t v = 0;
            ck_cuda(EB_CUDA("attribution", eagle_backend_is_node_toggleable)(node, &v));
            return v != 0;
        },
        nb::arg("node"),
        "Whether `node` (a handle from capture_snapshot_nodes()) is a "
        "kernel, memcpy or memset node -- the only types "
        "Launcher.set_node_enabled() may toggle (CUDA's own supported "
        "set for cudaGraphNodeSetEnabled). False for e.g. a "
        "CaptureConditional IF node.");

    m.def(
        "capture_add_child",
        [](std::uintptr_t stream, std::uintptr_t child, bool conditional_body) {
            ck_cuda(EBX_CUDA(eagle_backend_capture_add_child)(stream, child, conditional_body ? 1 : 0));
        },
        nb::arg("stream"), nb::arg("child"), nb::arg("conditional_body") = false,
        "Insert `child` (a cudaGraph_t another library owns, as an int) at the "
        "capture tip of `stream` as one child-graph node. The caller keeps the "
        "owning object alive while the captured graph lives. `conditional_body` "
        "refuses, by name, a node type CUDA forbids inside a conditional body.");

    // -- Capture-guard introspection (STOP-THE-LINE incident fix, test/ ------
    // diagnostic only): eagle::util::CaptureGuardState's process-wide
    // capture-depth counter and deferred-destroy queue length, which live in
    // the backend (every CUDA-touching teardown happens there). See
    // eagle/util/CaptureGuard.h for the full incident writeup. Not part of the
    // product surface; exists so a red-proof test can observe the queue
    // draining without racing on stderr text alone.
    m.def(
        "capture_guard_depth",
        []() {
            std::int64_t v = 0;
            ck_cuda(EBX_CUDA(eagle_backend_x_capture_guard_depth)(&v));
            return static_cast<int>(v);
        },
        "Capture-depth counter of the calling thread (test/diagnostic only).");
    m.def(
        "capture_guard_pending_count",
        []() {
            std::int64_t v = 0;
            ck_cuda(EBX_CUDA(eagle_backend_x_capture_guard_pending_count)(&v));
            return static_cast<std::size_t>(v);
        },
        "Number of CUDA-touching teardowns currently deferred because a "
        "capture is open on the calling thread (test/diagnostic only).");

    // -- Device properties: a plain dict, -
    // every eagle::DeviceProps field, raw and derived. ridge_flops_per_byte is
    // dtype-parametric in C++ (eagle::DeviceProps::ridgeFlopsPerByte), so both
    // precomputed values are exposed as separate keys -- the Python
    // eagle._device_props.DeviceProps view selects between them by dtype
    // name, which is dispatch, never arithmetic (the "no Python-side
    // computation" contract this binding exists to uphold).
    m.def(
        "device_props",
        [](int device) {
            struct eagle_backend_device_props p {};
            p.struct_size = sizeof p;
            ck_cuda(EB_CUDA("device", eagle_backend_device_props)(device, &p));
            p.name[sizeof p.name - 1] = '\0';
            nb::dict d;
            d["name"]                     = std::string(p.name);
            d["device"]                   = p.device;
            d["cc_major"]                 = p.cc_major;
            d["cc_minor"]                 = p.cc_minor;
            d["sm_count"]                 = p.sm_count;
            d["clock_rate_khz"]           = p.clock_rate_khz;
            d["memory_clock_rate_khz"]    = p.memory_clock_rate_khz;
            d["memory_bus_width_bits"]    = p.memory_bus_width_bits;
            d["shared_mem_per_block"]     = static_cast<std::size_t>(p.shared_mem_per_block);
            d["shared_mem_per_sm"]        = static_cast<std::size_t>(p.shared_mem_per_sm);
            d["regs_per_block"]           = p.regs_per_block;
            d["regs_per_sm"]              = p.regs_per_sm;
            d["warp_size"]                = p.warp_size;
            d["peak_bytes_per_s"]         = p.peak_bytes_per_s;
            d["peak_flops_sp"]            = p.peak_flops_sp;
            d["peak_flops_dp"]            = p.peak_flops_dp;
            d["fp64_ratio"]               = p.fp64_ratio;
            d["ridge_flops_per_byte_sp"]  = p.ridge_flops_per_byte_sp;
            d["ridge_flops_per_byte_dp"]  = p.ridge_flops_per_byte_dp;
            return d;
        },
        nb::arg("device") = 0,
        "eagle::cuda::deviceProps(device) as a plain dict -- every struct "
        "field, raw and derived, with ZERO Python-side computation "
        "(see eagle/DeviceProps.h for every "
        "formula). ridge_flops_per_byte is dtype-parametric in C++, so both "
        "precomputed values are exposed (ridge_flops_per_byte_sp/_dp); "
        "eagle._device_props.DeviceProps.ridge_flops_per_byte(dtype) selects "
        "between them by dtype name.");

    // -- Launcher: instantiated exec graph; replay ---------------------------
    nb::class_<PyLauncher>(m, "Launcher")
        .def(
            "launch",
            [](PyLauncher& l) {
                auto h = need(l.h, "Launcher");
                eagle_backend_status status;
                {
                    nb::gil_scoped_release release;  // a host node's Python callback takes the GIL
                    status = EB_CUDA("launcher", eagle_backend_launcher_launch)(h);
                }
                ck_cuda(status);
            }, nb::lock_self(),
            "Replay the instantiated exec graph once. Raises RuntimeError if "
            "cudaGetLastError() is nonzero after the replay; see "
            "eagle/python/eagle/pipeline.py's "
            "launch() for the companion stream-ordering fix).")
        .def("synchronize",
            [](PyLauncher& l) {
                auto h = need(l.h, "Launcher");
                eagle_backend_status status;
                {
                    nb::gil_scoped_release release;  // waits on host nodes that need the GIL
                    status = EB_CUDA("launcher", eagle_backend_launcher_synchronize)(h);
                }
                ck_cuda(status);
            }, nb::lock_self())
        .def(
            "stream",
            [](PyLauncher& l, std::uintptr_t s) {
                ck_cuda(EB_CUDA("launcher", eagle_backend_launcher_stream)(need(l.h, "Launcher"), s));
            }, nb::lock_self(),
            nb::arg("stream"))
        .def(
            "set_logical_size",
            [](PyLauncher& l, std::int64_t logical_size) {
                ck_cuda(EB_CUDA("launcher", eagle_backend_launcher_set_logical_size)(need(l.h, "Launcher"), logical_size));
            }, nb::lock_self(),
            nb::arg("logical_size"),
            "Patch every kernel node's grid/block for a new logical size.")
        .def(
            "kernel_node_count",
            [](const PyLauncher& l) {
                std::int64_t n = 0;
                ck_cuda(EB_CUDA("launcher", eagle_backend_launcher_kernel_node_count)(need(l.h, "Launcher"), &n));
                return n;
            }, nb::lock_self(),
            "Number of harvested kernel-node records (cross-check for "
            "num_nodes()).")
        .def(
            "set_node_enabled",
            [](PyLauncher& l, std::uintptr_t node, bool enabled) {
                ck_cuda(EB_CUDA("launcher", eagle_backend_launcher_set_node_enabled)(need(l.h, "Launcher"), node,
                    enabled ? 1 : 0));
            }, nb::lock_self(),
            nb::arg("node"), nb::arg("enabled"),
            "Enable/disable one node (by raw handle, as returned by "
            "capture_snapshot_nodes()) in this Launcher's instantiated "
            "exec graph. Legal between replays; no recapture, no "
            "structure change (mode=\"enabled\"). "
            "Raises RuntimeError (name+code) if the node's type "
            "is not one CUDA supports toggling -- check "
            "is_node_toggleable() ahead of time.")
        .def(
            "set_kernel_params",
            [](PyLauncher& l, std::uintptr_t node, const std::vector<std::uint64_t>& params) {
                ck_cuda(EBX_CUDA(eagle_backend_launcher_set_kernel_params)(need(l.h, "Launcher"), node, params.data(),
                    static_cast<std::int64_t>(params.size())));
            }, nb::lock_self(),
            nb::arg("node"), nb::arg("params"),
            "Patch kernel node `node` (root or body graph) in this exec: "
            "params[i] is the ADDRESS of argument i's new value (0 keeps it); "
            "arguments past len(params) keep their captured values (the "
            "partition tail). Values are copied at the call.")
        .def(
            "set_memcpy_source",
            [](PyLauncher& l, std::uintptr_t node, std::uintptr_t src) {
                ck_cuda(EBX_CUDA(eagle_backend_launcher_set_memcpy_source)(need(l.h, "Launcher"), node, src));
            }, nb::lock_self(),
            nb::arg("node"), nb::arg("src"),
            "Re-point memcpy node `node`'s source in this exec; size, "
            "destination and memory kind stay as captured.")
        .def(
            "set_kernel_params_many",
            [](PyLauncher& l, const std::vector<std::uintptr_t>& nodes,
                const std::vector<std::vector<std::uint64_t>>& params) {
                if (nodes.size() != params.size())
                    throw std::invalid_argument("set_kernel_params_many: one parameter list per node");
                auto* h = need(l.h, "Launcher");
                for (std::size_t i = 0; i < nodes.size(); ++i)
                    ck_cuda(EBX_CUDA(eagle_backend_launcher_set_kernel_params)(h, nodes[i], params[i].data(),
                        static_cast<std::int64_t>(params[i].size())));
            }, nb::lock_self(),
            nb::arg("nodes"), nb::arg("params"),
            "set_kernel_params over many nodes in one call: params[i] is node i's "
            "address list.")
        .def(
            "set_memcpy_source_many",
            [](PyLauncher& l, const std::vector<std::uintptr_t>& nodes,
                const std::vector<std::uintptr_t>& srcs) {
                if (nodes.size() != srcs.size())
                    throw std::invalid_argument("set_memcpy_source_many: one source per node");
                auto* h = need(l.h, "Launcher");
                for (std::size_t i = 0; i < nodes.size(); ++i)
                    ck_cuda(EBX_CUDA(eagle_backend_launcher_set_memcpy_source)(h, nodes[i], srcs[i]));
            }, nb::lock_self(),
            nb::arg("nodes"), nb::arg("srcs"),
            "set_memcpy_source over many nodes in one call.")
        .def(
            "try_exec_update",
            [](PyLauncher& l, const PyCaptured& c) {
                std::int32_t ok = 0;
                ck_cuda(EBX_CUDA(eagle_backend_launcher_exec_update)(need(l.h, "Launcher"), need(c.h, "CapturedGraph"), &ok));
                return ok != 0;
            }, nb::lock_self(),
            nb::arg("captured"),
            "Update this exec from a same-topology re-capture (not consumed). "
            "False when the driver rejects it: the exec is unchanged, rebuild.")
        .def(
            "clone_graph",
            [](PyLauncher& l) {
                std::uint64_t graph = 0;
                ck_cuda(EBX_CUDA(eagle_backend_launcher_clone_graph)(need(l.h, "Launcher"), &graph));
                return graph;
            }, nb::lock_self(),
            "An owned cudaGraphClone of the source graph (its node patches kept in step with the exec), as an "
            "int; destroy it with Launcher.destroy_graph. RuntimeError naming the node when CUDA refuses it.")
        .def_static(
            "destroy_graph",
            [](std::uint64_t graph) { ck_cuda(EBX_CUDA(eagle_backend_launcher_graph_destroy)(graph)); },
            nb::arg("graph"), "Destroy a graph clone_graph returned (0 is ignored).");

    // -- Graph: parent container; folds in the capture, instantiates ---------
    nb::class_<PyGraph>(m, "Graph")
        .def(
            "__init__",
            [](PyGraph* self, int device) {
                auto d = makeDesc<eagle_backend_graph_desc>(device);
                eagle_backend_graph h = nullptr;
                ck_cuda(EB_CUDA("graph", eagle_backend_graph_create)(&d, &h));
                new (self) PyGraph();
                self->h = h;
            },
            nb::arg("device") = -1)
        .def_static(
            "from_captured",
            [](PyCaptured& c) {
                // Defense in depth: a falsy CapturedGraph wraps a null
                // cudaGraph_t — the shape a failed/aborted capture leaves
                // behind (or a handle an earlier call already consumed).
                // Refuse here, naming the likely reason.
                if (c.h == nullptr)
                    throw std::invalid_argument(
                        "Graph.from_captured: the CapturedGraph is empty (null "
                        "cudaGraph_t) and cannot be adopted. The capture that "
                        "produced it did not yield a graph — typically because "
                        "it was never begun, was already consumed by an earlier "
                        "from_captured/add_node call, or ended in a failed "
                        "state (e.g. a forked branch that was never joined).");
                eagle_backend_graph h = nullptr;
                ck_cuda(EB_CUDA("graph", eagle_backend_graph_from_captured)(c.h, &h));
                c.h = nullptr; // consumed
                auto* g = new PyGraph();
                g->h = h;
                return g;
            },
            nb::arg("captured").lock(), nb::rv_policy::take_ownership,
            "Adopt a CapturedGraph as the source graph and instantiate it "
            "directly (no clone, no kernel harvest) — the single-sequence "
            "replay path. Consumes the CapturedGraph.")
        .def(
            "stream",
            [](PyGraph& g, std::uintptr_t s) { ck_cuda(EB_CUDA("graph", eagle_backend_graph_stream)(need(g.h, "Graph"), s)); }, nb::lock_self(),
            nb::arg("stream"))
        .def(
            "add_node",
            [](PyGraph& g, PyCaptured& c) {
                ck_cuda(EB_CUDA("graph", eagle_backend_graph_add_node)(need(g.h, "Graph"), need(c.h, "CapturedGraph")));
                c.h = nullptr; // consumed
            }, nb::lock_self(),
            nb::arg("captured").lock(),
            "Fold a CapturedGraph in as a child-graph node (consumes it) and "
            "harvest its kernel records.")
        .def(
            "launcher",
            [](const PyGraph& g) {
                eagle_backend_launcher h = nullptr;
                ck_cuda(EB_CUDA("graph", eagle_backend_graph_launcher)(need(g.h, "Graph"), &h));
                auto* l = new PyLauncher();
                l->h = h;
                return l;
            }, nb::lock_self(),
            nb::rv_policy::take_ownership,
            "Instantiate an exec graph and return a Launcher. Raises "
            "RuntimeError if cudaGetLastError() is nonzero after instantiate.")
        .def("last_node", [](const PyGraph& g) {
            std::int64_t i = 0;
            ck_cuda(EB_CUDA("graph", eagle_backend_graph_last_node)(need(g.h, "Graph"), &i));
            return i;
        }, nb::lock_self());

    // -- GraphComposer: the C++-native parity surface --
    // Experimental at the seam (eagle_backend_x_composer_*): it is bound one
    // symbol at a time and raises BackendUnavailable naming the symbol on a
    // backend without it. A Launcher member is CONSUMED (its Python object is
    // left moved-from, any later use raises); a nested composer is SHARED (the
    // backend co-owns it, and this object keeps the nested Python object alive,
    // with the callables it registered). A raw callable member's target stream
    // crosses as a uintptr_t (same convention as Stream.ptr() /
    // CaptureFork.branch() above).
    nb::class_<PyComposer>(m, "GraphComposer", nb::type_slots(composerSlots))
        .def(
            "__init__",
            [](PyComposer* self, const std::string& mode, int device) {
                auto d = makeDesc<eagle_backend_composer_desc>(device);
                d.mode = mode.c_str();
                eagle_backend_composer h = nullptr;
                ck_cuda(EBX_CUDA(eagle_backend_x_composer_create)(&d, &h));
                new (self) PyComposer();
                self->h = h;
            },
            nb::arg("mode") = "sequenced", nb::arg("device") = -1,
            "Construct an empty composer. mode is one of \"sequenced\" "
            "(default), \"enabled\", \"rebuild\" -- \"conditional\" is "
            "DEFERRED on this C++-native engine (compose.py's own "
            "GraphComposer keeps it); raises ValueError naming the "
            "deferral if requested here.")
        .def(
            "register_launcher",
            [](PyComposer& c, PyLauncher& launcher, std::optional<std::string> name, nb::object pre_launch) {
                const bool hasPre = !pre_launch.is_none();
                std::int64_t index = 0;
                ck_cuda(EBX_CUDA(eagle_backend_x_composer_register_launcher)(need(c.h, "GraphComposer"),
                    need(launcher.h, "Launcher"), name ? name->c_str() : nullptr,
                    hasPre ? &voidTrampoline : nullptr, hasPre ? pre_launch.ptr() : nullptr, &index));
                launcher.h = nullptr; // consumed
                if (hasPre)
                    c.keep.push_back(pre_launch);
                return index;
            }, nb::lock_self(),
            nb::arg("launcher").lock(), nb::arg("name") = nb::none(),
            nb::arg("pre_launch") = nb::none(),
            "Register a built Launcher as a member (mode=\"sequenced\" "
            "only). Consumes `launcher` (move-only, C++ side) -- the "
            "Python Launcher object is left in its moved-from state, "
            "exactly like eagle::cuda::Graph's own move-only handling "
            "elsewhere in this binding. LIFETIME CONTRACT: the composer "
            "owns the moved Launcher (and its exec), but NOT the capture "
            "SOURCE it was built from -- the caller must keep the source "
            "GraphPipeline (or equivalent capture machinery) alive for as "
            "long as this composer launches. C++ RAII scoping and "
            "eagle.GraphComposer (compose.py, which retains registered "
            "members) both satisfy this naturally; only this raw binding "
            "can violate it, and violating it is undefined behavior "
            "(probe-verified 2026-08-04: launch after source teardown "
            "faults). Returns the member's registration-order index.")
        .def(
            "register_callable",
            [](PyComposer& c, nb::object step, std::optional<std::string> name, nb::object pre_launch) {
                const bool hasPre = !pre_launch.is_none();
                std::int64_t index = 0;
                ck_cuda(EBX_CUDA(eagle_backend_x_composer_register_callable)(need(c.h, "GraphComposer"), &stepTrampoline,
                    step.ptr(), name ? name->c_str() : nullptr, hasPre ? &voidTrampoline : nullptr,
                    hasPre ? pre_launch.ptr() : nullptr, &index));
                c.keep.push_back(step);
                if (hasPre)
                    c.keep.push_back(pre_launch);
                return index;
            }, nb::lock_self(),
            nb::arg("step"), nb::arg("name") = nb::none(),
            nb::arg("pre_launch") = nb::none(),
            "Register a raw, kernel-issuing member: `step(stream: int)` "
            "must issue every kernel it owns onto exactly the stream "
            "handle it is given (wrap with cupy.cuda.ExternalStream). "
            "Valid in every mode. Returns the member's registration-order "
            "index.")
        .def(
            "register_nested",
            [](PyComposer& c, nb::object nested, std::optional<std::string> name, nb::object pre_launch) {
                PyComposer& n = nb::cast<PyComposer&>(nested);
                const bool hasPre = !pre_launch.is_none();
                std::int64_t index = 0;
                ck_cuda(EBX_CUDA(eagle_backend_x_composer_register_nested)(need(c.h, "GraphComposer"),
                    need(n.h, "GraphComposer"), name ? name->c_str() : nullptr,
                    hasPre ? &voidTrampoline : nullptr, hasPre ? pre_launch.ptr() : nullptr, &index));
                c.keep.push_back(nested);
                if (hasPre)
                    c.keep.push_back(pre_launch);
                return index;
            }, nb::lock_self(),
            nb::arg("nested").lock(), nb::arg("name") = nb::none(),
            nb::arg("pre_launch") = nb::none(),
            "Register an already-built() mode=\"sequenced\" GraphComposer "
            "as a member of THIS mode=\"sequenced\" composer -- the "
            "RECURSION LOCK. Returns the member's registration-order "
            "index.")
        .def(
            "build", [](PyComposer& c) { ck_cuda(EBX_CUDA(eagle_backend_x_composer_build)(need(c.h, "GraphComposer"))); }, nb::lock_self(),
            "Perform whatever one-time setup this composer's mode needs "
            "(capture, for the two flat modes; bookkeeping only for "
            "mode=\"sequenced\"). May be called at most once.")
        .def(
            "set_routing",
            [](PyComposer& c, const std::vector<bool>& pattern) {
                std::vector<std::uint8_t> p(pattern.begin(), pattern.end());
                ck_cuda(EBX_CUDA(eagle_backend_x_composer_set_routing)(need(c.h, "GraphComposer"), p.data(),
                    static_cast<std::int64_t>(p.size())));
            }, nb::lock_self(),
            nb::arg("pattern"),
            "Update which members are active. Mechanism + cost depend on "
            "mode -- see eagle/compose/GraphComposer.h's class doc.")
        .def(
            "launch",
            [](PyComposer& c, int n) { ck_cuda(EBX_CUDA(eagle_backend_x_composer_launch)(need(c.h, "GraphComposer"), n)); }, nb::lock_self(),
            nb::arg("n") = 1, "Replay n times.")
        .def(
            "fired_history",
            [](const PyComposer& c) {
                std::int64_t* flat = nullptr;
                std::int64_t* offsets = nullptr;
                std::int64_t calls = 0;
                ck_cuda(EBX_CUDA(eagle_backend_x_composer_fired_history)(need(c.h, "GraphComposer"), &flat, &offsets, &calls));
                std::vector<std::vector<std::int64_t>> out(static_cast<std::size_t>(calls));
                for (std::int64_t k = 0; k < calls; ++k)
                    out[static_cast<std::size_t>(k)].assign(flat + offsets[k], flat + offsets[k + 1]);
                cuda().meta().free(flat);
                cuda().meta().free(offsets);
                return out;
            }, nb::lock_self(),
            "Per-launch()-call fired-member index lists, oldest first "
            "(list[list[int]] -- eagle._core's parity surface; compose.py's "
            "own GraphComposer returns frozenset per call instead).")
        .def("reset_fired_history",
            [](PyComposer& c) { ck_cuda(EBX_CUDA(eagle_backend_x_composer_reset_fired_history)(need(c.h, "GraphComposer"))); }, nb::lock_self())
        .def_prop_ro(
            "mode",
            [](const PyComposer& c) {
                const char* mode = nullptr;
                ck_cuda(EBX_CUDA(eagle_backend_x_composer_mode)(need(c.h, "GraphComposer"), &mode));
                return std::string(mode ? mode : "");
            }, nb::lock_self())
        .def("member_names",
            [](const PyComposer& c) {
                std::int64_t n = 0;
                ck_cuda(EBX_CUDA(eagle_backend_x_composer_num_members)(need(c.h, "GraphComposer"), &n));
                std::vector<std::string> out;
                for (std::int64_t i = 0; i < n; ++i) {
                    const char* name = nullptr;
                    ck_cuda(EBX_CUDA(eagle_backend_x_composer_member_name)(c.h, i, &name));
                    out.emplace_back(name ? name : "");
                }
                return out;
            }, nb::lock_self())
        .def("num_members", [](const PyComposer& c) {
            std::int64_t n = 0;
            ck_cuda(EBX_CUDA(eagle_backend_x_composer_num_members)(need(c.h, "GraphComposer"), &n));
            return n;
        }, nb::lock_self());

    // -- The graph view: Description, edge derivation, layout, renderers, and
    // the busy guard behind eagle.Busy. All of it is the header-only C++ of
    // eagle/graph/ and eagle/util/Busy.h; this is the thin layer over it.
    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        try {
            std::rethrow_exception(p);
        } catch (const eagle::util::Busy& e) {
            nb::object type = nb::module_::import_("eagle._busy").attr("Busy");
            PyErr_SetString(type.ptr(), e.what());
        }
    });
    m.attr("OVERLAP_MAX_WORK") = eg::kOverlapMaxWork;
    m.def("kind_meaning", [](const std::string& kind) { return std::string(eg::kindMeaning(eg::parseEdgeKind(kind))); },
        nb::arg("kind"), "Plain-words meaning of a hazard kind ('RAW', 'WAR', 'WAW').");

    nb::class_<PyDescription>(m, "GraphDescription")
        .def("__init__",
            [](PyDescription* self, const std::vector<NodeRow>& nodes,
                const std::vector<EdgeRow>& edges, const std::vector<FrameRow>& frames) {
                new (self) PyDescription();
                eg::Description& d = self->d;
                for (const auto& [label, kind, stage, frame, opaque] : nodes)
                    d.nodes.push_back({ eg::gidx(d.nodes.size()), label, kind, stage, frame, opaque });
                for (const auto& [src, dst, plane, kind] : edges)
                    d.edges.push_back({ src, dst, plane, eg::parseEdgeKind(kind) });
                for (const auto& [kind, label, parent] : frames)
                    d.frames.push_back({ eg::gidx(d.frames.size()), kind, label, parent });
                d.validate();
            },
            nb::arg("nodes"), nb::arg("edges") = std::vector<EdgeRow>{},
            nb::arg("frames") = std::vector<FrameRow>{},
            "nodes: (label, kind, stage, frame, opaque); edges: (src, dst, plane, kind "
            "'RAW'|'WAR'|'WAW'); frames: (kind, label, parent). Ids are positions; "
            "frame/parent -1 means none. Raises ValueError on a malformed graph.")
        .def("validate", [](const PyDescription& s) { s.d.validate(); })
        .def("num_nodes", [](const PyDescription& s) { return s.d.nodes.size(); })
        .def("num_edges", [](const PyDescription& s) { return s.d.edges.size(); })
        .def("layout",
            [](const PyDescription& s, int sweeps) {
                const eg::Layout l = eg::layout(s.d, sweeps);
                std::vector<std::pair<double, double>> xy;
                for (const auto& p : l.xy) xy.emplace_back(p[0], p[1]);
                return std::make_tuple(l.layer, l.order, xy);
            },
            nb::arg("sweeps") = 4,
            "(layer, order, xy) per node: layer = stage, order = position in it, "
            "xy = unit-grid coordinates (x centred per layer, y = layer, downwards).")
        .def("ascii",
            [](const PyDescription& s, bool unicode, std::size_t max_label) {
                return eg::ascii(s.d, eg::layout(s.d), unicode, max_label);
            },
            nb::arg("unicode") = true, nb::arg("max_label") = 24,
            "The box block diagram (unicode=False: + - | only).")
        .def("mermaid", [](const PyDescription& s) { return eg::mermaid(s.d); })
        .def("dot", [](const PyDescription& s) { return eg::dot(s.d); });

    m.def("derive_edges",
        [](const std::vector<RefRow>& refs,
            const std::vector<std::vector<std::vector<std::int64_t>>>& groups) {
            std::vector<EdgeRow> out;
            for (const eg::Edge& e : eg::deriveEdges(planeRefsOf(refs), groupsOf(groups)))
                out.emplace_back(e.src, e.dst, e.plane, eg::kindName(e.kind));
            return out;
        },
        nb::arg("plane_refs"), nb::arg("groups") = std::vector<std::vector<std::vector<std::int64_t>>>{},
        "Hazard edges between nodes from the planes they touch, stride-aware. "
        "plane_refs: (name, node, base, shape, strides_bytes, itemsize, access "
        "0 read | 1 write | 2 in place). groups: per fork/join group, its "
        "branches, each a list of node ids; siblings get no edge.");
    m.def("sibling_conflicts",
        [](const std::vector<RefRow>& refs,
            const std::vector<std::vector<std::vector<std::int64_t>>>& groups) {
            std::vector<std::tuple<std::int64_t, std::int64_t, std::string, std::string, std::string>> out;
            for (const eg::Conflict& c : eg::siblingConflicts(planeRefsOf(refs), groupsOf(groups)))
                out.emplace_back(c.a, c.b, c.planeA, c.planeB, eg::kindName(c.kind));
            return out;
        },
        nb::arg("plane_refs"), nb::arg("groups"),
        "Overlaps between siblings of one fork/join group with a writer: "
        "(a, b, plane_a, plane_b, kind).");
    m.def("planes_overlap",
        [](const RefRow& a, const RefRow& b) {
            return eg::detail::overlap(planeRefOf(a), planeRefOf(b));
        },
        nb::arg("a"), nb::arg("b"), "Do two plane references share a byte?");

    // -- The reverse of a graph (eagle/diff/Transpose.h): eagle.diff plans its
    // derivative steps, summing joins and snapshots here.
    using VjpRow = std::tuple<std::int64_t, std::vector<std::string>, std::vector<std::string>>;
    auto vjpsOf = [](const std::vector<VjpRow>& rows) {
        std::vector<eagle::diff::NodeVjp> out;
        for (const auto& [node, reads, writes] : rows) out.push_back({ node, reads, writes });
        return out;
    };
    auto snapshotRows = [](const std::vector<eagle::diff::Snapshot>& s) {
        std::vector<std::pair<std::int64_t, std::string>> out;
        for (const auto& x : s) out.emplace_back(x.node, x.plane);
        return out;
    };
    m.attr("DIFF_SEED") = eagle::diff::kSeed;
    m.attr("DIFF_ZERO") = eagle::diff::kZero;
    m.def("diff_snapshots",
        [=](const std::vector<VjpRow>& vjps) { return snapshotRows(eagle::diff::snapshots(vjpsOf(vjps))); },
        nb::arg("vjps"),
        "The planes a reverse needs copied during the forward: (node, plane) = copy `plane` just "
        "before forward node `node` runs. vjps: (node, reads, writes) per node, in node order.");
    m.def("diff_transpose",
        [=](const PyDescription& forward, const std::vector<VjpRow>& vjps, const std::vector<std::string>& seeded) {
            const eagle::diff::ReversePlan p = eagle::diff::transpose(forward.d, vjpsOf(vjps), seeded);
            std::vector<NodeRow> nodes;
            for (const eg::Node& n : p.reversed.nodes) nodes.emplace_back(n.label, n.kind, n.stage, n.frame, n.opaque);
            std::vector<EdgeRow> edges;
            for (const eg::Edge& e : p.reversed.edges) edges.emplace_back(e.src, e.dst, e.plane, eg::kindName(e.kind));
            std::vector<std::tuple<std::int64_t, std::string, std::vector<std::int64_t>>> joins;
            for (const auto& j : p.joins) joins.emplace_back(j.target, j.plane, j.sources);
            nb::dict out;
            out["nodes"] = nodes;
            out["edges"] = edges;
            out["forward"] = p.forward;
            out["joins"] = joins;
            out["snapshots"] = snapshotRows(p.snapshots);
            out["seed_of"] = p.seedOf;
            out["read_of"] = p.readOf;
            out["gradients"] = p.gradients;
            return out;
        },
        nb::arg("forward"), nb::arg("vjps"), nb::arg("seeded"),
        "The reverse of `forward` (a GraphDescription) as a dict: nodes/edges of the reverse "
        "(run in order), forward (its forward node, -1 for a join), joins (target, plane, "
        "sources in summing order), snapshots, seed_of / read_of per reverse node, and gradients "
        "(plane, source) per graph input. Sources: a reverse node, DIFF_SEED or DIFF_ZERO. "
        "Raises ValueError naming a node that cannot be reversed.");
    m.def("ordered_sum",
        [](std::uintptr_t dst, const std::vector<std::uintptr_t>& src, std::int64_t n, std::uint32_t dtype) {
            auto go = [&](auto tag) {
                using T = decltype(tag);
                std::vector<const T*> in;
                for (std::uintptr_t a : src) in.push_back(reinterpret_cast<const T*>(a));
                eagle::diff::orderedSum<T>(reinterpret_cast<T*>(dst), in, n);
            };
            if (dtype == EAGLE_BACKEND_REDUCE_F64) go(double{});
            else if (dtype == EAGLE_BACKEND_REDUCE_F32) go(float{});
            else throw std::invalid_argument("ordered_sum: dtype must be 0 (f32) or 1 (f64)");
        },
        nb::arg("dst"), nb::arg("src"), nb::arg("n"), nb::arg("dtype"),
        "dst = ((src[0] + src[1]) + ...) elementwise over n host elements, in exactly this order: "
        "the same bits for every OpenMP thread count. dtype: 0 f32, 1 f64 (the reduce codes).");

    // -- The windowed reverse of a stepped run (eagle/diff/{Window,Record,Reverse}.h).
    m.def("diff_default_window", &eagle::diff::defaultWindow, nb::arg("steps"),
        "The default reverse window for runs of up to `steps` steps: clamp(ceil(sqrt(steps)), 16, 1024).");
    nb::class_<eagle::diff::RecordSlot>(m, "RecordSlot")
        .def(nb::init<>())
        .def("begin", [](eagle::diff::RecordSlot& r) { return static_cast<int>(r.begin()); },
             "Start a recording: 0 ok (generation moves on), 1 a reverse holds the last record, "
             "2 the last record is still live.")
        .def("abandon", &eagle::diff::RecordSlot::abandon)
        .def("hold", &eagle::diff::RecordSlot::hold, nb::arg("generation"))
        .def("release", &eagle::diff::RecordSlot::release, nb::arg("generation"), nb::arg("consumed"))
        .def_prop_ro("generation", &eagle::diff::RecordSlot::generation)
        .def_prop_ro("live", &eagle::diff::RecordSlot::live)
        .def_prop_ro("held", &eagle::diff::RecordSlot::held);
    m.def("diff_stop_order",
        [](std::uintptr_t steps, std::int64_t n) {
            return eagle::diff::stopOrder(reinterpret_cast<const std::int64_t*>(steps), n);
        },
        nb::arg("steps"), nb::arg("n"),
        "The reverse's sample order: samples sorted by stop step, longest first (stable). "
        "`steps` is the address of n int64 host values.");
    m.def("diff_live_counts",
        [](std::uintptr_t steps, std::int64_t n) {
            return eagle::diff::liveCounts(reinterpret_cast<const std::int64_t*>(steps), n);
        },
        nb::arg("steps"), nb::arg("n"),
        "live[j] = samples whose stop step exceeds j, for j below the longest stop.");
    m.def("diff_chunk_samples", &eagle::diff::chunkSamples, nb::arg("budget_bytes"),
        nb::arg("per_sample_bytes"), nb::arg("n"), nb::arg("leaf"),
        "Samples per reverse pass under a byte budget: n when all fit, else the largest "
        "leaf * 2^q that fits, 0 when not even one leaf block fits.");
    m.def("diff_combine_chunks",
        [](const std::vector<std::pair<double, double>>& partials, std::uint32_t dtype) -> double {
            if (partials.empty()) throw std::invalid_argument("diff_combine_chunks: no partials");
            namespace canon = eagle::reduce::canonical;
            auto go = [&](auto tag) -> double {
                using T = decltype(tag);
                std::vector<canon::Partial<T, aether::SumOp<T>>> p;
                for (const auto& [h, c] : partials)
                    p.push_back({ T(h), T(c) });
                return double(canon::combine(std::move(p)).value());
            };
            return dtype == EAGLE_BACKEND_REDUCE_F32 ? go(float{}) : go(double{});
        },
        nb::arg("partials"), nb::arg("dtype"),
        "The canonical pairwise combine of per-pass (hi, comp) partials (in pass order): "
        "bitwise the unchunked canonical sum when every pass but the last holds leaf * 2^q samples.");
    // -- per-sample event refinement (eagle/events) --
    // args = (n, g, dg, gbar, a, b, c, scalars): address lists, scalars =
    // (terminated, applied, t0, h, status, which, tau, lo, hi, t_stop), 0 = unused.
    using EventArgs = std::tuple<std::int64_t, std::vector<std::uintptr_t>, std::vector<std::uintptr_t>,
                                 std::vector<std::uintptr_t>, std::vector<std::uintptr_t>,
                                 std::vector<std::uintptr_t>, std::vector<std::uintptr_t>,
                                 std::vector<std::uintptr_t>>;
    const auto eventCheck = [](const EventArgs& args) {
        const auto& [n, g, dg, gbar, a, b, c, sc] = args;
        if (n < 0 || g.size() > eagle::events::kMaxGuards || dg.size() != g.size()
            || (!gbar.empty() && gbar.size() != g.size()) || a.size() > eagle::events::kMaxComponents
            || b.size() > eagle::events::kMaxComponents || c.size() > eagle::events::kMaxComponents
            || sc.size() != 10)
            throw std::invalid_argument(
                "events: n >= 0, at most 8 guards (g, dg, gbar alike), at most 32 component rows, "
                "10 scalar planes");
    };
    const auto eventPlanes = [eventCheck](const EventArgs& args, auto zero) {
        using T = decltype(zero);
        eventCheck(args);
        const auto& [n, g, dg, gbar, a, b, c, sc] = args;
        eagle::events::EventPlanes<T> p;
        p.n = n;
        p.guards = static_cast<int>(g.size());
        p.components = static_cast<int>(std::max({ a.size(), b.size(), c.size() }));
        for (std::size_t j = 0; j < g.size(); ++j) {
            p.g[j] = reinterpret_cast<const T*>(g[j]);
            p.dg[j] = reinterpret_cast<const T*>(dg[j]);
            p.gbar[j] = gbar.empty() ? nullptr : reinterpret_cast<T*>(gbar[j]);
        }
        for (std::size_t r = 0; r < a.size(); ++r) p.a[r] = reinterpret_cast<T*>(a[r]);
        for (std::size_t r = 0; r < b.size(); ++r) p.b[r] = reinterpret_cast<const T*>(b[r]);
        for (std::size_t r = 0; r < c.size(); ++r) p.c[r] = reinterpret_cast<const T*>(c[r]);
        p.terminated = reinterpret_cast<const std::uint8_t*>(sc[0]);
        p.applied = reinterpret_cast<const std::int64_t*>(sc[1]);
        p.t0 = reinterpret_cast<const T*>(sc[2]);
        p.h = reinterpret_cast<const T*>(sc[3]);
        p.status = reinterpret_cast<std::int8_t*>(sc[4]);
        p.which = reinterpret_cast<std::int8_t*>(sc[5]);
        p.tau = reinterpret_cast<T*>(sc[6]);
        p.lo = reinterpret_cast<T*>(sc[7]);
        p.hi = reinterpret_cast<T*>(sc[8]);
        p.tStop = reinterpret_cast<T*>(sc[9]);
        return p;
    };
    const auto eventHost = [eventPlanes](std::uint32_t op, std::uint32_t bytes, const EventArgs& args) {
        if (op > eagle::events::kOpSelect) throw std::invalid_argument("events: unknown op");
        if (bytes == 8)
            eagle::events::applyHost(eventPlanes(args, double{}), op);
        else if (bytes == 4)
            eagle::events::applyHost(eventPlanes(args, float{}), op);
        else
            throw std::invalid_argument("events: elem_bytes must be 4 or 8");
    };
    const auto eventDevice = [eventCheck](std::uint32_t op, std::uint32_t bytes, const EventArgs& args,
                                          std::uintptr_t stream, std::int32_t device) {
        eventCheck(args);
        const auto& [n, g, dg, gbar, a, b, c, sc] = args;
        auto d = makeDesc<eagle_backend_event_desc>(device);
        d.op = op;
        d.elem_bytes = bytes;
        d.n = n;
        d.guards = static_cast<std::int32_t>(g.size());
        d.components = static_cast<std::int32_t>(std::max({ a.size(), b.size(), c.size() }));
        for (std::size_t j = 0; j < g.size(); ++j) {
            d.g[j] = g[j];
            d.dg[j] = dg[j];
            d.gbar[j] = gbar.empty() ? 0 : gbar[j];
        }
        for (std::size_t r = 0; r < a.size(); ++r) d.a[r] = a[r];
        for (std::size_t r = 0; r < b.size(); ++r) d.b[r] = b[r];
        for (std::size_t r = 0; r < c.size(); ++r) d.c[r] = c[r];
        d.terminated = sc[0];
        d.applied = sc[1];
        d.t0 = sc[2];
        d.h = sc[3];
        d.status = sc[4];
        d.which = sc[5];
        d.tau = sc[6];
        d.lo = sc[7];
        d.hi = sc[8];
        d.t_stop = sc[9];
        d.stream = stream;
        ck_cuda(EBX_CUDA(eagle_backend_x_event_columns)(&d));
    };
    m.def("events_apply_host", eventHost, nb::arg("op"), nb::arg("elem_bytes"), nb::arg("args"),
        "One per-sample event operation (eagle::events::Op) over host planes.");
    m.def("events_apply_device", eventDevice, nb::arg("op"), nb::arg("elem_bytes"), nb::arg("args"),
        nb::arg("stream") = 0, nb::arg("device") = -1,
        "events_apply_host on the device, enqueued on `stream` through "
        "`eagle_backend_x_event_columns`.");
    m.def("events_refine_host",
        [eventPlanes](std::uintptr_t entry, const std::vector<std::uintptr_t>& params,
                      std::uint32_t bytes, const EventArgs& args) {
            const std::vector<void*> prm = asParams(params);
            const auto fn = reinterpret_cast<eagle::exec::HostEntryV2>(entry);
            const std::int64_t n = std::get<0>(args);
            const auto run = [&](auto zero) {
                const auto p = eventPlanes(args, zero);
                const auto evaluate = [&] { HostTeam::run(fn, prm.data(), Partition::whole(n)); };
                evaluate();
                eagle::events::applyHost(p, eagle::events::kOpClassify);
                return eagle::events::refineLoop(
                    evaluate, [&](std::uint32_t op) { eagle::events::applyHost(p, op); },
                    [&] { return eagle::events::anyPending(p); });
            };
            if (bytes == 8) return run(double{});
            if (bytes == 4) return run(float{});
            throw std::invalid_argument("events_refine_host: elem_bytes must be 4 or 8");
        },
        nb::arg("entry"), nb::arg("params"), nb::arg("elem_bytes"), nb::arg("args"),
        "Locate each sample's event in its stop step on the host: evaluate the refine entry at "
        "tau = h, classify, then up to 8 rounds of evaluate + Newton/bisection and a last "
        "evaluation at the final tau. Returns the rounds run.");
    m.def("events_refine_device",
        [eventDevice](std::uintptr_t entry, const std::vector<std::uintptr_t>& params, std::uint32_t block,
                      std::uint32_t bytes, const EventArgs& args, std::uintptr_t stream, std::int32_t device) {
            const std::vector<void*> prm = asParams(params);
            const std::int64_t n = std::get<0>(args);
            const eagle::exec::Partition whole{ 0, n, n };
            const auto evaluate = [&] { eagle_seam::DeviceKernel::run(entry, prm, whole, stream, block); };
            const auto update = [&](std::uint32_t op) { eventDevice(op, bytes, args, stream, device); };
            evaluate();
            update(eagle::events::kOpClassify);
            return eagle::events::refineLoop(evaluate, update, [] { return true; });
        },
        nb::arg("entry"), nb::arg("params"), nb::arg("block"), nb::arg("elem_bytes"), nb::arg("args"),
        nb::arg("stream") = 0, nb::arg("device") = -1,
        "events_refine_host on the device: every round enqueued on `stream` (no read-back, so "
        "all 8 rounds run; a located sample's update is a no-op). Returns the rounds run.");
    m.def("events_reverse_steps",
        [](std::uintptr_t steps, std::uintptr_t status, std::int64_t n) {
            eagle::events::reverseSteps(reinterpret_cast<std::int64_t*>(steps),
                                        reinterpret_cast<const std::int8_t*>(status), n);
        },
        nb::arg("steps"), nb::arg("status"), nb::arg("n"),
        "One fewer step-by-step reverse step for every located sample (host int64 steps, int8 "
        "status, sample order).");
    m.def("diff_record_host",
        [](std::uintptr_t entry, const std::vector<std::uintptr_t>& params, std::int64_t n,
           std::int64_t maxSteps, std::int64_t window, std::int64_t maxK, std::uintptr_t word,
           std::uintptr_t finished, const std::function<void(std::int64_t)>& checkpoint,
           const std::optional<std::function<void(std::int64_t)>>& after) {
            const std::vector<void*> p = asParams(params);
            const auto fn = reinterpret_cast<eagle::exec::HostEntryV2>(entry);
            const auto* count = reinterpret_cast<const std::int32_t*>(finished);
            auto* steps = reinterpret_cast<std::int64_t*>(word);
            nb::gil_scoped_release unlocked;
            return eagle::diff::recordForward(
                maxSteps, window, maxK, [&] { return *count >= n; },
                [&](std::int64_t k) { nb::gil_scoped_acquire locked; checkpoint(k); },
                [&](std::int64_t j, std::int64_t k) {
                    if (steps != nullptr) *steps = k;
                    HostTeam::run(fn, p.data(), Partition::whole(n));
                    if (after) { nb::gil_scoped_acquire locked; (*after)(j + k); }
                });
        },
        nb::arg("entry"), nb::arg("params"), nb::arg("n"), nb::arg("max_steps"),
        nb::arg("window"), nb::arg("max_k"), nb::arg("word"), nb::arg("finished"),
        nb::arg("checkpoint"), nb::arg("after").none() = nb::none(),
        "The recording forward on the host: launches of the host entry that never cross a "
        "window boundary (k <= max_k steps, written to the int64 `word` first unless it is 0) "
        "until the int32 finished count at `finished` reaches n or max_steps, calling "
        "checkpoint(k) before the first launch of window k and after(steps done) after every "
        "launch when given (a compaction). Returns the steps run.");
    using Gather = std::tuple<std::uintptr_t, std::vector<std::uintptr_t>, std::int64_t, std::int64_t>;
    using Accum = std::tuple<std::uintptr_t, std::uintptr_t, std::int64_t, std::uint32_t>;
    m.def("diff_reverse_host",
        [](std::int64_t n, std::int64_t srcN, std::int64_t window, const std::vector<std::int64_t>& live,
           const std::vector<std::uintptr_t>& orders, const std::vector<Gather>& gathers,
           std::uintptr_t recomputeEntry, const std::vector<std::uintptr_t>& recomputeParams,
           std::uintptr_t recomputeWord, std::uintptr_t vjpEntry, const std::vector<std::vector<std::uintptr_t>>& vjpParams,
           const std::vector<Accum>& accums, std::uintptr_t stepPlane, std::int64_t stepBytes,
           const std::optional<std::function<void(std::int64_t)>>& hook,
           const std::optional<std::function<void(std::int64_t, std::int64_t)>>& nodeVjp,
           std::int64_t fusedK, std::uintptr_t fusedEntry,
           const std::vector<std::vector<std::uintptr_t>>& fusedParams) {
            if (static_cast<std::int64_t>(vjpParams.size()) != 2 * window)
                throw std::invalid_argument("diff_reverse_host: vjp_params holds 2 lists per tape row");
            const auto recompute = reinterpret_cast<eagle::exec::HostEntryV2>(recomputeEntry);
            const auto vjp = reinterpret_cast<eagle::exec::HostEntryV2>(vjpEntry);
            auto* word = reinterpret_cast<std::int64_t*>(recomputeWord);
            const std::vector<void*> rp = asParams(recomputeParams);
            std::vector<std::vector<void*>> vp;
            for (const auto& v : vjpParams) vp.push_back(asParams(v));
            std::vector<std::vector<void*>> fp;
            for (const auto& v : fusedParams) fp.push_back(asParams(v));
            const auto fusedVjp = reinterpret_cast<eagle::exec::HostEntryV2>(fusedEntry);
            const auto prefix = [n](std::int64_t count) { return Partition{ 0, count, n }; };
            const auto at = [&](std::int64_t j) { return live[static_cast<std::size_t>(j)]; };
            const auto accumulate = [&](std::int64_t count) {
                for (const auto& [acc, g, rows, dtype] : accums)
                    for (std::int64_t r = 0; r < rows; ++r) {
                        if (dtype == EAGLE_BACKEND_REDUCE_F64)
                            eagle::diff::accumulatePrefix(reinterpret_cast<double*>(acc) + r * n,
                                                          reinterpret_cast<const double*>(g) + r * n, count);
                        else
                            eagle::diff::accumulatePrefix(reinterpret_cast<float*>(acc) + r * n,
                                                          reinterpret_cast<const float*>(g) + r * n, count);
                    }
            };
            const auto fillStep = [&](std::int64_t j, std::int64_t count) {
                if (stepBytes == 8)
                    eagle::diff::fillPrefix(reinterpret_cast<std::int64_t*>(stepPlane), j, count);
                else if (stepBytes == 4)
                    eagle::diff::fillPrefix(reinterpret_cast<std::int32_t*>(stepPlane),
                                            static_cast<std::int32_t>(j), count);
            };
            eagle::diff::AdjointChain chain(static_cast<std::int64_t>(live.size()), window, fusedK);
            nb::gil_scoped_release unlocked;
            eagle::diff::reverseWindows(
                window, live,
                [&](std::int64_t k, std::int64_t count) {
                    for (const auto& [dst, sources, rows, bytes] : gathers)
                        eagle::diff::gatherColumns(reinterpret_cast<void*>(dst), n,
                            reinterpret_cast<const void*>(sources.at(static_cast<std::size_t>(k))), srcN,
                            reinterpret_cast<const std::int64_t*>(orders.at(static_cast<std::size_t>(k))),
                            count, rows, static_cast<std::size_t>(bytes));
                },
                [&](std::int64_t c, std::int64_t len) {
                    if (chain.begin(c, len)) return;   // a fused window recomputes inside its vjp launch
                    if (word != nullptr && !hook) {   // one fused launch; each sample stops itself
                        *word = len;
                        HostTeam::run(recompute, rp.data(), prefix(at(c)));
                        return;
                    }
                    for (std::int64_t j = c; j < c + len; ++j) {
                        if (hook) { nb::gil_scoped_acquire locked; (*hook)(j); }
                        HostTeam::run(recompute, rp.data(), prefix(at(j)));
                    }
                },
                [&](std::int64_t j, std::int64_t count) {
                    if (chain.fused()) {   // the window's one launch, over everything live at its start
                        if (j != chain.top()) return;
                        const std::int64_t whole = at(chain.start);
                        fillStep(chain.start, whole);
                        HostTeam::run(fusedVjp, fp.at(static_cast<std::size_t>(chain.cur)).data(), prefix(whole));
                        accumulate(whole);
                        chain.flip();
                        return;
                    }
                    fillStep(j, count);
                    HostTeam::run(vjp, vp[static_cast<std::size_t>(2 * (j % window) + chain.cur)].data(), prefix(count));
                    chain.flip();
                    if (nodeVjp) { nb::gil_scoped_acquire locked; (*nodeVjp)(j, count); }
                    accumulate(count);
                });
        },
        nb::arg("n"), nb::arg("src_n"), nb::arg("window"), nb::arg("live"), nb::arg("orders"),
        nb::arg("gathers"), nb::arg("recompute_entry"), nb::arg("recompute_params"),
        nb::arg("recompute_word"), nb::arg("vjp_entry"), nb::arg("vjp_params"), nb::arg("accums"),
        nb::arg("step_plane"), nb::arg("step_bytes"), nb::arg("hook").none() = nb::none(),
        nb::arg("node_vjp").none() = nb::none(), nb::arg("fused_k") = 0, nb::arg("fused_entry") = 0,
        nb::arg("fused_params") = std::vector<std::vector<std::uintptr_t>>{},
        "The windowed reverse of one pass of a recorded host run, all in C++. fused_k > 0: each "
        "window of exactly that many steps is ONE launch of fused_entry (fused_params[p] reads "
        "adjoint plane p) that recomputes its steps itself; shorter windows run step by step. Planes are n "
        "samples wide, checkpoints src_n. gathers: (dst, checkpoint address per window, rows, "
        "element bytes), window k's columns read through orders[k] (int64 checkpoint column "
        "per reverse slot, the window's sample order composed with its checkpoint's slot order). The recompute entry replays a window as one fused launch (its int64 steps word "
        "at recompute_word) or step by step (recompute_word 0), over the live prefix; "
        "vjp_params[2*row + (j & 1)] binds step j's vjp; step_plane (0: none) receives j "
        "before it; accums: (acc, g, rows, dtype 0 f32 / 1 f64) add each step's share. hook(j), when "
        "given, runs before each recompute launch (step by step); node_vjp(j, count) after step j's "
        "vjp launch, before the accumulates.");

    m.def("diff_record_device",
        [](std::uintptr_t entry, const std::vector<std::uintptr_t>& params, std::int64_t n,
           std::int64_t maxSteps, std::int64_t window, std::int64_t maxK, std::uintptr_t word,
           std::uintptr_t finished, std::uint32_t block,
           const std::vector<std::pair<std::uintptr_t, std::int64_t>>& state,
           const std::function<std::vector<std::uintptr_t>(std::int64_t)>& checkpoint,
           const std::optional<std::function<void(std::int64_t)>>& after, std::uintptr_t stream,
           std::int32_t device) {
            const std::vector<void*> p = asParams(params);
            const auto op = [&](std::uint32_t code, std::uint64_t dst, std::uint64_t src, std::int64_t count,
                                std::uint32_t bytes, std::int64_t value) {
                auto d = makeDesc<eagle_backend_diff_desc>(device);
                d.op = code;
                d.dst = dst;
                d.src = src;
                d.dst_ld = count;
                d.count = count;
                d.rows = 1;
                d.elem_bytes = bytes;
                d.value = value;
                d.stream = stream;
                ck_cuda(EBX_CUDA(eagle_backend_x_diff_columns)(&d));
            };
            std::int32_t done = 0;
            std::int64_t ran = 0;
            const eagle::exec::Partition whole{ 0, n, n };
            return eagle::diff::recordForward(
                maxSteps, window, maxK,
                [&] {   // read back once per window: a finished sample's launch is a no-op
                    if (ran % window != 0) return false;
                    op(EAGLE_BACKEND_DIFF_READ, reinterpret_cast<std::uint64_t>(&done), finished, 1, 4, 0);
                    return done >= n;
                },
                [&](std::int64_t k) {
                    const std::vector<std::uintptr_t> dst = checkpoint(k);
                    if (dst.size() != state.size())
                        throw std::invalid_argument("diff_record_device: checkpoint(k) returns one address per state plane");
                    for (std::size_t i = 0; i < state.size(); ++i)
                        op(EAGLE_BACKEND_DIFF_COPY, dst[i], state[i].first, state[i].second, 1, 0);
                },
                [&](std::int64_t j, std::int64_t k) {
                    if (word != 0) op(EAGLE_BACKEND_DIFF_FILL, word, 0, 1, 8, k);
                    eagle_seam::DeviceKernel::run(entry, p, whole, stream, block);
                    ran = j + k;
                    if (after) (*after)(ran);
                });
        },
        nb::arg("entry"), nb::arg("params"), nb::arg("n"), nb::arg("max_steps"), nb::arg("window"),
        nb::arg("max_k"), nb::arg("word"), nb::arg("finished"), nb::arg("block"), nb::arg("state"),
        nb::arg("checkpoint"), nb::arg("after").none() = nb::none(), nb::arg("stream") = 0,
        nb::arg("device") = -1,
        "diff_record_host on the device: launches through the backend's launcher, the steps word "
        "written on the stream, checkpoints copied on the stream into the addresses checkpoint(k) "
        "returns (state: (device address, bytes) per plane), the int32 finished count read back "
        "through `eagle_backend_x_diff_columns`. Returns the steps run.");
    m.def("diff_reverse_device",
        [](std::int64_t n, std::int64_t srcN, std::int64_t window, const std::vector<std::int64_t>& live,
           const std::vector<std::uintptr_t>& orders, const std::vector<Gather>& gathers,
           std::uintptr_t recomputeEntry, const std::vector<std::uintptr_t>& recomputeParams,
           std::uintptr_t recomputeWord, std::uint32_t recomputeBlock, std::uintptr_t vjpEntry,
           const std::vector<std::vector<std::uintptr_t>>& vjpParams, std::uint32_t vjpBlock,
           const std::vector<Accum>& accums, std::uintptr_t stepPlane, std::int64_t stepBytes,
           std::uintptr_t stream, std::int32_t device,
           const std::optional<std::function<void(std::int64_t)>>& hook,
           const std::optional<std::function<void(std::int64_t, std::int64_t)>>& nodeVjp,
           std::int64_t fusedK, std::uintptr_t fusedEntry, std::uint32_t fusedBlock,
           const std::vector<std::vector<std::uintptr_t>>& fusedParams) {
            if (static_cast<std::int64_t>(vjpParams.size()) != 2 * window)
                throw std::invalid_argument("diff_reverse_device: vjp_params holds 2 lists per tape row");
            const std::vector<void*> rp = asParams(recomputeParams);
            std::vector<std::vector<void*>> vp;
            for (const auto& v : vjpParams) vp.push_back(asParams(v));
            std::vector<std::vector<void*>> fp;
            for (const auto& v : fusedParams) fp.push_back(asParams(v));
            const auto columns = [&](std::uint32_t op, std::uint64_t dst, std::uint64_t src, std::int64_t dstLd,
                                     std::int64_t srcLd, std::int64_t count, std::int64_t rows,
                                     std::uint32_t bytes, std::int64_t value, std::uint64_t index) {
                auto d = makeDesc<eagle_backend_diff_desc>(device);
                d.op = op;
                d.dst = dst;
                d.src = src;
                d.index = index;
                d.dst_ld = dstLd;
                d.src_ld = srcLd;
                d.count = count;
                d.rows = rows;
                d.elem_bytes = bytes;
                d.value = value;
                d.stream = stream;
                ck_cuda(EBX_CUDA(eagle_backend_x_diff_columns)(&d));
            };
            const auto prefix = [n](std::int64_t count) { return Partition{ 0, count, n }; };
            const auto at = [&](std::int64_t j) { return live[static_cast<std::size_t>(j)]; };
            const auto accumulate = [&](std::int64_t count) {
                for (const auto& [acc, g, rows, dtype] : accums)
                    columns(EAGLE_BACKEND_DIFF_ACCUMULATE, acc, g, n, n, count, rows,
                            dtype == EAGLE_BACKEND_REDUCE_F64 ? 8u : 4u, 0, 0);
            };
            eagle::diff::AdjointChain chain(static_cast<std::int64_t>(live.size()), window, fusedK);
            eagle::diff::reverseWindows(
                window, live,
                [&](std::int64_t k, std::int64_t count) {
                    for (const auto& [dst, sources, rows, bytes] : gathers)
                        columns(EAGLE_BACKEND_DIFF_GATHER, dst, sources.at(static_cast<std::size_t>(k)), n, srcN,
                                count, rows, static_cast<std::uint32_t>(bytes), 0,
                                orders.at(static_cast<std::size_t>(k)));
                },
                [&](std::int64_t c, std::int64_t len) {
                    if (chain.begin(c, len)) return;   // a fused window recomputes inside its vjp launch
                    if (recomputeWord != 0 && !hook) {   // one fused launch; each sample stops itself
                        columns(EAGLE_BACKEND_DIFF_FILL, recomputeWord, 0, 1, 0, 1, 1, 8, len, 0);
                        eagle_seam::DeviceKernel::run(recomputeEntry, rp, prefix(at(c)), stream, recomputeBlock);
                        return;
                    }
                    for (std::int64_t j = c; j < c + len; ++j) {
                        if (hook) (*hook)(j);
                        eagle_seam::DeviceKernel::run(recomputeEntry, rp, prefix(at(j)), stream, recomputeBlock);
                    }
                },
                [&](std::int64_t j, std::int64_t count) {
                    if (chain.fused()) {   // the window's one launch, over everything live at its start
                        if (j != chain.top()) return;
                        const std::int64_t whole = at(chain.start);
                        if (stepPlane != 0)
                            columns(EAGLE_BACKEND_DIFF_FILL, stepPlane, 0, n, 0, whole, 1,
                                    static_cast<std::uint32_t>(stepBytes), chain.start, 0);
                        eagle_seam::DeviceKernel::run(fusedEntry, fp.at(static_cast<std::size_t>(chain.cur)),
                                                      prefix(whole), stream, fusedBlock);
                        accumulate(whole);
                        chain.flip();
                        return;
                    }
                    if (stepPlane != 0)
                        columns(EAGLE_BACKEND_DIFF_FILL, stepPlane, 0, n, 0, count, 1,
                                static_cast<std::uint32_t>(stepBytes), j, 0);
                    eagle_seam::DeviceKernel::run(
                        vjpEntry, vp[static_cast<std::size_t>(2 * (j % window) + chain.cur)], prefix(count), stream, vjpBlock);
                    chain.flip();
                    if (nodeVjp) (*nodeVjp)(j, count);
                    accumulate(count);
                });
        },
        nb::arg("n"), nb::arg("src_n"), nb::arg("window"), nb::arg("live"), nb::arg("orders"),
        nb::arg("gathers"), nb::arg("recompute_entry"), nb::arg("recompute_params"),
        nb::arg("recompute_word"), nb::arg("recompute_block"), nb::arg("vjp_entry"),
        nb::arg("vjp_params"), nb::arg("vjp_block"), nb::arg("accums"), nb::arg("step_plane"),
        nb::arg("step_bytes"), nb::arg("stream") = 0, nb::arg("device") = -1,
        nb::arg("hook").none() = nb::none(), nb::arg("node_vjp").none() = nb::none(),
        nb::arg("fused_k") = 0, nb::arg("fused_entry") = 0, nb::arg("fused_block") = 0,
        nb::arg("fused_params") = std::vector<std::vector<std::uintptr_t>>{},
        "diff_reverse_host on the device: the same window driver, every operation enqueued on "
        "`stream` (launches through the backend's launcher, column ops through "
        "`eagle_backend_x_diff_columns`); `orders` are device int64 arrays. Enqueue only.");

    nb::class_<eagle::util::BusyGuard>(m, "BusyGuard")
        .def(nb::init<std::string>(), nb::arg("owner"))
        .def("enter", [](eagle::util::BusyGuard& g, const std::string& method) { g.enter(method); },
            nb::arg("method"), "Take the guard or raise eagle.Busy naming the method in flight.")
        .def("leave", [](eagle::util::BusyGuard& g) { g.leave(); })
        .def("current", &eagle::util::BusyGuard::current)
        .def("owner", &eagle::util::BusyGuard::owner);
}
