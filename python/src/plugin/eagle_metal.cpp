// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/**
 * @file eagle_metal.cpp
 * @brief ``libeagle_metal.dylib``: the eagle-backend/1 plugin of kind ``metal`` (DLPack device type 8),
 *        written against metal-cpp.
 *
 * What it serves:
 *  - Devices: every Metal device (``MTL::CopyAllDevices``), the system default first, so ``metal:0`` is the GPU
 *    the system would pick. One command queue per device is its one stream, 0.
 *  - Memory: one shared-storage ``MTL::Buffer`` per ``mem_alloc``. The address eagle sees is the buffer's
 *    ``contents()``; a table maps any address inside one back to (buffer, offset) for binding and blits.
 *  - Modules: ``module_load`` compiles MSL source with ``newLibrary`` (the OS's newest MSL) with fast math off,
 *    as every compile here is: the IEEE operations the host build performs, the source's own pragmas or not
 *    (a ``math_mode(safe)`` pragma does not reach every operation: a negation keeps its fast-math flags).
 *    ``module_function`` is a compute pipeline.
 *  - ``run_device``: one compute dispatch of one thread per sample of the partition. Each argument is bound by
 *    its ``param_kinds`` entry (a buffer, or bytes), then base / count / n_samples take the next three slots.
 *  - ``cell_op``: FILL, CAST, CONTIGUOUS_GATHER and STRIDED_COPY as built-in kernels; any other op is refused
 *    by name.
 *  - Copies: a side on the host is copied by the host once the device is idle (the memory is shared); a
 *    device-to-device copy and a memset are blits on the queue.
 *
 * Ordering: command buffers on a queue run in commit order and Metal tracks the buffers they share, so work is
 * ordered as it was issued; a wait is a wait on the device's last command buffer. Streams, capture, graphs,
 * events and filtering are not provided: their capability bits are clear, so those calls raise
 * BackendUnavailable naming the group.
 */

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "eagle/array/kernels.h"
#include "seam/eagle_backend.h"

#ifndef EAGLE_METAL_VERSION
#define EAGLE_METAL_VERSION "unknown"
#endif

namespace {

namespace ea = eagle::array;

// ---- errors ---------------------------------------------------------------------------------------------------

thread_local std::string g_error;

eagle_backend_status fail(eagle_backend_status status, std::string message)
{
    g_error = "metal: " + std::move(message);
    return status;
}

std::string describe(NS::Error* e)
{
    if (e == nullptr || e->localizedDescription() == nullptr)
        return "(no error object)";
    return e->localizedDescription()->utf8String();
}

/// A compiler's diagnostics with the warnings (and their notes) dropped: the errors, which say why it refused.
/// Unchanged when it holds no error diagnostic.
std::string errorsOnly(const std::string& text)
{
    std::string out;
    bool keep = false, any = false;
    std::size_t at = 0;
    while (at < text.size()) {
        const std::size_t end = std::min(text.find('\n', at), text.size());
        const std::string line = text.substr(at, end - at);
        if (line.find(": error: ") != std::string::npos) {
            keep = any = true;
        } else if (line.find(": warning: ") != std::string::npos) {
            keep = false;
        }
        if (keep)
            out += line + "\n";
        at = end + 1;
    }
    return any ? out : text;
}

// ---- the built-in kernels -------------------------------------------------------------------------------------

/// One element of a fill: its bit pattern (computed on the host by eagle's own conversion) and size.
struct FillArgs {
    std::uint64_t bits;
    std::int64_t n;
    std::int32_t size;
    std::int32_t pad;
};

/// A strided copy of rank <= 4: byte offsets of the two first elements inside their bound buffers, byte strides.
struct StridedArgs {
    std::int64_t n;
    std::int32_t elem, ndim;
    std::int64_t dst_base, src_base;
    std::int64_t shape[4], dst[4], src[4];
};

struct CastArgs {
    std::int64_t n;
    std::int32_t dst, src;
};

// The structs above, as MSL sees them (long = int64, int = int32, the same layout), and the kernels.
constexpr const char* kBuiltins = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FillArgs { ulong bits; long n; int size; int pad; };
struct StridedArgs { long n; int elem, ndim; long dst_base, src_base; long shape[4], dst[4], src[4]; };
struct CastArgs { long n; int dst, src; };

kernel void eagle_fill(device uchar* d [[buffer(0)]], constant FillArgs& a [[buffer(1)]],
                       uint j [[thread_position_in_grid]])
{
    if ((long)j >= a.n) return;
    switch (a.size) {
    case 1: d[j] = uchar(a.bits); break;
    case 2: ((device ushort*)d)[j] = ushort(a.bits); break;
    case 4: ((device uint*)d)[j] = uint(a.bits); break;
    default: ((device ulong*)d)[j] = a.bits; break;
    }
}

kernel void eagle_strided_copy(device uchar* d [[buffer(0)]], device const uchar* s [[buffer(1)]],
                               constant StridedArgs& a [[buffer(2)]], uint j [[thread_position_in_grid]])
{
    if ((long)j >= a.n) return;
    long rem = (long)j, doff = a.dst_base, soff = a.src_base;
    for (int k = a.ndim - 1; k >= 0; --k) {
        const long i = rem % a.shape[k];
        rem /= a.shape[k];
        doff += i * a.dst[k];
        soff += i * a.src[k];
    }
    switch (a.elem) {
    case 1: d[doff] = s[soff]; break;
    case 2: *(device ushort*)(d + doff) = *(device const ushort*)(s + soff); break;
    case 4: *(device uint*)(d + doff) = *(device const uint*)(s + soff); break;
    default: *(device ulong*)(d + doff) = *(device const ulong*)(s + soff); break;
    }
}

template <typename D, typename S>
inline void cast1(device uchar* d, device const uchar* s, uint j)
{
    ((device D*)d)[j] = static_cast<D>(((device const S*)s)[j]);
}

template <typename S>
inline void cast_bool(device uchar* d, device const uchar* s, uint j)
{
    d[j] = ((device const S*)s)[j] != S(0) ? uchar(1) : uchar(0);
}

// the source dtype of a cast to D: codes 0/1 are bytes (bool is a 0/1 byte), 7 (float64) never reaches here
#define EAGLE_FROM(D)                                                   \
    switch (a.src) {                                                    \
    case 0: case 1: cast1<D, uchar>(d, s, j); break;                    \
    case 2: cast1<D, int>(d, s, j); break;                              \
    case 3: cast1<D, uint>(d, s, j); break;                             \
    case 4: cast1<D, long>(d, s, j); break;                             \
    case 5: cast1<D, ulong>(d, s, j); break;                            \
    case 6: cast1<D, float>(d, s, j); break;                            \
    case 8: cast1<D, half>(d, s, j); break;                             \
    default: cast1<D, bfloat>(d, s, j); break;                          \
    }

kernel void eagle_cast(device uchar* d [[buffer(0)]], device const uchar* s [[buffer(1)]],
                       constant CastArgs& a [[buffer(2)]], uint j [[thread_position_in_grid]])
{
    if ((long)j >= a.n) return;
    switch (a.dst) {
    case 0:
        switch (a.src) {
        case 0: case 1: cast_bool<uchar>(d, s, j); break;
        case 2: cast_bool<int>(d, s, j); break;
        case 3: cast_bool<uint>(d, s, j); break;
        case 4: cast_bool<long>(d, s, j); break;
        case 5: cast_bool<ulong>(d, s, j); break;
        case 6: cast_bool<float>(d, s, j); break;
        case 8: cast_bool<half>(d, s, j); break;
        default: cast_bool<bfloat>(d, s, j); break;
        }
        break;
    case 1: EAGLE_FROM(uchar) break;
    case 2: EAGLE_FROM(int) break;
    case 3: EAGLE_FROM(uint) break;
    case 4: EAGLE_FROM(long) break;
    case 5: EAGLE_FROM(ulong) break;
    case 6: EAGLE_FROM(float) break;
    case 8: EAGLE_FROM(half) break;
    default: EAGLE_FROM(bfloat) break;
    }
}
)MSL";

// ---- devices, buffers, modules --------------------------------------------------------------------------------

struct Device {
    MTL::Device* dev = nullptr;
    MTL::CommandQueue* queue = nullptr;
    MTL::CommandBuffer* last = nullptr;              // the last committed command buffer (retained)
    std::string failure;                             // the first command buffer failure not yet reported
    MTL::Library* builtins = nullptr;
    std::map<std::string, MTL::ComputePipelineState*> pipelines;   // built-in kernels, by name
};

struct Allocation {
    MTL::Buffer* buffer = nullptr;
    std::uint64_t bytes = 0;
    std::int32_t device = 0;
};

/// A module's compute pipeline: the handle ``module_function`` returns.
struct Function {
    MTL::ComputePipelineState* pso = nullptr;
    std::int32_t device = 0;
};

struct Module {
    MTL::Library* lib = nullptr;
    std::int32_t device = 0;
    std::vector<Function*> functions;
};

struct State {
    std::mutex m;
    std::once_flag listed;
    std::vector<Device> devices;
    std::map<std::uint64_t, Allocation> allocations;   // by base address
};

State& state()
{
    static State* s = new State;   // never destroyed: the process may outlive the library's static destructors
    return *s;
}

thread_local std::int32_t g_current = 0;

/// The devices, listed once: the system default first, then every other Metal device.
std::vector<Device>& devices()
{
    State& s = state();
    std::call_once(s.listed, [&s] {
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        MTL::Device* first = MTL::CreateSystemDefaultDevice();
        if (first != nullptr)
            s.devices.push_back(Device { first });
        if (NS::Array* all = MTL::CopyAllDevices()) {
            for (NS::UInteger i = 0; i < all->count(); ++i) {
                auto* d = all->object<MTL::Device>(i);
                if (first == nullptr || d->registryID() != first->registryID())
                    s.devices.push_back(Device { d->retain() });
            }
            all->release();
        }
        for (Device& d : s.devices)
            d.queue = d.dev->newCommandQueue();
        pool->release();
    });
    return s.devices;
}

/// The ordinal @p device names (-1: the calling thread's current one), or -1 (message set) when there is none.
std::int32_t ordinal(std::int32_t device)
{
    const std::int32_t d = device < 0 ? g_current : device;
    const auto n = static_cast<std::int32_t>(devices().size());
    if (n == 0) {
        fail(EAGLE_BACKEND_UNAVAILABLE, "no Metal device is available");
        return -1;
    }
    if (d >= n) {
        fail(EAGLE_BACKEND_INDEX, "device " + std::to_string(d) + " does not exist (" + std::to_string(n)
            + " Metal device" + (n == 1 ? "" : "s") + ")");
        return -1;
    }
    return d;
}

eagle_backend_status ordinalStatus() { return devices().empty() ? EAGLE_BACKEND_UNAVAILABLE : EAGLE_BACKEND_INDEX; }

/// The allocation holding @p addr: its buffer, the byte offset of @p addr in it, and its device.
bool find(std::uint64_t addr, MTL::Buffer*& buffer, std::uint64_t& offset, std::int32_t* device = nullptr)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.m);
    auto it = s.allocations.upper_bound(addr);
    if (it == s.allocations.begin())
        return false;
    --it;
    if (addr >= it->first + it->second.bytes)
        return false;
    buffer = it->second.buffer;
    offset = addr - it->first;
    if (device != nullptr)
        *device = it->second.device;
    return true;
}

std::string hex(std::uint64_t v)
{
    char b[24];
    std::snprintf(b, sizeof b, "0x%llx", static_cast<unsigned long long>(v));
    return b;
}

eagle_backend_status otherDevice(const std::string& what, std::int32_t on, std::int32_t run)
{
    return fail(EAGLE_BACKEND_INVALID_ARGUMENT, what + " is on device " + std::to_string(on) + ", and the work runs on "
        "device " + std::to_string(run) + "; copy it across through the host");
}

eagle_backend_status notOurs(const char* what, std::uint64_t addr)
{
    return fail(EAGLE_BACKEND_INVALID_ARGUMENT,
        std::string(what) + " " + hex(addr) + " is not inside a buffer the metal backend allocated");
}

/// The allocation holding @p addr, which must be on device @p d; else the status that refuses it.
eagle_backend_status findOn(std::int32_t d, const char* what, std::uint64_t addr, MTL::Buffer*& buffer,
    std::uint64_t& offset)
{
    std::int32_t on = d;
    if (!find(addr, buffer, offset, &on))
        return notOurs(what, addr);
    return on == d ? EAGLE_BACKEND_OK : otherDevice(what, on, d);
}

/// Encode with @p encode on a new command buffer of device @p d, and commit it (enqueue only).
template <class F>
eagle_backend_status submit(std::int32_t d, F&& encode)
{
    Device& dv = devices()[static_cast<std::size_t>(d)];
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    MTL::CommandBuffer* cmd = dv.queue->commandBuffer();
    const eagle_backend_status status = encode(cmd);
    if (status == EAGLE_BACKEND_OK) {
        // any buffer that fails is kept until the next wait reports it, whichever buffer that wait is on
        cmd->addCompletedHandler([d](MTL::CommandBuffer* done) {
            if (done->status() != MTL::CommandBufferStatusError)
                return;
            std::lock_guard<std::mutex> lock(state().m);
            std::string& failure = devices()[static_cast<std::size_t>(d)].failure;
            if (failure.empty())
                failure = describe(done->error());
        });
        // committed and recorded as one step: the buffer a wait waits on is the newest one committed
        std::lock_guard<std::mutex> lock(state().m);
        cmd->commit();
        cmd->retain();
        if (dv.last != nullptr)
            dv.last->release();
        dv.last = cmd;
    }
    pool->release();
    return status;
}

/// The device's last command buffer, retained (null when nothing was committed).
MTL::CommandBuffer* lastOf(std::int32_t d)
{
    std::lock_guard<std::mutex> lock(state().m);
    MTL::CommandBuffer* cmd = devices()[static_cast<std::size_t>(d)].last;
    return cmd != nullptr ? cmd->retain() : nullptr;
}

/// The first command buffer failure on device @p d not yet reported, as an error, reported once. @p cmd (retained by
/// the caller, released here; may be null) is the buffer the caller looked at: its own failure counts even when its
/// completion handler has not run yet.
eagle_backend_status takeFailure(std::int32_t d, MTL::CommandBuffer* cmd)
{
    std::string why;
    {
        std::lock_guard<std::mutex> lock(state().m);
        Device& dv = devices()[static_cast<std::size_t>(d)];
        if (cmd != nullptr && cmd->status() == MTL::CommandBufferStatusError && dv.failure.empty())
            dv.failure = describe(cmd->error());
        why.swap(dv.failure);
        if (!why.empty() && cmd != nullptr && dv.last == cmd) {
            dv.last->release();
            dv.last = nullptr;
        }
    }
    if (cmd != nullptr)
        cmd->release();
    if (why.empty())
        return EAGLE_BACKEND_OK;
    return fail(EAGLE_BACKEND_ERROR, "a command buffer on device " + std::to_string(d) + " failed: " + why);
}

/// Block until all work committed to device @p d is done (the queue runs its buffers in commit order, so the last
/// one's completion is everyone's), and report a failure among them.
eagle_backend_status wait(std::int32_t d)
{
    MTL::CommandBuffer* cmd = lastOf(d);
    if (cmd != nullptr)
        cmd->waitUntilCompleted();
    return takeFailure(d, cmd);
}

/// Compile options with fast math off (every macOS with Metal has ``fastMathEnabled``; ``mathMode`` is newer).
MTL::CompileOptions* safeOptions()
{
    MTL::CompileOptions* opts = MTL::CompileOptions::alloc()->init();
    opts->setFastMathEnabled(false);
    return opts;
}

/// The built-in kernel @p name of device @p d (compiled on first use).
MTL::ComputePipelineState* builtin(std::int32_t d, const char* name)
{
    Device& dv = devices()[static_cast<std::size_t>(d)];
    std::lock_guard<std::mutex> lock(state().m);
    if (auto it = dv.pipelines.find(name); it != dv.pipelines.end())
        return it->second;
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    NS::Error* err = nullptr;
    if (dv.builtins == nullptr) {
        MTL::CompileOptions* opts = safeOptions();
        dv.builtins = dv.dev->newLibrary(NS::String::string(kBuiltins, NS::UTF8StringEncoding), opts, &err);
        opts->release();
        if (dv.builtins == nullptr) {
            fail(EAGLE_BACKEND_ERROR, "the built-in kernels did not compile: " + describe(err));
            pool->release();
            return nullptr;
        }
    }
    MTL::ComputePipelineState* pso = nullptr;
    if (MTL::Function* fn = dv.builtins->newFunction(NS::String::string(name, NS::UTF8StringEncoding))) {
        pso = dv.dev->newComputePipelineState(fn, &err);
        fn->release();
    }
    if (pso == nullptr)
        fail(EAGLE_BACKEND_ERROR, std::string("the built-in kernel ") + name + " has no pipeline: " + describe(err));
    else
        dv.pipelines.emplace(name, pso);
    pool->release();
    return pso;
}

/// One dispatch of @p n threads of @p pso, its threadgroup at most @p block wide.
void dispatch(MTL::ComputeCommandEncoder* enc, MTL::ComputePipelineState* pso, std::uint64_t n, std::uint64_t block)
{
    const NS::UInteger tg = std::max<NS::UInteger>(1, std::min<NS::UInteger>(pso->maxTotalThreadsPerThreadgroup(), block));
    enc->dispatchThreads(MTL::Size(n, 1, 1), MTL::Size(tg, 1, 1));
}

/// A desc's caller-sized bytes in a zeroed local copy: fields past the caller's ``struct_size`` read as zero.
template <class T>
T readDesc(const T* desc)
{
    T d {};
    std::memcpy(&d, desc, std::min<std::size_t>(sizeof d, desc->struct_size));
    return d;
}

constexpr std::uint64_t kMaxThreads = 0xFFFFFFFFull;   // the kernels index threads with a 32-bit uint

eagle_backend_status tooMany(std::int64_t n)
{
    return fail(EAGLE_BACKEND_INVALID_ARGUMENT, std::to_string(n) + " elements is more than one dispatch indexes (2^32 - 1)");
}

// ---- cell ops -------------------------------------------------------------------------------------------------

eagle_backend_status cellFill(std::int32_t d, const eagle_backend_cell_op_desc& c)
{
    MTL::Buffer* buf = nullptr;
    std::uint64_t off = 0;
    if (const eagle_backend_status found = findOn(d, "FILL's destination", c.p[0], buf, off); found != EAGLE_BACKEND_OK)
        return found;
    FillArgs a {};
    a.n = c.n;
    const int dtype = static_cast<int>(c.i[9]);
    if (dtype < 0 || dtype >= ea::kComputeDTypes)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "FILL of dtype code " + std::to_string(dtype) + " (codes 0-9 fill)");
    ea::Args args;
    args.i0 = c.i[0];
    args.f0 = c.f[0];
    ea::with_type(dtype, [&](auto tag) {
        using T = typename decltype(tag)::type;
        const T v = ea::param<T>(args, 0);   // the host twin's own conversion, so the bits are the host fill's
        std::memcpy(&a.bits, &v, sizeof v);
        a.size = static_cast<std::int32_t>(sizeof v);
    });
    MTL::ComputePipelineState* pso = builtin(d, "eagle_fill");
    if (pso == nullptr)
        return EAGLE_BACKEND_ERROR;
    return submit(d, [&](MTL::CommandBuffer* cmd) {
        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        enc->setBuffer(buf, off, 0);
        enc->setBytes(&a, sizeof a, 1);
        dispatch(enc, pso, static_cast<std::uint64_t>(c.n), 256);
        enc->endEncoding();
        return EAGLE_BACKEND_OK;
    });
}

eagle_backend_status cellCast(std::int32_t d, const eagle_backend_cell_op_desc& c)
{
    const auto to = static_cast<std::int32_t>(c.i[0]), from = static_cast<std::int32_t>(c.i[1]);
    for (std::int32_t code : { to, from }) {
        if (code < 0 || code >= ea::kComputeDTypes)
            return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "CAST of dtype code " + std::to_string(code) + " (codes 0-9 cast)");
        if (code == EAGLE_BACKEND_DTYPE_FLOAT64)
            return fail(EAGLE_BACKEND_UNSUPPORTED, "a cast to or from float64 has no Metal kernel (Metal has no "
                "float64 arithmetic); cast on the host: a.get().astype(...)");
    }
    MTL::Buffer *db = nullptr, *sb = nullptr;
    std::uint64_t doff = 0, soff = 0;
    if (const eagle_backend_status found = findOn(d, "CAST's destination", c.p[0], db, doff); found != EAGLE_BACKEND_OK)
        return found;
    if (const eagle_backend_status found = findOn(d, "CAST's source", c.p[1], sb, soff); found != EAGLE_BACKEND_OK)
        return found;
    const CastArgs a { c.n, to, from };
    MTL::ComputePipelineState* pso = builtin(d, "eagle_cast");
    if (pso == nullptr)
        return EAGLE_BACKEND_ERROR;
    return submit(d, [&](MTL::CommandBuffer* cmd) {
        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        enc->setBuffer(db, doff, 0);
        enc->setBuffer(sb, soff, 1);
        enc->setBytes(&a, sizeof a, 2);
        dispatch(enc, pso, static_cast<std::uint64_t>(c.n), 256);
        enc->endEncoding();
        return EAGLE_BACKEND_OK;
    });
}

/// STRIDED_COPY (both sides strided) and CONTIGUOUS_GATHER (a contiguous destination).
eagle_backend_status cellStrided(std::int32_t d, const eagle_backend_cell_op_desc& c, bool gather)
{
    StridedArgs a {};
    a.n = c.n;
    a.elem = static_cast<std::int32_t>(c.i[0]);
    a.ndim = static_cast<std::int32_t>(c.i[1]);
    if (a.elem != 1 && a.elem != 2 && a.elem != 4 && a.elem != 8)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "a strided copy of " + std::to_string(a.elem) + "-byte elements (1, 2, 4 or 8)");
    if (a.ndim < 1 || a.ndim > 4)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "a strided copy of rank " + std::to_string(a.ndim) + " (1..4)");
    std::int64_t contiguous = a.elem;
    for (int k = a.ndim - 1; k >= 0; --k) {
        a.shape[k] = c.i[2 + k];
        if (gather) {
            a.dst[k] = contiguous;
            a.src[k] = c.i[6 + k];
        } else {
            a.dst[k] = c.i[6 + k];
            a.src[k] = c.j[k];
        }
        contiguous *= a.shape[k];
    }
    // Each side is bound whole: a negative stride may address bytes before the first element.
    MTL::Buffer *db = nullptr, *sb = nullptr;
    std::uint64_t doff = 0, soff = 0;
    if (const eagle_backend_status found = findOn(d, "the copy's destination", c.p[0], db, doff); found != EAGLE_BACKEND_OK)
        return found;
    if (const eagle_backend_status found = findOn(d, "the copy's source", c.p[1], sb, soff); found != EAGLE_BACKEND_OK)
        return found;
    a.dst_base = static_cast<std::int64_t>(doff);
    a.src_base = static_cast<std::int64_t>(soff);
    MTL::ComputePipelineState* pso = builtin(d, "eagle_strided_copy");
    if (pso == nullptr)
        return EAGLE_BACKEND_ERROR;
    return submit(d, [&](MTL::CommandBuffer* cmd) {
        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        enc->setBuffer(db, 0, 0);
        enc->setBuffer(sb, 0, 1);
        enc->setBytes(&a, sizeof a, 2);
        dispatch(enc, pso, static_cast<std::uint64_t>(c.n), 256);
        enc->endEncoding();
        return EAGLE_BACKEND_OK;
    });
}

/// Wait for every device the host is about to read or write through @p addrs (addresses outside our buffers
/// are host memory and need no wait).
eagle_backend_status idleFor(std::initializer_list<std::uint64_t> addrs)
{
    for (std::uint64_t addr : addrs) {
        MTL::Buffer* buf = nullptr;
        std::uint64_t off = 0;
        std::int32_t dev = 0;
        if (find(addr, buf, off, &dev))
            if (const eagle_backend_status s = wait(dev); s != EAGLE_BACKEND_OK)
                return s;
    }
    return EAGLE_BACKEND_OK;
}

eagle_backend_status oneStream(std::uint64_t stream)
{
    if (stream != 0)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "the metal backend has one stream (0) per device, not " + hex(stream));
    return EAGLE_BACKEND_OK;
}

}  // namespace

// ---- the seam -------------------------------------------------------------------------------------------------

extern "C" {

__attribute__((visibility("default"))) uint32_t eagle_backend_version(void) { return EAGLE_BACKEND_VERSION; }

__attribute__((visibility("default"))) const char* eagle_backend_last_error(void) { return g_error.c_str(); }

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_build_info(struct eagle_backend_build_info* info)
{
    if (info == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "build_info: null info");
    struct eagle_backend_build_info mine {};
    mine.struct_size = sizeof mine;
    mine.abi_version = EAGLE_BACKEND_VERSION;
    std::snprintf(mine.eagle_version, sizeof mine.eagle_version, "%s", EAGLE_METAL_VERSION);
    std::snprintf(mine.archs, sizeof mine.archs, "%s", "msl");   // MSL source, compiled for the device at load
    std::snprintf(mine.backend_kind, sizeof mine.backend_kind, "%s", "metal");
    const std::uint32_t n = std::min<std::uint32_t>(info->struct_size, sizeof mine);
    std::memcpy(info, &mine, n);
    info->struct_size = n;
    return EAGLE_BACKEND_OK;
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_probe(void)
{
    return devices().empty() ? fail(EAGLE_BACKEND_UNAVAILABLE, "no Metal device is available") : EAGLE_BACKEND_OK;
}

__attribute__((visibility("default"))) void eagle_backend_free(void* p) { std::free(p); }

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_capabilities(uint64_t* groups)
{
    if (groups == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "capabilities: null groups");
    *groups = EAGLE_BACKEND_CAP_EXEC | EAGLE_BACKEND_CAP_DEVICE | EAGLE_BACKEND_CAP_INTEROP;
    return EAGLE_BACKEND_OK;
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_device_types(int32_t* types, int32_t cap, int32_t* count)
{
    if (count == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "device_types: null count");
    if (types != nullptr && cap > 0)
        types[0] = 8;   // kDLMetal
    *count = 1;
    return EAGLE_BACKEND_OK;
}

// ---- exec, device, interop ------------------------------------------------------------------------------------

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_run_device(const struct eagle_backend_launch_desc* desc, int32_t* launched)
{
    if (desc == nullptr || launched == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "run_device: null desc or launched");
    const eagle_backend_launch_desc l = readDesc(desc);
    *launched = 0;
    if (l.function == 0)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "run_device: no function");
    if (const eagle_backend_status s = oneStream(l.stream); s != EAGLE_BACKEND_OK)
        return s;
    if (l.nparams > 0 && (l.param_kinds == nullptr || l.params == nullptr))
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "run_device: the metal backend binds each argument by kind; "
            "pass param_kinds (and param_sizes for the bytes)");
    if (l.count < 0 || static_cast<std::uint64_t>(l.count) > kMaxThreads)
        return tooMany(l.count);
    const auto* fn = reinterpret_cast<const Function*>(l.function);
    if (l.device >= 0 && l.device != fn->device)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "run_device: the function was loaded on device "
            + std::to_string(fn->device) + ", not " + std::to_string(l.device));
    if (l.count == 0)
        return EAGLE_BACKEND_OK;
    // resolve every argument before encoding, so a bad one is refused with nothing enqueued
    struct Bound { MTL::Buffer* buffer; std::uint64_t offset; const void* bytes; std::uint64_t size; };
    std::vector<Bound> bound(static_cast<std::size_t>(l.nparams));
    for (std::int64_t i = 0; i < l.nparams; ++i) {
        Bound& b = bound[static_cast<std::size_t>(i)];
        b = Bound { nullptr, 0, nullptr, 0 };
        if (l.param_kinds[i] == EAGLE_BACKEND_PARAM_BUFFER) {
            std::int32_t on = fn->device;
            if (l.params[i] != 0 && !find(l.params[i], b.buffer, b.offset, &on))
                return notOurs(("run_device: argument " + std::to_string(i) + ",").c_str(), l.params[i]);
            if (on != fn->device)
                return otherDevice("run_device: argument " + std::to_string(i), on, fn->device);
        } else if (l.param_kinds[i] == EAGLE_BACKEND_PARAM_BYTES) {
            if (l.param_sizes == nullptr || l.param_sizes[i] == 0 || l.params[i] == 0)
                return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "run_device: argument " + std::to_string(i)
                    + " is passed by value but has no bytes (param_sizes)");
            b.bytes = reinterpret_cast<const void*>(l.params[i]);
            b.size = l.param_sizes[i];
        } else {
            return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "run_device: argument " + std::to_string(i) + " has kind "
                + std::to_string(l.param_kinds[i]) + " (PARAM_BUFFER 0 or PARAM_BYTES 1)");
        }
    }
    const std::int64_t triple[3] = { l.base, l.count, l.n_samples };
    const eagle_backend_status s = submit(fn->device, [&](MTL::CommandBuffer* cmd) {
        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(fn->pso);
        NS::UInteger slot = 0;
        for (const Bound& b : bound) {
            if (b.bytes != nullptr)
                enc->setBytes(b.bytes, b.size, slot);
            else
                enc->setBuffer(b.buffer, b.offset, slot);
            ++slot;
        }
        for (const std::int64_t& v : triple)
            enc->setBytes(&v, sizeof v, slot++);
        dispatch(enc, fn->pso, static_cast<std::uint64_t>(l.count), l.block ? l.block : 256);
        enc->endEncoding();
        return EAGLE_BACKEND_OK;
    });
    if (s == EAGLE_BACKEND_OK)
        *launched = 1;
    return s;
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_device_props(int32_t device, struct eagle_backend_device_props* props)
{
    if (props == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "device_props: null props");
    const std::int32_t d = ordinal(device);
    if (d < 0)
        return ordinalStatus();
    MTL::Device* dev = devices()[static_cast<std::size_t>(d)].dev;
    struct eagle_backend_device_props mine {};
    mine.struct_size = sizeof mine;
    mine.device = d;
    std::snprintf(mine.name, sizeof mine.name, "%s", dev->name()->utf8String());
    mine.warp_size = 32;   // an Apple GPU's SIMD-group width
    mine.shared_mem_per_block = static_cast<std::int64_t>(dev->maxThreadgroupMemoryLength());
    mine.total_mem_bytes = static_cast<std::int64_t>(dev->recommendedMaxWorkingSetSize());
    mine.free_mem_bytes = std::max<std::int64_t>(0, mine.total_mem_bytes - static_cast<std::int64_t>(dev->currentAllocatedSize()));
    const std::uint32_t n = std::min<std::uint32_t>(props->struct_size, sizeof mine);
    std::memcpy(props, &mine, n);
    props->struct_size = n;
    return EAGLE_BACKEND_OK;
}

/// Metal has no stream codes to order: the producer's work is made complete before the consumer reads it.
__attribute__((visibility("default"))) eagle_backend_status eagle_backend_fence(int32_t dl_device_type, int32_t device_id, int64_t, int64_t)
{
    if (dl_device_type != 8)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "fence: DLPack device type " + std::to_string(dl_device_type)
            + " is not Metal (8)");
    const std::int32_t d = ordinal(device_id);
    return d < 0 ? ordinalStatus() : wait(d);
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_event_pool_created(int64_t* count)
{
    if (count != nullptr)
        *count = 0;   // no event pool: a fence waits
    return EAGLE_BACKEND_OK;
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_memset_device(uint64_t ptr, uint64_t bytes, uint64_t stream)
{
    if (const eagle_backend_status s = oneStream(stream); s != EAGLE_BACKEND_OK)
        return s;
    if (bytes == 0)
        return EAGLE_BACKEND_OK;
    MTL::Buffer* buf = nullptr;
    std::uint64_t off = 0;
    std::int32_t dev = 0;
    if (!find(ptr, buf, off, &dev))
        return notOurs("memset_device:", ptr);
    return submit(dev, [&](MTL::CommandBuffer* cmd) {
        MTL::BlitCommandEncoder* blit = cmd->blitCommandEncoder();
        blit->fillBuffer(buf, NS::Range(off, bytes), 0);
        blit->endEncoding();
        return EAGLE_BACKEND_OK;
    });
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_memcpy_device(uint64_t dst, uint64_t src, uint64_t bytes, uint64_t stream)
{
    if (const eagle_backend_status s = oneStream(stream); s != EAGLE_BACKEND_OK)
        return s;
    if (bytes == 0 || dst == src)
        return EAGLE_BACKEND_OK;
    MTL::Buffer *db = nullptr, *sb = nullptr;
    std::uint64_t doff = 0, soff = 0;
    std::int32_t dd = 0, sd = 0;
    if (!find(dst, db, doff, &dd))
        return notOurs("memcpy's destination", dst);
    if (!find(src, sb, soff, &sd))
        return notOurs("memcpy's source", src);
    if (dd != sd)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "memcpy: the two buffers are on devices " + std::to_string(sd)
            + " and " + std::to_string(dd) + "; copy through the host");
    return submit(dd, [&](MTL::CommandBuffer* cmd) {
        MTL::BlitCommandEncoder* blit = cmd->blitCommandEncoder();
        blit->copyFromBuffer(sb, soff, db, doff, bytes);
        blit->endEncoding();
        return EAGLE_BACKEND_OK;
    });
}

/// Unified memory: a host side is read or written by the host once the device side's work is done.
__attribute__((visibility("default"))) eagle_backend_status eagle_backend_memcpy(uint64_t dst, uint64_t src, uint64_t bytes, int32_t kind, uint64_t stream)
{
    if (const eagle_backend_status s = oneStream(stream); s != EAGLE_BACKEND_OK)
        return s;
    if (bytes == 0 || dst == src)
        return EAGLE_BACKEND_OK;
    MTL::Buffer* buf = nullptr;
    std::uint64_t off = 0;
    switch (kind) {
    case EAGLE_BACKEND_COPY_D2D:
        return eagle_backend_memcpy_device(dst, src, bytes, stream);
    case EAGLE_BACKEND_COPY_H2D:
        if (!find(dst, buf, off) || off + bytes > buf->length())
            return notOurs("memcpy's destination", dst);
        break;
    case EAGLE_BACKEND_COPY_D2H:
        if (!find(src, buf, off) || off + bytes > buf->length())
            return notOurs("memcpy's source", src);
        break;
    case EAGLE_BACKEND_COPY_H2H:
        break;
    default:
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "memcpy: direction " + std::to_string(kind));
    }
    if (const eagle_backend_status s = idleFor({ dst, src }); s != EAGLE_BACKEND_OK)
        return s;
    std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), bytes);
    return EAGLE_BACKEND_OK;
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_memcpy_strided(uint64_t dst, uint64_t dst_pitch, uint64_t src, uint64_t src_pitch,
    uint64_t width_bytes, uint64_t height, int32_t kind, uint64_t stream)
{
    if (const eagle_backend_status s = oneStream(stream); s != EAGLE_BACKEND_OK)
        return s;
    if (kind < EAGLE_BACKEND_COPY_H2D || kind > EAGLE_BACKEND_COPY_D2D)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "memcpy_strided: direction " + std::to_string(kind));
    if (width_bytes == 0 || height == 0)
        return EAGLE_BACKEND_OK;
    MTL::Buffer* buf = nullptr;
    std::uint64_t off = 0;
    if (kind != EAGLE_BACKEND_COPY_D2H && !find(dst, buf, off))
        return notOurs("memcpy_strided's destination", dst);
    if (kind != EAGLE_BACKEND_COPY_H2D && !find(src, buf, off))
        return notOurs("memcpy_strided's source", src);
    if (const eagle_backend_status s = idleFor({ dst, src }); s != EAGLE_BACKEND_OK)
        return s;
    for (std::uint64_t r = 0; r < height; ++r)
        std::memcpy(reinterpret_cast<void*>(dst + r * dst_pitch), reinterpret_cast<const void*>(src + r * src_pitch), width_bytes);
    return EAGLE_BACKEND_OK;
}

// ---- device scope ---------------------------------------------------------------------------------------------

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_device_count(int32_t* count)
{
    if (count == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "device_count: null count");
    *count = static_cast<int32_t>(devices().size());
    return EAGLE_BACKEND_OK;
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_set_device(int32_t device)
{
    if (device < 0)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "set_device: device " + std::to_string(device));
    const std::int32_t d = ordinal(device);
    if (d < 0)
        return ordinalStatus();
    g_current = d;
    return EAGLE_BACKEND_OK;
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_get_device(int32_t* device)
{
    if (device == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "get_device: null device");
    *device = g_current;
    return EAGLE_BACKEND_OK;
}

/// A launch error is a failed command buffer: report the device's last one if it failed, without waiting.
__attribute__((visibility("default"))) eagle_backend_status eagle_backend_launch_status(int32_t device)
{
    const std::int32_t d = ordinal(device);
    if (d < 0)
        return ordinalStatus();
    return takeFailure(d, lastOf(d));
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_device_synchronize(int32_t device)
{
    const std::int32_t d = ordinal(device);
    return d < 0 ? ordinalStatus() : wait(d);
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_stream_sync(int32_t device, uint64_t stream)
{
    if (const eagle_backend_status s = oneStream(stream); s != EAGLE_BACKEND_OK)
        return s;
    return eagle_backend_device_synchronize(device);
}

// ---- modules --------------------------------------------------------------------------------------------------

/// Compile MSL source (the bundle's ``msl`` artifact) for @p device: the module handle goes to ``*module``.
__attribute__((visibility("default"))) eagle_backend_status eagle_backend_module_load(const void* image, uint64_t bytes, int32_t device, uint64_t* module)
{
    if (image == nullptr || module == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "module_load: null image or module");
    const std::int32_t d = ordinal(device);
    if (d < 0)
        return ordinalStatus();
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    const std::string source(static_cast<const char*>(image), bytes);
    MTL::CompileOptions* opts = safeOptions();
    NS::Error* err = nullptr;
    MTL::Library* lib = devices()[static_cast<std::size_t>(d)].dev->newLibrary(
        NS::String::string(source.c_str(), NS::UTF8StringEncoding), opts, &err);
    opts->release();
    eagle_backend_status status = EAGLE_BACKEND_OK;
    if (lib == nullptr)
        status = fail(EAGLE_BACKEND_INVALID_ARGUMENT, "the MSL source did not compile: " + errorsOnly(describe(err)));
    else
        *module = reinterpret_cast<std::uint64_t>(new Module { lib, d, {} });
    pool->release();
    return status;
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_module_function(uint64_t module, const char* name, uint64_t* function)
{
    if (module == 0 || name == nullptr || function == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "module_function: null module, name or function");
    auto* m = reinterpret_cast<Module*>(module);
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    eagle_backend_status status = EAGLE_BACKEND_OK;
    MTL::Function* fn = m->lib->newFunction(NS::String::string(name, NS::UTF8StringEncoding));
    if (fn == nullptr) {
        status = fail(EAGLE_BACKEND_INVALID_ARGUMENT, std::string("the module has no kernel '") + name + "'");
    } else {
        NS::Error* err = nullptr;
        MTL::ComputePipelineState* pso = devices()[static_cast<std::size_t>(m->device)].dev->newComputePipelineState(fn, &err);
        fn->release();
        if (pso == nullptr) {
            status = fail(EAGLE_BACKEND_ERROR, std::string("kernel '") + name + "' has no pipeline: " + describe(err));
        } else {
            auto* f = new Function { pso, m->device };
            m->functions.push_back(f);
            *function = reinterpret_cast<std::uint64_t>(f);
        }
    }
    pool->release();
    return status;
}

__attribute__((visibility("default"))) void eagle_backend_module_release(uint64_t module, int32_t)
{
    if (module == 0)
        return;
    auto* m = reinterpret_cast<Module*>(module);
    for (Function* f : m->functions) {
        f->pso->release();   // a command buffer still running it holds its own reference
        delete f;
    }
    m->lib->release();
    delete m;
}

// ---- cell ops, memory -----------------------------------------------------------------------------------------

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_cell_op(const struct eagle_backend_cell_op_desc* desc)
{
    if (desc == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "cell_op: null desc");
    const eagle_backend_cell_op_desc c = readDesc(desc);
    if (const eagle_backend_status s = oneStream(c.stream); s != EAGLE_BACKEND_OK)
        return s;
    const std::int32_t d = ordinal(c.device);
    if (d < 0)
        return ordinalStatus();
    if (c.n < 0 || static_cast<std::uint64_t>(c.n) > kMaxThreads)
        return tooMany(c.n);
    switch (c.op) {
    case EAGLE_BACKEND_CELL_FILL:
        return c.n == 0 ? EAGLE_BACKEND_OK : cellFill(d, c);
    case EAGLE_BACKEND_CELL_CAST:
        return c.n == 0 ? EAGLE_BACKEND_OK : cellCast(d, c);
    case EAGLE_BACKEND_CELL_CONTIGUOUS_GATHER:
        return c.n == 0 ? EAGLE_BACKEND_OK : cellStrided(d, c, true);
    case EAGLE_BACKEND_CELL_STRIDED_COPY:
        return c.n == 0 ? EAGLE_BACKEND_OK : cellStrided(d, c, false);
    default:
        return fail(EAGLE_BACKEND_UNSUPPORTED, "the metal backend does not provide cell op " + std::to_string(c.op)
            + " (it runs FILL, CAST, CONTIGUOUS_GATHER and STRIDED_COPY)");
    }
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_mem_alloc(int32_t kind, int32_t device, uint64_t bytes, uint64_t stream,
    uint64_t* chunk, uint64_t* ptr)
{
    if (chunk == nullptr || ptr == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "mem_alloc: null chunk or ptr");
    *chunk = *ptr = 0;
    if (kind == EAGLE_BACKEND_MEM_PINNED)
        return fail(EAGLE_BACKEND_UNSUPPORTED, "the metal backend has no pinned memory: a Metal buffer is already "
            "shared with the host");
    if (kind != EAGLE_BACKEND_MEM_DEVICE)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "mem_alloc: kind " + std::to_string(kind));
    if (const eagle_backend_status s = oneStream(stream); s != EAGLE_BACKEND_OK)
        return s;
    const std::int32_t d = ordinal(device);
    if (d < 0)
        return ordinalStatus();
    if (bytes == 0)
        return EAGLE_BACKEND_OK;
    MTL::Buffer* buf = devices()[static_cast<std::size_t>(d)].dev->newBuffer(bytes, MTL::ResourceStorageModeShared);
    if (buf == nullptr)
        return fail(EAGLE_BACKEND_ERROR, "out of memory: a " + std::to_string(bytes) + "-byte buffer on device "
            + std::to_string(d));
    const auto base = reinterpret_cast<std::uint64_t>(buf->contents());
    {
        std::lock_guard<std::mutex> lock(state().m);
        state().allocations[base] = Allocation { buf, bytes, d };
    }
    *chunk = *ptr = base;
    return EAGLE_BACKEND_OK;
}

/// Free @p chunk: a command buffer that still uses the buffer holds its own reference, so this never waits.
__attribute__((visibility("default"))) void eagle_backend_mem_release(uint64_t chunk)
{
    if (chunk == 0)
        return;
    MTL::Buffer* buf = nullptr;
    {
        std::lock_guard<std::mutex> lock(state().m);
        auto it = state().allocations.find(chunk);
        if (it == state().allocations.end())
            return;
        buf = it->second.buffer;
        state().allocations.erase(it);
    }
    buf->release();
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_mem_drain(int64_t* left)
{
    if (left != nullptr)
        *left = 0;   // nothing is ever deferred (no capture)
    return EAGLE_BACKEND_OK;
}

__attribute__((visibility("default"))) eagle_backend_status eagle_backend_pointer_device(uint64_t ptr, int32_t* device)
{
    if (device == nullptr)
        return fail(EAGLE_BACKEND_INVALID_ARGUMENT, "pointer_device: null device");
    MTL::Buffer* buf = nullptr;
    std::uint64_t off = 0;
    std::int32_t d = -1;
    *device = find(ptr, buf, off, &d) ? d : -1;
    return EAGLE_BACKEND_OK;
}

}  // extern "C"
