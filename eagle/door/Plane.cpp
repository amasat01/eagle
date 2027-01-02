// SPDX-License-Identifier: Apache-2.0

// Planes: DLPack tensors taken by eagle, reference-counted; the producer's
// deleter runs exactly once, when the last reference drops. A device context
// also takes kDLCUDA tensors of its own device.
#include "eagle/door/Context.h"
#include "eagle/door/device/Seam.h"

#include <aether/aether.h>
#include <aether/emulated.h>

#include <cstring>
#include <memory>
#include <thread>
#include <utility>

namespace eagle {
namespace door {

namespace {

/** @brief The dtypes a host plane may carry: float64/32, int64/32/16/8, uint64 (an emulated cell)/32/16/8, bool (int8: the status plane of eg_run_events). */
bool known_dtype(const DLDataType& t) {
    if (t.lanes != 1) return false;
    switch (t.code) {
        case kDLFloat: return t.bits == 64 || t.bits == 32;
        case kDLInt: return t.bits == 64 || t.bits == 32 || t.bits == 16 || t.bits == 8;
        case kDLUInt: return t.bits == 128 || t.bits == 64 || t.bits == 32 || t.bits == 16 || t.bits == 8;    // 128: an emulated partial sum
        case kDLBool: return t.bits == 8;
        default: return false;
    }
}

/** @brief The element count of a plane of @p ndim extents @p shape of @p dtype,
 * refused as @p who when the count or its byte size does not fit a signed
 * 64-bit integer: every later size product of the plane (elements, bytes) is
 * then exact. A negative extent is refused first. */
std::int64_t checked_elements(const std::int64_t* shape, int ndim,
    const DLDataType& dtype, const std::string& who)
{
    std::int64_t elements = 1;
    for (int i = 0; i < ndim; ++i) {
        if (shape[i] < 0)
            refuse(EG_BAD_REQUEST,
                who + ": shape[" + std::to_string(i) + "] is negative");
        if (__builtin_mul_overflow(elements, shape[i], &elements))
            refuse(EG_BAD_REQUEST, who + ": the size overflows");
    }
    std::int64_t bytes = 0;
    if (__builtin_mul_overflow(
            elements, static_cast<std::int64_t>(dtype.bits / 8), &bytes))
        refuse(EG_BAD_REQUEST, who + ": the size overflows");
    return elements;
}

}  // namespace

/** @brief Writes the cell of @p x at @p out; a value the precision cannot hold is refused with aether's reason, after
 * @p what. */
void emulated_cell(double x, const std::string& what, void* out)
{
    try {
        const aether::emulated::Cell cell = aether::emulated::pack(x, what.c_str());
        std::memcpy(out, &cell, sizeof cell);
    } catch (const aether::Error& e) {
        refuse(EG_BAD_REQUEST, e.what());
    }
}

namespace {
bool exported_by(const Context& ctx, const DLManagedTensorVersioned* tensor);
void wrap_own_export(
    Context& ctx, DLManagedTensorVersioned* tensor, eg_plane** out);
}  // namespace

/** @brief eg_plane_wrap: check the tensor, then take ownership of it. */
void plane_wrap(Context& ctx, DLManagedTensorVersioned* tensor, eg_plane** out)
{
    if (out == nullptr) refuse(EG_BAD_REQUEST, "eg_plane_wrap: out is NULL");
    *out = nullptr;
    if (tensor == nullptr) refuse(EG_BAD_REQUEST, "eg_plane_wrap: tensor is NULL");
    if (tensor->version.major != DLPACK_MAJOR_VERSION)
        refuse(EG_NOT_WRITTEN, "eg_plane_wrap: DLPack major " + std::to_string(tensor->version.major) +
               " (this eagle reads major " + std::to_string(DLPACK_MAJOR_VERSION) + ")");
    if (exported_by(ctx, tensor)) {
        wrap_own_export(ctx, tensor, out);
        return;
    }
    const DLTensor& t = tensor->dl_tensor;
    // Page-locked host memory made elsewhere is host memory on any context.
    const bool pinned = t.device.device_type == kDLCUDAHost;
    if (t.device.device_type == kDLCUDA && ctx.dev.ordinal >= 0) {
        if (t.device.device_id != ctx.dev.ordinal)
            refuse(EG_BAD_REQUEST, "eg_plane_wrap: a kDLCUDA plane of device " + std::to_string(t.device.device_id) +
                   " on the context of device " + std::to_string(ctx.dev.ordinal));
    } else if (t.device.device_type != kDLCPU && !pinned) {
        const char* takes = ctx.dev.ordinal >= 0
            ? " (planes are kDLCPU, kDLCUDAHost or kDLCUDA)"
            : " on a host-only context (host planes are kDLCPU or kDLCUDAHost)";
        refuse(EG_NOT_WRITTEN,
            "eg_plane_wrap: device type " + std::to_string(t.device.device_type)
                + takes);
    } else if (t.device.device_id != 0) {
        refuse(EG_BAD_REQUEST,
            std::string("eg_plane_wrap: a ") + (pinned ? "kDLCUDAHost" : "kDLCPU") + " plane of device "
                + std::to_string(t.device.device_id)
                + ": host memory has one member, 0");
    }
    if (!known_dtype(t.dtype))
        refuse(EG_NOT_WRITTEN, "eg_plane_wrap: dtype (code " + std::to_string(t.dtype.code) +
               ", bits " + std::to_string(t.dtype.bits) + ", lanes " +
               std::to_string(t.dtype.lanes) + ") is not one eagle runs");
    if (t.ndim < 0 || (t.ndim > 0 && t.shape == nullptr))
        refuse(EG_BAD_REQUEST, "eg_plane_wrap: ndim " + std::to_string(t.ndim) + " without a shape");
    const std::int64_t size
        = checked_elements(t.shape, t.ndim, t.dtype, "eg_plane_wrap");
    if (t.data == nullptr && size != 0)
        refuse(EG_BAD_REQUEST, "eg_plane_wrap: null data with " + std::to_string(size) + " elements");
    auto* plane = new eg_plane_s;
    plane->ctx = &ctx;
    plane->tensor = tensor;
    plane->pinned = pinned;
    if (pinned) tensor->dl_tensor.device.device_type = kDLCPU;    // as a plane eagle made: the tensor says kDLCPU, an export kDLCUDAHost
    try {
        ctx.planes.insert(plane);
    } catch (...) {
        delete plane;
        throw;
    }
    *out = plane;
}

namespace {
/** @brief The memory of a plane eagle made: the tensor, its shape and its bytes. */
struct Made {
    DLManagedTensorVersioned managed{};
    std::vector<std::int64_t> shape;
    std::unique_ptr<unsigned char[]> bytes;   ///< host planes
    Context* device = nullptr; ///< device and pinned planes: the context that
                               ///< allocated ``managed.dl_tensor.data``
    bool pinned = false;
    ~Made() {
        if (device == nullptr) return;
        if (pinned) pinned_free(*device, managed.dl_tensor.data);
        else device_free(*device, managed.dl_tensor.data);
    }
};

/** @brief The deleter of a plane eagle made. */
void made_release(DLManagedTensorVersioned* tensor) { delete static_cast<Made*>(tensor->manager_ctx); }
}  // namespace

/** @brief A plane of @p shape that eagle owns, zeroed when @p zero: in host memory, in page-locked host memory (@p pinned,
 *  which a plane reports as kDLCPU and an export as kDLCUDAHost) or (@p device) in the context's device memory
 *  (one reference, the caller's to release). */
eg_plane_s* make_plane(Context& ctx, const DLDataType& dtype,
    std::vector<std::int64_t> shape, bool device, bool pinned, bool zero)
{
    auto made = std::make_unique<Made>();
    std::int64_t n = 1;
    for (std::int64_t e : shape) n *= e;
    made->shape = std::move(shape);
    const std::size_t size = static_cast<std::size_t>(n) * (dtype.bits / 8);
    DLManagedTensorVersioned& m = made->managed;
    if (device) {
        m.dl_tensor.data = size != 0 ? device_alloc(ctx, size, zero) : nullptr;
        made->device = &ctx;     // after the allocation: a failed one has nothing to free
        m.dl_tensor.device.device_type = kDLCUDA;
        m.dl_tensor.device.device_id = ctx.dev.ordinal;
    } else if (pinned) {
        m.dl_tensor.data = size != 0 ? pinned_alloc(ctx, size, zero) : nullptr;
        made->device = &ctx;
        made->pinned = true;
        m.dl_tensor.device.device_type = kDLCPU;
    } else {
        made->bytes = std::make_unique_for_overwrite<unsigned char[]>(size);
        if (zero) std::memset(made->bytes.get(), 0, size);
        m.dl_tensor.data = made->bytes.get();
        m.dl_tensor.device.device_type = kDLCPU;
    }
    m.version.major = DLPACK_MAJOR_VERSION;
    m.version.minor = DLPACK_MINOR_VERSION;
    m.manager_ctx = made.get();
    m.deleter = made_release;
    m.dl_tensor.ndim = static_cast<int>(made->shape.size());
    m.dl_tensor.dtype = dtype;
    m.dl_tensor.shape = made->shape.data();
    eg_plane* plane = nullptr;
    plane_wrap(ctx, &m, &plane);
    made.release();
    plane->pinned = pinned;
    return plane;
}

/** @brief eg_plane_new: check the request, then make the plane through make_plane (the allocator eagle's own planes use). */
void plane_new(Context& ctx, const eg_plane_desc* desc, eg_plane** out)
{
    if (out == nullptr) refuse(EG_BAD_REQUEST, "eg_plane_new: out is NULL");
    *out = nullptr;
    const eg_plane_desc d = read_input(desc, "eg_plane_desc");
    if ((d.flags & ~EG_PLANE_ZERO) != 0)
        refuse(EG_BAD_REQUEST, "eg_plane_new: unknown flag bits " + std::to_string(d.flags & ~EG_PLANE_ZERO));
    if (d.kind != EG_MEM_HOST && d.kind != EG_MEM_PINNED && d.kind != EG_MEM_DEVICE)
        refuse(EG_BAD_REQUEST, "eg_plane_new: unknown kind " + std::to_string(d.kind));
    const std::int32_t asked  = d.device;
    const std::int32_t member = member_id(ctx);
    if (asked != EG_DEVICE_DEFAULT && asked != member)
        refuse(EG_BAD_REQUEST,
            "eg_plane_desc.device " + std::to_string(asked)
                + (ctx.dev.ordinal < 0
                        ? ": host-only context: it has one member, device 0"
                        : ": this context's only member is device "
                            + std::to_string(member)));
    if (d.kind != EG_MEM_HOST && ctx.dev.ordinal < 0)
        refuse(EG_NOT_WRITTEN, std::string("eg_plane_new: ") + (d.kind == EG_MEM_PINNED ? "PINNED" : "DEVICE") +
               " memory on a host-only context (make the context with EG_CTX_DEVICE)");
    const DLDataType dtype{ static_cast<std::uint8_t>(d.dtype_code), static_cast<std::uint8_t>(d.dtype_bits), 1 };
    if (d.dtype_code > 255 || d.dtype_bits > 255 || !known_dtype(dtype))
        refuse(EG_NOT_WRITTEN, "eg_plane_new: dtype (code " + std::to_string(d.dtype_code) + ", bits " + std::to_string(d.dtype_bits) +
               ") is not one eagle runs");
    if (d.ndim < 0 || (d.ndim > 0 && d.shape == nullptr))
        refuse(EG_BAD_REQUEST, "eg_plane_new: ndim " + std::to_string(d.ndim) + " without a shape");
    std::vector<std::int64_t> shape(d.shape, d.shape + d.ndim);
    checked_elements(shape.data(), d.ndim, dtype, "eg_plane_new");
    device_quiet(ctx, "eg_plane_new", EG_BAD_REQUEST, "a plane's memory is allocated outside the capture; make it first");
    *out = make_plane(ctx, dtype, std::move(shape), d.kind == EG_MEM_DEVICE, d.kind == EG_MEM_PINNED, (d.flags & EG_PLANE_ZERO) != 0);
}

namespace {
/** @brief An exported plane: the DLPack tensor handed to the consumer and the reference it keeps on the plane. */
struct Export {
    DLManagedTensorVersioned managed{};
    Context* ctx      = nullptr;
    eg_plane_s* plane = nullptr;
};

/** @brief The consumer's release: wait for a call in progress on the context, drop the plane's reference, free the export.
 *  The plane's deleter, if this was its last reference, runs after the unlock (``Hold``). The last access to the context is
 *  the unlock, so a context freed right after is not touched. */
void export_release(DLManagedTensorVersioned* tensor) {
    auto* e = static_cast<Export*>(tensor->manager_ctx);
    Context& ctx = *e->ctx;
    Hold hold(ctx);
    --ctx.exports;
    try {
        plane_release(ctx, e->plane);
    } catch (...) {
    }
    const bool last = ctx.closed && ctx.exports == 0;
    hold.release();
    delete e;
    if (!last) return;
    try {
        ctx_free_all(ctx);
    } catch (...) {
    }
    std::exchange(ctx.owed, Owed{}).run();    // no call holds a closed context's lock: nothing is owed under it
    ctx_delete(ctx);
}

/** @brief Whether @p tensor is an export (eg_plane_dlpack) of @p ctx. */
bool exported_by(const Context& ctx, const DLManagedTensorVersioned* tensor)
{
    return tensor->deleter == export_release && static_cast<const Export*>(tensor->manager_ctx)->ctx == &ctx;
}

/** @brief A new handle on the plane @p tensor exports: the export's reference passes to the handle and the export is released
 *  here, inside the call that holds @p ctx. Held as a foreign tensor, its release would wait on that very context. */
void wrap_own_export(
    Context& ctx, DLManagedTensorVersioned* tensor, eg_plane** out)
{
    auto* e = static_cast<Export*>(tensor->manager_ctx);
    auto plane = std::make_unique<eg_plane_s>();
    plane->ctx = &ctx;
    plane->tensor = e->plane->tensor;
    plane->pinned = e->plane->pinned;
    plane->source = e->plane;
    ctx.planes.insert(plane.get());
    --ctx.exports;
    delete e;
    *out = plane.release();
}
}  // namespace

/** @brief eg_plane_dlpack: a DLPack tensor over the plane's memory that keeps the plane alive until the consumer releases it. */
void plane_dlpack(
    Context& ctx, eg_plane_s* plane, DLManagedTensorVersioned** out)
{
    if (out == nullptr) refuse(EG_BAD_REQUEST, "eg_plane_dlpack: out is NULL");
    *out = nullptr;
    check_handle(ctx.planes, plane, "plane");
    auto e = std::make_unique<Export>();
    e->ctx = &ctx;
    e->plane = plane;
    e->managed = *plane->tensor;
    e->managed.manager_ctx = e.get();
    e->managed.deleter = export_release;
    if (plane->pinned) {
        e->managed.dl_tensor.device.device_type = kDLCUDAHost;
        e->managed.dl_tensor.device.device_id = 0;
    }
    ++plane->refs;
    ++ctx.exports;
    *out = &e.release()->managed;
}

/** @brief Whether @p op runs on device planes: the planes of @p ctx among @p
 * planes are all device planes (true) or all host planes (false). A mix, or a
 * device plane on a host-only context, is refused, and so are device planes of
 * two members unless @p across_members (a transfer is the one node that takes
 * two) (handles not of @p ctx are left to @p op's own checks). */
bool device_planes(const Context& ctx, const char* op,
    std::initializer_list<const eg_plane_s*> planes, bool across_members)
{
    int device = 0, host = 0;
    const DLDevice* member
        = nullptr; // the first device plane's member: another one among the
                   // rest is a node over two devices
    for (const eg_plane_s* p : planes) {
        if (ctx.planes.count(const_cast<eg_plane_s*>(p)) == 0)
            continue;
        const DLDevice& where = p->tensor->dl_tensor.device;
        (where.device_type == kDLCPU ? host : device) += 1;
        if (where.device_type == kDLCPU)
            continue;
        if (member == nullptr)
            member = &where;
        else if (!across_members && where.device_id != member->device_id)
            refuse(EG_BAD_REQUEST,
                std::string(op) + ": the planes are on devices "
                    + std::to_string(member->device_id) + " and "
                    + std::to_string(where.device_id)
                    + "; a node runs on the device of its planes, copy one "
                      "with eg_copy");
    }
    if (device > 0 && host > 0) refuse(EG_BAD_REQUEST, std::string(op) + ": the planes are on both sides; one operation runs on one side");
    if (device > 0 && ctx.dev.ordinal < 0)
        refuse(EG_NOT_WRITTEN, std::string(op) + " of a device plane on a host-only context is not written in this build of the door");
    return device > 0;
}

bool planes_cross_sides(
    const Context& ctx, const eg_plane_s* src, const eg_plane_s* dst)
{
    const auto on_host = [&](const eg_plane_s* p) { return p->tensor->dl_tensor.device.device_type == kDLCPU; };
    if (ctx.planes.count(const_cast<eg_plane_s*>(src)) == 0 || ctx.planes.count(const_cast<eg_plane_s*>(dst)) == 0) return false;
    return on_host(src) != on_host(dst);
}

/** @brief End @p plane, which has left the context's set: the memory of a plane eagle made is freed here, under the context's
 *  lock (its device frees read the state other threads' calls change) and while the context still has its device; a caller's
 *  tensor owes its deleter, which runs when the call has released that lock (``Context::lock``). */
void plane_end(Context& ctx, eg_plane_s* plane)
{
    DLManagedTensorVersioned* const tensor = plane->tensor;
    if (tensor != nullptr && tensor->deleter != nullptr && tensor->deleter != made_release) {
        ctx.owed.add(plane);
        return;
    }
    if (tensor != nullptr && tensor->deleter != nullptr) tensor->deleter(tensor);
    delete plane;
}

/** @brief Drop one reference to @p plane; the last one ends it (``plane_end``). */
void plane_release(Context& ctx, eg_plane_s* plane)
{
    if (--plane->refs > 0) return;
    ctx.planes.erase(plane);
    eg_plane_s* source = plane->source;
    if (source != nullptr) {
        delete plane;
        plane_release(ctx, source);
    } else {
        plane_end(ctx, plane);
    }
}

/** @brief eg_emulated_layout: the facade's widths. */
void emulated_layout(Context&, std::uint32_t* cell_bytes, std::uint32_t* partial_bytes)
{
    if (cell_bytes == nullptr || partial_bytes == nullptr)
        refuse(EG_BAD_REQUEST, std::string("eg_emulated_layout: ") + (cell_bytes == nullptr ? "cell_bytes" : "partial_bytes") + " is NULL");
    *cell_bytes    = aether::emulated::cell_bytes;
    *partial_bytes = aether::emulated::partial_bytes;
}

namespace {

/** @brief Refuses a buffer of @p bytes that is not @p n cells, naming the entry and the buffer: a short one would be
 *  overrun, a long one means the caller sized it from another width. */
void check_cells(const char* entry, const char* buffer, std::uint64_t bytes, std::uint64_t n)
{
    constexpr std::uint64_t width = aether::emulated::cell_bytes;
    if (n > UINT64_MAX / width || bytes != n * width)
        refuse(EG_BAD_REQUEST, std::string(entry) + ": " + buffer + " holds " + std::to_string(bytes) + " bytes, " + std::to_string(n) +
                                   (n == 1 ? " cell needs " : " cells need ") +
                                   (n > UINT64_MAX / width ? "more than 2^64" : std::to_string(n * width)));
}

}  // namespace

/** @brief eg_emulated_pack: stops at the first value the precision cannot hold; @p out is then undefined. */
void emulated_pack(Context&, const double* in, std::uint64_t n, void* out, std::uint64_t out_bytes)
{
    check_cells("eg_emulated_pack", "out", out_bytes, n);
    if (n > 0 && (in == nullptr || out == nullptr))
        refuse(EG_BAD_REQUEST, std::string("eg_emulated_pack: ") + (in == nullptr ? "in" : "out") + " is NULL with n > 0");
    for (std::uint64_t i = 0; i < n; ++i)
        emulated_cell(in[i], "eg_emulated_pack: element " + std::to_string(i), static_cast<char*>(out) + i * aether::emulated::cell_bytes);
}

/** @brief eg_emulated_unpack: every cell decodes, so only the length and NULL are refused. */
void emulated_unpack(Context&, const void* in, std::uint64_t in_bytes, double* out, std::uint64_t n)
{
    check_cells("eg_emulated_unpack", "in", in_bytes, n);
    if (n > 0 && (in == nullptr || out == nullptr))
        refuse(EG_BAD_REQUEST, std::string("eg_emulated_unpack: ") + (in == nullptr ? "in" : "out") + " is NULL with n > 0");
    for (std::uint64_t i = 0; i < n; ++i) {
        aether::emulated::Cell cell;
        std::memcpy(&cell, static_cast<const char*>(in) + i * aether::emulated::cell_bytes, sizeof cell);
        out[i] = aether::emulated::unpack(cell);
    }
}

/** @brief eg_emulated_pack_scalar: one value; @p out is untouched on a refusal. */
void emulated_pack_scalar(Context&, double x, void* out, std::uint64_t out_bytes)
{
    check_cells("eg_emulated_pack_scalar", "out", out_bytes, 1);
    if (out == nullptr) refuse(EG_BAD_REQUEST, "eg_emulated_pack_scalar: out is NULL");
    emulated_cell(x, "eg_emulated_pack_scalar", out);
}

}  // namespace door
}  // namespace eagle
