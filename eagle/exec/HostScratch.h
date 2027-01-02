// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// `eagle::exec::HostScratch` -- the scratch a host thread holds for the
// generated host bodies it runs.
//
// A generated host function keeps its working rows (per-sample rows, factor
// work, wide values) in a buffer the runtime hands it as its fifth argument,
// never on its stack. The runtime owns the memory:
//  - one buffer per thread per LAUNCH DEPTH: a launch on a thread opens depth
//    d, the number of launches already open on that thread, and uses buffer d.
//    A launch nested inside a body (a callback that launches a wider unit) gets
//    a buffer of its own, so the buffer of an open launch is never remapped;
//  - a buffer grows when its depth opens short, before any body runs; growth
//    maps the new region and only then releases the old, so a failed growth
//    keeps the old buffer and the launch fails by name before running a body;
//  - every buffer is one anonymous private mapping, page aligned (so at least
//    `kHostScratchAlign` aligned, and no cache line is shared between
//    threads); mapping touches no page, so each page is first touched by the
//    thread that uses it;
//  - buffers live as long as their thread and are never shrunk: a later launch
//    at the same depth reuses one with one compare.
// There is no ceiling: any size is tried, and a mapping the system refuses is
// reported to the caller. A mapping the system grants promises address space
// only: its memory is taken page by page at first write, and how the system
// answers when it runs short then is the system's.
#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

namespace eagle {
namespace exec {

/** @brief A generated host body: the packed parameters, the tile's triple, and
 *  the scratch of the calling thread (at least the unit's
 *  `host_scratch_bytes`, aligned to `kHostScratchAlign`, used by no other body
 *  during the call; its contents on entry are unspecified). */
using HostBody = void (*)(void* const* params, std::int64_t base,
    std::int64_t count, std::int64_t nSamples, void* scratch);

/** @brief The alignment of every host scratch buffer (bytes). */
inline constexpr std::size_t kHostScratchAlign = 64;

/** @brief The unit fact a host target states: the scratch bytes one host
 *  thread needs for it. */
inline constexpr const char* kHostScratchFact = "host_scratch_bytes";

/** @brief The unit fact a host target states: the sum of the frames of every
 *  function of the unit's object, a bound of the stack a call into the unit
 *  takes (bytes). */
inline constexpr const char* kHostStackFact = "host_stack_bytes";

/** @brief The stack every pool worker is created with (bytes). */
inline constexpr std::size_t kHostWorkerStackBytes = std::size_t{ 8 } << 20;

/** @brief The stack a host launch keeps beyond its functions' stack, for the
 *  maths library and the runtime under them (bytes). */
inline constexpr std::size_t kHostStackReserve = std::size_t{ 64 } << 10;

/** @brief The stack of one thread: its lowest usable address and its size. */
struct HostThreadStack {
    /** @brief Lowest address a thread may use of its stack. */
    std::uintptr_t lowest = 0;
    /** @brief Size in bytes of that stack. */
    std::size_t bytes     = 0;
};

/** @brief The stack of the calling thread, asked of the system once per thread
 *  (its bounds never move). Both systems report the stack a thread may use,
 *  without the guard page below it; `bytes` is 0 when the system did not
 *  answer. */
inline const HostThreadStack& hostThreadStack()
{
    thread_local const HostThreadStack stack = [] {
        HostThreadStack own;
#if defined(__APPLE__)
        const auto top = reinterpret_cast<std::uintptr_t>(
            pthread_get_stackaddr_np(pthread_self()));
        own.bytes  = pthread_get_stacksize_np(pthread_self());
        own.lowest = top - own.bytes;
#elif defined(__linux__)
        pthread_attr_t attr;
        if (pthread_getattr_np(pthread_self(), &attr) == 0) {
            void* lowest = nullptr;
            if (pthread_attr_getstack(&attr, &lowest, &own.bytes) == 0)
                own.lowest = reinterpret_cast<std::uintptr_t>(lowest);
            pthread_attr_destroy(&attr);
        }
#else
#error "eagle measures a host thread's stack on Linux and macOS only"
#endif
        return own;
    }();
    return stack;
}

/** @brief The stack left below the caller's frame on the calling thread
 *  (bytes). 0 means it could not be measured: the system did not say where
 *  the thread's stack lies, or the frame is outside it (a signal handler on an
 *  alternate stack, a context on a block of its own). A frame that runs on its
 *  thread's stack always has some left, so 0 is never a measure. The thread's
 *  bounds are asked of the system once, at its first measure; after that an
 *  answer makes no system call.
 *
 *  Three callers are outside this promise: their answer can be far above the
 *  stack they really have, so a launch they make may run short of stack
 *  instead of being refused.
 *  - A signal handler running on an alternate signal stack that lies inside
 *    the thread's own stack (for example a local array of the thread).
 *  - A context switched to (`swapcontext`) on a block that lies inside the
 *    thread's own stack.
 *  - The main thread, after the process lowers its stack limit
 *    (`setrlimit(RLIMIT_STACK)`) below what it was at the thread's first
 *    measure (its first host launch). */
inline std::size_t hostStackLeft()
{
    const auto here
        = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0));
    const HostThreadStack& stack = hostThreadStack();
    const bool inside            = stack.bytes != 0 && here > stack.lowest
        && here - stack.lowest <= stack.bytes;
    return inside ? here - stack.lowest : 0;
}

/** @brief The words of a launch whose caller's thread cannot hold @p needed
 *  bytes of stack, having @p left (0: not measured), for the unit or table
 *  @p what. */
inline std::string hostStackWords(
    const std::string& what, std::size_t needed, std::size_t left)
{
    const std::string has = left == 0
        ? "this thread's stack could not be measured (the call runs outside "
          "the stack the system states for its thread)"
        : "this thread has " + std::to_string(left) + " left";
    return what + ": its host functions need " + std::to_string(needed)
        + " bytes of stack and " + has
        + "; launch it from a thread with more stack";
}

/** @brief The calling thread's stack left cannot hold what a launch needs; no
 *  body of that launch ran. */
struct HostStackRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/** @brief A host thread could not reserve the scratch a launch needs; no body
 *  of that launch ran. */
struct HostScratchShort : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/** @brief One scratch buffer: a single anonymous private mapping that only
 *  grows. Move-only; unmapped when destroyed. */
class HostScratchBuffer {
public:
    /** @brief An empty buffer with no mapping. */
    HostScratchBuffer()                                    = default;
    /** @brief Copying is forbidden: a buffer owns its mapping. */
    HostScratchBuffer(const HostScratchBuffer&)            = delete;
    /** @brief Copy assignment is forbidden: a buffer owns its mapping. */
    HostScratchBuffer& operator=(const HostScratchBuffer&) = delete;
    /** @brief Takes over the mapping of @p other, which is left empty. */
    HostScratchBuffer(HostScratchBuffer&& other) noexcept
        : base_(std::exchange(other.base_, nullptr))
        , bytes_(std::exchange(other.bytes_, 0))
    {
    }
    /**
     * @brief Unmaps this buffer's mapping, then takes over the one of @p
     *        other, which is left empty.
     */
    HostScratchBuffer& operator=(HostScratchBuffer&& other) noexcept
    {
        if (this != &other) {
            release();
            base_  = std::exchange(other.base_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0);
        }
        return *this;
    }
    /** @brief Unmaps the mapping if there is one. */
    ~HostScratchBuffer() { release(); }

    /** @brief Make the buffer at least @p bytes long. A buffer that holds them
     *  already is kept as it is. Otherwise a new mapping is made first and the
     *  old one released after; when the new one cannot be made the old buffer
     *  stays as it was and the answer is false. */
    bool reserve(std::size_t bytes)
    {
        if (bytes <= bytes_)
            return true;
        const std::size_t page
            = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
        if (bytes > SIZE_MAX - page)
            return false;
        const std::size_t mapped = (bytes + page - 1) / page * page;
        void* fresh = ::mmap(nullptr, mapped, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON, -1, 0);
        if (fresh == MAP_FAILED)
            return false;
        release();
        base_  = fresh;
        bytes_ = mapped;
        return true;
    }

    /** @brief The first byte; null while nothing is mapped. */
    void* base() const { return base_; }

    /** @brief The bytes mapped (a whole number of pages). */
    std::size_t bytes() const { return bytes_; }

private:
    void release()
    {
        if (base_ != nullptr)
            ::munmap(base_, bytes_);
        base_  = nullptr;
        bytes_ = 0;
    }

    void* base_        = nullptr;
    std::size_t bytes_ = 0;
};

namespace detail {

/// The scratch of the calling thread: its buffers by launch depth, and the
/// depth of the launch it would open next.
struct ThreadScratch {
    std::vector<HostScratchBuffer> depths;
    std::size_t open = 0;
};

inline ThreadScratch& thread_scratch()
{
    static thread_local ThreadScratch scratch;
    return scratch;
}

} // namespace detail

/** @brief The scratch of the launch now opening on this thread: it opens the
 *  next launch depth, grows that depth's buffer to at least @p bytes before
 *  any body runs, and closes the depth when it goes out of scope (an exception
 *  included). Throws `HostScratchShort`, with no depth opened and the old
 *  buffer kept, when the bytes cannot be reserved. */
class HostScratchDepth {
public:
    /**
     * @brief Opens the next launch depth with at least @p bytes of scratch;
     *        throws HostScratchShort when they cannot be reserved.
     */
    explicit HostScratchDepth(std::size_t bytes)
    {
        detail::ThreadScratch& scratch = detail::thread_scratch();
        if (bytes == 0) { // a launch whose bodies use no scratch: no buffer
            ++scratch.open;
            return;
        }
        bool reserved = false;
        try {
            if (scratch.depths.size() <= scratch.open)
                scratch.depths.resize(scratch.open + 1);
            reserved = scratch.depths[scratch.open].reserve(bytes);
        } catch (const std::bad_alloc&) {
            // A depth table that cannot grow is the same failure as a buffer
            // that cannot: reported below, by the bytes asked.
        }
        if (!reserved)
            throw HostScratchShort("host scratch: a host body needs "
                + std::to_string(bytes)
                + " bytes for each host thread and this thread could not "
                  "reserve them");
        base_ = scratch.depths[scratch.open].base();
        ++scratch.open;
    }
    /**
     * @brief Copying is forbidden: a depth is open until its owner is
     *        destroyed.
     */
    HostScratchDepth(const HostScratchDepth&)            = delete;
    /**
     * @brief Copy assignment is forbidden: a depth is open until its owner
     *        is destroyed.
     */
    HostScratchDepth& operator=(const HostScratchDepth&) = delete;
    /** @brief Closes the depth. */
    ~HostScratchDepth() { --detail::thread_scratch().open; }

    /** @brief The buffer of this depth: at least the bytes asked, aligned to
     *  `kHostScratchAlign`; null when 0 bytes were asked. */
    void* base() const { return base_; }

private:
    void* base_ = nullptr;
};

} // namespace exec
} // namespace eagle
