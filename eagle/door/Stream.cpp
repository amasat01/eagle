// SPDX-License-Identifier: Apache-2.0

// The thread-stream table of the core: the stream each calling thread has in
// scope for a context, kept in the core so a context reads and sets it the same
// way whether or not the library has a device group.
#include "eagle/door/Context.h"

#include <atomic>
#include <unordered_map>

namespace eagle {
namespace door {

namespace {

/** @brief The streams the calling thread has in scope: one entry per context
 * that thread gave a stream other than its default, a raw stream or the handle
 * of one the library made. */
std::unordered_map<std::uint64_t, std::uint64_t>& thread_streams()
{
    thread_local std::unordered_map<std::uint64_t, std::uint64_t> streams;
    return streams;
}

std::atomic<std::uint64_t> streams_in_use_serial{ 0 };

} // namespace

ThreadStream::ThreadStream()
    : serial_(++streams_in_use_serial)
{
}

ThreadStream::operator std::uint64_t() const
{
    const auto& mine = thread_streams();
    const auto at    = mine.find(serial_);
    if (at == mine.end()) return default_;
    if ((at->second & kMadeStreamTag) == 0) return at->second;
    const auto live = made.find(at->second);
    return live != made.end() ? live->second : default_;
}

ThreadStream& ThreadStream::operator=(std::uint64_t stream)
{
    if (stream == default_) {
        thread_streams().erase(serial_);
        return *this;
    }
    std::uint64_t entry = stream;
    for (const auto& [handle, queue] : made)
        if (queue == stream) entry = handle;
    thread_streams()[serial_] = entry;
    return *this;
}

void ThreadStream::set_default(std::uint64_t stream)
{
    default_ = stream;
    thread_streams().erase(serial_);
}

} // namespace door
} // namespace eagle
