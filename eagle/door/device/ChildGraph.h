// SPDX-License-Identifier: Apache-2.0

// The driver's side of a child graph (eg_record_child_graph): what of a graph another library captured the driver takes
// inside another one, its clone, and the clone's instance. The recording and the tape are device/Device.cpp's and
// host/GraphReverse.cpp's.
#pragma once

#include <cstdint>
#include <string>

namespace eagle {
namespace door {

/** @brief A clone of the driver graph @p graph, which @p who names in a refusal. Refused before anything is made: a handle that is an
 *  executable graph or no graph (BAD_REQUEST); a graph with a memory allocation, a memory free or a conditional node, which the driver
 *  neither clones nor takes as a child, and with @p in_body a node of another kind than a conditional arm or a loop body holds
 *  (NOT_WRITTEN). */
std::uint64_t child_clone(const std::string& who, std::uint64_t graph, bool in_body);

/** @brief What the first node of @p graph that no conditional or loop body holds is called (a host node, an event); empty: every node fits. */
std::string child_outside_body(const std::string& who, std::uint64_t graph);

/** @brief An instance of the clone @p graph, launched on its own (the reverse of a child graph). */
std::uint64_t child_instance(const std::string& who, std::uint64_t graph);

/** @brief Queue the instance @p exec on @p stream. */
void child_launch(const std::string& who, std::uint64_t exec, std::uint64_t stream);

/** @brief Destroy a clone, or an instance (its queued launches run to their end); 0: nothing. */
void child_graph_free(std::uint64_t graph) noexcept;
/** @brief Destroy the instance @p exec of a child graph (its queued launches run to their end); 0: nothing. */
void child_instance_free(std::uint64_t exec) noexcept;

/** @brief Refuse with the driver's answer @p result to adding a clone as a child node: NOT_WRITTEN for a node the driver does not take
 *  there, BAD_REQUEST for a handle it does not know, FAULT for any other. */
[[noreturn]] void refuse_child(const std::string& who, int result);

}  // namespace door
}  // namespace eagle
