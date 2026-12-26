// SPDX-License-Identifier: Apache-2.0

// See device/ChildGraph.h.
#include "eagle/door/device/ChildGraph.h"

#include "eagle/door/Context.h"
#include "eagle/exec/DeviceKernel.h"

#include <vector>

namespace eagle {
namespace door {

namespace {

using cuda::detail::driver_entry;
using cuda::detail::driver_error_text;

#define EG_DRIVER(fn) static const auto fn##_ = driver_entry<decltype(&::fn)>(#fn)

void check(CUresult r, const std::string& what)
{
    if (r != CUDA_SUCCESS)
        refuse(EG_FAULT, what + " failed: " + driver_error_text(r));
}

/** @brief Refuse BAD_REQUEST the handle given for @p who, for the reason @p why. */
[[noreturn]] void refuse_handle(const std::string& who, const std::string& why)
{
    refuse(EG_BAD_REQUEST,
        who + ": the handle is not a graph the driver can add as a child ("
            + why
            + "); pass the captured graph (torch: "
              "CUDAGraph(keep_graph=True).raw_cuda_graph())");
}

/** @brief The nodes of @p graph; refuses BAD_REQUEST a handle the driver knows no
 * graph by. */
std::vector<CUgraphNode> nodes_of(const std::string& who, CUgraph graph)
{
    EG_DRIVER(cuGraphGetNodes);
    std::size_t n = 0;
    if (const CUresult r = cuGraphGetNodes_(graph, nullptr, &n);
        r != CUDA_SUCCESS)
        refuse_handle(who, std::string("the driver knows no graph by it: ") + driver_error_text(r));
    std::vector<CUgraphNode> nodes(n);
    if (n != 0)
        check(cuGraphGetNodes_(graph, nodes.data(), &n),
            who + ": cuGraphGetNodes");
    return nodes;
}

/** @brief What a node of type @p type is called when the driver takes none in a
 * child graph; null for a node it takes. */
const char* refused_in_child(CUgraphNodeType type)
{
    switch (type) {
    case CU_GRAPH_NODE_TYPE_MEM_ALLOC: return "memory allocation";
    case CU_GRAPH_NODE_TYPE_MEM_FREE: return "memory free";
    case CU_GRAPH_NODE_TYPE_CONDITIONAL: return "conditional";
    default: return nullptr;
    }
}

/** @brief The same for a child graph inside a conditional arm or a loop body. */
const char* refused_in_body(CUgraphNodeType type)
{
    switch (type) {
    case CU_GRAPH_NODE_TYPE_KERNEL:
    case CU_GRAPH_NODE_TYPE_MEMCPY:
    case CU_GRAPH_NODE_TYPE_MEMSET:
    case CU_GRAPH_NODE_TYPE_GRAPH:
    case CU_GRAPH_NODE_TYPE_EMPTY: return nullptr;
    case CU_GRAPH_NODE_TYPE_HOST: return "host";
    case CU_GRAPH_NODE_TYPE_WAIT_EVENT: return "event wait";
    case CU_GRAPH_NODE_TYPE_EVENT_RECORD: return "event record";
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL:
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT: return "external semaphore";
    default: return "batch memory operation";
    }
}

/** @brief @p visit every node type of @p graph and of the graphs nested in it. */
template <class Visit>
void each_type(const std::string& who, CUgraph graph, const Visit& visit)
{
    EG_DRIVER(cuGraphNodeGetType);
    EG_DRIVER(cuGraphChildGraphNodeGetGraph);
    for (CUgraphNode node : nodes_of(who, graph)) {
        CUgraphNodeType type = CU_GRAPH_NODE_TYPE_EMPTY;
        check(cuGraphNodeGetType_(node, &type), who + ": cuGraphNodeGetType");
        visit(type);
        if (type == CU_GRAPH_NODE_TYPE_GRAPH) {
            CUgraph inner = nullptr;
            check(cuGraphChildGraphNodeGetGraph_(node, &inner),
                who + ": cuGraphChildGraphNodeGetGraph");
            each_type(who, inner, visit);
        }
    }
}

} // namespace

std::uint64_t child_clone(
    const std::string& who, std::uint64_t graph, bool in_body)
{
    EG_DRIVER(cuGraphExecGetFlags);
    EG_DRIVER(cuGraphClone);
    // the driver lists the nodes of an executable graph too: only this question
    // tells the two handles apart
    cuuint64_t flags = 0;
    if (cuGraphExecGetFlags_(reinterpret_cast<CUgraphExec>(graph), &flags)
        == CUDA_SUCCESS)
        refuse_handle(who, "it is an executable graph");
    const CUgraph original = reinterpret_cast<CUgraph>(graph);
    each_type(who, original, [&](CUgraphNodeType type) {
        if (const char* kind = refused_in_child(type))
            refuse(EG_NOT_WRITTEN,
                who + " holds a " + kind
                    + " node, which the driver does not take inside a child "
                      "graph (an array made inside the capture, or a "
                      "capture_if or capture_while of its library); capture it "
                      "without one");
        if (const char* kind = in_body ? refused_in_body(type) : nullptr)
            refuse(EG_NOT_WRITTEN,
                who + " holds a node of type '" + kind
                    + "', which a conditional or loop body cannot hold; record "
                      "it outside the conditional");
    });
    CUgraph clone = nullptr;
    if (const CUresult r = cuGraphClone_(&clone, original); r != CUDA_SUCCESS)
        refuse_child(who, static_cast<int>(r));
    return reinterpret_cast<std::uint64_t>(clone);
}

std::string child_outside_body(const std::string& who, std::uint64_t graph)
{
    std::string found;
    each_type(
        who, reinterpret_cast<CUgraph>(graph), [&](CUgraphNodeType type) {
            if (const char* kind = refused_in_body(type);
                kind != nullptr && found.empty())
                found = kind;
        });
    return found;
}

std::uint64_t child_instance(const std::string& who, std::uint64_t graph)
{
    EG_DRIVER(cuGraphInstantiate);
    CUgraphExec exec = nullptr;
    check(cuGraphInstantiate_(&exec, reinterpret_cast<CUgraph>(graph), 0),
        who + ": cuGraphInstantiate");
    return reinterpret_cast<std::uint64_t>(exec);
}

void child_launch(
    const std::string& who, std::uint64_t exec, std::uint64_t stream)
{
    EG_DRIVER(cuGraphLaunch);
    check(cuGraphLaunch_(reinterpret_cast<CUgraphExec>(exec),
              reinterpret_cast<CUstream>(stream)),
        who + ": cuGraphLaunch");
}

void child_graph_free(std::uint64_t graph) noexcept
{
    if (graph == 0)
        return;
    EG_DRIVER(cuGraphDestroy);
    (void)cuGraphDestroy_(reinterpret_cast<CUgraph>(graph));
}

void child_instance_free(std::uint64_t exec) noexcept
{
    if (exec == 0)
        return;
    EG_DRIVER(cuGraphExecDestroy);
    (void)cuGraphExecDestroy_(reinterpret_cast<CUgraphExec>(exec));
}

void refuse_child(const std::string& who, int result)
{
    const auto r = static_cast<CUresult>(result);
    if (r == CUDA_ERROR_NOT_SUPPORTED)
        refuse(EG_NOT_WRITTEN,
            who
                + " holds a node the driver does not take inside a child graph "
                  "(cudaErrorNotSupported); capture it without allocations or "
                  "conditional nodes");
    if (r == CUDA_ERROR_INVALID_VALUE || r == CUDA_ERROR_INVALID_HANDLE)
        refuse_handle(who, driver_error_text(r));
    refuse(EG_FAULT,
        who + ": the driver refused to add it to the capture ("
            + driver_error_text(r) + "); the recording is as before");
}

} // namespace door
} // namespace eagle
