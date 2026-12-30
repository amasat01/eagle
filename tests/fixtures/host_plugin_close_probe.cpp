// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0
//
// A program that does not link the OpenMP runtime itself: it loads a host
// plugin that runs an OpenMP loop, runs it, destroys the registry and returns.
// The plugin is then the only object that holds the runtime, whose idle workers
// are still inside it, so the program ends with status 0 only when closing the
// plugin leaves that runtime mapped. tests/test_HostPlugin.cpp runs it as a
// child process: host_plugin_close_probe <plugin.so>.

#include "plugin/host_registry.h"

#include <cstdint>
#include <vector>

int main(int argc, char** argv)
{
    if (argc != 2)
        return 2;
    using namespace eagle::plugin;
    Sidecar sidecar;
    sidecar.kernel         = "addvec";
    sidecar.aether_abi     = EAGLE_AETHER_ABI;
    sidecar.schema_version = kPluginSchemaVersion;
    sidecar.scalar_type    = "float64";
    sidecar.arg_spec       = {
        ArgEntry{ "mutable", "out" },
        ArgEntry{ "per_sample", "a" },
        ArgEntry{ "per_sample", "b" },
        ArgEntry{ "nsamples", "n" },
    };
    sidecar.mutables = { MutableInfo{ "out", "float", 1 } };

    const std::int32_t n = 4096;
    std::vector<double> a(n, 1.0), b(n, 2.0), out(n, 0.0);
    {
        eagle::cpu::PluginRegistry registry;
        registry.add_plugin(sidecar, argv[1]);
        registry.bind_handle("out", out.data());
        registry.bind_handle("a", a.data());
        registry.bind_handle("b", b.data());
        if (registry.run(n) != 1)
            return 3;
    }
    for (const double value : out)
        if (value != 3.0)
            return 4;
    return 0;
}
