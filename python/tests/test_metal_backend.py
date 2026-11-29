# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""The Metal backend plugin (``libeagle_metal.dylib``) on a real Apple GPU.

Every row is marked ``metal``: it runs where the plugin is installed and a Metal device answers, and
is skipped elsewhere. The rows drive the plugin through eagle's ordinary entry points: ``metal:0``
arrays, the data-driven core calls with ``backend="metal"``, and one MSL kernel launched by
``run_device`` with each argument bound by kind.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from eagle import _core, arrays

pytestmark = pytest.mark.metal

M = {"backend": "metal"}


def test_the_plugin_names_its_kind_and_device_type():
    info = _core.cuda_backend("metal")
    assert info["loaded"], info["error"]
    assert info["build_info"]["backend_kind"] == "metal"
    assert info["device_types"] == [8]
    assert info["build_info"]["abi_version"] & 0xFFFF == 9


def test_device_scope():
    assert _core.device_count(**M) >= 1
    _core.set_device(0, **M)
    assert _core.get_device(**M) == 0
    _core.device_synchronize(-1, **M)
    _core.stream_sync(0, -1, **M)
    _core.launch_status(-1, **M)
    with pytest.raises(ValueError, match="one stream"):
        _core.stream_sync(7, -1, **M)


def test_memory_is_shared_buffers_found_by_address():
    chunk, ptr = _core.mem_alloc(_core.MEM_DEVICE, -1, 64, 0, **M)
    assert ptr % 256 == 0
    assert _core.pointer_device(ptr, **M) == 0 and _core.pointer_device(ptr + 63, **M) == 0
    assert _core.pointer_device(ptr + 64, **M) == -1
    src = (ctypes.c_uint8 * 64)(*range(64))
    out = (ctypes.c_uint8 * 64)()
    _core.memcpy(ptr, ctypes.addressof(src), 64, _core.COPY_H2D, 0, **M)
    _core.memset_device(ptr + 8, 8, 0, **M)
    _core.memcpy(ctypes.addressof(out), ptr, 64, _core.COPY_D2H, 0, **M)
    assert bytes(out) == bytes(range(8)) + bytes(8) + bytes(range(16, 64))
    _core.mem_release(chunk, **M)
    assert _core.pointer_device(ptr, **M) == -1
    assert _core.mem_alloc(_core.MEM_DEVICE, -1, 0, 0, **M) == (0, 0)
    with pytest.raises(RuntimeError, match="pinned"):
        _core.mem_alloc(_core.MEM_PINNED, -1, 64, 0, **M)


@pytest.mark.parametrize("dtype", ["bool", "uint8", "int32", "uint32", "int64", "uint64", "float32", "float64",
                                   "float16", "bfloat16"])
def test_fill_is_the_host_fill_bit_for_bit(dtype):
    for value in (0, 1, 3, -2.75, 1e-30):
        if dtype in ("bool",) and value not in (0, 1):
            continue
        dev = arrays.full((37,), value, dtype, "metal:0")
        host = arrays.full((37,), value, dtype, "cpu")
        assert dev.device == "metal:0"
        assert bytes(memoryview(dev.get())) == bytes(memoryview(host))


@pytest.mark.parametrize("src", ["bool", "uint8", "int32", "uint32", "int64", "uint64", "float32", "float16",
                                 "bfloat16"])
@pytest.mark.parametrize("dst", ["bool", "uint8", "int32", "uint32", "int64", "uint64", "float32", "float16",
                                 "bfloat16"])
def test_cast_is_the_host_cast(src, dst):
    # Integer conversions are modular, so integer sources keep negatives and wide values. A float converted to an
    # integer it does not fit is undefined in C++ (the host twin), so float sources stay in every destination's range.
    if src == "bool":
        values = [0, 1, 1, 0]
    elif src in ("float32", "float16", "bfloat16"):
        values = [0, 1, 2, 3, 7, 100, 127] + ([-3, -100] if dst in ("int32", "int64", "float32", "float16", "bfloat16")
                                              else [])
    elif src == "uint8":
        values = [0, 1, 2, 3, 7, 100, 255]
    else:
        values = [0, 1, 2, 3, 100, 1000, 65504] + ([] if src.startswith("uint") else [-3, -70000])
    host = arrays.asarray(values, src)
    dev = arrays.asarray(values, src, "metal:0")
    assert bytes(memoryview(dev.astype(dst).get())) == bytes(memoryview(host.astype(dst)))


def test_a_float64_cast_is_refused_by_name():
    a = arrays.asarray([1.0, 2.0], "float64", "metal:0")
    with pytest.raises(RuntimeError, match="float64"):
        a.astype("float32")


def test_strided_copies_gather_and_scatter():
    base = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    a = arrays.asarray(base, None, "metal:0")
    t = arrays.ascontiguousarray(a.transpose())
    np.testing.assert_array_equal(np.asarray(t.get()), base.T)
    s = a[1:, ::2, 1:4]
    np.testing.assert_array_equal(np.asarray(arrays.ascontiguousarray(s).get()), base[1:, ::2, 1:4])
    host = s.get()
    np.testing.assert_array_equal(np.asarray(host), base[1:, ::2, 1:4])


def test_a_metal_array_exports_through_dlpack():
    a = arrays.asarray([1.0, 2.0], "float32", "metal:0")
    assert a.__dlpack_device__() == (8, 0)
    a.__dlpack__(stream=5)        # fenced through the metal backend
    with pytest.raises(AttributeError):
        a.__cuda_array_interface__


_AXPB = """
#include <metal_stdlib>
using namespace metal;
kernel void axpb(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                 constant float& s [[buffer(2)]], constant long& base [[buffer(3)]],
                 constant long& count [[buffer(4)]], constant long& n_samples [[buffer(5)]],
                 uint tid [[thread_position_in_grid]])
{
    if ((long)tid >= count) return;
    const long i = base + (long)tid;
    out[i] = 2.0f * x[i] + s + (float)(n_samples - n_samples);
}
"""


def test_run_device_binds_each_argument_by_kind():
    module = _core.module_load(_AXPB.encode(), -1, **M)
    try:
        fn = _core.module_function(module, "axpb", **M)
        x = arrays.asarray(np.arange(8, dtype=np.float32), None, "metal:0")
        out = arrays.zeros((8,), "float32", "metal:0")
        s = ctypes.c_float(0.5)
        launched = _core.run_device(fn, [out.ptr, x.ptr, ctypes.addressof(s)], _core.Partition(2, 5, 8), **M,
                                    param_sizes=[0, 0, 4],
                                    param_kinds=[_core.PARAM_BUFFER, _core.PARAM_BUFFER, _core.PARAM_BYTES])
        assert launched == 1
        want = np.zeros(8, np.float32)
        want[2:7] = 2.0 * np.arange(2, 7, dtype=np.float32) + 0.5
        np.testing.assert_array_equal(np.asarray(out.get()), want)
        assert _core.run_device(fn, [out.ptr, x.ptr, ctypes.addressof(s)], _core.Partition(0, 0, 8), **M,
                                param_sizes=[0, 0, 4],
                                param_kinds=[_core.PARAM_BUFFER, _core.PARAM_BUFFER, _core.PARAM_BYTES]) == 0
        with pytest.raises(ValueError, match="param_kinds"):
            _core.run_device(fn, [out.ptr, x.ptr, ctypes.addressof(s)], _core.Partition(0, 1, 8), **M)
    finally:
        _core.module_release(module, -1, **M)


def test_module_errors_are_named():
    with pytest.raises(ValueError, match="MSL"):
        _core.module_load(b"kernel void broken( {", -1, **M)
    module = _core.module_load(_AXPB.encode(), -1, **M)
    try:
        with pytest.raises(ValueError, match="'missing'"):
            _core.module_function(module, "missing", **M)
    finally:
        _core.module_release(module, -1, **M)


def test_an_op_the_backend_lacks_is_refused_by_name():
    a = arrays.asarray([1.0, 2.0], "float32", "metal:0")
    with pytest.raises(RuntimeError, match="cell op 9"):
        _core.cell_op(_core.CELL_ADD, 0, 2, [a.ptr, a.ptr, a.ptr], [6], -1, **M)


def test_a_module_compiles_with_fast_math_off():
    # MSL source with no pragma of its own: the backend's compile options alone decide the math. Under fast
    # math the compiler may fold inf * 0 to 0; IEEE (and the host build) give NaN.
    src = b"""#include <metal_stdlib>
kernel void k(device float* o [[buffer(0)]], device const float* x [[buffer(1)]],
              uint i [[thread_position_in_grid]]) { o[i] = x[i] * 0.0f; }
"""
    module = _core.module_load(src, -1, **M)
    try:
        fn = _core.module_function(module, "k", **M)
        x = arrays.asarray([np.inf, 1.0], "float32", "metal:0")
        o = arrays.zeros((2,), "float32", "metal:0")
        _core.run_device(fn, [o.ptr, x.ptr], _core.Partition(0, 2, 2), **M, param_sizes=[0, 0],
                         param_kinds=[_core.PARAM_BUFFER, _core.PARAM_BUFFER])
        got = np.asarray(o.get())
        assert np.isnan(got[0]) and got[1] == 0.0
    finally:
        _core.module_release(module, -1, **M)


def test_a_stream_of_another_backend_does_not_reach_a_metal_array():
    # eagle's generic code passes its current (CUDA) stream to an array op; the Metal backend has no streams,
    # so an op on a metal array runs on its one stream whatever stream is given
    dst = arrays.zeros((4,), "float32", "metal:0")
    arrays.copyto(dst, np.arange(4, dtype=np.float32), 1)
    np.testing.assert_array_equal(np.asarray(dst.get()), np.arange(4, dtype=np.float32))


def test_the_installed_metal_plugin_is_the_gpu_kind():
    # the plugin sits beside eagle._core (where the loader finds it), not beside the Python sources
    from eagle import _device_kind

    assert "metal" in _device_kind.installed_gpu_kinds()
    assert _device_kind.gpu_kind() == "metal"


def test_a_graph_of_metal_planes_is_refused_by_name():
    # a GPU graph is CUDA stream capture; Metal has none yet
    import eagle
    from eagle._graph_kinds import _copy

    a, b = arrays.zeros((4,), "float32", "metal:0"), arrays.zeros((4,), "float32", "metal:0")
    with pytest.raises(ValueError, match=r"Graph.build: the planes live on metal.*CUDA"):
        eagle.Graph().add_node(_copy(a, b)).build()


def test_a_compile_error_is_reported_without_the_warnings_around_it():
    # a nested namespace draws a C++17-extension warning (as the MSL core's prelude does); the refusal names the error
    src = b"namespace outer::inner { inline float f(float x) { return x; } }\nkernel void broken( {"
    with pytest.raises(ValueError) as err:
        _core.module_load(src, -1, **M)
    assert "error" in str(err.value) and "C++17 extension" not in str(err.value)
