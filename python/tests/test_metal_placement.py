# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""An eagle array on ``metal:N`` lives on the Metal backend, as one on ``cuda:N`` lives on CUDA.

The data decides: allocating a ``metal:N`` array, or filling one from a list, goes to the metal
plugin and never to CUDA. Without that plugin (a core-only build, or a host with no Metal) the
call raises ``BackendUnavailable`` naming metal, which is what this file checks; the plugin's own
``-m metal`` tests cover the arrays themselves.
"""

from __future__ import annotations

import ctypes

import pytest

from eagle import _core, abi, interop


def _installed(backend):
    return bool(_core.cuda_backend(backend).get("loaded"))


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int32), ("dtype", _DLDataType),
                ("shape", ctypes.POINTER(ctypes.c_int64)), ("strides", ctypes.POINTER(ctypes.c_int64)),
                ("byte_offset", ctypes.c_uint64)]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", ctypes.c_void_p)]


_EXPORTED = []  # a producer's tensor outlives every consumer (a real one keeps it alive through manager_ctx)


class _Record:
    """A DLPack producer of four float32 on ``(type, 0)``: a device record the host never dereferences."""

    def __init__(self, device_type):
        self.type = device_type
        self.shape = (ctypes.c_int64 * 1)(4)
        self.tensor = _DLManagedTensor(_DLTensor(ctypes.c_void_p(0x1000), _DLDevice(device_type, 0), 1,
                                                 _DLDataType(2, 32, 1), self.shape, None, 0), None, None)

    def __dlpack_device__(self):
        return (self.type, 0)

    def __dlpack__(self, stream=None, **_):
        new = ctypes.pythonapi.PyCapsule_New
        new.restype, new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        _EXPORTED.append(self)
        return new(ctypes.addressof(self.tensor), b"dltensor", None)


METAL, CUDA = abi.DEVICE_METAL, abi.DEVICE_CUDA


@pytest.mark.skipif(_installed("metal"), reason="metal is installed here: these rows check an absent backend")
@pytest.mark.parametrize("device", ["metal", "metal:0", "metal:1"])
def test_a_metal_array_is_allocated_by_the_metal_backend(device):
    with pytest.raises(_core.BackendUnavailable, match="metal"):
        _core.array_empty([4], "float32", device)
    with pytest.raises(_core.BackendUnavailable, match="metal"):
        _core.array_from_list([1.0, 2.0], None, device)


@pytest.mark.skipif(_installed("cuda"), reason="cuda is installed here: this row checks an absent backend")
def test_pinned_memory_stays_with_cuda():
    with pytest.raises(_core.BackendUnavailable, match="cuda"):
        _core.array_empty([4], "float32", "pinned")


@pytest.mark.parametrize("device", ["metal:", "metal:x", "metal:-1", "cuda:", "cuda:y", "Metal:0", "device"])
def test_a_malformed_device_is_refused_by_name(device):
    with pytest.raises(ValueError, match="cpu, pinned, cuda, cuda:N, metal or metal:N"):
        _core.array_empty([4], "float32", device)


def test_the_dlpack_metal_device_type_is_eight():
    assert abi.DEVICE_METAL == 8


def test_a_dlpack_metal_record_is_a_metal_array():
    a = _core.array_from_dlpack(_Record(METAL))
    assert a.device == "metal:0"
    assert a.__dlpack_device__() == (METAL, 0)
    with pytest.raises(AttributeError):
        a.__cuda_array_interface__


@pytest.mark.parametrize("device_type,backend", [(METAL, "metal"), (CUDA, "cuda")])
def test_reading_a_device_array_goes_to_its_own_backend(device_type, backend):
    if _installed(backend):
        pytest.skip(f"{backend} is installed here: a fake record cannot be read through a real backend")
    a = _core.array_from_dlpack(_Record(device_type))
    with pytest.raises(_core.BackendUnavailable, match=backend):
        a.get()
    with pytest.raises(_core.BackendUnavailable, match=backend):
        a.synchronize()


@pytest.mark.skipif(_installed("metal"), reason="metal is installed here: this row checks an absent backend")
def test_a_metal_buffer_is_fenced_by_the_metal_backend():
    with pytest.raises(_core.BackendUnavailable, match="metal backend"):
        interop.import_buffer(_Record(METAL)).refence(None)
    with pytest.raises(_core.BackendUnavailable, match="metal backend"):
        _core.array_from_dlpack(_Record(METAL)).__dlpack__(stream=5)


@pytest.mark.parametrize("dst,src", [(METAL, CUDA), (CUDA, METAL)])
def test_a_copy_between_cuda_and_metal_is_refused_by_name(dst, src):
    d, s = _core.array_from_dlpack(_Record(dst)), _core.array_from_dlpack(_Record(src))
    with pytest.raises(ValueError, match="crosses backends"):
        _core.array_copyto(d, s, None)


@pytest.mark.skipif(_installed("metal"), reason="metal is installed here: this row checks an absent backend")
def test_a_host_framework_takes_a_metal_result_on_the_host():
    # a device result of a host call comes to the host, whichever device it is on
    with pytest.raises(_core.BackendUnavailable, match="metal"):
        interop._TorchAdapter(cuda=False)._placed(_core.array_from_dlpack(_Record(METAL)))
