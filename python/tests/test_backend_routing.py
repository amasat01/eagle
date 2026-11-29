# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Data-driven core calls are routed to the backend they name; there is no default backend.

Each binding below acts on data that lives on one backend, so it takes ``backend=`` (``"cuda"``,
``"metal"``), required and keyword-only: a caller that forgets it fails here rather than reaching
whichever backend happens to be loaded. With no plugin of that kind installed, the call raises
``BackendUnavailable`` naming the backend it was routed to, which is what this file checks.
"""

from __future__ import annotations

import pytest

from eagle import _core

# (binding, positional arguments): every data-driven call the Metal backend serves
DATA_DRIVEN = [
    ("device_count", ()),
    ("set_device", (0,)),
    ("get_device", ()),
    ("device_synchronize", (-1,)),
    ("stream_sync", (0, -1)),
    ("module_load", (b"\x00", -1)),
    ("module_function", (1, "k")),
    ("mem_alloc", (_core.MEM_DEVICE, -1, 64, 0)),
    ("memset_device", (1, 8, 0)),
    ("cell_op", (0, 0)),
    ("pointer_device", (1,)),
    ("run_device", (1, [], _core.Partition(0, 0, 0))),
]


def _installed(backend):
    return bool(_core.cuda_backend(backend).get("loaded"))


@pytest.mark.parametrize("backend", ["cuda", "metal"])
@pytest.mark.parametrize("name,args", DATA_DRIVEN, ids=[n for n, _ in DATA_DRIVEN])
def test_a_data_driven_call_reaches_the_backend_it_names(name, args, backend):
    if _installed(backend):
        pytest.skip(f"{backend} is installed here: this row checks the routing of an absent backend")
    with pytest.raises(_core.BackendUnavailable, match=backend):
        getattr(_core, name)(*args, backend=backend)


@pytest.mark.parametrize("name,args", DATA_DRIVEN, ids=[n for n, _ in DATA_DRIVEN])
def test_a_data_driven_call_names_its_backend(name, args):
    with pytest.raises(TypeError):
        getattr(_core, name)(*args)


@pytest.mark.parametrize("name,args", DATA_DRIVEN + [("memcpy", (0, 0, 0, _core.COPY_H2H))],
                         ids=[n for n, _ in DATA_DRIVEN] + ["memcpy"])
def test_an_unknown_backend_is_refused_by_name(name, args):
    with pytest.raises(ValueError, match="'nope'"):
        getattr(_core, name)(*args, backend="nope")


def test_memcpy_without_its_backend_is_a_plain_host_copy():
    # the core-only build's documented fallback: no backend loaded, the copy is a memcpy
    import ctypes
    src = (ctypes.c_char * 4)(*b"abcd")
    dst = (ctypes.c_char * 4)()
    _core.memcpy(ctypes.addressof(dst), ctypes.addressof(src), 4, _core.COPY_H2H, backend="metal")
    assert bytes(dst) == b"abcd"


@pytest.mark.parametrize("extra", [{"param_sizes": [8, 8]}, {"param_kinds": [_core.PARAM_BUFFER]}])
def test_run_device_takes_one_size_and_kind_per_param(extra):
    # a backend that binds by kind reads one entry per param: a short or long list is refused up front
    with pytest.raises(ValueError, match="one entry per param"):
        _core.run_device(1, [1, 2, 3], _core.Partition(0, 1, 1), backend="metal", **extra)


def test_param_kinds_are_the_seam_values():
    assert (_core.PARAM_BUFFER, _core.PARAM_BYTES) == (0, 1)
