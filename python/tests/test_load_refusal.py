# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""A driver that refuses to load a kernel image is reported with the image's file and device."""

import types

import pytest

from eagle import _core
from eagle.loaded import LoadedKernel


def test_a_refused_image_is_reported_with_its_file_and_device(monkeypatch):
    def refuse(image, device):
        raise RuntimeError("eagle: cuModuleLoadData failed with CUresult 200")

    monkeypatch.setattr(_core, "module_load", refuse)
    kernel = types.SimpleNamespace(kernel_name="k", image_path="/cache/k.ptx", _image=b"x", _modules={}, _functions={})
    with pytest.raises(RuntimeError, match=r"(?s)CUresult 200.*/cache/k\.ptx on CUDA device 1.*build again"):
        LoadedKernel.function(kernel, 1)
    assert not kernel._modules
