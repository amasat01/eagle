# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Pytest config for the tool-script tests: the ``gpu`` marker, skipped where no CUDA device is present."""

import functools

import pytest


@functools.cache
def _cuda_device_present() -> bool:
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # no cupy, no driver or no device all mean the same here
        return False


def pytest_configure(config):
    """Register the marker so a copy of this folder outside the repository still knows it."""
    config.addinivalue_line("markers", "gpu: requires cupy and a CUDA device")


def pytest_collection_modifyitems(config, items):
    """Skip the ``gpu`` rows when the machine has no CUDA device."""
    if _cuda_device_present():
        return
    skip = pytest.mark.skip(reason="cupy and a CUDA device are not available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
