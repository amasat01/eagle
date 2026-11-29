# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""The default host memory budget of a recorded run works on every POSIX host, macOS included."""

from __future__ import annotations

import os

from eagle.diff._run import resolve_budget


def test_default_host_budget_is_half_of_a_positive_host_memory_size():
    budget = resolve_budget(None, device=False, door="test")
    assert isinstance(budget, int) and budget > 0
    total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    assert budget <= total // 2


def test_an_explicit_budget_is_kept():
    assert resolve_budget(4096, device=False, door="test") == 4096
