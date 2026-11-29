# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""``eagle.deploy`` of a hawk kernel on a machine whose GPU is Metal: the data decides where it runs.

* ``metal:0`` arrays run on the Metal device, through the bundle's ``msl`` unit, and stay there; the result is
  bit-identical to the float32 host build under the exact ``native`` host profile.
* NumPy arrays run on the host build, in the deploy's own precision.
* Metal runs float32 only: float64 planes on the Metal path are converted (input) and written back (output),
  with one warning that names the conversion and says float64 on Metal is to come.
* A lookup table and an index plane bind with their element counts (the Metal argument table).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import eagle
from eagle import arrays
from eagle.interop import BufferRefused

hawk = pytest.importorskip("hawk")
from hawk import Index, Mutable, Param, Scalar, Table, Vector, kernel  # noqa: E402
from hawk.math import dot, norm  # noqa: E402

pytestmark = pytest.mark.metal


@kernel
def drag(state: Vector[3], rho: Param, out: Mutable[Vector[3]]):
    out = -rho * state * norm(state)


@kernel
def gather(table: Table[Scalar], where: Index, y: Mutable[Scalar]):
    y = table.at(where)


@kernel
def energy(v: Vector[3], total: Mutable[Scalar]):
    total = hawk.sum(dot(v, v))                           # a sum over samples: no Metal form yet


@kernel
def spread(x: Scalar, lane: Index, acc: Mutable[Scalar]):
    hawk.scatter(acc)[lane] += x                          # keyed: acc is a table, longer than the samples


@kernel
def bump(x: Mutable[Scalar]):
    x = x + 1.0                                           # reads its Mutable: read-modify-write


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("HAWK_HOST_PROFILE", "native")   # the exact host profile: no FMA contraction


def _state(n, dtype=np.float32):
    return np.random.default_rng(0).standard_normal((3, n)).astype(dtype)


def test_metal_arrays_run_on_the_metal_device(native):
    n, rho = 1000, np.float32(0.37)
    plan = eagle.deploy(drag, scalar_type="float32")
    state = _state(n)
    out = arrays.zeros((3, n), "float32", "metal:0")
    plan(state=arrays.asarray(state, None, "metal:0"), rho=rho, out=out)
    assert out.device == "metal:0"
    host = np.zeros((3, n), np.float32)
    plan(state=state, rho=rho, out=host)                  # numpy: the host build
    assert np.array_equal(np.asarray(out.get()).view(np.uint32), host.view(np.uint32))


def test_numpy_runs_on_the_host_in_the_deploys_precision():
    n, rho = 64, 0.5
    state = _state(n, np.float64)
    out = np.zeros((3, n))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                    # the host path converts nothing
        eagle.deploy(drag)(state=state, rho=rho, out=out)
    want = -rho * state * np.linalg.norm(state, axis=0)
    np.testing.assert_allclose(out, want, rtol=1e-12)


def test_float64_metal_data_is_converted_with_one_warning():
    n, rho = 256, 0.25
    state = _state(n, np.float64)
    out = arrays.zeros((3, n), "float64", "metal:0")
    plan = eagle.deploy(drag)                               # float64: the Metal side is built in float32
    with pytest.warns(eagle.PerformanceWarning, match=r"float32 on the Metal device.*float64 on Metal"):
        plan(state=arrays.asarray(state, None, "metal:0"), rho=rho, out=out)
    assert out.dtype == arrays.float64 and out.device == "metal:0"
    want = (-rho * state * np.linalg.norm(state, axis=0)).astype(np.float32)
    np.testing.assert_allclose(np.asarray(out.get()), want, rtol=1e-6)


def test_a_table_and_an_index_bind_with_their_element_counts():
    table = np.arange(10, dtype=np.float32) * 1.5
    where = np.array([0, 3, 9, 12, -4], dtype=np.int32)
    y = arrays.zeros((5,), "float32", "metal:0")
    eagle.deploy(gather, scalar_type="float32")(table=arrays.asarray(table, None, "metal:0"),
                                                 where=arrays.asarray(where, None, "metal:0"), y=y)
    np.testing.assert_array_equal(np.asarray(y.get()), table[np.clip(where, 0, 9)])


def test_a_kernel_metal_cannot_build_runs_on_the_host_and_refuses_metal_data_by_name():
    v = np.random.default_rng(2).standard_normal((3, 32))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                    # host data: the deploy is quiet
        plan = eagle.deploy(energy)
        total = plan(v=v)
    np.testing.assert_allclose(np.asarray(total), (v * v).sum(), rtol=1e-12)
    with pytest.raises(ValueError, match=r"no device side.*sample_reduction"):
        plan(v=arrays.asarray(v.astype(np.float32), None, "metal:0"))


def test_a_bound_metal_plan_is_refused_by_name():
    # bind() packs CUDA's by-value structs; a Metal launch binds by kind, so the bound door waits for a Metal form
    plan = eagle.deploy(drag, scalar_type="float32")
    state = arrays.asarray(_state(16), None, "metal:0")
    with pytest.raises(BufferRefused, match=r"eagle\.plan\.bind: .* runs on metal.*plan\.run"):
        plan.device.bind(state=state, rho=0.5, out=arrays.zeros((3, 16), "float32", "metal:0"))


def test_a_keyed_scatter_reaches_every_row_of_a_table_longer_than_the_samples():
    # the table's length is its element count (24), not the sample count (8): every row is reachable
    n, rows = 8, 24
    x = np.arange(1, n + 1, dtype=np.float32)
    lane = (3 * np.arange(n) + 2).astype(np.int32)        # rows 2, 5, ..., 23
    acc = arrays.zeros((rows,), "float32", "metal:0")
    eagle.deploy(spread, scalar_type="float32")(x=arrays.asarray(x, None, "metal:0"),
                                                 lane=arrays.asarray(lane, None, "metal:0"), acc=acc)
    want = np.zeros(rows, np.float32)
    want[lane] = x
    np.testing.assert_array_equal(np.asarray(acc.get()), want)


def test_a_float64_mutable_on_metal_keeps_its_value():
    # a Mutable is read as well as written: the float32 run starts from the caller's values, converted
    x = arrays.asarray(np.full(16, 5.0), None, "metal:0")
    with pytest.warns(eagle.PerformanceWarning, match="float32 on the Metal device"):
        eagle.deploy(bump)(x=x)
    np.testing.assert_array_equal(np.asarray(x.get()), np.full(16, 6.0))


def test_a_float64_keyed_accumulate_on_metal_adds_into_the_callers_values():
    n, rows = 8, 24
    acc = arrays.asarray(np.full(rows, 10.0), None, "metal:0")
    lane = (3 * np.arange(n) + 2).astype(np.int32)
    with pytest.warns(eagle.PerformanceWarning, match="float32 on the Metal device"):
        eagle.deploy(spread)(x=arrays.asarray(np.ones(n), None, "metal:0"),
                             lane=arrays.asarray(lane, None, "metal:0"), acc=acc)
    want = np.full(rows, 10.0)
    want[lane] += 1.0
    np.testing.assert_array_equal(np.asarray(acc.get()), want)
