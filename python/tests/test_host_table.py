# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""``Graph.host_table()``: the CPU stages as an immutable table another runtime runs
(plugin/graph_handoff.h). It equals ``launch`` bitwise, holds the graph alive, goes
stale on a bind, and is refused for a node of your own code."""

import ctypes

import numpy as np
import pytest

import eagle
from eagle.graph import opaque

from _graph_fixtures import host_fork

_RUN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)


def run_table(table):
    """``eagle_host_table_run``: the entry is the table's first member."""
    entry = ctypes.cast(ctypes.c_void_p(table.handle), ctypes.POINTER(ctypes.c_void_p))[0]
    return _RUN(entry)(ctypes.c_void_p(table.handle))


_RUN_RANGE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_longlong)


def run_table_range(table, base, count):
    """``eagle_host_table_run_range``: the second member of the table."""
    entry = ctypes.cast(ctypes.c_void_p(table.handle), ctypes.POINTER(ctypes.c_void_p))[1]
    return _RUN_RANGE(entry)(ctypes.c_void_p(table.handle), base, count)


def chain_graph(tmp_path, n=40000):
    chains, arrays, _ = host_fork(tmp_path, 1, n, depth=2)
    g = eagle.Graph()
    for b in chains[0]:
        g.add(b)
    return g.build(backend="cpu"), arrays[0]


def test_table_equals_launch_bitwise(tmp_path):
    g, (a, b) = chain_graph(tmp_path)
    a0 = a.copy()
    g.launch()
    want = a.copy()
    a[:] = a0
    table = g.host_table()
    assert run_table(table) == 0
    assert np.array_equal(a, want)


def test_per_sample_ranges_equal_launch_bitwise(tmp_path):
    n = 40000
    g, (a, b) = chain_graph(tmp_path, n)
    a0 = a.copy()
    g.launch()
    want = a.copy()
    a[:] = a0
    table = g.host_table()
    tile = eagle._core.host_tile_size()
    cut = (n // 2) // tile * tile
    assert run_table_range(table, 0, cut) == 0
    assert run_table_range(table, cut, n - cut) == 0
    assert np.array_equal(a, want)


def test_a_range_off_a_tile_is_refused_and_writes_nothing(tmp_path):
    g, (a, b) = chain_graph(tmp_path, 1000)
    before = b.copy()
    assert run_table_range(g.host_table(), 1, 100) == 4
    assert np.array_equal(b, before)


def _lookup_plans(tmp_path):
    """``fill`` writes a plane per sample; ``gather`` reads a ``lookup`` plane at any row."""
    hawk = pytest.importorskip("hawk")
    import eagle.plan as ep

    @hawk.kernel
    def lk_fill(x: hawk.Scalar, y: hawk.Mutable[hawk.Scalar]):
        y = x + 1.0

    @hawk.kernel
    def lk_gather(table: hawk.Table[hawk.Scalar], where: hawk.Index, y: hawk.Mutable[hawk.Scalar]):
        y = table.at(where)

    # one bundle each: a bundle declares one execution axis, and a gather reads across samples where a fill does not
    return [
        ep.auto([kernel], targets=("host",), cache_dir=str(tmp_path / "hawk_cache"))[0]
        for kernel in (lk_fill, lk_gather)
    ]


def test_a_lookup_plane_no_node_writes_keeps_the_table_sample_local(tmp_path):
    n = 1000
    _, gather = _lookup_plans(tmp_path)
    table, y = np.arange(n, dtype=np.float64), np.zeros(n)
    where = ((np.arange(n) * 7 + 3) % n).astype(np.int32)
    g = eagle.Graph().add(gather.bind(table=table, where=where, y=y)).build(backend="cpu")
    assert run_table_range(g.host_table(), 0, n) == 0
    assert np.array_equal(y, table[where])


def test_a_lookup_plane_some_node_writes_makes_the_table_not_sample_local(tmp_path):
    n = 1000
    fill, gather = _lookup_plans(tmp_path)
    x, table, y = np.arange(n, dtype=np.float64), np.zeros(n), np.zeros(n)
    where = ((np.arange(n) * 7 + 3) % n).astype(np.int32)
    g = eagle.Graph()
    g.add(fill.bind(x=x, y=table))
    g.add(gather.bind(table=table, where=where, y=y))
    g = g.build(backend="cpu")
    handle = g.host_table()
    assert run_table_range(handle, 0, n) == 3
    assert not y.any()
    assert run_table(handle) == 0
    assert np.array_equal(y, (x + 1.0)[where])


def test_a_write_to_part_of_a_lookup_plane_makes_the_table_not_sample_local(tmp_path):
    """Oracle: NumPy's fill of the upper rows of the buffer whose first ``n`` rows the gather looks up."""
    n = 1000
    fill, gather = _lookup_plans(tmp_path)
    x, buf, y = np.arange(n, dtype=np.float64), -np.arange(n + n // 2, dtype=np.float64), np.zeros(n)
    table, written = buf[:n], buf[n // 2 :]
    where = ((np.arange(n) * 7 + 3) % n).astype(np.int32)
    want = buf.copy()
    want[n // 2 :] = x + 1.0
    g = eagle.Graph()
    g.add(fill.bind(x=x, y=written))
    g.add(gather.bind(table=table, where=where, y=y))
    g = g.build(backend="cpu")
    handle = g.host_table()
    assert run_table_range(handle, 0, n) == 3
    assert not y.any()
    assert run_table(handle) == 0
    assert np.array_equal(y, want[:n][where])


def test_a_group_of_branches_is_a_table_too(tmp_path):
    chains, arrays, expected = host_fork(tmp_path, 3, 5000)
    g = eagle.Graph().add_group([list(chain) for chain in chains]).build(backend="cpu")
    assert run_table(g.host_table()) == 0
    for (a, _), ref in zip(arrays, expected):
        assert np.array_equal(a, ref)


def test_table_holds_the_graph_alive(tmp_path):
    import gc
    import weakref

    g, _ = chain_graph(tmp_path, 1000)
    ref = weakref.ref(g)
    table = g.host_table()
    del g
    gc.collect()
    assert ref() is not None
    assert run_table(table) == 0


def test_a_bind_makes_the_table_stale(tmp_path):
    g, (a, b) = chain_graph(tmp_path, 1000)
    table = g.host_table()
    assert not table.stale
    g._rebind([(a, a.copy())])
    assert table.stale
    before = b.copy()
    assert run_table(table) == 1
    assert np.array_equal(b, before)
    assert run_table(g.host_table()) == 0


def test_a_node_of_your_own_code_is_refused(tmp_path):
    chains, arrays, _ = host_fork(tmp_path, 1, 64, depth=1)
    x = arrays[0][0]
    g = eagle.Graph().add(chains[0][0]).add_node(opaque(lambda: None, reads=[x])).build(backend="cpu")
    with pytest.raises(RuntimeError, match="native host entry"):
        g.host_table()
