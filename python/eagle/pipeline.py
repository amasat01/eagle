# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Capture a sequence of GPU launches into a replayable CUDA graph.

This is the Python face of EAGLE's graph engine: it drives the same
``eagle::cuda`` C++ classes other native C++ consumers use --
:class:`Stream`, :class:`StreamCapturer`, :class:`Graph`,
:class:`Launcher` -- through the :mod:`eagle._core` nanobind binding.
There is one graph implementation for the whole ecosystem; the Python
side only orchestrates it. The C++ core owns capture/instantiate/replay;
kernels are still issued by the caller onto the capture stream (a
launcher's ``launch`` defaults to the current stream, so the launch
becomes a graph node with no special plugin machinery). EAGLE creates
the stream and hands its raw handle out (``pipe.stream``); the pipeline's
own capture runs inside ``eagle.stream`` on it, so eagle launches land on
the C++-owned stream and are captured.

Usage::

    pipe = GraphPipeline()
    pipe.add(lambda: backend_fn(grid, block, (pos, scale, scaled, n)))
    pipe.add(lambda: force.launch(out=out, position=scaled, mu=MU))
    pipe.build()  # capture -> instantiate
    pipe.launch(n=100)  # replay 100x

Steps must not allocate device memory or synchronize (forbidden
mid-capture); pre-allocate all arrays and pre-compile JIT kernels
(``force.precompile()``) before ``build()``.
"""

from __future__ import annotations

import ctypes
import struct
import os
import re
import tempfile
from typing import NamedTuple

from . import _counters
from . import _split
from . import _stream
from .interop import scoped_stream
from .sidecar import refuse_derived
from ._conditional import Branches, RepeatWhile, Skippable, _device_ptr
from ._launch_policy import sibling_context
from ._member_enable import MemberHandle, NonToggleableMemberError, _MemberRegistry



def refuse_in_capture(what: str) -> None:
    """Refuse ``what`` (a launch) while a stream capture is open on the calling
    stream: eagle's current stream, torch's, or warp's. The pipeline replays on its
    own streams and syncs, so inside a capture it records an empty graph, silently."""
    import sys

    capturing = False
    warp = sys.modules.get("warp")
    if warp is not None:
        try:
            capturing = bool(warp.get_device().is_capturing)
        except Exception:
            pass
    torch = sys.modules.get("torch")
    if not capturing and torch is not None and torch.cuda.is_available():
        capturing = bool(torch.cuda.is_current_stream_capturing())
    if not capturing:       # last: the legacy stream, which a capture refuses to query, raises "CaptureImplicit"
        from . import _core

        try:
            capturing = bool(_core.stream_is_capturing(_stream.current()))
        except Exception as exc:
            capturing = "CaptureImplicit" in str(exc)
            if not capturing:
                raise
    if capturing:
        raise RuntimeError(
            f"eagle: {what} was called inside a stream capture (torch.cuda.graph, "
            "wp.capture_begin or a cupy graph): an eagle graph replays on its own "
            "streams and synchronizes, so the capture would record nothing. Go the other "
            "way: give your framework's graph to eagle with eagle.graph.child(graph, "
            "reads=..., writes=...) and launch the eagle graph once, outside any capture.")


class _LaunchHandles(NamedTuple):
    """(stream, launcher) pair for enqueue-without-sync replay of one
    built :class:`GraphPipeline`. Module-private: :mod:`eagle.compose`'s
    cross-pipeline overlap group uses it to enqueue several pipelines'
    replays on their own streams first, then synchronize them in a
    second pass, so independent pipelines' device work overlaps instead
    of serializing host-side. The same capability is reachable through
    the public :meth:`GraphPipeline.enqueue` / :meth:`GraphPipeline.
    synchronize` pair, which the overlap group actually uses. This
    accessor stays module-private as the "does this member own its own
    stream?" structural probe, and the C++-composer parity tests bind
    through it directly."""

    stream: int  #: this pipeline's own raw ``cudaStream_t``
    launcher: object  #: the bound eagle._core Launcher (async.launch() /.synchronize())



def _warm(step, stream) -> None:
    """Before capture: a step whose launch needs per-stream state made outside
    a capture region (a GEMM route's cuBLAS handle) makes it now, on ``stream``."""
    from ._graph_kinds import _Late

    if isinstance(step, _Late):         # a conditional's child, lowered at build
        step = step.fn if step.fn is not None else step.child
    owner = getattr(step, "key", None) or getattr(step, "__self__", None)     # a launch, or its bound method
    warm = getattr(owner, "_warm_stream", None)
    if warm is not None:
        warm(stream)

class _ConcurrentGroup:
    """Tagged record for a fork/join group registered via
    :meth:`GraphPipeline.add_concurrent`, distinguishable from the bare
    callables :meth:`GraphPipeline.add` appends. Module-private.
    ``_fork`` is set by :meth:`GraphPipeline.build`, before stream
    capture begins: the bound ``CaptureFork`` creates streams/events,
    which is illegal once capture is in flight.
    """

    __slots__ = ("members", "syncs", "_fork")

    def __init__(self, members, syncs=()):
        self.members = members
        self.syncs = syncs
        self._fork = None


def _concurrent_write_conflict_check(write_targets) -> None:
    """Assert no two different :meth:`GraphPipeline.add_concurrent`
    members declare an overlapping device write range -- the fork/join
    group's mutual-independence precondition. Debug/test-path only:
    O(k^2) in the total number of declared targets. ``write_targets``
    has one entry per member, each an iterable of device arrays that
    member writes. Overlap within one member is legal (a member's own
    launches serialize); only a byte-range overlap across two different
    members is a conflict. Raises ``AssertionError`` naming the first
    conflicting pair.
    """
    spans = []  # (member_index, start, end, array), one per declared target
    for member_index, targets in enumerate(write_targets):
        for arr in targets:
            start = int(arr.data.ptr)
            spans.append((member_index, start, start + int(arr.nbytes), arr))

    for a in range(len(spans)):
        mi, start_i, end_i, arr_i = spans[a]
        for b in range(a + 1, len(spans)):
            mj, start_j, end_j, arr_j = spans[b]
            if mi == mj:
                continue  # same member: serializes with itself, not a conflict
            if start_i < end_j and start_j < end_i:
                raise AssertionError(
                    "add_concurrent write conflict: members "
                    f"{mi} and {mj} both declare an overlapping device write "
                    f"range ({arr_i!r} vs {arr_j!r})"
                )


def member_device(step):
    """The CUDA device a step's planes (a bound plan's launch) or stream (a
    pipeline) live on, ``None`` when it names none."""
    from ._plan_binding import BoundPlan

    owner = getattr(step, "__self__", step)
    return owner._device if isinstance(owner, (BoundPlan, GraphPipeline)) else None


class GraphPipeline:
    """A CUDA-graph wrapper: capture a sequence of launches once,
    replay cheaply. Backed by the :mod:`eagle._core` binding of the
    ``eagle::cuda`` C++ core, so capture/instantiate/replay is the same
    code a native C++ consumer runs.
    """

    _kernels = ()
    _scatter = ()       # the split binds a capture launched (set by build): none, for a pipeline without one

    def __init__(self, device: int = -1):
        from . import _core
        from .launch import _current_device_ordinal

        self._core = _core
        #: The CUDA device this pipeline's stream is on (``-1``: the current one).
        self._device = _current_device_ordinal() if device < 0 else int(device)
        # non-blocking so capture never entangles the legacy default stream that
        # cupy/torch launch on.
        self._stream = _core.Stream(non_blocking=True, device=self._device)  # owns the cudaStream_t
        self._sptr = self._stream.ptr()  # raw handle, shared with the graph
        self._steps = []
        self._graph = None
        self._launcher = None
        self._setters = {}   # id(conditional) -> its setter nodes, for Graph._rebind
        self._dot_str = None
        # Member-enable surface (mode="enabled"): every add()/add_concurrent()
        # step gets a stable index (and optionally a name) at registration
        # time. Node attribution/toggleability is filled in by build();
        # _member_enabled tracks the live on/off state.
        self._registry = _MemberRegistry()
        self._member_nodes: list = []       # list[list[int]], index-aligned
        self._member_toggleable: list = []  # list[bool], index-aligned
        self._member_enabled: list = []     # list[bool], index-aligned
        # The ordering events, instance-cached: allocated lazily on the first
        # enqueue() and re-recorded thereafter (cudaStreamWaitEvent snapshots
        # the event's state at the wait). _legacy_event stays None when the
        # caller's stream IS the legacy stream. See enqueue()'s ONE-IN-FLIGHT rule.
        self._seeds = []

    def add(self, step, *, name=None):
        """Register a zero-arg callable that issues launches on the
        current stream. The callable may issue one launch or several;
        what matters is not the count but the stream -- :meth:`build`
        captures whatever it launches on the stream that is current at
        the time it runs. ``name`` (optional, keyword-only) aliases
        this step as an individually addressable member: after
        :meth:`build`, ``pipe.set_member_enabled(name, False)`` (or its
        registration-order index, always valid -- see :meth:`member`)
        disables its launches on replay with no recapture. Every step
        is a member, named or not.
        """
        refuse_derived(step, door="eagle.GraphPipeline.add", what="the step")
        self._check_device(step)
        self._registry.register(name)
        self._steps.append(step)
        return self

    def _check_device(self, step) -> None:
        """Refuse, by name, a bound plan whose planes live on another device."""
        on = member_device(step)
        if on is not None and on != self._device:
            raise ValueError(f"eagle.pipeline: this pipeline runs on device {self._device}, "
                             f"the plan's planes live on device {on}")

    def add_concurrent(self, members, *, names=None, syncs=()):
        """Register a fork/join stage: every member is a sibling of
        every other, and both join before whatever is registered next.
        ``members`` is a sequence of zero-arg callables,
        ``len(members) >= 2`` -- each has the same contract as
        :meth:`add`'s step. Co-execution is permitted, never required: replaying members
        serialized, in registration order, is always a conforming
        schedule. Within one member its own launches still serialize;
        fork/join only forks between members. Actual concurrency, if
        any, is bounded by the device's own occupancy, never a fixed
        constant. v1 is series-parallel only: a plain chain of
        :meth:`add`/:meth:`add_concurrent` registrations, each stage
        joining fully before the next begins. This does not check that
        members are actually independent -- call
        :func:`_concurrent_write_conflict_check` yourself before
        :meth:`build` if you want that asserted. ``names`` (optional)
        aliases each member the same way ``add``'s ``name`` does -- a
        sequence the same length as ``members``, entries may be
        ``None``. Every member is individually addressable by its
        registration-order index regardless of whether it is named."""
        members = list(members)
        if len(members) < 2:
            raise ValueError(
                f"add_concurrent needs at least 2 members, got {len(members)}"
            )
        if names is not None and len(names) != len(members):
            raise ValueError(
                f"names has {len(names)} entries but members has {len(members)}"
            )
        for i, member in enumerate(members):
            refuse_derived(member, door="eagle.GraphPipeline.add_concurrent",
                           what=f"member {i}")
            self._check_device(member)
        for i in range(len(members)):
            self._registry.register(names[i] if names is not None else None)
        self._steps.append(_ConcurrentGroup(members, syncs))
        return self

    def _capture_stages(self, stages):
        """Register ``stages`` and capture them: the capture loop as
        :class:`eagle.graph.Graph` drives it. A stage is ``("step",
        callable)`` or ``("group", [callable, ...])`` (a fork/join of at
        least two members); a callable may be a
        :class:`~eagle._conditional.Skippable`/``RepeatWhile``. Equivalent
        to the matching :meth:`add`/:meth:`add_concurrent` calls then
        :meth:`build`; returns ``self``."""
        for kind, *payload in stages:
            if kind == "step":
                self.add(payload[0])
            elif kind == "group":
                self.add_concurrent(*payload[:1], syncs=payload[1] if len(payload) > 1 else ())
            else:
                raise ValueError(f"unknown stage kind {kind!r}")
        return self.build()

    def build(self):
        """Stream-capture the registered launches into an instantiated
        graph. Immediately before and after each registered member's
        launches, this snapshots the in-construction graph's node set
        (``_core.capture_snapshot_nodes``) and records the set
        difference as that member's contributed nodes -- the only place
        member boundaries are known at capture time. Toggleability
        classification (``_core.is_node_toggleable``) runs separately,
        right after capture ends: a member is toggleable later only if
        every one of its nodes is a kernel, memcpy or memset node. A
        :class:`~eagle._conditional.Skippable` or
        :class:`~eagle._conditional.RepeatWhile` member is marked
        non-toggleable structurally, from this layer's own knowledge
        that it wove a conditional region, without ever driver-querying
        its nodes (``cudaGraphNodeGetType`` fails on this driver for a
        conditional/IF node). Either way the member is recorded
        non-toggleable, never silently accepted.
        """
        # CaptureFork and CaptureConditional both create streams/events,
        # which must happen before capture begins (illegal mid-capture), so
        # every group's fork and every Skippable's/RepeatWhile's weave are
        # built in this up-front pass (_weave); the capture loop
        # below only calls fork()/branch()/join() and weave.begin()/end().
        runs = [None] * len(self._steps)  # top-level Skippable/RepeatWhile steps
        group_runs = {}  # id(_ConcurrentGroup) -> [weave-or-None per member]
        for i, step in enumerate(self._steps):
            if isinstance(step, _ConcurrentGroup):
                step._fork = self._core.CaptureFork(self._sptr, len(step.members),
                                                    waits=len(step.syncs))
                for sync in step.syncs:
                    sync.fork = step._fork
                group_runs[id(step)] = [
                    self._weave(step._fork.branch(j), member)
                    for j, member in enumerate(step.members)
                ]
                for j, member in enumerate(step.members):
                    _warm(member, step._fork.branch(j))
            else:
                runs[i] = self._weave(self._sptr, step)
                _warm(step, self._sptr)

        capturer = self._core.StreamCapturer(self._sptr)
        self._scatter = []              # the split binds this capture launches: a replay marks them pending
        self._member_nodes = []
        self._member_structurally_toggleable = []
        _split.COLLECT.found = self._scatter
        self._kernels = []
        _split.COLLECT.names = self._kernels
        with scoped_stream(self._sptr):  # make the C++-owned stream the current one
            capturer.begin()
            try:
                for i, step in enumerate(self._steps):
                    if isinstance(step, _ConcurrentGroup):
                        self._run_concurrent(step, group_runs[id(step)])
                    elif runs[i] is not None:
                        before = self._core.capture_snapshot_nodes(self._sptr)
                        runs[i]()
                        self._record_member_(before, self._sptr, skippable=True)
                    else:
                        before = self._core.capture_snapshot_nodes(self._sptr)
                        step()
                        self._record_member_(before, self._sptr, skippable=False)
            except Exception:
                try:
                    capturer.end()  # leave the stream out of capture mode
                except Exception:
                    pass
                _split.COLLECT.found = _split.COLLECT.names = None
                raise
            _split.COLLECT.found = _split.COLLECT.names = None
            captured = capturer.end()  # CapturedGraph owning the cudaGraph_t
            _counters.bump("captures")  # only on a completed capture

        # POST-INCIDENT FIX: on this driver, cudaGraphNodeGetType
        # (_core.is_node_toggleable) returns cudaErrorUnknown for a
        # cudaGraphNodeTypeConditional node (not a capture-timing issue --
        # isolated to specifically the conditional/IF node, never the
        # setCond kernel beside it). So a Skippable member's nodes are
        # never driver-queried for type; they are known non-toggleable
        # structurally and short-circuited via `and`. Only plain members'
        # nodes are driver-queried. This matches intent anyway: a
        # Skippable-wrapped member is always non-toggleable by design.
        self._member_toggleable = [
            ok and all(self._core.is_node_toggleable(n) for n in nodes)
            for ok, nodes in zip(
                self._member_structurally_toggleable, self._member_nodes
            )
        ]

        # Introspection off the captured graph (matches cupy's debug_dot_str),
        # taken BEFORE add_node consumes the CapturedGraph.
        self._dot_str = _debug_dot(captured)

        # Adopt and instantiate directly (no parent-graph clone, no kernel
        # harvest): cupy's Graph+add_node harvest calls
        # cudaGraphKernelNodeGetParams on captured kernels, corrupting the
        # shared CUDA context for later torch/cupy launches; adopting avoids it.
        g = self._core.Graph.from_captured(captured)
        g.stream(self._sptr)
        self._graph = g
        self._launcher = g.launcher()
        self._check('instantiate')
        _counters.bump("instantiations")  # only on a completed instantiate
        self._launcher.stream(self._sptr)
        # Every registered member starts enabled: a freshly-instantiated
        # exec graph's nodes are all enabled by construction, so this is
        # bookkeeping only.
        self._member_enabled = [True] * len(self._registry)
        assert len(self._member_nodes) == len(self._registry), (
            "internal error: attributed member count "
            f"({len(self._member_nodes)}) != registered member count "
            f"({len(self._registry)})"
        )
        return self

    def _record_member_(self, before, stream, *, skippable: bool) -> None:
        """Finish one member's node-handle attribution: snapshot
        ``stream``'s current node set, diff against ``before``, and
        record the delta. Appends to ``self._member_nodes`` /
        ``self._member_structurally_toggleable`` in the same order
        ``self._registry`` assigned indices -- call this exactly once
        per member, in registration order. ``skippable`` (``True`` for
        a top-level :class:`~eagle._conditional.Skippable`/
        :class:`~eagle._conditional.RepeatWhile` step or an
        ``add_concurrent`` member wrapped in one) records whether this
        layer already knows the member is non-toggleable, without a
        driver query -- see :meth:`build`'s post-capture pass for why.
        Deliberately does not classify toggleability here -- only the
        node-handle delta; ``_core.is_node_toggleable`` runs in a
        separate pass in :meth:`build`, strictly after
        ``capturer.end()``."""
        after = self._core.capture_snapshot_nodes(stream)
        delta = sorted(set(after) - set(before))
        self._member_nodes.append(delta)
        self._member_structurally_toggleable.append(not skippable)

    def member(self, name_or_index) -> MemberHandle:
        """Resolve a name or registration-order index to this
        pipeline's stable :class:`~eagle._member_enable.MemberHandle`.
        Available any time after registration; does not require
        :meth:`build` (only :meth:`set_member_enabled` does, since
        toggleability is a build-time fact)."""
        idx = self._registry.resolve(name_or_index)
        return MemberHandle(idx, self._registry.name_of(idx))

    def set_member_enabled(self, handle_or_index, enabled: bool) -> GraphPipeline:
        """Enable or disable one registered member's launches on this
        instantiated graph, effective on the next :meth:`launch` -- no
        recapture, no change to graph structure (composition mode
        "enabled": capture once at full sibling concurrency, then flip
        driver-level enabled bits between replays). The host-paced
        sibling of the device-paced conditional (IF) node: where a
        conditional's predicate is re-read by an in-graph kernel on
        every replay, this toggles a driver bit from Python between
        replays, for zero per-replay gate cost -- the right tool when
        routing decisions are made in Python, not on-device. A
        member's captured node set never changes after :meth:`build`;
        this only flips whether that fixed node set runs. A disabled
        member's nodes become driver-level no-ops (any buffer it would
        have written is left untouched); an enabled member's nodes run
        exactly as captured. Requires CUDA >= 12.3 (the same floor the
        conditional facility already imposes on the compiled
        ``eagle._core`` extension). Raises
        :class:`~eagle._member_enable.NonToggleableMemberError`
        if :meth:`build` recorded this member as non-toggleable (its
        node set contains something other than kernel/memcpy/memset --
        most commonly a :class:`~eagle._conditional.Skippable`'s
        conditional node). :class:`~eagle._member_enable.UnknownMemberError`
        for a bad name or index, and ``RuntimeError`` if called before
        :meth:`build`.
        """
        if self._launcher is None:
            raise RuntimeError("call build() before set_member_enabled()")
        idx = self._registry.resolve(handle_or_index)
        if not self._member_toggleable[idx]:
            raise NonToggleableMemberError(
                f"member {self._registry.label(idx)} is not toggleable: its "
                "captured node set contains a node type other than "
                "kernel/memcpy/memset (e.g. a Skippable's conditional/IF "
                "node or a RepeatWhile's WHILE node) -- eagle can only "
                "enable/disable the node types CUDA "
                "itself supports toggling; compose this member without an "
                "inner skippable region, or leave it permanently enabled"
            )
        enabled = bool(enabled)
        for node in self._member_nodes[idx]:
            self._launcher.set_node_enabled(node, enabled)
        self._member_enabled[idx] = enabled
        return self

    def set_node_enabled(self, node: int, enabled: bool) -> GraphPipeline:
        """Enable/disable ONE raw captured node directly, bypassing
        this pipeline's own member registry. For a caller that tracks
        its own node attribution outside
        :meth:`add`/:meth:`add_concurrent`'s member bookkeeping. The
        same underlying call :meth:`set_member_enabled` makes per node
        (``Launcher.set_node_enabled``); this is only a narrower, public
        door to it for a caller already holding valid node handles
        (from :func:`~eagle._core.capture_snapshot_nodes`).

        ``node`` must be a real handle from this pipeline's own capture
        -- passing a foreign or stale one is undefined at the driver
        level. Requires :meth:`build` to have run."""
        if self._launcher is None:
            raise RuntimeError("call build() before set_node_enabled()")
        self._launcher.set_node_enabled(int(node), bool(enabled))
        return self

    def is_member_toggleable(self, handle_or_index) -> bool:
        """Whether :meth:`set_member_enabled` will accept this member (its
        captured node set is entirely kernel/memcpy/memset). Requires
        :meth:`build` to have run."""
        if self._launcher is None:
            raise RuntimeError("call build() before is_member_toggleable()")
        idx = self._registry.resolve(handle_or_index)
        return self._member_toggleable[idx]

    def member_nodes(self, handle_or_index) -> list:
        """Raw node handles (as ints) attributed to one registered
        member by :meth:`build` -- the per-member analogue of
        :meth:`node_labels`. A copy; mutating it has no effect. Requires
        :meth:`build` to have run."""
        if self._launcher is None:
            raise RuntimeError("call build() before member_nodes()")
        idx = self._registry.resolve(handle_or_index)
        return list(self._member_nodes[idx])

    def _run_concurrent(self, group, member_runs):
        """Fork ``group.members`` onto separate branch streams inside
        the current capture, then join -- the ``_ConcurrentGroup``
        dispatch for :meth:`add_concurrent`. ``group._fork`` was already
        constructed in :meth:`build`, before capture began; this only
        calls ``fork()``/``branch()``/``join()``, all legal mid-capture.
        Each member runs with the ambient sibling count set to
        ``len(group.members)`` -- the only place in the codebase that
        sets it to anything but the default 1 -- so an eagle kernel
        launched from inside a member can resolve a co-residency-aware
        block size. ``member_runs[i]`` is the pre-built
        weave runner for member ``i`` if it holds a conditional or a fork
        (``None`` otherwise, built via :meth:`_weave`). Each member's node-set
        attribution (:meth:`_record_member_`) is taken on its own
        branch stream, immediately before and after it runs -- capture
        is single-threaded host-side, so member ``i``'s launches fully
        enter the graph before member ``i+1``'s capture begins.
        """
        fork = group._fork
        fork.fork()
        try:
            siblings = len(group.members)
            for i, member in enumerate(group.members):
                branch = fork.branch(i)
                before = self._core.capture_snapshot_nodes(branch)
                with scoped_stream(branch):
                    with sibling_context(siblings):
                        run = member_runs[i]
                        if run is not None:
                            run()
                        else:
                            member()
                self._record_member_(before, branch, skippable=(run is not None))
        except Exception:
            # rejoin the branches so capture can end cleanly and the fork's
            # streams are not freed while still part of an open capture
            try:
                fork.join()
            except Exception:
                pass
            raise
        fork.join()

    def _weave(self, origin, item):
        """Pre-capture half of a structured step: the in-capture runner of
        ``item`` with its regions pre-built on ``origin`` (recursively: a
        region's children are built on its own body or branch stream), or
        ``None`` when ``item`` holds none. Every guard is evaluated
        device-side, by eagle's own setter kernels, on every replay. Dispatches
        on the exact type: ``RepeatWhile`` is not a ``Skippable`` subclass
        (0..N runs vs 0..1 runs)."""
        from ._graph_kinds import _Late, _Seq
        from .graph import ForkStage

        core = self._core
        if isinstance(item, _Late):
            item = item.fn if item.fn is not None else item.child
        if isinstance(item, (Skippable, RepeatWhile)):
            loop = isinstance(item, RepeatWhile)
            guard = item.guard
            count_ptr, baseline_ptr = guard._device_ptrs() if guard is not None else (0, 0)
            terms = dict(negate=guard.negate) if guard is not None else {}
            if loop:
                terms.update(loop_cap=item.cap, counter_ptr=item._counter_ptr())
                if item.limit is not None:
                    terms["limit_ptr"] = _device_ptr(item.limit, 0)
                if item.brk is not None:
                    terms["brk_ptr"] = _device_ptr(item.brk, 0)
            region = core.CaptureConditional(origin, count_ptr, baseline_ptr, **terms)
            body = region.body_stream()
            kids = [self._weave_or_call(body, p) for p in (item.parts if loop else (item.step,))]

            def go():
                with scoped_stream(region.begin()):
                    for kid in kids:
                        kid()
                region.end()
                self._setters[id(item)] = region.setter_nodes()
            return go
        if isinstance(item, Branches):
            guard = item.guard
            count_ptr, baseline_ptr = guard._device_ptrs()
            terms = dict(kind="switch", arms=len(item.arms)) if item.switch else dict(
                kind="if_else", negate=guard.negate)
            region = core.CaptureConditional(origin, count_ptr, baseline_ptr, **terms)
            kids = [self._weave_or_call(region.arm_stream(k), arm) for k, arm in enumerate(item.arms)]

            def go():
                streams = [region.begin(), *(region.arm_stream(k) for k in range(1, len(kids)))]
                for stream, kid in zip(streams, kids):
                    with scoped_stream(stream):
                        kid()
                region.end()
                self._setters[id(item)] = region.setter_nodes()
            return go
        if isinstance(item, ForkStage):
            fork = core.CaptureFork(origin, len(item.members), waits=len(item.syncs))
            for sync in item.syncs:
                sync.fork = fork
            kids = [self._weave_or_call(fork.branch(j), m) for j, m in enumerate(item.members)]

            def go():
                fork.fork()
                try:
                    for j, kid in enumerate(kids):
                        with scoped_stream(fork.branch(j)):
                            kid()
                finally:
                    fork.join()
            return go
        if isinstance(item, _Seq):
            kids = [self._weave(origin, p) or p for p in item.parts]
            if all(k is p for k, p in zip(kids, item.parts)):
                return None

            def go():
                for kid in kids:
                    kid()
            return go
        return None

    def _patch_setters(self, launcher, wrapper):
        """Re-point a conditional's setter kernels at the guard, limit and
        break cells ``wrapper`` holds now (arguments 1-3 of the setter, see
        ``CaptureConditional``); argument 0 and the partition tail keep their
        captured values."""
        guard = wrapper.guard
        count, base = guard._device_ptrs() if guard is not None else (0, 0)
        cells = [ctypes.c_uint64(count)] if getattr(wrapper, "switch", False) else [
            (ctypes.c_uint64 * 2)(count, base), ctypes.c_uint32(int(guard.negate) if guard else 0)]
        if isinstance(wrapper, RepeatWhile):
            cells.append(ctypes.create_string_buffer(struct.pack(
                "<IIQQQ", wrapper.cap, 0, wrapper._counter_ptr(),
                _device_ptr(wrapper.limit, 0) if wrapper.limit is not None else 0,
                _device_ptr(wrapper.brk, 0) if wrapper.brk is not None else 0)))
        params = [0, *(ctypes.addressof(c) for c in cells)]
        nodes = self._setters[id(wrapper)]
        launcher.set_kernel_params_many(nodes, [params] * len(nodes))

    def _weave_or_call(self, origin, item):
        woven = self._weave(origin, item)
        if woven is None:
            _warm(item, origin)         # a leaf of a region: its body or branch stream
        return woven or item

    def launch(self, n=1):
        """Replay the captured graph ``n`` times. ``launch(n)``
        guarantees all work previously enqueued on the stream eagle works
        on for the caller (``eagle.stream``) and the legacy default stream is visible to replay
        1.

        **A stream-ordering fix.** The pipeline's own stream is
        ``non_blocking=True`` precisely so capture never entangles the
        legacy default stream ordinary cupy/torch launches land on --
        but that means replay is not otherwise sequenced after
        host-side seeding (``buffer[...] = ...``) done on the caller's
        current or legacy stream. Under ambient GPU load the seed can
        lose the race and replay 1 reads pre-seed buffer contents. The
        fix: record an event on the caller's stream (``eagle.stream``) and on
        the legacy ``Stream.null`` (when different) and wait on both,
        on the pipeline's own stream, before the replay loop. This
        orders every consumer of :meth:`launch` for free, at the
        facility seam, with no host block (~1-2us/call). Exactly
        ``enqueue(n)`` followed by :meth:`synchronize` -- same events,
        same order, same host block, same return value. The two halves
        are also available separately (see :meth:`enqueue`) for a
        caller that wants several pipelines' replays in flight at once."""
        return self.enqueue(n).synchronize()

    def enqueue(self, n=1, *, pre_launch=None, seed_events=None):
        """Enqueue ``n`` replays on this pipeline's own stream and
        return immediately -- the non-blocking half of :meth:`launch`.
        ``launch(n)`` is ``enqueue(n)`` + :meth:`synchronize`, verbatim.
        Use this pair directly only when several independent pipelines
        should have their device work in flight simultaneously: enqueue
        them all first, then synchronize them in a second pass, so the
        total wall time approximates ``max`` over the pipelines rather
        than their ``sum``.

        The ordering (see :meth:`launch`) is applied here, not in
        :meth:`synchronize`: an event is recorded on the caller's
        current stream (and the legacy ``Stream.null`` when different)
        and waited on this pipeline's own stream before the replays are
        issued. ``pre_launch`` (optional) is a zero-arg callable run on
        this pipeline's own stream after the seed waits and before the
        replays -- the seam for copying per-launch varying data into
        this pipeline's buffers. ``seed_events`` (optional) are
        pre-recorded events to wait on instead of recording this
        pipeline's own -- the shared-event mode
        :meth:`eagle.compose.GraphComposer._async_launch_group` needs,
        one event pair recorded once and waited on every member's
        stream. An empty sequence means "I have already ordered this
        replay myself, issue no seed waits". **HAZARD 1 -- one
        in-flight enqueue per pipeline.** A second
        ``enqueue`` before the first has been synchronized re-records
        the same cached events; overlapping enqueues simply serialize
        on this pipeline's single stream, interleaving in a way the
        caller cannot control. Enqueue once, synchronize, then enqueue
        again.

        **HAZARD 2 -- the reverse write fence is gone.** ``enqueue``
        returns with the replay still in flight; the ordering events
        only say replay-after-seeds, nothing about writes issued
        after::

            pipe.enqueue()
            buf[...] = new_values  # RACE: the in-flight replay may read these
            pipe.synchronize()

        is a data race, silently. The discipline is: ``enqueue`` ->
        (only work that does not touch this pipeline's buffers) ->
        ``synchronize`` -> write; stage new inputs via ``pre_launch``
        instead. Raises ``RuntimeError`` if called before
        :meth:`build`."""
        if self._launcher is None:
            raise RuntimeError("call build() before launch()")
        refuse_in_capture("GraphPipeline.launch/enqueue")
        if seed_events is None:
            seed_events = _stream.seed_events(self._seeds)
        for event in seed_events:
            event.wait(self._sptr)

        if pre_launch is not None:
            with scoped_stream(self._sptr):
                pre_launch()

        for _ in range(int(n)):
            try:
                self._launcher.launch()
            except RuntimeError as exc:
                raise RuntimeError(f"eagle: graph replay of {self._kernel_list()}: the launch failed ({exc})") from None
        self._check("replay")
        for bound in self._scatter:
            _split.mark_pending(bound, self._sptr)
        return self

    def _kernel_list(self) -> str:
        return "[" + ", ".join(dict.fromkeys(self._kernels)) + "]" if self._kernels else "the captured steps"

    def _check(self, when: str) -> None:
        """Read the launch error left by the graph's ``when`` (``instantiate`` or ``replay``): a query, no wait."""
        _stream.check_launch(f"graph {self._kernel_list()} at {when}", getattr(self, "_device", -1), backend="cuda")

    def synchronize(self):
        """Block the host until this pipeline's enqueued replays have
        completed -- the blocking half of :meth:`launch`. Safe to call
        with nothing in flight (a cheap no-op query on an already-idle
        stream). Raises ``RuntimeError`` if called before
        :meth:`build`."""
        if self._launcher is None:
            raise RuntimeError("call build() before launch()")
        self._launcher.synchronize()
        _split.run_pending(self._sptr)
        return self

    def _launch_handles(self) -> _LaunchHandles:
        """Module-private: hand back this pipeline's own (stream,
        launcher) -- see :class:`_LaunchHandles` for what it is for.
        Never call this instead of :meth:`launch` for ordinary replay,
        or instead of :meth:`enqueue`/:meth:`synchronize` for the
        in-flight case -- those are the public, hazard-documented door.
        Raises ``RuntimeError`` if called before :meth:`build`."""
        if self._launcher is None:
            raise RuntimeError("call build() before _launch_handles()")
        return _LaunchHandles(self._sptr, self._launcher)

    @property
    def graph(self):
        return self._graph

    @property
    def stream(self) -> int:
        """This pipeline's own ``cudaStream_t``, as a raw integer handle
        (the family's shared ``stream`` name: the same value a DLPack
        consumer passes as ``__dlpack__(stream=...)``). For capture
        composition: a caller that needs to bind a cuBLAS/cuSOLVER-style
        handle to this pipeline's stream, or run warm-up passes before
        :meth:`build` captures, needs this exact stream -- launching on
        any other stream would race the graph. Read-only, valid for
        this pipeline's entire lifetime."""
        return self._sptr

    # -- introspection (proves the JIT launch really is a graph node) --------
    def _dot(self) -> str:
        if self._dot_str is None:
            raise RuntimeError("call build() first")
        return self._dot_str

    def num_nodes(self) -> int:
        """Number of kernel nodes in the captured graph."""
        return self._dot().count('shape="octagon"')

    def node_labels(self) -> list:
        """Kernel function names of the captured nodes, in declaration order."""
        return re.findall(r'label="\d+\n([^\n"]+)', self._dot())


def _debug_dot(captured) -> str:
    """Graphviz dot of a captured graph, via a short-lived temp file."""
    fd, path = tempfile.mkstemp(suffix=".dot")
    os.close(fd)
    try:
        return captured.debug_dot(path)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
