# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The capture-legal launch door: a plan bound to the caller's planes."""

from __future__ import annotations

import ctypes
from dataclasses import replace
import importlib
from typing import TYPE_CHECKING

from . import _alloc
from . import _bounded, _cell_rows, _counters, _index_set, _lane_bind, _layout, _split
from . import _core, _stream, arrays
from .launch import _current_device_ordinal
from .interop import _stream_handle as _handle_of
from .interop import scoped_stream
from . import exec as eexec
from .abi import DEVICE_CPU, DEVICE_CUDA
from .roles import OUTPUT_ROLES, PER_SAMPLE_ROLES
from .host_launch import ScalarHandle
from ._plan_pack import (
    _data_ptr,
    _integer_uniforms,
    _mutable_shapes,
    _pack_args,
    _pack_one,
)
from ._plan_planes import (
    FUSED_STEPS_SLOT,
    device_backend,
    _BIND_TARGETS,
    _adapt_planes,
    _check_bound_names,
    _check_plane,
    _declared_dtype,
    _check_uniform,
    _declared_widths,
    _plane_dtype,
    gathered,
    sample_spec,
    function_on,
    planes_device,
)
from .interop import BufferRefused

if TYPE_CHECKING:
    from .plan import Plan


def _token(framework: str) -> str:
    """The device token (``"cpu"`` or ``"cuda:N"`` for the current device) a ``framework`` bind allocates on."""
    return f"cuda:{_current_device_ordinal()}" if framework == "cupy" else "cpu"


def one_step_word(arg_spec, planes: dict, framework: str = "numpy") -> dict:
    """``planes`` plus a one-cell ``int64`` word of ``1`` under
    ``fused_steps`` when the artifact reads that word and the caller binds
    none, so a launch outside :func:`eagle.until_done` takes exactly one
    step, and a ``jump_seed`` of ``0`` for a ``jump=`` derivative that draws.
    ``framework`` is where the word lives (``"cupy"`` for a device
    bind, ``"numpy"`` otherwise). Any other artifact gets ``planes`` back
    unchanged."""
    spec = tuple(arg_spec)
    if ("uniform", "jump_seed") in spec and "jump_seed" not in planes:
        planes = {**planes, "jump_seed": 0}     # a hawk jump= derivative's draw key
    name = FUSED_STEPS_SLOT[1]
    if FUSED_STEPS_SLOT not in spec or name in planes:
        return planes
    return {**planes, name: _alloc.full(_token(framework), 1, 1, dtype=arrays.int64)}


def own_companions(plugin, planes: dict, framework: str = "numpy") -> dict:
    """``planes`` plus, for each compensated keyed sum whose target is bound,
    a zeroed companion of the target's shape that the caller did not bind: the
    plan owns it from here, so a launch or a replay allocates nothing for it."""
    owned = {comp: target for comp, target in _cell_rows.companions_of(plugin).items()
             if comp not in planes and target in planes}
    if not owned:
        return planes
    xp = _token(framework)
    return {**planes, **{comp: _alloc.zeros(xp, planes[target].shape, dtype=planes[target].dtype)
                         for comp, target in owned.items()}}


def _bind_plan(p: Plan, planes: dict, device=None, capacity=None) -> BoundPlan:
    """:meth:`Plan.bind`'s body — see that method for the contract. A split
    kernel binds each of its stages (:class:`eagle._split.SplitBound`)."""
    planes, count, capacity = _index_set.prefix_planes(p.plugin, planes, capacity)
    staged = _split.staged(p.plugin, planes)
    if staged is not p.plugin:
        p = replace(p, plugin=staged)
    from .gemm import _route

    if _route.routes(p):
        return _route.bind(p, planes, device)
    if _split.stages_of(p.plugin):
        bound = _split.SplitBound(p, planes, _bind_one, device=device)
    else:
        bound = _bind_one(p, planes, device)
    if capacity is not None:
        if capacity > bound.n:
            raise ValueError(f"eagle.plan.bind: capacity={capacity} is above the {bound.n} lanes the planes hold")
        bound._capacity, bound._count = capacity, count
    return bound


def _bind_one(p: Plan, planes: dict, device=None) -> BoundPlan:
    """One kernel's bind, for the GPU its planes live on (``device`` checked
    against them)."""
    plugin = p.plugin
    arg_spec = getattr(plugin, "arg_spec", None)
    if arg_spec is None:
        raise ValueError(
            "eagle.plan: plugin has no .arg_spec -- .bind() cannot pack args"
        )
    target = _BIND_TARGETS.get(p.structure.name)
    if target is None:
        raise ValueError(
            f"eagle.plan.bind: the capture-legal door serves the single-process "
            f"structures {sorted(_BIND_TARGETS)}, not {p.structure.name!r}: a "
            "rank/group run is a collective, and a collective has no single "
            "launch to record; drive it through Plan.run()"
        )
    attr, device_type, framework = target
    if device_type == DEVICE_CUDA and device_backend(plugin) != "cuda":
        raise BufferRefused(f"eagle.plan.bind: {getattr(plugin, 'name', 'this kernel')!r} runs on "
                            f"{device_backend(plugin)}, and a bound launch packs CUDA's by-value arguments; "
                            "run it with plan.run")
    on = None
    if device_type == DEVICE_CUDA:
        on = planes_device(arg_spec, planes, door="plan.bind", device=device)
        if on is None:
            on = _current_device_ordinal()
    elif device is not None:
        raise BufferRefused(f"eagle.plan.bind: device={device} names a CUDA device, "
                            "and this plan runs on the host")
    with _stream.on_device(on):      # allocations (the step word) land on the planes' GPU
        entry = getattr(plugin, attr, None)
        if entry is None:
            raise ValueError(
                f"eagle.plan.bind: this plan runs under eagle.exec.{p.structure.name} "
                f"but the plugin declares no .{attr} to launch"
            )

        planes = one_step_word(arg_spec, planes, framework)
        planes, origins = _from_views(planes, device_type)
        owned = tuple(pair for pair in _cell_rows.owned_pairs(plugin, planes)
                      if pair[0] in planes)
        planes = own_companions(plugin, planes, framework)
        widths = _declared_widths(plugin)
        planes, n, _dims = _lane_bind.bind_n(plugin, arg_spec, planes, widths, door="bind")
        _index_set.check_bound(plugin, arg_spec, planes, n)
        _check_bound_names(arg_spec, planes)
        planes, adapted = _adapt_planes(plugin, arg_spec, planes, door="bind")
        if n is None:
            n = _lane_bind.n_of(sample_spec(plugin, arg_spec), planes)
        parts = p.partitions_for(n)
        active = _active_count_plane(arg_spec, planes, parts, plugin)
        dtype = _plane_dtype(plugin)
        vec_mut, mat_mut = _mutable_shapes(plugin)
        compact = gathered(plugin)
        for role, name in arg_spec:
            if role == "nsamples":
                continue
            if role == "uniform":
                _check_uniform(name, planes[name])
            else:
                _check_plane(role, name, planes[name], n=n, dtype=dtype,
                             width=widths.get(name), framework=framework,
                             declared=_declared_dtype(plugin, name),
                             compact=role == "mat_in" and name in compact,
                             columns=_lane_bind.gather_columns(plugin, name, n))
                _lane_bind.check_sink(plugin, name, planes[name], n,
                                      _lane_bind.extents_of(plugin, planes), planes, door="bind")

        if device_type == DEVICE_CUDA:
            _refuse_local_memory(plugin, n, on)

        int_uniforms = _integer_uniforms(plugin)
        boxes, addrs = _pack_args(
            arg_spec, planes, planes, n, device_type,
            vec_mutables=vec_mut, mat_mutables=mat_mut, dtype=dtype,
            int_uniforms=int_uniforms,
        )
        return BoundPlan(
            p, arg_spec, dict(planes), n, parts, boxes, addrs,
            int(function_on(plugin, on) if on is not None else entry), device=on,
            device_type=device_type, framework=framework, dtype=dtype, widths=widths,
            vec_mutables=vec_mut, mat_mutables=mat_mut,
            int_uniforms=int_uniforms, active_count=active,
            copies=[a for a in adapted.values() if a.scratch is not None], origins=origins,
            owned=owned,
        )


def _from_views(planes: dict, device_type) -> tuple:
    """``(planes, origins)``: each :class:`eagle.interop.BufferView` plane as
    a zero-copy array, and ``(name, producer, address)`` for each, so a
    launch can refuse a producer whose data moved since the bind."""
    from .interop import BufferView, to_array

    views = {nm: v for nm, v in planes.items() if isinstance(v, BufferView)}
    if not views:
        return planes, ()
    planes = dict(planes)
    for nm, view in views.items():
        planes[nm] = to_array(view)
    return planes, tuple((nm, v._obj, v.ptr) for nm, v in views.items())


def _producer_ptr(obj) -> int:
    """The current data address of a producer (torch, or any array protocol)."""
    ptr = getattr(obj, "data_ptr", None)
    if callable(ptr):
        return int(ptr())
    face = (getattr(obj, "__cuda_array_interface__", None)
            or getattr(obj, "__array_interface__", None))
    return int(face["data"][0])


def _active_count_plane(arg_spec, planes, parts, plugin):
    """The bound active-set count plane, when the artifact reads an index
    map (:mod:`eagle._active_set`'s ``active_map``/``active_count``), else
    ``None``. Such a kernel addresses samples through one map over the whole
    batch, so a plan split into several partitions is refused here: each
    partition would index the map from its own base and no longer follow the
    live samples."""
    from ._active_set import COUNT_PLANE, MAP_PLANE

    declared = {name for role, name in arg_spec if role == "lookup"}
    if not {MAP_PLANE, COUNT_PLANE} <= declared:
        return None
    if len(parts) != 1:
        raise ValueError(
            f"eagle.plan.bind: this artifact reads an active-set index map "
            f"({MAP_PLANE!r}/{COUNT_PLANE!r}), which addresses the whole batch; "
            f"bind it under a single partition, not {len(parts)}"
        )
    from ._active_set import check_bound_planes, check_group

    check_group(plugin, planes[COUNT_PLANE])
    check_bound_planes(planes[MAP_PLANE], [
        (role, name, planes[name]) for role, name in arg_spec
        if name in planes and name not in (MAP_PLANE, COUNT_PLANE)])
    return planes[COUNT_PLANE]


class BoundPlan:
    """A :class:`Plan` with its argument block already packed over the
    caller's own planes — the thing a captured consumer holds.

    It owns the packed host-side mirror block and a reference to every
    plane those mirrors point at (a captured graph holds raw device
    pointers, so a plane freed too early reads as a correct answer once and
    somebody else's memory afterwards), but no plane itself: nothing here
    is uploaded, cast or copied home, and nothing is allocated at launch. The
    one plane made at bind is the companion of a compensated keyed sum
    (:func:`own_companions`), which this plan owns, folds into its target
    after each launch through the kernel's fold entry
    (:func:`eagle._cell_rows.fold_steps`) and replays reuse.

    The bound block is a snapshot, frozen at bind; :meth:`rebind` changes
    only the slots it is given."""

    __slots__ = (
        "plan", "_arg_spec", "_planes", "_n", "_parts", "_boxes", "_addrs",
        "_entry", "_device", "_device_type", "_framework", "_dtype", "_widths",
        "_vec_mutables", "_mat_mutables", "_int_uniforms", "_slot_of",
        "_active_count", "_copies", "_persist_fn", "_range_fn",
        "_gen", "_origins", "_fold", "_owned", "_team", "_capacity", "_count",
    )

    #: Sentinel for "not yet looked up" (the persist/range entry's own cupy
    #: Function object is never falsy, but comparing by identity against a
    #: dedicated sentinel is still cheaper and clearer than relying on that).
    _PERSIST_UNRESOLVED = object()

    def __init__(self, plan, arg_spec, planes, n, parts, boxes, addrs, entry, *,
                 device=None, device_type, framework, dtype, widths, vec_mutables,
                 mat_mutables, int_uniforms=frozenset(), active_count=None,
                 copies=(), origins=(), owned=()):
        self.plan = plan
        self._arg_spec = tuple(arg_spec)
        self._planes = planes
        self._n = int(n)
        self._parts = tuple(parts)
        self._boxes = list(boxes)
        self._addrs = list(addrs)
        self._entry = entry
        #: The CUDA device the planes live on (``None`` for a host plan).
        self._device = device
        self._device_type = device_type
        self._framework = framework
        self._dtype = dtype
        self._widths = widths
        self._vec_mutables = vec_mutables
        self._mat_mutables = mat_mutables
        self._int_uniforms = int_uniforms
        self._slot_of = {name: i for i, (_role, name) in enumerate(self._arg_spec)}
        # the bound active-set count plane (see _active_count_plane), or None
        self._active_count = active_count
        # sample-major planes copied at bind (eagle._layout.Adapted):
        # refreshed before each launch, written ones copied back after
        self._copies = {a.name: a for a in copies}
        for a in self._copies.values():
            self._warm(a)
        # the persist/range entries' cupy Functions, looked up lazily (not
        # every bound plan's launch ever uses them) and cached once resolved
        self._persist_fn = BoundPlan._PERSIST_UNRESOLVED
        self._range_fn = BoundPlan._PERSIST_UNRESOLVED
        # bumped by rebind: a prepared launch block packed before it is stale
        self._gen = 0
        # (name, producer, address) of each plane bound from a BufferView
        self._origins = tuple(origins)
        # {target: companion} of the companions eagle made at bind
        self._owned = dict(owned)
        # (threads, grid, tail boxes) of a team stage (see team_stage), else None
        self._team = None
        # the largest sample count and the count plane of a prefix kernel bound with capacity= (else None)
        self._capacity = self._count = None
        # the owned companions' fold entries, launched after the kernel
        self._fold = (_cell_rows.fold_steps(plan.plugin, self._planes, owned, device)
                      if owned else None)

    def _check_origins(self) -> None:
        """Refuse a launch once the producer of a plane bound from a
        :class:`eagle.interop.BufferView` moved its data (``param.data =
        ...``, ``load_state_dict(assign=True)``): the plane would read the old
        storage. One address read per such plane."""
        for name, obj, ptr in self._origins:
            if _producer_ptr(obj) != ptr:
                raise ValueError(
                    f"eagle.plan: plane {name!r} was rebound (its data pointer moved); "
                    "bind the new tensor (with FSDP or AMP master weights, bind the "
                    "tensor the optimizer updates)")

    def _warm(self, a) -> None:
        """Run both copies once at bind, so a launch recorded into a graph
        never compiles a copy kernel mid-capture (value-preserving: the
        scratch was just made from the caller's array)."""
        a.copy_in()
        if a.writes:
            a.copy_back()

    @property
    def n(self) -> int:
        """The sample count this block was packed for (frozen at bind)."""
        return self._n

    def device_capacity(self) -> int:
        """The safe "no active-set rebuild" bound at this bound plan's
        kernel/device (see :func:`eagle._launch_policy.latency_regime_capacity`
        — the smaller of hardware residency and the issue-pipe saturation
        point, NOT residency alone). ``0`` for a host-team plan, or when
        device/kernel properties are unavailable; the caller
        (:mod:`eagle._until_done`'s auto policy) treats ``0`` as "unknown",
        which never satisfies ``n <= capacity``. By module name (not a
        top-level import), matching :meth:`launch`'s own lazy
        ``eagle.launch`` lookup -- this stays import-cycle-free."""
        if self._device_type != DEVICE_CUDA:
            return 0
        _launch = importlib.import_module("eagle.launch")
        from ._launch_policy import latency_regime_capacity

        return latency_regime_capacity(
            _launch._device_props(self._device), _launch._kernel_attrs(self._entry)
        )

    def _persist_demand(self) -> int:
        """Threads per SM the persistent launch asks for on this device (the
        register-bound test in :mod:`eagle._bounded` reads it)."""
        from ._launch_policy import persistent_demand

        _launch = importlib.import_module("eagle.launch")
        scalar_type = getattr(self.plan.plugin, "scalar_type", None) or "float64"
        return persistent_demand(_launch._device_props(self._device), scalar_type)

    def _entry_fn(self, loaded, name: str):
        """Entry ``name`` of ``loaded``'s module as loaded for the planes' GPU."""
        if self._device is not None and hasattr(loaded, "function"):
            return loaded.function(self._device, name)
        return loaded.function(self._device if self._device is not None else importlib.import_module("eagle.launch")._current_device_ordinal(), name)

    def entry_reports(self) -> tuple:
        """The launch policy's view of this plan's device entries: one
        :class:`eagle._bounded.EntryReport` per entry present (the plain
        kernel, ``<kernel>_range``, ``<kernel>_persist``) with its registers,
        local memory, whether a spill-free register bound is in force, and the
        threads per SM it leaves resident. Empty for a host-team plan."""
        if self._device_type != DEVICE_CUDA:
            return ()
        plugin = self.plan.plugin
        keep = getattr(plugin, "_keepalive", ())
        loaded = keep[-1] if keep else None
        module = getattr(loaded, "_modules", None)   # the modules loaded per device
        name = getattr(plugin, "name", None)
        if module is None or not name:
            return ()
        reports = [_bounded.entry_report(loaded, name, self._entry_fn(loaded, name), device=self._device)]
        for suffix, resolve in (("range", self.range_entry), ("persist", self.persist_entry)):
            if resolve() is not None:
                reports.append(_bounded.entry_report(
                    loaded, f"{name}_{suffix}", self._entry_fn(loaded, f"{name}_{suffix}"),
                    self._persist_demand() if suffix == "persist" else None, device=self._device))
        return tuple(reports)

    def persist_entry(self):
        """This bound plan's ``<kernel>_persist`` cupy ``Function`` --
        same compiled unit as the fused entry (hawk's
        ``hawk.emit.cuda.persist_entry``). ``None`` when unavailable: a
        host-team plan, a non-automatic kernel, or an artifact built
        before the persist entry existed. Resolved once, from the loaded
        device module the plugin's ``_keepalive`` already holds -- no new
        compile, no new module load."""
        if self._persist_fn is not BoundPlan._PERSIST_UNRESOLVED:
            return self._persist_fn
        fn = None
        if self._device_type == DEVICE_CUDA:
            plugin = self.plan.plugin
            keep = getattr(plugin, "_keepalive", ())
            loaded = keep[-1] if keep else None
            module = getattr(loaded, "_modules", None)   # the modules loaded per device
            name = getattr(plugin, "name", None)
            if module is not None and name:
                try:
                    fn = _bounded.entry(loaded, f"{name}_persist",
                                        self._entry_fn(loaded, f"{name}_persist"),
                                        self._persist_demand(), device=self._device)
                except Exception:
                    fn = None
        self._persist_fn = fn
        return fn

    def launch_persist(self, stream=None, *, grid, counter, util=None,
                      block: int = 256, steps=None, stepsum=None,
                       chunk: int = 32, prepared=None) -> None:
        """Launch ``<kernel>_persist`` once -- the persistent launch's whole
        shape: at each chunk head the lanes of a warp without a sample
        claim the next ones together off ``counter`` until the partition's
        own ``count``, an already-Terminated sample skipped, each running up
        to the bound ``fused_steps`` word's budget before writing back; a
        lane whose sample commits mid-chunk waits, masked, for the next head.
        No WHILE graph, no active-set map, no policy kernel -- this one call
        is the whole run.

        ``grid`` is the block count and ``block`` the block size -- the
        caller's own choice, both geometry knobs this method does not
        resolve itself (:func:`eagle._launch_policy.persistent_geometry` is
        the documented rule a caller derives them from, from the entry's own
        register-limited occupancy and the SM count; ``block=256`` here is
        only a bare fallback for a caller that does not); ``block`` is a
        multiple of 32, as the entry runs whole warps. ``counter`` is a
        one-element uint32 cupy array the caller has already memset to 0
        (not done here, so a caller replaying this inside a captured graph
        can fold the reset into a graph node instead). ``util`` is an
        optional 2-element uint64 cupy array the caller has zeroed (the
        steps run, and the slots: 32 lanes times ``chunk`` per warp per chunk
        head, so ``util[0] / util[1]`` is the run's slot fill); omitted, the
        entry gets a null pointer and skips counting. ``steps`` is an optional one-element uint32 cupy
        array the caller has zeroed: the entry maxes each sample's steps
        taken in this launch into it (the run's exact step count); omitted,
        a null pointer and no report. The entry's trailing ABI is
        ``base, count, nSamples, hawk_next, hawk_util, hawk_steps, hawk_stepsum,
        hawk_chunk``; ``stepsum`` is an optional one-element uint64 cupy
        array the caller has zeroed, into which the entry adds every step it
        executes (the run's total; omitted, a null pointer and no report).
        ``chunk`` is the steps between chunk heads, a power of two from 1 to
        2**20: shorter chunks idle a finished lane less and run more heads.
        Any chunk leaves the same results.

        Refused for anything but a single, contiguous partition -- the
        only shape the persist entry's ``base``/``count`` pair means.
        ``prepared`` (from :meth:`prepare_persist`) skips the checks and the
        packing and only launches: the other arguments are then unread."""
        if prepared is not None:
            return prepared(stream)
        return self.prepare_persist(
            grid=grid, counter=counter, util=util, block=block, steps=steps,
            stepsum=stepsum, chunk=chunk)(stream)

    def prepare_persist(self, *, grid, counter, util=None, block: int = 256,
                        steps=None, stepsum=None, chunk: int = 32):
        """:meth:`launch_persist`'s checks and argument packing done ONCE:
        returns ``call(stream=None)`` that only issues the driver launch (a
        resident runner's per-run cost). The packed block is re-made if
        :meth:`rebind` ran since. ``chunk`` is the steps a lane runs between two
        fetches, passed as the entry's trailing ``hawk_chunk`` uint32 (a power of
        two; an artifact whose persist entry predates it ignores the argument)."""
        fn = self.persist_entry()
        if fn is None:
            raise ValueError(
                "eagle.plan: this bound plan has no persist entry to launch "
                "(BoundPlan.persist_entry() returned None -- not an automatic "
                "kernel, not built for CUDA, or the artifact predates it)"
            )
        if len(self._parts) != 1:
            raise ValueError(
                "eagle.plan: BoundPlan.launch_persist needs exactly one "
                f"contiguous partition, got {len(self._parts)}"
            )
        part = self._parts[0]
        if int(block) <= 0 or int(block) % 32:
            raise ValueError(
                "eagle.plan: BoundPlan.launch_persist runs whole warps; pass a "
                f"block size that is a multiple of 32 (got {block})"
            )
        chunk = int(chunk)
        if not 1 <= chunk <= 2**20 or chunk & (chunk - 1):
            raise ValueError(
                "eagle.plan: BoundPlan.launch_persist takes a chunk that is a "
                f"power of two from 1 to 2**20 (got {chunk}); 32 is the default"
            )
        # hawk_next is a uint32 the lanes keep fetching from until they pass
        # count: count plus one overshooting fetch per lane must not wrap it
        if part.count + int(grid) * int(block) > 2**32:
            raise ValueError(
                "eagle.plan: BoundPlan.launch_persist runs fewer than 2**32 "
                f"samples per launch (count {part.count:,} plus "
                f"{int(grid) * int(block):,} lanes); split the batch"
            )
        util_ptr = 0 if util is None else _data_ptr(util)
        steps_ptr = 0 if steps is None else _data_ptr(steps)
        stepsum_ptr = 0 if stepsum is None else _data_ptr(stepsum)
        extra = (
            ctypes.c_longlong(part.base), ctypes.c_longlong(part.count),
            ctypes.c_longlong(part.n_samples),
            ctypes.c_void_p(_data_ptr(counter)), ctypes.c_void_p(util_ptr),
            ctypes.c_void_p(steps_ptr), ctypes.c_void_p(stepsum_ptr),
            ctypes.c_uint(chunk),
        )
        grid, block = int(grid), int(block)
        ptr = int(fn.kernel.ptr)
        addrs = self._addrs + [ctypes.addressof(box) for box in extra]
        packed = [self._gen, list(addrs)]

        def call(stream=None) -> None:
            if packed[0] != self._gen:
                addrs = self._addrs + [ctypes.addressof(box) for box in extra]
                packed[:] = [self._gen, list(addrs)]
            params = packed[1]
            handle = _stream_handle(stream, self._device)
            _core.launch_raw(ptr, (grid, 1, 1), (block, 1, 1), params, handle, device=_ordinal(self._device))

        return call

    @property
    def _declared_block(self):
        """The artifact's ``launch.block`` (``None`` when it states none): the
        exact threads per block every device launch of this plan uses."""
        return getattr(self.plan.plugin, "block", None)

    def range_entry(self):
        """This bound plan's ``<kernel>_range`` cupy ``Function`` -- an
        automatic kernel's contiguous-range sibling entry (same cubin as
        the kernel's own entry; for an active-set kernel
        ``active_map``/``active_count`` ride along in the SAME packed
        argument block, bound but never read), which also reports the
        launch's exact step count. ``None`` when unavailable: a host-team
        plan, a non-automatic kernel, or a unit built without hawk's
        ``HAWK_FAST_ENTRIES=1`` define. Resolved once,
        same lazy pattern as :meth:`persist_entry`."""
        if self._range_fn is not BoundPlan._PERSIST_UNRESOLVED:
            return self._range_fn
        fn = None
        if self._device_type == DEVICE_CUDA:
            plugin = self.plan.plugin
            keep = getattr(plugin, "_keepalive", ())
            loaded = keep[-1] if keep else None
            module = getattr(loaded, "_modules", None)   # the modules loaded per device
            name = getattr(plugin, "name", None)
            if module is not None and name:
                try:
                    fn = _bounded.entry(loaded, f"{name}_range",
                                        self._entry_fn(loaded, f"{name}_range"),
                                        device=self._device)
                except Exception:
                    fn = None
        self._range_fn = fn
        return fn

    def launch_range(self, stream=None, *, block=None, steps=None, stepsum=None,
                     prepared=None) -> None:
        """Launch ``<kernel>_range`` once over this bound plan's single
        contiguous partition -- an active-set automatic kernel's fast-path
        equivalent of the plain kernel's own :meth:`launch`: the SAME packed
        argument block the map entry uses (``active_map``/``active_count``
        included, unread), plus ``base, count, nSamples, hawk_steps,
        hawk_stepsum``; no
        counter, no util (that is the persist entry's own shape,
        :meth:`launch_persist`). ``steps`` is an optional one-element uint32
        cupy array the caller has zeroed, into which the entry maxes each
        sample's steps taken (the launch's exact step count); omitted, a
        null pointer and no report. ``stepsum`` is the persist entry's
        one-element uint64 total of executed steps (:meth:`launch_persist`).
        The entry itself picks single-step vs fused from the bound
        ``fused_steps`` word (1 vs anything else); this call does not choose.

        ``block`` (``None``: resolved) takes the SAME policy :meth:`launch`
        already resolves its own block with (:func:`eagle.launch._resolved_block`
        -> ``eagle._launch_policy.resolve_block``, keyed off this plan's own
        entry -- the range entry shares its cubin/registers, so the same
        block size applies); the grid follows
        :class:`eagle.exec.DeviceKernel`'s own grid-from-count rule, over
        ``count`` samples densely (one lane per sample, no work-stealing).
        A count of 0 launches nothing.

        Refused for anything but a single, contiguous partition -- the only
        shape the range entry's ``base``/``count`` pair means.
        ``prepared`` (from :meth:`prepare_range`) skips the checks, the
        block/grid resolution and the packing and only launches."""
        if prepared is not None:
            return prepared(stream)
        return self.prepare_range(block=block, steps=steps, stepsum=stepsum)(stream)

    def prepare_range(self, *, block=None, steps=None, stepsum=None):
        """:meth:`launch_range`'s checks, block/grid resolution and argument
        packing done ONCE: returns ``call(stream=None)`` that only issues the
        driver launch (a count of 0 launches nothing). The packed block is
        re-made if :meth:`rebind` ran since."""
        fn = self.range_entry()
        if fn is None:
            raise ValueError(
                "eagle.plan: this bound plan has no range entry to launch "
                "(BoundPlan.range_entry() returned None -- not an automatic "
                "active-set kernel, not built for CUDA, or the artifact "
                "predates it)"
            )
        if len(self._parts) != 1:
            raise ValueError(
                "eagle.plan: BoundPlan.launch_range needs exactly one "
                f"contiguous partition, got {len(self._parts)}"
            )
        part = self._parts[0]
        if part.count <= 0:
            return lambda stream=None: None
        _launch = importlib.import_module("eagle.launch")
        resolved = int(_launch._resolved_block(self._entry, part.count, block,
                                               declared=self._declared_block))
        grid = int(eexec.DeviceKernel.grid(part.count, resolved))
        extra = (
            ctypes.c_longlong(part.base), ctypes.c_longlong(part.count),
            ctypes.c_longlong(part.n_samples),
            ctypes.c_void_p(0 if steps is None else _data_ptr(steps)),
            ctypes.c_void_p(0 if stepsum is None else _data_ptr(stepsum)),
        )
        ptr = int(fn.kernel.ptr)
        addrs = self._addrs + [ctypes.addressof(box) for box in extra]
        packed = [self._gen, list(addrs)]

        def call(stream=None) -> None:
            if packed[0] != self._gen:
                addrs = self._addrs + [ctypes.addressof(box) for box in extra]
                packed[:] = [self._gen, list(addrs)]
            params = packed[1]
            handle = _stream_handle(stream, self._device)
            _core.launch_raw(ptr, (grid, 1, 1), (resolved, 1, 1), params, handle, device=_ordinal(self._device))

        return call

    @property
    def partitions(self) -> tuple:
        """The :class:`eagle.exec.Partition` triples :meth:`launch` issues,
        in order (resolved at bind)."""
        return self._parts

    @property
    def names(self) -> tuple:
        """The bound names, in ``arg_spec`` order."""
        return tuple(name for _role, name in self._arg_spec)

    @property
    def planes(self):
        """The bound values by name (read-only): the arrays the packed block
        points at (or, for a sample-major plane, the component-major view
        that was packed)."""
        from types import MappingProxyType

        return MappingProxyType(self._planes)

    def __repr__(self) -> str:
        return (
            f"BoundPlan({self.plan.structure.name}, n={self._n}, "
            f"partitions={len(self._parts)}, names={list(self.names)})"
        )

    def set_count(self, m: int, stream=None) -> None:
        """Run only the first ``m`` lanes of a prefix kernel bound with ``capacity=``: one stream-ordered write of the
        count plane (no host wait; legal between replays of a captured graph, which then runs at ``m`` with no
        re-capture, rebind or build). ``m`` above the capacity is refused by name; lanes at or past ``m`` keep their
        outputs. Writing the plane yourself instead is your contract: nothing then checks it."""
        _set_count(self, m, stream)

    def _kernel_name(self) -> str:
        return str(getattr(self.plan.plugin, "name", None) or getattr(self.plan.plugin, "kernel", "?"))

    def _named(self, call, *args, **kw):
        """``call(*args, **kw)``, a launch failure re-raised naming this plan's kernel."""
        try:
            return call(*args, **kw)
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"eagle: kernel {self._kernel_name()!r}: the launch failed ({exc})") from None

    def team_stage(self, threads: int, grid: int, lanes: int) -> None:
        """Make this plan a team stage of a split kernel: :meth:`launch` then issues ``grid`` blocks
        of ``threads`` threads (one block per work item: a lane, a key, a chunk or a target cell),
        with the tail ``(0, grid, lanes)`` the stage reads, and nothing else. Fixed at bind."""
        self._team = (int(threads), int(grid),
                      (ctypes.c_longlong(0), ctypes.c_longlong(grid), ctypes.c_longlong(lanes)))

    def _launch_team(self, stream) -> None:
        """:meth:`launch` of a team stage: one launch of exactly ``grid`` blocks (a stage with no
        work launches nothing)."""
        threads, grid, tail = self._team
        if self._origins:
            self._check_origins()
        if grid == 0:
            return None
        if self._device_type == DEVICE_CPU:
            if stream is not None:
                raise ValueError(
                    "eagle.plan: a host_team run has no stream to issue on; "
                    f"got stream={stream!r}")
            # one call over the whole grid: a stage reads its own work count (a scatter's cells, a sum's
            # keys) off ``count``, so a tiled launch would hand it a fraction
            eexec.HostTeam.run_serial(self._entry, self._addrs, eexec.Partition(0, grid, tail[2].value))
            return None
        handle = _stream_handle(stream, self._device)
        addrs = self._addrs + [ctypes.addressof(box) for box in tail]
        if _split.COLLECT.names is not None:
            _split.COLLECT.names.append(self._kernel_name())
        self._named(_core.launch_raw, self._entry, (grid, 1, 1), (threads, 1, 1), addrs, handle,
                    device=_ordinal(self._device))
        _stream.check_launch(self._kernel_name(), _ordinal(self._device), backend="cuda")
        return None

    def launch(self, stream=None, *, grid=None, block=None) -> None:
        """Issue this plan's launches — one per partition — and nothing
        else. Returns ``None``: the answers are already in the caller's own
        planes.

        ``stream`` is the CUDA stream to issue on (an int, or anything
        carrying ``.ptr``); ``None`` resolves to the framework's current
        stream at launch time, not at bind, since the stream a graph
        captures on is not the one the plan was bound on. A host_team run
        has no stream and is refused one.

        ``grid`` is refused (eagle derives it from each partition's
        ``count``); ``block=None`` defers to eagle's launch-policy resolver
        (``eagle.launch._resolved_block``), the same one the v1 door
        consults."""
        if grid is not None:
            raise ValueError(
                "eagle.plan: BoundPlan.launch takes no grid — eagle derives it "
                f"from each partition's own count; got grid={grid!r}"
            )
        if self._team is not None:
            return self._launch_team(stream)
        addrs = self._addrs
        if self._origins:
            self._check_origins()
        if self._device_type == DEVICE_CPU:
            if stream is not None:
                raise ValueError(
                    "eagle.plan: a host_team run has no stream to issue on; "
                    f"got stream={stream!r}"
                )
            parts = self._parts
            if self._active_count is not None:
                # host live count is a free read: split only [0, count)
                live = min(int(self._active_count[0]), self._n)
                if live <= 0:
                    return None
                parts = (eexec.Partition(0, live, self._n),)
            copies = self._copies.values()
            for a in copies:
                a.copy_in()
            for part in parts:
                eexec.HostTeam.run(self._entry, addrs, part)
            for entry, part in self._fold or ():     # O(slots): serial, no team to wake
                eexec.HostTeam.run_serial(entry, addrs, part)
            for a in copies:
                if a.writes:
                    a.copy_back()
            return None
        # by module name: eagle exports a `launch` function that shadows the
        # submodule, and a per-call lookup picks up a consumer's monkeypatch
        _launch = importlib.import_module("eagle.launch")
        handle = _stream_handle(stream, self._device)
        if _split.COLLECT.names is not None:
            _split.COLLECT.names.append(self._kernel_name())
        if self._copies:
            # the copies ride the launch's own stream: ordered, no sync
            with _stream.on_device(self._device), scoped_stream(handle):
                for a in self._copies.values():
                    a.copy_in()
        for part in self._parts:
            self._named(
                eexec.DeviceKernel.run,
                self._entry, addrs, part, stream=handle, device=self._device,
                block=int(_launch._resolved_block(self._entry, part.count, block, self._device,
                                                  self._declared_block)),
                backend="cuda",
            )
        for entry, part in self._fold or ():
            self._named(eexec.DeviceKernel.run, entry, addrs, part, stream=handle, device=self._device,
                        backend="cuda")
        _stream.check_launch(self._kernel_name(), _ordinal(self._device), backend="cuda")
        if self._copies:
            with _stream.on_device(self._device), scoped_stream(handle):
                for a in self._copies.values():
                    if a.writes:
                        a.copy_back()
        return None

    def _swap(self, name, value):
        """``rebind`` for one plane without its checks, for a caller that
        holds the invariants (same shape, dtype and device: ``Graph._rebind``).
        A plane with a layout copy, an origin or an active count takes the
        checked path."""
        slot = self._slot_of[name]
        role = self._arg_spec[slot][0]
        if (self._copies or self._origins or self._active_count is not None
                or role in ("uniform", "nsamples") or self._widths.get(name, 1) > 1):
            return self.rebind(**{name: value})
        self._planes[name] = value
        box = self._boxes[slot]
        if type(box) is ScalarHandle and box.samples == self._n:       # same extent: move the pointer
            box.data = _data_ptr(value)
            self._gen += 1
            return self
        box = _pack_one(
            role, name, self._planes, self._planes, self._n,
            self._device_type, vec_mutables=self._vec_mutables,
            mat_mutables=self._mat_mutables, dtype=self._dtype,
            int_uniforms=self._int_uniforms,
        )
        self._boxes[slot] = box
        self._addrs[slot] = ctypes.addressof(box)
        self._gen += 1
        return self

    def clear(self, *names) -> None:
        """Zero each named output plane in place, and the compensation
        companion eagle owns for it: the call for a caller who starts a new
        epoch (or a new replay) with an empty sink. Zeroing only the target
        would leave the companion's old error terms to be folded into the next
        run. A name with no owned companion (a plain policy, or a companion
        the caller bound) has just the target zeroed; a companion the caller
        bound is theirs to clear. Call it between launches or replays; it is
        not a node inside a captured graph."""
        valid = tuple(nm for role, nm in self._arg_spec
                      if role in OUTPUT_ROLES
                      and nm not in _cell_rows.companions_of(self.plan.plugin))
        stray = [nm for nm in names if nm not in valid]
        if stray:
            raise ValueError(f"eagle.plan.clear: {stray} are not bound output planes "
                             f"(valid: {list(valid)})")
        with _stream.on_device(self._device):
            for nm in names:
                self._planes[nm].fill(0)
                comp = self._owned.get(nm)
                if comp is not None:
                    self._planes[comp].fill(0)

    @_layout.door
    def rebind(self, /, **changed):
        """Re-pack only the named slots — one box per name, in one call: for
        a resident pipeline whose planes move (a double-buffered state
        swaps) while the plan, partitions and sample count stay the same.
        ``self`` is positional-only, as ``Plan.run``'s and ``Plan.bind``'s
        are.

        A rebound plane is checked exactly as the original was, at the same
        frozen ``n`` — a different length is a different run and must be
        bound afresh. Returns this same :class:`BoundPlan`, updated in
        place; it cannot change a launch already recorded into a graph,
        only what the NEXT capture or launch sees."""
        for name, value in changed.items():
            slot = self._slot_of.get(name)
            if slot is None:
                raise ValueError(
                    f"eagle.plan.rebind: {name!r} is not a bound name "
                    f"(bound: {list(self.names)})"
                )
            role = self._arg_spec[slot][0]
            self._guard_broadcast(name, value)
            if role == "nsamples":
                raise ValueError(
                    f"eagle.plan.rebind: {name!r} is the 'nsamples' role, which "
                    "is derived from the bound planes and never bound"
                )
            if role == "uniform":
                _check_uniform(name, value)
            else:
                a = None
                value = _lane_bind.flatten(self.plan.plugin, self._arg_spec, {name: value},
                                           self._widths, door="rebind")[name]
                width = self._widths.get(name, 1)
                compact = role == "mat_in" and name in gathered(self.plan.plugin)
                if role in PER_SAMPLE_ROLES and width > 1 and not compact:
                    a = _layout.adapt(name, value, (width,),
                                      writes=role in OUTPUT_ROLES)
                    if a is not None:
                        value = a.native
                _check_plane(role, name, value, n=self._n, dtype=self._dtype,
                             width=self._widths.get(name),
                             framework=self._framework,
                             declared=_declared_dtype(self.plan.plugin, name),
                             compact=compact,
                             columns=_lane_bind.gather_columns(self.plan.plugin, name, self._n))
                _lane_bind.check_sink(self.plan.plugin, name, value, self._n,
                                      _lane_bind.extents_of(self.plan.plugin, {name: value}),
                                      door="rebind")
                self._copies.pop(name, None)
                if a is not None and a.scratch is not None:
                    self._copies[name] = a
                    self._warm(a)
            self._planes[name] = value
            self._origins = tuple(o for o in self._origins if o[0] != name)
            if self._active_count is not None:
                from ._active_set import COUNT_PLANE

                if name == COUNT_PLANE:
                    self._active_count = value
            box = _pack_one(
                role, name, self._planes, self._planes, self._n,
                self._device_type, vec_mutables=self._vec_mutables,
                mat_mutables=self._mat_mutables, dtype=self._dtype,
                int_uniforms=self._int_uniforms,
            )
            self._boxes[slot] = box
            self._addrs[slot] = ctypes.addressof(box)
        self._renew_companions(changed)
        self._gen += 1
        _counters.bump("rebinds")  # only on a completed rebind
        return self

    def _guard_broadcast(self, name: str, value) -> None:
        """A plane of a hawk kernel built to read it broadcast keeps the pattern
        it was bound with (hawk's rule, :mod:`hawk._broadcast`)."""
        source = getattr(self.plan.plugin, "_hawk_source", None)
        if source is not None and name in (getattr(source[0], "broadcast", None) or ()):
            from hawk import _broadcast

            _broadcast.guard_rebind(source[0], name, self._planes[name], value)

    def _renew_companions(self, changed: dict) -> None:
        """After a rebind: the owned companion of each rebound target cleared
        in place, or made afresh (and its slot re-packed) when the new target
        has another shape, so no residual of the old target folds into it."""
        renewed = False
        for target, comp in self._owned.items():
            if target not in changed or comp in changed:
                continue
            held, new = self._planes[comp], self._planes[target]
            if held.shape == new.shape:
                with _stream.on_device(self._device):
                    held.fill(0)
                continue
            with _stream.on_device(self._device):
                self._planes.update(own_companions(self.plan.plugin, {target: new},
                                                   self._framework))
            slot = self._slot_of[comp]
            box = _pack_one(
                self._arg_spec[slot][0], comp, self._planes, self._planes, self._n,
                self._device_type, vec_mutables=self._vec_mutables,
                mat_mutables=self._mat_mutables, dtype=self._dtype,
                int_uniforms=self._int_uniforms,
            )
            self._boxes[slot] = box
            self._addrs[slot] = ctypes.addressof(box)
            renewed = True
        if renewed:     # the fold runs over the new target's slots
            self._fold = _cell_rows.fold_steps(self.plan.plugin, self._planes,
                                               tuple(self._owned.items()), self._device)


def _stream_handle(stream, device=None) -> int:
    """The raw stream a launch issues on, as an int. ``None`` resolves to the open ``eagle.stream`` scope for
    ``device`` (else the legacy default stream), read late (at launch, not at bind)."""
    return _stream.current(device) if stream is None else _handle_of(stream)


def _set_count(bound, m, stream) -> None:
    """:meth:`BoundPlan.set_count` / :meth:`eagle._split.SplitBound.set_count`: write ``bound``'s count plane."""
    if bound._capacity is None:
        raise ValueError("eagle.plan.set_count: this plan was not bound with capacity= (a prefix kernel's run-time "
                         "count); bind it with bind(..., capacity=n_max)")
    if bound._device is None:
        _index_set.write_count(bound._count, m, bound._capacity)
        return
    with _stream.on_device(bound._device):
        _index_set.write_count(bound._count, m, bound._capacity, _stream_handle(stream, bound._device))


def _ordinal(device) -> int:
    """The seam's device argument: the planes' CUDA ordinal, ``-1`` (the stream's or the memory's) for none."""
    return -1 if device is None else device


def _refuse_local_memory(plugin, n: int, device) -> None:
    """Refuse at bind a device kernel whose per-thread local memory (the plugin's ``local_bytes``, from the sidecar) over the
    threads the device keeps resident would not fit its free memory (or passes the per-thread limit), naming
    the kernel and the bytes. A sidecar without the fields is not checked."""
    per = getattr(plugin, "local_bytes", None)
    if not per:
        return
    name = getattr(plugin, "name", None) or getattr(plugin, "kernel", "?")
    limit = getattr(plugin, "local_limit", None)
    if limit and per > limit:
        raise ValueError(f"eagle.plan.bind: kernel {name!r} needs {per:,} bytes of local memory per thread, past the "
                         f"device limit of {limit:,}")
    _launch = importlib.import_module("eagle.launch")
    props = _launch._device_props(-1 if device is None else device)
    resident = min(int(n), int(props.get("multiProcessorCount", 0)) * int(props.get("maxThreadsPerMultiProcessor", 0))
                   ) if props else int(n)
    need, free = per * resident, _split._free_bytes(device)
    if need > free:
        raise ValueError(
            f"eagle.plan.bind: kernel {name!r} keeps {per:,} bytes of local memory per thread "
            f"({getattr(plugin, 'local_source', 'sidecar')}) over {resident:,} resident threads = {need:,} bytes, but the "
            f"device has {free:,} bytes free; the launch would fail")
