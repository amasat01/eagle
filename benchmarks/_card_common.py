# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Helpers the performance cards share.

``perf_card/perf_card.py`` (GPU; the RKF7(8) ensemble),
``perf_card/cpu_card.py`` (its CPU twin) and ``perf_card/feature_card.py``
each define a workload, its arms and the card they write; what
they have in common lives here: number formatting, the median/IQR statistic,
the ``# >>> code:NAME`` snippet markers, the device and software facts, the
memory probes' process protocol, the cold/warm compile-time loop and the
Nsight Systems kernel pass.

The cards import this file by path (``sys.path`` gets the ``benchmarks``
directory, which is not a package), so it never shadows a module of another
repository. Nothing here imports a GPU library at import time.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import platform
import re
import sqlite3
import statistics
import subprocess
import sys
import time
import tempfile

# --------------------------------------------------------------------------- #
# Formatting (pure: the rendered tables depend on these exactly)
# --------------------------------------------------------------------------- #
DASH = "–"


def fmt_time(seconds):
    """Three significant digits in s, ms, µs or ns (the RK4 cards)."""
    if seconds is None:
        return DASH
    for scale, unit in ((1.0, "s"), (1e-3, "ms"), (1e-6, "µs")):
        if float(f"{seconds:.3g}") >= scale:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds * 1e9:.3g} ns"


def fmt_rate(value):
    """Scientific notation, three significant digits (the RK4 cards)."""
    if value is None:
        return DASH
    mantissa, exp = f"{value:.2e}".split("e")
    return f"{mantissa}e{int(exp)}"


def fmt_pct(fraction):
    return DASH if fraction is None else f"{100.0 * fraction:.2g} %"


def fmt_time_si(seconds):
    """Three significant digits in s, ms or µs (the RK7(8) cards)."""
    if seconds is None:
        return DASH
    if seconds >= 1:
        return f"{seconds:.3g} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.3g} ms"
    return f"{seconds * 1e6:.3g} µs"


def fmt_rate_si(value):
    """Three significant digits with a k/M/G/T prefix (the RK7(8) cards)."""
    if value is None:
        return DASH
    for div, unit in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if value >= div:
            return f"{value / div:.3g} {unit}"
    return f"{value:.3g}"


def fmt_pct_si(fraction):
    return DASH if fraction is None else f"{100 * fraction:.2g}%"


def fmt_mib(nbytes):
    return DASH if nbytes is None else f"{nbytes / 2**20:.3g} MiB"


def fmt_x(value):
    return DASH if value is None else f"{value:.3g}×"


# --------------------------------------------------------------------------- #
# CPU memory net of the benchmark harness's own copies
# --------------------------------------------------------------------------- #
#: The RK4 CPU card's eagle arms copy omega and zeta into separate float64
#: planes (16 bytes per sample) and their ``download()`` returns copies of x, v
#: (float64) and k (uint32), another 20 bytes per sample. eagle needs neither:
#: it runs on the caller's planes and the caller reads x, v and k in place.
HARNESS_COPY_BYTES_PER_SAMPLE = 16 + 20
#: The RK4 CPU card's eagle arms (the others have no harness-only copies).
_HARNESS_COPY_ARMS = ("eagle_term", "eagle_compact", "eagle_reorder")


def harness_copy_bytes(arm, n, card_kind):
    """Bytes the benchmark harness holds for `arm` at `n` samples that eagle
    itself does not need. Only the RK4 CPU card's eagle arms have any
    (``card_kind`` "rk4_cpu"); the RK7(8) CPU card's arms all copy their
    outputs alike, so it stays raw, and so does every GPU card."""
    if card_kind == "rk4_cpu" and arm.startswith(_HARNESS_COPY_ARMS):
        return HARNESS_COPY_BYTES_PER_SAMPLE * n
    return 0


def net_peak_bytes(row, card_kind):
    """The CPU peak memory a table shows for a card's memory `row`: the
    measured ``peak_bytes`` less `harness_copy_bytes`. A result that would be
    negative shows the measured value (below 1 MiB the allocator reuses
    memory already resident at the baseline). The card keeps the raw reading."""
    peak = row["peak_bytes"]
    net = peak - harness_copy_bytes(row["arm"], row["n"], card_kind)
    return net if net >= 0 else peak


# --------------------------------------------------------------------------- #
# Statistics and small facts
# --------------------------------------------------------------------------- #
def median_iqr(values):
    """Median and interquartile range (inclusive quartiles), with the samples."""
    q = (statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1
         else [values[0]] * 3)  # a smoke run has one repetition
    return {"median": statistics.median(values), "iqr": q[2] - q[0],
            "q1": q[0], "q3": q[2], "samples": list(values)}


def trimmed(values):
    """The GPU card's statistic over its timed runs: ``mean`` of the runs minus
    the single highest and the single lowest (12 runs -> the middle 10), with
    ``lo``/``hi`` the range of those kept runs; ``median`` and ``iqr``
    (inclusive quartiles) are over all the runs, ``samples`` is every run."""
    vals = sorted(values)
    if len(vals) < 3:
        raise ValueError("trimmed needs at least 3 values")
    kept = vals[1:-1]
    q = statistics.quantiles(vals, n=4, method="inclusive")
    return {"mean": statistics.fmean(kept), "lo": kept[0], "hi": kept[-1],
            "median": statistics.median(vals), "iqr": q[2] - q[0],
            "samples": list(values)}


def center(stat):
    """The one number a card's wall statistic stands for: the trimmed mean
    when the card carries one, else the median (CPU and RK7(8) cards)."""
    return stat["mean"] if "mean" in stat else stat["median"]


def md5(path):
    return hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()


def version_of(module):
    try:
        return __import__(module).__version__
    except Exception:  # not installed: the arm cannot have run
        return None


def which(name):
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = pathlib.Path(d) / name
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def tool_name(path):
    """The bare executable name (``g++``), never the local absolute path a
    discovery function (``which``, ``hawk.targets.machine("host")``) resolved
    it to -- a committed card must not leak the build box's directory layout
    (conda env path, username) the way a raw discovery path does. Callers
    that record a tool's identity in a card dict call this instead of
    storing the resolved path verbatim."""
    return pathlib.Path(path).name if path else path


def find_absolute_paths(value, _key=""):
    """[(dotted key path, value), ...] for every string anywhere inside
    `value` (recursively, through dicts/lists/tuples) that is an absolute
    filesystem path -- the generic half of the "no absolute path in a card"
    gate, so a future field that starts recording one has the same net
    `tool_name` gives the compiler field."""
    hits = []
    if isinstance(value, str):
        # a "||"-joined identity ("path||version||digest") is checked part by part
        if any(os.path.isabs(part) for part in value.split("||")):
            hits.append((_key or "<root>", value))
    elif isinstance(value, dict):
        for k, v in value.items():
            hits.extend(find_absolute_paths(v, f"{_key}.{k}" if _key else str(k)))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            hits.extend(find_absolute_paths(v, f"{_key}[{i}]"))
    return hits


#: Schema tag of the small demo cards under ``demo_cards/``.
DEMO_SCHEMA = "raptor-perf-card/1"


def utc_now_iso():
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_card(card, json_path, md_text, md_path):
    """Write a demo card and its markdown; refuse, writing neither, a card that carries an absolute path."""
    hits = find_absolute_paths(card)
    if hits:
        raise ValueError(f"card carries an absolute path: {hits}")
    json_path.write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")
    md_path.write_text(md_text)


def demo_facts(script, example, example_script):
    """The facts block of a demo card; the device fields are None without a GPU."""
    try:
        device, peak = device_facts()[:2]
    except Exception:  # no GPU or no cupy: the dry path
        device = peak = None
    return {
        "device": device, "peak": peak, "software": software(),
        "script_md5": md5(script),
        "example_script_md5": md5(example.__file__),
        "example_script": example_script,
        "generated_utc": utc_now_iso(),
    }


def demo_md(card, name, dry_note):
    """The markdown of a demo card; ``dry_note`` explains why a dry run is not the real measurement."""
    lines = [f"# {name} card", ""]
    if card.get("dry"):
        lines += ["**DRY RUN -- not authoritative, and not the same "
                  f"measurement as the real card** ({dry_note}).", ""]
    lines += [f"Schema: `{card['schema']}`  ·  generated {card['facts']['generated_utc']}",
             "", "## Facts", "", "```json", json.dumps(card["facts"], indent=2, sort_keys=True),
             "```", "", "## Results", "", "```json",
             json.dumps(card["results"], indent=2, sort_keys=True), "```", ""]
    return "\n".join(lines)


def cpu_model():
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            out = ""
        return out or platform.processor() or None
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def cpu_display_name(card_path, model):
    """The name a generator prints for a CPU card: the ``name`` that
    ``benchmarks/device_names.json`` gives the card's file stem, else the card's
    own ``model`` string. ``card_path`` is a card under ``benchmarks/<family>/``."""
    card_path = pathlib.Path(card_path)
    table = card_path.parent.parent / "device_names.json"
    try:
        entry = json.loads(table.read_text()).get(card_path.stem)
    except OSError:
        entry = None
    return entry["name"] if isinstance(entry, dict) and entry.get("name") else model


def _hawk_or_none():
    """hawk when installed: a card run always has it; assembling saved parts needs none."""
    try:
        import hawk
    except ImportError:
        return None
    return hawk


def git_commit(module, short=False):
    """``<commit>[-dirty]`` of the repository holding ``module``, or None."""
    if module is None:
        return None
    root = pathlib.Path(module.__file__).resolve().parent
    try:
        rev = subprocess.run(["git", "-C", str(root), "rev-parse",
                              *(["--short"] if short else []), "HEAD"],
                             capture_output=True, text=True, timeout=30)
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain",
                                "--untracked-files=no"],
                               capture_output=True, text=True, timeout=30)
        if rev.returncode == 0:
            return rev.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def backend_versions():
    """``{backend name: "<version> (door <door>)"}`` of every backend hawk found, as its manifest states them."""
    hawk = _hawk_or_none()
    if hawk is None:
        return {}
    from hawk import backends
    return {name: f"{b.version} (door {b.door})" for name, b in sorted(backends.found().items())}


def release_string():
    """``hawk X, <backend> Y (door Z), ...`` of the installed packages (written into every card by the run)."""
    hawk = _hawk_or_none()
    backends = ", ".join(f"{name} {version}" for name, version in backend_versions().items())
    return ", ".join([f"hawk {getattr(hawk, '__version__', None)}", *([backends] if backends else [])])


def no_arm_ran(card):
    """True when no arm anywhere in ``card`` has status ok: the card is still written (every row with its reason), but the
    step that wrote it failed, so a smoke run stops before the full one and a full run reports it instead of finishing."""
    def statuses(x):
        if isinstance(x, dict):
            if isinstance(x.get("status"), str):
                yield x["status"]
            for v in x.values():
                yield from statuses(v)
        elif isinstance(x, list):
            for v in x:
                yield from statuses(v)
    return not any(s == "ok" for s in statuses(card))


def no_arm_ran_exit(card):
    """main()'s return code for a written card: 1 (with the reason on stderr) when no arm ran, else 0."""
    if no_arm_ran(card):
        print("no arm of this card ran (see each row's status): the step failed", file=sys.stderr, flush=True)
        return 1
    return 0


def record_provenance(card_path):
    """Record the release, the backend versions and the hawk commit of this run for ``card_path`` in
    ``benchmarks/card_provenance.json``."""
    prov_path = pathlib.Path(__file__).resolve().with_name("card_provenance.json")
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {
        "schema": "eagle-card-provenance-1", "cards": {}}
    prov["release"] = release_string()
    rel = pathlib.Path(card_path).resolve().relative_to(prov_path.parent.parent)
    prov["cards"][str(rel)] = {"backends": backend_versions(), "hawk": git_commit(_hawk_or_none()),
                               "source": "written by the run"}
    prov_path.write_text(json.dumps(prov, indent=1) + "\n")


def software(modules=("numpy", "cupy", "torch", "jax", "jaxlib", "warp")):
    """Versions and commits of the GPU cards' software."""
    hawk = _hawk_or_none()

    return {"python": platform.python_version(),
            **{m: version_of(m) for m in modules},
            "hawk": getattr(hawk, "__version__", None),
            "backends": backend_versions(), "hawk_commit": git_commit(hawk),
            "platform": platform.platform(), "cpu": cpu_model(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}


def verify_xvk(outs, ref_arm, nstop, atol):
    """The RK4 cards' agreement check, before any timing counts: every arm's
    ``(x, v, k)`` reaches exactly the stop steps, and its x and v agree with
    ``ref_arm``'s within ``atol``; returns {arm: its largest difference}."""
    import numpy as np

    ref = outs[ref_arm]
    worst = {}
    for arm, (x, v, k) in outs.items():
        assert np.array_equal(k, nstop), f"{arm}: step counts differ from the stop steps"
        d = max(float(np.max(np.abs(x - ref[0]))), float(np.max(np.abs(v - ref[1]))))
        assert d <= atol, f"{arm}: state differs from {ref_arm} by {d:.3e} > {atol:.1e}"
        worst[arm] = d
    return worst


# --------------------------------------------------------------------------- #
# Host memory (Linux /proc)
# --------------------------------------------------------------------------- #
def status_kib(field):
    """A ``/proc/self/status`` field in KiB; None where there is no /proc (macOS)."""
    try:
        text = pathlib.Path("/proc/self/status").read_text()
    except OSError:
        return None
    m = re.search(rf"^{field}:\s+(\d+)", text, re.M)
    return int(m.group(1)) if m else 0


def reset_host_peak():
    """Reset the process's peak-RSS mark (VmHWM, and with it ru_maxrss) to
    the current RSS (Linux ``/proc/self/clear_refs`` value 5)."""
    try:
        pathlib.Path("/proc/self/clear_refs").write_text("5")
        return True
    except OSError:
        return False


# --------------------------------------------------------------------------- #
# The code snippets: ``# >>> code:NAME`` ... ``# <<< code:NAME`` blocks
# --------------------------------------------------------------------------- #
_CODE_MARK = re.compile(r"^\s*# (>>>|<<<) code:(\S+)\s*$")


def code_spans(path):
    """{name: {"first_line", "last_line", "lines"}} of every marked block of
    ``path`` (lines = the code between the markers)."""
    out, open_ = {}, {}
    for i, line in enumerate(pathlib.Path(path).read_text().splitlines(), 1):
        m = _CODE_MARK.match(line)
        if not m:
            continue
        kind, name = m.groups()
        if kind == ">>>":
            assert name not in open_ and name not in out, f"code block {name} opened twice"
            open_[name] = i
        else:
            start = open_.pop(name)
            out[name] = {"first_line": start + 1, "last_line": i - 1, "lines": i - start - 1}
    assert not open_, f"unclosed code blocks: {sorted(open_)}"
    return out


def code_text(path):
    """{name: source lines} of every marked block of ``path`` (markers excluded)."""
    text = pathlib.Path(path).read_text().splitlines()
    return {name: text[s["first_line"] - 1:s["last_line"]]
            for name, s in code_spans(path).items()}


def count_code_lines(lines):
    """Non-blank, non-comment lines."""
    return sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))


def arm_code(blocks, arm_blocks, arms):
    """{"blocks": every marked block, "arms": {arm: its blocks and their total
    line count}} -- the RK4 cards' record of each arm's snippet."""
    return {"blocks": blocks,
            "arms": {a: {"blocks": list(arm_blocks[a]),
                         "lines": sum(blocks[b]["lines"] for b in arm_blocks[a])}
                     for a in arms}}


# --------------------------------------------------------------------------- #
# Rendering pieces several cards share
# --------------------------------------------------------------------------- #
def fastest_lines(rows, labels, fmt=fmt_time):
    """The "Fastest arm by median wall time" list of one table's rows."""
    rows = [r for r in rows if "wall_s" in r]    # a row that did not run has no time
    trimmed_stat = any("mean" in r["wall_s"] for r in rows)
    lines = ["Fastest arm by mean wall time (middle 10 of 12 runs):" if trimmed_stat
             else "Fastest arm by median wall time:", ""]
    for n in sorted({r["n"] for r in rows}):
        at_n = sorted((r for r in rows if r["n"] == n), key=lambda r: center(r["wall_s"]))
        best, second = at_n[0], at_n[1]
        ratio = center(second["wall_s"]) / center(best["wall_s"])
        lines.append(
            f"- N = {n:,}: {labels[best['arm']]} ({fmt(center(best['wall_s']))}), then "
            f"{labels[second['arm']]} ({fmt(center(second['wall_s']))}, "
            f"{ratio:.3g}× the time)")
    return lines


def fit_section(card, labels):
    """The "Where each tool fits" section (empty when the card has no notes)."""
    fit = card.get("fit")
    if not fit:
        return []
    lines = ["### Where each tool fits", "", fit["intro"], ""]
    lines += [f"- **{labels[arm]}.** {fit['arms'][arm]}" for arm in card["arms"]]
    return lines + [""]


def compile_table(comp, labels, fmt, trailer):
    """The GPU cards' "Compile time" section (rows naming several arms)."""
    if not comp.get("rows"):
        return []
    lines = ["### Compile time", "", comp["method"], "",
             "| arm | compiled | cold (median of 3) | warm (median of 3) |",
             "|---|---|---:|---:|"]
    for r in comp["rows"]:
        lines.append(f"| {', '.join(labels[a] for a in r['arms'])} | {r['what']} "
                     f"| {fmt(r['cold_s']['median'])} | {fmt(r['warm_s']['median'])} |")
    return lines + ["", "No compile step: " + ", ".join(labels[a] for a in comp["none"])
                    + trailer, ""]


def wins(card):
    """({arm: cells where it is fastest}, number of cells) over the card's
    (distribution, max_steps, n) cells."""
    cells = {}
    for r in card["results"]:
        cells.setdefault((r["distribution"], r["max_steps"], r["n"]), []).append(r)
    out = {a: 0 for a in card["arms"]}
    for rs in cells.values():
        out[min(rs, key=lambda r: center(r["wall_s"]))["arm"]] += 1
    return out, len(cells)


# --------------------------------------------------------------------------- #
# GPU state and facts
# --------------------------------------------------------------------------- #
def sync():
    import cupy as cp

    cp.cuda.Device().synchronize()


def torch_empty_cache():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def trim_pools():
    """Return every caching allocator's free blocks to the driver (Warp's
    stream-ordered pool: release threshold 0, so it keeps nothing it does not
    use past a synchronisation)."""
    if "warp" in sys.modules:
        wp = sys.modules["warp"]
        wp.set_mempool_release_threshold("cuda:0", 0)
        wp.synchronize()
    if "cupy" in sys.modules:
        cp = sys.modules["cupy"]
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    torch_empty_cache()


def probe_sync():
    """Synchronise every GPU library this process has imported."""
    if "cupy" in sys.modules:
        sys.modules["cupy"].cuda.Device().synchronize()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def _device_bytes(pynvml, h, pid):
    for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
        if p.pid == pid and p.usedGpuMemory is not None:
            return int(p.usedGpuMemory), "nvml per-process used memory"
    return int(pynvml.nvmlDeviceGetMemoryInfo(h).used), "nvml device used memory"


def process_device_bytes(bus_id):
    """(bytes, source): the device memory the driver accounts to THIS process
    on the timed GPU (NVML's per-process used memory), or, where the driver
    does not report per process, the device's whole used memory."""
    import pynvml

    pynvml.nvmlInit()
    try:
        return _device_bytes(pynvml, pynvml.nvmlDeviceGetHandleByPciBusId(bus_id), os.getpid())
    finally:
        pynvml.nvmlShutdown()


class DevicePeak:
    """The most :func:`process_device_bytes` reads while the ``with`` block
    runs, sampled every ``period_s``: a reading after the run misses what a
    library used and handed back before it (the masked arms return their
    temporaries after each run), while the caching allocators hold their
    working set through the run, where a sample sees it."""

    def __init__(self, bus_id, period_s=0.002):
        self.bus_id, self.period_s, self.peak, self._error = bus_id, period_s, 0, None

    def __enter__(self):
        import threading

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _sample(self):
        import pynvml

        try:
            pynvml.nvmlInit()
            try:
                h, pid = pynvml.nvmlDeviceGetHandleByPciBusId(self.bus_id), os.getpid()
                while True:
                    self.peak = max(self.peak, _device_bytes(pynvml, h, pid)[0])
                    if self._stop.wait(self.period_s):
                        break
            finally:
                pynvml.nvmlShutdown()
        except Exception as err:  # noqa: BLE001 - handed to the caller in __exit__
            self._error = err

    def __exit__(self, exc_type, *exc):
        self._stop.set()
        self._thread.join()
        if exc_type is None and self._error is not None:
            raise RuntimeError(f"device peak sampler on {self.bus_id}: {self._error}") from self._error


GPU_STATE_FIELDS = ("clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,"
                    "utilization.gpu,power.draw,pstate")


def gpu_state(bus_id):
    """Clocks, temperature and utilisation of the timed GPU (nvidia-smi)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={bus_id}", f"--query-gpu={GPU_STATE_FIELDS}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return dict(zip(GPU_STATE_FIELDS.split(","), [s.strip() for s in out.split(",")]))


def _nvml_handle(bus_id):
    """An NVML device handle for ``bus_id``, or None (NVML unavailable or the
    bus id does not resolve) -- the caller falls back to nvidia-smi."""
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetHandleByPciBusId(bus_id)
    except Exception:  # pynvml missing, no driver, bad bus id, ...
        return None


def nvml_sm_clock_mhz(bus_id):
    """One-shot SM clock reading in MHz through NVML (``nvmlDeviceGetClockInfo``),
    or None when NVML is not usable here."""
    try:
        import pynvml

        h = _nvml_handle(bus_id)
        if h is None:
            return None
        return float(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
    except Exception:
        return None


class ClockPoller:
    """Samples the timed GPU's SM clock and temperature while the
    repetitions run, so the card records the clock the numbers were measured
    at, not an idle reading. Prefers NVML (``nvml_site`` on PYTHONPATH): an
    in-process call cheap enough to sample every 0.2 s, which still gets
    several samples inside a short window (N=64, S=100 timed cells can run
    under a second, where a 1 Hz nvidia-smi subprocess poll often gets none).
    Falls back to polling nvidia-smi once a second when NVML is not usable in
    this process; the returned dict's "source" field names which one ran."""

    def __init__(self, bus_id):
        import threading

        self._bus_id = bus_id
        self._handle = _nvml_handle(bus_id)
        self._samples = []
        self._label = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll_nvml(self):
        import pynvml

        while not self._stop.wait(0.2):
            try:
                sm = pynvml.nvmlDeviceGetClockInfo(self._handle, pynvml.NVML_CLOCK_SM)
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
                temp = pynvml.nvmlDeviceGetTemperature(
                    self._handle, pynvml.NVML_TEMPERATURE_GPU)
                self._samples.append({"clocks.sm": sm, "utilization.gpu": util,
                                      "temperature.gpu": temp, "label": self._label})
            except Exception:
                pass

    def _poll(self):
        if self._handle is not None:
            self._poll_nvml()
            return
        while not self._stop.wait(1.0):
            st = gpu_state(self._bus_id)
            if st is not None:
                self._samples.append({**st, "label": self._label})

    def mark(self, label):
        """Tag the samples taken from now on with ``label`` (an arm's name), so
        :meth:`stop` reports each label's own median clock."""
        self._label = label

    def stop(self):
        self._stop.set()
        self._thread.join()

        def col(key):
            vals = []
            for st in self._samples:
                try:
                    vals.append(float(st[key]))
                except (KeyError, ValueError, TypeError):
                    pass
            return vals

        sm, temp, util = col("clocks.sm"), col("temperature.gpu"), col("utilization.gpu")
        source = ("NVML nvmlDeviceGetClockInfo(NVML_CLOCK_SM), sampled every 0.2 s"
                   if self._handle is not None else
                   "nvidia-smi clocks.sm, sampled every 1 s (NVML unavailable)")
        if not sm:
            return {"samples": 0, "source": source}
        by_label = {}
        for st in self._samples:
            if st.get("label") is not None and st.get("clocks.sm") is not None:
                by_label.setdefault(st["label"], []).append(float(st["clocks.sm"]))
        return {"samples": len(sm), "sm_clock_mhz_min": min(sm),
                "sm_clock_mhz_by_label": {k: statistics.median(v) for k, v in by_label.items()},
                "sm_clock_mhz_median": statistics.median(sm),
                "sm_clock_mhz_max": max(sm),
                "temperature_c_max": max(temp) if temp else None,
                "utilization_pct_median": statistics.median(util) if util else None,
                "source": source}


def load_avg_1m():
    """The 1-minute load average (``os.getloadavg()``), or None on a platform
    that does not support it."""
    try:
        return os.getloadavg()[0]
    except OSError:
        return None


def toolchain():
    """What built and ran the card's kernels: the host C++ compiler hawk
    resolves (bare name, version, identity digest), nvcc, the Python, and the
    name of the environment file the run was started from (``$RAPTOR_ENV_FILE``, None
    when the run was not started from one). A number whose compiler is
    unknown cannot be reproduced, so every card records this."""
    out = {"env_file": tool_name(os.environ.get("RAPTOR_ENV_FILE")),
           "python": platform.python_version(),
           "host_compiler": None, "nvcc": None}
    try:
        from hawk.targets import machine

        # the identity is "path||version||digest": keep the bare name
        path, sep, rest = machine("host")["tools"]["compiler"]["identity"].partition("||")
        out["host_compiler"] = tool_name(path) + sep + rest
    except Exception as exc:  # the card still runs; the gap is recorded
        out["host_compiler"] = f"unavailable ({type(exc).__name__})"
    try:
        r = subprocess.run(["nvcc", "--version"], capture_output=True, text=True,
                           timeout=30)
        out["nvcc"] = r.stdout.strip().splitlines()[-1] if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    return out


#: SASS opcodes counted as a DP (double-precision) issue slot: fused
#: multiply-add, multiply, add, the predicate-setting compare the step/error
#: control uses, and the multi-function unit (reciprocal/sqrt family) --
#: the same opcode family cuobjdump prints for compute capability 6.x-9.x.
SASS_DP_OPCODES = ("DFMA", "DMUL", "DADD", "DSETP", "MUFU")
_SASS_OPCODE_RE = re.compile(
    r"\b(" + "|".join(SASS_DP_OPCODES) + r")(?:\.[A-Z0-9]+)*\b")


def sass_dp_instruction_count(code_path, arch):
    """Static DP-instruction count (DFMA/DMUL/DADD/DSETP/MUFU) of
    ``code_path`` -- a ``.cubin`` hawk/nvcc already produced is dumped as
    is; a ``.ptx`` is compiled for ``arch`` (e.g. "sm_61", the device's own
    compute capability) with the CUDA toolkit's own ``ptxas`` first, so the
    count is the SASS ptxas actually selects for this device, not a hand
    count of the hawk-emitted source. Returns ``{"count", "method"}`` or
    None when the toolchain (ptxas/cuobjdump) is not on PATH, no ``.cubin``/
    ``.ptx`` is given, or the compile/dump fails; never raises."""
    cuobjdump = which("cuobjdump")
    if cuobjdump is None:
        return None
    code_path = pathlib.Path(code_path)
    try:
        if code_path.suffix == ".cubin":
            cubin, built = code_path, "the cubin hawk's build already produced"
        elif code_path.suffix == ".ptx":
            ptxas = which("ptxas")
            if ptxas is None:
                return None
            tmp = tempfile.TemporaryDirectory(prefix="sass_count_")
            cubin = pathlib.Path(tmp.name) / "k.cubin"
            out = subprocess.run([ptxas, f"-arch={arch}", "-O3", str(code_path),
                                  "-o", str(cubin)], capture_output=True, text=True,
                                 timeout=120)
            if out.returncode != 0:
                return None
            built = f"ptxas -arch={arch} -O3 of the hawk-emitted PTX"
        else:
            return None
        dump = subprocess.run([cuobjdump, "--dump-sass", str(cubin)],
                              capture_output=True, text=True, timeout=120)
        if dump.returncode != 0:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    count = len(_SASS_OPCODE_RE.findall(dump.stdout))
    return {"count": count, "method": (
        f"cuobjdump --dump-sass of {built}; occurrences of "
        + "/".join(SASS_DP_OPCODES) + " (every opcode modifier, e.g. DFMA.RZ, "
        "counted once) over the whole compiled module")}


def host_hot_loop_fp_simd_counts(binary_path, symbol_substr):
    """Packed vs scalar double-precision FP instruction counts of the
    function(s) whose disassembly symbol contains ``symbol_substr`` in
    ``binary_path`` (``objdump -d``) -- the EXECUTED hot loop, not a
    whole-file vectorisation count (a whole-.so count can say "vectorised"
    while the hot loop runs the scalar remainder). Returns
    ``{"packed", "scalar", "method"}`` or None when ``objdump`` is missing,
    the binary cannot be disassembled, or no matching symbol is found."""
    objdump = which("objdump")
    if objdump is None or not pathlib.Path(binary_path).is_file():
        return None
    try:
        out = subprocess.run([objdump, "-d", "--demangle", str(binary_path)],
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    lines = out.stdout.splitlines()
    blocks, cur = [], None
    for line in lines:
        if line.endswith(">:") and symbol_substr in line:
            cur = []
            blocks.append(cur)
        elif cur is not None and line and not line[:1].isspace() and ">:" in line:
            cur = None  # a new, unrelated symbol starts
        elif cur is not None:
            cur.append(line)
    if not blocks:
        return None
    body = "\n".join(line for block in blocks for line in block)
    counts = fp_simd_counts(body)
    return {**counts, "method": (
        "objdump -d --demangle; x86: vfmadd*/vmul*/vadd*/vsub* with the pd (packed double) vs sd (scalar "
        "double) suffix; aarch64: fmla/fmls/fmul/fadd/fsub/fmad/fmsb and fmadd/fmsub on .2d (NEON) or z.d "
        "(SVE) registers are packed, on d registers scalar; counted only inside "
        f"the symbol(s) matching '{symbol_substr}'")}


_A64_OPS = r"(?:fmla|fmls|fmul|fadd|fsub|fmad|fmsb|fnmla|fnmls|fmadd|fmsub|fnmadd|fnmsub)"


def fp_simd_counts(asm):
    """Packed vs scalar double-precision FP instruction counts in disassembly text: x86 (``pd`` against ``sd``
    suffix) and aarch64 (``.2d`` NEON or ``z<n>.d`` SVE operands against ``d<n>`` scalar registers).
    ``{"packed", "scalar", "sve"}``; ``sve`` counts the SVE share of ``packed``."""
    packed = len(re.findall(r"\b(?:v?(?:fmadd|fmsub|mul|add|sub)[a-z0-9]*pd)\b", asm))
    scalar = len(re.findall(r"\b(?:v?(?:fmadd|fmsub|mul|add|sub)[a-z0-9]*sd)\b", asm))
    sve = 0
    for m in re.finditer(r"(?m)\s" + _A64_OPS + r"\s+(.*)$", asm):
        operands = m.group(1)
        if re.search(r"\bz\d+\.d\b", operands):
            packed += 1
            sve += 1
        elif re.search(r"\bv\d+\.2d\b", operands):
            packed += 1
        elif re.search(r"\bd\d+\b", operands):
            scalar += 1
    return {"packed": packed, "scalar": scalar, "sve": sve}


#: 64-bit floating-point fused multiply-add results per clock per SM, by
#: compute capability. Source: CUDA C++ Programming Guide, "Arithmetic
#: Instructions" throughput table (64-bit floating-point add, multiply,
#: multiply-add).
FP64_FMA_PER_CLK_PER_SM = {(6, 0): 32, (6, 1): 4, (6, 2): 4, (7, 0): 32,
                           (7, 5): 2, (8, 0): 32, (8, 6): 2, (8, 9): 2,
                           (9, 0): 64}


def _device_clock_khz(cp, dev_id, props, key, attr):
    """A clock in kHz: the device property when this runtime still reports it
    (CUDA 12), else ``cudaDeviceGetAttribute`` (the only route in CUDA 13,
    which removed ``clockRate`` and ``memoryClockRate`` from the properties)."""
    if key in props:
        return props[key]
    return cp.cuda.runtime.deviceGetAttribute(attr, dev_id)


def device_facts():
    """(device, peak, slug, PCI bus id) of the current CUDA device."""
    import cupy as cp

    dev = cp.cuda.Device()
    p = cp.cuda.runtime.getDeviceProperties(dev.id)
    name = p["name"].decode() if isinstance(p["name"], bytes) else p["name"]
    cc = (p["major"], p["minor"])
    # cudaDevAttrClockRate = 13, cudaDevAttrMemoryClockRate = 36
    clock_khz = _device_clock_khz(cp, dev.id, p, "clockRate", 13)
    mem_clock_khz = _device_clock_khz(cp, dev.id, p, "memoryClockRate", 36)
    clock_hz = clock_khz * 1e3
    fma = FP64_FMA_PER_CLK_PER_SM.get(cc)
    peak_fp64 = None if fma is None else p["multiProcessorCount"] * fma * 2 * clock_hz
    peak_bw = 2 * mem_clock_khz * 1e3 * p["memoryBusWidth"] / 8
    bus_id = f"{p['pciDomainID']:08x}:{p['pciBusID']:02x}:{p['pciDeviceID']:02x}.0"
    smi = {}
    try:
        line = subprocess.run(
            ["nvidia-smi", f"--id={bus_id}",
             "--query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,"
             "memory.total,power.limit", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=True).stdout.strip()
        keys = ("name", "driver_version", "clocks_max_sm", "clocks_max_mem",
                "memory_total", "power_limit")
        smi = dict(zip(keys, [s.strip() for s in line.split(",")]))
    except (OSError, subprocess.SubprocessError):
        pass
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    device = {
        "name": name, "compute_capability": f"{cc[0]}.{cc[1]}",
        "sm_count": p["multiProcessorCount"], "clock_rate_hz": clock_hz,
        "memory_clock_hz": mem_clock_khz * 1e3,
        "memory_bus_width_bits": p["memoryBusWidth"],
        "total_memory_bytes": p["totalGlobalMem"], "pci_bus_id": bus_id,
        "driver_version": smi.get("driver_version"),
        "cuda_driver_api": cp.cuda.runtime.driverGetVersion(),
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "nvidia_smi": smi,
    }
    peak = {
        "fp64_flops": peak_fp64,
        "fp64_source": (
            "SM count x FP64 FMA per clock per SM (CUDA C++ Programming Guide, "
            "Arithmetic Instructions throughput table, compute capability "
            f"{cc[0]}.{cc[1]}: {fma}) x 2 FLOP per FMA x the device's reported "
            "maximum clock (cudaDeviceProp::clockRate)"),
        "dram_bytes_per_s": peak_bw,
        "dram_source": (
            "2 x memory clock (cudaDeviceProp::memoryClockRate) x bus width "
            "(cudaDeviceProp::memoryBusWidth) / 8"),
    }
    if name == "Quadro P2000":
        peak["datasheet_cross_check"] = (
            "Quadro P2000 data sheet: 3.0 TFLOPS peak FP32 (FP64 is 1/32 of "
            "FP32 on compute capability 6.1), 140 GB/s memory bandwidth")
    return device, peak, slug, bus_id


def warp_init():
    """Import and initialise Warp once, without its banner."""
    import warp as wp

    wp.config.quiet = True
    wp.init()
    return wp


def jax_persistent_cache(directory):
    """Point JAX's persistent compilation cache at ``directory``, caching every
    executable (minimum compile time and entry size 0)."""
    import jax

    jax.config.update("jax_compilation_cache_dir", directory)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)


# --------------------------------------------------------------------------- #
# Probe processes: the memory and compile-time passes run one fresh process
# per measurement; it replies with one JSON line on the original stdout
# --------------------------------------------------------------------------- #
def probe_reply_fd():
    """Keep the process's stdout for the reply and send everything a library
    prints there to stderr; returns the reply descriptor."""
    fd = os.dup(1)
    os.dup2(2, 1)
    return fd


def probe_reply(fd, obj):
    os.write(fd, (json.dumps(obj) + "\n").encode())


class Stalled(Exception):
    """A child that made no progress for too long (see :func:`run_watched`); ``phase`` is the one it was in."""

    def __init__(self, phase, message):
        super().__init__(message)
        self.phase = phase


#: A child's build may take this long before its first progress; after it, no round may take longer than STALL_S. A
#: library that compiles on its first call reports the "compile" phase, allowed COMPILE_S.
BUILD_S, STALL_S, COMPILE_S = 120.0, 600.0, 600.0

#: A row dropped because the session deadline passed (or the step ended early): the lowest-priority rows go first.
SESSION_LIMIT = "not_run: session time limit"


def deadline_passed():
    """True once ``$CARD_DEADLINE`` (epoch seconds, set by run_cards.sh) has passed: no new arm starts."""
    deadline = os.environ.get("CARD_DEADLINE")
    return bool(deadline) and time.time() > float(deadline)


def heartbeat(phase="run"):
    """Tell the parent this child is alive (``$CARD_PROGRESS``: a file whose mtime and text the parent reads)."""
    path = os.environ.get("CARD_PROGRESS")
    if path:
        pathlib.Path(path).write_text(phase)


def run_watched(cmd, *, timeout, progress, env=None):
    """``subprocess.run`` of ``cmd`` with a total ``timeout`` and a no-progress watchdog: the child touches ``progress`` (see
    :func:`heartbeat`); more than :data:`BUILD_S` s without it while building, :data:`COMPILE_S` s while compiling, or
    :data:`STALL_S` s once running, kills that child alone and raises :class:`Stalled`."""
    progress = pathlib.Path(progress)
    progress.parent.mkdir(parents=True, exist_ok=True)
    progress.write_text("build")
    env = {**(os.environ if env is None else env), "CARD_PROGRESS": str(progress)}
    child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    start = time.monotonic()
    while True:
        try:
            out, err = child.communicate(timeout=2)
            return subprocess.CompletedProcess(cmd, child.returncode, out, err)
        except subprocess.TimeoutExpired:
            phase = progress.read_text()
            limit = {"build": BUILD_S, "compile": COMPILE_S}.get(phase, STALL_S)
            over = time.monotonic() - start > timeout
            if over or time.time() - progress.stat().st_mtime > limit:
                child.kill()
                child.communicate()
                if over:
                    raise subprocess.TimeoutExpired(cmd, timeout) from None
                raise Stalled(phase, f"no progress for {limit:.0f} s ({phase})") from None


def run_probe(script, args, *, env=None, timeout=600, what="probe", progress=None):
    """Run ``script args`` in a fresh interpreter; its last stdout line, parsed. With ``progress`` (a file), the child is
    watched (:func:`run_watched`) and a stall raises :class:`Stalled`."""
    cmd = [sys.executable, str(pathlib.Path(script).resolve()), *args]
    if progress is not None:
        out = run_watched(cmd, timeout=timeout, progress=progress, env=env)
    else:
        out = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"{what}:\n{out.stderr[-4000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def cold_warm(script, args, cache_env, *, reps=3, prefix="card_cache_", base_env=None,
              timeout=600, what="compile probe"):
    """``reps`` cold processes (each on fresh, empty cache directories) and
    ``reps`` warm ones (on the first cold run's populated caches) of
    ``script args``; each replies ``{"seconds": ...}``. ``cache_env`` maps an
    environment variable to the sub-directory it names. Returns (cold, warm)."""
    import shutil

    cold, warm, dirs = [], [], []
    try:
        for phase in ("cold",) * reps + ("warm",) * reps:
            if phase == "cold":
                dirs.append(pathlib.Path(tempfile.mkdtemp(prefix=prefix)))
            cache = dirs[0] if phase == "warm" else dirs[-1]
            env = dict(os.environ if base_env is None else base_env)
            env.update({k: str(cache / v) for k, v in cache_env.items()})
            sec = run_probe(script, args, env=env, timeout=timeout, what=what)["seconds"]
            (cold if phase == "cold" else warm).append(sec)
    finally:
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)
    return cold, warm


class LineWorker:
    """A persistent worker process of a CPU card: ``script args`` under
    ``env``, one JSON command per stdin line, one JSON reply per stdout line
    (a reply carrying ``"error"`` raises)."""

    def __init__(self, script, args, env, name):
        self.name = name
        self.p = subprocess.Popen([sys.executable, str(pathlib.Path(script).resolve()),
                                   *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, env=env)

    def call(self, obj, timeout=None):
        """Send one command and read its reply; past ``timeout`` seconds the worker is killed and
        ``TimeoutError`` raised (a stuck or over-budget command never holds the card)."""
        import select

        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()
        if timeout is not None and not select.select([self.p.stdout], [], [], timeout)[0]:
            self.p.kill()
            self.p.wait()
            raise TimeoutError(f"worker {self.name}: no reply to {obj.get('op')} within {timeout:.0f} s")
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"worker {self.name} exited (rc={self.p.poll()}) on {obj}")
        out = json.loads(line)
        if "error" in out:
            raise RuntimeError(f"worker {self.name}:\n{out['error']}")
        return out

    def close(self, quit_obj):
        try:
            self.p.stdin.write(json.dumps(quit_obj) + "\n")
            self.p.stdin.close()
            self.p.wait(timeout=60)
        except (OSError, subprocess.SubprocessError):
            self.p.kill()


# --------------------------------------------------------------------------- #
# Kernel-only times: one script run traced by Nsight Systems
# --------------------------------------------------------------------------- #
def nsys_ranges(nsys, rep, script, args, prefix, timeout=None):
    """Trace ``script args`` under nsys (CUDA + NVTX, graph nodes traced one
    by one) and return ``[(range text, kernel count, summed kernel seconds,
    memcpy count, runtime-API call count)]`` for every NVTX range whose text
    starts with ``prefix`` -- the kernel-launch/memcpy/graph-node counts come
    from the same trace the kernel-only pass already runs, no second pass.
    The report files are removed. Raises on a failed trace or export."""
    rep = pathlib.Path(rep)
    cmd = [nsys, "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node",
           "--sample=none", "--cpuctxsw=none", "-f", "true", "-o", str(rep),
           sys.executable, str(pathlib.Path(script).resolve()), *args]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=timeout)
    db = rep.with_suffix(".sqlite")
    subprocess.run([nsys, "export", "--type", "sqlite", "-f", "true", "-o", str(db),
                    str(rep) + ".nsys-rep"], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    con = sqlite3.connect(db)
    try:
        tables = {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        ranges = con.execute(
            "SELECT n.start, n.end, COALESCE(n.text, s.value) FROM NVTX_EVENTS n "
            "LEFT JOIN StringIds s ON n.textId = s.id WHERE n.end IS NOT NULL").fetchall()
        out = []
        for start, end, text in ranges:
            if not text or not text.startswith(prefix):
                continue
            count, total = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(end - start), 0) "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? AND start < ?",
                (start, end)).fetchone()
            memcpy = None
            if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
                (memcpy,) = con.execute(
                    "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                    "WHERE start >= ? AND start < ?", (start, end)).fetchone()
            api = None
            if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
                (api,) = con.execute(
                    "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                    "WHERE start >= ? AND start < ?", (start, end)).fetchone()
            out.append((text, count, total * 1e-9, memcpy, api))
    finally:
        con.close()
    db.unlink()
    pathlib.Path(str(rep) + ".nsys-rep").unlink()
    return out


def nsys_version(nsys):
    return subprocess.run([nsys, "--version"], capture_output=True, text=True).stdout.strip()


# --------------------------------------------------------------------------- #
# Which CPU memory readings the harness resolves
# --------------------------------------------------------------------------- #
#: A CPU memory probe's ``ru_maxrss`` carries the launching process's resident
#: size, and clearing the peak mark does not reset it, so a reading is
#: max(true peak, launcher's size - baseline). Rows at small N sit on that floor.
RESOLVED_N = 10**6
FLOOR_MARGIN_BYTES = 8 * 2**20
_FLOOR_MAX_N = 10**4


def floor_estimate(rows, arm=None):
    """The resident size a card's probes inherited from the launching process:
    the largest ``peak_bytes + rss_baseline_bytes`` over the rows with N <= 1e4
    (whose true peak is under 1 MiB, so their reading is the floor or noise).
    With `arm`, over that arm's rows only. The per-arm floor is the one the
    tables use: a card-wide maximum is dominated by the arm with the largest
    own baseline (PyTorch's, ~320 MiB) and would hide every arm below it."""
    small = [r["peak_bytes"] + r["rss_baseline_bytes"] for r in rows
             if r["n"] <= _FLOOR_MAX_N and (arm is None or r["arm"] == arm)]
    return max(small) if small else None


def is_resolved(row, floor):
    """True when the row is at N = 1e6 and clears the floor by 8 MiB."""
    return (floor is not None and row["n"] == RESOLVED_N
            and row["peak_bytes"] + row["rss_baseline_bytes"] > floor + FLOOR_MARGIN_BYTES)


def published_peak_bytes(row, rows, card_kind):
    """The CPU peak memory a table, bar or radar axis shows: `net_peak_bytes`
    for a resolved row (against the floor of the row's own arm in `rows`, the
    card's memory rows), None (a dash with a footnote) otherwise."""
    if not is_resolved(row, floor_estimate(rows, row["arm"])):
        return None
    return net_peak_bytes(row, card_kind)


def part_load(parts, key, keep_failed=False):
    """The result an earlier run saved under ``key`` in the ``parts`` directory (None: no directory or no part), unless it failed:
    a resumed run tries a failed arm again, ``--assemble`` (``keep_failed``) keeps it with its reason."""
    path = parts and pathlib.Path(parts) / f"{key}.json"
    if path and path.exists():
        obj = json.loads(path.read_text())
        if keep_failed or not str(obj.get("status", "")).startswith("failed"):
            return obj
    return None


def part_save(parts, key, obj):
    """Save one finished result, so a cap or a preemption costs one part and never the card. ``saved_unix`` (when it was
    saved): consecutive parts give each row's whole cost, process start-up included."""
    if parts:
        d = pathlib.Path(parts)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{key}.tmp"
        tmp.write_text(json.dumps({**obj, "saved_unix": round(time.time(), 1)}, default=str))
        tmp.replace(d / f"{key}.json")


#: --reference (ours-only reruns): (the reference run's parts directory, its label) once `set_reference` accepted it.
REFERENCE = None
NO_REFERENCE = "not_run: not in the reference run"


def set_reference(res_dir, parts, device_name):
    """Take the external arms' parts from an earlier run of the same device: ``res_dir`` is its results directory
    (``<slug>/``, holding ``parts/<step>`` and the card JSON); another GPU is refused."""
    global REFERENCE
    res = pathlib.Path(res_dir).resolve()
    names = {json.loads(p.read_text()).get("device", {}).get("name") for p in res.glob("perf_card/*card_*.json")}
    if device_name not in names:
        raise SystemExit(f"--reference {res} is from {sorted(n for n in names if n) or 'an unknown device'}, "
                         f"this device is {device_name}: refused")
    REFERENCE = (res / "parts" / pathlib.Path(parts).name, f"{res.parent.name}/{res.name}")


def ref_part(key):
    """The reference run's part ``key`` with its source label in ``reference`` (run, date, SM clock when recorded), or None."""
    obj = part_load(REFERENCE[0], key, keep_failed=True)
    if obj is None:
        return None
    when = time.strftime("%Y-%m-%d", time.gmtime(obj["saved_unix"])) if obj.get("saved_unix") else "date not recorded"
    clock = obj.get("sm_clock_mhz") or obj.get("sm_mhz")
    return {**obj, "reference": f"{REFERENCE[1]}, {when}" + (f", SM {clock} MHz" if clock else "")}


def reference_note(records):
    """Markdown lines naming the source of every row taken from the reference run (empty without one)."""
    labels = sorted({r["reference"] for r in records if isinstance(r, dict) and r.get("reference")})
    return ["", "External rows (not re-timed) taken from: " + "; ".join(labels) + "."] if labels else []


PENDING_EFF = "pending (reference count)"


def derive_eff_sol(rate, fma, ops):
    """``{"eff_sol", "eff_sol_note"}`` from the raw inputs: attempts per second, the device's FMA per second and the
    reference ``ops_per_attempt``. A value over 1 means the reference count overstates the executed ops: it is not a
    number until the dynamic count replaces it (``eff_sol`` None, the note says why)."""
    if not fma or not rate or not ops:
        return {"eff_sol": None, "eff_sol_note": None}
    eff = rate * ops / fma
    return {"eff_sol": None, "eff_sol_note": PENDING_EFF} if eff > 1.0 else {"eff_sol": eff, "eff_sol_note": None}


def rescore_card(card, ops=None):
    """Every ensemble-card row's ``eff_sol`` derived again from the card's raw fields and ``ops`` (default: the reference
    file's ``ops_per_attempt``): a better count re-scores every card without a re-run."""
    if ops is None:
        ops = json.loads((pathlib.Path(__file__).resolve().parent / "sol_reference.json").read_text())["ops_per_attempt"]
    for row in card["results"]:
        if row.get("status") == "ok" and not (row["arm"] == "eagle_cpu" and "device" in card):
            fma = card.get("device_fma_per_s_float32" if row["distribution"] == "fp32" else "device_fma_per_s")
            row.update(derive_eff_sol(row["attempt_samples_per_s"], fma, ops))
    return card
