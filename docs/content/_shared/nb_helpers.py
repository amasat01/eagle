# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Small, repeated mechanics shared by every eagle docs notebook.

Every tutorial/example notebook needs the same handful of things before
its first real cell: whether a GPU is usable, the matching array library,
a plot style that stays legible on both a light and a dark page, and a
way to bring a result back to NumPy regardless of which device it ran
on. None of that is part of the lesson, so it lives here behind one
hidden import instead of being re-typed (and re-explained, and
re-branched-on) on every page.

This file is this site's own copy on purpose: each docs site in the
family keeps an independent copy rather than depending on another repo's
docs tree.
"""
from __future__ import annotations

import warnings

from themed_figure import show  # noqa: F401  re-exported: a chart is shown as a light/dark pair

# Two optional dependencies' own notices, seen on some builds of torch and
# cupy alongside this family's own code; not something any notebook's
# lesson is about.
warnings.filterwarnings(
    "ignore", category=FutureWarning, message=r"The pynvml package is deprecated.*"
)
warnings.filterwarnings(
    "ignore", category=DeprecationWarning, message=r"ExternalStream is deprecated.*"
)


def _cuda_available() -> bool:
    """``True`` iff CuPy is importable and sees at least one GPU."""
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _metal_available() -> bool:
    """``True`` iff eagle's Metal backend sees an Apple GPU."""
    try:
        from eagle import _core
        return bool(_core.cuda_backend("metal")["loaded"]) and _core.device_count(backend="metal") > 0
    except Exception:
        return False


def gpu_available() -> bool:
    """``True`` iff a GPU is usable: a CUDA one through CuPy, or an Apple one through eagle's Metal backend."""
    return _cuda_available() or _metal_available()


def _on_host(a):
    """``a`` (an eagle array, or a list or tuple of them) read back to NumPy; anything else as it is."""
    if isinstance(a, (list, tuple)):
        return type(a)(_on_host(x) for x in a)
    if type(a).__module__.startswith("eagle"):
        import numpy as np
        return np.asarray(a.get())
    return a


class _MetalXp:
    """The array module of an Apple GPU: NumPy's spelling, every array an ``eagle.Array`` on ``metal:0``, so a
    kernel called with them runs on the GPU (the data decides). What a lesson computes between kernel calls
    (``exp``, ``maximum``, ...) is computed on the CPU, and its result put back on the GPU."""

    def __getattr__(self, name):
        import numpy as np

        attr = getattr(np, name)
        if not callable(attr) or isinstance(attr, type):      # a dtype, a constant, a submodule
            return attr

        def on_gpu(*args, **kwargs):
            out = attr(*_on_host(args), **{k: _on_host(v) for k, v in kwargs.items()})
            if not isinstance(out, np.ndarray):
                return out
            from eagle import arrays
            return arrays.asarray(np.ascontiguousarray(out), None, "metal:0")
        return on_gpu

    @staticmethod
    def asnumpy(a):
        return _on_host(a)


def xp_for(device: str):
    """The array module for ``device`` (``"cpu"`` or ``"gpu"``): NumPy, CuPy, or on an Apple GPU NumPy's
    spelling over eagle arrays on ``metal:0``."""
    if device == "gpu":
        if not _cuda_available() and _metal_available():
            return _MetalXp()
        import cupy as cp
        return cp
    import numpy as np
    return np


#: Resolved once, at import time: every notebook that imports this module
#: gets the SAME device decision, so no lesson cell has to compute it (or
#: branch on it) itself.
DEVICE = "gpu" if gpu_available() else "cpu"
xp = xp_for(DEVICE)


def to_numpy(a):
    """``a`` as a NumPy array, regardless of which device it came from --
    what eagle's own notebooks used to spell ``to_host``. An ``eagle.Array`` (what a plan returns) or a CuPy array is read
    back; a NumPy array is returned as it is."""
    import numpy as np

    return np.asarray(a.get() if hasattr(a, "get") else a)      # cupy and eagle.Array read back with .get()


def plot_style() -> None:
    """Apply the family's matplotlib style: transparent figure background,
    muted foreground colors legible on both a light and a dark page."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "none", "savefig.facecolor": "none", "axes.facecolor": "none",
        "text.color": "#898781", "axes.labelcolor": "#898781", "axes.edgecolor": "#898781",
        "xtick.color": "#898781", "ytick.color": "#898781", "grid.color": "#c3c2b7",
    })
