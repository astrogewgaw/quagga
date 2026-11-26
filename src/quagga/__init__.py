"""quagga: fast, CPU-only RFI mitigation for radio astronomy data.

Data are NumPy arrays of shape ``(nchans, nsamples)`` (one row per channel);
masks are boolean arrays of the same shape, True = flagged.

* :mod:`quagga.flag` — detectors; each returns the samples it flags.
* :mod:`quagga.clean` — transforms that return cleaned data.
* :mod:`quagga.masks` — operations on masks (dilation, SIR, occupancy).
* :mod:`quagga.bandpass` — smooth fits across channels.
* :mod:`quagga.stats` — statistical building blocks.
* :class:`quagga.Pipeline` — a sequence of steps sharing one mask, run on
  the whole array or block by block.
"""

from __future__ import annotations

import os

from . import _core, bandpass, clean, flag, masks, stats
from ._runtime import build_info, get_simd_target, set_simd_target
from .pipeline import Pipeline, Step, step

__version__: str = _core.version()

__all__ = [
    "__version__",
    "bandpass",
    "clean",
    "flag",
    "masks",
    "stats",
    "Pipeline",
    "Step",
    "step",
    "build_info",
    "get_simd_target",
    "set_simd_target",
]

# Allow forcing a SIMD target for the whole process, e.g. QUAGGA_SIMD=sse2.
_env_target = os.environ.get("QUAGGA_SIMD")
if _env_target:
    set_simd_target(_env_target)
del _env_target
