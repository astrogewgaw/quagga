"""quagga: fast, CPU-only RFI mitigation for radio astronomy data."""

from __future__ import annotations

import os

from . import (
    _core,
    baseline,
    channels,
    fft,
    fitters,
    flag,
    gaussianity,
    mad,
    masks,
    replace,
    stats,
    stripe,
    sumthreshold,
)
from ._runtime import (
    build_info,
    get_simd_target,
    set_simd_target,
)

__version__: str = _core.version()

__all__ = [
    "__version__",
    "baseline",
    "channels",
    "fft",
    "fitters",
    "flag",
    "gaussianity",
    "mad",
    "masks",
    "replace",
    "stats",
    "stripe",
    "sumthreshold",
    "build_info",
    "get_simd_target",
    "set_simd_target",
]

# Allow forcing a SIMD target for the whole process, e.g. QUAGGA_SIMD=sse2.
_env_target = os.environ.get("QUAGGA_SIMD")
if _env_target:
    set_simd_target(_env_target)
del _env_target
