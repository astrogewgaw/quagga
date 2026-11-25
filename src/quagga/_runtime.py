"""Build information and runtime settings (SIMD target, threading)."""

from __future__ import annotations

from typing import Any

from . import _core


def build_info() -> dict[str, Any]:
    """Describe how this copy of quagga was built and what it will use.

    Returns
    -------
    dict
        ``version``, ``compiler``, ``openmp`` (bool), ``openmp_version``,
        ``max_threads``, ``simd_compiled`` (targets in this build, best
        first), ``simd_available`` (those the CPU supports) and
        ``simd_active`` (the one in use).
    """
    return {
        "version": _core.version(),
        "compiler": _core.compiler(),
        "openmp": _core.openmp_enabled(),
        "openmp_version": _core.openmp_version(),
        "max_threads": _core.max_threads(),
        "simd_compiled": _core.simd_compiled_targets(),
        "simd_available": _core.simd_available_targets(),
        "simd_active": _core.simd_active_target(),
    }


def get_simd_target() -> str:
    """Name of the SIMD target currently used by all kernels."""
    return _core.simd_active_target()


def set_simd_target(name: str) -> None:
    """Force the SIMD target used by all kernels.

    Parameters
    ----------
    name : str
        One of :func:`build_info` ``["simd_available"]`` (e.g. ``"avx2"``,
        ``"sse2"``), or ``"auto"`` to pick the best one for this CPU. The
        environment variable ``QUAGGA_SIMD`` sets this at import time.

    Raises
    ------
    ValueError
        If the target is unknown or not supported by this CPU.
    """
    _core.simd_set_target(name)
