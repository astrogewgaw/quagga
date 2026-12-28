"""Build information and runtime settings (SIMD target, threading)."""

from __future__ import annotations

from typing import Any

from . import _core


def build_info() -> dict[str, Any]:
    """Describes how this copy of quagga was built and what it will use.

    Returns:
        A dict with the keys version, compiler, openmp (a bool), openmp_version,
        max_threads, simd_compiled (the SIMD targets in this build, best first),
        simd_available (those the CPU supports) and simd_active (the one in
        use).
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
    """Returns the name of the SIMD target that all kernels currently use."""
    return _core.simd_active_target()


def set_simd_target(name: str) -> None:
    """Forces the SIMD target that all kernels use.

    The environment variable ``QUAGGA_SIMD`` does the same at import time.

    Args:
        name: One of ``build_info()["simd_available"]``, such as "avx2" or
            "sse2", or "auto" for the best one for this CPU.

    Raises:
        ValueError: If the target is unknown or this CPU does not support it.
    """
    _core.simd_set_target(name)
