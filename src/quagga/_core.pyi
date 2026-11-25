"""quagga C++ core (nanobind extension). Use the `quagga` package API."""

from typing import Annotated

import numpy
from numpy.typing import NDArray


def version() -> str:
    """Version string baked in at build time."""

def compiler() -> str:
    """Compiler used to build the extension."""

def openmp_enabled() -> bool:
    """Whether the extension was built with OpenMP."""

def openmp_version() -> int:
    """Value of the _OPENMP macro at build time (0 without OpenMP)."""

def max_threads() -> int:
    """Default number of threads used when `nthreads` is not given."""

def simd_compiled_targets() -> list[str]:
    """SIMD targets compiled into this build, best first."""

def simd_available_targets() -> list[str]:
    """Compiled SIMD targets supported by the running CPU, best first."""

def simd_active_target() -> str:
    """SIMD target currently used by all kernels."""

def simd_set_target(name: str) -> None:
    """Force a SIMD target by name, or 'auto' for the best available."""

def _simd_sum(x: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> float:
    """Sum of a float32 array (double accumulation)."""
