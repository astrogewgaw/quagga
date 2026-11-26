"""quagga C++ core (nanobind extension). Use the `quagga` package API."""

from typing import Annotated, overload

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

@overload
def moments(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, ddof: float, nthreads: int) -> tuple: ...

@overload
def moments(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, ddof: float, nthreads: int) -> tuple: ...

@overload
def moments(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, ddof: float, nthreads: int) -> tuple:
    """(count, mean, var, skew, kurt, lag1) along axis."""

@overload
def quantiles(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, qs: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> Annotated[NDArray[numpy.float64], dict(shape=(None, None))]: ...

@overload
def quantiles(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, qs: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> Annotated[NDArray[numpy.float64], dict(shape=(None, None))]: ...

@overload
def quantiles(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, qs: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> Annotated[NDArray[numpy.float64], dict(shape=(None, None))]:
    """Quantiles (sorted qs in [0, 1]) along axis; shape (len(qs), nlanes)."""

@overload
def mad(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, scale: float, nthreads: int) -> tuple: ...

@overload
def mad(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, scale: float, nthreads: int) -> tuple: ...

@overload
def mad(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, scale: float, nthreads: int) -> tuple:
    """(mad * scale, median) along axis."""

@overload
def decimate(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, factor: int, mean: bool, partial: bool, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]: ...

@overload
def decimate(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, factor: int, mean: bool, partial: bool, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]: ...

@overload
def decimate(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, factor: int, mean: bool, partial: bool, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]:
    """Block mean/sum of `factor` samples along axis."""

def savgol_coeffs(window: int, polyorder: int, deriv: int = 0, delta: float = 1.0, pos: int = -1) -> Annotated[NDArray[numpy.float64], dict(shape=(None,))]:
    """Savitzky-Golay correlation weights (scipy savgol_coeffs, use='dot')."""

@overload
def correlate1d(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, weights: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)], mode: str, cval: float, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]: ...

@overload
def correlate1d(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, weights: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)], mode: str, cval: float, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]: ...

@overload
def correlate1d(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, weights: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)], mode: str, cval: float, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]:
    """Correlate with 1-D weights along axis (float32 output)."""

@overload
def running_mean(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, window: int, mode: str, cval: float, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]: ...

@overload
def running_mean(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, window: int, mode: str, cval: float, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]: ...

@overload
def running_mean(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, window: int, mode: str, cval: float, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]:
    """NaN/mask-aware running mean along axis (float32 output)."""

@overload
def running_median(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, window: int, mode: str, cval: float, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]: ...

@overload
def running_median(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, window: int, mode: str, cval: float, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]: ...

@overload
def running_median(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, window: int, mode: str, cval: float, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]:
    """NaN/mask-aware running median along axis (float32 output)."""

@overload
def masked_correlate1d(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, weights: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]: ...

@overload
def masked_correlate1d(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, weights: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]: ...

@overload
def masked_correlate1d(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, axis: int, weights: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]:
    """
    Normalised correlation over valid samples (NaN where the centre is invalid).
    """

def dilate(mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)], size_rows: int, size_cols: int, nthreads: int) -> Annotated[NDArray[numpy.bool_], dict(shape=(None, None))]:
    """Binary dilation with a (size_rows, size_cols) box."""

@overload
def fill_masked(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu')], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, method: str, value: float, seed: int, nthreads: int) -> int: ...

@overload
def fill_masked(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu')], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, method: str, value: float, seed: int, nthreads: int) -> int: ...

@overload
def fill_masked(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu')], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, method: str, value: float, seed: int, nthreads: int) -> int:
    """
    Replace flagged (and NaN) samples in place; returns the number replaced.
    """

def to_uint8(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], nan_value: int, nthreads: int) -> Annotated[NDArray[numpy.uint8], dict(shape=(None, None))]:
    """float32 -> integer with round-half-even and clipping."""

def to_uint16(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], nan_value: int, nthreads: int) -> Annotated[NDArray[numpy.uint16], dict(shape=(None, None))]:
    """float32 -> integer with round-half-even and clipping."""

@overload
def subband_mad(x: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, limits: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)], scale: float, nthreads: int) -> tuple: ...

@overload
def subband_mad(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, limits: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)], scale: float, nthreads: int) -> tuple: ...

@overload
def subband_mad(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, limits: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)], scale: float, nthreads: int) -> tuple: ...

@overload
def subband_mad(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, limits: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)], scale: float, nthreads: int) -> tuple:
    """
    (mad * scale, median) per channel subband and sample; shape (nsub, nsamples).
    """

def iqrm_mask(x: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], radius: int, threshold: float) -> Annotated[NDArray[numpy.bool_], dict(shape=(None,))]:
    """IQRM outlier mask of a 1-D statistic (NaN = known bad)."""

def affine_inplace(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu')], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, a: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, b: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, c: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, r: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, keep_masked: bool, fill: float, nthreads: int) -> None:
    """In-place float32 affine transform."""

@overload
def affine(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, a: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, b: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, c: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, r: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, keep_masked: bool, fill: float, out_dtype: str, nthreads: int) -> object: ...

@overload
def affine(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, a: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, b: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, c: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, r: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, keep_masked: bool, fill: float, out_dtype: str, nthreads: int) -> object: ...

@overload
def affine(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, a: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, b: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, c: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, r: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None, keep_masked: bool, fill: float, out_dtype: str, nthreads: int) -> object:
    """
    out = a[i] * x + b[i] * r[j] + c[i] as out_dtype (integers: round half to even, clip; NaN -> 0).
    """

@overload
def weighted_col_sum(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], w: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> Annotated[NDArray[numpy.float64], dict(shape=(None,))]: ...

@overload
def weighted_col_sum(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], w: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> Annotated[NDArray[numpy.float64], dict(shape=(None,))]: ...

@overload
def weighted_col_sum(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], w: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> Annotated[NDArray[numpy.float64], dict(shape=(None,))]:
    """out[j] = sum_i w[i] * x[i, j] (rows with w = 0 skipped)."""

@overload
def flat_columns(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, nthreads: int) -> Annotated[NDArray[numpy.bool_], dict(shape=(None,))]: ...

@overload
def flat_columns(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, nthreads: int) -> Annotated[NDArray[numpy.bool_], dict(shape=(None,))]: ...

@overload
def flat_columns(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, nthreads: int) -> Annotated[NDArray[numpy.bool_], dict(shape=(None,))]:
    """
    Samples whose valid values are all equal across channels (and their neighbours).
    """

@overload
def regress_rows(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, r: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> tuple: ...

@overload
def regress_rows(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, r: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> tuple: ...

@overload
def regress_rows(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, r: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], nthreads: int) -> tuple:
    """(slope, intercept) of x[i, :] ~ slope * r + intercept."""

@overload
def flag_subbands(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, limits: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)], center: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], cut: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], two_sided: bool, nthreads: int) -> tuple: ...

@overload
def flag_subbands(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, limits: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)], center: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], cut: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], two_sided: bool, nthreads: int) -> tuple: ...

@overload
def flag_subbands(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, limits: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)], center: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], cut: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], two_sided: bool, nthreads: int) -> tuple:
    """(outliers outside mask, number flagged)."""

@overload
def sumthreshold_pass(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, window: int, chi: float, absolute: bool, nthreads: int) -> tuple: ...

@overload
def sumthreshold_pass(x: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, window: int, chi: float, absolute: bool, nthreads: int) -> tuple:
    """
    One SumThreshold pass: (mask | windows whose unflagged sum > chi * count, number newly flagged).
    """

def sir(mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)], eta: float, axis: int, nthreads: int) -> Annotated[NDArray[numpy.bool_], dict(shape=(None, None))]:
    """Scale-invariant rank operator along one axis."""

@overload
def rfft32(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, nthreads: int) -> Annotated[NDArray[numpy.complex64], dict(shape=(None, None))]: ...

@overload
def rfft32(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, nthreads: int) -> Annotated[NDArray[numpy.complex64], dict(shape=(None, None))]: ...

@overload
def rfft32(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, nthreads: int) -> Annotated[NDArray[numpy.complex64], dict(shape=(None, None))]: ...

@overload
def rfft32(x: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, nthreads: int) -> Annotated[NDArray[numpy.complex64], dict(shape=(None, None))]:
    """Real FFT of every lane along axis (numpy.fft.rfft)."""

@overload
def rfft64(x: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, nthreads: int) -> Annotated[NDArray[numpy.complex128], dict(shape=(None, None))]: ...

@overload
def rfft64(x: Annotated[NDArray[numpy.uint16], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, nthreads: int) -> Annotated[NDArray[numpy.complex128], dict(shape=(None, None))]: ...

@overload
def rfft64(x: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, nthreads: int) -> Annotated[NDArray[numpy.complex128], dict(shape=(None, None))]: ...

@overload
def rfft64(x: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], axis: int, nthreads: int) -> Annotated[NDArray[numpy.complex128], dict(shape=(None, None))]:
    """Real FFT of every lane along axis (numpy.fft.rfft)."""

@overload
def irfft(f: Annotated[NDArray[numpy.complex64], dict(shape=(None, None), order='C', device='cpu', writable=False)], n: int, axis: int, nthreads: int) -> Annotated[NDArray[numpy.float32], dict(shape=(None, None))]: ...

@overload
def irfft(f: Annotated[NDArray[numpy.complex128], dict(shape=(None, None), order='C', device='cpu', writable=False)], n: int, axis: int, nthreads: int) -> Annotated[NDArray[numpy.float64], dict(shape=(None, None))]:
    """Inverse real FFT along axis with n outputs (numpy.fft.irfft)."""

def arpls(y: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], mask: Annotated[NDArray[numpy.bool_], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None, lam: float, ratio: float, itermax: int, nthreads: int) -> tuple:
    """arPLS baseline of every row: (fit, iterations per row)."""
