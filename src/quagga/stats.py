"""Statistical primitives for dynamic spectra.

All functions take 2-D data of shape ``(nsamples, nchans)`` (time-major).
``axis=0`` reduces/filters along time (one result per channel), ``axis=1``
along frequency (one result per time sample). Samples that are NaN or flagged
in ``mask`` (True = bad) are ignored where the function supports a mask.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from . import _core
from ._validate import (
    as_dynspec,
    as_mask,
    norm_axis,
    norm_mode,
    norm_threads,
    norm_window,
)

__all__ = [
    "Moments",
    "moments",
    "median",
    "quantile",
    "mad",
    "iqr",
    "running_median",
    "running_mean",
    "correlate1d",
    "masked_correlate1d",
    "gaussian_kernel",
    "gaussian_filter",
    "savgol_coeffs",
    "savgol_filter",
    "decimate",
    "MAD_TO_STD",
    "IQR_TO_STD",
]

#: Factor converting a MAD to the standard deviation of Gaussian data.
MAD_TO_STD = 1.482602218505602
#: Factor converting an IQR to the standard deviation of Gaussian data (1/1.349).
IQR_TO_STD = 1.0 / 1.3489795003921634


class Moments(NamedTuple):
    """Per-lane moments: ``n`` = number of valid samples. ``lag1`` is ``None``
    for ``axis=1``."""

    n: np.ndarray
    mean: np.ndarray
    var: np.ndarray
    skew: np.ndarray
    kurt: np.ndarray
    lag1: np.ndarray | None


def moments(data, axis: int = 0, *, mask=None, ddof: float = 0.0,
            nthreads: int | None = None) -> Moments:
    """Count, mean, variance, skewness, excess kurtosis (and lag-1
    autocorrelation along time) of valid samples.

    Skewness and kurtosis are the biased estimators (``scipy.stats.skew`` /
    ``kurtosis`` with ``bias=True``); ``ddof`` applies to the variance only.
    ``lag1`` is the mean of (x_i - mu)(x_{i-1} - mu) over valid consecutive
    pairs, divided by the (ddof=0) variance. Zero-variance lanes give NaN
    skew/kurt/lag1; lanes without valid samples give NaN.

    Results are identical for any ``nthreads``.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    return Moments(*_core.moments(x, m, norm_axis(axis), float(ddof), norm_threads(nthreads)))


def quantile(data, q, axis: int = 0, *, mask=None, nthreads: int | None = None) -> np.ndarray:
    """Quantile(s) of valid samples with linear interpolation (numpy's
    default method). A scalar ``q`` gives a 1-D result; a sequence gives
    shape ``(len(q), nlanes)``."""
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    scalar = np.ndim(q) == 0
    qs = np.atleast_1d(np.asarray(q, dtype=np.float64))
    if np.any((qs < 0) | (qs > 1)) or np.any(np.isnan(qs)):
        raise ValueError("quantiles must be in [0, 1]")
    order = np.argsort(qs, kind="stable")
    out_sorted = _core.quantiles(x, m, norm_axis(axis), np.ascontiguousarray(qs[order]),
                                 norm_threads(nthreads))
    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    return out[0] if scalar else out


def median(data, axis: int = 0, *, mask=None, nthreads: int | None = None) -> np.ndarray:
    """Median of valid samples (even counts average the two middle values)."""
    return quantile(data, 0.5, axis, mask=mask, nthreads=nthreads)


def mad(data, axis: int = 0, *, mask=None, scale: float | str = 1.0,
        return_median: bool = False, nthreads: int | None = None):
    """Median absolute deviation ``median(|x - median(x)|) * scale``.

    ``scale="normal"`` multiplies by :data:`MAD_TO_STD` (as
    ``scipy.stats.median_abs_deviation(scale="normal")``). With
    ``return_median`` also returns the medians.
    """
    if isinstance(scale, str):
        if scale != "normal":
            raise ValueError("scale must be a number or 'normal'")
        scale = MAD_TO_STD
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    out, center = _core.mad(x, m, norm_axis(axis), float(scale), norm_threads(nthreads))
    return (out, center) if return_median else out


def iqr(data, axis: int = 0, *, mask=None, scale: float | str = 1.0,
        nthreads: int | None = None) -> np.ndarray:
    """Interquartile range (q75 - q25) * scale; ``scale="normal"`` uses
    :data:`IQR_TO_STD`."""
    if isinstance(scale, str):
        if scale != "normal":
            raise ValueError("scale must be a number or 'normal'")
        scale = IQR_TO_STD
    q = quantile(data, [0.25, 0.75], axis, mask=mask, nthreads=nthreads)
    return (q[1] - q[0]) * float(scale)


def running_median(data, window: int, axis: int = 0, *, mode: str = "reflect",
                   cval: float = 0.0, mask=None, nthreads: int | None = None) -> np.ndarray:
    """Sliding-window median (float32), ignoring NaN/flagged samples.

    Output ``i`` uses inputs ``i - window//2 ... i - window//2 + window - 1``;
    out-of-range inputs follow ``mode`` (scipy.ndimage names: reflect,
    mirror, nearest, constant, wrap). For odd windows without NaNs this equals
    ``scipy.ndimage.median_filter`` along the axis. For even windows (or an
    even number of valid samples) the median is the mean of the two middle
    values, as ``numpy.median``; ``ndimage.median_filter`` takes the upper
    one instead. ``mode="constant", cval=nan`` gives windows truncated at the
    ends. uint8 data uses an O(1) histogram algorithm.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    return _core.running_median(x, m, norm_axis(axis), norm_window(window), norm_mode(mode),
                                float(cval), norm_threads(nthreads))


def running_mean(data, window: int, axis: int = 0, *, mode: str = "reflect",
                 cval: float = 0.0, mask=None, nthreads: int | None = None) -> np.ndarray:
    """Sliding-window mean (float32) of valid samples; empty windows give NaN.
    Window placement and modes as :func:`running_median`."""
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    return _core.running_mean(x, m, norm_axis(axis), norm_window(window), norm_mode(mode),
                              float(cval), norm_threads(nthreads))


def correlate1d(data, weights: Sequence[float] | np.ndarray, axis: int = 0, *,
                mode: str = "reflect", cval: float = 0.0,
                nthreads: int | None = None) -> np.ndarray:
    """Correlate with 1-D ``weights`` along an axis (float32), as
    ``scipy.ndimage.correlate1d`` (origin 0). NaNs propagate."""
    x = as_dynspec(data)
    w = np.ascontiguousarray(np.asarray(weights, dtype=np.float32).ravel())
    if w.size == 0:
        raise ValueError("weights must not be empty")
    return _core.correlate1d(x, norm_axis(axis), w, norm_mode(mode), float(cval),
                             norm_threads(nthreads))


def masked_correlate1d(data, weights: Sequence[float] | np.ndarray, axis: int = 0, *,
                       mask=None, nthreads: int | None = None) -> np.ndarray:
    """Normalised (masked) correlation along an axis (float32).

    ``out[i] = sum_k w[k] v x[i - h + k] / sum_k w[k] v`` with ``h =
    len(weights) // 2`` and ``v`` = 1 for valid inputs (inside the array, not
    NaN, not flagged) and 0 otherwise, i.e. flagged samples and the array
    edges are excluded rather than padded. Outputs whose own sample is
    invalid (or whose valid weights sum to 0) are NaN.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    w = np.ascontiguousarray(np.asarray(weights, dtype=np.float32).ravel())
    if w.size == 0:
        raise ValueError("weights must not be empty")
    return _core.masked_correlate1d(x, m, norm_axis(axis), w, norm_threads(nthreads))


def gaussian_kernel(sigma: float, size: int | None = None) -> np.ndarray:
    """Unnormalised Gaussian weights ``exp(-t^2 / (2 sigma^2))`` at integer
    offsets ``t = -(size // 2) ... size // 2`` (so ``2 * (size // 2) + 1``
    taps, as jess/SEEK). ``size=None`` uses ``2 * ceil(4 sigma) + 1``."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if size is None:
        size = 2 * int(np.ceil(4 * sigma)) + 1
    half = norm_window(size, name="size") // 2
    t = np.arange(-half, half + 1, dtype=np.float64)
    return np.exp(-(t**2) / (2.0 * sigma**2))


def gaussian_filter(data, sigma: float | tuple[float, float], *,
                    size: int | tuple[int | None, int | None] | None = None, mask=None,
                    restore_masked: bool = True, nthreads: int | None = None) -> np.ndarray:
    """Separable Gaussian smoothing that ignores flagged/NaN samples (float32).

    Smooths along time with ``sigma[0]`` then along frequency with
    ``sigma[1]`` using :func:`masked_correlate1d` (normalised convolution;
    edges excluded). A sigma of 0 skips that axis. ``size`` gives the kernel
    lengths (see :func:`gaussian_kernel`).

    With ``restore_masked`` (default), flagged samples are set to their input
    values, as jess's SumThreshold ``gaussian_filter`` (after SEEK); otherwise
    they are NaN. ``gaussian_filter(x, (s_n, s_m), size=(k_n, k_m), mask=m)``
    equals jess ``gaussian_filter(x, m, kernel_m=k_m, kernel_n=k_n,
    sigma_m=s_m, sigma_n=s_n)`` for even kernel sizes (jess requires them).
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    sig = (float(sigma), float(sigma)) if np.ndim(sigma) == 0 else tuple(map(float, sigma))
    sizes = (size, size) if size is None or np.ndim(size) == 0 else tuple(size)
    nt = norm_threads(nthreads)
    out = x.astype(np.float32, copy=True)
    if m is not None:
        out[m] = np.nan
    for axis in (0, 1):
        if sig[axis] < 0:
            raise ValueError("sigma must be non-negative")
        if sig[axis] == 0:
            continue
        w = gaussian_kernel(sig[axis], sizes[axis]).astype(np.float32)
        out = _core.masked_correlate1d(out, None, axis, np.ascontiguousarray(w), nt)
    if restore_masked:
        bad = np.isnan(out)
        out[bad] = x[bad]
    return out


def savgol_coeffs(window: int, polyorder: int, deriv: int = 0,
                  delta: float = 1.0, pos: int | None = None) -> np.ndarray:
    """Savitzky–Golay correlation weights, as
    ``scipy.signal.savgol_coeffs(window, polyorder, deriv, delta, pos,
    use="dot")``.

    The fit is evaluated at window offset ``pos`` (default ``window // 2``,
    the sample the filter output is placed at); for odd windows this is
    scipy's default, for even windows scipy defaults to the half-sample
    centre instead."""
    p = -1 if pos is None else int(pos)
    if pos is not None and not 0 <= p < window:
        raise ValueError(f"pos must be in [0, window); got {pos}")
    return _core.savgol_coeffs(norm_window(window), int(polyorder), int(deriv), float(delta), p)


def savgol_filter(data, window: int, polyorder: int, axis: int = 0, *, deriv: int = 0,
                  delta: float = 1.0, mode: str = "mirror", cval: float = 0.0,
                  nthreads: int | None = None) -> np.ndarray:
    """Savitzky–Golay filter (float32).

    Matches ``scipy.signal.savgol_filter`` (odd windows) for the ``mirror``,
    ``nearest``, ``constant``, ``wrap`` and ``interp`` modes. ``interp`` (scipy's
    default) fits the polynomial to the first/last ``window`` samples and
    evaluates it at the edge positions; it needs ``window <=`` the lane length.
    Default here is ``"mirror"``.
    """
    w = savgol_coeffs(window, polyorder, deriv, delta)
    if mode != "interp":
        return correlate1d(data, w, axis, mode=mode, cval=cval, nthreads=nthreads)
    ax = norm_axis(axis)
    out = correlate1d(data, w, ax, mode="nearest", nthreads=nthreads)
    n = out.shape[ax]
    if window > n:
        raise ValueError(f"mode='interp' needs window <= {n} (the length along axis {axis})")
    h = window // 2
    nr = window - 1 - h
    if h == 0 and nr == 0:
        return out
    x = as_dynspec(data)
    left = np.array([savgol_coeffs(window, polyorder, deriv, delta, k) for k in range(h)])
    right = np.array([savgol_coeffs(window, polyorder, deriv, delta, window - nr + k)
                      for k in range(nr)])
    if ax == 0:
        head = x[:window].astype(np.float64)
        tail = x[n - window:].astype(np.float64)
        if h:
            out[:h] = left @ head
        if nr:
            out[n - nr:] = right @ tail
    else:
        head = x[:, :window].astype(np.float64)
        tail = x[:, n - window:].astype(np.float64)
        if h:
            out[:, :h] = head @ left.T
        if nr:
            out[:, n - nr:] = tail @ right.T
    return out


def decimate(data, factor: int, axis: int = 0, *, op: str = "mean",
             remainder: str = "drop", nthreads: int | None = None) -> np.ndarray:
    """Reduce ``factor`` consecutive samples along an axis by mean or sum
    (float32), as jess ``mean``/``accumulate``.

    ``remainder="drop"`` discards a trailing incomplete block;
    ``"partial"`` reduces it over the samples it has. NaNs propagate.
    """
    if op not in ("mean", "sum"):
        raise ValueError("op must be 'mean' or 'sum'")
    if remainder not in ("drop", "partial"):
        raise ValueError("remainder must be 'drop' or 'partial'")
    x = as_dynspec(data)
    return _core.decimate(x, norm_axis(axis), norm_window(factor, name="factor"),
                          op == "mean", remainder == "partial", norm_threads(nthreads))
