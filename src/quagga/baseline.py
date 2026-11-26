"""Baseline removal: zero-DM subtraction and dynamic-spectrum flattening.

All functions take ``(nsamples, nchans)`` data. ``mask`` (True = flagged)
excludes samples from the statistics; NaNs in float data are treated the same
way.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import _core, stats
from ._validate import as_dynspec, as_mask, norm_threads

__all__ = ["zero_dm", "flatten", "Flattened"]


def _f32(v, n: int | None = None, name: str = "array") -> np.ndarray | None:
    if v is None:
        return None
    a = np.ascontiguousarray(np.asarray(v, dtype=np.float32).reshape(-1))
    if n is not None and a.shape[0] != n:
        raise ValueError(f"{name} must have {n} values; got {a.shape[0]}")
    return a


def _out_dtype(x: np.ndarray, dtype) -> str:
    """Output dtype name: the input dtype by default, or float32."""
    if dtype is None:
        return x.dtype.name
    dt = np.dtype(dtype)
    if dt not in (np.float32, x.dtype):
        raise ValueError(f"dtype must be None, float32 or the input dtype ({x.dtype}); got {dt}")
    return dt.name


def zero_dm(data, *, mask=None, bandpass=None, method: str = "mean", dtype=None,
            nthreads: int | None = None) -> np.ndarray:
    """Remove the zero-DM (channel-averaged) time series from every channel.

    ``method="mean"`` (Eatough et al. 2009; jess ``zero_dm``): subtract the
    per-sample mean over unflagged channels and add back the per-channel mean
    over unflagged samples (or ``bandpass`` if given):
    ``out = x - z[i] + bandpass[j]``.

    ``method="regress"`` (GPTool ``subtractZeroDM``): subtract from each channel
    its least-squares response to the zero-DM series,
    ``out = x - slope[j] * (z[i] - mean(z))`` with
    ``slope[j] = cov(z, x[:, j]) / var(z)``; channels that do not follow the
    common-mode signal are left alone.

    Flagged samples are returned unchanged. The result keeps the input dtype
    (rounded half-to-even and clipped, as jess ``to_dtype``) unless ``dtype``
    is ``np.float32``.

    References: R. P. Eatough et al. 2009, MNRAS 395, 410; jess
    (J. Kania); GPTool (A. Chowdhury).
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    nt = norm_threads(nthreads)
    nr, nc = x.shape
    z = stats.moments(x, 1, mask=m, nthreads=nthreads).mean  # float64, NaN if row fully flagged
    z = np.where(np.isnan(z), np.nanmean(z) if np.isfinite(z).any() else 0.0, z)
    if method == "mean":
        if bandpass is None:
            bp = stats.moments(x, 0, mask=m, nthreads=nthreads).mean
            bp = np.where(np.isnan(bp), 0.0, bp)
        else:
            bp = bandpass
        r, b, c = z, np.full(nc, -1.0), bp
    elif method == "regress":
        if bandpass is not None:
            raise ValueError("bandpass is only used by method='mean'")
        slope, _ = _core.regress_columns(x, m, np.ascontiguousarray(z, dtype=np.float64), nt)
        r, b, c = z, -slope, slope * z.mean()
    else:
        raise ValueError(f"method must be 'mean' or 'regress'; got {method!r}")
    return _core.affine(x, m, None, _f32(b, nc), _f32(c, nc, "bandpass"), _f32(r, nr), True,
                        0.0, _out_dtype(x, dtype), nt)


class Flattened(NamedTuple):
    """Flattened data and the per-sample offsets removed (``ts - flatten_to``)."""

    data: np.ndarray
    time_series: np.ndarray


def flatten(data, flatten_to: float = 64, kernel_size: int = 0, *, method: str = "median",
            mask=None, nthreads: int | None = None) -> Flattened:
    """Flatten a dynamic spectrum in time and frequency (jess ``flattner_median``
    / ``flattner_mix``).

    1. ``ts = median over channels of each sample - flatten_to``, smoothed by
       a running median of ``kernel_size`` (mode ``mirror``) if > 1;
       subtract it from every channel.
    2. Per channel, the median (``method="median"``) or mean (``"mix"``) over
       time of the result, minus ``flatten_to``; for ``kernel_size > 1`` the
       per-channel medians are smoothed by a running median (mode ``reflect``
       for ``"median"`` and ``mirror`` for ``"mix"``, as jess); subtract it.

    The result is float32 with every channel and sample centred on
    ``flatten_to``. Even ``kernel_size`` uses the mean of the two middle
    values (jess, via ``ndimage.median_filter``, takes the upper one).
    Flagged samples and NaNs are ignored by the statistics but
    transformed like the others (NaN stays NaN).

    Returns ``Flattened(data, time_series)`` where ``time_series`` is ``ts``.
    """
    if method not in ("median", "mix"):
        raise ValueError(f"method must be 'median' or 'mix'; got {method!r}")
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    nt = norm_threads(nthreads)
    k = int(kernel_size)

    ts = stats.median(x, 1, mask=m, nthreads=nthreads) - float(flatten_to)
    if k > 1:
        ts = stats.running_median(ts[:, None].astype(np.float32), k, 0, mode="mirror",
                                  nthreads=nthreads)[:, 0].astype(np.float64)
    ts32 = _f32(ts)
    d = _core.affine(x, None, None, np.full(x.shape[1], -1.0, np.float32), None, ts32, False, 0.0,
                     "float32", nt)
    if method == "median" or k > 1:
        spec = stats.median(d, 0, mask=m, nthreads=nthreads)
        if k > 1:
            spec = stats.running_median(spec[None, :].astype(np.float32), k, 1,
                                        mode="reflect" if method == "median" else "mirror",
                                        nthreads=nthreads)[0]
    else:
        spec = stats.moments(d, 0, mask=m, nthreads=nthreads).mean
    c = -(np.asarray(spec, np.float64) - float(flatten_to))
    _core.affine_inplace(d, None, None, None, _f32(np.nan_to_num(c, nan=0.0)), None, False, 0.0,
                         nt)
    return Flattened(d, ts32)
