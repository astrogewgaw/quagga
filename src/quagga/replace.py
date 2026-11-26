"""Replacement of flagged samples and conversion back to integer dtypes."""

from __future__ import annotations

import numpy as np

from . import _core
from ._validate import as_dynspec, as_mask, as_writable_dynspec, norm_threads

__all__ = ["fill", "to_dtype", "FILL_METHODS"]

FILL_METHODS = ("constant", "mean", "median", "noise")


def fill(data, mask=None, method: str = "noise", *, value: float = 0.0, seed: int = 0,
         inplace: bool = False, nthreads: int | None = None) -> np.ndarray:
    """Replace flagged samples (``mask`` True, and NaNs in float data).

    Methods:

    ``"constant"``
        ``value``.
    ``"mean"`` / ``"median"``
        The channel's mean / median over its unflagged samples.
    ``"noise"``
        Gaussian noise with the channel's unflagged mean and standard
        deviation. Random numbers are a pure function of ``(seed, sample,
        channel)``, so output is reproducible and independent of
        ``nthreads``.

    Fully flagged channels use the median of the other channels' statistics.
    Integer data is rounded half-to-even and clipped.

    With ``inplace=True`` ``data`` must be a C-contiguous, writable uint8,
    uint16 or float32 array and is modified directly; otherwise a converted
    copy is returned.
    """
    if method not in FILL_METHODS:
        raise ValueError(f"method must be one of {FILL_METHODS}; got {method!r}")
    if inplace:
        x = as_writable_dynspec(data)
    else:
        x = as_dynspec(data)
        x = x.copy() if np.shares_memory(x, np.asarray(data)) else x
    m = as_mask(mask, x.shape)
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    _core.fill_masked(x, m, method, float(value), seed & 0xFFFFFFFFFFFFFFFF,
                      norm_threads(nthreads))
    return x


def to_dtype(data, dtype, *, nan_value: int = 0, nthreads: int | None = None) -> np.ndarray:
    """Round half-to-even and clip to an integer ``dtype`` (uint8 or uint16),
    as jess ``to_dtype``; NaN becomes ``nan_value``. float32 returns a float32
    copy."""
    dtype = np.dtype(dtype)
    x = np.ascontiguousarray(as_dynspec(data), dtype=np.float32)
    if dtype == np.float32:
        return x.copy()
    if dtype == np.uint8:
        return _core.to_uint8(x, int(nan_value), norm_threads(nthreads))
    if dtype == np.uint16:
        return _core.to_uint16(x, int(nan_value), norm_threads(nthreads))
    raise TypeError(f"dtype must be uint8, uint16 or float32; got {dtype}")
