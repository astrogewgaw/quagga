"""Bandpass fitters: smooth curves through 1-D per-channel statistics
(jess ``fitters``).

Every fitter takes a 1-D array (e.g. a bandpass, or a per-channel test
statistic) and returns the fitted curve with the same length. Use
:func:`get_fitter` to look one up by name.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ._validate import norm_window

__all__ = ["median_fitter", "median_filter_1d", "poly_fitter", "cheb_fitter", "get_fitter",
           "FITTERS"]


def _as_1d(values, name: str = "bandpass") -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1:
        raise ValueError(f"{name} must be 1-D; got shape {v.shape}")
    return v


def median_filter_1d(values, size: int, mode: str = "mirror") -> np.ndarray:
    """1-D running median with ``scipy.ndimage.median_filter`` semantics.

    The window for output ``i`` covers ``[i - size//2, i + size - 1 -
    size//2]`` and the result is the element of rank ``size // 2`` (the upper
    middle value for even sizes). ``mode`` is ``"mirror"`` (``d c b | a b c
    d``), ``"reflect"`` (``c b a | a b c``), ``"nearest"`` or ``"wrap"``.
    Computed in float64.
    """
    v = _as_1d(values, "values")
    k = norm_window(size, name="size")
    if v.size == 0:
        return v.copy()
    pad_modes: dict[str, Any] = {"mirror": "reflect", "reflect": "symmetric",
                                 "nearest": "edge", "wrap": "wrap"}
    pad_mode = pad_modes.get(mode)
    if pad_mode is None:
        raise ValueError(f"mode must be mirror, reflect, nearest or wrap; got {mode!r}")
    h = k // 2
    if pad_mode == "reflect" and v.size == 1:
        pad_mode = "edge"
    vp = np.pad(v, (h, k - 1 - h), mode=pad_mode)
    win = sliding_window_view(vp, k)
    return np.partition(win, h, axis=-1)[:, h].copy()


def median_fitter(bandpass, chans_per_fit: int = 19, iterations: int = 1) -> np.ndarray:
    """Running median of ``chans_per_fit`` channels (``mirror`` edges), applied
    ``iterations`` times (jess ``median_fitter``; repeated filtering as GSL
    suggests). Even windows take the upper middle value, as
    ``scipy.ndimage.median_filter``."""
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1; got {iterations}")
    fit = _as_1d(bandpass)
    for _ in range(int(iterations)):
        fit = median_filter_1d(fit, chans_per_fit, mode="mirror")
    return fit


def _clipped_refit(bandpass, chans_per_fit: int, mask_sigma: float, fit_fn) -> np.ndarray:
    """Fit, drop channels more than ``mask_sigma`` normal-scaled MADs from the
    median residual, refit (jess ``poly_fitter`` / ``cheb_fitter``)."""
    bp = _as_1d(bandpass)
    chans = np.arange(bp.size, dtype=np.float64)
    order = bp.size // norm_window(chans_per_fit, name="chans_per_fit")
    first = fit_fn(chans, bp, order)
    diff = bp - first(chans)
    med = np.median(diff)
    std = np.median(np.abs(diff - med)) * _MAD_TO_STD
    if not std > 0:
        return first(chans)
    keep = np.abs(diff - med) < mask_sigma * std
    return fit_fn(chans[keep], bp[keep], order)(chans)


_MAD_TO_STD = 1.482602218505602


def poly_fitter(bandpass, chans_per_fit: int = 200, mask_sigma: float = 6.0) -> np.ndarray:
    """Least-squares polynomial of order ``len // chans_per_fit``, refitted
    without channels more than ``mask_sigma`` normal-scaled MADs from the
    median residual (jess ``poly_fitter``; ``numpy.polyfit``)."""
    return _clipped_refit(bandpass, chans_per_fit, mask_sigma,
                          lambda c, v, k: np.poly1d(np.polyfit(c, v, k)))


def cheb_fitter(bandpass, chans_per_fit: int = 100, mask_sigma: float = 6.0) -> np.ndarray:
    """Chebyshev series of order ``len // chans_per_fit`` with one round of
    outlier clipping (jess ``cheb_fitter``; ``numpy.polynomial.Chebyshev
    .fit``). Better conditioned than :func:`poly_fitter` at high orders."""
    return _clipped_refit(bandpass, chans_per_fit, mask_sigma,
                          lambda c, v, k: np.polynomial.Chebyshev.fit(c, v, k))


#: Registered fitters by name.
FITTERS: dict[str, Callable[..., np.ndarray]] = {
    "median": median_fitter,
    "median_fitter": median_fitter,
    "poly": poly_fitter,
    "poly_fitter": poly_fitter,
    "cheb": cheb_fitter,
    "cheb_fitter": cheb_fitter,
}


def get_fitter(name: str | Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """Look up a fitter by name (``"median"``, ...); callables pass through."""
    if callable(name):
        return name
    try:
        return FITTERS[name.lower()]
    except KeyError:
        raise ValueError(f"unknown fitter {name!r}; available: {sorted(FITTERS)}") from None
