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

__all__ = ["median_fitter", "median_filter_1d", "get_fitter", "FITTERS"]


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


#: Registered fitters by name.
FITTERS: dict[str, Callable[..., np.ndarray]] = {
    "median": median_fitter,
    "median_fitter": median_fitter,
}


def get_fitter(name: str | Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """Look up a fitter by name (``"median"``, ...); callables pass through."""
    if callable(name):
        return name
    try:
        return FITTERS[name.lower()]
    except KeyError:
        raise ValueError(f"unknown fitter {name!r}; available: {sorted(FITTERS)}") from None
