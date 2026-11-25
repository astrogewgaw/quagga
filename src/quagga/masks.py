"""Mask utilities. Masks are boolean arrays shaped like the data, True = flagged."""

from __future__ import annotations

import numpy as np

from . import _core
from ._validate import norm_threads, norm_window

__all__ = ["dilate", "flag_occupancy", "flag_edges", "occupancy", "sir"]


def dilate(mask, size: int | tuple[int, int] = 3, *, nthreads: int | None = None) -> np.ndarray:
    """Binary dilation with a ``(size_time, size_freq)`` box of ones, as
    ``scipy.ndimage.binary_dilation(mask, np.ones(size))``. An int applies to
    both axes; use 1 to leave an axis alone."""
    m = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_))
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D; got shape {m.shape}")
    st, sf = (size, size) if np.ndim(size) == 0 else tuple(size)
    return _core.dilate(m, norm_window(st, name="size"), norm_window(sf, name="size"),
                        norm_threads(nthreads))


def occupancy(mask, axis: int = 0) -> np.ndarray:
    """Fraction of flagged samples per channel (``axis=0``) or per time
    sample (``axis=1``)."""
    m = np.asarray(mask, dtype=np.bool_)
    return m.mean(axis=axis)


def flag_occupancy(mask, max_frac_time: float | None = 0.5,
                   max_frac_freq: float | None = 0.5) -> np.ndarray:
    """Flag whole time samples / channels whose flagged fraction exceeds the
    given limits (dpflgr ``flag_fraction``). ``None`` disables a direction.

    ``max_frac_time`` applies to each time sample (fraction over channels),
    ``max_frac_freq`` to each channel (fraction over time). Both fractions
    are computed from the input mask. Returns a new mask.
    """
    m = np.asarray(mask, dtype=np.bool_)
    out = m.copy()
    if max_frac_time is not None:
        out[m.mean(axis=1) > max_frac_time, :] = True
    if max_frac_freq is not None:
        out[:, m.mean(axis=0) > max_frac_freq] = True
    return out


def flag_edges(mask, n_time: int = 0, n_freq: int = 0) -> np.ndarray:
    """Flag ``n_time`` samples at both ends of the time axis and ``n_freq``
    channels at both ends of the band (dpflgr ``flag_window``). Returns a
    new mask."""
    out = np.array(mask, dtype=np.bool_, copy=True)
    if n_time > 0:
        out[:n_time, :] = True
        out[-n_time:, :] = True
    if n_freq > 0:
        out[:, :n_freq] = True
        out[:, -n_freq:] = True
    return out


def sir(mask, eta: float = 0.2, axis: int | str = "both", *,
        nthreads: int | None = None) -> np.ndarray:
    """Scale-invariant rank (SIR) operator (Offringa, van de Gronde & Roerdink
    2012, A&A 539, A95).

    Along each lane, a sample is flagged when it lies in some interval whose
    flagged fraction is at least ``1 - eta``. This grows flagged regions in
    proportion to their size and fills gaps between nearby flags; ``eta = 0``
    leaves the mask unchanged and larger ``eta`` is more aggressive (0.2 is
    AOFlagger's default). Linear time per lane.

    ``axis`` is 0 (time), 1 (frequency) or ``"both"``, which ORs the two
    single-axis results of the *input* mask (as AOFlagger). Returns a new mask.
    """
    m = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_))
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D; got shape {m.shape}")
    nt = norm_threads(nthreads)
    if axis == "both":
        return _core.sir(m, float(eta), 0, nt) | _core.sir(m, float(eta), 1, nt)
    if axis in (0, -2):
        return _core.sir(m, float(eta), 0, nt)
    if axis in (1, -1):
        return _core.sir(m, float(eta), 1, nt)
    raise ValueError(f"axis must be 0, 1 or 'both'; got {axis!r}")
