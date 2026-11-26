"""Operations on masks: boolean ``(nchans, nsamples)`` arrays, True = flagged."""

from __future__ import annotations

import numpy as np

from . import _core
from ._validate import norm_axis, norm_threads, norm_window

__all__ = ["dilate", "sir", "occupancy", "flag_occupancy", "flag_edges"]


def _as_mask2d(mask) -> np.ndarray:
    m = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_))
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D (nchans, nsamples); got shape {m.shape}")
    return m


def dilate(
    mask, size: int | tuple[int, int] = 3, *, nthreads: int | None = None
) -> np.ndarray:
    """Grow flagged regions with a ``(size_freq, size_time)`` box, as
    ``scipy.ndimage.binary_dilation(mask, np.ones(size))``. An int applies to
    both axes; 1 leaves an axis alone."""
    m = _as_mask2d(mask)
    if isinstance(size, (int, np.integer)):
        sf = st = int(size)
    else:
        sf, st = size
    return _core.dilate(
        m,
        norm_window(sf, name="size"),
        norm_window(st, name="size"),
        norm_threads(nthreads),
    )


def sir(
    mask, eta: float = 0.2, axis: int | str = "both", *, nthreads: int | None = None
) -> np.ndarray:
    """Scale-invariant rank (SIR) operator (Offringa, van de Gronde & Roerdink
    2012, A&A 539, A95).

    Along each lane, a sample is flagged when it lies in some interval whose
    flagged fraction is at least ``1 - eta``. This grows flagged regions in
    proportion to their size and fills gaps between nearby flags; ``eta = 0``
    leaves the mask unchanged and larger ``eta`` is more aggressive (0.2 is
    AOFlagger's default). Linear time per lane.

    ``axis`` is ``"time"``, ``"freq"`` or ``"both"`` (the OR of the two
    single-axis results of the input mask, as AOFlagger). Returns a new mask
    that includes the input.
    """
    m = _as_mask2d(mask)
    nt = norm_threads(nthreads)
    if axis == "both":
        return _core.sir(m, float(eta), 0, nt) | _core.sir(m, float(eta), 1, nt)
    return _core.sir(m, float(eta), norm_axis(axis), nt)


def occupancy(mask, axis: int | str = "time") -> np.ndarray:
    """Flagged fraction of each channel (``axis="time"``, over samples) or of
    each time sample (``axis="freq"``, over channels)."""
    m = _as_mask2d(mask)
    return m.mean(axis=norm_axis(axis))


def flag_occupancy(
    mask, max_chan_frac: float | None = 0.5, max_sample_frac: float | None = 0.5
) -> np.ndarray:
    """Flag whole channels whose flagged fraction exceeds ``max_chan_frac``
    and whole time samples whose flagged fraction exceeds
    ``max_sample_frac`` (``None`` disables either). Both fractions come from
    the input mask. Returns a new mask that includes the input."""
    m = _as_mask2d(mask)
    out = m.copy()
    if max_chan_frac is not None:
        out[m.mean(axis=1) > max_chan_frac, :] = True
    if max_sample_frac is not None:
        out[:, m.mean(axis=0) > max_sample_frac] = True
    return out


def flag_edges(mask, nchans: int = 0, nsamples: int = 0) -> np.ndarray:
    """Flag ``nchans`` channels at both band edges and ``nsamples`` samples at
    both ends of the time axis. Returns a new mask that includes the input."""
    out = np.array(_as_mask2d(mask), copy=True)
    if nchans > 0:
        out[:nchans] = True
        out[-nchans:] = True
    if nsamples > 0:
        out[:, :nsamples] = True
        out[:, -nsamples:] = True
    return out
