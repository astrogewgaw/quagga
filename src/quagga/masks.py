"""Operations on masks: boolean (nchans, nsamples) arrays, True = flagged."""

from __future__ import annotations

import numpy as np

from . import _core
from ._validate import norm_axis, norm_threads, norm_window

__all__ = ["dilate", "sir", "occupancy", "flag_occupancy", "flag_edges"]


def _as_mask2d(mask) -> np.ndarray:
    m = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_))
    if m.ndim != 2:
        raise ValueError(
            f"mask must be 2-D (nchans, nsamples); got shape {m.shape}"
        )
    return m


def dilate(
    mask, size: int | tuple[int, int] = 3, *, nthreads: int | None = None
) -> np.ndarray:
    """Grows flagged regions with a (size_freq, size_time) box.

    Equal to ``scipy.ndimage.binary_dilation(mask, np.ones(size))``.

    Args:
        mask: A (nchans, nsamples) mask.
        size: The box size in channels and samples. An int applies to both axes;
            1 leaves an axis alone.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A new mask that includes the input.

    Raises:
        ValueError: If the mask is not 2-D or a size is not a positive integer.
    """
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
    mask,
    eta: float = 0.2,
    axis: int | str = "both",
    *,
    nthreads: int | None = None,
) -> np.ndarray:
    """Applies the scale-invariant rank (SIR) operator.

    Along each lane, a sample is flagged when it lies in some interval whose
    flagged fraction is at least ``1 - eta``. This grows flagged regions in
    proportion to their size and fills gaps between nearby flags, in linear time
    per lane.

    Reference: A. R. Offringa, J. J. van de Gronde & J. B. T. M. Roerdink 2012,
    A&A 539, A95.

    Args:
        mask: A (nchans, nsamples) mask.
        eta: The aggressiveness, in [0, 1]. 0 leaves the mask unchanged; 0.2 is
            AOFlagger's default.
        axis: "time", "freq" or "both" (the OR of the two single-axis results of
            the input mask, as in AOFlagger).
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A new mask that includes the input.

    Raises:
        ValueError: If the mask is not 2-D, or eta or axis is invalid.
    """
    m = _as_mask2d(mask)
    nt = norm_threads(nthreads)
    if axis == "both":
        return _core.sir(m, float(eta), 0, nt) | _core.sir(m, float(eta), 1, nt)
    return _core.sir(m, float(eta), norm_axis(axis), nt)


def occupancy(mask, axis: int | str = "time") -> np.ndarray:
    """Returns the flagged fraction of each channel or of each time sample.

    Args:
        mask: A (nchans, nsamples) mask.
        axis: The axis to average over: "time" gives one value per channel,
            "freq" one per time sample.

    Returns:
        A 1-D float64 array.
    """
    m = _as_mask2d(mask)
    return m.mean(axis=norm_axis(axis))


def flag_occupancy(
    mask, max_chan_frac: float | None = 0.5, max_sample_frac: float | None = 0.5
) -> np.ndarray:
    """Flags whole channels and time samples that are mostly flagged already.

    Both fractions come from the input mask.

    Args:
        mask: A (nchans, nsamples) mask.
        max_chan_frac: Channels with a larger flagged fraction are flagged
            entirely; None disables this.
        max_sample_frac: The same, for time samples.

    Returns:
        A new mask that includes the input.
    """
    m = _as_mask2d(mask)
    out = m.copy()
    if max_chan_frac is not None:
        out[m.mean(axis=1) > max_chan_frac, :] = True
    if max_sample_frac is not None:
        out[:, m.mean(axis=0) > max_sample_frac] = True
    return out


def flag_edges(mask, nchans: int = 0, nsamples: int = 0) -> np.ndarray:
    """Flags the edges of the band and of the time axis.

    Args:
        mask: A (nchans, nsamples) mask.
        nchans: The number of channels to flag at each band edge.
        nsamples: The number of samples to flag at each end of the time axis.

    Returns:
        A new mask that includes the input.
    """
    out = np.array(_as_mask2d(mask), copy=True)
    if nchans > 0:
        out[:nchans] = True
        out[-nchans:] = True
    if nsamples > 0:
        out[:, :nsamples] = True
        out[:, -nsamples:] = True
    return out
