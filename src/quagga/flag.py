"""Robust outlier flagging of channels and time samples.

GPTool-style flaggers (below) and IQRM (:func:`iqrm`, Morello et al. 2022).

After GPTool (A. Chowdhury, https://github.com/chowdhuryaditya/gptool), the
GMRT pulsar tool: channels are flagged from a per-block bandshape, time
samples from the zero-DM series of the unflagged channels, each with a
robust centre/rms (median + MAD, or histogram mode + FWHM) and a
``threshold * rms`` cut, optionally followed by flag post-processing. GPTool
is unlicensed; this is an independent implementation of its algorithms.
Masks are True = flagged.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import _core, stats
from ._validate import as_dynspec, norm_threads, norm_window

__all__ = [
    "robust_stats",
    "flag_series",
    "bandshape",
    "zero_dm_series",
    "flag_channels",
    "flag_samples",
    "smooth_flags",
    "keep_narrow",
    "subband_confirm",
    "gptool",
    "GPToolResult",
    "iqrm_mask",
    "iqrm",
    "IQRM_STATS",
]

_FWHM_TO_STD = 2.0 * np.sqrt(2.0 * np.log(2.0))  # 2.3548...


def _series(x, mask=None) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64).ravel()
    ok = np.isfinite(v)
    if mask is not None:
        ok &= ~np.asarray(mask, dtype=bool).ravel()
    return v[ok]


def robust_stats(x, method: str = "mad", *, mask=None) -> tuple[float, float]:
    """Robust ``(centre, rms)`` of a 1-D series, ignoring NaN/flagged values.

    ``"mad"``: median and 1.4826 * MAD. ``"histogram"`` (GPTool): bin the
    values with width ``4 * rms_mad / n**(1/3)``; centre = middle of the modal
    bin; rms = width of the region around the mode where counts are at least
    half the peak, divided by 2.355 (FWHM of a Gaussian). Returns NaNs for an
    empty series.
    """
    v = _series(x, mask)
    if v.size == 0:
        return (np.nan, np.nan)
    med = float(np.median(v))
    rms = float(np.median(np.abs(v - med)) * stats.MAD_TO_STD)
    if method == "mad":
        return (med, rms)
    if method != "histogram":
        raise ValueError(f"method must be 'mad' or 'histogram'; got {method!r}")
    if not rms > 0:
        return (med, rms)
    width = 4.0 * rms / v.size ** (1.0 / 3.0)
    lo = float(v.min())
    nbins = int((float(v.max()) - lo) / width) + 1
    idx = np.minimum(((v - lo) / width).astype(np.int64), nbins - 1)
    hist = np.bincount(idx, minlength=nbins)
    mode = int(np.argmax(hist))
    half = hist[mode] / 2.0
    right = mode
    while right + 1 < nbins and hist[right + 1] >= half:
        right += 1
    left = mode
    while left - 1 >= 0 and hist[left - 1] >= half:
        left -= 1
    # GPTool counts the bins from the first below-half bin on the left to the
    # first below-half bin on the right: (right - left + 2) bins.
    return (lo + (mode + 0.5) * width, (right - left + 2) * width / _FWHM_TO_STD)


def flag_series(x, threshold: float, *, method: str = "mad", mask=None,
                consecutive: int = 1, center: float | None = None,
                rms: float | None = None) -> np.ndarray:
    """Flag ``|x - centre| > threshold * rms`` in a 1-D series.

    ``consecutive=2`` is GPTool's multi-point filter: a sample is flagged
    only if it and a neighbour both exceed the cut. ``center``/``rms``
    override :func:`robust_stats`. Already flagged values (``mask``) stay
    flagged.
    """
    v = np.asarray(x, dtype=np.float64).ravel()
    c, r = robust_stats(v, method, mask=mask)
    c = c if center is None else center
    r = r if rms is None else rms
    with np.errstate(invalid="ignore"):
        hit = np.abs(v - c) > threshold * r
    if consecutive == 2:
        pair = hit[:-1] & hit[1:]
        hit = np.zeros_like(hit)
        hit[:-1] |= pair
        hit[1:] |= pair
    elif consecutive != 1:
        raise ValueError("consecutive must be 1 or 2")
    if mask is not None:
        hit |= np.asarray(mask, dtype=bool).ravel()
    return hit


def bandshape(data, kind: str = "mean", *, window: int = 31, time_mask=None,
              nthreads: int | None = None) -> np.ndarray:
    """Per-channel statistic over (unflagged) time samples.

    ``"mean"``: mean bandshape. ``"normalized"``: the mean divided by its
    running median across channels (``window`` channels, truncated at the
    band edges), so the bandpass shape is removed. ``"snr"``: mean / std.
    ``time_mask`` (nsamples,) excludes time samples.
    """
    x = as_dynspec(data)
    m = None
    if time_mask is not None:
        tm = np.asarray(time_mask, dtype=bool).ravel()
        if tm.shape[0] != x.shape[0]:
            raise ValueError("time_mask must have nsamples values")
        m = np.ascontiguousarray(np.broadcast_to(tm[:, None], x.shape))
    mom = stats.moments(x, 0, mask=m, nthreads=nthreads)
    if kind == "mean":
        return mom.mean
    if kind == "snr":
        with np.errstate(all="ignore"):
            return mom.mean / np.sqrt(mom.var)
    if kind == "normalized":
        w = norm_window(window)
        smooth = stats.running_median(mom.mean[None, :].astype(np.float32), w, 1,
                                      mode="constant", cval=np.nan,
                                      nthreads=nthreads)[0].astype(np.float64)
        with np.errstate(all="ignore"):
            return np.where(smooth != 0, mom.mean / smooth, 0.0)
    raise ValueError(f"kind must be 'mean', 'normalized' or 'snr'; got {kind!r}")


def zero_dm_series(data, chan_mask=None, *, bandshape=None,
                   nthreads: int | None = None) -> np.ndarray:
    """Mean over unflagged channels of each time sample; with ``bandshape``,
    each channel is first divided by it (GPTool ``computeZeroDMNorm``)."""
    x = as_dynspec(data)
    nc = x.shape[1]
    good = np.ones(nc) if chan_mask is None else ~np.asarray(chan_mask, dtype=bool).ravel()
    if good.shape[0] != nc:
        raise ValueError("chan_mask must have nchans values")
    w = good.astype(np.float64)
    if bandshape is not None:
        b = np.asarray(bandshape, dtype=np.float64).ravel()
        with np.errstate(all="ignore"):
            w = np.where(good & (b != 0) & np.isfinite(b), 1.0 / b, 0.0)
    ngood = np.count_nonzero(w)
    if ngood == 0:
        return np.full(x.shape[0], np.nan)
    return _core.row_weighted_sum(x, np.ascontiguousarray(w / ngood), norm_threads(nthreads))


def flag_channels(data, threshold: float = 3.0, *, kind: str = "normalized",
                  method: str = "mad", window: int = 31, time_mask=None,
                  nthreads: int | None = None) -> np.ndarray:
    """Flag channels whose :func:`bandshape` statistic is a robust outlier
    (GPTool channel filtering)."""
    b = bandshape(data, kind, window=window, time_mask=time_mask, nthreads=nthreads)
    return flag_series(b, threshold, method=method, mask=~np.isfinite(b))


def flag_samples(data, threshold: float = 3.0, *, chan_mask=None, method: str = "mad",
                 consecutive: int = 1, bandshape=None,
                 nthreads: int | None = None) -> np.ndarray:
    """Flag time samples whose zero-DM value (over unflagged channels) is a
    robust outlier (GPTool time-domain filtering)."""
    z = zero_dm_series(data, chan_mask, bandshape=bandshape, nthreads=nthreads)
    return flag_series(z, threshold, method=method, consecutive=consecutive)


# ------------------------------------------------------------ post-processing
def smooth_flags(flags, window: int, threshold: float = 0.5) -> np.ndarray:
    """Flag a whole window around any sample whose surroundings are mostly
    flagged: if the unflagged fraction in ``[i - window//2, i + window//2]``
    (truncated at the ends) is below ``threshold``, that window is flagged
    (GPTool ``smoothFlags``)."""
    f = np.asarray(flags, dtype=bool).ravel()
    n = f.size
    s = norm_window(window) // 2
    c = np.concatenate([[0], np.cumsum(f, dtype=np.int64)])
    i = np.arange(n)
    lo, hi = np.maximum(i - s, 0), np.minimum(i + s + 1, n)
    good_frac = 1.0 - (c[hi] - c[lo]) / (hi - lo)
    seed = good_frac < threshold
    # Flag [i - s, i + s] for every seed i: dilation by a box of 2s + 1.
    d = np.concatenate([[0], np.cumsum(seed, dtype=np.int64)])
    return f | ((d[np.minimum(i + s + 1, n)] - d[np.maximum(i - s, 0)]) > 0)


def keep_narrow(flags, on_width: int, off_width: int = 0) -> np.ndarray:
    """Keep only flags that belong to short bursts: a flagged sample survives
    if at most ``on_width`` samples are flagged in the surrounding
    ``[i - h, i + h)``, ``h = (on_width + 2 * off_width + 1) // 2`` (GPTool
    ``flagWidthThreshold``; long stretches — likely astrophysical or
    baseline changes — are unflagged)."""
    f = np.asarray(flags, dtype=bool).ravel()
    n = f.size
    h = (int(on_width) + 2 * int(off_width) + 1) // 2
    c = np.concatenate([[0], np.cumsum(f, dtype=np.int64)])
    i = np.arange(n)
    cnt = c[np.minimum(i + h, n)] - c[np.maximum(i - h, 0)]
    return f & (cnt <= on_width)


def subband_confirm(data, flags, *, center: float, cut: float, nsub: int, ndetect: int,
                    chan_mask=None) -> np.ndarray:
    """Keep a time flag only if more than ``ndetect`` of ``nsub`` equal
    subbands (unflagged channels averaged) deviate from ``center`` by more
    than ``cut / sqrt(nsub)`` (GPTool ``subbandFlagging``): broadband events
    survive, narrowband ones do not. Channels beyond ``nsub * (nchans //
    nsub)`` are ignored."""
    x = as_dynspec(data)
    f = np.asarray(flags, dtype=bool).ravel()
    nc = x.shape[1]
    good = np.ones(nc, bool) if chan_mask is None else ~np.asarray(chan_mask, bool).ravel()
    per = nc // int(nsub)
    if per < 1:
        raise ValueError("nsub must be <= nchans")
    rows = np.flatnonzero(f)
    out = np.zeros_like(f)
    if rows.size == 0:
        return out
    sub = x[rows, : per * nsub].astype(np.float64).reshape(rows.size, nsub, per)
    g = good[: per * nsub].reshape(nsub, per)
    cnt = g.sum(axis=1)
    with np.errstate(all="ignore"):
        means = (sub * g).sum(axis=2) / cnt
    dev = np.abs(means - center) > cut / np.sqrt(nsub)
    dev &= cnt > 0
    out[rows] = dev.sum(axis=1) > ndetect
    return out


# -------------------------------------------------------------------- pipeline
class GPToolResult(NamedTuple):
    """Cleaned data, time-sample flags (nsamples,), channel flags (nchans,)."""

    data: np.ndarray
    time_mask: np.ndarray
    chan_mask: np.ndarray


def gptool(data, *, chan_threshold: float = 2.5, time_threshold: float = 3.0,
           bandshape_kind: str = "normalized", window: int = 31,
           chan_method: str = "mad", time_method: str = "histogram",
           consecutive: int = 1, smooth_window: int = 0, smooth_threshold: float = 0.5,
           replace: str = "bandshape", nthreads: int | None = None) -> GPToolResult:
    """GPTool's block cleaning: flag channels from the bandshape, flag time
    samples from the zero-DM series of the good channels (normalised by the
    smoothed bandshape), optionally smooth the time flags, and replace
    flagged channels/samples.

    ``replace``: ``"bandshape"`` (each channel's mean over unflagged
    samples — GPTool's smooth-bandshape replacement), ``"zero"``, or ``None``
    (data returned unchanged as float32).
    """
    x = as_dynspec(data)
    nt = norm_threads(nthreads)
    chan_mask = flag_channels(x, chan_threshold, kind=bandshape_kind, method=chan_method,
                              window=window, nthreads=nthreads)
    mean_bp = bandshape(x, "mean", nthreads=nthreads)
    smooth_bp = stats.running_median(np.nan_to_num(mean_bp)[None, :].astype(np.float32),
                                     norm_window(window), 1, mode="constant", cval=np.nan,
                                     nthreads=nthreads)[0].astype(np.float64)
    time_mask = flag_samples(x, time_threshold, chan_mask=chan_mask, method=time_method,
                             consecutive=consecutive, bandshape=smooth_bp, nthreads=nthreads)
    if smooth_window > 0:
        time_mask = smooth_flags(time_mask, smooth_window, smooth_threshold)
    if replace is None:
        out = _core.affine(x, None, None, None, None, None, False, 0.0, "float32", nt)
        return GPToolResult(out, time_mask, chan_mask)
    if replace not in ("bandshape", "zero"):
        raise ValueError(f"replace must be 'bandshape', 'zero' or None; got {replace!r}")
    good_bp = bandshape(x, "mean", time_mask=time_mask, nthreads=nthreads)
    fill = np.zeros(x.shape[1]) if replace == "zero" else np.nan_to_num(good_bp)
    out = _core.affine(x, None, None, None, None, None, False, 0.0, "float32", nt)
    out[time_mask] = fill.astype(np.float32)[None, :]
    _core.fill_channels(out, np.ascontiguousarray(chan_mask), np.ascontiguousarray(fill), None,
                        0, nt)
    return GPToolResult(out, time_mask, chan_mask)


# ------------------------------------------------------------------------ IQRM
#: Per-channel statistics for :func:`iqrm` (larger = more contaminated).
IQRM_STATS = ("std", "var", "mean", "skew", "kurt", "lag1")


def iqrm_mask(x, radius: int, threshold: float = 3.0, *, ignore=None) -> np.ndarray:
    """IQRM outlier mask of a 1-D statistic (Morello et al. 2022).

    For lags ±1, ±2, ±3, ±4, ±6, ±9, … up to ``radius``, the lagged
    differences ``x[i] - x[i - lag]`` (indices clamped at the ends) whose
    excess over their median is above ``threshold`` × IQR/1.349 count as a
    vote from ``i - lag`` against ``i``. ``i`` is flagged if any of its voters
    cast fewer votes than ``i`` received. One-sided: only high values are
    outliers. NaNs and ``ignore`` (indices or a bool mask) are known-bad: they
    never vote and are flagged. Same results as ``iqrm.iqrm_mask``
    (V. Morello, MIT).
    """
    v = np.array(x, dtype=np.float64).ravel()
    if ignore is not None:
        v[np.asarray(ignore)] = np.nan
    r = int(radius)
    if r < 1:
        raise ValueError(f"radius must be >= 1; got {radius}")
    return _core.iqrm_mask(np.ascontiguousarray(v), r, float(threshold))


def iqrm(data, radius: int | None = None, threshold: float = 3.0, *, stat: str = "std",
         mask=None, ignore=None, nthreads: int | None = None) -> np.ndarray:
    """IQRM channel mask of a dynamic spectrum.

    Computes a per-channel statistic over time (``stat``: ``"std"``
    (default, as Morello et al.), ``"var"``, ``"mean"``, ``"skew"`` (absolute
    value), ``"kurt"`` (excess), ``"lag1"`` (absolute lag-1 autocorrelation) —
    the choices of iqrm_apollo, K. Rajwade, MIT) and applies
    :func:`iqrm_mask`. ``radius`` defaults to 10% of the channels (the
    recommended value). ``mask`` (2-D) excludes samples from the statistic;
    ``ignore`` marks known-bad channels.
    """
    from ._validate import as_mask

    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    if stat not in IQRM_STATS:
        raise ValueError(f"stat must be one of {IQRM_STATS}; got {stat!r}")
    mom = stats.moments(x, 0, mask=m, nthreads=nthreads)
    values = {
        "std": lambda: np.sqrt(mom.var),
        "var": lambda: mom.var,
        "mean": lambda: mom.mean,
        "skew": lambda: np.abs(mom.skew),
        "kurt": lambda: mom.kurt,
        "lag1": lambda: np.abs(mom.lag1),
    }[stat]()
    r = max(int(0.1 * x.shape[1]), 1) if radius is None else radius
    return iqrm_mask(values, r, threshold, ignore=ignore)
