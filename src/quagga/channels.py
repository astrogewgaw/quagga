"""Channel masks from per-channel statistics (jess ``channel_masks``).

:func:`channel_stat` computes one statistic per channel over time,
:func:`channel_masker` removes the slow trend across the band with a fitter
and flags outlying channels with :func:`z_score_flagger`, and
:func:`filter_weights` builds weights that taper off band edges and filter
roll-offs.

Reference: Kania, J. W., jess (https://github.com/josephwkania/jess).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from . import stats
from ._validate import as_dynspec, as_mask
from .fitters import get_fitter, median_fitter
from .gaussianity import kurtosis_z, skew_z

__all__ = [
    "CHANNEL_STATS",
    "channel_stat",
    "shannon_entropy",
    "z_score_flagger",
    "channel_masker",
    "filter_weights",
]

#: Names accepted by :func:`channel_stat` (jess ``stat_test`` names are also
#: accepted: ``stand-dev``, ``d'angostino``, ``midhing``, ``shannon-entropy``).
CHANNEL_STATS = ("98-2", "91-9", "90-10", "75-25", "mad", "std", "mean", "midhinge",
                 "trimean", "skew", "kurtosis", "dagostino", "jarque-bera", "entropy", "lag1")

_ALIASES = {"stand-dev": "std", "d'angostino": "dagostino", "dagostino-k2": "dagostino",
            "midhing": "midhinge", "shannon-entropy": "entropy", "iqr": "75-25",
            "jarque_bera": "jarque-bera", "autocorrelation": "lag1"}

_RANGES = {"98-2": (0.02, 0.98), "91-9": (0.09, 0.91), "90-10": (0.10, 0.90)}


def shannon_entropy(data, *, mask=None) -> np.ndarray:
    """Shannon entropy (natural units) of the distribution of values in each
    channel: ``-sum p log p`` over the distinct values (jess
    ``shannon_entropy``). Flagged samples are ignored."""
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    nr, nc = x.shape
    out = np.zeros(nc)
    if m is None and x.dtype == np.uint8:
        counts = np.zeros((nc, 256), dtype=np.int64)
        offs = np.arange(nc, dtype=np.int64) * 256
        for r0 in range(0, nr, 1024):
            codes = x[r0:r0 + 1024].astype(np.int64) + offs
            counts += np.bincount(codes.ravel(), minlength=nc * 256).reshape(nc, 256)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = counts / counts.sum(axis=1, keepdims=True)
            return -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    for c0 in range(0, nc, 256):
        block = x[:, c0:c0 + 256].astype(np.float64)
        if m is not None:
            block = np.where(m[:, c0:c0 + 256], np.nan, block)
        block = np.sort(block, axis=0)  # NaNs sort last
        for j in range(block.shape[1]):
            v = block[:, j]
            v = v[~np.isnan(v)]
            if v.size == 0:
                out[c0 + j] = np.nan
                continue
            edges = np.flatnonzero(np.diff(v)) + 1
            runs = np.diff(np.concatenate([[0], edges, [v.size]]))
            p = runs / v.size
            out[c0 + j] = -np.sum(p * np.log(p))
    return out


def channel_stat(data, stat: str, *, mask=None, nthreads: int | None = None) -> np.ndarray:
    """One statistic per channel, computed over time (jess ``stat_test``).

    ``stat`` is one of :data:`CHANNEL_STATS`:

    * scale: ``"98-2"``, ``"91-9"``, ``"90-10"`` (quantile ranges),
      ``"75-25"`` (normal-scaled IQR), ``"mad"`` (normal-scaled), ``"std"``
    * centre: ``"mean"``, ``"midhinge"`` ((q25 + q75) / 2), ``"trimean"``
    * Gaussianity: ``"skew"``, ``"kurtosis"`` (excess), ``"dagostino"`` (K²,
      as ``scipy.stats.normaltest``), ``"jarque-bera"``
    * other: ``"entropy"`` (Shannon entropy of the values), ``"lag1"``
      (lag-1 autocorrelation)

    Quantiles use linear interpolation; moments are the biased estimators.
    Flagged and NaN samples are ignored.
    """
    name = _ALIASES.get(stat.lower(), stat.lower())
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    if name in _RANGES:
        lo, hi = stats.quantile(x, list(_RANGES[name]), axis=0, mask=m, nthreads=nthreads)
        return hi - lo
    if name == "75-25":
        return stats.iqr(x, axis=0, mask=m, scale="normal", nthreads=nthreads)
    if name == "mad":
        return np.asarray(stats.mad(x, axis=0, mask=m, scale="normal", nthreads=nthreads))
    if name in ("midhinge", "trimean"):
        q25, q50, q75 = stats.quantile(x, [0.25, 0.5, 0.75], axis=0, mask=m, nthreads=nthreads)
        return (q25 + q75) / 2.0 if name == "midhinge" else (q25 + 2.0 * q50 + q75) / 4.0
    if name == "entropy":
        return shannon_entropy(x, mask=m)
    if name not in CHANNEL_STATS:
        raise ValueError(f"unknown statistic {stat!r}; available: {CHANNEL_STATS}")
    mo = stats.moments(x, axis=0, mask=m, nthreads=nthreads)
    if name == "mean":
        return mo.mean
    if name == "std":
        return np.sqrt(mo.var)
    if name == "skew":
        return mo.skew
    if name == "kurtosis":
        return mo.kurt
    if name == "lag1":
        return np.asarray(mo.lag1)
    n = mo.n.astype(np.float64)
    if name == "dagostino":
        return skew_z(mo.skew, n) ** 2 + kurtosis_z(mo.kurt, n) ** 2
    # jarque-bera
    return n / 6.0 * (mo.skew**2 + mo.kurt**2 / 4.0)


def z_score_flagger(values, sigma: float = 6.0, *, flag_above: bool = True,
                    flag_below: bool = True,
                    scale: str | Callable[[np.ndarray], float] = "mad") -> np.ndarray:
    """Flag values more than ``sigma`` robust standard deviations from the
    median (jess ``z_score_flagger``). ``scale`` is ``"mad"`` (normal-scaled
    MAD, the default), ``"iqr"`` (normal-scaled IQR), ``"std"`` or a
    callable. NaN values are ignored and flagged."""
    v = np.asarray(values, dtype=np.float64)
    if not (flag_above or flag_below):
        raise ValueError("flag_above and flag_below cannot both be False")
    ok = np.isfinite(v)
    good = v[ok]
    if good.size == 0:
        return ~ok
    med = np.median(good)
    if callable(scale):
        s = float(scale(good))
    elif scale == "mad":
        s = np.median(np.abs(good - med)) * stats.MAD_TO_STD
    elif scale == "iqr":
        q25, q75 = np.percentile(good, [25, 75])
        s = (q75 - q25) * stats.IQR_TO_STD
    elif scale == "std":
        s = float(np.std(good))
    else:
        raise ValueError(f"scale must be 'mad', 'iqr', 'std' or a callable; got {scale!r}")
    dev = np.where(ok, v - med, 0.0)
    out = np.zeros(v.shape, bool)
    if flag_above:
        out |= dev > sigma * s
    if flag_below:
        out |= dev < -sigma * s
    return out | ~ok


def channel_masker(data, test: str | Sequence[str], sigma: float = 4.0, *,
                   fitter: str | Callable[..., np.ndarray] = "median", chans_per_fit: int = 30,
                   flag_above: bool = True, flag_below: bool = True, mask=None,
                   nthreads: int | None = None) -> np.ndarray:
    """Flag channels whose statistic stands out from the band (jess
    ``channel_masker`` with the z-score flagger).

    ``test`` names a :func:`channel_stat`. The trend across channels is
    removed with ``fitter`` (``chans_per_fit`` channels per fit; 0 skips) and
    the residual is flagged with :func:`z_score_flagger`. With two tests
    ``(a, b)`` the residual is ``a - fit(b)`` (``a - b`` when
    ``chans_per_fit`` is 0); e.g. ``("std", "75-25")`` flags channels whose
    standard deviation exceeds their robust spread.

    Returns a per-channel mask (True = flagged).
    """
    tests = [test] if isinstance(test, str) else list(test)
    if len(tests) not in (1, 2):
        raise ValueError("test must be one statistic or a pair")
    values = channel_stat(data, tests[0], mask=mask, nthreads=nthreads)
    base = values if len(tests) == 1 else channel_stat(data, tests[1], mask=mask,
                                                       nthreads=nthreads)
    if chans_per_fit > 0:
        ok = np.isfinite(base)
        filled = np.where(ok, base, np.median(base[ok]) if ok.any() else 0.0)
        values = values - get_fitter(fitter)(filled, chans_per_fit=int(chans_per_fit))
    elif len(tests) == 2:
        values = values - base
    return z_score_flagger(values, sigma, flag_above=flag_above, flag_below=flag_below)


def filter_weights(data, *, metric: str | Callable = "median", bandpass_smooth_length: int = 50,
                   cut_sigma: float = 2 / 3, smooth_sigma: float = 30,
                   mask=None, nthreads: int | None = None) -> np.ndarray:
    """Per-channel weights that are 0 where the bandpass is low (band edges,
    filter roll-off) and 1 elsewhere, with a Gaussian taper (jess
    ``filter_weights``).

    The bandpass is ``metric`` over time (``"median"``, ``"mean"``, or a
    callable taking the 2-D data and ``axis=0``). Channels whose bandpass,
    smoothed by a ``bandpass_smooth_length`` median fitter, is below
    ``cut_sigma`` times the normal-scaled MAD of the raw bandpass get weight
    0. The 0/1 weights are then smoothed by a Gaussian of ``smooth_sigma``
    channels (``scipy.ndimage.gaussian_filter1d``, reflect edges); 0 returns
    the boolean good-channel mask instead.
    """
    if callable(metric):
        bp = np.asarray(metric(np.asarray(data), axis=0), dtype=np.float64)
    elif metric == "median":
        bp = stats.median(data, axis=0, mask=mask, nthreads=nthreads)
    elif metric == "mean":
        bp = stats.moments(data, axis=0, mask=mask, nthreads=nthreads).mean
    else:
        raise ValueError(f"metric must be 'median', 'mean' or a callable; got {metric!r}")
    bp = np.asarray(bp, dtype=np.float64)
    threshold = np.median(np.abs(bp - np.median(bp))) * stats.MAD_TO_STD * cut_sigma
    if bandpass_smooth_length > 1:
        bp = median_fitter(bp, chans_per_fit=int(bandpass_smooth_length))
    good = bp > threshold
    if smooth_sigma <= 0:
        return good
    return _gaussian_filter1d(good.astype(np.float64), float(smooth_sigma))


def _gaussian_filter1d(v: np.ndarray, sigma: float, truncate: float = 4.0) -> np.ndarray:
    """``scipy.ndimage.gaussian_filter1d`` (order 0, ``reflect`` mode)."""
    radius = int(truncate * sigma + 0.5)
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    w = np.exp(-0.5 * (t / sigma) ** 2)
    w /= w.sum()
    vp = np.pad(v, radius, mode="symmetric")
    return np.correlate(vp, w, mode="valid")
