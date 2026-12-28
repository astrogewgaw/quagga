"""RFI detectors.

Every detector takes ``(nchans, nsamples)`` data and returns a boolean mask
of the same shape holding the samples **it** flags. ``mask`` (True = bad)
marks samples to ignore: they are left out of every statistic and never
returned as new flags. Combine results with ``|``::

    mask = quagga.flag.patches(data)
    mask |= quagga.flag.channels(data, "std", mask=mask)
    mask |= quagga.flag.sumthreshold(data, mask=mask)

NaNs in float data are treated like flagged samples.

* :func:`channels` — channels (or channel blocks) whose statistic is an
  outlier across the band: std, kurtosis, D'Agostino, entropy, ...; z-score
  or IQRM
* :func:`samples` — outliers in each channel's time series
* :func:`spectra` — outliers in each spectrum, per channel subband
* :func:`broadband` — outliers in the zero-DM time series
* :func:`patches` — dropped packets (spectra with no variation)
* :func:`spectral_kurtosis` — blocks whose spectral kurtosis is not Gaussian
* :func:`sumthreshold` — SumThreshold on the residual after background
  removal
* :func:`arpls_st` — ArPLS-SumThreshold (band and blob RFI)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from . import _core, bandpass, stats
from ._validate import (
    as_dynspec,
    as_mask,
    norm_axis,
    norm_side,
    norm_threads,
    norm_window,
)

__all__ = [
    "channels",
    "samples",
    "spectra",
    "broadband",
    "patches",
    "spectral_kurtosis",
    "sumthreshold",
    "arpls_st",
    "CHANNEL_STATS",
]

#: Statistics accepted by :func:`channels`.
CHANNEL_STATS = (
    "mean",
    "median",
    "std",
    "mad",
    "iqr",
    "skew",
    "kurtosis",
    "lag1",
    "dagostino",
    "jarque_bera",
    "entropy",
)

# Level / spread statistics scale with a channel's gain: detrended by ratio.
_RATIO_STATS = ("mean", "median", "std", "mad", "iqr")


# ------------------------------------------------------------------ helpers
def _prepare(data, mask):
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    return x, m


def _min_noise(data) -> float:
    """Returns the lowest credible noise level: half a count for integers.

    The MAD of coarsely quantised noise is 0 when most samples are equal.
    """
    integer = np.issubdtype(np.asarray(data).dtype, np.integer)
    return 0.5 * stats.MAD_TO_STD if integer else 0.0


def _new(flags: np.ndarray, m, shape) -> np.ndarray:
    """Expands flags to the given shape and removes the input mask from them."""
    out = np.empty(shape, dtype=np.bool_)
    out[...] = flags
    if m is not None:
        np.greater(out, m, out=out)  # out & ~m without a temporary
    return out


def _robust(v: np.ndarray, method: str = "mad") -> tuple[float, float]:
    """Returns the robust (centre, rms) of the finite values of v.

    ``"mad"``
        The median and normal-scaled MAD.
    ``"histogram"`` (after GPTool, A. Chowdhury)
        Bins of width ``4 rms_mad / n**(1/3)``. The centre is the middle of the
        modal bin; the rms is the width of the region around the mode where
        counts are at least half the peak, divided by 2.355 (Gaussian FWHM).
    """
    v = np.asarray(v, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (np.nan, np.nan)
    med = float(np.median(v))
    rms = float(np.median(np.abs(v - med)) * stats.MAD_TO_STD)
    if method == "mad" or not rms > 0:
        if method not in ("mad", "histogram"):
            raise ValueError(
                f"method must be 'mad' or 'histogram'; got {method!r}"
            )
        return (med, rms)
    if method != "histogram":
        raise ValueError(f"method must be 'mad' or 'histogram'; got {method!r}")
    width = 4.0 * rms / v.size ** (1.0 / 3.0)
    v = v[np.abs(v - med) <= 100.0 * rms]  # bounds the number of bins
    lo = float(v.min())
    nbins = int((float(v.max()) - lo) / width) + 1
    hist = np.bincount(
        np.minimum(((v - lo) / width).astype(np.int64), nbins - 1),
        minlength=nbins,
    )
    mode = int(np.argmax(hist))
    half = hist[mode] / 2.0
    right = mode
    while right + 1 < nbins and hist[right + 1] >= half:
        right += 1
    left = mode
    while left - 1 >= 0 and hist[left - 1] >= half:
        left -= 1
    return (
        lo + (mode + 0.5) * width,
        (right - left + 2) * width / 2.3548200450309493,
    )


def _subsample(r: np.ndarray, target: int = 1 << 21) -> np.ndarray:
    """Returns every k-th sample along time, about target samples in all."""
    step = max(1, r.size // target)
    return r[:, ::step] if step > 1 and r.shape[1] >= step else r


def _outliers(dev: np.ndarray, cut, side: str) -> np.ndarray:
    """Returns where dev is beyond cut on the requested side (NaN: False)."""
    with np.errstate(invalid="ignore"):
        if side == "both":
            return np.abs(dev) > cut
        if side == "high":
            return dev > cut
        return dev < -cut


def _blocks(nsamples: int, frame: int | None) -> np.ndarray:
    """Returns the edges of blocks of frame samples along time.

    A trailing remainder shorter than ``frame / 2`` joins the last block.
    """
    if frame is None:
        return np.array([0, nsamples], dtype=np.int64)
    f = norm_window(frame, name="frame")
    if nsamples == 0:
        raise ValueError("data has no samples")
    nb = nsamples // f
    edges = list(range(0, nb * f + 1, f)) if nb else [0]
    rest = nsamples - nb * f
    if rest:
        if nb and rest < f / 2:
            edges[-1] = nsamples
        else:
            edges.append(nsamples)
    return np.asarray(edges, dtype=np.int64)


def _per_block(x, m, edges, fn) -> list:
    """Applies fn(xb, mb), which gives per-row results, to every time block.

    Equal blocks are processed together as one (nchans * nblocks, frame) array.
    Returns a list of (nblocks, nchans) arrays, one per output of fn.
    """
    nr = x.shape[0]
    widths = np.diff(edges)
    nb = len(widths)
    outs = None
    # Leading run of equal-width blocks.
    k = 1
    while k < nb and widths[k] == widths[0]:
        k += 1
    spans = [(0, k)] + [(i, i + 1) for i in range(k, nb)]
    for b0, b1 in spans:
        c0, c1 = int(edges[b0]), int(edges[b1])
        nblk, w = b1 - b0, int(widths[b0])
        xb = np.ascontiguousarray(x[:, c0:c1]).reshape(nr * nblk, w)
        mb = (
            None
            if m is None
            else np.ascontiguousarray(m[:, c0:c1]).reshape(nr * nblk, w)
        )
        res = fn(xb, mb)
        res = res if isinstance(res, tuple) else (res,)
        if outs is None:
            outs = [np.empty((nb, nr)) for _ in res]
        for o, r in zip(outs, res, strict=True):
            o[b0:b1] = np.asarray(r, dtype=np.float64).reshape(nr, nblk).T
    return outs


def _expand(block_flags: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Expands (nblocks, nchans) flags to (nchans, nsamples)."""
    return np.repeat(block_flags.T, np.diff(edges), axis=1)


# ------------------------------------------------------ per-channel stats
def _skew_z(skew, n):
    """Returns D'Agostino's z-score of the biased skewness (scipy skewtest)."""
    b2 = np.asarray(skew, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    with np.errstate(all="ignore"):
        y = b2 * np.sqrt(((n + 1) * (n + 3)) / (6.0 * (n - 2)))
        beta2 = (
            3.0
            * (n * n + 27 * n - 70)
            * (n + 1)
            * (n + 3)
            / ((n - 2.0) * (n + 5) * (n + 7) * (n + 9))
        )
        w2 = -1 + np.sqrt(2 * (beta2 - 1))
        delta = 1 / np.sqrt(0.5 * np.log(w2))
        alpha = np.sqrt(2.0 / (w2 - 1))
        y = np.where(y == 0, 1, y)
        z = delta * np.log(y / alpha + np.sqrt((y / alpha) ** 2 + 1))
    return np.where(n < 8, np.nan, z)


def _kurtosis_z(kurt, n):
    """Returns the z-score of the biased excess kurtosis.

    After Anscombe & Glynn, as ``scipy.stats.kurtosistest``.
    """
    b2 = np.asarray(kurt, dtype=np.float64) + 3.0
    n = np.asarray(n, dtype=np.float64)
    with np.errstate(all="ignore"):
        e = 3.0 * (n - 1) / (n + 1)
        varb2 = (
            24.0
            * n
            * (n - 2)
            * (n - 3)
            / ((n + 1) * (n + 1.0) * (n + 3) * (n + 5))
        )
        xx = (b2 - e) / np.sqrt(varb2)
        sb1 = (
            6.0
            * (n * n - 5 * n + 2)
            / ((n + 7) * (n + 9))
            * np.sqrt((6.0 * (n + 3) * (n + 5)) / (n * (n - 2) * (n - 3)))
        )
        a = 6.0 + 8.0 / sb1 * (2.0 / sb1 + np.sqrt(1 + 4.0 / (sb1**2)))
        term1 = 1 - 2 / (9.0 * a)
        denom = 1 + xx * np.sqrt(2 / (a - 4.0))
        term2 = np.sign(denom) * np.where(
            denom == 0.0,
            np.nan,
            np.power((1 - 2.0 / a) / np.abs(denom), 1 / 3.0),
        )
        z = (term1 - term2) / np.sqrt(2 / (9.0 * a))
    return np.where(n < 5, np.nan, z)


def _entropy(x: np.ndarray, m) -> np.ndarray:
    """Returns the Shannon entropy (nats) of the values in each row."""
    nr = x.shape[0]
    if x.dtype == np.uint8:
        counts = np.zeros((nr, 256), dtype=np.int64)
        for r0 in range(0, nr, 256):
            blk = x[r0 : r0 + 256].astype(np.int64) + (
                np.arange(min(256, nr - r0))[:, None] * 256
            )
            good = blk.ravel() if m is None else blk[~m[r0 : r0 + 256]]
            counts[r0 : r0 + 256] = np.bincount(
                good, minlength=blk.shape[0] * 256
            ).reshape(-1, 256)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = counts / counts.sum(axis=1, keepdims=True)
            plogp = np.where(counts == 0, 0.0, p * np.log(p))
        return np.where(counts.any(axis=1), -plogp.sum(axis=1), np.nan)
    v = x.astype(np.float64)
    if m is not None:
        v = np.where(m, np.nan, v)
    v = np.sort(v, axis=1)  # NaNs last
    out = np.empty(nr)
    for i in range(nr):
        row = v[i][~np.isnan(v[i])]
        if row.size == 0:
            out[i] = np.nan
            continue
        edges = np.flatnonzero(np.diff(row)) + 1
        p = np.diff(np.concatenate([[0], edges, [row.size]])) / row.size
        out[i] = -np.sum(p * np.log(p))
    return out


def _row_stat(name, x, m, nthreads) -> np.ndarray:
    if callable(name):
        return np.asarray(name(x, m), dtype=np.float64)
    if name == "median":
        return stats.median(x, 1, mask=m, nthreads=nthreads)
    if name == "mad":
        return stats.mad(x, 1, mask=m, scale="normal", nthreads=nthreads)
    if name == "iqr":
        return stats.iqr(x, 1, mask=m, scale="normal", nthreads=nthreads)
    if name == "entropy":
        return _entropy(x, m)
    mo = stats.moments(x, 1, mask=m, nthreads=nthreads)
    if name == "mean":
        return mo.mean
    if name == "std":
        return np.sqrt(mo.var)
    if name == "skew":
        return mo.skew
    if name == "kurtosis":
        return mo.kurt
    if name == "lag1":
        return mo.lag1
    if name == "dagostino":
        return np.sqrt(
            _skew_z(mo.skew, mo.n) ** 2 + _kurtosis_z(mo.kurt, mo.n) ** 2
        )
    if name == "jarque_bera":
        return np.sqrt(mo.n / 6.0 * (mo.skew**2 + mo.kurt**2 / 4.0))
    raise ValueError(
        f"unknown statistic {name!r}; available: {CHANNEL_STATS} or a callable"
    )


def _iqrm(values: np.ndarray, radius: int, threshold: float) -> np.ndarray:
    v = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    return _core.iqrm_mask(v, int(radius), float(threshold))


def channels(
    data,
    stat: str | Callable | Sequence[str | Callable] = "std",
    sigma: float = 4.0,
    *,
    frame: int | None = None,
    method: str = "zscore",
    detrend: str | Callable | None = "median",
    side: str = "both",
    radius: int | None = None,
    mask=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Flags channels whose statistic stands out from the rest of the band.

    For every channel, or every block of a channel, one or more statistics are
    computed over the unflagged samples:

    * level and spread: ``"mean"``, ``"median"``, ``"std"``, ``"mad"`` and
      ``"iqr"`` (both normal-scaled)
    * shape: ``"skew"``, ``"kurtosis"`` (excess), ``"dagostino"`` (``sqrt`` of
      D'Agostino's K²) and ``"jarque_bera"`` (``sqrt`` of the JB statistic) —
      Gaussianity tests: noise is Gaussian, RFI usually is not
    * ``"lag1"`` (lag-1 autocorrelation) and ``"entropy"`` (Shannon entropy of
      the values)
    * a callable ``f(x, mask) -> (nrows,)`` over the rows of a 2-D block

    The smooth trend across the band is removed first. Level and spread
    statistics scale with each channel's gain, so they are divided by a positive
    trend (``v / trend - 1``); the others have it subtracted. Outliers of the
    residual are then found with one of these methods:

    ``"zscore"``
        More than sigma normal-scaled MADs from the median of all residuals.
    ``"iqrm"``
        IQRM (Morello et al. 2022): lagged differences between channels vote
        against outliers at sigma IQR-scaled deviations; high side only. Robust
        when many neighbouring channels are bad.

    Statistics that are undefined, such as the skewness of a constant channel,
    are flagged.

    References: V. Morello et al. 2022, MNRAS 511, 1393 (IQRM); R. B. D'Agostino
    et al. 1990, Am. Stat. 44, 316; C. M. Jarque & A. K. Bera 1980, Econ. Lett.
    6, 255. After jess ``channel_masks`` and the jess Gaussianity filters (J.
    Kania), GPTool bandshape flagging, filtool's skewness-kurtosis filter and
    iqrm_apollo (K. Rajwade).

    Args:
        data: A (nchans, nsamples) array.
        stat: A statistic or a sequence of them. A channel is flagged if any of
            them is an outlier.
        sigma: The cut on the residual.
        frame: The number of samples per block; None uses whole channels.
        method: "zscore" or "iqrm".
        detrend: How to find the trend: a :mod:`quagga.bandpass` method name
            ("median" is a 31-channel running median), a callable
            ``f(values) -> trend``, or None.
        side: "both", "high" or "low", for "zscore".
        radius: The largest lag in channels, for "iqrm"; None uses 10% of the
            channels.
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        The new flags, a (nchans, nsamples) mask.

    Raises:
        ValueError: If stat, method, detrend or side is unknown.
    """
    x, m = _prepare(data, mask)
    side = norm_side(side)
    nr, nc = x.shape
    names = [stat] if (isinstance(stat, str) or callable(stat)) else list(stat)
    if method not in ("zscore", "iqrm"):
        raise ValueError(f"method must be 'zscore' or 'iqrm'; got {method!r}")
    edges = _blocks(nc, frame)
    values = _per_block(
        x,
        m,
        edges,
        lambda xb, mb: tuple(_row_stat(n, xb, mb, nthreads) for n in names),
    )
    flags = np.zeros((len(edges) - 1, nr), dtype=bool)
    for name, v in zip(names, values, strict=True):
        bad = ~np.isfinite(v)
        if detrend is not None:
            filled = np.where(bad, np.nan, v)
            if callable(detrend):
                trend = np.stack(
                    [
                        np.asarray(detrend(row), dtype=np.float64)
                        for row in filled
                    ]
                )
            else:
                threads = (
                    {"nthreads": nthreads}
                    if detrend in ("median", "arpls")
                    else {}
                )
                trend = bandpass.fit(filled, detrend, **threads)
            if isinstance(name, str) and name in _RATIO_STATS:
                with np.errstate(divide="ignore", invalid="ignore"):
                    v = np.where(trend > 0, v / trend - 1.0, v - trend)
            else:
                v = v - trend
        if method == "zscore":
            c, s = _robust(v)
            flags |= _outliers(v - c, float(sigma) * s, side) | bad
        else:
            r = max(nr // 10, 1) if radius is None else int(radius)
            for b in range(v.shape[0]):
                flags[b] |= _iqrm(np.where(bad[b], np.nan, v[b]), r, sigma)
    return _new(_expand(flags, edges), m, x.shape)


# ------------------------------------------------------- time / frequency
def samples(
    data,
    sigma: float = 5.0,
    *,
    window: int | None = None,
    frame: int | None = None,
    side: str = "both",
    mask=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Flags outliers in each channel's time series.

    Noise levels of integer data are taken as at least half a count (scaled as
    a MAD), so that coarsely quantised data are not flagged wholesale.

    After the jess MAD/SAD time filters (``mad_time_cutter``, ``sad_time``).

    Args:
        data: A (nchans, nsamples) array.
        sigma: The cut, in normal-scaled MADs of the channel's residual.
        window: The length in samples of the running median used as the
            channel's baseline; None uses the channel's median.
        frame: Compute the median and MAD per block of this many samples.
        side: "both", "high" or "low".
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        The new flags, a (nchans, nsamples) mask.
    """
    x, m = _prepare(data, mask)
    side = norm_side(side)
    nc = x.shape[1]
    if window is not None:
        base = stats.running_median(
            x, norm_window(window), 1, mode="reflect", mask=m, nthreads=nthreads
        )
        r = x.astype(np.float32) - base
    else:
        r = x.astype(np.float32)
    rm = m
    if rm is not None or np.isnan(r).any():
        rm = np.isnan(r) if m is None else (m | np.isnan(r))
    edges = _blocks(nc, frame)
    scale, centre = _per_block(
        r,
        rm,
        edges,
        lambda xb, mb: stats.mad(
            xb,
            1,
            mask=mb,
            scale="normal",
            return_median=True,
            nthreads=nthreads,
        ),
    )
    scale = np.maximum(scale, _min_noise(data))
    out = np.empty(x.shape, dtype=bool)
    for b, (c0, c1) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        out[:, c0:c1] = _outliers(
            r[:, c0:c1] - centre[b, :, None].astype(np.float32),
            (float(sigma) * scale[b, :, None]).astype(np.float32),
            side,
        )
    if m is not None:
        np.greater(out, m, out=out)
    return out


def spectra(
    data,
    sigma: float = 3.0,
    *,
    chans_per_subband: int = 256,
    window: int | None = None,
    iterations: int = 2,
    side: str = "both",
    mask=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Flags outliers within each spectrum, per subband of channels.

    Each channel's median over time is removed, so the bandpass shape does not
    matter. Then, for every time sample and subband, samples far from the
    subband median are flagged. This finds narrowband RFI that is bright for
    part of the time.

    Noise levels of integer data are taken as at least half a count (scaled as
    a MAD), so that coarsely quantised data are not flagged wholesale.

    After jess ``mad_spectra`` / ``mad_spectra_flat`` (MAD filter of
    https://github.com/rohinijoshi06/mad-filter-gpu).

    Args:
        data: A (nchans, nsamples) array.
        sigma: The cut, in normal-scaled MADs from the subband median.
        chans_per_subband: The approximate number of channels per subband.
        window: Smooth the per-sample medians and MADs along time by a running
            median of this many samples first; None does not.
        iterations: How often to run. Each further iteration recomputes the
            channel medians without the samples flagged so far.
        side: "both", "high" or "low".
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        The new flags, a (nchans, nsamples) mask.
    """
    x, m = _prepare(data, mask)
    side = norm_side(side)
    nt = norm_threads(nthreads)
    nr, _ = x.shape
    limits = stats.subband_limits(nr, chans_per_subband)
    flags = np.zeros(x.shape, dtype=bool)
    for _ in range(max(int(iterations), 1)):
        cur = flags if m is None else (flags | m)
        cur = cur if cur.any() else None
        level = stats.median(x, 1, mask=cur, nthreads=nthreads)
        level = np.where(np.isfinite(level), level, 0.0).astype(np.float32)
        d = x.astype(np.float32) - level[:, None]
        if side == "low":
            d = -d
        mads, meds = _core.subband_mad(d, cur, limits, stats.MAD_TO_STD, nt)
        cut = float(sigma) * np.maximum(mads, _min_noise(data))
        if window is not None and norm_window(window) > 1:
            meds = stats.running_median(
                meds.astype(np.float32),
                int(window),
                1,
                mode="reflect",
                nthreads=nthreads,
            ).astype(np.float64)
            cut = stats.running_median(
                cut.astype(np.float32),
                int(window),
                1,
                mode="reflect",
                nthreads=nthreads,
            ).astype(np.float64)
        hit, _ = _core.flag_subbands(
            d,
            cur,
            limits,
            np.ascontiguousarray(meds),
            np.ascontiguousarray(cut),
            side == "both",
            nt,
        )
        flags |= hit
    return _new(flags, m, x.shape)


def broadband(
    data,
    sigma: float = 3.0,
    *,
    window: int | None = None,
    method: str = "mad",
    consecutive: int = 1,
    side: str = "both",
    mask=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Flags time samples whose zero-DM value is an outlier.

    The zero-DM value is the mean over unflagged channels, less each channel's
    mean over time. Whole time samples (columns) are flagged.

    After GPTool's time-domain filtering (A. Chowdhury) and filtool's zero-DM
    patch filter (Y. Men).

    Args:
        data: A (nchans, nsamples) array.
        sigma: The cut, in robust rms from the centre.
        window: Detrend the zero-DM series by a running median of this many
            samples first; None does not.
        method: How to find the centre and rms: "mad", or "histogram" for the
            mode and half-maximum width of the histogram, as GPTool.
        consecutive: With 2, flag a sample only if a neighbour also exceeds the
            cut (fewer false positives); with 1, always.
        side: "both", "high" or "low".
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        The new flags, a (nchans, nsamples) mask.

    Raises:
        ValueError: If method, consecutive or side is invalid.
    """
    x, m = _prepare(data, mask)
    side = norm_side(side)
    z = stats._zero_dm_series(x, m, nthreads)
    if window is not None:
        z = z - stats.running_median(
            z[None, :].astype(np.float32),
            norm_window(window),
            1,
            mode="constant",
            cval=np.nan,
            nthreads=nthreads,
        )[0].astype(np.float64)
    c, s = _robust(z, method)
    hit = _outliers(z - c, float(sigma) * s, side)
    if consecutive == 2:
        pair = hit[:-1] & hit[1:]
        hit = np.zeros_like(hit)
        hit[:-1] |= pair
        hit[1:] |= pair
    elif consecutive != 1:
        raise ValueError("consecutive must be 1 or 2")
    return _new(hit[None, :], m, x.shape)


def patches(data, *, mask=None, nthreads: int | None = None) -> np.ndarray:
    """Flags dropped packets and blanked spectra.

    These are time samples whose unflagged values are all equal across channels.
    One sample on each side is flagged too. After filtool ``Patch`` (Y. Men) and
    STRIPE.

    Args:
        data: A (nchans, nsamples) array.
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        The new flags, a (nchans, nsamples) mask.
    """
    x, m = _prepare(data, mask)
    cols = _core.flat_columns(x, m, norm_threads(nthreads))
    return _new(cols[None, :], m, x.shape)


# ------------------------------------------------------- spectral kurtosis
def spectral_kurtosis(
    data,
    m: int,
    sigma: float = 3.0,
    *,
    n: int = 1,
    d: float = 1.0,
    mask=None,
    return_values: bool = False,
    nthreads: int | None = None,
):
    """Flags blocks whose spectral kurtosis is not that of Gaussian noise.

    For each channel and block of m power samples (a short remainder joins the
    last block), with ``S1``, ``S2`` the sums of ``x`` and ``x²`` over the ``M``
    unflagged samples::

        SK = (M n d + 1) / (M - 1) * (M S2 / S1² - 1)

    Noise has ``E[SK] = 1`` and ``Var[SK] = 2 n d (n d + 1) M² / ((M - 1)(M n d
    + 2)(M n d + 3))``. Blocks outside ``1 ± sigma * std`` are flagged (a
    Gaussian approximation of the SK distribution), as are blocks where SK is
    undefined.

    Reference: G. M. Nita & D. E. Gary 2010, MNRAS 406, L60.

    Args:
        data: A (nchans, nsamples) array of power (not mean-subtracted).
        m: The number of samples per block.
        sigma: The cut, in standard deviations of SK.
        n: The number of raw spectra averaged into each sample.
        d: The shape factor: 1 for detected power from complex voltages.
        mask: Samples to ignore (True = bad), or None.
        return_values: Also return the spectral kurtosis.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        The new flags, a (nchans, nsamples) mask, or with return_values the
        tuple (flags, SK, M), where SK and M have shape (nblocks, nchans).
    """
    x, msk = _prepare(data, mask)
    edges = _blocks(x.shape[1], m)
    nd = float(n) * float(d)

    def fn(xb, mb):
        mo = stats.moments(xb, 1, mask=mb, nthreads=nthreads)
        return mo.n, mo.mean, mo.var

    cnt, mean, var = _per_block(x, msk, edges, fn)
    with np.errstate(all="ignore"):
        sk = (cnt * nd + 1) / (cnt - 1) * ((var + mean**2) / mean**2 - 1)
        sk = np.where((cnt >= 2) & (mean != 0), sk, np.nan)
        std = np.sqrt(
            2
            * nd
            * (nd + 1)
            * cnt**2
            / ((cnt - 1) * (cnt * nd + 2) * (cnt * nd + 3))
        )
        bad = ~(np.abs(sk - 1) <= float(sigma) * std)
    out = _new(_expand(bad, edges), msk, x.shape)
    return (out, sk, cnt) if return_values else out


# ------------------------------------------------------------ SumThreshold
def _thresholds(chi_1: float, windows: Sequence[int], rho: float) -> np.ndarray:
    return float(chi_1) / float(rho) ** np.log2(
        np.asarray(windows, dtype=np.float64)
    )


def _sumthreshold(
    r: np.ndarray,
    m: np.ndarray,
    chi_1: float,
    windows,
    rho: float,
    axes,
    absolute: bool,
    nt: int,
) -> np.ndarray:
    """Runs SumThreshold passes on a residual (NaN = invalid), from mask m."""
    for w, chi in zip(windows, _thresholds(chi_1, windows, rho), strict=True):
        w = norm_window(w)
        for ax in axes[:1] if w == 1 else axes:
            m, _ = _core.sumthreshold_pass(
                r, m, ax, w, float(chi), absolute, nt
            )
    return m


def _background(v, kind, smoothing, m, nthreads) -> np.ndarray:
    if kind is None:
        return np.zeros_like(v)
    if kind == "gaussian":
        sig = (15.0, 7.5) if smoothing is None else smoothing
        return stats.gaussian_filter(
            v, sig, mask=m, restore_masked=False, nthreads=nthreads
        )
    if kind == "median":
        sf, st = (
            (31, 31)
            if smoothing is None
            else (int(smoothing[0]), int(smoothing[1]))
        )
        b = stats.running_median(
            v, norm_window(st), 1, mode="reflect", mask=m, nthreads=nthreads
        )
        return stats.running_median(
            b, norm_window(sf), 0, mode="reflect", nthreads=nthreads
        )
    raise ValueError(
        f"background must be 'gaussian', 'median' or None; got {kind!r}"
    )


def sumthreshold(
    data,
    sigma: float = 6.0,
    *,
    windows: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    rho: float = 1.5,
    background: str | None = "gaussian",
    smoothing: tuple[float, float] | None = None,
    iterations: int = 3,
    axes: Sequence[int | str] = ("time", "freq"),
    side: str = "both",
    mask=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Runs SumThreshold on the residual after background removal.

    1. Estimate the background and subtract it.
    2. Measure the noise: the normal-scaled MAD of the unflagged residual (from
       an evenly strided subsample of at most ~2 million samples).
    3. For each window length ``M``, the threshold is ``sigma * noise /
       rho**log2(M)``. A window of ``M`` samples whose unflagged residuals
       average beyond it is flagged, along each axis. Each pass sees the flags
       of the previous ones.
    4. Repeat with the background re-estimated without the flags found so far.
       The thresholds start at twice sigma and fall to sigma on the last
       iteration (as AOFlagger / SEEK).

    Noise levels of integer data are taken as at least half a count (scaled as
    a MAD), so that coarsely quantised data are not flagged wholesale.

    The backgrounds are:

    ``"gaussian"``
        Gaussian smoothing that ignores flagged samples.
    ``"median"``
        Running medians along time, then frequency.
    ``None``
        The data are already a residual.

    References: A. R. Offringa et al. 2010, MNRAS 405, 155; J. Akeret et al.
    2017, Astron. Comput. 18, 35 (SEEK). Also covers the jess and dpflgr (D.
    Price) variants.

    Args:
        data: A (nchans, nsamples) array.
        sigma: The threshold for single samples, in units of the noise.
        windows: The window lengths.
        rho: How fast the threshold falls with window length.
        background: "gaussian", "median" or None.
        smoothing: The scale of the background along (frequency, time): the
            Gaussian sigmas (default (15, 7.5), as SEEK), or the running median
            lengths (default (31, 31)).
        iterations: The number of iterations.
        axes: The axes to slide windows along, in order (AOFlagger's by
            default).
        side: "both", "high" (positive excursions) or "low" (negative ones).
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        The new flags, a (nchans, nsamples) mask.

    Raises:
        ValueError: If background, axes, side or a window is invalid.
    """
    x, m0 = _prepare(data, mask)
    side = norm_side(side)
    nt = norm_threads(nthreads)
    ax = [norm_axis(a) for a in axes]
    if not ax:
        raise ValueError("axes must not be empty")
    v = x.astype(np.float32)
    base = np.isnan(v) if m0 is None else (m0 | np.isnan(v))
    flags = np.zeros(x.shape, dtype=bool)
    n = max(int(iterations), 1)
    for it in range(n):
        cur = base | flags
        r = v - _background(v, background, smoothing, cur, nthreads)
        r[cur] = np.nan
        if side == "low":
            r = -r
        _, noise = _robust(_subsample(r))
        if background is not None:  # else constant data would be flagged
            noise = max(noise, _min_noise(data))  # NaN stays NaN
        if not noise > 0:
            break
        factor = 2.0 ** ((n - 1 - it) / (n - 1)) if n > 1 else 1.0
        found = _sumthreshold(
            np.ascontiguousarray(r),
            cur.copy(),
            sigma * noise * factor,
            windows,
            rho,
            ax,
            side == "both",
            nt,
        )
        flags |= found & ~base
    return _new(flags, m0, x.shape)


def _ksigma(values, bins: int = 50) -> float:
    """Returns the noise level from a Gaussian fit to the density histogram.

    The least-squares fit is centred on the median (the k-sigma criterion of
    Zeng et al. 2021). The minimum over sigma is bracketed around the MAD
    estimate and refined by golden-section search.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    med = float(np.median(v))
    h, edges = np.histogram(v, bins=int(bins), density=True)
    xc = (edges[1:] + edges[:-1]) / 2

    def cost(log_s: float) -> float:
        sd = np.exp(log_s)
        g = np.exp(-((xc - med) ** 2) / (2 * sd**2)) / (np.sqrt(2 * np.pi) * sd)
        return float(np.sum((g - h) ** 2))

    s0 = float(np.median(np.abs(v - med)) * stats.MAD_TO_STD)
    if not s0 > 0:
        s0 = float(np.std(v)) or 1.0
    grid = np.log(s0) + np.linspace(-np.log(30.0), np.log(30.0), 121)
    k = int(np.argmin([cost(g) for g in grid]))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
    phi = (np.sqrt(5) - 1) / 2
    a, b = lo + (1 - phi) * (hi - lo), lo + phi * (hi - lo)
    fa, fb = cost(a), cost(b)
    for _ in range(80):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = lo + (1 - phi) * (hi - lo)
            fa = cost(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + phi * (hi - lo)
            fb = cost(b)
    return float(np.exp((lo + hi) / 2))


def arpls_st(
    data,
    *,
    lam: float = 1e5,
    line_sigma: float = 5.0,
    blob_sigma: float = 5.0,
    windows: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    rho: float = 1.5,
    mask=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Runs ArPLS-SumThreshold: finds band RFI, then blob RFI.

    1. The bandpass is the mean over time of each channel, and the baseline its
       arPLS fit (:func:`quagga.bandpass.arpls`).
    2. Band RFI: SumThreshold across channels on ``bandpass - baseline``. Those
       channels are flagged entirely and their bandpass is replaced by the
       baseline.
    3. Blob RFI: SumThreshold (time, then frequency) on ``data - bandpass`` over
       the other channels.

    Thresholds are one-sided (excess power) and fall as ``rho**log2(M)`` with
    window length ``M``. The first ones are multiples of the k-sigma noise level
    of each residual.

    Reference: Q. Zeng et al. 2021, MNRAS 500, 2969. After jess
    ``sum_threasthold_aprls`` (J. Kania).

    Args:
        data: A (nchans, nsamples) array.
        lam: The smoothness of the arPLS baseline.
        line_sigma: The first threshold for band RFI.
        blob_sigma: The first threshold for blob RFI.
        windows: The window lengths.
        rho: How fast the threshold falls with window length.
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        The new flags, a (nchans, nsamples) mask.
    """
    x, m = _prepare(data, mask)
    nt = norm_threads(nthreads)
    bp = stats.moments(x, 1, mask=m, nthreads=nthreads).mean
    ok = np.isfinite(bp)
    base = bandpass.arpls(
        np.where(ok, bp, 0.0), lam, mask=~ok, nthreads=nthreads
    )
    resid = bp - base
    col = np.ascontiguousarray(np.where(ok, resid, np.nan)[:, None])
    line = _sumthreshold(
        col,
        np.zeros(col.shape, bool),
        line_sigma * _ksigma(resid),
        windows,
        rho,
        [0],
        False,
        nt,
    )[:, 0]
    bp = np.where(line | ~ok, base, bp)
    out = np.zeros(x.shape, dtype=bool)
    keep = np.flatnonzero(~line)
    if keep.size:
        blob = x[keep].astype(np.float64) - bp[keep, None]
        mk = None if m is None else m[keep]
        if mk is not None:
            blob[mk] = np.nan
        chi = blob_sigma * _ksigma(blob)
        out[keep] = _sumthreshold(
            np.ascontiguousarray(blob),
            np.zeros(blob.shape, bool),
            chi,
            windows,
            rho,
            [1, 0],
            False,
            nt,
        )
    out[line] = True
    return _new(out, m, x.shape)
