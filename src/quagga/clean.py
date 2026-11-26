"""Cleaning: transforms that return a corrected dynamic spectrum.

Every function takes ``(nchans, nsamples)`` data and returns a new array in
the input dtype (integers rounded half-to-even and clipped) unless ``dtype``
says otherwise. ``mask`` (True = flagged; NaNs count as flagged) excludes
samples from the statistics a step estimates; unless stated otherwise,
flagged samples are returned unchanged. Use :func:`fill` to replace them.
"""

from __future__ import annotations

import numpy as np

from . import _core, stats
from ._validate import (
    as_dynspec,
    as_mask,
    as_writable_dynspec,
    norm_seed,
    norm_threads,
    norm_window,
    out_dtype,
)

__all__ = [
    "zero_dm",
    "detrend",
    "normalize",
    "rescale",
    "fill",
    "periodic",
    "fourier_mad",
    "to_dtype",
    "FILL_METHODS",
]

FILL_METHODS = ("constant", "mean", "median", "noise")


def _f32(v) -> np.ndarray | None:
    if v is None:
        return None
    return np.ascontiguousarray(
        np.asarray(v, dtype=np.float64).reshape(-1), dtype=np.float32
    )


def _affine(x, m, a, b, c, r, dtype, nthreads, keep_masked=True) -> np.ndarray:
    """out[i, j] = a[i] x + b[i] r[j] + c[i] (masked samples kept)."""
    return _core.affine(
        x,
        m,
        _f32(a),
        _f32(b),
        _f32(c),
        _f32(r),
        keep_masked,
        0.0,
        out_dtype(x, dtype).name,
        norm_threads(nthreads),
    )


def _finish(y: np.ndarray, x: np.ndarray, m, dtype, nthreads) -> np.ndarray:
    """float32 result -> output dtype, with masked samples restored from x."""
    if m is not None:
        y[m] = x[m]
    return to_dtype(y, out_dtype(x, dtype), nthreads=nthreads)


def _fill_nan(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    return np.where(ok, v, np.median(v[ok]) if ok.any() else 0.0)


# ------------------------------------------------------------------ zero-DM
def zero_dm(
    data,
    *,
    method: str = "mean",
    modes: int = 2,
    mask=None,
    dtype=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Remove the common-mode (zero-DM) signal shared by all channels.

    ``method``:

    ``"mean"`` (Eatough et al. 2009)
        Subtract each sample's mean over unflagged channels, ``z[j]``, and add
        back its average over time: ``x - (z[j] - mean(z))``. Channel levels
        are kept.
    ``"median"``
        The same with the median over channels (robust to narrowband RFI).
    ``"regress"`` (after GPTool, A. Chowdhury)
        Subtract each channel's least-squares response to the zero-DM series:
        ``x[i] - slope[i] (z - mean(z))``; channels that do not follow the
        common-mode signal are left alone.
    ``"fourier"`` (after jess ``zero_dm_fft``)
        Zero the lowest ``modes`` Fourier modes of every spectrum across
        channels and add back each channel's mean over time. Mode 0 alone is
        ordinary zero-DM; higher modes also remove broadband RFI that varies
        slowly across the band. The mask is not used.

    References: R. P. Eatough et al. 2009, MNRAS 395, 410.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    nr, _ = x.shape
    if method == "fourier":
        k = int(modes)
        if k != modes or k < 1:
            raise ValueError(f"modes must be a positive integer; got {modes}")
        bp = stats.moments(x, 1, nthreads=nthreads).mean
        spec = stats.rfft(x, 0, nthreads=nthreads)
        spec[:k] = 0
        y = stats.irfft(spec, nr, 0, nthreads=nthreads)
        y += bp.astype(np.float32)[:, None]
        return to_dtype(y, out_dtype(x, dtype), nthreads=nthreads)
    if method == "mean":
        z = stats.moments(x, 0, mask=m, nthreads=nthreads).mean
    elif method == "median":
        z = stats.median(x, 0, mask=m, nthreads=nthreads)
    elif method == "regress":
        z = stats.moments(x, 0, mask=m, nthreads=nthreads).mean
    else:
        raise ValueError(
            f"method must be 'mean', 'median', 'regress' or 'fourier'; got {method!r}"
        )
    z = _fill_nan(z)  # samples flagged in every channel
    zc = z - z.mean()
    if method == "regress":
        slope, _ = _core.regress_rows(
            x, m, np.ascontiguousarray(zc), norm_threads(nthreads)
        )
        return _affine(x, m, None, -slope, None, zc, dtype, nthreads)
    return _affine(x, m, None, np.full(nr, -1.0), None, zc, dtype, nthreads)


# ----------------------------------------------------------------- detrend
def detrend(
    data,
    window: int,
    *,
    method: str = "median",
    mask=None,
    dtype=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Remove slow variations along time, keeping each channel's level.

    ``method``:

    ``"median"``
        Subtract each channel's running median over ``window`` samples
        (reflected at the ends) and add back the channel's median.
    ``"zero_dm"`` (after filtool ``BaseLine``, Y. Men; STRIPE)
        Smooth the zero-DM series (mean over unflagged channels) with a
        running median of ``window`` samples (windows truncated at the ends),
        fit each channel to it by least squares and subtract the fitted
        variation: ``x[i] - slope[i] (s - mean(s))``. Cheaper, and follows
        baseline changes common to all channels with per-channel gains.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    w = norm_window(window)
    if method == "median":
        base = stats.running_median(x, w, 1, mode="reflect", mask=m, nthreads=nthreads)
        level = stats.median(x, 1, mask=m, nthreads=nthreads)
        y = x.astype(np.float32) - base
        y += _fill_nan(level).astype(np.float32)[:, None]
        y = np.where(np.isnan(base), x, y).astype(
            np.float32, copy=False
        )  # all-flagged windows
        return _finish(y, x, m, dtype, nthreads)
    if method == "zero_dm":
        z = _fill_nan(stats.moments(x, 0, mask=m, nthreads=nthreads).mean)
        s = stats.running_median(
            z[None, :].astype(np.float32),
            w,
            1,
            mode="constant",
            cval=np.nan,
            nthreads=nthreads,
        )[0].astype(np.float64)
        sc = s - s.mean()
        slope, _ = _core.regress_rows(
            x, m, np.ascontiguousarray(sc), norm_threads(nthreads)
        )
        return _affine(x, m, None, -slope, None, sc, dtype, nthreads)
    raise ValueError(f"method must be 'median' or 'zero_dm'; got {method!r}")


# --------------------------------------------------------------- normalize
def normalize(
    data, *, robust: bool = False, mask=None, nthreads: int | None = None
) -> np.ndarray:
    """Scale every channel to zero centre and unit spread (float32).

    The centre and spread are the mean and standard deviation of the
    unflagged samples, or with ``robust`` the median and normal-scaled MAD.
    Channels with zero spread are only centred. Every sample (flagged ones
    too) is transformed.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    if robust:
        spread, centre = stats.mad(
            x, 1, mask=m, scale="normal", return_median=True, nthreads=nthreads
        )
    else:
        mom = stats.moments(x, 1, mask=m, nthreads=nthreads)
        centre, spread = mom.mean, np.sqrt(mom.var)
    spread = np.where(spread > 0, spread, 1.0)
    centre = np.nan_to_num(centre)
    return _affine(
        x, None, 1.0 / spread, None, -centre / spread, None, np.float32, nthreads
    )


def rescale(
    data,
    mean: float = 64.0,
    std: float = 3.0,
    *,
    dtype=np.uint8,
    mask=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Linearly map the data so that its overall mean and standard deviation
    (over unflagged samples) become ``mean`` and ``std``, then convert to
    ``dtype`` (e.g. 8-bit output centred on 64 with an rms of 3)."""
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    mom = stats.moments(x, 1, mask=m, nthreads=nthreads)
    n = np.nan_to_num(mom.n)
    tot = n.sum()
    if tot == 0:
        gm, gs = 0.0, 1.0
    else:
        mu, var = np.nan_to_num(mom.mean), np.nan_to_num(mom.var)
        gm = float((n * mu).sum() / tot)
        gs = float(np.sqrt(max((n * (var + (mu - gm) ** 2)).sum() / tot, 0.0)))
    scl = std / gs if gs > 0 else 0.0
    nr = x.shape[0]
    return _affine(
        x,
        None,
        np.full(nr, scl),
        None,
        np.full(nr, mean - scl * gm),
        None,
        dtype,
        nthreads,
    )


# -------------------------------------------------------------------- fill
def fill(
    data,
    mask=None,
    method: str = "noise",
    *,
    value: float = 0.0,
    seed: int = 0,
    inplace: bool = False,
    nthreads: int | None = None,
) -> np.ndarray:
    """Replace flagged samples (``mask`` True, and NaNs in float data).

    ``method``:

    ``"constant"``
        ``value``.
    ``"mean"`` / ``"median"``
        The channel's mean / median over its unflagged samples.
    ``"noise"``
        Gaussian noise with the channel's unflagged mean and standard
        deviation. Random numbers are a pure function of ``(seed, channel,
        sample)``, so output is reproducible and independent of ``nthreads``.

    Fully flagged channels use the median of the other channels' statistics.
    Integer data is rounded half-to-even and clipped. ``mask`` may also be
    per channel ``(nchans,)`` or per sample ``(1, nsamples)``.

    With ``inplace=True`` ``data`` must be a C-contiguous, writable uint8,
    uint16 or float32 array and is modified directly; otherwise a copy is
    returned.
    """
    if method not in FILL_METHODS:
        raise ValueError(f"method must be one of {FILL_METHODS}; got {method!r}")
    if inplace:
        x = as_writable_dynspec(data)
    else:
        x = as_dynspec(data)
        x = x.copy() if np.shares_memory(x, np.asarray(data)) else x
    m = as_mask(mask, x.shape)
    _core.fill_masked(
        x, m, method, float(value), norm_seed(seed), norm_threads(nthreads)
    )
    return x


def to_dtype(
    data, dtype, *, nan_value: int = 0, nthreads: int | None = None
) -> np.ndarray:
    """Round half-to-even and clip to ``uint8``/``uint16`` (NaN becomes
    ``nan_value``); ``float32`` returns float32 (no copy if already float32)."""
    dtype = np.dtype(dtype)
    x = np.asarray(data)
    if dtype == np.float32:
        return np.ascontiguousarray(x, dtype=np.float32)
    x = np.ascontiguousarray(as_dynspec(x), dtype=np.float32)
    if dtype == np.uint8:
        return _core.to_uint8(x, int(nan_value), norm_threads(nthreads))
    if dtype == np.uint16:
        return _core.to_uint16(x, int(nan_value), norm_threads(nthreads))
    raise TypeError(f"dtype must be uint8, uint16 or float32; got {dtype}")


# ---------------------------------------------------------- Fourier domain
def periodic(
    data,
    threshold: float = 15.0,
    *,
    window: int = 65,
    width: int = 0,
    min_bin: int = 1,
    mask=None,
    dtype=None,
    return_bins: bool = False,
    nthreads: int | None = None,
):
    """Remove periodic broadband RFI (after RFIClean, Maan et al. 2021).

    1. Power spectrum of the zero-DM series (mean over unflagged channels).
    2. Normalise it by a running median over ``window`` Fourier bins (which
       follows red noise) and scale by ``ln 2``, so noise powers are about
       Exp(1): ``P(z > t) = exp(-t)``. Bins from ``min_bin`` upwards with
       ``z > threshold`` (default 15: ~1e-3 false bins per 4096-bin spectrum)
       are periodic RFI.
    3. Zero those bins (and ``width`` neighbours each side) in the Fourier
       transform of every channel and transform back.

    Flagged samples are used as they are by the per-channel transforms; fill
    them first if they hold large values. With ``return_bins`` also returns
    the excised bin indices (bin ``k`` is ``k / (nsamples * tsamp)`` Hz).

    Reference: Y. Maan, J. van Leeuwen & D. Vohl 2021, A&A 650, A80 (an
    independent implementation of the idea, not a port).
    """
    from .bandpass import median as running_median

    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    nc = x.shape[1]
    ts = _fill_nan(stats.moments(x, 0, mask=m, nthreads=nthreads).mean)
    p = np.abs(np.fft.rfft(ts - ts.mean())) ** 2
    base = running_median(p, norm_window(window, name="window"))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(base > 0, p / base * np.log(2.0), 0.0)
    hits = np.flatnonzero(z > threshold)
    bins = hits[hits >= max(int(min_bin), 1)]
    if width > 0 and bins.size:
        bins = np.unique(
            np.clip(
                (bins[:, None] + np.arange(-width, width + 1)).ravel(), 1, p.size - 1
            )
        )
    if bins.size == 0:
        out = to_dtype(x, out_dtype(x, dtype), nthreads=nthreads)
        out = out.copy() if np.shares_memory(out, x) else out
    else:
        spec = stats.rfft(x, 1, nthreads=nthreads)
        spec[:, bins] = 0
        out = to_dtype(
            stats.irfft(spec, nc, 1, nthreads=nthreads),
            out_dtype(x, dtype),
            nthreads=nthreads,
        )
    return (out, bins) if return_bins else out


def fourier_mad(
    data,
    sigma: float = 3.0,
    *,
    chans_per_subband: int = 256,
    window: int = 7,
    dtype=None,
    return_mask: bool = False,
    nthreads: int | None = None,
):
    """Remove periodic narrowband RFI with MAD outliers in Fourier space
    (after jess ``fft_mad``, J. Kania).

    1. ``|rfft|`` of every channel's time series; subtract each channel's
       median magnitude.
    2. In subbands of about ``chans_per_subband`` channels, the median and
       normal-scaled MAD across channels at every Fourier frequency, smoothed
       along frequency by a running median of ``window`` bins.
    3. Coefficients more than ``sigma`` MADs from the median are zeroed (the
       zero frequency never) and the inverse transform taken.

    With ``return_mask`` also returns the flagged coefficients, shape
    ``(nchans, nsamples // 2 + 1)``.
    """
    x = as_dynspec(data)
    nr, nc = x.shape
    nt = norm_threads(nthreads)
    spec = stats.rfft(x, 1, nthreads=nthreads)
    mag = np.abs(spec)
    diff = np.ascontiguousarray(
        mag - stats.median(mag, 1, nthreads=nthreads).astype(np.float32)[:, None]
    )
    limits = stats.subband_limits(nr, chans_per_subband)
    mads, meds = _core.subband_mad(diff, None, limits, stats.MAD_TO_STD, nt)
    cut = float(sigma) * mads
    w = norm_window(window)
    if w > 1:
        meds = stats.running_median(
            meds.astype(np.float32), w, 1, mode="mirror", nthreads=nthreads
        )
        cut = stats.running_median(
            cut.astype(np.float32), w, 1, mode="mirror", nthreads=nthreads
        )
    bad, _ = _core.flag_subbands(
        diff,
        None,
        limits,
        np.ascontiguousarray(meds, np.float64),
        np.ascontiguousarray(cut, np.float64),
        True,
        nt,
    )
    bad[:, 0] = False
    spec[bad] = 0
    out = to_dtype(
        stats.irfft(spec, nc, 1, nthreads=nthreads),
        out_dtype(x, dtype),
        nthreads=nthreads,
    )
    return (out, bad) if return_mask else out
