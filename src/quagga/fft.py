"""FFT-based filters (pocketfft, multithreaded over channels / rows).

* :func:`rfft` / :func:`irfft` — batched real FFTs along time or frequency.
* :func:`fft_mad` — jess ``fft_mad``: MAD outliers in the Fourier magnitudes
  of every channel's time series (periodic, narrowband RFI) are zeroed.
* :func:`zero_dm_fft` — jess ``zero_dm_fft``: remove the lowest Fourier
  modes of each spectrum (zero-DM that also removes slow trends across the
  band).
* :func:`periodic_excision` — periodic RFI excision after RFIClean: find
  strong Fourier spikes in the zero-DM time series and zero those frequencies
  in every channel.
* :func:`autocorrelate`, :func:`highpass_window` — jess helpers.

References
----------
Kania, J. W., jess (https://github.com/josephwkania/jess). Maan, Y., van
Leeuwen, J. & Vohl, D. 2021, A&A 650, A80 (RFIClean). pocketfft: M.
Reinecke (https://github.com/mreineck/pocketfft, BSD-3-Clause).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from . import _core, stats
from ._validate import as_mask, norm_axis, norm_threads, norm_window
from .fitters import get_fitter, median_filter_1d
from .mad import subband_limits

__all__ = [
    "rfft",
    "irfft",
    "FFTMadResult",
    "fft_mad",
    "zero_dm_fft",
    "Excised",
    "periodic_excision",
    "autocorrelate",
    "highpass_window",
    "next_fast_len",
]


def _fft_input(data) -> np.ndarray:
    x = np.asarray(data)
    if x.ndim != 2:
        raise ValueError(f"data must be 2-D (nsamples, nchans); got shape {x.shape}")
    if x.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        x = x.astype(np.float64 if np.issubdtype(x.dtype, np.floating) else np.float32)
    return np.ascontiguousarray(x)


def rfft(data, axis: int = 0, *, double: bool = False,
         nthreads: int | None = None) -> np.ndarray:
    """Real FFT of every channel (``axis=0``) or spectrum (``axis=1``), as
    ``numpy.fft.rfft``. Returns complex64, or complex128 with ``double``
    (default for float64 input)."""
    x = _fft_input(data)
    dbl = double or x.dtype == np.float64
    f = _core.rfft64 if dbl else _core.rfft32
    return f(x, norm_axis(axis), norm_threads(nthreads))


def irfft(spectrum, n: int, axis: int = 0, *, nthreads: int | None = None) -> np.ndarray:
    """Inverse of :func:`rfft` with ``n`` real outputs along ``axis``
    (``numpy.fft.irfft(spectrum, n, axis)``; extra coefficients are ignored,
    missing ones are taken as zero). float32 for complex64 input, float64
    for complex128."""
    f = np.asarray(spectrum)
    if f.ndim != 2:
        raise ValueError(f"spectrum must be 2-D; got shape {f.shape}")
    if f.dtype not in (np.complex64, np.complex128):
        f = f.astype(np.complex128)
    ax = norm_axis(axis)
    n = norm_window(n, name="n")
    need = n // 2 + 1
    if f.shape[ax] < need:
        pad = [(0, 0), (0, 0)]
        pad[ax] = (0, need - f.shape[ax])
        f = np.pad(f, pad)
    return _core.irfft(np.ascontiguousarray(f), n, ax, norm_threads(nthreads))


def next_fast_len(n: int) -> int:
    """Smallest ``2^a 3^b 5^c >= n`` (fast FFT length)."""
    n = int(n)
    if n <= 1:
        return 1
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            m = p35
            while m < n:
                m *= 2
            best = min(best, m)
            p35 *= 3
        p5 *= 5
    return best


def _to_dtype_like(y: np.ndarray, dtype, nthreads) -> np.ndarray:
    dt = np.dtype(dtype)
    if dt.kind == "u":
        from .replace import to_dtype

        return to_dtype(y.astype(np.float32, copy=False), dt, nthreads=nthreads)
    return y.astype(dt, copy=False)


def _median0(a: np.ndarray, nthreads) -> np.ndarray:
    """Median along axis 0 (float64 stays in float64)."""
    if a.dtype == np.float32:
        return stats.median(a, axis=0, nthreads=nthreads).astype(np.float64)
    return np.median(a, axis=0)


class FFTMadResult(NamedTuple):
    """``data``: cleaned dynamic spectrum; ``mask``: flagged Fourier
    coefficients, shape ``(nsamples // 2 + 1, nchans)``."""

    data: np.ndarray
    mask: np.ndarray


def fft_mad(data, chans_per_subband: int = 256, sigma: float = 3.0, *,
            time_median_size: int = 7, chans_per_fit: int = 50,
            fitter: str | Callable[..., np.ndarray] = "poly", bad_chans=None,
            return_same_dtype: bool = True, double: bool = False,
            nthreads: int | None = None) -> FFTMadResult:
    """Remove periodic narrowband RFI with MAD outliers in Fourier space
    (jess ``fft_mad``).

    1. ``|rfft|`` of every channel along time.
    2. In each subband of ``chans_per_subband`` channels, subtract a
       ``fitter`` fit (``chans_per_fit``) to the per-channel median magnitude,
       then compute the median and normal-scaled MAD of the residual across
       the subband for every Fourier frequency; these are smoothed along
       Fourier frequency with a ``time_median_size`` running median (mirror
       edges). Coefficients more than ``sigma`` MADs from the median are
       flagged.
    3. ``bad_chans`` (indices or a boolean mask) are flagged at every
       non-zero frequency (keeping their mean level). The zero frequency is
       never flagged.
    4. Flagged coefficients are zeroed and the inverse FFT taken.

    With ``return_same_dtype`` integer input is rounded and clipped back
    (jess ``to_dtype``); otherwise float32 (float64 with ``double``) is
    returned. ``double`` computes in float64 like jess (default: float32 FFT,
    which can flip coefficients within rounding of the threshold). jess
    returns ``nsamples - 1`` samples for odd lengths; quagga keeps
    ``nsamples``.
    """
    x = _fft_input(data)
    nt = norm_threads(nthreads)
    nr, nc = x.shape
    spec = rfft(x, 0, double=double, nthreads=nthreads)
    mag = np.abs(spec)
    real_t = mag.dtype
    mask = np.zeros(mag.shape, bool)
    limits = subband_limits(nc, chans_per_subband)
    fit_fn = get_fitter(fitter)
    for c0, c1 in zip(limits[:-1], limits[1:]):
        sub = mag[:, c0:c1]
        fit = fit_fn(_median0(sub, nthreads), chans_per_fit=int(chans_per_fit))
        diff = np.ascontiguousarray(sub - fit.astype(real_t))
        mads, meds = _core.subband_mad(diff, None, np.array([0, c1 - c0], np.int64),
                                       stats.MAD_TO_STD, nt)
        mads, meds = mads[:, 0], meds[:, 0]
        cut = sigma * mads
        if time_median_size > 1:
            meds = median_filter_1d(meds, time_median_size, mode="mirror")
            cut = median_filter_1d(cut, time_median_size, mode="mirror")
        mask[:, c0:c1] = np.abs(diff - meds[:, None].astype(real_t)) > cut[:, None]
    if bad_chans is not None:
        bad = np.asarray(bad_chans)
        if bad.dtype == np.bool_:
            if bad.shape != (nc,):
                raise ValueError(f"bad_chans mask must have shape ({nc},)")
            bad = np.flatnonzero(bad)
        mask[1:, bad] = True
    mask[0, :] = False
    spec[mask] = 0
    out = irfft(spec, nr, 0, nthreads=nthreads)
    if return_same_dtype:
        out = _to_dtype_like(out, x.dtype, nthreads)
    return FFTMadResult(out, mask)


def zero_dm_fft(data, bandpass=None, modes_to_zero: int = 2, *,
                return_same_dtype: bool = True, double: bool = False,
                nthreads: int | None = None) -> np.ndarray:
    """Zero the lowest ``modes_to_zero`` Fourier modes of every spectrum and
    add ``bandpass`` back (jess ``zero_dm_fft``).

    Mode 0 is the spectrum's mean (so one mode is ordinary zero-DM); higher
    modes remove slow variations across the band, e.g. zero-DM RFI covering
    only part of it. ``bandpass`` defaults to the mean over time. Output as
    :func:`fft_mad`.
    """
    x = _fft_input(data)
    if int(modes_to_zero) != modes_to_zero or modes_to_zero < 1:
        raise ValueError(f"modes_to_zero must be a positive integer; got {modes_to_zero}")
    nr, nc = x.shape
    if bandpass is None:
        bp = (stats.moments(x, axis=0, nthreads=nthreads).mean if x.dtype != np.float64
              else x.mean(axis=0))
    else:
        bp = np.asarray(bandpass, dtype=np.float64)
        if bp.shape != (nc,):
            raise ValueError(f"bandpass must have shape ({nc},)")
    spec = rfft(x, 1, double=double, nthreads=nthreads)
    spec[:, :int(modes_to_zero)] = 0
    out = irfft(spec, nc, 1, nthreads=nthreads)
    out += bp.astype(out.dtype)
    if return_same_dtype:
        out = _to_dtype_like(out, x.dtype, nthreads)
    return out


class Excised(NamedTuple):
    """``data``: cleaned dynamic spectrum; ``bins``: indices of the excised
    Fourier frequencies (cycles per block, i.e. ``bin / (nsamples * tsamp)``
    Hz); ``power``: normalised power of the zero-DM series per bin."""

    data: np.ndarray
    bins: np.ndarray
    power: np.ndarray


def periodic_excision(data, threshold: float = 15.0, *, baseline_window: int = 65,
                      width: int = 0, min_bin: int = 1, mask=None,
                      return_same_dtype: bool = True, double: bool = False,
                      nthreads: int | None = None) -> Excised:
    """Excise periodic broadband RFI (after RFIClean, Maan et al. 2021).

    1. Form the zero-DM time series (mean over channels of unflagged
       samples) and its power spectrum.
    2. Normalise the power by a running median over ``baseline_window``
       Fourier bins (which follows red noise) and scale by ``ln 2``, so noise
       powers are ~ Exp(1): ``P(z > t) = exp(-t)``. Bins from ``min_bin``
       upwards with ``z > threshold`` (default 15: ~1e-3 false bins per
       4096-bin spectrum) are periodic RFI.
    3. Zero those bins (and ``width`` neighbours each side) in the Fourier
       transform of every channel's time series and transform back.

    This is an independent implementation of the idea described in the
    paper, not a port of RFIClean. Output dtype as :func:`fft_mad`.
    """
    x = _fft_input(data)
    nr, nc = x.shape
    m = as_mask(mask, x.shape)
    if x.dtype == np.float64:
        xv = np.where(m, np.nan, x) if m is not None else x
        ts = np.nanmean(xv, axis=1)
    else:
        ts = stats.moments(x, axis=1, mask=m, nthreads=nthreads).mean
    ts = np.nan_to_num(ts - np.nanmean(ts))
    p = np.abs(np.fft.rfft(ts)) ** 2
    base = median_filter_1d(p, norm_window(baseline_window, name="baseline_window"),
                            mode="reflect")
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(base > 0, p / base * np.log(2.0), 0.0)
    hits = np.flatnonzero(z > threshold)
    hits = hits[hits >= max(int(min_bin), 1)]
    bins = hits
    if width > 0 and hits.size:
        bins = np.unique(np.clip((hits[:, None] + np.arange(-width, width + 1)).ravel(), 1,
                                 p.size - 1))
    if bins.size == 0:
        out = x.astype(np.float64 if double or x.dtype == np.float64 else np.float32)
        if return_same_dtype:
            out = x.copy()
        return Excised(out, bins, z)
    spec = rfft(x, 0, double=double, nthreads=nthreads)
    spec[bins, :] = 0
    out = irfft(spec, nr, 0, nthreads=nthreads)
    if return_same_dtype:
        out = _to_dtype_like(out, x.dtype, nthreads)
    return Excised(out, bins, z)


def autocorrelate(data, axis: int = 0, *, nthreads: int | None = None) -> np.ndarray:
    """Autocorrelation of every lane along ``axis`` for lags ``0 .. n - n//2
    - 1``, normalised by its maximum (jess ``autocorrelate``; mean removed
    first). Computed in float64 with a zero-padded FFT."""
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"data must be 2-D; got shape {x.shape}")
    ax = norm_axis(axis)
    n = x.shape[ax]
    d = np.ascontiguousarray(x - x.mean(axis=ax, keepdims=True))
    nfft = next_fast_len(2 * n - 1)
    pad = [(0, 0), (0, 0)]
    pad[ax] = (0, nfft - n)
    spec = rfft(np.pad(d, pad), ax, double=True, nthreads=nthreads)
    acf = irfft(np.abs(spec) ** 2 + 0j, nfft, ax, nthreads=nthreads)
    keep = n - n // 2
    acf = acf[:keep] if ax == 0 else acf[:, :keep]
    with np.errstate(divide="ignore", invalid="ignore"):
        return acf / np.max(acf, axis=ax, keepdims=True)


def highpass_window(window_length: int) -> np.ndarray:
    """Weights for a Fourier high-pass: the second half of an inverted
    Blackman window of length ``2 * window_length`` (jess)."""
    w = norm_window(window_length, name="window_length")
    return 1 - np.blackman(2 * w)[w:]
