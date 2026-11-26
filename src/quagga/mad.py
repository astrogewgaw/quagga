"""Median / Savitzky–Golay absolute-deviation filters (jess).

Ports of jess's ``mad_spectra_flat``, ``mad_time``, ``mad_time_cutter``,
``sad_time`` and ``sad_spectra`` (J. Kania, https://github.com/josephwkania/jess;
MAD filter after https://github.com/rohinijoshi06/mad-filter-gpu). Several of
the upstream functions no longer run on current NumPy/SciPy or have indexing
bugs; quagga implements their documented intent and lists the deviations in
each docstring. Masks follow quagga's convention: True = flagged.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import _core, stats
from ._validate import as_dynspec, as_mask, norm_threads, norm_window
from .baseline import flatten
from .replace import to_dtype

__all__ = [
    "Cleaned",
    "subband_limits",
    "mad_spectra",
    "mad_spectra_flat",
    "mad_time",
    "mad_time_cutter",
    "sad_time",
    "sad_spectra",
    "TimeSeries",
    "iterative_mad",
]


class Cleaned(NamedTuple):
    """Cleaned data and the mask of samples that were flagged/replaced."""

    data: np.ndarray
    mask: np.ndarray

    @property
    def flagged_fraction(self) -> float:
        return float(self.mask.mean()) if self.mask.size else 0.0


def subband_limits(nchans: int, chans_per_subband: int) -> np.ndarray:
    """Subband edges ``[0, ..., nchans]``: ``nchans // chans_per_subband``
    subbands of near-equal size (the first ``nchans % nsub`` one channel wider);
    a single subband if ``chans_per_subband > nchans``. Same as jess
    ``balance_chans_per_subband``."""
    n = int(nchans)
    c = norm_window(chans_per_subband, name="chans_per_subband")
    nsub = max(n // c, 1)
    size, extra = divmod(n, nsub)
    widths = [size + 1] * extra + [size] * (nsub - extra)
    return np.concatenate([[0], np.cumsum(widths)]).astype(np.int64)


def _running_median_time(a: np.ndarray, k: int) -> np.ndarray:
    """Exact float64 running median along axis 0 of a small (nsamples, nsub)
    array, as ``scipy.ndimage.median_filter(size=k, mode="mirror")`` (which
    jess uses): for even ``k`` it takes the upper of the two middle values
    instead of their mean. float64 keeps the cuts identical to jess (the
    float32 kernel would round them and flip borderline flags)."""
    from numpy.lib.stride_tricks import sliding_window_view

    h = k // 2
    out = np.empty_like(a, dtype=np.float64)
    for s in range(a.shape[1]):
        col = np.pad(a[:, s].astype(np.float64), (h, k - 1 - h), mode="reflect")
        out[:, s] = np.partition(sliding_window_view(col, k), h, axis=1)[:, h]
    return out


def _result_dtype(x: np.ndarray, flat: np.ndarray, same: bool, nthreads):
    if same and x.dtype != np.float32:
        return to_dtype(flat, x.dtype, nthreads=nthreads)
    return flat


# ---------------------------------------------------------------- MAD spectra
def mad_spectra_flat(data, chans_per_subband: int = 256, sigma: float = 3.0, *,
                     flatten_to: float = 64, time_median_size: int = 0,
                     return_same_dtype: bool = True, no_time_detrend: bool = False, mask=None,
                     nthreads: int | None = None) -> Cleaned:
    """Flatten, then flag per-sample MAD outliers in channel subbands (jess
    ``mad_spectra_flat``).

    1. :func:`quagga.baseline.flatten` (median, kernel 7) to ``flatten_to``.
    2. For every sample and subband: median and normal-scaled MAD of the
       flattened values; flag ``|x - median| > sigma * MAD``. With
       ``time_median_size > 1`` the medians and cuts are first smoothed along
       time by a running median (mode ``mirror``).
    3. Re-flatten ignoring flagged samples (kernel 1); set flagged samples to
       ``flatten_to``; repeat the subband MAD flagging once more.
    4. Final flatten (``mix``: median in time, mean in frequency) ignoring all
       flags; flagged samples set to ``flatten_to``. With
       ``no_time_detrend`` the removed per-sample offsets are added back
       (minus their median).

    Returns the data (input dtype if ``return_same_dtype``, else float32) and
    the mask. Deviations: jess propagates NaNs (a sample containing NaN is
    never flagged); quagga ignores NaN and ``mask``-ed samples in the
    statistics. With ``no_time_detrend``, a time sample flagged in every
    channel has no offset to add back; jess then turns the whole output into
    NaN, quagga leaves that sample at ``flatten_to``.
    """
    x = as_dynspec(data)
    m0 = as_mask(mask, x.shape)
    nt = norm_threads(nthreads)
    if x.dtype.kind == "u":
        info = np.iinfo(x.dtype)
        if not info.min < flatten_to < info.max:
            raise ValueError(f"cannot flatten {x.dtype} (range [{info.min}, {info.max}]) "
                             f"to {flatten_to}")
    limits = subband_limits(x.shape[1], chans_per_subband)
    k = int(time_median_size)

    def flag(d, m):
        mad, med = _core.subband_mad(d, m, limits, stats.MAD_TO_STD, nt)
        cut = sigma * mad
        if k > 1:
            med = _running_median_time(med, k)
            cut = _running_median_time(cut, k)
        out, _ = _core.flag_subbands(d, m, limits, np.ascontiguousarray(med),
                                     np.ascontiguousarray(cut), True, nt)
        return out

    flat, ts0 = flatten(x, flatten_to, 7, method="median", mask=m0, nthreads=nthreads)
    m1 = flag(flat, m0)
    flat, ts1 = flatten(flat, flatten_to, 1, method="median", mask=m1, nthreads=nthreads)
    _core.affine_inplace(flat, m1, None, None, None, None, False, float(flatten_to), nt)
    m2 = flag(flat, None) | m1
    flat, ts2 = flatten(flat, flatten_to, 1, method="mix", mask=m2, nthreads=nthreads)
    _core.affine_inplace(flat, m2, None, None, None, None, False, float(flatten_to), nt)
    if no_time_detrend:
        # Add the removed per-sample offsets back to every sample (flagged too).
        ts = ts0.astype(np.float64) + ts1 + ts2
        # A fully flagged sample has no offset (NaN): leave it at flatten_to.
        ok = np.isfinite(ts)
        r = np.where(ok, ts - (np.median(ts[ok]) if ok.any() else 0.0), 0.0).astype(np.float32)
        _core.affine_inplace(flat, None, None, np.ones(x.shape[1], np.float32), None, r, False,
                             0.0, nt)
    return Cleaned(_result_dtype(x, flat, return_same_dtype, nthreads), m2)


# ------------------------------------------------------------------ MAD time
def mad_spectra(data, chans_per_subband: int = 256, sigma: float = 3.0, *,
                chans_per_fit: int = 50, fitter="poly", return_same_dtype: bool = True,
                mask=None, nthreads: int | None = None) -> Cleaned:
    """Per-sample MAD outliers around a fitted bandpass, replaced by a
    clean refit (jess ``mad_spectra``; keeps the bandpass shape, unlike
    :func:`mad_spectra_flat`).

    In each subband of ``chans_per_subband`` channels:

    1. Fit the per-channel median over time with ``fitter`` (a name or
       callable, see :mod:`quagga.fitters`; ``chans_per_fit``).
    2. For every time sample, flag ``|d - median(d)| > sigma * MAD(d)``
       (normal-scaled) with ``d = x - fit`` across the subband's channels.
    3. Refit the per-channel median of the unflagged samples and replace
       flagged samples by it (if that fit raises, the first fit is used).

    Samples flagged in ``mask`` (or NaN) are excluded from the statistics
    and replaced as well. Computed in float64. Returns the data (input dtype
    if ``return_same_dtype``, rounding and clipping integers; else float32)
    and the mask. Deviations: jess truncates the replacement values of
    integer input (quagga rounds) and modifies its input in place; for a
    channel flagged at every sample jess feeds the refit an undefined median
    (0), quagga the first fit's value there.
    """
    from .fitters import get_fitter

    x = as_dynspec(data)
    m0 = as_mask(mask, x.shape)
    nt = norm_threads(nthreads)
    fit_fn = get_fitter(fitter)
    nr, nc = x.shape
    out = x.astype(np.float64)
    flags = np.zeros(x.shape, bool)
    limits = subband_limits(nc, chans_per_subband)
    for c0, c1 in zip(limits[:-1], limits[1:]):
        sub = out[:, c0:c1]
        bad0 = ~np.isfinite(sub) if m0 is None else (m0[:, c0:c1] | ~np.isfinite(sub))
        med0 = _masked_median0(sub, bad0, None)
        fit = fit_fn(med0, chans_per_fit=int(chans_per_fit))
        diff = np.ascontiguousarray(sub - fit)
        mads, meds = _core.subband_mad(diff, bad0 if bad0.any() else None,
                                       np.array([0, c1 - c0], np.int64), stats.MAD_TO_STD, nt)
        cut, med = sigma * mads[:, 0], meds[:, 0]
        with np.errstate(invalid="ignore"):
            fl = (np.abs(diff - med[:, None]) > cut[:, None]) | bad0
        try:
            clean = fit_fn(_masked_median0(sub, fl, fit), chans_per_fit=int(chans_per_fit))
        except Exception:  # noqa: BLE001 - as jess: fall back to the first fit
            clean = fit
        out[:, c0:c1] = np.where(fl, clean, sub)
        flags[:, c0:c1] = fl
    if return_same_dtype and x.dtype.kind == "u":
        res = to_dtype(out.astype(np.float32), x.dtype, nthreads=nthreads)
    elif return_same_dtype:
        res = out.astype(x.dtype)
    else:
        res = out.astype(np.float32)
    return Cleaned(res, flags)


def _masked_median0(a: np.ndarray, bad: np.ndarray, fallback) -> np.ndarray:
    """Per-column median of the unflagged values; columns with none take
    ``fallback`` (or the plain median when ``fallback`` is None)."""
    if not bad.any():
        return np.median(a, axis=0)
    v = np.where(bad, np.nan, a)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(v, axis=0)
    fb = np.median(a, axis=0) if fallback is None else fallback
    return np.where(np.isnan(med), fb, med)


def _frames(n: int, frame: int):
    f = norm_window(frame, name="frame")
    return [(s, min(n, s + f)) for s in range(0, n, f)]


def mad_time(data, sigma: float = 6.0, frame: int = 128, *, mask=None,
             return_values: bool = False, nthreads: int | None = None):
    """Flag (frame, channel) cells whose robust spread is high (jess
    ``mad_time``).

    For every block of ``frame`` samples and every channel, the
    normal-scaled MAD over time. Cells whose MAD exceeds the median of all
    cells by more than ``sigma`` times their MAD are flagged; the flag
    covers the whole frame of that channel.

    Returns the mask (True = flagged; jess returns True = good), and with
    ``return_values`` also the per-frame MADs ``(nframes, nchans)``.
    Deviations: the trailing partial frame is evaluated (jess leaves it
    unflagged with zero values); jess no longer runs on NumPy >= 1.24.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    fr = _frames(x.shape[0], frame)
    vals = np.empty((len(fr), x.shape[1]))
    for k, (a, b) in enumerate(fr):
        vals[k] = stats.mad(x[a:b], 0, mask=None if m is None else m[a:b],
                            scale="normal", nthreads=nthreads)
    finite = vals[np.isfinite(vals)]
    if finite.size:
        med = np.median(finite)
        spread = np.median(np.abs(finite - med)) * stats.MAD_TO_STD
    else:
        med, spread = np.nan, np.nan
    bad = (vals - med) > sigma * spread
    sizes = [b - a for a, b in fr]
    out = np.repeat(bad, sizes, axis=0)
    return (out, vals) if return_values else out


def _clip_frames(x: np.ndarray, thr_fn, nthreads) -> Cleaned:
    """Clip x to <= threshold frame by frame; thr_fn(a, b) -> threshold array
    broadcastable to x[a:b]; returns float/same-dtype data and clip mask."""
    y = x.astype(np.float32, copy=True)
    clipped = np.zeros(x.shape, dtype=bool)
    for a, b, thr in thr_fn():
        blk = y[a:b]
        hit = blk > thr
        np.minimum(blk, thr, out=blk, where=hit)
        clipped[a:b] = hit
    if x.dtype != np.float32:
        y = to_dtype(y, x.dtype, nthreads=nthreads)
    return Cleaned(y, clipped)


def mad_time_cutter(data, frame: int = 256, sigma: float = 10.0, *,
                    nthreads: int | None = None) -> Cleaned:
    """Clip samples above ``median + sigma * MAD`` (normal-scaled) of their
    channel, in blocks of ``frame`` samples (jess ``mad_time_cutter``).

    Returns the clipped data (input dtype; integers rounded half-to-even) and
    the mask of clipped samples. Deviations: jess scales the MAD by
    1.4826**2 (its deprecated scipy helper already applied 1.4826) and skips
    the trailing partial frame; quagga uses 1.4826 once and clips every
    frame.
    """
    x = as_dynspec(data)

    def thresholds():
        for a, b in _frames(x.shape[0], frame):
            mad, med = stats.mad(x[a:b], 0, scale="normal", return_median=True,
                                 nthreads=nthreads)
            yield a, b, (med + sigma * mad).astype(np.float32)[None, :]

    return _clip_frames(x, thresholds, nthreads)


# ------------------------------------------------------------------ SAD
def sad_time(data, frame: int = 128, window: int = 65, sigma: float = 3.0, *,
             polyorder: int = 2, nthreads: int | None = None) -> Cleaned:
    """Savitzky–Golay absolute-deviation clipping along time (jess
    ``sad_time``).

    In blocks of ``frame`` samples, each channel is smoothed with a
    Savitzky–Golay filter (``window``, ``polyorder``, scipy ``interp``
    edges); samples above ``smooth + sigma * MAD(residual)`` (normal-scaled)
    are clipped to that level. Blocks shorter than ``window`` are left
    unchanged. Returns the data (input dtype) and the clip mask.

    Deviations: jess iterates frames over the channel count instead of the
    sample count, scales the MAD by 1.4826**2, and its ``clip=False`` branch
    has no effect; quagga follows the documented behaviour.
    """
    x = as_dynspec(data)
    w = norm_window(window)

    def thresholds():
        for a, b in _frames(x.shape[0], frame):
            if b - a < w:
                continue
            sg = stats.savgol_filter(x[a:b], w, polyorder, 0, mode="interp", nthreads=nthreads)
            resid = x[a:b].astype(np.float32) - sg
            cut = sigma * stats.mad(resid, 0, scale="normal", nthreads=nthreads)
            yield a, b, sg + cut.astype(np.float32)[None, :]

    return _clip_frames(x, thresholds, nthreads)


def sad_spectra(data, frame: int = 128, window: int = 65, sigma: float = 3.0, *,
                polyorder: int = 2, nthreads: int | None = None) -> Cleaned:
    """Savitzky–Golay absolute-deviation clipping along frequency (jess
    ``sad_spectra``).

    In blocks of ``frame`` channels, each spectrum is smoothed with a
    Savitzky–Golay filter (``window``, ``polyorder``, ``interp`` edges);
    samples above ``smooth + sigma * MAD(residual)`` of that spectrum block
    are clipped. Blocks narrower than ``window`` are left unchanged.

    Deviations: jess smooths twice (the full band, then each block of the
    smoothed band) and its broadcasting fails for more than one sample;
    quagga smooths each block once.
    """
    x = as_dynspec(data)
    w = norm_window(window)
    y = x.astype(np.float32, copy=True)
    clipped = np.zeros(x.shape, dtype=bool)
    for a, b in _frames(x.shape[1], frame):
        if b - a < w:
            continue
        blk = np.ascontiguousarray(x[:, a:b])
        sg = stats.savgol_filter(blk, w, polyorder, 1, mode="interp", nthreads=nthreads)
        resid = np.ascontiguousarray(blk.astype(np.float32) - sg)
        cut = sigma * stats.mad(resid, 1, scale="normal", nthreads=nthreads)
        thr = sg + cut.astype(np.float32)[:, None]
        sub = y[:, a:b]
        hit = sub > thr
        np.minimum(sub, thr, out=sub, where=hit)
        clipped[:, a:b] = hit
    if x.dtype != np.float32:
        y = to_dtype(y, x.dtype, nthreads=nthreads)
    return Cleaned(y, clipped)


class TimeSeries(NamedTuple):
    """A cleaned, frequency-collapsed time series and the summed flagged
    fractions of the cleaning stages (jess reports their sum)."""

    series: np.ndarray
    flagged_fraction: float


def _decimate_channels(x: np.ndarray, factor: int, nthreads) -> np.ndarray:
    """jess ``decimate(freq_factor=factor, backend=partial(mean, pad="reflect"))``:
    subtract each channel's median over time, average ``factor`` adjacent
    channels (padding the band to a multiple of ``factor`` by reflection split
    between both ends), subtract each new channel's median again."""
    x = x - stats.median(x, axis=0, nthreads=nthreads)
    nc = x.shape[1]
    pad = -nc % factor
    if pad:
        x = np.pad(x, [(0, 0), ((pad + 1) // 2, pad // 2)], mode="reflect")
    y = stats.decimate(np.ascontiguousarray(x, dtype=np.float32), factor, axis=1, op="mean",
                       nthreads=nthreads)
    return y - stats.median(y, axis=0, nthreads=nthreads)


def iterative_mad(data, factor: int, sigma: float = 4.0, *, time_median_size: int = 64,
                  chans_per_subband: int = 256, flatten_to: float = 64,
                  filter_weight_args: dict | None = None, nthreads: int | None = None
                  ) -> TimeSeries:
    """Clean a block in stages and collapse it to a time series (jess
    ``iterative_mad``).

    1. Drop channels that :func:`quagga.channels.filter_weights` (with
       ``filter_weight_args``) gives zero weight; ``filter_weight_args=False``
       keeps every channel. (jess always applies it.)
    2. :func:`mad_spectra_flat` (``sigma``, ``time_median_size``, no time
       detrend), then :func:`quagga.fft.fft_mad` (``sigma``,
       ``time_median_size // 2``).
    3. While more than ``factor**2`` channels remain: subtract each
       channel's median, average ``factor`` adjacent channels
       (reflect-padding the band), subtract the medians again, divide
       ``chans_per_subband`` by ``factor``, and run :func:`mad_spectra_flat`
       again.
    4. Return the mean over the remaining channels.
    """
    from .channels import filter_weights
    from .fft import fft_mad

    f = norm_window(factor, name="factor")
    if f < 2:
        raise ValueError("factor must be >= 2")
    x = as_dynspec(data)
    if filter_weight_args is not False:
        good = filter_weights(x, smooth_sigma=0, nthreads=nthreads, **(filter_weight_args or {}))
        x = np.ascontiguousarray(x[:, np.asarray(good, dtype=bool)])
    first = mad_spectra_flat(x, sigma=sigma, time_median_size=time_median_size,
                             return_same_dtype=False, no_time_detrend=True, nthreads=nthreads)
    total = first.flagged_fraction
    fm = fft_mad(first.data, sigma=sigma, time_median_size=time_median_size // 2,
                 return_same_dtype=False, nthreads=nthreads)
    total += 2 * float(fm.mask.mean()) if fm.mask.size else 0.0
    y = fm.data
    cps = float(chans_per_subband)
    while y.shape[1] > f * f:
        y = _decimate_channels(y, f, nthreads)
        cps = float(np.around(cps / f))
        step = mad_spectra_flat(y, max(int(cps), 1), sigma, flatten_to=flatten_to,
                                time_median_size=time_median_size, return_same_dtype=False,
                                no_time_detrend=True, nthreads=nthreads)
        total += step.flagged_fraction
        y = step.data
    return TimeSeries(y.astype(np.float64).mean(axis=1), total)
