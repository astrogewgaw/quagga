"""SumThreshold flagging (Offringa et al. 2010) and its variants.

* :func:`sum_threshold` — the core algorithm on a residual (background
  already removed): for window lengths ``M = 1, 2, 4, ...`` with thresholds
  ``chi_M = chi_1 / rho**log2(M)``, flag every window whose unflagged samples
  average above ``chi_M``, along time and frequency.
* :func:`seek` — the SEEK / jess ``sum_threshold`` pipeline: standing-wave
  normalisation, masked Gaussian background, several sensitivity iterations,
  mask dilation.
* :func:`dpflgr` — the dpflgr ``rfi_flag`` pipeline: 2-D running-median
  bandpass, running-mean thresholding of ``|x / bandpass - 1|``, occupancy and
  edge flagging.
* :func:`sumthreshold_pass` — one pass along one axis (the C++ kernel).

References
----------
Offringa, A. R. et al. 2010, MNRAS 405, 155 (SumThreshold).
Akeret, J. et al. 2017, Astronomy and Computing 18, 35 (SEEK;
https://github.com/cosmo-ethz/seek). Kania, J. W., jess
(https://github.com/josephwkania/jess). Price, D. C., dpflgr
(https://github.com/telegraphic/dpflgr). dpflgr has no licence; it was read
for the algorithm only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import _core, masks, stats
from ._validate import as_dynspec, as_mask, norm_axis, norm_threads, norm_window

__all__ = ["thresholds", "sumthreshold_pass", "sum_threshold", "seek", "dpflgr"]

#: Default SEEK / jess Gaussian smoothing: kernel lengths and sigmas along
#: (time, frequency).
SEEK_SMOOTHING = {"size": (40, 20), "sigma": (7.5, 15.0)}


def _residual(data) -> np.ndarray:
    """float32/float64 C-contiguous 2-D array (other dtypes -> float32)."""
    x = np.asarray(data)
    if x.dtype != np.float64:
        x = as_dynspec(x)
        if x.dtype != np.float32:
            x = x.astype(np.float32)
    elif x.ndim != 2:
        raise ValueError(f"data must be 2-D (nsamples, nchans); got shape {x.shape}")
    return np.ascontiguousarray(x)


def thresholds(chi_1: float, windows: Sequence[int], rho: float = 1.5) -> np.ndarray:
    """Offringa's thresholds ``chi_1 / rho**log2(M)`` for window lengths ``M``."""
    w = np.asarray(windows, dtype=np.float64)
    return float(chi_1) / float(rho) ** np.log2(w)


def sumthreshold_pass(data, window: int, chi: float, axis: int = 0, *, mask=None,
                      absolute: bool = False, skip_last: bool = False,
                      nthreads: int | None = None) -> np.ndarray:
    """One SumThreshold pass of ``window`` samples along ``axis``.

    A window is flagged when the sum of its samples that are not flagged in
    ``mask`` (NaNs count as flagged) exceeds ``chi`` times their number
    (``|sum|`` with ``absolute``). Flags found during the pass do not feed
    back into it. Returns ``mask | new flags``.

    ``skip_last`` reproduces SEEK / jess, which never test the last window
    of each lane. Sums are accumulated in double in jess's order. For
    float64 input the result equals jess ``_sumthreshold`` exactly along
    frequency, and along time when ``nsamples <= max(512, 8 * window)``;
    longer time lanes are split into blocks of that many rows that each
    restart the running sum (so the pass parallelises), which can flip
    samples whose window sum is within rounding of the threshold.
    """
    x = _residual(data)
    m = as_mask(mask, x.shape)
    if m is None:
        m = np.zeros(x.shape, dtype=np.bool_)
    out, _ = _core.sumthreshold_pass(x, m, norm_axis(axis), norm_window(window), float(chi),
                                     bool(absolute), bool(skip_last), norm_threads(nthreads))
    return out


def sum_threshold(data, chi_1: float, *, windows: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
                  rho: float = 1.5, mask=None, absolute: bool = True,
                  axes: Sequence[int] = (0, 1), nthreads: int | None = None) -> np.ndarray:
    """SumThreshold on a residual (Offringa et al. 2010).

    ``data`` should already have its background removed (e.g. ``x -
    smooth(x)``). For each window length ``M`` (in order) with threshold
    ``chi_1 / rho**log2(M)``, run :func:`sumthreshold_pass` along each axis
    in ``axes`` (default time, then frequency, as AOFlagger), each pass
    seeing the flags of the previous ones. With ``absolute`` (default)
    negative excursions are flagged too.

    Returns the mask (True = flagged), including ``mask``.
    """
    x = _residual(data)
    m = as_mask(mask, x.shape)
    m = np.zeros(x.shape, dtype=np.bool_) if m is None else m.copy()
    nt = norm_threads(nthreads)
    for w, chi in zip(windows, thresholds(chi_1, windows, rho)):
        w = norm_window(w)
        for axis in (axes[:1] if w == 1 else axes):
            m, _ = _core.sumthreshold_pass(x, m, norm_axis(axis), w, float(chi), bool(absolute),
                                           False, nt)
    return m


def _seek_thresholds(chi_1: float, max_pixels: int) -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(1, max_pixels)
    return 2 ** (k - 1), chi_1 / 1.5 ** np.log2(k)


def seek(data, *, mask=None, eta: Sequence[float] = (0.5, 0.55, 0.62, 0.75, 1.0),
         chi_1: float = 35000.0, normalize_standing_waves: bool = True,
         dilation: tuple[int, int] | None = (3, 3), smoothing: dict | None = None,
         max_pixels: int = 8, nthreads: int | None = None) -> np.ndarray:
    """SEEK / jess SumThreshold pipeline (jess ``sum_threshold``).

    1. With ``normalize_standing_waves``, replace the data by ``|x -
       median_j x[i, j]|`` (the masked median over channels of each time
       sample, as jess).
    2. For each sensitivity ``eta``: smooth with a masked Gaussian (current
       mask; :func:`quagga.stats.gaussian_filter`, kernel lengths and sigmas
       from ``smoothing``, default :data:`SEEK_SMOOTHING`), take the
       residual, then for windows ``2**(k-1)``, ``k = 1 .. max_pixels-1``,
       threshold at ``chi_k / eta``: one-sided ``res >= chi`` for the first
       window, then a frequency pass and a time pass.
    3. Dilate the new flags twice with a ``dilation`` box (``None`` skips;
       jess's ``binary_dilation(..., iterations=2)``) and add the input mask.

    Returns the mask (True = flagged).

    Notes
    -----
    As in jess, the thresholds are ``chi_1 / 1.5**log2(k)`` for window
    ``2**(k-1)`` (not ``log2`` of the window length), and the last window of
    each lane is not tested. The smoothing and residual are computed in
    float32 (jess: float64), so flags can differ on samples within rounding
    of a threshold.
    """
    x = as_dynspec(data)
    m0 = as_mask(mask, x.shape)
    m0 = np.zeros(x.shape, dtype=np.bool_) if m0 is None else m0
    nt = norm_threads(nthreads)
    sm = dict(SEEK_SMOOTHING if smoothing is None else smoothing)

    v = x.astype(np.float32)
    if normalize_standing_waves:
        med = stats.median(v, axis=1, mask=m0, nthreads=nthreads).astype(np.float32)
        v = np.abs(v - med[:, None])
    windows, chis = _seek_thresholds(chi_1, max_pixels)

    st = m0.copy()
    for e in eta:
        smooth = stats.gaussian_filter(v, sm["sigma"], size=sm["size"], mask=st, nthreads=nthreads)
        res = np.ascontiguousarray(v - smooth)
        for w, chi in zip(windows, chis):
            chi = float(chi / e)
            if w == 1:
                st |= res >= chi
            else:
                st, _ = _core.sumthreshold_pass(res, st, 1, int(w), chi, False, True, nt)
                st, _ = _core.sumthreshold_pass(res, st, 0, int(w), chi, False, True, nt)

    if dilation is not None:
        new = st ^ m0
        size = (int(dilation[0]), int(dilation[1]))
        new = masks.dilate(masks.dilate(new, size, nthreads=nthreads), size, nthreads=nthreads)
        st = new | m0
    return st


def dpflgr(data, *, thr_f: float = 0.2, thr_t: float = 0.2, rho: float = 1.5,
           bp_window_f: int = 16, bp_window_t: int = 16, max_frac_f: float = 0.5,
           max_frac_t: float = 0.5, scales: Sequence[int] = (1, 2, 4, 8, 16, 32),
           flag_edges: bool = True, mask=None, nthreads: int | None = None) -> np.ndarray:
    """dpflgr ``rfi_flag``: bandpass-normalised SumThreshold-style flagging.

    1. Bandpass: running median along frequency (``bp_window_f``) then along
       time (``bp_window_t``), zero-padded at the edges (``scipy.signal
       .medfilt``); even windows are reduced by one. ``y = data / bandpass``.
    2. Flag ``|y - 1| >= min(thr_f, thr_t)`` and non-finite ``y``. Then for
       each scale ``M > 1`` (thresholds ``thr / rho**log2(M)``): take centred
       running means of ``y`` along frequency and along time (``M`` samples,
       odd-reduced, truncated at the edges) and flag where either deviates
       from 1 by at least its threshold. After each stage every flagged
       sample is set to ``1 + sqrt(thr_f * thr_t)`` at that stage's
       thresholds, so it adds at most the threshold to later means.
    3. Flag channels (time samples) whose flagged fraction exceeds
       ``max_frac_f`` (``max_frac_t``), and with ``flag_edges`` the
       ``bp_window_t`` samples and ``bp_window_f`` channels at each edge.
    4. Flag NaNs in ``data``.

    Returns the mask (True = flagged), including ``mask``.

    Notes
    -----
    Deviations from dpflgr (bugs there): the first stage sets flagged samples
    to ``1 + sqrt(thr_f * thr_t)`` (dpflgr omits the ``1 +``, so flagged
    samples drag the running means of their neighbours down); ``max_frac_t``
    is used for time samples (dpflgr passes ``max_frac_f`` twice); running
    means are truncated at the end of each axis (dpflgr's ``np.roll`` wraps
    the first samples' partial means around); flags from the first stage
    are kept even if a later stage would not re-flag them (dpflgr keeps them
    only through their replaced values).
    """
    x = as_dynspec(data)
    m0 = as_mask(mask, x.shape)
    nt = norm_threads(nthreads)
    v = x.astype(np.float32)

    def odd(w: int) -> int:
        w = norm_window(w)
        return w - 1 if w % 2 == 0 else w

    bp = stats.running_median(v, odd(bp_window_f), axis=1, mode="constant", cval=0.0,
                              nthreads=nthreads)
    bp = stats.running_median(bp, odd(bp_window_t), axis=0, mode="constant", cval=0.0,
                              nthreads=nthreads)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = v / bp

    # Non-finite ratios (zero bandpass, NaN data) are flagged with the first stage.
    m = (np.abs(y - 1) >= min(thr_f, thr_t)) | ~np.isfinite(y)
    if m0 is not None:
        m |= m0
    y[m] = 1 + np.sqrt(thr_f * thr_t)
    for scale in scales:
        if norm_window(scale) == 1:
            continue  # the first stage above
        tf, tt = thresholds(thr_f, [scale], rho)[0], thresholds(thr_t, [scale], rho)[0]
        s = odd(scale)
        if s == 1:
            mf = mt = y
        else:
            w = np.ones(s, dtype=np.float32)
            mf = _core.masked_correlate1d(y, None, 1, w, nt)
            mt = _core.masked_correlate1d(y, None, 0, w, nt)
        m |= (np.abs(mf - 1) >= tf) | (np.abs(mt - 1) >= tt)
        y[m] = 1 + np.sqrt(tf * tt)

    m = masks.flag_occupancy(m, max_frac_time=max_frac_t, max_frac_freq=max_frac_f)
    if flag_edges:
        m = masks.flag_edges(m, n_time=int(bp_window_t), n_freq=int(bp_window_f))
    m |= np.isnan(v)
    return m
