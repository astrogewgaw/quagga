"""Gaussianity tests on blocks of each channel, and spectral kurtosis.

Radio noise is Gaussian; RFI usually is not. These routines compute
statistics over blocks of time samples in every channel and flag blocks whose
statistic is an outlier:

* :func:`dagostino` (D'Agostino K², via skew and kurtosis z-scores),
  :func:`jarque_bera` and :func:`kurtosis_and_skew` — jess ``*_generic``
  filters, built on :func:`skew_kurtosis` (blocked skew and kurtosis with
  optional winsorisation of the variance).
* :func:`central_limit_masker` — robust z-scores of any per-block statistic,
  per subband (jess).
* :func:`spectral_kurtosis` / :func:`spectral_kurtosis_mask` — the
  generalised spectral kurtosis estimator (Nita & Gary 2010).

Each mask has the shape of the data (True = flagged).

References
----------
D'Agostino, R. B. et al. 1990, The American Statistician 44, 316.
Jarque, C. M. & Bera, A. K. 1980, Economics Letters 6, 255.
Nita, G. M. & Gary, D. E. 2010, MNRAS 406, L60.
Kania, J. W., jess (https://github.com/josephwkania/jess).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from . import stats
from ._validate import as_dynspec, as_mask, norm_window
from .fitters import get_fitter, median_filter_1d
from .mad import subband_limits

__all__ = [
    "BlockStats",
    "block_limits",
    "skew_kurtosis",
    "skew_z",
    "kurtosis_z",
    "dagostino",
    "jarque_bera",
    "kurtosis_and_skew",
    "central_limit_masker",
    "spectral_kurtosis",
    "spectral_kurtosis_var",
    "spectral_kurtosis_mask",
]

_IQR_NORMAL = 1.3489795003921636
_RESOLUTION = np.finfo(np.float64).resolution

Detrend = tuple[str | Callable[..., np.ndarray], int] | None


class BlockStats(NamedTuple):
    """Per-block statistics: arrays of shape ``(nblocks, nchans)``. ``limits``
    are the block edges ``[0, ..., nsamples]``; ``n`` the valid samples."""

    skew: np.ndarray
    kurtosis: np.ndarray
    n: np.ndarray
    limits: np.ndarray


def block_limits(nsamples: int, samples_per_block: int) -> np.ndarray:
    """Edges of ``nsamples // samples_per_block`` near-equal blocks (one block
    if ``samples_per_block > nsamples``); jess ``balance_chans_per_subband``."""
    return subband_limits(nsamples, samples_per_block)


def _block_moments(x, m, limits, nthreads):
    out = []
    for b0, b1 in zip(limits[:-1], limits[1:]):
        mb = None if m is None else m[b0:b1]
        out.append(stats.moments(x[b0:b1], axis=0, mask=mb, nthreads=nthreads))
    n = np.stack([o.n for o in out]).astype(np.float64)
    mean = np.stack([o.mean for o in out])
    var = np.stack([o.var for o in out])
    skew = np.stack([o.skew for o in out])
    kurt = np.stack([o.kurt for o in out])
    return n, mean, var, skew, kurt


def _winsorize_var(var: np.ndarray, sigma: float, chans_per_fit: int) -> np.ndarray:
    """Clip each block's per-channel variance at ``fit + sigma * noise``
    (``fit`` = running median over channels, ``reflect`` edges; ``noise`` =
    normal-scaled IQR of ``var - fit``). jess ``winsorize``."""
    out = var.copy()
    for b in range(var.shape[0]):
        v = var[b]
        fit = median_filter_1d(v, chans_per_fit, mode="reflect")
        q25, q75 = np.percentile(v - fit, [25, 75])
        top = fit + sigma * (q75 - q25) / _IQR_NORMAL
        out[b] = np.where(v > top, top, v)
    return out


def skew_kurtosis(data, samples_per_block: int = 4096, *,
                  winsorize: tuple[float, int] | None = (5.0, 40), mask=None,
                  nthreads: int | None = None) -> BlockStats:
    """Skewness and excess kurtosis (biased estimators) of each channel over
    balanced blocks of about ``samples_per_block`` samples (jess
    ``calculate_skew_and_kurtosis``).

    With ``winsorize = (sigma, chans_per_fit)`` each block's per-channel
    variance is first clipped from above at a running-median fit across
    channels plus ``sigma`` normal-scaled IQRs, and skew/kurtosis are
    recomputed with the clipped variance (so channels with excess variance
    get larger, not smaller, statistics). Lanes with (numerically) zero
    variance get skew 0 and kurtosis -3, as jess. Flagged and NaN samples are
    ignored. Moments are accumulated in double.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    limits = block_limits(x.shape[0], samples_per_block)
    n, mean, var, skew, kurt = _block_moments(x, m, limits, nthreads)
    if winsorize is not None:
        sigma, cpf = winsorize
        varw = _winsorize_var(var, float(sigma), norm_window(cpf, name="chans_per_fit"))
        with np.errstate(all="ignore"):
            ratio = var / varw
            skew = skew * ratio**1.5
            kurt = (kurt + 3.0) * ratio**2 - 3.0
        var = varw
    with np.errstate(all="ignore"):
        zero = (var <= (_RESOLUTION * mean) ** 2) | np.isnan(skew)
    zero &= n > 0
    skew = np.where(zero, 0.0, skew)
    kurt = np.where(zero, -3.0, kurt)
    return BlockStats(skew, kurt, n, limits)


def skew_z(skew, n) -> np.ndarray:
    """D'Agostino's z-score of the (biased) sample skewness for ``n``
    samples, as ``scipy.stats.skewtest``. ``n < 8`` gives NaN."""
    b2 = np.asarray(skew, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    with np.errstate(all="ignore"):
        y = b2 * np.sqrt(((n + 1) * (n + 3)) / (6.0 * (n - 2)))
        beta2 = (3.0 * (n * n + 27 * n - 70) * (n + 1) * (n + 3)
                 / ((n - 2.0) * (n + 5) * (n + 7) * (n + 9)))
        w2 = -1 + np.sqrt(2 * (beta2 - 1))
        delta = 1 / np.sqrt(0.5 * np.log(w2))
        alpha = np.sqrt(2.0 / (w2 - 1))
        y = np.where(y == 0, 1, y)
        z = delta * np.log(y / alpha + np.sqrt((y / alpha) ** 2 + 1))
    return np.where(n < 8, np.nan, z)


def kurtosis_z(kurtosis, n) -> np.ndarray:
    """Anscombe & Glynn z-score of the (biased, excess) sample kurtosis for
    ``n`` samples, as ``scipy.stats.kurtosistest``. ``n < 5`` gives NaN."""
    b2 = np.asarray(kurtosis, dtype=np.float64) + 3.0
    n = np.asarray(n, dtype=np.float64)
    with np.errstate(all="ignore"):
        e = 3.0 * (n - 1) / (n + 1)
        varb2 = 24.0 * n * (n - 2) * (n - 3) / ((n + 1) * (n + 1.0) * (n + 3) * (n + 5))
        x = (b2 - e) / np.sqrt(varb2)
        sqrtbeta1 = (6.0 * (n * n - 5 * n + 2) / ((n + 7) * (n + 9))
                     * np.sqrt((6.0 * (n + 3) * (n + 5)) / (n * (n - 2) * (n - 3))))
        a = 6.0 + 8.0 / sqrtbeta1 * (2.0 / sqrtbeta1 + np.sqrt(1 + 4.0 / (sqrtbeta1**2)))
        term1 = 1 - 2 / (9.0 * a)
        denom = 1 + x * np.sqrt(2 / (a - 4.0))
        term2 = np.sign(denom) * np.where(denom == 0.0, np.nan,
                                          np.power((1 - 2.0 / a) / np.abs(denom), 1 / 3.0))
        z = (term1 - term2) / np.sqrt(2 / (9.0 * a))
    return np.where(n < 5, np.nan, z)


def _detrend(values: np.ndarray, detrend: Detrend) -> np.ndarray:
    """Subtract ``fitter(median over blocks, chans_per_fit)`` from every block."""
    if detrend is None:
        return values
    fitter, cpf = detrend
    return values - get_fitter(fitter)(np.median(values, axis=0), chans_per_fit=int(cpf))


def _flag_above(values: np.ndarray, sigma: float) -> np.ndarray:
    """``values - median > sigma * IQR / 1.349`` over all blocks and channels
    (NaN values are ignored and never flagged)."""
    v = values[np.isfinite(values)]
    if v.size == 0:
        return np.zeros(values.shape, bool)
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    with np.errstate(invalid="ignore"):
        return values - q50 > sigma * (q75 - q25) / _IQR_NORMAL


def _expand(block_mask: np.ndarray, limits: np.ndarray) -> np.ndarray:
    return np.repeat(block_mask, np.diff(limits), axis=0)


def dagostino(data, samples_per_block: int = 4096, sigma: float = 4.0, *,
              detrend: Detrend = ("median", 40),
              winsorize: tuple[float, int] | None = (5.0, 40), mask=None,
              nthreads: int | None = None) -> np.ndarray:
    """D'Agostino K² test on blocks of each channel (jess ``dagostino``).

    ``sqrt(z_skew² + z_kurt²)`` per block and channel (the square root makes
    the chi distribution closer to Gaussian), optionally detrended across
    channels by ``detrend = (fitter, chans_per_fit)`` applied to the median
    over blocks; blocks more than ``sigma`` normal-scaled IQRs above the
    median are flagged. See :func:`skew_kurtosis` for ``winsorize``.

    The z-scores use each block's number of valid samples (jess uses
    ``samples_per_block`` for every block; the same for unmasked data whose
    length is a multiple of it).
    """
    bs = skew_kurtosis(data, samples_per_block, winsorize=winsorize, mask=mask,
                       nthreads=nthreads)
    k2 = np.sqrt(skew_z(bs.skew, bs.n) ** 2 + kurtosis_z(bs.kurtosis, bs.n) ** 2)
    return _expand(_flag_above(_detrend(k2, detrend), sigma), bs.limits)


def jarque_bera(data, samples_per_block: int = 4096, sigma: float = 4.0, *,
                detrend: Detrend = ("median", 40),
                winsorize: tuple[float, int] | None = (5.0, 40), mask=None,
                nthreads: int | None = None) -> np.ndarray:
    """Jarque–Bera test on blocks of each channel (jess ``jarque_bera``):
    ``sqrt(n / 6 * (skew² + kurt² / 4))``, flagged as :func:`dagostino`."""
    bs = skew_kurtosis(data, samples_per_block, winsorize=winsorize, mask=mask,
                       nthreads=nthreads)
    jb = np.sqrt(bs.n / 6.0 * (bs.skew**2 + bs.kurtosis**2 / 4.0))
    return _expand(_flag_above(_detrend(jb, detrend), sigma), bs.limits)


def kurtosis_and_skew(data, samples_per_block: int = 4096, sigma: float = 4.0, *,
                      detrend: Detrend = ("median", 40),
                      winsorize: tuple[float, int] | None = (5.0, 40), mask=None,
                      nthreads: int | None = None) -> np.ndarray:
    """Flag blocks whose skew *or* kurtosis is more than ``sigma``
    normal-scaled IQRs above its median (jess ``kurtosis_and_skew``;
    flagging after the CHIME kurtosis RFI work).

    Unlike jess, which detrends the kurtosis with a fixed 19-channel median
    fitter, both statistics use ``detrend``.
    """
    bs = skew_kurtosis(data, samples_per_block, winsorize=winsorize, mask=mask,
                       nthreads=nthreads)
    m = (_flag_above(_detrend(bs.skew, detrend), sigma)
         | _flag_above(_detrend(bs.kurtosis, detrend), sigma))
    return _expand(m, bs.limits)


def central_limit_masker(test_values, window: int, sigma: float = 5.0,
                         chans_per_subband: int = 512, remove_lower: bool = True) -> np.ndarray:
    """Flag per-block statistics that are outliers within their subband
    (jess ``central_limit_masker``).

    ``test_values`` has shape ``(nblocks, nchans)``, one value per block of
    ``window`` samples. In each subband, values more than ``sigma``
    normal-scaled MADs from the subband median are flagged (only those above
    it unless ``remove_lower``). Returns a mask of shape ``(nblocks * window,
    nchans)``.
    """
    v = np.asarray(test_values, dtype=np.float64)
    if v.ndim != 2:
        raise ValueError(f"test_values must be 2-D (nblocks, nchans); got {v.shape}")
    w = norm_window(window)
    limits = subband_limits(v.shape[1], chans_per_subband)
    out = np.zeros(v.shape, bool)
    for c0, c1 in zip(limits[:-1], limits[1:]):
        sub = v[:, c0:c1]
        med = np.median(sub)
        scale = np.median(np.abs(sub - med)) * stats.MAD_TO_STD
        dev = sub - med
        out[:, c0:c1] = (np.abs(dev) if remove_lower else dev) > sigma * scale
    return np.repeat(out, w, axis=0)


def _sk_limits(nsamples: int, m: int) -> np.ndarray:
    edges = np.arange(0, nsamples, m, dtype=np.int64)
    return np.append(edges, nsamples)


def spectral_kurtosis(data, m: int, *, n: int = 1, d: float = 1.0, mask=None,
                      nthreads: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Generalised spectral kurtosis estimator (Nita & Gary 2010).

    For each channel and each block of ``m`` consecutive power samples (the
    last block may be shorter), with ``S1 = sum x`` and ``S2 = sum x²`` over
    the ``M`` valid samples::

        SK = (M n d + 1) / (M - 1) * (M S2 / S1² - 1)

    ``n`` is the number of raw spectra averaged into each sample and ``d``
    the shape factor (1 for detected power from complex voltages). For
    Gaussian noise ``E[SK] = 1``. Data must be power (not mean-subtracted).

    Returns ``(sk, nvalid)``, both of shape ``(nblocks, nchans)``; blocks with
    fewer than two valid samples (or zero power) give NaN.
    """
    x = as_dynspec(data)
    msk = as_mask(mask, x.shape)
    limits = _sk_limits(x.shape[0], norm_window(m, name="m"))
    cnt, mean, var, _, _ = _block_moments(x, msk, limits, nthreads)
    nd = float(n) * float(d)
    with np.errstate(all="ignore"):
        # M S2 / S1² = M * M (var + mean²) / (M mean)² = (var + mean²) / mean²
        ratio = (var + mean**2) / mean**2
        sk = (cnt * nd + 1) / (cnt - 1) * (ratio - 1)
    sk = np.where((cnt >= 2) & (mean != 0), sk, np.nan)
    return sk, cnt


def spectral_kurtosis_var(m, n: int = 1, d: float = 1.0) -> np.ndarray:
    """Variance of the SK estimator for ``m`` samples (Nita & Gary 2010):
    ``2 n d (n d + 1) m² / ((m - 1)(m n d + 2)(m n d + 3))``; about ``4 / m``
    for ``n d = 1``."""
    mm = np.asarray(m, dtype=np.float64)
    nd = float(n) * float(d)
    with np.errstate(all="ignore"):
        return 2 * nd * (nd + 1) * mm**2 / ((mm - 1) * (mm * nd + 2) * (mm * nd + 3))


def spectral_kurtosis_mask(data, m: int, sigma: float = 3.0, *, n: int = 1, d: float = 1.0,
                           mask=None, nthreads: int | None = None) -> np.ndarray:
    """Flag blocks of ``m`` samples whose spectral kurtosis is outside ``1 ±
    sigma * std(SK)`` (Gaussian approximation of the SK distribution, with
    the variance from :func:`spectral_kurtosis_var` for each block's valid
    count). Blocks with undefined SK are flagged. Returns a mask shaped like
    the data, including ``mask``."""
    x = as_dynspec(data)
    sk, cnt = spectral_kurtosis(x, m, n=n, d=d, mask=mask, nthreads=nthreads)
    std = np.sqrt(spectral_kurtosis_var(cnt, n, d))
    with np.errstate(invalid="ignore"):
        bad = ~(np.abs(sk - 1) <= sigma * std)
    limits = _sk_limits(x.shape[0], norm_window(m, name="m"))
    out = _expand(bad, limits)
    msk = as_mask(mask, x.shape)
    return out if msk is None else out | msk
