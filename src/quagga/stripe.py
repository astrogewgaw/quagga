"""The STRIPE / filtool time-domain RFI pipeline.

STRIPE (Wani et al. 2026, https://github.com/RaghavWani/STRIPE) is the
SPOTLIGHT real-time cleaner; it is adapted from ``filtool`` in PulsarX
(Y. Men, https://github.com/ypmen/PulsarX; RFI stages in ypmen/XLibs). The
stages, in pipeline order:

1. :func:`patch_filter` — replace bad time samples (zero-variance spectra, or
   zero-DM outliers).
2. :func:`skf` — flag channels whose skewness, kurtosis or lag-1
   autocorrelation is an IQR outlier; normalise the others; fill the flagged
   ones with noise.
3. :func:`equalize` — per-channel zero mean, unit variance (a no-op after
   :func:`skf`; filtool skips it, STRIPE recomputes it).
4. :func:`baseline_filter` — regress every channel on the running median of
   the zero-DM series and subtract.
5. :func:`rescale` — global mean/std to a target, back to the output dtype.

:func:`stripe` runs them block by block. quagga's implementation is written
from the algorithm descriptions, not from the upstream code (PulsarX is
GPL-3.0; XLibs is unlicensed). Random fills use a counter-based RNG, so
results are reproducible and independent of thread count (upstream seeds
from the clock).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import _core, stats
from ._validate import as_dynspec, as_mask, norm_threads

__all__ = [
    "patch_filter",
    "skf",
    "equalize",
    "baseline_filter",
    "rescale",
    "stripe",
    "iqr_bounds",
    "Patched",
    "SKFResult",
    "StripeResult",
]

_SEED_MASK = 0xFFFFFFFFFFFFFFFF


def _work_copy(data, mask, inplace: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """float32 working array (the caller's array if inplace)."""
    if inplace:
        if not (isinstance(data, np.ndarray) and data.dtype == np.float32 and data.ndim == 2
                and data.flags.c_contiguous and data.flags.writeable):
            raise ValueError("inplace=True needs a writable C-contiguous float32 2-D array")
        x = data
    else:
        # Multithreaded conversion/copy to a new float32 array.
        x = _core.affine(as_dynspec(data), None, None, None, None, None, False, 0.0, "float32",
                         0)
    return x, as_mask(mask, x.shape)


def iqr_bounds(values, k: float) -> tuple[float, float]:
    """``(Q1 - k*IQR, Q3 + k*IQR)`` with filtool's quartiles: the order
    statistics ``sorted[n // 4]`` and ``sorted[n - 1 - n // 4]``. NaNs sort
    last (as +inf)."""
    v = np.asarray(values, dtype=np.float64).ravel()
    n = v.size
    if n == 0:
        return (np.nan, np.nan)
    v = np.where(np.isnan(v), np.inf, v)
    lo, hi = n // 4, n - 1 - n // 4
    part = np.partition(v, (lo, hi))
    q1, q3 = part[lo], part[hi]
    r = q3 - q1
    return (q1 - k * r, q3 + k * r)


def _row_series(x, mask, nthreads):
    return stats.moments(x, 1, mask=mask, nthreads=nthreads).mean


def _running_median_1d(s: np.ndarray, window: int, nthreads) -> np.ndarray:
    """Running median with windows truncated at the ends (filtool/STRIPE)."""
    col = np.ascontiguousarray(s, dtype=np.float32)[:, None]
    return stats.running_median(col, window, 0, mode="constant", cval=np.nan,
                                nthreads=nthreads)[:, 0].astype(np.float64)


# ----------------------------------------------------------------- patch filter
class Patched(NamedTuple):
    """float32 data with bad samples replaced, and the per-sample flags."""

    data: np.ndarray
    flags: np.ndarray


def patch_filter(data, *, method: str = "flat", threshold: float = 10.0,
                 width: float | None = None, tsamp: float | None = None,
                 fill: str | None = "noise", mask=None, seed: int = 0, inplace: bool = False,
                 nthreads: int | None = None) -> Patched:
    """Find and replace bad time samples (filtool ``Patch``).

    ``method="flat"`` (``Patch::filter``, STRIPE): samples whose valid values
    are all equal (zero variance across channels — dropped packets, blanked
    spectra), plus one neighbour on each side.

    ``method="zero_dm"`` (``Patch::filter2``): samples whose zero-DM value
    deviates from its running median (``width`` seconds, ``tsamp`` sampling)
    outside ``iqr_bounds(deviation, threshold)``. filtool takes the quartiles
    of the *squared* deviation; quagga uses the deviation itself.

    ``fill``: ``"noise"`` (Gaussian with each channel's mean/std over the
    unflagged samples), ``"mean"``, or ``None`` (flag only). The data is
    returned as float32 (a copy unless ``inplace``).
    """
    x, m = _work_copy(data, mask, inplace)
    nt = norm_threads(nthreads)
    if method == "flat":
        flags = _core.patch_detect(x, m, nt)
    elif method == "zero_dm":
        if width is None or tsamp is None:
            raise ValueError("method='zero_dm' needs width and tsamp")
        z = _row_series(x, m, nthreads)
        w = max(int(width / tsamp), 1)
        dev = z - _running_median_1d(z, w, nthreads)
        lo, hi = iqr_bounds(dev, threshold)
        flags = ~((dev >= lo) & (dev <= hi))
    else:
        raise ValueError(f"method must be 'flat' or 'zero_dm'; got {method!r}")
    flags = np.ascontiguousarray(flags, dtype=bool)
    if fill is not None:
        if fill not in ("noise", "mean"):
            raise ValueError(f"fill must be 'noise', 'mean' or None; got {fill!r}")
        _core.fill_rows(x, flags, m, fill, 0.0, seed & _SEED_MASK, nt)
    return Patched(x, flags)


# -------------------------------------------------------------------------- SKF
class SKFResult(NamedTuple):
    """Normalised float32 data, the channel flags, and the per-channel
    statistics used (mean, std, skew, kurt, lag1)."""

    data: np.ndarray
    chan_mask: np.ndarray
    stats: stats.Moments


def skf(data, threshold: float = 4.0, *, fill: str = "noise", mask=None, seed: int = 0,
        inplace: bool = False, nthreads: int | None = None) -> SKFResult:
    """Skewness–kurtosis filter (filtool ``PreprocessLite``, STRIPE SKF).

    Per channel, over time: skewness, excess kurtosis and lag-1
    autocorrelation. A channel is kept if all three lie within
    :func:`iqr_bounds` (``threshold`` × IQR beyond the quartiles across
    channels); ``threshold < 0`` keeps every channel. Zero-variance channels
    are always flagged. Kept channels are normalised to zero mean and unit
    variance; flagged ones are replaced by N(0, 1) noise (``fill="noise"``,
    filtool "rand") or 0 (``"mean"``).

    Deviation from upstream: the lag-1 autocorrelation is the centred
    estimator of :func:`quagga.stats.moments`; filtool/STRIPE use
    ``(sum x_i x_{i-1} / (n - 1) - mean**2) / var``, which carries a
    channel-dependent bias of order ``mean / (std * n)``.
    """
    if fill not in ("noise", "mean"):
        raise ValueError(f"fill must be 'noise' or 'mean'; got {fill!r}")
    x = as_dynspec(data) if not inplace else data
    m = as_mask(mask, np.shape(x))
    nt = norm_threads(nthreads)
    mom = stats.moments(x, 0, mask=m, nthreads=nthreads)
    assert mom.lag1 is not None  # axis 0
    nc = mom.mean.shape[0]
    bad = ~(mom.var > 0)
    if threshold >= 0:
        for v in (mom.skew, mom.kurt, mom.lag1):
            lo, hi = iqr_bounds(v, threshold)
            bad |= ~((v >= lo) & (v <= hi))
    bad = np.ascontiguousarray(bad, dtype=bool)

    std = np.sqrt(np.where(bad, 1.0, mom.var))
    mean = np.where(bad, 0.0, mom.mean)
    a = (1.0 / std).astype(np.float32)
    c = (-mean / std).astype(np.float32)
    if inplace:
        out, _ = _work_copy(data, None, True)
        _core.affine_inplace(out, None, a, None, c, None, False, 0.0, nt)
    else:
        out = _core.affine(x, None, a, None, c, None, False, 0.0, "float32", nt)
    _core.fill_channels(out, bad, np.zeros(nc), np.ones(nc) if fill == "noise" else None,
                        seed & _SEED_MASK, nt)
    return SKFResult(out, bad, mom)


# --------------------------------------------------------------------- equalize
def equalize(data, *, mask=None, inplace: bool = False,
             nthreads: int | None = None) -> np.ndarray:
    """Per-channel ``(x - mean) / std`` over unflagged samples (filtool
    ``Equalize``); zero-variance channels are only centred. float32 result."""
    x = as_dynspec(data) if not inplace else data
    m = as_mask(mask, np.shape(x))
    nt = norm_threads(nthreads)
    mom = stats.moments(x, 0, mask=m, nthreads=nthreads)
    std = np.sqrt(mom.var)
    std = np.where(~(std > 0), 1.0, std)
    mean = np.nan_to_num(mom.mean)
    a = (1.0 / std).astype(np.float32)
    c = (-mean / std).astype(np.float32)
    if inplace:
        out, _ = _work_copy(data, None, True)
        _core.affine_inplace(out, None, a, None, c, None, False, 0.0, nt)
        return out
    return _core.affine(x, None, a, None, c, None, False, 0.0, "float32", nt)


# --------------------------------------------------------------------- baseline
def baseline_filter(data, width: float, tsamp: float, *, normalize: bool = False, mask=None,
                    inplace: bool = False, nthreads: int | None = None) -> np.ndarray:
    """Remove slow baseline variations (filtool ``BaseLine``, STRIPE baseline
    filter).

    The zero-DM series ``z`` (mean over channels of each sample) is smoothed
    by a running median over ``int(width / tsamp)`` samples, with windows
    truncated at the ends. Each channel is fitted by least squares as
    ``x[:, j] ~ slope[j] * s + intercept[j]`` and the fit is subtracted.
    Nothing is done if the window is shorter than 3 samples (filtool; STRIPE
    has no such guard). With ``normalize=True`` (filtool ``filter2``) each
    sample is then divided by the running median of its mean power across
    channels.

    Returns float32 (the caller's array if ``inplace``).
    """
    x, m = _work_copy(data, mask, inplace)
    nt = norm_threads(nthreads)
    w = int(width / tsamp)
    if w < 3:
        return x
    z = _row_series(x, m, nthreads)
    z = np.where(np.isnan(z), np.nanmedian(z) if np.isfinite(z).any() else 0.0, z)
    s = _running_median_1d(z, w, nthreads)
    slope, icpt = _core.regress_columns(x, m, np.ascontiguousarray(s), nt)
    _core.affine_inplace(x, None, None, (-slope).astype(np.float32),
                         (-icpt).astype(np.float32), s.astype(np.float32), False, 0.0, nt)
    if normalize:
        p = stats.moments(x, 1, nthreads=nthreads)
        power = p.var + p.mean**2
        med = _running_median_1d(power, w, nthreads)
        scale = np.where(med != 0, 1.0 / np.where(med != 0, med, 1.0), 0.0)
        x *= scale.astype(np.float32)[:, None]
    return x


# ---------------------------------------------------------------------- rescale
def rescale(data, mean: float = 64.0, std: float = 3.0, *, dtype=np.uint8, mask=None,
            nthreads: int | None = None) -> np.ndarray:
    """Linearly map the data so that its global mean and standard deviation
    (over unflagged, non-NaN samples) are ``mean`` and ``std``, then convert to
    ``dtype`` (``uint8``/``uint16``: rounded half-to-even and clipped; STRIPE
    rounds half away from zero). Flagged samples are transformed too."""
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    nt = norm_threads(nthreads)
    dt = np.dtype(dtype)
    if dt not in (np.uint8, np.uint16, np.float32):
        raise ValueError(f"dtype must be uint8, uint16 or float32; got {dt}")
    # Global mean/std from per-sample moments (contiguous rows: cheap).
    mom = stats.moments(x, 1, mask=m, nthreads=nthreads)
    n = np.nan_to_num(mom.n)
    tot = n.sum()
    if tot == 0:
        gm, gs = 0.0, 1.0
    else:
        mu = np.nan_to_num(mom.mean)
        var = np.nan_to_num(mom.var)
        gm = float((n * mu).sum() / tot)
        gs = float(np.sqrt(max((n * (var + (mu - gm) ** 2)).sum() / tot, 0.0)))
    scl = std / gs if gs > 0 else 0.0
    off = mean - scl * gm
    nc = x.shape[1]
    a = np.full(nc, scl, np.float32)
    c = np.full(nc, off, np.float32)
    return _core.affine(x, None, a, None, c, None, False, 0.0, dt.name, nt)


# ----------------------------------------------------------------------- stripe
class StripeResult(NamedTuple):
    """Cleaned data, per-sample patch flags (nsamples,), and per-block channel
    flags (nblocks, nchans)."""

    data: np.ndarray
    sample_mask: np.ndarray
    chan_mask: np.ndarray


def stripe(data, tsamp: float, *, block_size: int | None = None, iqr_threshold: float = 4.0,
           width: float = 0.5, fill: str = "noise", patch: str | None = "flat",
           out_mean: float = 64.0, out_std: float = 3.0, dtype=None, seed: int = 0,
           nthreads: int | None = None) -> StripeResult:
    """STRIPE: patch filter → SKF → baseline filter → rescale, block by block.

    Parameters follow STRIPE (SPOTLIGHT uses ``iqr_threshold=4``,
    ``width=0.5`` s, ``tsamp=1.31072e-3`` s, output mean 64 and std 3 in
    uint8). ``block_size`` defaults to the whole array; a trailing partial
    block is processed too (STRIPE leaves it out). ``patch`` is the
    :func:`patch_filter` method or ``None``; ``fill`` applies to both the
    patch filter and the SKF. ``dtype`` defaults to the input dtype for
    integer input and float32 otherwise.

    The equalisation pass is skipped: after :func:`skf` every channel already
    has zero mean and unit variance (filtool does the same).
    """
    x = as_dynspec(data)
    nr, nc = x.shape
    bs = nr if block_size is None else int(block_size)
    if bs < 1:
        raise ValueError("block_size must be >= 1")
    out_dt = np.dtype(dtype) if dtype is not None else (
        x.dtype if x.dtype != np.float32 else np.dtype(np.float32))
    out = np.empty((nr, nc), dtype=out_dt)
    sample_mask = np.zeros(nr, dtype=bool)
    nblocks = (nr + bs - 1) // bs if nr else 0
    chan_mask = np.zeros((nblocks, nc), dtype=bool)
    for b in range(nblocks):
        r0, r1 = b * bs, min(nr, (b + 1) * bs)
        bseed = (seed * 0x9E3779B97F4A7C15 + b) & _SEED_MASK
        blk = x[r0:r1]
        if patch is not None:
            work, flags = patch_filter(blk, method=patch, width=width, tsamp=tsamp, fill=fill,
                                       seed=bseed, nthreads=nthreads)
            sample_mask[r0:r1] = flags
            res = skf(work, iqr_threshold, fill=fill, seed=bseed ^ 0x5851F42D4C957F2D,
                      inplace=True, nthreads=nthreads)
        else:
            res = skf(blk, iqr_threshold, fill=fill, seed=bseed ^ 0x5851F42D4C957F2D,
                      nthreads=nthreads)
        chan_mask[b] = res.chan_mask
        work = baseline_filter(res.data, width, tsamp, inplace=True, nthreads=nthreads)
        out[r0:r1] = rescale(work, out_mean, out_std, dtype=out_dt, nthreads=nthreads)
    return StripeResult(out, sample_mask, chan_mask)
