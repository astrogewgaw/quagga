"""Straightforward NumPy implementations used as test oracles.

These depend only on NumPy (a runtime dependency), so tests using them run in
CI. Comparisons against upstream packages (scipy, jess, ...) live in
``test_reference_*.py`` and are marked ``reference`` (local only).
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# quagga/scipy.ndimage edge mode -> numpy.pad mode
PAD_MODES = {
    "reflect": "symmetric",
    "mirror": "reflect",
    "nearest": "edge",
    "constant": "constant",
    "wrap": "wrap",
}


def valid_mask(x: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    v = ~np.isnan(x) if x.dtype.kind == "f" else np.ones(x.shape, bool)
    if mask is not None:
        v &= ~mask
    return v


def moments(x: np.ndarray, mask: np.ndarray | None, axis: int, ddof: float = 0.0):
    xf = x.astype(np.float64)
    v = valid_mask(x, mask)
    xm = np.where(v, xf, np.nan)
    n = v.sum(axis=axis).astype(np.float64)
    with np.errstate(all="ignore"):
        mean = np.nanmean(xm, axis=axis)
        d = xm - np.expand_dims(mean, axis)
        m2 = np.nanmean(d**2, axis=axis)
        m3 = np.nanmean(d**3, axis=axis)
        m4 = np.nanmean(d**4, axis=axis)
        var = m2 * n / (n - ddof)
        skew = m3 / m2**1.5
        kurt = m4 / m2**2 - 3.0
        skew[m2 <= 1e-14 * np.nanmean(d**2 + 1, axis=axis)] = np.nan
        kurt[np.isnan(skew)] = np.nan
    lag1 = None
    if axis == 0:
        pair = v[1:] & v[:-1]
        prod = np.where(pair, d[1:] * d[:-1], 0.0)
        with np.errstate(all="ignore"):
            lag1 = prod.sum(axis=0) / pair.sum(axis=0) / m2
            lag1[np.isnan(skew)] = np.nan
    return n, mean, var, skew, kurt, lag1


def masked_lanes(x: np.ndarray, mask: np.ndarray | None, axis: int):
    """Yield the valid values of each lane as float64 arrays."""
    v = valid_mask(x, mask)
    xs = x.astype(np.float64)
    if axis == 0:
        for j in range(x.shape[1]):
            yield xs[v[:, j], j]
    else:
        for i in range(x.shape[0]):
            yield xs[i, v[i]]


def quantiles(x, mask, axis, qs):
    out = []
    for lane in masked_lanes(x, mask, axis):
        out.append(np.quantile(lane, qs) if lane.size else np.full(len(qs), np.nan))
    return np.array(out).T


def mad(x, mask, axis, scale=1.0):
    out = []
    for lane in masked_lanes(x, mask, axis):
        if lane.size == 0:
            out.append(np.nan)
        else:
            out.append(np.median(np.abs(lane - np.median(lane))) * scale)
    return np.array(out)


def windows(x: np.ndarray, window: int, axis: int, mode: str, cval: float = 0.0):
    """Sliding windows (last axis) with scipy.ndimage placement (origin 0)."""
    h = window // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (h, window - 1 - h)
    kw = {"constant_values": cval} if mode == "constant" else {}
    xp = np.pad(x.astype(np.float64), pad, mode=PAD_MODES[mode], **kw)
    return sliding_window_view(xp, window, axis=axis)


def running_median(x, window, axis, mode="reflect", cval=0.0, mask=None):
    xf = x.astype(np.float64)
    if mask is not None:
        xf = np.where(mask, np.nan, xf)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(windows(xf, window, axis, mode, cval), axis=-1)


def running_mean(x, window, axis, mode="reflect", cval=0.0, mask=None):
    xf = x.astype(np.float64)
    if mask is not None:
        xf = np.where(mask, np.nan, xf)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(windows(xf, window, axis, mode, cval), axis=-1)


def correlate1d(x, weights, axis, mode="reflect", cval=0.0):
    w = np.asarray(weights, dtype=np.float64)
    return windows(x, len(w), axis, mode, cval) @ w


def savgol_coeffs(window: int, polyorder: int, deriv: int = 0, delta: float = 1.0):
    h = window // 2
    t = np.arange(window) - h
    A = np.vander(t, polyorder + 1, increasing=True).astype(np.float64)
    pinv = np.linalg.pinv(A)
    from math import factorial

    return pinv[deriv] * factorial(deriv) / delta**deriv


def dilate(mask: np.ndarray, st: int, sf: int) -> np.ndarray:
    """Dilation with the scipy convention: output i covers inputs
    [i - (s - 1 - s//2), i + s//2] along each axis."""
    m = mask.astype(bool)
    out = np.zeros_like(m)
    nr, nc = m.shape
    lo_t, hi_t = st - 1 - st // 2, st // 2
    lo_f, hi_f = sf - 1 - sf // 2, sf // 2
    for di in range(-lo_t, hi_t + 1):
        for dj in range(-lo_f, hi_f + 1):
            src = np.zeros_like(m)
            r0, r1 = max(0, -di), min(nr, nr - di)
            c0, c1 = max(0, -dj), min(nc, nc - dj)
            src[r0:r1, c0:c1] = m[r0 + di:r1 + di, c0 + dj:c1 + dj]
            out |= src
    return out


def masked_correlate1d(x, weights, axis, mask=None):
    """Normalised correlation over valid samples; edges excluded; NaN where
    the centre sample is invalid."""
    xf = x.astype(np.float64)
    valid = valid_mask(x, mask)
    xf = np.where(valid, xf, np.nan)
    w = np.asarray(weights, dtype=np.float64)
    win = windows(xf, len(w), axis, "constant", np.nan)
    v = ~np.isnan(win)
    num = np.where(v, win, 0.0) @ w
    den = v.astype(np.float64) @ w
    with np.errstate(all="ignore"):
        out = num / den
    out[~valid | (den <= 0)] = np.nan
    return out


def seek_gaussian_filter(x, mask, kernel_n, kernel_m, sigma_n, sigma_m):
    """Direct transcription of jess/SEEK ``gaussian_filter`` (even kernels)."""
    xf = x.astype(np.float64)
    nr, nc = x.shape
    hn, hm = kernel_n // 2, kernel_m // 2
    k0 = np.exp(-np.arange(-hn, hn + 1) ** 2 / (2 * sigma_n**2))
    k1 = np.exp(-np.arange(-hm, hm + 1) ** 2 / (2 * sigma_m**2))
    good = ~mask
    f1 = np.zeros_like(xf)
    for i in range(nr):
        lo, hi = max(0, i - hn), min(nr, i + hn + 1)
        kk = k0[lo - (i - hn):hi - (i - hn)][:, None]
        num = (good[lo:hi] * xf[lo:hi] * kk).sum(axis=0)
        den = (good[lo:hi] * kk).sum(axis=0)
        with np.errstate(all="ignore"):
            f1[i] = np.where(mask[i], 0.0, num / den)
    f2 = np.zeros_like(xf)
    for j in range(nc):
        lo, hi = max(0, j - hm), min(nc, j + hm + 1)
        kk = k1[lo - (j - hm):hi - (j - hm)][None, :]
        num = (good[:, lo:hi] * f1[:, lo:hi] * kk).sum(axis=1)
        den = (good[:, lo:hi] * kk).sum(axis=1)
        with np.errstate(all="ignore"):
            f2[:, j] = np.where(mask[:, j], 0.0, num / den)
    f2[mask] = xf[mask]
    return f2
