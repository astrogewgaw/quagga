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


# ------------------------------------------------------------------ Phase 2
def masked_mean(x, mask, axis):
    xf = np.where(valid_mask(x, mask), x.astype(np.float64), np.nan)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(xf, axis=axis)


def to_int(y, dtype):
    info = np.iinfo(dtype)
    return np.clip(np.rint(np.nan_to_num(y)), info.min, info.max).astype(dtype)


def zero_dm_mean(x, mask=None):
    """jess zero_dm: x - row mean + column mean (flagged samples unchanged)."""
    z = masked_mean(x, mask, 1)
    bp = np.nan_to_num(masked_mean(x, mask, 0))
    y = x.astype(np.float64) - z[:, None] + bp[None, :]
    if mask is not None:
        y = np.where(mask, x, y)
    return y


def regress(x, r, mask=None):
    """Per-channel least squares x[:, j] ~ slope * r + intercept."""
    v = valid_mask(x, mask) & ~np.isnan(r)[:, None]
    xf = np.where(v, x.astype(np.float64), 0.0)
    rr = np.where(v, r[:, None], 0.0)
    n = v.sum(0)
    sr, srr, sx, sxr = rr.sum(0), (rr**2).sum(0), xf.sum(0), (xf * rr).sum(0)
    den = n * srr - sr**2
    with np.errstate(all="ignore"):
        slope = np.where((n >= 2) & (den > 0), (n * sxr - sx * sr) / den, 0.0)
        icpt = np.where((n >= 2) & (den > 0), (sx - slope * sr) / n, 0.0)
    return slope, icpt


def zero_dm_regress(x, mask=None):
    z = masked_mean(x, mask, 1)
    slope, _ = regress(x, z, mask)
    y = x.astype(np.float64) - slope[None, :] * (z - z.mean())[:, None]
    if mask is not None:
        y = np.where(mask, x, y)
    return y


def nanmedian(a, axis):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def flatten(x, flatten_to, kernel_size, method="median", mask=None):
    """jess flattner_median / flattner_mix (kernel_size 0 or 1 only)."""
    xf = np.where(valid_mask(x, mask), x.astype(np.float64), np.nan)
    ts = nanmedian(xf, 1) - flatten_to
    d = x.astype(np.float64) - ts[:, None]
    dm = np.where(valid_mask(x, mask), d, np.nan)
    spec = nanmedian(dm, 0) if method == "median" else np.nanmean(dm, 0)
    return d - (spec - flatten_to)[None, :], ts


def patch_flat(x, mask=None):
    """Rows whose valid values are all equal (or none valid), +-1 neighbour."""
    v = valid_mask(x, mask)
    xf = x.astype(np.float64)
    lo = np.where(v, xf, np.inf).min(1)
    hi = np.where(v, xf, -np.inf).max(1)
    flat = ~v.any(1) | (lo == hi)
    out = flat.copy()
    out[1:] |= flat[:-1]
    out[:-1] |= flat[1:]
    return out


def iqr_bounds(v, k):
    v = np.where(np.isnan(v), np.inf, np.asarray(v, np.float64))
    s = np.sort(v)
    n = s.size
    q1, q3 = s[n // 4], s[n - 1 - n // 4]
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def skf_flags(x, k):
    n, mean, var, skew, kurt, lag1 = moments(x, None, 0)
    bad = ~(var > 0)
    if k >= 0:
        for v in (skew, kurt, lag1):
            lo, hi = iqr_bounds(v, k)
            bad |= ~((v >= lo) & (v <= hi))
    return bad, mean, var


def shrink_running_median(s, w):
    n = len(s)
    h = w // 2
    return np.array([np.median(s[max(0, i - h): min(n, i + (w - 1 - h) + 1)]) for i in range(n)])


def baseline_filter(x, width, tsamp):
    xf = x.astype(np.float64)
    w = int(width / tsamp)
    if w < 3:
        return xf
    z = xf.mean(1)
    s = shrink_running_median(z.astype(np.float32).astype(np.float64), w)
    slope, icpt = regress(xf, s)
    return xf - slope[None, :] * s[:, None] - icpt[None, :]


def subband_mad(x, limits, mask=None):
    v = valid_mask(x, mask)
    xf = x.astype(np.float64)
    nr = x.shape[0]
    ns = len(limits) - 1
    mad_, med = np.full((nr, ns), np.nan), np.full((nr, ns), np.nan)
    for i in range(nr):
        for s in range(ns):
            a, b = limits[s], limits[s + 1]
            lane = xf[i, a:b][v[i, a:b]]
            if lane.size:
                med[i, s] = np.median(lane)
                mad_[i, s] = np.median(np.abs(lane - med[i, s])) * 1.482602218505602
    return mad_, med


def savgol_interp(x, window, polyorder, axis):
    """scipy.signal.savgol_filter(mode='interp') for odd windows, via polyfit."""
    xf = np.moveaxis(x.astype(np.float64), axis, 0)
    n = xf.shape[0]
    h = window // 2
    c = savgol_coeffs(window, polyorder)
    out = np.empty_like(xf)
    for i in range(h, n - h):
        out[i] = c @ xf[i - h: i + h + 1]
    t = np.arange(window)
    for rows, sl in ((range(0, h), slice(0, window)), (range(n - h, n), slice(n - window, n))):
        seg = xf[sl]
        coef = np.polynomial.polynomial.polyfit(t, seg, polyorder)
        for i in rows:
            out[i] = np.polynomial.polynomial.polyval(i - sl.start, coef)
    return np.moveaxis(out, 0, axis)


def iqrm_mask(x, radius, threshold):
    """IQRM (Morello et al. 2022), after iqrm.iqrm_mask (V. Morello, MIT)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    lags, lag = [], 1
    while lag <= radius:
        lags += [lag, -lag]
        lag = max(int(1.5 * lag), lag + 1)
    edges = set()
    for lag in lags:
        j = np.clip(np.arange(n) - lag, 0, n - 1)
        d = x - x[j]
        q1, med, q3 = np.nanpercentile(d, [25, 50, 75])
        with np.errstate(invalid="ignore"):
            hit = (d - med) > threshold * (q3 - q1) / 1.349
        edges |= set(zip(j[hit].tolist(), np.flatnonzero(hit).tolist()))
    cast, rec = {}, {}
    for a, b in edges:
        cast[a] = cast.get(a, 0) + 1
        rec[b] = rec.get(b, 0) + 1
    mask = np.isnan(x)
    for a, b in edges:
        if cast[a] < rec[b]:
            mask[b] = True
    return mask


# ------------------------------------------------------------------ Phase 3
def sumthreshold_pass(x, mask, axis, window, chi, absolute=False, skip_last=False):
    """Direct SumThreshold pass: every window [s, s + window) along ``axis``
    whose unflagged (and non-NaN) samples sum above chi * count is flagged."""
    xf = np.moveaxis(x.astype(np.float64), axis, -1)
    m = np.moveaxis(mask.astype(bool), axis, -1)
    out = m.copy()
    n = xf.shape[-1]
    nwin = n - window + 1 - (1 if skip_last else 0)
    for lane in range(xf.shape[0]):
        valid = ~m[lane] & ~np.isnan(xf[lane])
        v = np.where(valid, xf[lane], 0.0)
        for s in range(max(nwin, 0)):
            tot = v[s:s + window].sum()
            cnt = valid[s:s + window].sum()
            if (abs(tot) if absolute else tot) > chi * cnt:
                out[lane, s:s + window] = True
    return np.moveaxis(out, -1, axis)


def sir_lane(m, eta):
    """Brute-force SIR: flag every interval whose flagged fraction >= 1 - eta."""
    n = len(m)
    out = m.astype(bool).copy()
    f = np.concatenate([[0], np.cumsum(m)])
    for a in range(n):
        for b in range(a + 1, n + 1):
            if f[b] - f[a] - (1 - eta) * (b - a) >= -1e-9:
                out[a:b] = True
    return out


def sir(mask, eta, axis):
    m = np.moveaxis(mask.astype(bool), axis, -1)
    out = np.stack([sir_lane(lane, eta) for lane in m])
    return np.moveaxis(out, -1, axis)


def truncated_mean(x, window, axis):
    """Centred running mean, windows truncated at the edges (NaN ignored)."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(windows(x, window, axis, "constant", np.nan), axis=-1)


def dpflgr(x, thr_f=0.2, thr_t=0.2, rho=1.5, bp_f=16, bp_t=16, max_frac_f=0.5,
           max_frac_t=0.5, scales=(1, 2, 4, 8, 16, 32), edges=True):
    """dpflgr ``rfi_flag`` as documented in quagga.sumthreshold.dpflgr."""
    def odd(w):
        return w - 1 if w % 2 == 0 else w

    v = x.astype(np.float32).astype(np.float64)
    bp = running_median(v, odd(bp_f), 1, "constant", 0.0)
    bp = running_median(bp, odd(bp_t), 0, "constant", 0.0)
    with np.errstate(all="ignore"):
        y = v / bp
    m = (np.abs(y - 1) >= min(thr_f, thr_t)) | ~np.isfinite(y)
    y[m] = 1 + np.sqrt(thr_f * thr_t)
    for s in scales:
        if s == 1:
            continue
        tf, tt = thr_f / rho ** np.log2(s), thr_t / rho ** np.log2(s)
        w = odd(s)
        mf = truncated_mean(y, w, 1) if w > 1 else y
        mt = truncated_mean(y, w, 0) if w > 1 else y
        m |= (np.abs(mf - 1) >= tf) | (np.abs(mt - 1) >= tt)
        y[m] = 1 + np.sqrt(tf * tt)
    out = m.copy()
    out[m.mean(axis=1) > max_frac_t, :] = True
    out[:, m.mean(axis=0) > max_frac_f] = True
    if edges:
        out[:bp_t] = out[-bp_t:] = True
        out[:, :bp_f] = out[:, -bp_f:] = True
    return out | np.isnan(v)


# ------------------------------------------------------------------ Phase 4
def median_filter_1d(v, size, mode="mirror"):
    """Brute-force ndimage-style running median: window [i - size//2,
    i + size - 1 - size//2], element of rank size // 2."""
    v = np.asarray(v, dtype=np.float64)
    n = len(v)
    h = size // 2

    def idx(k):
        if mode == "mirror":
            period = 2 * (n - 1) if n > 1 else 1
            k = k % period
            return k if k < n else period - k
        if mode == "reflect":
            period = 2 * n
            k = k % period
            return k if k < n else period - 1 - k
        if mode == "nearest":
            return min(max(k, 0), n - 1)
        return k % n

    out = np.empty(n)
    for i in range(n):
        w = np.sort([v[idx(k)] for k in range(i - h, i + size - h)])
        out[i] = w[h]
    return out


def block_skew_kurt(x, limits, mask=None):
    """Biased skew and excess kurtosis per block (rows) and channel."""
    xf = np.where(valid_mask(x, mask), x.astype(np.float64), np.nan)
    sk, ku = [], []
    for b0, b1 in zip(limits[:-1], limits[1:]):
        blk = xf[b0:b1]
        mu = np.nanmean(blk, axis=0)
        d = blk - mu
        m2 = np.nanmean(d**2, axis=0)
        sk.append(np.nanmean(d**3, axis=0) / m2**1.5)
        ku.append(np.nanmean(d**4, axis=0) / m2**2 - 3)
    return np.array(sk), np.array(ku)
