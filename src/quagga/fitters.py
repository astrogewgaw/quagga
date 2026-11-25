"""Bandpass fitters: smooth curves through 1-D per-channel statistics
(jess ``fitters``).

Every fitter takes a 1-D array (e.g. a bandpass, or a per-channel test
statistic) and returns the fitted curve with the same length. Use
:func:`get_fitter` to look one up by name.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import _core
from ._validate import as_mask, norm_threads, norm_window

__all__ = [
    "median_fitter",
    "median_filter_1d",
    "poly_fitter",
    "cheb_fitter",
    "arpls_fitter",
    "arpls",
    "bspline_fitter",
    "bspline_basis",
    "get_fitter",
    "FITTERS",
]


def _as_1d(values, name: str = "bandpass") -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1:
        raise ValueError(f"{name} must be 1-D; got shape {v.shape}")
    return v


def median_filter_1d(values, size: int, mode: str = "mirror") -> np.ndarray:
    """1-D running median with ``scipy.ndimage.median_filter`` semantics.

    The window for output ``i`` covers ``[i - size//2, i + size - 1 -
    size//2]`` and the result is the element of rank ``size // 2`` (the upper
    middle value for even sizes). ``mode`` is ``"mirror"`` (``d c b | a b c
    d``), ``"reflect"`` (``c b a | a b c``), ``"nearest"`` or ``"wrap"``.
    Computed in float64.
    """
    v = _as_1d(values, "values")
    k = norm_window(size, name="size")
    if v.size == 0:
        return v.copy()
    pad_modes: dict[str, Any] = {"mirror": "reflect", "reflect": "symmetric",
                                 "nearest": "edge", "wrap": "wrap"}
    pad_mode = pad_modes.get(mode)
    if pad_mode is None:
        raise ValueError(f"mode must be mirror, reflect, nearest or wrap; got {mode!r}")
    h = k // 2
    if pad_mode == "reflect" and v.size == 1:
        pad_mode = "edge"
    vp = np.pad(v, (h, k - 1 - h), mode=pad_mode)
    win = sliding_window_view(vp, k)
    return np.partition(win, h, axis=-1)[:, h].copy()


def median_fitter(bandpass, chans_per_fit: int = 19, iterations: int = 1) -> np.ndarray:
    """Running median of ``chans_per_fit`` channels (``mirror`` edges), applied
    ``iterations`` times (jess ``median_fitter``; repeated filtering as GSL
    suggests). Even windows take the upper middle value, as
    ``scipy.ndimage.median_filter``."""
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1; got {iterations}")
    fit = _as_1d(bandpass)
    for _ in range(int(iterations)):
        fit = median_filter_1d(fit, chans_per_fit, mode="mirror")
    return fit


def _clipped_refit(bandpass, chans_per_fit: int, mask_sigma: float, fit_fn) -> np.ndarray:
    """Fit, drop channels more than ``mask_sigma`` normal-scaled MADs from the
    median residual, refit (jess ``poly_fitter`` / ``cheb_fitter``)."""
    bp = _as_1d(bandpass)
    chans = np.arange(bp.size, dtype=np.float64)
    order = bp.size // norm_window(chans_per_fit, name="chans_per_fit")
    first = fit_fn(chans, bp, order)
    diff = bp - first(chans)
    med = np.median(diff)
    std = np.median(np.abs(diff - med)) * _MAD_TO_STD
    if not std > 0:
        return first(chans)
    keep = np.abs(diff - med) < mask_sigma * std
    return fit_fn(chans[keep], bp[keep], order)(chans)


_MAD_TO_STD = 1.482602218505602


def poly_fitter(bandpass, chans_per_fit: int = 200, mask_sigma: float = 6.0) -> np.ndarray:
    """Least-squares polynomial of order ``len // chans_per_fit``, refitted
    without channels more than ``mask_sigma`` normal-scaled MADs from the
    median residual (jess ``poly_fitter``; ``numpy.polyfit``)."""
    return _clipped_refit(bandpass, chans_per_fit, mask_sigma,
                          lambda c, v, k: np.poly1d(np.polyfit(c, v, k)))


def cheb_fitter(bandpass, chans_per_fit: int = 100, mask_sigma: float = 6.0) -> np.ndarray:
    """Chebyshev series of order ``len // chans_per_fit`` with one round of
    outlier clipping (jess ``cheb_fitter``; ``numpy.polynomial.Chebyshev
    .fit``). Better conditioned than :func:`poly_fitter` at high orders."""
    return _clipped_refit(bandpass, chans_per_fit, mask_sigma,
                          lambda c, v, k: np.polynomial.Chebyshev.fit(c, v, k))


def arpls(values, lam: float = 1e4, *, ratio: float = 0.05, itermax: int = 10, mask=None,
          nthreads: int | None = None) -> np.ndarray:
    """arPLS baselines of every row of a 2-D array (or of a 1-D array).

    Asymmetrically reweighted penalized least squares (Baek et al. 2015,
    Analyst 140, 250; used for RFI by Zeng et al. 2021, MNRAS 500, 2969):
    repeatedly solve ``(W + lam D'D) z = W y`` (``D`` = second differences)
    and reweight with a logistic function of the negative residuals, which
    lets the fit pass under peaks (RFI) but through noise. Larger ``lam``
    gives a smoother baseline; iteration stops when the weights change by
    less than ``ratio`` (relative norm) or after ``itermax`` solves.

    The pentadiagonal systems are solved by banded Cholesky in O(n), rows in
    parallel, in float64. Points flagged in ``mask`` (or NaN) get weight 0
    throughout and are excluded from the residual statistics.
    """
    v = np.asarray(values, dtype=np.float64)
    one = v.ndim == 1
    v2 = np.ascontiguousarray(v[None, :] if one else v)
    if v2.ndim != 2:
        raise ValueError(f"values must be 1-D or 2-D; got shape {v.shape}")
    m = as_mask(mask, v.shape)
    if m is not None and one:
        m = m[None, :]
    z, _ = _core.arpls(v2, m, float(lam), float(ratio), int(itermax), norm_threads(nthreads))
    return z[0] if one else z


def arpls_fitter(bandpass, lam: float = 1e4, ratio: float = 0.05, itermax: int = 10, *,
                 mask=None, chans_per_fit: int | None = None) -> np.ndarray:
    """1-D :func:`arpls` (jess ``arpls_fitter``; quagga solves in float64,
    jess in float32 by default, which loses accuracy for large ``lam``).
    ``chans_per_fit`` is accepted for :func:`get_fitter` compatibility and
    ignored (smoothness is set by ``lam``)."""
    del chans_per_fit
    return arpls(_as_1d(bandpass), lam, ratio=ratio, itermax=itermax, mask=mask)


def _knot_vector(n: int, nknots: int, k: int = 3) -> np.ndarray:
    """Knots of an interpolating spline through ``nknots`` equally spaced
    sites on ``[0, n]`` (``scipy.interpolate.splrep`` with ``s=0``): the end
    sites repeated ``k + 1`` times, interior sites ``x[2:-2]`` (not-a-knot)."""
    x = np.linspace(0.0, float(n), nknots)
    return np.concatenate([[x[0]] * (k + 1), x[(k + 1) // 2:nknots - (k + 1) // 2],
                           [x[-1]] * (k + 1)])


def bspline_basis(x, t, k: int = 3) -> np.ndarray:
    """B-spline basis matrix ``B[i, j] = B_{j,k}(x[i])`` for knot vector ``t``
    (Cox–de Boor recursion); ``len(t) - k - 1`` columns. The right end of the
    knot span is included in the last interval."""
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    nb = len(t) - k - 1
    # Degree 0: indicator of [t_j, t_{j+1}), last non-empty interval closed.
    b = np.zeros((x.size, len(t) - 1))
    for j in range(len(t) - 1):
        if t[j + 1] > t[j]:
            b[:, j] = (x >= t[j]) & (x < t[j + 1])
    last = np.flatnonzero(t[1:] > t[:-1])[-1]
    b[x == t[-1], last] = 1.0
    for d in range(1, k + 1):
        nxt = np.zeros((x.size, len(t) - 1 - d))
        for j in range(len(t) - 1 - d):
            den1, den2 = t[j + d] - t[j], t[j + d + 1] - t[j + 1]
            if den1 > 0:
                nxt[:, j] += (x - t[j]) / den1 * b[:, j]
            if den2 > 0:
                nxt[:, j] += (t[j + d + 1] - x) / den2 * b[:, j + 1]
        b = nxt
    return b[:, :nb]


def bspline_fitter(bandpass, chans_per_fit: int = 100, *, epsilon: float = 1.35,
                   alpha: float = 1e-4, max_iter: int = 100, mask=None) -> np.ndarray:
    """Robust cubic B-spline fit (after jess ``bspline_fitter``).

    ``len // chans_per_fit`` (at least 4) equally spaced knots, as jess; the
    spline coefficients are fitted with a Huber loss (``epsilon`` in units of
    a robust residual scale, re-estimated from the MAD each step) by
    iteratively reweighted least squares with a small ridge ``alpha`` on the
    coefficients. jess fits the same model with scikit-learn's
    ``HuberRegressor`` (joint scale estimate, L-BFGS), so results agree
    closely but not exactly. Points flagged in ``mask`` (or NaN) are
    ignored.
    """
    y = _as_1d(bandpass)
    n = y.size
    nk = max(n // norm_window(chans_per_fit, name="chans_per_fit"), 4)
    basis = bspline_basis(np.arange(n, dtype=np.float64), _knot_vector(n, nk))
    ok = np.isfinite(y)
    if mask is not None:
        ok &= ~np.asarray(mask, dtype=bool)
    if ok.sum() < 2:
        return np.full(n, np.nan)
    X = np.column_stack([np.ones(n), basis])[ok]
    yy = y[ok]
    ridge = np.full(X.shape[1], float(alpha))
    ridge[0] = 0.0
    w = np.ones(yy.size)
    coef = np.zeros(X.shape[1])
    for _ in range(int(max_iter)):
        sw = np.sqrt(w)
        A = X * sw[:, None]
        lhs = A.T @ A + np.diag(ridge)
        new = np.linalg.lstsq(lhs, A.T @ (sw * yy), rcond=None)[0]
        r = yy - X @ new
        scale = np.median(np.abs(r - np.median(r))) * _MAD_TO_STD
        if not scale > 0:
            coef = new
            break
        ar = np.abs(r) / scale
        w = np.where(ar <= epsilon, 1.0, epsilon / np.maximum(ar, 1e-300))
        done = np.allclose(new, coef, rtol=1e-8, atol=1e-10 * max(1.0, np.abs(yy).max()))
        coef = new
        if done:
            break
    return np.column_stack([np.ones(n), basis]) @ coef


#: Registered fitters by name.
FITTERS: dict[str, Callable[..., np.ndarray]] = {
    "median": median_fitter,
    "median_fitter": median_fitter,
    "poly": poly_fitter,
    "poly_fitter": poly_fitter,
    "cheb": cheb_fitter,
    "cheb_fitter": cheb_fitter,
    "arpls": arpls_fitter,
    "arpls_fitter": arpls_fitter,
    "bspline": bspline_fitter,
    "bspline_fitter": bspline_fitter,
}


def get_fitter(name: str | Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """Look up a fitter by name (``"median"``, ...); callables pass through."""
    if callable(name):
        return name
    try:
        return FITTERS[name.lower()]
    except KeyError:
        raise ValueError(f"unknown fitter {name!r}; available: {sorted(FITTERS)}") from None
