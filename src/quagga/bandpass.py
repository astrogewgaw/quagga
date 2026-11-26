"""Smooth fits across channels: bandpass shapes and trends of per-channel
statistics.

Every function fits each 1-D lane (a 1-D array, or every row of a 2-D
array) and returns the fitted curve with the same shape. Points flagged in
``mask`` (True = bad) or NaN are excluded from the fit.

* :func:`median` — running median (robust, follows any shape).
* :func:`poly`, :func:`cheb` — polynomial / Chebyshev series with one round
  of outlier clipping.
* :func:`bspline` — cubic B-spline with a Huber loss.
* :func:`arpls` — asymmetrically reweighted penalized least squares, which
  passes under peaks (Baek et al. 2015); a banded C++ solver, parallel over
  lanes.
* :func:`fit` — any of the above by name.

After the fitters of jess (J. Kania, https://github.com/josephwkania/jess).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from . import _core, stats
from ._validate import as_mask, norm_threads, norm_window

__all__ = [
    "fit",
    "median",
    "poly",
    "cheb",
    "bspline",
    "arpls",
    "bspline_basis",
    "METHODS",
]

_MAD_TO_STD = 1.482602218505602


def _lanes(values, mask):
    """(2-D float64 values, 2-D bool exclusions, was_1d)."""
    v = np.asarray(values, dtype=np.float64)
    one = v.ndim == 1
    if v.ndim not in (1, 2):
        raise ValueError(f"values must be 1-D or 2-D; got shape {v.shape}")
    v2 = v[None, :] if one else v
    bad = ~np.isfinite(v2)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        bad |= np.broadcast_to(m[None, :] if m.ndim == 1 else m, v2.shape)
    return v2, bad, one


def _per_lane(values, mask, fn) -> np.ndarray:
    v2, bad, one = _lanes(values, mask)
    out = np.empty_like(v2)
    for k in range(v2.shape[0]):
        ok = ~bad[k]
        out[k] = fn(v2[k], ok) if ok.sum() >= 2 else np.nan
    return out[0] if one else out


def median(
    values, width: int = 31, *, mask=None, nthreads: int | None = None
) -> np.ndarray:
    """Running median of ``width`` channels (mirror edges), ignoring
    flagged/NaN points. Gaps wider than the window are filled by linear
    interpolation."""
    v2, bad, one = _lanes(values, mask)
    out = stats.running_median(
        v2.astype(np.float32),
        norm_window(width, name="width"),
        axis=1,
        mode="mirror",
        mask=bad if bad.any() else None,
        nthreads=nthreads,
    ).astype(np.float64)
    for row in out:
        gap = np.isnan(row)
        if gap.any() and not gap.all():
            idx = np.arange(row.size)
            row[gap] = np.interp(idx[gap], idx[~gap], row[~gap])
    return out[0] if one else out


def _clipped(series_fit, chans_per_fit: int, clip: float):
    def run(y, ok):
        x = np.arange(y.size, dtype=np.float64)
        order = max(y.size // norm_window(chans_per_fit, name="chans_per_fit"), 0)
        order = min(order, int(ok.sum()) - 1)
        first = series_fit(x[ok], y[ok], order)
        r = y - first(x)
        med = np.median(r[ok])
        std = np.median(np.abs(r[ok] - med)) * _MAD_TO_STD
        if not std > 0 or clip is None:
            return first(x)
        keep = ok & (np.abs(r - med) < clip * std)
        if keep.sum() <= order:
            return first(x)
        return series_fit(x[keep], y[keep], order)(x)

    return run


def poly(
    values, chans_per_fit: int = 200, *, clip: float | None = 6.0, mask=None
) -> np.ndarray:
    """Least-squares polynomial of order ``nchans // chans_per_fit`` (fitted
    on a scaled channel axis for conditioning), refitted without points more
    than ``clip`` normal-scaled MADs from the median residual (``None``: no
    refit)."""
    return _per_lane(
        values,
        mask,
        _clipped(
            lambda c, v, k: np.polynomial.Polynomial.fit(c, v, k), chans_per_fit, clip
        ),
    )


def cheb(
    values, chans_per_fit: int = 100, *, clip: float | None = 6.0, mask=None
) -> np.ndarray:
    """Chebyshev series of order ``nchans // chans_per_fit`` with one round of
    outlier clipping, as :func:`poly`; better conditioned at high orders."""
    return _per_lane(
        values,
        mask,
        _clipped(
            lambda c, v, k: np.polynomial.Chebyshev.fit(c, v, k), chans_per_fit, clip
        ),
    )


def arpls(
    values,
    lam: float = 1e4,
    *,
    ratio: float = 0.05,
    itermax: int = 10,
    mask=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """arPLS baseline of a 1-D array or of every row of a 2-D array.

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
    z, _ = _core.arpls(
        v2, m, float(lam), float(ratio), int(itermax), norm_threads(nthreads)
    )
    return z[0] if one else z


def _knot_vector(n: int, nknots: int, k: int = 3) -> np.ndarray:
    """Knots of an interpolating spline through ``nknots`` equally spaced
    sites on ``[0, n]`` (``scipy.interpolate.splrep`` with ``s=0``): the end
    sites repeated ``k + 1`` times, interior sites ``x[2:-2]`` (not-a-knot)."""
    x = np.linspace(0.0, float(n), nknots)
    return np.concatenate(
        [[x[0]] * (k + 1), x[(k + 1) // 2 : nknots - (k + 1) // 2], [x[-1]] * (k + 1)]
    )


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


def bspline(
    values,
    chans_per_fit: int = 100,
    *,
    epsilon: float = 1.35,
    alpha: float = 1e-4,
    max_iter: int = 100,
    mask=None,
) -> np.ndarray:
    """Robust cubic B-spline fit.

    ``nchans // chans_per_fit`` (at least 4) equally spaced knots; the
    spline coefficients are fitted with a Huber loss (``epsilon`` in units of
    a robust residual scale, re-estimated from the MAD each step) by
    iteratively reweighted least squares with a small ridge ``alpha`` on the
    coefficients.
    """

    def run(y, ok):
        n = y.size
        nk = max(n // norm_window(chans_per_fit, name="chans_per_fit"), 4)
        design = np.column_stack(
            [
                np.ones(n),
                bspline_basis(np.arange(n, dtype=np.float64), _knot_vector(n, nk)),
            ]
        )
        X, yy = design[ok], y[ok]
        ridge = np.full(X.shape[1], float(alpha))
        ridge[0] = 0.0
        w = np.ones(yy.size)
        coef = np.zeros(X.shape[1])
        for _ in range(int(max_iter)):
            sw = np.sqrt(w)
            A = X * sw[:, None]
            new = np.linalg.lstsq(
                A.T @ A + np.diag(ridge), A.T @ (sw * yy), rcond=None
            )[0]
            r = yy - X @ new
            scale = np.median(np.abs(r - np.median(r))) * _MAD_TO_STD
            if not scale > 0:
                coef = new
                break
            ar = np.abs(r) / scale
            w = np.where(ar <= epsilon, 1.0, epsilon / np.maximum(ar, 1e-300))
            done = np.allclose(
                new, coef, rtol=1e-8, atol=1e-10 * max(1.0, np.abs(yy).max())
            )
            coef = new
            if done:
                break
        return design @ coef

    return _per_lane(values, mask, run)


#: Fitting methods by name.
METHODS: dict[str, Callable[..., np.ndarray]] = {
    "median": median,
    "poly": poly,
    "cheb": cheb,
    "bspline": bspline,
    "arpls": arpls,
}


def fit(
    values, method: str | Callable[..., np.ndarray] = "median", *, mask=None, **kwargs
) -> np.ndarray:
    """Fit ``values`` with a method from :data:`METHODS` (or a callable taking
    ``(values, mask=...)``); ``kwargs`` go to the method."""
    if callable(method):
        return np.asarray(method(values, mask=mask, **kwargs), dtype=np.float64)
    try:
        f = METHODS[method]
    except KeyError:
        raise ValueError(
            f"unknown method {method!r}; available: {sorted(METHODS)}"
        ) from None
    return f(values, mask=mask, **kwargs)
