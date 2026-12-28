"""Smooth fits across channels: bandpass shapes and trends of statistics.

Every function fits each 1-D lane (a 1-D array, or every row of a 2-D array)
and returns the fitted curve with the same shape. Points flagged in mask
(True = bad) or NaN are excluded from the fit.

* :func:`median` — running median (robust, follows any shape).
* :func:`poly`, :func:`cheb` — polynomial / Chebyshev series with one round of
  outlier clipping.
* :func:`bspline` — cubic B-spline with a Huber loss.
* :func:`arpls` — asymmetrically reweighted penalized least squares, which
  passes under peaks (Baek et al. 2015); a banded C++ solver, parallel over
  lanes.
* :func:`fit` — any of the above by name.

After the fitters of jess (J. Kania, https://github.com/josephwkania/jess).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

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
    """Returns (2-D values, 2-D bool exclusions, whether input was 1-D)."""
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
    """Fits a running median with mirrored edges.

    Gaps wider than the window are filled by linear interpolation.

    Args:
        values: A 1-D array, or a 2-D array of lanes.
        width: The window length in channels.
        mask: Points to exclude (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        The fit, a float64 array of the same shape as values.
    """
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
        order = max(
            y.size // norm_window(chans_per_fit, name="chans_per_fit"), 0
        )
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
    """Fits a least-squares polynomial with one round of outlier clipping.

    The order is ``nchans // chans_per_fit``, fitted on a scaled channel axis
    for conditioning.

    Args:
        values: A 1-D array, or a 2-D array of lanes.
        chans_per_fit: The number of channels per polynomial order.
        clip: Refit without points more than this many normal-scaled MADs from
            the median residual; None disables the refit.
        mask: Points to exclude (True = bad), or None.

    Returns:
        The fit, a float64 array of the same shape as values.
    """
    return _per_lane(
        values,
        mask,
        _clipped(
            lambda c, v, k: np.polynomial.Polynomial.fit(c, v, k),
            chans_per_fit,
            clip,
        ),
    )


def cheb(
    values, chans_per_fit: int = 100, *, clip: float | None = 6.0, mask=None
) -> np.ndarray:
    """Fits a Chebyshev series with one round of outlier clipping.

    Like :func:`poly`, but better conditioned at high orders.

    Args:
        values: A 1-D array, or a 2-D array of lanes.
        chans_per_fit: The number of channels per order of the series.
        clip: Refit without points more than this many normal-scaled MADs from
            the median residual; None disables the refit.
        mask: Points to exclude (True = bad), or None.

    Returns:
        The fit, a float64 array of the same shape as values.
    """
    return _per_lane(
        values,
        mask,
        _clipped(
            lambda c, v, k: np.polynomial.Chebyshev.fit(c, v, k),
            chans_per_fit,
            clip,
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
    """Fits an arPLS baseline.

    Asymmetrically reweighted penalized least squares: repeatedly solves
    ``(W + lam D'D) z = W y`` (``D`` = second differences) and reweights with a
    logistic function of the negative residuals, which lets the fit pass under
    peaks (RFI) but through noise.

    The pentadiagonal systems are solved by banded Cholesky in O(n), rows in
    parallel, in float64. Excluded points have weight 0 throughout and do not
    enter the residual statistics.

    References: S.-J. Baek et al. 2015, Analyst 140, 250; used for RFI by Q.
    Zeng et al. 2021, MNRAS 500, 2969.

    Args:
        values: A 1-D array, or a 2-D array of lanes.
        lam: The smoothness; larger values give a smoother baseline.
        ratio: Stop when the weights change by less than this (relative norm).
        itermax: The maximum number of solves.
        mask: Points to exclude (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        The fit, a float64 array of the same shape as values.

    Raises:
        ValueError: If values is not 1-D or 2-D, or lam or itermax is not
            positive.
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
    """Returns the knots of an interpolating spline on [0, n].

    As ``scipy.interpolate.splrep`` with ``s=0``, for nknots equally spaced
    sites: the end sites repeated ``k + 1`` times, and the interior sites
    ``x[2:-2]`` (not-a-knot).
    """
    x = np.linspace(0.0, float(n), nknots)
    return np.concatenate(
        [
            [x[0]] * (k + 1),
            x[(k + 1) // 2 : nknots - (k + 1) // 2],
            [x[-1]] * (k + 1),
        ]
    )


def bspline_basis(x, t, k: int = 3) -> np.ndarray:
    """Evaluates a B-spline basis with the Cox-de Boor recursion.

    Args:
        x: The points to evaluate at. The right end of the knot span belongs to
            the last interval.
        t: The knot vector.
        k: The degree of the splines.

    Returns:
        The matrix ``B[i, j] = B_{j,k}(x[i])``, with ``len(t) - k - 1`` columns.
    """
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


@lru_cache(maxsize=1)  # every lane of a call shares it
def _bspline_design(n: int, nknots: int) -> np.ndarray:
    """Returns the design matrix of n channels: a constant and the basis."""
    x = np.arange(n, dtype=np.float64)
    basis = bspline_basis(x, _knot_vector(n, nknots))
    return np.column_stack([np.ones(n), basis])


def bspline(
    values,
    chans_per_fit: int = 100,
    *,
    epsilon: float = 1.35,
    alpha: float = 1e-4,
    max_iter: int = 100,
    mask=None,
) -> np.ndarray:
    """Fits a robust cubic B-spline.

    The spline has ``nchans // chans_per_fit`` (at least 4) equally spaced
    knots. Its coefficients are fitted with a Huber loss by iteratively
    reweighted least squares.

    Args:
        values: A 1-D array, or a 2-D array of lanes.
        chans_per_fit: The number of channels per knot.
        epsilon: Where the Huber loss becomes linear, in units of a robust
            residual scale that is re-estimated from the MAD at each step.
        alpha: A small ridge penalty on the coefficients.
        max_iter: The maximum number of reweighting steps.
        mask: Points to exclude (True = bad), or None.

    Returns:
        The fit, a float64 array of the same shape as values.
    """

    def run(y, ok):
        n = y.size
        nk = max(n // norm_window(chans_per_fit, name="chans_per_fit"), 4)
        design = _bspline_design(n, nk)
        x, yy = design[ok], y[ok]
        ridge = np.full(x.shape[1], float(alpha))
        ridge[0] = 0.0
        w = np.ones(yy.size)
        coef = np.zeros(x.shape[1])
        for _ in range(int(max_iter)):
            sw = np.sqrt(w)
            a = x * sw[:, None]
            new = np.linalg.lstsq(
                a.T @ a + np.diag(ridge), a.T @ (sw * yy), rcond=None
            )[0]
            r = yy - x @ new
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
    values,
    method: str | Callable[..., np.ndarray] = "median",
    *,
    mask=None,
    **kwargs,
) -> np.ndarray:
    """Fits values with a method given by name.

    Args:
        values: A 1-D array, or a 2-D array of lanes.
        method: A key of :data:`METHODS`, or a callable that takes
            ``(values, mask=...)``.
        mask: Points to exclude (True = bad), or None.
        **kwargs: Further arguments for the method.

    Returns:
        The fit, a float64 array of the same shape as values.

    Raises:
        ValueError: If the method is unknown.
    """
    if callable(method):
        return np.asarray(method(values, mask=mask, **kwargs), dtype=np.float64)
    try:
        f = METHODS[method]
    except KeyError:
        raise ValueError(
            f"unknown method {method!r}; available: {sorted(METHODS)}"
        ) from None
    return f(values, mask=mask, **kwargs)
