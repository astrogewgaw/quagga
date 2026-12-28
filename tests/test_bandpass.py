"""quagga.bandpass fitters."""

from __future__ import annotations

import numpy as np
import pytest

from quagga import bandpass


def arpls_oracle(y, lam, ratio=0.05, itermax=10, mask=None):
    """Dense float64 arPLS (Baek et al. 2015) with fixed zero weights."""
    n = len(y)
    fixed = np.zeros(n, bool) if mask is None else mask.copy()
    fixed |= np.isnan(y)
    yv = np.where(fixed, 0.0, y)
    d = np.diff(np.eye(n), 2, axis=0)
    h = lam * d.T @ d
    w = np.where(fixed, 0.0, 1.0)
    z = None
    for _ in range(itermax):
        z = np.linalg.solve(np.diag(w) + h, w * yv)
        r = yv - z
        neg = r[(r < 0) & ~fixed]
        if neg.size < 1:
            break
        m, s = neg.mean(), neg.std()
        if not s > 0:
            break
        with np.errstate(over="ignore"):
            wn = np.where(
                fixed, 0.0, 1.0 / (1 + np.exp(2 * (r - (2 * s - m)) / s))
            )
        if np.linalg.norm(w - wn) / np.linalg.norm(w) < ratio:
            break
        w = wn
    return z


def peaked(n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    base = 100 + 20 * np.sin(6 * x)
    y = base + rng.normal(0, 1, n)
    y[n // 3 : n // 3 + max(1, n // 40)] += 30
    y[2 * n // 3] += 80
    return y, base


@pytest.mark.parametrize("n", [3, 4, 5, 17, 300])
@pytest.mark.parametrize("lam", [1.0, 1e3, 1e5])
def test_arpls_matches_dense_oracle(n, lam):
    y, _ = peaked(n, seed=n)
    np.testing.assert_allclose(
        bandpass.arpls(y, lam), arpls_oracle(y, lam), rtol=1e-8, atol=1e-8
    )


def test_arpls_mask_nan_batch_threads():
    y, _ = peaked(200)
    mask = np.zeros(200, bool)
    mask[50:60] = True
    np.testing.assert_allclose(
        bandpass.arpls(y, 1e3, mask=mask),
        arpls_oracle(y, 1e3, mask=mask),
        rtol=1e-8,
        atol=1e-8,
    )
    yn = y.copy()
    yn[50:60] = np.nan
    np.testing.assert_allclose(
        bandpass.arpls(yn, 1e3), bandpass.arpls(y, 1e3, mask=mask), rtol=1e-12
    )
    batch = np.stack([peaked(200, seed=s)[0] for s in range(37)])
    z1 = bandpass.arpls(batch, 1e4, nthreads=1)
    for k in (0, 17, 36):
        np.testing.assert_allclose(
            z1[k], bandpass.arpls(batch[k], 1e4), rtol=1e-12
        )
    np.testing.assert_array_equal(bandpass.arpls(batch, 1e4, nthreads=4), z1)
    assert np.isnan(bandpass.arpls(y[:5], 10.0, mask=np.ones(5, bool))).all()
    with pytest.raises(ValueError):
        bandpass.arpls(y, 0.0)


@pytest.mark.parametrize("method", sorted(bandpass.METHODS))
def test_fitters_follow_baseline_under_rfi(method):
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, 4096)
    base = 100 + 20 * np.sin(6 * x)
    y = base + rng.normal(0, 1, 4096)
    for c in (300, 1200, 2500, 3900):  # narrow RFI spikes
        y[c : c + 8] += 40
    kw = {"lam": 1e5} if method == "arpls" else {}
    fit = bandpass.fit(y, method, **kw)
    tol = {"poly": 2.5, "cheb": 2.5}.get(method, 1.5)
    inner = slice(
        50, -50
    )  # running medians and polynomials are weakest at the ends
    assert np.abs(fit - base)[inner].max() < tol, method
    # 2-D: every row fitted independently.
    two = bandpass.fit(np.stack([y, y + 5]), method, **kw)
    np.testing.assert_allclose(two[1] - two[0], 5, atol=1e-6)
    # Masked points are ignored.
    m = np.zeros(4096, bool)
    m[1000:1100] = True
    yy = y.copy()
    yy[1000:1100] = 1e6
    assert (
        np.abs(bandpass.fit(yy, method, mask=m, **kw) - base)[inner].max()
        < tol + 0.5
    )


def test_polynomial_exact_and_clipping():
    x = np.arange(1000.0)
    curve = 5 + 1e-3 * x - 2e-6 * x**2
    for f in (bandpass.poly, bandpass.cheb):
        np.testing.assert_allclose(f(curve, 300), curve, atol=1e-8)
        noisy = curve + np.random.default_rng(0).normal(0, 0.01, 1000)
        noisy[[100, 101, 500]] += 10
        assert np.abs(f(noisy, 300) - curve).max() < 0.01
        assert np.abs(f(noisy, 300, clip=None) - curve).max() > 0.01
        np.testing.assert_allclose(f(np.full(10, 3.0), 50), 3.0)  # order 0


def test_median_and_fit_dispatch():
    v = np.array([1.0, 9, 2, 3, 100, 4, 5])
    np.testing.assert_allclose(
        bandpass.median(v, 3), [9, 2, 3, 3, 4, 5, 4]
    )  # mirror edges
    np.testing.assert_allclose(
        bandpass.fit(v, "median", width=3), bandpass.median(v, 3)
    )
    np.testing.assert_allclose(
        bandpass.fit(v, lambda a, mask=None: a * 0 + 1), 1.0
    )
    with pytest.raises(ValueError):
        bandpass.fit(v, "nope")
    assert np.isnan(bandpass.poly(np.array([np.nan, np.nan, 1.0]))).all()


def bspline_scalar(xv, t, k, j):
    """Direct Cox–de Boor for one basis function at one point."""
    if k == 0:
        last = t[j + 1] == t[-1] and t[j] < t[j + 1] and xv == t[-1]
        return 1.0 if (t[j] <= xv < t[j + 1]) or last else 0.0
    out = 0.0
    if t[j + k] > t[j]:
        out += (xv - t[j]) / (t[j + k] - t[j]) * bspline_scalar(xv, t, k - 1, j)
    if t[j + k + 1] > t[j + 1]:
        out += (
            (t[j + k + 1] - xv)
            / (t[j + k + 1] - t[j + 1])
            * bspline_scalar(xv, t, k - 1, j + 1)
        )
    return out


@pytest.mark.parametrize("nk", [4, 5, 9])
def test_bspline_basis(nk):
    t = bandpass._knot_vector(50, nk)
    assert len(t) == nk + 4
    x = np.linspace(0, 50, 37)
    b = bandpass.bspline_basis(x, t)
    assert b.shape == (37, nk)
    np.testing.assert_allclose(b.sum(axis=1), 1.0, atol=1e-12)
    for i in (0, 5, 36):
        for j in range(nk):
            assert b[i, j] == pytest.approx(
                bspline_scalar(x[i], t, 3, j), abs=1e-12
            )
