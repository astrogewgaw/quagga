"""Phase 6: bandpass fitters (arPLS, B-spline, polynomial, Chebyshev), the
fitter-based MAD filter and ArPLS-SumThreshold — vs NumPy oracles and on
synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from quagga import fitters, mad, sumthreshold as st
from reference import numpy_ref as ref
from synth import DynSpec


# -------------------------------------------------------------------- arPLS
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
            wn = np.where(fixed, 0.0, 1.0 / (1 + np.exp(2 * (r - (2 * s - m)) / s)))
        if np.linalg.norm(w - wn) / np.linalg.norm(w) < ratio:
            break
        w = wn
    return z


def peaked(n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    base = 100 + 20 * np.sin(6 * x)
    y = base + rng.normal(0, 1, n)
    y[n // 3:n // 3 + max(1, n // 40)] += 30
    y[2 * n // 3] += 80
    return y, base


@pytest.mark.parametrize("n", [3, 4, 5, 17, 300])
@pytest.mark.parametrize("lam", [1.0, 1e3, 1e5])
def test_arpls_matches_dense_oracle(n, lam):
    y, _ = peaked(n, seed=n)
    np.testing.assert_allclose(fitters.arpls(y, lam), arpls_oracle(y, lam), rtol=1e-8,
                               atol=1e-8)


def test_arpls_mask_nan_batch_threads():
    y, _ = peaked(200)
    mask = np.zeros(200, bool)
    mask[50:60] = True
    np.testing.assert_allclose(fitters.arpls(y, 1e3, mask=mask), arpls_oracle(y, 1e3, mask=mask),
                               rtol=1e-8, atol=1e-8)
    yn = y.copy()
    yn[50:60] = np.nan
    np.testing.assert_allclose(fitters.arpls(yn, 1e3), fitters.arpls(y, 1e3, mask=mask),
                               rtol=1e-12)
    batch = np.stack([peaked(200, seed=s)[0] for s in range(37)])
    z1 = fitters.arpls(batch, 1e4, nthreads=1)
    for k in (0, 17, 36):
        np.testing.assert_allclose(z1[k], fitters.arpls(batch[k], 1e4), rtol=1e-12)
    np.testing.assert_array_equal(fitters.arpls(batch, 1e4, nthreads=4), z1)
    # No weighted points: singular, NaN.
    assert np.isnan(fitters.arpls(y[:5], 10.0, mask=np.ones(5, bool))).all()
    assert np.isnan(fitters.arpls(np.full(7, np.nan), 1e3)).all()
    with pytest.raises(ValueError):
        fitters.arpls(y, 0.0)


def test_arpls_fitter_follows_baseline():
    y, base = peaked(4096)
    fit = fitters.arpls_fitter(y, lam=1e5)
    assert np.abs(fit - base).max() < 2.0  # passes under the peaks
    assert fitters.get_fitter("arpls") is fitters.arpls_fitter
    np.testing.assert_array_equal(fitters.arpls_fitter(y, chans_per_fit=50), fitters.arpls(y))


# ----------------------------------------------------------------- B-spline
def bspline_scalar(xv, t, k, j):
    """Direct Cox–de Boor for one basis function at one point."""
    if k == 0:
        last = t[j + 1] == t[-1] and t[j] < t[j + 1] and xv == t[-1]
        return 1.0 if (t[j] <= xv < t[j + 1]) or last else 0.0
    out = 0.0
    if t[j + k] > t[j]:
        out += (xv - t[j]) / (t[j + k] - t[j]) * bspline_scalar(xv, t, k - 1, j)
    if t[j + k + 1] > t[j + 1]:
        out += (t[j + k + 1] - xv) / (t[j + k + 1] - t[j + 1]) * bspline_scalar(xv, t, k - 1,
                                                                                 j + 1)
    return out


@pytest.mark.parametrize("nk", [4, 5, 9])
def test_bspline_basis(nk):
    t = fitters._knot_vector(50, nk)
    assert len(t) == nk + 4
    x = np.linspace(0, 50, 37)
    b = fitters.bspline_basis(x, t)
    assert b.shape == (37, nk)
    np.testing.assert_allclose(b.sum(axis=1), 1.0, atol=1e-12)
    for i in (0, 5, 36):
        for j in range(nk):
            assert b[i, j] == pytest.approx(bspline_scalar(x[i], t, 3, j), abs=1e-12)


def test_bspline_fitter_is_robust():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, 4096)
    base = 100 + 20 * np.sin(6 * x)
    y = base + rng.normal(0, 1, 4096)
    for c in (300, 1200, 2500, 3900):  # narrow RFI spikes (narrower than a knot)
        y[c:c + 8] += 40
    fit = fitters.bspline_fitter(y, 100)
    assert np.abs(fit - base).max() < 1.0
    smooth = 50 + np.linspace(0, 1, 500) ** 2 * 10
    np.testing.assert_allclose(fitters.bspline_fitter(smooth, 50, alpha=0.0), smooth, atol=1e-6)
    m = np.zeros(4096, bool)
    m[1000:1100] = True
    yy = y.copy()
    yy[1000:1100] = 1e6
    assert np.abs(fitters.bspline_fitter(yy, 100, mask=m) - base).max() < 1.0
    assert fitters.get_fitter("bspline") is fitters.bspline_fitter


# ------------------------------------------------------- poly / Chebyshev
@pytest.mark.parametrize("name", ["poly", "cheb"])
def test_polynomial_fitters(name):
    fit_fn = fitters.get_fitter(name)
    x = np.arange(1000.0)
    curve = 5 + 1e-3 * x - 2e-6 * x**2
    np.testing.assert_allclose(fit_fn(curve, 300), curve, atol=1e-8)
    noisy = curve + np.random.default_rng(0).normal(0, 0.01, 1000)
    noisy[[100, 101, 500]] += 10
    assert np.abs(fit_fn(noisy, 300) - curve).max() < 0.01
    # Fewer channels than chans_per_fit: a constant (order 0).
    np.testing.assert_allclose(fit_fn(np.full(10, 3.0), 50), 3.0)


# ---------------------------------------------------------------- mad_spectra
def oracle_mad_spectra(x, cps, sigma, cpf):
    xf = x.astype(np.float64)
    out = xf.copy()
    flags = np.zeros(x.shape, bool)
    limits = mad.subband_limits(x.shape[1], cps)
    for c0, c1 in zip(limits[:-1], limits[1:]):
        sub = xf[:, c0:c1]
        fit = fitters.poly_fitter(np.median(sub, axis=0), cpf)
        d = sub - fit
        med = np.median(d, axis=1)
        cut = sigma * np.median(np.abs(d - med[:, None]), axis=1) * 1.482602218505602
        fl = np.abs(d - med[:, None]) > cut[:, None]
        clean_med = np.array([np.median(sub[~fl[:, j], j]) if (~fl[:, j]).any() else fit[j]
                              for j in range(c1 - c0)])
        clean = fitters.poly_fitter(clean_med, cpf)
        out[:, c0:c1] = np.where(fl, clean, sub)
        flags[:, c0:c1] = fl
    return out, flags


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_mad_spectra_matches_oracle(dtype):
    s = DynSpec.noise(300, 200, seed=2, mean=100, std=10, bandpass=np.linspace(0.5, 1.5, 200))
    s.narrowband([50], amplitude=5, samples=slice(0, 100)).impulse([100])
    x = s.to_dtype(dtype)
    got = mad.mad_spectra(x, 64, 3.0, chans_per_fit=20)
    exp_data, exp_flags = oracle_mad_spectra(x, 64, 3.0, 20)
    np.testing.assert_array_equal(got.mask, exp_flags)
    if dtype == np.uint8:
        np.testing.assert_array_equal(got.data, ref.to_int(exp_data, np.uint8))
    else:
        np.testing.assert_allclose(got.data, exp_data, rtol=1e-6)
    f = mad.mad_spectra(x, 64, 3.0, chans_per_fit=20, return_same_dtype=False)
    assert f.data.dtype == np.float32


def test_mad_spectra_keeps_bandpass_and_mask():
    bp = np.linspace(0.5, 1.5, 512)
    s = DynSpec.noise(1024, 512, seed=3, mean=100, std=5, bandpass=bp)
    s.impulse([200, 201], amplitude=10).narrowband([100], amplitude=8, samples=slice(0, 300))
    x = s.to_dtype(np.float32) * bp.astype(np.float32)
    res = mad.mad_spectra(x)
    # Narrowband RFI is an outlier within each spectrum; a broadband impulse
    # shifts the whole spectrum, so per-sample MAD does not see it.
    assert res.mask[:300, 100].mean() > 0.9 and res.mask[200].mean() < 0.05
    # The bandpass shape survives (unlike mad_spectra_flat).
    np.testing.assert_allclose(np.median(res.data, 0), np.median(x, 0), rtol=0.05)
    m = np.zeros(x.shape, bool)
    m[:, 7] = True
    masked = mad.mad_spectra(x, mask=m)
    assert masked.mask[:, 7].all()
    assert np.allclose(masked.data[:, 7], masked.data[0, 7])  # replaced by the clean fit


# ------------------------------------------------------------ ArPLS-ST
def test_ksigma():
    rng = np.random.default_rng(4)
    for sd in (0.01, 1.0, 50.0):
        v = rng.normal(3, sd, 200_000)
        v[:2000] += 20 * sd  # outliers barely move it
        assert st.ksigma(v) == pytest.approx(sd, rel=0.03)
    assert np.isnan(st.ksigma([np.nan]))


@pytest.mark.parametrize("shape", [(300,), (120, 90)])
def test_arpls_sumthreshold_matches_oracle(shape):
    rng = np.random.default_rng(5)
    x = rng.normal(size=shape)
    x[rng.random(shape) < 0.03] += 3
    got = st._arpls_sumthreshold(x, 2.5, 6, 0)
    v = x[:, None] if x.ndim == 1 else x
    m = np.zeros(v.shape, bool)
    for k in range(1, 6):
        w, chi = 2 ** (k - 1), 2.5 / 1.5 ** np.log2(k)
        if w == 1:
            m |= v >= chi
            continue
        if v.shape[1] != 1:
            m = ref.sumthreshold_pass(v, m, 1, w, chi, skip_last=True)
        m = ref.sumthreshold_pass(v, m, 0, w, chi, skip_last=True)
    np.testing.assert_array_equal(got, m[:, 0] if x.ndim == 1 else m)


def test_arpls_st_finds_rfi():
    bp = 1 + 0.3 * np.sin(np.linspace(0, 5, 512))
    s = DynSpec.noise(2048, 512, seed=6, mean=100, std=5, bandpass=bp)
    s.narrowband([100, 101], amplitude=4)
    s.narrowband([300], amplitude=3, samples=slice(500, 900))
    s.impulse([1000], amplitude=6)
    x = s.to_dtype(np.float32)
    m = st.arpls_st(x)
    assert m[:, [100, 101]].all()                  # band RFI: whole channels
    assert m[500:900, 300].mean() > 0.9            # blob
    assert m[1000].mean() > 0.9                    # broadband burst
    assert m.mean() < 0.15
