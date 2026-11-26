"""Phase 6 (fitters, mad_spectra, ArPLS-ST) vs jess and scipy. Local only
(marker ``reference``)."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pytest

from quagga import fitters, mad, sumthreshold as st
from synth import DynSpec

pytestmark = pytest.mark.reference

J = pytest.importorskip("jess.JESS_filters")
jfit = pytest.importorskip("jess.fitters")
su = pytest.importorskip("jess._sumthreshold_utils")
interp = pytest.importorskip("scipy.interpolate")


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    logging.disable(logging.NOTSET)


def bandpass(n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    y = 100 + 20 * np.sin(6 * x) + rng.normal(0, 1, n)
    y[n // 3:n // 3 + max(1, n // 50)] += 30
    return y


@pytest.mark.parametrize("n", [4, 50, 512, 4096])
@pytest.mark.parametrize("lam", [1e2, 1e4, 1e5])
def test_arpls_vs_jess(n, lam):
    y = bandpass(n, seed=n)
    expected = jfit.arpls_fitter(y, lam=lam, dtype=np.float64)
    np.testing.assert_allclose(fitters.arpls_fitter(y, lam), expected, rtol=1e-9, atol=1e-7)


def test_bspline_basis_vs_scipy():
    for n, nk in ((1000, 10), (4096, 40), (37, 4)):
        t = fitters._knot_vector(n, nk)
        tt, _, _ = interp.splrep(np.linspace(0, n, nk), np.zeros(nk), k=3)
        np.testing.assert_allclose(t, tt)
        x = np.arange(n, dtype=float)
        np.testing.assert_allclose(fitters.bspline_basis(x, t),
                                   interp.BSpline.design_matrix(x, t, 3).toarray(), atol=1e-14)


@pytest.mark.parametrize("n", [512, 4096])
def test_bspline_vs_jess(n):
    y = bandpass(n)
    expected = jfit.bspline_fitter(y)
    got = fitters.bspline_fitter(y)
    # Same model, different Huber solver (sklearn's joint scale / L-BFGS):
    # close away from the injected bump, within 1 count on it.
    d = np.abs(got - expected)
    bump = slice(n // 3 - n // 25, n // 3 + n // 50 + n // 25)
    assert d.max() < 1.0 and np.delete(d, np.r_[bump]).max() < 0.25


def test_get_fitter_names_vs_jess():
    for name in ("arpls_fitter", "bspline_fitter", "cheb_fitter", "median_fitter",
                 "poly_fitter"):
        assert fitters.get_fitter(name).__name__ == jfit.get_fitter(name).__name__


@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
@pytest.mark.parametrize("fitter", ["poly", "cheb"])
def test_mad_spectra_vs_jess(dtype, fitter):
    s = DynSpec.noise(2048, 1024, seed=1, mean=100, std=10,
                      bandpass=np.linspace(0.5, 1.5, 1024))
    s.impulse([100, 1500]).periodic([300], period=20.0)
    s.narrowband([50, 51], amplitude=5, samples=slice(0, 1000))
    x = s.to_dtype(dtype)
    jfn = jfit.get_fitter(f"{fitter}_fitter")
    kw = {} if dtype == np.uint8 else {"return_same_dtype": False}
    expected = J.mad_spectra(x.copy(), fitter=jfn, **kw)
    got = mad.mad_spectra(x, fitter=fitter, return_same_dtype=dtype == np.uint8)
    np.testing.assert_array_equal(got.mask, expected.mask)
    if dtype == np.uint8:  # jess truncates replacements, quagga rounds
        assert np.abs(got.data.astype(int) - expected.dynamic_spectra.astype(int)).max() <= 1
    else:
        np.testing.assert_allclose(got.data, expected.dynamic_spectra, atol=1e-4)


@pytest.mark.parametrize("scale", [0.5, 3.0, 100.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ksigma_vs_jess(scale, seed):
    v = np.random.default_rng(seed).normal(5, scale, 20000)
    v[:200] += 10 * scale
    expected, got = su.ksigma(v)[0], st.ksigma(v)
    if got == pytest.approx(expected, rel=1e-6):
        return
    # jess's curve_fit starts at sigma = 1 and can stop in a poor local
    # minimum; quagga must then reach a lower least-squares cost.
    med = np.median(v)
    h, edges = np.histogram(v, 50, density=True)
    xc = (edges[1:] + edges[:-1]) / 2

    def cost(sd):
        g = np.exp(-((xc - med) ** 2) / (2 * sd**2)) / (np.sqrt(2 * np.pi) * sd)
        return ((g - h) ** 2).sum()

    assert cost(got) < cost(expected) and got == pytest.approx(scale, rel=0.03)


@pytest.mark.parametrize("shape", [(300,), (200, 150)])
def test_run_sumthreshold_arpls_vs_jess(shape):
    rng = np.random.default_rng(len(shape))
    x = rng.normal(size=shape)
    x[rng.random(shape) < 0.02] += 4
    expected = np.asarray(su.run_sumthreshold_arpls(x.copy(), chi_1=3.0))
    got = st._arpls_sumthreshold(x, 3.0, 8, 0)
    np.testing.assert_array_equal(got, expected.reshape(got.shape))


def jess_arpls_st_fixed(x):
    """jess sum_threasthold_aprls with float64 arPLS and the blob noise level
    taken over the unflagged channels (jess indexes rows by channel)."""
    fm = x.mean(axis=0)
    base = jfit.arpls_fitter(fm, lam=100000, dtype=np.float64)
    diff = fm - base
    line = su.run_sumthreshold_arpls(diff, 2 * su.ksigma(diff))
    li = np.where(line)[0]
    fm[li] = base[li]
    vi = np.where(~line)[0]
    m = su.blob_mitigation(x, fm, line.ravel(), 5 * su.ksigma((x - fm)[:, vi]))
    m[:, li] = True
    return m


@pytest.mark.parametrize("seed", [3, 4])
def test_arpls_st_vs_jess(seed):
    s = DynSpec.noise(2048, 512, seed=seed, mean=100, std=5,
                      bandpass=1 + 0.3 * np.sin(np.linspace(0, 5, 512)))
    s.narrowband([100, 101], amplitude=4)
    s.narrowband([300], amplitude=2, samples=slice(500, 900)).impulse([1000], amplitude=6)
    x = s.to_dtype(np.float32).astype(np.float64)
    np.testing.assert_array_equal(st.arpls_st(x), jess_arpls_st_fixed(x.copy()))
