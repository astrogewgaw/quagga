"""Algorithm cores vs upstream packages (scipy, jess, iqrm). Local only
(marker ``reference``).

quagga is not an emulation of these packages; these tests check the shared
mathematical building blocks. jess is time-major, so its inputs are the
transposes of quagga's (nchans, nsamples) arrays.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pytest
from synth import DynSpec

from quagga import bandpass, clean, flag, stats

pytestmark = pytest.mark.reference

scipy_stats = pytest.importorskip("scipy.stats")
interp = pytest.importorskip("scipy.interpolate")


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    logging.disable(logging.NOTSET)


# ---------------------------------------------------------------- scipy
def test_gaussianity_z_scores_vs_scipy():
    x = np.random.default_rng(0).gamma(4.0, size=(1000, 40))
    sk = scipy_stats.skew(x, axis=0)
    ku = scipy_stats.kurtosis(x, axis=0)
    np.testing.assert_allclose(
        flag._skew_z(sk, 1000),
        scipy_stats.skewtest(x, axis=0).statistic,
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        flag._kurtosis_z(ku, 1000),
        scipy_stats.kurtosistest(x, axis=0).statistic,
        rtol=1e-10,
    )


def test_dagostino_stat_vs_scipy_normaltest():
    x = DynSpec.noise(40, 3000, seed=1).to_dtype(np.float32)
    x[5] = np.random.default_rng(2).exponential(size=3000)
    mo = stats.moments(x)
    got = np.sqrt(
        flag._skew_z(mo.skew, mo.n) ** 2 + flag._kurtosis_z(mo.kurt, mo.n) ** 2
    )
    expected = np.sqrt(
        scipy_stats.normaltest(x.astype(np.float64), axis=1).statistic
    )
    np.testing.assert_allclose(got, expected, rtol=1e-6)
    assert flag.channels(x, "dagostino", side="high")[5].all()


def test_bspline_basis_vs_scipy():
    for n, nk in ((1000, 10), (4096, 40), (37, 4)):
        t = bandpass._knot_vector(n, nk)
        tt, _, _ = interp.splrep(np.linspace(0, n, nk), np.zeros(nk), k=3)
        np.testing.assert_allclose(t, tt)
        xs = np.arange(n, dtype=float)
        np.testing.assert_allclose(
            bandpass.bspline_basis(xs, t),
            interp.BSpline.design_matrix(xs, t, 3).toarray(),
            atol=1e-14,
        )


# ----------------------------------------------------------------- iqrm
iqrm_ref = pytest.importorskip("iqrm")


@pytest.mark.parametrize("seed", range(100))
def test_iqrm_vs_iqrm(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 600))
    v = rng.normal(1, 0.1, n)
    k = int(rng.integers(0, max(1, n // 8)))
    v[rng.integers(0, n, k)] += rng.exponential(1.0, k)
    if seed % 3 == 0:
        v = np.round(v, 1)
    r = int(rng.integers(1, max(2, n // 3)))
    t = float(rng.uniform(1, 5))
    expected, _ = iqrm_ref.iqrm_mask(v, r, t, ignorechans=[])
    np.testing.assert_array_equal(flag._iqrm(v, r, t), expected)


def test_channels_iqrm_vs_iqrm():
    x = DynSpec.noise(300, 1000, seed=3).narrowband([10, 11, 12], amplitude=3)
    data = x.to_dtype(np.float32)
    data[10:13] *= 1.5
    std = np.sqrt(stats.moments(data).var)
    expected, _ = iqrm_ref.iqrm_mask(std, 30, 3.0, ignorechans=[])
    got = flag.channels(
        data, "std", 3.0, method="iqrm", radius=30, detrend=None
    )[:, 0]
    np.testing.assert_array_equal(got, expected)


# ----------------------------------------------------------------- jess
jfit = pytest.importorskip("jess.fitters")
J = pytest.importorskip("jess.JESS_filters")
su = pytest.importorskip("jess._sumthreshold_utils")


def peaked(n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    y = 100 + 20 * np.sin(6 * x) + rng.normal(0, 1, n)
    y[n // 3 : n // 3 + max(1, n // 50)] += 30
    return y


@pytest.mark.parametrize("n", [4, 50, 512, 4096])
@pytest.mark.parametrize("lam", [1e2, 1e4, 1e5])
def test_arpls_vs_jess(n, lam):
    y = peaked(n, seed=n)
    expected = jfit.arpls_fitter(y, lam=lam, dtype=np.float64)
    np.testing.assert_allclose(
        bandpass.arpls(y, lam), expected, rtol=1e-9, atol=1e-7
    )


@pytest.mark.parametrize("modes", [1, 2, 5])
def test_zero_dm_fourier_vs_jess(modes):
    x = DynSpec.noise(256, 500, seed=4, mean=100, std=5).to_dtype(np.float32)
    expected = J.zero_dm_fft(
        x.T.astype(np.float64), modes_to_zero=modes, return_same_dtype=False
    ).dynamic_spectra
    got = clean.zero_dm(x, method="fourier", modes=modes)
    np.testing.assert_allclose(got, expected.T, atol=2e-3)


@pytest.mark.parametrize("scale", [0.5, 3.0, 100.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ksigma_vs_jess(scale, seed):
    v = np.random.default_rng(seed).normal(5, scale, 20000)
    v[:200] += 10 * scale
    expected, got = su.ksigma(v)[0], flag._ksigma(v)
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


def test_gaussian_background_vs_jess():
    x = DynSpec.noise(128, 200, seed=5).to_dtype(np.float32).astype(np.float64)
    mask = np.random.default_rng(4).random(x.shape) < 0.05
    expected = su.gaussian_filter(
        x.T, mask.T, kernel_m=40, kernel_n=20, sigma_m=7.5, sigma_n=15.0
    )
    got = stats.gaussian_filter(
        x.astype(np.float32), (7.5, 15.0), size=(40, 20), mask=mask
    )
    np.testing.assert_allclose(got, expected.T, atol=1e-4)
