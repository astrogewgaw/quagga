"""Phase 4 (Gaussianity tests, channel statistics, median fitter) vs jess and
scipy. Local only (marker ``reference``)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from quagga import channels as ch
from quagga import fitters, gaussianity as g
from synth import DynSpec

pytestmark = pytest.mark.reference

scipy_stats = pytest.importorskip("scipy.stats")
ndimage = pytest.importorskip("scipy.ndimage")
jg = pytest.importorskip("jess.JESS_filters_generic")
jf = pytest.importorskip("jess.JESS_filters")
jfit = pytest.importorskip("jess.fitters")
jcm = pytest.importorskip("jess.channel_masks")


def data(dtype, shape=(8192, 512), seed=1):
    s = DynSpec.noise(*shape, seed=seed, mean=100, std=10,
                      bandpass=np.linspace(0.5, 1.5, shape[1]))
    s.narrowband([50, 51], amplitude=3).impulse([100, 101, shape[0] * 3 // 8])
    s.narrowband([shape[1] * 3 // 5], amplitude=1, samples=slice(0, 500))
    return s.to_dtype(dtype)


@pytest.mark.parametrize("size", [2, 19, 40, 41])
@pytest.mark.parametrize("mode", ["mirror", "reflect", "nearest", "wrap"])
def test_median_filter_vs_ndimage(size, mode):
    v = np.random.default_rng(size).normal(size=777)
    np.testing.assert_array_equal(fitters.median_filter_1d(v, size, mode),
                                  ndimage.median_filter(v, size=size, mode=mode))


def test_median_fitter_vs_jess():
    v = np.random.default_rng(0).normal(size=4096).cumsum()
    for k in (19, 40):
        np.testing.assert_array_equal(fitters.median_fitter(v, k),
                                      jfit.median_fitter(v, chans_per_fit=k))


@pytest.mark.parametrize("winsorize", [None, (5, 40), (1.0, 20)])
def test_skew_kurtosis_vs_jess(winsorize):
    x = data(np.uint8)
    x[:, 70] = np.clip(x[:, 70].astype(int) * 2 - 100, 0, 255).astype(np.uint8)
    sk, ku, limits = jg.calculate_skew_and_kurtosis(x, 1024, None, winsorize)
    bs = g.skew_kurtosis(x, 1024, winsorize=winsorize)
    np.testing.assert_array_equal(bs.limits, limits)
    np.testing.assert_allclose(bs.skew, sk, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(bs.kurtosis, ku, rtol=1e-9, atol=1e-12)


def test_z_scores_vs_scipy():
    rng = np.random.default_rng(2)
    x = rng.standard_t(8, size=(1000, 300))
    sk = scipy_stats.skew(x, axis=0)
    ku = scipy_stats.kurtosis(x, axis=0)
    np.testing.assert_allclose(g.skew_z(sk, 1000), scipy_stats.skewtest(x, axis=0).statistic,
                               rtol=1e-10)
    np.testing.assert_allclose(g.kurtosis_z(ku, 1000),
                               scipy_stats.kurtosistest(x, axis=0).statistic, rtol=1e-10)


@pytest.mark.parametrize("name", ["dagostino", "jarque_bera", "kurtosis_and_skew"])
@pytest.mark.parametrize("detrend", [None, 40])
def test_masks_vs_jess(name, detrend):
    if name == "kurtosis_and_skew" and detrend is not None:
        pytest.skip("jess detrends the kurtosis with a fixed 19-channel fitter")
    x = data(np.uint8)
    jd = None if detrend is None else (jfit.median_fitter, detrend)
    qd = None if detrend is None else ("median", detrend)
    expected = getattr(jg, name)(x, 1024, detrend=jd).mask
    got = getattr(g, name)(x, 1024, detrend=qd)
    np.testing.assert_array_equal(got, expected)


def test_central_limit_masker_vs_jess():
    v = np.random.default_rng(3).normal(size=(16, 1500))
    v[5, 100] = 30
    v[7, 1200] = -30
    for lower in (True, False):
        np.testing.assert_array_equal(
            g.central_limit_masker(v, 64, sigma=5, chans_per_subband=512, remove_lower=lower),
            jf.central_limit_masker(v, 64, sigma=5, chans_per_subband=512,
                                    remove_lower=lower))


STATS = ["98-2", "91-9", "90-10", "75-25", "mad", "stand-dev", "mean", "midhing", "trimean",
         "skew", "kurtosis", "d'angostino", "jarque-bera", "shannon-entropy"]


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("stat", STATS)
def test_channel_stat_vs_jess(dtype, stat):
    x = data(dtype, shape=(4096, 256))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = jcm.stat_test(x, stat)
    got = ch.channel_stat(x, stat)
    # jess computes float32 moments in float32; quagga accumulates in double.
    rtol = 1e-9 if dtype == np.uint8 else 2e-3
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("test", ["mean", "stand-dev", "kurtosis", "75-25",
                                  ("stand-dev", "75-25")])
def test_channel_masker_vs_jess(dtype, test):
    x = data(dtype, shape=(4096, 512))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = jcm.channel_masker(x, test, sigma=4)
    np.testing.assert_array_equal(ch.channel_masker(x, test, sigma=4), expected)


def test_filter_weights_vs_jess():
    x = data(np.float32, shape=(1024, 512))
    x[:, :40] *= np.linspace(0, 1, 40, dtype=np.float32) ** 4
    for sigma in (0, 30):
        np.testing.assert_allclose(ch.filter_weights(x, smooth_sigma=sigma),
                                   jf.filter_weights(x, smooth_sigma=sigma), atol=1e-12)


def test_gaussian_filter1d_vs_ndimage():
    v = (np.random.default_rng(4).random(300) > 0.3).astype(float)
    for sigma in (1.0, 5.0, 30.0, 200.0):
        np.testing.assert_allclose(ch._gaussian_filter1d(v, sigma),
                                   ndimage.gaussian_filter1d(v, sigma), atol=1e-12)
