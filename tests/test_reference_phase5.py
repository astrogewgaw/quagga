"""Phase 5 (FFT filters, iterative MAD) and the polynomial fitters vs jess.
Local only (marker ``reference``)."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pytest

from quagga import fft, fitters, mad
from synth import DynSpec

pytestmark = pytest.mark.reference

J = pytest.importorskip("jess.JESS_filters")
jc = pytest.importorskip("jess.calculators")
jfit = pytest.importorskip("jess.fitters")


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    logging.disable(logging.NOTSET)


def data(dtype, shape=(4096, 512), seed=1):
    s = DynSpec.noise(*shape, seed=seed, mean=100, std=10)
    s.periodic([50, 51, 52], period=32.0).periodic(list(range(200, 260)), period=17.3,
                                                   amplitude=2)
    s.narrowband([shape[1] * 3 // 5])
    return s.to_dtype(dtype)


@pytest.mark.parametrize("n", [100, 256, 4096])
@pytest.mark.parametrize("cpf", [50, 200])
def test_poly_cheb_vs_jess(n, cpf):
    rng = np.random.default_rng(n + cpf)
    bp = np.sin(np.linspace(0, 8, n)) * 10 + 100 + rng.normal(0, 0.3, n)
    bp[n // 3] += 40
    np.testing.assert_allclose(fitters.poly_fitter(bp, cpf),
                               jfit.poly_fitter(bp, chans_per_fit=cpf), rtol=1e-12)
    np.testing.assert_allclose(fitters.cheb_fitter(bp, cpf),
                               jfit.cheb_fitter(bp, chans_per_fit=cpf), rtol=1e-12)


@pytest.mark.parametrize("double", [True, False])
def test_fft_mad_vs_jess_uint8(double):
    x = data(np.uint8)
    expected = J.fft_mad(x.copy())
    got = fft.fft_mad(x, double=double)
    np.testing.assert_array_equal(got.mask, expected.mask)
    diff = got.data.astype(int) - expected.dynamic_spectra.astype(int)
    assert np.abs(diff).max() <= 1 and (diff != 0).mean() < 1e-4


def test_fft_mad_vs_jess_float():
    x = data(np.float32)
    expected = J.fft_mad(x.copy(), return_same_dtype=False, time_median_size=5,
                         chans_per_subband=128, bad_chans=[7, 8])
    got = fft.fft_mad(x, 128, time_median_size=5, bad_chans=[7, 8], double=True,
                      return_same_dtype=False)
    np.testing.assert_array_equal(got.mask, expected.mask)
    np.testing.assert_allclose(got.data, expected.dynamic_spectra, atol=1e-3)


@pytest.mark.parametrize("modes", [1, 2, 5])
def test_zero_dm_fft_vs_jess(modes):
    x = data(np.uint8)
    expected = J.zero_dm_fft(x.copy(), modes_to_zero=modes).dynamic_spectra
    got = fft.zero_dm_fft(x, modes_to_zero=modes, double=True)
    diff = got.astype(int) - expected.astype(int)
    assert np.abs(diff).max() <= 1 and (diff != 0).mean() < 1e-4


@pytest.mark.parametrize("axis", [0, 1])
def test_autocorrelate_vs_jess(axis):
    x = np.random.default_rng(3).normal(size=(999, 300))
    np.testing.assert_allclose(fft.autocorrelate(x, axis), jc.autocorrelate(x, axis=axis),
                               atol=1e-12)


def test_highpass_window_vs_jess():
    for w in (1, 10, 64):
        np.testing.assert_array_equal(fft.highpass_window(w), jc.highpass_window(w))


@pytest.mark.parametrize("nc", [1024, 1000])
def test_iterative_mad_vs_jess(nc):
    s = DynSpec.noise(2048, nc, seed=1, mean=64, std=8)
    s.periodic([50, 51, 52], period=32.0).narrowband([300])
    x = s.to_dtype(np.uint8)
    expected = J.iterative_mad(x.copy(), 4)
    got = mad.iterative_mad(x, 4)
    np.testing.assert_allclose(got.series, expected.dynamic_spectra, atol=1e-4)
    assert got.flagged_fraction * 100 == pytest.approx(expected.percent_masked, rel=1e-3)
