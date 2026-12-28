"""Phase 1 primitives vs scipy / jess. Local only (marker ``reference``)."""

from __future__ import annotations

import numpy as np
import pytest
from synth import DynSpec

from quagga import clean, masks, stats

pytestmark = pytest.mark.reference

scipy_stats = pytest.importorskip("scipy.stats")
ndimage = pytest.importorskip("scipy.ndimage")
signal = pytest.importorskip("scipy.signal")

MODES = ["reflect", "mirror", "nearest", "constant", "wrap"]


def data(dtype=np.float32, shape=(400, 96), seed=0):
    return DynSpec.noise(*shape, seed=seed).to_dtype(dtype)


def close(a, b, rtol=1e-6, atol=1e-5):
    np.testing.assert_allclose(
        np.asarray(a, np.float64),
        np.asarray(b, np.float64),
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )


@pytest.mark.parametrize("axis", [0, 1])
def test_skew_kurtosis_vs_scipy(axis):
    x = data()
    m = stats.moments(x, axis)
    xf = x.astype(np.float64)
    close(m.skew, scipy_stats.skew(xf, axis=axis, bias=True), 1e-7, 1e-9)
    close(
        m.kurt,
        scipy_stats.kurtosis(xf, axis=axis, bias=True, fisher=True),
        1e-7,
        1e-9,
    )


@pytest.mark.parametrize("axis", [0, 1])
def test_mad_iqr_vs_scipy(axis):
    x = data(np.uint8)
    close(
        stats.mad(x, axis, scale="normal"),
        scipy_stats.median_abs_deviation(x, axis=axis, scale="normal"),
        1e-12,
        1e-12,
    )
    close(stats.iqr(x, axis), scipy_stats.iqr(x, axis=axis), 1e-12, 1e-12)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("window", [1, 3, 9, 31])
def test_running_median_vs_ndimage(dtype, axis, mode, window):
    x = data(dtype)
    size = (window, 1) if axis == 0 else (1, window)
    expected = ndimage.median_filter(
        x.astype(np.float32), size=size, mode=mode, cval=4.0
    )
    close(stats.running_median(x, window, axis, mode=mode, cval=4.0), expected)


def test_running_median_vs_medfilt():
    x = data(np.float32)
    close(
        stats.running_median(x, 7, 0, mode="constant", cval=0.0),
        signal.medfilt(x, kernel_size=(7, 1)),
    )


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("window", [1, 4, 15])
def test_running_mean_vs_uniform_filter1d(axis, mode, window):
    x = data(np.float32)
    expected = ndimage.uniform_filter1d(
        x.astype(np.float64), window, axis=axis, mode=mode, cval=1.5
    )
    close(
        stats.running_mean(x, window, axis, mode=mode, cval=1.5),
        expected,
        1e-5,
        1e-5,
    )


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("mode", MODES)
def test_correlate1d_vs_ndimage(axis, mode):
    x = data(np.float32)
    w = np.array([0.1, -0.4, 1.0, 0.3, 0.2, -0.05])
    expected = ndimage.correlate1d(
        x.astype(np.float64), w, axis=axis, mode=mode, cval=0.7
    )
    close(
        stats.correlate1d(x, w, axis, mode=mode, cval=0.7), expected, 1e-5, 1e-5
    )


@pytest.mark.parametrize(
    "window,polyorder,deriv",
    [(5, 2, 0), (11, 3, 0), (7, 4, 1), (9, 2, 2), (6, 2, 0)],
)
def test_savgol_coeffs_vs_scipy(window, polyorder, deriv):
    # quagga evaluates the fit at offset window // 2 (the output sample), which
    # for even windows differs from scipy's default half-sample centre.
    close(
        stats.savgol_coeffs(window, polyorder, deriv, 0.25),
        signal.savgol_coeffs(
            window, polyorder, deriv, 0.25, pos=window // 2, use="dot"
        ),
        1e-9,
        1e-11,
    )


@pytest.mark.parametrize("mode", ["mirror", "nearest", "constant", "wrap"])
@pytest.mark.parametrize("axis", [0, 1])
def test_savgol_filter_vs_scipy(mode, axis):
    x = data(np.float32)
    expected = signal.savgol_filter(
        x.astype(np.float64), 11, 3, axis=axis, mode=mode
    )
    close(stats.savgol_filter(x, 11, 3, axis, mode=mode), expected, 1e-5, 1e-4)


@pytest.mark.parametrize("size", [(3, 3), (1, 5), (4, 1), (2, 2), (5, 6)])
def test_dilate_vs_scipy(size):
    m = np.random.default_rng(1).random((80, 60)) < 0.03
    expected = ndimage.binary_dilation(m, structure=np.ones(size, bool))
    np.testing.assert_array_equal(masks.dilate(m, size), expected)


# ------------------------------------------------------------------ jess
jess_calc = pytest.importorskip("jess.calculators")


@pytest.mark.parametrize("axis", [0, 1])
def test_decimate_vs_jess(axis):
    x = data(np.float32, shape=(256, 64))
    close(
        stats.decimate(x, 4, axis, op="mean"),
        jess_calc.mean(x, 4, axis=axis),
        1e-6,
        1e-6,
    )
    close(
        stats.decimate(x, 4, axis, op="sum"),
        jess_calc.accumulate(x, 4, axis=axis),
        1e-6,
        1e-4,
    )


def test_to_dtype_vs_jess():
    x = (np.random.default_rng(2).standard_normal((50, 40)) * 100 + 128).astype(
        np.float32
    )
    x[0, :4] = [0.5, 1.5, 2.5, 255.5]
    np.testing.assert_array_equal(
        clean.to_dtype(x, np.uint8), jess_calc.to_dtype(x.copy(), np.uint8)
    )


def test_gaussian_filter_vs_jess():
    st = pytest.importorskip("jess._sumthreshold_utils")
    x = data(np.float32, shape=(200, 128)).astype(np.float64)
    mask = np.random.default_rng(4).random(x.shape) < 0.05
    expected = st.gaussian_filter(
        x, mask, kernel_m=40, kernel_n=20, sigma_m=0.5, sigma_n=0.5
    )
    # jess is time-major; quagga takes (nchans, nsamples), (freq, time).
    got = stats.gaussian_filter(
        x.T.astype(np.float32), (0.5, 0.5), size=(40, 20), mask=mask.T
    ).T
    close(got, expected, 1e-5, 1e-5)
