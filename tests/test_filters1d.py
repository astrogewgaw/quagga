"""Running median/mean, correlate1d and Savitzky–Golay vs NumPy oracles."""

from __future__ import annotations

import numpy as np
import pytest

from quagga import stats
from reference import numpy_ref as ref
from synth import DynSpec

DTYPES = [np.uint8, np.uint16, np.float32]
MODES = ["reflect", "mirror", "nearest", "constant", "wrap"]


def make(shape, dtype, seed=0, nan_frac=0.0):
    spec = DynSpec.noise(*shape, seed=seed)
    if nan_frac and np.dtype(dtype).kind == "f":
        spec.nans(nan_frac)
    return spec.to_dtype(dtype)


def assert_close(a, b, rtol=1e-6, atol=1e-5):
    np.testing.assert_allclose(np.asarray(a, np.float64), np.asarray(b, np.float64),
                               rtol=rtol, atol=atol, equal_nan=True)


# ------------------------------------------------------------ running median
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("window", [1, 2, 5, 8])
def test_running_median(dtype, axis, mode, window):
    x = make((61, 23), dtype)
    got = stats.running_median(x, window, axis, mode=mode, cval=3.0)
    assert got.dtype == np.float32
    assert_close(got, ref.running_median(x, window, axis, mode, 3.0))


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("axis", [0, 1])
def test_running_median_masked_and_nan(dtype, axis):
    x = make((80, 40), dtype, nan_frac=0.05)
    mask = np.random.default_rng(2).random(x.shape) < 0.2
    got = stats.running_median(x, 7, axis, mask=mask)
    assert_close(got, ref.running_median(x, 7, axis, "reflect", mask=mask))


def test_running_median_window_larger_than_data():
    x = make((5, 4), np.float32)
    for mode in MODES:
        assert_close(stats.running_median(x, 13, 0, mode=mode),
                     ref.running_median(x, 13, 0, mode))


def test_running_median_uint8_constant_noninteger_cval_falls_back():
    x = make((30, 3), np.uint8)
    got = stats.running_median(x, 9, 0, mode="constant", cval=2.5)
    assert_close(got, ref.running_median(x, 9, 0, "constant", 2.5))


def test_running_median_thread_invariant():
    x = make((3000, 300), np.uint8)
    np.testing.assert_array_equal(stats.running_median(x, 31, 0, nthreads=1),
                                  stats.running_median(x, 31, 0, nthreads=5))


# -------------------------------------------------------------- running mean
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("window", [1, 4, 9])
def test_running_mean(simd_target, dtype, axis, mode, window):
    x = make((300, 600), dtype)
    got = stats.running_mean(x, window, axis, mode=mode, cval=-1.0)
    assert_close(got, ref.running_mean(x, window, axis, mode, -1.0), 1e-5, 1e-3)


@pytest.mark.parametrize("axis", [0, 1])
def test_running_mean_masked_and_nan(axis):
    x = make((90, 70), np.float32, nan_frac=0.05)
    mask = np.random.default_rng(5).random(x.shape) < 0.3
    got = stats.running_mean(x, 5, axis, mask=mask)
    assert_close(got, ref.running_mean(x, 5, axis, "reflect", mask=mask), 1e-5, 1e-5)


# --------------------------------------------------------------- correlate1d
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("nw", [1, 2, 7])
def test_correlate1d(simd_target, dtype, axis, mode, nw):
    x = make((300, 530), dtype)
    w = np.random.default_rng(nw).standard_normal(nw)
    got = stats.correlate1d(x, w, axis, mode=mode, cval=2.0)
    scale = np.abs(x.astype(np.float64)).max() * np.abs(w).sum()
    assert_close(got, ref.correlate1d(x, w, axis, mode, 2.0), 1e-5, 1e-6 * scale)


def test_correlate1d_thread_invariant():
    x = make((2000, 900), np.float32)
    w = np.ones(5) / 5
    for axis in (0, 1):
        np.testing.assert_array_equal(stats.correlate1d(x, w, axis, nthreads=1),
                                      stats.correlate1d(x, w, axis, nthreads=6))


# ------------------------------------------------------------ Savitzky–Golay
@pytest.mark.parametrize("window,polyorder,deriv", [(5, 2, 0), (11, 3, 0), (7, 4, 1),
                                                    (9, 2, 2), (4, 2, 0), (3, 0, 0)])
def test_savgol_coeffs(window, polyorder, deriv):
    assert_close(stats.savgol_coeffs(window, polyorder, deriv, delta=0.5),
                 ref.savgol_coeffs(window, polyorder, deriv, 0.5), 1e-9, 1e-11)


def test_savgol_preserves_polynomials():
    t = np.arange(200, dtype=np.float64)
    poly = (0.01 * t**2 - 0.5 * t + 3)[:, None].repeat(3, axis=1).astype(np.float32)
    out = stats.savgol_filter(poly, 9, 2, axis=0, mode="nearest")
    assert_close(out[10:-10], poly[10:-10], 1e-5, 1e-3)


def test_savgol_validation():
    with pytest.raises(ValueError):
        stats.savgol_coeffs(5, 5)
    with pytest.raises(ValueError):
        stats.running_median(np.zeros((3, 3), np.float32), 0)
    with pytest.raises(ValueError):
        stats.running_median(np.zeros((3, 3), np.float32), 3, mode="interp")
