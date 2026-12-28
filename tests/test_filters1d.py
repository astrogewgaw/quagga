"""Running median/mean, correlate1d and Savitzky–Golay vs NumPy oracles."""

from __future__ import annotations

import numpy as np
import pytest
from reference import numpy_ref as ref
from synth import DynSpec

from quagga import stats

DTYPES = [np.uint8, np.uint16, np.float32]
MODES = ["reflect", "mirror", "nearest", "constant", "wrap"]


def make(shape, dtype, seed=0, nan_frac=0.0):
    spec = DynSpec.noise(*shape, seed=seed)
    if nan_frac and np.dtype(dtype).kind == "f":
        spec.nans(nan_frac)
    return spec.to_dtype(dtype)


def assert_close(a, b, rtol=1e-6, atol=1e-5):
    np.testing.assert_allclose(
        np.asarray(a, np.float64),
        np.asarray(b, np.float64),
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )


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
        assert_close(
            stats.running_median(x, 13, 0, mode=mode),
            ref.running_median(x, 13, 0, mode),
        )


def test_running_median_uint8_constant_noninteger_cval_falls_back():
    x = make((30, 3), np.uint8)
    got = stats.running_median(x, 9, 0, mode="constant", cval=2.5)
    assert_close(got, ref.running_median(x, 9, 0, "constant", 2.5))


def test_running_median_thread_invariant():
    x = make((3000, 300), np.uint8)
    np.testing.assert_array_equal(
        stats.running_median(x, 31, 0, nthreads=1),
        stats.running_median(x, 31, 0, nthreads=5),
    )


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
    assert_close(
        got, ref.running_mean(x, 5, axis, "reflect", mask=mask), 1e-5, 1e-5
    )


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
    assert_close(
        got, ref.correlate1d(x, w, axis, mode, 2.0), 1e-5, 1e-6 * scale
    )


def test_correlate1d_thread_invariant():
    x = make((2000, 900), np.float32)
    w = np.ones(5) / 5
    for axis in (0, 1):
        np.testing.assert_array_equal(
            stats.correlate1d(x, w, axis, nthreads=1),
            stats.correlate1d(x, w, axis, nthreads=6),
        )


# ------------------------------------------------------------ Savitzky–Golay
@pytest.mark.parametrize(
    "window,polyorder,deriv",
    [(5, 2, 0), (11, 3, 0), (7, 4, 1), (9, 2, 2), (4, 2, 0), (3, 0, 0)],
)
def test_savgol_coeffs(window, polyorder, deriv):
    assert_close(
        stats.savgol_coeffs(window, polyorder, deriv, delta=0.5),
        ref.savgol_coeffs(window, polyorder, deriv, 0.5),
        1e-9,
        1e-11,
    )


def test_savgol_preserves_polynomials():
    t = np.arange(200, dtype=np.float64)
    poly = (
        (0.01 * t**2 - 0.5 * t + 3)[:, None]
        .repeat(3, axis=1)
        .astype(np.float32)
    )
    out = stats.savgol_filter(poly, 9, 2, axis=0, mode="nearest")
    assert_close(out[10:-10], poly[10:-10], 1e-5, 1e-3)


def test_savgol_validation():
    with pytest.raises(ValueError):
        stats.savgol_coeffs(5, 5)
    with pytest.raises(ValueError):
        stats.running_median(np.zeros((3, 3), np.float32), 0)
    with pytest.raises(ValueError):
        stats.running_median(np.zeros((3, 3), np.float32), 3, mode="interp")


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("window", [2, 7, 64, 255])
@pytest.mark.parametrize("spread", ["sparse", "clustered"])
def test_running_median_uint16_histogram(axis, window, spread):
    # Values spanning the full 16-bit range exercise the coarse-bucket skips;
    # clustered values exercise the fine bins within one bucket.
    rng = np.random.default_rng(window)
    if spread == "sparse":
        x = rng.integers(0, 65536, size=(300, 37), dtype=np.uint16)
        x[::7] = 65535
        x[::11] = 0
    else:
        x = (30000 + rng.integers(0, 40, size=(300, 37))).astype(np.uint16)
    mask = rng.random(x.shape) < 0.1
    for mode, cval in [
        ("reflect", 0.0),
        ("constant", 65535.0),
        ("constant", 0.5),
    ]:
        got = stats.running_median(
            x, window, axis, mode=mode, cval=cval, mask=mask
        )
        assert_close(
            got,
            ref.running_median(x, window, axis, mode, cval, mask=mask),
            0,
            0,
        )


@pytest.mark.parametrize("dtype", DTYPES)
def test_running_median_time_tiles_match_lanes(dtype):
    # Axis-0 (tiled) and axis-1 (per-lane) paths must agree on transposed data.
    x = make((500, 150), dtype, nan_frac=0.02)
    a = stats.running_median(x, 21, axis=0)
    b = stats.running_median(np.ascontiguousarray(x.T), 21, axis=1).T
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("dtype", [np.float32, np.uint8, np.uint16])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("window", [3, 4, 16, 65, 100, 301])
def test_running_median_rank_path(dtype, axis, mode, window):
    """Windows large enough for the rank transform (float data, or integer
    data with a non-integer constant), including windows longer than the
    lane, where edge handling repeats samples many times."""
    rng = np.random.default_rng(window)
    x = make((120, 97), dtype, seed=window, nan_frac=0.03)
    x[rng.random(x.shape) < 0.02] = x.flat[0]  # ties
    mask = rng.random(x.shape) < 0.1
    cval = 2.5
    got = stats.running_median(x, window, axis, mode=mode, cval=cval, mask=mask)
    expected = ref.running_median(x, window, axis, mode, cval, mask=mask)
    # Integer data: medians are exact (.5 steps); float: float32 rounding.
    tol = 0 if np.dtype(dtype).kind == "u" else 1e-6
    assert_close(got, expected, tol, tol)


# ------------------------------------------------- masked correlate / Gaussian
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("nw", [1, 4, 9, 300])
def test_masked_correlate1d(simd_target, dtype, axis, nw):
    x = make((150, 530), dtype, nan_frac=0.02)
    mask = np.random.default_rng(nw).random(x.shape) < 0.15
    w = np.exp(-(np.linspace(-2, 2, nw) ** 2))
    got = stats.masked_correlate1d(x, w, axis, mask=mask)
    assert_close(got, ref.masked_correlate1d(x, w, axis, mask), 1e-5, 1e-4)


def test_masked_correlate1d_thread_invariant():
    x = make((2000, 900), np.float32, nan_frac=0.01)
    w = np.ones(7)
    for axis in (0, 1):
        np.testing.assert_array_equal(
            stats.masked_correlate1d(x, w, axis, nthreads=1),
            stats.masked_correlate1d(x, w, axis, nthreads=6),
        )


@pytest.mark.parametrize(
    "sizes,sigmas",
    [((20, 40), (0.5, 0.5)), ((10, 6), (3.0, 1.5)), ((4, 2), (1.0, 1.0))],
)
def test_gaussian_filter_matches_seek(sizes, sigmas):
    x = make((60, 45), np.float32)
    mask = np.random.default_rng(0).random(x.shape) < 0.1
    # The SEEK oracle is time-major; quagga takes (nchans, nsamples).
    got = stats.gaussian_filter(
        x.T, sigmas[::-1], size=sizes[::-1], mask=mask.T
    ).T
    expected = ref.seek_gaussian_filter(
        x, mask, sizes[0], sizes[1], sigmas[0], sigmas[1]
    )
    assert_close(got, expected, 1e-5, 1e-5)


def test_gaussian_filter_options():
    x = make((40, 30), np.float32)
    mask = np.zeros(x.shape, bool)
    mask[5, 5] = True
    assert np.isnan(
        stats.gaussian_filter(x, 1.0, mask=mask, restore_masked=False)[5, 5]
    )
    # sigma 0 on an axis leaves that axis untouched
    only_freq = stats.gaussian_filter(x, (2.0, 0.0))
    assert_close(
        only_freq,
        stats.masked_correlate1d(x, stats.gaussian_kernel(2.0), 0),
        1e-6,
        1e-6,
    )
    # smoothing a constant gives the constant (normalised convolution)
    c = np.full((30, 20), 7.0, np.float32)
    assert_close(stats.gaussian_filter(c, (3.0, 2.0)), c, 1e-6, 1e-6)
    with pytest.raises(ValueError):
        stats.gaussian_kernel(0)


@pytest.mark.parametrize("axis", [0, 1])
def test_running_mean_recovers_after_infinity(axis):
    x = np.ones((40, 50), np.float32)
    x[3, 4] = np.inf
    np.testing.assert_array_equal(stats.running_mean(x, 5, axis), 1)
