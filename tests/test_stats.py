"""Moments, quantiles, MAD/IQR and decimation vs NumPy oracles."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import ODD_SHAPES
from quagga import stats
from reference import numpy_ref as ref
from synth import DynSpec

DTYPES = [np.uint8, np.uint16, np.float32]


def make(shape, dtype, seed=0, nan_frac=0.0):
    spec = DynSpec.noise(*shape, seed=seed, mean=0.0, std=1.0)
    if nan_frac and np.dtype(dtype).kind == "f":
        spec.nans(nan_frac)
    if np.dtype(dtype).kind == "f":
        return spec.to_dtype(dtype)
    return spec.to_dtype(dtype)


def random_mask(shape, frac=0.1, seed=1):
    return np.random.default_rng(seed).random(shape) < frac


def assert_close(a, b, rtol=1e-9, atol=1e-9):
    np.testing.assert_allclose(np.asarray(a, np.float64), np.asarray(b, np.float64),
                               rtol=rtol, atol=atol, equal_nan=True)


# ------------------------------------------------------------------ moments
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("use_mask", [False, True])
def test_moments_vs_numpy(simd_target, dtype, axis, use_mask):
    x = make((700, 133), dtype, nan_frac=0.01)
    mask = random_mask(x.shape) if use_mask else None
    got = stats.moments(x, axis, mask=mask, ddof=1)
    n, mean, var, skew, kurt, lag1 = ref.moments(x, mask, axis, ddof=1)
    assert_close(got.n, n, 0, 0)
    assert_close(got.mean, mean, 1e-10, 1e-10)
    assert_close(got.var, var, 1e-9, 1e-9)
    assert_close(got.skew, skew, 1e-7, 1e-7)
    assert_close(got.kurt, kurt, 1e-7, 1e-7)
    if axis == 0:
        assert_close(got.lag1, lag1, 1e-7, 1e-7)
    else:
        assert got.lag1 is None


@pytest.mark.parametrize("shape", ODD_SHAPES)
def test_moments_odd_shapes(shape):
    x = make(shape, np.float32)
    for axis in (0, 1):
        got = stats.moments(x, axis)
        n, mean, *_ = ref.moments(x, None, axis)
        assert_close(got.n, n, 0, 0)
        assert_close(got.mean, mean, 1e-10, 1e-10)


def test_moments_large_offset_is_stable():
    # Pivoting keeps precision when the mean dwarfs the spread.
    x = (1e6 + np.random.default_rng(0).standard_normal((5000, 8))).astype(np.float32)
    got = stats.moments(x)
    assert_close(got.var, x.astype(np.float64).var(axis=0), 1e-6, 0)


def test_moments_constant_and_empty_lanes():
    x = np.full((100, 4), 7, dtype=np.uint8)
    mask = np.zeros(x.shape, bool)
    mask[:, 3] = True
    got = stats.moments(x, mask=mask)
    assert_close(got.mean, [7, 7, 7, np.nan])
    assert_close(got.var, [0, 0, 0, np.nan])
    assert np.isnan(got.skew).all() and np.isnan(got.kurt).all() and np.isnan(got.lag1).all()
    assert_close(got.n, [100, 100, 100, 0])


def test_lag1_detects_correlation():
    rng = np.random.default_rng(3)
    white = rng.standard_normal((20000, 1))
    smooth = np.convolve(white[:, 0], np.ones(4) / 4, mode="same")[:, None]
    x = np.hstack([white, smooth]).astype(np.float32)
    lag1 = stats.moments(x).lag1
    assert abs(lag1[0]) < 0.03
    assert lag1[1] == pytest.approx(0.75, abs=0.03)


@pytest.mark.parametrize("axis", [0, 1])
def test_moments_thread_invariant(axis):
    x = make((5000, 700), np.float32, nan_frac=0.01)
    a = stats.moments(x, axis, nthreads=1)
    b = stats.moments(x, axis, nthreads=7)
    for fa, fb in zip(a, b):
        if fa is not None:
            np.testing.assert_array_equal(fa, fb)


# ---------------------------------------------------------- order statistics
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("use_mask", [False, True])
def test_quantiles_vs_numpy(dtype, axis, use_mask):
    x = make((301, 64), dtype, nan_frac=0.02)
    mask = random_mask(x.shape) if use_mask else None
    qs = [0.9, 0.0, 0.25, 0.5, 1.0, 0.75]
    got = stats.quantile(x, qs, axis, mask=mask)
    assert_close(got, ref.quantiles(x, mask, axis, qs), 1e-12, 1e-12)
    assert_close(stats.median(x, axis, mask=mask), ref.quantiles(x, mask, axis, [0.5])[0])


@pytest.mark.parametrize("n", [1, 2, 3, 4, 10, 11])
def test_median_even_and_odd(n):
    x = np.arange(n, dtype=np.float32)[::-1].reshape(n, 1).copy()
    assert stats.median(x)[0] == np.median(x)


def test_quantile_scalar_and_validation():
    x = make((50, 5), np.float32)
    assert stats.quantile(x, 0.3).shape == (5,)
    assert stats.quantile(x, [0.3]).shape == (1, 5)
    with pytest.raises(ValueError):
        stats.quantile(x, 1.5)


@pytest.mark.parametrize("axis", [0, 1])
def test_mad_and_iqr(axis):
    x = make((400, 37), np.float32, nan_frac=0.01)
    mask = random_mask(x.shape)
    got, center = stats.mad(x, axis, mask=mask, scale="normal", return_median=True)
    assert_close(got, ref.mad(x, mask, axis, stats.MAD_TO_STD), 1e-12, 1e-12)
    assert_close(center, ref.quantiles(x, mask, axis, [0.5])[0])
    q = ref.quantiles(x, mask, axis, [0.25, 0.75])
    assert_close(stats.iqr(x, axis, mask=mask), q[1] - q[0])


def test_mad_normal_scale_estimates_std():
    x = np.random.default_rng(0).normal(0, 3, (200000, 1)).astype(np.float32)
    assert stats.mad(x, scale="normal")[0] == pytest.approx(3, rel=0.01)
    assert stats.iqr(x, scale="normal")[0] == pytest.approx(3, rel=0.01)


def test_all_flagged_lane_is_nan():
    x = make((20, 3), np.float32)
    mask = np.zeros(x.shape, bool)
    mask[:, 1] = True
    assert np.isnan(stats.median(x, mask=mask)[1])
    assert np.isnan(stats.mad(x, mask=mask)[1])


# ----------------------------------------------------------------- decimate
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("remainder", ["drop", "partial"])
@pytest.mark.parametrize("op", ["mean", "sum"])
def test_decimate(dtype, axis, remainder, op):
    x = make((103, 45), dtype)
    f = 4
    xf = x.astype(np.float64)
    n = x.shape[axis]
    blocks = [np.take(xf, range(s, min(s + f, n)), axis=axis) for s in range(0, n, f)]
    if remainder == "drop":
        blocks = [b for b in blocks if b.shape[axis] == f]
    red = [getattr(b, op)(axis=axis) for b in blocks]
    expected = np.stack(red, axis=axis)
    got = stats.decimate(x, f, axis, op=op, remainder=remainder)
    assert got.dtype == np.float32
    assert_close(got, expected, 1e-6, 1e-4)


def test_decimate_matches_jess_reshape_semantics():
    x = make((64, 32), np.float32)
    expected = x.reshape(16, 4, 32).mean(axis=1)
    assert_close(stats.decimate(x, 4), expected, 1e-6, 1e-6)


# ---------------------------------------------------------------- validation
def test_rejects_non_2d():
    with pytest.raises(ValueError, match="2-D"):
        stats.moments(np.zeros(10))


def test_converts_other_dtypes_to_float32():
    x = np.arange(12, dtype=np.int64).reshape(4, 3)
    assert_close(stats.moments(x).mean, x.mean(axis=0))


def test_mask_shape_mismatch():
    with pytest.raises(ValueError, match="mask shape"):
        stats.moments(np.zeros((4, 3), np.float32), mask=np.zeros((3, 4), bool))


def test_bad_nthreads():
    with pytest.raises(ValueError):
        stats.moments(np.zeros((4, 3), np.float32), nthreads=0)
