"""Phase 2 C++ building blocks (quagga._core) vs NumPy oracles."""

from __future__ import annotations

import numpy as np
import pytest

from quagga import _core
from reference import numpy_ref as ref
from synth import DynSpec

DTYPES = [np.uint8, np.uint16, np.float32]


def make(shape, dtype, seed=0, nan_frac=0.0):
    spec = DynSpec.noise(*shape, seed=seed, mean=20, std=4)
    if nan_frac and np.dtype(dtype).kind == "f":
        spec.nans(nan_frac)
    return spec.to_dtype(dtype)


def f32(v):
    return np.ascontiguousarray(v, dtype=np.float32)


# --------------------------------------------------------------------- affine
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("out", ["float32", "uint8", "uint16"])
@pytest.mark.parametrize("keep", [False, True])
def test_affine(dtype, out, keep):
    x = make((97, 131), dtype, nan_frac=0.02)
    rng = np.random.default_rng(1)
    nr, nc = x.shape
    a, b, c, r = (rng.normal(1, 0.2, nc), rng.normal(0, 1, nc), rng.normal(5, 2, nc),
                  rng.normal(0, 3, nr))
    mask = rng.random(x.shape) < 0.1
    got = _core.affine(x, mask, f32(a), f32(b), f32(c), f32(r), keep, 7.0, out, 0)
    y = (f32(a)[None] * x.astype(np.float32) + (f32(r)[:, None] * f32(b)[None] + f32(c)[None]))
    y = y.astype(np.float64)
    y = np.where(mask, x.astype(np.float64) if keep else 7.0, y)
    assert got.dtype == np.dtype(out)
    if out != "float32":
        # float32 arithmetic: at ~16000 an ulp is ~1e-3, so compilers that
        # contract a*x + (r*b + c) differently can flip a few .5 roundings.
        diff = np.abs(got.astype(np.int64) - ref.to_int(y, np.dtype(out)).astype(np.int64))
        assert diff.max() <= 1 and (diff != 0).mean() < 0.01
    else:
        np.testing.assert_allclose(got, y, rtol=1e-6, atol=1e-4, equal_nan=True)


def test_affine_defaults_and_inplace():
    x = make((40, 33), np.float32)
    np.testing.assert_array_equal(
        _core.affine(x, None, None, None, None, None, False, 0.0, "float32", 0), x)
    y = x.copy()
    c = f32(np.arange(33))
    _core.affine_inplace(y, None, None, None, c, None, False, 0.0, 3)
    np.testing.assert_allclose(y, x + c[None], rtol=1e-6)
    with pytest.raises(ValueError):
        _core.affine(x, None, f32(np.ones(5)), None, None, None, False, 0.0, "float32", 0)
    with pytest.raises(ValueError):
        _core.affine(x, None, None, None, None, None, False, 0.0, "int8", 0)


def test_affine_integer_rounding_half_even_and_clip():
    x = np.array([[0, 1, 2, 3, 250]], dtype=np.uint8)
    got = _core.affine(x, None, f32([1, 1, 1, 1, 1]), None, f32([0.5, 0.5, 0.5, -9, 10]), None,
                       False, 0.0, "uint8", 0)
    np.testing.assert_array_equal(got, [[0, 2, 2, 0, 255]])


def test_row_weighted_sum():
    x = make((50, 70), np.uint16)
    w = np.random.default_rng(0).random(70)
    np.testing.assert_allclose(_core.row_weighted_sum(x, w, 0), x.astype(np.float64) @ w,
                               rtol=1e-12)


# ------------------------------------------------------------------ lane fills
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", ["constant", "mean", "median", "noise"])
def test_fill_rows(dtype, method):
    x = make((120, 45), dtype)
    rows = np.zeros(120, bool)
    rows[[0, 5, 6, 119]] = True
    mask = np.random.default_rng(2).random(x.shape) < 0.05
    y = x.copy()
    assert _core.fill_rows(y, rows, mask, method, 3.0, 9, 0) == 4
    np.testing.assert_array_equal(y[~rows], x[~rows])
    if method == "constant":
        assert np.all(y[rows] == 3)
        return
    keep = ~rows[:, None] & ~mask
    xs = np.where(keep, x.astype(np.float64), np.nan)
    if method in ("mean", "median"):
        center = np.nanmean(xs, 0) if method == "mean" else np.nanmedian(xs, 0)
        expected = np.broadcast_to(center, (4, 45))
        if np.dtype(dtype).kind == "u":
            np.testing.assert_array_equal(y[rows], ref.to_int(expected, dtype))
        else:
            np.testing.assert_allclose(y[rows], expected, rtol=1e-6)
    else:  # noise: deterministic across thread counts
        z = x.copy()
        _core.fill_rows(z, rows, mask, method, 3.0, 9, 1)
        np.testing.assert_array_equal(y, z)
        assert not np.array_equal(y[0], y[5])


def test_fill_channels():
    x = make((300, 20), np.float32)
    chans = np.zeros(20, bool)
    chans[[3, 17]] = True
    mean, std = np.full(20, 2.0), np.full(20, 0.5)
    y = x.copy()
    assert _core.fill_channels(y, chans, mean, std, 4, 0) == 2
    np.testing.assert_array_equal(y[:, ~chans], x[:, ~chans])
    assert abs(y[:, 3].mean() - 2.0) < 0.1 and abs(y[:, 3].std() - 0.5) < 0.1
    z = x.copy()
    _core.fill_channels(z, chans, mean, std, 4, 5)
    np.testing.assert_array_equal(y, z)
    _core.fill_channels(z, chans, mean, None, 4, 0)
    assert np.all(z[:, chans] == 2.0)


# --------------------------------------------------------------- STRIPE blocks
@pytest.mark.parametrize("dtype", DTYPES)
def test_patch_detect(dtype):
    x = make((60, 37), dtype, nan_frac=0.01)
    x[0] = 3
    x[10] = 7
    x[30, :5] = 1  # not flat
    x[45] = x[45, 0]
    mask = np.zeros(x.shape, bool)
    mask[50, 1:] = True  # one valid value -> flat
    got = _core.patch_detect(x, mask, 0)
    np.testing.assert_array_equal(got, ref.patch_flat(x, mask))
    assert set(np.flatnonzero(got)) >= {0, 1, 9, 10, 11, 44, 45, 46, 49, 50, 51}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("masked", [False, True])
def test_regress_columns(dtype, masked):
    x = make((2500, 70), dtype, nan_frac=0.01)
    r = np.random.default_rng(3).normal(10, 2, 2500)
    r[7] = np.nan
    mask = np.random.default_rng(4).random(x.shape) < 0.1 if masked else None
    slope, icpt = _core.regress_columns(x, mask, r, 0)
    es, ei = ref.regress(x, r, mask)
    # The oracle's uncentred sums lose ~1e-9 relative precision on uint16.
    np.testing.assert_allclose(slope, es, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(icpt, ei, rtol=1e-7, atol=1e-7)
    s1, i1 = _core.regress_columns(x, mask, r, 1)
    np.testing.assert_array_equal(slope, s1)
    np.testing.assert_array_equal(icpt, i1)


def test_regress_columns_degenerate():
    x = make((10, 4), np.float32)
    slope, icpt = _core.regress_columns(x, None, np.full(10, 3.0), 0)
    assert np.all(slope == 0) and np.all(icpt == 0)


# ------------------------------------------------------------------ subband MAD
@pytest.mark.parametrize("dtype", DTYPES)
def test_subband_mad_and_flag(dtype):
    x = make((40, 100), dtype, nan_frac=0.02)
    limits = np.array([0, 34, 67, 100], np.int64)
    mask = np.random.default_rng(5).random(x.shape) < 0.1
    mad, med = _core.subband_mad(x, mask, limits, 1.482602218505602, 0)
    emad, emed = ref.subband_mad(x, limits, mask)
    np.testing.assert_allclose(mad, emad, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(med, emed, rtol=1e-12, equal_nan=True)

    cut = 1.0 * mad
    out, added = _core.flag_subbands(x, mask, limits, med, cut, True, 0)
    widths = np.diff(limits)
    dev = x.astype(np.float64) - np.repeat(med, widths, axis=1)
    with np.errstate(invalid="ignore"):
        hit = np.abs(dev) > np.repeat(cut, widths, axis=1)
    np.testing.assert_array_equal(out, mask | hit)
    assert added == int((hit & ~mask).sum())
    one, _ = _core.flag_subbands(x, None, limits, med, cut, False, 0)
    with np.errstate(invalid="ignore"):
        np.testing.assert_array_equal(one, dev > np.repeat(cut, widths, axis=1))


def test_subband_limits_validated():
    x = make((4, 10), np.float32)
    for bad in ([0, 5], [1, 10], [0, 5, 5, 10]):
        with pytest.raises(ValueError):
            _core.subband_mad(x, None, np.array(bad, np.int64), 1.0, 0)
