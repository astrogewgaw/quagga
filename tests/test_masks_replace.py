"""Mask utilities, replacement policies and dtype conversion."""

from __future__ import annotations

import numpy as np
import pytest

from quagga import masks, replace, stats
from reference import numpy_ref as ref
from synth import DynSpec


# ------------------------------------------------------------------- dilate
@pytest.mark.parametrize("size", [1, 2, 3, (3, 1), (1, 4), (5, 2), (7, 7)])
def test_dilate(size):
    m = np.random.default_rng(0).random((57, 41)) < 0.03
    st, sf = (size, size) if np.ndim(size) == 0 else size
    np.testing.assert_array_equal(masks.dilate(m, size), ref.dilate(m, st, sf))


def test_dilate_edges_and_thread_invariance():
    m = np.zeros((3000, 1500), bool)
    m[0, 0] = m[-1, -1] = m[1500, 700] = True
    a = masks.dilate(m, (5, 3), nthreads=1)
    np.testing.assert_array_equal(a, masks.dilate(m, (5, 3), nthreads=8))
    assert a.sum() == 2 * (3 * 2) + 5 * 3  # corners clipped to 3x2
    assert a[0:3, 0:2].all() and a[1498:1503, 699:702].all()


def test_flag_occupancy_and_edges():
    m = np.zeros((10, 8), bool)
    m[2, :5] = True        # 5/8 of sample 2
    m[:6, 7] = True        # 6/10 of channel 7
    out = masks.flag_occupancy(m, 0.5, 0.5)
    assert out[2].all() and out[:, 7].all()
    assert out.sum() == 8 + 10 - 1
    e = masks.flag_edges(np.zeros((10, 8), bool), n_time=1, n_freq=2)
    assert e[0].all() and e[-1].all() and e[:, :2].all() and e[:, -2:].all()
    assert not e[1:-1, 2:-2].any()


# --------------------------------------------------------------------- fill
@pytest.fixture
def flagged():
    spec = DynSpec.noise(4000, 64, seed=3, mean=0, std=1)
    data = spec.to_dtype(np.uint8)
    mask = np.zeros(data.shape, bool)
    mask[100:200, :] = True
    mask[:, 10] = True          # fully flagged channel
    data[mask] = 255            # garbage under the mask
    return data, mask


@pytest.mark.parametrize("method", ["constant", "mean", "median", "noise"])
def test_fill_replaces_only_flagged(flagged, method):
    data, mask = flagged
    out = replace.fill(data, mask, method, value=7)
    assert out is not data and out.dtype == np.uint8
    np.testing.assert_array_equal(out[~mask], data[~mask])
    assert (out[mask] != 255).all()
    if method == "constant":
        assert (out[mask] == 7).all()


def test_fill_statistics(flagged):
    data, mask = flagged
    # Channel 10 is fully flagged; statistics come from the other channels.
    good = np.delete(np.where(mask, np.nan, data.astype(np.float64)), 10, axis=1)
    chan_mean = np.nanmean(good, axis=0)
    out = replace.fill(data, mask, "mean")
    assert (out[100:200, 3] == np.rint(chan_mean[3])).all()
    # Fully flagged channel 10 uses the median of the other channels' means.
    assert (out[:, 10] == np.rint(np.median(chan_mean))).all()

    noisy = replace.fill(data, mask, "noise", seed=1)
    filled = noisy[100:200, :].astype(np.float64)
    assert filled.mean() == pytest.approx(np.nanmean(good), abs=0.5)
    assert filled.std() == pytest.approx(np.nanstd(good, axis=0).mean(), rel=0.1)


def test_fill_noise_deterministic_and_thread_invariant(flagged):
    data, mask = flagged
    a = replace.fill(data, mask, "noise", seed=42, nthreads=1)
    b = replace.fill(data, mask, "noise", seed=42, nthreads=6)
    c = replace.fill(data, mask, "noise", seed=43)
    np.testing.assert_array_equal(a, b)
    assert (a != c).any()


def test_fill_float_nans_and_inplace():
    x = np.random.default_rng(0).standard_normal((50, 6)).astype(np.float32)
    x[3, 2] = np.nan
    y = replace.fill(x, None, "median", inplace=True)
    assert y is x and not np.isnan(x).any()
    assert x[3, 2] == pytest.approx(np.nanmedian(np.delete(x[:, 2], 3)))


def test_fill_inplace_requirements():
    with pytest.raises(TypeError):
        replace.fill(np.zeros((3, 3), np.float64), inplace=True)
    ro = np.zeros((3, 3), np.float32)
    ro.flags.writeable = False
    with pytest.raises(ValueError):
        replace.fill(ro, inplace=True)


# ----------------------------------------------------------------- to_dtype
def test_to_dtype_rounding_and_clipping():
    x = np.array([[0.5, 1.5, 2.5, -3, 300, np.nan, 254.6]], np.float32)
    np.testing.assert_array_equal(replace.to_dtype(x, np.uint8, nan_value=9),
                                  [[0, 2, 2, 0, 255, 9, 255]])
    np.testing.assert_array_equal(replace.to_dtype(np.array([[70000.0, 1.5]], np.float32),
                                                   np.uint16), [[65535, 2]])
    with pytest.raises(TypeError):
        replace.to_dtype(x, np.int8)


def test_roundtrip_pipeline():
    """Filter in float, then convert back, as jess does."""
    spec = DynSpec.noise(512, 32, seed=9)
    data = spec.to_dtype(np.uint8)
    smooth = stats.running_median(data, 31, axis=0)
    back = replace.to_dtype(data.astype(np.float32) - smooth + 64, np.uint8)
    assert back.dtype == np.uint8
    assert abs(np.median(back) - 64) <= 1
