"""quagga.clean transforms."""

from __future__ import annotations

import numpy as np
import pytest
from reference import numpy_ref as ref
from synth import DynSpec

from quagga import clean, stats

DTYPES = [np.uint8, np.uint16, np.float32]


def make(nchans=64, nsamples=2000, seed=0, **kw):
    return DynSpec.noise(nchans, nsamples, seed=seed, mean=100, std=5, **kw)


def expect(y, dtype):
    """float64 oracle result in ``dtype`` (rounded half-even and clipped)."""
    if np.dtype(dtype) == np.float32:
        return y.astype(np.float32)
    return ref.to_int(y, np.dtype(dtype))


def assert_out(got, y, dtype):
    assert got.dtype == np.dtype(dtype)
    if np.dtype(dtype) == np.float32:
        np.testing.assert_allclose(got, y, rtol=1e-5, atol=1e-3)
    else:  # float32 arithmetic can flip a .5 rounding
        d = np.abs(got.astype(np.int64) - expect(y, dtype).astype(np.int64))
        assert d.max() <= 1 and (d != 0).mean() < 0.01


# ------------------------------------------------------------------- zero-DM
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("method", ["mean", "median", "regress"])
def test_zero_dm_matches_oracle(dtype, method):
    s = make(seed=1, bandpass=np.linspace(0.5, 1.5, 64)).impulse(
        [10, 500], amplitude=4
    )
    x = s.to_dtype(dtype)
    m = np.random.default_rng(2).random(x.shape) < 0.05
    got = clean.zero_dm(x, method=method, mask=m)
    xf = np.where(m, np.nan, x.astype(np.float64))
    centre = np.nanmedian if method == "median" else np.nanmean
    z = centre(xf - centre(xf, axis=1, keepdims=True), axis=0)
    zc = z - z.mean()
    if method == "regress":
        slope, _ = ref.regress(x.T, zc, m.T)
        y = x - slope[:, None] * zc[None, :]
    else:
        y = x - zc[None, :]
    y = np.where(m, x, y)
    assert_out(got, y, dtype)


@pytest.mark.parametrize("method", ["mean", "median", "regress"])
def test_zero_dm_partial_mask_makes_no_step(method):
    bp = 1 + 0.8 * np.sin(np.linspace(0, np.pi, 128))
    x = make(128, 4000, seed=20).to_dtype(np.float32)
    x *= bp.astype(np.float32)[:, None]
    x[:, 3000] += 50  # a real broadband pulse
    m = np.zeros(x.shape, bool)
    m[50:80, 1000:1200] = True  # the bright part of the band
    y = clean.zero_dm(x, method=method, mask=m)[:50]
    assert abs(y[:, 1000:1200].mean() - y[:, :900].mean()) < 0.5
    assert abs(y[:, 3000].mean() - y[:, :900].mean()) < 5
    if method == "mean":
        _, bins = clean.periodic(x, mask=m, return_bins=True)
        _, expected = clean.periodic(x, return_bins=True)
        np.testing.assert_array_equal(bins, expected)


@pytest.mark.parametrize(
    "fn",
    [
        clean.periodic,
        clean.fourier_mad,
        lambda x: clean.zero_dm(x, method="fourier"),
    ],
)
def test_fourier_cleaners_keep_nans_local(fn):
    s = make(64, 2048, seed=21)
    s.data += 3 * np.sin(2 * np.pi * np.arange(2048) / 64)
    x = s.to_dtype(np.float32)
    x[5, 7] = np.nan
    np.testing.assert_array_equal(np.isnan(fn(x)), np.isnan(x))
    with pytest.raises(ValueError, match="empty"):
        fn(np.zeros((4, 0), np.float32))


def test_zero_dm_removes_broadband_and_keeps_levels():
    bp = np.linspace(0.5, 1.5, 128)
    s = make(128, 4000, seed=3, bandpass=bp).impulse([100, 2000], amplitude=6)
    x = s.to_dtype(np.float32)
    for method in ("mean", "median", "regress", "fourier"):
        y = clean.zero_dm(x, method=method)
        assert abs(y[:, [100, 2000]].mean() - y.mean()) < 1.0, method
        np.testing.assert_allclose(y.mean(axis=1), x.mean(axis=1), atol=0.5)


def test_zero_dm_fourier_matches_numpy():
    x = make(48, 300, seed=4).to_dtype(np.float32)
    got = clean.zero_dm(x, method="fourier", modes=3)
    f = np.fft.rfft(x.astype(np.float64), axis=0)
    f[:3] = 0
    y = np.fft.irfft(f, 48, axis=0) + x.astype(np.float64).mean(
        axis=1, keepdims=True
    )
    np.testing.assert_allclose(got, y, atol=1e-3)
    with pytest.raises(ValueError):
        clean.zero_dm(x, method="fourier", modes=0)
    with pytest.raises(ValueError):
        clean.zero_dm(x, method="nope")


# ------------------------------------------------------------------- detrend
@pytest.mark.parametrize("dtype", DTYPES)
def test_detrend_median_matches_oracle(dtype):
    s = make(16, 3000, seed=5)
    s.data += np.linspace(0, 30, 3000)[None, :]
    x = s.to_dtype(dtype)
    got = clean.detrend(x, 101)
    xf = x.astype(np.float64)
    base = ref.running_median(x, 101, 1, "reflect")
    y = xf - base + np.median(xf, axis=1, keepdims=True)
    assert_out(got, y, dtype)
    if dtype == np.float32:  # the 30-count drift is gone
        assert np.ptp(got.reshape(16, 30, 100).mean(axis=2).mean(axis=0)) < 2


def test_detrend_zero_dm():
    s = make(32, 4000, seed=6)
    gain = np.linspace(0.5, 2, 32)
    s.data += gain[:, None] * 20 * np.sin(np.linspace(0, 6, 4000))[None, :]
    x = s.to_dtype(np.float32)
    y = clean.detrend(x, 201, method="zero_dm")
    resid = y - y.mean(axis=1, keepdims=True)
    assert (
        resid.std() < 5.5
    )  # the noise (std 5); the gain-scaled sine (up to 40) is gone
    np.testing.assert_allclose(y.mean(axis=1), x.mean(axis=1), atol=0.5)
    with pytest.raises(ValueError):
        clean.detrend(x, 11, method="nope")


# ------------------------------------------------------- normalize / rescale
@pytest.mark.parametrize("robust", [False, True])
def test_normalize(robust):
    s = make(32, 5000, seed=7, bandpass=np.linspace(0.5, 3, 32))
    x = s.to_dtype(np.uint8)
    x[3] = 9  # zero spread: only centred
    y = clean.normalize(x, robust=robust)
    assert y.dtype == np.float32
    good = np.delete(np.arange(32), 3)
    centre = np.median(y, axis=1) if robust else y.mean(axis=1)
    np.testing.assert_allclose(centre[good], 0, atol=0.05 if robust else 1e-5)
    spread = (stats.mad(y, scale="normal") if robust else y.std(axis=1))[good]
    np.testing.assert_allclose(spread, 1, atol=0.05 if robust else 1e-4)
    assert (y[3] == 0).all()


def test_rescale():
    x = make(32, 1000, seed=8).to_dtype(np.float32) * 7 + 3
    y = clean.rescale(x, 64, 3)
    assert y.dtype == np.uint8
    assert abs(y.mean() - 64) < 0.1 and abs(y.std() - 3) < 0.1
    f = clean.rescale(x, 0, 1, dtype=np.float32)
    assert abs(f.mean()) < 1e-4 and abs(f.std() - 1) < 1e-4


# ---------------------------------------------------------------------- fill
@pytest.fixture
def flagged():
    data = make(64, 4000, seed=3).to_dtype(np.uint8)
    mask = np.zeros(data.shape, bool)
    mask[:, 100:200] = True
    mask[10] = True  # fully flagged channel
    data[mask] = 255  # garbage under the mask
    return data, mask


@pytest.mark.parametrize("method", ["constant", "mean", "median", "noise"])
def test_fill_replaces_only_flagged(flagged, method):
    data, mask = flagged
    out = clean.fill(data, mask, method, value=7)
    assert out is not data and out.dtype == np.uint8
    np.testing.assert_array_equal(out[~mask], data[~mask])
    assert (out[mask] != 255).all()
    if method == "constant":
        assert (out[mask] == 7).all()


def test_fill_statistics(flagged):
    data, mask = flagged
    good = np.delete(
        np.where(mask, np.nan, data.astype(np.float64)), 10, axis=0
    )
    chan_mean = np.nanmean(good, axis=1)
    out = clean.fill(data, mask, "mean")
    assert (out[3, 100:200] == np.rint(chan_mean[3])).all()
    assert (out[10] == np.rint(np.median(chan_mean))).all()
    noisy = clean.fill(data, mask, "noise", seed=1)
    filled = noisy[:, 100:200].astype(np.float64)
    assert filled.mean() == pytest.approx(np.nanmean(good), abs=0.5)
    assert filled.std() == pytest.approx(
        np.nanstd(good, axis=1).mean(), rel=0.1
    )


def test_fill_noise_deterministic_and_thread_invariant(flagged):
    data, mask = flagged
    a = clean.fill(data, mask, "noise", seed=42, nthreads=1)
    b = clean.fill(data, mask, "noise", seed=42, nthreads=6)
    c = clean.fill(data, mask, "noise", seed=43)
    np.testing.assert_array_equal(a, b)
    assert (a != c).any()


def test_fill_broadcast_masks_nans_and_inplace():
    x = np.random.default_rng(0).standard_normal((6, 50)).astype(np.float32)
    x[2, 3] = np.nan
    chan = np.zeros(6, bool)
    chan[4] = True
    y = clean.fill(x, chan, "constant", value=1.0)
    assert (y[4] == 1).all() and y[2, 3] == 1 and (y[0] == x[0]).all()
    samp = np.zeros((1, 50), bool)
    samp[0, 7] = True
    assert (clean.fill(x, samp, "constant", value=2.0)[:, 7] == 2).all()
    z = clean.fill(x, None, "median", inplace=True)
    assert z is x and not np.isnan(x).any()
    assert x[2, 3] == pytest.approx(np.nanmedian(np.delete(x[2], 3)))
    with pytest.raises(TypeError):
        clean.fill(np.zeros((3, 3), np.float64), inplace=True)
    ro = np.zeros((3, 3), np.float32)
    ro.flags.writeable = False
    with pytest.raises(ValueError):
        clean.fill(ro, inplace=True)
    with pytest.raises(ValueError):
        clean.fill(x, method="nope")


def test_to_dtype_rounding_and_clipping():
    x = np.array([[0.5, 1.5, 2.5, -3, 300, np.nan, 254.6]], np.float32)
    np.testing.assert_array_equal(
        clean.to_dtype(x, np.uint8, nan_value=9), [[0, 2, 2, 0, 255, 9, 255]]
    )
    np.testing.assert_array_equal(
        clean.to_dtype(np.array([[70000.0, 1.5]], np.float32), np.uint16),
        [[65535, 2]],
    )
    with pytest.raises(TypeError):
        clean.to_dtype(x, np.int8)


# ------------------------------------------------------------ Fourier domain
def test_periodic_removes_broadband_tone():
    s = make(64, 4096, seed=9)
    t = np.arange(4096)
    s.data += 2.0 * np.sin(2 * np.pi * t / 64)[None, :]  # 64 cycles per block
    x = s.to_dtype(np.float32)
    y, bins = clean.periodic(x, return_bins=True)
    assert 64 in bins and bins.size <= 3
    p = np.abs(np.fft.rfft(y.mean(axis=0) - y.mean())) ** 2
    assert (
        p[64]
        < 1e-6 * np.abs(np.fft.rfft(x.mean(axis=0) - x.mean()))[64] ** 2 + 1
    )
    # Nothing periodic: data returned unchanged (new array).
    clean_x = make(64, 4096, seed=10).to_dtype(np.uint8)
    y2, b2 = clean.periodic(clean_x, return_bins=True)
    assert b2.size == 0 and np.array_equal(y2, clean_x) and y2 is not clean_x
    w, bw = clean.periodic(x, width=2, return_bins=True)
    assert set(range(62, 67)) <= set(bw)


def test_fourier_mad_removes_narrowband_tone():
    s = make(256, 4096, seed=11)
    t = np.arange(4096)
    s.data[40] += 6 * np.sin(2 * np.pi * t / 32)
    x = s.to_dtype(np.float32)
    y, bad = clean.fourier_mad(x, return_mask=True)
    assert bad.shape == (256, 4096 // 2 + 1) and not bad[:, 0].any()
    assert bad[40, 128]
    assert (
        np.abs(np.fft.rfft(y[40]))[128] < 0.1 * np.abs(np.fft.rfft(x[40]))[128]
    )
    assert bad.mean() < 0.01
    u = clean.fourier_mad(s.to_dtype(np.uint8))
    assert u.dtype == np.uint8
