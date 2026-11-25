"""Phase 5: FFT-based filters — vs NumPy oracles and on synthetic periodic RFI."""

from __future__ import annotations

import numpy as np
import pytest

from quagga import fft, fitters, mad
from reference import numpy_ref as ref
from synth import DynSpec


# -------------------------------------------------------------- rfft/irfft
@pytest.mark.parametrize("shape", [(1, 1), (7, 13), (8, 4), (129, 67), (1000, 3)])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("axis", [0, 1])
def test_rfft_matches_numpy(shape, dtype, axis):
    rng = np.random.default_rng(sum(shape))
    x = (rng.random(shape) * 200).astype(dtype)
    expected = np.fft.rfft(x.astype(np.float64), axis=axis)
    scale = max(np.abs(expected).max(), 1.0)
    for double, tol in ((False, 1e-5), (True, 1e-12)):
        f = fft.rfft(x, axis, double=double)
        assert f.dtype == (np.complex128 if double or dtype == np.float64 else np.complex64)
        assert np.abs(f - expected).max() <= tol * scale
        y = fft.irfft(f, shape[axis], axis)
        np.testing.assert_allclose(y, x.astype(np.float64), atol=tol * 300 * shape[axis])


def test_irfft_lengths_and_threads():
    x = np.random.default_rng(0).normal(size=(301, 50))
    f = fft.rfft(x, 0, double=True)
    # Shorter output: extra coefficients ignored; longer: zero-padded.
    for n in (100, 301, 600):
        np.testing.assert_allclose(fft.irfft(f, n, 0), np.fft.irfft(f, n, axis=0), atol=1e-12)
    big = np.random.default_rng(1).normal(size=(1024, 700)).astype(np.float32)
    a = fft.rfft(big, 0, nthreads=1)
    for nt in (3, None):
        np.testing.assert_array_equal(fft.rfft(big, 0, nthreads=nt), a)
        np.testing.assert_array_equal(fft.irfft(a, 1024, 0, nthreads=nt),
                                      fft.irfft(a, 1024, 0, nthreads=1))
    with pytest.raises(ValueError):
        fft.irfft(f, 0)


def test_next_fast_len():
    for n in (1, 2, 7, 11, 97, 1000, 4097, 8191):
        m = fft.next_fast_len(n)
        assert m >= n
        r = m
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        assert r == 1
        assert all(fft.next_fast_len(k) == m for k in range(n, m + 1) if k > n - 1)


# ------------------------------------------------------------------ fft_mad
def oracle_fft_mad(x, cps, sigma, tms, cpf):
    nr, nc = x.shape
    spec = np.fft.rfft(x.astype(np.float64), axis=0)
    mag = np.abs(spec)
    mask = np.zeros(mag.shape, bool)
    limits = mad.subband_limits(nc, cps)
    for c0, c1 in zip(limits[:-1], limits[1:]):
        sub = mag[:, c0:c1]
        fit = fitters.poly_fitter(np.median(sub, axis=0), chans_per_fit=cpf)
        diff = sub - fit
        med = np.median(diff, axis=1)
        cut = sigma * np.median(np.abs(diff - med[:, None]), axis=1) * 1.482602218505602
        if tms > 1:
            med = ref.median_filter_1d(med, tms, "mirror")
            cut = ref.median_filter_1d(cut, tms, "mirror")
        mask[:, c0:c1] = np.abs(diff - med[:, None]) > cut[:, None]
    mask[0] = False
    spec[mask] = 0
    return np.fft.irfft(spec, nr, axis=0), mask


@pytest.mark.parametrize("shape", [(256, 100), (301, 77)])
@pytest.mark.parametrize("tms", [0, 7])
def test_fft_mad_matches_oracle(shape, tms):
    s = DynSpec.noise(*shape, seed=3, mean=100, std=10)
    s.periodic([10, 11], period=16.0, amplitude=2).periodic([50], period=7.3)
    x = s.to_dtype(np.float32)
    got = fft.fft_mad(x, 40, 3.0, time_median_size=tms, chans_per_fit=20, double=True,
                      return_same_dtype=False)
    exp_data, exp_mask = oracle_fft_mad(x, 40, 3.0, tms, 20)
    np.testing.assert_array_equal(got.mask, exp_mask)
    np.testing.assert_allclose(got.data, exp_data, atol=1e-9)
    # float32 FFT: almost the same flags.
    g32 = fft.fft_mad(x, 40, 3.0, time_median_size=tms, chans_per_fit=20)
    assert (g32.mask != exp_mask).mean() < 1e-3 and g32.data.dtype == np.float32


def test_fft_mad_removes_periodic_rfi():
    s = DynSpec.noise(4096, 256, seed=4, mean=100, std=10)
    s.periodic(list(range(60, 70)), period=32.0, amplitude=3)
    x = s.to_dtype(np.uint8)
    res = fft.fft_mad(x)
    assert res.data.dtype == np.uint8 and res.data.shape == x.shape
    k = 4096 // 32
    assert res.mask[k, 60:70].all() and not res.mask[0].any()
    before = np.abs(np.fft.rfft(x[:, 60:70].astype(float), axis=0))[k].mean()
    after = np.abs(np.fft.rfft(res.data[:, 60:70].astype(float), axis=0))[k].mean()
    assert after < 0.1 * before
    # Clean channels change by at most a few counts.
    assert np.abs(res.data[:, 150:].astype(int) - x[:, 150:].astype(int)).mean() < 2
    bad = fft.fft_mad(x, bad_chans=[3, 4])
    assert bad.mask[1:, [3, 4]].all()
    np.testing.assert_allclose(bad.data[:, 3].mean(), x[:, 3].mean(), atol=1)
    flagged = np.zeros(256, bool)
    flagged[[3, 4]] = True
    np.testing.assert_array_equal(fft.fft_mad(x, bad_chans=flagged).mask, bad.mask)


# -------------------------------------------------------------- zero_dm_fft
@pytest.mark.parametrize("nc", [64, 77])
def test_zero_dm_fft(nc):
    x = DynSpec.noise(200, nc, seed=5, mean=50, std=5).to_dtype(np.float32)
    x += np.linspace(0, 10, nc, dtype=np.float32)[None, :] * np.random.default_rng(0).random(
        (200, 1)).astype(np.float32)
    for k in (1, 2, 3):
        f = np.fft.rfft(x.astype(np.float64), axis=1)
        f[:, :k] = 0
        expected = np.fft.irfft(f, nc, axis=1) + x.astype(np.float64).mean(axis=0)
        got = fft.zero_dm_fft(x, modes_to_zero=k, double=True)
        np.testing.assert_allclose(got, expected, atol=1e-4)
    one = fft.zero_dm_fft(x, modes_to_zero=1, double=True)
    np.testing.assert_allclose(one, x - x.mean(1, keepdims=True) + x.mean(0), atol=1e-4)
    u = fft.zero_dm_fft(np.clip(x, 0, 255).astype(np.uint8))
    assert u.dtype == np.uint8
    bp = np.full(nc, 20.0)
    np.testing.assert_allclose(fft.zero_dm_fft(x, bp, 1, double=True).mean(1), 20.0, atol=1e-4)
    with pytest.raises(ValueError):
        fft.zero_dm_fft(x, modes_to_zero=0)


# --------------------------------------------------------- periodic excision
def test_periodic_excision():
    s = DynSpec.noise(4096, 128, seed=6, mean=100, std=10)
    t = np.arange(4096)
    s.data += 4 * np.sin(2 * np.pi * t / 64.0)[:, None]          # broadband, 64 samples
    s.data += 3 * np.sin(2 * np.pi * t / 21.0 + 1)[:, None]      # and a second period
    x = s.to_dtype(np.float32)
    res = fft.periodic_excision(x, return_same_dtype=False)
    k1, k2 = 4096 // 64, round(4096 / 21.0)
    assert k1 in res.bins and k2 in res.bins and len(res.bins) <= 6
    zdm = res.data.mean(1)
    p = np.abs(np.fft.rfft(zdm - zdm.mean())) ** 2
    p0 = np.abs(np.fft.rfft(x.mean(1) - x.mean())) ** 2
    assert p[k1] < 1e-3 * p0[k1]
    wide = fft.periodic_excision(x, width=1)
    assert {k1 - 1, k1, k1 + 1} <= set(wide.bins.tolist()) and wide.data.dtype == np.float32
    noise = DynSpec.noise(4096, 128, seed=7, mean=100, std=10).to_dtype(np.uint8)
    clean = fft.periodic_excision(noise)
    assert clean.bins.size == 0 and np.array_equal(clean.data, noise)


# ------------------------------------------------------------ autocorrelate
@pytest.mark.parametrize("n", [1, 2, 9, 64, 101])
def test_autocorrelate(n):
    x = np.random.default_rng(n).normal(size=(n, 3))
    got = fft.autocorrelate(x, 0)
    keep = n - n // 2
    assert got.shape == (keep, 3)
    d = x - x.mean(0)
    for j in range(3):
        full = np.correlate(d[:, j], d[:, j], mode="full")[n - 1:n - 1 + keep]
        with np.errstate(all="ignore"):
            np.testing.assert_allclose(got[:, j], full / full.max(), atol=1e-12)
    np.testing.assert_allclose(fft.autocorrelate(x.T, 1), got.T, atol=1e-12)


def test_highpass_window():
    w = fft.highpass_window(10)
    assert w.shape == (10,)
    np.testing.assert_allclose(w, 1 - np.blackman(20)[10:])


# ------------------------------------------------------------ iterative MAD
@pytest.mark.parametrize("factor", [2, 4])
def test_iterative_mad(factor):
    s = DynSpec.noise(1024, 512, seed=8, mean=64, std=8)
    s.periodic([50, 51], period=32.0).narrowband([300]).impulse([100, 700])
    pulse = np.zeros(1024)
    pulse[500:504] = 2.0
    s.data += pulse[:, None]
    x = s.to_dtype(np.uint8)
    res = mad.iterative_mad(x, factor)
    assert res.series.shape == (1024,) and np.isfinite(res.series).all()
    assert 0 < res.flagged_fraction < 1
    # A dispersed-free broadband pulse survives; the impulses are removed.
    z = (res.series - np.median(res.series)) / np.std(res.series)
    assert z[500:504].mean() > 3
    assert abs(z[100]) < 3 and abs(z[700]) < 3
    keep = mad.iterative_mad(x, factor, filter_weight_args=False)
    assert keep.series.shape == (1024,)
    with pytest.raises(ValueError):
        mad.iterative_mad(x, 1)
