"""Phase 2 filters: zero-DM, flattening, STRIPE/filtool stages, jess MAD/SAD,
GPTool flaggers — vs NumPy oracles and on synthetic RFI."""

from __future__ import annotations

import numpy as np
import pytest

from quagga import baseline, flag, mad, stats, stripe
from reference import numpy_ref as ref
from synth import DynSpec, recall_precision

DTYPES = [np.uint8, np.uint16, np.float32]


def spec(shape=(400, 256), seed=0, mean=50.0, std=5.0, **kw):
    return DynSpec.noise(*shape, seed=seed, mean=mean, std=std, **kw)


def close(a, b, rtol=1e-5, atol=1e-4):
    np.testing.assert_allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), rtol=rtol,
                               atol=atol, equal_nan=True)


# -------------------------------------------------------------------- zero-DM
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("masked", [False, True])
def test_zero_dm_mean(dtype, masked):
    x = spec().impulse([10, 200]).to_dtype(dtype)
    mask = np.random.default_rng(1).random(x.shape) < 0.05 if masked else None
    got = baseline.zero_dm(x, mask=mask)
    expected = ref.zero_dm_mean(x, mask)
    if np.dtype(dtype).kind == "u":
        assert got.dtype == dtype
        assert np.abs(got.astype(int) - ref.to_int(expected, dtype).astype(int)).max() <= 1
    else:
        close(got, expected)
    close(baseline.zero_dm(x, mask=mask, dtype=np.float32), expected, 1e-5, 1e-3)


@pytest.mark.parametrize("masked", [False, True])
def test_zero_dm_regress(masked):
    x = spec().to_dtype(np.float32)
    x += (np.sin(np.arange(400) / 9.0)[:, None] * np.linspace(0.5, 2, 256)[None, :]).astype(
        np.float32)
    mask = np.random.default_rng(2).random(x.shape) < 0.05 if masked else None
    got = baseline.zero_dm(x, mask=mask, method="regress")
    close(got, ref.zero_dm_regress(x, mask), 1e-5, 1e-3)
    # The common-mode signal is removed: the zero-DM series is flat.
    assert np.std(got.mean(1)) < 0.2 * np.std(x.mean(1))


def test_zero_dm_bandpass_and_errors():
    x = spec().to_dtype(np.float32)
    bp = np.full(256, 10.0)
    got = baseline.zero_dm(x, bandpass=bp)
    close(got.mean(1), np.full(400, 10.0), 1e-5, 1e-3)
    with pytest.raises(ValueError):
        baseline.zero_dm(x, method="nope")
    with pytest.raises(ValueError):
        baseline.zero_dm(x, method="regress", bandpass=bp)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("method", ["median", "mix"])
@pytest.mark.parametrize("k", [0, 1])
def test_flatten(dtype, method, k):
    x = spec().narrowband([3, 100]).to_dtype(dtype)
    mask = np.random.default_rng(3).random(x.shape) < 0.05
    got = baseline.flatten(x, 64, k, method=method, mask=mask)
    ed, ets = ref.flatten(x, 64, k, method, mask)
    close(got.time_series, ets, 1e-6, 1e-4)
    close(got.data, ed, 1e-5, 1e-3)


def test_flatten_kernel_smooths():
    x = spec().to_dtype(np.float32)
    got = baseline.flatten(x, 0, 7)
    assert got.data.dtype == np.float32
    # Channel medians are smoothed across 7 channels, so they scatter around 0.
    assert abs(np.median(got.data)) < 0.1 and np.abs(np.median(got.data, 0)).max() < 2


# ---------------------------------------------------------------- STRIPE stages
def test_iqr_bounds():
    v = np.arange(10.0)
    assert stripe.iqr_bounds(v, 1.0) == ref.iqr_bounds(v, 1.0) == (2 - 5, 7 + 5)
    lo, hi = stripe.iqr_bounds([1.0, np.nan, 2.0, 3.0], 0.0)
    assert (lo, hi) == (2.0, 3.0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fill", ["noise", "mean", None])
def test_patch_filter_flat(dtype, fill):
    s = spec().dropout([0, 57, 58, 399], value=50)
    x = s.to_dtype(dtype)
    res = stripe.patch_filter(x, fill=fill, seed=3)
    assert res.data.dtype == np.float32
    expected = ref.patch_flat(x)
    np.testing.assert_array_equal(res.flags, expected)
    assert set(np.flatnonzero(res.flags)) == {0, 1, 56, 57, 58, 59, 398, 399}
    np.testing.assert_array_equal(res.data[~expected], x[~expected].astype(np.float32))
    if fill == "mean":
        good = x[~expected].astype(np.float64)
        close(res.data[57], good.mean(0), 1e-5, 1e-3)
    elif fill == "noise":
        assert res.data[57].std() > 0
    else:
        np.testing.assert_array_equal(res.data, x.astype(np.float32))


def test_patch_filter_zero_dm():
    s = spec((2000, 64)).impulse([500, 1300], amplitude=3)
    x = s.to_dtype(np.float32)
    res = stripe.patch_filter(x, method="zero_dm", threshold=5, width=0.1, tsamp=0.001)
    assert {500, 1300} <= set(np.flatnonzero(res.flags))
    assert res.flags.sum() <= 10
    with pytest.raises(ValueError):
        stripe.patch_filter(x, method="zero_dm")


def test_patch_filter_inplace_and_threads():
    x = spec().dropout([5]).to_dtype(np.float32)
    a = stripe.patch_filter(x, seed=1, nthreads=1).data
    y = x.copy()
    b = stripe.patch_filter(y, seed=1, inplace=True, nthreads=4).data
    assert b is y
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        stripe.patch_filter(x.astype(np.float64), inplace=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_skf(dtype):
    s = spec((800, 300))
    rng = np.random.default_rng(5)
    s.data[:, [7, 150]] += rng.exponential(15, (800, 2))  # skewed
    s.data[:, 220] = 50.0  # zero variance
    x = s.to_dtype(dtype)
    res = stripe.skf(x, 4.0, seed=2)
    bad, mean, var = ref.skf_flags(x, 4.0)
    np.testing.assert_array_equal(res.chan_mask, bad)
    assert {7, 150, 220} <= set(np.flatnonzero(res.chan_mask))
    good = ~bad
    expected = (x[:, good].astype(np.float64) - mean[good]) / np.sqrt(var[good])
    close(res.data[:, good], expected, 1e-5, 1e-4)
    noise = res.data[:, bad]
    assert abs(noise.mean()) < 0.1 and abs(noise.std() - 1) < 0.1
    assert np.all(stripe.skf(x, 4.0, fill="mean").data[:, bad] == 0)
    assert not stripe.skf(x, -1).chan_mask[[7, 150]].any()


def test_skf_thread_invariant():
    x = spec((500, 200)).narrowband([3, 9]).to_dtype(np.uint8)
    a = stripe.skf(x, 2.0, seed=4, nthreads=1)
    b = stripe.skf(x, 2.0, seed=4, nthreads=7)
    np.testing.assert_array_equal(a.data, b.data)
    np.testing.assert_array_equal(a.chan_mask, b.chan_mask)


def test_equalize():
    x = spec(bandpass=np.linspace(0.5, 2, 256)).to_dtype(np.float32)
    x[:, 4] = 3.0
    y = stripe.equalize(x)
    close(y[:, 5:].mean(0), 0, 0, 1e-4)
    close(y[:, 5:].std(0), 1, 1e-4, 1e-4)
    assert np.all(y[:, 4] == 0)


@pytest.mark.parametrize("width", [0.002, 0.05, 0.5])
def test_baseline_filter(width):
    t = np.arange(1000)
    x = spec((1000, 64)).to_dtype(np.float32)
    x += (5 * np.sin(t / 80.0))[:, None].astype(np.float32) * np.linspace(0.5, 1.5, 64,
                                                                          dtype=np.float32)
    got = stripe.baseline_filter(x, width, 0.001)
    close(got, ref.baseline_filter(x, width, 0.001), 1e-4, 1e-3)
    if 3 <= int(width / 0.001) <= 100:  # window well below the 500-sample period
        assert np.std(got.mean(1)) < 0.3 * np.std(x.mean(1))
    y = x.copy()
    assert stripe.baseline_filter(y, width, 0.001, inplace=True) is y


def test_baseline_filter_normalize():
    x = spec((1000, 64)).to_dtype(np.float32)
    got = stripe.baseline_filter(x, 0.05, 0.001, normalize=True)
    assert np.isfinite(got).all()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_rescale(dtype):
    x = spec().to_dtype(np.float32) * 3 - 7
    y = stripe.rescale(x, 64, 3, dtype=dtype)
    assert y.dtype == dtype
    assert abs(y.mean() - 64) < 0.1 and abs(y.std() - 3) < 0.1
    xi = spec().to_dtype(np.uint8)
    yi = stripe.rescale(xi, 100, 10)
    assert yi.dtype == np.uint8 and abs(yi.mean() - 100) < 0.2


def test_stripe_pipeline():
    s = spec((1600, 512), mean=100, std=6)
    t = np.arange(1600)
    s.data += (8 * np.sin(2 * np.pi * t / 2500))[:, None]
    rng = np.random.default_rng(7)
    s.data[:, [40, 41, 300]] += rng.exponential(25, (1600, 3))
    s.dropout([900], value=0)
    x = s.to_dtype(np.uint8)
    res = stripe.stripe(x, 1.31072e-3, block_size=800, iqr_threshold=4, width=0.5)
    assert res.data.dtype == np.uint8 and res.data.shape == x.shape
    assert res.chan_mask.shape == (2, 512)
    for b in range(2):
        assert set(np.flatnonzero(res.chan_mask[b])) == {40, 41, 300}
    assert set(np.flatnonzero(res.sample_mask)) == {899, 900, 901}
    assert abs(res.data.mean() - 64) < 0.2 and abs(res.data.std() - 3) < 0.2
    # Baseline removed: the zero-DM series has no slow sine left.
    z = res.data.astype(np.float64).mean(1)
    assert np.abs(np.corrcoef(z, np.sin(2 * np.pi * t / 2500))[0, 1]) < 0.2
    again = stripe.stripe(x, 1.31072e-3, block_size=800, nthreads=1)
    np.testing.assert_array_equal(res.data, again.data)


def test_stripe_options():
    x = spec((500, 64)).to_dtype(np.float32)
    res = stripe.stripe(x, 1e-3, block_size=300, patch=None, width=0.0)
    assert res.data.dtype == np.float32 and res.chan_mask.shape == (2, 64)
    assert not res.sample_mask.any()
    assert stripe.stripe(x, 1e-3, dtype=np.uint8).data.dtype == np.uint8
    with pytest.raises(ValueError):
        stripe.stripe(x, 1e-3, block_size=0)


# ------------------------------------------------------------------ jess MAD
def test_subband_limits():
    np.testing.assert_array_equal(mad.subband_limits(4000, 256)[:3], [0, 267, 534])
    assert mad.subband_limits(4000, 256)[-1] == 4000 and len(mad.subband_limits(4000, 256)) == 16
    np.testing.assert_array_equal(mad.subband_limits(100, 256), [0, 100])
    np.testing.assert_array_equal(mad.subband_limits(37, 8), [0, 10, 19, 28, 37])


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_mad_spectra_flat(dtype):
    # Bursty narrowband: persistent offsets are removed by the flattening, and
    # so are broadband impulses (each spectrum's median is subtracted).
    s = spec((600, 512), seed=3).narrowband([10, 300], amplitude=8, samples=slice(200, 260))
    s.drifting(start_chan=100, drift=0.4, amplitude=10)
    x = s.to_dtype(dtype)
    res = mad.mad_spectra_flat(x, 128, 3.0)
    assert res.data.dtype == dtype
    recall, _ = recall_precision(res.mask, s.mask)
    assert recall > 0.9
    # Noise-only data: false-positive rate near the Gaussian 3-sigma tail.
    clean = mad.mad_spectra_flat(spec((600, 512), seed=9).to_dtype(dtype), 128, 3.0)
    assert clean.mask.mean() < 0.02
    f = mad.mad_spectra_flat(x, 128, 3.0, return_same_dtype=False, no_time_detrend=True,
                             time_median_size=5)
    assert f.data.dtype == np.float32
    with pytest.raises(ValueError):
        mad.mad_spectra_flat(x.astype(np.uint8), flatten_to=300)


def test_mad_time():
    s = spec((1024, 64), seed=4)
    s.data[256:384, 10] += np.random.default_rng(0).normal(0, 30, 128)
    x = s.to_dtype(np.float32)
    m, vals = mad.mad_time(x, 6, 128, return_values=True)
    assert vals.shape == (8, 64)
    assert m[256:384, 10].all() and m.sum() == 128
    assert mad.mad_time(x[:1000], 6, 128).shape == (1000, 64)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_mad_time_cutter(dtype):
    s = spec((512, 32), seed=5).impulse([100], amplitude=30)
    x = s.to_dtype(dtype)
    res = mad.mad_time_cutter(x, 256, 5)
    assert res.data.dtype == dtype
    assert res.mask[100].all() and res.mask.sum() < 60
    xf = x.astype(np.float64)
    med = np.median(xf[:256], 0)
    thr = med + 5 * np.median(np.abs(xf[:256] - med), 0) * stats.MAD_TO_STD
    if dtype == np.float32:
        close(res.data[100], thr, 1e-5, 1e-3)
    assert np.all(res.data[~res.mask] == x[~res.mask])


@pytest.mark.parametrize("axis", [0, 1])
def test_sad(axis):
    s = spec((256, 256), seed=6)
    if axis == 0:
        s.impulse([60], amplitude=20)
        res = mad.sad_time(s.to_dtype(np.float32), 128, 33, 4)
        assert res.mask[60].mean() > 0.9
    else:
        s.narrowband([70], amplitude=20)
        res = mad.sad_spectra(s.to_dtype(np.float32), 128, 33, 4)
        assert res.mask[:, 70].mean() > 0.9
    assert res.mask.mean() < 0.02


def test_savgol_interp_matches_oracle():
    x = spec((120, 50)).to_dtype(np.float32)
    for axis in (0, 1):
        close(stats.savgol_filter(x, 11, 2, axis, mode="interp"),
              ref.savgol_interp(x, 11, 2, axis), 1e-5, 1e-3)
    with pytest.raises(ValueError):
        stats.savgol_filter(x[:5], 11, 2, 0, mode="interp")


# --------------------------------------------------------------- GPTool flags
def test_robust_stats():
    v = np.random.default_rng(0).normal(3, 2, 200000)
    c, r = flag.robust_stats(v, "mad")
    assert abs(c - 3) < 0.05 and abs(r - 2) < 0.05
    # Histogram mode: accurate to about a bin width (4 * rms / n**(1/3)).
    c, r = flag.robust_stats(v, "histogram")
    assert abs(c - 3) < 0.4 and abs(r - 2) < 0.15
    assert np.isnan(flag.robust_stats([], "mad")[0])
    with pytest.raises(ValueError):
        flag.robust_stats(v, "nope")


def test_flag_series_and_multipoint():
    v = np.zeros(100) + np.random.default_rng(1).normal(0, 1, 100)
    v[[10, 50, 51]] = 20
    single = flag.flag_series(v, 5)
    assert set(np.flatnonzero(single)) == {10, 50, 51}
    pair = flag.flag_series(v, 5, consecutive=2)
    assert set(np.flatnonzero(pair)) == {50, 51}


def test_post_processing():
    f = np.zeros(30, bool)
    f[[10, 11, 12, 14]] = True
    sm = flag.smooth_flags(f, 5, 0.5)
    assert sm[8:16].all() and not sm[:8].any() and not sm[16:].any()
    g = np.zeros(40, bool)
    g[5] = True
    g[20:30] = True
    narrow = flag.keep_narrow(g, 2, 1)
    # The centred window sees only the burst edge at its first samples.
    assert narrow[5] and not narrow[22:28].any()


def test_channel_and_sample_flagging():
    s = spec((1000, 256), mean=100, std=5,
             bandpass=1 + 0.5 * np.sin(np.linspace(0, 3, 256)))
    s.narrowband([30, 31, 200], amplitude=8).impulse([100, 700], amplitude=3)
    x = s.to_dtype(np.float32)
    chans = flag.flag_channels(x, 5.0)
    assert set(np.flatnonzero(chans)) == {30, 31, 200}
    times = flag.flag_samples(x, 5.0, chan_mask=chans)
    assert set(np.flatnonzero(times)) == {100, 700}
    z = flag.zero_dm_series(x, chans)
    close(z, x[:, ~chans].astype(np.float64).mean(1), 1e-9, 1e-6)
    conf = flag.subband_confirm(x, times, center=float(np.median(z)),
                                cut=5 * flag.robust_stats(z)[1], nsub=8, ndetect=4,
                                chan_mask=chans)
    assert conf[100] and conf[700]


def test_gptool_pipeline():
    s = spec((1000, 256), mean=100, std=5)
    s.narrowband([30, 200], amplitude=8).impulse([100, 700], amplitude=3)
    x = s.to_dtype(np.uint8)
    res = flag.gptool(x, chan_threshold=5, time_threshold=5)
    assert {30, 200} <= set(np.flatnonzero(res.chan_mask))
    assert {100, 700} <= set(np.flatnonzero(res.time_mask))
    assert res.data.dtype == np.float32
    np.testing.assert_allclose(res.data[100], res.data[700])
    zero = flag.gptool(x, chan_threshold=5, time_threshold=5, replace="zero")
    assert np.all(zero.data[100] == 0) and np.all(zero.data[:, 30] == 0)


# ------------------------------------------------------------------------ IQRM
@pytest.mark.parametrize("seed", range(20))
def test_iqrm_mask_matches_oracle(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 400))
    x = rng.normal(1, 0.1, n)
    k = int(rng.integers(0, max(1, n // 8)))
    x[rng.integers(0, n, k)] += rng.exponential(1.0, k)
    if seed % 3 == 0:
        x = np.round(x, 1)  # ties
    if seed % 4 == 0:
        x[rng.integers(0, n, 2)] = np.nan
    r = int(rng.integers(1, max(2, n // 3)))
    t = float(rng.uniform(1, 5))
    np.testing.assert_array_equal(flag.iqrm_mask(x, r, t), ref.iqrm_mask(x, r, t))


def test_iqrm_on_dynspec():
    s = spec((1000, 512), seed=11, bandpass=1 + 0.3 * np.sin(np.linspace(0, 4, 512)))
    s.narrowband([40, 41, 300], amplitude=4, samples=slice(0, 600))
    s.periodic([450], period=37, amplitude=4)
    x = s.to_dtype(np.uint8)
    m = flag.iqrm(x)
    assert {40, 41, 300, 450} <= set(np.flatnonzero(m))
    assert m.sum() <= 10
    assert flag.iqrm(x, ignore=[7])[7]
    for stat in flag.IQRM_STATS:
        assert flag.iqrm(x, 51, 3.0, stat=stat).shape == (512,)
    clean = flag.iqrm(spec((1000, 512), seed=12).to_dtype(np.uint8))
    assert clean.sum() <= 3
    with pytest.raises(ValueError):
        flag.iqrm(x, stat="nope")
    with pytest.raises(ValueError):
        flag.iqrm_mask([1.0, 2.0], 0)
