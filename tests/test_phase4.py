"""Phase 4: Gaussianity tests, spectral kurtosis, channel statistics and
maskers, median fitter — vs NumPy oracles and on synthetic RFI."""

from __future__ import annotations

import numpy as np
import pytest

from quagga import channels as ch
from quagga import fitters, gaussianity as g
from reference import numpy_ref as ref
from synth import DynSpec

DTYPES = [np.uint8, np.uint16, np.float32]


def spec(shape=(4096, 256), seed=0, **kw):
    kw.setdefault("mean", 100.0)
    kw.setdefault("std", 10.0)
    return DynSpec.noise(*shape, seed=seed, **kw)


# --------------------------------------------------------------- fitters
@pytest.mark.parametrize("size", [1, 2, 7, 18, 40])
@pytest.mark.parametrize("mode", ["mirror", "reflect", "nearest", "wrap"])
@pytest.mark.parametrize("n", [1, 5, 37, 200])
def test_median_filter_1d(size, mode, n):
    v = np.random.default_rng(n + size).normal(size=n)
    np.testing.assert_array_equal(fitters.median_filter_1d(v, size, mode),
                                  ref.median_filter_1d(v, size, mode))


def test_median_fitter():
    v = np.sin(np.linspace(0, 6, 300)) + np.random.default_rng(1).normal(0, 0.01, 300)
    v[[40, 41, 200]] += 5
    fit = fitters.median_fitter(v, 19)
    assert np.abs(fit - np.sin(np.linspace(0, 6, 300)))[10:-10].max() < 0.1
    twice = fitters.median_fitter(v, 19, iterations=2)
    np.testing.assert_array_equal(twice, fitters.median_fitter(fit, 19))
    assert fitters.get_fitter("median") is fitters.median_fitter
    assert fitters.get_fitter(len) is len
    with pytest.raises(ValueError):
        fitters.get_fitter("nope")
    with pytest.raises(ValueError):
        fitters.median_fitter(v, 19, iterations=0)
    with pytest.raises(ValueError):
        fitters.median_fitter(np.ones((2, 2)))


# --------------------------------------------------------- skew/kurtosis
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("masked", [False, True])
def test_skew_kurtosis(dtype, masked):
    s = spec((3000, 67)).narrowband([5], amplitude=3).impulse([100])
    x = s.to_dtype(dtype)
    m = np.random.default_rng(2).random(x.shape) < 0.05 if masked else None
    bs = g.skew_kurtosis(x, 1000, winsorize=None, mask=m)
    np.testing.assert_array_equal(bs.limits, [0, 1000, 2000, 3000])
    sk, ku = ref.block_skew_kurt(x, bs.limits, m)
    np.testing.assert_allclose(bs.skew, sk, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(bs.kurtosis, ku, rtol=1e-7, atol=1e-9)
    expected_n = 1000 - (m.reshape(3, 1000, 67).sum(1) if masked else 0)
    np.testing.assert_array_equal(bs.n, expected_n * np.ones((3, 67)))


def test_skew_kurtosis_winsorize_and_constant():
    x = spec((2048, 128)).to_dtype(np.float32)
    x[:, 30] *= 3  # excess variance: clipped variance -> larger kurtosis
    x[:, 31] = 7.0  # constant
    raw = g.skew_kurtosis(x, 1024, winsorize=None)
    w = g.skew_kurtosis(x, 1024, winsorize=(5.0, 40))
    assert (w.kurtosis[:, 30] > raw.kurtosis[:, 30] + 1).all()
    np.testing.assert_allclose(w.kurtosis[:, :30], raw.kurtosis[:, :30])
    assert (w.skew[:, 31] == 0).all() and (w.kurtosis[:, 31] == -3).all()


def test_z_scores_are_standard_normal():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(512, 4000))
    sk, ku = ref.block_skew_kurt(x, [0, 512])
    zs, zk = g.skew_z(sk[0], 512), g.kurtosis_z(ku[0], 512)
    for z in (zs, zk):
        assert abs(z.mean()) < 0.1 and abs(z.std() - 1) < 0.1
    assert np.isnan(g.skew_z(0.1, 7)) and np.isnan(g.kurtosis_z(0.1, 4))


@pytest.mark.parametrize("test", [g.dagostino, g.jarque_bera, g.kurtosis_and_skew])
@pytest.mark.parametrize("detrend", [None, ("median", 40)])
def test_gaussianity_masks(test, detrend):
    s = spec((8192, 256), bandpass=np.linspace(0.5, 1.5, 256))
    x = s.to_dtype(np.float32)
    rng = np.random.default_rng(4)
    x[:, 100] += 150 * (rng.random(8192) < 0.005)   # sparse bursts: skewed, kurtotic
    x[:, 30] += 120 * (rng.random(8192) < 0.01)
    m = test(x, 1024, 4.0, detrend=detrend)
    assert m.shape == x.shape
    assert m[:, 100].mean() > 0.7 and m[:, 30].mean() > 0.7
    # Blocks are flagged as a whole.
    blocks = m.reshape(8, 1024, 256)
    assert (blocks.all(axis=1) == blocks.any(axis=1)).all()
    assert np.delete(m, [30, 100], axis=1).mean() < 0.01
    # A broadband impulse makes its block non-Gaussian in every channel.
    s.impulse([1500, 1501], amplitude=8)
    assert test(s.to_dtype(np.float32), 1024, 4.0, detrend=detrend)[1024:2048].mean() > 0.9


def test_central_limit_masker():
    rng = np.random.default_rng(5)
    v = rng.normal(size=(10, 1000))
    v[3, 10] = 20
    v[4, 600] = -20
    m = g.central_limit_masker(v, 8, sigma=5, chans_per_subband=512)
    assert m.shape == (80, 1000)
    assert m[24:32, 10].all() and m[32:40, 600].all() and m.sum() == 16
    up = g.central_limit_masker(v, 8, sigma=5, remove_lower=False)
    assert up[24:32, 10].all() and not up[:, 600].any()
    # Oracle: per subband median / normal-scaled MAD.
    limits = [0, 500, 1000]
    for c0, c1 in zip(limits[:-1], limits[1:]):
        sub = v[:, c0:c1]
        med = np.median(sub)
        s = np.median(np.abs(sub - med)) * 1.482602218505602
        np.testing.assert_array_equal(m[::8, c0:c1], np.abs(sub - med) > 5 * s)


# ---------------------------------------------------- spectral kurtosis
def power(shape, seed=0, nacc=1):
    rng = np.random.default_rng(seed)
    return (rng.chisquare(2 * nacc, size=shape) / (2 * nacc)).astype(np.float32)


@pytest.mark.parametrize("m,nacc", [(64, 1), (256, 1), (128, 16)])
def test_spectral_kurtosis_statistics(m, nacc):
    p = power((8192, 512), nacc=nacc)
    sk, cnt = g.spectral_kurtosis(p, m, n=nacc)
    assert sk.shape == (8192 // m, 512) and (cnt == m).all()
    var = g.spectral_kurtosis_var(m, nacc)
    assert abs(sk.mean() - 1) < 3 * np.sqrt(var / sk.size) + 1e-3
    assert abs(sk.var() / var - 1) < 0.1
    assert g.spectral_kurtosis_mask(p, m, 4.0, n=nacc).mean() < 0.005


def test_spectral_kurtosis_oracle_and_rfi():
    p = power((1000, 40), seed=1)
    p[:, 3] = 2.0                                       # constant tone: SK ~ 0
    p[:, 7] *= 1 + 0.9 * np.sin(np.arange(1000) / 2)  # modulated: SK > 1
    mask = np.zeros(p.shape, bool)
    mask[10:20, 0] = True
    sk, cnt = g.spectral_kurtosis(p, 300, mask=mask)
    assert sk.shape == (4, 40) and cnt[-1, 0] == 100 and cnt[0, 0] == 290
    x = p.astype(np.float64)
    for b, (b0, b1) in enumerate([(0, 300), (300, 600), (600, 900), (900, 1000)]):
        for j in (0, 3, 7, 20):
            v = x[b0:b1, j][~mask[b0:b1, j]]
            mm = len(v)
            exp = (mm + 1) / (mm - 1) * (mm * (v**2).sum() / v.sum() ** 2 - 1)
            assert sk[b, j] == pytest.approx(exp, rel=1e-6, abs=1e-9)
    fl = g.spectral_kurtosis_mask(p, 250, 3.0, mask=mask)
    assert fl[:, 3].all() and fl[:, 7].all() and fl[10:20, 0].all()


# ------------------------------------------------------- channel stats
def channel_oracle(x, stat):
    xf = x.astype(np.float64)
    q = lambda p: np.quantile(xf, p, axis=0)  # noqa: E731
    mu = xf.mean(0)
    d = xf - mu
    m2 = (d**2).mean(0)
    skew = (d**3).mean(0) / m2**1.5
    kurt = (d**4).mean(0) / m2**2 - 3
    n = x.shape[0]
    if stat == "98-2":
        return q(0.98) - q(0.02)
    if stat == "75-25":
        return (q(0.75) - q(0.25)) / 1.3489795003921634
    if stat == "mad":
        return np.median(np.abs(xf - np.median(xf, 0)), 0) * 1.482602218505602
    if stat == "std":
        return np.sqrt(m2)
    if stat == "trimean":
        return (q(0.25) + 2 * q(0.5) + q(0.75)) / 4
    if stat == "skew":
        return skew
    if stat == "kurtosis":
        return kurt
    if stat == "jarque-bera":
        return n / 6 * (skew**2 + kurt**2 / 4)
    if stat == "dagostino":
        return g.skew_z(skew, n) ** 2 + g.kurtosis_z(kurt, n) ** 2
    if stat == "lag1":
        return (d[1:] * d[:-1]).mean(0) / m2
    if stat == "entropy":
        out = []
        for col in xf.T:
            _, c = np.unique(col, return_counts=True)
            p = c / c.sum()
            out.append(-(p * np.log(p)).sum())
        return np.array(out)
    raise KeyError(stat)


@pytest.mark.parametrize("stat", ["98-2", "75-25", "mad", "std", "trimean", "skew", "kurtosis",
                                  "jarque-bera", "dagostino", "lag1", "entropy"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_channel_stat(stat, dtype):
    x = spec((500, 37)).narrowband([3], amplitude=2).to_dtype(dtype)
    np.testing.assert_allclose(ch.channel_stat(x, stat), channel_oracle(x, stat), rtol=1e-6,
                               atol=1e-6)


def test_channel_stat_aliases_and_mask():
    x = spec((300, 20)).to_dtype(np.float32)
    np.testing.assert_array_equal(ch.channel_stat(x, "stand-dev"), ch.channel_stat(x, "std"))
    np.testing.assert_array_equal(ch.channel_stat(x, "midhing"), ch.channel_stat(x, "midhinge"))
    m = np.zeros(x.shape, bool)
    m[:100] = True
    for stat in ("mean", "mad", "entropy", "90-10"):
        np.testing.assert_allclose(ch.channel_stat(x, stat, mask=m),
                                   ch.channel_stat(x[100:], stat), rtol=1e-6)
    with pytest.raises(ValueError):
        ch.channel_stat(x, "nope")


def test_z_score_flagger():
    v = np.random.default_rng(7).normal(size=100)
    v[10], v[20], v[30] = 50.0, -50.0, np.nan
    both = ch.z_score_flagger(v, 6)
    assert both[[10, 20, 30]].all() and both.sum() == 3
    assert ch.z_score_flagger(v, 6, flag_below=False)[[10, 30]].all()
    assert not ch.z_score_flagger(v, 6, flag_below=False)[20]
    assert ch.z_score_flagger(v, 6, flag_above=False)[20]
    for scale in ("iqr", "std", np.std):
        assert ch.z_score_flagger(v, 3, scale=scale)[10]
    with pytest.raises(ValueError):
        ch.z_score_flagger(v, flag_above=False, flag_below=False)


@pytest.mark.parametrize("test", ["mean", "std", "kurtosis", ("std", "75-25")])
def test_channel_masker(test):
    s = spec((4096, 300), bandpass=np.linspace(0.5, 1.5, 300))
    x = s.to_dtype(np.float32)
    rng = np.random.default_rng(6)
    x[:, 50] += 40 * (rng.random(4096) < 0.02)            # bursty channel
    x[:, 120] = x[:, 120] * 2.5 - 150                      # noisy channel
    x[:, 200] += 60                                        # offset channel
    m = ch.channel_masker(x, test, sigma=6)
    assert m.shape == (300,)
    assert m.sum() <= 5
    expected = {"mean": [200], "std": [50, 120], "kurtosis": [50], ("std", "75-25"): [50, 120]}
    assert m[expected[test if isinstance(test, str) else tuple(test)]].all()
    assert not ch.channel_masker(spec((4096, 300), seed=3).to_dtype(np.float32), test,
                                 sigma=6).any()


def test_filter_weights():
    # jess compares the (smoothed) bandpass with cut_sigma * MAD(bandpass), an
    # absolute level: channels where the band rolls off to ~0 get weight 0.
    rng = np.random.default_rng(8)
    bp = rng.uniform(50, 150, 512)
    bp[:40] = np.linspace(0, 1, 40) ** 4
    bp[-30:] = 0.01
    x = (rng.normal(size=(256, 512)) + bp).astype(np.float32)
    w = ch.filter_weights(x, smooth_sigma=0)
    assert w.dtype == bool and not w[:20].any() and not w[-25:].any() and w[100:400].all()
    tap = ch.filter_weights(x, smooth_sigma=5)
    assert tap[:10].max() < 0.01 and np.allclose(tap[150:350], 1)
    assert ch.filter_weights(x, metric="mean", smooth_sigma=0)[100:400].all()
