"""quagga.flag detectors vs NumPy oracles and on synthetic RFI."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
from reference import numpy_ref as ref
from synth import DynSpec, recall_precision

from quagga import _core, flag, stats

DTYPES = [np.uint8, np.uint16, np.float32]
MAD = stats.MAD_TO_STD


def spec(nchans=256, nsamples=2048, seed=0, **kw):
    return DynSpec.noise(nchans, nsamples, seed=seed, mean=100, std=5, **kw)


def robust_z_flags(v, sigma, side="both"):
    ok = np.isfinite(v)
    med = np.median(v[ok])
    s = np.median(np.abs(v[ok] - med)) * MAD
    d = v - med
    with np.errstate(invalid="ignore"):
        hit = {
            "both": np.abs(d) > sigma * s,
            "high": d > sigma * s,
            "low": d < -sigma * s,
        }[side]
    return hit | ~ok


# ------------------------------------------------------------------ contract
DETECTORS = {
    "channels": lambda x, **k: flag.channels(x, "std", **k),
    "channels_frame": lambda x, **k: flag.channels(
        x, ("skew", "kurtosis"), frame=300, **k
    ),
    "samples": lambda x, **k: flag.samples(x, **k),
    "samples_window": lambda x, **k: flag.samples(x, window=31, frame=500, **k),
    "spectra": lambda x, **k: flag.spectra(
        x, chans_per_subband=64, window=5, **k
    ),
    "broadband": lambda x, **k: flag.broadband(x, window=101, **k),
    "patches": lambda x, **k: flag.patches(x, **k),
    "spectral_kurtosis": lambda x, **k: flag.spectral_kurtosis(x, 128, **k),
    "sumthreshold": lambda x, **k: flag.sumthreshold(x, iterations=2, **k),
    "sumthreshold_median": lambda x, **k: flag.sumthreshold(
        x, background="median", smoothing=(9, 15), **k
    ),
    "arpls_st": lambda x, **k: flag.arpls_st(x, **k),
}


@pytest.fixture(scope="module")
def rfi():
    s = spec(200, 1500, seed=1)
    s.narrowband([20, 21], amplitude=3).narrowband(
        [90], samples=slice(400, 700), amplitude=4
    )
    s.impulse([100, 800], amplitude=4)
    s.dropout([1200])
    return s


@pytest.mark.parametrize("name", sorted(DETECTORS))
@pytest.mark.parametrize("dtype", DTYPES)
def test_detector_contract(rfi, name, dtype):
    det = DETECTORS[name]
    x = rfi.to_dtype(dtype)
    got = det(x)
    assert (
        got.shape == x.shape and got.dtype == np.bool_ and got.flags.writeable
    )
    # Thread count does not matter.
    np.testing.assert_array_equal(got, det(x, nthreads=3))
    # Input flags are never returned; non-contiguous input is accepted.
    m = np.zeros(x.shape, bool)
    m[:, 1190:1210] = True
    m[50] = True
    new = det(x, mask=m)
    assert not (new & m).any()
    np.testing.assert_array_equal(det(np.asfortranarray(x)), got)


# ------------------------------------------------------------------ channels
@pytest.mark.parametrize(
    "stat",
    [
        "mean",
        "median",
        "std",
        "mad",
        "iqr",
        "skew",
        "kurtosis",
        "lag1",
        "dagostino",
        "jarque_bera",
    ],
)
def test_channels_matches_oracle(stat):
    s = spec(300, 1000, seed=2).narrowband([10, 11, 200], amplitude=2)
    x = s.to_dtype(np.float32)
    got = flag.channels(x, stat, 3.0, detrend=None)
    xf = x.astype(np.float64)
    mo = ref.moments(xf, None, 1)
    n, mean, var, skew, kurt, lag1 = mo
    q = np.quantile(xf, [0.25, 0.5, 0.75], axis=1)
    values = {
        "mean": mean,
        "median": q[1],
        "std": np.sqrt(var),
        "mad": np.median(np.abs(xf - q[1][:, None]), axis=1) * MAD,
        "iqr": (q[2] - q[0]) * stats.IQR_TO_STD,
        "skew": skew,
        "kurtosis": kurt,
        "lag1": lag1,
        "dagostino": np.sqrt(
            flag._skew_z(skew, n) ** 2 + flag._kurtosis_z(kurt, n) ** 2
        ),
        "jarque_bera": np.sqrt(n / 6 * (skew**2 + kurt**2 / 4)),
    }[stat]
    expected = robust_z_flags(values, 3.0)
    np.testing.assert_array_equal(
        got, np.repeat(expected[:, None], x.shape[1], axis=1)
    )


def test_channels_finds_bad_channels():
    s = spec(512, 2048, seed=3, bandpass=np.linspace(0.5, 1.5, 512))
    s.narrowband([40, 41, 300], amplitude=2)
    x = s.to_dtype(np.float32)
    # The injection shifts the level and slightly widens the spread.
    for stat in ("mean", "median", "std"):
        got = flag.channels(x, stat)[:, 0]
        assert got[[40, 41, 300]].all(), stat
        assert got.sum() <= 6, stat
    # IQRM: one-sided, robust to a run of bad neighbours.
    s2 = spec(512, 2048, seed=4)
    s2.data[100:130] = 100 + 1.5 * (
        s2.data[100:130] - 100
    )  # 30 noisy neighbours
    got = flag.channels(
        s2.to_dtype(np.float32), "std", method="iqrm", detrend=None
    )[:, 0]
    assert got[100:130].all() and got.sum() < 40


def test_channels_iqrm_matches_oracle():
    x = (
        spec(400, 500, seed=5)
        .narrowband([3, 77, 78], amplitude=3)
        .to_dtype(np.float32)
    )
    got = flag.channels(x, "std", 3.0, method="iqrm", radius=40, detrend=None)[
        :, 0
    ]
    std = np.sqrt(ref.moments(x, None, 1)[2])
    np.testing.assert_array_equal(got, ref.iqrm_mask(std, 40, 3.0))


def test_channels_frames_detrend_and_callables():
    s = spec(128, 4000, seed=6, bandpass=np.linspace(0.5, 2.0, 128))
    s.narrowband([30], amplitude=3, samples=slice(1000, 2000))
    x = s.to_dtype(np.float32)
    got = flag.channels(x, "std", frame=1000)
    assert got[30, 1000:2000].all() and not got[30, :1000].any()
    # Blocks of 1000 + a 1500-sample tail joined to the last block.
    assert list(flag._blocks(4400, 1000)) == [0, 1000, 2000, 3000, 4400]
    assert list(flag._blocks(4500, 1000)) == [0, 1000, 2000, 3000, 4000, 4500]
    assert list(flag._blocks(4600, 1000)) == [0, 1000, 2000, 3000, 4000, 4600]
    custom = flag.channels(
        x,
        lambda b, m: b.max(axis=1) - b.min(axis=1),
        side="high",
        detrend=lambda v: np.full_like(v, np.median(v)),
    )
    assert custom.shape == x.shape
    # A constant channel has undefined skewness: flagged.
    x[5] = 7
    assert flag.channels(x, "skew")[5].all()
    with pytest.raises(ValueError):
        flag.channels(x, "nope")
    with pytest.raises(ValueError):
        flag.channels(x, "std", method="nope")


def test_entropy():
    x = np.zeros((3, 8), np.uint8)
    x[1] = [0, 1, 0, 1, 0, 1, 0, 1]
    x[2] = np.arange(8)
    e = flag._entropy(x, None)
    np.testing.assert_allclose(e, [0, np.log(2), np.log(8)])
    np.testing.assert_allclose(flag._entropy(x.astype(np.float32), None), e)
    m = np.zeros(x.shape, bool)
    m[2, 4:] = True
    assert flag._entropy(x, m)[2] == pytest.approx(np.log(4))


def test_entropy_uint8_mask_matches_generic_path():
    x = spec(300, 500, seed=24).to_dtype(np.uint8)
    m = np.random.default_rng(0).random(x.shape) < 0.3
    m[7] = True
    np.testing.assert_allclose(
        flag._entropy(x, m), flag._entropy(x.astype(np.uint16), m), rtol=1e-12
    )


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_nthreads_reaches_every_step():
    code = """
import numpy as np
from quagga import clean, flag
x = np.random.default_rng(0).normal(100, 5, (64, 2048)).astype("f4")
flag.channels(x, nthreads=1)
clean.periodic(x, nthreads=1)
s = open("/proc/self/status").read()
print(s.split("Threads:")[1].split()[0])
"""
    env = {**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"}
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert out.split()[-1] == "1"


# ---------------------------------------------------------- samples / spectra
@pytest.mark.parametrize("side", ["both", "high", "low"])
def test_samples_matches_oracle(side):
    x = (
        spec(50, 3000, seed=7)
        .impulse([10, 20], amplitude=6, chans=slice(0, 25))
        .to_dtype(np.float32)
    )
    got = flag.samples(x, 4.0, side=side)
    xf = x.astype(np.float64)
    med = np.median(xf, axis=1, keepdims=True)
    mad = np.median(np.abs(xf - med), axis=1, keepdims=True) * MAD
    d = xf - med
    exp = {
        "both": np.abs(d) > 4 * mad,
        "high": d > 4 * mad,
        "low": d < -4 * mad,
    }[side]
    np.testing.assert_array_equal(got, exp)
    if side != "low":
        assert got[:25, [10, 20]].mean() > 0.9


def test_samples_window_follows_baseline():
    s = spec(20, 4000, seed=8)
    s.data += np.linspace(0, 200, 4000)[None, :]  # strong drift
    s.impulse([1234], amplitude=8)
    x = s.to_dtype(np.float32)
    # Without a window the drift inflates the MAD and hides the impulse.
    assert flag.samples(x)[:, 1234].mean() < 0.5
    got = flag.samples(x, window=51)
    assert got[:, 1234].all() and got.mean() < 0.001


def test_spectra_matches_oracle():
    s = spec(200, 400, seed=9, bandpass=np.linspace(0.5, 1.5, 200))
    s.narrowband([50], amplitude=8, samples=slice(0, 100))
    x = s.to_dtype(np.float32)
    got = flag.spectra(x, 3.0, chans_per_subband=64, iterations=1)
    d = x.astype(np.float32) - np.median(x, axis=1).astype(np.float32)[:, None]
    limits = stats.subband_limits(200, 64)
    mad, med = ref.subband_mad(d.T, limits, None)
    widths = np.diff(limits)
    dev = d.astype(np.float64) - np.repeat(med.T, widths, axis=0)
    expected = np.abs(dev) > np.repeat(3.0 * mad.T, widths, axis=0)
    np.testing.assert_array_equal(got, expected)
    assert got[50, :100].all()


def test_spectra_iterations_and_window():
    s = spec(256, 2000, seed=10)
    s.narrowband(
        [30, 31], amplitude=4, samples=slice(0, 800)
    )  # biases the channel median
    x = s.to_dtype(np.float32)
    one = flag.spectra(x, iterations=1)
    three = flag.spectra(x, iterations=3)
    # Re-estimating the channel level without the flags finds more of the RFI.
    assert three[30:32, :800].mean() > one[30:32, :800].mean() + 0.1
    assert three[30:32, 800:].mean() < 0.05
    smooth = flag.spectra(x, window=9, iterations=3)
    assert abs(smooth[30:32, :800].mean() - three[30:32, :800].mean()) < 0.05


def test_broadband_matches_oracle():
    s = spec(64, 5000, seed=11).impulse([100, 101, 3000], amplitude=1.5)
    x = s.to_dtype(np.float32)
    got = flag.broadband(x, 4.0)
    z = x.astype(np.float64).mean(axis=0)
    expected = robust_z_flags(z, 4.0)
    np.testing.assert_array_equal(got[0], expected)
    assert (
        got[:, [100, 101, 3000]].all()
        and got.sum(axis=0).astype(bool).sum() <= 5
    )
    # consecutive=2 keeps only pairs.
    pair = flag.broadband(x, 4.0, consecutive=2)[0]
    assert pair[[100, 101]].all() and not pair[3000]
    assert flag.broadband(x, 4.0, method="histogram")[:, 3000].all()


def test_robust_histogram():
    v = np.random.default_rng(0).normal(3, 2, 100000)
    c, s = flag._robust(v, "histogram")
    assert c == pytest.approx(3, abs=0.2) and s == pytest.approx(2, rel=0.1)
    assert np.isnan(flag._robust(np.array([np.nan]))[0])


def test_robust_histogram_ignores_corrupt_values():
    v = np.random.default_rng(0).normal(3, 2, 10000)
    expected = flag._robust(v, "histogram")
    v[5] = 1e30
    assert flag._robust(v, "histogram") == pytest.approx(expected, rel=0.01)


def test_broadband_ignores_steps_in_the_mask():
    bp = 1 + 0.8 * np.sin(np.linspace(0, np.pi, 128))
    x = spec(128, 4000, seed=22).data * bp[:, None]
    m = np.zeros(x.shape, bool)
    m[50:80, 1000:1100] = True
    assert flag.broadband(x, 5.0, mask=m)[0].sum() <= 2


@pytest.mark.parametrize("dtype", [np.uint8, np.int16])
@pytest.mark.parametrize("std", [0.5, 0.6, 0.7])
def test_coarsely_quantised_noise_is_not_flagged(std, dtype):
    x = np.rint(np.random.default_rng(0).normal(8, std, (64, 4096)))
    x[3, 100] = 60
    x = x.astype(dtype)
    for fn in (flag.samples, flag.spectra, flag.sumthreshold):
        got = fn(x)
        assert got[3, 100] and got.mean() < 0.01, fn.__name__


def test_sumthreshold_without_background_spares_constant_data():
    x = np.full((16, 200), 100, np.uint8)
    assert not flag.sumthreshold(x, background=None).any()


def test_patches():
    s = spec(64, 1000, seed=12).dropout([10, 500])
    x = s.to_dtype(np.uint8)
    got = flag.patches(x)
    np.testing.assert_array_equal(
        np.flatnonzero(got[0]), [9, 10, 11, 499, 500, 501]
    )
    assert got.all(axis=0).sum() == 6
    # Samples that are flagged already do not spread.
    assert not flag.patches(x, mask=got).any()


# ---------------------------------------------------------- spectral kurtosis
def power(shape, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=shape) ** 2 + rng.normal(size=shape) ** 2).astype(
        np.float32
    )


def test_spectral_kurtosis_values_and_rates():
    x = power((64, 8192))
    got, sk, cnt = flag.spectral_kurtosis(x, 256, return_values=True)
    assert sk.shape == (32, 64) and (cnt == 256).all()
    b = x[:, :256].astype(np.float64)
    s1, s2 = b.sum(axis=1), (b**2).sum(axis=1)
    np.testing.assert_allclose(
        sk[0], (256 + 1) / 255 * (256 * s2 / s1**2 - 1), rtol=1e-6
    )
    assert abs(np.mean(sk) - 1) < 0.01
    assert (
        got.mean() < 0.02
    )  # 3-sigma Gaussian approximation of a skewed distribution
    # A continuous-wave tone (constant power) has SK < 1.
    x[5, 1024:2048] = 3.0 + 0.1 * x[5, 1024:2048]
    assert flag.spectral_kurtosis(x, 256)[5, 1024:2048].all()


# --------------------------------------------------------------- SumThreshold
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("window", [1, 2, 3, 8])
@pytest.mark.parametrize("absolute", [False, True])
def test_sumthreshold_pass_matches_oracle(axis, window, absolute):
    rng = np.random.default_rng(window)
    x = rng.normal(size=(67, 129)).astype(np.float32)
    x[rng.random(x.shape) < 0.02] = np.nan
    m = rng.random(x.shape) < 0.05
    got, added = _core.sumthreshold_pass(x, m, axis, window, 1.2, absolute, 0)
    exp = ref.sumthreshold_pass(x, m, axis, window, 1.2, absolute)
    np.testing.assert_array_equal(got, exp)
    assert added == (exp & ~m).sum()


def test_sumthreshold_core_matches_oracle():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(90, 120)).astype(np.float32)
    x[rng.random(x.shape) < 0.03] += 3
    got = flag._sumthreshold(
        x, np.zeros(x.shape, bool), 3.0, (1, 2, 4, 8), 1.5, [1, 0], True, 0
    )
    m = np.zeros(x.shape, bool)
    for w, chi in zip(
        (1, 2, 4, 8), 3.0 / 1.5 ** np.log2([1, 2, 4, 8]), strict=True
    ):
        for ax in [1] if w == 1 else [1, 0]:
            m = ref.sumthreshold_pass(x, m, ax, w, chi, True)
    np.testing.assert_array_equal(got, m)
    # background=None, one iteration: thresholds from the residual's MAD.
    noise = np.median(np.abs(x - np.median(x))) * MAD
    got2 = flag.sumthreshold(
        x,
        3.0 / noise * noise,
        windows=(1, 2, 4, 8),
        background=None,
        iterations=1,
    )
    exp2 = flag._sumthreshold(
        x,
        np.zeros(x.shape, bool),
        3.0 * noise,
        (1, 2, 4, 8),
        1.5,
        [1, 0],
        True,
        0,
    )
    np.testing.assert_array_equal(got2, exp2)


def test_sumthreshold_finds_rfi(dynspec):
    x = (100 + 5 * dynspec.data).astype(np.float32)
    got = flag.sumthreshold(x)
    r, p = recall_precision(got, dynspec.mask)
    assert r > 0.8 and p > 0.6
    clean = flag.sumthreshold(spec(256, 1024, seed=14).to_dtype(np.float32))
    assert clean.mean() < 0.002
    high = flag.sumthreshold(x, side="high")
    assert high[20:23].mean() > 0.9 and high.mean() < got.mean()
    with pytest.raises(ValueError):
        flag.sumthreshold(x, background="nope")


def test_ksigma():
    rng = np.random.default_rng(4)
    for sd in (0.01, 1.0, 50.0):
        v = rng.normal(3, sd, 200_000)
        v[:2000] += 20 * sd
        assert flag._ksigma(v) == pytest.approx(sd, rel=0.03)
    assert np.isnan(flag._ksigma([np.nan]))


def test_arpls_st_finds_rfi():
    bp = 1 + 0.3 * np.sin(np.linspace(0, 5, 512))
    s = DynSpec.noise(512, 2048, seed=6, mean=100, std=5, bandpass=bp)
    s.narrowband([100, 101], amplitude=4)
    s.narrowband([300], amplitude=3, samples=slice(500, 900))
    s.impulse([1000], amplitude=6)
    x = s.to_dtype(np.float32)
    m = flag.arpls_st(x)
    assert m[[100, 101]].all()  # band RFI: whole channels
    assert m[300, 500:900].mean() > 0.9  # blob
    assert m[:, 1000].mean() > 0.9  # broadband burst
    assert m.mean() < 0.15


def test_arpls_st_spares_pure_noise():
    x = spec(512, 1024, seed=23).to_dtype(np.float32)
    assert flag.arpls_st(x).mean() < 0.02
