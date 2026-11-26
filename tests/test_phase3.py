"""Phase 3: SumThreshold family and the SIR operator — vs NumPy oracles and on
synthetic RFI."""

from __future__ import annotations

import numpy as np
import pytest

from quagga import masks, stats, sumthreshold as st
from reference import numpy_ref as ref
from synth import DynSpec, recall_precision


def residual(shape=(300, 200), seed=0):
    """Unit-variance noise with injected positive RFI and its truth mask."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=shape)
    truth = np.zeros(shape, bool)
    truth[:, 37] = True                     # weak narrowband
    x[:, 37] += 1.5
    truth[150:153, :] = True                # broadband burst
    x[150:153, :] += 2.0
    truth[40:120, 120:124] = True           # faint blob
    x[40:120, 120:124] += 1.0
    truth[250, 10] = True                   # single strong spike
    x[250, 10] += 12
    return x, truth


# ---------------------------------------------------------- one pass (kernel)
@pytest.mark.parametrize("shape", [(1, 1), (7, 13), (129, 67), (40, 300)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("window", [1, 2, 5, 16])
@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("skip_last", [False, True])
def test_pass_matches_oracle(shape, axis, window, absolute, skip_last):
    rng = np.random.default_rng(hash((shape, axis, window)) % 2**32)
    x = rng.normal(size=shape)
    x[rng.random(shape) < 0.05] += 4
    x[rng.random(shape) < 0.05] -= 4
    x[rng.random(shape) < 0.01] = np.nan
    m = rng.random(shape) < 0.1
    chi = 0.8
    expected = ref.sumthreshold_pass(x, m, axis, window, chi, absolute, skip_last)
    for dtype in (np.float64, np.float32):
        got = st.sumthreshold_pass(x.astype(dtype), window, chi, axis, mask=m,
                                   absolute=absolute, skip_last=skip_last)
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("window", [3, 64, 100])
def test_pass_long_time_lanes(window):
    # Longer than one row block (max(512, 8 * window) rows): blocks restart
    # the running sums; flags must still match the direct sums.
    rng = np.random.default_rng(window)
    x = rng.normal(size=(2100, 37))
    x[rng.random(x.shape) < 0.02] += 3
    m = rng.random(x.shape) < 0.1
    for skip_last in (False, True):
        got = st.sumthreshold_pass(x, window, 0.3, 0, mask=m, skip_last=skip_last)
        np.testing.assert_array_equal(
            got, ref.sumthreshold_pass(x, m, 0, window, 0.3, skip_last=skip_last))


def test_pass_threads_and_dtypes():
    x, _ = residual((513, 777))
    a = st.sumthreshold_pass(x, 8, 0.7, 0, nthreads=1)
    for nt in (2, 5, None):
        np.testing.assert_array_equal(st.sumthreshold_pass(x, 8, 0.7, 0, nthreads=nt), a)
    # Integer input is converted to float32.
    u = np.clip(np.round(x * 10 + 100), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(st.sumthreshold_pass(u, 4, 105.0, 1),
                                  ref.sumthreshold_pass(u, np.zeros(u.shape, bool), 1, 4, 105.0))


def test_pass_edge_cases():
    x = np.ones((10, 5))
    # Window longer than the lane: nothing is tested.
    assert not st.sumthreshold_pass(x, 20, 0.5, 0).any()
    # All flagged: no new flags, mask passed through.
    m = np.ones(x.shape, bool)
    assert st.sumthreshold_pass(x, 2, 0.5, 0, mask=m).all()
    with pytest.raises(ValueError):
        st.sumthreshold_pass(x, 0, 0.5)
    with pytest.raises(ValueError):
        st.sumthreshold_pass(x, 2, 0.5, axis=2)


# ------------------------------------------------------------ sum_threshold
def oracle_sum_threshold(x, chi_1, windows, rho, absolute, axes):
    m = np.zeros(x.shape, bool)
    for w in windows:
        chi = chi_1 / rho ** np.log2(w)
        for axis in (axes[:1] if w == 1 else axes):
            m = ref.sumthreshold_pass(x, m, axis, w, chi, absolute)
    return m


@pytest.mark.parametrize("absolute", [True, False])
@pytest.mark.parametrize("axes", [(0, 1), (1, 0)])
def test_sum_threshold_matches_oracle(absolute, axes):
    x, _ = residual((260, 130))
    windows = (1, 2, 4, 8)
    got = st.sum_threshold(x, 4.0, windows=windows, absolute=absolute, axes=axes)
    np.testing.assert_array_equal(got, oracle_sum_threshold(x, 4.0, windows, 1.5, absolute, axes))


def test_sum_threshold_finds_rfi():
    x, truth = residual()
    got = st.sum_threshold(x, 6.0)
    recall, precision = recall_precision(got, truth)
    assert recall > 0.9 and precision > 0.8
    # Pure noise: very few false positives.
    noise = np.random.default_rng(5).normal(size=(1000, 500))
    assert st.sum_threshold(noise, 6.0).mean() < 1e-3


def test_sum_threshold_keeps_mask():
    x, _ = residual()
    m = np.zeros(x.shape, bool)
    m[:, 0] = True
    assert st.sum_threshold(x, 6.0, mask=m)[:, 0].all()


def test_thresholds():
    np.testing.assert_allclose(st.thresholds(6, [1, 2, 4, 8]), 6 / 1.5 ** np.arange(4))


# --------------------------------------------------------------------- SEEK
def oracle_seek(x, mask, eta, chi_1, max_pixels, sm):
    v = x.astype(np.float64)
    med = np.array([np.median(r[~mr]) for r, mr in zip(v, mask)])
    v = np.abs(v - med[:, None])
    k = np.arange(1, max_pixels)
    windows, chis = 2 ** (k - 1), chi_1 / 1.5 ** np.log2(k)
    m = mask.copy()
    for e in eta:
        smooth = ref.seek_gaussian_filter(v, m, sm["size"][0], sm["size"][1], sm["sigma"][0],
                                          sm["sigma"][1])
        res = v - smooth
        for w, chi in zip(windows, chis):
            if w == 1:
                m |= res >= chi / e
            else:
                m = ref.sumthreshold_pass(res, m, 1, w, chi / e, skip_last=True)
                m = ref.sumthreshold_pass(res, m, 0, w, chi / e, skip_last=True)
    new = m ^ mask
    new = ref.dilate(ref.dilate(new, 3, 3), 3, 3)
    return new | mask


def test_seek_matches_oracle():
    s = DynSpec.noise(96, 64, seed=3, mean=100, std=3)
    s.narrowband([20], amplitude=6).impulse([40], amplitude=6)
    x = s.to_dtype(np.float32)
    mask = np.zeros(x.shape, bool)
    mask[:, 5] = True
    kw = dict(eta=(0.5, 1.0), chi_1=12.0, max_pixels=5)
    sm = {"size": (10, 8), "sigma": (3.0, 4.0)}
    got = st.seek(x, mask=mask, smoothing=sm, **kw)
    expected = oracle_seek(x, mask, kw["eta"], kw["chi_1"], kw["max_pixels"], sm)
    # float32 smoothing vs float64: allow a handful of threshold ties.
    assert (got != expected).mean() < 2e-3


def rfi_spec(seed=7):
    s = DynSpec.noise(1024, 256, seed=seed, mean=100, std=3)
    s.narrowband([20, 21, 22], amplitude=6)
    s.narrowband([100], samples=slice(300, 340), amplitude=6)
    s.impulse([50, 51, 700], amplitude=6)
    s.drifting(start_chan=150, drift=0.05, samples=slice(200, 600), amplitude=6)
    return s


def test_seek_finds_rfi():
    spec = rfi_spec()
    x = spec.to_dtype(np.float32)
    got = st.seek(x, chi_1=12.0)
    truth = spec.mask
    recall, _ = recall_precision(got, truth)
    assert recall > 0.6
    noise = DynSpec.noise(512, 256, seed=9, mean=100, std=3).to_dtype(np.float32)
    assert st.seek(noise, chi_1=12.0, dilation=None).mean() < 0.01


def test_seek_options():
    x = DynSpec.noise(128, 64, seed=1).impulse([30]).to_dtype(np.float32)
    a = st.seek(x, chi_1=12.0, dilation=None)
    b = st.seek(x, chi_1=12.0)
    assert (b >= a).all()
    c = st.seek(x, chi_1=12.0, normalize_standing_waves=False)
    assert c.shape == x.shape


# ------------------------------------------------------------------- dpflgr
@pytest.mark.parametrize("edges", [True, False])
def test_dpflgr_matches_oracle(edges):
    s = DynSpec.noise(200, 120, seed=4, mean=100, std=3)
    s.narrowband([30], amplitude=10).impulse([70, 71], amplitude=8)
    s.drifting(start_chan=60, drift=0.3, amplitude=6)
    x = s.to_dtype(np.float32) * np.linspace(0.5, 1.5, 120, dtype=np.float32)
    got = st.dpflgr(x, flag_edges=edges)
    expected = ref.dpflgr(x, edges=edges)
    assert (got != expected).mean() < 1e-3


def test_dpflgr_finds_rfi():
    spec = rfi_spec()
    x = spec.to_dtype(np.float32)
    got = st.dpflgr(x, thr_f=0.15, thr_t=0.15, flag_edges=False)
    # The zero-padded bandpass median is biased at the edges (dpflgr flags
    # them with flag_edges); score the interior.
    inner = (slice(16, -16), slice(16, -16))
    recall, precision = recall_precision(got[inner], spec.mask[inner])
    assert recall > 0.9 and precision > 0.5
    noise = DynSpec.noise(1024, 256, seed=3, mean=100, std=3).to_dtype(np.float32)
    assert st.dpflgr(noise, flag_edges=False)[inner].mean() < 2e-3
    x[3, 3] = np.nan
    assert st.dpflgr(x)[3, 3]


def test_dpflgr_occupancy():
    x = DynSpec.noise(100, 80, seed=2, mean=100, std=1).to_dtype(np.float32)
    x[:, 40] *= np.where(np.arange(100) % 2 == 0, 2.0, 1.0).astype(np.float32)
    got = st.dpflgr(x, flag_edges=False, max_frac_f=0.3)
    assert got[:, 40].all()


# ---------------------------------------------------------------------- SIR
@pytest.mark.parametrize("eta", [0.0, 0.2, 0.35, 0.5, 1.0])
@pytest.mark.parametrize("axis", [0, 1])
def test_sir_matches_bruteforce(eta, axis):
    rng = np.random.default_rng(int(eta * 100) + axis)
    m = rng.random((37, 29)) < 0.15
    m[5:9, 3] = True
    np.testing.assert_array_equal(masks.sir(m, eta, axis), ref.sir(m, eta, axis))


def test_sir_both_and_threads():
    rng = np.random.default_rng(0)
    m = rng.random((301, 207)) < 0.05
    both = masks.sir(m, 0.3)
    np.testing.assert_array_equal(both, masks.sir(m, 0.3, 0) | masks.sir(m, 0.3, 1))
    for nt in (1, 3):
        np.testing.assert_array_equal(masks.sir(m, 0.3, nthreads=nt), both)
    assert (both >= m).all()


def test_sir_semantics():
    # Two flags with a one-sample gap: eta >= 1/3 fills the gap.
    m = np.zeros((1, 7), bool)
    m[0, [2, 4]] = True
    assert not masks.sir(m, 0.3, 1)[0, 3]
    assert masks.sir(m, 0.34, 1)[0, 3]
    np.testing.assert_array_equal(masks.sir(m, 0.0, 1), m)
    assert masks.sir(m, 1.0, 1).all()
    with pytest.raises(ValueError):
        masks.sir(m, 1.5)
    with pytest.raises(ValueError):
        masks.sir(m, 0.2, axis=3)


def test_sir_grows_with_region_size():
    m = np.zeros((1, 100), bool)
    m[0, 10:12] = True
    m[0, 50:70] = True
    out = masks.sir(m, 0.2, 1)[0]
    # A run of L samples grows by about eta * L / (1 - eta) on each side.
    assert out[10:12].all() and not out[9] and not out[13]
    assert out[45:75].all() and not out[44] and not out[76]


def test_stats_used_by_seek():
    # The SEEK standing-wave step uses the masked median over channels.
    x = DynSpec.noise(50, 40, seed=0).to_dtype(np.float32)
    m = np.zeros(x.shape, bool)
    m[:, :3] = True
    med = stats.median(x, axis=1, mask=m)
    np.testing.assert_allclose(med, np.median(x[:, 3:], axis=1), rtol=1e-6)
