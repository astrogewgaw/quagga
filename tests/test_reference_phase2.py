"""Phase 2 filters vs jess, scipy, iqrm and (optionally) a compiled stripe.c.
Local only (marker ``reference``).

Set ``QUAGGA_STRIPE_BIN`` to a STRIPE binary built from stripe.c to compare the
full pipeline (upstream ``patch_filter`` calls ``FATAL`` unconditionally on
the line after its ``calloc``; guard it with ``if (!mask)`` before building).
"""

from __future__ import annotations

import os
import subprocess
import warnings

import numpy as np
import pytest

from quagga import baseline, flag, mad, stats, stripe
from synth import DynSpec

pytestmark = pytest.mark.reference


def data(dtype, shape=(400, 512), seed=2):
    s = DynSpec.noise(*shape, seed=seed, mean=50, std=5)
    s.narrowband([10, 300], amplitude=8, samples=slice(100, 180)).impulse([50, 51])
    s.drifting(start_chan=100, drift=0.5)
    return s.to_dtype(dtype)


# ---------------------------------------------------------------------- jess
jess_filters = pytest.importorskip("jess.JESS_filters")
jess_calc = pytest.importorskip("jess.calculators")


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_zero_dm_vs_jess(dtype):
    x = data(dtype)
    kw = {} if np.dtype(dtype).kind == "u" else {"return_same_dtype": False}
    expected = jess_filters.zero_dm(x, **kw).dynamic_spectra
    got = baseline.zero_dm(x)
    # uint16: float32 intermediates (~16000 + offsets) flip a few .5 roundings.
    tol = {np.uint8: 0, np.uint16: 1}.get(dtype, 1e-4)
    np.testing.assert_allclose(got.astype(np.float64), expected.astype(np.float64), 0, tol)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("method", ["median", "mix"])
@pytest.mark.parametrize("k", [0, 1, 7])
def test_flatten_vs_jess(dtype, method, k):
    x = data(dtype)
    fn = jess_calc.flattner_median if method == "median" else jess_calc.flattner_mix
    ed, ets = fn(x.copy(), flatten_to=64, kernel_size=k, return_time_series=True)
    got = baseline.flatten(x, 64, k, method=method)
    np.testing.assert_allclose(got.time_series, ets, 0, 1e-5)
    np.testing.assert_allclose(got.data, ed, 0, 1e-4)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("tms,ntd", [(0, False), (5, True), (16, False)])
@pytest.mark.parametrize("cps", [64, 200])
def test_mad_spectra_flat_vs_jess(dtype, tms, ntd, cps):
    x = data(dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = jess_filters.mad_spectra_flat(x.copy(), chans_per_subband=cps, sigma=3,
                                          time_median_size=tms, no_time_detrend=ntd,
                                          return_same_dtype=(dtype != np.float32))
    g = mad.mad_spectra_flat(x, cps, 3, time_median_size=tms, no_time_detrend=ntd)
    np.testing.assert_array_equal(g.mask, e.mask)
    tol = 0 if dtype == np.uint8 else 1e-3
    np.testing.assert_allclose(g.data.astype(np.float64), e.dynamic_spectra.astype(np.float64),
                               0, tol)


@pytest.mark.parametrize("n,c", [(4096, 256), (4000, 256), (1000, 256), (336, 256),
                                 (100, 256), (37, 8)])
def test_subband_limits_vs_jess(n, c):
    _, limits = jess_calc.balance_chans_per_subband(n, c)
    np.testing.assert_array_equal(mad.subband_limits(n, c), limits)


# --------------------------------------------------------------------- scipy
signal = pytest.importorskip("scipy.signal")


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("window,polyorder", [(5, 2), (11, 3), (65, 2), (7, 0)])
def test_savgol_interp_vs_scipy(axis, window, polyorder):
    x = DynSpec.noise(300, 97, seed=5).to_dtype(np.float32)
    expected = signal.savgol_filter(x.astype(np.float64), window, polyorder, axis=axis)
    got = stats.savgol_filter(x, window, polyorder, axis, mode="interp")
    np.testing.assert_allclose(got, expected, 1e-5, 1e-4)


# ---------------------------------------------------------------------- iqrm
iqrm_ref = pytest.importorskip("iqrm")


@pytest.mark.parametrize("seed", range(200))
def test_iqrm_mask_vs_iqrm(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 600))
    x = rng.normal(1, 0.1, n)
    k = int(rng.integers(0, max(1, n // 8)))
    x[rng.integers(0, n, k)] += rng.exponential(1.0, k)
    if seed % 3 == 0:
        x = np.round(x, 1)
    ign = [int(i) for i in rng.integers(0, n, 2)] if seed % 5 == 0 else []
    r = int(rng.integers(1, max(2, n // 3)))
    t = float(rng.uniform(1, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # iqrm 0.2.0 needs a list (None would NaN every element).
        expected, _ = iqrm_ref.iqrm_mask(x, r, t, ignorechans=ign)
    np.testing.assert_array_equal(flag.iqrm_mask(x, r, t, ignore=ign or None), expected)


# -------------------------------------------------------------------- stripe.c
@pytest.mark.skipif(not os.environ.get("QUAGGA_STRIPE_BIN"),
                    reason="set QUAGGA_STRIPE_BIN to a compiled stripe.c")
def test_stripe_vs_stripe_c(tmp_path):
    rng = np.random.default_rng(3)
    nb, bs, nc = 3, 800, 4096  # stripe.c hard-codes 4096 channels
    t = np.arange(nb * bs)
    base = 100 + 8 * np.sin(2 * np.pi * t / 1500)[:, None]
    bp = 1 + 0.3 * np.sin(np.linspace(0, 6, nc))[None, :]
    x = base * bp + rng.normal(0, 6, (nb * bs, nc))
    x[:, [100, 2000, 3001]] += rng.exponential(30, (nb * bs, 3))
    x[1234] = 0
    x = np.clip(np.rint(x), 0, 255).astype(np.uint8)
    raw = tmp_path / "in.raw"
    x.tofile(raw)
    subprocess.run([os.environ["QUAGGA_STRIPE_BIN"], str(raw), str(bs), "4", "0.5"],
                   check=True, capture_output=True)
    expected = np.fromfile(tmp_path / "in_stripe.raw", np.uint8).reshape(-1, nc)
    res = stripe.stripe(x, 1.31072e-3, block_size=bs, iqr_threshold=4, width=0.5)
    for b in range(nb):
        assert set(np.flatnonzero(res.chan_mask[b])) == {100, 2000, 3001}
    assert set(np.flatnonzero(res.sample_mask)) == {1233, 1234, 1235}
    # Outside noise-filled samples the outputs agree to one count (rounding).
    good = ~res.sample_mask[:, None] & ~np.repeat(res.chan_mask, bs, axis=0)
    diff = np.abs(res.data.astype(int) - expected.astype(int))[good]
    assert diff.max() <= 1 and (diff != 0).mean() < 0.01
