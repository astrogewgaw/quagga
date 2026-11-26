"""Phase 3 (SumThreshold family) vs jess and dpflgr. Local only (marker
``reference``).

dpflgr is not on PyPI: set ``QUAGGA_DPFLGR`` to a checkout of
https://github.com/telegraphic/dpflgr (needs bottleneck and matplotlib).
"""

from __future__ import annotations

import importlib
import os
import sys

import numpy as np
import pytest

from quagga import sumthreshold as st
from synth import DynSpec

pytestmark = pytest.mark.reference


def spec(shape=(512, 256), seed=2, mean=100.0, std=3.0):
    s = DynSpec.noise(*shape, seed=seed, mean=mean, std=std)
    s.narrowband([100], amplitude=12).impulse([300, 301], amplitude=10)
    s.narrowband([50, 51, 52], amplitude=4, samples=slice(200, 260))
    s.drifting(start_chan=150, drift=0.3, amplitude=6)
    return s.to_dtype(np.float32)


# ---------------------------------------------------------------------- jess
jess_st = pytest.importorskip("jess._sumthreshold_utils")
jess_filters = pytest.importorskip("jess.JESS_filters")


@pytest.mark.parametrize("window", [1, 2, 3, 8, 32])
@pytest.mark.parametrize("axis", [0, 1])
def test_pass_vs_jess(window, axis):
    rng = np.random.default_rng(window + 10 * axis)
    x = rng.normal(size=(300, 170))
    x[rng.random(x.shape) < 0.02] += 5
    m = rng.random(x.shape) < 0.1
    chi = 0.9
    if axis == 1:
        expected = jess_st._sumthreshold(x, m, window, chi, *x.shape)
    else:
        expected = jess_st._sumthreshold(x.T.copy(), m.T.copy(), window, chi, *x.T.shape).T
    got = st.sumthreshold_pass(x, window, chi, axis, mask=m, skip_last=True)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("window", [2, 8, 64])
def test_long_time_pass_vs_jess(window):
    # Time lanes longer than one row block restart the running sum per block.
    rng = np.random.default_rng(window)
    x = rng.normal(size=(5000, 300))
    x[rng.random(x.shape) < 0.02] += 4
    m = rng.random(x.shape) < 0.1
    expected = jess_st._sumthreshold(x.T.copy(), m.T.copy(), window, 0.7, 300, 5000).T
    got = st.sumthreshold_pass(x, window, 0.7, 0, mask=m, skip_last=True)
    assert (got != expected).mean() < 1e-6


@pytest.mark.parametrize("chi_1", [8.0, 15.0, 30.0])
@pytest.mark.parametrize("masked", [False, True])
def test_seek_vs_jess(chi_1, masked):
    x = spec()
    m = np.zeros(x.shape, bool)
    if masked:
        m[:, 7] = True
        m[100:110, 200:230] = True
    expected = jess_filters.sum_threshold(x, mask=m.copy(), chi_1=chi_1)
    got = st.seek(x, mask=m, chi_1=chi_1)
    # float32 smoothing (jess: float64) may flip samples on a threshold.
    assert (got != expected).mean() < 1e-4


def test_seek_options_vs_jess():
    x = spec(seed=5)
    kw = dict(chi_1=10.0, eta_i=(0.6, 1.0), max_pixels=6, normalize_standing_waves=False,
              suppress_dilation=True)
    expected = jess_filters.sum_threshold(x, **kw)
    got = st.seek(x, chi_1=10.0, eta=(0.6, 1.0), max_pixels=6, normalize_standing_waves=False,
                  dilation=None)
    assert (got != expected).mean() < 1e-4


# -------------------------------------------------------------------- dpflgr
@pytest.fixture(scope="module")
def dpflgr():
    path = os.environ.get("QUAGGA_DPFLGR")
    if not path:
        pytest.skip("set QUAGGA_DPFLGR to a dpflgr checkout")
    pytest.importorskip("bottleneck")
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    sys.path.insert(0, path)
    try:
        return importlib.import_module("dpflgr")
    finally:
        sys.path.remove(path)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dpflgr_vs_upstream(dpflgr, seed):
    x = spec(seed=seed).astype(np.float64) * np.linspace(0.5, 1.5, 256)[None, :]
    params = dpflgr.FlagParams()
    expected = dpflgr.rfi_flag(np.ma.array(x.copy()), params).mask
    got = st.dpflgr(x)
    # Differences: dpflgr's first stage sets flagged samples to sqrt(thr)
    # rather than 1 + sqrt(thr), and its running means wrap at the end of
    # each axis. Most samples agree.
    assert (got != expected).mean() < 0.01
    # On the interior, flags quagga finds are a superset or close to it.
    inner = (slice(16, -16), slice(16, -16))
    assert (got[inner] & ~expected[inner]).mean() < 0.01
