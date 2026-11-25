"""Phase 6 (bandpass fitters, mad_spectra, ArPLS-ST) on survey-sized blocks.

Run: ``pytest benchmarks/bench_phase6.py --benchmark-only``.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import SIZES, make_block
from quagga import fitters, mad, sumthreshold as st


@pytest.fixture(scope="module")
def spot():
    nsamples, nchans, _ = SIZES["spotlight-f32"]
    return make_block(nsamples, nchans, np.float32) * 3 + 100


@pytest.fixture(scope="module")
def bandpass():
    x = np.linspace(0, 1, 4096)
    return 100 + 20 * np.sin(6 * x) + np.random.default_rng(0).normal(0, 1, 4096)


@pytest.mark.parametrize("name", ["median", "poly", "cheb", "arpls", "bspline"])
def test_fitter(benchmark, bandpass, name):
    benchmark(fitters.get_fitter(name), bandpass)


def test_arpls_batch(benchmark, spot):
    # One arPLS fit per spectrum: 8192 x 4096.
    benchmark.pedantic(fitters.arpls, args=(spot,), rounds=3, iterations=1)


def test_mad_spectra(benchmark, spot):
    benchmark.pedantic(mad.mad_spectra, args=(spot,), rounds=3, iterations=1)


def test_arpls_st(benchmark, spot):
    benchmark.pedantic(st.arpls_st, args=(spot,), rounds=3, iterations=1)
