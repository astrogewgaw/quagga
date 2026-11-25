"""Phase 3 (SumThreshold family, SIR) on survey-sized blocks.

Run: ``pytest benchmarks/bench_phase3.py --benchmark-only``.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import SIZES, make_block
from quagga import masks, sumthreshold as st


@pytest.fixture(scope="module")
def spot():
    nsamples, nchans, _ = SIZES["spotlight-f32"]
    return make_block(nsamples, nchans, np.float32) * 3 + 100


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("window", [2, 16, 64])
def test_pass(benchmark, spot, axis, window):
    benchmark(st.sumthreshold_pass, spot, window, 110.0, axis)


def test_sum_threshold(benchmark, spot):
    benchmark(st.sum_threshold, spot - 100, 12.0)


def test_seek(benchmark, spot):
    benchmark.pedantic(st.seek, args=(spot,), kwargs={"chi_1": 12.0}, rounds=3, iterations=1)


def test_dpflgr(benchmark, spot):
    benchmark.pedantic(st.dpflgr, args=(spot,), rounds=3, iterations=1)


def test_sir(benchmark, spot):
    m = spot > 107
    benchmark(masks.sir, m, 0.2)
