"""Phase 2 filters on survey-sized blocks.

Run: ``pytest benchmarks/bench_phase2.py --benchmark-only``.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import SIZES, make_block
from quagga import baseline, flag, mad, stripe

SPOTLIGHT = ["spotlight-u8", "spotlight-f32"]
TSAMP = 1.31072e-3  # SPOTLIGHT


@pytest.fixture(params=SPOTLIGHT, scope="module")
def spot(request):
    nsamples, nchans, dtype = SIZES[request.param]
    return make_block(nsamples, nchans, dtype)


@pytest.mark.parametrize("method", ["mean", "regress"])
def test_zero_dm(benchmark, spot, method):
    benchmark(baseline.zero_dm, spot, method=method)


def test_flatten(benchmark, spot):
    benchmark(baseline.flatten, spot, 64, 7)


@pytest.mark.parametrize("block_size", [800, None])
def test_stripe(benchmark, spot, block_size):
    # SPOTLIGHT runs STRIPE on 800-sample blocks.
    benchmark.pedantic(stripe.stripe, args=(spot, TSAMP), kwargs={"block_size": block_size},
                       rounds=3, iterations=1)


def test_skf(benchmark, spot):
    benchmark(stripe.skf, spot, 4.0)


def test_mad_spectra_flat(benchmark, spot):
    benchmark.pedantic(mad.mad_spectra_flat, args=(spot, 256, 3.0), rounds=3, iterations=1)


def test_iqrm(benchmark, spot):
    benchmark(flag.iqrm, spot)


def test_gptool(benchmark, spot):
    benchmark(flag.gptool, spot)
