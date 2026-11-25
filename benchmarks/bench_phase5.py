"""Phase 5 (FFT filters) on survey-sized blocks.

Run: ``pytest benchmarks/bench_phase5.py --benchmark-only``.
"""

from __future__ import annotations

import pytest

from conftest import SIZES, make_block
from quagga import fft, mad

SPOTLIGHT = ["spotlight-u8", "spotlight-f32"]


@pytest.fixture(params=SPOTLIGHT, scope="module")
def spot(request):
    nsamples, nchans, dtype = SIZES[request.param]
    return make_block(nsamples, nchans, dtype)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("double", [False, True])
def test_rfft(benchmark, spot, axis, double):
    benchmark(fft.rfft, spot, axis, double=double)


@pytest.mark.parametrize("double", [False, True])
def test_fft_mad(benchmark, spot, double):
    benchmark.pedantic(fft.fft_mad, args=(spot,), kwargs={"double": double}, rounds=3,
                       iterations=1)


def test_zero_dm_fft(benchmark, spot):
    benchmark(fft.zero_dm_fft, spot)


def test_periodic_excision(benchmark, spot):
    benchmark(fft.periodic_excision, spot)


def test_iterative_mad(benchmark, spot):
    benchmark.pedantic(mad.iterative_mad, args=(spot, 4), rounds=3, iterations=1)
