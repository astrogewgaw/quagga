"""Phase 4 (Gaussianity tests, spectral kurtosis, channel maskers) on
survey-sized blocks.

Run: ``pytest benchmarks/bench_phase4.py --benchmark-only``.
"""

from __future__ import annotations

import pytest

from conftest import SIZES, make_block
from quagga import channels as ch, gaussianity as g

SPOTLIGHT = ["spotlight-u8", "spotlight-f32"]


@pytest.fixture(params=SPOTLIGHT, scope="module")
def spot(request):
    nsamples, nchans, dtype = SIZES[request.param]
    return make_block(nsamples, nchans, dtype)


@pytest.mark.parametrize("test", [g.dagostino, g.jarque_bera, g.kurtosis_and_skew])
def test_gaussianity(benchmark, spot, test):
    benchmark(test, spot, 1024)


def test_spectral_kurtosis(benchmark, spot):
    benchmark(g.spectral_kurtosis_mask, spot, 256)


@pytest.mark.parametrize("stat", ["std", "kurtosis", "75-25", "98-2", "entropy"])
def test_channel_masker(benchmark, spot, stat):
    benchmark(ch.channel_masker, spot, stat)


def test_filter_weights(benchmark, spot):
    benchmark(ch.filter_weights, spot)
