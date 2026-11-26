"""quagga.flag detectors on a SPOTLIGHT-sized block (4096 channels x 8192
samples).

Run: ``pytest benchmarks/bench_flag.py --benchmark-only``.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import SIZES, make_block
from quagga import flag


@pytest.fixture(params=["spotlight-u8", "spotlight-f32"], scope="module")
def spot(request):
    return make_block(*SIZES[request.param])


def run(benchmark, fn, *args, rounds=3, **kw):
    benchmark.pedantic(fn, args=args, kwargs=kw, rounds=rounds, iterations=1)


@pytest.mark.parametrize("stat", ["std", "kurtosis", "dagostino", "mad", "entropy"])
def test_channels(benchmark, spot, stat):
    run(benchmark, flag.channels, spot, stat)


def test_channels_frames(benchmark, spot):
    run(benchmark, flag.channels, spot, ("skew", "kurtosis"), frame=1024)


def test_channels_iqrm(benchmark, spot):
    run(benchmark, flag.channels, spot, "std", method="iqrm")


def test_samples(benchmark, spot):
    run(benchmark, flag.samples, spot)


def test_samples_window(benchmark, spot):
    run(benchmark, flag.samples, spot, window=101)


def test_spectra(benchmark, spot):
    run(benchmark, flag.spectra, spot)


def test_broadband(benchmark, spot):
    run(benchmark, flag.broadband, spot, window=381)


def test_patches(benchmark, spot):
    run(benchmark, flag.patches, spot)


def test_spectral_kurtosis(benchmark, spot):
    run(benchmark, flag.spectral_kurtosis, spot, 256)


@pytest.mark.parametrize("background", ["gaussian", "median", None])
def test_sumthreshold(benchmark, spot, background):
    run(benchmark, flag.sumthreshold, spot, background=background, iterations=1)


def test_arpls_st(benchmark, spot):
    run(benchmark, flag.arpls_st, spot)
