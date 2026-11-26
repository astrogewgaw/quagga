"""quagga.clean transforms, bandpass fits and a full pipeline on a
SPOTLIGHT-sized block (4096 channels x 8192 samples).

Run: ``pytest benchmarks/bench_clean.py --benchmark-only``.
"""

from __future__ import annotations

import numpy as np
import pytest

import quagga
from conftest import SIZES, make_block
from quagga import bandpass, clean, flag


@pytest.fixture(params=["spotlight-u8", "spotlight-f32"], scope="module")
def spot(request):
    return make_block(*SIZES[request.param])


def run(benchmark, fn, *args, rounds=3, **kw):
    benchmark.pedantic(fn, args=args, kwargs=kw, rounds=rounds, iterations=1)


@pytest.mark.parametrize("method", ["mean", "median", "regress", "fourier"])
def test_zero_dm(benchmark, spot, method):
    run(benchmark, clean.zero_dm, spot, method=method)


@pytest.mark.parametrize("method", ["median", "zero_dm"])
def test_detrend(benchmark, spot, method):
    run(benchmark, clean.detrend, spot, 381, method=method)


def test_normalize(benchmark, spot):
    run(benchmark, clean.normalize, spot)


def test_periodic(benchmark, spot):
    run(benchmark, clean.periodic, spot)


def test_fourier_mad(benchmark, spot):
    run(benchmark, clean.fourier_mad, spot)


@pytest.mark.parametrize("method", ["median", "poly", "arpls"])
def test_bandpass_fit_4096_lanes(benchmark, method):
    v = np.random.default_rng(0).normal(100, 1, (4096, 4096))
    run(benchmark, bandpass.fit, v if method != "poly" else v[:64], method)


def test_pipeline(benchmark, spot):
    pipe = quagga.Pipeline(
        [
            flag.patches,
            (flag.channels, {"stat": ("std", "kurtosis")}),
            clean.zero_dm,
            (flag.sumthreshold, {"iterations": 1}),
            (clean.fill, {"method": "noise"}),
        ]
    )
    run(benchmark, pipe, spot)
