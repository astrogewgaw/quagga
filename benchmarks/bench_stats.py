"""Phase 1 primitives on survey-sized blocks, with NumPy baselines.

Run: ``just bench`` or ``pytest benchmarks/bench_stats.py --benchmark-only``.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import SIZES, make_block
from quagga import masks, replace, stats

SPOTLIGHT = ["spotlight-u8", "spotlight-f32"]


@pytest.fixture(params=SPOTLIGHT, scope="module")
def spot(request):
    nsamples, nchans, dtype = SIZES[request.param]
    return make_block(nsamples, nchans, dtype)


@pytest.mark.parametrize("axis", [0, 1])
def test_moments(benchmark, spot, axis):
    benchmark(stats.moments, spot, axis)


@pytest.mark.parametrize("axis", [0, 1])
def test_numpy_var_baseline(benchmark, spot, axis):
    benchmark(np.var, spot, axis=axis, dtype=np.float64)


@pytest.mark.parametrize("axis", [0, 1])
def test_median(benchmark, spot, axis):
    benchmark(stats.median, spot, axis)


@pytest.mark.parametrize("axis", [0, 1])
def test_numpy_median_baseline(benchmark, spot, axis):
    benchmark(np.median, spot, axis=axis)


def test_running_median_time_381(benchmark, spot):
    # STRIPE baseline: 0.5 s window at 1.31 ms sampling.
    benchmark.pedantic(stats.running_median, args=(spot, 381, 0), rounds=3, iterations=1)


def test_running_median_freq_31(benchmark, spot):
    benchmark(stats.running_median, spot, 31, 1)


@pytest.mark.parametrize("axis", [0, 1])
def test_running_mean_101(benchmark, spot, axis):
    benchmark(stats.running_mean, spot, 101, axis)


def test_savgol_time(benchmark, spot):
    benchmark(stats.savgol_filter, spot, 65, 2, 0)


def test_decimate_time_8(benchmark, spot):
    benchmark(stats.decimate, spot, 8, 0)


def test_dilate_3x3(benchmark):
    m = np.random.default_rng(0).random((8192, 4096)) < 0.01
    benchmark(masks.dilate, m, 3)


def test_fill_noise(benchmark, spot):
    m = np.random.default_rng(0).random(spot.shape) < 0.05
    benchmark(replace.fill, spot, m, "noise")


def test_gaussian_filter_masked(benchmark, spot):
    # jess SumThreshold defaults: 21 x 41 taps, sigma 0.5 (time) / 0.5 (freq).
    m = np.random.default_rng(0).random(spot.shape) < 0.05
    benchmark(stats.gaussian_filter, spot, (0.5, 0.5), size=(20, 40), mask=m)


@pytest.mark.parametrize("window", [7, 101, 1001])
def test_running_median_time_windows(benchmark, spot, window):
    benchmark.pedantic(stats.running_median, args=(spot, window, 0), rounds=3, iterations=1)
