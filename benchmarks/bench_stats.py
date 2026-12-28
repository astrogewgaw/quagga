"""Statistical primitives on survey-sized (nchans, nsamples) blocks, with
NumPy baselines.

Run: ``just bench`` or ``pytest benchmarks/bench_stats.py --benchmark-only``.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import SIZES, make_block

from quagga import clean, masks, stats

SPOTLIGHT = ["spotlight-u8", "spotlight-f32"]


@pytest.fixture(params=SPOTLIGHT, scope="module")
def spot(request):
    return make_block(*SIZES[request.param])


@pytest.mark.parametrize("axis", ["time", "freq"])
def test_moments(benchmark, spot, axis):
    benchmark(stats.moments, spot, axis)


@pytest.mark.parametrize("axis", [1, 0])
def test_numpy_var_baseline(benchmark, spot, axis):
    benchmark(np.var, spot, axis=axis, dtype=np.float64)


@pytest.mark.parametrize("axis", ["time", "freq"])
def test_median(benchmark, spot, axis):
    benchmark(stats.median, spot, axis)


@pytest.mark.parametrize("axis", [1, 0])
def test_numpy_median_baseline(benchmark, spot, axis):
    benchmark(np.median, spot, axis=axis)


@pytest.mark.parametrize("window", [7, 101, 381, 1001])
def test_running_median_time(benchmark, spot, window):
    benchmark.pedantic(
        stats.running_median,
        args=(spot, window, "time"),
        rounds=3,
        iterations=1,
    )


def test_running_median_freq_31(benchmark, spot):
    benchmark(stats.running_median, spot, 31, "freq")


@pytest.mark.parametrize("axis", ["time", "freq"])
def test_running_mean_101(benchmark, spot, axis):
    benchmark(stats.running_mean, spot, 101, axis)


def test_savgol_time(benchmark, spot):
    benchmark(stats.savgol_filter, spot, 65, 2, "time")


def test_decimate_time_8(benchmark, spot):
    benchmark(stats.decimate, spot, 8, "time")


@pytest.mark.parametrize("axis", ["time", "freq"])
def test_rfft(benchmark, spot, axis):
    benchmark(stats.rfft, spot, axis)


def test_numpy_rfft_time_baseline(benchmark, spot):
    benchmark.pedantic(
        np.fft.rfft, args=(spot,), kwargs={"axis": 1}, rounds=3, iterations=1
    )


def test_gaussian_filter_masked(benchmark, spot):
    m = np.random.default_rng(0).random(spot.shape) < 0.05
    benchmark(stats.gaussian_filter, spot, (15.0, 7.5), mask=m)


def test_dilate_3x3(benchmark):
    m = np.random.default_rng(0).random((4096, 8192)) < 0.01
    benchmark(masks.dilate, m, 3)


def test_sir(benchmark):
    m = np.random.default_rng(0).random((4096, 8192)) < 0.01
    benchmark(masks.sir, m, 0.2)


def test_fill_noise(benchmark, spot):
    m = np.random.default_rng(0).random(spot.shape) < 0.05
    benchmark(clean.fill, spot, m, "noise")
