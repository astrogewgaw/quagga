"""Benchmark the dispatch plumbing itself (per SIMD target)."""

from __future__ import annotations

import numpy as np

from quagga import _core


def test_simd_sum(benchmark, simd_target):
    x = np.random.default_rng(0).standard_normal(8192 * 4096, dtype=np.float32)
    benchmark.extra_info["bytes"] = x.nbytes
    benchmark(_core._simd_sum, x)


def test_numpy_sum_reference(benchmark):
    x = np.random.default_rng(0).standard_normal(8192 * 4096, dtype=np.float32)
    benchmark.extra_info["bytes"] = x.nbytes
    benchmark(np.sum, x, dtype=np.float64)
