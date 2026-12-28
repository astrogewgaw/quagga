"""Shared fixtures for pytest-benchmark.

Run with ``just bench`` (or ``pytest benchmarks --benchmark-only``).
Report throughput relative to data size; compare against upstream
implementations where available (see TODO.md, per-algorithm checklist).
"""

from __future__ import annotations

import numpy as np
import pytest

import quagga

# (nchans, nsamples, dtype): realistic survey block sizes.
SIZES = {
    "spotlight-u8": (4096, 8192, np.uint8),  # SPOTLIGHT beam block
    "spotlight-f32": (4096, 8192, np.float32),
    "long-f32": (1024, 65536, np.float32),
    "greenburst-u8": (336, 65536, np.uint8),  # small nchans, long gulp
}


def make_block(nchans: int, nsamples: int, dtype, seed: int = 0) -> np.ndarray:
    """Noise of shape (nchans, nsamples); integers centred on 1/4 of range."""
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        return rng.standard_normal((nchans, nsamples), dtype=np.float32).astype(
            dtype
        )
    center = (np.iinfo(dtype).max + 1) / 4
    x = rng.normal(center, center / 8, size=(nchans, nsamples))
    return np.clip(np.rint(x), 0, np.iinfo(dtype).max).astype(dtype)


@pytest.fixture(params=list(SIZES), scope="session")
def block(request) -> np.ndarray:
    nchans, nsamples, dtype = SIZES[request.param]
    return make_block(nchans, nsamples, dtype)


@pytest.fixture(params=quagga.build_info()["simd_available"])
def simd_target(request):
    previous = quagga.get_simd_target()
    quagga.set_simd_target(request.param)
    yield request.param
    quagga.set_simd_target(previous)


def pytest_report_header(config):
    info = quagga.build_info()
    return [
        f"quagga {info['version']}  {info['compiler']}",
        f"openmp={info['openmp']} threads={info['max_threads']} "
        f"simd={info['simd_available']}",
    ]
