from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from synth import DynSpec  # noqa: E402

import quagga  # noqa: E402


def pytest_collection_modifyitems(config, items):
    """Reference comparisons (jess, scipy, dpflgr, ...) run locally only.

    They are skipped when the ``CI`` environment variable is set (GitHub
    Actions sets it), in addition to CI deselecting them with
    ``-m "not reference"``. Use ``pytest.importorskip`` inside such tests for
    the reference package itself.
    """
    if not os.environ.get("CI"):
        return
    skip = pytest.mark.skip(reason="reference comparisons run locally only")
    for item in items:
        if "reference" in item.keywords:
            item.add_marker(skip)


# (nchans, nsamples) shapes chosen to hit SIMD/block remainders: not
# multiples of 8/16/64.
ODD_SHAPES = [(1, 1), (13, 7), (67, 129), (333, 1000)]


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20261125)


@pytest.fixture
def dynspec() -> DynSpec:
    """256 channels x 1024 samples of noise with one of every RFI type."""
    spec = DynSpec.noise(256, 1024, seed=7)
    spec.narrowband([20, 21, 22])
    spec.narrowband([100], samples=slice(300, 340))
    spec.impulse([50, 51, 700])
    spec.drifting(start_chan=150, drift=0.05, samples=slice(200, 600))
    spec.periodic([200], period=32.0)
    spec.dropout([900])  # last: a dropout overrides everything in its row
    return spec


@pytest.fixture(params=quagga.build_info()["simd_available"])
def simd_target(request):
    """Run a test once per SIMD target supported by this CPU."""
    previous = quagga.get_simd_target()
    quagga.set_simd_target(request.param)
    yield request.param
    quagga.set_simd_target(previous)
