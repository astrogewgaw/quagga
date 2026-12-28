"""Build/runtime plumbing: build info, SIMD dispatch, thread settings."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

import quagga
from quagga import _core


def test_build_info_keys():
    info = quagga.build_info()
    assert info["version"] == quagga.__version__
    assert isinstance(info["openmp"], bool)
    assert info["max_threads"] >= 1
    assert info["simd_compiled"], "no SIMD targets compiled"
    assert set(info["simd_available"]) <= set(info["simd_compiled"])
    assert info["simd_active"] in info["simd_available"]


def test_baseline_target_always_available():
    info = quagga.build_info()
    # The last compiled target is the platform baseline.
    assert info["simd_compiled"][-1] in info["simd_available"]


def test_auto_picks_best_available():
    quagga.set_simd_target("auto")
    assert quagga.get_simd_target() == quagga.build_info()["simd_available"][0]


def test_unknown_target_raises():
    with pytest.raises(ValueError, match="unknown SIMD target"):
        quagga.set_simd_target("not-an-arch")


def test_unsupported_target_raises():
    info = quagga.build_info()
    missing = [
        t for t in info["simd_compiled"] if t not in info["simd_available"]
    ]
    if not missing:
        pytest.skip("CPU supports every compiled target")
    with pytest.raises(ValueError, match="not supported"):
        quagga.set_simd_target(missing[0])


def test_env_var_sets_target():
    baseline = quagga.build_info()["simd_compiled"][-1]
    code = "import quagga; print(quagga.get_simd_target())"
    env = dict(os.environ, QUAGGA_SIMD=baseline)
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert out.splitlines()[-1] == baseline


@pytest.mark.parametrize("n", [0, 1, 7, 64, 1000, 100_003])
def test_simd_sum_every_target(simd_target, rng, n):
    x = rng.standard_normal(n).astype(np.float32)
    expected = x.astype(np.float64).sum()
    got = _core._simd_sum(x)
    assert got == pytest.approx(expected, abs=1e-6 * max(n, 1))


def test_simd_sum_rejects_wrong_dtype():
    with pytest.raises(TypeError):
        _core._simd_sum(np.zeros(4, dtype=np.float64))


def test_simd_sum_rejects_non_contiguous():
    x = np.zeros(8, dtype=np.float32)[::2]
    with pytest.raises(TypeError):
        _core._simd_sum(x)
