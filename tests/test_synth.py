"""Sanity checks for the synthetic-data generator used by the test-suite."""

from __future__ import annotations

import numpy as np
import pytest

from synth import DynSpec, recall_precision


def test_noise_is_clean_and_gaussian():
    spec = DynSpec.noise(64, 4096, seed=1)
    assert not spec.mask.any()
    assert abs(spec.data.mean()) < 0.01
    assert abs(spec.data.std() - 1.0) < 0.01


def test_injectors_mark_truth(dynspec):
    m = dynspec.mask
    assert m[20:23].all()                    # persistent narrowband
    assert m[100, 300:340].all()             # bursty narrowband
    assert not m[100, :300].any() or m[100, :300].sum() < 300
    assert m[:, [50, 51, 700]].all()         # impulses
    assert m[:, 900].all()                   # dropout
    assert np.ptp(dynspec.data[:, 900]) == 0  # zero variance
    assert m[200].all()                      # periodic
    assert m[:, 200:600].any(axis=0).all()   # drifting present in every sample


def test_seed_reproducible():
    a = DynSpec.noise(32, 64, seed=3).narrowband([5]).data
    b = DynSpec.noise(32, 64, seed=3).narrowband([5]).data
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_to_dtype(dynspec, dtype):
    out = dynspec.to_dtype(dtype)
    assert out.dtype == dtype
    assert out.flags.c_contiguous
    assert out.shape == (256, 1024)
    if np.dtype(dtype).kind == "u":
        # Noise sits near 1/4 of full range, leaving headroom for RFI.
        clean = out[~dynspec.mask]
        center = (np.iinfo(dtype).max + 1) / 4
        assert abs(np.median(clean) - center) <= 0.005 * center


def test_recall_precision():
    truth = np.array([1, 1, 0, 0], dtype=bool)
    assert recall_precision(truth, truth) == (1.0, 1.0)
    assert recall_precision(np.array([1, 0, 1, 0], bool), truth) == (0.5, 0.5)
    assert recall_precision(np.zeros(4, bool), np.zeros(4, bool)) == (1.0, 1.0)
