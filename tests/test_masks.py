"""quagga.masks on (nchans, nsamples) masks."""

from __future__ import annotations

import numpy as np
import pytest

from quagga import masks
from reference import numpy_ref as ref


@pytest.mark.parametrize("size", [1, 2, 3, (3, 1), (1, 4), (5, 2), (7, 7)])
def test_dilate(size):
    m = np.random.default_rng(0).random((41, 57)) < 0.03
    sf, st = (size, size) if np.ndim(size) == 0 else size
    np.testing.assert_array_equal(masks.dilate(m, size), ref.dilate(m, sf, st))


def test_dilate_edges_and_thread_invariance():
    m = np.zeros((1500, 3000), bool)
    m[0, 0] = m[-1, -1] = m[700, 1500] = True
    a = masks.dilate(m, (3, 5), nthreads=1)
    np.testing.assert_array_equal(a, masks.dilate(m, (3, 5), nthreads=8))
    assert a.sum() == 2 * (2 * 3) + 3 * 5  # corners clipped to 2x3
    assert a[0:2, 0:3].all() and a[699:702, 1498:1503].all()


@pytest.mark.parametrize("eta", [0.0, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("axis", ["time", "freq", 0, 1])
def test_sir_matches_bruteforce(eta, axis):
    m = np.random.default_rng(3).random((13, 19)) < 0.15
    ax = {"time": 1, "freq": 0}.get(axis, axis)
    np.testing.assert_array_equal(masks.sir(m, eta, axis), ref.sir(m, eta, ax))


def test_sir_both_and_threads():
    m = np.random.default_rng(4).random((300, 200)) < 0.05
    both = masks.sir(m, 0.3)
    np.testing.assert_array_equal(both, ref.sir(m, 0.3, 0) | ref.sir(m, 0.3, 1))
    np.testing.assert_array_equal(both, masks.sir(m, 0.3, nthreads=5))
    with pytest.raises(ValueError):
        masks.sir(m, 1.5)
    with pytest.raises(ValueError):
        masks.sir(m, 0.2, "diagonal")


def test_occupancy_and_flag_occupancy():
    m = np.zeros((8, 10), bool)
    m[2, :6] = True        # channel 2
    m[:5, 7] = True        # 5/8 of sample 7 (shares m[2, 7])
    np.testing.assert_allclose(masks.occupancy(m)[2], 0.7)  # samples 0-5 and 7
    np.testing.assert_allclose(masks.occupancy(m, "freq")[7], 5 / 8)
    out = masks.flag_occupancy(m, 0.5, 0.5)
    assert out[2].all() and out[:, 7].all()
    assert out.sum() == 10 + 8 - 1
    assert (masks.flag_occupancy(m, None, None) == m).all()


def test_flag_edges():
    e = masks.flag_edges(np.zeros((8, 10), bool), nchans=2, nsamples=1)
    assert e[:2].all() and e[-2:].all() and e[:, 0].all() and e[:, -1].all()
    assert not e[2:-2, 1:-1].any()


def test_rejects_non_2d():
    with pytest.raises(ValueError, match="2-D"):
        masks.dilate(np.zeros(5, bool))
