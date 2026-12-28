"""quagga.Pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from synth import DynSpec

import quagga
from quagga import clean, flag, masks, stats


@pytest.fixture(scope="module")
def data():
    s = DynSpec.noise(128, 6000, seed=1, mean=100, std=5)
    s.narrowband([10, 11], amplitude=3).impulse(
        [100, 3000], amplitude=6
    ).dropout([4000])
    return s.to_dtype(np.uint8)


def manual(x):
    m = flag.patches(x)
    m |= flag.channels(x, "std", mask=m)
    y = clean.zero_dm(x, mask=m)
    m |= flag.samples(y, 5.0, mask=m)
    m = masks.dilate(m, (1, 3))
    return clean.fill(y, m, "median"), m


PIPE = [
    flag.patches,
    (flag.channels, {"stat": "std"}),
    clean.zero_dm,
    (flag.samples, {"sigma": 5.0}),
    (masks.dilate, {"size": (1, 3)}),
    (clean.fill, {"method": "median"}),
]


def test_pipeline_equals_manual_steps(data):
    pipe = quagga.Pipeline(PIPE)
    got, m = pipe(data)
    exp, em = manual(data)
    np.testing.assert_array_equal(m, em)
    np.testing.assert_array_equal(got, exp)
    assert got.dtype == np.uint8
    assert "flag:patches" in repr(pipe) and "mask:dilate" in repr(pipe)


def test_blocked_local_steps_match_whole(data):
    # Steps whose output at a sample depends only on a window around it give
    # the same result block by block when the overlap covers the window.
    pipe = quagga.Pipeline(
        [
            flag.patches,
            (masks.dilate, {"size": (1, 5)}),
            quagga.step(lambda x: stats.running_median(x, 51), kind="clean"),
            quagga.step(lambda x, mask: x > 70, kind="flag"),
        ]
    )
    whole, wm = pipe(data)
    blk, bm = pipe(data, block=1000, overlap=100)
    np.testing.assert_array_equal(bm, wm)
    np.testing.assert_array_equal(blk, whole)


def test_blocked_runs_memmap_and_out(data, tmp_path):
    pipe = quagga.Pipeline(PIPE)
    src = np.lib.format.open_memmap(
        tmp_path / "in.npy", mode="w+", dtype=np.uint8, shape=data.shape
    )
    src[:] = data
    out = np.lib.format.open_memmap(
        tmp_path / "out.npy", mode="w+", dtype=np.uint8, shape=data.shape
    )
    got, m = pipe(src, block=1500, out=out, overlap=10)
    assert got is out and m.shape == data.shape
    whole, wm = pipe(data)
    assert (m != wm).mean() < 0.01  # per-block statistics differ slightly


def test_noise_fill_differs_between_blocks():
    pipe = quagga.Pipeline([quagga.step(clean.fill, method="noise")])
    x = np.random.default_rng(0).normal(size=(4, 400)).astype(np.float32)
    m = np.zeros(x.shape, bool)
    m[:, ::2] = True
    y, _ = pipe(x, m, block=100)
    assert not np.array_equal(y[:, 0:100:2], y[:, 100:200:2])


def test_step_validation():
    with pytest.raises(ValueError, match="kind"):
        quagga.step(lambda x: x)
    with pytest.raises(ValueError):
        quagga.Step(np.sum, "nope")
    with pytest.raises(TypeError):
        quagga.Pipeline([42])
    with pytest.raises(ValueError):
        quagga.Pipeline([flag.patches])(np.zeros(5))


def test_short_last_block_joins_the_one_before():
    x = DynSpec.noise(64, 1001, seed=2, mean=100, std=5).to_dtype(np.uint8)
    pipe = quagga.Pipeline([(flag.channels, {"stat": "kurtosis"})])
    assert not pipe(x, block=500)[1][:, -1].all()


def test_out_is_validated(data):
    pipe = quagga.Pipeline([clean.normalize])
    x = data.astype(np.float32)
    with pytest.raises(ValueError, match="needs block"):
        pipe(x, out=np.empty_like(x))
    with pytest.raises(ValueError, match="cannot hold"):
        pipe(x, block=1000, out=np.empty_like(data))
    with pytest.raises(ValueError, match="shape"):
        pipe(x, block=1000, out=np.empty((2, 2), np.float32))
    with pytest.raises(ValueError, match="must not be the data"):
        pipe(x, block=1000, overlap=10, out=x)
    expected, _ = pipe(x, block=1000)
    assert pipe(x, block=1000, out=x)[0] is x
    np.testing.assert_array_equal(x, expected)
