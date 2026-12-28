"""Synthetic dynamic spectra with injected RFI and ground-truth masks.

Data layout follows quagga's convention: shape ``(nchans, nsamples)``,
C-contiguous, one row per channel. Every injector marks the pixels it touched
in the ground-truth mask (``True`` = RFI), so tests can measure precision and
recall.

Example
-------
>>> spec = DynSpec.noise(256, 1024, seed=1)  # 256 channels, 1024 samples
>>> spec.narrowband(chans=[10, 11]).impulse(samples=[100])
>>> spec.dropout(samples=[500])
>>> data = spec.to_dtype(np.uint8)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class DynSpec:
    """A float64 dynamic spectrum plus its RFI ground truth."""

    data: np.ndarray
    mask: np.ndarray
    rng: np.random.Generator = field(repr=False)
    mean: float = 0.0
    std: float = 1.0

    # ------------------------------------------------------------------ build
    @classmethod
    def noise(
        cls,
        nchans: int,
        nsamples: int,
        *,
        seed: int | None = 0,
        mean: float = 0.0,
        std: float = 1.0,
        bandpass: np.ndarray | None = None,
    ) -> DynSpec:
        """Gaussian noise, optionally multiplied by a per-channel bandpass."""
        rng = np.random.default_rng(seed)
        data = rng.normal(mean, std, size=(nchans, nsamples))
        if bandpass is not None:
            data = mean + (data - mean) * np.asarray(bandpass)[:, None]
        mask = np.zeros((nchans, nsamples), dtype=bool)
        return cls(data=data, mask=mask, rng=rng, mean=mean, std=std)

    @property
    def nsamples(self) -> int:
        return self.data.shape[1]

    @property
    def nchans(self) -> int:
        return self.data.shape[0]

    # -------------------------------------------------------------- injectors
    def narrowband(
        self,
        chans: Sequence[int],
        *,
        amplitude: float = 10.0,
        samples: slice | None = None,
    ) -> DynSpec:
        """Persistent (or, with ``samples``, bursty) narrowband RFI."""
        cols = samples if samples is not None else slice(None)
        chans = list(chans)
        noise = self.rng.normal(
            0.0, 0.5 * self.std, size=self.data[chans][:, cols].shape
        )
        self.data[chans, cols] += amplitude * self.std + noise
        self.mask[chans, cols] = True
        return self

    def impulse(
        self,
        samples: Sequence[int],
        *,
        amplitude: float = 5.0,
        chans: slice | None = None,
    ) -> DynSpec:
        """Broadband impulsive RFI in the given time samples."""
        rows = chans if chans is not None else slice(None)
        samples = list(samples)
        self.data[rows, samples] += amplitude * self.std
        self.mask[rows, samples] = True
        return self

    def dropout(
        self, samples: Sequence[int], *, value: float | None = None
    ) -> DynSpec:
        """Time samples with all channels identical, e.g. packet loss."""
        samples = list(samples)
        self.data[:, samples] = self.mean if value is None else value
        self.mask[:, samples] = True
        return self

    def drifting(
        self,
        *,
        start_chan: int,
        drift: float,
        amplitude: float = 8.0,
        width: int = 1,
        samples: slice | None = None,
    ) -> DynSpec:
        """A tone whose channel drifts by ``drift`` channels per sample."""
        rows = range(self.nsamples)[
            samples if samples is not None else slice(None)
        ]
        for i, t in enumerate(rows):
            c0 = int(round(start_chan + drift * i))
            lo, hi = max(c0, 0), min(c0 + width, self.nchans)
            if lo < hi:
                self.data[lo:hi, t] += amplitude * self.std
                self.mask[lo:hi, t] = True
        return self

    def periodic(
        self,
        chans: Sequence[int],
        *,
        period: float,
        amplitude: float = 3.0,
        phase: float = 0.0,
    ) -> DynSpec:
        """Sinusoidally modulated RFI (period in samples), e.g. power-line."""
        t = np.arange(self.nsamples)
        mod = amplitude * self.std * np.sin(2 * np.pi * t / period + phase)
        chans = list(chans)
        self.data[chans, :] += mod[None, :]
        self.mask[chans, :] = True
        return self

    def nans(self, frac: float = 0.001) -> DynSpec:
        """Scatter NaNs (float data only); NaNs are counted as flagged."""
        hit = self.rng.random(self.data.shape) < frac
        self.data[hit] = np.nan
        self.mask |= hit
        return self

    # ---------------------------------------------------------------- output
    def to_dtype(
        self,
        dtype: np.dtype | type,
        *,
        flatten_to: float | None = None,
        scale: float | None = None,
    ) -> np.ndarray:
        """C-contiguous copy in ``dtype``. Integer output is shifted/scaled to
        sit around ``flatten_to`` (default: 1/4 of full range, as jess does)
        and clipped/rounded."""
        dtype = np.dtype(dtype)
        if dtype.kind == "f":
            return np.ascontiguousarray(self.data, dtype=dtype)
        info = np.iinfo(dtype)
        center = flatten_to if flatten_to is not None else (info.max + 1) / 4
        scale = scale if scale is not None else center / 8 / self.std
        out = (
            center
            + (np.nan_to_num(self.data, nan=self.mean) - self.mean) * scale
        )
        return np.ascontiguousarray(
            np.clip(np.rint(out), info.min, info.max), dtype=dtype
        )


def recall_precision(
    found: np.ndarray, truth: np.ndarray
) -> tuple[float, float]:
    """Recall (fraction of true RFI flagged) and precision (fraction of flags
    that are true RFI). Shapes must match; empty denominators give 1.0."""
    found = np.asarray(found, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    tp = np.count_nonzero(found & truth)
    recall = tp / np.count_nonzero(truth) if truth.any() else 1.0
    precision = tp / np.count_nonzero(found) if found.any() else 1.0
    return recall, precision
