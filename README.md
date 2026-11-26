# quagga

Fast, CPU-only RFI (radio frequency interference) mitigation for radio
astronomy dynamic spectra.

* **Fast**: C++17 kernels with SIMD (xsimd; SSE2 to AVX-512, NEON) chosen at
  run time, OpenMP threads, and cache-friendly memory access. Results are
  bit-identical for any thread count.
* **Simple**: one consistent API over NumPy arrays of shape `(nchans,
  nsamples)`. Detectors return masks, cleaners return data, and a pipeline
  runs them over long observations block by block.
* **Self-contained**: `pip install quagga`. NumPy is the only runtime
  dependency; quagga does no file I/O.

quagga offers the RFI mitigation features of
[jess](https://github.com/josephwkania/jess),
[STRIPE](https://github.com/RaghavWani/STRIPE) /
[filtool](https://github.com/ypmen/PulsarX),
[GPTool](https://github.com/chowdhuryaditya/gptool),
[dpflgr](https://github.com/telegraphic/dpflgr),
[IQRM](https://github.com/v-morello/iqrm) and AOFlagger-style SumThreshold,
written independently and validated against them.

## Install

```sh
pip install quagga
```

## Quick start

```python
import numpy as np
import quagga
from quagga import clean, flag, masks

# A filterbank block is usually (nsamples, nchans): transpose it once.
data = np.ascontiguousarray(block.T)          # (nchans, nsamples), uint8/uint16/float32

mask = flag.patches(data)                     # dropped packets
mask |= flag.channels(data, ("std", "kurtosis"), mask=mask)   # bad channels
data = clean.zero_dm(data, mask=mask)         # remove broadband common mode
mask |= flag.sumthreshold(data, mask=mask)    # bursty and narrowband RFI
mask = masks.dilate(mask, (1, 3))
data = clean.fill(data, mask, "noise")        # replace flagged samples
```

The same as a pipeline, run on a memory-mapped file 8192 samples at a time:

```python
pipe = quagga.Pipeline([
    flag.patches,
    (flag.channels, {"stat": ("std", "kurtosis")}),
    clean.zero_dm,
    flag.sumthreshold,
    (masks.dilate, {"size": (1, 3)}),
    (clean.fill, {"method": "noise"}),
])
cleaned, mask = pipe(np.load("data.npy", mmap_mode="r"), block=8192, overlap=256)
```

## What is in it

| Module | Contents |
|---|---|
| `quagga.flag` | `channels` (std, MAD, kurtosis, D'Agostino, Jarque–Bera, entropy, ... per channel or per block; z-score or IQRM), `samples`, `spectra`, `broadband`, `patches`, `spectral_kurtosis`, `sumthreshold`, `arpls_st` |
| `quagga.clean` | `zero_dm` (mean, median, regression, Fourier), `detrend`, `normalize`, `rescale`, `fill`, `periodic`, `fourier_mad`, `to_dtype` |
| `quagga.masks` | `dilate`, `sir`, `occupancy`, `flag_occupancy`, `flag_edges` |
| `quagga.bandpass` | `fit` with `median`, `poly`, `cheb`, `bspline`, `arpls` |
| `quagga.stats` | moments, quantiles, MAD, running median/mean, Gaussian and Savitzky–Golay filters, decimation, real FFTs |

## Performance

4096 channels × 8192 samples, 12 threads (AVX-512), float32:

| Operation | quagga | NumPy |
|---|---|---|
| Median of every channel | 46 ms | 312 ms |
| Median of every time sample | 70 ms | 2.6 s |
| Real FFT of every channel | 35 ms | 148 ms |
| Variance of every channel | 8 ms | 74 ms |
| Running median along time (window 381) | 128 ms | |
| `flag.channels("kurtosis")` | 16 ms | |
| `flag.sumthreshold` (one iteration) | 0.8 s | |
| Pipeline: patches, channel stats, zero-DM, SumThreshold, noise fill | 0.9 s | |

Results are bit-identical for any thread count. More in the documentation
(`just docs`, page *Performance*).

## Citing

Please cite the papers behind the detectors you use (listed in each
docstring and in `docs/references.rst`), e.g. Offringa et al. 2010
(SumThreshold), Morello et al. 2022 (IQRM), Nita & Gary 2010 (spectral
kurtosis), Zeng et al. 2021 (ArPLS-ST), Eatough et al. 2009 (zero-DM) and
Maan et al. 2021 (RFIClean).

## Licence

MIT. Bundled: xsimd and pocketfft (BSD-3-Clause). GPL-licensed and
unlicensed upstream code (PulsarX, XLibs, GPTool, dpflgr) was read for the
algorithms only; no code was copied.
