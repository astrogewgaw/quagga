<div style="font-family:JetBrainsMono Nerd Font">
<div align="center">
<img
    alt="quagga: Fast RFI mitigation for radio data."
    src=https://raw.githubusercontent.com/astrogewgaw/logos/main/quagga/quagga.png
/>
</div>
<br/>

![License][license-badge]
![Version][version-badge]
![Python versions][pyversions-badge]

![Tests][tests-badge]
[![Interrogate][interrogate-badge]][interrogate]

![Stars][stars-badge]
![Downloads][dm-badge]
[![Issues][issues-badge]][issues]

[![Gitmoji][gitmoji-badge]][gitmoji]
[![Ruff][ruff-badge]][ruff]

<div align="justify">

<h2>What is this?</h2>

[**`quagga`**][quagga] is a library that finds and removes radio frequency
interference (RFI) in radio astronomy data (filterbanks, or dynamic spectra). It
offers the RFI mitigation features of the following packages, written
independently[^1] and validated against them:

- [**`jess`**][jess],
- [**`STRIPE`**][stripe] and [**`filtool`**][pulsarx],
- [**`GPTool`**][gptool],
- [**`dpflgr`**][dpflgr],
- [**`IQRM`**][iqrm],
- [**`AOFlagger`**][aoflagger]-style SumThreshold.

They are organised into these modules:

| Module | Contents |
|---|---|
| `quagga.flag` | `channels` (std, MAD, kurtosis, D'Agostino, Jarque–Bera, entropy, ... per channel or per block; z-score or IQRM), `samples`, `spectra`, `broadband`, `patches`, `spectral_kurtosis`, `sumthreshold`, `arpls_st` |
| `quagga.clean` | `zero_dm` (mean, median, regression, Fourier), `detrend`, `normalize`, `rescale`, `fill`, `periodic`, `fourier_mad`, `to_dtype` |
| `quagga.masks` | `dilate`, `sir`, `occupancy`, `flag_occupancy`, `flag_edges` |
| `quagga.bandpass` | `fit` with `median`, `poly`, `cheb`, `bspline`, `arpls` |
| `quagga.stats` | moments, quantiles, MAD, running median/mean, Gaussian and Savitzky–Golay filters, decimation, real FFTs |

`quagga`'s API is deliberately _simple_: every function takes and returns NumPy
arrays of shape `(nchans, nsamples)`. Detectors return masks (`True` = bad),
cleaners return data, and a pipeline runs them over long observations block by
block. `quagga` does no file I/O, and has just a single dependency:
[**`numpy`**][numpy]. This makes it an ideal choice to drop into your projects.

Every algorithm runs on the CPU, is written in C++, and is bound to Python with
[**`nanobind`**][nanobind][^2]. The kernels use SIMD via [**`xsimd`**][xsimd]
(SSE2 to AVX-512, or NEON, chosen at run time) and [**OpenMP**][openmp] threads,
and give bit-identical results for any number of threads. The C++ code follows
the [**Google C++ Style Guide**][google-style], and sits right next to the
Python package, in [`src/quagga`](src/quagga).

```python
import numpy as np
import quagga
from quagga import clean, flag, masks

# A filterbank block is usually (nsamples, nchans): transpose it once.
data = np.ascontiguousarray(block.T)  # (nchans, nsamples), uint8/uint16/float32

mask = flag.patches(data)  # dropped packets
mask |= flag.channels(data, ("std", "kurtosis"), mask=mask)  # bad channels
data = clean.zero_dm(data, mask=mask)  # remove broadband common mode
mask |= flag.sumthreshold(data, mask=mask)  # bursty and narrowband RFI
mask = masks.dilate(mask, (1, 3))
data = clean.fill(data, mask, "noise")  # replace flagged samples
```

The same as a pipeline, run on a memory-mapped file 8192 samples at a time:

```python
pipe = quagga.Pipeline(
    [
        flag.patches,
        (flag.channels, {"stat": ("std", "kurtosis")}),
        clean.zero_dm,
        flag.sumthreshold,
        (masks.dilate, {"size": (1, 3)}),
        (clean.fill, {"method": "noise"}),
    ]
)
cleaned, mask = pipe(
    np.load("data.npy", mmap_mode="r"), block=8192, overlap=256
)
```

`quagga` is well-tested, via [**`pytest`**][pytest]. If you find a bug, or would
like to suggest a feature, feel free to open an [issue][issues].

<h2>Installing</h2>

`quagga` is not on [**`PyPI`**][pypi] yet. Install it from its repository:

```bash
pip install git+https://github.com/astrogewgaw/quagga
```

This builds the C++ extension with [**`CMake`**][cmake],
[**`scikit-build-core`**][scikit-build-core] and `nanobind`, so it needs a
compiler that supports C++17. If OpenMP is available, it is used to run the
kernels in parallel.

<h2>Performance</h2>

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

More in the documentation (`just docs`, page _Performance_).

<h2>Citing</h2>

Please cite the papers behind the detectors you use. They are listed in each
docstring and in [`docs/references.rst`](docs/references.rst), for example:

- Offringa et al. 2010 (SumThreshold),
- Morello et al. 2022 (IQRM),
- Nita & Gary 2010 (spectral kurtosis),
- Zeng et al. 2021 (ArPLS-ST),
- Eatough et al. 2009 (zero-DM),
- Maan et al. 2021 (RFIClean).

<h2>Developing</h2>

The development tasks are run with [**`just`**][just]:

```bash
just install     # Editable install; C++ changes are rebuilt on import.
just test        # Run the tests.
just lint        # Check style: clang-format, cpplint, clang-tidy and ruff.
just fmt         # Format the C++ and Python code in place.
just bench       # Run the benchmarks.
just docs        # Build the documentation.
just stubs       # Regenerate the type stubs of the C++ extension.
just check-simd  # Check that the SIMD targets do not share code.
```

<br/>

[^1]:
    GPL-licensed and unlicensed upstream code (PulsarX, XLibs, GPTool, dpflgr)
    was read for the algorithms only; no code was copied. `quagga` is licensed
    under the MIT licence, and bundles `xsimd` and [**`pocketfft`**][pocketfft]
    (BSD-3-Clause).

[^2]:
    [**`nanobind`**][nanobind] is only needed to build `quagga`, not to use it.
    The wheels contain a single compiled module.

</div>
</div>

[pypi]: https://pypi.org
[numpy]: https://numpy.org
[cmake]: https://cmake.org
[pytest]: https://pytest.org
[gitmoji]: https://gitmoji.dev
[openmp]: https://www.openmp.org
[just]: https://github.com/casey/just
[ruff]: https://github.com/astral-sh/ruff
[iqrm]: https://github.com/v-morello/iqrm
[pulsarx]: https://github.com/ypmen/PulsarX
[jess]: https://github.com/josephwkania/jess
[nanobind]: https://github.com/wjakob/nanobind
[stripe]: https://github.com/RaghavWani/STRIPE
[quagga]: https://github.com/astrogewgaw/quagga
[xsimd]: https://github.com/xtensor-stack/xsimd
[dpflgr]: https://github.com/telegraphic/dpflgr
[pocketfft]: https://github.com/mreineck/pocketfft
[gptool]: https://github.com/chowdhuryaditya/gptool
[aoflagger]: https://gitlab.com/aroffringa/aoflagger
[issues]: https://github.com/astrogewgaw/quagga/issues
[interrogate]: https://github.com/econchick/interrogate
[google-style]: https://google.github.io/styleguide/cppguide.html
[scikit-build-core]: https://github.com/scikit-build/scikit-build-core
[dm-badge]: https://img.shields.io/pypi/dm/quagga?style=for-the-badge
[version-badge]: https://img.shields.io/pypi/v/quagga?style=for-the-badge
[stars-badge]: https://img.shields.io/github/stars/astrogewgaw/quagga?style=for-the-badge
[pyversions-badge]: https://img.shields.io/pypi/pyversions/quagga.svg?style=for-the-badge
[issues-badge]: https://img.shields.io/github/issues/astrogewgaw/quagga?style=for-the-badge
[license-badge]: https://img.shields.io/github/license/astrogewgaw/quagga?style=for-the-badge
[gitmoji-badge]: https://img.shields.io/badge/gitmoji-%20😜%20😍-FFDD67.svg?style=for-the-badge
[interrogate-badge]: https://raw.githubusercontent.com/astrogewgaw/quagga/main/assets/interrogate.svg
[tests-badge]: https://img.shields.io/github/actions/workflow/status/astrogewgaw/quagga/ci.yml?branch=main&style=for-the-badge
[ruff-badge]: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&style=for-the-badge
