# CLAUDE.md

Guidance for working in this repository.

## What this is

`quagga` is a Python package of **RFI (radio frequency interference) mitigation
routines** for radio astronomy data (filterbank / dynamic spectra). The
algorithms are written in **C++17** and exposed to Python with **nanobind**.
It is **CPU-only**: speed comes from SIMD vectorisation, OpenMP threading, and
cache-friendly memory access, not from GPUs.

Algorithms are ported from (and validated against):

- **jess** — https://github.com/josephwkania/jess (MAD/SAD filters, zero-DM,
  FFT-MAD, Gaussianity tests, SumThreshold/ArPLS-ST, channel maskers, fitters)
- **STRIPE** — https://github.com/RaghavWani/STRIPE (patch filter, skewness–
  kurtosis filter, running-median baseline filter; a single-file C/OpenMP code)
- **dpflgr** — https://github.com/telegraphic/dpflgr (SumThreshold after
  Offringa et al. 2010, bandpass normalisation, occupancy flagging)
- **filtool / PulsarX** — https://github.com/ypmen/PulsarX, RFI stages in
  https://github.com/ypmen/XLibs (`src/module/{patch,preprocesslite,baseline,
  equalize,rfi}.cpp`). STRIPE is adapted from filtool; use filtool as the
  primary reference for the STRIPE stages.
- **GPTool** — https://github.com/chowdhuryaditya/gptool (GMRT: MAD / histogram
  robust statistics, bandshape channel flagging, zero-DM time flagging, flag
  smoothing / width threshold / subband confirmation, zero-DM regression)
- others (IQRM, spectral kurtosis, SIR dilation, …) — see `TODO.md`.

`TODO.md` is the implementation plan and the list of algorithms. Keep it up to
date: tick items off as they land, and add new findings there rather than here.

## Commands

```sh
just install     # pip install --no-build-isolation -Ceditable.rebuild=true -ve .
just test        # pytest -vv tests
just bench       # pytest-benchmark suite in benchmarks/
just stubs       # regenerate src/quagga/_core.pyi (run after changing bindings)
just check-simd  # ODR guard: per-arch objects may only export arch-tagged symbols
just lint        # clang-format, cpplint, clang-tidy, ruff (also run in CI)
just fmt         # format C++ and Python in place
just clean
```

Build options (pass as `-Ccmake.define.NAME=VALUE`): `QUAGGA_OPENMP` (ON),
`QUAGGA_SIMD_DISPATCH` (ON), `QUAGGA_NATIVE` (OFF; `-march=native`, single
target, local use only). `quagga.build_info()` shows what a build contains;
`QUAGGA_SIMD=<target>` or `quagga.set_simd_target()` forces a SIMD target.

First-time dev setup (build deps must be in the env because of
`--no-build-isolation`):

```sh
pip install nanobind "scikit-build-core[pyproject]" setuptools-scm numpy pytest scipy pytest-benchmark
just install
```

With `-Ceditable.rebuild=true`, C++ changes are rebuilt on `import quagga`.
Run a single test with `pytest -vv tests/test_x.py::test_name`.

## Layout

```
CMakeLists.txt            # targets: quagga_kernels (static), _core (extension)
cmake/
  QuaggaDependencies.cmake  # FetchContent xsimd + pocketfft (pinned URL + SHA256)
  QuaggaSimd.cmake          # SIMD target table, quagga_add_simd_kernels()
src/quagga/               # Python package and C++ sources side by side (as in priwo)
  base/                   # config, View2D, runtime API, simd dispatch, edges, rng
  statistics/             # moments, selection/median, running filters, savgol
  filters/                # one .hpp (+ .cpp) per algorithm family
  fft/rfft.hpp            # pocketfft; baseline-only
  bindings/               # nanobind glue only: module.cpp, bindings.hpp, convert.hpp
  <area>/<family>.inst.cpp  # explicit instantiations for QUAGGA_ARCH
  _validate.py            # array/axis/mode/nthreads checks + dtype conversion
  flag.py, clean.py, masks.py, bandpass.py, stats.py, pipeline.py  # public API
  _core.pyi               # generated stubs (`just stubs`), committed
tests/                    # pytest; synth.py = synthetic RFI generator + truth masks
  reference/numpy_ref.py  # NumPy oracles (CI); test_reference_*.py = scipy/jess (local)
benchmarks/               # pytest-benchmark (bench_*.py), standard block sizes
tools/                    # dev scripts (check_simd_symbols.py)

Python modules (Phase 7 API): flag (detectors), clean (transforms), masks,
bandpass (fitters), stats (primitives + FFTs), pipeline (Pipeline/step).
docs/ = Sphinx (`just docs`). The C++ folder is `statistics/`, not `stats/`,
because `stats.py` is next to it. Wheels exclude *.cpp and *.hpp.
```

Generated at configure time (in the build dir): `quagga/simd_targets.hpp`
(`QUAGGA_FOR_EACH_ARCH`, `QUAGGA_ARCH_LIST`, `QUAGGA_ARCH_NAMES`) and one
`<family>_<target>.cpp` per kernel family and SIMD target.

### Adding a kernel family

1. Header `src/quagga/<area>/<family>.hpp`: functor(s) with call operator
   templated on `Arch`, **defined out of class**; a macro
   `QUAGGA_<FAMILY>_KERNELS(EXTERN, A)` listing every instantiation; expand it
   with `extern` over `QUAGGA_FOR_EACH_ARCH`; public dispatching wrappers inside
   `#ifndef QUAGGA_ARCH`. See `statistics/reduce.hpp`.
2. `src/quagga/<area>/<family>.inst.cpp`: `QUAGGA_<FAMILY>_KERNELS(, QUAGGA_ARCH)`.
3. Add it to `quagga_add_simd_kernels(...)` in `CMakeLists.txt`.
4. Bind in `bindings/<family>.cpp` (declare it in `bindings.hpp`), wrap in `src/quagga/`, `just stubs`.

Baseline-only code (STL sort/selection, e.g. `statistics/select.hpp`,
`statistics/running_median.hpp`, `filters/replace.hpp`) `#error`s if included with
`QUAGGA_ARCH` defined. Shared building blocks: `base/edges.hpp` (edge modes),
`base/parallel.hpp` (`QUAGGA_OMP(...)`; use `QUAGGA_OMP_PARALLEL_FOR(...)` / `QUAGGA_OMP_FOR(...)` for loops — clang-format mis-parses `for` inside macro args), `QUAGGA_SIMD(...)` in `config.hpp`,
`base/aligned.hpp`, `base/rng.hpp`. For determinism, split parallel work on
fixed block/tile sizes (never on thread count) and combine partials in order.

## Conventions

### Data model (applies to every routine)

- Dynamic spectra are 2-D, **C-contiguous, shape `(nchans, nsamples)`**: one
  row per channel, each channel's time series contiguous (user's decision,
  Phase 7; also measured faster for the per-channel work that dominates). In
  C++ `View2D` rows are channels and columns are samples; kernels say "rows"
  / "columns" (axis 0 = down columns = across channels, axis 1 = along rows =
  time). Do not silently transpose; if an algorithm wants the other axis
  contiguous, gather tiles into a scratch buffer.
- quagga's aim is the *features* of the reference packages, simpler and
  faster — never emulations of them: no functions reproducing an upstream
  pipeline or named after it (no `stripe()`, `gptool()`, `seek()`), no
  compatibility knobs, no I/O helpers or CLI. Users pass NumPy arrays.
- Supported input dtypes: `uint8`, `uint16`, `float32` (add `uint32`/`float64`
  only if needed). Compute in `float32`; **accumulate moments/sums in `double`**
  (or compensated float) — 4th moments over thousands of samples lose precision
  in float.
- Masks are `bool`/`uint8` arrays, **`True` = flagged (bad)**, the same shape as
  the data; `(nchans,)` and `(1, nsamples)` masks broadcast.
- Detectors (`quagga.flag`) return **only the new flags** (never the input
  mask); the `mask` argument marks samples to ignore. Cleaners
  (`quagga.clean`) return data in the input dtype unless `dtype=` is given.
  Detection and replacement stay separate; `quagga.Pipeline` composes them.
- Replacement policies (mean, median, Gaussian noise with channel stats, zero)
  are shared code in `filters/replace.hpp`, not reimplemented per filter.
- Integer outputs are clipped and rounded back to the input dtype only at the
  very end (`to_dtype` semantics from jess).

### C++

- Follow the Google C++ Style Guide, as priwo does (`.clang-format`,
  `.clang-tidy`, `CPPLINT.cfg`; run `just lint`): 80 columns, `CamelCase`
  functions and types, `kConstants`, `member_`, include guards
  `QUAGGA_<PATH>_HPP_`, the copyright header, helpers in namespace `internal`.
  Deviations: exceptions are used, and the standard is C++17.
- Templates (kernels) live in `.hpp`; everything else is declared in the `.hpp`
  and defined in a `.cpp` listed in `quagga_kernels`. Namespace `quagga`.
  Kernels take raw pointers + sizes/strides (or a tiny `View2D<T>` struct), never
  nanobind types, so they can be unit-tested and benchmarked without Python.
- Templates on the element type; dispatch from dtype once, at the binding layer.
- No heap allocation inside hot loops; allocate scratch once per call (or per
  thread) and reuse. Prefer `std::vector` / `std::unique_ptr<T[]>` with 64-byte
  alignment for SIMD buffers.
- No `printf`/logging from kernels. Return statistics (kill fractions, etc.) as
  values if they are useful.
- Errors: throw `std::invalid_argument` / `std::runtime_error`; nanobind maps
  them to `ValueError` / `RuntimeError`.

### SIMD

- First rely on auto-vectorisation: simple contiguous inner loops over the
  channel axis, `#pragma omp simd` (with `reduction(...)` where needed), no
  aliasing (`__restrict`), no branches in the inner loop (use masks/selects).
- Hand-written SIMD goes through **xsimd** (header-only, fetched at build time
  via CMake `FetchContent`, pinned tag — never a user-installed dependency).
  Kernels are templates on `class Arch`; each target (x86-64: `avx512` =
  `xsimd::avx512bw`, `avx2` = `fma3<avx2>`, `sse4_2`, `sse2`; arm64: `neon64`;
  table in `cmake/QuaggaSimd.cmake`) is explicitly instantiated in its own TU
  compiled with that target's flags, and selected at runtime by
  `quagga::simd::dispatch(functor, args...)` (honours `set_simd_target`, so
  every path is testable via the `simd_target` fixture). Never use raw `<immintrin.h>`
  intrinsics in kernels, and never build release wheels with `-march=native`
  — wheels must run on any x86-64 / arm64 machine.
- Per-arch TUs are compiled with different `-m` flags into one binary, so any
  non-template inline function or STL algorithm instantiation emitted there
  can be merged by the linker with an AVX-512 copy (SIGILL on old CPUs).
  Code reachable from a per-arch kernel must be templated on `Arch` or
  always-inline; do STL sorting/selection in baseline code. `just check-simd`
  (also run in CI) enforces this on the object files.
- `Arch::supported()` is a *compile-time* property of the current TU; for
  runtime CPU detection use `xsimd::available_architectures().has(Arch{})`.
- `-ffast-math` must **not** be applied globally: it makes `std::isnan`
  unreliable and NaN-as-mask is part of the API. Enable specific flags
  (`-fno-math-errno`, `-fno-trapping-math`) or per-function attributes instead.

### Dependencies and licensing

- `pip install quagga` must be all a user needs. Runtime Python dependency is
  NumPy only; C++ dependencies (xsimd, pocketfft) are header-only, fetched by
  CMake `FetchContent` at pinned versions, and compiled into the extension.
- The project is MIT. Bundled dependencies must be permissively licensed
  (MIT/BSD/Apache); **no GPL/LGPL code** (hence pocketfft, not FFTW).
- Upstream references with incompatible or no licences — PulsarX (GPL-3.0),
  XLibs, GPTool and dpflgr (no licence) — are read for the algorithms only. Write
  quagga's code independently; never copy or line-by-line translate theirs.
  Cite them in docstrings.

### OpenMP

- Parallelise over the outermost independent axis (time blocks, or channel
  tiles) with `schedule(static)`; one parallel region per pass, not per row.
- Respect a `nthreads` argument (default: OpenMP default) on every public
  function; never hard-code thread counts.
- Avoid false sharing: per-thread accumulators padded to 64 bytes or reduced
  via `reduction` clauses. No `atomic`/`critical` in hot loops.
- **Results must be bit-identical regardless of thread count.** In particular,
  random replacement uses a counter-based RNG (e.g. Philox/splitmix keyed on
  `(seed, sample_index, chan_index)`), not per-thread stateful RNGs.
- OpenMP must be optional at build time (`QUAGGA_OPENMP=ON` default) so macOS
  builds without libomp still work, single-threaded.

### Bindings (nanobind)

- Bindings live only in `src/quagga/bindings/`. Use the `CArray1D/CArray2D<T>`
  aliases (`nb::ndarray<T, nb::ndim<N>, nb::c_contig, nb::device::cpu>`) with
  `nb::arg(...).noconvert()` — bindings never copy/convert silently; the
  Python wrapper decides. For in-place routines require writable arrays.
- Release the GIL (`nb::gil_scoped_release`) around every kernel call.
- Return new arrays with `nb::ndarray<nb::numpy, ...>` owning a capsule — no
  copies on the way out.
- Python wrappers in `src/quagga/` handle: `np.ascontiguousarray`, dtype
  checks, default parameters, docstrings (Google style), and composing kernels
  into pipelines. Keep heavy logic out of Python.
- Python follows the Google Python Style Guide through Ruff (80 columns; rules in
  `pyproject.toml`): docstrings have `Args:`, `Returns:` and `Raises:`.
- The version comes from git tags (setuptools-scm); never write it by hand.
- Keep `_core.pyi` regenerated with `just stubs` and commit it.

### Testing

- Every kernel has a pytest that compares against a **reference
  implementation** (the upstream jess/dpflgr Python code, or a NumPy/SciPy
  re-implementation in `tests/reference/`), on synthetic data with injected RFI
  (narrowband, broadband impulses, drifting/periodic) and on pure Gaussian noise
  (check false-positive rate).
- Reference packages (jess, scipy, …) live in the `reference` extra; runtime
  depends only on NumPy. **Reference comparisons run locally only, never in
  CI (for now):** mark them `@pytest.mark.reference` and use
  `pytest.importorskip(...)` for the package. CI deselects them
  (`-m "not reference"`) and `conftest.py` also skips them when `CI` is set.
  Tests that CI runs must depend only on NumPy + quagga (+ `tests/synth.py`).
- Test edge cases: `nchans`/`nsamples` not multiples of SIMD width or block
  size, all-flagged input, constant input (zero variance), NaNs, 1 thread vs N
  threads give identical output.
- Exact equality with upstream is not required where upstream is
  thread-count-dependent (STRIPE's RNG) or uses different tie-breaking for
  even-length medians; document deviations in the function docstring.

### Performance

- Benchmark before and after optimising (`benchmarks/`), on realistic sizes
  (e.g. 4096 chans × 8192 samples, uint8 and float32). Report throughput as
  samples/s or GB/s and compare to the upstream implementation.
- Prefer algorithmic wins first: O(1) histogram running medians for 8-bit data,
  `nth_element` instead of sorting, two-pass instead of N-pass.
