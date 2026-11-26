Data model
==========

Dynamic spectra
---------------

Every function takes a 2-D NumPy array of shape ``(nchans, nsamples)``: one
row per frequency channel, so each channel's time series is contiguous in
memory. ``uint8``, ``uint16`` and ``float32`` are processed natively; other
numeric dtypes are converted to ``float32``. Non-contiguous input (for
example the transpose of a time-major array) is copied once.

Data read from a filterbank file are usually time-major, ``(nsamples,
nchans)``. Transpose them once, e.g. ``np.ascontiguousarray(block.T)``,
before handing them to quagga. This layout was chosen for speed: most RFI
statistics run along time within each channel, and contiguous channels make
those passes — running medians, FFTs, SumThreshold, per-channel moments —
up to twice as fast (see :doc:`performance`).

Masks
-----

Masks are boolean arrays of the data's shape, ``True`` = flagged (bad).

* Detectors in :mod:`quagga.flag` take an optional ``mask`` of samples to
  ignore and return **only the samples they flag** (never the input mask),
  so results combine with ``|``.
* Wherever a mask is accepted, a per-channel mask of shape ``(nchans,)`` or
  a per-sample mask of shape ``(1, nsamples)`` is broadcast.
* NaNs in float data are treated like flagged samples.

Output dtypes
-------------

Cleaning functions in :mod:`quagga.clean` return the input dtype by default
(integers rounded half-to-even and clipped, as jess's ``to_dtype``) and
accept ``dtype=np.float32`` to keep full precision.

Threads and determinism
-----------------------

Every function accepts ``nthreads`` (default: the OpenMP default, which
honours ``OMP_NUM_THREADS``). Results are bit-identical for any thread
count: work is split on fixed block sizes, never on the number of threads,
and random replacement values come from a counter-based generator keyed on
``(seed, channel, sample)``.

SIMD
----

Kernels are compiled for several x86-64 targets (SSE2 up to AVX-512) or
NEON on arm64, and the best one for the CPU is chosen at run time.
:func:`quagga.build_info` shows the build; :func:`quagga.set_simd_target`
(or the ``QUAGGA_SIMD`` environment variable) forces a target.
