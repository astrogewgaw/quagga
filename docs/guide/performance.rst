Performance
===========

Median wall time on a block of 4096 channels × 8192 samples (a SPOTLIGHT
beam block, 32 M samples), 12 threads, AVX-512, measured with
``pytest benchmarks --benchmark-only`` (``just bench``).

Building blocks (:mod:`quagga.stats`), with NumPy for comparison:

.. list-table::
   :header-rows: 1

   * - Operation
     - uint8
     - float32
     - NumPy (float32)
   * - Moments of every channel (``moments``)
     - 6 ms
     - 8 ms
     - ``np.var``: 74 ms
   * - Median of every channel
     - 42 ms
     - 46 ms
     - ``np.median``: 312 ms
   * - Median of every time sample (across channels)
     - 58 ms
     - 70 ms
     - ``np.median``: 2.6 s
   * - Running median along time, window 381
     - 70 ms
     - 128 ms
     -
   * - Running median across channels, window 31
     - 126 ms
     - 260 ms
     -
   * - Real FFT of every channel
     - 37 ms
     - 35 ms
     - ``np.fft.rfft``: 148 ms
   * - Masked Gaussian smoothing, sigma (15, 7.5)
     - 0.40 s
     - 0.42 s
     -

Detectors and cleaners:

.. list-table::
   :header-rows: 1

   * - Function
     - uint8
     - float32
   * - ``flag.patches``
     - 12 ms
     - 18 ms
   * - ``flag.channels("std")`` / ``"kurtosis"`` / ``"dagostino"``
     - 15–21 ms
     - 15–24 ms
   * - ``flag.channels("mad")``
     - 78 ms
     - 82 ms
   * - ``flag.channels(("skew", "kurtosis"), frame=1024)``
     - 25 ms
     - 28 ms
   * - ``flag.channels("std", method="iqrm")``
     - 18 ms
     - 25 ms
   * - ``flag.broadband(window=381)``
     - 12 ms
     - 29 ms
   * - ``flag.spectral_kurtosis(m=256)``
     - 30 ms
     - 21 ms
   * - ``flag.samples``
     - 0.17 s
     - 0.15 s
   * - ``flag.spectra``
     - 0.35 s
     - 0.41 s
   * - ``flag.sumthreshold`` (one iteration, Gaussian background)
     - 0.79 s
     - 0.81 s
   * - ``flag.arpls_st``
     - 1.3 s
     - 1.3 s
   * - ``clean.zero_dm`` (mean / regress / median / fourier)
     - 30 / 35 / 72 / 231 ms
     - 49 / 59 / 80 / 230 ms
   * - ``clean.detrend`` (zero_dm / median, window 381)
     - 39 / 202 ms
     - 68 / 294 ms
   * - ``clean.normalize``
     - 26 ms
     - 38 ms
   * - ``clean.fill("noise")``, 5% flagged
     - 25 ms
     - 40 ms
   * - ``clean.periodic`` / ``clean.fourier_mad``
     - 38 / 189 ms
     - 41 / 192 ms
   * - Pipeline: patches, channels (std, kurtosis), zero_dm, sumthreshold,
       fill
     - 0.9 s
     - 0.9 s

All results are identical for any number of threads.

Memory layout
-------------

``(nchans, nsamples)`` was chosen after measuring the same kernels on both
layouts: per-channel work along time, which dominates RFI mitigation, is as
fast or faster when each channel is contiguous (float32 running median along
time 176 → 134 ms, FFT along time 91 → 40 ms, SumThreshold pass along time
33 → 21 ms, per-channel moments 14 → 6.5 ms), while transposing a block
costs ~450 ms with NumPy.
