References
==========

quagga implements published algorithms and the RFI mitigation features of
the software below. Code from packages under incompatible licences (GPL) or
no licence was read for the algorithms only; quagga's implementation is
independent. Cite the original papers when you use the corresponding
detectors.

Papers
------

* **SumThreshold** — A. R. Offringa et al. 2010, MNRAS 405, 155.
  :func:`quagga.flag.sumthreshold`.
* **Scale-invariant rank operator** — A. R. Offringa, J. J. van de Gronde &
  J. B. T. M. Roerdink 2012, A&A 539, A95. :func:`quagga.masks.sir`.
* **SEEK** (masked Gaussian background for SumThreshold) — J. Akeret et al.
  2017, Astronomy and Computing 18, 35. :func:`quagga.flag.sumthreshold`.
* **ArPLS-SumThreshold** — Q. Zeng et al. 2021, MNRAS 500, 2969.
  :func:`quagga.flag.arpls_st`.
* **arPLS** — S.-J. Baek, A. Park, Y.-J. Ahn & J. Choo 2015, Analyst 140,
  250. :func:`quagga.bandpass.arpls`.
* **IQRM** — V. Morello et al. 2022, MNRAS 511, 1393.
  :func:`quagga.flag.channels` (``method="iqrm"``).
* **Spectral kurtosis** — G. M. Nita & D. E. Gary 2010, MNRAS 406, L60.
  :func:`quagga.flag.spectral_kurtosis`.
* **Zero-DM filtering** — R. P. Eatough, E. F. Keane & A. G. Lyne 2009,
  MNRAS 395, 410. :func:`quagga.clean.zero_dm`.
* **RFIClean** (periodic RFI) — Y. Maan, J. van Leeuwen & D. Vohl 2021, A&A
  650, A80. :func:`quagga.clean.periodic`.
* **STRIPE** — R. Wani et al. 2026. Patch filter, skewness–kurtosis filter
  and baseline filter: :func:`quagga.flag.patches`,
  :func:`quagga.flag.channels`, :func:`quagga.clean.detrend`.
* D'Agostino's K² test — R. B. D'Agostino, A. Belanger & R. B. D'Agostino
  Jr. 1990, The American Statistician 44, 316. Jarque–Bera test — C. M.
  Jarque & A. K. Bera 1980, Economics Letters 6, 255.

Software
--------

* **jess** (J. Kania, MIT) — https://github.com/josephwkania/jess: MAD/SAD
  filters, FFT-MAD, zero-DM FFT, Gaussianity tests, channel maskers,
  bandpass fitters, SumThreshold and ArPLS-ST.
* **STRIPE** (R. Wani) — https://github.com/RaghavWani/STRIPE.
* **filtool / PulsarX** (Y. Men, GPL-3.0) — https://github.com/ypmen/PulsarX
  and https://github.com/ypmen/XLibs. Algorithm reference only.
* **GPTool** (A. Chowdhury, no licence) —
  https://github.com/chowdhuryaditya/gptool. Robust histogram statistics,
  bandshape and zero-DM flagging. Algorithm reference only.
* **dpflgr** (D. C. Price, no licence) — https://github.com/telegraphic/dpflgr.
  Algorithm reference only.
* **iqrm** (V. Morello, MIT) — https://github.com/v-morello/iqrm, and
  **iqrm_apollo** (K. Rajwade, MIT).
* **mad-filter-gpu** — https://github.com/rohinijoshi06/mad-filter-gpu.

Bundled
-------

* **xsimd** (BSD-3-Clause) — https://github.com/xtensor-stack/xsimd.
* **pocketfft** (M. Reinecke, BSD-3-Clause) —
  https://github.com/mreineck/pocketfft.
