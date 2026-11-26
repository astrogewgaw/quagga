Cleaning
========

:mod:`quagga.clean` changes the data:

* :func:`~quagga.clean.zero_dm` — remove the signal common to all channels
  (mean, median, per-channel regression, or low Fourier modes across the
  band).
* :func:`~quagga.clean.detrend` — remove slow variations along time
  (per-channel running median, or a regression on the smoothed zero-DM
  series).
* :func:`~quagga.clean.normalize` — zero mean and unit spread per channel
  (``robust=True`` for median/MAD).
* :func:`~quagga.clean.rescale` — map to a target mean and rms and convert,
  e.g. to 8-bit data centred on 64.
* :func:`~quagga.clean.fill` — replace flagged samples (Gaussian noise with
  the channel's statistics, its mean or median, or a constant).
* :func:`~quagga.clean.periodic` and :func:`~quagga.clean.fourier_mad` —
  remove periodic RFI in the Fourier domain.

The ``mask`` argument keeps flagged samples out of the statistics each step
estimates; flagged samples are otherwise returned unchanged, so replace them
with :func:`~quagga.clean.fill` at the end.
