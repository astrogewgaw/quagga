Detecting RFI
=============

Every detector in :mod:`quagga.flag` returns a mask of the samples it
flags. Choose detectors by the kind of RFI:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - RFI
     - Detectors
   * - Bad channels (persistent narrowband RFI, dead or noisy channels)
     - :func:`~quagga.flag.channels` with ``"std"``, ``"mad"``, ``"mean"``,
       ``"kurtosis"``, ``"dagostino"``, ``"entropy"``, ...;
       ``method="iqrm"`` when many neighbouring channels are bad
   * - Bursty narrowband RFI
     - :func:`~quagga.flag.channels` with ``frame=...`` (Gaussianity tests
       per block), :func:`~quagga.flag.spectra`,
       :func:`~quagga.flag.spectral_kurtosis` (power data),
       :func:`~quagga.flag.sumthreshold`
   * - Broadband impulses
     - :func:`~quagga.flag.broadband` (zero-DM series),
       :func:`~quagga.flag.sumthreshold`
   * - Single-sample spikes in a channel
     - :func:`~quagga.flag.samples`
   * - Dropped packets / blanked spectra
     - :func:`~quagga.flag.patches`
   * - Smooth, extended features (blobs) and band RFI
     - :func:`~quagga.flag.sumthreshold`, :func:`~quagga.flag.arpls_st`
   * - Periodic RFI
     - :func:`quagga.clean.periodic` (broadband),
       :func:`quagga.clean.fourier_mad` (narrowband) — removed in the
       Fourier domain rather than flagged

Masks can then be grown with :func:`quagga.masks.dilate` or the
scale-invariant rank operator :func:`quagga.masks.sir`, and channels or
samples that are mostly flagged can be flagged entirely with
:func:`quagga.masks.flag_occupancy`.

Thresholds
----------

Most detectors use robust statistics (median and normal-scaled MAD), so
``sigma`` is in units of the noise's standard deviation. ``side`` chooses
excess power (``"high"``), deficits (``"low"``) or both. Statistics in
:func:`~quagga.flag.channels` are first detrended across the band (a
31-channel running median by default) so that the bandpass shape is not
mistaken for RFI.
