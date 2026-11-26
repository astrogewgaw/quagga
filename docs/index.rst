quagga
======

Fast, CPU-only RFI (radio frequency interference) mitigation for radio
astronomy dynamic spectra. The algorithms are written in C++ (SIMD via xsimd,
threads via OpenMP) and exposed to Python with nanobind; ``pip install
quagga`` is all you need, and NumPy is the only runtime dependency.

quagga provides the RFI mitigation features of jess, STRIPE/filtool, GPTool,
dpflgr, IQRM, AOFlagger-style SumThreshold and others under one small,
consistent API — it does not copy their interfaces. It does no file I/O: you
pass NumPy arrays of shape ``(nchans, nsamples)``.

.. code-block:: python

   import quagga
   from quagga import clean, flag

   # data: (nchans, nsamples) uint8 / uint16 / float32 array
   mask = flag.patches(data)
   mask |= flag.channels(data, ("std", "kurtosis"), mask=mask)
   data = clean.zero_dm(data, mask=mask)
   mask |= flag.sumthreshold(data, mask=mask)
   data = clean.fill(data, mask, "noise")

.. toctree::
   :maxdepth: 2
   :caption: Guide

   guide/data
   guide/detect
   guide/clean
   guide/pipeline
   guide/performance

.. toctree::
   :maxdepth: 2
   :caption: API

   api/flag
   api/clean
   api/masks
   api/bandpass
   api/stats
   api/pipeline
   api/runtime

.. toctree::
   :maxdepth: 1
   :caption: About

   references
