Pipelines
=========

:class:`quagga.Pipeline` runs a list of steps that share one mask. A step is
a function from :mod:`quagga.flag` (its flags are added to the mask),
:mod:`quagga.clean` (it replaces the data) or :mod:`quagga.masks` (it
replaces the mask), optionally with keyword arguments:

.. code-block:: python

   import quagga
   from quagga import clean, flag, masks

   pipe = quagga.Pipeline([
       flag.patches,
       (flag.channels, {"stat": ("std", "kurtosis")}),
       clean.zero_dm,
       (flag.sumthreshold, {"sigma": 6}),
       (masks.dilate, {"size": (1, 3)}),
       (clean.fill, {"method": "noise"}),
   ])
   cleaned, mask = pipe(data)

Other callables are wrapped with :func:`quagga.step`, which needs the kind:

.. code-block:: python

   quagga.step(lambda x, mask: x > 250, kind="flag")

Long observations
-----------------

``pipe(data, block=8192, overlap=512)`` processes consecutive blocks of 8192
samples, each extended by 512 samples on both sides so that running filters
see the same neighbourhood as on the whole array; only the central part of
each block is kept. ``data`` may be a ``numpy.memmap`` larger than memory,
and ``out=`` may be one too. Statistics that span a whole block (a channel's
median, the noise level) are computed per block, which follows drifts in the
bandpass and RFI environment.
