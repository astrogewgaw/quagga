"""Argument validation and conversion shared by the Python wrappers.

The C++ bindings never convert silently; this module decides what is
converted (and how) before calling into ``quagga._core``.
"""

from __future__ import annotations

import numpy as np

#: dtypes the kernels are compiled for.
KERNEL_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.float32))

EDGE_MODES = ("reflect", "mirror", "nearest", "constant", "wrap")


def as_dynspec(data, *, name: str = "data") -> np.ndarray:
    """Return a C-contiguous 2-D array in a kernel dtype.

    ``uint8``, ``uint16`` and ``float32`` pass through (copied only if not
    C-contiguous); any other numeric dtype is converted to ``float32``.
    """
    arr = np.asarray(data)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D (nsamples, nchans); got shape {arr.shape}")
    if arr.dtype not in KERNEL_DTYPES:
        if not (np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_):
            raise TypeError(f"{name} must be numeric; got dtype {arr.dtype}")
        arr = arr.astype(np.float32)
    return np.ascontiguousarray(arr)


def as_writable_dynspec(data, *, name: str = "data") -> np.ndarray:
    """Like :func:`as_dynspec` but the result must be the caller's array (for
    in-place routines): no conversion or copy is allowed."""
    if not isinstance(data, np.ndarray):
        raise TypeError(f"{name} must be a numpy array for in-place operation")
    if data.ndim != 2:
        raise ValueError(f"{name} must be 2-D (nsamples, nchans); got shape {data.shape}")
    if data.dtype not in KERNEL_DTYPES:
        raise TypeError(
            f"in-place operation needs dtype uint8, uint16 or float32; got {data.dtype}"
        )
    if not data.flags.c_contiguous:
        raise ValueError(f"in-place operation needs a C-contiguous {name}")
    if not data.flags.writeable:
        raise ValueError(f"{name} is read-only")
    return data


def as_mask(mask, shape: tuple[int, ...], *, name: str = "mask") -> np.ndarray | None:
    """``None`` or a C-contiguous bool array of ``shape`` (True = flagged)."""
    if mask is None:
        return None
    m = np.asarray(mask)
    if m.shape != tuple(shape):
        raise ValueError(f"{name} shape {m.shape} does not match data shape {tuple(shape)}")
    return np.ascontiguousarray(m, dtype=np.bool_)


def norm_axis(axis: int) -> int:
    """Map a numpy-style axis for 2-D data to 0 (time) or 1 (frequency)."""
    if axis in (0, -2):
        return 0
    if axis in (1, -1):
        return 1
    raise ValueError(f"axis must be 0 or 1 for 2-D data; got {axis}")


def norm_threads(nthreads: int | None) -> int:
    """``None`` -> 0 (OpenMP default); otherwise a positive int."""
    if nthreads is None:
        return 0
    n = int(nthreads)
    if n < 1:
        raise ValueError(f"nthreads must be >= 1 or None; got {nthreads}")
    return n


def norm_mode(mode: str) -> str:
    if mode not in EDGE_MODES:
        raise ValueError(f"mode must be one of {EDGE_MODES}; got {mode!r}")
    return mode


def norm_window(window: int, *, name: str = "window") -> int:
    w = int(window)
    if w != window or w < 1:
        raise ValueError(f"{name} must be a positive integer; got {window}")
    return w
