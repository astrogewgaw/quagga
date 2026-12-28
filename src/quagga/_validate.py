"""Argument validation and conversion shared by the Python wrappers.

The C++ bindings never convert silently; this module decides what is
converted (and how) before calling into ``quagga._core``.
"""

from __future__ import annotations

import numpy as np

#: dtypes the kernels are compiled for.
KERNEL_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.float32))

EDGE_MODES = ("reflect", "mirror", "nearest", "constant", "wrap")

_AXIS_NAMES = {
    "freq": 0,
    "frequency": 0,
    "chan": 0,
    "channel": 0,
    "channels": 0,
    "time": 1,
    "sample": 1,
    "samples": 1,
}

_SEED_MASK = 0xFFFFFFFFFFFFFFFF


def as_dynspec(data, *, name: str = "data") -> np.ndarray:
    """Returns a C-contiguous (nchans, nsamples) array in a kernel dtype.

    uint8, uint16 and float32 pass through (copied only if not C-contiguous);
    any other numeric dtype is converted to float32.
    """
    arr = np.asarray(data)
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D (nchans, nsamples); got shape {arr.shape}"
        )
    if arr.dtype not in KERNEL_DTYPES:
        if not (np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_):
            raise TypeError(f"{name} must be numeric; got dtype {arr.dtype}")
        arr = arr.astype(np.float32)
    return np.ascontiguousarray(arr)


def as_float(
    data, *, name: str = "data", allow_double: bool = False
) -> np.ndarray:
    """Returns a C-contiguous 2-D float32 array.

    With allow_double, float64 input stays float64.
    """
    arr = np.asarray(data)
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D (nchans, nsamples); got shape {arr.shape}"
        )
    dt = np.float64 if allow_double and arr.dtype == np.float64 else np.float32
    return np.ascontiguousarray(arr, dtype=dt)


def as_writable_dynspec(data, *, name: str = "data") -> np.ndarray:
    """Returns the caller's array itself, checked for in-place use.

    No conversion or copy is allowed.
    """
    if not isinstance(data, np.ndarray):
        raise TypeError(f"{name} must be a numpy array for in-place operation")
    if data.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D (nchans, nsamples); got shape {data.shape}"
        )
    if data.dtype not in KERNEL_DTYPES:
        raise TypeError(
            "in-place operation needs dtype uint8, uint16 or float32; "
            f"got {data.dtype}"
        )
    if not data.flags.c_contiguous:
        raise ValueError(f"in-place operation needs a C-contiguous {name}")
    if not data.flags.writeable:
        raise ValueError(f"{name} is read-only")
    return data


def as_mask(
    mask, shape: tuple[int, ...], *, name: str = "mask"
) -> np.ndarray | None:
    """Returns None or a C-contiguous bool array of the given shape.

    For a 2-D shape, a mask of shape (nchans,) or (nchans, 1) (per channel) or
    (1, nsamples) (per sample) is broadcast.
    """
    if mask is None:
        return None
    m = np.asarray(mask, dtype=np.bool_)
    shape = tuple(shape)
    if m.shape != shape:
        if len(shape) == 2 and m.ndim == 1 and m.shape[0] == shape[0]:
            m = m[:, None]
        try:
            m = np.broadcast_to(m, shape)
        except ValueError:
            raise ValueError(
                f"{name} shape {np.shape(mask)} does not match "
                f"data shape {shape}"
            ) from None
    return np.ascontiguousarray(m)


def norm_axis(axis) -> int:
    """Maps an axis of (nchans, nsamples) data to 0 or 1.

    0 is across channels and 1 along time. Accepts NumPy-style ints and names
    such as "freq" and "time".
    """
    if isinstance(axis, str):
        try:
            return _AXIS_NAMES[axis.lower()]
        except KeyError:
            raise ValueError(
                f"axis must be 'freq', 'time', 0 or 1; got {axis!r}"
            ) from None
    if axis in (0, -2):
        return 0
    if axis in (1, -1):
        return 1
    raise ValueError(
        f"axis must be 'freq', 'time', 0 or 1 for 2-D data; got {axis!r}"
    )


def norm_threads(nthreads: int | None) -> int:
    """Maps None to 0 (the OpenMP default); else requires a positive int."""
    if nthreads is None:
        return 0
    n = int(nthreads)
    if n < 1:
        raise ValueError(f"nthreads must be >= 1 or None; got {nthreads}")
    return n


def norm_mode(mode: str) -> str:
    """Checks an edge mode."""
    if mode not in EDGE_MODES:
        raise ValueError(f"mode must be one of {EDGE_MODES}; got {mode!r}")
    return mode


def norm_window(window: int, *, name: str = "window") -> int:
    """Checks a window length or another positive count."""
    w = int(window)
    if w != window or w < 1:
        raise ValueError(f"{name} must be a positive integer; got {window}")
    return w


def norm_seed(seed: int) -> int:
    """Checks a random seed and reduces it to 64 bits."""
    s = int(seed)
    if s < 0:
        raise ValueError("seed must be non-negative")
    return s & _SEED_MASK


def norm_side(side: str) -> str:
    """Checks the side on which outliers are flagged."""
    if side not in ("both", "high", "low"):
        raise ValueError(f"side must be 'both', 'high' or 'low'; got {side!r}")
    return side


def out_dtype(x: np.ndarray, dtype) -> np.dtype:
    """Returns the output dtype of a cleaning step.

    This is the input dtype by default, else one of the kernel dtypes.
    """
    if dtype is None:
        return x.dtype
    dt = np.dtype(dtype)
    if dt not in KERNEL_DTYPES:
        raise ValueError(f"dtype must be uint8, uint16 or float32; got {dt}")
    return dt
