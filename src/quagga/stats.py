"""Statistical primitives for dynamic spectra.

All functions take 2-D data of shape ``(nchans, nsamples)``: one row per
channel, so each channel's time series is contiguous. ``axis`` follows NumPy
(``-1`` or ``1`` = along time, one result per channel; ``0`` = across
channels, one result per time sample) and also accepts ``"time"`` and
``"freq"``. Samples that are NaN or flagged in ``mask`` (True = bad) are
ignored where the function supports a mask.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from . import _core
from ._validate import (
    as_dynspec,
    as_mask,
    norm_axis,
    norm_mode,
    norm_threads,
    norm_window,
)

__all__ = [
    "Moments",
    "moments",
    "median",
    "quantile",
    "mad",
    "iqr",
    "running_median",
    "running_mean",
    "correlate1d",
    "masked_correlate1d",
    "gaussian_kernel",
    "gaussian_filter",
    "savgol_coeffs",
    "savgol_filter",
    "decimate",
    "rfft",
    "irfft",
    "next_fast_len",
    "subband_limits",
    "MAD_TO_STD",
    "IQR_TO_STD",
]

#: Factor converting a MAD to the standard deviation of Gaussian data.
MAD_TO_STD = 1.482602218505602
#: Factor converting an IQR to the standard deviation of Gaussian data.
IQR_TO_STD = 1.0 / 1.3489795003921634


class Moments(NamedTuple):
    """Per-lane moments of the valid samples.

    Attributes:
        n: The number of valid samples.
        mean: The mean.
        var: The variance.
        skew: The skewness.
        kurt: The excess kurtosis.
        lag1: The lag-1 autocorrelation.
    """

    n: np.ndarray
    mean: np.ndarray
    var: np.ndarray
    skew: np.ndarray
    kurt: np.ndarray
    lag1: np.ndarray


def moments(
    data,
    axis: int | str = -1,
    *,
    mask=None,
    ddof: float = 0.0,
    nthreads: int | None = None,
) -> Moments:
    """Computes the moments and lag-1 autocorrelation of valid samples.

    Skewness and kurtosis are the biased estimators (``scipy.stats.skew`` /
    ``kurtosis`` with ``bias=True``). lag1 is the mean of (x_i - mu)(x_{i-1} -
    mu) over valid consecutive pairs, divided by the (ddof=0) variance.

    Args:
        data: A (nchans, nsamples) array.
        axis: The axis to reduce: -1, 1 or "time"; 0 or "freq".
        mask: Samples to ignore (True = bad), or None.
        ddof: The delta degrees of freedom of the variance.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        The :class:`Moments`. Lanes with zero variance have NaN skew, kurt and
        lag1; lanes without valid samples are NaN.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    return Moments(
        *_core.moments(
            x, m, norm_axis(axis), float(ddof), norm_threads(nthreads)
        )
    )


def _zero_dm_series(x, m, nthreads) -> np.ndarray:
    """Returns the mean over valid channels of each sample, less their levels.

    Without the channel levels (means over time), a mask over part of the band
    does not shift the series. The series is only defined up to a constant.
    """
    z = moments(x, 0, mask=m, nthreads=nthreads)
    if (z.n == x.shape[0]).all():
        return z.mean  # the levels only add a constant
    level = np.nan_to_num(moments(x, 1, mask=m, nthreads=nthreads).mean)
    valid = np.ones(x.shape, bool) if m is None else ~m
    if x.dtype == np.float32:
        valid &= ~np.isnan(x)
    total = _core.weighted_col_sum(
        valid.view(np.uint8), level, norm_threads(nthreads)
    )
    with np.errstate(invalid="ignore"):
        return z.mean - total / z.n


def quantile(
    data, q, axis: int | str = -1, *, mask=None, nthreads: int | None = None
) -> np.ndarray:
    """Computes quantiles of valid samples with linear interpolation.

    This is NumPy's default method.

    Args:
        data: A (nchans, nsamples) array.
        q: A quantile in [0, 1], or a sequence of them.
        axis: The axis to reduce: -1, 1 or "time"; 0 or "freq".
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A 1-D array for a scalar q, else an array of shape (len(q), nlanes).

    Raises:
        ValueError: If a quantile is outside [0, 1].
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    scalar = np.ndim(q) == 0
    qs = np.atleast_1d(np.asarray(q, dtype=np.float64))
    if np.any((qs < 0) | (qs > 1)) or np.any(np.isnan(qs)):
        raise ValueError("quantiles must be in [0, 1]")
    order = np.argsort(qs, kind="stable")
    out_sorted = _core.quantiles(
        x,
        m,
        norm_axis(axis),
        np.ascontiguousarray(qs[order]),
        norm_threads(nthreads),
    )
    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    return out[0] if scalar else out


def median(
    data, axis: int | str = -1, *, mask=None, nthreads: int | None = None
) -> np.ndarray:
    """Computes the median of valid samples.

    Args:
        data: A (nchans, nsamples) array.
        axis: The axis to reduce: -1, 1 or "time"; 0 or "freq".
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A 1-D array. Even counts average the two middle values.
    """
    return quantile(data, 0.5, axis, mask=mask, nthreads=nthreads)


def mad(
    data,
    axis: int | str = -1,
    *,
    mask=None,
    scale: float | str = 1.0,
    return_median: bool = False,
    nthreads: int | None = None,
):
    """Computes the median absolute deviation, ``median(|x - median(x)|)``.

    Args:
        data: A (nchans, nsamples) array.
        axis: The axis to reduce: -1, 1 or "time"; 0 or "freq".
        mask: Samples to ignore (True = bad), or None.
        scale: A factor to multiply by; "normal" is :data:`MAD_TO_STD`, as in
            ``scipy.stats.median_abs_deviation``.
        return_median: Also return the medians.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A 1-D array, or with return_median the tuple (MAD, median).

    Raises:
        ValueError: If scale is a string other than "normal".
    """
    if isinstance(scale, str):
        if scale != "normal":
            raise ValueError("scale must be a number or 'normal'")
        scale = MAD_TO_STD
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    out, center = _core.mad(
        x, m, norm_axis(axis), float(scale), norm_threads(nthreads)
    )
    return (out, center) if return_median else out


def iqr(
    data,
    axis: int | str = -1,
    *,
    mask=None,
    scale: float | str = 1.0,
    nthreads: int | None = None,
) -> np.ndarray:
    """Computes the interquartile range, q75 - q25.

    Args:
        data: A (nchans, nsamples) array.
        axis: The axis to reduce: -1, 1 or "time"; 0 or "freq".
        mask: Samples to ignore (True = bad), or None.
        scale: A factor to multiply by; "normal" is :data:`IQR_TO_STD`.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A 1-D array.

    Raises:
        ValueError: If scale is a string other than "normal".
    """
    if isinstance(scale, str):
        if scale != "normal":
            raise ValueError("scale must be a number or 'normal'")
        scale = IQR_TO_STD
    q = quantile(data, [0.25, 0.75], axis, mask=mask, nthreads=nthreads)
    return (q[1] - q[0]) * float(scale)


def running_median(
    data,
    window: int,
    axis: int | str = -1,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    mask=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Computes a sliding-window median of valid samples.

    Output ``i`` uses inputs ``i - window//2 ... i - window//2 + window - 1``.
    For odd windows without NaNs this equals ``scipy.ndimage.median_filter``
    along the axis. For even windows (or an even number of valid samples) the
    median is the mean of the two middle values, as ``numpy.median``;
    ``median_filter`` takes the upper one instead. uint8 data uses an O(1)
    histogram algorithm.

    Args:
        data: A (nchans, nsamples) array.
        window: The window length.
        axis: The axis to slide along: -1, 1 or "time"; 0 or "freq".
        mode: How to extend the edges, as in scipy.ndimage: "reflect", "mirror",
            "nearest", "constant" or "wrap".
        cval: The value outside the array for "constant". NaN truncates windows
            at the ends.
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A float32 array of the same shape as data; empty windows give NaN.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    return _core.running_median(
        x,
        m,
        norm_axis(axis),
        norm_window(window),
        norm_mode(mode),
        float(cval),
        norm_threads(nthreads),
    )


def running_mean(
    data,
    window: int,
    axis: int | str = -1,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    mask=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Computes a sliding-window mean of valid, finite samples.

    Windows are placed as in :func:`running_median`.

    Args:
        data: A (nchans, nsamples) array.
        window: The window length.
        axis: The axis to slide along: -1, 1 or "time"; 0 or "freq".
        mode: How to extend the edges; see :func:`running_median`.
        cval: The value outside the array for "constant".
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A float32 array of the same shape as data; empty windows give NaN.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    return _core.running_mean(
        x,
        m,
        norm_axis(axis),
        norm_window(window),
        norm_mode(mode),
        float(cval),
        norm_threads(nthreads),
    )


def correlate1d(
    data,
    weights: Sequence[float] | np.ndarray,
    axis: int | str = -1,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    nthreads: int | None = None,
) -> np.ndarray:
    """Correlates with 1-D weights along an axis.

    As ``scipy.ndimage.correlate1d`` (origin 0). NaNs propagate.

    Args:
        data: A (nchans, nsamples) array.
        weights: The 1-D weights.
        axis: The axis to slide along: -1, 1 or "time"; 0 or "freq".
        mode: How to extend the edges; see :func:`running_median`.
        cval: The value outside the array for "constant".
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A float32 array of the same shape as data.

    Raises:
        ValueError: If weights is empty.
    """
    x = as_dynspec(data)
    w = np.ascontiguousarray(np.asarray(weights, dtype=np.float32).ravel())
    if w.size == 0:
        raise ValueError("weights must not be empty")
    return _core.correlate1d(
        x,
        norm_axis(axis),
        w,
        norm_mode(mode),
        float(cval),
        norm_threads(nthreads),
    )


def masked_correlate1d(
    data,
    weights: Sequence[float] | np.ndarray,
    axis: int | str = -1,
    *,
    mask=None,
    nthreads: int | None = None,
) -> np.ndarray:
    """Correlates over valid samples only, normalised by their weights.

    ``out[i] = sum_k w[k] v x[i - h + k] / sum_k w[k] v`` with ``h =
    len(weights) // 2`` and ``v`` = 1 for valid inputs (inside the array, not
    NaN, not flagged) and 0 otherwise. Flagged samples and the array edges are
    thus excluded rather than padded.

    Args:
        data: A (nchans, nsamples) array.
        weights: The 1-D weights.
        axis: The axis to slide along: -1, 1 or "time"; 0 or "freq".
        mask: Samples to ignore (True = bad), or None.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A float32 array of the same shape as data. Outputs whose own sample is
        invalid, or whose valid weights sum to 0, are NaN.

    Raises:
        ValueError: If weights is empty.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    w = np.ascontiguousarray(np.asarray(weights, dtype=np.float32).ravel())
    if w.size == 0:
        raise ValueError("weights must not be empty")
    return _core.masked_correlate1d(
        x, m, norm_axis(axis), w, norm_threads(nthreads)
    )


def gaussian_kernel(sigma: float, size: int | None = None) -> np.ndarray:
    """Returns unnormalised Gaussian weights, ``exp(-t^2 / (2 sigma^2))``.

    Args:
        sigma: The standard deviation in samples.
        size: The kernel length; None uses ``2 * ceil(4 sigma) + 1``.

    Returns:
        The weights at integer offsets ``t = -(size // 2) ... size // 2``, so
        ``2 * (size // 2) + 1`` of them (as SEEK).

    Raises:
        ValueError: If sigma is not positive.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if size is None:
        size = 2 * int(np.ceil(4 * sigma)) + 1
    half = norm_window(size, name="size") // 2
    t = np.arange(-half, half + 1, dtype=np.float64)
    return np.exp(-(t**2) / (2.0 * sigma**2))


def gaussian_filter(
    data,
    sigma: float | tuple[float, float],
    *,
    size: int | tuple[int | None, int | None] | None = None,
    mask=None,
    restore_masked: bool = True,
    nthreads: int | None = None,
) -> np.ndarray:
    """Smooths with a separable Gaussian that ignores invalid samples.

    Smooths along time, then across channels, with :func:`masked_correlate1d`
    (normalised convolution; edges excluded). This is the background estimate of
    SEEK (Akeret et al. 2017).

    Args:
        data: A (nchans, nsamples) array.
        sigma: The tuple (sigma_freq, sigma_time) in channels and samples, or
            one value for both. A sigma of 0 skips that axis.
        size: The kernel lengths, in the same order; see
            :func:`gaussian_kernel`.
        mask: Samples to ignore (True = bad), or None.
        restore_masked: Give flagged samples their input values, rather than
            NaN.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A float32 array of the same shape as data.

    Raises:
        ValueError: If a sigma is negative.
    """
    x = as_dynspec(data)
    m = as_mask(mask, x.shape)
    sig = (
        (float(sigma), float(sigma))
        if np.ndim(sigma) == 0
        else tuple(map(float, sigma))
    )
    sizes = (size, size) if size is None or np.ndim(size) == 0 else tuple(size)
    nt = norm_threads(nthreads)
    out = x.astype(np.float32, copy=True)
    if m is not None:
        out[m] = np.nan
    for axis in (1, 0):
        if sig[axis] < 0:
            raise ValueError("sigma must be non-negative")
        if sig[axis] == 0:
            continue
        w = gaussian_kernel(sig[axis], sizes[axis]).astype(np.float32)
        out = _core.masked_correlate1d(
            out, None, axis, np.ascontiguousarray(w), nt
        )
    if restore_masked:
        bad = np.isnan(out)
        out[bad] = x[bad]
    return out


def savgol_coeffs(
    window: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
    pos: int | None = None,
) -> np.ndarray:
    """Returns Savitzky-Golay correlation weights.

    As ``scipy.signal.savgol_coeffs(window, polyorder, deriv, delta, pos,
    use="dot")``.

    Args:
        window: The window length.
        polyorder: The order of the polynomial; less than window.
        deriv: The order of the derivative to evaluate.
        delta: The sample spacing, for derivatives.
        pos: The window offset at which the fit is evaluated. The default is
            ``window // 2``, the sample the filter output is placed at. For odd
            windows this is scipy's default; for even windows scipy uses the
            half-sample centre instead.

    Returns:
        A float64 array of window weights.

    Raises:
        ValueError: If window, polyorder, deriv or pos is out of range.
    """
    p = -1 if pos is None else int(pos)
    if pos is not None and not 0 <= p < window:
        raise ValueError(f"pos must be in [0, window); got {pos}")
    return _core.savgol_coeffs(
        norm_window(window), int(polyorder), int(deriv), float(delta), p
    )


def savgol_filter(
    data,
    window: int,
    polyorder: int,
    axis: int | str = -1,
    *,
    deriv: int = 0,
    delta: float = 1.0,
    mode: str = "mirror",
    cval: float = 0.0,
    nthreads: int | None = None,
) -> np.ndarray:
    """Applies a Savitzky-Golay filter.

    Matches ``scipy.signal.savgol_filter`` for odd windows.

    Args:
        data: A (nchans, nsamples) array.
        window: The window length.
        polyorder: The order of the polynomial; less than window.
        axis: The axis to slide along: -1, 1 or "time"; 0 or "freq".
        deriv: The order of the derivative to compute.
        delta: The sample spacing, for derivatives.
        mode: How to extend the edges: "mirror", "nearest", "constant", "wrap",
            or "interp" (scipy's default), which evaluates a polynomial fitted
            to the first and last window samples and needs ``window <=`` the
            lane length.
        cval: The value outside the array for "constant".
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A float32 array of the same shape as data.

    Raises:
        ValueError: If window, polyorder, deriv or mode is invalid.
    """
    w = savgol_coeffs(window, polyorder, deriv, delta)
    if mode != "interp":
        return correlate1d(
            data, w, axis, mode=mode, cval=cval, nthreads=nthreads
        )
    ax = norm_axis(axis)
    out = correlate1d(data, w, ax, mode="nearest", nthreads=nthreads)
    n = out.shape[ax]
    if window > n:
        raise ValueError(
            f"mode='interp' needs window <= {n} (the length along axis {axis})"
        )
    h = window // 2
    nr = window - 1 - h
    if h == 0 and nr == 0:
        return out
    x = as_dynspec(data)
    left = np.array(
        [savgol_coeffs(window, polyorder, deriv, delta, k) for k in range(h)]
    )
    right = np.array(
        [
            savgol_coeffs(window, polyorder, deriv, delta, window - nr + k)
            for k in range(nr)
        ]
    )
    if ax == 0:
        head = x[:window].astype(np.float64)
        tail = x[n - window :].astype(np.float64)
        if h:
            out[:h] = left @ head
        if nr:
            out[n - nr :] = right @ tail
    else:
        head = x[:, :window].astype(np.float64)
        tail = x[:, n - window :].astype(np.float64)
        if h:
            out[:, :h] = head @ left.T
        if nr:
            out[:, n - nr :] = tail @ right.T
    return out


def decimate(
    data,
    factor: int,
    axis: int | str = -1,
    *,
    op: str = "mean",
    remainder: str = "drop",
    nthreads: int | None = None,
) -> np.ndarray:
    """Reduces blocks of consecutive samples or channels by mean or sum.

    Args:
        data: A (nchans, nsamples) array. NaNs propagate.
        factor: The number of samples (or channels) per block.
        axis: The axis to reduce: -1, 1 or "time"; 0 or "freq".
        op: "mean" or "sum".
        remainder: "drop" discards a trailing incomplete block; "partial"
            reduces it over the samples it has.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A float32 array.

    Raises:
        ValueError: If factor, op or remainder is invalid.
    """
    if op not in ("mean", "sum"):
        raise ValueError("op must be 'mean' or 'sum'")
    if remainder not in ("drop", "partial"):
        raise ValueError("remainder must be 'drop' or 'partial'")
    x = as_dynspec(data)
    return _core.decimate(
        x,
        norm_axis(axis),
        norm_window(factor, name="factor"),
        op == "mean",
        remainder == "partial",
        norm_threads(nthreads),
    )


def _fft_input(data) -> np.ndarray:
    x = np.asarray(data)
    if x.ndim != 2:
        raise ValueError(
            f"data must be 2-D (nchans, nsamples); got shape {x.shape}"
        )
    if x.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        x = x.astype(
            np.float64 if np.issubdtype(x.dtype, np.floating) else np.float32
        )
    return np.ascontiguousarray(x)


def rfft(
    data,
    axis: int | str = -1,
    *,
    double: bool = False,
    nthreads: int | None = None,
) -> np.ndarray:
    """Computes the real FFT of every lane.

    As ``numpy.fft.rfft``, with multithreaded pocketfft.

    Args:
        data: A (nchans, nsamples) array.
        axis: -1, 1 or "time" for every channel's time series; 0 or "freq" for
            every spectrum.
        double: Compute in double precision; always so for float64 input.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A complex64 array, or complex128 in double precision.

    Raises:
        ValueError: If data is not 2-D.
    """
    x = _fft_input(data)
    dbl = double or x.dtype == np.float64
    f = _core.rfft64 if dbl else _core.rfft32
    return f(x, norm_axis(axis), norm_threads(nthreads))


def irfft(
    spectrum, n: int, axis: int | str = -1, *, nthreads: int | None = None
) -> np.ndarray:
    """Computes the inverse of :func:`rfft`.

    As ``numpy.fft.irfft(spectrum, n, axis)``.

    Args:
        spectrum: A 2-D complex array. Extra coefficients are ignored and
            missing ones are taken as zero.
        n: The number of real outputs along axis.
        axis: The transformed axis; see :func:`rfft`.
        nthreads: The number of threads; None uses the OpenMP default.

    Returns:
        A float32 array for complex64 input, or float64 for complex128.

    Raises:
        ValueError: If spectrum is not 2-D or n is not positive.
    """
    f = np.asarray(spectrum)
    if f.ndim != 2:
        raise ValueError(f"spectrum must be 2-D; got shape {f.shape}")
    if f.dtype not in (np.complex64, np.complex128):
        f = f.astype(np.complex128)
    ax = norm_axis(axis)
    n = norm_window(n, name="n")
    need = n // 2 + 1
    if f.shape[ax] < need:
        pad = [(0, 0), (0, 0)]
        pad[ax] = (0, need - f.shape[ax])
        f = np.pad(f, pad)
    return _core.irfft(np.ascontiguousarray(f), n, ax, norm_threads(nthreads))


def next_fast_len(n: int) -> int:
    """Returns the smallest ``2^a 3^b 5^c >= n``, a fast FFT length."""
    n = int(n)
    if n <= 1:
        return 1
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            m = p35
            while m < n:
                m *= 2
            best = min(best, m)
            p35 *= 3
        p5 *= 5
    return best


def subband_limits(nchans: int, chans_per_subband: int) -> np.ndarray:
    """Splits channels into subbands of nearly equal size.

    Args:
        nchans: The number of channels.
        chans_per_subband: The approximate number of channels per subband. There
            are ``nchans // chans_per_subband`` subbands, but at least one.

    Returns:
        The edges ``[0, ..., nchans]``, an int64 array. The first
        ``nchans % nsub`` subbands are one channel wider.
    """
    n = norm_window(nchans, name="nchans")
    c = norm_window(chans_per_subband, name="chans_per_subband")
    nsub = max(n // c, 1)
    size, extra = divmod(n, nsub)
    widths = [size + 1] * extra + [size] * (nsub - extra)
    return np.concatenate([[0], np.cumsum(widths)]).astype(np.int64)
