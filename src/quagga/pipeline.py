"""Pipelines: a sequence of flagging and cleaning steps sharing one mask."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._validate import as_mask, norm_window
from .flag import _blocks

__all__ = ["Pipeline", "Step", "step"]

_KINDS = ("flag", "clean", "mask")
_MODULE_KINDS = {
    "quagga.flag": "flag",
    "quagga.clean": "clean",
    "quagga.masks": "mask",
}


@dataclass
class Step:
    """One step of a :class:`Pipeline`.

    The kind says how the result is used:

    ``"flag"``
        ``fn(data, mask=mask, **kwargs)`` returns new flags, which are OR-ed
        into the mask.
    ``"clean"``
        ``fn(data, mask=mask, **kwargs)`` returns the new data.
    ``"mask"``
        ``fn(mask, **kwargs)`` returns the new mask, as
        :func:`quagga.masks.dilate` does.

    mask and nthreads are passed only if fn accepts them.

    Attributes:
        fn: The function to call.
        kind: "flag", "clean" or "mask".
        kwargs: Keyword arguments for fn.
    """

    fn: Callable[..., Any]
    kind: str
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Checks the kind and finds out which shared arguments fn accepts."""
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}; got {self.kind!r}")
        try:
            params = inspect.signature(self.fn).parameters
        except (TypeError, ValueError):
            params = {}
        var_kw = any(p.kind is p.VAR_KEYWORD for p in params.values())
        self._takes = {
            name: var_kw or name in params
            for name in ("mask", "nthreads", "seed")
        }

    @property
    def name(self) -> str:
        """The name of the function."""
        return getattr(self.fn, "__qualname__", repr(self.fn))

    def __call__(self, data, mask, nthreads, seed_offset: int = 0):
        """Runs the step on data and mask; returns the new (data, mask)."""
        kw = dict(self.kwargs)
        if self._takes["nthreads"] and nthreads is not None:
            kw.setdefault("nthreads", nthreads)
        if (
            self._takes["seed"]
            and seed_offset
            and kw.get("method", "noise") == "noise"
        ):
            kw["seed"] = (
                int(kw.get("seed", 0)) * 0x9E3779B97F4A7C15 + seed_offset
            ) % 2**63
        if self.kind == "mask":
            return data, np.asarray(self.fn(mask, **kw), dtype=bool)
        if self._takes["mask"]:
            kw["mask"] = mask
        out = self.fn(data, **kw)
        if self.kind == "flag":
            np.logical_or(
                mask, np.asarray(out, dtype=bool), out=mask
            )  # mask is ours
            return data, mask
        return out, mask


def step(fn: Callable[..., Any], kind: str | None = None, **kwargs) -> Step:
    """Makes a :class:`Step`.

    Args:
        fn: The function to call.
        kind: "flag", "clean" or "mask". The default comes from the module of
            fn: quagga.flag, quagga.clean or quagga.masks. Other callables need
            it.
        **kwargs: Keyword arguments for fn.

    Returns:
        The step.

    Raises:
        ValueError: If kind is invalid, or missing and cannot be inferred.
    """
    if kind is None:
        kind = _MODULE_KINDS.get(getattr(fn, "__module__", ""))
        if kind is None:
            raise ValueError(
                f"cannot infer the kind of {fn!r}; "
                "pass kind='flag', 'clean' or 'mask'"
            )
    return Step(fn, kind, kwargs)


def _as_step(s) -> Step:
    if isinstance(s, Step):
        return s
    if callable(s):
        return step(s)
    if (
        isinstance(s, tuple)
        and len(s) == 2
        and callable(s[0])
        and isinstance(s[1], dict)
    ):
        return step(s[0], **s[1])
    raise TypeError(
        f"a step must be a Step, a callable or (callable, kwargs); got {s!r}"
    )


class Pipeline:
    """An ordered list of steps that share one mask.

    Steps are :class:`Step` objects, functions from :mod:`quagga.flag`,
    :mod:`quagga.clean` or :mod:`quagga.masks`, or (function, kwargs) pairs::

        pipe = quagga.Pipeline([
            quagga.flag.patches,
            (quagga.flag.channels, {"stat": ("std", "kurtosis")}),
            quagga.clean.zero_dm,
            (quagga.flag.sumthreshold, {"sigma": 6}),
            (quagga.masks.dilate, {"size": (1, 3)}),
            (quagga.clean.fill, {"method": "noise"}),
        ])
        cleaned, mask = pipe(data)

    Attributes:
        steps: The list of :class:`Step` objects.
    """

    def __init__(self, steps: Iterable) -> None:
        """Makes a pipeline from an iterable of steps."""
        self.steps = [_as_step(s) for s in steps]

    def __repr__(self) -> str:
        """Lists the kind and name of every step."""
        inner = ", ".join(f"{s.kind}:{s.name}" for s in self.steps)
        return f"Pipeline([{inner}])"

    def _run(self, data, mask, nthreads, seed_offset):
        for s in self.steps:
            data, mask = s(data, mask, nthreads, seed_offset)
        return data, mask

    def __call__(
        self,
        data,
        mask=None,
        *,
        block: int | None = None,
        overlap: int = 0,
        out: np.ndarray | None = None,
        nthreads: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Runs every step on the whole array, or block by block.

        With block, the steps run on consecutive blocks of samples, for example
        of a ``numpy.memmap`` larger than memory. Each block is extended by
        overlap samples on both sides, so that running filters see the same
        neighbourhood as on the whole array; only the central part is kept.
        Steps whose statistics span the whole observation, such as a channel's
        median, are computed per block. This is usually what is wanted for long
        data, since bandpass and RFI drift. Noise fills use a different random
        stream in each block.

        Args:
            data: A (nchans, nsamples) array.
            mask: Samples that are flagged already (True = bad), or None.
            block: The number of samples per block; None runs on the whole
                array. A remainder shorter than half a block joins the last one.
            overlap: The number of extra samples on both sides of each block.
            out: An array of the data's shape that receives the cleaned data
                (blocked runs only); by default a new one is made. Its dtype
                must be able to hold the result, and it may be the data itself
                only without overlap.
            nthreads: The number of threads; None uses the OpenMP default.

        Returns:
            The tuple (cleaned data, mask).

        Raises:
            ValueError: If the data is not 2-D, or mask, block, overlap or out
                is invalid.
        """
        arr = data if isinstance(data, np.ndarray) else np.asarray(data)
        if arr.ndim != 2:
            raise ValueError(
                f"data must be 2-D (nchans, nsamples); got shape {arr.shape}"
            )
        nf, nt = arr.shape
        m = as_mask(mask, arr.shape)
        if block is None:
            if out is not None:
                raise ValueError("out needs block")
            m = np.zeros(arr.shape, bool) if m is None else m.copy()
            return self._run(np.asarray(arr), m, nthreads, 0)
        b = norm_window(block, name="block")
        ov = int(overlap)
        if ov < 0:
            raise ValueError("overlap must be >= 0")
        if out is not None:
            if out.shape != arr.shape:
                raise ValueError(
                    f"out has shape {out.shape}; data has {arr.shape}"
                )
            if ov and np.may_share_memory(out, arr):
                raise ValueError("out must not be the data if overlap > 0")
        mask_out = np.zeros(arr.shape, bool)
        edges = _blocks(nt, b).tolist() if nt else [0]
        for k, (s0, s1) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            lo, hi = max(0, s0 - ov), min(nt, s1 + ov)
            blk = np.ascontiguousarray(arr[:, lo:hi])
            mb = np.zeros(blk.shape, bool) if m is None else m[:, lo:hi].copy()
            y, mb = self._run(blk, mb, nthreads, k + 1)
            y = np.asarray(y)
            if out is None:
                out = np.empty((nf, nt), dtype=y.dtype)
            elif not np.can_cast(y.dtype, out.dtype):
                raise ValueError(
                    f"out has dtype {out.dtype}, which cannot hold {y.dtype}"
                )
            out[:, s0:s1] = y[:, s0 - lo : s1 - lo]
            mask_out[:, s0:s1] = mb[:, s0 - lo : s1 - lo]
        if out is None:
            out = np.empty((nf, 0), dtype=arr.dtype)
        return out, mask_out
