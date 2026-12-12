"""Shared internal numerical and IR-ingestion helpers (zero eager third-party imports)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .ir.core import Circuit

_BYTE_COUNTS = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def _count_bytes(words: np.ndarray) -> np.ndarray:
    """Count set bits per unsigned word on NumPy 1.x, including strided arrays."""
    if words.dtype.itemsize == 1:
        return _BYTE_COUNTS[words]
    data = np.ascontiguousarray(words).view(np.uint8)
    return _BYTE_COUNTS[data.reshape(*words.shape, words.dtype.itemsize)].sum(
        axis=-1, dtype=np.uint8
    )


_popcount_uint = getattr(np, "bitwise_count", _count_bytes)


def _as_real_float64(x: Any, fn_name: str) -> np.ndarray:
    """Convert real numeric input to float64, rejecting boolean and complex values."""
    raw = np.asarray(x)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"{fn_name} requires real numeric input; got dtype {raw.dtype}.")
    if np.iscomplexobj(raw):
        raise ValueError(f"{fn_name} requires real-valued input; got complex dtype {raw.dtype}.")
    return np.asarray(raw, dtype=np.float64)


def logsumexp(
    a: np.ndarray,
    axis: int | tuple[int, ...] | None = -1,
    keepdims: bool = False,
) -> np.ndarray:
    """Numerically stable log-sum-exp in float64 (handles ±inf slices and empty arrays)."""
    if isinstance(axis, (bool, np.bool_)) or (
        isinstance(axis, tuple) and any(isinstance(ax, (bool, np.bool_)) for ax in axis)
    ):
        raise ValueError(
            f"logsumexp axis must be an integer, tuple of integers, or None; got {axis!r}."
        )
    arr = _as_real_float64(a, "logsumexp")
    if arr.size == 0:
        raise ValueError("logsumexp requires a non-empty array.")
    m = np.max(arr, axis=axis, keepdims=True)
    # Replace non-finite max values with 0 before subtracting to avoid (±inf) - (±inf) = NaN
    finite_m = np.isfinite(m)
    safe_m = np.where(finite_m, m, 0.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        exp_shifted = np.exp(arr - safe_m)
        summed = np.sum(exp_shifted, axis=axis, keepdims=True)
        res = np.where(finite_m, safe_m + np.log(summed), m)
    return res if keepdims else np.squeeze(res, axis=axis)


def softplus(x: np.ndarray) -> np.ndarray:
    """Overflow- and underflow-safe softplus log(1 + exp(x)) with exact 0.0 at -inf."""
    arr = _as_real_float64(x, "softplus")
    with np.errstate(over="ignore", under="ignore"):
        pos = arr > 0.0
        out = np.where(
            pos,
            arr + np.log1p(np.exp(-np.where(pos, arr, 0.0))),
            np.log1p(np.exp(np.where(pos, 0.0, arr))),
        )
    return np.where(arr == -np.inf, 0.0, out)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow- and underflow-safe logistic sigmoid 1 / (1 + exp(-x)) with exact 0.0 at -inf."""
    arr = _as_real_float64(x, "sigmoid")
    with np.errstate(over="ignore", under="ignore"):
        pos = arr >= 0.0
        exp_neg = np.exp(-np.where(pos, arr, 0.0))
        exp_pos = np.exp(np.where(pos, 0.0, arr))
        out = np.where(pos, 1.0 / (1.0 + exp_neg), exp_pos / (1.0 + exp_pos))
    return np.where(arr == -np.inf, 0.0, np.where(arr == np.inf, 1.0, out))


def as_ir_circuit(program: Any) -> Circuit:
    """Convert an OpenQML Circuit or supported external framework circuit into OpenQML IR."""
    if isinstance(program, Circuit):
        return program
    from .interop.conversion import convert

    return convert(program, target="ir").value
