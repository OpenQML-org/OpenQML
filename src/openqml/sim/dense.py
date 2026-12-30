"""Dense simulation with NumPy, PyTorch and JAX."""

from __future__ import annotations

import math
import os
import sys
import threading
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np

from ..compute.kernel import (
    KernelOps,
    _array_backend,
    _broadcast_shape,
    _torch_checkpointing,
    _torch_compiling,
    _torch_transforming,
    compute_operation,
    get_compute_kernel,
    memory_budget,
)
from ..errors import (
    BackendError,
    MissingDependencyError,
    ResourceError,
    ValidationError,
    _as_tuple,
    _require_mapping,
)
from ..ir.core import Circuit, _require_circuit, integer
from ..ir.observables import PauliString, SparseHamiltonian, SparsePauliString, _masks
from ..ir.parameters import _checked

try:
    from . import _cpu_kernels
except ImportError:
    _cpu_kernels = None

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1, -1]).astype(complex)
_FIXED = {
    "id": _I,
    "x": _X,
    "y": _Y,
    "z": _Z,
    "h": np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    "s": np.diag([1, 1j]),
    "sdg": np.diag([1, -1j]),
    "t": np.diag([1, np.exp(1j * np.pi / 4)]),
    "tdg": np.diag([1, np.exp(-1j * np.pi / 4)]),
    "sx": np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2,
    "swap": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]),
}
for _name, _matrix in (("cx", _X), ("cy", _Y), ("cz", _Z)):
    _controlled = np.eye(4, dtype=complex)
    _controlled[2:, 2:] = _matrix
    _FIXED[_name] = _controlled
_FIXED["ccx"] = np.eye(8, dtype=complex)
_FIXED["ccx"][6:, 6:] = _X
_FIXED["sxdg"] = _FIXED["sx"].conj().T
_FIXED["ch"] = np.eye(4, dtype=complex)
_FIXED["ch"][2:, 2:] = _FIXED["h"]
_FIXED["cswap"] = np.eye(8, dtype=complex)
_FIXED["cswap"][4:, 4:] = _FIXED["swap"]
_FIXED["iswap"] = np.array(
    [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex
)
for _k, _v in list(_FIXED.items()):
    _arr = np.ascontiguousarray(_v, dtype=np.complex128)
    _arr.flags.writeable = False
    _FIXED[_k] = _arr
_FIXED_INV = {}
for _k, _v in _FIXED.items():
    _inv = np.ascontiguousarray(_v.conj().T, dtype=np.complex128)
    _inv.flags.writeable = False
    _FIXED_INV[_k] = _inv
_FIXED_DIAG = {
    _k: np.ascontiguousarray(np.diag(_FIXED[_k]), dtype=np.complex128)
    for _k in ("z", "s", "sdg", "t", "tdg", "cz")
}
for _v in _FIXED_DIAG.values():
    _v.flags.writeable = False
_SMALL_EYES = {
    2: np.eye(2, dtype=np.complex128),
    4: np.eye(4, dtype=np.complex128),
}
for _v in _SMALL_EYES.values():
    _v.flags.writeable = False
_SEPARATED_2Q_SELECTORS = tuple(
    (..., slice(None), first, slice(None), second, slice(None))
    for first in range(2)
    for second in range(2)
)
_FIXED_VALUES = {
    name: (
        tuple(tuple(float(value.real) for value in row) for row in matrix),
        tuple(tuple(float(value.imag) for value in row) for row in matrix),
    )
    for name, matrix in _FIXED.items()
}
_PAULI_PRODUCTS = {
    name: np.kron(value, value) for name, value in (("rxx", _X), ("ryy", _Y), ("rzz", _Z))
}
_PAULI_VALUES = {
    name: (
        tuple(tuple(float(value.real) for value in row) for row in matrix),
        tuple(tuple(float(value.imag) for value in row) for row in matrix),
    )
    for name, matrix in _PAULI_PRODUCTS.items()
}
_IDENTITY4 = tuple(tuple(float(value) for value in row) for row in np.eye(4))


class _TensorOps(KernelOps):
    """Keep framework tensors on their device and inside their differentiation graph."""

    def __init__(self, backend="numpy", like=None, *, binding_values=()):
        self._kernel = get_compute_kernel()
        self.backend, self.device = backend, None
        try:
            if backend == "numpy":
                self.xp, self.dtype, self.real_dtype = np, np.complex128, np.float64
            elif backend == "torch":
                import torch

                self.xp = torch
                if like is None:
                    dtype = None
                    for value in binding_values:
                        if isinstance(value, torch.Tensor):
                            if like is None:
                                like = value
                            elif value.device != like.device:
                                raise ValidationError(
                                    "PyTorch circuit bindings must share a device."
                                )
                            if value.dtype.is_floating_point:
                                dtype = (
                                    value.dtype
                                    if dtype is None
                                    else torch.promote_types(dtype, value.dtype)
                                )
                    self.real_dtype = torch.get_default_dtype() if dtype is None else dtype
                else:
                    self.real_dtype = like.dtype
                if self.real_dtype == torch.complex64:
                    self.real_dtype = torch.float32
                elif self.real_dtype == torch.complex128:
                    self.real_dtype = torch.float64
                if self.real_dtype in {torch.float16, torch.bfloat16}:
                    self.real_dtype = torch.float32
                if self.real_dtype not in {torch.float32, torch.float64}:
                    raise ValidationError("PyTorch simulation requires float32 or float64 angles.")
                self.dtype = (
                    torch.complex128 if self.real_dtype == torch.float64 else torch.complex64
                )
                self.device = like.device if like is not None else torch.device("cpu")
            elif backend == "jax":
                import jax.numpy as jnp

                self.xp = jnp
                if like is None:
                    promoted_dtype = None
                    for v in binding_values:
                        if _array_backend(v) == "jax" or hasattr(v, "dtype"):
                            if like is None and _array_backend(v) == "jax":
                                like = v
                            vd = jnp.asarray(v).dtype
                            if jnp.issubdtype(vd, jnp.floating):
                                promoted_dtype = (
                                    vd
                                    if promoted_dtype is None
                                    else jnp.result_type(promoted_dtype, vd)
                                )
                    if like is None:
                        like = next((v for v in binding_values if hasattr(v, "dtype")), None)
                    if promoted_dtype is not None:
                        self.real_dtype = promoted_dtype
                    else:
                        self.real_dtype = jnp.asarray(0.0 if like is None else like).dtype
                        if jnp.issubdtype(self.real_dtype, jnp.integer):
                            self.real_dtype = jnp.asarray(0.0).dtype
                else:
                    self.real_dtype = jnp.asarray(like).dtype
                if self.real_dtype == jnp.dtype("complex64"):
                    self.real_dtype = jnp.dtype("float32")
                elif self.real_dtype == jnp.dtype("complex128"):
                    self.real_dtype = jnp.dtype("float64")
                if self.real_dtype in {jnp.dtype("float16"), jnp.dtype("bfloat16")}:
                    self.real_dtype = jnp.dtype("float32")
                if self.real_dtype not in {jnp.dtype("float32"), jnp.dtype("float64")}:
                    raise ValidationError("JAX simulation requires float32 or float64 angles.")
                self.dtype = jnp.complex128 if self.real_dtype == jnp.float64 else jnp.complex64
            else:
                raise ValidationError(f"Unknown tensor backend: {backend!r}.")
        except ImportError as exc:
            raise MissingDependencyError(
                f'Cannot load {backend}. Run: python -m pip install "openqml[{backend}]".'
            ) from exc
        self.like = like

    def array(self, value, *, real_value=False):
        dtype = self.real_dtype if real_value else self.dtype
        return self.kernel.asarray(
            value, xp=self.xp, backend=self.backend, dtype=dtype, like=self.like, device=self.device
        )

    def stack(self, values, axis=0):
        arrays = tuple(self.array(value) for value in values)
        arrays = (
            self.xp.broadcast_tensors(*arrays)
            if self.backend == "torch"
            else self.xp.broadcast_arrays(*arrays)
        )
        return (
            self.xp.stack(tuple(arrays), dim=axis)
            if self.backend == "torch"
            else self.xp.stack(tuple(arrays), axis=axis)
        )

    def matrix(self, rows):
        return self.stack([self.stack(row, axis=-1) for row in rows], axis=-2)

    def transpose(self, value, axes):
        return value.permute(tuple(axes)) if self.backend == "torch" else value.transpose(axes)

    def conj(self, value):
        return self.xp.conj(value)

    def real(self, value):
        return self.xp.real(value)

    def parameter_shape(self, value):
        if self.backend == "torch" and isinstance(value, self.xp.Tensor):
            return tuple(value.shape)
        return tuple(getattr(value, "shape", ()))

    def native_bindings(self, bindings):
        if self.backend == "numpy":
            return bindings
        low_precision = (self.xp.float16, self.xp.bfloat16)
        converted = {}
        for name, value in bindings.items():
            if self.backend == "torch":
                if isinstance(value, (np.ndarray, np.generic)):
                    converted[name] = self.array(_checked(value), real_value=True)
                elif isinstance(value, self.xp.Tensor) and value.dtype in low_precision:
                    converted[name] = self.array(value, real_value=True)
            elif getattr(value, "dtype", None) in low_precision:
                converted[name] = self.array(value, real_value=True)
        return {**bindings, **converted} if converted else bindings


@lru_cache(maxsize=512)
def _cached_numpy_rotation(name: str, angle: float) -> np.ndarray:
    half = 0.5 * angle
    if name == "rx":
        c, s = math.cos(half), math.sin(half)
        out = np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
    elif name == "ry":
        c, s = math.cos(half), math.sin(half)
        out = np.array([[c, -s], [s, c]], dtype=np.complex128)
    elif name == "rz":
        c, s = math.cos(half), math.sin(half)
        out = np.array([[complex(c, -s), 0.0], [0.0, complex(c, s)]], dtype=np.complex128)
    elif name == "p":
        out = np.array(
            [[1.0, 0.0], [0.0, complex(math.cos(angle), math.sin(angle))]], dtype=np.complex128
        )
    elif name == "cp":
        out = np.eye(4, dtype=np.complex128)
        out[3, 3] = complex(math.cos(angle), math.sin(angle))
    elif name == "crx":
        c, s = math.cos(half), math.sin(half)
        out = np.eye(4, dtype=np.complex128)
        out[2, 2] = c
        out[2, 3] = -1j * s
        out[3, 2] = -1j * s
        out[3, 3] = c
    elif name == "cry":
        c, s = math.cos(half), math.sin(half)
        out = np.eye(4, dtype=np.complex128)
        out[2, 2] = c
        out[2, 3] = -s
        out[3, 2] = s
        out[3, 3] = c
    elif name == "crz":
        c, s = math.cos(half), math.sin(half)
        out = np.eye(4, dtype=np.complex128)
        out[2, 2] = complex(c, -s)
        out[3, 3] = complex(c, s)
    elif name == "rxx":
        c, s = math.cos(half), math.sin(half)
        ms = -1j * s
        out = np.zeros((4, 4), dtype=np.complex128)
        out[0, 0] = out[1, 1] = out[2, 2] = out[3, 3] = c
        out[0, 3] = out[1, 2] = out[2, 1] = out[3, 0] = ms
    elif name == "ryy":
        c, s = math.cos(half), math.sin(half)
        ps, ms = 1j * s, -1j * s
        out = np.zeros((4, 4), dtype=np.complex128)
        out[0, 0] = out[1, 1] = out[2, 2] = out[3, 3] = c
        out[0, 3] = out[3, 0] = ps
        out[1, 2] = out[2, 1] = ms
    elif name == "rzz":
        c, s = math.cos(half), math.sin(half)
        em, ep = complex(c, -s), complex(c, s)
        out = np.zeros((4, 4), dtype=np.complex128)
        out[0, 0] = out[3, 3] = em
        out[1, 1] = out[2, 2] = ep
    else:
        raise ValidationError(f"No matrix for gate {name!r}.")
    out.flags.writeable = False
    return out


def _numpy_gate_matrix(name, params, matrix=None):
    if name == "unitary":
        if isinstance(matrix, np.ndarray) and matrix.dtype == np.complex128:
            return matrix
        return np.asarray(matrix, dtype=np.complex128)
    fixed = _FIXED.get(name)
    if fixed is not None:
        return fixed
    if name == "u":
        theta = np.asarray(params[0], dtype=np.float64)
        phi = np.asarray(params[1], dtype=np.float64)
        lam = np.asarray(params[2], dtype=np.float64)
        if theta.ndim == 0 and phi.ndim == 0 and lam.ndim == 0:
            th, ph, la = float(theta), float(phi), float(lam)
            c, s = math.cos(0.5 * th), math.sin(0.5 * th)
            ep = complex(math.cos(ph), math.sin(ph))
            el = complex(math.cos(la), math.sin(la))
            return np.array([[c, -el * s], [ep * s, (ep * el) * c]], dtype=np.complex128)
        theta, phi, lam = np.broadcast_arrays(theta, phi, lam)
        half = 0.5 * theta
        c, s = np.cos(half), np.sin(half)
        ep = np.exp(1j * phi)
        el = np.exp(1j * lam)
        out = np.empty(theta.shape + (2, 2), dtype=np.complex128)
        out[..., 0, 0] = c
        out[..., 0, 1] = -el * s
        out[..., 1, 0] = ep * s
        out[..., 1, 1] = (ep * el) * c
        return out
    angle = params[0]
    if isinstance(angle, (int, float, np.floating, np.integer)):
        return _cached_numpy_rotation(name, float(angle))
    arr = np.asarray(angle, dtype=np.float64)
    if arr.ndim == 0:
        return _cached_numpy_rotation(name, float(arr))
    batch = arr.shape
    if name == "rx":
        half = 0.5 * arr
        c, ms = np.cos(half), -1j * np.sin(half)
        out = np.empty(batch + (2, 2), dtype=np.complex128)
        out[..., 0, 0] = c
        out[..., 0, 1] = ms
        out[..., 1, 0] = ms
        out[..., 1, 1] = c
        return out
    if name == "ry":
        half = 0.5 * arr
        c, s = np.cos(half), np.sin(half)
        out = np.empty(batch + (2, 2), dtype=np.complex128)
        out[..., 0, 0] = c
        out[..., 0, 1] = -s
        out[..., 1, 0] = s
        out[..., 1, 1] = c
        return out
    if name == "rz":
        ep = np.exp(0.5j * arr)
        out = np.zeros(batch + (2, 2), dtype=np.complex128)
        out[..., 0, 0] = ep.conj()
        out[..., 1, 1] = ep
        return out
    if name == "p":
        out = np.zeros(batch + (2, 2), dtype=np.complex128)
        out[..., 0, 0] = 1.0
        out[..., 1, 1] = np.exp(1j * arr)
        return out
    if name == "cp":
        out = np.zeros(batch + (4, 4), dtype=np.complex128)
        out[..., 0, 0] = 1.0
        out[..., 1, 1] = 1.0
        out[..., 2, 2] = 1.0
        out[..., 3, 3] = np.exp(1j * arr)
        return out
    if name == "crx":
        half = 0.5 * arr
        c, ms = np.cos(half), -1j * np.sin(half)
        out = np.zeros(batch + (4, 4), dtype=np.complex128)
        out[..., 0, 0] = 1.0
        out[..., 1, 1] = 1.0
        out[..., 2, 2] = c
        out[..., 2, 3] = ms
        out[..., 3, 2] = ms
        out[..., 3, 3] = c
        return out
    if name == "cry":
        half = 0.5 * arr
        c, s = np.cos(half), np.sin(half)
        out = np.zeros(batch + (4, 4), dtype=np.complex128)
        out[..., 0, 0] = 1.0
        out[..., 1, 1] = 1.0
        out[..., 2, 2] = c
        out[..., 2, 3] = -s
        out[..., 3, 2] = s
        out[..., 3, 3] = c
        return out
    if name == "crz":
        ep = np.exp(0.5j * arr)
        out = np.zeros(batch + (4, 4), dtype=np.complex128)
        out[..., 0, 0] = 1.0
        out[..., 1, 1] = 1.0
        out[..., 2, 2] = ep.conj()
        out[..., 3, 3] = ep
        return out
    if name == "rxx":
        half = 0.5 * arr
        c, ms = np.cos(half), -1j * np.sin(half)
        out = np.zeros(batch + (4, 4), dtype=np.complex128)
        out[..., 0, 0] = out[..., 1, 1] = out[..., 2, 2] = out[..., 3, 3] = c
        out[..., 0, 3] = out[..., 1, 2] = out[..., 2, 1] = out[..., 3, 0] = ms
        return out
    if name == "ryy":
        half = 0.5 * arr
        c, s = np.cos(half), np.sin(half)
        ps, ms = 1j * s, -1j * s
        out = np.zeros(batch + (4, 4), dtype=np.complex128)
        out[..., 0, 0] = out[..., 1, 1] = out[..., 2, 2] = out[..., 3, 3] = c
        out[..., 0, 3] = out[..., 3, 0] = ps
        out[..., 1, 2] = out[..., 2, 1] = ms
        return out
    if name == "rzz":
        ep = np.exp(0.5j * arr)
        em = ep.conj()
        out = np.zeros(batch + (4, 4), dtype=np.complex128)
        out[..., 0, 0] = out[..., 3, 3] = em
        out[..., 1, 1] = out[..., 2, 2] = ep
        return out
    raise ValidationError(f"No matrix for gate {name!r}.")


def _gate_matrix(name, params, ops, matrix=None):
    if ops.backend == "numpy":
        return _numpy_gate_matrix(name, params, matrix)
    if name == "unitary":
        return ops.array(matrix)
    if name in _FIXED_VALUES:
        # Tensor factories from immutable scalars stay inside function transforms.
        # A global NumPy -> Tensor alias gives Dynamo an invalid GradWrapper guard.
        if ops.backend == "torch":
            real, imaginary = _FIXED_VALUES[name]
            return ops.array(real) + 1j * ops.array(imaginary)
        return ops.array(_FIXED[name])
    angle = ops.array(params[0], real_value=True)
    c, s = ops.xp.cos(angle / 2), ops.xp.sin(angle / 2)
    # Older native compiler transforms can differentiate a complex multiplier
    # only when it is a tensor, rather than a captured Python complex scalar.
    unit = ops.array(1j) if ops.backend == "torch" else 1j
    if name == "rx":
        return ops.matrix([[c, -unit * s], [-unit * s, c]])
    if name == "ry":
        return ops.matrix([[c, -s], [s, c]])
    if name == "rz":
        return ops.matrix(
            [[ops.xp.exp(-0.5 * unit * angle), 0], [0, ops.xp.exp(0.5 * unit * angle)]]
        )
    if name == "p":
        return ops.matrix([[1, 0], [0, ops.xp.exp(unit * angle)]])
    if name == "u":
        phi, lam = (ops.array(p, real_value=True) for p in params[1:])
        return ops.matrix(
            [
                [c, -ops.xp.exp(unit * lam) * s],
                [ops.xp.exp(unit * phi) * s, ops.xp.exp(unit * (phi + lam)) * c],
            ]
        )
    if name == "cp":
        return ops.matrix(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, ops.xp.exp(unit * angle)]]
        )
    if name in {"crx", "cry", "crz"}:
        local = _gate_matrix(name[1:], params, ops)
        return ops.matrix(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, local[..., 0, 0], local[..., 0, 1]],
                [0, 0, local[..., 1, 0], local[..., 1, 1]],
            ]
        )
    if name in {"rxx", "ryy", "rzz"}:
        if ops.backend == "torch":
            real, imaginary = _PAULI_VALUES[name]
            pauli = ops.array(real) + 1j * ops.array(imaginary)
        else:
            pauli = ops.array(_PAULI_PRODUCTS[name])
        return c[..., None, None] * ops.array(_IDENTITY4) - unit * s[..., None, None] * pauli
    raise ValidationError(f"No matrix for gate {name!r}.")


def _apply_numpy(state, matrix, qubits, num_qubits, *, out=None):
    """Use strided tensor views for one/two wires; tile larger local operators.

    Adjacent wires use batched GEMM views. Separated pairs use basic strided
    slices and one reusable quarter-state product buffer, skipping scalar zero
    coefficients. Larger local operators retain approximately one MiB tiles.
    No one/two-wire input permutation or index table is materialized.
    """
    kernel = get_compute_kernel()
    n_q = len(qubits)
    if (
        _cpu_kernels is not None
        and n_q in (1, 2)
        and state.shape[-1] >= 256
        and state.size
        and (matrix.ndim == 2 or matrix.shape[:-2] == state.shape[:-1])
        and state.dtype == matrix.dtype == np.dtype("complex128")
        and state.flags.c_contiguous
        and matrix.flags.c_contiguous
    ):
        kernel._workspace((state, matrix), state.shape)
        if (
            out is not None
            and out.shape == state.shape
            and out.dtype == state.dtype
            and out.flags.c_contiguous
            and out.flags.writeable
            and not np.shares_memory(out, state)
            and not np.shares_memory(out, matrix)
        ):
            result = out
        else:
            result = np.empty_like(state)
        masks = tuple(1 << (num_qubits - 1 - wire) for wire in qubits)
        _cpu_kernels.apply(state, matrix, result, masks[0], masks[1] if n_q == 2 else 0, True)
        return result
    if (
        _cpu_kernels is not None
        and hasattr(_cpu_kernels, "apply_three_qubit_batch")
        and n_q == 3
        and state.shape[-1] >= 512
        and state.size
        and (matrix.ndim == 2 or matrix.shape[:-2] == state.shape[:-1])
        and state.dtype == matrix.dtype == np.dtype("complex128")
        and state.flags.c_contiguous
        and matrix.flags.c_contiguous
    ):
        kernel._workspace((state, matrix), state.shape)
        if (
            out is not None
            and out.shape == state.shape
            and out.dtype == state.dtype
            and out.flags.c_contiguous
            and out.flags.writeable
            and not np.shares_memory(out, state)
            and not np.shares_memory(out, matrix)
        ):
            result = out
        else:
            result = np.empty_like(state)
        masks = tuple(1 << (num_qubits - 1 - wire) for wire in qubits)
        _cpu_kernels.apply_three_qubit_batch(
            state, matrix, result, masks[0], masks[1], masks[2], True
        )
        return result
    if (
        _cpu_kernels is not None
        and hasattr(_cpu_kernels, "apply_four_qubit_batch")
        and n_q == 4
        and state.shape[-1] >= 1024
        and state.size
        and (matrix.ndim == 2 or matrix.shape[:-2] == state.shape[:-1])
        and state.dtype == matrix.dtype == np.dtype("complex128")
        and state.flags.c_contiguous
        and matrix.flags.c_contiguous
    ):
        kernel._workspace((state, matrix), state.shape)
        if (
            out is not None
            and out.shape == state.shape
            and out.dtype == state.dtype
            and out.flags.c_contiguous
            and out.flags.writeable
            and not np.shares_memory(out, state)
            and not np.shares_memory(out, matrix)
        ):
            np.copyto(out, state)
            result = out
        else:
            result = state.copy()
        _cpu_kernels.apply_four_qubit_batch(
            result, matrix, qubits[0], qubits[1], qubits[2], qubits[3], True
        )
        return result
    if n_q in (1, 2, 3, 4):
        batch_shape = state.shape[:-1]
        dtype = state.dtype if state.dtype == matrix.dtype else np.result_type(state, matrix)
        if kernel.policy.max_memory_mb is not None:
            kernel._workspace((state, matrix), state.shape)
        if (
            out is not None
            and out.shape == state.shape
            and out.dtype == dtype
            and out.flags.c_contiguous
            and out.flags.writeable
            and not np.shares_memory(out, state)
            and not np.shares_memory(out, matrix)
        ):
            result = out
        else:
            result = np.empty(state.shape, dtype=dtype)
        if n_q > 1 and any(qubits[i] > qubits[i + 1] for i in range(n_q - 1)):
            sorted_qubits = tuple(sorted(qubits))
            order = tuple(qubits.index(w) for w in sorted_qubits)
            rank = matrix.ndim - 2
            perm = (
                tuple(range(rank))
                + tuple(rank + p for p in order)
                + tuple(rank + n_q + p for p in order)
            )
            matrix = np.ascontiguousarray(
                matrix.reshape(matrix.shape[:-2] + (2,) * (2 * n_q))
                .transpose(perm)
                .reshape(matrix.shape)
            )
            qubits = sorted_qubits
        q0 = qubits[0]
        _mm = (
            kernel.matmul
            if ("matmul" in kernel.__dict__ or kernel.policy.max_memory_mb is not None)
            else np.matmul
        )
        if n_q == 1 or qubits[-1] - q0 + 1 == n_q:
            left = 1 << q0
            dim = 1 << n_q
            right = 1 << (num_qubits - n_q - q0)
            if left == 1:
                shape_2d = batch_shape + (dim, right)
                _mm(matrix, state.reshape(shape_2d), out=result.reshape(shape_2d))
            elif right == 1:
                shape_2d = batch_shape + (left, dim)
                mat_t = np.ascontiguousarray(matrix.swapaxes(-1, -2))
                _mm(state.reshape(shape_2d), mat_t, out=result.reshape(shape_2d))
            elif (
                matrix.ndim == 2
                and state.dtype == matrix.dtype == np.dtype("complex128")
                and ((right == 2 and dim <= 8) or (right == 4 and dim == 4))
            ):
                eff_dim = dim * right
                shape_2d = batch_shape + (left, eff_dim)
                mk = np.kron(matrix.T, _SMALL_EYES[right])
                _mm(state.reshape(shape_2d), mk, out=result.reshape(shape_2d))
            elif right == 2 and dim == 16 and matrix.ndim == 2 and state.size >= 65_536:
                s3 = state.reshape(batch_shape + (left, 16, 2))
                tmp = np.ascontiguousarray(s3.swapaxes(-1, -2)).reshape(
                    batch_shape + (left * 2, 16)
                )
                mat_t = np.ascontiguousarray(matrix.T)
                evolved = _mm(tmp, mat_t).reshape(batch_shape + (left, 2, 16)).swapaxes(-1, -2)
                np.copyto(result.reshape(batch_shape + (left, 16, 2)), evolved)
            else:
                grouped = batch_shape + (left, dim, right)
                _mm(matrix[..., None, :, :], state.reshape(grouped), out=result.reshape(grouped))
            return result
        if n_q == 2:
            q1 = qubits[1]
            shape = (1 << q0, 2, 1 << (q1 - q0 - 1), 2, 1 << (num_qubits - 1 - q1))
            tensor = state.reshape(batch_shape + shape)
            target = result.reshape(batch_shape + shape)
            source = tuple(tensor[index] for index in _SEPARATED_2Q_SELECTORS)
            scratch = None
            scalar = matrix.ndim == 2
            for row, index in enumerate(_SEPARATED_2Q_SELECTORS):
                destination, first = target[index], True
                for column, value in enumerate(source):
                    coefficient = matrix[..., row, column]
                    if scalar:
                        if coefficient == 0:
                            continue
                    elif not np.any(coefficient):
                        continue
                    if first:
                        output = destination
                    else:
                        if scratch is None:
                            scratch = np.empty(source[0].shape, dtype=result.dtype)
                        output = scratch
                    if scalar and coefficient == 1:
                        np.copyto(output, value)
                    elif scalar and coefficient == -1:
                        np.negative(value, out=output)
                    else:
                        coefficient = coefficient.reshape(coefficient.shape + (1, 1, 1))
                        np.multiply(value, coefficient, out=output)
                    if not first:
                        np.add(destination, scratch, out=destination)
                    first = False
                if first:
                    destination.fill(0)
            return result
        if state.nbytes <= (1 << 20) and (
            kernel.policy.max_memory_mb is None
            or 4 * state.nbytes <= kernel._prepare_budget().max_bytes
        ):
            dim = 1 << n_q
            rank = len(batch_shape)
            local_dims = []
            active_axes = []
            prev = 0
            for q in qubits:
                if q > prev:
                    local_dims.append(1 << (q - prev))
                active_axes.append(rank + len(local_dims))
                local_dims.append(2)
                prev = q + 1
            if prev < num_qubits:
                local_dims.append(1 << (num_qubits - prev))
            dims = batch_shape + tuple(local_dims)
            active_set = set(active_axes)
            spec_axes = [i for i in range(rank, len(dims)) if i not in active_set]
            perm = tuple(range(rank)) + tuple(active_axes) + tuple(spec_axes)
            inv = [0] * len(dims)
            for i, p in enumerate(perm):
                inv[p] = i
            transposed = np.ascontiguousarray(state.reshape(dims).transpose(perm))
            transposed_2d = transposed.reshape(batch_shape + (dim, -1))
            evolved_2d = np.empty(transposed_2d.shape, dtype=dtype)
            _mm(matrix, transposed_2d, out=evolved_2d)
            evolved = evolved_2d.reshape(tuple(dims[p] for p in perm))
            np.copyto(result.reshape(dims), evolved.transpose(inv))
            return result
    dimension = 1 << len(qubits)
    columns = 1 << (num_qubits - len(qubits))
    batch = max(1, state.size // state.shape[-1])
    dtype = np.result_type(state, matrix)
    index_bytes = np.dtype(np.intp).itemsize
    per_column = 3 * dimension * batch * dtype.itemsize + (dimension + 4) * index_bytes
    tile = max(1, min(4096, (1 << 20) // per_column))
    local = np.arange(dimension, dtype=np.intp)
    offsets = sum(
        ((local >> (len(qubits) - 1 - i)) & 1) << (num_qubits - 1 - q) for i, q in enumerate(qubits)
    )
    positions = sorted(num_qubits - 1 - q for q in qubits)
    if (
        out is not None
        and out.shape == state.shape
        and out.dtype == dtype
        and out.flags.c_contiguous
        and out.flags.writeable
        and not np.shares_memory(out, state)
        and not np.shares_memory(out, matrix)
    ):
        result = out
    else:
        result = np.empty(state.shape, dtype=dtype)
    block = np.empty(state.shape[:-1] + (dimension, tile), dtype=state.dtype)
    evolved = np.empty(state.shape[:-1] + (dimension, tile), dtype=dtype)
    indices = np.empty((dimension, tile), dtype=np.intp)
    for start in range(0, columns, tile):
        base = np.arange(start, min(columns, start + tile), dtype=np.intp)
        for bit in positions:
            mask = (1 << bit) - 1
            base = ((base & ~mask) << 1) | (base & mask)
        size = len(base)
        selected = indices[:, :size]
        np.bitwise_or(offsets[:, None], base[None, :], out=selected)
        # Every generated index is in range. clip avoids take's mandatory
        # temporary out buffer in raise mode; buffers are reused across tiles.
        np.take(state, selected, axis=-1, out=block[..., :size], mode="clip")
        get_compute_kernel().matmul(matrix, block[..., :size], out=evolved[..., :size])
        result[..., selected] = evolved[..., :size]
    return result


def _apply_diagonal_numpy(state, diag, qubits, num_qubits, *, out=None, in_place=False):
    """Apply a diagonal local operator without a full D x D matrix product."""
    batch_shape = state.shape[:-1]
    n_q = len(qubits)
    dtype = state.dtype if state.dtype == diag.dtype else np.result_type(state, diag)
    if in_place and state.dtype == dtype and state.flags.writeable and state.flags.c_contiguous:
        result = state
    elif (
        out is not None
        and out.shape == state.shape
        and out.dtype == dtype
        and out.flags.c_contiguous
        and out.flags.writeable
        and not np.shares_memory(out, state)
        and not np.shares_memory(out, diag)
    ):
        result = out
    else:
        result = np.empty(state.shape, dtype=dtype)
    if n_q > 1 and any(qubits[i] > qubits[i + 1] for i in range(n_q - 1)):
        sorted_qubits = tuple(sorted(qubits))
        order = tuple(qubits.index(w) for w in sorted_qubits)
        rank = diag.ndim - 1
        perm = tuple(range(rank)) + tuple(rank + p for p in order)
        diag = diag.reshape(diag.shape[:-1] + (2,) * n_q).transpose(perm).reshape(diag.shape)
        qubits = sorted_qubits
    q0 = qubits[0]
    if n_q == 1 or qubits[-1] - q0 + 1 == n_q:
        grouped = batch_shape + (1 << q0, 1 << n_q, 1 << (num_qubits - n_q - q0))
        d_view = diag.reshape(diag.shape[:-1] + (1, 1 << n_q, 1))
        np.multiply(state.reshape(grouped), d_view, out=result.reshape(grouped))
        return result
    dims = []
    d_dims = []
    prev = 0
    for q in qubits:
        if q > prev:
            dims.append(1 << (q - prev))
            d_dims.append(1)
        dims.append(2)
        d_dims.append(2)
        prev = q + 1
    if prev < num_qubits:
        dims.append(1 << (num_qubits - prev))
        d_dims.append(1)
    s_shape = batch_shape + tuple(dims)
    d_view = diag.reshape(diag.shape[:-1] + tuple(d_dims))
    np.multiply(state.reshape(s_shape), d_view, out=result.reshape(s_shape))
    return result


def _apply_matrix(state, matrix, qubits, num_qubits, ops):
    """Apply only a local 2**k matrix, without constructing a 2**n square unitary."""
    if ops.backend == "torch" and state.is_cuda and len(qubits) <= 3 and not _torch_compiling():
        from ._device_ops import apply_device_gate, supports_device_kernel

        if supports_device_kernel(state, matrix, ops.xp):
            ops.kernel._workspace((state, matrix), state.shape)
            return apply_device_gate(state, matrix, qubits, num_qubits, ops.xp)
    return _apply_matrix_portable(state, matrix, qubits, num_qubits, ops)


def _local_blocks(state, qubits, num_qubits, ops):
    batch = tuple(state.shape[:-1])
    local = tuple(qubits) + tuple(q for q in range(num_qubits) if q not in qubits)
    rank = len(batch)
    axes = tuple(range(rank)) + tuple(rank + q for q in local)
    block = ops.transpose(state.reshape(batch + (2,) * num_qubits), axes)
    return block.reshape(batch + (1 << len(qubits), 1 << (num_qubits - len(qubits)))), local


_DEFAULT_APPLY_MATRIX = _apply_matrix


def _apply_matrix_portable(state, matrix, qubits, num_qubits, ops):
    if ops.backend == "numpy" and (
        len(qubits) <= 4 or (state.size >= 65_536 and tuple(qubits) != tuple(range(len(qubits))))
    ):
        return _apply_numpy(state, matrix, qubits, num_qubits)
    batch_shape = tuple(state.shape[:-1])
    rank = len(batch_shape)
    block, local = _local_blocks(state, qubits, num_qubits, ops)
    positions = {wire: index for index, wire in enumerate(local)}
    inverse = tuple(range(rank)) + tuple(rank + positions[q] for q in range(num_qubits))
    evolved = ops.matmul(matrix, block).reshape(batch_shape + (2,) * num_qubits)
    return ops.transpose(evolved, inverse).reshape(batch_shape + (2**num_qubits,))


def _native_bit_flip(state, operation, width, ops):
    """Permute native amplitudes by views and flips, retaining native autodiff."""
    shape = state.shape
    rank = state.ndim - 1
    target = rank + operation.qubits[-1]
    view = state.reshape(shape[:-1] + (2,) * width)
    if operation.name == "x":
        ops.kernel._workspace((state,), shape)
        return ops.xp.flip(view, (target,)).reshape(shape)
    ops.kernel._workspace((state,), shape, scratch_shapes=(shape[:-1] + (shape[-1] // 2,),))
    control = rank + operation.qubits[0]
    before, after = (slice(None),) * control, (slice(None),) * (view.ndim - control - 1)
    low = view[before + (0,) + after]
    high = ops.xp.flip(view[before + (1,) + after], (target - int(control < target),))
    pair = (low, high)
    result = (
        ops.xp.stack(pair, dim=control)
        if ops.backend == "torch"
        else ops.xp.stack(pair, axis=control)
    )
    return result.reshape(shape)


def _is_native_bit_flip(state, operation, ops):
    return (
        state.shape[-1] >= 32
        and operation.name in {"x", "cx"}
        and (ops.backend == "jax" or (ops.backend == "torch" and state.device.type == "cpu"))
    )


def _apply_operation(state, operation, bindings, width, ops, apply_matrix=None):
    if _is_native_bit_flip(state, operation, ops):
        return _native_bit_flip(state, operation, width, ops)
    matrix = _gate_matrix(
        operation.name, [p.evaluate(bindings) for p in operation.params], ops, operation.matrix
    )
    apply_matrix = _apply_matrix if apply_matrix is None else apply_matrix
    return apply_matrix(state, matrix, operation.qubits, width, ops)


def _dense_capacity(num_qubits, budget, itemsize=16):
    return (budget.max_bytes // (4 * itemsize)) >> num_qubits


def _resource_check(circuit, max_qubits, max_memory_mb, batch_size=1, *, itemsize=16):
    _require_circuit(circuit)
    if max_qubits is not None:
        integer(max_qubits, "max_qubits", 1)
    budget = get_compute_kernel()._prepare_budget(max_memory_mb)
    # Four state buffers; autodiff graphs may retain additional memory.
    capacity = _dense_capacity(circuit.num_qubits, budget, itemsize)
    if max(1, batch_size) > capacity or (
        max_qubits is not None and circuit.num_qubits > max_qubits
    ):
        raise ResourceError(
            f"Dense simulation of {circuit.num_qubits} qubits exceeds "
            f"max_qubits={max_qubits} or working budget={budget.memory_mb:g} MiB. "
            "Configure explicit limits or use a different simulator."
        )


def _checkpoint_interval(circuit, backend, value):
    if value is None:
        return None
    if not (isinstance(value, str) and value == "adjoint"):
        value = integer(value, "checkpoint_interval", 1)
    if not (isinstance(backend, str) and backend in {"torch", "jax"}):
        raise ValidationError("checkpoint_interval requires a native torch or jax backend.")
    if circuit.has_effects:
        raise ValidationError("checkpoint_interval requires a unitary circuit.")
    return value


def _numpy_gate_diagonal(name, params):
    fixed = _FIXED_DIAG.get(name)
    if fixed is not None:
        return fixed
    arr = np.asarray(params[0], dtype=np.float64)
    batch = arr.shape
    if name == "rz":
        ep = np.exp(0.5j * arr)
        out = np.empty(batch + (2,), dtype=np.complex128)
        out[..., 0] = ep.conj()
        out[..., 1] = ep
        return out
    if name == "p":
        out = np.ones(batch + (2,), dtype=np.complex128)
        out[..., 1] = np.exp(1j * arr)
        return out
    if name == "cp":
        out = np.ones(batch + (4,), dtype=np.complex128)
        out[..., 3] = np.exp(1j * arr)
        return out
    if name == "crz":
        ep = np.exp(0.5j * arr)
        out = np.ones(batch + (4,), dtype=np.complex128)
        out[..., 2] = ep.conj()
        out[..., 3] = ep
        return out
    if name == "rzz":
        ep = np.exp(0.5j * arr)
        em = ep.conj()
        out = np.empty(batch + (4,), dtype=np.complex128)
        out[..., 0] = em
        out[..., 1] = ep
        out[..., 2] = ep
        out[..., 3] = em
        return out
    return _numpy_gate_matrix(name, params).diagonal(axis1=-2, axis2=-1)


def _apply_phase_block(state, group, shape, bindings, num_qubits, ops):
    # At most 2**8 diagonal entries per parameter row. Embed each local
    # diagonal by broadcasting; a 2**k by 2**k fused matrix is never formed.
    is_numpy = ops.backend == "numpy"
    phases = 1.0 if is_numpy else ops.array(1)
    for op in group.operations:
        if is_numpy:
            diagonal = _numpy_gate_diagonal(op.name, [p.evaluate(bindings) for p in op.params])
        else:
            matrix = _gate_matrix(op.name, [p.evaluate(bindings) for p in op.params], ops)
            diagonal = (
                matrix.diagonal(dim1=-2, dim2=-1)
                if ops.backend == "torch"
                else matrix.diagonal(axis1=-2, axis2=-1)
            )
        local = diagonal.reshape(diagonal.shape[:-1] + (2,) * len(op.qubits))
        if len(op.qubits) == 2 and op.qubits[0] > op.qubits[1]:
            local = local.swapaxes(-1, -2)
        axes = tuple(2 if wire in op.qubits else 1 for wire in group.qubits)
        phases = phases * local.reshape(diagonal.shape[:-1] + axes)
    if (
        is_numpy
        and not shape
        and _cpu_kernels is not None
        and hasattr(_cpu_kernels, "apply_phase_table")
        and state.dtype == np.dtype("complex128")
        and 1 <= len(group.qubits) <= 12
    ):
        phase_flat = np.ascontiguousarray(
            np.broadcast_to(phases, (2,) * len(group.qubits)).reshape(-1), dtype=np.complex128
        )
        qb_arr = np.asarray(group.qubits, dtype=np.int32)
        out_state = (
            state
            if (state.flags.writeable and state.flags.c_contiguous)
            else np.array(state, dtype=np.complex128, copy=True, order="C")
        )
        _cpu_kernels.apply_phase_table(out_state, qb_arr, phase_flat, True)
        return out_state
    axes = tuple(2 if q in group.qubits else 1 for q in range(num_qubits))
    phases = ops.xp.broadcast_to(phases, tuple(shape) + (2,) * len(group.qubits))
    tensor = state.reshape(state.shape[:-1] + (2,) * num_qubits)
    return (tensor * phases.reshape(shape + axes)).reshape(state.shape)


_FUSED_MULTIQ_CACHE: dict[tuple, tuple] = {}
_FUSED_MULTIQ_CACHE_LOCK = threading.Lock()


def _cached_multiq_groups(operations, num_qubits: int, max_qubits: int):
    from ._fusion import fuse_circuit_gates

    if isinstance(operations, tuple):
        _, groups = get_compute_kernel().plan(
            "multiq-fusion",
            (id(operations), num_qubits, max_qubits),
            lambda: (
                operations,
                tuple(
                    fuse_circuit_gates(
                        operations, num_qubits, max_qubits=max_qubits, fold_constants=True
                    )
                ),
            ),
        )
        return groups
    try:
        key = (tuple(operations), num_qubits, max_qubits)
        with _FUSED_MULTIQ_CACHE_LOCK:
            cached = _FUSED_MULTIQ_CACHE.get(key)
        if cached is not None:
            return cached
    except TypeError:
        key = None
    groups = tuple(
        fuse_circuit_gates(operations, num_qubits, max_qubits=max_qubits, fold_constants=True)
    )
    if key is not None:
        with _FUSED_MULTIQ_CACHE_LOCK:
            if len(_FUSED_MULTIQ_CACHE) >= 256:
                _FUSED_MULTIQ_CACHE.pop(next(iter(_FUSED_MULTIQ_CACHE)))
            _FUSED_MULTIQ_CACHE[key] = groups
    return groups


def _pack_cpu_tape(gates):
    arities = np.fromiter((ar for ar, _, _ in gates), dtype=np.int32, count=len(gates))
    qubits = np.zeros((len(gates), 4), dtype=np.int32)
    offsets = np.empty(len(gates), dtype=np.int64)
    offset = 0
    for index, (arity, wires, matrix) in enumerate(gates):
        qubits[index, :arity] = wires
        offsets[index] = offset
        offset += matrix.size
    matrices = np.concatenate([matrix.reshape(-1) for _, _, matrix in gates])
    return arities, qubits, matrices, offsets


def _constant_cpu_tape(groups):
    from ._fusion import FixedMatrix, GateGroup

    if not 2 <= len(groups) <= 256:
        return None
    gates = []
    for group in groups:
        if (
            not isinstance(group, GateGroup)
            or len(group.pieces) != 1
            or not isinstance(group.pieces[0], FixedMatrix)
            or not 1 <= len(group.qubits) <= 2
        ):
            return None
        gates.append((len(group.qubits), group.qubits, group.pieces[0].as_numpy()))
    return tuple(array.tobytes() for array in _pack_cpu_tape(gates))


def _evolve_fused(
    state,
    operations,
    bindings,
    num_qubits,
    ops,
    max_memory_mb,
    apply_matrix=None,
    *,
    precomputed_groups=None,
    max_fused_qubits=None,
):
    from ._fusion import DiagonalGroup, FixedMatrix, embed_native, embed_numpy_nd, fusion_program

    kernel = get_compute_kernel()
    apply_matrix = _apply_matrix if apply_matrix is None else apply_matrix
    budget = kernel._prepare_budget(max_memory_mb)
    apply_device_diagonal = None
    resident_phases = False
    if (
        ops.backend == "torch"
        and ops.device.type == "cuda"
        and not _torch_compiling()
        and state.numel() >= 16_384
    ):
        from ._device_ops import apply_device_diagonal, supports_device_kernel

        resident_phases = supports_device_kernel(state, None, ops.xp) and all(
            not isinstance(value, ops.xp.Tensor)
            or ops.xp.autograd.forward_ad.unpack_dual(value).tangent is None
            for value in bindings.values()
        )
    has_c_tape = (
        ops.backend == "numpy"
        and _cpu_kernels is not None
        and hasattr(_cpu_kernels, "execute_gate_tape")
    )
    use_4q_fusion = (
        not has_c_tape
        and ops.backend == "numpy"
        and num_qubits >= 12
        and (_cpu_kernels is None or hasattr(_cpu_kernels, "apply_four_qubit_batch"))
    )
    use_3q_fusion = (
        not has_c_tape
        and not use_4q_fusion
        and ops.backend == "numpy"
        and (
            (_cpu_kernels is None and num_qubits >= 8)
            or (
                _cpu_kernels is not None
                and hasattr(_cpu_kernels, "apply_three_qubit_batch")
                and num_qubits >= 10
            )
        )
    )
    max_group_qubits = 4 if use_4q_fusion else (3 if use_3q_fusion else 2)
    if precomputed_groups is not None:
        groups = precomputed_groups
        max_group_qubits = max_fused_qubits
    elif use_4q_fusion or use_3q_fusion:
        groups = _cached_multiq_groups(operations, num_qubits, max_group_qubits)
    else:
        groups = fusion_program(
            operations,
            num_qubits,
            phase_blocks=num_qubits >= 5,
            device_blocks=resident_phases,
        ).groups
    elements = math.prod(state.shape)
    itemsize = 8 if ops.dtype == ops.xp.complex64 else 16
    is_numpy = ops.backend == "numpy"
    can_reuse = is_numpy and apply_matrix is _DEFAULT_APPLY_MATRIX
    orig_state = state
    spare_buf = None
    use_c_tape = (
        can_reuse
        and _cpu_kernels is not None
        and hasattr(_cpu_kernels, "execute_gate_tape")
        and state.dtype == np.dtype("complex128")
        and state.shape[-1] >= 8
    )
    if use_c_tape and not bindings and elements:
        # Keep the structural groups alive for this identity-based cache key.
        _, tape = kernel.plan(
            "constant-cpu-tape", id(groups), lambda: (groups, _constant_cpu_tape(groups))
        )
        if tape is not None and 2 * state.nbytes + sum(map(len, tape)) <= budget.max_bytes:
            arities, qubits, matrices, offsets = tape
            result = np.array(state, copy=True, order="C")
            _cpu_kernels.execute_gate_tape(
                result,
                np.frombuffer(arities, dtype=np.int32),
                np.frombuffer(qubits, dtype=np.int32).reshape(-1, 4),
                np.frombuffer(matrices, dtype=np.complex128),
                np.frombuffer(offsets, dtype=np.int64),
                True,
            )
            return result
    pending_tape: list[tuple[int, tuple[int, ...], np.ndarray]] = []

    def _flush_tape():
        nonlocal state
        if not pending_tape:
            return
        n_g = len(pending_tape)
        if n_g == 1:
            ar0, qs0, mat0 = pending_tape[0]
            pending_tape.clear()
            if ar0 == 2 and state.shape[-1] == 4 and qs0 == (0, 1):
                state = mat0 @ state if state.ndim == 1 else state @ mat0.T
                return
            if state is orig_state or not state.flags.writeable or not state.flags.c_contiguous:
                state = np.array(state, dtype=np.complex128, copy=True, order="C")
            if ar0 == 2 and hasattr(_cpu_kernels, "apply_two_qubit_batch"):
                _cpu_kernels.apply_two_qubit_batch(state, mat0, qs0[0], qs0[1], True)
                return
            pending_tape.append((ar0, qs0, mat0))
        if state is orig_state or not state.flags.writeable or not state.flags.c_contiguous:
            state = np.array(state, dtype=np.complex128, copy=True, order="C")
        _cpu_kernels.execute_gate_tape(state, *_pack_cpu_tape(pending_tape), True)
        pending_tape.clear()

    for group in groups:
        if len(group.operations) == 1 and _is_native_bit_flip(state, group.operations[0], ops):
            _flush_tape()
            state = _native_bit_flip(state, group.operations[0], num_qubits, ops)
            continue
        if is_numpy:
            shape = (
                np.broadcast_shapes(*(np.shape(bindings[name]) for name in group.parameters))
                if group.parameters
                else ()
            )
            matrix_rows = max(1, math.prod(shape))
        elif isinstance(group, DiagonalGroup) and not group.terms:
            shape = tuple(state.shape[:-1])
            matrix_rows = max(1, math.prod(shape))
        else:
            # Bound all local matrix batches by the admitted state batch. This
            # also works while tracing, without inspecting live tensor values.
            matrix_rows = max(1, math.prod(state.shape[:-1]))
        if isinstance(group, DiagonalGroup):
            _flush_tape()
            if group.terms:
                phases = len(group.angles)
                # Account for the tiled backward reduction as well as packed angles.
                per_row = (state.shape[-1] + 255) // 256 + 8
                if (2 * elements + matrix_rows * phases * per_row) * itemsize <= budget.max_bytes:
                    state = apply_device_diagonal(state, group, bindings, ops)
                    continue
            elif (
                2 * elements + matrix_rows * (2 * (1 << len(group.qubits)) + 64)
            ) * itemsize <= budget.max_bytes:
                if is_numpy and state is orig_state and _cpu_kernels is not None and not shape:
                    state = np.array(state, dtype=np.complex128, copy=True, order="C")
                state = _apply_phase_block(state, group, shape, bindings, num_qubits, ops)
                continue
            for operation in group.operations:
                state = _apply_operation(state, operation, bindings, num_qubits, ops, apply_matrix)
            continue
        dimension = 1 << len(group.qubits)
        required = (2 * elements + 3 * matrix_rows * dimension**2) * itemsize
        # Small native states can cost less than the additional matrix products.
        # Preserve the inexpensive original graph in that regime. Pre-folded
        # fixed groups still need only one application, at any register width.
        small_native = (
            not is_numpy
            and state.shape[-1] < 8 * dimension
            and not (len(group.pieces) == 1 and isinstance(group.pieces[0], FixedMatrix))
        )
        if required > budget.max_bytes or len(group.qubits) > max_group_qubits or small_native:
            _flush_tape()
            for operation in group.operations:
                state = _apply_operation(state, operation, bindings, num_qubits, ops, apply_matrix)
            continue
        combined = None
        for piece in group.pieces:
            if isinstance(piece, FixedMatrix):
                matrix = piece.as_numpy() if is_numpy else ops.array(piece.values)
            else:
                matrix = _gate_matrix(
                    piece.name, [p.evaluate(bindings) for p in piece.params], ops, piece.matrix
                )
                matrix = (
                    embed_numpy_nd(matrix, piece.qubits, group.qubits)
                    if is_numpy
                    else embed_native(matrix, piece.qubits, group.qubits, ops)
                )
            if combined is None:
                combined = matrix
            elif is_numpy:
                combined = (
                    kernel.matmul(matrix, combined)
                    if kernel.policy.max_memory_mb is not None
                    else (matrix @ combined)
                )
            else:
                combined = ops.matmul(matrix, combined)
        n_gq = len(group.qubits)
        if (
            use_c_tape
            and 1 <= n_gq <= 2
            and combined.dtype == np.dtype("complex128")
            and (
                combined.ndim == 2
                or (
                    combined.ndim == 3
                    and combined.shape[0] == 1
                    and state.ndim >= 2
                    and math.prod(state.shape[:-1]) == 1
                )
            )
        ):
            mat_2d = combined if combined.ndim == 2 else combined[0]
            mat_c = mat_2d if mat_2d.flags.c_contiguous else np.ascontiguousarray(mat_2d)
            pending_tape.append((n_gq, tuple(group.qubits), mat_c))
            continue
        _flush_tape()
        if (
            can_reuse
            and _cpu_kernels is not None
            and state is not orig_state
            and state.flags.writeable
            and state.flags.c_contiguous
            and state.dtype == combined.dtype == np.dtype("complex128")
            and combined.flags.c_contiguous
            and (combined.ndim == 2 or combined.shape[:-2] == state.shape[:-1])
        ):
            if (
                n_gq == 2
                and state.shape[-1] >= 256
                and hasattr(_cpu_kernels, "apply_two_qubit_batch")
            ):
                _cpu_kernels.apply_two_qubit_batch(
                    state, combined, group.qubits[0], group.qubits[1], True
                )
                continue
            if (
                n_gq == 4
                and state.shape[-1] >= 1024
                and hasattr(_cpu_kernels, "apply_four_qubit_batch")
            ):
                _cpu_kernels.apply_four_qubit_batch(
                    state,
                    combined,
                    group.qubits[0],
                    group.qubits[1],
                    group.qubits[2],
                    group.qubits[3],
                    True,
                )
                continue
        if (
            can_reuse
            and _cpu_kernels is None
            and n_gq <= 4
            and getattr(group, "is_diagonal", False)
            and (combined.ndim == 2 or combined.shape[:-2] == state.shape[:-1])
        ):
            diag = np.diagonal(combined, axis1=-2, axis2=-1)
            next_state = _apply_diagonal_numpy(
                state,
                diag,
                group.qubits,
                num_qubits,
                out=spare_buf,
                in_place=(state is not orig_state),
            )
            if (
                state is not orig_state
                and state is not next_state
                and state.flags.writeable
                and state.flags.c_contiguous
            ):
                spare_buf = state
            state = next_state
        elif can_reuse and n_gq <= 4:
            next_state = _apply_numpy(state, combined, group.qubits, num_qubits, out=spare_buf)
            if (
                state is not orig_state
                and state is not next_state
                and state.flags.writeable
                and state.flags.c_contiguous
            ):
                spare_buf = state
            state = next_state
        else:
            state = apply_matrix(state, combined, group.qubits, num_qubits, ops)
    _flush_tape()
    return state


def _evolve_unitary(
    state,
    operations,
    bindings,
    num_qubits,
    ops,
    checkpoint_interval,
    *,
    fusion=True,
    max_memory_mb=None,
):
    if checkpoint_interval == "adjoint":
        from ._reversible import evolve_reversible

        return evolve_reversible(
            state, operations, bindings, num_qubits, ops, fusion, max_memory_mb
        )
    if checkpoint_interval is None:
        if fusion and (ops.backend == "numpy" or num_qubits >= 3):
            return _evolve_fused(state, operations, bindings, num_qubits, ops, max_memory_mb)
        for operation in operations:
            if operation.name != "barrier":
                state = _apply_operation(state, operation, bindings, num_qubits, ops)
        return state

    # Keep scheduling barriers inside segments so fusion cannot cross them.
    gates = tuple(operations)
    for start in range(0, len(gates), checkpoint_interval):
        segment = gates[start : start + checkpoint_interval]
        names = (
            tuple(bindings)
            if _torch_compiling()
            else tuple(sorted(set().union(*(p.parameters for op in segment for p in op.params))))
        )
        values = tuple(bindings[name] for name in names)

        def evolve(current, *args, segment=segment, names=names):
            local = dict(zip(names, args, strict=True))
            return _evolve_unitary(
                current,
                segment,
                local,
                num_qubits,
                ops,
                None,
                fusion=fusion,
                max_memory_mb=max_memory_mb,
            )

        if ops.backend == "jax":
            import jax

            state = jax.checkpoint(evolve)(state, *values)
        else:
            import torch
            from torch.utils.checkpoint import checkpoint

            # PyTorch's checkpoint input saver has no forward-AD rule. Keep
            # directional derivatives on the ordinary native tensor graph.
            compiling = _torch_compiling()
            dual = not compiling and any(
                isinstance(v, torch.Tensor)
                and torch.autograd.forward_ad.unpack_dual(v).tangent is not None
                for v in (state, *values)
            )
            if not dual and _torch_checkpointing(state):
                state = checkpoint(
                    evolve, state, *values, use_reentrant=False, preserve_rng_state=False
                )
            else:
                state = evolve(state, *values)
    return state


def _initial_state(num_qubits, shape, ops):
    """Allocate a zero input after the caller has checked its working budget."""
    if ops.backend == "torch":
        state = ops.xp.zeros(2**num_qubits, dtype=ops.dtype, device=ops.device)
        state[0] = 1
    elif ops.backend == "jax":
        state = ops.xp.broadcast_to(ops.array(0), (2**num_qubits,)).at[0].set(1)
    else:
        state = np.zeros(2**num_qubits, dtype=complex)
        state[0] = 1
    return ops.xp.broadcast_to(state, shape + (2**num_qubits,))


def _state_batch_shape(ops, bindings, batch_shape):
    shapes = tuple(ops.parameter_shape(value) for value in bindings.values())
    if batch_shape is not None:
        shape = tuple(integer(n, "batch dimension") for n in _as_tuple(batch_shape, "batch_shape"))
        shapes += (shape,)
    return _broadcast_shape(shapes)


@compute_operation
def statevector(
    circuit: Circuit,
    bindings: Mapping[str, Any] | None = None,
    *,
    backend: str = "auto",
    like=None,
    max_qubits: int | None = None,
    max_memory_mb: float | None = None,
    batch_shape=None,
    checkpoint_interval=None,
    fusion=True,
):
    """Return a pure state, q0-most-significant. Measurement requires sample/execute.

    The torch and jax paths use native tensor operations throughout, allowing
    differentiation with respect to every bound rotation and the global phase.
    checkpoint_interval recomputes native unitary gate segments during backward
    to retain fewer activations. Set it to "adjoint" to reconstruct states by inverse gates.
    """
    _require_circuit(circuit)
    if max_memory_mb is None:
        max_memory_mb = memory_budget()
    if bindings is not None:
        _require_mapping(bindings)
    if type(fusion) is not bool:
        raise ValidationError("fusion must be a boolean.")
    checkpoint_interval = _checkpoint_interval(circuit, backend, checkpoint_interval)
    if circuit.has_effects:
        raise ValidationError(
            "Quantum effects have no single pure output state. Use density_matrix()."
        )
    if not isinstance(backend, str):
        from ..runtime.backends import get_backend

        if backend is get_backend("numpy"):
            backend = "numpy"
    native = isinstance(backend, str) and backend in {"numpy", "torch", "jax"}
    if not native:
        from ..runtime.backends import ExecutionOptions, get_backend
        from ..runtime.scheduler import CostAwareBackend, PriorityBackend, _ObservedBackend
        from .adaptive import AdaptiveBackend

        if like is not None:
            raise ValidationError(
                "External backends do not support a native autodiff tensor context."
            )
        policy = get_backend(backend)
        if (
            type(policy) is CostAwareBackend
            and policy is get_backend("auto")
            and sys.platform == "linux"
            and "torch" not in sys.modules
            and "openqml.sim._cuda" not in sys.modules
            and not (
                os.path.exists("/dev/nvidiactl")
                or os.path.exists("/dev/nvidia0")
                or os.path.exists("/dev/dxg")
            )
        ):
            from ..ir.core import UNITARY_GATES
            from ..runtime import backends as _rt_backends
            from ..runtime.backends import _LocalBackend

            has_hw_candidate = any(
                getattr(b, "capabilities", None) is not None
                and b.capabilities.device_type in {"QPU", "GPU"}
                for b in _rt_backends._REGISTRY.values()
            )
            numpy_dev = get_backend("numpy")
            if (
                not has_hw_candidate
                and type(numpy_dev) is _LocalBackend
                and numpy_dev.capabilities.gates == UNITARY_GATES
                and (max_qubits is None or circuit.num_qubits <= max_qubits)
                and all(op.name in UNITARY_GATES for op in circuit.operations)
            ):
                budget = get_compute_kernel()._prepare_budget(max_memory_mb)
                bind_map = {} if bindings is None else bindings
                is_batched = batch_shape is not None or any(np.ndim(v) for v in bind_map.values())
                if not is_batched and _dense_capacity(circuit.num_qubits, budget):
                    return statevector(
                        circuit,
                        bindings,
                        backend="numpy",
                        max_qubits=max_qubits,
                        max_memory_mb=max_memory_mb,
                        batch_shape=batch_shape,
                        fusion=fusion,
                    )
        if type(policy) is AdaptiveBackend:
            return statevector(
                circuit,
                bindings,
                backend="numpy",
                max_qubits=max_qubits,
                max_memory_mb=max_memory_mb,
                batch_shape=batch_shape,
                fusion=fusion,
            )
        if isinstance(policy, PriorityBackend):
            options = ExecutionOptions(max_qubits, max_memory_mb)
            if isinstance(policy, CostAwareBackend):
                route, rows = policy.native_plan(
                    circuit, bindings, batch_shape, task="statevector", options=options
                )
            else:
                route = policy.plan([circuit], task="statevector", options=options)
                rows = 1
            from ._cuda import CUDABackend, _cuda_native_context

            actual = route._backend
            if isinstance(actual, _ObservedBackend):
                actual = actual.backend
            if route.device == "CPU" or isinstance(actual, CUDABackend):
                context = None
                target = "numpy"
                execution = options
                if isinstance(actual, CUDABackend):
                    import torch

                    target, context = "torch", _cuda_native_context(actual)
                    execution = actual._options(options)

                def native_execute():
                    with torch.no_grad() if target == "torch" else nullcontext():
                        if isinstance(actual, CUDABackend):
                            return actual._state(
                                circuit,
                                bindings,
                                batch_shape,
                                context,
                                execution,
                                fusion=fusion,
                            )
                        return statevector(
                            circuit,
                            bindings,
                            backend=target,
                            like=context,
                            max_qubits=max_qubits,
                            max_memory_mb=execution.max_memory_mb,
                            batch_shape=batch_shape,
                            fusion=fusion,
                        )

                result = (
                    route._backend.run_native(native_execute, circuit, rows, options=options)
                    if isinstance(route._backend, _ObservedBackend)
                    else native_execute()
                )
                return result if target == "numpy" else result.detach().cpu().numpy()
        if batch_shape is not None:
            raise ValidationError("batch_shape requires native or automatically routed simulation.")
        result = execute(
            circuit, bindings, backend=backend, max_qubits=max_qubits, max_memory_mb=max_memory_mb
        ).statevector
        if result is None:
            raise ValidationError("This backend provides mixed states. Use density_matrix().")
        return result
    bindings = {} if bindings is None else bindings
    if _torch_compiling():
        # Unitary circuits contain a single block. Traverse static expressions
        # without identity-based caches, which older Dynamo versions cannot trace.
        pending = [p for operation in circuit.operations for p in operation.params]
        pending.append(circuit.global_phase)
        names, expanded = set(), []
        while pending:
            parameter = pending.pop()
            for name, _ in parameter.terms:
                names.add(name)
            if parameter.args and not any(parameter is node for node in expanded):
                pending.extend(parameter.args)
                expanded.append(parameter)
    else:
        names = set(circuit.parameters)
    if set(bindings) != names:
        raise ValidationError(f"Expected exactly these parameter bindings: {tuple(sorted(names))}.")
    if backend == "numpy":
        clean = {}
        for k, v in bindings.items():
            value = np.asarray(v)
            if value.dtype.kind not in "fiu" or not np.all(np.isfinite(value)):
                raise ValidationError("Bindings must be finite real scalars or arrays.")
            clean[k] = value.astype(float, copy=False)
        bindings = clean
    ops = _TensorOps(backend, like, binding_values=bindings.values())
    shape = _state_batch_shape(ops, bindings, batch_shape)
    _resource_check(
        circuit,
        max_qubits,
        max_memory_mb,
        math.prod(shape),
        itemsize=8 if ops.dtype == ops.xp.complex64 else 16,
    )
    if checkpoint_interval == "adjoint":
        from ..autodiff.adjoint import _check_adjoint

        required = _check_adjoint(circuit, max_qubits, max_memory_mb)
        if required * max(1, math.prod(shape)) > memory_budget(max_memory_mb):
            raise ResourceError("Batched reversible adjoint exceeds max_memory_mb.")
    bindings = ops.native_bindings(bindings)
    state = _initial_state(circuit.num_qubits, shape, ops)
    state = _evolve_unitary(
        state,
        circuit.operations,
        bindings,
        circuit.num_qubits,
        ops,
        checkpoint_interval,
        fusion=fusion,
        max_memory_mb=max_memory_mb,
    )
    phase = circuit.global_phase
    if phase.op is None and not phase.terms and phase.constant == 0:
        if ops.backend == "numpy" and not state.flags.writeable:
            return state.copy()
        if ops.backend == "torch" and all(op.name == "barrier" for op in circuit.operations):
            return state.clone()
        return state
    phase = ops.array(phase.evaluate(bindings), real_value=True)
    unit = ops.array(1j) if ops.backend == "torch" else 1j
    return state * ops.xp.exp(unit * phase)[..., None]


def _numpy_parity(index, mask):
    bits = index & mask
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(bits) & 1
    for shift in (32, 16, 8, 4):
        if mask >> shift:
            bits ^= bits >> shift
    return (0x6996 >> (bits & 15)) & 1


@lru_cache(maxsize=32)
def _cached_pauli_plan(paulis):
    flip, sign = _masks(paulis[::-1])
    source = np.arange(1 << len(paulis), dtype=np.int64) ^ flip
    phase = np.where(_numpy_parity(source, sign), -1, 1) * (1j ** paulis.count("Y"))
    return source, phase


def _pauli_plan(paulis):
    # At most three MiB of NumPy payloads, independent of simulation width.
    factory = _cached_pauli_plan if len(paulis) <= 12 else _cached_pauli_plan.__wrapped__
    return factory(paulis)


@lru_cache(maxsize=32)
def _torch_cached_pauli_plan(paulis, device, dtype):
    import torch

    index, phase = _pauli_plan(paulis)
    with torch.inference_mode(False):
        return (
            torch.as_tensor(index, device=device),
            torch.as_tensor(phase, dtype=dtype, device=device),
        )


def _torch_pauli_plan(paulis, device, dtype):
    import torch
    from torch.utils import _python_dispatch

    if device.type == "cuda" or _torch_compiling():
        return _native_pauli_plan(paulis, torch, dtype, device)
    # Function transforms can wrap even constant factories. Never let those
    # wrappers escape into a global device cache (including cold-cache Hessians).
    active = getattr(_python_dispatch, "is_in_torch_dispatch_mode", None)
    dispatching = (
        _python_dispatch._get_current_dispatch_mode() is not None if active is None else active()
    )
    if len(paulis) > 12 or _torch_transforming(torch) or dispatching:
        return _torch_cached_pauli_plan.__wrapped__(paulis, device, dtype)
    return _torch_cached_pauli_plan(paulis, device, dtype)


def _numpy_pauli_z_expectation_batch(state, z_masks):
    """Compute <psi|Z_m|psi> for a batch of Z-basis masks using C99 AVX2/OpenMP or NumPy."""
    masks_arr = np.ascontiguousarray(z_masks, dtype=np.uint64).reshape(-1)
    if masks_arr.size == 0 or state.size == 0:
        return np.zeros(state.shape[:-1] + (masks_arr.size,), dtype=state.real.dtype)
    if (
        _cpu_kernels is not None
        and hasattr(_cpu_kernels, "expectation_pauli_z_batch")
        and state.dtype == np.dtype("complex128")
        and state.flags.c_contiguous
        and state.shape[-1] <= (1 << 63)
    ):
        out = np.empty(state.shape[:-1] + (masks_arr.size,), dtype=np.float64)
        _cpu_kernels.expectation_pauli_z_batch(state, masks_arr, out, True)
        return out
    probs = state.real * state.real + state.imag * state.imag
    idx = np.arange(state.shape[-1], dtype=np.uint64)
    return np.stack(
        [np.sum(np.where(_numpy_parity(idx, int(m)), -probs, probs), axis=-1) for m in masks_arr],
        axis=-1,
    )


def _numpy_grouped_z_readouts(state, words):
    """Batch Z-only and non-diagonal X/Y Pauli words into C99 batch calls."""
    if not words:
        return {}
    results = {}
    z_words = [w for w in words if "X" not in w and "Y" not in w]
    if z_words:
        n = len(z_words[0])
        masks = np.array(
            [sum(1 << (n - q - 1) for q, p in enumerate(w) if p == "Z") for w in z_words],
            dtype=np.uint64,
        )
        out = np.empty(state.shape[:-1] + (len(z_words),), dtype=np.float64)
        _cpu_kernels.expectation_pauli_z_batch(state, masks, out, True)
        for i, w in enumerate(z_words):
            results[w] = out[..., i]
    xy_words = [w for w in words if "X" in w or "Y" in w]
    if xy_words and hasattr(_cpu_kernels, "pauli_expectation_batch"):
        pairs = [_masks(w[::-1]) for w in xy_words]
        flips = np.array([p[0] for p in pairs], dtype=np.uint64)
        signs = np.array([p[1] for p in pairs], dtype=np.uint64)
        y_cnts = np.array([w.count("Y") for w in xy_words], dtype=np.uint32)
        out_xy = np.empty(state.shape[:-1] + (len(xy_words),), dtype=np.float64)
        _cpu_kernels.pauli_expectation_batch(state, flips, signs, y_cnts, out_xy, True)
        for i, w in enumerate(xy_words):
            results[w] = out_xy[..., i]
    return results


def _numpy_pauli_expectation(state, paulis):
    """Visit each Hermitian amplitude pair once, in bounded tiles (or native C kernel)."""
    if state.size == 0:
        return np.empty(state.shape[:-1], dtype=state.real.dtype)
    flip, sign = _masks(paulis[::-1])
    if (
        flip == 0
        and _cpu_kernels is not None
        and hasattr(_cpu_kernels, "expectation_pauli_z_batch")
        and state.dtype == np.dtype("complex128")
        and state.flags.c_contiguous
        and state.shape[-1] >= 1024
        and len(paulis) <= 63
    ):
        masks = np.array([sign], dtype=np.uint64)
        out = np.empty(state.shape[:-1] + (1,), dtype=np.float64)
        _cpu_kernels.expectation_pauli_z_batch(state, masks, out, True)
        return out[..., 0]
    if (
        _cpu_kernels is not None
        and hasattr(_cpu_kernels, "pauli_expectation_batch")
        and state.dtype == np.dtype("complex128")
        and state.flags.c_contiguous
        and state.shape[-1] >= 1024
        and len(paulis) <= 63
    ):
        flips = np.array([flip], dtype=np.uint64)
        signs = np.array([sign], dtype=np.uint64)
        y_cnt = np.array([paulis.count("Y")], dtype=np.uint32)
        out = np.empty(state.shape[:-1] + (1,), dtype=np.float64)
        _cpu_kernels.pauli_expectation_batch(state, flips, signs, y_cnt, out, True)
        return out[..., 0]
    if flip == 0:
        if sign == 0:
            return np.sum(state.real * state.real + state.imag * state.imag, axis=-1)
        if sign.bit_count() == 1:
            n_q = len(paulis)
            wire = n_q - sign.bit_length()
            view = state.reshape(state.shape[:-1] + (1 << wire, 2, 1 << (n_q - 1 - wire)))
            s0 = view[..., 0, :]
            s1 = view[..., 1, :]
            p0 = np.sum(s0.real * s0.real + s0.imag * s0.imag, axis=(-2, -1))
            p1 = np.sum(s1.real * s1.real + s1.imag * s1.imag, axis=(-2, -1))
            return p0 - p1
        count = state.shape[-1]
        rows = max(1, math.prod(state.shape[:-1]))
        tile = max(1, min(count, (1 << 20) // (32 * rows + 32)))
        result = np.zeros(state.shape[:-1], dtype=state.real.dtype)
        for start in range(0, count, tile):
            end = min(count, start + tile)
            s = state[..., start:end]
            probs = s.real * s.real + s.imag * s.imag
            index = np.arange(start, end, dtype=np.int64)
            weights = np.where(_numpy_parity(index, sign), -1.0, 1.0)
            result += np.matmul(probs, weights)
        return result
    pivot = 1 << (flip.bit_length() - 1)
    count = state.shape[-1] // 2
    rows = max(1, math.prod(state.shape[:-1]))
    tile = max(1, min(count, (1 << 20) // (64 * rows + 48)))
    y = paulis.count("Y")
    scale = 2 * (-1 if y & 2 else 1)
    result = np.zeros(state.shape[:-1], dtype=state.real.dtype)
    for start in range(0, count, tile):
        index = np.arange(start, min(count, start + tile), dtype=np.int64)
        index = ((index & -pivot) << 1) | (index & (pivot - 1))
        product = np.conj(state[..., index ^ flip]) * state[..., index]
        component = -product.imag if y & 1 else product.real
        weights = np.where(_numpy_parity(index, sign), -scale, scale)
        result += np.matmul(component, weights)
    return result


def _native_pauli_plan(paulis, xp, dtype, device=None):
    kwargs = {"device": device} if device is not None else {}
    index = xp.arange(1 << len(paulis), **kwargs)
    flip = sum(1 << (len(paulis) - q - 1) for q, p in enumerate(paulis) if p in "XY")
    index = index ^ flip
    phase = xp.ones(1 << len(paulis), dtype=dtype, **kwargs) * (1j ** paulis.count("Y"))
    for q, p in enumerate(paulis):
        if p in "YZ":
            phase = phase * (1 - 2 * ((index >> (len(paulis) - q - 1)) & 1))
    return index, phase


def _pauli_expectation(state, paulis, num_qubits, ops):
    if ops.backend == "numpy" and num_qubits > 12:
        return _numpy_pauli_expectation(state, paulis)
    capture = False
    if ops.backend == "torch":
        capture = _torch_compiling()
        if state.is_cuda and num_qubits > 12 and not capture:
            from ._device_ops import device_pauli_expectations, supports_device_kernel

            if supports_device_kernel(state, None, ops.xp):
                return device_pauli_expectations(state, paulis)
    if ops.backend != "numpy" and (capture or num_qubits > 12):
        index, phase = _native_pauli_plan(paulis, ops.xp, ops.dtype, ops.device)
    elif ops.backend == "torch":
        index, phase = _torch_pauli_plan(paulis, ops.device, ops.dtype)
    else:
        index, phase = _pauli_plan(paulis)
        index, phase = ops.xp.asarray(index), ops.array(phase)
    transformed = (
        ops.xp.index_select(state, -1, index) if ops.backend == "torch" else state[..., index]
    ) * phase
    return ops.real((ops.conj(state) * transformed).sum(axis=-1))


def _expectations_from_state(state, observables, num_qubits, ops):
    from ._readouts import _evaluate_readouts, _grouped_pauli_readouts

    use_groups = False
    if (
        ops.backend == "torch"
        and num_qubits >= 8
        and not _torch_compiling()
        and state.is_cuda
        and state.numel() >= 16_384
    ):
        from ._device_ops import supports_device_kernel

        use_groups = supports_device_kernel(state, None, ops.xp)
    use_cpu_z = (
        ops.backend == "numpy"
        and _cpu_kernels is not None
        and hasattr(_cpu_kernels, "expectation_pauli_z_batch")
        and state.dtype == np.dtype("complex128")
        and state.flags.c_contiguous
        and num_qubits <= 63
        and state.shape[-1] >= 1024
    )
    grouped_fn = (
        (lambda words: _grouped_pauli_readouts(state, words))
        if use_groups
        else ((lambda words: _numpy_grouped_z_readouts(state, words)) if use_cpu_z else None)
    )
    return _evaluate_readouts(
        observables,
        num_qubits,
        ops,
        state[..., 0],
        lambda: state.real * state.real + state.imag * state.imag,
        lambda word: _pauli_expectation(state, word, num_qubits, ops),
        grouped=grouped_fn,
    )


def _expectation_from_state(state, observable, num_qubits, ops):
    return _expectations_from_state(state, (observable,), num_qubits, ops)[..., 0]


def _native_sparse_readouts(
    circuit,
    observables,
    bindings,
    backend,
    like,
    batch_shape,
    max_branches,
    *,
    max_qubits=None,
    max_memory_mb=None,
):
    """Use native differentiable factors only when even one dense row cannot fit."""
    bindings = {} if bindings is None else bindings
    ops = _TensorOps(backend, like, binding_values=bindings.values())
    budget = get_compute_kernel()._prepare_budget(max_memory_mb)
    density = circuit.has_effects
    exponent = circuit.num_qubits * (2 if density else 1)
    itemsize = 16 if density or ops.dtype == ops.xp.complex128 else 8
    if _dense_capacity(exponent, budget, itemsize):
        return None
    if _torch_compiling():
        raise ResourceError(
            "Build plan_execution before torch.compile and compile plan.evaluate instead."
        )
    from .adaptive import plan_execution

    # A local plan permits omission of discarded parameters. The public native
    # API requires the full source bindings, including their broadcast axes.
    if set(bindings) != set(circuit.parameters):
        raise ValidationError(f"Expected exactly these parameter bindings: {circuit.parameters}.")
    shape = _state_batch_shape(ops, bindings, batch_shape)
    plan = plan_execution(
        circuit,
        observables,
        method="components" if density else "light-cone",
        max_qubits=max_qubits,
        max_memory_mb=budget.memory_mb,
        max_branches=max_branches,
    )
    return plan.evaluate(
        bindings, backend=backend, like=ops.array(0, real_value=True), batch_shape=shape
    )


@compute_operation
def expectation(
    circuit,
    observable,
    bindings=None,
    *,
    backend="auto",
    like=None,
    max_branches=None,
    checkpoint_interval=None,
    **limits,
):
    _require_circuit(circuit)
    if isinstance(observable, str):
        observable = PauliString(observable)
    if bindings is not None:
        _require_mapping(bindings)
    checkpoint_interval = _checkpoint_interval(circuit, backend, checkpoint_interval)
    if checkpoint_interval is not None:
        limits["checkpoint_interval"] = checkpoint_interval
    if max_branches is not None:
        integer(max_branches, "max_branches", 1)
    elif circuit.has_effects:
        from ..compute.kernel import resolve_branch_limit

        max_branches = resolve_branch_limit(None, limits.get("max_memory_mb"))
    if isinstance(backend, str) and (
        (circuit.has_effects and backend in {"numpy", "torch", "jax"})
        or (
            backend in {"torch", "jax"}
            and isinstance(observable, (SparsePauliString, SparseHamiltonian))
        )
    ):
        return expectations(
            circuit,
            (observable,),
            bindings,
            backend=backend,
            like=like,
            max_branches=max_branches,
            **limits,
        )[..., 0]
    if not (isinstance(backend, str) and backend in {"numpy", "torch", "jax"}):
        from ..runtime.backends import get_backend

        device = get_backend(backend)
        if (
            device.capabilities.native_expectations
            or circuit.has_effects
            or (device.capabilities.density_matrix and not callable(getattr(device, "run", None)))
        ):
            return expectations(
                circuit,
                (observable,),
                bindings,
                backend=backend,
                like=like,
                max_branches=max_branches,
                **limits,
            )[..., 0]
    loop_limit = limits.pop("max_loop_steps", None)
    if loop_limit is not None:
        integer(loop_limit, "max_loop_steps", 1)
    state = statevector(circuit, bindings, backend=backend, like=like, **limits)
    tensor_backend = (
        backend if isinstance(backend, str) and backend in {"torch", "jax"} else "numpy"
    )
    if like is None and tensor_backend != "numpy":
        like = state.real
    return _expectation_from_state(
        state, observable, circuit.num_qubits, _TensorOps(tensor_backend, like)
    )


@compute_operation
def expectations(
    circuit,
    observables,
    bindings=None,
    *,
    backend="auto",
    like=None,
    max_branches=None,
    checkpoint_interval=None,
    batch_shape=None,
    fusion=True,
    max_loop_steps=None,
    **limits,
):
    _require_circuit(circuit)
    if bindings is not None:
        _require_mapping(bindings)
    if not isinstance(backend, str):
        from ..runtime.backends import get_backend

        if backend is get_backend("numpy"):
            backend = "numpy"
    checkpoint_interval = _checkpoint_interval(circuit, backend, checkpoint_interval)
    if checkpoint_interval is not None:
        limits["checkpoint_interval"] = checkpoint_interval
    if max_branches is not None:
        integer(max_branches, "max_branches", 1)
    elif circuit.has_effects:
        from ..compute.kernel import resolve_branch_limit

        max_branches = resolve_branch_limit(None, limits.get("max_memory_mb"))
    if max_loop_steps is not None:
        integer(max_loop_steps, "max_loop_steps", 1)
    if type(fusion) is not bool:
        raise ValidationError("fusion must be a boolean.")
    native = isinstance(backend, str) and backend in {"numpy", "torch", "jax"}
    local_controls = not fusion or (circuit.has_runtime_control and max_loop_steps is not None)
    if not native:
        from ..runtime.backends import get_backend
        from ..runtime.scheduler import PriorityBackend
        from .adaptive import AdaptiveBackend

        if like is not None:
            raise ValidationError(
                "External backends do not support a native autodiff tensor context."
            )
        device = get_backend(backend)
        routed = isinstance(device, (PriorityBackend, AdaptiveBackend))
        if local_controls and not routed:
            raise ValidationError("Custom fusion and loop limits require native simulation.")
    from .batch import _observables

    observables = _observables(observables, (circuit,), allow_sparse=True)
    if (
        native
        and backend != "numpy"
        and not local_controls
        and checkpoint_interval is None
        and any(isinstance(ob, (SparsePauliString, SparseHamiltonian)) for ob in observables)
    ):
        result = _native_sparse_readouts(
            circuit, observables, bindings, backend, like, batch_shape, max_branches, **limits
        )
        if result is not None:
            return result
    if circuit.has_effects and (native or local_controls):
        from .density import _expectations_from_density, density_matrix

        rho = density_matrix(
            circuit,
            bindings,
            backend=backend,
            like=like,
            max_branches=max_branches,
            batch_shape=batch_shape,
            max_loop_steps=max_loop_steps,
            **limits,
        )
        ops = _TensorOps(backend if native else "numpy", rho.real if like is None else like)
        return _expectations_from_density(rho, observables, circuit.num_qubits, ops)
    if not native and not local_controls:
        if batch_shape is not None and not routed:
            raise ValidationError("batch_shape requires a native or automatic backend.")
        from ..runtime import backends as _rt_backends

        has_hw_candidate = any(
            getattr(b, "capabilities", None) is not None
            and b.capabilities.device_type in {"QPU", "GPU"}
            and getattr(b, "is_available", lambda: True)()
            for b in _rt_backends._REGISTRY.values()
        )
        is_default_auto = not has_hw_candidate and (
            (isinstance(backend, str) and backend == "auto") or device is get_backend("auto")
        )
        if (
            is_default_auto
            and not circuit.has_effects
            and circuit.num_qubits <= 16
            and (limits.get("max_qubits") is None or circuit.num_qubits <= limits["max_qubits"])
        ):
            from ..ir.core import UNITARY_GATES
            from ..runtime.backends import _LocalBackend

            numpy_dev = get_backend("numpy")
            if (
                type(numpy_dev) is _LocalBackend
                and numpy_dev.capabilities.gates == UNITARY_GATES
                and all(op.name in UNITARY_GATES for op in circuit.operations)
            ):
                budget = get_compute_kernel()._prepare_budget(limits.get("max_memory_mb"))
                bind_map = {} if bindings is None else bindings
                is_batched = batch_shape is not None or any(np.ndim(v) for v in bind_map.values())
                if not is_batched:
                    if _dense_capacity(circuit.num_qubits, budget):
                        backend = "numpy"
                        native = True
                else:
                    try:
                        requested = (
                            ()
                            if batch_shape is None
                            else tuple(
                                integer(n, "batch dimension")
                                for n in _as_tuple(batch_shape, "batch_shape")
                            )
                        )
                        arrays = {
                            name: _checked(np.asarray(value)) for name, value in bind_map.items()
                        }
                        shape = np.broadcast_shapes(requested, *(v.shape for v in arrays.values()))
                    except (TypeError, ValueError) as exc:
                        raise ValidationError(
                            "Circuit parameter batch shapes cannot be broadcast together."
                        ) from exc
                    count = math.prod(shape)
                    if 0 < count <= _dense_capacity(circuit.num_qubits, budget):
                        backend = "numpy"
                        native = True
    if not native and not local_controls:
        if device.capabilities.native_expectations:
            from .batch import expectations_batch

            bindings = {} if bindings is None else bindings
            if routed and (batch_shape is not None or any(np.ndim(v) for v in bindings.values())):
                try:
                    requested = (
                        ()
                        if batch_shape is None
                        else tuple(
                            integer(n, "batch dimension")
                            for n in _as_tuple(batch_shape, "batch_shape")
                        )
                    )
                    arrays = {name: _checked(np.asarray(value)) for name, value in bindings.items()}
                    shape = np.broadcast_shapes(requested, *(v.shape for v in arrays.values()))
                except (TypeError, ValueError) as exc:
                    raise ValidationError(
                        "Circuit parameter batch shapes cannot be broadcast together."
                    ) from exc
                count = math.prod(shape)
                budget = get_compute_kernel()._prepare_budget(limits.get("max_memory_mb"))
                if 8 * count * (len(bindings) + len(observables)) > budget.max_bytes:
                    raise ResourceError("Automatic readout batch exceeds max_memory_mb.")
                if not count:
                    # The batch executor has no circuits to validate for zero rows.
                    if set(bindings) != set(circuit.parameters):
                        raise ValidationError(
                            f"Expected exactly these parameter bindings: {circuit.parameters}."
                        )
                columns = {k: np.broadcast_to(v, shape).reshape(-1) for k, v in arrays.items()}
                rows = [{k: v[r] for k, v in columns.items()} for r in range(count)]
                result = expectations_batch(
                    circuit, observables, rows, backend=device, max_branches=max_branches, **limits
                )
                return result.reshape(shape + (len(observables),))

            return expectations_batch(
                circuit,
                observables,
                [bindings],
                backend=backend,
                max_branches=max_branches,
                **limits,
            )[0]
        if circuit.has_effects or (
            device.capabilities.density_matrix and not callable(getattr(device, "run", None))
        ):
            from .density import _expectations_from_density, density_matrix

            rho = density_matrix(
                circuit, bindings, backend=backend, max_branches=max_branches, **limits
            )
            return _expectations_from_density(rho, observables, circuit.num_qubits, _TensorOps())
    state = statevector(
        circuit,
        bindings,
        backend=backend,
        like=like,
        batch_shape=batch_shape,
        fusion=fusion,
        **limits,
    )
    tensor_backend = (
        backend if isinstance(backend, str) and backend in {"torch", "jax"} else "numpy"
    )
    ops = _TensorOps(tensor_backend, state.real if like is None else like)
    return _expectations_from_state(state, observables, circuit.num_qubits, ops)


@dataclass(frozen=True)
class ExecutionResult:
    backend: str
    probabilities: np.ndarray | None
    statevector: np.ndarray | None
    counts: dict[str, int] | None = None
    density_matrix: np.ndarray | None = None
    classical_bits: tuple[int, ...] | None = None


def _validate_counts(counts, circuit, shots):
    from numbers import Integral

    width = circuit.num_clbits if circuit.has_classical_outputs else circuit.num_qubits
    if (
        not isinstance(counts, dict)
        or any(
            not isinstance(bits, str)
            or len(bits) != width
            or set(bits) - {"0", "1"}
            or isinstance(count, bool)
            or not isinstance(count, Integral)
            or count < 0
            for bits, count in counts.items()
        )
        or sum(counts.values()) != shots
    ):
        raise BackendError("Native sampler returned invalid canonical shot counts.")


def _external_state(circuit, backend):
    """Independent framework execution. Endianness is normalized at this boundary."""
    if backend == "qiskit":
        from ..interop.adapters.qiskit import to_qiskit

        native = to_qiskit(circuit)
        from qiskit.quantum_info import Statevector

        state = np.asarray(Statevector.from_instruction(native).data)
        return (
            state.reshape((2,) * circuit.num_qubits)
            .transpose(tuple(reversed(range(circuit.num_qubits))))
            .reshape(-1)
        )
    if backend == "cirq":
        from ..interop.adapters.cirq import to_cirq

        native = to_cirq(circuit)
        import cirq

        return np.asarray(
            cirq.Simulator(dtype=np.complex128)
            .simulate(native, qubit_order=cirq.LineQubit.range(circuit.num_qubits))
            .final_state_vector
        )
    if backend == "pennylane":
        from ..interop.adapters.pennylane import to_pennylane

        tape = to_pennylane(circuit)
        import pennylane as qml

        device = qml.device("default.qubit", wires=circuit.num_qubits)

        @qml.qnode(device)
        def program():
            for op in tape.operations:
                qml.apply(op)
            return qml.state()

        return np.asarray(program())
    raise ValidationError(f"Unknown execution backend: {backend!r}.")


@compute_operation
def execute(
    circuit: Circuit,
    bindings=None,
    *,
    backend="auto",
    shots=None,
    seed=None,
    max_qubits=None,
    max_memory_mb=None,
    max_branches=None,
    max_loop_steps=None,
    classical_bits=None,
    like=None,
) -> ExecutionResult:
    """Execute locally, optionally sampling final classical storage.

    Counts use c0-first strings for measured programs, or the explicit order in
    classical_bits. Unmeasured circuits use q0-first strings. Probabilities, when
    returned, describe the final quantum computational basis; mixed execution
    can also return an unconditional density matrix.
    """
    return _execute(
        circuit,
        bindings,
        backend=backend,
        shots=shots,
        seed=seed,
        max_qubits=max_qubits,
        max_memory_mb=max_memory_mb,
        max_branches=max_branches,
        max_loop_steps=max_loop_steps,
        classical_bits=classical_bits,
        like=like,
    )


def _execute(
    circuit,
    bindings,
    *,
    backend="auto",
    shots=None,
    seed=None,
    max_qubits=None,
    max_memory_mb=None,
    max_branches=None,
    max_loop_steps=None,
    classical_bits=None,
    counts_only=False,
    like=None,
):
    _require_circuit(circuit)
    if bindings is not None:
        _require_mapping(bindings)
    from ..runtime._validation import (
        invoke,
        project_counts,
        validate_classical_bits,
        validate_shots,
        validate_state,
    )
    from ..runtime.backends import ExecutionOptions, get_backend

    options = ExecutionOptions(max_qubits, max_memory_mb, seed, max_branches)
    max_memory_mb = options.max_memory_mb
    max_branches = options.max_branches
    if shots is not None or counts_only:
        shots = validate_shots(shots)
    classical_bits = validate_classical_bits(circuit, classical_bits)
    if classical_bits is not None and shots is None:
        raise ValidationError("Set shots when selecting classical count bits.")
    if circuit.has_measurements and shots is None:
        raise ValidationError("Set shots for a measured circuit.")
    if circuit.has_effects and isinstance(backend, str) and backend in {"torch", "jax"}:
        if max_loop_steps is not None:
            integer(max_loop_steps, "max_loop_steps", 1)
        from ._absorption import execute_tensor_control

        return execute_tensor_control(
            circuit,
            bindings,
            backend,
            options,
            shots,
            classical_bits,
            max_loop_steps,
            like,
            counts_only,
        )
    if like is not None:
        raise ValidationError("like selects the device for Torch or JAX effectful execution.")
    device = get_backend(backend)
    bound = circuit.bind({} if bindings is None else bindings)
    from ..runtime.scheduler import resolve_backend

    task = "sampling" if shots is not None else "density" if bound.has_effects else "statevector"
    device = resolve_backend(
        device,
        task,
        [bound],
        options=options,
        shots=shots,
    )
    from ..runtime.backends import _LocalBackend
    from ._stabilizer import LayoutTooLarge, StabilizerBackend, sample_counts, supported
    from .adaptive import AdaptiveBackend

    adaptive = isinstance(device, AdaptiveBackend)
    stabilizer = isinstance(device, StabilizerBackend)
    local = adaptive or (type(device) is _LocalBackend and device.name == "numpy")
    if max_qubits is not None and bound.num_qubits > max_qubits:
        raise ResourceError("Circuit exceeds the requested qubit limit.")
    if max_loop_steps is not None:
        integer(max_loop_steps, "max_loop_steps", 1)
    if bound.has_runtime_control and local:
        from ._runtime_control import run_control
        from .density import execute_density

        if shots is None:
            return execute_density(
                bound,
                max_qubits=max_qubits,
                max_memory_mb=max_memory_mb,
                max_branches=max_branches,
                max_loop_steps=max_loop_steps,
            )
        counts = run_control(
            bound,
            {},
            _TensorOps(),
            (),
            shots=shots,
            seed=seed,
            max_qubits=max_qubits,
            max_memory_mb=max_memory_mb,
            max_branches=max_branches,
            max_loop_steps=max_loop_steps,
            retain_classical=True,
            classical_bits=classical_bits,
        )
        return ExecutionResult("numpy", None, None, counts, classical_bits=classical_bits)
    if bound.has_runtime_control and max_loop_steps is not None:
        raise ValidationError("max_loop_steps applies to local NumPy execution.")
    if stabilizer and shots is None:
        raise ValidationError(
            "The stabilizer backend provides counts and Pauli readouts. "
            "Use sample() or expectations()."
        )
    if shots is not None and (stabilizer or local):
        # Preserve dense state/probability outputs when execute can supply them.
        # Counts-only requests never need an exponential output allocation.
        dense_fits = _dense_capacity(
            bound.num_qubits, get_compute_kernel()._prepare_budget(max_memory_mb)
        )
        if (stabilizer or counts_only or not dense_fits) and supported(bound, sampling=True):
            try:
                counts = sample_counts(bound, shots, options, classical_bits)
            except LayoutTooLarge:
                if stabilizer or not dense_fits:
                    raise
                # A small dense state can fit below the packed bookkeeping cost.
            else:
                return ExecutionResult(
                    "stabilizer", None, None, counts, classical_bits=classical_bits
                )
        elif stabilizer:
            raise ValidationError(
                "Stabilizer sampling requires Clifford gates and terminal measurements."
            )
        elif not dense_fits or (counts_only and bound.has_classical_outputs):
            from ._sparse_sampling import sample_components

            try:
                measured = sample_components(
                    bound, shots, options, classical_bits, report_backend=True
                )
            except ResourceError:
                if not dense_fits:
                    raise
            else:
                if measured is not None:
                    counts, engine = measured
                    return ExecutionResult(
                        engine, None, None, counts, classical_bits=classical_bits
                    )
    if shots is not None:
        from ._mps import MPSBackend

        if isinstance(device, MPSBackend):
            from ._sparse_sampling import sample_components

            if not device.capabilities.native_sampling:
                raise ValidationError("MPS sampling requires the exact CPU backend.")
            counts = sample_components(bound, shots, options, classical_bits, mps=device)
            if counts is None:
                raise ValidationError(
                    "MPS sampling requires a unitary circuit with terminal writes."
                )
            return ExecutionResult(device.name, None, None, counts, classical_bits=classical_bits)
    if adaptive:
        device = get_backend("numpy")
    if (
        device.capabilities.max_qubits is not None
        and bound.num_qubits > device.capabilities.max_qubits
    ):
        raise ResourceError(
            f"Backend {device.name!r} supports at most {device.capabilities.max_qubits} qubits."
        )
    from ..runtime.backends import check_effects

    check_effects(bound, device)
    if shots is not None and device.capabilities.native_sampling:
        from .batch import _lower

        results = invoke(
            device,
            "sample_batch",
            _lower((bound,), device),
            shots,
            options=options,
        )
        if not isinstance(results, (list, tuple)) or len(results) != 1:
            raise BackendError("Native sampler returned an invalid batch length.")
        counts = results[0]
        _validate_counts(counts, bound, shots)
        return ExecutionResult(
            device.name,
            None,
            None,
            project_counts(counts, classical_bits),
            classical_bits=classical_bits,
        )
    try:
        pure = bound.unitary_part()
    except ValidationError:
        pure = None
    density_only = device.capabilities.density_matrix and (
        not callable(getattr(device, "run", None))
        or getattr(device, "method", None) == "density_matrix"
    )
    if pure is None or density_only:
        from .density import density_matrix, execute_density

        if device is get_backend("numpy"):
            return execute_density(
                bound,
                shots=shots,
                seed=seed,
                max_qubits=max_qubits,
                max_memory_mb=max_memory_mb,
                max_branches=max_branches,
                classical_bits=classical_bits,
            )
        rho = density_matrix(
            bound,
            backend=device,
            max_qubits=max_qubits,
            max_memory_mb=max_memory_mb,
            max_branches=max_branches,
        )
        probabilities = np.maximum(0, np.real(np.diag(rho)))
        counts = None
        if shots is not None:
            measured = False
            for op in bound.operations:
                if op.name in {"if_else", "while_loop", "index_error"} or (
                    measured and op.name not in {"measure", "barrier", "classical_set"}
                ):
                    raise ValidationError(
                        "Use numpy or a native sampler for feedback/mid-measurement counts."
                    )
                measured |= op.name == "measure"
            counts = _sample_probabilities(
                bound, probabilities, shots, seed, max_memory_mb, classical_bits
            )
        return ExecutionResult(device.name, probabilities, None, counts, rho, classical_bits)
    from ..ir.compiler import decompose
    from ._cuda import _backend_state_itemsize

    _resource_check(circuit, max_qubits, max_memory_mb, itemsize=_backend_state_itemsize(device))
    if any(op.name == "barrier" for op in pure.operations):
        pure = replace(pure, operations=tuple(op for op in pure.operations if op.name != "barrier"))
    pure = decompose(pure, basis=device.capabilities.gates)
    state = validate_state(invoke(device, "run", pure, options=options), pure)
    if (
        _cpu_kernels is not None
        and hasattr(_cpu_kernels, "probabilities_batch")
        and isinstance(state, np.ndarray)
        and state.dtype == np.complex128
        and state.ndim == 1
    ):
        probabilities = _cpu_kernels.probabilities_batch(np.ascontiguousarray(state), True)
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            probabilities = np.abs(state) ** 2
    counts = None
    if shots is not None:
        counts = _sample_probabilities(
            bound, probabilities, shots, seed, max_memory_mb, classical_bits
        )
    return ExecutionResult(
        device.name,
        probabilities,
        None if bound.has_measurements else state,
        counts,
        classical_bits=classical_bits,
    )


def _sample_probabilities(circuit, probabilities, shots, seed, max_memory_mb, classical_bits=None):
    """Joint computational sampling with terminal classical storage writes."""

    writes = {}
    for op in circuit.operations:
        if op.name == "measure":
            writes[op.clbits[0]] = op.qubits[0]
        elif op.name == "classical_set":
            writes[op.clbits[0]] = "1" if op.params[0].constant else "0"
    width = circuit.num_clbits if classical_bits is None else len(classical_bits)
    if writes and width > int(memory_budget(max_memory_mb) * 2**20):
        raise ResourceError("Classical count strings exceed the working-memory budget.")
    histogram = np.random.default_rng(seed).multinomial(shots, probabilities / probabilities.sum())
    counts = {}
    for index in np.flatnonzero(histogram):
        bits = format(int(index), f"0{circuit.num_qubits}b")
        if writes:
            bits = "".join(
                bits[value] if isinstance(value, int) else value
                for value in (
                    writes.get(c, "0")
                    for c in (range(width) if classical_bits is None else classical_bits)
                )
            )
        counts[bits] = counts.get(bits, 0) + int(histogram[index])
    return counts


@compute_operation
def sample(circuit, shots=1024, bindings=None, *, qubits=None, **kwargs) -> dict[str, int]:
    """Sample q0-first bit strings or the terminal classical record.

    For an unmeasured circuit, pass an ordered sequence of distinct ``qubits``
    to return just their joint outcomes. For example, ``qubits=(5, 0)`` places
    q5 first. Use ``classical_bits`` for a circuit with existing classical writes.
    """
    if qubits is not None:
        from ._sparse_sampling import measure_subset

        circuit, kwargs["classical_bits"] = measure_subset(circuit, qubits, kwargs)
    return _execute(circuit, bindings, shots=shots, counts_only=True, **kwargs).counts
