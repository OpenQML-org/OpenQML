"""Universal quantum gate synthesis, multi-controlled decomposition, and cross-framework gate
semantics.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..compute.kernel import (
    check_qubit_memory_budget,
    get_compute_kernel,
    resolve_memory_budget_bytes,
)
from ..errors import ConvergenceError, ResourceError, ValidationError
from ..ir.core import Circuit, Expression, Operation

SUPPORTED_DIALECTS: tuple[str, ...] = (
    "openqml",
    "openqasm2",
    "openqasm3",
    "qiskit",
    "cirq",
    "pennylane",
)

_PHASE_TOL = 1e-13
_SVD_TOL = 1e-10
_INV_SQRT2 = 1.0 / math.sqrt(2.0)

# Precomputed constant matrices for 2Q KAK Cartan synthesis and 1Q gate transforms
_MAGIC_M = _INV_SQRT2 * np.array(
    [
        [1.0, 0.0, 0.0, 1.0j],
        [0.0, 1.0j, 1.0, 0.0],
        [0.0, 1.0j, -1.0, 0.0],
        [1.0, 0.0, 0.0, -1.0j],
    ],
    dtype=np.complex128,
)
_MAGIC_M.setflags(write=False)

_MAGIC_MH = np.ascontiguousarray(_MAGIC_M.conj().T)
_MAGIC_MH.setflags(write=False)

_RZ_PI_2 = np.array(
    [[complex(_INV_SQRT2, -_INV_SQRT2), 0.0], [0.0, complex(_INV_SQRT2, _INV_SQRT2)]],
    dtype=np.complex128,
)
_RZ_PI_2.setflags(write=False)

_RZ_NEG_PI_2 = np.array(
    [[complex(_INV_SQRT2, _INV_SQRT2), 0.0], [0.0, complex(_INV_SQRT2, -_INV_SQRT2)]],
    dtype=np.complex128,
)
_RZ_NEG_PI_2.setflags(write=False)

_PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_PAULI_X.setflags(write=False)

_PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_PAULI_Y.setflags(write=False)

_PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_PAULI_Z.setflags(write=False)

_H_MAT = np.array(
    [[_INV_SQRT2, _INV_SQRT2], [_INV_SQRT2, -_INV_SQRT2]],
    dtype=np.complex128,
)
_H_MAT.setflags(write=False)

_S_MAT = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
_S_MAT.setflags(write=False)

_SDG_MAT = np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)
_SDG_MAT.setflags(write=False)

_SH_MAT = _S_MAT @ _H_MAT
_SH_MAT.setflags(write=False)

_HSDG_MAT = _H_MAT @ _SDG_MAT
_HSDG_MAT.setflags(write=False)

_RZ_PI_2_H = _RZ_PI_2 @ _H_MAT
_RZ_PI_2_H.setflags(write=False)

_RZ_NEG_PI_2_H = _RZ_NEG_PI_2 @ _H_MAT
_RZ_NEG_PI_2_H.setflags(write=False)

_SQRT_X = 0.5 * np.array([[1.0 + 1j, 1.0 - 1j], [1.0 - 1j, 1.0 + 1j]], dtype=np.complex128)
_SQRT_X.setflags(write=False)

_SQRT_X_DAG = np.ascontiguousarray(_SQRT_X.conj().T)
_SQRT_X_DAG.setflags(write=False)

_FIXED_OP_CACHE: dict[tuple[str, tuple[int, ...]], Operation] = {}
_MAX_FIXED_OP_CACHE = 8192


# Internal pure-NumPy linear algebra & unitary simulation helpers


def _expr(value: float) -> Expression:
    return Expression(constant=float(value))


def _op(name: str, qubits: tuple[int, ...], params: tuple[float, ...] = ()) -> Operation:
    if not params:
        key = (name, qubits)
        cached = _FIXED_OP_CACHE.get(key)
        if cached is not None:
            return cached
        op = Operation(name=name, qubits=qubits, params=())
        if len(_FIXED_OP_CACHE) < _MAX_FIXED_OP_CACHE:
            _FIXED_OP_CACHE[key] = op
        return op
    return Operation(name=name, qubits=qubits, params=tuple(_expr(p) for p in params))


def _validate_unitary(matrix: Any, *, name: str = "unitary", atol: float = 1e-6) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.complex128)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValidationError(f"{name} must be a square 2D matrix; got shape {arr.shape}.")
    d = arr.shape[0]
    if d < 2 or (d & (d - 1)) != 0:
        raise ValidationError(f"{name} dimension must be a power of 2 (>= 2); got {d}.")
    if d == 2:
        a = complex(arr[0, 0])
        b = complex(arr[0, 1])
        c = complex(arr[1, 0])
        d_val = complex(arr[1, 1])
        if not (
            math.isfinite(a.real)
            and math.isfinite(a.imag)
            and math.isfinite(b.real)
            and math.isfinite(b.imag)
            and math.isfinite(c.real)
            and math.isfinite(c.imag)
            and math.isfinite(d_val.real)
            and math.isfinite(d_val.imag)
        ):
            raise ValidationError(f"{name} contains non-finite entries.")
        e00 = (a.real * a.real + a.imag * a.imag) + (b.real * b.real + b.imag * b.imag) - 1.0
        e11 = (
            (c.real * c.real + c.imag * c.imag)
            + (d_val.real * d_val.real + d_val.imag * d_val.imag)
            - 1.0
        )
        off = a * c.conjugate() + b * d_val.conjugate()
        err = math.sqrt(e00 * e00 + e11 * e11 + 2.0 * (off.real * off.real + off.imag * off.imag))
    else:
        if not np.all(np.isfinite(arr)):
            raise ValidationError(f"{name} contains non-finite entries.")
        prod = arr @ arr.conj().T
        prod.flat[:: d + 1] -= 1.0
        err = float(np.linalg.norm(prod, ord="fro"))
    if err > atol:
        raise ValidationError(
            f"{name} is not unitary within tolerance {atol:.2e} (||UU^H - I||_F = {err:.2e})."
        )
    return arr


def _gate_matrix_1q(name: str, params: tuple[float, ...]) -> np.ndarray:
    if name == "id":
        return np.eye(2, dtype=np.complex128)
    if name == "x":
        return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    if name == "y":
        return np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    if name == "z":
        return np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    if name == "h":
        return np.array([[_INV_SQRT2, _INV_SQRT2], [_INV_SQRT2, -_INV_SQRT2]], dtype=np.complex128)
    if name == "s":
        return np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
    if name == "sdg":
        return np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)
    if name == "t":
        return np.array([[1.0, 0.0], [0.0, complex(_INV_SQRT2, _INV_SQRT2)]], dtype=np.complex128)
    if name == "tdg":
        return np.array([[1.0, 0.0], [0.0, complex(_INV_SQRT2, -_INV_SQRT2)]], dtype=np.complex128)
    if name == "sx":
        return 0.5 * np.array([[1.0 + 1j, 1.0 - 1j], [1.0 - 1j, 1.0 + 1j]], dtype=np.complex128)
    if name == "sxdg":
        return 0.5 * np.array([[1.0 - 1j, 1.0 + 1j], [1.0 + 1j, 1.0 - 1j]], dtype=np.complex128)
    if name == "rx":
        t = params[0] * 0.5
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, complex(0.0, -s)], [complex(0.0, -s), c]], dtype=np.complex128)
    if name == "ry":
        t = params[0] * 0.5
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if name == "rz":
        t = params[0] * 0.5
        c, s = math.cos(t), math.sin(t)
        return np.array([[complex(c, -s), 0.0], [0.0, complex(c, s)]], dtype=np.complex128)
    if name == "p":
        t = params[0]
        return np.array([[1.0, 0.0], [0.0, complex(math.cos(t), math.sin(t))]], dtype=np.complex128)
    if name == "u":
        theta, phi, lam = params
        c, s = math.cos(theta * 0.5), math.sin(theta * 0.5)
        e_lam = complex(math.cos(lam), math.sin(lam))
        e_phi = complex(math.cos(phi), math.sin(phi))
        e_pl = complex(math.cos(phi + lam), math.sin(phi + lam))
        return np.array(
            [[c, -e_lam * s], [e_phi * s, e_pl * c]],
            dtype=np.complex128,
        )
    raise ValidationError(f"Unsupported 1Q gate '{name}' in unitary reconstruction.")


def _apply_1q_inplace(
    state: np.ndarray,
    q: int,
    m00: complex,
    m01: complex,
    m10: complex,
    m11: complex,
) -> None:
    prefix = (slice(None),) * q
    idx0 = prefix + (0,)
    idx1 = prefix + (1,)
    s0 = state[idx0].copy()
    s1 = state[idx1]
    state[idx0] = m00 * s0 + m01 * s1
    state[idx1] = m10 * s0 + m11 * s1


def circuit_to_unitary(circuit: Circuit, *, max_memory_mb: float | None = None) -> np.ndarray:
    """Reconstruct the full unitary matrix (MSB-first), subject to a workspace budget."""
    if not isinstance(circuit, Circuit):
        raise ValidationError(f"Expected Circuit; got {type(circuit).__name__}.")
    if circuit.parameters:
        raise ValidationError(
            f"circuit_to_unitary requires bound numeric parameters; got unbound "
            f"{sorted(circuit.parameters)}."
        )
    if circuit.has_effects:
        raise ValidationError("circuit_to_unitary requires a unitary circuit without effects.")
    n = circuit.num_qubits
    check_qubit_memory_budget(
        n,
        exponent_scale=2,
        itemsize=16,
        copies=5,
        max_memory_mb=max_memory_mb,
        label="Full unitary reconstruction",
    )
    dim = 1 << n
    state = np.eye(dim, dtype=np.complex128).reshape((2,) * n + (dim,))

    gp = (
        float(circuit.global_phase.evaluate({}))
        if hasattr(circuit.global_phase, "evaluate")
        else 0.0
    )
    if abs(gp) > 0.0:
        state *= complex(math.cos(gp), math.sin(gp))

    _numpy_gate_matrix = None

    for op in circuit.operations:
        name = op.name
        if name == "barrier":
            continue
        qubits = op.qubits
        k = len(qubits)
        if k == 0:
            raise ValidationError(f"Unsupported 0-qubit gate '{name}' in unitary reconstruction.")

        if k == 1 and name != "unitary":
            q = qubits[0]
            if name == "id":
                continue
            if name == "rz":
                t = float(op.params[0].evaluate({})) * 0.5
                c, s = math.cos(t), math.sin(t)
                prefix = (slice(None),) * q
                state[prefix + (0,)] *= complex(c, -s)
                state[prefix + (1,)] *= complex(c, s)
                continue
            if name == "ry":
                t = float(op.params[0].evaluate({})) * 0.5
                c, s = math.cos(t), math.sin(t)
                _apply_1q_inplace(state, q, c, -s, s, c)
                continue
            if name == "rx":
                t = float(op.params[0].evaluate({})) * 0.5
                c, s = math.cos(t), math.sin(t)
                ms = complex(0.0, -s)
                _apply_1q_inplace(state, q, c, ms, ms, c)
                continue
            if name == "h":
                _apply_1q_inplace(state, q, _INV_SQRT2, _INV_SQRT2, _INV_SQRT2, -_INV_SQRT2)
                continue
            if name == "t":
                state[(slice(None),) * q + (1,)] *= complex(_INV_SQRT2, _INV_SQRT2)
                continue
            if name == "tdg":
                state[(slice(None),) * q + (1,)] *= complex(_INV_SQRT2, -_INV_SQRT2)
                continue
            if name == "s":
                state[(slice(None),) * q + (1,)] *= 1.0j
                continue
            if name == "sdg":
                state[(slice(None),) * q + (1,)] *= -1.0j
                continue
            if name == "z":
                state[(slice(None),) * q + (1,)] *= -1.0
                continue
            if name == "p":
                t = float(op.params[0].evaluate({}))
                state[(slice(None),) * q + (1,)] *= complex(math.cos(t), math.sin(t))
                continue
            if name == "x":
                prefix = (slice(None),) * q
                idx0 = prefix + (0,)
                idx1 = prefix + (1,)
                tmp = state[idx0].copy()
                state[idx0] = state[idx1]
                state[idx1] = tmp
                continue
            if name == "y":
                _apply_1q_inplace(state, q, 0.0, -1.0j, 1.0j, 0.0)
                continue
            if name == "sx":
                _apply_1q_inplace(state, q, 0.5 + 0.5j, 0.5 - 0.5j, 0.5 - 0.5j, 0.5 + 0.5j)
                continue
            if name == "sxdg":
                _apply_1q_inplace(state, q, 0.5 - 0.5j, 0.5 + 0.5j, 0.5 + 0.5j, 0.5 - 0.5j)
                continue
            if name == "u":
                theta = float(op.params[0].evaluate({}))
                phi = float(op.params[1].evaluate({}))
                lam = float(op.params[2].evaluate({}))
                c, s = math.cos(theta * 0.5), math.sin(theta * 0.5)
                _apply_1q_inplace(
                    state,
                    q,
                    c,
                    -complex(math.cos(lam), math.sin(lam)) * s,
                    complex(math.cos(phi), math.sin(phi)) * s,
                    complex(math.cos(phi + lam), math.sin(phi + lam)) * c,
                )
                continue

        if name == "cx" and k == 2:
            ctrl, tgt = qubits
            idx0_list: list[slice | int] = [slice(None)] * n
            idx1_list: list[slice | int] = [slice(None)] * n
            idx0_list[ctrl] = 1
            idx1_list[ctrl] = 1
            idx0_list[tgt] = 0
            idx1_list[tgt] = 1
            idx0 = tuple(idx0_list)
            idx1 = tuple(idx1_list)
            tmp = state[idx0].copy()
            state[idx0] = state[idx1]
            state[idx1] = tmp
            continue

        if name == "cz" and k == 2:
            ctrl, tgt = qubits
            idx_list: list[slice | int] = [slice(None)] * n
            idx_list[ctrl] = 1
            idx_list[tgt] = 1
            state[tuple(idx_list)] *= -1.0
            continue

        if name == "unitary":
            if op.matrix is None:
                raise ValidationError("Unitary operation is missing its matrix.")
            mat = np.asarray(op.matrix, dtype=np.complex128)
        else:
            if _numpy_gate_matrix is None:
                from ..sim.dense import _numpy_gate_matrix as _ngm

                _numpy_gate_matrix = _ngm
            params = tuple(float(p.evaluate({})) for p in op.params)
            mat = np.asarray(_numpy_gate_matrix(name, params, op.matrix), dtype=np.complex128)
        expected_dim = 1 << k
        if mat.shape != (expected_dim, expected_dim):
            raise ValidationError(
                f"Gate '{name}' on {k} qubit(s) has matrix shape {mat.shape}, "
                f"expected {(expected_dim, expected_dim)}."
            )
        mat_tensor = mat.reshape((2,) * (2 * k))
        state = np.tensordot(mat_tensor, state, axes=(list(range(k, 2 * k)), list(qubits)))
        state = np.moveaxis(state, list(range(k)), list(qubits))

    return state.reshape(dim, dim)


def process_fidelity(unitary_a: np.ndarray, unitary_b: np.ndarray) -> tuple[float, float]:
    """Return (F_pro, global_phase) where F_pro = |Tr(A^H B) / d|^2."""
    ua = np.asarray(unitary_a, dtype=np.complex128)
    ub = np.asarray(unitary_b, dtype=np.complex128)
    if ua.ndim != 2 or ua.shape[0] != ua.shape[1] or ua.shape[0] == 0:
        raise ValidationError(
            f"unitary_a must be a non-empty square 2D matrix; got shape {ua.shape}."
        )
    if ub.shape != ua.shape:
        raise ValidationError(
            f"unitary_b shape {ub.shape} does not match unitary_a shape {ua.shape}."
        )
    if not np.all(np.isfinite(ua)) or not np.all(np.isfinite(ub)):
        raise ValidationError("unitary_a and unitary_b must contain only finite entries.")
    d = ua.shape[0]
    overlap = complex(np.vdot(ua, ub))
    mag = math.hypot(overlap.real, overlap.imag) / d
    fidelity = mag * mag
    phase = math.atan2(overlap.imag, overlap.real)
    return min(1.0, fidelity), phase


# SynthesisReport


@dataclass(frozen=True)
class SynthesisReport:
    """Summary metrics and fidelity verification for a synthesized Circuit."""

    method: str
    num_qubits: int
    total_gates: int
    cx_count: int
    single_qubit_count: int
    gate_counts: dict[str, int]
    process_fidelity: float | None = None
    global_phase: float | None = None
    ancilla_qubits: tuple[int, ...] = ()

    @classmethod
    def from_circuit(
        cls,
        circuit: Circuit,
        *,
        target_unitary: Any | None = None,
        method: str = "qsd",
        ancilla_qubits: Sequence[int] = (),
    ) -> SynthesisReport:
        counts: dict[str, int] = {}
        cx_count = 0
        sq_count = 0
        for op in circuit.operations:
            counts[op.name] = counts.get(op.name, 0) + 1
            if op.name == "cx":
                cx_count += 1
            elif len(op.qubits) == 1:
                sq_count += 1

        fid: float | None = None
        phase: float | None = None
        if target_unitary is not None:
            target = _validate_unitary(target_unitary, name="target_unitary")
            recon = circuit_to_unitary(circuit)
            if recon.shape == target.shape:
                fid, phase = process_fidelity(target, recon)

        return cls(
            method=method,
            num_qubits=circuit.num_qubits,
            total_gates=sum(counts.values()),
            cx_count=cx_count,
            single_qubit_count=sq_count,
            gate_counts=counts,
            process_fidelity=fid,
            global_phase=phase,
            ancilla_qubits=tuple(ancilla_qubits),
        )


# 1Q ZYZ Euler Decomposition (zero-allocation scalar formulation)


def _zyz_angles(u2: np.ndarray) -> tuple[float, float, float, float]:
    """Return (alpha, phi, theta, lam) such that u2 = exp(i*alpha) Rz(phi) Ry(theta) Rz(lam)."""
    u00 = complex(u2[0, 0])
    u01 = complex(u2[0, 1])
    u10 = complex(u2[1, 0])
    u11 = complex(u2[1, 1])

    det = u00 * u11 - u01 * u10
    alpha = 0.5 * math.atan2(det.imag, det.real)
    ca = math.cos(alpha)
    sa = -math.sin(alpha)

    s00_r = u00.real * ca - u00.imag * sa
    s00_i = u00.real * sa + u00.imag * ca
    s10_r = u10.real * ca - u10.imag * sa
    s10_i = u10.real * sa + u10.imag * ca
    s11_r = u11.real * ca - u11.imag * sa
    s11_i = u11.real * sa + u11.imag * ca

    c = math.hypot(s00_r, s00_i)
    s = math.hypot(s10_r, s10_i)

    if s <= 1e-12:
        theta = 0.0
        lam = 0.0
        phi = 2.0 * math.atan2(s11_i, s11_r)
    elif c <= 1e-12:
        theta = math.pi
        lam = 0.0
        phi = 2.0 * math.atan2(s10_i, s10_r)
    else:
        theta = 2.0 * math.atan2(s, c)
        arg11 = math.atan2(s11_i, s11_r)
        arg10 = math.atan2(s10_i, s10_r)
        phi = arg11 + arg10
        lam = arg11 - arg10

    return alpha, phi, theta, lam


def _emit_zyz(u2: np.ndarray, qubit: int, ops: list[Operation], tol: float = _PHASE_TOL) -> float:
    """Append Rz(lam), Ry(theta), Rz(phi) to ops and return global phase alpha."""
    alpha, phi, theta, lam = _zyz_angles(u2)
    if abs(lam) > tol:
        ops.append(_op("rz", (qubit,), (lam,)))
    if abs(theta) > tol:
        ops.append(_op("ry", (qubit,), (theta,)))
    if abs(phi) > tol:
        ops.append(_op("rz", (qubit,), (phi,)))
    return alpha


def euler_zyz_decompose(
    unitary_1q: Any,
    qubit: int = 0,
    *,
    atol: float = 1e-10,
) -> Circuit:
    """Decompose a single-qubit unitary U in U(2) into {rz, ry} via exact ZYZ Euler angles."""
    if (
        isinstance(atol, bool)
        or not isinstance(atol, (int, float, np.integer, np.floating))
        or not math.isfinite(float(atol))
        or float(atol) <= 0.0
    ):
        raise ValidationError(f"atol must be a finite positive float; got {atol!r}.")
    if isinstance(qubit, bool) or not isinstance(qubit, int) or qubit < 0:
        raise ValidationError(f"qubit must be a non-negative integer; got {qubit!r}.")
    u2 = _validate_unitary(unitary_1q, name="unitary_1q")
    if u2.shape != (2, 2):
        raise ValidationError(f"unitary_1q must be a 2x2 matrix; got shape {u2.shape}.")
    gate_tol = min(float(atol) * 1e-3, _PHASE_TOL)
    ops: list[Operation] = []
    alpha = _emit_zyz(u2, qubit, ops, tol=gate_tol)
    return Circuit(qubit + 1, operations=tuple(ops), global_phase=_expr(alpha))


# 2Q KAK / Cartan Decomposition in Magic Basis


@dataclass(frozen=True)
class KAKDecomposition:
    """Cartan (KAK) factors for U = exp(i*global_phase) (A_L x B_L) N(cx, cy, cz) (A_R x B_R)."""

    global_phase: float
    left_0: np.ndarray
    left_1: np.ndarray
    interaction_angles: tuple[float, float, float]
    right_0: np.ndarray
    right_1: np.ndarray


def _so4_to_su2_pair(q_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factor M @ Q @ M^H = A kron B for Q in SO(4), returning (A, B) in SU(2) in O(1)."""
    k = _MAGIC_M @ q_mat @ _MAGIC_MH
    best_norm = -1.0
    bi = 0
    bj = 0
    for i in (0, 2):
        for j in (0, 2):
            b00 = complex(k[i, j])
            b01 = complex(k[i, j + 1])
            b10 = complex(k[i + 1, j])
            b11 = complex(k[i + 1, j + 1])
            n2 = (
                b00.real * b00.real
                + b00.imag * b00.imag
                + b01.real * b01.real
                + b01.imag * b01.imag
                + b10.real * b10.real
                + b10.imag * b10.imag
                + b11.real * b11.real
                + b11.imag * b11.imag
            )
            if n2 > best_norm:
                best_norm = n2
                bi = i
                bj = j

    b00 = complex(k[bi, bj])
    b01 = complex(k[bi, bj + 1])
    b10 = complex(k[bi + 1, bj])
    b11 = complex(k[bi + 1, bj + 1])
    det_b = b00 * b11 - b01 * b10
    r_det = math.sqrt(math.hypot(det_b.real, det_b.imag))
    ang_det = 0.5 * math.atan2(det_b.imag, det_b.real)
    inv_scale = complex(math.cos(ang_det), -math.sin(ang_det)) / r_det

    bb00 = b00 * inv_scale
    bb01 = b01 * inv_scale
    bb10 = b10 * inv_scale
    bb11 = b11 * inv_scale
    b = np.array([[bb00, bb01], [bb10, bb11]], dtype=np.complex128)

    bc00 = bb00.conjugate()
    bc01 = bb01.conjugate()
    bc10 = bb10.conjugate()
    bc11 = bb11.conjugate()
    a00 = 0.5 * (bc00 * k[0, 0] + bc01 * k[0, 1] + bc10 * k[1, 0] + bc11 * k[1, 1])
    a01 = 0.5 * (bc00 * k[0, 2] + bc01 * k[0, 3] + bc10 * k[1, 2] + bc11 * k[1, 3])
    a10 = 0.5 * (bc00 * k[2, 0] + bc01 * k[2, 1] + bc10 * k[3, 0] + bc11 * k[3, 1])
    a11 = 0.5 * (bc00 * k[2, 2] + bc01 * k[2, 3] + bc10 * k[3, 2] + bc11 * k[3, 3])
    a = np.array([[a00, a01], [a10, a11]], dtype=np.complex128)
    return a, b


def _kak_factor_su4(u4: np.ndarray) -> KAKDecomposition:
    """Exact magic-basis KAK Cartan decomposition of U in U(4)."""
    det = complex(np.linalg.det(u4))
    gamma = 0.25 * math.atan2(det.imag, det.real)
    u_su4 = u4 * complex(math.cos(gamma), -math.sin(gamma))

    ub = _MAGIC_MH @ u_su4 @ _MAGIC_M
    g = ub.T @ ub
    gr = g.real
    gi = g.imag

    qr: np.ndarray | None = None
    d2: np.ndarray | None = None
    for ang in (0.371234567, 1.123456789, 2.414213562, 0.785398163, 1.912345678):
        h = math.cos(ang) * gr + math.sin(ang) * gi
        _, q_cand = np.linalg.eigh(h)
        dg = q_cand.T @ g @ q_cand
        d2_cand = dg.diagonal().copy()
        np.fill_diagonal(dg, 0.0)
        if float(np.max(np.abs(dg))) < 1e-10:
            qr = q_cand
            d2 = d2_cand
            break

    if qr is None or d2 is None:
        rng = np.random.default_rng(None)
        for _ in range(16):
            ang = float(rng.uniform(0.0, math.pi))
            h = math.cos(ang) * gr + math.sin(ang) * gi
            _, q_cand = np.linalg.eigh(h)
            dg = q_cand.T @ g @ q_cand
            d2_cand = dg.diagonal().copy()
            np.fill_diagonal(dg, 0.0)
            if float(np.max(np.abs(dg))) < 1e-10:
                qr = q_cand
                d2 = d2_cand
                break
        if qr is None or d2 is None:
            qr = q_cand
            d2 = d2_cand

    if float(np.linalg.det(qr)) < 0.0:
        qr = qr.copy()
        qr[:, 0] = -qr[:, 0]

    phi_half = 0.5 * np.angle(d2)
    d_conj = np.exp(-1j * phi_half)
    ql_complex = (ub @ qr) * d_conj[None, :]
    ql = np.ascontiguousarray(ql_complex.real)

    # Re-orthogonalize only when near-degenerate eigenvalues introduce numerical drift.
    gram_err = ql @ ql.T
    gram_err.flat[::5] -= 1.0
    if float(np.max(np.abs(gram_err))) > 1e-11:
        u_s, _, vt_s = np.linalg.svd(ql)
        ql = u_s @ vt_s

    if float(np.linalg.det(ql)) < 0.0:
        ql[:, 0] = -ql[:, 0]
        phi_half[0] += math.pi

    m_wrap = round(float(np.sum(phi_half)) / (2.0 * math.pi))
    phi_half[0] -= 2.0 * math.pi * m_wrap

    cx = 0.25 * float(phi_half[0] + phi_half[1] - phi_half[2] - phi_half[3])
    cy = 0.25 * float(-phi_half[0] + phi_half[1] - phi_half[2] + phi_half[3])
    cz = 0.25 * float(phi_half[0] - phi_half[1] - phi_half[2] + phi_half[3])

    al, bl = _so4_to_su2_pair(ql)
    ar, br = _so4_to_su2_pair(qr.T)

    # Reduce each Weyl coordinate into [-pi/4, pi/4] by absorbing exp(i * (pi/2) * P x P) = i (P x
    # P).
    half_pi = 0.5 * math.pi
    nx = round(cx / half_pi)
    if nx != 0:
        cx -= nx * half_pi
        gamma += nx * half_pi
        if nx & 1:
            al = al @ _PAULI_X
            bl = bl @ _PAULI_X

    ny = round(cy / half_pi)
    if ny != 0:
        cy -= ny * half_pi
        gamma += ny * half_pi
        if ny & 1:
            al = al @ _PAULI_Y
            bl = bl @ _PAULI_Y

    nz = round(cz / half_pi)
    if nz != 0:
        cz -= nz * half_pi
        gamma += nz * half_pi
        if nz & 1:
            al = al @ _PAULI_Z
            bl = bl @ _PAULI_Z

    return KAKDecomposition(
        global_phase=gamma,
        left_0=al,
        left_1=bl,
        interaction_angles=(cx, cy, cz),
        right_0=ar,
        right_1=br,
    )


def _emit_kak(
    u4: np.ndarray,
    q0: int,
    q1: int,
    ops: list[Operation],
    tol: float = _PHASE_TOL,
) -> float:
    """Append optimal 0/1/2/3-CNOT KAK synthesis of U in U(4) onto (q0, q1) and return
    global phase.
    """
    decomp = _kak_factor_su4(u4)
    gamma = decomp.global_phase
    al = decomp.left_0
    bl = decomp.left_1
    ar = decomp.right_0
    br = decomp.right_1
    cx, cy, cz = decomp.interaction_angles

    nz_x = abs(cx) > tol
    nz_y = abs(cy) > tol
    nz_z = abs(cz) > tol
    n_nonzero = int(nz_x) + int(nz_y) + int(nz_z)

    # 0-CNOT product gate
    if n_nonzero == 0:
        gamma += _emit_zyz(al @ ar, q0, ops, tol=tol)
        gamma += _emit_zyz(bl @ br, q1, ops, tol=tol)
        return gamma

    # 1-CNOT or 2-CNOT single-axis entangler
    if n_nonzero == 1:
        if nz_x:
            angle = cx
            al = al @ _H_MAT
            bl = bl @ _H_MAT
            ar = _H_MAT @ ar
            br = _H_MAT @ br
        elif nz_y:
            angle = cy
            al = al @ _SH_MAT
            bl = bl @ _SH_MAT
            ar = _HSDG_MAT @ ar
            br = _HSDG_MAT @ br
        else:
            angle = cz

        quarter_pi = 0.25 * math.pi
        if abs(abs(angle) - quarter_pi) <= tol:
            # 1-CNOT locally equivalent to CZ:
            # exp(-i * pi/4 * ZZ) = exp(i*pi/4) (Rz(pi/2) x Rz(pi/2)) CZ
            # exp(+i * pi/4 * ZZ) = exp(-i*pi/4) (Rz(-pi/2) x Rz(-pi/2)) CZ
            if angle < 0.0:
                al = al @ _RZ_PI_2
                bl = bl @ _RZ_PI_2_H
                gamma += quarter_pi
            else:
                al = al @ _RZ_NEG_PI_2
                bl = bl @ _RZ_NEG_PI_2_H
                gamma -= quarter_pi
            br = _H_MAT @ br
            gamma += _emit_zyz(ar, q0, ops, tol=tol)
            gamma += _emit_zyz(br, q1, ops, tol=tol)
            ops.append(_op("cx", (q0, q1)))
            gamma += _emit_zyz(al, q0, ops, tol=tol)
            gamma += _emit_zyz(bl, q1, ops, tol=tol)
            return gamma

        # 2-CNOT general ZZ(angle) = CX(q0, q1) Rz(-2*angle)_q1 CX(q0, q1)
        gamma += _emit_zyz(ar, q0, ops, tol=tol)
        gamma += _emit_zyz(br, q1, ops, tol=tol)
        ops.append(_op("cx", (q0, q1)))
        ops.append(_op("rz", (q1,), (-2.0 * angle,)))
        ops.append(_op("cx", (q0, q1)))
        gamma += _emit_zyz(al, q0, ops, tol=tol)
        gamma += _emit_zyz(bl, q1, ops, tol=tol)
        return gamma

    # Optimal 3-CNOT canonical synthesis (outer Rz(+-pi/2) fused into local gates)
    br_fused = _RZ_NEG_PI_2 @ br
    al_fused = al @ _RZ_PI_2
    half_pi = 0.5 * math.pi

    gamma += _emit_zyz(ar, q0, ops, tol=tol)
    gamma += _emit_zyz(br_fused, q1, ops, tol=tol)
    ops.append(_op("cx", (q1, q0)))
    ang_z = -2.0 * cz - half_pi
    ang_x = 2.0 * cx + half_pi
    ang_y = -2.0 * cy - half_pi
    if abs(ang_z) > tol:
        ops.append(_op("rz", (q0,), (ang_z,)))
    if abs(ang_x) > tol:
        ops.append(_op("ry", (q1,), (ang_x,)))
    ops.append(_op("cx", (q0, q1)))
    if abs(ang_y) > tol:
        ops.append(_op("ry", (q1,), (ang_y,)))
    ops.append(_op("cx", (q1, q0)))
    gamma += _emit_zyz(al_fused, q0, ops, tol=tol)
    gamma += _emit_zyz(bl, q1, ops, tol=tol)
    gamma -= 0.25 * math.pi
    return gamma


def kak_decompose(
    unitary_2q: Any,
    qubits: Sequence[int] | None = None,
    *,
    atol: float = 1e-10,
) -> Circuit:
    """Decompose an arbitrary 4x4 two-qubit unitary into {ry, rz, cx} using <= 3 CNOTs via KAK."""
    if (
        isinstance(atol, bool)
        or not isinstance(atol, (int, float, np.integer, np.floating))
        or not math.isfinite(float(atol))
        or float(atol) <= 0.0
    ):
        raise ValidationError(f"atol must be a finite positive float; got {atol!r}.")
    u4 = _validate_unitary(unitary_2q, name="unitary_2q")
    if u4.shape != (4, 4):
        raise ValidationError(f"unitary_2q must be a 4x4 matrix; got shape {u4.shape}.")

    if qubits is None:
        q0, q1 = 0, 1
        num_qubits = 2
    else:
        q_list: list[int] = []
        for q in qubits:
            if isinstance(q, bool) or not isinstance(q, int) or q < 0:
                raise ValidationError(f"Qubit indices must be non-negative integers; got {q!r}.")
            q_list.append(q)
        if len(q_list) != 2:
            raise ValidationError(f"Expected 2 qubits for 4x4 unitary; got {len(q_list)}.")
        if q_list[0] == q_list[1]:
            raise ValidationError(f"Qubit indices must be distinct; got {q_list}.")
        q0, q1 = q_list[0], q_list[1]
        num_qubits = max(q0, q1) + 1

    gate_tol = min(float(atol) * 1e-3, _PHASE_TOL)
    ops: list[Operation] = []
    phase = _emit_kak(u4, q0, q1, ops, tol=gate_tol)
    return Circuit(num_qubits, operations=tuple(ops), global_phase=_expr(phase))


# Cosine-Sine Decomposition (CSD), FWHT Multiplexed Rotations & QSD


def _csd_2x2(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy 2x2 block Cosine-Sine Decomposition of U in U(2m).

    Returns (A1, B1, theta, A2, B2) such that:
        U = diag(A1, B1) @ [[C, -S], [S, C]] @ diag(A2, B2)
    where C = diag(cos(theta/2)), S = diag(sin(theta/2)).
    """
    m = u.shape[0] // 2
    u00 = u[:m, :m]
    u01 = u[:m, m:]
    u10 = u[m:, :m]
    u11 = u[m:, m:]

    a1, c, a2 = np.linalg.svd(u00)
    c = np.clip(c, 0.0, 1.0)
    w10 = u10 @ a2.conj().T
    s_from_c = np.sqrt(np.maximum(0.0, 1.0 - c * c))
    s_from_w = np.linalg.norm(w10, axis=0)
    # Near c == 1, sqrt(1 - c^2) loses half machine precision (~1e-8); use ||w10[:, k]|| directly.
    s = np.clip(np.where(c > _INV_SQRT2, s_from_w, s_from_c), 0.0, 1.0)
    theta = 2.0 * np.arctan2(s, c)

    min_s = float(np.min(s))
    if min_s > 0.1:
        # Well-conditioned fast path: columns of w10 / s are already orthonormal to ~1e-14.
        b1 = w10 / s[None, :]
        w01 = a1.conj().T @ u01
        w11 = b1.conj().T @ u11
        b2 = (-s[:, None]) * w01 + (c[:, None]) * w11
        gram = b2 @ b2.conj().T
        gram.flat[:: m + 1] -= 1.0
        if float(np.max(np.abs(gram))) > 1e-13:
            p_mat, _, qh_mat = np.linalg.svd(b2)
            b2 = p_mat @ qh_mat
        return a1, b1, theta, a2, b2

    b1 = np.zeros((m, m), dtype=np.complex128)
    nonzero_mask = s > _SVD_TOL
    nonzero_idx = np.flatnonzero(nonzero_mask)
    zero_idx = np.flatnonzero(~nonzero_mask)

    if nonzero_idx.size > 0:
        order_nz = nonzero_idx[np.argsort(s[nonzero_idx])[::-1]]
        b1_nz = w10[:, order_nz] / s[order_nz][None, :]
        q_nz, _ = np.linalg.qr(b1_nz)
        dots = np.sum(q_nz.conj() * w10[:, order_nz], axis=0)
        mags = np.abs(dots)
        phases = np.where(mags > 0.0, dots / np.where(mags > 0.0, mags, 1.0), 1.0)
        b1[:, order_nz] = q_nz * phases[None, :]
        if zero_idx.size > 0:
            proj = -(b1[:, order_nz] @ b1[:, order_nz].conj().T)
            proj.flat[:: m + 1] += 1.0
            eigvals, eigvecs = np.linalg.eigh(proj)
            null_order = np.argsort(eigvals)[::-1][: zero_idx.size]
            b1[:, zero_idx] = eigvecs[:, null_order]
    else:
        b1 = np.eye(m, dtype=np.complex128)

    w01 = a1.conj().T @ u01
    w11 = b1.conj().T @ u11
    b2 = (-s[:, None]) * w01 + (c[:, None]) * w11
    p_mat, _, qh_mat = np.linalg.svd(b2)
    b2 = p_mat @ qh_mat

    return a1, b1, theta, a2, b2


def _unitary_diagonalize(m_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unitary eigendecomposition M = V diag(eigvals) V^H for unitary M in pure NumPy."""
    h_cos = 0.5 * (m_mat + m_mat.conj().T)
    h_sin = -0.5j * (m_mat - m_mat.conj().T)
    gammas = (
        0.371234567,
        1.123456789,
        2.414213562,
        0.785398163,
        0.193847561,
        1.732050808,
        2.718281828,
        0.577215665,
    )
    diag_vals = m_mat.diagonal().copy()
    v_mat = np.eye(m_mat.shape[0], dtype=np.complex128)
    for gamma in gammas:
        herm = math.cos(gamma) * h_cos + math.sin(gamma) * h_sin
        _, v_mat = np.linalg.eigh(herm)
        diag_m = v_mat.conj().T @ m_mat @ v_mat
        diag_vals = diag_m.diagonal().copy()
        np.fill_diagonal(diag_m, 0.0)
        if float(np.max(np.abs(diag_m))) < 1e-12:
            return diag_vals, v_mat
    rng = np.random.default_rng(None)
    for _ in range(8):
        gamma = float(rng.uniform(0.0, math.pi))
        herm = math.cos(gamma) * h_cos + math.sin(gamma) * h_sin
        _, v_mat = np.linalg.eigh(herm)
        diag_m = v_mat.conj().T @ m_mat @ v_mat
        diag_vals = diag_m.diagonal().copy()
        np.fill_diagonal(diag_m, 0.0)
        if float(np.max(np.abs(diag_m))) < 1e-12:
            return diag_vals, v_mat
    return diag_vals, v_mat


def _demultiplex(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose diag(A, B) = diag(V, V) @ diag(D, D^H) @ diag(W, W).

    Returns (V, rz_angles, W) where diag(D, D^H) is a multiplexed Rz(rz_angles).
    """
    m_mat = a @ b.conj().T
    eigvals, v_mat = _unitary_diagonalize(m_mat)
    phi = np.angle(eigvals)
    d_half = np.exp(0.5j * phi)
    w_mat = (d_half[:, None]) * (v_mat.conj().T @ b)
    # D = diag(exp(i * phi / 2)) corresponds to Rz(-phi) on the control-0/1 subspace.
    return v_mat, -phi, w_mat


def _gray_code_tables(k: int) -> tuple[np.ndarray, tuple[int, ...]]:
    return get_compute_kernel()._execution_plan(
        "synthesis-gray-code", (k,), lambda: _build_gray_code_tables(k)
    )


def _build_gray_code_tables(k: int) -> tuple[np.ndarray, tuple[int, ...]]:
    """Cached Gray-code index permutation and flipped-bit schedule for k controls."""
    n = 1 << k
    idx = np.arange(n, dtype=np.intp)
    gray = idx ^ (idx >> 1)
    # Bit position flipped between gray[i] and gray[(i + 1) % n] in MSB-first control order.
    ctrl_pos: list[int] = []
    for i in range(n - 1):
        lsb = (i + 1) & -(i + 1)
        ctrl_pos.append(k - 1 - (lsb.bit_length() - 1))
    ctrl_pos.append(0)
    gray.setflags(write=False)
    return gray, tuple(ctrl_pos)


def _fwht_gray_angles(angles: np.ndarray, k: int) -> np.ndarray:
    """O(2^k * k) in-place butterfly Walsh-Hadamard transform with Gray-code ordering."""
    n = 1 << k
    theta = np.array(angles, dtype=np.float64, copy=True)
    h = 1
    while h < n:
        view = theta.reshape(-1, 2, h)
        a = view[:, 0, :].copy()
        b = view[:, 1, :]
        view[:, 0, :] = a + b
        view[:, 1, :] = a - b
        h <<= 1
    theta *= 1.0 / n
    gray, _ = _gray_code_tables(k)
    return theta[gray]


def _emit_multiplexed_rot(
    axis: str,
    angles: np.ndarray,
    controls: tuple[int, ...],
    target: int,
    ops: list[Operation],
    tol: float = _PHASE_TOL,
) -> None:
    """Decompose uniformly controlled Ry or Rz into exactly 2^k {ry/rz, cx} via Gray-code FWHT."""
    k = len(controls)
    if k == 0:
        ang = float(angles[0])
        if abs(ang) > tol:
            ops.append(_op(axis, (target,), (ang,)))
        return

    thetas = _fwht_gray_angles(angles, k)
    _, ctrl_pos = _gray_code_tables(k)
    cx_ops = tuple(_op("cx", (c, target)) for c in controls)

    for i in range(1 << k):
        ang = float(thetas[i])
        if abs(ang) > tol:
            ops.append(_op(axis, (target,), (ang,)))
        cx_op = cx_ops[ctrl_pos[i]]
        if ops and ops[-1] == cx_op:
            ops.pop()
        else:
            ops.append(cx_op)


def _qsd_recursive(
    u: np.ndarray, qubits: tuple[int, ...], ops: list[Operation], tol: float
) -> float:
    n = len(qubits)
    if n == 1:
        return _emit_zyz(u, qubits[0], ops, tol=tol)
    if n == 2:
        return _emit_kak(u, qubits[0], qubits[1], ops, tol=tol)

    a1, b1, theta, a2, b2 = _csd_2x2(u)
    q0 = qubits[0]
    rest = qubits[1:]

    v2, rz2, w2 = _demultiplex(a2, b2)
    v1, rz1, w1 = _demultiplex(a1, b1)

    # Circuit order is right-to-left in matrix product:
    # diag(A2, B2) -> Mux-Ry(theta) -> diag(A1, B1)
    phase = 0.0
    phase += _qsd_recursive(w2, rest, ops, tol)
    _emit_multiplexed_rot("rz", rz2, rest, q0, ops, tol=tol)
    phase += _qsd_recursive(v2, rest, ops, tol)

    _emit_multiplexed_rot("ry", theta, rest, q0, ops, tol=tol)

    phase += _qsd_recursive(w1, rest, ops, tol)
    _emit_multiplexed_rot("rz", rz1, rest, q0, ops, tol=tol)
    phase += _qsd_recursive(v1, rest, ops, tol)
    return phase


def qsd_decompose(
    unitary: Any,
    qubits: Sequence[int] | None = None,
    *,
    atol: float = 1e-10,
) -> Circuit:
    """Decompose an arbitrary 2^n x 2^n unitary matrix into {ry, rz, cx} using Quantum Shannon
    Decomposition with 2Q KAK Cartan leaves and Gray-code FWHT multiplexed rotations.

    Supports n = 1, 2, 3, 4 (and general n >= 1) with MSB-first OpenQML qubit ordering.
    """
    if (
        isinstance(atol, bool)
        or not isinstance(atol, (int, float, np.integer, np.floating))
        or not math.isfinite(float(atol))
        or float(atol) <= 0.0
    ):
        raise ValidationError(f"atol must be a finite positive float; got {atol!r}.")
    u = _validate_unitary(unitary, name="unitary")
    n = int(round(math.log2(u.shape[0])))

    if qubits is None:
        q_tuple = tuple(range(n))
        num_qubits = n
    else:
        q_list: list[int] = []
        for q in qubits:
            if isinstance(q, bool) or not isinstance(q, int) or q < 0:
                raise ValidationError(f"Qubit indices must be non-negative integers; got {q!r}.")
            q_list.append(q)
        if len(q_list) != n:
            raise ValidationError(
                f"Expected {n} qubits for {u.shape[0]}x{u.shape[0]} unitary; got {len(q_list)}."
            )
        if len(set(q_list)) != n:
            raise ValidationError(f"Qubit indices must be distinct; got {q_list}.")
        q_tuple = tuple(q_list)
        num_qubits = max(q_tuple) + 1

    # Keep gate skip threshold tight so accumulated error stays far below atol.
    gate_tol = min(float(atol) * 1e-3, _PHASE_TOL)
    ops: list[Operation] = []
    phase = _qsd_recursive(u, q_tuple, ops, gate_tol)
    return Circuit(num_qubits, operations=tuple(ops), global_phase=_expr(phase))


# Fast Clifford+T / Solovay-Kitaev 1Q Synthesis (BLAS Quaternion Table & Balanced Commutator)

_C_PI_8 = math.cos(math.pi / 8.0)
_S_PI_8 = math.sin(math.pi / 8.0)

# Unit quaternion representation of SU(2): U = w*I - i*(x*X + y*Y + z*Z)
_SK_GATE_QUAT: dict[str, tuple[float, float, float, float]] = {
    "h": (0.0, _INV_SQRT2, 0.0, _INV_SQRT2),
    "t": (_C_PI_8, 0.0, 0.0, _S_PI_8),
    "tdg": (_C_PI_8, 0.0, 0.0, -_S_PI_8),
    "s": (_INV_SQRT2, 0.0, 0.0, _INV_SQRT2),
    "sdg": (_INV_SQRT2, 0.0, 0.0, -_INV_SQRT2),
    "z": (0.0, 0.0, 0.0, 1.0),
}

_SK_GATE_INV: dict[str, str] = {
    "h": "h",
    "t": "tdg",
    "tdg": "t",
    "s": "sdg",
    "sdg": "s",
    "z": "z",
}

_Z_POWER_TO_SEQ: tuple[tuple[str, ...], ...] = (
    (),
    ("t",),
    ("s",),
    ("s", "t"),
    ("z",),
    ("sdg", "tdg"),
    ("sdg",),
    ("tdg",),
)

_Z_GATE_STEP: dict[str, int] = {
    "t": 1,
    "s": 2,
    "z": 4,
    "sdg": 6,
    "tdg": 7,
}


def _su2_to_quat(u2: np.ndarray) -> tuple[float, float, float, float]:
    """Convert U in U(2) to unit quaternion (w, x, y, z) representing U / sqrt(det U) in SU(2)."""
    u00 = complex(u2[0, 0])
    u01 = complex(u2[0, 1])
    u10 = complex(u2[1, 0])
    u11 = complex(u2[1, 1])
    det = u00 * u11 - u01 * u10
    alpha = 0.5 * math.atan2(det.imag, det.real)
    ca = math.cos(alpha)
    sa = -math.sin(alpha)
    s00 = u00 * complex(ca, sa)
    s01 = u01 * complex(ca, sa)
    s10 = u10 * complex(ca, sa)
    s11 = u11 * complex(ca, sa)
    w = 0.5 * (s00.real + s11.real)
    z = 0.5 * (s11.imag - s00.imag)
    x = -0.5 * (s01.imag + s10.imag)
    y = 0.5 * (s10.real - s01.real)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm > 0.0:
        inv_n = 1.0 / norm
        return (w * inv_n, x * inv_n, y * inv_n, z * inv_n)
    return (1.0, 0.0, 0.0, 0.0)


def _quat_mul(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2,
        w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2,
    )


def _quat_conj(a: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (a[0], -a[1], -a[2], -a[3])


def _quat_frob_dist(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Exact Frobenius distance min_{s in {+1,-1}} ||U_a - s U_b||_F without cancellation."""
    d_minus = math.sqrt(
        (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2 + (a[3] - b[3]) ** 2
    )
    d_plus = math.sqrt(
        (a[0] + b[0]) ** 2 + (a[1] + b[1]) ** 2 + (a[2] + b[2]) ** 2 + (a[3] + b[3]) ** 2
    )
    return math.sqrt(2.0) * min(d_minus, d_plus)


def _quat_canon_key(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    w, x, y, z = q
    for v in (w, x, y, z):
        if abs(v) > 1e-7:
            if v < 0.0:
                w, x, y, z = -w, -x, -y, -z
            break
    return (round(w, 6), round(x, 6), round(y, 6), round(z, 6))


def _build_sk_basic_net(basis_depth: int) -> tuple[np.ndarray, tuple[tuple[str, ...], ...]]:
    return get_compute_kernel()._execution_plan(
        "synthesis-clifford-net", (basis_depth,), lambda: _generate_sk_basic_net(basis_depth)
    )


def _generate_sk_basic_net(basis_depth: int) -> tuple[np.ndarray, tuple[tuple[str, ...], ...]]:
    """Build cached C-contiguous (N, 4) float64 quaternion table for Clifford+T basic search."""
    z_quats: list[tuple[tuple[str, ...], tuple[float, float, float, float]]] = []
    for p in range(1, 8):
        seq = _Z_POWER_TO_SEQ[p]
        q = (1.0, 0.0, 0.0, 0.0)
        for g in seq:
            q = _quat_mul(_SK_GATE_QUAT[g], q)
        z_quats.append((seq, q))
    hq = _SK_GATE_QUAT["h"]

    budget = resolve_memory_budget_bytes()
    seen: set[tuple[float, float, float, float]] = set()
    quats: list[tuple[float, float, float, float]] = []
    words: list[tuple[str, ...]] = []
    used = 0

    def insert(word, q, last_h, frontier):
        nonlocal used
        key = _quat_canon_key(q)
        if key in seen:
            return
        # Charge quaternion rows, hash keys/sets, gate words, frontier
        # descriptors and the final dense search table before retention.
        cost = 512 + 8 * len(word)
        if used + cost > budget:
            raise ResourceError("Clifford+T basis search exceeds the working-memory budget.")
        used += cost
        seen.add(key)
        quats.append(q)
        words.append(word)
        frontier.append((word, q, last_h))

    frontier = []
    insert((), (1.0, 0.0, 0.0, 0.0), False, frontier)
    insert(("h",), hq, True, frontier)
    for _ in range(basis_depth):
        next_frontier = []
        for word, q, last_h in frontier:
            if not last_h:
                if word:
                    insert(word + ("h",), _quat_mul(hq, q), True, next_frontier)
                else:
                    for zseq, zq in z_quats:
                        insert(zseq, zq, False, next_frontier)
            else:
                for zseq, zq in z_quats:
                    insert(word + zseq, _quat_mul(zq, q), False, next_frontier)
        frontier = next_frontier
        if not frontier:
            break

    table = np.ascontiguousarray(quats, dtype=np.float64)
    table.setflags(write=False)
    return table, tuple(words)


def _gc_factor_quat(
    delta_q: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Closed-form balanced group commutator V W V^H W^H = Delta in SU(2) quaternion form."""
    w, x, y, z = delta_q
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    sin_half = math.hypot(x, y, z)
    if sin_half < 1e-15:
        ident = (1.0, 0.0, 0.0, 0.0)
        return ident, ident

    theta = 2.0 * math.atan2(sin_half, w)
    inv_sh = 1.0 / sin_half
    nx, ny, nz = x * inv_sh, y * inv_sh, z * inv_sh

    # Exact closed-form balanced angle: sin(phi/2) = sqrt(sin(theta/4))
    s_half_phi = math.sqrt(min(1.0, max(0.0, math.sin(0.25 * theta))))
    c_half_phi = math.sqrt(max(0.0, 1.0 - s_half_phi * s_half_phi))
    v0 = (c_half_phi, s_half_phi, 0.0, 0.0)
    w0 = (c_half_phi, 0.0, s_half_phi, 0.0)

    c0 = _quat_mul(_quat_mul(v0, w0), _quat_mul(_quat_conj(v0), _quat_conj(w0)))
    if c0[0] < 0.0:
        c0 = (-c0[0], -c0[1], -c0[2], -c0[3])
    c_sin = math.hypot(c0[1], c0[2], c0[3])
    inv_cs = 1.0 / c_sin
    ax, ay, az = c0[1] * inv_cs, c0[2] * inv_cs, c0[3] * inv_cs

    dot = ax * nx + ay * ny + az * nz
    if dot < -1.0 + 1e-12:
        ux, uy, uz = (0.0, -az, ay) if abs(ax) < 0.9 else (-az, 0.0, ax)
        inv_u = 1.0 / math.hypot(ux, uy, uz)
        s_q = (0.0, ux * inv_u, uy * inv_u, uz * inv_u)
    else:
        cx_ = ay * nz - az * ny
        cy_ = az * nx - ax * nz
        cz_ = ax * ny - ay * nx
        sw = 1.0 + dot
        inv_s = 1.0 / math.hypot(sw, cx_, cy_, cz_)
        s_q = (sw * inv_s, cx_ * inv_s, cy_ * inv_s, cz_ * inv_s)

    s_inv = _quat_conj(s_q)
    return _quat_mul(_quat_mul(s_q, v0), s_inv), _quat_mul(_quat_mul(s_q, w0), s_inv)


def _cancel_clifford_t_1q(gates: Sequence[str]) -> tuple[str, ...]:
    """O(L) stack simplification of 1Q Clifford+T words (HH = I, Z-powers mod 8)."""
    stack: list[str | int] = []  # "h" or integer Z-power in 1..7
    for g in gates:
        if g == "h":
            if stack and stack[-1] == "h":
                stack.pop()
            else:
                stack.append("h")
        else:
            step = _Z_GATE_STEP[g]
            if stack and isinstance(stack[-1], int):
                merged = (stack[-1] + step) & 7
                if merged == 0:
                    stack.pop()
                else:
                    stack[-1] = merged
            else:
                stack.append(step)

    out: list[str] = []
    for item in stack:
        if item == "h":
            out.append("h")
        else:
            out.extend(_Z_POWER_TO_SEQ[item])
    return tuple(out)


def _sk_recurse(
    target_q: tuple[float, float, float, float],
    depth: int,
    net_quats: np.ndarray,
    net_words: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str, ...], tuple[float, float, float, float]]:
    if depth == 0:
        # Vectorized Hilbert-Schmidt trace distance: |Tr(U^H V)| = 2 * |q_U . q_V| via BLAS DGEMV
        dots = np.abs(net_quats @ np.array(target_q, dtype=np.float64))
        idx = int(np.argmax(dots))
        row = net_quats[idx]
        return net_words[idx], (float(row[0]), float(row[1]), float(row[2]), float(row[3]))

    u_word, u_q = _sk_recurse(target_q, depth - 1, net_quats, net_words)
    delta_q = _quat_mul(target_q, _quat_conj(u_q))
    v_q, w_q = _gc_factor_quat(delta_q)
    v_word, v_approx = _sk_recurse(v_q, depth - 1, net_quats, net_words)
    w_word, w_approx = _sk_recurse(w_q, depth - 1, net_quats, net_words)

    w_inv = tuple(_SK_GATE_INV[g] for g in reversed(w_word))
    v_inv = tuple(_SK_GATE_INV[g] for g in reversed(v_word))
    word = _cancel_clifford_t_1q(u_word + w_inv + v_inv + w_word + v_word)
    q_approx = _quat_mul(
        _quat_mul(v_approx, w_approx),
        _quat_mul(_quat_mul(_quat_conj(v_approx), _quat_conj(w_approx)), u_q),
    )
    return word, q_approx


def _check_sk_depth(depth, name):
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise ValidationError(f"{name} must be a non-negative integer; got {depth!r}.")


def _check_sk_refinement(depth, net_quats, net_words, budget):
    # A level produces at most five subwords; reserve construction, recursive
    # intermediate word storage, final circuit metadata and BLAS search data.
    word_bound = max(map(len, net_words), default=1)
    table_bytes = net_quats.nbytes + 80 * len(net_quats) + 8 * sum(map(len, net_words))
    available = budget - table_bytes
    if available <= 0:
        raise ResourceError("Clifford+T refinement exceeds the working-memory budget.")
    for _ in range(depth):
        if word_bound > available // (5 * 256):
            raise ResourceError("Clifford+T refinement exceeds the working-memory budget.")
        word_bound *= 5
    if 256 * word_bound > available:
        raise ResourceError("Clifford+T refinement exceeds the working-memory budget.")


def _word_quaternion(word):
    q = (1.0, 0.0, 0.0, 0.0)
    for gate in word:
        q = _quat_mul(_SK_GATE_QUAT[gate], q)
    return q


def _refine_sk(target, net_quats, net_words, *, depth, epsilon, max_depth):
    budget = resolve_memory_budget_bytes()
    levels = (depth,) if depth is not None else range(max_depth + 1)
    error = math.inf
    for level in levels:
        _check_sk_refinement(level, net_quats, net_words, budget)
        word, _ = _sk_recurse(target, level, net_quats, net_words)
        if epsilon is None:
            return word
        # Check the emitted (cancelled) word, not merely the recursive approximation.
        error = _quat_frob_dist(target, _word_quaternion(word))
        if error <= epsilon:
            return word
    raise ConvergenceError(
        f"Clifford+T synthesis did not attain epsilon={epsilon:g}; "
        f"last Frobenius error={error:g}. Increase basis_depth or max_depth."
    )


def solovay_kitaev_decompose(
    unitary_1q: Any,
    *,
    depth: int | None = None,
    epsilon: float | None = None,
    basis_depth: int = 10,
    qubit: int = 0,
    max_depth: int = 5,
) -> Circuit:
    """Synthesize a 1Q unitary using a budgeted quaternion basis and refinement.

    With epsilon, return only an emitted gate word meeting the floating-point
    phase-insensitive Frobenius tolerance; otherwise raise ConvergenceError.
    max_depth controls automatic refinement. An explicit depth selects one level.
    """
    u2 = _validate_unitary(unitary_1q, name="unitary_1q")
    if u2.shape != (2, 2):
        raise ValidationError(f"unitary_1q must be a 2x2 matrix; got shape {u2.shape}.")
    if isinstance(qubit, bool) or not isinstance(qubit, int) or qubit < 0:
        raise ValidationError(f"qubit must be a non-negative integer; got {qubit!r}.")
    if isinstance(basis_depth, bool) or not isinstance(basis_depth, int) or basis_depth < 1:
        raise ValidationError(f"basis_depth must be an integer >= 1; got {basis_depth!r}.")
    if depth is not None:
        _check_sk_depth(depth, "depth")
    _check_sk_depth(max_depth, "max_depth")
    if epsilon is not None and (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float, np.integer, np.floating))
        or not math.isfinite(float(epsilon))
        or float(epsilon) <= 0.0
    ):
        raise ValidationError(f"epsilon must be a finite positive float; got {epsilon!r}.")

    net_quats, net_words = _build_sk_basic_net(basis_depth)
    target_q = _su2_to_quat(u2)
    word = _refine_sk(
        target_q,
        net_quats,
        net_words,
        depth=2 if depth is None and epsilon is None else depth,
        epsilon=None if epsilon is None else float(epsilon),
        max_depth=max_depth,
    )
    return Circuit(qubit + 1, operations=tuple(_op(g, (qubit,)) for g in word))


def _synthesize_rz_exact_circuit(k_oct_mod8: int, qubit: int) -> Circuit:
    return get_compute_kernel()._execution_plan(
        "synthesis-exact-rz",
        (k_oct_mod8, qubit),
        lambda: Circuit(
            qubit + 1,
            operations=tuple(_op(g, (qubit,)) for g in _Z_POWER_TO_SEQ[k_oct_mod8]),
        ),
    )


def _synthesize_rz_clifford_t_circuit(target, epsilon, basis_depth, qubit, max_depth):
    def build():
        word = _synthesize_rz_clifford_t_words(target, epsilon, basis_depth, max_depth)
        return Circuit(qubit + 1, operations=tuple(_op(g, (qubit,)) for g in word))

    return get_compute_kernel()._execution_plan(
        "synthesis-approximate-rz", (target, epsilon, basis_depth, qubit, max_depth), build
    )


def _synthesize_rz_clifford_t_words(target, epsilon, basis_depth, max_depth):
    def build():
        net_quats, net_words = _build_sk_basic_net(basis_depth)
        return _refine_sk(
            target, net_quats, net_words, depth=None, epsilon=epsilon, max_depth=max_depth
        )

    return get_compute_kernel().plan(
        "synthesis-rz-word", (target, epsilon, basis_depth, max_depth), build
    )


def synthesize_rz_clifford_t(
    angle: float,
    *,
    epsilon: float = 1e-2,
    basis_depth: int = 10,
    qubit: int = 0,
    max_depth: int = 5,
) -> Circuit:
    """Synthesize Rz(angle) into Clifford+T under the shared cache and accuracy budget."""
    if (
        isinstance(angle, bool)
        or not isinstance(angle, (int, float, np.integer, np.floating))
        or not math.isfinite(float(angle))
    ):
        raise ValidationError(f"angle must be a finite real number; got {angle!r}.")
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float, np.integer, np.floating))
        or not math.isfinite(float(epsilon))
        or float(epsilon) <= 0.0
    ):
        raise ValidationError(f"epsilon must be a finite positive float; got {epsilon!r}.")
    if isinstance(basis_depth, bool) or not isinstance(basis_depth, int) or basis_depth < 1:
        raise ValidationError(f"basis_depth must be an integer >= 1; got {basis_depth!r}.")
    if isinstance(qubit, bool) or not isinstance(qubit, int) or qubit < 0:
        raise ValidationError(f"qubit must be a non-negative integer; got {qubit!r}.")
    _check_sk_depth(max_depth, "max_depth")

    # libm reduces the original half-angle; taking a floating-point remainder
    # by 2*pi first can produce incorrect targets for very large finite angles.
    half = 0.5 * float(angle)
    cosine, sine = math.cos(half), math.sin(half)
    # Canonicalize the physically irrelevant SU(2) sign for cache reuse.
    if cosine < 0.0:
        cosine, sine = -cosine, -sine
    target = (cosine, 0.0, 0.0, sine)
    k_oct = round(8 * math.atan2(sine, cosine) / math.pi) & 7
    word = _Z_POWER_TO_SEQ[k_oct]
    if _quat_frob_dist(target, _word_quaternion(word)) <= min(float(epsilon), 1e-12):
        return _synthesize_rz_exact_circuit(k_oct, qubit)
    return _synthesize_rz_clifford_t_circuit(target, float(epsilon), basis_depth, qubit, max_depth)


# Multi-controlled X (decompose_mcx) and Multi-controlled U (decompose_mcu)


def _emit_toffoli(c0: int, c1: int, target: int, ops: list[Operation]) -> None:
    """Exact 6-CNOT Clifford+T Toffoli decomposition using {h, t, tdg, cx}."""
    ops.append(_op("h", (target,)))
    ops.append(_op("cx", (c1, target)))
    ops.append(_op("tdg", (target,)))
    ops.append(_op("cx", (c0, target)))
    ops.append(_op("t", (target,)))
    ops.append(_op("cx", (c1, target)))
    ops.append(_op("tdg", (target,)))
    ops.append(_op("cx", (c0, target)))
    ops.append(_op("t", (c1,)))
    ops.append(_op("t", (target,)))
    ops.append(_op("h", (target,)))
    ops.append(_op("cx", (c0, c1)))
    ops.append(_op("t", (c0,)))
    ops.append(_op("tdg", (c1,)))
    ops.append(_op("cx", (c0, c1)))


def _emit_mcx_dirty_ancillae(
    controls: tuple[int, ...],
    target: int,
    dirty_ancillae: tuple[int, ...],
    ops: list[Operation],
) -> None:
    """Barenco Lemma 7.2: C^k(X) using k-2 dirty ancillae in O(k) Toffoli gates."""
    k = len(controls)
    if k == 1:
        ops.append(_op("cx", (controls[0], target)))
        return
    if k == 2:
        _emit_toffoli(controls[0], controls[1], target, ops)
        return
    if len(dirty_ancillae) < k - 2:
        raise ValidationError(
            f"Need at least {k - 2} dirty ancillae for {k} controls; got {len(dirty_ancillae)}."
        )

    anc = dirty_ancillae[: k - 2]

    for _ in range(2):
        _emit_toffoli(controls[k - 1], anc[k - 3], target, ops)
        for i in range(k - 3, 0, -1):
            _emit_toffoli(controls[i + 1], anc[i - 1], anc[i], ops)
        _emit_toffoli(controls[0], controls[1], anc[0], ops)
        for i in range(1, k - 2):
            _emit_toffoli(controls[i + 1], anc[i - 1], anc[i], ops)


def _emit_mcx_no_ancilla(controls: tuple[int, ...], target: int, ops: list[Operation]) -> None:
    """Barenco decomposition of C^k(X) with 0 external ancillae."""
    k = len(controls)
    if k == 1:
        ops.append(_op("cx", (controls[0], target)))
        return
    if k == 2:
        _emit_toffoli(controls[0], controls[1], target, ops)
        return

    _emit_mcu_recursive(_SQRT_X, (controls[-1],), target, ops)
    if k - 1 == 2:
        _emit_toffoli(controls[0], controls[1], controls[-1], ops)
    else:
        _emit_mcx_with_dirty_ancilla(controls[:-1], controls[-1], target, ops)
    _emit_mcu_recursive(_SQRT_X_DAG, (controls[-1],), target, ops)
    if k - 1 == 2:
        _emit_toffoli(controls[0], controls[1], controls[-1], ops)
    else:
        _emit_mcx_with_dirty_ancilla(controls[:-1], controls[-1], target, ops)
    _emit_mcu_recursive(_SQRT_X, controls[:-1], target, ops)


def _emit_mcx_with_dirty_ancilla(
    controls: tuple[int, ...],
    target: int,
    ancilla: int,
    ops: list[Operation],
) -> None:
    """O(k) linear-depth C^k(X) using 1 dirty/borrowed ancilla qubit."""
    k = len(controls)
    if k == 1:
        ops.append(_op("cx", (controls[0], target)))
        return
    if k == 2:
        _emit_toffoli(controls[0], controls[1], target, ops)
        return

    k1 = (k + 1) // 2
    first = controls[:k1]
    second = controls[k1:] + (ancilla,)
    idle_for_first = controls[k1:] + (target,)
    idle_for_second = controls[:k1]

    _emit_mcx_dirty_ancillae(first, ancilla, idle_for_first, ops)
    _emit_mcx_dirty_ancillae(second, target, idle_for_second, ops)
    _emit_mcx_dirty_ancillae(first, ancilla, idle_for_first, ops)
    _emit_mcx_dirty_ancillae(second, target, idle_for_second, ops)


def _emit_cphase_recursive(
    alpha: float, controls: tuple[int, ...], ops: list[Operation], tol: float = _PHASE_TOL
) -> None:
    """Apply phase exp(i * alpha) iff all qubits in `controls` are |1>."""
    if abs(alpha) <= tol or len(controls) == 0:
        return
    if len(controls) == 1:
        ops.append(_op("p", (controls[0],), (alpha,)))
        return
    c_rest = controls[:-1]
    t = controls[-1]
    ops.append(_op("rz", (t,), (0.5 * alpha,)))
    _emit_mcx_no_ancilla(c_rest, t, ops)
    ops.append(_op("rz", (t,), (-0.5 * alpha,)))
    _emit_mcx_no_ancilla(c_rest, t, ops)
    _emit_cphase_recursive(0.5 * alpha, c_rest, ops, tol=tol)


def _emit_mcu_recursive(
    u2: np.ndarray,
    controls: tuple[int, ...],
    target: int,
    ops: list[Operation],
    tol: float = _PHASE_TOL,
) -> None:
    """Decompose C^k(U) for arbitrary U in U(2) into {h, t, tdg, rz, ry, cx}."""
    k = len(controls)
    if k == 0:
        _emit_zyz(u2, target, ops, tol=tol)
        return

    alpha, phi, theta, lam = _zyz_angles(u2)
    c_ang = 0.5 * (lam - phi)
    b_rz = -0.5 * (phi + lam)
    b_ry = -0.5 * theta
    a_ry = 0.5 * theta
    a_rz = phi

    if k == 1:
        ctrl = controls[0]
        if abs(c_ang) > tol:
            ops.append(_op("rz", (target,), (c_ang,)))
        ops.append(_op("cx", (ctrl, target)))
        if abs(b_rz) > tol:
            ops.append(_op("rz", (target,), (b_rz,)))
        if abs(b_ry) > tol:
            ops.append(_op("ry", (target,), (b_ry,)))
        ops.append(_op("cx", (ctrl, target)))
        if abs(a_ry) > tol:
            ops.append(_op("ry", (target,), (a_ry,)))
        if abs(a_rz) > tol:
            ops.append(_op("rz", (target,), (a_rz,)))
        _emit_cphase_recursive(alpha, controls, ops, tol=tol)
        return

    if abs(c_ang) > tol:
        ops.append(_op("rz", (target,), (c_ang,)))
    _emit_mcx_no_ancilla(controls, target, ops)
    if abs(b_rz) > tol:
        ops.append(_op("rz", (target,), (b_rz,)))
    if abs(b_ry) > tol:
        ops.append(_op("ry", (target,), (b_ry,)))
    _emit_mcx_no_ancilla(controls, target, ops)
    if abs(a_ry) > tol:
        ops.append(_op("ry", (target,), (a_ry,)))
    if abs(a_rz) > tol:
        ops.append(_op("rz", (target,), (a_rz,)))

    _emit_cphase_recursive(alpha, controls, ops, tol=tol)


def decompose_mcx(n_controls: int, *, ancilla: int | bool | str | None = None) -> Circuit:
    """Decompose a k-controlled X gate C^k(X) into {h, t, tdg, rz, ry, cx}.

    Args:
        n_controls: Number of control qubits (k >= 1). Controls are qubits 0..k-1, target is k.
        ancilla: None for ancilla-free decomposition; int (>= k+1) for a specific borrowed/clean
            ancilla qubit; or True / "clean" / "borrowed" to allocate qubit k+1 as ancilla.
    """
    if isinstance(n_controls, bool) or not isinstance(n_controls, int) or n_controls < 1:
        raise ValidationError(f"n_controls must be an integer >= 1; got {n_controls!r}.")

    controls = tuple(range(n_controls))
    target = n_controls
    ops: list[Operation] = []

    if ancilla is None or ancilla is False:
        _emit_mcx_no_ancilla(controls, target, ops)
        return Circuit(n_controls + 1, operations=tuple(ops))

    if isinstance(ancilla, bool) and ancilla is True:
        anc_qubit = n_controls + 1
    elif isinstance(ancilla, str):
        if ancilla.lower() not in {"clean", "borrowed", "dirty"}:
            raise ValidationError(
                f"ancilla string must be 'clean', 'borrowed', or 'dirty'; got {ancilla!r}."
            )
        anc_qubit = n_controls + 1
    elif isinstance(ancilla, int):
        if ancilla < 0 or ancilla <= target:
            raise ValidationError(
                f"ancilla qubit index must be > target ({target}); got {ancilla}."
            )
        anc_qubit = ancilla
    else:
        raise ValidationError(f"Invalid ancilla specification: {ancilla!r}.")

    _emit_mcx_with_dirty_ancilla(controls, target, anc_qubit, ops)
    num_qubits = max(n_controls + 1, anc_qubit + 1)
    return Circuit(num_qubits, operations=tuple(ops))


def decompose_mcu(unitary_1q: Any, n_controls: int) -> Circuit:
    """Decompose a k-controlled single-qubit unitary C^k(U) into {h, t, tdg, rz, ry, cx}."""
    u = _validate_unitary(unitary_1q, name="unitary_1q")
    if u.shape != (2, 2):
        raise ValidationError(f"unitary_1q must be a 2x2 matrix; got shape {u.shape}.")
    if isinstance(n_controls, bool) or not isinstance(n_controls, int) or n_controls < 0:
        raise ValidationError(f"n_controls must be an integer >= 0; got {n_controls!r}.")

    controls = tuple(range(n_controls))
    target = n_controls
    ops: list[Operation] = []
    if n_controls == 0:
        phase = _emit_zyz(u, target, ops)
        return Circuit(
            1,
            operations=tuple(ops),
            global_phase=_expr(phase) if abs(phase) > _PHASE_TOL else None,
        )
    _emit_mcu_recursive(u, controls, target, ops)
    return Circuit(n_controls + 1, operations=tuple(ops))


# Pauli Exponential Synthesis


def synthesize_pauli_exponential(pauli_string: str, angle: float) -> Circuit:
    """Synthesize exp(-i * (angle / 2) * P) into H/S/Sdg + CX ladder + RZ(angle) + inverse."""
    if not isinstance(pauli_string, str) or len(pauli_string) == 0:
        raise ValidationError("pauli_string must be a non-empty string of 'I', 'X', 'Y', 'Z'.")
    paulis = pauli_string.upper()
    invalid = set(paulis) - {"I", "X", "Y", "Z"}
    if invalid:
        raise ValidationError(f"pauli_string contains invalid characters: {sorted(invalid)}.")

    if (
        isinstance(angle, bool)
        or not isinstance(angle, (int, float))
        or not math.isfinite(float(angle))
    ):
        raise ValidationError(f"angle must be a finite real number; got {angle!r}.")
    theta = float(angle)

    n = len(paulis)
    active = [(i, p) for i, p in enumerate(paulis) if p != "I"]
    if not active:
        return Circuit(n, global_phase=_expr(-0.5 * theta))

    ops: list[Operation] = []
    for q, p in active:
        if p == "X":
            ops.append(_op("h", (q,)))
        elif p == "Y":
            ops.append(_op("sdg", (q,)))
            ops.append(_op("h", (q,)))

    active_qubits = [q for q, _ in active]
    for i in range(len(active_qubits) - 1):
        ops.append(_op("cx", (active_qubits[i], active_qubits[i + 1])))

    ops.append(_op("rz", (active_qubits[-1],), (theta,)))

    for i in range(len(active_qubits) - 2, -1, -1):
        ops.append(_op("cx", (active_qubits[i], active_qubits[i + 1])))

    for q, p in active:
        if p == "X":
            ops.append(_op("h", (q,)))
        elif p == "Y":
            ops.append(_op("h", (q,)))
            ops.append(_op("s", (q,)))

    return Circuit(n, operations=tuple(ops))


# Cross-Framework Gate Equivalence Registry (35+ gates, 6 dialects)


@dataclass(frozen=True)
class GateMappingSpec:
    """Semantic specification of a quantum gate across frameworks."""

    canonical_name: str
    num_qubits: int
    num_params: int
    dialect_names: Mapping[str, str]
    param_conventions: Mapping[str, str] = field(default_factory=dict)
    global_phase_offsets: Mapping[str, str] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class GateTranslation:
    """Result of translating a gate and its parameters between two framework dialects."""

    name: str
    params: tuple[float, ...]
    source_dialect: str
    target_dialect: str
    canonical_name: str
    num_qubits: int
    global_phase_shift: float = 0.0
    notes: str = ""


_ParamFn = Callable[[tuple[float, ...]], tuple[tuple[float, ...], float]]


def _identity_param(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    return params, 0.0


def _pi_pow_to_rad_halfphase(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """Convert Cirq *PowGate(exponent=t) -> standard exp(-i*theta/2*G): theta = pi*t, phase =
    +pi*t/2.
    """
    t = params[0]
    return (math.pi * t,), 0.5 * math.pi * t


def _rad_to_pi_pow_halfphase(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """Convert standard exp(-i*theta/2*G) -> Cirq *PowGate(exponent=t): t = theta/pi, phase =
    -theta/2.
    """
    theta = params[0]
    return (theta / math.pi,), -0.5 * theta


def _pi_pow_to_rad_nophase(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """Convert Cirq ZPowGate/CZPowGate(exponent=t) -> diag(1, e^{i*lam}): lam = pi*t, phase = 0."""
    return (math.pi * params[0],), 0.0


def _rad_to_pi_pow_nophase(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """Convert diag(1, e^{i*lam}) -> Cirq ZPowGate/CZPowGate(exponent=t): t = lam/pi, phase = 0."""
    return (params[0] / math.pi,), 0.0


def _u_to_qasm3_u(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """Qiskit/OpenQML u(theta, phi, lam) -> OpenQASM3 U(theta, phi, lam) (differs by
    exp(i*(phi+lam)/2)).
    """
    theta, phi, lam = params
    return (theta, phi, lam), 0.5 * (phi + lam)


def _qasm3_u_to_u(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    theta, phi, lam = params
    return (theta, phi, lam), -0.5 * (phi + lam)


def _negate_phase(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    "PennyLane GlobalPhase(phi) = exp(-i*phi) vs OpenQML/Qiskit global_phase(phi) = exp(+i*phi)."
    return (-params[0],), 0.0


def _phased_x_from_cirq(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """Cirq PhasedXPowGate(phase_exponent, exponent) -> r(theta=pi*exp, phi=pi*phase_exp)."""
    phase_exp, exp = params
    return (math.pi * exp, math.pi * phase_exp), 0.5 * math.pi * exp


def _phased_x_to_cirq(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    theta, phi = params
    return (phi / math.pi, theta / math.pi), -0.5 * theta


def _u_to_cirq_phased_xz(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """OpenQML/Qiskit u(theta, phi, lam) -> Cirq PhasedXZGate(x_exp, z_exp, axis_phase_exp)."""
    theta, phi, lam = params
    return (theta / math.pi, (phi + lam) / math.pi, -lam / math.pi + 0.5), -0.5 * theta


def _cirq_phased_xz_to_u(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """Cirq PhasedXZGate(x_exp, z_exp, axis_phase_exp) -> OpenQML u(theta, phi, lam)."""
    x_exp, z_exp, axis_phase_exp = params
    theta = math.pi * x_exp
    lam = math.pi * (0.5 - axis_phase_exp)
    phi = math.pi * z_exp - lam
    return (theta, phi, lam), 0.5 * theta


def _r_to_pennylane_rot(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """OpenQML/Qiskit r(theta, phi) -> PennyLane Rot(pi/2 - phi, theta, phi - pi/2)."""
    theta, phi = params
    return (math.pi / 2.0 - phi, theta, phi - math.pi / 2.0), 0.0


def _pennylane_rot_to_r(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """PennyLane Rot(phi, theta, omega) -> r(theta, phi) when phi + omega == 0 (mod 2*pi)."""
    phi_pl, theta_pl, omega_pl = params
    if abs(math.remainder(phi_pl + omega_pl, 2.0 * math.pi)) > 1e-12:
        raise ValidationError(
            "PennyLane Rot(phi, theta, omega) maps directly to r(theta, phi) only when "
            f"phi + omega == 0 (mod 2*pi); got phi={phi_pl!r}, omega={omega_pl!r}."
        )
    return (theta_pl, omega_pl + math.pi / 2.0), 0.0


def _xx_plus_yy_to_pennylane(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """
    xx_plus_yy(theta, beta) -> PennyLane SingleExcitation(phi) when beta == +/-pi/2 (mod 2*pi).
    """
    theta, beta = params
    beta_rem = math.remainder(beta, 2.0 * math.pi)
    if abs(beta_rem - math.pi / 2.0) <= 1e-12:
        return (-theta,), 0.0
    if abs(beta_rem + math.pi / 2.0) <= 1e-12:
        return (theta,), 0.0
    raise ValidationError(
        "xx_plus_yy(theta, beta) maps directly to PennyLane SingleExcitation(phi) only when "
        f"beta == +/-pi/2 (mod 2*pi); got beta={beta!r}."
    )


def _pennylane_to_xx_plus_yy(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """PennyLane SingleExcitation(phi) -> xx_plus_yy(-phi, pi/2)."""
    return (-params[0], math.pi / 2.0), 0.0


def _xx_plus_yy_to_cirq(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """xx_plus_yy(theta, beta) -> Cirq Givens(-theta/2) when beta == +/-pi/2 (mod 2*pi)."""
    theta, beta = params
    beta_rem = math.remainder(beta, 2.0 * math.pi)
    if abs(beta_rem - math.pi / 2.0) <= 1e-12:
        return (-0.5 * theta,), 0.0
    if abs(beta_rem + math.pi / 2.0) <= 1e-12:
        return (0.5 * theta,), 0.0
    raise ValidationError(
        "xx_plus_yy(theta, beta) maps directly to Cirq Givens(angle) only when "
        f"beta == +/-pi/2 (mod 2*pi); got beta={beta!r}."
    )


def _cirq_to_xx_plus_yy(params: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
    """Cirq Givens(angle) -> xx_plus_yy(-2 * angle, pi/2)."""
    return (-2.0 * params[0], math.pi / 2.0), 0.0


class GateEquivalenceRegistry:
    "Registry of 40+ cross-framework quantum gates and semantic parameter/phase alignment rules."

    def __init__(self) -> None:
        self._specs: dict[str, GateMappingSpec] = {}
        self._lookup: dict[str, str] = {}
        self._to_canonical: dict[tuple[str, str], _ParamFn] = {}
        self._from_canonical: dict[tuple[str, str], _ParamFn] = {}
        self._dialect_num_params: dict[tuple[str, str], int] = {}
        self._register_builtin_gates()

    @property
    def supported_dialects(self) -> tuple[str, ...]:
        extra = getattr(self, "_custom_dialects", ())
        return SUPPORTED_DIALECTS + tuple(extra)

    def register_dialect(self, name: str) -> None:
        """Register an additional hardware or framework dialect name at runtime."""
        if not isinstance(name, str) or not name.strip():
            raise ValidationError("Dialect name must be a non-empty string.")
        norm = name.strip().lower()
        extra = list(getattr(self, "_custom_dialects", ()))
        if norm not in SUPPORTED_DIALECTS and norm not in extra:
            extra.append(norm)
            self._custom_dialects = tuple(extra)

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        return name.strip().lower() in self._lookup

    def list_gates(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def get_spec(self, name: str) -> GateMappingSpec:
        if not isinstance(name, str) or not name.strip():
            raise ValidationError("Gate name must be a non-empty string.")
        key = self._lookup.get(name.strip().lower())
        if key is None:
            raise ValidationError(f"Unknown gate '{name}' in GateEquivalenceRegistry.")
        return self._specs[key]

    def register(
        self,
        spec: GateMappingSpec,
        *,
        to_canonical: Mapping[str, _ParamFn] | None = None,
        from_canonical: Mapping[str, _ParamFn] | None = None,
        dialect_num_params: Mapping[str, int] | None = None,
    ) -> None:
        canon = spec.canonical_name.lower()
        self._specs[canon] = spec
        self._lookup[canon] = canon
        for dialect_key, d_name in spec.dialect_names.items():
            self.register_dialect(dialect_key)
            self._lookup[d_name.lower()] = canon
        for alias in spec.aliases:
            self._lookup[alias.lower()] = canon
        if to_canonical:
            for d, fn in to_canonical.items():
                self._to_canonical[(canon, d.strip().lower())] = fn
        if from_canonical:
            for d, fn in from_canonical.items():
                self._from_canonical[(canon, d.strip().lower())] = fn
        if dialect_num_params:
            for d, count in dialect_num_params.items():
                self._dialect_num_params[(canon, d.strip().lower())] = count

    def translate_gate(
        self,
        name: str,
        params: Sequence[float] = (),
        source_dialect: str = "openqml",
        target_dialect: str = "qiskit",
    ) -> GateTranslation:
        if not isinstance(source_dialect, str):
            raise ValidationError(
                f"source_dialect must be a string; got {type(source_dialect).__name__}."
            )
        if not isinstance(target_dialect, str):
            raise ValidationError(
                f"target_dialect must be a string; got {type(target_dialect).__name__}."
            )
        src = source_dialect.strip().lower()
        dst = target_dialect.strip().lower()
        known = self.supported_dialects
        if src not in known:
            raise ValidationError(
                f"Unsupported source_dialect '{source_dialect}'. Must be one of {known}."
            )
        if dst not in known:
            raise ValidationError(
                f"Unsupported target_dialect '{target_dialect}'. Must be one of {known}."
            )

        spec = self.get_spec(name)
        canon = spec.canonical_name.lower()

        if isinstance(params, (str, bytes, Mapping)):
            raise ValidationError("params must be a sequence of finite real numbers.")
        try:
            raw_params = list(params)
        except TypeError as exc:
            raise ValidationError("params must be a sequence of finite real numbers.") from exc
        validated_params: list[float] = []
        for p in raw_params:
            if isinstance(p, bool) or not isinstance(p, (int, float, np.integer, np.floating)):
                raise ValidationError(f"Gate parameter must be a finite real number; got {p!r}.")
            val = float(p)
            if not math.isfinite(val):
                raise ValidationError(f"Gate parameter must be finite; got {p!r}.")
            validated_params.append(val)
        p_tuple = tuple(validated_params)
        expected_params = self._dialect_num_params.get((canon, src), spec.num_params)
        if len(p_tuple) != expected_params:
            raise ValidationError(
                f"Gate '{spec.canonical_name}' in dialect '{src}' expects {expected_params} "
                f"parameters; got {len(p_tuple)}."
            )

        if dst not in spec.dialect_names:
            raise ValidationError(
                f"Gate '{spec.canonical_name}' has no direct mapping in "
                f"target_dialect '{target_dialect}'."
            )

        # Convert source -> canonical -> target, accumulating global phase shift
        to_fn = self._to_canonical.get((canon, src), _identity_param)
        from_fn = self._from_canonical.get((canon, dst), _identity_param)

        # Also handle alias-based Cirq PowGate if user passed e.g. ZPowGate with
        # source_dialect="cirq"
        if src == "cirq" and name.strip().lower() == "zpowgate" and canon == "rz":
            to_fn = _pi_pow_to_rad_halfphase
        if dst == "cirq" and name.strip().lower() == "zpowgate" and canon == "rz":
            from_fn = _rad_to_pi_pow_halfphase

        canon_params, phase1 = to_fn(p_tuple)
        target_params, phase2 = from_fn(canon_params)
        total_phase = phase1 + phase2

        return GateTranslation(
            name=spec.dialect_names[dst],
            params=target_params,
            source_dialect=src,
            target_dialect=dst,
            canonical_name=spec.canonical_name,
            num_qubits=spec.num_qubits,
            global_phase_shift=total_phase,
            notes=spec.notes,
        )

    def _reg_simple(
        self,
        canon: str,
        nq: int,
        np_: int,
        names: Mapping[str, str],
        *,
        aliases: tuple[str, ...] = (),
        notes: str = "",
    ) -> None:
        self.register(
            GateMappingSpec(
                canonical_name=canon,
                num_qubits=nq,
                num_params=np_,
                dialect_names=dict(names),
                param_conventions={d: "radians" if np_ > 0 else "none" for d in names},
                global_phase_offsets={d: "0" for d in names},
                aliases=aliases,
                notes=notes,
            )
        )

    def _register_builtin_gates(self) -> None:
        def all6(n, q2=None, q3=None, qk=None, cq=None, pl=None):
            return {
                "openqml": n,
                "openqasm2": q2 or n,
                "openqasm3": q3 or n,
                "qiskit": qk or n,
                "cirq": cq or n,
                "pennylane": pl or n.upper(),
            }

        # Fixed 1-qubit gates (11)
        self._reg_simple("id", 1, 0, all6("id", cq="I", pl="Identity"), aliases=("i", "identity"))
        self._reg_simple("x", 1, 0, all6("x", cq="X", pl="PauliX"), aliases=("paulix", "not"))
        self._reg_simple("y", 1, 0, all6("y", cq="Y", pl="PauliY"), aliases=("pauliy",))
        self._reg_simple("z", 1, 0, all6("z", cq="Z", pl="PauliZ"), aliases=("pauliz",))
        self._reg_simple("h", 1, 0, all6("h", cq="H", pl="Hadamard"), aliases=("hadamard",))
        self._reg_simple("s", 1, 0, all6("s", cq="S", pl="S"))
        self._reg_simple("sdg", 1, 0, all6("sdg", cq="S**-1", pl="adjoint(S)"))
        self._reg_simple("t", 1, 0, all6("t", cq="T", pl="T"))
        self._reg_simple("tdg", 1, 0, all6("tdg", cq="T**-1", pl="adjoint(T)"))
        self._reg_simple("sx", 1, 0, all6("sx", q2="sx", q3="sx", cq="XPowGate(0.5)", pl="SX"))
        self._reg_simple(
            "sxdg", 1, 0, all6("sxdg", q2="sxdg", q3="sxdg", cq="XPowGate(-0.5)", pl="adjoint(SX)")
        )

        # Fixed 2-qubit & 3-qubit gates (9)
        self._reg_simple("cx", 2, 0, all6("cx", cq="CNOT", pl="CNOT"), aliases=("cnot",))
        self._reg_simple("cy", 2, 0, all6("cy", cq="ControlledGate(Y)", pl="CY"))
        self._reg_simple("cz", 2, 0, all6("cz", cq="CZ", pl="CZ"))
        self._reg_simple("ch", 2, 0, all6("ch", cq="ControlledGate(H)", pl="CH"))
        self._reg_simple("swap", 2, 0, all6("swap", cq="SWAP", pl="SWAP"))
        self._reg_simple("iswap", 2, 0, all6("iswap", cq="ISWAP", pl="ISWAP"))
        self._reg_simple("ecr", 2, 0, all6("ecr", cq="ECR", pl="ECR"))
        self._reg_simple("csx", 2, 0, all6("csx", cq="ControlledGate(XPowGate(0.5))", pl="CSX"))
        self._reg_simple("dcx", 2, 0, all6("dcx", cq="DCX", pl="DCX"))
        self._reg_simple(
            "ccx", 3, 0, all6("ccx", cq="CCNOT", pl="Toffoli"), aliases=("toffoli", "ccnot")
        )
        self._reg_simple("cswap", 3, 0, all6("cswap", cq="CSWAP", pl="CSWAP"), aliases=("fredkin",))

        # Parametric 1-qubit gates (7)
        self.register(
            GateMappingSpec(
                canonical_name="rx",
                num_qubits=1,
                num_params=1,
                dialect_names=all6("rx", cq="rx", pl="RX"),
                param_conventions={
                    d: "theta (radians) in exp(-i*theta/2*X)" for d in SUPPORTED_DIALECTS
                },
                global_phase_offsets={d: "0" for d in SUPPORTED_DIALECTS},
                notes="Cirq XPowGate(t) corresponds to exp(i*pi*t/2) * rx(pi*t).",
            )
        )
        self.register(
            GateMappingSpec(
                canonical_name="ry",
                num_qubits=1,
                num_params=1,
                dialect_names=all6("ry", cq="ry", pl="RY"),
                param_conventions={
                    d: "theta (radians) in exp(-i*theta/2*Y)" for d in SUPPORTED_DIALECTS
                },
                global_phase_offsets={d: "0" for d in SUPPORTED_DIALECTS},
                notes="Cirq YPowGate(t) corresponds to exp(i*pi*t/2) * ry(pi*t).",
            )
        )
        self.register(
            GateMappingSpec(
                canonical_name="rz",
                num_qubits=1,
                num_params=1,
                dialect_names=all6("rz", cq="rz", pl="RZ"),
                param_conventions={
                    d: "theta (radians) in exp(-i*theta/2*Z)" for d in SUPPORTED_DIALECTS
                },
                global_phase_offsets={d: "0" for d in SUPPORTED_DIALECTS},
                notes=(
                    "Cirq ZPowGate(t) differs by global phase exp(i*pi*t/2) relative to rz(pi*t)."
                ),
            )
        )
        self.register(
            GateMappingSpec(
                canonical_name="p",
                num_qubits=1,
                num_params=1,
                dialect_names={
                    "openqml": "p",
                    "openqasm2": "u1",
                    "openqasm3": "p",
                    "qiskit": "p",
                    "cirq": "ZPowGate",
                    "pennylane": "PhaseShift",
                },
                param_conventions={
                    "openqml": "lambda (radians) in diag(1, exp(i*lambda))",
                    "openqasm2": "lambda (radians) in u1(lambda)",
                    "openqasm3": "lambda (radians) in p(lambda)",
                    "qiskit": "lambda (radians) in p(lambda)",
                    "cirq": (
                        "exponent t in ZPowGate(exponent=t) = diag(1, exp(i*pi*t)), t = lambda/pi"
                    ),
                    "pennylane": "phi (radians) in PhaseShift(phi)",
                },
                global_phase_offsets={d: "0" for d in SUPPORTED_DIALECTS},
                aliases=("u1", "phaseshift", "zpowgate"),
                notes=(
                    "Exact diagonal phase gate diag(1, exp(i*lam)); Cirq ZPowGate uses "
                    "exponent=lam/pi."
                ),
            ),
            to_canonical={"cirq": _pi_pow_to_rad_nophase},
            from_canonical={"cirq": _rad_to_pi_pow_nophase},
        )
        self.register(
            GateMappingSpec(
                canonical_name="u",
                num_qubits=1,
                num_params=3,
                dialect_names={
                    "openqml": "u",
                    "openqasm2": "u3",
                    "openqasm3": "U",
                    "qiskit": "u",
                    "cirq": "PhasedXZGate",
                    "pennylane": "U3",
                },
                param_conventions={
                    "openqml": (
                        "(theta, phi, lam) in [[cos(t/2), -e^{i*lam}sin(t/2)], "
                        "[e^{i*phi}sin(t/2), e^{i(phi+lam)}cos(t/2)]]"
                    ),
                    "openqasm2": "(theta, phi, lam) in u3(theta, phi, lam)",
                    "openqasm3": (
                        "(theta, phi, lam) in U(theta, phi, lam) = rz(phi) ry(theta) rz(lam)"
                    ),
                    "qiskit": "(theta, phi, lam) in u(theta, phi, lam)",
                    "pennylane": "(theta, phi, lam) in U3(theta, phi, lam)",
                },
                global_phase_offsets={
                    "openqml": "0",
                    "openqasm2": "0",
                    "openqasm3": "(phi + lam) / 2",
                    "qiskit": "0",
                    "pennylane": "0",
                },
                aliases=("u3",),
                notes=(
                    "OpenQASM 3 built-in U(theta, phi, lam) differs from Qiskit u / "
                    "OpenQASM2 u3 by exp(i*(phi+lam)/2)."
                ),
            ),
            to_canonical={"openqasm3": _qasm3_u_to_u, "cirq": _cirq_phased_xz_to_u},
            from_canonical={"openqasm3": _u_to_qasm3_u, "cirq": _u_to_cirq_phased_xz},
        )
        self._reg_simple(
            "u2",
            1,
            2,
            {
                "openqml": "u2",
                "openqasm2": "u2",
                "openqasm3": "u2",
                "qiskit": "u2",
                "pennylane": "U2",
            },
            notes="Equivalent to u(pi/2, phi, lam).",
        )
        self.register(
            GateMappingSpec(
                canonical_name="r",
                num_qubits=1,
                num_params=2,
                dialect_names={
                    "openqml": "r",
                    "openqasm2": "r",
                    "openqasm3": "r",
                    "qiskit": "r",
                    "cirq": "PhasedXPowGate",
                    "pennylane": "Rot",
                },
                param_conventions={
                    "openqml": "(theta, phi) in exp(-i*theta/2*(cos(phi)X + sin(phi)Y))",
                    "cirq": "(phase_exponent=phi/pi, exponent=theta/pi)",
                },
                global_phase_offsets={"cirq": "pi * exponent / 2"},
                aliases=("phasedxpowgate",),
            ),
            to_canonical={"cirq": _phased_x_from_cirq, "pennylane": _pennylane_rot_to_r},
            from_canonical={"cirq": _phased_x_to_cirq, "pennylane": _r_to_pennylane_rot},
            dialect_num_params={"pennylane": 3},
        )

        # Parametric 2-qubit & global-phase gates (12+)
        self.register(
            GateMappingSpec(
                canonical_name="rxx",
                num_qubits=2,
                num_params=1,
                dialect_names={
                    "openqml": "rxx",
                    "openqasm2": "rxx",
                    "openqasm3": "rxx",
                    "qiskit": "rxx",
                    "cirq": "XXPowGate",
                    "pennylane": "IsingXX",
                },
                param_conventions={
                    "openqml": "theta (radians) in exp(-i*theta/2 * X@X)",
                    "cirq": "exponent t = theta/pi in XX**t",
                    "pennylane": "phi (radians) in IsingXX(phi)",
                },
                global_phase_offsets={"cirq": "pi * t / 2"},
                aliases=("xxpowgate", "isingxx"),
            ),
            to_canonical={"cirq": _pi_pow_to_rad_halfphase},
            from_canonical={"cirq": _rad_to_pi_pow_halfphase},
        )
        self.register(
            GateMappingSpec(
                canonical_name="ryy",
                num_qubits=2,
                num_params=1,
                dialect_names={
                    "openqml": "ryy",
                    "openqasm2": "ryy",
                    "openqasm3": "ryy",
                    "qiskit": "ryy",
                    "cirq": "YYPowGate",
                    "pennylane": "IsingYY",
                },
                param_conventions={
                    "openqml": "theta (radians) in exp(-i*theta/2 * Y@Y)",
                    "cirq": "exponent t = theta/pi in YY**t",
                    "pennylane": "phi (radians) in IsingYY(phi)",
                },
                global_phase_offsets={"cirq": "pi * t / 2"},
                aliases=("yypowgate", "isingyy"),
            ),
            to_canonical={"cirq": _pi_pow_to_rad_halfphase},
            from_canonical={"cirq": _rad_to_pi_pow_halfphase},
        )
        self.register(
            GateMappingSpec(
                canonical_name="rzz",
                num_qubits=2,
                num_params=1,
                dialect_names={
                    "openqml": "rzz",
                    "openqasm2": "rzz",
                    "openqasm3": "rzz",
                    "qiskit": "rzz",
                    "cirq": "ZZPowGate",
                    "pennylane": "IsingZZ",
                },
                param_conventions={
                    "openqml": "theta (radians) in exp(-i*theta/2 * Z@Z)",
                    "qiskit": "theta (radians) in RZZGate(theta)",
                    "cirq": "exponent t = theta/pi in ZZPowGate(exponent=t)",
                    "pennylane": "phi (radians) in IsingZZ(phi)",
                },
                global_phase_offsets={"cirq": "pi * t / 2"},
                aliases=("zzpowgate", "isingzz"),
                notes=(
                    "Cirq ZZPowGate(t) = diag(1, e^{i*pi*t}, e^{i*pi*t}, 1) = "
                    "exp(i*pi*t/2) * rzz(pi*t)."
                ),
            ),
            to_canonical={"cirq": _pi_pow_to_rad_halfphase},
            from_canonical={"cirq": _rad_to_pi_pow_halfphase},
        )
        self.register(
            GateMappingSpec(
                canonical_name="cp",
                num_qubits=2,
                num_params=1,
                dialect_names={
                    "openqml": "cp",
                    "openqasm2": "cu1",
                    "openqasm3": "cp",
                    "qiskit": "cp",
                    "cirq": "CZPowGate",
                    "pennylane": "ControlledPhaseShift",
                },
                param_conventions={"cirq": "exponent t = lam/pi in CZPowGate(exponent=t)"},
                global_phase_offsets={d: "0" for d in SUPPORTED_DIALECTS},
                aliases=("cu1", "cphase", "czpowgate", "controlledphaseshift"),
            ),
            to_canonical={"cirq": _pi_pow_to_rad_nophase},
            from_canonical={"cirq": _rad_to_pi_pow_nophase},
        )
        self._reg_simple("crx", 2, 1, all6("crx", cq="ControlledGate(rx)", pl="CRX"))
        self._reg_simple("cry", 2, 1, all6("cry", cq="ControlledGate(ry)", pl="CRY"))
        self._reg_simple("crz", 2, 1, all6("crz", cq="ControlledGate(rz)", pl="CRZ"))
        self._reg_simple(
            "cu", 2, 4, all6("cu", q2="cu3", q3="cu", cq="ControlledGate(U)", pl="ControlledU")
        )
        self.register(
            GateMappingSpec(
                canonical_name="xx_plus_yy",
                num_qubits=2,
                num_params=2,
                dialect_names=all6(
                    "xx_plus_yy", qk="xx_plus_yy", cq="Givens", pl="SingleExcitation"
                ),
                param_conventions={
                    "openqml": (
                        "(theta, beta) in exp(-i*theta/2 * (cos(beta)(XX+YY) + sin(beta)(YX-XY))/2)"
                    ),
                    "openqasm2": "(theta, beta) radians",
                    "openqasm3": "(theta, beta) radians",
                    "qiskit": "(theta, beta) radians in XXPlusYYGate(theta, beta)",
                    "cirq": "angle = theta/2 in Givens(angle) (beta == +/-pi/2)",
                    "pennylane": "phi = theta in SingleExcitation(phi) (beta == +/-pi/2)",
                },
                global_phase_offsets={d: "0" for d in SUPPORTED_DIALECTS},
                notes=(
                    "Direct mapping to PennyLane SingleExcitation(phi) and Cirq Givens(theta/2) "
                    "requires beta == +/-pi/2 (mod 2*pi)."
                ),
            ),
            to_canonical={"pennylane": _pennylane_to_xx_plus_yy, "cirq": _cirq_to_xx_plus_yy},
            from_canonical={"pennylane": _xx_plus_yy_to_pennylane, "cirq": _xx_plus_yy_to_cirq},
            dialect_num_params={"pennylane": 1, "cirq": 1},
        )
        self._reg_simple(
            "fsim",
            2,
            2,
            all6("fsim", qk="fsim", cq="FSimGate", pl="FSimGate"),
            aliases=("fsimgate",),
        )
        self._reg_simple("syc", 2, 0, all6("syc", cq="SYC", pl="Sycamore"))
        self.register(
            GateMappingSpec(
                canonical_name="global_phase",
                num_qubits=0,
                num_params=1,
                dialect_names={
                    "openqml": "global_phase",
                    "openqasm2": "gphase",
                    "openqasm3": "gphase",
                    "qiskit": "GlobalPhaseGate",
                    "cirq": "GlobalPhaseGate",
                    "pennylane": "GlobalPhase",
                },
                param_conventions={
                    "openqml": "phi in exp(+i*phi)",
                    "pennylane": "phi in exp(-i*phi) (negated sign convention)",
                },
                aliases=("gphase", "globalphasegate", "globalphase"),
                notes=(
                    "PennyLane GlobalPhase(phi) applies exp(-i*phi) while "
                    "OpenQML/Qiskit/OpenQASM3 apply exp(+i*phi)."
                ),
            ),
            to_canonical={"pennylane": _negate_phase},
            from_canonical={"pennylane": _negate_phase},
        )


__all__ = [
    "GateEquivalenceRegistry",
    "GateMappingSpec",
    "GateTranslation",
    "KAKDecomposition",
    "SUPPORTED_DIALECTS",
    "SynthesisReport",
    "circuit_to_unitary",
    "decompose_mcu",
    "decompose_mcx",
    "euler_zyz_decompose",
    "kak_decompose",
    "process_fidelity",
    "qsd_decompose",
    "solovay_kitaev_decompose",
    "synthesize_pauli_exponential",
    "synthesize_rz_clifford_t",
]
