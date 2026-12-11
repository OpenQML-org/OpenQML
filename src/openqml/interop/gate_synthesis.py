"""Universal quantum gate synthesis, multi-controlled decomposition, and cross-framework gate
semantics.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import ValidationError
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


# Internal pure-NumPy linear algebra & unitary simulation helpers


def _expr(value: float) -> Expression:
    return Expression(constant=float(value))


def _op(name: str, qubits: tuple[int, ...], params: tuple[float, ...] = ()) -> Operation:
    return Operation(name=name, qubits=qubits, params=tuple(_expr(p) for p in params))


def _validate_unitary(matrix: Any, *, name: str = "unitary", atol: float = 1e-6) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.complex128)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValidationError(f"{name} must be a square 2D matrix; got shape {arr.shape}.")
    d = arr.shape[0]
    if d < 2 or (d & (d - 1)) != 0:
        raise ValidationError(f"{name} dimension must be a power of 2 (>= 2); got {d}.")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} contains non-finite entries.")
    ident = np.eye(d, dtype=np.complex128)
    err = float(np.linalg.norm(arr @ arr.conj().T - ident, ord="fro"))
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
        inv = 1.0 / math.sqrt(2.0)
        return np.array([[inv, inv], [inv, -inv]], dtype=np.complex128)
    if name == "s":
        return np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
    if name == "sdg":
        return np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)
    if name == "t":
        return np.array([[1.0, 0.0], [0.0, np.exp(1j * math.pi / 4.0)]], dtype=np.complex128)
    if name == "tdg":
        return np.array([[1.0, 0.0], [0.0, np.exp(-1j * math.pi / 4.0)]], dtype=np.complex128)
    if name == "sx":
        return 0.5 * np.array([[1.0 + 1j, 1.0 - 1j], [1.0 - 1j, 1.0 + 1j]], dtype=np.complex128)
    if name == "sxdg":
        return 0.5 * np.array([[1.0 - 1j, 1.0 + 1j], [1.0 + 1j, 1.0 - 1j]], dtype=np.complex128)
    if name == "rx":
        t = params[0] / 2.0
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
    if name == "ry":
        t = params[0] / 2.0
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if name == "rz":
        t = params[0] / 2.0
        return np.array([[np.exp(-1j * t), 0.0], [0.0, np.exp(1j * t)]], dtype=np.complex128)
    if name == "p":
        return np.array([[1.0, 0.0], [0.0, np.exp(1j * params[0])]], dtype=np.complex128)
    if name == "u":
        theta, phi, lam = params
        c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
        return np.array(
            [
                [c, -np.exp(1j * lam) * s],
                [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
            ],
            dtype=np.complex128,
        )
    raise ValidationError(f"Unsupported 1Q gate '{name}' in unitary reconstruction.")


def circuit_to_unitary(circuit: Circuit) -> np.ndarray:
    """Reconstruct the full 2^n x 2^n unitary matrix of a unitary OpenQML Circuit (MSB-first)."""
    if not isinstance(circuit, Circuit):
        raise ValidationError(f"Expected Circuit; got {type(circuit).__name__}.")
    if circuit.parameters:
        raise ValidationError(
            f"circuit_to_unitary requires bound numeric parameters; got unbound "
            f"{sorted(circuit.parameters)}."
        )
    n = circuit.num_qubits
    dim = 1 << n
    state = np.eye(dim, dtype=np.complex128).reshape((2,) * n + (dim,))

    gp = (
        float(circuit.global_phase.evaluate({}))
        if hasattr(circuit.global_phase, "evaluate")
        else 0.0
    )
    if abs(gp) > 0.0:
        state = state * np.exp(1j * gp)

    from ..sim.dense import _numpy_gate_matrix

    for op in circuit.operations:
        if op.name == "barrier":
            continue
        if op.blocks or op.kraus is not None or op.name in {"measure", "reset", "classical_set"}:
            raise ValidationError(
                f"Non-unitary operation '{op.name}' is not supported in unitary reconstruction."
            )
        k = len(op.qubits)
        if k == 0:
            raise ValidationError(
                f"Unsupported 0-qubit gate '{op.name}' in unitary reconstruction."
            )
        if op.name == "unitary":
            if op.matrix is None:
                raise ValidationError("Unitary operation is missing its matrix.")
            mat = np.asarray(op.matrix, dtype=np.complex128)
        else:
            params = tuple(float(p.evaluate({})) for p in op.params)
            mat = np.asarray(_numpy_gate_matrix(op.name, params, op.matrix), dtype=np.complex128)
        expected_dim = 1 << k
        if mat.shape != (expected_dim, expected_dim):
            raise ValidationError(
                f"Gate '{op.name}' on {k} qubit(s) has matrix shape {mat.shape}, "
                f"expected {(expected_dim, expected_dim)}."
            )
        mat_tensor = mat.reshape((2,) * (2 * k))
        state = np.tensordot(mat_tensor, state, axes=(list(range(k, 2 * k)), list(op.qubits)))
        state = np.moveaxis(state, list(range(k)), list(op.qubits))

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
    overlap = np.trace(ua.conj().T @ ub)
    fidelity = float(np.abs(overlap / d) ** 2)
    phase = float(np.angle(overlap))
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


# 1Q ZYZ Decomposition & Quantum Shannon Decomposition (QSD)


def _zyz_angles(u2: np.ndarray) -> tuple[float, float, float, float]:
    """Return (alpha, phi, theta, lam) such that u2 = exp(i*alpha) Rz(phi) Ry(theta) Rz(lam)."""
    det = np.linalg.det(u2)
    alpha = 0.5 * float(np.angle(det))
    su = u2 * np.exp(-1j * alpha)

    c = float(np.abs(su[0, 0]))
    s = float(np.abs(su[1, 0]))
    theta = 2.0 * math.atan2(s, c)

    if s <= 1e-12:
        theta = 0.0
        lam = 0.0
        phi = 2.0 * float(np.angle(su[1, 1]))
    elif c <= 1e-12:
        theta = math.pi
        lam = 0.0
        phi = 2.0 * float(np.angle(su[1, 0]))
    else:
        arg11 = float(np.angle(su[1, 1]))
        arg10 = float(np.angle(su[1, 0]))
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
    # Near c == 1, sqrt(1 - c^2) loses half the machine precision (~1e-8); use ||w10[:, k]||
    # directly.
    s = np.clip(np.where(c > 0.7071067811865476, s_from_w, s_from_c), 0.0, 1.0)
    theta = 2.0 * np.arctan2(s, c)

    b1 = np.zeros((m, m), dtype=np.complex128)
    nonzero_idx = sorted(
        (k for k in range(m) if s[k] > _SVD_TOL),
        key=lambda k: float(s[k]),
        reverse=True,
    )
    zero_idx = [k for k in range(m) if s[k] <= _SVD_TOL]

    for k in nonzero_idx:
        b1[:, k] = w10[:, k] / s[k]

    if nonzero_idx:
        q_nz, _ = np.linalg.qr(b1[:, nonzero_idx])
        b1[:, nonzero_idx] = q_nz
        for k in nonzero_idx:
            dot = np.vdot(b1[:, k], w10[:, k])
            if np.abs(dot) > 0.0:
                b1[:, k] *= dot / np.abs(dot)
        if zero_idx:
            proj = np.eye(m, dtype=np.complex128) - b1[:, nonzero_idx] @ b1[:, nonzero_idx].conj().T
            eigvals, eigvecs = np.linalg.eigh(proj)
            order = np.argsort(eigvals)[::-1][: len(zero_idx)]
            b1[:, zero_idx] = eigvecs[:, order]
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
    diag_m = m_mat
    v_mat = np.eye(m_mat.shape[0], dtype=np.complex128)
    for gamma in gammas:
        herm = math.cos(gamma) * h_cos + math.sin(gamma) * h_sin
        _, v_mat = np.linalg.eigh(herm)
        diag_m = v_mat.conj().T @ m_mat @ v_mat
        off_diag = diag_m - np.diag(np.diag(diag_m))
        if np.max(np.abs(off_diag)) < 1e-10:
            return np.diag(diag_m), v_mat
    rng = np.random.default_rng(0)
    for _ in range(8):
        gamma = float(rng.uniform(0.0, math.pi))
        herm = math.cos(gamma) * h_cos + math.sin(gamma) * h_sin
        _, v_mat = np.linalg.eigh(herm)
        diag_m = v_mat.conj().T @ m_mat @ v_mat
        off_diag = diag_m - np.diag(np.diag(diag_m))
        if np.max(np.abs(off_diag)) < 1e-10:
            return np.diag(diag_m), v_mat
    return np.diag(diag_m), v_mat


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


def _emit_multiplexed_rot(
    axis: str,
    angles: np.ndarray,
    controls: tuple[int, ...],
    target: int,
    ops: list[Operation],
    tol: float = _PHASE_TOL,
) -> None:
    """Recursively decompose uniformly controlled Ry or Rz into {ry/rz, cx}."""
    if len(controls) == 0:
        ang = float(angles[0])
        if abs(ang) > tol:
            ops.append(_op(axis, (target,), (ang,)))
        return

    half = len(angles) // 2
    a0 = angles[:half]
    a1 = angles[half:]
    beta_plus = 0.5 * (a0 + a1)
    beta_minus = 0.5 * (a0 - a1)

    c0 = controls[0]
    rest = controls[1:]

    _emit_multiplexed_rot(axis, beta_plus, rest, target, ops, tol=tol)
    ops.append(_op("cx", (c0, target)))
    _emit_multiplexed_rot(axis, beta_minus, rest, target, ops, tol=tol)
    ops.append(_op("cx", (c0, target)))


def _qsd_recursive(
    u: np.ndarray, qubits: tuple[int, ...], ops: list[Operation], tol: float
) -> None:
    n = len(qubits)
    if n == 1:
        _emit_zyz(u, qubits[0], ops, tol=tol)
        return

    a1, b1, theta, a2, b2 = _csd_2x2(u)
    q0 = qubits[0]
    rest = qubits[1:]

    v2, rz2, w2 = _demultiplex(a2, b2)
    v1, rz1, w1 = _demultiplex(a1, b1)

    # Circuit order is right-to-left in matrix product:
    # diag(A2, B2) -> Mux-Ry(theta) -> diag(A1, B1)
    _qsd_recursive(w2, rest, ops, tol)
    _emit_multiplexed_rot("rz", rz2, rest, q0, ops, tol=tol)
    _qsd_recursive(v2, rest, ops, tol)

    _emit_multiplexed_rot("ry", theta, rest, q0, ops, tol=tol)

    _qsd_recursive(w1, rest, ops, tol)
    _emit_multiplexed_rot("rz", rz1, rest, q0, ops, tol=tol)
    _qsd_recursive(v1, rest, ops, tol)


def qsd_decompose(
    unitary: Any,
    qubits: Sequence[int] | None = None,
    *,
    atol: float = 1e-10,
) -> Circuit:
    """Decompose an arbitrary 2^n x 2^n unitary matrix into {ry, rz, cx} using Quantum Shannon
    Decomposition.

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
    gate_tol = min(float(atol) * 1e-3, 1e-13)
    ops: list[Operation] = []
    _qsd_recursive(u, q_tuple, ops, gate_tol)
    return Circuit(num_qubits, operations=tuple(ops))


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

    # V-chain with dirty ancillae:
    # anc[i] holds intermediate parity/AND flips; 2 passes (compute/uncompute) cancel dirty state.
    anc = dirty_ancillae[: k - 2]

    def _ladder() -> None:
        _emit_toffoli(controls[k - 1], anc[k - 3], target, ops)
        for i in range(k - 3, 0, -1):
            _emit_toffoli(controls[i + 1], anc[i - 1], anc[i], ops)
        _emit_toffoli(controls[0], controls[1], anc[0], ops)
        for i in range(1, k - 2):
            _emit_toffoli(controls[i + 1], anc[i - 1], anc[i], ops)

    _ladder()
    # Second pass without the final target? No, Lemma 7.2 repeats the inner ladder:
    # Let's do the exact symmetric dirty-ancilla V-chain:
    # Pass 1: Toffoli(c_{k-1}, a_{k-3}, target), then uncompute-like cascade down and up,
    # Pass 2: repeat to restore dirty ancillae.
    # Actually:
    #   T(c_{k-1}, a_{k-3}, target)
    #   for i = k-3 .. 1: T(c_{i+1}, a_{i-1}, a_i)
    #   T(c_0, c_1, a_0)
    #   for i = 1 .. k-3: T(c_{i+1}, a_{i-1}, a_i)
    #   T(c_{k-1}, a_{k-3}, target)
    #   for i = k-3 .. 1: T(c_{i+1}, a_{i-1}, a_i)
    #   T(c_0, c_1, a_0)
    #   for i = 1 .. k-3: T(c_{i+1}, a_{i-1}, a_i)
    # Wait: let's verify! In _ladder() above, we did T(..., target) once; we need the second T(...,
    # target) + inner uncompute!
    _emit_toffoli(controls[k - 1], anc[k - 3], target, ops)
    for i in range(k - 3, 0, -1):
        _emit_toffoli(controls[i + 1], anc[i - 1], anc[i], ops)
    _emit_toffoli(controls[0], controls[1], anc[0], ops)
    for i in range(1, k - 2):
        _emit_toffoli(controls[i + 1], anc[i - 1], anc[i], ops)


def _emit_controlled_1q_su2(
    u2_su2: np.ndarray,
    control: int,
    target: int,
    ops: list[Operation],
    tol: float = _PHASE_TOL,
) -> None:
    """Exact controlled-V for V in SU(2) using {ry, rz, cx}."""
    _, phi, theta, lam = _zyz_angles(u2_su2)
    c_ang = 0.5 * (lam - phi)
    b_rz = -0.5 * (phi + lam)
    b_ry = -0.5 * theta
    a_ry = 0.5 * theta
    a_rz = phi

    if abs(c_ang) > tol:
        ops.append(_op("rz", (target,), (c_ang,)))
    ops.append(_op("cx", (control, target)))
    if abs(b_rz) > tol:
        ops.append(_op("rz", (target,), (b_rz,)))
    if abs(b_ry) > tol:
        ops.append(_op("ry", (target,), (b_ry,)))
    ops.append(_op("cx", (control, target)))
    if abs(a_ry) > tol:
        ops.append(_op("ry", (target,), (a_ry,)))
    if abs(a_rz) > tol:
        ops.append(_op("rz", (target,), (a_rz,)))


def _emit_mcx_no_ancilla(controls: tuple[int, ...], target: int, ops: list[Operation]) -> None:
    """Barenco decomposition of C^k(X) with 0 external ancillae."""
    k = len(controls)
    if k == 1:
        ops.append(_op("cx", (controls[0], target)))
        return
    if k == 2:
        _emit_toffoli(controls[0], controls[1], target, ops)
        return

    # For k >= 3 without extra ancillae, Barenco Lemma 7.5:
    # Use V = sqrt(X) = H S H (note V^2 = X exactly, det(V) = i -> e^{i pi/4} SU(2)).
    # Actually, to avoid tracking phase on V in C^k(X) where X has det=-1,
    # note that C^k(X) = C^k(i * (-i X))? No, X^2 = I, and V = [[(1+i)/2, (1-i)/2], [(1-i)/2,
    # (1+i)/2]]
    # satisfies V^2 = X EXACTLY (with global phase 1)!
    # When we decompose C(V) we MUST preserve V's global phase e^{i pi/4} on control=1!
    # Wait: C(e^{i pi/4} SU2) = P(pi/4) on control * C(SU2)!
    # Even simpler: Barenco Lemma 7.1/7.5 with exact phase-preserving C(V) and C(V^H):
    v_mat = 0.5 * np.array([[1.0 + 1j, 1.0 - 1j], [1.0 - 1j, 1.0 + 1j]], dtype=np.complex128)
    _emit_mcu_recursive(v_mat, (controls[-1],), target, ops)
    # Now C^{k-1}(X) on controls[:-1] -> controls[-1] has `target` as a dirty ancilla!
    if k - 1 == 2:
        _emit_toffoli(controls[0], controls[1], controls[-1], ops)
    else:
        _emit_mcx_with_dirty_ancilla(controls[:-1], controls[-1], target, ops)
    _emit_mcu_recursive(v_mat.conj().T, (controls[-1],), target, ops)
    if k - 1 == 2:
        _emit_toffoli(controls[0], controls[1], controls[-1], ops)
    else:
        _emit_mcx_with_dirty_ancilla(controls[:-1], controls[-1], target, ops)
    _emit_mcu_recursive(v_mat, controls[:-1], target, ops)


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

    # Split controls into two halves so each half has >= m - 2 idle qubits for Lemma 7.2.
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
        # P(alpha) = exp(i * alpha / 2) * Rz(alpha)
        ops.append(_op("rz", (controls[0],), (alpha,)))
        return
    # C^{k-1}(P(alpha)) on controls[:-1] -> controls[-1]:
    # P(alpha) = exp(i*alpha/2) Rz(alpha), so apply:
    #   C^{k-1}(Rz(alpha)) on (controls[:-1], controls[-1])
    #   and C^{k-2}(P(alpha/2)) on controls[:-1]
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

    det = np.linalg.det(u2)
    alpha = 0.5 * float(np.angle(det))
    su = u2 * np.exp(-1j * alpha)

    if k == 1:
        _emit_controlled_1q_su2(su, controls[0], target, ops, tol=tol)
        _emit_cphase_recursive(alpha, controls, ops, tol=tol)
        return

    _, phi, theta, lam = _zyz_angles(su)
    c_ang = 0.5 * (lam - phi)
    b_rz = -0.5 * (phi + lam)
    b_ry = -0.5 * theta
    a_ry = 0.5 * theta
    a_rz = phi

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
    # Basis transformation: map X -> Z via H, Y -> Z via Sdg + H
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

    # Inverse basis transformation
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
        return SUPPORTED_DIALECTS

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
        for d_name in spec.dialect_names.values():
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
        if src not in SUPPORTED_DIALECTS:
            raise ValidationError(
                f"Unsupported source_dialect '{source_dialect}'. Must be one of "
                f"{SUPPORTED_DIALECTS}."
            )
        if dst not in SUPPORTED_DIALECTS:
            raise ValidationError(
                f"Unsupported target_dialect '{target_dialect}'. Must be one of "
                f"{SUPPORTED_DIALECTS}."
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
    "SUPPORTED_DIALECTS",
    "SynthesisReport",
    "circuit_to_unitary",
    "decompose_mcu",
    "decompose_mcx",
    "process_fidelity",
    "qsd_decompose",
    "synthesize_pauli_exponential",
]
