"""OpenQASM 3.1 Gate-Modifier Lowering (inv, pow, ctrl, negctrl) & Unified Cross-Framework
Pipeline.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .._math import as_ir_circuit
from ..compute.kernel import check_qubit_memory_budget
from ..errors import ValidationError
from ..ir.core import CHANNEL_GATES, LOOP_OPERATIONS, UNITARY_GATES, Circuit, Operation
from ..ir.parameters import Expression
from ..ir.zx_opt import optimize_zx
from ..sim.dense import _numpy_gate_matrix
from .qir import export_qir
from .scheduling import dynamical_decoupling
from .semantic_diff import SemanticDiffReport, semantic_diff
from .transpile import BackendTarget, transpile

ModifierKind = Literal["inv", "pow", "ctrl", "negctrl"]
ExportTarget = Literal["qiskit", "pennylane", "cirq", "openqasm3", "qir"]

_NON_UNITARY_OPS: frozenset[str] = (
    frozenset(CHANNEL_GATES)
    | frozenset(LOOP_OPERATIONS)
    | frozenset({"measure", "reset", "if_else", "classical_set", "index_error"})
)


@dataclass(frozen=True)
class GateModifier:
    """OpenQASM 3.1 gate modifier (inv @, pow(k) @, ctrl(m) @, negctrl(m) @)."""

    kind: ModifierKind
    exponent: float | None = None
    num_controls: int = 1


def _op_unitary(op: Operation) -> np.ndarray:
    if op.name not in UNITARY_GATES or op.condition is not None:
        raise ValidationError(f"Operation {op.name!r} does not have a local unitary matrix.")
    check_qubit_memory_budget(
        len(op.qubits),
        exponent_scale=2,
        itemsize=16,
        copies=4,
        label="Local gate matrix",
    )
    return _numpy_gate_matrix(op.name, [p.evaluate({}) for p in op.params], op.matrix)


def _emit_controlled_matrix(
    controls: Sequence[int], targets: Sequence[int], matrix: np.ndarray
) -> list[Operation]:
    """Exact controlled local unitary in the original target wire order."""
    wires = tuple(controls) + tuple(targets)
    if len(set(wires)) != len(wires):
        raise ValidationError("Control and target wires must be distinct.")
    # The portable IR stores an explicit local matrix, including its Python payload.
    # Preflight before construction and unitary validation, not after allocation.
    check_qubit_memory_budget(
        len(wires),
        exponent_scale=2,
        itemsize=16,
        copies=8,
        label="Controlled local gate matrix",
    )
    dim = 1 << len(targets)
    controlled = np.eye(1 << len(wires), dtype=np.complex128)
    controlled[-dim:, -dim:] = matrix
    return [Operation("unitary", wires, matrix=controlled)]


def zyz_decompose(u: np.ndarray, *, atol: float = 1e-12) -> tuple[float, float, float, float]:
    """Exact ZYZ decomposition u = exp(i alpha) RZ(beta) RY(gamma) RZ(delta) with SU(2) sign
    check.
    """
    U = np.asarray(u, dtype=np.complex128)
    if U.shape != (2, 2) or not np.all(np.isfinite(U)):
        raise ValidationError("zyz_decompose requires a finite (2, 2) unitary matrix.")
    if float(np.linalg.norm(U.conj().T @ U - np.eye(2), ord="fro")) > 1e-8:
        raise ValidationError("zyz_decompose requires a unitary (2, 2) matrix.")
    det = np.linalg.det(U)
    alpha = 0.5 * float(np.angle(det))
    V = U * np.exp(-1.0j * alpha)  # V in SU(2)
    a, b = V[0, 0], V[1, 0]
    gamma = 2.0 * float(math.atan2(abs(b), abs(a)))
    if abs(b) <= atol:
        gamma = 0.0
        delta = 0.0
        beta = 2.0 * float(np.angle(V[1, 1]))
    elif abs(a) <= atol:
        gamma = math.pi
        delta = 0.0
        beta = 2.0 * float(np.angle(V[1, 0]))
    else:
        phi_sum = float(np.angle(V[1, 1]))
        phi_diff = float(np.angle(V[1, 0]))
        beta = phi_sum + phi_diff
        delta = phi_sum - phi_diff

    # Verify SU(2) sign cover (+/- V) and adjust alpha by pi if needed
    def _rz(ang: float) -> np.ndarray:
        return np.diag([np.exp(-0.5j * ang), np.exp(0.5j * ang)])

    def _ry(ang: float) -> np.ndarray:
        c, s = math.cos(0.5 * ang), math.sin(0.5 * ang)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)

    rec = np.exp(1.0j * alpha) * (_rz(beta) @ _ry(gamma) @ _rz(delta))
    if float(np.linalg.norm(U - rec, ord="fro")) > 1.0:
        alpha = float(math.remainder(alpha + math.pi, 2.0 * math.pi))
    return alpha, float(beta), float(gamma), float(delta)


def unitary_power(u: np.ndarray, k: float, *, atol: float = 1e-12) -> np.ndarray:
    """Principal matrix power U^k on branch (-pi, pi] for arbitrary unitary U in U(2^n)."""
    if (
        isinstance(k, bool)
        or not isinstance(k, (int, float, np.floating, np.integer))
        or not math.isfinite(float(k))
    ):
        raise ValidationError(f"Exponent k must be finite; got {k!r}.")
    U = np.asarray(u, dtype=np.complex128)
    if U.ndim != 2 or U.shape[0] == 0 or U.shape[1] != U.shape[0]:
        raise ValidationError("u must be a non-empty square unitary matrix.")
    d = U.shape[0]
    if not np.all(np.isfinite(U)):
        raise ValidationError("Matrix u must contain only finite values.")
    if float(np.linalg.norm(U.conj().T @ U - np.eye(d), ord="fro")) > 1e-8:
        raise ValidationError("Matrix u is not unitary.")
    if abs(k) <= atol:
        return np.eye(d, dtype=np.complex128)
    if abs(k - 1.0) <= atol:
        return U.copy()
    if abs(k + 1.0) <= atol:
        return U.conj().T.copy()

    # Eigendecomposition of normal (unitary) matrix: project eigenvalues onto unit circle
    evals, evecs = np.linalg.eig(U)
    # Re-orthogonalize eigenvectors via QR for degenerate spectra
    if float(np.linalg.norm(evecs.conj().T @ evecs - np.eye(d), ord="fro")) > 1e-10:
        # Use polar / Gram-Schmidt within eigenspaces via Schur-like QR
        evecs, _ = np.linalg.qr(evecs)
    phases = np.angle(evals)  # principal branch (-pi, pi]
    # Snap branch-cut noise (-1 - 0j or -1 - 1e-17j -> -pi) onto +pi
    phases = np.where(phases <= -math.pi + 1e-12, math.pi, phases)
    powered = np.exp(1.0j * float(k) * phases)
    return (evecs * powered[None, :]) @ evecs.conj().T


def _emit_ctrl_1q_unitary(
    ctrl: int, tgt: int, U: np.ndarray, *, atol: float = 1e-12
) -> list[Operation]:
    """Exact ctrl(1) @ U lowering via ZYZ: ctrl(U) = (P(alpha) x I)(I x A) CX (I x B) CX (I x C)."""
    alpha, beta, gamma, delta = zyz_decompose(U, atol=atol)
    U_arr = np.asarray(U, dtype=np.complex128)
    if (
        abs(U_arr[0, 1]) <= atol
        and abs(U_arr[1, 0]) <= atol
        and abs(U_arr[0, 0] - U_arr[1, 1]) <= atol
    ):
        phase = float(math.remainder(float(np.angle(U_arr[0, 0])), 2.0 * math.pi))
        return [Operation("p", (ctrl,), (phase,))] if abs(phase) > atol else []
    ops: list[Operation] = []
    # Circuit order (rightmost matrix applied first): C -> CX -> B -> CX -> A -> P(alpha)
    c_ang = 0.5 * (delta - beta)
    if abs(c_ang) > atol:
        ops.append(Operation("rz", (tgt,), (c_ang,)))
    ops.append(Operation("cx", (ctrl, tgt)))
    b_z = -0.5 * (delta + beta)
    if abs(b_z) > atol:
        ops.append(Operation("rz", (tgt,), (b_z,)))
    if abs(gamma) > atol:
        ops.append(Operation("ry", (tgt,), (-0.5 * gamma,)))
    ops.append(Operation("cx", (ctrl, tgt)))
    if abs(gamma) > atol:
        ops.append(Operation("ry", (tgt,), (0.5 * gamma,)))
    if abs(beta) > atol:
        ops.append(Operation("rz", (tgt,), (beta,)))
    if abs(alpha) > atol:
        ops.append(Operation("p", (ctrl,), (alpha,)))
    return ops


def _emit_multi_ctrl_1q_unitary(
    ctrls: Sequence[int], tgt: int, U: np.ndarray, *, atol: float = 1e-12
) -> list[Operation]:
    """Ancilla-free Gray-code synthesis of C^m(U) for U in U(2) using Boolean Fourier identity."""
    m = len(ctrls)
    if m == 0:
        alpha, beta, gamma, delta = zyz_decompose(U, atol=atol)
        ops: list[Operation] = []
        if abs(delta) > atol:
            ops.append(Operation("rz", (tgt,), (delta,)))
        if abs(gamma) > atol:
            ops.append(Operation("ry", (tgt,), (gamma,)))
        if abs(beta) > atol:
            ops.append(Operation("rz", (tgt,), (beta,)))
        return ops
    if m == 1:
        return _emit_ctrl_1q_unitary(ctrls[0], tgt, U, atol=atol)
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        m,
        exponent_scale=1,
        itemsize=64,
        copies=4,
        label="Ancilla-free multi-control synthesis",
    )

    # V = U^{1 / 2^{m-1}}, V_inv = V^dag; traverse 2^m - 1 non-empty Gray-code subsets
    V = unitary_power(U, 1.0 / (1 << (m - 1)), atol=atol)
    V_inv = V.conj().T
    ops = []
    for mask in range(1, 1 << m):
        wires = [ctrls[b] for b in range(m) if (mask >> b) & 1]
        rep = wires[-1]
        for w in wires[:-1]:
            ops.append(Operation("cx", (w, rep)))
        mat = V if (len(wires) & 1) == 1 else V_inv
        ops.extend(_emit_ctrl_1q_unitary(rep, tgt, mat, atol=atol))
        for w in reversed(wires[:-1]):
            ops.append(Operation("cx", (w, rep)))
    return ops


class GateModifierLowerer:
    """Lower OpenQASM 3.1 gate modifiers (inv, pow, ctrl, negctrl) to standard OpenQML IR."""

    def __init__(self, *, atol: float = 1e-12) -> None:
        self.atol = float(atol)

    def lower_operation(
        self,
        op: Operation,
        modifiers: Sequence[GateModifier],
        *,
        control_wires: Sequence[int] = (),
    ) -> list[Operation]:
        """Lower a modifier stack M_1 @ ... @ M_r @ op (applied right-to-left) to standard IR."""
        if (
            op.name in _NON_UNITARY_OPS
            or op.name == "barrier"
            or op.kraus is not None
            or op.condition is not None
        ):
            raise ValidationError(
                f"Gate modifiers cannot be applied to non-unitary operation {op.name!r}."
            )
        # Fold inv and pow into effective exponent k and collect control polarities (1=ctrl,
        # 0=negctrl)
        eff_pow = 1.0
        polarities: list[int] = []
        for mod in reversed(modifiers):
            if mod.kind == "inv":
                eff_pow = -eff_pow
            elif mod.kind == "pow":
                if (
                    mod.exponent is None
                    or isinstance(mod.exponent, bool)
                    or not math.isfinite(float(mod.exponent))
                ):
                    raise ValidationError("pow modifier requires a finite exponent.")
                eff_pow *= float(mod.exponent)
            elif mod.kind == "ctrl":
                if int(mod.num_controls) < 1:
                    raise ValidationError("ctrl modifier requires num_controls >= 1.")
                polarities.extend([1] * int(mod.num_controls))
            elif mod.kind == "negctrl":
                if int(mod.num_controls) < 1:
                    raise ValidationError("negctrl modifier requires num_controls >= 1.")
                polarities.extend([0] * int(mod.num_controls))
            else:
                raise ValidationError(f"Unsupported modifier kind {mod.kind!r}.")

        # Reverse polarities so outermost modifier controls align with control_wires[0..]
        polarities.reverse()
        if len(polarities) != len(control_wires):
            raise ValidationError(
                f"Expected {len(polarities)} control_wires, got {len(control_wires)}."
            )
        if any(isinstance(w, bool) or not isinstance(w, int) or w < 0 for w in control_wires):
            raise ValidationError("control_wires must be non-negative integers.")
        if len(set(control_wires)) != len(control_wires):
            raise ValidationError(f"Duplicate wire in control_wires: {tuple(control_wires)}.")
        if set(control_wires).intersection(op.qubits):
            raise ValidationError(
                f"control_wires {tuple(control_wires)} cannot overlap target qubits {op.qubits}."
            )
        if abs(eff_pow) <= self.atol:
            return []

        U = unitary_power(_op_unitary(op), eff_pow, atol=self.atol)
        if not polarities:
            return [Operation("unitary", op.qubits, matrix=U)]

        pre_x = [
            Operation("x", (w,))
            for w, pol in zip(control_wires, polarities, strict=False)
            if pol == 0
        ]
        if len(op.qubits) == 1:
            core = _emit_multi_ctrl_1q_unitary(control_wires, op.qubits[0], U, atol=self.atol)
        else:
            core = _emit_controlled_matrix(control_wires, op.qubits, U)
        return pre_x + core + pre_x

    def lower_circuit(
        self,
        circuit: Circuit,
        modifiers: Sequence[GateModifier],
        *,
        control_wires: Sequence[int] = (),
    ) -> Circuit:
        """Apply a modifier stack to an entire Circuit (handling circuit reversal for inv/negative
        pow).
        """
        eff_pow = 1.0
        polarities: list[int] = []
        for mod in reversed(modifiers):
            if mod.kind == "inv":
                eff_pow = -eff_pow
            elif mod.kind == "pow":
                if (
                    mod.exponent is None
                    or isinstance(mod.exponent, bool)
                    or not math.isfinite(float(mod.exponent))
                ):
                    raise ValidationError("pow modifier requires a finite exponent.")
                eff_pow *= float(mod.exponent)
            elif mod.kind == "ctrl":
                if int(mod.num_controls) < 1:
                    raise ValidationError("ctrl modifier requires num_controls >= 1.")
                polarities.extend([1] * int(mod.num_controls))
            elif mod.kind == "negctrl":
                if int(mod.num_controls) < 1:
                    raise ValidationError("negctrl modifier requires num_controls >= 1.")
                polarities.extend([0] * int(mod.num_controls))
            else:
                raise ValidationError(f"Unsupported modifier kind {mod.kind!r}.")
        polarities.reverse()
        if len(polarities) != len(control_wires):
            raise ValidationError("control_wires length does not match total control modifiers.")
        if any(isinstance(w, bool) or not isinstance(w, int) or w < 0 for w in control_wires):
            raise ValidationError("control_wires must be non-negative integers.")
        if len(set(control_wires)) != len(control_wires):
            raise ValidationError(f"Duplicate wire in control_wires: {tuple(control_wires)}.")
        ctrl_set = set(control_wires)
        for op in circuit.operations:
            if op.name in _NON_UNITARY_OPS or op.kraus is not None or op.condition is not None:
                raise ValidationError(
                    f"Gate modifiers cannot be applied to non-unitary operation {op.name!r}."
                )
            if ctrl_set.intersection(op.qubits):
                raise ValidationError(
                    f"control_wires {tuple(control_wires)} cannot overlap circuit "
                    f"operation qubits {op.qubits}."
                )

        n_total = max(circuit.num_qubits, (max(control_wires) + 1) if control_wires else 0)
        if abs(eff_pow) <= self.atol:
            return Circuit(n_total, num_clbits=circuit.num_clbits)

        # For integer power k on multi-op circuits, repeat k times (inverted if k < 0)
        if abs(eff_pow - round(eff_pow)) > 1e-9:
            if len(circuit.operations) == 1:
                op0 = circuit.operations[0]
                eff_gp = circuit.global_phase * eff_pow
                if not polarities:
                    if len(op0.qubits) == 1:
                        # Keep the circuit-level result in the portable rotation basis
                        # while retaining the U(2) phase separately on the circuit.
                        u_pow = unitary_power(_op_unitary(op0), eff_pow, atol=self.atol)
                        alpha, _, _, _ = zyz_decompose(u_pow, atol=self.atol)
                        lowered_ops = _emit_multi_ctrl_1q_unitary(
                            (), op0.qubits[0], u_pow, atol=self.atol
                        )
                        eff_gp = eff_gp + alpha
                    else:
                        lowered_ops = self.lower_operation(op0, modifiers)
                    return Circuit(
                        n_total,
                        operations=tuple(lowered_ops),
                        num_clbits=circuit.num_clbits,
                        global_phase=eff_gp,
                    )
                lowered_ops = self.lower_operation(op0, modifiers, control_wires=control_wires)
                gp_val = (
                    float(eff_gp.evaluate({})) if isinstance(eff_gp, Expression) else float(eff_gp)
                )
                gp_rem = math.remainder(gp_val, 2.0 * math.pi)
                if abs(gp_rem) > self.atol:
                    pre_x = [
                        Operation("x", (w,))
                        for w, pol in zip(control_wires, polarities, strict=False)
                        if pol == 0
                    ]
                    if len(control_wires) == 1:
                        phase_ops = [Operation("p", (control_wires[0],), (gp_rem,))]
                    else:
                        phase_u = np.diag([1.0, np.exp(1.0j * gp_rem)]).astype(np.complex128)
                        phase_ops = _emit_multi_ctrl_1q_unitary(
                            control_wires[:-1], control_wires[-1], phase_u, atol=self.atol
                        )
                    lowered_ops = pre_x + phase_ops + pre_x + lowered_ops
                return Circuit(
                    n_total,
                    operations=tuple(lowered_ops),
                    num_clbits=circuit.num_clbits,
                )
            raise ValidationError(
                "Fractional pow() on multi-gate circuits requires single-operation lowering."
            )
        k_int = int(round(eff_pow))
        base = circuit.inverse() if k_int < 0 else circuit
        repeated_ops = tuple(base.operations) * abs(k_int)

        eff_gp = base.global_phase * abs(k_int)
        if not polarities:
            return Circuit(
                n_total,
                operations=repeated_ops,
                num_clbits=circuit.num_clbits,
                global_phase=eff_gp,
            )

        out_ops: list[Operation] = []
        pre_x = [
            Operation("x", (w,))
            for w, pol in zip(control_wires, polarities, strict=False)
            if pol == 0
        ]
        out_ops.extend(pre_x)
        # Controlled global phase becomes a relative phase on the control wires
        gp_val = float(eff_gp.evaluate({})) if isinstance(eff_gp, Expression) else float(eff_gp)
        gp_rem = math.remainder(gp_val, 2.0 * math.pi)
        if abs(gp_rem) > self.atol:
            if len(control_wires) == 1:
                out_ops.append(Operation("p", (control_wires[0],), (gp_rem,)))
            else:
                phase_u = np.diag([1.0, np.exp(1.0j * gp_rem)]).astype(np.complex128)
                out_ops.extend(
                    _emit_multi_ctrl_1q_unitary(
                        control_wires[:-1], control_wires[-1], phase_u, atol=self.atol
                    )
                )
        for op in repeated_ops:
            if op.name == "barrier":
                barrier_qubits = tuple(control_wires) + op.qubits if op.qubits else ()
                out_ops.append(Operation("barrier", barrier_qubits))
                continue
            if len(op.qubits) == 1:
                out_ops.extend(
                    _emit_multi_ctrl_1q_unitary(
                        control_wires, op.qubits[0], _op_unitary(op), atol=self.atol
                    )
                )
            elif op.name == "cx":
                # C^m(CX(c, t)) == C^{m+1}(X) on controls + [c] targeting t
                x_mat = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
                out_ops.extend(
                    _emit_multi_ctrl_1q_unitary(
                        tuple(control_wires) + (op.qubits[0],), op.qubits[1], x_mat, atol=self.atol
                    )
                )
            else:
                out_ops.extend(_emit_controlled_matrix(control_wires, op.qubits, _op_unitary(op)))
        out_ops.extend(pre_x)
        return Circuit(n_total, operations=tuple(out_ops), num_clbits=circuit.num_clbits)


def _decompose_dd_op_to_basis(
    op: Operation, basis_gates: frozenset[str]
) -> tuple[list[Operation], float]:
    """Decompose an inserted 1Q DD pulse (rx/ry) into target basis_gates without cancelling."""
    if op.name in basis_gates or op.name not in {"rx", "ry"} or len(op.qubits) != 1:
        return [op], 0.0
    theta = float(op.params[0].evaluate({}))
    half_pi = 0.5 * math.pi
    if op.name == "rx":
        if abs(abs(theta) - math.pi) <= 1e-12:
            phase = -half_pi if theta > 0.0 else half_pi
            if "x" in basis_gates:
                return [Operation("x", op.qubits)], phase
            if "sx" in basis_gates:
                return [Operation("sx", op.qubits), Operation("sx", op.qubits)], phase
            if "ry" in basis_gates and "rz" in basis_gates:
                return [
                    Operation("rz", op.qubits, (half_pi,)),
                    Operation("ry", op.qubits, (theta,)),
                    Operation("rz", op.qubits, (-half_pi,)),
                ], 0.0
            if "h" in basis_gates and "z" in basis_gates:
                return [
                    Operation("h", op.qubits),
                    Operation("z", op.qubits),
                    Operation("h", op.qubits),
                ], phase
            if "h" in basis_gates and "rz" in basis_gates:
                return [
                    Operation("h", op.qubits),
                    Operation("rz", op.qubits, (theta,)),
                    Operation("h", op.qubits),
                ], 0.0
        elif "ry" in basis_gates and "rz" in basis_gates:
            return [
                Operation("rz", op.qubits, (half_pi,)),
                Operation("ry", op.qubits, (theta,)),
                Operation("rz", op.qubits, (-half_pi,)),
            ], 0.0
        elif "h" in basis_gates and "rz" in basis_gates:
            return [
                Operation("h", op.qubits),
                Operation("rz", op.qubits, (theta,)),
                Operation("h", op.qubits),
            ], 0.0
    elif op.name == "ry":
        if abs(abs(theta) - math.pi) <= 1e-12:
            phase = -half_pi if theta > 0.0 else half_pi
            if "y" in basis_gates:
                return [Operation("y", op.qubits)], phase
            if "rz" in basis_gates and "rx" in basis_gates:
                return [
                    Operation("rz", op.qubits, (-half_pi,)),
                    Operation("rx", op.qubits, (theta,)),
                    Operation("rz", op.qubits, (half_pi,)),
                ], 0.0
            if "rz" in basis_gates and "x" in basis_gates:
                return [
                    Operation("rz", op.qubits, (-half_pi,)),
                    Operation("x", op.qubits),
                    Operation("rz", op.qubits, (half_pi,)),
                ], phase
            if "rz" in basis_gates and "sx" in basis_gates:
                return [
                    Operation("rz", op.qubits, (-half_pi,)),
                    Operation("sx", op.qubits),
                    Operation("sx", op.qubits),
                    Operation("rz", op.qubits, (half_pi,)),
                ], phase
            if "p" in basis_gates and "x" in basis_gates:
                return [
                    Operation("p", op.qubits, (-half_pi,)),
                    Operation("x", op.qubits),
                    Operation("p", op.qubits, (half_pi,)),
                ], phase
            if "s" in basis_gates and "sdg" in basis_gates and "x" in basis_gates:
                return [
                    Operation("sdg", op.qubits),
                    Operation("x", op.qubits),
                    Operation("s", op.qubits),
                ], phase
        elif "rz" in basis_gates and "rx" in basis_gates:
            return [
                Operation("rz", op.qubits, (-half_pi,)),
                Operation("rx", op.qubits, (theta,)),
                Operation("rz", op.qubits, (half_pi,)),
            ], 0.0
    raise ValidationError(
        f"Cannot decompose DD pulse {op.name!r} into target basis_gates {sorted(basis_gates)}."
    )


def _decompose_dd_pulses_to_basis(circuit: Circuit, basis_gates: frozenset[str]) -> Circuit:
    """Decompose any non-basis DD 1Q pulses in circuit into target basis_gates."""
    new_ops: list[Operation] = []
    phase_delta = 0.0
    changed = False
    for op in circuit.operations:
        if op.name not in basis_gates and op.name in {"rx", "ry"}:
            dec_ops, dp = _decompose_dd_op_to_basis(op, basis_gates)
            new_ops.extend(dec_ops)
            phase_delta += dp
            changed = True
        else:
            new_ops.append(op)
    if not changed:
        return circuit
    return Circuit(
        circuit.num_qubits,
        operations=tuple(new_ops),
        num_clbits=circuit.num_clbits,
        global_phase=circuit.global_phase + phase_delta,
    )


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the unified end-to-end CrossFrameworkPipeline."""

    zx_optimize: bool = True
    target: BackendTarget | None = None
    dd_sequence: Literal["none", "cpmg", "xy4", "udd"] = "none"
    strict_certify: bool = True
    atol: float = 1e-7


@dataclass(frozen=True)
class PipelineResult:
    """Certified multi-target output of CrossFrameworkPipeline."""

    compiled_circuit: Circuit
    certificate: SemanticDiffReport
    exports: dict[str, Any]
    swaps_inserted: int
    dd_pulses_inserted: int


class CrossFrameworkPipeline:
    "Single-call cross-framework compile -> ZX optimize -> transpile -> DD -> certify -> export."

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

    def run(
        self,
        source: Any,
        targets: Sequence[ExportTarget] = ("openqasm3", "qir"),
    ) -> PipelineResult:
        ref_circuit = as_ir_circuit(source)
        cur = ref_circuit
        swaps = 0
        dd_pulses = 0

        if self.config.zx_optimize and not cur.has_effects and not cur.parameters:
            cur = optimize_zx(cur, strategy="full_reduce").circuit

        final_layout: dict[int, int] | None = None
        if self.config.target is not None:
            tr = transpile(cur, self.config.target, optimization_level=2)
            cur = tr.circuit
            swaps = tr.swaps_inserted
            final_layout = tr.final_layout

        if self.config.dd_sequence != "none" and not cur.has_effects:
            cur, dd_rep = dynamical_decoupling(cur, sequence=self.config.dd_sequence)
            dd_pulses = dd_rep.inserted_pulses
            if self.config.target is not None and dd_pulses > 0:
                cur = _decompose_dd_pulses_to_basis(cur, self.config.target.basis_gates)

        # Certify equivalence when qubit count is unchanged and no SWAPs were inserted;
        # if transpilation applied a pure 0-SWAP layout bijection, remap back to logical wires.
        n_ref = ref_circuit.num_qubits
        cert_circuit: Circuit | None = None
        if swaps == 0 and cur.num_qubits == n_ref:
            identity_layout = {i: i for i in range(n_ref)}
            if final_layout is None or final_layout == identity_layout:
                cert_circuit = cur
            elif (
                len(final_layout) == n_ref
                and set(final_layout.keys()) == set(range(n_ref))
                and set(final_layout.values()) == set(range(n_ref))
            ):
                from dataclasses import replace

                inv_layout = {phys: log for log, phys in final_layout.items()}

                def _remap_circuit(c: Circuit) -> Circuit:
                    return Circuit(
                        c.num_qubits,
                        operations=tuple(
                            replace(
                                op,
                                qubits=tuple(inv_layout[q] for q in op.qubits),
                                blocks=tuple(_remap_circuit(b) for b in op.blocks),
                            )
                            for op in c.operations
                        ),
                        num_clbits=c.num_clbits,
                        global_phase=c.global_phase,
                    )

                cert_circuit = _remap_circuit(cur)

        if (
            cert_circuit is not None
            and not ref_circuit.has_effects
            and not cert_circuit.has_effects
            and not ref_circuit.parameters
            and not cert_circuit.parameters
        ):
            cert = semantic_diff(
                ref_circuit, cert_circuit, ignore_global_phase=True, atol=self.config.atol
            )
            if self.config.strict_certify and cert.status not in {
                "equivalent",
                "equivalent_up_to_global_phase",
            }:
                raise ValidationError(
                    f"CrossFrameworkPipeline semantic certification failed: {cert}"
                )
        else:
            # Routed circuit with physical qubit permutation or ancilla change: do not fabricate a
            # verified certificate
            cert = SemanticDiffReport(
                status="inconclusive",
                method="layout_changed",
                global_phase_diff=None,
                max_error_bound=float("nan"),
                witness={
                    "routed_swaps": swaps,
                    "ref_qubits": ref_circuit.num_qubits,
                    "compiled_qubits": cur.num_qubits,
                },
            )

        exports: dict[str, Any] = {}
        from .conversion import convert
        from .universal_ir import to_json_ir

        for tgt in targets:
            if tgt == "qir":
                from .qir import _requires_adaptive_profile

                profile = "adaptive" if _requires_adaptive_profile(cur) else "base"
                exports[tgt] = export_qir(cur, profile=profile)
            elif tgt == "json_ir":
                exports[tgt] = to_json_ir(cur)
            else:
                exports[tgt] = convert(cur, source="ir", target=tgt).value

        return PipelineResult(
            compiled_circuit=cur,
            certificate=cert,
            exports=exports,
            swaps_inserted=swaps,
            dd_pulses_inserted=dd_pulses,
        )


__all__ = [
    "CrossFrameworkPipeline",
    "ExportTarget",
    "GateModifier",
    "GateModifierLowerer",
    "ModifierKind",
    "PipelineConfig",
    "PipelineResult",
    "unitary_power",
    "zyz_decompose",
]
