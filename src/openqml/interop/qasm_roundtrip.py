"""Cross-framework semantic roundtrip validator and canonical basis transpiler."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import ConversionError, OpenQMLError, ValidationError
from ..ir.core import CHANNEL_GATES, LOOP_OPERATIONS, UNITARY_GATES, Circuit, Operation
from ..ir.parameters import Expression, expression
from .qasm31 import zyz_decompose
from .tensor_equiv import _circuit_unitary_tensor
from .transpile import _emit_1q_ibm_heron
from .universal_ir import (
    UniversalConverter,
    _lower_operation,
    _normalize_dialect,
    _process_fidelity,
)

_DYNAMIC_CONTROL_OPS = frozenset(LOOP_OPERATIONS) | frozenset(
    {"if_else", "classical_set", "index_error"}
)
_NON_UNITARY_OPS = frozenset(CHANNEL_GATES) | frozenset({"measure", "reset"})

_HERON_BASIS_SET = frozenset({"rz", "sx", "x", "cx"})
_U3_BASIS_SET = frozenset({"u3", "cx"})
_U_BASIS_SET = frozenset({"u", "cx"})
_HST_BASIS_SET = frozenset({"h", "s", "t", "cx"})

_MAX_ROUNDTRIP_UNITARY_QUBITS = 10

_INTERMEDIATE_BASIS = frozenset(
    {
        "id",
        "x",
        "y",
        "z",
        "h",
        "s",
        "sdg",
        "t",
        "tdg",
        "sx",
        "sxdg",
        "rx",
        "ry",
        "rz",
        "p",
        "u",
        "cx",
    }
)
_HERON_DIRECT = frozenset({"rz", "sx", "x"})
_HST_BASE = frozenset({"h", "s", "t"})
_HST_CLIFFORD_DIRECT = frozenset({"h", "s", "t", "z", "sdg", "tdg", "x", "y", "sx", "sxdg"})

# Immutable Expression constants to avoid repeated allocations in hot lowering loops.
_EXPR_ZERO = expression(0.0)
_EXPR_PI = expression(math.pi)
_EXPR_HALF_PI = expression(math.pi / 2.0)
_EXPR_NEG_HALF_PI = expression(-math.pi / 2.0)
_EXPR_QUARTER_PI = expression(math.pi / 4.0)
_EXPR_NEG_QUARTER_PI = expression(-math.pi / 4.0)
_EXPR_EIGHTH_PI = expression(math.pi / 8.0)
_EXPR_NEG_EIGHTH_PI = expression(-math.pi / 8.0)

_DEFAULT_EXACT_FIDELITY_THRESHOLD = 1.0 - 1e-10
_DEFAULT_CLIFFORD_T_FIDELITY_THRESHOLD = 1.0 - 1e-3

_TWO_PI = 2.0 * math.pi
_FOUR_PI = 4.0 * math.pi
_QUARTER_PI = math.pi / 4.0

# Lazily initialized Solovay-Kitaev synthesizer singleton to preserve lazy imports
# while avoiding repeated epsilon-net construction across Clifford+T transpilations.
_SK_SYNTHESIZER: Any | None = None
_SK_SYNTHESIZER_LOCK = threading.Lock()


def _get_sk_synthesizer() -> Any:
    global _SK_SYNTHESIZER
    if _SK_SYNTHESIZER is None:
        with _SK_SYNTHESIZER_LOCK:
            if _SK_SYNTHESIZER is None:
                from .clifford_t import SolovayKitaevSynthesizer

                _SK_SYNTHESIZER = SolovayKitaevSynthesizer(max_depth=2, basis_depth=5)
    return _SK_SYNTHESIZER


@dataclass(frozen=True)
class CanonicalProgram:
    """Canonicalized quantum circuit with OpenQASM 3.0 representation and gate metrics."""

    circuit: Circuit
    qasm3: str
    basis_gates: tuple[str, ...]
    gate_counts: dict[str, int]
    original_gate_count: int
    canonical_gate_count: int
    num_qubits: int
    depth: int
    process_fidelity: float = 1.0


@dataclass(frozen=True)
class RoundtripEquivalenceReport:
    """Cross-dialect roundtrip semantic equivalence verification report."""

    source_dialect: str
    target_dialect: str
    process_fidelity: float
    original_gate_count: int
    canonical_gate_count: int
    is_equivalent: bool
    basis_gates: tuple[str, ...]
    dialect_chain: tuple[str, ...] = ()
    dialect_fidelities: dict[str, float] = field(default_factory=dict)


def _validate_static_unitary_circuit(circuit: Any, *, context: str) -> Circuit:
    if not isinstance(circuit, Circuit):
        raise ValidationError(
            f"{context} requires an openqml.ir.Circuit; got {type(circuit).__name__}."
        )
    # Single-pass validation replacing separate has_runtime_control / has_effects scans.
    for op in circuit.operations:
        name = op.name
        if name in _DYNAMIC_CONTROL_OPS or op.condition is not None or op.blocks:
            raise ValidationError(
                f"{context} does not support dynamic classical control flow operation {name!r}."
            )
        if op.kraus is not None or name in _NON_UNITARY_OPS:
            raise ValidationError(
                f"{context} only supports unitary circuits (non-unitary operation "
                f"{name!r} is not supported)."
            )
        if name not in UNITARY_GATES and name != "barrier":
            raise ValidationError(f"{context} encountered unsupported operation {name!r}.")
    return circuit


def _normalize_basis(basis: Sequence[str]) -> tuple[str, ...]:
    if isinstance(basis, (str, bytes)) or not isinstance(basis, Sequence):
        raise ValidationError(
            f"basis must be a sequence of gate names; got {type(basis).__name__}."
        )
    if any(not isinstance(g, str) for g in basis):
        raise ValidationError("basis gate names must be strings.")
    cleaned = tuple(g.strip().lower() for g in basis)
    if not cleaned or any(not g for g in cleaned):
        raise ValidationError("basis must be a non-empty sequence of valid gate names.")
    basis_set = frozenset(cleaned)
    if basis_set == _HERON_BASIS_SET:
        return ("rz", "sx", "x", "cx")
    if basis_set == _U3_BASIS_SET:
        return ("u3", "cx")
    if basis_set == _U_BASIS_SET:
        return ("u", "cx")
    if basis_set == _HST_BASIS_SET:
        return ("h", "s", "t", "cx")
    raise ValidationError(
        f"Unsupported target basis {cleaned!r}; supported bases are "
        f"('rz', 'sx', 'x', 'cx'), ('u3', 'cx'), and ('h', 's', 't', 'cx')."
    )


def _circuit_metrics(circuit: Circuit) -> tuple[dict[str, int], int, int]:
    """Compute (gate_counts, non_barrier_count, depth) in a single pass."""
    q_depth: dict[int, int] = {}
    counts: dict[str, int] = {}
    total_gates = 0
    max_d = 0
    for op in circuit.operations:
        name = op.name
        if name == "barrier":
            continue
        counts[name] = counts.get(name, 0) + 1
        total_gates += 1
        qubits = op.qubits
        n_q = len(qubits)
        if n_q == 1:
            q0 = qubits[0]
            nxt = q_depth.get(q0, 0) + 1
            q_depth[q0] = nxt
        elif n_q == 2:
            q0, q1 = qubits
            d0 = q_depth.get(q0, 0)
            d1 = q_depth.get(q1, 0)
            nxt = (d0 if d0 >= d1 else d1) + 1
            q_depth[q0] = nxt
            q_depth[q1] = nxt
        elif n_q > 2:
            nxt = max(q_depth.get(q, 0) for q in qubits) + 1
            for q in qubits:
                q_depth[q] = nxt
        else:
            continue
        if nxt > max_d:
            max_d = nxt
    return counts, total_gates, max_d


def _circuit_depth(circuit: Circuit) -> int:
    q_depth: dict[int, int] = {}
    max_d = 0
    for op in circuit.operations:
        if op.name == "barrier":
            continue
        qubits = op.qubits
        n_q = len(qubits)
        if n_q == 1:
            q0 = qubits[0]
            nxt = q_depth.get(q0, 0) + 1
            q_depth[q0] = nxt
        elif n_q == 2:
            q0, q1 = qubits
            d0 = q_depth.get(q0, 0)
            d1 = q_depth.get(q1, 0)
            nxt = (d0 if d0 >= d1 else d1) + 1
            q_depth[q0] = nxt
            q_depth[q1] = nxt
        elif n_q > 2:
            nxt = max(q_depth.get(q, 0) for q in qubits) + 1
            for q in qubits:
                q_depth[q] = nxt
        else:
            continue
        if nxt > max_d:
            max_d = nxt
    return max_d


def _identity_angle_phase(
    expr: Expression, *, period: float = _FOUR_PI, atol: float = 1e-12
) -> float | None:
    """Return global phase (0.0 or pi) if expr is an identity angle; else None."""
    if expr.parameters:
        return None
    val = float(expr.evaluate({}))
    if period <= 2.5 * math.pi:
        return 0.0 if abs(math.remainder(val, _TWO_PI)) <= atol else None
    rem4 = math.remainder(val, _FOUR_PI)
    if abs(rem4) <= atol:
        return 0.0
    if abs(abs(rem4) - _TWO_PI) <= atol:
        return math.pi
    return None


def _is_const_zero(expr: Expression, *, atol: float = 1e-12) -> bool:
    phase = _identity_angle_phase(expr, period=_FOUR_PI, atol=atol)
    return phase is not None and abs(phase) <= atol


def _exact_unitary_phase_delta(
    u_target: np.ndarray, ops: Sequence[Operation], qubits: tuple[int, ...]
) -> float:
    """Return phase delta such that exp(1j * delta) * U(ops) == u_target."""
    qmap = {q: idx for idx, q in enumerate(qubits)}
    remapped = tuple(
        Operation(
            op.name,
            tuple(qmap[q] for q in op.qubits),
            op.params,
            op.clbits,
            op.matrix,
            op.kraus,
        )
        for op in ops
    )
    u_lowered = _circuit_unitary_tensor(Circuit(len(qubits), operations=remapped))
    overlap = np.trace(u_target.conj().T @ u_lowered)
    if abs(overlap) <= 1e-15:
        return 0.0
    return float(-np.angle(overlap))


def _lower_1q_to_heron(op: Operation) -> tuple[list[Operation], Expression]:
    """Exact decomposition of any 1Q gate into ('rz', 'sx', 'x') with global phase delta."""
    name = op.name
    q = op.qubits
    p = op.params
    if name == "id":
        return [], _EXPR_ZERO
    if name in _HERON_DIRECT:
        if name == "rz":
            ph = _identity_angle_phase(p[0], period=_FOUR_PI)
            if ph is not None:
                return [], expression(ph)
        return [op], _EXPR_ZERO
    if name == "p":
        if _identity_angle_phase(p[0], period=_TWO_PI) is not None:
            return [], _EXPR_ZERO
        return [Operation("rz", q, (p[0],))], 0.5 * p[0]
    if name == "z":
        return [Operation("rz", q, (_EXPR_PI,))], _EXPR_HALF_PI
    if name == "s":
        return [Operation("rz", q, (_EXPR_HALF_PI,))], _EXPR_QUARTER_PI
    if name == "sdg":
        return [Operation("rz", q, (_EXPR_NEG_HALF_PI,))], _EXPR_NEG_QUARTER_PI
    if name == "t":
        return [Operation("rz", q, (_EXPR_QUARTER_PI,))], _EXPR_EIGHTH_PI
    if name == "tdg":
        return [Operation("rz", q, (_EXPR_NEG_QUARTER_PI,))], _EXPR_NEG_EIGHTH_PI
    if name == "h":
        return (
            [
                Operation("rz", q, (_EXPR_HALF_PI,)),
                Operation("sx", q),
                Operation("rz", q, (_EXPR_HALF_PI,)),
            ],
            _EXPR_QUARTER_PI,
        )
    if name == "y":
        return [Operation("x", q), Operation("rz", q, (_EXPR_PI,))], _EXPR_ZERO
    if name == "sxdg":
        return [Operation("x", q), Operation("sx", q)], _EXPR_ZERO
    if name == "rx":
        theta = p[0]
        ph = _identity_angle_phase(theta, period=_FOUR_PI)
        if ph is not None:
            return [], expression(ph)
        return (
            [
                Operation("rz", q, (_EXPR_HALF_PI,)),
                Operation("sx", q),
                Operation("rz", q, (theta + _EXPR_PI,)),
                Operation("sx", q),
                Operation("rz", q, (_EXPR_HALF_PI,)),
            ],
            _EXPR_HALF_PI,
        )
    if name == "ry":
        theta = p[0]
        ph = _identity_angle_phase(theta, period=_FOUR_PI)
        if ph is not None:
            return [], expression(ph)
        return (
            [
                Operation("sx", q),
                Operation("rz", q, (theta + _EXPR_PI,)),
                Operation("sx", q),
                Operation("rz", q, (_EXPR_PI,)),
            ],
            _EXPR_HALF_PI,
        )
    if name == "u":
        theta, phi, lam = p
        if not (theta.parameters or phi.parameters or lam.parameters):
            th = float(theta.evaluate({}))
            ph_val = float(phi.evaluate({}))
            la = float(lam.evaluate({}))
            c_th = math.cos(0.5 * th)
            s_th = math.sin(0.5 * th)
            e_la = complex(math.cos(la), math.sin(la))
            e_ph = complex(math.cos(ph_val), math.sin(ph_val))
            e_ph_la = complex(math.cos(ph_val + la), math.sin(ph_val + la))
            mat = np.array(
                [
                    [c_th, -e_la * s_th],
                    [e_ph * s_th, e_ph_la * c_th],
                ],
                dtype=np.complex128,
            )
            tmp = _emit_1q_ibm_heron(Circuit(1), 0, mat)
            delta = _exact_unitary_phase_delta(mat, tmp.operations, (0,))
            return [Operation(sop.name, q, sop.params) for sop in tmp.operations], expression(delta)
        return (
            [
                Operation("rz", q, (lam,)),
                Operation("sx", q),
                Operation("rz", q, (theta + _EXPR_PI,)),
                Operation("sx", q),
                Operation("rz", q, (phi + _EXPR_PI,)),
            ],
            0.5 * (phi + lam) + _EXPR_HALF_PI,
        )
    if name == "unitary" and op.matrix is not None:
        mat = np.asarray(op.matrix, dtype=np.complex128)
        tmp = _emit_1q_ibm_heron(Circuit(1), 0, mat)
        delta = _exact_unitary_phase_delta(mat, tmp.operations, (0,))
        return [Operation(sop.name, q, sop.params) for sop in tmp.operations], expression(delta)
    raise ValidationError(f"Cannot lower 1Q gate {name!r} into ('rz', 'sx', 'x', 'cx').")


def _lower_1q_to_u(op: Operation) -> tuple[list[Operation], Expression]:
    """Exact decomposition of any 1Q gate into ('u',) with global phase delta."""
    name = op.name
    q = op.qubits
    p = op.params
    if name == "id":
        return [], _EXPR_ZERO
    if name == "u":
        return [op], _EXPR_ZERO
    if name == "p":
        if _identity_angle_phase(p[0], period=_TWO_PI) is not None:
            return [], _EXPR_ZERO
        return [Operation("u", q, (_EXPR_ZERO, p[0], _EXPR_ZERO))], _EXPR_ZERO
    if name == "rz":
        ph = _identity_angle_phase(p[0], period=_FOUR_PI)
        if ph is not None:
            return [], expression(ph)
        return [Operation("u", q, (_EXPR_ZERO, p[0], _EXPR_ZERO))], -0.5 * p[0]
    if name == "ry":
        ph = _identity_angle_phase(p[0], period=_FOUR_PI)
        if ph is not None:
            return [], expression(ph)
        return [Operation("u", q, (p[0], _EXPR_ZERO, _EXPR_ZERO))], _EXPR_ZERO
    if name == "rx":
        ph = _identity_angle_phase(p[0], period=_FOUR_PI)
        if ph is not None:
            return [], expression(ph)
        return [Operation("u", q, (p[0], _EXPR_NEG_HALF_PI, _EXPR_HALF_PI))], _EXPR_ZERO
    if name == "h":
        return [Operation("u", q, (_EXPR_HALF_PI, _EXPR_ZERO, _EXPR_PI))], _EXPR_ZERO
    if name == "x":
        return [Operation("u", q, (_EXPR_PI, _EXPR_ZERO, _EXPR_PI))], _EXPR_ZERO
    if name == "y":
        return [Operation("u", q, (_EXPR_PI, _EXPR_HALF_PI, _EXPR_HALF_PI))], _EXPR_ZERO
    if name == "z":
        return [Operation("u", q, (_EXPR_ZERO, _EXPR_PI, _EXPR_ZERO))], _EXPR_ZERO
    if name == "s":
        return [Operation("u", q, (_EXPR_ZERO, _EXPR_HALF_PI, _EXPR_ZERO))], _EXPR_ZERO
    if name == "sdg":
        return [Operation("u", q, (_EXPR_ZERO, _EXPR_NEG_HALF_PI, _EXPR_ZERO))], _EXPR_ZERO
    if name == "t":
        return [Operation("u", q, (_EXPR_ZERO, _EXPR_QUARTER_PI, _EXPR_ZERO))], _EXPR_ZERO
    if name == "tdg":
        return [Operation("u", q, (_EXPR_ZERO, _EXPR_NEG_QUARTER_PI, _EXPR_ZERO))], _EXPR_ZERO
    if name == "sx":
        return (
            [Operation("u", q, (_EXPR_HALF_PI, _EXPR_NEG_HALF_PI, _EXPR_HALF_PI))],
            _EXPR_QUARTER_PI,
        )
    if name == "sxdg":
        return (
            [Operation("u", q, (_EXPR_NEG_HALF_PI, _EXPR_NEG_HALF_PI, _EXPR_HALF_PI))],
            _EXPR_NEG_QUARTER_PI,
        )
    if name == "unitary" and op.matrix is not None:
        alpha, beta, gamma, delta = zyz_decompose(np.asarray(op.matrix, dtype=np.complex128))
        return (
            [Operation("u", q, (expression(gamma), expression(beta), expression(delta)))],
            expression(alpha - 0.5 * (beta + delta)),
        )
    raise ValidationError(f"Cannot lower 1Q gate {name!r} into ('u3', 'cx').")


def _map_clifford_t_name(gate_name: str, q: tuple[int, ...]) -> list[Operation]:
    """Map extended Clifford+T gate names strictly into {'h', 's', 't'}."""
    if gate_name in _HST_BASE:
        return [Operation(gate_name, q)]
    if gate_name == "z":
        s_op = Operation("s", q)
        return [s_op, s_op]
    if gate_name == "sdg":
        s_op = Operation("s", q)
        return [s_op, s_op, s_op]
    if gate_name == "tdg":
        s_op = Operation("s", q)
        return [s_op, s_op, s_op, Operation("t", q)]
    if gate_name == "x":
        h_op = Operation("h", q)
        s_op = Operation("s", q)
        return [h_op, s_op, s_op, h_op]
    if gate_name == "y":
        h_op = Operation("h", q)
        s_op = Operation("s", q)
        return [s_op, s_op, h_op, s_op, s_op, h_op]
    if gate_name == "sx":
        h_op = Operation("h", q)
        return [h_op, Operation("s", q), h_op]
    if gate_name == "sxdg":
        h_op = Operation("h", q)
        s_op = Operation("s", q)
        return [h_op, s_op, s_op, s_op, h_op]
    raise ValidationError(f"Unsupported Clifford+T gate {gate_name!r}.")


def _exact_rz_multiple_of_pi_4(
    theta: float, q: tuple[int, ...], *, atol: float = 1e-12
) -> list[Operation] | None:
    """If theta is an integer multiple of pi/4, return exact ('s', 't') ops."""
    k_float = math.remainder(theta, _TWO_PI) / _QUARTER_PI
    k_round = round(k_float)
    if abs(k_float - k_round) > atol:
        return None
    k = int(k_round) & 7
    ops: list[Operation] = []
    if k >= 2:
        s_op = Operation("s", q)
        for _ in range(k >> 1):
            ops.append(s_op)
    if k & 1:
        ops.append(Operation("t", q))
    return ops


def _lower_1q_to_hst(op: Operation, synthesizer: Any) -> tuple[list[Operation], Expression]:
    name = op.name
    q = op.qubits
    if name == "id":
        return [], _EXPR_ZERO
    if name in _HST_CLIFFORD_DIRECT:
        phase = _EXPR_HALF_PI if name == "y" else _EXPR_ZERO
        return _map_clifford_t_name(name, q), phase
    for param in op.params:
        if param.parameters:
            raise ValidationError(
                "Discrete Clifford+T basis ('h', 's', 't', 'cx') does not support "
                "unbound symbolic parameters."
            )
    params = tuple(float(p.evaluate({})) for p in op.params)
    if name == "rz" or name == "p":
        exact = _exact_rz_multiple_of_pi_4(params[0], q)
        if exact is not None:
            phase = _EXPR_ZERO if name == "p" else expression(-0.5 * params[0])
            return exact, phase
        gates = synthesizer.synthesize_rz(params[0])
    elif name == "rx":
        exact = _exact_rz_multiple_of_pi_4(params[0], q)
        if exact is not None:
            h_op = Operation("h", q)
            return [h_op, *exact, h_op], expression(-0.5 * params[0])
        gates = synthesizer.synthesize_rx(params[0])
    elif name == "ry":
        exact = _exact_rz_multiple_of_pi_4(params[0], q)
        if exact is not None:
            h_op = Operation("h", q)
            return (
                [
                    *_map_clifford_t_name("sdg", q),
                    h_op,
                    *exact,
                    h_op,
                    Operation("s", q),
                ],
                expression(-0.5 * params[0]),
            )
        gates = synthesizer.synthesize_ry(params[0])
    elif name == "u":
        theta, phi, lam = op.params
        ops_l, ph_l = _lower_1q_to_hst(Operation("rz", q, (lam,)), synthesizer)
        ops_t, ph_t = _lower_1q_to_hst(Operation("ry", q, (theta,)), synthesizer)
        ops_p, ph_p = _lower_1q_to_hst(Operation("rz", q, (phi,)), synthesizer)
        return ops_l + ops_t + ops_p, ph_l + ph_t + ph_p + 0.5 * (phi + lam)
    elif name == "unitary" and op.matrix is not None:
        gates = synthesizer.synthesize(np.asarray(op.matrix, dtype=np.complex128))
    else:
        raise ValidationError(f"Cannot lower 1Q gate {name!r} into ('h', 's', 't', 'cx').")

    out: list[Operation] = []
    for g in gates:
        out.extend(_map_clifford_t_name(g, q))
    return out, _EXPR_ZERO


def _merge_adjacent_rz(ops: list[Operation]) -> tuple[list[Operation], float]:
    """Merge consecutive rz gates on the same qubit and eliminate identity rz."""
    out: list[Operation] = []
    phase_delta = 0.0
    for op in ops:
        if op.name == "rz":
            ph = _identity_angle_phase(op.params[0], period=_FOUR_PI)
            if ph is not None:
                phase_delta += ph
                continue
            if out and out[-1].name == "rz" and out[-1].qubits == op.qubits:
                combined = out[-1].params[0] + op.params[0]
                out.pop()
                ph2 = _identity_angle_phase(combined, period=_FOUR_PI)
                if ph2 is not None:
                    phase_delta += ph2
                else:
                    out.append(Operation("rz", op.qubits, (combined,)))
                continue
        out.append(op)
    return out, phase_delta


def _transpile_to_basis_validated(
    circuit: Circuit,
    norm_basis: tuple[str, ...],
) -> tuple[Circuit, int]:
    """Internal transpiler assuming circuit & norm_basis are already validated.

    Returns (canonical_circuit, original_non_barrier_gate_count).
    """
    basis_set = frozenset(norm_basis)
    lowered_ops: list[Operation] = []
    orig_count = 0
    phase_delta: Expression = _EXPR_ZERO
    for op in circuit.operations:
        name = op.name
        if name == "barrier":
            continue
        orig_count += 1
        if name in _INTERMEDIATE_BASIS:
            lowered_ops.append(op)
        else:
            l_ops, _ = _lower_operation(op, _INTERMEDIATE_BASIS, atol=1e-12)
            if name == "unitary" and op.matrix is not None:
                delta = _exact_unitary_phase_delta(
                    np.asarray(op.matrix, dtype=np.complex128), l_ops, op.qubits
                )
                if abs(delta) > 1e-15:
                    phase_delta = phase_delta + delta
            lowered_ops.extend(l_ops)

    out_ops: list[Operation] = []
    if basis_set == _HERON_BASIS_SET:
        for op in lowered_ops:
            if op.name == "cx":
                out_ops.append(op)
            else:
                sub_ops, sub_phase = _lower_1q_to_heron(op)
                out_ops.extend(sub_ops)
                if sub_phase.parameters or abs(float(sub_phase.evaluate({}))) > 1e-15:
                    phase_delta = phase_delta + sub_phase
        out_ops, merge_phase = _merge_adjacent_rz(out_ops)
        if abs(merge_phase) > 1e-15:
            phase_delta = phase_delta + merge_phase
    elif basis_set == _U3_BASIS_SET or basis_set == _U_BASIS_SET:
        for op in lowered_ops:
            if op.name == "cx":
                out_ops.append(op)
            else:
                sub_ops, sub_phase = _lower_1q_to_u(op)
                out_ops.extend(sub_ops)
                if sub_phase.parameters or abs(float(sub_phase.evaluate({}))) > 1e-15:
                    phase_delta = phase_delta + sub_phase
    else:
        synthesizer = _get_sk_synthesizer()
        for op in lowered_ops:
            if op.name == "cx":
                out_ops.append(op)
            else:
                sub_ops, sub_phase = _lower_1q_to_hst(op, synthesizer)
                out_ops.extend(sub_ops)
                if sub_phase.parameters or abs(float(sub_phase.evaluate({}))) > 1e-15:
                    phase_delta = phase_delta + sub_phase

    if phase_delta.parameters or abs(float(phase_delta.evaluate({}))) > 1e-15:
        gp = circuit.global_phase + phase_delta
    else:
        gp = circuit.global_phase
    canonical = Circuit(
        circuit.num_qubits,
        operations=tuple(out_ops),
        num_clbits=circuit.num_clbits,
        global_phase=gp,
    )
    return canonical, orig_count


def transpile_to_basis(
    circuit: Circuit,
    basis: Sequence[str] = ("rz", "sx", "x", "cx"),
) -> Circuit:
    """Transpile a static unitary Circuit into a target native basis gate set.

    Supported bases:
    - ``("rz", "sx", "x", "cx")``
    - ``("u3", "cx")`` (represented in OpenQML IR using ``"u"`` and ``"cx"``)
    - ``("h", "s", "t", "cx")``
    """
    _validate_static_unitary_circuit(circuit, context="transpile_to_basis")
    norm_basis = _normalize_basis(basis)
    canonical, _ = _transpile_to_basis_validated(circuit, norm_basis)
    return canonical


def _canonicalize_circuit_impl(
    circuit: Circuit,
    norm_basis: tuple[str, ...],
) -> tuple[CanonicalProgram, np.ndarray | None, np.ndarray | None]:
    canonical, orig_count = _transpile_to_basis_validated(circuit, norm_basis)

    from .conversion import convert

    try:
        qasm3_text = convert(canonical, source="ir", target="openqasm3").value
    except OpenQMLError:
        raise
    except Exception as exc:
        raise ConversionError(
            "CANONICAL_QASM3_EXPORT_ERROR",
            f"Failed to export canonicalized circuit to OpenQASM 3.0: {exc}",
        ) from exc

    fidelity = 1.0
    u_ref: np.ndarray | None = None
    u_can: np.ndarray | None = None
    if not circuit.parameters and circuit.num_qubits <= 8:
        u_ref = _circuit_unitary_tensor(circuit)
        u_can = _circuit_unitary_tensor(canonical)
        fidelity = _process_fidelity(u_ref, u_can)

    gate_counts, canon_count, depth = _circuit_metrics(canonical)
    prog = CanonicalProgram(
        circuit=canonical,
        qasm3=qasm3_text,
        basis_gates=norm_basis,
        gate_counts=gate_counts,
        original_gate_count=orig_count,
        canonical_gate_count=canon_count,
        num_qubits=canonical.num_qubits,
        depth=depth,
        process_fidelity=fidelity,
    )
    return prog, u_ref, u_can


def canonicalize_circuit(
    circuit: Circuit,
    *,
    basis: Sequence[str] = ("rz", "sx", "x", "cx"),
) -> CanonicalProgram:
    """Transpile a static unitary Circuit to a canonical basis and emit OpenQASM 3.0."""
    _validate_static_unitary_circuit(circuit, context="canonicalize_circuit")
    norm_basis = _normalize_basis(basis)
    prog, _, _ = _canonicalize_circuit_impl(circuit, norm_basis)
    return prog


def verify_cross_framework_roundtrip(
    circuit: Circuit,
    *,
    dialects: Sequence[str] = ("openqml", "openqasm3", "qir", "json_ir"),
    basis: Sequence[str] = ("rz", "sx", "x", "cx"),
    fidelity_threshold: float | None = None,
) -> RoundtripEquivalenceReport:
    """Execute full-chain cross-dialect roundtrip and verify process fidelity."""
    _validate_static_unitary_circuit(circuit, context="verify_cross_framework_roundtrip")
    if circuit.num_qubits > _MAX_ROUNDTRIP_UNITARY_QUBITS:
        raise ValidationError(
            f"verify_cross_framework_roundtrip supports at most {_MAX_ROUNDTRIP_UNITARY_QUBITS} "
            f"qubits for dense unitary equivalence verification; got {circuit.num_qubits}."
        )
    if fidelity_threshold is not None and (
        isinstance(fidelity_threshold, bool)
        or not isinstance(fidelity_threshold, (int, float))
        or not math.isfinite(float(fidelity_threshold))
        or not (0.0 < float(fidelity_threshold) <= 1.0)
    ):
        raise ValidationError("fidelity_threshold must be a finite real number in (0, 1].")
    if isinstance(dialects, (str, bytes)) or not isinstance(dialects, Sequence) or not dialects:
        raise ValidationError("dialects must be a non-empty sequence of dialect names.")
    if any(not isinstance(d, str) for d in dialects):
        raise ValidationError("dialects entries must be strings.")

    norm_dialects = tuple(_normalize_dialect(d, label="dialects") for d in dialects)
    norm_basis = _normalize_basis(basis)
    is_approx_basis = frozenset(norm_basis) == _HST_BASIS_SET
    if fidelity_threshold is None:
        effective_threshold = (
            _DEFAULT_CLIFFORD_T_FIDELITY_THRESHOLD
            if is_approx_basis
            else _DEFAULT_EXACT_FIDELITY_THRESHOLD
        )
        dialect_threshold = _DEFAULT_EXACT_FIDELITY_THRESHOLD
    else:
        effective_threshold = float(fidelity_threshold)
        dialect_threshold = effective_threshold

    work = circuit
    if work.parameters:
        test_bindings: dict[str, float] = {
            name: 0.37 + 0.13 * idx for idx, name in enumerate(work.parameters)
        }
        work = work.bind(test_bindings)

    canonical, u_ref, u_can = _canonicalize_circuit_impl(work, norm_basis)
    if u_ref is None:
        u_ref = _circuit_unitary_tensor(work)
    if u_can is None:
        u_can = _circuit_unitary_tensor(canonical.circuit)

    converter = UniversalConverter(atol=1e-12, fidelity_threshold=dialect_threshold)
    cur_ir = canonical.circuit
    cur_u = u_can
    step_fidelities: dict[str, float] = {}
    min_fidelity = 1.0
    min_dialect_preservation = 1.0

    for dialect in norm_dialects:
        try:
            exported, _, _ = converter.from_ir(cur_ir, dialect, source_dialect="openqml")
            if dialect == "openqml":
                reimported = exported
            else:
                reimported, _, _ = converter.to_ir(exported, source=dialect)
        except OpenQMLError:
            raise
        except Exception as exc:
            raise ConversionError(
                "ROUNDTRIP_CONVERSION_ERROR",
                f"Cross-framework roundtrip failed at dialect {dialect!r}: {exc}",
            ) from exc

        if reimported is cur_ir and cur_u is not None:
            u_step = cur_u
        else:
            u_step = _circuit_unitary_tensor(reimported)
        f_step = _process_fidelity(u_ref, u_step)
        step_fidelities[dialect] = f_step
        if f_step < min_fidelity:
            min_fidelity = f_step
        if is_approx_basis and fidelity_threshold is None:
            f_pres = _process_fidelity(u_can, u_step)
            if f_pres < min_dialect_preservation:
                min_dialect_preservation = f_pres
        cur_ir = reimported
        cur_u = u_step

    is_equiv = bool(
        math.isfinite(min_fidelity)
        and min_fidelity >= effective_threshold
        and (
            not (is_approx_basis and fidelity_threshold is None)
            or (
                math.isfinite(min_dialect_preservation)
                and min_dialect_preservation >= dialect_threshold
            )
        )
    )
    return RoundtripEquivalenceReport(
        source_dialect=norm_dialects[0],
        target_dialect=norm_dialects[-1],
        process_fidelity=float(min_fidelity),
        original_gate_count=canonical.original_gate_count,
        canonical_gate_count=canonical.canonical_gate_count,
        is_equivalent=is_equiv,
        basis_gates=norm_basis,
        dialect_chain=norm_dialects,
        dialect_fidelities=step_fidelities,
    )


__all__ = [
    "CanonicalProgram",
    "RoundtripEquivalenceReport",
    "canonicalize_circuit",
    "transpile_to_basis",
    "verify_cross_framework_roundtrip",
]
