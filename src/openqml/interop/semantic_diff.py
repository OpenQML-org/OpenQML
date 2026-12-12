"""Tiered cross-framework equivalence certification & Heisenberg Pauli-propagation semantic diff."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .._math import as_ir_circuit as _to_ir
from ..errors import ValidationError
from ..ir.compiler import simplify
from ..ir.core import Circuit, Operation
from ..ir.dla import _key_to_label, _pauli_commutes, _pauli_key, _pauli_mul
from ..ir.observables import PauliString
from ..ir.parameters import Expression
from ..ir.zx_opt import optimize_zx


@dataclass(frozen=True)
class SemanticDiffReport:
    """Certified cross-framework equivalence report with Pauli-propagation error bounds."""

    status: Literal["equivalent", "equivalent_up_to_global_phase", "non_equivalent", "inconclusive"]
    method: Literal["symplectic", "zx_miter", "pauli_propagation", "dense"]
    global_phase_diff: float | None
    max_error_bound: float
    witness: dict[str, Any] | None = None


_PAULI_MATS: dict[str, np.ndarray] = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def _pauli_label_to_matrix(label: str) -> np.ndarray:
    mat = np.array([[1.0]], dtype=np.complex128)
    for ch in label:
        mat = np.kron(mat, _PAULI_MATS[ch])
    return mat


def _circuit_unitary(circuit: Circuit) -> np.ndarray:
    from ..sim.dense import statevector

    n = circuit.num_qubits
    d = 1 << n
    cols = []
    for k in range(d):
        prep = Circuit(n)
        for q in range(n):
            if (k >> (n - 1 - q)) & 1:
                prep = prep.x(q)
        cols.append(np.asarray(statevector(prep.compose(circuit)), dtype=np.complex128))
    return np.column_stack(cols)


def _eval_angle(p: float | Expression) -> float:
    if isinstance(p, Expression):
        if p.parameters:
            raise ValidationError("semantic_diff requires bound numerical parameters.")
        return float(p.evaluate({}))
    return float(p)


def _is_clifford_circuit(circuit: Circuit) -> bool:
    cliff = {
        "h",
        "x",
        "y",
        "z",
        "s",
        "sdg",
        "sx",
        "sxdg",
        "cx",
        "cy",
        "cz",
        "swap",
        "id",
        "barrier",
    }
    for op in circuit.operations:
        if op.name in cliff:
            continue
        if op.name in {"rx", "ry", "rz", "p"}:
            ang = _eval_angle(op.params[0])
            if abs(math.remainder(ang, math.pi / 2.0)) > 1e-10:
                return False
        else:
            return False
    return True


def _propagate_pauli_op(
    pauli_map: dict[tuple[int, int], float],
    op: Operation,
    num_qubits: int,
    *,
    cutoff: float,
    max_weight: int | None,
    max_terms: int | None = 512,
) -> tuple[dict[tuple[int, int], float], float]:
    """Heisenberg back-propagation U^dag P U of a sparse Pauli expansion through one gate.

    Returns (updated_pauli_map, dropped_l2_sq_error).
    """
    name = op.name
    if name in {"id", "barrier"}:
        return pauli_map, 0.0

    # Express gate as sequence of elementary Pauli rotations exp(-i theta/2 Q) or Clifford
    # conjugations
    def _rot_conj(
        cur: dict[tuple[int, int], float],
        gen_key: tuple[int, int],
        theta: float,
    ) -> tuple[dict[tuple[int, int], float], float]:
        # R_Q(theta)^dag P R_Q(theta) = cos(theta) P + i sin(theta) Q P (if {P, Q} = 0)
        c_ang = math.cos(theta)
        s_ang = math.sin(theta)
        nxt: dict[tuple[int, int], float] = {}
        dropped_sq = 0.0
        for p_key, coeff in cur.items():
            if _pauli_commutes(p_key, gen_key):
                nxt[p_key] = nxt.get(p_key, 0.0) + coeff
            else:
                if abs(c_ang) > 1e-15:
                    nxt[p_key] = nxt.get(p_key, 0.0) + coeff * c_ang
                if abs(s_ang) > 1e-15:
                    phase, qp_key = _pauli_mul(gen_key, p_key, num_qubits)
                    # i * phase is purely real (+1 or -1) when {Q, P} = 0
                    sign = float(np.real(1.0j * phase))
                    nxt[qp_key] = nxt.get(qp_key, 0.0) + coeff * s_ang * sign
        # Prune small coefficients and track rigorous L2 truncation bound
        pruned: dict[tuple[int, int], float] = {}
        for k, v in nxt.items():
            wt = (k[0] | k[1]).bit_count()
            if abs(v) < cutoff or (max_weight is not None and wt > max_weight):
                dropped_sq += v * v
            else:
                pruned[k] = v
        if max_terms is not None and len(pruned) > max_terms:
            ranked = sorted(pruned.items(), key=lambda kv: abs(kv[1]), reverse=True)
            kept = dict(ranked[:max_terms])
            for _, v in ranked[max_terms:]:
                dropped_sq += v * v
            pruned = kept
        return pruned, dropped_sq

    def _single_key(axis: str, q: int) -> tuple[int, int]:
        if axis == "X":
            return (1 << q, 0)
        if axis == "Y":
            return (1 << q, 1 << q)
        return (0, 1 << q)

    if name == "rx":
        return _rot_conj(pauli_map, _single_key("X", op.qubits[0]), _eval_angle(op.params[0]))
    if name == "ry":
        return _rot_conj(pauli_map, _single_key("Y", op.qubits[0]), _eval_angle(op.params[0]))
    if name in {"rz", "p"}:
        return _rot_conj(pauli_map, _single_key("Z", op.qubits[0]), _eval_angle(op.params[0]))
    if name == "x":
        return _rot_conj(pauli_map, _single_key("X", op.qubits[0]), math.pi)
    if name == "y":
        return _rot_conj(pauli_map, _single_key("Y", op.qubits[0]), math.pi)
    if name == "z":
        return _rot_conj(pauli_map, _single_key("Z", op.qubits[0]), math.pi)
    if name == "s":
        return _rot_conj(pauli_map, _single_key("Z", op.qubits[0]), math.pi / 2.0)
    if name == "sdg":
        return _rot_conj(pauli_map, _single_key("Z", op.qubits[0]), -math.pi / 2.0)
    if name == "t":
        return _rot_conj(pauli_map, _single_key("Z", op.qubits[0]), math.pi / 4.0)
    if name == "tdg":
        return _rot_conj(pauli_map, _single_key("Z", op.qubits[0]), -math.pi / 4.0)
    if name == "sx":
        return _rot_conj(pauli_map, _single_key("X", op.qubits[0]), math.pi / 2.0)
    if name == "sxdg":
        return _rot_conj(pauli_map, _single_key("X", op.qubits[0]), -math.pi / 2.0)
    if name == "h":
        # H = RZ(pi/2) RX(pi/2) RZ(pi/2) up to global phase
        q = op.qubits[0]
        cur, d1 = _rot_conj(pauli_map, _single_key("Z", q), math.pi / 2.0)
        cur, d2 = _rot_conj(cur, _single_key("X", q), math.pi / 2.0)
        cur, d3 = _rot_conj(cur, _single_key("Z", q), math.pi / 2.0)
        return cur, (math.sqrt(d1) + math.sqrt(d2) + math.sqrt(d3)) ** 2
    if name == "rxx":
        q0, q1 = op.qubits
        return _rot_conj(pauli_map, ((1 << q0) | (1 << q1), 0), _eval_angle(op.params[0]))
    if name == "ryy":
        q0, q1 = op.qubits
        m = (1 << q0) | (1 << q1)
        return _rot_conj(pauli_map, (m, m), _eval_angle(op.params[0]))
    if name == "rzz":
        q0, q1 = op.qubits
        return _rot_conj(pauli_map, (0, (1 << q0) | (1 << q1)), _eval_angle(op.params[0]))
    if name == "cx":
        # Exact Clifford conjugation for CX(c, t):
        # X_c -> X_c X_t, Z_t -> Z_c Z_t, X_t -> X_t, Z_c -> Z_c
        c, t = op.qubits
        nxt: dict[tuple[int, int], float] = {}
        for (xm, zm), coeff in pauli_map.items():
            xc, zc = (xm >> c) & 1, (zm >> c) & 1
            xt, zt = (xm >> t) & 1, (zm >> t) & 1
            # Phase factor (-1)^{xc * zt * (xt ^ zc ^ 1)}
            sign = -1.0 if (xc and zt and not (xt ^ zc)) else 1.0
            n_xm = xm ^ (xc << t)
            n_zm = zm ^ (zt << c)
            nxt[(n_xm, n_zm)] = nxt.get((n_xm, n_zm), 0.0) + sign * coeff
        return nxt, 0.0
    if name == "cy":
        c, t = op.qubits
        # CY(c, t) = S(t) CX(c, t) Sdg(t) in matrix order (circuit order: sdg(t), cx(c, t), s(t)).
        # Back-propagation CY^dag P CY applies S(t), then CX(c, t), then Sdg(t).
        cur, d1 = _propagate_pauli_op(
            pauli_map,
            Operation("s", (t,)),
            num_qubits,
            cutoff=cutoff,
            max_weight=max_weight,
            max_terms=max_terms,
        )
        cur, d2 = _propagate_pauli_op(
            cur,
            Operation("cx", (c, t)),
            num_qubits,
            cutoff=cutoff,
            max_weight=max_weight,
            max_terms=max_terms,
        )
        cur, d3 = _propagate_pauli_op(
            cur,
            Operation("sdg", (t,)),
            num_qubits,
            cutoff=cutoff,
            max_weight=max_weight,
            max_terms=max_terms,
        )
        return cur, (math.sqrt(d1) + math.sqrt(d2) + math.sqrt(d3)) ** 2
    if name == "cz":
        c, t = op.qubits
        cur, d1 = _propagate_pauli_op(
            pauli_map,
            Operation("h", (t,)),
            num_qubits,
            cutoff=cutoff,
            max_weight=max_weight,
            max_terms=max_terms,
        )
        cur, d2 = _propagate_pauli_op(
            cur,
            Operation("cx", (c, t)),
            num_qubits,
            cutoff=cutoff,
            max_weight=max_weight,
            max_terms=max_terms,
        )
        cur, d3 = _propagate_pauli_op(
            cur,
            Operation("h", (t,)),
            num_qubits,
            cutoff=cutoff,
            max_weight=max_weight,
            max_terms=max_terms,
        )
        return cur, (math.sqrt(d1) + math.sqrt(d2) + math.sqrt(d3)) ** 2
    if name == "swap":
        a, b = op.qubits
        nxt = {}
        for (xm, zm), coeff in pauli_map.items():
            xa, xb = (xm >> a) & 1, (xm >> b) & 1
            za, zb = (zm >> a) & 1, (zm >> b) & 1
            n_xm = xm ^ ((xa ^ xb) << a) ^ ((xa ^ xb) << b)
            n_zm = zm ^ ((za ^ zb) << a) ^ ((za ^ zb) << b)
            nxt[(n_xm, n_zm)] = nxt.get((n_xm, n_zm), 0.0) + coeff
        return nxt, 0.0

    raise ValidationError(f"Pauli propagation does not support gate {name!r}.")


def semantic_diff(
    source: Any,
    target: Any,
    *,
    observables: Sequence[PauliString | str] | None = None,
    ignore_global_phase: bool = False,
    pauli_coeff_cutoff: float = 1e-8,
    max_pauli_weight: int | None = None,
    max_pauli_terms: int | None = 512,
    atol: float = 1e-8,
) -> SemanticDiffReport:
    """4-tier cross-framework equivalence certification & semantic diff.

    Accepts any pair of programs from OpenQML IR, Qiskit, PennyLane, Cirq, or OpenQASM 3:
    - Tier 1: Exact symplectic Clifford tableau conjugation of {X_k, Z_k}.
    - Tier 2: ZX-calculus miter reduction M = C_1^dag C_2 -> I.
    - Tier 3: Heisenberg Pauli-propagation with certified Hilbert-Schmidt truncation
      error bound eps_trunc and exact violating Pauli witness.
    - Tier 4: Dense unitary overlap (for n <= 8 when global phase or unsupported gates apply).
    """
    if (
        isinstance(atol, bool)
        or not isinstance(atol, (int, float, np.integer, np.floating))
        or not math.isfinite(float(atol))
        or float(atol) < 0.0
    ):
        raise ValidationError(f"atol must be a finite nonnegative float; got {atol!r}.")
    if (
        isinstance(pauli_coeff_cutoff, bool)
        or not isinstance(pauli_coeff_cutoff, (int, float, np.integer, np.floating))
        or not math.isfinite(float(pauli_coeff_cutoff))
        or float(pauli_coeff_cutoff) < 0.0
    ):
        raise ValidationError(
            f"pauli_coeff_cutoff must be a finite nonnegative float; got {pauli_coeff_cutoff!r}."
        )
    if max_pauli_weight is not None and (
        isinstance(max_pauli_weight, bool)
        or not isinstance(max_pauli_weight, int)
        or max_pauli_weight < 1
    ):
        raise ValidationError(
            f"max_pauli_weight must be an integer >= 1 or None; got {max_pauli_weight!r}."
        )
    if max_pauli_terms is not None and (
        isinstance(max_pauli_terms, bool)
        or not isinstance(max_pauli_terms, int)
        or max_pauli_terms < 1
    ):
        raise ValidationError(
            f"max_pauli_terms must be an integer >= 1 or None; got {max_pauli_terms!r}."
        )
    atol = float(atol)
    pauli_coeff_cutoff = float(pauli_coeff_cutoff)

    c1 = _to_ir(source)
    c2 = _to_ir(target)
    if c1.num_qubits != c2.num_qubits:
        return SemanticDiffReport(
            status="non_equivalent",
            method="symplectic",
            global_phase_diff=None,
            max_error_bound=float("inf"),
            witness={
                "reason": "num_qubits_mismatch",
                "source": c1.num_qubits,
                "target": c2.num_qubits,
            },
        )
    n = c1.num_qubits

    if observables is not None:
        for o in observables:
            word = o.paulis if isinstance(o, PauliString) else str(o)
            if len(word) != n or set(word) - {"I", "X", "Y", "Z"}:
                raise ValidationError(
                    f"Observable {word!r} must be a length-{n} Pauli string over I, X, Y, Z."
                )

    # Fast path: exact structural identity (handles arbitrary qubits, parameters, and dynamic
    # control flow)
    if c1 == c2:
        return SemanticDiffReport(
            status="equivalent",
            method="zx_miter",
            global_phase_diff=0.0,
            max_error_bound=0.0,
            witness=None,
        )

    if c1.parameters or c2.parameters:
        raise ValidationError("semantic_diff requires bound numerical parameters.")
    if c1.has_effects or c2.has_effects:
        raise ValidationError(
            "semantic_diff requires unitary circuits without measurements, resets, "
            "channels, or classical control."
        )

    # Construct and locally simplify miter (pick shorter of U1^dag U2 vs U2 U1^dag;
    # both are I iff U1 == U2 with identical global phase, cancelling both shared prefixes and
    # suffixes)
    c1_inv = c1.inverse()
    miter_a = simplify(c2.compose(c1_inv))
    if len(miter_a.operations) == 0:
        miter = miter_a
    else:
        miter_b = simplify(c1_inv.compose(c2))
        miter = miter_b if len(miter_b.operations) < len(miter_a.operations) else miter_a
    if observables is None and len(miter.operations) == 0:
        gp = float(
            miter.global_phase.evaluate({})
            if isinstance(miter.global_phase, Expression)
            else miter.global_phase
        )
        gp_rem = math.remainder(gp, 2.0 * math.pi)
        if abs(gp_rem) <= atol:
            return SemanticDiffReport(
                status="equivalent",
                method="zx_miter",
                global_phase_diff=0.0,
                max_error_bound=0.0,
                witness=None,
            )
        if ignore_global_phase:
            return SemanticDiffReport(
                status="equivalent_up_to_global_phase",
                method="zx_miter",
                global_phase_diff=gp_rem,
                max_error_bound=0.0,
                witness=None,
            )
        phase_err = abs(complex(math.cos(gp_rem) - 1.0, math.sin(gp_rem)))
        return SemanticDiffReport(
            status="non_equivalent",
            method="zx_miter",
            global_phase_diff=gp_rem,
            max_error_bound=phase_err,
            witness={"global_phase_diff": gp_rem},
        )

    # Tier 2 fast check: ZX miter reduction
    zx_miter_circ = miter
    if ignore_global_phase and observables is None and not miter.has_effects:
        zx_res = optimize_zx(miter, strategy="full_reduce")
        if len(zx_res.circuit.operations) == 0:
            return SemanticDiffReport(
                status="equivalent_up_to_global_phase",
                method="zx_miter",
                global_phase_diff=float(
                    zx_res.circuit.global_phase.evaluate({})
                    if isinstance(zx_res.circuit.global_phase, Expression)
                    else zx_res.circuit.global_phase
                ),
                max_error_bound=0.0,
                witness=None,
            )
        if len(zx_res.circuit.operations) < len(miter.operations):
            zx_miter_circ = zx_res.circuit

    # Determine probe Pauli strings: either user observables or full 2n generator set {X_k, Z_k}
    if observables is not None:
        probes = [
            _pauli_key(o.paulis if isinstance(o, PauliString) else str(o)) for o in observables
        ]
    else:
        probes = [((1 << q), 0) for q in range(n)] + [(0, (1 << q)) for q in range(n)]

    is_cliff = _is_clifford_circuit(c1) and _is_clifford_circuit(c2)
    method: Literal["symplectic", "pauli_propagation", "dense"] = (
        "symplectic" if is_cliff else "pauli_propagation"
    )

    try:
        max_diff = 0.0
        max_trunc = 0.0
        for p_key in probes:
            if observables is not None:
                # Heisenberg observable equivalence: compare U_1^dag P U_1 vs U_2^dag P U_2
                cur1 = {p_key: 1.0}
                drop1 = 0.0
                for op in reversed(c1.operations):
                    cur1, d_sq = _propagate_pauli_op(
                        cur1,
                        op,
                        n,
                        cutoff=0.0 if is_cliff else pauli_coeff_cutoff,
                        max_weight=None if is_cliff else max_pauli_weight,
                        max_terms=None if is_cliff else max_pauli_terms,
                    )
                    drop1 += math.sqrt(d_sq)
                cur2 = {p_key: 1.0}
                drop2 = 0.0
                for op in reversed(c2.operations):
                    cur2, d_sq = _propagate_pauli_op(
                        cur2,
                        op,
                        n,
                        cutoff=0.0 if is_cliff else pauli_coeff_cutoff,
                        max_weight=None if is_cliff else max_pauli_weight,
                        max_terms=None if is_cliff else max_pauli_terms,
                    )
                    drop2 += math.sqrt(d_sq)
                trunc_err = drop1 + drop2
                diff_sq = 0.0
                keys = set(cur1.keys()) | set(cur2.keys())
                for k in keys:
                    diff = cur1.get(k, 0.0) - cur2.get(k, 0.0)
                    diff_sq += diff * diff
                cur = cur2
            else:
                cur = {p_key: 1.0}
                dropped_err = 0.0
                # Back-propagate through reduced miter M = C_1^dag C_2 (reverse order of ops in M)
                for op in reversed(zx_miter_circ.operations):
                    cur, d_sq = _propagate_pauli_op(
                        cur,
                        op,
                        n,
                        cutoff=0.0 if is_cliff else pauli_coeff_cutoff,
                        max_weight=None if is_cliff else max_pauli_weight,
                        max_terms=None if is_cliff else max_pauli_terms,
                    )
                    dropped_err += math.sqrt(d_sq)
                trunc_err = dropped_err
                # Distance || M^dag P M - P ||_HS / 2^{n/2} = sqrt(sum_Q (c_Q - delta_{Q,P})^2)
                diff_sq = 0.0
                keys = set(cur.keys()) | {p_key}
                for k in keys:
                    diff = cur.get(k, 0.0) - (1.0 if k == p_key else 0.0)
                    diff_sq += diff * diff
            diff_norm = math.sqrt(diff_sq)
            max_diff = max(max_diff, diff_norm)
            max_trunc = max(max_trunc, trunc_err)
            if diff_norm > trunc_err + atol:
                return SemanticDiffReport(
                    status="non_equivalent",
                    method=method,
                    global_phase_diff=None,
                    max_error_bound=diff_norm + trunc_err,
                    witness={
                        "probe_pauli": _key_to_label(p_key, n),
                        "propagated_terms": {
                            _key_to_label(k, n): round(v, 8) for k, v in cur.items()
                        },
                        "hs_distance": diff_norm,
                        "truncation_bound": trunc_err,
                    },
                )

        if max_diff + max_trunc > atol:
            return SemanticDiffReport(
                status="inconclusive",
                method=method,
                global_phase_diff=None,
                max_error_bound=max_diff + max_trunc,
                witness={"hs_distance": max_diff, "truncation_bound": max_trunc},
            )

        # Up to global phase verified! Check global phase if required (for n <= 8 via dense overlap)
        if ignore_global_phase or observables is not None:
            return SemanticDiffReport(
                status="equivalent_up_to_global_phase",
                method=method,
                global_phase_diff=None,
                max_error_bound=max_diff + max_trunc,
                witness=None,
            )
    except ValidationError:
        pass

    # Tier 4: Dense unitary check for small circuits (n <= 8)
    if n <= 8:
        u1 = _circuit_unitary(c1)
        u2 = _circuit_unitary(c2)
        if observables is not None:
            norm_scale = math.sqrt(1 << n)
            u1_dag = u1.conj().T
            u2_dag = u2.conj().T
            max_obs_err = 0.0
            for p_key in probes:
                label = _key_to_label(p_key, n)
                obs_mat = _pauli_label_to_matrix(label)
                a_k = u1_dag @ obs_mat @ u1
                b_k = u2_dag @ obs_mat @ u2
                obs_err = float(np.linalg.norm(a_k - b_k, ord="fro")) / norm_scale
                if obs_err > max_obs_err:
                    max_obs_err = obs_err
                if obs_err > atol:
                    return SemanticDiffReport(
                        status="non_equivalent",
                        method="dense",
                        global_phase_diff=None,
                        max_error_bound=obs_err,
                        witness={
                            "probe_pauli": label,
                            "frobenius_error": obs_err,
                        },
                    )
            return SemanticDiffReport(
                status="equivalent_up_to_global_phase",
                method="dense",
                global_phase_diff=None,
                max_error_bound=max_obs_err,
                witness=None,
            )
        overlap = complex(np.trace(u1.conj().T @ u2)) / (1 << n)
        phase_diff = float(np.angle(overlap)) if abs(overlap) > 1e-12 else 0.0
        err_up_to_phase = float(
            np.linalg.norm(u2 - np.exp(1.0j * phase_diff) * u1, ord="fro")
        ) / math.sqrt(1 << n)
        err_exact = float(np.linalg.norm(u2 - u1, ord="fro")) / math.sqrt(1 << n)
        if err_exact <= atol:
            return SemanticDiffReport(
                status="equivalent",
                method="dense",
                global_phase_diff=0.0,
                max_error_bound=err_exact,
                witness=None,
            )
        if err_up_to_phase <= atol:
            return SemanticDiffReport(
                status="equivalent_up_to_global_phase" if ignore_global_phase else "non_equivalent",
                method="dense",
                global_phase_diff=phase_diff,
                max_error_bound=err_up_to_phase if ignore_global_phase else err_exact,
                witness=None if ignore_global_phase else {"global_phase_diff": phase_diff},
            )
        return SemanticDiffReport(
            status="non_equivalent",
            method="dense",
            global_phase_diff=phase_diff,
            max_error_bound=err_up_to_phase,
            witness={"frobenius_error": err_up_to_phase},
        )

    return SemanticDiffReport(
        status="inconclusive",
        method="pauli_propagation",
        global_phase_diff=None,
        max_error_bound=float("inf"),
        witness={"reason": "exceeds_dense_limit"},
    )


__all__ = [
    "SemanticDiffReport",
    "semantic_diff",
]
