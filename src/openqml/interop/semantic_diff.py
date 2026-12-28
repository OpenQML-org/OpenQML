"""Tiered cross-framework equivalence certification & Heisenberg Pauli-propagation semantic diff."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .._math import as_ir_circuit as _to_ir
from ..compute.kernel import check_qubit_memory_budget, resolve_memory_budget_bytes
from ..errors import ResourceError, ValidationError
from ..ir.compiler import simplify
from ..ir.core import Circuit, Operation, _fast_op, integer
from ..ir.dla import _key_to_label, _pauli_commutes, _pauli_key, _pauli_mul
from ..ir.observables import PauliString
from ..ir.parameters import Expression
from ..ir.zx_opt import optimize_zx
from ..sim.dense import _numpy_parity
from .gate_synthesis import circuit_to_unitary


@dataclass(frozen=True)
class SemanticDiffReport:
    """Certified cross-framework equivalence report with Pauli-propagation error bounds."""

    status: Literal["equivalent", "equivalent_up_to_global_phase", "non_equivalent", "inconclusive"]
    method: Literal["symplectic", "zx_miter", "pauli_propagation", "dense"]
    global_phase_diff: float | None
    max_error_bound: float
    witness: dict[str, Any] | None = None


def _pauli_conjugate(matrix: np.ndarray, label: str) -> np.ndarray:
    """Compute U^H P U using P's signed row permutation rather than a dense Pauli matrix."""
    flip, sign = _pauli_key(label[::-1])
    source = np.arange(matrix.shape[0], dtype=np.int64) ^ flip
    phase = np.where(_numpy_parity(source, sign), -1, 1) * (1j ** label.count("Y"))
    return matrix.conj().T @ (phase[:, None] * matrix[source])


def _dense_components(circuits):
    """Partition the union interaction graph without allocating idle-register storage."""
    parent: dict[int, int] = {}

    def root(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    operation_lists = [
        tuple(op for op in circuit.operations if op.name not in {"id", "barrier"})
        for circuit in circuits
    ]
    for ops in operation_lists:
        for op in ops:
            for q in op.qubits:
                parent.setdefault(q, q)
            anchor = root(op.qubits[0])
            for q in op.qubits[1:]:
                parent[root(q)] = anchor

    wires_by_root: dict[int, list[int]] = {}
    for q in sorted(parent):
        wires_by_root.setdefault(root(q), []).append(q)
    ops_by_root: dict[int, list[list[Operation]]] = {key: [[], []] for key in wires_by_root}
    for slot, ops in enumerate(operation_lists):
        for op in ops:
            ops_by_root[root(op.qubits[0])][slot].append(op)

    for key, wires in wires_by_root.items():
        left, right = ops_by_root[key]
        if left == right:
            continue  # Equal local evolution cancels, including for local Pauli probes.
        positions = {q: index for index, q in enumerate(wires)}
        yield (
            tuple(wires),
            tuple(
                Circuit(
                    len(wires),
                    operations=tuple(
                        _fast_op(
                            op.name,
                            tuple(positions[q] for q in op.qubits),
                            op.params,
                            matrix=op.matrix,
                        )
                        for op in ops
                    ),
                )
                for ops in (left, right)
            ),
        )


def _dense_diff(c1, c2, probes, ignore_global_phase, atol, max_memory_mb, max_dense_work):
    """Compare tensor-product components using normalized local Hilbert-Schmidt products."""
    # Deficits 1-|overlap| are accumulated directly rather than subtracting
    # nearly equal floating-point overlaps from one at the end.
    deficit = 0.0
    phase = math.remainder(
        math.remainder(float(c2.global_phase.evaluate({})), 2 * math.pi)
        - math.remainder(float(c1.global_phase.evaluate({})), 2 * math.pi),
        2 * math.pi,
    )
    obs_deficits = [0.0] * len(probes) if probes is not None else None
    obs_signs = [1] * len(probes) if probes is not None else None
    work = 0

    for wires, (left, right) in _dense_components((c1, c2)):
        width = len(wires)
        check_qubit_memory_budget(
            width,
            exponent_scale=2,
            itemsize=16,
            copies=12,
            max_memory_mb=max_memory_mb,
            label="Semantic comparison component",
        )
        dim = 1 << width
        local_labels = None
        if probes is not None:
            local_labels = [
                "".join(
                    "Y"
                    if (key[0] >> q) & 1 and (key[1] >> q) & 1
                    else "X"
                    if (key[0] >> q) & 1
                    else "Z"
                    if (key[1] >> q) & 1
                    else "I"
                    for q in wires
                )
                for key, _ in probes
            ]
        operations = (*left.operations, *right.operations)
        work += dim * dim * (8 + sum(1 << len(op.qubits) for op in operations))
        if local_labels is not None:
            distinct = {label for label in local_labels if label.strip("I")}
            work += len(distinct) * (2 * dim**3 + 8 * dim**2)
        if max_dense_work is not None and work > max_dense_work:
            raise ResourceError("Semantic comparison exceeds max_dense_work.")

        a = circuit_to_unitary(left, max_memory_mb=max_memory_mb)
        b = circuit_to_unitary(right, max_memory_mb=max_memory_mb)
        norm_scale = math.sqrt(dim)
        if probes is None:
            overlap = complex(np.vdot(a, b))
            local_phase = math.atan2(overlap.imag, overlap.real)
            aligned = (
                float(np.linalg.norm(b - complex(math.cos(local_phase), math.sin(local_phase)) * a))
                / norm_scale
            )
            local_deficit = min(1.0, 0.5 * aligned**2)
            deficit += (1.0 - deficit) * local_deficit
            phase = math.remainder(phase + local_phase, 2 * math.pi)
        else:
            # Hermitian Pauli conjugates have real normalized overlap, which
            # may be negative. Sign changes on two components can cancel.
            local_values = {}
            for i, label in enumerate(local_labels):
                if not label.strip("I"):
                    continue
                if label not in local_values:
                    x = _pauli_conjugate(a, label)
                    y = _pauli_conjugate(b, label)
                    minus = float(np.linalg.norm(x - y)) / norm_scale
                    plus = float(np.linalg.norm(x + y)) / norm_scale
                    local_values[label] = (
                        1 if minus <= plus else -1,
                        min(1.0, 0.5 * min(minus, plus) ** 2),
                    )
                    del x, y
                sign, local_deficit = local_values[label]
                obs_signs[i] *= sign
                obs_deficits[i] += (1.0 - obs_deficits[i]) * local_deficit
        del a, b

    if probes is not None:
        maximum = 0.0
        for (key, scale), sign, loss in zip(probes, obs_signs, obs_deficits, strict=True):
            err = scale * math.sqrt(2 * loss if sign == 1 else 4 - 2 * loss)
            maximum = max(maximum, err)
            if err > atol:
                return SemanticDiffReport(
                    "non_equivalent",
                    "dense",
                    None,
                    err,
                    {"probe_pauli": _key_to_label(key, c1.num_qubits), "frobenius_error": err},
                )
        return SemanticDiffReport("equivalent_up_to_global_phase", "dense", None, maximum)

    err_aligned = math.sqrt(2 * deficit)
    err_exact = math.sqrt(2 * deficit + 4 * (1.0 - deficit) * math.sin(phase / 2) ** 2)
    if err_exact <= atol:
        return SemanticDiffReport("equivalent", "dense", 0.0, err_exact)
    if err_aligned <= atol:
        return SemanticDiffReport(
            "equivalent_up_to_global_phase" if ignore_global_phase else "non_equivalent",
            "dense",
            phase,
            err_aligned if ignore_global_phase else err_exact,
            None if ignore_global_phase else {"global_phase_diff": phase},
        )
    err = err_aligned if ignore_global_phase else err_exact
    return SemanticDiffReport("non_equivalent", "dense", phase, err, {"frobenius_error": err})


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
            if math.remainder(ang, math.pi / 2.0) != 0.0:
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
        omitted = 0.0
        for p_key, coeff in cur.items():
            if _pauli_commutes(p_key, gen_key):
                nxt[p_key] = nxt.get(p_key, 0.0) + coeff
            else:
                if abs(c_ang) > 1e-15:
                    nxt[p_key] = nxt.get(p_key, 0.0) + coeff * c_ang
                else:
                    omitted += abs(coeff * c_ang)
                if abs(s_ang) > 1e-15:
                    phase, qp_key = _pauli_mul(gen_key, p_key, num_qubits)
                    # i * phase is purely real (+1 or -1) when {Q, P} = 0
                    sign = float(np.real(1.0j * phase))
                    nxt[qp_key] = nxt.get(qp_key, 0.0) + coeff * s_ang * sign
                else:
                    omitted += abs(coeff * s_ang)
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
        return pruned, (math.sqrt(dropped_sq) + omitted) ** 2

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
    max_memory_mb: float | None = 256,
    max_dense_work: int | None = 100_000_000,
) -> SemanticDiffReport:
    """4-tier cross-framework equivalence certification & semantic diff.

    Accepts any pair of programs from OpenQML IR, Qiskit, PennyLane, Cirq, or OpenQASM 3:
    - Tier 1: Exact symplectic Clifford tableau conjugation of {X_k, Z_k}.
    - Tier 2: ZX-calculus miter reduction M = C_1^dag C_2 -> I.
    - Tier 3: Heisenberg Pauli-propagation with certified Hilbert-Schmidt truncation
      error bound eps_trunc and exact violating Pauli witness.
    - Tier 4: Exact numerical overlaps on independent interaction components, bounded
      by max_memory_mb and max_dense_work rather than a fixed register width.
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
    if max_dense_work is not None:
        max_dense_work = integer(max_dense_work, "max_dense_work", 1)
    resolve_memory_budget_bytes(max_memory_mb)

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

    obs_probes = None
    if observables is not None:
        obs_probes = []
        for o in observables:
            word = o.paulis if isinstance(o, PauliString) else str(o)
            if len(word) != n or set(word) - {"I", "X", "Y", "Z"}:
                raise ValidationError(
                    f"Observable {word!r} must be a length-{n} Pauli string over I, X, Y, Z."
                )
            scale = abs(o.coefficient) if isinstance(o, PauliString) else 1.0
            if scale:
                obs_probes.append((_pauli_key(word), scale))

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
        phase_err = 2 * abs(math.sin(gp_rem / 2))
        if phase_err <= atol:
            return SemanticDiffReport(
                status="equivalent",
                method="zx_miter",
                global_phase_diff=0.0,
                max_error_bound=phase_err,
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
        return SemanticDiffReport(
            status="non_equivalent",
            method="zx_miter",
            global_phase_diff=gp_rem,
            max_error_bound=phase_err,
            witness={"global_phase_diff": gp_rem},
        )

    # Tier 2 fast check: ZX miter reduction
    zx_miter_circ = miter
    # The ZX optimizer uses numerical angle tolerances. Restrict certification
    # through that shortcut to Clifford gate sets, not arbitrary near-zero angles.
    if ignore_global_phase and observables is None and _is_clifford_circuit(miter):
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

    # Full comparison only needs generator probes on wires touched by the miter.
    if obs_probes is not None:
        probes = obs_probes
    else:
        active = sorted(
            {q for op in zx_miter_circ.operations if op.name != "barrier" for q in op.qubits}
        )
        probes = [((1 << q, 0), 1.0) for q in active] + [((0, 1 << q), 1.0) for q in active]

    is_cliff = _is_clifford_circuit(c1) and _is_clifford_circuit(c2)
    method: Literal["symplectic", "pauli_propagation", "dense"] = (
        "symplectic" if is_cliff else "pauli_propagation"
    )

    pauli_inconclusive = None
    try:
        max_diff = 0.0
        max_trunc = 0.0
        generator_weight_bound = 0.0
        for p_key, scale in probes:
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
            diff_norm = scale * math.sqrt(diff_sq)
            trunc_err *= scale
            max_diff = max(max_diff, diff_norm)
            max_trunc = max(max_trunc, trunc_err)
            if obs_probes is None:
                # ||[P, M]|| <= 2 ||M - exp(i*phase) I|| in normalized HS norm.
                # Every nonidentity Pauli coefficient of M anticommutes with at
                # least one generator; sum the generator upper bounds.
                generator_weight_bound += (0.5 * (diff_norm + trunc_err)) ** 2
                lower = max(0.0, 0.5 * (diff_norm - trunc_err))
                upper = math.sqrt(2.0) if ignore_global_phase else 2.0
            else:
                lower = max(0.0, diff_norm - trunc_err)
                upper = diff_norm + trunc_err
            if lower > atol:
                witness = {
                    "probe_pauli": _key_to_label(p_key, n),
                    "propagated_terms": {_key_to_label(k, n): round(v, 8) for k, v in cur.items()},
                    "hs_distance": diff_norm,
                    "truncation_bound": trunc_err,
                }
                if obs_probes is None:
                    witness["unitary_error_lower_bound"] = lower
                return SemanticDiffReport(
                    status="non_equivalent",
                    method=method,
                    global_phase_diff=None,
                    max_error_bound=upper,
                    witness=witness,
                )

        if obs_probes is None:
            weight = min(1.0, generator_weight_bound)
            aligned_bound = math.sqrt(2 * weight / (1 + math.sqrt(1 - weight)))
            error_bound = aligned_bound if ignore_global_phase else 2.0
        else:
            aligned_bound = error_bound = max_diff + max_trunc

        # Resolve inconclusive bounds or an unchecked global phase numerically.
        if aligned_bound > atol:
            pauli_inconclusive = SemanticDiffReport(
                status="inconclusive",
                method=method,
                global_phase_diff=None,
                max_error_bound=error_bound,
                witness={"hs_distance": max_diff, "truncation_bound": max_trunc},
            )
        elif ignore_global_phase or obs_probes is not None:
            return SemanticDiffReport(
                status="equivalent_up_to_global_phase",
                method=method,
                global_phase_diff=None,
                max_error_bound=error_bound,
                witness=None,
            )
    except ValidationError:
        pass

    try:
        return _dense_diff(
            c1, c2, obs_probes, ignore_global_phase, atol, max_memory_mb, max_dense_work
        )
    except ResourceError as exc:
        if pauli_inconclusive is not None:
            return pauli_inconclusive
        return SemanticDiffReport(
            status="inconclusive",
            method="pauli_propagation",
            global_phase_diff=None,
            max_error_bound=float("inf"),
            witness={"reason": "dense_resource_budget", "detail": str(exc)},
        )


__all__ = [
    "SemanticDiffReport",
    "semantic_diff",
]
