"""ZX-calculus phase-gadget fusion, phase-polynomial Gray-Synth, and CNOT-count optimization."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np

from ..errors import ValidationError
from ..ir.compiler import CircuitStats, circuit_stats
from ..ir.core import UNITARY_GATES, Circuit, Operation, integer
from ..ir.parameters import Expression, real

_PI = math.pi
_TWO_PI = 2.0 * math.pi


def _wrap_angle(theta: float) -> float:
    return float(math.remainder(float(theta), _TWO_PI))


def _as_exact_dyadic(theta: float, tol: float = 1e-11) -> Fraction | None:
    """Detect if theta / pi is an exact dyadic rational k / 2^m (Clifford+T)."""
    ratio = _wrap_angle(theta) / _PI
    for denom in (1, 2, 4, 8, 16):
        k = round(ratio * denom)
        if abs(ratio - k / denom) <= tol:
            return Fraction(k, denom)
    return None


def _is_numeric_op(op: Operation) -> bool:
    return all(
        isinstance(p, (int, float)) or (isinstance(p, Expression) and not p.parameters)
        for p in op.params
    )


def _eval_angle(p: float | Expression) -> float:
    if isinstance(p, Expression):
        return float(p.evaluate({}))
    return float(p)


@dataclass(frozen=True)
class ZXOptimizationResult:
    """Summary of ZX-inspired phase-polynomial and Clifford+T circuit optimization."""

    circuit: Circuit
    before: CircuitStats
    after: CircuitStats
    t_count_delta: int
    cnot_count_delta: int
    rewrites_applied: int


def _count_t_gates(circuit: Circuit) -> int:
    total = 0
    for _, op in circuit.walk_operations():
        if op.name in {"t", "tdg"}:
            total += 1
        elif op.name in {"rz", "p"} and _is_numeric_op(op):
            dy = _as_exact_dyadic(_eval_angle(op.params[0]))
            if dy is not None and dy.denominator == 4:
                total += 1
    return total


def _count_cnots(circuit: Circuit) -> int:
    return sum(1 for _, op in circuit.walk_operations() if op.name in {"cx", "cz"})


def _pmh_synthesize_linear(linear_map: np.ndarray) -> list[tuple[int, int]]:
    """Patel-Markov-Hayes style Gaussian elimination over F_2 returning CNOT list (ctrl, tgt).

    Synthesizes a CNOT circuit implementing |x> -> |A x> for invertible A in GL_n(F_2).
    """
    A = (np.asarray(linear_map, dtype=np.uint8) & 1).copy()
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValidationError("linear_map must be square (n, n) over F_2.")
    # Apply row operations to reduce A to I_n; reverse them to build A from I_n.
    # Each row op R_tgt ^= R_ctrl on A corresponds to a CNOT(ctrl, tgt) on the left of A.
    # So if E_k ... E_1 A = I, then A = E_1^{-1} ... E_k^{-1} = E_1 ... E_k.
    ops_inv: list[tuple[int, int]] = []
    for col in range(n):
        pivot = None
        for row in range(col, n):
            if A[row, col]:
                pivot = row
                break
        if pivot is None:
            raise ValidationError("linear_map is singular over F_2.")
        if pivot != col:
            # Swap rows via 3 CNOTs: R_col ^= R_piv; R_piv ^= R_col; R_col ^= R_piv
            A[col] ^= A[pivot]
            ops_inv.append((pivot, col))
            A[pivot] ^= A[col]
            ops_inv.append((col, pivot))
            A[col] ^= A[pivot]
            ops_inv.append((pivot, col))
        for row in range(col + 1, n):
            if A[row, col]:
                A[row] ^= A[col]
                ops_inv.append((col, row))
    # Back-substitution
    for col in range(n - 1, -1, -1):
        for row in range(col - 1, -1, -1):
            if A[row, col]:
                A[row] ^= A[col]
                ops_inv.append((col, row))
    return list(reversed(ops_inv))


def synthesize_phase_polynomial(
    parities: Mapping[int, float],
    linear_map: np.ndarray,
    *,
    num_qubits: int | None = None,
) -> Circuit:
    """Synthesize a {CNOT, RZ} phase-polynomial subcircuit via Gray-Synth + F_2 synthesis.

    Implements U |x> = exp(-i/2 * sum_{y != 0} theta_y (x . y mod 2)) |A x>
    with exact global-phase tracking (up to global phase of RZ vs P).
    """
    A_raw = np.asarray(linear_map)
    if A_raw.ndim != 2 or A_raw.shape[0] != A_raw.shape[1] or A_raw.shape[0] < 1:
        raise ValidationError("linear_map must have shape (n, n) with n >= 1.")
    A = (A_raw.astype(np.uint8) & 1).copy()
    n = A.shape[0] if num_qubits is None else integer(num_qubits, "num_qubits", 1)
    if A.shape != (n, n):
        raise ValidationError("linear_map must have shape (n, n).")

    # Filter non-zero parities (wrap modulo 2 pi, tracking 2*pi*k -> (-1)^k global phase)
    active: dict[int, float] = {}
    rz_wrap_phase = 0.0
    for mask, theta in parities.items():
        m_int = integer(mask, "parity mask", 0)
        if m_int >= (1 << n):
            raise ValidationError(f"Parity mask {m_int} exceeds {n}-qubit range.")
        theta_val = real(theta)
        if m_int == 0:
            continue
        ang = _wrap_angle(theta_val)
        k_turns = int(round((theta_val - ang) / _TWO_PI))
        if k_turns & 1:
            rz_wrap_phase += _PI
        if abs(ang) > 1e-12:
            active[m_int] = ang

    # Maintain current wire basis state B (row i = parity bitmask currently on wire i), initially
    # I_n
    basis = np.eye(n, dtype=np.uint8)
    circuit = Circuit(n)
    emitted_shift = 0.0

    def _apply_cx(ctrl: int, tgt: int) -> None:
        nonlocal circuit
        basis[tgt] ^= basis[ctrl]
        circuit = circuit.cx(ctrl, tgt)

    def _emit_z_angle(q: int, angle: float) -> None:
        nonlocal circuit, emitted_shift
        dy = _as_exact_dyadic(angle)
        if dy is not None:
            num = dy.numerator % (2 * dy.denominator)
            den = dy.denominator
            if num == 0:
                return
            if den == 1 and num == 1:
                circuit = circuit.z(q)
                emitted_shift += 0.5 * _PI if dy.numerator > 0 else -0.5 * _PI
                return
            if den == 2 and num == 1:
                circuit = circuit.s(q)
                emitted_shift += 0.25 * _PI
                return
            if den == 2 and num == 3:
                circuit = circuit.sdg(q)
                emitted_shift -= 0.25 * _PI
                return
            if den == 4 and num == 1:
                circuit = circuit.t(q)
                emitted_shift += 0.125 * _PI
                return
            if den == 4 and num == 7:
                circuit = circuit.tdg(q)
                emitted_shift -= 0.125 * _PI
                return
        circuit = circuit.rz(angle, q)

    # Order parities by Gray-code-like Hamming proximity to minimize CNOTs
    remaining = dict(active)
    while remaining:
        # Check if any remaining parity is already realized on a single wire
        realized = False
        for q in range(n):
            row_mask = int(sum((int(basis[q, b]) << b) for b in range(n)))
            if row_mask in remaining:
                _emit_z_angle(q, remaining.pop(row_mask))
                realized = True
                break
        if realized:
            continue

        # Express each remaining parity y in current basis: c @ basis = y (mod 2)
        # Solve basis.T @ c = y_vec over F_2 by inverting basis.T once
        inv_bt = _invert_f2(basis.T)
        # Pick parity with smallest Hamming weight in current basis (fewest CNOTs to synthesize!)
        best_mask = None
        best_coeffs = None
        best_wt = n + 1
        for mask in remaining:
            y_vec = np.array([(mask >> b) & 1 for b in range(n)], dtype=np.uint8)
            c_vec = (inv_bt @ y_vec) & 1
            wt = int(np.sum(c_vec))
            if wt < best_wt:
                best_wt = wt
                best_mask = mask
                best_coeffs = c_vec
        assert best_mask is not None and best_coeffs is not None
        wires = [q for q in range(n) if best_coeffs[q]]
        tgt = wires[-1]
        for ctrl in wires[:-1]:
            _apply_cx(ctrl, tgt)
        _emit_z_angle(tgt, remaining.pop(best_mask))

    # Finally map current basis B -> target linear_map A: we need M B = A => M = A B^{-1}
    inv_b = _invert_f2(basis)
    transform = (A @ inv_b) & 1
    for ctrl, tgt in _pmh_synthesize_linear(transform):
        _apply_cx(ctrl, tgt)

    net_gphase = _wrap_angle(rz_wrap_phase - emitted_shift)
    if abs(net_gphase) > 1e-12:
        circuit = circuit.with_global_phase(net_gphase)
    return circuit


def _invert_f2(mat: np.ndarray) -> np.ndarray:
    A = (np.asarray(mat, dtype=np.uint8) & 1).copy()
    n = A.shape[0]
    aug = np.concatenate([A, np.eye(n, dtype=np.uint8)], axis=1)
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r, col]:
                pivot = r
                break
        if pivot is None:
            raise ValidationError("Matrix is singular over F_2.")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]]
        for r in range(n):
            if r != col and aug[r, col]:
                aug[r] ^= aug[col]
    return aug[:, n:]


def _is_phase_poly_op(op: Operation) -> bool:
    if op.name == "cx":
        return True
    if op.name in {"z", "s", "sdg", "t", "tdg"}:
        return True
    if op.name in {"rz", "p"} and _is_numeric_op(op):
        return True
    return False


def _op_z_angle(op: Operation) -> float:
    if op.name == "z":
        return _PI
    if op.name == "s":
        return 0.5 * _PI
    if op.name == "sdg":
        return -0.5 * _PI
    if op.name == "t":
        return 0.25 * _PI
    if op.name == "tdg":
        return -0.25 * _PI
    return _eval_angle(op.params[0])


def _optimize_phase_poly_segment(
    ops: Sequence[Operation], num_qubits: int
) -> tuple[list[Operation], int, float]:
    """Optimize a maximal {CNOT, RZ/Z/S/T/P} segment via exact phase-polynomial fusion."""
    basis = np.eye(num_qubits, dtype=np.uint8)
    parities: dict[int, float] = {}
    phase_shift = 0.0

    for op in ops:
        if op.name == "cx":
            c, t = op.qubits
            basis[t] ^= basis[c]
        else:
            q = op.qubits[0]
            ang = _op_z_angle(op)
            # P(theta) = exp(i theta / 2) RZ(theta)
            if op.name in {"p", "s", "sdg", "t", "tdg", "z"}:
                phase_shift += 0.5 * ang
            mask = int(sum((int(basis[q, b]) << b) for b in range(num_qubits)))
            parities[mask] = parities.get(mask, 0.0) + ang

    synth = synthesize_phase_polynomial(parities, basis, num_qubits=num_qubits)
    # synth.global_phase already includes 2*pi*k wrap parity and P/Z/S/T vs RZ offset
    net_phase = _wrap_angle(phase_shift + float(synth.global_phase.evaluate({})))

    # Only adopt synthesized segment if it reduces CNOT count or total gate count (never bloat!)
    orig_cx = sum(1 for o in ops if o.name == "cx")
    new_cx = sum(1 for o in synth.operations if o.name == "cx")
    if new_cx < orig_cx or (new_cx == orig_cx and len(synth.operations) < len(ops)):
        return list(synth.operations), 1, net_phase
    return list(ops), 0, 0.0


def _local_zx_rewrite_segment(
    ops: Sequence[Operation], num_qubits: int
) -> tuple[list[Operation], int, float]:
    """Apply ZX-inspired Hadamard-conjugation (H-CZ-H = CX, H-RZ-H = RX), spider fusion &
    phase-poly.
    """
    work = list(ops)
    rewrites = 0
    gphase = 0.0

    # Pass 1: H-CZ-H -> CX and adjacent single-qubit spider fusion
    changed = True
    while changed:
        changed = False
        out: list[Operation] = []
        i = 0
        m = len(work)
        while i < m:
            op = work[i]
            # H-H cancellation
            if (
                i + 1 < m
                and op.name == "h"
                and work[i + 1].name == "h"
                and op.qubits == work[i + 1].qubits
            ):
                i += 2
                rewrites += 1
                changed = True
                continue
            # CX-CX cancellation
            if (
                i + 1 < m
                and op.name == "cx"
                and work[i + 1].name == "cx"
                and op.qubits == work[i + 1].qubits
            ):
                i += 2
                rewrites += 1
                changed = True
                continue
            # CZ-CZ cancellation
            if (
                i + 1 < m
                and op.name == "cz"
                and work[i + 1].name == "cz"
                and set(op.qubits) == set(work[i + 1].qubits)
            ):
                i += 2
                rewrites += 1
                changed = True
                continue
            # Adjacent same-axis rotation fusion (spider fusion)
            if (
                i + 1 < m
                and op.name in {"rx", "ry", "rz"}
                and work[i + 1].name == op.name
                and op.qubits == work[i + 1].qubits
                and _is_numeric_op(op)
                and _is_numeric_op(work[i + 1])
            ):
                raw_sum = _eval_angle(op.params[0]) + _eval_angle(work[i + 1].params[0])
                ang = _wrap_angle(raw_sum)
                k_turns = int(round((raw_sum - ang) / _TWO_PI))
                if k_turns & 1:
                    gphase += _PI
                if abs(ang) > 1e-12:
                    out.append(Operation(op.name, op.qubits, (ang,)))
                i += 2
                rewrites += 1
                changed = True
                continue
            # H - RX(a) - H -> RZ(a) (ZX color change)
            if (
                i + 2 < m
                and op.name == "h"
                and work[i + 1].name == "rx"
                and work[i + 2].name == "h"
                and op.qubits == work[i + 1].qubits == work[i + 2].qubits
            ):
                out.append(Operation("rz", op.qubits, work[i + 1].params))
                i += 3
                rewrites += 1
                changed = True
                continue
            # H(t) - CZ(c, t) - H(t) -> CX(c, t)
            if (
                i + 2 < m
                and op.name == "h"
                and work[i + 1].name == "cz"
                and work[i + 2].name == "h"
                and op.qubits == work[i + 2].qubits
                and op.qubits[0] in work[i + 1].qubits
            ):
                tgt = op.qubits[0]
                ctrl = (
                    work[i + 1].qubits[1] if work[i + 1].qubits[0] == tgt else work[i + 1].qubits[0]
                )
                out.append(Operation("cx", (ctrl, tgt)))
                i += 3
                rewrites += 1
                changed = True
                continue
            out.append(op)
            i += 1
        work = out

    # Pass 2: Extract maximal {CNOT, RZ/Z/S/T/P} phase-polynomial blocks and optimize
    final_ops: list[Operation] = []
    buf: list[Operation] = []

    def _flush() -> None:
        nonlocal rewrites, gphase
        if not buf:
            return
        if len(buf) >= 2:
            opt_ops, rw, ph = _optimize_phase_poly_segment(buf, num_qubits)
            final_ops.extend(opt_ops)
            rewrites += rw
            gphase += ph
        else:
            final_ops.extend(buf)
        buf.clear()

    for op in work:
        if _is_phase_poly_op(op):
            buf.append(op)
        else:
            _flush()
            final_ops.append(op)
    _flush()

    return final_ops, rewrites, _wrap_angle(gphase)


def optimize_zx(
    circuit: Circuit,
    *,
    strategy: Literal["full_reduce", "phase_poly"] = "full_reduce",
    preserve_control_flow: bool = True,
) -> ZXOptimizationResult:
    """Optimize a Circuit using ZX color-change, spider fusion, and phase-polynomial synthesis.

    Strictly preserves non-unitary boundaries (measure, reset, barrier, channels,
    if_else, while_loop) and tracks global phase accurately.
    """
    if not isinstance(circuit, Circuit):
        raise ValidationError("circuit must be an OpenQML Circuit.")
    if strategy not in {"full_reduce", "phase_poly"}:
        raise ValidationError("strategy must be 'full_reduce' or 'phase_poly'.")

    before_stats = circuit_stats(circuit)
    t_before = _count_t_gates(circuit)
    cx_before = _count_cnots(circuit)

    # First run OpenQML's native simplify pass if pure unitary and no control flow
    base = circuit
    total_rewrites = 0
    total_phase = 0.0

    # Partition operations into maximal straight-line unitary segments
    new_ops: list[Operation] = []
    seg: list[Operation] = []

    def _flush_seg() -> None:
        nonlocal total_rewrites, total_phase
        if not seg:
            return
        if strategy == "full_reduce":
            opt_seg, rw, ph = _local_zx_rewrite_segment(seg, base.num_qubits)
        else:
            # Pure phase-poly pass over {CNOT, RZ/Z/S/T/P} runs
            opt_seg = []
            rw = 0
            ph = 0.0
            pbuf: list[Operation] = []
            for o in seg:
                if _is_phase_poly_op(o):
                    pbuf.append(o)
                else:
                    if len(pbuf) >= 2:
                        s_ops, s_rw, s_ph = _optimize_phase_poly_segment(pbuf, base.num_qubits)
                        opt_seg.extend(s_ops)
                        rw += s_rw
                        ph += s_ph
                    else:
                        opt_seg.extend(pbuf)
                    pbuf.clear()
                    opt_seg.append(o)
            if len(pbuf) >= 2:
                s_ops, s_rw, s_ph = _optimize_phase_poly_segment(pbuf, base.num_qubits)
                opt_seg.extend(s_ops)
                rw += s_rw
                ph += s_ph
            else:
                opt_seg.extend(pbuf)
        new_ops.extend(opt_seg)
        total_rewrites += rw
        total_phase += ph
        seg.clear()

    for op in base.operations:
        if op.name not in UNITARY_GATES or op.condition is not None or op.blocks:
            _flush_seg()
            if preserve_control_flow and op.blocks:
                # Recursively optimize sub-blocks inside if_else / while_loop
                blk_results = tuple(
                    optimize_zx(blk, strategy=strategy, preserve_control_flow=True)
                    for blk in op.blocks
                )
                total_rewrites += sum(r.rewrites_applied for r in blk_results)
                new_blocks = tuple(r.circuit for r in blk_results)
                new_ops.append(
                    Operation(
                        op.name,
                        op.qubits,
                        op.params,
                        op.clbits,
                        op.matrix,
                        op.kraus,
                        op.condition,
                        new_blocks,
                    )
                )
            else:
                new_ops.append(op)
        else:
            seg.append(op)
    _flush_seg()

    result_circuit = Circuit(
        base.num_qubits,
        operations=tuple(new_ops),
        num_clbits=base.num_clbits,
        global_phase=base.global_phase + total_phase,
    )
    after_stats = circuit_stats(result_circuit)
    t_after = _count_t_gates(result_circuit)
    cx_after = _count_cnots(result_circuit)
    return ZXOptimizationResult(
        circuit=result_circuit,
        before=before_stats,
        after=after_stats,
        t_count_delta=t_after - t_before,
        cnot_count_delta=cx_after - cx_before,
        rewrites_applied=total_rewrites,
    )


__all__ = [
    "ZXOptimizationResult",
    "optimize_zx",
    "synthesize_phase_polynomial",
]
