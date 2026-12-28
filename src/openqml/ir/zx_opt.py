"""ZX-calculus phase-gadget fusion, phase-polynomial Gray-Synth, graph-state reduction, and CNOT
optimization.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np

from ..errors import ResourceError, ValidationError
from ..ir.compiler import CircuitStats, circuit_stats, decompose
from ..ir.core import UNITARY_GATES, Circuit, Operation, integer
from ..ir.parameters import Expression, real

_PI = math.pi
_TWO_PI = 2.0 * math.pi
_HALF_PI = 0.5 * math.pi
_QUARTER_PI = 0.25 * math.pi
_EIGHTH_PI = 0.125 * math.pi
_INV_PI = 1.0 / math.pi
_INV_TWO_PI = 1.0 / _TWO_PI

_DYADIC_DENOMS = (1, 2, 4, 8, 16)
_ROT_AXES = frozenset({"rx", "ry", "rz"})
_PHASE_GATE_NAMES = frozenset({"z", "s", "sdg", "t", "tdg"})
_PHASE_SHIFT_NAMES = frozenset({"p", "s", "sdg", "t", "tdg", "z"})
_T_GATE_NAMES = frozenset({"t", "tdg"})
_RZ_P_NAMES = frozenset({"rz", "p"})
_CNOT_LIKE_NAMES = frozenset({"cx", "cz"})

_SPIDER_BOUNDARY = 0
_SPIDER_Z = 1
_SPIDER_X = 2


def _wrap_angle(theta: float) -> float:
    return float(math.remainder(float(theta), _TWO_PI))


def _as_exact_dyadic(theta: float, tol: float = 1e-11) -> Fraction | None:
    """Detect if theta / pi is an exact dyadic rational k / 2^m (Clifford+T)."""
    ratio = math.remainder(float(theta), _TWO_PI) * _INV_PI
    for denom in _DYADIC_DENOMS:
        k = round(ratio * denom)
        if abs(ratio - k / denom) <= tol:
            return Fraction(k, denom)
    return None


def _is_t_angle(theta: float, tol: float = 1e-11) -> bool:
    """Fast check for odd multiples of pi / 4 without Fraction allocation."""
    ratio = math.remainder(float(theta), _TWO_PI) * _INV_PI
    k4 = round(ratio * 4.0)
    return bool((k4 & 1) and abs(ratio - k4 * 0.25) <= tol)


def _is_numeric_op(op: Operation) -> bool:
    for p in op.params:
        if isinstance(p, (int, float)):
            continue
        if isinstance(p, Expression) and not p.parameters:
            continue
        return False
    return True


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


def _count_t_and_cnots(circuit: Circuit) -> tuple[int, int]:
    t_total = 0
    cx_total = 0
    for _, op in circuit.walk_operations():
        name = op.name
        if name in _T_GATE_NAMES:
            t_total += 1
        elif name in _CNOT_LIKE_NAMES:
            cx_total += 1
        elif name in _RZ_P_NAMES and _is_numeric_op(op):
            if _is_t_angle(_eval_angle(op.params[0])):
                t_total += 1
    return t_total, cx_total


def _count_t_gates(circuit: Circuit) -> int:
    return _count_t_and_cnots(circuit)[0]


def _count_cnots(circuit: Circuit) -> int:
    return _count_t_and_cnots(circuit)[1]


def _matrix_to_bitmasks(mat: np.ndarray) -> list[int]:
    """Pack an (n, n) binary matrix into n Python arbitrary-precision integer row bitmasks."""
    n = mat.shape[0]
    a = np.ascontiguousarray(mat, dtype=np.uint8) & 1
    packed = np.packbits(a, axis=1, bitorder="little")
    if n <= 64:
        nb = packed.shape[1]
        if nb < 8:
            buf = np.zeros((n, 8), dtype=np.uint8)
            buf[:, :nb] = packed
            return buf.view(np.uint64).ravel().tolist()
        return packed.view(np.uint64).ravel().tolist()
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def _bitmasks_to_matrix(rows: Sequence[int], n: int) -> np.ndarray:
    """Unpack n integer row bitmasks into an (n, n) uint8 binary matrix."""
    if n <= 64:
        arr = np.array(rows, dtype=np.uint64)
        packed = arr.view(np.uint8).reshape(n, 8)
        return np.unpackbits(packed, axis=1, bitorder="little")[:, :n].copy()
    nbytes = (n + 7) >> 3
    raw = b"".join(int(r).to_bytes(nbytes, "little") for r in rows)
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(n, nbytes)
    return np.unpackbits(packed, axis=1, bitorder="little")[:, :n].copy()


def _invert_f2_masks(rows: Sequence[int], n: int) -> list[int]:
    """Invert an n x n binary matrix over F_2 using bit-packed row operations."""
    a = list(rows)
    inv = [1 << i for i in range(n)]
    for col in range(n):
        bit = 1 << col
        pivot = -1
        for r in range(col, n):
            if a[r] & bit:
                pivot = r
                break
        if pivot < 0:
            raise ValidationError("Matrix is singular over F_2.")
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            inv[col], inv[pivot] = inv[pivot], inv[col]
        a_col = a[col]
        inv_col = inv[col]
        for r in range(n):
            if r != col and (a[r] & bit):
                a[r] ^= a_col
                inv[r] ^= inv_col
    return inv


def _matmul_f2_masks(a_rows: Sequence[int], b_rows: Sequence[int]) -> list[int]:
    """Multiply two bit-packed F_2 matrices A @ B where rows are bitmasks."""
    res: list[int] = []
    for a_row in a_rows:
        acc = 0
        m = a_row
        while m:
            lsb = m & -m
            acc ^= b_rows[lsb.bit_length() - 1]
            m ^= lsb
        res.append(acc)
    return res


def _pmh_synthesize_linear_masks(rows: Sequence[int], n: int) -> list[tuple[int, int]]:
    """Patel-Markov-Hayes block Gaussian elimination over F_2 using integer row bitmasks.

    Synthesizes a CNOT circuit implementing |x> -> |A x> for invertible A in GL_n(F_2).
    """
    a = list(rows)
    ops_inv: list[tuple[int, int]] = []
    sec_size = max(2, int(math.log2(n) * 0.5)) if n >= 8 else 1

    # Forward elimination (lower-triangular reduction)
    sec_start = 0
    while sec_start < n:
        sec_end = min(sec_start + sec_size, n)
        width = sec_end - sec_start
        if width > 1:
            sec_mask = (1 << width) - 1
            seen: dict[int, int] = {}
            for row in range(sec_start, n):
                pat = (a[row] >> sec_start) & sec_mask
                if pat:
                    prev = seen.get(pat)
                    if prev is not None:
                        a[row] ^= a[prev]
                        ops_inv.append((prev, row))
                    else:
                        seen[pat] = row
        for col in range(sec_start, sec_end):
            bit = 1 << col
            if not (a[col] & bit):
                pivot = -1
                for row in range(col + 1, n):
                    if a[row] & bit:
                        pivot = row
                        break
                if pivot < 0:
                    raise ValidationError("linear_map is singular over F_2.")
                a[col] ^= a[pivot]
                ops_inv.append((pivot, col))
            a_col = a[col]
            for row in range(col + 1, n):
                if a[row] & bit:
                    a[row] ^= a_col
                    ops_inv.append((col, row))
        sec_start = sec_end

    # Back-substitution (upper-triangular reduction)
    sec_end = n
    while sec_end > 0:
        sec_start = max(0, sec_end - sec_size)
        width = sec_end - sec_start
        if width > 1 and sec_start > 0:
            sec_mask = (1 << width) - 1
            seen = {}
            for row in range(sec_start - 1, -1, -1):
                pat = (a[row] >> sec_start) & sec_mask
                if pat:
                    prev = seen.get(pat)
                    if prev is not None:
                        a[row] ^= a[prev]
                        ops_inv.append((prev, row))
                    else:
                        seen[pat] = row
        for col in range(sec_end - 1, sec_start - 1, -1):
            bit = 1 << col
            a_col = a[col]
            for row in range(col - 1, -1, -1):
                if a[row] & bit:
                    a[row] ^= a_col
                    ops_inv.append((col, row))
        sec_end = sec_start

    ops_inv.reverse()
    return ops_inv


def _pmh_synthesize_linear(linear_map: np.ndarray) -> list[tuple[int, int]]:
    """Patel-Markov-Hayes style Gaussian elimination over F_2 returning CNOT list (ctrl, tgt).

    Synthesizes a CNOT circuit implementing |x> -> |A x> for invertible A in GL_n(F_2).
    """
    A = np.asarray(linear_map)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValidationError("linear_map must be square (n, n) over F_2.")
    n = A.shape[0]
    if n == 0:
        return []
    return _pmh_synthesize_linear_masks(_matrix_to_bitmasks(A), n)


def _emit_z_angle_op(ops_out: list[Operation], q: int, angle: float) -> float:
    """Append the canonical Z-rotation gate for angle on qubit q and return its phase shift."""
    ratio = math.remainder(angle, _TWO_PI) * _INV_PI
    k4 = round(ratio * 4.0)
    if abs(ratio - k4 * 0.25) <= 1e-11:
        mod8 = k4 & 7
        if mod8 == 0:
            return 0.0
        if mod8 == 4:
            ops_out.append(Operation("z", (q,)))
            return _HALF_PI if k4 > 0 else -_HALF_PI
        if mod8 == 2:
            ops_out.append(Operation("s", (q,)))
            return _QUARTER_PI
        if mod8 == 6:
            ops_out.append(Operation("sdg", (q,)))
            return -_QUARTER_PI
        if mod8 == 1:
            ops_out.append(Operation("t", (q,)))
            return _EIGHTH_PI
        if mod8 == 7:
            ops_out.append(Operation("tdg", (q,)))
            return -_EIGHTH_PI
    ops_out.append(Operation("rz", (q,), (angle,)))
    return 0.0


def _classify_z_angle(angle: float) -> tuple[str, float, float]:
    """Return (gate_name, angle_or_zero, phase_shift) without allocating Operation."""
    ratio = math.remainder(angle, _TWO_PI) * _INV_PI
    k4 = round(ratio * 4.0)
    if abs(ratio - k4 * 0.25) <= 1e-11:
        mod8 = k4 & 7
        if mod8 == 0:
            return ("", 0.0, 0.0)
        if mod8 == 4:
            return ("z", 0.0, _HALF_PI if k4 > 0 else -_HALF_PI)
        if mod8 == 2:
            return ("s", 0.0, _QUARTER_PI)
        if mod8 == 6:
            return ("sdg", 0.0, -_QUARTER_PI)
        if mod8 == 1:
            return ("t", 0.0, _EIGHTH_PI)
        if mod8 == 7:
            return ("tdg", 0.0, -_EIGHTH_PI)
    return ("rz", angle, 0.0)


def _synthesize_phase_polynomial_plan(
    active: Sequence[tuple[int, float]],
    target_masks: Sequence[int],
    n: int,
    rz_wrap_phase: float,
) -> tuple[list[tuple[str, int, int, float]], int, float]:
    """Plan bitmask Gray-Synth + F_2 synthesis as lightweight tuples (name, q0, q1, angle)."""
    basis_masks = [1 << q for q in range(n)]
    plan: list[tuple[str, int, int, float]] = []
    emitted_shift = 0.0
    cx_count = 0

    rem_c = [m for m, _ in active]
    rem_ang = [a for _, a in active]

    while rem_c:
        # Select minimum-weight parity in current basis (short-circuit on weight 1)
        best_idx = 0
        best_wt = n + 1
        for idx, c in enumerate(rem_c):
            wt = c.bit_count()
            if wt == 1:
                best_idx = idx
                best_wt = 1
                break
            if wt < best_wt:
                best_wt = wt
                best_idx = idx

        last_idx = len(rem_c) - 1
        c = rem_c[best_idx]
        ang = rem_ang[best_idx]
        if best_idx != last_idx:
            rem_c[best_idx] = rem_c[last_idx]
            rem_ang[best_idx] = rem_ang[last_idx]
        rem_c.pop()
        rem_ang.pop()

        tgt = c.bit_length() - 1
        if best_wt == 1:
            gname, gang, shift = _classify_z_angle(ang)
            if gname:
                plan.append((gname, tgt, -1, gang))
                emitted_shift += shift
            continue

        tgt_bit = 1 << tgt
        xor_mask = c ^ tgt_bit
        ctrl_bits = xor_mask
        while ctrl_bits:
            lsb = ctrl_bits & -ctrl_bits
            ctrl = lsb.bit_length() - 1
            basis_masks[tgt] ^= basis_masks[ctrl]
            plan.append(("cx", ctrl, tgt, 0.0))
            cx_count += 1
            ctrl_bits ^= lsb

        gname, gang, shift = _classify_z_angle(ang)
        if gname:
            plan.append((gname, tgt, -1, gang))
            emitted_shift += shift

        if rem_c:
            rem_c = [rc ^ xor_mask if (rc & tgt_bit) else rc for rc in rem_c]

    inv_b = _invert_f2_masks(basis_masks, n)
    transform = _matmul_f2_masks(target_masks, inv_b)
    for ctrl, tgt in _pmh_synthesize_linear_masks(transform, n):
        plan.append(("cx", ctrl, tgt, 0.0))
        cx_count += 1

    net_gphase = _wrap_angle(rz_wrap_phase - emitted_shift)
    return plan, cx_count, net_gphase


def _materialize_plan(plan: Sequence[tuple[str, int, int, float]]) -> list[Operation]:
    ops_out: list[Operation] = []
    for gname, q0, q1, gang in plan:
        if gname == "cx":
            ops_out.append(Operation("cx", (q0, q1)))
        elif gname == "rz":
            ops_out.append(Operation("rz", (q0,), (gang,)))
        else:
            ops_out.append(Operation(gname, (q0,)))
    return ops_out


def _synthesize_phase_polynomial_core(
    active: Sequence[tuple[int, float]],
    target_masks: Sequence[int],
    n: int,
    rz_wrap_phase: float,
) -> tuple[list[Operation], float]:
    """Core bitmask Gray-Synth + F_2 synthesis returning (operations, net_global_phase)."""
    plan, _, net_gphase = _synthesize_phase_polynomial_plan(active, target_masks, n, rz_wrap_phase)
    return _materialize_plan(plan), net_gphase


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
    n = A_raw.shape[0] if num_qubits is None else integer(num_qubits, "num_qubits", 1)
    if A_raw.shape != (n, n):
        raise ValidationError("linear_map must have shape (n, n).")

    target_masks = _matrix_to_bitmasks(A_raw)
    max_mask = 1 << n

    # Filter non-zero parities (wrap modulo 2 pi, tracking 2*pi*k -> (-1)^k global phase)
    active: list[tuple[int, float]] = []
    rz_wrap_phase = 0.0
    for mask, theta in parities.items():
        m_int = integer(mask, "parity mask", 0)
        if m_int >= max_mask:
            raise ValidationError(f"Parity mask {m_int} exceeds {n}-qubit range.")
        theta_val = real(theta)
        if m_int == 0:
            continue
        ang = _wrap_angle(theta_val)
        k_turns = int(round((theta_val - ang) * _INV_TWO_PI))
        if k_turns & 1:
            rz_wrap_phase += _PI
        if abs(ang) > 1e-12:
            active.append((m_int, ang))

    ops_out, net_gphase = _synthesize_phase_polynomial_core(active, target_masks, n, rz_wrap_phase)
    if abs(net_gphase) > 1e-12:
        return Circuit(n, operations=tuple(ops_out), global_phase=net_gphase)
    return Circuit(n, operations=tuple(ops_out))


def _invert_f2(mat: np.ndarray) -> np.ndarray:
    A = np.asarray(mat)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValidationError("Matrix must be square over F_2.")
    n = A.shape[0]
    if n == 0:
        return np.empty((0, 0), dtype=np.uint8)
    inv_masks = _invert_f2_masks(_matrix_to_bitmasks(A), n)
    return _bitmasks_to_matrix(inv_masks, n)


def _is_phase_poly_op(op: Operation) -> bool:
    name = op.name
    if name == "cx" or name in _PHASE_GATE_NAMES:
        return True
    if name in _RZ_P_NAMES and _is_numeric_op(op):
        return True
    return False


def _op_z_angle(op: Operation) -> float:
    name = op.name
    if name == "z":
        return _PI
    if name == "s":
        return _HALF_PI
    if name == "sdg":
        return -_HALF_PI
    if name == "t":
        return _QUARTER_PI
    if name == "tdg":
        return -_QUARTER_PI
    return _eval_angle(op.params[0])


def _optimize_phase_poly_segment(
    ops: Sequence[Operation], num_qubits: int
) -> tuple[list[Operation], int, float]:
    """Optimize a maximal {CNOT, RZ/Z/S/T/P} segment via exact phase-polynomial fusion."""
    basis_masks = [1 << q for q in range(num_qubits)]
    parities: dict[int, float] = {}
    phase_shift = 0.0
    orig_cx = 0

    for op in ops:
        name = op.name
        if name == "cx":
            c, t = op.qubits
            basis_masks[t] ^= basis_masks[c]
            orig_cx += 1
        else:
            q = op.qubits[0]
            ang = _op_z_angle(op)
            if name in _PHASE_SHIFT_NAMES:
                phase_shift += 0.5 * ang
            mask = basis_masks[q]
            parities[mask] = parities.get(mask, 0.0) + ang

    active: list[tuple[int, float]] = []
    rz_wrap_phase = 0.0
    for mask, theta_val in parities.items():
        if mask == 0:
            continue
        ang = _wrap_angle(theta_val)
        k_turns = int(round((theta_val - ang) * _INV_TWO_PI))
        if k_turns & 1:
            rz_wrap_phase += _PI
        if abs(ang) > 1e-12:
            active.append((mask, ang))

    plan, new_cx, synth_gphase = _synthesize_phase_polynomial_plan(
        active, basis_masks, num_qubits, rz_wrap_phase
    )
    if new_cx < orig_cx or (new_cx == orig_cx and len(plan) < len(ops)):
        net_phase = _wrap_angle(phase_shift + synth_gphase)
        return _materialize_plan(plan), 1, net_phase
    return list(ops), 0, 0.0


def _local_zx_rewrite_segment(
    ops: Sequence[Operation], num_qubits: int
) -> tuple[list[Operation], int, float]:
    """Apply single-pass DAG worklist ZX rewrites (H-CZ-H = CX, H-RX-H = RZ, fusion) &
    phase-poly.
    """
    nodes: list[Operation | None] = []
    prev_on_wire: list[list[int]] = []
    last = [-1] * num_qubits
    rewrites = 0
    gphase = 0.0

    pending: list[Operation] = []

    for orig_op in ops:
        pending.append(orig_op)
        while pending:
            cur = pending.pop()
            name = cur.name
            qubits = cur.qubits

            if len(qubits) == 1:
                q = qubits[0]
                p = last[q]
                if p != -1:
                    prev_op = nodes[p]
                    assert prev_op is not None
                    pname = prev_op.name

                    if name == "h":
                        # H(q) - H(q) -> I
                        if pname == "h":
                            nodes[p] = None
                            last[q] = prev_on_wire[p][0]
                            rewrites += 1
                            continue
                        # H(q) - RX(a, q) - H(q) -> RZ(a, q)
                        if pname == "rx":
                            pp = prev_on_wire[p][0]
                            if pp != -1:
                                pprev = nodes[pp]
                                if pprev is not None and pprev.name == "h":
                                    nodes[p] = None
                                    nodes[pp] = None
                                    last[q] = prev_on_wire[pp][0]
                                    rewrites += 1
                                    pending.append(Operation("rz", (q,), prev_op.params))
                                    continue
                        # H(q) - X(q) - H(q) -> Z(q)
                        if pname == "x":
                            pp = prev_on_wire[p][0]
                            if pp != -1:
                                pprev = nodes[pp]
                                if pprev is not None and pprev.name == "h":
                                    nodes[p] = None
                                    nodes[pp] = None
                                    last[q] = prev_on_wire[pp][0]
                                    rewrites += 1
                                    pending.append(Operation("z", (q,)))
                                    continue
                        # H(t) - CZ(c, t) - H(t) -> CX(c, t)
                        if pname == "cz":
                            wire_pos = 0 if prev_op.qubits[0] == q else 1
                            pp = prev_on_wire[p][wire_pos]
                            if pp != -1:
                                pprev = nodes[pp]
                                if pprev is not None and pprev.name == "h":
                                    other = prev_op.qubits[1 - wire_pos]
                                    prev_q = prev_on_wire[pp][0]
                                    prev_other = prev_on_wire[p][1 - wire_pos]
                                    nodes[pp] = None
                                    rewrites += 1
                                    if last[other] == p:
                                        # Both wires have CZ at frontier: re-emit CX onto pending
                                        nodes[p] = None
                                        last[q] = prev_q
                                        last[other] = prev_other
                                        pending.append(Operation("cx", (other, q)))
                                    else:
                                        # Update CZ -> CX in place to preserve wire `other` order
                                        nodes[p] = Operation("cx", (other, q))
                                        prev_on_wire[p] = [prev_other, prev_q]
                                    continue

                    # Same-axis numeric rotation spider fusion
                    if (
                        name in _ROT_AXES
                        and pname == name
                        and _is_numeric_op(cur)
                        and _is_numeric_op(prev_op)
                    ):
                        raw_sum = _eval_angle(prev_op.params[0]) + _eval_angle(cur.params[0])
                        ang = _wrap_angle(raw_sum)
                        k_turns = int(round((raw_sum - ang) * _INV_TWO_PI))
                        if k_turns & 1:
                            gphase += _PI
                        nodes[p] = None
                        last[q] = prev_on_wire[p][0]
                        rewrites += 1
                        if abs(ang) > 1e-12:
                            pending.append(Operation(name, (q,), (ang,)))
                        continue

            elif len(qubits) == 2:
                a, b = qubits
                pa = last[a]
                if pa != -1 and pa == last[b]:
                    prev_op = nodes[pa]
                    assert prev_op is not None
                    if name == "cx" and prev_op.name == "cx" and prev_op.qubits == (a, b):
                        nodes[pa] = None
                        last[a] = prev_on_wire[pa][0]
                        last[b] = prev_on_wire[pa][1]
                        rewrites += 1
                        continue
                    if name == "cz" and prev_op.name == "cz":
                        nodes[pa] = None
                        if prev_op.qubits[0] == a:
                            last[a] = prev_on_wire[pa][0]
                            last[b] = prev_on_wire[pa][1]
                        else:
                            last[a] = prev_on_wire[pa][1]
                            last[b] = prev_on_wire[pa][0]
                        rewrites += 1
                        continue

            idx = len(nodes)
            nodes.append(cur)
            prev_on_wire.append([last[q] for q in qubits])
            for q in qubits:
                last[q] = idx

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

    for op in nodes:
        if op is None:
            continue
        if _is_phase_poly_op(op):
            buf.append(op)
        else:
            _flush()
            final_ops.append(op)
    _flush()

    return final_ops, rewrites, _wrap_angle(gphase)


class ZXGraph:
    """Bitmask-adjacency graph-like ZX-diagram for fast LC, pivoting, fusion, and extraction.

    Stores regular edges (`adj[u]`) and Hadamard edges (`had_adj[u]`) as Python arbitrary-precision
    integer bitmasks so local complementation and pivoting execute in O(deg) bitwise XORs.
    """

    def __init__(self, num_qubits: int = 0) -> None:
        self.num_qubits = num_qubits
        self.spider_type: list[int] = []
        self.phases: list[float] = []
        self.adj: list[int] = []
        self.had_adj: list[int] = []
        self.inputs: list[int] = []
        self.outputs: list[int] = []
        self.alive_mask: int = 0
        self.boundary_mask: int = 0

    def add_vertex(self, kind: int = _SPIDER_Z, phase: float = 0.0) -> int:
        v = len(self.spider_type)
        self.spider_type.append(kind)
        self.phases.append(_wrap_angle(phase) if phase else 0.0)
        self.adj.append(0)
        self.had_adj.append(0)
        bit = 1 << v
        self.alive_mask |= bit
        if kind == _SPIDER_BOUNDARY:
            self.boundary_mask |= bit
        return v

    def add_edge(self, u: int, v: int, *, hadamard: bool = False) -> None:
        if u == v:
            return
        ub = 1 << u
        vb = 1 << v
        if hadamard:
            self.had_adj[u] ^= vb
            self.had_adj[v] ^= ub
        else:
            self.adj[u] |= vb
            self.adj[v] |= ub

    def remove_vertex(self, u: int) -> None:
        ub = 1 << u
        if not (self.alive_mask & ub):
            return
        m = self.adj[u]
        while m:
            lsb = m & -m
            self.adj[lsb.bit_length() - 1] &= ~ub
            m ^= lsb
        m = self.had_adj[u]
        while m:
            lsb = m & -m
            self.had_adj[lsb.bit_length() - 1] &= ~ub
            m ^= lsb
        self.adj[u] = 0
        self.had_adj[u] = 0
        self.alive_mask &= ~ub

    @property
    def num_vertices(self) -> int:
        return self.alive_mask.bit_count()

    @classmethod
    def from_circuit(cls, circuit: Circuit, *, max_operations: int = 100_000) -> ZXGraph:
        """Build a projective numeric ZX diagram, lowering other supported unitary gates.

        Global scalar phase is not represented by the graph. Bind symbolic angles first;
        measurements and control flow require a different graph model.
        """
        if not isinstance(circuit, Circuit) or circuit.has_effects:
            raise ValidationError("ZXGraph requires a unitary Circuit.")
        if circuit.parameters:
            raise ValidationError("ZXGraph requires bound numeric parameters.")
        basis = _PHASE_GATE_NAMES | {"h", "rz", "p", "x", "rx", "cz", "cx"}
        integer(max_operations, "max_operations", 1)
        if len(circuit.operations) > max_operations:
            raise ResourceError("ZXGraph input exceeds max_operations.")
        if any(op.name == "unitary" and len(op.qubits) == 2 for op in circuit.operations):
            from ..interop.gate_synthesis import kak_decompose

            # Lower exact 4x4 matrices with the existing native KAK synthesizer.
            # Preserve the original wire order; a ZX graph ignores global phase.
            lowered = []
            for op in circuit.operations:
                if op.name == "unitary" and len(op.qubits) == 2:
                    fragment = kak_decompose(op.matrix, qubits=op.qubits)
                    lowered.extend(fragment.operations)
                else:
                    lowered.append(op)
                if len(lowered) > max_operations:
                    raise ResourceError("ZXGraph synthesis exceeds max_operations.")
            circuit = Circuit(circuit.num_qubits, operations=tuple(lowered))
        circuit = decompose(circuit, basis=basis, max_operations=max_operations)
        n = circuit.num_qubits
        g = cls(n)
        g.inputs = [g.add_vertex(_SPIDER_BOUNDARY) for _ in range(n)]
        wire_end = [g.add_vertex(_SPIDER_Z, 0.0) for _ in range(n)]
        wire_had = [False] * n
        for q in range(n):
            g.add_edge(g.inputs[q], wire_end[q], hadamard=False)

        def _ensure_no_had(q: int) -> int:
            if wire_had[q]:
                v = g.add_vertex(_SPIDER_Z, 0.0)
                g.add_edge(wire_end[q], v, hadamard=True)
                wire_end[q] = v
                wire_had[q] = False
            return wire_end[q]

        def _apply_rz(q: int, angle: float) -> None:
            if abs(angle) <= 1e-12:
                return
            if not wire_had[q]:
                v = wire_end[q]
                g.phases[v] = _wrap_angle(g.phases[v] + angle)
            else:
                v = g.add_vertex(_SPIDER_Z, angle)
                g.add_edge(wire_end[q], v, hadamard=True)
                wire_end[q] = v
                wire_had[q] = False

        for op in circuit.operations:
            name = op.name
            if name == "barrier":
                continue
            if name == "h":
                q = op.qubits[0]
                wire_had[q] = not wire_had[q]
            elif name in _PHASE_GATE_NAMES or (name in _RZ_P_NAMES and _is_numeric_op(op)):
                _apply_rz(op.qubits[0], _op_z_angle(op))
            elif name == "x":
                q = op.qubits[0]
                wire_had[q] = not wire_had[q]
                _apply_rz(q, _PI)
                wire_had[q] = not wire_had[q]
            elif name == "rx" and _is_numeric_op(op):
                q = op.qubits[0]
                wire_had[q] = not wire_had[q]
                _apply_rz(q, _eval_angle(op.params[0]))
                wire_had[q] = not wire_had[q]
            elif name == "cz":
                a, b = op.qubits
                va = _ensure_no_had(a)
                vb = _ensure_no_had(b)
                g.add_edge(va, vb, hadamard=True)
            elif name == "cx":
                c, t = op.qubits
                wire_had[t] = not wire_had[t]
                vc = _ensure_no_had(c)
                vt = _ensure_no_had(t)
                g.add_edge(vc, vt, hadamard=True)
                wire_had[t] = not wire_had[t]
            else:
                raise ValidationError(f"Unsupported gate '{name}' for ZXGraph conversion.")

        g.outputs = [g.add_vertex(_SPIDER_BOUNDARY) for _ in range(n)]
        for q in range(n):
            g.add_edge(wire_end[q], g.outputs[q], hadamard=wire_had[q])
        return g

    def local_complement(self, u: int) -> bool:
        """Apply ZX local complementation around an interior +/-pi/2 Z-spider in O(deg) XORs."""
        ub = 1 << u
        if not (self.alive_mask & ub) or (self.boundary_mask & ub):
            return False
        if self.adj[u] != 0:
            return False
        nbrs = self.had_adj[u]
        if nbrs & self.boundary_mask:
            return False
        alpha = self.phases[u]
        if abs(abs(alpha) - _HALF_PI) > 1e-11:
            return False

        # Toggle complete graph on N(u) and remove u in a single O(deg) pass
        m = nbrs
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            self.had_adj[v] ^= (nbrs ^ lsb) | ub
            self.phases[v] = _wrap_angle(self.phases[v] - alpha)
            m ^= lsb
        self.had_adj[u] = 0
        self.alive_mask &= ~ub
        return True

    def pivot(self, u: int, v: int) -> bool:
        """Apply ZX pivoting on an interior Pauli pair (u, v) in O(deg(u) + deg(v)) XORs."""
        ub = 1 << u
        vb = 1 << v
        if not ((self.alive_mask & ub) and (self.alive_mask & vb)):
            return False
        if (self.boundary_mask & (ub | vb)) or self.adj[u] or self.adj[v]:
            return False
        if not (self.had_adj[u] & vb):
            return False
        pu = self.phases[u]
        pv = self.phases[v]
        if (abs(pu) > 1e-11 and abs(abs(pu) - _PI) > 1e-11) or (
            abs(pv) > 1e-11 and abs(abs(pv) - _PI) > 1e-11
        ):
            return False

        nu = self.had_adj[u] & ~vb
        nv = self.had_adj[v] & ~ub
        if (nu | nv) & self.boundary_mask:
            return False

        only_u = nu & ~nv
        only_v = nv & ~nu
        common = nu & nv

        toggle_u = (only_v | common) | ub
        toggle_v = (only_u | common) | vb
        toggle_c = (only_u | only_v) | ub | vb

        m = only_u
        while m:
            lsb = m & -m
            w = lsb.bit_length() - 1
            self.had_adj[w] ^= toggle_u
            if pv:
                self.phases[w] = _wrap_angle(self.phases[w] + pv)
            m ^= lsb

        m = only_v
        while m:
            lsb = m & -m
            w = lsb.bit_length() - 1
            self.had_adj[w] ^= toggle_v
            if pu:
                self.phases[w] = _wrap_angle(self.phases[w] + pu)
            m ^= lsb

        shift_c = pu + pv + _PI
        m = common
        while m:
            lsb = m & -m
            w = lsb.bit_length() - 1
            self.had_adj[w] ^= toggle_c
            self.phases[w] = _wrap_angle(self.phases[w] + shift_c)
            m ^= lsb

        self.had_adj[u] = 0
        self.had_adj[v] = 0
        self.alive_mask &= ~(ub | vb)
        return True

    def fuse_spiders(self) -> int:
        """Worklist-driven spider fusion along regular edges between same-color interior spiders."""
        interior = self.alive_mask & ~self.boundary_mask
        queue: deque[int] = deque()
        in_queue = 0
        m = interior
        while m:
            lsb = m & -m
            u = lsb.bit_length() - 1
            if self.adj[u] & interior:
                queue.append(u)
                in_queue |= lsb
            m ^= lsb

        fused = 0
        while queue:
            u = queue.popleft()
            ub = 1 << u
            in_queue &= ~ub
            if not (self.alive_mask & ub):
                continue
            cand = self.adj[u] & self.alive_mask & ~self.boundary_mask
            while cand:
                lsb = cand & -cand
                v = lsb.bit_length() - 1
                cand ^= lsb
                if self.spider_type[v] != self.spider_type[u]:
                    continue
                vb = lsb
                # Do not merge two spiders that are both adjacent to boundaries
                u_bnd = (self.adj[u] | self.had_adj[u]) & self.boundary_mask
                v_bnd = (self.adj[v] | self.had_adj[v]) & self.boundary_mask
                if u_bnd and v_bnd:
                    continue
                # Absorb v into u; a parallel Hadamard edge (u, v) becomes a self-loop (+pi phase)
                extra_phase = _PI if (self.had_adj[u] & vb) else 0.0
                self.phases[u] = _wrap_angle(self.phases[u] + self.phases[v] + extra_phase)
                self.had_adj[u] &= ~vb
                # Transfer regular edges of v (excluding u)
                v_reg = self.adj[v] & ~ub
                self.adj[u] = (self.adj[u] & ~vb) | v_reg
                rm = v_reg
                while rm:
                    rlsb = rm & -rm
                    w = rlsb.bit_length() - 1
                    self.adj[w] = (self.adj[w] & ~vb) | ub
                    if not (in_queue & rlsb) and not (self.boundary_mask & rlsb):
                        queue.append(w)
                        in_queue |= rlsb
                    rm ^= rlsb
                # Transfer Hadamard edges of v (excluding u, XOR for parallel Hopf cancellation)
                v_had = self.had_adj[v] & ~ub
                self.had_adj[u] ^= v_had
                hm = v_had
                while hm:
                    hlsb = hm & -hm
                    w = hlsb.bit_length() - 1
                    self.had_adj[w] = (self.had_adj[w] & ~vb) ^ ub
                    hm ^= hlsb
                # Remove v
                self.adj[v] = 0
                self.had_adj[v] = 0
                self.alive_mask &= ~vb
                fused += 1
                cand = self.adj[u] & self.alive_mask & ~self.boundary_mask
        return fused

    def remove_identities(self) -> int:
        """Worklist-driven removal of degree-2 phaseless interior spiders."""
        interior = self.alive_mask & ~self.boundary_mask
        queue: deque[int] = deque()
        in_queue = 0
        m = interior
        while m:
            lsb = m & -m
            queue.append(lsb.bit_length() - 1)
            in_queue |= lsb
            m ^= lsb

        def _reg_component_touches_boundary(start: int, exclude_mask: int) -> bool:
            start_bit = 1 << start
            if (self.adj[start] | self.had_adj[start]) & self.boundary_mask:
                return True
            interior_reg = self.adj[start] & self.alive_mask & ~self.boundary_mask & ~exclude_mask
            if not interior_reg:
                return False
            visited = start_bit | exclude_mask
            stack = interior_reg
            while stack:
                lsb = stack & -stack
                stack ^= lsb
                if visited & lsb:
                    continue
                visited |= lsb
                w = lsb.bit_length() - 1
                if (self.adj[w] | self.had_adj[w]) & self.boundary_mask:
                    return True
                stack |= self.adj[w] & self.alive_mask & ~self.boundary_mask & ~visited
            return False

        removed = 0
        while queue:
            u = queue.popleft()
            ub = 1 << u
            in_queue &= ~ub
            if not (self.alive_mask & ub) or (self.boundary_mask & ub):
                continue
            if abs(self.phases[u]) > 1e-11:
                continue
            reg = self.adj[u]
            had = self.had_adj[u]
            if (reg & had) or ((reg | had) & self.boundary_mask):
                continue
            deg = reg.bit_count() + had.bit_count()
            if deg != 2:
                continue

            if reg.bit_count() == 2:
                l1 = reg & -reg
                l2 = reg ^ l1
                v1 = l1.bit_length() - 1
                v2 = l2.bit_length() - 1
                if self.spider_type[v1] != self.spider_type[v2]:
                    continue
                if _reg_component_touches_boundary(v1, ub) and _reg_component_touches_boundary(
                    v2, ub
                ):
                    continue
                self.adj[v1] = (self.adj[v1] & ~ub) | l2
                self.adj[v2] = (self.adj[v2] & ~ub) | l1
            elif had.bit_count() == 2:
                l1 = had & -had
                l2 = had ^ l1
                v1 = l1.bit_length() - 1
                v2 = l2.bit_length() - 1
                if self.spider_type[v1] != self.spider_type[v2]:
                    continue
                if _reg_component_touches_boundary(v1, ub) and _reg_component_touches_boundary(
                    v2, ub
                ):
                    continue
                # Two Hadamard edges compose to a regular edge
                self.had_adj[v1] &= ~ub
                self.had_adj[v2] &= ~ub
                self.adj[v1] |= l2
                self.adj[v2] |= l1
            else:
                l1 = reg
                l2 = had
                v1 = l1.bit_length() - 1
                v2 = l2.bit_length() - 1
                if (self.boundary_mask & l1) and (self.boundary_mask & l2):
                    continue
                # Regular + Hadamard composes to a Hadamard edge
                self.adj[v1] &= ~ub
                self.had_adj[v2] &= ~ub
                self.had_adj[v1] ^= l2
                self.had_adj[v2] ^= l1

            self.adj[u] = 0
            self.had_adj[u] = 0
            self.alive_mask &= ~ub
            removed += 1
            for w_bit, w in ((l1, v1), (l2, v2)):
                if not (in_queue & w_bit) and not (self.boundary_mask & w_bit):
                    queue.append(w)
                    in_queue |= w_bit
        if removed:
            self.fuse_spiders()
        return removed

    def fuse_phase_gadgets(self) -> int:
        """Fuse phase gadgets sharing identical target neighborhood bitmasks in O(V)."""
        interior = self.alive_mask & ~self.boundary_mask
        # A phase gadget is a degree-1 Hadamard leaf `leaf` attached to a phaseless anchor `anchor`
        targets_map: dict[int, tuple[int, int]] = {}
        fused = 0
        m = interior
        while m:
            lsb = m & -m
            leaf = lsb.bit_length() - 1
            m ^= lsb
            if self.adj[leaf] != 0 or self.had_adj[leaf].bit_count() != 1:
                continue
            anchor_bit = self.had_adj[leaf]
            if anchor_bit & self.boundary_mask:
                continue
            anchor = anchor_bit.bit_length() - 1
            if self.adj[anchor] != 0 or abs(self.phases[anchor]) > 1e-11:
                continue
            target_mask = self.had_adj[anchor] ^ lsb
            if target_mask == 0 or (target_mask & self.boundary_mask):
                continue
            existing = targets_map.get(target_mask)
            if existing is None:
                targets_map[target_mask] = (leaf, anchor)
            else:
                keep_leaf, _ = existing
                self.phases[keep_leaf] = _wrap_angle(self.phases[keep_leaf] + self.phases[leaf])
                self.remove_vertex(leaf)
                self.remove_vertex(anchor)
                fused += 1
        return fused

    def clifford_simplify(self) -> int:
        """Worklist-driven Clifford simplification (LC, pivoting, gadget fusion,
        identity removal).
        """
        total = 0
        interior = self.alive_mask & ~self.boundary_mask
        queue: deque[int] = deque()
        in_queue = 0

        def _enqueue_mask(mask: int) -> None:
            nonlocal in_queue
            add = mask & self.alive_mask & ~self.boundary_mask & ~in_queue
            while add:
                lsb = add & -add
                queue.append(lsb.bit_length() - 1)
                in_queue |= lsb
                add ^= lsb

        _enqueue_mask(interior)

        while queue:
            u = queue.popleft()
            ub = 1 << u
            in_queue &= ~ub
            if not (self.alive_mask & ub) or (self.boundary_mask & ub):
                continue
            if self.adj[u] != 0:
                continue
            nbrs = self.had_adj[u]
            if nbrs & self.boundary_mask:
                continue

            alpha = self.phases[u]
            # Local complementation on proper Clifford +/-pi/2 spider
            if abs(abs(alpha) - _HALF_PI) <= 1e-11:
                if self.local_complement(u):
                    total += 1
                    _enqueue_mask(nbrs)
                continue

            # Pivoting on Pauli (0 or pi) spider adjacent to another interior Pauli spider
            if abs(alpha) <= 1e-11 or abs(abs(alpha) - _PI) <= 1e-11:
                cand = nbrs
                while cand:
                    lsb = cand & -cand
                    v = lsb.bit_length() - 1
                    cand ^= lsb
                    if self.adj[v] != 0 or (self.had_adj[v] & self.boundary_mask):
                        continue
                    pv = self.phases[v]
                    if abs(pv) <= 1e-11 or abs(abs(pv) - _PI) <= 1e-11:
                        affected = (nbrs | self.had_adj[v]) & ~(ub | lsb)
                        if self.pivot(u, v):
                            total += 1
                            _enqueue_mask(affected)
                        break

        total += self.fuse_phase_gadgets()
        total += self.remove_identities()
        total += self.fuse_spiders()
        return total

    def extract_circuit(self) -> Circuit:
        """Extract an equivalent quantum Circuit via bit-packed GF(2) frontier
        Gaussian elimination.
        """
        n = self.num_qubits
        if n == 0:
            raise ValidationError("Cannot extract a Circuit from a 0-qubit ZXGraph.")

        # Work on a shallow copy of adjacency/phases so extraction does not mutate self
        adj = list(self.adj)
        had_adj = list(self.had_adj)
        phases = list(self.phases)
        alive = self.alive_mask

        input_mask = 0
        input_to_wire: dict[int, int] = {}
        for q, v in enumerate(self.inputs):
            input_mask |= 1 << v
            input_to_wire[v] = q

        output_mask = 0
        for v in self.outputs:
            output_mask |= 1 << v

        rev_ops: list[Operation] = []
        frontier: list[int] = [0] * n
        processed = output_mask

        # Initialize frontier from outputs
        for q, out_v in enumerate(self.outputs):
            ob = 1 << out_v
            if had_adj[out_v]:
                u = had_adj[out_v].bit_length() - 1
                rev_ops.append(Operation("h", (q,)))
                had_adj[out_v] = 0
                had_adj[u] &= ~ob
            else:
                u = adj[out_v].bit_length() - 1
                adj[out_v] = 0
                adj[u] &= ~ob
            frontier[q] = u

        max_steps = max(64, 8 * len(self.spider_type))
        for _ in range(max_steps):
            # 1. Extract Z phases on frontier
            for q in range(n):
                u = frontier[q]
                if abs(phases[u]) > 1e-12:
                    _emit_z_angle_op(rev_ops, q, phases[u])
                    phases[u] = 0.0

            # 2. Extract CZ edges between frontier vertices
            for q1 in range(n):
                u1 = frontier[q1]
                for q2 in range(q1 + 1, n):
                    u2 = frontier[q2]
                    b2 = 1 << u2
                    if had_adj[u1] & b2:
                        rev_ops.append(Operation("cz", (q1, q2)))
                        had_adj[u1] ^= b2
                        had_adj[u2] ^= 1 << u1

            frontier_mask = 0
            for u in frontier:
                frontier_mask |= 1 << u
            interior_rem = alive & ~processed & ~frontier_mask & ~input_mask

            if interior_rem == 0:
                break

            # 3. Advance any frontier vertex with exactly 1 unextracted interior neighbor
            advanced = False
            for q in range(n):
                u = frontier[q]
                if adj[u] & input_mask:
                    continue
                rem_nbrs = had_adj[u] & interior_rem
                if rem_nbrs.bit_count() == 1:
                    w = rem_nbrs.bit_length() - 1
                    ub = 1 << u
                    wb = rem_nbrs
                    rev_ops.append(Operation("h", (q,)))
                    had_adj[u] &= ~wb
                    had_adj[w] &= ~ub
                    processed |= ub
                    frontier[q] = w
                    advanced = True
                    break
            if advanced:
                continue

            # 4. Bit-packed GF(2) biadjacency Gaussian elimination on active frontier ->
            # interior_rem
            active_wires = [q for q in range(n) if (adj[frontier[q]] & input_mask) == 0]
            k_act = len(active_wires)
            cols_mask = 0
            for q in active_wires:
                cols_mask |= had_adj[frontier[q]] & interior_rem
            col_verts: list[int] = []
            cm = cols_mask
            while cm:
                lsb = cm & -cm
                col_verts.append(lsb.bit_length() - 1)
                cm ^= lsb
            m_cols = len(col_verts)
            if m_cols == 0 or k_act == 0:
                break

            # Build bit-packed biadjacency rows for active frontier wires
            biadj = [0] * k_act
            for i_row, q in enumerate(active_wires):
                u = frontier[q]
                row_mask = 0
                h_u = had_adj[u] & interior_rem
                for c_idx, cv in enumerate(col_verts):
                    if h_u & (1 << cv):
                        row_mask |= 1 << c_idx
                biadj[i_row] = row_mask

            # Perform GF(2) row reduction to create a weight-1 row
            r_pivot = 0
            row_ops: list[tuple[int, int]] = []
            for c_idx in range(m_cols):
                if r_pivot >= k_act:
                    break
                cbit = 1 << c_idx
                piv = -1
                for r in range(r_pivot, k_act):
                    if biadj[r] & cbit:
                        piv = r
                        break
                if piv < 0:
                    continue
                if piv != r_pivot:
                    biadj[r_pivot] ^= biadj[piv]
                    row_ops.append((active_wires[piv], active_wires[r_pivot]))
                    biadj[piv] ^= biadj[r_pivot]
                    row_ops.append((active_wires[r_pivot], active_wires[piv]))
                    biadj[r_pivot] ^= biadj[piv]
                    row_ops.append((active_wires[piv], active_wires[r_pivot]))
                piv_row = biadj[r_pivot]
                for r in range(k_act):
                    if r != r_pivot and (biadj[r] & cbit):
                        biadj[r] ^= piv_row
                        row_ops.append((active_wires[r_pivot], active_wires[r]))
                r_pivot += 1
                if any(row.bit_count() == 1 for row in biadj):
                    break

            if not row_ops:
                raise ValidationError("ZXGraph frontier extraction stalled (non-gflow diagram).")

            # Apply row operations: row_tgt ^= row_src corresponds to CX(row_tgt, row_src) on right
            for src_q, tgt_q in row_ops:
                rev_ops.append(Operation("cx", (tgt_q, src_q)))
                u_src = frontier[src_q]
                u_tgt = frontier[tgt_q]
                src_nbrs = had_adj[u_src] & interior_rem
                had_adj[u_tgt] ^= src_nbrs
                tb = 1 << u_tgt
                sm = src_nbrs
                while sm:
                    lsb = sm & -sm
                    had_adj[lsb.bit_length() - 1] ^= tb
                    sm ^= lsb

        # 5. Finalize input connections and synthesize wire permutation
        perm: list[int] = list(range(n))
        for q in range(n):
            u = frontier[q]
            if had_adj[u] & input_mask:
                inp_v = (had_adj[u] & input_mask).bit_length() - 1
                rev_ops.append(Operation("h", (q,)))
                perm[q] = input_to_wire[inp_v]
            elif adj[u] & input_mask:
                inp_v = (adj[u] & input_mask).bit_length() - 1
                perm[q] = input_to_wire[inp_v]

        # Synthesize permutation via SWAPs (3 CNOTs each) on the input side (end of rev_ops)
        cur_pos = list(perm)
        for q in range(n):
            if cur_pos[q] != q:
                idx = cur_pos.index(q)
                rev_ops.append(Operation("cx", (q, idx)))
                rev_ops.append(Operation("cx", (idx, q)))
                rev_ops.append(Operation("cx", (q, idx)))
                cur_pos[q], cur_pos[idx] = cur_pos[idx], cur_pos[q]

        rev_ops.reverse()
        return Circuit(n, operations=tuple(rev_ops))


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
    t_before, cx_before = _count_t_and_cnots(circuit)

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
    t_after, cx_after = _count_t_and_cnots(result_circuit)
    return ZXOptimizationResult(
        circuit=result_circuit,
        before=before_stats,
        after=after_stats,
        t_count_delta=t_after - t_before,
        cnot_count_delta=cx_after - cx_before,
        rewrites_applied=total_rewrites,
    )


__all__ = [
    "ZXGraph",
    "ZXOptimizationResult",
    "optimize_zx",
    "synthesize_phase_polynomial",
]
