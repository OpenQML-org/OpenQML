"""Cross-framework tensor-network equivalence verification and DAG lightcone pruning."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..compute.kernel import check_qubit_memory_budget, resolve_memory_budget_bytes
from ..errors import ResourceError, ValidationError
from ..ir.core import CHANNEL_GATES, LOOP_OPERATIONS, Circuit, Operation
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from ..sim._stabilizer import CLIFFORD_GATES, BitPackedPauliTableau
from ..sim.dense import _FIXED, _numpy_gate_matrix, expectation

_NON_UNITARY_OPS = (
    set(CHANNEL_GATES)
    | set(LOOP_OPERATIONS)
    | {"measure", "reset", "if_else", "classical_set", "index_error"}
)
_NOOP_GATES = frozenset({"id", "barrier"})
_SELF_INVERSE_MULTI = frozenset({"cx", "cy", "cz", "ch", "swap", "ccx", "cswap"})
_NEG_ANGLE_MULTI = frozenset({"cp", "crx", "cry", "crz", "rxx", "ryy", "rzz"})
_SYMMETRIC_2Q = frozenset({"cz", "swap", "iswap", "iswap_dg", "cp", "rxx", "ryy", "rzz"})


def _workspace_fits(width: int, budget: int, bytes_per_element: int, *, scale: int = 1) -> bool:
    return scale * width < (max(0, budget) // bytes_per_element).bit_length()


_ISWAP_DG_MAT = _FIXED["iswap"].conj().T
_PERM_2Q = np.array([0, 2, 1, 3], dtype=np.intp)
_I2 = np.eye(2, dtype=np.complex128)
_X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

_CLIFFORD_1Q_TABLE: dict[tuple[tuple[int, int], tuple[int, int]], tuple[str, ...]] | None = None


@dataclass(frozen=True)
class LightConeReport:
    """Result of backward DAG causal lightcone pruning."""

    reduced_circuit: Circuit
    kept_gate_indices: tuple[int, ...]
    active_qubits: tuple[int, ...]
    reduction_ratio: float
    qubit_map: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class EquivalenceReport:
    """Result of unitary or observable equivalence verification."""

    equivalent: bool
    process_fidelity: float | None = None
    global_phase_diff: float | None = None
    operator_norm_diff: float | None = None
    max_error: float = 0.0
    witness_state: np.ndarray | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class _MiterNode:
    """Internal gate representation for miter cancellation and fusion."""

    is_1q: bool
    qubits: tuple[int, ...]
    name: str = ""
    params: tuple[float, ...] = ()
    matrix: np.ndarray | None = None


def _wrap_phase(angle: float) -> float:
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def _is_scalar_identity_2x2(mat: np.ndarray, tol: float = 1e-13) -> tuple[bool, float]:
    if abs(mat[0, 1]) > tol or abs(mat[1, 0]) > tol:
        return False, 0.0
    d0 = mat[0, 0]
    d1 = mat[1, 1]
    if abs(d0 - d1) > tol:
        return False, 0.0
    return True, float(math.atan2(d0.imag, d0.real))


def _identify_signed_pauli_2x2(mat: np.ndarray, tol: float = 1e-10) -> tuple[int, int] | None:
    """Identify mat as +/- X (1), +/- Y (2), or +/- Z (3); returns (pauli_id, sign)."""
    if abs(mat[0, 0]) <= tol and abs(mat[1, 1]) <= tol:
        v = mat[0, 1]
        if abs(v.imag) <= tol and abs(abs(v.real) - 1.0) <= tol and abs(mat[1, 0] - v) <= tol:
            return (1, 1 if v.real > 0.0 else -1)
        if abs(v.real) <= tol and abs(abs(v.imag) - 1.0) <= tol and abs(mat[1, 0] + v) <= tol:
            return (2, 1 if v.imag < 0.0 else -1)
    elif abs(mat[0, 1]) <= tol and abs(mat[1, 0]) <= tol:
        v = mat[0, 0]
        if abs(v.imag) <= tol and abs(abs(v.real) - 1.0) <= tol and abs(mat[1, 1] + v) <= tol:
            return (3, 1 if v.real > 0.0 else -1)
    return None


def _get_clifford_1q_table() -> dict[tuple[tuple[int, int], tuple[int, int]], tuple[str, ...]]:
    global _CLIFFORD_1Q_TABLE
    if _CLIFFORD_1Q_TABLE is not None:
        return _CLIFFORD_1Q_TABLE

    gens = (
        ("h", _FIXED["h"]),
        ("s", _FIXED["s"]),
        ("x", _FIXED["x"]),
        ("y", _FIXED["y"]),
        ("z", _FIXED["z"]),
    )
    table: dict[tuple[tuple[int, int], tuple[int, int]], tuple[str, ...]] = {}
    queue: list[tuple[np.ndarray, tuple[str, ...]]] = [(_I2, ())]
    init_key = ((1, 1), (3, 1))
    table[init_key] = ()

    head = 0
    while head < len(queue) and len(table) < 24:
        cur_m, cur_seq = queue[head]
        head += 1
        for gname, gmat in gens:
            nxt_m = gmat @ cur_m
            px = _identify_signed_pauli_2x2(nxt_m @ _X2 @ nxt_m.conj().T)
            pz = _identify_signed_pauli_2x2(nxt_m @ _Z2 @ nxt_m.conj().T)
            if px is not None and pz is not None:
                key = (px, pz)
                if key not in table:
                    nxt_seq = cur_seq + (gname,)
                    table[key] = nxt_seq
                    queue.append((nxt_m, nxt_seq))

    _CLIFFORD_1Q_TABLE = table
    return table


def _decompose_1q_clifford(mat: np.ndarray) -> tuple[str, ...] | None:
    px = _identify_signed_pauli_2x2(mat @ _X2 @ mat.conj().T)
    if px is None:
        return None
    pz = _identify_signed_pauli_2x2(mat @ _Z2 @ mat.conj().T)
    if pz is None:
        return None
    return _get_clifford_1q_table().get((px, pz))


def _normalize_circuit(program: Any) -> Circuit:
    """Normalize an OpenQML Circuit, OpenQASM 2/3 string, or external circuit to IR."""
    if isinstance(program, Circuit):
        return program
    from .conversion import convert

    return convert(program, target="ir").value


def _validate_unitary_circuit(circuit: Circuit) -> None:
    for op in circuit.operations:
        if op.name in _NON_UNITARY_OPS:
            raise ValidationError(
                f"Unitary equivalence does not support non-unitary operation {op.name!r}."
            )


def _bind_available(circuit: Circuit, bindings: Mapping[str, float]) -> Circuit:
    if not circuit.parameters:
        return circuit
    relevant = {k: float(v) for k, v in bindings.items() if k in circuit.parameters}
    if not relevant:
        return circuit
    return circuit.bind(relevant, partial=True)


def _eval_params(op: Operation) -> tuple[float, ...]:
    if not op.params:
        return ()
    return tuple(float(p.evaluate({})) for p in op.params)


def _gate_matrix_np(name: str, params: Sequence[float], matrix: Any = None) -> np.ndarray:
    if name == "iswap_dg":
        return _ISWAP_DG_MAT
    return np.asarray(_numpy_gate_matrix(name, params, matrix), dtype=np.complex128)


def _apply_1q_mat(arr: np.ndarray, q: int, n: int, mat: np.ndarray) -> None:
    """Apply a 2x2 unitary matrix in-place along qubit axis q of a (2^n, ...) array."""
    view = arr.reshape((1 << q, 2, -1))
    v0 = view[:, 0, :]
    v1 = view[:, 1, :]
    g00 = complex(mat[0, 0])
    g01 = complex(mat[0, 1])
    g10 = complex(mat[1, 0])
    g11 = complex(mat[1, 1])
    if g01 == 0.0 and g10 == 0.0:
        if g00 != 1.0:
            v0 *= g00
        if g11 != 1.0:
            v1 *= g11
        return
    if g00 == 0.0 and g11 == 0.0:
        tmp = v0.copy()
        if g01 == 1.0:
            v0[:] = v1
        else:
            np.multiply(v1, g01, out=v0)
        if g10 == 1.0:
            v1[:] = tmp
        else:
            np.multiply(tmp, g10, out=v1)
        return
    tmp = g00 * v0 + g01 * v1
    v1[:] = g10 * v0 + g11 * v1
    v0[:] = tmp


def _apply_2q_gate(
    arr: np.ndarray,
    q0: int,
    q1: int,
    n: int,
    name: str,
    params: Sequence[float],
    matrix: Any = None,
) -> None:
    """Apply a 2-qubit gate in-place along qubit axes (q0, q1) of a (2^n, ...) array."""
    if q0 < q1:
        lo, hi = q0, q1
        swapped = False
    else:
        lo, hi = q1, q0
        swapped = True

    view = arr.reshape((1 << lo, 2, 1 << (hi - lo - 1), 2, -1))

    if name == "cx":
        if not swapped:
            s0 = view[:, 1, :, 0, :]
            s1 = view[:, 1, :, 1, :]
        else:
            s0 = view[:, 0, :, 1, :]
            s1 = view[:, 1, :, 1, :]
        tmp = s0.copy()
        s0[:] = s1
        s1[:] = tmp
        return

    if name == "cz":
        view[:, 1, :, 1, :] *= -1.0
        return

    if name == "swap":
        s0 = view[:, 0, :, 1, :]
        s1 = view[:, 1, :, 0, :]
        tmp = s0.copy()
        s0[:] = s1
        s1[:] = tmp
        return

    if name == "cp":
        ang = float(params[0])
        view[:, 1, :, 1, :] *= complex(math.cos(ang), math.sin(ang))
        return

    if name == "iswap":
        s0 = view[:, 0, :, 1, :]
        s1 = view[:, 1, :, 0, :]
        tmp = s0.copy()
        np.multiply(s1, 1.0j, out=s0)
        np.multiply(tmp, 1.0j, out=s1)
        return

    if name == "iswap_dg":
        s0 = view[:, 0, :, 1, :]
        s1 = view[:, 1, :, 0, :]
        tmp = s0.copy()
        np.multiply(s1, -1.0j, out=s0)
        np.multiply(tmp, -1.0j, out=s1)
        return

    mat = _gate_matrix_np(name, params, matrix)
    if swapped:
        mat = mat[np.ix_(_PERM_2Q, _PERM_2Q)]

    s00 = view[:, 0, :, 0, :]
    s01 = view[:, 0, :, 1, :]
    s10 = view[:, 1, :, 0, :]
    s11 = view[:, 1, :, 1, :]
    sub_shape = s00.shape
    sub_size = s00.size
    buf = np.empty((4, sub_size), dtype=np.complex128)
    buf[0] = s00.reshape(-1)
    buf[1] = s01.reshape(-1)
    buf[2] = s10.reshape(-1)
    buf[3] = s11.reshape(-1)
    out = mat @ buf
    s00[:] = out[0].reshape(sub_shape)
    s01[:] = out[1].reshape(sub_shape)
    s10[:] = out[2].reshape(sub_shape)
    s11[:] = out[3].reshape(sub_shape)


def _apply_kq_gate(
    arr: np.ndarray,
    qubits: Sequence[int],
    n: int,
    mat: np.ndarray,
) -> None:
    """Apply a k-qubit (k >= 3) gate in-place along qubit axes of a (2^n, ...) array."""
    k = len(qubits)
    tail = arr.shape[1:]
    tensor = arr.reshape((2,) * n + tail)
    gate_t = mat.reshape((2,) * (2 * k))
    contracted = np.tensordot(gate_t, tensor, axes=(list(range(k, 2 * k)), list(qubits)))
    moved = np.moveaxis(contracted, list(range(k)), list(qubits))
    arr[:] = moved.reshape(arr.shape)


def _apply_ops_to_array(
    arr: np.ndarray,
    operations: Sequence[Operation],
    n: int,
    *,
    inverse: bool = False,
) -> None:
    """Apply a sequence of bound Operations (with 1-qubit fusion) in-place on a (2^n, ...) array."""
    pending: list[np.ndarray | None] = [None] * n
    seq = reversed(operations) if inverse else operations

    for op in seq:
        name = op.name
        if name in _NOOP_GATES:
            continue
        qs = op.qubits
        k = len(qs)
        if k == 1:
            q = qs[0]
            mat = _gate_matrix_np(name, _eval_params(op), op.matrix)
            if inverse:
                mat = mat.conj().T
            cur = pending[q]
            pending[q] = mat if cur is None else (mat @ cur)
        else:
            for q in qs:
                cur = pending[q]
                if cur is not None:
                    _apply_1q_mat(arr, q, n, cur)
                    pending[q] = None
            params = _eval_params(op)
            if k == 2:
                if inverse:
                    if name in _SELF_INVERSE_MULTI:
                        _apply_2q_gate(arr, qs[0], qs[1], n, name, params, op.matrix)
                    elif name in _NEG_ANGLE_MULTI:
                        _apply_2q_gate(arr, qs[0], qs[1], n, name, (-params[0],), None)
                    elif name == "iswap":
                        _apply_2q_gate(arr, qs[0], qs[1], n, "iswap_dg", (), None)
                    else:
                        mat = _gate_matrix_np(name, params, op.matrix).conj().T
                        _apply_2q_gate(arr, qs[0], qs[1], n, "unitary", (), mat)
                else:
                    _apply_2q_gate(arr, qs[0], qs[1], n, name, params, op.matrix)
            else:
                mat = _gate_matrix_np(name, params, op.matrix)
                if inverse:
                    mat = mat.conj().T
                _apply_kq_gate(arr, qs, n, mat)

    for q in range(n):
        cur = pending[q]
        if cur is not None:
            _apply_1q_mat(arr, q, n, cur)


def _apply_miter_nodes_to_array(
    arr: np.ndarray,
    nodes: Sequence[_MiterNode],
    n: int,
) -> None:
    """Apply simplified miter nodes in-place on a (2^n, ...) array."""
    for node in nodes:
        if node.is_1q:
            assert node.matrix is not None
            _apply_1q_mat(arr, node.qubits[0], n, node.matrix)
        else:
            qs = node.qubits
            k = len(qs)
            if k == 2:
                _apply_2q_gate(arr, qs[0], qs[1], n, node.name, node.params, node.matrix)
            else:
                mat = _gate_matrix_np(node.name, node.params, node.matrix)
                _apply_kq_gate(arr, qs, n, mat)


def _circuit_unitary_tensor(circuit: Circuit) -> np.ndarray:
    """Contract local gate tensors into the 2^n x 2^n circuit unitary matrix."""
    _validate_unitary_circuit(circuit)
    if circuit.parameters:
        raise ValidationError(
            f"Circuit still has unbound parameters: {sorted(circuit.parameters)}."
        )
    n = circuit.num_qubits
    check_qubit_memory_budget(n, exponent_scale=2, copies=4, label="Circuit unitary")
    dim = 1 << n
    u = np.eye(dim, dtype=np.complex128)
    _apply_ops_to_array(u, circuit.operations, n, inverse=False)

    phase = float(circuit.global_phase.evaluate({}))
    if phase != 0.0:
        u *= complex(math.cos(phase), math.sin(phase))
    return u


def _ops_structurally_equal(op_a: Operation, op_b: Operation, tol: float = 1e-13) -> bool:
    if op_a is op_b:
        return True
    if op_a.name != op_b.name or op_a.qubits != op_b.qubits:
        return False
    if len(op_a.params) != len(op_b.params):
        return False
    if op_a.name == "unitary":
        ma = np.asarray(op_a.matrix, dtype=np.complex128)
        mb = np.asarray(op_b.matrix, dtype=np.complex128)
        return ma.shape == mb.shape and bool(np.allclose(ma, mb, atol=tol, rtol=0.0))
    if op_a.params:
        for pa, pb in zip(op_a.params, op_b.params, strict=True):
            if abs(float(pa.evaluate({})) - float(pb.evaluate({}))) > tol:
                return False
    return True


def _op_bucket_key(op: Operation) -> tuple[str, tuple[int, ...]]:
    return (op.name, op.qubits)


def _strip_dag_prefix_suffix(
    ops_a: list[Operation],
    ops_b: list[Operation],
    *,
    record_prefix: bool,
) -> tuple[list[Operation], list[Operation], list[Operation]]:
    """Strip matching commuting prefix and suffix layers in O(G) time using per-qubit frontiers."""
    stripped_prefix: list[Operation] = []

    # 1. Fast lockstep prefix strip
    la = len(ops_a)
    lb = len(ops_b)
    p = 0
    lim = min(la, lb)
    while p < lim and _ops_structurally_equal(ops_a[p], ops_b[p]):
        p += 1
    if p > 0:
        if record_prefix:
            stripped_prefix.extend(ops_a[:p])
        ops_a = ops_a[p:]
        ops_b = ops_b[p:]

    # 2. Fast lockstep suffix strip
    ea = len(ops_a)
    eb = len(ops_b)
    while ea > 0 and eb > 0 and _ops_structurally_equal(ops_a[ea - 1], ops_b[eb - 1]):
        ea -= 1
        eb -= 1
    if ea < len(ops_a):
        ops_a = ops_a[:ea]
        ops_b = ops_b[:eb]

    if not ops_a or not ops_b:
        return ops_a, ops_b, stripped_prefix

    # 3. DAG frontier prefix strip (handles reordered commuting layers on disjoint qubits)
    def _dag_strip(
        seq_a: list[Operation],
        seq_b: list[Operation],
        *,
        reverse: bool,
        collect_matched: bool,
    ) -> tuple[list[Operation], list[Operation], list[Operation]]:
        if reverse:
            seq_a = list(reversed(seq_a))
            seq_b = list(reversed(seq_b))
        na = len(seq_a)
        nb = len(seq_b)
        q_ops_a: dict[int, list[int]] = {}
        q_ops_b: dict[int, list[int]] = {}
        for idx, op in enumerate(seq_a):
            for q in op.qubits:
                lst = q_ops_a.get(q)
                if lst is None:
                    q_ops_a[q] = [idx]
                else:
                    lst.append(idx)
        for idx, op in enumerate(seq_b):
            for q in op.qubits:
                lst = q_ops_b.get(q)
                if lst is None:
                    q_ops_b[q] = [idx]
                else:
                    lst.append(idx)

        head_a = {q: 0 for q in q_ops_a}
        head_b = {q: 0 for q in q_ops_b}
        rem_a = bytearray([1] * na)
        rem_b = bytearray([1] * nb)

        # Ready frontier for A indexed by (name, qubits)
        ready_a: dict[tuple[str, tuple[int, ...]], list[int]] = {}
        in_ready_a = bytearray(na)
        in_ready_b = bytearray(nb)
        ready_b_queue: list[int] = []

        def _try_ready_a(idx: int) -> None:
            if in_ready_a[idx] or not rem_a[idx]:
                return
            op = seq_a[idx]
            for q in op.qubits:
                h = head_a[q]
                lst = q_ops_a[q]
                if h >= len(lst) or lst[h] != idx:
                    return
            in_ready_a[idx] = 1
            key = _op_bucket_key(op)
            bucket = ready_a.get(key)
            if bucket is None:
                ready_a[key] = [idx]
            else:
                bucket.append(idx)

        def _try_ready_b(idx: int) -> None:
            if in_ready_b[idx] or not rem_b[idx]:
                return
            op = seq_b[idx]
            for q in op.qubits:
                h = head_b[q]
                lst = q_ops_b[q]
                if h >= len(lst) or lst[h] != idx:
                    return
            in_ready_b[idx] = 1
            ready_b_queue.append(idx)

        for lst in q_ops_a.values():
            _try_ready_a(lst[0])
        for lst in q_ops_b.values():
            _try_ready_b(lst[0])

        matched: list[Operation] = []
        q_pos = 0
        while q_pos < len(ready_b_queue):
            ib = ready_b_queue[q_pos]
            q_pos += 1
            if not rem_b[ib]:
                continue
            op_b = seq_b[ib]
            key = _op_bucket_key(op_b)
            bucket = ready_a.get(key)
            if not bucket:
                continue
            hit_pos = -1
            for pos, ia in enumerate(bucket):
                if rem_a[ia] and _ops_structurally_equal(seq_a[ia], op_b):
                    hit_pos = pos
                    break
            if hit_pos < 0:
                continue
            ia = bucket.pop(hit_pos)
            rem_a[ia] = 0
            rem_b[ib] = 0
            if collect_matched:
                matched.append(op_b)

            for q in op_b.qubits:
                head_a[q] += 1
                lst_a = q_ops_a[q]
                if head_a[q] < len(lst_a):
                    _try_ready_a(lst_a[head_a[q]])
                head_b[q] += 1
                lst_b = q_ops_b[q]
                if head_b[q] < len(lst_b):
                    _try_ready_b(lst_b[head_b[q]])
                # Newly ready A ops might match previously skipped ready B ops on the same qubit
                # Check if any newly ready A op matches an already-ready B op
            # Also re-check if newly ready A ops can match waiting B frontier
            # Note: since each qubit has at most one ready op in B, check waiting B heads on
            # op_b.qubits
            for q in op_b.qubits:
                ha = head_a[q]
                lst_a = q_ops_a[q]
                if ha < len(lst_a):
                    cand_a = lst_a[ha]
                    if in_ready_a[cand_a] and rem_a[cand_a]:
                        for qa in seq_a[cand_a].qubits:
                            hb = head_b.get(qa)
                            if hb is not None and hb < len(q_ops_b[qa]):
                                cand_b = q_ops_b[qa][hb]
                                if in_ready_b[cand_b] and rem_b[cand_b]:
                                    ready_b_queue.append(cand_b)

        out_a = [seq_a[i] for i in range(na) if rem_a[i]]
        out_b = [seq_b[i] for i in range(nb) if rem_b[i]]
        if reverse:
            out_a.reverse()
            out_b.reverse()
        return out_a, out_b, matched

    ops_a, ops_b, matched_pre = _dag_strip(
        ops_a, ops_b, reverse=False, collect_matched=record_prefix
    )
    if record_prefix and matched_pre:
        stripped_prefix.extend(matched_pre)
    if not ops_a or not ops_b:
        return ops_a, ops_b, stripped_prefix

    ops_a, ops_b, _ = _dag_strip(ops_a, ops_b, reverse=True, collect_matched=False)
    return ops_a, ops_b, stripped_prefix


def _multi_nodes_cancel(
    prev: _MiterNode, cur: _MiterNode, tol: float = 1e-13
) -> tuple[bool, float]:
    """Return (cancels, phase_delta) if cur @ prev == exp(i * phase_delta) * I."""
    if prev.is_1q or cur.is_1q:
        return False, 0.0
    if prev.qubits != cur.qubits:
        if (
            prev.name in _SYMMETRIC_2Q
            and len(prev.qubits) == 2
            and prev.qubits == (cur.qubits[1], cur.qubits[0])
        ):
            pass
        else:
            return False, 0.0

    pn = prev.name
    cn = cur.name
    if pn == cn and pn in _SELF_INVERSE_MULTI:
        return True, 0.0
    if (pn == "iswap" and cn == "iswap_dg") or (pn == "iswap_dg" and cn == "iswap"):
        return True, 0.0
    if pn == cn and pn in _NEG_ANGLE_MULTI:
        s = prev.params[0] + cur.params[0]
        if abs(s) <= tol:
            return True, 0.0
        if pn == "cp":
            rem = (s + math.pi) % (2.0 * math.pi) - math.pi
            if abs(rem) <= tol:
                return True, 0.0
        else:
            rem = (s + 2.0 * math.pi) % (4.0 * math.pi) - 2.0 * math.pi
            if abs(rem) <= tol:
                return True, 0.0
    if pn == "unitary" and cn == "unitary" and prev.matrix is not None and cur.matrix is not None:
        if prev.matrix.shape == cur.matrix.shape:
            prod = cur.matrix @ prev.matrix
            d = prod.shape[0]
            diag0 = prod[0, 0]
            if abs(diag0) > 1e-12 and np.allclose(
                prod, diag0 * np.eye(d, dtype=np.complex128), atol=tol, rtol=0.0
            ):
                return True, float(math.atan2(diag0.imag, diag0.real))
    return False, 0.0


def _build_simplified_miter(
    ops_a: list[Operation],
    ops_b: list[Operation],
    init_phase: float,
    *,
    record_conj_prefix: bool,
) -> tuple[list[_MiterNode], float, list[_MiterNode]]:
    """Build and simplify M = U_a^dag U_b in O(G) using per-qubit stacks and 1-qubit fusion."""
    nodes: list[_MiterNode | None] = []
    q_stack: dict[int, list[int]] = {}
    phase_acc = float(init_phase)

    def _push_1q(q: int, mat: np.ndarray) -> None:
        nonlocal phase_acc
        stk = q_stack.get(q)
        if stk:
            top_idx = stk[-1]
            top_node = nodes[top_idx]
            if top_node is not None and top_node.is_1q:
                assert top_node.matrix is not None
                fused = mat @ top_node.matrix
                is_id, ph = _is_scalar_identity_2x2(fused)
                if is_id:
                    phase_acc += ph
                    nodes[top_idx] = None
                    stk.pop()
                else:
                    top_node.matrix = fused
                return
        is_id, ph = _is_scalar_identity_2x2(mat)
        if is_id:
            phase_acc += ph
            return
        idx = len(nodes)
        nodes.append(_MiterNode(is_1q=True, qubits=(q,), matrix=mat))
        if stk is None:
            q_stack[q] = [idx]
        else:
            stk.append(idx)

    def _push_multi(node: _MiterNode) -> None:
        nonlocal phase_acc
        qs = node.qubits
        # Check if every qubit in qs sees the exact same multi-qubit gate on top of its stack
        first_stk = q_stack.get(qs[0])
        if first_stk:
            cand_idx = first_stk[-1]
            cand_node = nodes[cand_idx]
            if cand_node is not None and not cand_node.is_1q and len(cand_node.qubits) == len(qs):
                same_top = True
                for q in qs[1:]:
                    stk = q_stack.get(q)
                    if not stk or stk[-1] != cand_idx:
                        same_top = False
                        break
                if same_top:
                    cancels, dph = _multi_nodes_cancel(cand_node, node)
                    if cancels:
                        phase_acc += dph
                        nodes[cand_idx] = None
                        for q in qs:
                            q_stack[q].pop()
                        return
        idx = len(nodes)
        nodes.append(node)
        for q in qs:
            stk = q_stack.get(q)
            if stk is None:
                q_stack[q] = [idx]
            else:
                stk.append(idx)

    # Stream B forward
    for op in ops_b:
        qs = op.qubits
        if len(qs) == 1:
            _push_1q(qs[0], _gate_matrix_np(op.name, _eval_params(op), op.matrix))
        else:
            mat = np.asarray(op.matrix, dtype=np.complex128) if op.name == "unitary" else None
            _push_multi(
                _MiterNode(
                    is_1q=False, qubits=qs, name=op.name, params=_eval_params(op), matrix=mat
                )
            )

    # Stream A^\dagger in reverse
    for op in reversed(ops_a):
        qs = op.qubits
        name = op.name
        if len(qs) == 1:
            _push_1q(qs[0], _gate_matrix_np(name, _eval_params(op), op.matrix).conj().T)
        else:
            params = _eval_params(op)
            if name in _SELF_INVERSE_MULTI:
                _push_multi(_MiterNode(is_1q=False, qubits=qs, name=name, params=params))
            elif name in _NEG_ANGLE_MULTI:
                _push_multi(_MiterNode(is_1q=False, qubits=qs, name=name, params=(-params[0],)))
            elif name == "iswap":
                _push_multi(_MiterNode(is_1q=False, qubits=qs, name="iswap_dg"))
            else:
                mat = _gate_matrix_np(name, params, op.matrix).conj().T
                _push_multi(_MiterNode(is_1q=False, qubits=qs, name="unitary", matrix=mat))

    # Cyclic 1-qubit boundary folding: M -> G_first @ M @ G_first^\dagger preserves Tr(M) and
    # spectrum
    conj_prefix: list[_MiterNode] = []
    changed = True
    while changed:
        changed = False
        for q, stk in list(q_stack.items()):
            if len(stk) >= 2:
                first_idx = stk[0]
                last_idx = stk[-1]
                first_node = nodes[first_idx]
                last_node = nodes[last_idx]
                if (
                    first_node is not None
                    and last_node is not None
                    and first_node.is_1q
                    and last_node.is_1q
                ):
                    assert first_node.matrix is not None and last_node.matrix is not None
                    if record_conj_prefix:
                        conj_prefix.append(
                            _MiterNode(is_1q=True, qubits=(q,), matrix=first_node.matrix)
                        )
                    fused = first_node.matrix @ last_node.matrix
                    nodes[first_idx] = None
                    stk.pop(0)
                    is_id, ph = _is_scalar_identity_2x2(fused)
                    if is_id:
                        phase_acc += ph
                        nodes[last_idx] = None
                        stk.pop()
                    else:
                        last_node.matrix = fused
                    changed = True

    active_nodes = [nd for nd in nodes if nd is not None]
    return active_nodes, phase_acc, conj_prefix


def _connected_components(
    nodes: Sequence[_MiterNode],
) -> list[tuple[tuple[int, ...], list[_MiterNode]]]:
    """Partition miter nodes into disconnected qubit components via Union-Find."""
    parent: dict[int, int] = {}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for nd in nodes:
        qs = nd.qubits
        for q in qs:
            if q not in parent:
                parent[q] = q
        q0 = qs[0]
        for q in qs[1:]:
            _union(q0, q)

    comp_qubits: dict[int, list[int]] = {}
    for q in parent:
        r = _find(q)
        lst = comp_qubits.get(r)
        if lst is None:
            comp_qubits[r] = [q]
        else:
            lst.append(q)

    comp_nodes: dict[int, list[_MiterNode]] = {r: [] for r in comp_qubits}
    for nd in nodes:
        r = _find(nd.qubits[0])
        comp_nodes[r].append(nd)

    result: list[tuple[tuple[int, ...], list[_MiterNode]]] = []
    for r in sorted(comp_qubits):
        qs_sorted = tuple(sorted(comp_qubits[r]))
        qmap = {orig_q: i for i, orig_q in enumerate(qs_sorted)}
        remapped = [
            _MiterNode(
                is_1q=nd.is_1q,
                qubits=tuple(qmap[q] for q in nd.qubits),
                name=nd.name,
                params=nd.params,
                matrix=nd.matrix,
            )
            for nd in comp_nodes[r]
        ]
        result.append((qs_sorted, remapped))
    return result


def _clifford_ops_from_miter_nodes(nodes: Sequence[_MiterNode]) -> list[Operation] | None:
    """Convert miter nodes to pure CLIFFORD_GATES Operations, or return None if non-Clifford."""
    cliff_ops: list[Operation] = []
    for nd in nodes:
        if nd.is_1q:
            assert nd.matrix is not None
            seq = _decompose_1q_clifford(nd.matrix)
            if seq is None:
                return None
            q = nd.qubits[0]
            for gname in seq:
                cliff_ops.append(Operation(name=gname, qubits=(q,)))
        else:
            name = nd.name
            qs = nd.qubits
            if name in CLIFFORD_GATES:
                cliff_ops.append(Operation(name=name, qubits=qs))
            elif name == "iswap_dg":
                cliff_ops.append(Operation(name="z", qubits=(qs[0],)))
                cliff_ops.append(Operation(name="z", qubits=(qs[1],)))
                cliff_ops.append(Operation(name="iswap", qubits=qs))
            elif name == "cp" and len(qs) == 2:
                ang = nd.params[0] % (2.0 * math.pi)
                if abs(ang) <= 1e-12 or abs(ang - 2.0 * math.pi) <= 1e-12:
                    continue
                if abs(ang - math.pi) <= 1e-12:
                    cliff_ops.append(Operation(name="cz", qubits=qs))
                else:
                    return None
            else:
                return None
    return cliff_ops


def _verify_clifford_miter_component(
    nodes: Sequence[_MiterNode],
    n_comp: int,
) -> tuple[bool, float, float] | None:
    """Verify a Clifford miter component via bit-packed symplectic Pauli propagation in O(G * n /
    64).

    Returns (is_identity_up_to_phase, process_fidelity_est, op_norm_lb) or None if non-Clifford.
    """
    cliff_ops = _clifford_ops_from_miter_nodes(nodes)
    if cliff_ops is None:
        return None

    num_words = 2 * n_comp
    tab = BitPackedPauliTableau(n_comp, num_words)
    # Initialize X_0..X_{n-1} in words 0..n-1 and Z_0..Z_{n-1} in words n..2n-1
    idx = np.arange(n_comp, dtype=np.intp)
    x_word = idx >> 6
    x_bit = np.uint64(1) << (idx & 63).astype(np.uint64)
    tab.x[idx, x_word] = x_bit

    z_idx = idx + n_comp
    z_word = z_idx >> 6
    z_bit = np.uint64(1) << (z_idx & 63).astype(np.uint64)
    tab.z[idx, z_word] = z_bit

    init_x = tab.x.copy()
    init_z = tab.z.copy()

    tab.propagate(cliff_ops, inverse=False)

    if np.array_equal(tab.x, init_x) and np.array_equal(tab.z, init_z) and not np.any(tab.sign):
        return True, 1.0, 0.0

    # Non-equivalent Clifford: if any invariant Pauli flipped sign, Tr(M) == 0 exactly.
    # For any non-scalar Clifford unitary, ||M - e^{i phi} I||_op >= sqrt(2).
    if np.array_equal(tab.x, init_x) and np.array_equal(tab.z, init_z):
        # Pure Pauli operator (non-identity): orthogonal to I, eigenvalues {+1, -1}
        return False, 0.0, 2.0
    return False, 0.0, math.sqrt(2.0)


def _eval_dense_component(
    nodes: Sequence[_MiterNode],
    n_comp: int,
    phase_acc: float,
    *,
    need_witness: bool,
) -> tuple[complex, float, float, float, np.ndarray | None]:
    """Compute exact (norm_trace, f_pro, phase, op_norm, local_witness) for a small component."""
    d = 1 << n_comp
    m = np.eye(d, dtype=np.complex128)
    _apply_miter_nodes_to_array(m, nodes, n_comp)

    raw_tr = complex(np.trace(m))
    rot = complex(math.cos(phase_acc), math.sin(phase_acc))
    tau = raw_tr * rot
    norm_tr = tau / d
    f_pro = min(1.0, float(abs(norm_tr) ** 2))
    phase = float(np.angle(tau)) if abs(tau) > 1e-15 else 0.0

    frob_sq = max(0.0, 2.0 * d - 2.0 * abs(tau))
    if frob_sq <= 1e-26:
        return norm_tr, f_pro, phase, 0.0, None

    local_phase = phase - phase_acc
    shift = complex(math.cos(local_phase), math.sin(local_phase))
    m.flat[:: d + 1] -= shift
    delta = m

    if need_witness:
        _, svals, vh = np.linalg.svd(delta, full_matrices=False)
        return norm_tr, f_pro, phase, float(svals[0]), vh[0].conj()
    svals = np.linalg.svd(delta, compute_uv=False)
    return norm_tr, f_pro, phase, float(svals[0]), None


def _probe_medium_component(
    nodes: Sequence[_MiterNode],
    n_comp: int,
    phase_acc: float,
    eff_atol: float,
    seed: int | None,
    n_probes: int = 8,
) -> tuple[bool, float, float, float, np.ndarray | None]:
    """Batched randomized Haar statevector screening of non-Clifford components."""
    d = 1 << n_comp
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((d, n_probes)) + 1.0j * rng.standard_normal((d, n_probes))
    norms = np.linalg.norm(vecs, axis=0, keepdims=True)
    vecs /= norms

    out = vecs.copy()
    _apply_miter_nodes_to_array(out, nodes, n_comp)
    if phase_acc != 0.0:
        out *= complex(math.cos(phase_acc), math.sin(phase_acc))

    overlaps = np.einsum("ij,ij->j", vecs.conj(), out)
    mean_ov = complex(np.mean(overlaps))
    f_pro = min(1.0, float(abs(mean_ov) ** 2))
    phase = float(np.angle(mean_ov)) if abs(mean_ov) > 1e-15 else 0.0
    shift = complex(math.cos(phase), math.sin(phase))
    residuals = np.linalg.norm(out - shift * vecs, axis=0)
    worst_idx = int(np.argmax(residuals))
    op_norm_lb = float(residuals[worst_idx])
    is_equiv = op_norm_lb <= eff_atol
    witness = None if is_equiv else vecs[:, worst_idx].copy()
    return is_equiv, f_pro, phase, op_norm_lb, witness


def _lift_and_backprop_witness(
    local_witness: np.ndarray,
    active_qubits: tuple[int, ...],
    n: int,
    conj_prefix: Sequence[_MiterNode],
    stripped_prefix: Sequence[Operation],
) -> np.ndarray:
    """Embed a local component witness into the full 2^n space and pull back through prefixes."""
    k = len(active_qubits)
    if k == n:
        full_w = local_witness.copy()
    else:
        full_w = np.zeros(1 << n, dtype=np.complex128)
        idx = np.arange(1 << k, dtype=np.intp)
        target_idx = np.zeros(1 << k, dtype=np.intp)
        for bit_pos, orig_q in enumerate(active_qubits):
            src_shift = k - 1 - bit_pos
            dst_shift = n - 1 - orig_q
            target_idx |= ((idx >> src_shift) & 1) << dst_shift
        full_w[target_idx] = local_witness

    for nd in reversed(conj_prefix):
        assert nd.matrix is not None
        _apply_1q_mat(full_w, nd.qubits[0], n, nd.matrix.conj().T)

    if stripped_prefix:
        _apply_ops_to_array(full_w, stripped_prefix, n, inverse=True)
    return full_w


def _lightcone_disprove_large_non_clifford(
    nodes: Sequence[_MiterNode],
    n_comp: int,
    eff_atol: float,
    *,
    budget: int,
    max_work: int,
    max_probes: int,
) -> bool:
    """Try to disprove scalar identity through affordable local lightcones."""
    # Check if any single qubit q has a small backward lightcone in the miter
    # For any qubit q, M = e^{i phi} I implies M^\dagger Z_q M = Z_q and M^\dagger X_q M = X_q.
    # Equivalently, the backward lightcone of q in M must act as a scalar on q's Pauli algebra.
    num_nodes = len(nodes)
    checked = 0
    for target_q in range(n_comp):
        in_cone = bytearray(n_comp)
        in_cone[target_q] = 1
        cone_size = 1
        kept_rev: list[int] = []
        too_big = False
        for idx in range(num_nodes - 1, -1, -1):
            qs = nodes[idx].qubits
            hit = False
            for q in qs:
                if in_cone[q]:
                    hit = True
                    break
            if hit:
                kept_rev.append(idx)
                for q in qs:
                    if not in_cone[q]:
                        in_cone[q] = 1
                        cone_size += 1
                        if not _workspace_fits(cone_size, budget, 128) or not _workspace_fits(
                            cone_size, max_work, 1
                        ):
                            too_big = True
                            break
                if too_big:
                    break
        if too_big or not kept_rev or not _workspace_fits(cone_size, max_work, len(kept_rev)):
            continue

        checked += 1
        active_qs = tuple(q for q in range(n_comp) if in_cone[q])
        qmap = {orig_q: i for i, orig_q in enumerate(active_qs)}
        local_target = qmap[target_q]
        local_nodes = [
            _MiterNode(
                is_1q=nodes[i].is_1q,
                qubits=tuple(qmap[q] for q in nodes[i].qubits),
                name=nodes[i].name,
                params=nodes[i].params,
                matrix=nodes[i].matrix,
            )
            for i in reversed(kept_rev)
        ]
        # Test M_lc |0...0> vs |0...0> on Z_{local_target}: <0|M^dag Z_q M|0> must equal +1
        d = 1 << cone_size
        psi0 = np.zeros(d, dtype=np.complex128)
        psi0[0] = 1.0
        _apply_miter_nodes_to_array(psi0, local_nodes, cone_size)
        probs = np.abs(psi0) ** 2
        view = probs.reshape((1 << local_target, 2, -1))
        exp_z = float(np.sum(view[:, 0, :]) - np.sum(view[:, 1, :]))
        if abs(exp_z - 1.0) > max(eff_atol, 1e-10):
            return True
        if checked >= max_probes:
            break
    return False


def lightcone_reduce(
    circuit: Circuit | str | Any,
    target_qubits: Iterable[int],
) -> LightConeReport:
    """Extract the minimal causal subcircuit affecting ``target_qubits`` via backward DAG
    traversal.
    """
    circ = _normalize_circuit(circuit)
    n = circ.num_qubits

    validated_targets: list[int] = []
    seen_targets: set[int] = set()
    for q in target_qubits:
        if isinstance(q, bool) or not isinstance(q, int):
            raise ValidationError(f"target_qubits must contain integers, got {q!r}.")
        if q < 0 or q >= n:
            raise ValidationError(f"Target qubit {q} out of range for {n}-qubit circuit.")
        if q not in seen_targets:
            seen_targets.add(q)
            validated_targets.append(q)

    ops = circ.operations
    total_gates = len(ops)

    if not validated_targets:
        return LightConeReport(
            reduced_circuit=Circuit(1, global_phase=circ.global_phase),
            kept_gate_indices=(),
            active_qubits=(),
            reduction_ratio=1.0 if total_gates > 0 else 0.0,
            qubit_map={},
        )

    def _op_qubits_and_clbits(op: Operation) -> tuple[set[int], set[int], set[int]]:
        qs: set[int] = set(op.qubits)
        read_cb: set[int] = set(op.condition.bits) if op.condition is not None else set()
        write_cb: set[int] = set(op.clbits)
        for blk in op.blocks:
            for sub in blk.operations:
                sub_q, sub_r, sub_w = _op_qubits_and_clbits(sub)
                qs.update(sub_q)
                read_cb.update(sub_r)
                write_cb.update(sub_w)
        return qs, read_cb, write_cb

    def _remap_op(op: Operation, qmap: Mapping[int, int], width: int, n_clbits: int) -> Operation:
        if not op.blocks:
            return Operation(
                name=op.name,
                qubits=tuple(qmap[q] for q in op.qubits),
                params=op.params,
                clbits=op.clbits,
                matrix=op.matrix,
                kraus=op.kraus,
                condition=op.condition,
                blocks=(),
            )
        remapped_blocks = tuple(
            Circuit(
                width,
                operations=tuple(_remap_op(sub, qmap, width, n_clbits) for sub in blk.operations),
                num_clbits=n_clbits,
                global_phase=blk.global_phase,
            )
            for blk in op.blocks
        )
        return Operation(
            name=op.name,
            qubits=tuple(qmap[q] for q in op.qubits),
            params=op.params,
            clbits=op.clbits,
            matrix=op.matrix,
            kraus=op.kraus,
            condition=op.condition,
            blocks=remapped_blocks,
        )

    in_cone = bytearray(n)
    for q in validated_targets:
        in_cone[q] = 1
    needed_clbits: set[int] = set()
    kept_rev: list[int] = []

    for idx in range(total_gates - 1, -1, -1):
        op = ops[idx]
        name = op.name
        if name == "id" or name == "barrier":
            continue
        if not op.blocks and op.condition is None and not op.clbits:
            qs = op.qubits
            k = len(qs)
            if k == 1:
                if in_cone[qs[0]]:
                    kept_rev.append(idx)
            elif k == 2:
                q0, q1 = qs[0], qs[1]
                if in_cone[q0] or in_cone[q1]:
                    kept_rev.append(idx)
                    in_cone[q0] = 1
                    in_cone[q1] = 1
            else:
                hit = False
                for q in qs:
                    if in_cone[q]:
                        hit = True
                        break
                if hit:
                    kept_rev.append(idx)
                    for q in qs:
                        in_cone[q] = 1
        else:
            op_qs, read_cb, write_cb = _op_qubits_and_clbits(op)
            if any(in_cone[q] for q in op_qs) or (write_cb & needed_clbits):
                kept_rev.append(idx)
                for q in op_qs:
                    in_cone[q] = 1
                needed_clbits.update(read_cb)

    kept_gate_indices = tuple(reversed(kept_rev))
    active_qubits = tuple(q for q in range(n) if in_cone[q])
    qubit_map = {orig_q: new_q for new_q, orig_q in enumerate(active_qubits)}

    width = len(active_qubits)
    n_clbits = circ.num_clbits
    remapped_ops = tuple(
        _remap_op(ops[idx], qubit_map, width, n_clbits) for idx in kept_gate_indices
    )
    reduced_circuit = Circuit(
        width,
        operations=remapped_ops,
        num_clbits=n_clbits,
        global_phase=circ.global_phase,
    )
    reduction_ratio = 1.0 - (len(kept_gate_indices) / total_gates) if total_gates > 0 else 0.0

    return LightConeReport(
        reduced_circuit=reduced_circuit,
        kept_gate_indices=kept_gate_indices,
        active_qubits=active_qubits,
        reduction_ratio=float(reduction_ratio),
        qubit_map=qubit_map,
    )


def _parse_observable(
    observable: str | PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian,
    num_qubits: int,
) -> PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian:
    if isinstance(observable, str):
        obs: PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian = PauliString(
            observable
        )
    elif isinstance(observable, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)):
        obs = observable
    else:
        raise ValidationError(f"Unsupported observable type: {type(observable).__name__}.")

    if isinstance(obs, (PauliString, Hamiltonian)):
        first = _pauli_terms(obs)[0]
        width = len(first.paulis)
    else:
        width = obs.num_qubits

    if width != num_qubits:
        raise ValidationError(
            f"Observable width {width} does not match circuit qubit count {num_qubits}."
        )
    return obs


def _remap_observable(
    observable: PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian,
    qubit_map: Mapping[int, int],
) -> SparsePauliString | SparseHamiltonian:
    width = len(qubit_map)
    terms = _pauli_terms(observable)
    remapped_terms = tuple(
        SparsePauliString(
            num_qubits=width,
            sites=tuple((qubit_map[q], p) for q, p in _pauli_sites(term)),
            coefficient=term.coefficient,
        )
        for term in terms
    )
    if len(remapped_terms) == 1:
        return remapped_terms[0]
    return SparseHamiltonian(remapped_terms)


def _is_pure_clifford_circuit(circuit: Circuit) -> bool:
    for op in circuit.operations:
        if op.name in _NOOP_GATES:
            continue
        if op.name not in CLIFFORD_GATES:
            return False
    return True


def _clifford_expectation(
    circuit: Circuit,
    observable: SparsePauliString | SparseHamiltonian,
) -> float:
    """Compute exact <0|U^dag O U|0> for a Clifford circuit via BitPackedPauliTableau."""
    terms = _pauli_terms(observable)
    num_terms = len(terms)
    n = circuit.num_qubits
    tab = BitPackedPauliTableau(n, num_terms)
    coeffs = np.empty(num_terms, dtype=np.float64)
    for t_idx, term in enumerate(terms):
        coeffs[t_idx] = float(term.coefficient)
        w = t_idx >> 6
        bit = np.uint64(1) << np.uint64(t_idx & 63)
        for q, p in _pauli_sites(term):
            if p == "X":
                tab.x[q, w] |= bit
            elif p == "Z":
                tab.z[q, w] |= bit
            elif p == "Y":
                tab.x[q, w] |= bit
                tab.z[q, w] |= bit

    tab.propagate(circuit.operations, inverse=True)

    # A Pauli word has nonzero <0|P|0> iff x_bits are all 0 across all wires.
    any_x = np.bitwise_or.reduce(tab.x, axis=0)
    total = 0.0
    for t_idx in range(num_terms):
        w = t_idx >> 6
        bit = np.uint64(1) << np.uint64(t_idx & 63)
        if not (any_x[w] & bit):
            sign = -1.0 if (tab.sign[w] & bit) else 1.0
            total += coeffs[t_idx] * sign
    return float(total)


class CircuitEquivalenceChecker:
    """Tensor-network unitary and lightcone-accelerated observable equivalence checker."""

    @staticmethod
    def _validate_atol(atol: float) -> float:
        if isinstance(atol, bool) or not isinstance(atol, (int, float, np.integer, np.floating)):
            raise ValidationError(f"atol must be a finite nonnegative real number; got {atol!r}.")
        val = float(atol)
        if not np.isfinite(val) or val < 0.0:
            raise ValidationError(f"atol must be a finite nonnegative real number; got {atol!r}.")
        return val

    @staticmethod
    def _validate_seed(seed: int | None) -> int | None:
        if seed is None:
            return None
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValidationError(f"seed must be an integer or None; got {seed!r}.")
        return int(seed)

    @staticmethod
    def _validate_binding_value(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValidationError(f"Binding values must be finite real numbers; got {value!r}.")
        val = float(value)
        if not np.isfinite(val):
            raise ValidationError(f"Binding values must be finite real numbers; got {value!r}.")
        return val

    def __init__(
        self,
        *,
        atol: float = 1e-8,
        n_random_params: int = 5,
        seed: int | None = None,
        max_memory_mb: float | None = None,
        max_dense_work: int = 1 << 30,
        n_probes: int = 8,
        max_lightcone_work: int = 1 << 20,
        max_lightcone_probes: int = 16,
    ) -> None:
        # Dense SVD work grows cubically in the matrix dimension, not linearly
        # in the number of wires. Work budgets are independent of RAM budgets.
        for name, val in (
            ("max_dense_work", max_dense_work),
            ("n_probes", n_probes),
            ("max_lightcone_work", max_lightcone_work),
            ("max_lightcone_probes", max_lightcone_probes),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValidationError(f"{name} must be a positive integer.")
        if max_memory_mb is not None:
            resolve_memory_budget_bytes(max_memory_mb)
        self.max_memory_mb = max_memory_mb
        self.max_dense_work = max_dense_work
        self.n_probes = n_probes
        self.max_lightcone_work = max_lightcone_work
        self.max_lightcone_probes = max_lightcone_probes
        if (
            isinstance(n_random_params, bool)
            or not isinstance(n_random_params, int)
            or n_random_params < 1
        ):
            raise ValidationError("n_random_params must be an integer >= 1.")
        self.atol = self._validate_atol(atol)
        self.n_random_params = int(n_random_params)
        self.seed = self._validate_seed(seed)

    def _evaluate_bound_pair(
        self,
        bound_a: Circuit,
        bound_b: Circuit,
        n: int,
        eff_atol: float,
    ) -> tuple[bool, float, float, float, np.ndarray | None, str]:
        """Evaluate a bound pair (bound_a, bound_b) using tiered unlimited-qubit verification."""
        if bound_a.parameters:
            raise ValidationError(
                f"Circuit still has unbound parameters: {sorted(bound_a.parameters)}."
            )
        if bound_b.parameters:
            raise ValidationError(
                f"Circuit still has unbound parameters: {sorted(bound_b.parameters)}."
            )

        phi_a = float(bound_a.global_phase.evaluate({}))
        phi_b = float(bound_b.global_phase.evaluate({}))
        init_phase = phi_b - phi_a

        ops_a = [op for op in bound_a.operations if op.name not in _NOOP_GATES]
        ops_b = [op for op in bound_b.operations if op.name not in _NOOP_GATES]

        budget = resolve_memory_budget_bytes(self.max_memory_mb)
        need_full_witness = _workspace_fits(n, budget, 96)

        def dense_fits(width: int) -> bool:
            return _workspace_fits(width, self.max_dense_work, 1, scale=3) and _workspace_fits(
                width, budget, 128, scale=2
            )

        def probe_fits(width: int) -> bool:
            return _workspace_fits(width, budget, 128 * self.n_probes)

        def lightcone_disproves(nodes, width: int) -> bool:
            return _lightcone_disprove_large_non_clifford(
                nodes,
                width,
                eff_atol,
                budget=budget,
                max_work=self.max_lightcone_work,
                max_probes=self.max_lightcone_probes,
            )

        # Tier 1: O(G) structural prefix/suffix cancellation + 1-qubit miter fusion
        rem_a, rem_b, stripped_prefix = _strip_dag_prefix_suffix(
            ops_a, ops_b, record_prefix=need_full_witness
        )

        if not rem_a and not rem_b:
            phase = _wrap_phase(init_phase)
            return True, 1.0, phase, 0.0, None, "structural_cancellation"

        miter_nodes, phase_acc, conj_prefix = _build_simplified_miter(
            rem_a, rem_b, init_phase, record_conj_prefix=need_full_witness
        )

        if not miter_nodes:
            phase = _wrap_phase(phase_acc)
            return True, 1.0, phase, 0.0, None, "miter_cancellation"

        # Tier 2: Connected-component decomposition of the simplified miter
        components = _connected_components(miter_nodes)

        # Single active component
        if len(components) == 1:
            comp_qs, comp_nodes = components[0]
            n_comp = len(comp_qs)

            if dense_fits(n_comp):
                _, f_pro, phase, op_norm, local_w = _eval_dense_component(
                    comp_nodes, n_comp, phase_acc, need_witness=need_full_witness
                )
                is_equiv = op_norm <= eff_atol
                witness = None
                if not is_equiv and need_full_witness and local_w is not None:
                    witness = _lift_and_backprop_witness(
                        local_w, comp_qs, n, conj_prefix, stripped_prefix
                    )
                return is_equiv, f_pro, phase, op_norm, witness, "dense_miter"

            # Tier 3: Clifford symplectic Pauli propagation (unlimited qubits)
            cliff_res = _verify_clifford_miter_component(comp_nodes, n_comp)
            if cliff_res is not None:
                is_equiv, f_pro, op_norm = cliff_res
                phase = _wrap_phase(phase_acc) if is_equiv else 0.0
                return is_equiv, f_pro, phase, op_norm, None, "pauli_propagation"

            # Tier 4A: Batched randomized statevector probe screening (governed by memory budget)
            if not probe_fits(n_comp):
                if lightcone_disproves(comp_nodes, n_comp):
                    return False, 0.0, 0.0, 2.0, None, "lightcone_probe"
                raise ResourceError(
                    f"Randomized statevector probes for {n_comp} qubits exceed the memory budget."
                )

            is_equiv, f_pro, phase, op_norm, local_w = _probe_medium_component(
                comp_nodes, n_comp, phase_acc, eff_atol, self.seed, self.n_probes
            )
            return is_equiv, f_pro, phase, op_norm, None, "randomized_probe"

        # Multiple disconnected components: M = exp(i * phase_acc) * kron_j M_j
        total_active = sum(len(qs) for qs, _ in components)
        if dense_fits(total_active):
            # Combine active qubits into one small dense miter for exact op_norm & witness
            all_qs = tuple(sorted(q for qs, _ in components for q in qs))
            qmap = {orig_q: i for i, orig_q in enumerate(all_qs)}
            remapped_all = [
                _MiterNode(
                    is_1q=nd.is_1q,
                    qubits=tuple(qmap[q] for q in nd.qubits),
                    name=nd.name,
                    params=nd.params,
                    matrix=nd.matrix,
                )
                for nd in miter_nodes
            ]
            _, f_pro, phase, op_norm, local_w = _eval_dense_component(
                remapped_all, total_active, phase_acc, need_witness=need_full_witness
            )
            is_equiv = op_norm <= eff_atol
            witness = None
            if not is_equiv and need_full_witness and local_w is not None:
                witness = _lift_and_backprop_witness(
                    local_w, all_qs, n, conj_prefix, stripped_prefix
                )
            return is_equiv, f_pro, phase, op_norm, witness, "dense_miter"

        # Large multi-component tensor product (e.g., 100..10,000q with local differences)
        prod_norm_tr = complex(math.cos(phase_acc), math.sin(phase_acc))
        all_equiv = True
        max_comp_op_norm = 0.0
        used_method = "component_product"

        for comp_qs, comp_nodes in components:
            n_comp = len(comp_qs)
            if dense_fits(n_comp):
                norm_tr_j, _, _, op_norm_j, _ = _eval_dense_component(
                    comp_nodes, n_comp, 0.0, need_witness=False
                )
                prod_norm_tr *= norm_tr_j
                if op_norm_j > eff_atol:
                    all_equiv = False
                if op_norm_j > max_comp_op_norm:
                    max_comp_op_norm = op_norm_j
            else:
                cliff_res = _verify_clifford_miter_component(comp_nodes, n_comp)
                if cliff_res is not None:
                    eq_j, f_j, op_j = cliff_res
                    used_method = "pauli_propagation"
                    if not eq_j:
                        all_equiv = False
                        prod_norm_tr *= math.sqrt(f_j)
                        max_comp_op_norm = max(max_comp_op_norm, op_j)
                else:
                    if probe_fits(n_comp):
                        eq_j, f_j, ph_j, op_j, _ = _probe_medium_component(
                            comp_nodes, n_comp, 0.0, eff_atol, self.seed, self.n_probes
                        )
                        used_method = "randomized_probe"
                        prod_norm_tr *= math.sqrt(f_j) * complex(math.cos(ph_j), math.sin(ph_j))
                        if not eq_j:
                            all_equiv = False
                        max_comp_op_norm = max(max_comp_op_norm, op_j)
                    elif lightcone_disproves(comp_nodes, n_comp):
                        all_equiv = False
                        prod_norm_tr = 0.0
                        max_comp_op_norm = max(max_comp_op_norm, 2.0)
                        used_method = "lightcone_probe"
                    else:
                        raise ResourceError(
                            f"Unreduced non-Clifford component of {n_comp} qubits exceeds "
                            f"configured memory budget for dense probe verification."
                        )

        f_pro = min(1.0, float(abs(prod_norm_tr) ** 2))
        phase = float(np.angle(prod_norm_tr)) if abs(prod_norm_tr) > 1e-15 else 0.0
        op_norm = 0.0 if all_equiv else max_comp_op_norm
        return all_equiv, f_pro, phase, op_norm, None, used_method

    @staticmethod
    def check_approximate_equivalence(original, compiled, *, tolerance=1e-6, **options):
        """Bound process infidelity without changing the exact checker contract."""
        from .pauli_verify import verify_approximate

        return verify_approximate(original, compiled, tolerance=tolerance, **options)

    def check_unitary_equivalence(
        self,
        circuit_a: Circuit | str | Any,
        circuit_b: Circuit | str | Any,
        *,
        atol: float | None = None,
        bindings: Mapping[str, float] | Sequence[Mapping[str, float]] | None = None,
    ) -> EquivalenceReport:
        """Verify global-phase-invariant unitary equivalence."""
        eff_atol = self.atol if atol is None else self._validate_atol(atol)
        c_a = _normalize_circuit(circuit_a)
        c_b = _normalize_circuit(circuit_b)
        if c_a.num_qubits != c_b.num_qubits:
            raise ValidationError(f"Qubit count mismatch: {c_a.num_qubits} != {c_b.num_qubits}.")
        _validate_unitary_circuit(c_a)
        _validate_unitary_circuit(c_b)

        n = c_a.num_qubits

        binding_list: list[dict[str, float]]
        if bindings is None:
            all_params = sorted(set(c_a.parameters) | set(c_b.parameters))
            if not all_params:
                binding_list = [{}]
            else:
                rng = np.random.default_rng(self.seed)
                binding_list = [
                    {
                        name: float(val)
                        for name, val in zip(
                            all_params, rng.uniform(0.0, 2.0 * np.pi, len(all_params)), strict=False
                        )
                    }
                    for _ in range(self.n_random_params)
                ]
        elif isinstance(bindings, Mapping):
            base = {str(k): self._validate_binding_value(v) for k, v in bindings.items()}
            rem_a = _bind_available(c_a, base)
            rem_b = _bind_available(c_b, base)
            rem_params = sorted(set(rem_a.parameters) | set(rem_b.parameters))
            if not rem_params:
                binding_list = [base]
            else:
                rng = np.random.default_rng(self.seed)
                binding_list = [
                    {
                        **base,
                        **{
                            name: float(val)
                            for name, val in zip(
                                rem_params,
                                rng.uniform(0.0, 2.0 * np.pi, len(rem_params)),
                                strict=False,
                            )
                        },
                    }
                    for _ in range(self.n_random_params)
                ]
        else:
            binding_list = [
                {str(k): self._validate_binding_value(v) for k, v in b.items()} for b in bindings
            ]
            if not binding_list:
                raise ValidationError("bindings sequence must not be empty.")

        min_f_pro = 1.0
        worst_op_norm = -1.0
        worst_phase = 0.0
        worst_witness: np.ndarray | None = None
        worst_binding: dict[str, float] = {}
        all_equiv = True
        method = "dense_miter"

        for b in binding_list:
            bound_a = _bind_available(c_a, b)
            bound_b = _bind_available(c_b, b)
            eq_b, f_pro, phase, op_norm, witness, method = self._evaluate_bound_pair(
                bound_a, bound_b, n, eff_atol
            )
            if not eq_b:
                all_equiv = False
            min_f_pro = min(min_f_pro, f_pro)
            if op_norm > worst_op_norm:
                worst_op_norm = op_norm
                worst_phase = phase
                worst_witness = witness
                worst_binding = dict(b)

        is_equiv = all_equiv and (worst_op_norm <= eff_atol)
        return EquivalenceReport(
            equivalent=is_equiv,
            process_fidelity=min_f_pro,
            global_phase_diff=worst_phase,
            operator_norm_diff=worst_op_norm,
            max_error=worst_op_norm,
            witness_state=None if is_equiv else worst_witness,
            details={
                "num_qubits": n,
                "tested_bindings": len(binding_list),
                "worst_binding": worst_binding,
                "method": method,
            },
        )

    def check_observable_equivalence(
        self,
        circuit_a: Circuit | str | Any,
        circuit_b: Circuit | str | Any,
        observable: str | PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian,
        *,
        n_random_params: int | None = None,
        atol: float | None = None,
        seed: int | None = None,
    ) -> EquivalenceReport:
        """Verify observable expectation equivalence after DAG lightcone pruning."""
        eff_n_params = self.n_random_params if n_random_params is None else n_random_params
        if isinstance(eff_n_params, bool) or not isinstance(eff_n_params, int) or eff_n_params < 1:
            raise ValidationError("n_random_params must be >= 1.")
        eff_atol = self.atol if atol is None else self._validate_atol(atol)

        c_a = _normalize_circuit(circuit_a)
        c_b = _normalize_circuit(circuit_b)
        if c_a.num_qubits != c_b.num_qubits:
            raise ValidationError(f"Qubit count mismatch: {c_a.num_qubits} != {c_b.num_qubits}.")

        obs = _parse_observable(observable, c_a.num_qubits)
        target_qubits = sorted({q for term in _pauli_terms(obs) for q, _ in _pauli_sites(term)})

        if not target_qubits:
            return EquivalenceReport(
                equivalent=True,
                process_fidelity=None,
                global_phase_diff=None,
                operator_norm_diff=None,
                max_error=0.0,
                witness_state=None,
                details={
                    "tested_bindings": 0,
                    "target_qubits": (),
                    "note": "identity_observable",
                },
            )

        lc_a = lightcone_reduce(c_a, target_qubits)
        lc_b = lightcone_reduce(c_b, target_qubits)
        obs_a = _remap_observable(obs, lc_a.qubit_map)
        obs_b = _remap_observable(obs, lc_b.qubit_map)

        all_params = sorted(
            set(lc_a.reduced_circuit.parameters) | set(lc_b.reduced_circuit.parameters)
        )
        if not all_params:
            binding_list: list[dict[str, float]] = [{}]
        else:
            effective_seed = self.seed if seed is None else self._validate_seed(seed)
            rng = np.random.default_rng(effective_seed)
            binding_list = [
                {
                    name: float(val)
                    for name, val in zip(
                        all_params, rng.uniform(0.0, 2.0 * np.pi, len(all_params)), strict=False
                    )
                }
                for _ in range(eff_n_params)
            ]

        # Fast path: structurally identical lightcone circuits
        if (
            lc_a.active_qubits == lc_b.active_qubits
            and lc_a.reduced_circuit.operations == lc_b.reduced_circuit.operations
        ):
            return EquivalenceReport(
                equivalent=True,
                process_fidelity=None,
                global_phase_diff=None,
                operator_norm_diff=None,
                max_error=0.0,
                witness_state=None,
                details={
                    "tested_bindings": len(binding_list),
                    "target_qubits": tuple(target_qubits),
                    "active_qubits_a": lc_a.active_qubits,
                    "active_qubits_b": lc_b.active_qubits,
                    "reduction_ratio_a": lc_a.reduction_ratio,
                    "reduction_ratio_b": lc_b.reduction_ratio,
                    "worst_binding": dict(binding_list[-1]),
                    "worst_values": (0.0, 0.0),
                },
            )

        use_clifford_a = not lc_a.reduced_circuit.parameters and _is_pure_clifford_circuit(
            lc_a.reduced_circuit
        )
        use_clifford_b = not lc_b.reduced_circuit.parameters and _is_pure_clifford_circuit(
            lc_b.reduced_circuit
        )

        max_err = 0.0
        worst_pair: tuple[float, float] = (0.0, 0.0)
        worst_binding: dict[str, float] = {}

        for b in binding_list:
            bound_a = _bind_available(lc_a.reduced_circuit, b)
            bound_b = _bind_available(lc_b.reduced_circuit, b)
            val_a = (
                _clifford_expectation(bound_a, obs_a)
                if use_clifford_a
                else float(expectation(bound_a, obs_a))
            )
            val_b = (
                _clifford_expectation(bound_b, obs_b)
                if use_clifford_b
                else float(expectation(bound_b, obs_b))
            )
            err = abs(val_a - val_b)
            if err >= max_err:
                max_err = err
                worst_pair = (val_a, val_b)
                worst_binding = dict(b)

        is_equiv = max_err <= eff_atol
        return EquivalenceReport(
            equivalent=is_equiv,
            process_fidelity=None,
            global_phase_diff=None,
            operator_norm_diff=None,
            max_error=max_err,
            witness_state=None,
            details={
                "tested_bindings": len(binding_list),
                "target_qubits": tuple(target_qubits),
                "active_qubits_a": lc_a.active_qubits,
                "active_qubits_b": lc_b.active_qubits,
                "reduction_ratio_a": lc_a.reduction_ratio,
                "reduction_ratio_b": lc_b.reduction_ratio,
                "worst_binding": worst_binding,
                "worst_values": worst_pair,
            },
        )


__all__ = [
    "CircuitEquivalenceChecker",
    "EquivalenceReport",
    "LightConeReport",
    "lightcone_reduce",
]
