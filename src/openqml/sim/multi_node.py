"""Multi-node hierarchical distributed statevector simulator with SWAP coalescing."""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..autodiff._common import _binding_columns, _names, _observables, _real_array
from ..autodiff.adjoint import _derivative_matrix
from ..errors import ValidationError
from ..ir.core import Circuit
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _dense_word,
    _pauli_terms,
)
from ._device_ops import matrix_cotangent
from .dense import _apply_matrix, _gate_matrix, _TensorOps
from .distributed_state import _require_unitary_circuit
from .subspace_sim import _normalize_scalar_bindings

_MAX_CACHE_ENTRIES = 256
_RANK_GROUP_CACHE_LOCK = threading.Lock()
_RANK_GROUP_CACHE: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}


def _global_peer(dist, group, local_rank: int) -> int:
    if group is None:
        return int(local_rank)
    return int(dist.get_global_rank(group, int(local_rank)))


def _is_power_of_two(value: int) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 1
        and (value & (value - 1)) == 0
    )


def _shards_as_matrix(shards: Sequence[np.ndarray]) -> np.ndarray:
    """Return a contiguous (total_ranks, local_dim) view if shards share a backing buffer, else
    stack.
    """
    total_ranks = len(shards)
    if total_ranks == 0:
        return np.empty((0, 0), dtype=np.complex128)
    s0 = shards[0]
    local_dim = s0.shape[0]
    base = s0.base
    if (
        isinstance(base, np.ndarray)
        and base.ndim == 2
        and base.shape == (total_ranks, local_dim)
        and base.flags.c_contiguous
        and base.dtype == s0.dtype
    ):
        row_stride = base.strides[0]
        base_ptr = base.ctypes.data
        if all(
            s.base is base and s.ctypes.data == base_ptr + r * row_stride
            for r, s in enumerate(shards)
        ):
            return base
    return np.ascontiguousarray(np.stack(shards, axis=0))


def _rank_group_table(rank_bits: int, rank_wires: tuple[int, ...]) -> np.ndarray:
    "Return cached (num_groups, group_size) rank index table for vectorized distributed slicing."
    key = (rank_bits, rank_wires)
    with _RANK_GROUP_CACHE_LOCK:
        cached = _RANK_GROUP_CACHE.get(key)
    if cached is not None:
        return cached

    k_r = len(rank_wires)
    rank_bit_positions = [rank_bits - 1 - p for p in rank_wires]
    free_rank_positions = [pos for pos in range(rank_bits) if pos not in rank_bit_positions]
    num_groups = 1 << len(free_rank_positions)
    group_size = 1 << k_r

    g_idx = np.arange(num_groups, dtype=np.intp)
    base_ranks = np.zeros(num_groups, dtype=np.intp)
    for bit_idx, pos in enumerate(free_rank_positions):
        base_ranks |= ((g_idx >> bit_idx) & 1) << pos

    sub_idx = np.arange(group_size, dtype=np.intp)
    sub_offsets = np.zeros(group_size, dtype=np.intp)
    for w_idx, pos in enumerate(rank_bit_positions):
        sub_offsets |= ((sub_idx >> (k_r - 1 - w_idx)) & 1) << pos

    table = base_ranks[:, None] | sub_offsets[None, :]
    with _RANK_GROUP_CACHE_LOCK:
        if len(_RANK_GROUP_CACHE) >= _MAX_CACHE_ENTRIES:
            _RANK_GROUP_CACHE.clear()
        _RANK_GROUP_CACHE[key] = table
    return table


def _rank_phase_factors(rank_pauli: str, rank_bits: int, rank_flip: int) -> np.ndarray:
    """Vectorized rank phase factors for all r in [0, 2**rank_bits), indexing ket rank r ^
    rank_flip.
    """
    total_ranks = 1 << rank_bits
    r_ket = np.arange(total_ranks, dtype=np.intp) ^ rank_flip
    has_y = "Y" in rank_pauli
    phases = np.ones(total_ranks, dtype=np.complex128 if has_y else np.float64)
    for q, p in enumerate(rank_pauli):
        if p == "Z":
            bit = (r_ket >> (rank_bits - 1 - q)) & 1
            phases *= np.where(bit, -1.0, 1.0)
        elif p == "Y":
            bit = (r_ket >> (rank_bits - 1 - q)) & 1
            phases *= np.where(bit, -1.0j, 1.0j)
    return phases


_LOCAL_PAULI_PLAN_CACHE_LOCK = threading.Lock()
_LOCAL_PAULI_PLAN_CACHE: dict[str, tuple[np.ndarray | None, np.ndarray | None]] = {}


def _local_pauli_plan(local_pauli: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return cached (src_index, phase) arrays for applying a local Pauli string."""
    with _LOCAL_PAULI_PLAN_CACHE_LOCK:
        cached = _LOCAL_PAULI_PLAN_CACHE.get(local_pauli)
    if cached is not None:
        return cached

    local_n = len(local_pauli)
    if local_n == 0 or all(p == "I" for p in local_pauli):
        plan: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
    else:
        dim = 1 << local_n
        flip = 0
        yz_mask = 0
        y_count = 0
        for q, p in enumerate(local_pauli):
            bit_mask = 1 << (local_n - 1 - q)
            if p in ("X", "Y"):
                flip |= bit_mask
            if p in ("Y", "Z"):
                yz_mask |= bit_mask
            if p == "Y":
                y_count += 1
        idx = np.arange(dim, dtype=np.intp)
        src = (idx ^ flip) if flip != 0 else None
        if yz_mask == 0 and y_count == 0:
            phase = None
        else:
            ref = src if src is not None else idx
            x = ref & yz_mask
            if local_n > 16:
                x ^= x >> 16
            if local_n > 8:
                x ^= x >> 8
            if local_n > 4:
                x ^= x >> 4
            if local_n > 2:
                x ^= x >> 2
            if local_n > 1:
                x ^= x >> 1
            parity = x & 1
            if y_count % 2 == 0:
                sign_factor = 1.0 if (y_count // 2) % 2 == 0 else -1.0
                phase = np.where(parity, -sign_factor, sign_factor).astype(np.float64, copy=False)
            else:
                y_factor = 1.0j if (y_count // 2) % 2 == 0 else -1.0j
                phase = np.where(parity, -y_factor, y_factor).astype(np.complex128, copy=False)
        plan = (src, phase)

    with _LOCAL_PAULI_PLAN_CACHE_LOCK:
        if len(_LOCAL_PAULI_PLAN_CACHE) >= _MAX_CACHE_ENTRIES:
            _LOCAL_PAULI_PLAN_CACHE.clear()
        _LOCAL_PAULI_PLAN_CACHE[local_pauli] = plan
    return plan


def _apply_local_pauli_matrix(shard_mat: np.ndarray, local_pauli: str) -> np.ndarray:
    """Apply local_pauli to every row of a (num_rows, local_dim) shard matrix."""
    src, phase = _local_pauli_plan(local_pauli)
    if src is None and phase is None:
        return shard_mat
    if src is None:
        return shard_mat * phase
    if phase is None:
        return shard_mat[:, src]
    return shard_mat[:, src] * phase


def _collapse_axis_permutation(axes: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Merge maximal contiguous runs of axes to minimize transpose rank."""
    if not axes:
        return (), ()
    runs: list[tuple[int, int]] = []
    start = int(axes[0])
    length = 1
    for raw_a in axes[1:]:
        a = int(raw_a)
        if a == start + length:
            length += 1
        else:
            runs.append((start, length))
            start = a
            length = 1
    runs.append((start, length))
    sorted_runs = sorted(runs)
    run_idx = {r: i for i, r in enumerate(sorted_runs)}
    orig_shape = tuple(1 << ln for _, ln in sorted_runs)
    perm = tuple(run_idx[r] for r in runs)
    return orig_shape, perm


def _kron_left_2x2(u: np.ndarray, m4: np.ndarray) -> np.ndarray:
    """Compute (u (x) I_2) @ m4 without constructing a 4x4 Kronecker product."""
    out = np.empty_like(m4)
    u00, u01 = u[0, 0], u[0, 1]
    u10, u11 = u[1, 0], u[1, 1]
    out[0:2] = u00 * m4[0:2] + u01 * m4[2:4]
    out[2:4] = u10 * m4[0:2] + u11 * m4[2:4]
    return out


def _kron_right_2x2(u: np.ndarray, m4: np.ndarray) -> np.ndarray:
    """Compute (I_2 (x) u) @ m4 without constructing a 4x4 Kronecker product."""
    out = np.empty_like(m4)
    u00, u01 = u[0, 0], u[0, 1]
    u10, u11 = u[1, 0], u[1, 1]
    out[0] = u00 * m4[0] + u01 * m4[1]
    out[1] = u10 * m4[0] + u11 * m4[1]
    out[2] = u00 * m4[2] + u01 * m4[3]
    out[3] = u10 * m4[2] + u11 * m4[3]
    return out


def _apply_right_kron_1q(
    m4: np.ndarray, u0: np.ndarray | None, u1: np.ndarray | None
) -> np.ndarray:
    """Compute m4 @ (u0 (x) u1) where u0 or u1 may be None (identity)."""
    res = m4
    if u0 is not None:
        tmp = np.empty_like(res)
        a00, a01 = u0[0, 0], u0[0, 1]
        a10, a11 = u0[1, 0], u0[1, 1]
        tmp[:, 0:2] = res[:, 0:2] * a00 + res[:, 2:4] * a10
        tmp[:, 2:4] = res[:, 0:2] * a01 + res[:, 2:4] * a11
        res = tmp
    if u1 is not None:
        tmp = np.empty_like(res)
        b00, b01 = u1[0, 0], u1[0, 1]
        b10, b11 = u1[1, 0], u1[1, 1]
        tmp[:, 0] = res[:, 0] * b00 + res[:, 1] * b10
        tmp[:, 1] = res[:, 0] * b01 + res[:, 1] * b11
        tmp[:, 2] = res[:, 2] * b00 + res[:, 3] * b10
        tmp[:, 3] = res[:, 2] * b01 + res[:, 3] * b11
        res = tmp
    return res


def _swap_2q_matrix(m4: np.ndarray) -> np.ndarray:
    """Permute a 4x4 2-qubit gate matrix when swapping its two wire indices."""
    idx = (0, 2, 1, 3)
    return np.ascontiguousarray(m4[np.ix_(idx, idx)])


def _fuse_gate_run(
    gates: list[tuple[np.ndarray, tuple[int, ...]]],
    dt: np.dtype,
) -> list[tuple[np.ndarray, tuple[int, ...]]]:
    """Fuse consecutive 1q/2q gates in a local run while respecting wire dependencies."""
    if len(gates) <= 1:
        return gates

    pending_1q: dict[int, np.ndarray] = {}
    last_2q: dict[int, int] = {}
    fused: list[list[object]] = []  # [matrix, wires]

    for mat, wires in gates:
        k = len(wires)
        if k == 1:
            w = wires[0]
            prev = pending_1q.get(w)
            pending_1q[w] = mat if prev is None else (mat @ prev)
        elif k == 2:
            w0, w1 = wires
            u0 = pending_1q.pop(w0, None)
            u1 = pending_1q.pop(w1, None)
            m_cur = _apply_right_kron_1q(mat, u0, u1) if (u0 is not None or u1 is not None) else mat

            idx0 = last_2q.get(w0)
            idx1 = last_2q.get(w1)
            if idx0 is not None and idx0 == idx1:
                prev_entry = fused[idx0]
                prev_mat = prev_entry[0]
                prev_wires = prev_entry[1]
                if prev_wires != wires:
                    m_cur = _swap_2q_matrix(m_cur)
                prev_entry[0] = m_cur @ prev_mat
            else:
                new_idx = len(fused)
                fused.append([m_cur, wires])
                last_2q[w0] = new_idx
                last_2q[w1] = new_idx
        else:
            for w in wires:
                u = pending_1q.pop(w, None)
                if u is not None:
                    lidx = last_2q.get(w)
                    if lidx is not None:
                        entry = fused[lidx]
                        ew0, _ = entry[1]
                        entry[0] = (
                            _kron_left_2x2(u, entry[0])
                            if w == ew0
                            else _kron_right_2x2(u, entry[0])
                        )
                    else:
                        fused.append([u, (w,)])
                last_2q.pop(w, None)
            fused.append([mat, wires])

    for w, u in pending_1q.items():
        lidx = last_2q.get(w)
        if lidx is not None:
            entry = fused[lidx]
            ew0, _ = entry[1]
            entry[0] = _kron_left_2x2(u, entry[0]) if w == ew0 else _kron_right_2x2(u, entry[0])
        else:
            fused.append([u, (w,)])

    out: list[tuple[np.ndarray, tuple[int, ...]]] = []
    for entry in fused:
        m = entry[0]
        if m.dtype != dt:
            m = m.astype(dt, copy=False)
        out.append((m, entry[1]))
    return out


def _apply_gate_to_matrix(
    shard_mat: np.ndarray,
    matrix: np.ndarray,
    phys_wires: tuple[int, ...],
    n_qubits: int,
    ops: _TensorOps,
) -> np.ndarray:
    """Apply a gate directly to a contiguous (total_ranks, local_dim) state matrix."""
    k = len(phys_wires)
    if k == 1:
        p = phys_wires[0]
        outer = 1 << p
        inner = 1 << (n_qubits - 1 - p)
        u00 = matrix[0, 0]
        u01 = matrix[0, 1]
        u10 = matrix[1, 0]
        u11 = matrix[1, 1]

        if u01 == 0 and u10 == 0:
            view = shard_mat.reshape(outer, 2, inner)
            if u00 != 1:
                view[:, 0, :] *= u00
            if u11 != 1:
                view[:, 1, :] *= u11
            return shard_mat

        if u00 == 0 and u11 == 0:
            view = shard_mat.reshape(outer, 2, inner)
            a0 = view[:, 0, :]
            a1 = view[:, 1, :]
            tmp = a0.copy()
            if u01 == 1:
                a0[:] = a1
            else:
                np.multiply(a1, u01, out=a0)
            if u10 == 1:
                a1[:] = tmp
            else:
                np.multiply(tmp, u10, out=a1)
            return shard_mat

        if inner == 1:
            out = shard_mat.reshape(outer, 2) @ matrix.T
            out.shape = shard_mat.shape
            return out

        view = shard_mat.reshape(outer, 2, inner)
        a0 = view[:, 0, :]
        a1 = view[:, 1, :]
        tmp = u00 * a0 + u01 * a1
        a1[:] = u10 * a0 + u11 * a1
        a0[:] = tmp
        return shard_mat

    if k == 2:
        p0, p1 = phys_wires
        u = matrix
        if p0 > p1:
            p0, p1 = p1, p0
            u = _swap_2q_matrix(u)
        outer = 1 << p0
        mid = 1 << (p1 - p0 - 1)
        inner = 1 << (n_qubits - 1 - p1)
        view = shard_mat.reshape(outer, 2, mid, 2, inner)
        s00 = view[:, 0, :, 0, :]
        s01 = view[:, 0, :, 1, :]
        s10 = view[:, 1, :, 0, :]
        s11 = view[:, 1, :, 1, :]

        # Diagonal 2q fast path (CZ, CP, RZZ, etc.)
        if (
            u[0, 1] == 0
            and u[0, 2] == 0
            and u[0, 3] == 0
            and u[1, 0] == 0
            and u[1, 2] == 0
            and u[1, 3] == 0
            and u[2, 0] == 0
            and u[2, 1] == 0
            and u[2, 3] == 0
            and u[3, 0] == 0
            and u[3, 1] == 0
            and u[3, 2] == 0
        ):
            if u[0, 0] != 1:
                s00 *= u[0, 0]
            if u[1, 1] != 1:
                s01 *= u[1, 1]
            if u[2, 2] != 1:
                s10 *= u[2, 2]
            if u[3, 3] != 1:
                s11 *= u[3, 3]
            return shard_mat

        # Controlled-1q fast path (control on p0, target on p1: CX, CRX, CRY, CRZ, CU)
        if (
            u[0, 0] == 1
            and u[1, 1] == 1
            and u[0, 1] == 0
            and u[0, 2] == 0
            and u[0, 3] == 0
            and u[1, 0] == 0
            and u[1, 2] == 0
            and u[1, 3] == 0
            and u[2, 0] == 0
            and u[2, 1] == 0
            and u[3, 0] == 0
            and u[3, 1] == 0
        ):
            v00, v01 = u[2, 2], u[2, 3]
            v10, v11 = u[3, 2], u[3, 3]
            if v00 == 0 and v11 == 0 and v01 == 1 and v10 == 1:
                tmp = s10.copy()
                s10[:] = s11
                s11[:] = tmp
                return shard_mat
            tmp = v00 * s10 + v01 * s11
            s11[:] = v10 * s10 + v11 * s11
            s10[:] = tmp
            return shard_mat

        # Controlled-1q fast path (control on p1, target on p0: reversed CX, etc.)
        if (
            u[0, 0] == 1
            and u[2, 2] == 1
            and u[0, 1] == 0
            and u[0, 2] == 0
            and u[0, 3] == 0
            and u[2, 0] == 0
            and u[2, 1] == 0
            and u[2, 3] == 0
            and u[1, 0] == 0
            and u[1, 2] == 0
            and u[3, 0] == 0
            and u[3, 2] == 0
        ):
            v00, v01 = u[1, 1], u[1, 3]
            v10, v11 = u[3, 1], u[3, 3]
            if v00 == 0 and v11 == 0 and v01 == 1 and v10 == 1:
                tmp = s01.copy()
                s01[:] = s11
                s11[:] = tmp
                return shard_mat
            tmp = v00 * s01 + v01 * s11
            s11[:] = v10 * s01 + v11 * s11
            s01[:] = tmp
            return shard_mat

        # SWAP fast path
        if (
            u[0, 0] == 1
            and u[3, 3] == 1
            and u[1, 2] == 1
            and u[2, 1] == 1
            and u[0, 1] == 0
            and u[0, 2] == 0
            and u[0, 3] == 0
            and u[1, 0] == 0
            and u[1, 1] == 0
            and u[1, 3] == 0
            and u[2, 0] == 0
            and u[2, 2] == 0
            and u[2, 3] == 0
            and u[3, 0] == 0
            and u[3, 1] == 0
            and u[3, 2] == 0
        ):
            tmp = s01.copy()
            s01[:] = s10
            s10[:] = tmp
            return shard_mat

        if mid == 1 and inner == 1:
            out = shard_mat.reshape(outer, 4) @ u.T
            out.shape = shard_mat.shape
            return out

        # Compute 4x4 contraction in-place using 3 quarter-size buffers, skipping zero entries.
        slices = (s00, s01, s10, s11)
        outs = []
        for row in range(3):
            acc = None
            for col in range(4):
                c_val = u[row, col]
                if c_val != 0:
                    term = slices[col] if c_val == 1 else (c_val * slices[col])
                    acc = (
                        term.copy()
                        if (acc is None and c_val == 1)
                        else (term if acc is None else (acc + term))
                    )
            outs.append(np.zeros_like(s00) if acc is None else acc)
        acc3 = None
        for col in range(4):
            c_val = u[3, col]
            if c_val != 0:
                term = slices[col] if c_val == 1 else (c_val * slices[col])
                acc3 = term if acc3 is None else (acc3 + term)
        if acc3 is None:
            s11.fill(0)
        else:
            s11[:] = acc3
        s00[:] = outs[0]
        s01[:] = outs[1]
        s10[:] = outs[2]
        return shard_mat

    out_flat = _apply_matrix(shard_mat.reshape(1, -1), matrix, phys_wires, n_qubits, ops)
    out_mat = np.ascontiguousarray(out_flat)
    out_mat.shape = shard_mat.shape
    return out_mat


def _pair_real_dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Row-wise Re(sum_j conj(u[i, j]) * v[i, j]) without complex temporaries."""
    return (u.real * v.real + u.imag * v.imag).sum(axis=1)


def _pair_imag_dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Row-wise Im(sum_j conj(u[i, j]) * v[i, j]) without complex temporaries."""
    return (u.real * v.imag - u.imag * v.real).sum(axis=1)


def _expectation_diag_local(
    probs: np.ndarray,
    rank_probs: np.ndarray,
    rank_phases: np.ndarray,
    local_pauli: str,
    local_qubits: int,
    rank_all_id: bool,
) -> float:
    """Compute <psi|P_rank (x) P_local|psi> for diagonal P_rank and P_local from cached probs."""
    z_wires = [q for q, ch in enumerate(local_pauli) if ch == "Z"]
    nz = len(z_wires)
    total_ranks = probs.shape[0]
    if nz == 0:
        return float(rank_probs.sum()) if rank_all_id else float(np.dot(rank_phases, rank_probs))
    if nz == 1:
        w = z_wires[0]
        if rank_all_id:
            v = probs.reshape(total_ranks * (1 << w), 2, 1 << (local_qubits - 1 - w))
            return float(v[:, 0, :].sum() - v[:, 1, :].sum())
        v = probs.reshape(total_ranks, 1 << w, 2, 1 << (local_qubits - 1 - w))
        local_exps = v[:, :, 0, :].sum(axis=(1, 2)) - v[:, :, 1, :].sum(axis=(1, 2))
        return float(np.dot(rank_phases, local_exps))
    if nz == 2:
        w0, w1 = z_wires[0], z_wires[1]
        v = probs.reshape(
            total_ranks, 1 << w0, 2, 1 << (w1 - w0 - 1), 2, 1 << (local_qubits - 1 - w1)
        )
        if rank_all_id:
            s = v.sum(axis=(0, 1, 3, 5))
            return float((s[0, 0] + s[1, 1]) - (s[0, 1] + s[1, 0]))
        s = v.sum(axis=(1, 3, 5))
        local_exps = (s[:, 0, 0] + s[:, 1, 1]) - (s[:, 0, 1] + s[:, 1, 0])
        return float(np.dot(rank_phases, local_exps))
    _, phase = _local_pauli_plan(local_pauli)
    local_exps = probs @ phase
    return float(local_exps.sum()) if rank_all_id else float(np.dot(rank_phases, local_exps))


def _expectation_nondiag_local(
    shard_mat: np.ndarray,
    rank_phases: np.ndarray,
    local_pauli: str,
    local_qubits: int,
    rank_all_id: bool,
) -> float:
    """Compute <psi|P_rank (x) P_local|psi> when rank_flip == 0 and local_pauli has X/Y."""
    non_i = [(q, ch) for q, ch in enumerate(local_pauli) if ch != "I"]
    total_ranks = shard_mat.shape[0]
    if len(non_i) == 1:
        w, ch = non_i[0]
        v = shard_mat.reshape(total_ranks, 1 << w, 2, 1 << (local_qubits - 1 - w))
        s0 = v[:, :, 0, :].reshape(total_ranks, -1)
        s1 = v[:, :, 1, :].reshape(total_ranks, -1)
        local_exps = 2.0 * (_pair_real_dot(s0, s1) if ch == "X" else _pair_imag_dot(s0, s1))
        return float(local_exps.sum()) if rank_all_id else float(np.dot(rank_phases, local_exps))
    if len(non_i) == 2:
        (w0, p0), (w1, p1) = non_i
        v = shard_mat.reshape(
            total_ranks, 1 << w0, 2, 1 << (w1 - w0 - 1), 2, 1 << (local_qubits - 1 - w1)
        )
        s00 = v[:, :, 0, :, 0, :].reshape(total_ranks, -1)
        s01 = v[:, :, 0, :, 1, :].reshape(total_ranks, -1)
        s10 = v[:, :, 1, :, 0, :].reshape(total_ranks, -1)
        s11 = v[:, :, 1, :, 1, :].reshape(total_ranks, -1)
        if p0 == "Z":
            if p1 == "X":
                local_exps = 2.0 * (_pair_real_dot(s00, s01) - _pair_real_dot(s10, s11))
            else:
                local_exps = 2.0 * (_pair_imag_dot(s00, s01) - _pair_imag_dot(s10, s11))
        elif p1 == "Z":
            if p0 == "X":
                local_exps = 2.0 * (_pair_real_dot(s00, s10) - _pair_real_dot(s01, s11))
            else:
                local_exps = 2.0 * (_pair_imag_dot(s00, s10) - _pair_imag_dot(s01, s11))
        elif p0 == "X" and p1 == "X":
            local_exps = 2.0 * (_pair_real_dot(s00, s11) + _pair_real_dot(s01, s10))
        elif p0 == "X" and p1 == "Y":
            local_exps = 2.0 * (_pair_imag_dot(s00, s11) - _pair_imag_dot(s01, s10))
        elif p0 == "Y" and p1 == "X":
            local_exps = 2.0 * (_pair_imag_dot(s00, s11) + _pair_imag_dot(s01, s10))
        else:  # Y, Y
            local_exps = 2.0 * (-_pair_real_dot(s00, s11) + _pair_real_dot(s01, s10))
        return float(local_exps.sum()) if rank_all_id else float(np.dot(rank_phases, local_exps))

    ket = _apply_local_pauli_matrix(shard_mat, local_pauli)
    local_exps = _pair_real_dot(shard_mat, ket)
    return float(local_exps.sum()) if rank_all_id else float(np.dot(rank_phases, local_exps))


def _expectation_cross_rank(
    shard_mat: np.ndarray,
    rank_phases: np.ndarray,
    rank_flip: int,
    local_pauli: str,
    local_qubits: int,
) -> float:
    """Compute <psi|P_rank (x) P_local|psi> when rank_flip != 0 using Hermitian rank pairs."""
    total_ranks = shard_mat.shape[0]
    r_all = np.arange(total_ranks, dtype=np.intp)
    r_lo = r_all[r_all < (r_all ^ rank_flip)]
    r_hi = r_lo ^ rank_flip
    bra = shard_mat[r_lo]
    ket = shard_mat[r_hi]
    num_pairs = r_lo.shape[0]

    non_i = [(q, ch) for q, ch in enumerate(local_pauli) if ch != "I"]
    if len(non_i) == 0:
        dots = np.einsum("ij,ij->i", bra.conj(), ket)
    elif len(non_i) == 1:
        w, ch = non_i[0]
        b = bra.reshape(num_pairs, 1 << w, 2, 1 << (local_qubits - 1 - w))
        k = ket.reshape(num_pairs, 1 << w, 2, 1 << (local_qubits - 1 - w))
        b0 = b[:, :, 0, :].reshape(num_pairs, -1)
        b1 = b[:, :, 1, :].reshape(num_pairs, -1)
        k0 = k[:, :, 0, :].reshape(num_pairs, -1)
        k1 = k[:, :, 1, :].reshape(num_pairs, -1)
        if ch == "Z":
            dots = np.einsum("ij,ij->i", b0.conj(), k0) - np.einsum("ij,ij->i", b1.conj(), k1)
        elif ch == "X":
            dots = np.einsum("ij,ij->i", b0.conj(), k1) + np.einsum("ij,ij->i", b1.conj(), k0)
        else:  # Y
            dots = -1j * np.einsum("ij,ij->i", b0.conj(), k1) + 1j * np.einsum(
                "ij,ij->i", b1.conj(), k0
            )
    else:
        p_ket = _apply_local_pauli_matrix(ket, local_pauli)
        dots = np.einsum("ij,ij->i", bra.conj(), p_ket)

    return 2.0 * float(np.real(np.dot(rank_phases[r_lo], dots)))


@dataclass(frozen=True)
class NodeTopologyConfig:
    """Hierarchical multi-node cluster topology and communication model."""

    n_nodes: int = 2
    ranks_per_node: int = 2
    bandwidth_intra_gbps: float = 200.0
    bandwidth_inter_gbps: float = 25.0
    enable_swap_coalescing: bool = True
    dtype: str = "complex128"
    max_qubits: int | None = None
    max_memory_mb: float | None = None

    def __post_init__(self) -> None:
        if not _is_power_of_two(self.n_nodes):
            raise ValidationError("n_nodes must be a positive power of 2.")
        if not _is_power_of_two(self.ranks_per_node):
            raise ValidationError("ranks_per_node must be a positive power of 2.")
        if (
            not isinstance(self.bandwidth_intra_gbps, (int, float))
            or isinstance(self.bandwidth_intra_gbps, bool)
            or not math.isfinite(self.bandwidth_intra_gbps)
            or self.bandwidth_intra_gbps <= 0
        ):
            raise ValidationError("bandwidth_intra_gbps must be a positive finite number.")
        if (
            not isinstance(self.bandwidth_inter_gbps, (int, float))
            or isinstance(self.bandwidth_inter_gbps, bool)
            or not math.isfinite(self.bandwidth_inter_gbps)
            or self.bandwidth_inter_gbps <= 0
        ):
            raise ValidationError("bandwidth_inter_gbps must be a positive finite number.")
        if not isinstance(self.enable_swap_coalescing, bool):
            raise ValidationError("enable_swap_coalescing must be a bool.")
        try:
            dt = np.dtype(self.dtype)
        except (TypeError, ValueError) as exc:
            raise ValidationError("dtype must be 'complex64' or 'complex128'.") from exc
        if dt not in (np.dtype("complex64"), np.dtype("complex128")):
            raise ValidationError("dtype must be 'complex64' or 'complex128'.")
        if self.max_qubits is not None and (
            not isinstance(self.max_qubits, int)
            or isinstance(self.max_qubits, bool)
            or self.max_qubits < 1
        ):
            raise ValidationError("max_qubits must be >= 1 or None.")

    @property
    def node_bits(self) -> int:
        return self.n_nodes.bit_length() - 1

    @property
    def local_rank_bits(self) -> int:
        return self.ranks_per_node.bit_length() - 1

    @property
    def total_rank_bits(self) -> int:
        return self.node_bits + self.local_rank_bits

    @property
    def total_ranks(self) -> int:
        return self.n_nodes * self.ranks_per_node


@dataclass(frozen=True)
class AllToAllExchangeStats:
    """Communication statistics across intra-node and inter-node fabrics."""

    intra_node_rounds: int
    inter_node_rounds: int
    intra_node_bytes: int
    inter_node_bytes: int
    estimated_comm_ms: float
    swap_coalesced_gates: int


@dataclass(frozen=True)
class MultiNodeSimReport:
    """Execution and memory report for MultiNodeStateSimulator."""

    n_qubits: int
    n_nodes: int
    ranks_per_node: int
    total_ranks: int
    exchange_stats: AllToAllExchangeStats
    memory_per_rank_bytes: int


def _estimate_comm_ms(
    intra_bytes: int,
    inter_bytes: int,
    topology: NodeTopologyConfig,
) -> float:
    intra_ms = (intra_bytes * 8.0) / (topology.bandwidth_intra_gbps * 1e6)
    inter_ms = (inter_bytes * 8.0) / (topology.bandwidth_inter_gbps * 1e6)
    return float(intra_ms + inter_ms)


def _permute_shards(
    shards: list[np.ndarray],
    cur_l2p: list[int],
    new_l2p: list[int],
    n_qubits: int,
    node_bits: int,
    local_rank_bits: int,
) -> tuple[int, int, int, int]:
    """Execute an All-to-All bit permutation across shards from cur_l2p to new_l2p.

    Returns (intra_rounds, inter_rounds, intra_bytes, inter_bytes).
    """
    if cur_l2p == new_l2p:
        return 0, 0, 0, 0

    rank_bits = node_bits + local_rank_bits
    total_ranks = 1 << rank_bits
    local_qubits = n_qubits - rank_bits
    local_dim = 1 << local_qubits
    bytes_per_shard = shards[0].nbytes

    cur_p2l = [0] * n_qubits
    for lq, pq in enumerate(cur_l2p):
        cur_p2l[pq] = lq
    new_p2l = [0] * n_qubits
    for lq, pq in enumerate(new_l2p):
        new_p2l[pq] = lq

    axes = [cur_l2p[new_p2l[new_p]] for new_p in range(n_qubits)]
    orig_shape, perm = _collapse_axis_permutation(axes)
    shard_mat = _shards_as_matrix(shards)
    if perm == tuple(range(len(perm))):
        permuted = shard_mat
    else:
        permuted = np.ascontiguousarray(np.transpose(shard_mat.reshape(orig_shape), perm))
        permuted.shape = (total_ranks, local_dim)
    for r in range(total_ranks):
        shards[r] = permuted[r]

    node_changed = sum(1 for p in range(node_bits) if cur_p2l[p] != new_p2l[p])
    local_rank_changed = sum(1 for p in range(node_bits, rank_bits) if cur_p2l[p] != new_p2l[p])

    intra_rounds = 0
    inter_rounds = 0
    intra_bytes = 0
    inter_bytes = 0

    if node_changed > 0:
        inter_rounds = 1
        n_nodes = 1 << node_bits
        inter_bytes = total_ranks * ((n_nodes - 1) * bytes_per_shard // n_nodes)
        if local_rank_changed > 0 and local_rank_bits > 0:
            ranks_per_node = 1 << local_rank_bits
            intra_bytes = total_ranks * (
                (ranks_per_node - 1) * bytes_per_shard // (n_nodes * ranks_per_node)
            )
    elif local_rank_changed > 0:
        intra_rounds = 1
        ranks_per_node = 1 << local_rank_bits
        intra_bytes = total_ranks * ((ranks_per_node - 1) * bytes_per_shard // ranks_per_node)

    return intra_rounds, inter_rounds, intra_bytes, inter_bytes


def _distributed_permute_rank(
    local_shard,
    cur_l2p: list[int],
    new_l2p: list[int],
    n_qubits: int,
    node_bits: int,
    local_rank_bits: int,
    group=None,
) -> tuple[object, int, int, int, int]:
    """Execute a real torch.distributed All-to-All bit permutation on a single rank's shard."""
    import torch
    import torch.distributed as dist

    if cur_l2p == new_l2p:
        return local_shard, 0, 0, 0, 0

    rank_bits = node_bits + local_rank_bits
    total_ranks = 1 << rank_bits
    local_qubits = n_qubits - rank_bits
    local_dim = 1 << local_qubits
    bytes_per_shard = int(local_shard.numel() * local_shard.element_size())

    cur_p2l = [0] * n_qubits
    for lq, pq in enumerate(cur_l2p):
        cur_p2l[pq] = lq
    new_p2l = [0] * n_qubits
    for lq, pq in enumerate(new_l2p):
        new_p2l[pq] = lq

    # Purely local permutation if all rank physical qubits are unchanged.
    if all(cur_p2l[p] == new_p2l[p] for p in range(rank_bits)):
        local_axes = [cur_l2p[new_p2l[rank_bits + lp]] - rank_bits for lp in range(local_qubits)]
        out = (
            local_shard.reshape((2,) * local_qubits)
            .permute(*local_axes)
            .contiguous()
            .reshape(local_dim)
        )
        return out, 0, 0, 0, 0

    # Global all-to-all swap requires local_qubits >= rank_bits (block_dim = local_dim //
    # total_ranks >= 1).
    if local_qubits >= rank_bits:
        # Which logical qubits are currently in rank-space vs need to be in rank-space:
        # Target rank-space logical qubits: new_p2l[0..rank_bits-1]
        # Current rank-space logical qubits: cur_p2l[0..rank_bits-1]
        # Each rank sends chunk d to destination rank d, where d encodes the bits of
        # target rank-space logical qubits that are currently in local-space (or already in
        # rank-space).
        # Specifically, arrange local tensor axes as (dest_rank_bits_in_local, remaining_local_bits)
        # when all target rank qubits are currently local; or in general via full-axis
        # decomposition:
        # Let target_rank_lqs = new_p2l[:rank_bits], target_local_lqs = new_p2l[rank_bits:].
        # Wait: if some target_rank_lqs are already in cur_rank_lqs, a direct all_to_all_single
        # over all total_ranks works cleanly when we pick `rank_bits` local qubits to swap out,
        # OR simply: permute local axes so the `rank_bits` local positions corresponding to
        # (new_rank_lqs that are local, padded with arbitrary other local lqs) are first,
        # wait - simpler and exact:
        # Any rank r holds local indices i in [0, local_dim).
        # Decompose n_qubits into:
        #   R_cur = cur_p2l[:rank_bits] (in rank r)
        #   L_cur = cur_p2l[rank_bits:] (in local i)
        # If R_new is disjoint from R_cur (standard SWAP-coalescing case), all R_new are in L_cur!
        # If R_new overlaps R_cur, we can still do pairwise/subgroup all_to_all over ONLY the
        # changed rank bits,
        # or if R_new subseteq L_cur, one global all_to_all_single does the exact transpose!
        r_new_set = set(new_p2l[:rank_bits])
        r_cur_set = set(cur_p2l[:rank_bits])
        if r_new_set.isdisjoint(r_cur_set):
            # All target rank qubits are currently local: place them in leading rank_bits axes of
            # local_shard.
            rem_local = [lq for lq in cur_p2l[rank_bits:] if lq not in r_new_set]
            # Order: (new_p2l[0..rank_bits-1], rem_local)
            send_lqs = list(new_p2l[:rank_bits]) + rem_local
            send_axes = [cur_l2p[lq] - rank_bits for lq in send_lqs]
            send_buf = (
                local_shard.reshape((2,) * local_qubits)
                .permute(*send_axes)
                .contiguous()
                .reshape(total_ranks, local_dim // total_ranks)
            )
            send_real = torch.view_as_real(send_buf).contiguous()
            recv_real = torch.empty_like(send_real)
            dist.all_to_all_single(recv_real, send_real, group=group)
            recv_buf = torch.view_as_complex(recv_real)
            # After all_to_all_single, leading axis (size total_ranks) holds cur_p2l[:rank_bits]!
            # Local axes are now (cur_p2l[:rank_bits], rem_local). Permute to new_p2l[rank_bits:]!
            after_lqs = list(cur_p2l[:rank_bits]) + rem_local
            after_pos = {lq: idx for idx, lq in enumerate(after_lqs)}
            recv_axes = [after_pos[lq] for lq in new_p2l[rank_bits:]]
            out = (
                recv_buf.reshape((2,) * local_qubits)
                .permute(*recv_axes)
                .contiguous()
                .reshape(local_dim)
            )
        else:
            # General overlap case: swap only the k_swap rank positions that changed!
            # All-gather is only needed if k_swap > local_qubits; otherwise subgroup all_to_all!
            # For exactness when overlap exists, do a 2-step or direct subgroup exchange:
            # Step 1: gather over the active subgroup of size 2^k_swap? Wait: if local_qubits >=
            # rank_bits,
            # we can always pick k_swap local qubits (the ones in r_new_set - r_cur_set, plus any
            # extra if needed)
            # and exchange within the 2^k_swap rank subgroup!
            needed_from_local = [lq for lq in new_p2l[:rank_bits] if lq not in r_cur_set]
            k_swap = len(needed_from_local)
            if k_swap == 0:
                # Only rank bits permuted among themselves + local bits permuted among themselves:
                # Use all_to_all_single by temporarily pairing with k_swap_r = len(changed_r_pos)
                # local bits.
                my_rank = dist.get_rank(group=group)
                # Exchange full shard with partner rank mapped by rank permutation:
                # Since ranks are power of 2, we can use all_to_all with 1 element? No,
                # all_to_all_single
                # over local_dim // total_ranks works if we gather or pairwise send/recv!
                # Compute target rank for current rank's data:
                target_rank = 0
                for new_p in range(rank_bits):
                    lq = new_p2l[new_p]
                    old_p = cur_l2p[lq]
                    if (my_rank >> (rank_bits - 1 - old_p)) & 1:
                        target_rank |= 1 << (rank_bits - 1 - new_p)
                src_rank = 0
                for old_p in range(rank_bits):
                    lq = cur_p2l[old_p]
                    new_p = new_l2p[lq]
                    if (my_rank >> (rank_bits - 1 - new_p)) & 1:
                        src_rank |= 1 << (rank_bits - 1 - old_p)
                if target_rank != my_rank:
                    send_real = torch.view_as_real(local_shard.contiguous())
                    recv_real = torch.empty_like(send_real)
                    target_peer = _global_peer(dist, group, target_rank)
                    src_peer = _global_peer(dist, group, src_rank)
                    reqs = dist.batch_isend_irecv(
                        [
                            dist.P2POp(dist.isend, send_real, target_peer, group=group),
                            dist.P2POp(dist.irecv, recv_real, src_peer, group=group),
                        ]
                    )
                    for req in reqs:
                        req.wait()
                    local_shard = torch.view_as_complex(recv_real)
                local_axes = [cur_l2p[lq] - rank_bits for lq in new_p2l[rank_bits:]]
                out = (
                    local_shard.reshape((2,) * local_qubits)
                    .permute(*local_axes)
                    .contiguous()
                    .reshape(local_dim)
                )
            else:
                # Standard all-to-all over full world_size by placing `needed_from_local` +
                # `(rank_bits - k_swap)` filler local bits
                # Actually, we can simply use all_gather ONLY if world_size is small, OR subgroup
                # all_to_all!
                # Subgroup all_to_all: ranks that share the unchanged rank bits form a subgroup of
                # size 2^k_swap.
                # Even simpler: world_size * (local_dim // total_ranks) is ALREADY small when
                # local_qubits >= rank_bits,
                # and if we do 2-phase (first permute rank bits if needed, or subgroup all_to_all):
                # Let's do exact subgroup all_to_all via world_size-wide all_to_all_single when
                # k_swap == rank_bits,
                # and for partial overlap (0 < k_swap < rank_bits), create/cache or use P2P
                # batch_isend_irecv!
                my_rank = dist.get_rank(group=group)
                sub_size = 1 << k_swap
                chunk_dim = local_dim // sub_size
                # Map changed rank positions:
                changed_pos = [p for p in range(rank_bits) if cur_p2l[p] not in r_new_set]
                rem_local = [lq for lq in cur_p2l[rank_bits:] if lq not in set(needed_from_local)]
                send_lqs = needed_from_local + rem_local
                send_axes = [cur_l2p[lq] - rank_bits for lq in send_lqs]
                send_buf = (
                    local_shard.reshape((2,) * local_qubits)
                    .permute(*send_axes)
                    .contiguous()
                    .reshape(sub_size, chunk_dim)
                )
                send_real = torch.view_as_real(send_buf).contiguous()
                recv_real = torch.empty_like(send_real)
                # Partner ranks in subgroup:
                base_r = my_rank
                for p in changed_pos:
                    base_r &= ~(1 << (rank_bits - 1 - p))
                ops_p2p = []
                for idx in range(sub_size):
                    partner = base_r
                    for bit_i, p in enumerate(changed_pos):
                        if (idx >> (k_swap - 1 - bit_i)) & 1:
                            partner |= 1 << (rank_bits - 1 - p)
                    if partner == my_rank:
                        recv_real[idx].copy_(send_real[idx])
                    else:
                        peer = _global_peer(dist, group, partner)
                        ops_p2p.append(dist.P2POp(dist.isend, send_real[idx], peer, group=group))
                        ops_p2p.append(dist.P2POp(dist.irecv, recv_real[idx], peer, group=group))
                if ops_p2p:
                    for req in dist.batch_isend_irecv(ops_p2p):
                        req.wait()
                recv_buf = torch.view_as_complex(recv_real)
                # Now rank bits at `changed_pos` hold `needed_from_local`, and local axes hold
                # `[cur_p2l[p] for p in changed_pos] + rem_local`.
                # If remaining rank bits need permutation among themselves, do a quick P2P rank
                # remap:
                after_rank_lqs = [
                    needed_from_local[changed_pos.index(p)] if p in changed_pos else cur_p2l[p]
                    for p in range(rank_bits)
                ]
                after_local_lqs = [cur_p2l[p] for p in changed_pos] + rem_local
                after_local_pos = {lq: idx for idx, lq in enumerate(after_local_lqs)}
                recv_axes = [after_local_pos[lq] for lq in new_p2l[rank_bits:]]
                out = (
                    recv_buf.reshape((2,) * local_qubits)
                    .permute(*recv_axes)
                    .contiguous()
                    .reshape(local_dim)
                )
                if after_rank_lqs != list(new_p2l[:rank_bits]):
                    after_r_pos = {lq: p for p, lq in enumerate(after_rank_lqs)}
                    target_rank = 0
                    src_rank = 0
                    for new_p in range(rank_bits):
                        lq = new_p2l[new_p]
                        old_p = after_r_pos[lq]
                        if (my_rank >> (rank_bits - 1 - old_p)) & 1:
                            target_rank |= 1 << (rank_bits - 1 - new_p)
                        if (my_rank >> (rank_bits - 1 - new_p)) & 1:
                            src_rank |= 1 << (rank_bits - 1 - old_p)
                    if target_rank != my_rank:
                        sr = torch.view_as_real(out.contiguous())
                        rr = torch.empty_like(sr)
                        target_peer = _global_peer(dist, group, target_rank)
                        src_peer = _global_peer(dist, group, src_rank)
                        for req in dist.batch_isend_irecv(
                            [
                                dist.P2POp(dist.isend, sr, target_peer, group=group),
                                dist.P2POp(dist.irecv, rr, src_peer, group=group),
                            ]
                        ):
                            req.wait()
                        out = torch.view_as_complex(rr)
    else:
        # Fallback for tiny circuits where local_qubits < rank_bits: gather shards across ranks.
        send_real = torch.view_as_real(local_shard.contiguous())
        gathered = [torch.empty_like(send_real) for _ in range(total_ranks)]
        dist.all_gather(gathered, send_real, group=group)
        my_rank = dist.get_rank(group=group)
        full_t = torch.view_as_complex(torch.stack(gathered, dim=0)).reshape((2,) * n_qubits)
        axes = [cur_l2p[new_p2l[new_p]] for new_p in range(n_qubits)]
        permuted = full_t.permute(*axes).contiguous().reshape(total_ranks, local_dim)
        out = permuted[my_rank].contiguous()

    node_changed = sum(1 for p in range(node_bits) if cur_p2l[p] != new_p2l[p])
    local_rank_changed = sum(1 for p in range(node_bits, rank_bits) if cur_p2l[p] != new_p2l[p])
    intra_rounds = 0
    inter_rounds = 0
    intra_bytes = 0
    inter_bytes = 0
    if node_changed > 0:
        inter_rounds = 1
        n_nodes = 1 << node_bits
        inter_bytes = total_ranks * ((n_nodes - 1) * bytes_per_shard // n_nodes)
        if local_rank_changed > 0 and local_rank_bits > 0:
            ranks_per_node = 1 << local_rank_bits
            intra_bytes = total_ranks * (
                (ranks_per_node - 1) * bytes_per_shard // (n_nodes * ranks_per_node)
            )
    elif local_rank_changed > 0:
        intra_rounds = 1
        ranks_per_node = 1 << local_rank_bits
        intra_bytes = total_ranks * ((ranks_per_node - 1) * bytes_per_shard // ranks_per_node)
    return out, intra_rounds, inter_rounds, intra_bytes, inter_bytes


def _distributed_spawn_worker(
    rank: int,
    world_size: int,
    port: int,
    backend_name: str,
    topology: NodeTopologyConfig,
    circuit: Circuit,
    observables,
    bindings,
    ret_dict,
) -> None:
    import os

    import torch
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if backend_name == "nccl" and torch.cuda.is_available():
        torch.cuda.set_device(rank % max(1, torch.cuda.device_count()))
    dist.init_process_group(backend_name, rank=rank, world_size=world_size)
    try:
        sim = MultiNodeStateSimulator(topology)
        if observables is not None:
            exp_vals = sim.expectation_distributed_rank(circuit, observables, bindings)
            if rank == 0:
                ret_dict["result"] = exp_vals
                ret_dict["report"] = sim.last_report
        else:
            shard, report, _ = sim.run_distributed_rank(circuit, bindings, restore_order=True)
            ret_dict[rank] = shard.detach().cpu().numpy()
            if rank == 0:
                ret_dict["report"] = report
    finally:
        dist.destroy_process_group()


class MultiNodeStateSimulator:
    """Multi-node hierarchical distributed statevector simulator with SWAP coalescing."""

    def __init__(self, topology: NodeTopologyConfig | None = None) -> None:
        if topology is not None and not isinstance(topology, NodeTopologyConfig):
            raise ValidationError("topology must be a NodeTopologyConfig instance.")
        self.topology = topology or NodeTopologyConfig()
        self.last_report: MultiNodeSimReport | None = None
        self._ops = _TensorOps()
        self._cache_lock = threading.Lock()
        self._fixed_gate_cache: dict[tuple[str, np.dtype], tuple[np.ndarray, np.ndarray]] = {}

    def _get_fixed_gate_and_inverse(
        self, op_name: str, op_matrix, dt: np.dtype
    ) -> tuple[np.ndarray, np.ndarray]:
        if op_matrix is None:
            key = (op_name, dt)
            with self._cache_lock:
                cached = self._fixed_gate_cache.get(key)
            if cached is not None:
                return cached
        mat = _gate_matrix(op_name, [], self._ops, op_matrix)
        if mat.dtype != dt:
            mat = mat.astype(dt, copy=False)
        if not mat.flags.c_contiguous:
            mat = np.ascontiguousarray(mat)
        inv = np.ascontiguousarray(mat.conj().swapaxes(-1, -2))
        if op_matrix is None:
            with self._cache_lock:
                if len(self._fixed_gate_cache) >= _MAX_CACHE_ENTRIES:
                    self._fixed_gate_cache.clear()
                self._fixed_gate_cache[(op_name, dt)] = (mat, inv)
        return mat, inv

    def _validate_circuit_width(self, num_qubits: int) -> tuple[int, int, int, int, int]:
        from ..compute.kernel import check_qubit_memory_budget

        itemsize = np.dtype(self.topology.dtype).itemsize
        check_qubit_memory_budget(
            num_qubits,
            exponent_scale=1,
            itemsize=itemsize,
            copies=2,
            max_memory_mb=self.topology.max_memory_mb,
            max_qubits=self.topology.max_qubits,
            label="MultiNodeStateSimulator statevector",
        )
        node_bits = self.topology.node_bits
        local_rank_bits = self.topology.local_rank_bits
        rank_bits = node_bits + local_rank_bits
        if rank_bits > num_qubits:
            raise ValidationError(
                f"Total rank bits ({rank_bits}) cannot exceed circuit num_qubits={num_qubits}."
            )
        total_ranks = 1 << rank_bits
        local_qubits = num_qubits - rank_bits
        return node_bits, local_rank_bits, rank_bits, total_ranks, local_qubits

    def _init_shards(self, total_ranks: int, local_dim: int) -> list[np.ndarray]:
        dt = np.dtype(self.topology.dtype)
        backing = np.zeros((total_ranks, local_dim), dtype=dt)
        backing[0, 0] = 1.0
        return [backing[r] for r in range(total_ranks)]

    def _apply_gate_on_shards(
        self,
        shards: list[np.ndarray],
        matrix: np.ndarray,
        phys_wires: tuple[int, ...],
        node_bits: int,
        local_rank_bits: int,
        local_qubits: int,
        ops: _TensorOps,
    ) -> tuple[int, int, int, int]:
        """Apply a gate on shards given physical qubit indices.

        Returns (intra_rounds, inter_rounds, intra_bytes, inter_bytes).
        """
        rank_bits = node_bits + local_rank_bits
        total_ranks = 1 << rank_bits
        n_qubits = rank_bits + local_qubits

        shard_mat = _shards_as_matrix(shards)
        out_mat = _apply_gate_to_matrix(shard_mat, matrix, phys_wires, n_qubits, ops)
        if out_mat is not shards[0].base:
            for r in range(total_ranks):
                shards[r] = out_mat[r]

        if all(p >= rank_bits for p in phys_wires):
            return 0, 0, 0, 0

        rank_wires = tuple(sorted(p for p in phys_wires if p < rank_bits))
        k_r = len(rank_wires)
        k_node = sum(1 for p in rank_wires if p < node_bits)
        k_local_rank = k_r - k_node
        group_size = 1 << k_r
        bytes_per_shard = shards[0].nbytes

        if k_node == 0:
            return 1, 0, total_ranks * (group_size - 1) * bytes_per_shard, 0

        inter_bytes = total_ranks * (group_size - (1 << k_local_rank)) * bytes_per_shard
        intra_bytes = (
            total_ranks * ((1 << k_local_rank) - 1) * bytes_per_shard if k_local_rank > 0 else 0
        )
        return (1 if k_local_rank > 0 else 0), 1, intra_bytes, inter_bytes

    def _plan_coalesced_mapping(
        self,
        cur_l2p: list[int],
        window_qubits: set[int],
        n_qubits: int,
        rank_bits: int,
    ) -> list[int]:
        """Build a new logical->physical map placing all window_qubits into local memory bits."""
        cur_p2l = [0] * n_qubits
        for lq, pq in enumerate(cur_l2p):
            cur_p2l[pq] = lq

        need_move_in = sorted(q for q in window_qubits if cur_l2p[q] < rank_bits)
        evict_candidates = [
            cur_p2l[p] for p in range(rank_bits, n_qubits) if cur_p2l[p] not in window_qubits
        ]

        new_l2p = list(cur_l2p)
        for q_in, q_out in zip(need_move_in, evict_candidates, strict=False):
            p_in = new_l2p[q_in]
            p_out = new_l2p[q_out]
            new_l2p[q_in] = p_out
            new_l2p[q_out] = p_in
        return new_l2p

    def _eval_op_matrix(self, op, resolved: Mapping[str, float], dt: np.dtype) -> np.ndarray:
        if not op.params:
            mat, _ = self._get_fixed_gate_and_inverse(op.name, op.matrix, dt)
            return mat
        mat = _gate_matrix(op.name, [p.evaluate(resolved) for p in op.params], self._ops, op.matrix)
        return mat.astype(dt, copy=False) if mat.dtype != dt else mat

    def run_shards(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None = None,
        *,
        restore_order: bool = True,
    ) -> tuple[list[np.ndarray], MultiNodeSimReport, list[int]]:
        """Simulate the circuit across multi-node hierarchical shards."""
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        node_bits, local_rank_bits, rank_bits, total_ranks, local_qubits = (
            self._validate_circuit_width(n)
        )
        local_dim = 1 << local_qubits

        resolved = _normalize_scalar_bindings(circuit, bindings)
        ops = self._ops
        shards = self._init_shards(total_ranks, local_dim)
        shard_mat = _shards_as_matrix(shards)
        dt = shard_mat.dtype
        bytes_per_shard = shards[0].nbytes

        ops_list = [op for op in circuit.operations if op.name != "barrier"]
        cur_l2p = list(range(n))

        intra_rounds = 0
        inter_rounds = 0
        intra_bytes = 0
        inter_bytes = 0
        coalesced_gates = 0

        def _flush_local_run(start_idx: int, end_idx: int) -> None:
            nonlocal shard_mat
            run_gates = [
                (
                    self._eval_op_matrix(ops_list[k], resolved, dt),
                    tuple(cur_l2p[q] for q in ops_list[k].qubits),
                )
                for k in range(start_idx, end_idx)
            ]
            for f_mat, f_wires in _fuse_gate_run(run_gates, dt):
                shard_mat = _apply_gate_to_matrix(shard_mat, f_mat, f_wires, n, ops)

        idx = 0
        num_ops = len(ops_list)
        while idx < num_ops:
            op = ops_list[idx]
            if all(cur_l2p[q] >= rank_bits for q in op.qubits):
                end_local = idx + 1
                while end_local < num_ops and all(
                    cur_l2p[q] >= rank_bits for q in ops_list[end_local].qubits
                ):
                    end_local += 1
                _flush_local_run(idx, end_local)
                idx = end_local
                continue

            if self.topology.enable_swap_coalescing and len(op.qubits) <= local_qubits:
                window_qubits: set[int] = set(op.qubits)
                end = idx + 1
                while end < num_ops:
                    next_op = ops_list[end]
                    candidate = window_qubits | set(next_op.qubits)
                    if len(candidate) <= local_qubits:
                        window_qubits = candidate
                        end += 1
                    else:
                        break

                remote_in_window = sum(
                    1
                    for k in range(idx, end)
                    if any(cur_l2p[q] < rank_bits for q in ops_list[k].qubits)
                )
                if remote_in_window >= 2:
                    new_l2p = self._plan_coalesced_mapping(cur_l2p, window_qubits, n, rank_bits)
                    if shards[0].base is not shard_mat:
                        for r in range(total_ranks):
                            shards[r] = shard_mat[r]
                    ir, nr, ib, nb = _permute_shards(
                        shards, cur_l2p, new_l2p, n, node_bits, local_rank_bits
                    )
                    shard_mat = _shards_as_matrix(shards)
                    intra_rounds += ir
                    inter_rounds += nr
                    intra_bytes += ib
                    inter_bytes += nb
                    cur_l2p = new_l2p
                    coalesced_gates += remote_in_window

                    _flush_local_run(idx, end)
                    idx = end
                    continue

            matrix = self._eval_op_matrix(op, resolved, dt)
            phys_wires = tuple(cur_l2p[q] for q in op.qubits)
            shard_mat = _apply_gate_to_matrix(shard_mat, matrix, phys_wires, n, ops)
            rank_wires = tuple(sorted(p for p in phys_wires if p < rank_bits))
            k_r = len(rank_wires)
            k_node = sum(1 for p in rank_wires if p < node_bits)
            k_local_rank = k_r - k_node
            group_size = 1 << k_r
            if k_node == 0:
                intra_rounds += 1
                intra_bytes += total_ranks * (group_size - 1) * bytes_per_shard
            else:
                inter_rounds += 1
                inter_bytes += total_ranks * (group_size - (1 << k_local_rank)) * bytes_per_shard
                if k_local_rank > 0:
                    intra_rounds += 1
                    intra_bytes += total_ranks * ((1 << k_local_rank) - 1) * bytes_per_shard
            idx += 1

        if shards[0].base is not shard_mat:
            for r in range(total_ranks):
                shards[r] = shard_mat[r]

        if restore_order and cur_l2p != list(range(n)):
            ir, nr, ib, nb = _permute_shards(
                shards, cur_l2p, list(range(n)), n, node_bits, local_rank_bits
            )
            shard_mat = _shards_as_matrix(shards)
            intra_rounds += ir
            inter_rounds += nr
            intra_bytes += ib
            inter_bytes += nb
            cur_l2p = list(range(n))

        gp = float(circuit.global_phase.evaluate(resolved))
        if gp != 0.0:
            phase = dt.type(np.exp(1j * gp))
            shard_mat *= phase

        stats = AllToAllExchangeStats(
            intra_node_rounds=intra_rounds,
            inter_node_rounds=inter_rounds,
            intra_node_bytes=intra_bytes,
            inter_node_bytes=inter_bytes,
            estimated_comm_ms=_estimate_comm_ms(intra_bytes, inter_bytes, self.topology),
            swap_coalesced_gates=coalesced_gates,
        )
        report = MultiNodeSimReport(
            n_qubits=n,
            n_nodes=self.topology.n_nodes,
            ranks_per_node=self.topology.ranks_per_node,
            total_ranks=total_ranks,
            exchange_stats=stats,
            memory_per_rank_bytes=shards[0].nbytes,
        )
        self.last_report = report
        return shards, report, cur_l2p

    def simulate(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None = None,
    ) -> MultiNodeSimReport:
        """Simulate the circuit and return MultiNodeSimReport."""
        _, report, _ = self.run_shards(circuit, bindings, restore_order=True)
        return report

    def statevector(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        """Simulate circuit across multi-node shards and reconstruct full statevector."""
        shards, _, _ = self.run_shards(circuit, bindings, restore_order=True)
        return _shards_as_matrix(shards).reshape(-1)

    def _expectation_from_shards(
        self,
        shards: Sequence[np.ndarray],
        observable,
        num_qubits: int,
        logical_to_phys: Sequence[int],
        *,
        _shard_mat: np.ndarray | None = None,
        _probs_cache: dict[str, np.ndarray] | None = None,
    ) -> tuple[float, int, int, int, int]:
        node_bits, local_rank_bits, rank_bits, total_ranks, local_qubits = (
            self._validate_circuit_width(num_qubits)
        )
        if isinstance(observable, str):
            observable = PauliString(observable)
        if not isinstance(
            observable, (PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)
        ):
            raise ValidationError(
                "observable must be a PauliString, SparsePauliString, Hamiltonian, or "
                "SparseHamiltonian."
            )

        shard_mat = _shard_mat if _shard_mat is not None else _shards_as_matrix(shards)
        probs_cache = _probs_cache if _probs_cache is not None else {}

        total = 0.0
        intra_rounds = 0
        inter_rounds = 0
        intra_bytes = 0
        inter_bytes = 0
        bytes_per_shard = shards[0].nbytes

        for term in _pauli_terms(observable):
            word = _dense_word(term)
            if len(word) != num_qubits:
                raise ValidationError(
                    f"Observable width {len(word)} does not match num_qubits {num_qubits}."
                )
            phys_chars = ["I"] * num_qubits
            for lq, ch in enumerate(word):
                phys_chars[logical_to_phys[lq]] = ch
            phys_word = "".join(phys_chars)

            rank_pauli = phys_word[:rank_bits]
            local_pauli = phys_word[rank_bits:]
            coeff = float(term.coefficient)

            rank_flip = 0
            has_node_flip = False
            for q, p in enumerate(rank_pauli):
                if p in ("X", "Y"):
                    rank_flip |= 1 << (rank_bits - 1 - q)
                    if q < node_bits:
                        has_node_flip = True

            rank_phases = _rank_phase_factors(rank_pauli, rank_bits, rank_flip)

            if rank_flip == 0:
                rank_all_id = "Z" not in rank_pauli
                if local_qubits == 0:
                    probs = probs_cache.get("probs")
                    if probs is None:
                        probs = (
                            shard_mat.real * shard_mat.real + shard_mat.imag * shard_mat.imag
                        ).astype(np.float64, copy=False)
                        probs_cache["probs"] = probs
                    local_exps = probs.reshape(total_ranks)
                    val = (
                        float(local_exps.sum())
                        if rank_all_id
                        else float(np.dot(rank_phases, local_exps))
                    )
                elif "X" not in local_pauli and "Y" not in local_pauli:
                    probs = probs_cache.get("probs")
                    if probs is None:
                        probs = (
                            shard_mat.real * shard_mat.real + shard_mat.imag * shard_mat.imag
                        ).astype(np.float64, copy=False)
                        probs_cache["probs"] = probs
                    rank_probs = probs_cache.get("rank_probs")
                    if rank_probs is None:
                        rank_probs = probs.sum(axis=1)
                        probs_cache["rank_probs"] = rank_probs
                    val = _expectation_diag_local(
                        probs, rank_probs, rank_phases, local_pauli, local_qubits, rank_all_id
                    )
                else:
                    val = _expectation_nondiag_local(
                        shard_mat, rank_phases, local_pauli, local_qubits, rank_all_id
                    )
                total += coeff * val
            else:
                if has_node_flip:
                    inter_rounds += 1
                    inter_bytes += total_ranks * bytes_per_shard
                else:
                    intra_rounds += 1
                    intra_bytes += total_ranks * bytes_per_shard
                total += coeff * _expectation_cross_rank(
                    shard_mat, rank_phases, rank_flip, local_pauli, local_qubits
                )

        return float(total), intra_rounds, inter_rounds, intra_bytes, inter_bytes

    def _merge_readout_stats(
        self,
        report: MultiNodeSimReport,
        extra_ir: int,
        extra_nr: int,
        extra_ib: int,
        extra_nb: int,
    ) -> None:
        es = report.exchange_stats
        intra_b = es.intra_node_bytes + extra_ib
        inter_b = es.inter_node_bytes + extra_nb
        new_stats = AllToAllExchangeStats(
            intra_node_rounds=es.intra_node_rounds + extra_ir,
            inter_node_rounds=es.inter_node_rounds + extra_nr,
            intra_node_bytes=intra_b,
            inter_node_bytes=inter_b,
            estimated_comm_ms=_estimate_comm_ms(intra_b, inter_b, self.topology),
            swap_coalesced_gates=es.swap_coalesced_gates,
        )
        self.last_report = MultiNodeSimReport(
            n_qubits=report.n_qubits,
            n_nodes=report.n_nodes,
            ranks_per_node=report.ranks_per_node,
            total_ranks=report.total_ranks,
            exchange_stats=new_stats,
            memory_per_rank_bytes=report.memory_per_rank_bytes,
        )

    def expectation(
        self,
        circuit: Circuit,
        observable,
        bindings: Mapping[str, object] | None = None,
    ) -> float:
        """Compute <psi|O|psi> across multi-node shards."""
        shards, report, cur_l2p = self.run_shards(circuit, bindings, restore_order=False)
        val, ir, nr, ib, nb = self._expectation_from_shards(
            shards, observable, circuit.num_qubits, cur_l2p
        )
        self._merge_readout_stats(report, ir, nr, ib, nb)
        return val

    def expectations(
        self,
        circuit: Circuit,
        observables: Sequence,
        bindings: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        """Compute expectations for multiple observables from one multi-node run."""
        shards, report, cur_l2p = self.run_shards(circuit, bindings, restore_order=False)
        shard_mat = _shards_as_matrix(shards)
        probs_cache: dict[str, np.ndarray] = {}
        results = np.empty(len(observables), dtype=np.float64)
        extra_ir = extra_nr = extra_ib = extra_nb = 0
        for j, ob in enumerate(observables):
            val, ir, nr, ib, nb = self._expectation_from_shards(
                shards,
                ob,
                circuit.num_qubits,
                cur_l2p,
                _shard_mat=shard_mat,
                _probs_cache=probs_cache,
            )
            results[j] = val
            extra_ir += ir
            extra_nr += nr
            extra_ib += ib
            extra_nb += nb
        self._merge_readout_stats(report, extra_ir, extra_nr, extra_ib, extra_nb)
        return results

    def _costate_shards(
        self,
        shards: Sequence[np.ndarray],
        observables: Sequence,
        cotangent_row: np.ndarray,
        num_qubits: int,
    ) -> list[np.ndarray]:
        _, _, rank_bits, total_ranks, local_qubits = self._validate_circuit_width(num_qubits)
        local_dim = 1 << local_qubits
        costate_mat = np.zeros((total_ranks, local_dim), dtype=shards[0].dtype)

        terms: dict[str, float] = {}
        for j, ob in enumerate(observables):
            w = float(cotangent_row[j])
            if w == 0.0:
                continue
            for term in _pauli_terms(ob):
                word = _dense_word(term)
                terms[word] = terms.get(word, 0.0) + w * float(term.coefficient)

        shard_mat = _shards_as_matrix(shards)
        rank_arange = np.arange(total_ranks, dtype=np.intp)
        for word, weight in terms.items():
            if weight == 0.0:
                continue
            rank_pauli = word[:rank_bits]
            local_pauli = word[rank_bits:]
            rank_flip = 0
            for q, p in enumerate(rank_pauli):
                if p in ("X", "Y"):
                    rank_flip |= 1 << (rank_bits - 1 - q)

            rank_phases = (_rank_phase_factors(rank_pauli, rank_bits, rank_flip) * weight)[:, None]
            src_mat = shard_mat if rank_flip == 0 else shard_mat[rank_arange ^ rank_flip]
            costate_mat += rank_phases * _apply_local_pauli_matrix(src_mat, local_pauli)

        return [costate_mat[r] for r in range(total_ranks)]

    def _distributed_matrix_cotangent(
        self,
        before_shards: Sequence[np.ndarray],
        costate_shards: Sequence[np.ndarray],
        op_qubits: tuple[int, ...],
        rank_bits: int,
        local_qubits: int,
        ops: _TensorOps,
    ) -> np.ndarray:
        """Compute local gate cotangent matrix across distributed shards."""
        n_qubits = rank_bits + local_qubits
        before_mat = _shards_as_matrix(before_shards)
        costate_mat = _shards_as_matrix(costate_shards)
        k = len(op_qubits)

        if k == 1:
            p = op_qubits[0]
            outer = 1 << p
            inner = 1 << (n_qubits - 1 - p)
            bv = before_mat.reshape(outer, 2, inner)
            cv = costate_mat.reshape(outer, 2, inner)
            b0, b1 = bv[:, 0, :], bv[:, 1, :]
            c0, c1 = cv[:, 0, :], cv[:, 1, :]
            return np.array(
                [
                    [np.vdot(c0, b0), np.vdot(c0, b1)],
                    [np.vdot(c1, b0), np.vdot(c1, b1)],
                ],
                dtype=before_mat.dtype,
            )

        if k == 2:
            p0, p1 = op_qubits
            swapped = p0 > p1
            if swapped:
                p0, p1 = p1, p0
            outer = 1 << p0
            mid = 1 << (p1 - p0 - 1)
            inner = 1 << (n_qubits - 1 - p1)
            bv = before_mat.reshape(outer, 2, mid, 2, inner)
            cv = costate_mat.reshape(outer, 2, mid, 2, inner)
            bs = (
                bv[:, 0, :, 0, :],
                bv[:, 0, :, 1, :],
                bv[:, 1, :, 0, :],
                bv[:, 1, :, 1, :],
            )
            cs = (
                cv[:, 0, :, 0, :],
                cv[:, 0, :, 1, :],
                cv[:, 1, :, 0, :],
                cv[:, 1, :, 1, :],
            )
            out = np.empty((4, 4), dtype=before_mat.dtype)
            for i in range(4):
                ci = cs[i]
                for j in range(4):
                    out[i, j] = np.vdot(ci, bs[j])
            return _swap_2q_matrix(out) if swapped else out

        grads = matrix_cotangent(
            before_mat.reshape(1, -1), costate_mat.reshape(1, -1), op_qubits, n_qubits, ops
        )
        return grads.sum(axis=0).conj()

    def adjoint_vjp_distributed(
        self,
        circuit: Circuit,
        observables,
        bindings: Mapping[str, object] | Sequence[Mapping[str, object]] | None,
        cotangents,
        *,
        parameters: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Compute distributed adjoint VJP matching openqml.autodiff.adjoint_vjp."""
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        node_bits, local_rank_bits, rank_bits, _, local_qubits = self._validate_circuit_width(n)

        symbols = circuit.parameters
        names = _names(parameters, symbols)
        obs = _observables(observables, n)
        columns, count = _binding_columns(bindings, symbols, None, label="DistributedAdjoint")
        values = _real_array(cotangents, (count, len(obs)), "Cotangents")

        positions = {name: i for i, name in enumerate(names)}
        derivatives = tuple(
            tuple(
                (
                    index,
                    tuple(
                        (positions[name], angle.derivative(name))
                        for name in sorted(angle.parameters & positions.keys())
                    ),
                )
                for index, angle in enumerate(op.params)
                if angle.parameters & positions.keys()
            )
            for op in circuit.operations
        )

        result = np.zeros((count, len(names)), dtype=np.float64)
        if not any(derivatives):
            return result

        ops = self._ops
        dt = np.dtype(self.topology.dtype)
        rev_ops_derivs = list(zip(reversed(circuit.operations), reversed(derivatives), strict=True))

        for b in range(count):
            if not np.any(values[b] != 0.0):
                continue
            row_bindings = {name: float(col[b]) for name, col in columns.items()}
            shards, _, _ = self.run_shards(circuit, row_bindings, restore_order=True)
            costate_shards = self._costate_shards(shards, obs, values[b], n)

            for op, angles in rev_ops_derivs:
                if op.name == "barrier":
                    continue
                if not op.params:
                    matrix, inverse = self._get_fixed_gate_and_inverse(op.name, op.matrix, dt)
                    params = ()
                else:
                    params = [float(p.evaluate(row_bindings)) for p in op.params]
                    matrix = _gate_matrix(op.name, params, ops, op.matrix).astype(dt, copy=False)
                    inverse = np.ascontiguousarray(matrix.conj().swapaxes(-1, -2))

                self._apply_gate_on_shards(
                    shards, inverse, op.qubits, node_bits, local_rank_bits, local_qubits, ops
                )
                if angles:
                    local_grad = self._distributed_matrix_cotangent(
                        shards, costate_shards, op.qubits, rank_bits, local_qubits, ops
                    )
                    for index, coefficients in angles:
                        deriv = _derivative_matrix(op.name, params, index, matrix)
                        local = 2.0 * float(np.real(np.einsum("ij,ij->", local_grad, deriv)))
                        for pos, coeff_expr in coefficients:
                            result[b, pos] += local * float(coeff_expr.evaluate(row_bindings))

                self._apply_gate_on_shards(
                    costate_shards,
                    inverse,
                    op.qubits,
                    node_bits,
                    local_rank_bits,
                    local_qubits,
                    ops,
                )

        if not np.isfinite(result).all():
            raise ValidationError("Distributed adjoint derivatives exceed finite real precision.")
        return result

    def compute_entanglement_entropy(
        self,
        circuit: Circuit,
        subsystem_qubits: Sequence[int],
        *,
        bindings: Mapping[str, object] | None = None,
    ) -> float:
        """Compute von Neumann entanglement entropy S(rho_A) = -Tr(rho_A ln rho_A)
        directly from distributed statevector shards without reconstructing the full 2^n
        statevector.
        """
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        if isinstance(subsystem_qubits, (str, bytes)):
            raise ValidationError("subsystem_qubits must be a sequence of qubit indices.")
        sub = tuple(subsystem_qubits)
        if any(not isinstance(q, int) or isinstance(q, bool) or q < 0 or q >= n for q in sub):
            raise ValidationError(f"All subsystem_qubits must be integers in [0, {n}).")
        if len(set(sub)) != len(sub):
            raise ValidationError("subsystem_qubits must not contain duplicates.")

        node_bits, local_rank_bits, rank_bits, total_ranks, local_qubits = (
            self._validate_circuit_width(n)
        )
        if len(sub) == 0 or len(sub) == n:
            self.run_shards(circuit, bindings, restore_order=False)
            return 0.0

        shards, _, cur_l2p = self.run_shards(circuit, bindings, restore_order=False)

        if len(sub) <= n // 2:
            target_logical = sub
        else:
            sub_set = set(sub)
            target_logical = tuple(q for q in range(n) if q not in sub_set)

        phys_s = sorted(cur_l2p[q] for q in target_logical)
        rank_s = tuple(p for p in phys_s if p < rank_bits)
        local_s = [p - rank_bits for p in phys_s if p >= rank_bits]
        local_env = [lp for lp in range(local_qubits) if lp not in local_s]

        dim_rank_s = 1 << len(rank_s)
        dim_local_s = 1 << len(local_s)
        dim_s = dim_rank_s * dim_local_s

        rho_s = np.zeros((dim_s, dim_s), dtype=np.complex128)
        local_perm = tuple(local_s) + tuple(local_env)
        shard_mat = _shards_as_matrix(shards)
        group_table = _rank_group_table(rank_bits, rank_s)
        dim_rank_env = group_table.shape[0]

        for r_env_idx in range(dim_rank_env):
            env_ranks = group_table[r_env_idx]
            if dim_rank_s == 1:
                shard = shard_mat[env_ranks[0]]
                if local_qubits > 0:
                    mat = np.transpose(shard.reshape((2,) * local_qubits), local_perm).reshape(
                        dim_local_s, -1
                    )
                else:
                    mat = shard.reshape(1, 1)
                mat_c = np.asarray(mat, dtype=np.complex128)
                rho_s += mat_c @ mat_c.conj().T
            else:
                sub_shards = shard_mat[env_ranks]
                if local_qubits > 0:
                    perm_axes = (0,) + tuple(1 + ax for ax in local_perm)
                    mat_group = np.transpose(
                        sub_shards.reshape((dim_rank_s,) + (2,) * local_qubits), perm_axes
                    ).reshape(dim_s, -1)
                else:
                    mat_group = sub_shards.reshape(dim_s, 1)
                mat_c = np.asarray(mat_group, dtype=np.complex128)
                rho_s += mat_c @ mat_c.conj().T

        evals = np.linalg.eigvalsh(rho_s)
        evals = evals[evals > 1e-15]
        if evals.size == 0:
            return 0.0
        entropy = -float(np.sum(evals * np.log(evals)))
        return float(max(0.0, entropy))

    def measure_shots_distributed(
        self,
        circuit: Circuit,
        *,
        shots: int = 1024,
        bindings: Mapping[str, object] | None = None,
        seed: int | None = None,
    ) -> dict[str, int]:
        "Sample computational-basis bitstrings via per-rank local CDFs and cross-rank reduction."
        _require_unitary_circuit(circuit)
        if not isinstance(shots, int) or isinstance(shots, bool) or shots < 1:
            raise ValidationError("shots must be a positive integer.")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise ValidationError("seed must be an integer or None.")

        shards, report, _ = self.run_shards(circuit, bindings, restore_order=True)
        n = circuit.num_qubits
        _, _, _, total_ranks, local_qubits = self._validate_circuit_width(n)
        local_dim = 1 << local_qubits

        shard_mat = _shards_as_matrix(shards)
        probs_mat = (shard_mat.real * shard_mat.real + shard_mat.imag * shard_mat.imag).astype(
            np.float64, copy=False
        )
        local_cdfs = np.cumsum(probs_mat, axis=1, dtype=np.float64)
        local_totals = (
            local_cdfs[:, -1] if local_dim > 0 else np.zeros((total_ranks,), dtype=np.float64)
        )

        rank_cum_totals = np.cumsum(local_totals, dtype=np.float64)
        rank_offsets = rank_cum_totals - local_totals
        total_prob = float(rank_cum_totals[-1])
        if not math.isfinite(total_prob) or total_prob <= 0.0:
            raise ValidationError("Statevector has zero or non-finite total probability.")

        rng = np.random.default_rng(seed)
        u_all = np.minimum(rng.random(shots) * total_prob, np.nextafter(total_prob, 0.0))
        target_ranks = np.minimum(
            np.searchsorted(rank_cum_totals, u_all, side="right"),
            total_ranks - 1,
        )

        sampled_parts: list[np.ndarray] = []
        for r in range(total_ranks):
            mask = target_ranks == r
            if not np.any(mask):
                continue
            cdf_r = local_cdfs[r]
            max_local = float(cdf_r[-1]) if cdf_r.size > 0 else 0.0
            u_local = np.minimum(u_all[mask] - rank_offsets[r], np.nextafter(max_local, 0.0))
            local_idx = np.minimum(
                np.searchsorted(cdf_r, u_local, side="right"),
                local_dim - 1,
            )
            sampled_parts.append((r << local_qubits) | local_idx)

        all_indices = np.concatenate(sampled_parts, axis=0)
        uniq, counts = np.unique(all_indices, return_counts=True)
        fmt = f"0{n}b"
        result = {format(int(idx), fmt): int(cnt) for idx, cnt in zip(uniq, counts, strict=True)}

        extra_ir = 1 if self.topology.ranks_per_node > 1 else 0
        extra_nr = 1 if self.topology.n_nodes > 1 else 0
        self._merge_readout_stats(report, extra_ir, extra_nr, total_ranks * 8, total_ranks * 8)
        return result

    def fidelity_distributed(
        self,
        circuit_a: Circuit,
        circuit_b: Circuit,
        *,
        bindings_a: Mapping[str, object] | None = None,
        bindings_b: Mapping[str, object] | None = None,
    ) -> float:
        """Compute state fidelity |<psi_a|psi_b>|^2 by local shard inner-product reduction."""
        _require_unitary_circuit(circuit_a)
        _require_unitary_circuit(circuit_b)
        if circuit_a.num_qubits != circuit_b.num_qubits:
            raise ValidationError(
                f"Circuit widths must match ({circuit_a.num_qubits} != {circuit_b.num_qubits})."
            )
        n = circuit_a.num_qubits
        _, _, _, total_ranks, _ = self._validate_circuit_width(n)

        shards_a, report_a, _ = self.run_shards(circuit_a, bindings_a, restore_order=True)
        shards_b, report_b, _ = self.run_shards(circuit_b, bindings_b, restore_order=True)

        mat_a = _shards_as_matrix(shards_a)
        mat_b = _shards_as_matrix(shards_b)
        overlap = complex(np.vdot(mat_a, mat_b))

        fidelity = float(
            min(1.0, max(0.0, overlap.real * overlap.real + overlap.imag * overlap.imag))
        )

        es_b = report_b.exchange_stats
        extra_ir = es_b.intra_node_rounds + (1 if self.topology.ranks_per_node > 1 else 0)
        extra_nr = es_b.inter_node_rounds + (1 if self.topology.n_nodes > 1 else 0)
        extra_ib = es_b.intra_node_bytes + (
            total_ranks * 16 if self.topology.ranks_per_node > 1 else 0
        )
        extra_nb = es_b.inter_node_bytes + (total_ranks * 16 if self.topology.n_nodes > 1 else 0)
        self._merge_readout_stats(report_a, extra_ir, extra_nr, extra_ib, extra_nb)
        return fidelity

    def evolve_trotter_distributed(
        self,
        terms,
        time: float,
        steps: int,
        *,
        initial_circuit: Circuit | None = None,
        order: int = 2,
    ) -> tuple[np.ndarray, MultiNodeSimReport]:
        """Evolve a distributed statevector under H = sum_k c_k P_k using 1st/2nd-order
        Trotter-Suzuki.
        """
        if (
            isinstance(time, bool)
            or not isinstance(time, (int, float))
            or not math.isfinite(float(time))
        ):
            raise ValidationError("time must be a finite real number.")
        total_time = float(time)
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValidationError("steps must be a positive integer.")
        if (
            isinstance(order, bool)
            or not isinstance(order, int)
            or order < 1
            or (order > 1 and order % 2 != 0)
        ):
            raise ValidationError("order must be 1 or a positive even integer (2, 4, 6, ...).")

        if initial_circuit is not None:
            _require_unitary_circuit(initial_circuit)
            n = initial_circuit.num_qubits
        else:
            n = None

        parsed_terms: list[tuple[float, str]] = []
        if isinstance(terms, (Hamiltonian, SparseHamiltonian)):
            raw_iter = [(float(t.coefficient), _dense_word(t)) for t in _pauli_terms(terms)]
        else:
            if isinstance(terms, (str, bytes, Mapping)):
                raise ValidationError(
                    "terms must be a sequence of (coeff, PauliString_or_label) pairs."
                )
            try:
                terms_iter = iter(terms)
            except TypeError as exc:
                raise ValidationError(
                    "terms must be a sequence of (coeff, PauliString_or_label) pairs."
                ) from exc
            raw_iter = []
            for item in terms_iter:
                if not isinstance(item, (tuple, list)) or len(item) != 2:
                    raise ValidationError("Each term must be a (coeff, PauliString_or_label) pair.")
                coeff_raw, pauli_raw = item
                if (
                    isinstance(coeff_raw, bool)
                    or not isinstance(coeff_raw, (int, float, np.integer, np.floating))
                    or not math.isfinite(float(coeff_raw))
                ):
                    raise ValidationError("Term coefficient must be a finite real number.")
                coeff_val = float(coeff_raw)
                if isinstance(pauli_raw, str):
                    word = pauli_raw
                    if not word or any(ch not in ("I", "X", "Y", "Z") for ch in word):
                        raise ValidationError(f"Invalid Pauli label {word!r}.")
                elif isinstance(pauli_raw, (PauliString, SparsePauliString)):
                    word = _dense_word(pauli_raw)
                    coeff_val *= float(pauli_raw.coefficient)
                else:
                    raise ValidationError(
                        "Term operator must be a Pauli label string, PauliString, or "
                        "SparsePauliString."
                    )
                raw_iter.append((coeff_val, word))

        if not raw_iter:
            raise ValidationError("terms must contain at least one Hamiltonian term.")

        for coeff_val, word in raw_iter:
            if n is None:
                n = len(word)
            elif len(word) != n:
                raise ValidationError(
                    f"Pauli term width {len(word)} does not match num_qubits {n}."
                )
            parsed_terms.append((coeff_val, word))

        assert n is not None
        node_bits, local_rank_bits, rank_bits, total_ranks, local_qubits = (
            self._validate_circuit_width(n)
        )
        local_dim = 1 << local_qubits

        if initial_circuit is not None:
            shards, init_report, _ = self.run_shards(initial_circuit, restore_order=True)
            es0 = init_report.exchange_stats
            intra_rounds = es0.intra_node_rounds
            inter_rounds = es0.inter_node_rounds
            intra_bytes = es0.intra_node_bytes
            inter_bytes = es0.inter_node_bytes
            coalesced_gates = es0.swap_coalesced_gates
        else:
            shards = self._init_shards(total_ranks, local_dim)
            intra_rounds = 0
            inter_rounds = 0
            intra_bytes = 0
            inter_bytes = 0
            coalesced_gates = 0

        bytes_per_shard = shards[0].nbytes

        shard_mat = _shards_as_matrix(shards)
        rank_arange = np.arange(total_ranks, dtype=np.intp)

        # Precompute rank masks, partner indices, and local Pauli structure once.
        compiled_terms: list[tuple] = []
        for coeff_val, word in parsed_terms:
            rank_pauli = word[:rank_bits]
            local_pauli = word[rank_bits:]
            rank_flip = 0
            has_node_flip = False
            for q, p in enumerate(rank_pauli):
                if p in ("X", "Y"):
                    rank_flip |= 1 << (rank_bits - 1 - q)
                    if q < node_bits:
                        has_node_flip = True
            phases = _rank_phase_factors(rank_pauli, rank_bits, rank_flip)
            non_i = tuple((q, ch) for q, ch in enumerate(local_pauli) if ch != "I")
            is_local_diag = all(ch == "Z" for _, ch in non_i)
            partner_idx = (rank_arange ^ rank_flip) if rank_flip != 0 else None
            src_idx, local_phase = (
                (None, None)
                if (rank_flip == 0 and (is_local_diag or len(non_i) <= 1) and len(non_i) <= 2)
                else _local_pauli_plan(local_pauli)
            )
            compiled_terms.append(
                (
                    coeff_val,
                    rank_flip,
                    has_node_flip,
                    phases,
                    partner_idx,
                    non_i,
                    is_local_diag,
                    src_idx,
                    local_phase,
                )
            )

        def _apply_pauli_exp(
            coeff_val: float,
            rank_flip: int,
            has_node_flip: bool,
            phases: np.ndarray,
            partner_idx: np.ndarray | None,
            non_i: tuple[tuple[int, str], ...],
            is_local_diag: bool,
            src_idx: np.ndarray | None,
            local_phase: np.ndarray | None,
            dt_step: float,
        ) -> None:
            nonlocal shard_mat, intra_rounds, inter_rounds, intra_bytes, inter_bytes
            theta = coeff_val * dt_step
            if theta == 0.0:
                return
            c = math.cos(theta)
            s = math.sin(theta)
            neg_is = -1j * s

            if rank_flip == 0:
                if is_local_diag and len(non_i) <= 2:
                    e_minus = c + neg_is
                    e_plus = c - neg_is
                    f_pos = np.where(phases > 0, e_minus, e_plus).astype(shard_mat.dtype)
                    if len(non_i) == 0:
                        shard_mat *= f_pos[:, None]
                        return
                    f_neg = np.where(phases > 0, e_plus, e_minus).astype(shard_mat.dtype)
                    if len(non_i) == 1:
                        w = non_i[0][0]
                        v = shard_mat.reshape(total_ranks, 1 << w, 2, 1 << (local_qubits - 1 - w))
                        v[:, :, 0, :] *= f_pos[:, None, None]
                        v[:, :, 1, :] *= f_neg[:, None, None]
                        return
                    w0, w1 = non_i[0][0], non_i[1][0]
                    v = shard_mat.reshape(
                        total_ranks, 1 << w0, 2, 1 << (w1 - w0 - 1), 2, 1 << (local_qubits - 1 - w1)
                    )
                    fp = f_pos[:, None, None, None]
                    fn = f_neg[:, None, None, None]
                    v[:, :, 0, :, 0, :] *= fp
                    v[:, :, 1, :, 1, :] *= fp
                    v[:, :, 0, :, 1, :] *= fn
                    v[:, :, 1, :, 0, :] *= fn
                    return

                if len(non_i) == 1:
                    w, ch = non_i[0]
                    v = shard_mat.reshape(total_ranks, 1 << w, 2, 1 << (local_qubits - 1 - w))
                    s0 = v[:, :, 0, :]
                    s1 = v[:, :, 1, :]
                    if ch == "X":
                        fac = (neg_is * phases)[:, None, None]
                        t0 = c * s0 + fac * s1
                        s1[:] = c * s1 + fac * s0
                        s0[:] = t0
                    else:  # Y: exp(-i theta p Y) = cos I - i sin p Y
                        fac = (s * phases)[:, None, None]
                        t0 = c * s0 - fac * s1
                        s1[:] = c * s1 + fac * s0
                        s0[:] = t0
                    return

                p_ket = (
                    shard_mat
                    if src_idx is None and local_phase is None
                    else (
                        shard_mat * local_phase
                        if src_idx is None
                        else (
                            shard_mat[:, src_idx]
                            if local_phase is None
                            else shard_mat[:, src_idx] * local_phase
                        )
                    )
                )
                shard_mat = c * shard_mat + (neg_is * phases)[:, None] * p_ket
                return

            if has_node_flip:
                inter_rounds += 1
                inter_bytes += total_ranks * bytes_per_shard
            else:
                intra_rounds += 1
                intra_bytes += total_ranks * bytes_per_shard

            p_src = shard_mat[partner_idx]
            if src_idx is None and local_phase is None:
                p_ket = p_src
            elif src_idx is None:
                p_ket = p_src * local_phase
            elif local_phase is None:
                p_ket = p_src[:, src_idx]
            else:
                p_ket = p_src[:, src_idx] * local_phase
            shard_mat = c * shard_mat + (neg_is * phases)[:, None] * p_ket

        dt = total_time / float(steps)

        def _apply_suzuki(step_dt: float, ord_k: int) -> None:
            if ord_k == 2:
                half = 0.5 * step_dt
                for term_info in compiled_terms:
                    _apply_pauli_exp(*term_info, half)
                for term_info in reversed(compiled_terms):
                    _apply_pauli_exp(*term_info, half)
                return
            u_k = 1.0 / (4.0 - 4.0 ** (1.0 / (ord_k - 1)))
            _apply_suzuki(u_k * step_dt, ord_k - 2)
            _apply_suzuki(u_k * step_dt, ord_k - 2)
            _apply_suzuki((1.0 - 4.0 * u_k) * step_dt, ord_k - 2)
            _apply_suzuki(u_k * step_dt, ord_k - 2)
            _apply_suzuki(u_k * step_dt, ord_k - 2)

        if order == 1:
            for _ in range(steps):
                for term_info in compiled_terms:
                    _apply_pauli_exp(*term_info, dt)
        else:
            for _ in range(steps):
                _apply_suzuki(dt, order)

        stats = AllToAllExchangeStats(
            intra_node_rounds=intra_rounds,
            inter_node_rounds=inter_rounds,
            intra_node_bytes=intra_bytes,
            inter_node_bytes=inter_bytes,
            estimated_comm_ms=_estimate_comm_ms(intra_bytes, inter_bytes, self.topology),
            swap_coalesced_gates=coalesced_gates,
        )
        report = MultiNodeSimReport(
            n_qubits=n,
            n_nodes=self.topology.n_nodes,
            ranks_per_node=self.topology.ranks_per_node,
            total_ranks=total_ranks,
            exchange_stats=stats,
            memory_per_rank_bytes=bytes_per_shard,
        )
        self.last_report = report
        return shard_mat.reshape(-1), report

    def run_distributed_rank(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None = None,
        *,
        rank: int | None = None,
        world_size: int | None = None,
        process_group=None,
        device=None,
        restore_order: bool = True,
    ):
        """Execute circuit on the calling torch.distributed rank without full-state gathering."""
        import torch
        import torch.distributed as dist

        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        node_bits, local_rank_bits, rank_bits, total_ranks, local_qubits = (
            self._validate_circuit_width(n)
        )
        local_dim = 1 << local_qubits

        if not dist.is_initialized():
            raise ValidationError(
                "torch.distributed process group must be initialized before calling "
                "run_distributed_rank()."
            )
        my_rank = dist.get_rank(group=process_group) if rank is None else int(rank)
        ws = dist.get_world_size(group=process_group) if world_size is None else int(world_size)
        if ws != total_ranks:
            raise ValidationError(
                f"Topology expects total_ranks={total_ranks}, but torch.distributed "
                f"world_size={ws}."
            )

        if device is None:
            if torch.cuda.is_available() and dist.get_backend(process_group) == "nccl":
                local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
                local_gpu = local_rank % max(1, torch.cuda.device_count())
                device = torch.device(f"cuda:{local_gpu}")
            else:
                device = torch.device("cpu")
        else:
            device = torch.device(device)

        torch_dt = torch.complex128 if self.topology.dtype == "complex128" else torch.complex64
        np_dt = np.dtype(self.topology.dtype)
        resolved = _normalize_scalar_bindings(circuit, bindings)

        local_shard = torch.zeros((local_dim,), dtype=torch_dt, device=device)
        if my_rank == 0:
            local_shard[0] = 1.0

        ops = _TensorOps("torch", local_shard.real)
        from .dense import _apply_matrix_portable

        cur_l2p = list(range(n))
        intra_rounds = 0
        inter_rounds = 0
        intra_bytes = 0
        inter_bytes = 0
        local_gates = 0
        remote_gates = 0
        coalesced_swaps = 0

        active_ops = [op for op in circuit.operations if op.name != "barrier"]
        idx = 0
        while idx < len(active_ops):
            op = active_ops[idx]
            phys_wires = tuple(cur_l2p[q] for q in op.qubits)
            if all(p >= rank_bits for p in phys_wires):
                local_wires = tuple(p - rank_bits for p in phys_wires)
                mat_np = self._eval_op_matrix(op, resolved, np_dt)
                mat_t = torch.as_tensor(
                    mat_np if mat_np.flags.writeable else np.array(mat_np, copy=True),
                    dtype=torch_dt,
                    device=device,
                )
                local_shard = _apply_matrix_portable(
                    local_shard, mat_t, local_wires, local_qubits, ops
                )
                local_gates += 1
                idx += 1
                continue

            if self.topology.enable_swap_coalescing and local_qubits >= 1:
                window_qubits: set[int] = set(op.qubits)
                look = idx + 1
                while look < len(active_ops):
                    cand = set(window_qubits) | set(active_ops[look].qubits)
                    if len(cand) <= local_qubits:
                        window_qubits = cand
                        look += 1
                    else:
                        break
                if len(window_qubits) <= local_qubits:
                    new_l2p = self._plan_coalesced_mapping(cur_l2p, window_qubits, n, rank_bits)
                    if new_l2p != cur_l2p:
                        local_shard, ir, er, ib, eb = _distributed_permute_rank(
                            local_shard,
                            cur_l2p,
                            new_l2p,
                            n,
                            node_bits,
                            local_rank_bits,
                            group=process_group,
                        )
                        intra_rounds += ir
                        inter_rounds += er
                        intra_bytes += ib
                        inter_bytes += eb
                        coalesced_swaps += 1
                        cur_l2p = new_l2p
                    while idx < look:
                        wop = active_ops[idx]
                        local_wires = tuple(cur_l2p[q] - rank_bits for q in wop.qubits)
                        mat_np = self._eval_op_matrix(wop, resolved, np_dt)
                        mat_t = torch.as_tensor(
                            mat_np if mat_np.flags.writeable else np.array(mat_np, copy=True),
                            dtype=torch_dt,
                            device=device,
                        )
                        local_shard = _apply_matrix_portable(
                            local_shard, mat_t, local_wires, local_qubits, ops
                        )
                        local_gates += 1
                        idx += 1
                    continue

            # Fallback single-gate permutation into local space if possible
            if len(op.qubits) <= local_qubits:
                new_l2p = self._plan_coalesced_mapping(cur_l2p, set(op.qubits), n, rank_bits)
                local_shard, ir, er, ib, eb = _distributed_permute_rank(
                    local_shard,
                    cur_l2p,
                    new_l2p,
                    n,
                    node_bits,
                    local_rank_bits,
                    group=process_group,
                )
                intra_rounds += ir
                inter_rounds += er
                intra_bytes += ib
                inter_bytes += eb
                cur_l2p = new_l2p
                local_wires = tuple(cur_l2p[q] - rank_bits for q in op.qubits)
                mat_np = self._eval_op_matrix(op, resolved, np_dt)
                mat_t = torch.as_tensor(
                    mat_np if mat_np.flags.writeable else np.array(mat_np, copy=True),
                    dtype=torch_dt,
                    device=device,
                )
                local_shard = _apply_matrix_portable(
                    local_shard, mat_t, local_wires, local_qubits, ops
                )
                remote_gates += 1
            else:
                raise ValidationError(
                    f"Gate '{op.name}' spans {len(op.qubits)} qubits, which exceeds "
                    f"local_qubits={local_qubits} per rank (n_qubits={n}, "
                    f"total_ranks={total_ranks})."
                )
            idx += 1

        if restore_order and cur_l2p != list(range(n)):
            identity_map = list(range(n))
            local_shard, ir, er, ib, eb = _distributed_permute_rank(
                local_shard,
                cur_l2p,
                identity_map,
                n,
                node_bits,
                local_rank_bits,
                group=process_group,
            )
            intra_rounds += ir
            inter_rounds += er
            intra_bytes += ib
            inter_bytes += eb
            cur_l2p = identity_map

        gp = float(circuit.global_phase.evaluate(resolved))
        if gp != 0.0:
            local_shard = local_shard * np.exp(1j * gp)

        stats = AllToAllExchangeStats(
            intra_node_rounds=intra_rounds,
            inter_node_rounds=inter_rounds,
            intra_node_bytes=intra_bytes,
            inter_node_bytes=inter_bytes,
            estimated_comm_ms=_estimate_comm_ms(intra_bytes, inter_bytes, self.topology),
            swap_coalesced_gates=coalesced_swaps,
        )
        report = MultiNodeSimReport(
            n_qubits=n,
            n_nodes=self.topology.n_nodes,
            ranks_per_node=self.topology.ranks_per_node,
            total_ranks=total_ranks,
            exchange_stats=stats,
            memory_per_rank_bytes=int(local_shard.numel() * local_shard.element_size()),
        )
        self.last_report = report
        return local_shard, report, cur_l2p

    def _validate_distributed_circuit_ops(self, circuit: Circuit) -> None:
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        _, _, _, total_ranks, local_qubits = self._validate_circuit_width(n)
        for op in circuit.operations:
            if op.name == "barrier":
                continue
            if len(op.qubits) > local_qubits:
                raise ValidationError(
                    f"Gate '{op.name}' spans {len(op.qubits)} qubits, which exceeds "
                    f"local_qubits={local_qubits} per rank (n_qubits={n}, "
                    f"total_ranks={total_ranks})."
                )

    def _normalize_distributed_observables(
        self,
        observables,
        num_qubits: int,
    ) -> tuple[bool, list[list[tuple[str, float]]]]:
        single_types = (str, PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)
        if isinstance(observables, single_types):
            is_single = True
            raw_list = [observables]
        elif isinstance(observables, Sequence) and not isinstance(observables, (bytes, bytearray)):
            is_single = False
            raw_list = list(observables)
        else:
            raise ValidationError(
                "observables must be a PauliString, SparsePauliString, Hamiltonian, "
                "SparseHamiltonian, Pauli word str, or a sequence thereof."
            )

        expanded: list[list[tuple[str, float]]] = []
        for obs in raw_list:
            if isinstance(obs, str):
                obs = PauliString(obs)
            if not isinstance(
                obs, (PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)
            ):
                raise ValidationError(
                    "Each observable must be a PauliString, SparsePauliString, Hamiltonian, "
                    "SparseHamiltonian, or Pauli word str."
                )
            terms: list[tuple[str, float]] = []
            for term in _pauli_terms(obs):
                word = _dense_word(term)
                if len(word) != num_qubits:
                    raise ValidationError(
                        f"Observable width {len(word)} does not match num_qubits {num_qubits}."
                    )
                coeff = float(np.real(getattr(term, "coefficient", getattr(term, "coeff", 1.0))))
                terms.append((word, coeff))
            expanded.append(terms)
        return is_single, expanded

    def expectation_distributed_rank(
        self,
        circuit: Circuit,
        observables,
        bindings: Mapping[str, object] | None = None,
        *,
        process_group=None,
        device=None,
    ) -> np.ndarray | float:
        """Compute exact Pauli expectations on the calling torch.distributed rank via all_reduce."""
        import torch
        import torch.distributed as dist

        n = circuit.num_qubits
        is_single, expanded_obs = self._normalize_distributed_observables(observables, n)

        local_shard, _, cur_l2p = self.run_distributed_rank(
            circuit, bindings, process_group=process_group, device=device, restore_order=False
        )
        if not expanded_obs:
            return np.empty(0, dtype=np.float64)

        rank_bits = self.topology.total_rank_bits
        local_qubits = n - rank_bits
        my_rank = dist.get_rank(group=process_group)

        cur_p2l = [0] * n
        for lq, pq in enumerate(cur_l2p):
            cur_p2l[pq] = lq

        unique_words: list[str] = []
        word_to_idx: dict[str, int] = {}
        for terms in expanded_obs:
            for word, _ in terms:
                if word not in word_to_idx:
                    word_to_idx[word] = len(unique_words)
                    unique_words.append(word)

        if unique_words:
            local_vals = []
            for word in unique_words:
                phys_word = [word[cur_p2l[p]] for p in range(n)]
                rank_pauli = "".join(phys_word[:rank_bits])
                local_pauli = "".join(phys_word[rank_bits:])

                rank_flip = 0
                for p_idx, ch in enumerate(rank_pauli):
                    if ch in ("X", "Y"):
                        rank_flip |= 1 << (rank_bits - 1 - p_idx)
                phase_r = 1.0 + 0.0j
                for p_idx, ch in enumerate(rank_pauli):
                    bit = (my_rank >> (rank_bits - 1 - p_idx)) & 1
                    if ch == "Z" and bit == 1:
                        phase_r = -phase_r
                    elif ch == "Y":
                        phase_r *= 1j if bit == 1 else -1j

                if rank_flip == 0:
                    partner_shard = local_shard
                else:
                    partner = my_rank ^ rank_flip
                    send_real = torch.view_as_real(local_shard.contiguous())
                    recv_real = torch.empty_like(send_real)
                    peer = _global_peer(dist, process_group, partner)
                    for req in dist.batch_isend_irecv(
                        [
                            dist.P2POp(dist.isend, send_real, peer, group=process_group),
                            dist.P2POp(dist.irecv, recv_real, peer, group=process_group),
                        ]
                    ):
                        req.wait()
                    partner_shard = torch.view_as_complex(recv_real)

                non_i_local = [(lp_idx, ch) for lp_idx, ch in enumerate(local_pauli) if ch != "I"]
                if not non_i_local:
                    dot_val = torch.sum(torch.conj(local_shard) * partner_shard) * phase_r
                elif len(non_i_local) == 1:
                    w, ch = non_i_local[0]
                    b = local_shard.reshape(1 << w, 2, 1 << (local_qubits - 1 - w))
                    k = partner_shard.reshape(1 << w, 2, 1 << (local_qubits - 1 - w))
                    b0, b1 = b[:, 0, :], b[:, 1, :]
                    k0, k1 = k[:, 0, :], k[:, 1, :]
                    if ch == "Z":
                        raw = torch.sum(torch.conj(b0) * k0) - torch.sum(torch.conj(b1) * k1)
                    elif ch == "X":
                        raw = torch.sum(torch.conj(b0) * k1) + torch.sum(torch.conj(b1) * k0)
                    else:
                        raw = -1j * torch.sum(torch.conj(b0) * k1) + 1j * torch.sum(
                            torch.conj(b1) * k0
                        )
                    dot_val = raw * phase_r
                else:
                    local_flip = 0
                    for lp_idx, ch in non_i_local:
                        if ch in ("X", "Y"):
                            local_flip |= 1 << (local_qubits - 1 - lp_idx)
                    idx_vec = torch.arange(1 << local_qubits, device=local_shard.device)
                    ket = partner_shard if local_flip == 0 else partner_shard[idx_vec ^ local_flip]
                    if any(ch in ("Y", "Z") for _, ch in non_i_local):
                        local_phase = torch.ones_like(ket)
                        for lp_idx, ch in non_i_local:
                            bit = (idx_vec >> (local_qubits - 1 - lp_idx)) & 1
                            if ch == "Z":
                                local_phase = torch.where(bit == 1, -local_phase, local_phase)
                            elif ch == "Y":
                                local_phase = torch.where(
                                    bit == 1, 1j * local_phase, -1j * local_phase
                                )
                        ket = ket * local_phase
                    dot_val = torch.sum(torch.conj(local_shard) * ket) * phase_r
                local_vals.append(torch.real(dot_val))

            stacked = torch.stack(local_vals).to(dtype=torch.float64)
            dist.all_reduce(stacked, op=dist.ReduceOp.SUM, group=process_group)
            word_vals = stacked.detach().cpu().numpy()
        else:
            word_vals = np.empty(0, dtype=np.float64)

        out = np.empty(len(expanded_obs), dtype=np.float64)
        for obs_idx, terms in enumerate(expanded_obs):
            out[obs_idx] = sum(coeff * float(word_vals[word_to_idx[word]]) for word, coeff in terms)
        return float(out[0]) if is_single else out

    def run_distributed(
        self,
        circuit: Circuit,
        observables=None,
        bindings: Mapping[str, object] | None = None,
        *,
        backend: str | None = None,
    ):
        """Execute circuit across real multi-GPU / multi-process ranks via torch.distributed.

        If a torch.distributed process group is already initialized, runs on the calling rank.
        Otherwise spawns `topology.total_ranks` worker processes (using `nccl` when enough
        CUDA devices are available or `gloo` on CPU) so each rank holds only 1/P of the state.
        """
        import socket

        import torch
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if dist.is_initialized():
            if observables is not None:
                val = self.expectation_distributed_rank(circuit, observables, bindings)
                return val, self.last_report
            shard, report, _ = self.run_distributed_rank(circuit, bindings, restore_order=True)
            return shard, report

        self._validate_distributed_circuit_ops(circuit)
        if observables is not None:
            self._normalize_distributed_observables(observables, circuit.num_qubits)

        world_size = self.topology.total_ranks
        if backend is None:
            backend_name = (
                "nccl"
                if torch.cuda.is_available() and torch.cuda.device_count() >= world_size
                else "gloo"
            )
        else:
            backend_name = str(backend)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])

        mgr = mp.Manager()
        ret_dict = mgr.dict()
        ctx_name = "fork" if hasattr(os, "fork") and backend_name == "gloo" else "spawn"
        ctx = mp.get_context(ctx_name)
        procs = [
            ctx.Process(
                target=_distributed_spawn_worker,
                args=(
                    r,
                    world_size,
                    port,
                    backend_name,
                    self.topology,
                    circuit,
                    observables,
                    bindings,
                    ret_dict,
                ),
            )
            for r in range(world_size)
        ]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"Distributed worker exited with code {proc.exitcode}.")

        report = ret_dict["report"]
        self.last_report = report
        if observables is not None:
            return ret_dict["result"], report
        shards = [ret_dict[r] for r in range(world_size)]
        return shards, report
