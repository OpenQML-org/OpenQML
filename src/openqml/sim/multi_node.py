"""Multi-node hierarchical distributed statevector simulator with SWAP coalescing."""

from __future__ import annotations

import hashlib
import math
import os
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import accumulate

import numpy as np

from ..autodiff._common import _binding_columns, _names, _observables, _real_array
from ..autodiff.adjoint import _derivative_matrix
from ..compute.kernel import get_compute_kernel, resolve_memory_budget_bytes
from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _dense_word,
    _pauli_terms,
)
from ..runtime.environment import _distributed_rank_device, _torch_free_device_memory
from ._device_ops import matrix_cotangent
from .dense import _apply_matrix, _gate_matrix, _numpy_parity, _TensorOps
from .distributed_state import _require_unitary_circuit
from .subspace_sim import _normalize_scalar_bindings


def _global_peer(dist, group, local_rank: int) -> int:
    if group is None:
        return int(local_rank)
    return int(dist.get_global_rank(group, int(local_rank)))


def _positive_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _is_power_of_two(value: int) -> bool:
    return _positive_int(value) and (value & (value - 1)) == 0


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
    return get_compute_kernel()._host_table(
        "distributed-rank-groups",
        (rank_bits, rank_wires),
        lambda: _build_rank_group_table(rank_bits, rank_wires),
    )


def _build_rank_group_table(rank_bits: int, rank_wires: tuple[int, ...]) -> np.ndarray:
    # The table retains one index per virtual binary rank. Bound the table
    # and construction vectors before any exponential allocation.
    budget = resolve_memory_budget_bytes()
    if rank_bits >= (budget // (5 * np.dtype(np.intp).itemsize)).bit_length():
        raise ResourceError("Rank-group index workspace exceeds the memory budget.")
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
    table.flags.writeable = False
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


def _local_pauli_plan(local_pauli: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return cached (src_index, phase) arrays for applying a local Pauli string."""
    return get_compute_kernel()._host_table(
        "distributed-local-pauli", local_pauli, lambda: _build_local_pauli_plan(local_pauli)
    )


def _build_local_pauli_plan(local_pauli: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    local_n = len(local_pauli)
    if local_n == 0 or all(p == "I" for p in local_pauli):
        plan: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
    else:
        budget = resolve_memory_budget_bytes()
        # Index, paired index, parity and complex phase temporaries.
        if local_n >= (budget // 64).bit_length():
            raise ResourceError("Local Pauli index workspace exceeds the memory budget.")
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
            parity = _numpy_parity(ref, yz_mask)
            if y_count % 2 == 0:
                sign_factor = 1.0 if (y_count // 2) % 2 == 0 else -1.0
                phase = np.where(parity, -sign_factor, sign_factor).astype(np.float64, copy=False)
            else:
                y_factor = 1.0j if (y_count // 2) % 2 == 0 else -1.0j
                phase = np.where(parity, -y_factor, y_factor).astype(np.complex128, copy=False)
        plan = (src, phase)

    for array in plan:
        if array is not None:
            array.flags.writeable = False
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
    """Physical node membership independent of binary rank sharding.

    Without membership or explicit counts, use one node and one rank.
    Bandwidth estimates require caller-calibrated rates. max_memory_mb caps
    the modeled workspace in the current process: total state for in-process
    execution, local shard workspace for distributed ranks. Unequal rank_tiles
    specify contiguous tile counts in group-rank order with a power-of-two sum.
    overlap_communication posts one next XOR exchange before local contraction.
    """

    n_nodes: int | None = None
    ranks_per_node: int | None = None
    bandwidth_intra_gbps: float | None = None
    bandwidth_inter_gbps: float | None = None
    enable_swap_coalescing: bool = True
    dtype: str = "complex128"
    max_qubits: int | None = None
    max_memory_mb: float | None = None
    rank_nodes: tuple[int, ...] | None = None
    rank_tiles: tuple[int, ...] | None = None
    overlap_communication: bool = False

    def __post_init__(self) -> None:
        if self.rank_nodes is None:
            n_nodes = 1 if self.n_nodes is None else self.n_nodes
            ranks_per_node = 1 if self.ranks_per_node is None else self.ranks_per_node
            if not _positive_int(n_nodes):
                raise ValidationError("n_nodes must be a positive integer.")
            if not _positive_int(ranks_per_node):
                raise ValidationError("ranks_per_node must be a positive integer.")
        else:
            if not isinstance(self.rank_nodes, (tuple, list)):
                raise ValidationError("rank_nodes must be a sequence of integer node identifiers.")
            nodes = tuple(self.rank_nodes)
            if not nodes:
                raise ValidationError("rank_nodes must describe at least one rank.")
            labels: dict[int, int] = {}
            counts: dict[int, int] = {}
            members = []
            for node in nodes:
                if not isinstance(node, int) or isinstance(node, bool) or node < 0:
                    raise ValidationError("rank_nodes identifiers must be nonnegative integers.")
                canonical = labels.setdefault(node, len(labels))
                members.append(canonical)
                counts[canonical] = counts.get(canonical, 0) + 1
            n_nodes = len(counts)
            ranks_per_node = next(iter(counts.values())) if len(set(counts.values())) == 1 else None
            if self.n_nodes is not None and (
                not isinstance(self.n_nodes, int)
                or isinstance(self.n_nodes, bool)
                or self.n_nodes != n_nodes
            ):
                raise ValidationError("n_nodes does not match rank_nodes.")
            if self.ranks_per_node is not None and (
                not isinstance(self.ranks_per_node, int)
                or isinstance(self.ranks_per_node, bool)
                or self.ranks_per_node != ranks_per_node
            ):
                raise ValidationError("ranks_per_node does not match rank_nodes.")
            object.__setattr__(self, "rank_nodes", tuple(members))
        object.__setattr__(self, "n_nodes", n_nodes)
        object.__setattr__(self, "ranks_per_node", ranks_per_node)
        # The state is partitioned into binary logical tiles, not binary physical
        # ranks. Keep the original one-tile fast path for uniform binary layouts.
        tiles = self.rank_tiles
        size = self.total_ranks
        if tiles is None and not _is_power_of_two(size):
            count = 1 << (size - 1).bit_length()
            base, remainder = divmod(count, size)
            tiles = tuple(base + int(r < remainder) for r in range(size))
        elif tiles is not None:
            if not isinstance(tiles, (tuple, list)) or len(tiles) != size:
                raise ValidationError("rank_tiles must contain one tile count per rank.")
            tiles = tuple(tiles)
            if not all(_positive_int(t) for t in tiles) or not _is_power_of_two(sum(tiles)):
                raise ValidationError(
                    "rank_tiles must be positive integers with a power-of-two sum."
                )
            # Equal allocations are equivalent to one tile per rank; retaining
            # extra tile axes would unnecessarily restrict circuit widths.
            if len(set(tiles)) == 1:
                tiles = None
        object.__setattr__(self, "rank_tiles", tiles)
        for name in ("bandwidth_intra_gbps", "bandwidth_inter_gbps"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValidationError(f"{name} must be a positive finite number or None.")
        if not isinstance(self.enable_swap_coalescing, bool):
            raise ValidationError("enable_swap_coalescing must be a bool.")
        if not isinstance(self.overlap_communication, bool):
            raise ValidationError("overlap_communication must be a bool.")
        try:
            dt = np.dtype(self.dtype)
        except (TypeError, ValueError) as exc:
            raise ValidationError("dtype must be 'complex64' or 'complex128'.") from exc
        if dt not in (np.dtype("complex64"), np.dtype("complex128")):
            raise ValidationError("dtype must be 'complex64' or 'complex128'.")
        object.__setattr__(self, "dtype", dt.name)
        if self.max_memory_mb is not None and (
            not isinstance(self.max_memory_mb, (int, float))
            or isinstance(self.max_memory_mb, bool)
            or not math.isfinite(self.max_memory_mb)
            or self.max_memory_mb <= 0
        ):
            raise ValidationError("max_memory_mb must be a positive finite number or None.")
        if self.max_qubits is not None and (
            not isinstance(self.max_qubits, int)
            or isinstance(self.max_qubits, bool)
            or self.max_qubits < 1
        ):
            raise ValidationError("max_qubits must be >= 1 or None.")

    @classmethod
    def from_process_group(
        cls, *, process_group=None, ranks_per_node=None, rank_nodes=None, **options
    ):
        """Build topology from an initialized torch.distributed process group.

        Supply rank_nodes in group-rank order for uneven or noncontiguous nodes.
        Without it, use uniform node-contiguous ranks_per_node (LOCAL_WORLD_SIZE
        for the default group). Nonbinary groups receive balanced logical tiles;
        pass rank_tiles for an explicit capacity-weighted allocation.
        This method does not discover host membership or perform collectives.
        """
        import torch.distributed as dist

        if not dist.is_initialized():
            raise ValidationError("Initialize torch.distributed before discovering topology.")
        world_size = dist.get_world_size(group=process_group)
        if rank_nodes is not None:
            topology = cls(rank_nodes=rank_nodes, ranks_per_node=ranks_per_node, **options)
            if topology.total_ranks != world_size:
                raise ValidationError("rank_nodes must describe every process-group rank.")
            return topology
        if ranks_per_node is None and process_group is None:
            value = os.environ.get("LOCAL_WORLD_SIZE")
            if value is not None:
                try:
                    ranks_per_node = int(value)
                except ValueError as exc:
                    raise ValidationError("LOCAL_WORLD_SIZE must be an integer.") from exc
        if not _positive_int(ranks_per_node):
            raise ValidationError("Provide a positive integer ranks_per_node.")
        if world_size < ranks_per_node or world_size % ranks_per_node:
            raise ValidationError("The process group must contain whole, uniform nodes.")
        return cls(
            n_nodes=world_size // ranks_per_node,
            ranks_per_node=ranks_per_node,
            **options,
        )

    @property
    def node_bits(self) -> int | None:
        """Number of node-prefix bits, when ranks have a uniform contiguous layout."""
        if self.local_rank_bits is None:
            return None
        return self.total_rank_bits - self.local_rank_bits

    @property
    def local_rank_bits(self) -> int | None:
        if self.ranks_per_node is None or self.rank_tiles is not None:
            return None
        if self.rank_nodes is not None and any(
            node != rank // self.ranks_per_node for rank, node in enumerate(self.rank_nodes)
        ):
            return None
        return self.ranks_per_node.bit_length() - 1

    @property
    def node_rank_counts(self) -> tuple[int, ...]:
        """Number of group ranks on each node, in first-occurrence order."""
        if self.rank_nodes is None:
            return (self.ranks_per_node,) * self.n_nodes
        counts = [0] * self.n_nodes
        for node in self.rank_nodes:
            counts[node] += 1
        return tuple(counts)

    @property
    def total_rank_bits(self) -> int | None:
        """Physical rank bits, only for equal binary state shards."""
        if self.rank_tiles is not None:
            return None
        return self.total_ranks.bit_length() - 1

    @property
    def rank_tile_counts(self) -> tuple[int, ...]:
        return self.rank_tiles or (1,) * self.total_ranks

    @property
    def tile_bits(self) -> int:
        return sum(self.rank_tile_counts).bit_length() - 1

    @property
    def tile_offsets(self) -> tuple[int, ...]:
        """Contiguous logical tile boundaries in process-group rank order."""
        return (0, *accumulate(self.rank_tile_counts))

    @property
    def total_ranks(self) -> int:
        if self.rank_nodes is not None:
            return len(self.rank_nodes)
        return self.n_nodes * self.ranks_per_node


@dataclass(frozen=True)
class AllToAllExchangeStats:
    """Communication statistics across intra-node and inter-node fabrics."""

    intra_node_rounds: int
    inter_node_rounds: int
    intra_node_bytes: int
    inter_node_bytes: int
    estimated_comm_ms: float | None
    swap_coalesced_gates: int


@dataclass(frozen=True)
class MultiNodeSimReport:
    """State allocation and communication report.

    memory_per_rank_bytes is the calling rank's state size; rank_state_bytes
    enumerates every participating rank's state allocation in rank order.
    """

    n_qubits: int
    n_nodes: int
    ranks_per_node: int | None
    total_ranks: int
    exchange_stats: AllToAllExchangeStats
    memory_per_rank_bytes: int
    node_rank_counts: tuple[int, ...] = ()
    rank_state_bytes: tuple[int, ...] = ()


def _estimate_comm_ms(
    intra_bytes: int,
    inter_bytes: int,
    topology: NodeTopologyConfig,
) -> float | None:
    estimate = 0.0
    for amount, bandwidth in (
        (intra_bytes, topology.bandwidth_intra_gbps),
        (inter_bytes, topology.bandwidth_inter_gbps),
    ):
        if amount:
            if bandwidth is None:
                return None
            estimate += (amount * 8.0) / (bandwidth * 1e6)
    return estimate


def _xor_same_node_count(
    flip: int, total_ranks: int, local_rank_bits: int, rank_nodes: tuple[int, ...] | None
) -> int:
    if rank_nodes is None:
        return total_ranks if not flip >> local_rank_bits else 0
    return sum(node == rank_nodes[r ^ flip] for r, node in enumerate(rank_nodes))


def _xor_exchange_counts(flip, total_ranks, local_rank_bits, rank_nodes, rank_owners):
    """Directed swaps charged only across distinct physical ranks."""
    if not flip:
        return 0, 0
    same_node = _xor_same_node_count(flip, total_ranks, local_rank_bits, rank_nodes)
    same_owner = (
        0
        if rank_owners is None
        else sum(owner == rank_owners[r ^ flip] for r, owner in enumerate(rank_owners))
    )
    return same_node - same_owner, total_ranks - same_node


def _group_exchange_bytes(
    rank_wires: Sequence[int],
    rank_bits: int,
    local_rank_bits: int,
    payload: int,
    rank_nodes: tuple[int, ...] | None,
    rank_owners: tuple[int, ...] | None = None,
) -> tuple[int, int]:
    """Aggregate directed payload, excluding transfers within a physical rank."""
    total_ranks = 1 << rank_bits
    group_size = 1 << len(rank_wires)
    if rank_nodes is None:
        local_partners = 1 << sum(p >= rank_bits - local_rank_bits for p in rank_wires)
        inside = total_ranks * (local_partners - 1)
    else:
        mask = sum(1 << (rank_bits - 1 - p) for p in rank_wires)
        counts: dict[tuple[int, int], int] = {}
        for rank, node in enumerate(rank_nodes):
            key = (rank & ~mask, node)
            counts[key] = counts.get(key, 0) + 1
        inside = sum(count * (count - 1) for count in counts.values())
    within_owner = 0
    if rank_owners is not None:
        mask = sum(1 << (rank_bits - 1 - p) for p in rank_wires)
        owners: dict[tuple[int, int], int] = {}
        for rank, owner in enumerate(rank_owners):
            key = (rank & ~mask, owner)
            owners[key] = owners.get(key, 0) + 1
        within_owner = sum(count * (count - 1) for count in owners.values())
    return (inside - within_owner) * payload, (total_ranks * (group_size - 1) - inside) * payload


def _rank_reorder_bytes(
    rank_axes: Sequence[int],
    node_bits: int,
    payload: int,
    rank_nodes: tuple[int, ...] | None,
    rank_owners: tuple[int, ...] | None = None,
) -> tuple[int, int]:
    total_ranks = 1 << len(rank_axes)
    fixed = _fixed_rank_count(rank_axes, len(rank_axes))
    if rank_nodes is None:
        same = _fixed_rank_count(rank_axes, node_bits)
    else:
        same = sum(
            rank_nodes[_rank_remap(rank, rank_axes)] == node for rank, node in enumerate(rank_nodes)
        )
    if rank_owners is not None:
        fixed = sum(
            rank_owners[_rank_remap(rank, rank_axes)] == owner
            for rank, owner in enumerate(rank_owners)
        )
    return (same - fixed) * payload, (total_ranks - same) * payload


def _permutation_exchange_stats(
    cur_l2p,
    new_l2p,
    rank_bits,
    node_bits,
    local_rank_bits,
    payload,
    rank_nodes,
    rank_owners=None,
) -> tuple[int, int, int, int]:
    """Model the same exchanges as the rank-local permutation implementation."""
    cur_p2l = sorted(range(len(cur_l2p)), key=cur_l2p.__getitem__)
    new_p2l = sorted(range(len(new_l2p)), key=new_l2p.__getitem__)
    after_rank = cur_p2l[:rank_bits]
    target = new_p2l[:rank_bits]
    changed = [p for p, q in enumerate(after_rank) if q not in target]
    incoming = [q for q in target if cur_l2p[q] >= rank_bits]
    ib = eb = ir = er = 0
    if changed:
        ib, eb = _group_exchange_bytes(
            changed,
            rank_bits,
            local_rank_bits,
            payload // (1 << len(changed)),
            rank_nodes,
            rank_owners,
        )
        ir, er = int(ib > 0), int(eb > 0)
        for p, q in zip(changed, incoming, strict=True):
            after_rank[p] = q
    rank_axes = [after_rank.index(q) for q in target]
    if rank_axes != list(range(rank_bits)):
        ib2, eb2 = _rank_reorder_bytes(rank_axes, node_bits, payload, rank_nodes, rank_owners)
        ib, eb = ib + ib2, eb + eb2
        ir, er = ir + int(ib2 > 0), er + int(eb2 > 0)
    return ir, er, ib, eb


def _permute_shards(
    shards: list[np.ndarray],
    cur_l2p: list[int],
    new_l2p: list[int],
    n_qubits: int,
    node_bits: int,
    local_rank_bits: int,
    rank_nodes: tuple[int, ...] | None = None,
    rank_owners: tuple[int, ...] | None = None,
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

    return _permutation_exchange_stats(
        cur_l2p,
        new_l2p,
        rank_bits,
        node_bits,
        local_rank_bits,
        bytes_per_shard,
        rank_nodes,
        rank_owners,
    )


def _rank_remap(rank: int, axes: Sequence[int]) -> int:
    """Move rank bits from their old positions to the supplied axis order."""
    width = len(axes)
    return sum(
        ((rank >> (width - 1 - old)) & 1) << (width - 1 - new) for new, old in enumerate(axes)
    )


def _fixed_rank_count(axes: Sequence[int], prefix: int) -> int:
    """Count ranks whose prefix is unchanged by a permutation of rank bits."""
    parents = list(range(len(axes)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for new, old in enumerate(axes[:prefix]):
        parents[root(new)] = root(old)
    return 1 << len({root(i) for i in range(len(axes))})


def _distributed_signature(circuit, resolved, topology, restore_order):
    """Hash the executed program without materializing a second serialized circuit."""
    phase = float(circuit.global_phase.evaluate(resolved))
    if not math.isfinite(phase):
        raise ValidationError("Circuit global phase must be finite.")
    digest = hashlib.sha256()
    digest.update(
        repr(
            (
                circuit.num_qubits,
                phase,
                topology.n_nodes,
                topology.ranks_per_node,
                topology.rank_nodes,
                topology.rank_tiles,
                topology.bandwidth_intra_gbps,
                topology.bandwidth_inter_gbps,
                topology.dtype,
                topology.enable_swap_coalescing,
                topology.overlap_communication,
                restore_order,
            )
        ).encode()
    )
    for op in circuit.operations:
        params = tuple(float(p.evaluate(resolved)) for p in op.params)
        if any(not math.isfinite(value) for value in params):
            raise ValidationError(f"Gate '{op.name}' parameters must be finite.")
        digest.update(repr((op.name, op.qubits, params, op.matrix is not None)).encode())
        if op.matrix is not None:
            matrix = np.ascontiguousarray(op.matrix, dtype="<c16")
            digest.update(matrix.view(np.uint8))
    return digest.digest()


def _collective_admit(dist, torch, error, signature, device, group) -> None:
    """Combine admission and agreement in one fixed-size collective."""
    values = list(signature) if signature is not None else [0] * 32
    status = torch.tensor(
        [int(error is None), *values, *(255 - value for value in values)],
        dtype=torch.int32,
        device=device,
    )
    dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
    result = status.tolist()
    if not result[0]:
        if error is not None:
            raise error
        raise ValidationError("A peer rank rejected the distributed input or memory budget.")
    if any(lo + hi != 255 for lo, hi in zip(result[1:33], result[33:], strict=True)):
        raise ValidationError("Distributed ranks supplied inconsistent execution inputs.")


def _exchange_rounds(rounds, start, *, overlap):
    """Yield completed exchanges in order, with at most one exchange in flight.

    start returns a completion callback that owns its requests and buffers.
    Closing the iterator drains an outstanding request even if contraction fails.
    """
    pending = None
    try:
        for offset in range(rounds):
            complete = pending if pending is not None else start(offset)
            pending = None
            value = complete()
            if overlap and offset + 1 < rounds:
                pending = start(offset + 1)
            yield offset, value
    finally:
        if pending is not None:
            pending()


def _distributed_apply_gate_rank(
    local_shard,
    matrix,
    phys_wires: tuple[int, ...],
    n_qubits: int,
    node_bits: int,
    local_rank_bits: int,
    group=None,
    rank_nodes: tuple[int, ...] | None = None,
    *,
    overlap: bool = False,
):
    """Apply a gate spanning rank/local axes with bounded peer-shard exchanges.

    For output rank r, evaluate each U[r, s] block on the corresponding input
    shard s. XOR partner rounds are symmetric and need no global state gather.
    """
    import torch
    import torch.distributed as dist

    rank_bits = node_bits + local_rank_bits
    local_qubits = n_qubits - rank_bits
    rank_axes = tuple(i for i, wire in enumerate(phys_wires) if wire < rank_bits)
    local_axes = tuple(i for i, wire in enumerate(phys_wires) if wire >= rank_bits)
    rank_wires = tuple(phys_wires[i] for i in rank_axes)
    local_wires = tuple(phys_wires[i] - rank_bits for i in local_axes)
    k = len(phys_wires)
    rank_dim, gate_local_dim = 1 << len(rank_wires), 1 << len(local_wires)
    spectator_dim = 1 << (local_qubits - len(local_wires))
    axes = rank_axes + local_axes
    blocks = (
        matrix.reshape((2,) * (2 * k))
        .permute(axes + tuple(k + i for i in axes))
        .reshape(rank_dim, gate_local_dim, rank_dim, gate_local_dim)
    )

    my_rank = dist.get_rank(group=group)
    masks = tuple(1 << (rank_bits - 1 - w) for w in rank_wires)
    rank_index = 0
    for mask in masks:
        rank_index = (rank_index << 1) | int(bool(my_rank & mask))
    local_perm = local_wires + tuple(w for w in range(local_qubits) if w not in local_wires)
    inverse = tuple(sorted(range(local_qubits), key=local_perm.__getitem__))
    send_real = torch.view_as_real(local_shard.contiguous()) if rank_dim > 1 else None
    # Alternate two receive slots only when the next round may be in flight
    # while a previous received shard is still contributing to the result.
    receive_slots = [
        torch.empty_like(send_real) for _ in range(min(rank_dim - 1, 2 if overlap else 1))
    ]
    result = torch.zeros(
        (gate_local_dim, spectator_dim), dtype=local_shard.dtype, device=local_shard.device
    )
    intra_rounds = inter_rounds = intra_bytes = inter_bytes = 0
    total_ranks = 1 << rank_bits
    shard_bytes = local_shard.numel() * local_shard.element_size()

    def start(offset):
        if offset == 0:
            return lambda: (local_shard, 0, 0, 0, 0)
        flip = sum(mask for i, mask in enumerate(masks) if offset & (1 << (len(masks) - 1 - i)))
        peer = _global_peer(dist, group, my_rank ^ flip)
        recv_real = receive_slots[(offset - 1) % len(receive_slots)]
        requests = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, send_real, peer, group=group),
                dist.P2POp(dist.irecv, recv_real, peer, group=group),
            ]
        )
        same = _xor_same_node_count(flip, total_ranks, local_rank_bits, rank_nodes)

        def complete():
            for request in requests:
                request.wait()
            return (
                torch.view_as_complex(recv_real),
                int(same > 0),
                int(same < total_ranks),
                same * shard_bytes,
                (total_ranks - same) * shard_bytes,
            )

        return complete

    with closing(_exchange_rounds(rank_dim, start, overlap=overlap)) as rounds:
        for offset, (peer_shard, ir, er, ib, eb) in rounds:
            intra_rounds += ir
            inter_rounds += er
            intra_bytes += ib
            inter_bytes += eb
            input_block = (
                peer_shard.reshape((2,) * local_qubits)
                .permute(local_perm)
                .reshape(gate_local_dim, spectator_dim)
            )
            result.add_(blocks[rank_index, :, rank_index ^ offset, :] @ input_block)
    output = result.reshape((2,) * local_qubits).permute(inverse).contiguous().reshape(-1)
    return output, intra_rounds, inter_rounds, intra_bytes, inter_bytes


def _xor_intervals(start: int, stop: int, flip: int):
    """Sorted disjoint intervals representing {i ^ flip : start <= i < stop}."""
    intervals = []
    while start < stop:
        size = 1 << ((stop - start).bit_length() - 1)
        if start:
            size = min(size, start & -start)
        mapped = (start ^ flip) & -size
        intervals.append((mapped, mapped + size))
        start += size
    return sorted(intervals)


def _start_rank_tile_exchange(tiles, flip: int, topology: NodeTopologyConfig, group=None):
    """Route the XOR partner of each local tile using only point-to-point slices.

    Dyadic intervals describe transfers without constructing a table of all tile
    IDs. The sender and receiver independently derive the same source ordering.
    """
    import torch
    import torch.distributed as dist

    if not flip:
        return lambda: (tiles, 0, 0, 0, 0)
    rank = dist.get_rank(group=group)
    offsets = topology.tile_offsets
    own_start = offsets[rank]
    nodes = topology.rank_nodes
    if nodes is None:
        nodes = tuple(r // topology.ranks_per_node for r in range(topology.total_ranks))
    tile_bytes = tiles.shape[1] * tiles.element_size()
    sends = {}
    receives = {}
    result = torch.empty_like(tiles)
    intra_bytes = inter_bytes = 0

    def place(start, stop, values):
        positions = (torch.arange(start, stop, device=tiles.device) ^ flip) - own_start
        result.index_copy_(0, positions, values)

    for destination in range(topology.total_ranks):
        for start, stop in _xor_intervals(offsets[destination], offsets[destination + 1], flip):
            source = bisect_right(offsets, start) - 1
            while start < stop:
                end = min(stop, offsets[source + 1])
                if source == destination:
                    if rank == source:
                        place(start, end, tiles[start - own_start : end - own_start])
                else:
                    payload = (end - start) * tile_bytes
                    if nodes[source] == nodes[destination]:
                        intra_bytes += payload
                    else:
                        inter_bytes += payload
                    if rank == source:
                        sends.setdefault(destination, []).append(
                            tiles[start - own_start : end - own_start]
                        )
                    elif rank == destination:
                        buf = torch.empty(
                            (end - start, tiles.shape[1]), dtype=tiles.dtype, device=tiles.device
                        )
                        receives.setdefault(source, []).append((start, end, buf))
                start = end
                source += 1

    exchanges = []
    for peer_rank in sorted(sends.keys() | receives.keys()):
        peer = _global_peer(dist, group, peer_rank)
        for buf in sends.get(peer_rank, ()):
            exchanges.append(dist.P2POp(dist.isend, torch.view_as_real(buf), peer, group=group))
        for _, _, buf in receives.get(peer_rank, ()):
            exchanges.append(dist.P2POp(dist.irecv, torch.view_as_real(buf), peer, group=group))
    requests = dist.batch_isend_irecv(exchanges) if exchanges else ()

    def complete():
        for request in requests:
            request.wait()
        for transfers in receives.values():
            for start, end, buf in transfers:
                place(start, end, buf)
        return result, int(intra_bytes > 0), int(inter_bytes > 0), intra_bytes, inter_bytes

    return complete


def _exchange_rank_tiles(tiles, flip: int, topology: NodeTopologyConfig, group=None):
    return _start_rank_tile_exchange(tiles, flip, topology, group)()


def _distributed_apply_gate_tiles(local_shard, matrix, wires, n, topology, group=None):
    """Contract gate blocks over logical tile bits on unequal physical shards."""
    import torch
    import torch.distributed as dist

    tile_bits = topology.tile_bits
    local_qubits = n - tile_bits
    rank_axes = tuple(i for i, wire in enumerate(wires) if wire < tile_bits)
    local_axes = tuple(i for i, wire in enumerate(wires) if wire >= tile_bits)
    masks = tuple(1 << (tile_bits - 1 - wires[i]) for i in rank_axes)
    local_wires = tuple(wires[i] - tile_bits for i in local_axes)
    rank_dim, gate_dim = 1 << len(masks), 1 << len(local_wires)
    spectator_dim = 1 << (local_qubits - len(local_wires))
    k = len(wires)
    axes = rank_axes + local_axes
    blocks = (
        matrix.reshape((2,) * (2 * k))
        .permute(axes + tuple(k + i for i in axes))
        .reshape(rank_dim, gate_dim, rank_dim, gate_dim)
    )
    count = local_shard.numel() >> local_qubits
    tiles = local_shard.reshape(count, 1 << local_qubits)
    perm = local_wires + tuple(i for i in range(local_qubits) if i not in local_wires)
    inverse = tuple(sorted(range(local_qubits), key=perm.__getitem__))
    tile_shape = (count,) + (2,) * local_qubits
    batched_perm = (0,) + tuple(i + 1 for i in perm)
    batched_inverse = (0,) + tuple(i + 1 for i in inverse)

    def reorder(values):
        return (
            values.reshape(tile_shape).permute(batched_perm).reshape(count, gate_dim, spectator_dim)
        )

    if not masks:
        out = reorder(tiles).transpose(1, 2) @ blocks[0, :, 0, :].T
        result = out.transpose(1, 2)
        stats = (0, 0, 0, 0)
    else:
        rank = dist.get_rank(group=group)
        lo = topology.tile_offsets[rank]
        ids = torch.arange(lo, lo + count, device=tiles.device)
        gate_ids = torch.zeros_like(ids)
        for mask in masks:
            gate_ids = (gate_ids << 1) | ((ids & mask) != 0).to(ids.dtype)
        # Group tiles that use the same matrix block; never replicate a dense
        # gate matrix per tile.
        groups = []
        for gate_id in range(rank_dim):
            indices = torch.nonzero(gate_ids == gate_id, as_tuple=True)[0]
            if indices.numel():
                groups.append((gate_id, indices))
        result = torch.zeros(
            (count, gate_dim, spectator_dim), dtype=tiles.dtype, device=tiles.device
        )
        totals = [0, 0, 0, 0]

        def start(offset):
            flip = sum(mask for i, mask in enumerate(masks) if offset & (rank_dim >> (i + 1)))
            return _start_rank_tile_exchange(tiles, flip, topology, group)

        with closing(
            _exchange_rounds(rank_dim, start, overlap=topology.overlap_communication)
        ) as rounds:
            for offset, (partner, *stats) in rounds:
                totals = [a + b for a, b in zip(totals, stats, strict=True)]
                inputs = reorder(partner)
                for gate_id, indices in groups:
                    block = blocks[gate_id, :, gate_id ^ offset, :]
                    values = inputs.index_select(0, indices).transpose(1, 2) @ block.T
                    updated = result.index_select(0, indices) + values.transpose(1, 2)
                    result.index_copy_(0, indices, updated)
        stats = totals
    output = result.reshape(tile_shape).permute(batched_inverse).contiguous().reshape(-1)
    return output, *stats


def _distributed_pauli_tiles(local_shard, word, topology, group=None):
    """Pauli readout on uneven shards using XOR routing and factored phases."""
    import torch
    import torch.distributed as dist

    bits = topology.tile_bits
    width = len(word) - bits
    tiles = local_shard.reshape(-1, 1 << width)
    rank = dist.get_rank(group=group)
    lo = topology.tile_offsets[rank]

    def flip_mask(chars):
        return sum(1 << (len(chars) - i - 1) for i, ch in enumerate(chars) if ch in "XY")

    def phases(ids, chars):
        phase = torch.ones(ids.shape, dtype=tiles.dtype, device=tiles.device)
        for i, ch in enumerate(chars):
            if ch in "YZ":
                bit = (ids >> (len(chars) - i - 1)) & 1
                if ch == "Y":
                    phase = torch.where(bit == 1, 1j * phase, -1j * phase)
                else:
                    phase = torch.where(bit == 1, -phase, phase)
        return phase

    partner, *stats = _exchange_rank_tiles(tiles, flip_mask(word[:bits]), topology, group)
    local_ids = torch.arange(tiles.shape[1], device=tiles.device)
    local_flip = flip_mask(word[bits:])
    ket = partner[:, local_ids ^ local_flip] if local_flip else partner
    local_phases = phases(local_ids, word[bits:])
    tile_phases = phases(torch.arange(lo, lo + tiles.shape[0], device=tiles.device), word[:bits])
    dot = ((tiles.conj() * ket * local_phases).sum(dim=1) * tile_phases).sum()
    return dot.real, *stats


def _distributed_permute_rank(
    local_shard,
    cur_l2p: list[int],
    new_l2p: list[int],
    n_qubits: int,
    node_bits: int,
    local_rank_bits: int,
    group=None,
    rank_nodes: tuple[int, ...] | None = None,
) -> tuple[object, int, int, int, int]:
    """Permute rank/local bits using at most shard-sized communication buffers."""
    import torch
    import torch.distributed as dist

    if cur_l2p == new_l2p:
        return local_shard, 0, 0, 0, 0

    rank_bits = node_bits + local_rank_bits
    local_qubits = n_qubits - rank_bits
    local_dim = 1 << local_qubits
    bytes_per_shard = int(local_shard.numel() * local_shard.element_size())
    cur_p2l = sorted(range(n_qubits), key=cur_l2p.__getitem__)
    new_p2l = sorted(range(n_qubits), key=new_l2p.__getitem__)
    after_rank = cur_p2l[:rank_bits]
    after_local = cur_p2l[rank_bits:]
    target_rank_set = set(new_p2l[:rank_bits])
    changed = [p for p, q in enumerate(after_rank) if q not in target_rank_set]
    incoming = [q for q in new_p2l[:rank_bits] if cur_l2p[q] >= rank_bits]
    intra_rounds = inter_rounds = intra_bytes = inter_bytes = 0
    my_rank = dist.get_rank(group=group)

    if changed:
        # Exchange only with ranks that differ on the bits being replaced. Each
        # rank partitions its shard into equally sized chunks, regardless of
        # how many other ranks exist outside this subgroup.
        k = len(changed)
        sub_size = 1 << k
        chunk_dim = local_dim // sub_size
        incoming_set = set(incoming)
        remaining = [q for q in after_local if q not in incoming_set]
        send_axes = [cur_l2p[q] - rank_bits for q in incoming + remaining]
        send = (
            local_shard.reshape((2,) * local_qubits)
            .permute(tuple(send_axes))
            .contiguous()
            .reshape(sub_size, chunk_dim)
        )
        send_real = torch.view_as_real(send)
        recv_real = torch.empty_like(send_real)
        if k == rank_bits:
            dist.all_to_all_single(recv_real, send_real, group=group)
        else:
            masks = [1 << (rank_bits - 1 - p) for p in changed]
            base = my_rank & ~sum(masks)
            exchanges = []
            for idx in range(sub_size):
                partner = base | sum(
                    mask for i, mask in enumerate(masks) if idx & (1 << (k - 1 - i))
                )
                if partner == my_rank:
                    recv_real[idx].copy_(send_real[idx])
                else:
                    peer = _global_peer(dist, group, partner)
                    exchanges.extend(
                        (
                            dist.P2POp(dist.isend, send_real[idx], peer, group=group),
                            dist.P2POp(dist.irecv, recv_real[idx], peer, group=group),
                        )
                    )
            for req in dist.batch_isend_irecv(exchanges):
                req.wait()
        local_shard = torch.view_as_complex(recv_real).reshape(local_dim)
        after_local = [after_rank[p] for p in changed] + remaining
        for p, q in zip(changed, incoming, strict=True):
            after_rank[p] = q

        # Count aggregate payload, excluding local copies and protocol overhead.
        chunk_bytes = bytes_per_shard // sub_size
        intra_bytes, inter_bytes = _group_exchange_bytes(
            changed, rank_bits, local_rank_bits, chunk_bytes, rank_nodes
        )
        intra_rounds = int(intra_bytes > 0)
        inter_rounds = int(inter_bytes > 0)
        del send, send_real, recv_real
        if k != rank_bits:
            del exchanges

    # The exchanged logical rank bits may be in a different order than
    # requested. A rank-only permutation needs one peer transfer per
    # non-fixed rank, even when the local shard contains a single amplitude.
    rank_axes = [after_rank.index(q) for q in new_p2l[:rank_bits]]
    if rank_axes != list(range(rank_bits)):
        target = _rank_remap(my_rank, rank_axes)
        inverse = sorted(range(rank_bits), key=rank_axes.__getitem__)
        source = _rank_remap(my_rank, inverse)
        if target != my_rank:
            send_real = torch.view_as_real(local_shard.contiguous())
            recv_real = torch.empty_like(send_real)
            for req in dist.batch_isend_irecv(
                [
                    dist.P2POp(
                        dist.isend, send_real, _global_peer(dist, group, target), group=group
                    ),
                    dist.P2POp(
                        dist.irecv, recv_real, _global_peer(dist, group, source), group=group
                    ),
                ]
            ):
                req.wait()
            local_shard = torch.view_as_complex(recv_real)
        ib, eb = _rank_reorder_bytes(rank_axes, node_bits, bytes_per_shard, rank_nodes)
        intra_rounds += int(ib > 0)
        inter_rounds += int(eb > 0)
        intra_bytes += ib
        inter_bytes += eb

    local_axes = [after_local.index(q) for q in new_p2l[rank_bits:]]
    out = (
        local_shard.reshape((2,) * local_qubits)
        .permute(tuple(local_axes))
        .contiguous()
        .reshape(local_dim)
    )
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

    if not 0 <= rank < world_size:
        raise ValidationError("Local distributed worker rank must be within world_size.")
    if backend_name == "nccl" and (
        not torch.cuda.is_available() or world_size > torch.cuda.device_count()
    ):
        raise ValidationError("Local NCCL execution requires one visible CUDA device per rank.")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if backend_name == "nccl":
        os.environ["LOCAL_RANK"] = str(rank)
        torch.cuda.set_device(rank)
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

    def _get_fixed_gate_and_inverse(
        self, op_name: str, op_matrix, dt: np.dtype
    ) -> tuple[np.ndarray, np.ndarray]:
        def build():
            mat = np.array(
                _gate_matrix(op_name, [], self._ops, op_matrix), dtype=dt, order="C", copy=True
            )
            inv = np.array(mat.conj().swapaxes(-1, -2), order="C", copy=True)
            mat.flags.writeable = False
            inv.flags.writeable = False
            return mat, inv

        if op_matrix is not None:
            # User-supplied matrices are not shared cache entries. Preserve
            # an already compatible contiguous input instead of copying it.
            mat = np.ascontiguousarray(_gate_matrix(op_name, [], self._ops, op_matrix), dtype=dt)
            return mat, np.ascontiguousarray(mat.conj().swapaxes(-1, -2))
        return get_compute_kernel()._host_table(
            "distributed-fixed-gates", (op_name, np.dtype(dt).str), build
        )

    def _validate_circuit_width(
        self,
        num_qubits: int,
        *,
        distributed_rank: bool = False,
        device_memory_bytes: int | None = None,
        rank: int | None = None,
    ) -> tuple[int, int, int, int, int]:
        from ..compute.kernel import check_qubit_memory_budget, resolve_memory_budget_bytes

        tiled = self.topology.rank_tiles is not None
        rank_bits = self.topology.tile_bits
        # Explicit membership drives communication accounting for non-prefix layouts.
        node_bits = self.topology.node_bits or 0
        local_rank_bits = rank_bits - node_bits
        if rank_bits > num_qubits:
            raise ValidationError(
                f"Total {'tile' if tiled else 'rank'} bits ({rank_bits}) cannot exceed "
                f"circuit num_qubits={num_qubits}."
            )
        if self.topology.max_qubits is not None and num_qubits > self.topology.max_qubits:
            raise ResourceError(
                f"MultiNodeStateSimulator requires {num_qubits} qubits, exceeding "
                f"max_qubits={self.topology.max_qubits}."
            )
        total_ranks = self.topology.total_ranks if distributed_rank else 1 << rank_bits
        local_qubits = num_qubits - rank_bits
        # The in-process simulator holds all shards; an externally initialized
        # rank holds one shard and its send, receive and permutation workspace.
        max_memory_mb = self.topology.max_memory_mb
        if device_memory_bytes is not None:
            if device_memory_bytes <= 0:
                raise ResourceError("No available accelerator memory for distributed execution.")
            device_mb = device_memory_bytes / 2**20
            max_memory_mb = device_mb if max_memory_mb is None else min(max_memory_mb, device_mb)
        if tiled and distributed_rank:
            count = (
                self.topology.rank_tiles[rank]
                if rank is not None
                else max(self.topology.rank_tiles)
            )
            budget = resolve_memory_budget_bytes(max_memory_mb)
            # Include tile indices, receive buffers, reordered contraction
            # operands and Pauli readout temporaries even for one-amplitude tiles.
            unit_bytes = 16 * np.dtype(self.topology.dtype).itemsize * count
            if local_qubits >= (budget // unit_bytes).bit_length():
                raise ResourceError(
                    "Distributed tile workspace exceeds the per-rank memory budget."
                )
            return node_bits, local_rank_bits, rank_bits, total_ranks, local_qubits
        if tiled:
            # In-process execution owns all logical tiles plus ownership
            # tables. Admission cannot use just the largest physical shard.
            budget = resolve_memory_budget_bytes(max_memory_mb)
            metadata = 512 * total_ranks
            unit = 4 * np.dtype(self.topology.dtype).itemsize
            if metadata >= budget or num_qubits >= ((budget - metadata) // unit).bit_length():
                raise ResourceError("In-process tile workspace exceeds the memory budget.")
        check_qubit_memory_budget(
            local_qubits if distributed_rank else num_qubits,
            exponent_scale=1,
            itemsize=np.dtype(self.topology.dtype).itemsize,
            copies=4 if distributed_rank else 2,
            max_memory_mb=max_memory_mb,
            label="MultiNodeStateSimulator rank workspace"
            if distributed_rank
            else "MultiNodeStateSimulator statevector",
        )
        return node_bits, local_rank_bits, rank_bits, total_ranks, local_qubits

    @cached_property
    def _tile_placement(self):
        """Node and physical rank of each logical tile for the in-process engine."""
        if self.topology.rank_tiles is None:
            return self.topology.rank_nodes, None
        nodes = self.topology.rank_nodes
        if nodes is None:
            nodes = tuple(
                r // self.topology.ranks_per_node for r in range(self.topology.total_ranks)
            )
        owners = tuple(
            rank for rank, count in enumerate(self.topology.rank_tile_counts) for _ in range(count)
        )
        return tuple(nodes[rank] for rank in owners), owners

    def _physical_state_bytes(self, tile_bytes):
        return tuple(tile_bytes * count for count in self.topology.rank_tile_counts)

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
        ib, eb = _group_exchange_bytes(
            rank_wires, rank_bits, local_rank_bits, shards[0].nbytes, *self._tile_placement
        )
        return int(ib > 0), int(eb > 0), ib, eb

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

    def _run_tiles(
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
                        shards,
                        cur_l2p,
                        new_l2p,
                        n,
                        node_bits,
                        local_rank_bits,
                        *self._tile_placement,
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
            ib, eb = _group_exchange_bytes(
                rank_wires, rank_bits, local_rank_bits, bytes_per_shard, *self._tile_placement
            )
            intra_rounds += int(ib > 0)
            inter_rounds += int(eb > 0)
            intra_bytes += ib
            inter_bytes += eb
            idx += 1

        if shards[0].base is not shard_mat:
            for r in range(total_ranks):
                shards[r] = shard_mat[r]

        if restore_order and cur_l2p != list(range(n)):
            ir, nr, ib, nb = _permute_shards(
                shards,
                cur_l2p,
                list(range(n)),
                n,
                node_bits,
                local_rank_bits,
                *self._tile_placement,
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
            total_ranks=self.topology.total_ranks,
            node_rank_counts=self.topology.node_rank_counts,
            exchange_stats=stats,
            memory_per_rank_bytes=shards[0].nbytes * self.topology.rank_tile_counts[0],
            rank_state_bytes=self._physical_state_bytes(shards[0].nbytes),
        )
        self.last_report = report
        return shards, report, cur_l2p

    def run_shards(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None = None,
        *,
        restore_order: bool = True,
    ) -> tuple[list[np.ndarray], MultiNodeSimReport, list[int]]:
        """Return contiguous physical-rank shards, including unequal tile allocations."""
        tiles, report, order = self._run_tiles(circuit, bindings, restore_order=restore_order)
        if self.topology.rank_tiles is None:
            return tiles, report, order
        backing = _shards_as_matrix(tiles).reshape(-1)
        dim = tiles[0].size
        offsets = self.topology.tile_offsets
        return (
            [
                backing[lo * dim : hi * dim]
                for lo, hi in zip(offsets[:-1], offsets[1:], strict=True)
            ],
            report,
            order,
        )

    def simulate(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None = None,
    ) -> MultiNodeSimReport:
        """Simulate the circuit and return MultiNodeSimReport."""
        _, report, _ = self._run_tiles(circuit, bindings, restore_order=True)
        return report

    def statevector(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        """Simulate circuit across multi-node shards and reconstruct full statevector."""
        shards, _, _ = self._run_tiles(circuit, bindings, restore_order=True)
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
            for q, p in enumerate(rank_pauli):
                if p in ("X", "Y"):
                    rank_flip |= 1 << (rank_bits - 1 - q)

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
                intra, inter = _xor_exchange_counts(
                    rank_flip, total_ranks, local_rank_bits, *self._tile_placement
                )
                intra_rounds += int(intra > 0)
                inter_rounds += int(inter > 0)
                intra_bytes += intra * bytes_per_shard
                inter_bytes += inter * bytes_per_shard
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
        self.last_report = replace(report, exchange_stats=new_stats)

    def expectation(
        self,
        circuit: Circuit,
        observable,
        bindings: Mapping[str, object] | None = None,
    ) -> float:
        """Compute <psi|O|psi> across multi-node shards."""
        shards, report, cur_l2p = self._run_tiles(circuit, bindings, restore_order=False)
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
        shards, report, cur_l2p = self._run_tiles(circuit, bindings, restore_order=False)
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
            shards, _, _ = self._run_tiles(circuit, row_bindings, restore_order=True)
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
            self._run_tiles(circuit, bindings, restore_order=False)
            return 0.0

        shards, _, cur_l2p = self._run_tiles(circuit, bindings, restore_order=False)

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

        shards, report, _ = self._run_tiles(circuit, bindings, restore_order=True)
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

        intra = self.topology.total_ranks - self.topology.n_nodes
        inter = self.topology.n_nodes - 1
        self._merge_readout_stats(report, int(intra > 0), int(inter > 0), intra * 8, inter * 8)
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
        self._validate_circuit_width(n)

        shards_a, report_a, _ = self._run_tiles(circuit_a, bindings_a, restore_order=True)
        shards_b, report_b, _ = self._run_tiles(circuit_b, bindings_b, restore_order=True)

        mat_a = _shards_as_matrix(shards_a)
        mat_b = _shards_as_matrix(shards_b)
        overlap = complex(np.vdot(mat_a, mat_b))

        fidelity = float(
            min(1.0, max(0.0, overlap.real * overlap.real + overlap.imag * overlap.imag))
        )

        es_b = report_b.exchange_stats
        intra = self.topology.total_ranks - self.topology.n_nodes
        inter = self.topology.n_nodes - 1
        extra_ir = es_b.intra_node_rounds + int(intra > 0)
        extra_nr = es_b.inter_node_rounds + int(inter > 0)
        extra_ib = es_b.intra_node_bytes + intra * 16
        extra_nb = es_b.inter_node_bytes + inter * 16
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
            shards, init_report, _ = self._run_tiles(initial_circuit, restore_order=True)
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
            for q, p in enumerate(rank_pauli):
                if p in ("X", "Y"):
                    rank_flip |= 1 << (rank_bits - 1 - q)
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
                    _xor_exchange_counts(
                        rank_flip, total_ranks, local_rank_bits, *self._tile_placement
                    ),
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
            exchange_counts: tuple[int, int],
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

            intra, inter = exchange_counts
            intra_rounds += int(intra > 0)
            inter_rounds += int(inter > 0)
            intra_bytes += intra * bytes_per_shard
            inter_bytes += inter * bytes_per_shard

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
            total_ranks=self.topology.total_ranks,
            node_rank_counts=self.topology.node_rank_counts,
            exchange_stats=stats,
            memory_per_rank_bytes=bytes_per_shard * self.topology.rank_tile_counts[0],
            rank_state_bytes=self._physical_state_bytes(bytes_per_shard),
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

        if not dist.is_initialized():
            raise ValidationError(
                "torch.distributed process group must be initialized before calling "
                "run_distributed_rank()."
            )
        my_rank = dist.get_rank(group=process_group)
        ws = dist.get_world_size(group=process_group)
        if my_rank < 0 or ws < 1:
            raise ValidationError("The calling process must belong to the process group.")
        device, device_module = _distributed_rank_device(torch, dist, process_group, device)

        # Coordinate admission before the first shard exchange. A rank may have
        # less available memory than its peers, so local rejection alone would
        # leave the other ranks entering collectives that cannot complete.
        error = None
        signature = None
        try:
            if rank is not None and rank != my_rank:
                raise ValidationError("rank does not match the calling process-group rank.")
            if world_size is not None and world_size != ws:
                raise ValidationError("world_size does not match the process group.")
            _require_unitary_circuit(circuit)
            n = circuit.num_qubits
            free_device_memory = None
            if device_module is not None:
                free_device_memory = _torch_free_device_memory(torch, device, device_module)
                if (
                    free_device_memory is None
                    and self.topology.max_memory_mb is None
                    and get_compute_kernel().policy.max_memory_mb is None
                ):
                    raise ValidationError(
                        "Specify max_memory_mb when the accelerator cannot report free memory."
                    )
            if ws != self.topology.total_ranks:
                raise ValidationError(
                    f"Topology expects total_ranks={self.topology.total_ranks}, but "
                    f"torch.distributed world_size={ws}."
                )
            node_bits, local_rank_bits, rank_bits, total_ranks, local_qubits = (
                self._validate_circuit_width(
                    n, distributed_rank=True, device_memory_bytes=free_device_memory, rank=my_rank
                )
            )
            tile_count = self.topology.rank_tile_counts[my_rank]
            self._validate_distributed_gate_workspace(
                circuit, local_qubits, device_memory_bytes=free_device_memory, tile_count=tile_count
            )
            local_dim = tile_count << local_qubits
            torch_dt = torch.complex128 if self.topology.dtype == "complex128" else torch.complex64
            np_dt = np.dtype(self.topology.dtype)
            resolved = _normalize_scalar_bindings(circuit, bindings)
            signature = _distributed_signature(circuit, resolved, self.topology, restore_order)
        except (
            ValidationError,
            ResourceError,
            ArithmeticError,
            ValueError,
            TypeError,
            RuntimeError,
        ) as exc:
            error = exc
        _collective_admit(dist, torch, error, signature, device, process_group)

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
        coalesced_swaps = 0

        active_ops = [op for op in circuit.operations if op.name != "barrier"]
        idx = 0
        while idx < len(active_ops):
            op = active_ops[idx]
            phys_wires = tuple(cur_l2p[q] for q in op.qubits)
            if self.topology.rank_tiles is not None:
                mat_np = self._eval_op_matrix(op, resolved, np_dt)
                mat_t = torch.as_tensor(
                    mat_np if mat_np.flags.writeable else np.array(mat_np, copy=True),
                    dtype=torch_dt,
                    device=device,
                )
                local_shard, ir, er, ib, eb = _distributed_apply_gate_tiles(
                    local_shard, mat_t, phys_wires, n, self.topology, process_group
                )
                intra_rounds += ir
                inter_rounds += er
                intra_bytes += ib
                inter_bytes += eb
                idx += 1
                continue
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
                            rank_nodes=self.topology.rank_nodes,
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
                    rank_nodes=self.topology.rank_nodes,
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
            else:
                mat_np = self._eval_op_matrix(op, resolved, np_dt)
                mat_t = torch.as_tensor(
                    mat_np if mat_np.flags.writeable else np.array(mat_np, copy=True),
                    dtype=torch_dt,
                    device=device,
                )
                local_shard, ir, er, ib, eb = _distributed_apply_gate_rank(
                    local_shard,
                    mat_t,
                    phys_wires,
                    n,
                    node_bits,
                    local_rank_bits,
                    group=process_group,
                    rank_nodes=self.topology.rank_nodes,
                    overlap=self.topology.overlap_communication,
                )
                intra_rounds += ir
                inter_rounds += er
                intra_bytes += ib
                inter_bytes += eb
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
                rank_nodes=self.topology.rank_nodes,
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
            node_rank_counts=self.topology.node_rank_counts,
            exchange_stats=stats,
            memory_per_rank_bytes=int(local_shard.numel() * local_shard.element_size()),
            rank_state_bytes=tuple(
                (count << local_qubits) * local_shard.element_size()
                for count in self.topology.rank_tile_counts
            ),
        )
        self.last_report = report
        return local_shard, report, cur_l2p

    def _validate_distributed_circuit_ops(
        self, circuit: Circuit, *, distributed_rank: bool = False
    ) -> None:
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        _, _, _, _, local_qubits = self._validate_circuit_width(
            n, distributed_rank=distributed_rank
        )
        self._validate_distributed_gate_workspace(
            circuit, local_qubits, tile_count=max(self.topology.rank_tile_counts)
        )

    def _validate_distributed_gate_workspace(
        self,
        circuit,
        local_qubits: int,
        *,
        device_memory_bytes: int | None = None,
        tile_count: int = 1,
    ) -> None:
        from ..compute.kernel import resolve_memory_budget_bytes

        max_arity = max(
            (len(op.qubits) for op in circuit.operations if op.name != "barrier"),
            default=0,
        )
        if max_arity == 0:
            return
        requested = self.topology.max_memory_mb
        if device_memory_bytes is not None:
            device_mb = device_memory_bytes / 2**20
            requested = device_mb if requested is None else min(requested, device_mb)
        budget = resolve_memory_budget_bytes(requested)
        itemsize = np.dtype(self.topology.dtype).itemsize
        # A rank-spanning block contraction retains input/output shards, a peer
        # receive buffer and reordered operands. Gate construction/transpose
        # can retain several 4**arity matrices; account for them as well.
        # Even a narrow gate can span ranks when coalescing is disabled or
        # the active layout places its wires on rank bits.
        shard_copies = 7 if self.topology.tile_bits else 4
        if self.topology.rank_tiles is not None:
            shard_copies = 16
        # With at least two rank bits in one gate, a second exchange can
        # retain a receive shard (and, for tiled routing, an assembly shard).
        if self.topology.overlap_communication and self.topology.tile_bits > 1 and max_arity > 1:
            shard_copies += 2 if self.topology.rank_tiles is not None else 1
        required = itemsize * (
            shard_copies * (tile_count << local_qubits) + 4 * (1 << (2 * max_arity))
        )
        if required > budget:
            raise ResourceError(
                "Distributed gate and shard workspace exceeds the per-rank memory budget."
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

        local_shard, report, cur_l2p = self.run_distributed_rank(
            circuit, bindings, process_group=process_group, device=device, restore_order=False
        )
        n = circuit.num_qubits
        obs_error = None
        signature = None
        try:
            is_single, expanded_obs = self._normalize_distributed_observables(observables, n)
            signature = hashlib.sha256(repr((is_single, expanded_obs)).encode()).digest()
        except (ValidationError, ValueError, TypeError) as exc:
            obs_error = exc
        _collective_admit(dist, torch, obs_error, signature, local_shard.device, process_group)
        if not expanded_obs:
            return np.empty(0, dtype=np.float64)

        rank_bits = self.topology.tile_bits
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

        intra_rounds = inter_rounds = intra_bytes = inter_bytes = 0
        total_ranks = self.topology.total_ranks
        local_rank_bits = rank_bits - (self.topology.node_bits or 0)
        if unique_words:
            local_vals = []
            for word in unique_words:
                phys_word = [word[cur_p2l[p]] for p in range(n)]
                if self.topology.rank_tiles is not None:
                    value, ir, er, ib, eb = _distributed_pauli_tiles(
                        local_shard, "".join(phys_word), self.topology, process_group
                    )
                    local_vals.append(value)
                    intra_rounds += ir
                    inter_rounds += er
                    intra_bytes += ib
                    inter_bytes += eb
                    continue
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
                    same = _xor_same_node_count(
                        rank_flip, total_ranks, local_rank_bits, self.topology.rank_nodes
                    )
                    shard_bytes = report.memory_per_rank_bytes
                    intra_rounds += int(same > 0)
                    inter_rounds += int(same < total_ranks)
                    intra_bytes += same * shard_bytes
                    inter_bytes += (total_ranks - same) * shard_bytes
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
        if unique_words:
            # Model a hierarchical reduce and broadcast of the real-valued
            # readouts; the actual process-group collective algorithm may differ.
            intra = total_ranks - self.topology.n_nodes
            inter = self.topology.n_nodes - 1
            intra_rounds += 2 * int(intra > 0)
            inter_rounds += 2 * int(inter > 0)
            intra_bytes += 2 * intra * len(unique_words) * 8
            inter_bytes += 2 * inter * len(unique_words) * 8
        self._merge_readout_stats(report, intra_rounds, inter_rounds, intra_bytes, inter_bytes)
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
        CUDA devices are available or `gloo` on CPU). Each worker holds its local
        contiguous shard; the convenience launcher collects shards on the caller.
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

        self._validate_distributed_circuit_ops(
            circuit, distributed_rank=self.topology.rank_tiles is not None
        )
        if observables is not None:
            self._normalize_distributed_observables(observables, circuit.num_qubits)

        world_size = self.topology.total_ranks
        if backend is None:
            backend_name = (
                "nccl"
                if dist.is_nccl_available()
                and torch.cuda.is_available()
                and torch.cuda.device_count() >= world_size
                else "gloo"
            )
        else:
            backend_name = str(backend)

        if backend_name == "nccl" and (
            not dist.is_nccl_available() or torch.cuda.device_count() < world_size
        ):
            raise ValidationError(
                "Local NCCL execution requires one visible CUDA device per rank and NCCL support."
            )

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])

        ctx_name = "fork" if hasattr(os, "fork") and backend_name == "gloo" else "spawn"
        ctx = mp.get_context(ctx_name)
        # start_processes propagates worker errors and terminates peers instead
        # of waiting indefinitely for blocked workers in sequential joins.
        with ctx.Manager() as mgr:
            ret_dict = mgr.dict()
            mp.start_processes(
                _distributed_spawn_worker,
                args=(
                    world_size,
                    port,
                    backend_name,
                    self.topology,
                    circuit,
                    observables,
                    bindings,
                    ret_dict,
                ),
                nprocs=world_size,
                join=True,
                start_method=ctx_name,
            )
            report = ret_dict["report"]
            self.last_report = report
            if observables is not None:
                return ret_dict["result"], report
            shards = [ret_dict[r] for r in range(world_size)]
        return shards, report
