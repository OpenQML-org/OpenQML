"""Differentiable density evolution with exact classical branch bookkeeping."""

import math
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

try:
    from . import _cpu_kernels
except ImportError:
    _cpu_kernels = None

from ..compute.kernel import (
    _array_backend,
    _broadcast_shape,
    _torch_compiling,
    compute_operation,
    get_compute_kernel,
    memory_budget,
    resolve_branch_limit,
)
from ..errors import ResourceError, ValidationError, _require_mapping
from ..ir.core import CHANNEL_GATES, UNITARY_GATES, _require_circuit, integer
from .planning import _record_plan


def _resource_check(circuit, max_qubits, max_memory_mb, batch_size=1, branches=1):
    _require_circuit(circuit)
    if max_qubits is not None:
        integer(max_qubits, "max_qubits", 1)
    budget = get_compute_kernel()._prepare_budget(max_memory_mb)
    capacity = budget.max_bytes >> (2 * circuit.num_qubits + 6)
    if max(1, batch_size) * branches > capacity or (
        max_qubits is not None and circuit.num_qubits > max_qubits
    ):
        raise ResourceError(
            "Density simulation exceeds the qubit/working-memory budget (4**n per branch)."
        )


def _planning_limit(circuit, max_qubits, max_memory_mb, batch_size=1, max_branches=None):
    """Bound metadata enumeration by memory before allocating branch-key sets."""
    max_branches = resolve_branch_limit(max_branches, max_memory_mb)
    _resource_check(circuit, max_qubits, max_memory_mb, batch_size)
    budget = get_compute_kernel()._prepare_budget(max_memory_mb)
    capacity = (budget.max_bytes // (64 * max(1, batch_size))) >> (2 * circuit.num_qubits)
    return max(1, min(max_branches, capacity))


def _probability(value, ops):
    p = ops.array(value, real_value=True)
    valid = ops.xp.isfinite(p) & (p >= 0) & (p <= 1)
    return ops.check(p, valid, "Channel probability must lie in [0, 1].")


def _validate_channel_inputs(circuit, bindings=None, ops=None):
    from .dense import _TensorOps

    ops = _TensorOps() if ops is None else ops
    marker = 0
    for op in circuit._unique_operations():
        if op.name in CHANNEL_GATES and op.params:
            probability = op.params[0]
            if bindings is not None or not probability.parameters:
                value = _probability(
                    probability.evaluate({} if bindings is None else bindings), ops
                )
                marker = marker + value * 0
    return marker


def channel_kraus(op, bindings=None):
    """Bound, q0-MSB Kraus operators for SDK export; named probabilities are canonical."""
    if op.name not in CHANNEL_GATES | {"reset"}:
        raise ValidationError(f"Operation {op.name!r} has no Kraus channel representation.")
    if op.name == "kraus":
        return tuple(np.asarray(matrix, dtype=complex) for matrix in op.kraus)
    if op.name == "reset":
        return (np.array([[1, 0], [0, 0]], complex), np.array([[0, 1], [0, 0]], complex))
    from .dense import _X, _Y, _Z, _TensorOps

    p = float(_probability(op.params[0].evaluate(bindings or {}), _TensorOps()))
    if op.name == "amplitude_damping":
        return (
            np.diag([1, np.sqrt(1 - p)]).astype(complex),
            np.array([[0, np.sqrt(p)], [0, 0]], complex),
        )
    if op.name == "phase_damping":
        return (
            np.diag([1, np.sqrt(1 - p)]).astype(complex),
            np.diag([0, np.sqrt(p)]).astype(complex),
        )
    paulis = {"bit_flip": (_X,), "phase_flip": (_Z,), "depolarizing": (_X, _Y, _Z)}[op.name]
    return (np.sqrt(1 - p) * np.eye(2, dtype=complex),) + tuple(
        np.sqrt(p / len(paulis)) * a for a in paulis
    )


_SUPEROP_TILE = 16_384
_SUPEROP_DIRECT_LIMIT = 32_768
_EYE4_C128 = np.eye(4, dtype=np.complex128)
_RESET_SUPEROP = np.array(
    [[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.complex128
)
_DEPHASE_SUPEROP = np.diag([1.0, 0.0, 0.0, 1.0]).astype(np.complex128)


def _superop_1q_unitary_np(matrix):
    """Build 4x4 superoperator U kron U* for a 1-qubit unitary matrix."""
    u = np.asarray(matrix, dtype=np.complex128)
    return np.ascontiguousarray(np.kron(u, u.conj()))


def _superop_1q_kraus_np(kraus):
    """Build 4x4 superoperator sum_k K_k kron K_k* for 1-qubit Kraus operators."""
    out = np.zeros((4, 4), dtype=np.complex128)
    for k in kraus:
        km = np.asarray(k, dtype=np.complex128)
        out += np.kron(km, km.conj())
    return out


def _superop_1q_channel_np(name, p_val):
    """Build exact 4x4 superoperator for a named 1-qubit channel with scalar p."""
    if name == "depolarizing":
        a = 1.0 - (2.0 / 3.0) * p_val
        b = (2.0 / 3.0) * p_val
        c = 1.0 - (4.0 / 3.0) * p_val
        return np.array(
            [[a, 0.0, 0.0, b], [0.0, c, 0.0, 0.0], [0.0, 0.0, c, 0.0], [b, 0.0, 0.0, a]],
            dtype=np.complex128,
        )
    if name == "amplitude_damping":
        s = math.sqrt(max(0.0, 1.0 - p_val))
        return np.array(
            [
                [1.0, 0.0, 0.0, p_val],
                [0.0, s, 0.0, 0.0],
                [0.0, 0.0, s, 0.0],
                [0.0, 0.0, 0.0, 1.0 - p_val],
            ],
            dtype=np.complex128,
        )
    if name == "phase_damping":
        s = math.sqrt(max(0.0, 1.0 - p_val))
        return np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, s, 0.0, 0.0], [0.0, 0.0, s, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.complex128,
        )
    if name == "bit_flip":
        a = 1.0 - p_val
        return np.array(
            [
                [a, 0.0, 0.0, p_val],
                [0.0, a, p_val, 0.0],
                [0.0, p_val, a, 0.0],
                [p_val, 0.0, 0.0, a],
            ],
            dtype=np.complex128,
        )
    if name == "phase_flip":
        c = 1.0 - 2.0 * p_val
        return np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, c, 0.0, 0.0], [0.0, 0.0, c, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.complex128,
        )
    if name == "reset":
        return _RESET_SUPEROP
    raise ValidationError(f"Unsupported 1-qubit channel {name!r}.")


def _apply_superop_1q_1d(rho, superop, q, n, scratch=None):
    """Apply a 4x4 superoperator in-place to a contiguous 1D complex128 density vector."""
    s = superop
    if (
        s[0, 1] == 0.0
        and s[0, 2] == 0.0
        and s[1, 0] == 0.0
        and s[1, 2] == 0.0
        and s[1, 3] == 0.0
        and s[2, 0] == 0.0
        and s[2, 1] == 0.0
        and s[2, 3] == 0.0
        and s[3, 1] == 0.0
        and s[3, 2] == 0.0
    ):
        # Diagonal or population-mixing + coherence-scaling superoperator (zero full-state allocs).
        s00, s03, s30, s33 = s[0, 0], s[0, 3], s[3, 0], s[3, 3]
        d1, d2 = s[1, 1], s[2, 2]
        if s03 == 0.0 and s30 == 0.0 and s00 == 1.0 and d1 == 1.0 and d2 == 1.0 and s33 == 1.0:
            return rho
        left = 1 << q
        mid = 1 << (n - 1)
        right = 1 << (n - 1 - q)
        v = rho.reshape(left, 2, mid, 2, right)
        if d1 != 1.0:
            v[:, 0, :, 1, :] *= d1
        if d2 != 1.0:
            v[:, 1, :, 0, :] *= d2
        if s03 == 0.0 and s30 == 0.0:
            if s00 != 1.0:
                v[:, 0, :, 0, :] *= s00
            if s33 != 1.0:
                v[:, 1, :, 1, :] *= s33
            return rho
        v00 = v[:, 0, :, 0, :]
        v11 = v[:, 1, :, 1, :]
        if s30 == 0.0:
            if s00 != 1.0:
                v00 *= s00
            if s03 != 0.0:
                if s03 == 1.0:
                    v00 += v11
                else:
                    v00 += s03 * v11
            if s33 != 1.0:
                v11 *= s33
            return rho
        tmp = v00.copy()
        np.multiply(tmp, s00, out=v00)
        v00 += s03 * v11
        v11 *= s33
        v11 += s30 * tmp
        return rho

    left = 1 << q
    mid = 1 << (n - 1)
    right = 1 << (n - 1 - q)
    n_elems = left * mid * right
    v = rho.reshape(left, 2, mid, 2, right)

    if n_elems <= _SUPEROP_DIRECT_LIMIT:
        key = ("1q_full", n_elems)
        pair = scratch.get(key) if scratch is not None else None
        if pair is None:
            buf = np.empty((4, n_elems), dtype=np.complex128)
            obuf = np.empty((4, n_elems), dtype=np.complex128)
            if scratch is not None:
                scratch[key] = (buf, obuf)
        else:
            buf, obuf = pair
        b = buf.reshape(4, left, mid, right)
        np.copyto(b[0], v[:, 0, :, 0, :])
        np.copyto(b[1], v[:, 0, :, 1, :])
        np.copyto(b[2], v[:, 1, :, 0, :])
        np.copyto(b[3], v[:, 1, :, 1, :])
        np.matmul(s, buf, out=obuf)
        ob = obuf.reshape(4, left, mid, right)
        np.copyto(v[:, 0, :, 0, :], ob[0])
        np.copyto(v[:, 0, :, 1, :], ob[1])
        np.copyto(v[:, 1, :, 0, :], ob[2])
        np.copyto(v[:, 1, :, 1, :], ob[3])
        return rho

    # Cache-resident tiled contiguous BLAS GEMM for large density matrices (n >= 9).
    tile = _SUPEROP_TILE
    mr = mid * right
    if mr <= tile:
        step = max(1, tile // mr)
        cap = min(step, left) * mr
        key = ("1q_tile", cap)
        pair = scratch.get(key) if scratch is not None else None
        if pair is None:
            buf = np.empty((4, cap), dtype=np.complex128)
            obuf = np.empty((4, cap), dtype=np.complex128)
            if scratch is not None:
                scratch[key] = (buf, obuf)
        else:
            buf, obuf = pair
        for l0 in range(0, left, step):
            l1 = min(left, l0 + step)
            cnt = (l1 - l0) * mr
            b = buf[:, :cnt].reshape(4, l1 - l0, mid, right)
            ob = obuf[:, :cnt].reshape(4, l1 - l0, mid, right)
            sl = v[l0:l1]
            np.copyto(b[0], sl[:, 0, :, 0, :])
            np.copyto(b[1], sl[:, 0, :, 1, :])
            np.copyto(b[2], sl[:, 1, :, 0, :])
            np.copyto(b[3], sl[:, 1, :, 1, :])
            np.matmul(s, buf[:, :cnt], out=obuf[:, :cnt])
            np.copyto(sl[:, 0, :, 0, :], ob[0])
            np.copyto(sl[:, 0, :, 1, :], ob[1])
            np.copyto(sl[:, 1, :, 0, :], ob[2])
            np.copyto(sl[:, 1, :, 1, :], ob[3])
        return rho

    step = max(1, tile // right)
    cap = min(step, mid) * right
    key = ("1q_tile", cap)
    pair = scratch.get(key) if scratch is not None else None
    if pair is None:
        buf = np.empty((4, cap), dtype=np.complex128)
        obuf = np.empty((4, cap), dtype=np.complex128)
        if scratch is not None:
            scratch[key] = (buf, obuf)
    else:
        buf, obuf = pair
    for l_idx in range(left):
        vl = v[l_idx]
        for m0 in range(0, mid, step):
            m1 = min(mid, m0 + step)
            cnt = (m1 - m0) * right
            b = buf[:, :cnt].reshape(4, m1 - m0, right)
            ob = obuf[:, :cnt].reshape(4, m1 - m0, right)
            np.copyto(b[0], vl[0, m0:m1, 0, :])
            np.copyto(b[1], vl[0, m0:m1, 1, :])
            np.copyto(b[2], vl[1, m0:m1, 0, :])
            np.copyto(b[3], vl[1, m0:m1, 1, :])
            np.matmul(s, buf[:, :cnt], out=obuf[:, :cnt])
            np.copyto(vl[0, m0:m1, 0, :], ob[0])
            np.copyto(vl[0, m0:m1, 1, :], ob[1])
            np.copyto(vl[1, m0:m1, 0, :], ob[2])
            np.copyto(vl[1, m0:m1, 1, :], ob[3])
    return rho


def _apply_superop_1q_numpy(rho, superop, q, n, *, inplace=False, scratch=None):
    """Apply a 4x4 superoperator to a NumPy complex128 density array (1D or batched)."""
    if (
        inplace
        and rho.flags.writeable
        and rho.flags.c_contiguous
        and rho.dtype == np.dtype("complex128")
    ):
        out = rho
    else:
        out = np.array(rho, dtype=np.complex128, copy=True, order="C")
    s = np.ascontiguousarray(superop, dtype=np.complex128)
    if out.ndim == 1:
        return _apply_superop_1q_1d(out, s, q, n, scratch=scratch)
    dim2 = 1 << (2 * n)
    for row in out.reshape(-1, dim2):
        _apply_superop_1q_1d(row, s, q, n, scratch=scratch)
    return out


def _apply_cx_1d(rho, ctrl, targ, n):
    """Apply CX(ctrl, targ) in-place on ket and bra of a 1D complex128 density vector."""
    dim = 1 << n
    if ctrl < targ:
        mid = 1 << (targ - ctrl - 1)
        right = 1 << (n - 1 - targ)
        vk = rho.reshape(1 << ctrl, 2, mid, 2, right * dim)
        s0, s1 = vk[:, 1, :, 0, :], vk[:, 1, :, 1, :]
        tmp = s0.copy()
        np.copyto(s0, s1)
        np.copyto(s1, tmp)
        vb = rho.reshape(dim << ctrl, 2, mid, 2, right)
        b0, b1 = vb[:, 1, :, 0, :], vb[:, 1, :, 1, :]
        tmp = b0.copy()
        np.copyto(b0, b1)
        np.copyto(b1, tmp)
    else:
        mid = 1 << (ctrl - targ - 1)
        right = 1 << (n - 1 - ctrl)
        vk = rho.reshape(1 << targ, 2, mid, 2, right * dim)
        s0, s1 = vk[:, 0, :, 1, :], vk[:, 1, :, 1, :]
        tmp = s0.copy()
        np.copyto(s0, s1)
        np.copyto(s1, tmp)
        vb = rho.reshape(dim << targ, 2, mid, 2, right)
        b0, b1 = vb[:, 0, :, 1, :], vb[:, 1, :, 1, :]
        tmp = b0.copy()
        np.copyto(b0, b1)
        np.copyto(b1, tmp)
    return rho


def _apply_cz_1d(rho, q0, q1, n):
    """Apply CZ(q0, q1) in-place with zero allocations."""
    if q0 > q1:
        q0, q1 = q1, q0
    dim = 1 << n
    mid = 1 << (q1 - q0 - 1)
    right = 1 << (n - 1 - q1)
    vk = rho.reshape(1 << q0, 2, mid, 2, right * dim)
    vk[:, 1, :, 1, :] *= -1.0
    vb = rho.reshape(dim << q0, 2, mid, 2, right)
    vb[:, 1, :, 1, :] *= -1.0
    return rho


def _apply_swap_1d(rho, q0, q1, n):
    """Apply SWAP(q0, q1) in-place on ket and bra."""
    if q0 > q1:
        q0, q1 = q1, q0
    dim = 1 << n
    mid = 1 << (q1 - q0 - 1)
    right = 1 << (n - 1 - q1)
    vk = rho.reshape(1 << q0, 2, mid, 2, right * dim)
    s0, s1 = vk[:, 0, :, 1, :], vk[:, 1, :, 0, :]
    tmp = s0.copy()
    np.copyto(s0, s1)
    np.copyto(s1, tmp)
    vb = rho.reshape(dim << q0, 2, mid, 2, right)
    b0, b1 = vb[:, 0, :, 1, :], vb[:, 1, :, 0, :]
    tmp = b0.copy()
    np.copyto(b0, b1)
    np.copyto(b1, tmp)
    return rho


def _apply_unitary_2q_1d(rho, u_mat, q0, q1, n, scratch=None):
    """Apply a general 2-qubit unitary U on ket and U* on bra via contiguous BLAS GEMM."""
    dim = 1 << n
    if q0 > q1:
        u = np.ascontiguousarray(
            np.asarray(u_mat, dtype=np.complex128)
            .reshape(2, 2, 2, 2)
            .transpose(1, 0, 3, 2)
            .reshape(4, 4)
        )
        q0, q1 = q1, q0
    else:
        u = np.ascontiguousarray(u_mat, dtype=np.complex128)
    uc = np.ascontiguousarray(u.conj())
    left = 1 << q0
    mid = 1 << (q1 - q0 - 1)
    right = 1 << (n - 1 - q1)

    if mid == 1:
        key = ("2q_tmp", rho.size)
        tmp = scratch.get(key) if scratch is not None else None
        if tmp is None:
            tmp = np.empty_like(rho)
            if scratch is not None:
                scratch[key] = tmp
        if left == 1:
            np.matmul(u, rho.reshape(4, right * dim), out=tmp.reshape(4, right * dim))
        else:
            np.matmul(
                u[None, :, :],
                rho.reshape(left, 4, right * dim),
                out=tmp.reshape(left, 4, right * dim),
            )
        if right == 1:
            np.matmul(
                tmp.reshape(dim * left, 4),
                np.ascontiguousarray(uc.T),
                out=rho.reshape(dim * left, 4),
            )
        else:
            np.matmul(
                uc[None, :, :],
                tmp.reshape(dim * left, 4, right),
                out=rho.reshape(dim * left, 4, right),
            )
        return rho

    n_elems = left * mid * right * dim
    key = ("2q_buf", n_elems)
    pair = scratch.get(key) if scratch is not None else None
    if pair is None:
        buf = np.empty((4, n_elems), dtype=np.complex128)
        obuf = np.empty((4, n_elems), dtype=np.complex128)
        if scratch is not None:
            scratch[key] = (buf, obuf)
    else:
        buf, obuf = pair
    # Ket pass: (left, 2, mid, 2, right * dim)
    vk = rho.reshape(left, 2, mid, 2, right * dim)
    bk = buf.reshape(4, left, mid, right * dim)
    np.copyto(bk[0], vk[:, 0, :, 0, :])
    np.copyto(bk[1], vk[:, 0, :, 1, :])
    np.copyto(bk[2], vk[:, 1, :, 0, :])
    np.copyto(bk[3], vk[:, 1, :, 1, :])
    np.matmul(u, buf, out=obuf)
    obk = obuf.reshape(4, left, mid, right * dim)
    np.copyto(vk[:, 0, :, 0, :], obk[0])
    np.copyto(vk[:, 0, :, 1, :], obk[1])
    np.copyto(vk[:, 1, :, 0, :], obk[2])
    np.copyto(vk[:, 1, :, 1, :], obk[3])
    # Bra pass: (dim * left, 2, mid, 2, right)
    vb = rho.reshape(dim * left, 2, mid, 2, right)
    bb = buf.reshape(4, dim * left, mid, right)
    np.copyto(bb[0], vb[:, 0, :, 0, :])
    np.copyto(bb[1], vb[:, 0, :, 1, :])
    np.copyto(bb[2], vb[:, 1, :, 0, :])
    np.copyto(bb[3], vb[:, 1, :, 1, :])
    np.matmul(uc, buf, out=obuf)
    obb = obuf.reshape(4, dim * left, mid, right)
    np.copyto(vb[:, 0, :, 0, :], obb[0])
    np.copyto(vb[:, 0, :, 1, :], obb[1])
    np.copyto(vb[:, 1, :, 0, :], obb[2])
    np.copyto(vb[:, 1, :, 1, :], obb[3])
    return rho


def _apply_unitary_2q_numpy(rho, name, u_mat, qubits, n, *, inplace=False, scratch=None):
    """Apply a 2-qubit unitary gate to a NumPy complex128 density array."""
    if (
        inplace
        and rho.flags.writeable
        and rho.flags.c_contiguous
        and rho.dtype == np.dtype("complex128")
    ):
        out = rho
    else:
        out = np.array(rho, dtype=np.complex128, copy=True, order="C")
    q0, q1 = qubits
    dim2 = 1 << (2 * n)
    rows = (out,) if out.ndim == 1 else out.reshape(-1, dim2)
    if name == "cx":
        for row in rows:
            _apply_cx_1d(row, q0, q1, n)
    elif name == "cz":
        for row in rows:
            _apply_cz_1d(row, q0, q1, n)
    elif name == "swap":
        for row in rows:
            _apply_swap_1d(row, q0, q1, n)
    else:
        for row in rows:
            _apply_unitary_2q_1d(row, u_mat, q0, q1, n, scratch=scratch)
    return out


def _apply_depolarizing_2q_1d(rho, q0, q1, p_val, n):
    """Apply 2-qubit depolarizing channel in O(4^n) via partial trace."""
    if p_val == 0.0:
        return rho
    if q0 > q1:
        q0, q1 = q1, q0
    left = 1 << q0
    mid = 1 << (q1 - q0 - 1)
    right = 1 << (n - 1 - q1)
    v = rho.reshape(left, 2, mid, 2, right * left, 2, mid, 2, right)
    tr = (
        v[:, 0, :, 0, :, 0, :, 0, :]
        + v[:, 0, :, 1, :, 0, :, 1, :]
        + v[:, 1, :, 0, :, 1, :, 0, :]
        + v[:, 1, :, 1, :, 1, :, 1, :]
    )
    rho *= 1.0 - (16.0 / 15.0) * p_val
    tr *= (4.0 / 15.0) * p_val
    v[:, 0, :, 0, :, 0, :, 0, :] += tr
    v[:, 0, :, 1, :, 0, :, 1, :] += tr
    v[:, 1, :, 0, :, 1, :, 0, :] += tr
    v[:, 1, :, 1, :, 1, :, 1, :] += tr
    return rho


def _apply_superop_2q_1d(rho, superop16, q0, q1, n):
    """Apply a 16x16 superoperator in one contiguous BLAS GEMM pass."""
    left = 1 << q0
    mid = 1 << (q1 - q0 - 1)
    right = 1 << (n - 1 - q1)
    n_elems = 1 << (2 * n - 4)
    v = rho.reshape(left, 2, mid, 2, right * left, 2, mid, 2, right)
    buf = np.empty((16, n_elems), dtype=np.complex128)
    b = buf.reshape(2, 2, 2, 2, left, mid, right * left, mid, right)
    for k0 in (0, 1):
        for k1 in (0, 1):
            for b0 in (0, 1):
                for b1 in (0, 1):
                    np.copyto(b[k0, k1, b0, b1], v[:, k0, :, k1, :, b0, :, b1, :])
    obuf = np.matmul(superop16, buf)
    ob = obuf.reshape(2, 2, 2, 2, left, mid, right * left, mid, right)
    for k0 in (0, 1):
        for k1 in (0, 1):
            for b0 in (0, 1):
                for b1 in (0, 1):
                    np.copyto(v[:, k0, :, k1, :, b0, :, b1, :], ob[k0, k1, b0, b1])
    return rho


def _conjugate(rho, matrix, qubits, n, ops):
    from .dense import _apply_matrix

    if (
        ops.backend == "numpy"
        and rho.dtype == np.dtype("complex128")
        and isinstance(matrix, np.ndarray)
        and matrix.dtype == np.dtype("complex128")
        and matrix.ndim == 2
        and rho.ndim >= 1
    ):
        if len(qubits) == 1:
            return _apply_superop_1q_numpy(
                rho, _superop_1q_unitary_np(matrix), qubits[0], n, inplace=False
            )
        if len(qubits) == 2:
            return _apply_unitary_2q_numpy(rho, None, matrix, qubits, n, inplace=False)
    left = _apply_matrix(rho, matrix, qubits, 2 * n, ops)
    return _apply_matrix(left, ops.conj(matrix), tuple(q + n for q in qubits), 2 * n, ops)


def _damping_coherence(p, xp):
    # Use zero for the singular coherence slope at complete damping.
    remaining = 1 - p
    positive = remaining > 0
    return xp.where(positive, xp.sqrt(xp.where(positive, remaining, 1)), 0)


_PAULI_1Q = (
    np.array([[1, 0], [0, 1]], dtype=np.complex128),
    np.array([[0, 1], [1, 0]], dtype=np.complex128),
    np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    np.array([[1, 0], [0, -1]], dtype=np.complex128),
)
_PAULI_2Q_NON_ID = tuple(
    np.kron(_PAULI_1Q[a], _PAULI_1Q[b]) for a in range(4) for b in range(4) if (a != 0 or b != 0)
)


def _match_depolarizing_2q_kraus(kraus):
    if len(kraus) != 16:
        return None
    k0 = np.asarray(kraus[0], dtype=np.complex128)
    if k0.shape != (4, 4):
        return None
    s0 = float(np.real(k0[0, 0]))
    if s0 < 0.0 or s0 > 1.0 + 1e-12:
        return None
    if not np.allclose(k0, s0 * np.eye(4, dtype=np.complex128), atol=1e-11):
        return None
    p_val = 1.0 - s0 * s0
    if p_val < 0.0 or p_val > 1.0 + 1e-12:
        return None
    p_val = min(max(p_val, 0.0), 1.0)
    if p_val <= 1e-15:
        for kj in kraus[1:]:
            if float(np.max(np.abs(kj))) > 1e-11:
                return None
        return 0.0
    scale = math.sqrt(p_val / 15.0)
    seen = 0
    for kj in kraus[1:]:
        arr = np.asarray(kj, dtype=np.complex128)
        if arr.shape != (4, 4):
            return None
        matched = -1
        for idx, pauli in enumerate(_PAULI_2Q_NON_ID):
            ov = np.vdot(pauli, arr) / (4.0 * scale)
            if abs(abs(ov) - 1.0) < 1e-10 and np.allclose(arr, ov * scale * pauli, atol=1e-10):
                matched = idx
                break
        if matched < 0 or (seen & (1 << matched)):
            return None
        seen |= 1 << matched
    return p_val if seen == (1 << 15) - 1 else None


def _match_gad_1q_kraus(kraus):
    if len(kraus) != 4:
        return None
    mats = [np.asarray(k, dtype=np.complex128) for k in kraus]
    if any(m.shape != (2, 2) for m in mats):
        return None
    for m in mats:
        has_diag = abs(m[0, 0]) > 1e-12 or abs(m[1, 1]) > 1e-12
        has_01 = abs(m[0, 1]) > 1e-12
        has_10 = abs(m[1, 0]) > 1e-12
        if (has_diag and (has_01 or has_10)) or (has_01 and has_10):
            return None
    if abs(sum(m[0, 1] * np.conj(m[1, 0]) for m in mats)) > 1e-11:
        return None
    c00 = sum(float(abs(m[0, 0]) ** 2) for m in mats)
    c01 = sum(float(abs(m[0, 1]) ** 2) for m in mats)
    c10 = sum(float(abs(m[1, 0]) ** 2) for m in mats)
    c11 = sum(float(abs(m[1, 1]) ** 2) for m in mats)
    off = sum(m[0, 0] * np.conj(m[1, 1]) for m in mats)
    if abs(off.imag) > 1e-11 or off.real < -1e-11:
        return None
    off_r = min(max(float(off.real), 0.0), 1.0)
    gamma = min(max(1.0 - off_r * off_r, 0.0), 1.0)
    if gamma <= 1e-12:
        if abs(c00 - 1.0) < 1e-11 and abs(c11 - 1.0) < 1e-11 and c01 < 1e-11 and c10 < 1e-11:
            return (0.0, 0.0)
        return None
    p_excited = min(max(c10 / gamma, 0.0), 1.0)
    if (
        abs(c00 - (1.0 - gamma * p_excited)) < 1e-10
        and abs(c01 - gamma * (1.0 - p_excited)) < 1e-10
        and abs(c10 - gamma * p_excited) < 1e-10
        and abs(c11 - (1.0 - gamma * (1.0 - p_excited))) < 1e-10
    ):
        return (gamma, p_excited)
    return None


def state_fidelity_batch(states, rho):
    """Compute <psi_b | rho | psi_b> for a batch of statevectors (B, D) and density
    matrix (D, D).
    """
    s_arr = np.ascontiguousarray(states, dtype=np.complex128)
    r_arr = np.ascontiguousarray(rho, dtype=np.complex128)
    if (
        _cpu_kernels is not None
        and hasattr(_cpu_kernels, "state_density_fidelity_batch")
        and s_arr.ndim == 2
        and r_arr.ndim == 2
        and s_arr.shape[1] >= 2
        and r_arr.shape == (s_arr.shape[1], s_arr.shape[1])
    ):
        out = np.empty(s_arr.shape[0], dtype=np.float64)
        _cpu_kernels.state_density_fidelity_batch(s_arr, r_arr, out, False)
        return out
    return np.real(np.einsum("bi,ij,bj->b", s_arr.conj(), r_arr, s_arr))


def _apply_channel(rho, op, bindings, n, ops, *, inplace=False, scratch=None):
    from .dense import _apply_matrix

    if op.name == "kraus":
        if ops.backend == "numpy" and rho.dtype == np.dtype("complex128") and rho.ndim >= 1:
            dim = 1 << n
            if len(op.qubits) == 1:
                if _cpu_kernels is not None and hasattr(
                    _cpu_kernels, "apply_generalized_amplitude_damping_density_1q"
                ):
                    gad = _match_gad_1q_kraus(op.kraus)
                    if gad is not None:
                        gamma_v, p_exc = gad
                        b0 = n - 1 - op.qubits[0]
                        out = (
                            rho
                            if (inplace and rho.flags.writeable and rho.flags.c_contiguous)
                            else np.array(rho, dtype=np.complex128, copy=True, order="C")
                        )
                        if out.ndim == 1:
                            _cpu_kernels.apply_generalized_amplitude_damping_density_1q(
                                out.reshape(dim, dim), b0, gamma_v, p_exc, True
                            )
                        else:
                            for row in out.reshape(-1, dim, dim):
                                _cpu_kernels.apply_generalized_amplitude_damping_density_1q(
                                    row, b0, gamma_v, p_exc, True
                                )
                        return out
                return _apply_superop_1q_numpy(
                    rho,
                    _superop_1q_kraus_np(op.kraus),
                    op.qubits[0],
                    n,
                    inplace=inplace,
                    scratch=scratch,
                )
            if len(op.qubits) == 2:
                p_dep2 = _match_depolarizing_2q_kraus(op.kraus)
                if p_dep2 is not None:
                    out = (
                        rho
                        if (inplace and rho.flags.writeable and rho.flags.c_contiguous)
                        else np.array(rho, dtype=np.complex128, copy=True, order="C")
                    )
                    if _cpu_kernels is not None and hasattr(
                        _cpu_kernels, "apply_depolarizing_density_2q"
                    ):
                        b0 = n - 1 - op.qubits[0]
                        b1 = n - 1 - op.qubits[1]
                        if out.ndim == 1:
                            _cpu_kernels.apply_depolarizing_density_2q(
                                out.reshape(dim, dim), b0, b1, p_dep2, True
                            )
                        else:
                            for row in out.reshape(-1, dim, dim):
                                _cpu_kernels.apply_depolarizing_density_2q(
                                    row, b0, b1, p_dep2, True
                                )
                        return out
                    dim2 = 1 << (2 * n)
                    rows = (out,) if out.ndim == 1 else out.reshape(-1, dim2)
                    for row in rows:
                        _apply_depolarizing_2q_1d(row, op.qubits[0], op.qubits[1], p_dep2, n)
                    return out
                if len(op.kraus) >= 3:
                    q0, q1 = op.qubits
                    swap = q0 > q1
                    if swap:
                        q0, q1 = q1, q0
                    superop16 = np.zeros((16, 16), dtype=np.complex128)
                    for k in op.kraus:
                        km = np.asarray(k, dtype=np.complex128)
                        if swap:
                            km = km.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
                        superop16 += np.kron(km, km.conj())
                    out = (
                        rho
                        if (inplace and rho.flags.writeable and rho.flags.c_contiguous)
                        else np.array(rho, dtype=np.complex128, copy=True, order="C")
                    )
                    dim2 = 1 << (2 * n)
                    rows = (out,) if out.ndim == 1 else out.reshape(-1, dim2)
                    for row in rows:
                        _apply_superop_2q_1d(row, superop16, q0, q1, n)
                    return out
        result = rho * 0
        for matrix in op.kraus:
            result = result + _conjugate(rho, ops.array(matrix), op.qubits, n, ops)
        return result
    if op.name == "reset":
        if ops.backend == "numpy" and rho.dtype == np.dtype("complex128") and rho.ndim >= 1:
            return _apply_superop_1q_numpy(
                rho, _RESET_SUPEROP, op.qubits[0], n, inplace=inplace, scratch=scratch
            )
        matrix = ops.array([[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        return _apply_matrix(rho, matrix, (op.qubits[0], n + op.qubits[0]), 2 * n, ops)
    probability = op.params[0].evaluate(bindings)
    p = _probability(probability, ops)
    if (
        (ops.backend != "torch" or not _torch_compiling())
        and len(op.qubits) == 1
        and op.name
        in {"depolarizing", "amplitude_damping", "phase_damping", "bit_flip", "phase_flip"}
        and rho.ndim >= 1
        and p.ndim == 0
    ):
        bit_shift = n - 1 - op.qubits[0]
        if ops.backend == "numpy" and rho.dtype == np.dtype("complex128"):
            if _cpu_kernels is not None:
                fn_name = f"apply_{op.name}_density_1q"
                c_fn = getattr(_cpu_kernels, fn_name, None)
                if c_fn is not None:
                    dim = 1 << n
                    out = (
                        rho
                        if (inplace and rho.flags.writeable and rho.flags.c_contiguous)
                        else np.array(rho, dtype=np.complex128, copy=True, order="C")
                    )
                    p_val = float(p)
                    if out.ndim == 1:
                        c_fn(out.reshape(dim, dim), bit_shift, p_val, True)
                    else:
                        for row in out.reshape(-1, dim, dim):
                            c_fn(row, bit_shift, p_val, True)
                    return out
            return _apply_superop_1q_numpy(
                rho,
                _superop_1q_channel_np(op.name, float(p)),
                op.qubits[0],
                n,
                inplace=inplace,
                scratch=scratch,
            )
        elif (
            ops.backend == "torch"
            and rho.ndim == 1
            and op.name in {"depolarizing", "amplitude_damping", "phase_damping"}
            and rho.is_cuda
            and not ops.xp.is_grad_enabled()
            and isinstance(probability, (float, int))
        ):
            from ._device_ops import apply_device_density_channel

            dev_out = apply_device_density_channel(rho, op.name, bit_shift, probability, n)
            if dev_out is not None:
                return dev_out
    if op.name in {"amplitude_damping", "phase_damping"}:
        s = _damping_coherence(p, ops.xp)
        if op.name == "amplitude_damping":
            matrix = ops.matrix([[1, 0, 0, p], [0, s, 0, 0], [0, 0, s, 0], [0, 0, 0, 1 - p]])
        else:
            matrix = ops.matrix([[1, 0, 0, 0], [0, s, 0, 0], [0, 0, s, 0], [0, 0, 0, 1]])
        return _apply_matrix(rho, matrix, (op.qubits[0], n + op.qubits[0]), 2 * n, ops)
    if op.name == "depolarizing":
        a = 1 - (2.0 / 3.0) * p
        b = (2.0 / 3.0) * p
        c = 1 - (4.0 / 3.0) * p
        matrix = ops.matrix([[a, 0, 0, b], [0, c, 0, 0], [0, 0, c, 0], [b, 0, 0, a]])
    elif op.name == "bit_flip":
        a = 1 - p
        matrix = ops.matrix([[a, 0, 0, p], [0, a, p, 0], [0, p, a, 0], [p, 0, 0, a]])
    else:
        c = 1 - 2 * p
        matrix = ops.matrix([[1, 0, 0, 0], [0, c, 0, 0], [0, 0, c, 0], [0, 0, 0, 1]])
    return _apply_matrix(rho, matrix, (op.qubits[0], n + op.qubits[0]), 2 * n, ops)


def _forget(states, live):
    output = {}
    for key, rho in states.items():
        target = key & live
        output[target] = output[target] + rho if target in output else rho
    return output


def _map_states(states, function, ops):
    if len(states) == 1:
        key, rho = next(iter(states.items()))
        return {key: function(rho)}
    keys = tuple(states)
    values = tuple(states.values())
    stacked = (
        ops.xp.stack(values, dim=0) if ops.backend == "torch" else ops.xp.stack(values, axis=0)
    )
    result = function(stacked)
    return {key: result[i] for i, key in enumerate(keys)}


def _evolve(circuit, states, bindings, ops, records, *, _owned=False):
    """Trampoline nested blocks so parent call stacks cannot retain density buffers."""
    if ops.backend == "numpy" and not _owned:
        states = {
            key: np.array(rho, dtype=np.complex128, copy=True, order="C")
            if isinstance(rho, np.ndarray) and rho.dtype == np.dtype("complex128")
            else rho
            for key, rho in states.items()
        }
    scratch = {} if ops.backend == "numpy" else None
    stack = [_evolve_steps(circuit, states, bindings, ops, records, scratch=scratch)]
    del states
    value = None
    while stack:
        try:
            task = stack[-1].send(value)
        except StopIteration as completed:
            value = completed.value
            stack.pop()
        else:
            value = None
            body, branch, plan = task
            stack.append(_evolve_steps(body, branch, bindings, ops, plan, scratch=scratch))
            # CPython 3.10 retains evaluated call arguments until the callee
            # returns. Yielding tasks avoids one retained input per nesting level.
            del task, branch
    return value


def _evolve_steps(circuit, states, bindings, ops, records, *, scratch=None):
    from .dense import _apply_matrix, _gate_matrix

    n = circuit.num_qubits
    states = _forget(states, records.live_in)
    fuse_np = ops.backend == "numpy"
    pending_1q = [None] * n if fuse_np else None
    if fuse_np and scratch is None:
        scratch = {}
    _c_den_tape = (
        getattr(_cpu_kernels, "execute_density_tape", None)
        if (fuse_np and _cpu_kernels is not None and n >= 1)
        else None
    )
    tape_ops: list[tuple[int, int, int, np.ndarray | None]] = []

    def flush_tape():
        nonlocal states
        if not tape_ops:
            return
        if _c_den_tape is not None and states:
            n_g = len(tape_ops)
            op_arr = np.empty(n_g, dtype=np.int32)
            q_arr = np.empty((n_g, 2), dtype=np.int32)
            off_arr = np.empty(n_g, dtype=np.int64)
            mat_chunks: list[np.ndarray] = []
            cur_off = 0
            for idx_g, (kind, qa, qb, mat) in enumerate(tape_ops):
                op_arr[idx_g] = kind
                q_arr[idx_g, 0] = qa
                q_arr[idx_g, 1] = qb
                if mat is not None:
                    off_arr[idx_g] = cur_off
                    mat_chunks.append(np.ascontiguousarray(mat, dtype=np.complex128).reshape(-1))
                    cur_off += 16
                else:
                    off_arr[idx_g] = 0
            mats_arr = (
                np.concatenate(mat_chunks) if mat_chunks else np.empty(0, dtype=np.complex128)
            )
            dim_4n = 1 << (2 * n)
            new_states = {}
            for key, rho in states.items():
                arr = np.ascontiguousarray(rho, dtype=np.complex128)
                if not arr.flags.writeable:
                    arr = arr.copy()
                orig_shape = arr.shape
                rows_view = arr.reshape(-1, dim_4n) if arr.size != dim_4n else arr.reshape(dim_4n)
                _c_den_tape(rows_view, op_arr, q_arr, mats_arr, off_arr)
                new_states[key] = arr.reshape(orig_shape)
            states = new_states
        else:
            for kind, qa, qb, mat in tape_ops:
                if kind == 0:
                    states = {
                        key: _apply_superop_1q_numpy(rho, mat, qa, n, inplace=True, scratch=scratch)
                        for key, rho in states.items()
                    }
                elif kind == 1:
                    states = {
                        key: _apply_unitary_2q_numpy(
                            rho, "cx", None, (qa, qb), n, inplace=True, scratch=scratch
                        )
                        for key, rho in states.items()
                    }
                elif kind == 2:
                    states = {
                        key: _apply_unitary_2q_numpy(
                            rho, "cz", None, (qa, qb), n, inplace=True, scratch=scratch
                        )
                        for key, rho in states.items()
                    }
                elif kind == 3:
                    states = {
                        key: _apply_unitary_2q_numpy(
                            rho, "swap", None, (qa, qb), n, inplace=True, scratch=scratch
                        )
                        for key, rho in states.items()
                    }
                else:
                    states = {
                        key: _apply_unitary_2q_numpy(
                            rho, None, mat, (qa, qb), n, inplace=True, scratch=scratch
                        )
                        for key, rho in states.items()
                    }
        tape_ops.clear()

    def queue_qubits(qubits):
        if not fuse_np:
            return
        for q in qubits:
            superop = pending_1q[q]
            if superop is not None:
                pending_1q[q] = None
                tape_ops.append((0, int(q), -1, superop))

    def flush_qubits(qubits):
        if not fuse_np:
            return
        queue_qubits(qubits)
        flush_tape()

    def flush_all():
        if fuse_np:
            queue_qubits(range(n))
            flush_tape()

    for op, step in zip(circuit.operations, records.steps, strict=True):
        if op.name == "barrier":
            continue
        if op.name == "if_else":
            flush_all()
            groups, output = [{}, {}], {}
            # Choose the body before forgetting condition bits. All maps inside
            # that selected body are linear in the unnormalized branch state.
            for key, rho in states.items():
                i = 0 if op.condition.matches(key) else 1
                target = key & step.blocks[i].live_in
                groups[i][target] = groups[i][target] + rho if target in groups[i] else rho
            # Release parent references before descending into the child.
            states = {}
            del key, rho
            for i in range(2):
                if groups[0]:
                    branch = yield op.blocks[i], groups.pop(0), step.blocks[i]
                    for key, rho in branch.items():
                        output[key] = output[key] + rho if key in output else rho
                    del branch, key, rho
                else:
                    groups.pop(0)
            states = output
            continue
        if op.name == "classical_set":
            flush_all()
            bit, value = op.clbits[0], int(op.params[0].constant)
            output = {}
            for key, rho in states.items():
                target = ((key - {bit}) | ({bit} if value else set())) & step.live_after
                output[target] = output[target] + rho if target in output else rho
            states = output
        elif op.name == "measure":
            bit = op.clbits[0]
            states = _forget(states, step.live_after - {bit})
            if bit not in step.live_after:
                if fuse_np:
                    q = op.qubits[0]
                    prev = pending_1q[q]
                    pending_1q[q] = _DEPHASE_SUPEROP if prev is None else _DEPHASE_SUPEROP @ prev
                else:
                    projection = ops.array(np.diag([1, 0, 0, 1]))
                    axes = (op.qubits[0], n + op.qubits[0])
                    states = _map_states(
                        states,
                        lambda rho, projection=projection, axes=axes: _apply_matrix(
                            rho, projection, axes, 2 * n, ops
                        ),
                        ops,
                    )
            else:
                flush_qubits(op.qubits)
                output = {}
                for value in (0, 1):
                    projection = ops.array([[1 - value, 0], [0, value]])
                    collapsed = _map_states(
                        states,
                        lambda rho, projection=projection, qubits=op.qubits: _conjugate(
                            rho, projection, qubits, n, ops
                        ),
                        ops,
                    )
                    for key, rho in collapsed.items():
                        output[key | {bit} if value else key] = rho
                states = output
        elif op.name in CHANNEL_GATES | {"reset"}:
            if fuse_np and len(op.qubits) == 1:
                q = op.qubits[0]
                if op.name == "reset":
                    s_op = _RESET_SUPEROP
                elif op.name == "kraus":
                    s_op = _superop_1q_kraus_np(op.kraus)
                else:
                    p = _probability(op.params[0].evaluate(bindings), ops)
                    if p.ndim == 0:
                        s_op = _superop_1q_channel_np(op.name, float(p))
                    else:
                        s_op = None
                if s_op is not None:
                    prev = pending_1q[q]
                    pending_1q[q] = s_op if prev is None else s_op @ prev
                    continue
            flush_qubits(op.qubits)
            states = _map_states(
                states,
                lambda rho, op=op: _apply_channel(
                    rho, op, bindings, n, ops, inplace=fuse_np, scratch=scratch
                ),
                ops,
            )
        elif op.name in UNITARY_GATES:
            if fuse_np and len(op.qubits) == 1:
                matrix = _gate_matrix(
                    op.name, [p.evaluate(bindings) for p in op.params], ops, op.matrix
                )
                if (
                    isinstance(matrix, np.ndarray)
                    and matrix.ndim == 2
                    and matrix.dtype == np.dtype("complex128")
                ):
                    q = op.qubits[0]
                    s_op = _superop_1q_unitary_np(matrix)
                    prev = pending_1q[q]
                    pending_1q[q] = s_op if prev is None else s_op @ prev
                    continue
                flush_qubits(op.qubits)
                states = _map_states(
                    states,
                    lambda rho, matrix=matrix, qubits=op.qubits: _conjugate(
                        rho, matrix, qubits, n, ops
                    ),
                    ops,
                )
                continue
            if fuse_np and len(op.qubits) == 2:
                if op.name in {"cx", "cz", "swap"}:
                    queue_qubits(op.qubits)
                    kind = 1 if op.name == "cx" else (2 if op.name == "cz" else 3)
                    tape_ops.append((kind, int(op.qubits[0]), int(op.qubits[1]), None))
                    continue
                matrix = _gate_matrix(
                    op.name, [p.evaluate(bindings) for p in op.params], ops, op.matrix
                )
                if (
                    isinstance(matrix, np.ndarray)
                    and matrix.ndim == 2
                    and matrix.dtype == np.dtype("complex128")
                ):
                    queue_qubits(op.qubits)
                    tape_ops.append((4, int(op.qubits[0]), int(op.qubits[1]), matrix))
                    continue
                flush_qubits(op.qubits)
            else:
                flush_qubits(op.qubits)
                matrix = _gate_matrix(
                    op.name, [p.evaluate(bindings) for p in op.params], ops, op.matrix
                )
            states = _map_states(
                states,
                lambda rho, matrix=matrix, qubits=op.qubits: _conjugate(
                    rho, matrix, qubits, n, ops
                ),
                ops,
            )
        else:
            raise ValidationError(f"No density execution rule for {op.name!r}.")
    flush_all()
    return states


@dataclass(frozen=True)
class _DensityInstruction:
    kind: str
    operation: object
    sources: tuple[int, ...]
    targets: tuple[int, ...]
    drops: tuple[int, ...] = ()


@dataclass(frozen=True)
class _DensityProgram:
    instructions: tuple[_DensityInstruction, ...]
    outputs: tuple[int, ...]
    slots: int
    peak_branches: int


def _density_program(circuit, records):
    """Resolve classical bookkeeping before native graph tracing."""
    from dataclasses import replace

    instructions, count = [], 1

    def emit(kind, operation, sources, width=1):
        nonlocal count
        targets = tuple(range(count, count + width))
        count += width
        instructions.append(_DensityInstruction(kind, operation, tuple(sources), targets))
        return targets

    def merge(pairs):
        groups = {}
        for key, slot in pairs:
            groups.setdefault(key, []).append(slot)
        return {
            key: slots[0] if len(slots) == 1 else emit("sum", None, slots)[0]
            for key, slots in groups.items()
        }

    def walk(body, states, plan):
        states = merge((key & plan.live_in, slot) for key, slot in states.items())
        for operation, step in zip(body.operations, plan.steps, strict=True):
            name = operation.name
            if name == "barrier":
                continue
            if name == "if_else":
                groups = [{}, {}]
                for key, slot in states.items():
                    groups[0 if operation.condition.matches(key) else 1][key] = slot
                outputs = []
                for index, group in enumerate(groups):
                    if group:
                        outputs.extend(
                            walk(operation.blocks[index], group, step.blocks[index]).items()
                        )
                states = merge(outputs)
            elif name == "classical_set":
                bit, value = operation.clbits[0], int(operation.params[0].constant)
                states = merge(
                    (((key - {bit}) | ({bit} if value else set())) & step.live_after, slot)
                    for key, slot in states.items()
                )
            elif name == "measure":
                bit = operation.clbits[0]
                states = merge(
                    (key & (step.live_after - {bit}), slot) for key, slot in states.items()
                )
                if bit not in step.live_after:
                    targets = emit("dephase", operation, states.values(), len(states))
                    states = dict(zip(states, targets, strict=True))
                else:
                    outputs = []
                    for value in (0, 1):
                        targets = emit(str(value), operation, states.values(), len(states))
                        outputs.extend(
                            (key | {bit} if value else key, slot)
                            for key, slot in zip(states, targets, strict=True)
                        )
                    states = dict(outputs)
            else:
                targets = emit("gate", operation, states.values(), len(states))
                states = dict(zip(states, targets, strict=True))
        return states

    outputs = tuple(walk(circuit, {frozenset(): 0}, records).values())
    last_use = {}
    for index, instruction in enumerate(instructions):
        for source in instruction.sources:
            last_use[source] = index
    retained = set(outputs)
    drops = {}
    for source, index in last_use.items():
        if source not in retained:
            drops.setdefault(index, []).append(source)
    return _DensityProgram(
        tuple(replace(step, drops=tuple(drops.get(i, ()))) for i, step in enumerate(instructions)),
        outputs,
        count,
        records.peak_branches,
    )


def _compiled_density(circuit, program, bindings, ops, max_qubits, max_memory_mb):
    """Trace a static register program; no classical sets or generators in the graph."""
    from .dense import _apply_matrix, _gate_matrix, _initial_state

    n = circuit.num_qubits
    shape = _broadcast_shape(tuple(ops.parameter_shape(value) for value in bindings.values()))
    _resource_check(circuit, max_qubits, max_memory_mb, math.prod(shape), program.peak_branches)
    slots = [None] * program.slots
    slots[0] = _initial_state(2 * n, shape, ops)
    for step in program.instructions:
        if step.kind == "sum":
            rho = slots[step.sources[0]]
            for source in step.sources[1:]:
                rho = rho + slots[source]
            slots[step.targets[0]] = rho
        else:
            values = tuple(slots[source] for source in step.sources)
            rho = (
                values[0]
                if len(values) == 1
                else ops.xp.stack(values, dim=0)
                if ops.backend == "torch"
                else ops.xp.stack(values, axis=0)
            )
            op = step.operation
            if step.kind == "dephase":
                projection = ops.array(((1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 1)))
                rho = _apply_matrix(rho, projection, (op.qubits[0], n + op.qubits[0]), 2 * n, ops)
            elif step.kind == "0" or step.kind == "1":
                value = int(step.kind)
                rho = _conjugate(rho, ops.array(((1 - value, 0), (0, value))), op.qubits, n, ops)
            elif op.name in CHANNEL_GATES or op.name == "reset":
                rho = _apply_channel(rho, op, bindings, n, ops)
            else:
                matrix = _gate_matrix(
                    op.name, [p.evaluate(bindings) for p in op.params], ops, op.matrix
                )
                rho = _conjugate(rho, matrix, op.qubits, n, ops)
            for index, target in enumerate(step.targets):
                slots[target] = rho if len(values) == 1 else rho[index]
        for source in step.drops:
            slots[source] = None
    return _finish_density(
        {index: slots[index] for index in program.outputs},
        ops,
        shape,
        bindings,
        n,
        global_phase=circuit.global_phase,
    )


def _simulate(
    circuit,
    bindings=None,
    *,
    backend="numpy",
    like=None,
    max_qubits=None,
    max_memory_mb=None,
    batch_shape=None,
    max_branches=None,
    max_loop_steps=None,
    retain_classical=False,
    classical_bits=None,
):
    from .dense import _state_batch_shape, _TensorOps

    if max_memory_mb is None:
        max_memory_mb = memory_budget()
    max_branches = resolve_branch_limit(max_branches, max_memory_mb)
    bindings = {} if bindings is None else bindings
    if set(bindings) != set(circuit.parameters):
        raise ValidationError(f"Expected exactly these parameter bindings: {circuit.parameters}.")
    if backend == "numpy":
        clean = {}
        for name, value in bindings.items():
            value = np.asarray(value)
            if value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                raise ValidationError("Bindings must be finite real scalars or arrays.")
            clean[name] = value.astype(float, copy=False)
        bindings = clean
    ops = _TensorOps(backend, like, binding_values=bindings.values())
    shape = _state_batch_shape(ops, bindings, batch_shape)
    phase_expr = circuit.global_phase
    if not (phase_expr.op is None and not phase_expr.terms and phase_expr.constant == 0):
        phase_val = ops.array(phase_expr.evaluate(ops.native_bindings(bindings)), real_value=True)
        ops.check(
            phase_val,
            ops.xp.isfinite(phase_val),
            "Parameter expression is undefined over finite real values.",
        )
    if circuit.has_runtime_control:
        from ._absorption import absorbing_instrument
        from ._runtime_control import RecurrentControl, run_control

        options = dict(
            max_qubits=max_qubits,
            max_memory_mb=max_memory_mb,
            max_branches=max_branches,
            retain_classical=retain_classical,
            classical_bits=classical_bits,
        )
        if backend == "numpy":
            try:
                states = run_control(
                    circuit, bindings, ops, shape, max_loop_steps=max_loop_steps, **options
                )
                return states, ops, shape
            except RecurrentControl:
                pass
        states = absorbing_instrument(circuit, bindings, ops, shape, **options)
        return states, ops, shape
    branch_limit = _planning_limit(
        circuit, max_qubits, max_memory_mb, math.prod(shape), max_branches
    )
    try:
        records = _record_plan(circuit, retain_classical, classical_bits, branch_limit)
    except ResourceError as exc:
        if branch_limit < max_branches:
            raise ResourceError("Density live branches exceed the working-memory budget.") from exc
        raise
    peak = records.peak_branches
    _resource_check(circuit, max_qubits, max_memory_mb, math.prod(shape), peak)
    bindings = ops.native_bindings(bindings)
    size = 4**circuit.num_qubits
    if backend == "torch":
        rho = ops.xp.zeros(size, dtype=ops.dtype, device=ops.device)
        rho[0] = 1
    elif backend == "jax":
        rho = ops.xp.broadcast_to(ops.array(0), (size,)).at[0].set(1)
    else:
        rho = np.zeros(size, dtype=np.complex128)
        rho[0] = 1.0
    if shape:
        rho = ops.xp.broadcast_to(rho, shape + (size,))
    states = _evolve(circuit, {frozenset(): rho}, bindings, ops, records, _owned=True)
    return states, ops, shape


@compute_operation
def density_matrix(
    circuit,
    bindings=None,
    *,
    backend="auto",
    like=None,
    max_qubits=None,
    max_memory_mb=None,
    batch_shape=None,
    max_branches=None,
    max_loop_steps=None,
):
    """Final unconditional density, including measurements/reset/atomic classical branches.

    Classical decisions are evaluated once on entering each block. Unnormalized
    outcome branches preserve quantum/classical correlations and merge on bit writes.
    Records are marginalized after their last read; no probability-based pruning
    changes the graph at zero-weight branches.
    """
    _require_circuit(circuit)
    if max_memory_mb is None:
        max_memory_mb = memory_budget()
    if bindings is not None:
        _require_mapping(bindings)
    max_branches = resolve_branch_limit(max_branches, max_memory_mb)
    if max_loop_steps is not None:
        integer(max_loop_steps, "max_loop_steps", 1)
    if not isinstance(backend, str):
        from ..runtime.backends import get_backend

        if backend is get_backend("numpy"):
            backend = "numpy"
    if not (isinstance(backend, str) and backend in {"numpy", "torch", "jax"}):
        from ..runtime._validation import invoke, validate_density
        from ..runtime.backends import ExecutionOptions, get_backend
        from ..runtime.scheduler import CostAwareBackend, PriorityBackend, _ObservedBackend
        from .adaptive import AdaptiveBackend

        device = get_backend(backend)
        if type(device) is AdaptiveBackend:
            inferred = "numpy"
            for candidate in (() if like is None else (like,)) + tuple((bindings or {}).values()):
                cand_backend = _array_backend(candidate)
                if cand_backend != "numpy":
                    if inferred != "numpy" and inferred != cand_backend:
                        raise ValidationError("Use one tensor framework per computation.")
                    inferred = cand_backend
            return density_matrix(
                circuit,
                bindings,
                backend=inferred,
                like=like,
                max_qubits=max_qubits,
                max_memory_mb=max_memory_mb,
                batch_shape=batch_shape,
                max_branches=max_branches,
                max_loop_steps=max_loop_steps,
            )
        if isinstance(device, PriorityBackend):
            options = ExecutionOptions(max_qubits, max_memory_mb, max_branches=max_branches)
            if isinstance(device, CostAwareBackend):
                route, rows = device.native_plan(
                    circuit, bindings, batch_shape, task="density", options=options
                )
            else:
                route = device.plan([circuit], task="density", options=options)
                rows = 1
            from ._cuda import CUDABackend, _cuda_native_context, _fp32_circuit

            actual = route._backend
            if isinstance(actual, _ObservedBackend):
                actual = actual.backend
            if route.device == "CPU" or isinstance(actual, CUDABackend):
                is_cuda = isinstance(actual, CUDABackend)
                if is_cuda and like is not None:
                    raise ValidationError("External density backends do not accept tensor context.")
                context, target = like, "numpy"
                execution = options
                native_circuit = circuit
                if is_cuda:
                    import torch

                    target, context = "torch", _cuda_native_context(actual)
                    execution = actual._options(options)
                    if context.dtype == torch.float32 and not circuit.parameters:
                        native_circuit = _fp32_circuit(circuit)
                else:
                    inferred = "numpy"
                    for candidate in (() if like is None else (like,)) + tuple(
                        (bindings or {}).values()
                    ):
                        cand_backend = _array_backend(candidate)
                        if cand_backend != "numpy":
                            if inferred != "numpy" and inferred != cand_backend:
                                raise ValidationError("Use one tensor framework per computation.")
                            inferred = cand_backend
                    target = inferred

                def native_execute():
                    with torch.no_grad() if is_cuda else nullcontext():
                        return density_matrix(
                            native_circuit,
                            bindings,
                            backend=target,
                            like=context,
                            max_qubits=max_qubits,
                            max_memory_mb=execution.max_memory_mb,
                            max_branches=max_branches,
                            batch_shape=batch_shape,
                            max_loop_steps=max_loop_steps,
                        )

                result = (
                    route._backend.run_native(native_execute, circuit, rows, options=options)
                    if isinstance(route._backend, _ObservedBackend)
                    else native_execute()
                )
                return result.detach().cpu().numpy() if is_cuda else result
        if max_loop_steps is not None and circuit.has_runtime_control:
            raise ValidationError("max_loop_steps applies to local NumPy execution.")
        if like is not None or batch_shape is not None:
            raise ValidationError(
                "External density backends require scalar bindings without tensor context."
            )
        if not device.capabilities.density_matrix:
            raise ValidationError(f"Backend {device.name!r} has no density-matrix contract.")
        options = ExecutionOptions(max_qubits, max_memory_mb, max_branches=max_branches)
        _resource_check(circuit, max_qubits, max_memory_mb)
        if (
            device.capabilities.max_qubits is not None
            and circuit.num_qubits > device.capabilities.max_qubits
        ):
            raise ResourceError("Circuit exceeds backend qubit limit.")
        bound = circuit.bind({} if bindings is None else bindings)
        if not bound.has_runtime_control:
            limit = _planning_limit(bound, max_qubits, max_memory_mb, 1, max_branches)
            records = _record_plan(bound, False, None, limit)
            _resource_check(bound, max_qubits, max_memory_mb, branches=records.peak_branches)
        from ..runtime.scheduler import resolve_backend

        device = resolve_backend(device, "density", [bound], options=options)
        from ..runtime.backends import check_effects

        check_effects(bound, device, expectation=True)
        if bound.has_measurements and not device.capabilities.measurement_expectations:
            if (
                getattr(device, "noise", None) is not None
                or getattr(device, "noise_model", None) is not None
            ):
                raise ValidationError(
                    "Measurement-channel lowering cannot preserve native noise placement. "
                    "Use explicit IR channels with numpy or a native ShotBackend."
                )
            # Discarded records require the nonselective projective channel.
            from dataclasses import replace

            from ..ir.core import Operation

            projectors = ([[1, 0], [0, 0]], [[0, 0], [0, 1]])
            bound = replace(
                bound,
                operations=tuple(
                    Operation("kraus", op.qubits, kraus=projectors) if op.name == "measure" else op
                    for op in bound.operations
                    if op.name != "classical_set"
                ),
                num_clbits=0,
            )
        from ..ir.compiler import decompose

        bound = decompose(bound, basis=device.capabilities.gates)
        return validate_density(invoke(device, "run_density", bound, options=options), circuit)
    states, ops, shape = _simulate(
        circuit,
        bindings,
        backend=backend,
        like=like,
        max_qubits=max_qubits,
        max_memory_mb=max_memory_mb,
        batch_shape=batch_shape,
        max_branches=max_branches,
        max_loop_steps=max_loop_steps,
    )
    return _finish_density(
        states, ops, shape, bindings, circuit.num_qubits, global_phase=circuit.global_phase
    )


def _finish_density(states, ops, shape, bindings, num_qubits, *, global_phase=None):
    dimension = 2**num_qubits
    rho = (
        sum(states.values())
        if states
        else ops.xp.broadcast_to(ops.array(0), shape + (dimension * dimension,))
    )
    # Retain zero derivatives for global phases and inactive branch parameters.
    zero = 0
    for value in (bindings or {}).values():
        arr = ops.array(value, real_value=True)
        arr = ops.check(
            arr,
            ops.xp.isfinite(arr),
            "Bindings must be finite real scalars or arrays.",
        )
        zero = zero + arr.sum() * 0
    if global_phase is not None and not (
        global_phase.op is None and not global_phase.terms and global_phase.constant == 0
    ):
        phase = ops.array(
            global_phase.evaluate(ops.native_bindings(bindings or {})), real_value=True
        )
        phase = ops.check(
            phase,
            ops.xp.isfinite(phase),
            "Parameter expression is undefined over finite real values.",
        )
        zero = zero + phase.sum() * 0
    return (rho + zero).reshape(shape + (dimension, dimension))


def diagonal_expectation(rho, diag_observable):
    """Compute Tr(diag(d) @ rho) in O(2^n) directly from the real diagonal of rho."""
    diag_rho = np.diagonal(rho, axis1=-2, axis2=-1).real
    obs = np.asarray(diag_observable, dtype=np.float64)
    return (
        np.einsum("...i,i->...", diag_rho, obs)
        if diag_rho.ndim > 1
        else float(np.dot(diag_rho, obs))
    )


def _density_pauli_expectation(rho, paulis, num_qubits, ops):
    if "X" not in paulis and "Y" not in paulis:
        from ._readouts import _diagonal_value

        diag = (
            rho.diagonal(dim1=-2, dim2=-1)
            if ops.backend == "torch"
            else rho.diagonal(axis1=-2, axis2=-1)
        )
        probs = ops.real(diag)
        mask = sum(1 << (num_qubits - 1 - q) for q, ch in enumerate(paulis) if ch == "Z")
        return _diagonal_value(probs, mask, num_qubits)

    from .dense import _native_pauli_plan, _pauli_plan, _torch_pauli_plan

    if (
        ops.backend == "numpy"
        and _cpu_kernels is not None
        and hasattr(_cpu_kernels, "density_pauli_expectation_batch")
        and rho.ndim == 2
        and rho.dtype == np.dtype("complex128")
    ):
        flip = 0
        sign = 0
        y_cnt = 0
        for q, ch in enumerate(paulis):
            bit = 1 << (num_qubits - 1 - q)
            if ch == "X":
                flip |= bit
            elif ch == "Y":
                flip |= bit
                sign |= bit
                y_cnt += 1
            elif ch == "Z":
                sign |= bit
        flips = np.array([flip], dtype=np.uint64)
        signs = np.array([sign], dtype=np.uint64)
        yc = np.array([y_cnt], dtype=np.uint32)
        out = np.empty(1, dtype=np.float64)
        rho_c = rho if rho.flags.c_contiguous else np.ascontiguousarray(rho)
        _cpu_kernels.density_pauli_expectation_batch(rho_c, flips, signs, yc, out, True)
        return np.float64(out[0])
    if ops.backend == "torch" and not ops.xp.is_grad_enabled() and rho.ndim == 2:
        from ._device_ops import device_density_pauli_expectation

        dev_val = device_density_pauli_expectation(rho, paulis, num_qubits)
        if dev_val is not None:
            return dev_val
    if ops.backend == "torch":
        from ..compute.kernel import _torch_compiling

        source, phase = (
            _native_pauli_plan(paulis, ops.xp, ops.dtype, ops.device)
            if _torch_compiling()
            else _torch_pauli_plan(paulis, ops.device, ops.dtype)
        )
        indices = ops.xp.arange(2**num_qubits, device=ops.device)
    else:
        source, phase = _pauli_plan(paulis)
        source, phase = ops.xp.asarray(source), ops.array(phase)
        indices = ops.xp.arange(2**num_qubits)
    return ops.real((rho[..., source, indices] * phase).sum(axis=-1))


def _expectations_from_density(rho, observables, num_qubits, ops):
    from ._readouts import _evaluate_readouts

    def diagonal():
        value = (
            rho.diagonal(dim1=-2, dim2=-1)
            if ops.backend == "torch"
            else rho.diagonal(axis1=-2, axis2=-1)
        )
        return ops.real(value)

    grouped = None
    if (
        ops.backend == "numpy"
        and _cpu_kernels is not None
        and hasattr(_cpu_kernels, "density_pauli_expectation_batch")
        and rho.ndim == 2
        and rho.dtype == np.dtype("complex128")
    ):

        def _batch_paulis(words):
            non_diag = [word for word in words if "X" in word or "Y" in word]
            if len(non_diag) <= 1:
                return {}
            m = len(non_diag)
            flips = np.empty(m, dtype=np.uint64)
            signs = np.empty(m, dtype=np.uint64)
            yc = np.empty(m, dtype=np.uint32)
            for idx, word in enumerate(non_diag):
                flip = 0
                sign = 0
                y_cnt = 0
                for q, ch in enumerate(word):
                    bit = 1 << (num_qubits - 1 - q)
                    if ch == "X":
                        flip |= bit
                    elif ch == "Y":
                        flip |= bit
                        sign |= bit
                        y_cnt += 1
                    elif ch == "Z":
                        sign |= bit
                flips[idx] = flip
                signs[idx] = sign
                yc[idx] = y_cnt
            out = np.empty(m, dtype=np.float64)
            rho_c = rho if rho.flags.c_contiguous else np.ascontiguousarray(rho)
            _cpu_kernels.density_pauli_expectation_batch(rho_c, flips, signs, yc, out, True)
            return {word: np.float64(out[idx]) for idx, word in enumerate(non_diag)}

        grouped = _batch_paulis

    return _evaluate_readouts(
        observables,
        num_qubits,
        ops,
        rho[..., 0, 0],
        diagonal,
        lambda word: _density_pauli_expectation(rho, word, num_qubits, ops),
        grouped=grouped,
    )


@compute_operation
def execute_density(
    circuit,
    bindings=None,
    *,
    shots=None,
    seed=None,
    max_qubits=None,
    max_memory_mb=None,
    max_branches=None,
    max_loop_steps=None,
    classical_bits=None,
):
    from ..runtime._validation import validate_classical_bits, validate_shots
    from .dense import ExecutionResult

    _require_circuit(circuit)
    if bindings is not None:
        circuit = circuit.bind(bindings)
    classical_bits = validate_classical_bits(circuit, classical_bits)
    if shots is not None:
        shots = validate_shots(shots)
    elif classical_bits is not None:
        raise ValidationError("Set shots when selecting classical count bits.")

    states, _, _ = _simulate(
        circuit,
        max_qubits=max_qubits,
        max_memory_mb=max_memory_mb,
        max_branches=max_branches,
        retain_classical=shots is not None and circuit.has_classical_outputs,
        classical_bits=classical_bits,
        max_loop_steps=max_loop_steps,
    )
    dimension = 2**circuit.num_qubits
    rho = sum(states.values()).reshape(dimension, dimension)
    probabilities = np.maximum(0, np.real(np.diag(rho)))
    counts = None
    if shots is not None:
        rng = np.random.default_rng(seed)
        if circuit.has_classical_outputs:
            width = circuit.num_clbits if classical_bits is None else len(classical_bits)
            if width > int(memory_budget(max_memory_mb) * 2**20):
                raise ResourceError("Classical count strings exceed the working-memory budget.")
            keys = list(states)
            weights = np.maximum(
                0.0,
                np.asarray(
                    [np.trace(states[k].reshape(dimension, dimension)).real for k in keys],
                    dtype=np.float64,
                ),
            )
            w_total = float(weights.sum())
            if not math.isfinite(w_total) or w_total <= 0.0:
                raise ValidationError("Invalid quantum measurement probabilities.")
            probs = weights / w_total
            probs[int(np.argmax(probs))] += 1.0 - float(probs.sum())
            probs = np.clip(probs, 0.0, 1.0)
            histogram = rng.multinomial(shots, probs)
            counts = {
                "".join(
                    "1" if bit in key else "0"
                    for bit in (range(width) if classical_bits is None else classical_bits)
                ): int(count)
                for key, count in zip(keys, histogram, strict=True)
                if count
            }
        else:
            p_total = float(probabilities.sum())
            if not math.isfinite(p_total) or p_total <= 0.0:
                raise ValidationError("Invalid quantum measurement probabilities.")
            probs = np.asarray(probabilities, dtype=np.float64) / p_total
            probs[int(np.argmax(probs))] += 1.0 - float(probs.sum())
            probs = np.clip(probs, 0.0, 1.0)
            histogram = rng.multinomial(shots, probs)
            counts = {
                format(int(i), f"0{circuit.num_qubits}b"): int(histogram[i])
                for i in np.flatnonzero(histogram)
            }
    return ExecutionResult("numpy", probabilities, None, counts, rho, classical_bits)


def external_density(circuit, backend):
    if backend == "qiskit":
        from qiskit.quantum_info import DensityMatrix

        from ..interop.adapters.qiskit import to_qiskit

        rho = np.asarray(DensityMatrix.from_instruction(to_qiskit(circuit)).data)
        n = circuit.num_qubits
        axes = tuple(reversed(range(n))) + tuple(reversed(range(n, 2 * n)))
        return rho.reshape((2,) * (2 * n)).transpose(axes).reshape(rho.shape)
    if backend == "cirq":
        import cirq

        from ..interop.adapters.cirq import to_cirq

        return (
            cirq.DensityMatrixSimulator(dtype=np.complex128)
            .simulate(
                to_cirq(circuit.with_global_phase(0)),
                qubit_order=cirq.LineQubit.range(circuit.num_qubits),
            )
            .final_density_matrix
        )
    if backend == "pennylane":
        import pennylane as qml

        from ..interop.adapters.pennylane import to_pennylane

        tape = to_pennylane(circuit)
        dev = qml.device("default.mixed", wires=circuit.num_qubits)

        @qml.qnode(dev)
        def node():
            for op in tape.operations:
                qml.apply(op)
            return qml.state()

        return np.asarray(node())
    raise ValidationError(f"No density executor for {backend!r}.")
