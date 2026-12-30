"""Prepared, bounded NumPy differentiation of real quantum expectation values.

Inverse gates reconstruct states during reverse products; directional products
propagate a tangent state. See https://arxiv.org/abs/2009.02823 for the adjoint
recurrence. Plans retain symbolic metadata, never bindings or quantum states.
"""

import math
from dataclasses import dataclass, field

import numpy as np

try:
    from ..sim import _cpu_kernels
except ImportError:
    _cpu_kernels = None

from ..compute.kernel import get_compute_kernel, memory_budget
from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit, _require_circuit, integer
from ..ir.observables import _dense_word, _masks, _pauli_terms
from ..sim._device_ops import matrix_cotangent
from ..sim.dense import (
    _FIXED,
    _FIXED_INV,
    _PAULI_PRODUCTS,
    _X,
    _Y,
    _Z,
    _apply_matrix,
    _apply_numpy,
    _evolve_fused,
    _expectations_from_state,
    _numpy_gate_matrix,
    _numpy_parity,
    _TensorOps,
)
from ._common import _binding_columns, _names, _observables, _real_array

_NUMPY_OPS = _TensorOps("numpy")
_DEFAULT_APPLY_MATRIX = _apply_matrix

_GEN_1Q = {
    "rx": np.ascontiguousarray(-0.5j * _X, dtype=np.complex128),
    "ry": np.ascontiguousarray(-0.5j * _Y, dtype=np.complex128),
    "rz": np.ascontiguousarray(-0.5j * _Z, dtype=np.complex128),
}
_GEN_P = np.array([[0.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
_GEN_P.flags.writeable = False
_GEN_1Q_ALL = {**_GEN_1Q, "p": _GEN_P}

_GEN_C1Q = {}
for _name, _g in (("crx", _GEN_1Q["rx"]), ("cry", _GEN_1Q["ry"]), ("crz", _GEN_1Q["rz"])):
    _arr = np.zeros((4, 4), dtype=np.complex128)
    _arr[2:, 2:] = _g
    _arr.flags.writeable = False
    _GEN_C1Q[_name] = _arr
_GEN_2Q = {
    _name: np.ascontiguousarray(-0.5j * _PAULI_PRODUCTS[_name], dtype=np.complex128)
    for _name in ("rxx", "ryy", "rzz")
}
for _g in (*_GEN_1Q.values(), *_GEN_2Q.values()):
    _g.flags.writeable = False
_GENERATORS = {**_GEN_1Q, **_GEN_C1Q, **_GEN_2Q}

_EYE_2 = np.eye(2, dtype=np.complex128)
_EYE_2.flags.writeable = False

_DIRECT_1Q_GATES = frozenset(("rx", "ry", "rz", "p"))
_DIRECT_C1Q_GATES = frozenset(("crx", "cry", "crz", "cp"))
_DIRECT_2Q_PAULI_GATES = frozenset(("rxx", "ryy", "rzz"))
_DIRECT_GRAD_GATES = _DIRECT_1Q_GATES | _DIRECT_C1Q_GATES | _DIRECT_2Q_PAULI_GATES
_DIAG_1Q_GATES = frozenset(("rz", "p", "z", "s", "sdg", "t", "tdg", "id"))


def _eval_expr(expr, bindings):
    if expr.op is None:
        terms = expr.terms
        if not terms:
            return expr.constant
        if len(terms) == 1 and expr.constant == 0.0 and terms[0][1] == 1.0:
            return bindings[terms[0][0]]
    return expr.evaluate(bindings)


def _check_adjoint(circuit, max_qubits, max_memory_mb):
    _require_circuit(circuit)
    if circuit.has_effects:
        raise ValidationError("Adjoint differentiation requires a unitary circuit without effects.")
    if max_qubits is not None:
        integer(max_qubits, "max_qubits", 1)
    budget = memory_budget(max_memory_mb)
    if budget <= 0:
        raise ValidationError("max_memory_mb must be positive.")
    width = circuit.num_qubits
    local = max((len(op.qubits) for op in circuit.operations if op.name != "barrier"), default=1)
    log_bytes = math.log2(budget) + 20
    # Conservative transient arrays per row, including batched local matrices.
    # Existing circuit, symbolic/input metadata and result arrays are separate.
    if (
        (max_qubits is not None and width > max_qubits)
        or width + math.log2(12 * 16) > log_bytes
        or 2 * local + math.log2(8 * 16) > log_bytes
    ):
        raise ResourceError("Adjoint state or local matrix exceeds the configured working budget.")
    required = (12 * 16 * (1 << width) + 8 * 16 * (1 << (2 * local))) / (1 << 20)
    if required > budget:
        raise ResourceError("Adjoint state and local matrices exceed max_memory_mb.")
    return required


def _derivative_matrix(name, params, index, matrix):
    if name == "u":
        theta = np.asarray(params[0], dtype=np.float64)
        phi = np.asarray(params[1], dtype=np.float64)
        lam = np.asarray(params[2], dtype=np.float64)
        theta, phi, lam = np.broadcast_arrays(theta, phi, lam)
        half = 0.5 * theta
        c, s = np.cos(half), np.sin(half)
        a = np.exp(1j * phi)
        b = np.exp(1j * lam)
        ab = a * b
        out = np.zeros(theta.shape + (2, 2), dtype=np.complex128)
        if index == 0:
            out[..., 0, 0] = -0.5 * s
            out[..., 0, 1] = -0.5 * b * c
            out[..., 1, 0] = 0.5 * a * c
            out[..., 1, 1] = -0.5 * ab * s
        elif index == 1:
            out[..., 1, 0] = 1j * a * s
            out[..., 1, 1] = 1j * ab * c
        else:
            out[..., 0, 1] = -1j * b * s
            out[..., 1, 1] = 1j * ab * c
        return out
    if name == "p":
        out = np.zeros_like(matrix)
        out[..., 1, 1] = 1j * matrix[..., 1, 1]
        return out
    if name == "cp":
        out = np.zeros_like(matrix)
        out[..., 3, 3] = 1j * matrix[..., 3, 3]
        return out
    generator = _GENERATORS.get(name)
    if generator is None:
        raise ValidationError(f"No adjoint derivative for gate {name!r}.")
    return get_compute_kernel().matmul(generator, matrix)


# ---------------------------------------------------------------------------
# Fast specialized state/costate kernels operating on (M, B, 2^width) arrays
# where M=1 for forward evolution and M=2 for stacked [state, costate] reverse.
# ---------------------------------------------------------------------------


def _angle_scalar_or_vec(val, batch_size):
    """Return float if scalar or B==1, else 1D float64 array of shape (B,)."""
    if isinstance(val, (int, float, np.floating, np.integer)):
        return float(val)
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return float(arr)
    if batch_size == 1 and arr.size == 1:
        return float(arr.ravel()[0])
    return arr


def _squeeze_mat_if_b1(mat, batch_size):
    if batch_size == 1 and mat.ndim == 3 and mat.shape[0] == 1:
        return mat[0]
    return mat


def _kron_mats(a, b):
    """Kronecker product supporting both 2D (d, d) and batched 3D (B, d, d) matrices."""
    if a.ndim == 2 and b.ndim == 2:
        da, db = a.shape[0], b.shape[0]
        return (a[:, None, :, None] * b[None, :, None, :]).reshape(da * db, da * db)
    if a.ndim == 2:
        a = a[None, :, :]
    if b.ndim == 2:
        b = b[None, :, :]
    da, db = a.shape[-1], b.shape[-1]
    return (a[:, :, None, :, None] * b[:, None, :, None, :]).reshape(-1, da * db, da * db)


def _apply_block_multi(arr, buf, K, q_start, k, width):
    """Apply (2^k, 2^k) or (B, 2^k, 2^k) matrix K to contiguous qubits [q_start..q_start+k-1]."""
    M, B = arr.shape[0], arr.shape[1]
    p = 1 << q_start
    d = 1 << k
    s = 1 << (width - q_start - k)
    if K.ndim == 2:
        if s == 1:
            v = arr.reshape(M * B * p, d)
            o = buf.reshape(M * B * p, d)
            np.matmul(v, K.T, out=o)
        else:
            v = arr.reshape(M * B * p, d, s)
            o = buf.reshape(M * B * p, d, s)
            np.matmul(K, v, out=o)
    else:
        if s == 1:
            v = arr.reshape(M, B, p, d)
            o = buf.reshape(M, B, p, d)
            np.matmul(v, K.swapaxes(-1, -2), out=o)
        else:
            v = arr.reshape(M, B, p, d, s)
            o = buf.reshape(M, B, p, d, s)
            np.matmul(K[:, None, :, :], v, out=o)
    return buf, arr


def _apply_diag_1q_inplace(arr, d0, d1, q, width):
    """Apply diagonal 1q gate diag(d0, d1) in-place on (M, B, 2^width)."""
    M, B = arr.shape[0], arr.shape[1]
    p = 1 << q
    s = 1 << (width - 1 - q)
    if np.ndim(d0) == 0 and np.ndim(d1) == 0:
        v = arr.reshape(M * B, p, 2, s)
        if d0 != 1.0:
            v[:, :, 0, :] *= d0
        if d1 != 1.0:
            v[:, :, 1, :] *= d1
    else:
        v = arr.reshape(M, B, p, 2, s)
        if np.ndim(d0) > 0:
            v[:, :, :, 0, :] *= d0[None, :, None, None]
        elif d0 != 1.0:
            v[:, :, :, 0, :] *= d0
        if np.ndim(d1) > 0:
            v[:, :, :, 1, :] *= d1[None, :, None, None]
        elif d1 != 1.0:
            v[:, :, :, 1, :] *= d1


def _adjoint_block_width(arr, qubit_mats, qs, pos: int, end: int, width: int) -> int:
    """Select a contiguous Kronecker block by estimated arithmetic and data movement.

    The additional fused matrix must fit inside a state-sized workspace;
    isolated two-by-two matrices are already covered by adjoint admission.
    """
    start = qs[pos]
    remaining = end - pos
    matrix_lanes = 1
    best_width, best_cost = 1, float("inf")
    # Approximate one state sweep as sixteen complex multiply-adds per
    # amplitude (memory/dispatch cost); contiguous terminal rows amortize
    # matrix dispatch more efficiently. The relative cost, not register
    # width, determines whether fusion is useful.
    for k in range(1, remaining + 1):
        mat = qubit_mats[qs[pos + k - 1]]
        if mat.ndim == 3:
            matrix_lanes = max(matrix_lanes, mat.shape[0])
        dimension = 1 << k
        matrix_bytes = 16 * matrix_lanes * dimension * dimension
        if k > 1 and matrix_bytes > max(64, arr.nbytes):
            break
        suffix = 1 << (width - start - k)
        sweep = 32 if suffix == 1 else 16
        # Dense application needs d operations per amplitude; building the
        # Kronecker matrix adds d**2 operations per matrix lane.
        cost = (arr.size * (sweep + dimension) + matrix_lanes * dimension**2) / k
        if cost < best_cost:
            best_width, best_cost = k, cost
        # Once even arithmetic alone exceeds the best per-wire cost, wider
        # blocks cannot improve it (2**k / k grows for k >= 2).
        if k >= 2 and arr.size * dimension / k > best_cost:
            break
    return best_width


def _apply_1q_layer_fused(arr, buf, qubit_mats, width):
    """Apply a dict {q: mat} of 1-qubit gates (each (2, 2) or (B, 2, 2)) via Kronecker blocks."""
    if not qubit_mats:
        return arr, buf
    qs = sorted(qubit_mats.keys())
    # Split into contiguous runs; choose each block from its actual matrix and state shape.
    i = 0
    n = len(qs)
    while i < n:
        # Find maximal contiguous run starting at q0
        j = i + 1
        while j < n and qs[j] == qs[j - 1] + 1:
            j += 1
        # Process contiguous run qs[i:j] in blocks
        pos = i
        while pos < j:
            q_start = qs[pos]
            rem = j - pos
            # If this is a single isolated diagonal gate, apply in-place!
            if rem == 1:
                U = qubit_mats[q_start]
                if U.ndim == 2 and U[0, 1] == 0.0 and U[1, 0] == 0.0:
                    _apply_diag_1q_inplace(arr, complex(U[0, 0]), complex(U[1, 1]), q_start, width)
                    pos += 1
                    continue
                arr, buf = _apply_block_multi(arr, buf, U, q_start, 1, width)
                pos += 1
                continue
            k = _adjoint_block_width(arr, qubit_mats, qs, pos, j, width)
            K = qubit_mats[qs[pos]]
            for off in range(1, k):
                K = _kron_mats(K, qubit_mats[qs[pos + off]])
            arr, buf = _apply_block_multi(arr, buf, K, q_start, k, width)
            pos += k
        i = j
    return arr, buf


def _apply_cx_inplace(arr, buf, c, t, width):
    """In-place CX using buf as zero-allocation scratch."""
    MB = arr.shape[0] * arr.shape[1]
    if c < t:
        v = arr.reshape(MB, 1 << c, 2, 1 << (t - c - 1), 2, 1 << (width - 1 - t))
        a = v[:, :, 1, :, 0, :]
        b = v[:, :, 1, :, 1, :]
    else:
        v = arr.reshape(MB, 1 << t, 2, 1 << (c - t - 1), 2, 1 << (width - 1 - c))
        a = v[:, :, 0, :, 1, :]
        b = v[:, :, 1, :, 1, :]
    tmp = buf.ravel()[: a.size].reshape(a.shape)
    np.copyto(tmp, a)
    np.copyto(a, b)
    np.copyto(b, tmp)


def _apply_cz_inplace(arr, c, t, width):
    """In-place CZ negating only the |11> quarter of the state."""
    MB = arr.shape[0] * arr.shape[1]
    lo, hi = (c, t) if c < t else (t, c)
    v = arr.reshape(MB, 1 << lo, 2, 1 << (hi - lo - 1), 2, 1 << (width - 1 - hi))
    v[:, :, 1, :, 1, :] *= -1.0


def _apply_swap_inplace(arr, buf, q0, q1, width):
    """In-place SWAP using buf as zero-allocation scratch."""
    MB = arr.shape[0] * arr.shape[1]
    lo, hi = (q0, q1) if q0 < q1 else (q1, q0)
    v = arr.reshape(MB, 1 << lo, 2, 1 << (hi - lo - 1), 2, 1 << (width - 1 - hi))
    a = v[:, :, 0, :, 1, :]
    b = v[:, :, 1, :, 0, :]
    tmp = buf.ravel()[: a.size].reshape(a.shape)
    np.copyto(tmp, a)
    np.copyto(a, b)
    np.copyto(b, tmp)


def _apply_cp_inplace(arr, theta, c, t, width, *, adjoint=False):
    """In-place CP touching only the |11> quarter of the state."""
    M, B = arr.shape[0], arr.shape[1]
    lo, hi = (c, t) if c < t else (t, c)
    angle = _angle_scalar_or_vec(theta, B)
    sign = -1.0 if adjoint else 1.0
    if isinstance(angle, float):
        v = arr.reshape(M * B, 1 << lo, 2, 1 << (hi - lo - 1), 2, 1 << (width - 1 - hi))
        phase = complex(math.cos(angle), sign * math.sin(angle))
        v[:, :, 1, :, 1, :] *= phase
    else:
        v = arr.reshape(M, B, 1 << lo, 2, 1 << (hi - lo - 1), 2, 1 << (width - 1 - hi))
        phase = np.exp((1j * sign) * angle)[None, :, None, None, None]
        v[:, :, :, 1, :, 1, :] *= phase


def _apply_crz_inplace(arr, theta, c, t, width, *, adjoint=False):
    """In-place CRZ touching only the control==1 half of the state."""
    M, B = arr.shape[0], arr.shape[1]
    angle = _angle_scalar_or_vec(theta, B)
    sign = 1.0 if adjoint else -1.0
    if c < t:
        shape = (M, B, 1 << c, 2, 1 << (t - c - 1), 2, 1 << (width - 1 - t))
        v = arr.reshape(shape)
        s0, s1 = v[:, :, :, 1, :, 0, :], v[:, :, :, 1, :, 1, :]
    else:
        shape = (M, B, 1 << t, 2, 1 << (c - t - 1), 2, 1 << (width - 1 - c))
        v = arr.reshape(shape)
        s0, s1 = v[:, :, :, 0, :, 1, :], v[:, :, :, 1, :, 1, :]
    if isinstance(angle, float):
        half = 0.5 * angle
        cs, sn = math.cos(half), sign * math.sin(half)
        s0 *= complex(cs, sn)
        s1 *= complex(cs, -sn)
    else:
        half = 0.5 * angle
        ep = np.exp((1j * sign) * half)[None, :, None, None, None]
        s0 *= ep
        s1 *= ep.conj()


def _apply_c1q_mix_inplace(arr, buf, name, theta, c, t, width, *, adjoint=False):
    """In-place CRX/CRY touching only the control==1 half of the state."""
    M, B = arr.shape[0], arr.shape[1]
    angle = _angle_scalar_or_vec(theta, B)
    if c < t:
        v = arr.reshape(M, B, 1 << c, 2, 1 << (t - c - 1), 2, 1 << (width - 1 - t))
        s0, s1 = v[:, :, :, 1, :, 0, :], v[:, :, :, 1, :, 1, :]
    else:
        v = arr.reshape(M, B, 1 << t, 2, 1 << (c - t - 1), 2, 1 << (width - 1 - c))
        s0, s1 = v[:, :, :, 0, :, 1, :], v[:, :, :, 1, :, 1, :]
    n_el = s0.size
    t0 = buf.ravel()[:n_el].reshape(s0.shape)
    t1 = buf.ravel()[n_el : 2 * n_el].reshape(s1.shape)
    if isinstance(angle, float):
        half = 0.5 * angle
        cs, sn = math.cos(half), math.sin(half)
        if name == "crx":
            off = complex(0.0, sn if adjoint else -sn)
            np.multiply(s0, cs, out=t0)
            t0 += off * s1
            np.multiply(s1, cs, out=t1)
            t1 += off * s0
        else:  # cry
            # Forward: [[c, -s], [s, c]], Adjoint: [[c, s], [-s, c]]
            sgn = 1.0 if adjoint else -1.0
            np.multiply(s0, cs, out=t0)
            t0 += (sgn * sn) * s1
            np.multiply(s1, cs, out=t1)
            t1 -= (sgn * sn) * s0
    else:
        half = 0.5 * angle
        cs = np.cos(half)[None, :, None, None, None]
        sn = np.sin(half)[None, :, None, None, None]
        if name == "crx":
            off = (1j if adjoint else -1j) * sn
            np.multiply(s0, cs, out=t0)
            t0 += off * s1
            np.multiply(s1, cs, out=t1)
            t1 += off * s0
        else:  # cry
            sgn = 1.0 if adjoint else -1.0
            np.multiply(s0, cs, out=t0)
            t0 += (sgn * sn) * s1
            np.multiply(s1, cs, out=t1)
            t1 -= (sgn * sn) * s0
    np.copyto(s0, t0)
    np.copyto(s1, t1)


def _apply_2q_pauli_inplace(arr, buf, name, theta, q0, q1, width, *, adjoint=False):
    """In-place RXX, RYY, RZZ without allocating 4x4 matrices or full state copies."""
    M, B = arr.shape[0], arr.shape[1]
    lo, hi = (q0, q1) if q0 < q1 else (q1, q0)
    angle = _angle_scalar_or_vec(theta, B)
    v = arr.reshape(M, B, 1 << lo, 2, 1 << (hi - lo - 1), 2, 1 << (width - 1 - hi))
    s00 = v[:, :, :, 0, :, 0, :]
    s01 = v[:, :, :, 0, :, 1, :]
    s10 = v[:, :, :, 1, :, 0, :]
    s11 = v[:, :, :, 1, :, 1, :]
    if name == "rzz":
        sign = 1.0 if adjoint else -1.0
        if isinstance(angle, float):
            half = 0.5 * angle
            cs, sn = math.cos(half), sign * math.sin(half)
            ep = complex(cs, sn)
            em = complex(cs, -sn)
        else:
            half = 0.5 * angle
            ep = np.exp((1j * sign) * half)[None, :, None, None, None]
            em = ep.conj()
        s00 *= ep
        s11 *= ep
        s01 *= em
        s10 *= em
        return
    # rxx or ryy: pair (00, 11) and pair (01, 10)
    n_el = s00.size
    t0 = buf.ravel()[:n_el].reshape(s00.shape)
    t1 = buf.ravel()[n_el : 2 * n_el].reshape(s11.shape)
    sgn = 1.0 if adjoint else -1.0
    if isinstance(angle, float):
        half = 0.5 * angle
        cs, sn = math.cos(half), math.sin(half)
        off_01 = complex(0.0, sgn * sn)
        off_00 = complex(0.0, (-sgn if name == "ryy" else sgn) * sn)
    else:
        half = 0.5 * angle
        cs = np.cos(half)[None, :, None, None, None]
        sn = np.sin(half)[None, :, None, None, None]
        off_01 = (1j * sgn) * sn
        off_00 = (1j * (-sgn if name == "ryy" else sgn)) * sn
    # Update (00, 11)
    np.multiply(s00, cs, out=t0)
    t0 += off_00 * s11
    np.multiply(s11, cs, out=t1)
    t1 += off_00 * s00
    np.copyto(s00, t0)
    np.copyto(s11, t1)
    # Update (01, 10)
    np.multiply(s01, cs, out=t0)
    t0 += off_01 * s10
    np.multiply(s10, cs, out=t1)
    t1 += off_01 * s01
    np.copyto(s01, t0)
    np.copyto(s10, t1)


def _apply_general_multi(arr, buf, mat, qubits, width):
    """Apply an arbitrary gate matrix to (M, B, 2^width) via _apply_numpy or _apply_matrix."""
    M, B = arr.shape[0], arr.shape[1]
    if len(qubits) <= 2:
        if mat.ndim == 2:
            flat = arr.reshape(M * B, 1 << width)
            out_flat = buf.reshape(M * B, 1 << width)
            res = _apply_numpy(flat, mat, qubits, width, out=out_flat)
            if res is out_flat:
                return buf, arr
            return res.reshape(M, B, 1 << width), buf
        for m in range(M):
            res = _apply_numpy(arr[m], mat, qubits, width, out=buf[m])
            if res is not buf[m]:
                np.copyto(buf[m], res)
        return buf, arr
    for m in range(M):
        res = _apply_matrix(arr[m], mat, qubits, width, _NUMPY_OPS)
        np.copyto(buf[m], res)
    return buf, arr


def _forward_fast_numpy(circuit, bindings, batch_size):
    """Fast fused forward statevector evolution in pure NumPy."""
    width = circuit.num_qubits
    arr = np.zeros((1, batch_size, 1 << width), dtype=np.complex128)
    arr[0, :, 0] = 1.0
    buf = np.empty_like(arr)
    ops_seq = circuit.operations
    n_ops = len(ops_seq)
    idx = 0
    while idx < n_ops:
        op = ops_seq[idx]
        name = op.name
        if name == "barrier" or name == "id":
            idx += 1
            continue
        # Fuse maximal consecutive run of 1-qubit gates across all qubits
        if len(op.qubits) == 1:
            qubit_mats = {}
            while idx < n_ops:
                op1 = ops_seq[idx]
                n1 = op1.name
                if n1 == "barrier" or n1 == "id":
                    idx += 1
                    continue
                if len(op1.qubits) != 1:
                    break
                q = op1.qubits[0]
                fixed = _FIXED.get(n1)
                if fixed is not None:
                    mat = fixed
                else:
                    params = [_eval_expr(p, bindings) for p in op1.params]
                    mat = _squeeze_mat_if_b1(_numpy_gate_matrix(n1, params, op1.matrix), batch_size)
                prev = qubit_mats.get(q)
                qubit_mats[q] = mat if prev is None else np.matmul(mat, prev)
                idx += 1
            arr, buf = _apply_1q_layer_fused(arr, buf, qubit_mats, width)
            continue
        # Specialized 2-qubit kernels
        if name == "cx":
            _apply_cx_inplace(arr, buf, op.qubits[0], op.qubits[1], width)
        elif name == "cz":
            _apply_cz_inplace(arr, op.qubits[0], op.qubits[1], width)
        elif name == "swap":
            _apply_swap_inplace(arr, buf, op.qubits[0], op.qubits[1], width)
        elif name in _DIRECT_2Q_PAULI_GATES:
            theta = _eval_expr(op.params[0], bindings)
            _apply_2q_pauli_inplace(
                arr, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=False
            )
        elif name == "cp":
            theta = _eval_expr(op.params[0], bindings)
            _apply_cp_inplace(arr, theta, op.qubits[0], op.qubits[1], width, adjoint=False)
        elif name == "crz":
            theta = _eval_expr(op.params[0], bindings)
            _apply_crz_inplace(arr, theta, op.qubits[0], op.qubits[1], width, adjoint=False)
        elif name in ("crx", "cry"):
            theta = _eval_expr(op.params[0], bindings)
            _apply_c1q_mix_inplace(
                arr, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=False
            )
        else:
            fixed = _FIXED.get(name)
            if fixed is not None:
                mat = fixed
            else:
                params = [_eval_expr(p, bindings) for p in op.params]
                mat = _squeeze_mat_if_b1(_numpy_gate_matrix(name, params, op.matrix), batch_size)
            arr, buf = _apply_general_multi(arr, buf, mat, op.qubits, width)
        idx += 1
    return arr[0]


def _apply_diag_block_inplace(arr, diag, q_start, k, width):
    """Apply a constant diagonal (2^k,) unitary to contiguous qubits [q_start..q_start+k-1]."""
    M, B = arr.shape[0], arr.shape[1]
    p = 1 << q_start
    d = 1 << k
    s = 1 << (width - q_start - k)
    v = arr.reshape(M * B, p, d, s)
    v *= diag[None, None, :, None]


def _compose_fixed_block(ops_seq, cluster, block_qubits):
    """Compose a sequence of parameter-free ops on block_qubits into (V, V_dag)."""
    k = len(block_qubits)
    qmap = {q: i for i, q in enumerate(block_qubits)}
    rows = np.eye(1 << k, dtype=np.complex128)
    for g_idx in cluster:
        op = ops_seq[g_idx]
        fixed = _FIXED.get(op.name)
        mat = fixed if fixed is not None else np.asarray(op.matrix, dtype=np.complex128)
        local_qs = tuple(qmap[q] for q in op.qubits)
        if len(local_qs) <= 2:
            rows = _apply_numpy(rows, mat, local_qs, k)
        else:
            rows = _apply_matrix(rows, mat, local_qs, k, _NUMPY_OPS)
    V = np.ascontiguousarray(rows.T, dtype=np.complex128)
    V_dag = np.ascontiguousarray(rows.conj(), dtype=np.complex128)
    return V, V_dag


def _compile_nonparam_region(ops_seq, start, stop, width):
    """Compile ops_seq[start:stop] (parameter-free) into fused blocks and fast ops."""
    items = []
    i = start
    while i < stop:
        op = ops_seq[i]
        name = op.name
        if name == "barrier" or name == "id":
            i += 1
            continue
        # Only fuse strictly constant (parameter-free) gates of arity <= 3
        if op.params or len(op.qubits) > 3 or (name not in _FIXED and op.matrix is None):
            items.append(("op", i, i, i))
            i += 1
            continue
        cluster = [i]
        qset = set(op.qubits)
        q_lo = min(qset)
        q_hi = max(qset)
        j = i + 1
        while j < stop:
            opj = ops_seq[j]
            nj = opj.name
            if nj == "barrier" or nj == "id":
                j += 1
                continue
            if opj.params or len(opj.qubits) > 3 or (nj not in _FIXED and opj.matrix is None):
                break
            opj_qs = set(opj.qubits)
            new_qset = qset | opj_qs
            new_lo = min(new_qset)
            new_hi = max(new_qset)
            new_span = new_hi - new_lo + 1
            overlaps = bool(qset & opj_qs)
            # Avoid inflating a 2q block to 3q by absorbing a disjoint gate that belongs to the next
            # block;
            # allow disjoint merge only at the bottom 4 qubits where a single 16x16 matmul saves a
            # pass.
            can_contig = (new_span <= 3 and (overlaps or len(qset) == 1)) or (
                new_span <= 4 and new_lo >= width - 4
            )
            can_pair = len(new_qset) == 2 and (overlaps or len(qset) == 1)
            if not (can_contig or can_pair):
                break
            cluster.append(j)
            qset = new_qset
            q_lo = new_lo
            q_hi = new_hi
            j += 1

        m = len(cluster)
        span = q_hi - q_lo + 1
        first_idx = cluster[0]
        last_idx = cluster[-1]
        if m == 1:
            items.append(("op", first_idx, last_idx, cluster[0]))
        elif len(qset) == 1:
            V, V_dag = _compose_fixed_block(ops_seq, cluster, (q_lo,))
            if not np.allclose(V, _EYE_2, atol=1e-14):
                items.append(("fused_contig", first_idx, last_idx, q_lo, 1, V, V_dag))
        elif span <= 3 or (span == 4 and q_lo >= width - 4):
            has_non_perm = any(ops_seq[g].name not in ("cx", "cz", "swap") for g in cluster)
            should_fuse = (
                (span == 2 and m >= 2)
                or (span == 3 and (m >= 3 or has_non_perm or q_lo >= width - 4))
                or (span == 4 and q_lo >= width - 4 and (m >= 3 or has_non_perm))
            )
            if should_fuse:
                block_qs = tuple(range(q_lo, q_hi + 1))
                V, V_dag = _compose_fixed_block(ops_seq, cluster, block_qs)
                d = 1 << span
                if not np.allclose(V, np.eye(d, dtype=np.complex128), atol=1e-14):
                    diag = np.diag(V)
                    if np.max(np.abs(V - np.diag(diag))) <= 1e-14:
                        items.append(
                            (
                                "fused_diag",
                                first_idx,
                                last_idx,
                                q_lo,
                                span,
                                np.ascontiguousarray(diag, dtype=np.complex128),
                                np.ascontiguousarray(diag.conj(), dtype=np.complex128),
                            )
                        )
                    else:
                        items.append(("fused_contig", first_idx, last_idx, q_lo, span, V, V_dag))
            else:
                for g in cluster:
                    items.append(("op", g, g, g))
        elif len(qset) == 2 and m >= 2:
            block_qs = (q_lo, q_hi)
            V, V_dag = _compose_fixed_block(ops_seq, cluster, block_qs)
            if not np.allclose(V, np.eye(4, dtype=np.complex128), atol=1e-14):
                items.append(("fused_2q", first_idx, last_idx, block_qs, V, V_dag))
        else:
            for g in cluster:
                items.append(("op", g, g, g))
        i = j
    return items


def _compile_circuit_schedule(circuit):
    """Compile circuit operations into fused 1q layers, fused non-param blocks, and param ops."""
    ops_seq = circuit.operations
    width = circuit.num_qubits
    n_ops = len(ops_seq)
    schedule = []
    idx = 0
    while idx < n_ops:
        op = ops_seq[idx]
        name = op.name
        if name == "barrier" or name == "id":
            idx += 1
            continue
        # Maximal consecutive 1-qubit layer (may mix fixed and parametric 1q gates)
        if len(op.qubits) == 1:
            start = idx
            layer_ops_by_q = {}
            all_fixed = True
            while idx < n_ops:
                op1 = ops_seq[idx]
                n1 = op1.name
                if n1 == "barrier" or n1 == "id":
                    idx += 1
                    continue
                if len(op1.qubits) != 1:
                    break
                if op1.params or (n1 not in _FIXED and op1.matrix is None):
                    all_fixed = False
                layer_ops_by_q.setdefault(op1.qubits[0], []).append(idx)
                idx += 1
            end = idx - 1
            if all_fixed:
                fwd_mats = {}
                inv_mats = {}
                for q, idxs in layer_ops_by_q.items():
                    V, V_dag = _compose_fixed_block(ops_seq, idxs, (q,))
                    if not np.allclose(V, _EYE_2, atol=1e-14):
                        fwd_mats[q] = V
                        inv_mats[q] = V_dag
                if fwd_mats:
                    schedule.append(("1q_fixed", start, end, fwd_mats, inv_mats))
            else:
                rev_by_q = {q: tuple(reversed(idxs)) for q, idxs in layer_ops_by_q.items()}
                fwd_by_q = {q: tuple(idxs) for q, idxs in layer_ops_by_q.items()}
                schedule.append(("1q_layer", start, end, fwd_by_q, rev_by_q))
            continue

        # Check if we are entering a parameter-free multi-qubit region
        if not op.params and len(op.qubits) <= 3 and (name in _FIXED or op.matrix is not None):
            region_start = idx
            while idx < n_ops:
                opj = ops_seq[idx]
                nj = opj.name
                if nj == "barrier" or nj == "id":
                    idx += 1
                    continue
                if opj.params or len(opj.qubits) > 3 or (nj not in _FIXED and opj.matrix is None):
                    break
                idx += 1
            schedule.extend(_compile_nonparam_region(ops_seq, region_start, idx, width))
            continue

        # Parameterized (or >3q) multi-qubit gate
        schedule.append(("op", idx, idx, idx))
        idx += 1
    return tuple(schedule)


def _forward_scheduled_numpy(circuit, bindings, batch_size, schedule):
    """Fast forward statevector evolution using precompiled fused gate blocks."""
    width = circuit.num_qubits
    ops_seq = circuit.operations
    arr = np.zeros((1, batch_size, 1 << width), dtype=np.complex128)
    arr[0, :, 0] = 1.0
    buf = np.empty_like(arr)
    for item in schedule:
        kind = item[0]
        if kind == "1q_fixed":
            arr, buf = _apply_1q_layer_fused(arr, buf, item[3], width)
        elif kind == "1q_layer":
            qubit_mats = {}
            for q, idxs in item[3].items():
                acc = None
                for op_idx in idxs:
                    op1 = ops_seq[op_idx]
                    fixed = _FIXED.get(op1.name)
                    if fixed is not None:
                        mat = fixed
                    else:
                        params = [_eval_expr(p, bindings) for p in op1.params]
                        mat = _squeeze_mat_if_b1(
                            _numpy_gate_matrix(op1.name, params, op1.matrix), batch_size
                        )
                    acc = mat if acc is None else np.matmul(mat, acc)
                qubit_mats[q] = acc
            arr, buf = _apply_1q_layer_fused(arr, buf, qubit_mats, width)
        elif kind == "fused_contig":
            _, _, _, q_lo, span, V, _ = item
            arr, buf = _apply_block_multi(arr, buf, V, q_lo, span, width)
        elif kind == "fused_diag":
            _, _, _, q_lo, span, diag, _ = item
            _apply_diag_block_inplace(arr, diag, q_lo, span, width)
        elif kind == "fused_2q":
            _, _, _, block_qs, V, _ = item
            arr, buf = _apply_general_multi(arr, buf, V, block_qs, width)
        else:
            op = ops_seq[item[3]]
            name = op.name
            if name == "cx":
                _apply_cx_inplace(arr, buf, op.qubits[0], op.qubits[1], width)
            elif name == "cz":
                _apply_cz_inplace(arr, op.qubits[0], op.qubits[1], width)
            elif name == "swap":
                _apply_swap_inplace(arr, buf, op.qubits[0], op.qubits[1], width)
            elif name in _DIRECT_2Q_PAULI_GATES:
                theta = _eval_expr(op.params[0], bindings)
                _apply_2q_pauli_inplace(
                    arr, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=False
                )
            elif name == "cp":
                theta = _eval_expr(op.params[0], bindings)
                _apply_cp_inplace(arr, theta, op.qubits[0], op.qubits[1], width, adjoint=False)
            elif name == "crz":
                theta = _eval_expr(op.params[0], bindings)
                _apply_crz_inplace(arr, theta, op.qubits[0], op.qubits[1], width, adjoint=False)
            elif name in ("crx", "cry"):
                theta = _eval_expr(op.params[0], bindings)
                _apply_c1q_mix_inplace(
                    arr, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=False
                )
            else:
                fixed = _FIXED.get(name)
                if fixed is not None:
                    mat = fixed
                else:
                    params = [_eval_expr(p, bindings) for p in op.params]
                    mat = _squeeze_mat_if_b1(
                        _numpy_gate_matrix(name, params, op.matrix), batch_size
                    )
                arr, buf = _apply_general_multi(arr, buf, mat, op.qubits, width)
    return arr[0]


def _forward(circuit, bindings, batch_size, *, max_memory_mb=None, _schedule=None):
    if not circuit.operations:
        state = np.zeros((batch_size, 1 << circuit.num_qubits), dtype=np.complex128)
        state[:, 0] = 1.0
        return state
    if _apply_matrix is _DEFAULT_APPLY_MATRIX and _cpu_kernels is None:
        if _schedule is not None:
            return _forward_scheduled_numpy(circuit, bindings, batch_size, _schedule)
        return _forward_fast_numpy(circuit, bindings, batch_size)
    state = np.zeros((batch_size, 1 << circuit.num_qubits), dtype=np.complex128)
    state[:, 0] = 1.0
    apply_fn = None if _apply_matrix is _DEFAULT_APPLY_MATRIX else _apply_matrix
    return _evolve_fused(
        state,
        list(circuit.operations),
        bindings,
        circuit.num_qubits,
        _NUMPY_OPS,
        max_memory_mb,
        apply_matrix=apply_fn,
    )


def _weighted_pauli_action_groups(state, groups):
    result = np.zeros_like(state)
    if not groups:
        return result
    width = state.shape[-1]
    rows = max(1, state.size // width)
    tile = max(1, (1 << 20) // (80 * rows + 48))
    for start in range(0, width, tile):
        stop = min(width, start + tile)
        index = np.arange(start, stop, dtype=np.int64)
        for flip, phases in groups.items():
            source = index ^ flip if flip else index
            total = 0
            for sign, weight in phases:
                total = total + (
                    np.where(_numpy_parity(source, sign), -weight, weight) if sign else weight
                )
            amplitudes = state[..., source] if flip else state[..., start:stop]
            result[..., start:stop] += amplitudes * total
    return result


def _weighted_pauli_action(state, terms):
    """Gather one amplitude tile per X mask, sharing it across all Z phases."""
    groups = {}
    for word, coefficient in terms:
        if not np.isfinite(coefficient).all():
            raise ValidationError("Adjoint readout coefficients exceed finite real precision.")
        if np.any(coefficient):
            flip, sign = _masks(word[::-1])
            weight = np.asarray(coefficient)[..., None] * (1j ** word.count("Y"))
            groups.setdefault(flip, []).append((sign, weight))
    return _weighted_pauli_action_groups(state, groups)


def _costate(state, observables, cotangents, *, _precomputed=None):
    if _precomputed is not None:
        # _precomputed: tuple of (word, flip, sign, y_phase, tuple of (obs_idx, coeff))
        groups = {}
        for _, flip, sign, y_phase, obs_entries in _precomputed:
            coeff = None
            for j, c in obs_entries:
                term = cotangents[:, j] * c
                coeff = term if coeff is None else coeff + term
            if not np.isfinite(coeff).all():
                raise ValidationError("Adjoint readout coefficients exceed finite real precision.")
            if np.any(coeff):
                weight = coeff[..., None] * y_phase
                groups.setdefault(flip, []).append((sign, weight))
        return _weighted_pauli_action_groups(state, groups)
    terms = {}
    for j, observable in enumerate(observables):
        for term in _pauli_terms(observable):
            word = _dense_word(term)
            terms[word] = terms.get(word, 0.0) + cotangents[:, j] * term.coefficient
    return _weighted_pauli_action(state, terms.items())


def _compile_fast_observables(observables, jvp_obs):
    """Classify observables into specialized O(2^n) fast-path descriptors."""
    specs = []
    for obs, obs_groups in zip(observables, jvp_obs, strict=True):
        terms = []
        for term in _pauli_terms(obs):
            coeff = float(term.coefficient)
            if coeff != 0.0:
                terms.append((_dense_word(term), coeff))
        if not terms:
            specs.append(("zero",))
            continue
        if len(terms) == 1:
            word, coeff = terms[0]
            active = [(q, ch) for q, ch in enumerate(word) if ch != "I"]
            if not active:
                specs.append(("id", coeff))
            elif len(active) == 1:
                specs.append(("1q", active[0][0], active[0][1], coeff))
            elif len(active) == 2 and active[0][1] == "Z" and active[1][1] == "Z":
                specs.append(("zz", active[0][0], active[1][0], coeff))
            elif all(ch == "Z" for _, ch in active):
                specs.append(("diag", ((word, coeff),)))
            else:
                specs.append(("general", obs_groups))
            continue
        if all(all(ch == "I" or ch == "Z" for ch in word) for word, _ in terms):
            specs.append(("diag", tuple(terms)))
        else:
            specs.append(("general", obs_groups))
    return tuple(specs)


def _build_diagonal_vector(diag_terms, width):
    """Build real float64 diagonal vector of length 2^width for a sum of Pauli-Z strings."""
    diag = np.zeros(1 << width, dtype=np.float64)
    for word, coeff in diag_terms:
        z_qs = [q for q, ch in enumerate(word) if ch == "Z"]
        nz = len(z_qs)
        if nz == 0:
            diag += coeff
        elif nz == 1:
            q = z_qs[0]
            v = diag.reshape(1 << q, 2, 1 << (width - 1 - q))
            v[:, 0, :] += coeff
            v[:, 1, :] -= coeff
        elif nz == 2:
            lo, hi = z_qs[0], z_qs[1]
            v = diag.reshape(1 << lo, 2, 1 << (hi - lo - 1), 2, 1 << (width - 1 - hi))
            v[:, 0, :, 0, :] += coeff
            v[:, 1, :, 1, :] += coeff
            v[:, 0, :, 1, :] -= coeff
            v[:, 1, :, 0, :] -= coeff
        else:
            vec = np.array([coeff], dtype=np.float64)
            for ch in reversed(word):
                if ch == "Z":
                    vec = np.concatenate((vec, -vec))
                else:
                    vec = np.concatenate((vec, vec))
            diag += vec
    return diag


def _apply_obs_spec_into(state, obs_spec, width, out, diag_cache, obs_idx, max_diag_bytes):
    """Apply a single compiled observable to state (B, 2^n) or (2^n,) writing directly into out."""
    kind = obs_spec[0]
    if kind == "zero":
        out.fill(0.0)
        return
    if kind == "id":
        np.multiply(state, obs_spec[1], out=out)
        return
    if kind == "1q":
        _, q, ch, coeff = obs_spec
        shape = (-1, 1 << q, 2, 1 << (width - 1 - q))
        sv = state.reshape(shape)
        ov = out.reshape(shape)
        if ch == "Z":
            if coeff == 1.0:
                np.copyto(ov[:, :, 0, :], sv[:, :, 0, :])
                np.negative(sv[:, :, 1, :], out=ov[:, :, 1, :])
            else:
                np.multiply(sv[:, :, 0, :], coeff, out=ov[:, :, 0, :])
                np.multiply(sv[:, :, 1, :], -coeff, out=ov[:, :, 1, :])
        elif ch == "X":
            if coeff == 1.0:
                np.copyto(ov[:, :, 0, :], sv[:, :, 1, :])
                np.copyto(ov[:, :, 1, :], sv[:, :, 0, :])
            else:
                np.multiply(sv[:, :, 1, :], coeff, out=ov[:, :, 0, :])
                np.multiply(sv[:, :, 0, :], coeff, out=ov[:, :, 1, :])
        else:  # Y
            np.multiply(sv[:, :, 1, :], complex(0.0, -coeff), out=ov[:, :, 0, :])
            np.multiply(sv[:, :, 0, :], complex(0.0, coeff), out=ov[:, :, 1, :])
        return
    if kind == "zz":
        _, lo, hi, coeff = obs_spec
        shape = (-1, 1 << lo, 2, 1 << (hi - lo - 1), 2, 1 << (width - 1 - hi))
        sv = state.reshape(shape)
        ov = out.reshape(shape)
        if coeff == 1.0:
            np.copyto(ov[:, :, 0, :, 0, :], sv[:, :, 0, :, 0, :])
            np.copyto(ov[:, :, 1, :, 1, :], sv[:, :, 1, :, 1, :])
            np.negative(sv[:, :, 0, :, 1, :], out=ov[:, :, 0, :, 1, :])
            np.negative(sv[:, :, 1, :, 0, :], out=ov[:, :, 1, :, 0, :])
        else:
            np.multiply(sv[:, :, 0, :, 0, :], coeff, out=ov[:, :, 0, :, 0, :])
            np.multiply(sv[:, :, 1, :, 1, :], coeff, out=ov[:, :, 1, :, 1, :])
            np.multiply(sv[:, :, 0, :, 1, :], -coeff, out=ov[:, :, 0, :, 1, :])
            np.multiply(sv[:, :, 1, :, 0, :], -coeff, out=ov[:, :, 1, :, 0, :])
        return
    if kind == "diag":
        diag = diag_cache.get(obs_idx)
        if diag is None:
            diag = _build_diagonal_vector(obs_spec[1], width)
            if (len(diag_cache) + 1) * diag.nbytes <= max_diag_bytes:
                diag_cache[obs_idx] = diag
        np.multiply(state, diag, out=out)
        return
    # General Pauli sum fallback
    res = _weighted_pauli_action_groups(state, dict(obs_spec[1]))
    np.copyto(out, res)


def _costate_fast(
    state, observables, cotangents, fast_obs, width, diag_cache, max_diag_bytes, precomputed
):
    """Fast specialized costate construction for single/multi/diagonal observables."""
    B, K = cotangents.shape
    if K == 1:
        spec = fast_obs[0]
        kind = spec[0]
        if kind != "general":
            out = np.empty_like(state)
            _apply_obs_spec_into(state, spec, width, out, diag_cache, 0, max_diag_bytes)
            w = cotangents[:, 0]
            if not np.isfinite(w).all():
                raise ValidationError("Adjoint readout coefficients exceed finite real precision.")
            if B == 1:
                w0 = float(w[0])
                if w0 != 1.0:
                    out *= w0
            else:
                out *= w[:, None]
            return out
    elif B == 1:
        nz = np.flatnonzero(cotangents[0] != 0.0)
        if nz.size == 1:
            j = int(nz[0])
            spec = fast_obs[j]
            if spec[0] != "general":
                w0 = float(cotangents[0, j])
                if not math.isfinite(w0):
                    raise ValidationError(
                        "Adjoint readout coefficients exceed finite real precision."
                    )
                out = np.empty_like(state)
                _apply_obs_spec_into(state, spec, width, out, diag_cache, j, max_diag_bytes)
                if w0 != 1.0:
                    out *= w0
                return out
    return _costate(state, observables, cotangents, _precomputed=precomputed)


def _jvp_observable_dot_fast(
    state, tangent, obs_spec, pre_obs, width, diag_cache, max_diag_bytes, obs_idx
):
    """Zero-copy real-part inner product 2 * Re(<tangent | O | state>) for specialized
    observables.
    """
    kind = obs_spec[0]
    B = state.shape[0]
    if kind == "zero":
        return np.zeros(B, dtype=np.float64)
    if kind == "id":
        coeff = obs_spec[1]
        if B == 1:
            return np.array([2.0 * coeff * np.vdot(tangent[0], state[0]).real], dtype=np.float64)
        re = np.einsum("bi,bi->b", tangent.real, state.real) + np.einsum(
            "bi,bi->b", tangent.imag, state.imag
        )
        return (2.0 * coeff) * re
    if kind == "1q":
        _, q, ch, coeff = obs_spec
        prefix = 1 << q
        suffix = 1 << (width - 1 - q)
        if B == 1 and prefix == 1:
            sv = state.reshape(2, suffix)
            tv = tangent.reshape(2, suffix)
            if ch == "Z":
                val = np.vdot(tv[0], sv[0]).real - np.vdot(tv[1], sv[1]).real
            elif ch == "X":
                val = np.vdot(tv[0], sv[1]).real + np.vdot(tv[1], sv[0]).real
            else:  # Y: <t0 | (-i) s1> + <t1 | (i) s0> -> Re = Im<t0|s1> - Im<t1|s0>
                val = np.vdot(tv[0], sv[1]).imag - np.vdot(tv[1], sv[0]).imag
            return np.array([2.0 * coeff * val], dtype=np.float64)
        sv = state.reshape(B, prefix, 2, suffix)
        tv = tangent.reshape(B, prefix, 2, suffix)
        s0, s1 = sv[:, :, 0, :], sv[:, :, 1, :]
        t0, t1 = tv[:, :, 0, :], tv[:, :, 1, :]
        if ch == "Z":
            re0 = np.einsum("bps,bps->b", t0.real, s0.real) + np.einsum(
                "bps,bps->b", t0.imag, s0.imag
            )
            re1 = np.einsum("bps,bps->b", t1.real, s1.real) + np.einsum(
                "bps,bps->b", t1.imag, s1.imag
            )
            return (2.0 * coeff) * (re0 - re1)
        if ch == "X":
            re01 = np.einsum("bps,bps->b", t0.real, s1.real) + np.einsum(
                "bps,bps->b", t0.imag, s1.imag
            )
            re10 = np.einsum("bps,bps->b", t1.real, s0.real) + np.einsum(
                "bps,bps->b", t1.imag, s0.imag
            )
            return (2.0 * coeff) * (re01 + re10)
        # Y
        im01 = np.einsum("bps,bps->b", t0.real, s1.imag) - np.einsum("bps,bps->b", t0.imag, s1.real)
        im10 = np.einsum("bps,bps->b", t1.real, s0.imag) - np.einsum("bps,bps->b", t1.imag, s0.real)
        return (2.0 * coeff) * (im01 - im10)
    if kind == "diag":
        diag = diag_cache.get(obs_idx)
        if diag is None:
            diag = _build_diagonal_vector(obs_spec[1], width)
            if (len(diag_cache) + 1) * diag.nbytes <= max_diag_bytes:
                diag_cache[obs_idx] = diag
        re_prod = tangent.real * state.real + tangent.imag * state.imag
        return 2.0 * (re_prod @ diag)
    return _jvp_observable_dot(state, tangent, pre_obs)


def _direct_1q_grad(name, state, costate, q, width):
    """Compute 2 * Re(<costate | G | state>) directly on zero-copy views."""
    b = state.shape[0]
    prefix = 1 << q
    suffix = 1 << (width - 1 - q)
    if b == 1 and prefix == 1:
        sv = state.reshape(2, suffix)
        cv = costate.reshape(2, suffix)
        s0, s1 = sv[0], sv[1]
        c0, c1 = cv[0], cv[1]
        if name == "rz":
            return np.array([np.vdot(c0, s0).imag - np.vdot(c1, s1).imag], dtype=np.float64)
        if name == "rx":
            return np.array([np.vdot(c0, s1).imag + np.vdot(c1, s0).imag], dtype=np.float64)
        if name == "ry":
            return np.array([np.vdot(c1, s0).real - np.vdot(c0, s1).real], dtype=np.float64)
        return np.array([-2.0 * np.vdot(c1, s1).imag], dtype=np.float64)
    sv = state.reshape(b, prefix, 2, suffix)
    cv = costate.reshape(b, prefix, 2, suffix)
    s0, s1 = sv[:, :, 0, :], sv[:, :, 1, :]
    c0, c1 = cv[:, :, 0, :], cv[:, :, 1, :]
    if name == "rz":
        im0 = np.einsum("bps,bps->b", c0.real, s0.imag) - np.einsum("bps,bps->b", c0.imag, s0.real)
        im1 = np.einsum("bps,bps->b", c1.real, s1.imag) - np.einsum("bps,bps->b", c1.imag, s1.real)
        return im0 - im1
    if name == "rx":
        im01 = np.einsum("bps,bps->b", c0.real, s1.imag) - np.einsum("bps,bps->b", c0.imag, s1.real)
        im10 = np.einsum("bps,bps->b", c1.real, s0.imag) - np.einsum("bps,bps->b", c1.imag, s0.real)
        return im01 + im10
    if name == "ry":
        if suffix > 1:
            return np.einsum("bps,bps->b", c1.view(np.float64), s0.view(np.float64)) - np.einsum(
                "bps,bps->b", c0.view(np.float64), s1.view(np.float64)
            )
        re10 = np.einsum("bps,bps->b", c1.real, s0.real) + np.einsum("bps,bps->b", c1.imag, s0.imag)
        re01 = np.einsum("bps,bps->b", c0.real, s1.real) + np.einsum("bps,bps->b", c0.imag, s1.imag)
        return re10 - re01
    # name == "p"
    im1 = np.einsum("bps,bps->b", c1.real, s1.imag) - np.einsum("bps,bps->b", c1.imag, s1.real)
    return -2.0 * im1


def _direct_c1q_grad(name, state, costate, control, target, width):
    """Compute 2 * Re(<costate | (|1><1|_c x G_t) | state>) on zero-copy views."""
    b = state.shape[0]
    if control < target:
        shape = (
            b,
            1 << control,
            2,
            1 << (target - control - 1),
            2,
            1 << (width - 1 - target),
        )
        sv = state.reshape(shape)
        cv = costate.reshape(shape)
        s0, s1 = sv[:, :, 1, :, 0, :], sv[:, :, 1, :, 1, :]
        c0, c1 = cv[:, :, 1, :, 0, :], cv[:, :, 1, :, 1, :]
    else:
        shape = (
            b,
            1 << target,
            2,
            1 << (control - target - 1),
            2,
            1 << (width - 1 - control),
        )
        sv = state.reshape(shape)
        cv = costate.reshape(shape)
        s0, s1 = sv[:, :, 0, :, 1, :], sv[:, :, 1, :, 1, :]
        c0, c1 = cv[:, :, 0, :, 1, :], cv[:, :, 1, :, 1, :]
    if name == "crz":
        im0 = np.einsum("bpqs,bpqs->b", c0.real, s0.imag) - np.einsum(
            "bpqs,bpqs->b", c0.imag, s0.real
        )
        im1 = np.einsum("bpqs,bpqs->b", c1.real, s1.imag) - np.einsum(
            "bpqs,bpqs->b", c1.imag, s1.real
        )
        return im0 - im1
    if name == "crx":
        im01 = np.einsum("bpqs,bpqs->b", c0.real, s1.imag) - np.einsum(
            "bpqs,bpqs->b", c0.imag, s1.real
        )
        im10 = np.einsum("bpqs,bpqs->b", c1.real, s0.imag) - np.einsum(
            "bpqs,bpqs->b", c1.imag, s0.real
        )
        return im01 + im10
    if name == "cry":
        re10 = np.einsum("bpqs,bpqs->b", c1.real, s0.real) + np.einsum(
            "bpqs,bpqs->b", c1.imag, s0.imag
        )
        re01 = np.einsum("bpqs,bpqs->b", c0.real, s1.real) + np.einsum(
            "bpqs,bpqs->b", c0.imag, s1.imag
        )
        return re10 - re01
    # name == "cp"
    im1 = np.einsum("bpqs,bpqs->b", c1.real, s1.imag) - np.einsum("bpqs,bpqs->b", c1.imag, s1.real)
    return -2.0 * im1


def _direct_2q_pauli_grad(name, state, costate, q0, q1, width):
    """Compute 2 * Re(<costate | (-i/2)(P x P) | state>) = Im(<costate | P x P | state>)."""
    b = state.shape[0]
    lo, hi = (q0, q1) if q0 < q1 else (q1, q0)
    shape = (
        b,
        1 << lo,
        2,
        1 << (hi - lo - 1),
        2,
        1 << (width - 1 - hi),
    )
    sv = state.reshape(shape)
    cv = costate.reshape(shape)
    s00, s01 = sv[:, :, 0, :, 0, :], sv[:, :, 0, :, 1, :]
    s10, s11 = sv[:, :, 1, :, 0, :], sv[:, :, 1, :, 1, :]
    c00, c01 = cv[:, :, 0, :, 0, :], cv[:, :, 0, :, 1, :]
    c10, c11 = cv[:, :, 1, :, 0, :], cv[:, :, 1, :, 1, :]

    def _im_dot(ca, sb):
        return np.einsum("bpqs,bpqs->b", ca.real, sb.imag) - np.einsum(
            "bpqs,bpqs->b", ca.imag, sb.real
        )

    if name == "rzz":
        return _im_dot(c00, s00) - _im_dot(c01, s01) - _im_dot(c10, s10) + _im_dot(c11, s11)
    if name == "rxx":
        return _im_dot(c00, s11) + _im_dot(c01, s10) + _im_dot(c10, s01) + _im_dot(c11, s00)
    # name == "ryy"
    return -_im_dot(c00, s11) + _im_dot(c01, s10) + _im_dot(c10, s01) - _im_dot(c11, s00)


def _local_grad_1q(before, costate, q, width):
    b = before.shape[0]
    prefix = 1 << q
    suffix = 1 << (width - 1 - q)
    if b == 1 and prefix == 1:
        bv = before.reshape(2, suffix)
        cv = costate.reshape(2, suffix)
        return np.array(
            [
                [
                    [np.vdot(cv[0], bv[0]), np.vdot(cv[0], bv[1])],
                    [np.vdot(cv[1], bv[0]), np.vdot(cv[1], bv[1])],
                ]
            ],
            dtype=np.complex128,
        )
    bv = before.reshape(b, prefix, 2, suffix)
    cv = costate.reshape(b, prefix, 2, suffix)
    if prefix == 1:
        return np.matmul(cv[:, 0].conj(), bv[:, 0].swapaxes(-1, -2))
    if suffix == 1:
        return np.matmul(cv[..., 0].conj().swapaxes(-1, -2), bv[..., 0])
    if suffix >= prefix:
        return np.matmul(cv.conj(), bv.swapaxes(-1, -2)).sum(axis=1)
    return np.matmul(cv.transpose(0, 3, 2, 1).conj(), bv.transpose(0, 3, 1, 2)).sum(axis=1)


def _gram_block_1q(state, costate_conj, q_start, k, width):
    """Compute k 1-qubit 2x2 Gram matrices M_q[b, i, j] = <c_i | s_j> in one RAM pass."""
    b = state.shape[0]
    p = 1 << q_start
    d = 1 << k
    suf = 1 << (width - q_start - k)
    if p == 1:
        cv = costate_conj.reshape(b, d, suf)
        sv = state.reshape(b, d, suf)
        G = np.matmul(cv, sv.swapaxes(-1, -2))
    elif suf == 1:
        cv = costate_conj.reshape(b, p, d)
        sv = state.reshape(b, p, d)
        G = np.matmul(cv.swapaxes(-1, -2), sv)
    elif suf >= 16 or suf >= p:
        cv = costate_conj.reshape(b, p, d, suf)
        sv = state.reshape(b, p, d, suf)
        G = np.matmul(cv, sv.swapaxes(-1, -2)).sum(axis=1)
    else:
        cv = costate_conj.reshape(b, p, d, suf).transpose(0, 3, 2, 1)
        sv = state.reshape(b, p, d, suf).transpose(0, 3, 1, 2)
        G = np.matmul(cv, sv).sum(axis=1)
    if k == 1:
        return [G]
    out = []
    for r in range(k):
        pre = 1 << r
        post = 1 << (k - 1 - r)
        Gr = G.reshape(b, pre, 2, post, pre, 2, post)
        out.append(np.einsum("baicajc->bij", Gr))
    return out


def _gram_block_1q_multi_obs(state_conj_1d, costates_kd, q_start, k, width):
    """Compute k 1-qubit Gram matrices M_q[m, i, j] = <c_{m,i} | s_j> for K costates vs 1 state."""
    K = costates_kd.shape[0]
    p = 1 << q_start
    d = 1 << k
    suf = 1 << (width - q_start - k)
    if p == 1:
        G = (
            np.matmul(costates_kd.reshape(K * d, suf), state_conj_1d.reshape(d, suf).T)
            .reshape(K, d, d)
            .conj()
        )
    elif suf == 1:
        G = np.matmul(
            costates_kd.reshape(K, p, d).swapaxes(-1, -2), state_conj_1d.reshape(p, d)
        ).conj()
    elif suf >= 16 or suf >= p:
        G = (
            np.matmul(
                costates_kd.reshape(K, p, d, suf),
                state_conj_1d.reshape(1, p, d, suf).swapaxes(-1, -2),
            )
            .sum(axis=1)
            .conj()
        )
    else:
        G = (
            np.matmul(
                costates_kd.reshape(K, p, d, suf).transpose(0, 3, 2, 1),
                state_conj_1d.reshape(1, p, d, suf).transpose(0, 3, 1, 2),
            )
            .sum(axis=1)
            .conj()
        )
    if k == 1:
        return [G]
    out = []
    for r in range(k):
        pre = 1 << r
        post = 1 << (k - 1 - r)
        Gr = G.reshape(K, pre, 2, post, pre, 2, post)
        out.append(np.einsum("baicajc->bij", Gr))
    return out


def _direct_1q_grad_multi_obs(name, state_1d, costates_kd, q, width):
    """Compute 2 * Re(<costate_m | G | state>) for K costates against 1 primal state."""
    K = costates_kd.shape[0]
    prefix = 1 << q
    suffix = 1 << (width - 1 - q)
    if prefix == 1:
        sv = state_1d.reshape(2, suffix)
        cv = costates_kd.reshape(K, 2, suffix)
        s0c, s1c = sv[0].conj(), sv[1].conj()
        c0, c1 = cv[:, 0, :], cv[:, 1, :]
        if name == "rz":
            return (c1 @ s1c).imag - (c0 @ s0c).imag
        if name == "rx":
            return -((c0 @ s1c).imag + (c1 @ s0c).imag)
        if name == "ry":
            return (c1 @ s0c).real - (c0 @ s1c).real
        return 2.0 * (c1 @ s1c).imag
    sv = state_1d.reshape(prefix, 2, suffix)
    cv = costates_kd.reshape(K, prefix, 2, suffix)
    s0, s1 = sv[:, 0, :], sv[:, 1, :]
    c0, c1 = cv[:, :, 0, :], cv[:, :, 1, :]
    if name == "rz":
        im0 = np.einsum("kps,ps->k", c0.real, s0.imag) - np.einsum("kps,ps->k", c0.imag, s0.real)
        im1 = np.einsum("kps,ps->k", c1.real, s1.imag) - np.einsum("kps,ps->k", c1.imag, s1.real)
        return im0 - im1
    if name == "rx":
        im01 = np.einsum("kps,ps->k", c0.real, s1.imag) - np.einsum("kps,ps->k", c0.imag, s1.real)
        im10 = np.einsum("kps,ps->k", c1.real, s0.imag) - np.einsum("kps,ps->k", c1.imag, s0.real)
        return im01 + im10
    if name == "ry":
        re10 = np.einsum("kps,ps->k", c1.real, s0.real) + np.einsum("kps,ps->k", c1.imag, s0.imag)
        re01 = np.einsum("kps,ps->k", c0.real, s1.real) + np.einsum("kps,ps->k", c0.imag, s1.imag)
        return re10 - re01
    im1 = np.einsum("kps,ps->k", c1.real, s1.imag) - np.einsum("kps,ps->k", c1.imag, s1.real)
    return -2.0 * im1


def _direct_c1q_grad_multi_obs(name, state_1d, costates_kd, control, target, width):
    """Compute 2 * Re(<costate_m | (|1><1|_c x G_t) | state>) for K costates vs 1 state."""
    K = costates_kd.shape[0]
    if control < target:
        s_shape = (1 << control, 2, 1 << (target - control - 1), 2, 1 << (width - 1 - target))
        sv = state_1d.reshape(s_shape)
        cv = costates_kd.reshape((K,) + s_shape)
        s0, s1 = sv[:, 1, :, 0, :], sv[:, 1, :, 1, :]
        c0, c1 = cv[:, :, 1, :, 0, :], cv[:, :, 1, :, 1, :]
    else:
        s_shape = (1 << target, 2, 1 << (control - target - 1), 2, 1 << (width - 1 - control))
        sv = state_1d.reshape(s_shape)
        cv = costates_kd.reshape((K,) + s_shape)
        s0, s1 = sv[:, 0, :, 1, :], sv[:, 1, :, 1, :]
        c0, c1 = cv[:, :, 0, :, 1, :], cv[:, :, 1, :, 1, :]
    if name == "crz":
        im0 = np.einsum("kpqs,pqs->k", c0.real, s0.imag) - np.einsum(
            "kpqs,pqs->k", c0.imag, s0.real
        )
        im1 = np.einsum("kpqs,pqs->k", c1.real, s1.imag) - np.einsum(
            "kpqs,pqs->k", c1.imag, s1.real
        )
        return im0 - im1
    if name == "crx":
        im01 = np.einsum("kpqs,pqs->k", c0.real, s1.imag) - np.einsum(
            "kpqs,pqs->k", c0.imag, s1.real
        )
        im10 = np.einsum("kpqs,pqs->k", c1.real, s0.imag) - np.einsum(
            "kpqs,pqs->k", c1.imag, s0.real
        )
        return im01 + im10
    if name == "cry":
        re10 = np.einsum("kpqs,pqs->k", c1.real, s0.real) + np.einsum(
            "kpqs,pqs->k", c1.imag, s0.imag
        )
        re01 = np.einsum("kpqs,pqs->k", c0.real, s1.real) + np.einsum(
            "kpqs,pqs->k", c0.imag, s1.imag
        )
        return re10 - re01
    im1 = np.einsum("kpqs,pqs->k", c1.real, s1.imag) - np.einsum("kpqs,pqs->k", c1.imag, s1.real)
    return -2.0 * im1


def _direct_2q_pauli_grad_multi_obs(name, state_1d, costates_kd, q0, q1, width):
    """Compute 2 * Re(<costate_m | (-i/2)(P x P) | state>) for K costates vs 1 state."""
    K = costates_kd.shape[0]
    lo, hi = (q0, q1) if q0 < q1 else (q1, q0)
    s_shape = (1 << lo, 2, 1 << (hi - lo - 1), 2, 1 << (width - 1 - hi))
    sv = state_1d.reshape(s_shape)
    cv = costates_kd.reshape((K,) + s_shape)
    s00, s01 = sv[:, 0, :, 0, :], sv[:, 0, :, 1, :]
    s10, s11 = sv[:, 1, :, 0, :], sv[:, 1, :, 1, :]
    c00, c01 = cv[:, :, 0, :, 0, :], cv[:, :, 0, :, 1, :]
    c10, c11 = cv[:, :, 1, :, 0, :], cv[:, :, 1, :, 1, :]

    def _im_dot(ca, sb):
        return np.einsum("kpqs,pqs->k", ca.real, sb.imag) - np.einsum(
            "kpqs,pqs->k", ca.imag, sb.real
        )

    if name == "rzz":
        return _im_dot(c00, s00) - _im_dot(c01, s01) - _im_dot(c10, s10) + _im_dot(c11, s11)
    if name == "rxx":
        return _im_dot(c00, s11) + _im_dot(c01, s10) + _im_dot(c10, s01) + _im_dot(c11, s00)
    return -_im_dot(c00, s11) + _im_dot(c01, s10) + _im_dot(c10, s01) - _im_dot(c11, s00)


def _eval_1q_layer_reverse(
    layer_ops_by_q, ops_seq, derivatives, bindings, sc, buf, result, width, is_last_layer
):
    """Evaluate gradients for a commuting 1-qubit layer and uncompute all qubits in fused blocks."""
    B = sc.shape[1]
    state = sc[0]
    costate = sc[1]

    # Identify qubits that have at least one parametric gate in this layer
    param_qs = sorted(
        q for q, idx_list in layer_ops_by_q.items() if any(derivatives[idx] for idx in idx_list)
    )

    # Compute 2x2 Gram matrices M_q for all parametric qubits using multi-qubit partial-trace blocks
    grams = {}
    costate_conj = None
    i = 0
    n_pq = len(param_qs)
    while i < n_pq:
        q0 = param_qs[i]
        # Fast path: single isolated qubit with a single direct 1q gate (no Gram matrix needed!)
        idx_list = layer_ops_by_q[q0]
        if (
            (i + 1 == n_pq or param_qs[i + 1] != q0 + 1)
            and len(idx_list) == 1
            and ops_seq[idx_list[0]].name in _DIRECT_1Q_GATES
        ):
            i += 1
            continue
        if costate_conj is None:
            # Reuse buf[0] as zero-allocation conjugate scratch before uncomputation uses buf
            costate_conj = buf[0]
            np.conjugate(costate, out=costate_conj)
        # Contiguous run of parametric qubits
        j = i + 1
        while j < n_pq and param_qs[j] == param_qs[j - 1] + 1:
            j += 1
        pos = i
        while pos < j:
            q_start = param_qs[pos]
            rem = j - pos
            if q_start >= width - 4:
                k = min(4, rem)
            else:
                k = min(2, rem)
                if q_start + k == width - 1 and rem == k + 1:
                    k += 1
            ms = _gram_block_1q(state, costate_conj, q_start, k, width)
            for off in range(k):
                grams[param_qs[pos + off]] = ms[off]
            pos += k
        i = j

    # Walk each qubit's reverse chain using its 2x2 Gram matrix and accumulate its fused inverse V
    uncompute_mats = {}
    for q, idx_list in layer_ops_by_q.items():
        M = grams.get(q)
        if M is None and any(derivatives[idx] for idx in idx_list):
            # Isolated single direct 1q gate path
            idx = idx_list[0]
            op = ops_seq[idx]
            name = op.name
            local = _direct_1q_grad(name, state, costate, q, width)
            _, coefficients = derivatives[idx][0]
            for position, coefficient in coefficients:
                result[:, position] += local * _eval_expr(coefficient, bindings)
            if not is_last_layer:
                params = [_eval_expr(p, bindings) for p in op.params]
                mat = _squeeze_mat_if_b1(_numpy_gate_matrix(name, params, op.matrix), B)
                uncompute_mats[q] = mat.conj().swapaxes(-1, -2)
            continue

        # Find earliest parametric gate position in idx_list (which is in reverse circuit order)
        last_param_pos = -1
        for pos, idx in enumerate(idx_list):
            if derivatives[idx]:
                last_param_pos = pos

        V = None  # None represents identity I_2
        for pos, idx in enumerate(idx_list):
            if is_last_layer and pos > last_param_pos:
                break
            op = ops_seq[idx]
            name = op.name
            angles = derivatives[idx]
            fixed_inv = _FIXED_INV.get(name)
            if fixed_inv is not None and not angles:
                inv = fixed_inv
                params = None
                mat = None
            else:
                params = [_eval_expr(p, bindings) for p in op.params]
                mat = _squeeze_mat_if_b1(_numpy_gate_matrix(name, params, op.matrix), B)
                inv = mat.conj().swapaxes(-1, -2)

            if angles:
                gen = _GEN_1Q_ALL.get(name)
                if gen is not None:
                    # dU @ U^\dagger = gen (constant 2x2)
                    if V is None:
                        W = gen
                    else:
                        V_dag = V.conj().swapaxes(-1, -2)
                        W = np.matmul(np.matmul(V_dag, gen), V)
                    local = 2.0 * np.real(np.einsum("...ij,...ij->...", M, W))
                    _, coefficients = angles[0]
                    for position, coefficient in coefficients:
                        result[:, position] += local * _eval_expr(coefficient, bindings)
                    if not (is_last_layer and pos == last_param_pos):
                        V = inv if V is None else np.matmul(inv, V)
                else:
                    # General 1q parametric gate (e.g. u / u3)
                    V_new = inv if V is None else np.matmul(inv, V)
                    V_old_dag = None if V is None else V.conj().swapaxes(-1, -2)
                    for index, coefficients in angles:
                        dU = _squeeze_mat_if_b1(_derivative_matrix(name, params, index, mat), B)
                        W = np.matmul(dU, V_new)
                        if V_old_dag is not None:
                            W = np.matmul(V_old_dag, W)
                        local = 2.0 * np.real(np.einsum("...ij,...ij->...", M, W))
                        for position, coefficient in coefficients:
                            result[:, position] += local * _eval_expr(coefficient, bindings)
                    V = V_new
            else:
                V = inv if V is None else np.matmul(inv, V)

        if not is_last_layer and V is not None:
            uncompute_mats[q] = V

    if is_last_layer or not uncompute_mats:
        return sc, buf
    return _apply_1q_layer_fused(sc, buf, uncompute_mats, width)


def _eval_1q_layer_reverse_multi_obs(
    layer_ops_by_q, ops_seq, derivatives, bindings, sc, buf, result, width, is_last_layer
):
    """Evaluate gradients for K costates simultaneously in a 1q layer and uncompute
    (1+K) vectors.
    """
    state_1d = sc[0, 0]
    costates_kd = sc[1:, 0]

    param_qs = sorted(
        q for q, idx_list in layer_ops_by_q.items() if any(derivatives[idx] for idx in idx_list)
    )

    grams = {}
    state_conj = None
    i = 0
    n_pq = len(param_qs)
    while i < n_pq:
        q0 = param_qs[i]
        idx_list = layer_ops_by_q[q0]
        if (
            (i + 1 == n_pq or param_qs[i + 1] != q0 + 1)
            and len(idx_list) == 1
            and ops_seq[idx_list[0]].name in _DIRECT_1Q_GATES
        ):
            i += 1
            continue
        if state_conj is None:
            # Conjugate ONLY the single primal state (K times less work than conjugating costates)
            state_conj = buf[0, 0]
            np.conjugate(state_1d, out=state_conj)
        j = i + 1
        while j < n_pq and param_qs[j] == param_qs[j - 1] + 1:
            j += 1
        pos = i
        while pos < j:
            q_start = param_qs[pos]
            rem = j - pos
            if q_start >= width - 4:
                k = min(4, rem)
            else:
                k = min(2, rem)
                if q_start + k == width - 1 and rem == k + 1:
                    k += 1
            ms = _gram_block_1q_multi_obs(state_conj, costates_kd, q_start, k, width)
            for off in range(k):
                grams[param_qs[pos + off]] = ms[off]
            pos += k
        i = j

    uncompute_mats = {}
    for q, idx_list in layer_ops_by_q.items():
        M = grams.get(q)
        if M is None and any(derivatives[idx] for idx in idx_list):
            idx = idx_list[0]
            op = ops_seq[idx]
            name = op.name
            local = _direct_1q_grad_multi_obs(name, state_1d, costates_kd, q, width)
            _, coefficients = derivatives[idx][0]
            for position, coefficient in coefficients:
                result[:, position] += local * float(_eval_expr(coefficient, bindings))
            if not is_last_layer:
                params = [float(_eval_expr(p, bindings)) for p in op.params]
                mat = _squeeze_mat_if_b1(_numpy_gate_matrix(name, params, op.matrix), 1)
                uncompute_mats[q] = mat.conj().swapaxes(-1, -2)
            continue

        last_param_pos = -1
        for pos, idx in enumerate(idx_list):
            if derivatives[idx]:
                last_param_pos = pos

        V = None
        for pos, idx in enumerate(idx_list):
            if is_last_layer and pos > last_param_pos:
                break
            op = ops_seq[idx]
            name = op.name
            angles = derivatives[idx]
            fixed_inv = _FIXED_INV.get(name)
            if fixed_inv is not None and not angles:
                inv = fixed_inv
                params = None
                mat = None
            else:
                params = [float(_eval_expr(p, bindings)) for p in op.params]
                mat = _squeeze_mat_if_b1(_numpy_gate_matrix(name, params, op.matrix), 1)
                inv = mat.conj().swapaxes(-1, -2)

            if angles:
                gen = _GEN_1Q_ALL.get(name)
                if gen is not None:
                    if V is None:
                        W = gen
                    else:
                        V_dag = V.conj().swapaxes(-1, -2)
                        W = np.matmul(np.matmul(V_dag, gen), V)
                    local = 2.0 * np.real(np.einsum("kij,ij->k", M, W))
                    _, coefficients = angles[0]
                    for position, coefficient in coefficients:
                        result[:, position] += local * float(_eval_expr(coefficient, bindings))
                    if not (is_last_layer and pos == last_param_pos):
                        V = inv if V is None else np.matmul(inv, V)
                else:
                    V_new = inv if V is None else np.matmul(inv, V)
                    V_old_dag = None if V is None else V.conj().swapaxes(-1, -2)
                    for index, coefficients in angles:
                        dU = _squeeze_mat_if_b1(_derivative_matrix(name, params, index, mat), 1)
                        W = np.matmul(dU, V_new)
                        if V_old_dag is not None:
                            W = np.matmul(V_old_dag, W)
                        local = 2.0 * np.real(np.einsum("kij,ij->k", M, W))
                        for position, coefficient in coefficients:
                            result[:, position] += local * float(_eval_expr(coefficient, bindings))
                    V = V_new
            else:
                V = inv if V is None else np.matmul(inv, V)

        if not is_last_layer and V is not None:
            uncompute_mats[q] = V

    if is_last_layer or not uncompute_mats:
        return sc, buf
    return _apply_1q_layer_fused(sc, buf, uncompute_mats, width)


def _reverse_multi_observable_numpy(
    ops_seq, width, bindings_scalar, sc, buf, derivatives, first_active, size, *, schedule
):
    """Single-pass BLAS Level-3 reverse sweep for (1 + K) stacked [state, costate_0..K-1]."""
    K = sc.shape[0] - 1
    result = np.zeros((K, size), dtype=np.float64)
    # Find the earliest schedule item that contains first_active
    first_item = 0
    for si, item in enumerate(schedule):
        if item[2] >= first_active:
            first_item = si
            break

    for si in range(len(schedule) - 1, first_item - 1, -1):
        item = schedule[si]
        kind = item[0]
        is_last = si == first_item

        if kind == "1q_fixed":
            if not is_last:
                sc, buf = _apply_1q_layer_fused(sc, buf, item[4], width)
            continue
        if kind == "fused_contig":
            if not is_last:
                _, _, _, q_lo, span, _, V_dag = item
                sc, buf = _apply_block_multi(sc, buf, V_dag, q_lo, span, width)
            continue
        if kind == "fused_diag":
            if not is_last:
                _, _, _, q_lo, span, _, diag_conj = item
                _apply_diag_block_inplace(sc, diag_conj, q_lo, span, width)
            continue
        if kind == "fused_2q":
            if not is_last:
                _, _, _, block_qs, _, V_dag = item
                sc, buf = _apply_general_multi(sc, buf, V_dag, block_qs, width)
            continue
        if kind == "1q_layer":
            rev_by_q = item[4]
            if is_last and item[1] < first_active:
                # Filter out ops before first_active when subset parameters skip early ops
                rev_by_q = {
                    q: tuple(i for i in idxs if i >= first_active) for q, idxs in rev_by_q.items()
                }
                rev_by_q = {q: idxs for q, idxs in rev_by_q.items() if idxs}
            sc, buf = _eval_1q_layer_reverse_multi_obs(
                rev_by_q, ops_seq, derivatives, bindings_scalar, sc, buf, result, width, is_last
            )
            continue

        # Single op
        idx = item[3]
        op = ops_seq[idx]
        name = op.name
        angles = derivatives[idx]

        if name in _DIRECT_2Q_PAULI_GATES:
            if angles:
                local = _direct_2q_pauli_grad_multi_obs(
                    name, sc[0, 0], sc[1:, 0], op.qubits[0], op.qubits[1], width
                )
                _, coefficients = angles[0]
                for position, coefficient in coefficients:
                    result[:, position] += local * float(_eval_expr(coefficient, bindings_scalar))
            if is_last:
                break
            theta = float(_eval_expr(op.params[0], bindings_scalar))
            _apply_2q_pauli_inplace(
                sc, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=True
            )
            continue

        if name in _DIRECT_C1Q_GATES:
            if angles:
                local = _direct_c1q_grad_multi_obs(
                    name, sc[0, 0], sc[1:, 0], op.qubits[0], op.qubits[1], width
                )
                _, coefficients = angles[0]
                for position, coefficient in coefficients:
                    result[:, position] += local * float(_eval_expr(coefficient, bindings_scalar))
            if is_last:
                break
            theta = float(_eval_expr(op.params[0], bindings_scalar))
            if name == "cp":
                _apply_cp_inplace(sc, theta, op.qubits[0], op.qubits[1], width, adjoint=True)
            elif name == "crz":
                _apply_crz_inplace(sc, theta, op.qubits[0], op.qubits[1], width, adjoint=True)
            else:
                _apply_c1q_mix_inplace(
                    sc, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=True
                )
            continue

        if not angles:
            if is_last:
                break
            if name == "cx":
                _apply_cx_inplace(sc, buf, op.qubits[0], op.qubits[1], width)
                continue
            if name == "cz":
                _apply_cz_inplace(sc, op.qubits[0], op.qubits[1], width)
                continue
            if name == "swap":
                _apply_swap_inplace(sc, buf, op.qubits[0], op.qubits[1], width)
                continue

        fixed_inv = _FIXED_INV.get(name)
        if fixed_inv is not None and not angles:
            inverse = fixed_inv
            params = None
            matrix = None
        else:
            params = [float(_eval_expr(p, bindings_scalar)) for p in op.params]
            matrix = _squeeze_mat_if_b1(_numpy_gate_matrix(name, params, op.matrix), 1)
            inverse = matrix.conj().swapaxes(-1, -2)

        if angles:
            before = (
                _apply_numpy(sc[0], inverse, op.qubits, width, out=buf[0])
                if len(op.qubits) <= 2
                else _apply_matrix(sc[0], inverse, op.qubits, width, _NUMPY_OPS)
            )
            deriv_mats = [
                (coefficients, _derivative_matrix(name, params, index, matrix))
                for index, coefficients in angles
            ]
            for m_idx in range(K):
                local_grad = matrix_cotangent(
                    before, sc[1 + m_idx], op.qubits, width, _NUMPY_OPS
                ).conj()
                for coefficients, derivative in deriv_mats:
                    local = float(
                        2.0 * np.real(np.einsum("...ij,...ij->...", local_grad, derivative))[0]
                    )
                    for position, coefficient in coefficients:
                        result[m_idx, position] += local * float(
                            _eval_expr(coefficient, bindings_scalar)
                        )
            if is_last:
                break
            if before is not buf[0]:
                np.copyto(buf[0], before)
            next_c, _ = _apply_general_multi(sc[1:], buf[1:], inverse, op.qubits, width)
            if next_c is not buf[1:]:
                np.copyto(buf[1:], next_c)
            sc, buf = buf, sc
        else:
            if is_last:
                break
            sc, buf = _apply_general_multi(sc, buf, inverse, op.qubits, width)

    if not np.isfinite(result).all():
        raise ValidationError("Adjoint derivatives exceed finite real precision.")
    return result


def _reverse_scheduled_numpy(
    ops_seq, width, bindings, state, costate, derivatives, first_active, size, schedule
):
    """Reverse sweep using precompiled fused non-parameterized gate blocks & stacked [state,
    costate].
    """
    B = state.shape[0]
    result = np.zeros((B, size), dtype=np.float64)

    sc = np.empty((2, B, 1 << width), dtype=np.complex128)
    np.copyto(sc[0], state)
    np.copyto(sc[1], costate)
    buf = np.empty_like(sc)

    first_item = 0
    for si, item in enumerate(schedule):
        if item[2] >= first_active:
            first_item = si
            break

    for si in range(len(schedule) - 1, first_item - 1, -1):
        item = schedule[si]
        kind = item[0]
        is_last = si == first_item

        if kind == "1q_fixed":
            if not is_last:
                sc, buf = _apply_1q_layer_fused(sc, buf, item[4], width)
            continue
        if kind == "fused_contig":
            if not is_last:
                _, _, _, q_lo, span, _, V_dag = item
                sc, buf = _apply_block_multi(sc, buf, V_dag, q_lo, span, width)
            continue
        if kind == "fused_diag":
            if not is_last:
                _, _, _, q_lo, span, _, diag_conj = item
                _apply_diag_block_inplace(sc, diag_conj, q_lo, span, width)
            continue
        if kind == "fused_2q":
            if not is_last:
                _, _, _, block_qs, _, V_dag = item
                sc, buf = _apply_general_multi(sc, buf, V_dag, block_qs, width)
            continue
        if kind == "1q_layer":
            rev_by_q = item[4]
            if is_last and item[1] < first_active:
                rev_by_q = {
                    q: tuple(i for i in idxs if i >= first_active) for q, idxs in rev_by_q.items()
                }
                rev_by_q = {q: idxs for q, idxs in rev_by_q.items() if idxs}
            sc, buf = _eval_1q_layer_reverse(
                rev_by_q, ops_seq, derivatives, bindings, sc, buf, result, width, is_last
            )
            continue

        idx = item[3]
        op = ops_seq[idx]
        name = op.name
        angles = derivatives[idx]

        if name in _DIRECT_2Q_PAULI_GATES:
            if angles:
                local = _direct_2q_pauli_grad(name, sc[0], sc[1], op.qubits[0], op.qubits[1], width)
                _, coefficients = angles[0]
                for position, coefficient in coefficients:
                    result[:, position] += local * _eval_expr(coefficient, bindings)
            if is_last:
                break
            theta = _eval_expr(op.params[0], bindings)
            _apply_2q_pauli_inplace(
                sc, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=True
            )
            continue

        if name in _DIRECT_C1Q_GATES:
            if angles:
                local = _direct_c1q_grad(name, sc[0], sc[1], op.qubits[0], op.qubits[1], width)
                _, coefficients = angles[0]
                for position, coefficient in coefficients:
                    result[:, position] += local * _eval_expr(coefficient, bindings)
            if is_last:
                break
            theta = _eval_expr(op.params[0], bindings)
            if name == "cp":
                _apply_cp_inplace(sc, theta, op.qubits[0], op.qubits[1], width, adjoint=True)
            elif name == "crz":
                _apply_crz_inplace(sc, theta, op.qubits[0], op.qubits[1], width, adjoint=True)
            else:
                _apply_c1q_mix_inplace(
                    sc, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=True
                )
            continue

        if not angles:
            if is_last:
                break
            if name == "cx":
                _apply_cx_inplace(sc, buf, op.qubits[0], op.qubits[1], width)
                continue
            if name == "cz":
                _apply_cz_inplace(sc, op.qubits[0], op.qubits[1], width)
                continue
            if name == "swap":
                _apply_swap_inplace(sc, buf, op.qubits[0], op.qubits[1], width)
                continue

        fixed_inv = _FIXED_INV.get(name)
        if fixed_inv is not None and not angles:
            inverse = fixed_inv
            params = None
            matrix = None
        else:
            params = [_eval_expr(p, bindings) for p in op.params]
            matrix = _squeeze_mat_if_b1(_numpy_gate_matrix(name, params, op.matrix), B)
            inverse = matrix.conj().swapaxes(-1, -2)

        if angles:
            before = (
                _apply_numpy(sc[0], inverse, op.qubits, width, out=buf[0])
                if len(op.qubits) <= 2
                else _apply_matrix(sc[0], inverse, op.qubits, width, _NUMPY_OPS)
            )
            local_grad = matrix_cotangent(before, sc[1], op.qubits, width, _NUMPY_OPS).conj()
            for index, coefficients in angles:
                derivative = _derivative_matrix(name, params, index, matrix)
                local = 2.0 * np.real(np.einsum("...ij,...ij->...", local_grad, derivative))
                for position, coefficient in coefficients:
                    result[:, position] += local * _eval_expr(coefficient, bindings)
            if is_last:
                break
            if before is not buf[0]:
                np.copyto(buf[0], before)
            next_costate = (
                _apply_numpy(sc[1], inverse, op.qubits, width, out=buf[1])
                if len(op.qubits) <= 2
                else _apply_matrix(sc[1], inverse, op.qubits, width, _NUMPY_OPS)
            )
            if next_costate is not buf[1]:
                np.copyto(buf[1], next_costate)
            sc, buf = buf, sc
        else:
            if is_last:
                break
            sc, buf = _apply_general_multi(sc, buf, inverse, op.qubits, width)

    if not np.isfinite(result).all():
        raise ValidationError("Adjoint derivatives exceed finite real precision.")
    return result


def _reverse_fast_numpy(
    ops_seq, width, bindings, state, costate, derivatives, first_active, size, *, _schedule=None
):
    """High-performance reverse sweep using commuting 1q layer fusion & stacked (state, costate)."""
    if _schedule is not None:
        return _reverse_scheduled_numpy(
            ops_seq, width, bindings, state, costate, derivatives, first_active, size, _schedule
        )
    B = state.shape[0]
    result = np.zeros((B, size), dtype=np.float64)

    # Stack [state, costate] into a single (2, B, 2^width) workspace (never mutating inputs)
    sc = np.empty((2, B, 1 << width), dtype=np.complex128)
    np.copyto(sc[0], state)
    np.copyto(sc[1], costate)
    buf = np.empty_like(sc)

    idx = len(ops_seq) - 1
    while idx >= first_active:
        op = ops_seq[idx]
        name = op.name
        if name == "barrier" or name == "id":
            idx -= 1
            continue

        # Maximal commuting 1-qubit layer
        if len(op.qubits) == 1:
            layer_ops_by_q = {}
            while idx >= first_active:
                op1 = ops_seq[idx]
                n1 = op1.name
                if n1 == "barrier" or n1 == "id":
                    idx -= 1
                    continue
                if len(op1.qubits) != 1:
                    break
                layer_ops_by_q.setdefault(op1.qubits[0], []).append(idx)
                idx -= 1
            is_last_layer = idx < first_active
            sc, buf = _eval_1q_layer_reverse(
                layer_ops_by_q,
                ops_seq,
                derivatives,
                bindings,
                sc,
                buf,
                result,
                width,
                is_last_layer,
            )
            continue

        angles = derivatives[idx]
        is_last = idx == first_active

        # Fast direct-gradient 2-qubit Pauli rotations (rxx, ryy, rzz)
        if name in _DIRECT_2Q_PAULI_GATES:
            if angles:
                local = _direct_2q_pauli_grad(name, sc[0], sc[1], op.qubits[0], op.qubits[1], width)
                _, coefficients = angles[0]
                for position, coefficient in coefficients:
                    result[:, position] += local * _eval_expr(coefficient, bindings)
            if is_last:
                break
            theta = _eval_expr(op.params[0], bindings)
            _apply_2q_pauli_inplace(
                sc, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=True
            )
            idx -= 1
            continue

        # Fast direct-gradient controlled-1q rotations (crx, cry, crz, cp)
        if name in _DIRECT_C1Q_GATES:
            if angles:
                local = _direct_c1q_grad(name, sc[0], sc[1], op.qubits[0], op.qubits[1], width)
                _, coefficients = angles[0]
                for position, coefficient in coefficients:
                    result[:, position] += local * _eval_expr(coefficient, bindings)
            if is_last:
                break
            theta = _eval_expr(op.params[0], bindings)
            if name == "cp":
                _apply_cp_inplace(sc, theta, op.qubits[0], op.qubits[1], width, adjoint=True)
            elif name == "crz":
                _apply_crz_inplace(sc, theta, op.qubits[0], op.qubits[1], width, adjoint=True)
            else:
                _apply_c1q_mix_inplace(
                    sc, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=True
                )
            idx -= 1
            continue

        # Specialized non-parametric 2-qubit kernels (cx, cz, swap)
        if not angles:
            if name == "cx":
                if not is_last:
                    _apply_cx_inplace(sc, buf, op.qubits[0], op.qubits[1], width)
                idx -= 1
                continue
            if name == "cz":
                if not is_last:
                    _apply_cz_inplace(sc, op.qubits[0], op.qubits[1], width)
                idx -= 1
                continue
            if name == "swap":
                if not is_last:
                    _apply_swap_inplace(sc, buf, op.qubits[0], op.qubits[1], width)
                idx -= 1
                continue

        # General multi-qubit gate fallback
        fixed_inv = _FIXED_INV.get(name)
        if fixed_inv is not None and not angles:
            inverse = fixed_inv
            params = None
            matrix = None
        else:
            params = [_eval_expr(p, bindings) for p in op.params]
            matrix = _squeeze_mat_if_b1(_numpy_gate_matrix(name, params, op.matrix), B)
            inverse = matrix.conj().swapaxes(-1, -2)

        if angles:
            # Need before = U^\dagger |state> and unmodified costate for matrix_cotangent
            before = (
                _apply_numpy(sc[0], inverse, op.qubits, width, out=buf[0])
                if len(op.qubits) <= 2
                else _apply_matrix(sc[0], inverse, op.qubits, width, _NUMPY_OPS)
            )
            local_grad = matrix_cotangent(before, sc[1], op.qubits, width, _NUMPY_OPS).conj()
            for index, coefficients in angles:
                derivative = _derivative_matrix(name, params, index, matrix)
                local = 2.0 * np.real(np.einsum("...ij,...ij->...", local_grad, derivative))
                for position, coefficient in coefficients:
                    result[:, position] += local * _eval_expr(coefficient, bindings)
            if is_last:
                break
            if before is not buf[0]:
                np.copyto(buf[0], before)
            next_costate = (
                _apply_numpy(sc[1], inverse, op.qubits, width, out=buf[1])
                if len(op.qubits) <= 2
                else _apply_matrix(sc[1], inverse, op.qubits, width, _NUMPY_OPS)
            )
            if next_costate is not buf[1]:
                np.copyto(buf[1], next_costate)
            sc, buf = buf, sc
        else:
            if is_last:
                break
            sc, buf = _apply_general_multi(sc, buf, inverse, op.qubits, width)
        idx -= 1

    if not np.isfinite(result).all():
        raise ValidationError("Adjoint derivatives exceed finite real precision.")
    return result


def _reverse(circuit, bindings, state, costate, derivatives, size, *, _schedule=None):
    result = np.zeros((state.shape[0], size))
    ops_seq = circuit.operations
    width = circuit.num_qubits
    first_active = -1
    for i, angles in enumerate(derivatives):
        if angles:
            first_active = i
            break
    if first_active < 0:
        return result

    orig_state = state
    orig_costate = costate
    state_buf = None
    costate_buf = None
    fast_apply = _apply_matrix is _DEFAULT_APPLY_MATRIX

    def _run_c_segment(seg_ops, s_arr, c_arr, has_earlier):
        run_ops = [(0, 1, (0,), _EYE_2, ())] + seg_ops if has_earlier else seg_ops
        n_g = len(run_ops)
        op_types = np.fromiter((t[0] for t in run_ops), dtype=np.int32, count=n_g)
        arities = np.fromiter((t[1] for t in run_ops), dtype=np.int32, count=n_g)
        qubits_arr = np.zeros((n_g, 2), dtype=np.int32)
        offsets = np.empty(n_g, dtype=np.int64)
        total_m = 0
        for gi, (_, ar, qs, inv, _) in enumerate(run_ops):
            qubits_arr[gi, 0] = qs[0]
            if ar == 2:
                qubits_arr[gi, 1] = qs[1]
            offsets[gi] = total_m
            total_m += inv.size
        flat_inv = np.concatenate([t[3].reshape(-1) for t in run_ops]).astype(
            np.complex128, copy=False
        )
        out_grads = np.zeros((s_arr.shape[0], n_g), dtype=np.float64)
        _cpu_kernels.adjoint_vjp_tape(
            s_arr, c_arr, op_types, arities, qubits_arr, flat_inv, offsets, out_grads, True
        )
        start_gi = 1 if has_earlier else 0
        for gi in range(start_gi, n_g):
            ty, _, _, _, angles = run_ops[gi]
            if 1 <= ty <= 4 and angles:
                local = out_grads[:, gi]
                _, coefficients = angles[0]
                for position, coefficient in coefficients:
                    result[:, position] += local * _eval_expr(coefficient, bindings)

    if (
        fast_apply
        and _cpu_kernels is not None
        and hasattr(_cpu_kernels, "adjoint_vjp_tape")
        and state.ndim == 2
        and costate.ndim == 2
        and state.dtype == np.dtype("complex128")
        and costate.dtype == np.dtype("complex128")
        and state.shape[0] >= 1
    ):
        _op_type_map = {"rz": 1, "rx": 2, "ry": 3, "p": 4}
        segments = []
        cur_c = []
        for idx in range(first_active, len(ops_seq)):
            op = ops_seq[idx]
            name = op.name
            if name == "barrier":
                continue
            angles = derivatives[idx]
            ar = len(op.qubits)
            c_entry = None
            if 1 <= ar <= 2:
                ty = (
                    _op_type_map.get(name, -1)
                    if angles
                    else (5 if name == "cx" else (6 if name == "cz" else 0))
                )
                if ty >= 0:
                    fixed_inv = _FIXED_INV.get(name)
                    if fixed_inv is not None and not angles:
                        c_entry = (ty, ar, op.qubits, fixed_inv, angles)
                    else:
                        params = [_eval_expr(p, bindings) for p in op.params]
                        mat = _numpy_gate_matrix(name, params, op.matrix)
                        if mat.ndim == 3 and mat.shape[0] == 1:
                            mat = mat[0]
                        if mat.ndim == 2:
                            inv = np.ascontiguousarray(mat.conj().T, dtype=np.complex128)
                            c_entry = (ty, ar, op.qubits, inv, angles)
            if c_entry is not None:
                cur_c.append((idx, c_entry))
            else:
                if cur_c:
                    segments.append(("c", cur_c))
                    cur_c = []
                segments.append(("py", idx))
        if cur_c:
            segments.append(("c", cur_c))

        if len(segments) == 1 and segments[0][0] == "c":
            s_work = np.array(state, dtype=np.complex128, copy=True, order="C")
            c_work = np.array(costate, dtype=np.complex128, copy=True, order="C")
            _run_c_segment([item[1] for item in segments[0][1]], s_work, c_work, False)
            if not np.isfinite(result).all():
                raise ValidationError("Adjoint derivatives exceed finite real precision.")
            return result

        if any(kind == "c" and len(payload) >= 2 for kind, payload in segments):
            state = np.array(state, dtype=np.complex128, copy=True, order="C")
            costate = np.array(costate, dtype=np.complex128, copy=True, order="C")
            for seg_pos in range(len(segments) - 1, -1, -1):
                kind, payload = segments[seg_pos]
                has_earlier = seg_pos > 0
                if kind == "c":
                    if len(payload) >= 2:
                        if not state.flags.c_contiguous or not state.flags.writeable:
                            state = np.array(state, dtype=np.complex128, copy=True, order="C")
                        if not costate.flags.c_contiguous or not costate.flags.writeable:
                            costate = np.array(costate, dtype=np.complex128, copy=True, order="C")
                        _run_c_segment([item[1] for item in payload], state, costate, has_earlier)
                        continue
                    py_indices = [item[0] for item in reversed(payload)]
                else:
                    py_indices = [payload]
                for idx in py_indices:
                    op = ops_seq[idx]
                    name = op.name
                    angles = derivatives[idx]
                    is_last = idx == first_active
                    if angles and name in _DIRECT_GRAD_GATES:
                        if name in _DIRECT_1Q_GATES:
                            local = _direct_1q_grad(name, state, costate, op.qubits[0], width)
                        elif name in _DIRECT_C1Q_GATES:
                            local = _direct_c1q_grad(
                                name, state, costate, op.qubits[0], op.qubits[1], width
                            )
                        else:
                            local = _direct_2q_pauli_grad(
                                name, state, costate, op.qubits[0], op.qubits[1], width
                            )
                        _, coefficients = angles[0]
                        for position, coefficient in coefficients:
                            result[:, position] += local * _eval_expr(coefficient, bindings)
                        if is_last:
                            break
                        params = [_eval_expr(p, bindings) for p in op.params]
                        inverse = (
                            _numpy_gate_matrix(name, params, op.matrix).conj().swapaxes(-1, -2)
                        )
                        next_state = _apply_numpy(state, inverse, op.qubits, width, out=state_buf)
                        if (
                            state is not orig_state
                            and state is not next_state
                            and state.flags.writeable
                            and state.flags.c_contiguous
                        ):
                            state_buf = state
                        state = next_state
                        next_costate = _apply_numpy(
                            costate, inverse, op.qubits, width, out=costate_buf
                        )
                        if (
                            costate is not orig_costate
                            and costate is not next_costate
                            and costate.flags.writeable
                            and costate.flags.c_contiguous
                        ):
                            costate_buf = costate
                        costate = next_costate
                        continue
                    fixed_inv = _FIXED_INV.get(name)
                    if fixed_inv is not None and not angles:
                        inverse, params, matrix = fixed_inv, None, None
                    else:
                        params = [_eval_expr(p, bindings) for p in op.params]
                        matrix = _numpy_gate_matrix(name, params, op.matrix)
                        inverse = matrix.conj().swapaxes(-1, -2)
                    before = (
                        _apply_numpy(state, inverse, op.qubits, width, out=state_buf)
                        if len(op.qubits) <= 2
                        else _apply_matrix(state, inverse, op.qubits, width, _NUMPY_OPS)
                    )
                    if angles:
                        local_grad = (
                            _local_grad_1q(before, costate, op.qubits[0], width)
                            if len(op.qubits) == 1
                            else matrix_cotangent(
                                before, costate, op.qubits, width, _NUMPY_OPS
                            ).conj()
                        )
                        for index, coefficients in angles:
                            derivative = _derivative_matrix(name, params, index, matrix)
                            local = 2.0 * np.real(
                                np.einsum("...ij,...ij->...", local_grad, derivative)
                            )
                            for position, coefficient in coefficients:
                                result[:, position] += local * _eval_expr(coefficient, bindings)
                    if is_last:
                        break
                    if (
                        state is not orig_state
                        and state is not before
                        and state.flags.writeable
                        and state.flags.c_contiguous
                    ):
                        state_buf = state
                    state = before
                    next_costate = (
                        _apply_numpy(costate, inverse, op.qubits, width, out=costate_buf)
                        if len(op.qubits) <= 2
                        else _apply_matrix(costate, inverse, op.qubits, width, _NUMPY_OPS)
                    )
                    if (
                        costate is not orig_costate
                        and costate is not next_costate
                        and costate.flags.writeable
                        and costate.flags.c_contiguous
                    ):
                        costate_buf = costate
                    costate = next_costate
            if not np.isfinite(result).all():
                raise ValidationError("Adjoint derivatives exceed finite real precision.")
            return result

    if (
        fast_apply
        and state.ndim == 2
        and costate.ndim == 2
        and state.dtype == np.dtype("complex128")
        and costate.dtype == np.dtype("complex128")
        and state.shape[0] >= 1
    ):
        return _reverse_fast_numpy(
            ops_seq,
            width,
            bindings,
            state,
            costate,
            derivatives,
            first_active,
            size,
            _schedule=_schedule,
        )

    for idx in range(len(ops_seq) - 1, first_active - 1, -1):
        op = ops_seq[idx]
        name = op.name
        if name == "barrier":
            continue
        angles = derivatives[idx]
        is_last = idx == first_active

        if angles and name in _DIRECT_GRAD_GATES:
            if name in _DIRECT_1Q_GATES:
                local = _direct_1q_grad(name, state, costate, op.qubits[0], width)
            elif name in _DIRECT_C1Q_GATES:
                local = _direct_c1q_grad(name, state, costate, op.qubits[0], op.qubits[1], width)
            else:
                local = _direct_2q_pauli_grad(
                    name, state, costate, op.qubits[0], op.qubits[1], width
                )
            _, coefficients = angles[0]
            for position, coefficient in coefficients:
                result[:, position] += local * _eval_expr(coefficient, bindings)
            if is_last:
                break
            params = [_eval_expr(p, bindings) for p in op.params]
            matrix = _numpy_gate_matrix(name, params, op.matrix)
            inverse = matrix.conj().swapaxes(-1, -2)
            next_state = (
                _apply_numpy(state, inverse, op.qubits, width, out=state_buf)
                if fast_apply
                else _apply_matrix(state, inverse, op.qubits, width, _NUMPY_OPS)
            )
            if (
                state is not orig_state
                and state is not next_state
                and state.flags.writeable
                and state.flags.c_contiguous
            ):
                state_buf = state
            state = next_state
            next_costate = (
                _apply_numpy(costate, inverse, op.qubits, width, out=costate_buf)
                if fast_apply
                else _apply_matrix(costate, inverse, op.qubits, width, _NUMPY_OPS)
            )
            if (
                costate is not orig_costate
                and costate is not next_costate
                and costate.flags.writeable
                and costate.flags.c_contiguous
            ):
                costate_buf = costate
            costate = next_costate
            continue

        fixed_inv = _FIXED_INV.get(name)
        if fixed_inv is not None and not angles:
            inverse = fixed_inv
            params = None
            matrix = None
        else:
            params = [_eval_expr(p, bindings) for p in op.params]
            matrix = _numpy_gate_matrix(name, params, op.matrix)
            inverse = matrix.conj().swapaxes(-1, -2)

        if fast_apply and len(op.qubits) <= 2:
            before = _apply_numpy(state, inverse, op.qubits, width, out=state_buf)
        else:
            before = _apply_matrix(state, inverse, op.qubits, width, _NUMPY_OPS)

        if angles:
            if len(op.qubits) == 1:
                local_grad = _local_grad_1q(before, costate, op.qubits[0], width)
            else:
                local_grad = matrix_cotangent(before, costate, op.qubits, width, _NUMPY_OPS).conj()
            for index, coefficients in angles:
                derivative = _derivative_matrix(name, params, index, matrix)
                local = 2.0 * np.real(np.einsum("...ij,...ij->...", local_grad, derivative))
                for position, coefficient in coefficients:
                    result[:, position] += local * _eval_expr(coefficient, bindings)

        if is_last:
            break

        if (
            state is not orig_state
            and state is not before
            and state.flags.writeable
            and state.flags.c_contiguous
        ):
            state_buf = state
        state = before

        if fast_apply and len(op.qubits) <= 2:
            next_costate = _apply_numpy(costate, inverse, op.qubits, width, out=costate_buf)
        else:
            next_costate = _apply_matrix(costate, inverse, op.qubits, width, _NUMPY_OPS)
        if (
            costate is not orig_costate
            and costate is not next_costate
            and costate.flags.writeable
            and costate.flags.c_contiguous
        ):
            costate_buf = costate
        costate = next_costate

    if not np.isfinite(result).all():
        raise ValidationError("Adjoint derivatives exceed finite real precision.")
    return result


def _angle_direction(coefficients, bindings, tangents):
    result = np.zeros(tangents.shape[0])
    for position, coefficient in coefficients:
        t_col = tangents[:, position]
        active = t_col != 0
        if np.any(active):
            if np.all(active):
                result += _eval_expr(coefficient, bindings) * t_col
            else:
                if coefficient.op is None and not coefficient.terms:
                    val = coefficient.constant
                elif (
                    coefficient.op is None
                    and len(coefficient.terms) == 1
                    and coefficient.constant == 0.0
                    and coefficient.terms[0][1] == 1.0
                ):
                    val = bindings[coefficient.terms[0][0]][active]
                else:
                    local = {name: bindings[name][active] for name in coefficient.parameters}
                    val = coefficient.evaluate(local)
                result[active] += val * t_col[active]
    if not np.isfinite(result).all():
        raise ValidationError("Directional derivatives exceed finite real precision.")
    return result


def _tangent_forward(circuit, bindings, derivatives, tangents, *, _precomputed_dirs=None):
    width = circuit.num_qubits
    batch = len(tangents)
    state = np.zeros((batch, 1 << width), dtype=np.complex128)
    state[:, 0] = 1.0
    tangent = np.zeros_like(state)
    state_buf = np.empty_like(state)
    tangent_buf = np.empty_like(state)
    active = False
    for op_idx, (op, angles) in enumerate(zip(circuit.operations, derivatives, strict=True)):
        name = op.name
        if name == "barrier":
            continue
        params = [_eval_expr(p, bindings) for p in op.params]
        matrix = _numpy_gate_matrix(name, params, op.matrix)
        use_fast = (_apply_matrix is _DEFAULT_APPLY_MATRIX) and len(op.qubits) <= 2
        if active:
            if use_fast:
                evolved = _apply_numpy(tangent, matrix, op.qubits, width, out=tangent_buf)
                tangent_buf = tangent
            else:
                evolved = _apply_matrix(tangent, matrix, op.qubits, width, _NUMPY_OPS)
        else:
            evolved = tangent
        directional_matrix = None
        if _precomputed_dirs is not None:
            op_dirs = _precomputed_dirs[op_idx]
            if op_dirs:
                for index, direction in op_dirs:
                    term = direction[:, None, None] * _derivative_matrix(
                        name, params, index, matrix
                    )
                    if directional_matrix is None:
                        directional_matrix = term
                    else:
                        directional_matrix += term
        else:
            for index, coefficients in angles:
                direction = _angle_direction(coefficients, bindings, tangents)
                if np.any(direction):
                    term = direction[:, None, None] * _derivative_matrix(
                        name, params, index, matrix
                    )
                    if directional_matrix is None:
                        directional_matrix = term
                    else:
                        directional_matrix += term
        if directional_matrix is not None:
            if use_fast:
                contrib = _apply_numpy(state, directional_matrix, op.qubits, width)
            else:
                contrib = _apply_matrix(state, directional_matrix, op.qubits, width, _NUMPY_OPS)
            evolved += contrib
            active = True
        if use_fast:
            next_state = _apply_numpy(state, matrix, op.qubits, width, out=state_buf)
            state_buf = state
            state = next_state
        else:
            state = _apply_matrix(state, matrix, op.qubits, width, _NUMPY_OPS)
        tangent = evolved
    return state, tangent


def _jvp_observable_dot(state, tangent, precomputed_obs):
    """Compute 2 * Re(<tangent | O | state>) in tiles without full-state allocation."""
    # precomputed_obs: tuple of (flip, tuple of (sign, weight_scalar))
    out = np.zeros(state.shape[0], dtype=np.float64)
    if not precomputed_obs:
        return out
    width = state.shape[-1]
    if (
        _cpu_kernels is not None
        and hasattr(_cpu_kernels, "pauli_inner_product_batch")
        and state.dtype == np.dtype("complex128")
        and tangent.dtype == np.dtype("complex128")
        and state.flags.c_contiguous
        and tangent.flags.c_contiguous
        and width >= 1024
        and state.shape[0] >= 1
    ):
        flips_l = []
        signs_l = []
        weights_l = []
        for flip, phases in precomputed_obs:
            for sign, weight in phases:
                flips_l.append(flip)
                signs_l.append(sign)
                weights_l.append(complex(weight))
        if flips_l:
            flips_arr = np.asarray(flips_l, dtype=np.uint64)
            signs_arr = np.asarray(signs_l, dtype=np.uint64)
            weights_arr = np.asarray(weights_l, dtype=np.complex128)
            is_imag = np.abs(weights_arr.imag) > 0.0
            if np.all((weights_arr.real == 0.0) | (weights_arr.imag == 0.0)):
                y_arr = is_imag.astype(np.uint32)
                eff_coeff = np.where(is_imag, weights_arr.imag, weights_arr.real)
                out_re = np.empty((state.shape[0], len(flips_l)), dtype=np.float64)
                out_im = np.empty((state.shape[0], len(flips_l)), dtype=np.float64)
                _cpu_kernels.pauli_inner_product_batch(
                    tangent, state, flips_arr, signs_arr, y_arr, out_re, out_im, True
                )
                return 2.0 * (out_re @ eff_coeff)
    rows = max(1, state.size // width)
    tile = max(1, (1 << 20) // (80 * rows + 48))
    for start in range(0, width, tile):
        stop = min(width, start + tile)
        index = np.arange(start, stop, dtype=np.int64)
        t_conj = np.conj(tangent[:, start:stop])
        for flip, phases in precomputed_obs:
            source = index ^ flip if flip else index
            total = 0
            for sign, weight in phases:
                total = total + (
                    np.where(_numpy_parity(source, sign), -weight, weight) if sign else weight
                )
            amplitudes = state[:, source] if flip else state[:, start:stop]
            prod = t_conj * amplitudes
            out += 2.0 * np.real(
                np.einsum("bi,i->b", prod, total)
                if np.ndim(total)
                else np.sum(prod, axis=-1) * total
            )
    return out


def _compile_observables(observables):
    """Precompute Pauli masks and phases once at AdjointPlan construction."""
    costate_map = {}
    jvp_obs = []
    for j, observable in enumerate(observables):
        obs_groups = {}
        for term in _pauli_terms(observable):
            word = _dense_word(term)
            coeff = float(term.coefficient)
            if coeff == 0.0:
                continue
            flip, sign = _masks(word[::-1])
            y_phase = 1j ** word.count("Y")
            if word not in costate_map:
                costate_map[word] = [word, flip, sign, y_phase, []]
            costate_map[word][4].append((j, coeff))
            obs_groups.setdefault(flip, []).append((sign, coeff * y_phase))
        jvp_obs.append(tuple((flip, tuple(phases)) for flip, phases in obs_groups.items()))
    costate_terms = tuple(
        (word, flip, sign, y_phase, tuple(entries))
        for word, flip, sign, y_phase, entries in costate_map.values()
    )
    return costate_terms, tuple(jvp_obs)


def _is_simple_param(expr):
    return (
        expr.op is None and not expr.constant and len(expr.terms) == 1 and expr.terms[0][1] == 1.0
    )


@dataclass(frozen=True, eq=False)
class AdjointPlan:
    """Reusable unitary expectation/gradient plan, without model values or states.

    Preparation differentiates symbolic angles once. All rows are validated
    before state allocation; memory budgets can shrink requested batch chunks.
    Parameter overrides select/reorder compiled columns without differentiating
    expressions again. Numerical products remain first order and CPU-only.
    Bindings accept rows of real name mappings or named scalar/vector columns.
    batch_size sets the row count for scalar columns or parameter-free circuits.
    If the full state exceeds the working budget, each Pauli term uses its
    own causal cone. Disconnected factors share compact adjoint sweeps.
    max_qubits, when specified, always applies to the original circuit.
    """

    circuit: Circuit
    observables: tuple
    parameters: tuple | None = None
    max_qubits: int | None = None
    max_memory_mb: float | None = None
    _derivatives: tuple = field(init=False, repr=False)
    _symbols: tuple = field(init=False, repr=False)
    _row_mib: float = field(init=False, repr=False)
    _check_exprs: tuple = field(init=False, repr=False)
    _costate_terms: tuple = field(init=False, repr=False)
    _jvp_obs: tuple = field(init=False, repr=False)
    _fast_obs: tuple = field(init=False, repr=False)
    _schedule: tuple = field(init=False, repr=False)
    _diag_cache: dict = field(init=False, repr=False)
    _local: object = field(init=False, repr=False, default=None)

    def __post_init__(self):
        try:
            required = _check_adjoint(self.circuit, self.max_qubits, self.max_memory_mb)
        except ResourceError as error:
            if self.max_qubits is not None and self.circuit.num_qubits > self.max_qubits:
                raise
            try:
                obs = _observables(self.observables, self.circuit.num_qubits)
            except ValidationError:
                raise error from None
            required = None
        else:
            obs = _observables(self.observables, self.circuit.num_qubits)
        symbols = self.circuit.parameters
        names = _names(self.parameters, symbols)
        local = None
        if required is None:
            from ._local_adjoint import LocalAdjoint

            local = LocalAdjoint.prepare(
                self.circuit, obs, names, memory_budget(self.max_memory_mb)
            )
            required = local.row_mib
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
            for op in (() if local is not None else self.circuit.operations)
        )
        # Only composite/non-trivial expressions need validation beyond _binding_columns.
        check_exprs = []
        gp = self.circuit.global_phase
        if not _is_simple_param(gp) and (gp.op is not None or gp.terms):
            check_exprs.append(gp)
        seen = set()
        for op in self.circuit.operations:
            for angle in op.params:
                if not _is_simple_param(angle) and (angle.op is not None or angle.terms):
                    key = id(angle)
                    if key not in seen:
                        seen.add(key)
                        check_exprs.append(angle)
        if local is None:
            costate_terms, jvp_obs = _compile_observables(obs)
            fast_obs = _compile_fast_observables(obs, jvp_obs)
            schedule = _compile_circuit_schedule(self.circuit)
        else:
            costate_terms = jvp_obs = fast_obs = schedule = ()
        for name, value in (
            ("_local", local),
            ("parameters", names),
            ("observables", obs),
            (
                "max_qubits",
                None if self.max_qubits is None else integer(self.max_qubits, "max_qubits", 1),
            ),
            ("max_memory_mb", memory_budget(self.max_memory_mb)),
            ("_derivatives", derivatives),
            ("_symbols", symbols),
            ("_row_mib", required),
            ("_check_exprs", tuple(check_exprs)),
            ("_costate_terms", costate_terms),
            ("_jvp_obs", jvp_obs),
            ("_fast_obs", fast_obs),
            ("_schedule", schedule),
            ("_diag_cache", {}),
        ):
            object.__setattr__(self, name, value)

    def _bindings(self, bindings_batch, batch_size):
        columns, count = _binding_columns(
            bindings_batch, self._symbols, batch_size, label="Adjoint"
        )
        # Validate every non-trivial angle expression before allocating a quantum state.
        for expr in self._check_exprs:
            expr.evaluate(columns)
        return columns, count

    def _selection(self, parameters):
        names = _names(parameters, self.parameters)
        if names == self.parameters:
            return names, self._derivatives
        source_positions = {name: i for i, name in enumerate(self.parameters)}
        positions = {source_positions[name]: i for i, name in enumerate(names)}
        derivatives = tuple(
            tuple(
                (index, tuple((positions[p], expr) for p, expr in coefficients if p in positions))
                for index, coefficients in angles
                if any(p in positions for p, _ in coefficients)
            )
            for angles in self._derivatives
        )
        return names, derivatives

    def _chunk_size(self, count, requested):
        size = 128 if requested is None else integer(requested, "batch_chunk_size", 1)
        if not count:
            return 1
        budget = memory_budget(self.max_memory_mb)
        if self._row_mib > budget:
            raise ResourceError("Adjoint workspace exceeds the active memory budget.")
        size = min(size, count)
        return size if self._row_mib * size <= budget else math.floor(budget / self._row_mib)

    def _max_diag_bytes(self):
        budget_bytes = int(memory_budget(self.max_memory_mb) * (1 << 20))
        return min(4 * 1024 * 1024, max(0, budget_bytes // 10))

    def _readout_batches(self, bindings, count, size):
        for start in range(0, count, size):
            rows = slice(start, min(start + size, count))
            local = {name: column[rows] for name, column in bindings.items()}
            state = _forward(
                self.circuit,
                local,
                rows.stop - start,
                max_memory_mb=self.max_memory_mb,
                _schedule=self._schedule,
            )
            values = _expectations_from_state(
                state, self.observables, self.circuit.num_qubits, _NUMPY_OPS
            )
            if not np.isfinite(values).all():
                raise ValidationError("Expectation values exceed finite real precision.")
            yield rows, local, state, values

    def expectations(self, bindings_batch, *, batch_chunk_size=None, batch_size=None):
        """Evaluate ordered real readouts directly, without constructing bound IR copies."""
        bindings, count = self._bindings(bindings_batch, batch_size)
        size = self._chunk_size(count, batch_chunk_size)
        if self._local is not None:
            return self._local.evaluate("expectations", bindings, count, size)
        result = np.empty((count, len(self.observables)))
        for rows, _, _, values in self._readout_batches(bindings, count, size):
            result[rows] = values
        return result

    def _reverse_batch(self, local, state, cotangents, derivatives, n_params, max_diag_bytes):
        costate = _costate_fast(
            state,
            self.observables,
            cotangents,
            self._fast_obs,
            self.circuit.num_qubits,
            self._diag_cache,
            max_diag_bytes,
            self._costate_terms,
        )
        return _reverse(
            self.circuit, local, state, costate, derivatives, n_params, _schedule=self._schedule
        )

    def _training_batches(self, bindings_batch, output_gradient, *, batch_size):
        """Differentiate each chunk before releasing its forward state."""
        bindings, count = self._bindings(bindings_batch, batch_size)
        size = self._chunk_size(count, None)
        if self._local is not None:
            yield from self._local.training_batches(
                bindings, count, size, self.parameters, output_gradient
            )
            return
        max_diag_bytes = self._max_diag_bytes()
        for rows, local, state, values in self._readout_batches(bindings, count, size):
            cot = _real_array(output_gradient(rows, values), values.shape, "Cotangents")
            active = np.any(cot != 0, axis=1)
            if not active.any():
                continue
            if not active.all():
                rows = np.flatnonzero(active) + rows.start
                local = {name: column[active] for name, column in local.items()}
                state, cot = state[active], cot[active]
            yield (
                rows,
                self._reverse_batch(
                    local, state, cot, self._derivatives, len(self.parameters), max_diag_bytes
                ),
            )

    def vjp(
        self, bindings_batch, cotangents, *, parameters=None, batch_chunk_size=None, batch_size=None
    ):
        """Return (batch, selected parameters) products with one batched reverse sweep."""
        names, derivatives = self._selection(parameters)
        bindings, count = self._bindings(bindings_batch, batch_size)
        values = _real_array(cotangents, (count, len(self.observables)), "Cotangents")
        size = self._chunk_size(count, batch_chunk_size)
        if self._local is not None:
            return self._local.evaluate("vjp", bindings, count, size, names, values)
        result = np.zeros((count, len(names)))
        first_active = -1
        for i, angles in enumerate(derivatives):
            if angles:
                first_active = i
                break
        if first_active < 0:
            return result
        width = self.circuit.num_qubits
        max_diag_bytes = self._max_diag_bytes()
        can_multi_obs = (
            _apply_matrix is _DEFAULT_APPLY_MATRIX
            and _cpu_kernels is None
            and len(self.observables) >= 1
        )
        for start in range(0, count, size):
            indices = np.flatnonzero(np.any(values[start : start + size] != 0, axis=-1)) + start
            if not indices.size:
                continue
            local = {name: value[indices] for name, value in bindings.items()}
            # Shared-primal BLAS Level-3 multi-costate fast path when all rows in chunk share
            # bindings
            if (
                can_multi_obs
                and indices.size > 1
                and all(np.all(v == v[0]) for v in local.values())
            ):
                single_local = {name: value[:1] for name, value in local.items()}
                scalar_local = {name: float(value[0]) for name, value in local.items()}
                state1 = _forward(
                    self.circuit,
                    single_local,
                    1,
                    max_memory_mb=self.max_memory_mb,
                    _schedule=self._schedule,
                )
                state_1d = state1[0]
                n_rows = int(indices.size)
                budget_bytes = int(memory_budget(self.max_memory_mb) * (1 << 20))
                state_bytes = 16 * (1 << width)
                avail = max(2, budget_bytes // max(1, 2 * state_bytes))
                k_chunk = max(1, min(n_rows, avail - 1, 32))
                for k0 in range(0, n_rows, k_chunk):
                    k1 = min(n_rows, k0 + k_chunk)
                    sub_idx = indices[k0:k1]
                    Kc = k1 - k0
                    sc = np.empty((1 + Kc, 1, 1 << width), dtype=np.complex128)
                    np.copyto(sc[0, 0], state_1d)
                    for m_i in range(Kc):
                        cot_row = values[sub_idx[m_i] : sub_idx[m_i] + 1]
                        cs = _costate_fast(
                            state1,
                            self.observables,
                            cot_row,
                            self._fast_obs,
                            width,
                            self._diag_cache,
                            max_diag_bytes,
                            self._costate_terms,
                        )
                        np.copyto(sc[1 + m_i, 0], cs[0])
                    buf = np.empty_like(sc)
                    result[sub_idx] = _reverse_multi_observable_numpy(
                        self.circuit.operations,
                        width,
                        scalar_local,
                        sc,
                        buf,
                        derivatives,
                        first_active,
                        len(names),
                        schedule=self._schedule,
                    )
                continue

            state = _forward(
                self.circuit,
                local,
                len(indices),
                max_memory_mb=self.max_memory_mb,
                _schedule=self._schedule,
            )
            result[indices] = self._reverse_batch(
                local, state, values[indices], derivatives, len(names), max_diag_bytes
            )
        return result

    def jacobian(self, bindings_batch, *, parameters=None, batch_chunk_size=None, batch_size=None):
        """Return (batch, observables, selected parameters) Jacobian via batched multi-observable
        reverse sweep.
        """
        names, derivatives = self._selection(parameters)
        bindings, count = self._bindings(bindings_batch, batch_size)
        if self._local is not None:
            size = self._chunk_size(count, batch_chunk_size)
            return self._local.evaluate("jacobian", bindings, count, size, names)
        n_obs = len(self.observables)
        n_params = len(names)
        result = np.zeros((count, n_obs, n_params), dtype=np.float64)
        first_active = -1
        for i, angles in enumerate(derivatives):
            if angles:
                first_active = i
                break
        if first_active < 0 or count == 0 or n_obs == 0 or n_params == 0:
            return result

        width = self.circuit.num_qubits
        size = self._chunk_size(count, batch_chunk_size)
        max_diag_bytes = self._max_diag_bytes()
        budget_bytes = int(memory_budget(self.max_memory_mb) * (1 << 20))
        state_bytes = 16 * (1 << width)
        avail = max(2, budget_bytes // max(1, 2 * state_bytes))
        k_chunk = max(1, min(n_obs, avail - 1, 32))
        use_fast_multi = _apply_matrix is _DEFAULT_APPLY_MATRIX and _cpu_kernels is None

        for start in range(0, count, size):
            end = min(start + size, count)
            B = end - start
            local = {name: value[start:end] for name, value in bindings.items()}
            state = _forward(
                self.circuit,
                local,
                B,
                max_memory_mb=self.max_memory_mb,
                _schedule=self._schedule,
            )
            if not use_fast_multi or n_obs == 1:
                for m_idx in range(n_obs):
                    spec = self._fast_obs[m_idx]
                    if spec[0] == "zero":
                        continue
                    costate = np.empty_like(state)
                    _apply_obs_spec_into(
                        state, spec, width, costate, self._diag_cache, m_idx, max_diag_bytes
                    )
                    result[start:end, m_idx, :] = _reverse(
                        self.circuit,
                        local,
                        state,
                        costate,
                        derivatives,
                        n_params,
                        _schedule=self._schedule,
                    )
                continue

            for b_i in range(B):
                state_1d = state[b_i]
                scalar_local = {name: float(value[b_i]) for name, value in local.items()}
                for k0 in range(0, n_obs, k_chunk):
                    k1 = min(n_obs, k0 + k_chunk)
                    Kc = k1 - k0
                    sc = np.empty((1 + Kc, 1, 1 << width), dtype=np.complex128)
                    np.copyto(sc[0, 0], state_1d)
                    for off in range(Kc):
                        m_idx = k0 + off
                        _apply_obs_spec_into(
                            state_1d,
                            self._fast_obs[m_idx],
                            width,
                            sc[1 + off, 0],
                            self._diag_cache,
                            m_idx,
                            max_diag_bytes,
                        )
                    buf = np.empty_like(sc)
                    result[start + b_i, k0:k1, :] = _reverse_multi_observable_numpy(
                        self.circuit.operations,
                        width,
                        scalar_local,
                        sc,
                        buf,
                        derivatives,
                        first_active,
                        n_params,
                        schedule=self._schedule,
                    )
        return result

    def jvp(
        self, bindings_batch, tangents, *, parameters=None, batch_chunk_size=None, batch_size=None
    ):
        """Return (batch, readouts) products with one forward tangent sweep per chunk."""
        names, derivatives = self._selection(parameters)
        bindings, count = self._bindings(bindings_batch, batch_size)
        values = _real_array(tangents, (count, len(names)), "Tangents")
        size = self._chunk_size(count, batch_chunk_size)
        if self._local is not None:
            return self._local.evaluate("jvp", bindings, count, size, names, values)
        result = np.zeros((count, len(self.observables)))
        if not any(derivatives):
            return result
        width = self.circuit.num_qubits
        max_diag_bytes = self._max_diag_bytes()
        for start in range(0, count, size):
            indices = np.flatnonzero(np.any(values[start : start + size] != 0, axis=-1)) + start
            if not indices.size:
                continue
            local = {name: value[indices] for name, value in bindings.items()}
            direction = values[indices]
            precomputed_dirs = []
            any_nonzero = False
            for angles in derivatives:
                op_dirs = []
                for index, coefficients in angles:
                    d = _angle_direction(coefficients, local, direction)
                    if np.any(d):
                        op_dirs.append((index, d))
                        any_nonzero = True
                precomputed_dirs.append(op_dirs)
            if not any_nonzero:
                continue
            state, tangent = _tangent_forward(
                self.circuit,
                local,
                derivatives,
                direction,
                _precomputed_dirs=precomputed_dirs,
            )
            for j, pre_obs in enumerate(self._jvp_obs):
                result[indices, j] = _jvp_observable_dot_fast(
                    state,
                    tangent,
                    self._fast_obs[j],
                    pre_obs,
                    width,
                    self._diag_cache,
                    max_diag_bytes,
                    j,
                )
        if not np.isfinite(result).all():
            raise ValidationError("Directional derivatives exceed finite real precision.")
        return result


def adjoint_vjp(
    circuit,
    observables,
    bindings_batch,
    cotangents,
    *,
    parameters=None,
    max_qubits=None,
    max_memory_mb=None,
    batch_chunk_size=None,
):
    """Return bounded, first-order (batch, parameters) NumPy reverse products.

    Each chunk uses a constant number of state vectors independent of gate count.
    The working budget excludes existing circuit/input metadata and result arrays.
    Use AdjointPlan to reuse symbolic preparation across repeated calls.
    """
    return AdjointPlan(circuit, observables, parameters, max_qubits, max_memory_mb).vjp(
        bindings_batch, cotangents, batch_chunk_size=batch_chunk_size
    )


def adjoint_jvp(
    circuit,
    observables,
    bindings_batch,
    tangents,
    *,
    parameters=None,
    max_qubits=None,
    max_memory_mb=None,
    batch_chunk_size=None,
):
    """Return (batch, observables) products using one forward tangent sweep per chunk.

    No full Jacobian or per-output reverse sweeps are constructed. Scope and
    working budgets match adjoint_vjp; only unitary simulation is supported.
    """
    return AdjointPlan(circuit, observables, parameters, max_qubits, max_memory_mb).jvp(
        bindings_batch, tangents, batch_chunk_size=batch_chunk_size
    )


def adjoint_jacobian(
    circuit,
    observables,
    bindings_batch,
    *,
    parameters=None,
    max_qubits=None,
    max_memory_mb=None,
    batch_chunk_size=None,
    batch_size=None,
):
    """Return (batch, observables, parameters) Jacobian via batched multi-observable adjoint reverse
    sweep.
    """
    return AdjointPlan(circuit, observables, parameters, max_qubits, max_memory_mb).jacobian(
        bindings_batch, batch_chunk_size=batch_chunk_size, batch_size=batch_size
    )
