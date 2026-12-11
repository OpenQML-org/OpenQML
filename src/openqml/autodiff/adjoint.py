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

_DIRECT_1Q_GATES = frozenset(("rx", "ry", "rz", "p"))
_DIRECT_C1Q_GATES = frozenset(("crx", "cry", "crz", "cp"))
_DIRECT_GRAD_GATES = _DIRECT_1Q_GATES | _DIRECT_C1Q_GATES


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
        width >= 63
        or (max_qubits is not None and width > max_qubits)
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


def _forward(circuit, bindings, batch_size, *, max_memory_mb=256):
    state = np.zeros((batch_size, 1 << circuit.num_qubits), dtype=np.complex128)
    state[:, 0] = 1.0
    if not circuit.operations:
        return state
    apply_fn = None if _apply_matrix is _DEFAULT_APPLY_MATRIX else _apply_matrix
    return _evolve_fused(
        state,
        circuit.operations,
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


def _direct_1q_grad(name, state, costate, q, width):
    """Compute 2 * Re(<costate | G | state>) directly on zero-copy views."""
    b = state.shape[0]
    prefix = 1 << q
    suffix = 1 << (width - 1 - q)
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


def _local_grad_1q(before, costate, q, width):
    b = before.shape[0]
    prefix = 1 << q
    suffix = 1 << (width - 1 - q)
    bv = before.reshape(b, prefix, 2, suffix)
    cv = costate.reshape(b, prefix, 2, suffix)
    if prefix == 1:
        return np.matmul(cv[:, 0].conj(), bv[:, 0].swapaxes(-1, -2))
    if suffix == 1:
        return np.matmul(cv[..., 0].conj().swapaxes(-1, -2), bv[..., 0])
    return np.einsum("bpis,bpjs->bij", cv.conj(), bv)


def _reverse(circuit, bindings, state, costate, derivatives, size):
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
        run_ops = (
            [(0, 1, (0,), np.eye(2, dtype=np.complex128), ())] + seg_ops if has_earlier else seg_ops
        )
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
                        local = (
                            _direct_1q_grad(name, state, costate, op.qubits[0], width)
                            if name in _DIRECT_1Q_GATES
                            else _direct_c1q_grad(
                                name, state, costate, op.qubits[0], op.qubits[1], width
                            )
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
            else:
                local = _direct_c1q_grad(name, state, costate, op.qubits[0], op.qubits[1], width)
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
    """

    circuit: Circuit
    observables: tuple
    parameters: tuple | None = None
    max_qubits: int | None = None
    max_memory_mb: float = 256
    _derivatives: tuple = field(init=False, repr=False)
    _symbols: tuple = field(init=False, repr=False)
    _row_mib: float = field(init=False, repr=False)
    _check_exprs: tuple = field(init=False, repr=False)
    _costate_terms: tuple = field(init=False, repr=False)
    _jvp_obs: tuple = field(init=False, repr=False)

    def __post_init__(self):
        required = _check_adjoint(self.circuit, self.max_qubits, self.max_memory_mb)
        symbols = self.circuit.parameters
        names = _names(self.parameters, symbols)
        obs = _observables(self.observables, self.circuit.num_qubits)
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
            for op in self.circuit.operations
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
        costate_terms, jvp_obs = _compile_observables(obs)
        for name, value in (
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

    def expectations(self, bindings_batch, *, batch_chunk_size=None, batch_size=None):
        """Evaluate ordered real readouts directly, without constructing bound IR copies."""
        bindings, count = self._bindings(bindings_batch, batch_size)
        size = self._chunk_size(count, batch_chunk_size)
        result = np.empty((count, len(self.observables)))
        for start in range(0, count, size):
            end = min(start + size, count)
            state = _forward(
                self.circuit,
                {n: v[start:end] for n, v in bindings.items()},
                end - start,
                max_memory_mb=self.max_memory_mb,
            )
            result[start:end] = _expectations_from_state(
                state, self.observables, self.circuit.num_qubits, _NUMPY_OPS
            )
        if not np.isfinite(result).all():
            raise ValidationError("Expectation values exceed finite real precision.")
        return result

    def vjp(
        self, bindings_batch, cotangents, *, parameters=None, batch_chunk_size=None, batch_size=None
    ):
        """Return (batch, selected parameters) products with one batched reverse sweep."""
        names, derivatives = self._selection(parameters)
        bindings, count = self._bindings(bindings_batch, batch_size)
        values = _real_array(cotangents, (count, len(self.observables)), "Cotangents")
        size = self._chunk_size(count, batch_chunk_size)
        result = np.zeros((count, len(names)))
        if not any(derivatives):
            return result
        for start in range(0, count, size):
            indices = np.flatnonzero(np.any(values[start : start + size] != 0, axis=-1)) + start
            if indices.size:
                local = {name: value[indices] for name, value in bindings.items()}
                state = _forward(
                    self.circuit, local, len(indices), max_memory_mb=self.max_memory_mb
                )
                result[indices] = _reverse(
                    self.circuit,
                    local,
                    state,
                    _costate(
                        state,
                        self.observables,
                        values[indices],
                        _precomputed=self._costate_terms,
                    ),
                    derivatives,
                    len(names),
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
        result = np.zeros((count, len(self.observables)))
        if not any(derivatives):
            return result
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
                result[indices, j] = _jvp_observable_dot(state, tangent, pre_obs)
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
    max_memory_mb=256,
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
    max_memory_mb=256,
    batch_chunk_size=None,
):
    """Return (batch, observables) products using one forward tangent sweep per chunk.

    No full Jacobian or per-output reverse sweeps are constructed. Scope and
    working budgets match adjoint_vjp; only unitary simulation is supported.
    """
    return AdjointPlan(circuit, observables, parameters, max_qubits, max_memory_mb).jvp(
        bindings_batch, tangents, batch_chunk_size=batch_chunk_size
    )
