"""Prepared, bounded parameter-shift products over portable circuit IR.

Plans compile derivative expressions and backend lowering once. Deterministic
backends can share identical primal points inside a bounded reuse window.
No bound inputs, shifted results or quantum states survive an evaluation.
"""

import math
from dataclasses import dataclass, field, replace
from itertools import islice

import numpy as np

from ..compute.kernel import get_compute_kernel, memory_budget
from ..errors import ValidationError
from ..ir.core import Circuit, _require_circuit, integer
from ..ir.parameters import Expression, Parameter, expression, real
from ..runtime.backends import ExecutionOptions, get_backend
from ..sim.batch import expectations_batch
from ._common import _binding_columns, _names, _observables, _real_array

_TWO_SHIFTS = ((np.pi / 2, 0.5), (-np.pi / 2, -0.5))
_CONTROL_A = (np.sqrt(2) + 1) / (4 * np.sqrt(2))
_CONTROL_B = (1 - np.sqrt(2)) / (4 * np.sqrt(2))
_CONTROL_SHIFTS = (
    (np.pi / 2, _CONTROL_A),
    (-np.pi / 2, -_CONTROL_A),
    (3 * np.pi / 2, _CONTROL_B),
    (-3 * np.pi / 2, -_CONTROL_B),
)
_PROBABILITY_SHIFTS = ((1.0, 1.0), (0.0, -1.0))
_CONST_EXPR = {0.0: expression(0.0), 1.0: expression(1.0), 0.75: expression(0.75)}
_EXACT_SHIFT_GATES = frozenset(
    {"rx", "ry", "rz", "p", "cp", "crx", "cry", "crz", "rxx", "ryy", "rzz", "u"}
)


def _is_simple_param(expr):
    return (
        expr.op is None and not expr.constant and len(expr.terms) == 1 and expr.terms[0][1] == 1.0
    )


def _coefficient(value, bindings):
    if isinstance(value, Expression):
        if _is_simple_param(value):
            return real(bindings[value.terms[0][0]])
        return real(value.evaluate(bindings))
    return value


def _eval_coeff_batch(value, bindings):
    if isinstance(value, Expression):
        if value.op is None:
            terms = value.terms
            if not terms:
                return value.constant
            if len(terms) == 1 and value.constant == 0.0 and terms[0][1] == 1.0:
                return bindings[terms[0][0]]
        return value.evaluate(bindings)
    return value


def _as_expression(value):
    return value if isinstance(value, Expression) else expression(float(value))


def _shift_sampler_seed(backend, options):
    from ..runtime.scheduler import QPUBackend, _ObservedBackend
    from ..sim.measurement import ShotBackend

    while isinstance(backend, (QPUBackend, _ObservedBackend)):
        backend = backend.backend
    if isinstance(backend, ShotBackend):
        return (backend.seed if options["seed"] is None else options["seed"]), True
    if not isinstance(backend, str) and not backend.capabilities.deterministic_expectations:
        return options["seed"], False
    return None, False


def _shift_readouts(jobs, observables, backend, options, seed_spec, offset):
    seed, per_row = seed_spec
    if seed is None:
        return expectations_batch(jobs, observables, backend=backend, **options), 1
    if not per_row:
        stream = np.random.SeedSequence(seed, spawn_key=(offset,))
        seeded = dict(options, seed=int(stream.generate_state(1)[0]))
        return expectations_batch(jobs, observables, backend=backend, **seeded), 1
    # Assign streams by logical evaluation order, independent of chunk size.
    values = []
    for index, job in enumerate(jobs, offset):
        stream = np.random.SeedSequence(seed, spawn_key=(index,))
        seeded = dict(options, seed=int(stream.generate_state(1)[0]))
        values.append(expectations_batch((job,), observables, backend=backend, **seeded)[0])
    return np.stack(values), len(values)


def _recipe(gate, base):
    if gate in {"bit_flip", "phase_flip", "depolarizing"}:
        return _PROBABILITY_SHIFTS, True
    if gate in {"amplitude_damping", "phase_damping"}:
        if base >= 1:
            raise ValidationError("Damping derivatives require an interior probability below 1.")
        scale = 1 / (2 * np.sqrt(1 - base))
        return (
            ((0.0, -scale), (1.0, scale))
            if gate == "phase_damping"
            else ((0.0, -2 + scale), (1.0, -2 + 3 * scale), (0.75, 4 - 4 * scale))
        ), True
    return (_CONTROL_SHIFTS if gate in {"crx", "cry", "crz"} else _TWO_SHIFTS), False


def _is_local_numpy_backend(backend, *, width=None, chunk_size=None, options=None, adjoint=False):
    if isinstance(backend, str):
        return backend == "numpy"
    from ..runtime.backends import _LocalBackend
    from ..sim.adaptive import AdaptiveBackend

    if type(backend) is _LocalBackend and backend.name == "numpy":
        return True
    if type(backend) is AdaptiveBackend:
        if width is None or options is None:
            return True
        max_qubits = options.get("max_qubits")
        if max_qubits is not None and width > max_qubits:
            return False
        budget_bytes = int(options["max_memory_mb"] * (1 << 20))
        if adjoint:
            return width < (budget_bytes // 192).bit_length()
        if chunk_size is None:
            return width < (budget_bytes // 64).bit_length()
        denom = max(1, 64 * int(chunk_size))
        return width < (budget_bytes // denom).bit_length()
    return False


def _build_unitary_template(circuit):
    """Build a symbolic-only slot template for fast batched local-NumPy shifts."""
    new_ops = []
    slot_exprs = []
    slot_names = []
    slot_map = {}
    for op_idx, op in enumerate(circuit.operations):
        if not op.params:
            new_ops.append(op)
            continue
        changed = False
        new_params = []
        for p_idx, expr in enumerate(op.params):
            if expr.parameters:
                s_idx = len(slot_exprs)
                s_name = f"__s{s_idx}"
                slot_exprs.append(expr)
                slot_names.append(s_name)
                slot_map[(op_idx, p_idx)] = s_idx
                new_params.append(expression(Parameter(s_name)))
                changed = True
            else:
                new_params.append(expr)
        new_ops.append(replace(op, params=tuple(new_params)) if changed else op)
    template = replace(circuit, operations=tuple(new_ops), global_phase=expression(0.0))
    return template, tuple(slot_names), tuple(slot_exprs), slot_map


def _compile_adjoint_derivatives(n_ops, occurrences):
    """Build per-op derivative table compatible with adjoint kernels."""
    by_op = {}
    for occ, partials in occurrences:
        op_idx = occ.path[0]
        expr_partials = tuple((pos, _as_expression(coeff)) for pos, coeff in partials)
        by_op.setdefault(op_idx, []).append((occ.parameter_index, expr_partials))
    return tuple(tuple(by_op.get(i, ())) for i in range(n_ops))


def _gram_1q_multi(state, costates, q, width):
    """Compute 2x2 Gram matrices M[m, b, i, j] = <c_{m,b,i} | s_{b,j}> for qubit q."""
    M, B = costates.shape[0], state.shape[0]
    prefix = 1 << q
    suffix = 1 << (width - 1 - q)
    sv = state.reshape(B, prefix, 2, suffix)
    cv = costates.reshape(M, B, prefix, 2, suffix)
    if prefix == 1:
        return np.matmul(cv[:, :, 0, :, :].conj(), sv[:, 0, :, :].swapaxes(-1, -2))
    if suffix == 1:
        return np.matmul(cv[:, :, :, :, 0].swapaxes(-1, -2).conj(), sv[:, :, :, 0])
    if suffix >= prefix:
        return np.matmul(cv.conj(), sv[None, ...].swapaxes(-1, -2)).sum(axis=2)
    return np.matmul(
        cv.transpose(0, 1, 4, 3, 2).conj(), sv[None, ...].transpose(0, 1, 4, 2, 3)
    ).sum(axis=2)


def _eval_1q_layer_reverse_multi(
    layer_ops_by_q, ops_seq, derivatives, bindings, sc, buf, result, width, is_last_layer
):
    """Evaluate gradients and fused uncompute for a commuting 1q layer across M costates."""
    from ..sim.dense import _FIXED_INV, _numpy_gate_matrix
    from .adjoint import (
        _GEN_1Q_ALL,
        _apply_1q_layer_fused,
        _derivative_matrix,
        _eval_expr,
        _squeeze_mat_if_b1,
    )

    B = sc.shape[1]
    state = sc[0]
    costates = sc[1:]
    uncompute_mats = {}

    for q, idx_list in layer_ops_by_q.items():
        has_param = any(derivatives[idx] for idx in idx_list)
        if not has_param:
            if not is_last_layer:
                V = None
                for idx in idx_list:
                    op = ops_seq[idx]
                    fixed_inv = _FIXED_INV.get(op.name)
                    if fixed_inv is not None:
                        inv = fixed_inv
                    else:
                        params = [_eval_expr(p, bindings) for p in op.params]
                        mat = _squeeze_mat_if_b1(_numpy_gate_matrix(op.name, params, op.matrix), B)
                        inv = mat.conj().swapaxes(-1, -2)
                    V = inv if V is None else np.matmul(inv, V)
                if V is not None:
                    uncompute_mats[q] = V
            continue

        gram = _gram_1q_multi(state, costates, q, width)  # (M, B, 2, 2)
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
                params = [_eval_expr(p, bindings) for p in op.params]
                mat = _squeeze_mat_if_b1(_numpy_gate_matrix(name, params, op.matrix), B)
                inv = mat.conj().swapaxes(-1, -2)

            if angles:
                gen = _GEN_1Q_ALL.get(name)
                if gen is not None:
                    if V is None:
                        W = gen
                    else:
                        V_dag = V.conj().swapaxes(-1, -2)
                        W = np.matmul(np.matmul(V_dag, gen), V)
                    if W.ndim == 2:
                        local = 2.0 * np.real(np.einsum("mbij,ij->bm", gram, W))
                    else:
                        local = 2.0 * np.real(np.einsum("mbij,bij->bm", gram, W))
                    _, coefficients = angles[0]
                    for position, coefficient in coefficients:
                        cval = _eval_expr(coefficient, bindings)
                        if np.ndim(cval):
                            result[:, :, position] += local * cval[:, None]
                        else:
                            result[:, :, position] += local * cval
                    if not (is_last_layer and pos == last_param_pos):
                        V = inv if V is None else np.matmul(inv, V)
                else:
                    V_new = inv if V is None else np.matmul(inv, V)
                    V_old_dag = None if V is None else V.conj().swapaxes(-1, -2)
                    for index, coefficients in angles:
                        dU = _squeeze_mat_if_b1(_derivative_matrix(name, params, index, mat), B)
                        W = np.matmul(dU, V_new)
                        if V_old_dag is not None:
                            W = np.matmul(V_old_dag, W)
                        if W.ndim == 2:
                            local = 2.0 * np.real(np.einsum("mbij,ij->bm", gram, W))
                        else:
                            local = 2.0 * np.real(np.einsum("mbij,bij->bm", gram, W))
                        for position, coefficient in coefficients:
                            cval = _eval_expr(coefficient, bindings)
                            if np.ndim(cval):
                                result[:, :, position] += local * cval[:, None]
                            else:
                                result[:, :, position] += local * cval
                    V = V_new
            else:
                V = inv if V is None else np.matmul(inv, V)

        if not is_last_layer and V is not None:
            uncompute_mats[q] = V

    if is_last_layer or not uncompute_mats:
        return sc, buf
    return _apply_1q_layer_fused(sc, buf, uncompute_mats, width)


def _reverse_multi_costate_numpy(
    ops_seq, width, bindings, state, costates, derivatives, first_active, n_params
):
    """Shared-state multi-costate reverse sweep returning shape (B, M, n_params)."""
    from ..sim._device_ops import matrix_cotangent
    from ..sim.dense import _FIXED_INV, _apply_matrix, _apply_numpy, _numpy_gate_matrix
    from .adjoint import (
        _DIRECT_2Q_PAULI_GATES,
        _DIRECT_C1Q_GATES,
        _NUMPY_OPS,
        _apply_2q_pauli_inplace,
        _apply_c1q_mix_inplace,
        _apply_cp_inplace,
        _apply_crz_inplace,
        _apply_cx_inplace,
        _apply_cz_inplace,
        _apply_general_multi,
        _apply_swap_inplace,
        _derivative_matrix,
        _direct_2q_pauli_grad,
        _direct_c1q_grad,
        _eval_expr,
        _squeeze_mat_if_b1,
    )

    M = costates.shape[0]
    B = state.shape[0]
    result = np.zeros((B, M, n_params), dtype=np.float64)

    sc = np.empty((1 + M, B, 1 << width), dtype=np.complex128)
    np.copyto(sc[0], state)
    np.copyto(sc[1:], costates)
    buf = np.empty_like(sc)

    idx = len(ops_seq) - 1
    while idx >= first_active:
        op = ops_seq[idx]
        name = op.name
        if name == "barrier" or name == "id":
            idx -= 1
            continue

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
            sc, buf = _eval_1q_layer_reverse_multi(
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

        if name in _DIRECT_2Q_PAULI_GATES:
            if angles:
                _, coefficients = angles[0]
                for m in range(M):
                    local = _direct_2q_pauli_grad(
                        name, sc[0], sc[1 + m], op.qubits[0], op.qubits[1], width
                    )
                    for position, coefficient in coefficients:
                        result[:, m, position] += local * _eval_expr(coefficient, bindings)
            if is_last:
                break
            theta = _eval_expr(op.params[0], bindings)
            _apply_2q_pauli_inplace(
                sc, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=True
            )
            idx -= 1
            continue

        if name in _DIRECT_C1Q_GATES:
            if angles:
                _, coefficients = angles[0]
                for m in range(M):
                    local = _direct_c1q_grad(
                        name, sc[0], sc[1 + m], op.qubits[0], op.qubits[1], width
                    )
                    for position, coefficient in coefficients:
                        result[:, m, position] += local * _eval_expr(coefficient, bindings)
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
            for m in range(M):
                local_grad = matrix_cotangent(
                    before, sc[1 + m], op.qubits, width, _NUMPY_OPS
                ).conj()
                for index, coefficients in angles:
                    derivative = _derivative_matrix(name, params, index, matrix)
                    local = 2.0 * np.real(np.einsum("...ij,...ij->...", local_grad, derivative))
                    for position, coefficient in coefficients:
                        result[:, m, position] += local * _eval_expr(coefficient, bindings)
            if is_last:
                break
            if before is not buf[0]:
                np.copyto(buf[0], before)
            for m in range(M):
                nxt = (
                    _apply_numpy(sc[1 + m], inverse, op.qubits, width, out=buf[1 + m])
                    if len(op.qubits) <= 2
                    else _apply_matrix(sc[1 + m], inverse, op.qubits, width, _NUMPY_OPS)
                )
                if nxt is not buf[1 + m]:
                    np.copyto(buf[1 + m], nxt)
            sc, buf = buf, sc
        else:
            if is_last:
                break
            sc, buf = _apply_general_multi(sc, buf, inverse, op.qubits, width)
        idx -= 1

    if not np.isfinite(result).all():
        raise ValidationError("Shift derivatives exceed finite real precision.")
    return result


def _build_costates_for_obs(state, jvp_obs_slice):
    """Build (M_chunk, B, 2^n) costates for a slice of compiled observables."""
    from .adjoint import _weighted_pauli_action_groups

    M = len(jvp_obs_slice)
    out = np.empty((M,) + state.shape, dtype=np.complex128)
    for m, obs_groups in enumerate(jvp_obs_slice):
        if not obs_groups:
            out[m].fill(0.0)
        else:
            out[m] = _weighted_pauli_action_groups(state, dict(obs_groups))
    return out


def _adjoint_jacobian_batch(
    circuit, local_bindings, n_rows, jvp_obs, derivatives, n_params, max_memory_mb
):
    """Compute (n_rows, M, n_params) Jacobian using 1 forward + shared-state reverse passes."""
    from .adjoint import _forward, _reverse

    n_obs = len(jvp_obs)
    result = np.zeros((n_rows, n_obs, n_params), dtype=np.float64)
    first_active = -1
    for i, angles in enumerate(derivatives):
        if angles:
            first_active = i
            break
    if first_active < 0 or n_rows == 0 or n_obs == 0 or n_params == 0:
        return result

    width = circuit.num_qubits
    budget_bytes = memory_budget(max_memory_mb) * (1 << 20)
    state_bytes = 16 * (1 << width)
    # 2 buffers (sc + buf) of shape (1 + m_chunk, b_chunk, 2^width)
    max_b = max(1, int(budget_bytes // max(1, 4 * state_bytes)))
    b_chunk = min(n_rows, max_b, 64)

    for b0 in range(0, n_rows, b_chunk):
        b1 = min(n_rows, b0 + b_chunk)
        B = b1 - b0
        sub_bindings = {k: v[b0:b1] for k, v in local_bindings.items()}
        state = _forward(circuit, sub_bindings, B, max_memory_mb=max_memory_mb)
        # Choose observable chunk size that fits comfortably in budget_bytes
        avail_states = max(2, int(budget_bytes // max(1, 2 * B * state_bytes)))
        m_chunk = max(1, min(n_obs, avail_states - 1, 16))
        for m0 in range(0, n_obs, m_chunk):
            m1 = min(n_obs, m0 + m_chunk)
            M = m1 - m0
            if M == 1:
                from .adjoint import _weighted_pauli_action_groups

                obs_g = jvp_obs[m0]
                if not obs_g:
                    continue
                costate0 = _weighted_pauli_action_groups(state, dict(obs_g))
                result[b0:b1, m0, :] = _reverse(
                    circuit, sub_bindings, state, costate0, derivatives, n_params
                )
            else:
                costates = _build_costates_for_obs(state, jvp_obs[m0:m1])
                result[b0:b1, m0:m1, :] = _reverse_multi_costate_numpy(
                    circuit.operations,
                    width,
                    sub_bindings,
                    state,
                    costates,
                    derivatives,
                    first_active,
                    n_params,
                )
    return result


def _apply_ops_range_scalar(arr, buf, ops_seq, start, stop, values, width):
    """Apply ops_seq[start:stop] with scalar bindings to (M, 1, 2^width) array."""
    from ..sim.dense import _FIXED, _numpy_gate_matrix
    from .adjoint import (
        _DIRECT_2Q_PAULI_GATES,
        _apply_1q_layer_fused,
        _apply_2q_pauli_inplace,
        _apply_c1q_mix_inplace,
        _apply_cp_inplace,
        _apply_crz_inplace,
        _apply_cx_inplace,
        _apply_cz_inplace,
        _apply_general_multi,
        _apply_swap_inplace,
        _eval_expr,
    )

    idx = start
    while idx < stop:
        op = ops_seq[idx]
        name = op.name
        if name == "barrier" or name == "id":
            idx += 1
            continue
        if len(op.qubits) == 1:
            qubit_mats = {}
            while idx < stop:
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
                    params = [float(_eval_expr(p, values)) for p in op1.params]
                    mat = _numpy_gate_matrix(n1, params, op1.matrix)
                prev = qubit_mats.get(q)
                qubit_mats[q] = mat if prev is None else np.matmul(mat, prev)
                idx += 1
            arr, buf = _apply_1q_layer_fused(arr, buf, qubit_mats, width)
            continue
        if name == "cx":
            _apply_cx_inplace(arr, buf, op.qubits[0], op.qubits[1], width)
        elif name == "cz":
            _apply_cz_inplace(arr, op.qubits[0], op.qubits[1], width)
        elif name == "swap":
            _apply_swap_inplace(arr, buf, op.qubits[0], op.qubits[1], width)
        elif name in _DIRECT_2Q_PAULI_GATES:
            theta = float(_eval_expr(op.params[0], values))
            _apply_2q_pauli_inplace(
                arr, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=False
            )
        elif name == "cp":
            theta = float(_eval_expr(op.params[0], values))
            _apply_cp_inplace(arr, theta, op.qubits[0], op.qubits[1], width, adjoint=False)
        elif name == "crz":
            theta = float(_eval_expr(op.params[0], values))
            _apply_crz_inplace(arr, theta, op.qubits[0], op.qubits[1], width, adjoint=False)
        elif name in ("crx", "cry"):
            theta = float(_eval_expr(op.params[0], values))
            _apply_c1q_mix_inplace(
                arr, buf, name, theta, op.qubits[0], op.qubits[1], width, adjoint=False
            )
        else:
            fixed = _FIXED.get(name)
            if fixed is not None:
                mat = fixed
            else:
                params = [float(_eval_expr(p, values)) for p in op.params]
                mat = _numpy_gate_matrix(name, params, op.matrix)
            arr, buf = _apply_general_multi(arr, buf, mat, op.qubits, width)
        idx += 1
    return arr, buf


def _prefix_shifted_states_numpy(
    ops_seq, width, values, shift_specs, *, max_chunk=64, include_primal=False
):
    """Yield (chunk_indices, states_2d, primal_or_None) using prefix-shared evolution.

    shift_specs: list of (op_idx, p_idx, shifted_val) — need not be pre-sorted.
    Each yielded states_2d has shape (len(chunk_indices), 2^width).
    If include_primal is True, the final yield includes the final primal state (1, 2^width).
    """
    from ..sim.dense import _apply_matrix, _apply_numpy, _numpy_gate_matrix
    from .adjoint import _NUMPY_OPS, _eval_expr

    n_ops = len(ops_seq)
    dim = 1 << width
    if not shift_specs:
        if include_primal:
            primal = np.zeros((1, 1, dim), dtype=np.complex128)
            primal[0, 0, 0] = 1.0
            pbuf = np.empty_like(primal)
            primal, _ = _apply_ops_range_scalar(primal, pbuf, ops_seq, 0, n_ops, values, width)
            yield [], np.empty((0, dim), dtype=np.complex128), primal[0]
        return

    order = sorted(range(len(shift_specs)), key=lambda i: shift_specs[i][0])
    primal = np.zeros((1, 1, dim), dtype=np.complex128)
    primal[0, 0, 0] = 1.0
    pbuf = np.empty_like(primal)
    primal_pos = 0

    n_total = len(order)
    for c0 in range(0, n_total, max_chunk):
        c1 = min(n_total, c0 + max_chunk)
        chunk_orig_indices = order[c0:c1]
        C = len(chunk_orig_indices)
        g_min = shift_specs[chunk_orig_indices[0]][0]

        if g_min > primal_pos:
            primal, pbuf = _apply_ops_range_scalar(
                primal, pbuf, ops_seq, primal_pos, g_min, values, width
            )
            primal_pos = g_min

        work = np.empty((1 + C, 1, dim), dtype=np.complex128)
        buf = np.empty_like(work)
        np.copyto(work[0], primal[0])

        # Group slots (1..C) by op_idx (already sorted!)
        at_op = {}
        for slot, orig_i in enumerate(chunk_orig_indices, 1):
            op_idx, p_idx, sval = shift_specs[orig_i]
            at_op.setdefault(op_idx, []).append((slot, p_idx, sval))
        shift_op_indices = sorted(at_op.keys())

        active = 1
        g = g_min
        for next_shift_g in shift_op_indices:
            if next_shift_g > g:
                w_sub, b_sub = _apply_ops_range_scalar(
                    work[:active], buf[:active], ops_seq, g, next_shift_g, values, width
                )
                if w_sub is not work[:active]:
                    work[:active] = w_sub
                g = next_shift_g

            op = ops_seq[g]
            base_params = [float(_eval_expr(p, values)) for p in op.params]
            # Branch shifted states directly from work[0] (current primal at gate g)
            new_active = active
            for slot, p_idx, sval in at_op[g]:
                sparams = list(base_params)
                sparams[p_idx] = float(sval)
                smat = _numpy_gate_matrix(op.name, sparams, op.matrix)
                if len(op.qubits) <= 2:
                    res = _apply_numpy(work[0], smat, op.qubits, width, out=work[slot])
                    if res is not work[slot]:
                        np.copyto(work[slot], res)
                else:
                    res = _apply_matrix(work[0], smat, op.qubits, width, _NUMPY_OPS)
                    np.copyto(work[slot], res)
                if slot + 1 > new_active:
                    new_active = slot + 1

            # Apply unshifted gate g to work[:active]
            w_sub, b_sub = _apply_ops_range_scalar(
                work[:active], buf[:active], ops_seq, g, g + 1, values, width
            )
            if w_sub is not work[:active]:
                work[:active] = w_sub
            active = new_active
            g += 1

        if g < n_ops:
            w_sub, b_sub = _apply_ops_range_scalar(
                work[:active], buf[:active], ops_seq, g, n_ops, values, width
            )
            if w_sub is not work[:active]:
                work[:active] = w_sub

        final_primal = work[0].copy() if (include_primal and c1 == n_total) else None
        yield chunk_orig_indices, work[1:, 0, :], final_primal


@dataclass(frozen=True)
class _Occurrence:
    path: tuple
    parameter_index: int
    gate: str
    derivatives: tuple


@dataclass(frozen=True)
class ShiftPlan:
    """Compile occurrence-wise Jacobians, JVPs and VJPs for a selected backend.

    parameters fixes source column ownership; method overrides select/reorder it.
    Inputs accept binding rows or named scalar/vector columns. max_reuse_rows
    bounds point grouping; chunk_size bounds submitted shifted circuits. Reuse
    requires the backend's deterministic_expectations contract. Shot estimators
    keep independent requests. Rebuild after changing backend configuration,
    lowering, or the registered backend instance.
    """

    circuit: Circuit
    observables: tuple
    parameters: tuple | None = None
    backend: object = "auto"
    max_qubits: int | None = None
    max_memory_mb: float = 256
    max_branches: int = 256
    seed: int | None = None
    coalesce: bool | None = None
    max_reuse_rows: int = 256
    lowered_circuit: Circuit = field(init=False)
    _occurrences: tuple = field(init=False, repr=False)
    _default_occurrences: tuple = field(init=False, repr=False)
    _symbols: tuple = field(init=False, repr=False)
    _lowered_symbols: tuple = field(init=False, repr=False)
    _execution_backend: object = field(init=False, repr=False)
    _pure_unitary: bool = field(init=False, repr=False)
    _check_exprs: tuple = field(init=False, repr=False)
    _unitary_template: object = field(init=False, repr=False)
    _compiled_obs: object = field(init=False, repr=False)

    def __post_init__(self):
        _require_circuit(self.circuit)
        from ..ir._control import flatten_static_control

        symbols = self.circuit.parameters
        names = _names(self.parameters, symbols)
        obs = _observables(self.observables, self.circuit.num_qubits, label="Shift")
        size = integer(self.max_reuse_rows, "max_reuse_rows", 1)
        ExecutionOptions(self.max_qubits, self.max_memory_mb, self.seed, self.max_branches)
        source = self.circuit
        if source.has_runtime_control and names:
            work = get_compute_kernel()._prepare_budget(self.max_memory_mb).max_bytes // 256
            source = flatten_static_control(source, max_work=min(100_000, work))
        tensor = isinstance(self.backend, str) and self.backend in {"torch", "jax"}
        backend = self.backend if tensor else get_backend(self.backend)
        if not tensor:
            from ..runtime.scheduler import PriorityBackend, resolve_backend

            if isinstance(backend, PriorityBackend):
                from ..runtime.costs import TrainingWorkload
                from ..runtime.scheduler import CostAwareBackend

                work = None
                if isinstance(backend, CostAwareBackend):
                    shifts = TrainingWorkload.parameter_shift(self.circuit, obs, parameters=names)
                    work = replace(
                        backend.workload,
                        gradient_evaluations=max(
                            backend.workload.gradient_evaluations, shifts.gradient_evaluations
                        ),
                    )
                backend = resolve_backend(
                    backend,
                    "expectations",
                    [source],
                    obs,
                    options=ExecutionOptions(
                        self.max_qubits, self.max_memory_mb, self.seed, self.max_branches
                    ),
                    workload=work,
                )
                # A derivative evaluation must keep the provider's lowering,
                # noise placement and determinism contract for all its shifts.
                object.__setattr__(self, "backend", backend)
        exact = tensor or backend.capabilities.deterministic_expectations
        if self.coalesce is not None and type(self.coalesce) is not bool:
            raise ValidationError("coalesce must be a boolean or None.")
        if self.coalesce and not exact:
            raise ValidationError(
                "Job coalescing requires deterministic_expectations=True on the backend."
            )
        prepare = None if tensor else getattr(backend, "prepare_gradient_circuit", None)
        if prepare is not None and not callable(prepare):
            raise ValidationError("prepare_gradient_circuit must be callable.")
        lowered = source if prepare is None else prepare(source)
        if (
            not isinstance(lowered, Circuit)
            or lowered.num_qubits != self.circuit.num_qubits
            or set(lowered.parameters) - set(symbols)
        ):
            raise ValidationError(
                "Backend gradient preparation must preserve wires and parameter names."
            )
        positions = {name: index for index, name in enumerate(names)}
        derivatives, occurrences = {}, []
        loop_blocks = set()
        for path, op in lowered.walk_operations():
            if op.name == "while_loop":
                loop_blocks.add(path + (0,))
            for index, angle in enumerate(op.params):
                selected = angle.parameters & positions.keys()
                if selected and any(path[:i] in loop_blocks for i in range(2, len(path), 2)):
                    raise ValidationError(
                        "Parameter shifts inside runtime loops can shift a gate multiple times. "
                        "Use native Torch/JAX differentiation for feedback loops."
                    )
                partials = []
                for name in sorted(selected, key=positions.__getitem__):
                    key = (id(angle), name)
                    if key not in derivatives:
                        derivative = angle.derivative(name)
                        derivatives[key] = (
                            derivative if derivative.parameters else real(derivative.evaluate({}))
                        )
                    partials.append((positions[name], derivatives[key]))
                if partials:
                    occurrences.append(_Occurrence(path, index, op.name, tuple(partials)))
        occ_tuple = tuple(occurrences)
        default_occ = tuple((o, o.derivatives) for o in occ_tuple)
        pure_unitary = (
            not self.circuit.has_effects
            and not self.circuit.has_runtime_control
            and not lowered.has_effects
            and not lowered.has_runtime_control
        )
        check_exprs = []
        if pure_unitary:
            seen_exprs = set()
            for circ in (self.circuit, lowered) if lowered is not self.circuit else (self.circuit,):
                gp = circ.global_phase
                if not _is_simple_param(gp) and (gp.op is not None or gp.terms):
                    if id(gp) not in seen_exprs:
                        seen_exprs.add(id(gp))
                        check_exprs.append(gp)
                for op in circ.operations:
                    for angle in op.params:
                        if not _is_simple_param(angle) and (angle.op is not None or angle.terms):
                            if id(angle) not in seen_exprs:
                                seen_exprs.add(id(angle))
                                check_exprs.append(angle)
        for name, value in (
            ("parameters", names),
            ("observables", obs),
            ("max_reuse_rows", size),
            ("coalesce", exact if self.coalesce is None else self.coalesce),
            ("lowered_circuit", lowered),
            ("_occurrences", occ_tuple),
            ("_default_occurrences", default_occ),
            ("_symbols", symbols),
            ("_lowered_symbols", lowered.parameters),
            ("_execution_backend", backend),
            ("_pure_unitary", pure_unitary),
            ("_check_exprs", tuple(check_exprs)),
            ("_unitary_template", None),
            ("_compiled_obs", None),
        ):
            object.__setattr__(self, name, value)

    @property
    def occurrence_count(self):
        return len(self._occurrences)

    @property
    def shift_evaluations(self):
        """Uncoalesced VJP/Jacobian circuit count per input row, excluding primal."""
        return sum(
            4 if o.gate in {"crx", "cry", "crz"} else 3 if o.gate == "amplitude_damping" else 2
            for o in self._occurrences
        )

    def _get_compiled_obs(self):
        compiled = self._compiled_obs
        if compiled is None:
            from .adjoint import _compile_observables

            compiled = _compile_observables(self.observables)
            object.__setattr__(self, "_compiled_obs", compiled)
        return compiled

    def _pack_rows(self, columns, count):
        if not self._symbols:
            return None
        packed = np.empty((count, len(self._symbols)), dtype="<f8")
        for col_idx, name in enumerate(self._symbols):
            packed[:, col_idx] = columns[name]
        return packed

    def _bindings(self, bindings, batch_size):
        columns, count = _binding_columns(bindings, self._symbols, batch_size, label="Shift")
        if self._pure_unitary:
            for expr in self._check_exprs:
                expr.evaluate(columns)
            return columns, count
        packed = self._pack_rows(columns, count)
        checked = set()
        for index in range(count):
            key = b"" if packed is None else packed[index].tobytes()
            if key in checked:
                continue
            values = {name: columns[name][index] for name in self._symbols}
            # Scalar IR binding is the authoritative domain check. Preflight
            # all source and lowered rows before submitting any external work.
            self.circuit.bind(values)
            if self.lowered_circuit is not self.circuit:
                self.lowered_circuit.bind({name: values[name] for name in self._lowered_symbols})
            if len(checked) >= self.max_reuse_rows:
                checked.clear()
            checked.add(key)
        return columns, count

    def _selection(self, parameters):
        names = _names(parameters, self.parameters)
        if names == self.parameters:
            return names, self._default_occurrences
        source_positions = {name: index for index, name in enumerate(self.parameters)}
        positions = {source_positions[name]: index for index, name in enumerate(names)}
        occurrences = tuple(
            (
                occurrence,
                tuple((positions[p], expr) for p, expr in occurrence.derivatives if p in positions),
            )
            for occurrence in self._occurrences
            if any(p in positions for p, _ in occurrence.derivatives)
        )
        return names, occurrences

    def _options(self, overrides):
        options = dict(
            max_qubits=self.max_qubits,
            max_memory_mb=self.max_memory_mb,
            max_branches=self.max_branches,
            seed=self.seed,
        )
        if set(overrides) - set(options):
            raise ValidationError("Unknown shift execution option.")
        options.update(overrides)
        ExecutionOptions(**options)
        return options

    def _backend(self):
        if isinstance(self.backend, str) and self.backend not in {"torch", "jax"}:
            if get_backend(self.backend) is not self._execution_backend:
                raise ValidationError(
                    "Registered backend changed; recreate the shift plan or layer."
                )
        if (
            self.coalesce
            and not isinstance(self._execution_backend, str)
            and not self._execution_backend.capabilities.deterministic_expectations
        ):
            raise ValidationError("Backend determinism changed; recreate the shift plan or layer.")
        return self._execution_backend

    def _groups(self, columns, count):
        if not self.coalesce:
            yield from ((index,) for index in range(count))
            return
        packed = self._pack_rows(columns, count)
        for start in range(0, count, self.max_reuse_rows):
            groups = {}
            end = min(count, start + self.max_reuse_rows)
            if packed is None:
                yield tuple(range(start, end))
                continue
            for index in range(start, end):
                groups.setdefault(packed[index].tobytes(), []).append(index)
            yield from (tuple(indices) for indices in groups.values())

    def _tasks(self, columns, count, occurrences, mode, vectors):
        for members in self._groups(columns, count):
            indices = np.asarray(members, dtype=int)
            if mode == "vjp":
                indices = indices[np.any(vectors[indices] != 0, axis=-1)]
            if not indices.size:
                continue
            row0 = indices[0]
            values = {name: columns[name][row0] for name in self._lowered_symbols}
            bound = None
            bound_ops = None
            for occurrence, partials in occurrences:
                if mode == "jvp":
                    if len(indices) == 1:
                        row = vectors[row0]
                        direction = sum(
                            _coefficient(expr, values) * row[p]
                            for p, expr in partials
                            if row[p] != 0
                        )
                        if direction == 0:
                            continue
                        recipients, coefficients = indices, (direction,)
                    else:
                        direction = np.zeros(len(indices))
                        for position, expr in partials:
                            selected = vectors[indices, position]
                            if np.any(selected != 0):
                                direction += _coefficient(expr, values) * selected
                        keep = direction != 0
                        recipients, coefficients = indices[keep], direction[keep]
                        if not recipients.size:
                            continue
                else:
                    coefficients = tuple(
                        (position, value)
                        for position, expr in partials
                        if (value := _coefficient(expr, values)) != 0
                    )
                    if not coefficients:
                        continue
                    recipients = indices
                if bound is None:
                    bound = self.lowered_circuit.bind(values)
                    bound_ops = bound.operations
                path = occurrence.path
                flat = len(path) == 1
                operation = bound_ops[path[0]] if flat else bound.operation_at(path)
                p_idx = occurrence.parameter_index
                base = operation.params[p_idx].constant
                shifts, absolute = _recipe(occurrence.gate, base)
                single_param = len(operation.params) == 1
                for shift, weight in shifts:
                    val = shift if absolute else base + shift
                    expr = _CONST_EXPR.get(val) if absolute else None
                    if expr is None:
                        expr = expression(val)
                    if single_param:
                        new_op = replace(operation, params=(expr,))
                    else:
                        params = list(operation.params)
                        params[p_idx] = expr
                        new_op = replace(operation, params=tuple(params))
                    if flat:
                        op_pos = path[0]
                        job = replace(
                            bound,
                            operations=bound_ops[:op_pos] + (new_op,) + bound_ops[op_pos + 1 :],
                        )
                    else:
                        job = bound.replace_operation(path, new_op)
                    yield recipients, coefficients, weight, job

    def _get_unitary_template(self):
        tpl = self._unitary_template
        if tpl is None:
            tpl = _build_unitary_template(self.lowered_circuit)
            object.__setattr__(self, "_unitary_template", tpl)
        return tpl

    def _unitary_shift_tasks(
        self, columns, count, occurrences, mode, vectors, slot_exprs, slot_map
    ):
        for members in self._groups(columns, count):
            indices = np.asarray(members, dtype=int)
            if mode == "vjp":
                indices = indices[np.any(vectors[indices] != 0, axis=-1)]
            if not indices.size:
                continue
            row0 = indices[0]
            values = {name: columns[name][row0] for name in self._lowered_symbols}
            base_angles = None
            for occurrence, partials in occurrences:
                if mode == "jvp":
                    if len(indices) == 1:
                        row = vectors[row0]
                        direction = sum(
                            _coefficient(expr, values) * row[p]
                            for p, expr in partials
                            if row[p] != 0
                        )
                        if direction == 0:
                            continue
                        recipients, coefficients = indices, (direction,)
                    else:
                        direction = np.zeros(len(indices))
                        for position, expr in partials:
                            selected = vectors[indices, position]
                            if np.any(selected != 0):
                                direction += _coefficient(expr, values) * selected
                        keep = direction != 0
                        recipients, coefficients = indices[keep], direction[keep]
                        if not recipients.size:
                            continue
                else:
                    coefficients = tuple(
                        (position, value)
                        for position, expr in partials
                        if (value := _coefficient(expr, values)) != 0
                    )
                    if not coefficients:
                        continue
                    recipients = indices
                if base_angles is None:
                    base_angles = np.array(
                        [
                            float(
                                values[expr.terms[0][0]]
                                if _is_simple_param(expr)
                                else expr.evaluate(values)
                            )
                            for expr in slot_exprs
                        ],
                        dtype=np.float64,
                    )
                slot_idx = slot_map[(occurrence.path[0], occurrence.parameter_index)]
                base = base_angles[slot_idx]
                shifts, absolute = _recipe(occurrence.gate, base)
                for shift, weight in shifts:
                    shifted_val = shift if absolute else base + shift
                    yield recipients, coefficients, weight, base_angles, slot_idx, shifted_val

    def _accumulate_chunk(self, values, group, mode, vectors, result, kernel):
        for value, entry in zip(values, group, strict=True):
            rows, coefficients, weight = entry[0], entry[1], entry[2]
            delta = weight * value
            if len(rows) == 1:
                row = rows[0]
                if mode == "jvp":
                    result[row] += coefficients[0] * delta
                else:
                    product = float(kernel.matmul(vectors[row], delta)) if mode == "vjp" else delta
                    for position, coefficient in coefficients:
                        if mode == "vjp":
                            result[row, position] += coefficient * product
                        else:
                            result[row, :, position] += coefficient * product
            elif mode == "jvp":
                result[rows] += coefficients[:, None] * delta
            else:
                product = kernel.matmul(vectors[rows], delta) if mode == "vjp" else delta
                for position, coefficient in coefficients:
                    if mode == "vjp":
                        result[rows, position] += coefficient * product
                    else:
                        result[rows, :, position] += coefficient * product

    def _evaluate_unitary_adjoint(
        self, columns, count, occurrences, mode, vectors, result, options
    ):
        """Exact local-NumPy unitary parameter-shift via adjoint / tangent propagation."""
        from .adjoint import (
            _angle_direction,
            _check_adjoint,
            _costate,
            _forward,
            _jvp_observable_dot,
            _reverse,
            _tangent_forward,
        )

        if count == 0 or not occurrences:
            return result

        circuit = self.lowered_circuit
        max_qubits = options["max_qubits"]
        max_memory_mb = options["max_memory_mb"]
        row_mib = _check_adjoint(circuit, max_qubits, max_memory_mb)
        budget = memory_budget(max_memory_mb)
        b_chunk = max(1, min(count, 64, int(budget // max(row_mib, 1e-9))))

        derivatives = _compile_adjoint_derivatives(len(circuit.operations), occurrences)
        costate_terms, jvp_obs = self._get_compiled_obs()
        lowered_cols = {name: columns[name] for name in self._lowered_symbols}

        if mode == "jacobian":
            n_params = result.shape[2]
            groups = list(self._groups(columns, count))
            rep_indices = np.array([g[0] for g in groups], dtype=int)
            rep_bindings = {name: col[rep_indices] for name, col in lowered_cols.items()}
            jac = _adjoint_jacobian_batch(
                circuit,
                rep_bindings,
                len(rep_indices),
                jvp_obs,
                derivatives,
                n_params,
                max_memory_mb,
            )
            for u, members in enumerate(groups):
                if len(members) == 1:
                    result[members[0]] = jac[u]
                else:
                    result[list(members)] = jac[u]
            if not np.isfinite(result).all():
                raise ValidationError("Shift derivatives exceed finite real precision.")
            return result

        if mode == "vjp":
            n_params = result.shape[1]
            active_rows = np.flatnonzero(np.any(vectors != 0, axis=-1))
            if not active_rows.size:
                return result
            # When many rows share identical bindings and M is small, compute Jacobian once
            if self.coalesce and len(active_rows) > 1:
                groups = list(self._groups(columns, count))
                active_groups = [[idx for idx in g if np.any(vectors[idx] != 0)] for g in groups]
                active_groups = [g for g in active_groups if g]
                if len(active_groups) * len(self.observables) < len(active_rows):
                    rep_indices = np.array([g[0] for g in active_groups], dtype=int)
                    rep_bindings = {name: col[rep_indices] for name, col in lowered_cols.items()}
                    jac = _adjoint_jacobian_batch(
                        circuit,
                        rep_bindings,
                        len(rep_indices),
                        jvp_obs,
                        derivatives,
                        n_params,
                        max_memory_mb,
                    )
                    for u, members in enumerate(active_groups):
                        result[members] = np.einsum("bm,mp->bp", vectors[members], jac[u])
                    if not np.isfinite(result).all():
                        raise ValidationError("Shift derivatives exceed finite real precision.")
                    return result

            for start in range(0, len(active_rows), b_chunk):
                idx_slice = active_rows[start : start + b_chunk]
                local = {name: col[idx_slice] for name, col in lowered_cols.items()}
                state = _forward(circuit, local, len(idx_slice), max_memory_mb=max_memory_mb)
                costate = _costate(
                    state,
                    self.observables,
                    vectors[idx_slice],
                    _precomputed=costate_terms,
                )
                result[idx_slice] = _reverse(circuit, local, state, costate, derivatives, n_params)
            if not np.isfinite(result).all():
                raise ValidationError("Shift derivatives exceed finite real precision.")
            return result

        # mode == "jvp"
        active_rows = np.flatnonzero(np.any(vectors != 0, axis=-1))
        if not active_rows.size:
            return result
        for start in range(0, len(active_rows), b_chunk):
            idx_slice = active_rows[start : start + b_chunk]
            local = {name: col[idx_slice] for name, col in lowered_cols.items()}
            direction = vectors[idx_slice]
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
                circuit,
                local,
                derivatives,
                direction,
                _precomputed_dirs=precomputed_dirs,
            )
            for j, pre_obs in enumerate(jvp_obs):
                result[idx_slice, j] = _jvp_observable_dot(state, tangent, pre_obs)
        if not np.isfinite(result).all():
            raise ValidationError("Shift derivatives exceed finite real precision.")
        return result

    def _evaluate(self, columns, count, occurrences, mode, vectors, result, chunk_size, options):
        size = integer(chunk_size, "chunk_size", 2)
        options = self._options(options)
        backend = self._backend()
        seed = _shift_sampler_seed(backend, options)
        kernel = get_compute_kernel()
        flat_unitary = (
            seed[0] is None and self._pure_unitary and all(len(o.path) == 1 for o, _ in occurrences)
        )
        if (
            flat_unitary
            and _is_local_numpy_backend(
                backend,
                width=self.lowered_circuit.num_qubits,
                chunk_size=size,
                options=options,
                adjoint=True,
            )
            and all(o.gate in _EXACT_SHIFT_GATES for o, _ in occurrences)
        ):
            return self._evaluate_unitary_adjoint(
                columns, count, occurrences, mode, vectors, result, options
            )
        if flat_unitary and _is_local_numpy_backend(
            backend,
            width=self.lowered_circuit.num_qubits,
            chunk_size=size,
            options=options,
        ):
            from ..sim.dense import _expectations_from_state, _TensorOps, statevector

            template, slot_names, slot_exprs, slot_map = self._get_unitary_template()
            n_slots = len(slot_names)
            ops = _TensorOps("numpy")
            tasks = iter(
                self._unitary_shift_tasks(
                    columns, count, occurrences, mode, vectors, slot_exprs, slot_map
                )
            )
            while group := list(islice(tasks, size)):
                m = len(group)
                angle_matrix = np.empty((m, n_slots), dtype=np.float64)
                for j, (_, _, _, base_angles, slot_idx, shifted_val) in enumerate(group):
                    angle_matrix[j] = base_angles
                    angle_matrix[j, slot_idx] = shifted_val
                chunk_bindings = {slot_names[k]: angle_matrix[:, k] for k in range(n_slots)}
                states = statevector(
                    template,
                    chunk_bindings,
                    backend="numpy",
                    max_qubits=options["max_qubits"],
                    max_memory_mb=options["max_memory_mb"],
                )
                values = _expectations_from_state(
                    states, self.observables, template.num_qubits, ops
                )
                self._accumulate_chunk(values, group, mode, vectors, result, kernel)
            if not np.isfinite(result).all():
                raise ValidationError("Shift derivatives exceed finite real precision.")
            return result

        offset = 0
        tasks = iter(self._tasks(columns, count, occurrences, mode, vectors))
        while group := list(islice(tasks, size)):
            values, _ = _shift_readouts(
                [task[3] for task in group], self.observables, backend, options, seed, offset
            )
            offset += len(group)
            self._accumulate_chunk(values, group, mode, vectors, result, kernel)
        if not np.isfinite(result).all():
            raise ValidationError("Shift derivatives exceed finite real precision.")
        return result

    def jacobian(self, bindings, *, parameters=None, chunk_size=64, batch_size=None, **options):
        """Return the explicitly requested (batch, readouts, parameters) Jacobian."""
        names, occurrences = self._selection(parameters)
        columns, count = self._bindings(bindings, batch_size)
        result = np.zeros((count, len(self.observables), len(names)))
        return self._evaluate(
            columns, count, occurrences, "jacobian", None, result, chunk_size, options
        )

    def linearize(self, bindings, *, parameters=None, chunk_size=64, batch_size=None, **options):
        """Evaluate primal and a bounded explicit Jacobian in shared submission batches.

        This opts into O(batch*readouts*parameters) storage to avoid a second
        provider round trip when loss cotangents become available. A whole
        stencil is one submission only when it fits chunk_size/provider limits.
        """
        from ._linearization import linearize

        return linearize(
            self,
            bindings,
            parameters=parameters,
            chunk_size=chunk_size,
            batch_size=batch_size,
            **options,
        )

    def vjp(
        self, bindings, cotangents, *, parameters=None, chunk_size=64, batch_size=None, **options
    ):
        """Stream (batch, parameters) contractions without a dense Jacobian."""
        names, occurrences = self._selection(parameters)
        columns, count = self._bindings(bindings, batch_size)
        vectors = _real_array(cotangents, (count, len(self.observables)), "Cotangents")
        result = np.zeros((count, len(names)))
        return self._evaluate(
            columns, count, occurrences, "vjp", vectors, result, chunk_size, options
        )

    def jvp(
        self, bindings, tangents, *, parameters=None, chunk_size=64, batch_size=None, **options
    ):
        """Stream (batch, readouts) directions; cancelled occurrences submit no jobs."""
        names, occurrences = self._selection(parameters)
        columns, count = self._bindings(bindings, batch_size)
        vectors = _real_array(tangents, (count, len(names)), "Tangents")
        result = np.zeros((count, len(self.observables)))
        return self._evaluate(
            columns, count, occurrences, "jvp", vectors, result, chunk_size, options
        )

    def _second_derivatives(self, occurrences, names):
        """Return list of (occ_idx, i, j, d2_expr) for non-zero symbolic 2nd derivatives."""
        entries = []
        for occ_idx, (_occ, partials) in enumerate(occurrences):
            for pos_i, d1 in partials:
                if not isinstance(d1, Expression) or not d1.parameters:
                    continue
                for pos_j, _ in partials:
                    name_j = names[pos_j]
                    if name_j not in d1.parameters:
                        continue
                    d2 = d1.derivative(name_j)
                    if d2.parameters:
                        entries.append((occ_idx, pos_i, pos_j, d2))
                    else:
                        val = real(d2.evaluate({}))
                        if val != 0.0:
                            entries.append((occ_idx, pos_i, pos_j, val))
        return entries

    def _hessian_unitary_numpy(self, columns, count, names, occurrences, size, options):
        """Compute (count, M, P, P) Hessian in O(P * G * 2^n) via prefix-shared shifts + adjoint."""
        from .adjoint import _check_adjoint, _reverse

        circuit = self.lowered_circuit
        width = circuit.num_qubits
        n_obs = len(self.observables)
        n_params = len(names)
        n_occ = len(occurrences)
        result = np.zeros((count, n_obs, n_params, n_params), dtype=np.float64)
        if count == 0 or n_occ == 0 or n_obs == 0 or n_params == 0:
            return result

        max_qubits = options["max_qubits"]
        max_memory_mb = options["max_memory_mb"]
        _check_adjoint(circuit, max_qubits, max_memory_mb)

        template, slot_names, slot_exprs, slot_map = self._get_unitary_template()
        _, jvp_obs = self._get_compiled_obs()

        # Build occurrence-indexed derivative table for template (each occurrence -> own column)
        occ_by_op = {}
        one_expr = expression(1.0)
        for occ_idx, (occ, _) in enumerate(occurrences):
            occ_by_op.setdefault(occ.path[0], []).append(
                (occ.parameter_index, ((occ_idx, one_expr),))
            )
        occ_derivatives = tuple(
            tuple(occ_by_op.get(i, ())) for i in range(len(template.operations))
        )
        first_active = next(i for i, d in enumerate(occ_derivatives) if d)

        d2_entries = self._second_derivatives(occurrences, names)
        need_primal_grad = bool(d2_entries)

        budget_bytes = memory_budget(max_memory_mb) * (1 << 20)
        state_bytes = 16 * (1 << width)
        # Bound shift chunk size so (1 + C) * 2 buffers fit in budget
        max_shift_chunk = max(1, min(size, int(budget_bytes // max(1, 4 * state_bytes)) - 1))

        for members in self._groups(columns, count):
            row0 = members[0]
            values = {name: columns[name][row0] for name in self._lowered_symbols}

            # Evaluate J_alpha[occ_idx, p] and base slot angles
            j_alpha = np.zeros((n_occ, n_params), dtype=np.float64)
            for occ_idx, (_, partials) in enumerate(occurrences):
                for pos, expr in partials:
                    j_alpha[occ_idx, pos] = _coefficient(expr, values)

            base_angles = [
                float(values[expr.terms[0][0]] if _is_simple_param(expr) else expr.evaluate(values))
                for expr in slot_exprs
            ]

            shift_specs = []
            shift_meta = []  # (occ_idx, slot_idx, shifted_val, weight)
            for occ_idx, (occ, _) in enumerate(occurrences):
                op_idx = occ.path[0]
                p_idx = occ.parameter_index
                slot_idx = slot_map[(op_idx, p_idx)]
                base = base_angles[slot_idx]
                shifts, absolute = _recipe(occ.gate, base)
                for shift, weight in shifts:
                    sval = shift if absolute else base + shift
                    shift_specs.append((op_idx, p_idx, sval))
                    shift_meta.append((occ_idx, slot_idx, sval, weight))

            h_occ = np.zeros((n_obs, n_occ, n_occ), dtype=np.float64)
            g_occ = np.zeros((n_obs, n_occ), dtype=np.float64) if need_primal_grad else None

            for chunk_indices, states_chunk, primal_state in _prefix_shifted_states_numpy(
                circuit.operations,
                width,
                values,
                shift_specs,
                max_chunk=max_shift_chunk,
                include_primal=need_primal_grad,
            ):
                C = len(chunk_indices)
                if C > 0:
                    # Build slot bindings: scalar floats for unshifted slots, 1D arrays for shifted
                    # slots
                    shifted_slots = {}
                    for local_j, orig_i in enumerate(chunk_indices):
                        _, slot_idx, sval, _ = shift_meta[orig_i]
                        arr = shifted_slots.get(slot_idx)
                        if arr is None:
                            arr = np.full(C, base_angles[slot_idx], dtype=np.float64)
                            shifted_slots[slot_idx] = arr
                        arr[local_j] = sval
                    chunk_bindings = {
                        slot_names[k]: shifted_slots.get(k, base_angles[k])
                        for k in range(len(slot_names))
                    }

                    avail_states = max(2, int(budget_bytes // max(1, 2 * C * state_bytes)))
                    m_chunk = max(1, min(n_obs, avail_states - 1, 16))
                    for m0 in range(0, n_obs, m_chunk):
                        m1 = min(n_obs, m0 + m_chunk)
                        M = m1 - m0
                        costates = _build_costates_for_obs(states_chunk, jvp_obs[m0:m1])
                        if M == 1:
                            grads = _reverse(
                                template,
                                chunk_bindings,
                                states_chunk,
                                costates[0],
                                occ_derivatives,
                                n_occ,
                            )[:, None, :]
                        else:
                            grads = _reverse_multi_costate_numpy(
                                template.operations,
                                width,
                                chunk_bindings,
                                states_chunk,
                                costates,
                                occ_derivatives,
                                first_active,
                                n_occ,
                            )
                        for local_j, orig_i in enumerate(chunk_indices):
                            occ_a, _, _, weight = shift_meta[orig_i]
                            h_occ[m0:m1, occ_a, :] += weight * grads[local_j]

                if need_primal_grad and primal_state is not None:
                    primal_bindings = {
                        slot_names[k]: base_angles[k] for k in range(len(slot_names))
                    }
                    avail_states = max(2, int(budget_bytes // max(1, 2 * state_bytes)))
                    m_chunk = max(1, min(n_obs, avail_states - 1, 16))
                    for m0 in range(0, n_obs, m_chunk):
                        m1 = min(n_obs, m0 + m_chunk)
                        M = m1 - m0
                        costates = _build_costates_for_obs(primal_state, jvp_obs[m0:m1])
                        if M == 1:
                            g_occ[m0] = _reverse(
                                template,
                                primal_bindings,
                                primal_state,
                                costates[0],
                                occ_derivatives,
                                n_occ,
                            )[0]
                        else:
                            g_occ[m0:m1] = _reverse_multi_costate_numpy(
                                template.operations,
                                width,
                                primal_bindings,
                                primal_state,
                                costates,
                                occ_derivatives,
                                first_active,
                                n_occ,
                            )[0]

            h_param = np.einsum("mab,ai,bj->mij", h_occ, j_alpha, j_alpha)
            if need_primal_grad:
                for occ_idx, pos_i, pos_j, d2_expr in d2_entries:
                    d2_val = _coefficient(d2_expr, values)
                    if d2_val != 0.0:
                        h_param[:, pos_i, pos_j] += g_occ[:, occ_idx] * d2_val

            if len(members) == 1:
                result[row0] = h_param
            else:
                result[list(members)] = h_param

        if not np.isfinite(result).all():
            raise ValidationError("Shift Hessian exceeds finite real precision.")
        return result

    def hessian(self, bindings, *, parameters=None, chunk_size=64, batch_size=None, **options):
        """Return the (batch, readouts, parameters, parameters) parameter-shift Hessian."""
        size = integer(chunk_size, "chunk_size", 2)
        options = self._options(options)
        backend = self._backend()
        seed = _shift_sampler_seed(backend, options)
        names, occurrences = self._selection(parameters)
        columns, count = self._bindings(bindings, batch_size)
        n_obs = len(self.observables)
        n_params = len(names)
        if count == 0 or not occurrences or n_obs == 0 or n_params == 0:
            return np.zeros((count, n_obs, n_params, n_params), dtype=np.float64)

        if (
            seed[0] is None
            and self._pure_unitary
            and all(len(o.path) == 1 for o, _ in occurrences)
            and all(o.gate in _EXACT_SHIFT_GATES for o, _ in occurrences)
            and _is_local_numpy_backend(
                backend,
                width=self.lowered_circuit.num_qubits,
                chunk_size=size,
                options=options,
                adjoint=True,
            )
        ):
            return self._hessian_unitary_numpy(columns, count, names, occurrences, size, options)

        # General backend fallback: symmetric 2nd-order parameter-shift stencils via _shift_readouts
        result = np.zeros((count, n_obs, n_params, n_params), dtype=np.float64)
        n_occ = len(occurrences)
        d2_entries = self._second_derivatives(occurrences, names)

        def _replace_param(bound_circ, occ, val, absolute):
            op = bound_circ.operation_at(occ.path)
            expr = _CONST_EXPR.get(val) if absolute else None
            if expr is None:
                expr = expression(val)
            params = list(op.params)
            params[occ.parameter_index] = expr
            new_op = replace(op, params=tuple(params))
            if len(occ.path) == 1:
                pos = occ.path[0]
                ops = bound_circ.operations
                return replace(bound_circ, operations=ops[:pos] + (new_op,) + ops[pos + 1 :])
            return bound_circ.replace_operation(occ.path, new_op)

        offset = 0
        for members in self._groups(columns, count):
            row0 = members[0]
            values = {name: columns[name][row0] for name in self._lowered_symbols}
            bound = self.lowered_circuit.bind(values)

            j_alpha = np.zeros((n_occ, n_params), dtype=np.float64)
            for occ_idx, (_, partials) in enumerate(occurrences):
                for pos, expr in partials:
                    j_alpha[occ_idx, pos] = _coefficient(expr, values)

            recipes = []
            bases = []
            for occ, _ in occurrences:
                base = bound.operation_at(occ.path).params[occ.parameter_index].constant
                bases.append(base)
                recipes.append(_recipe(occ.gate, base))

            jobs = []
            job_meta = []  # ("h", a, b, weight) or ("g", a, weight)
            for a in range(n_occ):
                occ_a = occurrences[a][0]
                shifts_a, abs_a = recipes[a]
                # Diagonal (a, a): combine shift recipe with itself
                if abs_a:
                    if occ_a.gate in {"amplitude_damping", "phase_damping"}:
                        scale2 = 1.0 / (4.0 * (1.0 - bases[a]) ** 1.5)
                        d2_shifts = (
                            ((0.0, -scale2), (1.0, scale2))
                            if occ_a.gate == "phase_damping"
                            else ((0.0, scale2), (1.0, 3.0 * scale2), (0.75, -4.0 * scale2))
                        )
                        for s_val, w_tot in d2_shifts:
                            jobs.append(_replace_param(bound, occ_a, s_val, True))
                            job_meta.append(("h", a, a, w_tot))
                else:
                    combined = {}
                    for s1, w1 in shifts_a:
                        for s2, w2 in shifts_a:
                            total_shift = round(s1 + s2, 12)
                            combined[total_shift] = combined.get(total_shift, 0.0) + w1 * w2
                    for total_shift, w_tot in combined.items():
                        if abs(w_tot) < 1e-15:
                            continue
                        val = bases[a] + total_shift
                        jobs.append(_replace_param(bound, occ_a, val, False))
                        job_meta.append(("h", a, a, w_tot))

                # Off-diagonal (a, b) with b > a
                for b in range(a + 1, n_occ):
                    occ_b = occurrences[b][0]
                    shifts_b, abs_b = recipes[b]
                    for sa, wa in shifts_a:
                        val_a = sa if abs_a else bases[a] + sa
                        circ_a = _replace_param(bound, occ_a, val_a, abs_a)
                        for sb, wb in shifts_b:
                            val_b = sb if abs_b else bases[b] + sb
                            jobs.append(_replace_param(circ_a, occ_b, val_b, abs_b))
                            job_meta.append(("h", a, b, wa * wb))

            if d2_entries:
                needed_occs = sorted({occ_idx for occ_idx, _, _, _ in d2_entries})
                for a in needed_occs:
                    occ_a = occurrences[a][0]
                    shifts_a, abs_a = recipes[a]
                    for sa, wa in shifts_a:
                        val_a = sa if abs_a else bases[a] + sa
                        jobs.append(_replace_param(bound, occ_a, val_a, abs_a))
                        job_meta.append(("g", a, -1, wa))

            h_occ = np.zeros((n_obs, n_occ, n_occ), dtype=np.float64)
            g_occ = np.zeros((n_obs, n_occ), dtype=np.float64) if d2_entries else None
            for start in range(0, len(jobs), size):
                chunk_jobs = jobs[start : start + size]
                chunk_meta = job_meta[start : start + size]
                vals, _ = _shift_readouts(
                    chunk_jobs, self.observables, backend, options, seed, offset
                )
                offset += len(chunk_jobs)
                for val, (kind, a, b, w) in zip(vals, chunk_meta, strict=True):
                    if kind == "h":
                        h_occ[:, a, b] += w * val
                        if a != b:
                            h_occ[:, b, a] += w * val
                    else:
                        g_occ[:, a] += w * val

            h_param = np.einsum("mab,ai,bj->mij", h_occ, j_alpha, j_alpha)
            if d2_entries:
                for occ_idx, pos_i, pos_j, d2_expr in d2_entries:
                    d2_val = _coefficient(d2_expr, values)
                    if d2_val != 0.0:
                        h_param[:, pos_i, pos_j] += g_occ[:, occ_idx] * d2_val

            if len(members) == 1:
                result[row0] = h_param
            else:
                result[list(members)] = h_param

        if not np.isfinite(result).all():
            raise ValidationError("Shift Hessian exceeds finite real precision.")
        return result


def _wrapper_plan(circuit, observables, parameters, backend, options):
    constructor = {
        key: options.pop(key)
        for key in (
            "coalesce",
            "max_reuse_rows",
            "max_qubits",
            "max_memory_mb",
            "max_branches",
            "seed",
        )
        if key in options
    }
    return ShiftPlan(circuit, observables, parameters, backend, **constructor)


def parameter_shift_jacobian(
    circuit,
    observables,
    bindings_batch,
    *,
    parameters=None,
    chunk_size=64,
    backend="auto",
    **options,
):
    """Return a (batch, readouts, parameters) Jacobian in source parameter order."""
    return _wrapper_plan(circuit, observables, parameters, backend, options).jacobian(
        bindings_batch, chunk_size=chunk_size, **options
    )


def parameter_shift_vjp(
    circuit,
    observables,
    bindings_batch,
    cotangents,
    *,
    parameters=None,
    chunk_size=64,
    backend="auto",
    **options,
):
    """Return streamed (batch, parameters) cotangent contractions."""
    return _wrapper_plan(circuit, observables, parameters, backend, options).vjp(
        bindings_batch, cotangents, chunk_size=chunk_size, **options
    )


def parameter_shift_jvp(
    circuit,
    observables,
    bindings_batch,
    tangents,
    *,
    parameters=None,
    chunk_size=64,
    backend="auto",
    **options,
):
    """Return streamed (batch, readouts) directional derivatives."""
    return _wrapper_plan(circuit, observables, parameters, backend, options).jvp(
        bindings_batch, tangents, chunk_size=chunk_size, **options
    )


def parameter_shift_hessian(
    circuit,
    observables,
    bindings_batch,
    *,
    parameters=None,
    chunk_size=64,
    backend="auto",
    **options,
):
    """Return a (batch, readouts, parameters, parameters) parameter-shift Hessian."""
    return _wrapper_plan(circuit, observables, parameters, backend, options).hessian(
        bindings_batch, chunk_size=chunk_size, **options
    )


def parameter_shift(circuit, observable, bindings, **options):
    names = _names(options.get("parameters"), _require_circuit(circuit).parameters)
    options["parameters"] = names
    jacobian = parameter_shift_jacobian(circuit, (observable,), (bindings,), **options)[0, 0]
    return dict(zip(names, jacobian.tolist(), strict=True))


def finite_difference_jacobian(
    circuit,
    observables,
    bindings_batch,
    *,
    parameters=None,
    eps=1e-6,
    order=2,
    chunk_size=64,
    backend="auto",
    **options,
):
    """Return a batched (batch, readouts, parameters) central finite-difference Jacobian.

    Supports 2nd-order (2-point) and 4th-order (4-point) central stencils.
    On local NumPy pure-unitary circuits, all stencil perturbations are evaluated
    in vectorized batched statevector/expectation calls.
    """
    _require_circuit(circuit)
    eps = real(eps)
    if eps <= 0.0:
        raise ValidationError("Finite-difference step eps must be strictly positive.")
    if isinstance(order, bool) or not isinstance(order, int) or order < 2 or (order % 2) != 0:
        raise ValidationError("Finite-difference order must be a positive even integer >= 2.")
    size = integer(chunk_size, "chunk_size", 2)
    symbols = circuit.parameters
    names = _names(parameters, symbols)
    obs = _observables(observables, circuit.num_qubits, label="Finite-difference")
    columns, count = _binding_columns(bindings_batch, symbols, None, label="Finite-difference")
    result = np.zeros((count, len(obs), len(names)), dtype=np.float64)
    if count == 0 or not names:
        return result

    if order == 2:
        stencil = ((eps, 0.5 / eps), (-eps, -0.5 / eps))
    else:
        half_m = order // 2
        m_fact_sq = math.factorial(half_m) ** 2
        pts = []
        for k in range(half_m, 0, -1):
            denom = k * math.factorial(half_m - k) * math.factorial(half_m + k) * eps
            w = ((-1) ** (k + 1)) * m_fact_sq / denom
            pts.append((-k * eps, -w))
        for k in range(1, half_m + 1):
            denom = k * math.factorial(half_m - k) * math.factorial(half_m + k) * eps
            w = ((-1) ** (k + 1)) * m_fact_sq / denom
            pts.append((k * eps, w))
        stencil = tuple(pts)
    len(stencil)
    n_params = len(names)
    resolved_backend = (
        backend
        if (isinstance(backend, str) and backend in {"torch", "jax"})
        else get_backend(backend)
    )
    allowed_options = {"max_qubits", "max_memory_mb", "max_branches", "seed"}
    unknown_options = sorted(set(options) - allowed_options)
    if unknown_options:
        raise ValidationError(
            f"Unsupported execution options for finite_difference_jacobian: {unknown_options}."
        )
    max_qubits = options.get("max_qubits")
    max_memory_mb = options.get("max_memory_mb", 256)
    opt_dict = {
        "max_qubits": max_qubits,
        "max_memory_mb": max_memory_mb,
        "max_branches": options.get("max_branches", 256),
        "seed": options.get("seed"),
    }

    pure_unitary = not circuit.has_effects and not circuit.has_runtime_control
    if (
        pure_unitary
        and opt_dict["seed"] is None
        and _is_local_numpy_backend(
            resolved_backend, width=circuit.num_qubits, chunk_size=size, options=opt_dict
        )
    ):
        from ..sim.dense import _expectations_from_state, _TensorOps, statevector

        ops = _TensorOps("numpy")
        # Build flat list of (row_idx, p_idx, weight, delta) tasks and run in vectorized chunks
        tasks = [
            (r, p_idx, delta, weight)
            for r in range(count)
            for p_idx in range(n_params)
            for delta, weight in stencil
        ]
        for start in range(0, len(tasks), size):
            chunk = tasks[start : start + size]
            m = len(chunk)
            chunk_bindings = {name: np.empty(m, dtype=np.float64) for name in symbols}
            for j, (r, p_idx, delta, _) in enumerate(chunk):
                for name in symbols:
                    chunk_bindings[name][j] = columns[name][r]
                chunk_bindings[names[p_idx]][j] += delta
            states = statevector(
                circuit,
                chunk_bindings,
                backend="numpy",
                max_qubits=max_qubits,
                max_memory_mb=max_memory_mb,
            )
            vals = _expectations_from_state(states, obs, circuit.num_qubits, ops)
            for j, (r, p_idx, _, weight) in enumerate(chunk):
                result[r, :, p_idx] += weight * vals[j]
        if not np.isfinite(result).all():
            raise ValidationError("Finite-difference derivatives exceed finite real precision.")
        return result

    tasks = [
        (r, p_idx, delta, weight)
        for r in range(count)
        for p_idx in range(n_params)
        for delta, weight in stencil
    ]
    for start in range(0, len(tasks), size):
        chunk = tasks[start : start + size]
        rows = []
        for r, p_idx, delta, _ in chunk:
            row = {name: float(columns[name][r]) for name in symbols}
            row[names[p_idx]] += delta
            rows.append(row)
        vals = expectations_batch(circuit, obs, rows, backend=backend, **options)
        for j, (r, p_idx, _, weight) in enumerate(chunk):
            result[r, :, p_idx] += weight * vals[j]
    if not np.isfinite(result).all():
        raise ValidationError("Finite-difference derivatives exceed finite real precision.")
    return result


def spsa_gradient(
    circuit,
    observable,
    bindings,
    *,
    parameters=None,
    eps=1e-2,
    num_samples=1,
    seed=None,
    backend="auto",
    **options,
):
    """Estimate gradient via batched Simultaneous Perturbation Stochastic Approximation (SPSA)."""
    _require_circuit(circuit)
    eps = real(eps)
    if eps <= 0.0:
        raise ValidationError("SPSA perturbation eps must be strictly positive.")
    k_samples = integer(num_samples, "num_samples", 1)
    symbols = circuit.parameters
    names = _names(parameters, symbols)
    obs = _observables((observable,), circuit.num_qubits, label="SPSA")
    columns, count = _binding_columns((bindings,), symbols, 1, label="SPSA")
    if not names:
        return {}

    rng = np.random.default_rng(seed)
    deltas = rng.choice(np.array([-1.0, 1.0]), size=(k_samples, len(names)))
    m = 2 * k_samples

    resolved_backend = (
        backend
        if (isinstance(backend, str) and backend in {"torch", "jax"})
        else get_backend(backend)
    )
    allowed_options = {"max_qubits", "max_memory_mb", "max_branches", "seed"}
    unknown_options = sorted(set(options) - allowed_options)
    if unknown_options:
        raise ValidationError(
            f"Unsupported execution options for spsa_gradient: {unknown_options}."
        )
    max_qubits = options.get("max_qubits")
    max_memory_mb = options.get("max_memory_mb", 256)
    opt_dict = {
        "max_qubits": max_qubits,
        "max_memory_mb": max_memory_mb,
        "max_branches": options.get("max_branches", 256),
        "seed": options.get("seed"),
    }

    pure_unitary = not circuit.has_effects and not circuit.has_runtime_control
    if (
        pure_unitary
        and opt_dict["seed"] is None
        and _is_local_numpy_backend(
            resolved_backend, width=circuit.num_qubits, chunk_size=m, options=opt_dict
        )
    ):
        from ..sim.dense import _expectations_from_state, _TensorOps, statevector

        ops = _TensorOps("numpy")
        batch_bindings = {name: np.full(m, columns[name][0], dtype=np.float64) for name in symbols}
        for p_idx, name in enumerate(names):
            batch_bindings[name][:k_samples] += eps * deltas[:, p_idx]
            batch_bindings[name][k_samples:] -= eps * deltas[:, p_idx]
        states = statevector(
            circuit,
            batch_bindings,
            backend="numpy",
            max_qubits=max_qubits,
            max_memory_mb=max_memory_mb,
        )
        vals = _expectations_from_state(states, obs, circuit.num_qubits, ops)[:, 0]
    else:
        rows = []
        base_row = {name: float(columns[name][0]) for name in symbols}
        for s in range(k_samples):
            plus = dict(base_row)
            for p_idx, name in enumerate(names):
                plus[name] += eps * float(deltas[s, p_idx])
            rows.append(plus)
        for s in range(k_samples):
            minus = dict(base_row)
            for p_idx, name in enumerate(names):
                minus[name] -= eps * float(deltas[s, p_idx])
            rows.append(minus)
        vals = expectations_batch(circuit, obs, rows, backend=backend, **options)[:, 0]

    diffs = (vals[:k_samples] - vals[k_samples:]) / (2.0 * eps)
    grad = np.mean(diffs[:, None] * deltas, axis=0)
    return dict(zip(names, grad.tolist(), strict=True))
