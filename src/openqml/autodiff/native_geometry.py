"""Resident quantum geometry and geometry-first spectral steps for Torch/JAX."""

import math
from collections.abc import Mapping
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from ..compute.kernel import (
    _array_backend,
    _torch_capturing,
    compute_operation,
    get_compute_kernel,
)
from ..errors import ConvergenceError, ValidationError
from ..ir.core import integer
from ..ir.parameters import _checked, real
from ..sim.dense import _TensorOps, statevector


class NativeMetricResult(NamedTuple):
    direction: object
    converged: object
    iterations: object
    metric_products: object
    residual_norm: object
    damping: float


class SpectralStepResult(NamedTuple):
    step: object
    natural: NativeMetricResult
    alignment: object
    used_natural_direction: object


def _inputs(plan, bindings, vector, backend, sample_weights=None, sample_chunk_size=None):
    if backend not in {"torch", "jax"} or _array_backend(vector) != backend:
        raise ValidationError("Provide a native Torch/JAX vector and its explicit backend.")
    if vector.shape != (len(plan.parameters),):
        raise ValidationError("Native metric vector must match the selected parameter order.")
    ops = _TensorOps(backend, vector)
    if not isinstance(bindings, Mapping) or set(bindings) != set(plan.circuit.parameters):
        raise ValidationError("Native metric bindings must cover exactly the circuit parameters.")
    local = {}
    for name, value in bindings.items():
        if _array_backend(value) not in {"numpy", backend}:
            raise ValidationError("Native metric inputs must use one framework.")
        value = ops.array(_checked(value), real_value=True)
        if value.ndim > 1:
            raise ValidationError("Native geometry bindings require scalars or one sample axis.")
        local[name] = ops.check(value, ops.xp.isfinite(value), "Metric bindings must be finite.")
    if sample_weights is not None and _array_backend(sample_weights) not in {"numpy", backend}:
        raise ValidationError("Native metric inputs must use one framework.")
    mass = ops.array(1 if sample_weights is None else _checked(sample_weights), real_value=True)
    if mass.ndim > 1:
        raise ValidationError("Metric sample weights require one sample axis.")
    shape = ops.broadcast_shape(mass.shape, *(value.shape for value in local.values()))
    if shape and not shape[0]:
        raise ValidationError("Native geometry requires nonempty samples.")
    mass = ops.xp.broadcast_to(mass, shape)
    mass = ops.check(
        mass,
        ops.xp.isfinite(mass) & (mass >= 0),
        "Metric sample weights must be finite and nonnegative.",
    )
    # Scale before normalization so finite large weights cannot overflow a sum.
    peak = mass.max()
    mass = mass / ops.xp.where(peak > 0, peak, 1)
    total = ops.check(mass.sum(), mass.sum() > 0, "Metric sample mass must be positive.")
    mass = mass / total
    vector = ops.array(vector, real_value=True)
    vector = ops.check(vector, ops.xp.isfinite(vector), "Metric vectors must be finite.")
    if sample_chunk_size is not None:
        sample_chunk_size = integer(sample_chunk_size, "sample_chunk_size", 1)
    workspace = _working_bytes(plan, local, mass, sample_chunk_size)
    get_compute_kernel().admit(workspace, plan.max_memory_mb, itemsize=1)
    return ops, local, vector, mass


def _working_bytes(plan, local, mass, sample_chunk_size):
    workspace = getattr(plan, "_native_workspace", None)
    if workspace is None:
        workspace = 0
        for p, _ in plan._plans:
            workspace = max(
                workspace, 16 * (1 << p.circuit.num_qubits) * (16 + 8 * len(p.circuit.operations))
            )
    count = mass.shape[0] if mass.ndim else 1
    active = count if sample_chunk_size is None else min(count, sample_chunk_size)
    coordinates = sum(value.shape[0] if value.ndim else 1 for value in local.values())
    return 2 * (active * workspace + 64 * coordinates + 64 * count)


def _is_functorch_tensor(tensor):
    import torch

    ft = getattr(torch._C, "_functorch", None)
    if ft is None:
        return False
    for name in ("is_gradtrackingtensor", "is_batchedtensor", "is_functionaltensor"):
        fn = getattr(ft, name, None)
        if fn is not None and fn(tensor):
            return True
    return False


def _can_use_cpu_adjoint(plan, local, mass, backend, *, vector=None, check_vector_grad=False):
    """Return True when pure-state CPU adjoint/Gram kernels preserve exact semantics."""
    if getattr(plan, "_metric_kind", None) == "sld" or not plan.parameters:
        return False
    if not hasattr(plan, "_plans"):
        return False
    if backend == "torch":
        ref = vector if vector is not None else mass
        if ref.device.type != "cpu" or _torch_capturing(ref):
            return False
        if mass.device.type != "cpu" or getattr(mass, "requires_grad", False):
            return False
        if _is_functorch_tensor(ref) or _is_functorch_tensor(mass):
            return False
        if check_vector_grad and vector is not None and getattr(vector, "requires_grad", False):
            return False
        for value in local.values():
            if (
                value.device.type != "cpu"
                or getattr(value, "requires_grad", False)
                or _is_functorch_tensor(value)
            ):
                return False
        return True
    if backend == "jax":
        import jax

        if isinstance(mass, jax.core.Tracer):
            return False
        if check_vector_grad and vector is not None and isinstance(vector, jax.core.Tracer):
            return False
        for value in local.values():
            if isinstance(value, jax.core.Tracer):
                return False
        ref = vector if vector is not None else mass
        dev = getattr(ref, "device", None)
        if callable(dev):
            dev = dev()
        if dev is not None and getattr(dev, "platform", "cpu") != "cpu":
            return False
        return True
    return False


def _to_numpy_f64(array, backend):
    if backend == "torch":
        return np.asarray(array.detach().cpu().numpy(), dtype=np.float64)
    return np.asarray(array, dtype=np.float64)


def _bindings_to_numpy(local, mass, backend):
    local_np = {name: _to_numpy_f64(value, backend) for name, value in local.items()}
    mass_np = _to_numpy_f64(mass, backend)
    return local_np, mass_np


def _fast_cpu_matvec(plan, local_np, vector_np, mass_np, sample_chunk_size=None):
    """Exact pure-state Fubini-Study matvec using single-pass tangent + reverse adjoint."""
    from .adjoint import _reverse, _tangent_forward

    count = len(plan.parameters)
    result = np.zeros(count, dtype=np.float64)
    if count == 0:
        return result

    is_batched = mass_np.ndim == 1
    total = int(mass_np.shape[0]) if is_batched else 1
    chunk_size = (
        total if (not is_batched or sample_chunk_size is None) else min(total, sample_chunk_size)
    )

    for child_plan, indices in plan._plans:
        idx_arr = np.asarray(indices, dtype=np.intp)
        p_comp = int(idx_arr.size)
        if p_comp == 0:
            continue
        v_sub = vector_np[idx_arr]
        if not np.any(v_sub):
            continue
        circuit = child_plan.circuit
        derivatives = child_plan._derivatives
        comp_params = circuit.parameters
        varies = is_batched and any(
            local_np[p].ndim > 0 and local_np[p].shape[0] != 1 for p in comp_params
        )

        if not varies:
            comp_local = {
                p: np.asarray([float(local_np[p].reshape(-1)[0])], dtype=np.float64)
                for p in comp_params
            }
            state, tangent = _tangent_forward(circuit, comp_local, derivatives, v_sub[None, :])
            overlap = np.sum(state.conj() * tangent, axis=-1)
            projected = tangent - state * overlap[:, None]
            contrib = 0.5 * _reverse(circuit, comp_local, state, projected, derivatives, p_comp)[0]
            result[idx_arr] += contrib * (float(mass_np.sum()) if is_batched else float(mass_np))
            continue

        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            w_chunk = mass_np[start:end]
            nz = w_chunk > 0.0
            if not np.any(nz):
                continue
            if not np.all(nz):
                sel = np.nonzero(nz)[0]
                w_active = w_chunk[sel]
                b_len = int(sel.size)
                comp_local = {
                    p: (
                        np.ascontiguousarray(local_np[p][start:end][sel], dtype=np.float64)
                        if local_np[p].ndim > 0 and local_np[p].shape[0] != 1
                        else np.broadcast_to(local_np[p].reshape((1,)), (b_len,))
                    )
                    for p in comp_params
                }
            else:
                w_active = w_chunk
                b_len = end - start
                comp_local = {
                    p: (
                        np.ascontiguousarray(local_np[p][start:end], dtype=np.float64)
                        if local_np[p].ndim > 0 and local_np[p].shape[0] != 1
                        else np.broadcast_to(local_np[p].reshape((1,)), (b_len,))
                    )
                    for p in comp_params
                }
            tangents_in = np.broadcast_to(v_sub[None, :], (b_len, p_comp))
            state, tangent = _tangent_forward(circuit, comp_local, derivatives, tangents_in)
            overlap = np.sum(state.conj() * tangent, axis=-1)
            projected = (tangent - state * overlap[:, None]) * w_active[:, None]
            rev = 0.5 * _reverse(circuit, comp_local, state, projected, derivatives, p_comp)
            result[idx_arr] += rev.sum(axis=0)

    if not np.isfinite(result).all():
        raise ValidationError("Native quantum geometry exceeds finite precision.")
    return result


def _component_qgt_single(child_plan, comp_local):
    """Single-pass active-set tangent collection and zero-copy real BLAS Gram GEMM."""
    from .adjoint import (
        _DEFAULT_APPLY_MATRIX,
        _NUMPY_OPS,
        _apply_matrix,
        _apply_numpy,
        _derivative_matrix,
        _eval_expr,
        _numpy_gate_matrix,
    )

    circuit = child_plan.circuit
    derivatives = child_plan._derivatives
    p_comp = len(child_plan.parameters)
    width = circuit.num_qubits
    dim = 1 << width

    state = np.zeros((1, dim), dtype=np.complex128)
    state[0, 0] = 1.0
    state_buf = np.empty_like(state)

    tangents = np.zeros((p_comp, dim), dtype=np.complex128)
    tan_buf = np.empty_like(tangents)
    active_map = {}
    active_order = []
    n_active = 0

    for op, angles in zip(circuit.operations, derivatives, strict=True):
        name = op.name
        if name == "barrier":
            continue
        params = [_eval_expr(p, comp_local) for p in op.params]
        matrix = _numpy_gate_matrix(name, params, op.matrix)
        use_fast = (_apply_matrix is _DEFAULT_APPLY_MATRIX) and len(op.qubits) <= 2

        if n_active > 0:
            if use_fast:
                evolved = _apply_numpy(
                    tangents[:n_active], matrix, op.qubits, width, out=tan_buf[:n_active]
                )
                if evolved.base is tan_buf:
                    tangents, tan_buf = tan_buf, tangents
                else:
                    tangents[:n_active] = evolved
            else:
                tangents[:n_active] = _apply_matrix(
                    tangents[:n_active], matrix, op.qubits, width, _NUMPY_OPS
                )

        if angles:
            for angle_idx, coefficients in angles:
                dmat = _derivative_matrix(name, params, angle_idx, matrix)
                if use_fast:
                    base_contrib = _apply_numpy(state, dmat, op.qubits, width)[0]
                else:
                    base_contrib = _apply_matrix(state, dmat, op.qubits, width, _NUMPY_OPS)[0]
                for p_local_idx, expr in coefficients:
                    val = _eval_expr(expr, comp_local)
                    coeff = float(val[0]) if np.ndim(val) else float(val)
                    if coeff == 0.0:
                        continue
                    row = active_map.get(p_local_idx)
                    if row is None:
                        row = n_active
                        active_map[p_local_idx] = row
                        active_order.append(p_local_idx)
                        n_active += 1
                        tangents[row] = coeff * base_contrib
                    else:
                        tangents[row] += coeff * base_contrib

        if use_fast:
            next_state = _apply_numpy(state, matrix, op.qubits, width, out=state_buf)
            if next_state is state_buf:
                state, state_buf = state_buf, state
            else:
                state = next_state
        else:
            state = _apply_matrix(state, matrix, op.qubits, width, _NUMPY_OPS)

    if n_active == 0:
        return None, None

    J = np.ascontiguousarray(tangents[:n_active])
    psi = state[0]
    # Real BLAS GEMM on the contiguous complex128 view computes Re(<d_i psi | d_j psi>).
    J_rv = J.view(np.float64)
    gram = J_rv @ J_rv.T
    ov = J @ psi.conj()
    gram -= np.outer(ov.real, ov.real) + np.outer(ov.imag, ov.imag)
    return gram, active_order


def _can_assemble_dense_qgt(plan, *, iterations, reducer=False, samples=1):
    """Compare admitted dense Gram/factorization work with repeated adjoint sweeps."""
    count = len(plan.parameters)
    if count == 0:
        return False
    budget_bytes = get_compute_kernel()._prepare_budget(plan.max_memory_mb).max_bytes
    # Metric, symmetrized system, factor, native transfer and a temporary.
    metric_bytes = 5 * count * count * 8
    if metric_bytes >= budget_bytes:
        return False
    tangent_peak = 0
    gram_work = 0
    sweep_work = 0
    for child_plan, indices in plan._plans:
        active = len(indices)
        if not active:
            continue
        circuit = child_plan.circuit
        dim = 1 << circuit.num_qubits
        # Include state/tangent ping-pong, packed operands and the local Gram.
        tangent_peak = max(tangent_peak, (3 * active + 4) * dim * 16 + 3 * active * active * 8)
        gate_work = dim * sum(
            1 << len(op.qubits) for op in circuit.operations if op.name != "barrier"
        )
        gate_work = max(dim, gate_work)
        sweep_work += gate_work
        gram_work += (active + 1) * gate_work + 2 * active * active * dim
    if metric_bytes + tangent_peak > budget_bytes:
        return False
    # One forward tangent and reverse pass per matrix-free iteration.
    # CG needs no more than the parameter-space dimension in exact arithmetic;
    # the caller's iteration budget can be tighter.
    steps = min(count, iterations)
    iterative_work = samples * (3 * steps * sweep_work) + steps * count
    solve_work = steps * count * count if reducer else count**3 // 3
    dense_work = samples * gram_work + solve_work
    return count == 1 or dense_work <= iterative_work


def _collect_qgt_cpu(plan, local_np, mass_np):
    """Assemble the weighted pure-state Fubini-Study metric via single-pass Gram GEMMs."""
    count = len(plan.parameters)
    metric = np.zeros((count, count), dtype=np.float64)
    is_batched = mass_np.ndim == 1
    total = int(mass_np.shape[0]) if is_batched else 1

    for child_plan, indices in plan._plans:
        if not indices:
            continue
        comp_params = child_plan.circuit.parameters
        varies = is_batched and any(
            local_np[p].ndim > 0 and local_np[p].shape[0] != 1 for p in comp_params
        )

        if not varies:
            comp_local = {
                p: np.asarray([float(local_np[p].reshape(-1)[0])], dtype=np.float64)
                for p in comp_params
            }
            gram, active_order = _component_qgt_single(child_plan, comp_local)
            if gram is not None:
                weight = float(mass_np.sum()) if is_batched else float(mass_np)
                g_idx = np.asarray([indices[p_l] for p_l in active_order], dtype=np.intp)
                metric[np.ix_(g_idx, g_idx)] += weight * gram
            continue

        for s in range(total):
            w = float(mass_np[s])
            if w == 0.0:
                continue
            comp_local = {
                p: np.asarray(
                    [
                        float(local_np[p][s])
                        if local_np[p].ndim > 0 and local_np[p].shape[0] != 1
                        else float(local_np[p].reshape(-1)[0])
                    ],
                    dtype=np.float64,
                )
                for p in comp_params
            }
            gram, active_order = _component_qgt_single(child_plan, comp_local)
            if gram is not None:
                g_idx = np.asarray([indices[p_l] for p_l in active_order], dtype=np.intp)
                metric[np.ix_(g_idx, g_idx)] += w * gram

    if not np.isfinite(metric).all():
        raise ValidationError("Native quantum geometry exceeds finite precision.")
    metric = 0.5 * (metric + metric.T)
    return metric


def _cholesky_solve_np(system, rhs):
    """Solve SPD (s*G + lambda*I) d = g via Cholesky with LU fallback."""
    from scipy.linalg import cho_factor, cho_solve

    try:
        factor = cho_factor(system, lower=True, check_finite=False)
        return cho_solve(factor, rhs, check_finite=False)
    except np.linalg.LinAlgError:
        return np.linalg.solve(system, rhs)


def _solve_dense_qgt_direct(
    metric_np,
    gradient,
    ops,
    backend,
    *,
    metric_scale=1.0,
    damping=1e-3,
    tolerance=1e-6,
    max_iterations=256,
    require_convergence=True,
    preconditioner_rank=0,
):
    """Direct SPD Cholesky solve for (metric_scale * G + damping * I) d = g."""
    damping, tolerance = real(damping), real(tolerance)
    if damping <= 0 or tolerance <= 0:
        raise ValidationError("Use positive damping and tolerance.")
    integer(max_iterations, "max_iterations", 1)
    if type(require_convergence) is not bool:
        raise ValidationError("require_convergence must be a boolean.")
    rank = integer(preconditioner_rank, "preconditioner_rank")

    n = metric_np.shape[0]
    system_np = metric_scale * metric_np
    system_np.flat[:: n + 1] += damping
    system_np = 0.5 * (system_np + system_np.T)

    xp = ops.xp
    dtype = gradient.dtype
    eps = 2.0 ** (-52 if "64" in str(dtype) else -23)
    single_precision = eps > 1e-8

    if backend == "torch" and getattr(gradient, "requires_grad", False):
        import torch

        g_norm = torch.linalg.vector_norm(gradient)
        is_zero = g_norm == 0
        system_t = torch.as_tensor(system_np, dtype=dtype, device=gradient.device)
        try:
            chol = torch.linalg.cholesky(system_t)
            direction = torch.cholesky_solve(gradient.unsqueeze(-1), chol).squeeze(-1)
        except RuntimeError:
            direction = torch.linalg.solve(system_t, gradient)
        direction = torch.where(is_zero, torch.zeros_like(gradient), direction)
        residual = gradient - (system_t @ direction)
        res_norm = torch.linalg.vector_norm(residual)
        scale = torch.where((g_norm > 0) & torch.isfinite(g_norm), g_norm, torch.ones_like(g_norm))
        rel_norm = res_norm / scale
        threshold = max(tolerance, 32 * eps) * (g_norm / scale)
        if single_precision:
            op_bound = torch.linalg.matrix_norm(system_t, ord=2)
            d_norm = torch.linalg.vector_norm(direction) / scale
            roundoff = (
                4
                * eps
                * (g_norm / scale + torch.maximum(op_bound, torch.ones_like(op_bound)) * d_norm)
            )
            threshold = torch.maximum(
                threshold, torch.minimum(roundoff, math.sqrt(eps) * (g_norm / scale))
            )
        converged = torch.isfinite(res_norm) & torch.isfinite(threshold) & (rel_norm <= threshold)
        if require_convergence:
            direction = ops.check(
                direction,
                converged,
                "Natural-gradient solve failed its true damped-system residual tolerance.",
                error=ConvergenceError,
            )
        iters = torch.where(
            is_zero,
            torch.tensor(0, dtype=torch.int64, device=gradient.device),
            torch.tensor(1, dtype=torch.int64, device=gradient.device),
        )
        products = int(iters.item()) + 1 + rank
        return NativeMetricResult(direction, converged, iters, products, res_norm, damping)

    if backend == "jax":
        import jax

        if isinstance(gradient, jax.core.Tracer):
            jnp = xp
            g_norm = jnp.linalg.norm(gradient)
            is_zero = g_norm == 0
            system_j = jnp.asarray(system_np, dtype=dtype)
            chol, lower = jax.scipy.linalg.cho_factor(system_j, lower=True)
            direction = jax.scipy.linalg.cho_solve((chol, lower), gradient)
            direction = jnp.where(is_zero, jnp.zeros_like(gradient), direction)
            residual = gradient - (system_j @ direction)
            res_norm = jnp.linalg.norm(residual)
            scale = jnp.where((g_norm > 0) & jnp.isfinite(g_norm), g_norm, jnp.ones_like(g_norm))
            rel_norm = res_norm / scale
            threshold = max(tolerance, 32 * eps) * (g_norm / scale)
            if single_precision:
                op_bound = jnp.asarray(
                    max(float(np.linalg.norm(system_np, ord=2)), 1.0), dtype=dtype
                )
                d_norm = jnp.linalg.norm(direction) / scale
                roundoff = 4 * eps * (g_norm / scale + op_bound * d_norm)
                threshold = jnp.maximum(
                    threshold, jnp.minimum(roundoff, math.sqrt(eps) * (g_norm / scale))
                )
            converged = jnp.isfinite(res_norm) & jnp.isfinite(threshold) & (rel_norm <= threshold)
            if require_convergence:
                direction = ops.check(
                    direction,
                    converged,
                    "Natural-gradient solve failed its true damped-system residual tolerance.",
                    error=ConvergenceError,
                )
            iters = jnp.where(
                is_zero, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
            )
            products = iters + 1 + rank
            return NativeMetricResult(direction, converged, iters, products, res_norm, damping)

    g_np = _to_numpy_f64(gradient, backend)
    g_norm = float(np.linalg.norm(g_np))
    if g_norm == 0.0:
        direction = gradient * 0
        res_norm = ops.array(0.0, real_value=True)
        converged = (
            xp.tensor(True, dtype=xp.bool, device=gradient.device)
            if backend == "torch"
            else xp.asarray(True, dtype=xp.bool_)
        )
        iters = (
            ops.array(0, real_value=True).to(dtype=xp.int64)
            if backend == "torch"
            else xp.asarray(0, dtype=xp.int32)
        )
        return NativeMetricResult(direction, converged, iters, 1 + rank, res_norm, damping)

    direction_np = _cholesky_solve_np(system_np, g_np)
    # Verify residual in native output precision to faithfully certify the returned direction.
    direction = ops.array(direction_np, real_value=True)
    dir_cast_np = _to_numpy_f64(direction, backend)
    res_np = g_np - system_np @ dir_cast_np
    res_norm_val = float(np.linalg.norm(res_np))
    rel_norm_val = res_norm_val / g_norm
    threshold_val = max(tolerance, 32 * eps)
    if single_precision:
        op_bound = max(float(np.linalg.norm(system_np, ord=2)), 1.0)
        d_rel = float(np.linalg.norm(dir_cast_np)) / g_norm
        roundoff = 4.0 * eps * (1.0 + op_bound * d_rel)
        threshold_val = max(threshold_val, min(roundoff, math.sqrt(eps)))
    conv_bool = (
        math.isfinite(res_norm_val)
        and math.isfinite(threshold_val)
        and (rel_norm_val <= threshold_val)
    )
    if require_convergence and not conv_bool:
        raise ConvergenceError(
            "Natural-gradient solve failed its true damped-system residual tolerance."
        )
    res_norm = ops.array(res_norm_val, real_value=True)
    converged = (
        xp.tensor(bool(conv_bool), dtype=xp.bool, device=gradient.device)
        if backend == "torch"
        else xp.asarray(bool(conv_bool), dtype=xp.bool_)
    )
    iters = (
        ops.array(1, real_value=True).to(dtype=xp.int64)
        if backend == "torch"
        else xp.asarray(1, dtype=xp.int32)
    )
    products = 2 + rank
    return NativeMetricResult(direction, converged, iters, products, res_norm, damping)


@compute_operation
def native_matvec(
    plan, bindings, vector, *, backend="torch", sample_weights=None, sample_chunk_size=None
):
    """Apply the selected geometry with native JVP/VJP, without a parameter matrix.

    Realifying the state gives the same convention in both frameworks. Remove
    its radial and global-phase tangent before the reverse pullback. Independent
    state factors add their metrics, including reused global parameters.
    """
    ops, local, vector, mass = _inputs(
        plan, bindings, vector, backend, sample_weights, sample_chunk_size
    )
    if _can_use_cpu_adjoint(plan, local, mass, backend, vector=vector, check_vector_grad=True):
        local_np, mass_np = _bindings_to_numpy(local, mass, backend)
        vector_np = _to_numpy_f64(vector, backend)
        result_np = _fast_cpu_matvec(plan, local_np, vector_np, mass_np, sample_chunk_size)
        return ops.array(result_np, real_value=True)
    return _apply_metric(plan, local, vector, mass, ops, backend, sample_chunk_size)


def _apply_metric(plan, local, vector, mass, ops, backend, sample_chunk_size=None):
    if sample_chunk_size is None or not mass.ndim or mass.shape[0] <= sample_chunk_size:
        return _metric_product(plan, local, vector, mass, ops, backend)
    size, total = sample_chunk_size, mass.shape[0]
    if backend == "jax":
        import jax

        padding = (-total) % size
        weights = ops.xp.pad(mass, (0, padding))
        columns = {
            name: ops.xp.pad(value, (0, padding), mode="edge")
            if value.ndim and value.shape[0] != 1
            else value
            for name, value in local.items()
        }

        def step(result, start):
            selected = {
                name: jax.lax.dynamic_slice_in_dim(value, start, size)
                if value.ndim and value.shape[0] != 1
                else value
                for name, value in columns.items()
            }
            weight = jax.lax.dynamic_slice_in_dim(weights, start, size)
            return result + _metric_product(plan, selected, vector, weight, ops, backend), None

        value, _ = jax.lax.scan(
            jax.checkpoint(step), vector * 0, ops.xp.arange(0, total + padding, size)
        )
        return ops.check(
            value, ops.xp.isfinite(value), "Native quantum geometry exceeds finite precision."
        )
    result = vector * 0
    for start in range(0, total, size):
        selected = {
            name: value[start : start + size] if value.ndim and value.shape[0] != 1 else value
            for name, value in local.items()
        }
        result = result + _metric_product(
            plan, selected, vector, mass[start : start + size], ops, backend
        )
    return ops.check(
        result, ops.xp.isfinite(result), "Native quantum geometry exceeds finite precision."
    )


def _project_realified(psi, phase, velocity, dot):
    projected = velocity - psi * dot(psi, velocity)
    projected = projected - phase * dot(phase, projected)
    projected = projected - psi * dot(psi, projected)
    projected = projected - phase * dot(phase, projected)
    return projected


def _prepare_native_operator(plan, local, ref_vector, mass, ops, backend):
    """Pre-build reusable primal/pullback closures across CG iterations."""
    xp = ops.xp
    if backend == "jax":
        import jax

    def cat(values):
        return xp.cat(values, dim=-1) if backend == "torch" else xp.concatenate(values, axis=-1)

    def stack(values):
        return xp.stack(values, dim=-1) if backend == "torch" else xp.stack(values, axis=-1)

    def dot(a, b):
        value = a * b
        return (
            value.sum(dim=-1, keepdim=True)
            if backend == "torch"
            else value.sum(axis=-1, keepdims=True)
        )

    components = []
    for child_plan, indices in plan._plans:
        names = tuple(plan.parameters[i] for i in indices)
        per_sample = any(local[name].ndim for name in names)
        coordinates = stack(
            tuple(
                xp.broadcast_to(local[name], mass.shape) if per_sample else local[name]
                for name in names
            )
        )

        def state(values, names=names, child_circuit=child_plan.circuit):
            selected = {name: values[..., j] for j, name in enumerate(names)}
            parameters = {
                name: selected.get(name, local[name]) for name in child_circuit.parameters
            }
            psi = statevector(
                child_circuit,
                parameters,
                backend=backend,
                like=ref_vector,
                max_memory_mb=plan.max_memory_mb,
            )
            psi = xp.broadcast_to(psi, mass.shape + (psi.shape[-1],))
            return cat((psi.real, psi.imag))

        if backend == "jax":
            psi, lin = jax.linearize(state, coordinates)
            pullback = jax.linear_transpose(lin, coordinates)
            half = psi.shape[-1] // 2
            phase = cat((-psi[..., half:], psi[..., :half]))
            components.append((indices, coordinates.shape, psi, phase, lin, pullback))
        else:
            psi, pullback = xp.func.vjp(state, coordinates)
            half = psi.shape[-1] // 2
            phase = cat((-psi[..., half:], psi[..., :half]))
            components.append((indices, coordinates, state, psi, phase, pullback))

    def apply_operator(vector):
        result = [vector[i] * 0 for i in range(len(plan.parameters))]
        if backend == "jax":
            for indices, coord_shape, psi, phase, lin, pullback in components:
                tangent = xp.broadcast_to(stack(tuple(vector[i] for i in indices)), coord_shape)
                velocity = lin(tangent)
                projected = _project_realified(psi, phase, velocity, dot)
                product = pullback(projected * mass[..., None])[0]
                if product.ndim > 1:
                    product = product.sum(axis=0)
                for j, index in enumerate(indices):
                    result[index] = result[index] + product[j]
        else:
            jvp = xp.func.jvp
            for indices, coordinates, state_fn, psi, phase, pullback in components:
                tangent = xp.broadcast_to(
                    stack(tuple(vector[i] for i in indices)), coordinates.shape
                )
                _, velocity = jvp(state_fn, (coordinates,), (tangent,))
                projected = _project_realified(psi, phase, velocity, dot)
                product = pullback(projected * mass[..., None])[0]
                if product.ndim > 1:
                    product = product.sum(dim=0)
                for j, index in enumerate(indices):
                    result[index] = result[index] + product[j]
        value = xp.stack(tuple(result))
        return ops.check(
            value, xp.isfinite(value), "Native quantum geometry exceeds finite precision."
        )

    return apply_operator


def _metric_product(plan, local, vector, mass, ops, backend):
    if not plan.parameters:
        return vector * 0
    if plan._metric_kind == "sld":
        from .fisher import density_product

        return density_product(plan, local, vector, mass, ops, backend)
    xp = ops.xp
    if backend == "torch":
        jvp, vjp = xp.func.jvp, xp.func.vjp
    else:
        import jax

    def cat(values):
        return xp.cat(values, dim=-1) if backend == "torch" else xp.concatenate(values, axis=-1)

    def stack(values):
        return xp.stack(values, dim=-1) if backend == "torch" else xp.stack(values, axis=-1)

    def dot(a, b):
        value = a * b
        return (
            value.sum(dim=-1, keepdim=True)
            if backend == "torch"
            else value.sum(axis=-1, keepdims=True)
        )

    result = [vector[i] * 0 for i in range(len(plan.parameters))]
    for child_plan, indices in plan._plans:
        names = tuple(plan.parameters[i] for i in indices)
        per_sample = any(local[name].ndim for name in names)
        coordinates = stack(
            tuple(
                ops.xp.broadcast_to(local[name], mass.shape) if per_sample else local[name]
                for name in names
            )
        )
        tangent = xp.broadcast_to(stack(tuple(vector[i] for i in indices)), coordinates.shape)

        def state(values, names=names, child_circuit=child_plan.circuit):
            selected = {name: values[..., j] for j, name in enumerate(names)}
            parameters = {
                name: selected.get(name, local[name]) for name in child_circuit.parameters
            }
            psi = statevector(
                child_circuit,
                parameters,
                backend=backend,
                like=vector,
                max_memory_mb=plan.max_memory_mb,
            )
            psi = xp.broadcast_to(psi, mass.shape + (psi.shape[-1],))
            return cat((psi.real, psi.imag))

        if backend == "jax":
            psi, lin = jax.linearize(state, coordinates)
            velocity = lin(tangent)
            pullback = jax.linear_transpose(lin, coordinates)
        else:
            psi, velocity = jvp(state, (coordinates,), (tangent,))
            _, pullback = vjp(state, coordinates)
        half = psi.shape[-1] // 2
        phase = cat((-psi[..., half:], psi[..., :half]))
        projected = _project_realified(psi, phase, velocity, dot)
        product = pullback(projected * mass[..., None])[0]
        if product.ndim > 1:
            product = product.sum(dim=0) if backend == "torch" else product.sum(axis=0)
        for j, index in enumerate(indices):
            result[index] = result[index] + product[j]
    value = xp.stack(tuple(result))
    return ops.check(value, xp.isfinite(value), "Native quantum geometry exceeds finite precision.")


@compute_operation
def native_natural_gradient(
    plan,
    bindings,
    gradient,
    *,
    backend="torch",
    sample_weights=None,
    sample_chunk_size=None,
    **options,
):
    """Solve (metric+damping*I)d=g on the selected native device."""
    ops, local, gradient, mass = _inputs(
        plan, bindings, gradient, backend, sample_weights, sample_chunk_size
    )
    return _natural_solve(
        plan, local, gradient, mass, ops, backend, sample_chunk_size=sample_chunk_size, **options
    )


def _natural_solve(
    plan,
    local,
    gradient,
    mass,
    ops,
    backend,
    *,
    metric_scale=1,
    metric_reducer=None,
    sample_chunk_size=None,
    **options,
):
    from ..qml._native_training import solve_metric

    if not plan.parameters:
        raise ValidationError("A natural-gradient solve needs selected parameters.")
    if isinstance(metric_scale, (bool, np.bool_)) or not isinstance(
        metric_scale, (int, float, np.integer, np.floating)
    ):
        raise ValidationError("metric_scale must be a finite positive real number.")
    metric_scale = float(metric_scale)
    if not math.isfinite(metric_scale) or metric_scale <= 0:
        raise ValidationError("metric_scale must be a finite positive real number.")
    if metric_reducer is not None and not callable(metric_reducer):
        raise ValidationError("metric_reducer must be callable or None.")

    if _can_use_cpu_adjoint(plan, local, mass, backend, vector=gradient, check_vector_grad=False):
        local_np, mass_np = _bindings_to_numpy(local, mass, backend)
        iterations = integer(options.get("max_iterations", 256), "max_iterations", 1)
        samples = int(mass_np.size)
        if _can_assemble_dense_qgt(
            plan, iterations=iterations, reducer=metric_reducer is not None, samples=samples
        ):
            metric_np = _collect_qgt_cpu(plan, local_np, mass_np)
            if metric_reducer is None:
                return _solve_dense_qgt_direct(
                    metric_np,
                    gradient,
                    ops,
                    backend,
                    metric_scale=metric_scale,
                    **options,
                )
            metric_native = ops.array(metric_scale * metric_np, real_value=True)

            def product(value):
                result = metric_native @ value["coordinates"]
                result = metric_reducer(result)
                if (
                    _array_backend(result) != backend
                    or result.shape != gradient.shape
                    or result.dtype != gradient.dtype
                ):
                    raise ValidationError(
                        "Metric reducers must preserve the native vector shape and dtype."
                    )
                return {"coordinates": result}

            result = solve_metric(
                product,
                {"coordinates": gradient},
                ops,
                max_memory_mb=plan.max_memory_mb,
                reserved_bytes=_working_bytes(plan, local, mass, sample_chunk_size),
                **options,
            )
            return NativeMetricResult(result.direction["coordinates"], *result[1:])

        # Matrix-free CG backed by single-pass CPU adjoint matvecs.
        _grad_is_eager = not getattr(gradient, "requires_grad", False)
        if _grad_is_eager and backend == "jax":
            import jax

            _grad_is_eager = not isinstance(gradient, jax.core.Tracer)
        if _grad_is_eager:

            def product(value):
                v_np = _to_numpy_f64(value["coordinates"], backend)
                mv_np = metric_scale * _fast_cpu_matvec(
                    plan, local_np, v_np, mass_np, sample_chunk_size
                )
                result = ops.array(mv_np, real_value=True)
                if metric_reducer is not None:
                    result = metric_reducer(result)
                if (
                    _array_backend(result) != backend
                    or result.shape != gradient.shape
                    or result.dtype != gradient.dtype
                ):
                    raise ValidationError(
                        "Metric reducers must preserve the native vector shape and dtype."
                    )
                return {"coordinates": result}

            result = solve_metric(
                product,
                {"coordinates": gradient},
                ops,
                max_memory_mb=plan.max_memory_mb,
                reserved_bytes=_working_bytes(plan, local, mass, sample_chunk_size),
                **options,
            )
            return NativeMetricResult(result.direction["coordinates"], *result[1:])

    use_prepared = getattr(plan, "_metric_kind", None) != "sld" and (
        sample_chunk_size is None or not mass.ndim or mass.shape[0] <= sample_chunk_size
    )
    if use_prepared:
        apply_op = _prepare_native_operator(plan, local, gradient, mass, ops, backend)

        def product(value):
            result = metric_scale * apply_op(value["coordinates"])
            if metric_reducer is not None:
                result = metric_reducer(result)
            if (
                _array_backend(result) != backend
                or result.shape != gradient.shape
                or result.dtype != gradient.dtype
            ):
                raise ValidationError(
                    "Metric reducers must preserve the native vector shape and dtype."
                )
            return {"coordinates": result}
    else:

        def product(value):
            result = metric_scale * _apply_metric(
                plan, local, value["coordinates"], mass, ops, backend, sample_chunk_size
            )
            if metric_reducer is not None:
                result = metric_reducer(result)
            if (
                _array_backend(result) != backend
                or result.shape != gradient.shape
                or result.dtype != gradient.dtype
            ):
                raise ValidationError(
                    "Metric reducers must preserve the native vector shape and dtype."
                )
            return {"coordinates": result}

    result = solve_metric(
        product,
        {"coordinates": gradient},
        ops,
        max_memory_mb=plan.max_memory_mb,
        reserved_bytes=_working_bytes(plan, local, mass, sample_chunk_size),
        **options,
    )
    return NativeMetricResult(result.direction["coordinates"], *result[1:])


def _spectral_shapes(block_shapes, size):
    try:
        shapes = tuple(
            tuple(integer(n, "spectral block dimension", 1) for n in shape)
            for shape in block_shapes
        )
    except TypeError as exc:
        raise ValidationError("Spectral blocks require an iterable of matrix shapes.") from exc
    if any(len(s) != 2 for s in shapes) or sum(a * b for a, b in shapes) != size:
        raise ValidationError(
            "Spectral matrix blocks must partition the selected parameter vector."
        )
    return shapes


@compute_operation
def spectral_step(
    plan,
    bindings,
    gradient,
    *,
    block_shapes,
    mixing=0.1,
    learning_rate=0.01,
    max_step_norm=0.1,
    backend="torch",
    sample_weights=None,
    sample_chunk_size=None,
    **options,
):
    """Mix active polar factors AFTER natural preconditioning, then bound the step.

    Geometry-first polar mixing follows arXiv:2611.10105. This stateless step
    uses exact SVD and an observed descent-alignment safeguard. It does not
    implement the paper's momentum or distance-from-initialization schedule.
    The nested natural result certifies the unmodified CG solve only.
    """
    mixing, rate, radius = real(mixing), real(learning_rate), real(max_step_norm)
    if not 0 <= mixing <= 1 or rate <= 0 or radius <= 0:
        raise ValidationError("Use mixing in [0,1] and positive learning rate/step bound.")
    shapes = _spectral_shapes(block_shapes, len(plan.parameters))
    ops, local, gradient, mass = _inputs(
        plan, bindings, gradient, backend, sample_weights, sample_chunk_size
    )
    get_compute_kernel().admit(
        32 * len(plan.parameters) + 8 * sum(min(s) ** 2 for s in shapes), plan.max_memory_mb
    )
    natural = _natural_solve(
        plan, local, gradient, mass, ops, backend, sample_chunk_size=sample_chunk_size, **options
    )
    xp = ops.xp
    direction = _polar_mix(natural.direction, shapes, mixing, ops, backend)
    alignment = (gradient * direction).sum()
    fallback = ~(xp.isfinite(alignment) & (alignment > 0))
    direction = xp.where(fallback, natural.direction, direction)
    norm = ops.norm(direction)
    length = xp.minimum(rate * ops.norm(natural.direction), ops.array(radius, real_value=True))
    step = (direction / xp.where(norm > 0, norm, 1)) * length
    step = ops.check(step, xp.isfinite(step), "Spectral natural step must be finite.")
    return SpectralStepResult(step, natural, (gradient * step).sum(), fallback | (mixing == 0))


@lru_cache(maxsize=1)
def _get_torch_partial_polar_fn():
    import torch

    class _PartialPolarFactor(torch.autograd.Function):
        """Partial polar factor P = U I_active V^H with Sylvester/Lyapunov backward.

        Supports both single matrices (a, b) and batched blocks (..., a, b).
        The polar-factor derivative depends only on (sigma_i + sigma_j) > 0, never
        (sigma_i - sigma_j), so repeated singular values differentiate cleanly without
        NaNs, and zero/inactive singular subspaces return zero gradient.
        """

        @staticmethod
        def forward(ctx, matrix):
            a, b = matrix.shape[-2], matrix.shape[-1]
            is_zero = torch.linalg.vector_norm(matrix, dim=(-2, -1)) == 0
            is_zero_mat = is_zero.unsqueeze(-1).unsqueeze(-1)
            is_zero_vec = is_zero.unsqueeze(-1)
            eye = torch.eye(a, b, dtype=matrix.dtype, device=matrix.device)
            safe_matrix = torch.where(is_zero_mat, eye, matrix)
            u, singular, vh = torch.linalg.svd(safe_matrix, full_matrices=False)
            eps = (
                2.220446049250313e-16
                if matrix.dtype in (torch.float64, torch.complex128)
                else 1.1920928955078125e-7
            )
            s_max = singular.amax(dim=-1, keepdim=True)
            active = (singular > eps * max(a, b) * s_max) & (~is_zero_vec)
            polar = torch.where(
                is_zero_mat,
                torch.zeros_like(matrix),
                (u * active.to(u.dtype).unsqueeze(-2)) @ vh,
            )
            rank = active.sum(dim=-1).to(dtype=matrix.dtype)
            ctx.save_for_backward(u, singular, vh, active)
            ctx.mark_non_differentiable(rank)
            return polar, rank

        @staticmethod
        def backward(ctx, grad_polar, _grad_rank):
            u, singular, vh, active = ctx.saved_tensors
            mask = active.to(grad_polar.dtype)
            u_a = u * mask.unsqueeze(-2)
            vh_a = mask.unsqueeze(-1) * vh
            gp_va = grad_polar @ vh_a.mH
            m_mat = u_a.mH @ gp_va
            active_pair = active.unsqueeze(-1) & active.unsqueeze(-2)
            s_sum = singular.unsqueeze(-1) + singular.unsqueeze(-2)
            safe_sum = torch.where(active_pair, s_sum, torch.ones_like(s_sum))
            w_mat = torch.where(active_pair, (m_mat - m_mat.mH) / safe_sum, torch.zeros_like(m_mat))
            safe_s = torch.where(active, singular, torch.ones_like(singular))
            s_inv = torch.where(active, 1.0 / safe_s, torch.zeros_like(singular))
            term1 = u_a @ w_mat @ vh_a
            term2 = ((gp_va - u_a @ m_mat) * s_inv.unsqueeze(-2)) @ vh_a
            term3 = u_a @ (s_inv.unsqueeze(-1) * (u_a.mH @ grad_polar - m_mat @ vh_a))
            return term1 + term2 + term3

    return _PartialPolarFactor


@lru_cache(maxsize=1)
def _get_jax_partial_polar_fn():
    import jax
    import jax.numpy as jnp

    def _compute(matrix):
        a, b = matrix.shape[-2], matrix.shape[-1]
        is_zero = jnp.linalg.norm(matrix, axis=(-2, -1)) == 0
        is_zero_mat = is_zero[..., None, None]
        is_zero_vec = is_zero[..., None]
        eye = jnp.eye(a, b, dtype=matrix.dtype)
        safe_matrix = jnp.where(is_zero_mat, eye, matrix)
        u, singular, vh = jnp.linalg.svd(safe_matrix, full_matrices=False)
        eps = 2.220446049250313e-16 if "64" in str(matrix.dtype) else 1.1920928955078125e-7
        s_max = jnp.max(singular, axis=-1, keepdims=True)
        active = (singular > eps * max(a, b) * s_max) & (~is_zero_vec)
        polar = jnp.where(
            is_zero_mat,
            jnp.zeros_like(matrix),
            (u * active.astype(u.dtype)[..., None, :]) @ vh,
        )
        rank = active.sum(axis=-1).astype(matrix.dtype)
        return polar, rank, u, singular, vh, active

    @jax.custom_jvp
    def _jax_partial_polar_fn(matrix):
        polar, rank, _, _, _, _ = _compute(matrix)
        return polar, rank

    @_jax_partial_polar_fn.defjvp
    def _polar_jvp(primals, tangents):
        (matrix,) = primals
        (tangent,) = tangents
        polar, rank, u, singular, vh, active = _compute(matrix)
        mask = active.astype(tangent.dtype)
        u_a = u * mask[..., None, :]
        vh_a = mask[..., :, None] * vh
        u_ah = jnp.swapaxes(jnp.conj(u_a), -2, -1)
        vh_ah = jnp.swapaxes(jnp.conj(vh_a), -2, -1)
        left_projected = u_ah @ tangent
        right_projected = tangent @ vh_ah
        core = left_projected @ vh_ah
        core_h = jnp.swapaxes(jnp.conj(core), -2, -1)
        active_pair = active[..., :, None] & active[..., None, :]
        s_sum = singular[..., :, None] + singular[..., None, :]
        safe_sum = jnp.where(active_pair, s_sum, jnp.ones_like(s_sum))
        skew = jnp.where(active_pair, (core - core_h) / safe_sum, 0)
        safe_s = jnp.where(active, singular, jnp.ones_like(singular))
        s_inv = jnp.where(active, 1.0 / safe_s, jnp.zeros_like(singular))
        polar_tangent = (
            u_a @ skew @ vh_a
            + ((right_projected - u_a @ core) * s_inv[..., None, :]) @ vh_a
            + u_a @ (s_inv[..., :, None] * (left_projected - core @ vh_a))
        )
        return (polar, rank), (polar_tangent, jnp.zeros_like(rank))

    return _jax_partial_polar_fn


def _polar_mix(vector, shapes, mixing, ops, backend):
    if not mixing:
        return vector
    xp, parts, start = ops.xp, [], 0
    idx = 0
    total_blocks = len(shapes)
    while idx < total_blocks:
        a, b = shapes[idx]
        run = 1
        while idx + run < total_blocks and shapes[idx + run] == (a, b):
            run += 1
        span = run * a * b
        if run == 1:
            matrix = vector[start : start + span].reshape((a, b))
            norm = ops.norm(matrix.reshape(-1))
            if backend == "torch":
                polar, rank = _get_torch_partial_polar_fn().apply(matrix)
            else:
                polar, rank = _get_jax_partial_polar_fn()(matrix)
            scaled = polar * norm / xp.sqrt(xp.where(rank > 0, rank, 1))
            parts.append(((1 - mixing) * matrix + mixing * scaled).reshape(-1))
        else:
            matrices = vector[start : start + span].reshape((run, a, b))
            norms = (
                xp.linalg.vector_norm(matrices, dim=(-2, -1))
                if backend == "torch"
                else xp.linalg.norm(matrices, axis=(-2, -1))
            )
            if backend == "torch":
                polar, rank = _get_torch_partial_polar_fn().apply(matrices)
            else:
                polar, rank = _get_jax_partial_polar_fn()(matrices)
            scale = norms / xp.sqrt(xp.where(rank > 0, rank, 1))
            scaled = polar * scale[..., None, None]
            parts.append(((1 - mixing) * matrices + mixing * scaled).reshape(-1))
        start += span
        idx += run
    return _cat_parts(parts, backend, xp)


def _cat_parts(parts, backend, xp):
    return xp.cat(tuple(parts)) if backend == "torch" else xp.concatenate(tuple(parts))
