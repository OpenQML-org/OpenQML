"""Lazy dispatch and differentiation for OpenQML device kernels."""

import os
from functools import lru_cache
from importlib import metadata, util

from packaging.version import Version

from ..compute.kernel import _torch_capturing


@lru_cache(maxsize=1)
def _has_triton():
    if util.find_spec("triton") is None:
        return False
    try:
        return Version(metadata.version("triton")) >= Version("3.4")
    except metadata.PackageNotFoundError:
        return False


def supports_device_kernel(state, matrix, torch):
    eligible = (
        state.is_cuda
        and not _torch_capturing(state)
        and state.dtype in (torch.complex64, torch.complex128)
        and (
            matrix is None
            or (
                matrix.device == state.device
                and matrix.dtype == state.dtype
                and not _torch_capturing(matrix)
            )
        )
        and torch.version.cuda is not None
        and torch.autograd.forward_ad.unpack_dual(state).tangent is None
        and (matrix is None or torch.autograd.forward_ad.unpack_dual(matrix).tangent is None)
        and _has_triton()
    )
    if not eligible:
        return False
    try:
        return torch.cuda.get_device_capability(state.device)[0] >= 8
    except (RuntimeError, AssertionError, ValueError):
        return False


def _use_triton_kernel(state, matrix, torch):
    if supports_device_kernel(state, matrix, torch):
        return True
    return (
        os.environ.get("TRITON_INTERPRET") == "1"
        and _has_triton()
        and not _torch_capturing(state)
        and state.dtype in (torch.complex64, torch.complex128)
        and torch.autograd.forward_ad.unpack_dual(state).tangent is None
        and (
            matrix is None
            or (
                matrix.device == state.device
                and matrix.dtype == state.dtype
                and not _torch_capturing(matrix)
                and torch.autograd.forward_ad.unpack_dual(matrix).tangent is None
            )
        )
    )


def _iter_leaf_items(items):
    for item in items:
        if item is None:
            continue
        if _is_torch_tensor(item):
            yield item
        elif isinstance(item, (list, tuple)):
            yield from _iter_leaf_items(item)
        else:
            yield item


def _all_triton_eligible(torch, primary, *others, match_dtype: bool = False):
    if not _is_torch_tensor(primary) or not _use_triton_kernel(primary, None, torch):
        return False
    for item in _iter_leaf_items(others):
        if not _is_torch_tensor(item):
            if match_dtype:
                return False
            continue
        if item.device != primary.device:
            return False
        if _torch_capturing(item):
            return False
        if torch.autograd.forward_ad.unpack_dual(item).tangent is not None:
            return False
        if match_dtype and item.dtype != primary.dtype:
            return False
    return True


def matrix_cotangent(state, cotangent, wires, width, ops, matrix_shape=None):
    if (
        matrix_shape is not None
        and ops.backend == "torch"
        and state.is_cuda
        and len(wires) <= 3
        and not ops.xp.is_grad_enabled()
        and supports_device_kernel(state, cotangent, ops.xp)
    ):
        from ._triton_kernels import launch_gate_cotangent

        return launch_gate_cotangent(state, cotangent, wires, width, matrix_shape)
    from .dense import _local_blocks

    left, _ = _local_blocks(cotangent, wires, width, ops)
    right, _ = _local_blocks(state, wires, width, ops)
    result = ops.matmul(left, ops.conj(right).swapaxes(-1, -2))
    if matrix_shape is not None and ops.backend == "torch":
        return result.sum_to_size(matrix_shape)
    return result


def _launch_device_gate(state, matrix, wires, width):
    from ._triton_kernels import launch_fused_batched_2q, launch_gate

    # The strided kernel reads broadcast and conjugate views in place. Use
    # the shared-matrix kernel only when neither input needs repacking.
    if (
        state.is_cuda
        and state.ndim > 1
        and matrix.ndim == 2
        and len(wires) == 2
        and wires[0] < wires[1]
        and state.is_contiguous()
        and matrix.is_contiguous()
        and not (state.is_conj() or state.is_neg() or matrix.is_conj() or matrix.is_neg())
    ):
        return launch_fused_batched_2q(state, matrix, wires, width)
    return launch_gate(state, matrix, wires, width)


@lru_cache(maxsize=1)
def _differentiable_gate():
    import torch

    from .dense import _apply_matrix_portable, _TensorOps

    class Gate(torch.autograd.Function):
        @staticmethod
        def forward(ctx, state, matrix, wires, width):
            ctx.save_for_backward(state, matrix)
            ctx.wires, ctx.width = wires, width
            return _launch_device_gate(state, matrix, wires, width)

        @staticmethod
        def backward(ctx, gradient):
            state, matrix = ctx.saved_tensors
            wires, width = ctx.wires, ctx.width
            ops = _TensorOps("torch", state.real)
            dx = dm = None
            if ctx.needs_input_grad[0]:
                adjoint = matrix.mH
                if torch.is_grad_enabled() or not supports_device_kernel(gradient, adjoint, torch):
                    dx = _apply_matrix_portable(gradient, adjoint, wires, width, ops)
                else:
                    dx = _launch_device_gate(gradient, adjoint, wires, width)
            if ctx.needs_input_grad[1]:
                dm = matrix_cotangent(state, gradient, wires, width, ops, matrix.shape)
            return dx, dm, None, None

    return Gate


def apply_device_gate(state, matrix, wires, width, torch):
    if not _use_triton_kernel(state, matrix, torch):
        from .dense import _apply_matrix_portable, _TensorOps

        return _apply_matrix_portable(
            state, matrix, tuple(wires), width, _TensorOps("torch", state.real)
        )
    wires_t = tuple(wires)
    if torch.is_grad_enabled() and (state.requires_grad or matrix.requires_grad):
        return _differentiable_gate().apply(state, matrix, wires_t, width)
    return _launch_device_gate(state, matrix, wires_t, width)


@lru_cache(maxsize=1)
def _differentiable_diagonal():
    import torch

    from ._triton_phase import launch_diagonal

    class Diagonal(torch.autograd.Function):
        @staticmethod
        def forward(ctx, state, angles, terms):
            result, _ = launch_diagonal(state, angles, terms)
            ctx.save_for_backward(angles, result if ctx.needs_input_grad[1] else None)
            ctx.terms = terms
            return result

        @staticmethod
        def backward(ctx, gradient):
            angles, result = ctx.saved_tensors
            dx, dangle = ctx.needs_input_grad[:2]
            if not torch.is_grad_enabled() and supports_device_kernel(gradient, None, torch):
                state, values = launch_diagonal(
                    gradient,
                    angles,
                    ctx.terms,
                    result=result,
                    state_grad=dx,
                    angle_grad=dangle,
                    inverse=True,
                )
                return state if dx else None, values, None
            # Higher derivatives follow the same adjoint on the native graph.
            basis = torch.arange(gradient.shape[-1], device=gradient.device)
            phases = torch.polar(torch.ones_like(angles), angles) if dx else None
            torque = (result.conj() * gradient).imag if dangle else None
            state, values = gradient if dx else None, []
            for ones, a, b, index, real, imag in ctx.terms:
                selected = (basis & ones) == ones
                negative = ((basis & a) == 0) == ((basis & b) == 0) if a else False
                if dx:
                    phase = (
                        phases[..., index, None]
                        if index >= 0
                        else torch.as_tensor(
                            complex(real, imag), dtype=gradient.dtype, device=gradient.device
                        )
                    )
                    if a:
                        phase = torch.where(negative, phase, phase.conj())
                    else:
                        phase = phase.conj()
                    state = state * torch.where(selected, phase, 1)
                if dangle and index >= 0:
                    weight = torch.where(negative, -torque, torque) if a else torque
                    values.append(torch.where(selected, weight, 0).sum(dim=-1))
            return (
                state,
                (torch.stack(values, dim=-1) if values else torch.zeros_like(angles))
                if dangle
                else None,
                None,
            )

    return Diagonal


def apply_device_diagonal(state, group, bindings, ops):
    if not _use_triton_kernel(state, None, ops.xp):
        from .dense import _apply_matrix_portable, _gate_matrix

        width = state.shape[-1].bit_length() - 1
        current = state
        for op in group.operations:
            matrix = _gate_matrix(
                op.name, [p.evaluate(bindings) for p in op.params], ops, op.matrix
            )
            current = _apply_matrix_portable(current, matrix, op.qubits, width, ops)
        return current
    from ._triton_phase import launch_diagonal

    shape = tuple(state.shape[:-1])
    angles = [
        ops.xp.broadcast_to(ops.array(expr.evaluate(bindings), real_value=True) * scale, shape)
        for expr, scale in group.angles
    ]
    angles = ops.xp.stack(angles, dim=-1) if angles else state.real.new_empty(shape + (0,))
    if ops.xp.is_grad_enabled() and (state.requires_grad or angles.requires_grad):
        return _differentiable_diagonal().apply(state, angles, group.terms)
    return launch_diagonal(state, angles, group.terms)[0]


@lru_cache(maxsize=1)
def _differentiable_contraction():
    import torch

    from ._triton_kernels import launch_contraction

    class Contraction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, left, right, plan, ops):
            ctx.save_for_backward(left, right)
            ctx.plan, ctx.ops = plan, ops
            return launch_contraction(plan, left, right)

        @staticmethod
        def backward(ctx, gradient):
            left, right = ctx.saved_tensors
            plan = ctx.plan
            a, b = plan.matrix_views(left, right, ctx.ops)
            dy = gradient.reshape(
                gradient.shape[: gradient.ndim - plan.output_rank] + (plan.m, plan.n)
            )

            def restore(value, original, axes):
                prefix = original.ndim - len(axes)
                rank = tuple(range(prefix)) + tuple(
                    prefix + axes.index(i) for i in range(len(axes))
                )
                return value.reshape(original.shape[:prefix] + (2,) * len(axes)).permute(rank)

            dl = dr = None
            if ctx.needs_input_grad[0]:
                dl = restore(ctx.ops.matmul(dy, b.mH).sum_to_size(a.shape), left, plan.left_axes)
            if ctx.needs_input_grad[1]:
                dr = restore(ctx.ops.matmul(a.mH, dy).sum_to_size(b.shape), right, plan.right_axes)
            return dl, dr, None, None

    return Contraction


def apply_device_contraction(plan, left, right, ops):
    if not _use_triton_kernel(left, right, ops.xp):
        left_m, right_m = plan.matrix_views(left, right, ops)
        value = ops.matmul(left_m, right_m)
        return value.reshape(value.shape[:-2] + (2,) * plan.output_rank)
    if ops.xp.is_grad_enabled() and (left.requires_grad or right.requires_grad):
        return _differentiable_contraction().apply(left, right, plan, ops)
    from ._triton_kernels import launch_contraction

    return launch_contraction(plan, left, right)


def _any_requires_grad(torch, *args) -> bool:
    if not torch.is_grad_enabled():
        return False
    for arg in args:
        if isinstance(arg, torch.Tensor):
            if arg.requires_grad:
                return True
        elif isinstance(arg, (list, tuple)):
            for item in arg:
                if isinstance(item, torch.Tensor) and item.requires_grad:
                    return True
    return False


def _launch_pauli_grouped(state, words, weight=None):
    import torch

    from ..ir.observables import _masks
    from ._triton_kernels import launch_pauli_group

    word_tuple = tuple(words)
    if not word_tuple:
        return launch_pauli_group(state, word_tuple, weight)
    if any(not isinstance(word, str) or (1 << len(word)) != state.shape[-1] for word in word_tuple):
        return launch_pauli_group(state, word_tuple, weight)

    groups: dict[int, list[tuple[int, str]]] = {}
    for idx, word in enumerate(word_tuple):
        flip = _masks(word[::-1])[0]
        groups.setdefault(flip, []).append((idx, word))
    if len(groups) == 1:
        return launch_pauli_group(state, word_tuple, weight)

    if weight is None:
        out = state.real.new_empty(state.shape[:-1] + (len(word_tuple),))
        for items in groups.values():
            idxs = [i for i, _ in items]
            grp_words = tuple(w for _, w in items)
            grp_res = launch_pauli_group(state, grp_words)
            for local_i, orig_i in enumerate(idxs):
                out[..., orig_i] = grp_res[..., local_i]
        return out

    total = None
    for items in groups.values():
        idxs = [i for i, _ in items]
        grp_words = tuple(w for _, w in items)
        idx_t = torch.tensor(idxs, dtype=torch.long, device=weight.device)
        grp_weight = weight.index_select(-1, idx_t)
        grp_grad = launch_pauli_group(state, grp_words, grp_weight)
        total = grp_grad if total is None else total + grp_grad
    return total


@lru_cache(maxsize=1)
def _differentiable_pauli():
    import torch

    from .dense import _native_pauli_plan

    class PauliExpectation(torch.autograd.Function):
        @staticmethod
        def forward(ctx, state, words):
            ctx.single = isinstance(words, str)
            ctx.words = (words,) if ctx.single else tuple(words)
            ctx.save_for_backward(state)
            result = _launch_pauli_grouped(state, ctx.words)
            return result[..., 0] if ctx.single else result

        @staticmethod
        def backward(ctx, weight):
            (state,) = ctx.saved_tensors
            if not ctx.words:
                return torch.zeros_like(state), None
            if ctx.single:
                weight = weight[..., None]
            if not torch.is_grad_enabled() and _use_triton_kernel(state, None, torch):
                return _launch_pauli_grouped(state, ctx.words, weight), None
            gradient = torch.zeros_like(state)
            for i, word in enumerate(ctx.words):
                index, phase = _native_pauli_plan(word, torch, state.dtype, state.device)
                gradient = (
                    gradient + (2 * weight[..., i, None]) * state.index_select(-1, index) * phase
                )
            return gradient, None

    return PauliExpectation


def device_pauli_expectations(state, words):
    import torch

    if not _use_triton_kernel(state, None, torch):
        from .dense import _native_pauli_plan

        single = isinstance(words, str)
        word_tuple = (words,) if single else tuple(words)
        work = (
            state.to(torch.complex64)
            if hasattr(torch, "complex32") and state.dtype == torch.complex32
            else state
        )
        if not word_tuple:
            return work.real.new_zeros(work.shape[:-1] + (0,))
        values = []
        for word in word_tuple:
            index, phase = _native_pauli_plan(word, torch, work.dtype, work.device)
            permuted = work.index_select(-1, index) * phase
            values.append((work.conj() * permuted).real.sum(dim=-1))
        out = torch.stack(values, dim=-1)
        return out[..., 0] if single else out

    from ._triton_kernels import launch_fused_batched_pauli_expectations, launch_pauli_group

    if torch.is_grad_enabled() and state.requires_grad:
        return _differentiable_pauli().apply(state, words)
    if isinstance(words, str):
        return launch_pauli_group(state, (words,))[..., 0]
    word_tuple = tuple(words)
    if state.ndim > 1 and len(word_tuple) >= 2:
        width = state.shape[-1].bit_length() - 1
        x_masks: list[int] = []
        z_masks: list[int] = []
        y_mod4: list[int] = []
        for word in word_tuple:
            xm = zm = ym = 0
            for q, ch in enumerate(word):
                bit = 1 << (width - 1 - q)
                if ch == "X":
                    xm |= bit
                elif ch == "Y":
                    xm |= bit
                    zm |= bit
                    ym += 1
                elif ch == "Z":
                    zm |= bit
            x_masks.append(xm)
            z_masks.append(zm)
            y_mod4.append(ym & 3)
        return launch_fused_batched_pauli_expectations(state, x_masks, z_masks, y_mod4)
    return _launch_pauli_grouped(state, word_tuple)


@lru_cache(maxsize=1)
def _differentiable_gate_3q():
    import torch

    from ._triton_kernels import launch_gate_3q, launch_gate_3q_dU
    from .dense import _apply_matrix_portable, _TensorOps

    class Gate3Q(torch.autograd.Function):
        @staticmethod
        def forward(ctx, state, matrix, wires, width):
            ctx.save_for_backward(state, matrix)
            ctx.wires, ctx.width = wires, width
            return launch_gate_3q(state, matrix, wires, width)

        @staticmethod
        def backward(ctx, grad):
            state, matrix = ctx.saved_tensors
            wires, width = ctx.wires, ctx.width
            dx = dU = None
            if ctx.needs_input_grad[0]:
                if torch.is_grad_enabled() or not supports_device_kernel(grad, matrix, torch):
                    dx = _apply_matrix_portable(
                        grad, matrix.mH, wires, width, _TensorOps("torch", state.real)
                    )
                else:
                    dx = launch_gate_3q(grad, matrix, wires, width, adjoint=True)
            if ctx.needs_input_grad[1]:
                if torch.is_grad_enabled() or not supports_device_kernel(state, grad, torch):
                    dU = matrix_cotangent(
                        state, grad, wires, width, _TensorOps("torch", state.real), matrix.shape
                    )
                else:
                    dU = launch_gate_3q_dU(state, grad, wires, width, matrix.shape)
            return dx, dU, None, None

    return Gate3Q


def apply_device_gate_3q(state, matrix, wires, width, torch):
    if not _use_triton_kernel(state, matrix, torch):
        from .dense import _apply_matrix_portable, _TensorOps

        return _apply_matrix_portable(
            state, matrix, tuple(wires), width, _TensorOps("torch", state.real)
        )
    if torch.is_grad_enabled() and (state.requires_grad or matrix.requires_grad):
        return _differentiable_gate_3q().apply(state, matrix, tuple(wires), width)
    from ._triton_kernels import launch_gate_3q

    return launch_gate_3q(state, matrix, tuple(wires), width)


def device_pauli_inner_product(bra, ket, flips, signs, y_mod4, torch):
    if supports_device_kernel(ket, bra, torch) and not _any_requires_grad(torch, bra, ket):
        from ._triton_kernels import launch_pauli_inner_product

        return launch_pauli_inner_product(bra, ket, flips, signs, y_mod4)

    if not bra.is_complex() or not ket.is_complex():
        raise ValueError("device_pauli_inner_product requires complex bra and ket tensors.")
    if bra.device != ket.device:
        raise ValueError(f"bra device {bra.device} does not match ket device {ket.device}.")
    if bra.dtype != ket.dtype:
        raise ValueError(f"bra dtype {bra.dtype} does not match ket dtype {ket.dtype}.")
    if bra.ndim < 1 or ket.ndim < 1 or bra.shape[-1] != ket.shape[-1]:
        raise ValueError(
            f"bra and ket must have matching last dimension, got {tuple(bra.shape)} "
            f"vs {tuple(ket.shape)}."
        )

    flips_t = torch.as_tensor(flips, device=ket.device, dtype=torch.int64).reshape(-1)
    signs_t = torch.as_tensor(signs, device=ket.device, dtype=torch.int64).reshape(-1)
    ymod4_t = torch.as_tensor(y_mod4, device=ket.device, dtype=torch.int32).reshape(-1)
    num_paulis = int(flips_t.numel())
    if signs_t.numel() != num_paulis or ymod4_t.numel() != num_paulis:
        raise ValueError(
            f"flips, signs, and y_mod4 must have equal length, got ({num_paulis}, "
            f"{signs_t.numel()}, {ymod4_t.numel()})."
        )

    batch_shape = tuple(torch.broadcast_shapes(bra.shape[:-1], ket.shape[:-1]))
    dim = ket.shape[-1]
    rows = int(torch.Size(batch_shape).numel()) if batch_shape else 1
    if rows == 0 or num_paulis == 0 or dim == 0:
        z = bra.real.new_zeros(batch_shape + (num_paulis,))
        return z, z.clone()

    work_bra = (
        bra.to(torch.complex64)
        if hasattr(torch, "complex32") and bra.dtype == torch.complex32
        else bra
    )
    work_ket = (
        ket.to(torch.complex64)
        if hasattr(torch, "complex32") and ket.dtype == torch.complex32
        else ket
    )
    b2d = work_bra.expand(batch_shape + (dim,)).reshape(rows, dim)
    k2d = work_ket.expand(batch_shape + (dim,)).reshape(rows, dim)
    k_idx = torch.arange(dim, device=ket.device, dtype=torch.int64)
    re_cols, im_cols = [], []
    for m in range(num_paulis):
        flip = int(flips_t[m].item())
        sign = int(signs_t[m].item())
        ym = int(ymod4_t[m].item()) & 3
        j_idx = k_idx ^ flip
        bits = k_idx & sign
        bits = bits ^ (bits >> 32)
        bits = bits ^ (bits >> 16)
        bits = bits ^ (bits >> 8)
        bits = bits ^ (bits >> 4)
        odd = ((0x6996 >> (bits & 15)) & 1) != 0
        sgn = torch.where(odd, -1.0, 1.0).to(b2d.real.dtype)
        b_sel = b2d[:, j_idx]
        inner = (b_sel.conj() * k2d * sgn).sum(dim=-1)
        if ym == 1:
            inner = inner * 1j
        elif ym == 2:
            inner = -inner
        elif ym == 3:
            inner = inner * (-1j)
        re_cols.append(inner.real)
        im_cols.append(inner.imag)
    re = torch.stack(re_cols, dim=-1).reshape(batch_shape + (num_paulis,))
    im = torch.stack(im_cols, dim=-1).reshape(batch_shape + (num_paulis,))
    return re, im


def device_trajectory_pauli_jump_(states, pauli_codes, n_qubits, torch):
    if supports_device_kernel(states, None, torch) and not (
        torch.is_grad_enabled() and states.requires_grad
    ):
        from ._triton_kernels import launch_trajectory_pauli_jump_

        return launch_trajectory_pauli_jump_(states, pauli_codes, n_qubits)

    if n_qubits < 0:
        raise ValueError("n_qubits must be non-negative.")
    if n_qubits > 32:
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            n_qubits,
            exponent_scale=1,
            itemsize=states.element_size(),
            copies=1,
            label="device_trajectory_pauli_jump_",
        )
    if not states.is_complex():
        raise ValueError("In-place trajectory jump requires a complex tensor.")
    if states.ndim != 2:
        raise ValueError(f"states must have shape (B, 2^n), got {tuple(states.shape)}.")
    rows, dim = states.shape
    expected_dim = 1 << n_qubits
    if dim != expected_dim:
        raise ValueError(f"states width {dim} does not match 2^{n_qubits}={expected_dim}.")
    if not states.is_contiguous() or states.is_conj() or states.is_neg():
        raise ValueError("In-place trajectory jump requires a contiguous, resolved complex tensor.")
    codes = torch.as_tensor(pauli_codes, device=states.device, dtype=torch.int64).contiguous()
    if codes.ndim != 1 or codes.shape[0] != rows:
        raise ValueError(f"pauli_codes must have shape ({rows},), got {tuple(codes.shape)}.")
    if n_qubits == 0 or states.numel() == 0:
        return states

    idx = torch.arange(dim, device=states.device, dtype=torch.int64)
    phase_table = (1.0, 1j, -1.0, -1j)
    for row in range(rows):
        code = int(codes[row].item())
        flip = 0
        sign = 0
        y_count = 0
        for q in range(n_qubits):
            op = (code >> (2 * q)) & 3
            bit = 1 << q
            if op in (1, 2):
                flip |= bit
            if op in (2, 3):
                sign |= bit
            if op == 2:
                y_count += 1
        src = idx ^ flip
        bits = src & sign
        bits = bits ^ (bits >> 32)
        bits = bits ^ (bits >> 16)
        bits = bits ^ (bits >> 8)
        bits = bits ^ (bits >> 4)
        odd = ((0x6996 >> (bits & 15)) & 1) != 0
        sgn = torch.where(odd, -1.0, 1.0).to(states.real.dtype)
        phase = phase_table[y_count & 3]
        updated = states[row, src] * sgn * phase
        states[row].copy_(updated)
    return states


def _is_torch_tensor(obj):
    return type(obj).__module__.split(".", 1)[0] == "torch"


def device_batched_expectation_z(state, z_masks):
    """Evaluate <psi|Z_m|psi> for batched statevector and M Z-basis masks with lazy dispatch."""
    if not _is_torch_tensor(state):
        from .dense import _numpy_pauli_z_expectation_batch

        return _numpy_pauli_z_expectation_batch(state, z_masks)

    import torch

    if not state.is_complex() or state.ndim < 1:
        raise ValueError("device_batched_expectation_z requires an at-least-1D complex tensor.")
    masks_t = torch.as_tensor(z_masks, device=state.device, dtype=torch.int64).reshape(-1)
    num_masks = int(masks_t.numel())
    if num_masks == 0 or state.numel() == 0:
        return state.real.new_zeros(state.shape[:-1] + (num_masks,))

    if supports_device_kernel(state, None, torch) and not (
        torch.is_grad_enabled() and state.requires_grad
    ):
        from ._triton_kernels import launch_batched_expectation_z

        return launch_batched_expectation_z(state, masks_t)

    real_part = (
        state.real.float() if state.real.dtype in (torch.float16, torch.bfloat16) else state.real
    )
    imag_part = (
        state.imag.float() if state.imag.dtype in (torch.float16, torch.bfloat16) else state.imag
    )
    probs = (real_part * real_part + imag_part * imag_part).reshape(-1, state.shape[-1])
    idx = torch.arange(state.shape[-1], device=state.device, dtype=torch.int64)
    cols = []
    for m in masks_t.tolist():
        bits = idx & int(m)
        bits = bits ^ (bits >> 32)
        bits = bits ^ (bits >> 16)
        bits = bits ^ (bits >> 8)
        bits = bits ^ (bits >> 4)
        odd = ((0x6996 >> (bits & 15)) & 1) != 0
        sgn = torch.where(odd, -1.0, 1.0).to(probs.dtype)
        cols.append((probs * sgn).sum(dim=-1))
    return torch.stack(cols, dim=-1).reshape(state.shape[:-1] + (num_masks,))


def apply_device_diagonal_phases(psi, diag_phases):
    "Apply precomputed diagonal phases in-place on (*batch, 2^n) statevector with lazy dispatch."
    if not _is_torch_tensor(psi):
        import numpy as np

        if isinstance(diag_phases, tuple) and len(diag_phases) == 2:
            d = np.asarray(diag_phases[0]) + 1j * np.asarray(diag_phases[1])
        else:
            d = np.asarray(diag_phases)
        psi *= d.astype(psi.dtype, copy=False)
        return psi

    import torch

    if isinstance(diag_phases, tuple) and len(diag_phases) == 2:
        d_re = torch.as_tensor(diag_phases[0], device=psi.device, dtype=psi.real.dtype)
        d_im = torch.as_tensor(diag_phases[1], device=psi.device, dtype=psi.real.dtype)
        diag_tensor = torch.complex(d_re, d_im)
        diag_req_grad = d_re.requires_grad or d_im.requires_grad
        diag_arg = (d_re, d_im)
    else:
        diag_tensor = torch.as_tensor(diag_phases, device=psi.device, dtype=psi.dtype)
        diag_req_grad = diag_tensor.requires_grad
        diag_arg = diag_tensor

    if (
        supports_device_kernel(psi, diag_tensor, torch)
        and psi.is_contiguous()
        and not psi.is_conj()
        and not psi.is_neg()
        and not (torch.is_grad_enabled() and (psi.requires_grad or diag_req_grad))
    ):
        from ._triton_kernels import launch_diagonal_phases_

        return launch_diagonal_phases_(psi, diag_arg)

    if torch.is_grad_enabled() and (psi.requires_grad or diag_req_grad):
        return psi * diag_tensor
    psi.mul_(diag_tensor)
    return psi


def apply_device_kraus_1q(rho, kraus_ops, qubit, n_qubits):
    """Apply 1-qubit Kraus channel rho -> sum_k E_k rho E_k^H in-place with lazy dispatch."""
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1.")
    if not (0 <= qubit < n_qubits):
        raise ValueError(f"qubit {qubit} out of range [0, {n_qubits}).")
    dim = 1 << n_qubits
    if rho.ndim not in (2, 3) or rho.shape[-2:] != (dim, dim):
        raise ValueError(
            f"rho must have shape (B, {dim}, {dim}) or ({dim}, {dim}), got {tuple(rho.shape)}."
        )

    if not _is_torch_tensor(rho):
        import numpy as np

        k_arr = np.asarray(kraus_ops, dtype=rho.dtype)
        if k_arr.ndim != 3 or k_arr.shape[0] == 0 or k_arr.shape[1:] != (2, 2):
            raise ValueError(f"kraus_ops must have shape (K, 2, 2) with K >= 1, got {k_arr.shape}.")
        was_2d = rho.ndim == 2
        r3 = rho[None, ...] if was_2d else rho
        b_size = r3.shape[0]
        reshaped = r3.reshape((b_size,) + (2,) * (2 * n_qubits))
        r_perm = np.moveaxis(reshaped, (1 + qubit, 1 + n_qubits + qubit), (-2, -1))
        out_perm = np.einsum("kab,...bc,kdc->...ad", k_arr, r_perm, k_arr.conj())
        out_reshaped = np.moveaxis(out_perm, (-2, -1), (1 + qubit, 1 + n_qubits + qubit))
        out = out_reshaped.reshape(b_size, dim, dim)
        rho[...] = out[0] if was_2d else out
        return rho

    import torch

    if isinstance(kraus_ops, (list, tuple)):
        if not kraus_ops:
            raise ValueError("kraus_ops must be non-empty with shape (K, 2, 2).")
        k_tensor = torch.stack(
            [torch.as_tensor(op, device=rho.device, dtype=rho.dtype) for op in kraus_ops],
            dim=0,
        )
    else:
        k_tensor = torch.as_tensor(kraus_ops, device=rho.device, dtype=rho.dtype)

    if k_tensor.ndim != 3 or k_tensor.shape[0] == 0 or k_tensor.shape[1:] != (2, 2):
        raise ValueError(
            f"kraus_ops must have shape (K, 2, 2) with K >= 1, got {tuple(k_tensor.shape)}."
        )

    was_2d = rho.ndim == 2
    if (
        1 <= k_tensor.shape[0] <= 4
        and supports_device_kernel(rho, k_tensor, torch)
        and rho.is_contiguous()
        and not rho.is_conj()
        and not rho.is_neg()
        and not (torch.is_grad_enabled() and (rho.requires_grad or k_tensor.requires_grad))
    ):
        from ._triton_kernels import launch_density_kraus_1q_

        target = rho.view(1, dim, dim) if was_2d else rho
        launch_density_kraus_1q_(target, k_tensor, qubit, n_qubits)
        return rho

    r3 = rho.unsqueeze(0) if was_2d else rho
    b_size = r3.shape[0]
    reshaped = r3.reshape((b_size,) + (2,) * (2 * n_qubits))
    r_perm = torch.movedim(reshaped, (1 + qubit, 1 + n_qubits + qubit), (-2, -1))
    out_perm = torch.einsum("kab,...bc,kdc->...ad", k_tensor, r_perm, k_tensor.conj())
    out_reshaped = torch.movedim(out_perm, (-2, -1), (1 + qubit, 1 + n_qubits + qubit))
    out = out_reshaped.reshape(rho.shape)
    if torch.is_grad_enabled() and (rho.requires_grad or k_tensor.requires_grad):
        return out
    rho.copy_(out)
    return rho


class DeviceStateVector:
    """Resident device statevector supporting fused-block evolution and batch expectations."""

    def __init__(
        self,
        num_qubits: int,
        *,
        device: str | None = None,
        dtype: str = "complex128",
        backend: str = "auto",
        initial_state=None,
        max_memory_mb: float | None = None,
    ) -> None:
        from ..compute.kernel import get_compute_kernel
        from ..errors import ValidationError

        if isinstance(num_qubits, bool) or not isinstance(num_qubits, int) or num_qubits < 1:
            raise ValidationError("num_qubits must be a positive integer.")
        self.num_qubits = num_qubits
        self.dim = 1 << num_qubits
        self.host_to_device_transfers = 0
        self.device_to_host_transfers = 0
        self.fused_blocks_executed = 0
        self.gates_executed = 0

        if initial_state is not None and _is_torch_tensor(initial_state):
            resolved_backend = "torch"
        elif backend == "auto":
            if device is not None and (str(device).startswith("cuda") or str(device) == "torch"):
                resolved_backend = "torch"
            else:
                resolved_backend = "numpy"
        elif backend in ("numpy", "torch"):
            resolved_backend = backend
        else:
            raise ValidationError(f"Unsupported DeviceStateVector backend {backend!r}.")

        self._backend = resolved_backend
        kernel = get_compute_kernel()
        budget_mb = (
            max_memory_mb
            if max_memory_mb is not None
            else (
                kernel.policy.max_memory_mb if kernel.policy.max_memory_mb is not None else 4096.0
            )
        )
        if resolved_backend == "torch":
            import torch

            torch_dtype = getattr(torch, dtype, None) if isinstance(dtype, str) else dtype
            if torch_dtype not in (torch.complex64, torch.complex128):
                raise ValidationError(
                    "DeviceStateVector torch dtype must be complex64 or complex128."
                )
            itemsize = 8 if torch_dtype == torch.complex64 else 16
            kernel.admit(self.dim, budget_mb, itemsize=itemsize)
            if device is None and initial_state is not None and _is_torch_tensor(initial_state):
                target_device = initial_state.device
            else:
                target_device = torch.device("cuda" if device == "torch" else (device or "cpu"))
            if target_device.type == "cuda":
                try:
                    cuda_ok = bool(torch.cuda.is_available())
                    if cuda_ok and target_device.index is not None:
                        cuda_ok = target_device.index < torch.cuda.device_count()
                except (RuntimeError, OSError, ValueError):
                    cuda_ok = False
                if not cuda_ok:
                    target_device = torch.device("cpu")
            if initial_state is not None:
                if _is_torch_tensor(initial_state):
                    candidate = initial_state.to(device=target_device, dtype=torch_dtype).clone()
                else:
                    candidate = torch.as_tensor(
                        initial_state, device=target_device, dtype=torch_dtype
                    ).clone()
                    if target_device.type != "cpu":
                        self.host_to_device_transfers += 1
                if tuple(candidate.shape) != (self.dim,):
                    raise ValidationError(
                        f"initial_state must have shape ({self.dim},), got "
                        f"{tuple(candidate.shape)}."
                    )
                self.data = candidate
            else:
                self.data = torch.zeros((self.dim,), dtype=torch_dtype, device=target_device)
                self.data[0] = 1.0
        else:
            import numpy as np

            try:
                np_dtype = np.dtype(dtype)
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    "DeviceStateVector numpy dtype must be complex64 or complex128."
                ) from exc
            if np_dtype not in (np.dtype("complex64"), np.dtype("complex128")):
                raise ValidationError(
                    "DeviceStateVector numpy dtype must be complex64 or complex128."
                )
            kernel.admit(self.dim, budget_mb, itemsize=np_dtype.itemsize)
            if initial_state is not None:
                candidate = np.asarray(initial_state, dtype=np_dtype).copy()
                if candidate.shape != (self.dim,):
                    raise ValidationError(
                        f"initial_state must have shape ({self.dim},), got {candidate.shape}."
                    )
                self.data = candidate
            else:
                self.data = np.zeros((self.dim,), dtype=np_dtype)
                self.data[0] = 1.0

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def device(self) -> str:
        if self._backend == "torch":
            return str(self.data.device)
        return "cpu"

    @property
    def dtype(self):
        return self.data.dtype

    def apply_gate(self, matrix, qubits) -> "DeviceStateVector":
        """Apply a local gate matrix directly on the resident statevector."""
        wires = tuple(qubits)
        if len(wires) == 3:
            return self.apply_gate_3q(matrix, wires)
        if self._backend == "numpy":
            import numpy as np

            from .dense import _apply_numpy

            mat = np.asarray(matrix, dtype=self.data.dtype)
            self.data = _apply_numpy(self.data, mat, wires, self.num_qubits)
            self.gates_executed += 1
            return self

        import torch

        from .dense import _apply_matrix_portable, _TensorOps

        mat = torch.as_tensor(matrix, device=self.data.device, dtype=self.data.dtype)
        if len(wires) <= 2 and supports_device_kernel(self.data, mat, torch):
            self.data = apply_device_gate(self.data, mat, wires, self.num_qubits, torch)
        else:
            ops = _TensorOps("torch", self.data.real)
            self.data = _apply_matrix_portable(self.data, mat, wires, self.num_qubits, ops)
        self.gates_executed += 1
        return self

    def apply_gate_3q(self, matrix, qubits) -> "DeviceStateVector":
        """Apply a 3-qubit gate matrix on the resident statevector."""
        wires = tuple(qubits)
        if len(wires) != 3:
            raise ValueError(f"apply_gate_3q requires 3 qubits, got {len(wires)}.")
        if self._backend == "numpy":
            import numpy as np

            from .dense import _apply_numpy

            mat = np.asarray(matrix, dtype=self.data.dtype)
            self.data = _apply_numpy(self.data, mat, wires, self.num_qubits)
            self.gates_executed += 1
            return self

        import torch

        from .dense import _apply_matrix_portable, _TensorOps

        mat = torch.as_tensor(matrix, device=self.data.device, dtype=self.data.dtype)
        if supports_device_kernel(self.data, mat, torch):
            self.data = apply_device_gate_3q(self.data, mat, wires, self.num_qubits, torch)
        else:
            ops = _TensorOps("torch", self.data.real)
            self.data = _apply_matrix_portable(self.data, mat, wires, self.num_qubits, ops)
        self.gates_executed += 1
        return self

    def apply_diagonal_phases(self, diag_phases) -> "DeviceStateVector":
        """Apply precomputed diagonal phases in-place on the resident statevector."""
        self.data = apply_device_diagonal_phases(self.data, diag_phases)
        self.gates_executed += 1
        return self

    def apply_fused_block(self, block, bindings=None) -> "DeviceStateVector":
        """Execute a fused gate block (GateGroup/FusedGateBlock/DiagonalGroup) on device."""
        from ._fusion import DiagonalGroup, FixedMatrix
        from .dense import _gate_matrix, _TensorOps

        resolved = {} if bindings is None else bindings
        if isinstance(block, DiagonalGroup):
            if self._backend == "torch":
                import torch

                if supports_device_kernel(self.data, None, torch):
                    ops = _TensorOps("torch", self.data.real)
                    self.data = apply_device_diagonal(self.data, block, resolved, ops)
                    self.fused_blocks_executed += 1
                    self.gates_executed += len(block.operations)
                    return self
            ops = _TensorOps("torch", self.data.real) if self._backend == "torch" else _TensorOps()
            for op in block.operations:
                mat = _gate_matrix(
                    op.name, [p.evaluate(resolved) for p in op.params], ops, op.matrix
                )
                self.apply_gate(mat, op.qubits)
            self.fused_blocks_executed += 1
            return self

        ops = _TensorOps("torch", self.data.real) if self._backend == "torch" else _TensorOps()
        for piece in block.pieces:
            if isinstance(piece, FixedMatrix):
                if self._backend == "numpy":
                    import numpy as np

                    mat = np.asarray(piece.values, dtype=self.data.dtype)
                else:
                    import torch

                    mat = torch.tensor(piece.values, dtype=self.data.dtype, device=self.data.device)
                self.apply_gate(mat, block.qubits)
            else:
                mat = _gate_matrix(
                    piece.name, [p.evaluate(resolved) for p in piece.params], ops, piece.matrix
                )
                self.apply_gate(mat, piece.qubits)
        self.fused_blocks_executed += 1
        return self

    def apply_operations(
        self,
        operations,
        bindings=None,
        *,
        fuse: bool = True,
        max_fused_qubits: int = 3,
    ) -> "DeviceStateVector":
        """Execute a sequence of IR operations on the resident statevector."""
        from .dense import _gate_matrix, _TensorOps

        resolved = {} if bindings is None else bindings
        ops_list = [op for op in operations if op.name != "barrier"]
        if not ops_list:
            return self
        if fuse:
            from ._fusion import fuse_circuit_gates

            blocks = fuse_circuit_gates(
                ops_list, self.num_qubits, max_fused_qubits=max_fused_qubits
            )
            for block in blocks:
                self.apply_fused_block(block, resolved)
            return self

        ops = _TensorOps("torch", self.data.real) if self._backend == "torch" else _TensorOps()
        for op in ops_list:
            mat = _gate_matrix(op.name, [p.evaluate(resolved) for p in op.params], ops, op.matrix)
            self.apply_gate(mat, op.qubits)
        return self

    def apply_circuit(
        self,
        circuit,
        bindings=None,
        *,
        fuse: bool = True,
        max_fused_qubits: int = 3,
    ) -> "DeviceStateVector":
        """Evolve the resident statevector through an entire unitary circuit."""
        from ..errors import ValidationError
        from ..ir.core import Circuit
        from .subspace_sim import _normalize_scalar_bindings

        if not isinstance(circuit, Circuit):
            raise ValidationError("Expected an openqml.ir.Circuit instance.")
        if circuit.has_effects:
            raise ValidationError("DeviceStateVector requires a unitary circuit without effects.")
        if circuit.num_qubits != self.num_qubits:
            raise ValidationError(
                f"Circuit has {circuit.num_qubits} qubits, expected {self.num_qubits}."
            )
        resolved = _normalize_scalar_bindings(circuit, bindings)
        self.apply_operations(
            circuit.operations, resolved, fuse=fuse, max_fused_qubits=max_fused_qubits
        )
        gp = float(circuit.global_phase.evaluate(resolved))
        if gp != 0.0:
            if self._backend == "numpy":
                import numpy as np

                self.data *= np.exp(1j * gp)
            else:
                import math

                self.data.mul_(complex(math.cos(gp), math.sin(gp)))
        return self

    def expectation_z_batch(self, z_masks):
        """Evaluate <psi|Z_m|psi> for a batch of Z/ZZ/multi-Z bitmasks on the resident state."""
        return device_batched_expectation_z(self.data, z_masks)

    def expectations(self, observables):
        """Evaluate a batch of observables directly on the resident statevector."""
        from ..errors import ValidationError
        from ..ir.observables import PauliString, SparsePauliString, _pauli_terms
        from .dense import _expectations_from_state, _TensorOps

        obs_tuple = tuple(observables)
        if self._backend == "torch" and obs_tuple:
            import torch

            if supports_device_kernel(self.data, None, torch) and not (
                torch.is_grad_enabled() and self.data.requires_grad
            ):
                routes, word_to_idx, masks = [], {}, []
                all_z = True
                for observable in obs_tuple:
                    route = []
                    for term in _pauli_terms(observable):
                        if isinstance(term, PauliString) and len(term.paulis) == self.num_qubits:
                            word = term.paulis
                        elif (
                            isinstance(term, SparsePauliString)
                            and term.num_qubits == self.num_qubits
                        ):
                            labels = ["I"] * self.num_qubits
                            for wire, label in term.sites:
                                labels[wire] = label
                            word = "".join(labels)
                        else:
                            raise ValidationError(
                                "Observable width must equal the circuit's qubit count."
                            )
                        if "X" in word or "Y" in word:
                            all_z = False
                            break
                        if term.coefficient:
                            if word not in word_to_idx:
                                word_to_idx[word] = len(masks)
                                masks.append(
                                    sum(
                                        1 << (self.num_qubits - q - 1)
                                        for q, p in enumerate(word)
                                        if p == "Z"
                                    )
                                )
                            route.append((word_to_idx[word], float(term.coefficient)))
                    if not all_z:
                        break
                    routes.append(route)
                if all_z and masks:
                    from ._triton_kernels import launch_batched_expectation_z

                    raw = launch_batched_expectation_z(self.data, masks)
                    zero = self.data.real[..., 0] * 0
                    values = []
                    for route in routes:
                        if not route:
                            values.append(zero)
                        elif len(route) == 1:
                            w_idx, coeff = route[0]
                            values.append(
                                raw[..., w_idx] if coeff == 1.0 else coeff * raw[..., w_idx]
                            )
                        else:
                            total = zero
                            for w_idx, coeff in route:
                                total = total + coeff * raw[..., w_idx]
                            values.append(total)
                    return torch.stack(values, dim=-1)

        ops = _TensorOps("torch", self.data.real) if self._backend == "torch" else _TensorOps()
        return _expectations_from_state(self.data, obs_tuple, self.num_qubits, ops)

    def expectation(self, observable) -> float:
        """Evaluate a single observable on the resident statevector."""
        res = self.expectations((observable,))
        if self._backend == "torch":
            return float(res[0].item())
        return float(res[0])

    def to_numpy(self):
        """Transfer resident statevector back to a host NumPy array."""
        self.device_to_host_transfers += 1
        if self._backend == "numpy":
            return self.data.copy()
        return self.data.detach().cpu().numpy()

    @classmethod
    def evolve_checkpointed(
        cls,
        circuit,
        bindings=None,
        *,
        checkpoint_sim=None,
        segments: int = 4,
        device: str | None = None,
        dtype: str = "complex128",
        backend: str = "auto",
        fuse: bool = True,
        max_fused_qubits: int = 3,
    ) -> "DeviceStateVector":
        """Low-memory segmented device evolution compatible with CheckpointStatevectorSimulator."""
        from ..errors import ValidationError
        from ..ir.core import Circuit
        from .subspace_sim import _normalize_scalar_bindings

        if not isinstance(circuit, Circuit):
            raise ValidationError("Expected an openqml.ir.Circuit instance.")
        if circuit.has_effects:
            raise ValidationError(
                "Checkpointed device evolution requires a unitary circuit without effects."
            )
        if isinstance(segments, bool) or not isinstance(segments, (int,)) or segments < 1:
            raise ValidationError("segments must be >= 1.")

        resolved = _normalize_scalar_bindings(circuit, bindings)
        ops_list = [op for op in circuit.operations if op.name != "barrier"]
        num_ops = len(ops_list)
        seg_count = min(segments, max(1, num_ops)) if num_ops > 0 else 1

        dsv = cls(circuit.num_qubits, device=device, dtype=dtype, backend=backend)
        if num_ops > 0:
            base, rem = divmod(num_ops, seg_count)
            start = 0
            for s in range(seg_count):
                end = start + base + (1 if s < rem else 0)
                if end > start:
                    dsv.apply_operations(
                        ops_list[start:end],
                        resolved,
                        fuse=fuse,
                        max_fused_qubits=max_fused_qubits,
                    )
                start = end

        gp = float(circuit.global_phase.evaluate(resolved))
        if gp != 0.0:
            if dsv.backend == "numpy":
                import numpy as np

                dsv.data *= np.exp(1j * gp)
            else:
                import math

                dsv.data.mul_(complex(math.cos(gp), math.sin(gp)))

        if checkpoint_sim is not None:
            checkpoint_sim.last_num_checkpoints = seg_count
            checkpoint_sim.last_peak_states = 1
        return dsv


def checkpointed_device_evolve(
    circuit,
    bindings=None,
    *,
    simulator=None,
    segments: int = 4,
    device: str | None = None,
    dtype: str = "complex128",
    backend: str = "auto",
    fuse: bool = True,
    max_fused_qubits: int = 3,
) -> DeviceStateVector:
    """Bridge CheckpointStatevectorSimulator with resident DeviceStateVector evolution."""
    if simulator is not None and hasattr(simulator, "config"):
        dtype = getattr(simulator.config, "dtype", dtype)
    return DeviceStateVector.evolve_checkpointed(
        circuit,
        bindings,
        checkpoint_sim=simulator,
        segments=segments,
        device=device,
        dtype=dtype,
        backend=backend,
        fuse=fuse,
        max_fused_qubits=max_fused_qubits,
    )


def apply_device_density_channel(
    rho,
    channel_name: str,
    bit_shift: int,
    prob: float,
    num_qubits: int,
    *,
    p_excited: float = 0.0,
    bit_shift_b: int | None = None,
):
    """Dispatch a density-matrix noise channel to Triton GPU kernels when active."""
    import torch

    if not _use_triton_kernel(rho, None, torch) or (torch.is_grad_enabled() and rho.requires_grad):
        return None
    dim = 1 << int(num_qubits)
    if rho.ndim not in (1, 2) or rho.numel() != dim * dim:
        return None
    was_1d = rho.ndim == 1
    rho_2d = rho.clone().reshape(dim, dim).contiguous()
    if channel_name == "depolarizing":
        from ._triton_kernels import launch_depolarizing_density_1q

        out = launch_depolarizing_density_1q(rho_2d, int(bit_shift), float(prob))
    elif channel_name == "amplitude_damping":
        from ._triton_kernels import launch_amplitude_damping_density_1q

        out = launch_amplitude_damping_density_1q(rho_2d, int(bit_shift), float(prob))
    elif channel_name == "phase_damping":
        from ._triton_kernels import launch_phase_damping_density_1q

        out = launch_phase_damping_density_1q(rho_2d, int(bit_shift), float(prob))
    elif channel_name == "generalized_amplitude_damping":
        from ._triton_kernels import launch_generalized_amplitude_damping_density_1q

        out = launch_generalized_amplitude_damping_density_1q(
            rho_2d, int(bit_shift), float(prob), float(p_excited)
        )
    elif channel_name == "depolarizing_2q" and bit_shift_b is not None:
        from ._triton_kernels import launch_depolarizing_density_2q

        out = launch_depolarizing_density_2q(rho_2d, int(bit_shift), int(bit_shift_b), float(prob))
    else:
        return None
    return out.reshape(dim * dim) if was_1d else out


def device_density_pauli_expectation(rho, paulis: str, num_qubits: int):
    """Dispatch Tr(rho P) to Triton GPU density Pauli expectation kernel when active."""
    import torch

    if (
        not _use_triton_kernel(rho, None, torch)
        or (torch.is_grad_enabled() and rho.requires_grad)
        or rho.ndim != 2
    ):
        return None
    from ._triton_kernels import launch_density_pauli_expectation

    flip = 0
    sign = 0
    y_cnt = 0
    for q, ch in enumerate(paulis):
        bit = 1 << (int(num_qubits) - 1 - q)
        if ch == "X":
            flip |= bit
        elif ch == "Y":
            flip |= bit
            sign |= bit
            y_cnt += 1
        elif ch == "Z":
            sign |= bit
    flips = torch.tensor([flip], dtype=torch.int64, device=rho.device)
    signs = torch.tensor([sign], dtype=torch.int64, device=rho.device)
    yc = torch.tensor([y_cnt], dtype=torch.int32, device=rho.device)
    vals = launch_density_pauli_expectation(rho.contiguous(), flips, signs, yc)
    return vals[0]


def device_state_overlap_gram(states):
    """Dispatch Hermitian overlap Gram matrix <psi_i|psi_j> to Triton GPU kernel when active."""
    import torch

    if not _use_triton_kernel(states, None, torch) or (
        torch.is_grad_enabled() and states.requires_grad
    ):
        return None
    from ._triton_kernels import launch_state_overlap_gram

    return launch_state_overlap_gram(states)


def device_fubini_study_gram(psi, dpsi):
    """Dispatch Fubini-Study metric tensor g_ij to Triton GPU kernel when active."""
    import torch

    if not _all_triton_eligible(torch, psi, dpsi, match_dtype=True) or (
        torch.is_grad_enabled() and (psi.requires_grad or dpsi.requires_grad)
    ):
        return None
    from ._triton_kernels import launch_fubini_study_gram

    return launch_fubini_study_gram(psi, dpsi)


def device_state_density_fidelity_batch(states, rho):
    """Dispatch batched <psi_b|rho|psi_b> fidelities to Triton GPU kernel when active."""
    import torch

    if not _all_triton_eligible(torch, states, rho, match_dtype=True) or _any_requires_grad(
        torch, states, rho
    ):
        return None
    from ._triton_kernels import launch_state_density_fidelity_batch

    return launch_state_density_fidelity_batch(states, rho)


def execute_device_gate_tape(state, arities, qubits, matrices, offsets=None):
    """Dispatch a fused 1Q/2Q/3Q/4Q gate tape to Triton GPU kernels when active."""
    import torch

    if not _all_triton_eligible(torch, state, matrices) or _any_requires_grad(
        torch, state, matrices
    ):
        return None
    from ._triton_kernels import launch_gate_tape

    return launch_gate_tape(state, arities, qubits, matrices, offsets)


def execute_device_adjoint_vjp_tape(
    state, costate, op_types, arities, qubits, inv_matrices, offsets=None
):
    """Dispatch fused reverse-mode adjoint VJP tape to Triton GPU kernels when active."""
    import torch

    if (
        not _all_triton_eligible(torch, state, costate, match_dtype=True)
        or not _all_triton_eligible(torch, state, inv_matrices)
        or _any_requires_grad(torch, state, costate, inv_matrices)
    ):
        return None
    from ._triton_kernels import launch_adjoint_vjp_tape

    return launch_adjoint_vjp_tape(state, costate, op_types, arities, qubits, inv_matrices, offsets)


def apply_device_mps_1q_site(site, matrix):
    "Dispatch 1-qubit MPS site tensor update (chi_L, 2, chi_R) to Triton GPU kernel when active."
    import torch

    if not _all_triton_eligible(torch, site, matrix) or _any_requires_grad(torch, site, matrix):
        return None
    from ._triton_kernels import launch_mps_apply_1q_site

    return launch_mps_apply_1q_site(site, matrix)


def contract_device_mps_2q_gate(left, right, matrix):
    """Dispatch fused 2-site MPS contraction + 4x4 gate to Triton GPU kernel when active."""
    import torch

    if (
        not _all_triton_eligible(torch, left, right, match_dtype=True)
        or not _all_triton_eligible(torch, left, matrix)
        or _any_requires_grad(torch, left, right, matrix)
    ):
        return None
    from ._triton_kernels import launch_mps_contract_2q_gate

    return launch_mps_contract_2q_gate(left, right, matrix)


def mps_device_transfer_left(env, site, pauli_code: int):
    """Dispatch MPS Pauli transfer-matrix contraction to Triton GPU kernel when active."""
    import torch

    if not _all_triton_eligible(torch, site, env, match_dtype=True) or (
        torch.is_grad_enabled() and (env.requires_grad or site.requires_grad)
    ):
        return None
    from ._triton_kernels import launch_mps_transfer_left

    return launch_mps_transfer_left(env, site, pauli_code)


def mps_device_transfer_right(env, site, pauli_code: int):
    "Dispatch MPS right-environment Pauli transfer contraction to Triton GPU kernel when active."
    import torch

    if not _all_triton_eligible(torch, site, env, match_dtype=True) or (
        torch.is_grad_enabled() and (env.requires_grad or site.requires_grad)
    ):
        return None
    from ._triton_kernels import launch_mps_transfer_right

    return launch_mps_transfer_right(env, site, pauli_code)


def apply_device_phase_table(state, qubits, phases):
    """Dispatch diagonal phase-table multiplication to Triton GPU kernel when active."""
    import torch

    if not _all_triton_eligible(torch, state, phases) or _any_requires_grad(torch, state, phases):
        return None
    from ._triton_kernels import launch_apply_phase_table

    return launch_apply_phase_table(state, qubits, phases)


def mps_overlap_device(sites_a, sites_b):
    """Dispatch exact MPS-MPS overlap <phi | psi> to Triton GPU kernel when active."""
    import torch

    if (
        not sites_a
        or not _all_triton_eligible(torch, sites_a[0], sites_a[1:], sites_b, match_dtype=True)
        or (
            torch.is_grad_enabled()
            and (any(s.requires_grad for s in sites_a) or any(s.requires_grad for s in sites_b))
        )
    ):
        return None
    from ._triton_kernels import launch_mps_overlap

    return launch_mps_overlap(sites_a, sites_b)


def mps_pauli_expectation_batch_device(sites, codes, starts, stops):
    """Dispatch multi-term MPS Pauli expectation batch to Triton GPU kernel when active."""
    import torch

    if (
        not sites
        or not _all_triton_eligible(torch, sites[0], sites[1:], match_dtype=True)
        or (torch.is_grad_enabled() and any(s.requires_grad for s in sites))
    ):
        return None
    from ._triton_kernels import launch_mps_pauli_expectation_batch

    return launch_mps_pauli_expectation_batch(sites, codes, starts, stops)


def mps_local_expectation_device(sites_a, sites_b, site_a: int, site_b: int, op_matrix):
    """Dispatch exact MPS local matrix element <bra | O_{wires} | ket> to Triton GPU when active."""
    import torch

    if (
        not sites_a
        or not _all_triton_eligible(torch, sites_a[0], sites_a[1:], sites_b, match_dtype=True)
        or not _all_triton_eligible(torch, sites_a[0], op_matrix)
        or _any_requires_grad(torch, sites_a, sites_b, op_matrix)
    ):
        return None
    from ._triton_kernels import launch_mps_local_expectation

    return launch_mps_local_expectation(sites_a, sites_b, site_a, site_b, op_matrix)
