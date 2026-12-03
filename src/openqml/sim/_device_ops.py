"""Lazy dispatch and differentiation for OpenQML device kernels."""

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
    with torch.cuda.device(state.device):
        return (
            not torch.cuda.is_current_stream_capturing()
            and torch.cuda.get_device_capability(state.device)[0] >= 8
        )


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


@lru_cache(maxsize=1)
def _differentiable_gate():
    import torch

    from ._triton_kernels import launch_gate
    from .dense import _apply_matrix_portable, _TensorOps

    class Gate(torch.autograd.Function):
        @staticmethod
        def forward(ctx, state, matrix, wires, width):
            ctx.save_for_backward(state, matrix)
            ctx.wires, ctx.width = wires, width
            return launch_gate(state, matrix, wires, width)

        @staticmethod
        def backward(ctx, gradient):
            state, matrix = ctx.saved_tensors
            wires, width = ctx.wires, ctx.width
            ops = _TensorOps("torch", state.real)
            dx = dm = None
            if ctx.needs_input_grad[0]:
                adjoint = matrix.mH
                if torch.is_grad_enabled():
                    dx = _apply_matrix_portable(gradient, adjoint, wires, width, ops)
                else:
                    dx = launch_gate(gradient, adjoint, wires, width)
            if ctx.needs_input_grad[1]:
                dm = matrix_cotangent(state, gradient, wires, width, ops, matrix.shape)
            return dx, dm, None, None

    return Gate


def apply_device_gate(state, matrix, wires, width, torch):
    if torch.is_grad_enabled() and (state.requires_grad or matrix.requires_grad):
        return _differentiable_gate().apply(state, matrix, tuple(wires), width)
    from ._triton_kernels import launch_gate

    return launch_gate(state, matrix, wires, width)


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
            if not torch.is_grad_enabled():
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
            return state, torch.stack(values, dim=-1) if dangle else None, None

    return Diagonal


def apply_device_diagonal(state, group, bindings, ops):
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
    if ops.xp.is_grad_enabled() and (left.requires_grad or right.requires_grad):
        return _differentiable_contraction().apply(left, right, plan, ops)
    from ._triton_kernels import launch_contraction

    return launch_contraction(plan, left, right)


@lru_cache(maxsize=1)
def _differentiable_pauli():
    import torch

    from ._triton_kernels import launch_pauli_group
    from .dense import _native_pauli_plan, _TensorOps

    class PauliExpectation(torch.autograd.Function):
        @staticmethod
        def forward(ctx, state, words):
            ctx.single = isinstance(words, str)
            ctx.words = (words,) if ctx.single else words
            ctx.save_for_backward(state)
            result = launch_pauli_group(state, ctx.words)
            return result[..., 0] if ctx.single else result

        @staticmethod
        def backward(ctx, weight):
            (state,) = ctx.saved_tensors
            if ctx.single:
                weight = weight[..., None]
            if not torch.is_grad_enabled():
                return launch_pauli_group(state, ctx.words, weight), None
            ops = _TensorOps("torch", state.real)
            gradient = 0
            for i, word in enumerate(ctx.words):
                index, phase = _native_pauli_plan(word, ops)
                gradient = (
                    gradient + (2 * weight[..., i, None]) * state.index_select(-1, index) * phase
                )
            return gradient, None

    return PauliExpectation


def device_pauli_expectations(state, words):
    import torch

    from ._triton_kernels import launch_pauli_group

    if torch.is_grad_enabled() and state.requires_grad:
        return _differentiable_pauli().apply(state, words)
    if isinstance(words, str):
        return launch_pauli_group(state, (words,))[..., 0]
    return launch_pauli_group(state, words)
