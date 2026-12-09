"""Torch implicit horizon solves without an optimization-iteration tape."""

import torch

from ..compute.kernel import _torch_compiling
from ._array import Ops
from ._temporal import _cg, hessian, project, temporal
from ._temporal import solve as native_solve
from ._torch_transforms import batch_solve, without_autocast


def _promote(*tensors):
    ops = Ops(*tensors)
    dtype = ops.like.dtype
    promoted = tuple(
        t.to(dtype=dtype) if isinstance(t, torch.Tensor) and t.dtype != dtype else t
        for t in tensors
    )
    return ops, promoted


@without_autocast
def _implicit_backward(inputs, gradient, iterations, tolerance, *, compiled, rhs_dtype=None):
    diagonal, factors, mass, turnover, free, solution = inputs
    d_dtype, f_dtype, m_dtype, t_dtype = diagonal.dtype, factors.dtype, mass.dtype, turnover.dtype
    r_dtype = solution.dtype if rhs_dtype is None else rhs_dtype
    ops, (diagonal, factors, mass, turnover, free, solution, gradient) = _promote(
        diagonal, factors, mass, turnover, free, solution, gradient
    )
    if compiled:
        dual = _CompiledTemporal.apply(
            diagonal, factors, mass, turnover, free, gradient, iterations, tolerance
        )
    else:
        dual = native_solve(
            diagonal,
            factors,
            mass,
            turnover,
            free,
            gradient,
            iterations,
            tolerance,
            ops,
        )
    left, right = project(dual, free, ops), project(solution, free, ops)
    fl = torch.einsum("...hrn,...hn->...hr", factors, left)
    fr = torch.einsum("...hrn,...hn->...hr", factors, right)
    grad_factors = -mass[..., None] * (
        fl[..., None] * right[..., None, :] + fr[..., None] * left[..., None, :]
    )
    grad_turnover = -(left * temporal(right, ops)).sum(dim=(-2, -1))
    return (
        (-left * right).to(dtype=d_dtype),
        grad_factors.to(dtype=f_dtype),
        (-fl * fr).to(dtype=m_dtype),
        grad_turnover.to(dtype=t_dtype),
        None,
        dual.to(dtype=r_dtype),
        None,
        None,
    )


class _TemporalSolve(torch.autograd.Function):
    @staticmethod
    @without_autocast
    def forward(diagonal, factors, mass, turnover, free, rhs, iterations, tolerance):
        ops, (diagonal, factors, mass, turnover, free, rhs) = _promote(
            diagonal, factors, mass, turnover, free, rhs
        )
        return _cg(diagonal, factors, mass, turnover, free, rhs, iterations, tolerance, ops)

    @staticmethod
    def setup_context(ctx, inputs, output):
        diagonal, factors, mass, turnover, free, rhs, ctx.iterations, ctx.tolerance = inputs
        ctx.rhs_dtype = rhs.dtype
        ctx.save_for_backward(diagonal, factors, mass, turnover, free, output)
        ctx.save_for_forward(diagonal, factors, mass, turnover, free, output)

    @staticmethod
    def backward(ctx, gradient):
        return _implicit_backward(
            ctx.saved_tensors,
            gradient,
            ctx.iterations,
            ctx.tolerance,
            compiled=False,
            rhs_dtype=ctx.rhs_dtype,
        )


class _ForwardTemporal(_TemporalSolve):
    @staticmethod
    def vmap(info, in_dims, *args):
        return batch_solve(_ForwardTemporal, info, in_dims, (2, 3, 2, 0, 2, 2, None, None), *args)

    @staticmethod
    @without_autocast
    def jvp(ctx, d_diagonal, d_factors, d_mass, d_turnover, _free, d_rhs, _iterations, _tolerance):
        diagonal, factors, mass, turnover, free, solution = ctx.saved_tensors
        out_dtype = solution.dtype
        ops, (diagonal, factors, mass, turnover, free, solution) = _promote(
            diagonal, factors, mass, turnover, free, solution
        )
        dtype = ops.like.dtype
        right = project(solution, free, ops)
        d_rhs = torch.zeros_like(solution) if d_rhs is None else d_rhs.to(dtype=dtype)
        d_diagonal = torch.zeros_like(diagonal) if d_diagonal is None else d_diagonal.to(dtype=dtype)
        d_factors = torch.zeros_like(factors) if d_factors is None else d_factors.to(dtype=dtype)
        d_mass = torch.zeros_like(mass) if d_mass is None else d_mass.to(dtype=dtype)
        d_turnover = torch.zeros_like(turnover) if d_turnover is None else d_turnover.to(dtype=dtype)
        tangent = hessian(d_diagonal, factors, d_mass, d_turnover, right, ops)
        tangent = tangent + torch.einsum(
            "...hrn,...hr->...hn",
            d_factors,
            mass * torch.einsum("...hrn,...hn->...hr", factors, right),
        )
        tangent = tangent + torch.einsum(
            "...hrn,...hr->...hn",
            factors,
            mass * torch.einsum("...hrn,...hn->...hr", d_factors, right),
        )
        return native_solve(
            diagonal,
            factors,
            mass,
            turnover,
            free,
            d_rhs - project(tangent, free, ops),
            ctx.iterations,
            ctx.tolerance,
            ops,
        ).to(dtype=out_dtype)


class _CompiledTemporal(torch.autograd.Function):
    @staticmethod
    @without_autocast
    def forward(ctx, diagonal, factors, mass, turnover, free, rhs, iterations, tolerance):
        ops, (p_diagonal, p_factors, p_mass, p_turnover, p_free, p_rhs) = _promote(
            diagonal, factors, mass, turnover, free, rhs
        )
        output = _cg(
            p_diagonal,
            p_factors,
            p_mass,
            p_turnover,
            p_free,
            p_rhs,
            iterations,
            tolerance,
            ops,
            capturing=True,
        )
        ctx.iterations, ctx.tolerance, ctx.rhs_dtype = iterations, tolerance, rhs.dtype
        ctx.save_for_backward(diagonal, factors, mass, turnover, free, output)
        return output

    @staticmethod
    def backward(ctx, gradient):
        return _implicit_backward(
            ctx.saved_tensors,
            gradient,
            ctx.iterations,
            ctx.tolerance,
            compiled=True,
            rhs_dtype=ctx.rhs_dtype,
        )


def solve(diagonal, factors, mass, turnover, free, rhs, iterations, tolerance):
    boundary = _CompiledTemporal if _torch_compiling() else _ForwardTemporal
    return boundary.apply(diagonal, factors, mass, turnover, free, rhs, iterations, tolerance)
