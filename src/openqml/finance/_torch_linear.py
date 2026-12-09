"""Lazy Torch implicit solves with distinct eager-JVP and compiled reverse boundaries."""

import torch

from ..compute.kernel import _torch_compiling
from ._array import Ops
from ._linear import _solve, linear_solve
from ._torch_transforms import batch_solve, without_autocast


def _promote(*tensors):
    ops = Ops(*tensors)
    dtype = ops.like.dtype
    promoted = tuple(
        t.to(dtype=dtype) if isinstance(t, torch.Tensor) and t.dtype != dtype else t
        for t in tensors
    )
    return ops, promoted


class _ImplicitFactorSolve(torch.autograd.Function):
    @staticmethod
    @without_autocast
    def forward(diagonal, factors, mass, rhs, iterations, tolerance):
        ops, (diagonal, factors, mass, rhs) = _promote(diagonal, factors, mass, rhs)
        return _solve(diagonal, factors, mass, rhs, iterations, tolerance, ops)

    @staticmethod
    def setup_context(ctx, inputs, output):
        diagonal, factors, mass, rhs, ctx.iterations, ctx.tolerance = inputs
        ctx.rhs_dtype = rhs.dtype
        ctx.save_for_backward(diagonal, factors, mass, output)
        ctx.save_for_forward(diagonal, factors, mass, output)

    @staticmethod
    @without_autocast
    def backward(ctx, gradient):
        diagonal, factors, mass, solution = ctx.saved_tensors
        d_dtype, f_dtype, m_dtype, r_dtype = diagonal.dtype, factors.dtype, mass.dtype, ctx.rhs_dtype
        ops, (diagonal, factors, mass, solution, gradient) = _promote(
            diagonal, factors, mass, solution, gradient
        )
        adjoint = linear_solve(
            diagonal, factors, mass, gradient, ctx.iterations, ctx.tolerance, ops
        )
        left = torch.einsum("...rn,...nc->...rc", factors, adjoint)
        right = torch.einsum("...rn,...nc->...rc", factors, solution)
        grad_diagonal = -torch.sum(adjoint * solution, dim=-1)
        grad_mass = -torch.sum(left * right, dim=-1)
        grad_factors = -mass[..., :, None] * (
            torch.einsum("...rc,...nc->...rn", left, solution)
            + torch.einsum("...rc,...nc->...rn", right, adjoint)
        )
        return (
            grad_diagonal.to(dtype=d_dtype),
            grad_factors.to(dtype=f_dtype),
            grad_mass.to(dtype=m_dtype),
            adjoint.to(dtype=r_dtype),
            None,
            None,
        )


class _ForwardFactorSolve(_ImplicitFactorSolve):
    @staticmethod
    def vmap(info, in_dims, *args):
        return batch_solve(_ForwardFactorSolve, info, in_dims, (1, 2, 1, 2, None, None), *args)

    @staticmethod
    @without_autocast
    def jvp(ctx, d_diagonal, d_factors, d_mass, d_rhs, _iterations, _tolerance):
        diagonal, factors, mass, solution = ctx.saved_tensors
        out_dtype = solution.dtype
        ops, (diagonal, factors, mass, solution) = _promote(diagonal, factors, mass, solution)
        dtype = ops.like.dtype
        d_diagonal = torch.zeros_like(diagonal) if d_diagonal is None else d_diagonal.to(dtype=dtype)
        d_factors = torch.zeros_like(factors) if d_factors is None else d_factors.to(dtype=dtype)
        d_mass = torch.zeros_like(mass) if d_mass is None else d_mass.to(dtype=dtype)
        d_rhs = torch.zeros_like(solution) if d_rhs is None else d_rhs.to(dtype=dtype)
        projected = torch.einsum("...rn,...nc->...rc", factors, solution)
        tangent = d_diagonal[..., :, None] * solution
        tangent += torch.einsum("...rn,...rc->...nc", d_factors, mass[..., :, None] * projected)
        tangent += torch.einsum("...rn,...rc->...nc", factors, d_mass[..., :, None] * projected)
        tangent += torch.einsum(
            "...rn,...rc->...nc",
            factors,
            mass[..., :, None] * torch.einsum("...rn,...nc->...rc", d_factors, solution),
        )
        return linear_solve(
            diagonal,
            factors,
            mass,
            d_rhs - tangent,
            ctx.iterations,
            ctx.tolerance,
            ops,
        ).to(dtype=out_dtype)


class _CompiledFactorSolve(torch.autograd.Function):
    @staticmethod
    @without_autocast
    def forward(ctx, diagonal, factors, mass, rhs, iterations, tolerance):
        ops, (p_diagonal, p_factors, p_mass, p_rhs) = _promote(diagonal, factors, mass, rhs)
        output = _solve(p_diagonal, p_factors, p_mass, p_rhs, iterations, tolerance, ops)
        ctx.iterations, ctx.tolerance, ctx.rhs_dtype = iterations, tolerance, rhs.dtype
        ctx.save_for_backward(diagonal, factors, mass, output)
        return output

    backward = staticmethod(_ImplicitFactorSolve.backward)


def solve(diagonal, factors, mass, rhs, iterations, tolerance):
    boundary = _CompiledFactorSolve if _torch_compiling() else _ForwardFactorSolve
    return boundary.apply(diagonal, factors, mass, rhs, iterations, tolerance)
