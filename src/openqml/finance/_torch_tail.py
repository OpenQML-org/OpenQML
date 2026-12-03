"""Implicit Torch derivatives of path-tail roots and their Hessian solves."""

import torch

from ..compute.kernel import _torch_compiling
from ._array import Ops
from ._tail_linear import cg, changes, product, project
from ._torch_transforms import batch_solve, without_autocast


@without_autocast
def _linear_forward(diagonal, factors, mass, turnover, rhs, horizon, assets, plan, *, capturing):
    ops = Ops(diagonal)
    return cg(
        lambda x: product(diagonal, factors, mass, turnover, x, horizon, assets, ops),
        rhs,
        plan.cg_iterations,
        plan.tolerance,
        ops,
        capturing=capturing,
    )


class _Linear(torch.autograd.Function):
    @staticmethod
    def vmap(info, in_dims, *args):
        return batch_solve(_Linear, info, in_dims, *args)

    @staticmethod
    def forward(diagonal, factors, mass, turnover, rhs, horizon, assets, plan):
        return _linear_forward(
            diagonal, factors, mass, turnover, rhs, horizon, assets, plan, capturing=False
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        diagonal, factors, mass, turnover, _, ctx.horizon, ctx.assets, ctx.plan = inputs
        ctx.save_for_backward(diagonal, factors, mass, turnover, output)
        ctx.save_for_forward(diagonal, factors, mass, turnover, output)

    @staticmethod
    @without_autocast
    def backward(ctx, gradient):
        diagonal, factors, mass, turnover, output = ctx.saved_tensors
        h, n, ops = ctx.horizon, ctx.assets, Ops(diagonal)
        dual = linear_solve(diagonal, factors, mass, turnover, gradient, h, n, ctx.plan)
        left, right = project(dual, h, n, ops), project(output, h, n, ops)
        fl = torch.einsum("...rd,...d->...r", factors, left)
        fr = torch.einsum("...rd,...d->...r", factors, right)
        df = -mass[..., None] * (
            fl[..., None] * right[..., None, :] + fr[..., None] * left[..., None, :]
        )
        dt = -(left * changes(right, h, n, ops)).sum(dim=-1)
        return -left * right, df, -fl * fr, dt, dual, None, None, None

    @staticmethod
    @without_autocast
    def jvp(ctx, dd, df, dm, dt, db, _h, _n, _plan):
        diagonal, factors, mass, turnover, output = ctx.saved_tensors
        ops, h, n = Ops(diagonal), ctx.horizon, ctx.assets
        dd = torch.zeros_like(diagonal) if dd is None else dd
        df = torch.zeros_like(factors) if df is None else df
        dm = torch.zeros_like(mass) if dm is None else dm
        dt = torch.zeros_like(turnover) if dt is None else dt
        db = torch.zeros_like(output) if db is None else db
        right = project(output, h, n, ops)
        dual = torch.einsum("...rd,...d->...r", factors, right)
        variation = dd * right + dt[..., None] * changes(right, h, n, ops)
        variation = variation + torch.einsum("...rd,...r->...d", df, mass * dual)
        variation = variation + torch.einsum(
            "...rd,...r->...d",
            factors,
            dm * dual + mass * torch.einsum("...rd,...d->...r", df, right),
        )
        return linear_solve(
            diagonal,
            factors,
            mass,
            turnover,
            db - project(variation, h, n, ops),
            h,
            n,
            ctx.plan,
        )


class _CompiledLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, diagonal, factors, mass, turnover, rhs, horizon, assets, plan):
        value = _linear_forward(
            diagonal, factors, mass, turnover, rhs, horizon, assets, plan, capturing=True
        )
        ctx.horizon, ctx.assets, ctx.plan = horizon, assets, plan
        ctx.save_for_backward(diagonal, factors, mass, turnover, value)
        return value

    backward = staticmethod(_Linear.backward)


def linear_solve(diagonal, factors, mass, turnover, rhs, horizon, assets, plan):
    boundary = _CompiledLinear if _torch_compiling() else _Linear
    return boundary.apply(diagonal, factors, mass, turnover, rhs, horizon, assets, plan)


class _Root(torch.autograd.Function):
    @staticmethod
    def vmap(info, in_dims, *args):
        return batch_solve(_Root, info, in_dims, *args)

    @staticmethod
    @without_autocast
    def forward(plan, *parameters):
        from .tail import _newton

        return _newton(parameters, plan, Ops(parameters[0]))

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.plan = inputs[0]
        ctx.save_for_backward(*inputs[1:], output)
        ctx.save_for_forward(*inputs[1:], output)

    @staticmethod
    @without_autocast
    def backward(ctx, gradient):
        from .tail import _geometry, _stationarity

        *parameters, output = ctx.saved_tensors
        ops = Ops(parameters[0])
        h, n = parameters[0].shape[-2:]
        with torch.enable_grad():
            diagonal, factors, mass = _geometry(output, parameters, ctx.plan, ops)
            dual = linear_solve(diagonal, factors, mass, parameters[5], gradient, h, n, ctx.plan)
            _, pullback = torch.func.vjp(
                lambda *p: _stationarity(output, p, ctx.plan, ops), *parameters
            )
            derivatives = pullback(-dual)
        return None, *derivatives

    @staticmethod
    @without_autocast
    def jvp(ctx, _plan, *tangents):
        from .tail import _geometry, _stationarity_tangent

        *parameters, output = ctx.saved_tensors
        tangents = tuple(
            torch.zeros_like(x) if dx is None else dx
            for x, dx in zip(parameters, tangents, strict=True)
        )
        ops, (h, n) = Ops(parameters[0]), parameters[0].shape[-2:]
        variation = _stationarity_tangent(output, parameters, tangents, ctx.plan, ops)
        diagonal, factors, mass = _geometry(output, parameters, ctx.plan, ops)
        return linear_solve(diagonal, factors, mass, parameters[5], -variation, h, n, ctx.plan)


class _CompiledRoot(torch.autograd.Function):
    @staticmethod
    @without_autocast
    def forward(ctx, plan, *parameters):
        from .tail import _newton

        output = _newton(parameters, plan, Ops(parameters[0]), capturing=True)
        ctx.plan = plan
        ctx.save_for_backward(*parameters, output)
        return output

    backward = staticmethod(_Root.backward)


def root(parameters, plan):
    boundary = _CompiledRoot if _torch_compiling() else _Root
    return boundary.apply(plan, *parameters)
