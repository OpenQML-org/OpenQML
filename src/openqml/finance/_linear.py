"""Matrix-free SPD solves with implicit Torch/JAX derivatives."""

import numpy as np

from ..compute.kernel import _torch_capturing, _torch_compiling
from ..errors import ConvergenceError
from ._array import machine_epsilon


def matmat(diagonal, factors, mass, value, ops):
    projected = ops.matmul(factors, value)
    return diagonal[..., :, None] * value + ops.matmul(
        factors.swapaxes(-1, -2), mass[..., :, None] * projected
    )


def _woodbury(diagonal, factors, mass, rhs, ops):
    """Use the orthogonal factor of [B.T; I] for a whitened low-rank update."""
    rank, assets = factors.shape[-2:]
    diagonal = ops.check(
        diagonal,
        ops.xp.isfinite(diagonal) & (diagonal > 0),
        "Factor solve requires a finite positive diagonal.",
        error=ConvergenceError,
    )
    inverse_root = 1 / ops.xp.sqrt(diagonal)
    scaled = (factors * ops.xp.sqrt(ops.xp.abs(mass))[..., :, None]) * inverse_root[..., None, :]
    eye = ops.broadcast(ops.array(np.eye(rank)), scaled.shape[:-2] + (rank, rank))
    orthogonal, _ = ops.xp.linalg.qr(ops.cat((scaled.swapaxes(-1, -2), eye), axis=-2))
    basis = orthogonal[..., :assets, :]
    tail = orthogonal[..., assets:, :]
    # The lower QR block is R^-1. Its signed downdate preserves the same
    # matrix equation on either side of zero scenario mass.
    adjustment = ops.xp.where(mass < 0, -2, 0)[..., :, None] * tail
    signed_core = eye + ops.matmul(tail.swapaxes(-1, -2), adjustment)
    solve = ops.kernel.factorized_solve(signed_core, xp=ops.xp, backend=ops.name)

    def apply(value):
        direct = inverse_root[..., :, None] * value
        projected = ops.matmul(basis, solve(ops.matmul(basis.swapaxes(-1, -2), direct)))
        return inverse_root[..., :, None] * (direct - projected)

    result = apply(rhs)
    # Reuse the small factor system for a residual correction after the
    # subtraction in Woodbury, improving cancellation-sensitive float32 cases.
    return result + apply(rhs - matmat(diagonal, factors, mass, result, ops))


def _solve(diagonal, factors, mass, rhs, iterations, tolerance, ops, *, return_info=False):
    rank, assets = factors.shape[-2:]
    if rank == 0:
        result = rhs / diagonal[..., :, None]
    elif rank <= 64 and 4 * rank <= assets:
        result = _woodbury(diagonal, factors, mass, rhs, ops)
    else:
        result = _pcg(diagonal, factors, mass, rhs, iterations, tolerance, ops)
    eps = machine_epsilon(rhs, ops)
    residual = ops.norm(rhs - matmat(diagonal, factors, mass, result, ops), axis=-2)
    reference = ops.norm(rhs, axis=-2)
    limit = max(tolerance, 8 * eps) * reference
    if rank:
        magnitudes = ops.xp.abs(factors)
        weighted_rows = ops.xp.abs(mass) * ops.sum(magnitudes)
        row_sums = ops.xp.abs(diagonal) + ops.sum(magnitudes * weighted_rows[..., :, None], axis=-2)
        operator_bound = ops.max(row_sums)
        roundoff = (4 * eps) * operator_bound[..., None] * ops.norm(result, axis=-2)
        limit = ops.xp.maximum(limit, ops.xp.minimum(roundoff, eps**0.5 * reference))
    valid = ops.xp.isfinite(residual) & ops.xp.isfinite(limit) & (residual <= limit)
    if return_info:
        return ops.xp.where(valid[..., None, :], result, float("nan")), valid
    return ops.check(
        result,
        valid[..., None, :],
        f"Factor solve failed its true residual with iteration budget {iterations} "
        f"and relative tolerance {tolerance:g}.",
        error=ConvergenceError,
    )


def _pcg(diagonal, factors, mass, rhs, iterations, tolerance, ops):
    xp = ops.xp
    rhs_scale = ops.stop(ops.max(xp.abs(rhs), axis=-2, keepdims=True))
    rhs_scale = xp.where(rhs_scale > 0, rhs_scale, 1)
    rhs = rhs / rhs_scale
    eps = machine_epsilon(rhs, ops)
    # Leave room for rounding when the normalized solution is scaled back
    # and its residual is recomputed in the caller's units.
    tolerance = max(0.5 * tolerance, 4 * eps)
    weighted = factors * xp.sqrt(xp.abs(mass))[..., :, None]
    preconditioner = diagonal + ops.sum(weighted * weighted * xp.sign(mass)[..., :, None], axis=-2)
    preconditioner = ops.check(
        preconditioner,
        xp.isfinite(preconditioner) & (preconditioner > 0),
        "Factor solve requires a finite positive preconditioner.",
        error=ConvergenceError,
    )
    zero = xp.zeros_like(rhs)
    z = rhs / preconditioner[..., :, None]
    scale = ops.norm(rhs, axis=-2)
    rz = ops.sum(rhs * z, axis=-2)
    initial = (zero, rhs, z, rz, xp.isfinite(rz) & (rz >= 0))

    def step(state, index):
        x, residual, direction, product, healthy = state
        active = (ops.norm(residual, axis=-2) > tolerance * scale) & healthy
        applied = matmat(diagonal, factors, mass, direction, ops)
        denominator = ops.sum(direction * applied, axis=-2)
        valid = xp.isfinite(denominator) & (denominator > 0) & xp.isfinite(product) & (product >= 0)
        healthy = healthy & (~active | valid)
        active = active & valid
        alpha = xp.where(active, product / xp.where(active, denominator, 1), 0)
        x = x + direction * alpha[..., None, :]
        residual = residual - applied * alpha[..., None, :]
        if ops.name == "jax":
            import jax

            residual = jax.lax.cond(
                (index + 1) % 8 == 0,
                lambda: rhs - matmat(diagonal, factors, mass, x, ops),
                lambda: residual,
            )
        elif ops.name != "torch" or not _torch_compiling():
            if (index + 1) % 8 == 0:
                residual = rhs - matmat(diagonal, factors, mass, x, ops)
        z = residual / preconditioner[..., :, None]
        next_product = ops.sum(residual * z, axis=-2)
        beta = xp.where(active, next_product / xp.where(product != 0, product, 1), 0)
        return x, residual, z + direction * beta[..., None, :], next_product, healthy

    if ops.name == "jax":
        import jax

        def condition(carry):
            index, state = carry
            return (index < iterations) & xp.any(
                (ops.norm(state[1], axis=-2) > tolerance * scale) & state[4]
            )

        result = jax.lax.while_loop(
            condition, lambda c: (c[0] + 1, step(c[1], c[0])), (0, initial)
        )[1][0]
        return result * rhs_scale
    if ops.name == "torch" and hasattr(xp, "while_loop") and _torch_compiling():

        def condition(index, x, residual, direction, product, healthy):
            return (index < iterations) & xp.any(
                (ops.norm(residual, axis=-2) > tolerance * scale) & healthy
            )

        def advance(index, x, residual, direction, product, healthy):
            return (index + 1, *step((x, residual, direction, product, healthy), index))

        counter = xp.zeros((), dtype=xp.int64, device=rhs.device)
        return xp.while_loop(condition, advance, (counter, *initial))[1] * rhs_scale
    state = initial
    capturing = ops.name == "torch" and _torch_capturing(rhs)
    for i in range(iterations):
        state = step(state, i)
        if i % 8 == 7 and not capturing:
            if bool(xp.all(ops.norm(state[1], axis=-2) <= tolerance * scale)):
                break
    return state[0] * rhs_scale


def linear_solve(diagonal, factors, mass, rhs, iterations, tolerance, ops):
    if ops.name == "torch":
        from ._torch_linear import solve

        return solve(diagonal, factors, mass, rhs, iterations, tolerance)
    if ops.name == "jax":
        import jax

        def solve(_, value):
            return _solve(
                diagonal, factors, mass, value, iterations, tolerance, ops, return_info=True
            )

        result = jax.lax.custom_linear_solve(
            lambda value: matmat(diagonal, factors, mass, value, ops),
            rhs,
            solve=lambda operator, value: solve(operator, value)[0],
            symmetric=True,
        )
        return ops.check(
            result,
            ops.xp.isfinite(result),
            f"Factor solve failed its true residual with iteration budget {iterations} "
            f"and relative tolerance {tolerance:g}.",
            error=ConvergenceError,
        )
    return _solve(diagonal, factors, mass, rhs, iterations, tolerance, ops)
