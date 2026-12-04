"""Projected matrix-free Hessians for joint path losses and rebalancing."""

from ..errors import ConvergenceError
from ._array import machine_epsilon
from ._temporal import temporal


def project(value, horizon, assets, ops):
    weights = value[..., :-1].reshape(value.shape[:-1] + (horizon, assets))
    weights = weights - ops.sum(weights, keepdims=True) / assets
    return ops.cat((weights.reshape(value.shape[:-1] + (-1,)), value[..., -1:]), axis=-1)


def changes(value, horizon, assets, ops):
    weights = value[..., :-1].reshape(value.shape[:-1] + (horizon, assets))
    result = temporal(weights, ops).reshape(value.shape[:-1] + (-1,))
    return ops.cat((result, ops.xp.zeros_like(value[..., -1:])), axis=-1)


def product(diagonal, factors, mass, turnover, value, horizon, assets, ops):
    tangent = project(value, horizon, assets, ops)
    dual = ops.einsum("...rd,...d->...r", factors, tangent)
    applied = diagonal * tangent + ops.einsum("...rd,...r->...d", factors, mass * dual)
    applied = applied + turnover[..., None] * changes(tangent, horizon, assets, ops)
    return project(applied, horizon, assets, ops) + value - tangent


def cg(operator, rhs, iterations, tolerance, ops, *, capturing=False, precondition=None):
    xp = ops.xp
    tolerance = max(tolerance, 128 * machine_epsilon(rhs, ops))
    scale = ops.stop(ops.max(xp.abs(rhs), keepdims=True))
    scale = xp.where(scale > 0, scale, 1)
    target = rhs / scale
    reference = ops.norm(target)
    direction = target if precondition is None else precondition(target)
    squared = ops.sum(target * direction)
    device_loop = capturing and hasattr(xp, "while_loop")
    if device_loop:
        initial = xp.zeros_like(rhs), target.clone(), direction.clone(), squared
    else:
        initial = xp.zeros_like(rhs), target, direction, squared

    def advance(state, index):
        value, residual, direction, squared = state
        active = ops.norm(residual) > tolerance * reference
        applied = operator(direction)
        curvature = ops.sum(direction * applied)
        valid = active & (curvature > 0) & xp.isfinite(curvature)
        alpha = xp.where(valid, squared / xp.where(valid, curvature, 1), 0)
        value = value + alpha[..., None] * direction
        residual = residual - alpha[..., None] * applied
        if ops.name == "jax":
            import jax

            residual = jax.lax.cond(
                (index + 1) % 8 == 0, lambda: target - operator(value), lambda: residual
            )
        elif device_loop:
            residual = xp.cond(
                (index + 1) % 8 == 0,
                lambda: target - operator(value),
                lambda: residual.clone(),
                (),
            )
        elif (index + 1) % 8 == 0:
            residual = target - operator(value)
        next_direction = residual if precondition is None else precondition(residual)
        updated = ops.sum(residual * next_direction)
        beta = xp.where(valid, updated / xp.where(squared > 0, squared, 1), 0)
        return value, residual, next_direction + beta[..., None] * direction, updated

    if ops.name == "jax":
        import jax

        def condition(carry):
            i, state = carry
            return (i < iterations) & xp.any(ops.norm(state[1]) > tolerance * reference)

        result = jax.lax.while_loop(
            condition, lambda c: (c[0] + 1, advance(c[1], c[0])), (0, initial)
        )[1][0]
    elif device_loop:

        def condition(i, value, residual, direction, squared):
            return (i < iterations) & xp.any(ops.norm(residual) > tolerance * reference)

        def step(i, *state):
            return (i + 1, *advance(state, i))

        counter = xp.zeros((), dtype=xp.int64, device=rhs.device)
        result = xp.while_loop(condition, step, (counter, *initial))[1]
    else:
        state = initial
        for i in range(iterations):
            state = advance(state, i)
            if (
                not capturing
                and i % 8 == 7
                and bool(xp.all(ops.norm(state[1]) <= tolerance * reference))
            ):
                break
        result = state[0]
    residual = ops.norm(target - operator(result))
    valid = xp.isfinite(residual) & (residual <= tolerance * reference)
    return ops.check(
        result * scale,
        valid[..., None],
        "Path-tail Hessian solve failed its true residual; increase CG budget or precision.",
        error=ConvergenceError,
    )


def solve(diagonal, factors, mass, turnover, rhs, horizon, assets, plan, ops, *, capturing=False):
    if ops.name == "torch" and not capturing:
        from ._torch_tail import linear_solve

        return linear_solve(diagonal, factors, mass, turnover, rhs, horizon, assets, plan)

    if ops.name == "jax":
        import jax

        return jax.lax.custom_linear_solve(
            lambda x: product(diagonal, factors, mass, turnover, x, horizon, assets, ops),
            rhs,
            solve=lambda _, x: hessian_cg(
                diagonal, factors, mass, turnover, x, horizon, assets, plan, ops
            ),
            symmetric=True,
        )
    return hessian_cg(
        diagonal, factors, mass, turnover, rhs, horizon, assets, plan, ops, capturing=capturing
    )


def hessian_cg(
    diagonal, factors, mass, turnover, rhs, horizon, assets, plan, ops, *, capturing=False
):
    xp = ops.xp
    weighted = factors * xp.sqrt(xp.abs(mass))[..., :, None]
    jacobi = diagonal + ops.sum(weighted * weighted * xp.sign(mass)[..., :, None], axis=-2)
    shape = jacobi.shape[:-1] + (horizon, assets)
    degree = ops.cat(
        (
            2 * xp.ones_like(jacobi[..., : (horizon - 1) * assets]),
            xp.ones_like(jacobi[..., -assets - 1 : -1]),
        ),
        axis=-1,
    )
    portfolio = jacobi[..., :-1] + turnover[..., None] * degree
    inverse = 1 / xp.where(xp.isfinite(portfolio) & (portfolio > 0), portfolio, 1)
    inverse = inverse.reshape(shape)
    inverse_sum = ops.sum(inverse, keepdims=True)
    eta = jacobi[..., -1:]

    def precondition(value):
        weights = value[..., :-1].reshape(value.shape[:-1] + (horizon, assets))
        normal = ops.sum(weights, keepdims=True) / assets
        scaled = (weights - normal) * inverse
        scaled = scaled - inverse * (ops.sum(scaled, keepdims=True) / inverse_sum)
        threshold = value[..., -1:] / xp.where(xp.isfinite(eta) & (eta > 0), eta, 1)
        return ops.cat(((scaled + normal).reshape(value.shape[:-1] + (-1,)), threshold), axis=-1)

    def operator(x):
        return product(diagonal, factors, mass, turnover, x, horizon, assets, ops)

    return cg(
        operator,
        rhs,
        plan.cg_iterations,
        plan.tolerance,
        ops,
        capturing=capturing,
        precondition=precondition,
    )
