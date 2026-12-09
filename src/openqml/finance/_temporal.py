"""Matrix-free constrained horizon Hessians and implicit temporal solves."""

from ..compute.kernel import _torch_compiling
from ..errors import ConvergenceError
from ._array import machine_epsilon


def temporal(value, ops):
    zero = ops.xp.zeros_like(value[..., :1, :])
    difference = value - ops.cat((zero, value[..., :-1, :]), axis=-2)
    return difference - ops.cat((difference[..., 1:, :], zero), axis=-2)


def hessian(diagonal, factors, mass, turnover, value, ops):
    dual = ops.einsum("...hrn,...hn->...hr", factors, value)
    return (
        diagonal * value
        + ops.einsum("...hrn,...hr->...hn", factors, mass * dual)
        + turnover[..., None, None] * temporal(value, ops)
    )


def project(value, free, ops):
    count = ops.sum(free, keepdims=True)
    average = ops.sum(free * value, keepdims=True) / ops.xp.where(count > 0, count, 1)
    return free * (value - average)


def product(diagonal, factors, mass, turnover, free, value, ops):
    tangent = project(value, free, ops)
    return (
        project(hessian(diagonal, factors, mass, turnover, tangent, ops), free, ops)
        + value
        - tangent
    )


def _precondition(residual, free, inverse, inverse_mass, ops):
    """Invert the diagonal in the budget tangent space."""
    tangent = project(residual, free, ops)
    center = ops.sum(inverse * tangent, keepdims=True) / ops.xp.where(
        inverse_mass > 0, inverse_mass, 1
    )
    return inverse * (tangent - center) + (residual - tangent)


def _cg(
    diagonal, factors, mass, turnover, free, rhs, iterations, tolerance, ops, *, capturing=False
):
    xp = ops.xp
    eps = machine_epsilon(rhs, ops)
    tolerance = max(tolerance, 16 * eps)
    scale = ops.stop(ops.max(xp.abs(rhs), axis=(-2, -1), keepdims=True))
    scale = xp.where(scale > 0, scale, 1)
    target = rhs / scale
    reference = ops.norm(target, axis=(-2, -1))
    time_diagonal = 2 * xp.ones_like(diagonal[..., :-1, :])
    time_diagonal = ops.cat((time_diagonal, xp.ones_like(diagonal[..., -1:, :])), axis=-2)
    weighted = factors * xp.sqrt(xp.abs(mass))[..., None]
    jacobi = (
        diagonal
        + ops.sum(weighted * weighted * xp.sign(mass)[..., None], axis=-2)
        + turnover[..., None, None] * time_diagonal
    )
    inverse = free / xp.where(xp.isfinite(jacobi) & (jacobi > 0), jacobi, 1)
    inverse_mass = ops.sum(inverse, keepdims=True)

    direction = _precondition(target, free, inverse, inverse_mass, ops)
    rz = ops.sum(target * direction, axis=(-2, -1))
    residual = target.clone() if ops.name == "torch" else target
    initial = xp.zeros_like(target), residual, direction, rz, xp.isfinite(rz) & (rz >= 0)

    def advance(state, index):
        value, residual, direction, rz, healthy = state
        active = (ops.norm(residual, axis=(-2, -1)) > tolerance * reference) & healthy
        applied = product(diagonal, factors, mass, turnover, free, direction, ops)
        curvature = ops.sum(direction * applied, axis=(-2, -1))
        valid = xp.isfinite(curvature) & (curvature > 0) & xp.isfinite(rz) & (rz >= 0)
        healthy = healthy & (~active | valid)
        active = active & valid
        alpha = xp.where(active, rz / xp.where(active, curvature, 1), 0)
        value = value + alpha[..., None, None] * direction
        residual = residual - alpha[..., None, None] * applied
        periodic = (index + 1) % 16 == 0
        if isinstance(index, int):
            if periodic:
                residual = target - product(diagonal, factors, mass, turnover, free, value, ops)
            keep = active & (not periodic)
        else:
            refresh = periodic | (
                active & (ops.norm(residual, axis=(-2, -1)) <= tolerance * reference)
            )

            def refreshed():
                exact = target - product(diagonal, factors, mass, turnover, free, value, ops)
                return xp.where(refresh[..., None, None], exact, residual)

            if ops.name == "jax":
                import jax

                residual = jax.lax.cond(xp.any(refresh), refreshed, lambda: residual)
            else:
                residual = xp.cond(xp.any(refresh), refreshed, lambda: residual.clone(), ())
            keep = active & ~refresh
        z = _precondition(residual, free, inverse, inverse_mass, ops)
        updated = ops.sum(residual * z, axis=(-2, -1))
        beta = xp.where(keep, updated / xp.where(rz > 0, rz, 1), 0)
        direction = z + beta[..., None, None] * direction
        return value, residual, direction, updated, healthy

    if ops.name == "jax":
        import jax

        def condition(carry):
            i, state = carry
            return (i < iterations) & xp.any(
                (ops.norm(state[1], axis=(-2, -1)) > tolerance * reference) & state[-1]
            )

        value = jax.lax.while_loop(
            condition, lambda c: (c[0] + 1, advance(c[1], c[0])), (0, initial)
        )[1][0]
    elif ops.name == "torch" and _torch_compiling() and hasattr(xp, "while_loop"):

        def condition(i, value, residual, direction, squared, healthy):
            return (i < iterations) & xp.any(
                (ops.norm(residual, axis=(-2, -1)) > tolerance * reference) & healthy
            )

        def step(i, *state):
            return (i + 1, *advance(state, i))

        counter = xp.zeros((), dtype=xp.int64, device=rhs.device)
        value = xp.while_loop(condition, step, (counter, *initial))[1]
    else:
        state = initial
        for i in range(iterations):
            state = advance(state, i)
            if i % 16 == 15 and not capturing and not (ops.name == "torch" and _torch_compiling()):
                if bool(xp.all(ops.norm(state[1], axis=(-2, -1)) <= tolerance * reference)):
                    break
        value = state[0]
    residual = ops.norm(
        target - product(diagonal, factors, mass, turnover, free, value, ops), axis=(-2, -1)
    )
    limit = tolerance * reference
    magnitudes = xp.abs(factors)
    weighted_rows = xp.abs(mass) * ops.sum(magnitudes)
    row_sums = (
        xp.abs(diagonal)
        + ops.sum(magnitudes * weighted_rows[..., None], axis=-2)
        + 4 * xp.abs(turnover)[..., None, None]
    )
    operator_bound = ops.max(row_sums, axis=(-2, -1))
    roundoff = (16 * eps) * operator_bound * ops.norm(value, axis=(-2, -1))
    limit = xp.maximum(limit, xp.minimum(roundoff, eps**0.5 * reference))
    valid = xp.isfinite(residual) & xp.isfinite(limit) & (residual <= limit)
    result = value * scale
    return ops.check(
        result,
        valid[..., None, None],
        "Temporal solve failed its true residual; increase cg_iterations or precision.",
        error=ConvergenceError,
    )


def solve(diagonal, factors, mass, turnover, free, rhs, iterations, tolerance, ops):
    if ops.name == "torch":
        from ._torch_temporal import solve as torch_solve

        return torch_solve(diagonal, factors, mass, turnover, free, rhs, iterations, tolerance)
    if ops.name == "jax":
        import jax

        value = jax.lax.custom_linear_solve(
            lambda x: product(diagonal, factors, mass, turnover, free, x, ops),
            rhs,
            solve=lambda _, x: _cg(
                diagonal, factors, mass, turnover, free, x, iterations, tolerance, ops
            ),
            symmetric=True,
        )
        return ops.check(
            value,
            ops.xp.isfinite(value),
            "Temporal solve failed its true residual; increase cg_iterations or precision.",
            error=ConvergenceError,
        )
    return _cg(diagonal, factors, mass, turnover, free, rhs, iterations, tolerance, ops)
