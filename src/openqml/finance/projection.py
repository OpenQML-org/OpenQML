"""Exact sorted-breakpoint proximal maps for capped, cost-aware portfolios."""

from ..errors import ConvergenceError, ValidationError
from ._array import Ops, admission, machine_epsilon, rows


def _prox(values, center, caps, penalty, budget, ops):
    """Solve .5||w-v||² + sum(a*|w-c|), 0<=w<=caps, sum(w)=budget.

    Clipped soft-thresholding is a sum of two bounded ramps per asset. Sorting
    their four breakpoints finds the equality multiplier in O(N log N) work
    and linear space; no iterative bisection or asset-by-asset active set.
    """
    xp = ops.xp
    center = ops.clip(center, 0, caps)
    zero_center = (ops.max(center) == 0)[..., None]
    # With a zero reference, a common linear fee is constant on the funded
    # simplex. Remove it before forming scores and eliminate the L1 kink.
    linear_fee = penalty - ops.min(penalty, keepdims=True)
    values = xp.where(zero_center, values - linear_fee, values)
    penalty = xp.where(zero_center, 0, penalty)
    # A capacity-weighted quantile bounds the optimal multiplier around a
    # represented input score. Clip only scores guaranteed to saturate. This
    # preserves unit-scale breakpoints even with very large common offsets.
    order = ops.argsort(-values)
    capacity = ops.cumsum(ops.gather(caps, order))
    crossed = capacity >= budget[..., None]
    index = (
        xp.argmax(crossed.to(xp.int64), dim=-1)
        if ops.name == "torch"
        else xp.argmax(crossed, axis=-1)
    )
    pivot = ops.gather(ops.gather(values, order), index[..., None])
    bound = ops.max(caps, keepdims=True) + 2 * ops.max(penalty, keepdims=True)
    half = values * 0.5 - pivot * 0.5
    values = xp.minimum(xp.maximum(half, -bound * 0.5), bound * 0.5) * 2
    heights = ops.cat((center, caps - center), axis=-1)
    ends = ops.cat((values + penalty, values - penalty - center), axis=-1)
    starts = ends - heights
    knots = ops.cat((starts, ends), axis=-1)
    changes = ops.cat((-xp.ones_like(starts), xp.ones_like(ends)), axis=-1)
    order = ops.argsort(knots)
    knots, changes = ops.gather(knots, order), ops.gather(changes, order)
    active = -ops.cumsum(changes)[..., :-1]
    steps = xp.where(active > 0, knots[..., 1:], 0) - xp.where(active > 0, knots[..., :-1], 0)
    # Integrate backwards from zero funded mass. The run across a flat
    # interval contributes zero even when its endpoints are far apart.
    remaining = xp.flip(ops.cumsum(xp.flip(active * steps, (-1,))), (-1,))
    at_knot = ops.cat((remaining, xp.zeros_like(knots[..., :1])), axis=-1)
    reached = at_knot <= budget[..., None]
    count = (
        xp.argmax(reached.to(xp.int64), dim=-1)
        if ops.name == "torch"
        else xp.argmax(reached, axis=-1)
    )
    previous = ops.clip(count - 1, 0, knots.shape[-1] - 1)
    previous = previous.to(xp.int64) if ops.name == "torch" else previous.astype("int32")
    rate = ops.gather(active, previous[..., None])[..., 0]
    mass = ops.gather(at_knot, count[..., None])[..., 0]
    endpoint = ops.gather(knots, count[..., None])[..., 0]
    delta = xp.where((count > 0) & (rate > 0), (budget - mass) / xp.where(rate > 0, rate, 1), 0)
    ramps = ops.clip((ends - endpoint[..., None]) + delta[..., None], 0, heights)
    result = ramps[..., : values.shape[-1]] + ramps[..., values.shape[-1] :]
    result = xp.where((budget <= 0)[..., None], 0, result)
    return xp.where((budget >= ops.sum(caps))[..., None], caps, result)


def cost_aware_projection(values, *, previous=None, caps=1, penalty=0, budget=1, max_memory_mb=256):
    ops = Ops(values, previous, caps, penalty, budget)
    values = ops.real(values)
    if values.ndim < 1 or values.shape[-1] < 1:
        raise ValidationError("Portfolio vectors require a nonempty asset axis.")
    previous = ops.real(0 if previous is None else previous)
    caps, penalty, budget = (ops.real(v) for v in (caps, penalty, budget))
    shape = ops.broadcast_shape(values.shape, previous.shape, caps.shape, penalty.shape)
    prefix = ops.broadcast_shape(shape[:-1], budget.shape)
    shape = prefix + (shape[-1],)
    admission(40 * rows(shape), max_memory_mb)
    values, previous, caps, penalty = (
        ops.broadcast(v, shape) for v in (values, previous, caps, penalty)
    )
    budget = ops.broadcast(budget, prefix)
    caps = ops.check(caps, caps >= 0, "Position caps must be nonnegative.")
    penalty = ops.check(penalty, penalty >= 0, "Trading penalties must be nonnegative.")
    eps = machine_epsilon(values, ops)
    capacity = ops.sum(caps)
    budget = ops.check(
        budget,
        (budget >= 0) & (budget <= capacity + 8 * eps * values.shape[-1]),
        "Portfolio budget exceeds available position capacity.",
    )
    target = ops.xp.minimum(budget, capacity)
    result = _prox(values, previous, caps, penalty, target, ops)
    center = ops.clip(previous, 0, caps)
    for _ in range(2):
        free = (result > 0) & (result < caps) & ((penalty == 0) | (result != center))
        free = free.to(result.dtype) if ops.name == "torch" else free.astype(result.dtype)
        count = ops.sum(free)
        correction = (ops.sum(result) - target) / ops.xp.where(count > 0, count, 1)
        result = ops.clip(result - correction[..., None] * free, 0, caps)
    valid = ops.xp.isfinite(ops.sum(result)) & (
        ops.xp.abs(ops.sum(result) - target) <= 64 * eps * ops.xp.abs(target)
    )
    offset = values - center
    no_trade = (ops.sum(center) == target) & (ops.max(offset - penalty) < ops.min(offset + penalty))
    result = ops.xp.where(no_trade[..., None], center, result)
    return ops.check(
        result,
        valid[..., None],
        "Projection exceeded its funding tolerance; increase numeric precision.",
        error=ConvergenceError,
    )
