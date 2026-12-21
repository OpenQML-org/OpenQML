"""Streaming autoregression with explicit quantum carries and caller RNG state."""

from contextlib import nullcontext

import numpy as np

from .._random import resolve_seed
from ..compute.kernel import memory_budget
from ..errors import ResourceError, ValidationError
from ..ir.core import integer
from ..sim.dense import _TensorOps
from .channels import _checked
from .generative import shifted_tokens


def detach_quantum_state(state, *, backend="torch"):
    if backend not in {"torch", "jax", "numpy"}:
        raise ValidationError("Unknown state backend.")
    if state is None:
        return None
    if isinstance(state, dict):
        return {name: detach_quantum_state(value, backend=backend) for name, value in state.items()}
    if isinstance(state, tuple):
        return tuple(detach_quantum_state(value, backend=backend) for value in state)
    if isinstance(state, list):
        return [detach_quantum_state(value, backend=backend) for value in state]
    if backend == "torch":
        return state.detach()
    if backend == "jax":
        import jax

        return jax.lax.stop_gradient(state)
    return np.array(state, copy=True)


def sample_tokens(
    predict,
    classes,
    steps,
    *,
    batch_size=1,
    prompt=None,
    backend="numpy",
    like=None,
    seed: int | None = None,
    key=None,
    max_memory_mb=256,
):
    seed = resolve_seed(seed)
    classes, steps = integer(classes, "classes", 2), integer(steps, "steps", 1)
    batch_size = integer(batch_size, "batch_size", 1)
    ops = _TensorOps(backend, like)
    xp = ops.xp
    if prompt is not None:
        prompt = ops.kernel.asarray(prompt, xp=xp, backend=backend, device=ops.device)
        if prompt.ndim != 2 or min(prompt.shape) < 1:
            raise ValidationError("Prompt requires nonempty token IDs[B,T].")
        batch_size = prompt.shape[0]
    if 16 * batch_size * (steps + classes) > memory_budget(max_memory_mb) * 2**20:
        raise ResourceError("Autoregressive output/features exceed max_memory_mb.")
    if backend == "jax" and key is None:
        raise ValidationError("JAX sampling requires an explicit random key.")
    if backend == "torch":
        generator = xp.Generator(device=ops.device).manual_seed(integer(seed, "seed", 0))
    elif backend == "numpy":
        generator = np.random.default_rng(integer(seed, "seed", 0))

    def features(ids):
        vocabulary = (
            xp.arange(classes, device=ops.device) if backend == "torch" else xp.arange(classes)
        )
        result = (
            (ids[..., None] == vocabulary).to(ops.real_dtype)
            if backend == "torch"
            else (ids[..., None] == vocabulary).astype(ops.real_dtype)
        )
        return result[:, None, :]

    def draw(probability, random_key):
        if probability.shape != (batch_size, 1, classes):
            raise ValidationError("Streaming predictor must return probabilities[B,1,K].")
        if "float" not in str(probability.dtype):
            raise ValidationError("Sampling probabilities require a real floating dtype.")
        precision = xp.finfo(probability.dtype).eps
        p = ops.array(probability[:, 0], real_value=True)
        finite = (
            xp.all(xp.isfinite(p) & (p >= 0), dim=-1)
            if backend == "torch"
            else xp.all(xp.isfinite(p) & (p >= 0), axis=-1)
        )
        total = p.sum(dim=-1) if backend == "torch" else p.sum(axis=-1)
        normalized = finite & (xp.abs(total - 1) <= max(1e-4, precision))
        checked = _checked(
            p,
            normalized[..., None],
            ops,
            "Sampling requires finite normalized nonnegative probabilities.",
        )
        if backend == "torch":
            return xp.multinomial(checked, 1, generator=generator)[:, 0]
        if backend == "numpy":
            return np.asarray([generator.choice(classes, p=row / row.sum()) for row in checked])
        import jax

        selected = jax.random.categorical(random_key, xp.log(checked), axis=-1)
        return xp.where(normalized, selected, -1)

    manager = xp.no_grad() if backend == "torch" else nullcontext()
    with manager:
        state = None
        initial = ops.array(np.zeros((batch_size, 1, classes)), real_value=True)
        if prompt is not None:
            _, state = predict(
                shifted_tokens(
                    prompt, classes, backend=backend, like=like, max_memory_mb=max_memory_mb
                ),
                state,
            )
            initial = features(prompt[:, -1])
        if backend == "jax":
            import jax

            keys = jax.random.split(key, steps)
            probability, state = predict(initial, state)
            first = draw(probability, keys[0])

            def advance(carry, rng):
                last, state = carry
                probability, state = predict(features(last), state)
                token = draw(probability, rng)
                return (token, state), token

            (_, state), remaining = jax.lax.scan(advance, (first, state), keys[1:])
            return xp.concatenate((first[:, None], remaining.swapaxes(0, 1)), axis=1), state
        output = []
        for _ in range(steps):
            probability, state = predict(initial, state)
            token = draw(probability, None)
            output.append(token)
            initial = features(token)
        return (xp.stack(output, dim=1) if backend == "torch" else xp.stack(output, axis=1)), state
