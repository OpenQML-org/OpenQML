"""Scaled native reductions for finite norms across wide floating-point ranges."""

from numbers import Integral

from ..errors import ValidationError


def stop(value, backend):
    if backend == "torch":
        return value.detach()
    if backend == "jax":
        import jax

        return jax.lax.stop_gradient(value)
    return value


def vector_norm(value, xp, backend, *, axis=None, keepdims=False):
    """L2 norm with scaled sum-of-squares and a zero subgradient at the origin."""
    dtype_name = str(value.dtype).removeprefix("torch.")
    if dtype_name in {"float16", "bfloat16"}:
        value = value.float() if backend == "torch" else value.astype("float32")
    elif dtype_name == "complex32":
        value = value.to(xp.complex64) if backend == "torch" else value.astype("complex64")
    elif not (dtype_name.startswith("float") or dtype_name.startswith("complex")):
        value = (
            value.float()
            if backend == "torch"
            else value.astype("float32" if backend == "jax" else "float64")
        )
    magnitude = xp.abs(value)
    if axis is None:
        axes = tuple(range(value.ndim))
    elif isinstance(axis, bool):
        raise ValidationError("axis must be an integer or sequence of integers, not a boolean.")
    elif isinstance(axis, Integral):
        axes = (int(axis),)
    else:
        try:
            iterator = iter(axis)
        except TypeError as exc:
            raise ValidationError("axis must be an integer or sequence of integers.") from exc
        axes_list = []
        for entry in iterator:
            if isinstance(entry, bool) or not isinstance(entry, Integral):
                raise ValidationError("axis entries must be integers, not booleans.")
            axes_list.append(int(entry))
        axes = tuple(axes_list)
    if not axes:
        return xp.where(magnitude == 0, 0, magnitude)
    if any(value.shape[a] == 0 for a in axes):
        return (
            magnitude.sum(dim=axes, keepdim=keepdims)
            if backend == "torch"
            else magnitude.sum(axis=axes, keepdims=keepdims)
        )
    scale = (
        magnitude.amax(dim=axes, keepdim=True)
        if backend == "torch"
        else xp.max(magnitude, axis=axes, keepdims=True)
    )
    scale = stop(scale, backend)
    safe = xp.where((scale > 0) & xp.isfinite(scale), scale, 1)
    unit = magnitude / safe
    squares = (
        (unit * unit).sum(dim=axes, keepdim=True)
        if backend == "torch"
        else (unit * unit).sum(axis=axes, keepdims=True)
    )
    root = xp.sqrt(xp.where(squares == 0, 1, squares))
    result = xp.where(squares == 0, 0, scale * root)
    if keepdims:
        return result
    return result.squeeze(dim=axes) if backend == "torch" else xp.squeeze(result, axis=axes)


def global_norm(values, xp, backend, *, wide_cpu=False):
    """Reduce native tensor leaves without concatenating their storage."""
    values = tuple(values)
    if not values:
        return xp.asarray(0.0)
    if backend == "torch" and all(
        value.device.type == "cpu"
        and value.dtype in {xp.float16, xp.bfloat16, xp.float32, xp.complex64}
        for value in values
    ):
        # Float64 accumulation spans every feasible float32 sum of squares.
        # Use native CPU reductions to avoid a sequence of eager scaling kernels.
        norms = tuple(
            xp.linalg.vector_norm(
                xp.view_as_real(value.resolve_conj().resolve_neg())
                if value.is_complex()
                else value,
                dtype=xp.float64,
            )
            for value in values
        )
        result = xp.linalg.vector_norm(xp.stack(norms))
        return result if wide_cpu else result.to(xp.float32)
    norms = tuple(vector_norm(value, xp, backend) for value in values)
    if backend == "torch":
        device = norms[0].device
        norms = tuple(norm.to(device) if norm.device != device else norm for norm in norms)
    elif backend == "jax":
        import jax

        sharding = getattr(norms[0], "sharding", None)
        if sharding is not None and len(sharding.device_set) == 1:
            norms = tuple(
                jax.device_put(norm, sharding)
                if getattr(norm, "sharding", None) != sharding
                else norm
                for norm in norms
            )
    stacked = xp.stack(norms)
    return vector_norm(stacked, xp, backend)
