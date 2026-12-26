"""Differentiable normalization of measured expectation vectors."""

from ..compute.kernel import _namespace
from ..errors import ValidationError
from ..ir.parameters import real


def normalize_measurements(values, *, norm="l2", min_norm=1e-6):
    """Normalize each readout vector with a floor on its L2 or infinity norm.

    The final dimension holds the observables. NumPy, PyTorch and JAX arrays
    stay on their current backend. For shot estimates, set min_norm using the
    noise scale of the readout so a near-zero signal cannot dominate the loss.
    """
    floor = real(min_norm)
    if norm not in ("l2", "linf") or floor <= 0:
        raise ValidationError("Use norm='l2' or 'linf' and a positive min_norm.")
    xp, backend = _namespace(None, None, values)
    if backend == "torch":
        if not values.is_floating_point():
            raise ValidationError("Measurement values must be real floating-point tensors.")
        output_dtype = values.dtype
        x = values.float() if output_dtype in (xp.float16, xp.bfloat16) else values
    else:
        x = xp.asarray(values)
        if not xp.issubdtype(x.dtype, xp.floating):
            if not xp.issubdtype(x.dtype, xp.integer):
                raise ValidationError("Measurement values must be real numbers.")
            x = x.astype(xp.asarray(0.0).dtype)
        output_dtype = x.dtype
        if x.dtype.itemsize < 4:
            x = x.astype(xp.float32)
    if x.ndim < 1 or not x.shape[-1]:
        raise ValidationError("Measurement values need a nonempty observable dimension.")
    if floor > xp.finfo(x.dtype).max:
        raise ValidationError("min_norm exceeds the working dtype's range.")
    level = max(floor, xp.finfo(output_dtype).eps)
    threshold = x.new_tensor(level) if backend == "torch" else xp.asarray(level, dtype=x.dtype)
    scale = xp.maximum(xp.amax(xp.abs(x), axis=-1, keepdims=True), threshold)
    scaled = x / scale
    if norm == "l2":
        squared = xp.sum(scaled * scaled, axis=-1, keepdims=True)
        ratio = threshold / scale
        scaled = scaled / xp.sqrt(xp.maximum(squared, ratio * ratio))
    return scaled.to(output_dtype) if backend == "torch" else scaled.astype(output_dtype)
