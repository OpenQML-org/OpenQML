"""JAX first-order linearization with a shared primal/parameter-shift callback."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core
from jax.interpreters import ad, batching, mlir

from ._jax_ad import (
    _external_callback,
    _io_effects,
    _lower,
    _no_higher,
    _numeric,
    _primal,
    _promote,
)
from ._spec import broadcast_batch_shape

_LOW_PRECISION = {jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)}


def _jacobian_dtype(weights_dtype, inputs_dtype):
    dtype = jnp.result_type(weights_dtype, inputs_dtype)
    return jnp.dtype(jnp.float32) if dtype in _LOW_PRECISION else dtype


def _impl(weights, inputs, *, layer):
    from ._spec import numeric_linearization

    shape = broadcast_batch_shape(weights, inputs) + (len(layer.observables),)
    columns = len(layer.input_parameters) + len(layer.weight_parameters)
    jac_dtype = _jacobian_dtype(weights.dtype, inputs.dtype)
    specs = (
        jax.ShapeDtypeStruct(shape, inputs.dtype),
        jax.ShapeDtypeStruct(shape + (columns,), jac_dtype),
    )

    def callback(w, x):
        values, jacobian = numeric_linearization(layer, _numeric(w), _numeric(x))
        return (
            np.asarray(values, dtype=x.dtype),
            np.asarray(jacobian, dtype=np.dtype(jac_dtype)),
        )

    return _external_callback(layer, callback, specs, weights, inputs)


_linearization = core.Primitive("openqml_batched_shift_linearization")
_linearization.multiple_results = True
_linearization.def_impl(_impl)


@_linearization.def_effectful_abstract_eval
def _abstract(w, x, *, layer):
    shape = broadcast_batch_shape(w, x) + (len(layer.observables),)
    columns = len(layer.input_parameters) + len(layer.weight_parameters)
    jac_dtype = _jacobian_dtype(w.dtype, x.dtype)
    # Propagate the same upstream I/O effect as io_callback through this custom
    # derivative boundary. Pure callbacks could erase or merge charged/noisy jobs.
    return [
        jax.core.ShapedArray(shape, x.dtype),
        jax.core.ShapedArray(shape + (columns,), jac_dtype),
    ], _io_effects(layer)


mlir.register_lowering(_linearization, _lower(_impl, multiple=True))
ad.primitive_jvps[_linearization] = _no_higher


def _batch(args, dimensions, *, layer):
    values, _, _ = _promote(args, dimensions)
    return _linearization.bind(*values, layer=layer), (0, 0)


batching.primitive_batchers[_linearization] = _batch


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def batched_shift_call(layer, weights, inputs):
    return _primal.bind(weights, inputs, layer=layer)


@batched_shift_call.defjvp
def _jvp(layer, primals, tangents):
    weights, inputs = primals
    values, jacobian = _linearization.bind(weights, inputs, layer=layer)
    shape = broadcast_batch_shape(weights, inputs)
    dw, dx = tangents
    compute_dtype = jnp.result_type(jacobian.dtype, dx.dtype, dw.dtype)
    direction = jnp.concatenate(
        (
            jnp.broadcast_to(dx.astype(compute_dtype), shape + (dx.shape[-1],)),
            jnp.broadcast_to(dw.astype(compute_dtype), shape + (dw.shape[-1],)),
        ),
        axis=-1,
    )
    tangent = jnp.einsum("...mp,...p->...m", jacobian.astype(compute_dtype), direction)
    return values, tangent.astype(values.dtype)
