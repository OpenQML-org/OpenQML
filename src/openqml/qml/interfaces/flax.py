"""Flax Linen quantum modules sharing standard parameter trees and Optax optimizers."""

from __future__ import annotations

try:
    import flax as _flax
    import flax.linen as nn
    import jax.numpy as jnp
except ImportError as exc:
    from ...errors import MissingDependencyError

    raise MissingDependencyError(
        'Cannot load Flax. Run: python -m pip install "openqml[flax]".'
    ) from exc

from ...errors import ValidationError
from ...ir.parameters import real
from ._flax_channels import ChannelLayer as ChannelLayer
from ._flax_lindblad import LindbladLayer as LindbladLayer
from ._flax_network import HybridNetwork as HybridNetwork
from ._jax_hybrid import _dtype
from ._jax_training import accumulate_gradients as accumulate_gradients
from ._jax_training import make_train_step as make_train_step
from ._spec import LayerSpecMixin
from .jax import QuantumLayer as FunctionalLayer


def QuantumDeepNetwork(
    input_size,
    output_size,
    *,
    backend=None,
    active_depth=None,
    dtype=jnp.float32,
    **architecture_options,
):
    from ..architecture import HybridArchitecture

    return HybridArchitecture.deep(input_size, output_size, **architecture_options).build(
        "flax", backend=backend, active_depth=active_depth, dtype=dtype
    )


class QuantumLayer(LayerSpecMixin, nn.Module):
    """Linen layer with optional adjoint gradients and unitary readout reduction.

    reduce_readout=True keeps source parameter shapes and checkpoint semantics.
    execution_method='pauli' uses bounded real arithmetic with native autodiff.
    execution_method='planned' selects and shares exact local query engines.
    """

    circuit: object
    input_parameters: tuple
    weight_parameters: tuple
    observables: tuple | None = None
    dtype: object = jnp.float32
    init_scale: float = 0.1
    max_qubits: int | None = None
    max_memory_mb: float = 256
    backend: object = None
    batch_chunk_size: int | None = None
    checkpoint_interval: int | str | None = None
    gradient_chunk_size: int = 64
    max_branches: int = 256
    optimize: bool = False
    optimization_options: object = None
    gradient_method: str = "auto"
    reduce_readout: bool = False
    execution_method: str = "auto"
    pauli_options: object = None
    planning_options: object = None
    tensor_options: object = None
    initialization_pairs: tuple = ()
    initialization_values: tuple = ()

    @property
    def num_outputs(self):
        return self.circuit.num_qubits if self.observables is None else len(self.observables)

    def _initialize_identity_blocks(self, pairs):
        return self.clone(initialization_pairs=pairs)

    def _initialize_quantum_template(self, pairs, constants):
        return self.clone(initialization_pairs=pairs, initialization_values=constants)

    @classmethod
    def from_checkpoint(cls, checkpoint, **kwargs):
        """Return (module, variables); optimizer state remains caller-owned."""
        from ..layers import LayerCheckpoint

        if not isinstance(checkpoint, LayerCheckpoint):
            raise ValidationError("Expected a LayerCheckpoint.")
        if kwargs.get("dtype") is None:
            kwargs["dtype"] = jnp.dtype(checkpoint.dtype)
        module = cls.from_spec(checkpoint.spec, **kwargs)
        return module, module.load_checkpoint(checkpoint, allow_cast=True)

    def load_checkpoint(self, checkpoint, *, allow_cast=False):
        """Return a fresh variables tree after validating the full configuration."""
        from ..layers import LayerCheckpoint
        from .jax import _checkpoint_weights

        if type(allow_cast) is not bool or not isinstance(checkpoint, LayerCheckpoint):
            raise ValidationError("Use a LayerCheckpoint and boolean allow_cast.")
        req_dtype = jnp.dtype(self.dtype)
        param_dtype = (
            jnp.float32
            if req_dtype in {jnp.dtype("float16"), jnp.dtype("bfloat16")}
            else req_dtype
        )
        if not allow_cast and jnp.dtype(param_dtype).name != checkpoint.dtype:
            raise ValidationError("Checkpoint precision differs; set allow_cast=True explicitly.")
        return {"params": {"weights": _checkpoint_weights(checkpoint, self.to_spec(), param_dtype)}}

    @nn.compact
    def __call__(self, inputs, *, weights=None):
        """Use owned weights or differentiable weights supplied by a classical model."""
        req_dtype = jnp.dtype(self.dtype)
        low_prec = req_dtype in {jnp.dtype("float16"), jnp.dtype("bfloat16")}
        param_dtype = jnp.float32 if low_prec else _dtype(self.dtype)
        if weights is None:
            scale = real(self.init_scale)
            if scale < 0:
                raise ValidationError("init_scale must be nonnegative.")

            def initialize(key, shape, dtype):
                import jax

                value = scale * jax.random.normal(key, shape, dtype)
                if self.initialization_pairs:
                    forward, reverse = zip(*self.initialization_pairs, strict=True)
                    value = value.at[jnp.asarray(reverse)].set(-value[jnp.asarray(forward)])
                for index, constant in self.initialization_values:
                    value = value.at[index].set(constant)
                return value

            weights = self.param(
                "weights",
                initialize,
                (len(self.weight_parameters),),
                param_dtype,
            )
        else:
            weights = jnp.asarray(weights, dtype=param_dtype)
        layer = FunctionalLayer(
            self.circuit,
            self.input_parameters,
            self.weight_parameters,
            self.observables,
            max_qubits=self.max_qubits,
            max_memory_mb=self.max_memory_mb,
            backend=self.backend,
            batch_chunk_size=self.batch_chunk_size,
            checkpoint_interval=self.checkpoint_interval,
            gradient_chunk_size=self.gradient_chunk_size,
            gradient_method=self.gradient_method,
            max_branches=self.max_branches,
            optimize=self.optimize,
            optimization_options=self.optimization_options,
            reduce_readout=self.reduce_readout,
            execution_method=self.execution_method,
            pauli_options=self.pauli_options,
            planning_options=self.planning_options,
            tensor_options=self.tensor_options,
        )
        inp_arr = jnp.asarray(inputs)
        if low_prec:
            inp_arr = inp_arr.astype(req_dtype)
        elif inp_arr.dtype not in {jnp.dtype("float16"), jnp.dtype("bfloat16")}:
            inp_arr = inp_arr.astype(param_dtype)
        out = layer(weights, inp_arr)
        return out.astype(req_dtype) if low_prec else out


class NativePennyLaneLayer(nn.Module):
    qnode: object
    weight_shape: tuple
    dtype: object = jnp.float32
    init_scale: float = 0.1

    @nn.compact
    def __call__(self, inputs):
        from .jax import NativePennyLaneLayer as FunctionalQNode

        _dtype(self.dtype)
        scale = real(self.init_scale)
        if scale < 0:
            raise ValidationError("init_scale must be nonnegative.")
        weights = self.param(
            "weights", nn.initializers.normal(scale), self.weight_shape, self.dtype
        )
        layer = FunctionalQNode(self.qnode, {"weights": self.weight_shape})
        return layer({"weights": weights}, jnp.asarray(inputs, dtype=self.dtype))


class QuantumAdapter(nn.Module):
    """Residual adapter retaining every leading dimension, including token sequences."""

    num_qubits: int = 4
    depth: int = 2
    dtype: object = jnp.float32

    @nn.compact
    def __call__(self, inputs):
        from ...ir.templates import hardware_efficient

        _dtype(self.dtype)
        inputs = jnp.asarray(inputs)
        if inputs.ndim < 1:
            raise ValidationError(
                "QuantumAdapter requires inputs with at least one feature dimension."
            )
        spec = hardware_efficient(self.num_qubits, self.depth)
        features = jnp.tanh(
            nn.Dense(self.num_qubits, dtype=self.dtype, param_dtype=self.dtype, name="encoder")(
                inputs
            )
        )
        quantum = QuantumLayer(
            spec.circuit,
            spec.input_parameters,
            spec.weight_parameters,
            dtype=self.dtype,
            name="quantum",
        )(features)
        delta = nn.Dense(
            inputs.shape[-1],
            dtype=self.dtype,
            param_dtype=self.dtype,
            kernel_init=nn.initializers.normal(0.01),
            name="projection",
        )(quantum)
        return inputs + delta


class IQPQuantumLayer(nn.Module):
    num_qubits: int
    edges: tuple | None = None
    dtype: object = jnp.float32
    init_scale: float = 0.1
    max_memory_mb: float = 256

    @nn.compact
    def __call__(self, inputs):
        from ._jax_hybrid import IQPQuantumLayer as FunctionalIQP

        layer = FunctionalIQP(self.num_qubits, edges=self.edges, max_memory_mb=self.max_memory_mb)
        weights = self.param(
            "weights", lambda key: layer.init(key, scale=self.init_scale, dtype=self.dtype)
        )
        return layer(weights, jnp.asarray(inputs, dtype=self.dtype))


class HyperQuantumAdapter(nn.Module):
    features: int
    num_qubits: int = 64
    rank: int = 16
    edges: tuple | None = None
    residual_scale: float = 0.01
    batch_chunk_size: int | None = 256
    max_memory_mb: float = 256
    dtype: object = jnp.float32

    @nn.compact
    def __call__(self, inputs):
        from ._jax_hybrid import HyperQuantumAdapter as FunctionalAdapter

        layer = FunctionalAdapter(
            self.features,
            num_qubits=self.num_qubits,
            rank=self.rank,
            edges=self.edges,
            residual_scale=self.residual_scale,
            batch_chunk_size=self.batch_chunk_size,
            max_memory_mb=self.max_memory_mb,
        )
        parameters = self.param("hybrid", lambda key: layer.init(key, dtype=self.dtype))
        return layer(parameters, jnp.asarray(inputs, dtype=self.dtype))


def _jax_identity_block_init(
    key,
    circuit,
    target_parameters,
    dtype,
    *,
    block_depth: int = 2,
    noise_std: float = 1e-2,
):
    """Pure-JAX Grant et al. (2019) identity-block initializer safe under jax.jit/eval_shape."""
    import math

    import jax

    from ..init_strategies import _extract_exact_mirror_pairs

    param_names = tuple(circuit.parameters)
    n_params = len(param_names)
    if n_params == 0:
        return jnp.zeros((len(target_parameters),), dtype=dtype)

    mirror_pairs = _extract_exact_mirror_pairs(circuit, param_names, max_block_depth=block_depth)
    if mirror_pairs is not None and len(mirror_pairs) * 2 == n_params:
        k_phi, k_noise = jax.random.split(key)
        phi = jax.random.uniform(
            k_phi, (len(mirror_pairs),), dtype=dtype, minval=-math.pi, maxval=math.pi
        )
        idx1 = jnp.asarray([p1 for p1, _ in mirror_pairs], dtype=jnp.int32)
        idx2 = jnp.asarray([p2 for _, p2 in mirror_pairs], dtype=jnp.int32)
        theta = jnp.zeros((n_params,), dtype=dtype).at[idx1].set(phi).at[idx2].set(-phi)
        if noise_std > 0.0:
            theta = theta + jax.random.normal(k_noise, (n_params,), dtype=dtype) * noise_std
    else:
        if noise_std > 0.0:
            theta = jax.random.normal(key, (n_params,), dtype=dtype) * noise_std
        else:
            theta = jnp.zeros((n_params,), dtype=dtype)

    name_to_idx = {name: i for i, name in enumerate(param_names)}
    out_elems = []
    for wn in target_parameters:
        idx = name_to_idx.get(wn)
        out_elems.append(theta[idx] if idx is not None else jnp.zeros((), dtype=dtype))
    if not out_elems:
        return jnp.zeros((0,), dtype=dtype)
    return jnp.stack(out_elems, axis=0).astype(dtype)


class MPSQuantumLayer(nn.Module):
    """Flax Linen layer backed by OpenQML's bounded-bond-dimension MPS engine."""

    circuit: object
    observables: tuple
    input_parameters: tuple
    weight_parameters: tuple
    max_bond_dimension: int = 32
    max_discarded_weight: float | None = None
    init_strategy: str = "gaussian"
    seed: int | None = None
    dtype: object = jnp.float32

    @nn.compact
    def __call__(self, inputs):
        import math

        import jax

        from ..init_strategies import (
            _circuit_depth_estimate,
            gaussian_small_angle_init,
            identity_block_init,
        )
        from ..mps_layer import jax_mps_layer

        _dtype(self.dtype)
        apply_fn = jax_mps_layer(
            self.circuit,
            self.observables,
            input_parameters=self.input_parameters,
            weight_parameters=self.weight_parameters,
            max_bond_dimension=self.max_bond_dimension,
            max_discarded_weight=self.max_discarded_weight,
        )

        def _init_weights(key):
            if self.seed is not None:
                if self.init_strategy == "identity_block":
                    raw = identity_block_init(self.circuit, seed=self.seed)
                else:
                    raw = gaussian_small_angle_init(self.circuit, seed=self.seed)
                name_to_val = dict(zip(self.circuit.parameters, raw, strict=False))
                vec = [float(name_to_val.get(wn, 0.0)) for wn in self.weight_parameters]
                return jnp.asarray(vec, dtype=self.dtype)
            if self.init_strategy == "identity_block":
                return _jax_identity_block_init(
                    key, self.circuit, self.weight_parameters, self.dtype
                )
            l_eff = _circuit_depth_estimate(self.circuit, len(self.circuit.parameters))
            sigma = float(min(math.pi, max(1e-6, 1.0 / math.sqrt(max(1, l_eff)))))
            return jax.random.normal(key, (len(self.weight_parameters),), dtype=self.dtype) * sigma

        weights = self.param("weights", _init_weights)
        x = jnp.asarray(inputs, dtype=self.dtype)
        if x.ndim == 0:
            raise ValidationError("Expected input tensor of shape (..., in_features).")
        if x.ndim > 2:
            batch_shape = x.shape[:-1]
            flat_x = x.reshape((-1, x.shape[-1]))
            flat_out = apply_fn(flat_x, weights)
            return flat_out.reshape((*batch_shape, flat_out.shape[-1]))
        return apply_fn(x, weights)


class DataReuploadingLayer(nn.Module):
    """Flax Linen Data Re-Uploading Quantum Layer with trainable frequency scaling."""

    num_qubits: int
    input_dim: int
    num_layers: int = 3
    observables: tuple | None = None
    entangler: str = "rzz"
    trainable_frequencies: bool = True
    init_strategy: str = "gaussian"
    seed: int | None = None
    dtype: object = jnp.float32

    @nn.compact
    def __call__(self, inputs):
        import math

        import jax

        from ..fourier import jax_reuploading_layer
        from ..init_strategies import _circuit_depth_estimate

        _dtype(self.dtype)
        init_w, apply_fn, meta = jax_reuploading_layer(
            self.num_qubits,
            self.input_dim,
            num_layers=self.num_layers,
            observables=self.observables,
            entangler=self.entangler,
            trainable_frequencies=self.trainable_frequencies,
            init_strategy=self.init_strategy,
            seed=0 if self.seed is None else self.seed,
        )

        def _init_weights(key):
            if self.seed is not None:
                return jnp.asarray(init_w, dtype=self.dtype)
            circuit = meta["circuit"]
            weight_names = meta["weight_params"]
            freq_names = meta["frequency_params"]
            if self.init_strategy == "identity_block":
                w_part = _jax_identity_block_init(key, circuit, weight_names, self.dtype)
                if freq_names:
                    f_part = jnp.ones((len(freq_names),), dtype=self.dtype)
                    return jnp.concatenate((w_part, f_part), axis=0)
                return w_part
            l_eff = _circuit_depth_estimate(circuit, len(circuit.parameters))
            sigma = float(min(math.pi, max(1e-6, 1.0 / math.sqrt(max(1, l_eff)))))
            w_part = jax.random.normal(key, (len(weight_names),), dtype=self.dtype) * sigma
            if freq_names:
                f_part = jnp.ones((len(freq_names),), dtype=self.dtype)
                return jnp.concatenate((w_part, f_part), axis=0)
            return w_part

        weights = self.param("weights", _init_weights)
        return apply_fn(jnp.asarray(inputs, dtype=self.dtype), weights)


def __getattr__(name):
    """Expose native Flax APIs alongside the quantum Linen modules."""
    return getattr(_flax, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_flax)))
