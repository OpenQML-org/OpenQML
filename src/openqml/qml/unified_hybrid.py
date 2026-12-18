"""Unified hybrid quantum-classical execution layer for PyTorch, JAX, and Flax.

Provides framework-agnostic hybrid layer wrapping (`UnifiedHybridLayer`) backed
by OpenQML's `AdjointPlan` and `adjoint_vjp`, with strictly lazy imports for:
- `TorchQuantumLayer` (`torch.nn.Module` + `torch.autograd.Function`)
- `jax_quantum_apply` (`jax.custom_vjp` + `jax.pure_callback`)
- `FlaxQuantumLayer` (`flax.linen.Module`)

Importing this module never loads `torch`, `jax`, or `flax`. Missing optional
frameworks raise `MissingDependencyError` when their factory/layer is invoked.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from ..autodiff.adjoint import AdjointPlan
from ..errors import MissingDependencyError, ValidationError
from ..ir.core import Circuit, Parameter
from ..ir.observables import PauliString

_TORCH_LAYER_CLS: type | None = None
_TORCH_LAYER_LOCK = threading.Lock()
_FLAX_LAYER_CLS: type | None = None
_FLAX_LAYER_LOCK = threading.Lock()


@lru_cache(maxsize=64)
def _cached_standard_ansatz(
    n_qubits: int,
    n_layers: int,
) -> tuple[Circuit, tuple[str, ...], tuple[str, ...], tuple[PauliString, ...]]:
    """Build and cache an immutable RY-encoding + RZ/RY/ring-CX template."""
    circ = Circuit(n_qubits)
    in_params: list[str] = []
    w_params: list[str] = []

    for q in range(n_qubits):
        name = f"in_{q}"
        in_params.append(name)
        circ = circ.ry(Parameter(name), q)

    for layer in range(n_layers):
        for q in range(n_qubits):
            wy = f"w_{layer}_{q}_y"
            wz = f"w_{layer}_{q}_z"
            w_params.extend((wy, wz))
            circ = circ.rz(Parameter(wz), q).ry(Parameter(wy), q)
        if n_qubits > 1:
            for q in range(n_qubits):
                circ = circ.cx(q, (q + 1) % n_qubits)

    observables = tuple(
        PauliString("I" * q + "Z" + "I" * (n_qubits - q - 1)) for q in range(n_qubits)
    )
    return circ, tuple(in_params), tuple(w_params), observables


@lru_cache(maxsize=128)
def _cached_adjoint_plan(
    circuit: Circuit,
    observables: tuple[PauliString, ...],
    all_parameters: tuple[str, ...],
    max_qubits: int | None,
    max_memory_mb: float,
) -> AdjointPlan:
    """Cache immutable, stateless `AdjointPlan` instances by template."""
    return AdjointPlan(
        circuit,
        observables,
        parameters=all_parameters,
        max_qubits=max_qubits,
        max_memory_mb=max_memory_mb,
    )


def _get_adjoint_plan(
    circuit: Circuit,
    observables: tuple[PauliString, ...],
    all_parameters: tuple[str, ...],
    max_qubits: int | None,
    max_memory_mb: float,
) -> AdjointPlan:
    try:
        return _cached_adjoint_plan(
            circuit,
            observables,
            all_parameters,
            max_qubits,
            max_memory_mb,
        )
    except TypeError:
        return AdjointPlan(
            circuit,
            observables,
            parameters=all_parameters,
            max_qubits=max_qubits,
            max_memory_mb=max_memory_mb,
        )


def _import_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required for TorchQuantumLayer / to_torch_module(). "
            'Install with: python -m pip install "openqml[torch]".'
        ) from exc


def _import_jax() -> tuple[Any, Any]:
    try:
        import jax
        import jax.numpy as jnp

        return jax, jnp
    except ImportError as exc:
        raise MissingDependencyError(
            "JAX is required for jax_quantum_apply / as_jax_apply(). "
            'Install with: python -m pip install "openqml[jax]".'
        ) from exc


def _import_flax() -> tuple[Any, Any, Any]:
    try:
        import flax.linen as nn
        import jax
        import jax.numpy as jnp

        return nn, jax, jnp
    except ImportError as exc:
        raise MissingDependencyError(
            "Flax (and JAX) is required for FlaxQuantumLayer / as_flax_module(). "
            'Install with: python -m pip install "openqml[flax]".'
        ) from exc


def _normalize_param_names(params: Sequence[str | Parameter], kind: str) -> tuple[str, ...]:
    names: list[str] = []
    for p in params:
        if isinstance(p, Parameter):
            names.append(p.name)
        elif isinstance(p, str) and p:
            names.append(p)
        else:
            raise ValidationError(f"Invalid {kind} parameter entry: {p!r}.")
    if len(set(names)) != len(names):
        raise ValidationError(f"Duplicate {kind} parameter names are not allowed.")
    return tuple(names)


class UnifiedHybridLayer:
    """Framework-agnostic hybrid layer backed by `AdjointPlan` and `adjoint_vjp`."""

    def __init__(
        self,
        circuit: Circuit,
        input_parameters: Sequence[str | Parameter],
        weight_parameters: Sequence[str | Parameter],
        observables: Sequence[PauliString],
        *,
        init_weights: np.ndarray | None = None,
        max_qubits: int | None = None,
        max_memory_mb: float = 256.0,
        seed: int | None = None,
    ) -> None:
        if not isinstance(circuit, Circuit):
            raise ValidationError(f"Expected a Circuit instance, got {type(circuit).__name__}.")
        if not observables:
            raise ValidationError("Output specification (observables) must be non-empty.")

        self.circuit = circuit
        self.input_parameters = _normalize_param_names(input_parameters, "input")
        self.weight_parameters = _normalize_param_names(weight_parameters, "weight")
        overlap = set(self.input_parameters) & set(self.weight_parameters)
        if overlap:
            raise ValidationError(
                f"Parameters cannot be both input and weight parameters: {sorted(overlap)}."
            )
        self.observables = tuple(observables)
        self.all_parameters = self.input_parameters + self.weight_parameters
        self.num_inputs = len(self.input_parameters)
        self.num_weights = len(self.weight_parameters)
        self.num_outputs = len(self.observables)
        self.max_qubits = max_qubits
        self.max_memory_mb = float(max_memory_mb)

        self.plan = _get_adjoint_plan(
            self.circuit,
            self.observables,
            self.all_parameters,
            self.max_qubits,
            self.max_memory_mb,
        )
        self._jax_apply_fn: Callable[[Any, Any], Any] | None = None

        if seed is not None:
            if (
                isinstance(seed, (bool, np.bool_))
                or not isinstance(seed, (int, np.integer))
                or int(seed) < 0
            ):
                raise ValidationError(f"seed must be a non-negative integer or None, got {seed!r}.")
            seed = int(seed)
        self._has_explicit_init_weights = init_weights is not None
        if init_weights is None:
            rng = np.random.default_rng(seed)
            self.init_weights = rng.uniform(-0.1, 0.1, size=self.num_weights).astype(np.float64)
        else:
            arr = np.asarray(init_weights, dtype=np.float64).reshape(-1)
            if arr.shape != (self.num_weights,):
                raise ValidationError(
                    f"init_weights must have {self.num_weights} elements; got shape {arr.shape}."
                )
            if not np.isfinite(arr).all():
                raise ValidationError("init_weights contains NaN or Inf values.")
            self.init_weights = np.ascontiguousarray(arr, dtype=np.float64)

    @classmethod
    def from_dims(
        cls,
        dim: int,
        depth: int = 2,
        *,
        seed: int | None = None,
        max_qubits: int | None = None,
        max_memory_mb: float = 256.0,
    ) -> UnifiedHybridLayer:
        """Build a standard cached hybrid layer from pure ML dimensions `(dim, depth)`."""
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValidationError(f"dim must be a positive integer; got {dim!r}.")
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValidationError(f"depth must be a positive integer; got {depth!r}.")
        circ, in_params, w_params, observables = _cached_standard_ansatz(dim, depth)
        return cls(
            circ,
            in_params,
            w_params,
            observables,
            max_qubits=max_qubits,
            max_memory_mb=max_memory_mb,
            seed=seed,
        )

    def __getstate__(self) -> dict[str, Any]:
        return {
            "circuit": self.circuit,
            "input_parameters": self.input_parameters,
            "weight_parameters": self.weight_parameters,
            "observables": self.observables,
            "init_weights": self.init_weights,
            "_has_explicit_init_weights": self._has_explicit_init_weights,
            "max_qubits": self.max_qubits,
            "max_memory_mb": self.max_memory_mb,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.circuit = state["circuit"]
        self.input_parameters = state["input_parameters"]
        self.weight_parameters = state["weight_parameters"]
        self.observables = state["observables"]
        self.all_parameters = self.input_parameters + self.weight_parameters
        self.num_inputs = len(self.input_parameters)
        self.num_weights = len(self.weight_parameters)
        self.num_outputs = len(self.observables)
        self.max_qubits = state["max_qubits"]
        self.max_memory_mb = state["max_memory_mb"]
        self.init_weights = np.ascontiguousarray(state["init_weights"], dtype=np.float64)
        self._has_explicit_init_weights = bool(state.get("_has_explicit_init_weights", False))
        self.plan = _get_adjoint_plan(
            self.circuit,
            self.observables,
            self.all_parameters,
            self.max_qubits,
            self.max_memory_mb,
        )
        self._jax_apply_fn = None

    def _prepare_inputs_weights(
        self, inputs: np.ndarray, weights: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        x_arr = np.ascontiguousarray(inputs, dtype=np.float64)
        unbatched = x_arr.ndim == 1
        if unbatched:
            x_arr = x_arr[None, :]
        if x_arr.ndim != 2 or x_arr.shape[0] < 1 or x_arr.shape[1] != self.num_inputs:
            raise ValidationError(
                f"Expected 2D input tensor of shape (batch, {self.num_inputs}) or 1D shape "
                f"({self.num_inputs},); got {x_arr.shape}."
            )

        if not np.isfinite(x_arr).all():
            raise ValidationError("Input tensor contains NaN or Inf values.")

        w_src = self.init_weights if weights is None else weights
        w_arr = np.ascontiguousarray(np.asarray(w_src, dtype=np.float64).reshape(-1))
        if w_arr.shape != (self.num_weights,):
            raise ValidationError(
                f"Expected weights of length {self.num_weights}; got shape {w_arr.shape}."
            )
        if not np.isfinite(w_arr).all():
            raise ValidationError("Layer weights contain NaN or Inf values.")
        return x_arr, w_arr, unbatched

    def _build_bindings(self, x_arr: np.ndarray, w_arr: np.ndarray) -> dict[str, Any]:
        bindings: dict[str, Any] = {
            name: x_arr[:, i] for i, name in enumerate(self.input_parameters)
        }
        for j, name in enumerate(self.weight_parameters):
            bindings[name] = float(w_arr[j])
        return bindings

    def forward(self, inputs: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        """Evaluate layer outputs `(batch, out_features)` (or `(out_features,)` if 1D)."""
        x_arr, w_arr, unbatched = self._prepare_inputs_weights(inputs, weights)
        bindings = self._build_bindings(x_arr, w_arr)
        out = np.asarray(
            self.plan.expectations(bindings, batch_size=x_arr.shape[0]), dtype=np.float64
        )
        return out[0] if unbatched else out

    def _training_vjp(
        self,
        inputs: np.ndarray,
        weights: np.ndarray,
        output_gradient: Callable[[slice, np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Accumulate shared weight gradients without storing a row per training example."""
        x, w, _ = self._prepare_inputs_weights(inputs, weights)
        dx, dw = np.zeros_like(x), np.zeros_like(w)
        for rows, grad in self.plan._training_batches(
            self._build_bindings(x, w), output_gradient, batch_size=len(x)
        ):
            dx[rows] = grad[:, : self.num_inputs]
            dw += grad[:, self.num_inputs :].sum(axis=0)
        return dx, dw

    def vjp(
        self,
        inputs: np.ndarray,
        weights: np.ndarray,
        cotangents: np.ndarray,
        *,
        need_input_grad: bool = True,
        need_weight_grad: bool = True,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Compute `(d_inputs, d_weights)` via cached `AdjointPlan.vjp`."""
        x_arr, w_arr, unbatched = self._prepare_inputs_weights(inputs, weights)
        cot = np.ascontiguousarray(cotangents, dtype=np.float64)
        if unbatched and cot.ndim == 1:
            cot = cot[None, :]
        if cot.shape != (x_arr.shape[0], self.num_outputs):
            raise ValidationError(
                f"Expected output gradient shape {(x_arr.shape[0], self.num_outputs)}"
                f"; got {cot.shape}."
            )
        if not need_input_grad and not need_weight_grad:
            return None, None

        bindings = self._build_bindings(x_arr, w_arr)
        bsz = x_arr.shape[0]

        if need_input_grad and need_weight_grad:
            vjp_all = np.asarray(
                self.plan.vjp(bindings, cot, batch_size=bsz),
                dtype=np.float64,
            )
            dx_batch = vjp_all[:, : self.num_inputs]
            dx = dx_batch[0] if unbatched else dx_batch
            dw = np.sum(vjp_all[:, self.num_inputs :], axis=0)
            return dx, dw

        if need_input_grad:
            dx_batch = np.asarray(
                self.plan.vjp(bindings, cot, parameters=self.input_parameters, batch_size=bsz),
                dtype=np.float64,
            )
            return (dx_batch[0] if unbatched else dx_batch), None

        dw_batch = np.asarray(
            self.plan.vjp(bindings, cot, parameters=self.weight_parameters, batch_size=bsz),
            dtype=np.float64,
        )
        return None, np.sum(dw_batch, axis=0)

    def to_torch_layer(
        self,
        *,
        init_weights: np.ndarray | None = None,
        dtype: Any = None,
        device: Any = None,
    ) -> Any:
        """Create a `TorchQuantumLayer` (`torch.nn.Module`) wrapping this layer."""
        return TorchQuantumLayer(self, init_weights=init_weights, dtype=dtype, device=device)

    def as_jax_apply(self) -> Callable[[Any, Any], Any]:
        """Return a `jax.custom_vjp` pure function `(weights, inputs) -> outputs`."""
        if self._jax_apply_fn is None:
            self._jax_apply_fn = jax_quantum_apply(self)
        return self._jax_apply_fn

    def as_flax_module(self, *, dtype: Any = None) -> Any:
        """Create a `FlaxQuantumLayer` (`flax.linen.Module`) wrapping this layer."""
        return FlaxQuantumLayer(self, dtype=dtype)

    def __repr__(self) -> str:
        return (
            f"UnifiedHybridLayer(in_features={self.num_inputs}, "
            f"out_features={self.num_outputs}, "
            f"trainable_params={self.num_weights})"
        )


def _resolve_restore_device(torch_mod: Any, device_str: str | None) -> Any:
    """Resolve serialized torch device string with safe CPU fallback."""
    if not device_str or device_str == "cpu":
        return None
    try:
        dev = torch_mod.device(device_str)
    except Exception:
        return None
    if dev.type == "cuda" and not torch_mod.cuda.is_available():
        return None
    if dev.type == "mps":
        mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            return None
    return dev


def _reconstruct_torch_quantum_module(
    hybrid_layer: UnifiedHybridLayer,
    weights_np: np.ndarray,
    dtype_name: str,
    training: bool,
    requires_grad: bool = True,
    device_str: str | None = None,
) -> Any:
    """Top-level pickle reconstructor for `_TorchQuantumModule`."""
    torch = _import_torch()
    dtype = getattr(torch, dtype_name, torch.float64)
    dev = _resolve_restore_device(torch, device_str)
    mod = TorchQuantumLayer(hybrid_layer, init_weights=weights_np, dtype=dtype, device=dev)
    mod.weights.requires_grad_(bool(requires_grad))
    mod.train(training)
    return mod


def _get_torch_layer_class() -> type:
    global _TORCH_LAYER_CLS
    if _TORCH_LAYER_CLS is not None:
        return _TORCH_LAYER_CLS
    with _TORCH_LAYER_LOCK:
        if _TORCH_LAYER_CLS is not None:
            return _TORCH_LAYER_CLS

        torch = _import_torch()
        from ..sim.dense import expectations as _torch_expectations

        def _eval_native_torch(inputs, weights, hybrid_layer):
            if not isinstance(inputs, torch.Tensor) or not inputs.is_floating_point():
                raise ValidationError(
                    "Expected a floating-point torch.Tensor of shape (batch, in_features)."
                )
            if not isinstance(weights, torch.Tensor) or not weights.is_floating_point():
                raise ValidationError("Layer weights must be a floating-point torch.Tensor.")
            if inputs.ndim < 1 or inputs.shape[-1] != hybrid_layer.num_inputs:
                raise ValidationError(
                    f"Expected input tensor of shape (..., {hybrid_layer.num_inputs}); "
                    f"got shape {tuple(inputs.shape)}."
                )
            if weights.ndim < 1 or weights.shape[-1] != hybrid_layer.num_weights:
                raise ValidationError(
                    f"Expected weight tensor of shape (..., {hybrid_layer.num_weights}); "
                    f"got shape {tuple(weights.shape)}."
                )
            if inputs.device != weights.device:
                raise ValidationError("Inputs and layer weights must share a device.")
            output_dtype = inputs.dtype
            compute_dtype = torch.promote_types(weights.dtype, inputs.dtype)
            if compute_dtype in (torch.float16, torch.bfloat16):
                compute_dtype = torch.float32
            x_c = inputs.to(dtype=compute_dtype)
            w_c = weights.to(dtype=compute_dtype)
            batch_shape = torch.broadcast_shapes(w_c.shape[:-1], x_c.shape[:-1])
            if math.prod(batch_shape) == 0:
                return (
                    torch.zeros(
                        (*batch_shape, hybrid_layer.num_outputs),
                        dtype=compute_dtype,
                        device=x_c.device,
                    )
                    + (x_c * 0).square().sum()
                    + (w_c * 0).square().sum()
                ).to(dtype=output_dtype)
            bindings = {name: x_c[..., i] for i, name in enumerate(hybrid_layer.input_parameters)}
            for j, name in enumerate(hybrid_layer.weight_parameters):
                bindings[name] = w_c[..., j]
            dev_type = (
                x_c.device.type if x_c.device.type in {"cpu", "cuda", "mps", "xpu"} else "cpu"
            )
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                out = _torch_expectations(
                    hybrid_layer.circuit,
                    hybrid_layer.observables,
                    bindings,
                    backend="torch",
                    like=w_c,
                    batch_shape=batch_shape,
                    max_memory_mb=hybrid_layer.max_memory_mb,
                )
            return out.to(dtype=output_dtype)

        class _TorchQuantumModule(torch.nn.Module):
            def __init__(
                self,
                hybrid_layer: UnifiedHybridLayer,
                *,
                init_weights: np.ndarray | None = None,
                dtype: Any = None,
                device: Any = None,
            ) -> None:
                super().__init__()
                if not isinstance(hybrid_layer, UnifiedHybridLayer):
                    raise ValidationError("hybrid_layer must be a UnifiedHybridLayer instance.")
                self.hybrid_layer = hybrid_layer
                target_dtype = torch.float64 if dtype is None else dtype
                if init_weights is None:
                    w_init = hybrid_layer.init_weights
                else:
                    w_init = np.asarray(init_weights, dtype=np.float64).reshape(-1)
                    if w_init.shape != (hybrid_layer.num_weights,):
                        raise ValidationError(
                            f"init_weights must have {hybrid_layer.num_weights} elements; "
                            f"got shape {w_init.shape}."
                        )
                    if not np.isfinite(w_init).all():
                        raise ValidationError("init_weights contains NaN or Inf values.")
                self.weights = torch.nn.Parameter(
                    torch.tensor(w_init, dtype=target_dtype, device=device)
                )

            def forward(self, inputs: Any, weights: Any = None) -> Any:
                w = self.weights if weights is None else weights
                return _eval_native_torch(inputs, w, self.hybrid_layer)

            def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
                w_np = self.weights.detach().cpu().to(torch.float64).contiguous().numpy()
                dtype_name = str(self.weights.dtype).replace("torch.", "")
                return (
                    _reconstruct_torch_quantum_module,
                    (
                        self.hybrid_layer,
                        w_np,
                        dtype_name,
                        bool(self.training),
                        bool(self.weights.requires_grad),
                        str(self.weights.device),
                    ),
                )

            def extra_repr(self) -> str:
                return (
                    f"in_features={self.hybrid_layer.num_inputs}, "
                    f"out_features={self.hybrid_layer.num_outputs}, "
                    f"trainable_params={self.hybrid_layer.num_weights}"
                )

        _TORCH_LAYER_CLS = _TorchQuantumModule
        return _TORCH_LAYER_CLS


class TorchQuantumLayer:
    """Lazy `torch.nn.Module` wrapper backed by native PyTorch tensor simulation (fullgraph
    `torch.compile` and AMP safe).
    """

    def __new__(
        cls,
        hybrid_layer: UnifiedHybridLayer,
        *,
        init_weights: np.ndarray | None = None,
        dtype: Any = None,
        device: Any = None,
    ) -> Any:
        impl_cls = _get_torch_layer_class()
        return impl_cls(hybrid_layer, init_weights=init_weights, dtype=dtype, device=device)


def jax_quantum_apply(hybrid_layer: UnifiedHybridLayer) -> Callable[[Any, Any], Any]:
    """Return a native JAX/XLA differentiable function `(weights, inputs) -> outputs`."""
    if not isinstance(hybrid_layer, UnifiedHybridLayer):
        raise ValidationError("hybrid_layer must be a UnifiedHybridLayer instance.")
    jax, jnp = _import_jax()
    from ..sim.dense import expectations as _jax_expectations

    def _apply(weights: Any, inputs: Any) -> Any:
        w = jnp.asarray(weights)
        x = jnp.asarray(inputs)
        if not jnp.issubdtype(w.dtype, jnp.floating) or not jnp.issubdtype(x.dtype, jnp.floating):
            raise ValidationError("jax_quantum_apply requires floating-point weights and inputs.")
        if x.ndim < 1 or x.shape[-1] != hybrid_layer.num_inputs:
            raise ValidationError(
                f"Expected input tensor of shape (..., {hybrid_layer.num_inputs}); got {x.shape}."
            )
        out_dtype = x.dtype
        compute_dtype = jnp.result_type(w.dtype, x.dtype, jnp.float32)
        x_c = x.astype(compute_dtype)
        w_c = w.astype(compute_dtype)
        if w_c.ndim < 1 or w_c.shape[-1] != hybrid_layer.num_weights:
            raise ValidationError(
                f"Expected weight tensor of shape (..., {hybrid_layer.num_weights}); "
                f"got shape {w_c.shape}."
            )
        try:
            batch_shape = jnp.broadcast_shapes(w_c.shape[:-1], x_c.shape[:-1])
        except ValueError as exc:
            raise ValidationError(
                f"Weight batch shape {w_c.shape[:-1]} is not broadcast-compatible "
                f"with input batch shape {x_c.shape[:-1]}."
            ) from exc

        bindings = {name: x_c[..., i] for i, name in enumerate(hybrid_layer.input_parameters)}
        for j, name in enumerate(hybrid_layer.weight_parameters):
            bindings[name] = w_c[..., j]

        res = _jax_expectations(
            hybrid_layer.circuit,
            hybrid_layer.observables,
            bindings,
            backend="jax",
            like=x_c,
            batch_shape=batch_shape,
            max_memory_mb=hybrid_layer.max_memory_mb,
        )
        return res.astype(out_dtype)

    return _apply


def _get_flax_layer_class() -> type:
    global _FLAX_LAYER_CLS
    if _FLAX_LAYER_CLS is not None:
        return _FLAX_LAYER_CLS
    with _FLAX_LAYER_LOCK:
        if _FLAX_LAYER_CLS is not None:
            return _FLAX_LAYER_CLS

        nn, jax, jnp = _import_flax()

        class _FlaxQuantumModule(nn.Module):
            hybrid_layer: UnifiedHybridLayer
            dtype: Any = jnp.float32

            @nn.compact
            def __call__(self, inputs: Any, *, weights: Any = None) -> Any:
                if weights is None:

                    def _init_weights(key, shape, dt):
                        if getattr(self.hybrid_layer, "_has_explicit_init_weights", False):
                            return jnp.asarray(self.hybrid_layer.init_weights, dtype=dt)
                        return jax.random.uniform(key, shape, dtype=dt, minval=-0.1, maxval=0.1)

                    w = self.param(
                        "weights",
                        _init_weights,
                        (self.hybrid_layer.num_weights,),
                        self.dtype,
                    )
                else:
                    w = jnp.asarray(weights, dtype=self.dtype)
                apply_fn = self.hybrid_layer.as_jax_apply()
                return apply_fn(w, jnp.asarray(inputs, dtype=self.dtype))

        _FLAX_LAYER_CLS = _FlaxQuantumModule
        return _FLAX_LAYER_CLS


class FlaxQuantumLayer:
    """Lazy `flax.linen.Module` factory/wrapper backed by `jax_quantum_apply`."""

    def __new__(cls, hybrid_layer: UnifiedHybridLayer, *, dtype: Any = None) -> Any:
        if not isinstance(hybrid_layer, UnifiedHybridLayer):
            raise ValidationError("hybrid_layer must be a UnifiedHybridLayer instance.")
        _, _, jnp = _import_flax()
        impl_cls = _get_flax_layer_class()
        target_dtype = jnp.float32 if dtype is None else dtype
        return impl_cls(hybrid_layer=hybrid_layer, dtype=target_dtype)


@lru_cache(maxsize=64)
def _cached_reuploading_ansatz(
    n_qubits: int,
    n_layers: int,
    include_entangling_obs: bool = True,
) -> tuple[Circuit, tuple[str, ...], tuple[str, ...], tuple[PauliString, ...]]:
    """Build a cached data-reuploading variational ansatz with multi-basis Pauli readout."""
    circ = Circuit(n_qubits)
    in_params: tuple[str, ...] = tuple(f"in_{q}" for q in range(n_qubits))
    w_params: list[str] = []

    for layer in range(n_layers):
        for q in range(n_qubits):
            circ = circ.ry(Parameter(in_params[q]), q)
            wz = f"w_{layer}_{q}_z"
            wy = f"w_{layer}_{q}_y"
            w_params.extend((wz, wy))
            circ = circ.rz(Parameter(wz), q).ry(Parameter(wy), q)
        if n_qubits > 1:
            for q in range(n_qubits):
                circ = circ.cx(q, (q + 1) % n_qubits)

    obs_list: list[PauliString] = [
        PauliString("I" * q + "Z" + "I" * (n_qubits - q - 1)) for q in range(n_qubits)
    ]
    obs_list.extend(PauliString("I" * q + "X" + "I" * (n_qubits - q - 1)) for q in range(n_qubits))
    if include_entangling_obs and n_qubits > 1:
        for q in range(n_qubits - 1):
            chars = ["I"] * n_qubits
            chars[q] = "Z"
            chars[q + 1] = "Z"
            obs_list.append(PauliString("".join(chars)))
    return circ, in_params, tuple(w_params), tuple(obs_list)


@dataclass(frozen=True)
class UniversalHybridConfig:
    """Configuration for general-purpose Quantum-Classical Hybrid AI models.

    Modern AI engineers can omit `num_qubits` and `quantum_layers` and simply specify
    `in_features`, `out_features`, `task`, and `capacity` ("compact", "balanced", "expressive").
    """

    in_features: int
    out_features: int
    num_qubits: int | None = None
    quantum_layers: int | None = None
    task: str = "regression"
    capacity: str = "balanced"
    use_residual: bool = True
    include_entangling_obs: bool = True
    max_memory_mb: float = 256.0
    seed: int = 42

    def __post_init__(self) -> None:
        if (
            isinstance(self.in_features, bool)
            or not isinstance(self.in_features, int)
            or self.in_features < 1
        ):
            raise ValidationError("in_features must be a positive integer.")
        if (
            isinstance(self.out_features, bool)
            or not isinstance(self.out_features, int)
            or self.out_features < 1
        ):
            raise ValidationError("out_features must be a positive integer.")
        if self.capacity not in ("compact", "balanced", "expressive"):
            raise ValidationError(
                f"Unsupported capacity {self.capacity!r}; expected "
                "'compact', 'balanced', or 'expressive'."
            )
        if self.task not in ("regression", "classification", "embedding"):
            raise ValidationError(
                f"Unsupported task {self.task!r}; expected "
                "'regression', 'classification', or 'embedding'."
            )
        if self.task == "classification" and self.out_features < 2:
            raise ValidationError("classification task requires out_features >= 2.")
        cap_defaults = {"compact": (4, 1), "balanced": (4, 2), "expressive": (6, 2)}
        def_q, def_l = cap_defaults[self.capacity]
        if self.num_qubits is None:
            auto_q = max(2, min(def_q, max(self.in_features, self.out_features)))
            object.__setattr__(self, "num_qubits", auto_q)
        elif (
            isinstance(self.num_qubits, bool)
            or not isinstance(self.num_qubits, int)
            or self.num_qubits < 1
        ):
            raise ValidationError("num_qubits must be a positive integer.")
        if self.quantum_layers is None:
            object.__setattr__(self, "quantum_layers", def_l)
        elif (
            isinstance(self.quantum_layers, bool)
            or not isinstance(self.quantum_layers, int)
            or self.quantum_layers < 1
        ):
            raise ValidationError("quantum_layers must be a positive integer.")


class UniversalHybridQuantumAI:
    """General-purpose Quantum-Classical Hybrid AI with gated complementarity and exact adjoint VJP.

    Genuinely fuses the complementary strengths of classical linear/residual pathways (global
    gradient stability, arbitrary-dimensional scaling) and entangled quantum data-reuploading
    Hilbert-space feature maps (high-order multi-body non-linear feature interactions) via a
    learnable per-sample complementarity gate trained end-to-end with exact `AdjointPlan.vjp`.
    """

    def __init__(self, config: UniversalHybridConfig) -> None:
        if not isinstance(config, UniversalHybridConfig):
            raise ValidationError("config must be a UniversalHybridConfig instance.")
        self.config = config
        n_q = int(config.num_qubits)
        n_l = int(config.quantum_layers)
        circ, in_params, w_params, observables = _cached_reuploading_ansatz(
            n_q,
            n_l,
            config.include_entangling_obs,
        )
        self.quantum_layer = UnifiedHybridLayer(
            circ,
            in_params,
            w_params,
            observables,
            max_memory_mb=config.max_memory_mb,
            seed=config.seed,
        )
        rng = np.random.default_rng(config.seed)
        d_in = config.in_features
        d_q = self.quantum_layer.num_outputs
        d_out = config.out_features

        self.w_in = rng.normal(0.0, math.sqrt(2.0 / (d_in + n_q)), size=(d_in, n_q)).astype(
            np.float64
        )
        self.b_in = np.zeros(n_q, dtype=np.float64)
        self.q_weights = self.quantum_layer.init_weights.copy()
        self.w_q = rng.normal(0.0, math.sqrt(2.0 / (d_q + d_out)), size=(d_q, d_out)).astype(
            np.float64
        )
        self.w_skip = (
            rng.normal(0.0, 0.25 * math.sqrt(2.0 / (d_in + d_out)), size=(d_in, d_out)).astype(
                np.float64
            )
            if config.use_residual
            else None
        )
        self.w_gate = (
            rng.normal(0.0, 0.1 * math.sqrt(2.0 / (d_in + d_out)), size=(d_in, d_out)).astype(
                np.float64
            )
            if config.use_residual
            else None
        )
        self.b_gate = np.zeros(d_out, dtype=np.float64) if config.use_residual else None
        self.b_out = np.zeros(d_out, dtype=np.float64)
        self.x_mean = np.zeros(d_in, dtype=np.float64)
        self.x_scale = np.ones(d_in, dtype=np.float64)

    @classmethod
    def from_task(
        cls,
        in_features: int,
        out_features: int,
        *,
        task: str = "classification",
        capacity: str = "balanced",
        seed: int = 42,
    ) -> UniversalHybridQuantumAI:
        """Create a ready-to-train hybrid model without exposing any quantum parameters."""
        return cls(
            UniversalHybridConfig(
                in_features=in_features,
                out_features=out_features,
                task=task,
                capacity=capacity,
                seed=seed,
            )
        )

    def _validate_x(self, X: np.ndarray) -> tuple[np.ndarray, bool]:
        x_arr = np.asarray(X, dtype=np.float64)
        unbatched = x_arr.ndim == 1
        if unbatched:
            x_arr = x_arr[None, :]
        if x_arr.ndim != 2 or x_arr.shape[0] < 1 or x_arr.shape[1] != self.config.in_features:
            raise ValidationError(
                f"Expected X of shape (batch, {self.config.in_features}); got {x_arr.shape}."
            )
        if not np.isfinite(x_arr).all():
            raise ValidationError("Input X contains NaN or Inf values.")
        return np.ascontiguousarray(x_arr, dtype=np.float64), unbatched

    def _standardize_x(self, x_arr: np.ndarray) -> np.ndarray:
        return (x_arr - self.x_mean) / self.x_scale

    def _forward_cache(
        self, x_arr: np.ndarray
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        x_arr = self._standardize_x(x_arr)
        pre = x_arr @ self.w_in + self.b_in
        th = np.tanh(pre)
        angles = math.pi * th
        q_out = self.quantum_layer.forward(angles, self.q_weights)
        q_branch = q_out @ self.w_q
        if self.w_skip is not None and self.w_gate is not None and self.b_gate is not None:
            c_branch = x_arr @ self.w_skip
            gate_logits = np.clip(x_arr @ self.w_gate + self.b_gate, -30.0, 30.0)
            gate = 1.0 / (1.0 + np.exp(-gate_logits))
            out = gate * q_branch + (1.0 - gate) * c_branch + self.b_out
            return out, q_out, th, angles, q_branch, c_branch, gate
        out = q_branch + self.b_out
        return out, q_out, th, angles, q_branch, None, None

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Compute hybrid forward outputs (logits for classification, values otherwise)."""
        x_arr, unbatched = self._validate_x(X)
        out = self._forward_cache(x_arr)[0]
        return out[0] if unbatched else out

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Extract fused quantum-classical feature representations for downstream ML pipelines."""
        x_arr, unbatched = self._validate_x(X)
        _, q_out, _, _, _, _, gate = self._forward_cache(x_arr)
        feats = np.concatenate([q_out, gate], axis=1) if gate is not None else q_out
        return feats[0] if unbatched else feats

    def fusion_gate_weights(self, X: np.ndarray) -> np.ndarray | None:
        """Return learned per-sample quantum pathway weights in (0, 1)."""
        if self.w_gate is None or self.b_gate is None:
            return None
        x_arr, unbatched = self._validate_x(X)
        x_std = self._standardize_x(x_arr)
        gate_logits = np.clip(x_std @ self.w_gate + self.b_gate, -30.0, 30.0)
        gate = 1.0 / (1.0 + np.exp(-gate_logits))
        return gate[0] if unbatched else gate

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability distributions via numerically stable softmax."""
        logits = self.forward(X)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class indices (classification) or continuous outputs (regression/embedding)."""
        out = self.forward(X)
        if self.config.task == "classification":
            return np.argmax(out, axis=-1)
        return out

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return accuracy (classification) or R^2 score (regression/embedding)."""
        preds = self.predict(X)
        if self.config.task == "classification":
            y_idx = np.asarray(y, dtype=np.int64).reshape(-1)
            return float(np.mean(np.asarray(preds, dtype=np.int64).reshape(-1) == y_idx))
        y_arr = np.asarray(y, dtype=np.float64)
        p_arr = np.asarray(preds, dtype=np.float64)
        if y_arr.ndim == 1 and p_arr.ndim == 2 and p_arr.shape[1] == 1:
            p_arr = p_arr[:, 0]
        ss_res = float(np.sum((y_arr - p_arr) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr, axis=0, keepdims=True)) ** 2))
        if ss_tot <= 1e-12:
            return 1.0 if ss_res <= 1e-12 else 0.0
        return 1.0 - ss_res / ss_tot

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 25,
        lr: float = 0.03,
        batch_size: int | None = None,
        l2_reg: float = 1e-4,
        seed: int | None = None,
    ) -> list[float]:
        """Train classical, gating, and quantum parameters end-to-end with adjoint VJP + Adam."""
        if epochs < 1 or not math.isfinite(lr) or lr <= 0.0:
            raise ValidationError("epochs must be >= 1 and lr must be finite positive.")
        if not math.isfinite(l2_reg) or l2_reg < 0.0:
            raise ValidationError("l2_reg must be finite and non-negative.")

        x_arr, _ = self._validate_x(X)
        n_samples = x_arr.shape[0]
        self.x_mean = np.mean(x_arr, axis=0).astype(np.float64)
        std = np.std(x_arr, axis=0).astype(np.float64)
        self.x_scale = np.where(std > 1e-8, std, 1.0).astype(np.float64)
        if self.config.task == "classification":
            y_raw = np.asarray(y).reshape(-1)
            if (
                y_raw.dtype == np.bool_
                or np.iscomplexobj(y_raw)
                or not np.issubdtype(y_raw.dtype, np.number)
            ):
                raise ValidationError(
                    f"Classification targets must be integers in [0, {self.config.out_features})."
                )
            if np.issubdtype(y_raw.dtype, np.floating):
                if not np.all(np.isfinite(y_raw)) or not np.all(y_raw == np.floor(y_raw)):
                    raise ValidationError(
                        "Classification targets must be integers in "
                        f"[0, {self.config.out_features})."
                    )
            y_idx = y_raw.astype(np.int64)
            if (
                y_idx.shape[0] != n_samples
                or np.any(y_idx < 0)
                or np.any(y_idx >= self.config.out_features)
            ):
                raise ValidationError(
                    f"Classification targets must be integers in [0, {self.config.out_features})."
                )
            y_target = y_idx
        else:
            y_arr = np.asarray(y, dtype=np.float64)
            if y_arr.ndim == 1:
                y_arr = y_arr[:, None]
            if y_arr.shape != (n_samples, self.config.out_features) or not np.isfinite(y_arr).all():
                raise ValidationError(
                    f"Targets must be finite with shape ({n_samples}, {self.config.out_features})."
                )
            y_target = y_arr

        bsz = n_samples if batch_size is None else max(1, min(int(batch_size), n_samples))
        rng = np.random.default_rng(self.config.seed if seed is None else seed)

        params: list[np.ndarray] = [self.w_in, self.b_in, self.q_weights, self.w_q, self.b_out]
        if self.w_skip is not None and self.w_gate is not None and self.b_gate is not None:
            params.extend([self.w_skip, self.w_gate, self.b_gate])
        m_buf = [np.zeros_like(p) for p in params]
        v_buf = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step_t = 0
        history: list[float] = []

        for _ in range(epochs):
            perm = rng.permutation(n_samples) if bsz < n_samples else np.arange(n_samples)
            epoch_loss = 0.0
            for start in range(0, n_samples, bsz):
                idx = perm[start : start + bsz]
                xb_raw = x_arr[idx]
                xb = self._standardize_x(xb_raw)
                nb = xb.shape[0]
                out, q_out, th, angles, q_branch, c_branch, gate = self._forward_cache(xb_raw)

                if self.config.task == "classification":
                    yb = y_target[idx]
                    shifted = out - np.max(out, axis=1, keepdims=True)
                    exps = np.exp(shifted)
                    probs = exps / np.sum(exps, axis=1, keepdims=True)
                    p_true = np.clip(probs[np.arange(nb), yb], 1e-12, 1.0)
                    batch_loss = float(-np.mean(np.log(p_true)))
                    d_out = probs
                    d_out[np.arange(nb), yb] -= 1.0
                    d_out /= float(nb)
                else:
                    yb = y_target[idx]
                    diff = out - yb
                    batch_loss = float(np.mean(diff * diff))
                    d_out = (2.0 / float(nb * self.config.out_features)) * diff

                epoch_loss += batch_loss * (nb / float(n_samples))

                if (
                    gate is not None
                    and c_branch is not None
                    and self.w_skip is not None
                    and self.w_gate is not None
                ):
                    d_qbranch = d_out * gate
                    d_cbranch = d_out * (1.0 - gate)
                    d_gate_logit = d_out * (q_branch - c_branch) * gate * (1.0 - gate)
                    g_skip = xb.T @ d_cbranch + l2_reg * self.w_skip
                    g_wgate = xb.T @ d_gate_logit + l2_reg * self.w_gate
                    g_bgate = np.sum(d_gate_logit, axis=0)
                else:
                    d_qbranch = d_out
                    g_skip = g_wgate = g_bgate = None

                # Quantum readout head gradients
                g_wq = q_out.T @ d_qbranch + l2_reg * self.w_q
                g_bout = np.sum(d_out, axis=0)
                d_qout = d_qbranch @ self.w_q.T

                # Exact quantum circuit VJP via AdjointPlan
                d_angles, g_qw = self.quantum_layer.vjp(angles, self.q_weights, d_qout)
                g_qw = g_qw + l2_reg * self.q_weights

                # Classical encoder gradients through angles = pi * tanh(x W_in + b_in)
                d_pre = d_angles * (math.pi * (1.0 - th * th))
                g_win = xb.T @ d_pre + l2_reg * self.w_in
                g_bin = np.sum(d_pre, axis=0)

                grads: list[np.ndarray] = [g_win, g_bin, g_qw, g_wq, g_bout]
                if g_skip is not None and g_wgate is not None and g_bgate is not None:
                    grads.extend([g_skip, g_wgate, g_bgate])

                step_t += 1
                bc1 = 1.0 - beta1**step_t
                bc2 = 1.0 - beta2**step_t
                for k, (p_arr, g_arr) in enumerate(zip(params, grads, strict=True)):
                    m_buf[k] = beta1 * m_buf[k] + (1.0 - beta1) * g_arr
                    v_buf[k] = beta2 * v_buf[k] + (1.0 - beta2) * (g_arr * g_arr)
                    m_hat = m_buf[k] / bc1
                    v_hat = v_buf[k] / bc2
                    p_arr -= lr * m_hat / (np.sqrt(v_hat) + eps)

            history.append(epoch_loss)
        return history

    def to_torch(self, *, dtype: Any = None, device: Any = None) -> Any:
        """Alias for :meth:`to_torch_module` for API consistency across drop-in modules."""
        return self.to_torch_module(dtype=dtype, device=device)

    def to_torch_module(self, *, dtype: Any = None, device: Any = None) -> Any:
        """Export this hybrid AI model as a picklable, trainable PyTorch `torch.nn.Module`."""
        return _reconstruct_universal_hybrid_torch_module(
            self.config,
            self.w_in.copy(),
            self.b_in.copy(),
            self.q_weights.copy(),
            self.w_q.copy(),
            self.b_out.copy(),
            None if self.w_skip is None else self.w_skip.copy(),
            None if self.w_gate is None else self.w_gate.copy(),
            None if self.b_gate is None else self.b_gate.copy(),
            self.x_mean.copy(),
            self.x_scale.copy(),
            dtype=dtype,
            device=device,
        )


def _reconstruct_universal_hybrid_torch_module(
    config: UniversalHybridConfig,
    w_in: np.ndarray,
    b_in: np.ndarray,
    q_weights: np.ndarray,
    w_q: np.ndarray,
    b_out: np.ndarray,
    w_skip: np.ndarray | None,
    w_gate: np.ndarray | None,
    b_gate: np.ndarray | None,
    x_mean: np.ndarray,
    x_scale: np.ndarray,
    dtype_name: str | None = None,
    device_str: str | None = None,
    training: bool = True,
    *,
    dtype: Any = None,
    device: Any = None,
) -> Any:
    torch = _import_torch()
    if dtype is not None:
        target_dtype = dtype
    elif dtype_name is not None:
        target_dtype = getattr(torch, dtype_name, torch.float64)
    else:
        target_dtype = torch.float64
    if device is None and device_str is not None:
        device = _resolve_restore_device(torch, device_str)
    n_q = int(config.num_qubits)
    n_l = int(config.quantum_layers)
    circ, in_params, w_params, observables = _cached_reuploading_ansatz(
        n_q, n_l, config.include_entangling_obs
    )
    q_layer = UnifiedHybridLayer(
        circ, in_params, w_params, observables, max_memory_mb=config.max_memory_mb, seed=config.seed
    )

    class _UniversalHybridTorchModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._openqml_config = config
            self.register_buffer("x_mean", torch.tensor(x_mean, dtype=target_dtype, device=device))
            self.register_buffer(
                "x_scale", torch.tensor(x_scale, dtype=target_dtype, device=device)
            )
            self.encoder = torch.nn.Linear(
                config.in_features, n_q, dtype=target_dtype, device=device
            )
            self.quantum = q_layer.to_torch_layer(
                init_weights=q_weights, dtype=target_dtype, device=device
            )
            self.q_head = torch.nn.Linear(
                q_layer.num_outputs,
                config.out_features,
                bias=False,
                dtype=target_dtype,
                device=device,
            )
            self.out_bias = torch.nn.Parameter(
                torch.tensor(b_out, dtype=target_dtype, device=device)
            )
            has_gate = w_skip is not None and w_gate is not None and b_gate is not None
            self.skip = (
                torch.nn.Linear(
                    config.in_features,
                    config.out_features,
                    bias=False,
                    dtype=target_dtype,
                    device=device,
                )
                if has_gate
                else None
            )
            self.gate = (
                torch.nn.Linear(
                    config.in_features, config.out_features, dtype=target_dtype, device=device
                )
                if has_gate
                else None
            )
            with torch.no_grad():
                self.encoder.weight.copy_(torch.tensor(w_in.T, dtype=target_dtype, device=device))
                self.encoder.bias.copy_(torch.tensor(b_in, dtype=target_dtype, device=device))
                self.q_head.weight.copy_(torch.tensor(w_q.T, dtype=target_dtype, device=device))
                if has_gate and self.skip is not None and self.gate is not None:
                    self.skip.weight.copy_(
                        torch.tensor(w_skip.T, dtype=target_dtype, device=device)
                    )
                    self.gate.weight.copy_(
                        torch.tensor(w_gate.T, dtype=target_dtype, device=device)
                    )
                    self.gate.bias.copy_(torch.tensor(b_gate, dtype=target_dtype, device=device))

        def forward(self, x: Any) -> Any:
            x_std = (x - self.x_mean) / self.x_scale
            angles = math.pi * torch.tanh(self.encoder(x_std))
            q_feat = self.quantum(angles)
            q_branch = self.q_head(q_feat)
            if self.skip is not None and self.gate is not None:
                g = torch.sigmoid(torch.clamp(self.gate(x_std), -30.0, 30.0))
                return g * q_branch + (1.0 - g) * self.skip(x_std) + self.out_bias
            return q_branch + self.out_bias

        def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
            w_in_np = self.encoder.weight.detach().to("cpu", dtype=torch.float64).numpy().T.copy()
            b_in_np = self.encoder.bias.detach().to("cpu", dtype=torch.float64).numpy().copy()
            qw_np = self.quantum.weights.detach().to("cpu", dtype=torch.float64).numpy().copy()
            wq_np = self.q_head.weight.detach().to("cpu", dtype=torch.float64).numpy().T.copy()
            bo_np = self.out_bias.detach().to("cpu", dtype=torch.float64).numpy().copy()
            ws_np = (
                None
                if self.skip is None
                else self.skip.weight.detach().to("cpu", dtype=torch.float64).numpy().T.copy()
            )
            wg_np = (
                None
                if self.gate is None
                else self.gate.weight.detach().to("cpu", dtype=torch.float64).numpy().T.copy()
            )
            bg_np = (
                None
                if self.gate is None
                else self.gate.bias.detach().to("cpu", dtype=torch.float64).numpy().copy()
            )
            xm_np = self.x_mean.detach().to("cpu", dtype=torch.float64).numpy().copy()
            xs_np = self.x_scale.detach().to("cpu", dtype=torch.float64).numpy().copy()
            return (
                _reconstruct_universal_hybrid_torch_module,
                (
                    self._openqml_config,
                    w_in_np,
                    b_in_np,
                    qw_np,
                    wq_np,
                    bo_np,
                    ws_np,
                    wg_np,
                    bg_np,
                    xm_np,
                    xs_np,
                    str(self.encoder.weight.dtype).replace("torch.", ""),
                    str(self.encoder.weight.device),
                    bool(self.training),
                ),
            )

    mod = _UniversalHybridTorchModule()
    mod.train(bool(training))
    return mod


__all__ = [
    "UnifiedHybridLayer",
    "TorchQuantumLayer",
    "jax_quantum_apply",
    "FlaxQuantumLayer",
    "UniversalHybridConfig",
    "UniversalHybridQuantumAI",
]
