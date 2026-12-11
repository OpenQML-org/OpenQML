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

    def _build_batched_weight_bindings(
        self, x_arr: np.ndarray, w_batch: np.ndarray
    ) -> dict[str, np.ndarray]:
        bindings: dict[str, np.ndarray] = {
            name: x_arr[:, i] for i, name in enumerate(self.input_parameters)
        }
        for j, name in enumerate(self.weight_parameters):
            bindings[name] = w_batch[:, j]
        return bindings

    def forward(self, inputs: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        """Evaluate layer outputs `(batch, out_features)` (or `(out_features,)` if 1D)."""
        x_arr, w_arr, unbatched = self._prepare_inputs_weights(inputs, weights)
        bindings = self._build_bindings(x_arr, w_arr)
        out = np.asarray(
            self.plan.expectations(bindings, batch_size=x_arr.shape[0]), dtype=np.float64
        )
        return out[0] if unbatched else out

    def _forward_batched_weights(self, inputs: np.ndarray, weights_batch: np.ndarray) -> np.ndarray:
        """Evaluate `(batch, out_features)` with per-sample weight rows `(batch, num_weights)`."""
        x_arr = np.ascontiguousarray(inputs, dtype=np.float64)
        w_arr = np.ascontiguousarray(weights_batch, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[0] < 1 or x_arr.shape[1] != self.num_inputs:
            raise ValidationError(
                f"Expected 2D input tensor of shape (batch, {self.num_inputs}); got {x_arr.shape}."
            )
        if w_arr.shape != (x_arr.shape[0], self.num_weights):
            raise ValidationError(
                f"Expected weights_batch shape {(x_arr.shape[0], self.num_weights)}; "
                f"got {w_arr.shape}."
            )
        if not np.isfinite(x_arr).all() or not np.isfinite(w_arr).all():
            raise ValidationError("inputs or weights_batch contains NaN or Inf values.")
        bindings = self._build_batched_weight_bindings(x_arr, w_arr)
        return np.asarray(
            self.plan.expectations(bindings, batch_size=x_arr.shape[0]), dtype=np.float64
        )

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

    def _vjp_batched_weights(
        self,
        inputs: np.ndarray,
        weights_batch: np.ndarray,
        cotangents: np.ndarray,
        *,
        need_input_grad: bool = True,
        need_weight_grad: bool = True,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Compute unreduced `(d_inputs, d_weights_batch)` for per-sample weights `(B, W)`."""
        x_arr = np.ascontiguousarray(inputs, dtype=np.float64)
        w_arr = np.ascontiguousarray(weights_batch, dtype=np.float64)
        cot = np.ascontiguousarray(cotangents, dtype=np.float64)
        bsz = x_arr.shape[0]
        if cot.shape != (bsz, self.num_outputs):
            raise ValidationError(
                f"Expected output gradient shape {(bsz, self.num_outputs)}; got {cot.shape}."
            )
        if not need_input_grad and not need_weight_grad:
            return None, None

        bindings = self._build_batched_weight_bindings(x_arr, w_arr)
        if need_input_grad and need_weight_grad:
            vjp_all = np.asarray(
                self.plan.vjp(bindings, cot, batch_size=bsz),
                dtype=np.float64,
            )
            return vjp_all[:, : self.num_inputs], vjp_all[:, self.num_inputs :]
        if need_input_grad:
            dx = np.asarray(
                self.plan.vjp(bindings, cot, parameters=self.input_parameters, batch_size=bsz),
                dtype=np.float64,
            )
            return dx, None
        dw = np.asarray(
            self.plan.vjp(bindings, cot, parameters=self.weight_parameters, batch_size=bsz),
            dtype=np.float64,
        )
        return None, dw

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


def _reconstruct_torch_quantum_module(
    hybrid_layer: UnifiedHybridLayer,
    weights_np: np.ndarray,
    dtype_name: str,
    training: bool,
    requires_grad: bool = True,
) -> Any:
    """Top-level pickle reconstructor for `_TorchQuantumModule`."""
    torch = _import_torch()
    dtype = getattr(torch, dtype_name, torch.float64)
    mod = TorchQuantumLayer(hybrid_layer, init_weights=weights_np, dtype=dtype)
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


__all__ = [
    "UnifiedHybridLayer",
    "TorchQuantumLayer",
    "jax_quantum_apply",
    "FlaxQuantumLayer",
]
