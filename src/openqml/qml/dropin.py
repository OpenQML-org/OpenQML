"""High-level neural layers and tabular estimators for PyTorch, JAX, Flax, and NumPy.

Provides familiar PyTorch / JAX / Flax / scikit-learn interfaces
(`HybridLinear`, `HybridResidualBlock`, `HybridMLP`, `HybridFeatureMap`,
`HybridClassifier`, `HybridRegressor`, `auto_layer`, along with backward-compatible
`QuantumLinear`, `QuantumResidualBlock`, `QuantumFeatureMap`, `QuantumClassifier`,
`QuantumRegressor`) backed by OpenQML's `UnifiedHybridLayer` and exact adjoint VJP.

All deep-learning framework imports (`torch`, `jax`, `flax`) are strictly lazy.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .._random import resolve_seed
from .._shape import CircuitShape, circuit_dimensions
from ..errors import MissingDependencyError, ValidationError
from .unified_hybrid import UnifiedHybridLayer

FrameworkName = Literal["numpy", "torch", "jax", "flax"]

_DENSE_DISPATCH_WIDTH = 16


def _import_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required for .to_torch(). Install with: python -m pip install "
            '"openqml[torch]".'
        ) from exc


def _import_jax() -> tuple[Any, Any]:
    try:
        import jax
        import jax.numpy as jnp

        return jax, jnp
    except ImportError as exc:
        raise MissingDependencyError(
            'JAX is required for .as_jax(). Install with: python -m pip install "openqml[jax]".'
        ) from exc


def _import_flax() -> tuple[Any, Any, Any]:
    try:
        import flax.linen as nn
        import jax
        import jax.numpy as jnp

        return nn, jax, jnp
    except ImportError as exc:
        raise MissingDependencyError(
            "Flax (and JAX) is required for .as_flax(). Install with: python -m pip "
            'install "openqml[flax]".'
        ) from exc


def _validate_positive_int(value: int, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < 1
    ):
        raise ValidationError(f"{name} must be a positive integer; got {value!r}.")
    return int(value)


def _validate_seed(seed: Any) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValidationError(f"seed must be a non-negative integer or None; got {seed!r}.")
    sval = int(seed)
    if sval < 0:
        raise ValidationError(f"seed must be a non-negative integer or None; got {sval}.")
    return sval


def _resolve_latent_and_depth(
    circuit_shape: CircuitShape | None,
    *,
    in_features: int | None,
    hidden_dim: int | None = None,
    n_qubits: int | None = None,
    n_layers: int | None = None,
) -> tuple[int, int]:
    """Resolve internal bottleneck width and depth from pure-ML or legacy kwargs."""

    if hidden_dim is not None and n_qubits is not None and hidden_dim != n_qubits:
        raise ValidationError(
            f"Conflicting width arguments: hidden_dim={hidden_dim} vs n_qubits={n_qubits}. "
            "Pass only hidden_dim."
        )

    width_val = hidden_dim if hidden_dim is not None else n_qubits
    width_name = "hidden_dim" if hidden_dim is not None else "n_qubits"
    if circuit_shape is not None:
        base_dim, base_depth = circuit_dimensions(in_features, circuit_shape)
        if (width_val is not None and width_val != base_dim) or (
            n_layers is not None and n_layers != base_depth
        ):
            raise ValidationError("circuit_shape conflicts with explicit width or depth.")
    elif width_val is None:
        base_dim, base_depth = circuit_dimensions(in_features)
    if width_val is not None:
        width = _validate_positive_int(width_val, width_name)
    else:
        width = base_dim

    if n_layers is not None:
        depth = _validate_positive_int(n_layers, "n_layers")
    else:
        depth = base_depth if circuit_shape is not None else max(1, (width - 1).bit_length())

    return width, depth


def _safe_mean_std(
    arr: np.ndarray, *, axis: int, floor: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    abs_max = np.max(np.abs(arr), axis=axis, keepdims=True)
    if np.any(abs_max > 1e100):
        scale = np.where(abs_max > 1e100, abs_max, 1.0)
        arr_s = arr / scale
        mean_s = np.mean(arr_s, axis=axis, keepdims=True)
        diff_s = arr_s - mean_s
        mean = mean_s * scale
        std = np.sqrt(np.mean(diff_s * diff_s, axis=axis, keepdims=True)) * scale
    else:
        mean = np.mean(arr, axis=axis, keepdims=True)
        diff = arr - mean
        std = np.sqrt(np.mean(diff * diff, axis=axis, keepdims=True))
    return mean, np.where(std < floor, 1.0, std)


def _raise_not_fitted(message: str) -> Any:
    try:
        from sklearn.exceptions import NotFittedError

        class _NotFittedValidationError(ValidationError, NotFittedError):
            pass

        raise _NotFittedValidationError(message)
    except ImportError:
        raise ValidationError(message) from None


def _warn_data_conversion(message: str) -> None:
    try:
        from sklearn.exceptions import DataConversionWarning

        warnings.warn(message, DataConversionWarning, stacklevel=3)
    except ImportError:
        warnings.warn(message, UserWarning, stacklevel=3)


def _validate_array_2d(
    arr: Any,
    name: str,
    *,
    expected_cols: int | None = None,
    allow_1d: bool = False,
) -> tuple[np.ndarray, bool]:
    if hasattr(arr, "toarray") and hasattr(arr, "format"):
        raise TypeError(f"{name} does not accept sparse input; pass a dense numpy array.")
    if (
        hasattr(arr, "detach")
        and hasattr(arr, "requires_grad")
        and getattr(arr, "requires_grad", False)
    ):
        raise ValidationError(
            f"{name} is a differentiable torch.Tensor; call .to_torch() to keep "
            "autograd or pass .detach().cpu().numpy()."
        )
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise ValidationError(f"Complex data not supported for {name}; got dtype {raw.dtype}.")
    if raw.dtype == np.bool_:
        raise ValidationError(f"{name} must be a real numeric array; got dtype {raw.dtype}.")
    try:
        x = np.ascontiguousarray(raw, dtype=np.float64)
    except TypeError as exc:
        raise TypeError(f"{name} must be a numeric array: {exc}") from exc
    except ValueError as exc:
        raise ValidationError(f"{name} must be a numeric array; got {type(arr).__name__}.") from exc
    unbatched = False
    if allow_1d and x.ndim == 1:
        x = x[None, :]
        unbatched = True
    if x.ndim == 1:
        raise ValidationError(
            f"Expected 2D array, got 1D array instead for {name} (shape={x.shape}). "
            "Reshape your data either using array.reshape(-1, 1) if your data has a single "
            "feature or array.reshape(1, -1) if it contains a single sample."
        )
    if x.ndim == 2 and x.shape[0] == 0:
        raise ValidationError(
            f"Found array with 0 sample(s) (shape={x.shape}) while a minimum of 1 is required."
        )
    if x.ndim == 2 and x.shape[1] == 0:
        raise ValidationError(
            f"Found array with 0 feature(s) (shape={x.shape}) while a minimum of 1 is required."
        )
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        expected = (
            f"(batch, {expected_cols})" if expected_cols is not None else "(batch, in_features)"
        )
        raise ValidationError(
            f"{name} expected 2D input tensor of shape {expected}; got {x.shape}."
        )
    if expected_cols is not None and x.shape[1] != expected_cols:
        raise ValidationError(
            f"{name} has {x.shape[1]} features, but estimator is expecting "
            f"{expected_cols} features as input (shape {x.shape})."
        )
    if not np.all(np.isfinite(x)):
        raise ValidationError(f"{name} contains NaN or Inf values.")
    return x, unbatched


def _validate_array_nd(
    arr: Any,
    name: str,
    *,
    expected_cols: int,
) -> tuple[np.ndarray, tuple[int, ...], bool]:
    """Validate 1D, 2D, or ND `(..., in_features)` numeric array."""
    if (
        hasattr(arr, "detach")
        and hasattr(arr, "requires_grad")
        and getattr(arr, "requires_grad", False)
    ):
        raise ValidationError(
            f"{name} is a differentiable torch.Tensor; call .to_torch() to keep "
            "autograd or pass .detach().cpu().numpy()."
        )
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or np.iscomplexobj(raw):
        raise ValidationError(f"{name} must be a real numeric array; got dtype {raw.dtype}.")
    try:
        x = np.ascontiguousarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a numeric array; got {type(arr).__name__}.") from exc
    if x.ndim < 1 or x.size == 0:
        raise ValidationError(
            f"{name} expected 2D input tensor of shape (batch, {expected_cols}); got {x.shape}."
        )
    if x.shape[-1] != expected_cols:
        raise ValidationError(
            f"{name} expected {expected_cols} features (shape (batch, {expected_cols})), "
            f"but got {x.shape[-1]} (shape {x.shape})."
        )
    if not np.all(np.isfinite(x)):
        raise ValidationError(f"{name} contains NaN or Inf values.")
    if x.ndim == 1:
        return x[None, :], (), True
    orig_batch = x.shape[:-1]
    return np.ascontiguousarray(x.reshape(-1, expected_cols)), orig_batch, False


class _ScalableMPSHybridAdapter:
    """Drop-in interfaces over the same reuploading MPS circuit."""

    def __init__(self, n_qubits: int, n_layers: int, *, seed: int | None = None) -> None:
        from ..ir.observables import SparsePauliString
        from .mps_layer import build_mps_brickwall_circuit

        self.n_qubits = int(n_qubits)
        self.n_layers = int(n_layers)
        self._circuit, self._x_params, self._w_params = build_mps_brickwall_circuit(
            self.n_qubits, self.n_layers, self.n_qubits
        )
        self._obs = tuple(
            SparsePauliString(self.n_qubits, ((i, "Z"),)) for i in range(self.n_qubits)
        )
        self.n_params = len(self._w_params)
        self.num_weights = self.n_params
        self.n_outputs = len(self._obs)
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0.0, 0.1, size=(self.n_params,)).astype(np.float64)
        self.init_weights = self.weights.copy()

    def _bond_limit(self):
        from ..compute.kernel import get_compute_kernel
        from ..sim._mps import MPSBackend

        return MPSBackend()._effective_bond_limit(get_compute_kernel()._prepare_budget().max_bytes)

    def forward(self, x: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        w = self.weights if weights is None else np.asarray(weights, dtype=np.float64)
        arr = np.asarray(x, dtype=np.float64)
        single = arr.ndim == 1
        x2d = arr[None, :] if single else arr.reshape(-1, self.n_qubits)
        out = np.empty((x2d.shape[0], self.n_outputs), dtype=np.float64)
        from ..sim._mps import MPSBackend

        mps = MPSBackend()
        for i in range(x2d.shape[0]):
            bind = dict(zip(self._x_params, x2d[i], strict=True))
            bind.update(zip(self._w_params, w, strict=True))
            bc = self._circuit.bind(bind)
            out[i] = np.asarray(np.real(mps.readout(bc, self._obs).values), dtype=np.float64)
        return out[0] if single else out.reshape(*arr.shape[:-1], self.n_outputs)

    def to_torch_layer(self, *, init_weights, dtype):
        from .mps_layer import MPSQuantumLayer

        torch = _import_torch()
        module = MPSQuantumLayer(
            self._circuit,
            self._obs,
            input_parameters=self._x_params,
            weight_parameters=self._w_params,
            max_bond_dimension=self._bond_limit(),
            dtype=dtype,
        )
        with torch.no_grad():
            module.weights.copy_(torch.as_tensor(init_weights, dtype=module.weights.dtype))
        return module

    def as_jax_apply(self):
        from .mps_layer import jax_mps_layer

        apply = jax_mps_layer(
            self._circuit,
            self._obs,
            input_parameters=self._x_params,
            weight_parameters=self._w_params,
            max_bond_dimension=self._bond_limit(),
        )

        def forward(weights, inputs):
            values = apply(inputs.reshape(-1, self.n_qubits), weights)
            return values.reshape(inputs.shape[:-1] + (self.n_outputs,))

        return forward

    def _training_vjp(self, inputs, weights, output_gradient):
        from .mps_layer import _mps_batch_vjp_np

        rows = slice(0, len(inputs))
        cotangent = output_gradient(rows, self.forward(inputs, weights))
        return _mps_batch_vjp_np(
            self._circuit,
            self._obs,
            inputs,
            weights,
            cotangent,
            self._x_params,
            self._w_params,
            self._bond_limit(),
            None,
        )


def _build_dropin_hybrid_layer(
    n_qubits: int,
    n_layers: int,
    *,
    seed: int | None = None,
) -> Any:
    if n_qubits <= _DENSE_DISPATCH_WIDTH:
        return UnifiedHybridLayer.from_dims(n_qubits, n_layers, seed=seed)
    return _ScalableMPSHybridAdapter(n_qubits, n_layers, seed=seed)


def _resolve_torch_dtype(torch_mod: Any, dtype: Any) -> Any:
    if dtype is None:
        return torch_mod.float32
    if isinstance(dtype, str):
        name = dtype.replace("torch.", "")
        if hasattr(torch_mod, name):
            return getattr(torch_mod, name)
        raise ValidationError(f"Unsupported torch dtype string: {dtype!r}.")
    return dtype


@dataclass(frozen=True)
class DropInConfig:
    """Configuration for high-level hybrid layers."""

    in_features: int
    out_features: int
    circuit_shape: CircuitShape | None = None
    residual: bool = True
    bias: bool = True
    hidden_dim: int | None = None

    def __post_init__(self) -> None:
        _validate_positive_int(self.in_features, "in_features")
        _validate_positive_int(self.out_features, "out_features")
        _resolve_latent_and_depth(
            self.circuit_shape, in_features=self.in_features, hidden_dim=self.hidden_dim
        )


@dataclass(frozen=True)
class LayerSummary:
    """Summary metadata for a high-level hybrid layer."""

    layer_type: str
    in_features: int
    out_features: int
    circuit_shape: CircuitShape | None
    latent_dim: int
    total_parameters: int
    residual: bool

    def summary(self) -> str:
        return (
            f"{self.layer_type}(in_features={self.in_features}, out_features={self.out_features}, "
            f"circuit_shape={self.circuit_shape!r}, latent_dim={self.latent_dim}, "
            f"params={self.total_parameters}, residual={self.residual})"
        )

    def __str__(self) -> str:
        return self.summary()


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


def _reconstruct_torch_quantum_linear(
    in_features: int,
    out_features: int,
    circuit_shape: CircuitShape | None,
    residual: bool,
    use_bias: bool,
    has_skip: bool,
    hidden_dim: int,
    n_layers: int,
    dtype_name: str,
    state_dict_np: dict[str, np.ndarray],
    training: bool,
    device_str: str | None = None,
) -> Any:
    """Top-level pickle reconstructor for `_TorchQuantumLinear`."""
    torch = _import_torch()
    dt = getattr(torch, dtype_name, torch.float32)
    base = QuantumLinear(
        in_features,
        out_features,
        hidden_dim=hidden_dim,
        circuit_shape=circuit_shape,
        residual=residual,
        bias=use_bias,
        n_layers=n_layers,
    )
    shortcut_w = None
    if has_skip and in_features == out_features and "skip.weight" in state_dict_np:
        shortcut_w = torch.tensor(state_dict_np["skip.weight"], dtype=dt)
    mod = base.to_torch(dtype=dt, shortcut_weight=shortcut_w)
    state_tensors = {k: torch.tensor(v, dtype=dt) for k, v in state_dict_np.items()}
    mod.load_state_dict(state_tensors)
    dev = _resolve_restore_device(torch, device_str)
    if dev is not None:
        mod = mod.to(device=dev)
    mod.train(training)
    return mod


def _reconstruct_torch_quantum_residual_block(
    in_features: int,
    out_features: int,
    circuit_shape: CircuitShape | None,
    residual_scale: float,
    use_bias: bool,
    hidden_dim: int,
    n_layers: int,
    dtype_name: str,
    state_dict_np: dict[str, np.ndarray],
    training: bool,
    device_str: str | None = None,
) -> Any:
    """Top-level pickle reconstructor for `_TorchQuantumResidualBlock`."""
    torch = _import_torch()
    dt = getattr(torch, dtype_name, torch.float32)
    base = QuantumResidualBlock(
        in_features,
        out_features,
        hidden_dim=hidden_dim,
        circuit_shape=circuit_shape,
        residual_scale=residual_scale,
        bias=use_bias,
        n_layers=n_layers,
    )
    mod = base.to_torch(dtype=dt)
    state_tensors = {k: torch.tensor(v, dtype=dt) for k, v in state_dict_np.items()}
    mod.load_state_dict(state_tensors)
    dev = _resolve_restore_device(torch, device_str)
    if dev is not None:
        mod = mod.to(device=dev)
    mod.train(training)
    return mod


def _reconstruct_torch_hybrid_mlp(
    in_features: int,
    hidden_dim: int,
    out_features: int,
    num_layers: int,
    circuit_shape: CircuitShape | None,
    residual: bool,
    use_bias: bool,
    dropout: float,
    dtype_name: str,
    state_dict_np: dict[str, np.ndarray],
    training: bool,
    device_str: str | None = None,
) -> Any:
    """Top-level pickle reconstructor for `_TorchHybridMLP`."""
    torch = _import_torch()
    dt = getattr(torch, dtype_name, torch.float32)
    base = HybridMLP(
        in_features,
        hidden_dim,
        out_features,
        num_layers=num_layers,
        circuit_shape=circuit_shape,
        residual=residual,
        bias=use_bias,
        dropout=dropout,
    )
    mod = base.to_torch(dtype=dt)
    state_tensors = {k: torch.tensor(v, dtype=dt) for k, v in state_dict_np.items()}
    mod.load_state_dict(state_tensors)
    dev = _resolve_restore_device(torch, device_str)
    if dev is not None:
        mod = mod.to(device=dev)
    mod.train(training)
    return mod


class QuantumLinear:
    """Linear layer with standard ML arguments (`in_features`, `out_features`, `circuit_shape`).

    Aliased as `HybridLinear` for zero-quantum-jargon usage.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        hidden_dim: int | None = None,
        circuit_shape: CircuitShape | None = None,
        residual: bool = True,
        bias: bool = True,
        seed: int | None = None,
        device: Any = None,
        dtype: Any = None,
        n_qubits: int | None = None,
        n_layers: int | None = None,
    ) -> None:
        self.in_features = _validate_positive_int(in_features, "in_features")
        self.out_features = _validate_positive_int(out_features, "out_features")
        width, depth = _resolve_latent_and_depth(
            circuit_shape,
            in_features=self.in_features,
            hidden_dim=hidden_dim,
            n_qubits=n_qubits,
            n_layers=n_layers,
        )
        validated_seed = _validate_seed(seed)
        self.circuit_shape: CircuitShape = (width, depth)
        self.residual = bool(residual)
        self.use_bias = bool(bias)
        self.seed = validated_seed
        self.device = device
        self.dtype = dtype

        self.latent_dim = width
        self.hidden_dim = width
        self.depth = depth
        self.hybrid_layer = _build_dropin_hybrid_layer(width, depth, seed=validated_seed)

        rng = np.random.default_rng(validated_seed)
        self.in_proj = (
            rng.normal(
                0.0, 1.0 / np.sqrt(self.in_features), size=(self.in_features, self.latent_dim)
            )
        ).astype(np.float64)
        self.q_weights = self.hybrid_layer.init_weights.copy()
        self.out_proj = (
            rng.normal(
                0.0, 1.0 / np.sqrt(self.latent_dim), size=(self.latent_dim, self.out_features)
            )
        ).astype(np.float64)
        self.bias = np.zeros(self.out_features, dtype=np.float64) if self.use_bias else None

        if self.residual and self.in_features != self.out_features:
            self.skip_proj: np.ndarray | None = rng.normal(
                0.0, 1.0 / np.sqrt(self.in_features), size=(self.in_features, self.out_features)
            ).astype(np.float64)
        else:
            self.skip_proj = None

    def summary(self) -> LayerSummary:
        total = self.in_proj.size + self.q_weights.size + self.out_proj.size
        if self.bias is not None:
            total += self.bias.size
        if self.skip_proj is not None:
            total += self.skip_proj.size
        return LayerSummary(
            layer_type="QuantumLinear",
            in_features=self.in_features,
            out_features=self.out_features,
            circuit_shape=self.circuit_shape,
            latent_dim=self.latent_dim,
            total_parameters=int(total),
            residual=self.residual,
        )

    def __repr__(self) -> str:
        return self.summary().summary()

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_2d, orig_batch, unbatched = _validate_array_nd(x, "x", expected_cols=self.in_features)
        encoded = np.tanh(x_2d @ self.in_proj) * np.pi
        q_out = self.hybrid_layer.forward(encoded, self.q_weights)
        out = q_out @ self.out_proj
        if self.bias is not None:
            out = out + self.bias[None, :]
        if self.residual:
            skip = x_2d if self.skip_proj is None else (x_2d @ self.skip_proj)
            out = out + skip
        if unbatched:
            return out[0]
        return out.reshape(*orig_batch, self.out_features)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)

    def to_torch(
        self,
        *,
        dtype: Any = None,
        device: Any = None,
        shortcut_weight: Any = None,
        shortcut_bias: Any = None,
    ) -> Any:
        """Return a trainable, picklable `torch.nn.Module` compatible with `nn.Sequential`."""
        torch = _import_torch()
        nn = torch.nn
        hybrid = self.hybrid_layer
        in_proj_np = self.in_proj
        q_w_np = self.q_weights
        out_proj_np = self.out_proj
        bias_np = self.bias
        skip_np = self.skip_proj
        use_residual = self.residual
        in_f = self.in_features
        out_f = self.out_features
        latent = self.latent_dim
        depth = self.depth
        cap = self.circuit_shape
        target_dtype = _resolve_torch_dtype(torch, self.dtype if dtype is None else dtype)
        target_device = self.device if device is None else device

        class _TorchQuantumLinear(nn.Module):
            _openqml_hybrid_wrapper = True

            def __init__(self) -> None:
                super().__init__()
                self.in_features = in_f
                self.out_features = out_f
                self.hidden_dim = latent
                self.circuit_shape = cap
                self.residual = use_residual
                self._depth = depth
                self.in_proj = nn.Linear(in_f, latent, bias=False, dtype=target_dtype)
                self.q_layer = hybrid.to_torch_layer(init_weights=q_w_np, dtype=target_dtype)
                self.out_proj = nn.Linear(
                    latent, out_f, bias=bias_np is not None, dtype=target_dtype
                )
                with torch.no_grad():
                    self.in_proj.weight.copy_(
                        torch.tensor(in_proj_np.T, dtype=self.in_proj.weight.dtype)
                    )
                    self.out_proj.weight.copy_(
                        torch.tensor(out_proj_np.T, dtype=self.out_proj.weight.dtype)
                    )
                    if bias_np is not None and self.out_proj.bias is not None:
                        self.out_proj.bias.copy_(
                            torch.tensor(bias_np, dtype=self.out_proj.bias.dtype)
                        )
                if use_residual and (in_f != out_f or shortcut_weight is not None):
                    self.skip = nn.Linear(in_f, out_f, bias=False, dtype=target_dtype)
                    with torch.no_grad():
                        if shortcut_weight is not None:
                            self.skip.weight.copy_(
                                shortcut_weight.detach().to(dtype=self.skip.weight.dtype)
                            )
                        elif skip_np is not None:
                            self.skip.weight.copy_(
                                torch.tensor(skip_np.T, dtype=self.skip.weight.dtype)
                            )
                else:
                    self.skip = None

                if shortcut_bias is not None and self.out_proj.bias is not None:
                    with torch.no_grad():
                        self.out_proj.bias.copy_(
                            shortcut_bias.detach().to(dtype=self.out_proj.bias.dtype)
                        )

            def forward(self, x: Any) -> Any:
                if not isinstance(x, torch.Tensor) or not x.is_floating_point():
                    raise ValidationError(
                        f"Expected floating-point torch.Tensor of shape (batch, "
                        f"{self.in_features})."
                    )
                if x.ndim < 1 or x.numel() == 0:
                    raise ValidationError(
                        f"Expected non-empty 2D input tensor of shape (batch, {self.in_features}); "
                        f"got shape {tuple(x.shape)}."
                    )
                if x.shape[-1] != self.in_features:
                    raise ValidationError(
                        f"Expected {self.in_features} input features "
                        f"(shape (batch, {self.in_features})), "
                        f"got {x.shape[-1]} (shape {tuple(x.shape)})."
                    )
                orig_shape = tuple(x.shape[:-1])
                x_in = (
                    x.unsqueeze(0) if x.ndim == 1 else x.contiguous().reshape(-1, self.in_features)
                )
                target_dt = x_in.dtype
                w_in = self.in_proj.weight.to(dtype=target_dt, device=x_in.device)
                encoded = torch.tanh(torch.nn.functional.linear(x_in, w_in)) * math.pi
                q_out = self.q_layer(encoded)
                w_out = self.out_proj.weight.to(dtype=target_dt, device=x_in.device)
                b_out = (
                    self.out_proj.bias.to(dtype=target_dt, device=x_in.device)
                    if self.out_proj.bias is not None
                    else None
                )
                y = torch.nn.functional.linear(
                    q_out.to(dtype=target_dt, device=x_in.device), w_out, b_out
                )
                if self.residual:
                    if self.skip is not None:
                        w_skip = self.skip.weight.to(dtype=target_dt, device=x_in.device)
                        y = y + torch.nn.functional.linear(x_in, w_skip).to(y.dtype)
                    else:
                        y = y + x_in.to(y.dtype)
                if x.ndim == 1:
                    return y.squeeze(0)
                return y.reshape(*orig_shape, self.out_features)

            def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
                sd_np = {
                    k: v.detach().cpu().to(torch.float64).contiguous().numpy()
                    for k, v in self.state_dict().items()
                }
                dt_name = str(self.in_proj.weight.dtype).replace("torch.", "")
                return (
                    _reconstruct_torch_quantum_linear,
                    (
                        self.in_features,
                        self.out_features,
                        self.circuit_shape,
                        self.residual,
                        self.out_proj.bias is not None,
                        self.skip is not None,
                        self.hidden_dim,
                        self._depth,
                        dt_name,
                        sd_np,
                        bool(self.training),
                        str(self.in_proj.weight.device),
                    ),
                )

            def extra_repr(self) -> str:
                return (
                    f"in_features={self.in_features}, out_features={self.out_features}, "
                    f"hidden_dim={self.hidden_dim}, circuit_shape={self.circuit_shape!r}, "
                    f"residual={self.residual}"
                )

        mod = _TorchQuantumLinear()
        if target_device is not None:
            mod = mod.to(device=target_device)
        return mod

    def as_jax(self) -> tuple[dict[str, Any], Any]:
        """Return `(init_params, apply_fn)` compatible with `jax.grad` and `optax`."""
        _, jnp = _import_jax()
        q_apply = self.hybrid_layer.as_jax_apply()
        params = {
            "in_proj": jnp.asarray(self.in_proj),
            "q_weights": jnp.asarray(self.q_weights),
            "out_proj": jnp.asarray(self.out_proj),
        }
        if self.bias is not None:
            params["bias"] = jnp.asarray(self.bias)
        if self.skip_proj is not None:
            params["skip_proj"] = jnp.asarray(self.skip_proj)

        use_residual = self.residual
        has_bias = self.bias is not None
        has_skip = self.skip_proj is not None

        def apply_fn(p: dict[str, Any], x: Any) -> Any:
            encoded = jnp.tanh(x @ p["in_proj"]) * jnp.pi
            q_out = q_apply(p["q_weights"], encoded)
            y = q_out @ p["out_proj"]
            if has_bias:
                y = y + p["bias"]
            if use_residual:
                skip = (x @ p["skip_proj"]) if has_skip else x
                y = y + skip
            return y

        return params, apply_fn

    def as_flax(self) -> Any:
        """Return a `flax.linen.Module` wrapping this layer."""
        nn, _, jnp = _import_flax()
        q_apply = self.hybrid_layer.as_jax_apply()
        in_f = self.in_features
        out_f = self.out_features
        latent = self.latent_dim
        n_q_weights = self.hybrid_layer.num_weights
        use_residual = self.residual
        use_bias = self.use_bias

        class _FlaxQuantumLinear(nn.Module):
            @nn.compact
            def __call__(self, x: Any) -> Any:
                in_p = self.param(
                    "in_proj",
                    nn.initializers.lecun_normal(),
                    (in_f, latent),
                )
                q_w = self.param(
                    "q_weights",
                    nn.initializers.uniform(scale=0.1),
                    (n_q_weights,),
                )
                out_p = self.param(
                    "out_proj",
                    nn.initializers.lecun_normal(),
                    (latent, out_f),
                )
                encoded = jnp.tanh(x @ in_p) * jnp.pi
                q_out = q_apply(q_w, encoded)
                y = q_out @ out_p
                if use_bias:
                    b = self.param("bias", nn.initializers.zeros, (out_f,))
                    y = y + b
                if use_residual:
                    if in_f != out_f:
                        sk = self.param("skip_proj", nn.initializers.lecun_normal(), (in_f, out_f))
                        y = y + (x @ sk)
                    else:
                        y = y + x
                return y

        return _FlaxQuantumLinear()


class QuantumResidualBlock:
    """Pre-LayerNorm residual block: `skip(x) + residual_scale * HybridLinear(LayerNorm(x))`.

    Supports both `QuantumResidualBlock(dim, ...)` and
    `QuantumResidualBlock(in_features, out_features, ...)`.
    Aliased as `HybridResidualBlock` for zero-quantum-jargon usage.
    """

    def __init__(
        self,
        dim: int | None = None,
        out_features: int | None = None,
        *,
        in_features: int | None = None,
        hidden_dim: int | None = None,
        circuit_shape: CircuitShape | None = None,
        residual_scale: float = 0.2,
        bias: bool = True,
        seed: int | None = None,
        device: Any = None,
        dtype: Any = None,
        n_qubits: int | None = None,
        n_layers: int | None = None,
    ) -> None:
        if dim is None and in_features is None:
            raise ValidationError("Must specify dim (or in_features) as a positive integer.")
        if dim is not None and in_features is not None and dim != in_features:
            raise ValidationError(
                f"Conflicting input dimensions: dim={dim} vs in_features={in_features}."
            )
        in_dim = _validate_positive_int(dim if dim is not None else in_features, "in_features")  # type: ignore[arg-type]
        out_dim = (
            in_dim if out_features is None else _validate_positive_int(out_features, "out_features")
        )

        width, depth = _resolve_latent_and_depth(
            circuit_shape,
            in_features=in_dim,
            hidden_dim=hidden_dim,
            n_qubits=n_qubits,
            n_layers=n_layers,
        )
        if (
            isinstance(residual_scale, (bool, np.bool_))
            or not isinstance(residual_scale, (int, float, np.integer, np.floating))
            or not math.isfinite(float(residual_scale))
        ):
            raise ValidationError(f"residual_scale must be finite; got {residual_scale!r}.")
        validated_seed = _validate_seed(seed)

        self.dim = in_dim
        self.in_features = in_dim
        self.out_features = out_dim
        self.hidden_dim = width
        self.depth = depth
        self.circuit_shape: CircuitShape = (width, depth)
        self.residual_scale = float(residual_scale)
        self.use_bias = bool(bias)
        self.seed = validated_seed
        self.device = device
        self.dtype = dtype

        self.q_linear = QuantumLinear(
            self.in_features,
            self.out_features,
            hidden_dim=width,
            circuit_shape=circuit_shape,
            residual=False,
            bias=self.use_bias,
            seed=validated_seed,
            device=device,
            dtype=dtype,
            n_layers=depth,
        )
        if self.in_features != self.out_features:
            rng = np.random.default_rng(None if validated_seed is None else validated_seed + 1009)
            self.skip_proj: np.ndarray | None = rng.normal(
                0.0,
                1.0 / np.sqrt(self.in_features),
                size=(self.in_features, self.out_features),
            ).astype(np.float64)
        else:
            self.skip_proj = None

    def summary(self) -> LayerSummary:
        inner = self.q_linear.summary()
        total = inner.total_parameters + (self.skip_proj.size if self.skip_proj is not None else 0)
        return LayerSummary(
            layer_type="QuantumResidualBlock",
            in_features=self.in_features,
            out_features=self.out_features,
            circuit_shape=self.circuit_shape,
            latent_dim=inner.latent_dim,
            total_parameters=int(total),
            residual=True,
        )

    def __repr__(self) -> str:
        return self.summary().summary()

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_2d, orig_batch, unbatched = _validate_array_nd(x, "x", expected_cols=self.in_features)
        abs_max = np.max(np.abs(x_2d), axis=1, keepdims=True)
        if np.any(abs_max > 1e100):
            scale = np.where(abs_max > 1e100, abs_max, 1.0)
            x_s = x_2d / scale
            diff_s = x_s - np.mean(x_s, axis=1, keepdims=True)
            eps_s = np.where(abs_max > 1e100, (np.sqrt(1e-5) / scale) ** 2, 1e-5)
            denom = np.sqrt(np.mean(diff_s * diff_s, axis=1, keepdims=True) + eps_s)
            normed = np.where(denom > 0.0, diff_s / np.where(denom > 0.0, denom, 1.0), 0.0)
        else:
            mean = np.mean(x_2d, axis=1, keepdims=True)
            diff = x_2d - mean
            var = np.mean(diff * diff, axis=1, keepdims=True)
            normed = diff / np.sqrt(var + 1e-5)
        skip = x_2d if self.skip_proj is None else (x_2d @ self.skip_proj)
        out = skip + self.residual_scale * self.q_linear.forward(normed)
        if unbatched:
            return out[0]
        return out.reshape(*orig_batch, self.out_features)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)

    def to_torch(self, *, dtype: Any = None, device: Any = None) -> Any:
        torch = _import_torch()
        nn = torch.nn
        target_dtype = _resolve_torch_dtype(torch, self.dtype if dtype is None else dtype)
        target_device = self.device if device is None else device
        inner_torch = self.q_linear.to_torch(dtype=target_dtype, device=target_device)
        in_f = self.in_features
        out_f = self.out_features
        hidden_d = self.hidden_dim
        depth = self.depth
        cap = self.circuit_shape
        scale = self.residual_scale
        use_bias = self.use_bias
        skip_np = self.skip_proj

        class _TorchQuantumResidualBlock(nn.Module):
            _openqml_hybrid_wrapper = True

            def __init__(self) -> None:
                super().__init__()
                self.dim = in_f
                self.in_features = in_f
                self.out_features = out_f
                self.hidden_dim = hidden_d
                self.circuit_shape = cap
                self.residual_scale = scale
                self._depth = depth
                self._use_bias = use_bias
                self.norm = nn.LayerNorm(in_f, dtype=target_dtype)
                self.q_linear = inner_torch
                if in_f != out_f:
                    self.skip = nn.Linear(in_f, out_f, bias=False, dtype=target_dtype)
                    if skip_np is not None:
                        with torch.no_grad():
                            self.skip.weight.copy_(
                                torch.tensor(skip_np.T, dtype=self.skip.weight.dtype)
                            )
                else:
                    self.skip = None

            def forward(self, x: Any) -> Any:
                if not isinstance(x, torch.Tensor) or not x.is_floating_point():
                    raise ValidationError(
                        f"Expected floating-point torch.Tensor of shape (batch, "
                        f"{self.in_features})."
                    )
                if x.ndim < 1 or x.numel() == 0 or x.shape[-1] != self.in_features:
                    raise ValidationError(
                        f"Expected non-empty input tensor with trailing dim {self.in_features} "
                        f"(e.g. shape (batch, {self.in_features})), got shape {tuple(x.shape)}."
                    )
                compute_dtype = (
                    torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
                )
                normed = nn.functional.layer_norm(
                    x.contiguous().to(compute_dtype),
                    (self.in_features,),
                    self.norm.weight.to(dtype=compute_dtype, device=x.device),
                    self.norm.bias.to(dtype=compute_dtype, device=x.device),
                    1e-5,
                ).to(x.dtype)
                q_out = self.q_linear(normed)
                if self.skip is not None:
                    w_skip = self.skip.weight.to(dtype=x.dtype, device=x.device)
                    base = nn.functional.linear(x.contiguous(), w_skip)
                else:
                    base = x
                return base + self.residual_scale * q_out.to(x.dtype)

            def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
                sd_np = {
                    k: v.detach().cpu().to(torch.float64).contiguous().numpy()
                    for k, v in self.state_dict().items()
                }
                dt_name = str(self.norm.weight.dtype).replace("torch.", "")
                return (
                    _reconstruct_torch_quantum_residual_block,
                    (
                        self.in_features,
                        self.out_features,
                        self.circuit_shape,
                        self.residual_scale,
                        self._use_bias,
                        self.hidden_dim,
                        self._depth,
                        dt_name,
                        sd_np,
                        bool(self.training),
                        str(self.norm.weight.device),
                    ),
                )

            def extra_repr(self) -> str:
                return (
                    f"in_features={self.in_features}, out_features={self.out_features}, "
                    f"hidden_dim={self.hidden_dim}, residual_scale={self.residual_scale}"
                )

        mod = _TorchQuantumResidualBlock()
        if target_device is not None:
            mod = mod.to(device=target_device)
        return mod

    def as_jax(self) -> tuple[dict[str, Any], Any]:
        _, jnp = _import_jax()
        params, inner_apply = self.q_linear.as_jax()
        if self.skip_proj is not None:
            params = dict(params)
            params["block_skip_proj"] = jnp.asarray(self.skip_proj)
        scale = self.residual_scale
        has_skip = self.skip_proj is not None

        def apply_fn(p: dict[str, Any], x: Any) -> Any:
            x_arr = jnp.asarray(x)
            norm_dtype = jnp.result_type(x_arr.dtype, jnp.float32)
            x_norm = x_arr.astype(norm_dtype)
            mean = jnp.mean(x_norm, axis=-1, keepdims=True)
            var = jnp.var(x_norm, axis=-1, keepdims=True)
            normed = ((x_norm - mean) / jnp.sqrt(var + jnp.asarray(1e-5, dtype=norm_dtype))).astype(
                x_arr.dtype
            )
            base = (x_arr @ p["block_skip_proj"]) if has_skip else x_arr
            return base + scale * inner_apply(p, normed)

        return params, apply_fn

    def as_flax(self) -> Any:
        nn, _, _ = _import_flax()
        inner_cls = type(self.q_linear.as_flax())
        scale = self.residual_scale
        in_f = self.in_features
        out_f = self.out_features

        class _FlaxQuantumResidualBlock(nn.Module):
            @nn.compact
            def __call__(self, x: Any) -> Any:
                normed = nn.LayerNorm(name="norm")(x)
                base = (
                    x @ self.param("skip_proj", nn.initializers.lecun_normal(), (in_f, out_f))
                    if in_f != out_f
                    else x
                )
                return base + scale * inner_cls(name="q_linear")(normed)

        return _FlaxQuantumResidualBlock()


class HybridMLP:
    """Zero-quantum-jargon multi-layer neural network with hybrid hidden blocks.

    Works out-of-the-box in NumPy (`forward` / `__call__`) or PyTorch (`.to_torch()`).
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        out_features: int,
        *,
        num_layers: int = 2,
        circuit_shape: CircuitShape | None = None,
        residual: bool = True,
        bias: bool = True,
        dropout: float = 0.0,
        seed: int | None = None,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        self.in_features = _validate_positive_int(in_features, "in_features")
        self.hidden_dim = _validate_positive_int(hidden_dim, "hidden_dim")
        self.out_features = _validate_positive_int(out_features, "out_features")
        self.num_layers = _validate_positive_int(num_layers, "num_layers")
        circuit_dimensions(self.in_features, circuit_shape)
        if (
            isinstance(dropout, (bool, np.bool_))
            or not isinstance(dropout, (int, float, np.integer, np.floating))
            or not math.isfinite(float(dropout))
            or not (0.0 <= float(dropout) < 1.0)
        ):
            raise ValidationError(f"dropout must be in [0.0, 1.0); got {dropout!r}.")
        validated_seed = _validate_seed(seed)
        self.circuit_shape: CircuitShape | None = circuit_shape
        self.residual = bool(residual)
        self.use_bias = bool(bias)
        self.dropout = float(dropout)
        self.seed = validated_seed
        self.device = device
        self.dtype = dtype

        self.blocks: list[QuantumLinear | QuantumResidualBlock] = []
        base_seed = resolve_seed(validated_seed)
        if self.num_layers == 1:
            self.blocks.append(
                QuantumLinear(
                    self.in_features,
                    self.out_features,
                    circuit_shape=circuit_shape,
                    residual=residual,
                    bias=bias,
                    seed=None if seed is None else base_seed,
                    device=device,
                    dtype=dtype,
                )
            )
        else:
            self.blocks.append(
                QuantumLinear(
                    self.in_features,
                    self.hidden_dim,
                    circuit_shape=circuit_shape,
                    residual=residual,
                    bias=bias,
                    seed=None if seed is None else base_seed,
                    device=device,
                    dtype=dtype,
                )
            )
            for idx in range(self.num_layers - 2):
                s = None if seed is None else base_seed + idx + 1
                if residual:
                    self.blocks.append(
                        QuantumResidualBlock(
                            self.hidden_dim,
                            circuit_shape=circuit_shape,
                            bias=bias,
                            seed=s,
                            device=device,
                            dtype=dtype,
                        )
                    )
                else:
                    self.blocks.append(
                        QuantumLinear(
                            self.hidden_dim,
                            self.hidden_dim,
                            circuit_shape=circuit_shape,
                            residual=False,
                            bias=bias,
                            seed=s,
                            device=device,
                            dtype=dtype,
                        )
                    )
            self.blocks.append(
                QuantumLinear(
                    self.hidden_dim,
                    self.out_features,
                    circuit_shape=circuit_shape,
                    residual=False,
                    bias=bias,
                    seed=None if seed is None else base_seed + self.num_layers,
                    device=device,
                    dtype=dtype,
                )
            )

    def summary(self) -> LayerSummary:
        total = sum(b.summary().total_parameters for b in self.blocks)
        return LayerSummary(
            layer_type="HybridMLP",
            in_features=self.in_features,
            out_features=self.out_features,
            circuit_shape=self.circuit_shape,
            latent_dim=self.hidden_dim,
            total_parameters=int(total),
            residual=self.residual,
        )

    def __repr__(self) -> str:
        return self.summary().summary()

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for i, blk in enumerate(self.blocks):
            h = blk.forward(h)
            if i < len(self.blocks) - 1:
                h = np.tanh(h)
        return h

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)

    def to_torch(self, *, dtype: Any = None, device: Any = None) -> Any:
        torch = _import_torch()
        nn = torch.nn
        target_dtype = _resolve_torch_dtype(torch, self.dtype if dtype is None else dtype)
        target_device = self.device if device is None else device
        torch_blocks = [b.to_torch(dtype=target_dtype, device=target_device) for b in self.blocks]

        in_f = self.in_features
        hid = self.hidden_dim
        out_f = self.out_features
        n_layers = self.num_layers
        cap = self.circuit_shape
        use_res = self.residual
        use_bias = self.use_bias
        drop_p = self.dropout

        class _TorchHybridMLP(nn.Module):
            _openqml_hybrid_wrapper = True

            def __init__(self) -> None:
                super().__init__()
                self.in_features = in_f
                self.hidden_dim = hid
                self.out_features = out_f
                self.num_layers = n_layers
                self.circuit_shape = cap
                self.residual = use_res
                self._use_bias = use_bias
                self.dropout_p = drop_p
                self.layers = nn.ModuleList(torch_blocks)
                self.act = nn.Tanh()
                self.drop = nn.Dropout(p=drop_p) if drop_p > 0.0 else nn.Identity()

            def forward(self, x: Any) -> Any:
                h = x
                for idx, layer in enumerate(self.layers):
                    h = layer(h)
                    if idx < len(self.layers) - 1:
                        h = self.drop(self.act(h))
                return h

            def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
                sd_np = {
                    k: v.detach().cpu().to(torch.float64).contiguous().numpy()
                    for k, v in self.state_dict().items()
                }
                first_param = next(self.parameters())
                dt_name = str(first_param.dtype).replace("torch.", "")
                return (
                    _reconstruct_torch_hybrid_mlp,
                    (
                        self.in_features,
                        self.hidden_dim,
                        self.out_features,
                        self.num_layers,
                        self.circuit_shape,
                        self.residual,
                        self._use_bias,
                        self.dropout_p,
                        dt_name,
                        sd_np,
                        bool(self.training),
                        str(first_param.device),
                    ),
                )

            def extra_repr(self) -> str:
                return (
                    f"in_features={self.in_features}, hidden_dim={self.hidden_dim}, "
                    f"out_features={self.out_features}, num_layers={self.num_layers}, "
                    f"circuit_shape={self.circuit_shape!r}"
                )

        mod = _TorchHybridMLP()
        if target_device is not None:
            mod = mod.to(device=target_device)
        return mod


def _make_sklearn_tags(estimator: Any, estimator_type: str) -> Any:
    try:
        from sklearn.utils._tags import (
            ClassifierTags,
            InputTags,
            RegressorTags,
            Tags,
            TargetTags,
            TransformerTags,
        )

        if estimator_type == "classifier":
            return Tags(
                estimator_type="classifier",
                target_tags=TargetTags(required=True),
                input_tags=InputTags(),
                classifier_tags=ClassifierTags(),
            )
        if estimator_type == "regressor":
            return Tags(
                estimator_type="regressor",
                target_tags=TargetTags(required=True),
                input_tags=InputTags(),
                regressor_tags=RegressorTags(),
            )
        return Tags(
            estimator_type="transformer",
            target_tags=TargetTags(required=False),
            input_tags=InputTags(),
            transformer_tags=TransformerTags(),
        )
    except Exception:
        return {"estimator_type": estimator_type}


class QuantumFeatureMap:
    """Scikit-learn style nonlinear feature transformer.

    Aliased as `HybridFeatureMap`.
    """

    def __sklearn_tags__(self) -> Any:
        return _make_sklearn_tags(self, "transformer")

    def __sklearn_is_fitted__(self) -> bool:
        return bool(getattr(self, "_is_fitted", False))

    def __call__(self, X: Any) -> Any:
        return self.transform(X)

    def __init__(
        self,
        in_features: int | None = None,
        out_features: int | None = None,
        *,
        hidden_dim: int | None = None,
        circuit_shape: CircuitShape | None = None,
        seed: int | None = None,
        n_qubits: int | None = None,
        n_layers: int | None = None,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_dim = hidden_dim
        self.circuit_shape = circuit_shape
        self.seed = seed
        self.n_qubits = n_qubits
        self.n_layers = n_layers

    @property
    def latent_dim(self) -> int:
        if "_latent_dim" in self.__dict__:
            return int(self.__dict__["_latent_dim"])
        width, _ = _resolve_latent_and_depth(
            self.circuit_shape,
            in_features=self.in_features,
            hidden_dim=self.hidden_dim,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
        )
        return width

    @property
    def depth(self) -> int:
        if "_depth" in self.__dict__:
            return int(self.__dict__["_depth"])
        _, depth = _resolve_latent_and_depth(
            self.circuit_shape,
            in_features=self.in_features,
            hidden_dim=self.hidden_dim,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
        )
        return depth

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "hidden_dim": self.hidden_dim,
            "circuit_shape": self.circuit_shape,
            "seed": self.seed,
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
        }

    def set_params(self, **params: Any) -> QuantumFeatureMap:
        valid = self.get_params(deep=False)
        for key in params:
            if key not in valid:
                raise ValueError(
                    f"Invalid parameter {key!r} for estimator {type(self).__name__}. "
                    f"Valid parameters are: {sorted(valid)}."
                )
        for key, val in params.items():
            setattr(self, key, val)
        for attr in (
            "_is_fitted",
            "_layer",
            "_mean",
            "_std",
            "_latent_dim",
            "_depth",
            "_resolved_out_features",
            "in_features_",
            "n_features_in_",
            "out_features_",
        ):
            self.__dict__.pop(attr, None)
        return self

    def _validate_and_resolve(self, feature_count: int) -> tuple[int | None, int, int, int, int]:
        in_f = (
            None
            if self.in_features is None
            else _validate_positive_int(self.in_features, "in_features")
        )
        out_f = (
            None
            if self.out_features is None
            else _validate_positive_int(self.out_features, "out_features")
        )
        width, depth = _resolve_latent_and_depth(
            self.circuit_shape,
            in_features=feature_count,
            hidden_dim=self.hidden_dim,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
        )
        validated_seed = _validate_seed(self.seed)
        eff_seed = resolve_seed(validated_seed)
        resolved_out = width if out_f is None else out_f
        return in_f, resolved_out, width, depth, eff_seed

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> QuantumFeatureMap:
        del y
        x_arr, _ = _validate_array_2d(X, "X", expected_cols=self.in_features)
        in_f, resolved_out, width, depth, eff_seed = self._validate_and_resolve(int(x_arr.shape[1]))
        self._latent_dim = width
        self._depth = depth
        self._resolved_out_features = resolved_out
        self.in_features_ = int(x_arr.shape[1])
        self.n_features_in_ = int(x_arr.shape[1])
        self.out_features_ = int(resolved_out)
        self._layer = QuantumLinear(
            self.in_features_,
            resolved_out,
            hidden_dim=width,
            circuit_shape=self.circuit_shape,
            residual=False,
            bias=False,
            seed=eff_seed,
            n_layers=depth,
        )
        self._mean, self._std = _safe_mean_std(x_arr, axis=0, floor=1e-8)
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not getattr(self, "_is_fitted", False) or getattr(self, "_layer", None) is None:
            _raise_not_fitted("HybridFeatureMap must be fitted via .fit(X) before transform().")
        x_arr, _ = _validate_array_2d(X, "X", expected_cols=self.n_features_in_)
        if self._mean is not None and self._std is not None:
            x_arr = (x_arr - self._mean) / self._std
        return self._layer.forward(x_arr)

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def __repr__(self) -> str:
        return (
            f"HybridFeatureMap(in_features={self.in_features}, out_features={self.out_features}, "
            f"circuit_shape={self.circuit_shape!r})"
        )

    def kernel_matrix(self, X1: np.ndarray, X2: np.ndarray | None = None) -> np.ndarray:
        z1 = self.transform(X1)
        z2 = z1 if X2 is None else self.transform(X2)
        z1_n = z1 / np.maximum(np.linalg.norm(z1, axis=1, keepdims=True), 1e-12)
        z2_n = z2 / np.maximum(np.linalg.norm(z2, axis=1, keepdims=True), 1e-12)
        return z1_n @ z2_n.T


class _BaseQuantumEstimator:
    def __init__(
        self,
        in_features: int | None,
        out_features: int | None,
        *,
        hidden_dim: int | None = None,
        circuit_shape: CircuitShape | None = None,
        epochs: int,
        lr: float,
        seed: int | None = None,
        n_qubits: int | None = None,
        n_layers: int | None = None,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_dim = hidden_dim
        self.circuit_shape = circuit_shape
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.n_qubits = n_qubits
        self.n_layers = n_layers

    @property
    def latent_dim(self) -> int:
        if "_latent_dim" in self.__dict__:
            return int(self.__dict__["_latent_dim"])
        width, _ = _resolve_latent_and_depth(
            self.circuit_shape,
            in_features=self.in_features,
            hidden_dim=self.hidden_dim,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
        )
        return width

    @property
    def depth(self) -> int:
        if "_depth" in self.__dict__:
            return int(self.__dict__["_depth"])
        _, depth = _resolve_latent_and_depth(
            self.circuit_shape,
            in_features=self.in_features,
            hidden_dim=self.hidden_dim,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
        )
        return depth

    @property
    def hybrid_layer(self) -> UnifiedHybridLayer:
        if "_hybrid_layer" not in self.__dict__ or self.__dict__["_hybrid_layer"] is None:
            width, depth = _resolve_latent_and_depth(
                self.circuit_shape,
                in_features=self.in_features,
                hidden_dim=self.hidden_dim,
                n_qubits=self.n_qubits,
                n_layers=self.n_layers,
            )
            validated_seed = _validate_seed(self.seed)
            eff_seed = resolve_seed(validated_seed)
            return _build_dropin_hybrid_layer(width, depth, seed=eff_seed)
        return self.__dict__["_hybrid_layer"]

    def _clear_fitted_state(self) -> None:
        for attr in (
            "_is_fitted",
            "_latent_dim",
            "_depth",
            "_hybrid_layer",
            "_in_proj",
            "_q_weights",
            "_out_proj",
            "_out_bias",
            "_mean",
            "_std",
            "_y_mean",
            "_y_std",
            "_squeeze_output",
            "_epochs_val",
            "_lr_val",
            "_eff_seed",
            "in_features_",
            "n_features_in_",
            "out_features_",
            "n_classes_",
            "classes_",
            "loss_history_",
        ):
            self.__dict__.pop(attr, None)

    def _validate_base_params(
        self, feature_count: int
    ) -> tuple[int | None, int, int, int, float, int]:
        in_f = (
            None
            if self.in_features is None
            else _validate_positive_int(self.in_features, "in_features")
        )
        width, depth = _resolve_latent_and_depth(
            self.circuit_shape,
            in_features=feature_count,
            hidden_dim=self.hidden_dim,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
        )
        if (
            isinstance(self.epochs, (bool, np.bool_))
            or not isinstance(self.epochs, (int, np.integer))
            or int(self.epochs) < 1
        ):
            raise ValidationError(f"epochs must be a positive integer; got {self.epochs!r}.")
        if (
            isinstance(self.lr, (bool, np.bool_))
            or not isinstance(self.lr, (int, float, np.integer, np.floating))
            or not math.isfinite(float(self.lr))
            or float(self.lr) <= 0.0
        ):
            raise ValidationError(f"lr must be positive and finite; got {self.lr!r}.")
        validated_seed = _validate_seed(self.seed)
        eff_seed = resolve_seed(validated_seed)
        return in_f, width, depth, int(self.epochs), float(self.lr), eff_seed

    def _init_parameters(
        self,
        in_features: int,
        out_features: int,
        *,
        width: int,
        depth: int,
        eff_seed: int,
    ) -> None:
        self._latent_dim = width
        self._depth = depth
        self._eff_seed = eff_seed
        self._hybrid_layer = _build_dropin_hybrid_layer(width, depth, seed=eff_seed)
        self.in_features_ = int(in_features)
        self.n_features_in_ = int(in_features)
        self.out_features_ = int(out_features)
        rng = np.random.default_rng(eff_seed)
        self._in_proj = (
            rng.normal(0.0, 1.0 / np.sqrt(in_features), size=(in_features, width))
        ).astype(np.float64)
        self._q_weights = self._hybrid_layer.init_weights.copy()
        self._out_proj = (rng.normal(0.0, 0.25, size=(width, out_features))).astype(np.float64)
        self._out_bias = np.zeros(out_features, dtype=np.float64)

    def __sklearn_is_fitted__(self) -> bool:
        return bool(getattr(self, "_is_fitted", False))

    def _standardize(self, x_arr: np.ndarray) -> np.ndarray:
        mean = getattr(self, "_mean", None)
        std = getattr(self, "_std", None)
        if mean is None or std is None:
            return x_arr
        return (x_arr - mean) / std

    def _forward_logits(self, x_std: np.ndarray) -> np.ndarray:
        encoded = np.tanh(x_std @ self._in_proj) * np.pi
        q_out = self._hybrid_layer.forward(encoded, self._q_weights)
        return q_out @ self._out_proj + self._out_bias

    def _train_loop(
        self,
        X: np.ndarray,
        loss_and_grad_fn: Any,
        *,
        epochs: int,
        lr: float,
    ) -> None:
        self._mean, self._std = _safe_mean_std(X, axis=0, floor=1e-8)
        x_std = self._standardize(X)

        params = [self._in_proj, self._q_weights, self._out_proj, self._out_bias]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        d_out_proj = np.empty_like(self._out_proj)
        d_out_bias = np.empty_like(self._out_bias)

        def output_gradient(rows: slice, q_out: np.ndarray) -> np.ndarray:
            nonlocal epoch_loss
            logits = q_out @ self._out_proj + self._out_bias
            loss, d_logits = loss_and_grad_fn(logits, rows)
            epoch_loss += loss
            d_out_proj[:] += q_out.T @ d_logits
            d_out_bias[:] += d_logits.sum(axis=0)
            return d_logits @ self._out_proj.T

        self.loss_history_ = []
        for step in range(1, epochs + 1):
            epoch_loss = 0.0
            d_out_proj.fill(0)
            d_out_bias.fill(0)
            tanh_pre = np.tanh(x_std @ self._in_proj)
            d_encoded, d_q_weights = self._hybrid_layer._training_vjp(
                tanh_pre * np.pi, self._q_weights, output_gradient
            )
            self.loss_history_.append(float(epoch_loss))
            d_pre_act = d_encoded * np.pi * (1.0 - tanh_pre**2)
            d_in_proj = x_std.T @ d_pre_act

            grads = [d_in_proj, d_q_weights, d_out_proj, d_out_bias]
            for idx, (p, g) in enumerate(zip(params, grads, strict=False)):
                m[idx] = beta1 * m[idx] + (1.0 - beta1) * g
                v[idx] = beta2 * v[idx] + (1.0 - beta2) * (g * g)
                m_hat = m[idx] / (1.0 - beta1**step)
                v_hat = v[idx] / (1.0 - beta2**step)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        self._is_fitted = True


class QuantumClassifier(_BaseQuantumEstimator):
    """3-line scikit-learn style classifier powered by OpenQML exact adjoint VJP.

    Aliased as `HybridClassifier`. Both `in_features` and `n_classes` can be
    omitted to auto-infer from `fit(X, y)`.
    """

    def __sklearn_tags__(self) -> Any:
        return _make_sklearn_tags(self, "classifier")

    def __init__(
        self,
        in_features: int | None = None,
        n_classes: int | None = None,
        *,
        hidden_dim: int | None = None,
        circuit_shape: CircuitShape | None = None,
        epochs: int,
        lr: float,
        seed: int | None = None,
        n_qubits: int | None = None,
        n_layers: int | None = None,
    ) -> None:
        self.in_features = in_features
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.circuit_shape = circuit_shape
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.n_qubits = n_qubits
        self.n_layers = n_layers

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {
            "in_features": self.in_features,
            "n_classes": self.n_classes,
            "hidden_dim": self.hidden_dim,
            "circuit_shape": self.circuit_shape,
            "epochs": self.epochs,
            "lr": self.lr,
            "seed": self.seed,
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
        }

    def set_params(self, **params: Any) -> QuantumClassifier:
        valid = self.get_params(deep=False)
        for key in params:
            if key not in valid:
                raise ValueError(
                    f"Invalid parameter {key!r} for estimator {type(self).__name__}. "
                    f"Valid parameters are: {sorted(valid)}."
                )
        for key, val in params.items():
            setattr(self, key, val)
        self._clear_fitted_state()
        return self

    def __repr__(self) -> str:
        return (
            f"HybridClassifier(in_features={self.in_features}, n_classes={self.n_classes}, "
            f"circuit_shape={self.circuit_shape!r}, epochs={self.epochs})"
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> QuantumClassifier:
        if y is None:
            raise ValidationError(
                "HybridClassifier requires y to be passed, but the target y is None."
            )
        x_arr, _ = _validate_array_2d(X, "X", expected_cols=self.in_features)
        in_f, width, depth, epochs_val, lr_val, eff_seed = self._validate_base_params(
            int(x_arr.shape[1])
        )
        n_classes_param = self.n_classes
        if n_classes_param is not None:
            if (
                isinstance(n_classes_param, (bool, np.bool_))
                or not isinstance(n_classes_param, (int, np.integer))
                or int(n_classes_param) < 2
            ):
                raise ValidationError(
                    f"n_classes must be an integer >= 2; got {n_classes_param!r}."
                )
            n_classes_param = int(n_classes_param)
        y_arr = np.asarray(y)
        if y_arr.ndim == 2 and y_arr.shape[1] == 1:
            _warn_data_conversion(
                "A column-vector y was passed when a 1d array was expected. "
                "Please change the shape of y to (n_samples,), for example using ravel()."
            )
            y_arr = y_arr.ravel()
        if y_arr.ndim != 1 or y_arr.shape[0] != x_arr.shape[0]:
            raise ValidationError(
                f"y must be 1D with length {x_arr.shape[0]}; got shape {y_arr.shape}."
            )
        if x_arr.shape[0] < 2:
            raise ValidationError(
                "Found array with 1 sample(s) (n_samples = 1); classifier requires at least "
                "2 samples and 2 distinct classes."
            )
        if np.iscomplexobj(y_arr):
            raise ValidationError("Complex data not supported: class labels cannot be complex.")
        is_int_like = False
        if np.issubdtype(y_arr.dtype, np.floating):
            if (
                not np.all(np.isfinite(y_arr))
                or not np.all(y_arr == np.floor(y_arr))
                or np.any((y_arr < -9223372036854775808.0) | (y_arr >= 9223372036854775808.0))
            ):
                raise ValidationError(
                    "Unknown label type: continuous. Class labels must be discrete values "
                    "(strings, booleans, or finite integers)."
                )
            y_norm = y_arr.astype(np.int64)
            is_int_like = True
        elif np.issubdtype(y_arr.dtype, np.unsignedinteger):
            if np.any(y_arr > np.iinfo(np.int64).max):
                raise ValidationError("Class labels must be within int64 range.")
            y_norm = y_arr.astype(np.int64)
            is_int_like = True
        elif np.issubdtype(y_arr.dtype, np.signedinteger):
            y_norm = y_arr.astype(np.int64)
            is_int_like = True
        elif y_arr.dtype == object:
            try:
                unique_classes, y_inv = np.unique(y_arr, return_inverse=True)
            except TypeError as exc:
                raise ValidationError(
                    "Unknown label type: y contains uncomparable object elements."
                ) from exc
            y_norm = y_arr
        else:
            y_norm = y_arr

        if y_arr.dtype != object:
            unique_classes, y_inv = np.unique(y_norm, return_inverse=True)
        if len(unique_classes) < 2:
            raise ValidationError(
                "Classifier requires at least 2 distinct classes in y to fit (found 1 class)."
            )
        if n_classes_param is None:
            classes = unique_classes
            n_classes_fit = int(len(unique_classes))
            y_idx = y_inv.astype(np.int64)
        else:
            if is_int_like and np.all((y_norm >= 0) & (y_norm < n_classes_param)):
                classes = np.arange(n_classes_param, dtype=np.int64)
                n_classes_fit = n_classes_param
                y_idx = y_norm.astype(np.int64)
            elif len(unique_classes) == n_classes_param:
                classes = unique_classes
                n_classes_fit = n_classes_param
                y_idx = y_inv.astype(np.int64)
            else:
                raise ValidationError(
                    f"Class labels must match {n_classes_param} distinct classes."
                )

        self.classes_ = classes
        self.n_classes_ = n_classes_fit
        self._init_parameters(
            x_arr.shape[1], n_classes_fit, width=width, depth=depth, eff_seed=eff_seed
        )
        n = x_arr.shape[0]

        def _loss_and_grad(logits: np.ndarray, rows: slice) -> tuple[float, np.ndarray]:
            targets = np.arange(len(logits)), y_idx[rows]
            logits -= logits.max(axis=1, keepdims=True)
            target_logits = logits[targets]
            np.exp(logits, out=logits)
            normalizer = logits.sum(axis=1)
            loss = float(np.sum(np.log(normalizer) - target_logits)) / n
            logits /= normalizer[:, None]
            logits[targets] -= 1.0
            logits /= n
            return loss, logits

        self._train_loop(x_arr, _loss_and_grad, epochs=epochs_val, lr=lr_val)
        return self

    def _predict_logits(self, X: np.ndarray) -> np.ndarray:
        if not getattr(self, "_is_fitted", False):
            _raise_not_fitted("Classifier must be fitted via .fit(X, y) before predict().")
        x_arr, _ = _validate_array_2d(X, "X", expected_cols=self.n_features_in_)
        return self._forward_logits(self._standardize(x_arr))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self._predict_logits(X)
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        return logits

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = np.argmax(self._predict_logits(X), axis=1)
        return self.classes_[idx]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = self.predict(X)
        y_raw = np.asarray(y)
        if y_raw.ndim == 2 and y_raw.shape[1] == 1:
            y_raw = y_raw[:, 0]
        if y_raw.ndim != 1 or y_raw.shape != preds.shape:
            raise ValidationError(
                f"y shape {y_raw.shape} does not match predictions {preds.shape}."
            )
        if np.iscomplexobj(y_raw):
            raise ValidationError("Complex data not supported: class labels cannot be complex.")
        if np.issubdtype(y_raw.dtype, np.floating):
            if (
                not np.all(np.isfinite(y_raw))
                or not np.all(y_raw == np.floor(y_raw))
                or np.any((y_raw < -9223372036854775808.0) | (y_raw >= 9223372036854775808.0))
            ):
                raise ValidationError(
                    "Unknown label type: continuous. Class labels must be discrete values "
                    "(strings, booleans, or finite integers)."
                )
            y_arr = y_raw.astype(np.int64)
        elif np.issubdtype(y_raw.dtype, np.unsignedinteger):
            if np.any(y_raw > np.iinfo(np.int64).max):
                raise ValidationError("Class labels must be within int64 range.")
            y_arr = y_raw.astype(np.int64)
        else:
            y_arr = y_raw
        return float(np.mean(preds == y_arr))


class QuantumRegressor(_BaseQuantumEstimator):
    """3-line scikit-learn style regressor powered by OpenQML exact adjoint VJP.

    Aliased as `HybridRegressor`. `in_features` can be omitted to auto-infer on `fit(X, y)`.
    """

    def __sklearn_tags__(self) -> Any:
        return _make_sklearn_tags(self, "regressor")

    def __init__(
        self,
        in_features: int | None = None,
        out_features: int = 1,
        *,
        hidden_dim: int | None = None,
        circuit_shape: CircuitShape | None = None,
        epochs: int,
        lr: float,
        seed: int | None = None,
        n_qubits: int | None = None,
        n_layers: int | None = None,
    ) -> None:
        if out_features is None:
            raise ValidationError("out_features must be a positive integer.")
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_dim = hidden_dim
        self.circuit_shape = circuit_shape
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.n_qubits = n_qubits
        self.n_layers = n_layers

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "hidden_dim": self.hidden_dim,
            "circuit_shape": self.circuit_shape,
            "epochs": self.epochs,
            "lr": self.lr,
            "seed": self.seed,
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
        }

    def set_params(self, **params: Any) -> QuantumRegressor:
        valid = self.get_params(deep=False)
        for key in params:
            if key not in valid:
                raise ValueError(
                    f"Invalid parameter {key!r} for estimator {type(self).__name__}. "
                    f"Valid parameters are: {sorted(valid)}."
                )
        for key, val in params.items():
            setattr(self, key, val)
        self._clear_fitted_state()
        return self

    def __repr__(self) -> str:
        return (
            f"HybridRegressor(in_features={self.in_features}, out_features={self.out_features}, "
            f"circuit_shape={self.circuit_shape!r}, epochs={self.epochs})"
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> QuantumRegressor:
        if y is None:
            raise ValidationError(
                "HybridRegressor requires y to be passed, but the target y is None."
            )
        x_arr, _ = _validate_array_2d(X, "X", expected_cols=self.in_features)
        in_f, width, depth, epochs_val, lr_val, eff_seed = self._validate_base_params(
            int(x_arr.shape[1])
        )
        out_f = _validate_positive_int(self.out_features, "out_features")
        y_in = np.asarray(y)
        if np.iscomplexobj(y_in):
            raise ValidationError("Complex data not supported for y.")
        if y_in.dtype == np.bool_ or y_in.dtype.kind in ("U", "S", "O"):
            raise ValidationError("Unknown label type: y must be a finite real numeric array.")
        try:
            y_raw = np.asarray(y_in, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "Unknown label type: y must be a finite real numeric array."
            ) from exc
        if y_raw.ndim == 2 and y_raw.shape == (x_arr.shape[0], 1) and out_f == 1:
            _warn_data_conversion(
                "A column-vector y was passed when a 1d array was expected. "
                "Please change the shape of y to (n_samples,), for example using ravel()."
            )
            y_arr = y_raw
            self._squeeze_output = False
        elif y_raw.ndim == 1 and out_f == 1 and y_raw.shape[0] == x_arr.shape[0]:
            y_arr = y_raw[:, None]
            self._squeeze_output = True
        elif y_raw.ndim == 2 and y_raw.shape == (x_arr.shape[0], out_f):
            y_arr = y_raw
            self._squeeze_output = False
        else:
            raise ValidationError(
                f"y must have shape ({x_arr.shape[0]}, {out_f}); got {y_raw.shape}."
            )
        if not np.all(np.isfinite(y_arr)):
            raise ValidationError("y contains NaN or Inf values.")

        self._init_parameters(x_arr.shape[1], out_f, width=width, depth=depth, eff_seed=eff_seed)

        self._y_mean, self._y_std = _safe_mean_std(y_arr, axis=0, floor=1e-8)
        y_norm = (y_arr - self._y_mean) / self._y_std
        n = float(x_arr.shape[0] * out_f)

        def _loss_and_grad(preds: np.ndarray, rows: slice) -> tuple[float, np.ndarray]:
            diff = preds - y_norm[rows]
            loss = float(np.sum(diff * diff)) / n
            d_preds = (2.0 / n) * diff
            return loss, d_preds

        self._train_loop(x_arr, _loss_and_grad, epochs=epochs_val, lr=lr_val)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not getattr(self, "_is_fitted", False):
            _raise_not_fitted("Regressor must be fitted via .fit(X, y) before predict().")
        x_arr, _ = _validate_array_2d(X, "X", expected_cols=self.n_features_in_)
        preds_norm = self._forward_logits(self._standardize(x_arr))
        preds = preds_norm * self._y_std + self._y_mean
        return preds[:, 0] if self._squeeze_output else preds

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = self.predict(X)
        y_raw = np.asarray(y)
        if np.iscomplexobj(y_raw):
            raise ValidationError("Complex data not supported for y.")
        if y_raw.dtype == np.bool_:
            raise ValidationError("Unknown label type: y must be a finite real numeric array.")
        try:
            y_arr = np.asarray(y_raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "Unknown label type: y must be a finite real numeric array."
            ) from exc
        if not np.all(np.isfinite(y_arr)):
            raise ValidationError("y contains NaN or Inf values.")
        if preds.ndim == 1 and y_arr.ndim == 2 and y_arr.shape[1] == 1:
            y_arr = y_arr[:, 0]
        elif preds.ndim == 2 and preds.shape[1] == 1 and y_arr.ndim == 1:
            y_arr = y_arr[:, None]
        if preds.shape != y_arr.shape:
            raise ValidationError(
                f"y shape {y_arr.shape} does not match predictions {preds.shape}."
            )
        ss_res = float(np.sum((y_arr - preds) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr, axis=0)) ** 2))
        if ss_tot <= 1e-12:
            return 1.0 if ss_res <= 1e-12 else 0.0
        return float(1.0 - ss_res / ss_tot)


# Zero-quantum-jargon aliases
HybridLinear = QuantumLinear
HybridResidualBlock = QuantumResidualBlock
HybridFeatureMap = QuantumFeatureMap
HybridClassifier = QuantumClassifier
HybridRegressor = QuantumRegressor


def auto_layer(
    in_features: int,
    out_features: int | None = None,
    *,
    hidden_dim: int | None = None,
    circuit_shape: CircuitShape | None = None,
    residual: bool = True,
    bias: bool = True,
    framework: FrameworkName = "numpy",
    seed: int | None = None,
    device: Any = None,
    dtype: Any = None,
) -> Any:
    """Factory that builds a hybrid layer from standard ML arguments.

    Parameters
    ----------
    in_features:
        Input feature dimension.
    out_features:
        Output feature dimension (defaults to `in_features`).
    hidden_dim:
        Optional internal bottleneck width (inferred from input width when omitted).
    circuit_shape:
        Explicit (qubits, layers). Omit to infer both from the input width.
    residual:
        Whether to include a residual skip connection (recommended for deep nets).
    bias:
        Whether to include a learnable output bias.
    framework:
        Target backend: `"numpy"` (default), `"torch"`, `"jax"`, or `"flax"`.
    seed, device, dtype:
        Standard ML initialization and placement arguments.
    """
    in_f = _validate_positive_int(in_features, "in_features")
    out_f = in_f if out_features is None else _validate_positive_int(out_features, "out_features")
    seed = _validate_seed(seed)

    if framework not in ("numpy", "torch", "jax", "flax"):
        raise ValidationError(
            f"framework must be one of ('numpy', 'torch', 'jax', 'flax'); got {framework!r}."
        )

    if residual and in_f == out_f:
        layer: Any = HybridResidualBlock(
            in_f,
            out_f,
            hidden_dim=hidden_dim,
            circuit_shape=circuit_shape,
            bias=bias,
            seed=seed,
            device=device,
            dtype=dtype,
        )
    else:
        layer = HybridLinear(
            in_f,
            out_f,
            hidden_dim=hidden_dim,
            circuit_shape=circuit_shape,
            residual=residual,
            bias=bias,
            seed=seed,
            device=device,
            dtype=dtype,
        )

    if framework == "torch":
        return layer.to_torch(dtype=dtype, device=device)
    if framework == "jax":
        return layer.as_jax()
    if framework == "flax":
        return layer.as_flax()
    return layer


__all__ = [
    "CircuitShape",
    "DropInConfig",
    "LayerSummary",
    "QuantumLinear",
    "QuantumResidualBlock",
    "QuantumFeatureMap",
    "QuantumClassifier",
    "QuantumRegressor",
    "HybridLinear",
    "HybridResidualBlock",
    "HybridMLP",
    "HybridFeatureMap",
    "HybridClassifier",
    "HybridRegressor",
    "auto_layer",
]
