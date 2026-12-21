"""10-minute quickstart assistant for OpenQML.

Provides classical-friendly configuration recommendation (`suggest_config`),
in-place PyTorch model wrapping (`embed_quantum_layer` / `embed_hybrid_layer`),
PyTorch hybrid builders (`HybridLinear`, `HybridResidualBlock`,
`HybridMLP`, `HybridClassifier`, `HybridRegressor`, `auto_layer`).

All deep-learning framework imports (`torch`, `jax`, `flax`) are strictly lazy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._shape import CircuitShape, circuit_dimensions
from .errors import MissingDependencyError, ValidationError
from .qml import dropin as _dropin
from .qml.dropin import (
    HybridClassifier,
    HybridRegressor,
    auto_layer,
)


def _import_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required for embed_quantum_layer / HybridLinear / HybridResidualBlock. "
            'Install with: python -m pip install "openqml[torch]".'
        ) from exc


def _validate_seed(seed: Any, *, allow_none: bool = True) -> int | None:
    if seed is None:
        if allow_none:
            return None
        raise ValidationError("seed must be a non-negative integer; got None.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValidationError(f"seed must be a non-negative integer; got {seed!r}.")
    sval = int(seed)
    if sval < 0:
        raise ValidationError(f"seed must be a non-negative integer; got {sval}.")
    return sval


@dataclass(frozen=True)
class AutoConfig:
    """Classical-friendly recommendation returned by `suggest_config`."""

    in_features: int
    out_features: int
    circuit_shape: CircuitShape
    n_qubits: int
    n_layers: int
    latent_dim: int
    residual_recommended: bool
    rationale: str

    @property
    def hidden_dim(self) -> int:
        """Alias for `latent_dim`."""
        return self.latent_dim

    def summary(self) -> str:
        return (
            f"AutoConfig(circuit_shape={self.circuit_shape!r}, "
            f"in={self.in_features} -> out={self.out_features}, "
            f"hidden_dim={self.latent_dim}, "
            f"residual={self.residual_recommended})"
        )

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()


def suggest_config(
    in_features: int,
    out_features: int,
    *,
    circuit_shape: CircuitShape | None = None,
) -> AutoConfig:
    """Resolve a circuit width and depth from input features or explicit dimensions."""
    if (
        isinstance(in_features, (bool, np.bool_))
        or not isinstance(in_features, (int, np.integer))
        or int(in_features) < 1
    ):
        raise ValidationError(f"in_features must be a positive integer; got {in_features!r}.")
    if (
        isinstance(out_features, (bool, np.bool_))
        or not isinstance(out_features, (int, np.integer))
        or int(out_features) < 1
    ):
        raise ValidationError(f"out_features must be a positive integer; got {out_features!r}.")
    in_features = int(in_features)
    out_features = int(out_features)
    width, depth = circuit_dimensions(in_features, circuit_shape)
    return AutoConfig(
        in_features=in_features,
        out_features=out_features,
        circuit_shape=(width, depth),
        n_qubits=width,
        n_layers=depth,
        latent_dim=width,
        residual_recommended=in_features == out_features,
        rationale="Explicit circuit dimensions."
        if circuit_shape is not None
        else "Width indexes features and a reference state. Depth follows a binary reduction.",
    )


def _make_torch_dropin_module(
    in_features: int,
    out_features: int,
    *,
    hidden_dim: int | None = None,
    circuit_shape: CircuitShape | None = None,
    residual: bool = True,
    residual_scale: float = 0.2,
    bias: bool = True,
    seed: int | None = None,
    dtype: Any = None,
    device: Any = None,
    shortcut_weight: Any = None,
    shortcut_bias: Any = None,
    n_qubits: int | None = None,
    n_layers: int | None = None,
) -> Any:
    """Create a picklable `torch.nn.Module` by delegating directly to `openqml.qml.dropin`."""
    torch = _import_torch()
    seed = _validate_seed(seed, allow_none=True)
    target_dtype = torch.float32 if dtype is None else dtype

    if residual and shortcut_weight is None:
        mod = _dropin.QuantumResidualBlock(
            in_features,
            out_features,
            hidden_dim=hidden_dim,
            circuit_shape=circuit_shape,
            residual_scale=residual_scale,
            bias=bias,
            seed=seed,
            device=device,
            dtype=target_dtype,
            n_qubits=n_qubits,
            n_layers=n_layers,
        )
        return mod.to_torch(dtype=target_dtype, device=device)

    mod_lin = _dropin.QuantumLinear(
        in_features,
        out_features,
        hidden_dim=hidden_dim,
        circuit_shape=circuit_shape,
        residual=residual,
        bias=bias,
        seed=seed,
        device=device,
        dtype=target_dtype,
        n_qubits=n_qubits,
        n_layers=n_layers,
    )
    return mod_lin.to_torch(
        dtype=target_dtype,
        device=device,
        shortcut_weight=shortcut_weight,
        shortcut_bias=shortcut_bias,
    )


def QuantumLinear(
    in_features: int,
    out_features: int,
    *,
    hidden_dim: int | None = None,
    circuit_shape: CircuitShape | None = None,
    residual: bool = False,
    bias: bool = True,
    seed: int | None = None,
    dtype: Any = None,
    device: Any = None,
    n_qubits: int | None = None,
    n_layers: int | None = None,
) -> Any:
    """PyTorch linear module delegating to `openqml.qml.dropin.QuantumLinear`."""
    return _make_torch_dropin_module(
        in_features,
        out_features,
        hidden_dim=hidden_dim,
        circuit_shape=circuit_shape,
        residual=residual,
        bias=bias,
        seed=seed,
        dtype=dtype,
        device=device,
        n_qubits=n_qubits,
        n_layers=n_layers,
    )


def QuantumResidualBlock(
    in_features: int,
    out_features: int | None = None,
    *,
    hidden_dim: int | None = None,
    circuit_shape: CircuitShape | None = None,
    residual_scale: float = 0.2,
    bias: bool = True,
    seed: int | None = None,
    dtype: Any = None,
    device: Any = None,
    n_qubits: int | None = None,
    n_layers: int | None = None,
) -> Any:
    """PyTorch residual block delegating to `openqml.qml.dropin.QuantumResidualBlock`."""
    out_dim = in_features if out_features is None else out_features
    return _make_torch_dropin_module(
        in_features,
        out_dim,
        hidden_dim=hidden_dim,
        circuit_shape=circuit_shape,
        residual=True,
        residual_scale=residual_scale,
        bias=bias,
        seed=seed,
        dtype=dtype,
        device=device,
        n_qubits=n_qubits,
        n_layers=n_layers,
    )


def HybridMLP(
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
    dtype: Any = None,
    device: Any = None,
) -> Any:
    """PyTorch MLP builder delegating to `openqml.qml.dropin.HybridMLP`."""
    torch = _import_torch()
    target_dtype = torch.float32 if dtype is None else dtype
    mlp = _dropin.HybridMLP(
        in_features,
        hidden_dim,
        out_features,
        num_layers=num_layers,
        circuit_shape=circuit_shape,
        residual=residual,
        bias=bias,
        dropout=dropout,
        seed=seed,
        device=device,
        dtype=target_dtype,
    )
    return mlp.to_torch(dtype=target_dtype, device=device)


# Zero-quantum-jargon aliases
HybridLinear = QuantumLinear
HybridResidualBlock = QuantumResidualBlock


def embed_quantum_layer(
    model: Any,
    target_layer: str | Any | None = None,
    *,
    hidden_dim: int | None = None,
    circuit_shape: CircuitShape | None = None,
    residual: bool = True,
    seed: int | None = None,
    n_qubits: int | None = None,
    n_layers: int | None = None,
) -> Any:
    """Upgrade a PyTorch `nn.Module` in-place by replacing an `nn.Linear` layer.

    If `target_layer` is `None`, automatically selects the second-to-last
    `nn.Linear` layer (or the only `nn.Linear` if there is just one), keeping
    input and output dimensions identical.
    """
    torch = _import_torch()
    seed = _validate_seed(seed, allow_none=True)
    if not isinstance(model, torch.nn.Module):
        raise ValidationError(f"Expected a torch.nn.Module; got {type(model).__name__}.")

    if isinstance(model, torch.nn.Linear) and (target_layer is None or target_layer is model):
        replacement = _make_torch_dropin_module(
            model.in_features,
            model.out_features,
            hidden_dim=hidden_dim,
            circuit_shape=circuit_shape,
            residual=residual,
            bias=(model.bias is not None),
            seed=seed,
            dtype=model.weight.dtype,
            device=model.weight.device,
            shortcut_weight=model.weight.data if residual else None,
            shortcut_bias=model.bias.data if (residual and model.bias is not None) else None,
            n_qubits=n_qubits,
            n_layers=n_layers,
        )
        replacement.train(model.training)
        return replacement

    def _is_hybrid_wrapper(mod: Any) -> bool:
        if getattr(mod, "_openqml_hybrid_wrapper", False):
            return True
        mod_origin = getattr(type(mod), "__module__", "")
        return isinstance(mod_origin, str) and mod_origin.startswith("openqml.")

    linear_entries: list[tuple[Any, str, str, Any]] = []
    visited: set[int] = set()

    def _collect_linears(parent_mod: Any, prefix: str) -> None:
        mod_id = id(parent_mod)
        if mod_id in visited:
            return
        visited.add(mod_id)
        for child_name, child_mod in parent_mod.named_children():
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child_mod, torch.nn.Linear):
                linear_entries.append((parent_mod, child_name, full_name, child_mod))
            elif not _is_hybrid_wrapper(child_mod):
                _collect_linears(child_mod, full_name)

    if not _is_hybrid_wrapper(model):
        _collect_linears(model, "")

    if not linear_entries:
        raise ValidationError("No torch.nn.Linear layer found in model to replace.")

    chosen: tuple[Any, str, str, Any] | None = None
    if target_layer is None:
        chosen = linear_entries[-2] if len(linear_entries) >= 2 else linear_entries[0]
    elif isinstance(target_layer, int) and not isinstance(target_layer, bool):
        if not isinstance(model, (torch.nn.Sequential, torch.nn.ModuleList)):
            raise ValidationError(
                "Integer index target_layer is only supported for nn.Sequential or nn.ModuleList."
            )
        seq_len = len(model)
        idx = target_layer if target_layer >= 0 else seq_len + target_layer
        if idx < 0 or idx >= seq_len:
            raise ValidationError(
                f"target_layer index {target_layer} out of range for container of length {seq_len}."
            )
        target_mod = model[idx]
        if not isinstance(target_mod, torch.nn.Linear):
            raise ValidationError(
                f"Layer at index {target_layer} is {type(target_mod).__name__}, not nn.Linear."
            )
        chosen = (model, str(idx), str(idx), target_mod)
    elif isinstance(target_layer, str):
        exact_matches = [entry for entry in linear_entries if entry[2] == target_layer]
        if exact_matches:
            chosen = exact_matches[0]
        else:
            short_matches = [entry for entry in linear_entries if entry[1] == target_layer]
            if len(short_matches) == 1:
                chosen = short_matches[0]
            elif len(short_matches) > 1:
                matched = [e[2] for e in short_matches]
                raise ValidationError(
                    f"Ambiguous target_layer {target_layer!r}; matches {matched}. "
                    "Specify the full dotted layer path."
                )
        if chosen is None:
            available = [e[2] for e in linear_entries]
            raise ValidationError(
                f"target_layer {target_layer!r} not found among nn.Linear layers: {available}."
            )
    elif isinstance(target_layer, torch.nn.Module):
        for entry in linear_entries:
            if entry[3] is target_layer:
                chosen = entry
                break
        if chosen is None:
            raise ValidationError("Provided target_layer module is not a nn.Linear inside model.")
    else:
        raise ValidationError(
            f"target_layer must be None, a layer name/index, or an nn.Linear module; "
            f"got {type(target_layer).__name__}."
        )

    parent_mod, attr_name, _, orig_linear = chosen
    replacement = _make_torch_dropin_module(
        orig_linear.in_features,
        orig_linear.out_features,
        hidden_dim=hidden_dim,
        circuit_shape=circuit_shape,
        residual=residual,
        bias=(orig_linear.bias is not None),
        seed=seed,
        dtype=orig_linear.weight.dtype,
        device=orig_linear.weight.device,
        shortcut_weight=orig_linear.weight.data if residual else None,
        shortcut_bias=orig_linear.bias.data
        if (residual and orig_linear.bias is not None)
        else None,
        n_qubits=n_qubits,
        n_layers=n_layers,
    )
    replacement.train(orig_linear.training)
    if isinstance(parent_mod, torch.nn.ModuleDict):
        parent_mod[attr_name] = replacement
    else:
        setattr(parent_mod, attr_name, replacement)
    return model


embed_hybrid_layer = embed_quantum_layer


__all__ = [
    "AutoConfig",
    "QuantumLinear",
    "QuantumResidualBlock",
    "HybridLinear",
    "HybridResidualBlock",
    "HybridMLP",
    "HybridClassifier",
    "HybridRegressor",
    "auto_layer",
    "embed_quantum_layer",
    "embed_hybrid_layer",
    "suggest_config",
]
