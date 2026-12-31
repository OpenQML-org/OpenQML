"""Data-reuploading activation plans and modern SwiGLU/RMSNorm hybrid blocks.

Provides pure-NumPy and lazy PyTorch (`.to_torch()`) implementations of
`HybridRMSNorm` / `QuantumRMSNorm` and `HybridSwiGLU` / `QuantumSwiGLU`,
as well as `QuantumActivationPlan`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Any

import numpy as np

from ..compute.kernel import resolve_memory_budget_bytes
from ..errors import MissingDependencyError, ResourceError, ValidationError, _as_tuple
from ..ir._serialization import resolve_operation_limit
from ..ir.core import CircuitBuilder, integer
from ..ir.observables import PauliString, SparsePauliString
from ..ir.parameters import Parameter
from .layers import LayerSpec


def _import_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required for .to_torch(). Install with: python -m pip install "
            '"openqml[torch]".'
        ) from exc


def _resolve_torch_dtype(torch_mod: Any, dtype: Any) -> Any:
    if dtype is None:
        return torch_mod.float32
    if isinstance(dtype, str):
        name = dtype.replace("torch.", "")
        if hasattr(torch_mod, name):
            return getattr(torch_mod, name)
        raise ValidationError(f"Unsupported torch dtype string: {dtype!r}.")
    return dtype


def _validate_real_scalar(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValidationError(f"{name} must be a real number; got {type(value).__name__}.")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValidationError(f"{name} must be finite.") from exc
    if not math.isfinite(val):
        raise ValidationError(f"{name} must be finite; got {val!r}.")
    if min_value is not None:
        if strict_min and val <= min_value:
            raise ValidationError(f"{name} must be strictly greater than {min_value}; got {val!r}.")
        if not strict_min and val < min_value:
            raise ValidationError(f"{name} must be >= {min_value}; got {val!r}.")
    return val


def _validate_seed(seed: Any) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValidationError(f"seed must be a non-negative integer or None; got {seed!r}.")
    sval = int(seed)
    if sval < 0:
        raise ValidationError(f"seed must be a non-negative integer or None; got {sval}.")
    return sval


def _as_finite_float_array(x: np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(x)
    if raw.dtype == np.bool_:
        raise ValidationError(f"{name} must be numeric, not boolean.")
    if np.iscomplexobj(raw):
        raise ValidationError(f"{name} must be real-valued, not complex.")
    try:
        arr = np.ascontiguousarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be convertible to a real float array.") from exc
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"Input to {name} contains NaN or Inf values.")
    return arr


@dataclass(frozen=True)
class QuantumActivationPlan:
    """Scalar data reuploading on a configurable qubit register.

    Local X/Y/Z readouts precede nonidentity Pauli correlations, allowing
    up to the full nonidentity operator basis on an explicit register.
    The default width keeps each requested readout local. One-qubit plans
    preserve their gate, parameter and output order.
    """

    depth: int = 3
    num_outputs: int = 3
    max_operations: int | None = None
    num_qubits: int | None = field(default=None, kw_only=True)
    entangling_edges: tuple[tuple[int, int], ...] | None = field(default=None, kw_only=True)
    initial_frequencies: tuple[float, ...] | None = field(default=None, kw_only=True)
    max_memory_mb: float | None = field(default=None, kw_only=True)
    spec: LayerSpec = field(init=False, repr=False)

    def __post_init__(self):
        depth = integer(self.depth, "depth", 1)
        outputs = integer(self.num_outputs, "num_outputs", 1)
        width = (
            (outputs + 2) // 3
            if self.num_qubits is None
            else integer(self.num_qubits, "num_qubits", 1)
        )
        limit = resolve_operation_limit(self.max_operations)
        budget = resolve_memory_budget_bytes(self.max_memory_mb)
        if outputs.bit_length() > 2 * width:
            raise ValidationError(
                "Readout count exceeds the nonidentity Pauli basis of the register."
            )
        if 3 * depth * width > limit:
            raise ValidationError("Activation rotations exceed max_operations.")
        if 512 * 3 * depth * width + 256 * outputs > budget:
            raise ResourceError("Activation circuit and readout metadata exceed memory budget.")
        if self.entangling_edges is None:
            edges = tuple((i, i + 1) for i in range(width - 1))
        else:
            collected, seen = [], set()
            try:
                for pair in self.entangling_edges:
                    a, b = pair
                    a, b = integer(a, "edge wire", 0), integer(b, "edge wire", 0)
                    key = tuple(sorted((a, b)))
                    if a == b or max(a, b) >= width or key in seen:
                        raise ValidationError("Entangling edges must be distinct valid wire pairs.")
                    seen.add(key)
                    collected.append((a, b))
                    count = depth * (3 * width + len(collected))
                    if count > limit:
                        raise ValidationError("Activation circuit exceeds max_operations.")
                    if 512 * count + 256 * outputs > budget:
                        raise ResourceError("Activation topology exceeds memory budget.")
                edges = tuple(collected)
            except (TypeError, ValueError) as exc:
                raise ValidationError("Entangling edges require pairs of wire indices.") from exc
        n_ops = depth * (3 * width + len(edges))
        if n_ops > limit:
            raise ValidationError("Activation circuit exceeds max_operations.")
        estimate = 512 * n_ops
        remaining = outputs
        for support in range(1, width + 1):
            count = min(remaining, math.comb(width, support) * 3**support)
            estimate += count * (256 + 64 * support)
            if estimate > budget:
                raise ResourceError("Activation circuit and readout metadata exceed memory budget.")
            remaining -= count
            if remaining == 0:
                break
        if self.initial_frequencies is None:
            # Keep the established finite initialization for existing plans;
            # callers can supply a different frequency for every layer.
            frequencies = tuple(float(2 ** (i % 8)) for i in range(depth))
        else:
            try:
                frequencies = tuple(
                    _validate_real_scalar(f, "initial frequency")
                    for f in _as_tuple(
                        self.initial_frequencies, "initial frequencies", max_items=depth
                    )
                )
            except TypeError as exc:
                raise ValidationError("Initial frequencies must be an ordered sequence.") from exc
            if len(frequencies) != depth:
                raise ValidationError("Supply one initial frequency per activation layer.")
        for name, value in (
            ("depth", depth),
            ("num_outputs", outputs),
            ("max_operations", limit),
            ("num_qubits", width),
            ("entangling_edges", edges),
            ("initial_frequencies", frequencies),
        ):
            object.__setattr__(self, name, value)
        builder = CircuitBuilder(width)
        names = tuple(f"activation_{i}" for i in range(6 * width * depth))
        input_parameter = Parameter("activation_input")
        for layer in range(depth):
            for q in range(width):
                for axis, gate in enumerate(("rx", "ry", "rz")):
                    i = 6 * (layer * width + q) + 2 * axis
                    builder.gate(
                        gate,
                        q,
                        params=(Parameter(names[i]) * input_parameter + Parameter(names[i + 1]),),
                    )
            for a, b in edges:
                builder.cz(a, b)
        if width == 1:
            observables = tuple(PauliString(p) for p in "XYZ"[:outputs])
        else:
            words = []
            for support in range(1, width + 1):
                for sites in combinations(range(width), support):
                    for axes in product("XYZ", repeat=support):
                        words.append(SparsePauliString(width, tuple(zip(sites, axes, strict=True))))
                        if len(words) == outputs:
                            break
                    if len(words) == outputs:
                        break
                if len(words) == outputs:
                    break
            observables = tuple(words)
        object.__setattr__(
            self, "spec", LayerSpec(builder.build(), ("activation_input",), names, observables)
        )

    @property
    def initialization_values(self):
        return tuple(
            (i, self.initial_frequencies[i // (6 * self.num_qubits)])
            for i in range(0, 6 * self.num_qubits * self.depth, 2)
        )

    def to_spec(self):
        return self.spec

    def to_dict(self):
        return {
            "architecture": "quantum_variational_activation",
            "depth": self.depth,
            "num_qubits": self.num_qubits,
            "readouts": self.num_outputs,
            "parameters": len(self.spec.weight_parameters),
            "entangling_edges": self.entangling_edges,
            "initial_frequencies": self.initial_frequencies,
            "frequencies": "trainable",
        }


def _reconstruct_torch_rmsnorm(
    dim: int,
    eps: float,
    dtype_name: str,
    gamma_np: np.ndarray,
    training: bool,
) -> Any:
    """Top-level pickle reconstructor for `_TorchHybridRMSNorm`."""
    torch = _import_torch()
    dt = getattr(torch, dtype_name, torch.float32)
    base = QuantumRMSNorm(dim, eps=eps)
    base.gamma = np.ascontiguousarray(gamma_np, dtype=np.float64)
    mod = base.to_torch(dtype=dt)
    mod.train(training)
    return mod


def _reconstruct_torch_swiglu(
    in_features: int,
    hidden_features: int,
    out_features: int,
    modulation: float,
    dtype_name: str,
    state_dict_np: dict[str, np.ndarray],
    training: bool,
) -> Any:
    """Top-level pickle reconstructor for `_TorchHybridSwiGLU`."""
    torch = _import_torch()
    dt = getattr(torch, dtype_name, torch.float32)
    base = QuantumSwiGLU(
        in_features,
        hidden_features,
        out_features,
        quantum_modulation=modulation,
    )
    mod = base.to_torch(dtype=dt)
    mod.load_state_dict({k: torch.tensor(v, dtype=dt) for k, v in state_dict_np.items()})
    mod.train(training)
    return mod


class QuantumRMSNorm:
    """Root-Mean-Square Layer Normalization with scale-invariant affine gain `gamma`.

    Aliased as `HybridRMSNorm` for zero-quantum-jargon usage.
    """

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-6,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        self.dim = integer(dim, "dim", 1)
        self.eps = _validate_real_scalar(eps, "eps", min_value=0.0, strict_min=True)
        self.device = device
        self.dtype = dtype
        self.gamma = np.ones(self.dim, dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = _as_finite_float_array(x, "HybridRMSNorm")
        if arr.ndim < 1 or arr.size == 0 or arr.shape[-1] != self.dim:
            raise ValidationError(
                f"Expected non-empty input tensor with trailing dimension {self.dim} "
                f"(e.g. shape (batch, {self.dim})), got shape {arr.shape}."
            )
        if not np.all(np.isfinite(self.gamma)):
            raise ValidationError("RMSNorm gamma parameter contains NaN or Inf values.")
        max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
        large = max_abs > 1e100
        if np.any(large):
            safe_scale = np.where(large, max_abs, 1.0)
            scaled = arr / safe_scale
            eps_scaled = np.where(large, (math.sqrt(self.eps) / safe_scale) ** 2, self.eps)
            rms_scaled = np.sqrt(np.mean(scaled * scaled, axis=-1, keepdims=True) + eps_scaled)
            return (scaled / rms_scaled) * self.gamma
        rms = np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True) + self.eps)
        return (arr / rms) * self.gamma

    __call__ = forward

    def __repr__(self) -> str:
        return f"HybridRMSNorm(dim={self.dim}, eps={self.eps})"

    def to_torch(self, *, dtype: Any = None, device: Any = None) -> Any:
        """Return a trainable, picklable `torch.nn.Module` implementing RMSNorm."""
        torch = _import_torch()
        nn = torch.nn
        target_dtype = _resolve_torch_dtype(torch, self.dtype if dtype is None else dtype)
        target_device = self.device if device is None else device
        dim = self.dim
        eps = self.eps
        gamma_np = self.gamma.copy()

        class _TorchHybridRMSNorm(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dim = dim
                self.eps = eps
                self.gamma = nn.Parameter(torch.tensor(gamma_np, dtype=target_dtype))

            def forward(self, x: Any) -> Any:
                if not isinstance(x, torch.Tensor) or not x.is_floating_point():
                    raise ValidationError(
                        f"Expected floating-point torch.Tensor of shape (batch, {self.dim})."
                    )
                if x.ndim < 1 or x.numel() == 0 or x.shape[-1] != self.dim:
                    raise ValidationError(
                        f"Expected non-empty input tensor with trailing dimension {self.dim} "
                        f"(e.g. shape (batch, {self.dim})), got shape {tuple(x.shape)}."
                    )
                x_c = x.contiguous()
                is_compiling = getattr(torch.compiler, "is_compiling", lambda: False)()
                if not torch.jit.is_tracing() and not is_compiling:
                    if not torch.isfinite(x_c).all():
                        raise ValidationError("Input to HybridRMSNorm contains NaN or Inf values.")
                scale = x_c.abs().amax(dim=-1, keepdim=True).clamp_min(1.0).detach()
                scaled = x_c / scale
                eps_scaled = (self.eps / scale) / scale
                rms_scaled = torch.sqrt(
                    torch.mean(scaled * scaled, dim=-1, keepdim=True) + eps_scaled
                )
                g = self.gamma.to(dtype=x_c.dtype, device=x_c.device)
                return (scaled / rms_scaled) * g

            def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
                g_np = self.gamma.detach().cpu().to(torch.float64).contiguous().numpy()
                dt_name = str(self.gamma.dtype).replace("torch.", "")
                return (
                    _reconstruct_torch_rmsnorm,
                    (self.dim, self.eps, dt_name, g_np, bool(self.training)),
                )

            def extra_repr(self) -> str:
                return f"dim={self.dim}, eps={self.eps}"

        mod = _TorchHybridRMSNorm()
        if target_device is not None:
            mod = mod.to(device=target_device)
        return mod


class QuantumSwiGLU:
    """Modern SwiGLU gated feed-forward block with periodic phase modulation.

    Computes ``W_down (SiLU(W_gate x) * (W_up x) * (1 + alpha * cos(W_phase x)))``.
    Aliased as `HybridSwiGLU` for zero-quantum-jargon usage.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        *,
        hidden_dim: int | None = None,
        modulation: float | None = None,
        quantum_modulation: float = 0.25,
        seed: int | None = None,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        self.in_features = integer(in_features, "in_features", 1)
        if hidden_features is not None and hidden_dim is not None and hidden_features != hidden_dim:
            raise ValidationError(
                f"Conflicting hidden sizes: hidden_features={hidden_features} vs "
                f"hidden_dim={hidden_dim}."
            )
        hid = hidden_features if hidden_features is not None else hidden_dim
        if hid is None:
            raise ValidationError(
                "Must specify hidden_features (or hidden_dim) as a positive integer."
            )
        self.hidden_features = integer(hid, "hidden_features", 1)
        self.hidden_dim = self.hidden_features
        self.out_features = (
            self.in_features if out_features is None else integer(out_features, "out_features", 1)
        )
        mod_val = quantum_modulation if modulation is None else modulation
        self.quantum_modulation = _validate_real_scalar(mod_val, "modulation")
        self.modulation = self.quantum_modulation
        validated_seed = _validate_seed(seed)
        self.seed = validated_seed
        self.device = device
        self.dtype = dtype

        rng = np.random.default_rng(validated_seed)
        scale_in = 1.0 / np.sqrt(self.in_features)
        scale_hid = 1.0 / np.sqrt(self.hidden_features)
        self.w_gate = rng.normal(0.0, scale_in, size=(self.in_features, self.hidden_features))
        self.w_up = rng.normal(0.0, scale_in, size=(self.in_features, self.hidden_features))
        self.w_phase = rng.normal(0.0, scale_in, size=(self.in_features, self.hidden_features))
        self.w_down = rng.normal(0.0, scale_hid, size=(self.hidden_features, self.out_features))

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clip = np.clip(z, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = _as_finite_float_array(x, "HybridSwiGLU")
        if arr.ndim < 1 or arr.size == 0 or arr.shape[-1] != self.in_features:
            raise ValidationError(
                "Expected non-empty input tensor with trailing dimension "
                f"{self.in_features} "
                f"(e.g. shape (batch, {self.in_features})), got shape {arr.shape}."
            )
        max_abs = float(np.max(np.abs(arr)))
        if max_abs > 1e140:
            scale = max_abs / 1e70
            arr_s = arr / scale
            g_pre = arr_s @ self.w_gate
            silu_g = g_pre * self._sigmoid(g_pre)
            up = arr_s @ self.w_up
            q_mod = 1.0 + self.quantum_modulation * np.cos(
                (arr_s if max_abs > 1e250 else arr) @ self.w_phase
            )
            hidden = silu_g * up * q_mod
            out = hidden @ self.w_down
            if scale > 1e150:
                return np.clip(out * 1e150, -1e300, 1e300)
            return np.clip(out * (scale * scale), -1e300, 1e300)
        g_pre = arr @ self.w_gate
        silu_g = g_pre * self._sigmoid(g_pre)
        up = arr @ self.w_up
        q_mod = 1.0 + self.quantum_modulation * np.cos(arr @ self.w_phase)
        hidden = silu_g * up * q_mod
        return hidden @ self.w_down

    __call__ = forward

    def __repr__(self) -> str:
        return (
            f"HybridSwiGLU(in_features={self.in_features}, hidden_dim={self.hidden_features}, "
            f"out_features={self.out_features}, modulation={self.quantum_modulation})"
        )

    def to_torch(self, *, dtype: Any = None, device: Any = None) -> Any:
        """Return a trainable, picklable `torch.nn.Module` implementing HybridSwiGLU."""
        torch = _import_torch()
        nn = torch.nn
        target_dtype = _resolve_torch_dtype(torch, self.dtype if dtype is None else dtype)
        target_device = self.device if device is None else device

        in_f = self.in_features
        hid_f = self.hidden_features
        out_f = self.out_features
        mod_val = self.quantum_modulation
        w_gate_np = self.w_gate.copy()
        w_up_np = self.w_up.copy()
        w_phase_np = self.w_phase.copy()
        w_down_np = self.w_down.copy()

        class _TorchHybridSwiGLU(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.in_features = in_f
                self.hidden_features = hid_f
                self.hidden_dim = hid_f
                self.out_features = out_f
                self.modulation = mod_val
                self.w_gate = nn.Parameter(torch.tensor(w_gate_np, dtype=target_dtype))
                self.w_up = nn.Parameter(torch.tensor(w_up_np, dtype=target_dtype))
                self.w_phase = nn.Parameter(torch.tensor(w_phase_np, dtype=target_dtype))
                self.w_down = nn.Parameter(torch.tensor(w_down_np, dtype=target_dtype))

            def forward(self, x: Any) -> Any:
                if not isinstance(x, torch.Tensor) or not x.is_floating_point():
                    raise ValidationError(
                        f"Expected floating-point torch.Tensor of shape (batch, "
                        f"{self.in_features})."
                    )
                if x.ndim < 1 or x.numel() == 0 or x.shape[-1] != self.in_features:
                    raise ValidationError(
                        "Expected non-empty input tensor with trailing dimension "
                        f"{self.in_features} "
                        f"(e.g. shape (batch, {self.in_features})), got shape {tuple(x.shape)}."
                    )
                x_c = x.contiguous()
                is_compiling = getattr(torch.compiler, "is_compiling", lambda: False)()
                if not torch.jit.is_tracing() and not is_compiling:
                    if not torch.isfinite(x_c).all():
                        raise ValidationError("Input to HybridSwiGLU contains NaN or Inf values.")
                dt = x_c.dtype
                dev = x_c.device
                g_pre = x_c @ self.w_gate.to(dtype=dt, device=dev)
                silu_g = nn.functional.silu(g_pre)
                up = x_c @ self.w_up.to(dtype=dt, device=dev)
                mod = 1.0 + self.modulation * torch.cos(x_c @ self.w_phase.to(dtype=dt, device=dev))
                hidden = silu_g * up * mod
                return hidden @ self.w_down.to(dtype=dt, device=dev)

            def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
                sd_np = {
                    k: v.detach().cpu().to(torch.float64).contiguous().numpy()
                    for k, v in self.state_dict().items()
                }
                dt_name = str(self.w_gate.dtype).replace("torch.", "")
                return (
                    _reconstruct_torch_swiglu,
                    (
                        self.in_features,
                        self.hidden_features,
                        self.out_features,
                        self.modulation,
                        dt_name,
                        sd_np,
                        bool(self.training),
                    ),
                )

            def extra_repr(self) -> str:
                return (
                    f"in_features={self.in_features}, hidden_dim={self.hidden_features}, "
                    f"out_features={self.out_features}, modulation={self.modulation}"
                )

        mod = _TorchHybridSwiGLU()
        if target_device is not None:
            mod = mod.to(device=target_device)
        return mod


# Zero-quantum-jargon aliases
HybridRMSNorm = QuantumRMSNorm
HybridSwiGLU = QuantumSwiGLU


__all__ = [
    "QuantumActivationPlan",
    "QuantumRMSNorm",
    "QuantumSwiGLU",
    "HybridRMSNorm",
    "HybridSwiGLU",
]
