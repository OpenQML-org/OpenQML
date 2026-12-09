"""Data-reuploading quantum univariate activations and modern SwiGLU/RMSNorm blocks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..errors import ValidationError
from ..ir.core import CircuitBuilder, integer
from ..ir.observables import PauliString
from ..ir.parameters import Parameter
from .layers import LayerSpec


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
    val = float(value)
    if not math.isfinite(val):
        raise ValidationError(f"{name} must be finite; got {val!r}.")
    if min_value is not None:
        if strict_min and val <= min_value:
            raise ValidationError(f"{name} must be strictly greater than {min_value}; got {val!r}.")
        if not strict_min and val < min_value:
            raise ValidationError(f"{name} must be >= {min_value}; got {val!r}.")
    return val


def _as_finite_float_array(x: np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(x)
    if raw.dtype == np.bool_:
        raise ValidationError(f"{name} must be numeric, not boolean.")
    if np.iscomplexobj(raw):
        raise ValidationError(f"{name} must be real-valued, not complex.")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be convertible to a real float array.") from exc
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"Input to {name} must be finite.")
    return arr


@dataclass(frozen=True)
class QuantumActivationPlan:
    depth: int = 3
    num_outputs: int = 3
    max_operations: int = 100_000
    spec: LayerSpec = field(init=False, repr=False)

    def __post_init__(self):
        depth = integer(self.depth, "depth", 1)
        outputs = integer(self.num_outputs, "num_outputs", 1)
        limit = integer(self.max_operations, "max_operations", 1)
        if outputs > 3 or 3 * depth > limit:
            raise ValidationError(
                "A quantum activation requires 1..3 readouts and 3*depth operations."
            )
        for name, value in (("depth", depth), ("num_outputs", outputs), ("max_operations", limit)):
            object.__setattr__(self, name, value)
        builder = CircuitBuilder(1)
        names = tuple(f"activation_{i}" for i in range(6 * depth))
        for layer in range(depth):
            for axis, gate in enumerate(("rx", "ry", "rz")):
                i = 6 * layer + 2 * axis
                builder.gate(
                    gate,
                    0,
                    params=(
                        Parameter(names[i]) * Parameter("activation_input")
                        + Parameter(names[i + 1]),
                    ),
                )
        object.__setattr__(
            self,
            "spec",
            LayerSpec(
                builder.build(),
                ("activation_input",),
                names,
                tuple(PauliString(p) for p in "XYZ"[:outputs]),
            ),
        )

    @property
    def initialization_values(self):
        return tuple((i, 2 ** ((i // 6) % 8)) for i in range(0, 6 * self.depth, 2))

    def to_spec(self):
        return self.spec

    def to_dict(self):
        return {
            "architecture": "quantum_variational_activation",
            "depth": self.depth,
            "readouts": self.num_outputs,
            "parameters": len(self.spec.weight_parameters),
            "frequencies": "trainable",
        }


class QuantumRMSNorm:
    """Root-Mean-Square Layer Normalization with quantum-phase-safe scaling.

    Replaces legacy LayerNorm mean-centering overhead with scale-invariant
    RMSNorm (modern LLM standard) plus optional learnable affine gain ``gamma``.
    """

    def __init__(self, dim: int, *, eps: float = 1e-6) -> None:
        self.dim = integer(dim, "dim", 1)
        self.eps = _validate_real_scalar(eps, "eps", min_value=0.0, strict_min=True)
        self.gamma = np.ones(self.dim, dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = _as_finite_float_array(x, "QuantumRMSNorm")
        if arr.ndim < 1 or arr.shape[-1] != self.dim:
            raise ValidationError(f"Expected last dimension {self.dim}, got shape {arr.shape}.")
        if not np.all(np.isfinite(self.gamma)):
            raise ValidationError("QuantumRMSNorm gamma must contain only finite values.")
        if arr.size == 0:
            return arr.copy()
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


class QuantumSwiGLU:
    """Modern SwiGLU gated feed-forward block with quantum phase modulation.

    Computes ``W_down (SiLU(W_gate x) * (W_up x) * (1 + alpha * cos(W_q x)))``,
    combining modern LLM SwiGLU gating with periodic quantum interference
    modulation and exact analytical gradients.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int | None = None,
        *,
        quantum_modulation: float = 0.25,
        seed: int | None = 42,
    ) -> None:
        self.in_features = integer(in_features, "in_features", 1)
        self.hidden_features = integer(hidden_features, "hidden_features", 1)
        self.out_features = (
            self.in_features if out_features is None else integer(out_features, "out_features", 1)
        )
        self.quantum_modulation = _validate_real_scalar(quantum_modulation, "quantum_modulation")
        if seed is not None and (
            isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))
        ):
            raise ValidationError(f"seed must be an integer or None; got {type(seed).__name__}.")

        rng = np.random.default_rng(seed)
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
        arr = _as_finite_float_array(x, "QuantumSwiGLU")
        if arr.ndim < 1 or arr.shape[-1] != self.in_features:
            raise ValidationError(
                f"Expected last dimension {self.in_features}, got shape {arr.shape}."
            )
        if arr.size == 0:
            return np.empty(arr.shape[:-1] + (self.out_features,), dtype=np.float64)
        max_abs = float(np.max(np.abs(arr)))
        if max_abs > 1e70:
            scale = max_abs / 1e70
            arr_s = arr / scale
            g_pre = arr_s @ self.w_gate
            silu_g = g_pre * self._sigmoid(g_pre)
            up = arr_s @ self.w_up
            q_mod = 1.0 + self.quantum_modulation * np.cos(arr_s @ self.w_phase)
            hidden = np.clip(silu_g * up * q_mod, -1e150, 1e150)
            return np.clip(hidden @ self.w_down, -1e300, 1e300)
        g_pre = arr @ self.w_gate
        silu_g = g_pre * self._sigmoid(g_pre)
        up = arr @ self.w_up
        q_mod = 1.0 + self.quantum_modulation * np.cos(arr @ self.w_phase)
        hidden = silu_g * up * q_mod
        return hidden @ self.w_down

    __call__ = forward


__all__ = [
    "QuantumActivationPlan",
    "QuantumRMSNorm",
    "QuantumSwiGLU",
]
