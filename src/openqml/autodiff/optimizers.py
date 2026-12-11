"""Classical-quantum optimizers (Muon, Sophia, Lion, HybridQNM).

Framework-dependent factories remain lazy-loaded during discovery. Pure-NumPy
optimizers (Muon via Newton-Schulz orthogonalization, Sophia-H clipped diagonal
curvature, Lion sign-momentum, and cosine warmup scheduling) require no optional
dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..errors import NumericalError, ValidationError


def _validate_real_scalar(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
    max_value: float | None = None,
    strict_max: bool = False,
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
    if max_value is not None:
        if strict_max and val >= max_value:
            raise ValidationError(f"{name} must be strictly less than {max_value}; got {val!r}.")
        if not strict_max and val > max_value:
            raise ValidationError(f"{name} must be <= {max_value}; got {val!r}.")
    return val


def _validate_int_scalar(
    value: int,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer; got {type(value).__name__}.")
    val = int(value)
    if min_value is not None and val < min_value:
        raise ValidationError(f"{name} must be >= {min_value}; got {val!r}.")
    if max_value is not None and val > max_value:
        raise ValidationError(f"{name} must be <= {max_value}; got {val!r}.")
    return val


def _as_finite_float_array(value: np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype == np.bool_:
        raise ValidationError(f"{name} must be numeric, not boolean.")
    if np.iscomplexobj(raw):
        raise ValidationError(f"{name} must be real-valued, not complex.")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be convertible to a real float array.") from exc
    if arr.size == 0:
        raise ValidationError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} must contain only finite values.")
    return arr


def hybrid_qnm(model, **options):
    """Build AdamW classical groups and distance-aware QNM quantum groups."""
    try:
        from ..qml.interfaces._torch_optimizer import HybridQNM
    except ImportError as exc:
        from ..errors import MissingDependencyError

        raise MissingDependencyError(
            'Cannot load PyTorch. Run: python -m pip install "openqml[torch]".'
        ) from exc

    return HybridQNM(model, **options)


def newton_schulz_orthogonalize(
    matrix: np.ndarray, *, steps: int = 5, eps: float = 1e-7
) -> np.ndarray:
    """Quintic Newton-Schulz iteration (Muon) for the polar factor UV^T.

    Maps a 2D gradient/momentum matrix G to an approximately orthogonal update
    with singular values near 1 without requiring an expensive full SVD.
    """
    arr = _as_finite_float_array(matrix, "matrix")
    if arr.ndim != 2:
        raise ValidationError(
            f"newton_schulz_orthogonalize requires a 2D matrix, got ndim={arr.ndim}."
        )
    steps_val = _validate_int_scalar(steps, "steps", min_value=1)
    eps_val = _validate_real_scalar(eps, "eps", min_value=0.0, strict_min=True)

    transposed = False
    if arr.shape[0] > arr.shape[1]:
        arr = arr.T
        transposed = True

    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0:
        out = np.zeros_like(arr)
        return (out.T if transposed else out).copy()

    # Scale by max_abs before Frobenius norm to prevent float64 overflow on extreme gradients
    scaled = arr / max_abs
    scaled_norm = float(np.linalg.norm(scaled, ord="fro"))

    x = scaled / scaled_norm
    # Quintic coefficients tuned for fast convergence of singular values to 1
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps_val):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    # Smoothly damp updates through ||G||_F ~ eps without a discontinuous cliff at eps.
    if max_abs >= eps_val:
        damp = scaled_norm / (scaled_norm + eps_val / max_abs)
    else:
        ratio = (max_abs / eps_val) * scaled_norm
        damp = ratio / (1.0 + ratio)
    x = x * damp
    return (x.T if transposed else x).copy()


@dataclass
class CosineWarmupSchedule:
    """Linear warmup followed by cosine annealing learning-rate schedule."""

    base_lr: float
    total_steps: int
    warmup_steps: int = 0
    min_lr: float = 0.0

    def __post_init__(self) -> None:
        self.base_lr = _validate_real_scalar(
            self.base_lr, "base_lr", min_value=0.0, strict_min=True
        )
        self.total_steps = _validate_int_scalar(self.total_steps, "total_steps", min_value=1)
        self.warmup_steps = _validate_int_scalar(
            self.warmup_steps, "warmup_steps", min_value=0, max_value=self.total_steps
        )
        self.min_lr = _validate_real_scalar(
            self.min_lr, "min_lr", min_value=0.0, max_value=self.base_lr
        )

    def lr_at(self, step: int) -> float:
        step_val = _validate_int_scalar(step, "step", min_value=0)
        if self.warmup_steps > 0 and step_val < self.warmup_steps:
            return self.base_lr * float(step_val + 1) / float(self.warmup_steps)
        if step_val >= self.total_steps:
            return self.min_lr
        decay_steps = self.total_steps - self.warmup_steps
        progress = float(step_val - self.warmup_steps) / float(decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine


class MuonOptimizer:
    """Momentum Orthogonalized by Newton-Schulz (Muon) for hybrid quantum-classical models.

    For 2D weight matrices, applies Nesterov momentum followed by quintic
    Newton-Schulz orthogonalization (scaling by sqrt(max(1, rows/cols))).
    For 1D parameter vectors (such as quantum rotation angles), falls back to
    RMS-normalized Nesterov momentum with decoupled weight decay.
    """

    def __init__(
        self,
        *,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ) -> None:
        self.lr = _validate_real_scalar(lr, "lr", min_value=0.0, strict_min=True)
        self.momentum = _validate_real_scalar(
            momentum, "momentum", min_value=0.0, max_value=1.0, strict_max=True
        )
        self.nesterov = bool(nesterov)
        self.ns_steps = _validate_int_scalar(ns_steps, "ns_steps", min_value=1)
        self.weight_decay = _validate_real_scalar(
            weight_decay, "weight_decay", min_value=0.0, strict_min=False
        )
        if not math.isfinite(self.lr * self.weight_decay) or self.lr * self.weight_decay > 1.0:
            raise ValidationError(
                "lr * weight_decay must be <= 1.0; "
                f"got lr={self.lr!r}, weight_decay={self.weight_decay!r}."
            )
        self.eps = _validate_real_scalar(eps, "eps", min_value=0.0, strict_min=True)
        self._buf: dict[int, np.ndarray] = {}
        self.step_count = 0

    def step(self, params: np.ndarray, grads: np.ndarray, *, key: int = 0) -> np.ndarray:
        p = _as_finite_float_array(params, "params")
        g = _as_finite_float_array(grads, "grads")
        if p.shape != g.shape:
            raise ValidationError(f"params shape {p.shape} != grads shape {g.shape}.")

        buf = self._buf.get(key)
        if buf is None or buf.shape != g.shape:
            buf = np.zeros_like(g)
        max_buf = float(np.max(np.abs(buf)))
        max_g = float(np.max(np.abs(g)))
        grad_scale = max(max_buf, max_g)
        if grad_scale > 1e150:
            buf_s = self.momentum * (buf / grad_scale) + (g / grad_scale)
            update_g = ((g / grad_scale) + self.momentum * buf_s) if self.nesterov else buf_s
            buf_s_max = float(np.max(np.abs(buf_s)))
            safe_buf_scale = min(grad_scale, 1e300 / max(buf_s_max, 1.0))
            next_buf = buf_s * safe_buf_scale
        else:
            next_buf = self.momentum * buf + g
            update_g = (g + self.momentum * next_buf) if self.nesterov else next_buf

        if p.ndim == 2 and min(p.shape) >= 2:
            ortho = newton_schulz_orthogonalize(update_g, steps=self.ns_steps, eps=self.eps)
            scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
            delta = scale * ortho
        else:
            max_abs = float(np.max(np.abs(update_g)))
            if max_abs == 0.0:
                delta = np.zeros_like(update_g)
            else:
                scaled = update_g / max_abs
                rms_scaled = math.sqrt(float(np.mean(scaled * scaled)))
                delta = scaled / (rms_scaled + self.eps / max_abs)

        if self.weight_decay > 0.0:
            with np.errstate(over="ignore"):
                p = p * (1.0 - self.lr * self.weight_decay)
        with np.errstate(over="ignore"):
            out = p - self.lr * delta
        if not np.all(np.isfinite(out)):
            raise NumericalError("MuonOptimizer update exceeded finite precision.")
        self._buf[key] = next_buf
        self.step_count += 1
        return out

    def reset(self) -> None:
        """Clear momentum buffers and reset step counter."""
        self._buf.clear()
        self.step_count = 0

    def state_dict(self) -> dict[str, object]:
        """Return a detached checkpoint of optimizer state."""
        return {
            "step_count": int(self.step_count),
            "buf": {k: v.copy() for k, v in self._buf.items()},
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore optimizer state from a checkpoint produced by ``state_dict``."""
        if not isinstance(state, dict) or "step_count" not in state or "buf" not in state:
            raise ValidationError("MuonOptimizer state_dict must contain 'step_count' and 'buf'.")
        step_count = _validate_int_scalar(state["step_count"], "step_count", min_value=0)
        raw_buf = state["buf"]
        if not isinstance(raw_buf, dict):
            raise ValidationError("MuonOptimizer state_dict 'buf' must be a dict.")
        restored: dict[int, np.ndarray] = {}
        for k, v in raw_buf.items():
            restored[k] = _as_finite_float_array(v, f"buf[{k!r}]")
        self._buf = restored
        self.step_count = step_count


class SophiaOptimizer:
    """Sophia-H clipped second-order diagonal curvature optimizer (Liu et al.).

    Combines EMA first-order momentum with periodic diagonal Hessian/Gauss-Newton
    curvature preconditioning and element-wise update clipping ``rho`` to stay
    stable on non-convex quantum loss landscapes.
    """

    def __init__(
        self,
        *,
        lr: float = 1e-2,
        beta1: float = 0.965,
        beta2: float = 0.99,
        rho: float = 0.04,
        weight_decay: float = 0.0,
        eps: float = 1e-12,
    ) -> None:
        self.lr = _validate_real_scalar(lr, "lr", min_value=0.0, strict_min=True)
        self.beta1 = _validate_real_scalar(
            beta1, "beta1", min_value=0.0, max_value=1.0, strict_max=True
        )
        self.beta2 = _validate_real_scalar(
            beta2, "beta2", min_value=0.0, max_value=1.0, strict_max=True
        )
        self.rho = _validate_real_scalar(rho, "rho", min_value=0.0, strict_min=True)
        self.weight_decay = _validate_real_scalar(
            weight_decay, "weight_decay", min_value=0.0, strict_min=False
        )
        if not math.isfinite(self.lr * self.weight_decay) or self.lr * self.weight_decay > 1.0:
            raise ValidationError(
                "lr * weight_decay must be <= 1.0; "
                f"got lr={self.lr!r}, weight_decay={self.weight_decay!r}."
            )
        self.eps = _validate_real_scalar(eps, "eps", min_value=0.0, strict_min=True)
        self._m: dict[int, np.ndarray] = {}
        self._h: dict[int, np.ndarray] = {}
        self.step_count = 0

    def step(
        self,
        params: np.ndarray,
        grads: np.ndarray,
        *,
        hessian_diag: np.ndarray | None = None,
        key: int = 0,
    ) -> np.ndarray:
        p = _as_finite_float_array(params, "params")
        g = _as_finite_float_array(grads, "grads")
        if p.shape != g.shape:
            raise ValidationError(f"params shape {p.shape} != grads shape {g.shape}.")

        if hessian_diag is not None:
            h_est = _as_finite_float_array(hessian_diag, "hessian_diag")
            if h_est.shape != g.shape:
                raise ValidationError(
                    f"hessian_diag shape {h_est.shape} != params shape {p.shape}."
                )
        else:
            h_est = None

        m = self._m.get(key)
        h = self._h.get(key)
        if m is None or h is None or m.shape != g.shape or h.shape != g.shape:
            m = np.zeros_like(g)
            h = np.ones_like(g)

        m = self.beta1 * m + (1.0 - self.beta1) * g
        if h_est is not None:
            h = self.beta2 * h + (1.0 - self.beta2) * np.maximum(h_est, 0.0)
        else:
            # Gauss-Newton diagonal proxy g^2 with overflow guard for extreme gradients
            g_safe = np.clip(g, -1e150, 1e150)
            h = self.beta2 * h + (1.0 - self.beta2) * (g_safe * g_safe)

        with np.errstate(over="ignore"):
            rho_h = self.rho * h
        rho_h = np.where(np.isfinite(rho_h), rho_h, np.finfo(np.float64).max)
        denom = np.maximum(rho_h, self.eps)
        with np.errstate(over="ignore"):
            update = np.clip(m / denom, -1.0, 1.0)
        if self.weight_decay > 0.0:
            with np.errstate(over="ignore"):
                p = p * (1.0 - self.lr * self.weight_decay)
        with np.errstate(over="ignore"):
            out = p - self.lr * update
        if not np.all(np.isfinite(out)):
            raise NumericalError("SophiaOptimizer update exceeded finite precision.")

        self._m[key] = m
        self._h[key] = h
        self.step_count += 1
        return out

    def reset(self) -> None:
        """Clear momentum and Hessian diagonal buffers and reset step counter."""
        self._m.clear()
        self._h.clear()
        self.step_count = 0

    def state_dict(self) -> dict[str, object]:
        """Return a detached checkpoint of optimizer state."""
        return {
            "step_count": int(self.step_count),
            "m": {k: v.copy() for k, v in self._m.items()},
            "h": {k: v.copy() for k, v in self._h.items()},
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore optimizer state from a checkpoint produced by ``state_dict``."""
        if (
            not isinstance(state, dict)
            or "step_count" not in state
            or "m" not in state
            or "h" not in state
        ):
            raise ValidationError(
                "SophiaOptimizer state_dict must contain 'step_count', 'm', and 'h'."
            )
        step_count = _validate_int_scalar(state["step_count"], "step_count", min_value=0)
        raw_m, raw_h = state["m"], state["h"]
        if not isinstance(raw_m, dict) or not isinstance(raw_h, dict):
            raise ValidationError("SophiaOptimizer state_dict 'm' and 'h' must be dicts.")
        if set(raw_m.keys()) != set(raw_h.keys()):
            raise ValidationError("SophiaOptimizer state_dict 'm' and 'h' must have matching keys.")
        restored_m: dict[int, np.ndarray] = {}
        restored_h: dict[int, np.ndarray] = {}
        for k in raw_m:
            m_arr = _as_finite_float_array(raw_m[k], f"m[{k!r}]")
            h_arr = _as_finite_float_array(raw_h[k], f"h[{k!r}]")
            if m_arr.shape != h_arr.shape:
                raise ValidationError(f"SophiaOptimizer state_dict shape mismatch for key {k!r}.")
            if np.any(h_arr < 0.0):
                raise ValidationError(f"SophiaOptimizer state_dict 'h[{k!r}]' must be nonnegative.")
            restored_m[k] = m_arr
            restored_h[k] = h_arr
        self._m = restored_m
        self._h = restored_h
        self.step_count = step_count


__all__ = [
    "CosineWarmupSchedule",
    "MuonOptimizer",
    "SophiaOptimizer",
    "hybrid_qnm",
    "newton_schulz_orthogonalize",
]
