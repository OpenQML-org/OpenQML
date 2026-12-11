"""Quantum Natural Gradient Optimizer (Fubini-Study metric + damped Cholesky + Armijo line search).

Supports exact Fubini-Study metric (`quantum_metric`), block-diagonal QFI, and O(P)
2-SPSA diagonal QFI approximation, paired with exact `adjoint_vjp` gradients and
adaptive Levenberg-Marquardt damping for monotone variational convergence.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ..errors import ValidationError

MetricMode = Literal["exact", "block_diagonal", "spsa_diagonal"]


@dataclass(frozen=True)
class QNGResult:
    params: np.ndarray
    loss: float
    converged: bool
    termination_reason: str
    n_steps: int
    n_loss_evals: int
    n_metric_evals: int
    loss_history: tuple[float, ...]
    grad_norm_history: tuple[float, ...]
    cond_number_history: tuple[float, ...]
    damping_history: tuple[float, ...]
    step_size_history: tuple[float, ...]
    wall_time_s: float
    step_times_s: tuple[float, ...] = field(default_factory=tuple)


def _is_bool(val: Any) -> bool:
    return isinstance(val, (bool, np.bool_))


def _to_float64_1d(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        t = x.detach().cpu()
        if hasattr(t, "double"):
            t = t.double()
        x = t.numpy()
    raw = np.asarray(x)
    if raw.dtype == np.bool_ or np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise ValidationError(
            f"Parameters must contain real numeric values; got dtype {raw.dtype}."
        )
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValidationError("Parameters must contain only finite values.")
    return arr.copy()


class QuantumNaturalGradientOptimizer:
    """Damped Quantum Natural Gradient optimizer with Armijo backtracking line search."""

    def __init__(
        self,
        *,
        metric_mode: MetricMode = "exact",
        blocks: Sequence[Sequence[int]] | None = None,
        lr: float = 1.0,
        damping_init: float = 1e-3,
        damping_bounds: tuple[float, float] = (1e-8, 1e4),
        damping_factors: tuple[float, float] = (2.0, 3.0),
        gain_thresholds: tuple[float, float] = (0.25, 0.75),
        armijo_c1: float = 1e-4,
        armijo_tau: float = 0.5,
        max_backtracks: int = 15,
        spsa_samples: int = 4,
        spsa_eps: float = 1e-2,
        spsa_ema: float = 0.85,
        max_step_norm: float | None = 1.0,
        seed: int | None = None,
    ) -> None:
        if metric_mode not in {"exact", "block_diagonal", "spsa_diagonal"}:
            raise ValidationError(f"Unsupported metric_mode {metric_mode!r}.")
        if (
            _is_bool(lr)
            or _is_bool(damping_init)
            or not (math.isfinite(lr) and lr > 0.0)
            or not (math.isfinite(damping_init) and damping_init > 0.0)
        ):
            raise ValidationError("lr and damping_init must be finite and strictly positive.")
        if (
            len(damping_bounds) != 2
            or _is_bool(damping_bounds[0])
            or _is_bool(damping_bounds[1])
            or not math.isfinite(damping_bounds[0])
            or not math.isfinite(damping_bounds[1])
            or damping_bounds[0] <= 0.0
            or damping_bounds[0] > damping_bounds[1]
        ):
            raise ValidationError("Invalid damping_bounds.")
        if (
            len(gain_thresholds) != 2
            or _is_bool(gain_thresholds[0])
            or _is_bool(gain_thresholds[1])
            or not math.isfinite(gain_thresholds[0])
            or not math.isfinite(gain_thresholds[1])
            or gain_thresholds[0] <= 0.0
            or gain_thresholds[0] >= gain_thresholds[1]
        ):
            raise ValidationError("gain_thresholds must be finite (lo, hi) with 0 < lo < hi.")
        if (
            _is_bool(max_backtracks)
            or not isinstance(max_backtracks, (int, np.integer))
            or int(max_backtracks) < 0
        ):
            raise ValidationError("max_backtracks must be a non-negative integer.")
        if (
            _is_bool(armijo_c1)
            or _is_bool(armijo_tau)
            or not (math.isfinite(armijo_c1) and 0.0 < armijo_c1 < 1.0)
            or not (math.isfinite(armijo_tau) and 0.0 < armijo_tau < 1.0)
        ):
            raise ValidationError("armijo_c1 and armijo_tau must be finite and lie in (0, 1).")
        if (
            _is_bool(spsa_samples)
            or not isinstance(spsa_samples, (int, np.integer))
            or int(spsa_samples) < 1
            or _is_bool(spsa_eps)
            or not (math.isfinite(spsa_eps) and spsa_eps > 0.0)
        ):
            raise ValidationError("spsa_samples must be >= 1 and spsa_eps must be finite and > 0.")
        if _is_bool(spsa_ema) or not (math.isfinite(spsa_ema) and 0.0 <= spsa_ema < 1.0):
            raise ValidationError("spsa_ema must be finite and lie in [0, 1).")
        if (
            len(damping_factors) != 2
            or _is_bool(damping_factors[0])
            or _is_bool(damping_factors[1])
            or not (math.isfinite(damping_factors[0]) and damping_factors[0] > 1.0)
            or not (math.isfinite(damping_factors[1]) and damping_factors[1] > 1.0)
        ):
            raise ValidationError("damping_factors must be finite and > 1.0.")
        if max_step_norm is not None and (
            _is_bool(max_step_norm) or not (math.isfinite(max_step_norm) and max_step_norm > 0.0)
        ):
            raise ValidationError("max_step_norm must be finite and strictly positive when set.")
        if seed is not None and (
            _is_bool(seed) or not isinstance(seed, (int, np.integer)) or int(seed) < 0
        ):
            raise ValidationError("seed must be a non-negative integer or None.")
        materialized_blocks: tuple[tuple[int, ...], ...] | None = None
        if blocks is not None:
            if isinstance(blocks, (str, bytes)):
                raise ValidationError(
                    "blocks must be non-empty and contain non-empty integer index blocks."
                )
            try:
                raw_blocks = tuple(blocks)
            except TypeError as exc:
                raise ValidationError(
                    "blocks must be non-empty and contain non-empty integer index blocks."
                ) from exc
            parsed_blocks: list[tuple[int, ...]] = []
            for b in raw_blocks:
                if isinstance(b, (str, bytes)):
                    raise ValidationError(
                        "blocks must be non-empty and contain non-empty integer index blocks."
                    )
                try:
                    block_items = tuple(b)
                except TypeError as exc:
                    raise ValidationError(
                        "blocks must be non-empty and contain non-empty integer index blocks."
                    ) from exc
                if not block_items or any(
                    _is_bool(i) or not isinstance(i, (int, np.integer)) for i in block_items
                ):
                    raise ValidationError(
                        "blocks must be non-empty and contain non-empty integer index blocks."
                    )
                parsed_blocks.append(tuple(int(i) for i in block_items))
            if not parsed_blocks:
                raise ValidationError(
                    "blocks must be non-empty and contain non-empty integer index blocks."
                )
            materialized_blocks = tuple(parsed_blocks)

        self.metric_mode: MetricMode = metric_mode
        self.blocks = materialized_blocks
        self.lr = float(lr)
        self._damping_init = float(np.clip(damping_init, damping_bounds[0], damping_bounds[1]))
        self.damping = self._damping_init
        self.damping_bounds = (float(damping_bounds[0]), float(damping_bounds[1]))
        self.damping_factors = (float(damping_factors[0]), float(damping_factors[1]))
        self.gain_thresholds = (float(gain_thresholds[0]), float(gain_thresholds[1]))
        self.armijo_c1 = float(armijo_c1)
        self.armijo_tau = float(armijo_tau)
        self.max_backtracks = int(max_backtracks)
        self.spsa_samples = int(spsa_samples)
        self.spsa_eps = float(spsa_eps)
        self.spsa_ema = float(spsa_ema)
        self.max_step_norm = None if max_step_norm is None else float(max_step_norm)
        self._rng = np.random.default_rng(seed)
        self._spsa_diag_ema: np.ndarray | None = None

    def reset(self) -> None:
        """Reset adaptive damping and SPSA diagonal EMA state."""
        self.damping = self._damping_init
        self._spsa_diag_ema = None

    def _solve_damped_pd(
        self, g: np.ndarray, grad: np.ndarray, lam: float
    ) -> tuple[np.ndarray, float, float]:
        """Solve (g + lam * I) dx = grad via Cholesky with jitter escalation; return (dx,
        used_lam, cond).
        """
        n = grad.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64), lam, 1.0
        if not np.all(np.isfinite(g)):
            raise ValidationError("Metric matrix must contain only finite values.")
        g_sym = 0.5 * (g + g.T)
        used_lam = lam
        for _ in range(8):
            try:
                L = np.linalg.cholesky(g_sym + used_lam * np.eye(n, dtype=np.float64))
                y = np.linalg.solve(L, grad)
                dx = np.linalg.solve(L.T, y)
                evals = np.linalg.eigvalsh(g_sym)
                lo = float(evals[0]) + used_lam
                hi = float(evals[-1]) + used_lam
                return dx, used_lam, hi / max(lo, 1e-30)
            except np.linalg.LinAlgError:
                used_lam = min(self.damping_bounds[1], max(10.0 * used_lam, 1e-6))
        # Eigendecomposition PSD fallback
        evals, evecs = np.linalg.eigh(g_sym)
        evals_pos = np.maximum(evals, 0.0) + used_lam
        dx = (evecs * (1.0 / evals_pos)[None, :]) @ (evecs.T @ grad)
        return dx, used_lam, float(evals_pos[-1] / max(evals_pos[0], 1e-30))

    def _estimate_spsa_diagonal(
        self,
        params: np.ndarray,
        overlap_fn: Callable[[np.ndarray, np.ndarray], float],
    ) -> np.ndarray:
        p = params.shape[0]
        c = self.spsa_eps
        acc = np.zeros(p, dtype=np.float64)
        for _ in range(self.spsa_samples):
            d1 = self._rng.choice((-1.0, 1.0), size=p)
            d2 = self._rng.choice((-1.0, 1.0), size=p)
            f_pp = float(overlap_fn(params, params + c * d1 + c * d2))
            f_p0 = float(overlap_fn(params, params + c * d1))
            f_mp = float(overlap_fn(params, params - c * d1 + c * d2))
            f_m0 = float(overlap_fn(params, params - c * d1))
            if not (
                math.isfinite(f_pp)
                and math.isfinite(f_p0)
                and math.isfinite(f_mp)
                and math.isfinite(f_m0)
            ):
                raise ValidationError("overlap_fn must return finite values.")
            delta_f = f_pp - f_p0 - f_mp + f_m0
            acc += (-delta_f / (4.0 * c * c)) * (d1 * d2)
        est = acc / float(self.spsa_samples)
        if self._spsa_diag_ema is None or self._spsa_diag_ema.shape != est.shape:
            self._spsa_diag_ema = est
        else:
            self._spsa_diag_ema = self.spsa_ema * self._spsa_diag_ema + (1.0 - self.spsa_ema) * est
        return np.maximum(self._spsa_diag_ema, 0.0)

    def _compute_direction(
        self,
        params: np.ndarray,
        grad: np.ndarray,
        metric_fn: Callable[[np.ndarray], np.ndarray] | None,
        overlap_fn: Callable[[np.ndarray, np.ndarray], float] | None,
        lam: float,
    ) -> tuple[np.ndarray, float, float, float]:
        """Return (descent_dir p_t, used_lam, cond, p^T g p)."""
        p_dim = params.shape[0]
        if self.metric_mode == "spsa_diagonal":
            if overlap_fn is None:
                raise ValidationError("spsa_diagonal mode requires overlap_fn (or a Circuit).")
            diag_g = self._estimate_spsa_diagonal(params, overlap_fn)
            denom = diag_g + lam
            dx = grad / denom
            p_dir = -dx
            cond = float(np.max(denom) / max(float(np.min(denom)), 1e-30))
            pgp = float(np.sum(diag_g * p_dir * p_dir))
            return p_dir, lam, cond, pgp

        if metric_fn is None:
            raise ValidationError(f"{self.metric_mode} mode requires metric_fn (or a Circuit).")
        g_raw = np.asarray(metric_fn(params))
        if (
            g_raw.dtype == np.bool_
            or np.iscomplexobj(g_raw)
            or not np.issubdtype(g_raw.dtype, np.number)
        ):
            raise ValidationError(
                f"metric_fn must return real numeric values; got dtype {g_raw.dtype}."
            )
        g_full = np.asarray(g_raw, dtype=np.float64)
        if g_full.shape != (p_dim, p_dim):
            raise ValidationError(
                f"metric_fn must return shape ({p_dim}, {p_dim}), got {g_full.shape}."
            )
        if not np.all(np.isfinite(g_full)):
            raise ValidationError("metric_fn must return only finite values.")

        if self.metric_mode == "block_diagonal":
            blocks = self.blocks or tuple((i,) for i in range(p_dim))
            flat = [i for b in blocks for i in b]
            if len(flat) != p_dim or set(flat) != set(range(p_dim)):
                raise ValidationError(f"blocks must partition range({p_dim}) exactly once.")
            dx = np.zeros(p_dim, dtype=np.float64)
            cond_max = 1.0
            used_lam = lam
            pgp = 0.0
            for blk in blocks:
                idx = np.asarray(blk, dtype=np.intp)
                sub_g = g_full[np.ix_(idx, idx)]
                sub_dx, sub_lam, sub_cond = self._solve_damped_pd(sub_g, grad[idx], lam)
                dx[idx] = sub_dx
                used_lam = max(used_lam, sub_lam)
                cond_max = max(cond_max, sub_cond)
                pgp += float(sub_dx @ (0.5 * (sub_g + sub_g.T)) @ sub_dx)
            return -dx, used_lam, cond_max, pgp

        # Exact full metric
        dx, used_lam, cond = self._solve_damped_pd(g_full, grad, lam)
        p_dir = -dx
        pgp = float(p_dir @ (0.5 * (g_full + g_full.T)) @ p_dir)
        return p_dir, used_lam, cond, pgp

    def step(
        self,
        params: np.ndarray,
        loss_fn: Callable[[np.ndarray], float],
        grad_fn: Callable[[np.ndarray], np.ndarray],
        metric_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        overlap_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    ) -> tuple[np.ndarray, float, dict[str, float]]:
        """Execute a single damped QNG step with Armijo backtracking line search."""
        theta = _to_float64_1d(params)
        loss_0 = float(loss_fn(theta))
        if not math.isfinite(loss_0):
            raise ValidationError("loss_fn must return a finite value.")
        grad = _to_float64_1d(grad_fn(theta))
        if grad.shape != theta.shape:
            raise ValidationError(f"grad_fn returned shape {grad.shape}; expected {theta.shape}.")
        grad_norm = float(np.linalg.norm(grad))
        loss_evals = 1
        metric_evals = 1

        if grad_norm == 0.0:
            return (
                theta,
                loss_0,
                {
                    "grad_norm": 0.0,
                    "cond": 1.0,
                    "damping": self.damping,
                    "step_size": 0.0,
                    "loss_evals": float(loss_evals),
                    "metric_evals": 0.0,
                    "accepted": 1.0,
                },
            )

        for attempt in range(2):
            p_dir, used_lam, cond, pgp = self._compute_direction(
                theta, grad, metric_fn, overlap_fn, self.damping
            )
            if attempt > 0:
                metric_evals += 1
            dir_deriv = float(np.dot(grad, p_dir))
            if not (math.isfinite(dir_deriv) and np.all(np.isfinite(p_dir))) or dir_deriv >= 0.0:
                p_dir = -grad
                dir_deriv = -grad_norm * grad_norm
                pgp = 0.0
            if self.max_step_norm is not None:
                p_norm = float(np.linalg.norm(p_dir))
                if p_norm > self.max_step_norm:
                    scale = self.max_step_norm / p_norm
                    p_dir = p_dir * scale
                    dir_deriv *= scale
                    pgp *= scale * scale

            eta = self.lr
            accepted = False
            next_theta = theta
            next_loss = loss_0
            backtracks = 0
            for m in range(self.max_backtracks + 1):
                cand = theta + eta * p_dir
                cand_loss = float(loss_fn(cand))
                loss_evals += 1
                if (
                    math.isfinite(cand_loss)
                    and cand_loss <= loss_0 + self.armijo_c1 * eta * dir_deriv
                ):
                    accepted = True
                    next_theta = cand
                    next_loss = cand_loss
                    backtracks = m
                    break
                eta *= self.armijo_tau

            if accepted:
                pred_red = max(-eta * dir_deriv - 0.5 * eta * eta * pgp, 1e-12)
                rho = (loss_0 - next_loss) / pred_red
                g_down, g_up = self.damping_factors
                r_lo, r_hi = self.gain_thresholds
                if rho > r_hi and backtracks == 0:
                    self.damping = max(self.damping_bounds[0], used_lam / g_down)
                elif rho < r_lo or backtracks > 2:
                    self.damping = min(self.damping_bounds[1], used_lam * g_up)
                else:
                    self.damping = used_lam
                return (
                    next_theta,
                    next_loss,
                    {
                        "grad_norm": grad_norm,
                        "cond": cond,
                        "damping": used_lam,
                        "step_size": eta,
                        "loss_evals": float(loss_evals),
                        "metric_evals": float(metric_evals),
                        "accepted": 1.0,
                    },
                )
            # Escalate damping and retry once
            self.damping = min(self.damping_bounds[1], used_lam * (self.damping_factors[1] ** 2))

        return (
            theta,
            loss_0,
            {
                "grad_norm": grad_norm,
                "cond": cond,
                "damping": self.damping,
                "step_size": 0.0,
                "loss_evals": float(loss_evals),
                "metric_evals": float(metric_evals),
                "accepted": 0.0,
            },
        )

    def minimize(
        self,
        circuit_or_loss: Any,
        init_params: np.ndarray,
        *,
        observable: Any | None = None,
        parameters: Sequence[str] | None = None,
        grad_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        metric_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        overlap_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
        max_steps: int = 100,
        grad_tol: float = 1e-6,
        loss_tol: float = 1e-9,
        callback: Callable[[int, np.ndarray, float, dict[str, float]], None] | None = None,
    ) -> QNGResult:
        """Run full QNG optimization loop on a Circuit+Observable or callable loss."""
        from ..ir.core import Circuit

        if (
            _is_bool(max_steps)
            or not isinstance(max_steps, (int, np.integer))
            or int(max_steps) < 0
        ):
            raise ValidationError("max_steps must be a non-negative integer.")
        max_steps = int(max_steps)
        if (
            _is_bool(grad_tol)
            or _is_bool(loss_tol)
            or not isinstance(grad_tol, (int, float, np.integer, np.floating))
            or not isinstance(loss_tol, (int, float, np.integer, np.floating))
            or not (math.isfinite(grad_tol) and grad_tol >= 0.0)
            or not (math.isfinite(loss_tol) and loss_tol >= 0.0)
        ):
            raise ValidationError("grad_tol and loss_tol must be finite and non-negative.")
        grad_tol = float(grad_tol)
        loss_tol = float(loss_tol)
        theta = _to_float64_1d(init_params)

        if isinstance(circuit_or_loss, Circuit):
            if observable is None:
                raise ValidationError("observable is required when minimizing a Circuit.")
            circ = circuit_or_loss
            param_names = tuple(parameters) if parameters is not None else tuple(circ.parameters)
            if len(param_names) != theta.shape[0]:
                raise ValidationError(
                    f"init_params length {theta.shape[0]} does not match circuit "
                    f"parameters {len(param_names)}."
                )

            from ..sim.dense import expectation, statevector
            from . import quantum_metric
            from .adjoint import adjoint_vjp

            def _bind(v: np.ndarray) -> dict[str, float]:
                return {name: float(val) for name, val in zip(param_names, v, strict=False)}

            def loss_fn(v: np.ndarray) -> float:
                return float(np.real(expectation(circ, observable, _bind(v))))

            def _default_grad(v: np.ndarray) -> np.ndarray:
                g = adjoint_vjp(
                    circ,
                    (observable,),
                    _bind(v),
                    np.ones((1, 1), dtype=np.float64),
                    parameters=param_names,
                )
                return np.asarray(g, dtype=np.float64).reshape(-1)

            qm_plan = (
                quantum_metric(circ, parameters=param_names)
                if (metric_fn is None and self.metric_mode != "spsa_diagonal")
                else None
            )

            def _default_metric(v: np.ndarray) -> np.ndarray:
                assert qm_plan is not None
                return np.asarray(qm_plan.matrix(_bind(v)), dtype=np.float64)

            _overlap_cache: list[Any] = [None, None]

            def _default_overlap(v1: np.ndarray, v2: np.ndarray) -> float:
                k1 = np.asarray(v1, dtype=np.float64).tobytes()
                if _overlap_cache[0] == k1:
                    s1 = _overlap_cache[1]
                else:
                    s1 = statevector(circ, _bind(v1))
                    _overlap_cache[0] = k1
                    _overlap_cache[1] = s1
                s2 = statevector(circ, _bind(v2))
                ov = np.vdot(s1, s2)
                return float(ov.real * ov.real + ov.imag * ov.imag)

            grad_fn = grad_fn or _default_grad
            metric_fn = metric_fn or _default_metric
            overlap_fn = overlap_fn or _default_overlap
        else:
            loss_fn = circuit_or_loss
            if grad_fn is None:
                raise ValidationError("grad_fn is required when minimizing a custom callable.")

        t_start = time.perf_counter()
        cur_loss = float(loss_fn(theta))
        if not math.isfinite(cur_loss):
            raise ValidationError("loss_fn must return a finite value.")
        loss_hist = [cur_loss]
        grad_hist: list[float] = []
        cond_hist: list[float] = []
        damp_hist: list[float] = []
        step_hist: list[float] = []
        step_times: list[float] = []
        total_loss_evals = 1
        total_metric_evals = 0
        reason = "max_steps"
        converged = False

        for k in range(max_steps):
            ts = time.perf_counter()
            next_theta, next_loss, info = self.step(
                theta, loss_fn, grad_fn, metric_fn=metric_fn, overlap_fn=overlap_fn
            )
            step_times.append(time.perf_counter() - ts)
            total_loss_evals += int(info["loss_evals"])
            total_metric_evals += int(info["metric_evals"])
            grad_hist.append(float(info["grad_norm"]))
            cond_hist.append(float(info["cond"]))
            damp_hist.append(float(info["damping"]))
            step_hist.append(float(info["step_size"]))

            if callback is not None:
                callback(k, next_theta, next_loss, info)

            if info["grad_norm"] <= grad_tol:
                theta, cur_loss = next_theta, next_loss
                loss_hist.append(cur_loss)
                converged = True
                reason = "grad_tol"
                break
            if info["accepted"] < 0.5:
                reason = "line_search_failed"
                break

            d_loss = abs(cur_loss - next_loss)
            theta, cur_loss = next_theta, next_loss
            loss_hist.append(cur_loss)
            if d_loss <= loss_tol:
                converged = True
                reason = "loss_tol"
                break

        return QNGResult(
            params=theta,
            loss=cur_loss,
            converged=converged,
            termination_reason=reason,
            n_steps=len(grad_hist),
            n_loss_evals=total_loss_evals,
            n_metric_evals=total_metric_evals,
            loss_history=tuple(loss_hist),
            grad_norm_history=tuple(grad_hist),
            cond_number_history=tuple(cond_hist),
            damping_history=tuple(damp_hist),
            step_size_history=tuple(step_hist),
            wall_time_s=time.perf_counter() - t_start,
            step_times_s=tuple(step_times),
        )


__all__ = ["MetricMode", "QNGResult", "QuantumNaturalGradientOptimizer"]
