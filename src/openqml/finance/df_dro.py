"""Decision-Focused Wasserstein DRO with differentiable L1 deadzones and bounded-spectrum quantum
policies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit
from ..ir.observables import PauliString
from ..sim.dense import expectations, statevector


@dataclass(frozen=True)
class DeadzoneProjectionResult:
    """Primal-dual output of the L1-turnover deadzone box-simplex projection."""

    weights: np.ndarray
    dual_nu: float
    active_mask: np.ndarray
    deadzone_mask: np.ndarray
    residual: float
    upper_boundary_mask: np.ndarray | None = None
    lower_boundary_mask: np.ndarray | None = None


def _check_real_scalar(val: object, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise ValidationError(f"{name} must be a finite real number.")
    fval = float(val)
    if not np.isfinite(fval):
        raise ValidationError(f"{name} must be finite.")
    return fval


def _check_real_array(arr: object, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or raw.dtype.kind not in "fiu":
        raise ValidationError(f"{name} must contain real numeric values.")
    return np.asarray(raw, dtype=np.float64)


def _check_int(val: object, name: str, *, min_value: int = 1) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer >= {min_value}.")
    ival = int(val)
    if ival < min_value:
        raise ValidationError(f"{name} must be at least {min_value}.")
    return ival


def _soft_threshold(y: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    return np.sign(y) * np.maximum(np.abs(y) - kappa, 0.0)


def _eval_primal(
    z: np.ndarray,
    w_prev: np.ndarray,
    kappa: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    nu: float,
) -> np.ndarray:
    return np.clip(w_prev + _soft_threshold(z - nu - w_prev, kappa), lower, upper)


def solve_deadzone_projection(
    target: np.ndarray,
    prev_weights: np.ndarray,
    *,
    budget: float = 1.0,
    lower: float | np.ndarray = 0.0,
    upper: float | np.ndarray = 1.0,
    tc_costs: float | np.ndarray = 0.0,
    tc_penalty: float = 1.0,
) -> DeadzoneProjectionResult:
    """Exact O(N log N) breakpoint solver for the L1-turnover deadzone box-simplex projection:

        w*(z; w_prev) = argmin_{w in C} 0.5 ||w - z||_2^2 + tc_penalty * ||tc_costs * (w -
        w_prev)||_1
        C = {w in R^N : sum(w) = budget, lower <= w <= upper}.

    Returns machine-precision feasible weights (|sum(w) - budget| <= 1e-13) and
    active/deadzone masks for the exact O(N) Clarke-Jacobian backward pass.
    """
    z = _check_real_array(target, "target").reshape(-1)
    n = z.shape[0]
    if n < 1:
        raise ValidationError("target must be non-empty.")
    w_prev = _check_real_array(prev_weights, "prev_weights").reshape(-1)
    if w_prev.shape[0] != n:
        raise ValidationError("target and prev_weights must have the same length.")
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(w_prev)):
        raise ValidationError("target and prev_weights must contain only finite values.")
    budget = _check_real_scalar(budget, "budget")
    try:
        lo = np.broadcast_to(_check_real_array(lower, "lower"), (n,)).copy()
        hi = np.broadcast_to(_check_real_array(upper, "upper"), (n,)).copy()
    except ValueError as exc:
        raise ValidationError(f"lower and upper bounds must broadcast to length {n}.") from exc
    if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
        raise ValidationError("lower and upper bounds must be finite.")
    if np.any(lo > hi):
        raise ValidationError("lower bounds must not exceed upper bounds.")
    if budget < float(np.sum(lo)) - 1e-12 or budget > float(np.sum(hi)) + 1e-12:
        raise ValidationError(
            f"Budget {budget} is infeasible for bounds sum in [{np.sum(lo)}, {np.sum(hi)}]."
        )
    tc_penalty = _check_real_scalar(tc_penalty, "tc_penalty")
    try:
        c = np.broadcast_to(_check_real_array(tc_costs, "tc_costs"), (n,)).copy()
    except ValueError as exc:
        raise ValidationError(f"tc_costs must broadcast to length {n}.") from exc
    if not np.all(np.isfinite(c)) or np.any(c < 0.0) or tc_penalty < 0.0:
        raise ValidationError("Transaction costs and tc_penalty must be finite and non-negative.")
    kappa = tc_penalty * c

    # Shift z by its median to avoid catastrophic cancellation when z has large common offset.
    z_sorted = np.sort(z)
    mid_idx = len(z_sorted) // 2
    if len(z_sorted) % 2 == 1:
        z_shift = float(z_sorted[mid_idx])
    else:
        z_shift = 0.5 * float(z_sorted[mid_idx - 1]) + 0.5 * float(z_sorted[mid_idx])
    z_s = z - z_shift

    # All kinks of the piecewise-linear non-increasing function S(nu) = sum_i w_i(nu):
    # w_i(nu) transitions at:
    #   z_i - w_prev_i +/- kappa_i (deadzone edges)
    #   z_i - lo_i +/- kappa_i (lower box clamp)
    #   z_i - hi_i +/- kappa_i (upper box clamp)
    kinks = np.unique(
        np.concatenate(
            [
                z_s - w_prev - kappa,
                z_s - w_prev + kappa,
                z_s - lo - kappa,
                z_s - lo + kappa,
                z_s - hi - kappa,
                z_s - hi + kappa,
            ]
        )
    )
    # S(nu) is non-increasing in nu; find bracketing interval via binary search on sorted kinks.
    s_min = float(np.sum(_eval_primal(z_s, w_prev, kappa, lo, hi, float(kinks[-1]))))
    s_max = float(np.sum(_eval_primal(z_s, w_prev, kappa, lo, hi, float(kinks[0]))))

    if abs(s_max - budget) <= 1e-14:
        nu_s = float(kinks[0])
    elif abs(s_min - budget) <= 1e-14:
        nu_s = float(kinks[-1])
    else:
        left, right = 0, len(kinks) - 1
        while right - left > 1:
            mid = (left + right) // 2
            s_mid = float(np.sum(_eval_primal(z_s, w_prev, kappa, lo, hi, float(kinks[mid]))))
            if s_mid > budget:
                left = mid
            else:
                right = mid
        nu_lo, nu_hi = float(kinks[left]), float(kinks[right])
        s_lo = float(np.sum(_eval_primal(z_s, w_prev, kappa, lo, hi, nu_lo)))
        s_hi = float(np.sum(_eval_primal(z_s, w_prev, kappa, lo, hi, nu_hi)))
        # S(nu) is strictly affine on [nu_lo, nu_hi] since no kinks lie strictly inside!
        if abs(s_lo - s_hi) <= 1e-15:
            nu_s = 0.5 * nu_lo + 0.5 * nu_hi
        elif (
            abs(s_hi - budget) <= 1e-14
            and right + 1 < len(kinks)
            and abs(
                float(np.sum(_eval_primal(z_s, w_prev, kappa, lo, hi, float(kinks[right + 1]))))
                - budget
            )
            <= 1e-14
        ):
            # S(nu) has a flat deadzone plateau [kinks[right], kinks[p_end]] at budget;
            # pick the plateau interior midpoint so all frozen assets stay strictly inside deadzone.
            p_lo, p_hi = right, len(kinks) - 1
            while p_hi - p_lo > 1:
                p_mid = (p_lo + p_hi) // 2
                s_pm = float(np.sum(_eval_primal(z_s, w_prev, kappa, lo, hi, float(kinks[p_mid]))))
                if abs(s_pm - budget) <= 1e-14:
                    p_lo = p_mid
                else:
                    p_hi = p_mid
            if (
                abs(
                    float(np.sum(_eval_primal(z_s, w_prev, kappa, lo, hi, float(kinks[p_hi]))))
                    - budget
                )
                <= 1e-14
            ):
                p_end = p_hi
            else:
                p_end = p_lo
            nu_s = 0.5 * float(kinks[right]) + 0.5 * float(kinks[p_end])
        else:
            frac = float(np.clip((s_lo - budget) / (s_lo - s_hi), 0.0, 1.0))
            nu_s = (1.0 - frac) * nu_lo + frac * nu_hi
            # Refine nu_s with one secant/bisection polish when z has huge dynamic range
            s_cur = float(np.sum(_eval_primal(z_s, w_prev, kappa, lo, hi, nu_s)))
            if abs(s_cur - budget) > 1e-13:
                lo_b, hi_b = nu_lo, nu_hi
                for _ in range(40):
                    if s_cur > budget:
                        lo_b = nu_s
                    else:
                        hi_b = nu_s
                    nu_s = 0.5 * lo_b + 0.5 * hi_b
                    s_cur = float(np.sum(_eval_primal(z_s, w_prev, kappa, lo, hi, nu_s)))
                    if abs(s_cur - budget) <= 1e-14 or (0.5 * hi_b - 0.5 * lo_b) <= 0.5e-15 * max(
                        1.0, abs(nu_s)
                    ):
                        break

    nu_star = nu_s + z_shift
    w_star = _eval_primal(z_s, w_prev, kappa, lo, hi, nu_s)
    # Final bounded sum polish if floating-point cancellation leaves residual > 1e-13
    rem = budget - float(np.sum(w_star))
    if abs(rem) > 1e-13:
        if rem > 0.0:
            slack = hi - w_star
            mask = slack > 1e-15
            total_slack = float(np.sum(slack[mask]))
            if total_slack > 0.0:
                w_star[mask] += rem * (slack[mask] / total_slack)
        else:
            slack = w_star - lo
            mask = slack > 1e-15
            total_slack = float(np.sum(slack[mask]))
            if total_slack > 0.0:
                w_star[mask] += rem * (slack[mask] / total_slack)
        w_star = np.clip(w_star, lo, hi)
    eps_box = 1e-11 * max(1.0, float(np.max(np.abs(hi - lo))))
    eps_shift = 1e-11 * max(1.0, float(np.max(np.abs(z_s))), float(np.max(kappa)))
    shift = z_s - nu_s - w_prev
    in_box_interior = (w_star > lo + eps_box) & (w_star < hi - eps_box)
    outside_deadzone = (kappa <= 0.0) | (np.abs(shift) > kappa + eps_shift)
    active_mask = in_box_interior & outside_deadzone
    deadzone_mask = (
        (kappa > 0.0)
        & (w_prev > lo + eps_box)
        & (w_prev < hi - eps_box)
        & (np.abs(shift) < kappa - eps_shift)
    )
    upper_boundary_mask = np.zeros(n, dtype=bool)
    lower_boundary_mask = np.zeros(n, dtype=bool)
    if not np.any(active_mask) and np.any(deadzone_mask):
        upper_edge = z_s - w_prev - kappa
        lower_edge = z_s - w_prev + kappa
        u_max = float(np.max(upper_edge[deadzone_mask]))
        l_min = float(np.min(lower_edge[deadzone_mask]))
        upper_boundary_mask = deadzone_mask & (upper_edge >= u_max - eps_shift)
        lower_boundary_mask = deadzone_mask & (lower_edge <= l_min + eps_shift)
    residual = abs(float(np.sum(w_star)) - budget)
    return DeadzoneProjectionResult(
        weights=w_star,
        dual_nu=nu_star,
        active_mask=active_mask,
        deadzone_mask=deadzone_mask,
        residual=residual,
        upper_boundary_mask=upper_boundary_mask,
        lower_boundary_mask=lower_boundary_mask,
    )


def deadzone_projection_vjp(
    grad_out: np.ndarray,
    result: DeadzoneProjectionResult,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(N) Clarke-Jacobian VJP (dL/dz, dL/dw_prev) for DeadzoneProjectionResult."""
    g = _check_real_array(grad_out, "grad_out").reshape(-1)
    act = result.active_mask.astype(np.float64)
    if g.shape != act.shape or not np.all(np.isfinite(g)):
        raise ValidationError(f"grad_out must be finite with length {act.shape[0]}.")
    dz = result.deadzone_mask.astype(np.float64)
    n_act = float(np.sum(act))
    if n_act < 0.5:
        grad_z = np.zeros_like(g)
        n_dz = float(np.sum(dz))
        if n_dz > 0.5:
            mean_g_dz = float(np.dot(dz, g)) / n_dz
            u_bnd = result.upper_boundary_mask
            l_bnd = result.lower_boundary_mask
            if u_bnd is not None and l_bnd is not None:
                u_f = u_bnd.astype(np.float64)
                l_f = l_bnd.astype(np.float64)
                n_u = float(np.sum(u_f))
                n_l = float(np.sum(l_f))
                if n_u > 0.5 and n_l > 0.5:
                    g_upper_mean = float(np.dot(u_f, g)) / n_u
                    g_lower_mean = float(np.dot(l_f, g)) / n_l
                    c_lo = min(g_upper_mean, g_lower_mean)
                    c_hi = max(g_upper_mean, g_lower_mean)
                    c_dz = float(np.clip(mean_g_dz, c_lo, c_hi))
                else:
                    c_dz = mean_g_dz
            else:
                c_dz = mean_g_dz
            grad_prev = dz * (g - c_dz)
        else:
            grad_prev = np.zeros_like(g)
        return grad_z, grad_prev
    mean_g_act = float(np.dot(act, g)) / n_act
    grad_z = act * (g - mean_g_act)
    # Differentiating sum_{i in A} (z_i - nu* +/- kappa_i) + sum_{j in D} w_prev_j = B
    # gives d(nu*)/d(w_prev_j) = 1 / |A| for j in D, so:
    # (dw*/dw_prev)^T g = dz * (g - mean_g_act).
    grad_prev = dz * (g - mean_g_act)
    return grad_z, grad_prev


@lru_cache(maxsize=1)
def _get_deadzone_fn():
    import torch

    class _DeadzoneFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx, z_t: torch.Tensor, w_prev_t: torch.Tensor, plan: DeadzoneProjectionPlan
        ) -> torch.Tensor:
            z_np = z_t.detach().to(device="cpu", dtype=torch.float64).numpy()
            wp_np = w_prev_t.detach().to(device="cpu", dtype=torch.float64).numpy()
            unbatched = z_np.ndim == 1
            if unbatched:
                z_np = z_np[None, :]
                wp_np = wp_np[None, :]
            bsz, n = z_np.shape
            w_out = np.empty((bsz, n), dtype=np.float64)
            acts = np.empty((bsz, n), dtype=bool)
            dzs = np.empty((bsz, n), dtype=bool)
            u_bnds = np.empty((bsz, n), dtype=bool)
            l_bnds = np.empty((bsz, n), dtype=bool)
            for b in range(bsz):
                res = plan.solve(z_np[b], wp_np[b])
                w_out[b] = res.weights
                acts[b] = res.active_mask
                dzs[b] = res.deadzone_mask
                u_bnds[b] = (
                    res.upper_boundary_mask
                    if res.upper_boundary_mask is not None
                    else np.zeros(n, dtype=bool)
                )
                l_bnds[b] = (
                    res.lower_boundary_mask
                    if res.lower_boundary_mask is not None
                    else np.zeros(n, dtype=bool)
                )
            ctx.acts = acts
            ctx.dzs = dzs
            ctx.u_bnds = u_bnds
            ctx.l_bnds = l_bnds
            ctx.unbatched = unbatched
            ctx.z_dtype = z_t.dtype
            ctx.z_device = z_t.device
            ctx.wp_dtype = w_prev_t.dtype
            ctx.wp_device = w_prev_t.device
            return torch.as_tensor(
                w_out[0] if unbatched else w_out, dtype=z_t.dtype, device=z_t.device
            )

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            g_np = grad_output.detach().to(device="cpu", dtype=torch.float64).numpy()
            if ctx.unbatched:
                g_np = g_np[None, :]
            bsz, n = g_np.shape
            gz = np.empty((bsz, n), dtype=np.float64)
            gp = np.empty((bsz, n), dtype=np.float64)
            for b in range(bsz):
                dummy = DeadzoneProjectionResult(
                    weights=np.zeros(n),
                    dual_nu=0.0,
                    active_mask=ctx.acts[b],
                    deadzone_mask=ctx.dzs[b],
                    residual=0.0,
                    upper_boundary_mask=ctx.u_bnds[b],
                    lower_boundary_mask=ctx.l_bnds[b],
                )
                gz[b], gp[b] = deadzone_projection_vjp(g_np[b], dummy)
            gz_t = torch.as_tensor(
                gz[0] if ctx.unbatched else gz, dtype=ctx.z_dtype, device=ctx.z_device
            )
            gp_t = torch.as_tensor(
                gp[0] if ctx.unbatched else gp, dtype=ctx.wp_dtype, device=ctx.wp_device
            )
            return gz_t, gp_t, None

    return _DeadzoneFn


class DeadzoneProjectionPlan:
    """Differentiable L1-turnover deadzone box-simplex projection (NumPy, PyTorch, JAX)."""

    def __init__(
        self,
        *,
        budget: float = 1.0,
        lower: float | Sequence[float] = 0.0,
        upper: float | Sequence[float] = 1.0,
        tc_costs: float | Sequence[float] = 0.0,
        tc_penalty: float = 1.0,
    ) -> None:
        self.budget = _check_real_scalar(budget, "budget")
        self.tc_penalty = _check_real_scalar(tc_penalty, "tc_penalty")
        if self.tc_penalty < 0.0:
            raise ValidationError("tc_penalty must be finite and non-negative.")
        self.lower = lower
        self.upper = upper
        self.tc_costs = tc_costs

    def solve(self, target: np.ndarray, prev_weights: np.ndarray) -> DeadzoneProjectionResult:
        return solve_deadzone_projection(
            target,
            prev_weights,
            budget=self.budget,
            lower=self.lower,
            upper=self.upper,
            tc_costs=self.tc_costs,
            tc_penalty=self.tc_penalty,
        )

    def torch_apply(self, target, prev_weights):
        """Differentiable PyTorch custom autograd layer with exact O(N) Clarke VJP."""
        return _get_deadzone_fn().apply(target, prev_weights, self)

    def jax_apply(self, target, prev_weights):
        """Differentiable JAX custom_vjp wrapper supporting jit, grad, vmap, and 1D/2D inputs."""
        import jax
        import jax.numpy as jnp

        plan = self
        z_in = jnp.asarray(target)
        wp_in = jnp.asarray(prev_weights)
        if z_in.ndim not in (1, 2):
            raise ValidationError("target must be a 1D (N,) or 2D (B, N) array.")
        if z_in.shape != wp_in.shape:
            raise ValidationError(
                "target and prev_weights must have identical shape, "
                f"got {z_in.shape} vs {wp_in.shape}."
            )
        if not jnp.issubdtype(z_in.dtype, jnp.floating):
            z_in = z_in.astype(jnp.float32)
        if wp_in.dtype != z_in.dtype:
            wp_in = wp_in.astype(z_in.dtype)

        def _host_solve_weights(z_arr, wp_arr):
            z_np = np.asarray(z_arr, dtype=np.float64)
            wp_np = np.asarray(wp_arr, dtype=np.float64)
            orig_shape = z_np.shape
            n = orig_shape[-1]
            z_2d = z_np.reshape(-1, n)
            wp_2d = wp_np.reshape(-1, n)
            w_out = np.empty_like(z_2d, dtype=np.float64)
            for b in range(z_2d.shape[0]):
                w_out[b] = plan.solve(z_2d[b], wp_2d[b]).weights
            return w_out.reshape(orig_shape).astype(np.dtype(z_arr.dtype), copy=False)

        def _host_solve_full(z_arr, wp_arr):
            z_np = np.asarray(z_arr, dtype=np.float64)
            wp_np = np.asarray(wp_arr, dtype=np.float64)
            orig_shape = z_np.shape
            n = orig_shape[-1]
            z_2d = z_np.reshape(-1, n)
            wp_2d = wp_np.reshape(-1, n)
            w_out = np.empty_like(z_2d, dtype=np.float64)
            acts = np.empty(z_2d.shape, dtype=bool)
            dzs = np.empty(z_2d.shape, dtype=bool)
            u_bnds = np.empty(z_2d.shape, dtype=bool)
            l_bnds = np.empty(z_2d.shape, dtype=bool)
            for b in range(z_2d.shape[0]):
                res = plan.solve(z_2d[b], wp_2d[b])
                w_out[b] = res.weights
                acts[b] = res.active_mask
                dzs[b] = res.deadzone_mask
                u_bnds[b] = (
                    res.upper_boundary_mask
                    if res.upper_boundary_mask is not None
                    else np.zeros(n, dtype=bool)
                )
                l_bnds[b] = (
                    res.lower_boundary_mask
                    if res.lower_boundary_mask is not None
                    else np.zeros(n, dtype=bool)
                )
            return (
                w_out.reshape(orig_shape).astype(np.dtype(z_arr.dtype), copy=False),
                acts.reshape(orig_shape),
                dzs.reshape(orig_shape),
                u_bnds.reshape(orig_shape),
                l_bnds.reshape(orig_shape),
            )

        @jax.custom_vjp
        def _proj(z, wp):
            w_spec = jax.ShapeDtypeStruct(z.shape, z.dtype)
            return jax.pure_callback(
                _host_solve_weights,
                w_spec,
                z,
                wp,
                vmap_method="broadcast_all",
            )

        def _fwd(z, wp):
            w_spec = jax.ShapeDtypeStruct(z.shape, z.dtype)
            mask_spec = jax.ShapeDtypeStruct(z.shape, jnp.bool_)
            w, act, dz, u_bnd, l_bnd = jax.pure_callback(
                _host_solve_full,
                (w_spec, mask_spec, mask_spec, mask_spec, mask_spec),
                z,
                wp,
                vmap_method="broadcast_all",
            )
            return w, (act, dz, u_bnd, l_bnd)

        def _bwd(residuals, g):
            act, dz, u_bnd, l_bnd = residuals
            act_f = jnp.asarray(act, dtype=g.dtype)
            dz_f = jnp.asarray(dz, dtype=g.dtype)
            u_f = jnp.asarray(u_bnd, dtype=g.dtype)
            l_f = jnp.asarray(l_bnd, dtype=g.dtype)
            zero = jnp.asarray(0.0, dtype=g.dtype)
            one = jnp.asarray(1.0, dtype=g.dtype)
            half = jnp.asarray(0.5, dtype=g.dtype)
            n_act = jnp.sum(act_f, axis=-1, keepdims=True)
            n_dz = jnp.sum(dz_f, axis=-1, keepdims=True)
            n_u = jnp.sum(u_f, axis=-1, keepdims=True)
            n_l = jnp.sum(l_f, axis=-1, keepdims=True)
            has_act = n_act > half
            has_dz = n_dz > half
            has_bnd = (n_u > half) & (n_l > half)
            mean_g_act = jnp.where(
                has_act,
                jnp.sum(act_f * g, axis=-1, keepdims=True) / jnp.maximum(n_act, one),
                zero,
            )
            mean_g_dz = jnp.where(
                has_dz,
                jnp.sum(dz_f * g, axis=-1, keepdims=True) / jnp.maximum(n_dz, one),
                zero,
            )
            g_upper_mean = jnp.where(
                n_u > half,
                jnp.sum(u_f * g, axis=-1, keepdims=True) / jnp.maximum(n_u, one),
                mean_g_dz,
            )
            g_lower_mean = jnp.where(
                n_l > half,
                jnp.sum(l_f * g, axis=-1, keepdims=True) / jnp.maximum(n_l, one),
                mean_g_dz,
            )
            c_dz = jnp.where(
                has_bnd,
                jnp.clip(
                    mean_g_dz,
                    jnp.minimum(g_upper_mean, g_lower_mean),
                    jnp.maximum(g_upper_mean, g_lower_mean),
                ),
                mean_g_dz,
            )
            gz = jnp.where(has_act, act_f * (g - mean_g_act), jnp.zeros_like(g))
            gp = jnp.where(
                has_act,
                dz_f * (g - mean_g_act),
                jnp.where(has_dz, dz_f * (g - c_dz), jnp.zeros_like(g)),
            )
            return gz, gp

        _proj.defvjp(_fwd, _bwd)
        return _proj(z_in, wp_in)


class BoundedSpectrumPolicy:
    """Compact spectral-norm-bounded policy head preventing DFL prediction inflation.

    Supported manifolds:
    - ``"born"``: Born-rule probabilities |<b|U(x; theta)|0>|^2 in Delta^{2^n - 1}.
    - ``"iqp"``: Instantaneous Quantum Polynomial circuit H^n exp(i sum theta_S Z_S) H^n
      expectation values in [-1, 1]^N.
    - ``"unitary_cayley"``: Classical Cayley orthogonal/unitary manifold
      U(A) = (I - A)(I + A)^{-1} with skew-symmetric A = -A^T, guaranteeing ||U||_2 = 1.
    """

    def __init__(
        self,
        num_assets: int,
        *,
        kind: Literal["born", "iqp", "unitary_cayley"] = "iqp",
        num_qubits: int | None = None,
    ) -> None:
        self.num_assets = _check_int(num_assets, "num_assets", min_value=1)
        if kind not in {"born", "iqp", "unitary_cayley"}:
            raise ValidationError("kind must be 'born', 'iqp', or 'unitary_cayley'.")
        self.kind = kind
        if num_qubits is None:
            if kind == "born":
                self.num_qubits = max(1, int(np.ceil(np.log2(self.num_assets))))
            else:
                self.num_qubits = self.num_assets
        else:
            self.num_qubits = _check_int(num_qubits, "num_qubits", min_value=1)
        if kind == "born" and (1 << self.num_qubits) < self.num_assets:
            raise ValidationError("Born policy requires 2**num_qubits >= num_assets.")

    def num_parameters(self) -> int:
        if self.kind == "born":
            return 2 * self.num_qubits
        if self.kind == "iqp":
            return self.num_qubits + max(0, self.num_qubits - 1)
        # Skew-symmetric upper triangle of (N, N)
        return (self.num_assets * (self.num_assets - 1)) // 2

    def evaluate(self, features: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Map market features + compact manifold parameters to a bounded target score vector."""
        x = _check_real_array(features, "features").reshape(-1)
        p = _check_real_array(params, "params").reshape(-1)
        if p.shape[0] != self.num_parameters():
            raise ValidationError(f"Expected {self.num_parameters()} params, got {p.shape[0]}.")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(p)):
            raise ValidationError("features and params must contain only finite values.")

        if self.kind == "unitary_cayley":
            n = self.num_assets
            A = np.zeros((n, n), dtype=np.float64)
            idx = 0
            for i in range(n):
                for j in range(i + 1, n):
                    A[i, j] = p[idx]
                    A[j, i] = -p[idx]
                    idx += 1
            eye = np.eye(n, dtype=np.float64)
            U = np.linalg.solve(eye + A, eye - A)
            x_pad = np.zeros(n, dtype=np.float64)
            m = min(n, x.shape[0])
            x_pad[:m] = x[:m]
            norm = float(np.linalg.norm(x_pad))
            if norm > 1e-12:
                x_pad = x_pad / norm
            return U @ x_pad

        n_q = self.num_qubits
        c = Circuit(n_q)
        if self.kind == "born":
            for q in range(n_q):
                ang = float(p[q]) + (float(x[q % x.shape[0]]) if x.size else 0.0)
                c = c.ry(ang, q)
            for q in range(n_q - 1):
                c = c.cx(q, q + 1)
            for q in range(n_q):
                c = c.ry(float(p[n_q + q]), q)
            sv = np.asarray(statevector(c), dtype=np.complex128)
            probs = np.abs(sv) ** 2
            out = probs[: self.num_assets]
            s = float(np.sum(out))
            return out / s if s > 1e-15 else np.full(self.num_assets, 1.0 / self.num_assets)

        # IQP circuit: H^n -> diag(Z, ZZ) -> H^n
        for q in range(n_q):
            c = c.h(q)
        for q in range(n_q):
            ang = float(p[q]) + (float(x[q % x.shape[0]]) if x.size else 0.0)
            c = c.rz(ang, q)
        for q in range(n_q - 1):
            c = c.rzz(float(p[n_q + q]), q, q + 1)
        for q in range(n_q):
            c = c.h(q)
        obs = tuple(
            PauliString("".join("Z" if i == q else "I" for i in range(n_q)))
            for q in range(min(self.num_assets, n_q))
        )
        exps = np.asarray(expectations(c, obs), dtype=np.float64)
        if exps.shape[0] < self.num_assets:
            exps = np.pad(exps, (0, self.num_assets - exps.shape[0]))
        return exps


@dataclass(frozen=True)
class WDROResult:
    """Output of Type-1 Wasserstein CVaR-DRO evaluation and rebalancing."""

    weights: np.ndarray
    wasserstein_cvar: float
    empirical_cvar: float
    transport_penalty: float
    turnover: float
    active_count: int
    deadzone_count: int


class DecisionFocusedWDROPlan:
    """Decision-Focused Type-1 Wasserstein CVaR-DRO with Differentiable Deadzone Rebalancing.

    Evaluates exact Mohajerin Esfahani & Kuhn (2018) W1-CVaR dual:
        sup_{W_{1,M}(Q, P_T) <= rho} CVaR_alpha^Q(-w^T r)
            = CVaR_alpha^{P_T}(-w^T r) + (rho / (1 - alpha)) * ||w||_{M^{-1}}
    coupled with an L1-turnover deadzone box-simplex projection layer.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.95,
        radius: float = 0.01,
        projection: DeadzoneProjectionPlan | None = None,
        metric_diag: np.ndarray | None = None,
        metric_factors: np.ndarray | None = None,
    ) -> None:
        alpha_val = _check_real_scalar(alpha, "alpha")
        if not (0.0 < alpha_val < 1.0):
            raise ValidationError("alpha must be finite and lie strictly in (0, 1).")
        radius_val = _check_real_scalar(radius, "radius")
        if radius_val < 0.0:
            raise ValidationError("Wasserstein radius must be finite and non-negative.")
        self.alpha = alpha_val
        self.radius = radius_val
        self.projection = projection or DeadzoneProjectionPlan()
        if metric_diag is not None:
            md = _check_real_array(metric_diag, "metric_diag")
            if md.ndim != 1 or md.size == 0 or not np.all(np.isfinite(md)) or np.any(md <= 0.0):
                raise ValidationError(
                    "metric_diag must be a non-empty finite 1D array with positive entries."
                )
            self.metric_diag = md
        else:
            self.metric_diag = None
        if metric_factors is not None:
            mf = _check_real_array(metric_factors, "metric_factors")
            if mf.ndim != 2 or not np.all(np.isfinite(mf)):
                raise ValidationError("metric_factors must be a finite 2D array.")
            self.metric_factors = mf
        else:
            self.metric_factors = None

    def _dual_norm(self, weights: np.ndarray) -> float:
        """Compute ||w||_{M^{-1}} = sqrt(w^T M^{-1} w) via Woodbury identity for M = D + F^T F."""
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if self.metric_diag is None and (
            self.metric_factors is None or self.metric_factors.size == 0
        ):
            return float(np.linalg.norm(w))
        if self.metric_diag is not None and self.metric_diag.shape != w.shape:
            raise ValidationError(
                f"metric_diag shape {self.metric_diag.shape} must match weights shape {w.shape}."
            )
        if self.metric_factors is not None and self.metric_factors.shape[1] != w.shape[0]:
            raise ValidationError(
                f"metric_factors columns ({self.metric_factors.shape[1]}) must match "
                f"weights length ({w.shape[0]})."
            )
        d_inv = np.ones_like(w) if self.metric_diag is None else 1.0 / self.metric_diag
        d_inv_w = d_inv * w
        if self.metric_factors is None or self.metric_factors.size == 0:
            return float(np.sqrt(max(float(np.dot(w, d_inv_w)), 0.0)))
        F = self.metric_factors  # (k, n)
        k = F.shape[0]
        # M^{-1} w = D^{-1} w - D^{-1} F^T (I_k + F D^{-1} F^T)^{-1} F D^{-1} w
        fd_inv = F * d_inv[None, :]
        cap = np.eye(k, dtype=np.float64) + fd_inv @ F.T
        rhs = F @ d_inv_w
        corr = np.linalg.solve(cap, rhs)
        m_inv_w = d_inv_w - d_inv * (F.T @ corr)
        return float(np.sqrt(max(float(np.dot(w, m_inv_w)), 0.0)))

    def evaluate(
        self,
        raw_target: np.ndarray,
        prev_weights: np.ndarray,
        scenario_returns: np.ndarray,
    ) -> WDROResult:
        """Project target through deadzone layer and compute exact W1-CVaR-DRO risk."""
        proj = self.projection.solve(raw_target, prev_weights)
        w = proj.weights
        R = _check_real_array(scenario_returns, "scenario_returns")
        if R.ndim != 2 or R.shape[0] < 1 or R.shape[1] != w.shape[0]:
            raise ValidationError("scenario_returns must have shape (T >= 1, N) matching weights.")
        if not np.all(np.isfinite(R)):
            raise ValidationError("scenario_returns must contain only finite values.")
        losses = -(R @ w)
        t_len = losses.shape[0]
        sorted_losses = np.sort(losses)
        # Exact Rockafellar-Uryasev CVaR_alpha with fractional boundary atom weight
        tail_mass = (1.0 - self.alpha) * t_len
        n_full = int(np.floor(tail_mass))
        frac = tail_mass - n_full
        if n_full == 0:
            emp_cvar = float(sorted_losses[-1])
        elif frac <= 1e-15 or n_full >= t_len:
            emp_cvar = float(np.mean(sorted_losses[-n_full:]))
        else:
            tail_sum = float(np.sum(sorted_losses[-n_full:])) + frac * float(
                sorted_losses[-n_full - 1]
            )
            emp_cvar = float(tail_sum / tail_mass)
        dual_n = self._dual_norm(w)
        transport_pen = (self.radius / (1.0 - self.alpha)) * dual_n
        turnover = float(np.sum(np.abs(w - np.asarray(prev_weights, dtype=np.float64).reshape(-1))))
        return WDROResult(
            weights=w,
            wasserstein_cvar=float(emp_cvar + transport_pen),
            empirical_cvar=emp_cvar,
            transport_penalty=float(transport_pen),
            turnover=turnover,
            active_count=int(np.sum(proj.active_mask)),
            deadzone_count=int(np.sum(proj.deadzone_mask)),
        )


__all__ = [
    "BoundedSpectrumPolicy",
    "DeadzoneProjectionPlan",
    "DeadzoneProjectionResult",
    "DecisionFocusedWDROPlan",
    "WDROResult",
    "deadzone_projection_vjp",
    "solve_deadzone_projection",
]
