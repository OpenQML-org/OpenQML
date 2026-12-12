"""Geometric and spectral optimizers and tensor-network compression utilities for PyTorch.

Provides native PyTorch optimizers and differentiable MPO rank-compression tools designed
for modern foundation-model architectures (Transformers, SSMs, and tensor-network layers):

- ``QuantumMuonOptimizer``: Hybrid spectral-geometric optimizer applying quintic
  Newton-Schulz or Polar Express minimax polynomial orthogonalization with Nesterov
  momentum and decoupled weight decay to 2D+ weight matrices (including 4D MPO cores
  reshaped to ``(r_l * out_k, in_k * r_r)``), while automatically routing 1D parameters
  (biases, RMSNorm weights, scalar/angle vectors) through decoupled AdamW.
- ``RiemannianStiefelAdamW``: Riemannian optimizer on the Stiefel manifold ``St(n, p)``
  using canonical skew-symmetric tangent projection and exact Cayley retraction (with
  Sherman-Morrison-Woodbury reduction for rectangular Stiefel matrices) to preserve
  ``W^T W = I`` at every step, paired with decoupled AdamW for Euclidean parameters.
- ``mpo_spectral_entropy_loss``: Differentiable normalized von Neumann bond entanglement
  entropy regularizer across MPO cores to encourage low-rank structure during training.
- ``prune_mpo_ranks``: Exact TT-rounding (right-to-left QR followed by left-to-right SVD)
  adaptive bond-dimension truncation for trained ``MPOLinear`` modules in-place.

All PyTorch imports are strictly lazy so importing this module never eagerly loads ``torch``.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from ..errors import MissingDependencyError, ValidationError

__all__ = [
    "QuantumMuonOptimizer",
    "RiemannianStiefelAdamW",
    "mpo_spectral_entropy_loss",
    "prune_mpo_ranks",
]

_NEWTON_SCHULZ_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
_POLAR_EXPRESS_CUSHION: float = 0.02407327424182761
_POLAR_EXPRESS_DEFAULT_LMIN: dict[int, float] = {
    1: 0.3,
    2: 0.12,
    3: 0.03,
    4: 0.008,
}


def _import_torch() -> tuple[Any, Any]:
    try:
        import torch
        import torch.nn as nn

        return torch, nn
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required for OpenQML geometric optimizers and MPO compression tools. "
            'Install with: python -m pip install "openqml[torch]".'
        ) from exc


def _validate_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < minimum
    ):
        raise ValidationError(f"{name} must be an integer >= {minimum}; got {value!r}.")
    return int(value)


def _validate_finite_float(value: Any, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_, complex, np.complexfloating))
        or not isinstance(value, (int, float, np.number))
        or not math.isfinite(float(value))
    ):
        raise ValidationError(f"{name} must be a finite real number; got {value!r}.")
    return float(value)


def _validate_betas(betas: Any, name: str = "betas") -> tuple[float, float]:
    if not isinstance(betas, (tuple, list)) or len(betas) != 2:
        raise ValidationError(f"{name} must be a 2-tuple of floats in [0, 1); got {betas!r}.")
    b1 = _validate_finite_float(betas[0], f"{name}[0]")
    b2 = _validate_finite_float(betas[1], f"{name}[1]")
    if not (0.0 <= b1 < 1.0) or not (0.0 <= b2 < 1.0):
        raise ValidationError(f"{name} values must lie in [0, 1); got ({b1}, {b2}).")
    return (b1, b2)


def _optimal_quintic_remez(
    lower: float,
    upper: float,
    *,
    max_iter: int = 30,
) -> tuple[float, float, float]:
    """Solve the Remez equioscillation problem for an odd degree-5 sign approximant on [lower, upper]."""
    if 1.0 - 5e-6 <= lower / upper:
        inv_u = 1.0 / upper
        inv_u3 = inv_u * inv_u * inv_u
        inv_u5 = inv_u3 * inv_u * inv_u
        return (15.0 / 8.0) * inv_u, (-10.0 / 8.0) * inv_u3, (3.0 / 8.0) * inv_u5

    q = (3.0 * lower + upper) * 0.25
    r = (lower + 3.0 * upper) * 0.25
    rhs = np.ones(4, dtype=np.float64)
    a = b = c = 0.0
    for _ in range(max_iter):
        l2 = lower * lower
        q2 = q * q
        r2 = r * r
        u2 = upper * upper
        lhs = np.array(
            [
                [lower, lower * l2, lower * l2 * l2, 1.0],
                [q, q * q2, q * q2 * q2, -1.0],
                [r, r * r2, r * r2 * r2, 1.0],
                [upper, upper * u2, upper * u2 * u2, -1.0],
            ],
            dtype=np.float64,
        )
        sol = np.linalg.solve(lhs, rhs)
        a, b, c = float(sol[0]), float(sol[1]), float(sol[2])
        disc = max(0.0, 9.0 * b * b - 20.0 * a * c)
        sqrt_disc = math.sqrt(disc)
        q_new = math.sqrt(max(0.0, (-3.0 * b - sqrt_disc) / (10.0 * c)))
        r_new = math.sqrt(max(0.0, (-3.0 * b + sqrt_disc) / (10.0 * c)))
        if abs(q_new - q) < 1e-14 and abs(r_new - r) < 1e-14:
            break
        q, r = q_new, r_new
    return a, b, c


@functools.lru_cache(maxsize=64)
def _polar_express_coefficients(
    ns_steps: int = 5,
    lower_bound: float | None = None,
    safety_factor: float = 1.01,
) -> tuple[tuple[float, float, float], ...]:
    """Compute per-iteration minimax degree-5 Polar Express polynomial coefficients.

    Uses the greedy Remez composition on ``[l_t, u_t]`` with cushioning and optional
    input safety scaling ``1 / safety_factor`` for finite-precision stability in bf16/fp32.
    """
    steps = _validate_positive_int(ns_steps, "ns_steps", minimum=1)
    sf = _validate_finite_float(safety_factor, "safety_factor")
    if sf < 1.0:
        raise ValidationError(f"safety_factor must be >= 1.0; got {sf}.")

    if lower_bound is None:
        l_cur = _POLAR_EXPRESS_DEFAULT_LMIN.get(steps, 1e-3)
    else:
        l_cur = _validate_finite_float(lower_bound, "lower_bound")
        if not (0.0 < l_cur < 1.0):
            raise ValidationError(f"lower_bound must lie in (0, 1); got {l_cur}.")

    u_cur = 1.0
    inv_sf = 1.0 / sf
    inv_sf3 = inv_sf * inv_sf * inv_sf
    inv_sf5 = inv_sf3 * inv_sf * inv_sf

    coeffs: list[tuple[float, float, float]] = []
    for _ in range(steps):
        a, b, c = _optimal_quintic_remez(max(l_cur, _POLAR_EXPRESS_CUSHION * u_cur), u_cur)
        pl = l_cur * (a + l_cur * l_cur * (b + c * l_cur * l_cur))
        pu = u_cur * (a + u_cur * u_cur * (b + c * u_cur * u_cur))
        rescalar = 2.0 / (pl + pu)
        a *= rescalar
        b *= rescalar
        c *= rescalar

        l_next = l_cur * (a + l_cur * l_cur * (b + c * l_cur * l_cur))
        u_next = 2.0 - l_next

        if sf != 1.0:
            coeffs.append((a * inv_sf, b * inv_sf3, c * inv_sf5))
        else:
            coeffs.append((a, b, c))

        l_cur, u_cur = l_next, u_next
    return tuple(coeffs)


def _polynomial_orthogonalize(
    grad_2d: Any,
    coeffs: tuple[tuple[float, float, float], ...],
    *,
    eps: float = 1e-7,
    torch_mod: Any | None = None,
) -> Any:
    """Apply a sequence of odd quintic matrix-sign iterations with pre-allocated BLAS buffers.

    Always forms the Gram matrix along ``min(rows, cols)`` and fuses ``b * A + c * (A @ A)``
    and ``a * X + B @ X`` through ``torch.addmm`` with zero device-to-host synchronization.
    """
    torch = torch_mod if torch_mod is not None else _import_torch()[0]
    work_dtype = torch.float64 if grad_2d.dtype == torch.float64 else torch.float32
    x_in = grad_2d if grad_2d.dtype == work_dtype else grad_2d.to(dtype=work_dtype)

    transposed = x_in.shape[0] > x_in.shape[1]
    if transposed:
        x_in = x_in.T

    # Smooth zero-sync normalization: exact zeros map to exact zeros without .item() stalls
    norm = x_in.norm()
    x = torch.div(x_in, norm.add(eps))

    m, n = int(x.shape[0]), int(x.shape[1])
    gram = torch.empty((m, m), device=x.device, dtype=work_dtype)
    poly = torch.empty((m, m), device=x.device, dtype=work_dtype)
    x_next = torch.empty((m, n), device=x.device, dtype=work_dtype)

    for a, b, c in coeffs:
        torch.mm(x, x.T, out=gram)
        torch.addmm(gram, gram, gram, beta=b, alpha=c, out=poly)
        torch.addmm(x, poly, x, beta=a, alpha=1.0, out=x_next)
        x, x_next = x_next, x

    if transposed:
        return x.T
    return x


def _newton_schulz_orthogonalize(
    grad_2d: Any,
    *,
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> Any:
    """Compute the approximate polar factor ``U V^T`` of a 2D matrix via quintic Newton-Schulz.

    Runs in ``float32`` (or ``float64`` for double-precision inputs) for AMP stability.
    """
    coeffs = (_NEWTON_SCHULZ_COEFFS,) * int(ns_steps)
    return _polynomial_orthogonalize(grad_2d, coeffs, eps=eps)


def _polar_express_orthogonalize(
    grad_2d: Any,
    *,
    ns_steps: int = 5,
    eps: float = 1e-7,
    lower_bound: float | None = None,
    safety_factor: float = 1.01,
) -> Any:
    """Compute the approximate polar factor ``U V^T`` via Polar Express minimax polynomials.

    Uses per-iteration Remez-optimal quintic coefficients with stability safety scaling,
    achieving tighter singular-value contraction to 1 than fixed-coefficient Newton-Schulz
    for the same matmul budget.
    """
    coeffs = _polar_express_coefficients(
        ns_steps=int(ns_steps),
        lower_bound=lower_bound,
        safety_factor=safety_factor,
    )
    return _polynomial_orthogonalize(grad_2d, coeffs, eps=eps)


def _matricize_for_muon(tensor: Any) -> Any:
    """Reshape a 2D+ parameter or gradient tensor into a 2D matrix for polar orthogonalization.

    4D MPO cores of shape ``(r_l, out_k, in_k, r_r)`` are matricized to
    ``(r_l * out_k, in_k * r_r)``; other 3D+ tensors are flattened to ``(dim_0, -1)``.
    """
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim == 4:
        r_l, out_k, in_k, r_r = tensor.shape
        return tensor.reshape(r_l * out_k, in_k * r_r)
    return tensor.reshape(tensor.shape[0], -1)


def _adamw_step(
    param: Any,
    grad: Any,
    state: dict[str, Any],
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    torch_mod: Any | None = None,
) -> None:
    """Execute a single decoupled AdamW update with float32 state for low-precision params."""
    torch = torch_mod if torch_mod is not None else _import_torch()[0]
    work_dtype = torch.float64 if param.dtype == torch.float64 else torch.float32
    same_dtype = param.dtype == work_dtype
    g = grad if grad.dtype == work_dtype else grad.to(dtype=work_dtype)
    p_work = param.detach() if same_dtype else param.detach().to(dtype=work_dtype)

    if "step" not in state:
        state["step"] = 0
        state["exp_avg"] = torch.zeros_like(p_work)
        state["exp_avg_sq"] = torch.zeros_like(p_work)

    state["step"] += 1
    step = state["step"]
    exp_avg = state["exp_avg"]
    exp_avg_sq = state["exp_avg_sq"]
    beta1, beta2 = betas

    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

    if weight_decay != 0.0:
        p_work.mul_(1.0 - lr * weight_decay)

    bc1 = 1.0 - beta1**step
    bc2 = 1.0 - beta2**step
    denom = exp_avg_sq.sqrt().div_(math.sqrt(bc2)).add_(eps)
    p_work.addcdiv_(exp_avg, denom, value=-lr / bc1)

    if not same_dtype:
        param.copy_(p_work.to(dtype=param.dtype))


def _adamw_step_batch(
    items: list[tuple[Any, Any, dict[str, Any]]],
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    torch_mod: Any,
) -> None:
    """Execute decoupled AdamW across a list of (param, grad, state) items using foreach ops."""
    if not items:
        return
    if len(items) == 1:
        p, g, st = items[0]
        _adamw_step(
            p,
            g,
            st,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            torch_mod=torch_mod,
        )
        return

    beta1, beta2 = betas
    # Group same-precision (fp32/fp64) params by (device, dtype, step) for vectorized _foreach_*
    buckets: dict[tuple[Any, Any, int], tuple[list[Any], list[Any], list[Any], list[Any]]] = {}
    fallback: list[tuple[Any, Any, dict[str, Any]]] = []

    for p, g, st in items:
        work_dtype = torch_mod.float64 if p.dtype == torch_mod.float64 else torch_mod.float32
        if p.dtype != work_dtype or g.dtype != work_dtype:
            fallback.append((p, g, st))
            continue

        if "step" not in st:
            st["step"] = 0
            st["exp_avg"] = torch_mod.zeros_like(p)
            st["exp_avg_sq"] = torch_mod.zeros_like(p)
        st["step"] += 1
        step = st["step"]

        key = (p.device, work_dtype, step)
        bucket = buckets.get(key)
        if bucket is None:
            bucket = ([], [], [], [])
            buckets[key] = bucket
        bucket[0].append(p)
        bucket[1].append(g)
        bucket[2].append(st["exp_avg"])
        bucket[3].append(st["exp_avg_sq"])

    for (_, _, step), (params, grads, exp_avgs, exp_avg_sqs) in buckets.items():
        if len(params) == 1:
            p0, g0, ea0, eas0 = params[0], grads[0], exp_avgs[0], exp_avg_sqs[0]
            ea0.mul_(beta1).add_(g0, alpha=1.0 - beta1)
            eas0.mul_(beta2).addcmul_(g0, g0, value=1.0 - beta2)
            if weight_decay != 0.0:
                p0.mul_(1.0 - lr * weight_decay)
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            denom = eas0.sqrt().div_(math.sqrt(bc2)).add_(eps)
            p0.addcdiv_(ea0, denom, value=-lr / bc1)
            continue

        torch_mod._foreach_mul_(exp_avgs, beta1)
        torch_mod._foreach_add_(exp_avgs, grads, alpha=1.0 - beta1)
        torch_mod._foreach_mul_(exp_avg_sqs, beta2)
        torch_mod._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1.0 - beta2)

        if weight_decay != 0.0:
            torch_mod._foreach_mul_(params, 1.0 - lr * weight_decay)

        bc1 = 1.0 - beta1**step
        bc2 = 1.0 - beta2**step
        denoms = torch_mod._foreach_sqrt(exp_avg_sqs)
        torch_mod._foreach_div_(denoms, math.sqrt(bc2))
        torch_mod._foreach_add_(denoms, eps)
        torch_mod._foreach_addcdiv_(params, exp_avgs, denoms, value=-lr / bc1)

    for p, g, st in fallback:
        _adamw_step(
            p,
            g,
            st,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            torch_mod=torch_mod,
        )


def _build_quantum_muon_optimizer_cls() -> type:
    torch, _ = _import_torch()

    class QuantumMuonOptimizer(torch.optim.Optimizer):
        """Hybrid Muon + AdamW optimizer for matrix, tensor-network, and vector parameters.

        Routes 2D+ parameters (including 4D MPO cores reshaped to ``(r_l * out_k, in_k * r_r)``)
        through quintic Newton-Schulz or Polar Express minimax polynomial orthogonalization
        with Nesterov momentum and decoupled weight decay, while automatically routing
        1D/scalar parameters (biases, normalization weights, scalar gates) through decoupled AdamW.
        """

        def __init__(
            self,
            params: Any,
            lr: float = 0.02,
            momentum: float = 0.95,
            nesterov: bool = True,
            ns_steps: int = 5,
            weight_decay: float = 0.01,
            adamw_lr: float = 3e-4,
            adamw_betas: tuple[float, float] = (0.9, 0.95),
            eps: float = 1e-8,
            orthogonalize: str = "newton_schulz",
            polar_lower_bound: float | None = None,
            polar_safety_factor: float = 1.01,
        ) -> None:
            lr_f = _validate_finite_float(lr, "lr")
            if lr_f < 0.0:
                raise ValidationError(f"lr must be >= 0; got {lr_f}.")
            mom_f = _validate_finite_float(momentum, "momentum")
            if not (0.0 <= mom_f < 1.0):
                raise ValidationError(f"momentum must be in [0, 1); got {mom_f}.")
            if not isinstance(nesterov, bool):
                raise ValidationError(f"nesterov must be a bool; got {nesterov!r}.")
            steps_i = _validate_positive_int(ns_steps, "ns_steps", minimum=1)
            wd_f = _validate_finite_float(weight_decay, "weight_decay")
            if wd_f < 0.0:
                raise ValidationError(f"weight_decay must be >= 0; got {wd_f}.")
            adamw_lr_f = _validate_finite_float(adamw_lr, "adamw_lr")
            if adamw_lr_f < 0.0:
                raise ValidationError(f"adamw_lr must be >= 0; got {adamw_lr_f}.")
            betas_t = _validate_betas(adamw_betas, "adamw_betas")
            eps_f = _validate_finite_float(eps, "eps")
            if eps_f <= 0.0:
                raise ValidationError(f"eps must be strictly positive; got {eps_f}.")
            if orthogonalize not in ("newton_schulz", "polar_express"):
                raise ValidationError(
                    "orthogonalize must be 'newton_schulz' or 'polar_express'; "
                    f"got {orthogonalize!r}."
                )
            plb_f: float | None = None
            if polar_lower_bound is not None:
                plb_f = _validate_finite_float(polar_lower_bound, "polar_lower_bound")
                if not (0.0 < plb_f < 1.0):
                    raise ValidationError(
                        f"polar_lower_bound must lie in (0, 1); got {plb_f}."
                    )
            psf_f = _validate_finite_float(polar_safety_factor, "polar_safety_factor")
            if psf_f < 1.0:
                raise ValidationError(
                    f"polar_safety_factor must be >= 1.0; got {psf_f}."
                )

            defaults = {
                "lr": lr_f,
                "momentum": mom_f,
                "nesterov": nesterov,
                "ns_steps": steps_i,
                "weight_decay": wd_f,
                "adamw_lr": adamw_lr_f,
                "adamw_betas": betas_t,
                "eps": eps_f,
                "orthogonalize": orthogonalize,
                "polar_lower_bound": plb_f,
                "polar_safety_factor": psf_f,
            }
            super().__init__(params, defaults)

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            for group in self.param_groups:
                lr = float(group["lr"])
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                weight_decay = float(group["weight_decay"])
                adamw_lr = float(group["adamw_lr"])
                adamw_betas = tuple(group["adamw_betas"])
                eps = float(group["eps"])
                ortho_mode = group.get("orthogonalize", "newton_schulz")
                if ortho_mode == "polar_express":
                    coeffs = _polar_express_coefficients(
                        ns_steps=ns_steps,
                        lower_bound=group.get("polar_lower_bound", None),
                        safety_factor=float(group.get("polar_safety_factor", 1.01)),
                    )
                else:
                    coeffs = (_NEWTON_SCHULZ_COEFFS,) * ns_steps

                ortho_eps = max(eps, 1e-7)
                adamw_items: list[tuple[Any, Any, dict[str, Any]]] = []

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    if grad.is_sparse:
                        raise ValidationError(
                            "QuantumMuonOptimizer does not support sparse gradients."
                        )

                    state = self.state[p]
                    if p.ndim >= 2:
                        work_dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
                        same_dtype = p.dtype == work_dtype
                        g_det = grad.detach()
                        g_work = g_det if g_det.dtype == work_dtype else g_det.to(dtype=work_dtype)
                        buf = state.get("momentum_buffer")
                        if buf is None:
                            buf = g_work.clone()
                            state["momentum_buffer"] = buf
                        else:
                            buf.mul_(momentum).add_(g_work)

                        update = g_work.add(buf, alpha=momentum) if nesterov else buf
                        mat = _matricize_for_muon(update)
                        rows, cols = int(mat.shape[0]), int(mat.shape[1])
                        ortho = _polynomial_orthogonalize(
                            mat,
                            coeffs,
                            eps=ortho_eps,
                            torch_mod=torch,
                        )
                        scale = math.sqrt(max(1.0, float(rows) / float(cols)))

                        p_work = p.detach() if same_dtype else p.detach().to(dtype=work_dtype)
                        if weight_decay != 0.0:
                            p_work.mul_(1.0 - lr * weight_decay)
                        p_work.add_(ortho.reshape_as(p_work), alpha=-lr * scale)

                        if not same_dtype:
                            p.copy_(p_work.to(dtype=p.dtype))
                    else:
                        adamw_items.append((p, grad.detach(), state))

                if adamw_items:
                    _adamw_step_batch(
                        adamw_items,
                        lr=adamw_lr,
                        betas=adamw_betas,
                        eps=eps,
                        weight_decay=weight_decay,
                        torch_mod=torch,
                    )

            return loss

    QuantumMuonOptimizer.__name__ = "QuantumMuonOptimizer"
    QuantumMuonOptimizer.__qualname__ = "QuantumMuonOptimizer"
    return QuantumMuonOptimizer


def _stiefel_cayley_adam_step(
    param: Any,
    grad: Any,
    state: dict[str, Any],
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    torch_mod: Any | None = None,
) -> None:
    """Riemannian Adam step on ``St(n, p)`` via canonical projection and exact Cayley retraction.

    Maintains ``W^T W = I_p`` (for ``n >= p``, or ``W W^T = I_n`` for ``n < p`` via transpose)
    to floating-point precision at every step. Uses the block-structured Sherman-Morrison-Woodbury
    identity when ``2 * p < n`` to reduce the exact Cayley solve from ``O(n^3)`` to
    ``O(n p^2 + p^3)``, with zero device-to-host synchronization.
    """
    torch = torch_mod if torch_mod is not None else _import_torch()[0]
    work_dtype = torch.float64 if param.dtype == torch.float64 else torch.float32
    same_dtype = param.dtype == work_dtype
    w = param.detach() if same_dtype else param.detach().to(dtype=work_dtype)
    g_det = grad.detach()
    g = g_det if g_det.dtype == work_dtype else g_det.to(dtype=work_dtype)

    transposed = w.shape[0] < w.shape[1]
    if transposed:
        w = w.T.contiguous()
        g = g.T.contiguous()

    n, p = int(w.shape[0]), int(w.shape[1])

    # Canonical Riemannian gradient: grad_R = G - 0.5 W (W^T G + G^T W)
    wt_g = w.T @ g
    grad_r = torch.addmm(g, w, wt_g + wt_g.T, beta=1.0, alpha=-0.5)

    if "step" not in state:
        state["step"] = 0
        state["exp_avg"] = torch.zeros_like(w)
        state["exp_avg_sq"] = torch.zeros((), device=w.device, dtype=work_dtype)

    state["step"] += 1
    step = state["step"]
    exp_avg = state["exp_avg"]
    exp_avg_sq = state["exp_avg_sq"]
    beta1, beta2 = betas

    exp_avg.mul_(beta1).add_(grad_r, alpha=1.0 - beta1)
    grad_sq_mean = grad_r.square().mean()
    exp_avg_sq.mul_(beta2).add_(grad_sq_mean, alpha=1.0 - beta2)

    bc1 = 1.0 - beta1**step
    bc2 = 1.0 - beta2**step
    m_hat = exp_avg.div(bc1)
    # Keep step_size as a 0-D tensor to avoid host-device synchronization stalls
    step_size = lr / exp_avg_sq.div(bc2).sqrt().add_(eps)
    half_eta = 0.5 * step_size

    # Canonical tangent component P = m_hat - 0.5 W (W^T m_hat) with A = P W^T - W P^T
    p_m = torch.addmm(m_hat, w, w.T @ m_hat, beta=1.0, alpha=-0.5)

    if 2 * p < n:
        # Block-structured Sherman-Morrison-Woodbury Cayley retraction on a 2p x 2p system:
        # A = U V^T with U = [P, W], V = [W, -P]
        # (I + tau U V^T)^{-1} (I - tau U V^T) W = W - 2 tau U (I_{2p} + tau V^T U)^{-1} (V^T W)
        wt_p = w.T @ p_m
        wt_w = w.T @ w
        pt_p = p_m.T @ p_m

        vt_u = torch.empty((2 * p, 2 * p), device=w.device, dtype=work_dtype)
        vt_u[:p, :p].copy_(wt_p)
        vt_u[:p, p:].copy_(wt_w)
        vt_u[p:, :p].copy_(pt_p).neg_()
        vt_u[p:, p:].copy_(wt_p.T).neg_()
        vt_u.mul_(half_eta)
        vt_u.diagonal().add_(1.0)

        vt_w = torch.empty((2 * p, p), device=w.device, dtype=work_dtype)
        vt_w[:p].copy_(wt_w)
        vt_w[p:].copy_(wt_p.T).neg_()

        solved = torch.linalg.solve(vt_u, vt_w)
        upd = p_m @ solved[:p]
        upd.addmm_(w, solved[p:])
        w_next = w - upd * step_size
    else:
        # Direct n x n Cayley solve with in-place diagonal shift (no eye(n) allocation)
        skew = p_m @ w.T
        skew.addmm_(w, p_m.T, alpha=-1.0)
        skew = 0.5 * (skew - skew.T)
        skew.mul_(half_eta)
        rhs = w - skew @ w
        skew.diagonal().add_(1.0)
        w_next = torch.linalg.solve(skew, rhs)

    # Transport first moment onto the tangent space at W_{t+1} in-place
    wt_m = w_next.T @ exp_avg
    exp_avg.addmm_(w_next, wt_m + wt_m.T, beta=1.0, alpha=-0.5)

    if transposed:
        w_next = w_next.T

    if same_dtype:
        param.copy_(w_next)
    else:
        param.copy_(w_next.to(dtype=param.dtype))


def _build_riemannian_stiefel_adamw_cls() -> type:
    torch, _ = _import_torch()

    class RiemannianStiefelAdamW(torch.optim.Optimizer):
        """Riemannian Stiefel optimizer with Cayley retraction and Euclidean AdamW fallback.

        Parameters designated with ``{"params": ..., "manifold": "stiefel"}`` or passed via
        ``stiefel_params`` are updated on the Stiefel manifold using canonical skew-symmetric
        tangent projection and exact Cayley retraction, preserving ``W^T W = I`` at every step.
        Euclidean weight decay is intentionally skipped for Stiefel parameters since points on
        ``St(n, p)`` have constant Frobenius norm. All other parameters use decoupled AdamW.
        """

        def __init__(
            self,
            params: Any,
            lr: float = 1e-3,
            betas: tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-8,
            weight_decay: float = 0.0,
            stiefel_params: Iterable[Any] | None = None,
        ) -> None:
            lr_f = _validate_finite_float(lr, "lr")
            if lr_f < 0.0:
                raise ValidationError(f"lr must be >= 0; got {lr_f}.")
            betas_t = _validate_betas(betas, "betas")
            eps_f = _validate_finite_float(eps, "eps")
            if eps_f <= 0.0:
                raise ValidationError(f"eps must be strictly positive; got {eps_f}.")
            wd_f = _validate_finite_float(weight_decay, "weight_decay")
            if wd_f < 0.0:
                raise ValidationError(f"weight_decay must be >= 0; got {wd_f}.")

            stiefel_ids: set[int] = set()
            if stiefel_params is not None:
                for sp in stiefel_params:
                    if not isinstance(sp, torch.Tensor) or sp.ndim != 2:
                        raise ValidationError(
                            "All stiefel_params must be 2D torch.Tensor parameters."
                        )
                    stiefel_ids.add(id(sp))

            defaults = {
                "lr": lr_f,
                "betas": betas_t,
                "eps": eps_f,
                "weight_decay": wd_f,
                "manifold": "euclidean",
            }
            super().__init__(params, defaults)
            self._stiefel_param_ids = stiefel_ids

            for group in self.param_groups:
                manifold = group.get("manifold", "euclidean")
                if manifold not in ("euclidean", "stiefel"):
                    raise ValidationError(
                        f"manifold must be 'euclidean' or 'stiefel'; got {manifold!r}."
                    )
                if manifold == "stiefel":
                    for p in group["params"]:
                        if p.ndim != 2:
                            raise ValidationError(
                                f"Stiefel manifold parameters must be 2D; got shape {tuple(p.shape)}."
                            )

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            for group in self.param_groups:
                lr = float(group["lr"])
                betas = tuple(group["betas"])
                eps = float(group["eps"])
                weight_decay = float(group["weight_decay"])
                group_is_stiefel = group.get("manifold", "euclidean") == "stiefel"
                euc_items: list[tuple[Any, Any, dict[str, Any]]] = []

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    if grad.is_sparse:
                        raise ValidationError(
                            "RiemannianStiefelAdamW does not support sparse gradients."
                        )

                    state = self.state[p]
                    is_stiefel = group_is_stiefel or (id(p) in self._stiefel_param_ids)
                    if is_stiefel:
                        _stiefel_cayley_adam_step(
                            p,
                            grad,
                            state,
                            lr=lr,
                            betas=betas,
                            eps=eps,
                            torch_mod=torch,
                        )
                    else:
                        euc_items.append((p, grad.detach(), state))

                if euc_items:
                    _adamw_step_batch(
                        euc_items,
                        lr=lr,
                        betas=betas,
                        eps=eps,
                        weight_decay=weight_decay,
                        torch_mod=torch,
                    )

            return loss

    RiemannianStiefelAdamW.__name__ = "RiemannianStiefelAdamW"
    RiemannianStiefelAdamW.__qualname__ = "RiemannianStiefelAdamW"
    return RiemannianStiefelAdamW


def _iter_mpo_core_lists(model: Any) -> list[Any]:
    core_lists: list[Any] = []
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "MPOLinear" and hasattr(mod, "cores"):
            core_lists.append(mod.cores)
        elif cls_name in {"MPOLoRALinear", "MPOQuantizedLoRALinear"} and hasattr(mod, "mpo_cores"):
            core_lists.append(mod.mpo_cores)
    return core_lists


def _normalized_bond_entropy(mat: Any, torch_mod: Any) -> Any:
    """Compute differentiable normalized von Neumann entropy in [0, 1] for a 2D matricized core."""
    n_sv = min(int(mat.shape[0]), int(mat.shape[1]))
    if n_sv <= 1:
        return mat.sum() * 0.0

    work_dtype = torch_mod.float64 if mat.dtype == torch_mod.float64 else torch_mod.float32
    m = mat if mat.dtype == work_dtype else mat.to(dtype=work_dtype)
    if float(m.detach().abs().max().item()) == 0.0:
        return m.sum() * 0.0

    s = torch_mod.linalg.svdvals(m)
    s2 = s.square() + 1e-12
    probs = s2 / s2.sum()
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
    return entropy / math.log(float(n_sv))


def mpo_spectral_entropy_loss(
    model: Any,
    *,
    target_entropy: float | None = None,
    weight: float = 1e-3,
) -> Any:
    """Compute differentiable normalized von Neumann bond entropy across MPO cores in ``model``.

    Inspects all ``MPOLinear``, ``MPOLoRALinear``, and ``MPOQuantizedLoRALinear`` modules
    in ``model``, matricizes each core along its nontrivial bond dimensions, and computes
    the mean normalized von Neumann entropy via ``torch.linalg.svdvals``.

    When ``target_entropy`` is ``None``, returns ``weight * mean_entropy`` to encourage
    low-rank structure for downstream rank pruning. When ``target_entropy`` is provided
    in ``[0, 1]``, returns ``weight * (mean_entropy - target_entropy) ** 2``.
    """
    torch, nn = _import_torch()
    if not isinstance(model, nn.Module):
        raise ValidationError(f"model must be a torch.nn.Module; got {type(model).__name__}.")

    weight_f = _validate_finite_float(weight, "weight")
    if weight_f < 0.0:
        raise ValidationError(f"weight must be >= 0; got {weight_f}.")

    target_f: float | None = None
    if target_entropy is not None:
        target_f = _validate_finite_float(target_entropy, "target_entropy")
        if not (0.0 <= target_f <= 1.0):
            raise ValidationError(
                f"target_entropy must lie in [0, 1]; got {target_f}."
            )

    core_lists = _iter_mpo_core_lists(model)
    entropies: list[Any] = []
    for cores in core_lists:
        n_cores = len(cores)
        for idx, core in enumerate(cores):
            if core.ndim != 4:
                continue
            r_l, out_k, in_k, r_r = core.shape
            if idx < n_cores - 1 and int(r_r) > 1:
                right_mat = core.reshape(int(r_l) * int(out_k) * int(in_k), int(r_r))
                entropies.append(_normalized_bond_entropy(right_mat, torch))
            if idx > 0 and int(r_l) > 1:
                left_mat = core.reshape(int(r_l), int(out_k) * int(in_k) * int(r_r))
                entropies.append(_normalized_bond_entropy(left_mat, torch))

    if not entropies:
        first_param = next(model.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")
        dtype = first_param.dtype if first_param is not None else torch.float32
        return torch.zeros((), device=device, dtype=dtype)

    mean_entropy = torch.stack(entropies).mean()
    if target_f is not None:
        return weight_f * (mean_entropy - target_f).square()
    return weight_f * mean_entropy


def _mpo_frobenius_inner(cores_a: list[np.ndarray], cores_b: list[np.ndarray]) -> float:
    """Compute exact Frobenius inner product ``<A, B>_F`` between two MPOs without densifying."""
    env = np.ones((1, 1), dtype=np.float64)
    for a_k, b_k in zip(cores_a, cores_b, strict=True):
        tmp = np.tensordot(env, a_k, axes=([0], [0]))
        env = np.tensordot(tmp, b_k, axes=([0, 1, 2], [0, 1, 2]))
    return float(env[0, 0])


def _tt_round_cores(
    cores: list[np.ndarray],
    *,
    energy_threshold: float,
    min_bond_dim: int,
    max_bond_dim: int | None,
) -> list[np.ndarray]:
    """Exact TT-rounding: right-to-left QR orthogonalization + left-to-right SVD truncation."""
    n_modes = len(cores)
    if n_modes <= 1:
        return [c.copy() for c in cores]

    work = [np.asarray(c, dtype=np.float64).copy() for c in cores]

    # Right-to-left QR sweep puts cores 1..L-1 into right-orthogonal canonical form
    for k in range(n_modes - 1, 0, -1):
        r_l, o_k, i_k, r_r = work[k].shape
        mat = work[k].reshape(r_l, o_k * i_k * r_r)
        q, r = np.linalg.qr(mat.T, mode="reduced")
        r_new = int(q.shape[1])
        work[k] = q.T.reshape(r_new, o_k, i_k, r_r)
        work[k - 1] = np.tensordot(work[k - 1], r.T, axes=([-1], [0]))

    # Left-to-right SVD sweep truncates each bond by cumulative Frobenius energy
    for k in range(n_modes - 1):
        r_l, o_k, i_k, r_r = work[k].shape
        mat = work[k].reshape(r_l * o_k * i_k, r_r)
        u, s, vt = np.linalg.svd(mat, full_matrices=False)
        n_sv = int(s.shape[0])

        s2 = s * s
        total_energy = float(np.sum(s2))
        if total_energy <= 0.0:
            r_keep = min_bond_dim
        else:
            cum_energy = np.cumsum(s2) / total_energy
            idx = int(np.searchsorted(cum_energy, energy_threshold, side="left"))
            r_keep = min(idx + 1, n_sv)

        upper = n_sv if max_bond_dim is None else min(n_sv, max_bond_dim)
        lower = min(min_bond_dim, upper)
        r_keep = max(lower, min(r_keep, upper))

        u = u[:, :r_keep]
        s = s[:r_keep]
        vt = vt[:r_keep, :]

        work[k] = u.reshape(r_l, o_k, i_k, r_keep)
        work[k + 1] = np.tensordot(s[:, None] * vt, work[k + 1], axes=([1], [0]))

    return work


def prune_mpo_ranks(
    model: Any,
    *,
    energy_threshold: float = 0.99,
    min_bond_dim: int = 1,
    max_bond_dim: int | None = None,
) -> dict[str, Any]:
    """Perform exact SVD-based adaptive bond-dimension truncation on ``MPOLinear`` modules.

    Applies right-to-left QR orthogonalization followed by left-to-right SVD truncation
    in-place on every ``MPOLinear`` module in ``model``, retaining singular values capturing
    ``energy_threshold`` of Frobenius energy clamped to ``[min_bond_dim, max_bond_dim]``.
    """
    torch, nn = _import_torch()
    if not isinstance(model, nn.Module):
        raise ValidationError(f"model must be a torch.nn.Module; got {type(model).__name__}.")

    thresh = _validate_finite_float(energy_threshold, "energy_threshold")
    if not (0.0 < thresh <= 1.0):
        raise ValidationError(
            f"energy_threshold must lie in (0, 1]; got {thresh}."
        )
    min_b = _validate_positive_int(min_bond_dim, "min_bond_dim", minimum=1)
    max_b: int | None = None
    if max_bond_dim is not None:
        max_b = _validate_positive_int(max_bond_dim, "max_bond_dim", minimum=1)
        if max_b < min_b:
            raise ValidationError(
                f"max_bond_dim ({max_b}) must be >= min_bond_dim ({min_b})."
            )

    pruned_modules: list[str] = []
    before_params = 0
    after_params = 0
    max_rel_err = 0.0

    for name, mod in model.named_modules():
        if (
            type(mod).__name__ != "MPOLinear"
            or not hasattr(mod, "cores")
            or not hasattr(mod, "bond_dims")
        ):
            continue

        orig_cores = [
            c.detach().to(device="cpu", dtype=torch.float64).numpy() for c in mod.cores
        ]
        orig_requires_grad = [bool(c.requires_grad) for c in mod.cores]
        device = mod.cores[0].device
        dtype = mod.cores[0].dtype

        mod_before = int(sum(c.size for c in orig_cores))
        rounded_cores = _tt_round_cores(
            orig_cores,
            energy_threshold=thresh,
            min_bond_dim=min_b,
            max_bond_dim=max_b,
        )
        mod_after = int(sum(c.size for c in rounded_cores))

        norm_a2 = _mpo_frobenius_inner(orig_cores, orig_cores)
        norm_b2 = _mpo_frobenius_inner(rounded_cores, rounded_cores)
        dot_ab = _mpo_frobenius_inner(orig_cores, rounded_cores)
        diff2 = max(0.0, norm_a2 + norm_b2 - 2.0 * dot_ab)
        rel_err = math.sqrt(diff2 / norm_a2) if norm_a2 > 0.0 else 0.0

        with torch.no_grad():
            mod.cores = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.as_tensor(c, device=device, dtype=dtype).clone(),
                        requires_grad=rg,
                    )
                    for c, rg in zip(rounded_cores, orig_requires_grad)
                ]
            )
            mod.bond_dims = tuple(int(c.shape[0]) for c in mod.cores) + (
                int(mod.cores[-1].shape[3]),
            )
            mod.bond_dim = max(mod.bond_dims)
            mod.relative_frobenius_error = float(rel_err)

        pruned_modules.append(name if name else "<root>")
        before_params += mod_before
        after_params += mod_after
        if rel_err > max_rel_err:
            max_rel_err = rel_err

    compression_ratio = (
        float(before_params) / float(max(1, after_params))
        if before_params > 0
        else 1.0
    )
    return {
        "pruned_modules": pruned_modules,
        "before_params": int(before_params),
        "after_params": int(after_params),
        "compression_ratio": float(compression_ratio),
        "max_relative_error": float(max_rel_err),
    }


_CLASS_CACHE: dict[str, type] = {}
_BUILDERS = {
    "QuantumMuonOptimizer": _build_quantum_muon_optimizer_cls,
    "RiemannianStiefelAdamW": _build_riemannian_stiefel_adamw_cls,
}


def _get_cached_class(name: str) -> type:
    cls = _CLASS_CACHE.get(name)
    if cls is None:
        cls = _BUILDERS[name]()
        _CLASS_CACHE[name] = cls
    return cls


def __getattr__(name: str) -> Any:
    if name in _BUILDERS:
        cls = _get_cached_class(name)
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
