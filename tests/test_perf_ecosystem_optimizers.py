"""Correctness, accuracy, and performance tests for openqml.qml.ecosystem_optimizers."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from openqml.errors import ValidationError
from openqml.qml.ecosystem import MPOLinear
from openqml.qml.ecosystem_optimizers import (
    QuantumMuonOptimizer,
    RiemannianStiefelAdamW,
    _adamw_step,
    _adamw_step_batch,
    _newton_schulz_orthogonalize,
    _polar_express_coefficients,
    _polar_express_orthogonalize,
    _stiefel_cayley_adam_step,
)


def _reference_newton_schulz(
    grad_2d: torch.Tensor,
    *,
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Reference quintic Newton-Schulz implementation for numerical parity checks."""
    work_dtype = torch.float64 if grad_2d.dtype == torch.float64 else torch.float32
    x = grad_2d.to(dtype=work_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = x.norm()
    if float(norm.item()) == 0.0:
        return torch.zeros_like(x.T if transposed else x)
    x = x / (norm + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(ns_steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    return x.T if transposed else x


def _reference_stiefel_cayley_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict,
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
) -> None:
    """Reference direct n x n Cayley retraction for exact parity and benchmark comparisons."""
    work_dtype = torch.float64 if param.dtype == torch.float64 else torch.float32
    w = param.detach().to(dtype=work_dtype)
    g = grad.detach().to(dtype=work_dtype)
    transposed = w.shape[0] < w.shape[1]
    if transposed:
        w = w.T.contiguous()
        g = g.T.contiguous()

    n = int(w.shape[0])
    wt_g = w.T @ g
    grad_r = g - 0.5 * w @ (wt_g + wt_g.T)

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
    exp_avg_sq.mul_(beta2).add_(grad_r.square().mean(), alpha=1.0 - beta2)

    m_hat = exp_avg / (1.0 - beta1**step)
    v_hat = exp_avg_sq / (1.0 - beta2**step)
    step_size = lr / (float(v_hat.sqrt().item()) + eps)

    p_m = m_hat - 0.5 * w @ (w.T @ m_hat)
    skew = p_m @ w.T - w @ p_m.T
    skew = 0.5 * (skew - skew.T)
    half_eta = 0.5 * step_size
    eye = torch.eye(n, device=w.device, dtype=work_dtype)
    w_next = torch.linalg.solve(eye + half_eta * skew, w - half_eta * (skew @ w))

    wt_m = w_next.T @ exp_avg
    exp_avg.copy_(exp_avg - 0.5 * w_next @ (wt_m + wt_m.T))

    if transposed:
        w_next = w_next.T.contiguous()
    param.copy_(w_next.to(dtype=param.dtype))


def _polar_ortho_error(mat: torch.Tensor) -> float:
    m, n = int(mat.shape[0]), int(mat.shape[1])
    k = min(m, n)
    gram = mat @ mat.T if m <= n else mat.T @ mat
    eye = torch.eye(k, device=mat.device, dtype=mat.dtype)
    return float((gram - eye).norm().item())


def test_strict_lazy_imports_without_ml_frameworks() -> None:
    """Importing ecosystem_optimizers and computing Polar Express coeffs must not import torch/jax."""
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.qml\n"
        "import openqml.qml.ecosystem_optimizers as m\n"
        "coeffs = m._polar_express_coefficients(5)\n"
        "assert len(coeffs) == 5\n"
        "for mod in ('torch', 'triton', 'jax', 'flax', 'optax'):\n"
        "    assert mod not in sys.modules, f'{mod} was eagerly imported'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}"


def test_polar_express_coefficients_canonical_values_and_validation() -> None:
    """Verify Remez solver matches canonical Polar Express (l=1e-3, safety=1.01) coefficients."""
    coeffs = _polar_express_coefficients(5, lower_bound=1e-3, safety_factor=1.01)
    assert len(coeffs) == 5
    np.testing.assert_allclose(coeffs[0], (8.2052, -22.9019, 16.4607), atol=1e-3)
    np.testing.assert_allclose(coeffs[1], (4.0664, -2.8612, 0.5184), atol=1e-3)
    # Cached identical tuple on repeated call
    assert _polar_express_coefficients(5, lower_bound=1e-3, safety_factor=1.01) is coeffs

    with pytest.raises(ValidationError):
        _polar_express_coefficients(0)
    with pytest.raises(ValidationError):
        _polar_express_coefficients(5, lower_bound=0.0)
    with pytest.raises(ValidationError):
        _polar_express_coefficients(5, lower_bound=1.0)
    with pytest.raises(ValidationError):
        _polar_express_coefficients(5, safety_factor=0.95)


@pytest.mark.parametrize("shape", [(32, 32), (64, 16), (16, 64), (48, 32)])
@pytest.mark.parametrize("steps", [3, 4, 5])
def test_newton_schulz_fused_addmm_parity(shape: tuple[int, int], steps: int) -> None:
    """Fused addmm Newton-Schulz matches reference implementation to fp64 machine precision."""
    torch.manual_seed(101 + steps)
    g64 = torch.randn(*shape, dtype=torch.float64)
    out_fast = _newton_schulz_orthogonalize(g64, ns_steps=steps)
    out_ref = _reference_newton_schulz(g64, ns_steps=steps)
    torch.testing.assert_close(out_fast, out_ref, rtol=1e-12, atol=1e-12)

    g32 = g64.float()
    out_fast32 = _newton_schulz_orthogonalize(g32, ns_steps=steps)
    out_ref32 = _reference_newton_schulz(g32, ns_steps=steps)
    torch.testing.assert_close(out_fast32, out_ref32, rtol=1e-5, atol=1e-5)


def test_orthogonalizers_zero_and_low_precision_stability() -> None:
    """Zero matrices map smoothly to exact zeros; bfloat16 inputs remain finite."""
    z = torch.zeros(16, 24, dtype=torch.float32)
    out_ns = _newton_schulz_orthogonalize(z, ns_steps=5)
    out_pe = _polar_express_orthogonalize(z, ns_steps=4)
    assert torch.equal(out_ns, torch.zeros_like(z))
    assert torch.equal(out_pe, torch.zeros_like(z))

    torch.manual_seed(7)
    g_bf16 = torch.randn(64, 32, dtype=torch.bfloat16)
    pe_bf16 = _polar_express_orthogonalize(g_bf16, ns_steps=4)
    assert pe_bf16.dtype == torch.float32
    assert torch.isfinite(pe_bf16).all()
    assert _polar_ortho_error(pe_bf16) < 1.0


@pytest.mark.parametrize("shape", [(256, 256), (512, 2048), (2048, 512)])
def test_polar_express_beats_fixed_newton_schulz_accuracy(shape: tuple[int, int]) -> None:
    """Polar Express achieves tighter ||X^T X - I||_F across steps 3, 4, 5 and 4-step PE beats 5-step NS."""
    torch.manual_seed(17)
    g = torch.randn(*shape, dtype=torch.float32)

    ns_errs: dict[int, float] = {}
    pe_errs: dict[int, float] = {}
    for steps in (3, 4, 5):
        x_ns = _newton_schulz_orthogonalize(g, ns_steps=steps)
        x_pe = _polar_express_orthogonalize(g, ns_steps=steps)
        ns_errs[steps] = _polar_ortho_error(x_ns)
        pe_errs[steps] = _polar_ortho_error(x_pe)
        assert pe_errs[steps] < ns_errs[steps], (
            f"Expected Polar Express ({pe_errs[steps]:.4f}) < NS ({ns_errs[steps]:.4f}) "
            f"for shape={shape}, steps={steps}"
        )

    assert pe_errs[4] < ns_errs[5], (
        f"Expected 4-step Polar Express ({pe_errs[4]:.4f}) < 5-step NS ({ns_errs[5]:.4f}) "
        f"for shape={shape}"
    )


def test_quantum_muon_polar_express_training_and_validation() -> None:
    """QuantumMuonOptimizer with orthogonalize='polar_express' converges in fp32 and bf16."""
    torch.manual_seed(23)
    model = nn.Sequential(
        MPOLinear(32, 32, bond_dim=4, n_modes=2, bias=True),
        nn.SiLU(),
        nn.RMSNorm(32),
        nn.Linear(32, 32, bias=True),
        nn.SiLU(),
        nn.Linear(32, 16, bias=True),
    )
    opt = QuantumMuonOptimizer(
        model.parameters(),
        lr=0.02,
        momentum=0.9,
        nesterov=True,
        ns_steps=4,
        weight_decay=0.01,
        adamw_lr=5e-3,
        orthogonalize="polar_express",
    )

    x = torch.randn(32, 32)
    y = torch.randn(32, 16)
    init_loss = float(F.mse_loss(model(x), y).item())
    for _ in range(40):
        opt.zero_grad()
        loss = F.mse_loss(model(x), y)
        loss.backward()
        opt.step()
    final_loss = float(F.mse_loss(model(x), y).item())
    assert final_loss < init_loss * 0.25

    # bfloat16 stability
    model_bf16 = nn.Sequential(
        nn.Linear(32, 32, dtype=torch.bfloat16),
        nn.RMSNorm(32, dtype=torch.bfloat16),
        nn.Linear(32, 16, dtype=torch.bfloat16),
    )
    opt_bf16 = QuantumMuonOptimizer(
        model_bf16.parameters(),
        lr=0.02,
        ns_steps=4,
        orthogonalize="polar_express",
    )
    xb = torch.randn(16, 32, dtype=torch.bfloat16)
    yb = torch.randn(16, 16, dtype=torch.bfloat16)
    for _ in range(10):
        opt_bf16.zero_grad()
        F.mse_loss(model_bf16(xb), yb).backward()
        opt_bf16.step()
    for p in model_bf16.parameters():
        assert p.dtype == torch.bfloat16
        assert torch.isfinite(p).all()

    p_dummy = [nn.Parameter(torch.randn(4, 4))]
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p_dummy, orthogonalize="invalid")
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p_dummy, orthogonalize="polar_express", polar_lower_bound=1.5)
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p_dummy, orthogonalize="polar_express", polar_safety_factor=0.9)


def test_foreach_adamw_batch_matches_scalar_reference() -> None:
    """Batched _adamw_step_batch matches per-parameter _adamw_step to fp64 precision."""
    torch.manual_seed(31)
    shapes = [(16,), (32,), (64,), (8, 8)]
    params_batch = [torch.randn(*s, dtype=torch.float64) for s in shapes]
    params_ref = [p.clone() for p in params_batch]
    states_batch = [{} for _ in shapes]
    states_ref = [{} for _ in shapes]

    for _ in range(5):
        grads = [torch.randn(*s, dtype=torch.float64) for s in shapes]
        _adamw_step_batch(
            list(zip(params_batch, grads, states_batch, strict=True)),
            lr=1e-2,
            betas=(0.9, 0.99),
            eps=1e-8,
            weight_decay=0.01,
            torch_mod=torch,
        )
        for p, g, st in zip(params_ref, grads, states_ref, strict=True):
            _adamw_step(p, g, st, lr=1e-2, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01)

    for pb, pr in zip(params_batch, params_ref, strict=True):
        torch.testing.assert_close(pb, pr, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(128, 16), (256, 32), (16, 128), (32, 32)])
def test_stiefel_woodbury_cayley_matches_direct_solve(shape: tuple[int, int]) -> None:
    """Block-structured Woodbury Cayley retraction matches direct n x n solve to fp64 precision."""
    torch.manual_seed(55)
    rows, cols = shape
    if rows >= cols:
        q, _ = torch.linalg.qr(torch.randn(rows, cols, dtype=torch.float64))
    else:
        q_t, _ = torch.linalg.qr(torch.randn(cols, rows, dtype=torch.float64))
        q = q_t.T.contiguous()

    p_opt = q.clone()
    p_ref = q.clone()
    st_opt: dict = {}
    st_ref: dict = {}

    for _ in range(5):
        g = torch.randn_like(p_opt)
        _stiefel_cayley_adam_step(
            p_opt, g, st_opt, lr=2e-2, betas=(0.9, 0.999), eps=1e-8, torch_mod=torch
        )
        _reference_stiefel_cayley_step(p_ref, g, st_ref, lr=2e-2, betas=(0.9, 0.999), eps=1e-8)

    torch.testing.assert_close(p_opt, p_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(st_opt["exp_avg"], st_ref["exp_avg"], rtol=1e-12, atol=1e-12)

    k = min(rows, cols)
    gram = p_opt.T @ p_opt if rows >= cols else p_opt @ p_opt.T
    ortho_err = float((gram - torch.eye(k, dtype=torch.float64)).abs().max().item())
    assert ortho_err < 1e-12


def test_stiefel_woodbury_cayley_speedup_over_direct_solve() -> None:
    """Woodbury Stiefel Cayley retraction is significantly faster than direct n x n solve on St(512, 32)."""
    torch.manual_seed(77)
    q, _ = torch.linalg.qr(torch.randn(512, 32, dtype=torch.float32))
    g = torch.randn_like(q)

    p_fast = q.clone()
    st_fast: dict = {}
    p_ref = q.clone()
    st_ref: dict = {}

    # Warmup
    _stiefel_cayley_adam_step(
        p_fast, g, st_fast, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, torch_mod=torch
    )
    _reference_stiefel_cayley_step(p_ref, g, st_ref, lr=1e-2, betas=(0.9, 0.999), eps=1e-8)

    iters = 5
    t0 = time.perf_counter()
    for _ in range(iters):
        _stiefel_cayley_adam_step(
            p_fast, g, st_fast, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, torch_mod=torch
        )
    t_fast = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _reference_stiefel_cayley_step(p_ref, g, st_ref, lr=1e-2, betas=(0.9, 0.999), eps=1e-8)
    t_ref = (time.perf_counter() - t0) / iters

    assert t_fast < t_ref * 0.5, f"Expected >2x speedup on St(512, 32): fast={t_fast*1e3:.2f}ms vs ref={t_ref*1e3:.2f}ms"
    ortho_err = float((p_fast.T @ p_fast - torch.eye(32)).abs().max().item())
    assert ortho_err < 1e-5
