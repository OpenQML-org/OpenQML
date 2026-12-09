"""Verification suite for modernized optimizers (Muon/Sophia) and activations (RMSNorm/SwiGLU)."""

from __future__ import annotations

import numpy as np
import pytest

from openqml.autodiff.optimizers import (
    CosineWarmupSchedule,
    MuonOptimizer,
    SophiaOptimizer,
    newton_schulz_orthogonalize,
)
from openqml.errors import ValidationError
from openqml.qml.activations import QuantumActivationPlan, QuantumRMSNorm, QuantumSwiGLU


def test_newton_schulz_orthogonalize_near_orthonormal() -> None:
    rng = np.random.default_rng(7)
    mat = rng.normal(size=(8, 12))
    ortho = newton_schulz_orthogonalize(mat, steps=6)
    assert ortho.shape == (8, 12)
    gram = ortho @ ortho.T
    # Quintic Newton-Schulz maps singular values tightly into [0.65, 1.25]
    svals = np.linalg.svd(ortho, compute_uv=False)
    assert np.all(svals > 0.65) and np.all(svals < 1.25)
    assert np.linalg.norm(gram - np.eye(8), ord="fro") < 1.2


def test_muon_and_sophia_converge_on_quadratic() -> None:
    rng = np.random.default_rng(13)
    target_2d = rng.normal(size=(4, 4))
    w_muon = np.zeros((4, 4), dtype=np.float64)
    muon = MuonOptimizer(lr=0.1, momentum=0.8)
    loss0 = float(np.sum((w_muon - target_2d) ** 2))
    for _ in range(40):
        grad = 2.0 * (w_muon - target_2d)
        w_muon = muon.step(w_muon, grad)
    loss1 = float(np.sum((w_muon - target_2d) ** 2))
    assert loss1 < loss0 * 0.05

    target_1d = np.array([1.5, -2.0, 0.75, -0.5])
    x_sophia = np.zeros(4, dtype=np.float64)
    sophia = SophiaOptimizer(lr=0.15, beta1=0.8, rho=0.1)
    h_diag = np.full(4, 2.0)
    s_loss0 = float(np.sum((x_sophia - target_1d) ** 2))
    for _ in range(45):
        grad = 2.0 * (x_sophia - target_1d)
        x_sophia = sophia.step(x_sophia, grad, hessian_diag=h_diag)
    s_loss1 = float(np.sum((x_sophia - target_1d) ** 2))
    assert s_loss1 < s_loss0 * 0.05


def test_cosine_warmup_schedule_properties() -> None:
    sched = CosineWarmupSchedule(base_lr=1e-2, total_steps=100, warmup_steps=10, min_lr=1e-4)
    assert sched.lr_at(0) == pytest.approx(1e-3)
    assert sched.lr_at(9) == pytest.approx(1e-2)
    assert sched.lr_at(10) == pytest.approx(1e-2)
    assert sched.lr_at(100) == pytest.approx(1e-4)
    with pytest.raises(ValidationError):
        sched.lr_at(-1)


def test_quantum_rmsnorm_and_swiglu_modern_blocks() -> None:
    plan = QuantumActivationPlan(depth=2, num_outputs=2)
    assert plan.to_dict()["depth"] == 2

    norm = QuantumRMSNorm(dim=6)
    x = np.array([[2.0, -4.0, 6.0, -8.0, 10.0, -12.0]], dtype=np.float64)
    y = norm(x)
    assert np.sqrt(np.mean(y * y)) == pytest.approx(1.0, rel=1e-5)
    assert np.allclose(norm(5.0 * x), y, atol=1e-6)

    swiglu = QuantumSwiGLU(in_features=6, hidden_features=12, out_features=4, seed=42)
    out = swiglu(x)
    assert out.shape == (1, 4)
    assert np.all(np.isfinite(out))
    with pytest.raises(ValidationError):
        swiglu(np.ones((2, 5)))
