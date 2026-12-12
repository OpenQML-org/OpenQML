"""Tests for openqml.qml.ecosystem_optimizers."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from openqml.errors import ValidationError
from openqml.qml.ecosystem import ButterflyOFTLinear, MPOLinear, MPOLoRALinear
from openqml.qml.ecosystem_advanced import MPOQuantizedLoRALinear
from openqml.qml.ecosystem_optimizers import (
    QuantumMuonOptimizer,
    RiemannianStiefelAdamW,
    _newton_schulz_orthogonalize,
    mpo_spectral_entropy_loss,
    prune_mpo_ranks,
)
from openqml.qml.ecosystem_optimizers import __all__ as OPTIMIZER_EXPORTS


def test_lazy_import_does_not_load_torch() -> None:
    code = (
        "import sys; "
        "import openqml.qml.ecosystem_optimizers as m; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported'; "
        "assert set(m.__all__) == {"
        "'QuantumMuonOptimizer', 'RiemannianStiefelAdamW', "
        "'mpo_spectral_entropy_loss', 'prune_mpo_ranks'"
        "}"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert OPTIMIZER_EXPORTS == [
        "QuantumMuonOptimizer",
        "RiemannianStiefelAdamW",
        "mpo_spectral_entropy_loss",
        "prune_mpo_ranks",
    ]


def test_quantum_muon_trains_composite_model() -> None:
    torch.manual_seed(7)

    class CompositeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mpo = MPOLinear(32, 32, bond_dim=4, n_modes=2, bias=True)
            self.norm = nn.RMSNorm(32)
            self.boft = ButterflyOFTLinear(
                nn.Linear(32, 32, bias=True),
                block_size=8,
                freeze_base=False,
            )
            self.head = nn.Linear(32, 16, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.mpo(x))
            h = self.norm(h)
            h = F.silu(self.boft(h))
            return self.head(h)

    model = CompositeBlock()
    opt = QuantumMuonOptimizer(
        model.parameters(),
        lr=0.02,
        momentum=0.9,
        nesterov=True,
        ns_steps=5,
        weight_decay=0.01,
        adamw_lr=5e-3,
    )
    assert isinstance(opt, torch.optim.Optimizer)

    x = torch.randn(32, 32)
    target = torch.randn(32, 16)

    losses: list[float] = []
    for _ in range(40):
        opt.zero_grad()
        pred = model(x)
        loss = F.mse_loss(pred, target)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.25, (
        f"Loss did not decrease sufficiently: {losses[0]} -> {losses[-1]}"
    )

    # Verify routing: 2D+ params use momentum_buffer, 1D params use AdamW exp_avg/exp_avg_sq
    for p in model.parameters():
        st = opt.state[p]
        if p.ndim >= 2:
            assert "momentum_buffer" in st
            assert "exp_avg_sq" not in st
        else:
            assert "exp_avg" in st and "exp_avg_sq" in st
            assert "momentum_buffer" not in st


def test_newton_schulz_orthogonalization_accuracy() -> None:
    torch.manual_seed(11)

    # Square matrix: quintic NS maps singular values into [0.65, 1.3] and drives ||U^T U - I|| small
    g_sq = torch.randn(16, 16) + 2.0 * torch.eye(16)
    g_sq_norm = g_sq / g_sq.norm()
    raw_err_sq = float((g_sq_norm.T @ g_sq_norm - torch.eye(16)).norm().item() / (16.0**0.5))
    u_sq = _newton_schulz_orthogonalize(g_sq, ns_steps=5)
    gram_sq = u_sq.T @ u_sq
    rel_err_sq = float((gram_sq - torch.eye(16)).norm().item() / (16.0**0.5))
    assert rel_err_sq < 0.4
    assert rel_err_sq < 0.5 * raw_err_sq
    svals_sq = torch.linalg.svdvals(u_sq)
    assert float(svals_sq.min().item()) > 0.65
    assert float(svals_sq.max().item()) < 1.3

    # Tall matrix (rows > cols): columns should be nearly orthonormal
    g_tall = torch.randn(24, 8)
    u_tall = _newton_schulz_orthogonalize(g_tall, ns_steps=5)
    gram_tall = u_tall.T @ u_tall
    rel_err_tall = float((gram_tall - torch.eye(8)).norm().item() / (8.0**0.5))
    assert rel_err_tall < 0.4

    # Wide matrix (rows < cols): rows should be nearly orthonormal
    g_wide = torch.randn(8, 24)
    u_wide = _newton_schulz_orthogonalize(g_wide, ns_steps=5)
    gram_wide = u_wide @ u_wide.T
    rel_err_wide = float((gram_wide - torch.eye(8)).norm().item() / (8.0**0.5))
    assert rel_err_wide < 0.4


def test_quantum_muon_bfloat16_stability() -> None:
    torch.manual_seed(13)
    layer = nn.Sequential(
        MPOLinear(16, 16, bond_dim=4, n_modes=2, bias=True, dtype=torch.bfloat16),
        nn.RMSNorm(16, dtype=torch.bfloat16),
        nn.Linear(16, 8, bias=True, dtype=torch.bfloat16),
    )
    opt = QuantumMuonOptimizer(layer.parameters(), lr=0.02, adamw_lr=1e-3)

    x = torch.randn(16, 16, dtype=torch.bfloat16)
    y = torch.randn(16, 8, dtype=torch.bfloat16)

    init_loss = float(F.mse_loss(layer(x), y).item())
    for _ in range(15):
        opt.zero_grad()
        loss = F.mse_loss(layer(x), y)
        loss.backward()
        opt.step()
    final_loss = float(F.mse_loss(layer(x), y).item())

    assert torch.isfinite(torch.tensor(final_loss))
    assert final_loss < init_loss
    for p in layer.parameters():
        assert p.dtype == torch.bfloat16
        assert torch.isfinite(p).all()


def test_quantum_muon_validation_errors() -> None:
    p = [nn.Parameter(torch.randn(4, 4))]
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p, lr=-0.01)
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p, momentum=1.0)
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p, momentum=-0.1)
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p, nesterov="yes")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p, ns_steps=0)
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p, weight_decay=-0.1)
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p, adamw_lr=-1e-4)
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p, adamw_betas=(0.9, 1.0))
    with pytest.raises(ValidationError):
        QuantumMuonOptimizer(p, eps=0.0)


def test_riemannian_stiefel_adamw_preserves_orthogonality_and_decreases_loss() -> None:
    torch.manual_seed(42)

    # Initialize exact O(16) and St(16, 8) matrices via QR
    q_sq, _ = torch.linalg.qr(torch.randn(16, 16))
    q_tall, _ = torch.linalg.qr(torch.randn(16, 8))
    w_ortho = nn.Parameter(q_sq.clone())
    w_stiefel = nn.Parameter(q_tall.clone())
    euc_linear = nn.Linear(8, 16, bias=True)

    # Target orthogonal/Stiefel matrices for Procrustes-style regression
    q_sq_tgt, _ = torch.linalg.qr(torch.randn(16, 16))
    q_tall_tgt, _ = torch.linalg.qr(torch.randn(16, 8))
    x_in = torch.randn(32, 16)
    y_tgt = x_in @ q_sq_tgt @ q_tall_tgt

    opt = RiemannianStiefelAdamW(
        [
            {"params": [w_ortho], "manifold": "stiefel"},
            {"params": [w_stiefel, *euc_linear.parameters()]},
        ],
        lr=2e-2,
        weight_decay=1e-3,
        stiefel_params=[w_stiefel],
    )
    assert isinstance(opt, torch.optim.Optimizer)

    losses: list[float] = []
    for _ in range(30):
        opt.zero_grad()
        proj = x_in @ w_ortho @ w_stiefel
        recon = euc_linear(proj)
        loss = F.mse_loss(proj, y_tgt) + 0.2 * F.mse_loss(recon, x_in)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.5, f"Loss did not decrease: {losses[0]} -> {losses[-1]}"

    # Exact orthogonality preservation < 1e-5 after 30 steps
    err_sq = float((w_ortho.T @ w_ortho - torch.eye(16)).abs().max().item())
    err_tall = float((w_stiefel.T @ w_stiefel - torch.eye(8)).abs().max().item())
    assert err_sq < 1e-5, f"O(16) orthogonality drift: {err_sq}"
    assert err_tall < 1e-5, f"St(16, 8) orthogonality drift: {err_tall}"


def test_riemannian_stiefel_adamw_validation_errors() -> None:
    p2d = nn.Parameter(torch.eye(4))
    p1d = nn.Parameter(torch.ones(4))

    with pytest.raises(ValidationError):
        RiemannianStiefelAdamW([p2d], lr=-1e-3)
    with pytest.raises(ValidationError):
        RiemannianStiefelAdamW([p2d], betas=(1.0, 0.99))
    with pytest.raises(ValidationError):
        RiemannianStiefelAdamW([p2d], eps=0.0)
    with pytest.raises(ValidationError):
        RiemannianStiefelAdamW([p2d], weight_decay=-0.01)
    with pytest.raises(ValidationError):
        RiemannianStiefelAdamW([p1d], stiefel_params=[p1d])
    with pytest.raises(ValidationError):
        RiemannianStiefelAdamW([{"params": [p1d], "manifold": "stiefel"}])
    with pytest.raises(ValidationError):
        RiemannianStiefelAdamW([{"params": [p2d], "manifold": "hyperbolic"}])


def test_mpo_spectral_entropy_loss_gradients_and_reduction() -> None:
    torch.manual_seed(21)

    mpo = MPOLinear(32, 32, bond_dim=6, n_modes=2, bias=False)
    opt = torch.optim.Adam(mpo.parameters(), lr=5e-2)

    init_entropy = float(mpo_spectral_entropy_loss(mpo, weight=1.0).item())
    assert 0.0 <= init_entropy <= 1.0

    for _ in range(30):
        opt.zero_grad()
        loss = mpo_spectral_entropy_loss(mpo, weight=1.0)
        loss.backward()
        # Every MPO core should receive finite non-zero gradients
        for core in mpo.cores:
            assert core.grad is not None
            assert torch.isfinite(core.grad).all()
            assert float(core.grad.abs().sum().item()) > 0.0
        opt.step()

    final_entropy = float(mpo_spectral_entropy_loss(mpo, weight=1.0).item())
    assert final_entropy < init_entropy * 0.75, (
        f"Bond entropy did not decrease: {init_entropy} -> {final_entropy}"
    )

    # Works cleanly with MPOLoRALinear (even with zero-initialized last core) and
    # MPOQuantizedLoRALinear
    lora = MPOLoRALinear(nn.Linear(32, 32), bond_dim=4, n_modes=2)
    lora_loss = mpo_spectral_entropy_loss(lora, weight=1e-2)
    lora_loss.backward()
    assert torch.isfinite(lora_loss)
    for core in lora.mpo_cores:
        assert core.grad is not None and torch.isfinite(core.grad).all()

    qlora = MPOQuantizedLoRALinear.from_linear(nn.Linear(32, 32), bond_dim=4, n_modes=2)
    qlora_loss = mpo_spectral_entropy_loss(qlora, target_entropy=0.3, weight=1e-2)
    qlora_loss.backward()
    assert torch.isfinite(qlora_loss)

    # Non-MPO model returns scalar 0.0 on matching device/dtype
    plain = nn.Linear(8, 4, dtype=torch.float64)
    zero_loss = mpo_spectral_entropy_loss(plain)
    assert zero_loss.ndim == 0
    assert zero_loss.dtype == torch.float64
    assert float(zero_loss.item()) == 0.0


def test_mpo_spectral_entropy_loss_validation() -> None:
    mpo = MPOLinear(16, 16, bond_dim=4, n_modes=2)
    with pytest.raises(ValidationError):
        mpo_spectral_entropy_loss("not_a_module")
    with pytest.raises(ValidationError):
        mpo_spectral_entropy_loss(mpo, weight=-1e-3)
    with pytest.raises(ValidationError):
        mpo_spectral_entropy_loss(mpo, target_entropy=1.5)


def test_prune_mpo_ranks_shrinks_low_rank_mpo_with_output_parity() -> None:
    torch.manual_seed(99)

    # Embed a true bond-dim-2 MPO inside an over-parameterized bond-dim-8 MPOLinear
    true_mpo = MPOLinear(64, 64, bond_dim=2, n_modes=3, bias=True)
    mpo_strict = MPOLinear(64, 64, bond_dim=8, n_modes=3, bias=True)
    with torch.no_grad():
        for dst, src in zip(mpo_strict.cores, true_mpo.cores, strict=True):
            dst.zero_()
            r0, o, i, r1 = src.shape
            dst[:r0, :o, :i, :r1].copy_(src)
        mpo_strict.bias.copy_(true_mpo.bias)

    x = torch.randn(16, 64)
    with torch.no_grad():
        y_before = mpo_strict(x).clone()
    before_params = mpo_strict.mpo_parameters

    # Exact pruning at 0.999999 should preserve output to < 1e-5 while shrinking parameters
    report_strict = prune_mpo_ranks(mpo_strict, energy_threshold=0.999999, min_bond_dim=1)
    with torch.no_grad():
        y_after_strict = mpo_strict(x)

    assert report_strict["pruned_modules"] == ["<root>"]
    assert report_strict["before_params"] == before_params
    assert report_strict["after_params"] == mpo_strict.mpo_parameters
    assert report_strict["after_params"] < before_params
    assert report_strict["compression_ratio"] > 1.0
    assert report_strict["max_relative_error"] < 1e-5

    rel_out_err_strict = float((y_after_strict - y_before).norm().item() / y_before.norm().item())
    assert rel_out_err_strict < 1e-5

    # Slightly noisy low-rank MPO inside a composite module pruned at energy_threshold=0.99
    mpo_noisy = MPOLinear(64, 64, bond_dim=8, n_modes=3, bias=True)
    with torch.no_grad():
        for dst, src in zip(mpo_noisy.cores, true_mpo.cores, strict=True):
            dst.normal_(mean=0.0, std=1e-4)
            r0, o, i, r1 = src.shape
            dst[:r0, :o, :i, :r1].copy_(src)
        mpo_noisy.bias.copy_(true_mpo.bias)

    model = nn.Sequential(mpo_noisy)
    with torch.no_grad():
        y_noisy_before = model(x).clone()

    report_99 = prune_mpo_ranks(model, energy_threshold=0.99, min_bond_dim=1, max_bond_dim=6)
    with torch.no_grad():
        y_noisy_after = model(x)

    assert report_99["pruned_modules"] == ["0"]
    assert report_99["after_params"] < report_99["before_params"]
    assert report_99["compression_ratio"] > 1.0
    rel_out_err_99 = float(
        (y_noisy_after - y_noisy_before).norm().item() / y_noisy_before.norm().item()
    )
    assert rel_out_err_99 < 1e-3


def test_prune_mpo_ranks_validation() -> None:
    mpo = MPOLinear(16, 16, bond_dim=4, n_modes=2)
    with pytest.raises(ValidationError):
        prune_mpo_ranks("not_a_module")
    with pytest.raises(ValidationError):
        prune_mpo_ranks(mpo, energy_threshold=0.0)
    with pytest.raises(ValidationError):
        prune_mpo_ranks(mpo, energy_threshold=1.1)
    with pytest.raises(ValidationError):
        prune_mpo_ranks(mpo, min_bond_dim=0)
    with pytest.raises(ValidationError):
        prune_mpo_ranks(mpo, min_bond_dim=4, max_bond_dim=2)
