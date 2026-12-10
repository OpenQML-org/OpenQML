"""PyTorch layer training example with automatic NumPy fallback.

Covers:
  1. Selecting layer capacity from dimensions and a latency budget (`suggest_config`)
  2. Using `QuantumResidualBlock` and `QuantumLinear` inside `nn.Sequential`
  3. Replacing a linear layer in an existing `nn.Module` (`embed_quantum_layer`) and training with Adam
  4. Training a standalone tabular `QuantumRegressor` in NumPy

Run:
    PYTHONPATH=src python3 examples/pytorch_zero_physics.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

# Allow running directly from a source checkout without installation.
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from openqml import (
    QuantumLinear,
    QuantumRegressor,
    QuantumResidualBlock,
    embed_quantum_layer,
    suggest_config,
)


def run_pytorch_workflow() -> None:
    """Train hybrid layers inside standard PyTorch modules."""
    import torch
    import torch.nn as nn

    torch.manual_seed(42)
    cfg = suggest_config(in_features=8, out_features=8, latency_budget_ms=6.0)
    print(f"[PyTorch] Recommended config: {cfg.summary()}")

    # 1. Use directly inside nn.Sequential
    model = nn.Sequential(
        nn.Linear(8, 8),
        QuantumResidualBlock(8, capacity=cfg.capacity, seed=42).to_torch(),
        QuantumLinear(8, 1, capacity="small", residual=False, seed=42).to_torch(),
    )

    x = torch.randn(24, 8)
    y = torch.sin(x[:, :1]) + 0.3 * x[:, 1:2]
    opt = torch.optim.Adam(model.parameters(), lr=0.05)

    loss_start = float(((model(x) - y) ** 2).mean().item())
    for _ in range(10):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    loss_end = float(((model(x) - y) ** 2).mean().item())
    print(f"[PyTorch] Sequential MSE: {loss_start:.4f} -> {loss_end:.4f}")

    # 2. Replace a linear layer in an existing MLP
    mlp = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1))
    embed_quantum_layer(mlp, capacity="small", residual=True, seed=7)
    x_mlp = torch.randn(16, 6)
    y_mlp = torch.cos(x_mlp[:, :1]) - 0.25 * x_mlp[:, 1:2]
    opt_mlp = torch.optim.Adam(mlp.parameters(), lr=0.05)

    mlp_start = float(((mlp(x_mlp) - y_mlp) ** 2).mean().item())
    for _ in range(8):
        opt_mlp.zero_grad()
        loss = ((mlp(x_mlp) - y_mlp) ** 2).mean()
        loss.backward()
        opt_mlp.step()
    mlp_end = float(((mlp(x_mlp) - y_mlp) ** 2).mean().item())
    print(f"[PyTorch] embed_quantum_layer MSE: {mlp_start:.4f} -> {mlp_end:.4f}")


def run_numpy_fallback() -> None:
    """NumPy forward pass when PyTorch is not installed."""
    rng = np.random.default_rng(42)
    cfg = suggest_config(in_features=8, out_features=4, latency_budget_ms=6.0)
    print(f"[NumPy Fallback] Recommended config: {cfg.summary()}")

    block = QuantumResidualBlock(8, capacity=cfg.capacity, seed=42)
    head = QuantumLinear(8, 4, capacity="small", residual=True, seed=42)
    x = rng.normal(size=(12, 8))
    out = head(block(x))
    print(f"[NumPy Fallback] Forward output shape: {out.shape}")


def run_tabular_regressor() -> None:
    """Standalone tabular regression in NumPy."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 4))
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1] - 0.2 * x[:, 2]

    reg = QuantumRegressor(in_features=4, capacity="small", epochs=25, lr=0.08, seed=0)
    reg.fit(x[:60], y[:60])
    r2 = reg.score(x[60:], y[60:])
    print(f"[NumPy] QuantumRegressor test R^2: {r2:.3f}")


def main() -> None:
    try:
        import torch  # noqa: F401

        run_pytorch_workflow()
    except ImportError:
        run_numpy_fallback()

    run_tabular_regressor()


if __name__ == "__main__":
    main()
