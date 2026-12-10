"""Runnable quickstart covering four OpenQML workflows.

Run:
    PYTHONPATH=src python3 examples/ten_minute_quickstart.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

# Allow running directly from a source checkout without installation.
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import openqml
from openqml.quickstart import (
    QuantumResidualBlock,
    embed_quantum_layer,
    quick_benchmark,
    suggest_config,
)


def scenario_1_torch_sequential() -> None:
    """Use QuantumResidualBlock inside torch.nn.Sequential."""
    import torch
    import torch.nn as nn

    cfg = suggest_config(in_features=8, out_features=8, latency_budget_ms=6.0)
    print(f"[Scenario 1] {cfg.summary()}")

    model = nn.Sequential(
        nn.Linear(8, 8),
        QuantumResidualBlock(8, 8, capacity=cfg.capacity, seed=42),
        nn.Linear(8, 2),
    )
    x = torch.randn(4, 8)
    out = model(x)
    print(f"[Scenario 1] nn.Sequential output shape: {tuple(out.shape)}")


def scenario_2_embed_quantum_layer() -> None:
    """Replace a linear layer in an existing nn.Module in place and train with Adam."""
    import torch
    import torch.nn as nn

    class ClassicalMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(6, 12)
            self.act1 = nn.Tanh()
            self.fc2 = nn.Linear(12, 12)  # Second-to-last Linear (auto-targeted)
            self.act2 = nn.Tanh()
            self.head = nn.Linear(12, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.act1(self.fc1(x))
            h = self.act2(self.fc2(h))
            return self.head(h)

    torch.manual_seed(7)
    model = embed_quantum_layer(ClassicalMLP(), capacity="small", residual=True, seed=7)

    x = torch.randn(16, 6)
    y = torch.sin(x[:, :1]) + 0.3 * x[:, 1:2]
    opt = torch.optim.Adam(model.parameters(), lr=0.05)

    loss_before = float(((model(x) - y) ** 2).mean().item())
    for _ in range(8):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    loss_after = float(((model(x) - y) ** 2).mean().item())
    print(f"[Scenario 2] Adam loss: {loss_before:.4f} -> {loss_after:.4f}")


def scenario_3_sklearn_classifier() -> None:
    """Fit and evaluate QuantumClassifier on synthetic concentric data."""
    rng = np.random.default_rng(42)
    angles = rng.uniform(0.0, 2.0 * math.pi, size=100)
    y = (np.arange(100) >= 50).astype(int)
    radii = np.where(y == 1, 1.3, 0.45) + rng.normal(0.0, 0.1, size=100)
    x = np.column_stack([radii * np.cos(angles), radii * np.sin(angles), radii**2])
    perm = rng.permutation(100)
    x, y = x[perm], y[perm]

    clf = openqml.QuantumClassifier(
        in_features=3, n_classes=2, capacity="small", epochs=25, lr=0.08, seed=42
    )
    clf.fit(x[:70], y[:70])
    acc = clf.score(x[70:], y[70:])
    print(f"[Scenario 3] QuantumClassifier test accuracy: {acc:.3f}")


def scenario_4_quant_finance() -> None:
    """Run QuantPortfolioOptimizer and QuantAlphaSignal on synthetic returns."""
    rng = np.random.default_rng(123)
    returns = rng.normal([0.0003, 0.0011, 0.0014, -0.0001], [0.014, 0.011, 0.012, 0.015], size=(90, 4))
    optimizer = openqml.QuantPortfolioOptimizer(cardinality=2, max_weight=0.6, seed=42)
    alloc = optimizer.optimize(returns)
    print(f"[Scenario 4] QuantPortfolioOptimizer weights: {np.round(alloc.weights, 3).tolist()}")

    factors = rng.normal(0.0, 0.8, size=(80, 4))
    fwd_ret = 0.01 * np.tanh(factors[:, 0] * factors[:, 1]) + rng.normal(0.0, 0.002, size=80)
    alpha = openqml.QuantAlphaSignal(capacity="small", epochs=25, lr=0.08, seed=42).fit(
        factors[:60], fwd_ret[:60]
    )
    corr = alpha.information_coefficient(factors[60:], fwd_ret[60:])
    print(f"[Scenario 4] QuantAlphaSignal out-of-sample IC: {corr:.3f}")


def main() -> None:
    scenario_1_torch_sequential()
    scenario_2_embed_quantum_layer()
    scenario_3_sklearn_classifier()
    scenario_4_quant_finance()
    print(quick_benchmark("classification", seed=42))


if __name__ == "__main__":
    main()
