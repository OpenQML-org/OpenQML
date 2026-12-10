"""Quantitative finance example using return and factor arrays.

Covers:
  1. Constrained portfolio optimization (`QuantPortfolioOptimizer.optimize`)
  2. Rolling out-of-sample portfolio backtesting (`QuantPortfolioOptimizer.backtest`)
  3. Tail-risk estimation: VaR, CVaR, volatility, and tail ratio (`QuantRiskEstimator`)
  4. Nonlinear factor alpha modeling and Information Coefficient (`QuantAlphaSignal`)

Run:
    PYTHONPATH=src python3 examples/quant_zero_physics.py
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

from openqml import QuantAlphaSignal, QuantPortfolioOptimizer, QuantRiskEstimator


def main() -> None:
    rng = np.random.default_rng(42)

    # Simulated daily returns for 5 assets over 120 trading days
    asset_means = np.array([0.0003, 0.0010, 0.0014, 0.0007, -0.0002])
    asset_vols = np.array([0.014, 0.011, 0.012, 0.010, 0.016])
    returns = rng.normal(asset_means, asset_vols, size=(120, 5))

    # 1. Portfolio optimization with cardinality and max-weight constraints
    optimizer = QuantPortfolioOptimizer(
        risk_aversion=1.0,
        max_weight=0.5,
        turnover_penalty=0.01,
        cardinality=3,
        seed=42,
    )
    alloc = optimizer.optimize(returns)
    print(f"[Portfolio] {alloc.summary()}")
    print(f"[Portfolio] Weights: {np.round(alloc.weights, 4).tolist()}")

    # 2. Rolling out-of-sample backtest
    bt = optimizer.backtest(returns, rebalance_every=20, lookback=60)
    print(
        f"[Backtest] Cumulative={bt.cumulative_return:.3%}, "
        f"Sharpe={bt.sharpe:.3f}, MaxDD={bt.max_drawdown:.3%}, "
        f"AvgTurnover={bt.avg_turnover:.3f}"
    )

    # 3. Tail-risk snapshot on the optimized portfolio return stream
    port_returns = returns @ alloc.weights
    risk = QuantRiskEstimator(confidence=0.95, n_paths=1024, seed=42).estimate(port_returns)
    print(
        f"[Risk 95%] VaR={risk.var:.4f}, CVaR={risk.cvar:.4f}, "
        f"Vol={risk.volatility:.4f}, TailRatio={risk.tail_ratio:.3f}, "
        f"SE={risk.qmc_std_error:.5f}"
    )

    # 4. Bounded nonlinear alpha factor signal
    factors = rng.normal(0.0, 0.8, size=(90, 4))
    fwd_returns = 0.01 * np.tanh(factors[:, 0] * factors[:, 1]) + rng.normal(0.0, 0.002, size=90)
    alpha = QuantAlphaSignal(capacity="small", epochs=20, lr=0.08, seed=42)
    alpha.fit(factors[:65], fwd_returns[:65])
    oos_signals = alpha.predict(factors[65:])
    oos_ic = alpha.information_coefficient(factors[65:], fwd_returns[65:])
    print(
        f"[Alpha] Signal range=[{oos_signals.min():.3f}, {oos_signals.max():.3f}], "
        f"Out-of-sample IC={oos_ic:.3f}"
    )


if __name__ == "__main__":
    main()
