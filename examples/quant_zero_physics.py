"""Allocate a portfolio, backtest it and estimate risk from a return matrix."""

import argparse
import json
from pathlib import Path

import numpy as np

from openqml import QuantPortfolioOptimizer, QuantRiskEstimator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("returns", help="NPY matrix of returns with one column per asset")
    parser.add_argument(
        "config", type=Path, help="JSON containing allocation, backtest and risk options"
    )
    args = parser.parse_args()
    returns = np.load(args.returns, allow_pickle=False)
    options = json.loads(args.config.read_text(encoding="utf-8"))
    optimizer = QuantPortfolioOptimizer(**options["allocation"])
    allocation = optimizer.optimize(returns)
    history = optimizer.backtest(returns, **options["backtest"])
    risk = QuantRiskEstimator(**options["risk"]).estimate(returns @ allocation.weights)
    print(allocation.summary())
    print("Weights", allocation.weights.tolist())
    print("Backtest Sharpe", history.sharpe, "Max drawdown", history.max_drawdown)
    print("VaR", risk.var, "CVaR", risk.cvar)


if __name__ == "__main__":
    main()
