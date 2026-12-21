"""Build transient arrays for exercising the example command lines."""

import json

import numpy as np


def example_args(name, tmp_path):
    rng = np.random.default_rng(87)
    x = rng.normal(size=(36, 3))
    if name == "quant_zero_physics.py":
        matrix, cfg = tmp_path / "returns.npy", tmp_path / "options.json"
        np.save(matrix, x / 100)
        cfg.write_text(
            json.dumps(
                {
                    "allocation": dict(
                        risk_aversion=1, min_weight=0, max_weight=1, turnover_penalty=0
                    ),
                    "risk": dict(confidence=0.93, n_paths=128, seed=87),
                    "backtest": dict(
                        lookback=15,
                        rebalance_every=6,
                        periods_per_year=52,
                        slippage_bps=0,
                        transaction_cost_bps=1,
                        risk_free_rate=0,
                    ),
                }
            ),
            encoding="utf-8",
        )
        return [str(matrix), str(cfg)]
    if name in ("ten_minute_quickstart.py", "pytorch_zero_physics.py"):
        data = tmp_path / "observations.npz"
        np.savez(data, features=x, forward_returns=x[:, 1] / 100, labels=(x[:, 0] > 0).astype(int))
        split = ["--split", "27"] if name == "ten_minute_quickstart.py" else []
        return [str(data), "--epochs", "2", "--lr", ".02", "--seed", "87", *split]
    return []
