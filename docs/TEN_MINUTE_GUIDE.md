# Quickstart Guide


> **Scope Note**: Simulated small-qubit wrappers (`QuantumLinear`, `QuantumResidualBlock`, `HybridClassifier`, `HybridRegressor`) are retained as optional compatibility interfaces rather than drop-in replacements that outperform classical MLPs on CPU. For primary hybrid training with `torch.compile(fullgraph=True)`, AMP, and native JAX/XLA differentiation, use `UnifiedHybridLayer`, `TorchQuantumLayer`, `FlaxQuantumLayer`, `jax_quantum_apply`, and `CrossFrameworkQNode`.

This guide covers using OpenQML inside PyTorch, JAX, Flax, NumPy, and quantitative finance workflows with standard ML and finance arguments (`in_features`, `out_features`, `capacity`, `returns`, `fit`/`predict`/`optimize`).

## 1. Choose a Layer Capacity from a Latency Budget

`suggest_config` selects a capacity preset (`"small"`, `"medium"`, or `"expressive"`) from tensor dimensions and a target forward-pass latency:

```python
from openqml import suggest_config

cfg = suggest_config(in_features=16, out_features=16, latency_budget_ms=8.0)
print(cfg)  # AutoConfig(capacity='medium', in=16 -> out=16, hidden_dim=6, ...)
```

## 2. Use Layers in PyTorch, JAX, Flax, or NumPy

`QuantumLinear` and `QuantumResidualBlock` (aliased as `HybridLinear` and `HybridResidualBlock`, alongside multi-layer `HybridMLP`) take standard feature dimensions and expose `.to_torch()`, `.as_jax()`, and `.as_flax()` adapters as well as direct NumPy evaluation.

### PyTorch (`nn.Sequential`)

```python
import torch
import torch.nn as nn
from openqml import QuantumLinear, QuantumResidualBlock

model = nn.Sequential(
    nn.Linear(16, 8),
    QuantumResidualBlock(8, capacity="medium", seed=42).to_torch(),
    QuantumLinear(8, 2, capacity="small", seed=42).to_torch(),
)

x = torch.randn(16, 16)
logits = model(x)
logits.sum().backward()
```

### JAX and Flax

```python
import jax
import jax.numpy as jnp
from openqml import QuantumLinear, QuantumResidualBlock

# Functional JAX (params, apply_fn)
params, apply_fn = QuantumLinear(8, 4, capacity="small", seed=42).as_jax()
y = apply_fn(params, jnp.ones((8, 8)))

# Flax Linen module
block = QuantumResidualBlock(8, capacity="small", seed=42).as_flax()
variables = block.init(jax.random.PRNGKey(0), jnp.ones((4, 8)))
out = block.apply(variables, jnp.ones((4, 8)))
```

Note: for PyTorch-only code, `from openqml.quickstart import QuantumLinear, QuantumResidualBlock` returns `torch.nn.Module` instances directly without calling `.to_torch()`.

## 3. Replace a Linear Layer in an Existing PyTorch Model

`embed_quantum_layer` replaces a `nn.Linear` layer in place with a shape-preserving residual layer and copies the original linear weights onto the skip branch:

```python
import torch
import torch.nn as nn
from openqml import embed_quantum_layer

mlp = nn.Sequential(nn.Linear(12, 8), nn.ReLU(), nn.Linear(8, 4))

# Targets the second-to-last nn.Linear by default (or pass target_layer="0")
embed_quantum_layer(mlp, capacity="medium", residual=True, seed=42)

opt = torch.optim.Adam(mlp.parameters(), lr=1e-2)
```

## 4. Tabular Classification, Regression, and Feature Maps

Tabular workloads run directly on NumPy without PyTorch or JAX (`QuantumClassifier` and `QuantumRegressor` are also exported as `HybridClassifier` and `HybridRegressor`; `list_models()` and `create_model()` expose additional architectures such as `"moe_transformer"` and `"gnn"`):

```python
import numpy as np
from openqml import QuantumClassifier, QuantumRegressor, QuantumFeatureMap

rng = np.random.default_rng(42)
X = rng.normal(size=(80, 4))
y_cls = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1.5).astype(int)
y_reg = np.sin(X[:, 0]) + 0.3 * X[:, 1]

clf = QuantumClassifier(in_features=4, n_classes=2, capacity="small", epochs=20, seed=42)
clf.fit(X[:60], y_cls[:60])
print("Classification accuracy:", clf.score(X[60:], y_cls[60:]))

reg = QuantumRegressor(in_features=4, capacity="small", epochs=20, seed=42)
reg.fit(X[:60], y_reg[:60])
print("Regression R^2:", reg.score(X[60:], y_reg[60:]))

fmap = QuantumFeatureMap(in_features=4, out_features=6, capacity="small", seed=42)
Z = fmap.fit_transform(X[:20])
K = fmap.kernel_matrix(X[:20])  # (20, 20) cosine similarity kernel matrix
```

## 5. Quantitative Finance Interfaces

Pass historical return matrices `(T, N)` and factor matrices `(T, D)` directly, or call `optimize_cardinality_portfolio(returns, cardinality=2, max_weight=0.6, seed=42)` for a single cardinality-constrained solve:

```python
import numpy as np
from openqml import QuantPortfolioOptimizer, QuantRiskEstimator, QuantAlphaSignal

rng = np.random.default_rng(123)
returns = rng.normal([0.0003, 0.0011, 0.0014, -0.0001], [0.014, 0.011, 0.012, 0.015], size=(120, 4))

# 1) Portfolio optimization and rolling out-of-sample backtest
opt = QuantPortfolioOptimizer(risk_aversion=1.0, max_weight=0.6, cardinality=2, seed=42)
alloc = opt.optimize(returns)
bt = opt.backtest(returns, rebalance_every=20, lookback=60)
print(alloc.summary())
print(f"Backtest Sharpe: {bt.sharpe:.3f}, Max Drawdown: {bt.max_drawdown:.3%}")

# 2) Tail-risk estimation (VaR, CVaR, volatility, tail ratio)
risk = QuantRiskEstimator(confidence=0.95, n_paths=1024, seed=42).estimate(returns @ alloc.weights)
print(f"95% VaR: {risk.var:.4f}, 95% CVaR: {risk.cvar:.4f}")

# 3) Bounded nonlinear alpha signal in [-1, 1]
factors = rng.normal(0.0, 0.8, size=(80, 4))
fwd_ret = 0.01 * np.tanh(factors[:, 0] * factors[:, 1]) + rng.normal(0.0, 0.002, size=80)
alpha = QuantAlphaSignal(capacity="small", epochs=20, lr=0.08, seed=42).fit(factors[:60], fwd_ret[:60])
print(f"Out-of-sample IC: {alpha.information_coefficient(factors[60:], fwd_ret[60:]):.3f}")
```

## 6. Synthetic Sanity Check

`quick_benchmark` runs a small synthetic check on classification, regression, or portfolio allocation to verify an installation (not a general performance benchmark):

```python
from openqml import quick_benchmark

for task in ("classification", "regression", "portfolio"):
    print(quick_benchmark(task, seed=42))
```

## 7. CLI Checks and Example Scripts

Inspect the environment, run a smoke test, or run the engine benchmark from the CLI:

```sh
python -m openqml info --json
python -m openqml doctor --json
python -m openqml quickstart --json
python -m openqml benchmark --json
```

Run the standalone example scripts from a source checkout:

```sh
PYTHONPATH=src python3 examples/ten_minute_quickstart.py
PYTHONPATH=src python3 examples/pytorch_zero_physics.py
PYTHONPATH=src python3 examples/quant_zero_physics.py
```

## Advanced Documentation

For direct control over circuits, observables, custom ansatze, or SDK interoperability:

- [Deep Learning Layers and `HybridArchitecture`](deep-learning.md)
- [Differentiable Financial Solvers and Scenario Models](finance.md)
- [Cross-Framework Interoperability (Qiskit, PennyLane, Cirq, OpenQASM)](interoperability.md)
- [Full Python API Reference](api.md)
