# Getting started with OpenQML

Start with the layer and estimator interfaces if you have a model or a table of
features. For portfolio research, start with an array of asset returns. For
circuit work, use the shared IR or pass a supported SDK circuit to `convert`.
The quantum AI research APIs work with simulated states, channels, and readouts.

![OpenQML project map linking models, quantum AI, finance, and circuit programming to their package namespaces](images/openqml-map.png)

## Installation

Use Python 3.10 or later. Choose the installation that matches your workflow.

| Workflow | Command |
| --- | --- |
| NumPy layers, tabular estimators, or portfolio tools | `python -m pip install -U openqml` |
| PyTorch layers | `python -m pip install -U 'openqml[torch]'` |
| JAX layers | `python -m pip install -U 'openqml[jax]'` |
| Flax layers | `python -m pip install -U 'openqml[flax]'` |
| Quantum AI research APIs from this checkout | `python -m pip install -e '.[quantum-ai]'` |

Run `python -m openqml doctor` to check your installation. For circuit imports
and exports, see [cross-framework quantum programming](interoperability.md).

## Explore the quantum AI research APIs

Run `python examples/demo_hqqid_v21_omega_closedloop.py` from the repository
root to inspect channel fidelity, continual-learning accuracy, active-learning
metrics, and the associative-memory readout. The script uses NumPy on a CPU.
[HQ-QID v21 and its report](quantum-ai.md#hq-qid-v21)

## Use layers in PyTorch, JAX, Flax, or NumPy

`QuantumLinear` maps input features to an output dimension. Use
`QuantumResidualBlock` for a residual layer with the same input and output
dimension. Both can evaluate NumPy arrays directly. Their `.to_torch()`,
`.as_jax()`, and `.as_flax()` methods return the corresponding framework
interfaces.

![Model features pass through a hybrid layer to a model output, with gradients returned through the framework training step](images/hybrid-training.png)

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

For PyTorch-only code, import the constructors from `openqml.quickstart` to
get `torch.nn.Module` instances directly.

### Choose a capacity preset

Use `capacity="small"`, `"medium"`, or `"expressive"` to set the size of the
layer. If you have a latency target, `suggest_config(in_features=16,
out_features=16, latency_budget_ms=8.0)` recommends a preset using a fixed
cost estimate. Measure latency on your own device if it matters to your model.

## Replace a linear layer in an existing PyTorch model

`embed_quantum_layer` preserves the input and output dimensions of an `nn.Linear`
layer. When `residual=True`, it copies the original weights to the shortcut.

```python
import torch
import torch.nn as nn
from openqml import embed_quantum_layer

mlp = nn.Sequential(nn.Linear(12, 8), nn.ReLU(), nn.Linear(8, 4))

# Targets the second-to-last nn.Linear by default (or pass target_layer="0")
embed_quantum_layer(mlp, capacity="medium", residual=True, seed=42)

opt = torch.optim.Adam(mlp.parameters(), lr=1e-2)
```

## Fit a classifier, regressor, or feature map

Use `QuantumClassifier` for integer labels and `QuantumRegressor` for continuous
targets. Both infer the input width from the training data. The classifier
also learns the label set. This example trains on 300 rows and holds out
100 rows for scoring.

```python
import numpy as np
from openqml import QuantumClassifier, QuantumRegressor, QuantumFeatureMap

rng = np.random.default_rng(42)
X = rng.normal(size=(400, 4))
y_cls = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1.5).astype(int)
y_reg = np.sin(X[:, 0]) + 0.3 * X[:, 1]
X_train, X_test = X[:300], X[300:]

clf = QuantumClassifier(capacity="small", epochs=60, seed=42)
clf.fit(X_train, y_cls[:300])
print("Classification accuracy:", clf.score(X_test, y_cls[300:]))

reg = QuantumRegressor(capacity="small", epochs=60, seed=42)
reg.fit(X_train, y_reg[:300])
print("Regression R^2:", reg.score(X_test, y_reg[300:]))

fmap = QuantumFeatureMap(out_features=6, capacity="small", seed=42)
Z_train = fmap.fit_transform(X_train)
Z_test = fmap.transform(X_test)
K = fmap.kernel_matrix(X_test, X_train)
```

The feature map learns its scaling from the training rows. Each row of
`K` contains the cosine similarities between one test embedding and the
300 training embeddings. To inspect training progress, read
`clf.loss_history_` or `reg.loss_history_` after fitting.

## Allocate a portfolio and estimate risk

Put return observations in rows and assets in columns. `QuantPortfolioOptimizer`
returns portfolio weights and can evaluate them in a rolling backtest. Pass a
portfolio return series to `QuantRiskEstimator` to estimate value at risk and
expected shortfall. `QuantAlphaSignal` takes a separate matrix of factor values
and a vector of forward returns.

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
alpha = QuantAlphaSignal(capacity="small", epochs=20, lr=0.08, seed=42).fit(
    factors[:60], fwd_ret[:60]
)
print(f"Out-of-sample IC: {alpha.information_coefficient(factors[60:], fwd_ret[60:]):.3f}")
```

## Example scripts

Run these commands from the root of a source checkout. All three scripts work
with the base installation. If PyTorch is installed, the first two also show
how to train layers inside a PyTorch model.

```sh
python -m pip install -e .
python examples/ten_minute_quickstart.py
python examples/pytorch_zero_physics.py
python examples/quant_zero_physics.py
```

## Further reading

- [Train hybrid layers with PyTorch, JAX, or Flax](hybrid-training.md)
- [Build a model with `HybridArchitecture`](deep-learning.md)
- [Portfolio allocation, pricing, and risk](finance.md)
- [Python API reference](api.md)
