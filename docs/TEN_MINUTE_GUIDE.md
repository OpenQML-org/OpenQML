# Getting started with OpenQML

OpenQML works at two levels. For machine learning and finance, you can start
with arrays or tensors and use the model or portfolio interfaces directly.
For quantum programs, you can build a circuit or import one from another
SDK, then choose the output and execution path. The quantum AI research
interfaces are available alongside these workflows: use your own labeled
states with the classifier or explore the HQ-QID components independently.

This guide leads from installation to the four main areas of the library.
Each section links to the relevant reference for model configuration, circuit
semantics, resource limits and backend options.

## Installation

Use Python 3.10 or later. Choose the installation that matches your workflow.

| Workflow | Command |
| --- | --- |
| Quantum AI, NumPy layers, tabular estimators, or portfolio tools | `python -m pip install -U openqml` |
| PyTorch layers | `python -m pip install -U 'openqml[torch]'` |
| JAX layers | `python -m pip install -U 'openqml[jax]'` |
| Flax layers | `python -m pip install -U 'openqml[flax]'` |
| HQ-QID on a supported CUDA device | `python -m pip install -U 'openqml[gpu]'` |

Supported release wheels include the C99 CPU kernels. Source installations
attempt the same extension and can fall back to NumPy/SciPy if the compiler
is unavailable. Use `--only-binary=openqml` to require a precompiled wheel.

Run `python -m openqml doctor --table` to check your installation. Use
`python -m openqml doctor --check-imports` to test imports, including SciPy.
For SDK-specific installation commands, see
[cross-framework quantum programming](interoperability.md).

## Explore the quantum AI research APIs

For string transformations, train `QuantumStateTransducer` on paired strings.
For whole UTF-8 outputs from text or vectors, use `QuantumStateSequenceAI`.
The [training guide](quantum-ai.md#shared-state-transducer) explains their
state representations, measurement and checkpoint formats.

To classify data, pass labeled statevectors or density matrices to
`oq.QuantumStateClassifier().fit(X, y)`. With a parameterized circuit, each
row of `X` supplies one set of angles. See the [example](quantum-ai.md#classify-your-own-data).

`QuantumOmegaClosedLoop()` selects C99 on a native CPU build and NumPy on a
portable build. To run all studies, provide a text study file and seed with
`python examples/demo_quantum_omega_closedloop.py "$DATA" --seed "$SEED"`.
The [study guide](quantum-ai.md#hq-qid-closed-loop-studies) describes the input.

## Use layers in PyTorch, JAX, Flax, or NumPy

`QuantumLinear` maps input features to an output dimension. Use
`QuantumResidualBlock` for a residual layer with the same input and output
dimension. Both can evaluate NumPy arrays directly. Their `.to_torch()`,
`.as_jax()`, and `.as_flax()` methods return the corresponding framework
interfaces. Input features go on the last axis, so a batch shaped `(B, C)`
becomes `(B, out_features)` with `QuantumLinear`.

### PyTorch (`nn.Sequential`)

```python
import torch
import torch.nn as nn
from openqml import QuantumLinear, QuantumResidualBlock

model = nn.Sequential(
    nn.Linear(16, 8),
    QuantumResidualBlock(8, circuit_shape=(6, 2), seed=42).to_torch(),
    QuantumLinear(8, 2, circuit_shape=(4, 1), seed=42).to_torch(),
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
params, apply_fn = QuantumLinear(8, 4, circuit_shape=(4, 1), seed=42).as_jax()
y = apply_fn(params, jnp.ones((8, 8)))

# Flax Linen module
block = QuantumResidualBlock(8, circuit_shape=(4, 1), seed=42).as_flax()
variables = block.init(jax.random.PRNGKey(0), jnp.ones((4, 8)))
out = block.apply(variables, jnp.ones((4, 8)))
```

For PyTorch-only code, import the constructors from `openqml.quickstart` to
get `torch.nn.Module` instances directly.

### Choose circuit dimensions

Pass `circuit_shape=(width, depth)` or omit it to infer dimensions from the
input. `suggest_config(in_features, out_features)` uses the bit length of
the feature count for width and a binary reduction depth, at least one.
Measure execution time on your own device.

## Replace a linear layer in an existing PyTorch model

`embed_quantum_layer` preserves the input and output dimensions of an `nn.Linear`
layer. When `residual=True`, it copies the original weights to the shortcut.

```python
import torch
import torch.nn as nn
from openqml import embed_quantum_layer

mlp = nn.Sequential(nn.Linear(12, 8), nn.ReLU(), nn.Linear(8, 4))

# Targets the second-to-last nn.Linear by default (or pass target_layer="0")
embed_quantum_layer(mlp, circuit_shape=(6, 2), residual=True, seed=42)

opt = torch.optim.Adam(mlp.parameters(), lr=1e-2)
```

## Fit a classifier, regressor, or feature map

Use `QuantumClassifier` for integer class labels and `QuantumRegressor` for
continuous targets. Both infer feature width from the training data. The
classifier also learns the label set. This example fits on 300 rows and scores
the models on the remaining 100 rows.

```python
import numpy as np
from openqml import QuantumClassifier, QuantumRegressor, QuantumFeatureMap

rng = np.random.default_rng(42)
X = rng.normal(size=(400, 4))
y_cls = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1.5).astype(int)
y_reg = np.sin(X[:, 0]) + 0.3 * X[:, 1]
X_train, X_test = X[:300], X[300:]

clf = QuantumClassifier(circuit_shape=(4, 1), epochs=60, seed=42)
clf.fit(X_train, y_cls[:300])
print("Classification accuracy:", clf.score(X_test, y_cls[300:]))

reg = QuantumRegressor(circuit_shape=(4, 1), epochs=60, seed=42)
reg.fit(X_train, y_reg[:300])
print("Regression R^2:", reg.score(X_test, y_reg[300:]))

fmap = QuantumFeatureMap(out_features=6, circuit_shape=(4, 1), seed=42)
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
and a vector of forward returns. The example uses simulated returns. Use
`alloc.mode_used` and `risk.execution_path` to inspect the methods selected.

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
alpha = QuantAlphaSignal(circuit_shape=(4, 1), epochs=20, lr=0.08, seed=42).fit(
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
- [Read the HQ-QID report and select a backend](quantum-ai.md)
- [Portfolio allocation, pricing, and risk](finance.md)
- [Convert circuits and check target compatibility](interoperability.md)
- [Choose a simulator and readout](runtime.md)
- [Python API reference](api.md)
