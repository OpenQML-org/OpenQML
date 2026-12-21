# Getting started with OpenQML

OpenQML covers native quantum state learning alongside hybrid neural networks and quantitative finance. You can start directly from arrays or tensors without writing low-level circuits. When you need circuit control, you can construct circuits in OpenQML or import them from external quantum SDKs.

This guide walks through installation and the core workflows across the library.

## Installation

OpenQML requires Python 3.10 or later. Install the package extra that matches your workflow:

| Workflow | Command |
| --- | --- |
| Core (Quantum AI and NumPy layers plus finance tools) | `python -m pip install -U openqml` |
| PyTorch integration | `python -m pip install -U 'openqml[torch]'` |
| JAX integration | `python -m pip install -U 'openqml[jax]'` |
| Flax integration | `python -m pip install -U 'openqml[flax]'` |
| HQ-QID on a supported CUDA GPU | `python -m pip install -U 'openqml[gpu]'` |

Prebuilt release wheels bundle the C99 CPU kernels. Source builds compile the same extension when a C compiler is present and fall back to NumPy and SciPy otherwise. Pass `--only-binary=openqml` to require a precompiled wheel.

Verify your installation from the command line:

```sh
python -m openqml doctor --table
python -m openqml doctor --check-imports
```

For external quantum SDK installation options, see [cross-framework quantum programming](interoperability.md).

## Quantum AI (`openqml.quantumai`)

OpenQML provides native quantum state learners that train and infer directly in tensor-network or Hilbert-space representations.

```python
from openqml.quantumai import NativeQuantumAIConfig, NativeQuantumStateAI

cfg = NativeQuantumAIConfig(num_qubits=4, max_bond_dim=4)
model = NativeQuantumStateAI(cfg).fit(
    ["quantum state", "density matrix", "classical tree", "linear model"],
    ["quantum", "quantum", "classical", "classical"],
)

pred = model.predict("quantum density")
print(pred.predicted_label, pred.probabilities)
```

Other core entry points in `openqml.quantumai`:

- **`QuantumStateTransducer`**: learns paired string transformations with shared amplitudes.
- **`QuantumStateSequenceAI`**: models full UTF-8 output sequences from text or vector inputs. See the [training guide](quantum-ai.md#shared-state-transducer) for state representations and checkpoint formats.
- **`QuantumStateClassifier`**: classifies labeled statevectors or density matrices via `oq.QuantumStateClassifier().fit(X, y)`. With a parameterized circuit, each row of `X` provides one set of angles. See the [classification example](quantum-ai.md#classify-your-own-data).
- **`QuantumOmegaClosedLoop`**: selects C99 on native CPU builds and NumPy on portable builds. Run the full suite with a text file and explicit seed:

```sh
python examples/demo_quantum_omega_closedloop.py "$DATA" --seed "$SEED"
```

See the [study guide](quantum-ai.md#hq-qid-closed-loop-studies) for input formatting.

## Neural network layers

`QuantumLinear` projects input features to a new output width. `QuantumResidualBlock` keeps the input width unchanged with a residual connection. Both layers operate on the last feature axis so an input shaped `(B, C)` becomes `(B, out_features)` under `QuantumLinear`.

Each layer works on NumPy arrays directly and exports to deep learning frameworks:

- `.to_torch()` returns a PyTorch `nn.Module`.
- `.as_jax()` returns a `(params, apply_fn)` pair for functional JAX.
- `.as_flax()` returns a Flax Linen module.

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

For PyTorch-only codebases, import constructors from `openqml.quickstart` to instantiate `torch.nn.Module` objects directly.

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

### Circuit dimensions

Pass `circuit_shape=(width, depth)` explicitly to fix the circuit size. Omit it to infer dimensions from the input width. `suggest_config(in_features, out_features)` sets the width from the bit length of the feature count and picks a binary reduction depth of at least one. Measure execution time on your target device before scaling up.

### Replace a linear layer in PyTorch

`embed_quantum_layer` swaps an existing `nn.Linear` layer in place while preserving its input and output dimensions. When `residual=True`, it copies the original linear weights into the shortcut path.

```python
import torch
import torch.nn as nn
from openqml import embed_quantum_layer

mlp = nn.Sequential(nn.Linear(12, 8), nn.ReLU(), nn.Linear(8, 4))

# Targets the second-to-last nn.Linear by default (or pass target_layer="0")
embed_quantum_layer(mlp, circuit_shape=(6, 2), residual=True, seed=42)

opt = torch.optim.Adam(mlp.parameters(), lr=1e-2)
```

## Tabular estimators and feature maps

Use `QuantumClassifier` for integer class labels and `QuantumRegressor` for continuous targets. Both infer feature width from the training data. The classifier also infers the label set automatically.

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

`QuantumFeatureMap` learns its input scaling on the training rows. Each row of `K` stores cosine similarities between one test embedding and the 300 training embeddings. Inspect `clf.loss_history_` or `reg.loss_history_` after fitting to review epoch losses.

## Portfolio allocation and risk estimation

Pass return matrices with observations along rows and assets along columns. `QuantPortfolioOptimizer` computes allocations and runs rolling out-of-sample backtests. `QuantRiskEstimator` estimates value at risk and expected shortfall on a portfolio return series. `QuantAlphaSignal` fits a bounded nonlinear signal from a factor matrix and forward returns.

Inspect `alloc.mode_used` and `risk.execution_path` to see which solver path ran.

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

# 2) Tail-risk estimation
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

Run these scripts from the root of a source checkout. All three run on the base installation. When PyTorch is installed, the first two also train layers inside a PyTorch model.

```sh
python -m pip install -e .
python examples/ten_minute_quickstart.py
python examples/pytorch_zero_physics.py
python examples/quant_zero_physics.py
```

## Further reading

- [Quantum AI guide and HQ-QID backends](quantum-ai.md)
- [Hybrid training guide](hybrid-training.md)
- [Deep learning with `HybridArchitecture`](deep-learning.md)
- [Quantitative finance guide](finance.md)
- [Cross-framework interoperability](interoperability.md)
- [Simulators and runtime scheduling](runtime.md)
- [Python API reference](api.md)
