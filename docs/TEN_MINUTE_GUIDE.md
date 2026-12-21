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
import openqml as oq


def train_prototypes(
    inputs,
    labels,
    query,
    *,
    qubits,
    layers,
    order,
    epochs,
    lr,
    repulsion,
    decay,
    seed=None,
    memory_mb=None,
):
    config = oq.NativeQuantumAIConfig(
        num_qubits=qubits,
        encoding_layers=layers,
        born_order=order,
        max_memory_mb=memory_mb,
    )
    model = oq.NativeQuantumStateAI(config)
    report = model.fit(
        inputs,
        labels,
        epochs=epochs,
        learning_rate=lr,
        repulsion_scale=repulsion,
        lr_decay=decay,
        seed=seed,
    )
    return model, report, model.ask(query)
```

Other core entry points in `openqml.quantumai`:

- **`QuantumStateTransducer`**: learns paired string transformations with shared amplitudes.
- **`QuantumStateSequenceAI`**: models full UTF-8 output sequences from text or vector inputs. See the [training guide](quantum-ai.md#string-transduction-quantumstatetransducer) for state representations and checkpoint formats.
- **`QuantumStateClassifier`**: classifies labeled statevectors or density matrices via `oq.QuantumStateClassifier().fit(X, y)`. With a parameterized circuit, each row of `X` provides one set of angles. See the [classification example](quantum-ai.md#state-classification-and-noisy-channel-readout).
- **`QuantumOmegaClosedLoop`**: selects C99 on native CPU builds and NumPy on portable builds. Run the full suite with a text file and explicit seed:

```sh
python examples/demo_quantum_omega_closedloop.py "$DATA" --states "$STATES" --seed "$SEED"
```

See the [study guide](quantum-ai.md#closed-loop-studies-and-error-correcting-codes) for input formatting.

## Neural network layers

`QuantumLinear` projects input features to a new output width. `QuantumResidualBlock` keeps the input width unchanged with a residual connection. Both layers operate on the last feature axis so an input shaped `(B, C)` becomes `(B, out_features)` under `QuantumLinear`.

Each layer works on NumPy arrays directly and exports to deep learning frameworks:

- `.to_torch()` returns a PyTorch `nn.Module`.
- `.as_jax()` returns a `(params, apply_fn)` pair for functional JAX.
- `.as_flax()` returns a Flax Linen module.

### PyTorch (`nn.Sequential`)

```python
from torch import nn
from openqml import QuantumLinear, QuantumResidualBlock


def build_model(features, *, outputs, seed=None):
    width = features.shape[-1]
    return nn.Sequential(
        QuantumResidualBlock(width, seed=seed).to_torch(),
        QuantumLinear(width, outputs, seed=seed).to_torch(),
    )
```

For PyTorch-only codebases, import constructors from `openqml.quickstart` to instantiate `torch.nn.Module` objects directly.

### JAX and Flax

```python
from openqml import QuantumLinear, QuantumResidualBlock


def apply_layers(x, key, *, outputs, seed=None):
    width = x.shape[-1]
    params, apply = QuantumLinear(width, outputs, seed=seed).as_jax()
    block = QuantumResidualBlock(width, seed=seed).as_flax()
    variables = block.init(key, x)
    return apply(params, block.apply(variables, x))
```

### Circuit dimensions

Pass `circuit_shape=(width, depth)` explicitly to fix the circuit size. Omit it to infer dimensions from the input width. `suggest_config(in_features, out_features)` sets the width from the bit length of the feature count and picks a binary reduction depth of at least one. Measure execution time on your target device before scaling up.

### Replace a linear layer in PyTorch

`embed_quantum_layer` swaps an existing `nn.Linear` layer in place while preserving its input and output dimensions. When `residual=True`, it copies the original linear weights into the shortcut path.

```python
from openqml import embed_quantum_layer


def replace_layer(model, name, *, seed=None):
    return embed_quantum_layer(model, target_layer=name, seed=seed)
```

## Tabular estimators and feature maps

Use `QuantumClassifier` for integer class labels and `QuantumRegressor` for continuous targets. Both infer feature width from the training data. The classifier also infers the label set automatically.

```python
from openqml import QuantumClassifier, QuantumFeatureMap, QuantumRegressor


def fit_table(train_x, labels, values, test_x, *, epochs, lr, width, seed=None):
    settings = dict(epochs=epochs, lr=lr, seed=seed)
    clf = QuantumClassifier(**settings).fit(train_x, labels)
    reg = QuantumRegressor(**settings).fit(train_x, values)
    fmap = QuantumFeatureMap(out_features=width, seed=seed).fit(train_x)
    return clf, reg, fmap.kernel_matrix(test_x, train_x)
```

`QuantumFeatureMap` learns its input scaling on the training rows. Each row of `K` stores cosine similarities between one test embedding and the training embeddings. Inspect `clf.loss_history_` or `reg.loss_history_` after fitting to review epoch losses.

## Portfolio allocation and risk estimation

Pass return matrices with observations along rows and assets along columns. `QuantPortfolioOptimizer` computes allocations and runs rolling out-of-sample backtests. `QuantRiskEstimator` estimates value at risk and expected shortfall on a portfolio return series. `QuantAlphaSignal` fits a bounded nonlinear signal from a factor matrix and forward returns.

Inspect `alloc.mode_used` and `risk.execution_path` to see which solver path ran.

```python
from openqml import QuantPortfolioOptimizer, QuantRiskEstimator


def assess(returns, *, allocation, backtest, risk):
    optimizer = QuantPortfolioOptimizer(**allocation)
    portfolio = optimizer.optimize(returns)
    history = optimizer.backtest(returns, **backtest)
    tail = QuantRiskEstimator(**risk).estimate(returns @ portfolio.weights)
    return portfolio, history, tail
```

## Example scripts

From a source checkout, pass an NPZ archive with a two-dimensional `features` matrix and one-dimensional `labels` and `forward_returns` arrays. The split is the number of training rows. The PyTorch example uses the NumPy regressor if PyTorch is unavailable.

```sh
python examples/ten_minute_quickstart.py "$DATA" --split "$TRAIN_ROWS" --epochs "$EPOCHS" --lr "$LR"
python examples/pytorch_zero_physics.py "$DATA" --epochs "$EPOCHS" --lr "$LR"
python examples/quant_zero_physics.py "$RETURNS" "$OPTIONS"
```

The portfolio script reads an NPY return matrix and a JSON object with three sections. Set `risk_aversion`, `min_weight`, `max_weight` and `turnover_penalty` under `allocation`. Supply `lookback`, `rebalance_every`, `transaction_cost_bps`, `slippage_bps`, `risk_free_rate` and `periods_per_year` under `backtest`. Put `confidence` and `n_paths` under `risk`.

## Further reading

- [Quantum AI guide and HQ-QID backends](quantum-ai.md)
- [Hybrid training guide](hybrid-training.md)
- [Deep learning with `HybridArchitecture`](deep-learning.md)
- [Quantitative finance guide](finance.md)
- [Cross-framework interoperability](interoperability.md)
- [Simulators and runtime scheduling](runtime.md)
- [Python API reference](api.md)
