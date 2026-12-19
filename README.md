# OpenQML

[[https://img.shields.io/pypi/v/openqml.svg]](https://pypi.org/project/openqml/)
[[https://img.shields.io/pypi/pyversions/openqml.svg]](https://pypi.org/project/openqml/)
[[https://img.shields.io/badge/License-Apache_2.0-blue.svg]](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)

[Website](https://openqml.org/) · [10-Minute Guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) · [API](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) · [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples) · [Paper (PDF)](https://github.com/OpenQML-org/openqml/blob/main/docs/papers/OpenQMLHQQIDarXivEN.pdf)

OpenQML is a Python library for quantum-classical hybrid ML, quantum information geometry (`openqml.quantum_ai`), quantitative finance, and circuit interoperability across Qiskit, PennyLane, Cirq, and OpenQASM.

The core package runs on NumPy and SciPy with an optional C99 CPU extension and CUDA/Triton backends. You can drop quantum layers into PyTorch, JAX, or Flax models, run portfolio and tail-risk estimators directly on return matrices, or work with circuits, observables, channels, and gradients directly.

## Install

Requires Python 3.10+. No external quantum SDK or deep learning framework is needed for the core install.

```bash
python -m pip install -U openqml
```

Optional extras:

```bash
python -m pip install "openqml[torch]"      # PyTorch
python -m pip install "openqml[jax]"        # JAX
python -m pip install "openqml[flax]"       # JAX + Flax
python -m pip install "openqml[qiskit]"     # Qiskit (also: pennylane, cirq, qasm)
python -m pip install "openqml[gpu]"        # Triton CUDA (Linux x86-64)
python -m pip install "openqml[cuquantum]"  # NVIDIA cuQuantum (Linux)
python -m pip install "openqml[compute]"    # cotengra / autoray contraction paths
python -m pip install "openqml[all]"        # all integrations
```

Check your local setup and available backends:

```bash
python -m openqml doctor --table
```

## Quickstart

### PyTorch / JAX / Flax layers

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

Call `.as_jax()` for functional JAX `(params, apply_fn)`, `.as_flax()` for Flax Linen modules, or `embed_quantum_layer(mlp, ...)` to replace a linear layer in an existing PyTorch model.

### Tabular models and kernels

```python
import numpy as np
from openqml import QuantumClassifier, QuantumFeatureMap

rng = np.random.default_rng(42)
X = rng.normal(size=(400, 4))
y = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1.5).astype(int)

clf = QuantumClassifier(capacity="small", epochs=60, seed=42).fit(X[:300], y[:300])
print("Test accuracy:", clf.score(X[300:], y[300:]))

fmap = QuantumFeatureMap(out_features=6, capacity="small", seed=42)
K = fmap.kernel_matrix(X[300:], X[:300])
```

### Portfolio optimization and tail risk

```python
import numpy as np
from openqml import QuantPortfolioOptimizer, QuantRiskEstimator

rng = np.random.default_rng(123)
returns = rng.normal([0.0003, 0.0011, 0.0014, -0.0001], [0.014, 0.011, 0.012, 0.015], size=(120, 4))

opt = QuantPortfolioOptimizer(risk_aversion=1.0, max_weight=0.6, cardinality=2, seed=42)
alloc = opt.optimize(returns)
bt = opt.backtest(returns, rebalance_every=20, lookback=60)
print(f"Backtest Sharpe: {bt.sharpe:.3f}, Max Drawdown: {bt.max_drawdown:.3%}")

risk = QuantRiskEstimator(confidence=0.95, n_paths=1024, seed=42).estimate(returns @ alloc.weights)
print(f"95% VaR: {risk.var:.4f}, 95% CVaR: {risk.cvar:.4f}")
```

## Hybrid AI

OpenQML exposes parameterized quantum cells as standard differentiable modules. Inputs map to circuit parameters, observable expectations `f(x, theta) = <psi(x, theta)|O|psi(x, theta)>` produce real features, and gradients flow through both quantum and classical weights via PyTorch/JAX autodiff, reversible adjoint differentiation, or parameter-shift on external backends.

Included architectures cover QCNN (`SU(4)` filters and pooling), quantum linear and state attention, permutation-equivariant graph models, density-matrix recurrent/generative models, and Lindblad open-system layers, along with quantum natural-gradient utilities. Whether a hybrid layer helps over a purely classical network depends on the problem, encoding cost, and training budget.

Docs: [Models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md) · [Deep learning](https://github.com/OpenQML-org/OpenQML/blob/main/docs/deep-learning.md) · [Hybrid training](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md) · [Quantum geometry](https://github.com/OpenQML-org/OpenQML/blob/main/docs/native-geometry.md) · [Stateful & generative models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/frontier-models.md)

## Quantum AI (`openqml.quantum_ai`)

`openqml.quantum_ai` collects primitives for working directly with pure states, density matrices, CPTP channels, exact symmetric logarithmic derivative quantum Fisher information matrices (SLD-QFIMs), and Born-rule POVM measurements (`QuantumStateClassifier`, `CharacterQuantumEncoder`, `BornRulePOVMDecoder`).

Current research focuses on nullspace-projected quantum continual learning (**Q-FISH**), detailed in [*Stability–Plasticity Trade-offs and Lie-Algebraic Fisher-Rank Transitions in Nullspace-Projected Quantum Continual Learning*](https://github.com/OpenQML-org/openqml/blob/main/docs/papers/OpenQMLHQQIDarXivEN.pdf) (Dec 2026). In overparameterized `SU(2^n)` variational classifiers (`n = 3, 4` qubits, exact statevector simulation), single-task SLD-QFIM rank saturates at `P_c = dim su(2^n)` (e.g. `63` on 3-qubit `SU(8)`), opening an exact gauge-fiber nullspace of fraction `1 - P_c / P`. Q-FISH applies a Tikhonov-like spectral filter `P_null(F_cum; c) = gamma * (F_cum + gamma * I)^(-1)` (`gamma = c * lambda_max`) together with small state-fidelity and readout-probability anchors to counter second-order curvature drift off the frozen tangent space, holding backward forgetting to `-3.86%` BWT on 3-qubit Split-Fashion-MNIST and `-4.74%` BWT on 4-qubit `SU(16)`. These are 3-4 qubit classical statevector studies and make no claim of quantum advantage.

Docs: [Quantum AI](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md) · [Paper (PDF)](https://github.com/OpenQML-org/openqml/blob/main/docs/papers/OpenQMLHQQIDarXivEN.pdf)

## Quantitative Finance

The `finance` module combines conventional numerical solvers with circuit-based formulations where the structure fits:

- Portfolio allocation and rolling out-of-sample backtesting with turnover penalties, transaction costs, and slippage (`QuantPortfolioOptimizer`), plus Ising/QAOA formulations with cardinality-preserving mixers (`CardinalityProblem`, `CardinalityQAOAPlan`).
- Iterative quantum amplitude estimation (IQAE) for scenario expectations, VaR/CVaR tail risk, and derivative payoffs (`QuantRiskEstimator`, `QuantumTailRiskEstimator`, `PayoffOraclePlan`), as well as `QuantAlphaSignal` and plans for stochastic-volatility pricing, sensitivities, credit losses, and distributionally robust allocation.

Oracle-query scaling does not cover data loading or classical optimization overhead, so classical paths remain available and each result records the execution path actually used.

Docs: [Finance](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md)

## Circuit Interoperability

OpenQML uses a shared intermediate representation (IR) to translate circuits across **Qiskit**, **PennyLane**, **Cirq**, and **OpenQASM** without pairwise converters:

- `convert(source, target=...)` imports or exports circuits while preserving symbolic parameters, wire order, and measurements.
- `plan_conversion(source, target=...)` prepares topology and conversion plans once for reuse across parameter bindings.
- `diagnose(circuit, target)` and `interop_capabilities(target)` report target support for measurements, classical branches, and loops before conversion; unsupported constructs raise explicit diagnostics instead of silently dropping semantics.

Docs: [Interoperability](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md)

## Execution Engine

All modules run on the same backend layer (C99 CPU kernels, portable NumPy, and optional Triton CUDA or NVIDIA cuQuantum):

- **Dense statevector**: local-axis contractions for pure states ($O(2^n)$ memory).
- **Density matrix**: explicit mixed states, Kraus channels, resets, and measurements ($O(4^n)$ memory).
- **MPS / tensor networks**: exact ranks or error-bounded Schmidt truncation for structured circuits.
- **Sparse Pauli propagation**: backward Heisenberg-picture evolution for Clifford-heavy circuits.
- **Compiled tensor paths**: batched differentiable PyTorch and JAX execution with topology reuse and causal-cone reduction.

Docs: [Compute](https://github.com/OpenQML-org/OpenQML/blob/main/docs/compute.md) · [Runtime](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md)

## Links & License

- [10-Minute Guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md)
- [Python API](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md)
- [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples)
- [Contributing](https://github.com/OpenQML-org/OpenQML/blob/main/CONTRIBUTING.md)
- [Apache 2.0 License](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
