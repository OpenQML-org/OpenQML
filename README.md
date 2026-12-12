# OpenQML

OpenQML is a Python library for quantum simulation, hybrid training, and quantum
programming across frameworks.

- **Quantum–classical AI.** Train circuit and classical model parameters together
  in PyTorch, JAX, or Flax. Use dense or matrix-product simulation according to
  the circuit's width, entanglement, and accuracy requirements. MPS layers support
  directional derivatives and curvature calculations in PyTorch and JAX.
- **Quantum–classical quantitative finance.** Encode discrete distributions and
  bounded payoffs for amplitude estimation, or build Ising costs for portfolio
  selection under cardinality constraints. The finance API reports which solver
  path it used and exposes query counts separately from simulation time. The pricing
  modules include Heston COS, SABR and SSVI calibration, and barrier-option solvers.
- **Cross-framework quantum programming.** Use a shared circuit IR with Qiskit,
  PennyLane, Cirq, and OpenQASM. Target capability diagnostics describe how each
  representation handles gates, measurement, and control flow. Verification tools
  check states, gradients, and hardware routing for supported circuits.

OpenQML includes a C99 CPU extension and optional Triton CUDA kernels. The runtime
guides describe the statevector, tensor-network, and differentiable execution paths,
including MPS overlaps and observables, QAOA gradients, and Walsh–Hadamard transforms.

## Install

OpenQML requires Python 3.10 or later.

```sh
python -m pip install openqml
```

The core package depends only on `numpy`, `packaging`, and `psutil`. Optional extras:

- Training frameworks: `openqml[torch]`, `openqml[jax]`, `openqml[flax]`
- Finance calibration and solvers that use SciPy: `openqml[finance]`
- Quantum SDK interoperability: `openqml[qiskit]`, `openqml[cirq]`, `openqml[pennylane]`
- GPU backends: `openqml[gpu]` (PyTorch + Triton CUDA on Linux x86-64), `openqml[cuquantum]` / `openqml[cuquantum-cu13]` (CUDA 12/13 on Linux x86-64 or ARM64)
- Stabilizer and chemistry interop: `openqml[stim]`, `openqml[openfermion]`

Check your environment and default backend from the CLI (each command supports `--json`):

```sh
python -m openqml info --json
python -m openqml doctor --json
python -m openqml quickstart --json
python -m openqml benchmark --json
```

## Quickstart

### Statevectors and gradients

```python
import openqml as oq

theta = oq.Parameter("theta")
circuit = oq.Circuit(4).ry(theta, 0).cx(0, 1).cx(1, 2).cx(2, 3)
val = oq.expectation(circuit, oq.PauliString("ZZZZ"), {"theta": 0.4})
grad = oq.adjoint_vjp(circuit, [oq.PauliString("ZZZZ")], {"theta": 0.4}, [[1.0]])
```

For low-entanglement circuits, MPS workflows can control memory through the bond
dimension and discarded-weight limit. See the hybrid training guide for the
PyTorch and JAX interfaces.

### Portfolio allocation and risk

Pass a matrix of asset returns with shape `(time, assets)`. Continuous allocation
uses a classical solver. The cardinality solver can use a circuit-based search
and check the resulting candidate against classical solvers. Backtests account
for position drift and trading costs.

```python
import numpy as np
from openqml import QuantPortfolioOptimizer, QuantRiskEstimator

rng = np.random.default_rng(42)
returns = rng.normal([0.0004, 0.0010, 0.0013, -0.0001], [0.014, 0.011, 0.012, 0.016], size=(120, 4))

# Constrained portfolio optimization and net-of-cost rolling backtest
optimizer = QuantPortfolioOptimizer(risk_aversion=1.0, max_weight=0.5, cardinality=2, seed=42)
alloc = optimizer.optimize(returns)
bt = optimizer.backtest(returns, rebalance_every=20, lookback=60, transaction_cost_bps=10.0)
print(
    f"Net Return: {bt.cumulative_return:.2%}, Gross: {bt.gross_cumulative_return:.2%}, TC: {bt.total_transaction_costs:.2%}"
)

# Classical-first Sobol QMC tail-risk snapshot (opt-in method="iqae_simulation" available)
risk = QuantRiskEstimator(confidence=0.95, n_paths=1024, seed=42).estimate(returns @ alloc.weights)
```

### Cross-framework conversion

Inspect target expressiveness limits before converting via `interop_capabilities()` and `diagnose()`:

```python
import openqml as oq

caps = oq.interop_capabilities("pennylane")
print(caps.is_lossless_universal_compiler, caps.limitations)

theta = oq.Parameter("theta")
circuit = oq.Circuit(2).ry(theta, 0).cx(0, 1)
qasm3 = oq.convert(circuit.bind({"theta": 0.4}), target="openqasm3").value
```

## Runnable Examples

Run from a source checkout:

| Example | Focus | Command |
| --- | --- | --- |
| [`examples/ten_minute_quickstart.py`](examples/ten_minute_quickstart.py) | Core engine, finance solvers, and quick checks | `python examples/ten_minute_quickstart.py` |
| [`examples/pytorch_zero_physics.py`](examples/pytorch_zero_physics.py) | PyTorch hybrid layer training with NumPy fallback | `python examples/pytorch_zero_physics.py` |
| [`examples/quant_zero_physics.py`](examples/quant_zero_physics.py) | Portfolio optimization, net-of-cost backtesting, and VaR/CVaR | `python examples/quant_zero_physics.py` |


## Guides and Reference

- [Quickstart Guide](docs/TEN_MINUTE_GUIDE.md)
- [Deep Learning Layers and Hybrid Networks](docs/deep-learning.md)
- [Quantitative Finance](docs/finance.md)
- [Models and Estimators](docs/models.md)
- [Stateful and Generative Models](docs/frontier-models.md)
- [Hybrid Training (PyTorch, JAX, Flax, AMP)](docs/hybrid-training.md)
- [Native Quantum Geometry and Natural Gradient](docs/native-geometry.md)
- [Cross-Framework Interoperability (Qiskit, PennyLane, Cirq, OpenQASM)](docs/interoperability.md)
- [Shared Compute Kernel and Compilation](docs/compute.md)
- [Backends, GPU, and Tensor Networks](docs/runtime.md)

[API Reference](docs/api.md) | [Changelog](CHANGELOG.md) | [Contributing](CONTRIBUTING.md) | [Apache-2.0](LICENSE)
