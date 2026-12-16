# OpenQML

[Documentation](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) · [PyPI](https://pypi.org/project/openqml/) · [Website](https://openqml.org/)

OpenQML is an open-source Python library for hybrid machine learning,
quantitative finance, and cross-framework circuit programming. Add a trainable
layer to an existing network, work with portfolio returns, or move circuits
between quantum SDKs. The higher-level interfaces take NumPy arrays and
framework tensors. Circuit builders and execution plans are available when you
need control over individual gates, observables, or backends.

![Map of OpenQML showing hybrid machine learning, quantum AI research, quantitative finance, circuit conversion, and the circuit execution layer](https://raw.githubusercontent.com/OpenQML-org/OpenQML/main/docs/images/openqml-map.png)

## What you can do

### Quantum AI

Use `openqml.quantum_ai` to encode text into states, study channel recovery,
or evaluate learning and readout techniques on a CPU. HQ-QID v21 runs four
studies and reports fidelity, accuracy, and numerical error for the stated
simulation inputs. [Quantum AI guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md)

![Density matrices calculated by the HQ-QID v21 encoder for the phrases quantum finance and finance quantum](https://raw.githubusercontent.com/OpenQML-org/OpenQML/main/docs/images/quantum-state-encoding.png)

### Quantum–classical hybrid AI

Use `QuantumLinear` or `QuantumResidualBlock` in your PyTorch, JAX, or Flax
model. Keep the framework's tensors, loss, and optimizer. For tabular data,
`QuantumClassifier`, `QuantumRegressor`, and `QuantumFeatureMap` offer NumPy
interfaces. `HybridArchitecture` builds convolutional, attention, graph, and
stateful models when you want to work at the network level. [Hybrid model guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/deep-learning.md) · [Training and gradients](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md)

![Training loss recorded from a PyTorch model with an OpenQML quantum residual block](https://raw.githubusercontent.com/OpenQML-org/OpenQML/main/docs/images/hybrid-training.png)

### Quantum–classical quantitative finance

Pass a matrix of historical returns to allocate a portfolio or evaluate a
rolling backtest with transaction costs and slippage. Estimate VaR and CVaR, or
price a bounded payoff on a finite scenario distribution. Selected tasks offer
circuit-based algorithms such as QAOA for fixed-cardinality allocation and
iterative quantum amplitude estimation for risk or pricing. Result objects
expose the method or execution path where applicable. [Finance guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md)

![Portfolio weights computed by OpenQML on six simulated assets subject to a 36 percent cap](https://raw.githubusercontent.com/OpenQML-org/OpenQML/main/docs/images/finance-flow.png)

### Cross-framework quantum programming

Convert supported circuits between OpenQML, Qiskit, PennyLane, Cirq, and
OpenQASM through a shared intermediate representation. `diagnose` checks
which gates, measurements, and control-flow constructs a target can represent.
`convert` returns the native target object or text. Use `plan_conversion` to
reuse an imported circuit across parameter values. [Circuit conversion guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md)

![Three-qubit circuit exported from OpenQML to OpenQASM 3](https://raw.githubusercontent.com/OpenQML-org/OpenQML/main/docs/images/circuit-conversion.png)

### Circuit simulation and runtime

Run statevector, density matrix, sampling, or expectation calculations. The
runtime offers CPU execution, optional CUDA paths, and tensor-network methods
for suitable circuits. Simulation capacity depends on the state representation,
circuit structure, and available memory. [Runtime and readouts](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md) · [Shared compute kernel](https://github.com/OpenQML-org/OpenQML/blob/main/docs/compute.md)

## Install

Use Python 3.10 or later. For the published CPU package, run
`python -m pip install -U openqml`. To work with the quantum AI source and its
examples on this branch, install from a checkout of this repository.

```bash
git clone https://github.com/OpenQML-org/OpenQML.git
cd OpenQML
python -m pip install -e ".[quantum-ai]"
```

| Workflow | Package extra |
| --- | --- |
| Run the quantum AI studies with SciPy | `quantum-ai` |
| Train with a machine learning framework | `torch`, `jax`, or `flax` |
| Convert native circuits from an SDK | `qiskit`, `cirq`, or `pennylane` |
| Use the Triton CUDA backend on Linux x86-64 | `gpu` |
| Search tensor contraction paths | `compute` |

For example, run `python -m pip install 'openqml[torch]'` for PyTorch or
`python -m openqml doctor` to check the current environment.

## Where to start

| Task | Entry point | Guide |
| --- | --- | --- |
| Add a layer or fit a first model | `QuantumLinear`, `QuantumClassifier` | [Getting started](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) |
| Inspect channel recovery or continual learning | `QuantumOmegaClosedLoopV21` | [HQ-QID v21 and its report](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md#hq-qid-v21) |
| Backtest an allocation or estimate tail risk | `QuantPortfolioOptimizer`, `QuantRiskEstimator` | [Portfolio and risk](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md) |
| Export a circuit or run selected readouts | `convert`, `sample`, `SparsePauliString` | [Interoperability](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md) · [Sparse readouts](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md#sparse-readouts) |

[Python API](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) · [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples) · [Apache 2.0 License](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
