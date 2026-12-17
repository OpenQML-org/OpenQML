# OpenQML

[Documentation](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) · [PyPI](https://pypi.org/project/openqml/) · [Website](https://openqml.org/)

OpenQML is an open-source Python library for quantum AI research, hybrid model
training, quantitative finance, and circuit programming across frameworks.
Start with arrays, framework tensors, or a circuit you already have. The
high-level APIs handle tasks such as fitting a model or allocating a portfolio.
Circuit builders and execution plans give you control over gates, observables,
and execution when you need it.

## What you can do

### Quantum AI

HQ-QID v21 explores learning and inference built from quantum states, channels,
and measurements. Its four simulation studies cover channel recovery and bosonic
error correction, continual learning on SU(8), few-shot transfer and active
labeling, and associative memory with SU(4) subword encoding. The report records
fidelity, accuracy, and numerical error for each study. Use
`QuantumOmegaClosedLoopV21` to run all four, or use `openqml.quantum_ai` to work
with individual encoders, measurements, and recovery methods. The studies use
OpenQML's C99 CPU kernels, optional Triton CUDA kernels, or NumPy.
[Quantum AI guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md)

### Quantum–classical hybrid AI

Add `QuantumLinear` or `QuantumResidualBlock` to a PyTorch, JAX, or Flax model.
Keep the framework's tensors, loss, and optimizer. For tabular data, use the
NumPy interfaces of `QuantumClassifier`, `QuantumRegressor`, and
`QuantumFeatureMap`. `HybridArchitecture` defines complete models for images,
sequences, graphs, and recurrent inputs, with controls for depth and execution.
[Models and estimators](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md) · [Training and gradients](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md)

### Quantum–classical quantitative finance

Start with a chronological matrix of returns. The optimizer applies position
limits and can penalize turnover. Rolling backtests account for transaction
costs and slippage. Risk estimators report value at risk and expected shortfall.
Selected tasks expose circuit-based methods, including QAOA for fixed-cardinality
allocation and amplitude estimation for finite loss or payoff distributions.
Allocation and risk results report which path they used.
[Finance guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md)

### Cross-framework quantum programming

Move supported circuits between OpenQML, Qiskit, PennyLane, Cirq, and OpenQASM
through a shared intermediate representation. Use `convert` for a single
import or export and `plan_conversion` to reuse the imported program across
parameter values. Compatibility diagnostics identify target restrictions on
gates, measurements, and classical control.
[Circuit conversion guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md)

## Circuit simulation and runtime

Circuit simulation underlies these workflows. OpenQML provides statevectors,
density matrices, samples, and expectations. Choose CPU, CUDA, or supported
tensor-network execution based on the circuit, the output you need, and the
available memory.
[Runtime and readouts](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md) · [Shared compute kernel](https://github.com/OpenQML-org/OpenQML/blob/main/docs/compute.md)

## Install

OpenQML requires Python 3.10 or later. Install the base package for NumPy
models, core finance tools, and CPU circuit execution.

```bash
python -m pip install -U openqml
```

| Workflow | Package extra |
| --- | --- |
| Quantum AI research, including SciPy-backed components | `quantum-ai` |
| Train with a machine learning framework | `torch`, `jax`, or `flax` |
| Import or export native SDK circuits | `qiskit`, `cirq`, or `pennylane` |
| Use the Triton CUDA path on Linux x86-64 | `gpu` |
| Search tensor contraction paths | `compute` |

For example, install `openqml[quantum-ai]` for the research APIs and
`openqml[quantum-ai,gpu]` for the HQ-QID CUDA path. Run
`python -m openqml doctor` to check the environment.

## Where to start

| Task | Entry point | Guide |
| --- | --- | --- |
| Inspect channel recovery or continual learning | `QuantumOmegaClosedLoopV21` | [HQ-QID v21 and its report](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md#hq-qid-v21) |
| Add a layer or fit a first model | `QuantumLinear`, `QuantumClassifier` | [Getting started](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) |
| Backtest an allocation or estimate tail risk | `QuantPortfolioOptimizer`, `QuantRiskEstimator` | [Portfolio and risk](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md) |
| Export a circuit or run selected readouts | `convert`, `sample` | [Interoperability](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md) · [Sparse readouts](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md#sparse-readouts) |

[Python API](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) · [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples) · [Apache 2.0 License](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
