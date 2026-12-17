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

Use `QuantumStateClassifier` to fit class prototypes to labeled states or
to the outputs of a circuit. You can select the wires that carry the features
you need. Character encoders, Petz recovery and associative memory also
produce OpenQML circuits, so you can combine them with your own gates.

`QuantumOmegaClosedLoopV21` runs four simulation studies covering channel
recovery, continual learning, few-shot transfer and associative memory.
The studies use OpenQML's C99 CPU kernels, optional Triton CUDA kernels or NumPy.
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

OpenQML requires Python 3.10 or later. The standard installation includes
NumPy and SciPy. It covers the quantum AI studies, NumPy models, portfolio
tools and CPU circuit execution.

```bash
python -m pip install -U openqml
```

| Workflow | Package extra |
| --- | --- |
| Train with a machine learning framework | `torch`, `jax`, or `flax` |
| Import or export native SDK circuits | `qiskit`, `cirq`, or `pennylane` |
| Use the Triton CUDA path on Linux x86-64 | `gpu` |
| Search tensor contraction paths | `compute` |

For HQ-QID on a supported CUDA device, install `openqml[gpu]`. Run
`python -m openqml doctor --table` to check the environment.

## Where to start

| Task | Entry point | Guide |
| --- | --- | --- |
| Fit a classifier to states or circuit outputs | `QuantumStateClassifier` | [Use your own data](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md#classify-your-own-data) |
| Inspect channel recovery or continual learning | `QuantumOmegaClosedLoopV21` | [HQ-QID v21 and its report](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md#hq-qid-v21) |
| Add a layer or fit a first model | `QuantumLinear`, `QuantumClassifier` | [Getting started](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) |
| Backtest an allocation or estimate tail risk | `QuantPortfolioOptimizer`, `QuantRiskEstimator` | [Portfolio and risk](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md) |
| Export a circuit or run selected readouts | `convert`, `sample` | [Interoperability](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md) · [Sparse readouts](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md#sparse-readouts) |

[Python API](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) · [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples) · [Apache 2.0 License](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
