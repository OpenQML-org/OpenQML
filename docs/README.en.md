# OpenQML

[中文](../README.md) · [Getting started](TEN_MINUTE_GUIDE.md) · [PyPI](https://pypi.org/project/openqml/) · [Website](https://openqml.org/)

OpenQML (Open Quantum Machine Learning) is an open-source Python library for native quantum AI research, quantum–classical machine learning, quantitative finance and cross-framework quantum programming. Its goal is to make quantum computation a resource developers can use through familiar arrays, tensors and training interfaces, while retaining access to circuits, states and measurements when needed.

## Core capabilities

### Quantum AI

We are designing a native quantum AI model distinct from the Transformer and autoregressive architectures of conventional AI. The research starts with representing information in quantum states, evolving those states through quantum channels, and reading information through measurement. We explore learning, memory and inference beyond conventional attention and token-by-token generation.

The `openqml.quantum_ai` package provides character-state encoding, quantum-state classification, Born-rule measurement, Petz channel recovery, continual learning using quantum Fisher information, few-shot transfer and associative memory. HQ-QID v21 brings these components together in four simulation studies. Batched complex matrix products and state overlaps can use OpenQML's C99 CPU or optional Triton CUDA kernels.

This is an active research direction, not a completed general-purpose quantum language model. Current results describe specific tasks and scales simulated on classical hardware.

[Quantum AI guide](quantum-ai.md)

### Quantum–classical hybrid AI

Add differentiable computation to existing PyTorch, JAX or Flax models while keeping their tensors, loss functions and optimizers. The NumPy estimators and feature maps work directly with tabular data. `HybridArchitecture` supports structured models for images, sequences and graphs through convolution, attention, graph and stateful blocks.

OpenQML separates model specifications from execution, with interfaces for circuit parameters, differentiable readouts and quantum-geometric optimization. The suitability of a quantum computation path depends on the task and resources.

[Models and estimators](models.md) · [Deep learning](deep-learning.md) · [Training and automatic differentiation](hybrid-training.md) · [Stateful and generative models](frontier-models.md)

### Quantum–classical quantitative finance

Research allocation, risk and derivatives pricing by combining statistical methods and classical optimization with quantum algorithms on suitable problems. `QuantPortfolioOptimizer` supports position constraints, turnover and rolling backtests with transaction costs and slippage. Fixed-cardinality allocation can use QAOA. `QuantRiskEstimator` estimates VaR and CVaR, and finite-scenario risk or bounded-payoff pricing can use iterative quantum amplitude estimation. Results identify the method or execution path used.

[Finance guide](finance.md)

### Cross-framework quantum programming

Import, inspect and export supported programs between Qiskit, PennyLane, Cirq and OpenQASM through a common circuit intermediate representation (IR). Use `convert` for individual conversions, `plan_conversion` to reuse a plan across parameter values, and `diagnose` or `interop_capabilities` to check restrictions on gates, measurements, channels and classical control. The target framework's capabilities determine which semantics can be preserved.

[Interoperability guide](interoperability.md)

## Shared computing runtime

The four areas share a computing foundation for statevectors, density matrices, sampling, expectation values, sparse Pauli readouts, tensor networks and automatic differentiation. OpenQML provides native CPU kernels, optional CUDA execution and portable NumPy paths. Execution depends on circuit structure, requested outputs and memory limits. Dense state storage grows exponentially with qubit count; structured circuits and local readouts may use smaller representations.

[Runtime and simulation](runtime.md) · [Compute kernels](compute.md) · [Quantum geometry](native-geometry.md)

## Installation

Python 3.10 or later is required. NumPy and SciPy are standard dependencies. Install optional frameworks for the workflows that need them.

```bash
python -m pip install -U openqml
```

```python
import openqml as oq
```

| Workflow | Extra |
| --- | --- |
| PyTorch, JAX or Flax | `torch`, `jax`, `flax` |
| Qiskit, PennyLane or Cirq | `qiskit`, `pennylane`, `cirq` |
| OpenQASM parser and SDK integration | `qasm` |
| Compatible NVIDIA CUDA device on Linux x86-64 | `gpu` |
| Tensor-contraction path search | `compute` |

For example, install PyTorch integration with `python -m pip install "openqml[torch]"`. Run `python -m openqml doctor --table` to inspect your environment.

| Task | Entry point | Guide |
| --- | --- | --- |
| State encoding and classification | `CharacterQuantumEncoder`, `QuantumStateClassifier` | [Quantum AI](quantum-ai.md) |
| Native quantum AI simulation studies | `QuantumOmegaClosedLoopV21` | [HQ-QID v21](quantum-ai.md#hq-qid-v21) |
| Model layers and architectures | `QuantumLinear`, `HybridArchitecture` | [Models](models.md) |
| Allocation and risk | `QuantPortfolioOptimizer`, `QuantRiskEstimator` | [Finance](finance.md) |
| Circuit conversion and execution | `convert`, `plan_conversion`, `statevector`, `sample` | [Interoperability](interoperability.md) · [Runtime](runtime.md) |

[Python API](api.md) · [Getting started](TEN_MINUTE_GUIDE.md) · [Examples](../examples) · [Apache 2.0 License](../LICENSE)
