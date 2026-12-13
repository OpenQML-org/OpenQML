# OpenQML

OpenQML is a Python library for simulating quantum circuits, training hybrid models,
and converting circuits between quantum frameworks. Its higher-level APIs work
with NumPy arrays and framework tensors, so you can start with your data and model
without writing a circuit.

- **Quantum–classical machine learning.** Add trainable layers to PyTorch, JAX,
  or Flax models. Use tensor-network adapters to compress or fine-tune existing
  layers.
- **Quantitative finance.** Allocate portfolios, estimate tail risk, and price
  derivatives. The finance module offers circuit-based methods for selected
  tasks, including portfolio selection and amplitude estimation.
- **Circuit conversion.** Import and export supported circuits across OpenQML,
  Qiskit, PennyLane, Cirq, and OpenQASM. The conversion tools report which gates,
  measurements, and control-flow constructs the target can represent.

## Install

OpenQML requires Python 3.10 or later. The base installation runs on a CPU.

```bash
python -m pip install -U openqml
```

Install an extra when you need a framework or accelerator. For example, use
`python -m pip install 'openqml[torch]'` for PyTorch or
`python -m pip install 'openqml[gpu]'` for the Triton CUDA backend on Linux x86-64.

## Get started

| If you want to… | Start with | Guide |
| --- | --- | --- |
| Add a layer to a model | `QuantumLinear` and `QuantumResidualBlock` | [Training with PyTorch, JAX, or Flax](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md) |
| Fit a classifier or regressor | `QuantumClassifier` or `QuantumRegressor` | [Getting started with OpenQML](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) |
| Allocate a portfolio or estimate risk | `QuantPortfolioOptimizer` or `QuantRiskEstimator` | [Portfolio allocation and risk](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md) |
| Simulate a circuit | `Circuit`, `statevector`, and `sample` | [Execution backends](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md) |
| Read selected wires in a large circuit | `SparsePauliString` and `sample(..., qubits=...)` | [Sparse readouts](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md#sparse-readouts) |
| Move a circuit between frameworks | `convert` and `diagnose` | [Circuit conversion](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md) |

Run `python -m openqml doctor` to see which integrations and backends are available
in your environment.

[API reference](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) ·
[Runnable examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples) ·
[Project website](https://openqml.org/) ·
[License](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
