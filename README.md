# OpenQML

OpenQML runs quantum circuits on CPU and NVIDIA GPUs. It provides differentiable
circuit layers for PyTorch and JAX, converters for quantum SDKs, and a finance
module for allocation and risk.

## Install

OpenQML requires Python 3.10 or later.

```sh
python -m pip install openqml
```

The core package includes CPU simulation and OpenQASM import and export.
Install `openqml[torch]`, `openqml[jax]`, or `openqml[flax]` for training. Add
`openqml[qiskit]`, `openqml[cirq]`, or `openqml[pennylane]` to work with objects
from those SDKs. On Linux x86-64, `openqml[gpu]` adds CUDA execution with Triton.

Install `openqml[stim]` for Clifford sampling and Pauli expectations using
`backend="stim"`. With `openqml[openfermion]`, use `from_openfermion()` and
`to_openfermion()` to exchange qubit operators.

## Run on CUDA

Install a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/)
and `openqml[gpu]`. CUDA inputs keep circuit results and gradients on the same
device. The Triton kernels use NVIDIA GPUs with compute capability 8.0 or newer.

```python
import openqml as oq
import torch

theta = oq.Parameter("theta")
circuit = oq.Circuit(4).ry(theta, 0).cx(0, 3)
angles = torch.tensor([0.2, 0.5], device="cuda:0", requires_grad=True)
values = oq.expectation(circuit, oq.PauliString("ZIII"), {"theta": angles}, backend="torch")
values.sum().backward()
```

For a fitted model, use `model.predict(inputs, as_numpy=False)` to keep the
predictions on the model device.

For numerical CUDA simulation on Linux, install `openqml[cuquantum]` with
CUDA 12 PyTorch or `openqml[cuquantum-cu13]` with CUDA 13 PyTorch. Select
`backend="cuquantum"` for batched circuit states, expectations, and sampling.
Use `CuQuantumBackend(precision="float32", device="cuda:0")` to set precision
and placement explicitly. [CUDA backend details](docs/runtime.md#nvidia-custatevec)

## Run a circuit on CPU

```python
import openqml as oq

bell = oq.Circuit(2).h(0).cx(0, 1)
counts = oq.sample(bell, shots=100, seed=17, backend="numpy")
print(counts)
```

## Guides

- [Convert circuits between Qiskit, Cirq, PennyLane and OpenQASM](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md)
- [Train a hybrid model](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md)
- [Allocate portfolios and estimate risk](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md)

[API reference](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) · [Backends and platform support](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md) ·
[Changelog](https://github.com/OpenQML-org/OpenQML/blob/main/CHANGELOG.md) · [Contributing](https://github.com/OpenQML-org/OpenQML/blob/main/CONTRIBUTING.md) · [Apache-2.0](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
