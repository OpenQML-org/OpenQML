# OpenQML

OpenQML is a Python library for building quantum circuits, using them in PyTorch
and JAX models, and solving portfolio allocation and risk problems.

## Install

OpenQML requires Python 3.10 or later.

```sh
python -m pip install openqml
```

```python
import openqml as oq
```

The core package includes CPU simulation and OpenQASM import and export.
Install `openqml[torch]`, `openqml[jax]`, or `openqml[flax]` for training. Add
`openqml[qiskit]`, `openqml[cirq]`, or `openqml[pennylane]` to work with objects
from those SDKs. On Linux x86-64, `openqml[gpu]` adds CUDA execution with Triton.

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

## What you can do

- Build circuits with `oq.Circuit`, measure them with `oq.sample`, or calculate
  Pauli expectation values with `oq.expectation`. Use `oq.convert` to move
  circuits between supported formats. [Circuit conversion](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md)
- Fit a model with `oq.Model` or use an OpenQML layer in your own training loop.
  [Training](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md) · [Model architectures](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md)
- Use `oq.finance` for portfolio allocation, scenario risk, and option pricing.
  [Finance API](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md)

[API reference](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) · [Backends and platform support](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md) ·
[Changelog](https://github.com/OpenQML-org/OpenQML/blob/main/CHANGELOG.md) · [Contributing](https://github.com/OpenQML-org/OpenQML/blob/main/CONTRIBUTING.md) · [Apache-2.0](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
