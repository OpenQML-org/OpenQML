# First steps with OpenQML

Start with a circuit on your CPU. The sections that follow show how to calculate
a gradient, train a layer, export a circuit, and allocate a portfolio. Each example
can run on its own.

## Install and run a circuit

Use Python 3.10 or later. Run this command in a terminal.

```sh
python -m pip install openqml
```

Save the following code as `first_circuit.py`, then run
`python first_circuit.py` in the same environment.

```python
import openqml as oq

circuit = oq.Circuit(2).h(0).cx(0, 1)
state = oq.statevector(circuit, backend="numpy")
print((abs(state) ** 2).round(3))
```

The output is `[0.5 0.  0.  0.5]`. The entries correspond to the states
`00`, `01`, `10`, and `11`. OpenQML numbers qubits from zero. Each gate
method returns a new circuit, so assign its result when adding gates in a loop.

## Measure a circuit and calculate a gradient

`Parameter` gives a gate angle a name. Use a dictionary to supply its value at
execution time. This example measures the Pauli Z expectation and calculates its
derivative with respect to the angle.

```python
import openqml as oq

angle = oq.Parameter("angle")
circuit = oq.Circuit(1).ry(angle, 0)
observable = oq.PauliString("Z")
bindings = {"angle": 0.4}

value = oq.expectation(circuit, observable, bindings)
gradient = oq.adjoint_vjp(circuit, [observable], bindings, [[1.0]])[0, 0]
print(f"Expectation: {value:.6f}")
print(f"Derivative:  {gradient:.6f}")
```

For this rotation, the expectation is `0.921061` and its derivative is
`-0.389418`. The cotangent `[[1.0]]` asks for the gradient of the single
expectation in this example.

## Train a layer with PyTorch

Install the PyTorch extra in the same environment.

```sh
python -m pip install "openqml[torch]"
```

`QuantumLinear` takes an input feature count and an output feature count.
`.to_torch()` returns a module that you can use inside a PyTorch model.

```python
import torch

import openqml as oq

model = torch.nn.Sequential(
    torch.nn.Linear(3, 2),
    oq.QuantumLinear(2, 1, capacity="small", seed=42).to_torch(),
)
inputs = torch.tensor([[0.1, 0.2, 0.3], [-0.2, 0.4, 0.1]])
targets = torch.tensor([[0.4], [0.0]])

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
optimizer.zero_grad()
predictions = model(inputs)
loss = torch.nn.functional.mse_loss(predictions, targets)
loss.backward()
optimizer.step()
print(predictions.shape)
```

The output shape is `torch.Size([2, 1])`. Adam receives the trainable
parameters of both layers. JAX, Flax, and layers with custom circuits are
covered in the [hybrid training guide](hybrid-training.md).
For NumPy models with `fit` and `predict`, see [models and estimators](models.md).

## Export a circuit to OpenQASM

Export to OpenQASM 3 with the base installation. The result's `.value` field
contains the program text.

```python
import openqml as oq

circuit = oq.Circuit(2).h(0).cx(0, 1)
result = oq.convert(circuit, target="openqasm3")
print(result.value)
```

Check the supported gates and control flow for your target before converting
larger circuits. See the [interoperability guide](interoperability.md).

## Allocate a portfolio and estimate risk

Pass daily returns as a two-dimensional array with one row per trading day and
one column per asset. This example uses synthetic returns for three assets and
asks the optimizer for a portfolio with at most two holdings.

```python
import numpy as np

import openqml as oq

rng = np.random.default_rng(42)
returns = rng.normal(0.0005, 0.01, size=(60, 3))
optimizer = oq.QuantPortfolioOptimizer(cardinality=2, max_weight=0.65, seed=42)
allocation = optimizer.optimize(returns)
print("Weights:", allocation.weights.round(3))

portfolio_returns = returns @ allocation.weights
risk = oq.QuantRiskEstimator(confidence=0.95, n_paths=512, seed=42)
report = risk.estimate(portfolio_returns)
print(f"95% VaR: {report.var:.4f}, 95% CVaR: {report.cvar:.4f}")
```

The weights follow the order of the input columns. See the [finance guide](finance.md)
for solver selection, rolling backtests, and transaction costs.

## Run the examples from a checkout

After installing OpenQML, run these commands from the repository root.

```sh
python examples/ten_minute_quickstart.py
python examples/pytorch_zero_physics.py
python examples/quant_zero_physics.py
```

The first script uses the base installation. The PyTorch script trains a layer
when PyTorch is available and runs a NumPy example otherwise.

If an import fails, use `python -m pip show openqml` to check which environment
contains the package. Run `python -m openqml doctor` to see available backends
and optional dependencies. See the [Python API reference](api.md) for function
signatures.
