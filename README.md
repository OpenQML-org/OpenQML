# OpenQML

OpenQML is a Python library for building and simulating quantum circuits. You can
run a circuit locally, use its outputs in a machine learning model, or convert it
to another quantum framework.

- **Hybrid machine learning.** Combine circuit measurements with classical
  layers and train their parameters together in PyTorch, JAX, or Flax.
- **Quantitative finance.** Work with asset returns, portfolio constraints, and
  risk estimates. The finance API includes classical solvers and circuit-based
  methods for selected problems, such as portfolio selection and amplitude
  estimation.
- **Circuit conversion.** Move circuits between OpenQML, Qiskit, PennyLane,
  Cirq, and OpenQASM. Conversion depends on which gates, measurements, and
  control-flow features the target supports.

## Install

Use Python 3.10 or later.

```sh
python -m pip install openqml
```

This is all you need to run the first example on a CPU.

## Run your first circuit

Apply a Hadamard gate to qubit 0, then use it to control a NOT gate on qubit 1.
Print the measurement probabilities in the order `00`, `01`, `10`, `11`.

```python
import openqml as oq

circuit = oq.Circuit(2).h(0).cx(0, 1)
state = oq.statevector(circuit, backend="numpy")
print((abs(state) ** 2).round(3))
```

```text
[0.5 0.  0.  0.5]
```

The two qubits give matching results. Each pair, `00` or `11`, has a 50%
probability.

## Choose what to try next

| Goal | Install | Start here |
| --- | --- | --- |
| Simulate a circuit and calculate a gradient | Base installation | [First steps](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) |
| Train a PyTorch model with a quantum layer | `python -m pip install "openqml[torch]"` | [PyTorch example](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md#train-a-layer-with-pytorch) |
| Train with JAX or Flax | `python -m pip install "openqml[jax]"` or `python -m pip install "openqml[flax]"` | [Hybrid training](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md) |
| Allocate a portfolio and estimate risk | Base installation | [Portfolio example](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md#allocate-a-portfolio-and-estimate-risk) |
| Export OpenQASM 3 | Base installation | [OpenQASM example](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md#export-a-circuit-to-openqasm) |

For circuit simulation on other devices or with tensor networks, see the
[runtime guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md).
For SciPy-based finance calibration and solvers, install `"openqml[finance]"`.
For Qiskit, PennyLane, or Cirq, install the corresponding extra, such as
`python -m pip install "openqml[qiskit]"`.
[Circuit conversion guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md)

## Check your installation

```sh
python -m openqml doctor
python -m openqml quickstart
```

`doctor` reports what your Python environment can use. `quickstart` runs a
small circuit and checks its result.

## Documentation

- [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples)
- [Models and estimators](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md)
- [Python API reference](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md)
- [Contributing](https://github.com/OpenQML-org/OpenQML/blob/main/CONTRIBUTING.md)
- [Apache License 2.0](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
