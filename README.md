# OpenQML

<p align="center">
  <img src="https://raw.githubusercontent.com/OpenUSA/OpenUSA/main/github_snake_nyu_3d.gif" alt="OpenUSA 3D Contribution Snake" width="100%" /><br/>
  <img src="https://raw.githubusercontent.com/OpenUSA/OpenUSA/main/quantum_formula_matrix.gif" alt="Quantum Mechanics LaTeX Stream" width="100%" />
</p>


OpenQML is a Python library for native quantum-state AI, quantum-classical hybrid deep learning, quantitative finance, and cross-framework quantum programming.

The core install depends only on NumPy, SciPy, `packaging`, and `psutil`. Heavy numerical routines use an optional C99 / OpenMP / SIMD CPU extension, with Triton CUDA and NVIDIA cuQuantum available on Linux GPUs. All nine subpackages load lazily on first access, so importing `openqml` stays fast even alongside PyTorch, JAX, or Qiskit.

## Installation

```bash
python -m pip install -U openqml
```

Install optional extras for the frameworks or backends you need:

```bash
python -m pip install "openqml[torch]"          # PyTorch
python -m pip install "openqml[jax]"            # JAX + Optax
python -m pip install "openqml[flax]"           # JAX + Flax + Optax
python -m pip install "openqml[qiskit]"         # Qiskit (also: aer, pennylane, cirq, qasm)
python -m pip install "openqml[stim]"           # Stim Clifford backend
python -m pip install "openqml[openfermion]"    # OpenFermion conversions
python -m pip install "openqml[gpu]"            # PyTorch + Triton CUDA (Linux x86-64)
python -m pip install "openqml[cuquantum]"      # NVIDIA cuQuantum CUDA 12 (Linux)
python -m pip install "openqml[cuquantum-cu13]" # NVIDIA cuQuantum CUDA 13 (Linux)
python -m pip install "openqml[compute]"        # cotengra and autoray contraction paths
python -m pip install "openqml[all]"            # All integrations
```

Check your local environment and compiled CPU kernels:

```bash
python -m openqml doctor --table
```

## Usage

### Quantum AI (`openqml.quantumai`)

`openqml.quantumai` builds models directly on quantum states, CPTP channels, and POVM measurements without Transformer attention or token-by-token autoregression.

#### State-weight prototype learning

`NativeQuantumStateAI` encodes text or numeric vectors into normalized `n`-qubit Matrix Product States (MPS) and stores all trainable weights directly as normalized MPS quantum states. Inference runs in a single interference pass with Born-rule readout, and training updates states on the MPS / Fubini-Study manifold with no hard qubit cap.

```python
import openqml as oq

config = oq.NativeQuantumAIConfig(num_qubits=8, max_bond_dim=8)
model = oq.NativeQuantumStateAI(config)
model.fit(
    ["quantum circuit", "bond yield", "entanglement", "portfolio risk"],
    ["physics", "finance", "physics", "finance"],
    epochs=4,
    seed=42,
)

pred = model.ask("superposition")
print(pred.predicted_label, pred.probabilities)

model.save_quantum_weights("weights.npz")
```

#### Whole-register sequence readout

`QuantumStateSequenceAI` learns a joint MPS `|W⟩` spanning input and output registers. Querying with `|x⟩` projects onto `(⟨x| ⊗ I)|W⟩`, and a single measurement produces the entire output register without a token predictor or autoregressive loop.

```python
import openqml as oq

seq = oq.QuantumStateSequenceAI(
    oq.QuantumSequenceConfig(
        input=oq.NativeQuantumAIConfig(num_qubits=4, max_bond_dim=4),
    )
)
seq.fit(["0", "1"], ["1", "0"], epochs=4, seed=42)
print(seq.generate("0", seed=42))
```

#### Variable-length string transduction

`QuantumStateTransducer` learns supervised string transformations using a single shared four-register quantum state `W[input, output, left, right]`. Memory evolves through controlled isometries or postselected Bell projections into one output MPS.

```python
from openqml import QuantumStateTransducer, QuantumTransducerConfig

transducer = QuantumStateTransducer(
    QuantumTransducerConfig(bond_dim=4, trace_preserving=True, seed=7)
)
transducer.fit(["ab", "ba", "aa"], ["ba", "ab", "aa"], iterations=40)
print(transducer.generate("ab", seed=7))
```

#### Retrieval, channels, and information geometry

- **MPS retrieval**: `FullQuantumAI` (imported from `openqml.quantumai`) supports document and vector retrieval directly over MPS encodings.
- **Classification and noisy readout**: `QuantumStateClassifier` classifies statevectors or density matrices directly, while `QuantumChannelReadout` compiles a learned joint POVM through a noisy quantum channel.
- **Open-system dynamics**: Built-in CPTP Kraus channels, continuous-time Lindblad rollouts, non-unitary LCHS evolution, and Petz transpose recovery maps (`petz_recovery_map`).
- **Geometry and research engines**: Bures-Wasserstein barycenters and geodesics, entropic quantum optimal transport, GQSP operator synthesis, median-of-means classical shadows, barren-plateau diagnostics, and research engines such as `QuantumOmegaClosedLoop` for continual learning and associative memory.

This subpackage targets simulated quantum state spaces rather than general-purpose language modeling.

See [docs/quantum-ai.md](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md).

### Hybrid AI (`openqml.qml` and `openqml.autodiff`)

Drop parameterized quantum layers directly into PyTorch, JAX, or Flax models so quantum parameters and classical weights train under one loss function:

```python
import torch
import torch.nn as nn
from openqml import QuantumLinear, QuantumResidualBlock

model = nn.Sequential(
    nn.Linear(16, 8),
    QuantumResidualBlock(8, capacity="medium", seed=42).to_torch(),
    QuantumLinear(8, 2, capacity="small", seed=42).to_torch(),
)

x = torch.randn(16, 16)
logits = model(x)
logits.sum().backward()
```

Export any layer to functional JAX with `.as_jax()` or to Flax Linen with `.as_flax()`. To replace a linear layer inside an existing PyTorch module in place, call `embed_quantum_layer`.

For NumPy array workflows, `QuantumClassifier` and `QuantumRegressor` expose standard `fit` and `score` methods:

```python
import numpy as np
from openqml import QuantumClassifier

rng = np.random.default_rng(42)
X = rng.normal(size=(400, 4))
y = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1.5).astype(int)

clf = QuantumClassifier(capacity="small", epochs=60, seed=42).fit(X[:300], y[:300])
print("Test accuracy:", clf.score(X[300:], y[300:]))
```

Plain-named equivalents such as `HybridLinear` and `HybridClassifier` are also exported.

Beyond basic layers, `openqml.qml` includes MPS and data-reuploading layers, projected quantum kernels, graph and equivariant operators, quantum reservoirs, Transformer-scale blocks (`HybridQuantumTransformerBlock` and `HybridQuantumLM`), unitary state-space models, MPO and butterfly low-bit adapters, NF4 blockwise quantization, and fused Triton GPU kernels.

`openqml.autodiff` handles gradients and manifold geometry across backends: native PyTorch and JAX autodiff, reversible adjoint differentiation (`AdjointPlan`), hardware-compatible parameter-shift rules, exact quantum Fisher and Fubini-Study metrics, geometry-aware optimizers such as `QuantumNaturalGradientOptimizer` and `QuantumMuonOptimizer`, and trainability diagnostics.

See [Models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md) · [Deep learning](https://github.com/OpenQML-org/OpenQML/blob/main/docs/deep-learning.md) · [Hybrid training](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md) · [Quantum geometry](https://github.com/OpenQML-org/OpenQML/blob/main/docs/native-geometry.md) · [Stateful & generative models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/frontier-models.md).

### Quantitative Finance (`openqml.finance`)

Run constrained portfolio allocation, rolling out-of-sample backtests, and tail-risk estimation directly on return matrices:

```python
import numpy as np
from openqml import QuantPortfolioOptimizer, QuantRiskEstimator

rng = np.random.default_rng(123)
returns = rng.normal([0.0003, 0.0011, 0.0014, -0.0001], [0.014, 0.011, 0.012, 0.015], size=(120, 4))

opt = QuantPortfolioOptimizer(risk_aversion=1.0, max_weight=0.6, cardinality=2, seed=42)
alloc = opt.optimize(returns)
bt = opt.backtest(returns, rebalance_every=20, lookback=60)
print(f"Backtest Sharpe: {bt.sharpe:.3f}, Max Drawdown: {bt.max_drawdown:.3%}")

risk = QuantRiskEstimator(confidence=0.95, n_paths=1024, seed=42).estimate(returns @ alloc.weights)
print(f"95% VaR: {risk.var:.4f}, 95% CVaR: {risk.cvar:.4f}")
```

The finance module also covers cardinality-constrained solvers (`optimize_cardinality_portfolio`), bounded nonlinear factor signals (`QuantAlphaSignal`), MPS-backed iterative quantum amplitude estimation (`IterativeQuantumAmplitudeEstimator`), and rough-volatility option pricing (`RoughBergomiQuantumPricer`). Classical numerical solvers remain available alongside circuit-based plans, and each result records the execution path used.

See [docs/finance.md](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md).

### Circuit IR and Interoperability (`openqml.ir` and `openqml.interop`)

Write a symbolic circuit once and export across Qiskit, PennyLane, Cirq, OpenQASM 3, and OpenFermion through a shared typed IR:

```python
import openqml as oq

angle = oq.Parameter("angle")
circuit = oq.Circuit(2).h(0).ry(angle, 1).cx(0, 1)

plan = oq.plan_conversion(circuit, target="openqasm3")
for artifact in plan.iter_exports([{"angle": 0.1}, {"angle": 0.4}]):
    print(artifact.value)
```

Before exporting, `diagnose` checks whether the target SDK supports mid-circuit measurements, classical branches, or loops so unsupported constructs raise explicit errors instead of being dropped silently. `semantic_diff` and `prove_equivalence` verify circuit equivalence across transformations.

`openqml.ir` provides transpilation, KAK / ZYZ / quantum Shannon decompositions, Pauli-rotation fusion, ZX-calculus optimization, lightcone reduction, dynamical Lie algebra analysis (`compute_dla`), QSP / QSVT transforms, circuit cutting, QIR and JSON IR export, and fault-tolerant qLDPC tooling such as `BivariateBicycleCode` and `LatticeSurgeryCompiler`.

See [docs/interoperability.md](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md).

## Simulation, Backends, and Memory Safety

`UnifiedSimRouter` and `auto_simulate` route circuits to the backend that matches their structure, with no arbitrary software qubit cap:

| Engine | Best Fit |
| --- | --- |
| Dense statevector (`StatevectorBackend`) | Exact small-to-medium pure states (`O(2^n)`) |
| Dense density matrix (`DensityMatrixBackend`) | Exact noisy mixed states and Kraus channels (`O(4^n)`) |
| Tensor networks & MPS (`TensorNetworkSimulator`) | Hundreds of qubits at low-to-moderate entanglement |
| Clifford & stabilizer (`StimBackend`) | Thousands of qubits for Clifford and QEC workloads |
| Sparse Pauli propagation (`PauliPropagationPlan`) | Tens of thousands of qubits for sparse observables |
| Symmetry subspace & VMC (`QuantumVMCSolver`) | Conserved-sector and neural-state variational problems |

### Error Handling

Dense simulation paths and full-state `openqml.quantumai` routines check memory budgets before allocation and raise `MemoryBudgetExceededError` instead of triggering an out-of-memory kill. Hardware execution surfaces `BackendUnavailableError` and `BackendJobError` explicitly.

### Hardware Adapters and Error Mitigation

Execution runs on compiled C99 / OpenMP / SIMD CPU kernels, pure NumPy, `CUDABackend`, `CuQuantumBackend`, `AerBackend`, Qiskit and Cirq executors, or custom QPU targets registered through `register_qpu_backend`. Built-in estimation and error mitigation include ZNE, PEC, CDR, readout mitigation, classical shadows, and adaptive amplitude estimation.

See [Compute](https://github.com/OpenQML-org/OpenQML/blob/main/docs/compute.md) · [Runtime](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md).

## CLI

```bash
openqml doctor --table            # Check CPU kernels, ML frameworks, and backends
openqml info                      # Show version, acceleration, and recommended backend
openqml quickstart                # Run an end-to-end auto-backend check
openqml inspect circuit.json      # Report width, parameters, and operation counts
openqml optimize circuit.json     # Optimize and lower to a target gate basis
openqml convert circuit.json      # Convert between OpenQML JSON and OpenQASM 2/3
openqml resources circuit.json    # Estimate memory and compute footprint
```

## Requirements

- Python 3.10+
- Core dependencies: `numpy>=1.24`, `scipy>=1.10`, `packaging>=23`, `psutil>=5.9`

## Documentation & License

- [10-Minute Guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md)
- [Python API Reference](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md)
- [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples)
- [Contributing](https://github.com/OpenQML-org/OpenQML/blob/main/CONTRIBUTING.md)
- [Apache 2.0 License](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
