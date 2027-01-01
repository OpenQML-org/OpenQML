# OpenQML

<p align="center">
  <img src="https://raw.githubusercontent.com/OpenUSA/OpenUSA/main/quantum_formula_matrix.gif" alt="Quantum Mechanics LaTeX Stream" width="100%" />
</p>

Our long-term goal is to explore artificial general intelligence (AGI) and investigate how quantum information processing can support learning and reasoning. Contributions, issues, and ideas are welcome.

OpenQML (Open Quantum Machine Learning) is a Python library for native quantum-state AI, quantum-classical hybrid deep learning, quantitative finance, and cross-framework quantum programming.

The core install depends only on NumPy, SciPy, `packaging`, and `psutil`. Heavy numerical routines use an optional C99 / OpenMP / SIMD CPU extension, with Triton CUDA and NVIDIA cuQuantum available on Linux GPUs. Subpackages load lazily on first access, so importing `openqml` stays fast even alongside PyTorch, JAX, or Qiskit.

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

We pioneered a research and development approach to native quantum AI in which text is encoded directly into quantum states and quantum states themselves serve as weights. We are currently designing a native quantum AI model that differs from conventional Transformer and autoregressive architectures, aiming to perform learning and inference through quantum states, quantum channels, and measurements rather than attention mechanisms or token-by-token generation. OpenQML already supports training quantum-state weights represented as matrix product states (MPS), and we are investigating text classification, sequence generation, and variable-length string transduction. At this stage, experiments are conducted primarily in simulated quantum state spaces.

Each training example below accepts your observations and training settings. A training call returns a report. Keep the model instance for prediction and checkpoints. The angular input map requires retraining older prototype and joint-sequence weights. Existing transducer checkpoints use a separate input map.

#### Train on your own data

Use `QuantumChannelLearner` when the answer depends on the whole input. It accepts text or real vectors, learns from your targets, and saves two normalized state tensors. Use `task="classification"` for a class measurement or `task="sequence"` for a joint string measurement. Install `openqml[gpu]` to enable the CUDA transfer kernels.

```python
from openqml import QuantumChannelLearner


def train_channel(path, inputs, target, query, weights, *, task, dim, iterations, backend="auto"):
    model = QuantumChannelLearner(dim, task=task, backend=backend)
    report = model.fit_records(path, features=inputs, target=target, iterations=iterations)
    saved = model.save_quantum_weights(weights)
    return report, saved, model.predict(query)
```

Pass your field names and a CSV, JSONL, NDJSON or NPZ file. For arrays already in memory, call `model.fit(inputs, targets, iterations=iterations)`. Pass `batch_size` to process a large CSV or JSONL file in groups of rows. Run `python -m openqml quantumai train --help` for the command line. The [training guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md#train-on-your-own-data) covers input formats, continuing from saved weights and hardware selection.

#### Dissipative quantum-state learning

`QuantumJumpLearner` updates a mixed-state weight through an input-conditioned unitary, local label damping and the inverse encoder. The update requires neither a sampled measurement outcome nor a gradient. It accepts an iterable of user-provided (input, basis-label) records and a fixed unitary encoding circuit or callable encoder. The weight stays in a locally purified tensor network (LPDO); a previously learned LPDO can be supplied as the initial state.

```python
from openqml import NativeQuantumAIConfig, NativeQuantumStateAI, QuantumJumpLearner


def train_dissipative(records, query, *, qubits, label_wires, encoding_layers, jump_probability):
    encoder = NativeQuantumStateAI(NativeQuantumAIConfig(qubits, 1, encoding_layers))
    model = QuantumJumpLearner(
        qubits,
        label_wires,
        encoder=encoder.to_circuit,
        jump_probability=jump_probability,
    )
    report = model.fit(records)
    return model, report, model.sample(query)
```

`probability` evaluates one label without allocating a full output distribution. `sample` draws a joint Born outcome without enumerating the label space; `predict_proba` returns the full distribution when its storage fits the memory budget. `update_circuit` exports a unitary encoding and local dissipative dilation with one reusable resettable environment wire. The approach follows the circuit construction of [Quantum Machine Learning through Quantum Jumps](https://arxiv.org/abs/2612.50858). The rank-one averaged-channel convergence result does not extend automatically to arbitrary encoders, multiclass bitwise updates or truncated LPDO simulations.

#### State-weight prototype learning

`NativeQuantumStateAI` encodes text or numeric vectors into normalized `n`-qubit Matrix Product States (MPS) and stores all trainable weights directly as normalized MPS quantum states. Inference runs in a single interference pass with Born-rule readout, and training updates states on the MPS / Fubini-Study manifold with no hard qubit cap.

```python
import openqml as oq


def train_prototypes(
    inputs,
    labels,
    query,
    *,
    qubits,
    layers,
    order,
    epochs,
    lr,
    repulsion,
    decay,
    seed=None,
    memory_mb=None,
):
    config = oq.NativeQuantumAIConfig(
        num_qubits=qubits,
        encoding_layers=layers,
        born_order=order,
        max_memory_mb=memory_mb,
    )
    model = oq.NativeQuantumStateAI(config)
    report = model.fit(
        inputs,
        labels,
        epochs=epochs,
        learning_rate=lr,
        repulsion_scale=repulsion,
        lr_decay=decay,
        seed=seed,
    )
    return model, report, model.ask(query)
```

Save the trained prototype with `model.save_quantum_weights(path)`. The archive contains normalized state tensors, class labels and encoder settings.

#### Whole-register sequence readout

`QuantumStateSequenceAI` learns a joint MPS `|W⟩` spanning input and output registers. Querying with `|x⟩` projects onto `(⟨x| ⊗ I)|W⟩`, and a single measurement produces the entire output register without a token predictor or autoregressive loop.

```python
import openqml as oq


def train_sequence(inputs, targets, query, *, encoder, epochs, lr, seed=None):
    model = oq.QuantumStateSequenceAI(oq.QuantumSequenceConfig(input=encoder))
    report = model.fit(inputs, targets, epochs=epochs, learning_rate=lr, seed=seed)
    return model, report, model.generate(query, seed=seed)
```

#### Variable-length string transduction

`QuantumStateTransducer` learns supervised string transformations using a single shared four-register quantum state `W[input, output, left, right]`. Memory evolves through controlled isometries or postselected Bell projections into one output MPS.

```python
from openqml import QuantumStateTransducer, QuantumTransducerConfig


def train_channel(inputs, targets, query, *, bond_dim, iterations, seed=None):
    model = QuantumStateTransducer(
        QuantumTransducerConfig(bond_dim=bond_dim, trace_preserving=True, seed=seed)
    )
    report = model.fit(inputs, targets, iterations=iterations)
    return model, report, model.generate(query, seed=seed)
```

#### Retrieval, channels, and information geometry

- **MPS retrieval**: `FullQuantumAI` (imported from `openqml.quantumai`) supports document and vector retrieval directly over MPS encodings.
- **Classification and noisy readout**: `QuantumStateClassifier` classifies statevectors or density matrices directly, while `QuantumChannelReadout` compiles a learned joint POVM through a noisy quantum channel.
- **Open-system dynamics**: Built-in CPTP Kraus channels, continuous-time Lindblad rollouts, non-unitary LCHS evolution, and Petz transpose recovery maps (`petz_recovery_map`).
- **SLD information geometry**: `compute_sld_qfim_and_uhlmann` returns the Fisher metric and mean Uhlmann curvature. Its `compatibility_costs` method separates probe, statistical and measurement incompatibility; the last is a trace-norm upper-bound contribution, not an attained measurement cost. Singular Fisher matrices do not yield finite joint estimation costs. See [arXiv:2612.46821](https://arxiv.org/abs/2612.46821).
- **Geometry and research engines**: Bures-Wasserstein barycenters and geodesics, entropic quantum optimal transport, GQSP operator synthesis, median-of-means classical shadows, barren-plateau diagnostics, and research engines such as `QuantumOmegaClosedLoop` for continual learning and associative memory.

See [docs/quantum-ai.md](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md).

### Hybrid AI (`openqml.qml` and `openqml.autodiff`)

Drop parameterized quantum layers directly into PyTorch, JAX, or Flax models so quantum parameters and classical weights train under one loss function:

```python
from torch import nn
from openqml import QuantumLinear, QuantumResidualBlock


def build_model(features, *, outputs, seed=None):
    width = features.shape[-1]
    return nn.Sequential(
        QuantumResidualBlock(width, seed=seed).to_torch(),
        QuantumLinear(width, outputs, seed=seed).to_torch(),
    )
```

Export any layer to functional JAX with `.as_jax()` or to Flax Linen with `.as_flax()`. To replace a linear layer inside an existing PyTorch module in place, call `embed_quantum_layer`.

For NumPy array workflows, `QuantumClassifier` and `QuantumRegressor` expose standard `fit` and `score` methods:

```python
from openqml import QuantumClassifier


def classify(train_x, train_y, test_x, test_y, *, epochs, lr, seed=None):
    clf = QuantumClassifier(epochs=epochs, lr=lr, seed=seed).fit(train_x, train_y)
    return clf, clf.score(test_x, test_y)
```

Plain-named equivalents such as `HybridLinear` and `HybridClassifier` are also exported.

Beyond basic layers, `openqml.qml` includes MPS and data-reuploading layers, projected quantum kernels, graph and equivariant operators, quantum reservoirs, Transformer-scale blocks (`HybridQuantumTransformerBlock` and `HybridQuantumLM`), unitary state-space models, MPO and butterfly low-bit adapters, NF4 blockwise quantization, and fused Triton GPU kernels.

`openqml.autodiff` handles gradients and manifold geometry across backends: native PyTorch and JAX autodiff, reversible adjoint differentiation (`AdjointPlan`), hardware-compatible parameter-shift rules, exact quantum Fisher and Fubini-Study metrics, geometry-aware optimizers such as `QuantumNaturalGradientOptimizer` and `QuantumMuonOptimizer`, and trainability diagnostics.

See [Models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md), [Deep learning](https://github.com/OpenQML-org/OpenQML/blob/main/docs/deep-learning.md), [Hybrid training](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md), [Quantum geometry](https://github.com/OpenQML-org/OpenQML/blob/main/docs/native-geometry.md), and [Stateful & generative models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/frontier-models.md).

### Quantitative Finance (`openqml.finance`)

Pass a return matrix and three dictionaries of [portfolio, backtest and risk settings](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md#example-scripts).

```python
from openqml import QuantPortfolioOptimizer, QuantRiskEstimator


def assess(returns, *, allocation, backtest, risk):
    optimizer = QuantPortfolioOptimizer(**allocation)
    portfolio = optimizer.optimize(returns)
    history = optimizer.backtest(returns, **backtest)
    tail = QuantRiskEstimator(**risk).estimate(returns @ portfolio.weights)
    return portfolio, history, tail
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

On long circuits, `fuse_pauli_rotations` uses a Rust index of wire dependencies to find merge candidates. It keeps angle arithmetic in the symbolic IR and respects barriers and noncommuting rotations. Set `backend="rust"` to require the indexed traversal.

See [docs/interoperability.md](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md).

## Simulation, Backends, and Memory Safety

`UnifiedSimRouter` and `auto_simulate` route circuits to the backend that matches their structure, with no arbitrary software qubit cap:

| Engine | Best Fit |
| --- | --- |
| Dense statevector (`StatevectorBackend`) | Exact pure states within memory (`O(2^n)`) |
| IQP phase polynomial (`EngineKind.IQP_FWHT`) | Exact parity-phase circuit readouts via Walsh–Hadamard transforms |
| Dense density matrix (`DensityMatrixBackend`) | Exact noisy mixed states and Kraus channels (`O(4^n)`) |
| Tensor networks & MPS (`TensorNetworkSimulator`) | Low-to-moderate entanglement, with size determined by bond structure and memory |
| Clifford & stabilizer (`StimBackend`) | Clifford and QEC workloads |
| Sparse Pauli propagation (`PauliPropagationPlan`) | Sparse observables and controlled Pauli support growth, with single-word and multiword CPU kernels |
| Matrix-free thermal traces (`estimate_thermal_partition`) | Sparse Pauli Hamiltonians, including noncommuting and higher-order terms; stochastic partition and free-energy estimates |
| Symmetry subspace & VMC (`QuantumVMCSolver`) | Conserved-sector and neural-state variational problems |

The thermal estimator uses independent paired randomized exponential features ([arXiv:2612.17359](https://arxiv.org/abs/2612.17359)). It avoids dense Hilbert-space matrices and Trotter discretization, returns a normalized trace estimate and standard error, and removes identity energy and inactive wires analytically. The Rust implementation shares the multiword arena and uses independent worker streams. Low temperatures can lead to high variance; the logarithm of the sample mean is not an unbiased estimate. `QuantumBoltzmannMachine.estimate_partition_function` applies the same estimator to model couplings, including higher-order Pauli terms. This does not replace quantum Gibbs-state preparation or sampling.

### Error Handling

Dense simulation paths and full-state `openqml.quantumai` routines check memory budgets before allocation and raise `MemoryBudgetExceededError` instead of triggering an out-of-memory kill. Hardware execution surfaces `BackendUnavailableError` and `BackendJobError` explicitly.

### Hardware Adapters and Error Mitigation

Execution runs on compiled C99 / OpenMP / SIMD CPU kernels, pure NumPy, `CUDABackend`, `CuQuantumBackend`, `AerBackend`, Qiskit and Cirq executors, or custom QPU targets registered through `register_qpu_backend`. Built-in estimation and error mitigation include ZNE, PEC, CDR, readout mitigation, classical shadows, and adaptive amplitude estimation.

OpenQML is currently a general-purpose single-machine research and hybrid modeling library,
with an evolving distributed execution foundation. The longer-term engineering goal is
multi-node, multi-accelerator execution and broader hardware interoperability.
`MultiNodeStateSimulator` can use externally initialized PyTorch process groups; its
statevector engine supports arbitrary positive process-group sizes, nonuniform node
membership and capacity-weighted contiguous state shards. Equal binary shards keep
the rank/local permutation path; unequal shards use logical tiles and bounded
point-to-point block contractions. Each rank admits its own state and workspace
against the available memory. Accelerator binding uses the process
group's registered device transport; additional hardware paths require qualification.
The tensor-network engine also supports exact slice distribution over arbitrary rank
counts, with optional weighted allocation across ranks and replicated first-order gradients
in PyTorch hybrid models. Local worker spawning is not multi-host orchestration.
See [distributed execution](https://github.com/OpenQML-org/OpenQML/blob/main/docs/compute.md#distributed-statevector-execution)
for the current contract and limitations.

See [Compute](https://github.com/OpenQML-org/OpenQML/blob/main/docs/compute.md) and [Runtime](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md).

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
