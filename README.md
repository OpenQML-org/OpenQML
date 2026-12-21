# OpenQML

<p align="center">
  <img src="https://raw.githubusercontent.com/OpenUSA/OpenUSA/main/github_snake_nyu_3d.gif" alt="OpenUSA 3D Contribution Snake" width="100%" /><br/>
  <img src="https://raw.githubusercontent.com/OpenUSA/OpenUSA/main/quantum_formula_matrix.gif" alt="Quantum Mechanics LaTeX Stream" width="100%" />
</p>


OpenQML is an open-source Python library for **Quantum AI**, **quantum-classical hybrid deep learning**, **quantitative finance**, and **cross-framework quantum programming**.

The core package requires only NumPy, SciPy, `packaging`, and `psutil`. Hot numerical loops run through an optional C99 / OpenMP / SIMD CPU extension, with optional Triton CUDA and NVIDIA cuQuantum backends on Linux GPUs. All top-level symbols are lazily loaded from nine subpackages—`quantumai`, `qml`, `autodiff`, `finance`, `ir`, `interop`, `sim`, `compute`, and `runtime`—so `import openqml` stays fast even when PyTorch, JAX, Qiskit, or Stim are installed alongside it.

## Installation

Python 3.10+ is required.

```bash
python -m pip install -U openqml
```

Install optional extras for the frameworks or backends you plan to use:

```bash
python -m pip install "openqml[torch]"          # PyTorch
python -m pip install "openqml[jax]"            # JAX + Optax
python -m pip install "openqml[flax]"           # JAX + Flax + Optax
python -m pip install "openqml[qiskit]"         # Qiskit (also: aer, pennylane, cirq, qasm)
python -m pip install "openqml[stim]"           # Stim Clifford backend
python -m pip install "openqml[openfermion]"    # OpenFermion conversions
python -m pip install "openqml[gpu]"            # PyTorch + Triton CUDA on Linux x86-64
python -m pip install "openqml[cuquantum]"      # NVIDIA cuQuantum CUDA 12 on Linux
python -m pip install "openqml[cuquantum-cu13]" # NVIDIA cuQuantum CUDA 13 on Linux
python -m pip install "openqml[compute]"        # cotengra and autoray contraction paths
python -m pip install "openqml[all]"            # full integration stack
```

Inspect your local environment, native C99 kernels, and detected backends:

```bash
python -m openqml doctor --table
```

## 1. Quantum AI (`openqml.quantumai`)

`openqml.quantumai` builds learning, sequence transformation, and retrieval directly on quantum states, channels, and measurements rather than adapting Transformer attention or token-by-token autoregression. Data and parameters live in statevectors, density matrices, or Matrix Product States (MPS); evolution runs through completely positive trace-preserving (CPTP) Kraus maps and non-commuting operators; readout uses Born-rule collapse and generalized POVMs.

### Native Quantum-State Models

Conventional hybrid networks store weights in classical floating-point tensors and call quantum circuits only as local feature maps. `openqml.quantumai` provides four MPS-backed models that keep states and weights in compressed tensor-network form, with no hard-coded qubit ceiling:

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
```

- **`NativeQuantumStateAI`**: Encodes raw text or continuous vectors into normalized `n`-qubit MPS states using non-commuting brickwall `Ry`/`Rz`/`Rzz` entangling circuits. Trainable weights are stored directly as normalized MPS quantum states (`QuantumWeightState`) that can be inspected for fidelity and entanglement entropy, saved to disk via `save_quantum_weights`, and reloaded with `load_quantum_weights`. Inference runs via single-pass interference and Born-rule readout, and training updates states directly on the MPS / Fubini-Study manifold.
- **`QuantumStateSequenceAI`**: Performs conditional quantum-state learning and whole-register sequence readout. The trainable parameter is a joint MPS `|W⟩` spanning input and output registers. A query `|x⟩` projects onto `(⟨x| ⊗ I)|W⟩`, and measuring that fixed state produces an entire output register at once without a token predictor or autoregressive feedback loop.
- **`QuantumStateTransducer`**: Learns supervised, variable-length string transformations using a single shared normalized four-register state `W[input, output, left, right]`. Memory evolves either by controlled isometries or by postselected Bell projections into one output MPS, with all sequence positions sharing `W` and no output symbol feeding back as the next input.
- **`FullQuantumAI`** (imported from `openqml.quantumai`): Supports MPS-based document and vector retrieval through `ingest`, `ingest_vectors`, `ask`, and `predict_vector`, with optional polynomial filtering and observable mixtures.

```python
from openqml import QuantumStateTransducer, QuantumTransducerConfig

transducer = QuantumStateTransducer(
    QuantumTransducerConfig(bond_dim=4, trace_preserving=True, seed=7)
)
transducer.fit(["ab", "ba", "aa"], ["ba", "ab", "aa"], iterations=40)
print(transducer.generate("ab", seed=7))
```

### State Classification, Open-System Dynamics, and Geometry

Beyond the MPS models, `openqml.quantumai` provides building blocks for dense and factorized quantum state spaces:

- **Classification and channel readout**: `QuantumStateClassifier` classifies labeled statevectors, density matrices, or parameterized circuit outputs via `fit` and `predict`. `QuantumChannelReadout` compiles a learned joint POVM measurement through a noisy quantum channel so readout and recovery stay coupled. `CharacterQuantumEncoder` and `BornRulePOVMDecoder` handle ordered symbol encoding and POVM decoding, and `export_to_openqml_circuit` lowers learned parameterized layers back into standard `openqml.Circuit` objects.
- **Open-system evolution and recovery**: Direct Kraus channel application (`apply_cptp_channel` and `apply_kraus_ensemble`), continuous-time Lindblad rollouts, non-unitary LCHS evolution, and Petz transpose recovery maps (`petz_recovery_map` and `petz_self_heal`) for approximate channel reversal under noise.
- **Quantum information geometry and optimal transport**: Uhlmann fidelity, von Neumann entropy, Bures-Wasserstein barycenters and geodesics for mixed-state prototype estimation, entropic quantum optimal transport via dual block ascent, and classical-quantum information bottleneck solvers.
- **Operator synthesis, shadows, and research engines**: Generalized Quantum Signal Processing (`fit_gqsp_angles` and `gqsp_apply_operator`), median-of-means classical shadows, barren-plateau diagnostics, and zero-noise extrapolation. Higher-level research engines include `QuantumOmegaClosedLoop`, exact SLD-QFIM continual learning (`ZeroForgettingSU8ContinualEngine`), alternating Petz recovery and Knill-Laflamme coding (`AdaptiveMirroredPetzAndKLSeesaw`), denoised associative memory (`ClosedLoopQAMDenoisedPipeline`), few-shot and active learning on Bures barycenters (`ClosedLoopQuantumSSLAndActiveEngine`), equilibrium propagation, continuous-time quantum walk reasoning, and Floquet / holonomic memory models.

Any routine that allocates exponential full-statevectors or density matrices checks memory budgets upfront and raises `MemoryBudgetExceededError` rather than exhausting RAM silently. This subpackage is an active research codebase for simulated quantum state spaces, not a general-purpose language model.

Docs: [Quantum AI](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md)

## 2. Hybrid AI (`openqml.qml` and `openqml.autodiff`)

The hybrid stack integrates parameterized quantum circuits into PyTorch, JAX, Flax, and NumPy models so quantum parameters and classical network weights train under the same loss function and optimizer loop.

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

The same layer objects export to functional JAX via `.as_jax()`, returning a `(params, apply_fn)` pair, and to Flax Linen via `.as_flax()`. To swap a linear layer inside an existing PyTorch module without rewriting the model, call `embed_quantum_layer`. For plain NumPy array workflows, `QuantumClassifier`, `QuantumRegressor`, and `QuantumFeatureMap` expose standard `fit`, `score`, and `transform` methods; plain-named equivalents such as `HybridLinear`, `HybridMLP`, `HybridClassifier`, and `auto_layer` are also available.

### Layers, Sequence Blocks, and Low-Bit Adapters

`openqml.qml` covers both small-to-medium variational models and larger sequence architectures:

- **Variational and structured layers**: Data-reuploading layers, `MPSQuantumLayer`, projected quantum kernels, permutation-equivariant and graph convolution operators, quantum Boltzmann machines, quantum reservoir computing, and Lindblad / Born / diffusion circuit plans.
- **Sequence and Transformer-scale blocks**: `HybridQuantumTransformerBlock`, `HybridQuantumLM`, quantum Nystrom attention, unitary spectral and Hamiltonian state-space models, butterfly MoE layers, `QuantumRMSNorm`, and `QuantumSwiGLU`.
- **Quantum-inspired adapters and GPU kernels**: Matrix Product Operator linear and LoRA adapters (`MPOLinear` and `MPOLoRALinear`), butterfly orthogonal fine-tuning (`ButterflyOFTLinear`), NF4 blockwise quantization, adapter injection and merging utilities, and fused Triton kernels for Born-fidelity attention, unitary SSM scans, batched butterfly transforms, NF4 matmul, RMSNorm, and SwiGLU.

### Differentiation, Quantum Geometry, and Optimizers

`openqml.autodiff` matches gradient computation and parameter updates to the execution backend and state-space curvature:

- **Differentiation**: Native PyTorch and JAX autodiff, memory-efficient reversible adjoint differentiation (`AdjointPlan`, `adjoint_vjp`, `adjoint_jvp`), and hardware-compatible parameter-shift rules.
- **Manifold metrics and optimizers**: Exact quantum Fisher information and Fubini-Study metric tensors (`quantum_fisher` and `quantum_metric`), natural-gradient and Riemannian optimizers including `QuantumNaturalGradientOptimizer`, `DistanceAwareQNM`, `QuantumMuonOptimizer`, and `RiemannianStiefelAdamW`, plus `MuonOptimizer` and `SophiaOptimizer`.
- **Trainability diagnostics**: Empirical QNTK, effective dimension, KL expressibility, Meyer-Wallach entanglement, and quantum Fourier spectra.

Docs: [Models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md) · [Deep learning](https://github.com/OpenQML-org/OpenQML/blob/main/docs/deep-learning.md) · [Hybrid training](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md) · [Quantum geometry](https://github.com/OpenQML-org/OpenQML/blob/main/docs/native-geometry.md) · [Stateful & generative models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/frontier-models.md)

## 3. Quantitative Finance (`openqml.finance`)

`openqml.finance` provides numerical interfaces for constrained portfolio allocation, tail-risk estimation, nonlinear factor signals, and derivative pricing without requiring users to hand-encode Ising Hamiltonians. Classical numerical solvers remain available alongside circuit-based plans, and every returned object records the execution path that ran.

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

Core capabilities in `openqml.finance`:

- **Portfolio optimization and backtesting**: `QuantPortfolioOptimizer` and `optimize_cardinality_portfolio` support mean-variance objectives, position weight caps, cardinality constraints, turnover penalties, transaction costs, slippage, and rolling out-of-sample backtests.
- **Risk and alpha signals**: `QuantRiskEstimator` computes VaR, CVaR, realized volatility, and tail ratios; `QuantAlphaSignal` generates bounded nonlinear factor signals in `[-1, 1]`.
- **Amplitude estimation and derivative pricing**: `IterativeQuantumAmplitudeEstimator` provides MPS-backed iterative quantum amplitude estimation for wide pricing and risk circuits on CPUs, and `RoughBergomiQuantumPricer` handles rough-volatility option pricing.

Docs: [Finance](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md)

## 4. Circuit IR and Interoperability (`openqml.ir` and `openqml.interop`)

Instead of maintaining pairwise converters across quantum SDKs, OpenQML lowers programs into a shared intermediate representation built around `Circuit`, `CircuitBuilder`, symbolic `Parameter` and `Expression`, `Hamiltonian`, `SparseHamiltonian`, and `DynamicProgramIR`. That single IR connects **Qiskit**, **PennyLane**, **Cirq**, **OpenQASM 3**, and **OpenFermion**.

```python
import openqml as oq

angle = oq.Parameter("angle")
circuit = oq.Circuit(2).h(0).ry(angle, 1).cx(0, 1)

plan = oq.plan_conversion(circuit, target="openqasm3")
for artifact in plan.iter_exports([{"angle": 0.1}, {"angle": 0.4}]):
    print(artifact.value)
```

### Conversion and Verification (`openqml.interop`)

`convert` and `plan_conversion` translate circuits across ecosystems while preserving symbolic parameters, wire order, and measurement semantics. Conversion plans can be prepared once and reused across parameter batches or partial bindings. Before converting, `diagnose` and `interop_capabilities` check target support for mid-circuit measurements, classical branches, and loops so unsupported constructs raise explicit diagnostics rather than silently altering behavior. `semantic_diff`, `prove_equivalence`, and `CircuitEquivalenceChecker` verify circuit equivalence across transformations.

### Compilation, Synthesis, and Fault-Tolerant Tooling (`openqml.ir`)

The compiler stack includes gate transpilation and decomposition via KAK, ZYZ, and quantum Shannon decompositions; circuit optimization via Pauli-rotation fusion, ZX-calculus rewriting (`optimize_zx`), and observable lightcone reduction; algebraic and algorithmic analysis via dynamical Lie algebra computation (`compute_dla`), QSP phase finding, QSVT transforms, and circuit cutting; serialization to QIR and JSON IR; and fault-tolerant qLDPC tooling including `BivariateBicycleCode`, `BPOSDDecoder`, and `LatticeSurgeryCompiler`.

Docs: [Interoperability](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md)

## 5. Simulation, Compute, and Runtime (`openqml.sim`, `openqml.compute`, `openqml.runtime`)

Dense statevector simulation hits an exponential `2^n` memory wall around 25–30 qubits. OpenQML removes arbitrary software qubit limits across its engines—keeping lower bounds only where the mathematics requires them, such as bipartite entanglement entropy or circuit cutting—and dispatches workloads via `UnifiedSimRouter` and `auto_simulate` to the representation that fits the circuit's structure:

| Engine / Representation | Typical Scaling | Primary Classes |
| --- | --- | --- |
| Dense statevector | Exact small-to-medium pure states (`O(2^n)`) | `StatevectorBackend`, `CheckpointStatevectorSimulator`, `DistributedStateSimulator`, `MultiNodeStateSimulator` |
| Dense density matrix | Exact noisy mixed states and channels (`O(4^n)`) | `DensityMatrixBackend`, `NoisyDensityExecutor`, `QuantumTrajectoryPlan` |
| Tensor networks & MPS | Hundreds of qubits at low-to-moderate entanglement | `TensorNetworkSimulator`, `TensorTrainState`, `TensorTrainOperator`, `MPSVariationalTrainer` |
| Clifford & extended stabilizer | Thousands of qubits for Clifford and QEC workloads | `StimBackend`, `ExtendedStabilizerPlan` |
| Sparse Pauli propagation | Up to tens of thousands of qubits for sparse observables | `PauliPropagationPlan`, `SparsePauliPlan`, `SparsePauliLindbladModel` |
| Symmetry subspace & VMC | Conserved-sector and neural-state variational problems | `SymmetrySubspaceSimulator`, `QuantumVMCSolver` |

Every dense execution path enforces explicit memory-budget guards and fails fast with `MemoryBudgetExceededError` instead of triggering an out-of-memory kill.

Hardware and runtime adapters cover native C99 / OpenMP / SIMD CPU kernels, NumPy, `CUDABackend`, `CuQuantumBackend`, `AerBackend`, Qiskit and Cirq executors, and custom QPU registration via `QPUBackend` and `register_qpu_backend`. Built-in estimation and error-mitigation workflows include ZNE, PEC, CDR, readout mitigation, classical shadows (`ShadowEstimatorPlan`), and adaptive amplitude estimation (`AdaptiveAmplitudeEstimationPlan`).

Docs: [Compute](https://github.com/OpenQML-org/OpenQML/blob/main/docs/compute.md) · [Runtime](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md)

## Command-Line Interface

Installing `openqml` registers the `openqml` CLI (also runnable as `python -m openqml`):

```bash
openqml doctor --table            # Check CPU kernels, ML frameworks, and backends
openqml info                      # Show version, acceleration, and recommended backend
openqml quickstart                # Run an end-to-end auto-backend check
openqml inspect circuit.json      # Report qubit width, parameters, and operation counts
openqml optimize circuit.json     # Optimize and lower to a target gate basis
openqml convert circuit.json      # Convert between OpenQML JSON and OpenQASM 2/3
openqml resources circuit.json    # Estimate memory and compute footprint
```

## Documentation & License

- [10-Minute Guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md)
- [Python API Reference](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md)
- [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples)
- [Contributing](https://github.com/OpenQML-org/OpenQML/blob/main/CONTRIBUTING.md)
- [Apache 2.0 License](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
