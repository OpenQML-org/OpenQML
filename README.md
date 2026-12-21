# OpenQML

<p align="center">
  <img src="https://raw.githubusercontent.com/OpenUSA/OpenUSA/main/github_snake_nyu_3d.gif" alt="OpenUSA 3D Contribution Snake" width="100%" /><br/>
  <img src="https://raw.githubusercontent.com/OpenUSA/OpenUSA/main/quantum_formula_matrix.gif" alt="Quantum Mechanics LaTeX Stream" width="100%" />
</p>

[[https://img.shields.io/pypi/v/openqml.svg]](https://pypi.org/project/openqml/)
[[https://img.shields.io/pypi/pyversions/openqml.svg]](https://pypi.org/project/openqml/)
[[https://img.shields.io/badge/License-Apache_2.0-blue.svg]](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)

[Website](https://openqml.org/) · [10-Minute Guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) · [API Reference](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) · [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples) · [PyPI](https://pypi.org/project/openqml/)

OpenQML is an open-source Python library for **Quantum AI**, **quantum-classical hybrid deep learning**, **quantitative finance**, and **cross-framework quantum programming**.

Most quantum software stacks break down along a sharp boundary: circuit SDKs stop at gate construction and small-scale statevector simulation, while deep learning frameworks treat quantum circuits as opaque black boxes glued on through brittle bridges that lack quantum information geometry and hit an exponential memory wall around 25–30 qubits. OpenQML addresses both layers in a single codebase, connecting native quantum-state learning models, hybrid automatic differentiation, a unified circuit IR, and structure-aware simulation that scales from one qubit to arbitrarily wide systems whenever the circuit or observable admits a compact representation.

The core package depends only on NumPy, SciPy, `packaging`, and `psutil`, backed by an optional C99 / OpenMP / SIMD (`AVX-512`, `AVX2`, `NEON`) CPU extension and optional Triton CUDA / NVIDIA cuQuantum execution. All top-level symbols are lazily loaded from nine subpackages (`quantumai`, `qml`, `autodiff`, `finance`, `ir`, `interop`, `sim`, `compute`, `runtime`), so `import openqml` stays lightweight even when PyTorch, JAX, Qiskit, or Stim are installed in the same environment.

## Installation

Python 3.10+ is required.

```bash
python -m pip install -U openqml
```

Install optional extras for the frameworks or backends you use:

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
python -m pip install "openqml[compute]"        # cotengra / autoray contraction path search
python -m pip install "openqml[all]"            # full integration stack
```

Inspect your local environment, native C99 kernels, and available backends:

```bash
python -m openqml doctor --table
```

## 1. Quantum AI (`openqml.quantumai`)

`openqml.quantumai` formulates learning, sequence transformation, retrieval, and inference directly in the mathematical objects of quantum mechanics rather than adapting Transformer attention or token-by-token autoregression. Representations live in statevectors, density matrices, and matrix product states (MPS); evolution is driven by completely positive trace-preserving (CPTP) channels and non-commuting operators; readout is performed via Born-rule collapse and generalized POVMs; and memory, recovery, and optimization are structured by Petz recovery maps and Bures / Fubini-Study geometry.

### Native Quantum-State Models (MPS, Non-Autoregressive)

Rather than storing weights in classical floating-point tensors or generating outputs one autoregressive token at a time, `openqml.quantumai` provides four native MPS quantum-state models with no hard-coded qubit ceiling:

- **`NativeQuantumStateAI`** (`NativeQuantumAIConfig`, `QuantumWeightState`): Trainable quantum-state prototype model. Inputs (text or continuous vectors) are encoded via `encode_input` / `to_circuit` into normalized `n`-qubit MPS states using non-commuting brickwall `Ry`/`Rz`/`Rzz` entangling circuits. All trainable weights are stored directly as normalized MPS quantum states (`save_quantum_weights`, `load_quantum_weights`, `verify_quantum_weights`, `weight_fidelity_matrix`, `weight_entanglement_entropies`), inference runs via single-pass interference and Born-rule readout (`predict`, `ask`), and training updates states directly on the MPS / Fubini-Study manifold (`fit`, `train_step`).
- **`QuantumStateSequenceAI`** (`QuantumSequenceConfig`, `QuantumSequenceOutput`): Conditional quantum-state learning and whole-register sequence readout. The trainable parameter is a joint MPS `|W⟩` spanning input and output registers; a query `|x⟩` projects to `(⟨x| ⊗ I)|W⟩` (`condition`, `output_state`, `generate`), and measuring that fixed state yields a complete output register with no token predictor or autoregressive feedback.
- **`QuantumStateTransducer`** (`QuantumTransducerConfig`): Supervised, variable-length string transformations driven by a single shared normalized four-register quantum state `W[input, output, left, right]`. Memory evolves by controlled isometries or postselected Bell projections (`fit`, `encode_input`, `transfer_instrument`, `condition`, `condition_state`), returning a single output MPS without feeding output symbols back as inputs.
- **`FullQuantumAI`** (`FullQuantumAIConfig`, `FullQuantumAnswer`): MPS-based document and vector retrieval (`ingest`, `ask`, `fit`, `encode_to_mps`, `ingest_vectors`, `predict_vector`, `batch_predict_vectors`, `score_vectors`, `fit_vectors`).

### Encoders, Channels, Geometry, and Research Engines

- **Classifiers, channel readout, and circuit lowering**: `QuantumStateClassifier` classifies labeled statevectors, density matrices, or parameterized circuit outputs (`oq.QuantumStateClassifier().fit(X, y)`). `QuantumChannelReadout` compiles a learned joint POVM measurement through a noisy quantum channel (`evolve`, `recover`, `probabilities`, `measure`). `CharacterQuantumEncoder`, `CharacterQuantumVocabulary`, and `BornRulePOVMDecoder` handle sequence-ordered symbol encoding and POVM decoding, while `export_to_openqml_circuit` lowers parameterized layers back into standard `openqml.Circuit` objects.
- **Channels, recovery, and open-system dynamics**: `apply_cptp_channel`, `apply_kraus_ensemble`, `petz_recovery_map`, `petz_self_heal`, `lindblad_cptp_world_rollout`, and `lchs_nonunitary_evolve` implement trace-preserving evolution, Petz recovery, and non-unitary dynamics.
- **Quantum information geometry and optimal transport**: `uhlmann_fidelity`, `von_neumann_entropy`, `bures_wasserstein_barycenter`, `bures_wasserstein_geodesic`, `entropic_qot_dual_block_ascent`, and `qib_cq_bottleneck_solver` support density-matrix prototype estimation and information-bottleneck analysis.
- **Operator synthesis and diagnostics**: `fit_gqsp_angles`, `gqsp_apply_operator`, `robust_classical_shadows_mom`, `diagnose_barren_plateau`, and `zne_extrapolate`.
- **Research architectures**: `QuantumOmegaClosedLoop`, continual learning with exact SLD-QFIM geometry (`ZeroForgettingSU8ContinualEngine`), alternating Petz recovery and Knill-Laflamme coding (`AdaptiveMirroredPetzAndKLSeesaw`), subspace and barycenter few-shot / active learning (`ClosedLoopQuantumSSLAndActiveEngine`), denoised associative memory (`ClosedLoopQAMDenoisedPipeline`), equilibrium propagation (`QuantumEquilibriumPropTrainer`), and physics-motivated memory and reasoning models (`PetzBayesianRetrodictionEngine`, `CTQWMultiHopReasoner`, `BosonicKerrCatReservoirEngine`, `FloquetTimeCrystalMemory`, `HolonomicWilczekZeeMemory`). Modules touching exponential full-state spaces enforce explicit memory-budget guards (`MemoryBudgetExceededError`) rather than silently exhausting RAM.

This subpackage uses the C99 CPU extension when compiled, falls back to NumPy otherwise, and supports optional Triton CUDA kernels for batched complex matrix operations, channel evolution, and state distances. It is an active research codebase focused on simulated quantum state spaces, not a general-purpose language model.

Docs: [Quantum AI](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md)

## 2. Hybrid AI (`openqml.qml` and `openqml.autodiff`)

Training quantum-classical models in practice usually hits two bottlenecks: awkward gradient plumbing between quantum simulators and deep learning frameworks, and slow convergence when Euclidean optimizers are applied to curved quantum state manifolds. The hybrid stack embeds parameterized quantum circuits directly into PyTorch, JAX, Flax, and NumPy computation graphs so quantum parameters and classical weights train end-to-end under the same loss function.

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

The same layer objects export to JAX via `.as_jax()` (returning `(params, apply_fn)`) and to Flax Linen via `.as_flax()`. To swap a linear layer inside an existing PyTorch module, call `embed_quantum_layer(mlp, capacity="medium", residual=True, seed=42)`. For array-based workflows, `QuantumClassifier`, `QuantumRegressor`, and `QuantumFeatureMap` follow a scikit-learn-like `fit` / `score` / `transform` interface; plain-named equivalents (`HybridLinear`, `HybridResidualBlock`, `HybridMLP`, `HybridClassifier`, `HybridRegressor`, `auto_layer`) are also exported.

What is implemented under `openqml.qml` and `openqml.autodiff`:

- **Structured layers and architectures**: `HybridArchitecture`, `DataReuploadingLayer`, `MPSQuantumLayer`, `ProjectedQuantumKernel`, `QuantumBoltzmannMachine`, `QuantumReservoirComputer`, `QuantumGraphOperator` (`build_torch_quantum_graph_conv`), `LindbladPlan`, `BornCircuitPlan`, and `QuantumDiffusionPlan`.
- **Sequence and Transformer-scale blocks**: `HybridQuantumTransformerBlock`, `HybridQuantumLM` (`HybridLMConfig`), `TorchQuantumNystromAttention`, `TorchUnitarySpectralSSM`, `build_torch_hamiltonian_ssm` / `jax_hamiltonian_ssm`, `QuantumButterflyMoE`, `QuantumRMSNorm`, and `QuantumSwiGLU`.
- **Quantum-inspired adapters and low-bit kernels**: `MPOLinear`, `MPOLoRALinear`, `ButterflyOFTLinear`, `MPOQuantizedLoRALinear`, `inject_quantum_adapters`, `merge_quantum_adapters`, NF4 blockwise quantization (`quantize_nf4_blockwise`, `dequantize_nf4_blockwise`), and Triton kernels (`triton_born_fidelity_attention`, `triton_unitary_ssm_scan`, `triton_batched_butterfly_apply`, `triton_nf4_linear`, `triton_rmsnorm`, `triton_swiglu`).
- **Differentiation, geometry, and optimizers**: PyTorch and JAX autodiff, memory-efficient reversible adjoint differentiation (`AdjointPlan`, `adjoint_vjp`, `adjoint_jvp`), hardware-compatible `parameter_shift`, exact quantum Fisher and Fubini-Study metrics (`quantum_fisher`, `quantum_metric`), geometry-aware and second-order optimizers (`QuantumNaturalGradientOptimizer`, `DistanceAwareQNM`, `QuantumMuonOptimizer`, `RiemannianStiefelAdamW`, `MuonOptimizer`, `SophiaOptimizer`), and trainability diagnostics (`empirical_qntk`, `effective_dimension`, `expressibility_kl`, `meyer_wallach_entanglement`, `quantum_fourier_spectrum`).

Docs: [Models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md) · [Deep learning](https://github.com/OpenQML-org/OpenQML/blob/main/docs/deep-learning.md) · [Hybrid training](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md) · [Quantum geometry](https://github.com/OpenQML-org/OpenQML/blob/main/docs/native-geometry.md) · [Stateful & generative models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/frontier-models.md)

## 3. Quantitative Finance (`openqml.finance`)

`openqml.finance` exposes portfolio allocation under realistic constraints, tail-risk estimation, nonlinear factor signals, and derivative pricing through numerical interfaces built directly for quantitative workflows. Classical numerical solvers remain available alongside circuit-based plans, and each result records the execution path actually used.

```python
import numpy as np
from openqml import QuantPortfolioOptimizer, QuantRiskEstimator, QuantAlphaSignal

rng = np.random.default_rng(123)
returns = rng.normal([0.0003, 0.0011, 0.0014, -0.0001], [0.014, 0.011, 0.012, 0.015], size=(120, 4))

opt = QuantPortfolioOptimizer(risk_aversion=1.0, max_weight=0.6, cardinality=2, seed=42)
alloc = opt.optimize(returns)
bt = opt.backtest(returns, rebalance_every=20, lookback=60)
print(f"Backtest Sharpe: {bt.sharpe:.3f}, Max Drawdown: {bt.max_drawdown:.3%}")

risk = QuantRiskEstimator(confidence=0.95, n_paths=1024, seed=42).estimate(returns @ alloc.weights)
print(f"95% VaR: {risk.var:.4f}, 95% CVaR: {risk.cvar:.4f}")
```

Main interfaces include `QuantPortfolioOptimizer` and `optimize_cardinality_portfolio` (mean-variance allocation, position caps, cardinality constraints, turnover penalties, transaction costs, slippage, and rolling out-of-sample backtests returning `PortfolioAllocation`, `CardinalityPortfolioResult`, and `QuantBacktestSummary`), `QuantRiskEstimator` (`RiskSnapshot` with VaR, CVaR, volatility, tail ratio), `QuantAlphaSignal` (bounded nonlinear factor signals in `[-1, 1]`), MPS-backed iterative quantum amplitude estimation (`IterativeQuantumAmplitudeEstimator`, `IQAEResult`), and rough-volatility pricing (`RoughBergomiQuantumPricer`, `RoughBergomiParams`, `RoughVolPricingReport`).

Docs: [Finance](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md)

## 4. Circuit IR and Interoperability (`openqml.ir` and `openqml.interop`)

Rather than maintaining pairwise translators across a fragmented quantum ecosystem, OpenQML lowers programs into a single typed intermediate representation (`Circuit`, `CircuitBuilder`, symbolic `Parameter` and `Expression`, `Hamiltonian`, `SparseHamiltonian`, `SparsePauliString`, and `DynamicProgramIR`) that connects **Qiskit**, **PennyLane**, **Cirq**, **OpenQASM 3**, and **OpenFermion** (`from_openfermion`, `to_openfermion`).

```python
import openqml as oq

angle = oq.Parameter("angle")
circuit = oq.Circuit(2).h(0).ry(angle, 1).cx(0, 1)

plan = oq.plan_conversion(circuit, target="openqasm3")
for artifact in plan.iter_exports([{"angle": 0.1}, {"angle": 0.4}]):
    print(artifact.value)
```

Key utilities in `ir` and `interop`:

- **Conversion and semantic verification**: `convert`, `plan_conversion` (with partial binding via `bind(..., partial=True)`), `diagnose`, `interop_capabilities`, `semantic_diff`, `prove_equivalence`, and `CircuitEquivalenceChecker`. Unsupported host callbacks or control flow raise explicit diagnostics instead of silently altering program semantics.
- **Compilation, synthesis, and analysis**: `transpile`, `decompose`, `simplify`, `fuse_pauli_rotations`, `kak_decompose`, `zyz_decompose`, `qsd_decompose`, `optimize_zx` (ZX-calculus optimization), `lightcone_reduce`, `compute_dla` (dynamical Lie algebra analysis), `QSPPhaseFinder`, `QSVTTransform`, `CircuitCutter`, `export_qir`, `to_json_ir` / `from_json_ir`, and fault-tolerant tooling (`BivariateBicycleCode`, `BPOSDDecoder`, `LatticeSurgeryCompiler`).

Docs: [Interoperability](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md)

## 5. Simulation, Compute, and Runtime (`openqml.sim`, `openqml.compute`, `openqml.runtime`)

Dense statevector simulation hits an exponential `2^n` memory ceiling at a few dozen qubits. OpenQML removes arbitrary software qubit caps across its engines (retaining lower bounds only where mathematically required, such as multi-body interactions, bipartite entanglement entropy, or circuit cutting) and routes circuits to the mathematical representation that matches their structure:

- **Simulation engines**: Exact dense statevector (`StatevectorBackend`, `CheckpointStatevectorSimulator`, `DistributedStateSimulator`, `MultiNodeStateSimulator`) and density-matrix simulation (`DensityMatrixBackend`, `NoisyDensityExecutor`, `QuantumTrajectoryPlan`) guarded by `MemoryBudgetExceededError`; truncated tensor networks and MPS (`TensorNetworkSimulator`, `TensorTrainState`, `TensorTrainOperator`, `MPSVariationalTrainer`, `tt_dmrg_ground_state`) with vectorized sampling and classical shadows scaling to hundreds of qubits; Clifford and extended stabilizer simulation (`StimBackend`, `ExtendedStabilizerPlan`) scaling to thousands of qubits; native C99 multi-word sparse Pauli propagation (`PauliPropagationPlan`, `SparsePauliPlan`, `SparsePauliLindbladModel`) tracking sparse observables up to tens of thousands of qubits; variational Monte Carlo (`QuantumVMCSolver`); and symmetry-subspace simulation (`SymmetrySubspaceSimulator`). `UnifiedSimRouter` and `auto_simulate` dispatch execution automatically from circuit structure and memory limits.
- **Backends and hardware adapters**: Native C99 / OpenMP / SIMD (`AVX-512`, `AVX2`, `NEON`) CPU kernels, NumPy, `CUDABackend`, `CuQuantumBackend`, `StimBackend`, `AerBackend`, `QiskitEstimatorBackend`, `QiskitSamplerBackend`, `CirqDensityBackend`, and custom `QPUBackend` registration (`register_qpu_backend`, `auto_select_backend`, `list_backends`, `environment_report`).
- **Error mitigation and estimation**: `mitigate_zne`, `mitigate_pec`, `mitigate_cdr`, `ReadoutMitigation`, `ShadowEstimatorPlan`, `AdaptiveAmplitudeEstimationPlan`, and `AmplitudeEstimationPlan`.

Docs: [Compute](https://github.com/OpenQML-org/OpenQML/blob/main/docs/compute.md) · [Runtime](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md)

## Documentation & License

- [10-Minute Guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md)
- [Python API Reference](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md)
- [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples)
- [Contributing](https://github.com/OpenQML-org/OpenQML/blob/main/CONTRIBUTING.md)
- [Apache 2.0 License](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
