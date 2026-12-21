# OpenQML


[Website](https://openqml.org/) · [10-Minute Guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) · [API Reference](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) · [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples) · [PyPI](https://pypi.org/project/openqml/)

OpenQML is an open-source Python library for quantum AI, quantum-classical hybrid deep learning, quantitative finance, and cross-framework quantum programming.

The core package depends only on NumPy, SciPy, `packaging`, and `psutil`, backed by a C99 CPU extension in supported binary distributions and optional Triton CUDA / NVIDIA cuQuantum execution. All top-level symbols are lazily loaded from nine subpackages (`quantumai`, `qml`, `autodiff`, `finance`, `ir`, `interop`, `sim`, `compute`, `runtime`), so importing `openqml` stays lightweight even when optional SDKs are installed.

## Installation

Python 3.10+ is required.

```bash
python -m pip install -U openqml
```

Release wheels include the native CPU kernels on supported CPython/Linux,
macOS, and Windows architectures. If no compatible wheel is available, pip
builds from the source distribution; a missing or incompatible compiler leaves
the NumPy/SciPy implementation available. To require a precompiled OpenQML wheel:

```bash
python -m pip install --only-binary=openqml openqml
```

Source builds try the native extension by default. Set
`OPENQML_REQUIRE_NATIVE=1` to fail rather than fall back, or
`OPENQML_PURE_PYTHON=1` for an explicitly portable source build. Check the
selected execution path with `python -m openqml doctor --table`.

Install optional extras for the frameworks or backends you use:

```bash
python -m pip install "openqml[torch]"      # PyTorch
python -m pip install "openqml[jax]"        # JAX + Optax
python -m pip install "openqml[flax]"       # JAX + Flax + Optax
python -m pip install "openqml[qiskit]"     # Qiskit (also: aer, pennylane, cirq, qasm)
python -m pip install "openqml[stim]"       # Stim Clifford backend
python -m pip install "openqml[openfermion]"# OpenFermion conversions
python -m pip install "openqml[gpu]"        # PyTorch + Triton CUDA (Linux x86-64)
python -m pip install "openqml[cuquantum]"  # NVIDIA cuQuantum (Linux x86-64 / aarch64)
python -m pip install "openqml[compute]"    # cotengra / autoray contraction path search
python -m pip install "openqml[all]"        # full integration stack
```

Inspect your local environment, native C99 kernels, and available backends:

```bash
python -m openqml doctor --table
```

## 1. Quantum AI (`openqml.quantumai`)

`QuantumStateTransducer` learns string transformations from paired examples.
It encodes input characters as quantum basis states, shares a normalized
complex weight state across positions and measures the entire output register.
It also accepts entangled inputs. The model uses neither attention nor a
next-token predictor. Set `trace_preserving=True` in `QuantumTransducerConfig`
to train a causal [quantum memory channel](docs/quantum-ai.md#trace-preserving-memory-channel)
without postselection. The [projection model](docs/quantum-ai.md#projected-shared-state)
can also fit transformations that use later input symbols to determine earlier outputs.

`QuantumStateSequenceAI` learns a joint input/output state for text or numeric
inputs. Its UTF-8 output register grows with the training targets unless a
width is supplied. `NativeQuantumStateAI` learns a quantum prototype for
each class. All three start without training examples or answers.

`QuantumChannelReadout` learns its measurement from the Bures prototypes of
a fitted classifier. It combines ordered unitary evolution, a CPTP noise
channel and Petz recovery into one joint POVM. The Born probabilities can be
evaluated on selected wires of either sequence model. See
[channels and joint measurement](docs/quantum-ai.md#channels-and-joint-measurement).

These models simulate quantum states on classical hardware. Tensor storage
depends on the alphabet, entanglement, and register widths. Dense states
can grow exponentially. The memory policy estimates the working space
before allocating large tensors. Simulation results do not establish a
hardware speedup or general language ability.

Key components in `openqml.quantumai`:

- **Encoders, classifiers, and readouts**: `QuantumStateClassifier` classifies labeled statevectors, density matrices, or parameterized circuit outputs (`oq.QuantumStateClassifier().fit(X, y)`). `CharacterQuantumEncoder`, `CharacterQuantumVocabulary`, and `BornRulePOVMDecoder` handle sequence-ordered symbol encoding and POVM decoding, while `export_to_openqml_circuit` converts parameterized layers back into standard `openqml.Circuit` objects.
- **Channels, recovery, and open-system dynamics**: `apply_cptp_channel`, `apply_kraus_ensemble`, `petz_recovery_map`, `petz_self_heal`, `lindblad_cptp_world_rollout`, and `lchs_nonunitary_evolve` implement trace-preserving evolution, Petz recovery, and non-unitary dynamics.
- **Quantum information geometry and optimal transport**: `uhlmann_fidelity`, `von_neumann_entropy`, `bures_wasserstein_barycenter`, `bures_wasserstein_geodesic`, `entropic_qot_dual_block_ascent`, and `qib_cq_bottleneck_solver` support density-matrix prototype estimation and information-bottleneck analysis.
- **Operator synthesis and diagnostics**: `fit_gqsp_angles`, `gqsp_apply_operator`, `robust_classical_shadows_mom`, `diagnose_barren_plateau`, and `zne_extrapolate`.
- **Research architectures**: Modules for continual learning with exact SLD-QFIM geometry (`ZeroForgettingSU8ContinualEngine`), alternating Petz recovery and Knill-Laflamme coding (`AdaptiveMirroredPetzAndKLSeesaw`), subspace/barycenter few-shot and active learning (`ClosedLoopQuantumSSLAndActiveEngine`), denoised associative memory (`ClosedLoopQAMDenoisedPipeline`), equilibrium propagation (`QuantumEquilibriumPropTrainer`), and physics-motivated memory/reasoning models (`PetzBayesianRetrodictionEngine`, `CTQWMultiHopReasoner`, `BosonicKerrCatReservoirEngine`, `FloquetTimeCrystalMemory`, `HolonomicWilczekZeeMemory`).

This module uses the C99 CPU extension when compiled, falls back to NumPy otherwise, and supports optional Triton CUDA kernels for batched complex matrix operations, channel evolution, and state distances. It is an active research codebase focused on simulated quantum state spaces, not a general-purpose language model.

Docs: [Quantum AI](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md)

## 2. Hybrid AI (`openqml.qml` and `openqml.autodiff`)

The hybrid stack integrates parameterized quantum circuits into PyTorch, JAX, Flax, and NumPy models so quantum and classical weights train under the same loss function.

```python
import torch
import torch.nn as nn
from openqml import QuantumLinear, QuantumResidualBlock

model = nn.Sequential(
    nn.Linear(16, 8),
    QuantumResidualBlock(8, circuit_shape=(6, 2), seed=42).to_torch(),
    QuantumLinear(8, 2, circuit_shape=(4, 1), seed=42).to_torch(),
)

x = torch.randn(16, 16)
logits = model(x)
logits.sum().backward()
```

The same layer objects export to JAX via `.as_jax()` (returning `(params, apply_fn)`) and to Flax Linen via `.as_flax()`. To swap a linear layer inside an existing PyTorch module, call `embed_quantum_layer(mlp, circuit_shape=(6, 2), residual=True, seed=42)`. For array-based workflows, `QuantumClassifier`, `QuantumRegressor`, and `QuantumFeatureMap` follow a scikit-learn-like `fit` / `score` / `transform` / `kernel_matrix` interface; plain-named equivalents (`HybridLinear`, `HybridResidualBlock`, `HybridMLP`, `HybridClassifier`, `HybridRegressor`, `auto_layer`) are also exported.

What is implemented under `openqml.qml` and `openqml.autodiff`:

- **Structured layers and architectures**: `HybridArchitecture`, `DataReuploadingLayer`, `MPSQuantumLayer`, `ProjectedQuantumKernel`, `QuantumBoltzmannMachine`, `QuantumReservoirComputer`, `QuantumGraphOperator` (`build_torch_quantum_graph_conv`), `LindbladPlan`, `BornCircuitPlan`, and `QuantumDiffusionPlan`.
- **Sequence and Transformer-scale blocks**: `HybridQuantumTransformerBlock`, `HybridQuantumLM` (`HybridLMConfig`), `TorchQuantumNystromAttention`, `TorchUnitarySpectralSSM`, `build_torch_hamiltonian_ssm` / `jax_hamiltonian_ssm`, `QuantumButterflyMoE`, `QuantumRMSNorm`, and `QuantumSwiGLU`.
- **Quantum-inspired adapters and low-bit kernels**: `MPOLinear`, `MPOLoRALinear`, `ButterflyOFTLinear`, `MPOQuantizedLoRALinear`, `inject_quantum_adapters`, `merge_quantum_adapters`, NF4 blockwise quantization (`quantize_nf4_blockwise`, `dequantize_nf4_blockwise`), and Triton kernels (`triton_born_fidelity_attention`, `triton_unitary_ssm_scan`, `triton_batched_butterfly_apply`, `triton_nf4_linear`, `triton_rmsnorm`, `triton_swiglu`).
- **Differentiation, geometry, and optimizers**: PyTorch/JAX autodiff, reversible adjoint differentiation (`AdjointPlan`, `adjoint_vjp`, `adjoint_jvp`), parameter-shift (`parameter_shift`), exact quantum Fisher / Fubini-Study metrics (`quantum_fisher`, `quantum_metric`), `QuantumNaturalGradientOptimizer`, `DistanceAwareQNM`, `QuantumMuonOptimizer`, `RiemannianStiefelAdamW`, `MuonOptimizer`, `SophiaOptimizer`, and diagnostics (`empirical_qntk`, `effective_dimension`, `expressibility_kl`, `meyer_wallach_entanglement`, `quantum_fourier_spectrum`).

Docs: [Models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md) · [Deep learning](https://github.com/OpenQML-org/OpenQML/blob/main/docs/deep-learning.md) · [Hybrid training](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md) · [Quantum geometry](https://github.com/OpenQML-org/OpenQML/blob/main/docs/native-geometry.md) · [Stateful & generative models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/frontier-models.md)

## 3. Quantitative Finance (`openqml.finance`)

`openqml.finance` focuses on portfolio allocation under constraints, tail-risk estimation, nonlinear factor signals, and derivative pricing, keeping classical numerical solvers alongside circuit-based plans and reporting which execution path ran.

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

Main interfaces include `QuantPortfolioOptimizer` (mean-variance allocation, position caps, cardinality constraints, turnover, transaction costs, slippage, and rolling out-of-sample backtests returning `PortfolioAllocation` and `QuantBacktestSummary`), `QuantRiskEstimator` (VaR, CVaR, volatility, tail ratio), `QuantAlphaSignal` (bounded nonlinear factor signals in `[-1, 1]`), iterative quantum amplitude estimation (`IQAEResult`), and rough-volatility pricing (`RoughBergomiQuantumPricer`, `RoughBergomiParams`).

Docs: [Finance](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md)

## 4. Circuit IR and Interoperability (`openqml.ir` and `openqml.interop`)

Instead of writing pairwise converters for every quantum SDK, OpenQML lowers programs into a common IR (`Circuit`, `CircuitBuilder`, `Parameter`, `Expression`, `Hamiltonian`, `SparseHamiltonian`, `DynamicProgramIR`) that connects **Qiskit**, **PennyLane**, **Cirq**, **OpenQASM 3**, and **OpenFermion** (`from_openfermion`, `to_openfermion`).

```python
import openqml as oq

angle = oq.Parameter("angle")
circuit = oq.Circuit(2).h(0).ry(angle, 1).cx(0, 1)

plan = oq.plan_conversion(circuit, target="openqasm3")
for artifact in plan.iter_exports([{"angle": 0.1}, {"angle": 0.4}]):
    print(artifact.value)
```

Key utilities in `ir` and `interop`:

- **Conversion and validation**: `convert`, `plan_conversion` (with partial binding via `bind(..., partial=True)`), `diagnose`, `interop_capabilities`, `semantic_diff`, `prove_equivalence`, and `CircuitEquivalenceChecker`. Unsupported host callbacks or control flow raise explicit diagnostics rather than silently changing program semantics.
- **Compilation and analysis**: `transpile`, `decompose`, `simplify`, `fuse_pauli_rotations`, `kak_decompose`, `zyz_decompose`, `qsd_decompose`, `optimize_zx`, `lightcone_reduce`, `compute_dla`, `QSPPhaseFinder`, `QSVTTransform`, `CircuitCutter`, `export_qir`, `to_json_ir` / `from_json_ir`, and fault-tolerant tooling (`BivariateBicycleCode`, `BPOSDDecoder`, `LatticeSurgeryCompiler`).

Docs: [Interoperability](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md)

## 5. Simulation, Compute, and Runtime (`openqml.sim`, `openqml.compute`, `openqml.runtime`)

All higher-level modules share one simulation and dispatch layer:

- **Simulation engines**: Dense statevector (`statevector`, `CheckpointStatevectorSimulator`, `DistributedStateSimulator`), density matrix (`density_matrix`, `NoisyDensityExecutor`, `QuantumTrajectoryPlan`), tensor networks and MPS (`TensorNetworkSimulator`, `TensorTrainState`, `MPSVariationalTrainer`, `tt_dmrg_ground_state`), sparse Pauli propagation (`PauliPropagationPlan`, `SparsePauliPlan`), extended stabilizer (`ExtendedStabilizerPlan`), and symmetry-subspace simulation (`SymmetrySubspaceSimulator`). `UnifiedSimRouter` and `auto_simulate` select an execution path from circuit structure and memory limits.
- **Backends and hardware adapters**: Native C99 CPU kernels, NumPy, `CUDABackend`, `CuQuantumBackend`, `StimBackend`, `AerBackend`, `QiskitEstimatorBackend`, `QiskitSamplerBackend`, `CirqDensityBackend`, and custom `QPUBackend` registration (`register_qpu_backend`, `auto_select_backend`).
- **Error mitigation and estimation**: `mitigate_zne`, `mitigate_pec`, `mitigate_cdr`, `ReadoutMitigation`, `shadow_estimate`, and `estimate_adaptive`.

Docs: [Compute](https://github.com/OpenQML-org/OpenQML/blob/main/docs/compute.md) · [Runtime](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md)

## Documentation & License

- [10-Minute Guide](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md)
- [Python API Reference](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md)
- [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples)
- [Contributing](https://github.com/OpenQML-org/OpenQML/blob/main/CONTRIBUTING.md)
- [Apache 2.0 License](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)
