# Changes

## 0.76.3

- Fix native simulation and tensor-network readouts, including MPS discarded-weight reporting,
  batched Pauli phases, mixed-precision CUDA angles, and noisy trajectory sampling.
- Keep the identity coefficient exactly zero when propagating a traceless Pauli through
  a unitary gate.
- Apply autocast to PyTorch MPS readouts while retaining master-weight gradient dtypes. Keep
  JAX polar derivatives finite at repeated singular values in both differentiation modes.
- Keep graph input checks and geometry workspace estimates traceable in older PyTorch. Plan
  parameterized JAX circuits and check that direct execution receives bound parameters.
- Correct controlled-gate lowering, OpenQASM custom gate modifiers, QIR measurement outputs,
  and boundary cases in Clifford synthesis and pulse scheduling.
- Stabilize Black–Scholes prices, volatility and credit calculations, and portfolio risk
  estimates at extreme or degenerate inputs.
- Keep raw expression graphs compatible with binding and substitution, and restore model
  factory imports from `openqml.models`.

## 0.76.2

- Extend MPS simulation with overlap, local observables, TEBD, and higher-order PyTorch and JAX differentiation.
- Add native kernels for Clifford sampling, classical shadows, QAOA gradients, Ising costs, sparse products, and Walsh–Hadamard transforms.
- Add volatility, credit, portfolio, and execution models alongside circuit-based risk and optimization methods.
- Check state, gradient, dynamic-control, hardware-routing, and channel semantics across supported representations.
- Run accelerator checks with Triton separately from the CPU release suite and keep native sampling compatible with the probability kernel.
- Build the native extension with Python 3.10 and handle OpenMP scratch allocation failures without blocking worker threads.
- Use device-side loop counters in the Triton MPS and sparse kernels and reduce CSR rows in parallel tiles.

## 0.76.1

- Keep density-channel gradients inside full-graph capture on older PyTorch versions.
- Require the optional Triton dependency only for tests that use it.

## 0.76.0

- Reuse packed native gate tapes for repeated fixed circuits and cap the cacheable tape size.
- Keep broadcast and conjugate tensor views on the strided CUDA gate path.
- Preserve FP64 weights when exporting PyTorch checkpoints.
- Use LAPACK QR for larger MPS bond moves and apply the workspace policy to Schmidt splits.
- Route gates inside control-flow blocks and restore the block's incoming qubit layout.
- Reuse the loss-distribution preparation in IQAE risk estimates and bound CVaR by the loss support.
- Clean up the release checks, redundant test audits, examples, and package introduction.
- Probe the OpenMP features the kernels use so Windows can build the serial C extension.

## 0.75.0 (2026-12-09)

- `interop/transpile.py`, `ir/`: Fix custom 1Q basis lowering (`{u, cx}`, `{u3, cx}`, `{rx, rz}`) so non-basis gates do not pass through unlowered. Add memoized $O(V+E)$ DAG traversal in `ir/_structure.py`, control-depth guards in `ir/_control.py`, wire-arity checks in `PackedPaulis.apply`, lazy `LayerSpec` imports in `ir/templates.py`, and recursion/bit-width/multi-control bounds across `dynamic_lowering.py`, `universal_ir.py`, `qasm31.py`, and `qml/architecture.py`.
- `sim/`, `compute/`, `autodiff/`: Fix `_evolve_fused` in `sim/dense.py` to compare against an immutable `_DEFAULT_APPLY_MATRIX` reference so patched `_apply_matrix` hooks are respected. Enable `UnifiedSimRouter` auto-routing for noiseless effectful/control-flow circuits, add overflow checks in MPS/memory estimation, fix duplicate-index contraction validation in `compute/_contraction.py` and `_contraction_program.py`, and unify real-numeric and `bool`/`NaN`/empty-input validation across `sim/`, `compute/_tensor_train.py`, and `autodiff/`.
- `qml/`, `interfaces/`: Fix `bfloat16`/`float16` upcasting and Jacobian dtype promotion in `_jax_hybrid.py` and `_jax_stencil.py`, frozen-parameter handling in `_torch_training.py`, and `pickle` support for `QuantumLayer`, `JAXNativeBackend`, `TorchQuantumMoE`, and `QuantAlphaSignal`. Unify 0-batch validation, `seed` validation, `repr()`/summary formatting, and explicit `in_features` checks across `qml/dropin.py` and `quickstart.py`.
- `finance/`: Add `_torch_compiling()` guard in `finance/_array.py` to keep `torch.compile` tracing intact. Decouple tangent/normal subspace CG solves at extreme scales (`1e-12` to `1e12`) in `_tail_linear.py` and `_temporal.py`, fix L1 no-trade active-set refinement in `allocation.py`, and stabilize `multiperiod.py` and `execution_risk.py`.
- Concurrency, packaging, and exports: Add thread locks on global caches (`_EPSILON_NET_CACHE`, `_RZ_CACHE`, `_SK_SYNTHESIZER`, `_TORCH_LAYER_CLS`, `_FLAX_LAYER_CLS`, `_NUMPY_OPS_CACHE`). Sync all 676 public symbols in `_exports.PUBLIC`, add `-std=c99` and free-threaded `Py_LIMITED_API` guards in `setup.py`, and remove 4 unused private helpers.

## 0.74.0 (2026-12-08)

- `finance/`: Fix `prev_weights` 2D broadcasting in `DecisionFocusedWDROPlan.evaluate`, Woodbury dual norm ignoring `metric_factors` when `metric_diag is None`, and `euler_attribution` `searchsorted` underflow for `alpha <= 1e-12` in `stress_test.py`. Tighten `NaN`/`Inf`, singular/indefinite covariance, empty schedule, and `bool`/`np.bool_` validation across `hrp_bl`, `credit_xva`, `vol_surface`, `optimal_execution`, `signatures`, `stat_arb`, `regime_factor`, `copula`, `backtest_stats`, and `intraday_rl`.
- `interop/`: Fix `crx` Pauli-based computation lowering (`apply_cz` instead of `apply_cx`) and cancellation in `estimated_logical_error_rate` in `ftqc_lattice.py`. Add `ch` basis-gate lowering in `transpile.py`, `CXPowGate`/`CYPowGate` lowering and exact `sympy.pi` handling in `adapters/cirq.py`, and negative-term Pauli string round-tripping in `unified_executor.py`. Fix cross-partition `barrier` handling in `circuit_cutting.py` and `pulse_lowering.py`, collision-free SSA naming in `mlir_bridge.py`, unbound/non-finite checks in `gate_synthesis.py` and `semantic_diff.py`, and lazy `MissingDependencyError` reporting in `program.py`.
- `ir/`: Fix in-place Pauli metadata mutation on unmatched rotations in `fuse_pauli_rotations`, stabilize `QSPPhaseFinder._solve_lbfgs` initial step scaling and curvature checks, and fix `pow` differentiation on parameter-free nonlinear `Expression` nodes in `parameters.py`.
- `sim/`, `runtime/`: Stabilize exponential ZNE extrapolation on noisy flat data, fix linear ZNE variance propagation, and guard PEC `OverflowError` on large `log_gamma` in `error_mitigation.py`. Enforce `shots` validation in `_stabilizer.py`, zero-angle rotation folding in `_extended_stabilizer.py`, `max_qubits <= 64` in `subspace_sim.py`, and distinct physical wires in `CalibrationModel`.
- `autodiff/`, `qml/`: Add log-domain epsilon-scaling homotopy in `qschrodinger_bridge.py`. Fix NaN metric bypass in `qng.py`, `CosineWarmupSchedule` boundary at `warmup_steps == total_steps`, `float64` tolerance in `_sylvester.py`, and `reset()`/`state_dict()`/`load_state_dict()` in `MuonOptimizer` and `SophiaOptimizer`.
- Core and CLI: Reject complex/bool edge inputs in `_math.py` and `UnifiedHybridLayer`, normalize submodule roots in `_lazy.py`, add `--json` to `openqml doctor`, and normalize whitespace in `create_model`.

## 0.73.0 (2026-12-08)

- `qml/dropin.py`, `quickstart.py`, `qml/unified_hybrid.py`, `qml/activations.py`: Reconcile `QuantumLinear` and `QuantumResidualBlock` across `dropin.py` and `quickstart.py`, add `capacity="large"`, `hidden_dim`, `device`, and `dtype` defaults, export ML aliases (`HybridLinear`, `HybridResidualBlock`, `HybridMLP`, `HybridFeatureMap`, `HybridClassifier`, `HybridRegressor`, `auto_layer`, `embed_hybrid_layer`, `HybridRMSNorm`, `HybridSwiGLU`), add `pickle` support for PyTorch modules, and enforce contiguous tensors.
- `qml/model_zoo.py`, `qml/models.py`: Add standard ML constructor arguments (`d_model`, `in_features`, `out_features`, `num_classes`, `hidden_dim`, `capacity`) across high-level models and add `create_model` / `list_models` (`MoELayer`, `MoETransformer`, `MambaBlock`, `SequenceModel`, `GraphMessagePassing`, `GraphNeuralNet`, `LatentAttention`, `TestTimeReasoner`, `AssociativeMemory`, `SequenceMemory`, `NeuroSymbolicReasoner`, `TopologicalFeatureExtractor`).
- `finance/`: Accept standard financial arrays (`returns`, `prices`, `cov`, `expected_returns`, `spot`, `strike`, `rate`, `vol`, `maturity`, `confidence_level`, plain `dict` venues) across `dropin.py`, `api.py`, `credit_regime.py`, `derivatives_hedging.py`, `qdarkpool_routing.py`, `qthermo_contagion.py`, `qloschmidt_regime.py`, `rough_vol_iqae.py`, and `quantum_portfolio.py`. Add `optimize_cardinality_portfolio`, `CardinalityPortfolioResult`, and `.summary()` reports.
- `errors.py`, `cli.py`, `runtime/`, `benchmarks.py`: Add typo suggestions (`format_error_message`, `dimension_error`, `backend_error`, `dependency_error`), `hardware_summary()`, `auto_select_backend()`, and CLI subcommands `openqml info`, `openqml quickstart`, and `openqml benchmark`.
- Serialization and security: Bound register widths (`DEFAULT_MAX_REGISTER_BITS`), harden zip/NPZ archive checks against path traversal, symlinks, encrypted members, and zero-itemsize payloads, add `fsync` before atomic `os.replace`, remove top-level `jax` import in `_network_checkpoint.py`, and enforce unitary qubit caps in `qasm_roundtrip.py`.
- Concurrency: Add `_CACHES_LOCK` in `compute/_cache.py`, move `Future` completion and `PendingBatch.assemble()` outside locks, synchronize `PendingJob._track_breaker` and clone mutable metadata, fix TOCTOU budget retries and reservation leaks in `runtime/scheduler.py`, add read-only compiled matrices and single-flight compilation in `interop/jit_compiler.py`, and add `RLock` + atomic state commits in `qml/reservoir.py`.
- Autodiff and mixed precision: Fix mixed `(float32, float64)` rejection in `qml/interfaces/jax.py` under `JAX_ENABLE_X64=1`, add JAX `bfloat16` upcasting in `autodiff/_common.py`, route `autodiff/ntk.py` through `_numpy_value`, coerce list inputs in `CrossFrameworkQNode.as_jax_fn`, and guard `ctx.needs_input_grad` in `_torch_stencil.py`.
- Simulators and C99 kernels: Fix `size_t` overflow and negative buffer-length guards in `sim/_cpu_kernels.c`, add non-finite guards in `sim/tensor_ops.py`, fix `CUSTOM_KRAUS` arity handling in `sim/trajectories.py`, and add CPU fallbacks and `complex32`/mixed-dtype promotion across `sim/_device_ops.py`, `compute/kernel.py`, `compute/_norms.py`, `sim/_cuda.py`, and `sim/distributed_state.py`.
- Interop and compiler: Fix `qml.Barrier()` handling in PennyLane adapter, `IfElseOp` `num_clbits` in Qiskit adapter, multi-controlled conditional `reset` and register-level QASM 3 statements in `dynamic_lowering.py`, nested modifier regex and AST evaluator in `universal_ir.py`, exact `CH` and `CSWAP` Pauli generators in `ir/dla.py`, and strided feature folding when `input_dim > n_qubits` across `qrl.py`, `contrastive.py`, `qfederated.py`, `qcfm.py`, `qdiffusion.py`, `qspiking_ode.py`, and `qnas.py`.
- Cleanup and docs: Remove duplicate `ResourceEstimate` key in `_exports.py`, narrow `except Exception` in `qml/adapt.py`, remove unused `import math` in `autodiff/qnode.py`, update `README.md` and `docs/*.md`, and add `examples/pytorch_zero_physics.py` and `examples/quant_zero_physics.py`.

## 0.72.0

- `qml/qtda_topology.py`: Add `SimplicialComplex`, `PersistentTopologyReport`, `QuantumHodgeLaplacian`, and `QuantumTopologicalFeatureExtractor` for Hodge-Laplacian persistence spectra and Betti-number extraction.
- `ir/qinverse_design.py`: Add `DiscoveredHamiltonian`, `InverseCircuitDesigner`, `InverseDesignReport`, and `QuantumHamiltonianDiscovery` for target-state/unitary inverse synthesis and sparse Hamiltonian recovery.
- `finance/qdarkpool_routing.py`: Add `VenueLiquiditySpec`, `DarkPoolRoutingReport`, `DynamicSplitSlice`, `DynamicSplittingReport`, and `QuantumDarkPoolRouter` for adverse-selection-aware multi-venue order routing with Holevo leakage metrics.
- `qml/qneuro_symbolic.py`: Add `QuantumProposition`, `SymbolicQueryReport`, `ConceptFitReport`, `QuantumLogicReasoner`, and Birkhoff-von Neumann lattice / Sasaki / Luders effect-algebra operators.
- `README.md` and docs: Reorganize documentation around high-level PyTorch, JAX, and quant finance entry points (`QuantumLinear`, `QuantumResidualBlock`, `embed_quantum_layer`, `QuantumClassifier`, `QuantPortfolioOptimizer`).
- `sim/`, `compute/`, `runtime/`: Fix PEP-3118 unaligned native-endian buffer handling in `_cpu_kernels.c`, non-contiguous `z_masks` in `dense.py`, multi-chunk GPU OOM/cuStateVec/Triton fallback in `scheduler.py`, MPS peak-memory estimation in `router.py`, `gesdd -> gesvd` SVD fallback, non-ascending diagonal block transpose in `hpc_batch.py`, `iswap`/`cy`/`u` support in `_extended_stabilizer.py` and `pauli_prop.py`, full-identity handling in `_mps_readout.py`, `BudgetLedger` and `ExecutionProfile.check_fresh` finite validation, and channel-aware ZNE/CDR folding with physical spectral clamping in `error_mitigation.py`.
- `interop/`, `ir/`: Fix post-routing topology preservation, 3Q gate decomposition (`ccx`/`cswap`), non-basis 2Q lowering, multi-qubit `barrier`/channel handling, and symbolic routing commutativity in `transpile.py`; fix `QuantumJITCompiler` thread-safety and cache bounds; fix `lightcone_reduce` control-flow preservation, `CircuitEquivalenceChecker` default overrides, `semantic_diff` observable width checks, `pulse_lowering` extended gate decomposition, `mlir_bridge` sparse Hamiltonian and 1Q unitary lowering, `openqasm` thread-safe AST parsing and hex/bin switch masks, `_cirq_control` nested classical width, `qsvt` Chebyshev Gibbs clamping, `dla` controlled-gate generators, `self_healing_ansatz` saddle escape, `zx_opt` `-pi` phase sign and control-flow accounting, `parameters.py` `f(x)**0` differentiation, and `clifford_t`/`ftqc_lattice` `cp` rotation accounting.
- `qml/`, `autodiff/`: Fix `QuantumMoETransformer` `float16`/`bfloat16` RMSNorm/head overflow and thread-local routing state, `QuantumMoELayer` 3D sequence/non-contiguous support, `QuantumReservoirComputer` thread-safe autoregressive rollouts, `QuantumCircuitPruner` `__x_*` encoding-gate protection, `QuantumSchrodingerBridge` adaptive Anderson regularization, `qholonomic_rep` cancellation-free spread, `CrossFrameworkQNode` 4-term controlled-rotation shift rule and parameter-shape preservation, `QuantumNaturalGradientOptimizer` `spsa_diagonal` bypass and hyperparameter validation, and JAX/Flax `bfloat16`/`FrozenDict`/`ebm`/`kernels`/`equivariant`/`autoregressive` edge cases.
- `finance/`: Fix `QuantPortfolioOptimizer` FISTA L1 step scaling and extreme risk-aversion overflow, `DynamicTailRiskAllocator` EVaR logit/gradient overflow, `AllocationPlan` rank-deficient FISTA restart and active-set polish, `RegimeFactorPlan` finite checks and Cholesky jitter, `QuantumBasketPricer` distressed-spot finite-diff step, `df_dro` deadzone plateau midpoint, `credit_xva` `df=None` handling, `intraday_rl` PSD validation, `signatures` singular-Gram fallback, `_torch_linear`/`_torch_tail`/`_torch_temporal` mixed-precision dtype promotion, `MultiPeriodPlan` budget-scaled tolerances, and `WarmStartCVaRQAOAPlan`/`RecursiveQAOAPlan` feasibility guarantees.

## 0.71.0

- Harden `ir`, `autodiff`, `sim`, `compute`, `interop`, `qml`, `finance`, and `runtime` against `NaN`/`Inf` inputs, degenerate shapes, zero-variance edge cases, and precision drift.
- Add invariant verification tests covering unitarity, `adjoint_vjp` vs finite-difference parity, QFIM/Fubini-Study/QNTK symmetry and PSD checks, CPTP/Lindblad/MCWF/ZNE/PEC/Shadows, DLA/quantum kernels, tensor algebra, coherent risk ordering (`EVaR >= CVaR >= VaR`), Put-Call parity and Greeks, and portfolio neutrality.
- Optimize C99 OpenMP/AVX2 batch kernels, HPC batch and multi-node buffer reuse, tensor contraction LRU path caching and BLAS paths, JIT structural fingerprint caching and gate fusion, and `adjoint_vjp` state reuse.
- `autodiff/optimizers.py`: Add pure-NumPy `MuonOptimizer` (quintic Newton-Schulz orthogonal momentum), `SophiaOptimizer` (clipped diagonal curvature), and `CosineWarmupSchedule`.
- `qml/activations.py`: Add `QuantumRMSNorm` and `QuantumSwiGLU`.
- `ir/qsvt.py`, `ir/self_healing_ansatz.py`: Add `BlockEncoding`, `QSPPhaseFinder`, `QSVTTransform`, and `SelfHealingAnsatzCompiler` (backward lightcone pruning and function-preserving ansatz healing).
- `interop/qldpc.py`, `interop/ftqc_lattice.py`: Add `BivariateBicycleCode` (`[[72, 12, 6]]` and `[[144, 12, 12]]`), `BPOSDDecoder`, and 15-to-1 magic state distillation / lattice surgery spacetime resource estimation.
- `qml/`: Add `qmla_reasoning.py` (multi-head latent attention with KV-cache), `qinterference_memory.py` (interference retrieval and orthogonal-projection unlearning), `qcausal_discovery.py` (quantum mutual information DAG discovery and Lüders-projection interventions), `qcontextuality_game.py` (CHSH Tsirelson-bound checks and EWL games), `qholonomic_rep.py` (non-Abelian Wilczek-Zee holonomic loop representations), and `qschrodinger_bridge.py` (entropic optimal transport bridge).
- `finance/`: Add `rough_vol_iqae.py` (Rough Bergomi fractional volatility with QFT-free IQAE), `qthermo_contagion.py` (transverse-field Ising contagion and fidelity susceptibility), and `qloschmidt_regime.py` (Loschmidt echo and OTOC regime-shift indicators).
- `sim/`: Add `qinfo_bottleneck.py` (entanglement-spectrum adaptive compression and Holevo information bottleneck) and `nqs_vmc.py` (complex RBM neural quantum states with stochastic reconfiguration VMC).

## 0.70.0

- `qml/qgnn.py`: Add `QuantumMessagePassingLayer`, `QuantumGraphNeuralNet`, `GraphBatch`, and `QGNNGraphReport` with normalized adjacency message passing, node-permutation equivariance (`< 1e-11`), `adjoint_vjp` training, and lazy PyTorch/JAX/Flax wrappers.
- `finance/credit_regime.py`: Add `QuantumRegimeHMM` (Baum-Welch EM, Viterbi, quantum regime conditioning) and `DynamicTailRiskAllocator` (CVaR/EVaR with Born-policy gating, capped simplex projection, and causal walk-forward backtesting).
- `interop/qasm_roundtrip.py`, `interop/jit_compiler.py`: Add `transpile_to_basis` (`rz/sx/x/cx`, `u3/cx`, `h/s/t/cx`), `canonicalize_circuit`, `verify_cross_framework_roundtrip` (`F_proc > 1 - 1e-10` across `openqml`, `openqasm3`, `qir`, and `json_ir`), `opt_level=3` commuting rotation merging / ZYZ Euler fusion, and `CompiledKernelPlan.benchmark()`.
- `sim/tensor_train.py`, `sim/tensor_ops.py`: Add `TensorTrainState`, `TensorTrainOperator` (`from_pauli_sum`), `tt_from_dense`, `tt_to_dense`, `tt_inner`, `tt_add`, `tt_compress`, `tt_apply_mpo`, `O(n * chi^3)` `tt_expectation`, `batched_tensordot`, `tensor_norm_and_inner`, and `cp_als_decompose`.
- `sim/_cpu_kernels.c`, `sim/hpc_batch.py`, `sim/multi_node.py`: Add `apply_two_qubit_batch` (`Py_LIMITED_API=0x030B0000`), `HPCBatchSimulator.vjp_batch`, `fuse_and_profile`, `MultiNodeStateSimulator.fidelity_distributed`, and `evolve_trotter_distributed`.

## 0.69.0

- `sim/tensor_ops.py`, `sim/tensor_net.py`: Add `TensorContractionOptimizer` (`greedy` and `branch_and_bound` with memory-budgeted index slicing), `ncon_contract`, `mode_n_product`, `svd_truncate_tensor`, `tucker_decompose` (HOSVD + HOOI), and `TensorNetworkSimulator.overlap`, `fidelity`, and `cost_report`.
- `sim/hpc_batch.py`, `sim/_cpu_kernels.c`: Add `apply_diagonal_phase_batch` (AVX2/OpenMP `Py_LIMITED_API=0x030B0000` kernel) and `HPCBatchSimulator` with buffer reuse, gate fusion, and `HPCBenchmarkReport`.
- `sim/multi_node.py`: Add `compute_entanglement_entropy` (Schmidt-symmetric reduced density matrix von Neumann entropy across sharded ranks) and `measure_shots_distributed` (rank prefix-sum inverse-CDF sampling).
- `qml/qmoe_transformer.py`: Add `QuantumMoETransformer`, `QuantumSparseRouter`, `MoETransformerConfig`, and `MoETransformerReport` with Top-k sparse routing, Switch load-balancing loss, `adjoint_vjp` training, and lazy PyTorch/JAX/Flax wrappers.
- `finance/derivatives_hedging.py`: Add `QuantumDeepHedger` (terminal CVaR under proportional transaction costs and stochastic volatility via `adjoint_vjp`) and `QuantumBasketPricer` (Cranley-Patterson Halton QMC, geometric control variate, and CRN Greeks).
- `interop/mlir_bridge.py`, `interop/jit_compiler.py`: Add `HybridSSAGraph`, `SSANode`, `lower_to_ssa`, `ssa_dead_code_eliminate`, `ssa_to_openqasm3`, `target="ssa"`, `CompiledKernelPlan.run_batch`, and OpenMP C99 batch codegen.

## 0.68.0

- `qml/qssm_attention.py`: Add `QuantumMambaBlock`, `QuantumSequenceModel`, `HybridSequenceConfig`, and `SequenceReport`, combining input-dependent causal selective gating with `UnifiedHybridLayer` feature mixing and `adjoint_vjp` across NumPy, PyTorch, JAX, and Flax.
- `finance/intraday_rl.py`: Add `AlmgrenChrissQuantumEnv`, `QuantumExecutionRL`, `ExecutionPolicyReport`, `FactorNeutralPortfolio`, and `FactorNeutralReport` for stochastic-volatility optimal execution via `adjoint_vjp` Mean-CVaR policy gradients and dollar/factor-neutral allocation (`< 1e-10`) with L1 exposure bounds.
- `interop/jit_compiler.py`: Add `QuantumJITCompiler`, `CompiledKernelPlan`, `JITCompileConfig`, and `JITReport` with gate simplification, `fuse_circuit_gates`, LRU compilation caching, semantic error checks, equivalence verification (`F > 1 - 1e-10`), and emission for `fused_ir`, `c99`, `qir`, and `openqasm3`.
- `sim/multi_node.py`: Add `MultiNodeStateSimulator`, `NodeTopologyConfig`, `AllToAllExchangeStats`, and `MultiNodeSimReport` with node/rank sharding, SWAP coalescing to reduce `inter_node_rounds`, and `adjoint_vjp_distributed` (`< 1e-11` vs `adjoint_vjp`).
- `sim/_cpu_kernels.c`, `sim/_triton_kernels.py`, `sim/_device_ops.py`: Add `expectation_pauli_z_batch` (AVX2 + Neumaier + OpenMP zero-copy Pauli-Z expectation kernel) and `_batched_expectation_z_kernel` integrated into `DeviceStateVector`.

## 0.67.0

- `qml/dropin.py`: Add `QuantumLinear`, `QuantumResidualBlock`, `QuantumFeatureMap`, `QuantumClassifier`, `QuantumRegressor`, `DropInConfig`, and `LayerSummary` configured via `in_features`, `out_features`, `capacity` (`"small"`, `"medium"`, `"expressive"`), and `residual`, with `.to_torch()`, `.as_jax()`, `.as_flax()`, and scikit-learn `fit`/`predict`/`score` interfaces backed by `Circuit` and `adjoint_vjp`.
- `finance/dropin.py`: Add `QuantPortfolioOptimizer` (`.optimize`, `.backtest` with cardinality, turnover, and weight bounds), `QuantAlphaSignal` (`.fit`, `.predict`, `.information_coefficient`, `.to_torch`), and `QuantRiskEstimator` (QMC VaR/CVaR/tail-ratio) operating on `(T, N)` return arrays.
- `quickstart.py`, `examples/ten_minute_quickstart.py`, `docs/TEN_MINUTE_GUIDE.md`: Add `embed_quantum_layer(model)` for in-place `nn.Module` linear-layer replacement, `suggest_config(in_features, out_features, latency_budget_ms=...)`, and `quick_benchmark(task=...)`.
- `qml/unified_hybrid.py`: Add `NaN`/`Inf` validation, `float32`/`float64` PyTorch dtype parity, and concise `__repr__` / `extra_repr`.

## 0.66.0

- `finance/stat_arb.py`: Replace manual NumPy Kronecker-product code in `_two_qubit_born_probs` and `QuantumMarketMaker.predict_alpha_tilt` with `openqml.ir.Circuit` and `openqml.sim.dense.statevector` execution using `CNOT`/`Rzz` and parameterized `Ry`/`Rz` gates.
- `sim/tensor_net.py`: Add `TensorNetworkSimulator`, `ContractionPlan`, and `TensorNetworkReport` with greedy min-dim contraction path planning and causal lightcone pruning, matching `dense` to `< 1e-12`.
- `sim/distributed_state.py`: Add `DistributedStateSimulator`, `DistributedStateConfig`, and `DistributedSimReport` sharding `2^n` states across `2^rank_bits` ranks with local gate evolution and pairwise rank exchange (`comm_rounds`, `bytes_transferred`), matching `dense` to `< 1e-13`.
- `sim/_device_ops.py`: Add `DeviceStateVector` (`apply_circuit`, `apply_fused_block`, `apply_diagonal_phases`, `apply_gate_3q`, batched `expectations`) and `checkpointed_device_evolve`.
- `qml/unified_hybrid.py`: Add `UnifiedHybridLayer`, `TorchQuantumLayer` (`torch.nn.Module` + `torch.autograd.Function` + `adjoint_vjp`), `jax_quantum_apply` (`jax.custom_vjp` + `adjoint_vjp`), and `FlaxQuantumLayer` (`flax.linen.Module`) with lazy framework imports.
- `qml/qtransformer.py`, `qml/qdiffusion.py`, `qml/qssl.py`: Add `to_torch_module()`, `as_jax_apply()`, and `as_flax_module()` to `QuantumTransformerBlock`, `QuantumSequenceClassifier`, `QuantumDiffusionModel`, `QuantumMaskedAutoencoder`, and `QuantumDistillationTrainer`.
- `interop/qir.py`, `interop/pulse_lowering.py`, `interop/dynamic_lowering.py`, `interop/universal_ir.py`, `interop/semantics.py`: Replace silent `continue`/`pass` fallbacks with `ValidationError`/`ConversionError` for unsupported gates, classical conditions, non-unitary/Kraus ops, and malformed control flow; add decomposition before QIR emission and 1Q `unitary` matrix propagation in pulse lowering.

## 0.65.0

- `sim/_cpu_kernels.c`, `sim/_fusion.py`: Add `apply_four_qubit_batch` (16x16 complex matvec across 4 wires with threshold-gated OpenMP and overlap validation) and `probabilities_batch` (AVX2/NEON single-pass `float64` probabilities); extend `fuse_circuit_gates` to `max_fused_qubits=4` while keeping `Py_LIMITED_API=0x030B0000`.
- `sim/_triton_kernels.py`, `sim/_device_ops.py`: Add `_apply_diagonal_phases_kernel` (`complex64`/`complex128`) and `_density_kraus_1q_kernel` (2x2 bilateral Kraus channel for `K <= 4` on `(B, 2^n, 2^n)`), exposed lazily via `apply_device_diagonal_phases` and `apply_device_kraus_1q`.
- `sim/subspace_sim.py`: Add `SymmetrySubspaceSimulator` (`U(1)` fixed Hamming-weight combinadic-rank subspace evolution), `CheckpointStatevectorSimulator` (`O(sqrt(G))` segmented `adjoint_vjp_checkpointed` matching `adjoint_vjp` to `< 1e-11`), `SubspaceSimConfig`, and `SubspaceSimReport`.
- `sim/router.py`, `sim/_mps.py`, `sim/trajectories.py`: Add `RouterConfig.__post_init__` and `TrajectoryConfig.__post_init__` finiteness/bound checks, upfront observable-qubit validation in `UnifiedSimRouter.run`, `MPSBackend.readout` domain clamping, and single-statevector antithetic 2Q-channel wire checks.
- `qml/qtransformer.py`, `qml/qdiffusion.py`, `qml/qssl.py`: Normalize `-0.0` single-token attention entropy, fix `steps=1` DDIM starting timestep (`T - 1`), add `clip_denoised`/`q_sample` validation, and fix `_effective_rank` zero-column edge cases and `teacher_features` batch-size validation.

## 0.64.0

- `qml/qtransformer.py`: Add `QuantumTransformerBlock`, `QuantumSequenceClassifier`, `QuantumTransformerConfig`, and `QuantumAttentionReport` with Quantum Rotary Position Embeddings (QRPE), data-reuploading PQC Q/K embeddings, optional causal masking, Pre-LayerNorm, PQC-FFN residual sublayers, and `adjoint_vjp` backpropagation.
- `qml/qdiffusion.py`: Add `QuantumDiffusionModel`, `DiffusionSchedule` (`linear` and Nichol-Dhariwal `cosine`), `DiffusionReport`, and `compute_rbf_mmd` with timestep-conditioned data-reuploading PQCs, `adjoint_vjp` noise-prediction training, DDPM/DDIM sampling, and multi-scale RBF-MMD evaluation.
- `qml/qssl.py`: Add `QuantumMaskedAutoencoder` (learnable mask tokens, PQC encoder/decoder, masked MSE via `adjoint_vjp`, Roy-Vetterli effective rank), `QuantumDistillationTrainer` (temperature-scaled soft-target KL, feature alignment, optional EMA teacher), and `SSLReport`.
- `qml/qspiking_ode.py`: Add relative time-step tolerance, iteration cap, and norm-based error scaling in `_integrate_interval_rk45` to avoid step-size underflow/overflow under tight tolerances.
- `qml/conformal_ood.py`: Fix `NaN` point predictions when `n_cal` produces infinite CQR quantiles, enforce multi-class uniqueness in `fit`, and add feature-column/prediction-length `ValidationError` guards.
- `qml/qco_solver.py`: Restrict QAOA bindings to active `circuit.parameters` for zero-Hamiltonian instances and shift Boltzmann energies before dividing by `temperature` to prevent low-temperature overflow.

## 0.63.0

- `qml/qspiking_ode.py`: Add `QuantumSpikingLayer` (LIF membrane dynamics with Fast Sigmoid surrogate-gradient BPTT and `adjoint_vjp`), `QuantumNeuralODE` (fixed RK4 and adaptive Dormand-Prince RK45 with discrete adjoint backpropagation), `SpikingConfig`, `ODEConfig`, and `SpikingODEReport`.
- `qml/conformal_ood.py`: Add `QuantumConformalPredictor` (finite-sample distribution-free LAC/APS classification sets and Split/CQR regression intervals), `QuantumOODDetector` (`mahalanobis`, `quantum_fidelity`, and `energy` scores with trapezoidal AUROC/AUPRC/FPR@95TPR), `ConformalPredictionResult`, and `OODDetectionReport`.
- `qml/qco_solver.py`: Add `QuantumNeuralCOSolver` (amortized meta-QAOA hypernetwork trained via FWHT `CVaR_alpha` and `adjoint_vjp`), `DifferentiableQUBOLayer` (smooth Boltzmann/Gibbs and perturbed optimization with covariance Jacobian VJP), `QUBOInstance`, and `QCOReport`.
- `interop/dynamic_lowering.py`: Wrap overflow/domain errors (`exp`, `**`, `sqrt`, `log`) in `_eval_ast_node` as `ValidationError`, add `(2^k, 2^k)` finiteness checks on `DynamicOp.matrix`, and reject constant negative register indices in OpenQASM 3 parsing.
- `interop/clifford_t.py`: Add finiteness and unitarity `ValidationError` checks in `SolovayKitaevSynthesizer.synthesize_sk` and reject boolean/non-real angles in `synthesize_rz`/`synthesize_ry`/`synthesize_rx`.
- `interop/unified_executor.py`: Fix `_parse_observable_terms` to preserve scientific-notation exponents (`1e-5*ZI`), handle sign-only prefixes (`-ZI`, `ZI - IZ`), and reject overflowing coefficients (`1e500*ZI`).

## 0.62.0

- `interop/dynamic_lowering.py`: Add `DynamicControlFlowLowerer`, `DynamicProgramIR`, `DynamicOp`, `IfElseBlock`, `ForLoopBlock`, and `DynamicLoweringReport` supporting OpenQASM 3.0/3.1 control flow (`measure -> c`, `reset`, `if/else`, `for int in [a:b]`), bounded loop unrolling, deferred-measurement lowering with ancilla allocation, and Born-collapse dynamic sampling.
- `interop/clifford_t.py`: Add `CliffordTCompiler`, `SolovayKitaevSynthesizer`, and `CliffordTReport` combining Dawson-Nielsen commutator recursion with 1D `R_z` synthesis (`< 1e-4` 1Q error) and iterative T-count / T-depth passes targeting `{h, s, sdg, t, tdg, x, y, z, cx}` with OpenQASM 2.0 export.
- `interop/unified_executor.py`: Add `UnifiedExecutionSession`, `EndiannessNormalizer`, `NormalizedExecutionResult`, `CrossValidationReport`, `EndiannessOrder`, and `ExecutionMode` aligning `"little"`/`"big"` bitstrings, statevectors, and observables across `openqml`, `openqasm2`, `openqasm3`, and `json_ir`.
- `interop/gate_synthesis.py`: Fix `_csd_2x2` precision loss on near-identity singular values (`c_k ~ 1`) by computing `||W_10[:, k]||_2` directly and sorting `nonzero_idx` descending, harden `_unitary_diagonalize`, and align `GateEquivalenceRegistry.__contains__` / `translate_gate` validation.
- `interop/universal_ir.py`: Add upper-bound qubit index checks in `_resolve_qubit`, positive-integer control-count checks for `ctrl(k)`/`negctrl(k)`, boolean-version rejection, and `num_qubits`/`num_clbits` consistency checks in `from_json_ir`.
- `interop/hybrid_bridge.py`: Validate non-boolean non-negative integer `seed` in `audit_conversion`.

## 0.61.0

- `interop/universal_ir.py`: Add `UniversalConverter`, `universal_convert`, `UniversalConversionResult`, `ConversionDiagnostics`, `DialectKind`, `SUPPORTED_DIALECTS`, `to_json_ir`, and `from_json_ir` for bidirectional conversion across `openqml`, `openqasm2`, `openqasm3`, `qir`, `json_ir`, `qiskit`, `cirq`, and `pennylane` with ZYZ/KAK/Givens/Toffoli lowering and process-fidelity verification (`F_pro > 1 - 1e-8`).
- `interop/gate_synthesis.py`: Add `qsd_decompose` (recursive Quantum Shannon Decomposition via CSD), `decompose_mcx` (ancilla-free Barenco and `O(k)` clean/borrowed-ancilla), `decompose_mcu`, `synthesize_pauli_exponential`, and `GateEquivalenceRegistry` (41 gates across 6 dialects).
- `interop/hybrid_bridge.py`: Add `UniversalHybridBridge`, `extract_parameter_graph`, `ParameterGraph`, `ParameterNode`, `BridgeAuditReport`, and `audit_conversion` extracting symbolic parameter Jacobians across OpenQML IR and OpenQASM 3.0 with `adjoint_vjp` gradients and lazy `torch.nn.Module` export.
- `interop/pulse_lowering.py`: Reject unbound symbolic parameters with `ValidationError` in `_validate_circuit()` and evaluate constant expressions via `.evaluate({})`.
- `interop/tensor_equiv.py`: Validate non-boolean integer `n_random_params >= 1` in `CircuitEquivalenceChecker.__init__()`.

## 0.60.0

- `interop/tensor_equiv.py`: Add `CircuitEquivalenceChecker`, `lightcone_reduce`, `EquivalenceReport`, and `LightConeReport` with reverse causal lightcone pruning, global-phase-invariant Hilbert-Schmidt process fidelity, counterexample witness extraction, parameterized observable checks, and OpenQASM 2/3 normalization.
- `interop/circuit_cutting.py`: Add `CircuitCutter`, `CutPlan`, `SubcircuitSpec`, and `CircuitCutResult` implementing wire cutting (auto-bisection min-cut and explicit partitions) and gate cutting for cross-partition `cx`/`cz`/`rzz` gates with exact sampling overhead `gamma^2` and expectation reconstruction matching `dense.expectation` to `< 1e-11`.
- `interop/pulse_lowering.py`: Add `PulseLoweringCompiler`, `HardwareTopology` (`linear`, `ring`, `grid`, `heavy_hex`), `PulseInstruction`, `PulseSchedule`, and `PulseCompilationReport` with noise-aware mapping, lookahead SWAP routing, native gate lowering (`ibm_ecr`, `cz_native`), `GaussianDRAG`/`CosineTapered`/`Square`/`FrameChange` pulse scheduling, `T1`/`T2` fidelity estimation, and OpenQASM 3 `defcal` export.
- `finance/vol_surface.py`: Replace `sqrt(d*d + sigma*sigma)` with `np.hypot` and compute log-moneyness in log-space to avoid overflow/underflow at extreme strikes or `rate * T`.
- `finance/credit_xva.py`: Add `np.isfinite` checks in `NSSYieldCurve.fit` and `QuantumCreditPortfolio.__init__`.
- `interop/qasm31.py`, `interop/transpile.py`: Add finiteness/unitarity checks in `zyz_decompose`, `unitary_power`, `GateModifierLowerer`, `kak_decompose`, and `_su2_zyz_angles`; raise `ValidationError` on unreachable routing components and preserve custom 1Q `unitary` matrices.

## 0.59.0

- `qml/qfederated.py`: Add `QuantumFederatedServer`, `QuantumFederatedClient`, `FederatedConfig`, `FederatedRoundReport`, and `FederatedTrainingResult` supporting `fedavg`, `fedprox`, `fedadam`, `median`/`trimmed_mean` aggregation, and `(epsilon, delta)`-DP via L2 clipping, Gaussian noise, and Rényi DP accounting.
- `qml/qmeta.py`: Add `QuantumMAML` (`fomaml`, second-order `exact` HVP, `meta_sgd`), `QuantumReptile`, `SinusoidMetaTaskGenerator`, `MetaConfig`, `MetaTask`, `MetaTaskMetrics`, and `MetaTrainingResult`.
- `qml/xai.py`: Add `QuantumExplainer`, `AttributionReport`, and `CounterfactualResult` with Gauss-Legendre/trapezoidal Integrated Gradients, exact/MC Shapley values, gate/qubit saliency, and proximal L1/L2 counterfactual search.
- `finance/vol_surface.py`: Add `SVIVolSurface` (Gatheral raw SVI damped Gauss-Newton calibration, Durrleman arbitrage checks, Dupire local volatility) and `QuantumExoticPricer` (Cranley-Patterson Halton QMC with antithetic and control variates for Autocallable, Arithmetic Asian, Lookback, and Worst-of options plus Delta/Gamma/Vega), with `SVIParams`, `VolSurfaceReport`, and `ExoticPricingResult`.
- `finance/stat_arb.py`: Add `QuantumCointegrationArb` (Engle-Granger ADF, Johansen VECM, AR(1) OU MLE half-life, Kalman hedge ratios, Born-policy backtesting) and `QuantumMarketMaker` (Avellaneda-Stoikov reservation prices, spreads, inventory control, alpha tilt), with `CointegrationReport`, `OUProcessParams`, `StatArbBacktestReport`, `MarketQuote`, and `MarketMakerReport`.
- `finance/credit_xva.py`: Add `NSSYieldCurve` (Nelson-Siegel-Svensson calibration, DV01, duration/convexity), `QuantumCreditPortfolio` (Gaussian and Student-t copula with two-stage importance sampling and Halton QMC for Credit VaR/ES), and `QuantumXVAEngine` (Hull-White IRS and GBM forward MtM paths, EPE/ENE, CVA, DVA, FVA, wrong-way risk).
- `qml/qpinn.py`, `qml/qnas.py`, `qml/qbayes.py`: Guard `fd_step^2`/`omega^2` underflow/overflow and non-finite `trial_fn`/`exact_fn` outputs; move temperature annealing to log-space and validate `bindings_batch` in `QuantumCircuitPruner.prune`; stabilize `_softplus`, add median-bandwidth fallback in `QuantumSVGD._rbf_kernel_and_grad`, and validate `batch_size`.

## 0.58.0

- `qml/qpinn.py`: Add `QuantumPINN`, `PINNConfig`, and `PINNSolutionReport` for 1D/2D PDE solving (Poisson, Heat, Burgers, QHO, custom residuals) via data-reuploading PQCs, `O(h^2)` central finite differences, `adjoint_vjp` gradients, hard/soft boundary conditions, and empirical NTK loss balancing.
- `qml/qnas.py`: Add `DifferentiableQuantumNAS` (continuous relaxation over single-qubit and entangling blocks with `adjoint_vjp` bi-level optimization, temperature annealing, and `export_circuit()`), `QuantumCircuitPruner` (`hybrid`/`magnitude`/`gradient`/`fisher` pruning), `QNASConfig`, `QNASReport`, and `PruningReport`.
- `qml/qbayes.py`: Add `QuantumBayesianNet` (diagonal Gaussian variational posterior, `adjoint_vjp` likelihood gradients, analytical KL, epistemic/aleatoric decomposition, ECE/OOD evaluation), `QuantumSVGD`, and `BayesianUQReport`.
- `qml/reservoir.py`: Fix `n_qubits > 10` `_step_circuit` state continuity by evolving `psi_reset` directly with `_evolve_unitary` and batching expectations; add finiteness and dimension checks in `ReservoirConfig`, `fit`, and `predict_autoregressive`.
- `qml/qrl.py`, `qml/contrastive.py`: Add `QuantumPolicyConfig.__post_init__` validation, single-step/zero-std advantage normalization guards, 2D feature and `batch_size == 1` InfoNCE guards, and shape/finiteness checks in `QuantumCrossAttentionFusion.forward`.

## 0.57.0

- `qml/qrl.py`: Add `QuantumActorCritic` (data-reuploading PQC policy with `adjoint_vjp`, learnable temperature `alpha = exp(log_alpha)`, 2-layer tanh MLP critic, GAE-lambda, PPO-Clip), `QuantumPolicyConfig`, `QRLTrainingResult`, and `ContextualQuantumBanditEnv`.
- `qml/contrastive.py`: Add `QuantumContrastiveEncoder` (symmetric InfoNCE with L2-normalized quantum embeddings, learnable `log_temp`, `adjoint_vjp`, `ContrastiveReport`) and `QuantumCrossAttentionFusion` (state-fidelity and Pauli-feature cross-attention).
- `qml/reservoir.py`: Add `QuantumReservoirComputer` (disordered transverse-field Ising reservoir with CPTP partial-trace reset and leaky density evolution for `n <= 10`, Trotterized `Circuit` mode for `n > 10`, Ridge readout, memory capacity, and `predict_autoregressive`), `ReservoirConfig`, and `ReservoirForecastResult`.
- `qml/qmoe.py`, `qml/ebm.py`, `qml/continual.py`, `qml/init_strategies.py`: Add `ry(xp, q)` after `rz(xp, q)` in `_router_circuit` and save tensors in `ctx.save_for_backward`; add `_fit_tpq_large_n` fallback for `n_qubits > 10`, binary input checks, and `seed` handling in `ebm.py`; fix `forgetting_per_task = -bwt_per_task` and `z` validation in `QuantumLoRAAdapter`; add central finite-difference fallback for scaled/reused parameters in `diagnose_barren_plateau`.

## 0.56.0

- `qml/ebm.py`: Add `QuantumBoltzmannMachine` (log-sum-exp Gibbs state, Duhamel-kernel quantum cross-entropy gradients, `free_energy`, `sample`, `QBMTrainingResult`) and `quantum_score_matching_loss` for NumPy and lazy PyTorch.
- `qml/qmoe.py`: Add `QuantumMoELayer` (`quantum_kernel` and `born_probs` sparse top-k routing, load-balancing loss, `adjoint_vjp`) and `build_torch_quantum_moe`.
- `qml/continual.py`: Add `QuantumEWCConsolidator` (correlated/diagonal QFIM via `quantum_metric`, PSD eigenvalue projection, BWT/FWT `ContinualEvalReport`) and `QuantumLoRAAdapter` (zero-init adapter, `adjoint_vjp`, idempotent `merge_weights`).
- `qml/init_strategies.py`, `benchmarks.py`: Update `identity_block_init` to pair matching `(gate_name, qubits)` occurrences on non-mirrored repeating circuits; calibrate `diagnose_barren_plateau` against `0.25 * 2^(-n)`; guard `_cpu_kernels` import when the C extension is absent and respect the `engines` filter on noisy benchmark cases.

## 0.55.0

- `sim/_triton_kernels.py`, `sim/_device_ops.py`: Add runtime-parameterized 3-qubit unitary kernels `_gate_3q_kernel` / `_gate_3q_dU_kernel` (`apply_device_gate_3q`), zero-allocation `_pauli_inner_product_kernel` (`device_pauli_inner_product`), and in-place `_trajectory_pauli_jump_kernel` (`device_trajectory_pauli_jump_`).
- `sim/_cpu_kernels.c`, `setup.py`: Add AVX2 and AArch64 NEON SIMD helpers (`simd_negate_complex_range`, `simd_scale_complex_range`, `simd_apply_1q_range`) with scalar C99 fallback and `OPENQML_SIMD` (`portable`, `native`, `avx2`, `none`) flag selection while preserving `Py_LIMITED_API=0x030B0000`.
- `qml/init_strategies.py`: Add `identity_block_init`, `gaussian_small_angle_init`, and `diagnose_barren_plateau` (`TrainabilityDiagnosis`) with observable-normalized log-variance scaling and Welford float64 variance estimation.
- `benchmarks.py`: Add `BenchmarkCase`, `BenchmarkResult`, `BenchmarkSuite`, and `run_simulator_benchmark`.
- `sim/_cpu_kernels.c`, `sim/trajectories.py`, `autodiff/qng.py`, `finance/stress_test.py`: Remove unnamed `#pragma omp critical` serialization when `par_inner == 0`, make zero-length `overlap()` symmetric, add channel/arity/finiteness validation in `trajectories.py` and `qng.py`, fix 1-ULP `cumsum` VaR quantile drift, and enforce covariance PSD and `additivity_tol` in `stress_test.py`.

## 0.54.0

- `sim/_cpu_kernels.c`, `setup.py`: Add threshold-gated OpenMP parallelization across native C99 kernels with thread-local Neumaier reductions and `OPENQML_OPENMP=0` opt-out; add `apply_diagonal_block` and `pauli_inner_product_batch`.
- `sim/trajectories.py`: Add `QuantumTrajectoryPlan`, `NoiseModel`, `ChannelSpec`, `ChannelKind`, `TrajectoryConfig`, and `TrajectoryResult` with `O(B * 2^n)` memory, antithetic pairing, Welford statistics, Hoeffding/Empirical-Bernstein bounds, and `EngineKind.QUANTUM_TRAJECTORY` routing in `UnifiedSimRouter`.
- `autodiff/qng.py`: Add `QuantumNaturalGradientOptimizer` and `QNGResult` supporting exact Fubini-Study metric, block-diagonal QFI, 2-SPSA diagonal QFI with `adjoint_vjp`, damped Cholesky, and Armijo backtracking line search.
- `finance/stress_test.py`: Add `QuantumStressTestPlan`, `StressScenario`, and `StressTestReport` with split-atom Euler risk attribution for Variance, Volatility, VaR, and CVaR, closed-form Mahalanobis reverse stress testing, 1-Wasserstein DRO-CVaR stress, and `from_copula`/`from_black_litterman`/`from_hrp` adapters.
- `sim/_mps.py`, `sim/router.py`, `sim/_extended_stabilizer.py`, `sim/_cpu_kernels.c`, `sim/_fusion.py`: Perform right-to-left QR canonicalization before cut SVDs in `mps_entanglement_report`; add `iswap` to `_CLIFFORD_GATES`, clamp `EXTENDED_STABILIZER` memory estimates, remove unbudgeted allocation in `amplitude()`, add C kernel buffer-overlap checks, and preserve wire order when `fold_constants=False`.

## 0.53.0

- `sim/_cpu_kernels.c`, `sim/_fusion.py`: Add 5 C99 kernels (`apply_three_qubit_batch`, `apply_rz`, `apply_rzz`, `apply_cz`, `pauli_expectation_batch`) under `Py_LIMITED_API=0x030B0000` and greedy 2Q/3Q dependency-DAG gate fusion (`FusedGateBlock`, `fuse_circuit_gates`).
- `sim/_extended_stabilizer.py`: Add `ExtendedStabilizerPlan` and `StabilizerBranch` for exact Heisenberg Pauli-branching expectations and affine-subspace amplitudes on Clifford circuits with moderate non-Clifford count (`t <= 12`).
- `sim/_mps.py`: Add `mps_entanglement_report`, `MPSEntanglementReport`, and `CutEntanglement` for bipartition Schmidt spectra, von Neumann/Rényi-2 entropies, effective Schmidt rank, and fidelity bounds.
- `sim/router.py`: Add `UnifiedSimRouter`, `auto_simulate`, `RouterConfig`, `EngineKind`, and `SimulationReport` routing across Clifford Tableau, Fused C Statevector, Extended-Stabilizer, MPS, and Heisenberg Pauli Propagation under explicit memory budgets.
- `_math.py`, `qml/graph_ops.py`, `finance/hrp_bl.py`, `interop/qasm31.py`: Fix `logsumexp` `+-inf`/empty edge cases, remove `-50` underflow floor in `softplus`/`sigmoid`, guard empty `times` and zero-correlation exponents in `graph_ops.py`, fix negative-net-exposure sign inversion and Cholesky jitter scaling in `hrp_bl.py`, and fix branch-cut phase snapping and certificate checks in `qasm31.py`.

## 0.52.0

- `qml/graph_ops.py`: Add Continuous-Time Quantum Walk spectral graph operator (`QuantumGraphOperator`, `LaplacianSpectrum`, `build_torch_quantum_graph_conv`) with multi-scale kernels `P(t) = |exp(-i t L_sym)|^2`, NumPy VJP, and PyTorch autograd.
- `finance/hrp_bl.py`: Add RMT-cleaned Hierarchical Risk Parity (`QuantumHRPPlan`) and Woodbury/Kalman `BlackLittermanPlan`.
- `interop/qasm31.py`, `interop/`: Add OpenQASM 3.1 gate-modifier lowering (`GateModifierLowerer`: `inv @`, `pow(k) @`, `ctrl(m) @`, `negctrl(m) @`, `zyz_decompose`, `unitary_power`) and `CrossFrameworkPipeline` (ZX optimize, transpile, dynamical decoupling, `semantic_diff`, multi-target export).
- `_math.py`, `__init__.pyi`: Consolidate `logsumexp`, `softplus`, `sigmoid`, and `as_ir_circuit` into `openqml._math`, remove unused imports/locals, and sync type stubs.
- Fix edge cases in `qcfm.py` (odd `time_embed_dim`), `adapt.py` (`forbid_consecutive_repeat`), `shadow_plan.py` (derandomized MoM and `1/sin(shift)` scaling), `copula.py` (empty/anchor guards), `optimal_execution.py` (unbounded box-simplex projection), `regime_factor.py` (final E-step refresh), `pauli_prop.py` (post-gate depolarizing noise order), `scheduling.py` (eager DD validation), and `CrossFrameworkQNode` (per-gate parameter-shift VJP for shared/scaled expressions).

## 0.51.0

- `qml/qcfm.py`, `qml/adapt.py`, `sim/shadow_plan.py`: Add `QuantumConditionalFlowMatcher`, `QuantumVelocityField`, `QCFMConfig` (log-domain Sinkhorn OT coupling, Midpoint/RK4 integrators), `AdaptQNNBuilder` / `OperatorPool`, and `ShadowEstimatorPlan` / `DerandomizedShadowEstimate` with Hoeffding, Empirical Bernstein, and Median-of-Means confidence radii.
- `finance/copula.py`, `finance/optimal_execution.py`, `finance/regime_factor.py`: Add `QuantumCopulaPlan` (Weibull PIT, RBF MMD^2 training, tail dependence), `OptimalExecutionPlan` (Almgren-Chriss and Obizhaeva-Wang propagators, convex QP, PyTorch autograd), and `RegimeFactorPlan` (RMT spectral covariance cleaning and causal Gaussian HMM).
- `sim/pauli_prop.py`, `interop/scheduling.py`, `autodiff/qnode.py`: Add Heisenberg `PauliPropagationPlan` with Hilbert-Schmidt and operator-norm truncation error bounds, ASAP/ALAP scheduling (`schedule_circuit`), `dynamical_decoupling` (CPMG, XY4, UDD), and `CrossFrameworkQNode`.
- Fix 11 edge-case bugs from v0.50.0 across `transpile.py` (IBM Heron 1Q Euler lowering and KAK reconstruction), `semantic_diff`, `export_qir`, `RecursiveQAOAPlan`, `HamiltonianSSMPlan`, `GSimPlan`, `optimize_zx`, `CombinatorialPurgedCV`, `NoisyDensityExecutor`, and `DecisionFocusedWDROPlan`.

## 0.50.0

- `ir/dla.py`, `qml/equivariant.py`, `qml/kernels.py`, `autodiff/ntk.py`, `qml/sequence.py`: Add `compute_dla`, `DLAReport`, `GSimPlan`, `equivariant_ansatz`, `twirl_observable`, `ProjectedQuantumKernel`, `kernel_diagnostics`, `empirical_qntk`, `effective_dimension`, `LazyRichTracker`, `HamiltonianSSMPlan`, and `QuantumLinearAttentionPlan`.
- `finance/`: Add `DecisionFocusedWDROPlan`, `DeadzoneProjectionPlan` (`O(N log N)` L1-turnover box-simplex projection with `O(N)` Clarke VJP), `BoundedSpectrumPolicy`, `WarmStartCVaRQAOAPlan`, `RecursiveQAOAPlan`, `RoughVolSimulator`, `truncated_signature`, `AutocallableOption`, `GeometricMLQAEPlan`, `CombinatorialPurgedCV`, `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`, and `probability_of_backtest_overfitting`.
- `interop/`, `ir/zx_opt.py`, `sim/error_mitigation.py`: Add `optimize_zx`, `synthesize_phase_polynomial`, `transpile` with LightSABRE SWAP routing and `kak_decompose`, `BackendTarget` presets (`ibm_heron`, `ionq_forte`, `google_willow`), `export_qir`, `semantic_diff`, `mitigate_zne`, `mitigate_pec`, `mitigate_cdr`, `SparsePauliLindbladModel`, and `NoisyDensityExecutor`.

## 0.49.1

- Keep gate-angle promotion inside full graphs on PyTorch 2.2 and 2.4.

## 0.49.0

- Reject damaged Torch training state and update network depth and execution
  plans together. Preserve mixed-precision derivatives and Lindblad bounds.
- Use orthogonal factor solves and preconditioned path-tail solves. Preserve
  funding on allocation boundaries and skip inactive scenario-tree decisions.
- Split amplitude sampling streams and keep adaptive estimates inside their
  confidence sets. Compound long observed paths in log space.
- Preserve Python assignments, scoped phases, PennyLane barriers and work
  wires during conversion. Carry classical bounds into nested guards.
- Reduce large CUDA angles before casting and reuse readout plans across
  nearby memory budgets. Keep native gradients inside CUDA Graph capture.
- Preserve estimator precision and QPU recovery state. Correct shot forecasts
  and account for work that finishes locally.

## 0.48.0

- Add optional Stim execution for Clifford sampling and Pauli readouts.
- Convert OpenFermion qubit operators directly to and from sparse observables.
- Restore logical wire order when importing transpiled Qiskit circuits and
  keep scoped phases inside OpenQASM loops.
- Accept precision-dependent statistical fluctuations in estimator results.
  Validate provider recovery settings before submission and retain charges
  when a provider returns an unusable job handle.
- Keep quantum calculations in working precision when hybrid models use
  bfloat16 or float16. Improve residual checks for low-rank allocations.
- Preserve cash financing when resuming a trading stream and isolate
  prediction options from fold evaluation.
- Restore saved model weight dtypes and reject non-finite checkpoint tensors.
- Keep validation and Pauli readout constants on device during CUDA capture.

## 0.47.0

- Add the optional NVIDIA cuStateVec backend for batched CUDA statevectors,
  unitary circuit readouts, and sampling.
- Group CUDA state batches by circuit topology, preserve row phases, and reuse
  packed parameter transfers. Keep native Torch precision and device placement
  consistent during compilation, batching, and training.
- Apply distinct one- and two-wire matrices per row in the native CPU kernel.
- Fix provider batch shapes, asynchronous cost accounting, classical loop
  conversion, and parameter expression export. Include branch and broadcast
  storage in CPU memory admission.
- Preserve precision in hybrid layers, bfloat16 model archives, and allocation
  and risk calculations under Torch autocast.

## 0.46.4

- Normalize masked CPU graph edges inside Torch compilation and report
  active indices outside the node range.

## 0.46.3

- Keep temporal allocation differentiable when PyTorch 2.2 wraps intermediate
  tensors during compilation.
- Preserve conditional and membership comparisons in the test suite.

## 0.46.2

- Report compiled numerical failures at the call boundary and preserve
  resource checks on older PyTorch versions.
- Use explicit validation in test comparisons, installation probes and release checks.

## 0.46.1

- Sample noisy and measured circuits on CUDA. Project terminal records on
  device before counting and keep readout caches safe across inference and training.
- Keep half-precision financial inputs and JAX channel controls in stable
  working precision. Reuse encoder derivatives throughout natural-gradient
  solves. Compile Torch path-tail solves and their gradients.
- Preserve Qiskit predicate short-circuiting and classical writes. Check
  mid-circuit measurement support before scheduling and record provider failures
  when asynchronous jobs finish.
- Validate batched solve budgets, channel probabilities and measurement
  arithmetic. Keep seeded shot gradients independent of batch size.

## 0.46.0

- Group CUDA Pauli readouts by shared amplitude pairs. Reduce each group in
  one state scan and accumulate its reverse product in the same layout.
- Index gates by wire to skip operations outside the backward causal cone
  before exact symbolic Pauli propagation.

## 0.45.1

- Keep statevector parameter discovery and diagonal fusion in full Torch graphs
  on PyTorch 2.2. Check gradients through parameter expressions.

## 0.45.0

- Fuse wide runs of diagonal gates into CUDA statevector passes. The Triton
  pullback reduces angle gradients by tile and keeps batched states on device.
  Native Torch and JAX phase blocks also work in compiled graphs.
- Use the actual complex precision to admit dense states. Respect selected GPU
  indices and collect eager CUDA readouts before taking a host snapshot.
- Keep model inputs and outputs on their native device with automatic input
  placement and `as_numpy=False` prediction.
- Certify matching recurrent measurement and feedback paths through bounded
  control-graph comparison. Share instructions that have the same continuation.

## 0.44.1

- Preserve submitted results across expired QPU quotes. Refresh unsent chunks,
  recover recorded jobs within the retry policy, and account for local hybrid
  execution in the same spending ledger.
- Correct gradients through fixed classical loops and funded allocation
  boundaries. Keep Torch and JAX transforms native and validate tensor precision
  before dispatch. Restore model and optimizer checkpoints atomically.
- Batch classical-shadow acquisitions, stabilize measurement covariance and
  price coherent payoff tables on MPS or noisy density simulation.
- Preserve typed classical storage and switch selectors during conversion.
  Share repeated control blocks in the IR and certify aligned quantum
  instruments by comparing their gate segments.

## 0.44.0

- Apply constant one- and two-wire gates to wide CPU statevectors with a
  C kernel. Publish native wheels alongside the portable NumPy build.
- Share partial Walsh reductions across sparse diagonal readouts. Apply
  X and CX directly to native amplitudes on Torch CPU and JAX, keeping
  gradients in the framework graph.
- Compile compound OpenQASM 3 predicates and computed quantum and classical
  addresses. Preserve correlated operands, short-circuit guards and runtime
  index errors through IR serialization.

## 0.43.0

- Honor explicit simulator and device selections. Reject incompatible Lindblad
  time axes and portfolio inputs that change the asset universe.
- Remove `select_predictor`, `PredictorSelection` and `Model.select_predictor`.
  `Model.fit(validation_data=...)` still supports validation during training.
- Shorten the README and remove the predictor comparison walkthrough.

## 0.42.2

- Correct the first input encoding in QCNN and multiscale cells while preserving
  the circuit stored by existing model checkpoints. Check Born-memory widths and
  POVM workspace at architecture construction.
- Refresh native Torch readout constants after device and dtype changes. Save
  structured JAX optimizer-state layouts and validate checkpoint metadata before
  restoring training state.
- Check OpenQASM 2 phase compatibility after matrix synthesis. Reimport native
  Qiskit switch exports for bit and register selectors through scoped branches.
  Preserve remaining parameter aliases and apply output limits to round trips.
- Preserve sparse observables through public expectation calls and provider
  dispatch. Validate circuit source indices and numerical kernel inputs.

## 0.42.1

- Preserve near-diagonal unitary phases, validate nested IR versions and
  matrix entries, and keep deterministic stores in simulation and verification.
- Bound checkpoint member reads and tensor references. Accept symbolic SDK
  expression objects directly without evaluating text.
- Validate OpenQASM register declarations, identifiers and numeric literals.
  Capture, bind and execute OpenQASM text through `QuantumProgram`.
- Quote actual submission batches and shared gradient phases. Preserve sparse
  provider readouts and fill zero Estimator columns without submitting them.
- Enforce active memory budgets on prepared contractions and adjoints. Reuse
  admitted JAX execution plans and skip contractions for empty batches.
- Validate quantile and allocation inputs, and compute Torch path-tail JVPs
  through the implicit solve. Preserve Flax parameter dtypes, mixed-dtype
  gradient clipping, and independent JAX sampling calls.
- Skip shifted circuits during inference and ship the namespace type stubs.

## 0.42.0

- Keep attention statistics in float32 under AMP and check graph indices in
  compiled Torch and JAX execution. Share immutable layer plans across Flax
  applications, preserve source references in cached readout plans, and select
  bounded Pauli readouts for connected wide circuits.
- Register model task factories and validate their checkpoint architectures
  before native allocation. Load existing forecast checkpoints through the
  finance task adapter.
- Precondition temporal allocation solves in the budget tangent space and
  refresh their residuals. Search the entire funded risk interval, including
  cases where liquidation costs exceed the risk budget.
- Train market forecasts through single-period allocation, using a
  calibration loss and realized return after fees and impact.

## 0.41.1

- Specialize raw Torch graphs on the active compute policy so cached graphs
  respect scoped workspace ceilings. Checked callables keep their pinned kernel.
- Validate distributed tensor inputs collectively within each device mesh.
  Check contraction layouts, replicated bindings and execution modes before
  contraction, and keep the forward budget during backward recomputation.

## 0.41.0

- Train Born classifiers with the likelihood of the measured class and return
  their native probabilities from eager and streamed prediction. Accept single
  images and sequences for convolution, attention and quantum-memory inference.
- Keep masked attention and zero-probability losses finite in native training.
  Preserve mixed-precision tensor placement, initial-state tangents and
  scheduling indices after Pareto pruning.
- Compute the exact scalar scenario score from cumulative masses in linear
  space. Preserve close joint atoms, rare marked payoffs, and capped portfolio
  budgets without cancellation. Fix Torch expectiles and turnover at zero equity.
- Restore interoperability exports and loop dependencies. Preserve inverted
  Cirq records and Qiskit sampler classical stores. Check register addresses and
  nested import budgets, and compile Qiskit register broadcasts from Python source.
- Keep unsupported CUDA probes on the CPU route and sample large statevectors
  with a cumulative distribution. Retain empty-batch shapes and conserve
  measurement shot budgets. Preserve provider failure counts and release a
  reservation when the backend confirms that it submitted no job.

## 0.40.0

- Check dynamic OpenQASM 3 addresses and Qiskit indexed reads and stores at
  execution when a static range proof is unavailable. IR v7 carries the error
  branch and continues to read v1–v6 circuits.
- Exchange measurement-based Cirq repeat-until loops and resolve deterministic
  runtime control before exporting PennyLane tapes or OpenQASM 2. A portable
  program retains dynamic behavior for execution through OpenQML.
- Sum terminating feedback paths over an absorbing quantum instrument. NumPy
  verifies the instrument on a complete operator basis. Torch and JAX compute
  native density outputs and gradients and sample the final classical record.
- Compile bounded Python circuit builders with explicit entry arguments.
  Circuit factories can also be captured through the conversion interface.

## 0.39.1

- Fix exact density simulation and conversion verification for finite
  measurement-controlled loops that revisit a classical record with a
  different quantum state.
- Verify that automatic OpenQASM import preserves and executes runtime while
  loops, restoring the PyPI release check.

## 0.39.0

- Preserve runtime while loops and nested break/continue in Qiskit, OpenQASM 3
  and IR v6. Existing circuits without runtime control still serialize as v5.
- Lower range-checked runtime indices on OpenQASM gates, measurements and
  classical stores. Qiskit indexed writes resolve the address before mutation.
  Grouped switch cases support unsigned selectors and a default arm.
- Sample measurement-dependent loops locally and check finitely resolved
  conversion round trips over a complete operator basis. Recurrent paths and
  exhausted budgets produce explicit errors.
- Correct the README quickstart check that blocked the previous release.

## 0.38.0

- Simulate named Clifford circuits with a packed CPU stabilizer engine in the core installation. Sample terminal measurements directly, including projected and overwritten classical bits, and evaluate weighted Pauli readouts.
- Fuse runs of diagonal gates across up to eight wires in the NumPy statevector simulator. Parameter sweeps reuse the same structural plan.
- Use the same Clifford conjugation rules for exact conversion proofs and simulation. Skip redundant lowering when the backend accepts the full gate set.
- Accept Pauli words such as `"ZZ"` in expectation, batch and planning APIs. The quickstart now runs with a core install.

## 0.37.0

- Add paired, budget-aware selection for fitted hybrid and classical predictors.
  Deployment uses the best eligible classical predictor until held-out losses
  support the requested improvement against each registered baseline.
- Compute exact two-wire Z correlations in sparse two-body IQP models with
  NumPy, PyTorch or JAX. Prepared readouts share index groups across batches.
- Accept single-asset forecast labels with shape `[batch, time]` and individual
  sequences at inference. Apply the configured observation gap at the inner
  validation boundary during walk-forward fitting.
- Add a portfolio decision method that keeps the classical incumbent on a tie,
  a worse sampled objective or a sample with no feasible holdings. Exact
  fixed-cardinality search scores holdings or omissions in bounded batches.
- Import symbolic Cirq FSim, fractional iSWAP and phased-X gates through
  differentiable IR rotations. Include controlled-gate phase corrections in
  the import operation budget.

## 0.36.1

- Require a NumPy 2-compatible PyTorch version in the installation extras.
  On Intel macOS, keep NumPy 1.x for PyTorch and allow NumPy 2 wheels for the
  core installation on Python 3.13.
- Accept NumPy bindings in PyTorch simulation and preserve gradients of native
  bindings in the same circuit. Keep empty JAX circuits on the requested device.
- Broadcast explicit batch shapes in automatic expectation readouts and report
  missing PyTorch with the installation command during circuit compilation.
- Fix model input placement and distributed finite-gradient rejection on JAX
  0.4.30. Infer a single regression output when targets match the sample and
  sequence axes. Mark optional checks so the core-only suite can run on its own.

## 0.36.0

- Dense statevector readouts visit each Hermitian amplitude pair once for wide
  off-diagonal Pauli words. Eligible CUDA tensors use a strided Triton reduction
  and a direct PyTorch pullback in complex64 or complex128.
- Exact MPS updates use an identity left factor or a reduced QR. The planner
  reports `none_full_bond_retained`, estimates split work and reserves the
  Schmidt SVD for truncation and its existing error certificates.
- NumPy adjoints group Hamiltonian terms by their bit-flip masks. Each gate
  shares one local cotangent across active angles in reverse mode and applies
  one combined directional derivative in forward mode.
- Consolidate optimizer quickstart, namespace and framework setup checks.
  Rewrite the README around installation, simulation, training and allocation.

## 0.35.1

- Hardware-efficient and data-reuploading layers accept a logical wire
  permutation for their CX gates through the core, PyTorch, JAX and Flax
  constructors. Feature, weight and output coordinates stay in logical order.
- A six-qubit circuit checks SDK conversions, hybrid gradients and discounted
  payoff readout against an independent 64-amplitude state.

## 0.35.0

- CUDA gate application reads strided state and matrix views directly. A fused
  first-order gate-gradient kernel reduces spectator amplitudes and shared
  parameter batches for ordinary and reversible PyTorch backward passes.
- MPS simulation can choose a wire layout from the circuit interactions and
  reuse exact left and right environments across local Pauli measurements.
  Readout reports expose the number of site transfers.
- The contraction portfolio minimizes modeled peak storage over depth-first
  orders of each candidate tree and scores slicing decisions over the full path.
  Cached, flat and distributed executors share the compiled slice selectors.
- CPU and native natural gradients share one residual-checked solver. An
  optional rank-bounded Nyström preconditioner also serves quantum Fisher
  optimization. Its metric product count includes setup.

## 0.34.0

- The MPS simulator propagates Pauli supports across routed bonds, allocates
  Schmidt loss against each requested readout tolerance and reports the achieved
  absolute errors. Prepared causal cones retain the mapping to source wires.
- Hybrid layers and saved weights expose pairwise class margins and
  occurrence-wise parameter-shift gradients with truncation bounds. Shared
  Pauli terms cancel before simulation.
- Marked-oracle pricing converts a discounted price tolerance into a local
  readout tolerance. Walk-forward fitting admits output storage before
  scanning the data and validates noncontiguous inputs in bounded chunks.
- Certified program execution preserves final classical assignments, terminal
  dephasing, Cirq measurement maps and analytic PennyLane Pauli returns.
- Layer specifications and checkpoints share bounded JSON I/O. Portable dense
  simulation and native device gradients share their local matrix layout.

## 0.33.0

- `sim/_triton_kernels.py` implements CUDA statevector updates on one to
  three ordered wires and direct complex contractions over short binary bonds.
  The optional `gpu` extra installs the compiler. The Qiskit simulator
  adapter retains its CPU methods.
- `sim/_fusion.py` schedules ready gates by wire dependencies before local
  fusion. `sim/_reversible.py` adds on-device inverse-state reverse products
  for batched PyTorch and JAX circuits, nonlinear angles and global phase.
- `sim/_mps.py` routes nonadjacent gates, tracks logical SWAPs and supports
  canonical Schmidt truncation through `openqml.sim.MPSBackend`, with
  per-observable truncation bounds. Exact
  readouts retain full singular columns. `finance.price` propagates the
  truncation bound to discounted direct-oracle payoff intervals.
- `runtime/environment.py` reports the optional kernel compiler and preserves
  detection of the CPU simulator. GPU selection uses `backend="gpu"`.

## 0.32.0

- `sim/pauli_transfer.py` compiles five local noise channels, reset and
  discarded measurements into trainable sparse Pauli transfers. Batched
  NumPy, PyTorch and JAX evaluations share the same prepared frontiers.
- `finance/entropic.py` adds finite-support EVaR, least-favourable scenario
  probabilities and implicit sensitivities. Scenario models report asset-level
  risk and deviation contributions. Execution budgets and conditional trees
  accept `risk_measure="evar"`, including fees and quadratic impact in funded trades.
- `ir/phase_folding.py` merges symbolic diagonal phases on affine parities,
  preserving complemented-wire and branch-local phases. Enable it through
  conversion, circuit optimization or native layer optimization.
- `autodiff/optimization.py` tracks classical stores when folding later guards.
  The conversion interface also accepts the existing Pauli-fusion options.


## 0.31.0

- `qml/lindblad.py`: add controlled open-system dynamics with exact local
  completely positive maps, symmetric splitting, a trace-norm discretization
  bound, streaming state and masked time series. The implementation applies
  local operators without building a dense Liouvillian.
  Commuting supported generators use exact composition without repeated
  splitting, including mutually commuting Pauli dissipators and disjoint decay.
- `qml/interfaces`: add trainable PyTorch and Flax Lindblad layers, positive
  dissipation rates, checkpointed time evolution and native higher derivatives.
- `qml/lindblad.py`: propagate absolute generator-error envelopes into final
  trace-norm and observable bounds, with initial-state and numerical errors.
- `finance/tail.py`, `_tail_linear.py`, `_torch_tail.py`: jointly optimize
  multi-period softplus CVaR, Wasserstein robustness and rebalancing using
  matrix-free Newton/CG and implicit first/second derivatives. Report exact
  empirical tail risk and checked stationarity. Connect learned path weights
  through `ScenarioPlan.tail_decision`.
- `ir/core.py`, `sim/planning.py`, `sim/density.py`: introduce version-5
  classical assignments, preserve version-1–4 readers, and merge overwritten
  storage in eager and compiled density programs without additional qubits.
- `interop/adapters`: lower typed Qiskit variables, stores and finite-loop
  exits with shared assignment snapshots and reusable loop flags. Reject
  undefined inputs and uninitialized reads. Preserve stores through Qiskit,
  JSON and OpenQASM 3 and diagnose unsupported targets.
  Keep the existing loop-note hook signature while reporting added storage
  separately, preserving importer-budget integrations.
- `docs`: describe all three interfaces, their input domains, approximation
  bounds, resource limits and method sources. Remove an obsolete store path
  from the immutable-continuation compiler.
- `MANIFEST.in`, `README.md`: include the change history in source distributions
  and link it from the package description.
- `tests/test_lindblad.py`: check analytic decay, independent matrix-exponential
  evolution, physical density constraints, discretization bounds, second
  derivatives, streaming and compiled PyTorch execution.

The dynamical learning interface is informed by Xie et al., *Physical Review
Letters* **136**, 010402 (2026),
[doi:10.1103/7lsx-ssjl](https://doi.org/10.1103/7lsx-ssjl). The current generator
family comprises Pauli Hamiltonians, Pauli jumps and local amplitude damping;
it does not implement that paper's full environment model. Numerical error
bounds exclude floating-point roundoff and errors in the supplied model.

Generator uncertainty follows the modeling direction of Kraft et al., *PRX*
**16**, 031037 (2026), [doi:10.1103/s96t-n8tx](https://doi.org/10.1103/s96t-n8tx).
Bounds are conditional on caller-supplied error envelopes. The financial layer
uses the decision-focused optimization direction of
[ICML 2024](https://proceedings.mlr.press/v235/ma24j.html) and
[ICML 2026](https://proceedings.mlr.press/v306/jeon26a.html), with a continuous
path-tail objective rather than either paper's discrete selection model.
Classical lowering uses assignment-by-copy semantics from
[OpenQASM](https://openqasm.com/language/classical.html) and bounded control/data
separation as discussed in [QuCtrl-BELL](https://arxiv.org/abs/2605.22433).
