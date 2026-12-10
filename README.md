# OpenQML

OpenQML is a high-performance quantum simulation, tensor-network, and hybrid scientific computing library for PyTorch, JAX, Flax, and NumPy. It focuses on three engineering pillars:

1. **Self-Developed High-Performance Compute Engine**: C99 AVX2/FMA/NEON + OpenMP CPU kernels with single-call fused `execute_gate_tape`, `adjoint_vjp_tape`, in-place `apply_phase_table`, unlimited-qubit MPS kernels (`mps_apply_1q_site`, `mps_contract_2q_gate`, `mps_move_center_step`, `mps_transfer_left`, `mps_transfer_right`), and native density-matrix Lindblad/Kraus channels; Triton GPU kernels (`launch_gate_tape`, `launch_adjoint_vjp_tape`, `launch_mps_apply_1q_site`, `launch_mps_contract_2q_gate`, `launch_mps_transfer_left`, `launch_mps_transfer_right`, `launch_apply_phase_table`, density channels, Fubini-Study & overlap Gram); MPS/DMRG tensor networks for large low-entanglement systems; native `torch.compile(fullgraph=True)` and PyTorch/JAX higher-order differentiation (`jvp`, `jacobian`, Pearlmutter `hvp`, PSD `gauss_newton_vp`, `value_and_grad`, and unlimited-qubit `MPSQuantumLayer.hvp` / `jax_mps_hvp`); and `torch.distributed` multi-node statevector execution.
2. **Rigorous Quantitative Finance & Quantum-Native Solvers**: Classical-first portfolio optimization (analytical OAS shrinkage covariance, exact convex FISTA, `DecisionFocusedWDROPlan`), transaction-cost- and weight-drift-aware rolling backtesting, and Sobol QMC tail risk (`QuantRiskEstimator`), paired with quantum-native IQAE derivative & fixed-income pricers (`QuantumBarrierPricer`, `QuantumAsianPricer`, `QuantumHestonPricer`, `QuantumSABRPricer`, `QuantumBermudanPricer`, `QuantumCreditCVAPricer`, `QuantumVasicekBondPricer`, `QuantumCIRBondPricer`, `QuantumDupireLocalVolPricer`, `QuantumSwaptionPricer`, `QuantumPortfolioCVaRDecomposer`), Warm-Start CVaR-QAOA / RQAOA cardinality selection, and quantum-native AI algorithms (`QuantumSingularValueTransformation`, `VariationalQuantumDeflation`, `QuantumSubspaceExpansion`, `ProjectedQuantumKernel`, `quantum_advantage_diagnostic`, `VariationalQuantumLinearSolver`, `QuantumHamiltonianLearning`, `IterativeQuantumPhaseEstimator`).
3. **Verified Cross-Framework Interoperability**: Circuit IR with explicit diagnostics (`diagnose`, `interop_capabilities`), converters for Qiskit, PennyLane, Cirq, and OpenQASM 3, and `UniversalHybridBridge` supporting unified PyTorch/JAX/Flax differentiation, symbolic circuit optimization (`optimize_circuit`), target transpilation (`transpile_for_target`), finite-shot L1-importance M3/REM readout mitigation (`shot_sampled_forward`, `readout_mitigated_forward`), unitary gate-folding ZNE (`zne_forward`), exact quasiprobability circuit cutting (`cut_and_evaluate`), batched differentiation (`batched_value_and_grad`), and second-order curvature (`hessian`) — honestly bounded to circuits and structured control flow.

> **Engineering Position on Quantum Simulation Overhead**: Executing simulated quantum circuits on classical CPUs incurs statevector simulation overhead and does not automatically confer a practical advantage over classical neural networks. OpenQML converges its public API (`openqml.__all__`, 50 symbols) around high-performance simulation, tensor networks, native autodiff, rigorous finance, and verified interop rather than marketing small simulated QNN wrappers as drop-in replacements for classical MLPs.

## Install

OpenQML requires Python 3.10 or later.

```sh
python -m pip install openqml
```

The core package depends only on `numpy`, `packaging`, and `psutil`. Optional extras:

- Training frameworks: `openqml[torch]`, `openqml[jax]`, `openqml[flax]`
- Quantum SDK interoperability: `openqml[qiskit]`, `openqml[cirq]`, `openqml[pennylane]`
- GPU backends: `openqml[gpu]` (PyTorch + Triton CUDA on Linux x86-64), `openqml[cuquantum]` / `openqml[cuquantum-cu13]` (CUDA 12/13 on Linux x86-64 or ARM64)
- Stabilizer and chemistry interop: `openqml[stim]`, `openqml[openfermion]`

Check your environment and default backend from the CLI (each command supports `--json`):

```sh
python -m openqml info --json
python -m openqml doctor --json
python -m openqml quickstart --json
python -m openqml benchmark --json
```

## Quickstart

### 1. High-Performance Statevector, Autodiff, and Tensor Networks

```python
import openqml as oq

theta = oq.Parameter("theta")
circuit = oq.Circuit(4).ry(theta, 0).cx(0, 1).cx(1, 2).cx(2, 3)
val = oq.expectation(circuit, oq.PauliString("ZZZZ"), {"theta": 0.4})
grad = oq.adjoint_vjp(circuit, [oq.PauliString("ZZZZ")], {"theta": 0.4}, [[1.0]])
```

For large low-entanglement systems (50–100+ qubits), use `MPSVariationalTrainer` and `tt_dmrg_ground_state`. For native PyTorch (`torch.compile(fullgraph=True)`) and JAX/XLA integration without CPU callbacks, use `TorchQuantumLayer`, `FlaxQuantumLayer`, `jax_quantum_apply`, or `UnifiedHybridLayer`.

### 2. Quantitative Finance (Net-of-Cost Backtesting & Classical-First Risk)

Pass return matrices `(T, N)` directly. Continuous optimization uses exact classical FISTA (`is_quantum_path=False`); cardinality-constrained QUBO selection uses Warm-Start CVaR-QAOA / RQAOA with classical dominance verification; `backtest()` simulates daily weight drift and deducts transaction costs (`transaction_cost_bps`, `slippage_bps`) from realized returns.

```python
import numpy as np
from openqml import QuantPortfolioOptimizer, QuantRiskEstimator

rng = np.random.default_rng(42)
returns = rng.normal([0.0004, 0.0010, 0.0013, -0.0001], [0.014, 0.011, 0.012, 0.016], size=(120, 4))

# Constrained portfolio optimization and net-of-cost rolling backtest
optimizer = QuantPortfolioOptimizer(risk_aversion=1.0, max_weight=0.5, cardinality=2, seed=42)
alloc = optimizer.optimize(returns)
bt = optimizer.backtest(returns, rebalance_every=20, lookback=60, transaction_cost_bps=10.0)
print(f"Net Return: {bt.cumulative_return:.2%}, Gross: {bt.gross_cumulative_return:.2%}, TC: {bt.total_transaction_costs:.2%}")

# Classical-first Sobol QMC tail-risk snapshot (opt-in method="iqae_simulation" available)
risk = QuantRiskEstimator(confidence=0.95, n_paths=1024, seed=42).estimate(returns @ alloc.weights)
```

### 3. Verified Cross-Framework Interoperability (With Explicit Boundaries)

Inspect target expressiveness limits before converting via `interop_capabilities()` and `diagnose()`:

```python
import openqml as oq

caps = oq.interop_capabilities("pennylane")
print(caps.is_lossless_universal_compiler, caps.limitations)

theta = oq.Parameter("theta")
circuit = oq.Circuit(2).ry(theta, 0).cx(0, 1)
qasm3 = oq.convert(circuit.bind({"theta": 0.4}), target="openqasm3").value
```

## Runnable Examples

Run from a source checkout:

| Example | Focus | Command |
| --- | --- | --- |
| [`examples/ten_minute_quickstart.py`](examples/ten_minute_quickstart.py) | Core engine, finance solvers, and quick checks | `PYTHONPATH=src python3 examples/ten_minute_quickstart.py` |
| [`examples/pytorch_zero_physics.py`](examples/pytorch_zero_physics.py) | PyTorch hybrid layer training with NumPy fallback | `PYTHONPATH=src python3 examples/pytorch_zero_physics.py` |
| [`examples/quant_zero_physics.py`](examples/quant_zero_physics.py) | Portfolio optimization, net-of-cost backtesting, and VaR/CVaR | `PYTHONPATH=src python3 examples/quant_zero_physics.py` |


## Compatibility and Optional Wrappers

For backward compatibility, higher-level drop-in wrappers (`HybridLinear`, `HybridResidualBlock`, `HybridMLP`, `HybridClassifier`, `HybridRegressor`, `create_model`, `list_models`) and the one-call functional helper `optimize_cardinality_portfolio` remain lazily importable from `openqml`, though they are intentionally kept outside the converged 50-symbol `openqml.__all__` core surface to avoid overstating simulated small-qubit advantage.

## Guides and Reference

- [Quickstart Guide](docs/TEN_MINUTE_GUIDE.md)
- [Deep Learning Layers and Hybrid Networks](docs/deep-learning.md)
- [Quantitative Finance](docs/finance.md)
- [Models and Estimators](docs/models.md)
- [Stateful and Generative Models](docs/frontier-models.md)
- [Hybrid Training (PyTorch, JAX, Flax, AMP)](docs/hybrid-training.md)
- [Native Quantum Geometry and Natural Gradient](docs/native-geometry.md)
- [Cross-Framework Interoperability (Qiskit, PennyLane, Cirq, OpenQASM)](docs/interoperability.md)
- [Shared Compute Kernel and Compilation](docs/compute.md)
- [Backends, GPU, and Tensor Networks](docs/runtime.md)

[API Reference](docs/api.md) | [Changelog](CHANGELOG.md) | [Contributing](CONTRIBUTING.md) | [Apache-2.0](LICENSE)
