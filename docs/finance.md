# Quantum-Classical Hybrid Finance

`openqml.finance` contains **only genuine quantum-classical hybrid quantitative finance modules** where quantum circuits, Hamiltonians, Born probability machines, or amplitude estimation serve as an integral computational core rather than decorative add-ons to classical routines.

## Retained Modules

- **`openqml.finance.quantum`**: Hard-cardinality portfolio QUBOs, Ising Hamiltonians, and constraint-preserving XY/CD-QAOA circuits (`CardinalityProblem`, `CardinalityQAOAPlan`, `PortfolioSelection`).
- **`openqml.finance.quantum_portfolio`**: Warm-Start CVaR-QAOA and Recursive QAOA (`WarmStartCVaRQAOAPlan`, `RecursiveQAOAPlan`, `optimize_cardinality_portfolio`) combining convex classical warm-starts with quantum combinatorial search under cardinality constraints.
- **`openqml.finance.pricing`**: Coherent bounded-payoff quantum oracle encoding (`PayoffOraclePlan`) for amplitude-estimation-based pricing and risk estimation.
- **`openqml.finance.rough_vol_iqae`**: Rough Bergomi stochastic volatility pricing coupled with matrix-free Iterative Quantum Amplitude Estimation (`IterativeQuantumAmplitudeEstimator`, `RoughBergomiQuantumPricer`).
- **`openqml.finance.copula`**: Quantum Circuit Born Machine (QCBM) multivariate copula modeling (`QuantumCopulaPlan`) for joint tail dependence generation.
- **`openqml.finance.df_dro`**: Decision-Focused Wasserstein Distributionally Robust Optimization (`DecisionFocusedWDROPlan`, `BoundedSpectrumPolicy`, `DeadzoneProjectionPlan`) pairing bounded quantum-expectation spectral policies with differentiable $L_1$ transaction-cost deadzone projections.
- **`openqml.finance.dropin`**: High-level entry points (`QuantPortfolioOptimizer`, `QuantAlphaSignal`, `QuantRiskEstimator`) exposing explicit execution-path metadata (`is_quantum_path`, `execution_path`) and transaction-cost-aware rolling backtests with daily weight drift.

## Scope Policy

Purely classical finance solvers and classical heuristics with small bolt-on circuits have been removed from `openqml.finance` so the package stays focused on genuine quantum-classical hybrid algorithms.

## Execution Path Transparency

- `QuantRiskEstimator` defaults to `method="classical"` and supports opt-in `method="iqae_simulation"` for matrix-free Iterative Quantum Amplitude Estimation benchmarking.
- `QuantPortfolioOptimizer` sets `PortfolioAllocation.is_quantum_path` explicitly (`True` for `cardinality`/`born`/`hybrid` quantum paths, `False` for pure-classical `continuous` FISTA).
