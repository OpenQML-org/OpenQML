# Quantum–classical quantitative finance

`openqml.finance` provides portfolio selection circuits, payoff oracles, and
risk estimators. The high-level interfaces also provide classical allocation
and rolling backtests.

## Modules

- **`openqml.finance.quantum`**: Hard-cardinality portfolio QUBOs, Ising Hamiltonians, and constraint-preserving XY/CD-QAOA circuits (`CardinalityProblem`, `CardinalityQAOAPlan`, `PortfolioSelection`).
- **`openqml.finance.quantum_portfolio`**: Warm-Start CVaR-QAOA and Recursive QAOA (`WarmStartCVaRQAOAPlan`, `RecursiveQAOAPlan`, `optimize_cardinality_portfolio`) combining convex classical warm-starts with quantum combinatorial search under cardinality constraints.
- **`openqml.finance.pricing`**: Coherent bounded-payoff quantum oracle encoding (`PayoffOraclePlan`) for amplitude-estimation-based pricing and risk estimation.
- **`openqml.finance.rough_vol_iqae`**: Rough Bergomi stochastic volatility pricing coupled with matrix-free Iterative Quantum Amplitude Estimation (`IterativeQuantumAmplitudeEstimator`, `RoughBergomiQuantumPricer`).
- **`openqml.finance.copula`**: Quantum Circuit Born Machine (QCBM) multivariate copula modeling (`QuantumCopulaPlan`) for joint tail dependence generation.
- **`openqml.finance.df_dro`**: Decision-Focused Wasserstein Distributionally Robust Optimization (`DecisionFocusedWDROPlan`, `BoundedSpectrumPolicy`, `DeadzoneProjectionPlan`) pairing bounded quantum-expectation spectral policies with differentiable $L_1$ transaction-cost deadzone projections.
- **`openqml.finance.dropin`**: High-level entry points (`QuantPortfolioOptimizer`, `QuantAlphaSignal`, `QuantRiskEstimator`) exposing explicit execution-path metadata (`is_quantum_path`, `execution_path`) and transaction-cost-aware rolling backtests with daily weight drift.

## Execution paths

- `QuantRiskEstimator` defaults to `method="classical"`. The
  `method="iqae_simulation"` option estimates an encoded payoff using simulated
  amplitude-estimation shots.
- `QuantPortfolioOptimizer` reports the chosen solver in `execution_path` and
  identifies circuit-based allocations with `is_quantum_path`.
- `QuantumTailRiskEstimator` reuses the distribution preparation across CDF
  and excess-loss estimates. If a CDF interval straddles the VaR threshold,
  it resolves the comparison using the supplied probability weights. It bounds
  CVaR by the supported losses.
- IQAE query counts model calls to the state-preparation oracle and its
  inverse. They track algorithmic work separately from state preparation,
  device execution time, and trading outcomes.
