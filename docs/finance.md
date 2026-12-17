# Portfolio allocation, pricing, and risk

The finance module focuses on the numerical problems behind portfolio
allocation, risk measurement and derivatives pricing. Classical statistics
and optimization provide the starting point; selected tasks also expose
quantum-circuit methods, including QAOA for fixed-cardinality allocation
and amplitude estimation for finite loss or payoff distributions.

The high-level interfaces accept price or return data and provide portfolio
weights, rolling evaluation and risk figures. When working with a particular
quantum method, the lower-level plans expose the scenario preparation,
loss or payoff encoding, and query budget. Inspect the execution method
recorded in each result rather than assuming that a quantum path was used.

| Research task | Input | Output to inspect |
| --- | --- | --- |
| Allocate and rebalance | Chronological asset returns and position constraints | Weights, `mode_used`, turnover, costs, and post-cost portfolio returns |
| Estimate a loss tail | Portfolio returns, or asset returns with weights | Confidence level, `var`, `cvar`, and `execution_path` |
| Price a bounded payoff | A bound circuit preparing the scenario distribution, a payoff table, and a discount factor | Estimated present value, interval, and oracle query counts when applicable |

## Portfolio allocation and backtests

Pass arithmetic returns of shape `(observations, assets)` to
`QuantPortfolioOptimizer.optimize(returns)`. Use decimal returns such as
`0.01` for one percent. You can also pass prices or a covariance matrix with
expected returns. `cardinality` sets the number of selected assets, and
`min_weight` and `max_weight` constrain the selected positions.

In `mode="auto"`, the allocator uses continuous classical optimization when
`cardinality=None`. With a fixed cardinality, it selects an asset subset and
optimizes the weights for that subset. Check `mode_used` and
`is_quantum_path` to see which method produced the allocation. The
`optimize_cardinality_portfolio` helper provides a direct entry point for a
fixed-cardinality solve.

Use `.backtest(returns, rebalance_every=20, lookback=60)` to fit weights from
past windows and evaluate them on subsequent returns. Weights drift with
realized returns between rebalances. `transaction_cost_bps` and
`slippage_bps` set one-way cost assumptions. Set `periods_per_year` to match
the frequency of your return observations when reading annualized figures.

## Tail risk and pricing

- `QuantRiskEstimator` estimates value at risk (`var`) and expected shortfall
  (`cvar`) in loss units using `method="classical"` by default. With a matrix
  of asset returns, pass `weights=` to form the portfolio series. The default
  for a returns matrix is equal weighting. `method="iqae_simulation"` adds a
  simulated iterative quantum amplitude estimation result in `iqae_cvar` when
  the input supports it. `execution_path` identifies the calculation used.
- `QuantumTailRiskEstimator` accepts a finite loss distribution. It reuses
  the preparation across cumulative probability and excess-loss estimates.
  When the cumulative probability interval straddles the VaR threshold, it
  uses the supplied probability weights to resolve the cutoff.
- `PayoffOraclePlan` encodes a payoff for each basis state of a unitary
  preparation circuit. Call `.estimate()` to estimate the discounted payoff.
  Given explicit scenario probabilities, `.classical_value(probabilities)`
  computes their discounted weighted sum. The pricing workload also includes
  oracle construction and circuit execution.

## Finance modules

| Module | Use it for |
| --- | --- |
| `quantum` | Build fixed-cardinality portfolio objectives and QAOA circuits with `CardinalityProblem` and `CardinalityQAOAPlan`. |
| `quantum_portfolio` | Solve cardinality-constrained portfolios with warm-start CVaR-QAOA or recursive QAOA. |
| `quantum_risk` | Estimate portfolio tail risk from explicit losses with `QuantumTailRiskEstimator`. |
| `pricing` | Encode a finite payoff table with `PayoffOraclePlan`. |
| `rough_vol_iqae` | Price options under rough Bergomi stochastic volatility with `RoughBergomiQuantumPricer`. |
| `quantum_greeks` | Estimate option sensitivities and price selected derivatives. |
| `credit_risk` | Estimate losses from credit portfolios with `QuantumCreditRiskEstimator`. |
| `copula` | Fit joint return distributions and generate stress scenarios with `QuantumCopulaPlan`. |
| `df_dro` | Train a decision-focused Wasserstein distributionally robust allocation policy with `DecisionFocusedWDROPlan`. |
| `dropin` | Allocate portfolios, estimate tail risk, and fit factor signals with the high-level interfaces. |

See the [getting started guide](TEN_MINUTE_GUIDE.md#allocate-a-portfolio-and-estimate-risk)
for a portfolio workflow.
