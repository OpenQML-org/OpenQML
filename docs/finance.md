# Portfolio allocation, pricing, and risk

`openqml.finance` provides portfolio allocation, rolling backtests, tail-risk
estimation, and derivatives pricing. Start with return arrays for allocation and
risk, or a probability distribution and payoff table for a pricing plan. Use
the specialized plans to set the circuit, solver, or estimation budget directly.

![OpenQML allocation of six synthetic assets under a 36 percent weight cap](images/finance-flow.png)

| Research task | What to inspect first |
| --- | --- |
| Allocate and rebalance | Weights, chosen optimizer, turnover, costs, and post-cost returns |
| Estimate a loss tail | Confidence level, `var`, `cvar`, and `execution_path` |
| Price a bounded payoff | Scenario probabilities, discounting inputs, and the estimator's reported work |

## Portfolio allocation and backtests

Pass an array of shape `(observations, assets)` to
`QuantPortfolioOptimizer.optimize(returns)`. Each column holds one asset's
arithmetic returns in chronological order. Set `cardinality` to limit the
allocation to a fixed number of assets. Set `max_weight` to cap each position.
The result includes `weights`, `mode_used`, and `is_quantum_path`, which
indicates whether the selected allocation uses a circuit-based method.

Use `.backtest(returns, rebalance_every=20, lookback=60)` to fit weights on
rolling windows and evaluate subsequent returns. Weights drift with realized
returns between rebalances. Use `transaction_cost_bps` and `slippage_bps` to
set trading costs. For a single cardinality-constrained solve, call
`optimize_cardinality_portfolio`.

![Rolling net portfolio value on the six-asset synthetic example](images/portfolio-backtest.png)

## Tail risk and pricing

- `QuantRiskEstimator` defaults to `method="classical"`. The
  result contains value at risk (`var`), expected shortfall (`cvar`),
  and `execution_path`. The `method="iqae_simulation"` option adds a simulated
  iterative quantum amplitude estimation (IQAE) result in `iqae_cvar` when
  the input supports that computation.
- `QuantumTailRiskEstimator` accepts a finite loss distribution. It reuses
  the preparation across cumulative probability and excess-loss estimates.
  When the cumulative probability interval straddles the VaR threshold, it
  uses the supplied probability weights to resolve the cutoff.
- `PayoffOraclePlan` encodes bounded payoffs under an explicitly prepared
  probability distribution. Call `.estimate()` to estimate the discounted
  payoff or `.classical_value(probabilities)` when scenario probabilities are
  already available. IQAE query counts describe the work of the estimator.
  Oracle preparation and device runtime depend on the encoding and backend.

![Simulated portfolio losses with markers for estimated 95 percent VaR and CVaR](images/financial-risk.png)

![Four bounded scenario payoffs and the discounted estimate from a circuit simulated by the NumPy backend](images/finance-payoff.png)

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
