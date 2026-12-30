# Quantitative finance

The `openqml.finance` module solves core numerical problems in portfolio allocation and risk estimation as well as derivatives pricing. Classical statistics and optimization form the default path. Selected tasks also expose quantum-circuit methods such as QAOA for fixed-cardinality allocation and iterative quantum amplitude estimation (IQAE) for finite loss or payoff distributions.

High-level interfaces take return matrices directly and return portfolio weights or risk metrics. Lower-level plans expose scenario state preparation and payoff encoding along with query budgets. Always inspect the execution path recorded on each result object rather than assuming a quantum backend ran.

| Task | Input | Output fields to inspect |
| --- | --- | --- |
| Portfolio allocation | Chronological asset returns with position bounds | `weights` and `mode_used` plus turnover and post-cost returns |
| Tail-risk estimation | Portfolio returns (or asset returns with weights) | Confidence level with `var` and `cvar` plus `execution_path` |
| Bounded payoff pricing | Bound scenario circuit with payoff table and discount factor | Estimated present value with confidence interval and oracle query count |

## Mathematical foundations

### Mean-variance allocation and cardinality constraints

Given expected returns `mu` and covariance matrix `Sigma`, the standard mean-variance objective minimizes:

```text
(lambda / 2) * w^T * Sigma * w - mu^T * w
```

The solver can also penalize turnover from prior holdings and enforce position bounds. Fixed-cardinality allocation adds binary selection variables `x_i in {0, 1}` satisfying `sum_i x_i = k` for a target holding count `k`. Discrete asset selection and continuous weight optimization are treated as separate stages.

The fixed-cardinality QAOA plan encodes the quadratic binary objective as a diagonal Hamiltonian via `x_i = (1 - Z_i) / 2`. It prepares a feasible initial state and applies cost phase rotations followed by an XX/YY exchange mixer that preserves Hamming weight in the unitary model. A classical optimizer updates the circuit angles. Continuous weight optimization can then refine the selected subset.

### Scenario distributions and amplitude estimation

For a finite scenario distribution with probabilities `p_i` and normalized payoffs `f_i in [0, 1]`, the preparation and encoding circuit maps the zero register to:

```text
sum_i sqrt(p_i) |i> (sqrt(1 - f_i) |0> + sqrt(f_i) |1>)
```

The probability of measuring `1` on the objective qubit equals `a = sum_i p_i * f_i`. IQAE estimates `a` through controlled amplitude amplification across selected powers and returns statistical confidence intervals. Pricing plans rescale the normalized estimate back to original payoff units and apply the discount factor. Building the state-preparation and payoff-encoding circuits is part of the total computational cost.

For loss distributions, indicator functions estimate threshold probabilities in the same way. At confidence level `alpha`:

- **Value at risk (VaR)**: `VaR_alpha = inf { z : Pr(L <= z) >= alpha }`
- **Expected shortfall (CVaR)**: `CVaR_alpha = VaR_alpha + E[max(L - VaR_alpha, 0)] / (1 - alpha)`

The risk estimator can evaluate cumulative probabilities and excess loss through separate readouts. When the full distribution is available explicitly, classical probability evaluation remains directly usable.

These formulations define the numerical problem rather than guaranteeing a speedup. Actual runtime and oracle cost depend on scenario representation and circuit depth plus readout budget and execution backend.

When compiled preparation and Grover-iteration depths are available,
`AdaptiveAmplitudeEstimationPlan.from_compiled_depths` assigns shot cost
`D_A + m * D_Q` to power `m`. Supply an optional `max_coherent_depth`
to disallow longer circuits. If only preparation fits, the same confidence
sequence runs on direct sampling at power zero. Pass the plan to the
existing payoff-estimation interface. On the resulting amplitude estimate,
`depth_weighted_cost(D_A, D_Q)` reports the sum of shot-weighted depths.
This is a compiled-depth proxy, not a runtime estimate. The importance of
coherent depth alongside query counts is discussed in
[The Cost of Local Readout in Amplitude-Encoded Quantum Simulations](https://arxiv.org/abs/2612.35380).

### Jump-diffusion and variance swaps

`QuantumJumpDiffusionPricer` and `QuantumVarianceSwapPricer` select the
Poisson jump-count interval from the model's expected jump count and
`tail_probability` (default `1e-12`), not a fixed maximum count. Grid
probabilities are accumulated in memory-sized blocks using log-domain
weights. If an explicitly supplied `max_jumps` excludes too much probability
mass, pricing raises a resource error. The Merton analytical method accepts
an explicit partial-sum limit for callers who need it and otherwise uses
the probability-controlled support. IQAE confidence intervals describe
the finite payoff grid; discretization and model-tail error are separate.


## Portfolio allocation and backtests

Set risk aversion, the lower and upper asset weight bounds and the turnover penalty explicitly. Risk estimation requires a confidence level and a path count. `QuantAlphaSignal` takes `epochs` and `lr` from the caller. The [command-line example](../examples/quant_zero_physics.py) reads a return matrix and a separate configuration file.


Pass arithmetic returns of shape `(observations, assets)` in decimal units (for example, `0.01` for 1%) to `QuantPortfolioOptimizer.optimize(returns)`. You can also supply prices or an explicit covariance matrix with expected returns. Configure `cardinality` to fix the number of holdings and set `min_weight` and `max_weight` to bound position sizes.

The default net exposure is one. Pass `net_exposure=0.0` with signed
`asset_bounds` for a market-neutral allocation, a scalar for another net
exposure, a pair `(lower, upper)` for an interval, or `None` to omit the
net exposure constraint. Per-asset bounds and custom linear constraints
remain independent. Effective holdings use gross-normalized absolute
positions, so the measure remains meaningful for long-short allocations.

In `mode="auto"`:

- With `cardinality=None`, the optimizer runs continuous classical optimization.
- With an integer `cardinality`, it selects an asset subset and optimizes weights over that subset.

Check `alloc.mode_used` and `alloc.is_quantum_path` to confirm which solver ran. For a direct single-call entry point on fixed-cardinality problems, use `optimize_cardinality_portfolio`. Its automatic method selects the exact minimum mean-variance objective directly when only one asset can be held. For other cardinalities, auto routes by the number of feasible combinations and the configurable exact-search work budget, not asset count. Both portfolio interfaces accept `max_exact_states` (set it to `None` to request an unbounded exact subset search). Above the budget, recursive QAOA uses exact one-layer Ising correlations including fields and all couplings; deeper schedules use a memory-checked statevector. `RecursiveQAOAPlan.solve(gammas=..., betas=...)` accepts caller-specified angles at the configured depth. The subset objective assumes equal weights; subsequent continuous optimization does not certify the global mixed-variable optimum.

For `WarmStartCVaRQAOAPlan.solve()`, the default decoder selects the most probable feasible bitstring, breaking probability ties by cost. Set `min_probability` to select the lowest-cost positive-mass feasible outcome satisfying an absolute probability threshold. The selected binary objective is independently recomputed from the original QUBO and checked against the hard cardinality constraint. No zero-mass outcome is presented as a quantum result. This is not a multi-tenant hardware crosstalk detector.

Supply the rebalance interval, lookback, transaction costs, slippage, risk-free rate and periods per year to `.backtest(returns, **settings)` to fit weights on rolling historical windows and evaluate out-of-sample performance. Position weights drift with realized returns between rebalances. Configure `transaction_cost_bps` and `slippage_bps` for one-way trading costs. Set `periods_per_year` to match your observation frequency when computing annualized statistics.

## Tail risk and pricing

`HestonCOSParams` and `RoughBergomiParams` require complete market inputs. Pass rates, dividends, volatility parameters and correlations in consistent units. The rough volatility pricer also accepts individual inputs with either volatility or initial variance.

`HybridQuantumClassicalPricer.estimate_portfolio_tail_risk` accepts the return matrix, weights, confidence and a `QuantumCopulaConfig` covering every asset. The copula uses the pairwise root mean square distance across all observations to scale the supplied bandwidths. Large grids use separable Gaussian factors and tiled data kernels within `max_memory_mb`. The grid still grows exponentially with the product of asset count and qubits per asset.


- **`QuantRiskEstimator`**: estimates `var` and `cvar` in loss units with `method="classical"` by default. When given a 2D asset-return matrix, pass `weights` to construct the portfolio series (defaulting to equal weights). Set `method="iqae_simulation"` to include a simulated IQAE estimate in `iqae_cvar` when supported. Inspect `execution_path` to verify the active path.
- **`QuantumTailRiskEstimator`**: operates on an explicit finite loss distribution and reuses state preparation across cumulative-probability and excess-loss estimates. When the cumulative probability interval straddles the VaR cutoff, it resolves the threshold using the supplied probability weights.
- **`PayoffOraclePlan`**: encodes a payoff table across basis states of a unitary preparation circuit. Call `.estimate()` for the discounted quantum estimate or `.classical_value(probabilities)` for the exact discounted weighted sum.

### CVaR from a coherent payoff oracle

`CVaREstimationPlan` estimates upper-tail CVaR from losses scaled to `[0, 1]`.
For 95% loss confidence, request `tail_probability=0.05`. Each threshold oracle
marks the expected excess loss above that threshold. The result includes a
simultaneous confidence interval over the search and the consumed oracle-query
count. `converged` indicates whether the interval meets the requested tolerance.

```python
import numpy as np
from openqml import AmplitudeOracle
from openqml.finance import CVaREstimationPlan, build_payoff_circuit

losses = np.array([0.1, 0.4, 0.65, 1.0])
probabilities = [0.25, 0.45, 0.25, 0.05]


def payoff(threshold):
    preparation = build_payoff_circuit(probabilities, np.maximum(losses - threshold, 0))
    return AmplitudeOracle(preparation, preparation.num_qubits - 1)


plan = CVaREstimationPlan(tail_probability=0.2, tolerance=0.1, max_queries=10_000)
result = plan.run(payoff, backend="numpy", seed=104)
print(result.cvar, result.interval, result.oracle_queries, result.converged)
```

The outer search uses an interval-based adaptation of [CVaREst](https://arxiv.org/abs/2612.30689).
Its query cost depends on the Grover powers, calibrated visibility, and payoff
circuits available to the adaptive amplitude estimator.

## Finance submodules

| Module | Purpose |
| --- | --- |
| `openqml.finance.quantum` | Fixed-cardinality objectives and QAOA circuits via `CardinalityProblem` and `CardinalityQAOAPlan` |
| `openqml.finance.quantum_portfolio` | Warm-start CVaR-QAOA and recursive QAOA portfolio solvers |
| `openqml.finance.quantum_risk` | Tail-risk estimation on explicit loss distributions via `QuantumTailRiskEstimator` |
| `openqml.finance.cvar` | Upper-tail CVaR with coherent payoff oracles and a total query budget |
| `openqml.finance.pricing` | Finite payoff oracle encoding via `PayoffOraclePlan` |
| `openqml.finance.rough_vol_iqae` | Option pricing under rough Bergomi volatility via `RoughBergomiQuantumPricer` |
| `openqml.finance.quantum_greeks` | Option sensitivity estimation and derivative pricing |
| `openqml.finance.credit_risk` | Credit portfolio loss estimation via `QuantumCreditRiskEstimator` |
| `openqml.finance.copula` | Joint return modeling and stress scenario generation via `QuantumCopulaPlan` |
| `openqml.finance.df_dro` | Decision-focused Wasserstein distributionally robust allocation via `DecisionFocusedWDROPlan` |
| `openqml.finance.dropin` | High-level interfaces for portfolio allocation and tail risk plus alpha signals |

For a runnable end-to-end portfolio and risk script, see the [getting started guide](TEN_MINUTE_GUIDE.md#portfolio-allocation-and-risk-estimation).

## Discrete-time quantum-walk option smiles

`QuantumWalkPricer` evolves a two-component coin state and conditional
position shifts on a finite reachable support. The Born probabilities may be
asymmetric or bimodal because amplitudes interfere; no random paths are needed.

```python
from openqml.finance import QuantumWalkPricer

pricer = QuantumWalkPricer(steps=128)
strikes = [80, 90, 100, 110, 120]
calls = pricer.prices(
    strikes,
    spot=100,
    maturity=1.5,
    rate=0.03,
    theta=0.72,
    omega=1.2,
    phi=0.8,
    scale=0.25,
)
```

The terminal price on position `x` is proportional to
`exp(scale * sqrt(T) * x / steps)`; the normalization enforces the risk-neutral
forward price. Discounted expectations therefore satisfy strike monotonicity,
convexity and put-call parity for the modeled maturity. Scale is a dispersion
parameter, not necessarily an annualized volatility. The same pricing function
accepts PyTorch or JAX tensors and retains their differentiation paths.
`calibrate(strikes, market_prices, ...)` provides a bounded SciPy least-squares
fit for the coin and dispersion parameters, fixing the redundant coin phase.

[De Backer et al. (2026)](https://arxiv.org/abs/2612.07502) report improved fits
against their classical walk in a majority of options curves beyond 200 days.
The OpenQML implementation includes an explicit martingale normalization and
should be evaluated against classical models on held-out market observations.
It is opt-in: it does not replace the established pricing paths, establish
cross-maturity arbitrage freedom.


## Sparse circuit execution for cardinality portfolios

`CardinalityQAOAPlan.value_and_gradient(weights)` returns the exact circuit energy and gradient together through a reusable Pauli rewind plan. Choose `backend="pauli-rewind"` in `expectation` for a batch of concrete weight vectors. Use `prepare_rewind` to configure native execution, support and work budgets explicitly. Framework training can use the same circuit and observables through `to_spec()` and the sparse gradient method.

`expectation` selects the automatic execution backend for NumPy inputs and retains native PyTorch or JAX execution for framework tensors. An explicit backend is honored, including `backend="numpy"` or a backend instance. Pass `dense_qubit_limit` only when an explicit width threshold for automatic MPS selection is desired; otherwise execution is determined by the scheduler and resource budgets.

For shot-based portfolio candidates, `sample` and `solve` accept `backend="mps"`. The shared simulator can also select MPS measurement automatically when a connected unitary component cannot fit its dense statevector in the memory budget. This path retains the full admitted MPS bond spaces and does not relax the cardinality constraint or bypass the classical cost-gain check. Exact support and bond dimensions can still be expensive on strongly entangling problems; admitted circuit size is determined by the memory and execution budgets.


The discrete `QuantumOptimalExecutionPlanner` preserves the requested `lot_size`: `total_shares` must be a whole number of lots and the per-slice participation cap must permit full liquidation. It supports a single slice as well as multi-period schedules. The continuous warm start allocates integer lots in bulk and refines feasible exchanges until the objective no longer decreases under those exchanges. This is a local optimization, not a guarantee of the global discrete optimum or a quantum speedup.

`CardinalityProblem.refine` searches feasible swaps in memory-sized tiles
and stops when no improving swap is found (or at the caller's explicit
`max_swaps` limit). The optional `max_work` is checked during the search.
Each accepted swap must strictly improve the computed original objective.

`QuantumWalkPricer.distribution` accepts a custom initial position wavepacket
of any positive width, or four equally sized real/imaginary coin components.
A width-`w` wavepacket has positions starting at `-(w // 2)` and evolves on
the full `w + 2 * steps` reachable grid. A point-source default returns only
the reachable parity. Memory and arithmetic work are admitted from this
actual shape; custom `max_memory_mb` and `max_work` are optional.

The American and barrier PDE solver accepts caller-selected grid sizes.
Its space minimum is three intervals (four nodes for interpolation and
Greek stencils), with at least one time step. Such a coarse grid is a
valid discretization, not an accuracy guarantee; refine the grid for the
required pricing and Greek tolerances. Projected SOR requires a relaxation
factor strictly between zero and two.
