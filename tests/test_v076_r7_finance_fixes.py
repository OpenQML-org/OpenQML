"""Round-7 Quantitative Finance regression tests for OpenQML v0.76.2.

Covers all 8 verified quantitative finance defects:
1. QuantumSABRPricer.price() forward martingale & caplet-floorlet parity (Normal & Lognormal SABR)
2. QuantRiskEstimator.estimate(method="iqae_simulation") CVaR on discrete/tied/zero-inflated losses
3. QuantumFactorCVaRAllocator.allocate() exact Rockafellar-Uryasev LP & subgradient optimality
4. QuantumBarrierPricer.price() initial spot S0 vs barrier H monitoring & in-out parity
5. QuantPortfolioOptimizer._select_cardinality_support() turnover-aware QUBO & full N-vector
liquidation cost
6. QuantumDupireLocalVolPricer.price_option() fine-grid point-mass Rannacher Fokker-Planck &
put-call parity
7. QuantumOptimalExecutionPlanner.solve() strict discrete-lot max_slice_fraction enforcement
8. YieldCurveTermStructureEngine.bond_risk_and_key_rate_dv01() short-maturity & stub-aligned coupon
schedules
"""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.finance.dropin import (
    NSSParams,
    QuantPortfolioOptimizer,
    QuantRiskEstimator,
    YieldCurveTermStructureEngine,
)
from openqml.finance.quantum_greeks import (
    QuantumBarrierPricer,
    QuantumDupireLocalVolPricer,
    QuantumSABRPricer,
)
from openqml.finance.quantum_portfolio import QuantumOptimalExecutionPlanner
from openqml.finance.quantum_risk import QuantumFactorCVaRAllocator

# ---------------------------------------------------------------------------
# Fix 1: QuantumSABRPricer.price() martingale & caplet-floorlet parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "beta,alpha",
    [
        (0.0, 0.01),
        (0.25, 0.02),
        (0.5, 0.05),
        (1.0, 0.30),
    ],
)
def test_fix1_sabr_pricer_matches_black76_and_atm_parity(beta: float, alpha: float) -> None:
    pricer = QuantumSABRPricer(num_qubits=5, epsilon=0.015, seed=42)
    f0 = 0.03
    cap = pricer.price(
        forward=f0,
        strike=f0,
        maturity=1.0,
        rate=0.02,
        alpha=alpha,
        beta=beta,
        rho=-0.3,
        nu=0.4,
        option_type="caplet",
    )
    flr = pricer.price(
        forward=f0,
        strike=f0,
        maturity=1.0,
        rate=0.02,
        alpha=alpha,
        beta=beta,
        rho=-0.3,
        nu=0.4,
        option_type="floorlet",
    )
    rel_cap = abs(cap.discrete_exact_price - cap.black76_analytical_price) / max(
        cap.black76_analytical_price, 1e-12
    )
    rel_flr = abs(flr.discrete_exact_price - flr.black76_analytical_price) / max(
        flr.black76_analytical_price, 1e-12
    )
    assert rel_cap < 0.03, f"beta={beta}: caplet discrete rel_err={rel_cap:.4%}"
    assert rel_flr < 0.03, f"beta={beta}: floorlet discrete rel_err={rel_flr:.4%}"
    # Exact discrete martingale implies ATM caplet - floorlet == 0
    assert abs(cap.discrete_exact_price - flr.discrete_exact_price) < 1e-10


def test_fix1_sabr_pricer_otm_put_call_parity() -> None:
    pricer = QuantumSABRPricer(num_qubits=5, epsilon=0.015, seed=7)
    f0, k, t, r = 0.04, 0.045, 2.0, 0.03
    cap = pricer.price(
        forward=f0,
        strike=k,
        maturity=t,
        rate=r,
        alpha=0.012,
        beta=0.0,
        rho=-0.2,
        nu=0.3,
        option_type="caplet",
    )
    flr = pricer.price(
        forward=f0,
        strike=k,
        maturity=t,
        rate=r,
        alpha=0.012,
        beta=0.0,
        rho=-0.2,
        nu=0.3,
        option_type="floorlet",
    )
    expected_diff = math.exp(-r * t) * (f0 - k)
    assert abs((cap.discrete_exact_price - flr.discrete_exact_price) - expected_diff) < 1e-10


# ---------------------------------------------------------------------------
# Fix 2: QuantRiskEstimator.estimate(method="iqae_simulation") discrete/tied losses
# ---------------------------------------------------------------------------


def test_fix2_iqae_cvar_discrete_zero_inflated_losses() -> None:
    r_disc = np.array([0.0] * 96 + [-0.5] * 4, dtype=np.float64)
    snap = QuantRiskEstimator(
        confidence=0.95, method="iqae_simulation", seed=42, n_paths=2048
    ).estimate(r_disc)
    assert snap.execution_path == "iqae_simulation"
    assert snap.iqae_cvar is not None
    assert 0.34 <= snap.iqae_cvar <= 0.43, f"Unexpected iqae_cvar={snap.iqae_cvar}"
    assert abs(snap.iqae_cvar - snap.cvar) < 0.04


def test_fix2_iqae_cvar_continuous_high_confidence_still_accurate() -> None:
    rng = np.random.default_rng(123)
    returns = rng.normal(0.0002, 0.015, size=500)
    for conf in (0.95, 0.99):
        snap = QuantRiskEstimator(
            confidence=conf, method="iqae_simulation", seed=11, n_paths=2048
        ).estimate(returns)
        assert snap.iqae_cvar is not None
        rel_err = abs(snap.iqae_cvar - snap.cvar) / max(abs(snap.cvar), 1e-12)
        assert rel_err < 0.12, f"conf={conf}: iqae={snap.iqae_cvar:.5f} vs qmc={snap.cvar:.5f}"


# ---------------------------------------------------------------------------
# Fix 3: QuantumFactorCVaRAllocator.allocate() exact LP & subgradient fallback
# ---------------------------------------------------------------------------


def test_fix3_factor_cvar_allocator_achieves_lp_optimum() -> None:
    rng = np.random.default_rng(42)
    T, N = 300, 5
    factors = rng.normal(0.0, 0.01, size=(T, 2))
    loadings = np.array(
        [
            [0.3, 0.1],
            [0.4, 0.2],
            [1.6, 0.8],
            [0.9, 1.2],
            [0.2, 0.3],
        ]
    )
    idio = rng.normal(0.0, 0.004, size=(T, N))
    R = factors @ loadings.T + idio + np.array([0.0004, 0.0005, 0.0010, 0.0007, 0.0003])

    alloc = QuantumFactorCVaRAllocator(
        alpha=0.95, return_weight=0.5, max_weight=0.6, seed=42, num_qubits=5, epsilon=0.02
    )
    res = alloc.allocate(R)
    obj = res.empirical_cvar - 0.5 * res.expected_return
    eq_w = np.full(N, 1.0 / N)
    eq_losses = -(R @ eq_w)
    eq_var = float(np.quantile(eq_losses, 0.95))
    eq_cvar = float(eq_var + np.mean(np.maximum(eq_losses - eq_var, 0.0)) / 0.05)
    eq_obj = eq_cvar - 0.5 * float(np.mean(R @ eq_w))

    assert np.isclose(np.sum(res.weights), 1.0, atol=1e-8)
    assert np.all(res.weights >= -1e-9) and np.all(res.weights <= 0.6 + 1e-8)
    assert obj < eq_obj, f"Optimized obj {obj:.6f} should beat equal-weight {eq_obj:.6f}"
    assert obj <= 0.0072 or obj <= eq_obj * 0.75
    assert res.euler_allocation_error < 1e-10


def test_fix3_factor_cvar_allocator_subgradient_fallback_converges() -> None:
    rng = np.random.default_rng(7)
    R = rng.normal(0.0003, 0.01, size=(200, 5))
    R[:, 0] *= 0.25
    R[:, 1] *= 0.30
    R[:, 2] *= 2.0

    alloc = QuantumFactorCVaRAllocator(
        alpha=0.95, return_weight=0.2, max_weight=0.5, seed=7, num_qubits=5, epsilon=0.02
    )
    res_lp = alloc.allocate(R)
    obj_lp = res_lp.empirical_cvar - 0.2 * res_lp.expected_return

    with patch("scipy.optimize.linprog") as linprog:
        linprog.return_value.success = False
        res_fb = alloc.allocate(R, max_iter=500)
    obj_fb = res_fb.empirical_cvar - 0.2 * res_fb.expected_return

    assert np.isclose(np.sum(res_fb.weights), 1.0, atol=1e-8)
    assert obj_fb <= obj_lp * 1.05 + 1e-5, f"Fallback obj {obj_fb:.6f} too far from LP {obj_lp:.6f}"


# ---------------------------------------------------------------------------
# Fix 4: QuantumBarrierPricer.price() initial spot S0 vs barrier H
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "barrier_type,spot,barrier",
    [
        ("up_and_out_call", 110.0, 110.0),
        ("up_and_out_call", 125.0, 110.0),
        ("up_and_out_put", 115.0, 110.0),
        ("down_and_out_call", 90.0, 90.0),
        ("down_and_out_call", 80.0, 90.0),
        ("down_and_out_put", 85.0, 90.0),
    ],
)
def test_fix4_barrier_already_knocked_out_at_t0(
    barrier_type: str, spot: float, barrier: float
) -> None:
    pricer = QuantumBarrierPricer(
        qubits_per_step=3,
        epsilon=0.02,
        seed=42,
        z_max=3.5,
        confidence_alpha=0.05,
        shots_per_round=64,
    )
    res = pricer.price(
        spot=spot,
        strike=100.0,
        barrier=barrier,
        maturity=1.0,
        rate=0.05,
        sigma=0.2,
        barrier_type=barrier_type,  # type: ignore[arg-type]
    )
    assert res.price == 0.0
    assert res.survival_probability == 0.0
    assert res.price_interval == (0.0, 0.0)


@pytest.mark.parametrize(
    "barrier_type,spot,barrier",
    [
        ("up_and_in_call", 115.0, 110.0),
        ("down_and_in_call", 85.0, 90.0),
    ],
)
def test_fix4_barrier_already_knocked_in_at_t0(
    barrier_type: str, spot: float, barrier: float
) -> None:
    pricer = QuantumBarrierPricer(
        qubits_per_step=3,
        epsilon=0.02,
        seed=42,
        z_max=3.5,
        confidence_alpha=0.05,
        shots_per_round=64,
    )
    res = pricer.price(
        spot=spot,
        strike=100.0,
        barrier=barrier,
        maturity=1.0,
        rate=0.05,
        sigma=0.2,
        barrier_type=barrier_type,  # type: ignore[arg-type]
    )
    assert res.survival_probability == pytest.approx(1.0, abs=1e-12)
    assert res.price > 0.0


# ---------------------------------------------------------------------------
# Fix 5: QuantPortfolioOptimizer._select_cardinality_support() turnover
# ---------------------------------------------------------------------------


def test_fix5_cardinality_support_respects_turnover_and_liquidation_cost() -> None:
    # Assets 2,3,4 have tiny return edge (0.002) over assets 0,1, but turnover_penalty=0.05
    # makes liquidating w_prev=[0.5, 0.5, 0, 0, 0] hugely suboptimal (liquidation cost ~0.10)
    mu = np.array([0.080, 0.080, 0.082, 0.082, 0.082], dtype=np.float64)
    cov = np.eye(5, dtype=np.float64) * 0.04
    w_prev = np.array([0.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)

    opt = QuantPortfolioOptimizer(
        risk_aversion=2.0,
        cardinality=2,
        max_weight=0.8,
        turnover_penalty=0.05,
        mode="cardinality",
        min_weight=0.0,
    )
    alloc = opt.optimize(expected_returns=mu, cov=cov, prev_weights=w_prev)
    active = np.flatnonzero(alloc.weights > 1e-6)
    assert np.array_equal(active, np.array([0, 1])), f"Expected [0, 1], got {active}"
    np.testing.assert_allclose(alloc.weights, w_prev, atol=1e-3)


def test_fix5_cardinality_support_switches_when_return_edge_exceeds_turnover() -> None:
    # Asset 4 has a massive return edge (0.50 vs 0.01) that easily outweighs turnover_penalty=0.01
    mu = np.array([0.01, 0.01, 0.01, 0.01, 0.50], dtype=np.float64)
    cov = np.eye(5, dtype=np.float64) * 0.04
    w_prev = np.array([0.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)

    opt = QuantPortfolioOptimizer(
        risk_aversion=2.0,
        cardinality=2,
        max_weight=0.8,
        turnover_penalty=0.01,
        mode="cardinality",
        min_weight=0.0,
    )
    alloc = opt.optimize(expected_returns=mu, cov=cov, prev_weights=w_prev)
    assert alloc.weights[4] > 0.4


# ---------------------------------------------------------------------------
# Fix 6: QuantumDupireLocalVolPricer.price_option() flat-vol BS & parity
# ---------------------------------------------------------------------------


def test_fix6_dupire_local_vol_flat_vol_matches_bs_and_put_call_parity() -> None:
    pricer = QuantumDupireLocalVolPricer(num_price_qubits=5, time_steps=20, epsilon=0.015, seed=42)
    spot, strike, rate, div, maturity, vol = 100.0, 100.0, 0.05, 0.01, 1.0, 0.20
    call_res = pricer.price_option(
        spot=spot,
        strike=strike,
        rate=rate,
        div=div,
        maturity=maturity,
        atm_vol=vol,
        skew=0.0,
        smile=0.0,
        term_slope=0.0,
        option_type="call",
    )
    put_res = pricer.price_option(
        spot=spot,
        strike=strike,
        rate=rate,
        div=div,
        maturity=maturity,
        atm_vol=vol,
        skew=0.0,
        smile=0.0,
        term_slope=0.0,
        option_type="put",
    )
    # Discrete PDE prices closely match analytical Black-Scholes
    assert abs(call_res.discrete_exact_price - call_res.black_scholes_atm_price) < 0.15
    assert abs(put_res.discrete_exact_price - put_res.black_scholes_atm_price) < 0.15
    # Put-call parity: C - P == S*exp(-qT) - K*exp(-rT)
    parity_lhs = call_res.discrete_exact_price - put_res.discrete_exact_price
    parity_rhs = spot * math.exp(-div * maturity) - strike * math.exp(-rate * maturity)
    assert abs(parity_lhs - parity_rhs) < 0.02


# ---------------------------------------------------------------------------
# Fix 7: QuantumOptimalExecutionPlanner.solve() strict max_slice_fraction
# ---------------------------------------------------------------------------


def test_fix7_optimal_execution_rejects_discrete_lot_infeasibility() -> None:
    # 3 lots across 2 slices with max_slice_fraction=0.5 -> floor(0.5 * 3) = 1 lot/slice -> 2 < 3
    planner = QuantumOptimalExecutionPlanner(
        total_shares=300.0,
        num_slices=2,
        lot_size=100.0,
        max_slice_fraction=0.5,
        horizon=1.0,
        volatility=0.02,
        permanent_impact=2.5e-07,
        temporary_impact=2.5e-06,
        bid_ask_spread=0.01,
        risk_aversion=1e-06,
    )
    with pytest.raises(ValidationError, match="Infeasible discrete lot schedule"):
        planner.solve()


def test_fix7_optimal_execution_enforces_hard_cap_when_feasible() -> None:
    planner = QuantumOptimalExecutionPlanner(
        total_shares=1000.0,
        num_slices=4,
        lot_size=100.0,
        max_slice_fraction=0.3,
        risk_aversion=1e-2,
        horizon=1.0,
        volatility=0.02,
        permanent_impact=2.5e-07,
        temporary_impact=2.5e-06,
        bid_ask_spread=0.01,  # strong urgency to push slices against the cap
    )
    res = planner.solve()
    assert np.isclose(np.sum(res.trade_schedule), 1000.0, atol=1e-9)
    assert np.all(res.trade_schedule <= 300.0 + 1e-9)


# ---------------------------------------------------------------------------
# Fix 8: YieldCurveTermStructureEngine.bond_risk_and_key_rate_dv01() short maturity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("maturity,freq", [(0.1, 2), (0.2, 2), (0.25, 2), (1.25, 2), (0.05, 4)])
def test_fix8_bond_risk_short_maturity_and_stub_coupon(maturity: float, freq: int) -> None:
    engine = YieldCurveTermStructureEngine()
    nss = NSSParams(0.04, -0.01, 0.005, 0.002, 1.5, 4.0)
    res = engine.bond_risk_and_key_rate_dv01(
        nss,
        maturity=maturity,
        coupon_rate=0.04,
        freq=freq,
        face=100.0,
        key_tenors=(1.0, 2.0, 5.0, 10.0, 30.0),
        bump_bp=1.0,
    )
    assert math.isfinite(res["price"]) and res["price"] > 0.0
    assert 0.0 < res["duration"] <= maturity + 1e-12
    assert res["parallel_dv01"] > 0.0
    np.testing.assert_allclose(res["sum_key_rate_dv01"], res["parallel_dv01"], rtol=1e-4)


def test_fix8_bond_risk_validates_maturity_and_freq() -> None:
    engine = YieldCurveTermStructureEngine()
    nss = NSSParams(0.04, -0.01, 0.005, 0.002, 1.5, 4.0)
    with pytest.raises(ValidationError):
        engine.bond_risk_and_key_rate_dv01(
            nss,
            maturity=0.0,
            freq=2,
            coupon_rate=0.04,
            face=100.0,
            key_tenors=(1.0, 2.0, 5.0, 10.0, 30.0),
            bump_bp=1.0,
        )
    with pytest.raises(ValidationError):
        engine.bond_risk_and_key_rate_dv01(
            nss,
            maturity=-1.0,
            freq=2,
            coupon_rate=0.04,
            face=100.0,
            key_tenors=(1.0, 2.0, 5.0, 10.0, 30.0),
            bump_bp=1.0,
        )
    with pytest.raises(ValidationError):
        engine.bond_risk_and_key_rate_dv01(
            nss,
            maturity=2.0,
            freq=0,
            coupon_rate=0.04,
            face=100.0,
            key_tenors=(1.0, 2.0, 5.0, 10.0, 30.0),
            bump_bp=1.0,
        )


@pytest.mark.parametrize("n_paths, batches", [(4, 2), (17, 3), (65, 8), (127, 6)])
def test_risk_qmc_uses_exact_requested_number_of_paths(n_paths, batches, monkeypatch):
    from openqml.finance import dropin

    original = dropin.np.interp
    observed = []

    def counted(values, *args, **kwargs):
        observed.append(values.size)
        return original(values, *args, **kwargs)

    monkeypatch.setattr(dropin.np, "interp", counted)
    estimator = QuantRiskEstimator(confidence=0.95, n_paths=n_paths, seed=7, qmc_batches=batches)
    result = estimator.estimate(np.linspace(-0.02, 0.03, 50))
    assert result.num_paths == n_paths
    assert observed == [n_paths]
    assert np.isfinite(result.qmc_std_error)
    assert result.cvar >= result.var


def test_execution_preserves_supplied_lot_size_and_accepts_single_slice():
    config = dict(
        total_shares=200.0,
        num_slices=1,
        lot_size=100.0,
        max_slice_fraction=1.0,
        horizon=1.0,
        volatility=0.02,
        permanent_impact=2.5e-7,
        temporary_impact=2.5e-6,
        bid_ask_spread=0.01,
        risk_aversion=1e-6,
    )
    res = QuantumOptimalExecutionPlanner(**config).solve()
    np.testing.assert_allclose(res.trade_schedule, [200.0])
    with pytest.raises(ValidationError, match="integer multiple of lot_size"):
        QuantumOptimalExecutionPlanner(**dict(config, total_shares=225.0)).solve()
    with pytest.raises(ValidationError, match="num_slices"):
        QuantumOptimalExecutionPlanner(**dict(config, num_slices=2.5))
    with pytest.raises(ValidationError, match="finite"):
        QuantumOptimalExecutionPlanner(**dict(config, volatility=float("nan")))


def test_execution_bulk_lots_stops_at_pairwise_local_minimum():
    planner = QuantumOptimalExecutionPlanner(
        total_shares=200_000_000.0,
        num_slices=5,
        lot_size=1.0,
        max_slice_fraction=0.25,
        horizon=1.0,
        volatility=0.8,
        permanent_impact=1e-7,
        temporary_impact=1e-6,
        bid_ask_spread=0.0,
        risk_aversion=0.3,
    )
    res = planner.solve()
    trades = res.trade_schedule
    np.testing.assert_allclose(trades.sum(), planner.total_shares)
    np.testing.assert_array_equal(trades, np.round(trades))
    assert np.all(trades <= planner.total_shares * planner.max_slice_fraction)
    score = res.certainty_equivalent_cost
    for i in range(len(trades)):
        for j in range(len(trades)):
            if i == j or trades[i] < 1 or trades[j] + 1 > planner.total_shares * 0.25:
                continue
            other = trades.copy()
            other[i] -= 1
            other[j] += 1
            assert planner._evaluate_schedule(other)[5] >= score - 4 * np.spacing(score)
