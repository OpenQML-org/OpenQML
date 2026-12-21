"""Round-6 Quant Finance Regression Tests for OpenQML v0.76.2.

Covers all 8 verified quant finance defects:
1. MultiAssetBasketPricer: sum(w) drift factor in geometric_basket_closed_form
   and positive homogeneity via normalized geometric control variate.
2. AmericanBarrierPDESolver: Reiner-Rubinstein down-and-out call for H > K
   (and continuity at H == K, plus H < K preservation).
3. QuantumOUMeanReversionPlanner._fit_ou_mle: stable AR(1) estimation without
   1e12 blow-up on persistent, random-walk, and explosive spreads.
4. QuantumFactorCVaRAllocator: infeasible max_weight ValidationError and exact
   Rockafellar-Uryasev CVaR + tie-splitting Euler marginal CVaR on tied losses.
5. QuantumRegimeKellyAllocator: HMM regime-weighted VaR, CVaR, and CVaR
   subgradient using sample_w.
6. QuantumCIRBondPricer: exact CDF bin integration from x_lo = 0.0 when Feller
   condition is violated (2*kappa*theta < sigma^2).
7. AmericanBarrierPDESolver.price_american: smooth log-spot interpolation at
   x0 = ln(spot) so odd and even n_space agree closely.
8. QuantPortfolioOptimizer.backtest: drawdown anchored at initial NAV 1.0 and
   signed infinity Calmar when max_drawdown == 0.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.finance.dropin import QuantPortfolioOptimizer, QuantumOUMeanReversionPlanner
from openqml.finance.quantum_greeks import (
    AmericanBarrierPDESolver,
    MultiAssetBasketPricer,
    QuantumCIRBondPricer,
)
from openqml.finance.quantum_risk import (
    QuantumFactorCVaRAllocator,
    QuantumRegimeKellyAllocator,
    _weighted_var_cvar_tail_weights,
)

# ---------------------------------------------------------------------------
# Defect 1: Geometric basket sum(w) drift & arithmetic basket homogeneity
# ---------------------------------------------------------------------------


def test_d1_geometric_basket_closed_form_non_unit_weight_sum_matches_mc():
    """Verify geometric_basket_closed_form includes sum(w)*r drift for sum(w) != 1."""
    s = np.array([100.0, 90.0, 110.0])
    w = np.array([0.8, 0.7, 0.5])  # sum(w) = 2.0 != 1.0
    v = np.array([0.20, 0.25, 0.18])
    corr = np.array(
        [
            [1.0, 0.4, 0.2],
            [0.4, 1.0, 0.3],
            [0.2, 0.3, 1.0],
        ]
    )
    rate = 0.06
    maturity = 1.5
    g0 = float(np.prod(s**w))
    strike = g0 * 1.02

    for opt in ("call", "put"):
        closed = MultiAssetBasketPricer.geometric_basket_closed_form(
            s, w, v, corr, strike, rate, maturity, option_type=opt
        )
        # Monte Carlo verification with antithetic variates
        rng = np.random.default_rng(1234)
        chol = np.linalg.cholesky(corr)
        z_half = rng.standard_normal((100_000, 3))
        z = np.vstack([z_half, -z_half]) @ chol.T
        drift = (rate - 0.5 * v * v) * maturity
        diff = v * math.sqrt(maturity)
        s_t = s[None, :] * np.exp(drift[None, :] + z * diff[None, :])
        g_t = np.prod(s_t ** w[None, :], axis=1)
        disc = math.exp(-rate * maturity)
        payoff = np.maximum(g_t - strike, 0.0) if opt == "call" else np.maximum(strike - g_t, 0.0)
        mc_price = float(disc * np.mean(payoff))
        assert closed == pytest.approx(mc_price, rel=5e-3)


def test_d1_arithmetic_basket_positive_homogeneity():
    """Verify price(c*w, c*K) == c * price(w, K) for both calls and puts."""
    pricer = MultiAssetBasketPricer()
    s = np.array([100.0, 120.0, 85.0])
    w = np.array([0.3, 0.5, 0.2])
    v = np.array([0.22, 0.18, 0.30])
    corr = np.array(
        [
            [1.0, 0.3, 0.1],
            [0.3, 1.0, 0.25],
            [0.1, 0.25, 1.0],
        ]
    )
    strike = 105.0
    scale = 2.5

    for opt in ("call", "put"):
        res_base = pricer.price_arithmetic_basket(
            s,
            w,
            v,
            corr,
            strike=strike,
            rate=0.05,
            maturity=1.0,
            option_type=opt,
            n_paths=2048,
            seed=11,
        )
        res_scaled = pricer.price_arithmetic_basket(
            s,
            scale * w,
            v,
            corr,
            strike=scale * strike,
            rate=0.05,
            maturity=1.0,
            option_type=opt,
            n_paths=2048,
            seed=11,
        )
        assert res_scaled.price == pytest.approx(scale * res_base.price, rel=1e-12, abs=1e-12)
        assert res_scaled.geometric_control_price == pytest.approx(
            scale * res_base.geometric_control_price, rel=1e-12, abs=1e-12
        )
        assert np.allclose(res_scaled.deltas, scale * res_base.deltas, rtol=1e-12, atol=1e-12)
        assert res_scaled.variance_reduction_factor == pytest.approx(
            res_base.variance_reduction_factor, rel=1e-10
        )


# ---------------------------------------------------------------------------
# Defect 2: Reiner-Rubinstein Down-and-Out Call for H > K
# ---------------------------------------------------------------------------


def test_d2_reiner_rubinstein_down_out_call_barrier_above_strike():
    """Verify Reiner-Rubinstein down-and-out call matches PDE when H > K."""
    spot, strike, barrier = 120.0, 80.0, 110.0
    r, q, sigma, T = 0.05, 0.0, 0.25, 1.0

    rr = AmericanBarrierPDESolver.reiner_rubinstein_down_out_call(
        spot, strike, barrier, r, q, sigma, T
    )
    pde = AmericanBarrierPDESolver(n_space=300, n_time=300).price_down_and_out_call(
        spot, strike, barrier, r, sigma, T, dividend=q
    )
    assert rr == pytest.approx(20.796, abs=0.01)
    assert rr == pytest.approx(pde.price, rel=2e-3)


def test_d2_reiner_rubinstein_continuity_at_barrier_equals_strike_and_dividend():
    """Verify continuity across H == K and accuracy with non-zero dividend yield."""
    spot, strike, r, q, sigma, T = 115.0, 100.0, 0.04, 0.02, 0.22, 1.0
    eps = 1e-6
    val_below = AmericanBarrierPDESolver.reiner_rubinstein_down_out_call(
        spot, strike, strike - eps, r, q, sigma, T
    )
    val_at = AmericanBarrierPDESolver.reiner_rubinstein_down_out_call(
        spot, strike, strike, r, q, sigma, T
    )
    val_above = AmericanBarrierPDESolver.reiner_rubinstein_down_out_call(
        spot, strike, strike + eps, r, q, sigma, T
    )
    assert val_below == pytest.approx(val_at, rel=1e-5)
    assert val_above == pytest.approx(val_at, rel=1e-5)

    # Non-zero dividend yield with H > K vs PDE
    rr_q = AmericanBarrierPDESolver.reiner_rubinstein_down_out_call(
        125.0, 85.0, 105.0, r, q, sigma, T
    )
    pde_q = AmericanBarrierPDESolver(n_space=250, n_time=250).price_down_and_out_call(
        125.0, 85.0, 105.0, r, sigma, T, dividend=q
    )
    assert rr_q == pytest.approx(pde_q.price, rel=3e-3)


# ---------------------------------------------------------------------------
# Defect 3: OU MLE parameter blow-up on persistent / random-walk spreads
# ---------------------------------------------------------------------------


def test_d3_ou_mle_no_blowup_on_random_walk_and_explosive_series():
    """Verify _fit_ou_mle produces bounded, finite parameters on random-walk and explosive paths."""
    rng = np.random.default_rng(7)
    dt = 1.0 / 252.0

    # Pure random walk
    rw = np.cumsum(rng.normal(0.0, 0.01, size=250)) + 5.0
    theta_rw, mu_rw, sigma_rw, adf_rw = QuantumOUMeanReversionPlanner._fit_ou_mle(rw, dt)
    assert all(math.isfinite(x) for x in (theta_rw, mu_rw, sigma_rw, adf_rw))
    assert abs(mu_rw) < 100.0
    assert 0.0 < theta_rw < 1e4
    assert 0.0 < sigma_rw < 10.0

    # Mildly explosive AR(1) (phi = 1.01 > 1.0)
    explosive = np.empty(120, dtype=np.float64)
    explosive[0] = 1.0
    for i in range(1, 120):
        explosive[i] = 1.01 * explosive[i - 1] + rng.normal(0.0, 0.005)
    theta_ex, mu_ex, sigma_ex, adf_ex = QuantumOUMeanReversionPlanner._fit_ou_mle(explosive, dt)
    assert all(math.isfinite(x) for x in (theta_ex, mu_ex, sigma_ex, adf_ex))
    # Falls back to sample mean_x when phi >= 1 - 1e-4 instead of blowing up to 1e12
    assert mu_ex == pytest.approx(float(np.mean(explosive[:-1])), rel=1e-12)
    assert abs(mu_ex) < 1e3


def test_d3_ou_mle_stationary_accuracy_preserved():
    """Verify _fit_ou_mle still accurately recovers stationary OU parameters."""
    rng = np.random.default_rng(42)
    dt = 1.0 / 252.0
    theta_true, mu_true, sigma_true = 15.0, 2.5, 0.4
    phi_true = math.exp(-theta_true * dt)
    std_eps = sigma_true * math.sqrt((1.0 - phi_true * phi_true) / (2.0 * theta_true))
    x = np.empty(4000, dtype=np.float64)
    x[0] = mu_true
    for t in range(1, x.size):
        x[t] = mu_true + phi_true * (x[t - 1] - mu_true) + rng.normal(0.0, std_eps)

    theta_hat, mu_hat, sigma_hat, adf_t = QuantumOUMeanReversionPlanner._fit_ou_mle(x, dt)
    assert mu_hat == pytest.approx(mu_true, abs=0.05)
    assert theta_hat == pytest.approx(theta_true, rel=0.25)
    assert sigma_hat == pytest.approx(sigma_true, rel=0.05)
    assert adf_t < -3.0


# ---------------------------------------------------------------------------
# Defect 4: Tied-at-VaR CVaR & infeasible max_weight ValidationError
# ---------------------------------------------------------------------------


def test_d4_factor_cvar_infeasible_max_weight_raises():
    """Verify allocate raises ValidationError when N * max_weight < 1."""
    R = np.random.default_rng(0).normal(0.001, 0.01, size=(50, 3))
    alloc = QuantumFactorCVaRAllocator(
        alpha=0.95, max_weight=0.25, seed=42, return_weight=0.5, num_qubits=5, epsilon=0.02
    )
    with pytest.raises(ValidationError, match="Infeasible max_weight"):
        alloc.allocate(R, max_iter=20)


def test_d4_factor_cvar_exact_on_tied_at_var_distribution():
    """Verify exact Rockafellar-Uryasev CVaR and Euler attribution on tied-at-VaR losses."""
    # 99 periods with 0 loss, 1 period with 1.0 loss on all assets -> 95% VaR = 0.0, CVaR = 0.20
    R = np.zeros((100, 3), dtype=np.float64)
    R[0, :] = -1.0

    alloc = QuantumFactorCVaRAllocator(
        alpha=0.95, max_weight=0.6, seed=42, return_weight=0.5, num_qubits=5, epsilon=0.02
    )
    res = alloc.allocate(R, max_iter=60)
    assert res.empirical_var == pytest.approx(0.0, abs=1e-12)
    assert res.empirical_cvar == pytest.approx(0.20, rel=1e-12, abs=1e-12)
    assert res.euler_allocation_error < 1e-12
    assert float(np.sum(res.component_cvar)) == pytest.approx(res.empirical_cvar, abs=1e-12)
    assert np.all(res.weights <= 0.6 + 1e-9)


def test_d4_factor_cvar_asymmetric_tied_assets_euler_identity():
    """Verify Euler marginal CVaR tie-splitting when assets have distinct tail losses."""
    # 100 periods: 98 periods 0 loss; 2 periods with distinct asset losses
    R = np.zeros((100, 2), dtype=np.float64)
    R[0, :] = [-0.5, -1.5]
    R[1, :] = [-0.2, -0.8]

    alloc = QuantumFactorCVaRAllocator(
        alpha=0.95, max_weight=0.8, seed=42, return_weight=0.5, num_qubits=5, epsilon=0.02
    )
    res = alloc.allocate(R, max_iter=100)
    port_losses = -(R @ res.weights)
    expected_cvar = res.empirical_var + float(
        np.mean(np.maximum(port_losses - res.empirical_var, 0.0))
    ) / (1.0 - 0.95)
    assert res.empirical_cvar == pytest.approx(expected_cvar, rel=1e-12, abs=1e-12)
    assert res.euler_allocation_error < 1e-12


# ---------------------------------------------------------------------------
# Defect 5: Regime-switching Kelly allocator weighted VaR/CVaR & subgradient
# ---------------------------------------------------------------------------


def test_d5_weighted_var_cvar_helper_respects_weights():
    """Verify _weighted_var_cvar_tail_weights computes exact weighted quantile and CVaR."""
    losses = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0])
    # Put 90% weight on the calm zeros and 10% weight on the two tail losses
    w_calm = np.array([0.225, 0.225, 0.225, 0.225, 0.05, 0.05])
    var_c, cvar_c, tw_c = _weighted_var_cvar_tail_weights(losses, w_calm, alpha=0.95)
    assert var_c == pytest.approx(1.0)
    assert cvar_c == pytest.approx(2.0)
    assert float(tw_c @ losses) == pytest.approx(cvar_c, abs=1e-12)

    # Put 90% weight on the crash losses (1.0 and 2.0)
    w_crash = np.array([0.025, 0.025, 0.025, 0.025, 0.45, 0.45])
    var_r, cvar_r, tw_r = _weighted_var_cvar_tail_weights(losses, w_crash, alpha=0.95)
    assert var_r == pytest.approx(2.0)
    assert cvar_r == pytest.approx(2.0)
    assert float(tw_r @ losses) == pytest.approx(cvar_r, abs=1e-12)


def test_d5_regime_kelly_uses_regime_weights_for_var_cvar():
    """Verify QuantumRegimeKellyAllocator reports regime-weighted VaR/CVaR matching sample_w."""
    rng = np.random.default_rng(19)
    # 80 calm periods followed by 20 high-volatility crash periods so pi_next favors crash regime
    calm = rng.normal(loc=[0.002, 0.001], scale=[0.004, 0.003], size=(80, 2))
    crash = rng.normal(loc=[-0.025, -0.002], scale=[0.045, 0.008], size=(20, 2))
    returns = np.vstack([calm, crash])

    alloc = QuantumRegimeKellyAllocator(
        num_regimes=2, kelly_fraction=0.5, cvar_alpha=0.95, cvar_penalty=3.0
    )
    res = alloc.allocate(returns)

    # Recompute sample_w from HMM and verify portfolio_var_95 / portfolio_cvar_95 match weighted
    # values
    pi_next, _, _, _, gamma = alloc._fit_hmm(returns)
    sample_w = np.zeros(returns.shape[0], dtype=np.float64)
    for k in range(alloc.num_regimes):
        gk = gamma[:, k]
        sample_w += pi_next[k] * (gk / max(float(np.sum(gk)), 1e-12))
    sample_w /= float(np.sum(sample_w))

    port_losses = -(returns @ res.weights)
    exp_var, exp_cvar, _ = _weighted_var_cvar_tail_weights(port_losses, sample_w, alloc.cvar_alpha)
    assert res.portfolio_var_95 == pytest.approx(exp_var, rel=1e-12, abs=1e-12)
    assert res.portfolio_cvar_95 == pytest.approx(exp_cvar, rel=1e-12, abs=1e-12)
    assert res.portfolio_cvar_95 >= res.portfolio_var_95 - 1e-12
    # Defensive asset (col 1) should receive majority weight in crash regime
    assert res.weights[1] > res.weights[0]


# ---------------------------------------------------------------------------
# Defect 6: CIR bond option CDF bin integration when Feller condition violated
# ---------------------------------------------------------------------------


def test_d6_cir_bond_option_feller_violated_accuracy():
    """
    Verify QuantumCIRBondPricer discrete_exact_price tracks analytical when Feller is violated.
    """
    pricer = QuantumCIRBondPricer(num_rate_qubits=6, epsilon=0.02, shots_per_round=128, seed=42)
    # Feller ratio = 2 * 0.1 * 0.04 / 0.25^2 = 0.128 < 1.0 (strongly violated)
    for opt in ("call", "put"):
        res = pricer.price_bond_option(
            r0=0.04,
            kappa=0.1,
            theta=0.04,
            sigma=0.25,
            option_maturity=1.0,
            bond_maturity=3.0,
            strike=0.88,
            option_type=opt,
        )
        assert not res.feller_satisfied
        assert res.feller_ratio < 0.2
        assert res.discrete_exact_price == pytest.approx(res.analytical_price, abs=0.003)
        assert math.isfinite(res.price)


# ---------------------------------------------------------------------------
# Defect 7: Log-spot interpolation in American PDE solver on odd n_space
# ---------------------------------------------------------------------------


def test_d7_american_pde_odd_and_even_n_space_agree():
    """Verify odd and even n_space agree closely in AmericanBarrierPDESolver.price_american."""
    for opt in ("put", "call"):
        res_even = AmericanBarrierPDESolver(n_space=80, n_time=100).price_american(
            100.0, 100.0, 0.05, 0.25, 1.0, dividend=0.03, option_type=opt
        )
        res_odd = AmericanBarrierPDESolver(n_space=81, n_time=100).price_american(
            100.0, 100.0, 0.05, 0.25, 1.0, dividend=0.03, option_type=opt
        )
        assert res_odd.price == pytest.approx(res_even.price, rel=5e-3)
        assert res_odd.delta == pytest.approx(res_even.delta, abs=5e-3)
        assert res_odd.gamma == pytest.approx(res_even.gamma, rel=5e-2)
        assert res_odd.theta == pytest.approx(res_even.theta, rel=5e-2)

    # Even on coarse odd grid (n_space=41), error must be far below the old >11% jump
    coarse_even = AmericanBarrierPDESolver(n_space=40, n_time=80).price_american(
        100.0, 100.0, 0.05, 0.25, 1.0, option_type="put"
    )
    coarse_odd = AmericanBarrierPDESolver(n_space=41, n_time=80).price_american(
        100.0, 100.0, 0.05, 0.25, 1.0, option_type="put"
    )
    assert abs(coarse_odd.price - coarse_even.price) / coarse_even.price < 0.01


# ---------------------------------------------------------------------------
# Defect 8: Backtest drawdown from initial NAV 1.0 and signed inf Calmar
# ---------------------------------------------------------------------------


def test_d8_backtest_drawdown_includes_initial_nav_and_calmar_sign():
    """Verify backtest drawdown accounts for initial NAV 1.0 and never returns +inf on losses."""
    opt = QuantPortfolioOptimizer(
        risk_aversion=1.0, seed=42, max_weight=0.35, min_weight=0.0, turnover_penalty=0.01
    )

    # Monotonically losing returns: day-1 drop below 1.0 must produce positive max_drawdown
    neg_rets = np.full((50, 3), -0.01, dtype=np.float64)
    bt_neg = opt.backtest(
        neg_rets,
        lookback=20,
        rebalance_every=10,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
        risk_free_rate=0.0,
        periods_per_year=252,
    )
    expected_dd = 1.0 - float(bt_neg.equity_curve[-1])
    assert bt_neg.max_drawdown == pytest.approx(expected_dd, rel=1e-12)
    assert bt_neg.max_drawdown > 0.2
    assert bt_neg.annualized_return < 0.0
    assert bt_neg.calmar < 0.0
    assert math.isfinite(bt_neg.calmar)

    # Strictly positive returns: 0 drawdown, +inf Calmar
    pos_rets = np.full((50, 3), 0.005, dtype=np.float64)
    bt_pos = opt.backtest(
        pos_rets,
        lookback=20,
        rebalance_every=10,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
        risk_free_rate=0.0,
        periods_per_year=252,
    )
    assert bt_pos.max_drawdown == pytest.approx(0.0, abs=1e-12)
    assert bt_pos.calmar == float("inf")

    # Zero returns: 0 drawdown, 0 Calmar
    zero_rets = np.zeros((50, 3), dtype=np.float64)
    bt_zero = opt.backtest(
        zero_rets,
        lookback=20,
        rebalance_every=10,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
        risk_free_rate=0.0,
        periods_per_year=252,
    )
    assert bt_zero.max_drawdown == pytest.approx(0.0, abs=1e-12)
    assert bt_zero.calmar == 0.0
