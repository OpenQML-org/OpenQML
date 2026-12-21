"""Round-9 Quantitative Finance Deep Core Fixes regression test suite (v0.76.2).

Covers all 7 verified defects:
1. QuantumGreeksEstimator: bounded mixed Pathwise-LR Gamma estimator vs exact Black-Scholes.
2. Public option pricers: strict option_type validation (no silent Put/Floorlet fallback).
3. HierarchicalRiskParityAllocator: singular-cov ERC audit guard & zero-cov HRP bisection guard.
4. YieldCurveTermStructureEngine.bond_risk_and_key_rate_dv01: key_tenors validation.
5. QuantumBlackLittermanAllocator: __init__/allocate parameter & SPD validation + linalg.solve.
6. _weighted_var_cvar_tail_weights: scale-relative tie tolerance on small-scale losses.
7. QuantumPortfolioCVaRDecomposer.decompose: symmetry and PSD covariance validation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.finance.dropin import NSSParams, YieldCurveTermStructureEngine
from openqml.finance.quantum_greeks import (
    MultiAssetBasketPricer,
    QuantumGreeksEstimator,
    QuantumHestonPricer,
    QuantumOptionSpec,
    QuantumSABRPricer,
    QuantumVasicekBondPricer,
)
from openqml.finance.quantum_portfolio import (
    HierarchicalRiskParityAllocator,
    QuantumBlackLittermanAllocator,
)
from openqml.finance.quantum_risk import (
    QuantumPortfolioCVaRDecomposer,
    _weighted_var_cvar_tail_weights,
)


def _bs_gamma(s0: float, k: float, t: float, r: float, vol: float, q: float = 0.0) -> float:
    d1 = (math.log(s0 / k) + (r - q + 0.5 * vol * vol) * t) / (vol * math.sqrt(t))
    phi = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return math.exp(-q * t) * phi / (s0 * vol * math.sqrt(t))


# ---------------------------------------------------------------------------
# Fix 1: QuantumGreeksEstimator Gamma accuracy (mixed Pathwise-LR)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("s0", "k", "t", "r", "vol", "q", "option_type"),
    [
        (100.0, 100.0, 1.0, 0.05, 0.20, 0.00, "european_call"),
        (100.0, 100.0, 1.0, 0.05, 0.20, 0.00, "european_put"),
        (100.0, 100.0, 1.0, 0.05, 0.20, 0.03, "european_call"),
        (100.0, 100.0, 1.0, 0.05, 0.20, 0.03, "european_put"),
        (100.0, 100.0, 1.0, 0.05, 0.50, 0.00, "european_call"),
        (100.0, 100.0, 1.0, 0.05, 0.50, 0.00, "european_put"),
        (100.0, 100.0, 3.0, 0.05, 0.35, 0.02, "european_call"),
        (100.0, 100.0, 3.0, 0.05, 0.35, 0.02, "european_put"),
        (100.0, 115.0, 1.0, 0.05, 0.25, 0.00, "european_call"),
        (100.0, 115.0, 1.0, 0.05, 0.25, 0.00, "european_put"),
    ],
)
def test_fix1_quantum_greeks_gamma_matches_black_scholes(
    s0: float,
    k: float,
    t: float,
    r: float,
    vol: float,
    q: float,
    option_type: str,
) -> None:
    est = QuantumGreeksEstimator(
        num_qubits=6, epsilon=0.008, seed=42, z_max=4.0, confidence_alpha=0.05, shots_per_round=64
    )
    spec = QuantumOptionSpec(
        spot=s0,
        strike=k,
        maturity=t,
        rate=r,
        sigma=vol,
        dividend_yield=q,
        option_type=option_type,  # type: ignore[arg-type]
    )
    res = est.estimate(spec)
    exact_gamma = _bs_gamma(s0, k, t, r, vol, q)
    rel_err = abs(res.gamma - exact_gamma) / exact_gamma
    assert res.gamma > 0.0
    assert rel_err < 0.05, (
        f"Gamma rel_err={rel_err:.4f} (got {res.gamma:.6f}, bs={exact_gamma:.6f})"
    )
    assert res.oracle_queries > 0


def test_fix1_quantum_greeks_put_call_gamma_parity_and_digital() -> None:
    est = QuantumGreeksEstimator(
        num_qubits=6, epsilon=0.008, seed=7, z_max=4.0, confidence_alpha=0.05, shots_per_round=64
    )
    call_spec = QuantumOptionSpec(
        spot=100.0,
        strike=100.0,
        maturity=1.5,
        rate=0.04,
        sigma=0.40,
        dividend_yield=0.02,
        option_type="european_call",
    )
    put_spec = QuantumOptionSpec(
        spot=100.0,
        strike=100.0,
        maturity=1.5,
        rate=0.04,
        sigma=0.40,
        dividend_yield=0.02,
        option_type="european_put",
    )
    dig_spec = QuantumOptionSpec(
        spot=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.20,
        option_type="digital_call",
    )
    c_res = est.estimate(call_spec)
    p_res = est.estimate(put_spec)
    bs_g = _bs_gamma(100.0, 100.0, 1.5, 0.04, 0.40, 0.02)
    assert abs(c_res.gamma - p_res.gamma) / bs_g < 0.05

    d_res = est.estimate(dig_spec)
    assert math.isfinite(d_res.gamma)


# ---------------------------------------------------------------------------
# Fix 2: Strict option_type validation across five public pricers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_type", ["call", "put", "invalid", "", None])
def test_fix2_heston_analytical_rejects_invalid_option_type(bad_type: object) -> None:
    with pytest.raises(ValidationError):
        QuantumHestonPricer.heston_analytical(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            rate=0.05,
            v0=0.04,
            kappa=2.0,
            theta=0.04,
            xi=0.3,
            rho=-0.5,
            option_type=bad_type,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_type", ["call", "put", "cap", "", None])
@pytest.mark.parametrize("sigma", [0.25, 0.0])
def test_fix2_sabr_black76_rejects_invalid_option_type(bad_type: object, sigma: float) -> None:
    with pytest.raises(ValidationError):
        QuantumSABRPricer.black76_price(
            forward=0.04,
            strike=0.04,
            maturity=1.0,
            rate=0.03,
            sigma=sigma,
            option_type=bad_type,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_type", ["european_call", "european_put", "invalid", "", None])
@pytest.mark.parametrize("sigma", [0.02, 0.0])
def test_fix2_vasicek_jamshidian_rejects_invalid_option_type(
    bad_type: object, sigma: float
) -> None:
    with pytest.raises(ValidationError):
        QuantumVasicekBondPricer.jamshidian_analytical(
            r0=0.04,
            kappa=0.3,
            theta=0.05,
            sigma=sigma,
            option_maturity=1.0,
            bond_maturity=5.0,
            strike=0.80,
            option_type=bad_type,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_type", ["european_call", "caplet", "invalid", "", None])
def test_fix2_basket_pricers_reject_invalid_option_type(bad_type: object) -> None:
    spots = np.array([100.0, 100.0])
    weights = np.array([0.5, 0.5])
    vols = np.array([0.2, 0.25])
    corr = np.array([[1.0, 0.3], [0.3, 1.0]])

    with pytest.raises(ValidationError):
        MultiAssetBasketPricer.geometric_basket_closed_form(
            spots,
            weights,
            vols,
            corr,
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            option_type=bad_type,  # type: ignore[arg-type]
        )

    pricer = MultiAssetBasketPricer()
    with pytest.raises(ValidationError):
        pricer.price_arithmetic_basket(
            spots,
            weights,
            vols,
            corr,
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            option_type=bad_type,  # type: ignore[arg-type]
            n_paths=256,
        )


# ---------------------------------------------------------------------------
# Fix 3: HierarchicalRiskParityAllocator singular ERC & zero-cov HRP
# ---------------------------------------------------------------------------


def test_fix3_erc_singular_covariance_no_catastrophic_cancellation() -> None:
    alloc = HierarchicalRiskParityAllocator()

    # 2x2 perfectly anti-correlated (rank 1, w^T C w == 0 at equal weights)
    cov_2 = np.array([[0.04, -0.04], [-0.04, 0.04]])
    res_2 = alloc.allocate_erc(cov_2)
    np.testing.assert_allclose(res_2["weights"], [0.5, 0.5], atol=1e-6)
    assert np.all(np.isfinite(res_2["risk_contribution_fractions"]))
    assert np.all(res_2["risk_contribution_fractions"] >= 0.0)
    assert np.all(res_2["risk_contribution_fractions"] <= 1.0)
    assert math.isclose(float(np.sum(res_2["risk_contribution_fractions"])), 1.0, abs_tol=1e-12)
    assert math.isfinite(res_2["diversification_ratio"])
    assert res_2["portfolio_vol"] == 0.0

    # 3x3 rank-1 covariance with zero-variance hedge
    v = np.array([0.2, -0.2, 0.0])
    cov_3 = np.outer(v, v)
    res_3 = alloc.allocate_erc(cov_3)
    assert np.all(np.isfinite(res_3["risk_contribution_fractions"]))
    assert np.all(res_3["risk_contribution_fractions"] >= 0.0)
    assert np.all(res_3["risk_contribution_fractions"] <= 1.0)
    assert math.isclose(float(np.sum(res_3["risk_contribution_fractions"])), 1.0, abs_tol=1e-12)


def test_fix3_hrp_zero_covariance_splits_uniformly() -> None:
    alloc = HierarchicalRiskParityAllocator()
    res = alloc.allocate_hrp(np.zeros((4, 4), dtype=np.float64))
    np.testing.assert_allclose(res["weights"], np.full(4, 0.25), atol=1e-12)
    assert res["portfolio_vol"] == 0.0
    np.testing.assert_allclose(res["risk_contribution_fractions"], np.full(4, 0.25), atol=1e-12)
    assert math.isfinite(res["diversification_ratio"])


# ---------------------------------------------------------------------------
# Fix 4: YieldCurveTermStructureEngine.bond_risk_and_key_rate_dv01 key_tenors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_tenors",
    [
        (),
        (5.0, 1.0, 10.0, 2.0),  # unsorted
        (1.0, 5.0, 5.0, 10.0),  # duplicate
        (0.0, 2.0, 5.0),  # zero
        (-1.0, 2.0, 5.0),  # negative
        (1.0, float("nan"), 5.0),  # NaN
        (1.0, float("inf")),  # Inf
    ],
)
def test_fix4_bond_key_rate_dv01_rejects_invalid_key_tenors(bad_tenors: tuple[float, ...]) -> None:
    engine = YieldCurveTermStructureEngine()
    params = NSSParams(beta0=0.045, beta1=-0.015, beta2=0.01, beta3=0.005, tau1=1.5, tau2=5.0)
    with pytest.raises(ValidationError):
        engine.bond_risk_and_key_rate_dv01(
            params,
            maturity=10.0,
            coupon_rate=0.04,
            key_tenors=bad_tenors,
            freq=2,
            face=100.0,
            bump_bp=1.0,
        )


def test_fix4_bond_key_rate_dv01_valid_single_and_multi_tenors() -> None:
    engine = YieldCurveTermStructureEngine()
    params = NSSParams(beta0=0.045, beta1=-0.015, beta2=0.01, beta3=0.005, tau1=1.5, tau2=5.0)

    res_single = engine.bond_risk_and_key_rate_dv01(
        params, maturity=10.0, coupon_rate=0.04, key_tenors=(5.0,), freq=2, face=100.0, bump_bp=1.0
    )
    assert np.all(np.isfinite(res_single["key_rate_dv01"]))
    assert res_single["dv01_reconciliation_err"] < 1e-10

    res_multi = engine.bond_risk_and_key_rate_dv01(
        params,
        maturity=10.0,
        coupon_rate=0.04,
        key_tenors=(1.0, 2.0, 5.0, 10.0, 30.0),
        freq=2,
        face=100.0,
        bump_bp=1.0,
    )
    assert np.all(np.isfinite(res_multi["key_rate_dv01"]))
    assert res_multi["dv01_reconciliation_err"] < 1e-6


# ---------------------------------------------------------------------------
# Fix 5: QuantumBlackLittermanAllocator validation & linear solve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tau": 0.0},
        {"tau": -0.05},
        {"tau": float("nan")},
        {"tau": float("inf")},
        {"risk_aversion": 0.0},
        {"risk_aversion": -1.0},
        {"risk_aversion": float("nan")},
        {"cardinality": 0},
        {"cardinality": -2},
        {"cardinality": True},
        {"cardinality": 2.5},
        {"max_weight": 0.0},
        {"max_weight": -0.2},
        {"max_weight": 1.1},
        {"max_weight": float("nan")},
    ],
)
def test_fix5_black_litterman_init_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        QuantumBlackLittermanAllocator(
            **(dict(risk_aversion=2.5, tau=0.05, cardinality=3, max_weight=0.6) | kwargs)
        )  # type: ignore[arg-type]


def test_fix5_black_litterman_allocate_validation_and_accuracy() -> None:
    bl = QuantumBlackLittermanAllocator(
        risk_aversion=2.5, tau=0.05, cardinality=2, max_weight=0.7, seed=42
    )
    cov = np.array([[0.04, 0.01, 0.005], [0.01, 0.09, 0.01], [0.005, 0.01, 0.06]])
    w_mkt = np.array([0.4, 0.35, 0.25])
    P = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
    Q = np.array([0.02, 0.01])

    # Zero-sum & non-finite market_weights
    with pytest.raises(ValidationError):
        bl.allocate(cov, np.array([0.0, 0.0, 0.0]))
    with pytest.raises(ValidationError):
        bl.allocate(cov, np.array([0.5, -0.5, 0.0]))
    with pytest.raises(ValidationError):
        bl.allocate(cov, np.array([0.5, float("nan"), 0.5]))

    # Invalid view_uncertainty (1D non-positive, 2D singular, 2D indefinite, 2D asymmetric)
    with pytest.raises(ValidationError):
        bl.allocate(
            cov, w_mkt, pick_matrix=P, view_returns=Q, view_uncertainty=np.array([0.0, 0.01])
        )
    with pytest.raises(ValidationError):
        bl.allocate(
            cov, w_mkt, pick_matrix=P, view_returns=Q, view_uncertainty=np.array([-0.01, 0.01])
        )
    with pytest.raises(ValidationError):
        bl.allocate(
            cov,
            w_mkt,
            pick_matrix=P,
            view_returns=Q,
            view_uncertainty=np.array([[0.01, 0.01], [0.01, 0.01]]),
        )
    with pytest.raises(ValidationError):
        bl.allocate(
            cov,
            w_mkt,
            pick_matrix=P,
            view_returns=Q,
            view_uncertainty=np.array([[0.01, 0.05], [0.05, 0.01]]),
        )
    with pytest.raises(ValidationError):
        bl.allocate(
            cov,
            w_mkt,
            pick_matrix=P,
            view_returns=Q,
            view_uncertainty=np.array([[0.01, 0.02], [0.0, 0.01]]),
        )

    # Valid SPD 2D view_uncertainty
    omega_spd = np.array([[0.002, 0.0004], [0.0004, 0.003]])
    res = bl.allocate(cov, w_mkt, pick_matrix=P, view_returns=Q, view_uncertainty=omega_spd)
    assert np.all(np.isfinite(res.posterior_returns))
    assert np.all(np.isfinite(res.posterior_covariance))
    assert res.views_tilt_l2 > 0.0


# ---------------------------------------------------------------------------
# Fix 6: _weighted_var_cvar_tail_weights scale-relative tie tolerance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "losses",
    [
        1e-14 * np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        1e-15 * np.array([1.0, 2.0, 2.0, 2.0, 5.0]),
        np.zeros(5, dtype=np.float64),
        np.full(5, 1e-14, dtype=np.float64),
    ],
)
def test_fix6_weighted_cvar_tail_weights_small_scale_exact(losses: np.ndarray) -> None:
    w = np.full(len(losses), 1.0 / len(losses), dtype=np.float64)
    var_a, cvar_a, tw = _weighted_var_cvar_tail_weights(losses, w, alpha=0.80)
    assert math.isclose(float(np.sum(tw)), 1.0, abs_tol=1e-12)
    assert np.all(tw >= 0.0)
    reconstructed = float(tw @ losses)
    assert math.isclose(reconstructed, cvar_a, rel_tol=1e-12, abs_tol=1e-30), (
        f"reconstructed={reconstructed:.6e} != cvar_a={cvar_a:.6e}"
    )
    assert cvar_a >= var_a - 1e-30


# ---------------------------------------------------------------------------
# Fix 7: QuantumPortfolioCVaRDecomposer.decompose symmetry & PSD validation
# ---------------------------------------------------------------------------


def test_fix7_portfolio_cvar_decomposer_rejects_asymmetric_and_indefinite_cov() -> None:
    decomp = QuantumPortfolioCVaRDecomposer(
        num_qubits=5, epsilon=0.01, seed=42, alpha=0.95, confidence_alpha=0.05, shots_per_round=128
    )
    w = np.array([0.8, 0.2])
    mu = np.array([0.08, 0.05])

    # Asymmetric covariance
    cov_asym = np.array([[0.04, 0.02], [0.0, 0.04]])
    with pytest.raises(ValidationError):
        decomp.decompose(w, mu, cov_asym)

    # Indefinite covariance where w^T Sigma w > 0 still holds!
    cov_indef = np.array([[0.04, 0.0], [0.0, -0.01]])
    assert float(w @ cov_indef @ w) > 0.0
    with pytest.raises(ValidationError):
        decomp.decompose(w, mu, cov_indef)

    # Valid PD covariance succeeds
    cov_pd = np.array([[0.04, 0.01], [0.01, 0.09]])
    res = decomp.decompose(w, mu, cov_pd)
    assert res.euler_allocation_error < 1e-10


def test_almgren_chriss_high_risk_aversion_no_sinh_overflow() -> None:
    from openqml.finance.quantum_portfolio import QuantumOptimalExecutionPlanner

    planner = QuantumOptimalExecutionPlanner(
        total_shares=100_000.0,
        horizon=10.0,
        num_slices=200,
        volatility=0.5,
        risk_aversion=1.0,
        temporary_impact=1e-6,
        permanent_impact=1e-7,
        bid_ask_spread=0.01,
        lot_size=100.0,
        max_slice_fraction=0.5,
    )
    res = planner.solve()
    assert np.all(np.isfinite(res.continuous_inventory))
    assert np.all(np.isfinite(res.continuous_schedule))
    assert res.continuous_inventory[0] == pytest.approx(100_000.0)
    assert res.continuous_inventory[-1] == pytest.approx(0.0)
    assert np.all(np.diff(res.continuous_inventory) <= 1e-9)
    assert float(np.sum(res.continuous_schedule)) == pytest.approx(100_000.0, rel=1e-9)


def test_kirk_spread_negative_strikes_and_validation() -> None:
    import math

    from openqml.finance.quantum_greeks import MultiAssetBasketPricer

    pricer = MultiAssetBasketPricer()
    f1 = 100.0 * math.exp(0.05)
    f2 = 95.0 * math.exp(0.05)
    disc = math.exp(-0.05)

    p_boundary = pricer.kirk_spread(100.0, 95.0, -f2, 0.2, 0.25, 0.5, 0.05, 1.0)
    p_deep_itm = pricer.kirk_spread(100.0, 95.0, -100.0, 0.2, 0.25, 0.5, 0.05, 1.0)
    assert math.isfinite(p_boundary) and p_boundary > disc * (f1 - f2 - (-f2))
    assert math.isfinite(p_deep_itm) and p_deep_itm > disc * (f1 - f2 - (-100.0))

    for kwargs in (
        dict(s1=0.0, s2=95.0, strike=0.0, sigma1=0.2, sigma2=0.2, rho=0.5, rate=0.05, maturity=1.0),
        dict(
            s1=100.0, s2=95.0, strike=0.0, sigma1=-0.2, sigma2=0.2, rho=0.5, rate=0.05, maturity=1.0
        ),
        dict(
            s1=100.0, s2=95.0, strike=0.0, sigma1=0.2, sigma2=0.2, rho=1.5, rate=0.05, maturity=1.0
        ),
        dict(
            s1=100.0, s2=95.0, strike=0.0, sigma1=0.2, sigma2=0.2, rho=0.5, rate=0.05, maturity=0.0
        ),
        dict(
            s1=None, s2=95.0, strike=0.0, sigma1=0.2, sigma2=0.2, rho=0.5, rate=0.05, maturity=1.0
        ),
        dict(
            s1=100.0,
            s2=95.0,
            strike="abc",
            sigma1=0.2,
            sigma2=0.2,
            rho=0.5,
            rate=0.05,
            maturity=1.0,
        ),
        dict(
            s1=100.0,
            s2=95.0,
            strike=0.0,
            sigma1="0.2",
            sigma2=0.2,
            rho=0.5,
            rate=0.05,
            maturity=1.0,
        ),
        dict(
            s1=100.0,
            s2=95.0,
            strike=0.0,
            sigma1=0.2,
            sigma2=0.2,
            rho=0.5,
            rate=1000.0,
            maturity=1.0,
        ),
    ):
        with pytest.raises(ValidationError):
            pricer.kirk_spread(**kwargs)  # type: ignore[arg-type]

    # Forward underflow to 0 with strike=0 must not recurse infinitely
    assert (
        pricer.kirk_spread(100.0, 95.0, 0.0, 0.2, 0.2, 0.5, 0.05, 1.0, q1=1000.0, q2=1000.0) == 0.0
    )


def test_black_litterman_rejects_partial_views_and_negative_market_weights() -> None:
    bl = QuantumBlackLittermanAllocator(
        risk_aversion=2.5, tau=0.05, cardinality=2, seed=42, max_weight=0.6
    )
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])

    with pytest.raises(ValidationError):
        bl.allocate(
            cov, np.array([0.6, 0.4]), pick_matrix=np.array([[1.0, -1.0]]), view_returns=None
        )
    with pytest.raises(ValidationError):
        bl.allocate(cov, np.array([0.6, 0.4]), pick_matrix=None, view_returns=np.array([0.02]))
    with pytest.raises(ValidationError):
        bl.allocate(cov, np.array([-0.6, -0.4]))
    with pytest.raises(ValidationError):
        bl.allocate(cov, np.array([1.2, -0.2]))


def test_nss_params_and_bond_risk_input_validation() -> None:
    with pytest.raises(ValidationError):
        NSSParams(0.04, -0.01, 0.01, 0.01, -1.0, 2.0)
    with pytest.raises(ValidationError):
        NSSParams(0.04, -0.01, 0.01, 0.01, 1.0, 0.0)
    with pytest.raises(ValidationError):
        NSSParams(float("nan"), -0.01, 0.01, 0.01, 1.0, 2.0)
    with pytest.raises(ValidationError):
        NSSParams(None, 0.0, 0.0, 0.0, 1.0, 2.0)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        NSSParams("abc", 0.0, 0.0, 0.0, 1.0, 2.0)  # type: ignore[arg-type]

    eng = YieldCurveTermStructureEngine()
    p_ok = NSSParams(0.04, -0.01, 0.01, 0.01, 1.0, 3.0)
    with pytest.raises(ValidationError):
        eng.bond_risk_and_key_rate_dv01(
            p_ok,
            coupon_rate=0.05,
            maturity=5.0,
            face=0.0,
            freq=2,
            key_tenors=(1.0, 2.0, 5.0, 10.0, 30.0),
            bump_bp=1.0,
        )
    with pytest.raises(ValidationError):
        eng.bond_risk_and_key_rate_dv01(
            p_ok,
            coupon_rate=0.05,
            maturity=5.0,
            face=100.0,
            bump_bp=0.0,
            freq=2,
            key_tenors=(1.0, 2.0, 5.0, 10.0, 30.0),
        )
    with pytest.raises(ValidationError):
        eng.bond_risk_and_key_rate_dv01(
            p_ok,
            coupon_rate=-0.01,
            maturity=5.0,
            face=100.0,
            freq=2,
            key_tenors=(1.0, 2.0, 5.0, 10.0, 30.0),
            bump_bp=1.0,
        )
    with pytest.raises(ValidationError):
        eng.bond_risk_and_key_rate_dv01(
            p_ok,
            coupon_rate="0.05",
            maturity="5.0",
            freq=2,
            face=100.0,
            key_tenors=(1.0, 2.0, 5.0, 10.0, 30.0),
            bump_bp=1.0,
        )  # type: ignore[arg-type]


def test_portfolio_cvar_decomposer_init_validation_and_extreme_tail_grid() -> None:
    for kwargs in (
        {"num_qubits": -1},
        {"num_qubits": True},
        {"alpha": 1.0},
        {"epsilon": 0.0},
        {"confidence_alpha": 0.0},
        {"shots_per_round": 0},
        {"epsilon": None},
        {"alpha": "abc"},
    ):
        with pytest.raises(ValidationError):
            QuantumPortfolioCVaRDecomposer(
                **(
                    dict(
                        num_qubits=6,
                        epsilon=0.008,
                        alpha=0.95,
                        confidence_alpha=0.05,
                        shots_per_round=128,
                    )
                    | kwargs
                )
            )  # type: ignore[arg-type]

    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    res = QuantumPortfolioCVaRDecomposer(
        num_qubits=6,
        alpha=0.999999,
        epsilon=0.01,
        seed=42,
        confidence_alpha=0.05,
        shots_per_round=128,
    ).decompose(np.array([0.5, 0.5]), np.array([0.05, 0.08]), cov)
    assert res.cvar > res.var
