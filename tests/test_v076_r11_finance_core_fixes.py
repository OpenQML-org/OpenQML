"""Round-11 regression tests for Quantitative Finance Core fixes (OpenQML v0.76.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.finance.copula import QuantumCopulaConfig, QuantumCopulaPlan
from openqml.finance.credit_risk import (
    HestonCOSParams,
    HestonCOSPricer,
    Obligor,
    QuantumCreditRiskEstimator,
)
from openqml.finance.df_dro import (
    DecisionFocusedWDROPlan,
    deadzone_projection_vjp,
    solve_deadzone_projection,
)
from openqml.finance.pricing import SABRParams, SABRSmileCalibrator, SVILocalVolatilityEngine
from openqml.finance.rough_vol_iqae import black_scholes_implied_vol, black_scholes_price


# ---------------------------------------------------------------------------
# Defect 1: rough_vol_iqae.py (black_scholes_price & black_scholes_implied_vol)
# ---------------------------------------------------------------------------
def test_bs_price_deep_itm_no_cancellation_and_parity() -> None:
    # Deep ITM call where OTM put time value is ~5.17e-11
    s, k, t, r, sig = 100.0, 70.0, 0.05, 0.03, 0.25
    call_p = black_scholes_price(s, k, t, r, sig, "european_call")
    put_p = black_scholes_price(s, k, t, r, sig, "european_put")
    intr = s - k * math.exp(-r * t)
    assert put_p > 0.0
    assert call_p > intr
    # Call time value matches exact OTM put without catastrophic cancellation
    assert abs((call_p - intr) - put_p) / put_p < 1e-4

    # Ultra-deep ITM call where OTM put time value is ~2.36e-36: must never fall below intrinsic
    call_ultra = black_scholes_price(100.0, 50.0, 0.05, 0.05, 0.25, "european_call")
    put_ultra = black_scholes_price(100.0, 50.0, 0.05, 0.05, 0.25, "european_put")
    intr_ultra = 100.0 - 50.0 * math.exp(-0.05 * 0.05)
    assert put_ultra > 0.0
    assert call_ultra >= intr_ultra

    # Deep ITM put with non-zero dividend yield
    s2, k2, t2, r2, q2, sig2 = 100.0, 140.0, 0.05, 0.03, 0.02, 0.25
    put_itm = black_scholes_price(s2, k2, t2, r2, sig2, "european_put", dividend_yield=q2)
    call_otm = black_scholes_price(s2, k2, t2, r2, sig2, "european_call", dividend_yield=q2)
    intr_put = k2 * math.exp(-r2 * t2) - s2 * math.exp(-q2 * t2)
    assert call_otm > 0.0
    assert put_itm > intr_put
    assert abs((put_itm - intr_put) - call_otm) / call_otm < 1e-4


def test_bs_implied_vol_itm_call_and_put_recovery() -> None:
    # Previously stopped early at 0.156250 instead of recovering 0.25
    s, k, t, r, sig_true = 100.0, 70.0, 0.05, 0.03, 0.25
    call_p = black_scholes_price(s, k, t, r, sig_true, "european_call")
    iv_call = black_scholes_implied_vol(call_p, s, k, t, r, "european_call")
    assert abs(iv_call - sig_true) < 1e-5

    # Symmetric ITM put recovery
    k_put = 140.0
    put_p = black_scholes_price(s, k_put, t, r, sig_true, "european_put", dividend_yield=0.01)
    iv_put = black_scholes_implied_vol(put_p, s, k_put, t, r, "european_put", dividend_yield=0.01)
    assert abs(iv_put - sig_true) < 1e-5


# ---------------------------------------------------------------------------
# Defect 2: df_dro.py (solve_deadzone_projection shift invariance)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("offset", [1e12, -1e12])
def test_deadzone_projection_shift_invariance_masks_and_vjp(offset: float) -> None:
    z = np.array([0.10, 0.20, 0.70, 0.35], dtype=np.float64)
    w_prev = np.array([0.30, 0.30, 0.20, 0.20], dtype=np.float64)
    g = np.array([1.2, -0.5, 0.8, 0.3], dtype=np.float64)

    res_base = solve_deadzone_projection(z, w_prev, budget=1.0, lower=0.0, upper=1.0, tc_costs=0.05)
    res_shifted = solve_deadzone_projection(
        z + offset, w_prev, budget=1.0, lower=0.0, upper=1.0, tc_costs=0.05
    )

    np.testing.assert_allclose(res_shifted.weights, res_base.weights, atol=1e-4)
    np.testing.assert_array_equal(res_shifted.active_mask, res_base.active_mask)
    np.testing.assert_array_equal(res_shifted.deadzone_mask, res_base.deadzone_mask)

    gz_base, gp_base = deadzone_projection_vjp(g, res_base)
    gz_shift, gp_shift = deadzone_projection_vjp(g, res_shifted)
    np.testing.assert_allclose(gz_shift, gz_base, atol=1e-12)
    np.testing.assert_allclose(gp_shift, gp_base, atol=1e-12)


def test_deadzone_projection_plateau_shift_invariance() -> None:
    # Pure deadzone plateau: active_mask all False, deadzone_mask all True.
    # Use dyadic weights + exact binary offset 2**40 (~1.1e12) so float64 addition
    # does not perturb the input tie itself.
    z = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    w_prev = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    g = np.array([0.4, -0.2, 0.9], dtype=np.float64)
    offset = float(2**40)

    res_base = solve_deadzone_projection(z, w_prev, budget=1.0, lower=0.0, upper=1.0, tc_costs=0.1)
    res_big = solve_deadzone_projection(
        z + offset, w_prev, budget=1.0, lower=0.0, upper=1.0, tc_costs=0.1
    )

    np.testing.assert_allclose(res_big.weights, res_base.weights, atol=1e-12)
    np.testing.assert_array_equal(res_big.active_mask, res_base.active_mask)
    np.testing.assert_array_equal(res_big.deadzone_mask, res_base.deadzone_mask)
    np.testing.assert_array_equal(res_big.upper_boundary_mask, res_base.upper_boundary_mask)
    np.testing.assert_array_equal(res_big.lower_boundary_mask, res_base.lower_boundary_mask)
    gz_b, gp_b = deadzone_projection_vjp(g, res_base)
    gz_s, gp_s = deadzone_projection_vjp(g, res_big)
    np.testing.assert_allclose(gz_s, gz_b, atol=1e-12)
    np.testing.assert_allclose(gp_s, gp_b, atol=1e-12)


# ---------------------------------------------------------------------------
# Defect 3: pricing.py (SABRSmileCalibrator.implied_vol)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_sabr_implied_vol_high_strike_no_domain_error(beta: float) -> None:
    params = SABRParams(alpha=0.25, beta=beta, rho=-0.6, nu=0.8)
    vol = SABRSmileCalibrator.implied_vol(forward=100.0, strike=1e20, maturity=1.0, params=params)
    assert math.isfinite(vol) and vol > 0.0


@pytest.mark.parametrize("rho", [0.95, -0.95])
def test_sabr_implied_vol_strictly_positive_under_high_abs_rho(rho: float) -> None:
    # |rho| > sqrt(2/3) makes (2 - 3*rho^2)/24 * nu^2 < 0; large T pushes naive corr <= 0
    params = SABRParams(alpha=0.2, beta=1.0, rho=rho, nu=3.0)
    vol_atm = SABRSmileCalibrator.implied_vol(100.0, 100.0, 5.0, params)
    vol_otm = SABRSmileCalibrator.implied_vol(100.0, 120.0, 5.0, params)
    vol_itm = SABRSmileCalibrator.implied_vol(100.0, 80.0, 5.0, params)
    assert math.isfinite(vol_atm) and vol_atm > 0.0
    assert math.isfinite(vol_otm) and vol_otm > 0.0
    assert math.isfinite(vol_itm) and vol_itm > 0.0

    # Continuity across ATM boundary
    vol_near = SABRSmileCalibrator.implied_vol(100.0, 100.0 * (1.0 + 1e-7), 5.0, params)
    assert math.isclose(vol_atm, vol_near, rel_tol=1e-4)


# ---------------------------------------------------------------------------
# Defect 4: copula.py (QuantumCopulaPlan.compute_tail_dependence)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("qubits_per_asset", [1, 2])
def test_copula_tail_dependence_independent_discrete_no_inflation(
    qubits_per_asset: int,
) -> None:
    cfg = QuantumCopulaConfig(
        n_assets=2,
        qubits_per_asset=qubits_per_asset,
        dequantize=False,
        tail_quantile=0.10,
        n_layers=2,
        bandwidth_multipliers=(0.25, 0.5, 1.0, 2.0),
        lr=0.15,
        max_iters=40,
    )
    plan = QuantumCopulaPlan(cfg)
    rng = np.random.default_rng(123)
    n_bins = 1 << qubits_per_asset
    midpoints = (np.arange(n_bins, dtype=np.float64) + 0.5) / float(n_bins)
    u0 = rng.choice(midpoints, size=6000)
    u1 = rng.choice(midpoints, size=6000)
    U_indep = np.column_stack([u0, u1])

    lam_l, lam_u = plan.compute_tail_dependence(U_indep, q=0.10)
    np.testing.assert_allclose(np.diag(lam_l), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.diag(lam_u), 1.0, atol=1e-12)
    # Must stay near q=0.10 rather than inflating to 0.50 / 0.25
    assert abs(lam_l[0, 1] - 0.10) < 0.05
    assert abs(lam_u[0, 1] - 0.10) < 0.05


def test_copula_tail_dependence_constant_column_zero_off_diagonal() -> None:
    cfg = QuantumCopulaConfig(
        n_assets=3,
        qubits_per_asset=2,
        tail_quantile=0.10,
        n_layers=2,
        bandwidth_multipliers=(0.25, 0.5, 1.0, 2.0),
        lr=0.15,
        max_iters=40,
    )
    plan = QuantumCopulaPlan(cfg)
    rng = np.random.default_rng(7)
    U = np.column_stack(
        [
            np.full(1000, 0.5),
            rng.uniform(0.0, 1.0, size=1000),
            rng.uniform(0.0, 1.0, size=1000),
        ]
    )
    lam_l, lam_u = plan.compute_tail_dependence(U, q=0.10)
    np.testing.assert_allclose(np.diag(lam_l), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.diag(lam_u), 1.0, atol=1e-12)
    assert lam_l[0, 1] == 0.0 and lam_l[1, 0] == 0.0
    assert lam_l[0, 2] == 0.0 and lam_l[2, 0] == 0.0
    assert lam_u[0, 1] == 0.0 and lam_u[1, 0] == 0.0
    assert lam_u[0, 2] == 0.0 and lam_u[2, 0] == 0.0


# ---------------------------------------------------------------------------
# Defect 5: credit_risk.py (HestonCOSPricer.price validation & non-neg Greeks)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_opt", [None, 123, True, ["call"]])
def test_heston_cos_price_rejects_non_string_option_type(bad_opt: object) -> None:
    pricer = HestonCOSPricer(
        HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=0.0)
    )
    with pytest.raises(ValidationError):
        pricer.price(100.0, 100.0, 1.0, bad_opt)  # type: ignore[arg-type]


def test_heston_cos_deep_otm_itm_non_negative_gamma_and_vega() -> None:
    hp_feller = HestonCOSParams(
        v0=0.04, kappa=0.5, theta=0.04, sigma_v=2.0, rho=-0.9, r=-0.03, q=0.01
    )
    pricer_f = HestonCOSPricer(hp_feller, n_terms=128)
    for k in (10.0, 50.0, 100.0, 300.0, 500.0):
        for opt in ("call", "put"):
            q = pricer_f.price(100.0, k, 2.0, opt)
            assert math.isfinite(q.price) and q.price >= 0.0
            assert math.isfinite(q.gamma) and q.gamma >= 0.0
            assert math.isfinite(q.vega) and q.vega >= 0.0

    # Standard parameters deep OTM/ITM
    hp_std = HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.5, rho=-0.7, r=0.03, q=0.0)
    pricer_std = HestonCOSPricer(hp_std, n_terms=128)
    for k in (5.0, 20.0, 300.0, 500.0):
        for opt in ("call", "put"):
            q = pricer_std.price(100.0, k, 1.0, opt)
            assert q.gamma >= 0.0
            assert q.vega >= 0.0

    # Deep wing truncation interval widens when c4 > 0 (stochastic vol vs deterministic vol)
    hp_bs = HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.0, rho=-0.7, r=0.03, q=0.0)
    a_bs, b_bs = HestonCOSPricer(hp_bs)._truncation_bounds(math.log(100.0 / 500.0), 1.0)
    a_sv, b_sv = HestonCOSPricer(hp_feller)._truncation_bounds(math.log(100.0 / 500.0), 1.0)
    assert (b_sv - a_sv) > (b_bs - a_bs)


# ---------------------------------------------------------------------------
# Defect 6: credit_risk.py (QuantumCreditRiskEstimator __init__ & Euler bounds)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"factor_qubits": True},
        {"factor_qubits": 0},
        {"z_max": True},
        {"z_max": 0.0},
        {"z_max": -2.0},
        {"z_max": float("nan")},
        {"epsilon": False},
        {"epsilon": 0.0},
        {"epsilon": -0.01},
        {"epsilon": 0.5},
        {"confidence_alpha": True},
        {"confidence_alpha": 0.0},
        {"confidence_alpha": 1.0},
        {"confidence_alpha": 2.0},
        {"shots_per_round": True},
        {"shots_per_round": 0},
        {"shots_per_round": -5},
        {"seed": True},
        {"seed": -1},
    ],
)
def test_quantum_credit_risk_estimator_eager_init_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        QuantumCreditRiskEstimator(
            **(
                dict(
                    factor_qubits=3,
                    z_max=3.0,
                    epsilon=0.01,
                    confidence_alpha=0.05,
                    shots_per_round=32,
                )
                | kwargs
            )
        )  # type: ignore[arg-type]


def test_quantum_credit_risk_euler_rc_box_simplex_bounds() -> None:
    obligors = [
        Obligor("A", pd0=0.05, lgd=10.0, rho=0.2),
        Obligor("B", pd0=0.10, lgd=20.0, rho=0.3),
        Obligor("C", pd0=0.02, lgd=15.0, rho=0.15),
    ]
    est = QuantumCreditRiskEstimator(
        factor_qubits=2, epsilon=0.03, shots_per_round=32, seed=42, z_max=3.0, confidence_alpha=0.05
    )
    for alpha in (0.80, 0.90, 0.95, 0.99):
        res = est.estimate(obligors, alpha=alpha)
        rc_sum = sum(res.euler_risk_contributions.values())
        assert math.isclose(rc_sum, res.cvar, rel_tol=1e-9, abs_tol=1e-9)
        for ob in obligors:
            rc_k = res.euler_risk_contributions[ob.name]
            assert 0.0 <= rc_k <= ob.lgd + 1e-12


# ---------------------------------------------------------------------------
# Defect 7: pricing.py (SVILocalVolatilityEngine validation & butterfly sign)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "args",
    [
        (0.1, 0.04, 0.04, 1.0, 1.0, 0.5),
        (0.1, 0.04, 0.04, -1.5, 1.0, 0.5),
        (0.1, 0.04, 0.04, True, 1.0, 0.5),
        (0.1, 0.04, 0.04, -0.5, -0.1, 0.5),
        (0.1, 0.04, 0.04, -0.5, float("nan"), 0.5),
        (0.1, 0.0, 0.04, -0.5, 1.0, 0.5),
        (0.1, -0.04, 0.04, -0.5, 1.0, 0.5),
        (0.1, np.array([0.04, 0.0]), 0.04, -0.5, 1.0, 0.5),
        (0.1, 0.04, 0.04, -0.5, 1.0, 0.0),
        (0.1, 0.04, 0.04, -0.5, 1.0, 0.6),
        (0.1, 0.04, 0.04, -0.5, 1.0, True),
    ],
)
def test_svi_total_variance_and_derivs_validates_params(args: tuple) -> None:
    svi = SVILocalVolatilityEngine()
    with pytest.raises(ValidationError):
        svi.total_variance_and_derivs(*args)


def test_svi_durrleman_preserves_negative_local_var_under_butterfly_arb() -> None:
    svi = SVILocalVolatilityEngine()
    k_grid = np.linspace(-2.0, 2.0, 201)
    g_vals, lv_vals = svi.durrleman_g_and_local_var(
        k_grid, theta=0.04, dtheta_dt=0.04, rho=-0.9, eta=4.0, gamma=0.5
    )
    neg_g = g_vals < -1e-6
    assert np.any(neg_g)
    # Where Durrleman g < 0 and wt > 0, local variance must be negative (not masked positive)
    assert np.all(lv_vals[neg_g] < 0.0)
    assert float(np.min(lv_vals)) < 0.0


# ---------------------------------------------------------------------------
# Defect 8: df_dro.py (DecisionFocusedWDROPlan._dual_norm exact small metric)
# ---------------------------------------------------------------------------
def test_wdro_dual_norm_exact_for_small_metric_diag() -> None:
    d_small = np.array([1e-15, 4e-15], dtype=np.float64)
    w = np.array([0.3, 0.7], dtype=np.float64)
    plan = DecisionFocusedWDROPlan(alpha=0.95, radius=0.01, metric_diag=d_small)
    expected = math.sqrt(float(np.sum((w * w) / d_small)))
    got = plan._dual_norm(w)
    assert math.isclose(got, expected, rel_tol=1e-12)

    # Also verify Woodbury path with metric_factors + tiny metric_diag
    F = np.array([[1e-8, -2e-8]], dtype=np.float64)
    plan_f = DecisionFocusedWDROPlan(alpha=0.95, radius=0.01, metric_diag=d_small, metric_factors=F)
    M = np.diag(d_small) + F.T @ F
    expected_f = math.sqrt(float(w @ np.linalg.solve(M, w)))
    got_f = plan_f._dual_norm(w)
    assert math.isclose(got_f, expected_f, rel_tol=1e-10)


def test_svi_calibrate_high_vol_long_dated_surface() -> None:
    from openqml.finance.pricing import SVILocalVolatilityEngine

    eng = SVILocalVolatilityEngine()
    res = eng.calibrate_and_verify(
        forward=100.0,
        maturities=[1.0, 10.0],
        strikes_by_maturity=[[80.0, 100.0, 120.0], [80.0, 100.0, 120.0]],
        market_vols_by_maturity=[[0.80, 0.80, 0.80], [0.80, 0.80, 0.80]],
        mc_paths=200,
        mc_steps=10,
        rate=0.0,
    )
    assert np.isfinite(res.rmse_vol)


def test_quantum_risk_simplex_projection_and_validation() -> None:
    from openqml.errors import ValidationError
    from openqml.finance.quantum_risk import (
        QuantumFactorCVaRAllocator,
        QuantumRegimeKellyAllocator,
    )

    proj = QuantumRegimeKellyAllocator._project_simplex(np.array([1e16, 0.0, 0.0]))
    assert np.allclose(proj, np.array([1.0, 0.0, 0.0]), atol=1e-12)

    with pytest.raises(ValidationError):
        QuantumRegimeKellyAllocator(
            kelly_fraction=float("nan"), num_regimes=2, cvar_alpha=0.95, cvar_penalty=1.5
        )
    with pytest.raises(ValidationError):
        QuantumRegimeKellyAllocator(
            cvar_penalty=float("inf"), num_regimes=2, kelly_fraction=0.5, cvar_alpha=0.95
        )
    with pytest.raises(ValidationError):
        QuantumFactorCVaRAllocator(
            return_weight=float("nan"), alpha=0.95, max_weight=0.5, num_qubits=5, epsilon=0.02
        )
    with pytest.raises(ValidationError):
        QuantumFactorCVaRAllocator(
            return_weight=float("inf"), alpha=0.95, max_weight=0.5, num_qubits=5, epsilon=0.02
        )

    R = np.random.default_rng(0).normal(0.001, 0.02, size=(20, 3))
    with pytest.raises(ValidationError):
        QuantumFactorCVaRAllocator(
            seed=0, alpha=0.95, return_weight=0.5, max_weight=0.5, num_qubits=5, epsilon=0.02
        ).allocate(R + 1j * R)
    with pytest.raises(ValidationError):
        QuantumFactorCVaRAllocator(
            seed=0, alpha=0.95, return_weight=0.5, max_weight=0.5, num_qubits=5, epsilon=0.02
        ).allocate(R > 0)
    with pytest.raises(ValidationError):
        QuantumRegimeKellyAllocator(
            num_regimes=2, kelly_fraction=0.5, cvar_alpha=0.95, cvar_penalty=1.5
        ).allocate(R + 1j * R)


def test_deadzone_projection_extreme_dynamic_range() -> None:
    from openqml.finance.df_dro import solve_deadzone_projection

    res = solve_deadzone_projection(
        np.array([1e308, -1e308]),
        np.array([0.5, 0.5]),
        budget=1.0,
        lower=0.0,
        upper=1.0,
        tc_costs=0.1,
    )
    assert np.isfinite(res.dual_nu)
    assert np.allclose(res.weights, np.array([1.0, 0.0]), atol=1e-12)


def test_apply_grover_matrix_free_validation() -> None:
    from openqml.errors import ValidationError
    from openqml.finance.rough_vol_iqae import IterativeQuantumAmplitudeEstimator

    psi = np.array([1.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValidationError):
        IterativeQuantumAmplitudeEstimator.apply_grover_matrix_free(psi, psi, 1, 0, power=-1)
    with pytest.raises(ValidationError):
        IterativeQuantumAmplitudeEstimator.apply_grover_matrix_free(
            np.array([np.nan, 0.0]), psi, 1, 0, power=1
        )
    with pytest.raises(ValidationError):
        IterativeQuantumAmplitudeEstimator.apply_grover_matrix_free(
            np.array([1.0, 0.0, 0.0]), psi, 1, 0, power=1
        )
