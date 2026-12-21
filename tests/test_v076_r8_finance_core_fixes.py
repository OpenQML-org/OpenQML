"""Round-8 regression tests for Quantitative Finance Core fixes (OpenQML v0.76.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.finance.copula import QuantumCopulaConfig, QuantumCopulaPlan
from openqml.finance.credit_risk import HestonCOSParams, HestonCOSPricer, QuantumCVAEngine
from openqml.finance.df_dro import (
    BoundedSpectrumPolicy,
    DeadzoneProjectionPlan,
    deadzone_projection_vjp,
    solve_deadzone_projection,
)
from openqml.finance.pricing import SABRParams, SABRSmileCalibrator, SVILocalVolatilityEngine
from openqml.finance.rough_vol_iqae import RoughBergomiParams, RoughBergomiQuantumPricer


# ---------------------------------------------------------------------------
# Defect 1: HestonCOSPricer._truncation_bounds Fang-Oosterlee c2 & small-kappaT
# ---------------------------------------------------------------------------
def test_heston_cos_small_kappa_taylor_fallback_and_convergence() -> None:
    p_small = HestonCOSParams(v0=0.04, kappa=1e-4, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=0.0)
    pricer_128 = HestonCOSPricer(p_small, n_terms=128)
    pricer_ref = HestonCOSPricer(p_small, n_terms=512, truncation_l=16.0)
    q_128 = pricer_128.price(100.0, 100.0, 1.0, "call")
    q_ref = pricer_ref.price(100.0, 100.0, 1.0, "call")

    assert math.isfinite(q_128.price)
    assert abs(q_128.price - 8.87) < 0.05
    assert math.isclose(q_128.price, q_ref.price, rel_tol=1e-4, abs_tol=1e-4)

    # Continuity across the kappa * T = 1e-3 boundary
    p_below = HestonCOSParams(
        v0=0.04, kappa=9.99e-4, theta=0.06, sigma_v=0.4, rho=-0.6, r=0.02, q=0.01
    )
    p_above = HestonCOSParams(
        v0=0.04, kappa=1.001e-3, theta=0.06, sigma_v=0.4, rho=-0.6, r=0.02, q=0.01
    )
    a_lo, b_lo = HestonCOSPricer(p_below)._truncation_bounds(0.0, 1.0)
    a_hi, b_hi = HestonCOSPricer(p_above)._truncation_bounds(0.0, 1.0)
    assert math.isclose(a_lo, a_hi, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(b_lo, b_hi, rel_tol=1e-4, abs_tol=1e-4)


def test_heston_cos_feller_violating_c2_cumulant() -> None:
    p_feller = HestonCOSParams(v0=0.04, kappa=0.5, theta=0.04, sigma_v=1.5, rho=-0.9, r=0.03, q=0.0)
    pricer = HestonCOSPricer(p_feller, n_terms=128)
    pricer_ref = HestonCOSPricer(p_feller, n_terms=512, truncation_l=20.0)
    q = pricer.price(100.0, 100.0, 1.0, "call")
    q_ref = pricer_ref.price(100.0, 100.0, 1.0, "call")

    assert math.isfinite(q.price)
    assert abs(q.price - q_ref.price) < 5e-2

    # Also verify standard kappa=1.5 Feller-violating case matches high-term reference
    p_feller2 = HestonCOSParams(
        v0=0.04, kappa=1.5, theta=0.04, sigma_v=1.5, rho=-0.9, r=0.03, q=0.0
    )
    q2 = HestonCOSPricer(p_feller2, n_terms=128).price(100.0, 100.0, 1.0, "call")
    q2_ref = HestonCOSPricer(p_feller2, n_terms=512, truncation_l=20.0).price(
        100.0, 100.0, 1.0, "call"
    )
    assert math.isclose(q2.price, q2_ref.price, rel_tol=1e-3, abs_tol=5e-3)


# ---------------------------------------------------------------------------
# Defect 2: QuantumCVAEngine.compute_cva dividend-yield discount factor
# ---------------------------------------------------------------------------
def test_quantum_cva_dividend_yield_discounts_spot_leg() -> None:
    # Deterministic zero-vol case: S_t = S_0 * exp((r - q) * t),
    # so MTM(t) = S_t * exp(-q*(T-t)) - K * exp(-r*(T-t))
    #           = exp(-r*(T-t)) * (S_0 * exp(r*t - q*T) - K)
    # With K = S_0 * exp((r - q) * T), forward MTM(t) == 0 identically!
    r, q, T, spot = 0.03, 0.08, 2.0, 100.0
    fair_forward_strike = spot * math.exp((r - q) * T)
    params = HestonCOSParams(v0=1e-12, kappa=2.0, theta=1e-12, sigma_v=0.0, rho=0.0, r=r, q=q)
    engine = QuantumCVAEngine(
        params, counterparty_hazard=0.02, own_hazard=0.01, lgd=0.6, wwr_rho=0.35
    )
    res = engine.compute_cva(spot, fair_forward_strike, T, n_steps=12, n_paths=200, seed=7)
    # Without exp(-q*(T-t)), MTM at t << T would be inflated by ~spot*(1 - exp(-q*T)) ≈ 14.8!
    assert res.peak_epe < 1e-2
    assert res.unilateral_cva < 1e-3


# ---------------------------------------------------------------------------
# Defect 3: HestonCOSParams & QuantumCVAEngine.__init__ domain validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"v0": 0.0},
        {"v0": -0.04},
        {"kappa": 0.0},
        {"kappa": -1.0},
        {"theta": 0.0},
        {"theta": -0.02},
        {"sigma_v": -0.1},
        {"rho": -1.0},
        {"rho": 1.0},
        {"rho": 1.5},
        {"r": float("nan")},
        {"q": float("inf")},
        {"v0": True},
    ],
)
def test_heston_cos_params_domain_validation(bad_kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        HestonCOSParams(
            **(
                dict(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=0.0)
                | bad_kwargs
            )
        )  # type: ignore[arg-type]


def test_quantum_cva_engine_rejects_invalid_heston_domain_bypass() -> None:
    # Even if HestonCOSParams.__post_init__ is bypassed via object.__new__,
    # QuantumCVAEngine.__init__ must enforce domain validation.
    bad = object.__new__(HestonCOSParams)
    object.__setattr__(bad, "v0", -0.04)
    object.__setattr__(bad, "kappa", 1.5)
    object.__setattr__(bad, "theta", 0.04)
    object.__setattr__(bad, "sigma_v", 0.3)
    object.__setattr__(bad, "rho", -0.7)
    object.__setattr__(bad, "r", 0.03)
    object.__setattr__(bad, "q", 0.0)
    with pytest.raises(ValidationError):
        QuantumCVAEngine(bad, counterparty_hazard=0.025, own_hazard=0.01, lgd=0.6, wwr_rho=0.35)

    bad_rho = object.__new__(HestonCOSParams)
    object.__setattr__(bad_rho, "v0", 0.04)
    object.__setattr__(bad_rho, "kappa", 1.5)
    object.__setattr__(bad_rho, "theta", 0.04)
    object.__setattr__(bad_rho, "sigma_v", 0.3)
    object.__setattr__(bad_rho, "rho", 1.0)
    object.__setattr__(bad_rho, "r", 0.03)
    object.__setattr__(bad_rho, "q", 0.0)
    with pytest.raises(ValidationError):
        QuantumCVAEngine(bad_rho, counterparty_hazard=0.025, own_hazard=0.01, lgd=0.6, wwr_rho=0.35)


def test_heston_cos_params_allows_zero_vol_of_vol() -> None:
    p = HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.0, rho=0.0, r=0.03, q=0.01)
    assert p.sigma_v == 0.0


# ---------------------------------------------------------------------------
# Defect 4: SABRSmileCalibrator.calibrate_smile density grid & validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_pts", [0, 1, 2, -5, True, 10.5])
def test_sabr_calibrate_smile_rejects_invalid_density_grid_points(bad_pts: object) -> None:
    cal = SABRSmileCalibrator()
    with pytest.raises(ValidationError):
        cal.calibrate_smile(
            100.0,
            1.0,
            [80.0, 100.0, 120.0],
            [0.22, 0.20, 0.21],
            density_grid_points=bad_pts,
            beta=0.5,
            rate=0.0,  # type: ignore[arg-type]
        )


def test_sabr_calibrate_smile_high_vol_long_maturity_and_unsorted_strikes() -> None:
    cal = SABRSmileCalibrator()
    F, T = 100.0, 5.0
    true_p = SABRParams(alpha=0.5, beta=0.5, rho=-0.4, nu=0.6)
    # Intentionally unsorted strikes
    strikes = np.array([140.0, 80.0, 100.0, 60.0, 120.0], dtype=np.float64)
    vols = np.array([cal.implied_vol(F, float(k), T, true_p) for k in strikes], dtype=np.float64)

    res = cal.calibrate_smile(F, T, strikes, vols, beta=0.5, rate=0.02, density_grid_points=81)
    assert res.arbitrage_free is True
    assert 0.90 <= res.density_integral <= 1.05
    assert res.rmse_vol < 1e-4
    # Log-spaced grid: consecutive ratios should be constant
    ratios = res.strikes[1:] / res.strikes[:-1]
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-10)


# ---------------------------------------------------------------------------
# Defect 5: SVILocalVolatilityEngine.calibrate_and_verify input validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"forward": 0.0},
        {"forward": -100.0},
        {"forward": float("nan")},
        {"forward": True},
        {"rate": float("inf")},
        {"rate": float("nan")},
        {"rate": False},
        {"mc_paths": 1},
        {"mc_paths": 0},
        {"mc_paths": True},
        {"mc_steps": 0},
        {"mc_steps": -2},
        {"mc_steps": False},
    ],
)
def test_svi_calibrate_and_verify_scalar_validation(kwargs: dict[str, object]) -> None:
    svi = SVILocalVolatilityEngine()
    base = dict(
        forward=100.0,
        maturities=[0.5, 1.0],
        strikes_by_maturity=[[90.0, 100.0, 110.0], [90.0, 100.0, 110.0]],
        market_vols_by_maturity=[[0.22, 0.20, 0.21], [0.23, 0.21, 0.22]],
        rate=0.01,
        mc_paths=200,
        mc_steps=10,
    )
    base.update(kwargs)
    with pytest.raises(ValidationError):
        svi.calibrate_and_verify(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("strikes", "vols"),
    [
        ([[], [90.0, 100.0]], [[], [0.2, 0.2]]),
        ([[90.0, 100.0], [90.0, 100.0]], [[0.2], [0.2, 0.2]]),
        ([[-10.0, 100.0], [90.0, 100.0]], [[0.2, 0.2], [0.2, 0.2]]),
        ([[90.0, float("nan")], [90.0, 100.0]], [[0.2, 0.2], [0.2, 0.2]]),
        ([[90.0, 100.0], [90.0, 100.0]], [[0.2, 0.0], [0.2, 0.2]]),
        ([[90.0, 100.0], [90.0, 100.0]], [[0.2, float("inf")], [0.2, 0.2]]),
    ],
)
def test_svi_calibrate_and_verify_per_maturity_validation(
    strikes: list[list[float]], vols: list[list[float]]
) -> None:
    svi = SVILocalVolatilityEngine()
    with pytest.raises(ValidationError):
        svi.calibrate_and_verify(
            forward=100.0,
            maturities=[0.5, 1.0],
            strikes_by_maturity=strikes,
            market_vols_by_maturity=vols,
            mc_paths=200,
            mc_steps=10,
            rate=0.0,
        )


# ---------------------------------------------------------------------------
# Defect 6: BoundedSpectrumPolicy(kind="born") all 2*n_q parameters active
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_assets", [2, 3, 4, 6])
def test_bounded_spectrum_born_all_parameters_have_nonzero_sensitivity(num_assets: int) -> None:
    pol = BoundedSpectrumPolicy(num_assets=num_assets, kind="born")
    n_p = pol.num_parameters()
    assert n_p == 2 * pol.num_qubits

    rng = np.random.default_rng(123 + num_assets)
    x = rng.uniform(-0.5, 0.5, size=num_assets)
    p = rng.uniform(0.2, 1.1, size=n_p)

    out = pol.evaluate(x, p)
    assert out.shape == (num_assets,)
    assert np.all(out >= 0.0)
    assert math.isclose(float(np.sum(out)), 1.0, abs_tol=1e-12)

    eps = 1e-5
    for idx in range(n_p):
        dp = np.zeros(n_p, dtype=np.float64)
        dp[idx] = eps
        grad_i = (pol.evaluate(x, p + dp) - pol.evaluate(x, p - dp)) / (2.0 * eps)
        assert float(np.linalg.norm(grad_i)) > 1e-4, f"Parameter {idx} of {n_p} is dead!"


# ---------------------------------------------------------------------------
# Defect 7: deadzone_projection_vjp & jax_apply._bwd Clarke subdifferential
# ---------------------------------------------------------------------------
def test_deadzone_vjp_clarke_subdifferential_membership_numpy_torch_jax() -> None:
    # Interior deadzone plateau: z - w_prev = [0.001, -0.001, 0.0, 0.0], kappa = 0.05
    # Upper-closest index is i_max = 0; lower-closest index is i_min = 1.
    # Choose g = [0.0, 0.0, 10.0, 10.0] so g_{i_max} = g_{i_min} = 0.0 while mean(g) = 5.0!
    # The true Clarke subdifferential is the singleton {[0.0, 0.0, 10.0, 10.0]}.
    z = np.array([0.251, 0.249, 0.250, 0.250], dtype=np.float64)
    wp = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    g = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float64)
    plan = DeadzoneProjectionPlan(budget=1.0, lower=0.0, upper=1.0, tc_costs=0.05, tc_penalty=1.0)

    res = solve_deadzone_projection(z, wp, budget=1.0, lower=0.0, upper=1.0, tc_costs=0.05)
    assert not np.any(res.active_mask)
    assert np.all(res.deadzone_mask)

    gz, gp = deadzone_projection_vjp(g, res)
    np.testing.assert_allclose(gz, 0.0, atol=1e-12)
    np.testing.assert_allclose(gp, np.array([0.0, 0.0, 10.0, 10.0]), atol=1e-12)

    # Verify directional derivative bounds for non-zero-sum perturbations e_k
    eps = 1e-6
    for k in range(4):
        ek = np.zeros(4, dtype=np.float64)
        ek[k] = eps
        w_p = plan.solve(z, wp + ek).weights
        w_m = plan.solve(z, wp - ek).weights
        d_plus = float(np.dot(g, (w_p - res.weights) / eps))
        d_minus = float(np.dot(g, (res.weights - w_m) / eps))
        assert min(d_plus, d_minus) - 1e-5 <= gp[k] <= max(d_plus, d_minus) + 1e-5

    # General asymmetric g where g_{i_max} != g_{i_min}: gp must lie in conv{g - g0*1, g - g1*1}
    g_asym = np.array([1.0, 2.0, 10.0, 10.0], dtype=np.float64)
    _, gp_asym = deadzone_projection_vjp(g_asym, res)
    c_eff = g_asym - gp_asym
    np.testing.assert_allclose(c_eff, c_eff[0], atol=1e-12)
    assert 1.0 - 1e-12 <= c_eff[0] <= 2.0 + 1e-12

    # PyTorch parity
    torch = pytest.importorskip("torch")
    zt = torch.tensor(z, dtype=torch.float64, requires_grad=True)
    wpt = torch.tensor(wp, dtype=torch.float64, requires_grad=True)
    (plan.torch_apply(zt, wpt) * torch.tensor(g, dtype=torch.float64)).sum().backward()
    np.testing.assert_allclose(zt.grad.numpy(), gz, atol=1e-12)
    np.testing.assert_allclose(wpt.grad.numpy(), gp, atol=1e-12)

    # JAX parity (eager + jit)
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    zj = jnp.asarray(z, dtype=jnp.float32)
    wpj = jnp.asarray(wp, dtype=jnp.float32)
    gj = jnp.asarray(g, dtype=jnp.float32)

    def _loss(z_, wp_):
        return jnp.sum(plan.jax_apply(z_, wp_) * gj)

    gz_j, gp_j = jax.jit(jax.grad(_loss, argnums=(0, 1)))(zj, wpj)
    np.testing.assert_allclose(np.asarray(gz_j), gz, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gp_j), gp, atol=1e-5)


def test_deadzone_vjp_clarke_subdifferential_handles_boundary_ties() -> None:
    # Exact tie across all 4 coordinates: z == w_prev
    z = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    wp = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    g = np.array([1.0, 2.0, 3.0, 6.0], dtype=np.float64)
    res = solve_deadzone_projection(z, wp, budget=1.0, lower=0.0, upper=1.0, tc_costs=0.05)
    gz, gp = deadzone_projection_vjp(g, res)
    np.testing.assert_allclose(gz, 0.0, atol=1e-12)
    np.testing.assert_allclose(gp, g - np.mean(g), atol=1e-12)


# ---------------------------------------------------------------------------
# Defect 8: QuantumCopulaPlan.compute_tail_dependence discrete/quantized grids
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("qubits_per_asset", [1, 2])
def test_copula_tail_dependence_comonotonic_discrete_quantized(qubits_per_asset: int) -> None:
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
    n_bins = 1 << qubits_per_asset
    midpoints = (np.arange(n_bins, dtype=np.float64) + 0.5) / float(n_bins)
    u_col = np.repeat(midpoints, 250)
    U_comon = np.column_stack([u_col, u_col])

    lam_l, lam_u = plan.compute_tail_dependence(U_comon, q=0.10)
    assert lam_l.shape == (2, 2)
    assert lam_u.shape == (2, 2)
    np.testing.assert_allclose(np.diag(lam_l), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.diag(lam_u), 1.0, atol=1e-12)
    assert lam_l[0, 1] > 0.5
    assert lam_u[0, 1] > 0.5
    assert 0.0 <= lam_l[0, 1] <= 1.0
    assert 0.0 <= lam_u[0, 1] <= 1.0
    np.testing.assert_allclose(lam_l, lam_l.T, atol=1e-12)
    np.testing.assert_allclose(lam_u, lam_u.T, atol=1e-12)


def test_copula_tail_dependence_independent_samples_low() -> None:
    cfg = QuantumCopulaConfig(
        n_assets=2,
        qubits_per_asset=2,
        dequantize=True,
        tail_quantile=0.10,
        n_layers=2,
        bandwidth_multipliers=(0.25, 0.5, 1.0, 2.0),
        lr=0.15,
        max_iters=40,
    )
    plan = QuantumCopulaPlan(cfg)
    rng = np.random.default_rng(77)
    U_indep = rng.uniform(0.0, 1.0, size=(4000, 2))
    lam_l, lam_u = plan.compute_tail_dependence(U_indep, q=0.10)
    assert abs(lam_l[0, 1] - 0.10) < 0.05
    assert abs(lam_u[0, 1] - 0.10) < 0.05


# ---------------------------------------------------------------------------
# Defect 9: RoughBergomiQuantumPricer._volterra_chol_cache includes hurst
# ---------------------------------------------------------------------------
def test_rough_bergomi_volterra_chol_cache_key_includes_hurst() -> None:
    pricer = RoughBergomiQuantumPricer(
        params=RoughBergomiParams(
            hurst=0.10, eta=1.9, rho=-0.7, xi0=0.04, spot=100.0, rate=0.0, dividend_yield=0.0
        ),
        num_paths=16,
        num_steps=6,
        seed=42,
    )
    _, s_h1, v_h1 = pricer.simulate_paths(1.0, seed=42)
    assert (0.1, 1.0, 6) in pricer._volterra_chol_cache

    # Mutate params to a different Hurst exponent and re-simulate with identical maturity/steps/seed
    pricer.params = RoughBergomiParams(
        hurst=0.40, eta=1.9, rho=-0.7, xi0=0.04, spot=100.0, rate=0.0, dividend_yield=0.0
    )
    _, s_h2, v_h2 = pricer.simulate_paths(1.0, seed=42)
    assert (0.4, 1.0, 6) in pricer._volterra_chol_cache
    assert not np.allclose(v_h1, v_h2)

    # Fresh pricer initialized directly with hurst=0.40 must produce identical paths
    fresh = RoughBergomiQuantumPricer(
        params=RoughBergomiParams(
            hurst=0.40, eta=1.9, rho=-0.7, xi0=0.04, spot=100.0, rate=0.0, dividend_yield=0.0
        ),
        num_paths=16,
        num_steps=6,
        seed=42,
    )
    _, s_fresh, v_fresh = fresh.simulate_paths(1.0, seed=42)
    np.testing.assert_allclose(s_h2, s_fresh, atol=1e-12)
    np.testing.assert_allclose(v_h2, v_fresh, atol=1e-12)
