"""Regression tests for OpenQML v0.76.2 quantitative finance & AD fixes."""

from __future__ import annotations

import numpy as np
import pytest

from openqml.finance import (
    DeadzoneProjectionPlan,
    QuantRiskEstimator,
    deadzone_projection_vjp,
    solve_deadzone_projection,
)
from openqml.finance.df_dro import DeadzoneProjectionResult


def test_halton_sequence_supports_more_than_thirty_dimensions():
    from openqml.finance.dropin import _halton_sequence

    samples = _halton_sequence(8, 65)
    assert samples.shape == (8, 65)
    np.testing.assert_allclose(samples[:, 0], [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625])
    np.testing.assert_allclose(samples[0, [30, 64]], [1 / 127, 1 / 313])
    assert not samples.flags.writeable


# ---------------------------------------------------------------------------
# Issue 1 & 2: DeadzoneProjectionPlan VJP (NumPy, PyTorch, JAX) & JAX jit/vmap
# ---------------------------------------------------------------------------


def test_deadzone_vjp_budget_conservation_n_act_zero_numpy():
    target = np.array([0.251, 0.249, 0.250, 0.250])
    prev = np.array([0.25, 0.25, 0.25, 0.25])
    res = solve_deadzone_projection(
        target, prev, budget=1.0, lower=0.0, upper=1.0, tc_costs=0.05, tc_penalty=1.0
    )
    assert not np.any(res.active_mask)
    assert np.all(res.deadzone_mask)

    # Budget conservation: J^T @ 1 == 0
    gz, gp = deadzone_projection_vjp(np.ones(4), res)
    np.testing.assert_allclose(gz, 0.0, atol=1e-12)
    np.testing.assert_allclose(gp, 0.0, atol=1e-12)

    # Arbitrary gradient: grad_prev = dz * (g - mean_g_dz) sums to 0
    g = np.array([1.2, -0.7, 3.4, 0.1])
    gz2, gp2 = deadzone_projection_vjp(g, res)
    np.testing.assert_allclose(gz2, 0.0, atol=1e-12)
    np.testing.assert_allclose(gp2, g - np.mean(g), atol=1e-12)
    np.testing.assert_allclose(np.sum(gp2), 0.0, atol=1e-12)

    # Finite-difference agreement on simplex-tangent perturbation dw_prev (sum(dw_prev) == 0)
    eps = 1e-6
    dw = np.array([0.3, -0.5, 0.4, -0.2])
    assert abs(np.sum(dw)) < 1e-15
    w_plus = solve_deadzone_projection(
        target, prev + eps * dw, budget=1.0, lower=0.0, upper=1.0, tc_costs=0.05, tc_penalty=1.0
    ).weights
    w_minus = solve_deadzone_projection(
        target, prev - eps * dw, budget=1.0, lower=0.0, upper=1.0, tc_costs=0.05, tc_penalty=1.0
    ).weights
    fd_dir = float(np.dot(g, (w_plus - w_minus) / (2.0 * eps)))
    vjp_dir = float(np.dot(gp2, dw))
    np.testing.assert_allclose(vjp_dir, fd_dir, atol=1e-7)


def test_deadzone_vjp_n_act_zero_and_n_dz_zero_numpy():
    dummy = DeadzoneProjectionResult(
        weights=np.array([0.5, 0.5, 0.0, 0.0]),
        dual_nu=0.0,
        active_mask=np.array([False, False, False, False]),
        deadzone_mask=np.array([False, False, False, False]),
        residual=0.0,
    )
    gz, gp = deadzone_projection_vjp(np.array([1.0, -2.0, 3.0, 4.0]), dummy)
    np.testing.assert_allclose(gz, 0.0, atol=1e-12)
    np.testing.assert_allclose(gp, 0.0, atol=1e-12)


def test_deadzone_vjp_budget_conservation_torch():
    torch = pytest.importorskip("torch")
    plan = DeadzoneProjectionPlan(budget=1.0, lower=0.0, upper=1.0, tc_costs=0.05, tc_penalty=1.0)
    target = np.array([0.251, 0.249, 0.250, 0.250])
    prev = np.array([0.25, 0.25, 0.25, 0.25])

    zt = torch.tensor(target, dtype=torch.float64, requires_grad=True)
    wpt = torch.tensor(prev, dtype=torch.float64, requires_grad=True)
    plan.torch_apply(zt, wpt).sum().backward()
    np.testing.assert_allclose(zt.grad.numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(wpt.grad.numpy(), 0.0, atol=1e-12)

    # 2D batch mixing n_act == 0 and n_act > 0
    g = np.array([[1.0, -2.0, 0.5, 3.0], [0.4, 0.8, -1.2, 2.0]])
    z_batch = np.array([[0.251, 0.249, 0.250, 0.250], [0.55, 0.25, 0.15, 0.05]])
    wp_batch = np.array([[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]])
    zb = torch.tensor(z_batch, dtype=torch.float64, requires_grad=True)
    wpb = torch.tensor(wp_batch, dtype=torch.float64, requires_grad=True)
    (plan.torch_apply(zb, wpb) * torch.tensor(g, dtype=torch.float64)).sum().backward()

    for i in range(2):
        res_i = plan.solve(z_batch[i], wp_batch[i])
        gz_i, gp_i = deadzone_projection_vjp(g[i], res_i)
        np.testing.assert_allclose(zb.grad[i].numpy(), gz_i, atol=1e-12)
        np.testing.assert_allclose(wpb.grad[i].numpy(), gp_i, atol=1e-12)


def test_deadzone_jax_apply_jit_grad_vmap_and_batch():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    plan = DeadzoneProjectionPlan(budget=1.0, lower=0.0, upper=0.6, tc_costs=0.02, tc_penalty=1.0)
    z_np = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float32)
    wp_np = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    g_np = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)

    z = jnp.asarray(z_np)
    wp = jnp.asarray(wp_np)
    g = jnp.asarray(g_np)

    # Eager & jit forward preserve float32 dtype and match NumPy solver
    w_eager = plan.jax_apply(z, wp)
    w_jit = jax.jit(plan.jax_apply)(z, wp)
    res_ref = plan.solve(z_np.astype(np.float64), wp_np.astype(np.float64))
    assert w_eager.dtype == jnp.float32
    assert w_jit.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(w_eager), res_ref.weights, atol=1e-6)
    np.testing.assert_allclose(np.asarray(w_jit), res_ref.weights, atol=1e-6)

    # jit(value_and_grad) matches NumPy VJP and finite differences
    def loss_fn(z_, wp_):
        return jnp.sum(plan.jax_apply(z_, wp_) * g)

    val, (gz_jax, gp_jax) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))(z, wp)
    gz_ref, gp_ref = deadzone_projection_vjp(g_np.astype(np.float64), res_ref)
    assert gz_jax.dtype == jnp.float32
    assert gp_jax.dtype == jnp.float32
    np.testing.assert_allclose(float(val), float(np.dot(res_ref.weights, g_np)), atol=1e-5)
    np.testing.assert_allclose(np.asarray(gz_jax), gz_ref, atol=1e-6)
    np.testing.assert_allclose(np.asarray(gp_jax), gp_ref, atol=1e-6)

    # Finite-difference check on active problem
    eps = 1e-5
    fd_z = np.zeros(4)
    fd_wp = np.zeros(4)
    for k in range(4):
        e = np.zeros(4)
        e[k] = eps
        wp_p = plan.solve(z_np.astype(np.float64) + e, wp_np.astype(np.float64)).weights
        wp_m = plan.solve(z_np.astype(np.float64) - e, wp_np.astype(np.float64)).weights
        fd_z[k] = float(np.dot(g_np, (wp_p - wp_m) / (2.0 * eps)))

        pp_p = plan.solve(z_np.astype(np.float64), wp_np.astype(np.float64) + e).weights
        pp_m = plan.solve(z_np.astype(np.float64), wp_np.astype(np.float64) - e).weights
        fd_wp[k] = float(np.dot(g_np, (pp_p - pp_m) / (2.0 * eps)))
    np.testing.assert_allclose(np.asarray(gz_jax), fd_z, atol=1e-4)
    np.testing.assert_allclose(np.asarray(gp_jax), fd_wp, atol=1e-4)

    # Direct 2D batched input (B, N) mixing n_act == 0 and n_act > 0
    z_2d = jnp.array([[0.251, 0.249, 0.250, 0.250], [0.45, 0.30, 0.15, 0.10]], dtype=jnp.float32)
    wp_2d = jnp.array([[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]], dtype=jnp.float32)
    g_2d = jnp.array([[1.0, 1.0, 1.0, 1.0], [1.0, -2.0, 0.5, 3.0]], dtype=jnp.float32)

    def batch_loss(zb, wpb):
        return jnp.sum(plan.jax_apply(zb, wpb) * g_2d)

    gz_2d, gp_2d = jax.jit(jax.grad(batch_loss, argnums=(0, 1)))(z_2d, wp_2d)
    # Row 0 has n_act == 0 and g == ones -> both grads must be 0
    np.testing.assert_allclose(np.asarray(gz_2d[0]), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(gp_2d[0]), 0.0, atol=1e-6)
    # Row 1 matches NumPy reference
    res1 = plan.solve(np.asarray(z_2d[1], dtype=np.float64), np.asarray(wp_2d[1], dtype=np.float64))
    gz1, gp1 = deadzone_projection_vjp(np.asarray(g_2d[1], dtype=np.float64), res1)
    np.testing.assert_allclose(np.asarray(gz_2d[1]), gz1, atol=1e-6)
    np.testing.assert_allclose(np.asarray(gp_2d[1]), gp1, atol=1e-6)

    # jax.vmap (both in_axes=(0, 0) and in_axes=(0, None)) + jit + grad
    w_vmap = jax.jit(jax.vmap(plan.jax_apply, in_axes=(0, 0)))(z_2d, wp_2d)
    w_direct = jax.jit(plan.jax_apply)(z_2d, wp_2d)
    np.testing.assert_allclose(np.asarray(w_vmap), np.asarray(w_direct), atol=1e-6)

    w_vmap_bcast = jax.jit(jax.vmap(plan.jax_apply, in_axes=(0, None)))(z_2d, wp)
    np.testing.assert_allclose(np.asarray(w_vmap_bcast), np.asarray(w_direct), atol=1e-6)

    gz_vmap, gp_vmap = jax.jit(jax.vmap(jax.grad(loss_fn, argnums=(0, 1)), in_axes=(0, 0)))(
        z_2d, wp_2d
    )
    for i in range(2):
        res_i = plan.solve(
            np.asarray(z_2d[i], dtype=np.float64), np.asarray(wp_2d[i], dtype=np.float64)
        )
        gz_i, gp_i = deadzone_projection_vjp(g_np.astype(np.float64), res_i)
        np.testing.assert_allclose(np.asarray(gz_vmap[i]), gz_i, atol=1e-6)
        np.testing.assert_allclose(np.asarray(gp_vmap[i]), gp_i, atol=1e-6)


def test_deadzone_jax_budget_conservation_n_act_zero():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    plan = DeadzoneProjectionPlan(budget=1.0, lower=0.0, upper=1.0, tc_costs=0.05, tc_penalty=1.0)
    z = jnp.array([0.251, 0.249, 0.250, 0.250], dtype=jnp.float32)
    wp = jnp.array([0.25, 0.25, 0.25, 0.25], dtype=jnp.float32)

    gz, gp = jax.jit(jax.grad(lambda z_, wp_: jnp.sum(plan.jax_apply(z_, wp_)), argnums=(0, 1)))(
        z, wp
    )
    np.testing.assert_allclose(np.asarray(gz), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(gp), 0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Issue 3: QuantRiskEstimator(method="iqae_simulation") high-confidence CVaR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99, 0.999])
def test_iqae_cvar_high_confidence_tracks_qmc_and_bounded(confidence: float):
    rng = np.random.default_rng(7)
    returns = rng.standard_t(df=3, size=250) * 0.01
    max_obs_loss = float(-returns.min())

    snap = QuantRiskEstimator(
        confidence=confidence, method="iqae_simulation", seed=7, n_paths=2048
    ).estimate(returns)
    assert snap.execution_path == "iqae_simulation"
    assert snap.iqae_cvar is not None
    assert np.isfinite(snap.iqae_cvar)
    assert snap.quantum_oracle_queries > 0
    assert snap.var <= snap.iqae_cvar <= max_obs_loss + 1e-12
    # Closely tracks classical QMC CVaR without 1/(1-alpha) blowup
    rel_err = abs(snap.iqae_cvar - snap.cvar) / max(abs(snap.cvar), 1e-12)
    assert rel_err < 0.15, (
        f"conf={confidence}: iqae_cvar={snap.iqae_cvar:.5f} vs cvar={snap.cvar:.5f} "
        f"(rel_err={rel_err:.3f})"
    )


def test_iqae_cvar_edge_cases_constant_and_tiny_tail():
    # Constant returns -> max_excess == 0
    const_returns = np.full(50, -0.01, dtype=np.float64)
    snap_const = QuantRiskEstimator(
        confidence=0.95, method="iqae_simulation", seed=42, n_paths=2048
    ).estimate(const_returns)
    assert snap_const.iqae_cvar is not None
    assert np.isfinite(snap_const.iqae_cvar)
    np.testing.assert_allclose(snap_const.iqae_cvar, snap_const.var, atol=1e-12)

    # Very small n_paths at 0.999 confidence -> fewer than 4 tail points
    rng = np.random.default_rng(13)
    returns = rng.normal(0.0, 0.015, size=100)
    max_obs_loss = float(-returns.min())
    snap_tiny = QuantRiskEstimator(
        confidence=0.999, method="iqae_simulation", n_paths=128, seed=13
    ).estimate(returns)
    assert snap_tiny.iqae_cvar is not None
    assert np.isfinite(snap_tiny.iqae_cvar)
    assert snap_tiny.var <= snap_tiny.iqae_cvar <= max(max_obs_loss, snap_tiny.cvar) + 1e-6


def test_heston_c2_cumulant_and_small_kappa_taylor_continuity():
    import math

    from openqml.finance.quantum_greeks import QuantumHestonPricer

    pricer = QuantumHestonPricer(num_qubits=8, cos_terms=128, seed=42)
    for kap in (0.2, 0.05, 0.01, 1e-4, 1e-6):
        res = pricer.price(
            spot=100.0,
            strike=100.0,
            maturity=2.0,
            rate=0.03,
            v0=0.04,
            kappa=kap,
            theta=0.04,
            xi=0.5,
            rho=-0.7,
        )
        assert math.isfinite(res.price)
        assert math.isfinite(res.heston_analytical_price)
        assert abs(res.price - res.heston_analytical_price) < 0.75

    asym = {}
    for kap in (0.2, 1e-3, 5e-4, 1e-4, 1e-6):
        res = pricer.price(
            spot=100.0,
            strike=100.0,
            maturity=2.0,
            rate=0.03,
            v0=0.09,
            kappa=kap,
            theta=0.02,
            xi=0.5,
            rho=-0.7,
        )
        assert math.isfinite(res.heston_analytical_price)
        assert res.price_interval[0] <= res.heston_analytical_price <= res.price_interval[1]
        asym[kap] = res.heston_analytical_price
    assert abs(asym[1e-3] - asym[5e-4]) < 0.01
    assert abs(asym[1e-4] - asym[1e-6]) < 0.01


def test_american_call_zero_dividend_no_early_exercise_premium():
    from openqml.finance.quantum_greeks import AmericanBarrierPDESolver

    solver = AmericanBarrierPDESolver(n_space=100, n_time=100)
    res = solver.price_american(
        spot=100.0,
        strike=100.0,
        rate=0.05,
        sigma=0.02,
        maturity=5.0,
        dividend=0.0,
        option_type="call",
    )
    assert abs(res.price - res.european_price) < 0.05
    assert abs(res.early_exercise_premium) < 0.05


def test_optimal_execution_convexity_and_nonnegative_schedule():
    import numpy as np
    import pytest

    from openqml.errors import ValidationError
    from openqml.finance.quantum_portfolio import QuantumOptimalExecutionPlanner

    with pytest.raises(ValidationError, match="convexity"):
        QuantumOptimalExecutionPlanner(
            total_shares=10000.0,
            num_slices=5,
            horizon=5.0,
            volatility=0.02,
            permanent_impact=0.01,
            temporary_impact=0.001,
            risk_aversion=1e-6,
            bid_ask_spread=0.01,
            lot_size=100.0,
            max_slice_fraction=0.5,
        )

    planner = QuantumOptimalExecutionPlanner(
        total_shares=10000.0,
        num_slices=5,
        horizon=5.0,
        volatility=0.02,
        permanent_impact=0.001,
        temporary_impact=0.002,
        risk_aversion=1e-6,
        bid_ask_spread=0.01,
        lot_size=100.0,
        max_slice_fraction=0.5,
    )
    res = planner.solve()
    assert np.all(res.trade_schedule >= -1e-12)
    assert np.all(np.diff(res.inventory_trajectory) <= 1e-12)
    assert abs(float(np.sum(res.trade_schedule)) - 10000.0) < 1e-9


def test_sabr_implied_vol_positive_and_cancellation_free():
    import math

    from openqml.finance.quantum_greeks import QuantumSABRPricer

    for kwargs in (
        dict(forward=100.0, strike=100.0, maturity=15.0, alpha=0.5, beta=0.5, rho=-0.95, nu=2.0),
        dict(forward=100.0, strike=80.0, maturity=10.0, alpha=0.5, beta=0.5, rho=-0.95, nu=2.0),
        dict(forward=100.0, strike=250.0, maturity=5.0, alpha=0.4, beta=0.5, rho=-0.9, nu=1.5),
        dict(
            forward=100.0,
            strike=100.00001,
            maturity=1.0,
            alpha=0.5,
            beta=1.0,
            rho=-0.999999999999,
            nu=0.5,
        ),
    ):
        iv = QuantumSABRPricer.sabr_implied_vol(**kwargs)
        assert iv > 0.0 and math.isfinite(iv)


def test_yield_curve_nss_high_yield_and_inverted():
    import math

    import numpy as np
    import pytest

    from openqml.errors import ValidationError
    from openqml.finance.dropin import YieldCurveTermStructureEngine

    yc = YieldCurveTermStructureEngine()
    for mats, ylds in (
        ([0.5, 1.0, 2.0, 5.0, 10.0, 20.0], [0.28, 0.27, 0.26, 0.26, 0.27, 0.27]),
        ([0.25, 0.5, 1.0, 5.0, 10.0, 30.0], [0.22, 0.19, 0.15, 0.05, 0.01, -0.04]),
    ):
        rep = yc.calibrate_nss(np.array(mats), np.array(ylds))
        assert math.isfinite(rep.rmse_bps) and rep.rmse_bps < 25.0

    with pytest.raises(ValidationError):
        yc.calibrate_nss(np.array([0.0, 1.0, 2.0, 5.0, 10.0, 20.0]), np.full(6, 0.03))


def test_black_litterman_method_validation_and_dispatch():
    import numpy as np
    import pytest

    from openqml.errors import ValidationError
    from openqml.finance.quantum_portfolio import QuantumBlackLittermanAllocator

    with pytest.raises(ValidationError, match="method"):
        QuantumBlackLittermanAllocator(
            method="invalid_solver",
            cardinality=2,
            seed=42,
            risk_aversion=2.5,
            tau=0.05,
            max_weight=0.6,
        )

    cov = np.array([[0.04, 0.01, 0.005], [0.01, 0.05, 0.008], [0.005, 0.008, 0.03]])
    mw = np.array([0.4, 0.3, 0.3])
    for m in ("auto", "warm_start_cvar", "rqaoa"):
        res = QuantumBlackLittermanAllocator(
            method=m, cardinality=2, seed=42, risk_aversion=2.5, tau=0.05, max_weight=0.6
        ).allocate(cov, mw, pick_matrix=np.array([[1.0, -1.0, 0.0]]), view_returns=np.array([0.02]))
        assert res.allocation.cardinality == 2
        assert abs(float(np.sum(res.allocation.weights)) - 1.0) < 1e-6


def test_vasicek_jamshidian_kappa_zero_and_bilateral_cva_survival():
    import math

    from openqml.finance.credit_risk import HestonCOSParams, QuantumCVAEngine
    from openqml.finance.quantum_greeks import QuantumVasicekBondPricer

    p0, p0t, p0s, sig0 = QuantumVasicekBondPricer.jamshidian_analytical(
        r0=0.04,
        kappa=0.0,
        theta=0.05,
        sigma=0.01,
        option_maturity=1.0,
        bond_maturity=5.0,
        strike=0.80,
    )
    pe, _, _, sige = QuantumVasicekBondPricer.jamshidian_analytical(
        r0=0.04,
        kappa=1e-7,
        theta=0.05,
        sigma=0.01,
        option_maturity=1.0,
        bond_maturity=5.0,
        strike=0.80,
    )
    assert math.isfinite(p0) and abs(p0 - pe) < 1e-5 and abs(sig0 - sige) < 1e-5
    assert p0t > p0s > 0.0

    params = HestonCOSParams(v0=0.04, kappa=2.0, theta=0.04, sigma_v=0.01, rho=0.0, r=0.0, q=0.0)
    cva_res = QuantumCVAEngine(
        params, counterparty_hazard=1.0, own_hazard=1.0, lgd=1.0, wwr_rho=0.0
    ).compute_cva(spot=100.0, strike=10.0, maturity=5.0, n_steps=100, n_paths=2000, seed=42)
    assert 40.0 < cva_res.bilateral_cva < 50.0
    assert cva_res.unilateral_cva > 80.0
