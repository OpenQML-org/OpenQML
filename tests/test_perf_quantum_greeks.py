"""Correctness, numerical equivalence, and performance tests for quantum_greeks."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.finance import quantum_greeks as qg
from openqml.finance.rough_vol_iqae import _norm_cdf, black_scholes_price
from openqml.sim.dense import statevector


def _bs_greeks_analytic(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    option_type: str = "european_call",
    dividend_yield: float = 0.0,
) -> tuple[float, float, float, float]:
    sqrt_t = math.sqrt(maturity)
    sd = sigma * sqrt_t
    d1 = (math.log(spot / strike) + (rate - dividend_yield + 0.5 * sigma * sigma) * maturity) / sd
    d2 = d1 - sd
    nd1 = _norm_cdf(d1)
    nd2 = _norm_cdf(d2)
    pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    pdf_d2 = math.exp(-0.5 * d2 * d2) / math.sqrt(2.0 * math.pi)
    disc_r = math.exp(-rate * maturity)
    disc_q = math.exp(-dividend_yield * maturity)

    if option_type == "european_call":
        price = spot * disc_q * nd1 - strike * disc_r * nd2
        delta = disc_q * nd1
        gamma = disc_q * pdf_d1 / (spot * sd)
        vega = spot * disc_q * pdf_d1 * sqrt_t
    elif option_type == "european_put":
        price = strike * disc_r * (1.0 - nd2) - spot * disc_q * (1.0 - nd1)
        delta = disc_q * (nd1 - 1.0)
        gamma = disc_q * pdf_d1 / (spot * sd)
        vega = spot * disc_q * pdf_d1 * sqrt_t
    else:
        price = disc_r * nd2
        delta = disc_r * pdf_d2 / (spot * sd)
        gamma = -disc_r * d1 * pdf_d2 / (spot * spot * sigma * sigma * maturity)
        vega = -disc_r * pdf_d2 * d1 / sigma
    return price, delta, gamma, vega


def test_lazy_imports_quantum_greeks() -> None:
    """Importing openqml.finance.quantum_greeks must not eagerly load heavy backends."""
    code = (
        "import sys, openqml, openqml.finance, openqml.finance.quantum_greeks\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax', 'scipy')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_discretized_normal_grid_exact_parity_and_cache_isolation() -> None:
    """Vectorized _discretized_normal_grid matches scalar erf reference and isolates cache."""
    for nq in (2, 4, 6, 8):
        z_grid, probs = qg._discretized_normal_grid(nq, z_max=4.0)
        num_bins = 1 << nq
        z_ref = np.linspace(-4.0, 4.0, num_bins, dtype=np.float64)
        dz = z_ref[1] - z_ref[0]
        p_ref = np.empty(num_bins, dtype=np.float64)
        for i, z in enumerate(z_ref):
            p_r = 1.0 if i == num_bins - 1 else _norm_cdf(float(z) + 0.5 * dz)
            p_l = 0.0 if i == 0 else _norm_cdf(float(z) - 0.5 * dz)
            p_ref[i] = max(p_r - p_l, 0.0)
        p_ref /= float(np.sum(p_ref))

        np.testing.assert_allclose(z_grid, z_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(probs, p_ref, rtol=1e-12, atol=1e-12)

    # Mutating returned arrays must not corrupt cached grid
    z1, p1 = qg._discretized_normal_grid(5, z_max=3.5)
    p1_orig = p1.copy()
    p1[:] = 0.0
    z2, p2 = qg._discretized_normal_grid(5, z_max=3.5)
    np.testing.assert_allclose(p2, p1_orig, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(z2, z1, rtol=0.0, atol=0.0)


def test_lognormal_and_correlated_circuits_exact_probabilities() -> None:
    """Native {RY, CX} state preparation circuits match analytical target distributions."""
    circ, s_grid, probs, z_grid = qg.build_lognormal_circuit(
        100.0, 1.0, 0.05, 0.2, num_qubits=5, z_max=4.0
    )
    sv = np.asarray(statevector(circ), dtype=np.complex128)
    born = np.abs(sv) ** 2
    np.testing.assert_allclose(born, probs, rtol=1e-11, atol=1e-11)
    assert s_grid.shape == z_grid.shape == (32,)

    bp = qg.QuantumBasketPricer(qubits_per_asset=3, z_max=3.5, seed=42)
    corr_circ, z1, z2 = bp.build_correlated_circuit(0.6)
    sv_corr = np.asarray(statevector(corr_circ), dtype=np.complex128)
    born_corr = np.abs(sv_corr) ** 2
    _, p_z1, cond_probs = bp._correlated_bivariate_probs(0.6)
    expected_joint = (p_z1[:, None] * cond_probs).reshape(-1)
    np.testing.assert_allclose(born_corr, expected_joint, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(z1, z2, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("option_type", ["european_call", "european_put", "digital_call"])
def test_quantum_greeks_estimator_accuracy_and_determinism(option_type: str) -> None:
    """QuantumGreeksEstimator matches Black-Scholes analytical price/Greeks and is deterministic."""
    spec = qg.QuantumOptionSpec(
        spot=100.0,
        strike=102.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.22,
        option_type=option_type,
        dividend_yield=0.01,
    )
    est1 = qg.QuantumGreeksEstimator(num_qubits=7, epsilon=0.006, shots_per_round=64, seed=123)
    est2 = qg.QuantumGreeksEstimator(num_qubits=7, epsilon=0.006, shots_per_round=64, seed=123)
    r1 = est1.estimate(spec)
    r2 = est2.estimate(spec)
    assert r1 == r2

    p_bs, d_bs, g_bs, v_bs = _bs_greeks_analytic(
        spec.spot,
        spec.strike,
        spec.maturity,
        spec.rate,
        spec.sigma,
        option_type=option_type,
        dividend_yield=spec.dividend_yield,
    )
    if option_type in ("european_call", "european_put"):
        assert abs(r1.price - p_bs) < 0.75
        assert abs(r1.delta - d_bs) < 0.04
        assert abs(r1.gamma - g_bs) < 0.005
        assert abs(r1.vega - v_bs) < 3.0
    else:
        assert abs(r1.price - p_bs) < 0.04
        assert abs(r1.delta - d_bs) < 0.01


def test_merton_jump_diffusion_analytical_parity() -> None:
    """Vectorized merton_analytical matches scalar Black-Scholes Poisson series to 1e-12."""
    kwargs = dict(
        spot=100.0,
        strike=105.0,
        maturity=1.5,
        rate=0.04,
        sigma=0.18,
        jump_intensity=0.75,
        jump_mean=-0.06,
        jump_std=0.12,
        max_jumps=30,
    )
    for opt in ("european_call", "european_put"):
        val = qg.QuantumJumpDiffusionPricer.merton_analytical(option_type=opt, **kwargs)
        kappa = math.exp(kwargs["jump_mean"] + 0.5 * kwargs["jump_std"] ** 2) - 1.0
        lam_p = kwargs["jump_intensity"] * (1.0 + kappa)
        ref = 0.0
        for m in range(kwargs["max_jumps"] + 1):
            w_m = (
                math.exp(-lam_p * kwargs["maturity"])
                * ((lam_p * kwargs["maturity"]) ** m)
                / math.factorial(m)
            )
            r_m = (
                kwargs["rate"]
                - kwargs["jump_intensity"] * kappa
                + (m * math.log(1.0 + kappa)) / kwargs["maturity"]
            )
            sig_m = math.sqrt(
                kwargs["sigma"] ** 2 + (m * kwargs["jump_std"] ** 2) / kwargs["maturity"]
            )
            ref += w_m * black_scholes_price(
                kwargs["spot"], kwargs["strike"], kwargs["maturity"], r_m, sig_m, opt
            )
        assert math.isclose(val, ref, rel_tol=1e-12, abs_tol=1e-12)


def test_heston_and_sabr_vectorized_parity() -> None:
    """Heston analytical converges to BSM in zero vol-of-vol limit; SABR vec matches scalar."""
    h_val = qg.QuantumHestonPricer.heston_analytical(
        spot=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        v0=0.04,
        kappa=2.0,
        theta=0.04,
        xi=1e-4,
        rho=0.0,
        option_type="european_call",
    )
    bs_val = black_scholes_price(100.0, 100.0, 1.0, 0.05, 0.2, "european_call")
    assert math.isclose(h_val, bs_val, rel_tol=1e-6, abs_tol=1e-6)

    strikes = np.geomspace(0.015, 0.085, 65)
    strikes[32] = 0.04  # exact ATM
    iv_vec = qg.QuantumSABRPricer._sabr_implied_vol_vec(
        forward=0.04, strikes=strikes, maturity=1.5, alpha=0.03, beta=0.5, rho=-0.35, nu=0.45
    )
    iv_sca = np.array(
        [
            qg.QuantumSABRPricer.sabr_implied_vol(
                forward=0.04,
                strike=float(k),
                maturity=1.5,
                alpha=0.03,
                beta=0.5,
                rho=-0.35,
                nu=0.45,
            )
            for k in strikes
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(iv_vec, iv_sca, rtol=1e-12, atol=1e-12)

    c_vec = qg.QuantumSABRPricer._black76_caplet_vec(
        forward=0.04, strikes=strikes, maturity=1.5, rate=0.03, sigmas=iv_vec
    )
    c_sca = np.array(
        [
            qg.QuantumSABRPricer.black76_price(
                forward=0.04,
                strike=float(k),
                maturity=1.5,
                rate=0.03,
                sigma=float(s),
                option_type="caplet",
            )
            for k, s in zip(strikes, iv_sca)
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(c_vec, c_sca, rtol=1e-12, atol=1e-12)


def test_dupire_local_vol_vectorized_and_banded_pde_parity() -> None:
    """Vectorized Dupire local-vol and banded Fokker-Planck solver match scalar/dense references."""
    strikes = 100.0 * np.exp(np.linspace(-0.75, 0.75, 128))
    lv_vec = qg.QuantumDupireLocalVolPricer._dupire_local_vol_vec(
        spot=100.0,
        strikes=strikes,
        rate=0.05,
        div=0.01,
        tau=0.5,
        atm_vol=0.22,
        skew=-0.10,
        smile=0.05,
        term_slope=0.01,
    )
    lv_sca = np.array(
        [
            qg.QuantumDupireLocalVolPricer.dupire_local_vol(
                spot=100.0,
                strike=float(k),
                rate=0.05,
                div=0.01,
                tau=0.5,
                atm_vol=0.22,
                skew=-0.10,
                smile=0.05,
                term_slope=0.01,
            )
            for k in strikes
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(lv_vec, lv_sca, rtol=1e-8, atol=1e-8)

    pricer = qg.QuantumDupireLocalVolPricer(num_price_qubits=5, time_steps=20, seed=42)
    res_flat = pricer.price_option(
        spot=100.0,
        strike=100.0,
        rate=0.05,
        maturity=1.0,
        atm_vol=0.2,
        skew=0.0,
        smile=0.0,
        term_slope=0.0,
        option_type="call",
    )
    assert abs(res_flat.discrete_exact_price - res_flat.black_scholes_atm_price) < 0.25
    assert math.isclose(res_flat.mean_local_vol, 0.2, rel_tol=1e-12, abs_tol=1e-12)


def test_multi_asset_stress_tester_exact_scalar_parity_and_cholesky_cache() -> None:
    """Vectorized stress_test matches scalar BSM loop element-by-element and caches Cholesky."""
    specs = [
        qg.QuantumOptionSpec(
            spot=100.0 + 3.0 * i,
            strike=102.0,
            maturity=0.75 + 0.25 * (i % 3),
            rate=0.04,
            sigma=0.18 + 0.02 * (i % 4),
            option_type=("european_call", "european_put", "digital_call")[i % 3],
            dividend_yield=0.01 * (i % 2),
        )
        for i in range(9)
    ]
    positions = [12.0, -8.0, 40.0, 5.0, -10.0, 25.0, 7.0, -6.0, 30.0]
    corr1 = 0.35 * np.ones((9, 9)) + 0.65 * np.eye(9)
    corr2 = 0.10 * np.ones((9, 9)) + 0.90 * np.eye(9)

    tester = qg.QuantumMultiAssetStressTester(specs, positions)
    rep = tester.stress_test(corr1, n_scenarios=256, seed=77)

    # Scalar reference with identical RNG draws
    n = len(specs)
    chol = np.linalg.cholesky(0.5 * (corr1 + corr1.T) + 1e-10 * np.eye(n))
    base_p = np.empty(n)
    d_ref = np.empty(n)
    g_ref = np.empty(n)
    v_ref = np.empty(n)
    r_ref = np.empty(n)
    for i, sp in enumerate(specs):
        p0, d0, g0, v0, rho0 = tester._bs_price_and_greeks(sp, sp.spot, sp.sigma, sp.rate)
        base_p[i] = p0
        d_ref[i] = d0 * positions[i]
        g_ref[i] = g0 * positions[i]
        v_ref[i] = v0 * positions[i]
        r_ref[i] = rho0 * positions[i]

    rng = np.random.default_rng(77)
    z_spot = rng.standard_normal((256, n)) @ chol.T
    z_vol = -0.6 * z_spot + math.sqrt(1.0 - 0.36) * rng.standard_normal((256, n))
    dr = rng.normal(0.0, 0.005, size=256)
    exact_ref = np.zeros(256)
    taylor_ref = np.zeros(256)
    for s_idx in range(256):
        for i, sp in enumerate(specs):
            ds = sp.spot * (math.exp(0.08 * z_spot[s_idx, i]) - 1.0)
            new_vol = max(sp.sigma + 0.03 * z_vol[s_idx, i], 1e-4)
            eff_dv = new_vol - sp.sigma
            p_new, _, _, _, _ = tester._bs_price_and_greeks(
                sp, sp.spot + ds, new_vol, sp.rate + dr[s_idx]
            )
            exact_ref[s_idx] += positions[i] * (p_new - base_p[i])
            taylor_ref[s_idx] += (
                d_ref[i] * ds
                + 0.5 * g_ref[i] * ds * ds
                + v_ref[i] * eff_dv
                + r_ref[i] * dr[s_idx]
            )

    np.testing.assert_allclose(rep.delta_vector, d_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(rep.gamma_vector, g_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(rep.vega_vector, v_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(rep.rho_vector, r_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(rep.exact_stress_pnl, exact_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(rep.taylor_delta_gamma_vega_pnl, taylor_ref, rtol=1e-10, atol=1e-10)

    # Verify Cholesky cache invalidates when correlation matrix changes
    rep2 = tester.stress_test(corr2, n_scenarios=256, seed=77)
    assert not np.allclose(rep.exact_stress_pnl, rep2.exact_stress_pnl)


def test_multi_asset_basket_pricer_sobol_cv_and_deltas() -> None:
    """Sobol QMC + Geometric CV produces accurate price, high VRF, and exact pathwise Deltas."""
    pricer = qg.MultiAssetBasketPricer()
    d = 6
    spots = np.linspace(95.0, 105.0, d)
    weights = np.full(d, 1.0 / d)
    vols = np.linspace(0.18, 0.28, d)
    corr = 0.45 * np.ones((d, d)) + 0.55 * np.eye(d)

    res_call = pricer.price_arithmetic_basket(
        spots=spots,
        weights=weights,
        vols=vols,
        corr=corr,
        strike=100.0,
        rate=0.05,
        maturity=1.0,
        option_type="call",
        n_paths=4096,
        seed=42,
    )
    res_put = pricer.price_arithmetic_basket(
        spots=spots,
        weights=weights,
        vols=vols,
        corr=corr,
        strike=100.0,
        rate=0.05,
        maturity=1.0,
        option_type="put",
        n_paths=4096,
        seed=42,
    )
    assert res_call.price >= res_call.geometric_control_price - 0.05
    assert res_call.variance_reduction_factor > 20.0
    assert np.all(res_call.deltas > 0.0)
    assert np.all(res_put.deltas < 0.0)
    # Put-call parity on basket: C - P == sum(w_i S_i) - K * exp(-rT)
    fwd_parity = float(np.dot(weights, spots) - 100.0 * math.exp(-0.05))
    assert abs((res_call.price - res_put.price) - fwd_parity) < 0.05


def test_american_and_barrier_pde_solver_accuracy() -> None:
    """Policy-iteration American PDE & banded Barrier PDE satisfy exact financial identities."""
    solver = qg.AmericanBarrierPDESolver(n_space=160, n_time=160)

    put_res = solver.price_american(100.0, 100.0, 0.05, 0.2, 1.0, option_type="put")
    assert put_res.price > put_res.european_price
    assert put_res.early_exercise_premium > 0.3
    assert -1.0 < put_res.delta < 0.0
    assert put_res.gamma > 0.0

    # Non-dividend American Call must equal European Call (no early exercise)
    call_res = solver.price_american(100.0, 100.0, 0.05, 0.2, 1.0, dividend=0.0, option_type="call")
    assert abs(call_res.price - call_res.european_price) < 0.05

    # Down-and-Out Call matches Reiner-Rubinstein closed form
    do_res = solver.price_down_and_out_call(100.0, 100.0, 85.0, 0.05, 0.2, 1.0)
    rr_exact = solver.reiner_rubinstein_down_out_call(100.0, 100.0, 85.0, 0.05, 0.0, 0.2, 1.0)
    assert abs(do_res.price - rr_exact) < 0.1


def test_performance_budgets_single_and_multi_asset() -> None:
    """Optimized Greek, stress-test, Dupire, and PDE workloads stay well within latency budgets."""
    spec = qg.QuantumOptionSpec(
        spot=100.0, strike=105.0, maturity=1.0, rate=0.05, sigma=0.2, option_type="european_call"
    )
    est = qg.QuantumGreeksEstimator(num_qubits=6, seed=42)
    est.estimate(spec)
    t0 = time.perf_counter()
    est.estimate(spec)
    dt_greeks = time.perf_counter() - t0
    assert dt_greeks < 0.15, f"QuantumGreeksEstimator too slow: {dt_greeks:.3f}s"

    specs = [
        qg.QuantumOptionSpec(
            spot=100.0 + i,
            strike=102.0,
            maturity=1.0,
            rate=0.05,
            sigma=0.2 + 0.01 * i,
            option_type=("european_call", "european_put", "digital_call")[i % 3],
        )
        for i in range(12)
    ]
    corr = 0.4 * np.ones((12, 12)) + 0.6 * np.eye(12)
    tester = qg.QuantumMultiAssetStressTester(specs, [10.0 * ((-1) ** i) for i in range(12)])
    tester.stress_test(corr, n_scenarios=2048, seed=42)
    t0 = time.perf_counter()
    tester.stress_test(corr, n_scenarios=2048, seed=42)
    dt_stress = time.perf_counter() - t0
    assert dt_stress < 0.05, f"QuantumMultiAssetStressTester too slow: {dt_stress:.3f}s"

    solver = qg.AmericanBarrierPDESolver(n_space=200, n_time=200)
    solver.price_american(100.0, 100.0, 0.05, 0.2, 1.0, option_type="put")
    t0 = time.perf_counter()
    solver.price_american(100.0, 100.0, 0.05, 0.2, 1.0, option_type="put")
    dt_pde = time.perf_counter() - t0
    assert dt_pde < 0.08, f"AmericanBarrierPDESolver.price_american too slow: {dt_pde:.3f}s"
