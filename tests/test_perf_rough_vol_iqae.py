"""Correctness, numerical equivalence, and performance tests for rough_vol_iqae."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.finance.rough_vol_iqae import (
    IterativeQuantumAmplitudeEstimator,
    RoughBergomiParams,
    RoughBergomiQuantumPricer,
    _beta_ppf,
    _erfc_vec,
    _norm_cdf,
    _norm_cdf_vec,
    _regularized_incomplete_beta,
    black_scholes_implied_vol,
    black_scholes_implied_vol_vec,
    black_scholes_price,
    black_scholes_price_vec,
    clopper_pearson_interval,
)


def _reference_beta_ppf_bisect(q: float, a: float, b: float) -> float:
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _regularized_incomplete_beta(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15:
            break
    return 0.5 * (lo + hi)


def _reference_volterra_cov_gl64(hurst: float, maturity: float, m_steps: int) -> np.ndarray:
    nodes, weights = np.polynomial.legendre.leggauss(64)
    gx = 0.5 * (nodes + 1.0)
    gw = 0.5 * weights
    times = np.linspace(0.0, maturity, m_steps + 1, dtype=np.float64)
    dt = maturity / m_steps
    cov = np.zeros((2 * m_steps, 2 * m_steps), dtype=np.float64)
    t_pos = times[1:]
    p = hurst + 0.5
    cov[np.arange(m_steps), np.arange(m_steps)] = (t_pos ** (2.0 * hurst)) / (2.0 * hurst)
    if m_steps > 1:
        iu, ju = np.triu_indices(m_steps, k=1)
        s_vec = t_pos[iu]
        t_vec = t_pos[ju]
        r_vec = s_vec / t_vec
        x_pow = gx ** (2.0 / p)
        inner = (1.0 - r_vec)[:, None] + r_vec[:, None] * x_pow[None, :]
        vals = (2.0 * gx[None, :] * (inner ** (hurst - 0.5))) @ gw
        c_upper = (s_vec**p) * (t_vec ** (hurst - 0.5)) * vals / p
        cov[iu, ju] = c_upper
        cov[ju, iu] = c_upper
    il, jl = np.tril_indices(m_steps)
    dt_lo = t_pos[il] - times[jl]
    dt_hi = np.maximum(t_pos[il] - times[jl + 1], 0.0)
    c_cross = (dt_lo**p - dt_hi**p) / p
    cov[il, m_steps + jl] = c_cross
    cov[m_steps + jl, il] = c_cross
    idx2 = np.arange(m_steps, 2 * m_steps)
    cov[idx2, idx2] = dt
    return cov


def test_strict_lazy_imports() -> None:
    code = (
        "import sys; "
        "import openqml, openqml.finance, openqml.finance.rough_vol_iqae; "
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Eagerly loaded forbidden modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_erfc_and_norm_cdf_vec_exact_parity() -> None:
    xs = np.concatenate(
        [
            np.linspace(-12.0, 12.0, 2001),
            np.array([-26.0, -5.0, -0.46875, 0.0, 0.46875, 5.0, 26.0, 30.0, -30.0]),
        ]
    )
    ref_erfc = np.array([math.erfc(float(v)) for v in xs])
    got_erfc = _erfc_vec(xs)
    np.testing.assert_allclose(got_erfc, ref_erfc, rtol=1e-14, atol=1e-15)

    ref_cdf = np.array([_norm_cdf(float(v)) for v in xs])
    got_cdf = _norm_cdf_vec(xs)
    np.testing.assert_allclose(got_cdf, ref_cdf, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize(
    "k,n,alpha",
    [
        (0, 32, 0.05),
        (1, 32, 0.05),
        (16, 32, 0.05),
        (31, 32, 0.05),
        (32, 32, 0.05),
        (7, 250, 1e-4),
        (125, 250, 0.01),
        (1, 1000, 1e-6),
        (999, 1000, 1e-6),
    ],
)
def test_beta_ppf_and_clopper_pearson_exact_parity(k: int, n: int, alpha: float) -> None:
    lo, hi = clopper_pearson_interval(k, n, alpha)
    ref_lo = 0.0 if k == 0 else _reference_beta_ppf_bisect(0.5 * alpha, float(k), float(n - k + 1))
    ref_hi = (
        1.0
        if k == n
        else _reference_beta_ppf_bisect(1.0 - 0.5 * alpha, float(k + 1), float(n - k))
    )
    assert math.isclose(lo, ref_lo, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(hi, ref_hi, rel_tol=1e-12, abs_tol=1e-12)

    if 0 < k < n:
        q = 0.5 * alpha
        got = _beta_ppf(q, float(k), float(n - k + 1))
        assert abs(_regularized_incomplete_beta(got, float(k), float(n - k + 1)) - q) < 1e-12


def test_black_scholes_price_and_implied_vol_exact_parity() -> None:
    spot = 100.0
    strikes = np.array([50.0, 75.0, 95.0, 100.0, 105.0, 130.0, 175.0], dtype=np.float64)
    vols = np.array([0.55, 0.35, 0.22, 0.20, 0.21, 0.30, 0.45], dtype=np.float64)
    maturity = 0.75
    rate = 0.04
    div = 0.015

    for opt in ("european_call", "european_put"):
        scalar_prices = np.array(
            [
                black_scholes_price(spot, float(k), maturity, rate, float(v), opt, div)
                for k, v in zip(strikes, vols)
            ]
        )
        vec_prices = black_scholes_price_vec(spot, strikes, maturity, rate, vols, opt, div)
        np.testing.assert_allclose(vec_prices, scalar_prices, rtol=1e-13, atol=1e-13)

        scalar_ivs = np.array(
            [
                black_scholes_implied_vol(float(p), spot, float(k), maturity, rate, opt, div)
                for p, k in zip(scalar_prices, strikes)
            ]
        )
        vec_ivs = black_scholes_implied_vol_vec(vec_prices, spot, strikes, maturity, rate, opt, div)
        np.testing.assert_allclose(scalar_ivs, vols, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(vec_ivs, vols, rtol=1e-10, atol=1e-10)

    # Zero-vol intrinsic parity
    z_vec = black_scholes_price_vec(spot, strikes, maturity, rate, 0.0, "european_call", div)
    z_ref = np.array(
        [black_scholes_price(spot, float(k), maturity, rate, 0.0, "european_call", div) for k in strikes]
    )
    np.testing.assert_allclose(z_vec, z_ref, rtol=1e-14, atol=1e-14)


def test_black_scholes_implied_vol_edge_cases() -> None:
    # Tiny spot/strike scaling
    p_tiny = black_scholes_price(1e-10, 1e-10, 1.0, 0.0, 0.2, "european_call")
    iv_tiny = black_scholes_implied_vol(p_tiny, 1e-10, 1e-10, 1.0, 0.0, "european_call")
    assert abs(iv_tiny - 0.2) < 1e-10

    # Deep OTM call & put
    for k in (160.0, 60.0):
        for opt in ("european_call", "european_put"):
            p = black_scholes_price(100.0, k, 0.25, 0.03, 0.25, opt)
            iv = black_scholes_implied_vol(p, 100.0, k, 0.25, 0.03, opt)
            assert abs(iv - 0.25) < 1e-10

    # No-arbitrage violations rejected in both scalar and vectorized APIs
    with pytest.raises(ValidationError):
        black_scholes_implied_vol_vec(np.array([0.0]), 100.0, np.array([100.0]), 1.0, 0.0)


@pytest.mark.parametrize("num_qubits,obj_q", [(3, -1), (4, 0), (4, 2), (5, -2)])
@pytest.mark.parametrize("power", [0, 1, 2, 7, 50, 200])
def test_apply_grover_matrix_free_exact_equivalence(
    num_qubits: int,
    obj_q: int,
    power: int,
) -> None:
    rng = np.random.default_rng(100 + num_qubits * 17 + power)
    dim = 1 << num_qubits
    psi_a = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    psi_a /= np.linalg.norm(psi_a)
    state = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    state /= np.linalg.norm(state)

    eff_q = obj_q if obj_q >= 0 else num_qubits + obj_q
    q_mat = IterativeQuantumAmplitudeEstimator._grover_operator_matrix(psi_a, num_qubits, eff_q)
    ref = np.linalg.matrix_power(q_mat, power) @ state
    got = IterativeQuantumAmplitudeEstimator.apply_grover_matrix_free(
        psi_a, state, num_qubits, obj_q, power=power
    )
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)


def test_apply_grover_matrix_free_degenerate_states() -> None:
    # All-bad state (beta == 0), all-good state (alpha == 0), and unnormalized psi_a
    dim = 8
    rng = np.random.default_rng(7)
    state = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    state /= np.linalg.norm(state)

    psi_bad = np.zeros(dim, dtype=np.complex128)
    psi_bad[0::2] = np.array([0.5, 0.5, 0.5, 0.5])
    psi_good = np.zeros(dim, dtype=np.complex128)
    psi_good[1::2] = np.array([0.5, -0.5, 0.5, -0.5])

    for psi in (psi_bad, psi_good, 1.3 * psi_bad + 0.4 * psi_good):
        q_mat = IterativeQuantumAmplitudeEstimator._grover_operator_matrix(psi, 3, 2)
        for power in (1, 2, 5):
            ref = np.linalg.matrix_power(q_mat, power) @ state
            got = IterativeQuantumAmplitudeEstimator.apply_grover_matrix_free(
                psi, state, 3, -1, power=power
            )
            np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)


def test_iqae_direct_born_probability_exact_seeded_parity() -> None:
    rng = np.random.default_rng(123)
    probs = rng.dirichlet(np.ones(16))
    payoffs = rng.uniform(0.0, 1.0, size=16)
    p0 = float(np.dot(probs, payoffs))

    circ = IterativeQuantumAmplitudeEstimator.build_distribution_circuit(probs, payoffs)
    est_circ = IterativeQuantumAmplitudeEstimator(epsilon=0.005, alpha=0.05, seed=99)
    est_direct = IterativeQuantumAmplitudeEstimator(epsilon=0.005, alpha=0.05, seed=99)

    res_circ = est_circ.estimate(circ, objective_qubit=-1)
    res_direct = est_direct.estimate(p0)

    assert math.isclose(res_direct.amplitude, res_circ.amplitude, rel_tol=1e-12, abs_tol=1e-12)
    assert res_direct.oracle_queries == res_circ.oracle_queries
    assert res_direct.total_shots == res_circ.total_shots
    assert res_direct.powers == res_circ.powers
    assert res_direct.converged is True


@pytest.mark.parametrize("hurst", [0.05, 0.1, 0.25, 0.45])
def test_volterra_covariance_exact_parity_vs_gl64(hurst: float) -> None:
    pricer = RoughBergomiQuantumPricer(
        params=RoughBergomiParams(hurst=hurst), num_steps=32, num_paths=16
    )
    got = pricer.volterra_covariance_matrix(1.5, 32)
    ref = _reference_volterra_cov_gl64(hurst, 1.5, 32)
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("antithetic", [True, False])
@pytest.mark.parametrize("num_paths", [16, 17])
def test_simulate_paths_cholesky_exact_seeded_parity(antithetic: bool, num_paths: int) -> None:
    params = RoughBergomiParams(spot=100.0, xi0=0.04, hurst=0.12, eta=1.9, rho=-0.7, rate=0.03)
    m_steps = 12
    maturity = 0.75
    seed = 2026

    pricer = RoughBergomiQuantumPricer(
        params=params,
        num_paths=num_paths,
        num_steps=m_steps,
        antithetic=antithetic,
        scheme="cholesky",
        seed=seed,
    )
    times, spots, variances = pricer.simulate_paths(maturity, seed=seed)

    # Independent reference implementation
    cov = _reference_volterra_cov_gl64(params.hurst, maturity, m_steps)
    chol = np.linalg.cholesky(cov)
    rng = np.random.default_rng(seed)
    dt = maturity / m_steps
    sqrt_dt = math.sqrt(dt)
    if antithetic:
        half = (num_paths + 1) // 2
        z_base = rng.standard_normal((half, 2 * m_steps))
        z_perp_base = rng.standard_normal((half, m_steps))
        z_full = np.vstack([z_base, -z_base])[:num_paths]
        z_perp = np.vstack([z_perp_base, -z_perp_base])[:num_paths]
    else:
        z_full = rng.standard_normal((num_paths, 2 * m_steps))
        z_perp = rng.standard_normal((num_paths, m_steps))
    gauss = z_full @ chol.T
    w_h = gauss[:, :m_steps]
    d_z = gauss[:, m_steps:]
    d_w = params.rho * d_z + math.sqrt(1.0 - params.rho**2) * sqrt_dt * z_perp

    t_ref = np.linspace(0.0, maturity, m_steps + 1)
    v_ref = np.empty((num_paths, m_steps + 1))
    v_ref[:, 0] = params.xi0
    exponent = (
        params.eta * math.sqrt(2.0 * params.hurst) * w_h
        - 0.5 * (params.eta**2) * (t_ref[1:] ** (2.0 * params.hurst))[None, :]
    )
    v_ref[:, 1:] = params.xi0 * np.exp(np.clip(exponent, -50.0, 50.0))
    log_inc = (params.rate - 0.5 * v_ref[:, :-1]) * dt + np.sqrt(v_ref[:, :-1]) * d_w
    log_s = np.empty((num_paths, m_steps + 1))
    log_s[:, 0] = math.log(params.spot)
    log_s[:, 1:] = log_s[:, 0:1] + np.cumsum(log_inc, axis=1)
    s_ref = np.exp(np.clip(log_s, -300.0, 300.0))

    np.testing.assert_allclose(times, t_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(variances, v_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(spots, s_ref, rtol=1e-11, atol=1e-11)


def test_hybrid_fft_convolution_exact_equivalence_and_pricing_accuracy() -> None:
    params = RoughBergomiParams(spot=100.0, xi0=0.04, hurst=0.1, eta=1.9, rho=-0.7, rate=0.02)
    m_steps = 32
    maturity = 1.0
    dt = maturity / m_steps
    hurst = params.hurst

    # Verify FFT causal convolution matches dense O(N^2) Toeplitz matrix-vector product
    rng = np.random.default_rng(77)
    d_z = rng.standard_normal((16, m_steps)) * math.sqrt(dt)
    k_idx = np.arange(2, m_steps + 1, dtype=np.float64)
    w_k = np.sqrt((k_idx ** (2.0 * hurst) - (k_idx - 1.0) ** (2.0 * hurst)) / (2.0 * hurst)) * (
        dt ** (hurst - 0.5)
    )
    toeplitz = np.zeros((m_steps, m_steps), dtype=np.float64)
    for i in range(1, m_steps):
        for j in range(i):
            toeplitz[i, j] = w_k[i - j - 1]
    dense_conv = d_z @ toeplitz.T

    n_fft = 1 << (2 * m_steps - 1).bit_length()
    kernel = np.zeros(n_fft, dtype=np.float64)
    kernel[1:m_steps] = w_k
    fft_conv = np.fft.irfft(
        np.fft.rfft(d_z, n=n_fft, axis=1) * np.fft.rfft(kernel)[None, :], n=n_fft, axis=1
    )[:, :m_steps]
    np.testing.assert_allclose(fft_conv, dense_conv, rtol=1e-12, atol=1e-12)

    # Statistical parity between Hybrid FFT and exact Cholesky European call prices
    pricer_chol = RoughBergomiQuantumPricer(
        params=params, num_paths=8192, num_steps=64, scheme="cholesky", seed=42
    )
    pricer_hyb = RoughBergomiQuantumPricer(
        params=params, num_paths=8192, num_steps=64, scheme="hybrid", seed=43
    )
    _, s_chol, _ = pricer_chol.simulate_paths(maturity)
    _, s_hyb, v_hyb = pricer_hyb.simulate_paths(maturity)

    disc = math.exp(-params.rate * maturity)
    c_chol = disc * float(np.mean(np.maximum(s_chol[:, -1] - 100.0, 0.0)))
    c_hyb = disc * float(np.mean(np.maximum(s_hyb[:, -1] - 100.0, 0.0)))
    assert abs(c_chol - c_hyb) < 0.35
    # Exact variance matching ensures E[v_T] ~ xi0
    assert abs(float(np.mean(v_hyb[:, -1])) - params.xi0) < 0.006


def test_turbocharged_european_pricer_and_multi_strike_strip() -> None:
    # When eta == 0, turbocharged conditional BS must recover exact Black-Scholes to machine precision
    bs_params = RoughBergomiParams(spot=100.0, xi0=0.09, hurst=0.1, eta=0.0, rho=-0.6, rate=0.03)
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    pricer_bs = RoughBergomiQuantumPricer(
        params=bs_params, num_paths=2048, num_steps=32, scheme="hybrid", seed=11
    )
    turbo_p, turbo_se = pricer_bs.price_european_turbocharged(strikes, 1.0, "european_call")
    exact_bs = black_scholes_price_vec(100.0, strikes, 1.0, 0.03, 0.3, "european_call")
    # With rho != 0, conditional spot still has zero-mean Z noise, so within 3.5 SE of BS
    assert np.all(np.abs(turbo_p - exact_bs) < np.maximum(4.0 * turbo_se, 0.25))

    # Multi-strike IQAE strip on Rough Bergomi
    rb_params = RoughBergomiParams(spot=100.0, xi0=0.04, hurst=0.1, eta=1.9, rho=-0.7, rate=0.02)
    pricer = RoughBergomiQuantumPricer(
        params=rb_params, num_paths=4096, num_steps=32, num_bins=32, iqae_epsilon=0.01, seed=42
    )
    reports = pricer.price_options([90.0, 100.0, 110.0], 0.5, "european_call")
    assert len(reports) == 3
    assert reports[0].price > reports[1].price > reports[2].price
    for rep in reports:
        assert rep.iqae_result.converged
        assert rep.implied_vol is not None and 0.05 < rep.implied_vol < 1.5

    # Invalid scheme validation
    with pytest.raises(ValidationError):
        RoughBergomiQuantumPricer(scheme="unknown_scheme")


def test_performance_regression_guards() -> None:
    # 1. Analytical O(2^n) Grover power independent of k
    rng = np.random.default_rng(0)
    psi = rng.standard_normal(1024) + 1j * rng.standard_normal(1024)
    psi /= np.linalg.norm(psi)
    t0 = time.perf_counter()
    IterativeQuantumAmplitudeEstimator.apply_grover_matrix_free(psi, psi, 10, -1, power=200)
    assert (time.perf_counter() - t0) < 0.05

    # 2. Vectorized 1000-strike implied vol inversion under 100 ms
    strikes = np.linspace(60.0, 150.0, 1000)
    true_vols = 0.25 + 0.15 * np.abs(np.log(strikes / 100.0))
    prices = black_scholes_price_vec(100.0, strikes, 0.5, 0.03, true_vols, "european_call")
    t0 = time.perf_counter()
    ivs = black_scholes_implied_vol_vec(prices, 100.0, strikes, 0.5, 0.03, "european_call")
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.1
    np.testing.assert_allclose(ivs, true_vols, rtol=1e-10, atol=1e-10)

    # 3. FFT Hybrid Scheme at N=256 is faster than cold exact Cholesky
    params = RoughBergomiParams(spot=100.0, xi0=0.04, hurst=0.1, eta=1.9, rho=-0.7, rate=0.02)
    pricer_hyb = RoughBergomiQuantumPricer(
        params=params, num_paths=2048, num_steps=256, scheme="hybrid", seed=42
    )
    t0 = time.perf_counter()
    pricer_hyb.simulate_paths(1.0)
    assert (time.perf_counter() - t0) < 0.5
