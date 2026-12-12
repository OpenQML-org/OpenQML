"""Correctness, numerical equivalence, and performance tests for credit_risk."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.finance.credit_risk import (
    HestonCOSParams,
    HestonCOSPricer,
    Obligor,
    QuantumCreditRiskEstimator,
    QuantumCVAEngine,
    _default_bitstring_losses,
    _discretized_normal_factor,
    _norm_ppf,
    _norm_ppf_vec,
    _vasicek_conditional_probs,
    _vasicek_marginal_default_probs,
    build_vasicek_credit_circuit,
)
from openqml.finance.quantum_risk import QuantumTailRiskEstimator, build_payoff_circuit
from openqml.finance.rough_vol_iqae import IterativeQuantumAmplitudeEstimator, _norm_cdf
from openqml.sim.dense import statevector


def _ref_norm_ppf_bisect(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14:
            break
    return 0.5 * (lo + hi)


def _ref_discretized_normal(n_z: int, z_max: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    num_states = 1 << n_z
    z_grid = np.linspace(-z_max, z_max, num_states, dtype=np.float64)
    dz = z_grid[1] - z_grid[0] if num_states > 1 else 2.0 * z_max
    probs = np.empty(num_states, dtype=np.float64)
    for i, z in enumerate(z_grid):
        left = -math.inf if i == 0 else z - 0.5 * dz
        right = math.inf if i == num_states - 1 else z + 0.5 * dz
        p_r = 1.0 if math.isinf(right) else _norm_cdf(right)
        p_l = 0.0 if math.isinf(left) else _norm_cdf(left)
        probs[i] = max(p_r - p_l, 0.0)
    probs /= float(np.sum(probs))
    return z_grid, probs


def _ref_credit_risk_estimate(
    obligors: list[Obligor],
    *,
    factor_qubits: int,
    z_max: float,
    epsilon: float,
    confidence_alpha: float,
    shots_per_round: int,
    seed: int,
    alpha: float,
) -> dict[str, object]:
    circ = build_vasicek_credit_circuit(obligors, factor_qubits=factor_qubits, z_max=z_max)
    sv = np.asarray(statevector(circ), dtype=np.complex128)
    probs_full = np.abs(sv) ** 2

    n_k = len(obligors)
    n_states_k = 1 << n_k
    probs_default = np.sum(probs_full.reshape(1 << factor_qubits, n_states_k), axis=0)
    probs_default = probs_default / float(np.sum(probs_default))

    lgds = np.array([float(ob.lgd) for ob in obligors], dtype=np.float64)
    total_lgd = float(np.sum(lgds))
    losses = np.zeros(n_states_k, dtype=np.float64)
    bit_matrix = np.zeros((n_states_k, n_k), dtype=np.float64)
    for d in range(n_states_k):
        for k in range(n_k):
            bit = (d >> (n_k - 1 - k)) & 1
            bit_matrix[d, k] = float(bit)
            if bit:
                losses[d] += lgds[k]

    norm_losses = np.clip(losses / total_lgd, 0.0, 1.0)
    el_circ = build_payoff_circuit(probs_default, norm_losses)
    el_iqae = IterativeQuantumAmplitudeEstimator(
        epsilon=epsilon, alpha=confidence_alpha, shots_per_round=shots_per_round, seed=seed
    )
    el_res = el_iqae.estimate(el_circ, objective_qubit=el_circ.num_qubits - 1)
    expected_loss = float(total_lgd * el_res.amplitude)

    tail_est = QuantumTailRiskEstimator(
        epsilon=epsilon,
        confidence_alpha=confidence_alpha,
        shots_per_round=shots_per_round,
        seed=seed + 7919,
    )
    tail_res = tail_est.estimate(losses, probs_default, alpha=alpha)

    var_val = tail_res.var
    strict_tail = losses > var_val + 1e-12
    at_var = np.abs(losses - var_val) <= 1e-12
    p_strict = float(np.sum(probs_default[strict_tail]))
    p_at_var = float(np.sum(probs_default[at_var]))
    rem_mass = max(0.0, (1.0 - alpha) - p_strict)
    boundary_frac = min(1.0, rem_mass / p_at_var) if p_at_var > 1e-15 else 0.0
    tail_weights = np.zeros(n_states_k, dtype=np.float64)
    tail_weights[strict_tail] = 1.0
    tail_weights[at_var] = boundary_frac

    raw_rc: list[float] = []
    for k, ob in enumerate(obligors):
        payoff_k = bit_matrix[:, k] * tail_weights
        if float(np.dot(probs_default, payoff_k)) <= 1e-15:
            raw_rc.append(0.0)
            continue
        rc_circ = build_payoff_circuit(probs_default, payoff_k)
        rc_iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=epsilon,
            alpha=confidence_alpha,
            shots_per_round=shots_per_round,
            seed=seed + 15000 + k * 1009,
        )
        rc_res = rc_iqae.estimate(rc_circ, objective_qubit=rc_circ.num_qubits - 1)
        raw_rc.append(float(ob.lgd) * float(rc_res.amplitude) / (1.0 - alpha))

    return {
        "probs_default": probs_default,
        "losses": losses,
        "expected_loss": expected_loss,
        "var": tail_res.var,
        "cvar": tail_res.cvar,
        "raw_rc": raw_rc,
    }


def _ref_compute_cva(
    heston: HestonCOSParams,
    counterparty_hazard: float,
    own_hazard: float,
    lgd: float,
    wwr_rho: float,
    spot: float,
    strike: float,
    maturity: float,
    n_steps: int,
    n_paths: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    p = heston
    dt = float(maturity) / float(n_steps)
    sqrt_dt = math.sqrt(dt)
    time_grid = np.linspace(dt, float(maturity), n_steps, dtype=np.float64)

    s = np.full(n_paths, float(spot), dtype=np.float64)
    v = np.full(n_paths, float(p.v0), dtype=np.float64)
    z_cum = np.zeros(n_paths, dtype=np.float64)

    epe = np.zeros(n_steps, dtype=np.float64)
    ene = np.zeros(n_steps, dtype=np.float64)
    pfe95 = np.zeros(n_steps, dtype=np.float64)
    wwr_epe = np.zeros(n_steps, dtype=np.float64)
    rho_orth = math.sqrt(max(1.0 - p.rho * p.rho, 0.0))

    for step in range(n_steps):
        t_cur = float(time_grid[step])
        z1 = rng.standard_normal(n_paths)
        z2 = p.rho * z1 + rho_orth * rng.standard_normal(n_paths)
        v_pos = np.maximum(v, 0.0)
        s = s * np.exp((p.r - p.q - 0.5 * v_pos) * dt + np.sqrt(v_pos) * sqrt_dt * z1)
        v = np.maximum(
            v_pos
            + p.kappa * (p.theta - v_pos) * dt
            + p.sigma_v * np.sqrt(v_pos) * sqrt_dt * z2,
            1e-8,
        )
        z_cum += z1 * sqrt_dt
        rem = max(0.0, float(maturity) - t_cur)
        mtm = s * math.exp(-p.q * rem) - float(strike) * math.exp(-p.r * rem)
        pos_exp = np.maximum(mtm, 0.0)
        neg_exp = np.maximum(-mtm, 0.0)
        epe[step] = float(np.mean(pos_exp))
        ene[step] = float(np.mean(neg_exp))
        pfe95[step] = float(np.quantile(pos_exp, 0.95))
        z_std = z_cum / math.sqrt(t_cur)
        wwr_weight = np.exp(wwr_rho * z_std - 0.5 * wwr_rho * wwr_rho)
        wwr_weight /= float(np.mean(wwr_weight))
        wwr_epe[step] = float(np.mean(pos_exp * wwr_weight))

    t_prev = np.concatenate([[0.0], time_grid[:-1]])
    dp_cpty = np.exp(-counterparty_hazard * t_prev) - np.exp(-counterparty_hazard * time_grid)
    dp_own = np.exp(-own_hazard * t_prev) - np.exp(-own_hazard * time_grid)
    disc = np.exp(-p.r * time_grid)
    t_mid = 0.5 * (t_prev + time_grid)
    surv_own = np.exp(-own_hazard * t_mid)
    surv_cpty = np.exp(-counterparty_hazard * t_mid)

    cva_indep = float(lgd * np.sum(disc * epe * dp_cpty))
    cva_wwr = float(lgd * np.sum(disc * wwr_epe * dp_cpty))
    dva = float(lgd * np.sum(disc * ene * dp_own))
    bilateral_cva = float(
        lgd * np.sum(disc * wwr_epe * surv_own * dp_cpty)
        - lgd * np.sum(disc * ene * surv_cpty * dp_own)
    )
    return {
        "unilateral_cva": cva_wwr,
        "dva": dva,
        "bilateral_cva": bilateral_cva,
        "wrong_way_risk_addon": cva_wwr - cva_indep,
        "epe_profile": epe,
        "pfe_95_profile": pfe95,
    }


def test_strict_lazy_imports() -> None:
    code = (
        "import sys; "
        "import openqml, openqml.finance, openqml.finance.credit_risk; "
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Eagerly loaded forbidden modules: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_norm_ppf_scalar_and_vectorized_exact_parity() -> None:
    ps = np.array(
        [
            1e-12,
            1e-8,
            1e-4,
            0.01,
            0.02424,
            0.02425,
            0.02426,
            0.1,
            0.25,
            0.5,
            0.75,
            0.9,
            0.97574,
            0.97575,
            0.97576,
            0.99,
            1.0 - 1e-4,
            1.0 - 1e-8,
            1.0 - 1e-12,
        ],
        dtype=np.float64,
    )
    ref = np.array([_ref_norm_ppf_bisect(float(p)) for p in ps], dtype=np.float64)
    got_scalar = np.array([_norm_ppf(float(p)) for p in ps], dtype=np.float64)
    got_vec = _norm_ppf_vec(ps)

    np.testing.assert_allclose(got_scalar, got_vec, rtol=1e-14, atol=1e-14)
    # Odd symmetry Phi^{-1}(p) == -Phi^{-1}(1 - p) for exact float64 complements
    exact_comp = np.array([0.01, 0.02425, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97575, 0.99])
    np.testing.assert_allclose(
        _norm_ppf_vec(exact_comp), -_norm_ppf_vec(1.0 - exact_comp), rtol=1e-14, atol=1e-14
    )
    # Parity against bisection where _norm_cdf has full precision
    interior = ps <= 1.0 - 1e-4
    np.testing.assert_allclose(got_scalar[interior], ref[interior], rtol=1e-12, atol=1e-12)
    # Round-trip Phi(Phi^{-1}(p)) == p to full double precision
    roundtrip = np.array([_norm_cdf(float(x)) for x in got_vec], dtype=np.float64)
    np.testing.assert_allclose(roundtrip, ps, rtol=1e-14, atol=1e-15)

    for bad in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValidationError):
            _norm_ppf(bad)


@pytest.mark.parametrize("n_z", [1, 2, 3, 4, 5, 6])
def test_discretized_normal_factor_exact_parity(n_z: int) -> None:
    z_ref, p_ref = _ref_discretized_normal(n_z, z_max=3.2)
    z_got, p_got = _discretized_normal_factor(n_z, z_max=3.2)
    np.testing.assert_allclose(z_got, z_ref, atol=1e-15)
    np.testing.assert_allclose(p_got, p_ref, atol=1e-14)
    assert abs(float(np.sum(p_got)) - 1.0) < 1e-14


@pytest.mark.parametrize("n_z,n_k", [(2, 3), (3, 5), (4, 6)])
def test_vasicek_marginal_default_probs_match_statevector(n_z: int, n_k: int) -> None:
    obligors = [
        Obligor(f"O_{i}", pd0=0.03 + 0.02 * i, lgd=1.0 + 0.7 * i, rho=0.10 + 0.08 * i)
        for i in range(n_k)
    ]
    circ = build_vasicek_credit_circuit(obligors, factor_qubits=n_z, z_max=3.0)
    sv = np.asarray(statevector(circ), dtype=np.complex128)
    probs_ref = np.sum((np.abs(sv) ** 2).reshape(1 << n_z, 1 << n_k), axis=0)
    probs_ref /= float(np.sum(probs_ref))

    z_grid, p_z = _discretized_normal_factor(n_z, z_max=3.0)
    cond_probs = _vasicek_conditional_probs(obligors, z_grid)
    probs_fast = _vasicek_marginal_default_probs(p_z, cond_probs)

    np.testing.assert_allclose(probs_fast, probs_ref, atol=1e-13)

    lgds = np.array([ob.lgd for ob in obligors], dtype=np.float64)
    losses_fast = _default_bitstring_losses(lgds)
    losses_ref = np.array(
        [
            sum(lgds[k] for k in range(n_k) if (d >> (n_k - 1 - k)) & 1)
            for d in range(1 << n_k)
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(losses_fast, losses_ref, atol=1e-15)


@pytest.mark.parametrize("alpha", [0.85, 0.90, 0.95])
def test_quantum_credit_risk_estimator_exact_equivalence(alpha: float) -> None:
    obligors = [
        Obligor("Alpha", pd0=0.04, lgd=2.0, rho=0.20),
        Obligor("Beta", pd0=0.08, lgd=3.5, rho=0.30),
        Obligor("Gamma", pd0=0.12, lgd=1.5, rho=0.15),
        Obligor("Delta", pd0=0.06, lgd=4.0, rho=0.25),
        Obligor("Epsilon", pd0=0.15, lgd=2.5, rho=0.00),
    ]
    est = QuantumCreditRiskEstimator(
        factor_qubits=3, z_max=3.0, epsilon=0.02, confidence_alpha=0.05, shots_per_round=32, seed=42
    )
    res = est.estimate(obligors, alpha=alpha)
    ref = _ref_credit_risk_estimate(
        obligors,
        factor_qubits=3,
        z_max=3.0,
        epsilon=0.02,
        confidence_alpha=0.05,
        shots_per_round=32,
        seed=42,
        alpha=alpha,
    )

    assert abs(res.expected_loss - float(ref["expected_loss"])) < 1e-10
    assert abs(res.var - float(ref["var"])) < 1e-10
    assert abs(res.cvar - float(ref["cvar"])) < 1e-10
    assert res.num_qubits == 3 + len(obligors)
    assert res.factor_qubits == 3
    assert abs(sum(res.euler_risk_contributions.values()) - res.cvar) < 1e-10
    for ob in obligors:
        rc = res.euler_risk_contributions[ob.name]
        assert -1e-12 <= rc <= ob.lgd + 1e-12


def test_heston_cos_pricer_cache_and_accuracy() -> None:
    hp = HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.35, rho=-0.65, r=0.03, q=0.01)
    pricer_cached = HestonCOSPricer(hp, n_terms=128)
    strikes = [60.0, 80.0, 95.0, 100.0, 105.0, 120.0, 150.0]

    for T in (0.25, 1.0, 2.5):
        disc_r = math.exp(-hp.r * T)
        disc_q = math.exp(-hp.q * T)
        for K in strikes:
            fresh = HestonCOSPricer(hp, n_terms=128)
            qc = pricer_cached.price(100.0, K, T, "call")
            qp = pricer_cached.price(100.0, K, T, "put")
            qc_fresh = fresh.price(100.0, K, T, "call")
            qp_fresh = fresh.price(100.0, K, T, "put")

            assert abs(qc.price - qc_fresh.price) < 1e-13
            assert abs(qc.delta - qc_fresh.delta) < 1e-13
            assert abs(qc.gamma - qc_fresh.gamma) < 1e-13
            assert abs(qc.vega - qc_fresh.vega) < 1e-13
            assert abs(qp.price - qp_fresh.price) < 1e-13
            # Put-call parity
            assert abs((qc.price - qp.price) - (100.0 * disc_q - K * disc_r)) < 1e-12
            assert abs((qc.delta - qp.delta) - disc_q) < 1e-12

    # Deterministic variance limit (sigma_v = 0)
    hp_det = HestonCOSParams(v0=0.04, kappa=1.2, theta=0.04, sigma_v=0.0, rho=-0.5, r=0.02, q=0.0)
    q_det = HestonCOSPricer(hp_det, n_terms=128).price(100.0, 100.0, 1.0, "call")
    assert q_det.price > 0.0 and 0.0 < q_det.delta < 1.0 and q_det.gamma > 0.0 and q_det.vega > 0.0


def test_quantum_cva_engine_exact_equivalence() -> None:
    hp = HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=0.01)
    eng = QuantumCVAEngine(hp, counterparty_hazard=0.025, own_hazard=0.010, lgd=0.60, wwr_rho=0.35)
    got = eng.compute_cva(100.0, 100.0, 2.0, n_steps=12, n_paths=3000, seed=123)
    ref = _ref_compute_cva(hp, 0.025, 0.010, 0.60, 0.35, 100.0, 100.0, 2.0, 12, 3000, 123)

    assert abs(got.unilateral_cva - float(ref["unilateral_cva"])) < 1e-12
    assert abs(got.dva - float(ref["dva"])) < 1e-12
    assert abs(got.bilateral_cva - float(ref["bilateral_cva"])) < 1e-12
    assert abs(got.wrong_way_risk_addon - float(ref["wrong_way_risk_addon"])) < 1e-12
    np.testing.assert_allclose(got.epe_profile, ref["epe_profile"], atol=1e-12)
    np.testing.assert_allclose(got.pfe_95_profile, ref["pfe_95_profile"], atol=1e-12)


def test_credit_risk_performance_budgets() -> None:
    # 1. 12-qubit Vasicek credit risk estimation (K=8, n_z=4) should stay well under 250 ms
    obs_8 = [
        Obligor(f"Corp_{i}", pd0=0.02 + 0.015 * i, lgd=1.0 + 0.5 * i, rho=0.15 + 0.04 * i)
        for i in range(8)
    ]
    est = QuantumCreditRiskEstimator(factor_qubits=4, epsilon=0.02, shots_per_round=32, seed=42)
    est.estimate(obs_8, alpha=0.95)  # warmup
    t0 = time.perf_counter()
    res = est.estimate(obs_8, alpha=0.95)
    dt_credit = time.perf_counter() - t0
    assert res.num_qubits == 12
    assert dt_credit < 0.25, f"12-qubit credit risk estimate took {dt_credit:.3f}s"

    # 2. Heston COS 100-strike chain should stay well under 150 ms
    hp = HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=0.01)
    pricer = HestonCOSPricer(hp, n_terms=128)
    strikes = np.linspace(60.0, 140.0, 100)
    pricer.price(100.0, 100.0, 1.0, "call")  # warmup
    t0 = time.perf_counter()
    quotes = [pricer.price(100.0, float(k), 1.0, "call") for k in strikes]
    dt_cos = time.perf_counter() - t0
    assert len(quotes) == 100
    assert dt_cos < 0.15, f"100-strike Heston COS took {dt_cos:.3f}s"
