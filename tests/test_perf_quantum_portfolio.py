"""Correctness and performance tests for openqml.finance.quantum_portfolio."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.finance.quantum import CardinalityProblem
from openqml.finance.quantum_portfolio import (
    HierarchicalRiskParityAllocator,
    QuantumBifurcationQUBOSolver,
    QuantumBlackLittermanAllocator,
    QuantumOptimalExecutionPlanner,
    RecursiveQAOAPlan,
    WarmStartCVaRQAOAPlan,
    _ising_cost_diagonal_vec,
    _project_capped_simplex,
    _qubo_energies_msb,
    _weighted_cvar_partition,
    fast_ising_cost_diagonal,
    fast_qaoa_ising_expectation,
    fast_qaoa_ising_value_and_grad,
    optimize_cardinality_portfolio,
    warm_start_relaxation,
)
from openqml.sim.dense import statevector


def _ref_ising_diagonal_lsb(J: np.ndarray, h: np.ndarray | None, offset: float = 0.0) -> np.ndarray:
    n = J.shape[0]
    j_sym = 0.5 * (J + J.T)
    np.fill_diagonal(j_sym, 0.0)
    h_vec = np.zeros(n, dtype=np.float64) if h is None else np.asarray(h, dtype=np.float64)
    z = np.arange(1 << n, dtype=np.int64)
    s = 1.0 - 2.0 * (((z[:, None] >> np.arange(n)) & 1).astype(np.float64))
    out = float(offset) + s @ h_vec
    for i in range(n):
        for j in range(i + 1, n):
            if j_sym[i, j] != 0.0:
                out += j_sym[i, j] * s[:, i] * s[:, j]
    return out


def _ref_weighted_cvar_sort(energies: np.ndarray, probs: np.ndarray, alpha: float) -> float:
    order = np.argsort(energies)
    sc = energies[order]
    sp = probs[order]
    cum_p = np.cumsum(sp)
    cutoff = int(np.searchsorted(cum_p, alpha))
    w_tail = sp[: cutoff + 1].copy()
    if cutoff < sc.size and cum_p[cutoff] > alpha:
        w_tail[-1] -= cum_p[cutoff] - alpha
    return float(np.dot(w_tail, sc[: cutoff + 1]) / alpha)


def _ref_capped_simplex(v: np.ndarray, k: float) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = v.shape[0]
    if k <= 0.0:
        return np.zeros(n, dtype=np.float64)
    if k >= n:
        return np.ones(n, dtype=np.float64)
    kinks = np.unique(np.concatenate([v, v - 1.0]))
    left, right = 0, len(kinks) - 1
    while right - left > 1:
        mid = (left + right) // 2
        if float(np.sum(np.clip(v - kinks[mid], 0.0, 1.0))) > k:
            left = mid
        else:
            right = mid
    nu_lo, nu_hi = float(kinks[left]), float(kinks[right])
    s_lo = float(np.sum(np.clip(v - nu_lo, 0.0, 1.0)))
    s_hi = float(np.sum(np.clip(v - nu_hi, 0.0, 1.0)))
    nu = (
        0.5 * (nu_lo + nu_hi)
        if abs(s_lo - s_hi) <= 1e-15
        else nu_lo + ((s_lo - k) / (s_lo - s_hi)) * (nu_hi - nu_lo)
    )
    return np.clip(v - nu, 0.0, 1.0)


def _ref_black_litterman_posterior(
    cov: np.ndarray,
    w_mkt: np.ndarray,
    risk_aversion: float,
    tau: float,
    P: np.ndarray,
    Q: np.ndarray,
    omega: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n = cov.shape[0]
    cov_reg = 0.5 * (cov + cov.T) + 1e-10 * np.eye(n)
    w = w_mkt / float(np.sum(w_mkt))
    pi = risk_aversion * (cov_reg @ w)
    tau_cov = tau * cov_reg
    eye_n = np.eye(n, dtype=np.float64)
    inv_tau_cov = np.linalg.solve(tau_cov, eye_n)
    inv_omega_p = np.linalg.solve(omega, P)
    inv_omega_q = np.linalg.solve(omega, Q)
    post_prec = inv_tau_cov + P.T @ inv_omega_p
    rhs = np.linalg.solve(tau_cov, pi) + P.T @ inv_omega_q
    mu_bl = np.linalg.solve(post_prec, rhs)
    post_cov_mean = np.linalg.solve(post_prec, eye_n)
    cov_bl = 0.5 * ((cov_reg + post_cov_mean) + (cov_reg + post_cov_mean).T)
    return mu_bl, cov_bl


def test_lazy_imports_exclude_heavy_ml_frameworks() -> None:
    code = (
        "import sys, openqml, openqml.finance, openqml.finance.quantum_portfolio; "
        "forbidden = ['torch', 'triton', 'jax', 'flax', 'optax']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Unexpectedly imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("n", [1, 2, 5, 10, 12])
def test_fast_ising_cost_diagonal_exact_equivalence(n: int) -> None:
    rng = np.random.default_rng(100 + n)
    J = rng.normal(0.0, 0.7, (n, n))
    h = rng.normal(0.0, 0.5, n)
    offset = -0.375

    got = fast_ising_cost_diagonal(J, h, offset=offset)
    ref = _ref_ising_diagonal_lsb(J, h, offset=offset)
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)

    got_no_h = fast_ising_cost_diagonal(J, None, offset=0.5)
    ref_no_h = _ref_ising_diagonal_lsb(J, None, offset=0.5)
    np.testing.assert_allclose(got_no_h, ref_no_h, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("n", [1, 4, 9])
def test_qubo_and_msb_ising_diagonals_exact_equivalence(n: int) -> None:
    rng = np.random.default_rng(200 + n)
    Q = rng.normal(0.0, 0.5, (n, n))
    b = rng.normal(0.0, 0.4, n)
    offset = 1.125

    states = ((np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.float64)
    ref_qubo = np.einsum("si,ij,sj->s", states, Q, states) + states @ b + offset
    got_qubo = _qubo_energies_msb(Q, b, offset)
    np.testing.assert_allclose(got_qubo, ref_qubo, rtol=1e-10, atol=1e-10)

    J = 0.5 * (Q + Q.T)
    np.fill_diagonal(J, 0.0)
    spins = 1.0 - 2.0 * states
    ref_ising = offset + spins @ b + 0.5 * np.einsum("si,ij,sj->s", spins, J, spins)
    got_ising = _ising_cost_diagonal_vec(b, J, offset, lsb=False)
    np.testing.assert_allclose(got_ising, ref_ising, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("alpha", [0.05, 0.15, 0.25, 0.5, 0.99])
def test_weighted_cvar_partition_matches_sort(alpha: float) -> None:
    rng = np.random.default_rng(300 + int(alpha * 1000))
    energies = rng.normal(0.0, 2.0, 1 << 13)
    probs = rng.exponential(1.0, 1 << 13)
    probs /= probs.sum()

    got = _weighted_cvar_partition(energies, probs, alpha)
    ref = _ref_weighted_cvar_sort(energies, probs, alpha)
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)

    # Degenerate discrete energies with heavy ties
    tied = rng.integers(-4, 5, size=2048).astype(np.float64)
    p_tied = rng.uniform(0.1, 1.0, 2048)
    p_tied /= p_tied.sum()
    np.testing.assert_allclose(
        _weighted_cvar_partition(tied, p_tied, alpha),
        _ref_weighted_cvar_sort(tied, p_tied, alpha),
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize("mixer", ["warm_start", "xy"])
def test_warm_start_cvar_qaoa_matches_circuit_statevector(mixer: str) -> None:
    rng = np.random.default_rng(401 if mixer == "warm_start" else 402)
    n, k = 7, 3
    A = rng.normal(0.0, 0.12, (n, n))
    Q = A @ A.T + 0.02 * np.eye(n)
    b = -rng.uniform(0.02, 0.15, n)
    prob = CardinalityProblem(Q, b, k, offset=0.25)

    plan = WarmStartCVaRQAOAPlan(prob, depth=2, cvar_alpha=0.2, mixer=mixer)
    gammas = np.array([0.23, 0.51])
    betas = np.array([0.44, 0.19])

    cvar_fast, probs_fast = plan.cvar_energy(gammas, betas)
    sv_ref = np.asarray(statevector(plan.build_circuit(gammas, betas)), dtype=np.complex128)
    probs_ref = np.abs(sv_ref) ** 2
    np.testing.assert_allclose(probs_fast, probs_ref, rtol=1e-10, atol=1e-10)

    # Exact reference CVaR over penalized effective energies
    feas_max = float(np.max(plan._raw_energies[plan._feasible_mask]))
    infeas_min = float(np.min(plan._raw_energies[~plan._feasible_mask]))
    penalty = max(0.0, feas_max - infeas_min) + float(np.ptp(plan._raw_energies)) + 10.0
    eff = np.where(plan._feasible_mask, plan._raw_energies, plan._raw_energies + penalty)
    cvar_ref = _ref_weighted_cvar_sort(eff, probs_ref, plan.cvar_alpha)
    np.testing.assert_allclose(cvar_fast, cvar_ref, rtol=1e-10, atol=1e-10)

    res = plan.solve(max_evals=20)
    assert len(res.best_bitstring) == n
    assert sum(res.best_bitstring) == k
    assert res.feasible_probability > 0.0


def test_fast_qaoa_ising_expectation_and_grad_exact() -> None:
    rng = np.random.default_rng(505)
    n = 8
    J = rng.normal(0.0, 0.4, (n, n))
    J = 0.5 * (J + J.T)
    np.fill_diagonal(J, 0.0)
    h = rng.normal(0.0, 0.3, n)
    cost_diag = fast_ising_cost_diagonal(J, h, offset=0.1)
    gammas = np.array([0.21, 0.47, 0.63])
    betas = np.array([0.52, 0.31, 0.14])

    mean_e, psi = fast_qaoa_ising_expectation(cost_diag, gammas, betas, cvar_alpha=1.0)
    cvar_e, psi_c = fast_qaoa_ising_expectation(cost_diag, gammas, betas, cvar_alpha=0.15)
    np.testing.assert_allclose(psi, psi_c, rtol=1e-12, atol=1e-12)
    probs = psi.real * psi.real + psi.imag * psi.imag
    np.testing.assert_allclose(probs.sum(), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        cvar_e, _ref_weighted_cvar_sort(cost_diag, probs, 0.15), rtol=1e-10, atol=1e-10
    )

    energy, gg, gb = fast_qaoa_ising_value_and_grad(cost_diag, gammas, betas)
    np.testing.assert_allclose(energy, mean_e, rtol=1e-10, atol=1e-10)

    # Central finite-difference verification of analytical adjoint gradients
    eps = 1e-6
    for idx in range(len(gammas)):
        gp = gammas.copy()
        gm = gammas.copy()
        gp[idx] += eps
        gm[idx] -= eps
        ep, _ = fast_qaoa_ising_expectation(cost_diag, gp, betas)
        em, _ = fast_qaoa_ising_expectation(cost_diag, gm, betas)
        np.testing.assert_allclose(gg[idx], (ep - em) / (2.0 * eps), rtol=1e-6, atol=1e-6)

        bp = betas.copy()
        bm = betas.copy()
        bp[idx] += eps
        bm[idx] -= eps
        ep, _ = fast_qaoa_ising_expectation(cost_diag, gammas, bp)
        em, _ = fast_qaoa_ising_expectation(cost_diag, gammas, bm)
        np.testing.assert_allclose(gb[idx], (ep - em) / (2.0 * eps), rtol=1e-6, atol=1e-6)


def test_recursive_qaoa_exact_reduced_solve_and_feasibility() -> None:
    rng = np.random.default_rng(606)
    n, k = 10, 4
    A = rng.normal(0.0, 0.1, (n, n))
    Q = A @ A.T + 0.01 * np.eye(n)
    b = -rng.uniform(0.01, 0.12, n)
    prob = CardinalityProblem(Q, b, k, offset=0.5)

    res = RecursiveQAOAPlan(prob, cutoff_size=5).solve()
    assert res.feasible is True
    assert sum(res.bitstring) == k
    x = np.array(res.bitstring, dtype=np.float64)
    np.testing.assert_allclose(
        res.objective, float(x @ Q @ x + b @ x + 0.5), rtol=1e-12, atol=1e-12
    )

    # When cutoff_size >= n, RQAOA performs exact brute-force optimization
    res_exact = RecursiveQAOAPlan(prob, cutoff_size=n).solve()
    energies = _qubo_energies_msb(Q, b, 0.5)
    states = (np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
    feas_e = energies[states.sum(axis=1) == k]
    np.testing.assert_allclose(res_exact.objective, float(np.min(feas_e)), rtol=1e-12, atol=1e-12)


def test_black_litterman_woodbury_matches_precision_inversion() -> None:
    rng = np.random.default_rng(707)
    n, k = 30, 5
    F = rng.normal(0.0, 0.06, (n, 8))
    cov = F @ F.T + 0.02 * np.eye(n)
    w_mkt = rng.uniform(0.5, 1.5, n)
    P = rng.normal(0.0, 0.4, (k, n))
    Q = rng.normal(0.04, 0.02, k)
    A_om = rng.normal(0.0, 0.05, (k, k))
    omega_2d = A_om @ A_om.T + 0.01 * np.eye(k)

    allocator = QuantumBlackLittermanAllocator(
        risk_aversion=2.5, tau=0.05, cardinality=n, max_weight=0.5
    )

    # 1. Full 2D SPD view_uncertainty
    res_2d = allocator.allocate(
        cov, w_mkt, pick_matrix=P, view_returns=Q, view_uncertainty=omega_2d
    )
    mu_ref, cov_ref = _ref_black_litterman_posterior(cov, w_mkt, 2.5, 0.05, P, Q, omega_2d)
    np.testing.assert_allclose(res_2d.posterior_returns, mu_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_2d.posterior_covariance, cov_ref, rtol=1e-10, atol=1e-10)

    # 2. Default proportional He-Litterman uncertainty
    res_def = allocator.allocate(cov, w_mkt, pick_matrix=P, view_returns=Q)
    cov_reg = 0.5 * (cov + cov.T) + 1e-10 * np.eye(n)
    omega_def = np.diag(np.maximum(np.diag(P @ (0.05 * cov_reg) @ P.T), 1e-8))
    mu_ref2, cov_ref2 = _ref_black_litterman_posterior(cov, w_mkt, 2.5, 0.05, P, Q, omega_def)
    np.testing.assert_allclose(res_def.posterior_returns, mu_ref2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_def.posterior_covariance, cov_ref2, rtol=1e-10, atol=1e-10)


def test_hrp_and_erc_accuracy_and_euler_additivity() -> None:
    rng = np.random.default_rng(808)
    n = 32
    F = rng.normal(0.0, 0.05, (n, 8))
    cov = F @ F.T + 0.015 * np.eye(n)
    hrp = HierarchicalRiskParityAllocator()

    res_hrp = hrp.allocate_hrp(cov)
    w_hrp = res_hrp["weights"]
    np.testing.assert_allclose(np.sum(w_hrp), 1.0, rtol=1e-12, atol=1e-12)
    assert np.all(w_hrp > 0.0)
    np.testing.assert_allclose(
        np.sum(res_hrp["risk_contributions"]), res_hrp["portfolio_vol"], rtol=1e-12, atol=1e-12
    )

    budgets = rng.uniform(0.5, 2.0, n)
    budgets /= budgets.sum()
    res_erc = hrp.allocate_erc(cov, risk_budgets=budgets)
    w_erc = res_erc["weights"]
    np.testing.assert_allclose(np.sum(w_erc), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res_erc["risk_contribution_fractions"], budgets, rtol=1e-9, atol=1e-9
    )

    # Near-singular PSD covariance triggers ridge cleanly
    cov_sing = F @ F.T
    res_sing = hrp.allocate_erc(cov_sing)
    np.testing.assert_allclose(np.sum(res_sing["weights"]), 1.0, rtol=1e-12, atol=1e-12)


def test_optimal_execution_incremental_swap_matches_reference() -> None:
    planner = QuantumOptimalExecutionPlanner(
        total_shares=25000.0,
        num_slices=16,
        horizon=1.0,
        volatility=0.025,
        permanent_impact=2.0e-7,
        temporary_impact=3.0e-6,
        bid_ask_spread=0.01,
        risk_aversion=2.5e-6,
        lot_size=100.0,
        max_slice_fraction=0.35,
    )
    res = planner.solve()

    # Exact reference full-schedule swap refinement
    cont_trades, _ = planner._continuous_almgren_chriss()
    total_lots = int(round(planner.total_shares / planner.lot_size))
    eff_lot = planner.total_shares / float(total_lots)
    max_lots = int(math.floor(planner.max_slice_fraction * total_lots + 1e-12))
    raw_lots = np.clip(cont_trades / eff_lot, 0.0, float(max_lots))
    lots = np.floor(raw_lots).astype(np.int64)
    rem = total_lots - int(np.sum(lots))
    for idx in np.argsort(-(raw_lots - lots)):
        if rem <= 0:
            break
        if lots[idx] < max_lots:
            lots[idx] += 1
            rem -= 1
    best_trades = lots.astype(np.float64) * eff_lot
    best_ce = planner._evaluate_schedule(best_trades)[5]
    improved = True
    sweeps = 0
    while improved and sweeps < 64:
        improved = False
        sweeps += 1
        for i in range(planner.num_slices):
            if lots[i] <= 0:
                continue
            for j in range(planner.num_slices):
                if lots[i] <= 0:
                    break
                if i == j or lots[j] >= max_lots:
                    continue
                cand = lots.copy()
                cand[i] -= 1
                cand[j] += 1
                cand_t = cand.astype(np.float64) * eff_lot
                m = planner._evaluate_schedule(cand_t)
                if m[5] < best_ce - 1e-12:
                    lots = cand
                    best_trades = cand_t
                    best_ce = m[5]
                    improved = True

    np.testing.assert_allclose(res.trade_schedule, best_trades, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res.certainty_equivalent_cost, best_ce, rtol=1e-10, atol=1e-10)


def test_capped_simplex_projection_and_warm_start_exact() -> None:
    rng = np.random.default_rng(909)
    for n in (5, 25, 100):
        for k in (0.0, 0.35 * n, float(n)):
            v = rng.normal(0.2, 1.5, n)
            np.testing.assert_allclose(
                _project_capped_simplex(v, k), _ref_capped_simplex(v, k), rtol=1e-12, atol=1e-12
            )
    # Repeated values (ties in kinks)
    v_tied = np.array([0.5, 0.5, 1.5, 1.5, -0.5, -0.5])
    np.testing.assert_allclose(
        _project_capped_simplex(v_tied, 2.5),
        _ref_capped_simplex(v_tied, 2.5),
        rtol=1e-12,
        atol=1e-12,
    )

    A = rng.normal(0.0, 0.2, (8, 8))
    Q = A @ A.T - 0.1 * np.eye(8)  # indefinite to test shift branch
    b = rng.normal(0.0, 0.1, 8)
    ws = warm_start_relaxation(CardinalityProblem(Q, b, 3))
    np.testing.assert_allclose(np.sum(ws.relaxed_weights), 3.0, rtol=1e-10, atol=1e-10)
    assert np.all((ws.relaxed_weights >= -1e-12) & (ws.relaxed_weights <= 1.0 + 1e-12))


def test_simulated_bifurcation_and_cardinality_portfolio_consistency() -> None:
    rng = np.random.default_rng(1010)
    n = 24
    J = rng.normal(0.0, 0.5, (n, n))
    J = 0.5 * (J + J.T)
    np.fill_diagonal(J, 0.0)
    h = rng.normal(0.0, 0.3, n)
    sb = QuantumBifurcationQUBOSolver(n_trajectories=16, n_steps=60, seed=7, dt=0.5, a0=1.0)
    res_ising = sb.solve_ising(J, h)
    s = res_ising["best_spins"].astype(np.float64)
    np.testing.assert_allclose(
        res_ising["best_energy"], float(-0.5 * (s @ J @ s) - h @ s), rtol=1e-10, atol=1e-10
    )

    Q = rng.normal(0.0, 0.2, (12, 12))
    Q = 0.5 * (Q + Q.T)
    lin = rng.normal(0.0, 0.2, 12)
    res_qubo = sb.solve_qubo(Q, lin)
    z = res_qubo["best_bitstring"].astype(np.float64)
    np.testing.assert_allclose(
        res_qubo["best_qubo_value"], float(z @ Q @ z + lin @ z), rtol=1e-10, atol=1e-10
    )

    F = rng.normal(0.0, 0.05, (40, 10))
    cov = F @ F.T + 0.02 * np.eye(40)
    mu = rng.uniform(0.01, 0.12, 40)
    port = optimize_cardinality_portfolio(
        expected_returns=mu, cov=cov, cardinality=40, max_weight=0.2, risk_aversion=1.0
    )
    np.testing.assert_allclose(np.sum(port.weights), 1.0, rtol=1e-10, atol=1e-10)
    assert np.all(port.weights <= 0.2 + 1e-10)


def test_performance_speedup_sanity() -> None:
    rng = np.random.default_rng(2026)

    # 1. O(2^n) Ising diagonal beats O(n^2 * 2^n) reference significantly at n=14
    n = 14
    J = rng.normal(0.0, 1.0, (n, n))
    J = 0.5 * (J + J.T)
    np.fill_diagonal(J, 0.0)
    h = rng.normal(0.0, 1.0, n)
    t0 = time.perf_counter()
    ref = _ref_ising_diagonal_lsb(J, h, offset=0.5)
    t_ref = time.perf_counter() - t0
    t0 = time.perf_counter()
    got = fast_ising_cost_diagonal(J, h, offset=0.5)
    t_fast = time.perf_counter() - t0
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)
    assert t_fast < t_ref * 0.25, (
        f"Expected >=4x speedup on n=14 Ising diagonal ({t_fast:.4f}s vs {t_ref:.4f}s)"
    )

    # 2. Optimal execution planner T=32 completes well under 100 ms
    planner = QuantumOptimalExecutionPlanner(
        total_shares=50000.0,
        num_slices=32,
        lot_size=100.0,
        horizon=1.0,
        volatility=0.02,
        permanent_impact=2.5e-07,
        temporary_impact=2.5e-06,
        bid_ask_spread=0.01,
        risk_aversion=1e-06,
        max_slice_fraction=0.5,
    )
    t0 = time.perf_counter()
    exec_res = planner.solve()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert abs(float(np.sum(exec_res.trade_schedule)) - 50000.0) < 1e-6
    assert elapsed_ms < 100.0, f"Execution planner too slow: {elapsed_ms:.2f} ms"


def test_cardinality_one_auto_uses_exact_objective_without_quantum_search(monkeypatch):
    from openqml.finance import quantum_portfolio as portfolio

    # This case previously took recursive QAOA and selected asset 9 instead of 8.
    rng = np.random.default_rng(0)
    n = 15
    factor = rng.normal(size=(n, n))
    cov = factor @ factor.T / n
    mu = rng.normal(size=n) * 0.2

    def unnecessary_search(*args, **kwargs):
        pytest.fail("A single-asset allocation does not require quantum search.")

    monkeypatch.setattr(portfolio, "WarmStartCVaRQAOAPlan", unnecessary_search)
    monkeypatch.setattr(portfolio, "RecursiveQAOAPlan", unnecessary_search)
    for risk in (0.3, 1.0, 5.0):
        result = optimize_cardinality_portfolio(
            cov=cov, expected_returns=mu, cardinality=1, risk_aversion=risk
        )
        expected = int(np.argmin(0.5 * risk * np.diag(cov) - mu))
        assert result.selected_assets == (expected,)
        np.testing.assert_array_equal(np.flatnonzero(result.weights), [expected])
        assert result.weights[expected] == 1.0


@pytest.mark.parametrize("n,depth", [(2, 1), (7, 1), (13, 1), (5, 3)])
def test_recursive_qaoa_exact_correlations_match_statevector(n, depth):
    from openqml.finance.quantum_portfolio import _apply_rx_layer, _qaoa_circuit_correlations

    rng = np.random.default_rng(n * depth)
    h = rng.normal(size=n)
    j = rng.normal(size=(n, n))
    j = (j + j.T) / 2
    np.fill_diagonal(j, 0.0)
    # Include a zero cosine in the leave-one-out product.
    j[0, 1] = j[1, 0] = np.pi / 2
    gammas = np.linspace(0.5, 0.31, depth)
    betas = np.linspace(0.35, 0.12, depth)
    psi = np.full(1 << n, 1 / np.sqrt(1 << n), dtype=complex)
    costs = _ising_cost_diagonal_vec(h, j, lsb=False)
    for gamma, beta in zip(gammas, betas, strict=True):
        psi *= np.exp(-1j * gamma * costs)
        _apply_rx_layer(psi, n, float(beta))
    spins = 1 - 2 * ((np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1)
    expected = (spins.T * np.abs(psi) ** 2) @ spins
    result = _qaoa_circuit_correlations(h, j, gammas, betas, max_memory_mb=64)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_recursive_qaoa_wide_disconnected_graph_no_statevector():
    from openqml.finance.quantum_portfolio import _qaoa_circuit_correlations

    n = 80
    h = np.linspace(-0.4, 0.9, n)
    gamma, beta = 0.3, 0.5
    expect = np.sin(2 * beta) * np.sin(2 * gamma * h)
    expected = np.outer(expect, expect)
    np.fill_diagonal(expected, 1.0)
    result = _qaoa_circuit_correlations(
        h, np.zeros((n, n)), np.array([gamma]), np.array([beta]), max_memory_mb=4
    )
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_cardinality_auto_routes_by_feasible_combinations_not_width(monkeypatch):
    from openqml.finance import quantum_portfolio as qp

    n = 40
    mu = np.linspace(0.0, 1.0, n)
    cov = np.eye(n)

    def unnecessary_quantum(*args, **kwargs):
        pytest.fail("The feasible search fits the exact work budget.")

    monkeypatch.setattr(qp, "RecursiveQAOAPlan", unnecessary_quantum)
    r = qp.optimize_cardinality_portfolio(
        cov=cov,
        expected_returns=mu,
        risk_aversion=1,
        cardinality=2,
        max_exact_states=math.comb(n, 2),
    )
    assert r.selected_assets == (38, 39)
    r = qp.optimize_cardinality_portfolio(
        cov=cov,
        expected_returns=mu,
        risk_aversion=1,
        cardinality=2,
        method="exact",
        max_exact_states=None,
    )
    assert r.selected_assets == (38, 39)


def test_reduced_cardinality_streaming_exact_under_small_workspace():
    from openqml.finance.quantum_portfolio import _reduced_cardinality_mask

    rng = np.random.default_rng(3)
    n = 9
    h = rng.normal(size=n)
    j = rng.normal(size=(n, n))
    j = (j + j.T) / 2
    np.fill_diagonal(j, 0)
    weights = [3, -4, 0, 2, -1, 1, 2, -1, 3]
    dense = _reduced_cardinality_mask(h, j, weights, 3, 4, 1)
    streaming = _reduced_cardinality_mask(h, j, weights, 3, 4, 0.002)
    assert dense == streaming


def test_recursive_explicit_large_cutoff_avoids_unnecessary_dense_cube():
    n = 80
    problem = CardinalityProblem(np.eye(n), -np.arange(n, dtype=float), 1)
    result = RecursiveQAOAPlan(problem, cutoff_size=n).solve()
    assert result.selected_indices == (n - 1,)
    assert result.feasible and not result.eliminations


def test_dropin_cardinality_uses_same_work_budget_and_reports_exact():
    from openqml.finance.dropin import QuantPortfolioOptimizer

    n = 20
    plan = QuantPortfolioOptimizer(
        risk_aversion=1,
        max_weight=1,
        min_weight=0,
        turnover_penalty=0,
        cardinality=1,
        mode="cardinality",
        max_exact_states=n,
    )
    result = plan.optimize(cov=np.eye(n), expected_returns=np.arange(n, dtype=float))
    assert np.flatnonzero(result.weights).tolist() == [19]
    assert result.mode_used == "cardinality_exact"
    assert not result.is_quantum_path


def test_direct_exact_cardinality_has_no_implicit_state_count_limit():
    from openqml.errors import ResourceError

    n = 20
    problem = CardinalityProblem(np.eye(n), -np.arange(n, dtype=float), n // 2)
    assert math.comb(n, n // 2) > 100_000
    with pytest.raises(ResourceError, match="max_states"):
        problem.exact(max_states=100_000)
    selected = problem.exact()
    np.testing.assert_array_equal(np.flatnonzero(selected.selection), np.arange(10, 20))


def test_cardinality_wrapper_forwards_solver_configuration(monkeypatch):
    import openqml.finance.quantum_portfolio as qp

    seen = {}

    class Plan:
        def __init__(self, problem, **options):
            seen.update(options)

        def solve(self, **options):
            seen.update(options)
            return SimpleNamespace(bitstring=(1, 0, 1))

    from types import SimpleNamespace

    monkeypatch.setattr(qp, "RecursiveQAOAPlan", Plan)
    result = qp.optimize_cardinality_portfolio(
        cov=np.eye(3),
        expected_returns=np.array([0.03, 0.01, 0.02]),
        risk_aversion=1.0,
        cardinality=2,
        method="auto",
        max_exact_states=1,
        rqaoa_options={"depth": 3, "cutoff_size": 2},
        rqaoa_solve_options={"gammas": [0.1, 0.2, 0.3]},
        max_weight_iterations=20,
        weight_tolerance=1e-7,
        periods_per_year=12,
    )
    assert seen == {"depth": 3, "cutoff_size": 2, "gammas": [0.1, 0.2, 0.3]}
    assert result.selected_assets == (0, 2)
    assert result.sharpe == pytest.approx(result.expected_return / result.volatility * np.sqrt(12))


def test_cvar_tiny_tail_mass_and_positive_probability_selection(monkeypatch):
    from openqml.errors import ValidationError

    energies = np.linspace(3.0, 5.0, 150)
    probs = np.zeros_like(energies)
    probs[37] = 0.2
    probs[-1] = 0.8
    for alpha in (1e-18, np.nextafter(0.0, 1.0)):
        np.testing.assert_allclose(_weighted_cvar_partition(energies, probs, alpha), energies[37])
    problem = CardinalityProblem(np.zeros((3, 3)), [-3, -2, -1], 1)
    plan = WarmStartCVaRQAOAPlan(problem, cvar_alpha=1e-18, mixer="xy")
    energy, state_probs = plan.cvar_energy([0.0], [0.0])
    assert energy == pytest.approx(plan._raw_energies[np.argmax(state_probs)])
    fake = np.zeros(8)
    fake[1], fake[2], fake[3] = 1e-8, 1e-9, 1 - 1.1e-8
    monkeypatch.setattr(plan, "cvar_energy", lambda *args: (0.0, fake))
    selected = plan.solve(max_evals=1)
    assert selected.best_bitstring == (0, 0, 1)
    assert selected.best_objective == problem.cost(selected.best_bitstring)
    filtered = plan.solve(max_evals=1, min_probability=0.0)
    assert filtered.best_bitstring == (0, 1, 0)
    with pytest.raises(ValidationError, match="min_probability"):
        plan.solve(max_evals=1, min_probability=0.1)
    fake[1] = fake[2] = 0
    with pytest.raises(ValidationError, match="no feasible"):
        plan.solve(max_evals=1)
