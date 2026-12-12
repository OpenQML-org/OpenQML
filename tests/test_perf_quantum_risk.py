"""Correctness, numerical equivalence, and performance tests for quantum_risk."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.finance import quantum_risk as qr
from openqml.finance.rough_vol_iqae import IterativeQuantumAmplitudeEstimator
from openqml.sim.dense import statevector


def _reference_weighted_var_cvar(
    losses: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> tuple[float, float, np.ndarray]:
    """Reference O(N log N) mergesort implementation of weighted VaR, CVaR, and tail weights."""
    n = losses.shape[0]
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    w = np.full(n, 1.0 / n, dtype=np.float64) if w_sum <= 0.0 else w / w_sum

    order = np.argsort(losses, kind="mergesort")
    sorted_l = losses[order]
    sorted_w = w[order]
    cdf = np.cumsum(sorted_w)
    idx = min(max(int(np.searchsorted(cdf, alpha - 1e-12, side="left")), 0), n - 1)
    var_alpha = float(sorted_l[idx])

    one_minus_alpha = max(1.0 - alpha, 1e-12)
    cvar_alpha = float(
        var_alpha + np.sum(w * np.maximum(losses - var_alpha, 0.0)) / one_minus_alpha
    )

    loss_scale = max(float(np.max(np.abs(losses))), float(np.ptp(losses)), 0.0) if n > 0 else 0.0
    tie_tol = 1e-12 * loss_scale
    strict_mask = losses > var_alpha + tie_tol
    tie_mask = np.abs(losses - var_alpha) <= tie_tol
    p_strict = float(np.sum(w[strict_mask]))
    p_rem = max(0.0, one_minus_alpha - p_strict)
    p_tie = float(np.sum(w[tie_mask]))

    tail_w = np.where(strict_mask, w, 0.0)
    if p_rem > 0.0 and p_tie > 1e-15:
        tail_w = tail_w + np.where(tie_mask, w * (p_rem / p_tie), 0.0)
    tw_sum = float(np.sum(tail_w))
    tail_w = tail_w / tw_sum if tw_sum > 1e-15 else w.copy()
    return var_alpha, cvar_alpha, tail_w


def _reference_log_hmm(
    returns: np.ndarray,
    num_regimes: int,
    max_em_iters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference log-space Baum-Welch Gaussian HMM."""
    T, D = returns.shape
    K = num_regimes
    row_vol = np.linalg.norm(returns - np.mean(returns, axis=0, keepdims=True), axis=1)
    order = np.argsort(row_vol)
    means = np.empty((K, D), dtype=np.float64)
    covs = np.empty((K, D, D), dtype=np.float64)
    for k in range(K):
        idx = order[(k * T) // K : ((k + 1) * T) // K]
        sub = returns[idx] if len(idx) > 1 else returns
        means[k] = np.mean(sub, axis=0)
        c = np.cov(sub, rowvar=False) if sub.shape[0] > 1 else np.eye(D) * 1e-4
        c = np.atleast_2d(c)
        covs[k] = 0.5 * (c + c.T) + 1e-5 * np.eye(D)

    pi0 = np.full(K, 1.0 / K, dtype=np.float64)
    trans = np.full((K, K), 0.1 / max(K - 1, 1), dtype=np.float64)
    np.fill_diagonal(trans, 0.9)
    gamma = np.full((T, K), 1.0 / K, dtype=np.float64)

    for _ in range(max_em_iters):
        log_emit = np.empty((T, K), dtype=np.float64)
        for k in range(K):
            cov_k = covs[k] + 1e-6 * np.eye(D)
            sign, logdet = np.linalg.slogdet(cov_k)
            if sign <= 0:
                cov_k = cov_k + 1e-4 * np.eye(D)
                _, logdet = np.linalg.slogdet(cov_k)
            diff = returns - means[k]
            sol = np.linalg.solve(cov_k, diff.T).T
            maha = np.sum(diff * sol, axis=1)
            log_emit[:, k] = -0.5 * (D * math.log(2.0 * math.pi) + logdet + maha)

        log_trans = np.log(np.maximum(trans, 1e-12))
        log_alpha = np.empty((T, K), dtype=np.float64)
        log_alpha[0] = np.log(np.maximum(pi0, 1e-12)) + log_emit[0]
        for t in range(1, T):
            m_prev = log_alpha[t - 1][:, None] + log_trans
            mx = np.max(m_prev, axis=0)
            log_alpha[t] = (
                mx + np.log(np.sum(np.exp(m_prev - mx[None, :]), axis=0)) + log_emit[t]
            )

        log_beta = np.zeros((T, K), dtype=np.float64)
        for t in range(T - 2, -1, -1):
            m_next = log_trans + (log_emit[t + 1] + log_beta[t + 1])[None, :]
            mx = np.max(m_next, axis=1)
            log_beta[t] = mx + np.log(np.sum(np.exp(m_next - mx[:, None]), axis=1))

        log_gamma = log_alpha + log_beta
        lg_max = np.max(log_gamma, axis=1, keepdims=True)
        gamma = np.exp(log_gamma - lg_max)
        gamma /= np.maximum(np.sum(gamma, axis=1, keepdims=True), 1e-15)

        xi_sum = np.zeros((K, K), dtype=np.float64)
        for t in range(T - 1):
            log_xi = (
                log_alpha[t][:, None]
                + log_trans
                + log_emit[t + 1][None, :]
                + log_beta[t + 1][None, :]
            )
            log_xi -= float(np.max(log_xi))
            xi = np.exp(log_xi)
            xi /= max(float(np.sum(xi)), 1e-15)
            xi_sum += xi
        trans = (xi_sum + 1e-3) / np.maximum(
            np.sum(xi_sum + 1e-3, axis=1, keepdims=True), 1e-15
        )
        pi0 = np.maximum(gamma[0], 1e-6)
        pi0 /= float(np.sum(pi0))

        for k in range(K):
            wk = gamma[:, k]
            w_sum = max(float(np.sum(wk)), 1e-8)
            means[k] = (wk @ returns) / w_sum
            diff = returns - means[k]
            cov_k = (diff.T * wk[None, :]) @ diff / w_sum
            covs[k] = 0.5 * (cov_k + cov_k.T) + 1e-5 * np.eye(D)

    pi_next = gamma[-1] @ trans
    pi_next = np.maximum(pi_next, 0.0)
    pi_next /= max(float(np.sum(pi_next)), 1e-15)
    return pi_next, trans, means, covs, gamma


def test_lazy_imports_quantum_risk() -> None:
    """Importing openqml.finance.quantum_risk must not eagerly import heavy ML/scientific stacks."""
    code = (
        "import sys, openqml, openqml.finance, openqml.finance.quantum_risk\n"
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


@pytest.mark.parametrize("num_bins", [3, 5, 8, 16, 32, 64])
def test_grover_rudolph_and_payoff_circuits_exact_born_probabilities(num_bins: int) -> None:
    """Native {RY, CX} distribution and payoff circuits prepare exact target amplitudes."""
    rng = np.random.default_rng(100 + num_bins)
    raw_probs = rng.random(num_bins)
    probs = raw_probs / np.sum(raw_probs)
    payoffs = rng.random(num_bins)

    dist_circ = qr.build_distribution_circuit(raw_probs)
    gate_names = {op.name for op in dist_circ.operations}
    assert gate_names <= {"ry", "cx"}

    sv_dist = np.asarray(statevector(dist_circ, fusion=False), dtype=np.complex128)
    born_dist = np.abs(sv_dist) ** 2
    padded_probs = np.zeros(1 << dist_circ.num_qubits, dtype=np.float64)
    padded_probs[:num_bins] = probs
    np.testing.assert_allclose(born_dist, padded_probs, rtol=1e-11, atol=1e-11)

    pay_circ = qr.build_payoff_circuit(raw_probs, payoffs)
    assert {op.name for op in pay_circ.operations} <= {"ry", "cx"}
    sv_pay = np.asarray(statevector(pay_circ, fusion=False), dtype=np.complex128)
    good_prob = float(np.sum(np.abs(sv_pay[1::2]) ** 2))
    expected_prob = float(np.dot(probs, payoffs))
    assert abs(good_prob - expected_prob) < 1e-11


def test_tail_risk_estimator_exact_circuit_iqae_parity() -> None:
    """QuantumTailRiskEstimator matches circuit-simulated IQAE with exact seed parity."""
    rng = np.random.default_rng(7)
    for num_bins, alpha in ((11, 0.90), (16, 0.95), (32, 0.99)):
        losses = rng.normal(1.0, 2.5, size=num_bins)
        probs = rng.random(num_bins)
        probs /= np.sum(probs)

        est = qr.QuantumTailRiskEstimator(epsilon=0.015, shots_per_round=64, seed=42)
        res = est.estimate(losses, probs, alpha=alpha)

        # Reference using explicit circuit construction + statevector IQAE
        order = np.argsort(losses, kind="mergesort")
        sl = losses[order]
        sp = probs[order]
        exact_cdf = np.cumsum(sp)
        n_dist = int(math.ceil(math.log2(num_bins)))
        query_alpha = est.confidence_alpha / (n_dist + 2)
        lo = 0
        hi = int(np.flatnonzero(sp)[-1])
        cdf_cache = {}
        call_idx = 0
        total_q = 0

        def _eval_ref(k: int):
            nonlocal call_idx, total_q
            if k in cdf_cache:
                return cdf_cache[k]
            ind = np.zeros(num_bins, dtype=np.float64)
            ind[: k + 1] = 1.0
            circ = qr.build_payoff_circuit(sp, ind)
            iq = IterativeQuantumAmplitudeEstimator(
                epsilon=est.epsilon,
                alpha=query_alpha,
                confint_method=est.confint_method,
                shots_per_round=est.shots_per_round,
                seed=est.seed + call_idx * 1009,
            )
            call_idx += 1
            out = iq.estimate(circ, objective_qubit=n_dist)
            total_q += out.oracle_queries
            cdf_cache[k] = out
            return out

        while lo < hi:
            mid = (lo + hi) // 2
            r_mid = _eval_ref(mid)
            l_ci, u_ci = r_mid.confidence_interval
            below = (exact_cdf[mid] < alpha) if (l_ci <= alpha <= u_ci) else (u_ci < alpha)
            if not below:
                hi = mid
            else:
                lo = mid + 1
        var_idx = lo
        if var_idx not in cdf_cache:
            _eval_ref(var_idx)
        var_ref = float(sl[var_idx])
        max_loss = float(sl[int(np.flatnonzero(sp)[-1])])
        span = max_loss - var_ref
        if span == 0.0:
            cvar_ref = var_ref
        else:
            excess = np.clip((np.clip(sl, var_ref, max_loss) - var_ref) / span, 0.0, 1.0)
            c_circ = qr.build_payoff_circuit(sp, excess)
            iq = IterativeQuantumAmplitudeEstimator(
                epsilon=est.epsilon,
                alpha=query_alpha,
                confint_method=est.confint_method,
                shots_per_round=est.shots_per_round,
                seed=est.seed + call_idx * 1009,
            )
            ex_ref = iq.estimate(c_circ, objective_qubit=n_dist)
            total_q += ex_ref.oracle_queries
            tf = min(1.0, ex_ref.amplitude / (1.0 - alpha))
            cvar_ref = (1.0 - tf) * var_ref + tf * max_loss

        assert res.var_threshold_index == var_idx
        assert abs(res.var - var_ref) < 1e-12
        assert abs(res.cvar - cvar_ref) < 1e-10
        assert res.oracle_queries == total_q


def test_tail_risk_estimate_many_matches_single_calls() -> None:
    """estimate_many matches individual estimate calls identically across confidence levels."""
    losses = np.linspace(-3.0, 6.0, 128)
    probs = np.exp(-0.5 * ((losses - 0.5) / 1.2) ** 2)
    probs /= np.sum(probs)
    alphas = (0.90, 0.95, 0.99, 0.995)

    est = qr.QuantumTailRiskEstimator(epsilon=0.01, seed=17)
    batch = est.estimate_many(losses, probs, alphas=alphas)
    singles = [est.estimate(losses, probs, alpha=a) for a in alphas]

    assert len(batch) == len(alphas)
    for b_res, s_res in zip(batch, singles):
        assert b_res.var == s_res.var
        assert abs(b_res.cvar - s_res.cvar) < 1e-12
        assert b_res.var_threshold_index == s_res.var_threshold_index
        assert b_res.oracle_queries == s_res.oracle_queries

    for i in range(len(batch) - 1):
        assert batch[i].var <= batch[i + 1].var
        assert batch[i].cvar <= batch[i + 1].cvar + 1e-9


def test_norm_inv_and_portfolio_cvar_decomposer() -> None:
    """Acklam-Newton _norm_inv matches erf bisection and decompose satisfies Euler additivity."""
    for p in (1e-6, 1e-3, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.9999):
        z = qr.QuantumPortfolioCVaRDecomposer._norm_inv(p)
        cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        assert abs(cdf - p) < 1e-13

    rng = np.random.default_rng(123)
    n = 10
    mat = rng.normal(size=(n, n)) * 0.05
    cov = mat @ mat.T + np.eye(n) * 0.01
    mu = rng.normal(0.06, 0.02, size=n)
    w = np.full(n, 1.0 / n)

    decomp = qr.QuantumPortfolioCVaRDecomposer(num_qubits=8, epsilon=0.008, seed=42)
    res = decomp.decompose(w, mu, cov, alpha=0.95)
    assert res.euler_allocation_error < 1e-12
    assert abs(float(np.sum(res.component_cvar)) - res.cvar) < 1e-12
    assert abs(res.var - res.analytical_var) < 0.03
    assert abs(res.cvar - res.analytical_cvar) < 0.03

    # Singular PSD covariance (rank-deficient) must be accepted via eigvalsh fallback
    v = rng.normal(size=(n, 2)) * 0.1
    cov_psd = v @ v.T
    res_psd = decomp.decompose(w, mu, cov_psd, alpha=0.95)
    assert res_psd.euler_allocation_error < 1e-12

    # Indefinite covariance must raise ValidationError
    cov_bad = cov.copy()
    cov_bad[0, 0] = -1.0
    with pytest.raises(ValidationError):
        decomp.decompose(w, mu, cov_bad, alpha=0.95)


@pytest.mark.parametrize("n", [25, 512, 2000, 20_000])
@pytest.mark.parametrize("weight_mode", ["uniform", "random", "skewed", "zeros"])
def test_weighted_var_cvar_partition_exact_equivalence(n: int, weight_mode: str) -> None:
    """O(N) partition-based _weighted_var_cvar_tail_weights matches mergesort reference."""
    rng = np.random.default_rng(n + hash(weight_mode) % 10_000)
    losses = rng.normal(0.2, 1.5, size=n)
    if weight_mode == "uniform":
        weights = np.ones(n, dtype=np.float64)
    elif weight_mode == "random":
        weights = rng.random(n)
    elif weight_mode == "skewed":
        weights = np.exp(rng.normal(0.0, 2.5, size=n))
    else:
        weights = np.zeros(n, dtype=np.float64)

    for alpha in (0.50, 0.90, 0.95, 0.99):
        v_ref, c_ref, tw_ref = _reference_weighted_var_cvar(losses, weights, alpha)
        v_opt, c_opt, tw_opt = qr._weighted_var_cvar_tail_weights(losses, weights, alpha)
        assert abs(v_opt - v_ref) < 1e-12
        assert abs(c_opt - c_ref) < 1e-11
        np.testing.assert_allclose(tw_opt, tw_ref, rtol=1e-11, atol=1e-12)
        assert abs(float(tw_opt @ losses) - c_opt) < 1e-10


def test_weighted_var_cvar_ties_and_batch_sweep() -> None:
    """Tie-splitting at VaR and batch_weighted_var_cvar match reference to machine precision."""
    rng = np.random.default_rng(99)
    # Heavy ties at discrete loss levels
    losses = rng.choice([-1.0, 0.0, 0.5, 1.0, 2.0], size=4000).astype(np.float64) * 1e-7
    weights = rng.random(4000)
    alphas = (0.50, 0.90, 0.95, 0.99, 0.995)

    v_batch, c_batch = qr.batch_weighted_var_cvar(losses, weights, alphas)
    for j, a in enumerate(alphas):
        v_ref, c_ref, tw_ref = _reference_weighted_var_cvar(losses, weights, a)
        v_opt, c_opt, tw_opt = qr._weighted_var_cvar_tail_weights(losses, weights, a)
        assert abs(v_opt - v_ref) < 1e-15
        assert abs(c_opt - c_ref) < 1e-15
        assert abs(float(v_batch[j]) - v_ref) < 1e-15
        assert abs(float(c_batch[j]) - c_ref) < 1e-15
        np.testing.assert_allclose(tw_opt, tw_ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("num_regimes", [2, 3, 4, 5])
def test_regime_kelly_hmm_exact_equivalence(num_regimes: int) -> None:
    """Rabiner-scaled HMM in QuantumRegimeKellyAllocator matches log-space reference."""
    rng = np.random.default_rng(50 + num_regimes)
    T, D = 180, 4
    returns = rng.normal(0.001, 0.015, size=(T, D))
    returns[T // 2 :] *= 2.5

    alloc = qr.QuantumRegimeKellyAllocator(
        num_regimes=num_regimes, max_em_iters=25, max_opt_iters=100
    )
    pi_opt, tr_opt, mu_opt, cov_opt, gam_opt = alloc._fit_hmm(returns)
    pi_ref, tr_ref, mu_ref, cov_ref, gam_ref = _reference_log_hmm(
        returns, num_regimes=num_regimes, max_em_iters=25
    )

    np.testing.assert_allclose(pi_opt, pi_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(tr_opt, tr_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(mu_opt, mu_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(cov_opt, cov_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gam_opt, gam_ref, rtol=1e-10, atol=1e-10)

    res = alloc.allocate(returns)
    assert abs(float(np.sum(res.weights)) - 1.0) < 1e-12
    assert np.all(res.weights >= -1e-12)
    assert res.portfolio_cvar_95 >= res.portfolio_var_95 - 1e-12


def test_factor_cvar_allocator_euler_and_constraints() -> None:
    """QuantumFactorCVaRAllocator satisfies box-simplex constraints and exact Euler identity."""
    rng = np.random.default_rng(77)
    returns = rng.normal(0.001, 0.02, size=(200, 6))
    alloc = qr.QuantumFactorCVaRAllocator(
        alpha=0.95, return_weight=0.4, max_weight=0.4, num_qubits=6, epsilon=0.02, seed=42
    )
    res = alloc.allocate(returns, max_iter=150)
    assert abs(float(np.sum(res.weights)) - 1.0) < 1e-10
    assert np.all(res.weights >= -1e-12)
    assert np.all(res.weights <= 0.4 + 1e-10)
    assert res.euler_allocation_error < 1e-11
    assert abs(float(np.sum(res.component_cvar)) - res.empirical_cvar) < 1e-11


def test_performance_budgets() -> None:
    """Verify hot paths execute within tight latency budgets."""
    rng = np.random.default_rng(42)

    # 1. QuantumTailRiskEstimator (256 bins)
    losses = np.linspace(-2.0, 5.0, 256)
    probs = np.exp(-0.5 * ((losses - 0.5) / 1.0) ** 2)
    probs /= np.sum(probs)
    est = qr.QuantumTailRiskEstimator(epsilon=0.01, seed=42)
    t0 = time.perf_counter()
    est.estimate(losses, probs, alpha=0.95)
    assert (time.perf_counter() - t0) < 0.2

    # 2. QuantumPortfolioCVaRDecomposer (num_qubits=8)
    mat = rng.normal(size=(15, 15)) * 0.05
    cov = mat @ mat.T + np.eye(15) * 0.01
    mu = rng.normal(0.07, 0.02, size=15)
    w = np.full(15, 1.0 / 15)
    decomp = qr.QuantumPortfolioCVaRDecomposer(num_qubits=8, epsilon=0.01, seed=42)
    t0 = time.perf_counter()
    decomp.decompose(w, mu, cov, alpha=0.95)
    assert (time.perf_counter() - t0) < 0.2

    # 3. O(N) weighted VaR/CVaR and batch multi-alpha sweep on 100k scenarios
    L = rng.normal(0.0, 1.0, size=100_000)
    W = rng.random(100_000)
    t0 = time.perf_counter()
    qr._weighted_var_cvar_tail_weights(L, W, 0.95)
    qr.batch_weighted_var_cvar(L, W, (0.90, 0.95, 0.99, 0.995))
    assert (time.perf_counter() - t0) < 0.2

    # 4. QuantumRegimeKellyAllocator (T=300, D=6, K=3)
    R_hmm = rng.normal(0.001, 0.02, size=(300, 6))
    R_hmm[150:] *= 2.5
    rka = qr.QuantumRegimeKellyAllocator(num_regimes=3, max_em_iters=40, max_opt_iters=200)
    t0 = time.perf_counter()
    rka.allocate(R_hmm)
    assert (time.perf_counter() - t0) < 0.5
