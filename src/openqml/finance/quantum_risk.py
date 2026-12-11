"""Quantum Tail Risk Analysis (VaR & CVaR) via Grover-Rudolph State Prep and IQAE.

Implements Woerner & Egger (npj Quantum Information 5, 15, 2019) coupled with
Grinko et al. (2021) Iterative Quantum Amplitude Estimation (IQAE):

1. ``build_distribution_circuit``: Exact zero-ancilla Grover-Rudolph state
   preparation decomposed via Mottonen et al. (2004) Gray-code Uniformly
   Controlled RY (UCRY) into pure native ``{RY, CX}`` OpenQML gates (no dense
   2^n x 2^n Householder unitary matrices).
2. ``build_payoff_circuit``: Composes Grover-Rudolph distribution loading with
   an exact Gray-code UCRY payoff/comparator rotation onto an objective qubit
   to prepare ``sum_b sqrt(p_b) |b> (sqrt(1 - f_b) |0> + sqrt(f_b) |1>)``.
3. ``QuantumTailRiskEstimator``:
   - Estimates Value-at-Risk (VaR_alpha) by IQAE binary search over threshold
     comparator circuits ``P(L <= L_k)``.
   - Estimates Conditional Value-at-Risk (CVaR_alpha / Expected Shortfall) via
     the exact Rockafellar-Uryasev excess-loss identity
     ``CVaR_alpha(L) = VaR_alpha(L) + E[max(L - VaR_alpha, 0)] / (1 - alpha)``
     using a linear-payoff controlled-rotation IQAE circuit, yielding rigorous
     Clopper-Pearson / Chernoff-Hoeffding confidence intervals and quadratic
     oracle-query speedup metrics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit, CircuitBuilder
from .rough_vol_iqae import (
    IQAEResult,
    IterativeQuantumAmplitudeEstimator,
    _validate_real_scalar,
)

__all__ = [
    "QuantumTailRiskResult",
    "QuantumTailRiskEstimator",
    "QuantumPortfolioCVaRDecomposer",
    "QuantumPortfolioCVaRResult",
    "build_distribution_circuit",
    "build_payoff_circuit",
]


def _validate_probabilities(probabilities: np.ndarray | Sequence[float]) -> tuple[np.ndarray, int]:
    raw = np.asarray(probabilities)
    if raw.ndim != 1 or raw.dtype.kind not in "iuf":
        raise ValidationError("probabilities must be a real numeric 1D array.")
    probs = np.asarray(raw, dtype=np.float64)
    if probs.size < 2:
        raise ValidationError("probabilities must contain at least 2 discrete bins.")
    if not np.all(np.isfinite(probs)) or np.any(probs < -1e-12):
        raise ValidationError("probabilities must be finite and non-negative.")
    probs = np.clip(probs, 0.0, None)
    total = float(np.sum(probs))
    if not math.isfinite(total) or total <= 0.0:
        raise ValidationError("probabilities must sum to a strictly positive value.")
    probs = probs / total
    n_qubits = int(math.ceil(math.log2(probs.size)))
    if n_qubits > 12:
        raise ValidationError(
            f"Gate-level Grover-Rudolph state preparation supports up to 12 "
            f"distribution qubits (4096 bins); got {n_qubits}."
        )
    padded_size = 1 << n_qubits
    if probs.size < padded_size:
        padded = np.zeros(padded_size, dtype=np.float64)
        padded[: probs.size] = probs
        probs = padded
    return probs, n_qubits


def _gray_ucry_angles(angles: np.ndarray) -> np.ndarray:
    """Compute Mottonen Gray-code UCRY decomposition angles theta = (1/2^k) H_gray^T alpha."""
    alpha = np.asarray(angles, dtype=np.float64).reshape(-1)
    m = alpha.size
    if m == 1:
        return alpha.copy()
    # Fast Walsh-Hadamard transform (unnormalized) in O(k * 2^k)
    fwht = alpha.copy()
    step = 1
    while step < m:
        fwht_reshaped = fwht.reshape(-1, 2 * step)
        a = fwht_reshaped[:, :step].copy()
        b = fwht_reshaped[:, step:].copy()
        fwht_reshaped[:, :step] = a + b
        fwht_reshaped[:, step:] = a - b
        step <<= 1
    fwht /= float(m)
    # Permute by Gray code g_j = j ^ (j >> 1)
    indices = np.arange(m, dtype=np.int64)
    gray = indices ^ (indices >> 1)
    return fwht[gray]


def _append_ucry(
    builder: CircuitBuilder,
    controls: Sequence[int],
    target: int,
    angles: np.ndarray,
) -> None:
    """Append an exact zero-ancilla uniformly controlled RY gate using native {RY, CX}."""
    k = len(controls)
    if k == 0:
        angle = float(angles[0])
        if abs(angle) > 1e-15:
            builder.ry(angle, target)
        return

    theta = _gray_ucry_angles(angles)
    m = 1 << k
    if np.max(np.abs(theta)) <= 1e-15:
        return

    for j in range(m):
        ang = float(theta[j])
        if abs(ang) > 1e-15:
            builder.ry(ang, target)
        g_curr = j ^ (j >> 1)
        j_next = (j + 1) & (m - 1)
        g_next = j_next ^ (j_next >> 1)
        diff = g_curr ^ g_next
        bit_pos = diff.bit_length() - 1
        ctrl_qubit = controls[k - 1 - bit_pos]
        builder.cx(ctrl_qubit, target)


def _append_grover_rudolph(builder: CircuitBuilder, probs: np.ndarray, n_dist: int) -> None:
    """Append exact recursive Grover-Rudolph state preparation onto qubits 0..n_dist-1."""
    # Level 0 (qubit 0, MSB): probability mass in upper half vs total
    for level in range(n_dist):
        num_blocks = 1 << level
        block_size = 1 << (n_dist - level)
        half = block_size >> 1
        reshaped = probs.reshape(num_blocks, 2, half)
        p_left = np.sum(reshaped[:, 0, :], axis=1)
        p_right = np.sum(reshaped[:, 1, :], axis=1)
        p_total = p_left + p_right
        angles = np.zeros(num_blocks, dtype=np.float64)
        nonzero = p_total > 1e-30
        if np.any(nonzero):
            ratio = np.clip(p_right[nonzero] / p_total[nonzero], 0.0, 1.0)
            angles[nonzero] = 2.0 * np.arcsin(np.sqrt(ratio))
        controls = list(range(level))
        _append_ucry(builder, controls, level, angles)


def build_distribution_circuit(probabilities: np.ndarray | Sequence[float]) -> Circuit:
    """Build a native ``{RY, CX}`` Grover-Rudolph circuit preparing ``sum_b sqrt(p_b) |b>``.

    Parameters
    ----------
    probabilities:
        Non-negative discrete probability weights (automatically normalized and
        zero-padded to the next power of 2).

    Returns
    -------
    Circuit
        OpenQML circuit on ``ceil(log2(len(probabilities)))`` qubits using only
        native ``RY`` and ``CX`` gates with zero ancilla qubits.
    """
    probs, n_dist = _validate_probabilities(probabilities)
    builder = CircuitBuilder(n_dist)
    _append_grover_rudolph(builder, probs, n_dist)
    return builder.build()


def build_payoff_circuit(
    probabilities: np.ndarray | Sequence[float],
    payoffs: np.ndarray | Sequence[float],
) -> Circuit:
    """Build a native ``{RY, CX}`` circuit encoding a distribution and normalized payoff in [0, 1].

    Prepares ``sum_b sqrt(p_b) |b> (sqrt(1 - f_b) |0> + sqrt(f_b) |1>)`` where
    qubit ``n_dist`` is the objective qubit, so ``P(obj == 1) = sum_b p_b f_b``.
    """
    probs, n_dist = _validate_probabilities(probabilities)
    raw_f = np.asarray(payoffs)
    if raw_f.ndim != 1 or raw_f.dtype.kind not in "iuf":
        raise ValidationError("payoffs must be a real numeric 1D array.")
    vals = np.asarray(raw_f, dtype=np.float64)
    orig_len = np.asarray(probabilities).size
    if vals.size != orig_len:
        raise ValidationError(
            f"payoffs length ({vals.size}) must match probabilities length ({orig_len})."
        )
    if not np.all(np.isfinite(vals)) or np.any(vals < -1e-12) or np.any(vals > 1.0 + 1e-12):
        raise ValidationError("normalized payoffs must be finite and lie in [0, 1].")
    vals = np.clip(vals, 0.0, 1.0)
    preparation = CircuitBuilder(n_dist + 1)
    _append_grover_rudolph(preparation, probs, n_dist)
    return _with_payoff(preparation.build(), vals)


def _with_payoff(preparation: Circuit, vals: np.ndarray) -> Circuit:
    n_dist = preparation.num_qubits - 1
    if vals.size < 1 << n_dist:
        vals = np.pad(vals, (0, (1 << n_dist) - vals.size))
    builder = CircuitBuilder.from_circuit(preparation)
    payoff_angles = 2.0 * np.arcsin(np.sqrt(vals))
    _append_ucry(builder, list(range(n_dist)), n_dist, payoff_angles)
    return builder.build()


@dataclass(frozen=True)
class QuantumTailRiskResult:
    """Result of Quantum VaR and CVaR (Expected Shortfall) estimation via IQAE."""

    var: float
    cvar: float
    alpha: float
    var_threshold_index: int
    var_cdf_estimate: float
    var_cdf_interval: tuple[float, float]
    cvar_interval: tuple[float, float]
    excess_loss_iqae: IQAEResult | None
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int
    bisection_steps: int


class QuantumTailRiskEstimator:
    """End-to-end Quantum VaR and CVaR estimator (Woerner & Egger 2019 + IQAE).

    Given a discrete portfolio loss distribution ``(losses, probabilities)`` and
    confidence level ``alpha`` (e.g. ``0.95`` for 95% VaR/CVaR):

    1. Sorts losses in ascending order ``L_0 <= L_1 <= ... <= L_{M-1}``.
    2. Finds ``VaR_alpha = inf { L_k : P(L <= L_k) >= alpha }`` via binary search
       using IQAE on a native ``{RY, CX}`` payoff circuit. When the confidence
       interval straddles the threshold, the supplied discrete CDF resolves
       the decision.
    3. Estimates ``CVaR_alpha`` via the exact Rockafellar-Uryasev identity
       ``CVaR_alpha = VaR_alpha + E[max(L - VaR_alpha, 0)] / (1 - alpha)``
       using IQAE on a native ``{RY, CX}`` linear-payoff controlled-rotation circuit.
    """

    def __init__(
        self,
        *,
        epsilon: float = 0.01,
        confidence_alpha: float = 0.05,
        confint_method: str = "beta",
        shots_per_round: int = 32,
        seed: int | None = None,
    ) -> None:
        validated = IterativeQuantumAmplitudeEstimator(
            epsilon=epsilon,
            alpha=confidence_alpha,
            confint_method=confint_method,
            shots_per_round=shots_per_round,
            seed=seed,
        )
        self.epsilon = validated.epsilon
        self.confidence_alpha = validated.alpha
        self.confint_method = validated.confint_method
        self.shots_per_round = validated.shots_per_round
        self.seed = validated.seed

    def estimate(
        self,
        losses: np.ndarray | Sequence[float],
        probabilities: np.ndarray | Sequence[float],
        *,
        alpha: float = 0.95,
    ) -> QuantumTailRiskResult:
        """Estimate VaR_alpha and CVaR_alpha for a discrete loss distribution."""
        alpha_val = _validate_real_scalar(
            alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True
        )

        raw_l = np.asarray(losses)
        if raw_l.ndim != 1 or raw_l.dtype.kind not in "iuf":
            raise ValidationError("losses must be a real numeric 1D array.")
        loss_arr = np.asarray(raw_l, dtype=np.float64)
        raw_p = np.asarray(probabilities)
        prob_arr, n_dist = _validate_probabilities(raw_p)
        if loss_arr.size != raw_p.size:
            raise ValidationError(
                "losses and probabilities must be 1D arrays of equal length >= 2."
            )
        if not np.all(np.isfinite(loss_arr)):
            raise ValidationError("losses must contain only finite real values.")

        order = np.argsort(loss_arr, kind="mergesort")
        sorted_losses = loss_arr[order]
        sorted_probs = prob_arr[: raw_p.size][order]
        exact_cdf = np.cumsum(sorted_probs)

        num_bins = int(sorted_losses.size)
        n_qubits = n_dist + 1
        prepared = CircuitBuilder(n_qubits)
        _append_grover_rudolph(
            prepared, np.pad(sorted_probs, (0, (1 << n_dist) - num_bins)), n_dist
        )
        preparation = prepared.build()
        # Binary search, final CDF, and excess payoff share the confidence budget.
        query_alpha = self.confidence_alpha / (n_dist + 2)

        # Step 1: IQAE binary search for VaR_alpha = inf { L_k : F(L_k) >= alpha }
        lo = 0
        last_supported = int(np.flatnonzero(sorted_probs)[-1])
        hi = last_supported
        bisection_steps = 0
        total_oracle_queries = 0
        total_classical_bound = 0
        cdf_cache: dict[int, IQAEResult] = {}
        call_idx = 0

        def _eval_cdf(k: int) -> IQAEResult:
            nonlocal call_idx, total_oracle_queries, total_classical_bound
            if k in cdf_cache:
                return cdf_cache[k]
            indicator = np.zeros(num_bins, dtype=np.float64)
            indicator[: k + 1] = 1.0
            circ = _with_payoff(preparation, indicator)
            est_seed = None if self.seed is None else self.seed + call_idx * 1009
            call_idx += 1
            iqae = IterativeQuantumAmplitudeEstimator(
                epsilon=self.epsilon,
                alpha=query_alpha,
                confint_method=self.confint_method,
                shots_per_round=self.shots_per_round,
                seed=est_seed,
            )
            res = iqae.estimate(circ, objective_qubit=n_dist)
            total_oracle_queries += res.oracle_queries
            total_classical_bound += res.classical_queries_bound
            cdf_cache[k] = res
            return res

        while lo < hi:
            mid = (lo + hi) // 2
            res = _eval_cdf(mid)
            bisection_steps += 1
            lower, upper = res.confidence_interval
            if lower <= alpha_val <= upper:
                below_threshold = exact_cdf[mid] < alpha_val
            else:
                below_threshold = upper < alpha_val
            if not below_threshold:
                hi = mid
            else:
                lo = mid + 1

        var_idx = lo
        if var_idx in cdf_cache:
            var_cdf_res = cdf_cache[var_idx]
        else:
            var_cdf_res = _eval_cdf(var_idx)
            bisection_steps += 1
        var_val = float(sorted_losses[var_idx])

        # Step 2: Quantum CVaR via exact Rockafellar-Uryasev excess-loss IQAE
        max_loss = float(sorted_losses[last_supported])
        span = max_loss - var_val
        if span == 0.0:
            cvar_val = var_val
            cvar_ci = (var_val, var_val)
            excess_res: IQAEResult | None = None
        else:
            support = np.clip(sorted_losses, var_val, max_loss)
            if math.isfinite(span):
                excess_norm = (support - var_val) / span
            else:
                scale = max(abs(var_val), abs(max_loss))
                lower = var_val / scale
                excess_norm = (support / scale - lower) / (max_loss / scale - lower)
            cvar_circ = _with_payoff(preparation, np.clip(excess_norm, 0.0, 1.0))
            est_seed = None if self.seed is None else self.seed + call_idx * 1009
            iqae = IterativeQuantumAmplitudeEstimator(
                epsilon=self.epsilon,
                alpha=query_alpha,
                confint_method=self.confint_method,
                shots_per_round=self.shots_per_round,
                seed=est_seed,
            )
            excess_res = iqae.estimate(cvar_circ, objective_qubit=n_dist)
            total_oracle_queries += excess_res.oracle_queries
            total_classical_bound += excess_res.classical_queries_bound

            def cvar_at(payoff_amplitude: float) -> float:
                tail_fraction = min(1.0, payoff_amplitude / (1.0 - alpha_val))
                return (1.0 - tail_fraction) * var_val + tail_fraction * max_loss

            cvar_val = cvar_at(excess_res.amplitude)
            cvar_ci = tuple(cvar_at(bound) for bound in excess_res.confidence_interval)

        speedup = float(total_classical_bound) / float(max(1, total_oracle_queries))
        return QuantumTailRiskResult(
            var=var_val,
            cvar=cvar_val,
            alpha=alpha_val,
            var_threshold_index=var_idx,
            var_cdf_estimate=float(var_cdf_res.amplitude),
            var_cdf_interval=var_cdf_res.confidence_interval,
            cvar_interval=cvar_ci,
            excess_loss_iqae=excess_res,
            oracle_queries=total_oracle_queries,
            classical_queries_bound=total_classical_bound,
            quantum_speedup_ratio=speedup,
            num_qubits=n_qubits,
            bisection_steps=bisection_steps,
        )


@dataclass(frozen=True)
class QuantumPortfolioCVaRResult:
    r"""Multi-asset portfolio VaR/CVaR (IQAE) with exact Euler-homogeneity risk attribution."""

    var: float
    cvar: float
    analytical_var: float
    analytical_cvar: float
    alpha: float
    marginal_cvar: np.ndarray
    component_cvar: np.ndarray
    percentage_risk_contribution: np.ndarray
    euler_allocation_error: float
    oracle_queries: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumPortfolioCVaRDecomposer:
    r"""Quantum Portfolio Tail-Risk (VaR/CVaR) & Euler Risk Attribution via IQAE.

    Encodes the multi-asset portfolio loss distribution
    :math:`L = -w^T R \sim \mathcal{N}(-w^T \mu, w^T \Sigma w)` into a native
    :math:`\{\mathrm{RY}, \mathrm{CX}\}` Grover-Rudolph amplitude register,
    runs quantum bisection + IQAE (Woerner & Egger, *npj Quantum Information* 5,
    15, 2019) to estimate :math:`\mathrm{VaR}_\alpha` and
    :math:`\mathrm{CVaR}_\alpha`, and computes exact Euler-homogeneity
    **Marginal CVaR** and **Component CVaR** per asset satisfying
    :math:`\sum_{i=1}^N w_i \partial_{w_i} \mathrm{CVaR}_\alpha = \mathrm{CVaR}_\alpha`.
    """

    def __init__(
        self,
        num_qubits: int = 6,
        epsilon: float = 0.008,
        alpha: float = 0.95,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 128,
        seed: int = 42,
    ) -> None:
        self.num_qubits = int(num_qubits)
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = int(seed)

    @staticmethod
    def _norm_inv(p: float) -> float:
        lo, hi = -8.0, 8.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
            if cdf < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def decompose(
        self,
        weights: Sequence[float] | np.ndarray,
        mean_returns: Sequence[float] | np.ndarray,
        covariance: np.ndarray,
        *,
        alpha: float | None = None,
    ) -> QuantumPortfolioCVaRResult:
        """Compute quantum IQAE portfolio VaR/CVaR and Euler Component CVaR attribution."""
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        mu = np.asarray(mean_returns, dtype=np.float64).reshape(-1)
        cov = np.asarray(covariance, dtype=np.float64)
        n = w.shape[0]
        if n < 1 or mu.shape != (n,) or cov.shape != (n, n):
            raise ValidationError("weights, mean_returns, and covariance dimensions must match.")
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(cov))):
            raise ValidationError("weights, mean_returns, and covariance must be finite.")
        if not np.allclose(cov, cov.T, atol=1e-6, rtol=1e-5):
            raise ValidationError("covariance must be symmetric.")
        cov_sym = 0.5 * (cov + cov.T)
        eigs = np.linalg.eigvalsh(cov_sym)
        max_abs_eig = float(np.max(np.abs(eigs))) if eigs.size > 0 else 0.0
        min_eig = float(eigs[0])
        if min_eig < -1e-10 * max(1.0, max_abs_eig):
            raise ValidationError(
                f"covariance must be positive semidefinite (min eigenvalue {min_eig:.3e})."
            )
        a_lvl = self.alpha if alpha is None else float(alpha)
        if not (0.5 <= a_lvl < 1.0):
            raise ValidationError("alpha must be in [0.5, 1.0).")

        mean_loss = float(-np.dot(w, mu))
        var_loss = float(w @ cov_sym @ w)
        if var_loss <= 1e-18:
            raise ValidationError("Portfolio loss variance w^T Sigma w must be strictly positive.")
        std_loss = math.sqrt(var_loss)

        z_a = self._norm_inv(a_lvl)
        phi_z = math.exp(-0.5 * z_a * z_a) / math.sqrt(2.0 * math.pi)
        tail_mult = phi_z / (1.0 - a_lvl)
        ana_var = mean_loss + std_loss * z_a
        ana_cvar = mean_loss + std_loss * tail_mult

        n_bins = 1 << self.num_qubits
        edges = np.linspace(-4.5, 4.5, n_bins + 1, dtype=np.float64)
        z_mid = 0.5 * (edges[:-1] + edges[1:])
        cdf_vals = np.array(
            [0.5 * (1.0 + math.erf(float(e) / math.sqrt(2.0))) for e in edges], dtype=np.float64
        )
        probs = np.maximum(np.diff(cdf_vals), 0.0)
        probs /= float(np.sum(probs))
        loss_grid = mean_loss + std_loss * z_mid

        estimator = QuantumTailRiskEstimator(
            epsilon=self.epsilon,
            confidence_alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        qres = estimator.estimate(loss_grid, probs, alpha=a_lvl)

        sigma_w = cov_sym @ w
        eff_tail_mult = (qres.cvar - mean_loss) / std_loss
        marginal_cvar = -mu + (eff_tail_mult / std_loss) * sigma_w
        component_cvar = w * marginal_cvar
        euler_err = abs(float(np.sum(component_cvar)) - qres.cvar)
        denom = qres.cvar if abs(qres.cvar) > 1e-15 else 1.0
        pct_contrib = component_cvar / denom

        return QuantumPortfolioCVaRResult(
            var=float(qres.var),
            cvar=float(qres.cvar),
            analytical_var=float(ana_var),
            analytical_cvar=float(ana_cvar),
            alpha=a_lvl,
            marginal_cvar=marginal_cvar,
            component_cvar=component_cvar,
            percentage_risk_contribution=pct_contrib,
            euler_allocation_error=float(euler_err),
            oracle_queries=int(qres.oracle_queries),
            quantum_speedup_ratio=float(qres.quantum_speedup_ratio),
            num_qubits=int(qres.num_qubits),
        )


def _weighted_var_cvar_tail_weights(
    losses: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> tuple[float, float, np.ndarray]:
    """Compute exact discrete alpha-VaR, Rockafellar-Uryasev CVaR, and normalized tail weights.

    Returns ``(var_alpha, cvar_alpha, tail_weights)`` where ``tail_weights >= 0``,
    ``sum(tail_weights) == 1.0``, and ``float(tail_weights @ losses) == cvar_alpha``
    identically (including under tied-at-VaR loss distributions).
    """
    n = losses.shape[0]
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = w / w_sum

    order = np.argsort(losses, kind="mergesort")
    sorted_l = losses[order]
    sorted_w = w[order]
    cdf = np.cumsum(sorted_w)
    idx = int(np.searchsorted(cdf, alpha - 1e-12, side="left"))
    idx = min(max(idx, 0), n - 1)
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
    if tw_sum > 1e-15:
        tail_w = tail_w / tw_sum
    else:
        tail_w = w.copy()
    return var_alpha, cvar_alpha, tail_w


@dataclass(frozen=True)
class FactorCVaRAllocationResult:
    """Institutional Rockafellar-Uryasev + Quantum IQAE CVaR allocation and Euler risk report."""

    weights: np.ndarray
    expected_return: float
    empirical_var: float
    empirical_cvar: float
    quantum_var: float
    quantum_cvar: float
    marginal_cvar: np.ndarray
    component_cvar: np.ndarray
    euler_allocation_error: float
    quantum_oracle_queries: int
    quantum_speedup_ratio: float
    alpha: float


class QuantumFactorCVaRAllocator:
    """Convex Rockafellar-Uryasev CVaR allocator with IQAE tail verification & Euler attribution.

    Solves the exact convex CVaR-return problem:
        min_{w in Delta_box, eta}  eta + (1 / ((1 - alpha) * T)) * sum_t max(-r_t^T w - eta, 0) -
        lam * mu^T w
    via smoothed Nesterov/projected-gradient optimization with capped simplex projection,
    then certifies tail VaR/CVaR via Iterative Quantum Amplitude Estimation (IQAE) and
    computes exact Euler Component CVaR attribution (sum_i w_i * MCVaR_i == CVaR).
    """

    def __init__(
        self,
        *,
        alpha: float = 0.95,
        return_weight: float = 0.5,
        max_weight: float = 0.5,
        num_qubits: int = 5,
        epsilon: float = 0.02,
        seed: int = 0,
    ) -> None:
        if not (0.5 <= float(alpha) < 1.0):
            raise ValidationError("alpha must be in [0.5, 1.0).")
        if float(return_weight) < 0.0:
            raise ValidationError("return_weight must be >= 0.")
        if not (0.0 < float(max_weight) <= 1.0):
            raise ValidationError("max_weight must be in (0, 1].")
        self.alpha = float(alpha)
        self.return_weight = float(return_weight)
        self.max_weight = float(max_weight)
        self.num_qubits = int(num_qubits)
        self.epsilon = float(epsilon)
        self.seed = int(seed)

    @staticmethod
    def _project_capped_simplex(v: np.ndarray, cap: float) -> np.ndarray:
        """Exact Euclidean projection onto {w: 0 <= w_i <= cap, sum(w) = 1} via bisection."""
        n = v.shape[0]
        if n * cap < 1.0 - 1e-12:
            raise ValidationError(f"Infeasible cap={cap} for n={n} assets (n*cap < 1).")
        lo = float(np.min(v)) - cap - 1.0
        hi = float(np.max(v)) + 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            s = float(np.sum(np.clip(v - mid, 0.0, cap)))
            if s > 1.0:
                lo = mid
            else:
                hi = mid
        w = np.clip(v - 0.5 * (lo + hi), 0.0, cap)
        tot = float(np.sum(w))
        return w / tot if tot > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    def allocate(
        self,
        returns: np.ndarray,
        *,
        max_iter: int = 400,
    ) -> FactorCVaRAllocationResult:
        """Optimize CVaR-constrained portfolio weights and run IQAE + Euler risk attribution."""
        R = np.asarray(returns, dtype=np.float64)
        if R.ndim != 2 or R.shape[0] < 10 or R.shape[1] < 2:
            raise ValidationError("returns must be a 2D array of shape (T >= 10, N >= 2).")
        if not np.all(np.isfinite(R)):
            raise ValidationError("returns must be finite.")
        T, N = R.shape
        if N * self.max_weight < 1.0 - 1e-12:
            raise ValidationError(
                f"Infeasible max_weight={self.max_weight} for N={N} assets (N * max_weight < 1)."
            )
        cap = self.max_weight
        unif_w = np.full(T, 1.0 / T, dtype=np.float64)
        mu = np.mean(R, axis=0)
        losses_mat = -R  # (T, N)

        # Solve exact Rockafellar-Uryasev CVaR LP when scipy is available; otherwise
        # fall back to normalized exact-subgradient projection on the capped simplex.
        best_w: np.ndarray | None = None
        try:
            from scipy import sparse
            from scipy.optimize import linprog

            inv_tail = 1.0 / ((1.0 - self.alpha) * float(T))
            c = np.concatenate(
                [
                    -self.return_weight * mu,
                    np.array([1.0], dtype=np.float64),
                    np.full(T, inv_tail, dtype=np.float64),
                ]
            )
            # Constraints: losses_mat @ w - eta - u <= 0
            a_ub = sparse.hstack(
                [
                    sparse.csc_matrix(losses_mat),
                    sparse.csc_matrix(-np.ones((T, 1), dtype=np.float64)),
                    -sparse.eye(T, format="csc", dtype=np.float64),
                ],
                format="csc",
            )
            b_ub = np.zeros(T, dtype=np.float64)
            a_eq = sparse.csc_matrix(
                (np.ones(N, dtype=np.float64), (np.zeros(N, dtype=np.int64), np.arange(N))),
                shape=(1, N + 1 + T),
            )
            b_eq = np.array([1.0], dtype=np.float64)
            bounds = [(0.0, cap)] * N + [(None, None)] + [(0.0, None)] * T
            lp_res = linprog(
                c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs"
            )
            if lp_res.success and lp_res.x is not None and np.all(np.isfinite(lp_res.x[:N])):
                best_w = self._project_capped_simplex(
                    np.asarray(lp_res.x[:N], dtype=np.float64), cap
                )
        except Exception:
            best_w = None

        if best_w is None:
            w = np.full(N, 1.0 / N, dtype=np.float64)
            w_avg = w.copy()
            best_obj = float("inf")
            best_w = w.copy()
            for step in range(1, int(max_iter) + 1):
                port_loss = losses_mat @ w
                _, cvar_w, tail_w = _weighted_var_cvar_tail_weights(port_loss, unif_w, self.alpha)
                obj_w = cvar_w - self.return_weight * float(np.dot(w, mu))
                if obj_w < best_obj:
                    best_obj = obj_w
                    best_w = w.copy()

                grad_w = tail_w @ losses_mat - self.return_weight * mu
                g_norm = float(np.linalg.norm(grad_w))
                if g_norm > 1e-12:
                    lr = 0.25 / (g_norm * math.sqrt(float(step)))
                    w = self._project_capped_simplex(w - lr * grad_w, cap)
                w_avg = (w_avg * (step - 1) + w) / step

                l_cur = losses_mat @ w_avg
                _, cvar_cur, _ = _weighted_var_cvar_tail_weights(l_cur, unif_w, self.alpha)
                obj_cur = cvar_cur - self.return_weight * float(np.dot(w_avg, mu))
                if obj_cur < best_obj:
                    best_obj = obj_cur
                    best_w = w_avg.copy()

        # Exact empirical VaR/CVaR & Euler Component CVaR decomposition with tie-splitting
        port_losses = losses_mat @ best_w
        emp_var, emp_cvar, tail_weights = _weighted_var_cvar_tail_weights(
            port_losses, unif_w, self.alpha
        )
        marginal_cvar = tail_weights @ losses_mat
        component_cvar = best_w * marginal_cvar
        euler_err = abs(float(np.sum(component_cvar)) - emp_cvar)

        # Quantum IQAE certification on discretized empirical loss distribution
        n_bins = 1 << self.num_qubits
        lo_l, hi_l = float(np.min(port_losses)), float(np.max(port_losses))
        if hi_l - lo_l < 1e-12:
            hi_l = lo_l + 1e-6
        counts, edges = np.histogram(port_losses, bins=n_bins, range=(lo_l, hi_l))
        probs = counts.astype(np.float64) / float(T)
        mids = 0.5 * (edges[:-1] + edges[1:])
        q_est = QuantumTailRiskEstimator(
            epsilon=self.epsilon,
            confidence_alpha=0.05,
            shots_per_round=128,
            seed=self.seed,
        )
        q_res = q_est.estimate(mids, probs, alpha=self.alpha)

        return FactorCVaRAllocationResult(
            weights=best_w,
            expected_return=float(np.dot(best_w, mu)),
            empirical_var=emp_var,
            empirical_cvar=emp_cvar,
            quantum_var=float(q_res.var),
            quantum_cvar=float(q_res.cvar),
            marginal_cvar=marginal_cvar,
            component_cvar=component_cvar,
            euler_allocation_error=float(euler_err),
            quantum_oracle_queries=int(q_res.oracle_queries),
            quantum_speedup_ratio=float(q_res.quantum_speedup_ratio),
            alpha=self.alpha,
        )


@dataclass(frozen=True)
class RegimeKellyResult:
    """Result of Hidden Markov Regime-Switching Fractional-Kelly + CVaR portfolio allocation."""

    weights: np.ndarray
    regime_probabilities: np.ndarray
    transition_matrix: np.ndarray
    regime_means: np.ndarray
    regime_volatilities: np.ndarray
    expected_log_growth: float
    portfolio_var_95: float
    portfolio_cvar_95: float
    regime_sharpe_ratio: float
    num_regimes: int


class QuantumRegimeKellyAllocator:
    """Hidden Markov Regime-Switching Fractional-Kelly + CVaR-Constrained Portfolio Optimizer.

    1. Fits a ``K``-state multivariate Gaussian Hidden Markov Model via log-space Baum-Welch EM
       with ridge-regularized regime covariances to identify latent market regimes (e.g. Low-Vol
       Expansion vs High-Vol Stress) and filtered terminal regime probabilities ``pi_T``.
    2. Maximizes the regime-mixture fractional-Kelly log-growth objective penalized by exact
       Rockafellar-Uryasev tail CVaR over the long-only simplex:
       ``max_{w in Delta_d} sum_k pi_k E_k[log(1 + kappa * w^T r)] - lambda_cvar * CVaR_alpha(w)``.
    """

    def __init__(
        self,
        *,
        num_regimes: int = 2,
        kelly_fraction: float = 0.5,
        cvar_alpha: float = 0.95,
        cvar_penalty: float = 1.5,
        max_em_iters: int = 40,
        max_opt_iters: int = 250,
    ) -> None:
        if num_regimes < 2:
            raise ValidationError("num_regimes must be >= 2.")
        if kelly_fraction <= 0.0 or not (0.5 < cvar_alpha < 1.0) or cvar_penalty < 0.0:
            raise ValidationError("Invalid kelly_fraction, cvar_alpha, or cvar_penalty.")
        self.num_regimes = int(num_regimes)
        self.kelly_fraction = float(kelly_fraction)
        self.cvar_alpha = float(cvar_alpha)
        self.cvar_penalty = float(cvar_penalty)
        self.max_em_iters = int(max_em_iters)
        self.max_opt_iters = int(max_opt_iters)

    @staticmethod
    def _project_simplex(v: np.ndarray) -> np.ndarray:
        """Exact Duchi et al. (2008) Euclidean projection onto the probability simplex."""
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, len(v) + 1)
        cond = u - cssv / ind > 0
        rho = int(ind[cond][-1])
        theta = cssv[rho - 1] / float(rho)
        return np.maximum(v - theta, 0.0)

    def _fit_hmm(
        self, returns: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        T, D = returns.shape
        K = self.num_regimes
        # Deterministic quantile initialization on realized cross-sectional volatility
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
        for _ in range(self.max_em_iters):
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

            # Log-space forward pass
            log_trans = np.log(np.maximum(trans, 1e-12))
            log_alpha = np.empty((T, K), dtype=np.float64)
            log_alpha[0] = np.log(np.maximum(pi0, 1e-12)) + log_emit[0]
            for t in range(1, T):
                m_prev = log_alpha[t - 1][:, None] + log_trans
                mx = np.max(m_prev, axis=0)
                log_alpha[t] = (
                    mx + np.log(np.sum(np.exp(m_prev - mx[None, :]), axis=0)) + log_emit[t]
                )

            # Log-space backward pass
            log_beta = np.zeros((T, K), dtype=np.float64)
            for t in range(T - 2, -1, -1):
                m_next = log_trans + (log_emit[t + 1] + log_beta[t + 1])[None, :]
                mx = np.max(m_next, axis=1)
                log_beta[t] = mx + np.log(np.sum(np.exp(m_next - mx[:, None]), axis=1))

            log_gamma = log_alpha + log_beta
            lg_max = np.max(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma - lg_max)
            gamma /= np.maximum(np.sum(gamma, axis=1, keepdims=True), 1e-15)

            # Transition updates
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

        # Next-period predictive regime probabilities pi_{T+1} = gamma[-1] @ trans
        pi_next = gamma[-1] @ trans
        pi_next = np.maximum(pi_next, 0.0)
        pi_next /= max(float(np.sum(pi_next)), 1e-15)
        return pi_next, trans, means, covs, gamma

    def allocate(self, returns: np.ndarray) -> RegimeKellyResult:
        """Fit HMM regimes and solve fractional-Kelly + CVaR-penalized allocation."""
        r = np.asarray(returns, dtype=np.float64)
        if r.ndim != 2 or r.shape[0] < 10 or r.shape[1] < 2:
            raise ValidationError(
                "returns must be a 2D array with at least 10 periods and 2 assets."
            )
        if not np.all(np.isfinite(r)):
            raise ValidationError("returns must contain only finite values.")
        T, D = r.shape
        pi_next, trans, means, covs, gamma = self._fit_hmm(r)

        # Regime-weighted sample probabilities for Kelly + CVaR objective
        sample_w = np.zeros(T, dtype=np.float64)
        for k in range(self.num_regimes):
            gk = gamma[:, k]
            gk_sum = max(float(np.sum(gk)), 1e-12)
            sample_w += pi_next[k] * (gk / gk_sum)
        sample_w /= max(float(np.sum(sample_w)), 1e-15)

        w = np.full(D, 1.0 / D, dtype=np.float64)
        kappa = self.kelly_fraction
        lr = 0.25
        for step in range(self.max_opt_iters):
            port_r = r @ w
            # Fractional-Kelly growth gradient: E[kappa * r / (1 + kappa * w^T r)]
            denom = np.maximum(1.0 + kappa * port_r, 1e-4)
            grad_kelly = (sample_w * (kappa / denom)) @ r

            # Exact regime-weighted CVaR subgradient
            losses = -port_r
            _, _, tail_w = _weighted_var_cvar_tail_weights(losses, sample_w, self.cvar_alpha)
            grad_cvar = -(tail_w @ r)

            grad = grad_kelly - self.cvar_penalty * grad_cvar
            step_size = lr / math.sqrt(1.0 + 0.05 * step)
            w_new = self._project_simplex(w + step_size * grad)
            if float(np.linalg.norm(w_new - w)) < 1e-8:
                w = w_new
                break
            w = w_new

        port_r = r @ w
        exp_log_growth = float(np.sum(sample_w * np.log(np.maximum(1.0 + kappa * port_r, 1e-6))))
        losses = -port_r
        var95, cvar95, _ = _weighted_var_cvar_tail_weights(losses, sample_w, self.cvar_alpha)
        mean_r = float(np.sum(sample_w * port_r))
        std_r = math.sqrt(max(float(np.sum(sample_w * ((port_r - mean_r) ** 2))), 1e-12))
        sharpe = mean_r / std_r
        reg_vols = np.array(
            [math.sqrt(max(float(np.trace(covs[k])) / D, 0.0)) for k in range(self.num_regimes)],
            dtype=np.float64,
        )

        return RegimeKellyResult(
            weights=w,
            regime_probabilities=pi_next,
            transition_matrix=trans,
            regime_means=means,
            regime_volatilities=reg_vols,
            expected_log_growth=exp_log_growth,
            portfolio_var_95=var95,
            portfolio_cvar_95=cvar95,
            regime_sharpe_ratio=sharpe,
            num_regimes=self.num_regimes,
        )
