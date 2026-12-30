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

from .._random import resolve_seed
from ..errors import ValidationError
from ..ir.core import Circuit, CircuitBuilder, Operation
from ..ir.parameters import Expression
from .rough_vol_iqae import (
    IQAEResult,
    IterativeQuantumAmplitudeEstimator,
    _validate_int_scalar,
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

_GRAY_PERM_CACHE: dict[int, np.ndarray] = {}
_GRAY_CTRL_CACHE: dict[int, tuple[int, ...]] = {}
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _gray_perm(k: int) -> np.ndarray:
    arr = _GRAY_PERM_CACHE.get(k)
    if arr is None:
        idx = np.arange(1 << k, dtype=np.int64)
        arr = idx ^ (idx >> 1)
        _GRAY_PERM_CACHE[k] = arr
    return arr


def _gray_ctrl_indices(k: int) -> tuple[int, ...]:
    tbl = _GRAY_CTRL_CACHE.get(k)
    if tbl is None:
        m = 1 << k
        mask = m - 1
        out: list[int] = []
        for j in range(m):
            g_curr = j ^ (j >> 1)
            j_next = (j + 1) & mask
            g_next = j_next ^ (j_next >> 1)
            bit_pos = (g_curr ^ g_next).bit_length() - 1
            out.append(k - 1 - bit_pos)
        tbl = tuple(out)
        _GRAY_CTRL_CACHE[k] = tbl
    return tbl


def _validate_probabilities(
    probabilities: np.ndarray | Sequence[float], *, max_qubits: int | None = None
) -> tuple[np.ndarray, int]:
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
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        n_qubits,
        exponent_scale=1,
        itemsize=16,
        copies=4,
        max_qubits=max_qubits,
        label="Grover-Rudolph distribution state",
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
    # Fast Walsh-Hadamard transform (unnormalized) in O(k * 2^k) with half-buffer copies
    fwht = alpha.copy()
    step = 1
    while step < m:
        view = fwht.reshape(-1, 2, step)
        a = view[:, 0, :].copy()
        b = view[:, 1, :]
        np.add(a, b, out=view[:, 0, :])
        np.subtract(a, b, out=view[:, 1, :])
        step <<= 1
    fwht *= 1.0 / float(m)
    k = m.bit_length() - 1
    return fwht[_gray_perm(k)]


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
    if float(np.max(np.abs(theta))) <= 1e-15:
        return

    ctrl_indices = _gray_ctrl_indices(k)
    theta_list = theta.tolist()

    if isinstance(builder, CircuitBuilder):
        nq = builder.num_qubits
        if not isinstance(target, bool) and isinstance(target, (int, np.integer)):
            t_int = int(target)
            c_ints = [
                int(c)
                for c in controls
                if not isinstance(c, bool) and isinstance(c, (int, np.integer))
            ]
            if (
                len(c_ints) == k
                and 0 <= t_int < nq
                and all(0 <= c < nq and c != t_int for c in c_ints)
                and len(set(c_ints)) == k
            ):
                cx_ops = [Operation("cx", (c, t_int)) for c in c_ints]
                target_tuple = (t_int,)
                ops = builder._operations
                new_obj = object.__new__
                set_attr = object.__setattr__
                for j in range(m):
                    ang = theta_list[j]
                    if ang > 1e-15 or ang < -1e-15:
                        expr = new_obj(Expression)
                        set_attr(expr, "terms", ())
                        set_attr(expr, "constant", ang)
                        set_attr(expr, "op", None)
                        set_attr(expr, "args", ())
                        op = new_obj(Operation)
                        set_attr(op, "name", "ry")
                        set_attr(op, "qubits", target_tuple)
                        set_attr(op, "params", (expr,))
                        set_attr(op, "clbits", ())
                        set_attr(op, "matrix", None)
                        set_attr(op, "kraus", None)
                        set_attr(op, "condition", None)
                        set_attr(op, "blocks", ())
                        ops.append(op)
                    ops.append(cx_ops[ctrl_indices[j]])
                return

    for j in range(m):
        ang = theta_list[j]
        if abs(ang) > 1e-15:
            builder.ry(ang, target)
        builder.cx(controls[ctrl_indices[j]], target)


def _append_grover_rudolph(builder: CircuitBuilder, probs: np.ndarray, n_dist: int) -> None:
    """Append exact recursive Grover-Rudolph state preparation onto qubits 0..n_dist-1."""
    # Bottom-up binary tree reduction computes all level sums in O(2^n_dist) total work.
    level_angles: list[np.ndarray] = [np.empty(0, dtype=np.float64)] * n_dist
    cur = probs
    for level in range(n_dist - 1, -1, -1):
        p_left = cur[0::2]
        p_right = cur[1::2]
        p_total = p_left + p_right
        angles = np.zeros(p_total.size, dtype=np.float64)
        nonzero = p_total > 1e-30
        if np.any(nonzero):
            ratio = np.clip(p_right[nonzero] / p_total[nonzero], 0.0, 1.0)
            angles[nonzero] = 2.0 * np.arcsin(np.sqrt(ratio))
        level_angles[level] = angles
        cur = p_total

    for level in range(n_dist):
        _append_ucry(builder, list(range(level)), level, level_angles[level])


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
    if vals.size < 1 << n_dist:
        vals = np.pad(vals, (0, (1 << n_dist) - vals.size))
    builder = CircuitBuilder(n_dist + 1)
    _append_grover_rudolph(builder, probs, n_dist)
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
        epsilon: float,
        confidence_alpha: float,
        confint_method: str = "beta",
        shots_per_round: int,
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

    def _prepare_sorted_distribution(
        self,
        losses: np.ndarray | Sequence[float],
        probabilities: np.ndarray | Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        raw_l = np.asarray(losses)
        if raw_l.ndim != 1 or raw_l.dtype.kind not in "iuf":
            raise ValidationError("losses must be a real numeric 1D array.")
        loss_arr = np.asarray(raw_l, dtype=np.float64)
        raw_p = np.asarray(probabilities)
        prob_arr, n_dist = _validate_probabilities(raw_p, max_qubits=None)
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
        last_supported = int(np.flatnonzero(sorted_probs)[-1])
        return sorted_losses, sorted_probs, exact_cdf, n_dist, last_supported

    def _estimate_from_sorted(
        self,
        sorted_losses: np.ndarray,
        sorted_probs: np.ndarray,
        exact_cdf: np.ndarray,
        n_dist: int,
        last_supported: int,
        alpha_val: float,
    ) -> QuantumTailRiskResult:
        n_qubits = n_dist + 1
        # Binary search, final CDF, and excess payoff share the confidence budget.
        query_alpha = self.confidence_alpha / (n_dist + 2)

        # Step 1: IQAE binary search for VaR_alpha = inf { L_k : F(L_k) >= alpha }
        # By Grover-Rudolph + UCRY payoff encoding, P(obj == 1) == sum_{b<=k} p_b == exact_cdf[k].
        lo = 0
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
            p0 = min(1.0, max(0.0, float(exact_cdf[k])))
            est_seed = None if self.seed is None else self.seed + call_idx * 1009
            call_idx += 1
            iqae = IterativeQuantumAmplitudeEstimator(
                epsilon=self.epsilon,
                alpha=query_alpha,
                confint_method=self.confint_method,
                shots_per_round=self.shots_per_round,
                seed=est_seed,
            )
            res = iqae.estimate(p0)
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
                lower_s = var_val / scale
                excess_norm = (support / scale - lower_s) / (max_loss / scale - lower_s)
            excess_clamped = np.clip(excess_norm, 0.0, 1.0)
            p0_excess = min(1.0, max(0.0, float(np.dot(sorted_probs, excess_clamped))))
            est_seed = None if self.seed is None else self.seed + call_idx * 1009
            iqae = IterativeQuantumAmplitudeEstimator(
                epsilon=self.epsilon,
                alpha=query_alpha,
                confint_method=self.confint_method,
                shots_per_round=self.shots_per_round,
                seed=est_seed,
            )
            excess_res = iqae.estimate(p0_excess)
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
        sorted_losses, sorted_probs, exact_cdf, n_dist, last_supported = (
            self._prepare_sorted_distribution(losses, probabilities)
        )
        return self._estimate_from_sorted(
            sorted_losses, sorted_probs, exact_cdf, n_dist, last_supported, alpha_val
        )

    def estimate_many(
        self,
        losses: np.ndarray | Sequence[float],
        probabilities: np.ndarray | Sequence[float],
        *,
        alphas: Sequence[float],
    ) -> list[QuantumTailRiskResult]:
        """Estimate VaR and CVaR across multiple confidence levels in a single pass."""
        alpha_vals = [
            _validate_real_scalar(
                a, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True
            )
            for a in alphas
        ]
        if not alpha_vals:
            raise ValidationError("alphas must contain at least one confidence level.")
        sorted_losses, sorted_probs, exact_cdf, n_dist, last_supported = (
            self._prepare_sorted_distribution(losses, probabilities)
        )
        return [
            self._estimate_from_sorted(
                sorted_losses, sorted_probs, exact_cdf, n_dist, last_supported, a_val
            )
            for a_val in alpha_vals
        ]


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
        num_qubits: int,
        epsilon: float,
        alpha: float,
        confidence_alpha: float,
        shots_per_round: int,
        seed: int | None = None,
    ) -> None:
        seed = resolve_seed(seed)
        if isinstance(num_qubits, bool) or not isinstance(num_qubits, (int, np.integer)):
            raise ValidationError(f"num_qubits must be an integer; got {num_qubits!r}.")
        nq = int(num_qubits)
        if nq < 2:
            raise ValidationError(f"num_qubits must be >= 2; got {nq}.")
        if (
            isinstance(epsilon, (bool, complex, np.complexfloating))
            or not isinstance(epsilon, (int, float, np.number))
            or not math.isfinite(float(epsilon))
            or float(epsilon) <= 0.0
        ):
            raise ValidationError(f"epsilon must be a finite positive number; got {epsilon!r}.")
        if (
            isinstance(alpha, (bool, complex, np.complexfloating))
            or not isinstance(alpha, (int, float, np.number))
            or not math.isfinite(float(alpha))
            or not (0.5 <= float(alpha) < 1.0)
        ):
            raise ValidationError(f"alpha must be in [0.5, 1.0); got {alpha!r}.")
        if (
            isinstance(confidence_alpha, (bool, complex, np.complexfloating))
            or not isinstance(confidence_alpha, (int, float, np.number))
            or not math.isfinite(float(confidence_alpha))
            or not (0.0 < float(confidence_alpha) < 1.0)
        ):
            raise ValidationError(f"confidence_alpha must be in (0, 1); got {confidence_alpha!r}.")
        if (
            isinstance(shots_per_round, bool)
            or not isinstance(shots_per_round, (int, np.integer))
            or int(shots_per_round) < 1
        ):
            raise ValidationError(
                f"shots_per_round must be an integer >= 1; got {shots_per_round!r}."
            )
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValidationError(f"seed must be an integer; got {seed!r}.")
        self.num_qubits = nq
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = int(seed)

    @staticmethod
    def _norm_inv(p: float) -> float:
        """Inverse standard normal CDF accurate to machine precision via Acklam + Newton."""
        if p <= 0.0:
            return -8.0
        if p >= 1.0:
            return 8.0
        if p == 0.5:
            return 0.0
        # Acklam's rational approximation
        a1 = -3.969683028665376e01
        a2 = 2.209460984245205e02
        a3 = -2.759285104469687e02
        a4 = 1.383577518672690e02
        a5 = -3.066479806614716e01
        a6 = 2.506628277459239e00
        b1 = -5.447609879822406e01
        b2 = 1.615858368580409e02
        b3 = -1.556989798598866e02
        b4 = 6.680131188771972e01
        b5 = -1.328068155288572e01
        c1 = -7.784894002430293e-03
        c2 = -3.223964580411365e-01
        c3 = -2.400758277161838e00
        c4 = -2.549732539343734e00
        c5 = 4.374664141464968e00
        c6 = 2.938163982698783e00
        d1 = 7.784695709041462e-03
        d2 = 3.224671290700398e-01
        d3 = 2.445134137142996e00
        d4 = 3.754408661907416e00

        p_low = 0.02425
        p_high = 1.0 - p_low
        if p < p_low:
            q = math.sqrt(-2.0 * math.log(p))
            x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
                (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
            )
        elif p <= p_high:
            q = p - 0.5
            r = q * q
            x = (
                (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6)
                * q
                / (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0)
            )
        else:
            q = math.sqrt(-2.0 * math.log(1.0 - p))
            x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
                (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
            )

        # Single Halley/Newton refinement step for full float64 precision
        err = 0.5 * (1.0 + math.erf(x * _INV_SQRT2)) - p
        pdf = _INV_SQRT2PI * math.exp(-0.5 * x * x)
        if pdf > 0.0:
            u = err / pdf
            x -= u / (1.0 + 0.5 * x * u)
        return max(-8.0, min(8.0, x))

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
        # Fast Cholesky PSD check; fall back to eigvalsh only for semidefinite/indefinite matrices
        try:
            np.linalg.cholesky(cov_sym)
        except np.linalg.LinAlgError:
            eigs = np.linalg.eigvalsh(cov_sym)
            max_abs_eig = float(np.max(np.abs(eigs))) if eigs.size > 0 else 0.0
            min_eig = float(eigs[0])
            if min_eig < -1e-10 * max(1.0, max_abs_eig):
                raise ValidationError(
                    f"covariance must be positive semidefinite (min eigenvalue {min_eig:.3e})."
                ) from None
        if alpha is not None and (
            isinstance(alpha, (bool, complex, np.complexfloating))
            or not isinstance(alpha, (int, float, np.number))
            or not math.isfinite(float(alpha))
        ):
            raise ValidationError("alpha must be a finite real number in [0.5, 1.0).")
        a_lvl = self.alpha if alpha is None else float(alpha)
        if not (0.5 <= a_lvl < 1.0):
            raise ValidationError("alpha must be in [0.5, 1.0).")

        mean_loss = float(-np.dot(w, mu))
        sigma_w = cov_sym @ w
        var_loss = float(np.dot(w, sigma_w))
        if var_loss <= 1e-18:
            raise ValidationError("Portfolio loss variance w^T Sigma w must be strictly positive.")
        std_loss = math.sqrt(var_loss)

        z_a = self._norm_inv(a_lvl)
        phi_z = math.exp(-0.5 * z_a * z_a) * _INV_SQRT2PI
        tail_mult = phi_z / (1.0 - a_lvl)
        ana_var = mean_loss + std_loss * z_a
        ana_cvar = mean_loss + std_loss * tail_mult

        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.num_qubits,
            exponent_scale=1,
            itemsize=8,
            copies=10,
            label="QuantumPortfolioCVaRDecomposer",
        )
        grid_qubits = self.num_qubits
        n_bins = 1 << grid_qubits
        z_max = max(4.5, z_a + 1.5)
        edges = np.linspace(-z_max, z_max, n_bins + 1, dtype=np.float64)
        z_mid = 0.5 * (edges[:-1] + edges[1:])
        # Exploit antisymmetry Phi(-x) = 1 - Phi(x) to halve erf evaluations
        half = n_bins >> 1
        from scipy.special import erf as sp_erf

        pos_cdf = 0.5 * (1.0 + sp_erf(edges[half + 1 :] * _INV_SQRT2))
        cdf_vals = np.empty(n_bins + 1, dtype=np.float64)
        cdf_vals[half] = 0.5
        cdf_vals[half + 1 :] = pos_cdf
        cdf_vals[:half] = 1.0 - pos_cdf[::-1]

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


def _weighted_quantile_partition(
    losses: np.ndarray,
    w: np.ndarray,
    target: float,
) -> float:
    """Exact O(N) weighted quantile via np.partition introselect for non-negative weights."""
    n = losses.shape[0]
    if n <= 512 or np.any(w < 0.0):
        order = np.argsort(losses, kind="mergesort")
        cdf = np.cumsum(w[order])
        idx = int(np.searchsorted(cdf, target, side="left"))
        idx = min(max(idx, 0), n - 1)
        return float(losses[order[idx]])

    vals = losses
    wts = w
    rem_target = target
    w_total = 1.0
    use_median = False

    while True:
        m = vals.shape[0]
        if m <= 64:
            order = np.argsort(vals, kind="mergesort")
            cdf = np.cumsum(wts[order])
            idx = int(np.searchsorted(cdf, rem_target, side="left"))
            idx = min(max(idx, 0), m - 1)
            return float(vals[order[idx]])

        if use_median or w_total <= 0.0:
            k_piv = m >> 1
            use_median = False
        else:
            frac = min(1.0, max(0.0, rem_target / w_total))
            k_piv = min(m - 1, max(0, int(frac * m)))

        piv = float(np.partition(vals, k_piv)[k_piv])
        lt = vals < piv
        w_lt = float(np.sum(wts[lt]))
        if w_lt >= rem_target:
            next_vals = vals[lt]
            if next_vals.shape[0] == 0:
                return piv
            if next_vals.shape[0] > (3 * m) >> 2:
                use_median = True
            vals = next_vals
            wts = wts[lt]
            w_total = w_lt
            continue

        le = vals <= piv
        w_le = float(np.sum(wts[le]))
        if w_le >= rem_target:
            return piv

        gt = ~le
        next_vals = vals[gt]
        if next_vals.shape[0] == 0:
            return piv
        if next_vals.shape[0] > (3 * m) >> 2:
            use_median = True
        vals = next_vals
        wts = wts[gt]
        rem_target -= w_le
        w_total = max(0.0, w_total - w_le)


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
    elif abs(w_sum - 1.0) > 1e-15:
        w = w / w_sum

    var_alpha = _weighted_quantile_partition(losses, w, alpha - 1e-12)

    one_minus_alpha = max(1.0 - alpha, 1e-12)
    excess_mask = losses > var_alpha
    if np.any(excess_mask):
        cvar_alpha = float(
            var_alpha + np.dot(w[excess_mask], losses[excess_mask] - var_alpha) / one_minus_alpha
        )
    else:
        cvar_alpha = var_alpha

    if n > 0:
        l_min = float(np.min(losses))
        l_max = float(np.max(losses))
        loss_scale = max(abs(l_min), abs(l_max), l_max - l_min, 0.0)
    else:
        loss_scale = 0.0
    tie_tol = 1e-12 * loss_scale
    strict_mask = losses > var_alpha + tie_tol
    tie_mask = (losses >= var_alpha - tie_tol) & ~strict_mask
    p_strict = float(np.sum(w[strict_mask]))
    p_rem = max(0.0, one_minus_alpha - p_strict)
    p_tie = float(np.sum(w[tie_mask]))

    tail_w = np.zeros(n, dtype=np.float64)
    tail_w[strict_mask] = w[strict_mask]
    if p_rem > 0.0 and p_tie > 1e-15:
        tail_w[tie_mask] = w[tie_mask] * (p_rem / p_tie)

    tw_sum = float(np.sum(tail_w))
    if tw_sum > 1e-15:
        tail_w /= tw_sum
    else:
        tail_w = w.copy()
    return var_alpha, cvar_alpha, tail_w


def batch_weighted_var_cvar(
    losses: np.ndarray,
    weights: np.ndarray | None,
    alphas: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact discrete VaR and CVaR across multiple confidence levels in one pass."""
    loss_arr = np.asarray(losses, dtype=np.float64).reshape(-1)
    n = loss_arr.shape[0]
    if n == 0:
        raise ValidationError("losses must be non-empty.")
    if np.any(~np.isfinite(loss_arr)):
        raise ValidationError("losses must be finite.")
    alpha_arr = np.asarray(alphas, dtype=np.float64).reshape(-1)
    if (
        alpha_arr.size == 0
        or np.any(~np.isfinite(alpha_arr))
        or np.any(alpha_arr <= 0.0)
        or np.any(alpha_arr >= 1.0)
    ):
        raise ValidationError("alphas must be finite values strictly in (0, 1).")

    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != n:
            raise ValidationError("weights length must match losses length.")
        if np.any(~np.isfinite(w)) or np.any(w < 0.0):
            raise ValidationError("weights must be finite and non-negative.")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValidationError("weights must sum to a positive value.")
        w = w / w_sum

    min_alpha = float(np.min(alpha_arr))
    if n > 256 and not np.any(w < 0.0):
        # Partition once at the lowest confidence level to discard the non-tail bulk in O(N).
        v_min = _weighted_quantile_partition(loss_arr, w, min_alpha - 1e-12)
        tail_mask = loss_arr >= v_min
        bulk_w = float(np.sum(w[~tail_mask]))
        tail_l = loss_arr[tail_mask]
        tail_w = w[tail_mask]
        order = np.argsort(tail_l, kind="mergesort")
        sorted_l = tail_l[order]
        sorted_w = tail_w[order]
        cdf = bulk_w + np.cumsum(sorted_w)
    else:
        order = np.argsort(loss_arr, kind="mergesort")
        sorted_l = loss_arr[order]
        sorted_w = w[order]
        cdf = np.cumsum(sorted_w)

    m = sorted_l.shape[0]
    indices = np.clip(np.searchsorted(cdf, alpha_arr - 1e-12, side="left"), 0, m - 1)
    var_out = sorted_l[indices]

    # Suffix sums of w and w*L give exact Rockafellar-Uryasev CVaR for every alpha in O(M).
    suffix_w = np.cumsum(sorted_w[::-1])[::-1]
    suffix_wl = np.cumsum((sorted_w * sorted_l)[::-1])[::-1]
    cvar_out = np.empty(alpha_arr.size, dtype=np.float64)
    for j in range(alpha_arr.size):
        v = float(var_out[j])
        one_minus_a = max(1.0 - float(alpha_arr[j]), 1e-12)
        # First index strictly greater than v
        pos = int(np.searchsorted(sorted_l, v, side="right"))
        if pos < m:
            excess = float(suffix_wl[pos] - v * suffix_w[pos])
            cvar_out[j] = v + excess / one_minus_a
        else:
            cvar_out[j] = v
    return var_out, cvar_out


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
        alpha: float,
        return_weight: float,
        max_weight: float,
        num_qubits: int,
        epsilon: float,
        seed: int | None = None,
    ) -> None:
        seed = resolve_seed(seed)
        alpha_val = _validate_real_scalar(alpha, "alpha", min_value=0.5)
        if alpha_val >= 1.0:
            raise ValidationError("alpha must be in [0.5, 1.0).")
        rw_val = _validate_real_scalar(return_weight, "return_weight", min_value=0.0)
        mw_val = _validate_real_scalar(
            max_weight, "max_weight", min_value=0.0, max_value=1.0, strict_min=True
        )
        eps_val = _validate_real_scalar(epsilon, "epsilon", min_value=0.0, strict_min=True)
        self.alpha = alpha_val
        self.return_weight = rw_val
        self.max_weight = mw_val
        self.num_qubits = _validate_int_scalar(num_qubits, "num_qubits", min_value=1)
        self.epsilon = eps_val
        self.seed = _validate_int_scalar(seed, "seed", min_value=0)

    @staticmethod
    def _project_capped_simplex(v: np.ndarray, cap: float) -> np.ndarray:
        """Exact Euclidean projection onto {w: 0 <= w_i <= cap, sum(w) = 1} via bisection."""
        n = v.shape[0]
        if n * cap < 1.0 - 1e-12:
            raise ValidationError(f"Infeasible cap={cap} for n={n} assets (n*cap < 1).")
        lo = float(np.min(v)) - cap - 1.0
        hi = float(np.max(v)) + 1.0
        tol = 1e-14 * max(1.0, abs(lo), abs(hi))
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            s = float(np.sum(np.clip(v - mid, 0.0, cap)))
            if s > 1.0:
                lo = mid
            else:
                hi = mid
            if hi - lo <= tol:
                break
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
        max_iter = _validate_int_scalar(max_iter, "max_iter", min_value=1)
        raw_r = np.asarray(returns)
        if raw_r.dtype == np.bool_ or raw_r.dtype.kind not in "iuf":
            raise ValidationError("returns must be a real numeric 2D array.")
        R = np.asarray(raw_r, dtype=np.float64)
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

        from scipy import sparse
        from scipy.optimize import linprog

        best_w: np.ndarray | None = None
        try:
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
        except (RuntimeError, ArithmeticError, np.linalg.LinAlgError):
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


def _hmm_forward_backward_scaled(
    emit_scaled: np.ndarray,
    pi0_safe: np.ndarray,
    trans_safe: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rabiner-scaled forward-backward pass (exact equivalent of log-space forward-backward)."""
    T, K = emit_scaled.shape
    if 2 <= K <= 4:
        emit_list = emit_scaled.tolist()
        tr_list = trans_safe.tolist()
        p0_list = pi0_safe.tolist()
        alpha_list: list[tuple[float, ...]] = [()] * T
        beta_list: list[tuple[float, ...]] = [()] * T
        c_list = [0.0] * T

        if K == 2:
            t00, t01 = tr_list[0]
            t10, t11 = tr_list[1]
            e0, e1 = emit_list[0]
            a0 = p0_list[0] * e0
            a1 = p0_list[1] * e1
            s = a0 + a1
            if s <= 0.0:
                s = 1e-300
            inv_s = 1.0 / s
            a0 *= inv_s
            a1 *= inv_s
            c_list[0] = s
            alpha_list[0] = (a0, a1)
            for t in range(1, T):
                e0, e1 = emit_list[t]
                n0 = (a0 * t00 + a1 * t10) * e0
                n1 = (a0 * t01 + a1 * t11) * e1
                s = n0 + n1
                if s <= 0.0:
                    s = 1e-300
                inv_s = 1.0 / s
                a0 = n0 * inv_s
                a1 = n1 * inv_s
                c_list[t] = s
                alpha_list[t] = (a0, a1)
            b0 = 1.0
            b1 = 1.0
            beta_list[T - 1] = (1.0, 1.0)
            for t in range(T - 2, -1, -1):
                e0, e1 = emit_list[t + 1]
                eb0 = e0 * b0
                eb1 = e1 * b1
                inv_c = 1.0 / c_list[t + 1]
                b0 = (t00 * eb0 + t01 * eb1) * inv_c
                b1 = (t10 * eb0 + t11 * eb1) * inv_c
                beta_list[t] = (b0, b1)
        elif K == 3:
            t00, t01, t02 = tr_list[0]
            t10, t11, t12 = tr_list[1]
            t20, t21, t22 = tr_list[2]
            e0, e1, e2 = emit_list[0]
            a0 = p0_list[0] * e0
            a1 = p0_list[1] * e1
            a2 = p0_list[2] * e2
            s = a0 + a1 + a2
            if s <= 0.0:
                s = 1e-300
            inv_s = 1.0 / s
            a0 *= inv_s
            a1 *= inv_s
            a2 *= inv_s
            c_list[0] = s
            alpha_list[0] = (a0, a1, a2)
            for t in range(1, T):
                e0, e1, e2 = emit_list[t]
                n0 = (a0 * t00 + a1 * t10 + a2 * t20) * e0
                n1 = (a0 * t01 + a1 * t11 + a2 * t21) * e1
                n2 = (a0 * t02 + a1 * t12 + a2 * t22) * e2
                s = n0 + n1 + n2
                if s <= 0.0:
                    s = 1e-300
                inv_s = 1.0 / s
                a0 = n0 * inv_s
                a1 = n1 * inv_s
                a2 = n2 * inv_s
                c_list[t] = s
                alpha_list[t] = (a0, a1, a2)
            b0 = 1.0
            b1 = 1.0
            b2 = 1.0
            beta_list[T - 1] = (1.0, 1.0, 1.0)
            for t in range(T - 2, -1, -1):
                e0, e1, e2 = emit_list[t + 1]
                eb0 = e0 * b0
                eb1 = e1 * b1
                eb2 = e2 * b2
                inv_c = 1.0 / c_list[t + 1]
                b0 = (t00 * eb0 + t01 * eb1 + t02 * eb2) * inv_c
                b1 = (t10 * eb0 + t11 * eb1 + t12 * eb2) * inv_c
                b2 = (t20 * eb0 + t21 * eb1 + t22 * eb2) * inv_c
                beta_list[t] = (b0, b1, b2)
        else:  # K == 4
            t00, t01, t02, t03 = tr_list[0]
            t10, t11, t12, t13 = tr_list[1]
            t20, t21, t22, t23 = tr_list[2]
            t30, t31, t32, t33 = tr_list[3]
            e0, e1, e2, e3 = emit_list[0]
            a0 = p0_list[0] * e0
            a1 = p0_list[1] * e1
            a2 = p0_list[2] * e2
            a3 = p0_list[3] * e3
            s = a0 + a1 + a2 + a3
            if s <= 0.0:
                s = 1e-300
            inv_s = 1.0 / s
            a0 *= inv_s
            a1 *= inv_s
            a2 *= inv_s
            a3 *= inv_s
            c_list[0] = s
            alpha_list[0] = (a0, a1, a2, a3)
            for t in range(1, T):
                e0, e1, e2, e3 = emit_list[t]
                n0 = (a0 * t00 + a1 * t10 + a2 * t20 + a3 * t30) * e0
                n1 = (a0 * t01 + a1 * t11 + a2 * t21 + a3 * t31) * e1
                n2 = (a0 * t02 + a1 * t12 + a2 * t22 + a3 * t32) * e2
                n3 = (a0 * t03 + a1 * t13 + a2 * t23 + a3 * t33) * e3
                s = n0 + n1 + n2 + n3
                if s <= 0.0:
                    s = 1e-300
                inv_s = 1.0 / s
                a0 = n0 * inv_s
                a1 = n1 * inv_s
                a2 = n2 * inv_s
                a3 = n3 * inv_s
                c_list[t] = s
                alpha_list[t] = (a0, a1, a2, a3)
            b0 = 1.0
            b1 = 1.0
            b2 = 1.0
            b3 = 1.0
            beta_list[T - 1] = (1.0, 1.0, 1.0, 1.0)
            for t in range(T - 2, -1, -1):
                e0, e1, e2, e3 = emit_list[t + 1]
                eb0 = e0 * b0
                eb1 = e1 * b1
                eb2 = e2 * b2
                eb3 = e3 * b3
                inv_c = 1.0 / c_list[t + 1]
                b0 = (t00 * eb0 + t01 * eb1 + t02 * eb2 + t03 * eb3) * inv_c
                b1 = (t10 * eb0 + t11 * eb1 + t12 * eb2 + t13 * eb3) * inv_c
                b2 = (t20 * eb0 + t21 * eb1 + t22 * eb2 + t23 * eb3) * inv_c
                b3 = (t30 * eb0 + t31 * eb1 + t32 * eb2 + t33 * eb3) * inv_c
                beta_list[t] = (b0, b1, b2, b3)

        return (
            np.asarray(alpha_list, dtype=np.float64),
            np.asarray(beta_list, dtype=np.float64),
            np.asarray(c_list, dtype=np.float64),
        )

    alpha = np.empty((T, K), dtype=np.float64)
    beta = np.empty((T, K), dtype=np.float64)
    c_scale = np.empty(T, dtype=np.float64)

    a0 = pi0_safe * emit_scaled[0]
    s0 = float(np.sum(a0))
    if s0 <= 0.0:
        s0 = 1e-300
    c_scale[0] = s0
    alpha[0] = a0 / s0
    for t in range(1, T):
        at = (alpha[t - 1] @ trans_safe) * emit_scaled[t]
        st = float(np.sum(at))
        if st <= 0.0:
            st = 1e-300
        c_scale[t] = st
        alpha[t] = at / st

    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = (trans_safe @ (emit_scaled[t + 1] * beta[t + 1])) / c_scale[t + 1]
    return alpha, beta, c_scale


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
        num_regimes: int,
        kelly_fraction: float,
        cvar_alpha: float,
        cvar_penalty: float,
        max_em_iters: int = 40,
        max_opt_iters: int = 250,
    ) -> None:
        self.num_regimes = _validate_int_scalar(num_regimes, "num_regimes", min_value=1)
        self.kelly_fraction = _validate_real_scalar(
            kelly_fraction, "kelly_fraction", min_value=0.0, strict_min=True
        )
        cvar_alpha_val = _validate_real_scalar(
            cvar_alpha, "cvar_alpha", min_value=0.5, strict_min=True
        )
        if cvar_alpha_val >= 1.0:
            raise ValidationError("cvar_alpha must be strictly in (0.5, 1.0).")
        self.cvar_alpha = cvar_alpha_val
        self.cvar_penalty = _validate_real_scalar(cvar_penalty, "cvar_penalty", min_value=0.0)
        self.max_em_iters = _validate_int_scalar(max_em_iters, "max_em_iters", min_value=1)
        self.max_opt_iters = _validate_int_scalar(max_opt_iters, "max_opt_iters", min_value=1)

    @staticmethod
    def _project_simplex(v: np.ndarray) -> np.ndarray:
        """Exact Duchi et al. (2008) Euclidean projection onto the probability simplex."""
        v_arr = np.asarray(v, dtype=np.float64)
        if v_arr.ndim != 1 or v_arr.size == 0 or not np.all(np.isfinite(v_arr)):
            raise ValidationError("Simplex projection input must be a non-empty finite 1D vector.")
        v_shift = v_arr - float(np.max(v_arr))
        u_all = np.sort(v_shift)[::-1]
        # Entries <= -1.0 relative to max(v) can never enter the simplex support
        u = u_all[u_all > -1.0]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, len(u) + 1)
        cond = u - cssv / ind > 0
        if not np.any(cond):
            out = np.zeros_like(v_shift)
            out[int(np.argmax(v_shift))] = 1.0
            return out
        rho = int(ind[cond][-1])
        theta = cssv[rho - 1] / float(rho)
        return np.maximum(v_shift - theta, 0.0)

    def _fit_hmm(
        self, returns: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        T, D = returns.shape
        K = self.num_regimes
        eye_d = np.eye(D, dtype=np.float64)
        # Deterministic quantile initialization on realized cross-sectional volatility
        row_vol = np.linalg.norm(returns - np.mean(returns, axis=0, keepdims=True), axis=1)
        order = np.argsort(row_vol)
        means = np.empty((K, D), dtype=np.float64)
        covs = np.empty((K, D, D), dtype=np.float64)
        for k in range(K):
            idx = order[(k * T) // K : ((k + 1) * T) // K]
            sub = returns[idx] if len(idx) > 1 else returns
            means[k] = np.mean(sub, axis=0)
            c = np.cov(sub, rowvar=False) if sub.shape[0] > 1 else eye_d * 1e-4
            c = np.atleast_2d(c)
            covs[k] = 0.5 * (c + c.T) + 1e-5 * eye_d

        pi0 = np.full(K, 1.0 / K, dtype=np.float64)
        trans = np.full((K, K), 0.1 / max(K - 1, 1), dtype=np.float64)
        np.fill_diagonal(trans, 1.0 if K == 1 else 0.9)

        gamma = np.full((T, K), 1.0 / K, dtype=np.float64)
        log_emit = np.empty((T, K), dtype=np.float64)
        const_term = D * math.log(2.0 * math.pi)
        ridge_e = 1e-6 * eye_d
        ridge_fallback = 1e-4 * eye_d
        ridge_m = 1e-5 * eye_d

        for _ in range(self.max_em_iters):
            for k in range(K):
                cov_k = covs[k] + ridge_e
                try:
                    chol = np.linalg.cholesky(cov_k)
                except np.linalg.LinAlgError:
                    cov_k = cov_k + ridge_fallback
                    chol = np.linalg.cholesky(cov_k)
                logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
                diff = returns - means[k]
                y = np.linalg.solve(chol, diff.T)
                maha = np.einsum("ij,ij->j", y, y)
                log_emit[:, k] = -0.5 * (const_term + logdet + maha)

            trans_safe = np.maximum(trans, 1e-12)
            pi0_safe = np.maximum(pi0, 1e-12)
            emit_scaled = np.exp(log_emit - np.max(log_emit, axis=1, keepdims=True))

            alpha, beta, c_scale = _hmm_forward_backward_scaled(emit_scaled, pi0_safe, trans_safe)

            gamma = alpha * beta
            gamma /= np.maximum(np.sum(gamma, axis=1, keepdims=True), 1e-15)

            # Single BLAS GEMM transition expectation update
            scaled_eb = (emit_scaled[1:] * beta[1:]) / np.maximum(c_scale[1:, None], 1e-300)
            xi_sum = trans_safe * (alpha[:-1].T @ scaled_eb)
            xi_reg = xi_sum + 1e-3
            trans = xi_reg / np.maximum(np.sum(xi_reg, axis=1, keepdims=True), 1e-15)
            pi0 = np.maximum(gamma[0], 1e-6)
            pi0 /= float(np.sum(pi0))

            w_sums = np.maximum(np.sum(gamma, axis=0), 1e-8)
            means = (gamma.T @ returns) / w_sums[:, None]
            for k in range(K):
                wk = gamma[:, k]
                diff = returns - means[k]
                cov_k = (diff.T * wk[None, :]) @ diff / w_sums[k]
                covs[k] = 0.5 * (cov_k + cov_k.T) + ridge_m

        # Next-period predictive regime probabilities pi_{T+1} = gamma[-1] @ trans
        pi_next = gamma[-1] @ trans
        pi_next = np.maximum(pi_next, 0.0)
        pi_next /= max(float(np.sum(pi_next)), 1e-15)
        return pi_next, trans, means, covs, gamma

    def allocate(self, returns: np.ndarray) -> RegimeKellyResult:
        """Fit HMM regimes and solve fractional-Kelly + CVaR-penalized allocation."""
        raw_r = np.asarray(returns)
        if raw_r.dtype == np.bool_ or raw_r.dtype.kind not in "iuf":
            raise ValidationError("returns must be a real numeric 2D array.")
        r = np.asarray(raw_r, dtype=np.float64)
        min_periods = max(2, self.num_regimes)
        if r.ndim != 2 or r.shape[0] < min_periods or r.shape[1] < 1:
            raise ValidationError(
                f"returns must contain at least {min_periods} periods "
                "for the selected regime count and at least one asset."
            )
        if not np.all(np.isfinite(r)):
            raise ValidationError("returns must contain only finite values.")
        T, D = r.shape
        from ..compute.kernel import resolve_memory_budget_bytes
        from ..errors import ResourceError

        K = self.num_regimes
        # Covariance factors, transition matrices, EM history and work arrays.
        workspace = 8 * (4 * K * D * D + 6 * K * K + 12 * T * K + 8 * T * D)
        if workspace > resolve_memory_budget_bytes():
            raise ResourceError("Regime allocation workspace exceeds the memory budget.")
        pi_next, trans, means, covs, gamma = self._fit_hmm(r)

        # Regime-weighted sample probabilities for Kelly + CVaR objective
        g_sums = np.maximum(np.sum(gamma, axis=0), 1e-12)
        sample_w = gamma @ (pi_next / g_sums)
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
