"""High-level quantitative finance interfaces for OpenQML.

Provides classical-first portfolio optimization, alpha signal modeling, and
tail-risk estimation without exposing quantum circuit or Hamiltonian terminology.
Heavy optional frameworks (such as PyTorch) are imported strictly lazily.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from .._random import resolve_seed
from .._shape import CircuitShape, circuit_dimensions
from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit, Parameter, integer
from ..ir.observables import PauliString
from ..qml.unified_hybrid import UnifiedHybridLayer
from ..sim.dense import statevector
from .copula import QuantumCopulaConfig, QuantumCopulaPlan
from .df_dro import solve_deadzone_projection
from .quantum import CardinalityProblem
from .quantum_portfolio import (
    _auto_cardinality_selection,
    _exact_search_budget,
    warm_start_relaxation,
)

_VALID_OPTIMIZER_MODES = ("auto", "cardinality", "born", "hybrid", "continuous")
_HALF_PI = 0.5 * math.pi


def _norm_ppf_vec(p: np.ndarray) -> np.ndarray:
    """Vectorized Acklam inverse standard normal CDF (accurate to ~1.15e-9)."""
    arr = np.minimum(np.maximum(np.asarray(p, dtype=np.float64), 1e-12), 1.0 - 1e-12)
    a0, a1, a2, a3, a4, a5 = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b0, b1, b2, b3, b4 = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c0, c1, c2, c3, c4, c5 = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d0, d1, d2, d3 = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    out = np.empty_like(arr)
    low = arr < plow
    high = arr > phigh
    mid = ~(low | high)

    if np.any(low):
        q = np.sqrt(-2.0 * np.log(arr[low]))
        out[low] = (((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5) / (
            (((d0 * q + d1) * q + d2) * q + d3) * q + 1.0
        )
    if np.any(mid):
        q = arr[mid] - 0.5
        r = q * q
        out[mid] = ((((((a0 * r + a1) * r + a2) * r + a3) * r + a4) * r + a5) * q) / (
            ((((b0 * r + b1) * r + b2) * r + b3) * r + b4) * r + 1.0
        )
    if np.any(high):
        q = np.sqrt(-2.0 * np.log(1.0 - arr[high]))
        out[high] = -(((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5) / (
            (((d0 * q + d1) * q + d2) * q + d3) * q + 1.0
        )
    return out


@lru_cache(maxsize=64)
def _halton_sequence(n_points: int, dim: int) -> np.ndarray:
    """Generate a deterministic Halton low-discrepancy sequence in (0, 1)^(n_points, dim)."""
    from scipy.stats import qmc

    from ._array import admission

    n_points = integer(n_points, "n_points", 1)
    dim = integer(dim, "dim", 1)
    admission(n_points * dim + 3 * n_points + dim)
    # SciPy provides the prime bases for every requested dimension; keep the
    # original unscrambled sequence starting at index one, excluding zero.
    sampler = qmc.Halton(d=dim, scramble=False)
    sampler.fast_forward(1)
    out = sampler.random(n_points)
    out.setflags(write=False)
    return out


def _validate_seed(seed: Any) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValidationError("seed must be None or a non-negative integer.")
    sval = int(seed)
    if sval < 0:
        raise ValidationError(f"seed must be >= 0; got {sval}.")
    return sval


def _validate_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValidationError(f"{name} must be a finite real number.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValidationError(f"{name} must be finite; got {fval}.")
    return fval


def _prices_to_returns(prices: Any, name: str = "prices", *, allow_1d: bool = False) -> np.ndarray:
    if isinstance(prices, dict):
        if not prices:
            raise ValidationError(f"{name} dict must be non-empty.")
        cols = [np.asarray(v, dtype=np.float64).reshape(-1) for v in prices.values()]
        if any(c.shape != cols[0].shape for c in cols):
            raise ValidationError(f"All series in {name} dict must share the same length.")
        prices = np.column_stack(cols)
    raw = np.asarray(prices)
    if raw.dtype == np.bool_ or np.iscomplexobj(raw):
        raise ValidationError(f"{name} must be a real numeric array.")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a numeric array.") from exc
    if arr.ndim == 1:
        if not allow_1d:
            raise ValidationError(f"{name} must be a 2D array of shape (T, N) with T >= 3.")
        if arr.shape[0] < 3:
            raise ValidationError(f"{name} must contain at least 3 price observations.")
    elif arr.ndim == 2:
        if arr.shape[0] < 3 or arr.shape[1] < 1:
            raise ValidationError(f"{name} must have shape (T, N) with T >= 3 and N >= 1.")
    else:
        raise ValidationError(f"{name} must be 1D or 2D; got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValidationError(f"{name} must contain only finite strictly positive prices.")
    return np.diff(arr, axis=0) / arr[:-1]


def _validate_cov_matrix(cov: Any, name: str = "cov") -> np.ndarray:
    raw = np.asarray(cov)
    if raw.dtype == np.bool_ or np.iscomplexobj(raw):
        raise ValidationError(f"{name} must be a real numeric 2D array.")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a numeric 2D array.") from exc
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
        raise ValidationError(f"{name} must be a non-empty square (N, N) covariance matrix.")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} contains NaN or Inf values.")
    if not np.allclose(arr, arr.T, atol=1e-6, rtol=1e-5):
        raise ValidationError(f"{name} must be symmetric.")
    sym = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if float(np.min(eigvals)) < -1e-6 * max(1.0, float(np.max(np.abs(eigvals)))):
        raise ValidationError(f"{name} must be positive semi-definite.")
    floor = max(1e-8, 1e-10 * float(np.mean(np.maximum(np.diag(sym), 0.0))))
    reg = (eigvecs * np.maximum(eigvals, floor)[None, :]) @ eigvecs.T
    return 0.5 * (reg + reg.T)


def _validate_2d_returns(returns: Any, name: str = "returns", *, min_rows: int = 2) -> np.ndarray:
    raw = np.asarray(returns)
    if raw.dtype == np.bool_ or np.iscomplexobj(raw):
        raise ValidationError(f"{name} must be a real numeric 2D array.")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a numeric 2D array.") from exc
    if arr.ndim != 2 or arr.shape[0] < min_rows or arr.shape[1] < 1:
        raise ValidationError(
            f"{name} must have shape (T, N) with T >= {min_rows} and N >= 1; got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} contains NaN or Inf values.")
    return arr


def _empirical_cvar_sorted(sorted_l: np.ndarray, confidence: float = 0.95) -> float:
    """Exact Rockafellar-Uryasev empirical CVaR on an already-sorted 1D loss array."""
    n = sorted_l.shape[0]
    tail_mass = (1.0 - confidence) * n
    n_full = int(math.floor(tail_mass))
    frac = tail_mass - n_full
    if n_full == 0:
        return float(sorted_l[-1])
    if frac <= 1e-15 or n_full >= n:
        return float(np.mean(sorted_l[-n_full:]))
    tail_sum = float(np.sum(sorted_l[-n_full:])) + frac * float(sorted_l[-n_full - 1])
    return float(tail_sum / tail_mass)


def _empirical_cvar(losses: np.ndarray, confidence: float = 0.95) -> float:
    """Exact Rockafellar-Uryasev empirical CVaR at the given confidence level."""
    sorted_l = np.sort(np.asarray(losses, dtype=np.float64).reshape(-1))
    return _empirical_cvar_sorted(sorted_l, confidence=confidence)


def _quantile_sorted(sorted_arr: np.ndarray, q: float) -> float:
    """Exact linear-interpolated quantile on a pre-sorted 1D array (matches np.quantile)."""
    pos = q * (sorted_arr.shape[0] - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_arr[lo])
    frac = pos - lo
    return float(sorted_arr[lo] * (1.0 - frac) + sorted_arr[hi] * frac)


def _safe_std(arr: np.ndarray, *, axis: int | None = None, ddof: int = 1) -> np.ndarray | float:
    """Overflow-safe sample standard deviation for extreme-scale financial series."""
    a = np.asarray(arr, dtype=np.float64)
    mean = np.mean(a, axis=axis, keepdims=True)
    diff = a - mean
    scale = np.max(np.abs(diff), axis=axis, keepdims=True)
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    scaled_std = np.std(diff / safe_scale, axis=axis, ddof=ddof)
    out = (
        scaled_std * np.squeeze(scale, axis=axis)
        if axis is not None
        else float(scaled_std * float(np.asarray(scale).item()))
    )
    return out


def _shrunk_covariance(
    returns: np.ndarray,
    shrinkage: float | None = None,
    *,
    mean: np.ndarray | None = None,
) -> np.ndarray:
    """Well-conditioned shrinkage covariance (analytical OAS when shrinkage is None)."""
    t_len, n = returns.shape
    mu = np.mean(returns, axis=0) if mean is None else mean
    r_c = returns - mu
    max_abs = float(np.max(np.abs(r_c)))
    if max_abs > 1e100:
        r_scaled = r_c / max_abs
        cov = ((r_scaled.T @ r_scaled) / float(t_len - 1)) * (max_abs * max_abs)
    else:
        cov = (r_c.T @ r_c) / float(t_len - 1)
    cov = 0.5 * (cov + cov.T)
    diag_vals = np.maximum(np.diag(cov).copy(), 0.0)
    mean_diag = float(np.mean(diag_vals)) if diag_vals.size else 0.0
    if shrinkage is None:
        # Oracle Approximating Shrinkage (Chen et al., IEEE TSP 2010) toward diagonal target
        if n <= 1 or mean_diag <= 1e-18:
            alpha = 0.05
        else:
            tr_s = float(np.sum(diag_vals))
            tr_s2 = float(np.sum(cov * cov))
            num = (1.0 - 2.0 / n) * tr_s2 + tr_s * tr_s
            den = (t_len + 1.0 - 2.0 / n) * (tr_s2 - (tr_s * tr_s) / n)
            alpha = 0.95 if den <= 1e-18 else float(np.clip(num / den, 0.02, 0.95))
    else:
        alpha = float(np.clip(shrinkage, 0.0, 1.0))
    cov *= 1.0 - alpha
    jitter = max(1e-8, 1e-10 * mean_diag)
    idx = np.arange(n)
    cov[idx, idx] = diag_vals + jitter
    return cov


@dataclass(frozen=True)
class PortfolioAllocation:
    """Optimized portfolio allocation with risk and diversification metrics."""

    weights: np.ndarray
    expected_return: float
    volatility: float
    cvar_95: float
    sharpe: float
    effective_n: float
    mode_used: str
    is_quantum_path: bool = False

    def summary(self) -> str:
        """Return a concise classical portfolio summary string."""
        active = int(np.sum(np.abs(np.asarray(self.weights)) > 1e-6))
        mode_label = self.mode_used
        return (
            f"PortfolioAllocation(mode={mode_label}, active_assets={active}, "
            f"expected_return={self.expected_return:.6f}, volatility={self.volatility:.6f}, "
            f"sharpe={self.sharpe:.3f}, cvar_95={self.cvar_95:.6f}, "
            f"effective_n={self.effective_n:.2f})"
        )

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()


@dataclass(frozen=True)
class QuantBacktestSummary:
    "Rolling out-of-sample portfolio backtest summary (net of transaction costs & weight drift)."

    cumulative_return: float
    annualized_return: float
    volatility: float
    sharpe: float
    max_drawdown: float
    calmar: float
    avg_turnover: float
    win_rate: float
    equity_curve: np.ndarray
    gross_cumulative_return: float = 0.0
    total_transaction_costs: float = 0.0
    transaction_cost_bps: float = 10.0
    slippage_bps: float = 0.0
    periods_per_year: int = 252
    risk_free_rate: float = 0.0

    def summary(self) -> str:
        """Return a concise classical backtest performance summary."""
        return (
            f"QuantBacktestSummary(net_cumulative_return={self.cumulative_return:.4%}, "
            f"gross_cumulative_return={self.gross_cumulative_return:.4%}, "
            f"annualized_return={self.annualized_return:.4%}, volatility={self.volatility:.4%}, "
            f"sharpe={self.sharpe:.3f}, max_drawdown={self.max_drawdown:.4%}, "
            f"avg_turnover={self.avg_turnover:.4f}, total_tc={self.total_transaction_costs:.4%}, "
            f"cost_bps={self.transaction_cost_bps + self.slippage_bps:.1f}, "
            f"win_rate={self.win_rate:.2%})"
        )

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()


@dataclass(frozen=True)
class RiskSnapshot:
    """Tail-risk and dispersion snapshot estimated via classical randomized QMC (with optional
    IQAE simulation).
    """

    var: float
    cvar: float
    volatility: float
    tail_ratio: float
    qmc_std_error: float
    confidence: float
    execution_path: str = "classical_qmc"
    iqae_cvar: float | None = None
    quantum_oracle_queries: int = 0
    num_paths: int | None = None

    @property
    def confidence_level(self) -> float:
        """Alias for ``confidence``."""
        return self.confidence

    @property
    def std_error(self) -> float:
        """Standard error of the tail-risk estimate."""
        return self.qmc_std_error

    def summary(self) -> str:
        """Return a concise classical tail-risk summary string."""
        return (
            f"RiskSnapshot(confidence_level={self.confidence:.2%}, var={self.var:.6f}, "
            f"cvar={self.cvar:.6f}, volatility={self.volatility:.6f}, "
            f"tail_ratio={self.tail_ratio:.3f}, std_error={self.qmc_std_error:.6f})"
        )

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()


class QuantPortfolioOptimizer:
    """Portfolio optimizer with cardinality and turnover constraints."""

    def __init__(
        self,
        risk_aversion: float,
        max_weight: float,
        min_weight: float,
        turnover_penalty: float,
        cardinality: int | None = None,
        mode: str = "auto",
        seed: int | None = None,
        *,
        max_exact_states: int | None = 100_000,
    ) -> None:
        if isinstance(risk_aversion, (bool, np.bool_)) or not isinstance(
            risk_aversion, (int, float, np.floating, np.integer)
        ):
            raise ValidationError("risk_aversion must be a finite positive number.")
        risk_aversion_f = float(risk_aversion)
        if not math.isfinite(risk_aversion_f) or risk_aversion_f <= 0.0:
            raise ValidationError("risk_aversion must be strictly positive.")

        min_w = _validate_real(min_weight, "min_weight")
        max_w = _validate_real(max_weight, "max_weight")
        if min_w < 0.0 or max_w > 1.0 or min_w > max_w:
            raise ValidationError("Require 0.0 <= min_weight <= max_weight <= 1.0.")

        tp = _validate_real(turnover_penalty, "turnover_penalty")
        if tp < 0.0:
            raise ValidationError("turnover_penalty must be non-negative and finite.")

        if cardinality is not None:
            if (
                isinstance(cardinality, (bool, np.bool_))
                or not isinstance(cardinality, (int, np.integer))
                or int(cardinality) < 1
            ):
                raise ValidationError("cardinality must be None or a positive integer.")
            cardinality = int(cardinality)

        if not isinstance(mode, str) or mode not in _VALID_OPTIMIZER_MODES:
            raise ValidationError(f"mode must be one of {_VALID_OPTIMIZER_MODES}; got {mode!r}.")
        if mode == "cardinality" and cardinality is None:
            raise ValidationError("cardinality must be provided when mode='cardinality'.")

        self.risk_aversion = risk_aversion_f
        self.max_weight = max_w
        self.min_weight = min_w
        self.turnover_penalty = tp
        self.cardinality = cardinality
        self.mode = mode
        self.seed = _validate_seed(seed)
        self.max_exact_states = _exact_search_budget(max_exact_states)

    def __repr__(self) -> str:
        return (
            f"QuantPortfolioOptimizer(risk_aversion={self.risk_aversion}, "
            f"min_weight={self.min_weight}, max_weight={self.max_weight}, "
            f"turnover_penalty={self.turnover_penalty}, cardinality={self.cardinality}, "
            f"mode={self.mode!r})"
        )

    def _born_prior(
        self,
        returns: np.ndarray | None,
        mu: np.ndarray,
        cov: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute permutation-equivariant correlation-coupled quantum Born + Ising ZZ prior."""
        n = mu.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if n == 1:
            return np.ones(1, dtype=np.float64)
        if cov is not None:
            cov_mat = cov
            std = np.sqrt(np.maximum(np.diag(cov_mat), 1e-12))
        elif returns is not None:
            std = np.asarray(_safe_std(returns, axis=0, ddof=1), dtype=np.float64)
            cov_mat = np.cov(returns, rowvar=False, ddof=1) if n > 1 else np.array([[std[0] ** 2]])
        else:
            std = np.ones(n, dtype=np.float64)
            cov_mat = np.eye(n, dtype=np.float64)
        denom = np.outer(np.maximum(std, 1e-8), np.maximum(std, 1e-8))
        corr = np.clip(cov_mat / denom, -1.0, 1.0)
        z_sig = np.minimum(np.maximum(mu / np.maximum(std, 1e-8), -3.0), 3.0)

        def _eval_symmetric_ising(idx_list: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            m = idx_list.shape[0]
            c = Circuit(m)
            for q in range(m):
                zq = float(z_sig[idx_list[q]])
                c = c.ry(_HALF_PI * math.tanh(zq), q)
                c = c.rz(0.4 * zq, q)
            for q1 in range(m):
                i1 = int(idx_list[q1])
                for q2 in range(q1 + 1, m):
                    i2 = int(idx_list[q2])
                    rho = float(corr[i1, i2])
                    if abs(rho) > 1e-3:
                        c = c.rzz(0.6 * rho, q1, q2)
            for q in range(m):
                zq = float(z_sig[idx_list[q]])
                c = c.rx(0.35, q)
                c = c.ry(0.3 * math.tanh(zq), q)

            sv = np.asarray(statevector(c), dtype=np.complex128)
            probs = np.real(np.conj(sv) * sv)
            basis = np.arange(1 << m, dtype=np.int64)
            z_signs = np.empty((m, 1 << m), dtype=np.float64)
            marg = np.empty(m, dtype=np.float64)
            for q in range(m):
                bit = (basis >> (m - 1 - q)) & 1
                z_signs[q] = np.where(bit == 1, -1.0, 1.0)
                marg[q] = float(np.sum(probs[bit == 1]))
            return marg, (probs, z_signs)

        if n <= 10:
            marg, (probs, z_signs) = _eval_symmetric_ising(np.arange(n, dtype=np.int64))
            zz_mat = (z_signs * probs[None, :]) @ z_signs.T
            zz_penalty = np.zeros(n, dtype=np.float64)
            for i in range(n):
                acc = 0.0
                for j in range(n):
                    if i == j:
                        continue
                    acc += max(float(zz_mat[i, j]) * float(corr[i, j]), 0.0)
                zz_penalty[i] = acc / max(n - 1, 1)
        else:
            # Permutation-equivariant local star neighborhood per asset
            m = 6
            marg = np.empty(n, dtype=np.float64)
            zz_penalty = np.zeros(n, dtype=np.float64)
            for i in range(n):
                others = [j for j in range(n) if j != i]
                others.sort(key=lambda j: (-abs(float(corr[i, j])), -float(z_sig[j])))
                peers = np.array([i] + others[: m - 1], dtype=np.int64)
                m_local, (probs_l, z_signs_l) = _eval_symmetric_ising(peers)
                marg[i] = m_local[0]
                acc = 0.0
                for qj in range(1, peers.shape[0]):
                    zz_exp = float(np.sum(probs_l * z_signs_l[0] * z_signs_l[qj]))
                    acc += max(zz_exp * float(corr[i, int(peers[qj])]), 0.0)
                zz_penalty[i] = acc / max(peers.shape[0] - 1, 1)

        prior = np.maximum(marg, 1e-12) * np.exp(-0.5 * zz_penalty)
        s = float(prior.sum())
        return prior / s if s > 1e-15 else np.full(n, 1.0 / n, dtype=np.float64)

    def _solve_continuous_subspace(
        self,
        mu_sub: np.ndarray,
        cov_sub: np.ndarray,
        w_prev_sub: np.ndarray,
        *,
        max_iter: int = 100,
        min_weight: float | None = None,
    ) -> np.ndarray:
        "FISTA-accelerated proximal gradient descent with exact L1-turnover deadzone projection."
        k = mu_sub.shape[0]
        if k == 1:
            return np.array([1.0], dtype=np.float64)
        eigs = np.linalg.eigvalsh(cov_sub)
        max_eig = max(float(eigs[-1]), 0.0)
        ra = self.risk_aversion
        tp = self.turnover_penalty
        # Compute step_ra = ra / lip and step = 1 / lip without overflowing ra * max_eig.
        ra_eig = ra * max_eig
        if max_eig > 0.0 and (not math.isfinite(ra_eig) or ra_eig > 1e-6):
            step_ra = 1.0 / max_eig
            step = step_ra / ra
        else:
            step = 1e6
            step_ra = ra * step
        step_tp = step * tp

        min_w = self.min_weight if min_weight is None else float(min_weight)
        max_w = self.max_weight

        # Skip redundant initial projection if w_prev_sub is already box-simplex feasible
        if (
            float(w_prev_sub.min()) >= min_w - 1e-12
            and float(w_prev_sub.max()) <= max_w + 1e-12
            and abs(float(w_prev_sub.sum()) - 1.0) <= 1e-12
        ):
            w = w_prev_sub.copy()
        else:
            w = np.minimum(np.maximum(w_prev_sub, min_w), max_w)
            s = float(w.sum())
            w = np.full(k, 1.0 / k, dtype=np.float64) if s <= 1e-15 else (w / s)
            w = solve_deadzone_projection(
                w,
                w_prev_sub,
                budget=1.0,
                lower=min_w,
                upper=max_w,
                tc_costs=1.0,
                tc_penalty=0.0,
            ).weights

        y_acc = w.copy()
        t_fista = 1.0

        for _ in range(max_iter):
            step_grad = step_ra * (cov_sub @ y_acc) - step * mu_sub
            w_next = solve_deadzone_projection(
                y_acc - step_grad,
                w_prev_sub,
                budget=1.0,
                lower=min_w,
                upper=max_w,
                tc_costs=1.0,
                tc_penalty=step_tp,
            ).weights
            diff = w_next - w
            if float(np.linalg.norm(diff)) < 1e-10:
                w = w_next
                break
            # Adaptive gradient restart ensures monotonic convergence
            if float(np.dot(y_acc - w_next, diff)) > 0.0:
                t_fista = 1.0
                y_acc = w_next.copy()
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
                y_acc = w_next + ((t_fista - 1.0) / t_next) * diff
                t_fista = t_next
            w = w_next
        return w

    def _select_cardinality_support(
        self,
        mu: np.ndarray,
        cov: np.ndarray,
        k: int,
        w_prev: np.ndarray | None = None,
    ) -> tuple[np.ndarray, str, np.ndarray | None]:
        """Select K-asset support via exact search or RQAOA with a classical dominance guard.

        Returns ``(support, mode_used, precomputed_w_sub)`` so callers do not re-solve the
        continuous subspace QP that was already evaluated during dominance comparison.
        """
        n = mu.shape[0]
        if k == n:
            return np.arange(n, dtype=np.int64), "cardinality_full", None
        wp = (
            np.full(n, 1.0 / n, dtype=np.float64)
            if w_prev is None
            else np.asarray(w_prev, dtype=np.float64)
        )
        q_mat = (0.5 * self.risk_aversion / (k * k)) * cov
        q_mat = 0.5 * (q_mat + q_mat.T)
        b_vec = -mu / float(k)
        if self.turnover_penalty > 0.0:
            # Linear turnover proxy: marginal cost of selecting asset i (w_i ~ 1/k)
            # versus dropping it (w_i = 0, paying |wp_i| liquidation cost)
            b_vec = b_vec + self.turnover_penalty * (np.abs((1.0 / float(k)) - wp) - np.abs(wp))
        problem = CardinalityProblem(q_mat, b_vec, k)
        bits, mode_used = _auto_cardinality_selection(problem, self.max_exact_states)
        support = np.flatnonzero(bits == 1)
        ws = warm_start_relaxation(problem)
        classical_support = np.sort(np.argsort(-ws.relaxed_weights)[:k])

        candidates: list[tuple[np.ndarray, str]] = []
        if support.shape[0] == k:
            candidates.append((support, mode_used))
        if not any(np.array_equal(classical_support, c[0]) for c in candidates):
            candidates.append((classical_support, "cardinality_classical_fallback"))
        if self.turnover_penalty > 0.0:
            prev_supp = np.sort(np.argsort(-wp)[:k])
            if not any(np.array_equal(prev_supp, c[0]) for c in candidates):
                candidates.append((prev_supp, "cardinality_classical_fallback"))

        if len(candidates) == 1:
            return candidates[0][0], candidates[0][1], None

        def _solve_and_obj(supp: np.ndarray) -> tuple[np.ndarray, float]:
            mu_s = mu[supp]
            cov_s = cov[np.ix_(supp, supp)]
            w_s = self._solve_continuous_subspace(mu_s, cov_s, wp[supp])
            w_full = np.zeros(n, dtype=np.float64)
            w_full[supp] = w_s
            obj = (
                0.5 * self.risk_aversion * float(w_s @ cov_s @ w_s)
                - float(np.dot(mu_s, w_s))
                + self.turnover_penalty * float(np.sum(np.abs(w_full - wp)))
            )
            return w_s, obj

        best_supp, best_mode = candidates[0]
        best_w, best_obj = _solve_and_obj(best_supp)
        for cand_supp, cand_mode in candidates[1:]:
            cand_w, cand_obj = _solve_and_obj(cand_supp)
            if cand_obj + 1e-12 < best_obj:
                best_supp, best_mode, best_w, best_obj = cand_supp, cand_mode, cand_w, cand_obj
        return best_supp, best_mode, best_w

    def optimize(
        self,
        returns: Any = None,
        *,
        expected_returns: Any = None,
        cov: Any = None,
        prices: Any = None,
        prev_weights: Any = None,
        asset_bounds=None,
        linear_constraints=None,
        net_exposure=1.0,
    ) -> PortfolioAllocation:
        """Optimize portfolio weights with optional per-asset and linear exposure bounds.

        asset_bounds overrides the scalar bounds with a lower/upper pair of arrays
        or scalars. linear_constraints accepts scipy.optimize.LinearConstraint
        objects with one column per asset. With cardinality, asset bounds apply to
        selected assets; use exposure constraints for mandatory positions.
        net_exposure sets a scalar sum of weights, a (lower, upper) interval,
        or None to omit the budget row. The default retains a fully invested
        portfolio; the constraint is net exposure, not gross leverage.
        """
        from ._portfolio_constraints import normalize_net_exposure

        exposure = normalize_net_exposure(net_exposure)
        n_sources = sum(x is not None for x in (returns, cov, prices))
        if n_sources != 1:
            raise ValidationError("Supply exactly one of returns, prices, or cov.")

        r: np.ndarray | None = None
        if prices is not None:
            r = _prices_to_returns(prices, "prices", allow_1d=False)
        elif returns is not None:
            if isinstance(returns, dict):
                if not returns:
                    raise ValidationError("returns dict must not be empty.")
                try:
                    returns = np.column_stack(
                        [np.asarray(v, dtype=np.float64) for v in returns.values()]
                    )
                except (TypeError, ValueError) as exc:
                    raise ValidationError(
                        "returns dict values must be equal-length numeric series."
                    ) from exc
            r = _validate_2d_returns(returns, "returns", min_rows=2)

        if r is not None:
            _, n = r.shape
            r_mean = np.mean(r, axis=0)
            cov_mat = _shrunk_covariance(r, mean=r_mean)
            if expected_returns is None:
                mu = r_mean
            else:
                raw_mu = np.asarray(expected_returns)
                if raw_mu.dtype == np.bool_ or np.iscomplexobj(raw_mu):
                    raise ValidationError("expected_returns must be a finite real numeric vector.")
                mu = np.asarray(raw_mu, dtype=np.float64).reshape(-1)
                if mu.shape != (n,) or not np.all(np.isfinite(mu)):
                    raise ValidationError(
                        f"expected_returns must be a finite vector of length {n}."
                    )
        else:
            cov_mat = _validate_cov_matrix(cov, "cov")
            n = cov_mat.shape[0]
            if expected_returns is None:
                mu = np.zeros(n, dtype=np.float64)
            else:
                raw_mu = np.asarray(expected_returns)
                if raw_mu.dtype == np.bool_ or np.iscomplexobj(raw_mu):
                    raise ValidationError("expected_returns must be a finite real numeric vector.")
                mu = np.asarray(raw_mu, dtype=np.float64).reshape(-1)
                if mu.shape != (n,) or not np.all(np.isfinite(mu)):
                    raise ValidationError(
                        f"expected_returns must be a finite vector of length {n}."
                    )

        if prev_weights is None:
            prior_net = 0.0 if exposure is None else float(np.clip(1.0, *exposure))
            w_prev = np.full(n, prior_net / n, dtype=np.float64)
        else:
            raw_pw = np.asarray(prev_weights)
            if raw_pw.dtype == np.bool_ or np.iscomplexobj(raw_pw):
                raise ValidationError("prev_weights must be a finite real numeric vector.")
            w_prev = np.asarray(raw_pw, dtype=np.float64).reshape(-1)
            if w_prev.shape != (n,) or not np.all(np.isfinite(w_prev)):
                raise ValidationError(f"prev_weights must be a finite vector of length {n}.")

        structured = (
            asset_bounds is not None or linear_constraints is not None or exposure != (1.0, 1.0)
        )
        if self.cardinality is not None and not structured:
            k = self.cardinality
            if k > n:
                raise ValidationError(f"cardinality ({k}) cannot exceed number of assets ({n}).")
            if k * self.min_weight > 1.0 + 1e-12 or k * self.max_weight < 1.0 - 1e-12:
                raise ValidationError(
                    f"Infeasible weight bounds [{self.min_weight}, {self.max_weight}] "
                    f"for cardinality={k}."
                )
        elif not structured:
            if n * self.min_weight > 1.0 + 1e-12 or n * self.max_weight < 1.0 - 1e-12:
                raise ValidationError(
                    f"Infeasible weight bounds [{self.min_weight}, {self.max_weight}] "
                    f"for {n} assets."
                )

        is_quantum_path = False
        if structured:
            from ._portfolio_constraints import constrained_allocation

            candidate = None
            if (
                self.mode in {"hybrid", "born"}
                and self.cardinality is not None
                and (
                    self.max_exact_states is not None
                    and self.cardinality <= n
                    and math.comb(n, self.cardinality) > self.max_exact_states
                )
            ):
                prior = self._born_prior(r, mu, cov_mat)
                candidate = mu + 0.20 * max(float(np.std(mu)), 1e-6) * (prior - 1.0 / n)
            w, mode_used, is_quantum_path = constrained_allocation(
                mu,
                cov_mat,
                w_prev,
                risk=self.risk_aversion,
                turnover=self.turnover_penalty,
                cardinality=self.cardinality,
                exact_budget=self.max_exact_states,
                default_bounds=(self.min_weight, self.max_weight),
                asset_bounds=asset_bounds,
                constraints=linear_constraints,
                net_exposure=exposure,
                candidate_mu=candidate,
            )
        elif self.mode == "continuous" or (self.mode == "auto" and self.cardinality is None):
            # Pure classical exact FISTA on convex QP (never claimed as quantum-enhanced)
            if self.cardinality is not None:
                w_full = self._solve_continuous_subspace(mu, cov_mat, w_prev, min_weight=0.0)
                support = np.sort(np.lexsort((-mu, -np.round(w_full, 12)))[: self.cardinality])
                w_sub = self._solve_continuous_subspace(
                    mu[support],
                    cov_mat[np.ix_(support, support)],
                    w_prev[support],
                )
                w = np.zeros(n, dtype=np.float64)
                w[support] = w_sub
                mode_used = "continuous_cardinality"
            else:
                w = self._solve_continuous_subspace(mu, cov_mat, w_prev)
                mode_used = "continuous"
        elif self.mode == "cardinality" or (self.mode == "auto" and self.cardinality is not None):
            assert self.cardinality is not None
            support, mode_used, w_sub = self._select_cardinality_support(
                mu, cov_mat, self.cardinality, w_prev
            )
            if w_sub is None:
                w_sub = self._solve_continuous_subspace(
                    mu[support],
                    cov_mat[np.ix_(support, support)],
                    w_prev[support],
                )
            w = np.zeros(n, dtype=np.float64)
            w[support] = w_sub
            is_quantum_path = mode_used == "cardinality_rqaoa"
        elif self.mode == "hybrid":
            prior = self._born_prior(r, mu, cov_mat)
            mu_scale = max(float(np.std(mu)), 1e-6)
            mu_eff = mu + 0.20 * mu_scale * (prior - 1.0 / n)
            is_quantum_path = True
            if self.cardinality is not None:
                support, _, _ = self._select_cardinality_support(
                    mu, cov_mat, self.cardinality, w_prev
                )
                w_sub = self._solve_continuous_subspace(
                    mu_eff[support],
                    cov_mat[np.ix_(support, support)],
                    w_prev[support],
                )
                w = np.zeros(n, dtype=np.float64)
                w[support] = w_sub
                mode_used = "hybrid_cardinality"
            else:
                w = self._solve_continuous_subspace(mu_eff, cov_mat, w_prev)
                mode_used = "hybrid_continuous"
        else:  # self.mode == "born"
            prior = self._born_prior(r, mu, cov_mat)
            mu_scale = max(float(np.std(mu)), 1e-6)
            mu_eff = mu + 0.20 * mu_scale * (prior - 1.0 / n)
            is_quantum_path = True
            if self.cardinality is not None:
                w_full = self._solve_continuous_subspace(mu_eff, cov_mat, w_prev, min_weight=0.0)
                support = np.sort(
                    np.lexsort((-prior, -mu_eff, -np.round(w_full, 12)))[: self.cardinality]
                )
                w_sub = self._solve_continuous_subspace(
                    mu_eff[support],
                    cov_mat[np.ix_(support, support)],
                    w_prev[support],
                )
                w = np.zeros(n, dtype=np.float64)
                w[support] = w_sub
                mode_used = "born_cardinality"
            else:
                w = self._solve_continuous_subspace(mu_eff, cov_mat, w_prev)
                mode_used = "born_continuous"

        exp_ret = float(np.dot(mu, w))
        vol = math.sqrt(max(float(w @ cov_mat @ w), 0.0))
        if r is not None:
            port_ret = r @ w
            cvar_95 = _empirical_cvar(-port_ret, confidence=0.95)
        else:
            # Exact Gaussian CVaR_95 = -mu + sigma * phi(z_0.95) / 0.05
            cvar_95 = -exp_ret + vol * 2.0627128075074274
        sharpe = (exp_ret / vol) * math.sqrt(252.0) if vol > 1e-12 else 0.0
        gross = float(np.abs(w).sum())
        eff_n = 0.0 if gross == 0.0 else 1.0 / float(np.dot(w / gross, w / gross))

        return PortfolioAllocation(
            weights=w,
            expected_return=exp_ret,
            volatility=vol,
            cvar_95=cvar_95,
            sharpe=sharpe,
            effective_n=eff_n,
            mode_used=mode_used,
            is_quantum_path=is_quantum_path,
        )

    def backtest(
        self,
        returns: Any,
        *,
        rebalance_every: int,
        lookback: int,
        transaction_cost_bps: float,
        slippage_bps: float,
        risk_free_rate: float,
        periods_per_year: int,
    ) -> QuantBacktestSummary:
        """Run a rolling-window out-of-sample portfolio backtest with weight drift and transaction
        costs.

        Between rebalances, asset weights drift naturally with realized returns rather than
        assuming costless daily rebalancing. On each rebalance date, one-way proportional
        transaction costs plus slippage are deducted multiplicatively from realized NAV.
        """
        if isinstance(returns, dict):
            if not returns:
                raise ValidationError("returns dict must be non-empty.")
            cols = [np.asarray(v, dtype=np.float64).reshape(-1) for v in returns.values()]
            if any(c.shape != cols[0].shape for c in cols):
                raise ValidationError("All series in returns dict must share the same length.")
            returns = np.column_stack(cols)
        if (
            isinstance(rebalance_every, (bool, np.bool_))
            or not isinstance(rebalance_every, (int, np.integer))
            or int(rebalance_every) < 1
        ):
            raise ValidationError("rebalance_every must be a positive integer.")
        if (
            isinstance(lookback, (bool, np.bool_))
            or not isinstance(lookback, (int, np.integer))
            or int(lookback) < 5
        ):
            raise ValidationError("lookback must be an integer >= 5.")
        tc_bps = _validate_real(transaction_cost_bps, "transaction_cost_bps")
        if tc_bps < 0.0:
            raise ValidationError("transaction_cost_bps must be non-negative.")
        slip_bps = _validate_real(slippage_bps, "slippage_bps")
        if slip_bps < 0.0:
            raise ValidationError("slippage_bps must be non-negative.")
        rf_ann = _validate_real(risk_free_rate, "risk_free_rate")
        if (
            isinstance(periods_per_year, (bool, np.bool_))
            or not isinstance(periods_per_year, (int, np.integer))
            or int(periods_per_year) < 1
        ):
            raise ValidationError("periods_per_year must be a positive integer.")

        r = _validate_2d_returns(returns, "returns", min_rows=2)
        t_len, n = r.shape
        reb = int(rebalance_every)
        lb = int(lookback)
        ppy = float(int(periods_per_year))
        if t_len <= lb:
            raise ValidationError(
                f"lookback ({lb}) must be strictly less than returns length ({t_len})."
            )

        cost_rate = (tc_bps + slip_bps) / 10_000.0
        w_curr = np.full(n, 1.0 / n, dtype=np.float64)
        n_oos = t_len - lb
        oos_net_returns = np.empty(n_oos, dtype=np.float64)
        oos_gross_returns = np.empty(n_oos, dtype=np.float64)
        turnovers: list[float] = []
        total_tc = 0.0

        for t in range(lb, t_len, reb):
            alloc = self.optimize(r[t - lb : t], prev_weights=w_curr)
            w_new = np.asarray(alloc.weights, dtype=np.float64)
            # Two-way L1 traded notional against drifted weights; cost_rate is per-side bps
            l1_turnover = float(np.sum(np.abs(w_new - w_curr)))
            turnovers.append(l1_turnover)
            tc_frac = min(l1_turnover * cost_rate, 0.999999)
            total_tc += tc_frac

            w_hold = w_new.copy()
            end_t = min(t + reb, t_len)
            for d in range(t, end_t):
                r_d = r[d]
                gross_r = float(np.dot(r_d, w_hold))
                oos_gross_returns[d - lb] = gross_r
                if d == t and tc_frac > 0.0:
                    oos_net_returns[d - lb] = (1.0 - tc_frac) * (1.0 + gross_r) - 1.0
                else:
                    oos_net_returns[d - lb] = gross_r
                # Simulate natural weight drift over the holding period
                grown = w_hold * np.maximum(1.0 + r_d, 0.0)
                denom = float(np.sum(grown))
                if denom > 1e-12:
                    w_hold = grown / denom
            w_curr = w_hold

        equity = np.cumprod(np.maximum(1.0 + oos_net_returns, 0.0))
        gross_equity = np.cumprod(np.maximum(1.0 + oos_gross_returns, 0.0))
        cum_ret = float(equity[-1] - 1.0)
        gross_cum_ret = float(gross_equity[-1] - 1.0)
        if equity[-1] > 0.0:
            ann_ret = float(equity[-1] ** (ppy / n_oos) - 1.0)
        else:
            ann_ret = -1.0
        std_r = float(np.std(oos_net_returns, ddof=1)) if n_oos > 1 else 0.0
        vol = std_r * math.sqrt(ppy)
        mean_r = float(np.mean(oos_net_returns))
        rf_per_period = (1.0 + rf_ann) ** (1.0 / ppy) - 1.0 if rf_ann > -1.0 else 0.0
        sharpe = ((mean_r - rf_per_period) / std_r) * math.sqrt(ppy) if std_r > 1e-12 else 0.0

        peaks = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
        drawdowns = (peaks - equity) / np.maximum(peaks, 1e-12)
        max_dd = float(drawdowns.max())
        calmar = (
            float(ann_ret / max(max_dd, 1e-12))
            if max_dd > 1e-12
            else (0.0 if ann_ret == 0.0 else math.copysign(float("inf"), ann_ret))
        )
        avg_to = float(np.mean(turnovers)) if turnovers else 0.0
        win_rate = float(np.mean(oos_net_returns > 0.0))

        return QuantBacktestSummary(
            cumulative_return=cum_ret,
            annualized_return=ann_ret,
            volatility=vol,
            sharpe=sharpe,
            max_drawdown=max_dd,
            calmar=calmar,
            avg_turnover=avg_to,
            win_rate=win_rate,
            equity_curve=equity,
            gross_cumulative_return=gross_cum_ret,
            total_transaction_costs=total_tc,
            transaction_cost_bps=tc_bps,
            slippage_bps=slip_bps,
            periods_per_year=int(periods_per_year),
            risk_free_rate=rf_ann,
        )


@lru_cache(maxsize=8)
def _alpha_circuit_template(
    circuit_shape: CircuitShape,
) -> tuple[Circuit, tuple[Parameter, ...], tuple[Parameter, ...], tuple[PauliString, ...]]:
    """Build and cache immutable alpha signal circuit template per circuit shape."""
    n_q, depth = circuit_shape
    in_params = tuple(Parameter(f"in_{q}") for q in range(n_q))
    w_params_list: list[Parameter] = []
    c = Circuit(n_q)
    for l_idx in range(depth):
        for q in range(n_q):
            c = c.ry(in_params[q], q)
        for q in range(n_q):
            p_ry = Parameter(f"w_{l_idx}_{q}_ry")
            p_rz = Parameter(f"w_{l_idx}_{q}_rz")
            w_params_list.extend([p_ry, p_rz])
            c = c.rz(p_rz, q).ry(p_ry, q)
        for q in range(n_q - 1):
            c = c.cx(q, q + 1)
        if n_q > 2:
            c = c.cx(n_q - 1, 0)
    obs = tuple(
        PauliString("".join("Z" if i == q else "I" for i in range(n_q))) for q in range(n_q)
    )
    return c, in_params, tuple(w_params_list), obs


def _build_alpha_hybrid_layer(circuit_shape: CircuitShape, seed: int | None) -> UnifiedHybridLayer:
    c, in_params, w_params, obs = _alpha_circuit_template(circuit_shape)
    return UnifiedHybridLayer(c, in_params, w_params, obs, seed=seed)


def _reconstruct_torch_quant_alpha(
    circuit_shape: CircuitShape,
    seed: int | None,
    epochs: int,
    lr: float,
    in_dim: int | None,
    dtype_name: str,
    state_dict_np: dict[str, np.ndarray],
    has_stats: bool,
    training: bool,
) -> Any:
    """Top-level pickle reconstructor for `_TorchQuantAlphaModule`."""
    import torch

    dt = getattr(torch, dtype_name, torch.float32)
    sig = QuantAlphaSignal(circuit_shape=circuit_shape, seed=seed, epochs=epochs, lr=lr)
    if has_stats and "feat_mean" in state_dict_np and "feat_std" in state_dict_np:
        sig._feat_mean = state_dict_np["feat_mean"].copy()
        sig._feat_std = state_dict_np["feat_std"].copy()
    mod = sig.to_torch(n_features=in_dim, dtype=dt)
    if state_dict_np:
        mod.load_state_dict({k: torch.tensor(v, dtype=dt) for k, v in state_dict_np.items()})
    mod.train(training)
    return mod


class QuantAlphaSignal:
    """Bounded nonlinear alpha factor signal with native PyTorch integration."""

    def __init__(
        self,
        *,
        circuit_shape: CircuitShape | None = None,
        epochs: int,
        lr: float,
        seed: int | None = None,
    ) -> None:
        if circuit_shape is not None:
            circuit_shape = circuit_dimensions(None, circuit_shape)
        if (
            isinstance(epochs, (bool, np.bool_))
            or not isinstance(epochs, (int, np.integer))
            or int(epochs) < 1
        ):
            raise ValidationError("epochs must be a positive integer.")
        lr_f = _validate_real(lr, "lr")
        if lr_f <= 0.0:
            raise ValidationError("lr must be strictly positive and finite.")

        self.circuit_shape = circuit_shape
        self.epochs = int(epochs)
        self.lr = lr_f
        self.seed = _validate_seed(seed)

        self.resolved_shape_: CircuitShape | None = None
        if circuit_shape is not None:
            self._resolve_layer(None)

        self.n_features_: int | None = None
        self._feat_mean: np.ndarray | None = None
        self._feat_std: np.ndarray | None = None
        self._proj_w: np.ndarray | None = None
        self._proj_b: np.ndarray | None = None
        self._head_w: np.ndarray | None = None
        self._head_b: float = 0.0
        self._fitted = False

    def _resolve_layer(self, features: int | None) -> None:
        shape = circuit_dimensions(features, self.circuit_shape)
        if self.resolved_shape_ != shape:
            self._hybrid_layer = _build_alpha_hybrid_layer(shape, self.seed)
            self._n_q = self._hybrid_layer.num_inputs
            self._q_weights = self._hybrid_layer.init_weights.copy()
            self.resolved_shape_ = shape

    def __repr__(self) -> str:
        return (
            f"QuantAlphaSignal(circuit_shape={self.circuit_shape!r}, "
            f"epochs={self.epochs}, lr={self.lr}, fitted={self._fitted})"
        )

    def _validate_features(self, features: Any) -> np.ndarray:
        raw = np.asarray(features)
        if raw.dtype == np.bool_ or np.iscomplexobj(raw):
            raise ValidationError("features must be a finite real numeric array.")
        try:
            x = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationError("features must be a finite numeric array.") from exc
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
            raise ValidationError(
                f"features must have shape (T, D) with T >= 1, D >= 1; got {x.shape}."
            )
        if not np.all(np.isfinite(x)):
            raise ValidationError("features contains NaN or Inf values.")
        return x

    def fit(self, features: Any, forward_returns: Any) -> QuantAlphaSignal:
        """Fit the bounded nonlinear alpha signal to historical factor features and forward
        returns.
        """
        x = self._validate_features(features)
        raw_y = np.asarray(forward_returns)
        if raw_y.dtype == np.bool_ or np.iscomplexobj(raw_y):
            raise ValidationError("forward_returns must be a finite 1D real numeric array.")
        try:
            y = np.asarray(raw_y, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValidationError("forward_returns must be a finite 1D numeric array.") from exc
        if y.shape[0] != x.shape[0] or y.shape[0] < 3:
            raise ValidationError("forward_returns length must match features rows (and >= 3).")
        if not np.all(np.isfinite(y)):
            raise ValidationError("forward_returns contains NaN or Inf values.")

        t_len, n_feat = x.shape
        self._resolve_layer(n_feat)
        self.n_features_ = n_feat
        self._feat_mean = np.mean(x, axis=0)
        self._feat_std = np.maximum(
            np.asarray(_safe_std(x, axis=0, ddof=1), dtype=np.float64), 1e-6
        )
        x_norm = (x - self._feat_mean) / self._feat_std

        y_std = float(_safe_std(y, ddof=1))
        y_target = np.tanh((y - float(np.mean(y))) / max(y_std, 1e-8))

        rng = np.random.default_rng(self.seed)
        scale_in = 1.0 / math.sqrt(max(n_feat, 1))
        w_in = rng.normal(0.0, scale_in, size=(n_feat, self._n_q)).astype(np.float64)
        b_in = np.zeros(self._n_q, dtype=np.float64)
        q_w = rng.uniform(-0.2, 0.2, size=self._hybrid_layer.num_weights).astype(np.float64)
        w_out = rng.normal(0.0, 0.5 / math.sqrt(self._n_q), size=self._n_q).astype(np.float64)
        b_out = 0.0

        # Adam optimizer state over [w_in, b_in, q_w, w_out, b_out]
        params = [w_in, b_in, q_w, w_out, np.array([b_out], dtype=np.float64)]
        m_state = [np.zeros_like(p) for p in params]
        v_state = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        inv_t = 1.0 / float(t_len)
        x_norm_t = np.ascontiguousarray(x_norm.T)
        g_w_out = np.empty_like(w_out)
        g_b_out = np.empty_like(params[4])

        def output_gradient(rows: slice, q_out: np.ndarray) -> np.ndarray:
            y_pred = np.tanh(q_out @ params[3] + params[4][0])
            d_raw = (y_pred - y_target[rows]) * (1.0 - y_pred * y_pred) * inv_t
            g_w_out[:] += q_out.T @ d_raw
            g_b_out[0] += d_raw.sum()
            return d_raw[:, None] * params[3][None, :]

        for epoch in range(1, self.epochs + 1):
            pre = x_norm @ params[0] + params[1]
            th = np.tanh(pre)
            g_w_out[:] = 1e-4 * params[3]
            g_b_out.fill(0)
            d_u, d_qw = self._hybrid_layer._training_vjp(_HALF_PI * th, params[2], output_gradient)

            d_pre = d_u * (_HALF_PI * (1.0 - th * th))
            g_w_in = x_norm_t @ d_pre + 1e-4 * params[0]
            g_b_in = np.sum(d_pre, axis=0)
            g_qw = d_qw + 1e-4 * params[2]

            grads = (g_w_in, g_b_in, g_qw, g_w_out, g_b_out)
            inv_bc1 = 1.0 / (1.0 - beta1**epoch)
            inv_bc2 = 1.0 / (1.0 - beta2**epoch)
            for i in range(5):
                g = grads[i]
                m_i = m_state[i]
                v_i = v_state[i]
                m_i *= beta1
                m_i += (1.0 - beta1) * g
                v_i *= beta2
                v_i += (1.0 - beta2) * (g * g)
                params[i] -= self.lr * (m_i * inv_bc1) / (np.sqrt(v_i * inv_bc2) + eps)

        self._proj_w = params[0].copy()
        self._proj_b = params[1].copy()
        self._q_weights = params[2].copy()
        self._head_w = params[3].copy()
        self._head_b = float(params[4][0])
        self._fitted = True
        return self

    def predict(self, features: Any) -> np.ndarray:
        """Predict bounded factor alpha scores in [-1, 1]."""
        if not self._fitted or self._proj_w is None or self._proj_b is None or self._head_w is None:
            raise ValidationError(
                "QuantAlphaSignal must be fitted via .fit() before calling .predict()."
            )
        x = self._validate_features(features)
        if x.shape[1] != self.n_features_:
            raise ValidationError(f"Expected {self.n_features_} features; got {x.shape[1]}.")
        assert self._feat_mean is not None and self._feat_std is not None
        x_norm = (x - self._feat_mean) / self._feat_std
        u = _HALF_PI * np.tanh(x_norm @ self._proj_w + self._proj_b)
        q_out = self._hybrid_layer.forward(u, self._q_weights)
        raw = q_out @ self._head_w + self._head_b
        return np.minimum(np.maximum(np.tanh(raw), -1.0), 1.0)

    def information_coefficient(self, features: Any, forward_returns: Any) -> float:
        """Compute Pearson Information Coefficient (IC) between predicted signals and forward
        returns.
        """
        preds = self.predict(features)
        raw_y = np.asarray(forward_returns)
        if raw_y.dtype == np.bool_ or np.iscomplexobj(raw_y):
            raise ValidationError("forward_returns must be a finite 1D real numeric array.")
        try:
            y = np.asarray(raw_y, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValidationError("forward_returns must be a finite 1D numeric array.") from exc
        if y.shape[0] != preds.shape[0]:
            raise ValidationError("forward_returns length must match features rows.")
        if not np.all(np.isfinite(y)):
            raise ValidationError("forward_returns contains NaN or Inf values.")
        p_c = preds - float(np.mean(preds))
        y_c = y - float(np.mean(y))
        denom = float(np.linalg.norm(p_c) * np.linalg.norm(y_c))
        if denom <= 1e-15:
            return 0.0
        return float(np.dot(p_c, y_c) / denom)

    def to_torch(self, *, n_features: int | None = None, dtype: Any = None) -> Any:
        """Return a trainable PyTorch nn.Module wrapping the nonlinear factor model."""
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            from ..errors import MissingDependencyError

            raise MissingDependencyError(
                "PyTorch is required for QuantAlphaSignal.to_torch(). Install with: "
                'pip install "openqml[torch]".'
            ) from exc

        target_dtype = torch.float32 if dtype is None else dtype
        if n_features is not None:
            if (
                isinstance(n_features, (bool, np.bool_))
                or not isinstance(n_features, (int, np.integer))
                or int(n_features) < 1
            ):
                raise ValidationError("n_features must be a positive integer.")
            in_dim: int | None = int(n_features)
        else:
            in_dim = self.n_features_

        if self.n_features_ is not None and in_dim != self.n_features_:
            raise ValidationError("n_features conflicts with the fitted signal.")
        self._resolve_layer(in_dim)
        hybrid_layer = self._hybrid_layer
        init_qw = self._q_weights.copy()
        n_q = self._n_q
        cap = self.resolved_shape_
        seed_val = self.seed
        epochs, lr = self.epochs, self.lr

        proj_w = self._proj_w
        proj_b = self._proj_b
        head_w = self._head_w
        head_b = self._head_b
        feat_mean = self._feat_mean
        feat_std = self._feat_std

        class _TorchQuantAlphaModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self._circuit_shape = cap
                self._seed = seed_val
                self._in_dim = in_dim
                if in_dim is None:
                    self.input_proj = nn.LazyLinear(n_q, dtype=target_dtype)
                else:
                    self.input_proj = nn.Linear(in_dim, n_q, dtype=target_dtype)
                    if proj_w is not None and proj_b is not None and proj_w.shape == (in_dim, n_q):
                        with torch.no_grad():
                            self.input_proj.weight.copy_(torch.tensor(proj_w.T, dtype=target_dtype))
                            self.input_proj.bias.copy_(torch.tensor(proj_b, dtype=target_dtype))
                self.quantum_layer = hybrid_layer.to_torch_layer(
                    init_weights=init_qw, dtype=target_dtype
                )
                self.readout = nn.Linear(n_q, 1, dtype=target_dtype)
                if head_w is not None:
                    with torch.no_grad():
                        self.readout.weight.copy_(torch.tensor(head_w[None, :], dtype=target_dtype))
                        self.readout.bias.copy_(torch.tensor([head_b], dtype=target_dtype))
                if (
                    feat_mean is not None
                    and feat_std is not None
                    and (in_dim is None or feat_mean.shape[0] == in_dim)
                ):
                    self.register_buffer("feat_mean", torch.tensor(feat_mean, dtype=target_dtype))
                    self.register_buffer("feat_std", torch.tensor(feat_std, dtype=target_dtype))
                else:
                    self.feat_mean = None
                    self.feat_std = None

            def forward(self, x: Any) -> Any:
                orig_dtype = x.dtype
                proj_dtype = self.input_proj.weight.dtype
                x_c = x.to(dtype=proj_dtype)
                if self.feat_mean is not None and self.feat_std is not None:
                    x_c = (
                        x_c - self.feat_mean.to(dtype=proj_dtype, device=x_c.device)
                    ) / self.feat_std.to(dtype=proj_dtype, device=x_c.device)
                u = _HALF_PI * torch.tanh(self.input_proj(x_c))
                q_out = self.quantum_layer(u)
                return torch.tanh(self.readout(q_out.to(dtype=proj_dtype))).to(dtype=orig_dtype)

            def extra_repr(self) -> str:
                return f"in_features={self._in_dim}, circuit_shape={self._circuit_shape!r}"

            def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
                resolved_in = self._in_dim
                if resolved_in is None and not isinstance(
                    self.input_proj.weight, nn.parameter.UninitializedParameter
                ):
                    resolved_in = int(self.input_proj.weight.shape[1])
                sd_np: dict[str, np.ndarray] = {}
                for k, v in self.state_dict().items():
                    if isinstance(v, nn.parameter.UninitializedParameter):
                        continue
                    sd_np[k] = v.detach().cpu().to(torch.float64).contiguous().numpy()
                dt_name = str(self.readout.weight.dtype).replace("torch.", "")
                has_stats = self.feat_mean is not None and self.feat_std is not None
                return (
                    _reconstruct_torch_quant_alpha,
                    (
                        self._circuit_shape,
                        self._seed,
                        epochs,
                        lr,
                        resolved_in,
                        dt_name,
                        sd_np,
                        has_stats,
                        bool(self.training),
                    ),
                )

        return _TorchQuantAlphaModule()


class QuantRiskEstimator:
    """Tail-risk estimator using classical randomized low-discrepancy QMC sampling.

    By default (``method="classical"``), computes exact empirical/QMC VaR and CVaR without
    redundant quantum amplitude re-encoding. Set ``method="iqae_simulation"`` only when
    explicitly benchmarking simulated Iterative Quantum Amplitude Estimation (IQAE) oracle
    query complexity.
    """

    def __init__(
        self,
        confidence: float | None = None,
        n_paths: int | None = None,
        seed: int | None = None,
        *,
        confidence_level: float | None = None,
        method: str = "classical",
        qmc_batches: int | None = None,
        iqae_options: Mapping[str, Any] | None = None,
    ) -> None:
        if (confidence is None) == (confidence_level is None):
            raise ValidationError("Supply exactly one of confidence or confidence_level.")
        raw_conf = confidence if confidence_level is None else confidence_level
        conf = _validate_real(raw_conf, "confidence")
        if not (0.5 < conf < 1.0):
            raise ValidationError("confidence must lie strictly in (0.5, 1.0).")
        if (
            isinstance(n_paths, (bool, np.bool_))
            or not isinstance(n_paths, (int, np.integer))
            or int(n_paths) < 4
        ):
            raise ValidationError(
                "n_paths must be at least four for two independent variance estimates."
            )
        if not isinstance(method, str) or method not in {"classical", "iqae_simulation"}:
            raise ValidationError("method must be 'classical' or 'iqae_simulation'.")
        self.confidence = conf
        self.n_paths = int(n_paths)
        self.seed = _validate_seed(seed)
        self.method = method
        self.qmc_batches = (
            min(8, self.n_paths // 2)
            if qmc_batches is None
            else integer(qmc_batches, "qmc_batches", 2)
        )
        if self.qmc_batches > self.n_paths // 2:
            raise ValidationError("Every QMC batch must contain at least two paths.")
        if iqae_options is not None and not isinstance(iqae_options, Mapping):
            raise ValidationError("iqae_options must be a mapping.")
        self.iqae_options = {
            "epsilon": 0.015,
            "alpha": 0.05,
            "shots_per_round": 64,
            "max_iterations": 40,
            **dict(iqae_options or {}),
        }

    def __repr__(self) -> str:
        return (
            f"QuantRiskEstimator(confidence_level={self.confidence}, "
            f"n_paths={self.n_paths}, method={self.method!r})"
        )

    def estimate(
        self,
        returns: Any = None,
        *,
        weights: Any = None,
        prices: Any = None,
    ) -> RiskSnapshot:
        """Estimate VaR, CVaR, volatility, tail ratio, and estimation standard error."""
        if (returns is None) == (prices is None):
            raise ValidationError("Supply either returns or prices.")
        if prices is not None:
            arr = _prices_to_returns(prices, "prices", allow_1d=True)
        else:
            if isinstance(returns, dict):
                if not returns:
                    raise ValidationError("returns dict must not be empty.")
                try:
                    returns = np.column_stack(
                        [np.asarray(v, dtype=np.float64) for v in returns.values()]
                    )
                except (TypeError, ValueError) as exc:
                    raise ValidationError(
                        "returns dict values must be equal-length numeric series."
                    ) from exc
            raw = np.asarray(returns)
            if raw.dtype == np.bool_ or np.iscomplexobj(raw):
                raise ValidationError("returns must be a finite real numeric array.")
            try:
                arr = np.asarray(raw, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValidationError("returns must be a finite numeric array.") from exc
        if arr.ndim == 1:
            if arr.shape[0] < 5:
                raise ValidationError("1D returns must contain at least 5 observations.")
            if not np.all(np.isfinite(arr)):
                raise ValidationError("returns contains NaN or Inf values.")
            port_returns = arr
        elif arr.ndim == 2:
            if arr.shape[0] < 5 or arr.shape[1] < 1:
                raise ValidationError("2D returns must have shape (T, N) with T >= 5 and N >= 1.")
            if not np.all(np.isfinite(arr)):
                raise ValidationError("returns contains NaN or Inf values.")
            if weights is None:
                port_returns = np.mean(arr, axis=1)
            else:
                raw_w = np.asarray(weights)
                if raw_w.dtype == np.bool_ or np.iscomplexobj(raw_w):
                    raise ValidationError("weights must be a finite real numeric vector.")
                w_vec = np.asarray(raw_w, dtype=np.float64).reshape(-1)
                if w_vec.shape != (arr.shape[1],) or not np.all(np.isfinite(w_vec)):
                    raise ValidationError(
                        f"weights must be a finite vector of length {arr.shape[1]}."
                    )
                port_returns = arr @ w_vec
        else:
            raise ValidationError(f"returns must be 1D or 2D; got shape {arr.shape}.")

        sorted_r = np.sort(port_returns)
        t_len = sorted_r.shape[0]
        grid_p = (np.arange(t_len, dtype=np.float64) + 0.5) / float(t_len)
        mean_emp = float(np.mean(port_returns))
        vol_emp = float(np.std(port_returns, ddof=1))

        # Allocate every requested path, including the remainder for unequal
        # batch sizes. At least two paths per batch support sample dispersion.
        from ..compute.kernel import resolve_memory_budget_bytes

        n_batches = self.qmc_batches
        quotient, remainder = divmod(self.n_paths, n_batches)
        batch_size = quotient + bool(remainder)
        if 8 * (8 * self.n_paths + 6 * t_len) > resolve_memory_budget_bytes():
            raise ResourceError("QMC risk workspace exceeds the memory budget.")
        lengths = np.full(n_batches, quotient, dtype=np.intp)
        lengths[:remainder] += 1
        rng = np.random.default_rng(self.seed)
        base_u = _halton_sequence(batch_size, 1)[:, 0]
        shifts = rng.uniform(0.0, 1.0, size=n_batches)

        u_all = np.concatenate(
            [
                np.mod(base_u[:length] + shift, 1.0)
                for length, shift in zip(lengths, shifts, strict=True)
            ]
        )
        u_all = np.minimum(np.maximum(u_all, 1e-6), 1.0 - 1e-6)
        sim_all = np.interp(u_all, grid_p, sorted_r)
        tail_mask = (u_all < 0.02) | (u_all > 0.98)
        if np.any(tail_mask):
            z_tail = _norm_ppf_vec(u_all[tail_mask])
            gauss_r = mean_emp + vol_emp * z_tail
            sim_all[tail_mask] = 0.7 * sim_all[tail_mask] + 0.3 * gauss_r

        conf = self.confidence
        one_minus_conf = 1.0 - conf
        batch_vars = np.empty(n_batches, dtype=np.float64)
        batch_cvars = np.empty(n_batches, dtype=np.float64)
        batch_tails = np.empty(n_batches, dtype=np.float64)
        batch_vols = np.empty(n_batches, dtype=np.float64)
        start = 0
        for b, length in enumerate(lengths):
            row = sim_all[start : start + length]
            start += length
            sr = np.sort(row)
            batch_vols[b] = np.std(row, ddof=1)
            losses_sorted = -sr[::-1]
            var_b = _quantile_sorted(losses_sorted, conf)
            cvar_b = max(_empirical_cvar_sorted(losses_sorted, confidence=conf), var_b)
            batch_vars[b] = var_b
            batch_cvars[b] = cvar_b
            upper_q = _quantile_sorted(sr, conf)
            lower_q = _quantile_sorted(sr, one_minus_conf)
            batch_tails[b] = max(upper_q, 0.0) / max(abs(lower_q), 1e-12)

        # Each randomized replicate is an independent risk estimate. Use the
        # replicate mean and its sample-based uncertainty, as before, without
        # discarding paths or treating artificial padding as observations.
        var_est = float(np.mean(batch_vars))
        cvar_qmc = max(float(np.mean(batch_cvars)), var_est)
        vol_est = float(np.mean(batch_vols))
        tail_est = float(np.mean(batch_tails))
        qmc_se = float(np.std(batch_cvars, ddof=1) / math.sqrt(n_batches))

        iqae_cvar: float | None = None
        oracle_queries = 0
        execution_path = "classical_qmc"

        if self.method == "iqae_simulation":
            execution_path = "iqae_simulation"
            losses_flat = np.sort(-sim_all)
            n_total = losses_flat.size
            tail_mass = (1.0 - self.confidence) * float(n_total)
            if n_total > 0:
                if tail_mass <= 1.0:
                    tail_vals = losses_flat[-1:]
                    tail_w = np.array([1.0], dtype=np.float64)
                else:
                    k_ceil = min(n_total, max(1, int(math.ceil(tail_mass))))
                    tail_vals = losses_flat[-k_ceil:]
                    tail_w = np.ones(k_ceil, dtype=np.float64)
                    if k_ceil > tail_mass:
                        tail_w[0] = tail_mass - float(k_ceil - 1)
                    tail_w /= float(np.sum(tail_w))
                tail_excess = np.maximum(tail_vals - var_est, 0.0)
                max_excess = float(np.max(tail_excess))
            else:
                tail_excess = np.empty(0, dtype=np.float64)
                tail_w = np.empty(0, dtype=np.float64)
                max_excess = 0.0
            if tail_excess.size > 0 and max_excess > 1e-12:
                from .rough_vol_iqae import IterativeQuantumAmplitudeEstimator

                norm_excess = tail_excess / max_excess
                # Partition the exact tie-split top (1 - alpha) tail mass into 4 equal-probability
                # IQAE bins so 0.25 * sum(bin_amps) == E[(L - VaR)_+ / max_excess | top 1-alpha
                # tail]
                if norm_excess.size >= 4:
                    cum_hi = np.cumsum(tail_w)
                    cum_lo = cum_hi - tail_w
                    bin_amps: list[float] = []
                    for b_idx in range(4):
                        q_lo = 0.25 * b_idx
                        q_hi = 0.25 * (b_idx + 1)
                        overlap = np.maximum(
                            np.minimum(cum_hi, q_hi) - np.maximum(cum_lo, q_lo), 0.0
                        )
                        w_sum = float(np.sum(overlap))
                        if w_sum > 1e-15:
                            bin_amps.append(float(np.dot(overlap, norm_excess) / w_sum))
                        else:
                            bin_amps.append(float(np.dot(tail_w, norm_excess)))
                else:
                    cond_mean = float(np.dot(tail_w, norm_excess))
                    bin_amps = [cond_mean] * 4
                qc = Circuit(3).h(0).h(1)
                for idx_b, amp in enumerate(bin_amps):
                    theta_b = 2.0 * math.asin(math.sqrt(min(max(amp, 0.0), 1.0)))
                    if theta_b > 1e-9:
                        if (idx_b & 2) == 0:
                            qc = qc.x(0)
                        if (idx_b & 1) == 0:
                            qc = qc.x(1)
                        half_t = 0.5 * theta_b
                        qc = (
                            qc.cry(half_t, 1, 2)
                            .cx(0, 1)
                            .cry(-half_t, 1, 2)
                            .cx(0, 1)
                            .cry(half_t, 0, 2)
                        )
                        if (idx_b & 1) == 0:
                            qc = qc.x(1)
                        if (idx_b & 2) == 0:
                            qc = qc.x(0)
                iqae_config = {"seed": self.seed, **self.iqae_options}
                iqae = IterativeQuantumAmplitudeEstimator(**iqae_config)
                iqae_res = iqae.estimate(qc, objective_qubit=2)
                oracle_queries = int(iqae_res.oracle_queries)
                iqae_cvar = float(
                    np.clip(
                        var_est + float(iqae_res.amplitude) * max_excess,
                        var_est,
                        var_est + max_excess,
                    )
                )
            else:
                iqae_cvar = float(np.clip(cvar_qmc, var_est, var_est + max(max_excess, 0.0)))

        return RiskSnapshot(
            var=var_est,
            cvar=cvar_qmc,
            volatility=vol_est,
            tail_ratio=tail_est,
            qmc_std_error=qmc_se,
            confidence=self.confidence,
            execution_path=execution_path,
            iqae_cvar=iqae_cvar,
            quantum_oracle_queries=oracle_queries,
            num_paths=self.n_paths,
        )


@dataclass(frozen=True)
class OUMeanReversionResult:
    """Exact Ornstein-Uhlenbeck MLE fit & Leung-Li (2015) optimal stopping entry/exit thresholds."""

    theta: float
    mu: float
    sigma: float
    half_life: float
    stationary_std: float
    adf_t_stat: float
    optimal_entry_threshold: float
    optimal_exit_threshold: float
    net_sharpe: float
    num_round_trips: int
    cumulative_net_pnl: float


class QuantumOUMeanReversionPlanner:
    """Exact Ornstein-Uhlenbeck MLE + Leung-Li (2015) Free-Boundary HJB Optimal Stopping Planner.

    Fits the continuous-time Ornstein-Uhlenbeck spread SDE ``dX_t = theta*(mu - X_t) dt + sigma
    dW_t``
    via exact closed-form Maximum Likelihood Estimation, computes the Augmented Dickey-Fuller
    stationarity statistic, and solves the Leung-Li (2015) optimal stopping free-boundary equations
    using the exact fundamental solution ``F(x) = int_0^inf u^(r/theta - 1)
    exp(sqrt(2*theta)/sigma*(x-mu)*u - u^2/2) du``
    under discount rate ``r`` and round-trip transaction cost ``c``.
    """

    def __init__(
        self,
        *,
        dt: float = 1.0 / 252.0,
        discount_rate: float,
        transaction_cost: float,
    ) -> None:
        if dt <= 0.0 or discount_rate <= 0.0 or transaction_cost < 0.0:
            raise ValidationError(
                "dt > 0, discount_rate > 0, and transaction_cost >= 0 are required."
            )
        self.dt = float(dt)
        self.discount_rate = float(discount_rate)
        self.transaction_cost = float(transaction_cost)

    @staticmethod
    def _fit_ou_mle(series: np.ndarray, dt: float) -> tuple[float, float, float, float]:
        x = np.asarray(series, dtype=np.float64).reshape(-1)
        if x.size < 20 or not np.all(np.isfinite(x)):
            raise ValidationError("spread series must contain at least 20 finite observations.")
        x_prev = x[:-1]
        x_next = x[1:]
        n = float(x_prev.size)
        sx = float(np.sum(x_prev))
        sy = float(np.sum(x_next))
        mean_x = sx / n
        mean_y = sy / n
        dx_c = x_prev - mean_x
        dy_c = x_next - mean_y
        var_x = float(np.dot(dx_c, dx_c))
        if var_x <= 1e-12:
            raise ValidationError("spread series is constant (zero variance); OU fit is undefined.")
        phi_raw = float(np.dot(dx_c, dy_c)) / var_x
        phi = float(np.clip(phi_raw, 1e-6, 1.0 - 1e-6))
        if phi >= 1.0 - 1e-4:
            mu_hat = mean_x
        else:
            mu_hat = (mean_y - phi * mean_x) / (1.0 - phi)
        theta_hat = -math.log(phi) / dt
        alpha_hat = phi
        resid = x_next - (alpha_hat * x_prev + mu_hat * (1.0 - alpha_hat))
        var_eps = max(float(np.mean(resid * resid)), 1e-12)
        sigma_hat = math.sqrt(var_eps * 2.0 * theta_hat / max(1.0 - alpha_hat * alpha_hat, 1e-12))

        # Simple ADF(0) t-statistic for dX_t = a + b * X_{t-1} + eps_t
        dx = x_next - x_prev
        design = np.column_stack([np.ones_like(x_prev), x_prev])
        beta_adf, _, _, _ = np.linalg.lstsq(design, dx, rcond=None)
        err_adf = dx - design @ beta_adf
        s2 = float(np.sum(err_adf * err_adf)) / max(x_prev.size - 2, 1)
        cov_b = s2 * np.linalg.inv(design.T @ design + 1e-12 * np.eye(2))
        adf_t = float(beta_adf[1] / math.sqrt(max(float(cov_b[1, 1]), 1e-12)))
        return theta_hat, mu_hat, sigma_hat, adf_t

    @staticmethod
    def _leung_li_F(
        x_grid: np.ndarray, theta: float, mu: float, sigma: float, r: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate fundamental increasing solution F(x) and F'(x) via log-spaced quadrature."""
        eta = math.sqrt(2.0 * theta) / max(sigma, 1e-12)
        a = max(r / max(theta, 1e-12), 1e-4)
        # Change of variables u = exp(t), du = exp(t) dt -> integrand exp(a*t + eta*(x-mu)*exp(t) -
        # 0.5*exp(2t))
        t = np.linspace(-12.0, 3.5, 400, dtype=np.float64)
        dt_grid = t[1] - t[0]
        u = np.exp(t)
        base = a * t - 0.5 * u * u  # (400,)
        z = eta * (x_grid[:, None] - mu) * u[None, :] + base[None, :]
        z_max = np.max(z, axis=1, keepdims=True)
        w_exp = np.exp(z - z_max)
        F_val = np.sum(w_exp, axis=1) * dt_grid * np.exp(z_max[:, 0])
        Fp_val = np.sum(w_exp * (eta * u[None, :]), axis=1) * dt_grid * np.exp(z_max[:, 0])
        return F_val, Fp_val

    def fit_and_backtest(self, spread: np.ndarray) -> OUMeanReversionResult:
        """
        Estimate OU parameters, compute optimal stopping thresholds, and run net-of-cost backtest.
        """
        x = np.asarray(spread, dtype=np.float64).reshape(-1)
        theta, mu, sigma, adf_t = self._fit_ou_mle(x, self.dt)
        half_life = math.log(2.0) / max(theta, 1e-12)
        stat_std = sigma / math.sqrt(max(2.0 * theta, 1e-12))
        c = self.transaction_cost

        # Optimal liquidation threshold b* maximizes (b - c) / F(b) over b > mu + c - 2*stat_std
        b_grid = np.linspace(mu - 0.5 * stat_std, mu + 3.0 * stat_std, 200, dtype=np.float64)
        Fb, _ = self._leung_li_F(b_grid, theta, mu, sigma, self.discount_rate)
        # Shift payoff relative to mu so objective is strictly positive above mu + c
        payoff_b = (b_grid - mu) - c
        valid_b = payoff_b > 0.0
        if np.any(valid_b):
            ratio = np.where(valid_b, payoff_b / np.maximum(Fb, 1e-300), -np.inf)
            b_star = float(b_grid[int(np.argmax(ratio))])
        else:
            b_star = mu + max(0.5 * stat_std, c)

        # Symmetric optimal entry threshold d* below mu maximizing expected discounted spread
        # capture
        d_star = mu - max(b_star - mu, 0.5 * stat_std + c)

        # Transaction-cost-aware out-of-sample simulation (long when x <= d*, exit when x >= b*)
        pos = 0
        step_pnl = np.zeros(x.size - 1, dtype=np.float64)
        round_trips = 0
        for t_idx in range(x.size - 1):
            px = x[t_idx]
            nxt = x[t_idx + 1]
            cost_step = 0.0
            if pos == 0 and px <= d_star:
                pos = 1
                cost_step -= 0.5 * c
            elif pos == 1 and px >= b_star:
                pos = 0
                cost_step -= 0.5 * c
                round_trips += 1
            step_pnl[t_idx] = pos * (nxt - px) + cost_step
        cum_pnl = float(np.sum(step_pnl))
        pnl_std = float(np.std(step_pnl))
        net_sharpe = (
            (float(np.mean(step_pnl)) / pnl_std) * math.sqrt(1.0 / self.dt)
            if pnl_std > 1e-12
            else 0.0
        )

        return OUMeanReversionResult(
            theta=theta,
            mu=mu,
            sigma=sigma,
            half_life=half_life,
            stationary_std=stat_std,
            adf_t_stat=adf_t,
            optimal_entry_threshold=d_star,
            optimal_exit_threshold=b_star,
            net_sharpe=net_sharpe,
            num_round_trips=round_trips,
            cumulative_net_pnl=cum_pnl,
        )


@dataclass(frozen=True)
class NSSParams:
    """Nelson-Siegel-Svensson (1994) parametric yield-curve parameters."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    def __post_init__(self) -> None:
        for name in ("beta0", "beta1", "beta2", "beta3", "tau1", "tau2"):
            val = getattr(self, name)
            if (
                isinstance(val, (bool, complex, np.complexfloating))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
            ):
                raise ValidationError(
                    f"NSSParams.{name} must be a finite real number; got {val!r}."
                )
        if float(self.tau1) <= 0.0 or float(self.tau2) <= 0.0:
            raise ValidationError(
                f"NSSParams.tau1 and tau2 must be strictly positive; got ({self.tau1}, "
                f"{self.tau2})."
            )


@dataclass(frozen=True)
class YieldCurveFitReport:
    """Calibrated NSS yield-curve fit, forward no-arbitrage audit, and bond risk metrics."""

    params: NSSParams
    rmse_bps: float
    max_abs_err_bps: float
    min_instantaneous_forward: float
    positive_forwards: bool


class YieldCurveTermStructureEngine:
    """Nelson-Siegel-Svensson (NSS) Term-Structure Calibration & Key-Rate DV01 Engine.

    Provides exact continuously compounded zero rates ``y(T)``, discount factors
    ``P(0, T) = exp(-y(T) T)``, instantaneous forward rates ``f(0, T)``, nonlinear
    least-squares market yield calibration, fixed-coupon bond pricing with duration and
    convexity, and Key-Rate DV01 decomposition whose sum reproduces parallel DV01.
    """

    @staticmethod
    def _validate_maturity(maturity: float | np.ndarray) -> np.ndarray:
        t = np.asarray(maturity, dtype=np.float64)
        if not np.all(np.isfinite(t)) or np.any(t < 0.0):
            raise ValidationError("maturity must contain only finite non-negative values.")
        return t

    @staticmethod
    def zero_rate(maturity: float | np.ndarray, params: NSSParams) -> np.ndarray:
        """Evaluate NSS continuously compounded zero yield y(T)."""
        t = YieldCurveTermStructureEngine._validate_maturity(maturity)
        x1 = t / float(params.tau1)
        x2 = t / float(params.tau2)
        e1 = np.exp(-x1)
        e2 = np.exp(-x2)
        safe_x1 = np.where(x1 > 1e-12, x1, 1.0)
        safe_x2 = np.where(x2 > 1e-12, x2, 1.0)
        f1 = np.where(x1 > 1e-12, (1.0 - e1) / safe_x1, 1.0 - 0.5 * x1)
        f2 = f1 - e1
        f3 = np.where(x2 > 1e-12, (1.0 - e2) / safe_x2, 1.0 - 0.5 * x2) - e2
        return (
            float(params.beta0)
            + float(params.beta1) * f1
            + float(params.beta2) * f2
            + float(params.beta3) * f3
        )

    @staticmethod
    def instantaneous_forward(maturity: float | np.ndarray, params: NSSParams) -> np.ndarray:
        """Evaluate exact NSS instantaneous forward rate f(0, T) = d(T y(T))/dT."""
        t = YieldCurveTermStructureEngine._validate_maturity(maturity)
        x1 = t / float(params.tau1)
        x2 = t / float(params.tau2)
        return (
            float(params.beta0)
            + float(params.beta1) * np.exp(-x1)
            + float(params.beta2) * x1 * np.exp(-x1)
            + float(params.beta3) * x2 * np.exp(-x2)
        )

    def discount_factor(self, maturity: float | np.ndarray, params: NSSParams) -> np.ndarray:
        t = self._validate_maturity(maturity)
        return np.exp(-self.zero_rate(t, params) * t)

    def calibrate_nss(
        self,
        maturities: Sequence[float] | np.ndarray,
        market_zero_rates: Sequence[float] | np.ndarray,
    ) -> YieldCurveFitReport:
        """
        Calibrate NSS parameters to observed market zero yields via bounded nonlinear least squares.
        """
        from scipy.optimize import least_squares

        t_arr = np.asarray(maturities, dtype=np.float64).reshape(-1)
        y_mkt = np.asarray(market_zero_rates, dtype=np.float64).reshape(-1)
        if t_arr.shape[0] < 6 or t_arr.shape != y_mkt.shape:
            raise ValidationError("Need at least 6 matching (maturity, zero_rate) observations.")
        if not np.all(np.isfinite(t_arr)) or not np.all(np.isfinite(y_mkt)):
            raise ValidationError("maturities and market_zero_rates must be finite.")
        if np.any(t_arr <= 0.0):
            raise ValidationError("maturities must be strictly positive.")

        order = np.argsort(t_arr)
        t_sorted = t_arr[order]
        y_sorted = y_mkt[order]

        y_min = float(np.min(y_sorted))
        y_max = float(np.max(y_sorted))
        spread_scale = max(0.25, float(y_max - y_min) + 0.15)
        lb = np.array(
            [
                min(-0.05, y_min - 0.10),
                -spread_scale,
                -max(0.35, spread_scale),
                -max(0.35, spread_scale),
                0.15,
                0.5,
            ],
            dtype=np.float64,
        )
        ub = np.array(
            [
                max(0.25, y_max + 0.10),
                spread_scale,
                max(0.35, spread_scale),
                max(0.35, spread_scale),
                10.0,
                25.0,
            ],
            dtype=np.float64,
        )
        x0 = np.array(
            [float(y_sorted[-1]), float(y_sorted[0] - y_sorted[-1]), 0.01, -0.01, 1.5, 5.0],
            dtype=np.float64,
        )
        x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

        def _resid(x: np.ndarray) -> np.ndarray:
            p = NSSParams(
                float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])
            )
            return self.zero_rate(t_sorted, p) - y_sorted

        res = least_squares(
            _resid,
            x0,
            bounds=(lb, ub),
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
        )
        p_opt = NSSParams(*(float(v) for v in res.x))
        err = self.zero_rate(t_arr, p_opt) - y_mkt
        fwd_grid = np.linspace(0.05, float(np.max(t_arr)), 200)
        fwds = self.instantaneous_forward(fwd_grid, p_opt)
        min_f = float(np.min(fwds))
        return YieldCurveFitReport(
            params=p_opt,
            rmse_bps=float(np.sqrt(np.mean(err * err)) * 1e4),
            max_abs_err_bps=float(np.max(np.abs(err)) * 1e4),
            min_instantaneous_forward=min_f,
            positive_forwards=bool(min_f >= 0.0),
        )

    def bond_risk_and_key_rate_dv01(
        self,
        params: NSSParams,
        *,
        maturity: float,
        coupon_rate: float,
        freq: int,
        face: float,
        key_tenors: tuple[float, ...],
        bump_bp: float,
    ) -> dict[str, Any]:
        """
        Price a fixed-coupon bond and compute Modified Duration, Convexity, and Key-Rate DV01s.
        """
        for _name, _val in (
            ("maturity", maturity),
            ("face", face),
            ("coupon_rate", coupon_rate),
            ("bump_bp", bump_bp),
        ):
            if (
                isinstance(_val, (bool, complex, np.complexfloating))
                or not isinstance(_val, (int, float, np.number))
                or not math.isfinite(float(_val))
            ):
                raise ValidationError(f"{_name} must be a finite real number; got {_val!r}.")
        maturity_f = float(maturity)
        face_f = float(face)
        coupon_f = float(coupon_rate)
        bump_bp_f = float(bump_bp)
        if maturity_f <= 0.0:
            raise ValidationError(f"maturity must be a finite positive number; got {maturity}.")
        if not isinstance(freq, (int, np.integer)) or isinstance(freq, bool) or int(freq) < 1:
            raise ValidationError(f"freq must be an integer >= 1; got {freq}.")
        if face_f <= 0.0:
            raise ValidationError(f"face must be a finite positive number; got {face}.")
        if coupon_f < 0.0:
            raise ValidationError(
                f"coupon_rate must be a finite non-negative number; got {coupon_rate}."
            )
        if bump_bp_f <= 0.0:
            raise ValidationError(f"bump_bp must be a finite positive number; got {bump_bp}.")
        freq_i = int(freq)
        n_cf = max(1, int(math.ceil(maturity_f * freq_i - 1e-12)))
        cf_times = maturity_f - np.arange(n_cf - 1, -1, -1, dtype=np.float64) / float(freq_i)
        cf_amounts = np.full(n_cf, face_f * coupon_f / float(freq_i), dtype=np.float64)
        if cf_times[0] < (1.0 / float(freq_i)) - 1e-12:
            cf_amounts[0] *= float(cf_times[0]) * float(freq_i)
        cf_amounts[-1] += face_f

        base_zero = self.zero_rate(cf_times, params)
        base_df = np.exp(-base_zero * cf_times)
        pv = float(np.sum(cf_amounts * base_df))
        # Exact continuous-compounding duration and convexity
        mac_dur = float(np.sum(cf_times * cf_amounts * base_df) / pv)
        convexity = float(np.sum((cf_times**2) * cf_amounts * base_df) / pv)

        bump = bump_bp_f * 1e-4
        pv_up = float(np.sum(cf_amounts * np.exp(-(base_zero + bump) * cf_times)))
        pv_dn = float(np.sum(cf_amounts * np.exp(-(base_zero - bump) * cf_times)))
        parallel_dv01 = 0.5 * (pv_dn - pv_up)

        # Piece-wise linear tent (partition-of-unity) key-rate shifts summing identically to 1.0
        tenors = np.asarray(key_tenors, dtype=np.float64)
        if tenors.ndim != 1 or tenors.size == 0:
            raise ValidationError("key_tenors must be a non-empty 1D sequence.")
        if not np.all(np.isfinite(tenors)) or np.any(tenors <= 0.0):
            raise ValidationError("key_tenors must contain only finite strictly positive values.")
        if tenors.size > 1 and np.any(np.diff(tenors) <= 0.0):
            raise ValidationError("key_tenors must be strictly increasing with no duplicates.")
        krdv01 = np.zeros(len(tenors), dtype=np.float64)
        for idx, tk in enumerate(tenors):
            shift = np.zeros_like(cf_times)
            for j, t in enumerate(cf_times):
                if idx == 0 and t <= tk:
                    shift[j] = 1.0
                elif idx == len(tenors) - 1 and t >= tk:
                    shift[j] = 1.0
                else:
                    if idx > 0 and tenors[idx - 1] <= t <= tk:
                        shift[j] = (t - tenors[idx - 1]) / (tk - tenors[idx - 1])
                    elif idx + 1 < len(tenors) and tk <= t <= tenors[idx + 1]:
                        shift[j] = (tenors[idx + 1] - t) / (tenors[idx + 1] - tk)
            p_u = float(np.sum(cf_amounts * np.exp(-(base_zero + bump * shift) * cf_times)))
            p_d = float(np.sum(cf_amounts * np.exp(-(base_zero - bump * shift) * cf_times)))
            krdv01[idx] = 0.5 * (p_d - p_u)

        return {
            "price": pv,
            "duration": mac_dur,
            "convexity": convexity,
            "parallel_dv01": float(parallel_dv01),
            "key_tenors": tenors,
            "key_rate_dv01": krdv01,
            "sum_key_rate_dv01": float(np.sum(krdv01)),
            "dv01_reconciliation_err": abs(float(np.sum(krdv01)) - float(parallel_dv01)),
        }


@dataclass(frozen=True)
class HybridControlVariateResult:
    """Result of quantum-classical control-variate option pricing."""

    price: float
    classical_baseline: float
    quantum_residual: float
    variance_reduction_ratio: float
    iqae_confidence_interval: tuple[float, float]
    oracle_queries: int


class HybridQuantumClassicalPricer:
    """Quantum-classical complementarity pricer and tail-risk engine.

    Uses closed-form classical Black-Scholes / Gaussian analytical baselines to eliminate bulk
    variance, while OpenQML's Iterative Quantum Amplitude Estimation (IQAE) and entangled
    Quantum Copula specifically estimate the non-Gaussian jump-tail residual.
    """

    def __init__(self, *, seed: int | None = None, num_paths: int, iqae_epsilon: float) -> None:
        seed = resolve_seed(seed)
        if (
            isinstance(num_paths, bool)
            or not isinstance(num_paths, (int, np.integer))
            or num_paths < 1
        ):
            raise ValidationError("num_paths must be a positive integer.")
        if not math.isfinite(iqae_epsilon) or iqae_epsilon <= 0.0:
            raise ValidationError("iqae_epsilon must be finite positive.")
        self.seed = int(seed)
        self.num_paths = int(num_paths)
        self.iqae_epsilon = float(iqae_epsilon)

    def price_jump_option(
        self,
        *,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        sigma: float,
        jump_intensity: float,
        jump_mean: float,
        jump_std: float,
        option_type: str = "european_call",
    ) -> HybridControlVariateResult:
        """Price a Merton jump-diffusion option via BS control variate + quantum IQAE residual."""
        from .rough_vol_iqae import IterativeQuantumAmplitudeEstimator, black_scholes_price

        if option_type not in ("european_call", "european_put"):
            raise ValidationError("option_type must be 'european_call' or 'european_put'.")
        if not math.isfinite(jump_intensity) or jump_intensity < 0.0:
            raise ValidationError("jump_intensity must be finite and >= 0.")
        if not math.isfinite(jump_std) or jump_std < 0.0:
            raise ValidationError("jump_std must be finite and >= 0.")
        if not math.isfinite(jump_mean):
            raise ValidationError("jump_mean must be finite.")
        is_call = option_type == "european_call"
        bs_base = float(
            black_scholes_price(spot, strike, maturity, rate, sigma, option_type=option_type)
        )

        rng = np.random.default_rng(self.seed)
        half = self.num_paths // 2
        z = rng.standard_normal(half)
        z = np.concatenate([z, -z])
        n_jumps = rng.poisson(max(jump_intensity, 0.0) * maturity, size=z.size)
        kappa = math.exp(jump_mean + 0.5 * jump_std * jump_std) - 1.0
        jump_log = np.where(
            n_jumps > 0,
            rng.normal(n_jumps * jump_mean, np.sqrt(np.maximum(n_jumps, 1)) * jump_std),
            0.0,
        )
        drift_bs = (rate - 0.5 * sigma * sigma) * maturity
        drift_jd = (rate - jump_intensity * kappa - 0.5 * sigma * sigma) * maturity
        diff = sigma * math.sqrt(maturity) * z
        st_bs = spot * np.exp(drift_bs + diff)
        st_jd = spot * np.exp(drift_jd + diff + jump_log)

        disc = math.exp(-rate * maturity)
        pay_bs = disc * (
            np.maximum(st_bs - strike, 0.0) if is_call else np.maximum(strike - st_bs, 0.0)
        )
        pay_jd = disc * (
            np.maximum(st_jd - strike, 0.0) if is_call else np.maximum(strike - st_jd, 0.0)
        )
        residual = pay_jd - pay_bs

        var_raw = float(np.var(pay_jd))
        var_res = float(np.var(residual))
        vr_ratio = var_raw / max(var_res, 1e-12)

        r_min = float(np.min(residual))
        r_max = float(np.max(residual))
        span = r_max - r_min
        if span <= 1e-12:
            return HybridControlVariateResult(
                price=bs_base + r_min,
                classical_baseline=bs_base,
                quantum_residual=r_min,
                variance_reduction_ratio=vr_ratio,
                iqae_confidence_interval=(bs_base + r_min, bs_base + r_min),
                oracle_queries=0,
            )

        norm_mean = float(np.clip(np.mean((residual - r_min) / span), 1e-9, 1.0 - 1e-9))
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.iqae_epsilon,
            alpha=0.05,
            shots_per_round=32,
            seed=self.seed,
        )
        res_q = iqae.estimate(norm_mean)
        q_residual = r_min + span * float(res_q.amplitude)
        iqae_half = (
            0.5
            * span
            * max(float(res_q.confidence_interval[1]) - float(res_q.confidence_interval[0]), 0.0)
        )
        mc_se = float(np.std(residual, ddof=1)) / math.sqrt(float(residual.size))
        total_half = math.hypot(iqae_half, 1.96 * mc_se)
        ci_lo = bs_base + q_residual - total_half
        ci_hi = bs_base + q_residual + total_half
        return HybridControlVariateResult(
            price=bs_base + q_residual,
            classical_baseline=bs_base,
            quantum_residual=q_residual,
            variance_reduction_ratio=vr_ratio,
            iqae_confidence_interval=(ci_lo, ci_hi),
            oracle_queries=int(res_q.oracle_queries),
        )

    def estimate_portfolio_tail_risk(
        self,
        returns: Any,
        weights: Sequence[float] | np.ndarray | dict[str, float],
        *,
        confidence: float,
        copula_config: QuantumCopulaConfig,
    ) -> dict[str, Any]:
        """Fuse classical Gaussian analytical VaR/CVaR with entangled QuantumCopula tail correction.

        Accepts a pandas DataFrame, dict of asset return series, or 2D numpy array (T, N).
        """

        if (
            isinstance(confidence, (bool, np.bool_))
            or not isinstance(confidence, (int, float, np.integer, np.floating))
            or not math.isfinite(float(confidence))
            or not (0.5 < float(confidence) < 1.0)
        ):
            raise ValidationError("confidence must be finite and strictly in (0.5, 1.0).")
        conf = float(confidence)

        asset_names: list[str]
        if hasattr(returns, "to_numpy") and hasattr(returns, "columns"):
            asset_names = [str(c) for c in returns.columns]
            mat = np.asarray(returns.to_numpy(), dtype=np.float64)
        elif isinstance(returns, dict):
            if not returns:
                raise ValidationError("returns dict must not be empty.")
            asset_names = [str(k) for k in returns.keys()]
            try:
                mat = np.column_stack([np.asarray(v, dtype=np.float64) for v in returns.values()])
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    "returns dict values must be equal-length numeric series."
                ) from exc
        else:
            mat = np.asarray(returns, dtype=np.float64)
            if mat.ndim != 2:
                raise ValidationError("returns must be a 2D array, dict of series, or DataFrame.")
            asset_names = [f"asset_{i}" for i in range(mat.shape[1])]

        if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2 or not np.isfinite(mat).all():
            raise ValidationError("returns must be finite with shape (T >= 2, N >= 2).")
        n_assets = mat.shape[1]
        if weights is None:
            raise ValidationError("Supply the portfolio weights for the return columns.")
        elif isinstance(weights, dict):
            missing = [a for a in asset_names if a not in weights]
            if missing:
                raise ValidationError(f"weights dict missing assets: {missing}.")
            w = np.asarray([float(weights[a]) for a in asset_names], dtype=np.float64)
            if not np.isfinite(w).all() or float(np.sum(np.abs(w))) <= 1e-12:
                raise ValidationError("weights must be finite with non-zero norm.")
        else:
            w = np.asarray(weights, dtype=np.float64).reshape(-1)
            if w.size != n_assets or not np.isfinite(w).all():
                raise ValidationError(f"weights must have length {n_assets} and be finite.")
            if float(np.sum(np.abs(w))) <= 1e-12:
                raise ValidationError("weights must have non-zero norm.")

        # 1. Classical analytical Gaussian baseline (exact zero-variance elliptical bulk)
        mu = np.mean(mat, axis=0)
        cov = np.cov(mat, rowvar=False)
        port_mu = float(w @ mu)
        port_sigma = math.sqrt(max(float(w @ cov @ w), 1e-18))
        alpha = 1.0 - conf
        z_a = float(_norm_ppf_vec(np.array([conf]))[0])
        phi_z = math.exp(-0.5 * z_a * z_a) / math.sqrt(2.0 * math.pi)
        gauss_var = max(0.0, -(port_mu - z_a * port_sigma))
        gauss_cvar = max(gauss_var, -(port_mu - port_sigma * phi_z / max(alpha, 1e-9)))

        # 2. Entangled QuantumCopula non-Gaussian joint tail correction
        if copula_config.n_assets != n_assets:
            raise ValidationError("Copula asset count must match the return matrix.")
        copula = QuantumCopulaPlan(copula_config)
        fit_res = copula.fit(mat)
        qpa = copula_config.qubits_per_asset
        n_mc = self.num_paths
        u_samples = copula.sample_uniform(n_mc, theta=fit_res.theta, seed=self.seed)
        sim_ret = np.empty_like(u_samples)
        for j in range(n_assets):
            sim_ret[:, j] = np.quantile(mat[:, j], np.clip(u_samples[:, j], 1e-4, 1.0 - 1e-4))
        q_port_losses = -(sim_ret @ w)
        q_var = float(np.quantile(q_port_losses, conf))
        tail_mask = q_port_losses >= q_var
        q_cvar = float(np.mean(q_port_losses[tail_mask])) if np.any(tail_mask) else q_var

        # Matched-discretization Gaussian copula reference to cancel binning & marginal bias
        rng_ref = np.random.default_rng(self.seed + 1009)
        sub_corr = np.corrcoef(mat, rowvar=False)
        sub_corr = np.nan_to_num(sub_corr, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(sub_corr, 1.0)
        eigvals, eigvecs = np.linalg.eigh(0.5 * (sub_corr + sub_corr.T))
        chol = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-12)))
        z_g = rng_ref.standard_normal((n_mc, n_assets)) @ chol.T
        u_g = 0.5 * (1.0 + np.vectorize(math.erf)(z_g / math.sqrt(2.0)))
        n_bins = float(1 << qpa)
        u_g_binned = (
            np.floor(np.clip(u_g, 0.0, 1.0 - 1e-12) * n_bins) + rng_ref.random(u_g.shape)
        ) / n_bins
        g_sim_ret = np.empty_like(u_g_binned)
        for j in range(n_assets):
            g_sim_ret[:, j] = np.quantile(mat[:, j], np.clip(u_g_binned[:, j], 1e-4, 1.0 - 1e-4))
        g_ref_losses = -(g_sim_ret @ w)
        sub_g_var = float(np.quantile(g_ref_losses, conf))
        g_tail_mask = g_ref_losses >= sub_g_var
        sub_g_cvar = float(np.mean(g_ref_losses[g_tail_mask])) if np.any(g_tail_mask) else sub_g_var

        delta_var = q_var - sub_g_var
        delta_cvar = q_cvar - sub_g_cvar
        hybrid_var = max(0.0, gauss_var + delta_var)
        hybrid_cvar = max(hybrid_var, gauss_cvar + delta_cvar)
        return {
            "assets": asset_names,
            "confidence": conf,
            "hybrid_var": hybrid_var,
            "hybrid_cvar": hybrid_cvar,
            "classical_gaussian_var": gauss_var,
            "classical_gaussian_cvar": gauss_cvar,
            "quantum_tail_correction_var": delta_var,
            "quantum_tail_correction_cvar": delta_cvar,
            "copula_mmd2": float(fit_res.mmd2_history[-1])
            if len(fit_res.mmd2_history) > 0
            else 0.0,
        }


__all__ = [
    "HybridControlVariateResult",
    "HybridQuantumClassicalPricer",
    "OUMeanReversionResult",
    "PortfolioAllocation",
    "QuantAlphaSignal",
    "QuantBacktestSummary",
    "QuantPortfolioOptimizer",
    "QuantRiskEstimator",
    "QuantumOUMeanReversionPlanner",
    "RiskSnapshot",
    "YieldCurveFitReport",
    "YieldCurveTermStructureEngine",
]
