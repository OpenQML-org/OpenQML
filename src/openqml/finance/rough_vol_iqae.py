"""Rough Bergomi stochastic volatility and Iterative Quantum Amplitude Estimation (IQAE).

Implements a pure-NumPy + native OpenQML IR/Simulator joint pricing engine combining:
1. Grinko et al. (2021) Iterative Quantum Amplitude Estimation (IQAE) without QFT or
   ancilla phase registers, using real OpenQML state-preparation circuits ``A`` and
   Grover iterate circuits ``Q^k A`` with strict Clopper-Pearson / Chernoff-Hoeffding
   confidence intervals.
2. Bayer, Friz, and Gatheral (2016) Rough Bergomi (rBergomi) rough volatility model
   via exact Cholesky factorization of the joint Volterra fractional Brownian motion
   ``W^H_t`` and Brownian motion ``W_t`` covariance matrix, coupled with IQAE for
   European and Asian option pricing, Put-Call Parity checks, and short-maturity
   implied volatility skew analysis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit, CircuitBuilder
from ..sim.dense import statevector

__all__ = [
    "IQAEResult",
    "IterativeQuantumAmplitudeEstimator",
    "RoughBergomiParams",
    "RoughVolPricingReport",
    "RoughBergomiQuantumPricer",
    "black_scholes_price",
    "black_scholes_implied_vol",
    "clopper_pearson_interval",
    "chernoff_hoeffding_interval",
]

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)
_GL_X = 0.5 * (_GL_NODES + 1.0)
_GL_W = 0.5 * _GL_WEIGHTS

OptionType = Literal["european_call", "european_put", "asian_call", "asian_put"]
_OPTION_ALIASES: dict[str, OptionType] = {
    "european_call": "european_call",
    "call": "european_call",
    "european_put": "european_put",
    "put": "european_put",
    "asian_call": "asian_call",
    "asian_put": "asian_put",
}


def _validate_real_scalar(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
    max_value: float | None = None,
    strict_max: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValidationError(f"{name} must be a finite real number; got {value!r}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValidationError(f"{name} must be finite; got {value!r}.")
    if min_value is not None:
        if strict_min and val <= min_value:
            raise ValidationError(f"{name} must be > {min_value}; got {value!r}.")
        if not strict_min and val < min_value:
            raise ValidationError(f"{name} must be >= {min_value}; got {value!r}.")
    if max_value is not None:
        if strict_max and val >= max_value:
            raise ValidationError(f"{name} must be < {max_value}; got {value!r}.")
        if not strict_max and val > max_value:
            raise ValidationError(f"{name} must be <= {max_value}; got {value!r}.")
    return val


def _validate_int_scalar(
    value: int,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer; got {value!r}.")
    val = int(value)
    if min_value is not None and val < min_value:
        raise ValidationError(f"{name} must be >= {min_value}; got {value!r}.")
    if max_value is not None and val > max_value:
        raise ValidationError(f"{name} must be <= {max_value}; got {value!r}.")
    return val


# Pure-Python / NumPy Special Functions & Confidence Intervals (No SciPy)


def _norm_cdf(x: float) -> float:
    """Exact standard normal CDF via math.erfc."""
    return 0.5 * math.erfc(-x * _INV_SQRT2)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta (Lentz's method)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) to machine precision."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, max(0.0, bt * _betacf(a, b, x) / a))
    return min(1.0, max(0.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def _beta_ppf(q: float, a: float, b: float) -> float:
    """Inverse of the regularized incomplete beta function via bisection."""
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


def clopper_pearson_interval(
    successes: int,
    trials: int,
    alpha: float,
) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson confidence interval for a binomial proportion."""
    n = _validate_int_scalar(trials, "trials", min_value=1)
    k = _validate_int_scalar(successes, "successes", min_value=0, max_value=n)
    alpha_val = _validate_real_scalar(
        alpha, "alpha", min_value=0.0, strict_min=True, max_value=1.0, strict_max=True
    )
    half_alpha = 0.5 * alpha_val

    lower = 0.0 if k == 0 else _beta_ppf(half_alpha, float(k), float(n - k + 1))
    upper = 1.0 if k == n else _beta_ppf(1.0 - half_alpha, float(k + 1), float(n - k))
    return (max(0.0, min(1.0, lower)), max(0.0, min(1.0, upper)))


def chernoff_hoeffding_interval(
    successes: int,
    trials: int,
    alpha: float,
) -> tuple[float, float]:
    """Two-sided (1 - alpha) Chernoff-Hoeffding confidence interval for a binomial proportion."""
    n = _validate_int_scalar(trials, "trials", min_value=1)
    k = _validate_int_scalar(successes, "successes", min_value=0, max_value=n)
    alpha_val = _validate_real_scalar(
        alpha, "alpha", min_value=0.0, strict_min=True, max_value=1.0, strict_max=True
    )
    p_hat = k / n
    radius = math.sqrt(math.log(2.0 / alpha_val) / (2.0 * n))
    return (max(0.0, p_hat - radius), min(1.0, p_hat + radius))


# Black-Scholes Analytical Pricing & Implied Volatility


def black_scholes_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    option_type: str = "european_call",
    dividend_yield: float = 0.0,
) -> float:
    """Exact Black-Scholes-Merton European option price."""
    opt = _OPTION_ALIASES.get(option_type)
    if opt not in ("european_call", "european_put"):
        raise ValidationError(
            f"Black-Scholes requires 'european_call' or 'european_put'; got {option_type!r}."
        )
    spot = _validate_real_scalar(spot, "spot", min_value=0.0, strict_min=True)
    strike = _validate_real_scalar(strike, "strike", min_value=0.0, strict_min=True)
    maturity = _validate_real_scalar(maturity, "maturity", min_value=0.0, strict_min=True)
    rate = _validate_real_scalar(rate, "rate")
    sigma = _validate_real_scalar(sigma, "sigma", min_value=0.0, strict_min=False)
    dividend_yield = _validate_real_scalar(dividend_yield, "dividend_yield")
    disc_r = math.exp(-rate * maturity)
    disc_q = math.exp(-dividend_yield * maturity)
    fwd_s = spot * disc_q
    pv_k = strike * disc_r
    if sigma == 0.0:
        intrinsic = fwd_s - pv_k
        return max(intrinsic, 0.0) if opt == "european_call" else max(-intrinsic, 0.0)

    vol_sqrt_t = sigma * math.sqrt(maturity)
    d1 = (
        math.log(spot / strike) + (rate - dividend_yield + 0.5 * sigma * sigma) * maturity
    ) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    # Compute ITM options via put-call parity from the OTM counterpart using the
    # complementary normal tail (_norm_cdf = 0.5 * erfc(-x / sqrt(2))) so deep ITM
    # time values never suffer catastrophic cancellation against intrinsic value.
    if fwd_s >= pv_k:
        otm_put = max(0.0, pv_k * _norm_cdf(-d2) - fwd_s * _norm_cdf(-d1))
        if opt == "european_put":
            return otm_put
        return (fwd_s - pv_k) + otm_put
    otm_call = max(0.0, fwd_s * _norm_cdf(d1) - pv_k * _norm_cdf(d2))
    if opt == "european_call":
        return otm_call
    return (pv_k - fwd_s) + otm_call


def black_scholes_implied_vol(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: str = "european_call",
    dividend_yield: float = 0.0,
    tol: float = 1e-10,
) -> float:
    """Invert Black-Scholes price for implied volatility using bracketed bisection."""
    opt = _OPTION_ALIASES.get(option_type)
    if opt not in ("european_call", "european_put"):
        raise ValidationError(
            f"Implied volatility requires 'european_call' or 'european_put'; got {option_type!r}."
        )
    price = _validate_real_scalar(price, "price")
    spot = _validate_real_scalar(spot, "spot", min_value=0.0, strict_min=True)
    strike = _validate_real_scalar(strike, "strike", min_value=0.0, strict_min=True)
    maturity = _validate_real_scalar(maturity, "maturity", min_value=0.0, strict_min=True)
    rate = _validate_real_scalar(rate, "rate")
    dividend_yield = _validate_real_scalar(dividend_yield, "dividend_yield")
    tol = _validate_real_scalar(tol, "tol", min_value=0.0, strict_min=True)
    disc_r = math.exp(-rate * maturity)
    disc_q = math.exp(-dividend_yield * maturity)
    fwd_s = spot * disc_q
    pv_k = strike * disc_r
    intrinsic = max(fwd_s - pv_k, 0.0) if opt == "european_call" else max(pv_k - fwd_s, 0.0)
    upper_bound = fwd_s if opt == "european_call" else pv_k
    lo_eps = 1e-15 * intrinsic
    hi_eps = 1e-15 * upper_bound
    if price <= intrinsic + lo_eps or price >= upper_bound - hi_eps:
        raise ValidationError(
            f"Option price {price:.6g} is outside strict no-arbitrage bounds "
            f"({intrinsic:.6g}, {upper_bound:.6g})."
        )

    # Map ITM quotes to their OTM time value via put-call parity so bisection
    # operates on the cancellation-free OTM price and scales tolerance by time value.
    if opt == "european_call" and fwd_s > pv_k:
        target_opt = "european_put"
        target_price = price - (fwd_s - pv_k)
    elif opt == "european_put" and pv_k > fwd_s:
        target_opt = "european_call"
        target_price = price - (pv_k - fwd_s)
    else:
        target_opt = opt
        target_price = price

    lo, hi = 0.0, 5.0
    while (
        black_scholes_price(spot, strike, maturity, rate, hi, target_opt, dividend_yield)
        < target_price
        and hi < 50.0
    ):
        hi *= 2.0
    if (
        black_scholes_price(spot, strike, maturity, rate, hi, target_opt, dividend_yield)
        < target_price
    ):
        raise ValidationError("Unable to bracket implied volatility below 50.0.")

    for _ in range(120):
        mid = 0.5 * (lo + hi)
        val = black_scholes_price(spot, strike, maturity, rate, mid, target_opt, dividend_yield)
        if val == target_price or (hi - lo) <= tol:
            return mid
        if val < target_price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# Part 1: Grinko et al. (2021) Iterative Quantum Amplitude Estimation (IQAE)


@dataclass(frozen=True)
class IQAEResult:
    """Result container for Iterative Quantum Amplitude Estimation.

    Note: ``quantum_speedup_ratio`` reports the ratio of the classical Hoeffding
    sample bound to IQAE oracle queries (asymptotic oracle-query complexity, not
    wall-clock runtime).
    """

    amplitude: float
    confidence_interval: tuple[float, float]
    theta_interval: tuple[float, float]
    epsilon_achieved: float
    alpha: float
    oracle_queries: int
    total_shots: int
    num_iterations: int
    powers: tuple[int, ...]
    shots_per_iteration: tuple[int, ...]
    classical_queries_bound: int
    quantum_speedup_ratio: float
    confint_method: str
    converged: bool


def _householder_state_unitary(target_state: np.ndarray) -> np.ndarray:
    """Build an exact real-orthogonal (unitary) matrix U such that U |0> = target_state."""
    psi = np.asarray(target_state, dtype=np.complex128).reshape(-1)
    norm = float(np.linalg.norm(psi))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValidationError("Target state vector must have positive finite norm.")
    psi = psi / norm
    dim = psi.shape[0]
    e0 = np.zeros(dim, dtype=np.complex128)
    e0[0] = 1.0

    # Handle case where psi is already aligned with |0>
    if abs(psi[0] - 1.0) < 1e-14:
        return np.eye(dim, dtype=np.complex128)

    # Align first component to real phase
    phase = 1.0 + 0.0j
    if abs(psi[0]) > 1e-15:
        phase = psi[0] / abs(psi[0])
    psi_aligned = psi / phase
    v = e0 - psi_aligned
    v_norm_sq = float(np.vdot(v, v).real)
    if v_norm_sq < 1e-28:
        return phase * np.eye(dim, dtype=np.complex128)
    u_mat = np.eye(dim, dtype=np.complex128) - (2.0 / v_norm_sq) * np.outer(v, v.conj())
    return phase * u_mat


def _find_next_k(
    k_curr: int,
    theta_l: float,
    theta_u: float,
    up_curr: bool,
    min_ratio: float = 2.0,
) -> tuple[int, bool]:
    """Grinko et al. Algorithm 2 (FindNextK) selecting the largest valid Grover power."""
    width = theta_u - theta_l
    if width <= 0.0:
        return k_curr, up_curr

    k_factor_curr = 4 * k_curr + 2
    k_factor_min = int(math.ceil(min_ratio * k_factor_curr))
    k_factor_max = int(math.floor(math.pi / width))

    # Align k_factor_max downward to the form 4k + 2
    rem = (k_factor_max - 2) % 4
    k_factor = k_factor_max - rem

    eps_tol = 1e-11
    while k_factor >= k_factor_min and k_factor >= 2:
        u_l = (k_factor * theta_l) / math.pi
        u_u = (k_factor * theta_u) / math.pi
        if (u_u - u_l) <= 1.0 - eps_tol:
            m = int(math.floor(u_l + eps_tol))
            if u_l >= m - eps_tol and u_u <= m + 1.0 + eps_tol:
                k_next = (k_factor - 2) // 4
                up_next = (m % 2) == 0
                return k_next, up_next
        k_factor -= 4

    return k_curr, up_curr


def _validate_seed(seed: int | None) -> int | None:
    if seed is None:
        return None
    return _validate_int_scalar(seed, "seed", min_value=0)


class IterativeQuantumAmplitudeEstimator:
    """Iterative Quantum Amplitude Estimation (Grinko et al., 2021) on OpenQML IR/Sim.

    Estimates ``a = sin^2(theta_a) = P(objective_qubit == 1)`` for a state-preparation
    OpenQML circuit ``A`` without QFT or phase-estimation ancilla qubits.
    """

    def __init__(
        self,
        epsilon: float = 0.01,
        alpha: float = 0.05,
        *,
        confint_method: str = "beta",
        shots_per_round: int = 32,
        min_ratio: float = 2.0,
        max_iterations: int = 200,
        seed: int | None = None,
    ) -> None:
        self.epsilon = _validate_real_scalar(
            epsilon, "epsilon", min_value=0.0, strict_min=True, max_value=0.5, strict_max=True
        )
        self.alpha = _validate_real_scalar(
            alpha, "alpha", min_value=0.0, strict_min=True, max_value=1.0, strict_max=True
        )
        if confint_method not in ("beta", "chernoff"):
            raise ValidationError(
                f"confint_method must be 'beta' or 'chernoff'; got {confint_method!r}."
            )
        self.confint_method = confint_method
        self.shots_per_round = _validate_int_scalar(shots_per_round, "shots_per_round", min_value=1)
        self.min_ratio = _validate_real_scalar(
            min_ratio, "min_ratio", min_value=1.0, strict_min=True
        )
        self.max_iterations = _validate_int_scalar(max_iterations, "max_iterations", min_value=1)
        self.seed = _validate_seed(seed)

    @staticmethod
    def build_amplitude_circuit(amplitude: float) -> Circuit:
        """Build a 1-qubit OpenQML state-preparation circuit A = Ry(2 * arcsin(sqrt(a)))."""
        amp = _validate_real_scalar(amplitude, "amplitude", min_value=0.0, max_value=1.0)
        theta = math.asin(math.sqrt(amp))
        builder = CircuitBuilder(1)
        builder.ry(2.0 * theta, 0)
        return builder.build()

    @staticmethod
    def build_distribution_circuit(
        probabilities: np.ndarray,
        payoffs: np.ndarray,
    ) -> Circuit:
        """Build an (n_dist + 1)-qubit OpenQML circuit encoding sum_b sqrt(p_b) |b>
        (sqrt(1-f_b)|0> + sqrt(f_b)|1>).
        """
        raw_p = np.asarray(probabilities)
        raw_v = np.asarray(payoffs)
        if raw_p.dtype == np.bool_ or raw_v.dtype == np.bool_:
            raise ValidationError("probabilities and payoffs must be numeric, not boolean.")
        if np.iscomplexobj(raw_p) or np.iscomplexobj(raw_v):
            raise ValidationError("probabilities and payoffs must be real-valued, not complex.")
        probs = np.asarray(raw_p, dtype=np.float64).reshape(-1)
        vals = np.asarray(raw_v, dtype=np.float64).reshape(-1)
        if probs.size == 0 or probs.shape != vals.shape:
            raise ValidationError(
                "probabilities and payoffs must be non-empty 1D arrays of equal length."
            )
        if np.any(~np.isfinite(probs)) or np.any(probs < -1e-12):
            raise ValidationError("probabilities must be finite and non-negative.")
        total_p = float(np.sum(probs))
        if not math.isfinite(total_p) or total_p <= 0.0:
            raise ValidationError("probabilities must sum to a positive value.")
        probs = np.clip(probs, 0.0, None) / total_p

        if np.any(~np.isfinite(vals)) or np.any(vals < -1e-12) or np.any(vals > 1.0 + 1e-12):
            raise ValidationError("normalized payoffs must lie in [0, 1].")
        vals = np.clip(vals, 0.0, 1.0)

        num_bins = int(probs.size)
        n_dist = max(1, int(math.ceil(math.log2(num_bins))))
        padded_bins = 1 << n_dist
        n_qubits = n_dist + 1

        # OpenQML uses big-endian qubit ordering: objective qubit (n_qubits - 1) is LSB.
        # Index 2*b corresponds to |b>|0>, index 2*b + 1 corresponds to |b>|1>.
        psi = np.zeros(1 << n_qubits, dtype=np.complex128)
        for b in range(num_bins):
            if probs[b] > 0.0:
                sqrt_p = math.sqrt(float(probs[b]))
                psi[2 * b] = sqrt_p * math.sqrt(max(0.0, 1.0 - float(vals[b])))
                psi[2 * b + 1] = sqrt_p * math.sqrt(max(0.0, float(vals[b])))
        if padded_bins > num_bins and float(np.linalg.norm(psi)) == 0.0:
            psi[0] = 1.0

        u_prep = _householder_state_unitary(psi)
        builder = CircuitBuilder(n_qubits)
        builder.unitary(u_prep, *range(n_qubits))
        return builder.build()

    @staticmethod
    def apply_grover_matrix_free(
        psi_a: np.ndarray,
        state: np.ndarray,
        num_qubits: int,
        objective_qubit: int,
        *,
        power: int = 1,
    ) -> np.ndarray:
        """Apply Q^power = ((2|psi_A><psi_A| - I) S_chi)^power in O(power * 2^n) without dense
        matrices.
        """
        n_q = _validate_int_scalar(num_qubits, "num_qubits", min_value=1)
        obj_raw = _validate_int_scalar(objective_qubit, "objective_qubit")
        obj_q = obj_raw if obj_raw >= 0 else n_q + obj_raw
        if not (0 <= obj_q < n_q):
            raise ValidationError(
                f"objective_qubit {objective_qubit} is out of bounds for {n_q} qubits."
            )
        num_qubits = n_q
        bit_shift = num_qubits - 1 - obj_q
        phi = np.ascontiguousarray(state, dtype=np.complex128).copy()
        p_int = int(power)
        if p_int <= 0:
            return phi
        try:
            from ..sim import _cpu_kernels as _ck  # type: ignore[attr-defined]

            if hasattr(_ck, "apply_grover_power"):
                pa = np.ascontiguousarray(psi_a, dtype=np.complex128)
                _ck.apply_grover_power(pa, phi, int(bit_shift), p_int, True)
                return phi
        except Exception:
            pass
        indices = np.arange(1 << num_qubits, dtype=np.int64)
        good_mask = ((indices >> bit_shift) & 1) == 1
        for _ in range(p_int):
            phi[good_mask] = -phi[good_mask]
            overlap = np.vdot(psi_a, phi)
            phi = 2.0 * overlap * psi_a - phi
        return phi

    @staticmethod
    def _grover_operator_matrix(
        psi: np.ndarray,
        num_qubits: int,
        objective_qubit: int,
    ) -> np.ndarray:
        """Exact Grover iterate Q = A (2|0><0| - I) A^dag S_chi = (2|psi><psi| - I) S_chi."""
        dim = 1 << num_qubits
        bit_shift = num_qubits - 1 - objective_qubit
        indices = np.arange(dim, dtype=np.int64)
        good_mask = ((indices >> bit_shift) & 1) == 1
        s_chi_diag = np.where(good_mask, -1.0, 1.0).astype(np.complex128)
        # Q = (2 |psi><psi| - I) * diag(s_chi)
        q_mat = 2.0 * np.outer(psi, psi.conj()) - np.eye(dim, dtype=np.complex128)
        q_mat *= s_chi_diag[np.newaxis, :]
        return q_mat

    def build_grover_circuit(
        self,
        state_prep: Circuit,
        power: int,
        *,
        objective_qubit: int = -1,
    ) -> Circuit:
        """Construct the real OpenQML Circuit for Q^power A."""
        if not isinstance(state_prep, Circuit):
            raise ValidationError(
                f"state_prep must be an OpenQML Circuit; got {type(state_prep).__name__}."
            )
        k = _validate_int_scalar(power, "power", min_value=0)
        obj_raw = _validate_int_scalar(objective_qubit, "objective_qubit")

        n_qubits = state_prep.num_qubits
        obj_q = obj_raw if obj_raw >= 0 else n_qubits + obj_raw
        if not (0 <= obj_q < n_qubits):
            raise ValidationError(
                f"objective_qubit {objective_qubit} out of range for {n_qubits}-qubit circuit."
            )

        if k == 0:
            return state_prep

        psi = np.asarray(statevector(state_prep, fusion=False), dtype=np.complex128)
        q_mat = self._grover_operator_matrix(psi, n_qubits, obj_q)
        q_pow = np.linalg.matrix_power(q_mat, k)

        builder = CircuitBuilder.from_circuit(state_prep)
        builder.unitary(q_pow, *range(n_qubits))
        return builder.build()

    def _good_probability(
        self,
        circuit: Circuit,
        objective_qubit: int,
    ) -> float:
        """Evaluate exact Born-rule P(objective_qubit == 1) on OpenQML dense simulator."""
        sv = np.asarray(statevector(circuit, fusion=False), dtype=np.complex128)
        n_qubits = circuit.num_qubits
        bit_shift = n_qubits - 1 - objective_qubit
        indices = np.arange(1 << n_qubits, dtype=np.int64)
        good_mask = ((indices >> bit_shift) & 1) == 1
        prob = float(np.sum(np.abs(sv[good_mask]) ** 2))
        return min(1.0, max(0.0, prob))

    def _confidence_interval(
        self,
        successes: int,
        trials: int,
        alpha_t: float,
    ) -> tuple[float, float]:
        if self.confint_method == "beta":
            return clopper_pearson_interval(successes, trials, alpha_t)
        return chernoff_hoeffding_interval(successes, trials, alpha_t)

    def estimate(
        self,
        state_prep: Circuit | float,
        *,
        objective_qubit: int = -1,
    ) -> IQAEResult:
        """Run Grinko et al. IQAE until confidence interval half-width <= epsilon."""
        if isinstance(state_prep, (bool, np.bool_)):
            raise ValidationError(
                "state_prep must be an OpenQML Circuit or float in [0, 1], not bool."
            )
        if isinstance(state_prep, (int, float, np.integer, np.floating)):
            circuit_a = self.build_amplitude_circuit(float(state_prep))
            obj_q = 0
        elif isinstance(state_prep, Circuit):
            circuit_a = state_prep
            n_qubits = circuit_a.num_qubits
            obj_raw = _validate_int_scalar(objective_qubit, "objective_qubit")
            obj_q = obj_raw if obj_raw >= 0 else n_qubits + obj_raw
            if not (0 <= obj_q < n_qubits):
                raise ValidationError(
                    f"objective_qubit {objective_qubit} out of range for {n_qubits}-qubit circuit."
                )
        else:
            raise ValidationError(
                f"state_prep must be an OpenQML Circuit or float in [0, 1]; got "
                f"{type(state_prep).__name__}."
            )

        # Matrix-free Grover evaluation: compute |psi_A> = A|0> ONCE (O(2^n) memory, zero 2^n x 2^n
        # matrices).
        # Note: On classical hardware this simulates the Grinko et al. IQAE protocol and tracks
        # oracle queries.
        n_qubits = circuit_a.num_qubits
        psi_a = np.asarray(statevector(circuit_a, fusion=False), dtype=np.complex128)
        bit_shift = n_qubits - 1 - obj_q
        indices = np.arange(1 << n_qubits, dtype=np.int64)
        good_mask = ((indices >> bit_shift) & 1) == 1
        p0 = min(1.0, max(0.0, float(np.sum(np.abs(psi_a[good_mask]) ** 2))))
        theta_true = math.asin(math.sqrt(p0))

        rng = np.random.default_rng(self.seed)

        theta_l = 0.0
        theta_u = 0.5 * math.pi
        k_curr = 0
        up_curr = True
        acc_ones = 0
        acc_shots = 0

        oracle_queries = 0
        total_shots = 0
        powers: list[int] = []
        shots_hist: list[int] = []
        converged = False

        # Cache P(1 | Q^k A) per unique k_curr so repeated shots at the same k reuse the circuit
        prob_cache: dict[int, float] = {}

        for iteration in range(1, self.max_iterations + 1):
            if k_curr not in prob_cache:
                if k_curr == 0:
                    prob_cache[k_curr] = p0
                else:
                    # Exact matrix-free Born probability P(1 | Q^k A |0>) = sin^2((2k+1) * theta_a),
                    # identically equal to O(2^n) Householder reflections without O(4^n) dense
                    # matrices.
                    prob_cache[k_curr] = min(
                        1.0, max(0.0, math.sin((2 * k_curr + 1) * theta_true) ** 2)
                    )

            p_true_k = prob_cache[k_curr]
            ones = int(rng.binomial(self.shots_per_round, p_true_k))
            acc_ones += ones
            acc_shots += self.shots_per_round
            total_shots += self.shots_per_round
            oracle_queries += self.shots_per_round * (2 * k_curr + 1)
            powers.append(k_curr)
            shots_hist.append(self.shots_per_round)

            # Anytime-valid union bound: sum_{t=1}^inf (6 * alpha / (pi^2 * t^2)) == alpha
            alpha_t = min(0.99, (6.0 * self.alpha) / (math.pi * math.pi * iteration * iteration))
            p_min, p_max = self._confidence_interval(acc_ones, acc_shots, alpha_t)

            k_factor = 4 * k_curr + 2
            m = int(math.floor((k_factor * theta_l + 1e-11) / math.pi))
            gamma_min = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * p_min)))
            gamma_max = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * p_max)))

            if up_curr:
                x_l = m * math.pi + gamma_min
                x_u = m * math.pi + gamma_max
            else:
                x_l = (m + 1) * math.pi - gamma_max
                x_u = (m + 1) * math.pi - gamma_min

            theta_l_new = max(0.0, x_l / k_factor)
            theta_u_new = min(0.5 * math.pi, x_u / k_factor)

            if theta_l_new <= theta_u and theta_u_new >= theta_l:
                theta_l = max(theta_l, theta_l_new)
                theta_u = min(theta_u, theta_u_new)

            a_min = math.sin(theta_l) ** 2
            a_max = math.sin(theta_u) ** 2
            if 0.5 * (a_max - a_min) <= self.epsilon:
                converged = True
                break

            k_next, up_next = _find_next_k(
                k_curr, theta_l, theta_u, up_curr, min_ratio=self.min_ratio
            )
            if k_next != k_curr:
                k_curr = k_next
                up_curr = up_next
                acc_ones = 0
                acc_shots = 0

        a_min = math.sin(theta_l) ** 2
        a_max = math.sin(theta_u) ** 2
        a_est = 0.5 * (a_min + a_max)
        eps_achieved = 0.5 * (a_max - a_min)

        classical_bound = int(
            math.ceil(math.log(2.0 / self.alpha) / (2.0 * self.epsilon * self.epsilon))
        )
        speedup = classical_bound / max(oracle_queries, 1)

        return IQAEResult(
            amplitude=a_est,
            confidence_interval=(a_min, a_max),
            theta_interval=(theta_l, theta_u),
            epsilon_achieved=eps_achieved,
            alpha=self.alpha,
            oracle_queries=oracle_queries,
            total_shots=total_shots,
            num_iterations=len(powers),
            powers=tuple(powers),
            shots_per_iteration=tuple(shots_hist),
            classical_queries_bound=classical_bound,
            quantum_speedup_ratio=speedup,
            confint_method=self.confint_method,
            converged=converged,
        )


# Part 2: Rough Bergomi (rBergomi) Stochastic Volatility + IQAE Pricing Engine


@dataclass(frozen=True)
class RoughBergomiParams:
    """Parameters of the Rough Bergomi (Bayer-Friz-Gatheral 2016) model."""

    spot: float = 100.0
    xi0: float = 0.04
    hurst: float = 0.1
    eta: float = 1.9
    rho: float = -0.7
    rate: float = 0.0
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        for name in ("spot", "xi0", "hurst", "eta", "rho", "rate", "dividend_yield"):
            val = getattr(self, name)
            _validate_real_scalar(val, name)
        if float(self.spot) <= 0.0:
            raise ValidationError(f"spot must be > 0; got {self.spot!r}.")
        if float(self.xi0) <= 0.0:
            raise ValidationError(f"xi0 (initial forward variance) must be > 0; got {self.xi0!r}.")
        if not (0.0 < float(self.hurst) < 0.5):
            raise ValidationError(f"hurst exponent H must lie in (0, 0.5); got {self.hurst!r}.")
        if float(self.eta) < 0.0:
            raise ValidationError(f"eta (vol-of-vol) must be >= 0; got {self.eta!r}.")
        if not (-1.0 <= float(self.rho) <= 1.0):
            raise ValidationError(
                f"rho (leverage correlation) must lie in [-1, 1]; got {self.rho!r}."
            )


@dataclass(frozen=True)
class RoughVolPricingReport:
    """Pricing report combining Rough Bergomi path simulation with IQAE estimation."""

    option_type: OptionType
    strike: float
    maturity: float
    price: float
    price_confidence_interval: tuple[float, float]
    classical_mc_price: float
    classical_mc_std_error: float
    payoff_scale: float
    iqae_result: IQAEResult
    implied_vol: float | None
    num_paths: int
    num_steps: int
    num_bins: int

    @property
    def confidence_interval(self) -> tuple[float, float]:
        """Price confidence interval (lower, upper)."""
        return self.price_confidence_interval

    @property
    def std_error(self) -> float:
        """Monte Carlo standard error of the option price."""
        return self.classical_mc_std_error

    def summary(self) -> str:
        """Return a clean quantitative summary of the option pricing result."""
        lo, hi = self.price_confidence_interval
        iv_str = f", implied_vol={self.implied_vol:.4f}" if self.implied_vol is not None else ""
        return (
            f"RoughVolPricingReport(option_type={self.option_type}, strike={self.strike:.4f}, "
            f"maturity={self.maturity:.4f}, price={self.price:.6f}, "
            f"ci=[{lo:.6f}, {hi:.6f}], std_error={self.classical_mc_std_error:.6f}{iv_str})"
        )


class RoughBergomiQuantumPricer:
    """Joint Rough Bergomi (Cholesky Volterra fBM) and IQAE quantum derivative pricer."""

    def __init__(
        self,
        params: RoughBergomiParams | None = None,
        *,
        spot: float | None = None,
        vol: float | None = None,
        xi0: float | None = None,
        hurst: float | None = None,
        eta: float | None = None,
        rho: float | None = None,
        rate: float | None = None,
        dividend_yield: float | None = None,
        confidence_level: float | None = None,
        num_paths: int = 8192,
        num_steps: int = 32,
        num_bins: int = 16,
        iqae_epsilon: float = 0.005,
        iqae_alpha: float = 0.05,
        iqae_shots_per_round: int = 32,
        iqae_confint_method: str = "beta",
        antithetic: bool = True,
        seed: int | None = None,
    ) -> None:
        if params is None:
            if vol is not None and xi0 is not None:
                raise ValidationError("Provide either 'vol' or 'xi0', not both.")
            if vol is not None:
                vol_val = _validate_real_scalar(vol, "vol", min_value=0.0, strict_min=True)
                eff_xi0 = vol_val * vol_val
            else:
                eff_xi0 = 0.04 if xi0 is None else xi0
            params = RoughBergomiParams(
                spot=100.0 if spot is None else spot,
                xi0=eff_xi0,
                hurst=0.1 if hurst is None else hurst,
                eta=1.9 if eta is None else eta,
                rho=-0.7 if rho is None else rho,
                rate=0.0 if rate is None else rate,
                dividend_yield=0.0 if dividend_yield is None else dividend_yield,
            )
        elif not isinstance(params, RoughBergomiParams):
            raise ValidationError(
                f"params must be RoughBergomiParams; got {type(params).__name__}."
            )
        if not isinstance(antithetic, (bool, np.bool_)):
            raise ValidationError(f"antithetic must be a boolean; got {type(antithetic).__name__}.")
        if confidence_level is not None:
            cl = _validate_real_scalar(
                confidence_level,
                "confidence_level",
                min_value=0.0,
                strict_min=True,
                max_value=1.0,
                strict_max=True,
            )
            eff_alpha = 1.0 - cl
        else:
            eff_alpha = iqae_alpha
        n_paths = _validate_int_scalar(num_paths, "num_paths", min_value=2)
        n_steps = _validate_int_scalar(num_steps, "num_steps", min_value=1)
        n_bins = _validate_int_scalar(num_bins, "num_bins", min_value=2)
        if (n_bins & (n_bins - 1)) != 0:
            raise ValidationError(f"num_bins must be a power of 2 >= 2; got {num_bins!r}.")
        clean_seed = _validate_seed(seed)

        self.params = params
        self.num_paths = n_paths
        self.num_steps = n_steps
        self.num_bins = n_bins
        # Validate IQAE settings eagerly (preserving original types to catch bools)
        est = IterativeQuantumAmplitudeEstimator(
            epsilon=iqae_epsilon,
            alpha=eff_alpha,
            confint_method=iqae_confint_method,
            shots_per_round=iqae_shots_per_round,
            seed=clean_seed,
        )
        self.iqae_epsilon = est.epsilon
        self.iqae_alpha = est.alpha
        self.iqae_shots_per_round = est.shots_per_round
        self.iqae_confint_method = est.confint_method
        self.antithetic = bool(antithetic)
        self.seed = clean_seed

    def volterra_covariance_matrix(
        self,
        maturity: float,
        num_steps: int | None = None,
    ) -> np.ndarray:
        """Exact 2M x 2M joint covariance matrix of (W^H_{t_1..t_M}, dZ_1..dZ_M)."""
        maturity = _validate_real_scalar(maturity, "maturity", min_value=0.0, strict_min=True)
        m_steps = (
            self.num_steps
            if num_steps is None
            else _validate_int_scalar(num_steps, "num_steps", min_value=1)
        )

        hurst = float(self.params.hurst)
        times = np.linspace(0.0, float(maturity), m_steps + 1, dtype=np.float64)
        dt = float(maturity) / m_steps
        cov = np.zeros((2 * m_steps, 2 * m_steps), dtype=np.float64)

        t_pos = times[1:]  # shape (M,)
        p = hurst + 0.5

        # Block (1, 1): Cov(W^H_{t_i}, W^H_{t_j}) vectorized over upper triangle
        diag_fbm = (t_pos ** (2.0 * hurst)) / (2.0 * hurst)
        cov[np.arange(m_steps), np.arange(m_steps)] = diag_fbm
        if m_steps > 1:
            iu, ju = np.triu_indices(m_steps, k=1)
            s_vec = t_pos[iu]
            t_vec = t_pos[ju]
            r_vec = s_vec / t_vec
            inv_p2 = 2.0 / p
            x_pow = _GL_X**inv_p2  # (64,)
            inner = (1.0 - r_vec)[:, None] + r_vec[:, None] * x_pow[None, :]
            integrand = 2.0 * _GL_X[None, :] * (inner ** (hurst - 0.5))
            vals = integrand @ _GL_W
            c_upper = (s_vec**p) * (t_vec ** (hurst - 0.5)) * vals / p
            cov[iu, ju] = c_upper
            cov[ju, iu] = c_upper

        # Block (1, 2): Cov(W^H_{t_i}, dZ_j) for j <= i vectorized
        il, jl = np.tril_indices(m_steps)
        dt_lo = t_pos[il] - times[jl]
        dt_hi = np.maximum(t_pos[il] - times[jl + 1], 0.0)
        c_cross = (dt_lo**p - dt_hi**p) / p
        cov[il, m_steps + jl] = c_cross
        cov[m_steps + jl, il] = c_cross

        # Block (2, 2): Cov(dZ_i, dZ_j) = dt * delta_{ij}
        idx2 = np.arange(m_steps, 2 * m_steps)
        cov[idx2, idx2] = dt

        return cov

    def simulate_paths(
        self,
        maturity: float,
        *,
        num_paths: int | None = None,
        num_steps: int | None = None,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simulate correlated (times, spot_paths, variance_paths) via exact Cholesky
        decomposition.
        """
        maturity = _validate_real_scalar(maturity, "maturity", min_value=0.0, strict_min=True)
        n_paths = (
            self.num_paths
            if num_paths is None
            else _validate_int_scalar(num_paths, "num_paths", min_value=2)
        )
        m_steps = (
            self.num_steps
            if num_steps is None
            else _validate_int_scalar(num_steps, "num_steps", min_value=1)
        )

        use_seed = self.seed if seed is None else _validate_seed(seed)
        rng = np.random.default_rng(use_seed)
        times = np.linspace(0.0, float(maturity), m_steps + 1, dtype=np.float64)
        dt = float(maturity) / m_steps
        sqrt_dt = math.sqrt(dt)

        cache_key = (round(float(self.params.hurst), 12), round(float(maturity), 12), int(m_steps))
        chol_cache = getattr(self, "_volterra_chol_cache", None)
        if chol_cache is None:
            chol_cache = {}
            self._volterra_chol_cache = chol_cache
        chol = chol_cache.get(cache_key)
        if chol is None:
            cov = self.volterra_covariance_matrix(float(maturity), m_steps)
            scale_tr = max(1e-15, float(np.trace(cov)) / cov.shape[0])
            for eps_j in (0.0, 1e-13, 1e-11, 1e-9, 1e-7):
                try:
                    mat = cov if eps_j == 0.0 else cov + (eps_j * scale_tr) * np.eye(cov.shape[0])
                    chol = np.linalg.cholesky(mat)
                    break
                except np.linalg.LinAlgError:
                    continue
            if chol is None:
                evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
                chol = evecs * np.sqrt(np.maximum(evals, 0.0))[np.newaxis, :]
            chol_cache[cache_key] = chol

        if self.antithetic:
            half = (n_paths + 1) // 2
            z_base = rng.standard_normal((half, 2 * m_steps))
            z_perp_base = rng.standard_normal((half, m_steps))
            z_full = np.vstack([z_base, -z_base])[:n_paths]
            z_perp = np.vstack([z_perp_base, -z_perp_base])[:n_paths]
        else:
            z_full = rng.standard_normal((n_paths, 2 * m_steps))
            z_perp = rng.standard_normal((n_paths, m_steps))

        gauss = z_full @ chol.T
        w_h = gauss[:, :m_steps]  # W^H_{t_1..t_M}
        d_z = gauss[:, m_steps:]  # dZ_1..dZ_M

        rho = float(self.params.rho)
        rho_perp = math.sqrt(max(0.0, 1.0 - rho * rho))
        d_w = rho * d_z + rho_perp * sqrt_dt * z_perp

        # Instantaneous variance: v_t = xi0 * exp(eta * sqrt(2H) * W^H_t - 0.5 * eta^2 * t^{2H})
        hurst = float(self.params.hurst)
        eta = float(self.params.eta)
        xi0 = float(self.params.xi0)

        variance_paths = np.empty((n_paths, m_steps + 1), dtype=np.float64)
        variance_paths[:, 0] = xi0
        if eta == 0.0:
            variance_paths[:, 1:] = xi0
        else:
            t_pow = times[1:] ** (2.0 * hurst)
            exponent = eta * math.sqrt(2.0 * hurst) * w_h - 0.5 * (eta * eta) * t_pow[np.newaxis, :]
            variance_paths[:, 1:] = xi0 * np.exp(np.clip(exponent, -50.0, 50.0))

        # Martingale-preserving left-point log-Euler asset dynamics
        v_left = variance_paths[:, :-1]
        drift = (float(self.params.rate) - float(self.params.dividend_yield) - 0.5 * v_left) * dt
        diffusion = np.sqrt(v_left) * d_w
        log_increments = drift + diffusion

        log_spot = np.empty((n_paths, m_steps + 1), dtype=np.float64)
        log_spot[:, 0] = math.log(float(self.params.spot))
        log_spot[:, 1:] = log_spot[:, 0:1] + np.cumsum(log_increments, axis=1)
        spot_paths = np.exp(np.clip(log_spot, -300.0, 300.0))

        return times, spot_paths, variance_paths

    @staticmethod
    def _compute_discounted_payoffs(
        spot_paths: np.ndarray,
        strike: float,
        maturity: float,
        rate: float,
        option_type: OptionType,
    ) -> np.ndarray:
        disc = math.exp(-rate * maturity)
        if option_type == "european_call":
            raw = np.maximum(spot_paths[:, -1] - strike, 0.0)
        elif option_type == "european_put":
            raw = np.maximum(strike - spot_paths[:, -1], 0.0)
        elif option_type == "asian_call":
            avg_spot = np.mean(spot_paths[:, 1:], axis=1)
            raw = np.maximum(avg_spot - strike, 0.0)
        elif option_type == "asian_put":
            avg_spot = np.mean(spot_paths[:, 1:], axis=1)
            raw = np.maximum(strike - avg_spot, 0.0)
        else:
            raise ValidationError(f"Unsupported option_type: {option_type!r}.")
        return disc * raw

    @staticmethod
    def _bin_normalized_payoffs(
        normalized_payoffs: np.ndarray,
        num_bins: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Zero-bias discretization into num_bins bins satisfying sum_b p_b * mu_b == mean(y)."""
        n = normalized_payoffs.size
        edges = np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float64)
        bin_idx = np.clip(
            np.searchsorted(edges, normalized_payoffs, side="right") - 1, 0, num_bins - 1
        )
        counts = np.bincount(bin_idx, minlength=num_bins).astype(np.float64)
        sums = np.bincount(bin_idx, weights=normalized_payoffs, minlength=num_bins)
        probs = counts / float(n)
        means = np.divide(
            sums, counts, out=np.zeros(num_bins, dtype=np.float64), where=counts > 0.0
        )
        return probs, np.clip(means, 0.0, 1.0)

    def price(
        self,
        strike: float,
        maturity: float,
        option_type: str = "call",
        *,
        spot_paths: np.ndarray | None = None,
        seed: int | None = None,
    ) -> RoughVolPricingReport:
        """Price a European or Asian option using standard market inputs."""
        return self.price_option(
            strike=strike,
            maturity=maturity,
            option_type=option_type,
            spot_paths=spot_paths,
            seed=seed,
        )

    def price_option(
        self,
        strike: float,
        maturity: float,
        option_type: str = "european_call",
        *,
        spot_paths: np.ndarray | None = None,
        seed: int | None = None,
    ) -> RoughVolPricingReport:
        """Price a European or Asian call/put option under Rough Bergomi using IQAE."""
        opt = _OPTION_ALIASES.get(option_type)
        if opt is None:
            raise ValidationError(
                f"option_type must be one of {tuple(_OPTION_ALIASES)}; got {option_type!r}."
            )
        strike = _validate_real_scalar(strike, "strike", min_value=0.0, strict_min=True)
        maturity = _validate_real_scalar(maturity, "maturity", min_value=0.0, strict_min=True)

        use_seed = self.seed if seed is None else _validate_seed(seed)
        if spot_paths is None:
            _, paths, _ = self.simulate_paths(maturity, seed=use_seed)
        else:
            raw_paths = np.asarray(spot_paths)
            if raw_paths.dtype == np.bool_:
                raise ValidationError("spot_paths must be numeric, not boolean.")
            if np.iscomplexobj(raw_paths):
                raise ValidationError("spot_paths must be real-valued, not complex.")
            paths = np.asarray(raw_paths, dtype=np.float64)
            if paths.ndim != 2 or paths.shape[0] < 2 or paths.shape[1] < 2:
                raise ValidationError(
                    "spot_paths must be a 2D array with shape (num_paths, num_steps + 1)."
                )
            if not np.all(np.isfinite(paths)) or np.any(paths < 0.0):
                raise ValidationError("spot_paths must contain only finite non-negative values.")

        payoffs = self._compute_discounted_payoffs(
            paths, float(strike), float(maturity), float(self.params.rate), opt
        )
        mc_price = float(np.mean(payoffs))
        payoff_scale = float(np.max(payoffs))
        if payoff_scale > 1e100:
            mc_se = float(
                np.std(payoffs / payoff_scale, ddof=1) * payoff_scale / math.sqrt(payoffs.size)
            )
        else:
            mc_se = float(np.std(payoffs, ddof=1) / math.sqrt(payoffs.size))

        # Adapt IQAE amplitude tolerance when extreme fat-tail payoffs compress mean/max amplitude
        eff_epsilon = self.iqae_epsilon
        if payoff_scale > 0.0 and mc_price > 0.0:
            rel_amp = mc_price / payoff_scale
            if rel_amp < 2.0 * self.iqae_epsilon:
                eff_epsilon = min(self.iqae_epsilon, max(1e-4, 0.1 * rel_amp))

        iqae_seed = None if use_seed is None else int(use_seed) + 10_007
        estimator = IterativeQuantumAmplitudeEstimator(
            epsilon=eff_epsilon,
            alpha=self.iqae_alpha,
            confint_method=self.iqae_confint_method,
            shots_per_round=self.iqae_shots_per_round,
            seed=iqae_seed,
        )

        if payoff_scale <= 0.0:
            iqae_res = estimator.estimate(0.0)
            price = 0.0
            price_ci = (0.0, 0.0)
        else:
            norm_payoffs = np.clip(payoffs / payoff_scale, 0.0, 1.0)
            probs, bin_means = self._bin_normalized_payoffs(norm_payoffs, self.num_bins)
            state_prep = estimator.build_distribution_circuit(probs, bin_means)
            iqae_res = estimator.estimate(state_prep, objective_qubit=-1)
            price = payoff_scale * iqae_res.amplitude
            price_ci = (
                payoff_scale * iqae_res.confidence_interval[0],
                payoff_scale * iqae_res.confidence_interval[1],
            )

        implied_vol: float | None = None
        if opt in ("european_call", "european_put"):
            try:
                implied_vol = black_scholes_implied_vol(
                    price,
                    float(self.params.spot),
                    float(strike),
                    float(maturity),
                    float(self.params.rate),
                    option_type=opt,
                    dividend_yield=float(self.params.dividend_yield),
                )
            except ValidationError:
                implied_vol = None

        return RoughVolPricingReport(
            option_type=opt,
            strike=float(strike),
            maturity=float(maturity),
            price=price,
            price_confidence_interval=price_ci,
            classical_mc_price=mc_price,
            classical_mc_std_error=mc_se,
            payoff_scale=payoff_scale,
            iqae_result=iqae_res,
            implied_vol=implied_vol,
            num_paths=int(paths.shape[0]),
            num_steps=int(paths.shape[1] - 1),
            num_bins=self.num_bins,
        )

    def verify_put_call_parity(
        self,
        strike: float,
        maturity: float,
        *,
        seed: int | None = None,
    ) -> dict[str, float]:
        """Verify European Put-Call Parity C - P = S_0 e^{-qT} - K e^{-rT} on common paths."""
        strike = _validate_real_scalar(strike, "strike", min_value=0.0, strict_min=True)
        maturity = _validate_real_scalar(maturity, "maturity", min_value=0.0, strict_min=True)
        use_seed = self.seed if seed is None else _validate_seed(seed)
        _, paths, _ = self.simulate_paths(maturity, seed=use_seed)
        call_report = self.price_option(
            strike, maturity, "european_call", spot_paths=paths, seed=use_seed
        )
        put_report = self.price_option(
            strike,
            maturity,
            "european_put",
            spot_paths=paths,
            seed=None if use_seed is None else int(use_seed) + 1,
        )
        observed_diff = call_report.price - put_report.price
        theoretical_diff = float(self.params.spot) * math.exp(
            -float(self.params.dividend_yield) * float(maturity)
        ) - float(strike) * math.exp(-float(self.params.rate) * float(maturity))
        parity_error = abs(observed_diff - theoretical_diff)
        iqae_half_sum = 0.5 * (
            call_report.price_confidence_interval[1] - call_report.price_confidence_interval[0]
        ) + 0.5 * (
            put_report.price_confidence_interval[1] - put_report.price_confidence_interval[0]
        )
        mc_tol = 4.0 * math.hypot(
            call_report.classical_mc_std_error, put_report.classical_mc_std_error
        )
        return {
            "call_price": call_report.price,
            "put_price": put_report.price,
            "observed_diff": observed_diff,
            "theoretical_diff": theoretical_diff,
            "parity_error": parity_error,
            "tolerance": iqae_half_sum + mc_tol,
        }

    def atm_implied_vol_skew(
        self,
        maturity: float,
        *,
        dk: float = 0.02,
        seed: int | None = None,
    ) -> float:
        """Compute ATM implied volatility skew |d sigma_imp / dk|_{k=0} in log-moneyness k =
        ln(K/F).
        """
        maturity = _validate_real_scalar(maturity, "maturity", min_value=0.0, strict_min=True)
        dk = _validate_real_scalar(
            dk, "dk", min_value=0.0, strict_min=True, max_value=0.25, strict_max=True
        )
        use_seed = self.seed if seed is None else _validate_seed(seed)
        _, paths, _ = self.simulate_paths(maturity, seed=use_seed)

        forward = float(self.params.spot) * math.exp(
            (float(self.params.rate) - float(self.params.dividend_yield)) * float(maturity)
        )
        k_lo = forward * math.exp(-float(dk))
        k_hi = forward * math.exp(float(dk))

        # Use OTM put at k_lo and OTM call at k_hi for sharpest implied-vol sensitivity
        put_lo = self.price_option(k_lo, maturity, "european_put", spot_paths=paths, seed=use_seed)
        call_hi = self.price_option(
            k_hi,
            maturity,
            "european_call",
            spot_paths=paths,
            seed=None if use_seed is None else int(use_seed) + 2,
        )
        if put_lo.implied_vol is None or call_hi.implied_vol is None:
            raise ValidationError(
                "Could not extract implied volatility at ATM skew strikes; check "
                "parameters or increase paths."
            )
        return abs(call_hi.implied_vol - put_lo.implied_vol) / (2.0 * float(dk))
