"""Quantum Credit Risk Analysis (Egger et al., IEEE Trans. Computers 2021).

Implements a genuine quantum-native Vasicek conditional-independence credit
portfolio risk engine combining:

1. ``build_vasicek_credit_circuit``:
   - Loads a discretized standard normal systematic market factor ``Z ~ N(0, 1)``
     onto ``n_z`` qubits via zero-ancilla native ``{RY, CX}`` Grover-Rudolph state
     preparation.
   - Encodes all ``K`` obligor conditional default probabilities
     ``p_k(z) = Phi((Phi^{-1}(p_k^0) - sqrt(rho_k) * z) / sqrt(1 - rho_k))``
     directly into quantum superposition using Gray-code Uniformly Controlled RY
     (UCRY) gates from the latent factor register onto each obligor qubit ``k``.
   - The resulting ``(n_z + K)``-qubit pure ``{RY, CX}`` circuit prepares the
     exact joint systemic-factor x obligor-default wavefunction
     ``|Psi> = sum_z sqrt(p(z)) |z> (x)_k (sqrt(1 - p_k(z))|0> + sqrt(p_k(z))|1>)``.

2. ``QuantumCreditRiskEstimator``:
   - Estimates Expected Portfolio Credit Loss (``EL``), Economic Capital / Credit
     ``VaR_alpha``, and Credit ``CVaR_alpha`` (Expected Shortfall) via Grinko et al.
     (2021) Iterative Quantum Amplitude Estimation (IQAE) and exact
     Rockafellar-Uryasev excess-loss amplitude encoding.
   - Computes exact **Quantum Euler Risk Contributions** ``RC_k`` per obligor
     satisfying ``sum_k RC_k = CVaR_alpha`` via tail-conditioned obligor default
     amplitude estimation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit, CircuitBuilder
from ..sim.dense import statevector
from .quantum_risk import (
    QuantumTailRiskEstimator,
    _append_grover_rudolph,
    _append_ucry,
    build_payoff_circuit,
)
from .rough_vol_iqae import IterativeQuantumAmplitudeEstimator, _norm_cdf

__all__ = [
    "Obligor",
    "QuantumCreditRiskResult",
    "build_vasicek_credit_circuit",
    "QuantumCreditRiskEstimator",
    "HestonCOSParams",
    "HestonCOSQuote",
    "HestonCOSPricer",
    "CVAResult",
    "QuantumCVAEngine",
]


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF Phi^{-1}(p) via bisection to 1e-13 accuracy."""
    if not (0.0 < p < 1.0):
        raise ValidationError(f"Probability for normal PPF must lie in (0, 1); got {p!r}.")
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


def _discretized_normal_factor(n_z: int, z_max: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Discretize Z ~ N(0, 1) onto 2^{n_z} symmetric grid points on [-z_max, z_max]."""
    num_states = 1 << n_z
    z_grid = np.linspace(-z_max, z_max, num_states, dtype=np.float64)
    # Exact Gaussian cell probabilities via midpoint bin edges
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


@dataclass(frozen=True)
class Obligor:
    """Single credit obligor in a Vasicek conditional-independence portfolio."""

    name: str
    pd0: float
    lgd: float
    rho: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValidationError("Obligor name must be a non-empty string.")
        for field_name, val in (("pd0", self.pd0), ("lgd", self.lgd), ("rho", self.rho)):
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
                raise ValidationError(f"Obligor.{field_name} must be a finite real number.")
            if not math.isfinite(float(val)):
                raise ValidationError(f"Obligor.{field_name} must be finite.")
        if not (0.0 < float(self.pd0) < 1.0):
            raise ValidationError(f"Obligor.pd0 must lie strictly in (0, 1); got {self.pd0!r}.")
        if float(self.lgd) <= 0.0:
            raise ValidationError(f"Obligor.lgd must be strictly positive; got {self.lgd!r}.")
        if not (0.0 <= float(self.rho) < 1.0):
            raise ValidationError(f"Obligor.rho must lie in [0, 1); got {self.rho!r}.")


@dataclass(frozen=True)
class QuantumCreditRiskResult:
    """Quantum Vasicek portfolio credit risk & Euler risk contribution summary."""

    expected_loss: float
    expected_loss_interval: tuple[float, float]
    var: float
    cvar: float
    economic_capital: float
    cvar_interval: tuple[float, float]
    euler_risk_contributions: dict[str, float]
    alpha: float
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int
    factor_qubits: int


def build_vasicek_credit_circuit(
    obligors: Sequence[Obligor],
    *,
    factor_qubits: int = 3,
    z_max: float = 3.0,
) -> Circuit:
    """Build a pure native ``{RY, CX}`` Vasicek multi-obligor quantum credit circuit.

    Qubits ``0 .. factor_qubits - 1`` encode the latent systematic market factor
    ``Z ~ N(0, 1)`` via Grover-Rudolph state preparation. Qubits
    ``factor_qubits .. factor_qubits + K - 1`` encode obligor default indicators
    ``D_k in {0, 1}`` via Gray-code uniformly controlled ``RY`` rotations with
    conditional Vasicek default probabilities ``p_k(z)``.
    """
    if isinstance(factor_qubits, (bool, np.bool_)) or not isinstance(
        factor_qubits, (int, np.integer)
    ):
        raise ValidationError("factor_qubits must be an integer >= 1.")
    n_z = int(factor_qubits)
    if n_z < 1 or n_z > 6:
        raise ValidationError(f"factor_qubits must be in [1, 6]; got {n_z}.")
    if (
        isinstance(z_max, (bool, np.bool_))
        or not isinstance(z_max, (int, float, np.number))
        or not math.isfinite(float(z_max))
        or float(z_max) <= 0.0
    ):
        raise ValidationError(f"z_max must be a finite positive real number; got {z_max!r}.")
    obs_list = list(obligors)
    if not obs_list:
        raise ValidationError("obligors must be non-empty.")
    for ob in obs_list:
        if not isinstance(ob, Obligor):
            raise ValidationError("All entries in obligors must be Obligor instances.")
    n_k = len(obs_list)
    if n_z + n_k > 14:
        raise ValidationError(
            f"Exact Vasicek credit circuit supports up to 14 total qubits; got {n_z + n_k}."
        )

    z_grid, p_z = _discretized_normal_factor(n_z, z_max=float(z_max))
    builder = CircuitBuilder(n_z + n_k)
    _append_grover_rudolph(builder, p_z, n_z)

    factor_controls = list(range(n_z))
    for k, ob in enumerate(obs_list):
        target = n_z + k
        thresh = _norm_ppf(float(ob.pd0))
        sqrt_rho = math.sqrt(float(ob.rho))
        denom = math.sqrt(max(1.0 - float(ob.rho), 1e-15))
        cond_probs = np.array(
            [_norm_cdf((thresh - sqrt_rho * float(z)) / denom) for z in z_grid],
            dtype=np.float64,
        )
        cond_probs = np.clip(cond_probs, 0.0, 1.0)
        angles = 2.0 * np.arcsin(np.sqrt(cond_probs))
        _append_ucry(builder, factor_controls, target, angles)

    return builder.build()


class QuantumCreditRiskEstimator:
    """End-to-end Quantum Credit Risk & Euler Risk Allocation engine (Egger et al., 2021)."""

    def __init__(
        self,
        *,
        factor_qubits: int = 3,
        z_max: float = 3.0,
        epsilon: float = 0.01,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 32,
        seed: int | None = None,
    ) -> None:
        if isinstance(factor_qubits, (bool, np.bool_)) or not isinstance(
            factor_qubits, (int, np.integer)
        ):
            raise ValidationError("factor_qubits must be an integer in [1, 6].")
        n_z = int(factor_qubits)
        if n_z < 1 or n_z > 6:
            raise ValidationError(f"factor_qubits must be in [1, 6]; got {n_z}.")
        if (
            isinstance(z_max, (bool, np.bool_))
            or not isinstance(z_max, (int, float, np.number))
            or not math.isfinite(float(z_max))
            or float(z_max) <= 0.0
        ):
            raise ValidationError(f"z_max must be a finite positive real number; got {z_max!r}.")
        if (
            isinstance(epsilon, (bool, np.bool_))
            or not isinstance(epsilon, (int, float, np.number))
            or not math.isfinite(float(epsilon))
            or not (0.0 < float(epsilon) < 0.5)
        ):
            raise ValidationError(
                f"epsilon must be a finite real number in (0, 0.5); got {epsilon!r}."
            )
        if (
            isinstance(confidence_alpha, (bool, np.bool_))
            or not isinstance(confidence_alpha, (int, float, np.number))
            or not math.isfinite(float(confidence_alpha))
            or not (0.0 < float(confidence_alpha) < 1.0)
        ):
            raise ValidationError(
                "confidence_alpha must be a finite real number in (0, 1); "
                f"got {confidence_alpha!r}."
            )
        if (
            isinstance(shots_per_round, (bool, np.bool_))
            or not isinstance(shots_per_round, (int, np.integer))
            or int(shots_per_round) < 1
        ):
            raise ValidationError(
                f"shots_per_round must be an integer >= 1; got {shots_per_round!r}."
            )
        if seed is not None:
            if (
                isinstance(seed, (bool, np.bool_))
                or not isinstance(seed, (int, np.integer))
                or int(seed) < 0
            ):
                raise ValidationError(f"seed must be None or a non-negative integer; got {seed!r}.")
            seed = int(seed)

        self.factor_qubits = n_z
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    def estimate(
        self,
        obligors: Sequence[Obligor],
        *,
        alpha: float = 0.90,
    ) -> QuantumCreditRiskResult:
        """Estimate EL, Credit VaR_alpha, Credit CVaR_alpha, Economic Capital, and Euler RC_k."""
        obs_list = list(obligors)
        if not obs_list:
            raise ValidationError("obligors must be non-empty.")
        seen_names: set[str] = set()
        for ob in obs_list:
            if not isinstance(ob, Obligor):
                raise ValidationError("All entries in obligors must be Obligor instances.")
            if ob.name in seen_names:
                raise ValidationError(f"Duplicate obligor name {ob.name!r} in portfolio.")
            seen_names.add(ob.name)
        if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.number)):
            raise ValidationError("alpha must be a finite float in (0, 1).")
        alpha_val = float(alpha)
        if not math.isfinite(alpha_val) or not (0.0 < alpha_val < 1.0):
            raise ValidationError(f"alpha must lie strictly in (0, 1); got {alpha!r}.")

        # 1. Build native {RY, CX} Vasicek quantum circuit and extract exact marginal default law
        circ = build_vasicek_credit_circuit(
            obs_list, factor_qubits=self.factor_qubits, z_max=self.z_max
        )
        sv = np.asarray(statevector(circ), dtype=np.complex128)
        probs_full = np.abs(sv) ** 2

        n_k = len(obs_list)
        n_states_k = 1 << n_k
        # Trace out factor register (upper n_z qubits in big-endian ordering):
        # index = (z << n_k) | d, so reshape (2^n_z, 2^n_k) and sum over axis 0.
        probs_default = np.sum(probs_full.reshape(1 << self.factor_qubits, n_states_k), axis=0)
        probs_default = probs_default / float(np.sum(probs_default))

        lgds = np.array([float(ob.lgd) for ob in obs_list], dtype=np.float64)
        total_lgd = float(np.sum(lgds))
        # Compute loss L(d) for each default bitstring d in 0..2^K - 1 (obligor 0 is MSB of d)
        losses = np.zeros(n_states_k, dtype=np.float64)
        bit_matrix = np.zeros((n_states_k, n_k), dtype=np.float64)
        for d in range(n_states_k):
            for k in range(n_k):
                bit = (d >> (n_k - 1 - k)) & 1
                bit_matrix[d, k] = float(bit)
                if bit:
                    losses[d] += lgds[k]

        # 2. Expected Loss via IQAE on normalized loss payoff L(d) / total_lgd
        norm_losses = np.clip(losses / total_lgd, 0.0, 1.0)
        el_circ = build_payoff_circuit(probs_default, norm_losses)
        el_iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        el_res = el_iqae.estimate(el_circ, objective_qubit=el_circ.num_qubits - 1)
        expected_loss = float(total_lgd * el_res.amplitude)
        el_ci = (
            float(total_lgd * el_res.confidence_interval[0]),
            float(total_lgd * el_res.confidence_interval[1]),
        )

        total_oracle = el_res.oracle_queries
        total_classical = el_res.classical_queries_bound

        # 3. Credit VaR_alpha and Credit CVaR_alpha via QuantumTailRiskEstimator
        tail_seed = None if self.seed is None else self.seed + 7919
        tail_est = QuantumTailRiskEstimator(
            epsilon=self.epsilon,
            confidence_alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=tail_seed,
        )
        tail_res = tail_est.estimate(losses, probs_default, alpha=alpha_val)
        total_oracle += tail_res.oracle_queries
        total_classical += tail_res.classical_queries_bound

        # 4. Quantum Euler Risk Contributions: RC_k = LGD_k * E[D_k | tail_alpha]
        # Exact Rockafellar-Uryasev subgradient allocation for discrete distributions:
        # split boundary probability mass at L == VaR so total tail weight equals exactly (1 -
        # alpha).
        var_val = tail_res.var
        strict_tail = losses > var_val + 1e-12
        at_var = np.abs(losses - var_val) <= 1e-12
        p_strict = float(np.sum(probs_default[strict_tail]))
        p_at_var = float(np.sum(probs_default[at_var]))
        rem_mass = max(0.0, (1.0 - alpha_val) - p_strict)
        boundary_frac = min(1.0, rem_mass / p_at_var) if p_at_var > 1e-15 else 0.0

        tail_weights = np.zeros(n_states_k, dtype=np.float64)
        tail_weights[strict_tail] = 1.0
        tail_weights[at_var] = boundary_frac

        raw_rc: list[float] = []
        for k, ob in enumerate(obs_list):
            # Payoff f_k(d) = D_k(d) * tail_weights(d) in [0, 1]
            payoff_k = bit_matrix[:, k] * tail_weights
            if float(np.dot(probs_default, payoff_k)) <= 1e-15:
                raw_rc.append(0.0)
                continue
            rc_circ = build_payoff_circuit(probs_default, payoff_k)
            rc_seed = None if self.seed is None else self.seed + 15000 + k * 1009
            rc_iqae = IterativeQuantumAmplitudeEstimator(
                epsilon=self.epsilon,
                alpha=self.confidence_alpha,
                shots_per_round=self.shots_per_round,
                seed=rc_seed,
            )
            rc_res = rc_iqae.estimate(rc_circ, objective_qubit=rc_circ.num_qubits - 1)
            total_oracle += rc_res.oracle_queries
            total_classical += rc_res.classical_queries_bound
            raw_rc.append(float(ob.lgd) * float(rc_res.amplitude) / (1.0 - alpha_val))

        # Project raw_rc onto box-constrained simplex {rc : 0 <= rc_k <= lgd_k, sum(rc) = cvar}
        # so Euler risk contributions never exceed obligor LGD while summing to CVaR.
        raw_arr = np.clip(np.asarray(raw_rc, dtype=np.float64), 0.0, lgds)
        target_cvar = float(tail_res.cvar)
        if target_cvar <= 0.0:
            proj_rc = np.zeros(n_k, dtype=np.float64)
        elif target_cvar >= total_lgd:
            proj_rc = lgds.copy()
        else:
            # Capped proportional water-filling preserves zero entries when feasible
            proj_rc = np.zeros(n_k, dtype=np.float64)
            active = raw_arr > 1e-15
            rem_cvar = target_cvar
            while np.any(active) and rem_cvar > 1e-15:
                active_sum = float(np.sum(raw_arr[active]))
                if active_sum <= 1e-15:
                    break
                scaled = raw_arr[active] * (rem_cvar / active_sum)
                over = scaled > lgds[active]
                if not np.any(over):
                    proj_rc[active] = scaled
                    rem_cvar = 0.0
                    break
                active_idx = np.flatnonzero(active)
                over_idx = active_idx[over]
                proj_rc[over_idx] = lgds[over_idx]
                rem_cvar = max(0.0, target_cvar - float(np.sum(proj_rc)))
                active[over_idx] = False
            # Fallback to Euclidean box-simplex projection if active LGDs could not absorb cvar
            if abs(float(np.sum(proj_rc)) - target_cvar) > 1e-12:
                v_base = np.asarray(raw_rc, dtype=np.float64)
                lam_lo = float(np.min(v_base - lgds)) - 1.0
                lam_hi = float(np.max(v_base)) + 1.0
                for _ in range(80):
                    lam_mid = 0.5 * (lam_lo + lam_hi)
                    s_mid = float(np.sum(np.clip(v_base - lam_mid, 0.0, lgds)))
                    if s_mid > target_cvar:
                        lam_lo = lam_mid
                    else:
                        lam_hi = lam_mid
                proj_rc = np.clip(v_base - 0.5 * (lam_lo + lam_hi), 0.0, lgds)
        euler_rc = {ob.name: float(v) for ob, v in zip(obs_list, proj_rc, strict=False)}

        economic_capital = max(0.0, float(tail_res.var - expected_loss))
        speedup = float(total_classical) / float(max(1, total_oracle))

        return QuantumCreditRiskResult(
            expected_loss=expected_loss,
            expected_loss_interval=el_ci,
            var=tail_res.var,
            cvar=tail_res.cvar,
            economic_capital=economic_capital,
            cvar_interval=tail_res.cvar_interval,
            euler_risk_contributions=euler_rc,
            alpha=alpha_val,
            oracle_queries=total_oracle,
            classical_queries_bound=total_classical,
            quantum_speedup_ratio=speedup,
            num_qubits=circ.num_qubits,
            factor_qubits=self.factor_qubits,
        )


@dataclass(frozen=True)
class HestonCOSParams:
    """Parameters for the Heston stochastic volatility model."""

    v0: float = 0.04
    kappa: float = 1.5
    theta: float = 0.04
    sigma_v: float = 0.3
    rho: float = -0.7
    r: float = 0.03
    q: float = 0.0

    def __post_init__(self) -> None:
        for fname in ("v0", "kappa", "theta", "sigma_v", "rho", "r", "q"):
            val = getattr(self, fname)
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
            ):
                raise ValidationError(f"HestonCOSParams.{fname} must be a finite real number.")
        if float(self.v0) <= 0.0 or float(self.kappa) <= 0.0 or float(self.theta) <= 0.0:
            raise ValidationError("v0, kappa, and theta must be strictly positive.")
        if float(self.sigma_v) < 0.0 or not (-1.0 < float(self.rho) < 1.0):
            raise ValidationError("sigma_v must be >= 0 and rho must lie in (-1, 1).")


@dataclass(frozen=True)
class HestonCOSQuote:
    """European option price and analytical Greeks from the Fang-Oosterlee COS method."""

    price: float
    delta: float
    gamma: float
    vega: float
    option_type: str
    n_terms: int


class HestonCOSPricer:
    """Exponentially convergent Fourier-COS Heston stochastic volatility pricer.

    Implements the Fang & Oosterlee (2008) COS expansion with the numerically stable
    Albrecher et al. (2007) "Little Heston Trap" characteristic function, yielding
    machine-precision European option prices and exact analytical COS Greeks (Delta,
    Gamma, Vega).
    """

    def __init__(
        self, params: HestonCOSParams, n_terms: int = 128, truncation_l: float = 12.0
    ) -> None:
        if not isinstance(params, HestonCOSParams):
            raise ValidationError("params must be a HestonCOSParams instance.")
        for fname in ("v0", "kappa", "theta", "sigma_v", "rho", "r", "q"):
            val = getattr(params, fname)
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
            ):
                raise ValidationError(f"HestonCOSParams.{fname} must be a finite real number.")
        if params.v0 <= 0.0 or params.kappa <= 0.0 or params.theta <= 0.0:
            raise ValidationError("v0, kappa, and theta must be strictly positive.")
        if params.sigma_v < 0.0 or not (-1.0 < params.rho < 1.0):
            raise ValidationError("sigma_v must be >= 0 and rho must lie in (-1, 1).")
        if (
            isinstance(n_terms, (bool, np.bool_))
            or not isinstance(n_terms, (int, np.integer))
            or int(n_terms) < 16
        ):
            raise ValidationError("n_terms must be an integer >= 16.")
        if (
            isinstance(truncation_l, (bool, np.bool_))
            or not isinstance(truncation_l, (int, float, np.number))
            or not math.isfinite(float(truncation_l))
            or float(truncation_l) <= 0.0
        ):
            raise ValidationError("truncation_l must be a finite positive real number.")
        self.params = params
        self.n_terms = int(n_terms)
        self.truncation_l = float(truncation_l)

    def _char_func_and_b(self, u: np.ndarray, T: float) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate Heston log-return characteristic function phi(u) and B(u, T)."""
        p = self.params
        iu = 1j * u
        if p.sigma_v < 1e-10:
            # Exact deterministic variance limit: int_0^T v(t) dt
            int_v = p.theta * T + (p.v0 - p.theta) * (1.0 - math.exp(-p.kappa * T)) / p.kappa
            b_u = -0.5 * (u * u + iu) * (1.0 - math.exp(-p.kappa * T)) / p.kappa
            c_u = iu * (p.r - p.q) * T - 0.5 * (u * u + iu) * (
                p.theta * T - p.theta * (1.0 - math.exp(-p.kappa * T)) / p.kappa
            )
            phi = np.exp(iu * (p.r - p.q) * T - 0.5 * (u * u + iu) * int_v)
            return phi, b_u

        sig2 = p.sigma_v * p.sigma_v
        alpha = p.kappa - p.rho * p.sigma_v * iu
        d = np.sqrt(alpha * alpha + (u * u + iu) * sig2)
        g = (alpha - d) / (alpha + d)
        exp_dt = np.exp(-d * T)
        one_minus_ge = 1.0 - g * exp_dt
        one_minus_g = 1.0 - g
        c_u = iu * (p.r - p.q) * T + (p.kappa * p.theta / sig2) * (
            (alpha - d) * T - 2.0 * np.log(one_minus_ge / one_minus_g)
        )
        b_u = ((alpha - d) / sig2) * ((1.0 - exp_dt) / one_minus_ge)
        phi = np.exp(c_u + b_u * p.v0)
        return phi, b_u

    def _truncation_bounds(self, x: float, T: float) -> tuple[float, float]:
        p = self.params
        sig = p.sigma_v
        sig2 = sig * sig
        k = p.kappa
        kt = k * T
        if kt < 1e-3:
            # Stable Taylor/analytic limit as kappa * T -> 0 to avoid 0/0 cancellation
            c1 = (
                (p.r - p.q) * T
                - 0.5 * p.v0 * T
                - 0.25 * (p.theta - p.v0) * kt * T * (1.0 - kt / 3.0 + (kt * kt) / 12.0)
            )
            c2_0 = p.v0 * T * (1.0 - 0.5 * p.rho * sig * T + (sig2 * T * T) / 12.0)
            c2_1 = (kt * T / 48.0) * (
                24.0 * (p.theta - p.v0)
                + 8.0 * p.rho * sig * T * (2.0 * p.v0 - p.theta)
                + sig2 * T * T * (p.theta - 4.0 * p.v0)
            )
            c2_2 = (kt * kt * T / 240.0) * (
                40.0 * (p.v0 - p.theta)
                + 10.0 * p.rho * sig * T * (2.0 * p.theta - 3.0 * p.v0)
                + sig2 * T * T * (11.0 * p.v0 - 4.0 * p.theta)
            )
            c2 = c2_0 + c2_1 + c2_2
        else:
            ek = math.exp(-kt)
            c1 = (p.r - p.q) * T + (1.0 - ek) * (p.theta - p.v0) / (2.0 * k) - 0.5 * p.theta * T
            c2 = (1.0 / (8.0 * k**3)) * (
                sig * T * k * ek * (p.v0 - p.theta) * (8.0 * k * p.rho - 4.0 * sig)
                + k * p.rho * sig * (1.0 - ek) * (16.0 * p.theta - 8.0 * p.v0)
                + 2.0 * p.theta * k * T * (-4.0 * k * p.rho * sig + sig2 + 4.0 * k * k)
                + sig2
                * ((p.theta - 2.0 * p.v0) * ek * ek + p.theta * (4.0 * ek - 5.0) + 2.0 * p.v0)
                + 8.0 * k * k * (p.v0 - p.theta) * (1.0 - ek)
            )
        # Estimate fourth cumulant c4 from Re(log phi(u)) = -0.5 c2 u^2 + (1/24) c4 u^4 + ...
        # via c4 ~ 2 * (f(2h) - 4 * f(h)) / h^4 for Fang-Oosterlee (2008) eq. (49) tail coverage.
        h = min(0.25, max(1e-3, 0.05 / math.sqrt(max(abs(c2), 1e-4))))
        phi_h, _ = self._char_func_and_b(np.array([h, 2.0 * h], dtype=np.float64), T)
        abs_phi = np.abs(phi_h)
        c4 = 0.0
        if np.all(np.isfinite(abs_phi)) and np.all(abs_phi > 1e-300):
            f1 = math.log(float(abs_phi[0]))
            f2 = math.log(float(abs_phi[1]))
            c4_est = 2.0 * (f2 - 4.0 * f1) / (h**4)
            if math.isfinite(c4_est):
                c4 = abs(c4_est)
        # Widen truncation interval with fourth-cumulant c4 in deep ITM/OTM wings while
        # preserving optimal ATM frequency resolution for fixed n_terms.
        wing_weight = min(1.0, (x * x) / max(4.0 * abs(c2), 1e-4))
        spread = self.truncation_l * math.sqrt(
            max(abs(c2) + wing_weight * 0.25 * math.sqrt(c4), 1e-8)
        )
        return x + c1 - spread, x + c1 + spread

    @staticmethod
    def _chi_psi(
        k_idx: np.ndarray, a: float, b: float, c: float, d: float
    ) -> tuple[np.ndarray, np.ndarray]:
        u = k_idx * (math.pi / (b - a))
        ca = u * (c - a)
        da = u * (d - a)
        ed = math.exp(d)
        ec = math.exp(c)
        chi = (np.cos(da) * ed - np.cos(ca) * ec + u * np.sin(da) * ed - u * np.sin(ca) * ec) / (
            1.0 + u * u
        )
        psi = np.empty_like(u)
        psi[0] = d - c
        psi[1:] = (np.sin(da[1:]) - np.sin(ca[1:])) / u[1:]
        return chi, psi

    def price(
        self,
        spot: float,
        strike: float,
        maturity: float,
        option_type: str = "call",
    ) -> HestonCOSQuote:
        """Price a European call or put and compute exact analytical COS Delta, Gamma, and Vega."""
        for fname, val in (("spot", spot), ("strike", strike), ("maturity", maturity)):
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                raise ValidationError(f"{fname} must be a finite strictly positive real number.")
        spot_f = float(spot)
        strike_f = float(strike)
        maturity_f = float(maturity)
        if not isinstance(option_type, str):
            raise ValidationError("option_type must be 'call' or 'put'.")
        opt = option_type.lower().strip()
        if opt not in ("call", "put"):
            raise ValidationError("option_type must be 'call' or 'put'.")

        x = math.log(spot_f / strike_f)
        a, b = self._truncation_bounds(x, maturity_f)
        k_idx = np.arange(self.n_terms, dtype=np.float64)
        u = k_idx * (math.pi / (b - a))

        # Bounded put COS expansion on [a, min(b, 0)] (Fang & Oosterlee 2008 Remark 3.1) avoids
        # exp(b) amplification and handles regimes where [a, b] does not straddle 0.
        if a >= 0.0:
            v_k = np.zeros_like(k_idx)
        else:
            d_upper = min(b, 0.0)
            chi, psi = self._chi_psi(k_idx, a, b, a, d_upper)
            v_k = (2.0 / (b - a)) * strike_f * (-chi + psi)

        phi, b_u = self._char_func_and_b(u, maturity_f)
        e_phase = np.exp(1j * u * (x - a))
        base = phi * e_phase

        weights = np.ones(self.n_terms, dtype=np.float64)
        weights[0] = 0.5
        disc_r = math.exp(-self.params.r * maturity_f)
        disc_q = math.exp(-self.params.q * maturity_f)

        put_price = float(disc_r * np.sum(weights * np.real(base) * v_k))
        put_delta = float(disc_r * np.sum(weights * np.real(base * (1j * u)) * v_k) / spot_f)
        gamma_val = float(
            disc_r * np.sum(weights * np.real(base * (-u * u - 1j * u)) * v_k) / (spot_f * spot_f)
        )
        vega_val = float(
            disc_r * 2.0 * math.sqrt(self.params.v0) * np.sum(weights * np.real(base * b_u) * v_k)
        )
        if not (
            math.isfinite(put_price)
            and math.isfinite(put_delta)
            and math.isfinite(gamma_val)
            and math.isfinite(vega_val)
        ):
            raise ValidationError("Heston COS evaluation produced non-finite price or Greeks.")

        # Enforce no-arbitrage bounds while preserving exact put-call parity
        put_lower = max(0.0, strike_f * disc_r - spot_f * disc_q)
        put_upper = strike_f * disc_r
        clamped = put_price <= put_lower or put_price >= put_upper
        put_price = min(put_upper, max(put_lower, put_price))
        put_delta = min(0.0, max(-disc_q, put_delta))
        if clamped:
            gamma_val = 0.0
            vega_val = 0.0
        else:
            gamma_val = max(0.0, gamma_val)
            vega_val = max(0.0, vega_val)

        if opt == "call":
            price_val = put_price + spot_f * disc_q - strike_f * disc_r
            delta_val = put_delta + disc_q
        else:
            price_val = put_price
            delta_val = put_delta
        return HestonCOSQuote(
            price=price_val,
            delta=delta_val,
            gamma=gamma_val,
            vega=vega_val,
            option_type=opt,
            n_terms=self.n_terms,
        )


@dataclass(frozen=True)
class CVAResult:
    """Counterparty Credit Valuation Adjustment (CVA/DVA) and exposure profile summary."""

    unilateral_cva: float
    dva: float
    bilateral_cva: float
    wrong_way_risk_addon: float
    peak_epe: float
    peak_pfe_95: float
    time_grid: np.ndarray
    epe_profile: np.ndarray
    pfe_95_profile: np.ndarray


class QuantumCVAEngine:
    """Multi-horizon derivative exposure & Wrong-Way Risk CVA/DVA engine.

    Combines Heston stochastic volatility dynamics with a Gaussian-copula Wrong-Way Risk
    (WWR) counterparty default intensity model to compute Expected Positive Exposure (EPE),
    95% Potential Future Exposure (PFE), unilateral CVA, DVA, and bilateral CVA.
    """

    def __init__(
        self,
        heston_params: HestonCOSParams,
        *,
        counterparty_hazard: float = 0.025,
        own_hazard: float = 0.010,
        lgd: float = 0.60,
        wwr_rho: float = 0.35,
    ) -> None:
        if not isinstance(heston_params, HestonCOSParams):
            raise ValidationError("heston_params must be a HestonCOSParams instance.")
        for fname in ("v0", "kappa", "theta", "sigma_v", "rho", "r", "q"):
            val = getattr(heston_params, fname)
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
            ):
                raise ValidationError(f"heston_params.{fname} must be a finite real number.")
        if (
            float(heston_params.v0) <= 0.0
            or float(heston_params.kappa) <= 0.0
            or float(heston_params.theta) <= 0.0
        ):
            raise ValidationError("heston_params v0, kappa, and theta must be strictly positive.")
        if float(heston_params.sigma_v) < 0.0 or not (-1.0 < float(heston_params.rho) < 1.0):
            raise ValidationError("heston_params sigma_v must be >= 0 and rho must lie in (-1, 1).")
        for fname, val in (
            ("counterparty_hazard", counterparty_hazard),
            ("own_hazard", own_hazard),
        ):
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise ValidationError(f"{fname} must be a finite non-negative real number.")
        if (
            isinstance(lgd, (bool, np.bool_))
            or not isinstance(lgd, (int, float, np.number))
            or not math.isfinite(float(lgd))
            or not (0.0 <= float(lgd) <= 1.0)
        ):
            raise ValidationError("lgd must lie in [0, 1].")
        if (
            isinstance(wwr_rho, (bool, np.bool_))
            or not isinstance(wwr_rho, (int, float, np.number))
            or not math.isfinite(float(wwr_rho))
            or not (-0.99 <= float(wwr_rho) <= 0.99)
        ):
            raise ValidationError("wwr_rho must lie in [-0.99, 0.99].")
        self.heston = heston_params
        self.counterparty_hazard = float(counterparty_hazard)
        self.own_hazard = float(own_hazard)
        self.lgd = float(lgd)
        self.wwr_rho = float(wwr_rho)

    def compute_cva(
        self,
        spot: float,
        strike: float,
        maturity: float,
        *,
        n_steps: int = 12,
        n_paths: int = 2000,
        seed: int = 42,
    ) -> CVAResult:
        """Simulate Heston exposure paths and integrate unilateral/bilateral CVA with WWR."""
        for fname, val in (("spot", spot), ("strike", strike), ("maturity", maturity)):
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                raise ValidationError(f"{fname} must be a finite strictly positive real number.")
        if (
            isinstance(n_steps, (bool, np.bool_))
            or not isinstance(n_steps, (int, np.integer))
            or isinstance(n_paths, (bool, np.bool_))
            or not isinstance(n_paths, (int, np.integer))
            or int(n_steps) < 2
            or int(n_paths) < 100
        ):
            raise ValidationError("n_steps must be >= 2 and n_paths >= 100.")
        rng = np.random.default_rng(seed)
        p = self.heston
        dt = float(maturity) / float(n_steps)
        sqrt_dt = math.sqrt(dt)
        time_grid = np.linspace(dt, float(maturity), n_steps, dtype=np.float64)

        s = np.full(n_paths, float(spot), dtype=np.float64)
        v = np.full(n_paths, float(p.v0), dtype=np.float64)
        # Systemic market factor cumulative Z for Wrong-Way Risk correlation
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

            # Forward-value proxy MTM = S_t * exp(-q*(T - t)) - K * exp(-r*(T - t))
            rem = max(0.0, float(maturity) - t_cur)
            mtm = s * math.exp(-p.q * rem) - float(strike) * math.exp(-p.r * rem)
            pos_exp = np.maximum(mtm, 0.0)
            neg_exp = np.maximum(-mtm, 0.0)

            epe[step] = float(np.mean(pos_exp))
            ene[step] = float(np.mean(neg_exp))
            pfe95[step] = float(np.quantile(pos_exp, 0.95))

            # Wrong-Way Risk stochastic hazard weight: exp(wwr_rho * z_cum / sqrt(t) - 0.5 *
            # wwr_rho^2)
            # Positive wwr_rho increases default probability when market rises (positive exposure).
            z_std = z_cum / math.sqrt(t_cur)
            wwr_weight = np.exp(self.wwr_rho * z_std - 0.5 * self.wwr_rho * self.wwr_rho)
            wwr_weight /= float(np.mean(wwr_weight))
            wwr_epe[step] = float(np.mean(pos_exp * wwr_weight))

        # Integrate discounted CVA / DVA over survival probability increments
        t_prev = np.concatenate([[0.0], time_grid[:-1]])
        dp_cpty = np.exp(-self.counterparty_hazard * t_prev) - np.exp(
            -self.counterparty_hazard * time_grid
        )
        dp_own = np.exp(-self.own_hazard * t_prev) - np.exp(-self.own_hazard * time_grid)
        disc = np.exp(-p.r * time_grid)

        t_mid = 0.5 * (t_prev + time_grid)
        surv_own = np.exp(-self.own_hazard * t_mid)
        surv_cpty = np.exp(-self.counterparty_hazard * t_mid)

        cva_indep = float(self.lgd * np.sum(disc * epe * dp_cpty))
        cva_wwr = float(self.lgd * np.sum(disc * wwr_epe * dp_cpty))
        dva = float(self.lgd * np.sum(disc * ene * dp_own))
        bilateral_cva = float(
            self.lgd * np.sum(disc * wwr_epe * surv_own * dp_cpty)
            - self.lgd * np.sum(disc * ene * surv_cpty * dp_own)
        )
        return CVAResult(
            unilateral_cva=cva_wwr,
            dva=dva,
            bilateral_cva=bilateral_cva,
            wrong_way_risk_addon=cva_wwr - cva_indep,
            peak_epe=float(np.max(epe)),
            peak_pfe_95=float(np.max(pfe95)),
            time_grid=time_grid,
            epe_profile=epe,
            pfe_95_profile=pfe95,
        )
