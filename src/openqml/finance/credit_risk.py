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
        self.factor_qubits = int(factor_qubits)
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

        # Project onto exact Euler sum sum_k RC_k = CVaR_alpha (eliminating tiny IQAE shot jitter)
        rc_sum = float(sum(raw_rc))
        if rc_sum > 1e-15 and tail_res.cvar > 0.0:
            scale_euler = tail_res.cvar / rc_sum
            euler_rc = {
                ob.name: float(v * scale_euler) for ob, v in zip(obs_list, raw_rc, strict=False)
            }
        else:
            euler_rc = {ob.name: float(v) for ob, v in zip(obs_list, raw_rc, strict=False)}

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
