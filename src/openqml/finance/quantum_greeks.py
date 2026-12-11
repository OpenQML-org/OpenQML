"""Quantum Derivative Pricing & Quantum Greeks (Delta, Gamma, Vega) via IQAE.

Implements Stamatopoulos et al. (Quantum 4, 291, 2020) and Chakrabarti et al.
(Quantum 5, 463, 2021) using pure native ``{RY, CX}`` Grover-Rudolph / Gray-code
UCRY circuits and Grinko et al. (2021) Iterative Quantum Amplitude Estimation:

1. ``build_lognormal_circuit``:
   - Loads a discretized risk-neutral Geometric Brownian Motion terminal asset
     distribution ``S_T = S_0 * exp((r - q - 0.5*sigma^2)*T + sigma*sqrt(T)*Z)``
     onto ``n`` qubits using zero-ancilla native ``{RY, CX}`` Grover-Rudolph gates.
2. ``QuantumGreeksEstimator``:
   - Estimates European Call / Put / Digital Call prices via IQAE on native
     ``{RY, CX}`` payoff circuits.
   - Estimates **Pathwise Quantum Delta** in a single IQAE call by encoding the
     bounded pathwise payoff derivative directly onto the objective qubit (zero
     finite-difference bias and rigorous Clopper-Pearson confidence interval).
   - Estimates **Likelihood-Ratio Quantum Gamma and Vega** via Broadie-Glasserman
     score functions split into bounded positive/negative IQAE amplitude circuits.
3. ``QuantumBasketPricer``:
   - Loads correlated 2-asset terminal prices ``(S_1, S_2)`` with correlation
     ``rho in (-1, 1)`` into quantum superposition via Grover-Rudolph + Gray-code
     UCRY conditional Gaussian loading, and prices Basket Call/Put and
     Best-of/Worst-of Rainbow options via IQAE.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..errors import ValidationError, dependency_error
from ..ir.core import Circuit, CircuitBuilder
from ..sim.dense import statevector
from .quantum_risk import (
    _append_grover_rudolph,
    _append_ucry,
    build_distribution_circuit,
    build_payoff_circuit,
)
from .rough_vol_iqae import IterativeQuantumAmplitudeEstimator, _norm_cdf

__all__ = [
    "QuantumOptionSpec",
    "QuantumGreeksResult",
    "QuantumBasketResult",
    "build_lognormal_circuit",
    "QuantumGreeksEstimator",
    "QuantumBasketPricer",
    "QuantumBarrierResult",
    "QuantumBarrierPricer",
    "QuantumAsianResult",
    "QuantumAsianPricer",
    "QuantumJumpDiffusionResult",
    "QuantumJumpDiffusionPricer",
    "QuantumLookbackResult",
    "QuantumLookbackPricer",
    "QuantumRainbowResult",
    "QuantumRainbowPricer",
    "QuantumAutocallableResult",
    "QuantumAutocallablePricer",
    "QuantumHestonResult",
    "QuantumHestonPricer",
    "QuantumCreditCVAResult",
    "QuantumCreditCVAPricer",
    "QuantumSABRResult",
    "QuantumSABRPricer",
    "QuantumBermudanResult",
    "QuantumBermudanPricer",
    "QuantumVarianceSwapResult",
    "QuantumVarianceSwapPricer",
    "QuantumVasicekBondResult",
    "QuantumVasicekBondPricer",
    "QuantumSwaptionResult",
    "QuantumCIRBondResult",
    "QuantumCIRBondPricer",
    "QuantumLocalVolResult",
    "QuantumDupireLocalVolPricer",
    "QuantumSwaptionPricer",
    "MultiAssetStressReport",
    "QuantumMultiAssetStressTester",
]

OptionKind = Literal["european_call", "european_put", "digital_call"]
BasketKind = Literal["basket_call", "basket_put", "best_of_call", "worst_of_call"]


def _discretized_normal_grid(num_qubits: int, z_max: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    num_bins = 1 << num_qubits
    z_grid = np.linspace(-z_max, z_max, num_bins, dtype=np.float64)
    dz = z_grid[1] - z_grid[0] if num_bins > 1 else 2.0 * z_max
    probs = np.empty(num_bins, dtype=np.float64)
    for i, z in enumerate(z_grid):
        left = -math.inf if i == 0 else z - 0.5 * dz
        right = math.inf if i == num_bins - 1 else z + 0.5 * dz
        p_r = 1.0 if math.isinf(right) else _norm_cdf(right)
        p_l = 0.0 if math.isinf(left) else _norm_cdf(left)
        probs[i] = max(p_r - p_l, 0.0)
    probs /= float(np.sum(probs))
    return z_grid, probs


def _validate_pos(val: float, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValidationError(f"{name} must be a finite strictly positive real number.")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValidationError(f"{name} must be > 0; got {val!r}.")
    return f


def _validate_finite(val: float, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValidationError(f"{name} must be a finite real number.")
    f = float(val)
    if not math.isfinite(f):
        raise ValidationError(f"{name} must be finite; got {val!r}.")
    return f


@dataclass(frozen=True)
class QuantumOptionSpec:
    """Contract and risk-neutral GBM parameters for Quantum Option Pricing & Greeks."""

    spot: float
    strike: float
    maturity: float
    rate: float
    sigma: float
    option_type: OptionKind = "european_call"
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        _validate_pos(self.spot, "spot")
        _validate_pos(self.strike, "strike")
        _validate_pos(self.maturity, "maturity")
        _validate_finite(self.rate, "rate")
        _validate_pos(self.sigma, "sigma")
        _validate_finite(self.dividend_yield, "dividend_yield")
        if self.option_type not in ("european_call", "european_put", "digital_call"):
            raise ValidationError(
                f"option_type must be 'european_call', 'european_put', or "
                f"'digital_call'; got {self.option_type!r}."
            )


@dataclass(frozen=True)
class QuantumGreeksResult:
    """IQAE-estimated option price and Quantum Greeks (Delta, Gamma, Vega)."""

    price: float
    delta: float
    gamma: float
    vega: float
    price_interval: tuple[float, float]
    delta_interval: tuple[float, float]
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


@dataclass(frozen=True)
class QuantumBasketResult:
    """IQAE-estimated correlated 2-asset Basket / Rainbow option price."""

    price: float
    price_interval: tuple[float, float]
    payoff_type: str
    correlation: float
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


def build_lognormal_circuit(
    spot: float,
    maturity: float,
    rate: float,
    sigma: float,
    *,
    num_qubits: int = 5,
    dividend_yield: float = 0.0,
    z_max: float = 4.0,
) -> tuple[Circuit, np.ndarray, np.ndarray, np.ndarray]:
    """Build a pure native ``{RY, CX}`` Grover-Rudolph circuit for risk-neutral log-normal S_T.

    Returns ``(circuit, s_grid, probs, z_grid)``.
    """
    s0 = _validate_pos(spot, "spot")
    t = _validate_pos(maturity, "maturity")
    r = _validate_finite(rate, "rate")
    vol = _validate_pos(sigma, "sigma")
    q = _validate_finite(dividend_yield, "dividend_yield")
    if isinstance(num_qubits, (bool, np.bool_)) or not isinstance(num_qubits, (int, np.integer)):
        raise ValidationError("num_qubits must be an integer in [2, 10].")
    nq = int(num_qubits)
    if nq < 2 or nq > 10:
        raise ValidationError(f"num_qubits must be in [2, 10]; got {nq}.")

    z_grid, probs = _discretized_normal_grid(nq, z_max=float(z_max))
    s_grid = s0 * np.exp((r - q - 0.5 * vol * vol) * t + vol * math.sqrt(t) * z_grid)
    circ = build_distribution_circuit(probs)
    return circ, s_grid, probs, z_grid


class QuantumGreeksEstimator:
    """Quantum Option Pricing and Pathwise / Likelihood-Ratio Greeks via IQAE."""

    def __init__(
        self,
        *,
        num_qubits: int = 6,
        z_max: float = 4.0,
        epsilon: float = 0.008,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(num_qubits, (bool, np.bool_)) or not isinstance(
            num_qubits, (int, np.integer)
        ):
            raise ValidationError("num_qubits must be an integer in [2, 10].")
        self.num_qubits = int(num_qubits)
        if self.num_qubits < 2 or self.num_qubits > 10:
            raise ValidationError(f"num_qubits must be in [2, 10]; got {self.num_qubits}.")
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    def _run_iqae(self, probs: np.ndarray, payoff_norm: np.ndarray, call_idx: int):
        circ = build_payoff_circuit(probs, payoff_norm)
        est_seed = None if self.seed is None else self.seed + call_idx * 1009
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=est_seed,
        )
        return iqae.estimate(circ, objective_qubit=circ.num_qubits - 1)

    def _estimate_signed_expectation(
        self, probs: np.ndarray, values: np.ndarray, call_idx: int
    ) -> tuple[float, tuple[float, float], int, int, int]:
        """Estimate E[values] for signed values via positive/negative IQAE circuits."""
        pos = np.maximum(values, 0.0)
        neg = np.maximum(-values, 0.0)
        p_max = float(np.max(pos))
        n_max = float(np.max(neg))
        oq = 0
        cq = 0
        mean_val = 0.0
        lo = 0.0
        hi = 0.0
        if p_max > 1e-15:
            res_p = self._run_iqae(probs, pos / p_max, call_idx)
            call_idx += 1
            oq += res_p.oracle_queries
            cq += res_p.classical_queries_bound
            mean_val += p_max * res_p.amplitude
            lo += p_max * res_p.confidence_interval[0]
            hi += p_max * res_p.confidence_interval[1]
        if n_max > 1e-15:
            res_n = self._run_iqae(probs, neg / n_max, call_idx)
            call_idx += 1
            oq += res_n.oracle_queries
            cq += res_n.classical_queries_bound
            mean_val -= n_max * res_n.amplitude
            lo -= n_max * res_n.confidence_interval[1]
            hi -= n_max * res_n.confidence_interval[0]
        return float(mean_val), (float(lo), float(hi)), oq, cq, call_idx

    def estimate(self, spec: QuantumOptionSpec) -> QuantumGreeksResult:
        """Estimate option Price, Delta, Gamma, and Vega via native {RY, CX} IQAE circuits."""
        if not isinstance(spec, QuantumOptionSpec):
            raise ValidationError("spec must be a QuantumOptionSpec instance.")
        _, s_grid, probs, z_grid = build_lognormal_circuit(
            spec.spot,
            spec.maturity,
            spec.rate,
            spec.sigma,
            num_qubits=self.num_qubits,
            dividend_yield=spec.dividend_yield,
            z_max=self.z_max,
        )
        disc = math.exp(-spec.rate * spec.maturity)
        sqrt_t = math.sqrt(spec.maturity)
        vol = spec.sigma
        s0 = spec.spot
        k = spec.strike

        if spec.option_type == "european_call":
            payoff = np.maximum(s_grid - k, 0.0)
            pathwise_delta_payoff = (s_grid / s0) * (s_grid > k).astype(np.float64)
        elif spec.option_type == "european_put":
            payoff = np.maximum(k - s_grid, 0.0)
            pathwise_delta_payoff = -(s_grid / s0) * (s_grid < k).astype(np.float64)
        else:
            payoff = (s_grid > k).astype(np.float64)
            # Likelihood-ratio score for Delta of discontinuous digital call: Z / (S0 * sigma *
            # sqrt(T))
            pathwise_delta_payoff = payoff * (z_grid / (s0 * vol * sqrt_t))

        total_oq = 0
        total_cq = 0
        call_idx = 0

        # 1. Price via IQAE
        price_raw, price_ci_raw, oq, cq, call_idx = self._estimate_signed_expectation(
            probs, disc * payoff, call_idx
        )
        total_oq += oq
        total_cq += cq

        # 2. Pathwise (or LR for digital) Quantum Delta via IQAE
        delta_val, delta_ci, oq, cq, call_idx = self._estimate_signed_expectation(
            probs, disc * pathwise_delta_payoff, call_idx
        )
        total_oq += oq
        total_cq += cq

        # 3. Quantum Gamma via IQAE:
        # For European calls/puts, use the bounded mixed Pathwise-Likelihood-Ratio
        # (Broadie & Glasserman 1996) identity:
        #   Gamma_call = e^{-rT} E[(K / S0) * 1_{S_T > K} * Z / (S0 * sigma * sqrt(T))]
        #   Gamma_put  = -e^{-rT} E[(K / S0) * 1_{S_T < K} * Z / (S0 * sigma * sqrt(T))]
        # which equals e^{-qT} phi(d1) / (S0 * sigma * sqrt(T)) identically while avoiding
        # exponential S_T right-tail amplification in IQAE normalization.
        # For discontinuous digital calls, use the pure LR second-order score.
        if spec.option_type == "european_call":
            gamma_payoff = (
                (k / s0) * (s_grid > k).astype(np.float64) * (z_grid / (s0 * vol * sqrt_t))
            )
        elif spec.option_type == "european_put":
            gamma_payoff = (
                -(k / s0) * (s_grid < k).astype(np.float64) * (z_grid / (s0 * vol * sqrt_t))
            )
        else:
            lr_gamma_score = (z_grid * z_grid - 1.0 - z_grid * vol * sqrt_t) / (
                s0 * s0 * vol * vol * spec.maturity
            )
            gamma_payoff = payoff * lr_gamma_score
        gamma_val, _, oq, cq, call_idx = self._estimate_signed_expectation(
            probs, disc * gamma_payoff, call_idx
        )
        total_oq += oq
        total_cq += cq

        # 4. Pathwise Quantum Vega for European Call/Put (exact & low-variance); LR for Digital
        if spec.option_type == "european_call":
            vega_payoff = (
                s_grid * (sqrt_t * z_grid - vol * spec.maturity) * (s_grid > k).astype(np.float64)
            )
        elif spec.option_type == "european_put":
            vega_payoff = (
                -s_grid * (sqrt_t * z_grid - vol * spec.maturity) * (s_grid < k).astype(np.float64)
            )
        else:
            lr_vega_score = (z_grid * z_grid - 1.0) / vol - z_grid * sqrt_t
            vega_payoff = payoff * lr_vega_score
        vega_val, _, oq, cq, call_idx = self._estimate_signed_expectation(
            probs, disc * vega_payoff, call_idx
        )
        total_oq += oq
        total_cq += cq

        speedup = float(total_cq) / float(max(1, total_oq))
        return QuantumGreeksResult(
            price=price_raw,
            delta=delta_val,
            gamma=gamma_val,
            vega=vega_val,
            price_interval=price_ci_raw,
            delta_interval=delta_ci,
            oracle_queries=total_oq,
            classical_queries_bound=total_cq,
            quantum_speedup_ratio=speedup,
            num_qubits=self.num_qubits + 1,
        )


class QuantumBasketPricer:
    """Correlated 2-asset Basket / Rainbow option pricer via native {RY, CX} circuits + IQAE."""

    def __init__(
        self,
        *,
        qubits_per_asset: int = 3,
        z_max: float = 3.5,
        epsilon: float = 0.01,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_asset, (bool, np.bool_)) or not isinstance(
            qubits_per_asset, (int, np.integer)
        ):
            raise ValidationError("qubits_per_asset must be an integer in [2, 5].")
        self.qubits_per_asset = int(qubits_per_asset)
        if self.qubits_per_asset < 2 or self.qubits_per_asset > 5:
            raise ValidationError(
                f"qubits_per_asset must be in [2, 5]; got {self.qubits_per_asset}."
            )
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    def build_correlated_circuit(
        self, correlation: float
    ) -> tuple[Circuit, np.ndarray, np.ndarray]:
        """Build a native ``{RY, CX}`` circuit loading correlated bivariate normal (Z1, Z2).

        Uses Grover-Rudolph on Z1 (qubits 0..m-1) and conditional Gaussian
        ``Z2 | Z1 = z1 ~ N(rho * z1, 1 - rho^2)`` via recursive controlled-RY
        onto qubits m..2m-1.
        """
        rho = _validate_finite(correlation, "correlation")
        if not (-0.99 < rho < 0.99):
            raise ValidationError(f"correlation must lie strictly in (-0.99, 0.99); got {rho!r}.")

        m = self.qubits_per_asset
        n_states = 1 << m
        z_grid, p_z1 = _discretized_normal_grid(m, z_max=self.z_max)
        dz = z_grid[1] - z_grid[0]
        cond_std = math.sqrt(max(1.0 - rho * rho, 1e-12))

        # Build exact conditional probability matrix P(Z2 = j | Z1 = i) of shape (2^m, 2^m)
        cond_probs = np.empty((n_states, n_states), dtype=np.float64)
        for i, z1 in enumerate(z_grid):
            mu2 = rho * float(z1)
            for j, z2 in enumerate(z_grid):
                left = -math.inf if j == 0 else (float(z2) - 0.5 * dz - mu2) / cond_std
                right = math.inf if j == n_states - 1 else (float(z2) + 0.5 * dz - mu2) / cond_std
                p_r = 1.0 if math.isinf(right) else _norm_cdf(right)
                p_l = 0.0 if math.isinf(left) else _norm_cdf(left)
                cond_probs[i, j] = max(p_r - p_l, 0.0)
            cond_probs[i] /= float(np.sum(cond_probs[i]))

        builder = CircuitBuilder(2 * m)
        _append_grover_rudolph(builder, p_z1, m)

        # Conditional Grover-Rudolph on register 2 conditioned on register 1 + prior bits of
        # register 2
        for level in range(m):
            num_blocks = 1 << level
            block_size = 1 << (m - level)
            half = block_size >> 1
            # Controls are all m qubits of Z1 plus the first `level` qubits of Z2
            controls = list(range(m)) + [m + b for b in range(level)]
            angles = np.zeros(n_states * num_blocks, dtype=np.float64)
            for i in range(n_states):
                reshaped = cond_probs[i].reshape(num_blocks, 2, half)
                p_left = np.sum(reshaped[:, 0, :], axis=1)
                p_right = np.sum(reshaped[:, 1, :], axis=1)
                p_tot = p_left + p_right
                for blk in range(num_blocks):
                    if p_tot[blk] > 1e-30:
                        ratio = min(1.0, max(0.0, float(p_right[blk] / p_tot[blk])))
                        angles[i * num_blocks + blk] = 2.0 * math.asin(math.sqrt(ratio))
            _append_ucry(builder, controls, m + level, angles)

        return builder.build(), z_grid, z_grid

    def price(
        self,
        *,
        spots: tuple[float, float],
        sigmas: tuple[float, float],
        weights: tuple[float, float] = (0.5, 0.5),
        correlation: float = 0.5,
        strike: float,
        maturity: float,
        rate: float,
        payoff_type: BasketKind = "basket_call",
    ) -> QuantumBasketResult:
        """Price a correlated 2-asset Basket or Rainbow option via IQAE."""
        s1_0, s2_0 = _validate_pos(spots[0], "spots[0]"), _validate_pos(spots[1], "spots[1]")
        v1, v2 = _validate_pos(sigmas[0], "sigmas[0]"), _validate_pos(sigmas[1], "sigmas[1]")
        w1, w2 = (
            _validate_finite(weights[0], "weights[0]"),
            _validate_finite(weights[1], "weights[1]"),
        )
        k = _validate_pos(strike, "strike")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        if payoff_type not in ("basket_call", "basket_put", "best_of_call", "worst_of_call"):
            raise ValidationError(f"Unsupported payoff_type {payoff_type!r}.")

        circ, z1_grid, z2_grid = self.build_correlated_circuit(correlation)
        sv = np.asarray(statevector(circ), dtype=np.complex128)
        probs = np.abs(sv) ** 2
        probs /= float(np.sum(probs))

        sqrt_t = math.sqrt(t)
        s1 = s1_0 * np.exp((r - 0.5 * v1 * v1) * t + v1 * sqrt_t * z1_grid)
        s2 = s2_0 * np.exp((r - 0.5 * v2 * v2) * t + v2 * sqrt_t * z2_grid)
        s1_2d, s2_2d = np.meshgrid(s1, s2, indexing="ij")

        if payoff_type == "basket_call":
            payoff = np.maximum(w1 * s1_2d + w2 * s2_2d - k, 0.0).reshape(-1)
        elif payoff_type == "basket_put":
            payoff = np.maximum(k - (w1 * s1_2d + w2 * s2_2d), 0.0).reshape(-1)
        elif payoff_type == "best_of_call":
            payoff = np.maximum(np.maximum(s1_2d, s2_2d) - k, 0.0).reshape(-1)
        else:
            payoff = np.maximum(np.minimum(s1_2d, s2_2d) - k, 0.0).reshape(-1)

        disc = math.exp(-r * t)
        p_max = float(np.max(payoff))
        if p_max <= 1e-15:
            return QuantumBasketResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                payoff_type=payoff_type,
                correlation=float(correlation),
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=circ.num_qubits + 1,
            )

        pay_circ = build_payoff_circuit(probs, payoff / p_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        scale = disc * p_max
        return QuantumBasketResult(
            price=float(scale * res.amplitude),
            price_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            payoff_type=payoff_type,
            correlation=float(correlation),
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumBarrierResult:
    """IQAE-estimated discrete-monitoring Up-and-Out / Down-and-Out barrier option price."""

    price: float
    price_interval: tuple[float, float]
    barrier: float
    barrier_type: str
    monitoring_steps: int
    survival_probability: float
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumBarrierPricer:
    """Discrete-monitoring 2-step path-dependent Barrier option pricer via native {RY, CX} + IQAE.

    Loads two independent risk-neutral log-return increments ``(Z_1, Z_2)`` onto
    ``2 * qubits_per_step`` qubits via native ``{RY, CX}`` Grover-Rudolph circuits
    and encodes the path-dependent knockout payoff
    ``(S_T - K)_+ * 1(path never breaches barrier H)`` directly into an IQAE
    amplitude estimation circuit.
    """

    def __init__(
        self,
        *,
        qubits_per_step: int = 3,
        z_max: float = 3.5,
        epsilon: float = 0.012,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_step, (bool, np.bool_)) or not isinstance(
            qubits_per_step, (int, np.integer)
        ):
            raise ValidationError("qubits_per_step must be an integer in [2, 5].")
        self.qubits_per_step = int(qubits_per_step)
        if self.qubits_per_step < 2 or self.qubits_per_step > 5:
            raise ValidationError(f"qubits_per_step must be in [2, 5]; got {self.qubits_per_step}.")
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    def price(
        self,
        *,
        spot: float,
        strike: float,
        barrier: float,
        maturity: float,
        rate: float,
        sigma: float,
        barrier_type: Literal[
            "up_and_out_call",
            "up_and_in_call",
            "down_and_out_call",
            "down_and_in_call",
            "up_and_out_put",
            "down_and_out_put",
        ] = "up_and_out_call",
    ) -> QuantumBarrierResult:
        """Price a 2-step discrete-monitoring Up-and-Out or Down-and-Out call via IQAE."""
        s0 = _validate_pos(spot, "spot")
        k = _validate_pos(strike, "strike")
        h = _validate_pos(barrier, "barrier")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        vol = _validate_pos(sigma, "sigma")
        valid_types = (
            "up_and_out_call",
            "up_and_in_call",
            "down_and_out_call",
            "down_and_in_call",
            "up_and_out_put",
            "down_and_out_put",
        )
        if barrier_type not in valid_types:
            raise ValidationError(
                f"barrier_type must be one of {valid_types}; got {barrier_type!r}."
            )

        m = self.qubits_per_step
        z_grid, p_step = _discretized_normal_grid(m, z_max=self.z_max)
        # Joint 2-step independent increment probabilities p(z1, z2) = p(z1) p(z2)
        probs_2d = np.outer(p_step, p_step).reshape(-1)
        probs_2d /= float(np.sum(probs_2d))

        dt = 0.5 * t
        drift = (r - 0.5 * vol * vol) * dt
        diff = vol * math.sqrt(dt)
        z1_m, z2_m = np.meshgrid(z_grid, z_grid, indexing="ij")
        s1 = s0 * np.exp(drift + diff * z1_m)
        s2 = s1 * np.exp(drift + diff * z2_m)

        if barrier_type in ("up_and_out_call", "up_and_out_put"):
            active = (s0 < h) & (s1 < h) & (s2 < h)
        elif barrier_type == "up_and_in_call":
            active = (s0 >= h) | (s1 >= h) | (s2 >= h)
        elif barrier_type in ("down_and_out_call", "down_and_out_put"):
            active = (s0 > h) & (s1 > h) & (s2 > h)
        else:  # down_and_in_call
            active = (s0 <= h) | (s1 <= h) | (s2 <= h)
        surv_prob = float(np.sum(probs_2d[active.reshape(-1)]))
        intrinsic = (
            np.maximum(k - s2, 0.0) if barrier_type.endswith("_put") else np.maximum(s2 - k, 0.0)
        )
        payoff = (intrinsic * active.astype(np.float64)).reshape(-1)

        disc = math.exp(-r * t)
        p_max = float(np.max(payoff))
        if p_max <= 1e-15:
            return QuantumBarrierResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                barrier=h,
                barrier_type=barrier_type,
                monitoring_steps=2,
                survival_probability=surv_prob,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=2 * m + 1,
            )

        pay_circ = build_payoff_circuit(probs_2d, payoff / p_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        scale = disc * p_max
        return QuantumBarrierResult(
            price=float(scale * res.amplitude),
            price_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            barrier=h,
            barrier_type=barrier_type,
            monitoring_steps=2,
            survival_probability=surv_prob,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumAsianResult:
    """Quantum IQAE pricing result for a 2-step discrete Arithmetic Average Asian option."""

    price: float
    price_interval: tuple[float, float]
    geometric_lower_bound: float
    option_type: str
    monitoring_steps: int
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumAsianPricer:
    """Native {RY, CX} + IQAE pricer for 2-step discrete Arithmetic Average Asian options.

    Arithmetic Average Asian options have no closed-form Black-Scholes formula.
    Encodes the 2-step log-normal path increments (Z_1, Z_2) on ``2 * qubits_per_step``
    qubits via native ``{RY, CX}`` Grover-Rudolph circuits and estimates the discounted
    expected payoff ``E[(0.5 * (S_1 + S_2) - K)_+]`` (or put) with quadratic IQAE speedup,
    alongside the exact discrete Kemna-Vorst Geometric Average lower bound.
    """

    def __init__(
        self,
        *,
        qubits_per_step: int = 3,
        z_max: float = 3.5,
        epsilon: float = 0.012,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_step, (bool, np.bool_)) or not isinstance(
            qubits_per_step, (int, np.integer)
        ):
            raise ValidationError("qubits_per_step must be an integer in [2, 5].")
        self.qubits_per_step = int(qubits_per_step)
        if self.qubits_per_step < 2 or self.qubits_per_step > 5:
            raise ValidationError(f"qubits_per_step must be in [2, 5]; got {self.qubits_per_step}.")
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    def price(
        self,
        *,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        sigma: float,
        option_type: Literal["asian_call", "asian_put"] = "asian_call",
    ) -> QuantumAsianResult:
        """Price a 2-step discrete Arithmetic Average Asian call or put via native {RY, CX} +
        IQAE.
        """
        s0 = _validate_pos(spot, "spot")
        k = _validate_pos(strike, "strike")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        vol = _validate_pos(sigma, "sigma")
        if option_type not in ("asian_call", "asian_put"):
            raise ValidationError(
                f"option_type must be 'asian_call' or 'asian_put'; got {option_type!r}."
            )

        m = self.qubits_per_step
        z_grid, p_step = _discretized_normal_grid(m, z_max=self.z_max)
        probs_2d = np.outer(p_step, p_step).reshape(-1)
        probs_2d /= float(np.sum(probs_2d))

        dt = 0.5 * t
        drift = (r - 0.5 * vol * vol) * dt
        diff = vol * math.sqrt(dt)
        z1_m, z2_m = np.meshgrid(z_grid, z_grid, indexing="ij")
        s1 = s0 * np.exp(drift + diff * z1_m)
        s2 = s1 * np.exp(drift + diff * z2_m)

        arith_avg = 0.5 * (s1 + s2)
        geom_avg = np.sqrt(s1 * s2)
        if option_type == "asian_call":
            payoff = np.maximum(arith_avg - k, 0.0).reshape(-1)
            geom_payoff = np.maximum(geom_avg - k, 0.0).reshape(-1)
        else:
            payoff = np.maximum(k - arith_avg, 0.0).reshape(-1)
            geom_payoff = np.maximum(k - geom_avg, 0.0).reshape(-1)

        disc = math.exp(-r * t)
        geom_lb = float(disc * np.dot(probs_2d, geom_payoff))
        p_max = float(np.max(payoff))
        if p_max <= 1e-15:
            return QuantumAsianResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                geometric_lower_bound=geom_lb,
                option_type=option_type,
                monitoring_steps=2,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=2 * m + 1,
            )

        pay_circ = build_payoff_circuit(probs_2d, payoff / p_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        scale = disc * p_max
        return QuantumAsianResult(
            price=float(scale * res.amplitude),
            price_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            geometric_lower_bound=geom_lb,
            option_type=option_type,
            monitoring_steps=2,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumJumpDiffusionResult:
    """Quantum IQAE pricing result for a Merton (1976) Jump-Diffusion European option."""

    price: float
    price_interval: tuple[float, float]
    merton_analytical_price: float
    option_type: str
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumJumpDiffusionPricer:
    """Native {RY, CX} + IQAE pricer for Merton (1976) Jump-Diffusion options.

    Encodes the exact non-Gaussian Poisson-mixture log-normal jump-diffusion density
        p(x) = sum_{m=0}^{M} [exp(-lam*T)*(lam*T)^m / m!] * N(x; mu_m, var_m)
    directly onto ``num_qubits`` via native ``{RY, CX}`` Grover-Rudolph circuits
    and estimates the discounted European call/put payoff via IQAE, capturing fat
    tails and volatility skew with an exact Merton analytical series benchmark.
    """

    def __init__(
        self,
        *,
        num_qubits: int = 6,
        z_max: float = 4.5,
        max_jumps: int = 16,
        epsilon: float = 0.008,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(num_qubits, (bool, np.bool_)) or not isinstance(
            num_qubits, (int, np.integer)
        ):
            raise ValidationError("num_qubits must be an integer in [3, 10].")
        self.num_qubits = int(num_qubits)
        if self.num_qubits < 3 or self.num_qubits > 10:
            raise ValidationError(f"num_qubits must be in [3, 10]; got {self.num_qubits}.")
        self.z_max = float(z_max)
        self.max_jumps = int(max_jumps)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    @staticmethod
    def merton_analytical(
        *,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        sigma: float,
        jump_intensity: float,
        jump_mean: float,
        jump_std: float,
        option_type: Literal["european_call", "european_put"] = "european_call",
        max_jumps: int = 30,
    ) -> float:
        """Exact Merton (1976) infinite-series analytical price."""
        from .rough_vol_iqae import black_scholes_price

        kappa = math.exp(jump_mean + 0.5 * jump_std * jump_std) - 1.0
        lam_p = jump_intensity * (1.0 + kappa)
        total = 0.0
        for m in range(max_jumps + 1):
            w_m = math.exp(-lam_p * maturity) * ((lam_p * maturity) ** m) / math.factorial(m)
            r_m = rate - jump_intensity * kappa + (m * math.log(1.0 + kappa)) / maturity
            sig_m = math.sqrt(sigma * sigma + (m * jump_std * jump_std) / maturity)
            total += w_m * black_scholes_price(spot, strike, maturity, r_m, sig_m, option_type)
        return float(total)

    def price(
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
        option_type: Literal["european_call", "european_put"] = "european_call",
    ) -> QuantumJumpDiffusionResult:
        """Price a Merton Jump-Diffusion European call/put via native {RY, CX} + IQAE."""
        s0 = _validate_pos(spot, "spot")
        k = _validate_pos(strike, "strike")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        vol = _validate_pos(sigma, "sigma")
        lam = _validate_finite(jump_intensity, "jump_intensity")
        if lam < 0.0:
            raise ValidationError("jump_intensity must be >= 0.")
        mu_j = _validate_finite(jump_mean, "jump_mean")
        sig_j = _validate_finite(jump_std, "jump_std")
        if sig_j < 0.0:
            raise ValidationError("jump_std must be >= 0.")
        if option_type not in ("european_call", "european_put"):
            raise ValidationError(
                f"option_type must be 'european_call' or 'european_put'; got {option_type!r}."
            )

        kappa = math.exp(mu_j + 0.5 * sig_j * sig_j) - 1.0
        # Total log-return mean & std for grid span
        base_mu = (r - lam * kappa - 0.5 * vol * vol) * t
        mean_x = base_mu + lam * t * mu_j
        var_x = vol * vol * t + lam * t * (mu_j * mu_j + sig_j * sig_j)
        std_x = math.sqrt(max(var_x, 1e-12))

        n_bins = 1 << self.num_qubits
        edges = np.linspace(mean_x - self.z_max * std_x, mean_x + self.z_max * std_x, n_bins + 1)
        x_mid = 0.5 * (edges[:-1] + edges[1:])

        # Exact discretized Poisson-mixture CDF differences over bins
        probs = np.zeros(n_bins, dtype=np.float64)
        for m in range(self.max_jumps + 1):
            w_m = math.exp(-lam * t) * ((lam * t) ** m) / math.factorial(m)
            if w_m < 1e-14:
                continue
            mu_m = base_mu + m * mu_j
            sd_m = math.sqrt(max(vol * vol * t + m * sig_j * sig_j, 1e-12))
            cdf_edges = np.array([_norm_cdf((e - mu_m) / sd_m) for e in edges], dtype=np.float64)
            probs += w_m * np.maximum(np.diff(cdf_edges), 0.0)
        probs /= float(np.sum(probs))

        s_t = s0 * np.exp(x_mid)
        payoff = (
            np.maximum(s_t - k, 0.0) if option_type == "european_call" else np.maximum(k - s_t, 0.0)
        )
        disc = math.exp(-r * t)
        p_max = float(np.max(payoff))
        merton_ref = self.merton_analytical(
            spot=s0,
            strike=k,
            maturity=t,
            rate=r,
            sigma=vol,
            jump_intensity=lam,
            jump_mean=mu_j,
            jump_std=sig_j,
            option_type=option_type,
        )
        if p_max <= 1e-15:
            return QuantumJumpDiffusionResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                merton_analytical_price=merton_ref,
                option_type=option_type,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=self.num_qubits + 1,
            )

        pay_circ = build_payoff_circuit(probs, payoff / p_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        scale = disc * p_max
        return QuantumJumpDiffusionResult(
            price=float(scale * res.amplitude),
            price_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            merton_analytical_price=merton_ref,
            option_type=option_type,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumLookbackResult:
    """Quantum IQAE pricing result for a path-dependent discrete Lookback option."""

    price: float
    price_interval: tuple[float, float]
    european_lower_bound: float
    discrete_exact_price: float
    option_type: str
    monitoring_steps: int
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumLookbackPricer:
    """Native {RY, CX} + IQAE pricer for path-dependent discrete Lookback options.

    Encodes the joint 2-step risk-neutral GBM path ``(S_{t1}, S_{t2})`` directly onto
    ``2 * qubits_per_step`` qubits via native ``{RY, CX}`` Grover-Rudolph circuits and
    estimates the discounted extremum payoff via IQAE:

    - ``fixed_strike_call``: ``max(max(S_0, S_{t1}, S_{t2}) - K, 0)``
    - ``fixed_strike_put``: ``max(K - min(S_0, S_{t1}, S_{t2}), 0)``
    - ``floating_strike_call``: ``S_{t2} - min(S_0, S_{t1}, S_{t2})``
    - ``floating_strike_put``: ``max(S_0, S_{t1}, S_{t2}) - S_{t2}``

    Preserves exact no-arbitrage dominance:
    ``Fixed-Strike Lookback Call >= European Call >= Asian Call``.
    """

    def __init__(
        self,
        *,
        qubits_per_step: int = 3,
        z_max: float = 3.5,
        epsilon: float = 0.01,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_step, (bool, np.bool_)) or not isinstance(
            qubits_per_step, (int, np.integer)
        ):
            raise ValidationError("qubits_per_step must be an integer in [2, 5].")
        self.qubits_per_step = int(qubits_per_step)
        if self.qubits_per_step < 2 or self.qubits_per_step > 5:
            raise ValidationError(f"qubits_per_step must be in [2, 5]; got {self.qubits_per_step}.")
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    def price(
        self,
        *,
        spot: float,
        strike: float | None = None,
        maturity: float,
        rate: float,
        sigma: float,
        option_type: Literal[
            "fixed_strike_call",
            "fixed_strike_put",
            "floating_strike_call",
            "floating_strike_put",
        ] = "fixed_strike_call",
    ) -> QuantumLookbackResult:
        """Price a discrete 2-step Lookback option via native {RY, CX} path encoding + IQAE."""
        from .rough_vol_iqae import black_scholes_price

        s0 = _validate_pos(spot, "spot")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        vol = _validate_pos(sigma, "sigma")
        valid_types = (
            "fixed_strike_call",
            "fixed_strike_put",
            "floating_strike_call",
            "floating_strike_put",
        )
        if option_type not in valid_types:
            raise ValidationError(f"option_type must be one of {valid_types}; got {option_type!r}.")
        if option_type in ("fixed_strike_call", "fixed_strike_put"):
            if strike is None:
                raise ValidationError(f"strike is required for {option_type!r}.")
            k = _validate_pos(strike, "strike")
        else:
            k = _validate_pos(strike, "strike") if strike is not None else s0

        dt = 0.5 * t
        n_step = 1 << self.qubits_per_step
        edges = np.linspace(-self.z_max, self.z_max, n_step + 1, dtype=np.float64)
        z_mid = 0.5 * (edges[:-1] + edges[1:])
        cdf = np.array([_norm_cdf(e) for e in edges], dtype=np.float64)
        p_step = np.maximum(np.diff(cdf), 0.0)
        p_step /= float(np.sum(p_step))

        drift = (r - 0.5 * vol * vol) * dt
        step_sd = vol * math.sqrt(dt)
        inc = np.exp(drift + step_sd * z_mid)  # shape (n_step,)

        # Joint 2-step independent Gaussian increments -> (n_step * n_step,)
        s1 = s0 * inc[:, None]  # (n_step, 1)
        s2 = s1 * inc[None, :]  # (n_step, n_step)
        s1_grid = np.broadcast_to(s1, (n_step, n_step)).reshape(-1)
        s2_grid = s2.reshape(-1)
        probs = np.outer(p_step, p_step).reshape(-1)
        probs /= float(np.sum(probs))

        path_max = np.maximum(s0, np.maximum(s1_grid, s2_grid))
        path_min = np.minimum(s0, np.minimum(s1_grid, s2_grid))

        if option_type == "fixed_strike_call":
            payoff = np.maximum(path_max - k, 0.0)
            euro_lb = float(black_scholes_price(s0, k, t, r, vol, "european_call"))
        elif option_type == "fixed_strike_put":
            payoff = np.maximum(k - path_min, 0.0)
            euro_lb = float(black_scholes_price(s0, k, t, r, vol, "european_put"))
        elif option_type == "floating_strike_call":
            payoff = np.maximum(s2_grid - path_min, 0.0)
            euro_lb = float(black_scholes_price(s0, s0, t, r, vol, "european_call"))
        else:
            payoff = np.maximum(path_max - s2_grid, 0.0)
            euro_lb = float(black_scholes_price(s0, s0, t, r, vol, "european_put"))

        disc = math.exp(-r * t)
        discrete_exact = float(disc * np.dot(probs, payoff))
        p_max = float(np.max(payoff))
        if p_max <= 1e-15:
            return QuantumLookbackResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                european_lower_bound=euro_lb,
                discrete_exact_price=discrete_exact,
                option_type=option_type,
                monitoring_steps=2,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=2 * self.qubits_per_step + 1,
            )

        pay_circ = build_payoff_circuit(probs, payoff / p_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        scale = disc * p_max
        return QuantumLookbackResult(
            price=float(scale * res.amplitude),
            price_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            european_lower_bound=euro_lb,
            discrete_exact_price=discrete_exact,
            option_type=option_type,
            monitoring_steps=2,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumRainbowResult:
    """Quantum IQAE pricing result for a correlated 2-asset Rainbow or Margrabe Exchange option."""

    price: float
    price_interval: tuple[float, float]
    discrete_exact_price: float
    margrabe_analytical_price: float | None
    option_type: str
    correlation: float
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumRainbowPricer:
    """Native {RY, CX} + IQAE pricer for correlated 2-asset Rainbow and Margrabe Exchange options.

    Encodes a Cholesky-correlated 2-asset risk-neutral log-normal terminal distribution
        Z_1 ~ N(0, 1),  Z_2 = rho * Z_1 + sqrt(1 - rho^2) * Z_perp
        S_T^{(i)} = S_0^{(i)} * exp((r - 0.5 * sigma_i^2) * T + sigma_i * sqrt(T) * Z_i)
    directly onto ``2 * qubits_per_asset`` qubits via native ``{RY, CX}`` Grover-Rudolph
    circuits and estimates the discounted non-linear extremum/spread payoff via IQAE:

    - ``best_of_call``: ``max(max(S_T^{(1)}, S_T^{(2)}) - K, 0)``
    - ``worst_of_call``: ``max(min(S_T^{(1)}, S_T^{(2)}) - K, 0)``
    - ``best_of_put``: ``max(K - max(S_T^{(1)}, S_T^{(2)}), 0)``
    - ``worst_of_put``: ``max(K - min(S_T^{(1)}, S_T^{(2)}), 0)``
    - ``exchange_call``: ``max(S_T^{(1)} - S_T^{(2)} - K, 0)`` (exact Margrabe 1978 formula at K =
    0)
    """

    def __init__(
        self,
        *,
        qubits_per_asset: int = 3,
        z_max: float = 3.5,
        epsilon: float = 0.01,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_asset, (bool, np.bool_)) or not isinstance(
            qubits_per_asset, (int, np.integer)
        ):
            raise ValidationError("qubits_per_asset must be an integer in [2, 5].")
        self.qubits_per_asset = int(qubits_per_asset)
        if self.qubits_per_asset < 2 or self.qubits_per_asset > 5:
            raise ValidationError(
                f"qubits_per_asset must be in [2, 5]; got {self.qubits_per_asset}."
            )
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    @staticmethod
    def margrabe_exchange_price(
        *,
        spot1: float,
        spot2: float,
        maturity: float,
        sigma1: float,
        sigma2: float,
        correlation: float,
    ) -> float:
        """Exact Margrabe (1978) closed-form price for exchange option max(S_T^(1) - S_T^(2), 0)."""
        sig_m = math.sqrt(
            max(sigma1 * sigma1 + sigma2 * sigma2 - 2.0 * correlation * sigma1 * sigma2, 1e-16)
        )
        sd = sig_m * math.sqrt(maturity)
        d1 = (math.log(spot1 / spot2) + 0.5 * sd * sd) / sd
        d2 = d1 - sd
        return float(spot1 * _norm_cdf(d1) - spot2 * _norm_cdf(d2))

    def price(
        self,
        *,
        spot1: float,
        spot2: float,
        strike: float = 0.0,
        maturity: float,
        rate: float,
        sigma1: float,
        sigma2: float,
        correlation: float = 0.5,
        option_type: Literal[
            "best_of_call",
            "worst_of_call",
            "best_of_put",
            "worst_of_put",
            "exchange_call",
        ] = "best_of_call",
    ) -> QuantumRainbowResult:
        """Price a correlated 2-asset Rainbow or Margrabe Exchange option via native {RY, CX} +
        IQAE.
        """
        s1_0 = _validate_pos(spot1, "spot1")
        s2_0 = _validate_pos(spot2, "spot2")
        k = _validate_finite(strike, "strike")
        if option_type != "exchange_call" and k <= 0.0:
            raise ValidationError("strike must be > 0 for Rainbow options.")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        v1 = _validate_pos(sigma1, "sigma1")
        v2 = _validate_pos(sigma2, "sigma2")
        rho = _validate_finite(correlation, "correlation")
        if rho <= -1.0 or rho >= 1.0:
            raise ValidationError(f"correlation must lie strictly in (-1, 1); got {rho}.")
        valid_types = (
            "best_of_call",
            "worst_of_call",
            "best_of_put",
            "worst_of_put",
            "exchange_call",
        )
        if option_type not in valid_types:
            raise ValidationError(f"option_type must be one of {valid_types}; got {option_type!r}.")

        n_bin = 1 << self.qubits_per_asset
        edges = np.linspace(-self.z_max, self.z_max, n_bin + 1, dtype=np.float64)
        z_mid = 0.5 * (edges[:-1] + edges[1:])
        cdf = np.array([_norm_cdf(e) for e in edges], dtype=np.float64)
        p_1d = np.maximum(np.diff(cdf), 0.0)
        p_1d /= float(np.sum(p_1d))

        z1 = z_mid[:, None]
        z_perp = z_mid[None, :]
        z2 = rho * z1 + math.sqrt(1.0 - rho * rho) * z_perp

        s1_t = s1_0 * np.exp(
            (r - 0.5 * v1 * v1) * t + v1 * math.sqrt(t) * np.broadcast_to(z1, (n_bin, n_bin))
        )
        s2_t = s2_0 * np.exp((r - 0.5 * v2 * v2) * t + v2 * math.sqrt(t) * z2)

        s1_flat = s1_t.reshape(-1)
        s2_flat = s2_t.reshape(-1)
        probs = np.outer(p_1d, p_1d).reshape(-1)
        probs /= float(np.sum(probs))

        if option_type == "best_of_call":
            payoff = np.maximum(np.maximum(s1_flat, s2_flat) - k, 0.0)
        elif option_type == "worst_of_call":
            payoff = np.maximum(np.minimum(s1_flat, s2_flat) - k, 0.0)
        elif option_type == "best_of_put":
            payoff = np.maximum(k - np.maximum(s1_flat, s2_flat), 0.0)
        elif option_type == "worst_of_put":
            payoff = np.maximum(k - np.minimum(s1_flat, s2_flat), 0.0)
        else:
            payoff = np.maximum(s1_flat - s2_flat - k, 0.0)

        margrabe_ref = (
            self.margrabe_exchange_price(
                spot1=s1_0, spot2=s2_0, maturity=t, sigma1=v1, sigma2=v2, correlation=rho
            )
            if (option_type == "exchange_call" and abs(k) <= 1e-15)
            else None
        )

        disc = math.exp(-r * t)
        discrete_exact = float(disc * np.dot(probs, payoff))
        p_max = float(np.max(payoff))
        if p_max <= 1e-15:
            return QuantumRainbowResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                discrete_exact_price=discrete_exact,
                margrabe_analytical_price=margrabe_ref,
                option_type=option_type,
                correlation=rho,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=2 * self.qubits_per_asset + 1,
            )

        pay_circ = build_payoff_circuit(probs, payoff / p_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        scale = disc * p_max
        return QuantumRainbowResult(
            price=float(scale * res.amplitude),
            price_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            discrete_exact_price=discrete_exact,
            margrabe_analytical_price=margrabe_ref,
            option_type=option_type,
            correlation=rho,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumAutocallableResult:
    """Quantum IQAE pricing result for a 2-period Autocallable (Snowball) structured note."""

    price: float
    price_interval: tuple[float, float]
    discrete_exact_price: float
    autocall_probability: float
    knock_in_probability: float
    monitoring_steps: int
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumAutocallablePricer:
    """Native {RY, CX} + IQAE pricer for 2-period Autocallable (Snowball) structured notes.

    Encodes the joint 2-step risk-neutral GBM path ``(S_{t1}, S_{t2})`` directly onto
    ``2 * qubits_per_step`` qubits via native ``{RY, CX}`` Grover-Rudolph circuits and
    estimates the path-dependent present-value payoff via IQAE:

    1. Early knock-out at ``t1 = T/2`` if ``S_{t1} >= B_KO``: pays ``N * (1 + c * t1) * exp(-r *
    t1)``.
    2. Maturity full-coupon if never knocked out and ``min(S_{t1}, S_{t2}) > B_KI`` (or ``S_{t2}
    >= B_KO``):
       pays ``N * (1 + c * T) * exp(-r * T)``.
    3. Knock-in downside participation otherwise: pays ``N * min(S_{t2} / S_0, 1.0) * exp(-r * T)``.
    """

    def __init__(
        self,
        *,
        qubits_per_step: int = 3,
        z_max: float = 3.5,
        epsilon: float = 0.01,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_step, (bool, np.bool_)) or not isinstance(
            qubits_per_step, (int, np.integer)
        ):
            raise ValidationError("qubits_per_step must be an integer in [2, 5].")
        self.qubits_per_step = int(qubits_per_step)
        if self.qubits_per_step < 2 or self.qubits_per_step > 5:
            raise ValidationError(f"qubits_per_step must be in [2, 5]; got {self.qubits_per_step}.")
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    def price(
        self,
        *,
        spot: float,
        knock_out_barrier: float,
        knock_in_barrier: float,
        coupon_rate: float,
        maturity: float,
        rate: float,
        sigma: float,
        notional: float = 100.0,
    ) -> QuantumAutocallableResult:
        """Price a 2-period Autocallable Snowball note via native {RY, CX} path encoding + IQAE."""
        s0 = _validate_pos(spot, "spot")
        b_ko = _validate_pos(knock_out_barrier, "knock_out_barrier")
        b_ki = _validate_pos(knock_in_barrier, "knock_in_barrier")
        if b_ki >= b_ko:
            raise ValidationError(
                f"knock_in_barrier ({b_ki}) must be strictly less than knock_out_barrier ({b_ko})."
            )
        cpn = _validate_finite(coupon_rate, "coupon_rate")
        if cpn < 0.0:
            raise ValidationError("coupon_rate must be >= 0.")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        vol = _validate_pos(sigma, "sigma")
        notl = _validate_pos(notional, "notional")

        dt = 0.5 * t
        n_step = 1 << self.qubits_per_step
        edges = np.linspace(-self.z_max, self.z_max, n_step + 1, dtype=np.float64)
        z_mid = 0.5 * (edges[:-1] + edges[1:])
        cdf = np.array([_norm_cdf(e) for e in edges], dtype=np.float64)
        p_step = np.maximum(np.diff(cdf), 0.0)
        p_step /= float(np.sum(p_step))

        drift = (r - 0.5 * vol * vol) * dt
        step_sd = vol * math.sqrt(dt)
        inc = np.exp(drift + step_sd * z_mid)

        s1 = s0 * inc[:, None]
        s2 = s1 * inc[None, :]
        s1_grid = np.broadcast_to(s1, (n_step, n_step)).reshape(-1)
        s2_grid = s2.reshape(-1)
        probs = np.outer(p_step, p_step).reshape(-1)
        probs /= float(np.sum(probs))

        ko_t1 = s1_grid >= b_ko
        ko_t2 = (~ko_t1) & (s2_grid >= b_ko)
        ki_hit = (~ko_t1) & (~ko_t2) & (np.minimum(s1_grid, s2_grid) <= b_ki)
        safe_mat = (~ko_t1) & (~ko_t2) & (~ki_hit)

        disc1 = math.exp(-r * dt)
        disc2 = math.exp(-r * t)
        pv = np.zeros_like(s1_grid)
        pv[ko_t1] = notl * (1.0 + cpn * dt) * disc1
        pv[ko_t2 | safe_mat] = notl * (1.0 + cpn * t) * disc2
        pv[ki_hit] = notl * np.minimum(s2_grid[ki_hit] / s0, 1.0) * disc2

        discrete_exact = float(np.dot(probs, pv))
        autocall_prob = float(np.sum(probs[ko_t1 | ko_t2]))
        knock_in_prob = float(np.sum(probs[ki_hit]))

        pv_max = float(np.max(pv))
        pay_circ = build_payoff_circuit(probs, pv / pv_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        return QuantumAutocallableResult(
            price=float(pv_max * res.amplitude),
            price_interval=(
                float(pv_max * res.confidence_interval[0]),
                float(pv_max * res.confidence_interval[1]),
            ),
            discrete_exact_price=discrete_exact,
            autocall_probability=autocall_prob,
            knock_in_probability=knock_in_prob,
            monitoring_steps=2,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumHestonResult:
    """Quantum IQAE pricing result for a Heston (1993) Stochastic Volatility European option."""

    price: float
    price_interval: tuple[float, float]
    heston_analytical_price: float
    option_type: str
    feller_ratio: float
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumHestonPricer:
    """Native {RY, CX} + IQAE pricer for Heston (1993) Stochastic Volatility options.

    Evaluates the exact Albrecher et al. (2007) Little-Heston-Trap characteristic function
    of log(S_T), reconstructs the exact skewed/fat-tailed Heston terminal density via the
    Fang-Oosterlee (SIAM J. Sci. Comput., 2008) Fourier-cosine (COS) expansion, encodes it
    directly onto ``num_qubits`` via native ``{RY, CX}`` Grover-Rudolph circuits, and
    estimates the discounted option payoff via IQAE with an exact Gil-Pelaez Heston benchmark.
    """

    def __init__(
        self,
        *,
        num_qubits: int = 6,
        cos_terms: int = 64,
        epsilon: float = 0.008,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(num_qubits, (bool, np.bool_)) or not isinstance(
            num_qubits, (int, np.integer)
        ):
            raise ValidationError("num_qubits must be an integer in [3, 10].")
        self.num_qubits = int(num_qubits)
        if self.num_qubits < 3 or self.num_qubits > 10:
            raise ValidationError(f"num_qubits must be in [3, 10]; got {self.num_qubits}.")
        self.cos_terms = int(cos_terms)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    @staticmethod
    def _heston_cf(
        u: np.ndarray | complex,
        *,
        spot: float,
        maturity: float,
        rate: float,
        v0: float,
        kappa: float,
        theta: float,
        xi: float,
        rho: float,
    ) -> np.ndarray | complex:
        """Branch-cut-free Albrecher et al. (2007) Little-Heston-Trap characteristic function of
        log(S_T).
        """
        iu = 1.0j * u
        b = kappa - rho * xi * iu
        d = np.sqrt(b * b + (xi * xi) * (iu + u * u))
        g = (b - d) / (b + d)
        exp_mdt = np.exp(-d * maturity)
        c_term = iu * rate * maturity + (kappa * theta / (xi * xi)) * (
            (b - d) * maturity - 2.0 * np.log((1.0 - g * exp_mdt) / (1.0 - g))
        )
        d_term = ((b - d) / (xi * xi)) * ((1.0 - exp_mdt) / (1.0 - g * exp_mdt))
        return np.exp(c_term + d_term * v0 + iu * math.log(spot))

    @classmethod
    def heston_analytical(
        cls,
        *,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        v0: float,
        kappa: float,
        theta: float,
        xi: float,
        rho: float,
        option_type: Literal["european_call", "european_put"] = "european_call",
        u_max: float = 120.0,
        n_quad: int = 512,
    ) -> float:
        """Exact Heston (1993) semi-analytical price via Gil-Pelaez Fourier inversion."""
        if not isinstance(option_type, str) or option_type not in (
            "european_call",
            "european_put",
        ):
            raise ValidationError(
                f"option_type must be 'european_call' or 'european_put'; got {option_type!r}."
            )
        # Gauss-Legendre quadrature on [0, u_max]
        nodes, weights = np.polynomial.legendre.leggauss(n_quad)
        u = 0.5 * u_max * (nodes + 1.0)
        w = 0.5 * u_max * weights

        phi_u = cls._heston_cf(
            u,
            spot=spot,
            maturity=maturity,
            rate=rate,
            v0=v0,
            kappa=kappa,
            theta=theta,
            xi=xi,
            rho=rho,
        )
        phi_u_mi = cls._heston_cf(
            u - 1.0j,
            spot=spot,
            maturity=maturity,
            rate=rate,
            v0=v0,
            kappa=kappa,
            theta=theta,
            xi=xi,
            rho=rho,
        )
        phi_mi = complex(
            cls._heston_cf(
                -1.0j,
                spot=spot,
                maturity=maturity,
                rate=rate,
                v0=v0,
                kappa=kappa,
                theta=theta,
                xi=xi,
                rho=rho,
            )
        )
        e_logk = np.exp(-1.0j * u * math.log(strike))
        p1 = 0.5 + (1.0 / math.pi) * float(
            np.sum(w * np.real(e_logk * phi_u_mi / (1.0j * u * phi_mi)))
        )
        p2 = 0.5 + (1.0 / math.pi) * float(np.sum(w * np.real(e_logk * phi_u / (1.0j * u))))
        call_val = float(spot * p1 - strike * math.exp(-rate * maturity) * p2)
        if option_type == "european_call":
            return max(call_val, 0.0)
        return max(call_val - spot + strike * math.exp(-rate * maturity), 0.0)

    def price(
        self,
        *,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        v0: float,
        kappa: float,
        theta: float,
        xi: float,
        rho: float,
        option_type: Literal["european_call", "european_put"] = "european_call",
    ) -> QuantumHestonResult:
        """Price a Heston Stochastic Volatility option via COS density + native {RY, CX} + IQAE."""
        s0 = _validate_pos(spot, "spot")
        k = _validate_pos(strike, "strike")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        v0_v = _validate_pos(v0, "v0")
        kap = _validate_pos(kappa, "kappa")
        th = _validate_pos(theta, "theta")
        xi_v = _validate_pos(xi, "xi")
        rho_v = _validate_finite(rho, "rho")
        if rho_v <= -1.0 or rho_v >= 1.0:
            raise ValidationError(f"rho must lie strictly in (-1, 1); got {rho_v}.")
        if option_type not in ("european_call", "european_put"):
            raise ValidationError(
                f"option_type must be 'european_call' or 'european_put'; got {option_type!r}."
            )

        # Fang-Oosterlee (2008) cumulant truncation range [a, b] for log(S_T)
        kt = kap * t
        xi2 = xi_v * xi_v
        if kt < 1e-3:
            # Stable Taylor expansion as kappa * T -> 0 to avoid 0/0 cancellation
            c1 = (
                math.log(s0)
                + r * t
                - 0.5 * v0_v * t
                - 0.25 * (th - v0_v) * kt * t * (1.0 - kt / 3.0 + (kt * kt) / 12.0)
            )
            c2_0 = v0_v * t * (1.0 - 0.5 * rho_v * xi_v * t + (xi2 * t * t) / 12.0)
            c2_1 = (kt * t / 48.0) * (
                24.0 * (th - v0_v)
                + 8.0 * rho_v * xi_v * t * (2.0 * v0_v - th)
                + xi2 * t * t * (th - 4.0 * v0_v)
            )
            c2_2 = (kt * kt * t / 240.0) * (
                40.0 * (v0_v - th)
                + 10.0 * rho_v * xi_v * t * (2.0 * th - 3.0 * v0_v)
                + xi2 * t * t * (11.0 * v0_v - 4.0 * th)
            )
            c2 = c2_0 + c2_1 + c2_2
        else:
            ek = math.exp(-kt)
            c1 = math.log(s0) + r * t + (1.0 - ek) * (th - v0_v) / (2.0 * kap) - 0.5 * th * t
            c2 = (1.0 / (8.0 * kap**3)) * (
                xi_v * t * kap * ek * (v0_v - th) * (8.0 * kap * rho_v - 4.0 * xi_v)
                + kap * rho_v * xi_v * (1.0 - ek) * (16.0 * th - 8.0 * v0_v)
                + 2.0 * th * kap * t * (-4.0 * kap * rho_v * xi_v + xi2 + 4.0 * kap * kap)
                + xi2 * ((th - 2.0 * v0_v) * ek * ek + th * (4.0 * ek - 5.0) + 2.0 * v0_v)
                + 8.0 * kap * kap * (v0_v - th) * (1.0 - ek)
            )
        sd_est = math.sqrt(max(abs(c2), max(v0_v, th) * t, 1e-6))
        a_lo = c1 - 5.0 * sd_est
        b_hi = c1 + 5.0 * sd_est
        span = b_hi - a_lo

        n_bins = 1 << self.num_qubits
        edges = np.linspace(a_lo, b_hi, n_bins + 1, dtype=np.float64)
        x_mid = 0.5 * (edges[:-1] + edges[1:])
        dx = span / float(n_bins)

        # Exact COS Fourier-cosine density expansion on bin midpoints
        k_idx = np.arange(self.cos_terms, dtype=np.float64)
        u_k = k_idx * math.pi / span
        phi_k = self._heston_cf(
            u_k, spot=s0, maturity=t, rate=r, v0=v0_v, kappa=kap, theta=th, xi=xi_v, rho=rho_v
        )
        f_k = (2.0 / span) * np.real(phi_k * np.exp(-1.0j * u_k * a_lo))
        f_k[0] *= 0.5
        cos_mat = np.cos(np.outer(x_mid - a_lo, u_k))
        density = np.maximum(cos_mat @ f_k, 0.0)
        probs = density * dx
        probs /= float(np.sum(probs))

        s_t = np.exp(x_mid)
        payoff = (
            np.maximum(s_t - k, 0.0) if option_type == "european_call" else np.maximum(k - s_t, 0.0)
        )
        disc = math.exp(-r * t)
        p_max = float(np.max(payoff))
        heston_ref = self.heston_analytical(
            spot=s0,
            strike=k,
            maturity=t,
            rate=r,
            v0=v0_v,
            kappa=kap,
            theta=th,
            xi=xi_v,
            rho=rho_v,
            option_type=option_type,
        )
        feller = float((2.0 * kap * th) / (xi_v * xi_v))

        if p_max <= 1e-15:
            return QuantumHestonResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                heston_analytical_price=heston_ref,
                option_type=option_type,
                feller_ratio=feller,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=self.num_qubits + 1,
            )

        pay_circ = build_payoff_circuit(probs, payoff / p_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        scale = disc * p_max
        return QuantumHestonResult(
            price=float(scale * res.amplitude),
            price_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            heston_analytical_price=heston_ref,
            option_type=option_type,
            feller_ratio=feller,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumCreditCVAResult:
    """Quantum IQAE result for Unilateral Counterparty Credit Valuation Adjustment (CVA) & WWR."""

    cva: float
    cva_interval: tuple[float, float]
    discrete_exact_cva: float
    independent_analytical_cva: float
    default_probability: float
    wrong_way_correlation: float
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumCreditCVAPricer:
    """Native {RY, CX} + IQAE pricer for Unilateral Counterparty CVA with Wrong-Way Risk (WWR).

    Encodes a Cholesky-correlated 2-register joint risk-neutral market/credit factor model:
        Z_S ~ N(0, 1)  (underlying log-return factor, S_T = S_0 exp((r - 0.5 sigma^2)T + sigma
        sqrt(T) Z_S))
        Y   = rho_WWR * Z_S + sqrt(1 - rho_WWR^2) * Z_perp   (Vasicek creditworthiness latent
        factor)
        Default event: Y <= Phi^{-1}(PD)
        CVA = exp(-r T) * (1 - R) * E^Q[ E_T * 1_{Y <= Phi^{-1}(PD)} ]
    directly onto ``2 * qubits_per_factor`` qubits via native ``{RY, CX}`` Grover-Rudolph
    state preparation + controlled payoff rotation and estimates CVA via IQAE.

    For a Call option, ``rho_WWR < 0`` produces Wrong-Way Risk (higher default likelihood
    precisely when exposure ``max(S_T - K, 0)`` is large -> CVA > independent CVA), while
    ``rho_WWR == 0`` matches the exact analytical benchmark ``(1 - R) * PD * C_BS``.
    """

    def __init__(
        self,
        *,
        qubits_per_factor: int = 3,
        z_max: float = 3.5,
        epsilon: float = 0.01,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_factor, (bool, np.bool_)) or not isinstance(
            qubits_per_factor, (int, np.integer)
        ):
            raise ValidationError("qubits_per_factor must be an integer in [2, 5].")
        self.qubits_per_factor = int(qubits_per_factor)
        if self.qubits_per_factor < 2 or self.qubits_per_factor > 5:
            raise ValidationError(
                f"qubits_per_factor must be in [2, 5]; got {self.qubits_per_factor}."
            )
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    @staticmethod
    def _norm_ppf(p: float) -> float:
        """Exact standard normal inverse CDF via 64-iteration bisection on _norm_cdf."""
        lo, hi = -8.5, 8.5
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if _norm_cdf(mid) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def price(
        self,
        *,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        sigma: float,
        default_probability: float,
        recovery_rate: float = 0.4,
        wrong_way_correlation: float = 0.0,
        option_type: Literal["european_call", "european_put"] = "european_call",
    ) -> QuantumCreditCVAResult:
        """Estimate Unilateral CVA with Wrong-Way Risk via native {RY, CX} + IQAE."""
        from .rough_vol_iqae import black_scholes_price

        s0 = _validate_pos(spot, "spot")
        k = _validate_pos(strike, "strike")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        vol = _validate_pos(sigma, "sigma")
        pd = _validate_finite(default_probability, "default_probability")
        if pd <= 0.0 or pd >= 1.0:
            raise ValidationError(f"default_probability must lie strictly in (0, 1); got {pd}.")
        rec = _validate_finite(recovery_rate, "recovery_rate")
        if rec < 0.0 or rec >= 1.0:
            raise ValidationError(f"recovery_rate must lie in [0, 1); got {rec}.")
        rho = _validate_finite(wrong_way_correlation, "wrong_way_correlation")
        if rho <= -1.0 or rho >= 1.0:
            raise ValidationError(f"wrong_way_correlation must lie strictly in (-1, 1); got {rho}.")
        if option_type not in ("european_call", "european_put"):
            raise ValidationError(
                f"option_type must be 'european_call' or 'european_put'; got {option_type!r}."
            )

        lgd = 1.0 - rec
        bs_val = float(black_scholes_price(s0, k, t, r, vol, option_type))
        indep_cva = float(lgd * pd * bs_val)

        n_bin = 1 << self.qubits_per_factor
        edges = np.linspace(-self.z_max, self.z_max, n_bin + 1, dtype=np.float64)
        z_mid = 0.5 * (edges[:-1] + edges[1:])
        cdf = np.array([_norm_cdf(e) for e in edges], dtype=np.float64)
        p_1d = np.maximum(np.diff(cdf), 0.0)
        p_1d /= float(np.sum(p_1d))

        z_s = z_mid[:, None]
        z_perp = z_mid[None, :]
        y_latent = rho * z_s + math.sqrt(1.0 - rho * rho) * z_perp
        default_thresh = self._norm_ppf(pd)
        default_ind = (y_latent <= default_thresh).astype(np.float64)

        s_t = s0 * np.exp(
            (r - 0.5 * vol * vol) * t + vol * math.sqrt(t) * np.broadcast_to(z_s, (n_bin, n_bin))
        )
        exposure = (
            np.maximum(s_t - k, 0.0) if option_type == "european_call" else np.maximum(k - s_t, 0.0)
        )
        payoff = (lgd * exposure * default_ind).reshape(-1)
        probs = np.outer(p_1d, p_1d).reshape(-1)
        probs /= float(np.sum(probs))

        disc = math.exp(-r * t)
        discrete_exact = float(disc * np.dot(probs, payoff))
        p_max = float(np.max(payoff))
        if p_max <= 1e-15:
            return QuantumCreditCVAResult(
                cva=0.0,
                cva_interval=(0.0, 0.0),
                discrete_exact_cva=discrete_exact,
                independent_analytical_cva=indep_cva,
                default_probability=pd,
                wrong_way_correlation=rho,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=2 * self.qubits_per_factor + 1,
            )

        pay_circ = build_payoff_circuit(probs, payoff / p_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        scale = disc * p_max
        return QuantumCreditCVAResult(
            cva=float(scale * res.amplitude),
            cva_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            discrete_exact_cva=discrete_exact,
            independent_analytical_cva=indep_cva,
            default_probability=pd,
            wrong_way_correlation=rho,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumSABRResult:
    """Quantum IQAE pricing result for a SABR Stochastic Volatility Caplet / Floorlet / Swaption."""

    price: float
    price_interval: tuple[float, float]
    sabr_implied_vol: float
    black76_analytical_price: float
    discrete_exact_price: float
    option_type: str
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumSABRPricer:
    """Native {RY, CX} + IQAE pricer for SABR (Hagan et al., 2002) Stochastic Volatility
    Interest-Rate Options.

    Evaluates the exact Hagan-Kumar-Lesniewski-Woodward (2002) SABR implied volatility
    smile sigma_SABR(K), reconstructs the arbitrage-free risk-neutral terminal forward-rate
    density via Breeden-Litzenberger differentiation of the Black-76 SABR call surface
        P(F_T <= K) = 1 + exp(r T) * dC_SABR(K)/dK,
    encodes this full skewed/heavy-tailed smile distribution directly onto ``num_qubits``
    via native ``{RY, CX}`` Grover-Rudolph circuits, and estimates the discounted Caplet or
    Floorlet price via Iterative Quantum Amplitude Estimation (IQAE).
    """

    def __init__(
        self,
        *,
        num_qubits: int = 6,
        epsilon: float = 0.008,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(num_qubits, (bool, np.bool_)) or not isinstance(
            num_qubits, (int, np.integer)
        ):
            raise ValidationError("num_qubits must be an integer in [3, 10].")
        self.num_qubits = int(num_qubits)
        if self.num_qubits < 3 or self.num_qubits > 10:
            raise ValidationError(f"num_qubits must be in [3, 10]; got {self.num_qubits}.")
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    @staticmethod
    def sabr_implied_vol(
        *,
        forward: float,
        strike: float,
        maturity: float,
        alpha: float,
        beta: float,
        rho: float,
        nu: float,
    ) -> float:
        """Exact Hagan et al. (2002) SABR Black-76 lognormal implied volatility."""
        f0 = float(forward)
        k = float(strike)
        t = float(maturity)
        alpha = float(alpha)
        beta = float(beta)
        rho = float(rho)
        nu = float(nu)
        if not all(math.isfinite(x) for x in (f0, k, t, alpha, beta, rho, nu)):
            raise ValidationError("All SABR inputs must be finite real numbers.")
        if f0 <= 0.0 or k <= 0.0 or t <= 0.0 or alpha <= 0.0:
            raise ValidationError("forward, strike, maturity, and alpha must be strictly positive.")
        if not (0.0 <= beta <= 1.0):
            raise ValidationError("SABR beta must satisfy 0.0 <= beta <= 1.0.")
        if nu < 0.0:
            raise ValidationError("SABR nu must be non-negative.")
        if not (-1.0 < rho < 1.0):
            raise ValidationError("SABR rho must satisfy -1.0 < rho < 1.0.")
        one_m_b = 1.0 - beta

        def _positive_hagan_corr(x: float) -> float:
            if x >= -0.5:
                return 1.0 + x
            return max(0.5 * math.exp(max(2.0 * (x + 0.5), -700.0)), 1e-12)

        if abs(f0 - k) <= 1e-10 * max(f0, 1.0):
            f_pow = f0**one_m_b
            corr_arg = (
                (one_m_b * one_m_b * alpha * alpha) / (24.0 * f_pow * f_pow)
                + (rho * beta * nu * alpha) / (4.0 * f_pow)
                + ((2.0 - 3.0 * rho * rho) * nu * nu) / 24.0
            ) * t
            return float((alpha / f_pow) * _positive_hagan_corr(corr_arg))

        fk = f0 * k
        fk_half = fk ** (0.5 * one_m_b)
        log_fk = math.log(f0 / k)
        log_fk2 = log_fk * log_fk
        z = (nu / alpha) * fk_half * log_fk
        if abs(z) < 1e-8:
            z_over_x = 1.0 - 0.5 * rho * z + ((2.0 - 3.0 * rho * rho) / 12.0) * z * z
        else:
            rad = math.hypot(z - rho, math.sqrt(max(1.0 - rho * rho, 0.0)))
            if z < rho:
                x_z = math.log((1.0 + rho) / (rad - z + rho))
            else:
                x_z = math.log((rad + z - rho) / (1.0 - rho))
            z_over_x = z / x_z
        denom = fk_half * (
            1.0 + (one_m_b * one_m_b / 24.0) * log_fk2 + ((one_m_b**4) / 1920.0) * log_fk2 * log_fk2
        )
        corr_arg = (
            (one_m_b * one_m_b * alpha * alpha) / (24.0 * fk_half * fk_half)
            + (rho * beta * nu * alpha) / (4.0 * fk_half)
            + ((2.0 - 3.0 * rho * rho) * nu * nu) / 24.0
        ) * t
        return float((alpha / denom) * z_over_x * _positive_hagan_corr(corr_arg))

    @staticmethod
    def black76_price(
        *,
        forward: float,
        strike: float,
        maturity: float,
        rate: float,
        sigma: float,
        option_type: Literal["caplet", "floorlet"] = "caplet",
    ) -> float:
        """Exact Black-76 discounted price for a forward-rate Caplet or Floorlet."""
        if not isinstance(option_type, str) or option_type not in ("caplet", "floorlet"):
            raise ValidationError(
                f"option_type must be 'caplet' or 'floorlet'; got {option_type!r}."
            )
        disc = math.exp(-rate * maturity)
        if sigma <= 1e-15 or maturity <= 0.0:
            intrinsic = (
                max(forward - strike, 0.0)
                if option_type == "caplet"
                else max(strike - forward, 0.0)
            )
            return float(disc * intrinsic)
        sd = sigma * math.sqrt(maturity)
        d1 = (math.log(forward / strike) + 0.5 * sd * sd) / sd
        d2 = d1 - sd
        call_val = disc * (forward * _norm_cdf(d1) - strike * _norm_cdf(d2))
        if option_type == "caplet":
            return float(max(call_val, 0.0))
        return float(max(call_val - disc * (forward - strike), 0.0))

    def price(
        self,
        *,
        forward: float,
        strike: float,
        maturity: float,
        rate: float,
        alpha: float,
        beta: float = 0.5,
        rho: float = -0.3,
        nu: float = 0.4,
        option_type: Literal["caplet", "floorlet"] = "caplet",
    ) -> QuantumSABRResult:
        """Price a SABR Caplet or Floorlet via Breeden-Litzenberger smile density + native {RY,
        CX} + IQAE.
        """
        f0 = _validate_pos(forward, "forward")
        k = _validate_pos(strike, "strike")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        a0 = _validate_pos(alpha, "alpha")
        b_val = _validate_finite(beta, "beta")
        if b_val < 0.0 or b_val > 1.0:
            raise ValidationError(f"beta must lie in [0, 1]; got {b_val}.")
        rho_v = _validate_finite(rho, "rho")
        if rho_v <= -1.0 or rho_v >= 1.0:
            raise ValidationError(f"rho must lie strictly in (-1, 1); got {rho_v}.")
        nu_v = _validate_finite(nu, "nu")
        if nu_v < 0.0:
            raise ValidationError(f"nu must be >= 0; got {nu_v}.")
        if option_type not in ("caplet", "floorlet"):
            raise ValidationError(
                f"option_type must be 'caplet' or 'floorlet'; got {option_type!r}."
            )

        iv_k = self.sabr_implied_vol(
            forward=f0, strike=k, maturity=t, alpha=a0, beta=b_val, rho=rho_v, nu=nu_v
        )
        b76_ref = self.black76_price(
            forward=f0, strike=k, maturity=t, rate=r, sigma=iv_k, option_type=option_type
        )
        iv_atm = self.sabr_implied_vol(
            forward=f0, strike=f0, maturity=t, alpha=a0, beta=b_val, rho=rho_v, nu=nu_v
        )
        sd_atm = max(iv_atm * math.sqrt(t), 1e-3)

        # Grid edges centered around f0: normal-scale for low-beta (Normal SABR),
        # log-spaced (geomspace) for high-beta (Lognormal SABR)
        n_bins = 1 << self.num_qubits
        if b_val < 0.5:
            normal_sd = max(
                a0 * (f0**b_val) * math.sqrt(t),
                iv_atm * f0 * math.sqrt(t),
                1e-4 * f0,
            )
            k_lo = max(1e-6, 0.05 * f0, f0 - 4.5 * normal_sd)
            k_hi = f0 + 4.5 * normal_sd
            if k_hi <= k_lo:
                k_hi = k_lo + max(1e-4 * f0, 1e-6)
            edges = np.linspace(k_lo, k_hi, n_bins + 1, dtype=np.float64)
        else:
            k_lo = max(f0 * math.exp(-4.5 * sd_atm), f0 * 1e-3, 1e-6)
            k_hi = f0 * math.exp(4.5 * sd_atm)
            edges = np.geomspace(k_lo, k_hi, n_bins + 1, dtype=np.float64)
        f_mid = 0.5 * (edges[:-1] + edges[1:])
        disc = math.exp(-r * t)

        # Breeden-Litzenberger CDF at each bin edge: F(K) = 1 + exp(rT) * dC_SABR(K)/dK
        cdf_edges = np.empty(n_bins + 1, dtype=np.float64)
        for i, ke in enumerate(edges):
            if i == 0:
                local_dk = float(edges[1] - edges[0])
            elif i == n_bins:
                local_dk = float(edges[n_bins] - edges[n_bins - 1])
            else:
                local_dk = float(min(edges[i] - edges[i - 1], edges[i + 1] - edges[i]))
            eps_k = min(max(1e-4 * local_dk, 1e-8), 0.25 * float(ke))
            kp = float(ke) + eps_k
            km = max(float(ke) - eps_k, 1e-9)
            iv_p = self.sabr_implied_vol(
                forward=f0, strike=kp, maturity=t, alpha=a0, beta=b_val, rho=rho_v, nu=nu_v
            )
            iv_m = self.sabr_implied_vol(
                forward=f0, strike=km, maturity=t, alpha=a0, beta=b_val, rho=rho_v, nu=nu_v
            )
            cp = self.black76_price(
                forward=f0, strike=kp, maturity=t, rate=r, sigma=iv_p, option_type="caplet"
            )
            cm = self.black76_price(
                forward=f0, strike=km, maturity=t, rate=r, sigma=iv_m, option_type="caplet"
            )
            slope = (cp - cm) / (kp - km)
            cdf_edges[i] = float(np.clip(1.0 + (slope / disc), 0.0, 1.0))

        # Enforce monotonicity outward from ATM (f0) so extreme-wing Hagan saturation
        # can never corrupt the interior CDF, then absorb tail masses into boundary bins
        atm_idx = int(np.argmin(np.abs(edges - f0)))
        for i in range(atm_idx - 1, -1, -1):
            if cdf_edges[i] > cdf_edges[i + 1]:
                cdf_edges[i] = cdf_edges[i + 1]
        for i in range(atm_idx + 1, n_bins + 1):
            if cdf_edges[i] < cdf_edges[i - 1]:
                cdf_edges[i] = cdf_edges[i - 1]
        probs = np.maximum(np.diff(cdf_edges), 0.0)
        probs[0] += max(float(cdf_edges[0]), 0.0)
        probs[-1] += max(1.0 - float(cdf_edges[-1]), 0.0)
        p_sum = float(np.sum(probs))
        if p_sum <= 1e-15:
            probs = np.full(n_bins, 1.0 / float(n_bins), dtype=np.float64)
        else:
            probs /= p_sum

        # Enforce discrete forward martingale E[F] = f0 so caplet-floorlet parity holds
        mean_f = float(np.dot(probs, f_mid))
        if mean_f > 1e-15:
            f_mid = f_mid * (f0 / mean_f)

        payoff = (
            np.maximum(f_mid - k, 0.0) if option_type == "caplet" else np.maximum(k - f_mid, 0.0)
        )
        discrete_exact = float(disc * np.dot(probs, payoff))
        p_max = float(np.max(payoff))
        if p_max <= 1e-15:
            return QuantumSABRResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                sabr_implied_vol=iv_k,
                black76_analytical_price=b76_ref,
                discrete_exact_price=discrete_exact,
                option_type=option_type,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=self.num_qubits + 1,
            )

        pay_circ = build_payoff_circuit(probs, payoff / p_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        scale = disc * p_max
        return QuantumSABRResult(
            price=float(scale * res.amplitude),
            price_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            sabr_implied_vol=iv_k,
            black76_analytical_price=b76_ref,
            discrete_exact_price=discrete_exact,
            option_type=option_type,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumBermudanResult:
    """Quantum IQAE pricing result for a 2-exercise-date Bermudan early-exercise option."""

    price: float
    price_interval: tuple[float, float]
    european_price: float
    early_exercise_premium: float
    early_exercise_probability: float
    discrete_exact_price: float
    option_type: str
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumBermudanPricer:
    """Native {RY, CX} + IQAE pricer for 2-exercise-date Bermudan early-exercise options.

    Encodes the joint 2-step risk-neutral GBM path ``(S_{t1}, S_{t2})`` directly onto
    ``2 * qubits_per_step`` qubits via native ``{RY, CX}`` Grover-Rudolph circuits,
    evaluates the exact dynamic-programming optimal stopping boundary at ``t1 = T/2``:
        exercise at t1  <=>  intrinsic(S_{t1}) > exp(-r dt) E^Q[intrinsic(S_{t2}) | S_{t1}],
    and estimates the discounted optimal-stopping present value via IQAE.

    Strictly satisfies Merton's (1973) no-arbitrage theorems:
    - Bermudan Put >= European Put (positive early-exercise premium when r > 0)
    - Bermudan Call == European Call (early_exercise_probability == 0 for non-dividend stock, r >=
    0)
    """

    def __init__(
        self,
        *,
        qubits_per_step: int = 3,
        z_max: float = 3.5,
        epsilon: float = 0.01,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_step, (bool, np.bool_)) or not isinstance(
            qubits_per_step, (int, np.integer)
        ):
            raise ValidationError("qubits_per_step must be an integer in [2, 5].")
        self.qubits_per_step = int(qubits_per_step)
        if self.qubits_per_step < 2 or self.qubits_per_step > 5:
            raise ValidationError(f"qubits_per_step must be in [2, 5]; got {self.qubits_per_step}.")
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    def price(
        self,
        *,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        sigma: float,
        option_type: Literal["bermudan_put", "bermudan_call"] = "bermudan_put",
    ) -> QuantumBermudanResult:
        """Price a 2-exercise-date Bermudan Put or Call via optimal stopping + native {RY, CX} +
        IQAE.
        """
        from .rough_vol_iqae import black_scholes_price

        s0 = _validate_pos(spot, "spot")
        k = _validate_pos(strike, "strike")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        vol = _validate_pos(sigma, "sigma")
        if option_type not in ("bermudan_put", "bermudan_call"):
            raise ValidationError(
                f"option_type must be 'bermudan_put' or 'bermudan_call'; got {option_type!r}."
            )

        dt = 0.5 * t
        n_step = 1 << self.qubits_per_step
        edges = np.linspace(-self.z_max, self.z_max, n_step + 1, dtype=np.float64)
        z_mid = 0.5 * (edges[:-1] + edges[1:])
        cdf = np.array([_norm_cdf(e) for e in edges], dtype=np.float64)
        p_step = np.maximum(np.diff(cdf), 0.0)
        p_step /= float(np.sum(p_step))

        drift = (r - 0.5 * vol * vol) * dt
        step_sd = vol * math.sqrt(dt)
        inc = np.exp(drift + step_sd * z_mid)  # (n_step,)

        s1 = s0 * inc  # (n_step,)
        s2 = s1[:, None] * inc[None, :]  # (n_step, n_step)

        is_put = option_type == "bermudan_put"
        intr1 = np.maximum(k - s1, 0.0) if is_put else np.maximum(s1 - k, 0.0)
        intr2 = np.maximum(k - s2, 0.0) if is_put else np.maximum(s2 - k, 0.0)

        disc_step = math.exp(-r * dt)
        disc_full = math.exp(-r * t)

        # Exact conditional continuation value at t1 for each quantized S_{t1} state
        cont1 = disc_step * (intr2 @ p_step)  # (n_step,)
        exercise_t1 = intr1 > (cont1 + 1e-12)
        early_ex_prob = float(np.sum(p_step[exercise_t1]))

        # Present value on joint (i, j) path grid
        pv_grid = np.where(
            exercise_t1[:, None],
            disc_step * intr1[:, None],
            disc_full * intr2,
        ).reshape(-1)
        probs = np.outer(p_step, p_step).reshape(-1)
        probs /= float(np.sum(probs))

        discrete_exact = float(np.dot(probs, pv_grid))
        euro_ref = float(
            black_scholes_price(s0, k, t, r, vol, "european_put" if is_put else "european_call")
        )
        pv_max = float(np.max(pv_grid))
        if pv_max <= 1e-15:
            return QuantumBermudanResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                european_price=euro_ref,
                early_exercise_premium=0.0,
                early_exercise_probability=early_ex_prob,
                discrete_exact_price=discrete_exact,
                option_type=option_type,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=2 * self.qubits_per_step + 1,
            )

        pay_circ = build_payoff_circuit(probs, pv_grid / pv_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        q_price = float(pv_max * res.amplitude)
        return QuantumBermudanResult(
            price=q_price,
            price_interval=(
                float(pv_max * res.confidence_interval[0]),
                float(pv_max * res.confidence_interval[1]),
            ),
            european_price=euro_ref,
            early_exercise_premium=float(
                max(discrete_exact - float(np.dot(probs, (disc_full * intr2).reshape(-1))), 0.0)
            ),
            early_exercise_probability=early_ex_prob,
            discrete_exact_price=discrete_exact,
            option_type=option_type,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumVarianceSwapResult:
    """Quantum IQAE pricing result for a Variance Swap via the Log-Contract Replication Theorem."""

    fair_variance_strike: float
    fair_volatility_strike: float
    variance_interval: tuple[float, float]
    analytical_fair_variance: float
    discrete_exact_variance: float
    swap_pv: float
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumVarianceSwapPricer:
    """Native {RY, CX} + IQAE pricer for Variance Swaps via Neuberger (1994) / Demeterfi et al.
    (1999) Log-Contract.

    Prices the fair variance swap strike using the exact risk-neutral log-contract theorem:
        K_var = -(2 / T) * E^Q[ ln(S_T / F_0) ],   F_0 = S_0 * exp(r T)
    under either pure GBM (exact K_var = sigma^2) or Merton Jump-Diffusion
    (exact K_var = sigma^2 + 2 * lambda * (exp(mu_J + 0.5 * sigma_J^2) - 1 - mu_J)),
    encoding the terminal log-return density directly onto ``num_qubits`` via native
    ``{RY, CX}`` Grover-Rudolph circuits and estimating the shifted log-contract expectation via
    IQAE.
    """

    def __init__(
        self,
        *,
        num_qubits: int = 6,
        z_max: float = 4.5,
        epsilon: float = 0.008,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 64,
        seed: int | None = None,
    ) -> None:
        if isinstance(num_qubits, (bool, np.bool_)) or not isinstance(
            num_qubits, (int, np.integer)
        ):
            raise ValidationError("num_qubits must be an integer in [3, 10].")
        self.num_qubits = int(num_qubits)
        if self.num_qubits < 3 or self.num_qubits > 10:
            raise ValidationError(f"num_qubits must be in [3, 10]; got {self.num_qubits}.")
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    def price(
        self,
        *,
        spot: float,
        maturity: float,
        rate: float,
        sigma: float,
        strike_variance: float = 0.0,
        notional: float = 1.0,
        jump_intensity: float = 0.0,
        jump_mean: float = 0.0,
        jump_std: float = 0.0,
        max_jumps: int = 12,
    ) -> QuantumVarianceSwapResult:
        """Estimate fair Variance Swap strike & MTM PV via Log-Contract + native {RY, CX} + IQAE."""
        _validate_pos(spot, "spot")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        vol = _validate_pos(sigma, "sigma")
        k_var_in = _validate_finite(strike_variance, "strike_variance")
        notl = _validate_finite(notional, "notional")
        lam = _validate_finite(jump_intensity, "jump_intensity")
        if lam < 0.0:
            raise ValidationError("jump_intensity must be >= 0.")
        mu_j = _validate_finite(jump_mean, "jump_mean")
        sig_j = _validate_finite(jump_std, "jump_std")
        if sig_j < 0.0:
            raise ValidationError("jump_std must be >= 0.")

        kappa = math.exp(mu_j + 0.5 * sig_j * sig_j) - 1.0
        analytical_var = float(vol * vol + 2.0 * lam * (kappa - mu_j))

        # Distribution of y = ln(S_T / F_0) = (-0.5*vol^2 - lam*kappa)*T + vol*sqrt(T)*Z +
        # sum_{m=1}^{N_T} J_m
        mean_y = (-0.5 * vol * vol - lam * kappa + lam * mu_j) * t
        var_y = (vol * vol + lam * (mu_j * mu_j + sig_j * sig_j)) * t
        sd_y = math.sqrt(max(var_y, 1e-12))

        n_bins = 1 << self.num_qubits
        edges = np.linspace(
            mean_y - self.z_max * sd_y, mean_y + self.z_max * sd_y, n_bins + 1, dtype=np.float64
        )
        y_mid = 0.5 * (edges[:-1] + edges[1:])

        probs = np.zeros(n_bins, dtype=np.float64)
        lam_t = lam * t
        n_max = 0 if lam_t <= 1e-15 else int(max_jumps)
        pois = math.exp(-lam_t)
        for m in range(n_max + 1):
            if m > 0:
                pois *= lam_t / float(m)
            mu_m = (-0.5 * vol * vol - lam * kappa) * t + m * mu_j
            sd_m = math.sqrt(max(vol * vol * t + m * sig_j * sig_j, 1e-15))
            cdf_m = np.array([_norm_cdf((e - mu_m) / sd_m) for e in edges], dtype=np.float64)
            probs += pois * np.maximum(np.diff(cdf_m), 0.0)
        probs /= float(np.sum(probs))

        # Log-contract payoff: k_var = -(2/T) * E[y] = (2/T) * (E[y_max - y] - y_max)
        y_max = float(np.max(y_mid))
        shifted = (2.0 / t) * (y_max - y_mid)  # >= 0 everywhere
        discrete_exact = float(np.dot(probs, shifted) - (2.0 / t) * y_max)
        s_max = float(np.max(shifted))

        pay_circ = build_payoff_circuit(probs, shifted / s_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        offset = (2.0 / t) * y_max
        fair_var = float(max(s_max * res.amplitude - offset, 0.0))
        lo_var = float(max(s_max * res.confidence_interval[0] - offset, 0.0))
        hi_var = float(max(s_max * res.confidence_interval[1] - offset, 0.0))
        disc = math.exp(-r * t)
        swap_pv = float(disc * notl * (fair_var - k_var_in))

        return QuantumVarianceSwapResult(
            fair_variance_strike=fair_var,
            fair_volatility_strike=float(math.sqrt(fair_var)),
            variance_interval=(lo_var, hi_var),
            analytical_fair_variance=analytical_var,
            discrete_exact_variance=discrete_exact,
            swap_pv=swap_pv,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumVasicekBondResult:
    """Quantum Vasicek zero-coupon bond option pricing result (Jamshidian 1989)."""

    price: float
    confidence_interval: tuple[float, float]
    jamshidian_analytical_price: float
    discrete_exact_price: float
    bond_price_t: float
    bond_price_s: float
    sigma_p: float
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float
    num_qubits: int


class QuantumVasicekBondPricer:
    r"""Quantum Fixed-Income Zero-Coupon Bond Option Pricer under Vasicek (1977).

    Prices a European call or put option expiring at :math:`T` on a zero-coupon
    bond maturing at :math:`S > T` under the Vasicek Ornstein-Uhlenbeck short-rate
    model :math:`dr_t = \kappa(\theta - r_t)\,dt + \sigma\,dW_t` via exact
    :math:`T`-forward measure change of numeraire :math:`\mathbb{Q}^T`:

    .. math::
        V_0 = N \cdot P(0, T) \cdot \mathbb{E}^{\mathbb{Q}^T}[(P(T, S) - K)_+]

    Under :math:`\mathbb{Q}^T`, :math:`P(T, S)` is log-normal with forward mean
    :math:`P(0, S)/P(0, T)` and volatility :math:`\sigma_P = \sigma B(T, S)
    \sqrt{(1 - e^{-2\kappa T})/(2\kappa)}`. The distribution is encoded onto a
    native ``{RY, CX}`` Grover-Rudolph circuit and estimated with IQAE, benchmarked
    against Jamshidian's (1989) exact closed-form analytical solution.
    """

    def __init__(
        self,
        *,
        num_rate_qubits: int = 5,
        epsilon: float = 0.01,
        confidence_alpha: float = 0.05,
        shots_per_round: int = 256,
        seed: int | None = 42,
    ):
        if (
            isinstance(num_rate_qubits, bool)
            or not isinstance(num_rate_qubits, int)
            or num_rate_qubits < 3
        ):
            raise ValidationError("num_rate_qubits must be an integer >= 3.")
        if (
            isinstance(shots_per_round, bool)
            or not isinstance(shots_per_round, int)
            or shots_per_round < 1
        ):
            raise ValidationError("shots_per_round must be a positive integer.")
        eps_v = _validate_pos(epsilon, "epsilon")
        alpha_v = _validate_pos(confidence_alpha, "confidence_alpha")
        if alpha_v >= 1.0:
            raise ValidationError("confidence_alpha must lie in (0, 1).")
        self.num_rate_qubits = num_rate_qubits
        self.epsilon = eps_v
        self.confidence_alpha = alpha_v
        self.shots_per_round = shots_per_round
        self.seed = seed

    @staticmethod
    def zero_coupon_bond_price(
        r0: float,
        kappa: float,
        theta: float,
        sigma: float,
        maturity: float,
    ) -> float:
        """Exact Vasicek (1977) zero-coupon bond price P(0, tau)."""
        r0_f = float(r0)
        k = float(kappa)
        th = float(theta)
        sig = float(sigma)
        tau = float(maturity)
        if not all(math.isfinite(x) for x in (r0_f, k, th, sig, tau)):
            raise ValidationError("All Vasicek bond pricer arguments must be finite.")
        if k < 0.0 or sig < 0.0 or tau < 0.0:
            raise ValidationError("kappa, sigma, and maturity must be non-negative.")
        if tau == 0.0:
            return 1.0
        kt = k * tau
        if abs(kt) < 1e-4:
            # Cancellation-free Taylor expansion as kappa * tau -> 0
            b_tau = tau * (1.0 - 0.5 * kt + (kt * kt) / 6.0 - (kt * kt * kt) / 24.0)
            b_minus_tau = (
                -k * tau * tau * (0.5 - kt / 6.0 + (kt * kt) / 24.0 - (kt * kt * kt) / 120.0)
            )
            ln_a = th * b_minus_tau + (sig * sig * (tau**3) / 6.0) * (
                1.0 - 0.75 * kt + 0.35 * kt * kt - 0.125 * kt * kt * kt
            )
        else:
            b_tau = -math.expm1(-kt) / k
            ln_a = (th - (sig * sig) / (2.0 * k * k)) * (b_tau - tau) - (sig * sig / (4.0 * k)) * (
                b_tau * b_tau
            )
        return float(math.exp(ln_a - b_tau * r0_f))

    @classmethod
    def jamshidian_analytical(
        cls,
        r0: float,
        kappa: float,
        theta: float,
        sigma: float,
        option_maturity: float,
        bond_maturity: float,
        strike: float,
        *,
        option_type: str = "call",
        notional: float = 1.0,
    ) -> tuple[float, float, float, float]:
        """Exact Jamshidian (1989) closed-form price for a Vasicek ZCB option."""
        if not isinstance(option_type, str) or option_type not in ("call", "put"):
            raise ValidationError(f"option_type must be 'call' or 'put'; got {option_type!r}.")
        t = float(option_maturity)
        s = float(bond_maturity)
        k_str = float(strike)
        k = float(kappa)
        sig = float(sigma)
        notl = float(notional)

        p_0_t = cls.zero_coupon_bond_price(r0, k, theta, sig, t)
        p_0_s = cls.zero_coupon_bond_price(r0, k, theta, sig, s)
        if abs(k) < 1e-10:
            b_t_s = s - t
            sigma_p = sig * b_t_s * math.sqrt(max(t, 0.0))
        else:
            b_t_s = -math.expm1(-k * (s - t)) / k
            sigma_p = sig * b_t_s * math.sqrt(max(-math.expm1(-2.0 * k * t) / (2.0 * k), 0.0))

        if sigma_p <= 1e-15:
            intrinsic = (
                max(p_0_s - k_str * p_0_t, 0.0)
                if option_type == "call"
                else max(k_str * p_0_t - p_0_s, 0.0)
            )
            return float(notl * intrinsic), p_0_t, p_0_s, 0.0

        h = math.log(p_0_s / (p_0_t * k_str)) / sigma_p + 0.5 * sigma_p
        if option_type == "call":
            price = notl * (p_0_s * _norm_cdf(h) - k_str * p_0_t * _norm_cdf(h - sigma_p))
        else:
            price = notl * (k_str * p_0_t * _norm_cdf(-h + sigma_p) - p_0_s * _norm_cdf(-h))
        return float(price), p_0_t, p_0_s, float(sigma_p)

    def price(
        self,
        r0: float,
        kappa: float,
        theta: float,
        sigma: float,
        option_maturity: float,
        bond_maturity: float,
        strike: float,
        *,
        option_type: str = "call",
        notional: float = 1.0,
        n_std: float = 5.0,
    ) -> QuantumVasicekBondResult:
        """Price a Vasicek zero-coupon bond option via T-forward IQAE."""
        r0_v = _validate_finite(r0, "r0")
        k_v = _validate_pos(kappa, "kappa")
        th_v = _validate_finite(theta, "theta")
        sig_v = _validate_pos(sigma, "sigma")
        t_v = _validate_pos(option_maturity, "option_maturity")
        s_v = _validate_pos(bond_maturity, "bond_maturity")
        if s_v <= t_v:
            raise ValidationError("bond_maturity must be strictly greater than option_maturity.")
        k_str = _validate_pos(strike, "strike")
        notl = _validate_pos(notional, "notional")
        ns = _validate_pos(n_std, "n_std")
        opt_type = str(option_type).lower().strip()
        if opt_type not in ("call", "put"):
            raise ValidationError("option_type must be 'call' or 'put'.")

        analytical, p_0_t, p_0_s, sigma_p = self.jamshidian_analytical(
            r0_v, k_v, th_v, sig_v, t_v, s_v, k_str, option_type=opt_type, notional=notl
        )

        # Discretize standard normal Z under the T-forward measure Q^T
        n_bins = 1 << self.num_rate_qubits
        edges = np.linspace(-ns, ns, n_bins + 1, dtype=np.float64)
        z_mid = 0.5 * (edges[:-1] + edges[1:])
        cdf_vals = np.array([_norm_cdf(float(e)) for e in edges], dtype=np.float64)
        probs = np.maximum(np.diff(cdf_vals), 0.0)
        probs /= float(np.sum(probs))

        fwd_bond = p_0_s / p_0_t
        p_t_s_grid = fwd_bond * np.exp(-0.5 * sigma_p * sigma_p + sigma_p * z_mid)
        if opt_type == "call":
            payoffs = np.maximum(p_t_s_grid - k_str, 0.0)
        else:
            payoffs = np.maximum(k_str - p_t_s_grid, 0.0)

        scale = notl * p_0_t
        discrete_exact = float(scale * np.dot(probs, payoffs))
        p_max = float(np.max(payoffs))
        if p_max <= 1e-15:
            return QuantumVasicekBondResult(
                price=0.0,
                confidence_interval=(0.0, 0.0),
                jamshidian_analytical_price=analytical,
                discrete_exact_price=0.0,
                bond_price_t=p_0_t,
                bond_price_s=p_0_s,
                sigma_p=sigma_p,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=self.num_rate_qubits + 1,
            )

        pay_circ = build_payoff_circuit(probs, payoffs / p_max)
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        est_price = float(scale * p_max * res.amplitude)
        lo_price = float(scale * p_max * res.confidence_interval[0])
        hi_price = float(scale * p_max * res.confidence_interval[1])

        return QuantumVasicekBondResult(
            price=est_price,
            confidence_interval=(lo_price, hi_price),
            jamshidian_analytical_price=analytical,
            discrete_exact_price=discrete_exact,
            bond_price_t=p_0_t,
            bond_price_s=p_0_s,
            sigma_p=sigma_p,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=pay_circ.num_qubits,
        )


@dataclass(frozen=True)
class QuantumSwaptionResult:
    r"""Result of European Interest-Rate Swaption pricing via Jamshidian-Vasicek IQAE."""

    price: float
    analytical_price: float
    discrete_exact_price: float
    confidence_interval: tuple[float, float]
    par_swap_rate: float
    critical_short_rate: float
    forward_swap_value: float
    option_type: str
    num_qubits: int
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float


class QuantumSwaptionPricer:
    r"""Quantum European Payer/Receiver Swaption pricer under 1-factor Vasicek short rates.

    Encodes the exact :math:`T_0`-forward Gaussian short-rate distribution
    :math:`r_{T_0}` at option expiry :math:`T_0` via a native
    :math:`\{\mathrm{RY}, \mathrm{CX}\}` Grover-Rudolph amplitude register,
    evaluates the coupon-bond portfolio swap payoff
    :math:`\max(\pm(1 - \sum_{j=1}^m c_j P(T_0, T_j; r_{T_0})), 0)` through a
    quantum payoff oracle, and estimates the discounted price with Iterative
    Quantum Amplitude Estimation (IQAE) at :math:`O(1/\varepsilon)` quadratic
    speedup.

    Benchmarks against the exact **Jamshidian (1989)** analytical decomposition
    theorem (solving :math:`\sum_{j=1}^m c_j P(T_0, T_j; r^*) = 1` for the unique
    critical short rate :math:`r^*` and summing exact closed-form Vasicek
    zero-coupon bond options).
    """

    def __init__(
        self,
        num_rate_qubits: int = 6,
        epsilon: float = 0.005,
        alpha: float = 0.05,
        shots_per_round: int = 128,
        seed: int = 42,
    ) -> None:
        if not isinstance(num_rate_qubits, int) or num_rate_qubits < 3 or num_rate_qubits > 10:
            raise ValidationError("num_rate_qubits must be an integer in [3, 10].")
        if epsilon <= 0.0 or epsilon >= 0.5:
            raise ValidationError("epsilon must be in (0, 0.5).")
        self.num_rate_qubits = num_rate_qubits
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = int(seed)

    @staticmethod
    def _vasicek_ab(kappa: float, theta: float, sigma: float, tau: float) -> tuple[float, float]:
        if tau <= 0.0:
            return 1.0, 0.0
        b = (1.0 - math.exp(-kappa * tau)) / kappa
        a_log = (theta - 0.5 * (sigma * sigma) / (kappa * kappa)) * (b - tau) - (sigma * sigma) / (
            4.0 * kappa
        ) * (b * b)
        return math.exp(a_log), b

    @classmethod
    def _zcb_price(cls, r0: float, kappa: float, theta: float, sigma: float, tau: float) -> float:
        a, b = cls._vasicek_ab(kappa, theta, sigma, tau)
        return a * math.exp(-b * r0)

    @classmethod
    def _vasicek_zcb_option(
        cls,
        r0: float,
        kappa: float,
        theta: float,
        sigma: float,
        t_opt: float,
        t_mat: float,
        strike: float,
        is_call: bool,
    ) -> float:
        p_t = cls._zcb_price(r0, kappa, theta, sigma, t_opt)
        p_s = cls._zcb_price(r0, kappa, theta, sigma, t_mat)
        _, b_ts = cls._vasicek_ab(kappa, theta, sigma, t_mat - t_opt)
        sig_p = sigma * math.sqrt((1.0 - math.exp(-2.0 * kappa * t_opt)) / (2.0 * kappa)) * b_ts
        if sig_p < 1e-12:
            return max(p_s - strike * p_t, 0.0) if is_call else max(strike * p_t - p_s, 0.0)
        h = (1.0 / sig_p) * math.log(p_s / (p_t * strike)) + 0.5 * sig_p
        if is_call:
            return p_s * _norm_cdf(h) - strike * p_t * _norm_cdf(h - sig_p)
        return strike * p_t * _norm_cdf(-h + sig_p) - p_s * _norm_cdf(-h)

    def price(
        self,
        *,
        r0: float = 0.04,
        kappa: float = 0.35,
        theta: float = 0.045,
        sigma: float = 0.015,
        option_expiry: float = 1.0,
        swap_tenor: float = 3.0,
        payment_freq: int = 2,
        strike_rate: float | None = None,
        notional: float = 100.0,
        option_type: str = "payer",
    ) -> QuantumSwaptionResult:
        """Price a European Payer or Receiver Swaption via Jamshidian-Vasicek IQAE."""
        _validate_pos(kappa, "kappa")
        _validate_pos(sigma, "sigma")
        _validate_pos(option_expiry, "option_expiry")
        _validate_pos(swap_tenor, "swap_tenor")
        _validate_pos(notional, "notional")
        _validate_finite(r0, "r0")
        _validate_finite(theta, "theta")
        if not isinstance(payment_freq, int) or payment_freq < 1:
            raise ValidationError("payment_freq must be a positive integer.")
        if option_type not in ("payer", "receiver"):
            raise ValidationError("option_type must be 'payer' or 'receiver'.")

        dt = 1.0 / float(payment_freq)
        n_pay = max(1, int(round(swap_tenor * payment_freq)))
        pay_times = [option_expiry + (j + 1) * dt for j in range(n_pay)]

        p_t0 = self._zcb_price(r0, kappa, theta, sigma, option_expiry)
        p_tj = [self._zcb_price(r0, kappa, theta, sigma, tj) for tj in pay_times]
        annuity = dt * sum(p_tj)
        par_rate = (p_t0 - p_tj[-1]) / max(annuity, 1e-15)
        k_rate = par_rate if strike_rate is None else float(strike_rate)

        coupons = [k_rate * dt for _ in range(n_pay)]
        coupons[-1] += 1.0
        fwd_swap_val = notional * (p_t0 - sum(c * p for c, p in zip(coupons, p_tj, strict=False)))

        ab_list = [self._vasicek_ab(kappa, theta, sigma, tj - option_expiry) for tj in pay_times]

        def _bond_port(r_val: float) -> float:
            return sum(
                c * a * math.exp(-b * r_val) for c, (a, b) in zip(coupons, ab_list, strict=False)
            )

        lo, hi = -2.0, 2.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if _bond_port(mid) > 1.0:
                lo = mid
            else:
                hi = mid
        r_star = 0.5 * (lo + hi)

        is_bond_call = option_type == "receiver"
        analytical = 0.0
        for c, tj, (a, b) in zip(coupons, pay_times, ab_list, strict=False):
            x_j = a * math.exp(-b * r_star)
            analytical += c * self._vasicek_zcb_option(
                r0, kappa, theta, sigma, option_expiry, tj, x_j, is_call=is_bond_call
            )
        analytical *= notional

        exp_kt = math.exp(-kappa * option_expiry)
        exp_2kt = exp_kt * exp_kt
        mean_r_q = r0 * exp_kt + theta * (1.0 - exp_kt)
        fwd_shift = -((sigma * sigma) / (kappa * kappa)) * (1.0 - exp_kt) + (
            (sigma * sigma) / (2.0 * kappa * kappa)
        ) * (1.0 - exp_2kt)
        mean_r_fwd = mean_r_q + fwd_shift
        var_r = (sigma * sigma) / (2.0 * kappa) * (1.0 - exp_2kt)
        std_r = math.sqrt(max(var_r, 1e-18))

        n_bins = 1 << self.num_rate_qubits
        edges = np.linspace(-4.5, 4.5, n_bins + 1, dtype=np.float64)
        z_mid = 0.5 * (edges[:-1] + edges[1:])
        cdf_vals = np.array([_norm_cdf(float(e)) for e in edges], dtype=np.float64)
        probs = np.maximum(np.diff(cdf_vals), 0.0)
        probs /= float(np.sum(probs))

        r_grid = mean_r_fwd + std_r * z_mid
        port_vals = np.array([_bond_port(float(rv)) for rv in r_grid], dtype=np.float64)
        raw_payoff = (
            np.maximum(1.0 - port_vals, 0.0)
            if option_type == "payer"
            else np.maximum(port_vals - 1.0, 0.0)
        )

        scale = notional * p_t0
        discrete_exact = float(scale * np.dot(probs, raw_payoff))
        p_max = float(np.max(raw_payoff))
        if p_max <= 1e-15:
            return QuantumSwaptionResult(
                price=0.0,
                analytical_price=float(analytical),
                discrete_exact_price=0.0,
                confidence_interval=(0.0, 0.0),
                par_swap_rate=float(par_rate),
                critical_short_rate=float(r_star),
                forward_swap_value=float(fwd_swap_val),
                option_type=option_type,
                num_qubits=self.num_rate_qubits + 1,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
            )

        pay_circ = build_payoff_circuit(probs, np.clip(raw_payoff / p_max, 0.0, 1.0))
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        est_price = float(scale * p_max * res.amplitude)
        lo_price = float(scale * p_max * res.confidence_interval[0])
        hi_price = float(scale * p_max * res.confidence_interval[1])

        return QuantumSwaptionResult(
            price=est_price,
            analytical_price=float(analytical),
            discrete_exact_price=discrete_exact,
            confidence_interval=(lo_price, hi_price),
            par_swap_rate=float(par_rate),
            critical_short_rate=float(r_star),
            forward_swap_value=float(fwd_swap_val),
            option_type=option_type,
            num_qubits=pay_circ.num_qubits,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
        )


@dataclass(frozen=True)
class QuantumCIRBondResult:
    """Result of Cox-Ingersoll-Ross (1985) quantum zero-coupon bond option pricing."""

    price: float
    analytical_price: float
    discrete_exact_price: float
    confidence_interval: tuple[float, float]
    bond_price_t0: float
    bond_price_t1: float
    critical_short_rate: float
    feller_ratio: float
    feller_satisfied: bool
    option_type: str
    num_qubits: int
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float


class QuantumCIRBondPricer:
    r"""Quantum Cox-Ingersoll-Ross (1985) square-root short-rate bond option pricer.

    Models the strictly non-negative short rate under the risk-neutral measure:

    .. math::
        dr_t = \kappa(\theta - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t, \qquad 2\kappa\theta \ge \sigma^2

    Uses the exact CIR (1985) affine zero-coupon bond formula
    :math:`P(t, T; r_t) = A(T-t)\exp(-B(T-t)r_t)` and the exact
    :math:`T_0`-forward non-central :math:`\chi^2` transition density encoded into
    a native ``{RY, CX}`` Grover-Rudolph amplitude register, priced with
    Iterative Quantum Amplitude Estimation (IQAE) and verified against the exact
    CIR (1985) closed-form non-central :math:`\chi^2` bond option formula and
    Put-Call Parity :math:`C(K) - P(K) = P(0, T_1) - K\,P(0, T_0)`.
    """

    def __init__(
        self,
        *,
        num_rate_qubits: int = 5,
        epsilon: float = 0.01,
        alpha: float = 0.05,
        shots_per_round: int = 128,
        seed: int | None = None,
    ) -> None:
        if num_rate_qubits < 2 or num_rate_qubits > 10:
            raise ValidationError("num_rate_qubits must be between 2 and 10.")
        self.num_rate_qubits = int(num_rate_qubits)
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    @staticmethod
    def _cir_ab(kappa: float, theta: float, sigma: float, tau: float) -> tuple[float, float]:
        if tau <= 0.0:
            return 1.0, 0.0
        gamma = math.sqrt(kappa * kappa + 2.0 * sigma * sigma)
        exp_g = math.exp(gamma * tau)
        denom = (gamma + kappa) * (exp_g - 1.0) + 2.0 * gamma
        b_val = 2.0 * (exp_g - 1.0) / denom
        a_base = (2.0 * gamma * math.exp(0.5 * (kappa + gamma) * tau)) / denom
        a_val = a_base ** (2.0 * kappa * theta / (sigma * sigma))
        return float(a_val), float(b_val)

    @classmethod
    def zero_coupon_bond_price(
        cls,
        r0: float,
        kappa: float,
        theta: float,
        sigma: float,
        tau: float,
    ) -> float:
        a_val, b_val = cls._cir_ab(kappa, theta, sigma, tau)
        return float(a_val * math.exp(-b_val * r0))

    @staticmethod
    def _ncx2_cdf(x: float, df: float, nc: float) -> float:
        if x <= 0.0:
            return 0.0
        from scipy.stats import ncx2

        return float(ncx2.cdf(x, df, nc))

    @staticmethod
    def _ncx2_pdf(x: np.ndarray, df: float, nc: float) -> np.ndarray:
        from scipy.stats import ncx2

        return np.asarray(ncx2.pdf(x, df, nc), dtype=np.float64)

    @classmethod
    def analytical_bond_option_price(
        cls,
        *,
        r0: float,
        kappa: float,
        theta: float,
        sigma: float,
        option_maturity: float,
        bond_maturity: float,
        strike: float,
        option_type: str = "call",
    ) -> tuple[float, float, float, float]:
        """Exact CIR (1985) Theorem 3 closed-form price for a European ZCB option."""
        t0 = float(option_maturity)
        t1 = float(bond_maturity)
        tau = t1 - t0
        p0_t0 = cls.zero_coupon_bond_price(r0, kappa, theta, sigma, t0)
        p0_t1 = cls.zero_coupon_bond_price(r0, kappa, theta, sigma, t1)
        a_tau, b_tau = cls._cir_ab(kappa, theta, sigma, tau)

        if strike <= 0.0:
            r_star = float("inf")
            call_val = p0_t1
        elif strike >= a_tau:
            r_star = 0.0
            call_val = 0.0
        else:
            r_star = math.log(a_tau / strike) / b_tau
            gamma = math.sqrt(kappa * kappa + 2.0 * sigma * sigma)
            exp_g = math.exp(gamma * t0)
            rho = 2.0 * gamma / (sigma * sigma * (exp_g - 1.0))
            psi = (kappa + gamma) / (sigma * sigma)
            df = 4.0 * kappa * theta / (sigma * sigma)

            x1 = 2.0 * r_star * (rho + psi + b_tau)
            nc1 = (2.0 * rho * rho * r0 * exp_g) / (rho + psi + b_tau)
            x2 = 2.0 * r_star * (rho + psi)
            nc2 = (2.0 * rho * rho * r0 * exp_g) / (rho + psi)

            call_val = p0_t1 * cls._ncx2_cdf(x1, df, nc1) - strike * p0_t0 * cls._ncx2_cdf(
                x2, df, nc2
            )

        if option_type == "call":
            price = call_val
        elif option_type == "put":
            # Exact CIR Put-Call Parity: P(K) = C(K) - P(0, T1) + K * P(0, T0)
            price = call_val - p0_t1 + strike * p0_t0
        else:
            raise ValidationError("option_type must be 'call' or 'put'.")
        return float(max(0.0, price)), float(p0_t0), float(p0_t1), float(r_star)

    def price_bond_option(
        self,
        *,
        r0: float,
        kappa: float,
        theta: float,
        sigma: float,
        option_maturity: float,
        bond_maturity: float,
        strike: float,
        option_type: str = "call",
    ) -> QuantumCIRBondResult:
        """Use IQAE to price a European option on a zero-coupon bond under CIR rates."""
        if r0 <= 0.0 or kappa <= 0.0 or theta <= 0.0 or sigma <= 0.0:
            raise ValidationError(
                "CIR parameters r0, kappa, theta, sigma must be strictly positive."
            )
        if option_maturity <= 0.0 or bond_maturity <= option_maturity:
            raise ValidationError("Require 0 < option_maturity < bond_maturity.")
        if strike <= 0.0 or strike >= 1.0:
            raise ValidationError("strike must lie in (0, 1) for a zero-coupon bond option.")
        if option_type not in ("call", "put"):
            raise ValidationError("option_type must be 'call' or 'put'.")

        feller_ratio = float(2.0 * kappa * theta / (sigma * sigma))
        feller_ok = feller_ratio >= 1.0

        analytical, p0_t0, p0_t1, r_star = self.analytical_bond_option_price(
            r0=r0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            option_maturity=option_maturity,
            bond_maturity=bond_maturity,
            strike=strike,
            option_type=option_type,
        )

        # Exact T0-forward distribution of r_{T0}: 2*(rho + psi)*r_{T0} ~ ncx2(df, nc2)
        t0 = float(option_maturity)
        tau = float(bond_maturity - option_maturity)
        gamma = math.sqrt(kappa * kappa + 2.0 * sigma * sigma)
        exp_g = math.exp(gamma * t0)
        rho = 2.0 * gamma / (sigma * sigma * (exp_g - 1.0))
        psi = (kappa + gamma) / (sigma * sigma)
        df = 4.0 * kappa * theta / (sigma * sigma)
        scale_r = 2.0 * (rho + psi)
        nc2 = (2.0 * rho * rho * r0 * exp_g) / (rho + psi)

        mean_x = df + nc2
        std_x = math.sqrt(2.0 * (df + 2.0 * nc2))
        x_lo = max(0.0, mean_x - 5.0 * std_x)
        x_hi = mean_x + 6.0 * std_x
        n_bins = 1 << self.num_rate_qubits
        edges = np.linspace(x_lo, x_hi, n_bins + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        cdf_vals = np.array([self._ncx2_cdf(float(e), df, nc2) for e in edges], dtype=np.float64)
        probs = np.maximum(np.diff(cdf_vals), 0.0)
        p_sum = float(np.sum(probs))
        probs = probs / p_sum if p_sum > 0.0 else np.full(n_bins, 1.0 / n_bins, dtype=np.float64)

        r_grid = mids / scale_r
        a_tau, b_tau = self._cir_ab(kappa, theta, sigma, tau)
        bond_pay_grid = a_tau * np.exp(-b_tau * r_grid)
        if option_type == "call":
            raw_payoff = np.maximum(bond_pay_grid - strike, 0.0)
        else:
            raw_payoff = np.maximum(strike - bond_pay_grid, 0.0)

        p_max = float(np.max(raw_payoff))
        discrete_exact = float(p0_t0 * np.dot(probs, raw_payoff))

        if p_max <= 1e-15:
            return QuantumCIRBondResult(
                price=0.0,
                analytical_price=analytical,
                discrete_exact_price=0.0,
                confidence_interval=(0.0, 0.0),
                bond_price_t0=p0_t0,
                bond_price_t1=p0_t1,
                critical_short_rate=r_star,
                feller_ratio=feller_ratio,
                feller_satisfied=feller_ok,
                option_type=option_type,
                num_qubits=self.num_rate_qubits + 1,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
            )

        pay_circ = build_payoff_circuit(probs, np.clip(raw_payoff / p_max, 0.0, 1.0))
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        est_price = float(p0_t0 * p_max * res.amplitude)
        lo_price = float(p0_t0 * p_max * res.confidence_interval[0])
        hi_price = float(p0_t0 * p_max * res.confidence_interval[1])

        return QuantumCIRBondResult(
            price=est_price,
            analytical_price=analytical,
            discrete_exact_price=discrete_exact,
            confidence_interval=(lo_price, hi_price),
            bond_price_t0=p0_t0,
            bond_price_t1=p0_t1,
            critical_short_rate=r_star,
            feller_ratio=feller_ratio,
            feller_satisfied=feller_ok,
            option_type=option_type,
            num_qubits=pay_circ.num_qubits,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
        )


@dataclass(frozen=True)
class QuantumLocalVolResult:
    """Result of Dupire (1994) local-volatility Fokker-Planck + IQAE option pricing."""

    price: float
    discrete_exact_price: float
    black_scholes_atm_price: float
    confidence_interval: tuple[float, float]
    mean_local_vol: float
    min_local_vol: float
    max_local_vol: float
    option_type: str
    num_qubits: int
    oracle_queries: int
    classical_queries_bound: int
    quantum_speedup_ratio: float


class QuantumDupireLocalVolPricer:
    r"""Quantum Dupire (1994) local-volatility option pricer via Fokker-Planck + IQAE.

    Calibrates the Dupire local volatility surface :math:`\sigma_{\mathrm{loc}}(K, T)`
    from a parametric implied-volatility smile
    .. math::

        \sigma_{\mathrm{imp}}(K, T) = \sigma_0 + \alpha \ln(K/S_0)
        + \beta [\ln(K/S_0)]^2 + \gamma T
    via Dupire's exact PDE inversion:

    .. math::
        \sigma_{\mathrm{loc}}^2(K, T)
        = \frac{\partial_T C + (r - q) K \partial_K C + q C}{\tfrac{1}{2} K^2 \partial_{KK} C},

    propagates the exact risk-neutral terminal log-price density :math:`p(x, T)` via an
    unconditionally stable Crank-Nicolson Fokker-Planck solver, encodes :math:`p(x, T)` into
    a native ``{RY, CX}`` Grover-Rudolph amplitude register, and prices European calls/puts
    with Iterative Quantum Amplitude Estimation (IQAE).
    """

    def __init__(
        self,
        *,
        num_price_qubits: int = 5,
        time_steps: int = 24,
        epsilon: float = 0.015,
        alpha: float = 0.05,
        shots_per_round: int = 128,
        seed: int | None = None,
    ) -> None:
        if num_price_qubits < 3 or num_price_qubits > 9:
            raise ValidationError("num_price_qubits must be between 3 and 9.")
        if time_steps < 4:
            raise ValidationError("time_steps must be at least 4.")
        self.num_price_qubits = int(num_price_qubits)
        self.time_steps = int(time_steps)
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    @staticmethod
    def _bs_call(
        spot: float, strike: float, rate: float, div: float, vol: float, tau: float
    ) -> float:
        if tau <= 0.0:
            return max(spot - strike, 0.0)
        sq = vol * math.sqrt(tau)
        d1 = (math.log(spot / strike) + (rate - div + 0.5 * vol * vol) * tau) / sq
        d2 = d1 - sq
        n1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
        n2 = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))
        return float(spot * math.exp(-div * tau) * n1 - strike * math.exp(-rate * tau) * n2)

    @classmethod
    def dupire_local_vol(
        cls,
        *,
        spot: float,
        strike: float,
        rate: float,
        div: float,
        tau: float,
        atm_vol: float,
        skew: float = -0.10,
        smile: float = 0.05,
        term_slope: float = 0.0,
    ) -> float:
        """Evaluate Dupire (1994) local volatility at ``(strike, tau)`` from a smooth IV smile."""
        t_eff = max(float(tau), 1e-3)
        k_eff = max(float(strike), 1e-4 * spot)

        def _iv(k_val: float, t_val: float) -> float:
            m = math.log(k_val / spot)
            return float(
                np.clip(atm_vol + skew * m + smile * m * m + term_slope * t_val, 0.02, 2.0)
            )

        def _c(k_val: float, t_val: float) -> float:
            return cls._bs_call(spot, k_val, rate, div, _iv(k_val, t_val), t_val)

        dk = max(1e-3 * k_eff, 1e-5)
        dt = max(1e-3 * t_eff, 1e-5)
        c0 = _c(k_eff, t_eff)
        dc_dt = (_c(k_eff, t_eff + dt) - _c(k_eff, max(1e-5, t_eff - dt))) / (
            (t_eff + dt) - max(1e-5, t_eff - dt)
        )
        c_p = _c(k_eff + dk, t_eff)
        c_m = _c(k_eff - dk, t_eff)
        dc_dk = (c_p - c_m) / (2.0 * dk)
        d2c_dk2 = (c_p - 2.0 * c0 + c_m) / (dk * dk)

        numer = dc_dt + (rate - div) * k_eff * dc_dk + div * c0
        denom = 0.5 * k_eff * k_eff * d2c_dk2
        if denom <= 1e-12 or numer <= 1e-12:
            return _iv(k_eff, t_eff)
        return float(np.clip(math.sqrt(numer / denom), 0.02, 2.0))

    def price_option(
        self,
        *,
        spot: float,
        strike: float,
        rate: float,
        maturity: float,
        atm_vol: float,
        div: float = 0.0,
        skew: float = -0.10,
        smile: float = 0.05,
        term_slope: float = 0.0,
        option_type: str = "call",
    ) -> QuantumLocalVolResult:
        """Use IQAE to price a European option under calibrated Dupire local volatility."""
        if spot <= 0.0 or strike <= 0.0 or maturity <= 0.0 or atm_vol <= 0.0:
            raise ValidationError("spot, strike, maturity, and atm_vol must be strictly positive.")
        if option_type not in ("call", "put"):
            raise ValidationError("option_type must be 'call' or 'put'.")

        n_bins = 1 << self.num_price_qubits
        factor = max(4, int(math.ceil(128.0 / float(n_bins))))
        n_pde = n_bins * factor
        x_span = max(4.5 * atm_vol * math.sqrt(maturity), 0.6)
        x_pde = np.linspace(-x_span, x_span, n_pde, dtype=np.float64)
        dx = float(x_pde[1] - x_pde[0])
        s_pde = spot * np.exp(x_pde)

        # Discrete point mass linearly split between the two grid nodes bracketing x = 0
        # so that sum(p_pde) = 1 and sum(p_pde * s_pde) = spot identically
        p_pde = np.zeros(n_pde, dtype=np.float64)
        idx_hi = int(np.searchsorted(x_pde, 0.0))
        idx_hi = min(max(idx_hi, 1), n_pde - 1)
        idx_lo = idx_hi - 1
        s_lo, s_hi = float(s_pde[idx_lo]), float(s_pde[idx_hi])
        w_hi = (spot - s_lo) / (s_hi - s_lo) if s_hi > s_lo else 0.5
        w_hi = float(np.clip(w_hi, 0.0, 1.0))
        p_pde[idx_lo] = 1.0 - w_hi
        p_pde[idx_hi] = w_hi

        dt = float(maturity) / self.time_steps
        eye_n = np.eye(n_pde, dtype=np.float64)
        local_vols: list[float] = []
        is_flat_vol = abs(skew) <= 1e-15 and abs(smile) <= 1e-15 and abs(term_slope) <= 1e-15

        # Fokker-Planck propagation for log-price x = ln(S/S_0) with Rannacher startup
        # (two implicit-Euler half-steps on step 0, then Crank-Nicolson):
        # dp/dt = -d/dx[(r - q - 0.5*sigma^2)*p] + 0.5*d^2/dx^2[sigma^2 * p]
        for step in range(self.time_steps):
            t_mid = (step + 0.5) * dt
            if is_flat_vol:
                sig = np.full(n_pde, float(np.clip(atm_vol, 0.02, 2.0)), dtype=np.float64)
            else:
                sig = np.array(
                    [
                        self.dupire_local_vol(
                            spot=spot,
                            strike=float(s_val),
                            rate=rate,
                            div=div,
                            tau=t_mid,
                            atm_vol=atm_vol,
                            skew=skew,
                            smile=smile,
                            term_slope=term_slope,
                        )
                        for s_val in s_pde
                    ],
                    dtype=np.float64,
                )
            local_vols.extend(float(v) for v in sig)
            sig2 = sig * sig
            mu = (rate - div) - 0.5 * sig2

            # Conservative finite-volume Fokker-Planck generator L (columns sum to 0 internally)
            gen = np.zeros((n_pde, n_pde), dtype=np.float64)
            idx_i = np.arange(1, n_pde - 1)
            diff_c = 0.5 * sig2[idx_i] / (dx * dx)
            adv_c = mu[idx_i] / (2.0 * dx)
            gen[idx_i - 1, idx_i] = diff_c - adv_c
            gen[idx_i, idx_i] = -2.0 * diff_c
            gen[idx_i + 1, idx_i] = diff_c + adv_c

            if step == 0:
                # Two Rannacher implicit-Euler half-steps damp point-mass oscillations
                lhs_ie = eye_n - 0.5 * dt * gen
                p_pde = np.linalg.solve(lhs_ie, p_pde)
                p_pde = np.linalg.solve(lhs_ie, p_pde)
            else:
                lhs = eye_n - 0.5 * dt * gen
                rhs = (eye_n + 0.5 * dt * gen) @ p_pde
                p_pde = np.linalg.solve(lhs, rhs)
            p_pde = np.maximum(p_pde, 0.0)
            p_sum = float(np.sum(p_pde))
            if p_sum > 0.0:
                p_pde /= p_sum

        # Coarsen fine-grid density onto the 2^num_price_qubits bins preserving mass & E[S_T]
        p_blocks = p_pde.reshape(n_bins, factor)
        s_blocks = s_pde.reshape(n_bins, factor)
        p = np.sum(p_blocks, axis=1)
        p_sum = float(np.sum(p))
        if p_sum > 0.0:
            p /= p_sum
        s_mean_fallback = np.mean(s_blocks, axis=1)
        s_grid = np.where(
            p > 1e-15,
            np.sum(p_blocks * s_blocks, axis=1) / np.where(p > 1e-15, p, 1.0),
            s_mean_fallback,
        )

        disc = math.exp(-rate * maturity)
        if option_type == "call":
            raw_payoff = np.maximum(s_grid - strike, 0.0)
            bs_atm = self._bs_call(spot, strike, rate, div, atm_vol, maturity)
        else:
            raw_payoff = np.maximum(strike - s_grid, 0.0)
            bs_call = self._bs_call(spot, strike, rate, div, atm_vol, maturity)
            bs_atm = bs_call - spot * math.exp(-div * maturity) + strike * disc

        discrete_exact = float(disc * np.dot(p, raw_payoff))
        p_max = float(np.max(raw_payoff))
        lv_arr = np.asarray(local_vols, dtype=np.float64)

        if p_max <= 1e-15:
            return QuantumLocalVolResult(
                price=0.0,
                discrete_exact_price=0.0,
                black_scholes_atm_price=bs_atm,
                confidence_interval=(0.0, 0.0),
                mean_local_vol=float(np.mean(lv_arr)),
                min_local_vol=float(np.min(lv_arr)),
                max_local_vol=float(np.max(lv_arr)),
                option_type=option_type,
                num_qubits=self.num_price_qubits + 1,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
            )

        pay_circ = build_payoff_circuit(p, np.clip(raw_payoff / p_max, 0.0, 1.0))
        iqae = IterativeQuantumAmplitudeEstimator(
            epsilon=self.epsilon,
            alpha=self.alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        res = iqae.estimate(pay_circ, objective_qubit=pay_circ.num_qubits - 1)
        est_price = float(disc * p_max * res.amplitude)
        lo_price = float(disc * p_max * res.confidence_interval[0])
        hi_price = float(disc * p_max * res.confidence_interval[1])

        return QuantumLocalVolResult(
            price=est_price,
            discrete_exact_price=discrete_exact,
            black_scholes_atm_price=bs_atm,
            confidence_interval=(lo_price, hi_price),
            mean_local_vol=float(np.mean(lv_arr)),
            min_local_vol=float(np.min(lv_arr)),
            max_local_vol=float(np.max(lv_arr)),
            option_type=option_type,
            num_qubits=pay_circ.num_qubits,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
        )


@dataclass(frozen=True)
class MultiAssetStressReport:
    """Correlated multi-asset option portfolio stress test with Greeks convexity attribution."""

    base_portfolio_value: float
    delta_vector: np.ndarray
    gamma_vector: np.ndarray
    vega_vector: np.ndarray
    rho_vector: np.ndarray
    exact_stress_pnl: np.ndarray
    taylor_delta_gamma_vega_pnl: np.ndarray
    convexity_gap_max: float
    stress_var_95: float
    stress_cvar_95: float


class QuantumMultiAssetStressTester:
    """Institutional correlated multi-asset derivative stress testing & Greeks convexity engine.

    Evaluates a book of European options across correlated spot, volatility, and rate shock
    scenarios (using Cholesky-correlated Monte Carlo or user-supplied macro stress scenarios),
    comparing exact Black-Scholes full repricing against 2nd-order Delta-Gamma-Vega-Rho
    Taylor attribution to isolate convexity / higher-order tail risk.
    """

    def __init__(
        self,
        specs: Sequence[QuantumOptionSpec],
        positions: Sequence[float],
    ) -> None:
        if len(specs) == 0 or len(specs) != len(positions):
            raise ValidationError(
                "specs and positions must be non-empty sequences of equal length."
            )
        self.specs = tuple(specs)
        self.positions = np.asarray(positions, dtype=np.float64).reshape(-1)

    @staticmethod
    def _bs_price_and_greeks(
        spec: QuantumOptionSpec, spot: float, vol: float, rate: float
    ) -> tuple[float, float, float, float, float]:
        S = max(float(spot), 1e-12)
        K = float(spec.strike)
        r = float(rate)
        q = float(spec.dividend_yield)
        T = max(float(spec.maturity), 1e-12)
        sig = max(float(vol), 1e-8)
        sqrt_t = math.sqrt(T)
        d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * sqrt_t)
        d2 = d1 - sig * sqrt_t
        nd1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
        nd2 = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))
        pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
        pdf_d2 = math.exp(-0.5 * d2 * d2) / math.sqrt(2.0 * math.pi)
        disc_r = math.exp(-r * T)
        disc_q = math.exp(-q * T)
        if spec.option_type == "european_call":
            price = S * disc_q * nd1 - K * disc_r * nd2
            delta = disc_q * nd1
            gamma = disc_q * pdf_d1 / (S * sig * sqrt_t)
            vega = S * disc_q * pdf_d1 * sqrt_t
            rho = K * T * disc_r * nd2
        elif spec.option_type == "european_put":
            price = K * disc_r * (1.0 - nd2) - S * disc_q * (1.0 - nd1)
            delta = disc_q * (nd1 - 1.0)
            gamma = disc_q * pdf_d1 / (S * sig * sqrt_t)
            vega = S * disc_q * pdf_d1 * sqrt_t
            rho = -K * T * disc_r * (1.0 - nd2)
        else:  # digital_call
            price = disc_r * nd2
            delta = disc_r * pdf_d2 / (S * sig * sqrt_t)
            gamma = -disc_r * d1 * pdf_d2 / (S * S * sig * sig * T)
            vega = -disc_r * pdf_d2 * d1 / sig
            rho = -T * disc_r * nd2 + disc_r * pdf_d2 * sqrt_t / sig
        return price, delta, gamma, vega, rho

    def stress_test(
        self,
        correlation: np.ndarray,
        *,
        n_scenarios: int = 512,
        spot_shock_vol: float = 0.08,
        vol_shock_std: float = 0.03,
        rate_shock_std: float = 0.005,
        seed: int = 42,
    ) -> MultiAssetStressReport:
        n = len(self.specs)
        corr = np.asarray(correlation, dtype=np.float64)
        if corr.shape != (n, n):
            raise ValidationError(f"correlation must have shape ({n}, {n}), got {corr.shape}.")
        corr_sym = 0.5 * (corr + corr.T) + 1e-10 * np.eye(n)
        chol = np.linalg.cholesky(corr_sym)

        base_prices = np.empty(n, dtype=np.float64)
        deltas = np.empty(n, dtype=np.float64)
        gammas = np.empty(n, dtype=np.float64)
        vegas = np.empty(n, dtype=np.float64)
        rhos = np.empty(n, dtype=np.float64)
        for i, spec in enumerate(self.specs):
            p0, d0, g0, v0, r0 = self._bs_price_and_greeks(spec, spec.spot, spec.sigma, spec.rate)
            base_prices[i] = p0
            deltas[i] = d0 * self.positions[i]
            gammas[i] = g0 * self.positions[i]
            vegas[i] = v0 * self.positions[i]
            rhos[i] = r0 * self.positions[i]
        base_val = float(np.dot(self.positions, base_prices))

        rng = np.random.default_rng(seed)
        z_spot = rng.standard_normal((int(n_scenarios), n)) @ chol.T
        # Leverage effect: negative spot shocks correlate with positive volatility spikes
        z_vol = -0.6 * z_spot + math.sqrt(1.0 - 0.36) * rng.standard_normal((int(n_scenarios), n))
        dr = rng.normal(0.0, float(rate_shock_std), size=int(n_scenarios))

        exact_pnl = np.zeros(int(n_scenarios), dtype=np.float64)
        taylor_pnl = np.zeros(int(n_scenarios), dtype=np.float64)
        for s_idx in range(int(n_scenarios)):
            v_exact = 0.0
            v_taylor = 0.0
            for i, spec in enumerate(self.specs):
                ds = spec.spot * (math.exp(float(spot_shock_vol) * z_spot[s_idx, i]) - 1.0)
                dv = float(vol_shock_std) * z_vol[s_idx, i]
                new_vol = max(spec.sigma + dv, 1e-4)
                eff_dv = new_vol - spec.sigma
                p_new, _, _, _, _ = self._bs_price_and_greeks(
                    spec, spec.spot + ds, new_vol, spec.rate + dr[s_idx]
                )
                v_exact += self.positions[i] * (p_new - base_prices[i])
                v_taylor += (
                    deltas[i] * ds
                    + 0.5 * gammas[i] * (ds * ds)
                    + vegas[i] * eff_dv
                    + rhos[i] * dr[s_idx]
                )
            exact_pnl[s_idx] = v_exact
            taylor_pnl[s_idx] = v_taylor

        losses = -exact_pnl
        var95 = float(np.quantile(losses, 0.95))
        tail = losses[losses >= var95 - 1e-12]
        cvar95 = float(np.mean(tail)) if tail.size > 0 else var95
        return MultiAssetStressReport(
            base_portfolio_value=base_val,
            delta_vector=deltas,
            gamma_vector=gammas,
            vega_vector=vegas,
            rho_vector=rhos,
            exact_stress_pnl=exact_pnl,
            taylor_delta_gamma_vega_pnl=taylor_pnl,
            convexity_gap_max=float(np.max(np.abs(exact_pnl - taylor_pnl))),
            stress_var_95=var95,
            stress_cvar_95=cvar95,
        )


@dataclass(frozen=True)
class BasketOptionResult:
    """Multi-asset basket/spread option price, variance-reduction audit, and Greeks."""

    price: float
    std_error: float
    crude_mc_std_error: float
    variance_reduction_factor: float
    geometric_control_price: float
    deltas: np.ndarray
    method: str


class MultiAssetBasketPricer:
    """Multi-asset spread & arithmetic basket option pricer with Sobol QMC + Geometric Control
    Variate.

    Implements:
    - Exact Margrabe (1978) exchange option price & analytical deltas (``margrabe_exchange``),
    - Analytical Kirk (1995) spread option approximation (``kirk_spread``),
    - Exact Gentle (1993) closed-form geometric-average basket price
    (``geometric_basket_closed_form``),
    - Randomized Sobol Quasi-Monte Carlo with exact geometric-basket control variate
      (``price_arithmetic_basket``).
    """

    @staticmethod
    def margrabe_exchange(
        s1: float,
        s2: float,
        sigma1: float,
        sigma2: float,
        rho: float,
        maturity: float,
        *,
        q1: float = 0.0,
        q2: float = 0.0,
    ) -> tuple[float, float, float]:
        """
        Exact Margrabe (1978) closed-form exchange option max(S1_T - S2_T, 0) and (delta1, delta2).
        """
        from .rough_vol_iqae import _norm_cdf

        sig = math.sqrt(max(sigma1 * sigma1 + sigma2 * sigma2 - 2.0 * rho * sigma1 * sigma2, 1e-16))
        sqrt_t = math.sqrt(maturity)
        f1 = s1 * math.exp(-q1 * maturity)
        f2 = s2 * math.exp(-q2 * maturity)
        d1 = (math.log(f1 / f2) + 0.5 * sig * sig * maturity) / (sig * sqrt_t)
        d2 = d1 - sig * sqrt_t
        n1 = _norm_cdf(d1)
        n2 = _norm_cdf(d2)
        price = float(f1 * n1 - f2 * n2)
        return price, float(math.exp(-q1 * maturity) * n1), float(-math.exp(-q2 * maturity) * n2)

    @staticmethod
    def kirk_spread(
        s1: float,
        s2: float,
        strike: float,
        sigma1: float,
        sigma2: float,
        rho: float,
        rate: float,
        maturity: float,
        *,
        q1: float = 0.0,
        q2: float = 0.0,
    ) -> float:
        """Kirk (1995) analytical spread option approximation for max(S1_T - S2_T - K, 0)."""
        from .rough_vol_iqae import _norm_cdf

        disc = math.exp(-rate * maturity)
        f1 = s1 * math.exp((rate - q1) * maturity)
        f2 = s2 * math.exp((rate - q2) * maturity)
        denom = f2 + strike
        ratio = f2 / denom
        sig_k = math.sqrt(
            max(
                sigma1 * sigma1 - 2.0 * rho * sigma1 * sigma2 * ratio + (sigma2 * ratio) ** 2, 1e-16
            )
        )
        sqrt_t = math.sqrt(maturity)
        d1 = (math.log(f1 / denom) + 0.5 * sig_k * sig_k * maturity) / (sig_k * sqrt_t)
        d2 = d1 - sig_k * sqrt_t
        return float(disc * (f1 * _norm_cdf(d1) - denom * _norm_cdf(d2)))

    @staticmethod
    def geometric_basket_closed_form(
        spots: np.ndarray,
        weights: np.ndarray,
        vols: np.ndarray,
        corr: np.ndarray,
        strike: float,
        rate: float,
        maturity: float,
        *,
        option_type: str = "call",
    ) -> float:
        """Exact closed-form price of European option on geometric basket prod_i S_i^{w_i}."""
        if not isinstance(option_type, str) or option_type.lower() not in ("call", "put"):
            raise ValidationError(f"option_type must be 'call' or 'put'; got {option_type!r}.")
        from .rough_vol_iqae import _norm_cdf

        s = np.asarray(spots, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        v = np.asarray(vols, dtype=np.float64)
        c = np.asarray(corr, dtype=np.float64)
        cov = np.outer(v, v) * c
        var_g = float(w @ cov @ w)
        sig_g = math.sqrt(max(var_g, 1e-16))
        sum_w = float(np.sum(w))
        mu_g = float(sum_w * rate - 0.5 * np.dot(w, v * v) + 0.5 * var_g)
        g0 = float(np.prod(s**w))
        fwd_g = g0 * math.exp(mu_g * maturity)
        disc = math.exp(-rate * maturity)
        sqrt_t = math.sqrt(maturity)
        d1 = (math.log(fwd_g / strike) + 0.5 * sig_g * sig_g * maturity) / (sig_g * sqrt_t)
        d2 = d1 - sig_g * sqrt_t
        if option_type.lower() == "call":
            return float(disc * (fwd_g * _norm_cdf(d1) - strike * _norm_cdf(d2)))
        return float(disc * (strike * _norm_cdf(-d2) - fwd_g * _norm_cdf(-d1)))

    def price_arithmetic_basket(
        self,
        spots: Sequence[float] | np.ndarray,
        weights: Sequence[float] | np.ndarray,
        vols: Sequence[float] | np.ndarray,
        corr: np.ndarray,
        strike: float,
        rate: float,
        maturity: float,
        *,
        option_type: str = "call",
        n_paths: int = 4096,
        seed: int = 42,
    ) -> BasketOptionResult:
        """
        Price an arithmetic multi-asset basket option via Sobol QMC + Geometric Control Variate.
        """
        if not isinstance(option_type, str) or option_type.lower() not in ("call", "put"):
            raise ValidationError(f"option_type must be 'call' or 'put'; got {option_type!r}.")
        try:
            from scipy.stats import norm, qmc
        except ImportError as exc:
            raise dependency_error("scipy", "finance") from exc

        s = np.asarray(spots, dtype=np.float64).reshape(-1)
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        v = np.asarray(vols, dtype=np.float64).reshape(-1)
        c = np.asarray(corr, dtype=np.float64)
        d = s.shape[0]
        if w.shape[0] != d or v.shape[0] != d or c.shape != (d, d):
            raise ValidationError("spots, weights, vols, and corr dimensions must match.")

        chol = np.linalg.cholesky(0.5 * (c + c.T) + 1e-12 * np.eye(d))
        m_pow = max(8, int(round(math.log2(max(n_paths, 256)))))
        sobol = qmc.Sobol(d=d, scramble=True, seed=seed)
        u = np.clip(sobol.random_base2(m=m_pow), 1e-9, 1.0 - 1e-9)
        z = norm.ppf(u) @ chol.T  # shape (N, d)

        drift = (rate - 0.5 * v * v) * maturity
        diff = v * math.sqrt(maturity)
        s_t = s[None, :] * np.exp(drift[None, :] + z * diff[None, :])
        disc = math.exp(-rate * maturity)

        arith_b = s_t @ w
        sum_w = float(np.sum(w))
        if sum_w > 1e-12 and strike > 0.0:
            w_norm = w / sum_w
            k_norm = strike / sum_w
            geom_b = sum_w * np.prod(s_t ** w_norm[None, :], axis=1)
            exact_geom = sum_w * self.geometric_basket_closed_form(
                s, w_norm, v, c, k_norm, rate, maturity, option_type=option_type
            )
        else:
            geom_b = np.prod(s_t ** w[None, :], axis=1)
            exact_geom = self.geometric_basket_closed_form(
                s, w, v, c, strike, rate, maturity, option_type=option_type
            )
        is_call = option_type.lower() == "call"
        if is_call:
            y_arith = disc * np.maximum(arith_b - strike, 0.0)
            y_geom = disc * np.maximum(geom_b - strike, 0.0)
        else:
            y_arith = disc * np.maximum(strike - arith_b, 0.0)
            y_geom = disc * np.maximum(strike - geom_b, 0.0)
        cov_yg = float(np.cov(y_arith, y_geom, ddof=1)[0, 1])
        var_g = float(np.var(y_geom, ddof=1))
        beta_cv = cov_yg / var_g if var_g > 1e-16 else 0.0

        y_cv = y_arith - beta_cv * (y_geom - exact_geom)
        price = float(np.mean(y_cv))
        se_cv = float(np.std(y_cv, ddof=1) / math.sqrt(len(y_cv)))
        se_crude = float(np.std(y_arith, ddof=1) / math.sqrt(len(y_arith)))
        vrf = float((se_crude / max(se_cv, 1e-15)) ** 2)

        # Pathwise Deltas: dPayoff/dS_i = disc * 1_{ITM} * w_i * (S_i(T) / S_i(0))
        itm = (
            (arith_b > strike).astype(np.float64)
            if is_call
            else -(arith_b < strike).astype(np.float64)
        )
        deltas = disc * np.mean((itm[:, None] * (s_t / s[None, :])) * w[None, :], axis=0)

        return BasketOptionResult(
            price=max(0.0, price),
            std_error=se_cv,
            crude_mc_std_error=se_crude,
            variance_reduction_factor=vrf,
            geometric_control_price=exact_geom,
            deltas=deltas,
            method="sobol_qmc_geometric_cv",
        )


@dataclass(frozen=True)
class PDEOptionResult:
    """Crank-Nicolson + Projected SOR PDE price, Greeks, and early-exercise / barrier audit."""

    price: float
    european_price: float
    early_exercise_premium: float
    delta: float
    gamma: float
    theta: float
    option_style: str


class AmericanBarrierPDESolver:
    """Crank-Nicolson + Projected SOR (PSOR) PDE Solver for American & Continuously Monitored
    Barrier Options.

    Solves the Black-Scholes PDE on a uniform log-spot grid ``x = ln(S)`` with second-order
    Crank-Nicolson time stepping and Brennan-Schwartz / Projected SOR free-boundary projection
    for American early exercise, plus Dirichlet knock-out boundary conditions for continuous
    Down-and-Out / Up-and-Out barrier options.
    """

    def __init__(self, *, n_space: int = 200, n_time: int = 200, omega: float = 1.25) -> None:
        if n_space < 40 or n_time < 40:
            raise ValidationError("n_space and n_time must be >= 40.")
        self.n_space = int(n_space)
        self.n_time = int(n_time)
        self.omega = float(omega)

    @staticmethod
    def _bsm_euro(
        spot: float, strike: float, r: float, q: float, sigma: float, T: float, opt: str
    ) -> float:
        from .rough_vol_iqae import _norm_cdf

        sqrt_t = math.sqrt(T)
        d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
        d2 = d1 - sigma * sqrt_t
        if opt == "call":
            return float(
                spot * math.exp(-q * T) * _norm_cdf(d1) - strike * math.exp(-r * T) * _norm_cdf(d2)
            )
        return float(
            strike * math.exp(-r * T) * _norm_cdf(-d2) - spot * math.exp(-q * T) * _norm_cdf(-d1)
        )

    @staticmethod
    def reiner_rubinstein_down_out_call(
        spot: float, strike: float, barrier: float, r: float, q: float, sigma: float, T: float
    ) -> float:
        """
        Exact Reiner-Rubinstein (1991) closed-form continuously monitored Down-and-Out Call
        for both H <= K and H > K.
        """
        from .rough_vol_iqae import _norm_cdf

        if spot <= barrier:
            return 0.0
        sig2 = sigma * sigma
        sqrt_t = math.sqrt(T)
        lam = (r - q + 0.5 * sig2) / sig2
        h_s = barrier / spot
        if barrier <= strike:
            c_bs = AmericanBarrierPDESolver._bsm_euro(spot, strike, r, q, sigma, T, "call")
            y = (
                math.log(barrier * barrier / (spot * strike)) / (sigma * sqrt_t)
                + lam * sigma * sqrt_t
            )
            c_di = spot * math.exp(-q * T) * (h_s ** (2.0 * lam)) * _norm_cdf(
                y
            ) - strike * math.exp(-r * T) * (h_s ** (2.0 * lam - 2.0)) * _norm_cdf(
                y - sigma * sqrt_t
            )
            return float(max(0.0, c_bs - c_di))
        x1 = math.log(spot / barrier) / (sigma * sqrt_t) + lam * sigma * sqrt_t
        y1 = math.log(barrier / spot) / (sigma * sqrt_t) + lam * sigma * sqrt_t
        c_do = (
            spot * math.exp(-q * T) * _norm_cdf(x1)
            - strike * math.exp(-r * T) * _norm_cdf(x1 - sigma * sqrt_t)
            - spot * math.exp(-q * T) * (h_s ** (2.0 * lam)) * _norm_cdf(y1)
            + strike
            * math.exp(-r * T)
            * (h_s ** (2.0 * lam - 2.0))
            * _norm_cdf(y1 - sigma * sqrt_t)
        )
        return float(max(0.0, c_do))

    def price_american(
        self,
        spot: float,
        strike: float,
        rate: float,
        sigma: float,
        maturity: float,
        *,
        dividend: float = 0.0,
        option_type: str = "put",
    ) -> PDEOptionResult:
        """
        Price an American Put or Call via Crank-Nicolson + Projected SOR free-boundary enforcement.
        """
        opt = option_type.lower().strip()
        if opt not in ("call", "put"):
            raise ValidationError("option_type must be 'call' or 'put'.")

        m = self.n_space
        n_t = self.n_time
        dt = float(maturity) / float(n_t)
        x0 = math.log(spot)
        span = 5.5 * sigma * math.sqrt(maturity)
        x_min, x_max = x0 - span, x0 + span
        dx = (x_max - x_min) / float(m)
        x_grid = np.linspace(x_min, x_max, m + 1, dtype=np.float64)
        s_grid = np.exp(x_grid)

        payoff = (
            np.maximum(strike - s_grid, 0.0) if opt == "put" else np.maximum(s_grid - strike, 0.0)
        )
        v = payoff.copy()

        mu = rate - dividend - 0.5 * sigma * sigma
        a_coef = 0.25 * dt * (sigma * sigma / (dx * dx) - mu / dx)
        b_coef = -0.5 * dt * (sigma * sigma / (dx * dx) + rate)
        c_coef = 0.25 * dt * (sigma * sigma / (dx * dx) + mu / dx)

        # Implicit matrix M_L has diag (1 - b_coef), sub (-a_coef), sup (-c_coef)
        diag_l = 1.0 - b_coef
        sub_l = -a_coef
        sup_l = -c_coef
        w_sor = self.omega

        v_prev = v.copy()
        for step in range(n_t):
            v_prev = v.copy()
            tau = (step + 1) * dt
            # Boundary values
            if opt == "put":
                v_lo = max(
                    strike - s_grid[0],
                    strike * math.exp(-rate * tau) - s_grid[0] * math.exp(-dividend * tau),
                )
                v_hi = 0.0
            else:
                v_lo = 0.0
                v_hi = max(
                    s_grid[-1] - strike,
                    s_grid[-1] * math.exp(-dividend * tau) - strike * math.exp(-rate * tau),
                )

            rhs = a_coef * v[:-2] + (1.0 + b_coef) * v[1:-1] + c_coef * v[2:]

            v_new = v.copy()
            v_new[0] = v_lo
            v_new[-1] = v_hi
            # Projected SOR sweep enforcing v_new >= payoff
            for _ in range(60):
                max_diff = 0.0
                for j in range(1, m):
                    gs = (rhs[j - 1] - sub_l * v_new[j - 1] - sup_l * v_new[j + 1]) / diag_l
                    val = max(payoff[j], v_new[j] + w_sor * (gs - v_new[j]))
                    diff = abs(val - v_new[j])
                    if diff > max_diff:
                        max_diff = diff
                    v_new[j] = val
                if max_diff < 1e-10:
                    break
            v = v_new

        # Interpolate at x0 = ln(spot) (exact center node m//2 when m is even, smooth when odd)
        i_lo = int(np.clip(np.searchsorted(x_grid, x0, side="right") - 1, 1, m - 2))
        i_hi = i_lo + 1
        t_frac = float((x0 - x_grid[i_lo]) / dx)
        # 4-point cubic Lagrange weights on (i_lo - 1, i_lo, i_hi, i_hi + 1)
        l_m1 = -t_frac * (t_frac - 1.0) * (t_frac - 2.0) / 6.0
        l_0 = (t_frac + 1.0) * (t_frac - 1.0) * (t_frac - 2.0) / 2.0
        l_1 = -(t_frac + 1.0) * t_frac * (t_frac - 2.0) / 2.0
        l_2 = (t_frac + 1.0) * t_frac * (t_frac - 1.0) / 6.0
        intrinsic_0 = max(strike - spot, 0.0) if opt == "put" else max(spot - strike, 0.0)
        price_val = max(
            intrinsic_0,
            float(l_m1 * v[i_lo - 1] + l_0 * v[i_lo] + l_1 * v[i_hi] + l_2 * v[i_hi + 1]),
        )
        v_prev_x0 = float(
            l_m1 * v_prev[i_lo - 1]
            + l_0 * v_prev[i_lo]
            + l_1 * v_prev[i_hi]
            + l_2 * v_prev[i_hi + 1]
        )
        euro_val = self._bsm_euro(spot, strike, rate, dividend, sigma, maturity, opt)
        # Interpolated Greeks in spot coordinates from log-spot grid
        dv_lo = (v[i_lo + 1] - v[i_lo - 1]) / (2.0 * dx)
        dv_hi = (v[i_hi + 1] - v[i_hi - 1]) / (2.0 * dx)
        dv_dx = (1.0 - t_frac) * dv_lo + t_frac * dv_hi
        d2v_lo = (v[i_lo + 1] - 2.0 * v[i_lo] + v[i_lo - 1]) / (dx * dx)
        d2v_hi = (v[i_hi + 1] - 2.0 * v[i_hi] + v[i_hi - 1]) / (dx * dx)
        d2v_dx2 = (1.0 - t_frac) * d2v_lo + t_frac * d2v_hi
        delta = float(dv_dx / spot)
        gamma = float((d2v_dx2 - dv_dx) / (spot * spot))
        theta = float((v_prev_x0 - price_val) / dt)
        return PDEOptionResult(
            price=price_val,
            european_price=euro_val,
            early_exercise_premium=max(0.0, price_val - euro_val),
            delta=delta,
            gamma=gamma,
            theta=theta,
            option_style=f"american_{opt}",
        )

    def price_down_and_out_call(
        self,
        spot: float,
        strike: float,
        barrier: float,
        rate: float,
        sigma: float,
        maturity: float,
        *,
        dividend: float = 0.0,
    ) -> PDEOptionResult:
        """
        Price a continuously monitored Down-and-Out Call via Crank-Nicolson PDE with Dirichlet
        barrier.
        """
        if barrier >= spot:
            return PDEOptionResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "down_and_out_call")
        m = self.n_space
        n_t = self.n_time
        dt = float(maturity) / float(n_t)
        x_min = math.log(barrier)
        x_max = math.log(spot) + 5.0 * sigma * math.sqrt(maturity)
        dx = (x_max - x_min) / float(m)
        x_grid = np.linspace(x_min, x_max, m + 1, dtype=np.float64)
        s_grid = np.exp(x_grid)

        v = np.maximum(s_grid - strike, 0.0)
        v[0] = 0.0

        mu = rate - dividend - 0.5 * sigma * sigma
        a_coef = 0.25 * dt * (sigma * sigma / (dx * dx) - mu / dx)
        b_coef = -0.5 * dt * (sigma * sigma / (dx * dx) + rate)
        c_coef = 0.25 * dt * (sigma * sigma / (dx * dx) + mu / dx)

        # Tridiagonal Thomas solver (exact in O(m) per time step)
        n_in = m - 1
        sub = np.full(n_in - 1, -a_coef, dtype=np.float64)
        diag = np.full(n_in, 1.0 - b_coef, dtype=np.float64)
        sup = np.full(n_in - 1, -c_coef, dtype=np.float64)

        v_prev = v.copy()
        for step in range(n_t):
            v_prev = v.copy()
            tau = (step + 1) * dt
            v_hi = max(0.0, s_grid[-1] * math.exp(-dividend * tau) - strike * math.exp(-rate * tau))
            rhs = a_coef * v[:-2] + (1.0 + b_coef) * v[1:-1] + c_coef * v[2:]
            rhs[-1] += c_coef * v_hi

            # Thomas forward sweep
            c_prime = np.empty(n_in - 1, dtype=np.float64)
            d_prime = np.empty(n_in, dtype=np.float64)
            c_prime[0] = sup[0] / diag[0]
            d_prime[0] = rhs[0] / diag[0]
            for i in range(1, n_in):
                denom = diag[i] - sub[i - 1] * c_prime[i - 1]
                if i < n_in - 1:
                    c_prime[i] = sup[i] / denom
                d_prime[i] = (rhs[i] - sub[i - 1] * d_prime[i - 1]) / denom
            sol = np.empty(n_in, dtype=np.float64)
            sol[-1] = d_prime[-1]
            for i in range(n_in - 2, -1, -1):
                sol[i] = d_prime[i] - c_prime[i] * sol[i + 1]
            v[0] = 0.0
            v[1:-1] = sol
            v[-1] = v_hi

        x0 = math.log(spot)
        price_val = float(np.interp(x0, x_grid, v))
        idx = int(np.clip(np.searchsorted(x_grid, x0), 1, m - 1))
        dv_dx = (v[idx + 1] - v[idx - 1]) / (2.0 * dx)
        d2v_dx2 = (v[idx + 1] - 2.0 * v[idx] + v[idx - 1]) / (dx * dx)
        euro_val = self._bsm_euro(spot, strike, rate, dividend, sigma, maturity, "call")
        return PDEOptionResult(
            price=price_val,
            european_price=euro_val,
            early_exercise_premium=0.0,
            delta=float(dv_dx / spot),
            gamma=float((d2v_dx2 - dv_dx) / (spot * spot)),
            theta=float((v_prev[idx] - v[idx]) / dt),
            option_style="down_and_out_call",
        )
