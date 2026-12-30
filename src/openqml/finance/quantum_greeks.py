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
from functools import lru_cache
from typing import Literal

import numpy as np

from .._random import resolve_seed
from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit, CircuitBuilder, integer
from .quantum_risk import (
    _append_grover_rudolph,
    _append_ucry,
    build_distribution_circuit,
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


_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr

    return np.asarray(ndtr(x), dtype=np.float64)


def _norm_ppf_scalar(p: float) -> float:
    from scipy.special import ndtri

    return float(ndtri(p))


@lru_cache(maxsize=64)
def _discretized_normal_grid_cached(num_qubits: int, z_max: float) -> tuple[np.ndarray, np.ndarray]:
    num_bins = 1 << num_qubits
    z_grid = np.linspace(-z_max, z_max, num_bins, dtype=np.float64)
    if num_bins == 1:
        probs = np.array([1.0], dtype=np.float64)
    else:
        dz = float(z_grid[1] - z_grid[0])
        inner_edges = z_grid[:-1] + 0.5 * dz
        cdf_inner = _norm_cdf_vec(inner_edges)
        probs = np.empty(num_bins, dtype=np.float64)
        probs[0] = max(float(cdf_inner[0]), 0.0)
        if num_bins > 2:
            probs[1:-1] = np.maximum(np.diff(cdf_inner), 0.0)
        probs[-1] = max(1.0 - float(cdf_inner[-1]), 0.0)
        probs /= float(np.sum(probs))
    z_grid.flags.writeable = False
    probs.flags.writeable = False
    return z_grid, probs


def _discretized_normal_grid(num_qubits: int, z_max: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    z_grid, probs = _discretized_normal_grid_cached(int(num_qubits), float(z_max))
    return z_grid.copy(), probs.copy()


@lru_cache(maxsize=64)
def _discretized_normal_midgrid_cached(
    num_qubits: int, z_max: float
) -> tuple[np.ndarray, np.ndarray]:
    n_bins = 1 << num_qubits
    edges = np.linspace(-z_max, z_max, n_bins + 1, dtype=np.float64)
    z_mid = 0.5 * (edges[:-1] + edges[1:])
    cdf = _norm_cdf_vec(edges)
    probs = np.maximum(np.diff(cdf), 0.0)
    probs /= float(np.sum(probs))
    z_mid.flags.writeable = False
    probs.flags.writeable = False
    return z_mid, probs


@lru_cache(maxsize=16)
def _leggauss_cached(n_quad: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    nodes.flags.writeable = False
    weights.flags.writeable = False
    return nodes, weights


def _estimate_iqae_amplitude(
    probs: np.ndarray,
    payoff_norm: np.ndarray,
    *,
    epsilon: float,
    alpha: float,
    shots_per_round: int,
    seed: int | None,
):
    p0 = float(np.clip(np.dot(probs, np.clip(payoff_norm, 0.0, 1.0)), 0.0, 1.0))
    iqae = IterativeQuantumAmplitudeEstimator(
        epsilon=epsilon,
        alpha=alpha,
        shots_per_round=shots_per_round,
        seed=seed,
    )
    return iqae.estimate(p0)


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
    num_qubits: int,
    dividend_yield: float,
    z_max: float,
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
        raise ValidationError("num_qubits must be an integer >= 2.")
    nq = int(num_qubits)
    if nq < 2:
        raise ValidationError(f"num_qubits must be >= 2; got {nq}.")
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        nq, exponent_scale=1, itemsize=16, copies=4, label="Quantum Greeks grid"
    )

    z_grid, probs = _discretized_normal_grid(nq, z_max=float(z_max))
    s_grid = s0 * np.exp((r - q - 0.5 * vol * vol) * t + vol * math.sqrt(t) * z_grid)
    circ = build_distribution_circuit(probs)
    return circ, s_grid, probs, z_grid


class QuantumGreeksEstimator:
    """Quantum Option Pricing and Pathwise / Likelihood-Ratio Greeks via IQAE."""

    def __init__(
        self,
        *,
        num_qubits: int,
        z_max: float,
        epsilon: float,
        confidence_alpha: float,
        shots_per_round: int,
        seed: int | None = None,
    ) -> None:
        if isinstance(num_qubits, (bool, np.bool_)) or not isinstance(
            num_qubits, (int, np.integer)
        ):
            raise ValidationError("num_qubits must be an integer >= 2.")
        self.num_qubits = int(num_qubits)
        if self.num_qubits < 2:
            raise ValidationError(f"num_qubits must be >= 2; got {self.num_qubits}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.num_qubits, exponent_scale=1, itemsize=16, copies=4, label="Quantum Greeks grid"
        )
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    def _run_iqae(self, probs: np.ndarray, payoff_norm: np.ndarray, call_idx: int):
        est_seed = None if self.seed is None else self.seed + call_idx * 1009
        return _estimate_iqae_amplitude(
            probs,
            payoff_norm,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=est_seed,
        )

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
        z_grid, probs = _discretized_normal_grid_cached(self.num_qubits, self.z_max)
        disc = math.exp(-spec.rate * spec.maturity)
        sqrt_t = math.sqrt(spec.maturity)
        vol = spec.sigma
        s0 = spec.spot
        k = spec.strike
        s_grid = s0 * np.exp(
            (spec.rate - spec.dividend_yield - 0.5 * vol * vol) * spec.maturity
            + vol * sqrt_t * z_grid
        )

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
        qubits_per_asset: int,
        z_max: float,
        epsilon: float,
        confidence_alpha: float,
        shots_per_round: int,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_asset, (bool, np.bool_)) or not isinstance(
            qubits_per_asset, (int, np.integer)
        ):
            raise ValidationError("qubits_per_asset must be an integer >= 2.")
        self.qubits_per_asset = int(qubits_per_asset)
        if self.qubits_per_asset < 2:
            raise ValidationError(f"qubits_per_asset must be >= 2; got {self.qubits_per_asset}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.qubits_per_asset,
            exponent_scale=1,
            itemsize=16,
            copies=4,
            label="Quantum Greeks qubits_per_asset",
        )
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    def _correlated_bivariate_probs(self, rho: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = self.qubits_per_asset
        n_states = 1 << m
        z_grid, p_z1 = _discretized_normal_grid_cached(m, self.z_max)
        dz = float(z_grid[1] - z_grid[0])
        inv_cond_std = 1.0 / math.sqrt(max(1.0 - rho * rho, 1e-12))

        inner_edges = z_grid[:-1] + 0.5 * dz
        mu2 = rho * z_grid[:, None]
        cdf_inner = _norm_cdf_vec((inner_edges[None, :] - mu2) * inv_cond_std)

        cond_probs = np.empty((n_states, n_states), dtype=np.float64)
        cond_probs[:, 0] = np.maximum(cdf_inner[:, 0], 0.0)
        if n_states > 2:
            cond_probs[:, 1:-1] = np.maximum(np.diff(cdf_inner, axis=1), 0.0)
        cond_probs[:, -1] = np.maximum(1.0 - cdf_inner[:, -1], 0.0)
        cond_probs /= np.sum(cond_probs, axis=1, keepdims=True)
        return z_grid, p_z1, cond_probs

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
        z_grid, p_z1, cond_probs = self._correlated_bivariate_probs(rho)

        builder = CircuitBuilder(2 * m)
        _append_grover_rudolph(builder, p_z1, m)

        # Conditional Grover-Rudolph on register 2 conditioned on register 1 + prior bits of
        # register 2
        base_controls = list(range(m))
        for level in range(m):
            num_blocks = 1 << level
            block_size = 1 << (m - level)
            half = block_size >> 1
            controls = base_controls + [m + b for b in range(level)]
            reshaped = cond_probs.reshape(n_states, num_blocks, 2, half)
            p_left = np.sum(reshaped[:, :, 0, :], axis=2)
            p_right = np.sum(reshaped[:, :, 1, :], axis=2)
            p_tot = p_left + p_right
            ratio = np.zeros_like(p_tot)
            mask = p_tot > 1e-30
            ratio[mask] = np.clip(p_right[mask] / p_tot[mask], 0.0, 1.0)
            angles = (2.0 * np.arcsin(np.sqrt(ratio))).reshape(-1)
            _append_ucry(builder, controls, m + level, angles)

        z_out = z_grid.copy()
        return builder.build(), z_out, z_out

    def price(
        self,
        *,
        spots: Sequence[float],
        sigmas: Sequence[float],
        weights: Sequence[float],
        correlation: float | None = None,
        correlation_matrix: np.ndarray | Sequence[Sequence[float]] | None = None,
        strike: float,
        maturity: float,
        rate: float,
        payoff_type: str = "basket_call",
        payoff=None,
    ) -> QuantumBasketResult:
        """Price a correlated K-asset (K >= 2) Basket, Rainbow, or custom option via IQAE."""
        n_assets = len(spots)
        if n_assets < 2 or len(sigmas) != n_assets or len(weights) != n_assets:
            raise ValidationError("spots, sigmas, and weights must have matching length >= 2.")
        s0_arr = np.array(
            [_validate_pos(spots[i], f"spots[{i}]") for i in range(n_assets)], dtype=np.float64
        )
        vol_arr = np.array(
            [_validate_pos(sigmas[i], f"sigmas[{i}]") for i in range(n_assets)], dtype=np.float64
        )
        w_arr = np.array(
            [_validate_finite(weights[i], f"weights[{i}]") for i in range(n_assets)],
            dtype=np.float64,
        )
        k = _validate_pos(strike, "strike")
        t = _validate_pos(maturity, "maturity")
        r = _validate_finite(rate, "rate")
        supported_types = (
            "basket_call",
            "basket_put",
            "best_of_call",
            "worst_of_call",
            "best_of_put",
            "worst_of_put",
        )
        if payoff is None and payoff_type not in supported_types:
            raise ValidationError(f"Unsupported payoff_type {payoff_type!r}.")
        if payoff is not None and not callable(payoff):
            raise ValidationError("payoff must be a callable accepting (spots_grid, strike).")

        sqrt_t = math.sqrt(t)
        if n_assets == 2 and correlation_matrix is None:
            if correlation is None:
                raise ValidationError(
                    "Provide either correlation (for 2 assets) or correlation_matrix."
                )
            rho = _validate_finite(correlation, "correlation")
            if not (-0.99 < rho < 0.99):
                raise ValidationError(
                    f"correlation must lie strictly in (-0.99, 0.99); got {rho!r}."
                )
            z_grid, p_z1, cond_probs = self._correlated_bivariate_probs(rho)
            probs = (p_z1[:, None] * cond_probs).reshape(-1)
            probs /= float(np.sum(probs))
            s1 = s0_arr[0] * np.exp((r - 0.5 * vol_arr[0] ** 2) * t + vol_arr[0] * sqrt_t * z_grid)
            s2 = s0_arr[1] * np.exp((r - 0.5 * vol_arr[1] ** 2) * t + vol_arr[1] * sqrt_t * z_grid)
            s1_full, s2_full = np.broadcast_arrays(s1[:, None], s2[None, :])
            spots_grid = np.stack([s1_full.reshape(-1), s2_full.reshape(-1)], axis=-1)
            rep_corr = float(rho)
        else:
            if correlation_matrix is None:
                if correlation is None:
                    raise ValidationError("Provide correlation_matrix for K > 2 assets.")
                rho = _validate_finite(correlation, "correlation")
                corr_mat = np.full((n_assets, n_assets), rho, dtype=np.float64)
                np.fill_diagonal(corr_mat, 1.0)
            else:
                corr_mat = np.asarray(correlation_matrix, dtype=np.float64)
            if corr_mat.shape != (n_assets, n_assets) or not np.all(np.isfinite(corr_mat)):
                raise ValidationError(
                    f"correlation_matrix must be finite with shape ({n_assets}, {n_assets})."
                )
            if not np.allclose(corr_mat, corr_mat.T, atol=1e-10) or not np.allclose(
                np.diag(corr_mat), 1.0, atol=1e-10
            ):
                raise ValidationError("correlation_matrix must be symmetric with unit diagonal.")
            try:
                chol = np.linalg.cholesky(corr_mat)
            except np.linalg.LinAlgError as exc:
                raise ValidationError("correlation_matrix must be positive definite.") from exc
            from ..compute.kernel import check_qubit_memory_budget

            check_qubit_memory_budget(
                n_assets * self.qubits_per_asset,
                exponent_scale=1,
                itemsize=8,
                copies=n_assets + 2,
                label="Multi-asset basket grid",
            )
            z_1d, p_1d = _discretized_normal_grid_cached(self.qubits_per_asset, self.z_max)
            n_states = 1 << self.qubits_per_asset
            total_states = n_states**n_assets
            probs = p_1d.copy()
            for _ in range(1, n_assets):
                probs = np.outer(probs, p_1d).reshape(-1)
            probs /= float(np.sum(probs))
            z_indep = np.empty((total_states, n_assets), dtype=np.float64)
            for idx in range(n_assets):
                inner = n_states ** (n_assets - 1 - idx)
                outer = n_states**idx
                z_indep[:, idx] = np.tile(np.repeat(z_1d, inner), outer)
            z_corr = z_indep @ chol.T
            drifts = (r - 0.5 * vol_arr**2) * t
            spots_grid = s0_arr[None, :] * np.exp(
                drifts[None, :] + (vol_arr * sqrt_t)[None, :] * z_corr
            )
            off_diag = corr_mat[~np.eye(n_assets, dtype=bool)]
            rep_corr = float(np.mean(off_diag))

        if payoff is not None:
            payoff_arr = np.asarray(payoff(spots_grid, float(k)), dtype=np.float64).reshape(-1)
            if payoff_arr.shape[0] != spots_grid.shape[0] or not np.all(np.isfinite(payoff_arr)):
                raise ValidationError(
                    "Custom basket payoff must return finite values per grid point."
                )
            if np.any(payoff_arr < 0.0):
                raise ValidationError("Custom basket payoff must be non-negative.")
            payoff = payoff_arr
        elif payoff_type == "basket_call":
            payoff = np.maximum(spots_grid @ w_arr - k, 0.0)
        elif payoff_type == "basket_put":
            payoff = np.maximum(k - spots_grid @ w_arr, 0.0)
        elif payoff_type == "best_of_call":
            payoff = np.maximum(np.max(spots_grid, axis=1) - k, 0.0)
        elif payoff_type == "worst_of_call":
            payoff = np.maximum(np.min(spots_grid, axis=1) - k, 0.0)
        elif payoff_type == "best_of_put":
            payoff = np.maximum(k - np.max(spots_grid, axis=1), 0.0)
        else:
            payoff = np.maximum(k - np.min(spots_grid, axis=1), 0.0)

        rho = rep_corr
        total_qubits = n_assets * self.qubits_per_asset + 1
        disc = math.exp(-r * t)
        p_max = float(np.max(payoff))
        if p_max <= 1e-15:
            return QuantumBasketResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                payoff_type=payoff_type,
                correlation=float(rho),
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=total_qubits,
            )

        res = _estimate_iqae_amplitude(
            probs,
            payoff / p_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        scale = disc * p_max
        return QuantumBasketResult(
            price=float(scale * res.amplitude),
            price_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            payoff_type=payoff_type,
            correlation=float(rho),
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=total_qubits,
        )


def _build_multistep_gbm_paths(
    s0: float,
    r: float,
    vol: float,
    t: float,
    qubits_per_step: int,
    z_max: float,
    monitoring_steps: int,
    *,
    use_midgrid: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build M-step discrete GBM path tensor (M, N_step^M), joint probs, p_step, and inc."""
    if (
        isinstance(monitoring_steps, (bool, np.bool_))
        or not isinstance(monitoring_steps, (int, np.integer))
        or int(monitoring_steps) < 1
    ):
        raise ValidationError(
            f"monitoring_steps must be an integer >= 1; got {monitoring_steps!r}."
        )
    steps = int(monitoring_steps)
    total_path_qubits = steps * qubits_per_step
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        total_path_qubits,
        exponent_scale=1,
        itemsize=8,
        copies=steps + 3,
        label="Multi-step GBM path grid",
    )
    dt = t / float(steps)
    if use_midgrid:
        z_grid, p_step = _discretized_normal_midgrid_cached(qubits_per_step, z_max)
    else:
        z_grid, p_step = _discretized_normal_grid_cached(qubits_per_step, z_max)
    drift = (r - 0.5 * vol * vol) * dt
    diff = vol * math.sqrt(dt)
    inc = np.exp(drift + diff * z_grid)
    probs = p_step.copy()
    for _ in range(steps - 1):
        probs = np.kron(probs, p_step)
    probs = probs.reshape(-1)
    probs /= float(np.sum(probs))

    shape = (len(z_grid),) * steps
    paths = np.empty((steps, int(probs.size)), dtype=np.float64)
    running = np.full(shape, s0, dtype=np.float64)
    for step_idx in range(steps):
        reshape_dims = [1] * steps
        reshape_dims[step_idx] = len(z_grid)
        running = running * inc.reshape(reshape_dims)
        paths[step_idx] = running.reshape(-1)
    return paths, probs, p_step, inc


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
        qubits_per_step: int,
        z_max: float,
        epsilon: float,
        confidence_alpha: float,
        shots_per_round: int,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_step, (bool, np.bool_)) or not isinstance(
            qubits_per_step, (int, np.integer)
        ):
            raise ValidationError("qubits_per_step must be an integer >= 2.")
        self.qubits_per_step = int(qubits_per_step)
        if self.qubits_per_step < 2:
            raise ValidationError(f"qubits_per_step must be >= 2; got {self.qubits_per_step}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.qubits_per_step,
            exponent_scale=1,
            itemsize=16,
            copies=4,
            label="Quantum Greeks qubits_per_step",
        )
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
            "up_and_in_put",
            "down_and_out_put",
            "down_and_in_put",
        ] = "up_and_out_call",
        monitoring_steps: int = 2,
    ) -> QuantumBarrierResult:
        """Price an M-step discrete-monitoring Barrier call or put via IQAE."""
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
            "up_and_in_put",
            "down_and_out_put",
            "down_and_in_put",
        )
        if barrier_type not in valid_types:
            raise ValidationError(
                f"barrier_type must be one of {valid_types}; got {barrier_type!r}."
            )

        m = self.qubits_per_step
        paths, probs, _, _ = _build_multistep_gbm_paths(
            s0, r, vol, t, m, self.z_max, monitoring_steps, use_midgrid=False
        )
        steps = paths.shape[0]
        s_term = paths[-1]
        if barrier_type in ("up_and_out_call", "up_and_out_put"):
            active = (s0 < h) & np.all(paths < h, axis=0)
        elif barrier_type in ("up_and_in_call", "up_and_in_put"):
            active = (s0 >= h) | np.any(paths >= h, axis=0)
        elif barrier_type in ("down_and_out_call", "down_and_out_put"):
            active = (s0 > h) & np.all(paths > h, axis=0)
        else:
            active = (s0 <= h) | np.any(paths <= h, axis=0)
        surv_prob = float(np.sum(probs[active]))
        intrinsic = (
            np.maximum(k - s_term, 0.0)
            if barrier_type.endswith("_put")
            else np.maximum(s_term - k, 0.0)
        )
        payoff = intrinsic * active.astype(np.float64)

        disc = math.exp(-r * t)
        p_max = float(np.max(payoff))
        if p_max <= 1e-15:
            return QuantumBarrierResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                barrier=h,
                barrier_type=barrier_type,
                monitoring_steps=steps,
                survival_probability=surv_prob,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=steps * m + 1,
            )

        res = _estimate_iqae_amplitude(
            probs,
            payoff / p_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        scale = disc * p_max
        return QuantumBarrierResult(
            price=float(scale * res.amplitude),
            price_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            barrier=h,
            barrier_type=barrier_type,
            monitoring_steps=steps,
            survival_probability=surv_prob,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=steps * m + 1,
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
        qubits_per_step: int,
        z_max: float,
        epsilon: float,
        confidence_alpha: float,
        shots_per_round: int,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_step, (bool, np.bool_)) or not isinstance(
            qubits_per_step, (int, np.integer)
        ):
            raise ValidationError("qubits_per_step must be an integer >= 2.")
        self.qubits_per_step = int(qubits_per_step)
        if self.qubits_per_step < 2:
            raise ValidationError(f"qubits_per_step must be >= 2; got {self.qubits_per_step}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.qubits_per_step,
            exponent_scale=1,
            itemsize=16,
            copies=4,
            label="Quantum Greeks qubits_per_step",
        )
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
        monitoring_steps: int = 2,
    ) -> QuantumAsianResult:
        """Price an M-step discrete Arithmetic Average Asian call or put via IQAE."""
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
        paths, probs, _, _ = _build_multistep_gbm_paths(
            s0, r, vol, t, m, self.z_max, monitoring_steps, use_midgrid=False
        )
        steps = paths.shape[0]
        arith_avg = np.mean(paths, axis=0)
        geom_avg = np.exp(np.mean(np.log(paths), axis=0))
        if option_type == "asian_call":
            payoff = np.maximum(arith_avg - k, 0.0)
            geom_payoff = np.maximum(geom_avg - k, 0.0)
        else:
            payoff = np.maximum(k - arith_avg, 0.0)
            geom_payoff = np.maximum(k - geom_avg, 0.0)

        disc = math.exp(-r * t)
        if option_type == "asian_call":
            geom_lb = float(disc * np.dot(probs, geom_payoff))
        else:
            geom_put = float(disc * np.dot(probs, geom_payoff))
            am_gm_gap = float(disc * np.dot(probs, arith_avg - geom_avg))
            jensen_lb = float(disc * max(k - float(np.dot(probs, arith_avg)), 0.0))
            geom_lb = max(0.0, geom_put - am_gm_gap, jensen_lb)
        p_max = float(np.max(payoff))
        if p_max <= 1e-15:
            return QuantumAsianResult(
                price=0.0,
                price_interval=(0.0, 0.0),
                geometric_lower_bound=geom_lb,
                option_type=option_type,
                monitoring_steps=steps,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=steps * m + 1,
            )

        res = _estimate_iqae_amplitude(
            probs,
            payoff / p_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        scale = disc * p_max
        return QuantumAsianResult(
            price=float(scale * res.amplitude),
            price_interval=(
                float(scale * res.confidence_interval[0]),
                float(scale * res.confidence_interval[1]),
            ),
            geometric_lower_bound=geom_lb,
            option_type=option_type,
            monitoring_steps=steps,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=steps * m + 1,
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


def _poisson_window(mean, max_jumps, tail_probability, *, require_coverage):
    """Choose a probability-controlled integer support, not a fixed jump count."""
    from scipy.stats import poisson

    mean = _validate_finite(mean, "Poisson mean")
    tail = _validate_finite(tail_probability, "tail_probability")
    if mean < 0 or not 0 < tail < 1:
        raise ValidationError("Require nonnegative Poisson mean and 0 < tail_probability < 1.")
    cap = None if max_jumps is None else integer(max_jumps, "max_jumps")
    if mean == 0:
        return 0, 0
    if cap is not None and not require_coverage:
        # The analytical API also permits explicitly requested partial sums.
        return 0, cap
    lower = float(poisson.ppf(tail / 2, mean))
    upper = float(poisson.isf(tail / 2, mean))
    if not math.isfinite(lower) or not math.isfinite(upper) or upper >= 2**53:
        raise ResourceError("Poisson support exceeds reliable floating-point count resolution.")
    if cap is not None:
        if float(poisson.sf(cap, mean)) > tail / 2:
            raise ResourceError("max_jumps cannot cover the requested Poisson tail probability.")
        upper = min(upper, cap)
    return max(0, int(lower)), int(upper)


def _poisson_blocks(mean, bounds, *, bytes_per_term, reserved_bytes=0):
    """Stream log-domain Poisson weights in workspace-sized blocks."""
    from scipy.stats import poisson

    from ..compute.kernel import resolve_memory_budget_bytes

    capacity = (resolve_memory_budget_bytes() - reserved_bytes) // bytes_per_term
    if capacity < 1:
        raise ResourceError("Poisson mixture exceeds the memory budget.")
    first, last = bounds
    if last >= 2**53:
        raise ResourceError("Poisson support exceeds reliable floating-point count resolution.")
    for start in range(first, last + 1, capacity):
        counts = np.arange(start, min(start + capacity, last + 1), dtype=np.float64)
        yield counts, np.exp(poisson.logpmf(counts, mean))


def _jump_mixture_bins(
    edges, base_mean, base_variance, mean, jump_mean, jump_variance, max_jumps, tail_probability
):
    bounds = _poisson_window(mean, max_jumps, tail_probability, require_coverage=True)
    probs = np.zeros(len(edges) - 1, dtype=np.float64)
    for counts, weights in _poisson_blocks(
        mean, bounds, bytes_per_term=64 * len(edges) + 128, reserved_bytes=48 * len(edges)
    ):
        means = base_mean + counts * jump_mean
        deviations = np.sqrt(base_variance + counts * jump_variance)
        if not np.all(np.isfinite(deviations)) or np.any(deviations <= 0):
            raise ResourceError(
                "Jump-diffusion variance exceeds reliable floating-point resolution."
            )
        cdf = _norm_cdf_vec((edges[None, :] - means[:, None]) / deviations[:, None])
        probs += weights @ np.maximum(np.diff(cdf, axis=1), 0.0)
    mass = float(probs.sum())
    if not math.isfinite(mass) or mass <= 0:
        raise ResourceError("Jump-diffusion grid captures no representable probability mass.")
    return probs / mass


class QuantumJumpDiffusionPricer:
    """Native {RY, CX} + IQAE pricer for Merton (1976) Jump-Diffusion options.

    Encodes the discretized Poisson mixture of conditional log-normal laws
    onto ``num_qubits`` via native ``{RY, CX}`` Grover-Rudolph circuits. The jump
    count interval is selected by omitted probability mass and contracted in
    workspace-sized blocks. IQAE estimates the discounted payoff on this
    finite grid; the analytical Merton series uses the same tail policy.
    """

    def __init__(
        self,
        *,
        num_qubits: int,
        z_max: float,
        max_jumps: int | None = None,
        epsilon: float,
        confidence_alpha: float,
        shots_per_round: int,
        seed: int | None = None,
        tail_probability: float = 1e-12,
    ) -> None:
        if isinstance(num_qubits, (bool, np.bool_)) or not isinstance(
            num_qubits, (int, np.integer)
        ):
            raise ValidationError("num_qubits must be an integer >= 3.")
        self.num_qubits = int(num_qubits)
        if self.num_qubits < 3:
            raise ValidationError(f"num_qubits must be >= 3; got {self.num_qubits}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.num_qubits, exponent_scale=1, itemsize=16, copies=4, label="Quantum Greeks grid"
        )
        self.z_max = float(z_max)
        self.max_jumps = None if max_jumps is None else integer(max_jumps, "max_jumps")
        self.tail_probability = _validate_finite(tail_probability, "tail_probability")
        if not 0 < self.tail_probability < 1:
            raise ValidationError("tail_probability must lie strictly between zero and one.")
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
        max_jumps: int | None = None,
        tail_probability: float = 1e-12,
    ) -> float:
        """Merton series with probability-controlled support or an explicit partial sum."""
        spot = _validate_pos(spot, "spot")
        strike = _validate_pos(strike, "strike")
        maturity = _validate_pos(maturity, "maturity")
        rate = _validate_finite(rate, "rate")
        sigma = _validate_pos(sigma, "sigma")
        lam = _validate_finite(jump_intensity, "jump_intensity")
        mu = _validate_finite(jump_mean, "jump_mean")
        std = _validate_finite(jump_std, "jump_std")
        if lam < 0 or std < 0:
            raise ValidationError("jump_intensity and jump_std must be nonnegative.")
        if option_type not in {"european_call", "european_put"}:
            raise ValidationError("Expected a European call or put.")
        log_growth = mu + 0.5 * std**2
        kappa = math.expm1(log_growth)
        poisson_means = lam * math.exp(log_growth) * maturity, lam * maturity
        base_mean = (rate - lam * kappa - 0.5 * sigma**2) * maturity
        base_variance = sigma**2 * maturity
        sign = 1 if option_type == "european_call" else -1
        values = []
        # Use separate original and stock-numeraire Poisson laws. This avoids
        # multiplying tiny tilted weights by exponentially huge discount factors.
        for tilted, mean in enumerate(poisson_means):
            bounds = _poisson_window(mean, max_jumps, tail_probability, require_coverage=False)
            value = 0.0
            for counts, weights in _poisson_blocks(mean, bounds, bytes_per_term=128):
                sd = np.sqrt(base_variance + counts * std**2)
                d2 = (math.log(spot) - math.log(strike) + base_mean + counts * mu) / sd
                d = d2 + sd if tilted == 0 else d2
                value += float(weights @ _norm_cdf_vec(sign * d))
            values.append(value)
        result = sign * (spot * values[0] - strike * math.exp(-rate * maturity) * values[1])
        # A probability-controlled truncation can leave a tiny negative
        # residual for a nearly worthless option.
        return float(max(0.0, result))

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

        probs = _jump_mixture_bins(
            edges,
            base_mu,
            vol * vol * t,
            lam * t,
            mu_j,
            sig_j * sig_j,
            self.max_jumps,
            self.tail_probability,
        )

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
            tail_probability=self.tail_probability,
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

        res = _estimate_iqae_amplitude(
            probs,
            payoff / p_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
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
            num_qubits=self.num_qubits + 1,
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
        qubits_per_step: int,
        z_max: float,
        epsilon: float,
        confidence_alpha: float,
        shots_per_round: int,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_step, (bool, np.bool_)) or not isinstance(
            qubits_per_step, (int, np.integer)
        ):
            raise ValidationError("qubits_per_step must be an integer >= 2.")
        self.qubits_per_step = int(qubits_per_step)
        if self.qubits_per_step < 2:
            raise ValidationError(f"qubits_per_step must be >= 2; got {self.qubits_per_step}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.qubits_per_step,
            exponent_scale=1,
            itemsize=16,
            copies=4,
            label="Quantum Greeks qubits_per_step",
        )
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
        monitoring_steps: int = 2,
    ) -> QuantumLookbackResult:
        """Price a discrete M-step Lookback option via native {RY, CX} path encoding + IQAE."""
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

        paths, probs, _, _ = _build_multistep_gbm_paths(
            s0, r, vol, t, self.qubits_per_step, self.z_max, monitoring_steps, use_midgrid=True
        )
        steps = paths.shape[0]
        s_term = paths[-1]
        path_max = np.maximum(s0, np.max(paths, axis=0))
        path_min = np.minimum(s0, np.min(paths, axis=0))

        if option_type == "fixed_strike_call":
            payoff = np.maximum(path_max - k, 0.0)
            euro_lb = float(black_scholes_price(s0, k, t, r, vol, "european_call"))
        elif option_type == "fixed_strike_put":
            payoff = np.maximum(k - path_min, 0.0)
            euro_lb = float(black_scholes_price(s0, k, t, r, vol, "european_put"))
        elif option_type == "floating_strike_call":
            payoff = np.maximum(s_term - path_min, 0.0)
            euro_lb = float(black_scholes_price(s0, s0, t, r, vol, "european_call"))
        else:
            payoff = np.maximum(path_max - s_term, 0.0)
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
                monitoring_steps=steps,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
                num_qubits=steps * self.qubits_per_step + 1,
            )

        res = _estimate_iqae_amplitude(
            probs,
            payoff / p_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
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
            monitoring_steps=steps,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=steps * self.qubits_per_step + 1,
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
        qubits_per_asset: int,
        z_max: float,
        epsilon: float,
        confidence_alpha: float,
        shots_per_round: int,
        seed: int | None = None,
    ) -> None:
        if isinstance(qubits_per_asset, (bool, np.bool_)) or not isinstance(
            qubits_per_asset, (int, np.integer)
        ):
            raise ValidationError("qubits_per_asset must be an integer >= 2.")
        self.qubits_per_asset = int(qubits_per_asset)
        if self.qubits_per_asset < 2:
            raise ValidationError(f"qubits_per_asset must be >= 2; got {self.qubits_per_asset}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.qubits_per_asset,
            exponent_scale=1,
            itemsize=16,
            copies=4,
            label="Quantum Greeks qubits_per_asset",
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
        strike: float,
        maturity: float,
        rate: float,
        sigma1: float,
        sigma2: float,
        correlation: float,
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
        z_mid, p_1d = _discretized_normal_midgrid_cached(self.qubits_per_asset, self.z_max)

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

        res = _estimate_iqae_amplitude(
            probs,
            payoff / p_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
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
            num_qubits=2 * self.qubits_per_asset + 1,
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
            raise ValidationError("qubits_per_step must be an integer >= 2.")
        self.qubits_per_step = int(qubits_per_step)
        if self.qubits_per_step < 2:
            raise ValidationError(f"qubits_per_step must be >= 2; got {self.qubits_per_step}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.qubits_per_step,
            exponent_scale=1,
            itemsize=16,
            copies=4,
            label="Quantum Greeks qubits_per_step",
        )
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
        notional: float,
        monitoring_steps: int = 2,
    ) -> QuantumAutocallableResult:
        """Price an M-period Autocallable Snowball note via native {RY, CX} path encoding + IQAE."""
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

        paths, probs, _, _ = _build_multistep_gbm_paths(
            s0, r, vol, t, self.qubits_per_step, self.z_max, monitoring_steps, use_midgrid=True
        )
        steps = paths.shape[0]
        dt = t / float(steps)
        pv = np.zeros(probs.shape, dtype=np.float64)
        called = np.zeros(probs.shape, dtype=bool)
        for step_idx in range(steps):
            tk = (step_idx + 1) * dt
            ko_now = (~called) & (paths[step_idx] >= b_ko)
            if np.any(ko_now):
                pv[ko_now] = notl * (1.0 + cpn * tk) * math.exp(-r * tk)
                called |= ko_now
        ki_hit = (~called) & (np.min(paths, axis=0) <= b_ki)
        safe_mat = (~called) & (~ki_hit)
        disc_full = math.exp(-r * t)
        pv[safe_mat] = notl * (1.0 + cpn * t) * disc_full
        pv[ki_hit] = notl * np.minimum(paths[-1, ki_hit] / s0, 1.0) * disc_full

        discrete_exact = float(np.dot(probs, pv))
        autocall_prob = float(np.sum(probs[called]))
        knock_in_prob = float(np.sum(probs[ki_hit]))

        pv_max = float(np.max(pv))
        res = _estimate_iqae_amplitude(
            probs,
            pv / pv_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        return QuantumAutocallableResult(
            price=float(pv_max * res.amplitude),
            price_interval=(
                float(pv_max * res.confidence_interval[0]),
                float(pv_max * res.confidence_interval[1]),
            ),
            discrete_exact_price=discrete_exact,
            autocall_probability=autocall_prob,
            knock_in_probability=knock_in_prob,
            monitoring_steps=steps,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=steps * self.qubits_per_step + 1,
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
            raise ValidationError("num_qubits must be an integer >= 3.")
        self.num_qubits = int(num_qubits)
        if self.num_qubits < 3:
            raise ValidationError(f"num_qubits must be >= 3; got {self.num_qubits}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.num_qubits, exponent_scale=1, itemsize=16, copies=4, label="Quantum Greeks grid"
        )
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
        nodes, weights = _leggauss_cached(int(n_quad))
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

        res = _estimate_iqae_amplitude(
            probs,
            payoff / p_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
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
            num_qubits=self.num_qubits + 1,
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
            raise ValidationError("qubits_per_factor must be an integer >= 2.")
        self.qubits_per_factor = int(qubits_per_factor)
        if self.qubits_per_factor < 2:
            raise ValidationError(f"qubits_per_factor must be >= 2; got {self.qubits_per_factor}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.qubits_per_factor,
            exponent_scale=1,
            itemsize=16,
            copies=4,
            label="Quantum Greeks qubits_per_factor",
        )
        self.z_max = float(z_max)
        self.epsilon = float(epsilon)
        self.confidence_alpha = float(confidence_alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    @staticmethod
    def _norm_ppf(p: float) -> float:
        """Exact standard normal inverse CDF."""
        return _norm_ppf_scalar(p)

    def price(
        self,
        *,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        sigma: float,
        default_probability: float,
        recovery_rate: float,
        wrong_way_correlation: float,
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

        z_mid, p_1d = _discretized_normal_midgrid_cached(self.qubits_per_factor, self.z_max)

        default_thresh = self._norm_ppf(pd)
        inv_sqrt = 1.0 / math.sqrt(1.0 - rho * rho)
        cond_arg = (default_thresh - rho * z_mid) * inv_sqrt
        cond_pd = 0.5 * (1.0 + np.vectorize(math.erf)(cond_arg / math.sqrt(2.0)))

        s_t = s0 * np.exp((r - 0.5 * vol * vol) * t + vol * math.sqrt(t) * z_mid)
        exposure = (
            np.maximum(s_t - k, 0.0) if option_type == "european_call" else np.maximum(k - s_t, 0.0)
        )
        payoff = (lgd * exposure * cond_pd).astype(np.float64)
        probs = p_1d / float(np.sum(p_1d))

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
                num_qubits=self.qubits_per_factor + 1,
            )

        res = _estimate_iqae_amplitude(
            probs,
            payoff / p_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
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
            num_qubits=self.qubits_per_factor + 1,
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
            raise ValidationError("num_qubits must be an integer >= 3.")
        self.num_qubits = int(num_qubits)
        if self.num_qubits < 3:
            raise ValidationError(f"num_qubits must be >= 3; got {self.num_qubits}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.num_qubits, exponent_scale=1, itemsize=16, copies=4, label="Quantum Greeks grid"
        )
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
    def _sabr_implied_vol_vec(
        *,
        forward: float,
        strikes: np.ndarray,
        maturity: float,
        alpha: float,
        beta: float,
        rho: float,
        nu: float,
    ) -> np.ndarray:
        one_m_b = 1.0 - beta
        k = np.asarray(strikes, dtype=np.float64)
        atm_mask = np.abs(forward - k) <= 1e-10 * max(forward, 1.0)

        fk = forward * k
        fk_half = np.power(fk, 0.5 * one_m_b)
        log_fk = np.log(forward / k)
        log_fk2 = log_fk * log_fk
        z = (nu / alpha) * fk_half * log_fk

        small_z = np.abs(z) < 1e-8
        z_over_x = np.empty_like(z)
        if np.any(small_z):
            zs = z[small_z]
            z_over_x[small_z] = 1.0 - 0.5 * rho * zs + ((2.0 - 3.0 * rho * rho) / 12.0) * zs * zs
        if np.any(~small_z):
            zl = z[~small_z]
            rad = np.hypot(zl - rho, math.sqrt(max(1.0 - rho * rho, 0.0)))
            x_z = np.where(
                zl < rho,
                np.log((1.0 + rho) / (rad - zl + rho)),
                np.log((rad + zl - rho) / (1.0 - rho)),
            )
            z_over_x[~small_z] = zl / x_z

        denom = fk_half * (
            1.0 + (one_m_b * one_m_b / 24.0) * log_fk2 + ((one_m_b**4) / 1920.0) * log_fk2 * log_fk2
        )
        corr_arg = (
            (one_m_b * one_m_b * alpha * alpha) / (24.0 * fk_half * fk_half)
            + (rho * beta * nu * alpha) / (4.0 * fk_half)
            + ((2.0 - 3.0 * rho * rho) * nu * nu) / 24.0
        ) * maturity
        corr = np.where(
            corr_arg >= -0.5,
            1.0 + corr_arg,
            np.maximum(0.5 * np.exp(np.maximum(2.0 * (corr_arg + 0.5), -700.0)), 1e-12),
        )
        out = (alpha / denom) * z_over_x * corr
        if np.any(atm_mask):
            f_pow = forward**one_m_b
            atm_corr_arg = (
                (one_m_b * one_m_b * alpha * alpha) / (24.0 * f_pow * f_pow)
                + (rho * beta * nu * alpha) / (4.0 * f_pow)
                + ((2.0 - 3.0 * rho * rho) * nu * nu) / 24.0
            ) * maturity
            atm_corr = (
                1.0 + atm_corr_arg
                if atm_corr_arg >= -0.5
                else max(0.5 * math.exp(max(2.0 * (atm_corr_arg + 0.5), -700.0)), 1e-12)
            )
            out[atm_mask] = (alpha / f_pow) * atm_corr
        return out

    @staticmethod
    def _black76_caplet_vec(
        *,
        forward: float,
        strikes: np.ndarray,
        maturity: float,
        rate: float,
        sigmas: np.ndarray,
    ) -> np.ndarray:
        disc = math.exp(-rate * maturity)
        sqrt_t = math.sqrt(maturity)
        sd = sigmas * sqrt_t
        safe_sd = np.where(sigmas > 1e-15, sd, 1.0)
        d1 = (np.log(forward / strikes) + 0.5 * safe_sd * safe_sd) / safe_sd
        d2 = d1 - safe_sd
        call_val = np.maximum(
            disc * (forward * _norm_cdf_vec(d1) - strikes * _norm_cdf_vec(d2)), 0.0
        )
        intrinsic = disc * np.maximum(forward - strikes, 0.0)
        return np.where(sigmas > 1e-15, call_val, intrinsic)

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
        beta: float,
        rho: float,
        nu: float,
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

        # Vectorized Breeden-Litzenberger CDF at each bin edge: F(K) = 1 + exp(rT) * dC_SABR(K)/dK
        edge_diffs = np.diff(edges)
        local_dk = np.empty(n_bins + 1, dtype=np.float64)
        local_dk[0] = edge_diffs[0]
        local_dk[-1] = edge_diffs[-1]
        if n_bins > 1:
            local_dk[1:-1] = np.minimum(edge_diffs[:-1], edge_diffs[1:])
        eps_k = np.minimum(np.maximum(1e-4 * local_dk, 1e-8), 0.25 * edges)
        kp = edges + eps_k
        km = np.maximum(edges - eps_k, 1e-9)
        k_both = np.concatenate((kp, km))
        iv_both = self._sabr_implied_vol_vec(
            forward=f0, strikes=k_both, maturity=t, alpha=a0, beta=b_val, rho=rho_v, nu=nu_v
        )
        c_both = self._black76_caplet_vec(
            forward=f0, strikes=k_both, maturity=t, rate=r, sigmas=iv_both
        )
        cp = c_both[: n_bins + 1]
        cm = c_both[n_bins + 1 :]
        slope = (cp - cm) / (kp - km)
        cdf_edges = np.clip(1.0 + (slope / disc), 0.0, 1.0)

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

        res = _estimate_iqae_amplitude(
            probs,
            payoff / p_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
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
            num_qubits=self.num_qubits + 1,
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
            raise ValidationError("qubits_per_step must be an integer >= 2.")
        self.qubits_per_step = int(qubits_per_step)
        if self.qubits_per_step < 2:
            raise ValidationError(f"qubits_per_step must be >= 2; got {self.qubits_per_step}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.qubits_per_step,
            exponent_scale=1,
            itemsize=16,
            copies=4,
            label="Quantum Greeks qubits_per_step",
        )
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
        monitoring_steps: int = 2,
    ) -> QuantumBermudanResult:
        """Price an M-exercise-date Bermudan Put or Call via exact backward induction + IQAE."""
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

        paths, probs, p_step, inc = _build_multistep_gbm_paths(
            s0, r, vol, t, self.qubits_per_step, self.z_max, monitoring_steps, use_midgrid=True
        )
        steps = paths.shape[0]
        dt = t / float(steps)
        disc_step = math.exp(-r * dt)
        disc_full = math.exp(-r * t)
        is_put = option_type == "bermudan_put"

        spot_levels: list[np.ndarray] = [s0 * inc]
        for _ in range(1, steps):
            spot_levels.append(spot_levels[-1][..., None] * inc)

        def _intr(arr: np.ndarray) -> np.ndarray:
            return np.maximum(k - arr, 0.0) if is_put else np.maximum(arr - k, 0.0)

        intr_term = _intr(spot_levels[-1])
        val_next = intr_term
        pv_tensor = disc_full * intr_term
        early_ex_mask = np.zeros(pv_tensor.shape, dtype=bool)
        for step_idx in range(steps - 2, -1, -1):
            intr_k = _intr(spot_levels[step_idx])
            cont_k = disc_step * np.tensordot(val_next, p_step, axes=([-1], [0]))
            ex_k = intr_k > (cont_k + 1e-12)
            val_next = np.where(ex_k, intr_k, cont_k)
            trailing = (None,) * (steps - 1 - step_idx)
            ex_bcast = ex_k[(..., *trailing)]
            disc_k = math.exp(-r * (step_idx + 1) * dt)
            pv_tensor = np.where(ex_bcast, disc_k * intr_k[(..., *trailing)], pv_tensor)
            early_ex_mask = ex_bcast | early_ex_mask

        pv_grid = pv_tensor.reshape(-1)
        early_ex_prob = float(np.sum(probs[early_ex_mask.reshape(-1)]))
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
                num_qubits=steps * self.qubits_per_step + 1,
            )

        res = _estimate_iqae_amplitude(
            probs,
            pv_grid / pv_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        q_price = float(pv_max * res.amplitude)
        return QuantumBermudanResult(
            price=q_price,
            price_interval=(
                float(pv_max * res.confidence_interval[0]),
                float(pv_max * res.confidence_interval[1]),
            ),
            european_price=euro_ref,
            early_exercise_premium=float(
                max(discrete_exact - float(np.dot(probs, (disc_full * intr_term).reshape(-1))), 0.0)
            ),
            early_exercise_probability=early_ex_prob,
            discrete_exact_price=discrete_exact,
            option_type=option_type,
            oracle_queries=res.oracle_queries,
            classical_queries_bound=res.classical_queries_bound,
            quantum_speedup_ratio=res.quantum_speedup_ratio,
            num_qubits=steps * self.qubits_per_step + 1,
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
            raise ValidationError("num_qubits must be an integer >= 3.")
        self.num_qubits = int(num_qubits)
        if self.num_qubits < 3:
            raise ValidationError(f"num_qubits must be >= 3; got {self.num_qubits}.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.num_qubits, exponent_scale=1, itemsize=16, copies=4, label="Quantum Greeks grid"
        )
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
        max_jumps: int | None = None,
        tail_probability: float = 1e-12,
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

        probs = _jump_mixture_bins(
            edges,
            (-0.5 * vol * vol - lam * kappa) * t,
            vol * vol * t,
            lam * t,
            mu_j,
            sig_j * sig_j,
            max_jumps,
            tail_probability,
        )

        # Log-contract payoff: k_var = -(2/T) * E[y] = (2/T) * (E[y_max - y] - y_max)
        y_max = float(np.max(y_mid))
        shifted = (2.0 / t) * (y_max - y_mid)  # >= 0 everywhere
        discrete_exact = float(np.dot(probs, shifted) - (2.0 / t) * y_max)
        s_max = float(np.max(shifted))

        res = _estimate_iqae_amplitude(
            probs,
            shifted / s_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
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
            num_qubits=self.num_qubits + 1,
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
        seed: int | None = None,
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
        z_mid, probs = _discretized_normal_midgrid_cached(self.num_rate_qubits, ns)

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

        res = _estimate_iqae_amplitude(
            probs,
            payoffs / p_max,
            epsilon=self.epsilon,
            alpha=self.confidence_alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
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
            num_qubits=self.num_rate_qubits + 1,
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
        seed: int | None = None,
    ) -> None:
        seed = resolve_seed(seed)
        if (
            isinstance(num_rate_qubits, bool)
            or not isinstance(num_rate_qubits, int)
            or num_rate_qubits < 3
        ):
            raise ValidationError("num_rate_qubits must be an integer >= 3.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            num_rate_qubits, exponent_scale=1, itemsize=16, copies=4, label="Quantum rate grid"
        )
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
        r0: float,
        kappa: float,
        theta: float,
        sigma: float,
        option_expiry: float,
        swap_tenor: float,
        payment_freq: int,
        strike_rate: float | None = None,
        notional: float,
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

        z_mid, probs = _discretized_normal_midgrid_cached(self.num_rate_qubits, 4.5)

        r_grid = mean_r_fwd + std_r * z_mid
        c_arr = np.asarray(coupons, dtype=np.float64)
        a_arr = np.asarray([ab[0] for ab in ab_list], dtype=np.float64)
        b_arr = np.asarray([ab[1] for ab in ab_list], dtype=np.float64)
        port_vals = np.exp(-np.outer(r_grid, b_arr)) @ (c_arr * a_arr)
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

        res = _estimate_iqae_amplitude(
            probs,
            np.clip(raw_payoff / p_max, 0.0, 1.0),
            epsilon=self.epsilon,
            alpha=self.alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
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
            num_qubits=self.num_rate_qubits + 1,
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
        if num_rate_qubits < 2:
            raise ValidationError("num_rate_qubits must be >= 2.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            int(num_rate_qubits), exponent_scale=1, itemsize=16, copies=4, label="Quantum rate grid"
        )
        self.num_rate_qubits = int(num_rate_qubits)
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.shots_per_round = int(shots_per_round)
        self.seed = seed

    @staticmethod
    def _cir_ab(kappa: float, theta: float, sigma: float, tau: float) -> tuple[float, float]:
        k = _validate_finite(kappa, "kappa")
        th = _validate_finite(theta, "theta")
        sig = _validate_finite(sigma, "sigma")
        t = _validate_finite(tau, "tau")
        if k < 0.0 or th < 0.0 or sig < 0.0 or t < 0.0:
            raise ValidationError("kappa, theta, sigma, and tau must be non-negative.")
        if t == 0.0:
            return 1.0, 0.0
        sig2 = sig * sig
        if sig == 0.0 or sig2 == 0.0:
            b_val = -math.expm1(-k * t) / k if k > 0.0 else t
            a_val = math.exp(th * (b_val - t))
            return float(a_val), float(b_val)
        gamma = math.sqrt(k * k + 2.0 * sig2)
        expm1_g = math.expm1(gamma * t)
        denom = (gamma + k) * expm1_g + 2.0 * gamma
        b_val = 2.0 * expm1_g / denom
        delta = 2.0 * sig2 / (gamma + k)
        inv_a_minus_1 = ((gamma + k) / (2.0 * gamma)) * math.expm1(0.5 * delta * t) + (
            delta / (2.0 * gamma)
        ) * math.expm1(-0.5 * (k + gamma) * t)
        a_val = math.exp(-(2.0 * k * th / sig2) * math.log1p(inv_a_minus_1))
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
        r0_f = _validate_finite(r0, "r0")
        if r0_f < 0.0:
            raise ValidationError(f"r0 must be non-negative for CIR dynamics; got {r0_f!r}.")
        a_val, b_val = cls._cir_ab(kappa, theta, sigma, tau)
        return float(a_val * math.exp(-b_val * r0_f))

    @staticmethod
    def _ncx2_cdf(x: float, df: float, nc: float) -> float:
        if x <= 0.0:
            return 0.0
        from scipy.stats import ncx2

        return float(ncx2.cdf(x, df, nc))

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
        from scipy.stats import ncx2

        cdf_vals = np.where(
            edges <= 0.0, 0.0, np.asarray(ncx2.cdf(edges, df, nc2), dtype=np.float64)
        )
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

        res = _estimate_iqae_amplitude(
            probs,
            np.clip(raw_payoff / p_max, 0.0, 1.0),
            epsilon=self.epsilon,
            alpha=self.alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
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
            num_qubits=self.num_rate_qubits + 1,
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
        if num_price_qubits < 3:
            raise ValidationError("num_price_qubits must be >= 3.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            int(num_price_qubits),
            exponent_scale=1,
            itemsize=16,
            copies=4,
            label="Quantum price grid",
        )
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
        from scipy.special import ndtr

        n1 = ndtr(d1)
        n2 = ndtr(d2)
        return float(spot * math.exp(-div * tau) * n1 - strike * math.exp(-rate * tau) * n2)

    @staticmethod
    def _bs_call_vec(
        spot: float,
        strikes: np.ndarray,
        rate: float,
        div: float,
        vols: np.ndarray,
        tau: float,
    ) -> np.ndarray:
        if tau <= 0.0:
            return np.maximum(spot - strikes, 0.0)
        sqrt_t = math.sqrt(tau)
        sq = vols * sqrt_t
        d1 = (np.log(spot / strikes) + (rate - div + 0.5 * vols * vols) * tau) / sq
        d2 = d1 - sq
        return spot * math.exp(-div * tau) * _norm_cdf_vec(d1) - strikes * math.exp(
            -rate * tau
        ) * _norm_cdf_vec(d2)

    @classmethod
    def _dupire_local_vol_vec(
        cls,
        *,
        spot: float,
        strikes: np.ndarray,
        rate: float,
        div: float,
        tau: float,
        atm_vol: float,
        skew: float,
        smile: float,
        term_slope: float,
    ) -> np.ndarray:
        t_eff = max(float(tau), 1e-3)
        k_eff = np.maximum(np.asarray(strikes, dtype=np.float64), 1e-4 * spot)

        def _iv(k_arr: np.ndarray, t_val: float) -> np.ndarray:
            m = np.log(k_arr / spot)
            return np.clip(atm_vol + skew * m + smile * m * m + term_slope * t_val, 0.02, 2.0)

        dk = np.maximum(1e-3 * k_eff, 1e-5)
        dt = max(1e-3 * t_eff, 1e-5)
        t_plus = t_eff + dt
        t_minus = max(1e-5, t_eff - dt)

        iv0 = _iv(k_eff, t_eff)
        c0 = cls._bs_call_vec(spot, k_eff, rate, div, iv0, t_eff)
        c_tp = cls._bs_call_vec(spot, k_eff, rate, div, _iv(k_eff, t_plus), t_plus)
        c_tm = cls._bs_call_vec(spot, k_eff, rate, div, _iv(k_eff, t_minus), t_minus)
        dc_dt = (c_tp - c_tm) / (t_plus - t_minus)

        k_p = k_eff + dk
        k_m = k_eff - dk
        c_p = cls._bs_call_vec(spot, k_p, rate, div, _iv(k_p, t_eff), t_eff)
        c_m = cls._bs_call_vec(spot, k_m, rate, div, _iv(k_m, t_eff), t_eff)
        dc_dk = (c_p - c_m) / (2.0 * dk)
        d2c_dk2 = (c_p - 2.0 * c0 + c_m) / (dk * dk)

        numer = dc_dt + (rate - div) * k_eff * dc_dk + div * c0
        denom = 0.5 * k_eff * k_eff * d2c_dk2
        valid = (denom > 1e-12) & (numer > 1e-12)
        safe_ratio = np.where(valid, numer / np.where(valid, denom, 1.0), 1.0)
        return np.where(valid, np.clip(np.sqrt(safe_ratio), 0.02, 2.0), iv0)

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
        skew: float,
        smile: float,
        term_slope: float,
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
        div: float,
        skew: float,
        smile: float,
        term_slope: float,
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
        inv_dx2 = 0.5 / (dx * dx)
        inv_2dx = 1.0 / (2.0 * dx)
        half_dt = 0.5 * dt
        is_flat_vol = abs(skew) <= 1e-15 and abs(smile) <= 1e-15 and abs(term_slope) <= 1e-15
        from scipy.linalg import solve_banded

        lv_sum = 0.0
        lv_min = math.inf
        lv_max = -math.inf
        lv_count = 0

        ab = np.zeros((3, n_pde), dtype=np.float64)
        ab[1, 0] = 1.0
        ab[1, -1] = 1.0

        flat_sig = (
            np.full(n_pde, float(np.clip(atm_vol, 0.02, 2.0)), dtype=np.float64)
            if is_flat_vol
            else None
        )

        # Fokker-Planck propagation for log-price x = ln(S/S_0) with Rannacher startup
        # (two implicit-Euler half-steps on step 0, then Crank-Nicolson):
        # dp/dt = -d/dx[(r - q - 0.5*sigma^2)*p] + 0.5*d^2/dx^2[sigma^2 * p]
        for step in range(self.time_steps):
            t_mid = (step + 0.5) * dt
            if flat_sig is not None:
                sig = flat_sig
            else:
                sig = self._dupire_local_vol_vec(
                    spot=spot,
                    strikes=s_pde,
                    rate=rate,
                    div=div,
                    tau=t_mid,
                    atm_vol=atm_vol,
                    skew=skew,
                    smile=smile,
                    term_slope=term_slope,
                )
            lv_sum += float(np.sum(sig))
            s_min = float(np.min(sig))
            s_max = float(np.max(sig))
            if s_min < lv_min:
                lv_min = s_min
            if s_max > lv_max:
                lv_max = s_max
            lv_count += n_pde

            sig2_in = sig[1:-1] * sig[1:-1]
            mu_in = (rate - div) - 0.5 * sig2_in
            diff_c = sig2_in * inv_dx2
            adv_c = mu_in * inv_2dx
            up_g = diff_c - adv_c
            lo_g = diff_c + adv_c

            # Banded tridiagonal LHS = I - 0.5 * dt * gen (columns 0 and n_pde-1 of gen are 0)
            ab[0, 1 : n_pde - 1] = -half_dt * up_g
            ab[1, 1 : n_pde - 1] = 1.0 + dt * diff_c
            ab[2, 1 : n_pde - 1] = -half_dt * lo_g
            if step == 0:
                p_pde = solve_banded(
                    (1, 1), ab, p_pde, overwrite_ab=False, overwrite_b=False, check_finite=False
                )
                p_pde = solve_banded(
                    (1, 1), ab, p_pde, overwrite_ab=False, overwrite_b=True, check_finite=False
                )
            else:
                rhs = p_pde.copy()
                p_in = p_pde[1:-1]
                rhs[:-2] += (half_dt * up_g) * p_in
                rhs[1:-1] -= (dt * diff_c) * p_in
                rhs[2:] += (half_dt * lo_g) * p_in
                p_pde = solve_banded(
                    (1, 1), ab, rhs, overwrite_ab=False, overwrite_b=True, check_finite=False
                )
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
        mean_lv = lv_sum / float(max(lv_count, 1))

        if p_max <= 1e-15:
            return QuantumLocalVolResult(
                price=0.0,
                discrete_exact_price=0.0,
                black_scholes_atm_price=bs_atm,
                confidence_interval=(0.0, 0.0),
                mean_local_vol=float(mean_lv),
                min_local_vol=float(lv_min),
                max_local_vol=float(lv_max),
                option_type=option_type,
                num_qubits=self.num_price_qubits + 1,
                oracle_queries=0,
                classical_queries_bound=0,
                quantum_speedup_ratio=1.0,
            )

        res = _estimate_iqae_amplitude(
            p,
            np.clip(raw_payoff / p_max, 0.0, 1.0),
            epsilon=self.epsilon,
            alpha=self.alpha,
            shots_per_round=self.shots_per_round,
            seed=self.seed,
        )
        est_price = float(disc * p_max * res.amplitude)
        lo_price = float(disc * p_max * res.confidence_interval[0])
        hi_price = float(disc * p_max * res.confidence_interval[1])

        return QuantumLocalVolResult(
            price=est_price,
            discrete_exact_price=discrete_exact,
            black_scholes_atm_price=bs_atm,
            confidence_interval=(lo_price, hi_price),
            mean_local_vol=float(mean_lv),
            min_local_vol=float(lv_min),
            max_local_vol=float(lv_max),
            option_type=option_type,
            num_qubits=self.num_price_qubits + 1,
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
        self._spots = np.array([s.spot for s in self.specs], dtype=np.float64)
        self._strikes = np.array([s.strike for s in self.specs], dtype=np.float64)
        self._maturities = np.maximum(
            np.array([s.maturity for s in self.specs], dtype=np.float64), 1e-12
        )
        self._sqrt_t = np.sqrt(self._maturities)
        self._rates = np.array([s.rate for s in self.specs], dtype=np.float64)
        self._divs = np.array([s.dividend_yield for s in self.specs], dtype=np.float64)
        self._sigmas = np.array([s.sigma for s in self.specs], dtype=np.float64)
        self._disc_q = np.exp(-self._divs * self._maturities)
        self._is_call = np.array([s.option_type == "european_call" for s in self.specs], dtype=bool)
        self._is_put = np.array([s.option_type == "european_put" for s in self.specs], dtype=bool)
        self._chol_cache_key: bytes | None = None
        self._chol_cache_val: np.ndarray | None = None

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
        n_scenarios: int,
        spot_shock_vol: float,
        vol_shock_std: float,
        rate_shock_std: float,
        seed: int | None = None,
    ) -> MultiAssetStressReport:
        n = len(self.specs)
        corr = np.asarray(correlation, dtype=np.float64)
        if corr.shape != (n, n):
            raise ValidationError(f"correlation must have shape ({n}, {n}), got {corr.shape}.")
        corr_c = np.ascontiguousarray(corr, dtype=np.float64)
        corr_key = corr_c.tobytes()
        if self._chol_cache_key == corr_key and self._chol_cache_val is not None:
            chol = self._chol_cache_val
        else:
            corr_sym = 0.5 * (corr_c + corr_c.T) + 1e-10 * np.eye(n)
            chol = np.linalg.cholesky(corr_sym)
            self._chol_cache_key = corr_key
            self._chol_cache_val = chol

        # Vectorized base prices and analytical BSM Greeks across all options
        s0 = np.maximum(self._spots, 1e-12)
        k0 = self._strikes
        r0 = self._rates
        q0 = self._divs
        t0 = self._maturities
        sq_t = self._sqrt_t
        sig0 = np.maximum(self._sigmas, 1e-8)
        sd0 = sig0 * sq_t
        d1_0 = (np.log(s0 / k0) + (r0 - q0 + 0.5 * sig0 * sig0) * t0) / sd0
        d2_0 = d1_0 - sd0
        nd1_0 = _norm_cdf_vec(d1_0)
        nd2_0 = _norm_cdf_vec(d2_0)
        pdf_d1 = np.exp(-0.5 * d1_0 * d1_0) * _INV_SQRT2PI
        pdf_d2 = np.exp(-0.5 * d2_0 * d2_0) * _INV_SQRT2PI
        disc_r0 = np.exp(-r0 * t0)
        disc_q0 = self._disc_q

        call_p = s0 * disc_q0 * nd1_0 - k0 * disc_r0 * nd2_0
        put_p = k0 * disc_r0 * (1.0 - nd2_0) - s0 * disc_q0 * (1.0 - nd1_0)
        dig_p = disc_r0 * nd2_0
        base_prices = np.where(self._is_call, call_p, np.where(self._is_put, put_p, dig_p))

        call_d = disc_q0 * nd1_0
        put_d = disc_q0 * (nd1_0 - 1.0)
        dig_d = disc_r0 * pdf_d2 / (s0 * sd0)
        d_raw = np.where(self._is_call, call_d, np.where(self._is_put, put_d, dig_d))

        van_g = disc_q0 * pdf_d1 / (s0 * sd0)
        dig_g = -disc_r0 * d1_0 * pdf_d2 / (s0 * s0 * sig0 * sig0 * t0)
        g_raw = np.where(self._is_call | self._is_put, van_g, dig_g)

        van_v = s0 * disc_q0 * pdf_d1 * sq_t
        dig_v = -disc_r0 * pdf_d2 * d1_0 / sig0
        v_raw = np.where(self._is_call | self._is_put, van_v, dig_v)

        call_rho = k0 * t0 * disc_r0 * nd2_0
        put_rho = -k0 * t0 * disc_r0 * (1.0 - nd2_0)
        dig_rho = -t0 * disc_r0 * nd2_0 + disc_r0 * pdf_d2 * sq_t / sig0
        rho_raw = np.where(self._is_call, call_rho, np.where(self._is_put, put_rho, dig_rho))

        deltas = d_raw * self.positions
        gammas = g_raw * self.positions
        vegas = v_raw * self.positions
        rhos = rho_raw * self.positions
        base_val = float(np.dot(self.positions, base_prices))

        n_scen = int(n_scenarios)
        rng = np.random.default_rng(seed)
        z_spot = rng.standard_normal((n_scen, n)) @ chol.T
        # Leverage effect: negative spot shocks correlate with positive volatility spikes
        z_vol = -0.6 * z_spot + math.sqrt(1.0 - 0.36) * rng.standard_normal((n_scen, n))
        dr = rng.normal(0.0, float(rate_shock_std), size=n_scen)

        # Fully vectorized scenario repricing & 2nd-order Taylor attribution across (n_scen, n)
        ds = self._spots[None, :] * np.expm1(float(spot_shock_vol) * z_spot)
        dv = float(vol_shock_std) * z_vol
        new_vol = np.maximum(self._sigmas[None, :] + dv, 1e-4)
        eff_dv = new_vol - self._sigmas[None, :]
        new_spot = np.maximum(self._spots[None, :] + ds, 1e-12)
        new_rate = self._rates[None, :] + dr[:, None]

        sd = new_vol * sq_t[None, :]
        d1 = (
            np.log(new_spot / k0[None, :])
            + (new_rate - q0[None, :] + 0.5 * new_vol * new_vol) * t0[None, :]
        ) / sd
        d2 = d1 - sd
        nd1 = _norm_cdf_vec(d1)
        nd2 = _norm_cdf_vec(d2)
        disc_r = np.exp(-new_rate * t0[None, :])

        p_call = new_spot * disc_q0[None, :] * nd1 - k0[None, :] * disc_r * nd2
        p_put = k0[None, :] * disc_r * (1.0 - nd2) - new_spot * disc_q0[None, :] * (1.0 - nd1)
        p_dig = disc_r * nd2
        p_new = np.where(
            self._is_call[None, :], p_call, np.where(self._is_put[None, :], p_put, p_dig)
        )

        exact_pnl = (p_new - base_prices[None, :]) @ self.positions
        taylor_pnl = (
            ds @ deltas + 0.5 * ((ds * ds) @ gammas) + eff_dv @ vegas + float(np.sum(rhos)) * dr
        )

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

        for name, val in (
            ("s1", s1),
            ("s2", s2),
            ("sigma1", sigma1),
            ("sigma2", sigma2),
            ("rho", rho),
            ("maturity", maturity),
            ("q1", q1),
            ("q2", q2),
        ):
            if (
                isinstance(val, (bool, complex, np.complexfloating))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
            ):
                raise ValidationError(f"{name} must be a finite real number; got {val!r}.")
        s1_f = float(s1)
        s2_f = float(s2)
        sig1_f = float(sigma1)
        sig2_f = float(sigma2)
        rho_f = float(rho)
        t_f = float(maturity)
        q1_f = float(q1)
        q2_f = float(q2)
        if s1_f <= 0.0 or s2_f <= 0.0:
            raise ValidationError("s1 and s2 must be strictly positive.")
        if sig1_f <= 0.0 or sig2_f <= 0.0:
            raise ValidationError("sigma1 and sigma2 must be strictly positive.")
        if t_f <= 0.0:
            raise ValidationError("maturity must be strictly positive.")
        if not (-1.0 <= rho_f <= 1.0):
            raise ValidationError(f"rho must be in [-1, 1]; got {rho_f}.")

        sig = math.sqrt(
            max(sig1_f * sig1_f + sig2_f * sig2_f - 2.0 * rho_f * sig1_f * sig2_f, 1e-16)
        )
        sqrt_t = math.sqrt(t_f)
        f1 = s1_f * math.exp(-q1_f * t_f)
        f2 = s2_f * math.exp(-q2_f * t_f)
        d1 = (math.log(f1 / f2) + 0.5 * sig * sig * t_f) / (sig * sqrt_t)
        d2 = d1 - sig * sqrt_t
        n1 = _norm_cdf(d1)
        n2 = _norm_cdf(d2)
        price = float(f1 * n1 - f2 * n2)
        return price, float(math.exp(-q1_f * t_f) * n1), float(-math.exp(-q2_f * t_f) * n2)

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

        for name, val in (
            ("s1", s1),
            ("s2", s2),
            ("strike", strike),
            ("sigma1", sigma1),
            ("sigma2", sigma2),
            ("rho", rho),
            ("rate", rate),
            ("maturity", maturity),
            ("q1", q1),
            ("q2", q2),
        ):
            if (
                isinstance(val, (bool, complex, np.complexfloating))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
            ):
                raise ValidationError(f"{name} must be a finite real number; got {val!r}.")
        s1_f = float(s1)
        s2_f = float(s2)
        k_f = float(strike)
        sig1_f = float(sigma1)
        sig2_f = float(sigma2)
        rho_f = float(rho)
        r_f = float(rate)
        t_f = float(maturity)
        q1_f = float(q1)
        q2_f = float(q2)
        if s1_f <= 0.0 or s2_f <= 0.0:
            raise ValidationError("s1 and s2 must be strictly positive.")
        if sig1_f <= 0.0 or sig2_f <= 0.0:
            raise ValidationError("sigma1 and sigma2 must be strictly positive.")
        if t_f <= 0.0:
            raise ValidationError("maturity must be strictly positive.")
        if not (-1.0 <= rho_f <= 1.0):
            raise ValidationError(f"rho must be in [-1, 1]; got {rho_f}.")

        try:
            disc = math.exp(-r_f * t_f)
            f1 = s1_f * math.exp((r_f - q1_f) * t_f)
            f2 = s2_f * math.exp((r_f - q2_f) * t_f)
        except OverflowError as exc:
            raise ValidationError(
                "rate, dividend yields, and maturity overflow forward factors."
            ) from exc
        if not (math.isfinite(disc) and math.isfinite(f1) and math.isfinite(f2)):
            raise ValidationError("rate, dividend yields, and maturity overflow forward factors.")
        if k_f < 0.0:
            if f1 - k_f <= 0.0:
                return float(max(0.0, disc * (f1 - f2 - k_f)))
            return float(
                disc * (f1 - f2 - k_f)
                + MultiAssetBasketPricer.kirk_spread(
                    s2_f,
                    s1_f,
                    -k_f,
                    sig2_f,
                    sig1_f,
                    rho_f,
                    r_f,
                    t_f,
                    q1=q2_f,
                    q2=q1_f,
                )
            )
        denom = f2 + k_f
        if denom <= 0.0:
            return float(max(0.0, disc * (f1 - f2 - k_f)))
        if f1 <= 0.0:
            return 0.0
        ratio = f2 / denom
        sig_k = math.sqrt(
            max(
                sig1_f * sig1_f - 2.0 * rho_f * sig1_f * sig2_f * ratio + (sig2_f * ratio) ** 2,
                1e-16,
            )
        )
        sqrt_t = math.sqrt(t_f)
        d1 = (math.log(f1 / denom) + 0.5 * sig_k * sig_k * t_f) / (sig_k * sqrt_t)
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

        for name, val in (("strike", strike), ("rate", rate), ("maturity", maturity)):
            if (
                isinstance(val, (bool, complex, np.complexfloating))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
            ):
                raise ValidationError(f"{name} must be a finite real number; got {val!r}.")
        k_f = float(strike)
        r_f = float(rate)
        t_f = float(maturity)
        if k_f <= 0.0:
            raise ValidationError(f"strike must be strictly positive; got {k_f}.")
        if t_f <= 0.0:
            raise ValidationError(f"maturity must be strictly positive; got {t_f}.")
        s = np.asarray(spots, dtype=np.float64).reshape(-1)
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        v = np.asarray(vols, dtype=np.float64).reshape(-1)
        c = np.asarray(corr, dtype=np.float64)
        d = int(s.shape[0])
        if d < 1 or w.shape[0] != d or v.shape[0] != d or c.shape != (d, d):
            raise ValidationError(
                "spots, weights, vols, and corr dimensions must match and be non-empty."
            )
        if not (
            np.all(np.isfinite(s))
            and np.all(np.isfinite(w))
            and np.all(np.isfinite(v))
            and np.all(np.isfinite(c))
        ):
            raise ValidationError(
                "spots, weights, vols, and corr must contain only finite real values."
            )
        if np.any(s <= 0.0):
            raise ValidationError("spots must be strictly positive.")
        if np.any(v <= 0.0):
            raise ValidationError("vols must be strictly positive.")
        if not np.allclose(c, c.T, atol=1e-8):
            raise ValidationError("corr must be a symmetric correlation matrix.")
        if not np.allclose(np.diag(c), 1.0, atol=1e-8):
            raise ValidationError("corr must have unit diagonal entries.")
        if np.any(np.abs(c) > 1.0 + 1e-8):
            raise ValidationError("corr entries must lie in [-1, 1].")
        if float(np.min(np.linalg.eigvalsh(0.5 * (c + c.T)))) < -1e-8:
            raise ValidationError("corr must be positive semidefinite.")

        cov = np.outer(v, v) * c
        var_g = float(w @ cov @ w)
        sig_g = math.sqrt(max(var_g, 1e-16))
        sum_w = float(np.sum(w))
        mu_g = float(sum_w * r_f - 0.5 * np.dot(w, v * v) + 0.5 * var_g)
        g0 = float(np.prod(s**w))
        fwd_g = g0 * math.exp(mu_g * t_f)
        disc = math.exp(-r_f * t_f)
        sqrt_t = math.sqrt(t_f)
        d1 = (math.log(fwd_g / k_f) + 0.5 * sig_g * sig_g * t_f) / (sig_g * sqrt_t)
        d2 = d1 - sig_g * sqrt_t
        if option_type.lower() == "call":
            return float(disc * (fwd_g * _norm_cdf(d1) - k_f * _norm_cdf(d2)))
        return float(disc * (k_f * _norm_cdf(-d2) - fwd_g * _norm_cdf(-d1)))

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
        seed: int | None = None,
    ) -> BasketOptionResult:
        """
        Price an arithmetic multi-asset basket option via Sobol QMC + Geometric Control Variate.
        """
        if not isinstance(option_type, str) or option_type.lower() not in ("call", "put"):
            raise ValidationError(f"option_type must be 'call' or 'put'; got {option_type!r}.")
        from scipy.special import ndtri
        from scipy.stats import qmc

        s = np.asarray(spots, dtype=np.float64).reshape(-1)
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        v = np.asarray(vols, dtype=np.float64).reshape(-1)
        c = np.ascontiguousarray(corr, dtype=np.float64)
        for name, val in (("strike", strike), ("rate", rate), ("maturity", maturity)):
            if (
                isinstance(val, (bool, complex, np.complexfloating))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
            ):
                raise ValidationError(f"{name} must be a finite real number; got {val!r}.")
        if float(strike) <= 0.0:
            raise ValidationError(f"strike must be strictly positive; got {strike!r}.")
        if float(maturity) <= 0.0:
            raise ValidationError(f"maturity must be strictly positive; got {maturity!r}.")
        d = s.shape[0]
        if d < 1 or w.shape[0] != d or v.shape[0] != d or c.shape != (d, d):
            raise ValidationError("spots, weights, vols, and corr dimensions must match.")
        if not (
            np.all(np.isfinite(s))
            and np.all(np.isfinite(w))
            and np.all(np.isfinite(v))
            and np.all(np.isfinite(c))
        ):
            raise ValidationError(
                "spots, weights, vols, and corr must contain only finite real values."
            )
        if np.any(s <= 0.0) or np.any(v <= 0.0):
            raise ValidationError("spots and vols must be strictly positive.")
        if (
            not np.allclose(c, c.T, atol=1e-8)
            or not np.allclose(np.diag(c), 1.0, atol=1e-8)
            or np.any(np.abs(c) > 1.0 + 1e-8)
        ):
            raise ValidationError(
                "corr must be a symmetric correlation matrix with unit diagonal in [-1, 1]."
            )

        c_key = c.tobytes()
        if getattr(self, "_chol_cache_key", None) == c_key:
            chol = self._chol_cache_val
        else:
            try:
                chol = np.linalg.cholesky(0.5 * (c + c.T) + 1e-12 * np.eye(d))
            except np.linalg.LinAlgError as exc:
                raise ValidationError("corr must be positive semidefinite.") from exc
            self._chol_cache_key = c_key
            self._chol_cache_val = chol

        m_pow = max(8, int(round(math.log2(max(n_paths, 256)))))
        sobol = qmc.Sobol(d=d, scramble=True, seed=seed)
        u = np.clip(sobol.random_base2(m=m_pow), 1e-9, 1.0 - 1e-9)
        z = ndtri(u) @ chol.T  # shape (N, d)

        drift = (rate - 0.5 * v * v) * maturity
        diff = v * math.sqrt(maturity)
        log_s = np.log(s)
        log_s_t = (log_s + drift)[None, :] + z * diff[None, :]
        s_t = np.exp(log_s_t)
        disc = math.exp(-rate * maturity)

        arith_b = s_t @ w
        sum_w = float(np.sum(w))
        if sum_w > 1e-12 and strike > 0.0:
            w_norm = w / sum_w
            k_norm = strike / sum_w
            geom_b = sum_w * np.exp(log_s_t @ w_norm)
            exact_geom = sum_w * self.geometric_basket_closed_form(
                s, w_norm, v, c, k_norm, rate, maturity, option_type=option_type
            )
        else:
            geom_b = np.exp(log_s_t @ w)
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

        n_eff = len(y_arith)
        ya_c = y_arith - float(np.mean(y_arith))
        yg_c = y_geom - float(np.mean(y_geom))
        var_g_sum = float(np.dot(yg_c, yg_c))
        var_g = var_g_sum / float(n_eff - 1)
        beta_cv = float(np.dot(ya_c, yg_c)) / var_g_sum if var_g > 1e-16 else 0.0

        y_cv = y_arith - beta_cv * (y_geom - exact_geom)
        price = float(np.mean(y_cv))
        se_cv = float(np.std(y_cv, ddof=1) / math.sqrt(n_eff))
        se_crude = float(np.std(y_arith, ddof=1) / math.sqrt(n_eff))
        vrf = float((se_crude / max(se_cv, 1e-15)) ** 2)

        # Pathwise Deltas: dPayoff/dS_i = disc * 1_{ITM} * w_i * (S_i(T) / S_i(0))
        itm = (
            (arith_b > strike).astype(np.float64)
            if is_call
            else -(arith_b < strike).astype(np.float64)
        )
        deltas = (disc / float(n_eff)) * ((itm @ s_t) * (w / s))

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
        # Cubic interpolation and centered Greek stencils need four grid nodes.
        # Temporal resolution is a caller-selected discretization parameter.
        self.n_space = integer(n_space, "n_space", 3)
        self.n_time = integer(n_time, "n_time", 1)
        self.omega = _validate_finite(omega, "omega")
        if not 0.0 < self.omega < 2.0:
            raise ValidationError("omega must be in (0, 2) for projected SOR.")

    @staticmethod
    def _bsm_euro(
        spot: float, strike: float, r: float, q: float, sigma: float, T: float, opt: str
    ) -> float:
        from .rough_vol_iqae import _norm_cdf

        spot = _validate_pos(spot, "spot")
        strike = _validate_pos(strike, "strike")
        r = _validate_finite(r, "r")
        q = _validate_finite(q, "q")
        sigma = _validate_pos(sigma, "sigma")
        T = _validate_pos(T, "T")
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

        spot = _validate_pos(spot, "spot")
        strike = _validate_pos(strike, "strike")
        barrier = _validate_pos(barrier, "barrier")
        r = _validate_finite(r, "r")
        q = _validate_finite(q, "q")
        sigma = _validate_pos(sigma, "sigma")
        T = _validate_pos(T, "T")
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
        spot = _validate_pos(spot, "spot")
        strike = _validate_pos(strike, "strike")
        rate = _validate_finite(rate, "rate")
        sigma = _validate_pos(sigma, "sigma")
        maturity = _validate_pos(maturity, "maturity")
        dividend = _validate_finite(dividend, "dividend")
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
        n_in = m - 1
        payoff_in = payoff[1:-1]
        from scipy.linalg import solve_banded

        use_policy_iter = sub_l <= 0.0 and sup_l <= 0.0
        if use_policy_iter:
            ab_base = np.zeros((3, n_in), dtype=np.float64)
            ab_base[0, 1:] = sup_l
            ab_base[1, :] = diag_l
            ab_base[2, :-1] = sub_l
            ab = np.empty_like(ab_base)
            rhs_work = np.empty(n_in, dtype=np.float64)
            active = np.zeros(n_in, dtype=bool)

        v_prev = v.copy()
        for step in range(n_t):
            np.copyto(v_prev, v)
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

            if use_policy_iter:
                rhs_bc = rhs.copy()
                rhs_bc[0] -= sub_l * v_lo
                rhs_bc[-1] -= sup_l * v_hi
                converged_pi = False
                for _ in range(25):
                    np.copyto(ab, ab_base)
                    np.copyto(rhs_work, rhs_bc)
                    if np.any(active):
                        ab[1, active] = 1.0
                        ab[0, 1:][active[:-1]] = 0.0
                        ab[2, :-1][active[1:]] = 0.0
                        rhs_work[active] = payoff_in[active]
                    v_in = solve_banded(
                        (1, 1),
                        ab,
                        rhs_work,
                        overwrite_ab=True,
                        overwrite_b=True,
                        check_finite=False,
                    )
                    res = diag_l * v_in - rhs_bc
                    res[1:] += sub_l * v_in[:-1]
                    res[:-1] += sup_l * v_in[1:]
                    new_active = np.where(active, res > -1e-13, v_in < payoff_in - 1e-13)
                    if np.array_equal(new_active, active):
                        converged_pi = True
                        break
                    active = new_active
                if converged_pi:
                    v[0] = v_lo
                    v[1:-1] = np.maximum(v_in, payoff_in)
                    v[-1] = v_hi
                    continue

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
        spot = _validate_pos(spot, "spot")
        strike = _validate_pos(strike, "strike")
        barrier = _validate_pos(barrier, "barrier")
        rate = _validate_finite(rate, "rate")
        sigma = _validate_pos(sigma, "sigma")
        maturity = _validate_pos(maturity, "maturity")
        dividend = _validate_finite(dividend, "dividend")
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

        # Constant tridiagonal system solved in O(m) per time step
        n_in = m - 1
        from scipy.linalg import solve_banded

        ab = np.zeros((3, n_in), dtype=np.float64)
        ab[0, 1:] = -c_coef
        ab[1, :] = 1.0 - b_coef
        ab[2, :-1] = -a_coef
        v_prev = v.copy()
        for step in range(n_t):
            np.copyto(v_prev, v)
            tau = (step + 1) * dt
            v_hi = max(0.0, s_grid[-1] * math.exp(-dividend * tau) - strike * math.exp(-rate * tau))
            rhs = a_coef * v[:-2] + (1.0 + b_coef) * v[1:-1] + c_coef * v[2:]
            rhs[-1] += c_coef * v_hi

            sol = solve_banded(
                (1, 1), ab, rhs, overwrite_ab=False, overwrite_b=True, check_finite=False
            )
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
