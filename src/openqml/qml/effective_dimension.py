"""Quantum Fisher Effective Dimension & Born-Distribution Information Geometry.

Grounded in Abbas et al. (Nature Computational Science 1, 403-409, 2021):
quantifies the genuine statistical capacity and overparameterization redundancy
of a parameterized quantum model from its exact Born measurement distribution
p_theta(y | x) = |<y | U(x, theta) | 0>|^2:

- `born_fisher_matrix`: exact classical Fisher Information Matrix (FIM) of the
  Born measurement distribution at a parameter point theta, averaged over input
  samples X.
- `effective_dimension`: exact normalized effective dimension curve
      d_{gamma, n}(M_Theta) =
          2 * log((1/V) sum_j sqrt(det(I_d + (gamma * n / (2 pi log n)) F_hat(theta_j))))
          / log(gamma * n / (2 pi log n))
  along with Fisher rank, redundant parameter count (nullspace dimension),
  eigenvalue spectrum, and normalized capacity ratio d_{gamma, n} / d.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit
from ..sim.dense import statevector


@dataclass(frozen=True)
class EffectiveDimensionReport:
    """Quantum Fisher Effective Dimension and FIM degeneracy diagnostics."""

    num_qubits: int
    num_params: int
    num_theta_samples: int
    gamma: float
    dataset_sizes: tuple[int, ...]
    effective_dimensions: tuple[float, ...]
    normalized_effective_dimensions: tuple[float, ...]
    mean_fisher_trace: float
    mean_fisher_rank: float
    redundant_param_count: int
    mean_eigenvalues: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_qubits": int(self.num_qubits),
            "num_params": int(self.num_params),
            "num_theta_samples": int(self.num_theta_samples),
            "gamma": float(self.gamma),
            "dataset_sizes": list(self.dataset_sizes),
            "effective_dimensions": [float(v) for v in self.effective_dimensions],
            "normalized_effective_dimensions": [
                float(v) for v in self.normalized_effective_dimensions
            ],
            "mean_fisher_trace": float(self.mean_fisher_trace),
            "mean_fisher_rank": float(self.mean_fisher_rank),
            "redundant_param_count": int(self.redundant_param_count),
            "mean_eigenvalues": [float(v) for v in self.mean_eigenvalues],
        }


def _born_statevector(circuit: Circuit, bindings: dict[str, float]) -> np.ndarray:
    return np.asarray(statevector(circuit.bind(bindings)), dtype=np.complex128).reshape(-1)


def _born_probs(circuit: Circuit, bindings: dict[str, float]) -> np.ndarray:
    psi = _born_statevector(circuit, bindings)
    probs = (psi.real * psi.real) + (psi.imag * psi.imag)
    return np.maximum(probs, 0.0)


def born_fisher_matrix(
    circuit: Circuit,
    inputs: np.ndarray,
    weights: Sequence[float],
    *,
    input_parameters: Sequence[str],
    weight_parameters: Sequence[str],
    eps: float = 1e-5,
    prob_floor: float = 1e-12,
) -> np.ndarray:
    """Compute the exact empirical Born-distribution Fisher Information Matrix F(theta).

    For each input x_b, computes p_theta(y | x_b) = |<y | psi(x_b, theta)>|^2 and
    its Jacobian J_b[y, k] = d p_theta(y | x_b) / d theta_k via central finite
    differences (accurate to O(eps^2) for arbitrary gate expressions), then forms:

        F(theta) = (1 / B) sum_{b=1}^B sum_{y : p > prob_floor}
                   (1 / p_theta(y | x_b)) * J_b[y]^T J_b[y].
    """
    if not isinstance(circuit, Circuit):
        raise ValidationError("circuit must be an OpenQML Circuit.")
    in_names = tuple(str(p) for p in input_parameters)
    w_names = tuple(str(p) for p in weight_parameters)
    d = len(w_names)
    if d < 1:
        raise ValidationError("weight_parameters must be non-empty.")
    x_arr = np.asarray(inputs, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr[None, :]
    if x_arr.ndim != 2 or x_arr.shape[0] < 1 or x_arr.shape[1] != len(in_names):
        raise ValidationError(
            f"inputs must have shape (B, {len(in_names)}) with B >= 1, got {x_arr.shape}."
        )
    w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w_arr.shape[0] != d or not np.all(np.isfinite(w_arr)):
        raise ValidationError(f"weights must be a finite vector of length {d}.")
    if not np.all(np.isfinite(x_arr)):
        raise ValidationError("inputs must contain only finite real values.")
    if (
        isinstance(eps, (bool, np.bool_))
        or not isinstance(eps, (int, float, np.number))
        or not math.isfinite(float(eps))
        or float(eps) <= 0.0
    ):
        raise ValidationError(f"eps must be a finite positive real number; got {eps!r}.")
    if (
        isinstance(prob_floor, (bool, np.bool_))
        or not isinstance(prob_floor, (int, float, np.number))
        or not math.isfinite(float(prob_floor))
        or float(prob_floor) <= 0.0
    ):
        raise ValidationError(
            f"prob_floor must be a finite positive real number; got {prob_floor!r}."
        )
    eps_f = float(eps)
    prob_floor_f = float(prob_floor)

    n_samples = x_arr.shape[0]
    n_outcomes = 1 << int(circuit.num_qubits)
    fim = np.zeros((d, d), dtype=np.float64)
    inv_2eps = 0.5 / eps_f

    for b in range(n_samples):
        base_bind = {name: float(val) for name, val in zip(in_names, x_arr[b], strict=False)}
        for name, val in zip(w_names, w_arr, strict=False):
            base_bind[name] = float(val)
        psi0 = _born_statevector(circuit, base_bind)
        p0 = (psi0.real * psi0.real) + (psi0.imag * psi0.imag)
        dpsi = np.empty((n_outcomes, d), dtype=np.complex128)
        for k, wname in enumerate(w_names):
            bp = dict(base_bind)
            bm = dict(base_bind)
            bp[wname] += eps_f
            bm[wname] -= eps_f
            dpsi[:, k] = (
                _born_statevector(circuit, bp) - _born_statevector(circuit, bm)
            ) * inv_2eps
        interior = p0 > prob_floor_f
        if np.any(interior):
            unit_conj = np.conj(psi0[interior]) / np.sqrt(p0[interior])
            dsqrt_p = np.real(unit_conj[:, None] * dpsi[interior, :])
            fim += 4.0 * (dsqrt_p.T @ dsqrt_p)
        boundary = ~interior
        if np.any(boundary):
            db = dpsi[boundary, :]
            fim += 4.0 * np.real(db.conj().T @ db)

    fim /= float(n_samples)
    return 0.5 * (fim + fim.T)


def effective_dimension(
    circuit: Circuit,
    inputs: np.ndarray,
    *,
    input_parameters: Sequence[str],
    weight_parameters: Sequence[str],
    dataset_sizes: Sequence[int] = (100, 1000, 10000),
    num_theta_samples: int = 16,
    gamma: float = 1.0,
    rank_tol: float = 1e-6,
    seed: int = 0,
) -> EffectiveDimensionReport:
    """Compute the Abbas et al. (2021) Quantum Fisher Effective Dimension curve."""
    if not isinstance(circuit, Circuit):
        raise ValidationError("circuit must be an OpenQML Circuit.")
    if (
        isinstance(num_theta_samples, (bool, np.bool_))
        or not isinstance(num_theta_samples, (int, np.integer))
        or int(num_theta_samples) < 1
    ):
        raise ValidationError("num_theta_samples must be an integer >= 1.")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.number))
        or float(gamma) <= 0.0
        or not math.isfinite(float(gamma))
    ):
        raise ValidationError("gamma must be a finite positive real number.")
    ns = tuple(int(n) for n in dataset_sizes)
    if not ns or any(n < 3 for n in ns):
        raise ValidationError("dataset_sizes must be non-empty integers >= 3.")

    n_theta = int(num_theta_samples)
    g_val = float(gamma)
    w_names = tuple(str(p) for p in weight_parameters)
    d = len(w_names)
    if d < 1:
        raise ValidationError("weight_parameters must be non-empty.")

    rng = np.random.default_rng(int(seed))
    fims = np.empty((n_theta, d, d), dtype=np.float64)
    traces = np.empty(n_theta, dtype=np.float64)
    for idx in range(n_theta):
        theta = rng.uniform(-math.pi, math.pi, size=d)
        f_mat = born_fisher_matrix(
            circuit,
            inputs,
            theta,
            input_parameters=input_parameters,
            weight_parameters=w_names,
        )
        fims[idx] = f_mat
        traces[idx] = float(np.trace(f_mat))

    mean_trace = float(np.mean(traces))
    if mean_trace > 1e-15:
        fims_norm = fims * (float(d) / mean_trace)
    else:
        fims_norm = np.zeros_like(fims)

    eigs_all = np.empty((n_theta, d), dtype=np.float64)
    ranks = np.empty(n_theta, dtype=np.float64)
    for idx in range(n_theta):
        ev = np.maximum(np.linalg.eigvalsh(fims_norm[idx]), 0.0)
        eigs_all[idx] = ev
        ranks[idx] = float(np.sum(ev > rank_tol))

    mean_eigs = np.mean(eigs_all, axis=0)
    mean_rank = float(np.mean(ranks))
    redundant_count = int(np.sum(mean_eigs <= rank_tol))

    eff_dims: list[float] = []
    norm_eff_dims: list[float] = []
    for n_val in ns:
        kappa = (g_val * float(n_val)) / (2.0 * math.pi * math.log(float(n_val)))
        if kappa <= 1.0:
            eff_dims.append(0.0)
            norm_eff_dims.append(0.0)
            continue
        # Log-sum-exp over sqrt(det(I + kappa * F_hat_j)) = exp(0.5 * sum log(1 + kappa * ev))
        half_log_dets = 0.5 * np.sum(np.log1p(kappa * eigs_all), axis=1)
        m_max = float(np.max(half_log_dets))
        log_mean_sqrt_det = m_max + math.log(float(np.mean(np.exp(half_log_dets - m_max))))
        d_eff = float(2.0 * log_mean_sqrt_det / math.log(kappa))
        d_eff = float(np.clip(d_eff, 0.0, float(d)))
        eff_dims.append(d_eff)
        norm_eff_dims.append(d_eff / float(d))

    return EffectiveDimensionReport(
        num_qubits=int(circuit.num_qubits),
        num_params=d,
        num_theta_samples=n_theta,
        gamma=g_val,
        dataset_sizes=ns,
        effective_dimensions=tuple(eff_dims),
        normalized_effective_dimensions=tuple(norm_eff_dims),
        mean_fisher_trace=mean_trace,
        mean_fisher_rank=mean_rank,
        redundant_param_count=redundant_count,
        mean_eigenvalues=mean_eigs,
    )


__all__ = [
    "EffectiveDimensionReport",
    "born_fisher_matrix",
    "effective_dimension",
]
