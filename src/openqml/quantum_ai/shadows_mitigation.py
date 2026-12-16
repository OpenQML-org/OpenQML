"""X-Twirled Robust Classical Shadows, Composite NISQ/Early-FTQC Noise, ZNE & POVM-REM.

Grounded in 2025-2026 SOTA literature:
- X-Twirled Local Robust Classical Shadows (arXiv:2603.28307, Apr 2026; Hu et al.,
  Nature Communications 16, 2943, 2025) with O(log M) Median-of-Means estimation.
- Finite-Shot Variance-Guarded Zero-Noise Extrapolation (arXiv:2605.08251, May 2026).
- Matrix-Free Factorized POVM Readout Error Mitigation (REM) with Euclidean simplex
  projection (arXiv:2503.24276; arXiv:2610.18000, Oct 2026).
"""

from __future__ import annotations

import numpy as np

from .primitives import I2, X, Y, Z


def composite_noise_kraus(p_dep: float, gamma_ad: float) -> np.ndarray:
    """Return 8 exact Kraus operators for E_dep o E_ad (sum K^dag K = I)."""
    k_ad = [
        np.array([[1.0, 0.0], [0.0, np.sqrt(max(1.0 - gamma_ad, 0.0))]], dtype=np.complex128),
        np.array([[0.0, np.sqrt(max(gamma_ad, 0.0))], [0.0, 0.0]], dtype=np.complex128),
    ]
    k_dep = [np.sqrt(max(1.0 - p_dep, 0.0)) * I2] + [
        np.sqrt(max(p_dep, 0.0) / 3.0) * p for p in (X, Y, Z)
    ]
    return np.stack([kd @ ka for kd in k_dep for ka in k_ad], axis=0)


def calibrate_robust_shadow_eigenvalues(
    cal_flips: np.ndarray,
    cal_bits: np.ndarray,
) -> np.ndarray:
    """Estimate X-twirled per-qubit shadow eigenvalues f_tilde_j (noiseless = 1/3)."""
    match = 1.0 - 2.0 * (cal_flips ^ cal_bits)
    return (1.0 / 3.0) * np.mean(match, axis=0)


def robust_classical_shadows_mom(
    bases: np.ndarray,
    bits: np.ndarray,
    paulis: np.ndarray,
    f_tilde: np.ndarray | None = None,
    flips: np.ndarray | None = None,
    n_groups: int = 9,
) -> np.ndarray:
    """Vectorized Median-of-Means estimation of M Pauli observables in O(log M) shots.

    bases:  [T, n] ints in {1:X, 2:Y, 3:Z}
    bits:   [T, n] ints in {0, 1}
    paulis: [M, n] ints in {0:I, 1:X, 2:Y, 3:Z}
    """
    t_shots, n = bases.shape
    m_obs = paulis.shape[0]
    f_use = (
        np.full(n, 1.0 / 3.0, dtype=np.float64)
        if f_tilde is None
        else np.asarray(f_tilde, dtype=np.float64)
    )
    eff_bits = bits if flips is None else (bits ^ flips)
    signs = 1.0 - 2.0 * eff_bits
    inv_f = 1.0 / np.clip(f_use, 1e-6, None)

    support = paulis != 0
    basis_match = (bases[:, None, :] == paulis[None, :, :]) | (~support[None, :, :])
    valid = np.all(basis_match, axis=2)

    vals = np.where(support[None, :, :], signs[:, None, :] * inv_f[None, None, :], 1.0)
    shots_est = np.where(valid, np.prod(vals, axis=2), 0.0)

    k_grp = min(n_groups, t_shots)
    usable = (t_shots // k_grp) * k_grp
    grouped = shots_est[:usable].reshape(k_grp, usable // k_grp, m_obs)
    return np.median(grouped.mean(axis=1), axis=0)


def zne_extrapolate(
    scales: list[float] | np.ndarray,
    values: list[float] | np.ndarray,
    variances: list[float] | np.ndarray | None = None,
    mode: str = "richardson",
) -> tuple[float, float]:
    """Richardson or Exponential Zero-Noise Extrapolation with finite-shot std tracking."""
    lam = np.asarray(scales, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if mode == "richardson":
        m = len(lam)
        gamma = np.array(
            [np.prod([lam[j] / (lam[j] - lam[k]) for j in range(m) if j != k]) for k in range(m)],
            dtype=np.float64,
        )
        est = float(np.dot(gamma, y))
        if variances is not None:
            var_arr = np.asarray(variances, dtype=np.float64)
            std = float(np.sqrt(max(float(np.dot(gamma * gamma, var_arr)), 0.0)))
        else:
            std = float("nan")
        return est, std
    if mode == "exponential":
        sign = 1.0 if y[0] >= 0 else -1.0
        pos = np.clip(sign * y, 1e-12, None)
        _, intercept = np.polyfit(lam, np.log(pos), deg=1)
        return float(sign * np.exp(intercept)), float("nan")
    raise ValueError(f"Unknown ZNE mode: {mode}")


def project_probability_simplex(v: np.ndarray) -> np.ndarray:
    """Duchi et al. O(N log N) Euclidean projection onto the probability simplex."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def factorized_povm_rem(
    probs_noisy: np.ndarray,
    cal_matrices: list[np.ndarray],
) -> np.ndarray:
    """Matrix-free Kronecker POVM Readout Error Mitigation in O(n 2^n) + simplex projection."""
    n = len(cal_matrices)
    p = np.asarray(probs_noisy, dtype=np.float64).reshape((2,) * n)
    for q, a_q in enumerate(cal_matrices):
        a_inv = np.linalg.inv(a_q)
        p = np.tensordot(a_inv, p, axes=([1], [q]))
        p = np.moveaxis(p, 0, q)
    return project_probability_simplex(p.reshape(-1))
