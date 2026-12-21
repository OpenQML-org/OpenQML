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
    if not np.isfinite(p_dep) or p_dep < 0.0 or p_dep > 1.0:
        raise ValueError(f"p_dep must be finite and in [0, 1]; got {p_dep!r}.")
    if not np.isfinite(gamma_ad) or gamma_ad < 0.0 or gamma_ad > 1.0:
        raise ValueError(f"gamma_ad must be finite and in [0, 1]; got {gamma_ad!r}.")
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

    if t_shots < 1:
        raise ValueError("robust_classical_shadows_mom requires at least 1 shot.")
    if n_groups < 1:
        raise ValueError(f"n_groups must be >= 1; got {n_groups!r}.")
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
    if lam.ndim != 1 or y.ndim != 1 or lam.shape != y.shape:
        raise ValueError("scales and values must be 1D arrays of matching length.")
    if not np.all(np.isfinite(lam)) or not np.all(np.isfinite(y)):
        raise ValueError("scales and values must contain only finite numbers.")
    if np.any(lam < 0.0):
        raise ValueError("Noise scale factors must be non-negative.")
    if variances is not None:
        _v = np.asarray(variances, dtype=np.float64)
        if _v.shape != y.shape or not np.all(np.isfinite(_v)) or np.any(_v < 0.0):
            raise ValueError("variances must be finite, non-negative, and match values shape.")
    if mode == "richardson":
        m = len(lam)
        if m == 0 or np.unique(lam).size != m:
            raise ValueError("Richardson ZNE requires non-empty distinct noise scale factors.")
        if m == 1:
            gamma = np.ones(1, dtype=np.float64)
        else:
            diff = lam[:, None] - lam[None, :]
            np.fill_diagonal(diff, 1.0)
            bary_w = 1.0 / np.prod(diff, axis=1)
            zero_mask = lam == 0.0
            if np.any(zero_mask):
                gamma = zero_mask.astype(np.float64)
            else:
                inv_lam = bary_w / lam
                gamma = inv_lam / float(np.sum(inv_lam))
        est = float(np.dot(gamma, y))
        if variances is not None:
            var_arr = np.asarray(variances, dtype=np.float64)
            std = float(np.sqrt(max(float(np.dot(gamma * gamma, var_arr)), 0.0)))
        else:
            std = float("nan")
        return est, std
    if mode == "exponential":
        if len(lam) < 2 or np.unique(lam).size < 2:
            raise ValueError("Exponential ZNE requires at least two distinct noise scale factors.")
        sign = 1.0 if y[0] >= 0 else -1.0
        pos = np.clip(sign * y, 1e-12, None)
        log_pos = np.log(pos)
        if variances is not None:
            var_arr = np.asarray(variances, dtype=np.float64)
            if var_arr.shape != y.shape:
                raise ValueError("variances must have the same length as values.")
            log_var = np.clip(var_arr / np.maximum(pos * pos, 1e-24), 1e-24, None)
            w = 1.0 / log_var
            s0 = float(np.sum(w))
            s1 = float(np.sum(w * lam))
            s2 = float(np.sum(w * lam * lam))
            det = max(s0 * s2 - s1 * s1, 1e-24)
            t0 = float(np.sum(w * log_pos))
            t1 = float(np.sum(w * lam * log_pos))
            intercept = (s2 * t0 - s1 * t1) / det
            var_intercept = max(s2 / det, 0.0)
            est = float(sign * np.exp(intercept))
            std = float(abs(est) * np.sqrt(var_intercept))
            return est, std
        _, intercept = np.polyfit(lam, log_pos, deg=1)
        return float(sign * np.exp(intercept)), float("nan")
    raise ValueError(f"Unknown ZNE mode: {mode}")


def project_probability_simplex(v: np.ndarray) -> np.ndarray:
    """Duchi et al. O(N log N) Euclidean projection onto the probability simplex."""
    v_arr = np.asarray(v, dtype=np.float64).ravel()
    if v_arr.size == 0:
        raise ValueError("Input vector must be non-empty.")
    if not np.all(np.isfinite(v_arr)):
        raise ValueError("Input vector must contain only finite values.")
    u = np.sort(v_arr)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, v_arr.size + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v_arr - theta, 0.0)


def factorized_povm_rem(
    probs_noisy: np.ndarray,
    cal_matrices: list[np.ndarray],
) -> np.ndarray:
    """Matrix-free Kronecker POVM Readout Error Mitigation in O(n 2^n) + simplex projection."""
    n = len(cal_matrices)
    p = np.asarray(probs_noisy, dtype=np.float64).reshape((2,) * n)
    if not np.all(np.isfinite(p)):
        raise ValueError("probs_noisy must contain only finite values.")
    for q, a_q in enumerate(cal_matrices):
        a_mat = np.asarray(a_q, dtype=np.float64)
        if a_mat.shape != (2, 2) or not np.all(np.isfinite(a_mat)):
            raise ValueError(f"Calibration matrix for qubit {q} must be a finite (2, 2) matrix.")
        if abs(float(np.linalg.det(a_mat))) <= 1e-12:
            raise ValueError(f"Calibration matrix for qubit {q} is singular or ill-conditioned.")
        a_inv = np.linalg.inv(a_mat)
        p = np.tensordot(a_inv, p, axes=([1], [q]))
        p = np.moveaxis(p, 0, q)
    return project_probability_simplex(p.reshape(-1))
