"""Bures-Wasserstein Quantum Flow Matching, Measurement-Based Quantum Diffusion & QNTK Spectral
Dynamics.

Implements 2025-2026 breakthroughs for non-autoregressive continuous-time quantum generation
and feature-learning diagnostics:
- Bures-Wasserstein positive-cone geodesic flow matching & Lyapunov Bures metric norm
  (BuresTomFlow, NeurIPS 2026, arXiv:2612.17362; Quantum Flow Matching, arXiv:2508.12413)
- Continuous-time weak-measurement quantum Fokker-Planck Lindblad diffusion & purity-preserving
  reverse unitary quantum score matching (arXiv:2508.08799)
- Exact 2-replica & 4-replica QSP-QNTK spectral laws & finite-width dQNTK meta-kernel velocity
  (arXiv:2608.28828; Quantum 10, 2118, arXiv:2508.04498; arXiv:2503.01966)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov


@dataclass(frozen=True, slots=True)
class BuresGeodesicResult:
    """Result of closed-form Bures-Wasserstein geodesic interpolation between density matrices."""

    rho_t: np.ndarray
    tangent_velocity: np.ndarray
    bures_velocity_norm: float
    bures_distance_endpoints: float
    trace_error: float
    min_eigenvalue: float


@dataclass(frozen=True, slots=True)
class QuantumDiffusionResult:
    """Result of forward weak-measurement Lindblad diffusion and reverse unitary score step."""

    rho_t: np.ndarray
    purity: float
    trace_dist_to_mixed: float
    trace_error: float


@dataclass(frozen=True, slots=True)
class QNTKSpectralResult:
    """Spectral and finite-width feature-learning diagnostics of a QNTK Gram matrix."""

    gram: np.ndarray
    eigenvalues: np.ndarray
    eta_crit: float
    condition_number: float
    slow_timescale: float
    linear_delta_residual: np.ndarray
    dqntk_delta_residual: np.ndarray
    dqntk_correction_norm: float


def _sym_hermitian(mat: np.ndarray) -> np.ndarray:
    return 0.5 * (mat + mat.conj().T)


def _psd_sqrt(rho: np.ndarray, reg: float = 1e-12) -> np.ndarray:
    evals, evecs = np.linalg.eigh(_sym_hermitian(rho))
    evals_clipped = np.maximum(evals, reg)
    return (evecs * np.sqrt(evals_clipped)) @ evecs.conj().T


def _psd_inv_sqrt(rho: np.ndarray, reg: float = 1e-12) -> np.ndarray:
    evals, evecs = np.linalg.eigh(_sym_hermitian(rho))
    evals_clipped = np.maximum(evals, reg)
    return (evecs * (1.0 / np.sqrt(evals_clipped))) @ evecs.conj().T


def bures_metric_norm(rho: np.ndarray, tangent: np.ndarray, *, reg: float = 1e-10) -> float:
    """Compute the Bures Riemannian norm ||X||_{rho,B} = sqrt(0.5 * Tr(X L_rho(X)))."""
    rho_h = _sym_hermitian(np.asarray(rho, dtype=np.complex128))
    d = rho_h.shape[0]
    rho_reg = rho_h + reg * np.eye(d, dtype=np.complex128)
    X = _sym_hermitian(np.asarray(tangent, dtype=np.complex128))
    # Solve rho L + L rho = 2 X  <=>  (-rho) L + L (-rho) = -2 X
    L = solve_continuous_lyapunov(-rho_reg, -2.0 * X)
    val = float(np.real(0.5 * np.trace(X @ L)))
    return float(np.sqrt(max(val, 0.0)))


def bures_wasserstein_geodesic(
    rho0: np.ndarray,
    rho1: np.ndarray,
    t: float,
    *,
    reg: float = 1e-12,
) -> BuresGeodesicResult:
    """Closed-form Bures-Wasserstein geodesic transport on the positive cone with trace-1
    projection.
    """
    r0 = _sym_hermitian(np.asarray(rho0, dtype=np.complex128))
    r1 = _sym_hermitian(np.asarray(rho1, dtype=np.complex128))
    d = r0.shape[0]
    eye = np.eye(d, dtype=np.complex128)

    r0_sqrt = _psd_sqrt(r0, reg=reg)
    r0_inv_sqrt = _psd_inv_sqrt(r0, reg=reg)
    mid = _sym_hermitian(r0_sqrt @ r1 @ r0_sqrt)
    mid_sqrt = _psd_sqrt(mid, reg=reg)
    T_map = _sym_hermitian(r0_inv_sqrt @ mid_sqrt @ r0_inv_sqrt)

    fidelity_sqrt = float(np.real(np.trace(mid_sqrt)))
    bures_dist = float(np.sqrt(max(2.0 * (1.0 - min(fidelity_sqrt, 1.0)), 0.0)))

    M_t = (1.0 - t) * eye + t * T_map
    rho_tilde = _sym_hermitian(M_t @ r0 @ M_t)
    tr_tilde = float(np.real(np.trace(rho_tilde)))
    rho_t = rho_tilde / tr_tilde

    # Exact derivative of normalized path rho_t = rho_tilde / Tr(rho_tilde)
    dM = T_map - eye
    drho_tilde = _sym_hermitian(dM @ r0 @ M_t + M_t @ r0 @ dM)
    dtr = float(np.real(np.trace(drho_tilde)))
    vel = _sym_hermitian((drho_tilde - dtr * rho_t) / tr_tilde)
    vel = vel - (np.trace(vel) / d) * eye

    bures_vel_norm = bures_metric_norm(rho_t, vel)
    min_eig = float(np.min(np.linalg.eigvalsh(rho_t)))
    trace_err = abs(float(np.real(np.trace(rho_t))) - 1.0)
    return BuresGeodesicResult(
        rho_t=rho_t,
        tangent_velocity=vel,
        bures_velocity_norm=bures_vel_norm,
        bures_distance_endpoints=bures_dist,
        trace_error=trace_err,
        min_eigenvalue=min_eig,
    )


def quantum_diffusion_forward_lindblad(
    rho0: np.ndarray,
    t: float,
    *,
    gamma: float = 1.0,
) -> QuantumDiffusionResult:
    """Exact forward quantum Fokker-Planck depolarization under local single-qubit weak Pauli
    measurements.
    """
    r0 = _sym_hermitian(np.asarray(rho0, dtype=np.complex128))
    dim = r0.shape[0]
    n_qubits = int(round(np.log2(dim)))
    if (1 << n_qubits) != dim:
        raise ValueError("rho0 dimension must be a power of 2")

    # Independent single-qubit local depolarization rate (4 * gamma) / (3 * n) per qubit
    p_keep = float(np.exp(-(4.0 * gamma * t) / (3.0 * max(n_qubits, 1))))

    # Apply local depolarizing channel E_j(rho) = p_keep * rho + (1 - p_keep) * Tr_j(rho) otimes I/2
    rho = r0.copy()
    for q in range(n_qubits):
        tensor = rho.reshape([2] * (2 * n_qubits))
        traced = np.trace(tensor, axis1=q, axis2=q + n_qubits)
        # Re-insert maximally mixed qubit I/2 at axes (q, q + n_qubits)
        expanded = np.tensordot(traced, np.eye(2, dtype=np.complex128) / 2.0, axes=0)
        # Move the two new axes from end to (q, q + n_qubits)
        # Current order: remaining (n-1) bra, remaining (n-1) ket, new_bra, new_ket
        rem = n_qubits - 1
        perm = (
            list(range(0, q))
            + [2 * rem]
            + list(range(q, rem))
            + list(range(rem, rem + q))
            + [2 * rem + 1]
            + list(range(rem + q, 2 * rem))
        )
        depol_part = expanded.transpose(perm).reshape(dim, dim)
        rho = _sym_hermitian(p_keep * rho + (1.0 - p_keep) * depol_part)

    purity = float(np.real(np.trace(rho @ rho)))
    mixed = np.eye(dim, dtype=np.complex128) / dim
    svals = np.linalg.svd(rho - mixed, compute_uv=False)
    trace_dist = float(0.5 * np.sum(svals))
    trace_err = abs(float(np.real(np.trace(rho))) - 1.0)
    return QuantumDiffusionResult(
        rho_t=rho,
        purity=purity,
        trace_dist_to_mixed=trace_dist,
        trace_error=trace_err,
    )


def quantum_score_matching_reverse_step(
    psi_t: np.ndarray,
    h_control: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Purity-preserving reverse score-matching unitary step |psi_{t-dt}> = exp(-i H_ctrl dt)
    |psi_t>.
    """
    psi = np.asarray(psi_t, dtype=np.complex128)
    H = _sym_hermitian(np.asarray(h_control, dtype=np.complex128))
    U = expm(-1j * H * float(dt))
    out = U @ psi
    return out / np.linalg.norm(out)


def qsp_analytic_qntk(
    x: np.ndarray,
    y: np.ndarray,
    *,
    depth: int,
    n_params: int | None = None,
) -> np.ndarray:
    """Exact 2-replica mean QNTK for depth-d QSP: (M/4) * (cos^d(alpha-beta) +
    cos^d(alpha+beta)).
    """
    x_arr = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    y_arr = np.clip(np.asarray(y, dtype=np.float64), -1.0, 1.0)
    m = int(n_params if n_params is not None else depth + 1)
    alpha = np.arccos(x_arr)[:, None]
    beta = np.arccos(y_arr)[None, :]
    return (m / 4.0) * (np.cos(alpha - beta) ** depth + np.cos(alpha + beta) ** depth)


def analyze_qntk_and_dqntk(
    jacobian: np.ndarray,
    hessian_theta: np.ndarray,
    residuals: np.ndarray,
    *,
    eta: float,
) -> QNTKSpectralResult:
    """Compute QNTK Gram spectrum, stability bounds, and 2nd-order finite-width dQNTK update.

    Parameters
    ----------
    jacobian : ndarray of shape (N_samples, N_params)
        Jacobian J_{i,l} = df(x_i) / dtheta_l.
    hessian_theta : ndarray of shape (N_samples, N_params, N_params)
        Second-derivative tensor H_{i,l1,l2} = d^2 f(x_i) / (dtheta_{l1} dtheta_{l2}).
    residuals : ndarray of shape (N_samples,)
        Current prediction residuals eps_i = f(x_i) - y_i.
    eta : float
        Gradient descent learning rate.
    """
    J = np.asarray(jacobian, dtype=np.float64)
    H = np.asarray(hessian_theta, dtype=np.float64)
    eps = np.asarray(residuals, dtype=np.float64)

    K = J @ J.T
    K = 0.5 * (K + K.T)
    evals = np.linalg.eigvalsh(K)
    lam_max = float(max(evals[-1], 1e-15))
    pos_evals = evals[evals > 1e-12]
    lam_min = float(pos_evals[0]) if pos_evals.size > 0 else 1e-12
    eta_crit = 2.0 / lam_max
    kappa = lam_max / lam_min
    tau_slow = 2.0 * kappa

    # First-order frozen-kernel residual update: delta_eps_lin = -eta * K @ eps
    delta_lin = -eta * (K @ eps)

    # Second-order dQNTK (quantum meta-kernel) correction:
    # g = J^T @ eps (parameter gradient); delta_theta = -eta * g
    # 0.5 * sum_{l1,l2} H_{i,l1,l2} delta_theta_{l1} delta_theta_{l2}
    g = J.T @ eps
    delta_theta = -eta * g
    quad_corr = 0.5 * np.einsum("ijk,j,k->i", H, delta_theta, delta_theta)
    delta_dqntk = delta_lin + quad_corr

    return QNTKSpectralResult(
        gram=K,
        eigenvalues=evals,
        eta_crit=eta_crit,
        condition_number=kappa,
        slow_timescale=tau_slow,
        linear_delta_residual=delta_lin,
        dqntk_delta_residual=delta_dqntk,
        dqntk_correction_norm=float(np.linalg.norm(quad_corr)),
    )


__all__ = [
    "BuresGeodesicResult",
    "QNTKSpectralResult",
    "QuantumDiffusionResult",
    "analyze_qntk_and_dqntk",
    "bures_metric_norm",
    "bures_wasserstein_geodesic",
    "qsp_analytic_qntk",
    "quantum_diffusion_forward_lindblad",
    "quantum_score_matching_reverse_step",
]
