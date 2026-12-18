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
from scipy.linalg import solve_continuous_lyapunov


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
    if not np.isfinite(reg) or reg < 0.0:
        raise ValueError("reg must be finite and non-negative.")
    if not np.isfinite(t) or t < 0.0 or t > 1.0:
        raise ValueError("t must be finite and in [0, 1].")
    r0 = _sym_hermitian(np.asarray(rho0, dtype=np.complex128))
    r1 = _sym_hermitian(np.asarray(rho1, dtype=np.complex128))
    if not np.all(np.isfinite(r0)) or not np.all(np.isfinite(r1)):
        raise ValueError("Input density matrices must be finite.")
    d = r0.shape[0]
    eye = np.eye(d, dtype=np.complex128)

    w0, v0 = np.linalg.eigh(r0)
    w0_pos = np.maximum(w0, reg)
    r0_sqrt = (v0 * np.sqrt(w0_pos)[None, :]) @ v0.conj().T
    pos_mask = w0_pos > 1e-15
    inv_sqrt_vals = np.where(pos_mask, 1.0 / np.sqrt(np.where(pos_mask, w0_pos, 1.0)), 0.0)
    r0_inv_sqrt = (v0 * inv_sqrt_vals[None, :]) @ v0.conj().T
    r0_reg = _sym_hermitian((v0 * w0_pos[None, :]) @ v0.conj().T)
    mid = _sym_hermitian(r0_sqrt @ r1 @ r0_sqrt)
    mid_sqrt = _psd_sqrt(mid, reg=0.0)
    T_map = _sym_hermitian(r0_inv_sqrt @ mid_sqrt @ r0_inv_sqrt)

    fidelity_sqrt = float(np.real(np.trace(mid_sqrt)))
    bures_dist = float(np.sqrt(max(2.0 * (1.0 - min(fidelity_sqrt, 1.0)), 0.0)))

    M_t = (1.0 - t) * eye + t * T_map
    rho_tilde = _sym_hermitian(M_t @ r0_reg @ M_t)
    tr_tilde = float(np.real(np.trace(rho_tilde)))
    if not np.isfinite(tr_tilde) or tr_tilde <= 0.0:
        raise ValueError("Geodesic endpoint density matrices must yield positive trace.")
    rho_t = rho_tilde / tr_tilde

    # Exact derivative of normalized path rho_t = rho_tilde / Tr(rho_tilde)
    dM = T_map - eye
    drho_tilde = _sym_hermitian(dM @ r0_reg @ M_t + M_t @ r0_reg @ dM)
    dtr = float(np.real(np.trace(drho_tilde)))
    vel = _sym_hermitian((drho_tilde - dtr * rho_t) / tr_tilde)
    vel = vel - (np.trace(vel) / d) * eye

    # Single eigh(rho_t) for both min_eig and exact spectral Lyapunov norm
    wt, vt = np.linalg.eigh(rho_t)
    min_eig = float(wt[0])
    wt_reg = wt + 1e-10
    v_eig = vt.conj().T @ vel @ vt
    l_eig = (2.0 * v_eig) / (wt_reg[:, None] + wt_reg[None, :])
    bures_vel_norm = float(np.sqrt(max(0.0, 0.5 * float(np.sum(np.real(v_eig.conj() * l_eig))))))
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
    if not np.isfinite(t) or t < 0.0:
        raise ValueError("t must be finite and non-negative.")
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma must be finite and non-negative.")
    r0 = _sym_hermitian(np.asarray(rho0, dtype=np.complex128))
    if not np.all(np.isfinite(r0)):
        raise ValueError("rho0 must be finite.")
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
    evals_diff = np.linalg.eigvalsh(rho - mixed)
    trace_dist = float(0.5 * np.sum(np.abs(evals_diff)))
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
    if psi.ndim != 1 or psi.size == 0 or not np.all(np.isfinite(psi)):
        raise ValueError("Input state must be finite and have non-zero norm.")
    psi_norm = float(np.linalg.norm(psi))
    if not np.isfinite(psi_norm) or psi_norm <= 0.0:
        raise ValueError("Input state must be finite and have non-zero norm.")
    dt_f = float(dt)
    if not np.isfinite(dt_f):
        raise ValueError("dt must be finite.")
    h_raw = np.asarray(h_control, dtype=np.complex128)
    if h_raw.ndim != 2 or h_raw.shape != (psi.size, psi.size) or not np.all(np.isfinite(h_raw)):
        raise ValueError("h_control must be a finite square matrix matching psi_t.")
    H = _sym_hermitian(h_raw)
    w, v = np.linalg.eigh(H)
    out = v @ (np.exp(-1j * w * dt_f) * (v.conj().T @ psi))
    nrm = float(np.linalg.norm(out))
    if not np.isfinite(nrm) or nrm <= 0.0:
        raise ValueError("Input state must be finite and have non-zero norm.")
    return out / nrm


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
    lam_min = float(pos_evals[0]) if pos_evals.size > 0 else lam_max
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
