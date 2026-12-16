"""QSP/QSVT Coherent Nonlinear Activations, LCHS & Schrodingerisation (v7.0).

Implements 2025-2026 coherent polynomial nonlinearities & non-unitary quantum PDE/ODE solvers:
1. Symmetric Quantum Signal Processing (QSP) phase-factor synthesis & Trigonometric QSP
   coherent nonlinear activations (Low, Oct 2026, arXiv:2610.01125;
   Sarkar et al., Dec 2026, arXiv:2609.21567; Karooby et al., Sep 2026, arXiv:2609.14153).
2. Linear Combination of Hamiltonian Simulation (LCHS) with Cauchy, An-Childs-Lin
   stretched-exponential (CMP 2026, arXiv:2312.03916), and FT-LCHS Fourier kernels
   (Huang & An, Aug 2026, arXiv:2508.19596).
3. Warped-Phase Schrodingerisation (Jin, Liu & Yu, JCP 2025, arXiv:2407.15895) mapping
   general non-unitary dissipative dynamics du/dt = -A u to unitary FFT-mode evolutions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize


@dataclass(frozen=True, slots=True)
class QSPFitResult:
    """Result of symmetric QSP phase-factor synthesis for a target activation."""

    phases: np.ndarray
    degree: int
    max_abs_error: float
    mse: float


@dataclass(frozen=True, slots=True)
class NonUnitaryDynamicsResult:
    """Result of LCHS or Schrodingerisation non-unitary evolution vs exact exp(-t A) u0."""

    state: np.ndarray
    method: str
    l2_error_vs_exact: float
    num_unitary_modes: int


def qsp_unitary(x: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """Evaluate standard QSP unitary U_Phi(x) for vectorized signal x in [-1, 1]."""
    xv = np.asarray(x, dtype=np.float64)
    s = np.sqrt(np.clip(1.0 - xv**2, 0.0, 1.0))
    W = np.empty((xv.size, 2, 2), dtype=np.complex128)
    W[:, 0, 0] = xv
    W[:, 0, 1] = 1j * s
    W[:, 1, 0] = 1j * s
    W[:, 1, 1] = xv

    U = np.zeros((xv.size, 2, 2), dtype=np.complex128)
    U[:, 0, 0] = np.exp(1j * phases[0])
    U[:, 1, 1] = np.exp(-1j * phases[0])

    for phi in phases[1:]:
        U = U @ W
        U[:, :, 0] *= np.exp(1j * phi)
        U[:, :, 1] *= np.exp(-1j * phi)
    return U


def fit_symmetric_qsp_phases(
    target_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
    *,
    scale: float = 0.85,
    n_pts: int = 64,
    maxiter: int = 400,
) -> QSPFitResult:
    """Synthesize symmetric QSP phase factors (phi_j = phi_{d-j}) for coherent activation."""
    k = np.arange(1, n_pts + 1, dtype=np.float64)
    xs = np.cos((2.0 * k - 1.0) * np.pi / (4.0 * n_pts))
    y_target = scale * np.asarray(target_fn(xs), dtype=np.float64)

    n_free = (degree // 2) + 1

    def expand(theta_half: np.ndarray) -> np.ndarray:
        if degree % 2 == 0:
            return np.concatenate([theta_half, theta_half[-2::-1]])
        return np.concatenate([theta_half, theta_half[::-1]])

    def loss(theta_half: np.ndarray) -> float:
        p_re = np.real(qsp_unitary(xs, expand(theta_half))[:, 0, 0])
        return float(np.mean((p_re - y_target) ** 2))

    x0 = np.zeros(n_free, dtype=np.float64)
    x0[0] = np.pi / 4.0
    res = minimize(
        loss, x0, method="L-BFGS-B", options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": maxiter}
    )
    phases = expand(res.x)
    p_re = np.real(qsp_unitary(xs, phases)[:, 0, 0])
    return QSPFitResult(
        phases=phases,
        degree=int(degree),
        max_abs_error=float(np.max(np.abs(p_re - y_target))),
        mse=float(np.mean((p_re - y_target) ** 2)),
    )


def trig_qsp_activation(x: np.ndarray, thetas: np.ndarray, phis: np.ndarray) -> np.ndarray:
    """Trigonometric QSP expectation f(x) = <Z> (Karooby et al., Sep 2026)."""
    xv = np.asarray(x, dtype=np.float64)

    def _layer(t: float, p: float) -> np.ndarray:
        c, s = np.cos(t / 2.0), np.sin(t / 2.0)
        ry = np.array([[c, -s], [s, c]], dtype=np.complex128)
        rz = np.diag([np.exp(-0.5j * p), np.exp(0.5j * p)])
        return ry @ rz

    U = np.broadcast_to(_layer(float(thetas[0]), float(phis[0])), (xv.size, 2, 2)).copy()
    Sig = np.zeros((xv.size, 2, 2), dtype=np.complex128)
    Sig[:, 0, 0] = np.exp(-0.5j * xv)
    Sig[:, 1, 1] = np.exp(0.5j * xv)

    for t, p in zip(thetas[1:], phis[1:], strict=False):
        U = (U @ Sig) @ _layer(float(t), float(p))
    return np.abs(U[:, 0, 0]) ** 2 - np.abs(U[:, 1, 0]) ** 2


def lchs_nonunitary_evolve(
    A: np.ndarray,
    u0: np.ndarray,
    t: float,
    *,
    kernel: str = "acl",
    cutoff_r: float = 20.0,
    n_quad: int = 201,
    beta: float = 0.8,
) -> NonUnitaryDynamicsResult:
    """Linear Combination of Hamiltonian Simulation (LCHS) for u(t) = exp(-t A) u0.

    Decomposes A = L + i H (L >= 0) and integrates unitary propagators exp(-i t (k L + H))
    via Cauchy, An-Childs-Lin stretched-exponential (acl), or FT-LCHS (ft_gaussian) kernels.
    """
    A_m = np.asarray(A, dtype=np.complex128)
    u_vec = np.asarray(u0, dtype=np.complex128)
    L = 0.5 * (A_m + A_m.conj().T)
    H = (A_m - A_m.conj().T) / 2j

    ks = np.linspace(-cutoff_r, cutoff_r, n_quad)
    dk = float(ks[1] - ks[0])

    if kernel == "cauchy":
        w = 1.0 / (np.pi * (1.0 + ks**2))
    elif kernel == "acl":
        z = (1.0 + 1j * ks) ** beta
        w = (np.exp((2.0**beta) - z) / (2.0 * np.pi)) / (1.0 - 1j * ks)
    elif kernel == "ft_gaussian":
        xs = np.linspace(-16.0, 16.0, 4096)
        dx = float(xs[1] - xs[0])
        F = np.where(xs >= 0.0, np.exp(-xs), np.exp(xs - 0.5 * xs**2))
        w = (dx / (2.0 * np.pi)) * (F @ np.exp(1j * np.outer(xs, ks)))
    else:
        raise ValueError(f"Unknown LCHS kernel: {kernel!r}")

    trap = np.ones(n_quad, dtype=np.float64)
    trap[0] = trap[-1] = 0.5
    coeffs = w * trap * dk

    u_t = np.zeros_like(u_vec, dtype=np.complex128)
    for k_val, c_val in zip(ks, coeffs, strict=False):
        u_t += c_val * (expm(-1j * t * (k_val * L + H)) @ u_vec)

    u_exact = expm(-t * A_m) @ u_vec
    err = float(np.linalg.norm(u_t - u_exact))
    return NonUnitaryDynamicsResult(
        state=u_t,
        method=f"lchs_{kernel}",
        l2_error_vs_exact=err,
        num_unitary_modes=int(n_quad),
    )


def schrodingerise_nonunitary_evolve(
    A: np.ndarray,
    u0: np.ndarray,
    t: float,
    *,
    xi_max: float = 12.0,
    n_xi: int = 256,
    xi_recover: float = 1.0,
) -> NonUnitaryDynamicsResult:
    """Warped-Phase Schrodingerisation (Jin, Liu & Yu, 2025) for u(t) = exp(-t A) u0."""
    A_m = np.asarray(A, dtype=np.complex128)
    u_vec = np.asarray(u0, dtype=np.complex128)
    H1 = -0.5 * (A_m + A_m.conj().T)
    H2 = (A_m - A_m.conj().T) / 2j

    xi = np.linspace(-xi_max, xi_max, n_xi, endpoint=False)
    dxi = float(xi[1] - xi[0])
    eta = 2.0 * np.pi * np.fft.fftfreq(n_xi, d=dxi)

    w0 = np.exp(-np.abs(xi))[:, None] * u_vec[None, :]
    w0_hat = np.fft.fft(w0, axis=0)

    wt_hat = np.empty_like(w0_hat, dtype=np.complex128)
    for m, em in enumerate(eta):
        wt_hat[m] = expm(-1j * t * (em * H1 + H2)) @ w0_hat[m]

    wt = np.fft.ifft(wt_hat, axis=0)
    idx = int(np.argmin(np.abs(xi - xi_recover)))
    u_t = np.exp(xi[idx]) * wt[idx]

    u_exact = expm(-t * A_m) @ u_vec
    err = float(np.linalg.norm(u_t - u_exact))
    return NonUnitaryDynamicsResult(
        state=u_t,
        method="schrodingerisation",
        l2_error_vs_exact=err,
        num_unitary_modes=int(n_xi),
    )


__all__ = [
    "NonUnitaryDynamicsResult",
    "QSPFitResult",
    "fit_symmetric_qsp_phases",
    "lchs_nonunitary_evolve",
    "qsp_unitary",
    "schrodingerise_nonunitary_evolve",
    "trig_qsp_activation",
]
