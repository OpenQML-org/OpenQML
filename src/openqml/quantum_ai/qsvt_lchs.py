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
4. Generalized Quantum Signal Processing (GQSP; Motlagh & Wiebe, PRX Quantum 2024) and
   Generalized Quantum Singular Value Transformation (GQSVT; Liu et al., arXiv:2508.21390v2).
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
    xs = np.cos((2.0 * k - 1.0) * np.pi / (2.0 * n_pts))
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


def _try_simultaneous_hermitian_diag(
    a: np.ndarray,
    b: np.ndarray,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (eig_a, eig_b, V) if Hermitian matrices a, b commute and are jointly diagonalized."""
    if float(np.linalg.norm(a @ b - b @ a)) > tol:
        return None
    evals_a, v = np.linalg.eigh(a)
    b_rot = v.conj().T @ b @ v
    b_diag = np.real(np.diag(b_rot))
    if float(np.linalg.norm(b_rot - np.diag(b_diag))) <= tol:
        return evals_a, b_diag, v
    b_rot_h = 0.5 * (b_rot + b_rot.conj().T)
    evals_b, u_b = np.linalg.eigh(b_rot_h)
    v_joint = v @ u_b
    a_rot = v_joint.conj().T @ a @ v_joint
    a_diag = np.real(np.diag(a_rot))
    if float(np.linalg.norm(a_rot - np.diag(a_diag))) <= tol:
        return a_diag, evals_b, v_joint
    return None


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
    Uses exact batched Hermitian eigendecomposition for all general non-commuting generators.
    """
    A_m = np.asarray(A, dtype=np.complex128)
    u_vec = np.asarray(u0, dtype=np.complex128)
    L = 0.5 * (A_m + A_m.conj().T)
    H = (A_m - A_m.conj().T) / 2j

    if n_quad < 2:
        raise ValueError("n_quad must be >= 2.")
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

    joint = _try_simultaneous_hermitian_diag(L, H)
    if joint is not None:
        evals_l, h_diag, evecs = joint
        u_proj = evecs.conj().T @ u_vec
        phases = np.exp(-1j * t * (np.outer(ks, evals_l) + h_diag[None, :]))
        weighted_modes = (coeffs[:, None] * phases).sum(axis=0)
        u_t = evecs @ (weighted_modes * u_proj)
    else:
        # Universal exact Hermitian spectral propagator for arbitrary non-commuting (L, H)
        herm_gens = ks[:, None, None] * L[None, :, :] + H[None, :, :]
        evals, evecs = np.linalg.eigh(herm_gens)
        proj = np.matmul(evecs.conj().swapaxes(-1, -2), u_vec[:, None])[..., 0]
        evolved_modes = (coeffs[:, None] * np.exp(-1j * t * evals)) * proj
        u_t = np.matmul(evecs, evolved_modes[..., None])[..., 0].sum(axis=0)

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

    if n_xi < 2:
        raise ValueError("n_xi must be >= 2.")
    xi = np.linspace(-xi_max, xi_max, n_xi, endpoint=False)
    dxi = float(xi[1] - xi[0])
    eta = 2.0 * np.pi * np.fft.fftfreq(n_xi, d=dxi)

    w0 = np.exp(-np.abs(xi))[:, None] * u_vec[None, :]
    w0_hat = np.fft.fft(w0, axis=0)

    joint = _try_simultaneous_hermitian_diag(H1, H2)
    if joint is not None:
        evals_h1, h2_diag, evecs = joint
        w0_proj = w0_hat @ evecs.conj()
        phases = np.exp(-1j * t * (np.outer(eta, evals_h1) + h2_diag[None, :]))
        wt_hat = (phases * w0_proj) @ evecs.T
    else:
        # Universal exact Hermitian spectral propagator for arbitrary non-commuting (H1, H2)
        herm_gens = eta[:, None, None] * H1[None, :, :] + H2[None, :, :]
        evals, evecs = np.linalg.eigh(herm_gens)
        proj = np.matmul(evecs.conj().swapaxes(-1, -2), w0_hat[..., None])[..., 0]
        wt_hat = np.matmul(evecs, (np.exp(-1j * t * evals) * proj)[..., None])[..., 0]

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


@dataclass(frozen=True, slots=True)
class GQSPFitResult:
    """Generalized Quantum Signal Processing (GQSP) SU(2) rotation schedule.

    Implements Motlagh & Wiebe (PRX Quantum 5, 020368, 2024): removes parity
    restrictions on complex polynomials P(U) = sum_{n=0}^d c_n U^n using a
    single ancilla qubit and general SU(2) rotations R(theta, phi, lambda).
    """

    thetas: np.ndarray
    phis: np.ndarray
    lam: float
    max_error: float
    degree: int


def _gqsp_su2(theta: float, phi: float, lam: float = 0.0) -> np.ndarray:
    c = float(np.cos(theta))
    s = float(np.sin(theta))
    ep = np.exp(1j * phi)
    el = np.exp(1j * lam)
    return np.array(
        [
            [ep * el * c, ep * s],
            [el * s, -c],
        ],
        dtype=np.complex128,
    )


def _fejer_riesz_complement(poly_coeffs: np.ndarray, *, n_fft: int = 2048) -> np.ndarray:
    """Compute complementary causal polynomial Q(z) with |P(e^{ix})|^2 + |Q(e^{ix})|^2 = 1.

    Uses Kolmogorov-cepstral spectral factorization on an oversampled FFT grid.
    """
    p = np.asarray(poly_coeffs, dtype=np.complex128).reshape(-1)
    d = len(p) - 1
    n = max(int(n_fft), 1 << max(10, (d + 1).bit_length() + 4))
    p_pad = np.zeros(n, dtype=np.complex128)
    p_pad[: d + 1] = p
    p_eval = np.fft.fft(p_pad)
    s_eval = np.maximum(1.0 - np.abs(p_eval) ** 2, 1e-15)
    log_s = np.log(s_eval)
    cep = np.fft.ifft(log_s)
    causal = np.zeros(n, dtype=np.complex128)
    causal[0] = 0.5 * cep[0]
    causal[1 : n // 2] = cep[1 : n // 2]
    if n % 2 == 0:
        causal[n // 2] = 0.5 * cep[n // 2]
    q_eval = np.exp(np.fft.fft(causal))
    q_full = np.fft.ifft(q_eval)
    return q_full[: d + 1].copy()


def fit_gqsp_angles(
    poly_coeffs: np.ndarray,
    *,
    scale_margin: float = 1.0 - 1e-7,
) -> GQSPFitResult:
    """Synthesize exact GQSP rotation angles (thetas, phis, lam) for arbitrary P(z).

    Unlike standard QSP, P(z) = sum_{n=0}^d c_n z^n may have arbitrary mixed parity
    and complex coefficients, subject only to max_{|z|=1} |P(z)| <= 1.
    """
    p = np.asarray(poly_coeffs, dtype=np.complex128).reshape(-1)
    if p.size == 0 or not np.all(np.isfinite(p)):
        raise ValueError("poly_coeffs must be a non-empty finite 1D array.")
    if not (0.0 < float(scale_margin) <= 1.0):
        raise ValueError("scale_margin must lie in (0, 1].")

    while p.size > 1 and abs(p[-1]) <= 1e-15:
        p = p[:-1]
    d = p.size - 1

    n_check = max(2048, 1 << max(10, (d + 1).bit_length() + 4))
    p_pad = np.zeros(n_check, dtype=np.complex128)
    p_pad[: d + 1] = p
    max_norm = float(np.max(np.abs(np.fft.fft(p_pad))))
    if max_norm > 1.0 + 1e-9:
        raise ValueError(
            f"GQSP requires max_|z|=1 |P(z)| <= 1; got {max_norm:.6g}. Rescale poly_coeffs first."
        )
    p_work = p.copy()
    if max_norm > float(scale_margin):
        p_work = p_work * (float(scale_margin) / max_norm)

    q_work = _fejer_riesz_complement(p_work, n_fft=n_check)

    thetas = np.zeros(d + 1, dtype=np.float64)
    phis = np.zeros(d + 1, dtype=np.float64)
    p_cur = p_work.copy()
    q_cur = q_work.copy()

    # Exact recursive degree-reduction (Motlagh & Wiebe, Algorithm 1):
    # W_k(z) = R(theta_k, phi_k, 0) * diag(z, 1) * W_{k-1}(z)
    for k in range(d, 0, -1):
        a = p_cur[k]
        b = q_cur[k]
        norm_ab = float(np.hypot(abs(a), abs(b)))
        if norm_ab <= 1e-15:
            theta_k = 0.0
            phi_k = 0.0
        else:
            theta_k = float(np.arctan2(abs(b), abs(a)))
            phi_k = float(np.angle(a) - np.angle(b))
        thetas[k] = theta_k
        phis[k] = phi_k

        r_dag = _gqsp_su2(theta_k, phi_k, 0.0).conj().T
        p_next = r_dag[0, 0] * p_cur + r_dag[0, 1] * q_cur
        q_next = r_dag[1, 0] * p_cur + r_dag[1, 1] * q_cur
        p_cur = p_next[1 : k + 1]
        q_cur = q_next[:k]

    a0 = p_cur[0]
    b0 = q_cur[0]
    thetas[0] = float(np.arctan2(abs(b0), abs(a0)))
    lam = float(np.angle(b0)) if abs(b0) > 1e-15 else 0.0
    phis[0] = float(np.angle(a0) - lam) if abs(a0) > 1e-15 else 0.0

    # Verify reconstruction error on unit circle
    grid = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    z_grid = np.exp(1j * grid)
    p_target = np.polyval(p[::-1], z_grid)
    state_0 = np.empty((2, z_grid.size), dtype=np.complex128)
    r0 = _gqsp_su2(thetas[0], phis[0], lam)
    state_0[0] = r0[0, 0]
    state_0[1] = r0[1, 0]
    for k in range(1, d + 1):
        state_0[0] *= z_grid
        rk = _gqsp_su2(thetas[k], phis[k], 0.0)
        new0 = rk[0, 0] * state_0[0] + rk[0, 1] * state_0[1]
        new1 = rk[1, 0] * state_0[0] + rk[1, 1] * state_0[1]
        state_0[0] = new0
        state_0[1] = new1
    max_err = float(np.max(np.abs(state_0[0] - p_target)))
    return GQSPFitResult(
        thetas=thetas,
        phis=phis,
        lam=lam,
        max_error=max_err,
        degree=d,
    )


def gqsp_unitary(
    u: np.ndarray,
    thetas: np.ndarray,
    phis: np.ndarray,
    lam: float = 0.0,
) -> np.ndarray:
    """Build exact (2*d, 2*d) GQSP block-encoding unitary W with <0|W|0> = P(U)."""
    u_mat = np.asarray(u, dtype=np.complex128)
    if u_mat.ndim != 2 or u_mat.shape[0] != u_mat.shape[1]:
        raise ValueError("u must be a square unitary matrix.")
    th = np.asarray(thetas, dtype=np.float64).reshape(-1)
    ph = np.asarray(phis, dtype=np.float64).reshape(-1)
    if th.size == 0 or th.size != ph.size:
        raise ValueError("thetas and phis must be non-empty 1D arrays of equal length.")

    dim = u_mat.shape[0]
    eye_d = np.eye(dim, dtype=np.complex128)
    w = np.kron(_gqsp_su2(float(th[0]), float(ph[0]), float(lam)), eye_d)
    for k in range(1, th.size):
        w_top = u_mat @ w[:dim, :]
        w_bot = w[dim:, :]
        rk = _gqsp_su2(float(th[k]), float(ph[k]), 0.0)
        w = np.vstack(
            [
                rk[0, 0] * w_top + rk[0, 1] * w_bot,
                rk[1, 0] * w_top + rk[1, 1] * w_bot,
            ]
        )
    return w


def gqsp_apply_operator(
    u: np.ndarray,
    state: np.ndarray,
    poly_coeffs: np.ndarray,
    *,
    fit: GQSPFitResult | None = None,
) -> tuple[np.ndarray, float, GQSPFitResult]:
    """Coherently apply mixed-parity polynomial P(U) to |state> via 1-ancilla GQSP.

    Computes P(U)|state> in O(degree * dim^2) without forming the (2*dim, 2*dim) matrix.
    Returns (normalized_output_state, postselection_success_probability, gqsp_fit).
    """
    u_mat = np.asarray(u, dtype=np.complex128)
    psi = np.asarray(state, dtype=np.complex128).reshape(-1)
    if u_mat.ndim != 2 or u_mat.shape[0] != u_mat.shape[1] or u_mat.shape[0] != psi.size:
        raise ValueError("u must be square (D, D) and state must have shape (D,).")
    if not np.all(np.isfinite(u_mat)) or not np.all(np.isfinite(psi)):
        raise ValueError("u and state must contain only finite entries.")
    psi_norm = float(np.linalg.norm(psi))
    if not np.isfinite(psi_norm) or psi_norm <= 1e-15:
        raise ValueError("state must have finite non-zero norm.")
    psi = psi / psi_norm

    res = fit if fit is not None else fit_gqsp_angles(poly_coeffs)
    r0 = _gqsp_su2(float(res.thetas[0]), float(res.phis[0]), float(res.lam))
    v0 = r0[0, 0] * psi
    v1 = r0[1, 0] * psi
    for k in range(1, res.thetas.size):
        v0 = u_mat @ v0
        rk = _gqsp_su2(float(res.thetas[k]), float(res.phis[k]), 0.0)
        v0, v1 = rk[0, 0] * v0 + rk[0, 1] * v1, rk[1, 0] * v0 + rk[1, 1] * v1

    success_prob = float(np.real(np.vdot(v0, v0)))
    v0_norm = float(np.linalg.norm(v0))
    if np.isfinite(v0_norm) and v0_norm > 1e-15:
        out_state = v0 / v0_norm
    else:
        out_state = np.zeros_like(psi)
        out_state[0] = 1.0
    return out_state, success_prob, res


def gqsvt_apply_operator(
    a_mat: np.ndarray,
    state: np.ndarray,
    poly_coeffs: np.ndarray,
    *,
    fit: GQSPFitResult | None = None,
) -> tuple[np.ndarray, float, GQSPFitResult]:
    """Generalized Quantum Singular Value Transformation (GQSVT; Liu et al., arXiv:2508.21390v2).

    Extends GQSP from unitary matrices to arbitrary rectangular/non-Hermitian operators
    A in C^{m x n} (with ||A||_2 <= 1, auto-rescaled if > 1) via qubitized singular values
    z_j = exp(i * arccos(sigma_j)), applying the mixed-parity generalized matrix function
    P^diamond(A) |state> = W diag(P(z_j)) V^dag |state> without parity constraints.

    Returns (normalized_output_state_in_C^m, success_probability, gqsp_fit).
    """
    a = np.asarray(a_mat, dtype=np.complex128)
    psi = np.asarray(state, dtype=np.complex128).reshape(-1)
    if a.ndim != 2 or a.shape[1] != psi.size:
        raise ValueError(
            f"a_mat must have shape (M, N) matching state length {psi.size}; got {a.shape}."
        )
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(psi)):
        raise ValueError("a_mat and state must contain only finite entries.")
    psi_norm = float(np.linalg.norm(psi))
    if not np.isfinite(psi_norm) or psi_norm <= 1e-15:
        raise ValueError("state must have finite non-zero norm.")
    psi = psi / psi_norm

    res = fit if fit is not None else fit_gqsp_angles(poly_coeffs)
    w_mat, s_vals, vh_mat = np.linalg.svd(a, full_matrices=False)
    s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    if s_max > 1.0:
        s_norm = np.clip(s_vals / s_max, 0.0, 1.0)
    else:
        s_norm = np.clip(s_vals, 0.0, 1.0)

    theta_sv = np.arccos(s_norm)
    r0 = _gqsp_su2(float(res.thetas[0]), float(res.phis[0]), float(res.lam))
    v0_acc = np.zeros(s_norm.shape, dtype=np.complex128)
    for sign in (1.0, -1.0):
        z_sv = np.exp(1j * sign * theta_sv)
        v0_b = np.full(z_sv.shape, r0[0, 0], dtype=np.complex128)
        v1_b = np.full(z_sv.shape, r0[1, 0], dtype=np.complex128)
        for k in range(1, res.thetas.size):
            v0_b = v0_b * z_sv
            rk = _gqsp_su2(float(res.thetas[k]), float(res.phis[k]), 0.0)
            v0_b, v1_b = rk[0, 0] * v0_b + rk[0, 1] * v1_b, rk[1, 0] * v0_b + rk[1, 1] * v1_b
        v0_acc += 0.5 * v0_b
    v0 = v0_acc

    proj = vh_mat @ psi
    transformed = w_mat @ (v0 * proj)
    success_prob = float(np.real(np.vdot(transformed, transformed)))
    if success_prob <= 1e-30:
        out_state = np.zeros(a.shape[0], dtype=np.complex128)
        out_state[0] = 1.0
    else:
        out_state = transformed / np.sqrt(success_prob)
    return out_state, success_prob, res


__all__ = [
    "GQSPFitResult",
    "NonUnitaryDynamicsResult",
    "QSPFitResult",
    "fit_gqsp_angles",
    "fit_symmetric_qsp_phases",
    "gqsp_apply_operator",
    "gqsp_unitary",
    "gqsvt_apply_operator",
    "lchs_nonunitary_evolve",
    "qsp_unitary",
    "schrodingerise_nonunitary_evolve",
    "trig_qsp_activation",
]
