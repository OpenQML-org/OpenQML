"""Quantum Optimal Transport, Lindblad BKM Entropy, QIB & Iterative Petz Recovery.

Implements 2025-2026 quantum transport & thermodynamic information-compression primitives:
1. Non-Commutative Entropic Quantum Optimal Transport (QOT) via linearly convergent
   Dual Block Gradient Ascent (Randig & von Renesse, Mar 2025, arXiv:2503.17590).
2. Davies-Lindblad Bogoliubov-Kubo-Mori (BKM) W_2 Mobility & Finite-Time Entropy
   Production (Movilla Miangolarra, Sabbagh & Kolchinsky, Nov 2026, arXiv:2606.00698).
3. Classical-Quantum Information Bottleneck (QIB) Lagrangian Solver and Generalized
   Landauer Bound / Quantum Informational Dissipation (QID)
   (Wolff et al., Nov 2026, arXiv:2611.28361; Ding & Qiu, Aug 2026, arXiv:2607.02157).
4. Prior-Free Iterative Petz Recovery (IPR) & Twirled Petz Recovery Map
   (Lautenbacher et al., Nov 2026, arXiv:2611.32995; Liu et al., Aug 2026, arXiv:2508.08799).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass(frozen=True, slots=True)
class EntropicQOTResult:
    """Result of non-commutative entropic Quantum Optimal Transport."""

    coupling: np.ndarray
    dual_u: np.ndarray
    dual_v: np.ndarray
    transport_cost: float
    marginal_error: float
    iterations: int


@dataclass(frozen=True, slots=True)
class LindbladBKMResult:
    """Result of Davies-Lindblad BKM W_2 entropy production evaluation."""

    drho_dt: np.ndarray
    entropy_production_rate: float
    bkm_dissipation: float


@dataclass(frozen=True, slots=True)
class QIBResult:
    """Result of classical-quantum Information Bottleneck optimization."""

    encoder_q_z_given_x: np.ndarray
    mutual_info_xz: float
    holevo_info_zy: float
    lagrangian: float


@dataclass(frozen=True, slots=True)
class QIDLandauerResult:
    """Result of Generalized Landauer Bound for quantum learning."""

    memory_capacity_chi_m: float
    predictive_capacity_chi_p: float
    quantum_info_dissipation_chi_d: float
    min_heat_dissipation_beta_q: float


def _partial_trace_bipartite(rho_ab: np.ndarray, d_a: int, d_b: int, trace_out: int) -> np.ndarray:
    t = rho_ab.reshape(d_a, d_b, d_a, d_b)
    return np.einsum("ijik->jk", t) if trace_out == 0 else np.einsum("ijkj->ik", t)


def _hermitian_expm_shifted(A: np.ndarray) -> tuple[np.ndarray, float]:
    w, v = eigh(0.5 * (A + A.conj().T))
    w_max = float(np.max(w))
    return (v * np.exp(w - w_max)) @ v.conj().T, w_max


def _vn_entropy_nats(rho: np.ndarray) -> float:
    w = np.clip(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T)), 1e-15, None)
    return float(-np.sum(w * np.log(w)))


def _rel_entropy_nats(rho: np.ndarray, sigma: np.ndarray) -> float:
    wr, vr = eigh(0.5 * (rho + rho.conj().T))
    ws, vs = eigh(0.5 * (sigma + sigma.conj().T))
    wr = np.clip(wr, 1e-15, None)
    ws = np.clip(ws, 1e-15, None)
    log_r = (vr * np.log(wr)) @ vr.conj().T
    log_s = (vs * np.log(ws)) @ vs.conj().T
    return float(np.real(np.trace(rho @ (log_r - log_s))))


def entropic_qot_dual_block_ascent(
    rho: np.ndarray,
    sigma: np.ndarray,
    cost_matrix: np.ndarray,
    *,
    eps: float = 0.15,
    eta_scale: float = 0.5,
    max_iter: int = 800,
    tol: float = 1e-7,
) -> EntropicQOTResult:
    """Non-commutative Entropic Quantum Optimal Transport via Dual Block Gradient Ascent.

    Finds optimal Gibbs coupling Gamma = exp((U oplus V - C) / eps) satisfying
    tr_2(Gamma) = rho and tr_1(Gamma) = sigma (Randig & von Renesse, 2025).
    """
    rho_m = np.asarray(rho, dtype=np.complex128)
    sig_m = np.asarray(sigma, dtype=np.complex128)
    C = np.asarray(cost_matrix, dtype=np.complex128)
    d1, d2 = rho_m.shape[0], sig_m.shape[0]
    I1, I2 = np.eye(d1, dtype=np.complex128), np.eye(d2, dtype=np.complex128)
    U = np.zeros((d1, d1), dtype=np.complex128)
    V = np.zeros((d2, d2), dtype=np.complex128)

    def coupling_from_uv(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        M = (np.kron(u, I2) + np.kron(I1, v) - C) / eps
        exp_sh, m_max = _hermitian_expm_shifted(M)
        return exp_sh * np.exp(m_max)

    eta1 = eta_scale * eps / float(d2)
    eta2 = eta_scale * eps / float(d1)
    err = float("inf")
    iterations = 0

    for _ in range(max_iter):
        iterations += 1
        Gamma = coupling_from_uv(U, V)
        E1 = rho_m - _partial_trace_bipartite(Gamma, d1, d2, trace_out=1)
        U = U + eta1 * E1
        U = 0.5 * (U + U.conj().T)

        Gamma = coupling_from_uv(U, V)
        E2 = sig_m - _partial_trace_bipartite(Gamma, d1, d2, trace_out=0)
        V = V + eta2 * E2
        V = 0.5 * (V + V.conj().T)

        # Gauge fix tr(U) = 0 to eliminate (I, -I) nullspace
        shift = np.trace(U) / float(d1)
        U -= shift * I1
        V += shift * I2

        err = float(max(np.linalg.norm(E1, "fro"), np.linalg.norm(E2, "fro")))
        if err < tol:
            break

    Gamma = coupling_from_uv(U, V)
    tr_g = float(np.real(np.trace(Gamma)))
    if tr_g > 0.0 and np.isfinite(tr_g):
        Gamma = Gamma / tr_g
    cost = float(np.real(np.trace(C @ Gamma)))
    return EntropicQOTResult(
        coupling=Gamma,
        dual_u=U,
        dual_v=V,
        transport_cost=cost,
        marginal_error=err,
        iterations=iterations,
    )


def lindblad_bkm_entropy_production(
    rho: np.ndarray,
    H: np.ndarray,
    jump_ops: Sequence[np.ndarray],
    gammas: Sequence[float],
    omegas: Sequence[float],
    beta: float,
) -> LindbladBKMResult:
    """Davies-Lindblad W_2 BKM mobility & entropy production rate (Movilla Miangolarra 2026)."""
    rho_m = np.asarray(rho, dtype=np.complex128)
    H_m = np.asarray(H, dtype=np.complex128)
    evals, evecs = eigh(0.5 * (rho_m + rho_m.conj().T))
    evals = np.clip(evals, 1e-14, None)
    ln_rho = (evecs * np.log(evals)) @ evecs.conj().T
    phi = beta * H_m + ln_rho

    drho = -1j * (H_m @ rho_m - rho_m @ H_m)
    bkm_diss = 0.0

    for L, g, w in zip(jump_ops, gammas, omegas, strict=False):
        Lm = np.asarray(L, dtype=np.complex128)
        LdL = Lm.conj().T @ Lm
        drho += g * (Lm @ rho_m @ Lm.conj().T - 0.5 * (LdL @ rho_m + rho_m @ LdL))

        Vk = Lm @ phi - phi @ Lm
        Vk_eig = evecs.conj().T @ Vk @ evecs
        a = np.exp(0.5 * beta * w) * evals[:, None]
        b = np.exp(-0.5 * beta * w) * evals[None, :]
        diff = a - b
        log_diff = np.log(a) - np.log(b)
        K = np.where(
            np.abs(log_diff) < 1e-10,
            0.5 * (a + b),
            diff / np.where(np.abs(log_diff) < 1e-10, 1.0, log_diff),
        )
        M_Vk = 0.5 * g * np.exp(0.5 * beta * w) * (evecs @ (K * Vk_eig) @ evecs.conj().T)
        bkm_diss += float(np.real(np.trace(Vk.conj().T @ M_Vk)))

    sigma_dot = float(-np.real(np.trace(phi @ drho)))
    return LindbladBKMResult(
        drho_dt=drho,
        entropy_production_rate=sigma_dot,
        bkm_dissipation=bkm_diss,
    )


def qib_cq_bottleneck_solver(
    p_x: np.ndarray,
    rho_y_given_x: Sequence[np.ndarray],
    dim_z: int,
    beta: float,
    *,
    max_iter: int = 300,
    tol: float = 1e-8,
    seed: int | None = None,
) -> QIBResult:
    """Self-consistent solver for c-q Quantum Information Bottleneck L = I(X;Z) - beta * I(Z;Y)."""
    px = np.asarray(p_x, dtype=np.float64)
    px = px / np.sum(px)
    n_x = px.shape[0]
    rng = np.random.default_rng(seed)
    q_zx = rng.random((n_x, dim_z))
    q_zx /= q_zx.sum(axis=1, keepdims=True)

    rho_y_given_z: list[np.ndarray] = []
    for _ in range(max_iter):
        q_z = np.clip(px @ q_zx, 1e-15, None)
        rho_y_given_z = []
        for z in range(dim_z):
            weights = (px * q_zx[:, z]) / q_z[z]
            rho_y_given_z.append(sum(w * r for w, r in zip(weights, rho_y_given_x, strict=False)))

        log_q_new = np.zeros_like(q_zx)
        for x in range(n_x):
            for z in range(dim_z):
                d_kl = _rel_entropy_nats(rho_y_given_x[x], rho_y_given_z[z])
                log_q_new[x, z] = np.log(q_z[z]) - beta * d_kl
        log_q_new -= np.max(log_q_new, axis=1, keepdims=True)
        q_new = np.exp(log_q_new)
        q_new /= q_new.sum(axis=1, keepdims=True)
        if float(np.max(np.abs(q_new - q_zx))) < tol:
            q_zx = q_new
            break
        q_zx = q_new

    q_z = np.clip(px @ q_zx, 1e-15, None)
    I_xz = float(np.sum(px[:, None] * q_zx * np.log(np.clip(q_zx, 1e-15, None) / q_z[None, :])))
    rho_y_bar = sum(w * r for w, r in zip(px, rho_y_given_x, strict=False))
    I_zy = _vn_entropy_nats(rho_y_bar) - float(
        sum(q_z[z] * _vn_entropy_nats(rho_y_given_z[z]) for z in range(dim_z))
    )
    return QIBResult(
        encoder_q_z_given_x=q_zx,
        mutual_info_xz=I_xz,
        holevo_info_zy=I_zy,
        lagrangian=I_xz - beta * I_zy,
    )


def qid_landauer_bound(
    p_mem: np.ndarray,
    rho_mem: Sequence[np.ndarray],
    p_pred: np.ndarray,
    rho_pred: Sequence[np.ndarray],
    rho_init: np.ndarray,
    rho_final: np.ndarray,
) -> QIDLandauerResult:
    """Generalized Landauer Bound & Quantum Informational Dissipation (Ding & Qiu, 2026)."""
    rho_bar = sum(float(p) * r for p, r in zip(p_mem, rho_mem, strict=False))
    chi_m = _vn_entropy_nats(rho_bar) - float(
        sum(float(p) * _vn_entropy_nats(r) for p, r in zip(p_mem, rho_mem, strict=False))
    )
    chi_p = _vn_entropy_nats(rho_bar) - float(
        sum(float(p) * _vn_entropy_nats(r) for p, r in zip(p_pred, rho_pred, strict=False))
    )
    chi_d = chi_m - chi_p
    delta_s = _vn_entropy_nats(rho_final) - _vn_entropy_nats(rho_init)
    return QIDLandauerResult(
        memory_capacity_chi_m=chi_m,
        predictive_capacity_chi_p=chi_p,
        quantum_info_dissipation_chi_d=chi_d,
        min_heat_dissipation_beta_q=delta_s + chi_d,
    )


def _matrix_power_herm(A: np.ndarray, exponent: complex, reg: float = 1e-12) -> np.ndarray:
    w, v = eigh(0.5 * (A + A.conj().T))
    w = np.clip(w, reg, None)
    return (v * (w**exponent)) @ v.conj().T


def _apply_kraus(rho: np.ndarray, kraus: Sequence[np.ndarray], adjoint: bool = False) -> np.ndarray:
    if adjoint:
        return sum(K.conj().T @ rho @ K for K in kraus)
    return sum(K @ rho @ K.conj().T for K in kraus)


def twirled_petz_recovery(
    sigma_in: np.ndarray,
    rho_ref: np.ndarray,
    kraus: Sequence[np.ndarray],
    *,
    n_quad: int = 24,
) -> np.ndarray:
    """Twirled Petz recovery map (Liu et al., 2025/2026) via Gauss-Legendre quadrature."""
    N_ref = _apply_kraus(rho_ref, kraus, adjoint=False)
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    taus = 5.0 * nodes
    w_scaled = 5.0 * weights * (0.5 / (np.cosh(np.pi * taus) + 1.0))
    w_scaled /= np.sum(w_scaled)

    out = np.zeros_like(rho_ref, dtype=np.complex128)
    for tau, wt in zip(taus, w_scaled, strict=False):
        A_l = _matrix_power_herm(rho_ref, 0.5 * (1.0 - 1j * tau))
        A_r = _matrix_power_herm(rho_ref, 0.5 * (1.0 + 1j * tau))
        B_l = _matrix_power_herm(N_ref, 0.5 * (-1.0 + 1j * tau))
        B_r = _matrix_power_herm(N_ref, 0.5 * (-1.0 - 1j * tau))
        out += wt * (A_l @ _apply_kraus(B_l @ sigma_in @ B_r, kraus, adjoint=True) @ A_r)
    return 0.5 * (out + out.conj().T)


def iterative_petz_recovery(
    rho_noisy: np.ndarray,
    kraus: Sequence[np.ndarray],
    *,
    steps: int,
) -> np.ndarray:
    """Prior-free Iterative Petz Recovery (IPR) starting from sigma_0 = I / d (Lautenbacher
    2026).
    """
    rho_in = np.asarray(rho_noisy, dtype=np.complex128)
    d = rho_in.shape[0]
    rho_k = rho_in.copy()
    sigma_k = np.eye(d, dtype=np.complex128) / float(d)
    for _ in range(steps):
        N_sig = _apply_kraus(sigma_k, kraus, adjoint=False)
        L = _matrix_power_herm(sigma_k, 0.5)
        M_inv = _matrix_power_herm(N_sig, -0.5)
        rho_k = L @ _apply_kraus(M_inv @ rho_in @ M_inv, kraus, adjoint=True) @ L
        rho_k = 0.5 * (rho_k + rho_k.conj().T)
        tr = float(np.real(np.trace(rho_k)))
        if tr > 1e-12:
            rho_k /= tr
        sigma_k = rho_k
    return rho_k


__all__ = [
    "EntropicQOTResult",
    "LindbladBKMResult",
    "QIBResult",
    "QIDLandauerResult",
    "entropic_qot_dual_block_ascent",
    "iterative_petz_recovery",
    "lindblad_bkm_entropy_production",
    "qib_cq_bottleneck_solver",
    "qid_landauer_bound",
    "twirled_petz_recovery",
]
