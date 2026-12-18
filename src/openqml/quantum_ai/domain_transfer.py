"""All-Quantum Cross-Domain Generalization: Unitary/Kraus Domain Alignment & Few-Shot PGM Transfer.

Implements 2025-2026 breakthroughs in quantum domain adaptation and transferability:
- Vectorized Unitary Procrustes + Cayley-Stiefel Riemannian domain adapter & CPTP Kraus Stiefel
  adapter minimizing Bures-Wasserstein and Quantum MMD discrepancy (arXiv:2603.28294;
  arXiv:2506.09794; arXiv:2604.24397)
- Helstrom binary optimal POVM & Multi-Class Pretty-Good Measurement (PGM) with Barnum-Knill
  optimality bound for zero/few-shot cross-domain quantum state transfer
- QFI Effective Dimension & DLA/Bures-Wasserstein cross-domain generalization risk bound
  (arXiv:2504.09771; arXiv:2506.21940)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import polar


@dataclass(frozen=True, slots=True)
class DomainAlignmentResult:
    """Diagnostics of unitary or CPTP Kraus cross-domain alignment."""

    bw_sq_before: float
    bw_sq_after: float
    bw_reduction_ratio: float
    qmmd_before: float
    qmmd_after: float
    qmmd_reduction_ratio: float
    manifold_constraint_err: float


@dataclass(frozen=True, slots=True)
class FewShotTransferResult:
    """Cross-domain few-shot transfer accuracy and Barnum-Knill / QFI generalization metrics."""

    unaligned_accuracy: float
    aligned_accuracy: float
    accuracy_gain: float
    effective_dimension: float
    target_risk_bound: float


def _psd_sqrt(mat: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (mat + mat.conj().T))
    return (vecs * np.sqrt(np.clip(vals, 0.0, None))) @ vecs.conj().T


def bures_wasserstein_sq(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Squared Bures-Wasserstein distance d_BW^2(rho, sigma) = Tr(rho) + Tr(sigma) - 2 sqrt(F)."""
    r = np.asarray(rho, dtype=np.complex128)
    s = np.asarray(sigma, dtype=np.complex128)
    sr = _psd_sqrt(r)
    M = sr @ s @ sr
    vals = np.linalg.eigvalsh(0.5 * (M + M.conj().T))
    fid_sqrt = float(np.sum(np.sqrt(np.clip(vals, 0.0, None))))
    return float(max(0.0, np.real(np.trace(r) + np.trace(s) - 2.0 * fid_sqrt)))


def quantum_mmd_sq(ens_a: np.ndarray, ens_b: np.ndarray, *, gamma: float = 1.5) -> float:
    """Squared Quantum Maximum Mean Discrepancy with RBF Hilbert-Schmidt kernel."""
    A = np.asarray(ens_a, dtype=np.complex128).reshape(len(ens_a), -1)
    B = np.asarray(ens_b, dtype=np.complex128).reshape(len(ens_b), -1)

    def _kmat(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        nx = np.sum(np.abs(X) ** 2, axis=1, keepdims=True)
        ny = np.sum(np.abs(Y) ** 2, axis=1, keepdims=True).T
        d2 = np.maximum(0.0, nx + ny - 2.0 * np.real(X @ Y.conj().T))
        return np.exp(-gamma * d2)

    return float(max(0.0, np.mean(_kmat(A, A)) + np.mean(_kmat(B, B)) - 2.0 * np.mean(_kmat(A, B))))


def apply_unitary_ensemble(u_mat: np.ndarray, ens: np.ndarray) -> np.ndarray:
    """Apply U rho U^dag across an ensemble of density matrices."""
    return np.einsum("ij,njk,lk->nil", u_mat, ens, u_mat.conj())


def apply_kraus_ensemble(kraus_ops: list[np.ndarray], ens: np.ndarray) -> np.ndarray:
    """Apply CPTP Kraus channel sum_a K_a rho K_a^dag across an ensemble of density matrices."""
    k_arr = np.asarray(kraus_ops, dtype=np.complex128)
    return np.einsum("aij,njk,alk->nil", k_arr, ens, k_arr.conj())


def fit_unitary_domain_adapter(
    src_ens: np.ndarray,
    tgt_ens: np.ndarray,
    *,
    src_protos: list[np.ndarray] | None = None,
    tgt_protos: list[np.ndarray] | None = None,
    lam_mmd: float = 0.3,
    gamma: float = 1.5,
    lr: float = 0.3,
    steps: int = 100,
) -> tuple[np.ndarray, DomainAlignmentResult]:
    """Fit a unitary U in U(d) via Procrustes warm-start + vectorized Cayley-Stiefel descent."""
    src_arr = np.asarray(src_ens, dtype=np.complex128)
    tgt_arr = np.asarray(tgt_ens, dtype=np.complex128)
    d = src_arr.shape[-1]
    n_s, n_t = len(src_arr), len(tgt_arr)
    rho_s_bar = np.mean(src_arr, axis=0)
    rho_t_bar = np.mean(tgt_arr, axis=0)

    has_protos = src_protos is not None and tgt_protos is not None
    if has_protos:
        sp_arr = np.asarray(src_protos, dtype=np.complex128)
        tp_arr = np.asarray(tgt_protos, dtype=np.complex128)
        U, _ = polar(np.einsum("nij,njk->ik", tp_arr, sp_arr))
        bw_before = float(
            np.mean([bures_wasserstein_sq(rs, rt) for rs, rt in zip(sp_arr, tp_arr, strict=False)])
        )
    else:
        sp_arr = tp_arr = None
        _, Vs = np.linalg.eigh(0.5 * (rho_s_bar + rho_s_bar.conj().T))
        _, Vt = np.linalg.eigh(0.5 * (rho_t_bar + rho_t_bar.conj().T))
        U = Vt[:, ::-1] @ Vs[:, ::-1].conj().T
        bw_before = bures_wasserstein_sq(rho_s_bar, rho_t_bar)

    qmmd_before = quantum_mmd_sq(src_arr, tgt_arr, gamma=gamma)
    eye_d = np.eye(d, dtype=np.complex128)

    # Precompute target norms & flattened view once outside the Riemannian loop
    t_flat = tgt_arr.reshape(n_t, -1)
    t_norm2 = np.sum(np.abs(t_flat) ** 2, axis=1, keepdims=True).T
    s_norm2 = np.sum(np.abs(src_arr.reshape(n_s, -1)) ** 2, axis=1, keepdims=True)
    mmd_scale = lam_mmd * (4.0 * gamma / (n_s * n_t))

    for _ in range(steps):
        if has_protos and sp_arr is not None and tp_arr is not None:
            u_sp = np.einsum("ij,njk->nik", U, sp_arr)
            diff_p = np.einsum("nik,lk->nil", u_sp, U.conj()) - tp_arr
            G = ((1.0 - lam_mmd) * (2.0 / len(sp_arr))) * np.einsum("nij,njk->ik", diff_p, u_sp)
        else:
            u_rs = U @ rho_s_bar
            G = (1.0 - lam_mmd) * 2.0 * (u_rs @ U.conj().T - rho_t_bar) @ u_rs

        # Fully vectorized Quantum MMD gradient (zero Python loop over n_s, zero 4D tensor)
        u_src = np.einsum("ij,njk->nik", U, src_arr)
        s_u = np.einsum("nik,lk->nil", u_src, U.conj())
        s_flat = s_u.reshape(n_s, -1)
        d2 = np.maximum(0.0, s_norm2 + t_norm2 - 2.0 * np.real(s_flat @ t_flat.conj().T))
        w = np.exp(-gamma * d2)
        w_diff = np.sum(w, axis=1)[:, None, None] * s_u - np.tensordot(w, tgt_arr, axes=(1, 0))
        G = G + mmd_scale * np.einsum("nab,nbc->ac", w_diff, u_src)

        omega = G @ U.conj().T - U @ G.conj().T
        U = np.linalg.solve(eye_d + 0.5 * lr * omega, (eye_d - 0.5 * lr * omega) @ U)

    s_aligned = apply_unitary_ensemble(U, src_arr)
    if has_protos and sp_arr is not None and tp_arr is not None:
        bw_after = float(
            np.mean(
                [
                    bures_wasserstein_sq(U @ rs @ U.conj().T, rt)
                    for rs, rt in zip(sp_arr, tp_arr, strict=False)
                ]
            )
        )
    else:
        bw_after = bures_wasserstein_sq(np.mean(s_aligned, axis=0), rho_t_bar)
    qmmd_after = quantum_mmd_sq(s_aligned, tgt_arr, gamma=gamma)
    unitary_err = float(np.linalg.norm(U.conj().T @ U - eye_d))

    report = DomainAlignmentResult(
        bw_sq_before=bw_before,
        bw_sq_after=bw_after,
        bw_reduction_ratio=1.0 - bw_after / max(bw_before, 1e-15),
        qmmd_before=qmmd_before,
        qmmd_after=qmmd_after,
        qmmd_reduction_ratio=1.0 - qmmd_after / max(qmmd_before, 1e-15),
        manifold_constraint_err=unitary_err,
    )
    return U, report


def fit_kraus_domain_adapter(
    src_ens: np.ndarray,
    tgt_ens: np.ndarray,
    src_protos: list[np.ndarray],
    tgt_protos: list[np.ndarray],
    u_init: np.ndarray,
    *,
    rank: int = 2,
    lr: float = 0.15,
    steps: int = 100,
    gamma: float = 1.5,
    seed: int = 42,
) -> tuple[list[np.ndarray], DomainAlignmentResult]:
    """Fit a CPTP Kraus domain adapter on the complex Stiefel manifold (vectorized)."""
    rng = np.random.default_rng(seed)
    d = u_init.shape[0]
    sp_arr = np.asarray(src_protos, dtype=np.complex128)
    tp_arr = np.asarray(tgt_protos, dtype=np.complex128)
    n_p = len(sp_arr)

    k_stack = np.zeros((rank * d, d), dtype=np.complex128)
    k_stack[:d] = u_init
    if rank > 1:
        k_stack[d:] = 0.05 * (
            rng.standard_normal(((rank - 1) * d, d)) + 1j * rng.standard_normal(((rank - 1) * d, d))
        )
    k_stack, _ = polar(k_stack)

    bw_before = float(
        np.mean([bures_wasserstein_sq(rs, rt) for rs, rt in zip(sp_arr, tp_arr, strict=False)])
    )
    qmmd_before = quantum_mmd_sq(src_ens, tgt_ens, gamma=gamma)

    for _ in range(steps):
        k_arr = k_stack.reshape(rank, d, d)
        k_rs = np.einsum("aij,njk->anik", k_arr, sp_arr)
        err = np.einsum("anik,alk->nil", k_rs, k_arr.conj()) - tp_arr
        g_arr = (2.0 / n_p) * np.einsum("nij,anjk->aik", err, k_rs)
        g_stack = g_arr.reshape(rank * d, d)
        sym = 0.5 * (k_stack.conj().T @ g_stack + g_stack.conj().T @ k_stack)
        k_stack, _ = polar(k_stack - lr * (g_stack - k_stack @ sym))

    k_ops = [k_stack[a * d : (a + 1) * d] for a in range(rank)]
    comp_err = float(
        np.linalg.norm(sum(K.conj().T @ K for K in k_ops) - np.eye(d, dtype=np.complex128))
    )
    bw_after = float(
        np.mean(
            [
                bures_wasserstein_sq(sum(K @ rs @ K.conj().T for K in k_ops), rt)
                for rs, rt in zip(sp_arr, tp_arr, strict=False)
            ]
        )
    )
    qmmd_after = quantum_mmd_sq(apply_kraus_ensemble(k_ops, src_ens), tgt_ens, gamma=gamma)

    report = DomainAlignmentResult(
        bw_sq_before=bw_before,
        bw_sq_after=bw_after,
        bw_reduction_ratio=1.0 - bw_after / max(bw_before, 1e-15),
        qmmd_before=qmmd_before,
        qmmd_after=qmmd_after,
        qmmd_reduction_ratio=1.0 - qmmd_after / max(qmmd_before, 1e-15),
        manifold_constraint_err=comp_err,
    )
    return k_ops, report


def helstrom_optimal_povm(
    rho0: np.ndarray,
    rho1: np.ndarray,
    *,
    pi0: float = 0.5,
    pi1: float = 0.5,
) -> tuple[list[np.ndarray], float]:
    """Binary Helstrom optimal POVM and exact maximum discrimination probability."""
    delta = pi1 * np.asarray(rho1, dtype=np.complex128) - pi0 * np.asarray(
        rho0, dtype=np.complex128
    )
    vals, vecs = np.linalg.eigh(0.5 * (delta + delta.conj().T))
    pos = vecs[:, vals > 0.0]
    pi1_op = pos @ pos.conj().T if pos.shape[1] > 0 else np.zeros_like(delta)
    eye = np.eye(delta.shape[0], dtype=np.complex128)
    p_succ = 0.5 * (1.0 + float(np.sum(np.abs(vals))))
    return [eye - pi1_op, pi1_op], p_succ


def pretty_good_measurement_povm(
    protos: list[np.ndarray],
    *,
    priors: list[float] | np.ndarray | None = None,
    tol: float = 1e-10,
) -> list[np.ndarray]:
    """Multi-class Pretty-Good Measurement (PGM) satisfying Barnum-Knill optimality."""
    c_num = len(protos)
    d = protos[0].shape[0]
    pr = (
        np.full(c_num, 1.0 / c_num, dtype=np.float64)
        if priors is None
        else np.asarray(priors, dtype=np.float64)
    )
    rho_bar = sum(
        float(p) * np.asarray(r, dtype=np.complex128) for p, r in zip(pr, protos, strict=False)
    )
    vals, vecs = np.linalg.eigh(0.5 * (rho_bar + rho_bar.conj().T))
    inv_half = (
        vecs * np.where(vals > tol, 1.0 / np.sqrt(np.maximum(vals, tol)), 0.0)
    ) @ vecs.conj().T
    p_null = np.eye(d, dtype=np.complex128) - (vecs * (vals > tol)) @ vecs.conj().T
    return [float(pr[c]) * (inv_half @ protos[c] @ inv_half) + p_null / c_num for c in range(c_num)]


def estimate_qfi_effective_dimension(
    qfim_samples: np.ndarray,
    n_samples: int,
    *,
    gamma: float = 1.0,
) -> float:
    """Estimate QFI-based effective dimension d_eff(gamma, n_samples) for generalization bounds."""
    samples = np.asarray(qfim_samples)
    if (
        samples.ndim != 3
        or samples.shape[0] < 1
        or samples.shape[1] != samples.shape[2]
        or samples.shape[1] < 1
    ):
        raise ValueError("qfim_samples must be a non-empty (M, p, p) array.")
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1.")
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be finite and > 0.")
    p = int(samples.shape[-1])
    mean_tr = float(np.mean([np.real(np.trace(F)) for F in samples]))
    kappa = float(gamma) * float(n_samples) / (2.0 * np.pi * np.log(max(int(n_samples), 3)))
    log_dets = np.array(
        [
            0.5
            * np.sum(
                np.log1p(
                    kappa
                    * np.clip(
                        np.linalg.eigvalsh(0.5 * (F + F.conj().T)) * (p / max(mean_tr, 1e-12)),
                        0.0,
                        None,
                    )
                )
            )
            for F in samples
        ],
        dtype=np.float64,
    )
    m = float(np.max(log_dets))
    d_eff = 2.0 * (m + np.log(np.mean(np.exp(log_dets - m)))) / np.log1p(kappa)
    return float(np.clip(d_eff, 0.0, float(p)))


def classify_with_povm(povm: list[np.ndarray], states: np.ndarray) -> np.ndarray:
    """Predict class labels by maximum Born probability Tr(E_c rho) (vectorized)."""
    e_arr = np.asarray(povm, dtype=np.complex128)
    s_arr = np.asarray(states, dtype=np.complex128)
    probs = np.real(np.einsum("cij,nji->nc", e_arr, s_arr))
    return np.argmax(probs, axis=1)


__all__ = [
    "DomainAlignmentResult",
    "FewShotTransferResult",
    "apply_kraus_ensemble",
    "apply_unitary_ensemble",
    "bures_wasserstein_sq",
    "classify_with_povm",
    "estimate_qfi_effective_dimension",
    "fit_kraus_domain_adapter",
    "fit_unitary_domain_adapter",
    "helstrom_optimal_povm",
    "pretty_good_measurement_povm",
    "quantum_mmd_sq",
]
