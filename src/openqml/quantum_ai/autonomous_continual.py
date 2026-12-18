"""All-Quantum Autonomous & Continual Self-Learning: Proximal QFIM-EWC, OGP & Holevo Exploration.

Implements 2025-2026 breakthroughs in lifelong quantum learning without catastrophic forgetting
and label-free active epistemic exploration:
- Quantum Elastic Weight Consolidation (QEWC) via Quantum Fisher Information Matrix (QFIM)
  coupled with Orthogonal Gradient Projection (OGP) & exact proximal contraction
  (arXiv:2607.16030; PRX Quantum 7, 033003, 2026, arXiv:2511.17228; npj QI 12:28, 2026)
- Autonomous Holevo Expected Information Gain (Quantum BALD) query selection & label-free
  Quantum Fidelity InfoNCE contrastive self-supervised learning
  (arXiv:2511.13497; QST 11, 015029, arXiv:2509.00825; PRA 112, 012409, 2025)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass(frozen=True, slots=True)
class QFIMSubspaceResult:
    """QFIM eigendecomposition separating stiff Task-A modes from the orthogonal nullspace."""

    v_stiff: np.ndarray
    lambda_stiff: np.ndarray
    p_nullspace: np.ndarray
    stiff_rank: int
    nullspace_dim: int


@dataclass(frozen=True, slots=True)
class EpistemicQueryResult:
    """Autonomous Holevo query selection outcome."""

    selected_index: int
    holevo_info_gain_bits: float
    all_scores_bits: np.ndarray


def _vn_entropy_bits(rho: np.ndarray, eps: float = 1e-12) -> float:
    vals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    vals = vals[vals > eps]
    return float(-np.sum(vals * np.log2(vals)))


def qfim_pure_state(
    theta: np.ndarray,
    state_and_jac_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    psi_in: np.ndarray,
) -> np.ndarray:
    """Exact pure-state QFIM F_ij = 4 Re(<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>)."""
    psi, jac = state_and_jac_fn(theta, psi_in)
    ov = jac.conj().T @ psi
    f_mat = 4.0 * np.real(jac.conj().T @ jac - np.outer(ov, ov.conj()))
    return 0.5 * (f_mat + f_mat.T)


def build_qfim_subspace(f_task_a: np.ndarray, *, rel_tol: float = 1e-3) -> QFIMSubspaceResult:
    """Partition Task-A QFIM into stiff eigenmodes (V_A, L_A) and nullspace projector P_perp."""
    evals, evecs = eigh(0.5 * (f_task_a + f_task_a.T))
    max_ev = float(max(evals[-1], 1e-15))
    mask = evals > rel_tol * max_ev
    v_a = evecs[:, mask]
    l_a = evals[mask]
    p_dim = f_task_a.shape[0]
    p_perp = np.eye(p_dim, dtype=np.float64) - v_a @ v_a.T
    return QFIMSubspaceResult(
        v_stiff=v_a,
        lambda_stiff=l_a,
        p_nullspace=p_perp,
        stiff_rank=int(v_a.shape[1]),
        nullspace_dim=int(p_dim - v_a.shape[1]),
    )


def qewc_ogp_step(
    theta: np.ndarray,
    grad_b: np.ndarray,
    theta_a: np.ndarray,
    subspace: QFIMSubspaceResult,
    *,
    eta: float = 0.15,
    lam: float = 2.0,
) -> np.ndarray:
    """Unconditionally stable Orthogonal Gradient Projection + Proximal QFIM-EWC update."""
    theta_next = theta - float(eta) * (subspace.p_nullspace @ grad_b)
    if subspace.stiff_rank == 0:
        return theta_next
    coords = subspace.v_stiff.T @ (theta_next - theta_a)
    shrink = (float(eta) * float(lam) * subspace.lambda_stiff) / (
        1.0 + float(eta) * float(lam) * subspace.lambda_stiff
    )
    return theta_next - subspace.v_stiff @ (shrink * coords)


def holevo_information_gain(
    psi_q: np.ndarray,
    weights: np.ndarray,
    ensemble_u: list[np.ndarray],
    *,
    noise_p: float = 0.05,
) -> float:
    """Holevo expected information gain chi(q) = S(sum_m w_m rho_{q,m}) - sum_m w_m S(rho_{q,m})."""
    psi = np.asarray(psi_q, dtype=np.complex128)
    d = len(psi)
    eye_d = np.eye(d, dtype=np.complex128)
    rho_avg = np.zeros((d, d), dtype=np.complex128)
    cond_s = 0.0
    for w, U in zip(weights, ensemble_u, strict=False):
        if w < 1e-12:
            continue
        psi_o = U @ psi
        rho_m = (1.0 - noise_p) * np.outer(psi_o, psi_o.conj()) + (noise_p / d) * eye_d
        rho_avg += float(w) * rho_m
        cond_s += float(w) * _vn_entropy_bits(rho_m)
    return float(max(0.0, _vn_entropy_bits(rho_avg) - cond_s))


def select_epistemic_query(
    pool: list[np.ndarray],
    available_idx: list[int],
    weights: np.ndarray,
    ensemble_u: list[np.ndarray],
    *,
    noise_p: float = 0.05,
) -> EpistemicQueryResult:
    """Autonomously select the unlabeled probe state maximizing Holevo information gain."""
    if not available_idx:
        raise ValueError("available_idx must be non-empty.")
    scores = np.array(
        [
            holevo_information_gain(pool[i], weights, ensemble_u, noise_p=noise_p)
            for i in available_idx
        ],
        dtype=np.float64,
    )
    best_pos = int(np.argmax(scores))
    return EpistemicQueryResult(
        selected_index=int(available_idx[best_pos]),
        holevo_info_gain_bits=float(scores[best_pos]),
        all_scores_bits=scores,
    )


def quantum_infonce_loss(
    theta: np.ndarray,
    unitary_fn: Callable[[np.ndarray], np.ndarray],
    psi_q: np.ndarray,
    psi_pos: np.ndarray,
    neg_states: list[np.ndarray],
    *,
    tau: float = 0.2,
) -> float:
    """Label-free self-supervised quantum fidelity InfoNCE contrastive loss."""
    pred = unitary_fn(theta) @ psi_q
    f_pos = (abs(np.vdot(psi_pos, pred)) ** 2) / float(tau)
    f_negs = [(abs(np.vdot(n, pred)) ** 2) / float(tau) for n in neg_states]
    m = max(f_pos, max(f_negs)) if f_negs else f_pos
    denom = np.exp(f_pos - m) + sum(np.exp(fn - m) for fn in f_negs)
    return float(-(f_pos - m) + np.log(denom))


__all__ = [
    "EpistemicQueryResult",
    "QFIMSubspaceResult",
    "build_qfim_subspace",
    "holevo_information_gain",
    "qewc_ogp_step",
    "qfim_pure_state",
    "quantum_infonce_loss",
    "select_epistemic_query",
]
