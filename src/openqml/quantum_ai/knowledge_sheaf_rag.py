"""All-Quantum Knowledge Graph Reasoning, Birkhoff-von Neumann Logic & Sheaf Interference Retrieval.

Implements 2025-2026 breakthroughs in quantum-native knowledge representation and retrieval:
- Relations-Are-Channels Kraus Knowledge Graph Embedding with exact Stiefel-manifold Cayley
  parameterization and multi-hop CPTP composition (arXiv:2605.10317; arXiv:2507.02472)
- Exact Birkhoff-von Neumann orthomodular projector logic (NOT / AND / OR) for non-commuting
  conceptual subspaces (arXiv:2607.09032)
- Cellular sheaf coboundary consistency energy & Grover/phase-interference retrieval amplifying
  globally consistent multi-hop evidence chains over classical incoherent mixtures
  (PAGR, arXiv:2609.06127; arXiv:2604.09430)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space


@dataclass(frozen=True, slots=True)
class MultiHopKGResult:
    """Result of multi-hop CPTP Kraus channel composition on a quantum knowledge graph."""

    predicted_tail: np.ndarray
    candidate_scores: np.ndarray
    top_entity_idx: int
    trace_error: float
    min_eigenvalue: float


@dataclass(frozen=True, slots=True)
class InterferenceRetrievalResult:
    """Outcome of sheaf-gated quantum interference retrieval vs classical incoherent baseline."""

    quantum_probs: np.ndarray
    classical_incoherent_probs: np.ndarray
    consistent_prob_quantum: float
    consistent_prob_classical: float
    interference_gain: float
    grover_iterations: int


def cayley_kraus_channel(a_skew: np.ndarray, d: int, kappa: int) -> list[np.ndarray]:
    """Construct exact Stiefel-manifold Kraus operators via Cayley transform of skew-Hermitian A."""
    A = np.asarray(a_skew, dtype=np.complex128)
    A = 0.5 * (A - A.conj().T)
    eye = np.eye(kappa * d, dtype=np.complex128)
    u_stiefel = np.linalg.solve(eye + A, eye - A)[:, :d]
    return [u_stiefel[k * d : (k + 1) * d, :] for k in range(kappa)]


def apply_cptp_channel(rho: np.ndarray, kraus_ops: list[np.ndarray]) -> np.ndarray:
    """Apply CPTP relation channel E(rho) = sum_k K_k rho K_k^dag."""
    rho_c = np.asarray(rho, dtype=np.complex128)
    out = np.zeros_like(rho_c)
    for K in kraus_ops:
        K_c = np.asarray(K, dtype=np.complex128)
        out += K_c @ rho_c @ K_c.conj().T
    return 0.5 * (out + out.conj().T)


def kg_multihop_infer(
    rho_head: np.ndarray,
    relation_path: list[list[np.ndarray]],
    candidate_entities: list[np.ndarray],
) -> MultiHopKGResult:
    """Compose a k-hop sequence of Kraus relation channels and rank candidate tail entities."""
    rho_curr = np.asarray(rho_head, dtype=np.complex128)
    for kraus_ops in relation_path:
        rho_curr = apply_cptp_channel(rho_curr, kraus_ops)

    if not candidate_entities:
        raise ValueError("candidate_entities must be non-empty.")
    scores = np.array(
        [
            float(np.real(np.trace(np.asarray(e, dtype=np.complex128) @ rho_curr)))
            for e in candidate_entities
        ],
        dtype=np.float64,
    )
    min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (rho_curr + rho_curr.conj().T))))
    tr_err = abs(float(np.real(np.trace(rho_curr))) - 1.0)
    return MultiHopKGResult(
        predicted_tail=rho_curr,
        candidate_scores=scores,
        top_entity_idx=int(np.argmax(scores)),
        trace_error=tr_err,
        min_eigenvalue=min_eig,
    )


def bvn_not(P: np.ndarray) -> np.ndarray:
    """Birkhoff-von Neumann orthocomplement negation P^perp = I - P."""
    P_c = np.asarray(P, dtype=np.complex128)
    return np.eye(P_c.shape[0], dtype=np.complex128) - P_c


def bvn_and(P: np.ndarray, Q: np.ndarray, *, tol: float = 1e-10) -> np.ndarray:
    """Birkhoff-von Neumann lattice meet P ^ Q onto ran(P) intersect ran(Q)."""
    P_c = np.asarray(P, dtype=np.complex128)
    Q_c = np.asarray(Q, dtype=np.complex128)
    eye = np.eye(P_c.shape[0], dtype=np.complex128)
    basis = null_space(np.vstack([eye - P_c, eye - Q_c]), rcond=tol)
    if basis.shape[1] == 0:
        return np.zeros_like(P_c)
    out = basis @ basis.conj().T
    return 0.5 * (out + out.conj().T)


def bvn_or(P: np.ndarray, Q: np.ndarray, *, tol: float = 1e-10) -> np.ndarray:
    """Birkhoff-von Neumann lattice join P v Q via De Morgan duality."""
    return bvn_not(bvn_and(bvn_not(P), bvn_not(Q), tol=tol))


def sheaf_coboundary_energy(
    x_nodes: dict[int, np.ndarray],
    edges: list[tuple[int, int]],
    restrictions: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    """Cellular sheaf coboundary consistency energy E_F(x) = sum ||F_{u<-e} x_u - F_{v<-e}
    x_v||^2.
    """
    total = 0.0
    for (u, v), (Fu, Fv) in zip(edges, restrictions, strict=False):
        diff = np.asarray(Fu, dtype=np.complex128) @ np.asarray(x_nodes[u], dtype=np.complex128) - (
            np.asarray(Fv, dtype=np.complex128) @ np.asarray(x_nodes[v], dtype=np.complex128)
        )
        total += float(np.real(np.vdot(diff, diff)))
    return total


def quantum_interference_retrieve(
    n_candidates: int,
    consistent_indices: list[int],
    *,
    n_iters: int | None = None,
) -> InterferenceRetrievalResult:
    """Amplify sheaf-consistent multi-hop chains via coherent phase interference."""
    if n_candidates <= 0:
        raise ValueError("n_candidates must be positive")
    unique_indices = sorted({int(idx) for idx in consistent_indices})
    for idx in unique_indices:
        if idx < 0 or idx >= n_candidates:
            raise ValueError(f"consistent index {idx} out of range [0, {n_candidates})")
    m = len(unique_indices)
    s = np.ones(n_candidates, dtype=np.complex128) / np.sqrt(n_candidates)
    psi = s.copy()
    classical_probs = np.full(n_candidates, 1.0 / n_candidates, dtype=np.float64)

    if m == 0 or m == n_candidates:
        q_probs = np.abs(psi) ** 2
        c_mass = float(np.sum(q_probs[unique_indices])) if m > 0 else 0.0
        return InterferenceRetrievalResult(
            quantum_probs=q_probs,
            classical_incoherent_probs=classical_probs,
            consistent_prob_quantum=c_mass,
            consistent_prob_classical=c_mass,
            interference_gain=1.0,
            grover_iterations=0,
        )

    if n_iters is not None:
        iters = max(0, int(n_iters))
    else:
        theta = float(np.arcsin(np.sqrt(m / n_candidates)))
        optimal_k = int(np.floor(np.pi / (4.0 * theta)))
        # Avoid Grover over-rotation when m >= N/2 (sin^2((2k+1)*theta) < m/N)
        if np.sin((2 * optimal_k + 1) * theta) ** 2 <= (m / n_candidates) + 1e-12:
            iters = 0
        else:
            iters = optimal_k

    oracle = np.ones(n_candidates, dtype=np.complex128)
    oracle[unique_indices] = -1.0
    for _ in range(iters):
        psi = oracle * psi
        psi = 2.0 * np.vdot(s, psi) * s - psi

    q_probs = np.abs(psi) ** 2
    p_q = float(np.sum(q_probs[unique_indices]))
    p_c = float(np.sum(classical_probs[unique_indices]))
    return InterferenceRetrievalResult(
        quantum_probs=q_probs,
        classical_incoherent_probs=classical_probs,
        consistent_prob_quantum=p_q,
        consistent_prob_classical=p_c,
        interference_gain=p_q / max(p_c, 1e-15),
        grover_iterations=iters,
    )


__all__ = [
    "InterferenceRetrievalResult",
    "MultiHopKGResult",
    "apply_cptp_channel",
    "bvn_and",
    "bvn_not",
    "bvn_or",
    "cayley_kraus_channel",
    "kg_multihop_infer",
    "quantum_interference_retrieve",
    "sheaf_coboundary_energy",
]
