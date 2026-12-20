"""HQ-QID v10.0 Apex — Higher-Order Quantum Logic: AGM Belief Revision, First-Order ∀/∃ & Abduction.

Implements 2025-2026 breakthroughs in non-monotonic and quantified quantum reasoning:
- Entrenchment-Weighted Quantum AGM Contraction & Bures-Minimal / Petz Belief Revision
  resolving contradictory observations without 0/0 Luders collapse
  (arXiv:2512.19096; arXiv:2410.00319; arXiv:2610.40158; arXiv:2612.22818)
- Exact Spectral First-Order Quantified Quantum Logic (∀ / ∃ orthomodular meet & join),
  Sasaki syllogistic transitivity, Ozawa commutator, and quantum relation composition
  (arXiv:2501.12007; arXiv:2607.09032)
- Quantum Abductive Hypothesis Synthesis (Normalized-Pauli Quantum Occam's Razor) via
  Quantum Mirror Descent / Matrix Exponentiated Gradient (arXiv:2509.16958; arXiv:2512.02493)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg as la


def _bures_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    vals, vecs = la.eigh(0.5 * (rho + rho.conj().T))
    sqrt_rho = (vecs * np.sqrt(np.clip(np.real(vals), 0.0, None))) @ vecs.conj().T
    m = sqrt_rho @ sigma @ sqrt_rho
    m_vals = np.clip(np.real(la.eigvalsh(0.5 * (m + m.conj().T))), 0.0, None)
    fid = float(np.clip(np.sum(np.sqrt(m_vals)) ** 2, 0.0, 1.0))
    return float(np.sqrt(max(0.0, 2.0 * (1.0 - np.sqrt(fid)))))


def _single_qubit_depolarize(rho: np.ndarray, qubit: int, n_qubits: int, eps: float) -> np.ndarray:
    dim = 2**n_qubits
    rho_t = rho.reshape([2] * (2 * n_qubits))
    traced = np.trace(rho_t, axis1=qubit, axis2=qubit + n_qubits)
    expanded = np.tensordot(traced, 0.5 * np.eye(2, dtype=np.complex128), axes=0)
    perm = list(range(2 * (n_qubits - 1)))
    ket_axes, bra_axes = perm[: n_qubits - 1], perm[n_qubits - 1 :]
    ket_axes.insert(qubit, 2 * n_qubits - 2)
    bra_axes.insert(qubit, 2 * n_qubits - 1)
    depol = np.transpose(expanded, ket_axes + bra_axes).reshape(dim, dim)
    return (1.0 - eps) * rho + eps * depol


@dataclass(frozen=True, slots=True)
class QuantumAGMResult:
    """Diagnostics for Entrenchment-Weighted Quantum AGM Belief Revision."""

    revised_state: np.ndarray
    prior_overlap: float
    was_contradictory: bool
    success_trace: float
    trace: float
    min_eigenvalue: float
    bures_shift: float


def quantum_agm_revise(
    rho: np.ndarray,
    pi_obs: np.ndarray,
    n_qubits: int,
    entrenchment_weights: list[float] | np.ndarray,
    *,
    eps: float = 1e-3,
    tol: float = 1e-12,
    mode: str = "bures_luders",
) -> QuantumAGMResult:
    """Resolve contradictory or consistent quantum observations via AGM contraction + revision."""
    weights = np.asarray(entrenchment_weights, dtype=np.float64)
    if np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("entrenchment_weights must be finite and non-negative.")
    overlap = float(np.real(np.trace(pi_obs @ rho)))
    contradictory = overlap <= tol
    gamma = rho.copy()
    if contradictory:
        for q in range(n_qubits):
            gamma = _single_qubit_depolarize(gamma, q, n_qubits, float(eps ** weights[q]))
        gamma = 0.5 * (gamma + gamma.conj().T)

    if float(np.real(np.trace(pi_obs))) <= 1e-15:
        raise ValueError("pi_obs must be a non-zero projector.")
    if mode == "bures_luders":
        num = pi_obs @ gamma @ pi_obs
        denom = float(np.real(np.trace(num)))
        if denom <= 1e-15:
            dim = rho.shape[0]
            gamma = (1.0 - 1e-6) * gamma + 1e-6 * np.eye(dim, dtype=np.complex128) / dim
            num = pi_obs @ gamma @ pi_obs
            denom = float(np.real(np.trace(num)))
        if not np.isfinite(denom) or denom <= 0.0:
            raise ValueError("Unsatisfiable projector pi_obs for AGM belief revision.")
        revised = num / denom
    elif mode == "petz":
        vals, vecs = la.eigh(0.5 * (gamma + gamma.conj().T))
        sqrt_g = (vecs * np.sqrt(np.clip(np.real(vals), 0.0, None))) @ vecs.conj().T
        num = sqrt_g @ pi_obs @ sqrt_g
        denom = float(np.real(np.trace(num)))
        if not np.isfinite(denom) or denom <= 1e-15:
            dim = rho.shape[0]
            gamma = (1.0 - 1e-6) * gamma + 1e-6 * np.eye(dim, dtype=np.complex128) / dim
            vals, vecs = la.eigh(0.5 * (gamma + gamma.conj().T))
            sqrt_g = (vecs * np.sqrt(np.clip(np.real(vals), 0.0, None))) @ vecs.conj().T
            num = sqrt_g @ pi_obs @ sqrt_g
            denom = float(np.real(np.trace(num)))
        if not np.isfinite(denom) or denom <= 0.0:
            raise ValueError("Unsatisfiable projector pi_obs for Petz AGM belief revision.")
        revised = num / denom
    else:
        raise ValueError(f"Unknown AGM revision mode: {mode!r}")

    revised = 0.5 * (revised + revised.conj().T)
    return QuantumAGMResult(
        revised_state=revised,
        prior_overlap=overlap,
        was_contradictory=contradictory,
        success_trace=float(np.real(np.trace(pi_obs @ revised))),
        trace=float(np.real(np.trace(revised))),
        min_eigenvalue=float(np.min(np.real(la.eigvalsh(revised)))),
        bures_shift=_bures_distance(rho, revised),
    )


def quantum_forall_projector(projectors: list[np.ndarray], *, tol: float = 1e-10) -> np.ndarray:
    """Exact universal quantifier ∀x P(x) = Proj(ker(sum_x (I - P_x)))."""
    if not projectors:
        raise ValueError("projectors must be non-empty.")
    d = projectors[0].shape[0]
    eye = np.eye(d, dtype=np.complex128)
    s_mat = sum((eye - p for p in projectors), np.zeros((d, d), dtype=np.complex128))
    vals, vecs = la.eigh(0.5 * (s_mat + s_mat.conj().T))
    ker = vecs[:, np.real(vals) < tol]
    return np.zeros((d, d), dtype=np.complex128) if ker.shape[1] == 0 else ker @ ker.conj().T


def quantum_exists_projector(projectors: list[np.ndarray], *, tol: float = 1e-10) -> np.ndarray:
    """Exact existential quantifier ∃x P(x) = Proj(Ran(sum_x P_x))."""
    if not projectors:
        raise ValueError("projectors must be non-empty.")
    d = projectors[0].shape[0]
    s_mat = sum(projectors, np.zeros((d, d), dtype=np.complex128))
    vals, vecs = la.eigh(0.5 * (s_mat + s_mat.conj().T))
    ran = vecs[:, np.real(vals) > tol]
    return np.zeros((d, d), dtype=np.complex128) if ran.shape[1] == 0 else ran @ ran.conj().T


def ozawa_commutator_projector(p_mat: np.ndarray, q_mat: np.ndarray) -> np.ndarray:
    """Ozawa commutator com(P, Q) splitting classical Boolean vs genuinely quantum sublogics."""
    eye = np.eye(p_mat.shape[0], dtype=np.complex128)
    pn, qn = eye - p_mat, eye - q_mat
    return quantum_exists_projector(
        [
            quantum_forall_projector([p_mat, q_mat]),
            quantum_forall_projector([p_mat, qn]),
            quantum_forall_projector([pn, q_mat]),
            quantum_forall_projector([pn, qn]),
        ]
    )


def quantum_relation_compose(
    r_mat: np.ndarray, s_mat: np.ndarray, *, tol: float = 1e-10
) -> np.ndarray:
    """Compose quantum binary relations via range projector Proj(Ran(R S))."""
    u_mat, s_vals, _ = la.svd(r_mat @ s_mat)
    ran = u_mat[:, s_vals > tol]
    return np.zeros_like(r_mat) if ran.shape[1] == 0 else ran @ ran.conj().T


@dataclass(frozen=True, slots=True)
class QuantumAbductionResult:
    """Output of Normalized-Pauli Quantum Occam's Razor abductive hypothesis synthesis."""

    hypothesis_state: np.ndarray
    objective: float
    likelihood: float
    entropy_bits: float
    avg_pauli_weight: float


def _pauli_basis(n_qubits: int) -> list[tuple[np.ndarray, int]]:
    i2 = np.array([[1, 0], [0, 1]], dtype=np.complex128)
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    basis = [(np.array([[1.0 + 0j]]), 0)]
    for _ in range(n_qubits):
        basis = [
            (np.kron(m, s), w + sw) for m, w in basis for s, sw in ((i2, 0), (x, 1), (y, 1), (z, 1))
        ]
    return basis


def _vn_entropy_bits(rho: np.ndarray) -> float:
    vals = np.clip(np.real(la.eigvalsh(0.5 * (rho + rho.conj().T))), 1e-15, 1.0)
    return float(-np.sum(vals * np.log2(vals)))


def quantum_abductive_synthesis(
    kraus_ops: list[np.ndarray],
    pi_obs: np.ndarray,
    n_qubits: int,
    *,
    beta_lik: float = 10.0,
    lambda_s: float = 0.35,
    lambda_p: float = 0.45,
    lr: float = 0.15,
    steps: int = 350,
    delta: float = 1e-8,
    restarts: int = 2,
) -> QuantumAbductionResult:
    """Infer minimum-complexity explanatory hypothesis via Quantum Mirror Descent."""
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        n_qubits, exponent_scale=4, itemsize=16, copies=2, label="Quantum abductive synthesis"
    )
    dim = 2**n_qubits
    basis = _pauli_basis(n_qubits)
    non_id = [(p_op, w) for p_op, w in basis if w != 0]
    p_flat = np.ascontiguousarray(
        np.stack([p_op for p_op, _ in non_id], axis=0).reshape(len(non_id), dim * dim)
    )
    w_vec = np.array([w for _, w in non_id], dtype=np.float64)
    e_adj_pi = sum(K.conj().T @ pi_obs @ K for K in kraus_ops)
    e_adj_pi = 0.5 * (e_adj_pi + e_adj_pi.conj().T)
    eye_d = np.eye(dim, dtype=np.complex128)
    inv_ln2 = 1.0 / np.log(2.0)

    best_rho = eye_d / dim
    best_obj = np.inf
    for seed in range(restarts):
        rng = np.random.default_rng(100 + seed)
        a_mat = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = a_mat @ a_mat.conj().T
        rho /= np.trace(rho)
        vals, vecs = la.eigh(0.5 * (rho + rho.conj().T))
        vals_pos = np.real(vals)

        for step in range(steps):
            lik = max(float(np.real(np.einsum("ij,ji->", e_adj_pi, rho))), 1e-12)
            mask = vals_pos > 1e-12
            s_val = float(-np.sum(vals_pos[mask] * np.log2(vals_pos[mask])))
            c_vec = np.real(p_flat @ rho.T.ravel())
            c_sq = c_vec * c_vec
            num = float(np.dot(w_vec, c_sq))
            den = float(delta + np.sum(c_sq))
            w_val = num / den
            obj = -beta_lik * np.log(lik) + lambda_s * s_val + lambda_p * w_val
            if obj < best_obj:
                best_obj, best_rho = obj, rho.copy()

            grad_lik = -beta_lik * e_adj_pi / lik
            log_rho = (vecs * np.log(np.clip(vals_pos, 1e-12, 1.0))) @ vecs.conj().T
            grad_s = -(log_rho + eye_d) * inv_ln2
            coeffs_p = (2.0 * c_vec * (w_vec * den - num)) / (den * den)
            grad_p = (coeffs_p @ p_flat).reshape(dim, dim)
            grad = grad_lik + lambda_s * grad_s + lambda_p * grad_p
            grad = 0.5 * (grad + grad.conj().T)
            exponent = log_rho - (lr / (1.0 + 0.005 * step)) * grad
            ev, evec = la.eigh(0.5 * (exponent + exponent.conj().T))
            exp_w = np.exp(np.real(ev) - np.max(np.real(ev)))
            probs = exp_w / float(np.sum(exp_w))
            rho = (evec * probs) @ evec.conj().T
            vals_pos = probs
            vecs = evec

    c_final = np.real(p_flat @ best_rho.T.ravel())
    c_final_sq = c_final * c_final
    num_f = float(np.dot(w_vec, c_final_sq))
    den_f = float(delta + np.sum(c_final_sq))

    return QuantumAbductionResult(
        hypothesis_state=best_rho,
        objective=float(best_obj),
        likelihood=float(np.real(np.einsum("ij,ji->", e_adj_pi, best_rho))),
        entropy_bits=_vn_entropy_bits(best_rho),
        avg_pauli_weight=float(num_f / den_f),
    )


__all__ = [
    "QuantumAGMResult",
    "QuantumAbductionResult",
    "ozawa_commutator_projector",
    "quantum_abductive_synthesis",
    "quantum_agm_revise",
    "quantum_exists_projector",
    "quantum_forall_projector",
    "quantum_relation_compose",
]
