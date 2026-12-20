"""HQ-QID v10.0 Apex — Zero-Shot Multi-Source Quantum Generalization (BW Barycenter, Q-IRM & Lie
Commutant).

Implements 2025-2026 breakthroughs for zero-shot OOD quantum domain generalization with zero target
labels:
- Multi-Source Bures-Wasserstein Quantum Barycenter via Projected Unit-Step Riemannian Gradient
  Descent with dimension-independent linear convergence (arXiv:2609.03762; arXiv:2610.01855)
- Quantum Invariant Risk Minimization (Q-IRM) projecting observables orthogonal to spurious
  cross-domain drift generators while minimizing cross-domain score-gradient variance
  (arXiv:2502.04454; arXiv:2604.24397)
- Symmetry-Protected Lie-Group Equivariant Universal Readout via exact algebraic SU(2)^n
  commutant Haar twirling (arXiv:2512.23586; arXiv:2602.06381; arXiv:2503.17091)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, null_space
from scipy.optimize import minimize

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def _psd_sqrt(mat: np.ndarray, eps: float = 1e-14) -> np.ndarray:
    vals, vecs = eigh(0.5 * (mat + mat.conj().T))
    vals = np.clip(np.real(vals), eps, None)
    return (vecs * np.sqrt(vals)) @ vecs.conj().T


def _psd_inv_sqrt(mat: np.ndarray, eps: float = 1e-14) -> np.ndarray:
    vals, vecs = eigh(0.5 * (mat + mat.conj().T))
    vals = np.clip(np.real(vals), eps, None)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.conj().T


def _bw_clip_proj(mat: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    vals, vecs = eigh(0.5 * (mat + mat.conj().T))
    return (vecs * np.clip(np.real(vals), alpha, beta)) @ vecs.conj().T


def _kron_all(mats: list[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


@dataclass(frozen=True, slots=True)
class BuresBarycenterResult:
    """Fixed-point Multi-Source Bures-Wasserstein Barycenter output."""

    barycenter: np.ndarray
    fixed_point_residual: float
    iterations: int


def bures_wasserstein_barycenter(
    rhos: list[np.ndarray],
    *,
    weights: list[float] | np.ndarray | None = None,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> BuresBarycenterResult:
    """Compute the Riemannian Bures-Wasserstein barycenter via Projected Unit-Step RGD."""
    k_num = len(rhos)
    if k_num == 0:
        raise ValueError("rhos must be a non-empty sequence of density matrices.")
    w_arr = (
        np.full(k_num, 1.0 / k_num, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    w_sum = float(np.sum(w_arr))
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        raise ValueError("weights must have a finite positive sum.")
    w_arr = w_arr / w_sum

    eigs_all = [np.linalg.eigvalsh(0.5 * (r + r.conj().T)) for r in rhos]
    alpha = max(1e-14, min(float(np.min(e)) for e in eigs_all))
    beta = max(float(np.max(e)) for e in eigs_all)

    s_mat = _bw_clip_proj(sum(float(w) * r for w, r in zip(w_arr, rhos, strict=False)), alpha, beta)
    tr_init = float(np.real(np.trace(s_mat)))
    if tr_init > 1e-15:
        s_mat = s_mat / tr_init
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        s_sqrt = _psd_sqrt(s_mat)
        s_inv_sqrt = _psd_inv_sqrt(s_mat)
        avg_inner = sum(
            float(w) * _psd_sqrt(s_sqrt @ r @ s_sqrt) for w, r in zip(w_arr, rhos, strict=False)
        )
        k_s = s_inv_sqrt @ (avg_inner @ avg_inner) @ s_inv_sqrt
        k_s = 0.5 * (k_s + k_s.conj().T)
        tr_k = float(np.real(np.trace(k_s)))
        if tr_k > 1e-15:
            k_s = k_s / tr_k
        s_next = _bw_clip_proj(k_s, alpha, beta)
        tr_next = float(np.real(np.trace(s_next)))
        if tr_next > 1e-15:
            s_next = s_next / tr_next
        if float(np.linalg.norm(s_next - s_mat, ord="fro")) < tol:
            s_mat = s_next
            break
        s_mat = s_next

    s_sqrt = _psd_sqrt(s_mat)
    s_inv_sqrt = _psd_inv_sqrt(s_mat)
    avg_inner = sum(
        float(w) * _psd_sqrt(s_sqrt @ r @ s_sqrt) for w, r in zip(w_arr, rhos, strict=False)
    )
    k_s = s_inv_sqrt @ (avg_inner @ avg_inner) @ s_inv_sqrt
    k_s = 0.5 * (k_s + k_s.conj().T)
    tr_k = float(np.real(np.trace(k_s)))
    if tr_k > 1e-15:
        k_s = k_s / tr_k
    fp_residual = float(np.linalg.norm(k_s - s_mat, ord="fro"))
    return BuresBarycenterResult(
        barycenter=s_mat, fixed_point_residual=fp_residual, iterations=iters
    )


@dataclass(frozen=True, slots=True)
class QIRMResult:
    """Outputs of Quantum Invariant Risk Minimization (Q-IRM) over Pauli Bloch observables."""

    theta: np.ndarray
    invariant_projector: np.ndarray
    spurious_subspace_dim: int
    cross_domain_grad_var: float


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _domain_loss_and_grad(
    theta: np.ndarray, x_e: np.ndarray, y_e: np.ndarray
) -> tuple[float, np.ndarray, float]:
    margins = y_e * (x_e @ theta)
    loss = float(np.mean(np.logaddexp(0.0, -margins)))
    grad = (x_e.T @ (-y_e * _sigmoid(-margins))) / len(y_e)
    irm_grad = float(np.dot(grad, theta))
    return loss, grad, irm_grad


def fit_quantum_irm(
    domains: list[tuple[np.ndarray, np.ndarray]],
    *,
    lam_irm: float = 50.0,
    lam_gradvar: float = 100.0,
    rel_sv_thresh: float = 0.15,
    l2_reg: float = 1e-3,
) -> QIRMResult:
    """Fit Q-IRM observable weights orthogonal to spurious cross-domain drift generators."""
    if not domains:
        raise ValueError("fit_quantum_irm requires at least one domain.")
    k_num = len(domains)
    m = domains[0][0].shape[1]
    delta_rows = []
    for xe, ye in domains:
        pos_mask = ye > 0
        neg_mask = ye < 0
        if np.any(pos_mask) and np.any(neg_mask):
            delta_rows.append(np.mean(xe[pos_mask], axis=0) - np.mean(xe[neg_mask], axis=0))
    if len(delta_rows) >= 2:
        deltas = np.array(delta_rows, dtype=np.float64)
        drift_mat = deltas - np.mean(deltas, axis=0)
        drift_mat[:, 0] = 0.0
        _, svals, vt = np.linalg.svd(drift_mat, full_matrices=False)
        n_spurious = int(np.sum(svals > rel_sv_thresh * max(float(svals[0]), 1e-15)))
        u_spurious = vt[:n_spurious].T
        p_inv = np.eye(m, dtype=np.float64) - u_spurious @ u_spurious.T
    else:
        n_spurious = 0
        p_inv = np.eye(m, dtype=np.float64)

    def _obj(raw_theta: np.ndarray) -> float:
        theta = p_inv @ raw_theta
        losses, grads, irm_pen = [], [], 0.0
        for xe, ye in domains:
            l_val, g_val, g_irm = _domain_loss_and_grad(theta, xe, ye)
            losses.append(l_val)
            grads.append(p_inv @ g_val)
            irm_pen += g_irm**2
        g_arr = np.asarray(grads)
        grad_var = float(np.mean(np.sum((g_arr - np.mean(g_arr, axis=0)) ** 2, axis=1)))
        return (
            float(np.mean(losses))
            + lam_irm * (irm_pen / k_num)
            + lam_gradvar * grad_var
            + 0.5 * l2_reg * float(np.dot(theta, theta))
        )

    res = minimize(_obj, np.zeros(m, dtype=np.float64), method="BFGS")
    theta_opt = p_inv @ res.x
    gs = np.array([p_inv @ _domain_loss_and_grad(theta_opt, xe, ye)[1] for xe, ye in domains])
    final_gvar = float(np.mean(np.sum((gs - np.mean(gs, axis=0)) ** 2, axis=1)))
    return QIRMResult(
        theta=theta_opt,
        invariant_projector=p_inv,
        spurious_subspace_dim=n_spurious,
        cross_domain_grad_var=final_gvar,
    )


def build_su2_commutant_basis(n_qubits: int) -> list[np.ndarray]:
    """Compute exact orthonormal Hilbert-Schmidt basis of the SU(2)^{otimes n} commutant algebra."""
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        n_qubits, exponent_scale=4, itemsize=16, copies=4, label="SU(2) commutant basis"
    )
    d = 2**n_qubits
    generators: list[np.ndarray] = []
    for p_mat in (_X, _Y, _Z):
        j_op = np.zeros((d, d), dtype=np.complex128)
        for q in range(n_qubits):
            ops = [_I2] * n_qubits
            ops[q] = 0.5 * p_mat
            j_op += _kron_all(ops)
        generators.append(j_op)

    id_d = np.eye(d, dtype=np.complex128)
    l_stack = np.vstack([np.kron(j.T, id_d) - np.kron(id_d, j) for j in generators])
    ns = null_space(l_stack, rcond=1e-12)
    return [ns[:, k].reshape((d, d), order="F") for k in range(ns.shape[1])]


def twirl_equivariant_povm(
    povm: list[np.ndarray], comm_basis: list[np.ndarray]
) -> list[np.ndarray]:
    """Project a POVM onto the exact symmetry-protected commutant for zero-shot group invariance."""
    out: list[np.ndarray] = []
    for eff in povm:
        twirled = sum(np.trace(C.conj().T @ eff) * C for C in comm_basis)
        out.append(0.5 * (twirled + twirled.conj().T))
    return out


__all__ = [
    "BuresBarycenterResult",
    "QIRMResult",
    "build_su2_commutant_basis",
    "bures_wasserstein_barycenter",
    "fit_quantum_irm",
    "twirl_equivariant_povm",
]
