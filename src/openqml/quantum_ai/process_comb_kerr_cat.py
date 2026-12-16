"""Multi-Time Quantum Process Tensors (Quantum Combs) & Kerr-Cat Biased-Noise Bosonic Qubits.

Implements 2025-2026 breakthroughs in non-Markovian multi-time quantum memory and bosonic hardware:
- Exact Choi-Jamiolkowski Quantum Process Tensor / Quantum Comb construction, recursive causality
  hierarchy verification Tr_{o_k} T^{(k)} = T^{(k-1)} (x) I_{i_k}, operator-Schmidt temporal
  entanglement entropy, PPT negativity, and Choi QMI (arXiv:2509.07661, arXiv:2610.10684,
  arXiv:2508.17075)
- Exact Fock-space Kerr-Cat parametric oscillator diagonalization H = Delta a^dag a - K a^dag^2 a^2
  + eps_2 (a^dag^2 + a^2), parity conservation, cat-manifold degeneracy, confining gap omega_01,
  and sparse Liouvillian exponential bit-flip suppression vs linear phase-flip scaling
  (arXiv:2611.04868, arXiv:2610.28749, PRX 15, 011070 / arXiv:2409.17556)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, svdvals
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigs
from scipy.special import gammaln


@dataclass(frozen=True, slots=True)
class CombCausalityResult:
    """Causality hierarchy verification metrics for a K-step Quantum Process Tensor."""

    hermitian_err: float
    min_eigenvalue: float
    max_hierarchy_err: float
    base_trace_err: float
    total_trace: float


@dataclass(frozen=True, slots=True)
class ProcessMemoryResult:
    """Multi-time non-Markovianity and temporal quantum memory metrics across a causal cut."""

    operator_schmidt_rank: int
    temporal_entropy_nats: float
    ppt_negativity: float
    log_negativity_bits: float
    choi_qmi_bits: float


@dataclass(frozen=True, slots=True)
class KerrCatSpectrumResult:
    """Exact Fock-space spectral diagnostics of a Kerr-Cat bosonic qubit."""

    e0_doublet: tuple[float, float]
    degeneracy_splitting: float
    confining_gap_01: float
    parities: tuple[float, float, float, float]
    fidelity_even_cat: float
    fidelity_odd_cat: float
    parity_commutator_err: float
    mean_photon_number: float


@dataclass(frozen=True, slots=True)
class KerrCatBiasResult:
    """Liouvillian bit-flip vs phase-flip decay rates and exponential noise bias."""

    alpha: float
    gamma_x: float
    gamma_z: float
    noise_bias: float
    steady_state_eig_abs: float


def _partial_trace(rho: np.ndarray, dims: list[int], keep: list[int]) -> np.ndarray:
    keep_sorted = sorted(keep)
    trace_out = [i for i in range(len(dims)) if i not in keep_sorted]
    tensor = rho.reshape(dims + dims)
    for idx in sorted(trace_out, reverse=True):
        n_half = tensor.ndim // 2
        tensor = np.trace(tensor, axis1=idx, axis2=idx + n_half)
    d_keep = int(np.prod([dims[i] for i in keep_sorted])) if keep_sorted else 1
    return tensor.reshape((d_keep, d_keep))


def build_process_tensor_choi(
    rho_se: np.ndarray,
    unitaries: list[np.ndarray],
    d_s: int,
    d_e: int,
) -> np.ndarray:
    """Construct exact K-step Process Tensor Choi matrix on (o_0, i_1, o_1, ..., i_K, o_K)."""
    d_prev = int(d_s)
    T_curr = np.asarray(rho_se, dtype=np.complex128).reshape(d_s, d_e, d_s, d_e)
    for U_mat in unitaries:
        U = np.asarray(U_mat, dtype=np.complex128).reshape(d_s, d_e, d_s, d_e)
        T_next = np.einsum("aebf,ogie,OhIf->aiogbIOh", T_curr, U, U.conj(), optimize=True)
        d_prev *= d_s * d_s
        T_curr = T_next.reshape(d_prev, d_e, d_prev, d_e)
    return np.einsum("aebe->ab", T_curr)


def verify_comb_causality(t_k: np.ndarray, k_steps: int, d_s: int) -> CombCausalityResult:
    """Verify Hermiticity, PSD, and exact recursive causality Tr_{o_k} T^{(k)} = T^{(k-1)} (x)
    I_{i_k}.
    """
    T = np.asarray(t_k, dtype=np.complex128)
    herm_err = float(np.linalg.norm(T - T.conj().T))
    min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (T + T.conj().T))))
    T_curr = T.copy()
    dims = [d_s] * (2 * k_steps + 1)
    hierarchy_errs: list[float] = []
    for _ in range(k_steps, 0, -1):
        tr_ok = _partial_trace(T_curr, dims, list(range(len(dims) - 1)))
        T_prev = _partial_trace(tr_ok, dims[:-1], list(range(len(dims) - 2))) / d_s
        hierarchy_errs.append(float(np.linalg.norm(tr_ok - np.kron(T_prev, np.eye(d_s)))))
        T_curr = T_prev
        dims = dims[:-2]
    return CombCausalityResult(
        hermitian_err=herm_err,
        min_eigenvalue=min_eig,
        max_hierarchy_err=max(hierarchy_errs, default=0.0),
        base_trace_err=abs(float(np.real(np.trace(T_curr))) - 1.0),
        total_trace=float(np.real(np.trace(T))),
    )


def process_tensor_memory_metrics(
    t_k: np.ndarray,
    k_steps: int,
    d_s: int,
    cut_k: int,
    *,
    tol: float = 1e-12,
) -> ProcessMemoryResult:
    """Compute operator-Schmidt rank, temporal entropy, PPT negativity, and Choi QMI across
    cut_k.
    """
    T = np.asarray(t_k, dtype=np.complex128)
    d_h = d_s ** (2 * cut_k + 1)
    d_f = d_s ** (2 * (k_steps - cut_k))
    T_4 = T.reshape(d_h, d_f, d_h, d_f)
    s = svdvals(T_4.transpose(1, 3, 0, 2).reshape(d_f * d_f, d_h * d_h))
    s_pos = s[s > tol]
    p = (s_pos**2) / np.sum(s_pos**2)
    s_temp = float(-np.sum(p * np.log(p)))

    rho = T / np.trace(T)
    rho_4 = rho.reshape(d_h, d_f, d_h, d_f)
    rho_pt = rho_4.transpose(0, 3, 2, 1).reshape(d_h * d_f, d_h * d_f)
    eigs_pt = np.linalg.eigvalsh(0.5 * (rho_pt + rho_pt.conj().T))
    neg = float(np.sum(np.abs(eigs_pt[eigs_pt < -tol])))
    log_neg = float(np.log2(max(float(np.sum(np.abs(eigs_pt))), 1.0)))

    def _vn_bits(m: np.ndarray) -> float:
        ev = np.linalg.eigvalsh(0.5 * (m + m.conj().T))
        ev = ev[ev > 1e-15]
        return float(-np.sum(ev * np.log2(ev)))

    rho_h = np.einsum("hfHf->hH", rho_4)
    rho_f = np.einsum("hfhF->fF", rho_4)
    qmi_bits = max(0.0, _vn_bits(rho_h) + _vn_bits(rho_f) - _vn_bits(rho))
    return ProcessMemoryResult(
        operator_schmidt_rank=int(len(s_pos)),
        temporal_entropy_nats=s_temp,
        ppt_negativity=neg,
        log_negativity_bits=log_neg,
        choi_qmi_bits=qmi_bits,
    )


def kerr_cat_spectrum(
    n_fock: int,
    kerr_k: float,
    alpha: float,
    *,
    delta: float = 0.0,
) -> KerrCatSpectrumResult:
    """Exact Fock-space Kerr-Cat diagonalization, parity, splitting, and cat-manifold fidelity."""
    eps2 = kerr_k * (alpha**2)
    a = np.diag(np.sqrt(np.arange(1, n_fock)), 1).astype(np.complex128)
    ad = a.conj().T
    n_op = ad @ a
    H = delta * n_op - kerr_k * (ad @ ad @ a @ a) + eps2 * (ad @ ad + a @ a)

    evals, evecs = eigh(H)
    order = np.argsort(evals)[::-1]  # highest quasi-energy = cat ground doublet
    evals, evecs = evals[order], evecs[:, order]

    parity_op = np.diag(np.where(np.arange(n_fock) % 2 == 0, 1.0, -1.0))
    parities = tuple(float(np.real(evecs[:, i].conj() @ parity_op @ evecs[:, i])) for i in range(4))

    n_arr = np.arange(n_fock)
    coh_p = np.exp(-0.5 * alpha**2 + n_arr * np.log(max(alpha, 1e-15)) - 0.5 * gammaln(n_arr + 1))
    coh_m = coh_p * ((-1.0) ** n_arr)
    cat_even = (coh_p + coh_m) / np.linalg.norm(coh_p + coh_m)
    cat_odd = (coh_p - coh_m) / np.linalg.norm(coh_p - coh_m)

    p_gs = np.outer(evecs[:, 0], evecs[:, 0].conj()) + np.outer(evecs[:, 1], evecs[:, 1].conj())
    return KerrCatSpectrumResult(
        e0_doublet=(float(evals[0]), float(evals[1])),
        degeneracy_splitting=float(abs(evals[0] - evals[1])),
        confining_gap_01=float(evals[1] - evals[2]),
        parities=parities,  # type: ignore[arg-type]
        fidelity_even_cat=float(np.real(cat_even.conj() @ p_gs @ cat_even)),
        fidelity_odd_cat=float(np.real(cat_odd.conj() @ p_gs @ cat_odd)),
        parity_commutator_err=float(np.linalg.norm(H @ parity_op - parity_op @ H)),
        mean_photon_number=float(np.real(evecs[:, 0].conj() @ n_op @ evecs[:, 0])),
    )


def kerr_cat_liouvillian_rates(
    n_fock: int,
    kerr_k: float,
    alpha: float,
    kappa1: float,
    kappa2: float,
    *,
    n_th: float = 0.05,
) -> KerrCatBiasResult:
    """Compute bit-flip rate Gamma_X, phase-flip rate Gamma_Z, and noise bias from sparse
    Liouvillian.
    """
    eps2 = kerr_k * (alpha**2)
    a = diags(np.sqrt(np.arange(1, n_fock)), 1, shape=(n_fock, n_fock), format="csc", dtype=complex)
    ad = a.conj().T
    I_N = eye(n_fock, format="csc", dtype=complex)
    H = -kerr_k * (ad @ ad @ a @ a) + eps2 * (ad @ ad + a @ a)

    L = -1j * (kron(I_N, H) - kron(H.T, I_N))
    for rate, c in [
        (kappa1 * (1.0 + n_th), a),
        (kappa1 * n_th, ad),
        (kappa2, a @ a - (alpha**2) * I_N),
    ]:
        if rate > 0.0:
            cdc = c.conj().T @ c
            L = L + rate * (kron(c.conj(), c) - 0.5 * kron(I_N, cdc) - 0.5 * kron(cdc.T, I_N))

    evals = eigs(L, k=4, sigma=1e-9, return_eigenvectors=False)
    rates = np.sort(-np.real(evals))
    gamma_x = float(max(rates[1], 1e-30))
    gamma_z = float(max(rates[2], 1e-30))
    return KerrCatBiasResult(
        alpha=float(alpha),
        gamma_x=gamma_x,
        gamma_z=gamma_z,
        noise_bias=float(gamma_z / gamma_x),
        steady_state_eig_abs=float(abs(rates[0])),
    )


__all__ = [
    "CombCausalityResult",
    "KerrCatBiasResult",
    "KerrCatSpectrumResult",
    "ProcessMemoryResult",
    "build_process_tensor_choi",
    "kerr_cat_liouvillian_rates",
    "kerr_cat_spectrum",
    "process_tensor_memory_metrics",
    "verify_comb_causality",
]
