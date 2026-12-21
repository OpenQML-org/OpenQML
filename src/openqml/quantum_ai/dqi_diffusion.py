"""Decoded Quantum Interferometry (DQI) & Petz Recovery Quantum Diffusion (2025-2026 SOTA).

Implements:
1. ``DQIDirectCollapseSolver``: Exact Decoded Quantum Interferometry (Jordan et al.,
   Nature 646, 831-836, 2025, arXiv:2408.08292; QD-HDQI, arXiv:2610.03566, Oct 2026)
   using optimal tridiagonal Jacobi-matrix Dicke weights, coherent syndrome mapping
   B^T y, syndrome uncomputation, and O(N log N) Fast Walsh-Hadamard Transform (H^{otimes n})
   for single-shot constructive interference collapse onto optimal structured bitstrings.
2. ``PetzRecoveryDiffusionChannel``: Exact Measurement-Based Quantum Diffusion reverse
   Fokker-Planck channel via the Petz recovery map (Liu, Zhuang, Hou, & You,
   arXiv:2508.08799):
       R_{sigma, F_t}(X) = sigma^{1/2} F_t^dag( F_t(sigma)^{-1/2} X F_t(sigma)^{-1/2} ) sigma^{1/2}
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.linalg import eigh_tridiagonal

from ..compute.kernel import check_qubit_memory_budget
from .config import QuantumAIError


def optimal_dqi_jacobi_weights(m: int, ell: int, d: float = 0.0) -> np.ndarray:
    """Compute optimal DQI Dicke weights via the principal eigenvector of Jacobi matrix A(m, ell,
    d).
    """
    if ell < 1 or ell > m:
        raise QuantumAIError(
            f"DQI degree ell must satisfy 1 <= ell <= m, got ell={ell}, m={m}.",
            code="INVALID_DQI_DEGREE",
        )
    diag = np.arange(ell + 1, dtype=np.float64) * d
    off_diag = np.sqrt(
        np.arange(1, ell + 1, dtype=np.float64) * (m - np.arange(0, ell, dtype=np.float64))
    )
    _, evecs = eigh_tridiagonal(diag, off_diag, select="i", select_range=(ell, ell))
    w = evecs[:, 0]
    return w / float(np.linalg.norm(w))


def fast_walsh_hadamard(state: np.ndarray) -> np.ndarray:
    """Exact normalized H^{otimes n} on a 2^n statevector in O(n 2^n) time."""
    x = np.asarray(state, dtype=np.complex128).copy()
    n = x.shape[0]
    h = 1
    while h < n:
        x = x.reshape(-1, 2, h)
        u = x[:, 0, :].copy()
        v = x[:, 1, :].copy()
        x[:, 0, :] = u + v
        x[:, 1, :] = u - v
        x = x.reshape(n)
        h <<= 1
    return x / np.sqrt(n)


class DQIDirectCollapseSolver:
    """Exact statevector DQI direct-collapse solver for structured max-XORSAT objectives.

    Given parity matrix B in F_2^{m x n} and target vector v in F_2^m, prepares the
    polynomial-filtered state |P(f)> proportional to sum_x P(f(x)) |x> via:
      1. Optimal Jacobi-weighted Dicke error superposition with constraint phases (-1)^{v.y}.
      2. Coherent syndrome computation |y>|B^T y> & unique syndrome uncomputation.
      3. H^{otimes n} Walsh-Hadamard constructive interference -> one-shot Born collapse.
    """

    def __init__(
        self,
        parity_matrix: np.ndarray,
        target_vec: np.ndarray,
        ell: int,
        *,
        max_memory_mb: float | None = None,
    ) -> None:
        self.parity_matrix = np.asarray(parity_matrix, dtype=np.uint8) & 1
        self.target_vec = np.asarray(target_vec, dtype=np.uint8) & 1
        if self.parity_matrix.ndim != 2:
            raise QuantumAIError("parity_matrix must be 2D (m, n).", code="INVALID_DQI_MATRIX")
        self.m, self.n = self.parity_matrix.shape
        if self.target_vec.shape != (self.m,):
            raise QuantumAIError("One target is required per row.", code="INVALID_DQI_MATRIX")
        self.max_memory_mb = max_memory_mb
        self.ell = ell
        self.weights = optimal_dqi_jacobi_weights(self.m, self.ell, d=0.0)

    def prepare_interference_state(self) -> tuple[np.ndarray, float]:
        """Return (|P(f)> statevector of length 2^n, syndrome_collision_rate)."""
        check_qubit_memory_budget(
            self.n, copies=5, max_memory_mb=self.max_memory_mb, label="DQI state preparation"
        )
        syndrome_amp = np.zeros(1 << self.n, dtype=np.complex128)
        seen = np.zeros(syndrome_amp.size, dtype=bool)
        collisions = 0
        total_terms = 0
        bit_weights = 1 << np.arange(self.n - 1, -1, -1, dtype=np.int64)

        for k in range(self.ell + 1):
            norm_k = float(self.weights[k]) / math.sqrt(math.comb(self.m, k))
            for ones_idx in itertools.combinations(range(self.m), k):
                total_terms += 1
                phase = -1.0 if (sum(int(self.target_vec[i]) for i in ones_idx) & 1) else 1.0
                if k == 0:
                    syn_int = 0
                else:
                    syn_vec = np.bitwise_xor.reduce(self.parity_matrix[list(ones_idx)], axis=0)
                    syn_int = int(np.dot(syn_vec, bit_weights))
                if seen[syn_int]:
                    collisions += 1
                else:
                    seen[syn_int] = True
                syndrome_amp[syn_int] += norm_k * phase

        norm = float(np.linalg.norm(syndrome_amp))
        if norm > 1e-12:
            syndrome_amp /= norm
        psi_out = fast_walsh_hadamard(syndrome_amp)
        return psi_out, collisions / max(total_terms, 1)

    def sample_direct(
        self,
        num_shots: int,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Single-shot Born-rule collapse returning (bitstrings, satisfied_counts,
        mean_fraction).
        """
        rng = np.random.default_rng(seed)
        psi, _ = self.prepare_interference_state()
        probs = np.abs(psi) ** 2
        probs /= float(np.sum(probs))
        idx = rng.choice(1 << self.n, size=num_shots, p=probs)
        bits = ((idx[:, None] >> np.arange(self.n - 1, -1, -1)) & 1).astype(np.uint8)
        parity = (bits @ self.parity_matrix.T) & 1
        satisfied = np.sum(parity == self.target_vec[None, :], axis=1)
        return bits, satisfied, float(np.mean(satisfied) / self.m)


def _psd_matrix_power_np(mat: np.ndarray, power: float, eps: float = 1e-8) -> np.ndarray:
    mat_h = 0.5 * (mat + mat.conj().T)
    evals, evecs = np.linalg.eigh(mat_h)
    evals = np.maximum(evals, eps)
    return (evecs * (evals**power)) @ evecs.conj().T


def pauli_twirled_diffusion_channel(
    rho: np.ndarray,
    num_qubits: int,
    gamma_t: float,
) -> np.ndarray:
    """Exact local Pauli-twirled forward measurement diffusion F_t (MBQDM, arXiv:2508.08799)."""
    p_keep = float(np.exp(-4.0 * gamma_t / (3.0 * num_qubits)))
    state = np.asarray(rho, dtype=np.complex128).reshape((2,) * (2 * num_qubits))
    eye2 = np.eye(2, dtype=np.complex128)
    for q in range(num_qubits):
        tr_q = np.trace(state, axis1=q, axis2=q + num_qubits) * 0.5
        rem_dims = [d for d in range(2 * num_qubits) if d not in (q, q + num_qubits)]
        expanded = np.einsum("...,ab->...ab", tr_q, eye2)
        inv_perm = [0] * (2 * num_qubits)
        for idx, d in enumerate(rem_dims + [q, q + num_qubits]):
            inv_perm[d] = idx
        state = p_keep * state + (1.0 - p_keep) * np.transpose(expanded, inv_perm)
    dim = 1 << num_qubits
    return state.reshape((dim, dim))


def petz_recovery_map(
    rho_noisy: np.ndarray,
    sigma_ref: np.ndarray,
    num_qubits: int,
    gamma_t: float,
    eps: float = 1e-7,
) -> np.ndarray:
    """Exact Petz recovery map R_{sigma, F_t}(rho_noisy) inverting local Pauli diffusion."""
    f_sigma = pauli_twirled_diffusion_channel(sigma_ref, num_qubits, gamma_t)
    f_sigma_inv_sqrt = _psd_matrix_power_np(f_sigma, -0.5, eps=eps)
    sigma_sqrt = _psd_matrix_power_np(sigma_ref, 0.5, eps=eps)
    inner = f_sigma_inv_sqrt @ rho_noisy @ f_sigma_inv_sqrt
    # F_t is unital & self-adjoint for local Pauli depolarization
    recovered = (
        sigma_sqrt @ pauli_twirled_diffusion_channel(inner, num_qubits, gamma_t) @ sigma_sqrt
    )
    recovered = 0.5 * (recovered + recovered.conj().T)
    tr = float(np.real(np.trace(recovered)))
    return recovered / max(tr, eps)
