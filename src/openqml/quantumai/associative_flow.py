"""Quantum Entangled Dense Associative Memory (QuAM/DAM) & Exact 1-Step Quantum Schrödinger Bridge.

Implements:
- Truncated projector-sum Quantum Entangled Associative Memory (Hu, Agarwal & Martin,
  arXiv:2609.28726, Sep 2026) with O(N^3) entangled-dimer storage scaling and single-shot
  block-triangular CPTP dissipative attractor Kraus operators.
- Exact closed-form 1-step Quantum Schrödinger Bridge Problem (QSBP) propagator with
  Bohm quantum potential squeezing bound (Bordyuh, Clevert & Bertolini, arXiv:2509.25980,
  Sep 2025) for zero-iteration non-autoregressive state transport.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class AssociativeRetrievalResult:
    """Result of single-shot quantum dense associative memory retrieval."""

    retrieved_state: np.ndarray  # normalized complex statevector (D,)
    matched_index: int
    overlap_fidelities: np.ndarray  # (K,) fidelities to stored quantum memories
    energy: float  # <psi | H_proj | psi>


@dataclass(frozen=True, slots=True)
class QSBPBridgeResult:
    """Result of exact 1-step Quantum Schrödinger Bridge marginal computation."""

    mu_t: np.ndarray
    sigma_t: np.ndarray
    beta_effective: float
    quantum_squeezing_bound: float


class QuantumEntangledDAM:
    """Single-shot non-autoregressive Quantum Dense Associative Memory (arXiv:2609.28726).

    Stores K normalized quantum memory states {|psi_mu>} in C^D via projector-sum
    Hamiltonian H = -sum_mu |psi_mu><psi_mu| and retrieves corrupted queries in one shot
    using p-body dense interaction weighting or exact block-triangular CPTP Kraus attractors.
    """

    def __init__(self, memories: np.ndarray, beta: float = 14.0, p_body: int = 4) -> None:
        mem = np.asarray(memories, dtype=np.complex128)
        if mem.ndim != 2 or mem.shape[0] < 1 or mem.shape[1] < 1:
            raise ValueError("memories must be a non-empty 2D array with shape (K, D).")
        if not np.all(np.isfinite(mem)):
            raise ValueError("memories must contain finite values.")
        norms = np.linalg.norm(mem, axis=1, keepdims=True)
        if np.any(norms <= 1e-15):
            raise ValueError("memories must have strictly positive norm.")
        self.memories = mem / norms
        self.num_memories, self.dim = self.memories.shape
        self.beta = float(beta)
        self.p_body = int(p_body)
        # Cached (K, K) memory Gram matrix <psi_mu | psi_nu> for universal O(K^3 + K*D) reduction
        self._gram = self.memories.conj() @ self.memories.T
        self._is_orthonormal = bool(
            np.allclose(self._gram, np.eye(self.num_memories, dtype=np.complex128), atol=1e-12)
        )

    def projector_hamiltonian(self) -> np.ndarray:
        """Exact projector-sum Hamiltonian H = -sum_mu |psi_mu><psi_mu|."""
        return -(self.memories.T @ self.memories.conj())

    def single_shot_retrieve(self, query: np.ndarray) -> AssociativeRetrievalResult:
        """Single-shot p-body dense associative retrieval via pure-quantum Gibbs projection."""
        return self.quantum_gibbs_retrieve(query)

    def quantum_gibbs_retrieve(
        self,
        query: np.ndarray,
        *,
        inverse_temperature: float | None = None,
        p_body: int | None = None,
    ) -> AssociativeRetrievalResult:
        """Pure-quantum p-body imaginary-time Gibbs projector retrieval (zero classical softmax).

        Evolves |query> coherently under exp(-beta * H_eff(|query>) / 2) where
        H_eff(|q>) = -sum_mu |<psi_mu|q>|^(p-2) |psi_mu><psi_mu|.
        Automatically executes in exact O(min(K, D)^3 + K*D) time via Gram-subspace
        spectral duality without forming the D x D Hamiltonian whenever K < D.
        """
        beta_eff = self.beta if inverse_temperature is None else float(inverse_temperature)
        if not np.isfinite(beta_eff) or beta_eff < 0.0:
            raise ValueError("inverse_temperature must be a finite non-negative float.")
        p_eff = self.p_body if p_body is None else int(p_body)
        if p_eff < 2:
            raise ValueError("p_body must be an integer >= 2.")
        q = np.asarray(query, dtype=np.complex128).reshape(-1)
        if q.size != self.dim:
            raise ValueError(f"query length {q.size} does not match memory dimension {self.dim}.")
        if not np.all(np.isfinite(q)):
            raise ValueError("query state must contain only finite entries.")
        q_norm = float(np.linalg.norm(q))
        if not np.isfinite(q_norm) or q_norm <= 1e-15:
            raise ValueError("query state must have finite non-zero norm.")
        q = q / q_norm

        raw_overlaps = self.memories.conj() @ q
        if p_eff == 2:
            couplings = np.ones(self.num_memories, dtype=np.float64)
        else:
            couplings = np.abs(raw_overlaps) ** (p_eff - 2)

        if self._is_orthonormal:
            e_min = -float(np.max(couplings))
            damp_mem = np.exp(-0.5 * beta_eff * (-couplings - e_min))
            damp_perp = float(np.exp(-0.5 * beta_eff * (0.0 - e_min)))
            evolved = damp_perp * q + ((damp_mem - damp_perp) * raw_overlaps) @ self.memories
        elif self.num_memories < self.dim:
            # Exact O(K^3 + K*D) Gram-subspace spectral duality:
            # H_eff = -B^T B^* with B = diag(sqrt(w)) M; non-zero spectrum of -B^T B^*
            # equals -lambda(G_w) where G_w = diag(sqrt(w)) (M^* M^T) diag(sqrt(w)).
            sqrt_w = np.sqrt(couplings)
            g_w = (sqrt_w[:, None] * self._gram) * sqrt_w[None, :]
            g_w = 0.5 * (g_w + g_w.conj().T)
            lam, u_mat = np.linalg.eigh(g_w)
            keep = lam > 1e-14
            if not np.any(keep):
                evolved = q.copy()
            else:
                lam_pos = lam[keep]
                u_pos = u_mat[:, keep]
                # Exact orthonormal eigenvectors of H_eff: V = B^T U_pos diag(lam_pos^{-1/2})
                # For any |q>, <v_j | q> = lam_pos^{-1/2} (U_pos^dag (sqrt_w * raw_overlaps))
                weighted_ov = sqrt_w * raw_overlaps
                proj_sub = (u_pos.conj().T @ weighted_ov) / np.sqrt(lam_pos)
                # Shift by ground-state eigenvalue E_min = -max(lam_pos)
                e_min = -float(lam_pos[-1])
                damp_sub = np.exp(-0.5 * beta_eff * (-lam_pos - e_min))
                damp_perp = float(np.exp(-0.5 * beta_eff * (0.0 - e_min)))

                # Combine subspace and orthogonal-complement parts without forming V explicitly
                # q_perp = q - V proj_sub => damp_perp * q + V ((damp_sub - damp_perp) * proj_sub)
                delta_coeff = ((damp_sub - damp_perp) * proj_sub) / np.sqrt(lam_pos)
                mem_weights = sqrt_w * (u_pos @ delta_coeff)
                evolved = damp_perp * q + (mem_weights @ self.memories)
        else:
            if p_eff == 2:
                h_eff = self.projector_hamiltonian()
            else:
                weighted = self.memories * couplings[:, None]
                h_eff = -(self.memories.T @ weighted.conj())
            h_eff = 0.5 * (h_eff + h_eff.conj().T)
            evals, evecs = np.linalg.eigh(h_eff)
            shifted = evals - float(evals[0])
            damp = np.exp(-0.5 * beta_eff * shifted)
            coeffs = evecs.conj().T @ q
            evolved = evecs @ (damp * coeffs)

        ev_norm = float(np.linalg.norm(evolved))
        if ev_norm <= 1e-15:
            evolved = self.memories[int(np.argmax(np.abs(raw_overlaps)))].copy()
        else:
            evolved = evolved / ev_norm

        out_overlaps = self.memories.conj() @ evolved
        out_fidelities = np.abs(out_overlaps) ** 2
        energy = -float(np.sum(out_fidelities))
        matched = int(np.argmax(out_fidelities))
        return AssociativeRetrievalResult(
            retrieved_state=evolved,
            matched_index=matched,
            overlap_fidelities=out_fidelities,
            energy=energy,
        )

    def build_single_shot_cptp_kraus(self, basin_projectors: list[np.ndarray]) -> list[np.ndarray]:
        """Construct single-shot CPTP attractor Kraus operators (sum K^dag K = I).

        Maps any density matrix supported on mutually orthogonal basin D_mu directly to
        |psi_mu><psi_mu| in a single channel application.
        """
        if len(basin_projectors) != self.num_memories:
            raise ValueError("Number of basin projectors must match number of memories.")
        herm_basins: list[np.ndarray] = []
        total_gram = np.zeros((self.dim, self.dim), dtype=np.complex128)
        for p_mu in basin_projectors:
            p_c = np.asarray(p_mu, dtype=np.complex128)
            p_herm = 0.5 * (p_c + p_c.conj().T)
            e_p, v_p = np.linalg.eigh(p_herm)
            e_p = np.maximum(e_p, 0.0)
            p_psd = (v_p * e_p[None, :]) @ v_p.conj().T
            p_psd = 0.5 * (p_psd + p_psd.conj().T)
            herm_basins.append(p_psd)
            total_gram += p_psd

        total_gram = 0.5 * (total_gram + total_gram.conj().T)
        g_evals, g_evecs = np.linalg.eigh(total_gram)
        support_mask = g_evals > 1e-12
        needs_pgm = bool(np.any(g_evals > 1.0 + 1e-10))

        if needs_pgm:
            inv_sqrt_vals = np.where(
                support_mask, 1.0 / np.sqrt(np.where(support_mask, g_evals, 1.0)), 0.0
            )
            s_inv_sqrt = (g_evecs * inv_sqrt_vals[None, :]) @ g_evecs.conj().T
            effects = [
                0.5 * (s_inv_sqrt @ b @ s_inv_sqrt + (s_inv_sqrt @ b @ s_inv_sqrt).conj().T)
                for b in herm_basins
            ]
            covered = (g_evecs[:, support_mask]) @ g_evecs[:, support_mask].conj().T
        else:
            effects = herm_basins
            covered = total_gram

        kraus_ops: list[np.ndarray] = []
        for mu, eff in enumerate(effects):
            evals, evecs = np.linalg.eigh(eff)
            keep = evals > 1e-12
            if np.any(keep):
                psi_mu = self.memories[mu : mu + 1].T  # (D, 1)
                scaled_vecs = evecs[:, keep] * np.sqrt(evals[keep])[None, :]
                for j in range(scaled_vecs.shape[1]):
                    d_vec = scaled_vecs[:, j : j + 1]
                    kraus_ops.append(psi_mu @ d_vec.conj().T)

        rem = np.eye(self.dim, dtype=np.complex128) - covered
        rem = 0.5 * (rem + rem.conj().T)
        r_evals, r_evecs = np.linalg.eigh(rem)
        r_keep = r_evals > 1e-12
        if np.any(r_keep):
            r_sqrt = (r_evecs[:, r_keep] * np.sqrt(r_evals[r_keep])[None, :]) @ r_evecs[
                :, r_keep
            ].conj().T
            kraus_ops.append(r_sqrt)
        return kraus_ops

    @staticmethod
    def apply_cptp_attractor(rho: np.ndarray, kraus_ops: list[np.ndarray]) -> np.ndarray:
        """Apply single-shot dissipative attractor channel Lambda(rho) = sum_k K_k rho K_k^dag."""
        out = np.zeros_like(rho, dtype=np.complex128)
        for k_op in kraus_ops:
            out += k_op @ rho @ k_op.conj().T
        return 0.5 * (out + out.conj().T)


def _spd_sqrt_and_inv_sqrt(mat: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    sym = 0.5 * (mat + mat.T)
    evals, evecs = np.linalg.eigh(sym)
    evals = np.maximum(evals, eps)
    sqrt_m = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
    inv_sqrt_m = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
    return sqrt_m, inv_sqrt_m


def exact_qsbp_gaussian_bridge(
    mu0: np.ndarray,
    sigma0: np.ndarray,
    mu1: np.ndarray,
    sigma1: np.ndarray,
    t: float,
    beta: float = 0.25,
) -> QSBPBridgeResult:
    """Exact closed-form 1-step Quantum Schrödinger Bridge (Bordyuh et al., arXiv:2509.25980).

    Solves the complex Quantum Riccati equation analytically in O(d^3) with 0 iterative steps:
      Sigma(t) = S0^{-1/2} [(1-t) S0 + t (S0^{1/2} S1 S0^{1/2} - beta^2 I)^{1/2}]^2 S0^{-1/2}
                 + t * beta^2 * S0^{-1}
    """
    m0 = np.asarray(mu0, dtype=np.float64)
    m1 = np.asarray(mu1, dtype=np.float64)
    s0 = np.asarray(sigma0, dtype=np.float64)
    s1 = np.asarray(sigma1, dtype=np.float64)
    if not (0.0 <= t <= 1.0):
        raise ValueError("Bridge time t must lie in [0, 1].")

    sqrt_s0, inv_sqrt_s0 = _spd_sqrt_and_inv_sqrt(s0)
    s0_inv = inv_sqrt_s0 @ inv_sqrt_s0
    s_tilde = 0.5 * (sqrt_s0 @ s1 @ sqrt_s0 + (sqrt_s0 @ s1 @ sqrt_s0).T)
    evals, evecs = np.linalg.eigh(s_tilde)

    squeezing_bound = float(np.sqrt(max(float(np.min(evals)), 1e-10)))
    beta_eff = min(abs(float(beta)), squeezing_bound * 0.999)
    g_eigs = np.sqrt(np.maximum(evals - beta_eff**2, 1e-10))
    g_mat = (evecs * g_eigs[None, :]) @ evecs.T

    inner = (1.0 - t) * s0 + t * g_mat
    sigma_t = inv_sqrt_s0 @ (inner @ inner) @ inv_sqrt_s0 + t * (beta_eff**2) * s0_inv
    sigma_t = 0.5 * (sigma_t + sigma_t.T)
    mu_t = m0 + (m1 - m0) * t
    return QSBPBridgeResult(
        mu_t=mu_t,
        sigma_t=sigma_t,
        beta_effective=beta_eff,
        quantum_squeezing_bound=squeezing_bound,
    )
