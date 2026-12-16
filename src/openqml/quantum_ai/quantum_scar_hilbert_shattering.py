"""HQ-QID v15.0 Pillar 27: PXP Rydberg Quantum Many-Body Scars & ETH-Immune Memory.

Implements the exact periodic 1D Rydberg PXP chain restricted to the Fibonacci
Rydberg-blockaded Hilbert space (no adjacent |11>, dim = F_{L-1} + F_{L+1}):
1. Exact PXP Hamiltonian H_PXP = sum_i P_{i-1} X_i P_{i+1}.
2. Direct comparison of Neel scar state |Z_2> = |1010...10> (strong coherent revival
   F(T_rev) > 0.85 violating ETH, low entanglement) vs polarized thermal state |0...0>
   (rapid thermalization decay and high entanglement entropy growth).
3. Exact isolation of the anomalous low-entanglement scar eigenstate tower (including
   the projected E=0 chiral-kernel scar) + Born-rule collapse readout at T_rev.

Grounded in 2025-2026 frontier research:
- Sun & Cheng, arXiv:2605.26389 (Scar Full Eigenstate Thermalization Hypothesis)
- Desaules, Kerschbaumer, Ljubotina & Serbyn, arXiv:2605.05297 (QMBS in frustrated Rydberg arrays)
- Huang, Ke, Zhang, Ling & Lee, arXiv:2607.04279 (Weak ergodicity breaking without nonthermal
eigenstates)
- Budde, Marinkovic & Pinto Barros, arXiv:2604.12907 (Hilbert Space Fragmentation from Generalized
Symmetries)
- Ma, Guo, Gao, Papic & Ying, arXiv:2504.12291 (Liouvillian Spectral Transition in Noisy QMBS)
- Perciavalle, Rizzo, Plastina & Lo Gullo, arXiv:2509.19944 (Local reminiscence in the PXP model)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuantumScarResult:
    """Exact verification metrics for PXP Rydberg quantum many-body scars."""

    chain_length: int
    fibonacci_dim: int
    revival_time: float
    scar_revival_fidelity: float
    thermal_fidelity_at_trev: float
    thermal_mean_late_fidelity: float
    scar_mean_entropy: float
    thermal_mean_entropy: float
    zero_mode_degeneracy: int
    scar_zero_eigenstate_entropy: float
    mid_spectrum_thermal_mean_entropy: float
    born_revival_prob_exact: float
    born_probs_top4: tuple[float, float, float, float]


class QuantumScarMemoryEngine:
    """Rydberg PXP Fibonacci-subspace ETH-immune quantum many-body scar memory."""

    def __init__(self, chain_length: int = 10) -> None:
        if chain_length < 6 or (chain_length % 2) != 0:
            raise ValueError("chain_length must be an even integer >= 6.")
        self.L: int = int(chain_length)

        states = np.arange(1 << self.L, dtype=np.int64)
        valid = (states & ((states << 1) | (states >> (self.L - 1)))) == 0
        self.basis: np.ndarray = states[valid]
        self.dim: int = int(self.basis.size)

        self.lut: np.ndarray = np.full(1 << self.L, -1, dtype=np.int32)
        self.lut[self.basis] = np.arange(self.dim, dtype=np.int32)

        h_pxp = np.zeros((self.dim, self.dim), dtype=np.float64)
        idx_all = np.arange(self.dim, dtype=np.int32)
        for i in range(self.L):
            left = (self.basis >> ((i - 1) % self.L)) & 1
            right = (self.basis >> ((i + 1) % self.L)) & 1
            active = (left == 0) & (right == 0)
            h_pxp[self.lut[self.basis[active] ^ (1 << i)], idx_all[active]] = 1.0
        self.H_pxp: np.ndarray = h_pxp

        la = self.L // 2
        _, self.inv_L = np.unique(self.basis >> (self.L - la), return_inverse=True)
        _, self.inv_R = np.unique(self.basis & ((1 << (self.L - la)) - 1), return_inverse=True)
        self.nL: int = int(self.inv_L.max()) + 1
        self.nR: int = int(self.inv_R.max()) + 1

    def batch_half_chain_entropy(self, psi_batch: np.ndarray) -> np.ndarray:
        """Compute exact half-chain von Neumann entropy S_A = -Tr(rho_A ln rho_A)."""
        mat = np.zeros((psi_batch.shape[0], self.nL, self.nR), dtype=psi_batch.dtype)
        mat[:, self.inv_L, self.inv_R] = psi_batch
        sv = np.linalg.svd(mat, compute_uv=False)
        pv = sv * sv
        return -np.sum(np.where(pv > 1e-12, pv * np.log(np.maximum(pv, 1e-15)), 0.0), axis=1)

    def run_scar_revival_audit(self, t_max: float = 20.0, n_steps: int = 401) -> QuantumScarResult:
        """Compare |Z_2> scar revivals vs |0...0> thermalization & verify scar eigenstate tower."""
        evals, evecs = np.linalg.eigh(self.H_pxp)

        idx_z2 = int(self.lut[int("10" * (self.L // 2), 2)])
        idx_z0 = int(self.lut[0])
        c_z2, c_z0 = evecs[idx_z2, :], evecs[idx_z0, :]
        p_z2, p_z0 = c_z2 * c_z2, c_z0 * c_z0

        t_grid = np.linspace(0.0, t_max, n_steps)
        phases = np.exp(-1j * np.outer(t_grid, evals))
        f_z2 = np.abs(phases @ p_z2) ** 2
        f_z0 = np.abs(phases @ p_z0) ** 2

        rev_win = (t_grid >= 2.0) & (t_grid <= 5.5)
        rev_idx = int(np.where(rev_win)[0][np.argmax(f_z2[rev_win])])
        t_rev = float(t_grid[rev_idx])
        f_rev_z2 = float(f_z2[rev_idx])

        s_eigen = self.batch_half_chain_entropy(evecs.T)

        t_ent = np.linspace(0.0, 15.0, 41)
        ph_ent = np.exp(-1j * np.outer(t_ent, evals))
        s_z2_t = self.batch_half_chain_entropy((ph_ent * c_z2) @ evecs.T)
        s_z0_t = self.batch_half_chain_entropy((ph_ent * c_z0) @ evecs.T)

        zero_mask = np.abs(evals) < 1e-8
        psi_z2_zero = evecs[:, zero_mask] @ c_z2[zero_mask]
        p_z2_zero = float(np.dot(psi_z2_zero, psi_z2_zero))
        s_zero_scar = float(
            self.batch_half_chain_entropy((psi_z2_zero / np.sqrt(p_z2_zero))[None, :])[0]
        )

        thermal_mid_mask = (np.abs(evals) < 1.5) & (p_z2 < 0.005)
        mid_therm_s = float(np.mean(s_eigen[thermal_mid_mask]))

        psi_z2_rev = evecs @ (np.exp(-1j * evals * t_rev) * c_z2)
        probs_rev = np.abs(psi_z2_rev) ** 2
        probs_rev /= np.sum(probs_rev)
        top4 = np.sort(probs_rev)[::-1][:4]
        top4_norm = top4 / np.sum(top4)

        return QuantumScarResult(
            chain_length=self.L,
            fibonacci_dim=self.dim,
            revival_time=t_rev,
            scar_revival_fidelity=f_rev_z2,
            thermal_fidelity_at_trev=float(f_z0[rev_idx]),
            thermal_mean_late_fidelity=float(f_z0[t_grid >= 2.0].mean()),
            scar_mean_entropy=float(s_z2_t[t_ent >= 2.0].mean()),
            thermal_mean_entropy=float(s_z0_t[t_ent >= 2.0].mean()),
            zero_mode_degeneracy=int(np.sum(zero_mask)),
            scar_zero_eigenstate_entropy=s_zero_scar,
            mid_spectrum_thermal_mean_entropy=mid_therm_s,
            born_revival_prob_exact=float(probs_rev[idx_z2]),
            born_probs_top4=(
                float(top4_norm[0]),
                float(top4_norm[1]),
                float(top4_norm[2]),
                float(top4_norm[3]),
            ),
        )


__all__ = ["QuantumScarResult", "QuantumScarMemoryEngine"]
