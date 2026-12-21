"""Non-Invertible Categorical Symmetry & Chiral GNVW-Index QCA Cognition.

Pure-quantum-physics-native chiral causal-cone processing governed by:
1. Exact Non-Invertible Kramers-Wannier Duality Operator D on an L-site critical
   transverse-field Ising ring satisfying D^dagger D = I + eta, D^2 = (I + eta) T,
   [D, H_Ising(g=1)] = 0, and dim ker(D) = 2^(L-1).
2. Exact 1D Chiral Quantum Cellular Automaton (QCA) composed with Haar-random SU(4)
   Margolus entangling layers, certified by exact GNVW rational index ind(alpha) = +1.0 bit
   (both von Neumann and Renyi-2 Choi mutual information, strictly invariant under
   arbitrary finite-depth local circuits).
3. Categorical symmetry filtering + chiral causal-cone evolution + exact Born collapse.

Theoretical anchors (2025-2026):
- Non-Invertible Quantum Cellular Automata I: https://arxiv.org/abs/2611.22928
- Exact Fibonacci charge responses in golden chain: https://arxiv.org/abs/2607.01151
- Sequential circuits as generalized lattice symmetry: https://arxiv.org/abs/2507.22394
- Noninvertible KW duality for discrete-time Ising chain: https://arxiv.org/abs/2511.03947
- Quantized pumping & GNVW index in chiral Floquet phases: https://arxiv.org/abs/2611.02785
- Algebraic QCA spectrum & GNVW classification: https://arxiv.org/abs/2602.16572
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._random import resolve_seed


def _vn_entropy(rho: np.ndarray) -> float:
    ev = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    ev = ev[ev > 1e-15]
    return float(-np.sum(ev * np.log2(ev)))


def _renyi2_entropy(rho: np.ndarray) -> float:
    return float(-np.log2(max(float(np.real(np.trace(rho @ rho))), 1e-30)))


@dataclass
class NonInvertibleQCAReport:
    """Exact verification metrics for Kramers-Wannier non-invertible symmetry and GNVW chiral
    QCA.
    """

    lattice_size: int
    kw_fusion_error: float
    kw_translation_fusion_error: float
    kw_critical_commutator_error: float
    kw_kernel_dim: int
    kw_odd_sector_annihilation_error: float
    gnvw_shift_index_vn: float
    gnvw_local_index_vn: float
    gnvw_chiral_interacting_index_vn: float
    gnvw_chiral_interacting_index_renyi2: float
    decision_born_probs: np.ndarray


class NonInvertibleQCACognitionEngine:
    """Non-invertible Kramers-Wannier categorical symmetry + chiral GNVW-index QCA engine."""

    def __init__(self, lattice_size: int, seed: int | None = None) -> None:
        seed = resolve_seed(seed)
        if lattice_size < 6 or lattice_size % 2 != 0:
            raise ValueError("lattice_size must be an even integer >= 6.")
        self.L = int(lattice_size)
        self.dim = 1 << self.L
        self.seed = int(seed)

    def _choi_rdm(
        self, u_op: np.ndarray, out_sites: tuple[int, ...], in_sites: tuple[int, ...]
    ) -> np.ndarray:
        psi = u_op.reshape((2,) * (2 * self.L)) / np.sqrt(float(self.dim))
        keep = list(out_sites) + [self.L + i for i in in_sites]
        tr = [i for i in range(2 * self.L) if i not in keep]
        mat = np.transpose(psi, keep + tr).reshape(1 << len(keep), -1)
        return mat @ mat.conj().T

    def compute_gnvw_index(
        self,
        u_op: np.ndarray,
        l_reg: tuple[int, ...] = (0, 1),
        r_reg: tuple[int, ...] = (2, 3),
    ) -> tuple[float, float]:
        """Exact GNVW index via von Neumann (q=1) and Renyi-2 (q=2) Choi mutual information."""
        rho_lr = self._choi_rdm(u_op, r_reg, l_reg)
        rho_rl = self._choi_rdm(u_op, l_reg, r_reg)
        i1_lr = len(l_reg) + len(r_reg) - _vn_entropy(rho_lr)
        i1_rl = len(r_reg) + len(l_reg) - _vn_entropy(rho_rl)
        i2_lr = len(l_reg) + len(r_reg) - _renyi2_entropy(rho_lr)
        i2_rl = len(r_reg) + len(l_reg) - _renyi2_entropy(rho_rl)
        return float(0.5 * (i1_lr - i1_rl)), float(0.5 * (i2_lr - i2_rl))

    def run_categorical_qca_cognition(self) -> NonInvertibleQCAReport:
        """Verify exact KW non-invertible algebra, chiral GNVW=+1.0 invariance, and Born
        collapse.
        """
        L = self.L
        dim = self.dim
        states = np.arange(dim, dtype=np.int64)
        bits = (states[:, None] >> np.arange(L - 1, -1, -1)) & 1
        bond_parity = (bits + np.roll(bits, -1, axis=1)) & 1

        # 1. Exact Kramers-Wannier non-invertible operator D
        phase_exp = (bits @ bond_parity.T) & 1
        d_op = (1.0 - 2.0 * phase_exp) / (2.0 ** (L / 2.0))

        eta = np.zeros((dim, dim), dtype=np.float64)
        eta[states, (dim - 1) ^ states] = 1.0

        t_idx = (np.roll(bits, -1, axis=1) * (1 << np.arange(L - 1, -1, -1))).sum(axis=1)
        t_shift = np.zeros((dim, dim), dtype=np.float64)
        t_shift[t_idx, states] = 1.0

        h_ising = -np.diag(np.sum(1.0 - 2.0 * bond_parity, axis=1)).astype(np.float64)
        for j in range(L):
            h_ising[states, states ^ (1 << (L - 1 - j))] -= 1.0

        err_fusion = float(np.max(np.abs(d_op.T @ d_op - (np.eye(dim) + eta))))
        err_d2 = float(np.max(np.abs(d_op @ d_op - (np.eye(dim) + eta) @ t_shift)))
        err_comm = float(np.max(np.abs(d_op @ h_ising - h_ising @ d_op)))
        ker_dim = int(np.sum(np.linalg.svd(d_op, compute_uv=False) < 1e-12))
        err_ker = float(np.max(np.abs(d_op @ (0.5 * (np.eye(dim) - eta)))))

        # 2. Exact 1D chiral shift QCA + Haar-random SU(4) Margolus entangling layer
        r_idx = (np.roll(bits, 1, axis=1) * (1 << np.arange(L - 1, -1, -1))).sum(axis=1)
        u_shift = np.zeros((dim, dim), dtype=np.complex128)
        u_shift[r_idx, states] = 1.0

        rng = np.random.default_rng(self.seed)

        def _haar_su4() -> np.ndarray:
            a = rng.normal(size=(4, 4)) + 1.0j * rng.normal(size=(4, 4))
            q_mat, r_mat = np.linalg.qr(a)
            return q_mat * np.exp(-1.0j * np.angle(np.diag(r_mat)))

        def _apply_2q(u_full: np.ndarray, gate: np.ndarray, i: int, j: int) -> np.ndarray:
            psi = u_full.reshape((2,) * L + (dim,))
            axes = [i, j] + [k for k in range(L) if k not in (i, j)] + [L]
            psi_t = (gate @ np.transpose(psi, axes).reshape(4, -1)).reshape(
                (2, 2) + (2,) * (L - 2) + (dim,)
            )
            return np.transpose(psi_t, np.argsort(axes)).reshape(dim, dim)

        u_local = np.eye(dim, dtype=np.complex128)
        for pair in ((1, 2), (3, 4), (5, 0)):
            u_local = _apply_2q(u_local, _haar_su4(), pair[0], pair[1])

        u_chiral = u_local @ u_shift
        ind_shift_1, _ = self.compute_gnvw_index(u_shift)
        ind_local_1, _ = self.compute_gnvw_index(u_local)
        ind_chiral_1, ind_chiral_2 = self.compute_gnvw_index(u_chiral)

        # 3. Categorical symmetry filtering + chiral causal-cone evolution + Born collapse
        psi_0 = np.zeros(dim, dtype=np.complex128)
        psi_0[0] = psi_0[dim - 1] = 1.0 / np.sqrt(2.0)  # eta = +1 GHZ seed
        psi_dual = d_op @ psi_0
        psi_dual = psi_dual / max(float(np.linalg.norm(psi_dual)), 1e-15)
        psi_chiral = u_chiral @ (u_chiral @ psi_dual)

        psi_tensor = psi_chiral.reshape((2,) * L)
        probs = np.sum(np.abs(psi_tensor) ** 2, axis=(0, 1, 4, 5)).ravel()
        probs = probs / max(float(np.sum(probs)), 1e-15)

        return NonInvertibleQCAReport(
            lattice_size=L,
            kw_fusion_error=err_fusion,
            kw_translation_fusion_error=err_d2,
            kw_critical_commutator_error=err_comm,
            kw_kernel_dim=ker_dim,
            kw_odd_sector_annihilation_error=err_ker,
            gnvw_shift_index_vn=ind_shift_1,
            gnvw_local_index_vn=ind_local_1,
            gnvw_chiral_interacting_index_vn=ind_chiral_1,
            gnvw_chiral_interacting_index_renyi2=ind_chiral_2,
            decision_born_probs=probs,
        )
