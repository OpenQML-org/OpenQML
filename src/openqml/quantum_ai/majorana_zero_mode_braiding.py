"""HQ-QID v15.0 Pillar 28: Kitaev 1D p-Wave Majorana Zero Modes & Non-Abelian Ising Braiding.

Implements exact topological superconductor BdG physics and Majorana fermion-parity qubits:
1. Exact 2N x 2N Bogoliubov-de Gennes (BdG) Hamiltonian of a finite 1D Kitaev chain
   comparing topological phase (|mu| < 2t: exponentially localized zero-energy edge modes
   E_0 < 1e-4, edge weight > 0.99) against trivial gapped phase (|mu| > 2t: E_0 > 0.9).
2. Exact 4-Majorana Clifford algebra {gamma_a, gamma_b} = 2 delta_{ab} I_4 and Ivanov
   non-Abelian Ising braid unitaries B_{ij} = exp(pi/4 gamma_i gamma_j) = (I + gamma_i
   gamma_j)/sqrt(2),
   verifying Yang-Baxter braiding, non-Abelian commutation, quarter-turn Ising statistics
   B_{12}^2 = gamma_1 gamma_2, and exact fermion-parity-preserving Born collapse.

Grounded in 2025-2026 frontier research:
- van Loo et al., arXiv:2507.01606 (Single-shot parity readout of a minimal Kitaev chain, Nature
2026)
- Aasen et al., arXiv:2502.12252 (Roadmap to fault tolerant quantum computation using topological
qubit arrays)
- Quade & Potthoff, arXiv:2503.17720 (Exchangeless braiding of Majorana zero modes in weakly
coupled Kitaev chains)
- Hodge et al., arXiv:2503.09800 (Fusion Dynamics of Majorana Zero Modes, PRB 2026)
- Ali & Belyanin, arXiv:2605.04384 (Kitaev chain in synthetic dimension with cavity-controlled
Majorana modes)
- Stanescu & Tewari, arXiv:2610.07169 (Proposing one-sided tetrons as topological qubits)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MajoranaBraidingResult:
    """Exact verification metrics for Kitaev BdG edge modes & Ivanov Ising braiding."""

    chain_sites: int
    topo_zero_energy: float
    topo_bulk_gap: float
    topo_edge_weight_2site: float
    trivial_min_energy: float
    trivial_edge_weight_2site: float
    yang_baxter_err: float
    non_abelian_commutator_norm: float
    ising_quarter_turn_err: float
    parity_commutator_err: float
    born_parity_probs: tuple[float, float]
    post_collapse_even_sector_err: float


class MajoranaZeroModeBraidingEngine:
    """Kitaev 1D topological superconductor & 4-Majorana Ising braiding engine."""

    def __init__(
        self, n_sites: int = 12, hopping_t: float = 1.0, pairing_delta: float = 1.0
    ) -> None:
        if isinstance(n_sites, bool) or int(n_sites) < 2:
            raise ValueError(f"n_sites must be an integer >= 2, got {n_sites!r}.")
        self.N: int = int(n_sites)
        self.t: float = float(hopping_t)
        self.delta: float = float(pairing_delta)

        i2 = np.eye(2, dtype=np.complex128)
        sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)

        self.g1 = np.kron(sx, i2)
        self.g2 = np.kron(sy, i2)
        self.g3 = np.kron(sz, sx)
        self.g4 = np.kron(sz, sy)

        self.P12 = -1j * (self.g1 @ self.g2)
        self.P34 = -1j * (self.g3 @ self.g4)
        self.P_tot = self.P12 @ self.P34

        self.B12 = self.ivanov_braid(self.g1, self.g2)
        self.B23 = self.ivanov_braid(self.g2, self.g3)

    @staticmethod
    def ivanov_braid(ga: np.ndarray, gb: np.ndarray) -> np.ndarray:
        """Exact closed-form Ivanov braid unitary B_{ij} = exp(pi/4 gamma_i gamma_j)."""
        return (np.eye(4, dtype=np.complex128) + ga @ gb) / np.sqrt(2.0)

    def kitaev_bdg_hamiltonian(self, mu: float) -> np.ndarray:
        """Construct exact 2N x 2N BdG matrix for finite 1D spinless p-wave Kitaev chain."""
        h = np.diag(np.full(self.N, -mu, dtype=np.float64))
        off_t = np.full(self.N - 1, -self.t, dtype=np.float64)
        h += np.diag(off_t, k=1) + np.diag(off_t, k=-1)
        d_mat = np.diag(np.full(self.N - 1, self.delta, dtype=np.float64), k=1) - np.diag(
            np.full(self.N - 1, self.delta, dtype=np.float64), k=-1
        )
        return np.block([[h, d_mat], [d_mat.T, -h]])

    def analyze_phase(self, mu: float) -> tuple[float, float, float]:
        """Compute lowest positive quasiparticle energy E_0, bulk gap E_1, & 2-site end weight."""
        h_bdg = self.kitaev_bdg_hamiltonian(mu)
        evals, evecs = np.linalg.eigh(h_bdg)
        e0 = float(evals[self.N])
        e1 = float(evals[self.N + 1])
        psi0 = evecs[:, self.N]
        rho = np.abs(psi0[: self.N]) ** 2 + np.abs(psi0[self.N :]) ** 2
        end_idx = sorted({0, 1, self.N - 2, self.N - 1})
        w_end2 = float(rho[end_idx].sum())
        return e0, e1, w_end2

    def run_majorana_braiding_audit(
        self, mu_topo: float = 0.2, mu_trivial: float = 3.0
    ) -> MajoranaBraidingResult:
        """Verify topological vs trivial Kitaev phases, Ivanov Ising braiding, & parity Born
        collapse.
        """
        e0_topo, e1_topo, w2_topo = self.analyze_phase(mu_topo)
        e0_triv, _, w2_triv = self.analyze_phase(mu_trivial)

        yb_err = float(
            np.linalg.norm(self.B12 @ self.B23 @ self.B12 - self.B23 @ self.B12 @ self.B23)
        )
        comm_norm = float(np.linalg.norm(self.B12 @ self.B23 - self.B23 @ self.B12))
        ising_err = float(np.linalg.norm(self.B12 @ self.B12 - self.g1 @ self.g2))
        parity_comm_err = max(
            float(np.linalg.norm(self.B12 @ self.P_tot - self.P_tot @ self.B12)),
            float(np.linalg.norm(self.B23 @ self.P_tot - self.P_tot @ self.B23)),
        )

        # Even-parity logical |0_L> = |00> braided by B12 B23 -> parity-preserving Born collapse
        psi0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
        psi_braided = self.B12 @ self.B23 @ psi0
        pi_plus = 0.5 * (np.eye(4, dtype=np.complex128) + self.P12)
        pi_minus = 0.5 * (np.eye(4, dtype=np.complex128) - self.P12)

        p_plus = float(np.real(np.vdot(psi_braided, pi_plus @ psi_braided)))
        p_minus = float(np.real(np.vdot(psi_braided, pi_minus @ psi_braided)))
        psi_post_plus = (pi_plus @ psi_braided) / np.sqrt(max(p_plus, 1e-15))
        psi_post_minus = (pi_minus @ psi_braided) / np.sqrt(max(p_minus, 1e-15))
        even_err = max(
            float(np.linalg.norm(self.P_tot @ psi_post_plus - psi_post_plus)),
            float(np.linalg.norm(self.P_tot @ psi_post_minus - psi_post_minus)),
        )

        return MajoranaBraidingResult(
            chain_sites=self.N,
            topo_zero_energy=e0_topo,
            topo_bulk_gap=e1_topo,
            topo_edge_weight_2site=w2_topo,
            trivial_min_energy=e0_triv,
            trivial_edge_weight_2site=w2_triv,
            yang_baxter_err=yb_err,
            non_abelian_commutator_norm=comm_norm,
            ising_quarter_turn_err=ising_err,
            parity_commutator_err=parity_comm_err,
            born_parity_probs=(p_plus, p_minus),
            post_collapse_even_sector_err=even_err,
        )


__all__ = ["MajoranaBraidingResult", "MajoranaZeroModeBraidingEngine"]
