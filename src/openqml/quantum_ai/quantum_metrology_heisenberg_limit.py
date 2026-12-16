"""HQ-QID v15.0 Pillar 29: Heisenberg-Limit Quantum Metrology & OAT Spin Squeezing.

Implements exact SU(2) symmetric Dicke-subspace quantum metrology (dim = N + 1):
1. Collective spin algebra [J_x, J_y] = i J_z and exact pure / mixed-state SLD
   Quantum Fisher Information F_Q(rho, H).
2. Direct comparison of Standard Quantum Limit CSS (F_Q = N) vs Heisenberg-Limit
   GHZ / NOON state (F_Q = N^2, exact N-fold quadratic precision gain) vs One-Axis
   Twisting (OAT) spin-squeezed state (Wineland xi_R^2 < 0.35, > 5 dB squeezing, F_Q > N).
3. Collective x-parity Heisenberg-limit phase estimation (saturating F_C = N^2)
   with exact projective Born-rule collapse.

Grounded in 2025-2026 frontier research:
- Chu, Koppenhoefer & Clerk, arXiv:2612.16230 (A simple route to Heisenberg-limited sensing)
- Xu et al., arXiv:2608.10490 (Simultaneous Heisenberg-Limited Multiparameter Metrology)
- Hradil & Rehacek, arXiv:2603.08306 (Fundamental and operational limitations of Fisher-information
metrology)
- Hu et al., arXiv:2602.14036 (Enhancing collective spin squeezing via OAT echo control)
- Chen & Jing, arXiv:2505.06081 (Achieving the Heisenberg limit via measurement on an ancillary
qubit)
- Auccaise & de Castro, arXiv:2504.06204 (Spin Squeezing via OAT in a Quadrupolar NMR system)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuantumMetrologyResult:
    """Exact verification metrics for SQL vs Heisenberg-limit QFI & OAT spin squeezing."""

    n_spins: int
    su2_commutator_err: float
    css_qfi: float
    ghz_qfi: float
    heisenberg_gain_ratio: float
    ghz_dephased_sld_qfi: float
    oat_wineland_xi_r2: float
    oat_squeezing_db: float
    oat_anti_squeezed_qfi: float
    parity_classical_fisher_info: float
    born_parity_probs: tuple[float, float]
    post_collapse_norm: float


class QuantumMetrologyHeisenbergEngine:
    """Symmetric Dicke-subspace Heisenberg-limit quantum phase sensor & OAT squeezer."""

    def __init__(self, n_spins: int = 12) -> None:
        if n_spins < 4 or (n_spins % 2) != 0:
            raise ValueError("n_spins must be an even integer >= 4.")
        self.N: int = int(n_spins)
        self.J: float = self.N / 2.0
        self.m_vals: np.ndarray = np.arange(self.J, -self.J - 1, -1, dtype=np.float64)
        self.Jz: np.ndarray = np.diag(self.m_vals).astype(np.complex128)
        m_lower = self.m_vals[1:]
        c_plus = np.sqrt(self.J * (self.J + 1.0) - m_lower * (m_lower + 1.0))
        jp = np.diag(c_plus, k=1).astype(np.complex128)
        jm = jp.conj().T
        self.Jx: np.ndarray = 0.5 * (jp + jm)
        self.Jy: np.ndarray = -0.5j * (jp - jm)

    @staticmethod
    def pure_qfi(psi: np.ndarray, generator: np.ndarray) -> float:
        """Exact pure-state QFI: F_Q(|psi>, H) = 4 Var_psi(H)."""
        h_psi = generator @ psi
        mean_h = float(np.vdot(psi, h_psi).real)
        mean_h2 = float(np.vdot(h_psi, h_psi).real)
        return float(4.0 * (mean_h2 - mean_h**2))

    @staticmethod
    def mixed_sld_qfi(rho: np.ndarray, generator: np.ndarray, tol: float = 1e-12) -> float:
        """Exact mixed-state SLD Quantum Fisher Information."""
        evals, evecs = np.linalg.eigh(0.5 * (rho + rho.conj().T))
        evals = np.clip(evals.real, 0.0, None)
        h_eig = evecs.conj().T @ generator @ evecs
        p_sum = evals[:, None] + evals[None, :]
        p_diff = evals[:, None] - evals[None, :]
        mask = p_sum > tol
        weights = np.zeros_like(p_sum)
        weights[mask] = (p_diff[mask] ** 2) / p_sum[mask]
        return float(2.0 * np.sum(weights * (np.abs(h_eig) ** 2)))

    def _wineland_squeezing(self, psi: np.ndarray) -> tuple[float, float]:
        mean_jx = float(np.vdot(psi, self.Jx @ psi).real)
        mean_jy = float(np.vdot(psi, self.Jy @ psi).real)
        mean_jz = float(np.vdot(psi, self.Jz @ psi).real)
        eye = np.eye(self.N + 1, dtype=np.complex128)
        jy_c = self.Jy - mean_jy * eye
        jz_c = self.Jz - mean_jz * eye
        c_yy = float(np.vdot(psi, jy_c @ jy_c @ psi).real)
        c_zz = float(np.vdot(psi, jz_c @ jz_c @ psi).real)
        c_yz = float(0.5 * np.vdot(psi, (jy_c @ jz_c + jz_c @ jy_c) @ psi).real)
        cov = np.array([[c_yy, c_yz], [c_yz, c_zz]], dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(cov)
        xi_r2 = float(self.N * eigvals[0] / (mean_jx**2))
        j_anti = eigvecs[0, 1] * self.Jy + eigvecs[1, 1] * self.Jz
        qfi_opt = self.pure_qfi(psi, j_anti)
        return xi_r2, qfi_opt

    def run_heisenberg_sensing(
        self, phi_true: float = 0.07, dephasing_gamma: float = 0.2
    ) -> QuantumMetrologyResult:
        """Compare CSS SQL, GHZ Heisenberg Limit, OAT spin squeezing, & parity Born readout."""
        comm_err = float(np.linalg.norm((self.Jx @ self.Jy - self.Jy @ self.Jx) - 1j * self.Jz))

        evals_x, evecs_x = np.linalg.eigh(self.Jx)
        psi_css = evecs_x[:, -1]
        f_css = self.pure_qfi(psi_css, self.Jz)

        psi_ghz = np.zeros(self.N + 1, dtype=np.complex128)
        psi_ghz[0] = psi_ghz[-1] = 1.0 / np.sqrt(2.0)
        f_ghz = self.pure_qfi(psi_ghz, self.Jz)

        rho_deph = np.outer(psi_ghz, psi_ghz.conj())
        rho_deph[0, -1] *= 1.0 - dephasing_gamma
        rho_deph[-1, 0] *= 1.0 - dephasing_gamma
        f_ghz_deph = self.mixed_sld_qfi(rho_deph, self.Jz)

        # Optimize OAT twisting angle mu = 2 * chi * t
        mu_grid = np.linspace(0.05, 0.85, 80)
        best_xi, best_qfi = 1e9, 0.0
        for mu in mu_grid:
            psi_oat = np.exp(-0.5j * mu * (self.m_vals**2)) * psi_css
            xi_r2, qfi_opt = self._wineland_squeezing(psi_oat)
            if xi_r2 < best_xi:
                best_xi, best_qfi = xi_r2, qfi_opt
        squeezing_db = float(-10.0 * np.log10(best_xi))

        # Collective x-parity Heisenberg phase estimation + Born collapse
        parity_eigs = np.where((np.round(self.J - evals_x).astype(int) % 2) == 0, 1.0, -1.0)
        pi_x = (evecs_x * parity_eigs) @ evecs_x.conj().T
        psi_phi = np.exp(-1j * phi_true * self.m_vals) * psi_ghz
        exp_pi = float(np.vdot(psi_phi, pi_x @ psi_phi).real)
        f_c_parity = float(((-self.N * np.sin(self.N * phi_true)) ** 2) / (1.0 - exp_pi**2))

        p_even_op = 0.5 * (np.eye(self.N + 1, dtype=np.complex128) + pi_x)
        p_even = float(np.vdot(psi_phi, p_even_op @ psi_phi).real)
        p_odd = float(1.0 - p_even)
        psi_post = (p_even_op @ psi_phi) / np.sqrt(max(p_even, 1e-15))

        return QuantumMetrologyResult(
            n_spins=self.N,
            su2_commutator_err=comm_err,
            css_qfi=f_css,
            ghz_qfi=f_ghz,
            heisenberg_gain_ratio=f_ghz / f_css,
            ghz_dephased_sld_qfi=f_ghz_deph,
            oat_wineland_xi_r2=best_xi,
            oat_squeezing_db=squeezing_db,
            oat_anti_squeezed_qfi=best_qfi,
            parity_classical_fisher_info=f_c_parity,
            born_parity_probs=(p_even, p_odd),
            post_collapse_norm=float(np.linalg.norm(psi_post)),
        )


__all__ = ["QuantumMetrologyResult", "QuantumMetrologyHeisenbergEngine"]
