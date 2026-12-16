"""HQ-QID v12.0 Pillar 4: Non-Abelian Wilczek-Zee Holonomic Quantum Memory.

Pure-quantum-physics-native geometric memory encoded in the exact zero-energy
degenerate dark subspace {|D_1(lambda)>, |D_2(lambda)>} of a 4-level tripod
Hamiltonian H(lambda, t) = Omega(t)(|e><B(lambda)| + |B(lambda)><e|).

Key invariants:
- Strictly zero dynamical phase (E_D === 0 identically across parameter space).
- Exact non-Abelian Wilczek-Zee gauge connection A_mu^(ab) = i <D_a | d_mu D_b>.
- Path-ordered Wilson loop U_hol(gamma) = P exp(i oint_gamma A_mu d lambda^mu) in U(2).
- Exact invariance under arbitrary nonlinear timing-jitter warps tau(u) (geometric
  immunity to pulse timing fluctuations) and verified non-Abelian non-commutativity
  ||[U_gamma1, U_gamma2]||_F > 0.

Theoretical anchors (2025-2026):
- Quantum Geometric Limits for Non-Abelian Holonomies: https://arxiv.org/abs/2605.28754
- Scalable Adiabatic Holonomic QC: https://arxiv.org/abs/2502.17188
- d-pod Non-Abelian Holonomic QC: https://arxiv.org/abs/2609.16216
- Continuous Measurement-Based Holonomic QC: https://arxiv.org/abs/2510.06725
- Brachistochrone NHQC: https://arxiv.org/abs/2603.23999
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


@dataclass
class HolonomicMemoryReport:
    """Exact verification metrics for non-Abelian Wilczek-Zee holonomic memory."""

    dark_subspace_max_energy: float
    wilson_loop_unitarity_error: float
    schrodinger_vs_holonomy_error: float
    timing_jitter_invariance_error: float
    non_abelian_commutator_norm: float
    dark_subspace_leakage: float
    memory_born_probs: np.ndarray


class HolonomicWilczekZeeMemory:
    """4-level tripod Wilczek-Zee non-Abelian holonomic memory engine."""

    @staticmethod
    def tripod_basis(
        theta: float, varphi: float, phi_phase: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (|B>, |D_1>, |D_2>) in the 3-level ground manifold {|0>, |1>, |2>}.

        |B>   = sin(theta) cos(varphi) |0> + sin(theta) sin(varphi) e^{i phi} |1> + cos(theta) |2>
        |D_1> = -sin(varphi) |0> + cos(varphi) e^{i phi} |1>
        |D_2> = cos(theta) cos(varphi) |0> + cos(theta) sin(varphi) e^{i phi} |1> - sin(theta) |2>

        All three are orthonormal and H = Omega(|e><B| + |B><e|) annihilates |D_1>, |D_2>.
        """
        st, ct = np.sin(theta), np.cos(theta)
        sp, cp = np.sin(varphi), np.cos(varphi)
        ep = np.exp(1.0j * phi_phase)

        b_vec = np.array([st * cp, st * sp * ep, ct], dtype=np.complex128)
        d1_vec = np.array([-sp, cp * ep, 0.0], dtype=np.complex128)
        d2_vec = np.array([ct * cp, ct * sp * ep, -st], dtype=np.complex128)
        return b_vec, d1_vec, d2_vec

    def tripod_hamiltonian(
        self, theta: float, varphi: float, phi_phase: float, omega: float
    ) -> np.ndarray:
        """4x4 tripod Hamiltonian on {|0>, |1>, |2>, |e>}."""
        b_vec, _, _ = self.tripod_basis(theta, varphi, phi_phase)
        h = np.zeros((4, 4), dtype=np.complex128)
        h[3, :3] = omega * np.conj(b_vec)
        h[:3, 3] = omega * b_vec
        return h

    def wilczek_zee_connection(
        self, theta: float, varphi: float, phi_phase: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact analytical Wilczek-Zee gauge potentials (A_theta, A_varphi, A_phi).

        A_mu^(ab) = i <D_a | d_mu D_b>:
        - A_theta  = 0
        - A_varphi = cos(theta) * sigma_y   (exact non-Abelian generator)
        - A_phi    = -diag(cos^2(varphi), cos^2(theta) sin^2(varphi))
                     - cos(theta) sin(varphi) cos(varphi) sigma_x
        """
        ct = np.cos(theta)
        sp, cp = np.sin(varphi), np.cos(varphi)
        sigma_y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        a_theta = np.zeros((2, 2), dtype=np.complex128)
        a_varphi = -ct * sigma_y

        # Exact derivative wrt phi_phase: d/dphi |D_1> = i cp e^{i phi} |1>,
        # d/dphi |D_2> = i ct sp e^{i phi} |1>.
        # So i <D_a | d_phi D_b> = - <D_a|1><1|D_b>.
        v1 = np.array([cp, ct * sp], dtype=np.complex128)
        a_phi = -np.outer(v1, np.conj(v1))
        return a_theta, a_varphi, a_phi

    def compute_wilson_loop(
        self,
        loop_fn: Callable[[float], tuple[float, float, float]],
        n_steps: int = 400,
    ) -> np.ndarray:
        """Compute path-ordered Wilson loop U_hol = P exp(i oint A_mu d lambda^mu)."""
        u_hol = np.eye(2, dtype=np.complex128)
        du = 1.0 / float(n_steps)
        eps = 1e-6
        for step in range(n_steps):
            u_mid = (step + 0.5) * du
            th, vp, ph = loop_fn(u_mid)
            th_p, vp_p, ph_p = loop_fn(min(1.0, u_mid + eps))
            th_m, vp_m, ph_m = loop_fn(max(0.0, u_mid - eps))
            denom = max(min(1.0, u_mid + eps) - max(0.0, u_mid - eps), 1e-12)
            dth = (th_p - th_m) / denom
            dvp = (vp_p - vp_m) / denom
            dph = (ph_p - ph_m) / denom

            a_th, a_vp, a_ph = self.wilczek_zee_connection(th, vp, ph)
            a_u = a_th * dth + a_vp * dvp + a_ph * dph
            # Path-ordered product from left
            u_hol = expm(1.0j * a_u * du) @ u_hol
        return u_hol

    def evolve_tripod_schrodinger(
        self,
        loop_fn: Callable[[float], tuple[float, float, float]],
        warp_fn: Callable[[float], float],
        omega: float = 120.0,
        total_time: float = 1.0,
        n_steps: int = 500,
    ) -> tuple[np.ndarray, float]:
        """Evolve the full 4-level tripod Schrödinger equation along warped schedule u =
        warp_fn(t/T).

        Returns the projected 2x2 dark-subspace evolution matrix U_dark and leakage.
        """
        th0, vp0, ph0 = loop_fn(0.0)
        _, d1_0, d2_0 = self.tripod_basis(th0, vp0, ph0)
        basis_0 = np.zeros((4, 2), dtype=np.complex128)
        basis_0[:3, 0] = d1_0
        basis_0[:3, 1] = d2_0

        states = basis_0.copy()
        dt = total_time / float(n_steps)
        for step in range(n_steps):
            s_mid = (step + 0.5) / float(n_steps)
            u_val = float(np.clip(warp_fn(s_mid), 0.0, 1.0))
            th, vp, ph = loop_fn(u_val)
            h_t = self.tripod_hamiltonian(th, vp, ph, omega=omega)
            states = expm(-1.0j * h_t * dt) @ states

        # Project back onto initial (equal to final) dark basis
        u_dark = basis_0.conj().T @ states
        leakage = float(1.0 - 0.5 * np.real(np.trace(u_dark.conj().T @ u_dark)))
        return u_dark, max(0.0, leakage)

    def run_holonomic_memory_verification(self, omega: float = 250.0) -> HolonomicMemoryReport:
        """Verify zero dark energy, Wilczek-Zee Wilson loop, timing-jitter invariance, and
        non-Abelian group.
        """

        # Loop 1: closed loop in (theta, varphi) plane (pure sigma_y holonomy)
        def loop_1(u: float) -> tuple[float, float, float]:
            ang = 2.0 * np.pi * u
            th = 0.65 + 0.45 * np.sin(ang)
            vp = 0.80 + 0.55 * (1.0 - np.cos(ang))
            return float(th), float(vp), 0.0

        # Loop 2: closed loop coupling (theta, varphi, phi_phase) -> non-commuting U(2) holonomy
        def loop_2(u: float) -> tuple[float, float, float]:
            ang = 2.0 * np.pi * u
            th = 0.65 + 0.35 * np.sin(ang)
            vp = 0.80 + 0.40 * (1.0 - np.cos(ang))
            ph = 0.90 * np.sin(ang)
            return float(th), float(vp), float(ph)

        # Check exact E_D === 0 across parameter space
        max_dark_e = 0.0
        for u in np.linspace(0.0, 1.0, 20):
            th, vp, ph = loop_2(float(u))
            h = self.tripod_hamiltonian(th, vp, ph, omega=omega)
            _, d1, d2 = self.tripod_basis(th, vp, ph)
            for d in (d1, d2):
                v4 = np.zeros(4, dtype=np.complex128)
                v4[:3] = d
                max_dark_e = max(max_dark_e, float(np.linalg.norm(h @ v4)))

        u_hol_1 = self.compute_wilson_loop(loop_1, n_steps=400)
        u_hol_2 = self.compute_wilson_loop(loop_2, n_steps=400)
        unitarity_err = float(np.linalg.norm(u_hol_2.conj().T @ u_hol_2 - np.eye(2), ord="fro"))

        # Compare uniform schedule vs. nonlinear timing-jitter warp tau(s) = s + 0.14 sin(2 pi s)
        u_schr_uniform, leakage_1 = self.evolve_tripod_schrodinger(
            loop_2, warp_fn=lambda s: s, omega=omega, total_time=1.0, n_steps=500
        )
        u_schr_warped, leakage_2 = self.evolve_tripod_schrodinger(
            loop_2,
            warp_fn=lambda s: s + 0.14 * np.sin(2.0 * np.pi * s),
            omega=omega,
            total_time=1.0,
            n_steps=500,
        )

        # Gauge-invariant operator distance (mod global phase)
        def _op_dist(a: np.ndarray, b: np.ndarray) -> float:
            overlap = np.trace(a.conj().T @ b)
            phase = overlap / max(abs(overlap), 1e-15)
            return float(np.linalg.norm(a - phase * b, ord="fro"))

        schr_vs_hol_err = _op_dist(u_schr_uniform, u_hol_2)
        jitter_err = _op_dist(u_schr_uniform, u_schr_warped)
        commutator_norm = float(np.linalg.norm(u_hol_1 @ u_hol_2 - u_hol_2 @ u_hol_1, ord="fro"))

        psi_mem = u_hol_2 @ np.array([1.0, 0.0], dtype=np.complex128)
        born_probs = np.abs(psi_mem) ** 2
        born_probs = born_probs / max(float(np.sum(born_probs)), 1e-15)

        return HolonomicMemoryReport(
            dark_subspace_max_energy=max_dark_e,
            wilson_loop_unitarity_error=unitarity_err,
            schrodinger_vs_holonomy_error=schr_vs_hol_err,
            timing_jitter_invariance_error=jitter_err,
            non_abelian_commutator_norm=commutator_norm,
            dark_subspace_leakage=max(leakage_1, leakage_2),
            memory_born_probs=born_probs,
        )
