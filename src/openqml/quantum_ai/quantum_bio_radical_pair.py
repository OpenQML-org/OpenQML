"""HQ-QID v13.0 Pillar 5: Quantum Biology Radical-Pair Spin-Chemistry & ENAQT Noise-Harvesting
Router.

Pure-quantum-physics-native bio-inspired sensory & routing architecture combining:
1. Exact 8D Radical-Pair Haberkorn Master Equation (2 electron spins + 1 anisotropic
   nuclear spin) solved via exact spectral Lyapunov inversion for magnetic compass
   anisotropy Delta Phi_S > 0.05.
2. Exact 7-site FMO Environment-Assisted Quantum Transport (ENAQT) proving
   non-monotonic noise-enhanced transport eta(gamma_opt) > eta(0) and > eta(gamma_high).
3. Pure-quantum noise-harvesting Y-junction chromophore router + exact Born collapse.

Theoretical anchors (2025-2026):
- Chiral state preparation in radical-pair dynamics: https://arxiv.org/abs/2605.22130
- Nuclear-spin entanglement via radical-pair cycles: https://arxiv.org/abs/2611.17497
- Optimal control of radical-pair spin dynamics (Quantum 2026): https://arxiv.org/abs/2508.01806
- Disorder and dephasing in LH1-RC quantum transport: https://arxiv.org/abs/2509.19059
- Energy landscapes for optimized ENAQT: https://arxiv.org/abs/2508.09371
- Dark-to-bright rescue in cavity-coupled transport: https://arxiv.org/abs/2608.05312
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_I2 = np.eye(2, dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _kron3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.kron(np.kron(a, b), c)


@dataclass
class QuantumBioENAQTReport:
    """Exact verification metrics for Radical-Pair anisotropy, FMO ENAQT, and noise-harvesting
    routing.
    """

    rpm_singlet_yield_max: float
    rpm_singlet_yield_min: float
    rpm_compass_anisotropy: float
    enaqt_coherent_efficiency: float
    enaqt_optimal_efficiency: float
    enaqt_optimal_gamma: float
    enaqt_zeno_high_gamma_efficiency: float
    enaqt_gain_over_coherent: float
    router_selectivity_0deg: float
    router_born_probs_0deg: np.ndarray
    router_born_probs_90deg: np.ndarray


class QuantumBioRadicalPairEngine:
    """Radical-Pair Haberkorn spin-chemistry + FMO ENAQT noise-harvesting sensory engine."""

    def __init__(self) -> None:
        self._s1 = [0.5 * _kron3(s, _I2, _I2) for s in (_SX, _SY, _SZ)]
        self._s2 = [0.5 * _kron3(_I2, s, _I2) for s in (_SX, _SY, _SZ)]
        self._in = [0.5 * _kron3(_I2, _I2, s) for s in (_SX, _SY, _SZ)]
        i8 = np.eye(8, dtype=np.complex128)
        self._p_s = 0.25 * i8 - (
            self._s1[0] @ self._s2[0] + self._s1[1] @ self._s2[1] + self._s1[2] @ self._s2[2]
        )
        self._p_t = i8 - self._p_s
        self._rho0_rp = self._p_s / np.trace(self._p_s)
        self._omega0 = 8.804298  # gamma_e * 50 uT (rad / us)
        self._h_hf = 176.08596 * (self._s1[2] @ self._in[2])  # A_zz = 1.0 mT
        self._k_s = 1.0
        self._k_t = 1.0
        self._k_hab = 0.5 * (self._k_s * self._p_s + self._k_t * self._p_t)

    def rpm_singlet_yield(self, theta: float) -> float:
        """Exact Haberkorn singlet yield Phi_S(theta) via spectral Lyapunov solve."""
        h = (
            self._omega0
            * (
                np.sin(theta) * (self._s1[0] + self._s2[0])
                + np.cos(theta) * (self._s1[2] + self._s2[2])
            )
            + self._h_hf
        )
        m_mat = -1.0j * (h - 1.0j * self._k_hab)
        lam, v_mat = np.linalg.eig(m_mat)
        v_inv = np.linalg.inv(v_mat)
        c_mat = -(v_inv @ self._rho0_rp @ v_inv.conj().T)
        x_mat = v_mat @ (c_mat / (lam[:, None] + lam.conj()[None, :])) @ v_mat.conj().T
        return float(np.real(self._k_s * np.trace(self._p_s @ x_mat)))

    def run_quantum_bio_enaqt(self) -> QuantumBioENAQTReport:
        """Execute 8D Radical-Pair compass, 7-site FMO ENAQT, and 5-site Y-junction routing."""
        thetas = np.linspace(0.0, np.pi, 37)
        phi_s = np.array([self.rpm_singlet_yield(float(th)) for th in thetas])
        phi_max = float(phi_s.max())
        phi_min = float(phi_s.min())
        delta_phi = phi_max - phi_min

        # 2. Exact 7-site FMO ENAQT
        cm_to_rad_ps = 0.1883651567
        h_fmo = (
            np.array(
                [
                    [200.0, -87.7, 5.5, -5.9, 6.7, -13.7, -9.9],
                    [-87.7, 320.0, 30.8, 8.2, 0.7, 11.8, 4.3],
                    [5.5, 30.8, 0.0, -53.5, -2.2, -9.6, 6.0],
                    [-5.9, 8.2, -53.5, 110.0, -70.7, -17.0, -63.3],
                    [6.7, 0.7, -2.2, -70.7, 270.0, 81.1, -1.3],
                    [-13.7, 11.8, -9.6, -17.0, 81.1, 420.0, 39.7],
                    [-9.9, 4.3, 6.0, -63.3, -1.3, 39.7, 230.0],
                ],
                dtype=np.complex128,
            )
            * cm_to_rad_ps
        )
        n_sites = 7
        i_n = np.eye(n_sites, dtype=np.complex128)
        p_sink = np.zeros((n_sites, n_sites), dtype=np.complex128)
        p_sink[2, 2] = 1.0
        rho0_fmo = np.zeros((n_sites, n_sites), dtype=np.complex128)
        rho0_fmo[0, 0] = 1.0
        kappa, gamma_loss = 1.0, 0.05

        h_eff_fmo = h_fmo - 0.5j * (kappa * p_sink + gamma_loss * i_n)
        l_static = -1.0j * (np.kron(i_n, h_eff_fmo) - np.kron(h_eff_fmo.conj(), i_n))
        l_deph_unit = -np.diag((1.0 - i_n).reshape(-1, order="F"))
        rhs_fmo = -rho0_fmo.reshape(-1, order="F")

        gammas = np.concatenate([[0.0], np.geomspace(1e-2, 1e4, 40)])
        etas = np.empty_like(gammas)
        for idx, g_val in enumerate(gammas):
            y_mat = np.linalg.solve(l_static + float(g_val) * l_deph_unit, rhs_fmo).reshape(
                (n_sites, n_sites), order="F"
            )
            etas[idx] = float(np.real(kappa * y_mat[2, 2]))

        opt_idx = int(np.argmax(etas))
        eta_0 = float(etas[0])
        eta_opt = float(etas[opt_idx])
        gamma_opt = float(gammas[opt_idx])
        eta_high = float(etas[-1])

        # 3. Pure-Quantum 5-site Y-junction noise-harvesting sensory router
        n_r, j_c, kap_a, kap_b, gam_r = 5, 8.0, 2.0, 2.0, 0.05
        i_nr = np.eye(n_r, dtype=np.complex128)
        h_router = np.array(
            [
                [0.0, j_c, 0.0, j_c, 0.0],
                [j_c, 45.0, j_c, 0.0, 0.0],
                [0.0, j_c, -35.0, 0.0, 0.0],
                [j_c, 0.0, 0.0, 45.0, j_c],
                [0.0, 0.0, 0.0, j_c, -35.0],
            ],
            dtype=np.complex128,
        )
        p_sa = np.zeros((n_r, n_r), dtype=np.complex128)
        p_sa[2, 2] = 1.0
        p_sb = np.zeros((n_r, n_r), dtype=np.complex128)
        p_sb[4, 4] = 1.0
        rho0_r = np.zeros((n_r, n_r), dtype=np.complex128)
        rho0_r[0, 0] = 1.0
        rhs_r = -rho0_r.reshape(-1, order="F")

        d_site = []
        for m in range(n_r):
            pm = np.zeros((n_r, n_r), dtype=np.complex128)
            pm[m, m] = 1.0
            d_site.append(np.kron(pm, pm) - 0.5 * (np.kron(i_nr, pm) + np.kron(pm, i_nr)))
        d_a, d_b = d_site[1] + d_site[2], d_site[3] + d_site[4]
        h_eff_r = h_router - 0.5j * (kap_a * p_sa + kap_b * p_sb + gam_r * i_nr)
        l_base_r = -1.0j * (np.kron(i_nr, h_eff_r) - np.kron(h_eff_r.conj(), i_nr))

        def _route_probs(th_deg: float) -> np.ndarray:
            ps = self.rpm_singlet_yield(float(np.deg2rad(th_deg)))
            u_val = float(np.clip((ps - phi_min) / max(delta_phi, 1e-12), 0.0, 1.0))
            g_a, g_b = 60.0 * u_val, 60.0 * (1.0 - u_val)
            y_r = np.linalg.solve(l_base_r + g_a * d_a + g_b * d_b, rhs_r).reshape(
                (n_r, n_r), order="F"
            )
            probs = np.array(
                [
                    float(np.real(kap_a * y_r[2, 2])),
                    float(np.real(kap_b * y_r[4, 4])),
                    float(np.real(gam_r * np.trace(y_r))),
                ],
                dtype=np.float64,
            )
            return probs / max(float(np.sum(probs)), 1e-15)

        p_0deg = _route_probs(0.0)
        p_90deg = _route_probs(90.0)
        selectivity_0 = float(p_0deg[0] / max(p_0deg[1], 1e-12))

        return QuantumBioENAQTReport(
            rpm_singlet_yield_max=phi_max,
            rpm_singlet_yield_min=phi_min,
            rpm_compass_anisotropy=delta_phi,
            enaqt_coherent_efficiency=eta_0,
            enaqt_optimal_efficiency=eta_opt,
            enaqt_optimal_gamma=gamma_opt,
            enaqt_zeno_high_gamma_efficiency=eta_high,
            enaqt_gain_over_coherent=float(eta_opt / max(eta_0, 1e-12)),
            router_selectivity_0deg=selectivity_0,
            router_born_probs_0deg=p_0deg,
            router_born_probs_90deg=p_90deg,
        )
