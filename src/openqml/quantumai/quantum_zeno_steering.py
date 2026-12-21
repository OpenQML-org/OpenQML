"""Quantum Zeno & Anti-Zeno Measurement-Backaction Steering.

Pure-quantum-physics-native cognitive steering powered by repeated projective
measurements:
1. Quantum Zeno Effect (QZE) freezing: P_surv(t; N) = 1 - (Delta H)^2 t^2 / N + O(N^-2).
2. Quantum Zeno Subspace (QZS): emergent protected Hamiltonian H_Z = P H P.
3. Gate-Free Geodesic Projector Steering: steers |psi_0> -> |psi_target> with ZERO
   unitary gates using only a sequence of N rank-1 projectors P(theta_k), achieving
   exact survival probability cos^{2N}(Theta / N) -> 1.
4. Anti-Zeno Effect (AZE) Escape Acceleration: detuned Lorentzian star-bath model
   demonstrating measurement-accelerated escape ratio eta_AZE = R(tau_AZE)/R_FGR > 1.5.

Theoretical anchors (2025-2026):
- Unified QZE/AZE framework: https://arxiv.org/abs/2506.12679
- Shortcuts via Adaptive Zeno: https://arxiv.org/abs/2602.17786
- Mid-flight Zeno steering: https://arxiv.org/abs/2603.02552
- Passive Steering QML: https://arxiv.org/abs/2605.10954
- Many-body Anti-Zeno Effect: https://arxiv.org/abs/2508.13574
- Coherence-Controlled Zeno: https://arxiv.org/abs/2603.27619
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


@dataclass
class ZenoSteeringReport:
    """Exact verification metrics for QZE, QZS, gate-free steering, and AZE escape."""

    qze_unmeasured_survival: float
    qze_measured_survival: float
    qze_asymptotic_formula_error: float
    qzs_subspace_evolution_error: float
    geodesic_steering_n_steps: int
    geodesic_steering_survival: float
    geodesic_steering_target_fidelity: float
    aze_fgr_rate: float
    aze_accelerated_rate: float
    aze_acceleration_ratio: float
    final_born_probs: np.ndarray


@dataclass(frozen=True)
class ZenoStudy:
    """Measurement times, steering angles, and system-bath parameters."""

    omega: float
    duration: float
    measurements: int
    subspace_time: float
    subspace_measurements: int
    target_theta: float
    target_phi: float
    steps: int
    n_bath: int
    detuning: float
    gamma: float
    coupling_g: float
    intervals: tuple[float, ...]

    def __post_init__(self):
        from ..ir.core import integer

        for v in (self.measurements, self.subspace_measurements, self.steps, self.n_bath):
            integer(v, "study count", 1)
        if not len(self.intervals) or not all(np.isfinite(t) and t > 0 for t in self.intervals):
            raise ValueError("Supply positive measurement intervals.")


class QuantumZenoSteeringEngine:
    """Pure measurement-backaction cognitive control engine (QZE + QZS + Geodesic + AZE)."""

    def verify_qze_freezing(
        self, omega: float, total_time: float, n_meas: int
    ) -> tuple[float, float, float]:
        """Verify QZE survival freezing on H = omega * sigma_x starting in |0>."""
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        h = omega * sx
        psi0 = np.array([1.0, 0.0], dtype=np.complex128)

        # Unmeasured survival
        psi_free = expm(-1.0j * h * total_time) @ psi0
        p_free = float(np.abs(np.vdot(psi0, psi_free)) ** 2)

        # Repeated projective measurement onto |0><0| at dt = T / N
        dt = total_time / float(n_meas)
        u_dt = expm(-1.0j * h * dt)
        p_step = float(np.abs(u_dt[0, 0]) ** 2)
        p_zeno = float(p_step**n_meas)

        # Asymptotic Zeno formula: 1 - (Delta H)^2 T^2 / N, here Delta H = omega
        delta_h_sq = float(
            np.real(np.vdot(psi0, h @ h @ psi0) - np.abs(np.vdot(psi0, h @ psi0)) ** 2)
        )
        p_asymp = 1.0 - (delta_h_sq * total_time * total_time) / float(n_meas)
        asymp_err = float(abs(p_zeno - p_asymp))
        return p_free, p_zeno, asymp_err

    def verify_zeno_subspace(self, total_time: float, n_meas: int) -> float:
        """Verify V_N(t) = (P e^{-i H t/N} P)^N -> P e^{-i (P H P) t} P on a 3-level system."""
        h = np.array(
            [
                [0.4, 0.7, 0.9],
                [0.7, -0.3, 0.8],
                [0.9, 0.8, 1.1],
            ],
            dtype=np.complex128,
        )
        # 2D Zeno subspace spanned by {|0>, |1>}
        p = np.diag([1.0, 1.0, 0.0]).astype(np.complex128)
        dt = total_time / float(n_meas)
        step_op = p @ expm(-1.0j * h * dt) @ p
        v_n = np.linalg.matrix_power(step_op, n_meas)
        v_eff = p @ expm(-1.0j * (p @ h @ p) * total_time) @ p
        return float(np.linalg.norm(v_n - v_eff, ord="fro"))

    def gate_free_geodesic_steer(
        self,
        target_theta: float,
        target_phi: float,
        n_steps: int,
    ) -> tuple[float, float, np.ndarray]:
        """Steer |0> -> cos(theta/2)|0> + e^{i phi} sin(theta/2)|1> using ZERO unitary gates.

        Applies N rank-1 projectors P_k = |phi_k><phi_k| along the Fubini-Study geodesic
        with step angle d_theta = (target_theta / 2) / N.
        Exact total survival probability is cos^{2N}(target_theta / (2N)) -> 1.
        """
        psi = np.array([1.0, 0.0], dtype=np.complex128)
        psi_target = np.array(
            [
                np.cos(0.5 * target_theta),
                np.exp(1.0j * target_phi) * np.sin(0.5 * target_theta),
            ],
            dtype=np.complex128,
        )

        cumulative_survival = 1.0
        for k in range(1, n_steps + 1):
            frac = float(k) / float(n_steps)
            th = frac * target_theta
            ket_k = np.array(
                [np.cos(0.5 * th), np.exp(1.0j * target_phi) * np.sin(0.5 * th)],
                dtype=np.complex128,
            )
            amp = np.vdot(ket_k, psi)
            prob_k = float(np.abs(amp) ** 2)
            cumulative_survival *= prob_k
            psi = (amp / max(abs(amp), 1e-15)) * ket_k

        target_fid = float(np.abs(np.vdot(psi_target, psi)) ** 2)
        born_probs = np.abs(psi) ** 2
        born_probs = born_probs / max(float(np.sum(born_probs)), 1e-15)
        return float(cumulative_survival), target_fid, born_probs

    def verify_anti_zeno_escape(
        self,
        n_bath: int,
        detuning: float,
        gamma: float,
        coupling_g: float,
        intervals: tuple[float, ...],
    ) -> tuple[float, float, float]:
        """Star-bath model with detuned Lorentzian spectral density showing AZE acceleration.

        When the system energy E_0 = 0 is detuned from the bath Lorentzian peak omega_c = detuning,
        the Fermi Golden Rule (FGR) decay rate R_FGR = 2 pi G(0) is small, whereas measuring
        at interval tau_AZE broadens the energy filter sinc^2((omega - 0) tau / 2) to overlap
        the bath peak, yielding R(tau_AZE) / R_FGR > 1.5.
        """
        # Discretize bath modes around peak omega_c = detuning
        w_min = detuning - 5.0 * gamma
        w_max = detuning + 5.0 * gamma
        omegas = np.linspace(w_min, w_max, n_bath)
        dw = float(omegas[1] - omegas[0])

        # Lorentzian spectral density G(w) = (g^2 / pi) * (gamma / ((w - detuning)^2 + gamma^2))
        lorentz = (gamma / np.pi) / ((omegas - detuning) ** 2 + gamma**2)
        couplings = coupling_g * np.sqrt(lorentz * dw)

        # Single-excitation star Hamiltonian: |0> = system excited, |1..N> = bath modes
        dim = n_bath + 1
        h_star = np.zeros((dim, dim), dtype=np.complex128)
        for j in range(n_bath):
            h_star[j + 1, j + 1] = omegas[j]
            h_star[0, j + 1] = couplings[j]
            h_star[j + 1, 0] = couplings[j]

        # Analytic Fermi Golden Rule rate at system energy omega_0 = 0
        g_at_zero = (coupling_g**2) * (gamma / np.pi) / (detuning**2 + gamma**2)
        r_fgr = float(2.0 * np.pi * g_at_zero)

        # Evaluate exact effective decay rate R(tau) = -ln(P_surv(tau)) / tau over tau grid
        psi0 = np.zeros(dim, dtype=np.complex128)
        psi0[0] = 1.0
        best_rate = 0.0
        for tau in intervals:
            u_tau = expm(-1.0j * h_star * float(tau))
            p_surv = float(np.abs(u_tau[0, 0]) ** 2)
            if 1e-12 < p_surv < 1.0:
                rate = float(-np.log(p_surv) / float(tau))
                if rate > best_rate:
                    best_rate = rate

        ratio = float(best_rate / max(r_fgr, 1e-12))
        return r_fgr, best_rate, ratio

    def run_full_zeno_steering(self, study: ZenoStudy) -> ZenoSteeringReport:
        """Execute all four pure measurement-backaction steering pillars."""
        p_free, p_zeno, asymp_err = self.verify_qze_freezing(
            study.omega, study.duration, study.measurements
        )
        qzs_err = self.verify_zeno_subspace(study.subspace_time, study.subspace_measurements)
        n_steps = study.steps
        steer_surv, steer_fid, born_probs = self.gate_free_geodesic_steer(
            target_theta=study.target_theta, target_phi=study.target_phi, n_steps=n_steps
        )
        r_fgr, r_aze, ratio = self.verify_anti_zeno_escape(
            study.n_bath, study.detuning, study.gamma, study.coupling_g, study.intervals
        )

        return ZenoSteeringReport(
            qze_unmeasured_survival=p_free,
            qze_measured_survival=p_zeno,
            qze_asymptotic_formula_error=asymp_err,
            qzs_subspace_evolution_error=qzs_err,
            geodesic_steering_n_steps=n_steps,
            geodesic_steering_survival=steer_surv,
            geodesic_steering_target_fidelity=steer_fid,
            aze_fgr_rate=r_fgr,
            aze_accelerated_rate=r_aze,
            aze_acceleration_ratio=ratio,
            final_born_probs=born_probs,
        )
