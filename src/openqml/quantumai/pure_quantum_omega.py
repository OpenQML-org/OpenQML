"""HQ-QID Omega-Horizon Pure-Quantum Organism.

Unifies 31 distinct, quantum-state cognitive mechanisms operating
exclusively on Hilbert-space unitary/CPTP dynamics, topological invariants, nonlocal
correlations, quantum thermodynamics, and direct Born-rule collapse:

- Omega components (6 quantum-information components):
  26. Collective Quantum Battery Superabsorption, Norm-Matched Supercharging & Ergotropy Gate
  27. PXP Rydberg Quantum Many-Body Scars (QMBS) & ETH-Immune Revival Memory
  28. Kitaev 1D p-Wave Majorana Zero Modes & Non-Abelian Ivanov Ising Braiding
  29. Heisenberg-Limit Quantum Metrology (QFI = N^2) & One-Axis Twisting Spin Squeezing
  30. Quantum Kicked Top Floquet Chaos (Poisson -> Wigner-Dyson COE) & Lanczos Krylov Complexity
  31. Universal Petz Recovery Map & Functorial Reverse-Time Quantum Bayesian Retrodiction
- Transcendent components (6 components):
  Qutrit Discrete Wigner Negativity & Mana, Z_6 Perspective-Neutral QRF, Mermin-Peres & GHZ
  Pseudo-Telepathy, CV GKP Grid States & Cubic Phase Gate, QSCM & Coherent Quantum Do-Calculus,
  MIPT Dynamical QEC & SOC Memory-Horizon Controller.
- Singularity components (6 components):
  Indefinite Causal Order / OCB, SYK_4 Traversable Wormhole, 3D X-Cube Fracton Order,
  TSVF Weak-Value & Cheshire Cat, Quantum Biology Radical-Pair / FMO ENAQT, Non-Invertible QCA.
- Pure-Quantum Genesis (5 components):
  MBQC Cluster gflow, Adiabatic AGP & Instanton Tunneling, Quantum Zeno / Anti-Zeno Steering,
  Non-Abelian Wilczek-Zee Holonomic Memory, Entanglement Swapping CHSH Web.
- Genesis Autopoietic Core (8 components):
  Topological Anyon Braiding, Floquet Time Crystal, Holographic HaPPY Bulk,
  Quantum Darwinism SBS Truth, Quantum Maxwell Demon, Non-Hermitian NHSE/EP3,
  KCBS Contextual Paraconsistent Logic, Autopoietic Quantum Comb.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._interference import interfere, register_phases
from .majorana_zero_mode_braiding import (
    MajoranaBraidingResult,
    MajoranaZeroModeBraidingEngine,
)
from .pure_quantum_transcendent import (
    PureQuantumTranscendentOrganism,
    PureQuantumTranscendentReport,
)
from .quantum_battery_superabsorption import (
    QuantumBatteryResult,
    QuantumBatterySuperabsorptionEngine,
)
from .quantum_error_mitigation_petz_recovery import (
    PetzBayesianRetrodictionEngine,
    PetzRecoveryResult,
)
from .quantum_kicked_top_chaos_krylov import (
    QuantumChaosKrylovEngine,
    QuantumChaosKrylovResult,
)
from .quantum_metrology_heisenberg_limit import (
    QuantumMetrologyHeisenbergEngine,
    QuantumMetrologyResult,
)
from .quantum_scar_hilbert_shattering import (
    QuantumScarMemoryEngine,
    QuantumScarResult,
)


@dataclass
class PureQuantumOmegaReport:
    """End-to-end 31-component physics verification report for HQ-QID Omega-Horizon."""

    quantum_battery: QuantumBatteryResult
    quantum_scars: QuantumScarResult
    majorana_braiding: MajoranaBraidingResult
    quantum_metrology: QuantumMetrologyResult
    chaos_krylov: QuantumChaosKrylovResult
    petz_recovery: PetzRecoveryResult
    transcendent: PureQuantumTranscendentReport
    unified_born_distribution: np.ndarray
    unified_born_sum: float
    invariants_passed: dict[str, bool]
    all_invariants_passed: bool


class PureQuantumOmegaOrganism:
    """31-component Quantum-state Cognitive Organism (HQ-QID)."""

    def __init__(
        self,
        *,
        battery_qubits: int,
        omega: float,
        g: float,
        hopping_t: float,
        pairing_delta: float,
        scar_chain_length: int,
        kitaev_sites: int,
        metrology_spins: int,
        kicked_top_j: int,
        ising_sites: int,
        transcendent: PureQuantumTranscendentOrganism,
        phase_rates: Sequence[float],
        seed: int,
        theta_act: float,
        t_max: float,
        n_steps: int,
        mu_topo: float,
        mu_trivial: float,
        phi_true: float,
        dephasing_gamma: float,
        gamma: float,
    ) -> None:
        self.phase_rates = tuple(phase_rates)
        self.seed, self.theta_act, self.t_max, self.n_steps = seed, theta_act, t_max, n_steps
        self.mu_topo, self.mu_trivial = mu_topo, mu_trivial
        self.phi_true, self.dephasing_gamma, self.gamma = phi_true, dephasing_gamma, gamma
        self.battery_engine = QuantumBatterySuperabsorptionEngine(
            n_qubits=battery_qubits, omega=omega, g=g
        )
        self.scar_engine = QuantumScarMemoryEngine(chain_length=scar_chain_length)
        self.majorana_engine = MajoranaZeroModeBraidingEngine(
            n_sites=kitaev_sites, hopping_t=hopping_t, pairing_delta=pairing_delta
        )
        self.metrology_engine = QuantumMetrologyHeisenbergEngine(n_spins=metrology_spins)
        self.chaos_engine = QuantumChaosKrylovEngine(spin_j=kicked_top_j, ising_sites=ising_sites)
        self.petz_engine = PetzBayesianRetrodictionEngine()
        self.transcendent_model = transcendent

    def synthesize_one_shot(self, semantic_phases: Sequence[float]) -> PureQuantumOmegaReport:
        """Execute all 31 pure-quantum pillars and fuse via amplitude interference + Born
        collapse.
        """
        if not len(semantic_phases) or not np.isfinite(semantic_phases).all():
            raise ValueError("Supply finite input phases.")
        phases = register_phases(semantic_phases, 4)

        bat_rep = self.battery_engine.run_supercharging_cycle(
            theta_act=self.theta_act, seed=self.seed
        )
        scar_rep = self.scar_engine.run_scar_revival_audit(t_max=self.t_max, n_steps=self.n_steps)
        maj_rep = self.majorana_engine.run_majorana_braiding_audit(
            mu_topo=self.mu_topo, mu_trivial=self.mu_trivial
        )
        met_rep = self.metrology_engine.run_heisenberg_sensing(
            phi_true=self.phi_true, dephasing_gamma=self.dephasing_gamma
        )
        cha_rep = self.chaos_engine.run_chaos_krylov_audit(seed=self.seed)
        petz_rep = self.petz_engine.run_petz_retrodiction_audit(gamma=self.gamma)
        transcendent_report = self.transcendent_model.synthesize_one_shot(
            semantic_phases=semantic_phases
        )

        # Pure-quantum 4D amplitude interference across all 31 components -> exact Born collapse
        p_bat_raw = np.asarray(bat_rep.born_probs, dtype=np.float64)
        p_bat = p_bat_raw.reshape(4, -1).sum(axis=1)
        p_scar = np.asarray(scar_rep.born_probs_top4, dtype=np.float64)
        p_maj = np.array(
            [
                maj_rep.born_parity_probs[0],
                maj_rep.born_parity_probs[1],
                maj_rep.topo_edge_weight_2site,
                max(0.0, 1.0 - maj_rep.topo_zero_energy),
            ],
            dtype=np.float64,
        )
        p_maj /= np.sum(p_maj)
        p_met = np.array(
            [
                met_rep.born_parity_probs[0],
                met_rep.born_parity_probs[1],
                max(0.0, 1.0 - met_rep.oat_wineland_xi_r2),
                met_rep.heisenberg_gain_ratio / max(met_rep.n_spins, 1),
            ],
            dtype=np.float64,
        )
        p_met /= np.sum(p_met)
        p_cha = np.asarray(cha_rep.born_probs_top4, dtype=np.float64)
        p_petz = np.array(
            [
                petz_rep.born_probs[0],
                petz_rep.born_probs[1],
                petz_rep.petz_recovered_fidelity,
                max(0.0, petz_rep.fidelity_gain),
            ],
            dtype=np.float64,
        )
        p_petz /= np.sum(p_petz)
        transcendent_probabilities = transcendent_report.unified_born_distribution[:4]

        psi_unified = interfere(
            phases,
            self.phase_rates,
            p_bat,
            p_scar,
            p_maj,
            p_met,
            p_cha,
            p_petz,
            transcendent_probabilities,
        )
        born_dist = np.abs(psi_unified) ** 2
        born_sum = float(np.sum(born_dist))

        invariants = {
            "quantum_battery_supercharging_and_ergotropy": bool(
                bat_rep.lmg_power_ratio > 1.3
                and bat_rep.ghz_power_ratio > 3.5
                and bat_rep.lmg_time_speedup > 1.3
                and bat_rep.ergotropy_charged > 0.0
                and bat_rep.ergotropy_entangled > 0.0
                and abs(bat_rep.ergotropy_thermal) < 1e-12
                and abs(bat_rep.ergotropy_passive) < 1e-12
                and bat_rep.entangled_activated is True
                and bat_rep.thermal_activated is False
            ),
            "pxp_quantum_many_body_scars_eth_violation": bool(
                scar_rep.scar_revival_fidelity > 0.65
                and scar_rep.thermal_mean_late_fidelity < 0.25
                and scar_rep.scar_mean_entropy < scar_rep.thermal_mean_entropy
                and scar_rep.scar_zero_eigenstate_entropy
                < scar_rep.mid_spectrum_thermal_mean_entropy
            ),
            "kitaev_majorana_zero_modes_and_ising_braiding": bool(
                maj_rep.topo_zero_energy < 1e-4
                and maj_rep.topo_edge_weight_2site > 0.99
                and maj_rep.trivial_min_energy > 0.9
                and maj_rep.yang_baxter_err < 1e-12
                and maj_rep.non_abelian_commutator_norm > 1.5
                and maj_rep.ising_quarter_turn_err < 1e-12
                and maj_rep.parity_commutator_err < 1e-12
                and maj_rep.post_collapse_even_sector_err < 1e-12
            ),
            "quantum_metrology_heisenberg_limit_and_oat": bool(
                met_rep.su2_commutator_err < 1e-12
                and abs(met_rep.css_qfi - met_rep.n_spins) < 1e-10
                and abs(met_rep.ghz_qfi - met_rep.n_spins**2) < 1e-10
                and met_rep.oat_wineland_xi_r2 < 0.35
                and met_rep.oat_squeezing_db > 4.5
                and met_rep.oat_anti_squeezed_qfi > met_rep.n_spins
                and abs(met_rep.parity_classical_fisher_info - met_rep.n_spins**2) < 1e-8
            ),
            "quantum_kicked_top_chaos_and_krylov_complexity": bool(
                cha_rep.qkt_unitarity_err_regular < 1e-12
                and cha_rep.qkt_unitarity_err_chaotic < 1e-12
                and cha_rep.spectral_transition_delta > 0.08
                and cha_rep.krylov_norm_err_integrable < 1e-12
                and cha_rep.krylov_norm_err_chaotic < 1e-12
                and cha_rep.krylov_peak_chaotic > cha_rep.krylov_peak_integrable
            ),
            "universal_petz_recovery_and_bayesian_retrodiction": bool(
                petz_rep.tp_err < 1e-12
                and petz_rep.choi_min_eigenvalue >= -1e-12
                and petz_rep.fixed_point_err < 1e-12
                and petz_rep.dpi_drop_delta_d >= -1e-12
                and petz_rep.petz_recovered_fidelity >= petz_rep.jrsww_lower_bound
                and petz_rep.petz_recovered_fidelity > petz_rep.noisy_fidelity
                and petz_rep.functorial_composition_err < 1e-12
                and petz_rep.bayesian_total_prob_err < 1e-12
            ),
            "transcendent_invariants_passed": bool(transcendent_report.all_invariants_passed),
            "unified_31_pillar_born_exact": bool(abs(born_sum - 1.0) < 1e-12),
        }

        return PureQuantumOmegaReport(
            quantum_battery=bat_rep,
            quantum_scars=scar_rep,
            majorana_braiding=maj_rep,
            quantum_metrology=met_rep,
            chaos_krylov=cha_rep,
            petz_recovery=petz_rep,
            transcendent=transcendent_report,
            unified_born_distribution=born_dist,
            unified_born_sum=born_sum,
            invariants_passed=invariants,
            all_invariants_passed=all(invariants.values()),
        )


__all__ = ["PureQuantumOmegaReport", "PureQuantumOmegaOrganism"]
