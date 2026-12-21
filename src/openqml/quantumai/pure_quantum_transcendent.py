"""HQ-QID Transcendent Quantum-Native Organism.

Unifies 25 distinct, quantum-state cognitive mechanisms operating
exclusively on Hilbert-space unitary/CPTP dynamics, phase-space quasiprobabilities,
entanglement topology, and exact Born-rule collapse:

- Transcendent components (6 quantum-information components):
  20. Qutrit (d=3) Discrete Wigner Negativity & Magic Mana Quasiprobability Interference
  21. Z_d Perspective-Neutral Quantum Reference Frames & Entanglement Relativity
  22. Mermin-Peres Magic Square & 3-Party GHZ-Mermin Zero-Communication Pseudo-Telepathy
  23. Continuous-Variable GKP Modular Grid States & Non-Gaussian Cubic Phase Wigner Negativity
  24. Quantum Structural Causal Models (QSCM), Negative Conditional Entropy & Coherent Do-Calculus
  25. Measurement-Induced Phase Transition (MIPT) Dynamical QEC & SOC Memory-Horizon Controller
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
from .gkp_non_gaussian_cognition import GKPNonGaussianCognitionEngine, GKPNonGaussianResult
from .magic_wigner_cognition import MagicWignerCognitionEngine, MagicWignerResult
from .mipt_critical_cognition import MIPTCriticalCognitionEngine, MIPTCriticalResult, MIPTStudy
from .pseudotelepathy_mermin_peres import (
    PseudoTelepathyConsensusEngine,
    PseudoTelepathyResult,
)
from .pure_quantum_singularity import (
    PureQuantumSingularityOrganism,
    PureQuantumSingularityReport,
)
from .quantum_causal_do_calculus import (
    QuantumCausalDoCalculusEngine,
    QuantumCausalDoResult,
)
from .quantum_reference_frame_cognition import (
    QRFRelativityResult,
    QuantumReferenceFrameEngine,
)


@dataclass
class PureQuantumTranscendentReport:
    """End-to-end 25-component physics verification report for HQ-QID."""

    magic_wigner: MagicWignerResult
    qrf: QRFRelativityResult
    pseudo_telepathy: PseudoTelepathyResult
    gkp_cv: GKPNonGaussianResult
    causal_do: QuantumCausalDoResult
    mipt: MIPTCriticalResult
    singularity: PureQuantumSingularityReport
    unified_born_distribution: np.ndarray
    unified_born_sum: float
    invariants_passed: dict[str, bool]
    all_invariants_passed: bool


class PureQuantumTranscendentOrganism:
    """25-component Quantum-state Cognitive Organism (HQ-QID)."""

    def __init__(
        self,
        qrf_dim: int,
        mipt_qubits: int,
        singularity: PureQuantumSingularityOrganism,
        *,
        phase_rates: Sequence[float],
        seed: int,
        frame: int,
        gkp: GKPNonGaussianCognitionEngine,
        delta_q: float,
        squeeze: float,
        cubic_gamma: float,
        p0_target: float,
        causal_angle: float,
        mipt_study: MIPTStudy,
        depth: int,
        batch: int,
    ) -> None:
        self.phase_rates = tuple(phase_rates)
        self.magic_engine = MagicWignerCognitionEngine()
        self.qrf_engine = QuantumReferenceFrameEngine(d=qrf_dim)
        self.telepathy_engine = PseudoTelepathyConsensusEngine()
        self.gkp_engine = gkp
        self.gkp_options = dict(
            delta_q=delta_q, r_squeeze=squeeze, cubic_gamma=cubic_gamma, p0_target=p0_target
        )
        self.seed, self.frame, self.causal_angle = seed, frame, causal_angle
        self.mipt_study = mipt_study
        self.depth, self.batch = depth, batch
        self.causal_engine = QuantumCausalDoCalculusEngine()
        self.mipt_engine = MIPTCriticalCognitionEngine(n_system_qubits=mipt_qubits)
        self.singularity_model = singularity

    def synthesize_one_shot(
        self, semantic_phases: Sequence[float]
    ) -> PureQuantumTranscendentReport:
        """Execute all 25 pure-quantum pillars and fuse via amplitude interference + Born
        collapse.
        """
        if not len(semantic_phases) or not np.isfinite(semantic_phases).all():
            raise ValueError("Supply finite input phases.")
        phases = register_phases(semantic_phases, 4)

        magic_rep = self.magic_engine.cognitive_interference_collapse(
            stimulus=phases, seed=self.seed
        )
        qrf_rep = self.qrf_engine.switch_frame_and_collapse(x_b0=self.frame, seed=self.seed)
        tele_rep = self.telepathy_engine.run_consensus_audit(seed=self.seed)
        gkp_rep = self.gkp_engine.run_phase_space_cycle(**self.gkp_options)
        causal_rep = self.causal_engine.run_causal_do_calculus(theta=self.causal_angle)
        mipt_rep = self.mipt_engine.run_mipt_audit(
            depth=self.depth, batch=self.batch, study=self.mipt_study, seed=self.seed
        )
        singularity_report = self.singularity_model.synthesize_one_shot(
            semantic_phases=semantic_phases
        )

        # Pure-quantum 4D amplitude interference across all 25 components -> exact Born collapse
        p_magic = np.array([*magic_rep.born_probs, 0.0], dtype=np.float64)
        p_qrf_raw = np.asarray(qrf_rep.born_probs, dtype=np.float64)
        p_qrf = np.array(
            [
                p_qrf_raw[0],
                p_qrf_raw[1],
                p_qrf_raw[2],
                float(np.sum(p_qrf_raw[3:])),
            ],
            dtype=np.float64,
        )
        p_tele = np.array(
            [
                tele_rep.mp_mean_win_prob,
                tele_rep.ghz_mean_win_prob,
                1 - tele_rep.mp_mean_win_prob,
                1 - tele_rep.ghz_mean_win_prob,
            ],
            dtype=np.float64,
        )
        p_tele /= np.sum(p_tele)
        p_gkp = np.array(
            [
                gkp_rep.born_logical_probs[0],
                gkp_rep.born_logical_probs[1],
                gkp_rep.gkp_fidelity_after,
                max(0.0, gkp_rep.wigner_neg_vol_cubic),
            ],
            dtype=np.float64,
        )
        p_gkp /= np.sum(p_gkp)
        p_causal = np.array(
            [
                causal_rep.coh_p_phi0,
                causal_rep.coh_p_phipi,
                causal_rep.coh_coherence_l1,
                causal_rep.coh_post_purity,
            ],
            dtype=np.float64,
        )
        p_causal /= np.sum(p_causal)
        p_mipt = np.array(
            [
                mipt_rep.volume_law_s_ancilla,
                max(0.0, 1.0 - mipt_rep.area_law_s_ancilla),
                mipt_rep.soc_s_half_final / max(self.mipt_engine.L / 2.0, 1.0),
                mipt_rep.phase_separation_gap,
            ],
            dtype=np.float64,
        )
        p_mipt = np.maximum(p_mipt, 0.0)
        p_mipt /= max(float(np.sum(p_mipt)), 1e-15)
        singularity_probabilities = singularity_report.unified_born_distribution[:4]

        psi_unified = interfere(
            phases,
            self.phase_rates,
            p_magic,
            p_qrf,
            p_tele,
            p_gkp,
            p_causal,
            p_mipt,
            singularity_probabilities,
        )
        born_dist = np.abs(psi_unified) ** 2
        born_sum = float(np.sum(born_dist))

        invariants = {
            "qutrit_wigner_mana_and_clifford_invariance": bool(
                max(
                    magic_rep.frame_trace_err,
                    magic_rep.frame_ortho_err,
                    magic_rep.frame_completeness_err,
                    magic_rep.frame_hermiticity_err,
                )
                < 1e-12
                and abs(magic_rep.mana_zero) < 1e-12
                and abs(magic_rep.mana_strange - np.log2(5.0 / 3.0)) < 1e-12
                and abs(magic_rep.mana_norrell - np.log2(5.0 / 3.0)) < 1e-12
                and magic_rep.min_wigner_strange < -0.3
                and magic_rep.clifford_f3_delta < 1e-12
                and magic_rep.clifford_s3_delta < 1e-12
                and magic_rep.depol_strictly_monotone
                and magic_rep.depol_vanishes_above_threshold
            ),
            "qrf_entanglement_relativity_and_dirac_invariance": bool(
                qrf_rep.constraint_err < 1e-12
                and qrf_rep.unitarity_err < 1e-12
                and qrf_rep.perspective_neutral_match_err < 1e-12
                and abs(qrf_rep.entropy_frame_a) < 1e-12
                and abs(qrf_rep.entropy_frame_c - qrf_rep.log2_dimension) < 1e-12
                and qrf_rep.dirac_commutator_err < 1e-12
                and qrf_rep.observable_covariance_err < 1e-12
                and qrf_rep.born_frame_discrepancy < 1e-12
                and qrf_rep.post_collapse_covariance_err < 1e-12
            ),
            "pseudo_telepathy_mp_and_ghz_perfect_win": bool(
                tele_rep.mp_algebra_err < 1e-12
                and abs(tele_rep.mp_mean_win_prob - 1.0) < 1e-12
                and abs(tele_rep.mp_min_win_prob - 1.0) < 1e-12
                and abs(tele_rep.ghz_mean_win_prob - 1.0) < 1e-12
                and abs(tele_rep.ghz_min_win_prob - 1.0) < 1e-12
                and tele_rep.born_consensus_hits == 9
                and tele_rep.no_signaling_err < 1e-12
            ),
            "cv_gkp_qec_and_cubic_wigner_negativity": bool(
                gkp_rep.logical_overlap_sq < 1e-3
                and gkp_rep.syndrome_err < 1e-4
                and gkp_rep.gkp_fidelity_after > 0.99
                and gkp_rep.gkp_fidelity_after > gkp_rep.coherent_unencoded_fidelity
                and gkp_rep.voronoi_bit0_prob > 0.98
                and gkp_rep.wigner_min_cubic < -0.02
                and gkp_rep.wigner_neg_vol_cubic > 0.1
                and abs(gkp_rep.wigner_norm_cubic - 1.0) < 1e-3
            ),
            "qscm_causal_discovery_and_coherent_do": bool(
                causal_rep.classical_common_cause.label == "classical_common_cause"
                and causal_rep.entangled_common_cause.label == "entangled_common_cause"
                and causal_rep.entangled_common_cause.conditional_entropy < -0.99
                and causal_rep.entangled_common_cause.coherent_info > 0.99
                and causal_rep.entangled_common_cause.choi_influence < 1e-12
                and causal_rep.direct_quantum_cause.label == "direct_quantum_cause"
                and causal_rep.direct_quantum_cause.do_trace_distance > 1.99
                and causal_rep.incoh_delta_p < 1e-12
                and causal_rep.coh_delta_p > 0.70
                and abs(causal_rep.coh_post_purity - 1.0) < 1e-12
                and causal_rep.coh_state_steer_dist > 1.99
            ),
            "mipt_volume_vs_area_and_soc_horizon": bool(
                mipt_rep.volume_law_s_ancilla > mipt_rep.area_law_s_ancilla
                and mipt_rep.volume_law_s_half > mipt_rep.area_law_s_half
                and 0 <= mipt_rep.soc_p_final <= 1
            ),
            "singularity_invariants_passed": bool(singularity_report.all_invariants_passed),
            "unified_25_pillar_born_exact": bool(abs(born_sum - 1.0) < 1e-12),
        }

        return PureQuantumTranscendentReport(
            magic_wigner=magic_rep,
            qrf=qrf_rep,
            pseudo_telepathy=tele_rep,
            gkp_cv=gkp_rep,
            causal_do=causal_rep,
            mipt=mipt_rep,
            singularity=singularity_report,
            unified_born_distribution=born_dist,
            unified_born_sum=born_sum,
            invariants_passed=invariants,
            all_invariants_passed=all(invariants.values()),
        )


__all__ = ["PureQuantumTranscendentReport", "PureQuantumTranscendentOrganism"]
