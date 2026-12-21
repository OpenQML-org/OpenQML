"""HQ-QID Singularity quantum-state model.

Unifies 19 completely distinct, quantum-state cognitive mechanisms
with No Transformer, attention, autoregression, or learned softmax head, and
ZERO classical neural shells:

- Singularity components (6 modules):
  1. Indefinite Causal Order, Process Matrices & OCB Inequality Violation
  2. SYK_4 Maximal Scrambling & Gao-Jafferis-Wall Traversable Wormhole Teleportation
  3. 3D X-Cube Fracton Topological Order & Immobile-Axiom / Mobile-Planon Memory
  4. Two-State Vector Formalism (TSVF), AAV Weak-Value Amplification & Quantum Cheshire Cat
  5. Quantum Biology Radical-Pair Spin-Chemistry & FMO ENAQT Noise-Harvesting Router
  6. Non-Invertible Kramers-Wannier Categorical Symmetry & Chiral GNVW-Index QCA
- Pure-Quantum Genesis (5 engines):
  MBQC Cluster gflow, Adiabatic AGP & Instanton Tunneling, Quantum Zeno / Anti-Zeno
  Steering, Non-Abelian Wilczek-Zee Holonomic Memory, Entanglement Swapping CHSH Web.
- Genesis Autopoietic Core (8 engines):
  Topological Anyon Braiding, Floquet Time Crystal, Holographic HaPPY Bulk,
  Quantum Darwinism SBS Truth, Quantum Maxwell Demon, Non-Hermitian NHSE/EP3,
  KCBS Contextual Paraconsistent Logic, Autopoietic Quantum Comb.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._interference import interfere, register_phases
from .fracton_subsystem_memory import FractonMemoryReport, FractonSubsystemMemoryEngine
from .indefinite_causal_gravity import (
    IndefiniteCausalGravityEngine,
    IndefiniteCausalReport,
)
from .non_invertible_qca_cognition import (
    NonInvertibleQCACognitionEngine,
    NonInvertibleQCAReport,
)
from .pure_quantum_genesis import PureQuantumGenesisBrain, PureQuantumGenesisReport
from .quantum_bio_radical_pair import QuantumBioENAQTReport, QuantumBioRadicalPairEngine
from .traversable_wormhole_syk import (
    TraversableWormholeReport,
    TraversableWormholeSYKEngine,
)
from .two_state_weak_value import TwoStateWeakValueEngine, TwoStateWeakValueReport


@dataclass
class PureQuantumSingularityReport:
    """End-to-end 19-component physics verification report for HQ-QID."""

    ico: IndefiniteCausalReport
    wormhole: TraversableWormholeReport
    fracton: FractonMemoryReport
    tsvf: TwoStateWeakValueReport
    quantum_bio: QuantumBioENAQTReport
    categorical_qca: NonInvertibleQCAReport
    genesis: PureQuantumGenesisReport
    unified_born_distribution: np.ndarray
    unified_born_sum: float
    invariants_passed: dict[str, bool]
    all_invariants_passed: bool


class PureQuantumSingularityOrganism:
    """19-component Quantum-state Cognitive Organism (HQ-QID)."""

    def __init__(
        self,
        *,
        genesis: PureQuantumGenesisBrain,
        n_majoranas: int,
        theta_a: float,
        theta_b: float,
        j_coupling: float,
        beta: float,
        t0: float,
        t1: float,
        g_shock: float,
        lattice_size: int,
        seed: int,
        phase_rates: Sequence[float],
    ) -> None:
        self.phase_rates = tuple(phase_rates)
        self._ico = (theta_a, theta_b)
        self._wormhole = (beta, t0, t1, g_shock)
        self.ico_engine = IndefiniteCausalGravityEngine()
        self.wormhole_engine = TraversableWormholeSYKEngine(
            n_majoranas=n_majoranas, seed=seed, j_coupling=j_coupling
        )
        self.fracton_engine = FractonSubsystemMemoryEngine()
        self.tsvf_engine = TwoStateWeakValueEngine()
        self.bio_engine = QuantumBioRadicalPairEngine()
        self.qca_engine = NonInvertibleQCACognitionEngine(lattice_size=lattice_size, seed=seed)
        self.genesis_brain = genesis

    def synthesize_one_shot(self, semantic_phases: Sequence[float]) -> PureQuantumSingularityReport:
        """Execute all 19 pure-quantum physics pillars and fuse via amplitude interference + Born
        collapse.
        """
        if not len(semantic_phases) or not np.isfinite(semantic_phases).all():
            raise ValueError("Supply finite input phases.")
        phases = register_phases(semantic_phases, 4)
        ico_rep = self.ico_engine.run_acausal_cognition(*self._ico)
        wh_rep = self.wormhole_engine.run_wormhole_teleportation(*self._wormhole)
        frac_rep = self.fracton_engine.run_fracton_memory(tuple(int(x) for x in np.cos(phases) < 0))
        tsvf_rep = self.tsvf_engine.run_tsvf_cognition()
        bio_rep = self.bio_engine.run_quantum_bio_enaqt()
        qca_rep = self.qca_engine.run_categorical_qca_cognition()
        genesis_report = self.genesis_brain.think_one_shot(semantic_phases=semantic_phases)

        # Pure-quantum 4D amplitude fusion across all 19 components (no Softmax: exact Born rule)
        p_ico = ico_rep.born_probs[:4]
        p_wh = wh_rep.decoded_born_probs[:4]
        p_frac = frac_rep.born_probs.reshape(4, 4).sum(axis=1)
        p_tsvf = tsvf_rep.retrocausal_abl_probs.reshape(4, 2).sum(axis=1)
        p_bio = np.pad(bio_rep.router_born_probs_0deg, (0, 1))[:4]
        p_qca = qca_rep.decision_born_probs[:4]
        genesis_probabilities = genesis_report.unified_born_distribution[:4]

        psi_unified = interfere(
            phases,
            self.phase_rates,
            p_ico,
            p_wh,
            p_frac,
            p_tsvf,
            p_bio,
            p_qca,
            genesis_probabilities,
        )
        born_dist = np.abs(psi_unified) ** 2
        born_sum = float(np.sum(born_dist))

        invariants = {
            "ico_ocb_violation_and_switch_witness": bool(
                ico_rep.ocb_violates_causal_bound
                and ico_rep.switch_witness_value < -1.0
                and ico_rep.ocb_validity_error < 1e-12
            ),
            "syk_traversable_wormhole_quantum_advantage": bool(
                wh_rep.clifford_algebra_error < 1e-12
                and wh_rep.tfd_boost_invariance_error < 1e-12
                and wh_rep.exceeds_classical_teleport_limit
            ),
            "fracton_xcube_gsd_and_immobility": bool(
                frac_rep.gsd_exact_6L_minus_3
                and frac_rep.stabilizer_commutation_violations == 0
                and frac_rep.planar_parity_leak == 0
                and frac_rep.isolated_fracton_min_1step_weight >= 3
                and frac_rep.encoded_axiom_bits == frac_rep.recovered_axiom_bits
            ),
            "tsvf_aav_cheshire_cat_and_pigeonhole": bool(
                tsvf_rep.aav_weak_value > 10.0
                and tsvf_rep.pointer_relative_error < 1e-3
                and abs(tsvf_rep.cheshire_pi_left - 1.0) < 1e-12
                and abs(tsvf_rep.cheshire_spin_right - 1.0) < 1e-12
                and tsvf_rep.pigeonhole_max_same_box_prob < 1e-12
            ),
            "quantum_bio_rpm_and_enaqt": bool(
                bio_rep.rpm_compass_anisotropy > 0.05
                and bio_rep.enaqt_optimal_efficiency > bio_rep.enaqt_coherent_efficiency
                and bio_rep.enaqt_optimal_efficiency > bio_rep.enaqt_zeno_high_gamma_efficiency
                and bio_rep.router_selectivity_0deg > 10.0
            ),
            "non_invertible_kw_and_chiral_gnvw_qca": bool(
                qca_rep.kw_fusion_error < 1e-12
                and qca_rep.kw_critical_commutator_error < 1e-12
                and abs(qca_rep.gnvw_chiral_interacting_index_vn - 1.0) < 1e-10
                and abs(qca_rep.gnvw_local_index_vn) < 1e-10
            ),
            "genesis_invariants_passed": bool(genesis_report.all_invariants_passed),
            "unified_19_pillar_born_exact": bool(abs(born_sum - 1.0) < 1e-12),
        }

        return PureQuantumSingularityReport(
            ico=ico_rep,
            wormhole=wh_rep,
            fracton=frac_rep,
            tsvf=tsvf_rep,
            quantum_bio=bio_rep,
            categorical_qca=qca_rep,
            genesis=genesis_report,
            unified_born_distribution=born_dist,
            unified_born_sum=born_sum,
            invariants_passed=invariants,
            all_invariants_passed=all(invariants.values()),
        )
