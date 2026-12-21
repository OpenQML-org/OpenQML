"""HQ-QID Pure-Quantum Genesis Brain.

Combines five quantum-information modules with the GenesisAutopoieticCore:
- No Transformer, attention, autoregression, or learned softmax head
- No classical neural network shell or architecture wrapper
- The model combines thirteen simulation components:
  (8): Topological Anyon Braiding, Floquet Time-Crystal Memory, Holographic
             HaPPY/Modular Bulk, Quantum Darwinism SBS Truth, Quantum Maxwell Demon,
             Non-Hermitian NHSE/EP3 Reasoning, KCBS Contextual Paraconsistent Logic,
             Autopoietic Quantum Comb Core.
  (5): MBQC Cluster gflow Cognition, Adiabatic Instanton & AGP Counterdiabatic
             Reasoning, Quantum Zeno & Anti-Zeno Measurement Steering, Non-Abelian
             Wilczek-Zee Holonomic Memory, Entanglement Swapping & CHSH Non-Local Web.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._interference import interfere, register_phases
from .adiabatic_instanton_reasoning import (
    AdiabaticInstantonReasoningEngine,
    CounterdiabaticReport,
    InstantonTunnelingReport,
)
from .entanglement_swapping_web import EntanglementSwappingWeb, SwappingWebReport
from .genesis_autopoietic_core import GenesisAutopoieticCore
from .holonomic_wilczek_zee_memory import (
    HolonomicMemoryReport,
    HolonomicWilczekZeeMemory,
)
from .mbqc_cluster_cognition import MBQCClusterCognitionEngine, MBQCInferenceReport
from .quantum_zeno_steering import QuantumZenoSteeringEngine, ZenoSteeringReport, ZenoStudy


@dataclass
class PureQuantumGenesisReport:
    """End-to-end physics verification report for HQ-QID Pure-Quantum Genesis."""

    mbqc: MBQCInferenceReport
    counterdiabatic: CounterdiabaticReport
    instanton: InstantonTunnelingReport
    zeno: ZenoSteeringReport
    holonomic: HolonomicMemoryReport
    swapping_web: SwappingWebReport
    genesis_born_sum: float
    genesis_kcbs_witness: float
    genesis_ergotropy: float
    unified_born_distribution: np.ndarray
    unified_born_sum: float
    pure_quantum_invariants_passed: dict[str, bool]
    all_invariants_passed: bool


class PureQuantumGenesisBrain:
    """Quantum-state Intelligence Organism (HQ-QID).

    Every cognitive operation is executed by an exact quantum-physical mechanism
    and fused via quantum probability amplitude interference followed by direct
    Born-rule collapse — completely free of classical neural shells.
    """

    def __init__(
        self,
        mbqc_qubits: int,
        core: GenesisAutopoieticCore,
        *,
        phase_rates: Sequence[float],
        zeno: ZenoStudy,
        total_time: float,
        n_steps: int,
        v0: float,
        well_a: float,
        mass: float,
        n_grid: int,
        x_max: float,
        omega: float,
        repeater_hops: int,
        per_hop_p: float,
    ) -> None:
        self.phase_rates = tuple(phase_rates)
        self.zeno = zeno
        self._drive = (total_time, n_steps)
        self._well = (v0, well_a, mass, n_grid, x_max)
        self.omega = omega
        self.repeater_hops = repeater_hops
        self.per_hop_p = per_hop_p
        self.mbqc_engine = MBQCClusterCognitionEngine(n_qubits=mbqc_qubits)
        self.adiabatic_engine = AdiabaticInstantonReasoningEngine()
        self.zeno_engine = QuantumZenoSteeringEngine()
        self.holonomic_memory = HolonomicWilczekZeeMemory()
        self.swapping_web = EntanglementSwappingWeb()
        self.genesis_core = core

    def think_one_shot(
        self,
        semantic_phases: Sequence[float],
    ) -> PureQuantumGenesisReport:
        """Run the integrated study and collect the component results."""
        if not len(semantic_phases) or not np.isfinite(semantic_phases).all():
            raise ValueError("Supply finite input phases.")
        phases = register_phases(semantic_phases, 4)
        mbqc_rep = self.mbqc_engine.infer_from_semantic_phases(semantic_phases)

        # Each pair of input phases sets orthogonal initial and final Bloch axes.
        def axes(theta, phi):
            from .primitives import X, Y, Z

            radial = np.cos(phi) * X + np.sin(phi) * Y
            return (
                np.cos(theta) * Z + np.sin(theta) * radial,
                np.cos(theta) * radial - np.sin(theta) * Z,
            )

        x0, x1 = axes(*phases[:2])
        y0, y1 = axes(*phases[2:])
        eye = np.eye(2)
        cd_rep = self.adiabatic_engine.solve_counterdiabatic_shortcut(
            np.kron(x0, eye) + np.kron(eye, y0), np.kron(x1, eye) + np.kron(eye, y1), *self._drive
        )
        inst_rep = self.adiabatic_engine.simulate_instanton_tunneling(*self._well)
        zeno_rep = self.zeno_engine.run_full_zeno_steering(self.zeno)
        hol_rep = self.holonomic_memory.run_holonomic_memory_verification(omega=self.omega)
        swap_rep = self.swapping_web.run_swapping_web(
            n_hops=self.repeater_hops, per_hop_p=self.per_hop_p
        )
        genesis_output = self.genesis_core.infer_one_shot(phases[:2])
        genesis_born_sum = float(np.sum(np.asarray(genesis_output["born_probs"], dtype=np.float64)))
        genesis_kcbs = float(genesis_output["kcbs_witness"])
        genesis_ergotropy = float(genesis_output["ergotropy"])

        # Pure-quantum amplitude fusion across all engines into a normalized 4D cognitive state
        # (no Softmax: strictly normalized complex amplitudes -> Born rule |psi_i|^2)
        p_mbqc = np.pad(mbqc_rep.output_born_probs, (0, 2))[:4]
        p_cd = cd_rep.ground_born_probs[:4]
        p_zeno = np.pad(zeno_rep.final_born_probs, (0, 2))[:4]
        p_hol = np.pad(hol_rep.memory_born_probs, (0, 2))[:4]
        p_swap = swap_rep.nonlocal_born_probs[:4]

        psi_unified = interfere(phases, self.phase_rates, p_mbqc, p_cd, p_zeno, p_hol, p_swap)
        born_dist = np.abs(psi_unified) ** 2
        born_sum = float(np.sum(born_dist))

        invariants = {
            "mbqc_gme_and_exact_gflow": bool(
                mbqc_rep.gme_certified and mbqc_rep.min_branch_fidelity > 1.0 - 1e-12
            ),
            "adiabatic_agp_shortcut": bool(
                cd_rep.cd_ground_fidelity > 0.999999
                and cd_rep.cd_ground_fidelity > cd_rep.bare_ground_fidelity + 0.5
            ),
            "instanton_barrier_tunneling": bool(
                inst_rep.classically_forbidden_energy
                and inst_rep.peak_right_prob_at_half_period > 0.99
            ),
            "zeno_gate_free_and_aze": bool(
                zeno_rep.geodesic_steering_target_fidelity > 1.0 - 1e-12
                and zeno_rep.geodesic_steering_survival > 0.97
                and zeno_rep.aze_acceleration_ratio > 1.5
            ),
            "wilczek_zee_holonomy_and_jitter_invariance": bool(
                hol_rep.dark_subspace_max_energy < 1e-12
                and hol_rep.timing_jitter_invariance_error < 1e-2
                and hol_rep.non_abelian_commutator_norm > 0.05
            ),
            "entanglement_swapping_chsh_tsirelson": bool(
                swap_rep.min_bsm_branch_fidelity > 1.0 - 1e-12
                and swap_rep.swapped_chsh_s > 2.82
                and swap_rep.analytic_closure_error < 1e-12
            ),
            "genesis_autopoietic_born_exact": bool(abs(genesis_born_sum - 1.0) < 1e-12),
            "unified_born_rule_exact": bool(abs(born_sum - 1.0) < 1e-12),
        }

        return PureQuantumGenesisReport(
            mbqc=mbqc_rep,
            counterdiabatic=cd_rep,
            instanton=inst_rep,
            zeno=zeno_rep,
            holonomic=hol_rep,
            swapping_web=swap_rep,
            genesis_born_sum=genesis_born_sum,
            genesis_kcbs_witness=genesis_kcbs,
            genesis_ergotropy=genesis_ergotropy,
            unified_born_distribution=born_dist,
            unified_born_sum=born_sum,
            pure_quantum_invariants_passed=invariants,
            all_invariants_passed=all(invariants.values()),
        )
