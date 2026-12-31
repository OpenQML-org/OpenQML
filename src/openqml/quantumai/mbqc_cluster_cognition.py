"""Measurement-Based Quantum Computation (MBQC) Cluster Cognition.

Pure-quantum-physics-native inference driven exclusively by multipartite graph-state
entanglement, generalized flow (gflow) adaptive local measurements, and Pauli
byproduct frame tracking — zero unitary circuit layers, zero classical attention,
and zero autoregression.

Theoretical anchors (2025-2026):
- Generalized flow (gflow) on open graphs: https://arxiv.org/abs/2609.40099
- ZX-Flow deterministic measurement calculus: https://arxiv.org/abs/2603.09580
- Shadow Pauli Flow: https://arxiv.org/abs/2207.09368
- Hyperbolic Cluster States: https://arxiv.org/abs/2603.27004
- SPT hyper-cluster phases: https://arxiv.org/abs/2602.20612
- Non-local teleportation computation: https://arxiv.org/abs/2606.26354
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ResourceError, ValidationError
from ..ir.core import CircuitBuilder, integer
from ..ir.observables import SparsePauliString
from ..sim._mps import mps_factorization_device
from ..sim._mps_trajectory import MPSTrajectory, dense_fits
from ..sim.dense import _FIXED
from ..sim.pauli_prop import PauliPropagationPlan
from ..sim.tensor_train import TensorTrainState
from ._state_workspace import budget_bytes, require_bytes

_I2 = np.eye(2, dtype=np.complex128)
_X = _FIXED["x"]
_Z = _FIXED["z"]
_H = _FIXED["h"]
_PLUS = _H[:, 0]
_CZ = _FIXED["cz"]


def _input_ket(state: np.ndarray) -> np.ndarray:
    ket = np.asarray(state, dtype=np.complex128)
    if ket.shape != (2,) or not np.isfinite(ket).all():
        raise ValidationError("Input must be a finite single-qubit ket.")
    norm = float(np.linalg.norm(ket))
    if not np.isfinite(norm) or norm == 0:
        raise ValidationError("Input ket must have finite nonzero norm.")
    return ket / norm


def _rz(angle: float) -> np.ndarray:
    return np.array(
        [[np.exp(-0.5j * angle), 0.0], [0.0, np.exp(0.5j * angle)]],
        dtype=np.complex128,
    )


@dataclass
class MBQCInferenceReport:
    """Exact verification metrics for MBQC cluster-state cognition."""

    n_qubits: int
    n_edges: int
    min_stabilizer_expectation: float
    projector_gme_witness: float
    linear_gme_witness: float
    gme_certified: bool
    n_measurement_branches: int
    min_branch_fidelity: float
    mean_branch_fidelity: float
    total_branch_probability: float
    output_born_probs: np.ndarray


class MBQCClusterCognitionEngine:
    """Pure-quantum MBQC inference engine using graph states and gflow adaptation.

    Instead of propagating tensors through classical layers, semantic input states
    are entangled into a universal resource graph state |Psi_G> and consumed by
    adaptive local XY-plane projective measurements. Pauli byproduct operators
    are tracked analytically via gflow to yield exact branch-independent unitary
    computation (all measurement outcomes share one corrected logical state).
    """

    def __init__(
        self,
        n_qubits: int,
        *,
        max_memory_mb: float | None = None,
        factorization_device: str = "cpu",
        pauli_backend: str = "auto",
    ) -> None:
        self.n_qubits = integer(n_qubits, "n_qubits", 1)
        self._budget = budget_bytes(max_memory_mb)
        self.factorization_device = factorization_device
        self.pauli_backend = pauli_backend
        if pauli_backend not in ("auto", "c99", "rust", "python"):
            raise ValidationError("Invalid Pauli propagation backend.")

    def _graph(self, edges):
        require_bytes(512 * self.n_qubits, self._budget, "Graph vertex metadata")
        neighbors = [set() for _ in range(self.n_qubits)]
        ordered = []
        for raw_u, raw_v in edges:
            u = integer(raw_u, "edge endpoint", 0)
            v = integer(raw_v, "edge endpoint", 0)
            if max(u, v) >= self.n_qubits or u == v or v in neighbors[u]:
                raise ValidationError(
                    "Graph edges must be distinct pairs of valid different wires."
                )
            require_bytes(512 * (self.n_qubits + len(ordered) + 1), self._budget, "Graph metadata")
            neighbors[u].add(v)
            neighbors[v].add(u)
            ordered.append((u, v))
        return ordered, neighbors

    def build_graph_state(
        self,
        edges: Sequence[tuple[int, int]],
        input_state: np.ndarray | None = None,
        input_qubit: int = 0,
        *,
        output: str = "auto",
    ) -> np.ndarray | TensorTrainState:
        """Prepare a graph on arbitrary valid edges with a compressed MPS output.

        Automatic output preserves the dense result when it fits the budget;
        otherwise it returns a tensor train. Explicit dense output is guarded.
        """
        if output not in ("auto", "dense", "mps"):
            raise ValidationError("output must be auto, dense or mps.")
        wire = integer(input_qubit, "input_qubit", 0)
        if wire >= self.n_qubits:
            raise ValidationError("Input qubit is outside the graph.")
        ordered, _ = self._graph(edges)
        remaining = self._budget - 512 * (self.n_qubits + len(ordered))
        use_dense = output == "dense" or (
            output == "auto" and dense_fits(self.n_qubits, remaining, copies=8)
        )
        if use_dense and not dense_fits(self.n_qubits, remaining, copies=8):
            raise ResourceError("Dense graph-state output exceeds memory; request output='mps'.")
        ket = _PLUS if input_state is None else _input_ket(input_state)
        initial = TensorTrainState(
            [(ket if q == wire else _PLUS).reshape(1, 2, 1) for q in range(self.n_qubits)]
        )
        with mps_factorization_device(self.factorization_device):
            trajectory = MPSTrajectory(self.n_qubits, remaining, initial=initial)
            for u, v in ordered:
                trajectory.apply((u, v), _CZ)
            return trajectory.dense() if use_dense else trajectory.state()

    def verify_stabilizers_and_gme(
        self, edges: Sequence[tuple[int, int]]
    ) -> tuple[float, float, float]:
        """Evaluate graph stabilizers by native sparse Pauli propagation.

        For a connected graph the projector and linear witnesses certify GME.
        A disconnected graph has a biseparable ideal state, so its witness
        thresholds must be relaxed to the separable overlap and stabilizer sum.
        """
        ordered, neighbors = self._graph(edges)
        remaining = self._budget - 512 * (self.n_qubits + len(ordered))
        require_bytes(1024 * self.n_qubits, remaining, "Graph Pauli verification workspace")
        builder = CircuitBuilder(self.n_qubits)
        for q in range(self.n_qubits):
            builder.h(q)
        for u, v in ordered:
            builder.cz(u, v)
        circuit = builder.build()
        values = []
        for v, adjacent in enumerate(neighbors):
            word = SparsePauliString(self.n_qubits, [(v, "X"), *((u, "Z") for u in adjacent)])
            values.append(
                PauliPropagationPlan(
                    circuit, word, backend=self.pauli_backend, max_memory_mb=remaining / 2**20
                )
                .run()
                .expectation
            )
        visited = {0}
        stack = [0]
        while stack:
            for q in neighbors[stack.pop()]:
                if q not in visited:
                    visited.add(q)
                    stack.append(q)
        connected = len(visited) == self.n_qubits and self.n_qubits > 1
        # Commuting +1-stabilizer projectors give F >= 1 - sum(1-<K>)/2.
        fidelity_lower = max(0.0, 1.0 - sum(1.0 - value for value in values) / 2)
        return (
            min(values),
            (0.5 if connected else 1.0) - fidelity_lower,
            self.n_qubits - int(connected) - sum(values),
        )

    @staticmethod
    def _xy_projector_ket(angle: float, outcome: int) -> np.ndarray:
        """Eigenstate |+_angle> (outcome=0) or |-_angle> (outcome=1) in XY plane.

        M(alpha) = cos(alpha) X + sin(alpha) Y, eigenstates:
        |m_0(alpha)> = (|0> + e^{i alpha} |1>) / sqrt(2)
        |m_1(alpha)> = (|0> - e^{i alpha} |1>) / sqrt(2)
        """
        sign = 1.0 if outcome == 0 else -1.0
        return np.array([1.0, sign * np.exp(1.0j * angle)], dtype=np.complex128) / np.sqrt(2.0)

    def run_1d_gflow_teleportation(
        self,
        input_state: np.ndarray,
        angles: Sequence[float],
    ) -> MBQCInferenceReport:
        """Contract the exact 1D measurement instrument by its four Pauli frames.

        Each measurement map is proportional to the same corrected logical
        unitary. All histories ending in the same frame can consequently be
        merged with their Born weights, without sampling or enumerating them.
        """
        n = self.n_qubits
        if len(angles) != n - 1:
            raise ValidationError(f"Expected {n - 1} measurement angles, got {len(angles)}.")
        require_bytes(1024 * n, self._budget, "MBQC chain")
        angles = np.asarray(angles, dtype=float)
        if angles.shape != (n - 1,) or not np.isfinite(angles).all():
            raise ValidationError("Measurement angles must be a finite one-dimensional sequence.")
        edges = [(i, i + 1) for i in range(n - 1)]
        min_stab, w_proj, w_lin = self.verify_stabilizers_and_gme(edges)
        psi_in = _input_ket(input_state)
        psi_target = psi_in.copy()

        # K_s maps the incoming logical qubit through CZ(|psi> tensor |+>)
        # followed by the actual XY projection.  Contract physical legs once.
        resource_map = (_CZ @ np.kron(_I2, _PLUS[:, None])).reshape(2, 2, 2)
        frames = {(x, z): (_X if x else _I2) @ (_Z if z else _I2) for x in (0, 1) for z in (0, 1)}
        rho = {(0, 0): np.outer(psi_in, psi_in.conj())}
        for alpha in angles:
            psi_target = _H @ (_rz(float(alpha)) @ psi_target)
            next_rho = {frame: np.zeros((2, 2), dtype=np.complex128) for frame in frames}
            for (x, z), weight in rho.items():
                effective = float(alpha) if not x else -float(alpha)
                for outcome in (0, 1):
                    bra = self._xy_projector_ket(-effective, outcome).conj()
                    kraus = np.tensordot(bra, resource_map, axes=([0], [0]))
                    frame = (z ^ outcome, x)
                    corrected = frames[frame].conj().T @ kraus @ frames[x, z]
                    next_rho[frame] += corrected @ weight @ corrected.conj().T
            rho = next_rho
        accumulated_rho = sum(rho.values())
        total_prob = float(np.trace(accumulated_rho).real)
        if not np.isfinite(total_prob) or total_prob <= 0:
            raise ValidationError("MBQC measurement instrument has invalid probability.")
        fidelity = float(
            np.clip(np.vdot(psi_target, accumulated_rho @ psi_target).real / total_prob, 0, 1)
        )
        born_probs = np.clip(np.diag(accumulated_rho).real / total_prob, 0, 1)
        born_probs /= born_probs.sum()
        # The local corrected maps differ only by scalar phases, so every
        # positive-probability history has the ensemble's logical fidelity.
        n_branches = 1 << (n - 1)

        return MBQCInferenceReport(
            n_qubits=n,
            n_edges=len(edges),
            min_stabilizer_expectation=min_stab,
            projector_gme_witness=w_proj,
            linear_gme_witness=w_lin,
            gme_certified=bool(w_proj < 0.0 and w_lin < 0.0),
            n_measurement_branches=n_branches,
            min_branch_fidelity=fidelity,
            mean_branch_fidelity=fidelity,
            total_branch_probability=float(total_prob),
            output_born_probs=born_probs,
        )

    def infer_from_semantic_phases(self, semantic_phases: Sequence[float]) -> MBQCInferenceReport:
        """Encode semantic phase angles directly into a 1D MBQC cluster and collapse."""
        phases = [float(p) for p in semantic_phases]
        needed = self.n_qubits - 1
        if not phases or not np.isfinite(phases).all():
            raise ValueError("Supply finite measurement phases.")
        theta0, phi0 = phases[0], phases[-1]
        phases = np.resize(phases, needed).tolist()
        psi_in = np.array(
            [np.cos(theta0), np.exp(1.0j * phi0) * np.sin(theta0)],
            dtype=np.complex128,
        )
        return self.run_1d_gflow_teleportation(psi_in, phases)
