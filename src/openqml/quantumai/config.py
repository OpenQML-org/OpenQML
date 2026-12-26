"""Configuration dataclasses for OpenQML Pure-Quantum Intelligence (HQ-QID)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..errors import ValidationError


class QuantumAIError(ValidationError, ValueError):
    """Raised when a pure-quantum AI operation encounters invalid quantum state or config."""


@dataclass(init=False)
class CharacterQuantumState:
    """Encoded character with a compact circuit and optional dense views."""

    char: str
    token_id: int
    position: int
    num_qubits: int
    bloch_vectors: object = ()
    circuit: object = field(default=None, repr=False, compare=False)
    max_memory_mb: float | None = field(default=None, repr=False, compare=False)
    _statevector: np.ndarray | None = field(default=None, repr=False, compare=False, init=False)
    _density_matrix: np.ndarray | None = field(default=None, repr=False, compare=False, init=False)

    def __init__(
        self,
        char,
        token_id,
        position,
        num_qubits,
        statevector=None,
        density_matrix=None,
        bloch_vectors=(),
        *,
        circuit=None,
        max_memory_mb=None,
    ):
        self.char, self.token_id, self.position = char, token_id, position
        self.num_qubits, self.bloch_vectors = num_qubits, bloch_vectors
        self.circuit, self.max_memory_mb = circuit, max_memory_mb
        self._statevector, self._density_matrix = statevector, density_matrix

    def __setstate__(self, state):
        if "statevector" in state:
            state["_statevector"] = state.pop("statevector")
        if "density_matrix" in state:
            state["_density_matrix"] = state.pop("density_matrix")
        self.__dict__.update(state)

    @property
    def statevector(self) -> np.ndarray | None:
        """Materialize and cache the pure state only when it fits the budget."""
        if self._statevector is None and self.circuit is not None:
            from ..compute.kernel import resolve_memory_budget_bytes
            from ..sim.dense import statevector

            budget = resolve_memory_budget_bytes(self.max_memory_mb) / (1 << 20)
            self._statevector = statevector(self.circuit, backend="numpy", max_memory_mb=budget)
        return self._statevector

    @statevector.setter
    def statevector(self, value):
        self._statevector = value
        self._density_matrix = None

    @property
    def density_matrix(self) -> np.ndarray | None:
        """Materialize the density matrix only on explicit access."""
        if self._density_matrix is None and (
            self._statevector is not None or self.circuit is not None
        ):
            from ..compute.kernel import check_qubit_memory_budget
            from .primitives import state_to_density

            check_qubit_memory_budget(
                self.num_qubits,
                exponent_scale=2,
                max_memory_mb=self.max_memory_mb,
                label="Character density matrix",
            )
            self._density_matrix = state_to_density(
                self.statevector, max_memory_mb=self.max_memory_mb
            )
        return self._density_matrix

    @density_matrix.setter
    def density_matrix(self, value):
        self._density_matrix = value

    def expectations(self, observables):
        """Read the circuit snapshot using automatic sparse/dense execution planning."""
        from ..compute.kernel import resolve_memory_budget_bytes
        from ..sim.adaptive import plan_execution

        if self.circuit is None:
            raise QuantumAIError("This character state has no encoding circuit.")
        budget = resolve_memory_budget_bytes(self.max_memory_mb) / (1 << 20)
        return plan_execution(self.circuit, observables, max_memory_mb=budget).evaluate()


@dataclass
class QuantumEncodingConfig:
    """Configuration for pure-quantum character-to-statevector encoding."""

    num_qubits: int
    encoding_layers: int = field(kw_only=True)
    encoding_mode: str = "unitary"
    positional_mode: str = "qrope"
    rope_base: float | None = None
    max_norm: float = 1.0
    max_memory_mb: float | None = field(default=None, kw_only=True)


@dataclass
class DirectCollapseConfig:
    """Configuration for one-shot quantum interference direct collapse (non-autoregressive)."""

    answer_qubits: int
    slot_qubits: int
    interference_rounds: int
    init_scale: float | None = None
    max_memory_mb: float | None = None


@dataclass
class BornDecoderConfig:
    """Configuration for Born-rule / Tight-Frame POVM measurement collapse decoder."""

    readout_layers: int
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    epsilon: float = 1e-12
    max_memory_mb: float | None = None


@dataclass
class BarrenPlateauReport:
    """Diagnostic report for Dynamical Lie Algebra (DLA) & gradient variance."""

    num_qubits: int
    num_samples: int
    small_angle_grad_variance: float
    uniform_random_grad_variance: float
    variance_gain_ratio: float
    estimated_dla_dimension: int | None
    hilbert_space_dim: int
    trainability_status: str
