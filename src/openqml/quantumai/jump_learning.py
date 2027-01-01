"""Dissipative state-weight learning with resettable label environments."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import NumericalError, ValidationError
from ..ir.core import Circuit, integer
from ..ir.parameters import real
from ..sim._mps import _validate_factorization_device
from ..sim.dense import _numpy_gate_matrix
from ..sim.tensor_train import TensorTrainState
from ._state_workspace import budget_bytes, require_bytes, state_bytes
from .lpdo import LPDOState


@dataclass(frozen=True, slots=True)
class QuantumJumpReport:
    """Committed update count and local purification truncation diagnostics."""

    updates: int
    discarded_weight: float
    max_step_discarded_weight: float
    memory_bytes: int


class QuantumJumpLearner:
    """Learn a mixed quantum weight by data-dependent local CPTP updates.

    For a fixed encoder U(x), encode the current weight, damp each label
    qubit toward its target bit, and apply the encoder adjoint. There is no
    sampled jump, gradient, postselection, or measurement during learning.
    The finite-depth LPDO simulation is exact for the retained purification;
    a rank cap or discarded-weight tolerance may introduce approximation.

    Labels are integers in the computational basis of the ordered label
    wires, with the first wire most significant. The caller supplies a
    bound unitary Circuit per input, or an encoder producing such circuits.
    Multibit updates use local label damping, not a global rank-one reset.
    No universal stationary-state or convergence guarantee is assumed.
    """

    def __init__(
        self,
        num_qubits: int,
        label_wires: Sequence[int],
        *,
        jump_probability: float,
        encoder: Callable[[Any], Circuit] | None = None,
        initial_state: TensorTrainState | LPDOState | None = None,
        chi_max: int | None = None,
        kappa_max: int | None = None,
        max_discarded_weight: float | None = None,
        max_memory_mb: float | None = None,
        factorization_device: str = "cpu",
    ) -> None:
        self.num_qubits = integer(num_qubits, "num_qubits", 1)
        wires = tuple(integer(q, "label wire", 0) for q in label_wires)
        if not wires or len(set(wires)) != len(wires) or max(wires) >= self.num_qubits:
            raise ValidationError("Label wires must be distinct and within the qubit register.")
        self.label_wires = wires
        gamma = real(jump_probability)
        if not 0 <= gamma <= 1:
            raise ValidationError("jump_probability must be in [0, 1].")
        self.jump_probability = gamma
        if encoder is not None and not callable(encoder):
            raise ValidationError("encoder must be callable.")
        self._encoder = encoder
        self._budget = budget_bytes(max_memory_mb)
        options = dict(
            chi_max=chi_max,
            kappa_max=kappa_max,
            max_discarded_weight=max_discarded_weight,
            max_memory_mb=max_memory_mb,
            factorization_device=_validate_factorization_device(factorization_device),
        )
        if initial_state is None:
            self._state = LPDOState(self.num_qubits, **options)
        elif isinstance(initial_state, LPDOState):
            if initial_state.num_qubits != self.num_qubits:
                raise ValidationError("Initial mixed weight must match the qubit register.")
            resident = state_bytes(initial_state.tensors)
            require_bytes(
                2 * resident + 1024 * self.num_qubits, self._budget, "Initial jump weight"
            )
            state = LPDOState(self.num_qubits, **options)
            if any(
                (state.chi_max is not None and max(a.shape[0], a.shape[-1]) > state.chi_max)
                or (state.kappa_max is not None and a.shape[2] > state.kappa_max)
                for a in initial_state.tensors
            ):
                raise ValidationError("Initial mixed weight exceeds the requested rank caps.")
            state.tensors = [a.copy() for a in initial_state.tensors]
            state._center = initial_state._center
            state.discarded_weight = initial_state.discarded_weight
            state.max_step_discarded_weight = initial_state.max_step_discarded_weight
            state._budget = self._budget - resident
            trace = state.trace()
            if not math.isclose(trace, 1.0, rel_tol=0, abs_tol=1e-8):
                raise ValidationError("Initial mixed weight must have unit trace.")
            state._budget = self._budget
            self._state = state
        else:
            if (
                not isinstance(initial_state, TensorTrainState)
                or initial_state.n_sites != self.num_qubits
            ):
                raise ValidationError("Initial state must be a matching qubit tensor train.")
            self._state = LPDOState.from_mps(initial_state, **options)
        self._updates = 0

    def _encode(self, value):
        circuit = value if self._encoder is None else self._encoder(value)
        if (
            not isinstance(circuit, Circuit)
            or circuit.num_qubits != self.num_qubits
            or circuit.has_effects
            or circuit.parameters
        ):
            raise ValidationError("The jump encoder must produce a bound unitary circuit.")
        return circuit

    def _label_bits(self, label):
        label = integer(label, "label", 0)
        if label.bit_length() > len(self.label_wires):
            raise ValidationError("Label does not fit the declared label register.")
        return tuple((label >> q) & 1 for q in range(len(self.label_wires) - 1, -1, -1))

    def _fork(self, circuit):
        # Hold the previous weight until the entire reversible/dissipative
        # update succeeds. Reserve it and the encoder tape in the same budget.
        resident = state_bytes(self._state.tensors)
        available = self._budget - resident - 512 * len(circuit.operations)
        require_bytes(resident, available, "Quantum jump state workspace")
        state = copy.copy(self._state)
        state.tensors = list(self._state.tensors)
        state._budget = available
        return state

    @staticmethod
    def _apply_encoder(state, circuit, *, adjoint=False):
        operations = reversed(circuit.operations) if adjoint else circuit.operations
        for op in operations:
            if op.name in ("barrier", "id"):
                continue
            dim = 1 << len(op.qubits)
            state._admit(state.tensors, 128 * dim * dim)
            params = tuple(real(p.evaluate({})) for p in op.params)
            matrix = _numpy_gate_matrix(op.name, params, op.matrix)
            state.apply_unitary(op.qubits, matrix.conj().T if adjoint else matrix)

    def _label_channel(self, bit):
        gamma = self.jump_probability
        a, b = math.sqrt(1 - gamma), math.sqrt(gamma)
        if bit == 0:
            return np.array([[[1, 0], [0, a]], [[0, b], [0, 0]]], dtype=complex)
        return np.array([[[a, 0], [0, 1]], [[0, 0], [b, 0]]], dtype=complex)

    def report(self) -> QuantumJumpReport:
        """Inspect simulation diagnostics without reading out the quantum weight."""
        return QuantumJumpReport(
            updates=self._updates,
            discarded_weight=self._state.discarded_weight,
            max_step_discarded_weight=self._state.max_step_discarded_weight,
            memory_bytes=self._state.memory_bytes(),
        )

    @property
    def weight_state(self) -> LPDOState:
        """Return an independent snapshot of the learned quantum weight."""
        require_bytes(2 * state_bytes(self._state.tensors), self._budget, "Jump weight snapshot")
        state = copy.copy(self._state)
        state.tensors = [a.copy() for a in self._state.tensors]
        return state

    def train_step(self, value, label: int) -> QuantumJumpReport:
        """Apply one unconditional update, committing only after successful evolution."""
        circuit = self._encode(value)
        bits = self._label_bits(label)
        if self.jump_probability:
            state = self._fork(circuit)
            self._apply_encoder(state, circuit)
            for wire, bit in zip(self.label_wires, bits, strict=True):
                state.apply_kraus((wire,), self._label_channel(bit))
            self._apply_encoder(state, circuit, adjoint=True)
            state._budget = self._budget
            self._state = state
        self._updates += 1
        return self.report()

    def fit(self, records: Iterable[tuple[object, int]]) -> QuantumJumpReport:
        """Consume a stream of (input, label) records once, without retaining data."""
        for value, label in records:
            self.train_step(value, label)
        return self.report()

    def probability(self, value, label: int) -> float:
        """Evaluate a single Born outcome on a temporary encoded weight."""
        bits = self._label_bits(label)
        circuit = self._encode(value)
        state = self._fork(circuit)
        self._apply_encoder(state, circuit)
        return state.marginal_probability(self.label_wires, bits)

    def predict_proba(self, value) -> np.ndarray:
        """Return joint label probabilities in basis order, without a dense density."""
        circuit = self._encode(value)
        state = self._fork(circuit)
        self._apply_encoder(state, circuit)
        probabilities = state.marginal_probabilities(self.label_wires)
        total = float(probabilities.sum())
        if not math.isfinite(total) or not math.isclose(total, 1.0, abs_tol=1e-8):
            raise NumericalError("The quantum jump readout has invalid total probability.")
        return probabilities / total

    def predict(self, value) -> int:
        """Return the most probable label without changing the learned weight."""
        return int(np.argmax(self.predict_proba(value)))

    def sample(self, value, *, seed: int | None = None) -> int:
        """Sample one joint Born label from a fresh encoded weight."""
        circuit = self._encode(value)
        state = self._fork(circuit)
        self._apply_encoder(state, circuit)
        bits = state.sample_marginal(self.label_wires, rng=np.random.default_rng(seed))
        label = 0
        for bit in bits:
            label = (label << 1) | bit
        return label

    def update_circuit(self, value, label: int) -> Circuit:
        """Export a measurement-free dilation with one reused resettable ancilla.

        The returned circuit operates on an already prepared model register
        followed by one environment wire. It resets that wire before its
        first use and after each local interaction.
        """
        circuit = self._encode(value)
        bits = self._label_bits(label)
        env = self.num_qubits
        require_bytes(
            1024 * (len(circuit.operations) + 5 * len(bits)),
            self._budget,
            "Quantum jump update circuit",
        )
        result = Circuit(self.num_qubits + 1)
        if not self.jump_probability:
            return result
        result = result.extend(circuit.operations).reset(env)
        angle = 2 * math.asin(math.sqrt(self.jump_probability))
        for wire, bit in zip(self.label_wires, bits, strict=True):
            if bit:
                result = result.x(wire)
            result = result.cry(angle, wire, env).cx(env, wire)
            if bit:
                result = result.x(wire)
            result = result.reset(env)
        return result.extend(circuit.inverse().operations)


__all__ = ["QuantumJumpLearner", "QuantumJumpReport"]
