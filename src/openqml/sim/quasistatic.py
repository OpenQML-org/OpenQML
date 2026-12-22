"""Sparse, temporally correlated Pauli-Lindblad noise and history-level PEC."""

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ..compute.kernel import check_qubit_memory_budget
from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit, Operation, integer
from ..ir.parameters import real
from .density import density_matrix

_PAULIS = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], complex),
    "Y": np.array([[0, -1j], [1j, 0]], complex),
    "Z": np.diag([1, -1]).astype(complex),
}


@dataclass(frozen=True)
class PauliFluctuator:
    """Independent binary source on one wire or one coupling.

    rates are nonnegative (Pauli word, Lindblad rate per matching gate)
    pairs. probability=1 is an always-active Markovian source.
    """

    wires: tuple[int, ...]
    rates: tuple[tuple[str, float], ...]
    probability: float

    def __post_init__(self):
        wires = tuple(integer(q, "wire") for q in self.wires)
        if len(wires) not in (1, 2) or len(set(wires)) != len(wires):
            raise ValidationError("Fluctuators require one or two distinct wires.")
        prob = real(self.probability)
        if not 0 <= prob <= 1:
            raise ValidationError("Activation probability must be in [0, 1].")
        rates = []
        seen = set()
        for word, rate in self.rates:
            r = real(rate)
            if (
                not isinstance(word, str)
                or len(word) != len(wires)
                or any(ch not in _PAULIS for ch in word)
                or set(word) == {"I"}
                or word in seen
                or r < 0
            ):
                raise ValidationError("Use distinct nonidentity Pauli words and nonnegative rates.")
            seen.add(word)
            if r:
                rates.append((word, r))
        object.__setattr__(self, "wires", wires)
        object.__setattr__(self, "rates", tuple(rates))
        object.__setattr__(self, "probability", prob)


def _flip_probability(rate):
    return -0.5 * math.expm1(-2 * rate)


def _channel(wires, word, rate):
    p = _flip_probability(rate)
    if len(wires) == 1 and word in ("X", "Z"):
        return Operation("bit_flip" if word == "X" else "phase_flip", wires, (p,))
    matrix = _PAULIS[word[0]]
    if len(wires) == 2:
        matrix = np.kron(matrix, _PAULIS[word[1]])
    identity = np.eye(matrix.shape[0], dtype=complex)
    return Operation("kraus", wires, kraus=(math.sqrt(1 - p) * identity, math.sqrt(p) * matrix))


@dataclass(frozen=True)
class QuasistaticPECResult:
    value: float
    std_error: float
    unmitigated_value: float
    sampling_overhead: float
    samples: int


class QuasistaticPauliModel:
    """Pauli noise conditioned on independent source states fixed for a whole shot.

    A source acts after each original unitary gate containing all its wires.
    It does not act on virtual PEC corrections. This is an explicitly gate-local
    model, rather than a hardware layer scheduler or a general process tensor.
    """

    def __init__(
        self, sources, *, max_memory_mb=256, max_configurations=256, max_operations=100_000
    ):
        self.sources = tuple(sources)
        if any(not isinstance(s, PauliFluctuator) for s in self.sources):
            raise ValidationError("Expected PauliFluctuator sources.")
        if len(set(self.sources)) != len(self.sources):
            raise ValidationError("Duplicate indistinguishable noise sources are not supported.")
        self.max_memory_mb = max_memory_mb
        self.max_configurations = integer(max_configurations, "max_configurations", 1)
        self.max_operations = integer(max_operations, "max_operations", 1)
        # Build a sparse wire-to-source index. An edge is indexed at its first wire.
        index = {}
        for source in self.sources:
            if source.probability and source.rates:
                index.setdefault(source.wires[0], []).append(source)
        self._index = index
        self._channels = {
            source: tuple(_channel(source.wires, word, rate) for word, rate in source.rates)
            for group in index.values()
            for source in group
        }

    def _schedule(self, circuit):
        if not isinstance(circuit, Circuit) or circuit.has_effects or circuit.parameters:
            raise ValidationError("Quasistatic execution requires a bound unitary Circuit.")
        if any(max(s.wires) >= circuit.num_qubits for s in self.sources):
            raise ValidationError("Fluctuator wire exceeds circuit width.")
        virtual = getattr(circuit, "_pec_virtual_op_indices", ())
        schedule = []
        size = len(circuit.operations)
        for i, op in enumerate(circuit.operations):
            active = []
            if i not in virtual and op.name not in {"id", "barrier"}:
                for q in op.qubits:
                    for source in self._index.get(q, ()):
                        if all(w in op.qubits for w in source.wires):
                            active.append(source)
                            size += (1 + len(source.wires)) * len(source.rates)
            if size > self.max_operations:
                raise ResourceError("Noise insertion exceeds the operation budget.")
            schedule.append(tuple(active))
        return tuple(schedule)

    def _conditional(self, circuit, schedule, active):
        operations = []
        for op, sources in zip(circuit.operations, schedule, strict=True):
            operations.append(op)
            for s in sources:
                if active[s]:
                    operations.extend(self._channels[s])
        return Circuit(
            circuit.num_qubits, operations=tuple(operations), global_phase=circuit.global_phase
        )

    def density(self, circuit, *, samples=None, seed=None, backend="auto", like=None):
        """Exact configuration mixture or seeded Monte Carlo over source states."""
        schedule = self._schedule(circuit)
        sources = tuple(dict.fromkeys(s for step in schedule for s in step))
        uncertain = tuple(s for s in sources if s.probability < 1)
        certain = {s: True for s in sources if s.probability == 1}
        # Reserve extra state-sized buffers for the weighted accumulator.
        check_qubit_memory_budget(
            circuit.num_qubits, exponent_scale=2, copies=6, max_memory_mb=self.max_memory_mb
        )
        if samples is None:
            if len(uncertain) >= self.max_configurations.bit_length():
                raise ResourceError("Too many latent configurations; request Monte Carlo samples.")
            count = 1 << len(uncertain)
            if count > self.max_configurations:
                raise ResourceError("Too many latent configurations; request Monte Carlo samples.")
            states = itertools.product((False, True), repeat=len(uncertain))
        else:
            count = integer(samples, "samples", 1)
            if count > self.max_configurations:
                raise ResourceError("Sample count exceeds max_configurations.")
            rng = np.random.default_rng(seed)
            states = (tuple(rng.random() < s.probability for s in uncertain) for _ in range(count))
        result = None
        for bits in states:
            active = {**certain, **dict(zip(uncertain, bits, strict=True))}
            weight = (
                math.prod(
                    s.probability if bit else 1 - s.probability
                    for s, bit in zip(uncertain, bits, strict=True)
                )
                if samples is None
                else 1 / count
            )
            if not weight:
                continue
            rho = density_matrix(
                self._conditional(circuit, schedule, active),
                max_memory_mb=self.max_memory_mb,
                backend=backend,
                like=like,
            )
            if result is None:
                result = rho * weight
            else:
                result += rho * weight
        return result

    @staticmethod
    def _gamma(schedule, max_overhead):
        counts = {}
        for step in schedule:
            for source in step:
                counts[source] = counts.get(source, 0) + 1
        log_gamma = 0.0
        cap = real(max_overhead)
        if cap < 1:
            raise ValidationError("max_overhead must be at least one.")
        for source, count in counts.items():
            p = source.probability
            if p == 1:
                log_gamma += 2 * count * sum(rate for _, rate in source.rates)
            elif p < 0.5:
                log_gamma -= math.log1p(-2 * p)
            else:
                raise ResourceError("Neumann history inversion requires activation below 1/2.")
        if 2 * log_gamma > math.log(cap):
            raise ResourceError("PEC variance overhead exceeds max_overhead.")
        return math.exp(log_gamma), tuple(counts)

    @staticmethod
    def _correction(circuit, schedule, sources, gamma, rng):
        # Geometric Neumann order shared by every step of each fluctuator.
        orders = {
            s: int(rng.geometric(1 - s.probability / (1 - s.probability))) - 1
            for s in sources
            if s.probability < 1
        }
        sign = -1 if sum(orders.values()) % 2 else 1
        operations, virtual = [], set()
        for op, step in zip(circuit.operations, schedule, strict=True):
            operations.append(op)
            for s in step:
                order = orders.get(s, 1)
                for word, rate in s.rates:
                    # j-fold convolution of a Pauli-Lindblad factor is the
                    # same factor at j*rate, so no loop over Neumann order.
                    if rng.random() < _flip_probability(order * rate):
                        if s.probability == 1:
                            sign = -sign
                        for q, ch in zip(s.wires, word, strict=True):
                            if ch != "I":
                                virtual.add(len(operations))
                                operations.append(Operation(ch.lower(), (q,)))
        corrected = Circuit(
            circuit.num_qubits, operations=tuple(operations), global_phase=circuit.global_phase
        )
        object.__setattr__(corrected, "_pec_virtual_op_indices", frozenset(virtual))
        return corrected, sign * gamma

    def sample_pec(self, circuit, *, seed=None, max_overhead=100.0):
        """Draw a correction circuit and signed importance weight."""
        if getattr(circuit, "_pec_virtual_op_indices", ()):
            raise ValidationError("PEC requires an uncorrected circuit.")
        schedule = self._schedule(circuit)
        gamma, sources = self._gamma(schedule, max_overhead)
        return self._correction(circuit, schedule, sources, gamma, np.random.default_rng(seed))

    def mitigate_expectation(
        self, circuit, observable, *, samples=256, seed=None, max_overhead=100.0
    ):
        """History PEC with exact conditional-density readout, not hardware shots."""
        from ..ir.observables import Hamiltonian, PauliString
        from .error_mitigation import _compile_pauli_observable, _eval_compiled_pauli_trace

        count = integer(samples, "samples", 2)
        if count > self.max_configurations:
            raise ResourceError("PEC samples exceed max_configurations.")
        if getattr(circuit, "_pec_virtual_op_indices", ()):
            raise ValidationError("PEC requires an uncorrected circuit.")
        schedule = self._schedule(circuit)
        gamma, sources = self._gamma(schedule, max_overhead)
        rng = np.random.default_rng(seed)
        check_qubit_memory_budget(
            circuit.num_qubits, exponent_scale=2, copies=6, max_memory_mb=self.max_memory_mb
        )
        if not isinstance(observable, (PauliString, Hamiltonian)):
            raise ValidationError("PEC readout requires a PauliString or Hamiltonian.")
        terms = (observable,) if isinstance(observable, PauliString) else observable.terms
        if any(len(term.paulis) != circuit.num_qubits for term in terms):
            raise ValidationError("Observable width must match the circuit.")
        compiled = _compile_pauli_observable(observable, circuit.num_qubits)
        baseline = _eval_compiled_pauli_trace(self.density(circuit), compiled)
        values = np.empty(count)
        for i in range(count):
            corrected, weight = self._correction(circuit, schedule, sources, gamma, rng)
            values[i] = weight * _eval_compiled_pauli_trace(self.density(corrected), compiled)
        return QuasistaticPECResult(
            float(values.mean()),
            float(values.std(ddof=1) / math.sqrt(count)),
            float(baseline),
            gamma * gamma,
            count,
        )
