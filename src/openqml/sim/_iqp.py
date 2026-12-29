"""Exact Walsh evaluation of circuits with a diagonal phase polynomial."""

import math
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..ir.observables import Hamiltonian, PauliString, _pauli_sites, _pauli_terms
from ..ir.parameters import real

_PHASE_ANGLES = {
    "z": math.pi,
    "s": math.pi / 2,
    "sdg": -math.pi / 2,
    "t": math.pi / 4,
    "tdg": -math.pi / 4,
    "cz": math.pi,
}
_PHASE_GATES = _PHASE_ANGLES.keys() | {"rz", "rzz", "p", "u1", "cp", "crz"}
_H_CONJUGATE = {"X": "Z", "Z": "X", "Y": "Y"}
_BYTES_PER_AMPLITUDE = 64  # Phase buffers, Walsh workspace, and Pauli readout scratch.


def _workspace_bytes(width):
    return _BYTES_PER_AMPLITUDE << width


@dataclass(frozen=True)
class _PhasePolynomial:
    # Each wire's bit is in little-endian Walsh order. Circuit readouts use the
    # reverse order when constructing a compact Pauli word.
    bits: dict[int, int]
    unpaired_hadamards: frozenset[int]
    terms: dict[int, float]
    linear_rows: tuple[int, ...] = ()
    inverse_rows: tuple[int, ...] = ()

    @property
    def width(self):
        return len(self.bits)

    @cached_property
    def _rank_data(self):
        # Keep independent reduced rows and encode each original parity in that basis.
        basis, weights = {}, defaultdict(float)
        for mask, angle in self.terms.items():
            row, coordinate = mask, 0
            while row:
                pivot = row.bit_length() - 1
                entry = basis.get(pivot)
                if entry is None:
                    bit = 1 << len(basis)
                    basis[pivot] = (row, bit)
                    coordinate ^= bit
                    break
                vector, bit = entry
                row ^= vector
                coordinate ^= bit
            weights[coordinate] += angle
        return basis, dict(weights)

    @property
    def rank(self):
        return len(self._rank_data[0])

    def _coordinate(self, mask):
        basis = self._rank_data[0]
        code = 0
        while mask:
            entry = basis.get(mask.bit_length() - 1)
            if entry is None:
                return None
            row, bit = entry
            mask ^= row
            code ^= bit
        return code

    def metadata_bytes(self, term_count):
        words = max(1, (self.width + 63) // 64)
        entries = self.width + len(self.unpaired_hadamards) + len(self.terms) + self.rank
        return (entries + term_count + 1) * (256 + 32 * words)

    def state(self):
        from ._rust import iqp_phases
        from .sparse_pauli import _fwht_inplace

        phases = np.zeros(1 << self.width, dtype=np.float64)
        for mask, angle in self.terms.items():
            phases[mask] = angle
        _fwht_inplace(phases, 0)
        state, workers = iqp_phases(phases)
        if state is None:
            state = np.empty(phases.size, dtype=np.complex128)
            np.cos(phases, out=state.real)
            np.negative(phases, out=phases)
            np.sin(phases, out=state.imag)
        del phases
        # The initial uniform amplitudes and the final Hadamards each
        # contribute 1/sqrt(dim). This is the hypothetical full H readout.
        return _fwht_inplace(state, 2), workers

    def _compact_masks(self, observable):
        for term in _pauli_terms(observable):
            coefficient = term.coefficient
            x = z = 0
            for wire, axis in _pauli_sites(term):
                if wire in self.unpaired_hadamards:
                    axis = _H_CONJUGATE[axis]
                    if axis == "Y":
                        coefficient = -coefficient
                bit = self.bits.get(wire)
                if bit is not None:
                    if axis != "Z":
                        x |= 1 << bit
                    if axis != "X":
                        z |= 1 << bit
                elif axis != "Z":
                    # Outside the diagonal layer, the frame is |0>, or |+>
                    # if this wire had a single H (already conjugated above).
                    coefficient = 0.0
                    break
            if self.linear_rows and coefficient:
                # An output permutation y=A*x becomes A^(-T) across the final
                # Hadamards. Pull X and Z masks back through it independently.
                in_x = 0
                for i, row in enumerate(self.linear_rows):
                    if x & (1 << i):
                        in_x ^= row
                in_z = sum(
                    ((row & z).bit_count() & 1) << i for i, row in enumerate(self.inverse_rows)
                )
                if ((x & z).bit_count() - (in_x & in_z).bit_count()) % 4 == 2:
                    coefficient = -coefficient
                x, z = in_x, in_z
            yield x, z, coefficient

    def _compact_observable(self, observable):
        terms = []
        for x, z, coefficient in self._compact_masks(observable):
            word = "".join(
                "IXZY"[((x >> bit) & 1) | (((z >> bit) & 1) << 1)]
                for bit in reversed(range(self.width))
            )
            terms.append(PauliString(word, coefficient))
        return terms[0] if len(terms) == 1 else Hamiltonian(tuple(terms))

    def _rank_readouts(self, observables):
        """Evaluate Pauli correlations in the independent parity coordinates."""
        from ._rust import iqp_phases
        from .sparse_pauli import _fwht_inplace

        basis, weights = self._rank_data
        size = 1 << self.rank
        phases = np.zeros(size, dtype=np.float64)
        for mask, angle in weights.items():
            phases[mask] = angle
        _fwht_inplace(phases, 0)
        indices = np.arange(size, dtype=np.intp)
        cache, workers, values = {}, 0, []
        for observable in observables:
            result = 0.0
            for x, z, coefficient in self._compact_masks(observable):
                if not coefficient:
                    continue
                coordinate = self._coordinate(x)
                if coordinate is None:
                    # Summing over the kernel of the parity map cancels this character.
                    continue
                shift = sum(bit for row, bit in basis.values() if (row & z).bit_count() & 1)
                parity = (x & z).bit_count() % 4
                key = coordinate, shift, parity
                if key not in cache:
                    # After final H, X and Z swap. The phase difference
                    # is evaluated over the quotient of the binary input space.
                    angles = phases - phases[indices ^ shift]
                    vector, used = iqp_phases(angles)
                    if vector is None:
                        vector = np.exp(-1j * angles)
                    workers = max(workers, used)
                    _fwht_inplace(vector, 2)
                    cache[key] = float(((-1j) ** parity * vector[coordinate]).real)
                    del angles, vector
                result += coefficient * cache[key]
            values.append(float(result))
        return tuple(values), workers

    def readouts(self, observables):
        from .dense import _expectations_from_state, _TensorOps

        if self.rank < self.width:
            return self._rank_readouts(observables)
        compact = tuple(self._compact_observable(observable) for observable in observables)
        state, workers = self.state()
        values = _expectations_from_state(state, compact, self.width, _TensorOps("numpy"))
        return tuple(map(float, values)), workers


def _principal_angle(angle):
    # Reduce large angles before summing different polynomial terms. Using
    # sin/cos here preserves their phase even for angles far outside one turn.
    if abs(angle) > math.pi:
        return math.atan2(math.sin(angle), math.cos(angle))
    return angle


def _invert_binary_rows(rows):
    """Row-reduce an invertible binary transform using packed integer row XORs."""
    width = len(rows)
    augmented = [row | (1 << (width + col)) for col, row in enumerate(rows)]
    for col in range(width):
        bit = 1 << col
        pivot = next(row for row in range(col, width) if augmented[row] & bit)
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        for row in range(width):
            if row != col and augmented[row] & bit:
                augmented[row] ^= augmented[col]
    return tuple(row >> width for row in augmented)


def _phase_polynomial(circuit):
    """Recognize H / parity-phase / H layers without expanding their unitaries.

    Each wire orders its own H gates, so interleaved H gates on disjoint wires
    and a partial final H layer are allowed. CNOTs only update the parity frame.
    Global phase cancels in the caller's Pauli expectation values.
    """
    if circuit.parameters or circuit.has_effects:
        return None
    bits, frame, hadamards = {}, {}, {}
    terms = defaultdict(float)
    from ..compute.kernel import resolve_memory_budget_bytes

    # Recognize the parity structure under the metadata budget, independently
    # of the addressability of a full state over the active wires.
    metadata_budget = resolve_memory_budget_bytes()

    def metadata_fits(width):
        words = max(1, (width + 63) // 64)
        return (width + len(terms) + len(hadamards) + 1) * (256 + 32 * words) <= metadata_budget

    for op in circuit.operations:
        name, wires = op.name, op.qubits
        if name in {"barrier", "id", "i"}:
            continue
        if name == "h":
            wire = wires[0]
            count = hadamards.get(wire, 0) + 1
            if count > 2:
                return None
            hadamards[wire] = count
            if not metadata_fits(len(bits)):
                return None
            continue
        if (name not in _PHASE_GATES and name != "cx") or any(
            hadamards.get(wire) != 1 for wire in wires
        ):
            return None
        for wire in wires:
            if wire not in frame:
                if not metadata_fits(len(bits) + 1):
                    return None
                bits[wire] = len(bits)
                frame[wire] = 1 << bits[wire]
        first = frame[wires[0]]
        second = frame[wires[1]] if len(wires) == 2 else 0
        if name == "cx":
            frame[wires[1]] = first ^ second
            continue

        angle = real(op.params[0].evaluate({})) if op.params else _PHASE_ANGLES[name]
        if name in {"rz", "rzz"}:
            terms[first ^ second] += _principal_angle(angle / 2)
        elif name == "crz":
            phase = _principal_angle(angle / 2) / 2
            terms[second] += phase
            terms[first ^ second] -= phase
        elif name in {"cz", "cp"}:
            phase = _principal_angle(angle) / 4
            terms[first] += phase
            terms[second] += phase
            terms[first ^ second] -= phase
        else:
            terms[first] += _principal_angle(angle) / 2
        if not metadata_fits(len(bits)):
            return None

    if not terms:
        return None
    partial = frozenset(wire for wire, count in hadamards.items() if count == 1)
    weights = {mask: value for mask, value in terms.items() if value}
    rows = tuple(frame[wire] for wire in bits)
    if all(row == 1 << bit for bit, row in enumerate(rows)):
        return _PhasePolynomial(bits, partial, weights)
    return _PhasePolynomial(bits, partial, weights, rows, _invert_binary_rows(rows))
