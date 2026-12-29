"""Bounded reverse-mode differentiation of sparse Heisenberg Pauli evolution."""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import lru_cache
from typing import Literal, NamedTuple

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import MissingDependencyError, NumericalError, ResourceError, ValidationError
from ..ir.compiler import decompose
from ..ir.core import Circuit, integer
from ..ir.observables import _pauli_sites, _pauli_terms, _site_masks
from ..ir.parameters import Expression, real
from ..sim.pauli import _BASIS, _CLIFFORD, _ROTATIONS, _clifford, _clifford_table, _rotation_sign
from ..sim.readout import _backward_cone
from ._common import _binding_columns, _names, _observables, _real_array

_Word = tuple[int, int]


def _active_wires(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


class _Clifford(NamedTuple):
    wires: tuple[int, ...]
    table: tuple
    inverse: tuple


class _Rotation(NamedTuple):
    x: int
    z: int
    angle: Expression
    derivatives: tuple[tuple[int, Expression], ...]


@lru_cache(maxsize=len(_CLIFFORD))
def _inverse_clifford_table(name):
    table = _clifford_table(name)
    inverse = [None] * len(table)
    for source, (target, sign) in enumerate(table):
        inverse[target] = (source, sign)
    return tuple(inverse)


def _apply_clifford(coefficients, wires, table):
    result = {}
    for (x, z), value in coefficients.items():
        word, sign = _clifford(x, z, wires, table)
        result[word] = sign * value
    return result


def _rotation_pairs(coefficients, gx, gz):
    for x, z in coefficients:
        if ((gx & z) ^ (gz & x)).bit_count() & 1:
            partner = x ^ gx, z ^ gz
            if (x, z) < partner or partner not in coefficients:
                yield (x, z), partner, _rotation_sign(gx, gz, x, z)


def _rotate(coefficients, rotation, cosine, sine, capacity):
    # New keys are kept even for a zero angle so they have a valid cotangent.
    added = {}
    for word, partner, sign in _rotation_pairs(coefficients, rotation.x, rotation.z):
        a, b = coefficients[word], coefficients.get(partner, 0.0)
        signed_sine = sign * sine
        coefficients[word] = cosine * a - signed_sine * b
        value = signed_sine * a + cosine * b
        if partner in coefficients:
            coefficients[partner] = value
        else:
            if len(coefficients) + len(added) >= capacity:
                raise ResourceError("Reversible Pauli support exceeds its term or memory budget.")
            added[partner] = value
    coefficients.update(added)
    return tuple(added)


def _undo_rotation(coefficients, cotangent, rotation, cosine, sine):
    derivative = 0.0
    for word, partner, sign in _rotation_pairs(coefficients, rotation.x, rotation.z):
        a, b = coefficients[word], coefficients[partner]
        u, v = cotangent[word], cotangent[partner]
        # The rotation derivative is its constant generator acting on the output pair.
        derivative += sign * (v * a - u * b)
        signed_sine = sign * sine
        coefficients[word], coefficients[partner] = (
            cosine * a + signed_sine * b,
            cosine * b - signed_sine * a,
        )
        cotangent[word], cotangent[partner] = (
            cosine * u + signed_sine * v,
            cosine * v - signed_sine * u,
        )
    return derivative


class PauliRewindPlan:
    """Exact first-order Pauli expectations and VJPs on the all-zero input.

    Circuit gates lower to Cliffords and Pauli rotations. A VJP makes one
    paired sweep, reconstructing coefficients by inverse gates. Only new
    support keys are recorded, so no per-gate coefficient maps are retained.
    Generic rotations can grow large support; budget violations raise
    ResourceError instead of returning a truncated gradient.
    The default uses the Rust sweep when the installed package supplies it.
    """

    def __init__(
        self,
        circuit: Circuit,
        observables,
        parameters=None,
        *,
        max_terms: int = 100_000,
        max_work: int = 50_000_000,
        max_memory_mb: float | None = None,
        max_operations: int = 100_000,
        backend: Literal["auto", "python", "rust"] = "auto",
        workers: int | None = None,
    ):
        if not isinstance(circuit, Circuit) or circuit.has_effects or circuit.has_runtime_control:
            raise ValidationError("Reversible Pauli gradients require a unitary circuit.")
        self.symbols = tuple(circuit.parameters)
        self.parameters = _names(parameters, self.symbols)
        self._max_terms = integer(max_terms, "max_terms", 1)
        self._max_work = integer(max_work, "max_work", 1)
        self._workers = 0 if workers is None else integer(workers, "workers", 1)
        if self._workers > np.iinfo(np.uintp).max:
            raise ValidationError("workers exceeds the platform integer range.")
        if backend not in ("auto", "python", "rust"):
            raise ValidationError("backend must be 'auto', 'python', or 'rust'.")
        self._memory = max_memory_mb
        kernel = get_compute_kernel()
        lowered = decompose(
            circuit, basis=_BASIS, max_operations=integer(max_operations, "max_operations", 1)
        )
        obs = _observables(observables, circuit.num_qubits, label="Reversible Pauli")
        term_count = sum(len(_pauli_terms(o)) for o in obs)
        mask_bytes = (circuit.num_qubits + 7) // 8
        self._term_bytes = 512 + 4 * mask_bytes
        # Count bound gate metadata and immutable starting maps separately from runtime support.
        self._plan_bytes = (480 + 2 * mask_bytes) * len(lowered.operations)
        self._plan_bytes += term_count * self._term_bytes + 96 * len(self.symbols)
        kernel.admit(self._plan_bytes, self._memory, itemsize=1)
        self._capacity()
        initial, live = [], set()
        for observable in obs:
            words = {}
            for term in _pauli_terms(observable):
                if not term.coefficient:
                    continue
                sites = _pauli_sites(term)
                x, z = _site_masks(sites)
                words[(x, z)] = words.get((x, z), 0.0) + term.coefficient
                live.update(q for q, _ in sites)
            initial.append(tuple((key, real(value)) for key, value in words.items() if value))
        self._initial = tuple(initial)
        self._global_phase = circuit.global_phase
        self._nonlinear_angles = tuple(
            p for op in circuit.operations for p in op.params if p.op is not None
        )
        positions = {name: i for i, name in enumerate(self.parameters)}
        gates = []
        for index in _backward_cone(lowered.operations, live):
            op = lowered.operations[index]
            if op.name in _CLIFFORD:
                if op.name != "id":
                    gates.append(
                        _Clifford(
                            op.qubits, _clifford_table(op.name), _inverse_clifford_table(op.name)
                        )
                    )
                continue
            mask = sum(1 << q for q in op.qubits)
            axis = _ROTATIONS[op.name]
            angle = op.params[0]
            derivatives = tuple(
                (positions[name], angle.derivative(name))
                for name in angle.parameters
                if name in positions
            )
            gates.append(
                _Rotation(
                    mask if axis != "Z" else 0, mask if axis != "X" else 0, angle, derivatives
                )
            )
        self._gates = tuple(gates)
        self.backend = "python"
        if backend != "python":
            from ..sim._rust import rewind_kernel

            if rewind_kernel() is not None:
                self._prepare_rust()
                self.backend = "rust"
            elif backend == "rust":
                raise MissingDependencyError("This OpenQML build has no Rust Pauli rewind kernel.")

    def _prepare_rust(self):
        from ..sim._rust import REWIND_GATE_DTYPE, RewindProgram

        rows, ids, coefficients, offsets = {}, [], [], [0]
        for terms in self._initial:
            for word, coefficient in terms:
                ids.append(rows.setdefault(word, len(rows)))
                coefficients.append(coefficient)
            offsets.append(len(ids))
        active = {q for x, z in rows for q in _active_wires(x | z)}
        wires = [
            gate.wires if isinstance(gate, _Clifford) else tuple(_active_wires(gate.x | gate.z))
            for gate in self._gates
        ]
        for sites in wires:
            active.update(sites)
        positions = {q: index for index, q in enumerate(sorted(active))}
        masks = {q: (2 * (i // 64), np.uint64(1 << (i % 64))) for q, i in positions.items()}
        blocks = max(1, (len(positions) + 63) // 64)
        words = np.zeros((len(rows), 2 * blocks), dtype=np.uint64)
        for (x, z), index in rows.items():
            for word, axis in ((x, 0), (z, 1)):
                for wire in _active_wires(word):
                    block, bit = masks[wire]
                    words[index, block + axis] |= bit
        gates = np.zeros(len(self._gates), dtype=REWIND_GATE_DTYPE)
        for record, gate, sites in zip(gates, self._gates, wires, strict=True):
            record["arity"] = len(sites)
            record["wires"][: len(sites)] = [positions[q] for q in sites]
            if isinstance(gate, _Clifford):
                record["table"][: len(gate.table)] = [
                    (target + 1) * sign for target, sign in gate.table
                ]
            else:
                record["axis"] = bool(gate.x) + 2 * bool(gate.z)
        self._rust_program = RewindProgram(
            words,
            np.asarray(offsets, dtype=np.uintp),
            np.asarray(ids, dtype=np.uintp),
            np.asarray(coefficients, dtype=np.float64),
            gates,
        )
        self._plan_bytes += sum(array.nbytes for array in self._rust_program)
        self._rust_scratch_slots = (
            128 + 32 * len(gates) + self._term_bytes - 1
        ) // self._term_bytes
        self._capacity()

    @staticmethod
    def _expression_values(expr, columns):
        with np.errstate(all="ignore"):
            values = np.asarray(expr.evaluate(columns))
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValidationError("Reversible Pauli bindings must give finite real angles.")
        return values

    def _rust_sweep(self, angles, cotangents, workspace):
        from ..sim._rust import rewind_sweep

        slots = min(workspace // self._term_bytes, np.iinfo(np.uintp).max)
        if slots <= self._rust_scratch_slots:
            raise ResourceError("Reversible Pauli workspace exceeds max_memory_mb.")
        return rewind_sweep(
            self._rust_program,
            angles,
            cotangents,
            min(self._max_terms, slots),
            slots,
            self._rust_scratch_slots,
            min(self._max_work, np.iinfo(np.uint64).max),
            self._workers,
        )

    def _rust_scalar(self, bindings, cotangent=None):
        gates = len(self._gates)
        reverse = cotangent is not None
        reserve = 8 * (
            gates + len(self._initial) + (gates + len(self.parameters) + 1 if reverse else 0)
        )
        workspace = self._available_bytes() - reserve
        angles = np.fromiter(
            (
                real(gate.angle.evaluate(bindings)) if isinstance(gate, _Rotation) else 0.0
                for gate in self._gates
            ),
            count=gates,
            dtype=np.float64,
        ).reshape(1, -1)
        result = self._rust_sweep(angles, cotangent[None, :] if reverse else None, workspace)[0]
        if not reverse:
            return result
        grad = np.zeros(len(self.parameters), dtype=np.float64)
        for gate, derivative in zip(self._gates, result[1:], strict=True):
            if derivative and isinstance(gate, _Rotation):
                for index, expr in gate.derivatives:
                    grad[index] += derivative * real(expr.evaluate(bindings))
        if not np.isfinite(grad).all():
            raise NumericalError("Reversible Pauli gradient exceeds finite precision.")
        return float(result[0]), grad

    def _rust_batch(self, columns, count, cotangents=None):
        reverse = cotangents is not None
        outputs = len(self._initial)
        result_width = 1 + len(self.parameters) if reverse else outputs
        if not count:
            return np.empty((0, result_width), dtype=np.float64)
        # Reserve the result and the input snapshots first. Chunked angle and
        # derivative buffers share the remaining workspace with the Rust workers.
        available = self._available_bytes() - 8 * count * (
            len(columns) + result_width + (outputs if reverse else 0)
        )
        gates = len(self._gates)
        per_row = 8 * (gates + outputs + (gates + len(columns) + 4 if reverse else 0))
        minimum = self._term_bytes * (self._rust_scratch_slots + 1)
        if available < minimum + per_row:
            raise ResourceError("Reversible Pauli batch workspace exceeds max_memory_mb.")
        chunk = min(count, max(1, (available - minimum) // (2 * per_row)))
        result = np.empty((count, result_width), dtype=np.float64)
        for start in range(0, count, chunk):
            end = min(count, start + chunk)
            scoped = {name: values[start:end] for name, values in columns.items()}
            for expression in (self._global_phase, *self._nonlinear_angles):
                self._expression_values(expression, scoped)
            angles = np.zeros((end - start, gates), dtype=np.float64)
            for index, gate in enumerate(self._gates):
                if isinstance(gate, _Rotation):
                    angles[:, index] = self._expression_values(gate.angle, scoped)
            cotangent = np.ascontiguousarray(cotangents[start:end]) if reverse else None
            batch = self._rust_sweep(angles, cotangent, available - (end - start) * per_row)
            if reverse:
                target = result[start:end]
                target[:, 0] = batch[:, 0]
                grad = target[:, 1:]
                grad.fill(0.0)
                for index, gate in enumerate(self._gates):
                    if isinstance(gate, _Rotation):
                        self._chain_gradient(gate, batch[:, index + 1], scoped, grad)
                if not np.isfinite(grad).all():
                    raise NumericalError("Reversible Pauli gradient exceeds finite precision.")
            else:
                result[start:end] = batch
        return result

    def _chain_gradient(self, gate, derivative, columns, grad):
        active = None
        selected = None
        for index, expr in gate.derivatives:
            if expr.is_affine and not expr.terms:
                grad[:, index] += derivative * expr.constant
                continue
            if active is None:
                active = derivative != 0
                if not active.any():
                    return
                selected = {name: values[active] for name, values in columns.items()}
            grad[active, index] += derivative[active] * self._expression_values(expr, selected)

    def _available_bytes(self):
        return get_compute_kernel()._prepare_budget(self._memory).max_bytes - self._plan_bytes

    def _capacity(self):
        capacity = min(self._max_terms, self._available_bytes() // self._term_bytes)
        if capacity < 1:
            raise ResourceError("Reversible Pauli workspace exceeds max_memory_mb.")
        return capacity

    def _bindings(self, bindings):
        if bindings is None and not self.symbols:
            return {}
        if not isinstance(bindings, Mapping) or set(bindings) != set(self.symbols):
            raise ValidationError("Provide one scalar binding per circuit parameter.")
        values = {name: real(value) for name, value in bindings.items()}
        real(self._global_phase.evaluate(values))
        for angle in self._nonlinear_angles:
            real(angle.evaluate(values))
        return values

    def _forward(self, coefficients, bindings, capacity, work, *, record):
        if len(coefficients) > capacity:
            raise ResourceError("Initial Pauli support exceeds its term or memory budget.")
        tape = []
        for gate in self._gates:
            work -= len(coefficients)
            if work < 0:
                raise ResourceError("Reversible Pauli evolution exceeds max_work.")
            if isinstance(gate, _Clifford):
                coefficients = _apply_clifford(coefficients, gate.wires, gate.table)
            else:
                angle = real(gate.angle.evaluate(bindings))
                cosine, sine = math.cos(angle), math.sin(angle)
                added = _rotate(coefficients, gate, cosine, sine, capacity)
                if record:
                    tape.append((cosine, sine, added))
        value = math.fsum(val for (x, _), val in coefficients.items() if x == 0)
        return value, coefficients, tape, work

    def evaluate(self, bindings=None) -> np.ndarray:
        """Evaluate the circuit's observable vector at scalar parameter bindings."""
        values = self._bindings(bindings)
        if self.backend == "rust":
            return self._rust_scalar(values)
        capacity, work = self._capacity(), self._max_work
        result = []
        for words in self._initial:
            value, _, _, work = self._forward(dict(words), values, capacity, work, record=False)
            result.append(value)
        return np.asarray(result, dtype=float)

    def expectations(self, bindings, *, batch_size=None) -> np.ndarray:
        """Evaluate a batch of binding rows or named parameter columns."""
        columns, count = _binding_columns(bindings, self.symbols, batch_size, label="Pauli rewind")
        if self.backend == "rust":
            return self._rust_batch(columns, count)
        result = np.empty((count, len(self._initial)))
        for row in range(count):
            result[row] = self.evaluate({name: values[row] for name, values in columns.items()})
        return result

    def value_and_vjp(self, bindings, cotangent) -> tuple[float, np.ndarray]:
        """Return the weighted scalar expectation and its gradient in parameter order."""
        weights = _real_array(cotangent, (len(self._initial),), "cotangent")
        values = self._bindings(bindings)
        if self.backend == "rust":
            return self._rust_scalar(values, weights)
        capacity, work = self._capacity(), self._max_work
        source = {}
        for weight, terms in zip(weights, self._initial, strict=True):
            if weight:
                for word, coeff in terms:
                    if word not in source and len(source) >= capacity:
                        raise ResourceError(
                            "Weighted Pauli support exceeds its term or memory budget."
                        )
                    source[word] = source.get(word, 0.0) + float(weight) * coeff
        if not all(map(math.isfinite, source.values())):
            raise NumericalError("Weighted Pauli coefficients exceed finite precision.")
        grad = np.zeros(len(self.parameters), dtype=float)
        source = {key: val for key, val in source.items() if val}
        if not source:
            return 0.0, grad
        value, coefficients, tape, work = self._forward(source, values, capacity, work, record=True)
        adjoint = {(x, z): float(x == 0) for x, z in coefficients}
        for gate in reversed(self._gates):
            work -= len(coefficients)
            if work < 0:
                raise ResourceError("Reversible Pauli VJP exceeds max_work.")
            if isinstance(gate, _Clifford):
                coefficients = _apply_clifford(coefficients, gate.wires, gate.inverse)
                adjoint = _apply_clifford(adjoint, gate.wires, gate.inverse)
            else:
                cosine, sine, added = tape.pop()
                derivative = _undo_rotation(coefficients, adjoint, gate, cosine, sine)
                if derivative:
                    for index, expr in gate.derivatives:
                        grad[index] += derivative * real(expr.evaluate(values))
                for word in added:
                    del coefficients[word], adjoint[word]
        if not np.isfinite(grad).all():
            raise NumericalError("Reversible Pauli gradient exceeds finite precision.")
        return value, grad

    def vjp(self, bindings, cotangent) -> np.ndarray:
        """Compute the vector–Jacobian product without constructing the Jacobian."""
        return self.value_and_vjp(bindings, cotangent)[1]

    def vjp_batch(self, bindings, cotangents, *, batch_size=None) -> np.ndarray:
        """Compute a VJP per batch row, in the declared parameter order."""
        columns, count = _binding_columns(bindings, self.symbols, batch_size, label="Pauli rewind")
        weights = _real_array(cotangents, (count, len(self._initial)), "cotangents")
        if self.backend == "rust":
            return self._rust_batch(columns, count, weights)[:, 1:]
        result = np.empty((count, len(self.parameters)))
        for row in range(count):
            result[row] = self.vjp(
                {name: values[row] for name, values in columns.items()}, weights[row]
            )
        return result
