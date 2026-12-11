"""Versioned, immutable quantum circuit IR. Wire zero is the most significant bit."""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np

from ..errors import ValidationError, _require_mapping
from ._buffer import OperationBuffer, OperationView
from ._serialization import DEFAULT_CIRCUIT_DEPTH
from .observables import Hamiltonian as Hamiltonian
from .observables import PauliString as PauliString
from .parameters import Expression, expression, real
from .parameters import Parameter as Parameter

__all__ = (
    "CHANNEL_GATES",
    "GATES",
    "GATES_V1",
    "GATES_V2",
    "GATES_V3",
    "GATES_V4",
    "IR_VERSION",
    "LOOP_OPERATIONS",
    "UNITARY_GATES",
    "Circuit",
    "CircuitBuilder",
    "ClassicalCondition",
    "Expression",
    "Hamiltonian",
    "Operation",
    "Parameter",
    "PauliString",
    "integer",
)

# gate -> (quantum arity, parameter count); barrier has variable positive arity.
GATES = {
    "id": (1, 0),
    "x": (1, 0),
    "y": (1, 0),
    "z": (1, 0),
    "h": (1, 0),
    "s": (1, 0),
    "sdg": (1, 0),
    "t": (1, 0),
    "tdg": (1, 0),
    "sx": (1, 0),
    "rx": (1, 1),
    "ry": (1, 1),
    "rz": (1, 1),
    "p": (1, 1),
    "cx": (2, 0),
    "cy": (2, 0),
    "cz": (2, 0),
    "swap": (2, 0),
    "ccx": (3, 0),
    "rxx": (2, 1),
    "ryy": (2, 1),
    "rzz": (2, 1),
    "u": (1, 3),
    "sxdg": (1, 0),
    "cp": (2, 1),
    "crx": (2, 1),
    "cry": (2, 1),
    "crz": (2, 1),
    "ch": (2, 0),
    "cswap": (3, 0),
    "iswap": (2, 0),
    "unitary": (None, 0),
    "barrier": (None, 0),
    "measure": (1, 0),
}
GATES_V3 = frozenset(GATES)
CHANNEL_GATES = frozenset(
    {"amplitude_damping", "phase_damping", "depolarizing", "bit_flip", "phase_flip", "kraus"}
)
UNITARY_GATES = GATES_V3 - {"measure", "barrier"}
GATES.update({name: (1, 1) for name in CHANNEL_GATES - {"kraus"}})
GATES.update({"kraus": (None, 0), "reset": (1, 0), "if_else": (0, 0)})
GATES_V4 = frozenset(GATES)
GATES["classical_set"] = (0, 1)
LOOP_OPERATIONS = frozenset({"while_loop", "break_loop", "continue_loop"})
GATES.update({name: (0, 0) for name in LOOP_OPERATIONS})
GATES["index_error"] = (0, 0)
IR_VERSION = 7
_ZERO_PHASE = Expression()
GATES_V2 = GATES_V3 - {"unitary"}
GATES_V1 = GATES_V2 - {"u", "sxdg", "cp", "crx", "cry", "crz", "ch", "cswap", "iswap"}


def integer(value, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValidationError(f"{label} must be an integer >= {minimum}.")
    return int(value)


def _require_circuit(value: object) -> Circuit:
    if not isinstance(value, Circuit):
        raise ValidationError(f"Expected an OpenQML Circuit; got {type(value).__name__}.")
    return value


def _decode_complex(value):
    if not isinstance(value, list) or len(value) != 2:
        raise ValidationError("Complex matrix entries require two finite real numbers.")
    return complex(real(value[0]), real(value[1]))


@dataclass(frozen=True)
class ClassicalCondition:
    """Equality against classical bits in least-significant-bit-first order."""

    bits: tuple[int, ...]
    value: int = 1

    def __post_init__(self):
        bits = tuple(integer(bit, "condition bit") for bit in self.bits)
        value = integer(self.value, "condition value")
        if not bits or len(set(bits)) != len(bits) or value.bit_length() > len(bits):
            raise ValidationError("A condition needs unique bits and a value fitting those bits.")
        object.__setattr__(self, "bits", bits)
        object.__setattr__(self, "value", value)

    def matches(self, ones):
        return all((bit in ones) == bool((self.value >> i) & 1) for i, bit in enumerate(self.bits))


@dataclass(frozen=True)
class Operation:
    name: str
    qubits: tuple[int, ...]
    params: tuple[Expression, ...] = ()
    clbits: tuple[int, ...] = ()
    matrix: tuple[tuple[complex, ...], ...] | None = None
    kraus: tuple | None = None
    condition: ClassicalCondition | None = None
    blocks: tuple[Circuit, ...] = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or self.name not in GATES:
            raise ValidationError(f"Unknown gate {self.name!r}.")
        object.__setattr__(self, "name", str.__str__(self.name))
        qubits = tuple(integer(q, "qubit") for q in self.qubits)
        clbits = tuple(integer(c, "classical bit") for c in self.clbits)
        arity, nparams = GATES[self.name]
        if (
            not qubits
            and self.name not in LOOP_OPERATIONS
            and self.name not in {"if_else", "classical_set", "index_error"}
        ) or (arity is not None and len(qubits) != arity):
            raise ValidationError(f"{self.name} expects {arity or 'one or more'} qubits.")
        if len(set(qubits)) != len(qubits):
            raise ValidationError("An operation cannot use the same qubit twice.")
        if len(self.params) != nparams:
            raise ValidationError(f"{self.name} expects {nparams} parameters.")
        if len(clbits) != (1 if self.name in {"measure", "classical_set"} else 0):
            raise ValidationError("Measurement and classical_set require one classical target bit.")
        object.__setattr__(self, "qubits", qubits)
        object.__setattr__(self, "clbits", clbits)
        object.__setattr__(self, "params", tuple(expression(p) for p in self.params))
        if self.name == "classical_set" and (
            not self.params[0].is_affine
            or self.params[0].parameters
            or self.params[0].constant not in {0, 1}
        ):
            raise ValidationError("classical_set requires a constant bit value zero or one.")
        if self.name == "unitary":
            try:
                value = np.asarray(self.matrix, dtype=complex)
            except (TypeError, ValueError) as exc:
                raise ValidationError("Unitary matrix dimensions or entries are invalid.") from exc
            dimension = 2 ** len(qubits)
            if value.shape != (dimension, dimension) or not np.all(np.isfinite(value)):
                raise ValidationError("Unitary matrix dimensions or entries are invalid.")
            from ..compute.kernel import get_compute_kernel

            if not np.allclose(
                get_compute_kernel().matmul(value.conj().T, value),
                np.eye(dimension),
                atol=1e-10,
                rtol=0,
            ):
                raise ValidationError("The supplied matrix is not unitary.")
            object.__setattr__(
                self, "matrix", tuple(tuple(complex(x) for x in row) for row in value)
            )
        elif self.matrix is not None:
            raise ValidationError("Only unitary operations contain a matrix payload.")
        if self.name == "kraus":
            try:
                value = np.asarray(self.kraus, dtype=complex)
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    "Kraus operators need finite, matching square matrices."
                ) from exc
            dimension = 2 ** len(qubits)
            if (
                value.ndim != 3
                or value.shape[0] < 1
                or value.shape[1:] != (dimension, dimension)
                or not np.isfinite(value).all()
            ):
                raise ValidationError("Kraus operators need finite, matching square matrices.")
            from ..compute.kernel import get_compute_kernel

            completeness = (
                get_compute_kernel().matmul(value.conj().transpose(0, 2, 1), value).sum(axis=0)
            )
            if not np.allclose(completeness, np.eye(dimension), atol=1e-10, rtol=0):
                raise ValidationError(
                    "Kraus operators must define a trace-preserving quantum channel."
                )
            object.__setattr__(
                self,
                "kraus",
                tuple(tuple(tuple(complex(z) for z in row) for row in matrix) for matrix in value),
            )
        elif self.kraus is not None:
            raise ValidationError("Only kraus operations have Kraus payloads.")
        object.__setattr__(self, "blocks", tuple(self.blocks))
        if self.name == "if_else":
            if (
                not isinstance(self.condition, ClassicalCondition)
                or len(self.blocks) != 2
                or any(not isinstance(b, Circuit) for b in self.blocks)
            ):
                raise ValidationError("if_else needs a ClassicalCondition and two Circuit blocks.")
        elif self.name == "while_loop":
            if (
                len(self.blocks) != 1
                or not isinstance(self.blocks[0], Circuit)
                or (
                    self.condition is not None
                    and not isinstance(self.condition, ClassicalCondition)
                )
            ):
                raise ValidationError("while_loop requires a Circuit body and a condition or None.")
        elif self.condition is not None or self.blocks:
            raise ValidationError("Only if_else and while_loop have conditions or blocks.")
        if self.name in CHANNEL_GATES - {"kraus"} and not self.params[0].parameters:
            probability = self.params[0].evaluate({})
            if not 0 <= probability <= 1:
                raise ValidationError("Channel probability must lie in [0, 1].")


class _CircuitGates:
    """Gate spelling shared by immutable circuits and bulk builders."""

    def while_loop(self, condition, body):
        """Repeat while an equality holds. None denotes an unconditional loop."""
        op = Operation("while_loop", (), condition=condition, blocks=(body,))
        width = max(self.num_clbits, body.num_clbits, max(condition.bits) + 1 if condition else 0)
        return self._append_with_bits(op, width)

    def break_loop(self):
        return self.append(Operation("break_loop", ()))

    def continue_loop(self):
        return self.append(Operation("continue_loop", ()))

    def gate(self, name: str, *qubits: int, params=()):
        return self.append(Operation(name, tuple(qubits), tuple(params)))

    def id(self, q):
        return self.gate("id", q)

    def x(self, q):
        return self.gate("x", q)

    def y(self, q):
        return self.gate("y", q)

    def z(self, q):
        return self.gate("z", q)

    def h(self, q):
        return self.gate("h", q)

    def s(self, q):
        return self.gate("s", q)

    def sdg(self, q):
        return self.gate("sdg", q)

    def t(self, q):
        return self.gate("t", q)

    def tdg(self, q):
        return self.gate("tdg", q)

    def sx(self, q):
        return self.gate("sx", q)

    def rx(self, angle, q):
        return self.gate("rx", q, params=(angle,))

    def ry(self, angle, q):
        return self.gate("ry", q, params=(angle,))

    def rz(self, angle, q):
        return self.gate("rz", q, params=(angle,))

    def p(self, angle, q):
        return self.gate("p", q, params=(angle,))

    def cx(self, control, target):
        return self.gate("cx", control, target)

    def cy(self, control, target):
        return self.gate("cy", control, target)

    def cz(self, control, target):
        return self.gate("cz", control, target)

    def swap(self, a, b):
        return self.gate("swap", a, b)

    def ccx(self, a, b, target):
        return self.gate("ccx", a, b, target)

    def rxx(self, angle, a, b):
        return self.gate("rxx", a, b, params=(angle,))

    def ryy(self, angle, a, b):
        return self.gate("ryy", a, b, params=(angle,))

    def rzz(self, angle, a, b):
        return self.gate("rzz", a, b, params=(angle,))

    def u(self, theta, phi, lam, q):
        return self.gate("u", q, params=(theta, phi, lam))

    def sxdg(self, q):
        return self.gate("sxdg", q)

    def cp(self, angle, control, target):
        return self.gate("cp", control, target, params=(angle,))

    def crx(self, angle, control, target):
        return self.gate("crx", control, target, params=(angle,))

    def cry(self, angle, control, target):
        return self.gate("cry", control, target, params=(angle,))

    def crz(self, angle, control, target):
        return self.gate("crz", control, target, params=(angle,))

    def ch(self, control, target):
        return self.gate("ch", control, target)

    def cswap(self, control, a, b):
        return self.gate("cswap", control, a, b)

    def iswap(self, a, b):
        return self.gate("iswap", a, b)

    def unitary(self, matrix, *qubits):
        return self.append(Operation("unitary", tuple(qubits), matrix=matrix))

    def reset(self, q):
        return self.gate("reset", q)

    def amplitude_damping(self, probability, q):
        return self.gate("amplitude_damping", q, params=(probability,))

    def phase_damping(self, probability, q):
        return self.gate("phase_damping", q, params=(probability,))

    def depolarizing(self, probability, q):
        return self.gate("depolarizing", q, params=(probability,))

    def bit_flip(self, probability, q):
        return self.gate("bit_flip", q, params=(probability,))

    def phase_flip(self, probability, q):
        return self.gate("phase_flip", q, params=(probability,))

    def channel(self, kraus, *qubits):
        return self.append(Operation("kraus", tuple(qubits), kraus=kraus))

    def barrier(self, *qubits):
        return self.gate("barrier", *(qubits or tuple(range(self.num_qubits))))


def _validate_operation(op, num_qubits, num_clbits):
    if not isinstance(op, Operation):
        raise ValidationError("Circuit operations must be Operation objects.")
    if max(op.qubits, default=-1) >= num_qubits:
        raise ValidationError("Operation references an undeclared qubit.")
    if op.clbits and max(op.clbits) >= num_clbits:
        raise ValidationError("Operation references an undeclared classical bit.")
    if op.condition and max(op.condition.bits) >= num_clbits:
        raise ValidationError("Condition references an undeclared classical bit.")
    if any(b.num_qubits != num_qubits or b.num_clbits > num_clbits for b in op.blocks):
        raise ValidationError("Blocks must share global quantum indices and fit classical storage.")


def _operation_items(operations):
    try:
        return tuple(operations)
    except TypeError as exc:
        raise ValidationError("Operations require an iterable of Operation objects.") from exc


@dataclass(frozen=True, init=False)
class Circuit(_CircuitGates):
    num_qubits: int
    operations: tuple[Operation, ...] = OperationView()
    num_clbits: int = 0
    global_phase: Expression = _ZERO_PHASE

    def __init__(self, num_qubits, operations=(), num_clbits=0, global_phase=_ZERO_PHASE):
        object.__setattr__(self, "num_qubits", num_qubits)
        object.__setattr__(self, "num_clbits", num_clbits)
        object.__setattr__(self, "global_phase", global_phase)
        object.__setattr__(
            self, "_buffer", OperationBuffer.from_tuple(_operation_items(operations))
        )
        self.__post_init__()

    def __post_init__(self):
        object.__setattr__(self, "num_qubits", integer(self.num_qubits, "num_qubits", 1))
        object.__setattr__(self, "num_clbits", integer(self.num_clbits, "num_clbits"))
        object.__setattr__(self, "global_phase", expression(self.global_phase))
        for op in self.operations:
            _validate_operation(op, self.num_qubits, self.num_clbits)

    def _spawn(self, buffer, *, num_clbits=None, global_phase=None):
        width = self.num_clbits if num_clbits is None else num_clbits
        phase = self.global_phase if global_phase is None else global_phase
        if type(self) is not Circuit:
            return replace(self, operations=buffer.as_tuple(), num_clbits=width, global_phase=phase)
        result = object.__new__(Circuit)
        object.__setattr__(result, "num_qubits", self.num_qubits)
        object.__setattr__(result, "num_clbits", width)
        object.__setattr__(result, "global_phase", phase)
        object.__setattr__(result, "_buffer", buffer)
        return result

    def __reduce__(self):
        # Serialize the flat public representation, without recursing through
        # a potentially very long persistent prefix chain.
        return type(self), (self.num_qubits, self.operations, self.num_clbits, self.global_phase)

    def __setstate__(self, state):
        """Load the public field dictionary used by pre-prefix Circuit pickles."""
        self.__init__(
            state["num_qubits"], state["operations"], state["num_clbits"], state["global_phase"]
        )

    def __hash__(self):
        cached = getattr(self, "_hash_value", None)
        if cached is None:
            cached = hash((self.num_qubits, self.operations, self.num_clbits, self.global_phase))
            object.__setattr__(self, "_hash_value", cached)
        return cached

    def __eq__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        pending, seen = [(self, other)], set()
        while pending:
            left, right = pending.pop()
            pair = id(left), id(right)
            if left is right or pair in seen:
                continue
            seen.add(pair)
            if (
                left.num_qubits != right.num_qubits
                or left.num_clbits != right.num_clbits
                or left.global_phase != right.global_phase
                or len(left.operations) != len(right.operations)
            ):
                return False
            if left._buffer is right._buffer:
                continue
            for a, b in zip(left.operations, right.operations, strict=True):
                if a is b:
                    continue
                if (
                    type(a) is not type(b)
                    or a.name != b.name
                    or a.qubits != b.qubits
                    or a.clbits != b.clbits
                    or a.params != b.params
                    or a.condition != b.condition
                    or a.matrix != b.matrix
                    or a.kraus != b.kraus
                    or len(a.blocks) != len(b.blocks)
                ):
                    return False
                pending.extend(zip(a.blocks, b.blocks, strict=True))
        return True

    def _blocks(self):
        pending, seen = [self], set()
        while pending:
            body = pending.pop()
            if id(body) not in seen:
                seen.add(id(body))
                yield body
                pending.extend(b for op in body.operations for b in op.blocks)

    def _unique_operations(self):
        for body in self._blocks():
            yield from body.operations

    @property
    def parameters(self) -> tuple[str, ...]:
        cached = getattr(self, "_parameter_names", None)
        if cached is not None:
            return cached
        names = set()
        for body in self._blocks():
            names.update(body.global_phase.parameters)
            for op in body.operations:
                for p in op.params:
                    names.update(p.parameters)
        names = tuple(sorted(names))
        object.__setattr__(self, "_parameter_names", names)
        return names

    @property
    def has_measurements(self) -> bool:
        return any(op.name == "measure" for op in self._unique_operations())

    @property
    def has_classical_outputs(self) -> bool:
        return any(op.name in {"measure", "classical_set"} for op in self._unique_operations())

    @property
    def has_effects(self):
        return any(op.name != "barrier" and op.name not in UNITARY_GATES for op in self.operations)

    @property
    def has_runtime_control(self):
        return any(
            op.name in LOOP_OPERATIONS or op.name == "index_error"
            for op in self._unique_operations()
        )

    def walk_operations(self, prefix=()):
        pending = [(prefix, iter(enumerate(self.operations)))]
        while pending:
            parent, operations = pending[-1]
            entry = next(operations, None)
            if entry is None:
                pending.pop()
                continue
            index, op = entry
            path = parent + (index,)
            yield path, op
            pending.extend(
                (path + (i,), iter(enumerate(op.blocks[i].operations)))
                for i in reversed(range(len(op.blocks)))
            )

    def _check_control_depth(self):
        pending, depths = [(self, 0)], {}
        while pending:
            circuit, depth = pending.pop()
            if depth > 128:
                raise ValidationError("Circuit exceeds the 128-level control-depth limit.")
            key = id(circuit)
            if depth > depths.get(key, -1):
                depths[key] = depth
                pending.extend(
                    (block, depth + 1) for op in circuit.operations for block in op.blocks
                )

    def _validate_path(self, path):
        if isinstance(path, (str, bytes, bytearray, Mapping, Set)):
            raise ValidationError(
                "Operation path must be a nonempty odd-length sequence of indices."
            )
        try:
            indices = tuple(path)
        except TypeError as exc:
            raise ValidationError(
                "Operation path must be a nonempty odd-length sequence of indices."
            ) from exc
        if not indices or len(indices) % 2 == 0:
            raise ValidationError(
                "Operation path must be a nonempty odd-length sequence of indices."
            )
        return tuple(integer(idx, "operation path index") for idx in indices)

    def operation_at(self, path):
        indices = self._validate_path(path)
        current = self
        for pos in range(0, len(indices), 2):
            op_idx = indices[pos]
            if op_idx >= len(current.operations):
                raise ValidationError(
                    f"Operation index {op_idx} out of range for circuit "
                    f"with {len(current.operations)} operations."
                )
            op = current.operations[op_idx]
            if pos == len(indices) - 1:
                return op
            blk_idx = indices[pos + 1]
            if blk_idx >= len(op.blocks):
                raise ValidationError(
                    f"Block index {blk_idx} out of range for operation {op.name!r} "
                    f"with {len(op.blocks)} blocks."
                )
            current = op.blocks[blk_idx]

    def replace_operation(self, path, operation):
        indices = self._validate_path(path)

        def _replace(circuit, offset):
            op_idx = indices[offset]
            if op_idx >= len(circuit.operations):
                raise ValidationError(
                    f"Operation index {op_idx} out of range for circuit "
                    f"with {len(circuit.operations)} operations."
                )
            operations = list(circuit.operations)
            if offset == len(indices) - 1:
                operations[op_idx] = operation
            else:
                parent = operations[op_idx]
                blk_idx = indices[offset + 1]
                if blk_idx >= len(parent.blocks):
                    raise ValidationError(
                        f"Block index {blk_idx} out of range for operation {parent.name!r} "
                        f"with {len(parent.blocks)} blocks."
                    )
                blocks = list(parent.blocks)
                blocks[blk_idx] = _replace(blocks[blk_idx], offset + 2)
                operations[op_idx] = replace(parent, blocks=tuple(blocks))
            return replace(circuit, operations=tuple(operations))

        return _replace(self, 0)

    def append(self, operation: Operation) -> Circuit:
        """Append in amortized O(1), sharing validated immutable prefix chunks."""
        _validate_operation(operation, self.num_qubits, self.num_clbits)
        return self._spawn(self._buffer.append(operation))

    def extend(self, operations) -> Circuit:
        """Validate and append m operations in O(m), sharing the existing prefix."""
        operations = _operation_items(operations)
        for operation in operations:
            _validate_operation(operation, self.num_qubits, self.num_clbits)
        return self._spawn(self._buffer.extend(operations))

    def _append_with_bits(self, op, width):
        return self._spawn(self._buffer, num_clbits=width).append(op)

    def if_else(self, condition, when_true, when_false=None):
        if not isinstance(condition, ClassicalCondition):
            raise ValidationError("Use ClassicalCondition(bits, value) for if_else.")
        when_false = Circuit(self.num_qubits) if when_false is None else when_false
        if not isinstance(when_true, Circuit) or not isinstance(when_false, Circuit):
            raise ValidationError("Branch bodies must be Circuit instances.")
        width = max(
            self.num_clbits, max(condition.bits) + 1, when_true.num_clbits, when_false.num_clbits
        )
        return self._spawn(self._buffer, num_clbits=width).append(
            Operation("if_else", (), condition=condition, blocks=(when_true, when_false))
        )

    def compose(self, other: Circuit, *, qubits=None, clbits=None) -> Circuit:
        """Append a circuit using explicit wire maps; equal symbol names share a parameter.

        Default maps reuse q0/c0 onwards. Classical storage grows if necessary.
        Source registers, including idle bits, are mapped in full.
        """
        if not isinstance(other, Circuit):
            raise ValidationError("compose expects a Circuit.")
        other._check_control_depth()

        def _normalize_map(raw, label, width):
            if raw is None:
                return None
            if isinstance(raw, (str, bytes)):
                raise ValidationError(f"{label} map must be an iterable of integer indices.")
            try:
                items = tuple(raw)
            except TypeError as exc:
                raise ValidationError(
                    f"{label} map must be an iterable of integer indices."
                ) from exc
            if len(items) != width:
                raise ValidationError(f"{label} map must cover every source bit.")
            mapping = tuple(integer(bit, f"{label} index") for bit in items)
            if len(set(mapping)) != len(mapping):
                raise ValidationError(f"{label} map must be injective.")
            return mapping

        quantum = _normalize_map(qubits, "qubits", other.num_qubits)
        classical = _normalize_map(clbits, "clbits", other.num_clbits)
        if (other.num_qubits - 1 if quantum is None else max(quantum)) >= self.num_qubits:
            raise ValidationError("Quantum map exceeds the destination width.")
        width = max(
            self.num_clbits,
            other.num_clbits if classical is None else max(classical, default=-1) + 1,
        )

        def qindex(q):
            return q if quantum is None else quantum[q]

        def cindex(c):
            return c if classical is None else classical[c]

        cache = {}

        def remap_body(body):
            key = id(body)
            if key not in cache:
                cache[key] = Circuit(
                    self.num_qubits,
                    tuple(remap(op) for op in body.operations),
                    width,
                    body.global_phase,
                )
            return cache[key]

        def remap(op):
            condition = (
                None
                if op.condition is None
                else ClassicalCondition(
                    tuple(cindex(c) for c in op.condition.bits), op.condition.value
                )
            )
            blocks = tuple(remap_body(b) for b in op.blocks)
            return replace(
                op,
                qubits=tuple(qindex(q) for q in op.qubits),
                clbits=tuple(cindex(c) for c in op.clbits),
                condition=condition,
                blocks=blocks,
            )

        mapped = tuple(remap(op) for op in other.operations)
        for operation in mapped:
            _validate_operation(operation, self.num_qubits, width)
        return self._spawn(
            self._buffer.extend(mapped),
            num_clbits=width,
            global_phase=self.global_phase + other.global_phase,
        )

    def inverse(self) -> Circuit:
        """Return an exact inverse; measurement has no unitary inverse."""
        from .compiler import inverse

        return inverse(self)

    def measure(self, qubit: int, cbit: int | None = None) -> Circuit:
        cbit = integer(qubit if cbit is None else cbit, "classical bit")
        return self._spawn(self._buffer, num_clbits=max(self.num_clbits, cbit + 1)).append(
            Operation("measure", (qubit,), clbits=(cbit,))
        )

    def classical_set(self, cbit, value) -> Circuit:
        """Assign a constant classical bit without measuring or changing a qubit."""
        cbit = integer(cbit, "classical bit")
        return self._spawn(self._buffer, num_clbits=max(self.num_clbits, cbit + 1)).append(
            Operation("classical_set", (), (expression(value),), (cbit,))
        )

    def measure_all(self) -> Circuit:
        return self._spawn(self._buffer, num_clbits=max(self.num_clbits, self.num_qubits)).extend(
            Operation("measure", (q,), clbits=(q,)) for q in range(self.num_qubits)
        )

    def with_global_phase(self, phase) -> Circuit:
        return self._spawn(self._buffer, global_phase=expression(phase))

    def substitute(self, mapping) -> Circuit:
        """Replace named symbols simultaneously with real scalars or expressions.

        Unmapped symbols remain unchanged. Replacements are applied once, so
        swapping names is safe and replacement expressions are not rewritten.
        Branch bodies and their global phases follow the same substitution.
        """
        from .parameters import _rewrite_expression, parameter_name

        _require_mapping(mapping, "substitutions")
        names = {parameter_name(name) for name in mapping}
        unknown = names - set(self.parameters)
        if unknown:
            raise ValidationError(f"Unknown substitution parameters: {sorted(unknown)}.")
        mapping = {parameter_name(name): expression(value) for name, value in mapping.items()}

        memo = {}
        return self._map_parameters(
            lambda p: _rewrite_expression(p, mapping, substitute=True, memo=memo)
        )

    def _map_parameters(self, transform):
        """Rewrite expressions while sharing every unchanged immutable operation."""
        self._check_control_depth()
        cache = {}

        def rewrite(body):
            key = id(body)
            if key in cache:
                return cache[key]
            operations = []
            for op in body.operations:
                params = tuple(transform(p) for p in op.params)
                blocks = tuple(rewrite(block) for block in op.blocks)
                changed = any(a is not b for a, b in zip(params, op.params, strict=True)) or any(
                    new is not old for new, old in zip(blocks, op.blocks, strict=True)
                )
                # Keep unchanged matrices/channels intact instead of repeating
                # their potentially expensive validation during symbol rewrites.
                operations.append(replace(op, params=params, blocks=blocks) if changed else op)
            phase = transform(body.global_phase)
            if phase is body.global_phase and all(
                new is old for new, old in zip(operations, body.operations, strict=True)
            ):
                cache[key] = body
            else:
                cache[key] = replace(body, operations=tuple(operations), global_phase=phase)
            return cache[key]

        return rewrite(self)

    def bind(self, bindings: Mapping[str, float], *, partial: bool = False) -> Circuit:
        from .parameters import _rewrite_expression, parameter_name

        _require_mapping(bindings)
        bindings = {parameter_name(name): real(value) for name, value in bindings.items()}
        parameters = set(self.parameters)
        unknown = set(bindings) - parameters
        missing = parameters - set(bindings)
        if unknown or (missing and not partial):
            raise ValidationError(
                f"Parameter mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}."
            )
        memo = {}
        return self._map_parameters(lambda p: _rewrite_expression(p, bindings, memo=memo))

    def unitary_part(self) -> Circuit:
        """Remove terminal measurements; reject any subsequent quantum operation."""
        seen = False
        kept = []
        for op in self.operations:
            if op.name == "measure":
                seen = True
                continue
            if op.name != "barrier":
                if op.name not in UNITARY_GATES:
                    raise ValidationError(
                        "Nonunitary effects have no pure unitary output. Use density_matrix()."
                    )
                if seen:
                    raise ValidationError("Mid-circuit measurement is not supported by execution.")
            kept.append(op)
        if not seen and not self.num_clbits:
            return self
        return replace(self, operations=tuple(kept), num_clbits=0)

    def to_dict(self, *, max_operations=100_000, max_depth=DEFAULT_CIRCUIT_DEPTH) -> dict:
        from .compiler import _check_circuit_limits

        _check_circuit_limits(self, max_operations=max_operations, max_depth=max_depth)
        return self._to_dict()

    def _to_dict(self) -> dict:
        def encode(p):
            return p.to_dict()

        version = 5
        for operation in self._unique_operations():
            if operation.name == "index_error":
                version = IR_VERSION
                break
            if operation.name in LOOP_OPERATIONS:
                version = 6
        return {
            "schema": "openqml.ir",
            "version": version,
            "bit_order": "q0-msb",
            "num_qubits": self.num_qubits,
            "num_clbits": self.num_clbits,
            "global_phase": encode(self.global_phase),
            "operations": [
                {
                    "name": op.name,
                    "qubits": list(op.qubits),
                    "clbits": list(op.clbits),
                    "params": [encode(p) for p in op.params],
                    "matrix": None
                    if op.matrix is None
                    else [[[z.real, z.imag] for z in row] for row in op.matrix],
                    "kraus": None
                    if op.kraus is None
                    else [
                        [[[z.real, z.imag] for z in row] for row in matrix] for matrix in op.kraus
                    ],
                    "condition": None
                    if op.condition is None
                    else {"bits": list(op.condition.bits), "value": op.condition.value},
                    "blocks": [block._to_dict() for block in op.blocks],
                }
                for op in self.operations
            ],
        }

    def to_json(self, *, indent: int | None = 2, max_bytes: int = 2_000_000) -> str:
        from ._serialization import bounded_circuit_json

        return bounded_circuit_json(self, max_bytes, indent=indent)

    @classmethod
    def from_dict(
        cls,
        payload: dict,
        *,
        max_operations=100_000,
        max_depth=DEFAULT_CIRCUIT_DEPTH,
        max_matrix_qubits=10,
        max_matrix_entries=1_048_576,
        max_register_bits=None,
    ) -> Circuit:
        from ._serialization import check_ir_payload

        check_ir_payload(
            payload,
            max_operations=max_operations,
            max_depth=max_depth,
            max_matrix_qubits=max_matrix_qubits,
            max_matrix_entries=max_matrix_entries,
            max_register_bits=max_register_bits,
        )
        return cls._from_dict(payload)

    @classmethod
    def _from_dict(cls, payload):
        try:
            required = {
                "schema",
                "version",
                "bit_order",
                "num_qubits",
                "num_clbits",
                "global_phase",
                "operations",
            }
            if not isinstance(payload, dict) or set(payload) != required:
                raise ValidationError("Invalid IR fields.")
            if (
                payload["schema"] != "openqml.ir"
                or type(payload["version"]) is not int
                or payload["version"] not in {1, 2, 3, 4, 5, 6, IR_VERSION}
                or payload["bit_order"] != "q0-msb"
            ):
                raise ValidationError("Unsupported IR schema, version, or bit order.")

            def decode(p):
                value = Expression.from_dict(p)
                if payload["version"] < 3 and not value.is_affine:
                    raise ValidationError("This IR schema does not support nonlinear expressions.")
                return value

            ops = []
            if not isinstance(payload["operations"], list):
                raise ValidationError("Operations must be a JSON array.")
            for op in payload["operations"]:
                fields = {"name", "qubits", "clbits", "params"}
                if payload["version"] >= 3:
                    fields.add("matrix")
                if payload["version"] >= 4:
                    fields.update({"kraus", "condition", "blocks"})
                if not isinstance(op, dict) or set(op) != fields:
                    raise ValidationError("Invalid operation fields.")
                if payload["version"] == 1 and op["name"] not in GATES_V1:
                    raise ValidationError("This IR schema does not support this operation.")
                if payload["version"] < 4 and op["name"] not in GATES_V3:
                    raise ValidationError(
                        "This IR schema does not support quantum effects and control blocks."
                    )
                if payload["version"] < 6 and op["name"] in LOOP_OPERATIONS:
                    raise ValidationError("Runtime control requires IR v6.")
                if payload["version"] < 7 and op["name"] == "index_error":
                    raise ValidationError("Runtime index errors require IR v7.")
                if payload["version"] < 5 and op["name"] not in GATES_V4:
                    raise ValidationError("This IR schema does not support classical assignment.")
                if payload["version"] < 3 and op["name"] == "unitary":
                    raise ValidationError("This IR schema does not support matrix payloads.")
                if any(not isinstance(op[key], list) for key in ("qubits", "clbits", "params")):
                    raise ValidationError("Operation operands and parameters must be JSON arrays.")
                condition = op.get("condition")
                if condition is not None and (
                    not isinstance(condition, dict)
                    or set(condition) != {"bits", "value"}
                    or not isinstance(condition["bits"], list)
                ):
                    raise ValidationError("Invalid condition fields.")
                blocks = op.get("blocks", [])
                if not isinstance(blocks, list):
                    raise ValidationError("Blocks must be a JSON array.")
                if any(
                    not isinstance(block, dict)
                    or type(block.get("version")) is not int
                    or block["version"] > payload["version"]
                    for block in blocks
                ):
                    raise ValidationError("An IR block version cannot exceed its parent version.")
                ops.append(
                    Operation(
                        op["name"],
                        tuple(op["qubits"]),
                        tuple(decode(p) for p in op["params"]),
                        tuple(op["clbits"]),
                        None
                        if op.get("matrix") is None
                        else tuple(tuple(_decode_complex(z) for z in row) for row in op["matrix"]),
                        None
                        if op.get("kraus") is None
                        else tuple(
                            tuple(tuple(_decode_complex(z) for z in row) for row in matrix)
                            for matrix in op["kraus"]
                        ),
                        None
                        if condition is None
                        else ClassicalCondition(tuple(condition["bits"]), condition["value"]),
                        tuple(cls._from_dict(block) for block in blocks),
                    )
                )
            return cls(
                payload["num_qubits"],
                tuple(ops),
                payload["num_clbits"],
                decode(payload["global_phase"]),
            )
        except ValidationError:
            raise
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError) as exc:
            raise ValidationError("Malformed OpenQML IR.") from exc

    @classmethod
    def from_json(
        cls,
        text: str,
        *,
        max_bytes=8_000_000,
        max_operations=100_000,
        max_depth=DEFAULT_CIRCUIT_DEPTH,
        max_matrix_qubits=10,
        max_matrix_entries=1_048_576,
        max_register_bits=None,
    ) -> Circuit:
        from ._serialization import load_json

        return cls.from_dict(
            load_json(text, max_bytes),
            max_operations=max_operations,
            max_depth=max_depth,
            max_matrix_qubits=max_matrix_qubits,
            max_matrix_entries=max_matrix_entries,
            max_register_bits=max_register_bits,
        )


class CircuitBuilder(_CircuitGates):
    """Mutable O(1)-amortized appends followed by an O(n) immutable build.

    Gate methods mutate this builder and return it. build() takes an independent
    Circuit snapshot; later edits never change a previously built circuit.
    append/extend require declared classical bits, while measure/if_else grow
    the register as their immutable Circuit counterparts do.
    """

    def __init__(self, num_qubits, *, num_clbits=0, global_phase=0):
        self._num_qubits = integer(num_qubits, "num_qubits", 1)
        self._num_clbits = integer(num_clbits, "num_clbits")
        self._global_phase = expression(global_phase)
        self._operations = []

    @property
    def num_qubits(self):
        return self._num_qubits

    @property
    def num_clbits(self):
        return self._num_clbits

    @property
    def global_phase(self):
        return self._global_phase

    @property
    def operations(self):
        """Return an immutable O(n) snapshot of the operation buffer."""
        return tuple(self._operations)

    @classmethod
    def from_circuit(cls, circuit):
        if not isinstance(circuit, Circuit):
            raise ValidationError("CircuitBuilder.from_circuit requires a Circuit.")
        result = cls(
            circuit.num_qubits, num_clbits=circuit.num_clbits, global_phase=circuit.global_phase
        )
        result._operations.extend(circuit.operations)
        return result

    def append(self, operation):
        _validate_operation(operation, self.num_qubits, self.num_clbits)
        self._operations.append(operation)
        return self

    def extend(self, operations):
        pending = _operation_items(operations)
        for op in pending:
            _validate_operation(op, self.num_qubits, self.num_clbits)
        self._operations.extend(pending)
        return self

    def _append_with_bits(self, operation, width):
        _validate_operation(operation, self.num_qubits, width)
        self._num_clbits = width
        self._operations.append(operation)
        return self

    def measure(self, qubit, cbit=None):
        cbit = integer(qubit if cbit is None else cbit, "classical bit")
        return self._append_with_bits(
            Operation("measure", (qubit,), clbits=(cbit,)), max(self.num_clbits, cbit + 1)
        )

    def classical_set(self, cbit, value):
        cbit = integer(cbit, "classical bit")
        return self._append_with_bits(
            Operation("classical_set", (), (expression(value),), (cbit,)),
            max(self.num_clbits, cbit + 1),
        )

    def measure_all(self):
        self._num_clbits = max(self.num_clbits, self.num_qubits)
        self._operations.extend(
            Operation("measure", (q,), clbits=(q,)) for q in range(self.num_qubits)
        )
        return self

    def if_else(self, condition, when_true, when_false=None):
        if not isinstance(condition, ClassicalCondition):
            raise ValidationError("Use ClassicalCondition(bits, value) for if_else.")
        when_false = Circuit(self.num_qubits) if when_false is None else when_false
        if not isinstance(when_true, Circuit) or not isinstance(when_false, Circuit):
            raise ValidationError("Branch bodies must be Circuit instances.")
        width = max(
            self.num_clbits, max(condition.bits) + 1, when_true.num_clbits, when_false.num_clbits
        )
        return self._append_with_bits(
            Operation("if_else", (), condition=condition, blocks=(when_true, when_false)), width
        )

    def with_global_phase(self, phase):
        self._global_phase = expression(phase)
        return self

    def build(self):
        return Circuit(self.num_qubits, tuple(self._operations), self.num_clbits, self.global_phase)
