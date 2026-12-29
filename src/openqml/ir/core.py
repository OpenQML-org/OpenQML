"""Versioned, immutable quantum circuit IR. Wire zero is the most significant bit."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Set
from dataclasses import FrozenInstanceError, dataclass, replace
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
_PARAM_CHANNEL_GATES = CHANNEL_GATES - {"kraus"}
GATES.update({name: (1, 1) for name in _PARAM_CHANNEL_GATES})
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

_SIMPLE_UNITARY_GATES = UNITARY_GATES - {"unitary"}
_PLAIN_GATES = _SIMPLE_UNITARY_GATES | frozenset({"barrier", "reset", "measure"})
_CLBIT_GATES = frozenset({"measure", "classical_set"})
_ZERO_QUBIT_GATES = LOOP_OPERATIONS | frozenset({"if_else", "classical_set", "index_error"})
_EFFECT_EXEMPT_GATES = UNITARY_GATES | frozenset({"barrier"})

# Fast-path adjoint tables matching compiler.inverse on PORTABLE_BASIS | {"barrier"}.
_FAST_INVERSE_BASIS = (GATES_V1 | frozenset({"unitary"})) - frozenset({"measure"})
_FAST_SELF_INVERSE = frozenset(
    {"id", "x", "y", "z", "h", "cx", "cy", "cz", "swap", "ccx", "barrier"}
)
_FAST_ADJOINT = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg"}
_FAST_ROTATIONS = frozenset({"rx", "ry", "rz", "p", "rxx", "ryy", "rzz"})

# Precomputed IR schema field sets for O(1) dict-key checks in _from_dict.
_CIRCUIT_FIELDS = frozenset(
    {"schema", "version", "bit_order", "num_qubits", "num_clbits", "global_phase", "operations"}
)
_VALID_VERSIONS = frozenset({1, 2, 3, 4, 5, 6, IR_VERSION})
_OP_FIELDS_V1_2 = frozenset({"name", "qubits", "clbits", "params"})
_OP_FIELDS_V3 = frozenset({"name", "qubits", "clbits", "params", "matrix"})
_OP_FIELDS_V4_PLUS = frozenset(
    {"name", "qubits", "clbits", "params", "matrix", "kraus", "condition", "blocks"}
)
_COND_FIELDS = frozenset({"bits", "value"})

_obj_new = object.__new__
_obj_setattr = object.__setattr__
_PARAM_EXPR_CACHE: dict[str, Expression] = {}


def _fast_expression(value):
    t = type(value)
    if t is Expression:
        return value
    if t is Parameter:
        name = value.name
        cached = _PARAM_EXPR_CACHE.get(name)
        if cached is not None:
            return cached
        expr = expression(value)
        if len(_PARAM_EXPR_CACHE) < 4096:
            _PARAM_EXPR_CACHE[name] = expr
        return expr
    return expression(value)


def integer(value, label: str, minimum: int = 0) -> int:
    if type(value) is int:
        if value >= minimum:
            return value
        raise ValidationError(f"{label} must be an integer >= {minimum}.")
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


@dataclass(frozen=True, slots=True)
class ClassicalCondition:
    """Equality against classical bits in least-significant-bit-first order."""

    bits: tuple[int, ...]
    value: int = 1

    def __post_init__(self):
        raw_bits = self.bits
        if type(raw_bits) is tuple and len(raw_bits) == 1:
            b0 = raw_bits[0]
            bits = raw_bits if (type(b0) is int and b0 >= 0) else (integer(b0, "condition bit"),)
        else:
            bits = tuple(integer(bit, "condition bit") for bit in raw_bits)
        raw_val = self.value
        value = (
            raw_val
            if (type(raw_val) is int and raw_val >= 0)
            else integer(raw_val, "condition value")
        )
        n_bits = len(bits)
        if not n_bits or (n_bits > 1 and len(set(bits)) != n_bits) or value.bit_length() > n_bits:
            raise ValidationError("A condition needs unique bits and a value fitting those bits.")
        if bits is not raw_bits:
            _cc_set_bits(self, bits)
        if value is not raw_val:
            _cc_set_value(self, value)

    def matches(self, ones):
        val = self.value
        for i, bit in enumerate(self.bits):
            if (bit in ones) != bool((val >> i) & 1):
                return False
        return True


_cc_set_bits = ClassicalCondition.bits.__set__
_cc_set_value = ClassicalCondition.value.__set__


def _fast_condition(bits: tuple[int, ...], value: int) -> ClassicalCondition:
    cond = _obj_new(ClassicalCondition)
    _cc_set_bits(cond, bits)
    _cc_set_value(cond, value)
    return cond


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

    def __setstate__(self, state):
        entries = (
            state.items()
            if isinstance(state, dict)
            else zip(self.__dataclass_fields__, state, strict=True)
        )
        for name, value in entries:
            _obj_setattr(self, name, value)

    def __post_init__(self):
        name = self.name
        if type(name) is str:
            spec = GATES.get(name)
            if spec is None:
                raise ValidationError(f"Unknown gate {name!r}.")
        else:
            if not isinstance(name, str) or name not in GATES:
                raise ValidationError(f"Unknown gate {name!r}.")
            name = str.__str__(name)
            _obj_setattr(self, "name", name)
            spec = GATES[name]

        arity, nparams = spec

        # Validate qubits with zero-allocation fast paths for 1/2/3-qubit gates.
        raw_qubits = self.qubits
        if type(raw_qubits) is tuple:
            nq = len(raw_qubits)
            if nq == 1:
                q0 = raw_qubits[0]
                if type(q0) is int and q0 >= 0:
                    qubits = raw_qubits
                else:
                    qubits = (integer(q0, "qubit"),)
            elif nq == 2:
                q0, q1 = raw_qubits
                if type(q0) is int and type(q1) is int and q0 >= 0 and q1 >= 0:
                    qubits = raw_qubits
                else:
                    qubits = (integer(q0, "qubit"), integer(q1, "qubit"))
            elif nq == 0:
                qubits = raw_qubits
            elif nq == 3:
                q0, q1, q2 = raw_qubits
                if (
                    type(q0) is int
                    and type(q1) is int
                    and type(q2) is int
                    and q0 >= 0
                    and q1 >= 0
                    and q2 >= 0
                ):
                    qubits = raw_qubits
                else:
                    qubits = (
                        integer(q0, "qubit"),
                        integer(q1, "qubit"),
                        integer(q2, "qubit"),
                    )
            else:
                qubits = tuple(integer(q, "qubit") for q in raw_qubits)
        else:
            qubits = tuple(integer(q, "qubit") for q in raw_qubits)
            nq = len(qubits)

        # Validate clbits with zero-allocation fast path for empty tuple.
        raw_clbits = self.clbits
        if raw_clbits == () and type(raw_clbits) is tuple:
            clbits = raw_clbits
            nc = 0
        else:
            clbits = tuple(integer(c, "classical bit") for c in raw_clbits)
            nc = len(clbits)

        if (not nq and name not in _ZERO_QUBIT_GATES) or (arity is not None and nq != arity):
            raise ValidationError(f"{name} expects {arity or 'one or more'} qubits.")
        if nq == 2:
            if qubits[0] == qubits[1]:
                raise ValidationError("An operation cannot use the same qubit twice.")
        elif nq == 3:
            if qubits[0] == qubits[1] or qubits[0] == qubits[2] or qubits[1] == qubits[2]:
                raise ValidationError("An operation cannot use the same qubit twice.")
        elif nq > 3 and len(set(qubits)) != nq:
            raise ValidationError("An operation cannot use the same qubit twice.")

        raw_params = self.params
        if len(raw_params) != nparams:
            raise ValidationError(f"{name} expects {nparams} parameters.")
        if nc != (1 if name in _CLBIT_GATES else 0):
            raise ValidationError("Measurement and classical_set require one classical target bit.")

        if qubits is not raw_qubits:
            _obj_setattr(self, "qubits", qubits)
        if clbits is not raw_clbits:
            _obj_setattr(self, "clbits", clbits)

        # Validate/coerce params with fast paths for 0 and 1 parameter.
        if nparams == 0:
            if type(raw_params) is not tuple:
                _obj_setattr(self, "params", ())
        elif nparams == 1:
            p0 = raw_params[0]
            if type(p0) is Expression:
                if type(raw_params) is not tuple:
                    _obj_setattr(self, "params", (p0,))
            else:
                _obj_setattr(self, "params", (_fast_expression(p0),))
        else:
            params = tuple(_fast_expression(p) for p in raw_params)
            _obj_setattr(self, "params", params)

        # Fast exit for standard unitary / barrier / reset / measure gates.
        if name in _PLAIN_GATES:
            if self.matrix is not None:
                raise ValidationError("Only unitary operations contain a matrix payload.")
            if self.kraus is not None:
                raise ValidationError("Only kraus operations have Kraus payloads.")
            blocks = self.blocks
            if type(blocks) is not tuple:
                blocks = tuple(blocks)
                _obj_setattr(self, "blocks", blocks)
            if self.condition is not None or blocks:
                raise ValidationError("Only if_else and while_loop have conditions or blocks.")
            return

        if name == "classical_set" and (
            not self.params[0].is_affine
            or self.params[0].parameters
            or self.params[0].constant not in {0, 1}
        ):
            raise ValidationError("classical_set requires a constant bit value zero or one.")
        if name == "unitary":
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
            _obj_setattr(self, "matrix", tuple(tuple(complex(x) for x in row) for row in value))
        elif self.matrix is not None:
            raise ValidationError("Only unitary operations contain a matrix payload.")
        if name == "kraus":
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
            _obj_setattr(
                self,
                "kraus",
                tuple(tuple(tuple(complex(z) for z in row) for row in matrix) for matrix in value),
            )
        elif self.kraus is not None:
            raise ValidationError("Only kraus operations have Kraus payloads.")
        blocks = self.blocks
        if type(blocks) is not tuple:
            blocks = tuple(blocks)
            _obj_setattr(self, "blocks", blocks)
        if name == "if_else":
            if (
                not isinstance(self.condition, ClassicalCondition)
                or len(blocks) != 2
                or any(not isinstance(b, Circuit) for b in blocks)
            ):
                raise ValidationError("if_else needs a ClassicalCondition and two Circuit blocks.")
        elif name == "while_loop":
            if (
                len(blocks) != 1
                or not isinstance(blocks[0], Circuit)
                or (
                    self.condition is not None
                    and not isinstance(self.condition, ClassicalCondition)
                )
            ):
                raise ValidationError("while_loop requires a Circuit body and a condition or None.")
        elif self.condition is not None or blocks:
            raise ValidationError("Only if_else and while_loop have conditions or blocks.")
        if name in _PARAM_CHANNEL_GATES and not self.params[0].parameters:
            probability = self.params[0].evaluate({})
            if not 0 <= probability <= 1:
                raise ValidationError("Channel probability must lie in [0, 1].")


def _fast_op(
    name: str,
    qubits: tuple[int, ...],
    params: tuple[Expression, ...] = (),
    clbits: tuple[int, ...] = (),
    matrix=None,
    kraus=None,
    condition=None,
    blocks: tuple[Circuit, ...] = (),
) -> Operation:
    op = _obj_new(Operation)
    _obj_setattr(op, "name", name)
    _obj_setattr(op, "qubits", qubits)
    _obj_setattr(op, "params", params)
    _obj_setattr(op, "clbits", clbits)
    _obj_setattr(op, "matrix", matrix)
    _obj_setattr(op, "kraus", kraus)
    _obj_setattr(op, "condition", condition)
    _obj_setattr(op, "blocks", blocks)
    return op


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
        return self.append(
            Operation(name, qubits, params if type(params) is tuple else tuple(params))
        )

    def id(self, q):
        return self.append(Operation("id", (q,)))

    def x(self, q):
        return self.append(Operation("x", (q,)))

    def y(self, q):
        return self.append(Operation("y", (q,)))

    def z(self, q):
        return self.append(Operation("z", (q,)))

    def h(self, q):
        return self.append(Operation("h", (q,)))

    def s(self, q):
        return self.append(Operation("s", (q,)))

    def sdg(self, q):
        return self.append(Operation("sdg", (q,)))

    def t(self, q):
        return self.append(Operation("t", (q,)))

    def tdg(self, q):
        return self.append(Operation("tdg", (q,)))

    def sx(self, q):
        return self.append(Operation("sx", (q,)))

    def rx(self, angle, q):
        return self.append(Operation("rx", (q,), (angle,)))

    def ry(self, angle, q):
        return self.append(Operation("ry", (q,), (angle,)))

    def rz(self, angle, q):
        return self.append(Operation("rz", (q,), (angle,)))

    def p(self, angle, q):
        return self.append(Operation("p", (q,), (angle,)))

    def cx(self, control, target):
        return self.append(Operation("cx", (control, target)))

    def cy(self, control, target):
        return self.append(Operation("cy", (control, target)))

    def cz(self, control, target):
        return self.append(Operation("cz", (control, target)))

    def swap(self, a, b):
        return self.append(Operation("swap", (a, b)))

    def ccx(self, a, b, target):
        return self.append(Operation("ccx", (a, b, target)))

    def rxx(self, angle, a, b):
        return self.append(Operation("rxx", (a, b), (angle,)))

    def ryy(self, angle, a, b):
        return self.append(Operation("ryy", (a, b), (angle,)))

    def rzz(self, angle, a, b):
        return self.append(Operation("rzz", (a, b), (angle,)))

    def u(self, theta, phi, lam, q):
        return self.append(Operation("u", (q,), (theta, phi, lam)))

    def sxdg(self, q):
        return self.append(Operation("sxdg", (q,)))

    def cp(self, angle, control, target):
        return self.append(Operation("cp", (control, target), (angle,)))

    def crx(self, angle, control, target):
        return self.append(Operation("crx", (control, target), (angle,)))

    def cry(self, angle, control, target):
        return self.append(Operation("cry", (control, target), (angle,)))

    def crz(self, angle, control, target):
        return self.append(Operation("crz", (control, target), (angle,)))

    def ch(self, control, target):
        return self.append(Operation("ch", (control, target)))

    def cswap(self, control, a, b):
        return self.append(Operation("cswap", (control, a, b)))

    def iswap(self, a, b):
        return self.append(Operation("iswap", (a, b)))

    def unitary(self, matrix, *qubits):
        return self.append(Operation("unitary", qubits, matrix=matrix))

    def reset(self, q):
        return self.append(Operation("reset", (q,)))

    def amplitude_damping(self, probability, q):
        return self.append(Operation("amplitude_damping", (q,), (probability,)))

    def phase_damping(self, probability, q):
        return self.append(Operation("phase_damping", (q,), (probability,)))

    def depolarizing(self, probability, q):
        return self.append(Operation("depolarizing", (q,), (probability,)))

    def bit_flip(self, probability, q):
        return self.append(Operation("bit_flip", (q,), (probability,)))

    def phase_flip(self, probability, q):
        return self.append(Operation("phase_flip", (q,), (probability,)))

    def channel(self, kraus, *qubits):
        return self.append(Operation("kraus", qubits, kraus=kraus))

    def barrier(self, *qubits):
        return self.append(Operation("barrier", qubits or tuple(range(self.num_qubits))))


def _depth_frontier(width: int):
    """Store the depth of idle register entries implicitly on wide circuits."""
    return [0] * width if width <= 4096 else defaultdict(int)


def _validate_operation(op, num_qubits, num_clbits):
    if type(op) is not Operation and not isinstance(op, Operation):
        raise ValidationError("Circuit operations must be Operation objects.")
    qubits = op.qubits
    nq = len(qubits)
    if nq == 1:
        if qubits[0] >= num_qubits:
            raise ValidationError("Operation references an undeclared qubit.")
    elif nq == 2:
        if qubits[0] >= num_qubits or qubits[1] >= num_qubits:
            raise ValidationError("Operation references an undeclared qubit.")
    elif nq:
        for q in qubits:
            if q >= num_qubits:
                raise ValidationError("Operation references an undeclared qubit.")
    clbits = op.clbits
    if clbits:
        for c in clbits:
            if c >= num_clbits:
                raise ValidationError("Operation references an undeclared classical bit.")
    cond = op.condition
    if cond is not None:
        for c in cond.bits:
            if c >= num_clbits:
                raise ValidationError("Condition references an undeclared classical bit.")
    blocks = op.blocks
    if blocks:
        for b in blocks:
            if b.num_qubits != num_qubits or b.num_clbits > num_clbits:
                raise ValidationError(
                    "Blocks must share global quantum indices and fit classical storage."
                )


_DEFAULT_VALIDATE_OP = _validate_operation


def _validate_operations_batch(operations, num_qubits, num_clbits):
    if _validate_operation is not _DEFAULT_VALIDATE_OP:
        for op in operations:
            _validate_operation(op, num_qubits, num_clbits)
        return
    op_type = Operation
    for op in operations:
        if type(op) is not op_type and not isinstance(op, op_type):
            raise ValidationError("Circuit operations must be Operation objects.")
        qubits = op.qubits
        nq = len(qubits)
        if nq == 1:
            if qubits[0] >= num_qubits:
                raise ValidationError("Operation references an undeclared qubit.")
        elif nq == 2:
            if qubits[0] >= num_qubits or qubits[1] >= num_qubits:
                raise ValidationError("Operation references an undeclared qubit.")
        elif nq:
            for q in qubits:
                if q >= num_qubits:
                    raise ValidationError("Operation references an undeclared qubit.")
        clbits = op.clbits
        if clbits:
            for c in clbits:
                if c >= num_clbits:
                    raise ValidationError("Operation references an undeclared classical bit.")
        cond = op.condition
        if cond is not None:
            for c in cond.bits:
                if c >= num_clbits:
                    raise ValidationError("Condition references an undeclared classical bit.")
        blocks = op.blocks
        if blocks:
            for b in blocks:
                if b.num_qubits != num_qubits or b.num_clbits > num_clbits:
                    raise ValidationError(
                        "Blocks must share global quantum indices and fit classical storage."
                    )


def _operation_items(operations):
    if type(operations) is tuple:
        return operations
    try:
        return tuple(operations)
    except TypeError as exc:
        raise ValidationError("Operations require an iterable of Operation objects.") from exc


def _cache_attr(obj, name: str, value) -> None:
    from ..compute.kernel import _torch_compiling

    if _torch_compiling():
        return
    try:
        _obj_setattr(obj, name, value)
    except FrozenInstanceError:
        pass


def _spawn_circuit(num_qubits: int, buffer: OperationBuffer, num_clbits: int, global_phase):
    result = _obj_new(Circuit)
    _obj_setattr(result, "num_qubits", num_qubits)
    _obj_setattr(result, "num_clbits", num_clbits)
    _obj_setattr(result, "global_phase", global_phase)
    _obj_setattr(result, "_buffer", buffer)
    return result


@dataclass(frozen=True, init=False)
class Circuit(_CircuitGates):
    num_qubits: int
    operations: tuple[Operation, ...] = OperationView()
    num_clbits: int = 0
    global_phase: Expression = _ZERO_PHASE

    def __init__(self, num_qubits, operations=(), num_clbits=0, global_phase=_ZERO_PHASE):
        _obj_setattr(self, "num_qubits", num_qubits)
        _obj_setattr(self, "num_clbits", num_clbits)
        _obj_setattr(self, "global_phase", global_phase)
        _obj_setattr(self, "_buffer", OperationBuffer.from_tuple(_operation_items(operations)))
        self.__post_init__()

    def __post_init__(self):
        nq = self.num_qubits
        if type(nq) is not int or nq < 1:
            nq = integer(nq, "num_qubits", 1)
            _obj_setattr(self, "num_qubits", nq)
        nc = self.num_clbits
        if type(nc) is not int or nc < 0:
            nc = integer(nc, "num_clbits")
            _obj_setattr(self, "num_clbits", nc)
        gp = self.global_phase
        if type(gp) is not Expression:
            gp = expression(gp)
            _obj_setattr(self, "global_phase", gp)
        ops = self.operations
        if ops:
            _validate_operations_batch(ops, nq, nc)

    def _spawn(self, buffer, *, num_clbits=None, global_phase=None):
        width = self.num_clbits if num_clbits is None else num_clbits
        phase = self.global_phase if global_phase is None else global_phase
        if type(self) is not Circuit:
            return replace(self, operations=buffer.as_tuple(), num_clbits=width, global_phase=phase)
        result = _obj_new(Circuit)
        _obj_setattr(result, "num_qubits", self.num_qubits)
        _obj_setattr(result, "num_clbits", width)
        _obj_setattr(result, "global_phase", phase)
        _obj_setattr(result, "_buffer", buffer)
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
            for body in self._postorder_blocks():
                if getattr(body, "_hash_value", None) is None:
                    _cache_attr(
                        body,
                        "_hash_value",
                        hash(
                            (body.num_qubits, body.operations, body.num_clbits, body.global_phase)
                        ),
                    )
            cached = self._hash_value
        return cached

    def __eq__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        if self is other:
            return True
        pending, seen = [(self, other)], set()
        while pending:
            left, right = pending.pop()
            if left is right:
                continue
            pair = id(left), id(right)
            if pair in seen:
                continue
            seen.add(pair)
            if (
                left.num_qubits != right.num_qubits
                or left.num_clbits != right.num_clbits
                or left.global_phase != right.global_phase
                or left._buffer.size != right._buffer.size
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
                if a.blocks:
                    pending.extend(zip(a.blocks, b.blocks, strict=True))
        return True

    def _blocks(self):
        pending, seen = [self], set()
        while pending:
            body = pending.pop()
            key = id(body)
            if key not in seen:
                seen.add(key)
                yield body
                for op in body.operations:
                    if op.blocks:
                        pending.extend(op.blocks)

    def _unique_operations(self):
        for body in self._blocks():
            yield from body.operations

    @property
    def parameters(self) -> tuple[str, ...]:
        cached = getattr(self, "_parameter_names", None)
        if cached is not None:
            return cached
        names = set()
        gp_params = self.global_phase.parameters
        if gp_params:
            names.update(gp_params)
        pending = None
        for op in self.operations:
            params = op.params
            if params:
                if len(params) == 1:
                    p_names = params[0].parameters
                    if p_names:
                        names.update(p_names)
                else:
                    for p in params:
                        p_names = p.parameters
                        if p_names:
                            names.update(p_names)
            if op.blocks:
                if pending is None:
                    pending = list(op.blocks)
                else:
                    pending.extend(op.blocks)
        if pending is not None:
            seen = {id(self)}
            while pending:
                body = pending.pop()
                key = id(body)
                if key in seen:
                    continue
                seen.add(key)
                bp = body.global_phase.parameters
                if bp:
                    names.update(bp)
                for op in body.operations:
                    for p in op.params:
                        p_names = p.parameters
                        if p_names:
                            names.update(p_names)
                    if op.blocks:
                        pending.extend(op.blocks)
        result = tuple(sorted(names)) if names else ()
        _cache_attr(self, "_parameter_names", result)
        return result

    @property
    def has_measurements(self) -> bool:
        cached = getattr(self, "_has_measurements", None)
        if cached is not None:
            return cached
        found = False
        pending = None
        for op in self.operations:
            if op.name == "measure":
                found = True
                break
            if op.blocks:
                if pending is None:
                    pending = list(op.blocks)
                else:
                    pending.extend(op.blocks)
        if not found and pending is not None:
            seen = {id(self)}
            while pending:
                body = pending.pop()
                key = id(body)
                if key in seen:
                    continue
                seen.add(key)
                for op in body.operations:
                    if op.name == "measure":
                        found = True
                        pending.clear()
                        break
                    if op.blocks:
                        pending.extend(op.blocks)
        _cache_attr(self, "_has_measurements", found)
        return found

    @property
    def has_classical_outputs(self) -> bool:
        cached = getattr(self, "_has_classical_outputs", None)
        if cached is not None:
            return cached
        found = False
        pending = None
        for op in self.operations:
            if op.name in _CLBIT_GATES:
                found = True
                break
            if op.blocks:
                if pending is None:
                    pending = list(op.blocks)
                else:
                    pending.extend(op.blocks)
        if not found and pending is not None:
            seen = {id(self)}
            while pending:
                body = pending.pop()
                key = id(body)
                if key in seen:
                    continue
                seen.add(key)
                for op in body.operations:
                    if op.name in _CLBIT_GATES:
                        found = True
                        pending.clear()
                        break
                    if op.blocks:
                        pending.extend(op.blocks)
        _cache_attr(self, "_has_classical_outputs", found)
        return found

    @property
    def has_effects(self) -> bool:
        cached = getattr(self, "_has_effects", None)
        if cached is not None:
            return cached
        exempt = _EFFECT_EXEMPT_GATES
        found = False
        for op in self.operations:
            if op.name not in exempt:
                found = True
                break
        _cache_attr(self, "_has_effects", found)
        return found

    @property
    def has_runtime_control(self) -> bool:
        cached = getattr(self, "_has_runtime_control", None)
        if cached is not None:
            return cached
        found = False
        pending = None
        for op in self.operations:
            name = op.name
            if name in LOOP_OPERATIONS or name == "index_error":
                found = True
                break
            if op.blocks:
                if pending is None:
                    pending = list(op.blocks)
                else:
                    pending.extend(op.blocks)
        if not found and pending is not None:
            seen = {id(self)}
            while pending:
                body = pending.pop()
                key = id(body)
                if key in seen:
                    continue
                seen.add(key)
                for op in body.operations:
                    name = op.name
                    if name in LOOP_OPERATIONS or name == "index_error":
                        found = True
                        pending.clear()
                        break
                    if op.blocks:
                        pending.extend(op.blocks)
        _cache_attr(self, "_has_runtime_control", found)
        return found

    @property
    def active_wires(self) -> tuple[int, ...]:
        """Sorted tuple of unique qubit indices touched by this circuit."""
        cached = getattr(self, "_active_wires", None)
        if cached is not None:
            return cached
        ops = self.operations
        if not ops:
            result: tuple[int, ...] = ()
            _cache_attr(self, "_active_wires", result)
            return result
        nq = self.num_qubits
        if nq <= 4096:
            used = [False] * nq
            pending = None
            for op in ops:
                qubits = op.qubits
                ln = len(qubits)
                if ln == 1:
                    used[qubits[0]] = True
                elif ln == 2:
                    used[qubits[0]] = True
                    used[qubits[1]] = True
                elif ln:
                    for q in qubits:
                        used[q] = True
                if op.blocks:
                    if pending is None:
                        pending = list(op.blocks)
                    else:
                        pending.extend(op.blocks)
            if pending is not None:
                seen = {id(self)}
                while pending:
                    body = pending.pop()
                    key = id(body)
                    if key in seen:
                        continue
                    seen.add(key)
                    for op in body.operations:
                        for q in op.qubits:
                            used[q] = True
                        if op.blocks:
                            pending.extend(op.blocks)
            result = tuple(i for i, flag in enumerate(used) if flag)
        else:
            used_set: set[int] = set()
            for op in self._unique_operations():
                used_set.update(op.qubits)
            result = tuple(sorted(used_set))
        _cache_attr(self, "_active_wires", result)
        return result

    @property
    def gate_counts(self) -> dict[str, int]:
        """Mapping of operation name to occurrence count in top-level operations."""
        cached = getattr(self, "_gate_counts", None)
        if cached is None:
            counts: dict[str, int] = {}
            for op in self.operations:
                name = op.name
                counts[name] = counts.get(name, 0) + 1
            cached = counts
            _cache_attr(self, "_gate_counts", cached)
        return dict(cached)

    @property
    def qubit_interactions(self) -> frozenset[tuple[int, int]]:
        """Unique undirected qubit pairs coupled by multi-qubit operations."""
        cached = getattr(self, "_qubit_interactions", None)
        if cached is not None:
            return cached
        pairs: set[tuple[int, int]] = set()
        stack = [self]
        seen = {id(self)}
        while stack:
            curr = stack.pop()
            for op in curr.operations:
                if op.name == "barrier":
                    continue
                qubits = op.qubits
                ln = len(qubits)
                if ln == 2:
                    q0, q1 = qubits
                    pairs.add((q0, q1) if q0 < q1 else (q1, q0))
                elif ln > 2:
                    for i in range(ln):
                        qi = qubits[i]
                        for j in range(i + 1, ln):
                            qj = qubits[j]
                            pairs.add((qi, qj) if qi < qj else (qj, qi))
                if op.blocks:
                    for block in op.blocks:
                        bid = id(block)
                        if bid not in seen:
                            seen.add(bid)
                            stack.append(block)
        result = frozenset(pairs)
        _cache_attr(self, "_qubit_interactions", result)
        return result

    @property
    def depth(self) -> int:
        """ASAP circuit depth computed in a single O(G) pass over operations."""
        cached = getattr(self, "_depth_value", None)
        if cached is not None:
            return cached
        ops = self.operations
        if not ops:
            _cache_attr(self, "_depth_value", 0)
            return 0
        wire_depth = _depth_frontier(self.num_qubits)
        clbit_depth = None
        max_depth = 0
        for op in ops:
            qubits = op.qubits
            nq = len(qubits)
            if nq == 1:
                if op.name == "barrier":
                    continue
                if not op.clbits:
                    q0 = qubits[0]
                    nd = wire_depth[q0] + 1
                    wire_depth[q0] = nd
                    if nd > max_depth:
                        max_depth = nd
                    continue
            elif nq == 2:
                if op.name != "barrier":
                    q0 = qubits[0]
                    q1 = qubits[1]
                    d0 = wire_depth[q0]
                    d1 = wire_depth[q1]
                    nd = (d0 if d0 >= d1 else d1) + 1
                    wire_depth[q0] = nd
                    wire_depth[q1] = nd
                    if nd > max_depth:
                        max_depth = nd
                    continue
            if op.name == "barrier":
                sync = 0
                for q in qubits:
                    dq = wire_depth[q]
                    if dq > sync:
                        sync = dq
                for q in qubits:
                    wire_depth[q] = sync
                continue
            layer = 0
            for q in qubits:
                dq = wire_depth[q]
                if dq > layer:
                    layer = dq
            clbits = op.clbits
            cond = op.condition
            if clbits or cond is not None:
                if clbit_depth is None:
                    clbit_depth = _depth_frontier(self.num_clbits)
                for c in clbits:
                    dc = clbit_depth[c]
                    if dc > layer:
                        layer = dc
                if cond is not None:
                    for c in cond.bits:
                        dc = clbit_depth[c]
                        if dc > layer:
                            layer = dc
            blocks = op.blocks
            block_wires = None
            block_clbits = None
            if blocks:
                bw: set[int] = set()
                bc: set[int] = set()
                for b in blocks:
                    bw.update(b.active_wires)
                    for sub_op in b._unique_operations():
                        if sub_op.clbits:
                            bc.update(sub_op.clbits)
                        if sub_op.condition is not None:
                            bc.update(sub_op.condition.bits)
                block_wires = bw
                for q in bw:
                    dq = wire_depth[q]
                    if dq > layer:
                        layer = dq
                if bc:
                    block_clbits = bc
                    if clbit_depth is None:
                        clbit_depth = _depth_frontier(self.num_clbits)
                    for c in bc:
                        dc = clbit_depth[c]
                        if dc > layer:
                            layer = dc
            nd = layer + 1
            for q in qubits:
                wire_depth[q] = nd
            if block_wires:
                for q in block_wires:
                    wire_depth[q] = nd
            if clbit_depth is not None:
                for c in clbits:
                    clbit_depth[c] = nd
                if cond is not None:
                    for c in cond.bits:
                        clbit_depth[c] = nd
                if block_clbits:
                    for c in block_clbits:
                        clbit_depth[c] = nd
            if nd > max_depth:
                max_depth = nd
        _cache_attr(self, "_depth_value", max_depth)
        return max_depth

    @property
    def asap_layers(self) -> tuple[tuple[Operation, ...], ...]:
        """ASAP parallel operation layers computed in a single O(G) pass."""
        cached = getattr(self, "_asap_layers", None)
        if cached is not None:
            return cached
        ops = self.operations
        if not ops:
            result: tuple[tuple[Operation, ...], ...] = ()
            _cache_attr(self, "_asap_layers", result)
            _cache_attr(self, "_depth_value", 0)
            return result
        wire_depth = _depth_frontier(self.num_qubits)
        clbit_depth = None
        layers: list[list[Operation]] = []
        for op in ops:
            qubits = op.qubits
            nq = len(qubits)
            if nq == 1:
                if op.name == "barrier":
                    continue
                if not op.clbits:
                    q0 = qubits[0]
                    d = wire_depth[q0]
                    wire_depth[q0] = d + 1
                    if d == len(layers):
                        layers.append([op])
                    else:
                        layers[d].append(op)
                    continue
            elif nq == 2:
                if op.name != "barrier":
                    q0 = qubits[0]
                    q1 = qubits[1]
                    d0 = wire_depth[q0]
                    d1 = wire_depth[q1]
                    d = d0 if d0 >= d1 else d1
                    nd = d + 1
                    wire_depth[q0] = nd
                    wire_depth[q1] = nd
                    if d == len(layers):
                        layers.append([op])
                    else:
                        layers[d].append(op)
                    continue
            if op.name == "barrier":
                sync = 0
                for q in qubits:
                    dq = wire_depth[q]
                    if dq > sync:
                        sync = dq
                for q in qubits:
                    wire_depth[q] = sync
                continue
            d = 0
            for q in qubits:
                dq = wire_depth[q]
                if dq > d:
                    d = dq
            clbits = op.clbits
            cond = op.condition
            if clbits or cond is not None:
                if clbit_depth is None:
                    clbit_depth = _depth_frontier(self.num_clbits)
                for c in clbits:
                    dc = clbit_depth[c]
                    if dc > d:
                        d = dc
                if cond is not None:
                    for c in cond.bits:
                        dc = clbit_depth[c]
                        if dc > d:
                            d = dc
            blocks = op.blocks
            block_wires = None
            block_clbits = None
            if blocks:
                bw: set[int] = set()
                bc: set[int] = set()
                for b in blocks:
                    bw.update(b.active_wires)
                    for sub_op in b._unique_operations():
                        if sub_op.clbits:
                            bc.update(sub_op.clbits)
                        if sub_op.condition is not None:
                            bc.update(sub_op.condition.bits)
                block_wires = bw
                for q in bw:
                    dq = wire_depth[q]
                    if dq > d:
                        d = dq
                if bc:
                    block_clbits = bc
                    if clbit_depth is None:
                        clbit_depth = _depth_frontier(self.num_clbits)
                    for c in bc:
                        dc = clbit_depth[c]
                        if dc > d:
                            d = dc
            nd = d + 1
            for q in qubits:
                wire_depth[q] = nd
            if block_wires:
                for q in block_wires:
                    wire_depth[q] = nd
            if clbit_depth is not None:
                for c in clbits:
                    clbit_depth[c] = nd
                if cond is not None:
                    for c in cond.bits:
                        clbit_depth[c] = nd
                if block_clbits:
                    for c in block_clbits:
                        clbit_depth[c] = nd
            while len(layers) <= d:
                layers.append([])
            layers[d].append(op)
        result = tuple(tuple(layer) for layer in layers)
        _cache_attr(self, "_asap_layers", result)
        _cache_attr(self, "_depth_value", len(result))
        return result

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
            if op.blocks:
                pending.extend(
                    (path + (i,), iter(enumerate(op.blocks[i].operations)))
                    for i in reversed(range(len(op.blocks)))
                )

    def _postorder_blocks(self):
        """Visit shared immutable block graphs once, detecting actual cycles."""
        pending, active, seen = [(self, False)], set(), set()
        while pending:
            body, ready = pending.pop()
            key = id(body)
            if key in seen:
                continue
            if ready:
                active.remove(key)
                seen.add(key)
                yield body
                continue
            if key in active:
                raise ValidationError("Circuit contains a cyclic control block.")
            active.add(key)
            pending.append((body, True))
            pending.extend(
                (block, False) for op in reversed(body.operations) for block in reversed(op.blocks)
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
            ops = current.operations
            if op_idx >= len(ops):
                raise ValidationError(
                    f"Operation index {op_idx} out of range for circuit with {len(ops)} operations."
                )
            op = ops[op_idx]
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
            ops = circuit.operations
            if op_idx >= len(ops):
                raise ValidationError(
                    f"Operation index {op_idx} out of range for circuit with {len(ops)} operations."
                )
            operations = list(ops)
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
        if operations:
            _validate_operations_batch(operations, self.num_qubits, self.num_clbits)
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

        # Detect identity maps to enable zero-allocation fast path.
        q_is_id = quantum is None or all(quantum[i] == i for i in range(other.num_qubits))
        c_is_id = classical is None or all(classical[i] == i for i in range(other.num_clbits))

        other_ops = other.operations
        if q_is_id and c_is_id:
            if other.num_qubits == self.num_qubits or not any(op.blocks for op in other_ops):
                if _validate_operation is not _DEFAULT_VALIDATE_OP:
                    for operation in other_ops:
                        _validate_operation(operation, self.num_qubits, width)
                return self._spawn(
                    self._buffer.extend(other_ops),
                    num_clbits=width,
                    global_phase=self.global_phase + other.global_phase,
                )

        cache = {}
        dest_nq = self.num_qubits

        def _remap_ops(ops):
            out = []
            append_out = out.append
            for op in ops:
                oq = op.qubits
                if q_is_id:
                    nq = oq
                else:
                    ln = len(oq)
                    if ln == 1:
                        nq = (quantum[oq[0]],)
                    elif ln == 2:
                        nq = (quantum[oq[0]], quantum[oq[1]])
                    elif ln == 0:
                        nq = ()
                    elif ln == 3:
                        nq = (quantum[oq[0]], quantum[oq[1]], quantum[oq[2]])
                    else:
                        nq = tuple(quantum[q] for q in oq)

                oc = op.clbits
                if not oc or c_is_id:
                    nc = oc
                elif len(oc) == 1:
                    nc = (classical[oc[0]],)
                else:
                    nc = tuple(classical[c] for c in oc)

                ocond = op.condition
                if ocond is None or c_is_id:
                    ncond = ocond
                else:
                    ncond = _fast_condition(tuple(classical[c] for c in ocond.bits), ocond.value)

                ob = op.blocks
                if ob:
                    nb = tuple(cache[id(b)] for b in ob)
                else:
                    nb = ()

                if nq is oq and nc is oc and ncond is ocond and nb is ob:
                    append_out(op)
                else:
                    append_out(_fast_op(op.name, nq, op.params, nc, op.matrix, op.kraus, ncond, nb))
            return tuple(out)

        for body in other._postorder_blocks():
            if body is not other:
                mapped_ops = _remap_ops(body.operations)
                cache[id(body)] = _spawn_circuit(
                    dest_nq, OperationBuffer.from_tuple(mapped_ops), width, body.global_phase
                )
        mapped = _remap_ops(other_ops)
        if _validate_operation is not _DEFAULT_VALIDATE_OP:
            for operation in mapped:
                _validate_operation(operation, dest_nq, width)
        return self._spawn(
            self._buffer.extend(mapped),
            num_clbits=width,
            global_phase=self.global_phase + other.global_phase,
        )

    def inverse(self) -> Circuit:
        """Return an exact inverse; measurement has no unitary inverse."""
        if self.has_effects:
            raise ValidationError(
                "Quantum channels, reset, measurement and classical control have no unitary "
                "inverse."
            )
        ops = self.operations
        if len(ops) <= 100_000:
            fast_basis = _FAST_INVERSE_BASIS
            self_inv = _FAST_SELF_INVERSE
            adjoint = _FAST_ADJOINT
            rotations = _FAST_ROTATIONS
            out = []
            append_out = out.append
            neg_memo: dict[Expression, Expression] = {}
            fast_ok = True
            for op in reversed(ops):
                name = op.name
                if name in self_inv:
                    append_out(op)
                elif name in rotations:
                    p0 = op.params[0]
                    neg = neg_memo.get(p0)
                    if neg is None:
                        neg = -p0
                        neg_memo[p0] = neg
                    append_out(_fast_op(name, op.qubits, (neg,)))
                elif name in adjoint:
                    append_out(_fast_op(adjoint[name], op.qubits))
                elif name == "unitary":
                    mat = op.matrix
                    inv_mat = tuple(
                        tuple(z.conjugate() for z in col) for col in zip(*mat, strict=False)
                    )
                    append_out(_fast_op("unitary", op.qubits, matrix=inv_mat))
                elif name not in fast_basis:
                    fast_ok = False
                    break
                else:
                    fast_ok = False
                    break
            if fast_ok:
                return self._spawn(
                    OperationBuffer.from_tuple(tuple(out)),
                    global_phase=-self.global_phase,
                )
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
        cache = {}
        simple_unitary = _SIMPLE_UNITARY_GATES
        expr_type = Expression

        for body in self._postorder_blocks():
            key = id(body)
            body_ops = body.operations
            operations = []
            append_op = operations.append
            any_changed = False
            for op in body_ops:
                old_params = op.params
                old_blocks = op.blocks
                if not old_params and not old_blocks:
                    append_op(op)
                    continue
                if not old_params:
                    params = old_params
                    p_changed = False
                elif len(old_params) == 1:
                    p0 = old_params[0]
                    np0 = transform(p0)
                    if np0 is p0:
                        params = old_params
                        p_changed = False
                    else:
                        params = (np0,)
                        p_changed = True
                else:
                    params = tuple(transform(p) for p in old_params)
                    p_changed = any(a is not b for a, b in zip(params, old_params, strict=True))

                if not old_blocks:
                    blocks = old_blocks
                    b_changed = False
                else:
                    blocks = tuple(cache[id(block)] for block in old_blocks)
                    b_changed = any(
                        new is not old for new, old in zip(blocks, old_blocks, strict=True)
                    )

                if not p_changed and not b_changed:
                    append_op(op)
                else:
                    any_changed = True
                    if (
                        not b_changed
                        and op.name in simple_unitary
                        and all(type(p) is expr_type for p in params)
                    ):
                        append_op(
                            _fast_op(
                                op.name,
                                op.qubits,
                                params,
                                op.clbits,
                                op.matrix,
                                op.kraus,
                                op.condition,
                                old_blocks,
                            )
                        )
                    else:
                        # Keep unchanged matrices/channels intact and validate
                        # any changed channel probability or classical_set value.
                        append_op(replace(op, params=params, blocks=blocks))
            phase = transform(body.global_phase)
            if not any_changed and phase is body.global_phase:
                result = body
            elif type(phase) is expr_type and _validate_operation is _DEFAULT_VALIDATE_OP:
                result = body._spawn(
                    OperationBuffer.from_tuple(tuple(operations)), global_phase=phase
                )
            else:
                result = replace(body, operations=tuple(operations), global_phase=phase)
            cache[key] = result

        return cache[id(self)]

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
        append_kept = kept.append
        unitary_gates = UNITARY_GATES
        for op in self.operations:
            name = op.name
            if name == "measure":
                seen = True
                continue
            if name != "barrier":
                if name not in unitary_gates:
                    raise ValidationError(
                        "Nonunitary effects have no pure unitary output. Use density_matrix()."
                    )
                if seen:
                    raise ValidationError("Mid-circuit measurement is not supported by execution.")
            append_kept(op)
        if not seen and not self.num_clbits:
            return self
        return self._spawn(OperationBuffer.from_tuple(tuple(kept)), num_clbits=0)

    def to_dict(self, *, max_operations=None, max_depth=DEFAULT_CIRCUIT_DEPTH) -> dict:
        from ._serialization import circuit_operation_budget
        from .compiler import _check_circuit_limits

        _check_circuit_limits(
            self, max_operations=circuit_operation_budget(max_operations), max_depth=max_depth
        )
        return self._to_dict()

    def _to_dict(self) -> dict:
        versions = {}
        for body in self._postorder_blocks():
            version = 5
            for op in body.operations:
                if op.name == "index_error":
                    version = IR_VERSION
                elif op.name in LOOP_OPERATIONS:
                    version = max(version, 6)
                for block in op.blocks:
                    version = max(version, versions[id(block)])
            versions[id(body)] = version
        result = {}
        pending = [(self, result)]
        while pending:
            body, target = pending.pop()
            operations = []
            target.update(
                schema="openqml.ir",
                version=versions[id(body)],
                bit_order="q0-msb",
                num_qubits=body.num_qubits,
                num_clbits=body.num_clbits,
                global_phase=body.global_phase.to_dict(),
                operations=operations,
            )
            for op in body.operations:
                blocks = [{} for _ in op.blocks]
                operations.append(
                    {
                        "name": op.name,
                        "qubits": list(op.qubits),
                        "clbits": list(op.clbits),
                        "params": [p.to_dict() for p in op.params] if op.params else [],
                        "matrix": None
                        if op.matrix is None
                        else [[[z.real, z.imag] for z in row] for row in op.matrix],
                        "kraus": None
                        if op.kraus is None
                        else [
                            [[[z.real, z.imag] for z in row] for row in matrix]
                            for matrix in op.kraus
                        ],
                        "condition": None
                        if op.condition is None
                        else {"bits": list(op.condition.bits), "value": op.condition.value},
                        "blocks": blocks,
                    }
                )
                pending.extend(zip(op.blocks, blocks, strict=True))
        return result

    def to_json(self, *, indent: int | None = 2, max_bytes: int | None = None) -> str:
        from ._serialization import bounded_circuit_json, resolve_serialization_limit

        return bounded_circuit_json(self, resolve_serialization_limit(max_bytes), indent=indent)

    @classmethod
    def from_dict(
        cls,
        payload: dict,
        *,
        max_operations=None,
        max_depth=DEFAULT_CIRCUIT_DEPTH,
        max_matrix_qubits=None,
        max_matrix_entries=None,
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
        decoded, pending = {}, [(payload, False)]
        while pending:
            body, ready = pending.pop()
            key = id(body)
            if key in decoded:
                continue
            if ready:
                decoded[key] = cls._decode_body(body, decoded)
            else:
                pending.append((body, True))
                pending.extend(
                    (block, False)
                    for op in reversed(body["operations"])
                    for block in reversed(op.get("blocks", []))
                )
        return decoded[id(payload)]

    @classmethod
    def _decode_body(cls, payload, decoded):
        try:
            if not isinstance(payload, dict) or payload.keys() != _CIRCUIT_FIELDS:
                raise ValidationError("Invalid IR fields.")
            version = payload["version"]
            if (
                payload["schema"] != "openqml.ir"
                or type(version) is not int
                or version not in _VALID_VERSIONS
                or payload["bit_order"] != "q0-msb"
            ):
                raise ValidationError("Unsupported IR schema, version, or bit order.")

            from_expr_dict = Expression.from_dict
            require_affine = version < 3

            def decode(p):
                value = from_expr_dict(p)
                if require_affine and not value.is_affine:
                    raise ValidationError("This IR schema does not support nonlinear expressions.")
                return value

            raw_ops = payload["operations"]
            if not isinstance(raw_ops, list):
                raise ValidationError("Operations must be a JSON array.")

            if version >= 4:
                expected_fields = _OP_FIELDS_V4_PLUS
            elif version == 3:
                expected_fields = _OP_FIELDS_V3
            else:
                expected_fields = _OP_FIELDS_V1_2

            ops = []
            append_op = ops.append
            for op in raw_ops:
                if not isinstance(op, dict) or op.keys() != expected_fields:
                    raise ValidationError("Invalid operation fields.")
                op_name = op["name"]
                if version < 7:
                    if version == 1 and op_name not in GATES_V1:
                        raise ValidationError("This IR schema does not support this operation.")
                    if version < 4 and op_name not in GATES_V3:
                        raise ValidationError(
                            "This IR schema does not support quantum effects and control blocks."
                        )
                    if version < 6 and op_name in LOOP_OPERATIONS:
                        raise ValidationError("Runtime control requires IR v6.")
                    if op_name == "index_error":
                        raise ValidationError("Runtime index errors require IR v7.")
                    if version < 5 and op_name not in GATES_V4:
                        raise ValidationError(
                            "This IR schema does not support classical assignment."
                        )
                    if version < 3 and op_name == "unitary":
                        raise ValidationError("This IR schema does not support matrix payloads.")
                raw_q = op["qubits"]
                raw_c = op["clbits"]
                raw_p = op["params"]
                if (
                    not isinstance(raw_q, list)
                    or not isinstance(raw_c, list)
                    or not isinstance(raw_p, list)
                ):
                    raise ValidationError("Operation operands and parameters must be JSON arrays.")
                condition = op.get("condition")
                if condition is not None and (
                    not isinstance(condition, dict)
                    or condition.keys() != _COND_FIELDS
                    or not isinstance(condition["bits"], list)
                ):
                    raise ValidationError("Invalid condition fields.")
                blocks = op.get("blocks")
                if blocks is None:
                    decoded_blocks = ()
                else:
                    if not isinstance(blocks, list):
                        raise ValidationError("Blocks must be a JSON array.")
                    if blocks:
                        for block in blocks:
                            if (
                                not isinstance(block, dict)
                                or type(block.get("version")) is not int
                                or block["version"] > version
                            ):
                                raise ValidationError(
                                    "An IR block version cannot exceed its parent version."
                                )
                        decoded_blocks = tuple(decoded[id(block)] for block in blocks)
                    else:
                        decoded_blocks = ()
                raw_mat = op.get("matrix")
                raw_kraus = op.get("kraus")
                append_op(
                    Operation(
                        op_name,
                        tuple(raw_q),
                        tuple(decode(p) for p in raw_p) if raw_p else (),
                        tuple(raw_c) if raw_c else (),
                        None
                        if raw_mat is None
                        else tuple(tuple(_decode_complex(z) for z in row) for row in raw_mat),
                        None
                        if raw_kraus is None
                        else tuple(
                            tuple(tuple(_decode_complex(z) for z in row) for row in matrix)
                            for matrix in raw_kraus
                        ),
                        None
                        if condition is None
                        else ClassicalCondition(tuple(condition["bits"]), condition["value"]),
                        decoded_blocks,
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
        max_bytes=None,
        max_operations=None,
        max_depth=DEFAULT_CIRCUIT_DEPTH,
        max_matrix_qubits=None,
        max_matrix_entries=None,
        max_register_bits=None,
    ) -> Circuit:
        from ._serialization import load_json, resolve_serialization_limit

        return cls.from_dict(
            load_json(text, resolve_serialization_limit(max_bytes)),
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

    __slots__ = ("_num_qubits", "_num_clbits", "_global_phase", "_operations")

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
        _validate_operation(operation, self._num_qubits, self._num_clbits)
        self._operations.append(operation)
        return self

    def extend(self, operations):
        pending = _operation_items(operations)
        if pending:
            _validate_operations_batch(pending, self._num_qubits, self._num_clbits)
            self._operations.extend(pending)
        return self

    def _append_with_bits(self, operation, width):
        _validate_operation(operation, self._num_qubits, width)
        self._num_clbits = width
        self._operations.append(operation)
        return self

    def measure(self, qubit, cbit=None):
        cbit = integer(qubit if cbit is None else cbit, "classical bit")
        return self._append_with_bits(
            Operation("measure", (qubit,), clbits=(cbit,)), max(self._num_clbits, cbit + 1)
        )

    def classical_set(self, cbit, value):
        cbit = integer(cbit, "classical bit")
        return self._append_with_bits(
            Operation("classical_set", (), (expression(value),), (cbit,)),
            max(self._num_clbits, cbit + 1),
        )

    def measure_all(self):
        self._num_clbits = max(self._num_clbits, self._num_qubits)
        self._operations.extend(
            Operation("measure", (q,), clbits=(q,)) for q in range(self._num_qubits)
        )
        return self

    def if_else(self, condition, when_true, when_false=None):
        if not isinstance(condition, ClassicalCondition):
            raise ValidationError("Use ClassicalCondition(bits, value) for if_else.")
        when_false = Circuit(self._num_qubits) if when_false is None else when_false
        if not isinstance(when_true, Circuit) or not isinstance(when_false, Circuit):
            raise ValidationError("Branch bodies must be Circuit instances.")
        width = max(
            self._num_clbits, max(condition.bits) + 1, when_true.num_clbits, when_false.num_clbits
        )
        return self._append_with_bits(
            Operation("if_else", (), condition=condition, blocks=(when_true, when_false)), width
        )

    def with_global_phase(self, phase):
        self._global_phase = expression(phase)
        return self

    def build(self):
        if _validate_operation is _DEFAULT_VALIDATE_OP:
            return _spawn_circuit(
                self._num_qubits,
                OperationBuffer.from_tuple(tuple(self._operations)),
                self._num_clbits,
                self._global_phase,
            )
        return Circuit(
            self._num_qubits, tuple(self._operations), self._num_clbits, self._global_phase
        )
