"""Exact expectation compilation by bounded symbolic Pauli propagation.

Background: Rudolph et al., https://arxiv.org/abs/2505.21606 and Monaco et al.,
https://arxiv.org/abs/2512.16674. This implementation uses no term truncation:
budget exhaustion is an explicit failure, never an approximate answer.
"""

import json
import math
from collections.abc import Mapping, Set
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from itertools import chain, product

import numpy as np

from ..compute._program import lower_program
from ..compute.kernel import _broadcast_shape, get_compute_kernel, memory_budget
from ..errors import ConversionError, Diagnostic, ResourceError, ValidationError, conversion_error
from ..ir._clifford import CLIFFORD_GATES as _CLIFFORD
from ..ir.compiler import _check_circuit_limits, circuit_stats, decompose
from ..ir.core import Circuit, integer
from ..ir.observables import Hamiltonian, PauliString, _masks
from ..ir.parameters import _postorder, real
from .dense import _FIXED, _I, _X, _Y, _Z, _TensorOps
from .readout import _backward_cone, _gate_index

_ROTATIONS = {"rx": "X", "ry": "Y", "rz": "Z", "p": "Z", "rxx": "X", "ryy": "Y", "rzz": "Z"}
_BASIS = _CLIFFORD | _ROTATIONS.keys()
_UNARY = frozenset({"sin", "cos", "tan", "exp", "log", "sqrt"})
_LEAVES = frozenset({"const", "param", "factor"})


def _limit(code, message, location="circuit"):
    return conversion_error(
        code, message, location, "Increase the explicit budget or use dense execution."
    )


@lru_cache(maxsize=len(_CLIFFORD))
def _clifford_table(name):
    """Small, fixed conjugation tables; no circuit values or state arrays cached."""
    unitary = _FIXED[name]
    width = int(math.log2(len(unitary)))
    # Tables use I, X, Z, Y digits.
    matrices = []
    for digits in product(range(4), repeat=width):
        matrix = np.asarray([[1]], dtype=complex)
        for digit in digits:
            matrix = np.kron(matrix, (_I, _X, _Z, _Y)[digit])
        matrices.append(matrix)
    result = []
    for matrix in matrices:
        transformed = get_compute_kernel().matmul(
            get_compute_kernel().matmul(unitary.conj().T, matrix), unitary
        )
        overlaps = np.real(
            [np.trace(get_compute_kernel().matmul(p, transformed)) / len(unitary) for p in matrices]
        )
        index = int(np.argmax(np.abs(overlaps)))
        sign = 1 if overlaps[index] > 0 else -1
        # This checks known constant Clifford identities, not user gate data.
        if not np.allclose(transformed, sign * matrices[index], atol=1e-12, rtol=0):
            raise ValidationError("Invalid internal Clifford conjugation rule.")
        result.append((index, sign))
    return tuple(result)


def _clifford(x, z, qubits, table):
    word = 0
    for q in qubits:
        word = (word << 2) | ((x >> q) & 1) | (((z >> q) & 1) << 1)
    mapped, sign = table[word]
    for q in reversed(qubits):
        digit, mapped = mapped & 3, mapped >> 2
        bit = 1 << q
        x = (x & ~bit) | ((digit & 1) << q)
        z = (z & ~bit) | (((digit >> 1) & 1) << q)
    return (x, z), sign


def _rotation_sign(gx, gz, x, z):
    # Canonical Hermitian words are i**popcount(x&z) X**x Z**z.
    exponent = (gx & gz).bit_count() + (x & z).bit_count()
    exponent -= ((gx ^ x) & (gz ^ z)).bit_count()
    exponent += 2 * (gz & x).bit_count() + 1  # i * generator * observable
    return 1 if exponent % 4 == 0 else -1


class _Arena:
    """Intern real scalar arithmetic, then remove unreachable coefficient paths."""

    def __init__(self, max_nodes):
        self.nodes, self.index, self.max_nodes = [], {}, max_nodes
        self.expressions = {}
        self.location = "circuit"
        self.zero, self.one = self.make(("const", 0.0)), self.make(("const", 1.0))

    def make(self, key):
        if key in self.index:
            return self.index[key]
        if len(self.nodes) >= self.max_nodes:
            raise _limit("PAULI_NODE_LIMIT", "Coefficient graph exceeds max_nodes.", self.location)
        index = len(self.nodes)
        self.nodes.append(key)
        self.index[key] = index
        return index

    def const(self, value):
        return self.make(("const", real(value)))

    def angle(self, value):
        pending = [(value, False)]
        while pending:
            if len(pending) > 2 * self.max_nodes:
                raise _limit(
                    "PAULI_NODE_LIMIT",
                    "Parameter expression traversal exceeds max_nodes.",
                    self.location,
                )
            current, ready = pending.pop()
            identity = id(current)
            if identity in self.expressions:
                continue
            if len(self.expressions) >= self.max_nodes:
                raise _limit(
                    "PAULI_NODE_LIMIT",
                    "Parameter expression graph exceeds max_nodes.",
                    self.location,
                )
            if current.op is None:
                result = self.const(current.constant)
                for name, coefficient in current.terms:
                    term = self.binary("mul", self.const(coefficient), self.make(("param", name)))
                    result = self.binary("add", result, term)
            elif not ready:
                pending.append((current, True))
                pending.extend((arg, False) for arg in reversed(current.args))
                continue
            else:
                args = tuple(self.expressions[id(arg)] for arg in current.args)
                result = (
                    self.trig(current.op, args[0])
                    if current.op in _UNARY
                    else self.binary(current.op, *args)
                )
            self.expressions[identity] = result
        return self.expressions[id(value)]

    def trig(self, name, value):
        node = self.nodes[value]
        if node[0] != "const":
            return self.make((name, value))
        try:
            return self.const(getattr(math, name)(node[1]))
        except (ArithmeticError, ValueError) as exc:
            raise ValidationError(
                "Compiled parameter expression is undefined over finite reals."
            ) from exc

    def binary(self, name, left, right):
        if name == "mul":
            if self.zero in (left, right):
                return self.zero
            if left == self.one:
                return right
            if right == self.one:
                return left
        elif name == "add":
            if left == self.zero:
                return right
            if right == self.zero:
                return left
        a, b = self.nodes[left], self.nodes[right]
        if a[0] == b[0] == "const":
            try:
                if name == "mul":
                    value = a[1] * b[1]
                elif name == "add":
                    value = a[1] + b[1]
                elif name == "div":
                    value = a[1] / b[1]
                else:
                    value = a[1] ** b[1]
                return self.const(value)
            except (ArithmeticError, ValueError) as exc:
                raise ValidationError(
                    "Compiled parameter expression is undefined over finite reals."
                ) from exc
        indices = sorted((left, right)) if name in {"add", "mul"} else (left, right)
        return self.make((name, *indices))

    def signed(self, value, sign):
        return value if sign == 1 else self.binary("mul", self.const(-1), value)

    def total(self, values):
        values = list(values)
        while len(values) > 1:
            values = [
                self.binary("add", values[i], values[i + 1]) for i in range(0, len(values) - 1, 2)
            ] + (values[-1:] if len(values) % 2 else [])
        return values[0] if values else self.zero

    def compact(self, roots):
        reached, pending = set(), list(roots)
        while pending:
            index = pending.pop()
            if index not in reached:
                reached.add(index)
                node = self.nodes[index]
                if node[0] not in _LEAVES:
                    pending.extend(node[1:])
        remap, nodes = {}, []
        for index in sorted(reached):
            node = self.nodes[index]
            remap[index] = len(nodes)
            nodes.append(node if node[0] in _LEAVES else (node[0], *(remap[i] for i in node[1:])))
        return tuple(nodes), tuple(remap[i] for i in roots)


def _compile(circuit, observables, max_terms, max_nodes, max_work, max_operations):
    _check_circuit_limits(circuit, max_operations=max_operations)
    if circuit.has_effects:
        raise conversion_error(
            "PAULI_EFFECTS_UNSUPPORTED",
            "Pauli compilation requires a unitary circuit without effects.",
        )
    if isinstance(observables, (str, bytes, Mapping, Set)):
        raise ValidationError("Pauli observables require an ordered iterable.")
    try:
        iterator = iter(observables)
    except TypeError as exc:
        raise ValidationError("Pauli observables require an ordered iterable.") from exc
    labels, collected, source_terms = {}, [], 0
    for ob in iterator:
        if len(collected) >= max_nodes:
            raise _limit("PAULI_NODE_LIMIT", "Output count exceeds max_nodes.")
        collected.append(ob)
        for term in ob.terms if isinstance(ob, Hamiltonian) else (ob,):
            source_terms += 1
            if source_terms > max_nodes:
                raise _limit("PAULI_NODE_LIMIT", "Source term count exceeds max_nodes.")
            if not isinstance(term, PauliString) or len(term.paulis) != circuit.num_qubits:
                raise ValidationError("Pauli observable width must match the circuit.")
            if term.coefficient:
                labels.setdefault(term.paulis, None)
    observables = tuple(collected)
    if not observables:
        raise ValidationError("Pauli compilation requires observables.")
    lowered = decompose(circuit, basis=_BASIS, max_operations=max_operations)
    operations = lowered.operations
    positions = _gate_index(operations) if len(operations) >= 64 else None
    arena, work, peak = _Arena(max_nodes), 0, 0
    prepared = []
    for op in operations:
        if op.name == "barrier":
            prepared.append(None)
        elif op.name in _CLIFFORD:
            prepared.append(("clifford", op.qubits, _clifford_table(op.name)))
        else:
            axis = _ROTATIONS[op.name]
            mask = sum(1 << q for q in op.qubits)
            prepared.append(
                ("rotation", mask if axis != "Z" else 0, mask if axis != "X" else 0, op.params[0])
            )
    for label in labels:
        word = _masks(label)
        if word == (0, 0):
            labels[label] = arena.one
            continue
        terms = {word: arena.one}
        peak = max(peak, 1)
        live = {q for q, value in enumerate(label) if value != "I"}
        for index in _backward_cone(operations, live, positions):
            op = prepared[index]
            arena.location = f"prepared.operations[{index}]"
            if len(terms) > max_work - work:
                raise _limit("PAULI_WORK_LIMIT", "Propagation exceeds max_work.", arena.location)
            work += len(terms)
            output = {}

            def emit(word, value, output=output):
                if value == arena.zero:
                    return
                if word in output:
                    output[word] = arena.binary("add", output[word], value)
                    if output[word] == arena.zero:
                        del output[word]
                else:
                    if len(output) >= max_terms:
                        raise _limit(
                            "PAULI_TERM_LIMIT", "Propagation exceeds max_terms.", arena.location
                        )
                    output[word] = value

            for (x, z), coefficient in terms.items():
                if op[0] == "clifford":
                    word, sign = _clifford(x, z, op[1], op[2])
                    emit(word, arena.signed(coefficient, sign))
                else:
                    _, gx, gz, angle = op
                    if ((gx & z).bit_count() + (gz & x).bit_count()) % 2 == 0:
                        emit((x, z), coefficient)
                    else:
                        leaf = arena.angle(angle)
                        emit((x, z), arena.binary("mul", coefficient, arena.trig("cos", leaf)))
                        second = arena.binary("mul", coefficient, arena.trig("sin", leaf))
                        emit((x ^ gx, z ^ gz), arena.signed(second, _rotation_sign(gx, gz, x, z)))
            terms = output
            peak = max(peak, len(terms))
        # Only I/Z words have a nonzero expectation in the all-zero state.
        labels[label] = arena.total(value for (x, _), value in terms.items() if x == 0)
    roots = tuple(
        arena.total(
            arena.binary("mul", arena.const(term.coefficient), labels[term.paulis])
            for term in (ob.terms if isinstance(ob, Hamiltonian) else (ob,))
            if term.coefficient
        )
        for ob in observables
    )
    nodes, roots = arena.compact(roots)
    return observables, nodes, roots, work, peak, len(arena.nodes), len(lowered.operations)


@dataclass(frozen=True, eq=False)
class PauliPlan:
    """Reusable real arithmetic for declared expectations from the all-zero state.

    No state vector, density matrix, bindings or framework tensors are retained.
    Native Torch/JAX evaluation supports higher derivatives. Compile budgets
    bound frontier terms, all allocated DAG nodes and total Pauli transitions.
    max_nodes also bounds source terms, outputs and expression traversal.
    Exact propagation can grow exponentially; limits raise ConversionError.
    Full-program export uses circuit, never the coefficient graph as a circuit.
    """

    circuit: Circuit
    observables: tuple
    max_terms: int = 4096
    max_nodes: int = 100_000
    max_work: int = 1_000_000
    max_operations: int = 100_000
    max_memory_mb: float | None = None
    active_parameters: tuple = field(init=False)
    peak_terms: int = field(init=False)
    propagation_work: int = field(init=False)
    construction_nodes: int = field(init=False)
    prepared_operations: int = field(init=False)
    _nodes: tuple = field(init=False, repr=False)
    _roots: tuple = field(init=False, repr=False)
    _source_parameters: frozenset = field(init=False, repr=False)
    _domain_expressions: tuple = field(init=False, repr=False, default=())
    _program: object = field(init=False, repr=False)
    working_bytes: int = field(init=False)

    def __post_init__(self):
        for name in ("max_terms", "max_nodes", "max_work", "max_operations"):
            object.__setattr__(
                self, name, integer(getattr(self, name), name, 2 if name == "max_nodes" else 1)
            )
        budget = memory_budget(self.max_memory_mb)
        if budget <= 0:
            raise ValidationError("max_memory_mb must be positive.")
        descriptors = int(budget * 2**20) // 128
        if descriptors < 2:
            raise ResourceError("Pauli plan construction exceeds max_memory_mb.")
        try:
            obs, nodes, roots, work, peak, allocated, operations = _compile(
                self.circuit,
                self.observables,
                min(self.max_terms, descriptors),
                min(self.max_nodes, descriptors),
                self.max_work,
                self.max_operations,
            )
        except ConversionError as exc:
            limits = {"PAULI_NODE_LIMIT": self.max_nodes, "PAULI_TERM_LIMIT": self.max_terms}
            if any(descriptors < limits.get(d.code, 0) for d in exc.diagnostics):
                raise ResourceError("Pauli plan construction exceeds max_memory_mb.") from exc
            raise
        active = tuple(sorted({n[1] for n in nodes if n[0] == "param"}))
        program = lower_program(nodes, roots)
        for name, value in (
            ("observables", obs),
            ("_nodes", nodes),
            ("_roots", roots),
            ("active_parameters", active),
            ("peak_terms", peak),
            ("propagation_work", work),
            ("construction_nodes", allocated),
            ("prepared_operations", operations),
            ("_source_parameters", frozenset(self.circuit.parameters)),
            ("_domain_expressions", _domain_expressions(self.circuit)),
            ("_program", program),
            ("working_bytes", (program.registers + 8) * 8),
            ("max_memory_mb", budget),
        ):
            object.__setattr__(self, name, value)

    @property
    def diagnostics(self):
        return (
            Diagnostic(
                "PAULI_EXPECTATIONS_ONLY",
                "The coefficient graph preserves declared expectations from the all-zero "
                "initial state; full-program export retains the source IR.",
                severity="info",
            ),
            Diagnostic(
                "PAULI_EXACT_COMPILATION",
                f"Compiled {len(self._nodes)} real arithmetic nodes with peak frontier "
                f"{self.peak_terms}; no approximate term truncation.",
                severity="info",
            ),
        )

    def to_dict(self):
        return {
            "semantics": "declared_expectations",
            "initial_state": "all_zero",
            "source_resources": asdict(circuit_stats(self.circuit)),
            "prepared_operations": self.prepared_operations,
            "outputs": len(self.observables),
            "arithmetic_nodes": len(self._nodes),
            "live_registers": self._program.registers,
            "working_bytes_per_row": self.working_bytes,
            "construction_nodes": self.construction_nodes,
            "peak_terms": self.peak_terms,
            "propagation_work": self.propagation_work,
            "active_parameters": list(self.active_parameters),
            "removed_parameters": sorted(self._source_parameters - set(self.active_parameters)),
            "limits": {
                n: getattr(self, n)
                for n in ("max_terms", "max_nodes", "max_work", "max_operations", "max_memory_mb")
            },
            "diagnostics": [asdict(d) for d in self.diagnostics],
        }

    def to_json(self, *, indent=2):
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def evaluate(self, bindings=None, *, backend="numpy", like=None, batch_shape=None):
        """Evaluate named scalar/array bindings with native broadcast and autodiff.

        Active symbols are required; unused source symbols may be omitted.
        The working budget covers conservative primal real-array volume,
        excluding caller data, output arrays and framework autodiff retention.
        No evaluator is compiled implicitly and no numerical values are cached.
        """
        ops, local, shape = _prepare_bindings(
            bindings, backend, like, batch_shape, self._source_parameters, self.active_parameters
        )
        if (self.working_bytes + 8 * len(local)) * max(1, math.prod(shape)) > memory_budget(
            self.max_memory_mb
        ) * 2**20:
            raise ResourceError(
                "Pauli arithmetic exceeds max_memory_mb; reduce the batch or use batch_chunk_size."
            )
        result = _evaluate_program(
            self._nodes, self._roots, local, ops, shape, program=self._program
        )
        inactive = set(local) - set(self.active_parameters)
        if inactive:
            zero = ops.xp.broadcast_to(ops.array(0, real_value=True), shape)
            for name in sorted(inactive):
                zero = zero + (ops.xp.broadcast_to(local[name], shape) * 0) ** 2
            result = ops.check(
                result + zero[..., None],
                ops.xp.isfinite(zero)[..., None],
                "Pauli bindings must be finite real scalars or arrays.",
            )
        if self._domain_expressions:
            result = result + _domain_marker(self._domain_expressions, local, ops, shape)[..., None]
        return result


def _domain_expressions(circuit):
    roots = tuple(
        value
        for block in circuit._blocks()
        for value in chain((block.global_phase,), (p for op in block.operations for p in op.params))
        if value.op is not None
    )
    dangerous = {}
    partial = {"div", "exp", "log", "pow", "sqrt", "tan"}
    for node in _postorder(roots):
        dangerous[id(node)] = node.op in partial or any(dangerous[id(arg)] for arg in node.args)
    groups = {}
    for value in {id(value): value for value in roots}.values():
        if dangerous[id(value)]:
            groups.setdefault(value.parameters, []).append(value)
    programs = []
    for names, values in groups.items():
        ordered = tuple(_postorder(values))
        arena = _Arena(2 + sum(1 + 4 * len(node.terms) for node in ordered))
        nodes = {}
        for node in ordered:
            # The domain check must see invalid intermediates even when an
            # enclosing operation would otherwise cancel or mask them.
            nodes[id(node)] = (
                arena.angle(node)
                if node.op is None
                else arena.make((node.op, *(nodes[id(arg)] for arg in node.args)))
            )
        programs.append((names, lower_program(tuple(arena.nodes), ())))
    return tuple(programs)


def _domain_marker(expressions, bindings, ops, shape):
    zero = ops.xp.broadcast_to(ops.array(0, real_value=True), shape)
    if not expressions:
        return zero
    valid = ops.xp.isfinite(zero)
    for names, program in expressions:
        if all(name in bindings for name in names):
            valid = valid & _evaluate_program((), (), bindings, ops, shape, program=program)
    return ops.check(zero, valid, "Gate or phase expression is not finite.")


def _prepare_bindings(
    bindings, backend, like, batch_shape, source_parameters, active_parameters, *, numpy_copy=True
):
    bindings = {} if bindings is None else bindings
    if not isinstance(bindings, Mapping):
        raise ValidationError("Pauli bindings require a name mapping.")
    if set(bindings) - source_parameters or set(active_parameters) - set(bindings):
        raise ValidationError(
            "Pauli bindings must cover active circuit symbols without unknown names."
        )
    if not isinstance(backend, str) or backend not in {"numpy", "torch", "jax"}:
        raise ValidationError("Pauli evaluation requires numpy, torch or jax.")
    if backend == "numpy":
        clean = {}
        for name, value in bindings.items():
            array = np.asarray(value)
            if array.dtype.kind not in "iuf" or (numpy_copy and not np.isfinite(array).all()):
                raise ValidationError("Pauli bindings must be finite real scalars or arrays.")
            clean[name] = array.astype(float, copy=True) if numpy_copy else array
        bindings = clean
    ops = _TensorOps(backend, like)
    if like is None and backend != "numpy":
        if backend == "torch":
            native_values = [v for v in bindings.values() if isinstance(v, ops.xp.Tensor)]
            if native_values:
                first_device = native_values[0].device
                for v in native_values[1:]:
                    if v.device != first_device:
                        raise ValidationError("PyTorch circuit bindings must share a device.")
                floating = [v for v in native_values if v.is_floating_point()]
                if floating:
                    dtype = floating[0].dtype
                    for v in floating[1:]:
                        dtype = ops.xp.promote_types(dtype, v.dtype)
                    prototype = (
                        floating[0]
                        if floating[0].dtype == dtype
                        else ops.xp.empty((), dtype=dtype, device=first_device)
                    )
                else:
                    prototype = ops.xp.empty((), dtype=ops.xp.float64, device=first_device)
                ops = _TensorOps(backend, prototype)
        else:
            native_values = [
                v
                for v in bindings.values()
                if isinstance(v, ops.xp.ndarray) or type(v).__module__.startswith(("jax", "jaxlib"))
            ]
            if native_values:
                floating = [
                    v
                    for v in native_values
                    if ops.xp.issubdtype(ops.xp.asarray(v).dtype, ops.xp.floating)
                ]
                if floating:
                    dtype = ops.xp.result_type(*(ops.xp.asarray(v).dtype for v in floating))
                    prototype = (
                        floating[0]
                        if ops.xp.asarray(floating[0]).dtype == dtype
                        else ops.xp.asarray(0.0, dtype=dtype)
                    )
                else:
                    prototype = ops.xp.asarray(0.0, dtype=ops.xp.float64)
                ops = _TensorOps(backend, prototype)
    for value in bindings.values():
        if backend == "torch" and isinstance(value, ops.xp.Tensor):
            if value.dtype in (ops.xp.bool, ops.xp.complex32, ops.xp.complex64, ops.xp.complex128):
                raise ValidationError("Pauli bindings must be real numeric values.")
            continue
        dtype = getattr(value, "dtype", None)
        kind = getattr(dtype, "kind", None)
        if (
            isinstance(value, (bool, complex, str, bytes))
            or getattr(dtype, "is_complex", False)
            or (kind is not None and kind not in "iuf" and str(dtype) != "bfloat16")
            or (backend == "torch" and dtype == ops.xp.bool)
        ):
            raise ValidationError("Pauli bindings must be real numeric values.")
    local = {
        n: v if not numpy_copy and isinstance(v, np.ndarray) else ops.array(v, real_value=True)
        for n, v in bindings.items()
    }
    try:
        shape = _broadcast_shape(tuple(tuple(v.shape) for v in local.values()))
        if batch_shape is not None:
            target = tuple(integer(n, "batch dimension") for n in batch_shape)
            shape = _broadcast_shape((shape, target))
    except (TypeError, ValueError, ValidationError) as exc:
        raise ValidationError("Pauli parameter batch shapes cannot be broadcast together.") from exc
    return ops, local, shape


def _evaluate_program(nodes, roots, local, ops, shape, factors=(), *, program=None):
    if program is None:
        program = get_compute_kernel().plan(
            "readout_registers", (nodes, roots), lambda: lower_program(nodes, roots)
        )
    values = [None] * program.registers
    domain_only = len(program.roots) == 0
    valid = True
    for name, target, args, dead in program.instructions:
        if name == "const":
            value = ops.array(args[0], real_value=True)
        elif name == "param":
            value = local[args[0]]
        elif name == "factor":
            value = factors[args[0]]
        elif name in _UNARY:
            value = getattr(ops.xp, name)(values[args[0]])
        elif name == "mul":
            value = values[args[0]] * values[args[1]]
        elif name == "div":
            value = values[args[0]] / values[args[1]]
        elif name == "pow":
            value = values[args[0]] ** values[args[1]]
        else:
            value = values[args[0]] + values[args[1]]
        if domain_only:
            valid = valid & ops.xp.isfinite(value)
        values[target] = value
        for slot in dead:
            values[slot] = None
    if domain_only:
        return valid
    outputs = tuple(ops.xp.broadcast_to(values[i], shape) for i in program.roots)
    result = (
        ops.xp.stack(outputs, dim=-1) if ops.backend == "torch" else ops.xp.stack(outputs, axis=-1)
    )
    return ops.check(result, ops.xp.isfinite(result), "Pauli expectations exceed finite precision.")
