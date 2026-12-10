"""Exact local circuit transformations with explicit phase accounting and limits."""

from dataclasses import dataclass, replace
from math import pi

from ..errors import ConversionError, ValidationError, _require_mapping, conversion_error
from .core import (
    CHANNEL_GATES,
    GATES_V1,
    UNITARY_GATES,
    Circuit,
    Operation,
    _require_circuit,
    integer,
)
from .parameters import expression


def rename_parameters(circuit, names):
    from .parameters import Parameter

    _require_circuit(circuit)
    _require_mapping(names, "names")
    mapping = {name: Parameter(value) for name, value in names.items()}
    active = set(circuit.parameters)
    return circuit.substitute({name: value for name, value in mapping.items() if name in active})


PORTABLE_BASIS = (GATES_V1 | {"unitary"}) - {"measure", "barrier"}
QASM_BASIS = PORTABLE_BASIS - {"sx", "swap", "rxx", "ryy", "rzz", "unitary"}
_SELF_INVERSE = frozenset("id x y z h cx cy cz swap ccx ch cswap".split())
_SYMMETRIC_2Q = frozenset("cz swap rxx ryy rzz cp".split())
_ADJOINT = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx"}
_ROTATIONS = frozenset("rx ry rz p rxx ryy rzz crx cry crz cp".split())
_ZERO_EXPR = expression(0)
_U_ANGLES = {"x": (pi, 0, pi), "y": (pi, pi / 2, pi / 2), "h": (pi / 2, 0, pi)}
_Z_ANGLES = {"z": pi, "s": pi / 2, "sdg": -pi / 2, "t": pi / 4, "tdg": -pi / 4}


def _gate(name, *qubits, params=()):
    return Operation(name, qubits, params)


def _qasm_basis(circuit):
    # Multi-qubit matrices require SDK synthesis. Leave those matrices intact
    # until export; circuits containing only one-qubit matrices use NumPy.
    return QASM_BASIS | (
        {"unitary"}
        if any(op.name == "unitary" and len(op.qubits) > 1 for _, op in circuit.walk_operations())
        else set()
    )


def _rule(op, basis):
    """Return chronological operations and an added global angle."""
    name, q, p = op.name, op.qubits, op.params

    if name == "unitary" and len(q) == 1:
        import numpy as np

        matrix = np.asarray(op.matrix)
        cosine, sine = abs(matrix[0, 0]), abs(matrix[1, 0])
        theta = 2 * np.arctan2(sine, cosine)
        phase = np.angle(matrix[0, 0]) if cosine else 0.0
        phi = np.angle(matrix[1, 0]) - phase if sine else 0.0
        if cosine >= sine:
            # The diagonal phases stay well determined when off-diagonal
            # entries approach the matrix validation tolerance.
            lam = np.angle(matrix[1, 1]) - phase - phi
        else:
            lam = np.angle(-matrix[0, 1]) - phase
        return (_gate("u", *q, params=(theta, phi, lam)),), expression(float(phase))
    if name == "id":
        return (), _ZERO_EXPR
    if name == "u":
        theta, phi, lam = p
        return (
            _gate("p", *q, params=(lam,)),
            _gate("ry", *q, params=(theta,)),
            _gate("p", *q, params=(phi,)),
        ), _ZERO_EXPR
    if name in _U_ANGLES:
        return (_gate("u", *q, params=_U_ANGLES[name]),), _ZERO_EXPR
    if name in _Z_ANGLES:
        return (_gate("p", *q, params=(_Z_ANGLES[name],)),), _ZERO_EXPR
    if "u" in basis and name in {"rx", "ry", "rz", "p"}:
        angle = p[0]
        if name == "rx":
            return (_gate("u", *q, params=(angle, -pi / 2, pi / 2)),), _ZERO_EXPR
        if name == "ry":
            return (_gate("u", *q, params=(angle, 0, 0)),), _ZERO_EXPR
        return (_gate("u", *q, params=(0, 0, angle)),), -angle / 2 if name == "rz" else _ZERO_EXPR
    if name in {"sx", "sxdg"}:
        middle = "s" if name == "sx" else "sdg"
        return (_gate("h", *q), _gate(middle, *q), _gate("h", *q)), _ZERO_EXPR
    if name == "rz":
        return (_gate("p", *q, params=p),), -p[0] / 2
    if name == "p":
        return (_gate("rz", *q, params=p),), p[0] / 2
    if name in {"rx", "ry"}:
        sign = 1 if name == "rx" else -1
        other = "ry" if name == "rx" else "rx"
        return (
            _gate("p", *q, params=(sign * pi / 2,)),
            _gate(other, *q, params=p),
            _gate("p", *q, params=(-sign * pi / 2,)),
        ), _ZERO_EXPR
    if name == "swap":
        a, b = q
        return (_gate("cx", a, b), _gate("cx", b, a), _gate("cx", a, b)), _ZERO_EXPR
    if name == "cx":
        a, b = q
        return (_gate("h", b), _gate("cz", a, b), _gate("h", b)), _ZERO_EXPR
    if name == "cy":
        a, b = q
        return (_gate("sdg", b), _gate("cx", a, b), _gate("s", b)), _ZERO_EXPR
    if name == "cz":
        a, b = q
        return (_gate("h", b), _gate("cx", a, b), _gate("h", b)), _ZERO_EXPR
    if name == "ccx":
        a, b, t = q
        return (
            _gate("h", t),
            _gate("cx", b, t),
            _gate("tdg", t),
            _gate("cx", a, t),
            _gate("t", t),
            _gate("cx", b, t),
            _gate("tdg", t),
            _gate("cx", a, t),
            _gate("t", b),
            _gate("t", t),
            _gate("h", t),
            _gate("cx", a, b),
            _gate("t", a),
            _gate("tdg", b),
            _gate("cx", a, b),
        ), _ZERO_EXPR
    if name in {"rxx", "ryy", "rzz"}:
        a, b = q
        center = (_gate("cx", a, b), _gate("rz", b, params=p), _gate("cx", a, b))
        if name == "rzz":
            return center, _ZERO_EXPR
        if name == "rxx":
            outer = (_gate("h", a), _gate("h", b))
            return outer + center + outer, _ZERO_EXPR
        before = (_gate("sdg", a), _gate("sdg", b), _gate("h", a), _gate("h", b))
        after = (_gate("h", a), _gate("h", b), _gate("s", a), _gate("s", b))
        return before + center + after, _ZERO_EXPR
    if name in {"cry", "crz"}:
        a, b = q
        axis = name[1:]
        half = p[0] / 2
        return (
            _gate(axis, b, params=(half,)),
            _gate("cx", a, b),
            _gate(axis, b, params=(-half,)),
            _gate("cx", a, b),
        ), _ZERO_EXPR
    if name == "crx":
        a, b = q
        return (_gate("h", b), _gate("crz", a, b, params=p), _gate("h", b)), _ZERO_EXPR
    if name == "cp":
        a, b = q
        half = p[0] / 2
        return (
            _gate("p", a, params=(half,)),
            _gate("p", b, params=(half,)),
            _gate("cx", a, b),
            _gate("p", b, params=(-half,)),
            _gate("cx", a, b),
        ), _ZERO_EXPR
    if name == "ch":
        a, b = q
        return (_gate("cz", a, b), _gate("cry", a, b, params=(pi / 2,))), _ZERO_EXPR
    if name == "cswap":
        c, a, b = q
        return (_gate("cx", b, a), _gate("ccx", c, a, b), _gate("cx", b, a)), _ZERO_EXPR
    if name == "iswap":
        a, b = q
        return (_gate("swap", a, b), _gate("s", a), _gate("s", b), _gate("cz", a, b)), _ZERO_EXPR
    raise conversion_error("DECOMPOSITION_UNAVAILABLE", f"Cannot lower gate {name!r}.")


def _operation_location(path):
    if len(path) == 1:
        return f"operations[{path[0]}]"
    return f"operations[{path[0]}]" + "".join(
        f".blocks[{block}].operations[{index}]"
        for block, index in zip(path[1::2], path[2::2], strict=True)
    )


def _check_circuit_limits(circuit, *, max_operations=100_000, max_depth=64):
    """Bound work before recursive transforms or parameter traversal start."""
    _require_circuit(circuit)
    integer(max_operations, "max_operations", 1)
    integer(max_depth, "max_depth")
    depth_ceiling = min(max_depth, 128)
    pending, count = [(circuit, (), 0)], 0
    while pending:
        body, prefix, depth = pending.pop()
        if depth > depth_ceiling:
            raise conversion_error(
                "CONTROL_DEPTH_LIMIT",
                "Circuit exceeds max_depth or the 128-level ceiling.",
                _operation_location(prefix[:-1]),
            )
        ops = body.operations
        n_ops = len(ops)
        if count + n_ops > max_operations:
            raise conversion_error(
                "DECOMPOSITION_LIMIT",
                "Circuit exceeds max_operations.",
                _operation_location(prefix + (max_operations - count,)),
            )
        count += n_ops
        for index, op in enumerate(ops):
            if op.blocks:
                path = prefix + (index,)
                next_depth = depth + 1
                for i, block in enumerate(op.blocks):
                    pending.append((block, path + (i,), next_depth))


def decompose(
    circuit: Circuit, *, basis=PORTABLE_BASIS, max_operations=100_000, max_depth=64
) -> Circuit:
    """Lower to a requested gate set, preserving symbolic angles and full phase.

    Barriers and measurements are retained. A cyclic or unavailable decomposition
    fails explicitly. No approximation or phase-modulo simplification is applied.
    """
    if isinstance(basis, (str, bytes)):
        raise ValidationError("Provide a collection of unitary gate names for basis.")
    basis = frozenset(basis)
    if not basis or basis - UNITARY_GATES:
        raise ValidationError(
            "basis must be a nonempty collection of supported unitary gate names."
        )
    _check_circuit_limits(circuit, max_operations=max_operations, max_depth=max_depth)
    if basis == UNITARY_GATES:
        return circuit
    count = 0
    empty_ancestors = frozenset()

    def lower(body, prefix):
        output = []
        phase = body.global_phase
        changed = False

        def emit(op, ancestors, path):
            nonlocal phase, count, changed
            name = op.name
            if name in basis or name not in UNITARY_GATES:
                count += 1
                if count > max_operations:
                    raise conversion_error(
                        "DECOMPOSITION_LIMIT",
                        "Expanded circuit exceeds max_operations.",
                        _operation_location(path),
                    )
                if op.blocks:
                    new_blocks = tuple(
                        lower(block, path + (i,)) for i, block in enumerate(op.blocks)
                    )
                    if any(nb is not ob for nb, ob in zip(new_blocks, op.blocks, strict=False)):
                        op = replace(op, blocks=new_blocks)
                        changed = True
                output.append(op)
                return
            if name in ancestors:
                raise conversion_error(
                    "DECOMPOSITION_UNAVAILABLE",
                    f"Gate {name!r} cannot be expressed in this basis.",
                    _operation_location(path),
                )
            try:
                children, delta = _rule(op, basis)
            except ConversionError as exc:
                loc = _operation_location(path)
                raise ConversionError(
                    tuple(replace(d, location=loc) for d in exc.diagnostics)
                ) from exc
            changed = True
            if delta != _ZERO_EXPR:
                phase += delta
            next_ancestors = ancestors | {name}
            for child in children:
                emit(child, next_ancestors, path)

        for index, operation in enumerate(body.operations):
            path = (index,) if not prefix else prefix + (index,)
            emit(operation, empty_ancestors, path)
        if not changed:
            return body
        return replace(body, operations=tuple(output), global_phase=phase)

    return lower(circuit, ())


def inverse(circuit: Circuit) -> Circuit:
    _require_circuit(circuit)
    if circuit.has_effects:
        raise ValidationError(
            "Quantum channels, reset, measurement and classical control have no unitary inverse."
        )
    lowered = decompose(circuit)
    operations = []
    np_mod = None
    for op in reversed(lowered.operations):
        name = op.name
        if name == "unitary":
            if np_mod is None:
                import numpy as np_mod

            operations.append(replace(op, matrix=np_mod.asarray(op.matrix).conj().T))
        elif name in _SELF_INVERSE or name == "barrier":
            operations.append(op)
        elif name in _ADJOINT:
            operations.append(replace(op, name=_ADJOINT[name]))
        elif name in _ROTATIONS:
            operations.append(replace(op, params=tuple(-p for p in op.params)))
        else:
            raise ValidationError(f"No inverse rule for {name!r}.")
    return replace(lowered, operations=tuple(operations), global_phase=-lowered.global_phase)


def simplify(circuit: Circuit) -> Circuit:
    """Cancel adjacent inverses and combine equal-axis rotations, without commuting gates.

    A rotation of 2*pi is retained because it may carry a global minus sign.
    There are no tolerance-based removals and no cancellation across barriers.
    """
    _require_circuit(circuit)
    circuit._check_control_depth()
    return _simplify(circuit)


def _simplify(circuit):
    # Defer sums to avoid left-deep nonlinear expression graphs.
    output = []
    changed = False
    has_runs = False
    for op in circuit.operations:
        if op.blocks:
            new_blocks = tuple(_simplify(b) for b in op.blocks)
            if any(nb is not ob for nb, ob in zip(new_blocks, op.blocks, strict=False)):
                op = replace(op, blocks=new_blocks)
                changed = True
        name = op.name
        if name == "id":
            changed = True
            continue
        if name in _ROTATIONS:
            angle0 = op.params[0]
            if angle0 == _ZERO_EXPR:
                changed = True
                continue
            if output:
                last = output[-1]
                if type(last) is _RotationRun:
                    if last.operation.name == name and (
                        last.operation.qubits == op.qubits
                        or (
                            name in _SYMMETRIC_2Q
                            and frozenset(last.operation.qubits) == frozenset(op.qubits)
                        )
                    ):
                        changed = True
                        angles = last.angles
                        angles.append(angle0)
                        if len(angles) == 2 and angles[0].is_affine and angles[1].is_affine:
                            angle = angles[0] + angles[1]
                            if angle == _ZERO_EXPR:
                                output.pop()
                            else:
                                angles[0] = angle
                                angles.pop()
                        continue
            output.append(_RotationRun(op, [angle0]))
            has_runs = True
            continue
        if output and name not in {"barrier", "measure"}:
            previous = output[-1]
            if type(previous) is not _RotationRun and (
                previous.qubits == op.qubits
                or (
                    name in _SYMMETRIC_2Q
                    and previous.name == name
                    and frozenset(previous.qubits) == frozenset(op.qubits)
                )
            ):
                if (name == previous.name and name in _SELF_INVERSE) or (
                    _ADJOINT.get(previous.name) == name
                ):
                    output.pop()
                    changed = True
                    continue
        output.append(op)
    if not changed:
        return circuit
    if not has_runs:
        return replace(circuit, operations=tuple(output))
    final_ops = []
    for item in output:
        if type(item) is _RotationRun:
            angles = item.angles
            if len(angles) == 1 and angles[0] is item.operation.params[0]:
                final_ops.append(item.operation)
            else:
                final_ops.append(replace(item.operation, params=(_sum_angles(angles),)))
        else:
            final_ops.append(item)
    return replace(circuit, operations=tuple(final_ops))


@dataclass(slots=True)
class _RotationRun:
    operation: Operation
    angles: list


def _sum_angles(angles):
    """Sum in a balanced graph; keep phase constants, without modulo reduction."""
    n = len(angles)
    if n == 0:
        return _ZERO_EXPR
    if n == 1:
        return angles[0]
    if n == 2:
        a, b = angles[0], angles[1]
        return 2 * a if a == b else a + b
    runs = []
    for angle in angles:
        if runs and angle == runs[-1][0]:
            runs[-1][1] += 1
        else:
            runs.append([angle, 1])
    # Compress adjacent duplicates without changing term order.
    values = [angle if count == 1 else count * angle for angle, count in runs]
    while len(values) > 1:
        nxt = [values[i] + values[i + 1] for i in range(0, len(values) - 1, 2)]
        if len(values) & 1:
            nxt.append(values[-1])
        values = nxt
    return values[0]


@dataclass(frozen=True)
class CircuitStats:
    num_qubits: int
    num_clbits: int
    num_parameters: int
    gates: int
    multi_qubit_gates: int
    measurements: int
    depth: int
    channels: int = 0
    resets: int = 0
    conditionals: int = 0


def circuit_stats(circuit: Circuit) -> CircuitStats:
    """Static counts include both branches; depth follows the longest dependency path.

    A classical decision adds one layer. Barriers synchronize without a gate
    layer. Sparse index maps avoid allocating storage for unused wire/register bits.
    """
    _require_circuit(circuit)
    circuit._check_control_depth()
    gates = 0
    multi = 0
    measurements = 0
    channels = 0
    resets = 0
    conditionals = 0

    def walk(body, quantum, classical, floor=0):
        nonlocal gates, multi, measurements, channels, resets, conditionals
        end = floor
        q_get = quantum.get
        c_get = classical.get
        for op in body.operations:
            if op.blocks:
                guard_bits = op.condition.bits if op.condition is not None else ()
                entry = floor
                for c in guard_bits:
                    lv = c_get(c, 0)
                    if lv > entry:
                        entry = lv
                entry += 1
                conditionals += 1
                branches = [walk(b, dict(quantum), dict(classical), entry) for b in op.blocks]
                for mapping, position in ((quantum, 0), (classical, 1)):
                    for branch in branches:
                        for k, v in branch[position].items():
                            prev = mapping.get(k, 0)
                            if v > prev:
                                mapping[k] = v
                for c in guard_bits:
                    if entry > c_get(c, 0):
                        classical[c] = entry
                for branch in branches:
                    if branch[2] > end:
                        end = branch[2]
                continue
            level = floor
            for q in op.qubits:
                lv = q_get(q, 0)
                if lv > level:
                    level = lv
            if op.clbits:
                for c in op.clbits:
                    lv = c_get(c, 0)
                    if lv > level:
                        level = lv
            name = op.name
            if name != "barrier":
                level += 1
                if name == "measure":
                    measurements += 1
                else:
                    gates += 1
                    if len(op.qubits) > 1:
                        multi += 1
                if name in CHANNEL_GATES:
                    channels += 1
                elif name == "reset":
                    resets += 1
            for q in op.qubits:
                quantum[q] = level
            if op.clbits:
                for c in op.clbits:
                    classical[c] = level
            if level > end:
                end = level
        return quantum, classical, end

    _, _, depth = walk(circuit, {}, {})
    return CircuitStats(
        circuit.num_qubits,
        circuit.num_clbits,
        len(circuit.parameters),
        gates,
        multi,
        measurements,
        depth,
        channels,
        resets,
        conditionals,
    )
