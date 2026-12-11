"""Cirq interoperability with explicit global phases and measurement-key conventions."""

import math
import re
from collections.abc import Mapping, Sequence
from numbers import Integral
from types import SimpleNamespace

import numpy as np

from ...errors import ConversionError, ValidationError, conversion_error
from ...ir.core import CHANNEL_GATES, Circuit, Operation
from ...ir.parameters import Expression
from ._common import bound_for_export, dependency, sympy_expression, to_sympy


def _expanded_operations(cirq, native, max_depth, max_operations):
    stack = [(iter(native.all_operations()), max_depth)]
    charged = 0
    while stack:
        pending, depth = stack[-1]
        operation = next(pending, None)
        if operation is None:
            stack.pop()
            continue
        charged += 1
        if charged > max_operations:
            raise conversion_error("EXPANSION_LIMIT", "Cirq import exceeds max_operations.")
        if isinstance(operation, cirq.CircuitOperation) and operation.repeat_until is None:
            if not depth:
                raise conversion_error("EXPANSION_LIMIT", "Cirq import exceeds max_depth.")
            repeats = operation.repetitions
            size = sum(1 for _ in operation.circuit.all_operations())
            if not isinstance(repeats, Integral):
                raise conversion_error(
                    "CONTROL_FLOW_UNSUPPORTED", "Resolve Cirq repetitions first."
                )
            if abs(repeats) * size > max_operations - charged:
                raise conversion_error("EXPANSION_LIMIT", "Cirq repetitions exceed max_operations.")
            if size and repeats:
                mapped = operation.mapped_circuit()
                stack.append((iter(mapped.all_operations()), depth - 1))
        else:
            yield operation


def from_cirq(
    native,
    *,
    qubit_order=None,
    measurement_map=None,
    max_matrix_qubits=10,
    max_operations=100_000,
    max_depth=64,
    max_condition_bits=10,
    _incoming_keys=None,
) -> Circuit:
    from ...ir.core import integer
    from ._common import check_matrix_width

    integer(max_matrix_qubits, "max_matrix_qubits", 1)
    integer(max_operations, "max_operations")
    integer(max_depth, "max_depth")
    integer(max_condition_bits, "max_condition_bits")
    # Bound both truth-table width and recursive IR depth, even if a caller
    # supplies an enormous operation budget.
    if max_condition_bits > 16:
        raise conversion_error("CONDITION_RESOURCE_LIMIT", "max_condition_bits cannot exceed 16.")
    if measurement_map is not None and not isinstance(measurement_map, Mapping):
        raise conversion_error("MEASUREMENT_MAP", "measurement_map must map keys to ordered bits.")
    key_map = {}
    for key, record in (measurement_map or {}).items():
        if (
            not isinstance(key, str)
            or isinstance(record, (str, bytes))
            or not isinstance(record, Sequence)
        ):
            raise conversion_error("MEASUREMENT_MAP", "Use string keys and ordered bit sequences.")
        try:
            record = tuple(integer(bit, "measurement bit") for bit in record)
        except (TypeError, ValueError, ValidationError) as exc:
            raise conversion_error("MEASUREMENT_MAP", "Invalid measurement bit sequence.") from exc
        if not record or len(set(record)) != len(record):
            raise conversion_error(
                "MEASUREMENT_MAP", "Measurement bits must be nonempty and unique."
            )
        key_map[key] = record
    cirq = dependency("cirq", "cirq")
    if not isinstance(native, cirq.AbstractCircuit):
        raise conversion_error("SOURCE_TYPE", "Expected a Cirq Circuit/FrozenCircuit.")
    order = tuple(
        cirq.QubitOrder.DEFAULT.order_for(native.all_qubits())
        if qubit_order is None
        else qubit_order
    )
    if (
        not order
        or len(set(order)) != len(order)
        or not native.all_qubits() <= set(order)
        or any(q.dimension != 2 for q in order)
    ):
        raise conversion_error("WIRE_ORDER", "Provide unique qubits of dimension 2 in qubit_order.")
    mapping = {q: i for i, q in enumerate(order)}
    fixed = [
        (cirq.I, "id"),
        (cirq.X, "x"),
        (cirq.Y, "y"),
        (cirq.Z, "z"),
        (cirq.H, "h"),
        (cirq.S, "s"),
        (cirq.S**-1, "sdg"),
        (cirq.T, "t"),
        (cirq.T**-1, "tdg"),
        (cirq.X**0.5, "sx"),
        (cirq.X**-0.5, "sxdg"),
        (cirq.CNOT, "cx"),
        (cirq.CZ, "cz"),
        (cirq.SWAP, "swap"),
        (cirq.TOFFOLI, "ccx"),
        (cirq.FREDKIN, "cswap"),
        (cirq.ISWAP, "iswap"),
        (cirq.H.controlled(), "ch"),
    ]
    rotations = [
        (cirq.XPowGate, "rx"),
        (cirq.YPowGate, "ry"),
        (cirq.ZPowGate, "rz"),
        (cirq.XXPowGate, "rxx"),
        (cirq.YYPowGate, "ryy"),
        (cirq.ZZPowGate, "rzz"),
    ]
    controlled_rotations = (cirq.CXPowGate, getattr(cirq, "CYPowGate", ()))
    operations, diagnostics = [], []
    keys = dict(_incoming_keys or ())
    written_bits = {bit for targets in keys.values() for bit in targets}
    loop_keys = set()
    phase, num_clbits, work = Expression(), max(written_bits, default=-1) + 1, 0

    def record(operation, location):
        nonlocal num_clbits
        gate = operation.gate
        if getattr(gate, "confusion_map", {}):
            raise conversion_error(
                "MEASUREMENT_TRANSFORM",
                "Measurement confusion maps require a classical readout-noise model.",
                location,
            )
        key = cirq.measurement_key_name(operation)
        width = len(operation.qubits)
        if key in keys:
            raise conversion_error(
                "REPEATED_MEASUREMENT_KEY",
                "Repeated Cirq keys cannot preserve IR bit writes.",
                location,
            )
        if key in key_map:
            targets = key_map[key]
        elif re.fullmatch(r"c(?:0|[1-9][0-9]*)", key) and width == 1:
            targets = (int(key[1:]),)
        else:
            raise conversion_error(
                "MEASUREMENT_KEY",
                "Use keys c0, c1, ... or an explicit measurement_map.",
                location,
            )
        if len(targets) != width or written_bits.intersection(targets):
            raise conversion_error(
                "MEASUREMENT_MAP", "Keys need disjoint bits matching measurement arity.", location
            )
        keys[key] = targets
        written_bits.update(targets)
        num_clbits = max(num_clbits, max(targets) + 1)
        return key, targets

    for index, operation in enumerate(
        _expanded_operations(cirq, native, max_depth, max_operations)
    ):
        location = f"operations[{index}]"
        work += 1
        if work > max_operations:
            raise conversion_error(
                "EXPANSION_LIMIT", "Cirq import exceeds max_operations.", location
            )
        gate = operation.gate
        if getattr(operation, "tags", ()):
            diagnostics.extend(
                conversion_error(
                    "OPERATION_TAGS", "Cirq operation tags cannot be preserved by IR.", location
                ).diagnostics
            )
            continue
        qubits = tuple(mapping[q] for q in operation.qubits)
        try:
            if isinstance(operation, cirq.CircuitOperation) and operation.repeat_until is not None:
                from ._cirq_control import lower_controls

                condition = operation.repeat_until
                if (
                    max_depth == 0
                    or operation.parent_path
                    or (type(condition) is cirq.KeyCondition and condition.index != -1)
                ):
                    raise conversion_error(
                        "CONTROL_FLOW_UNSUPPORTED",
                        "A native repeat-until requires bounded depth and latest-record keys.",
                        location,
                    )
                plain = operation.replace(repeat_until=None).mapped_circuit()
                incoming_keys = dict(keys)
                measured = {}
                for item in _expanded_operations(cirq, plain, max_depth - 1, max_operations - work):
                    if isinstance(item, cirq.CircuitOperation):
                        raise conversion_error(
                            "CONTROL_FLOW_UNSUPPORTED",
                            "Nested Cirq repeats require a portable export.",
                            location,
                        )
                    if isinstance(item.gate, cirq.MeasurementGate):
                        key, targets = record(item, location)
                        measured[key] = targets
                if operation.measurement_key_map:
                    condition = cirq.with_measurement_key_mapping(
                        condition, operation.measurement_key_map
                    )
                condition = cirq.resolve_parameters(condition, operation.param_resolver)
                if not {str(key) for key in condition.keys} <= measured.keys():
                    raise conversion_error(
                        "CLASSICAL_CONDITION",
                        "A repeat guard must read its own latest measurements.",
                        location,
                    )
                body = from_cirq(
                    plain,
                    qubit_order=order,
                    measurement_map=measured,
                    max_matrix_qubits=max_matrix_qubits,
                    max_operations=max_operations - work,
                    max_depth=max_depth - 1,
                    max_condition_bits=max_condition_bits,
                    _incoming_keys=incoming_keys,
                )
                work += sum(1 for _ in body.walk_operations())
                exit_block, cost = lower_controls(
                    SimpleNamespace(classical_controls=(condition,)),
                    lambda _depth: Circuit(len(order)).break_loop(),
                    measured,
                    max_bits=max_condition_bits,
                    max_operations=max_operations - work,
                    max_depth=max_depth - 1,
                    location=location,
                )
                work += cost
                body = body.compose(exit_block)
                operations.append(Operation("while_loop", (), blocks=(body,)))
                loop_keys.update(measured)
            elif isinstance(operation, cirq.ClassicallyControlledOperation):
                from ._cirq_control import lower_controls

                if any(
                    type(control) is cirq.KeyCondition
                    and control.index != -1
                    and str(control.key) in loop_keys
                    for control in operation.classical_controls
                ):
                    raise conversion_error(
                        "MEASUREMENT_HISTORY", "A repeated key must use its latest value.", location
                    )

                def body(
                    depth,
                    operation=operation,
                    available=max_operations - work + 1,
                    location=location,
                ):
                    uncontrolled = operation.without_classical_controls()
                    if isinstance(uncontrolled, cirq.CircuitOperation) and depth == max_depth:
                        if not depth:
                            raise conversion_error(
                                "EXPANSION_LIMIT", "Cirq import exceeds max_depth.", location
                            )
                        depth -= 1
                    return from_cirq(
                        cirq.Circuit(uncontrolled),
                        qubit_order=order,
                        max_matrix_qubits=max_matrix_qubits,
                        max_operations=available,
                        max_depth=depth,
                        max_condition_bits=max_condition_bits,
                        _incoming_keys=keys,
                    )

                lowered, used = lower_controls(
                    operation,
                    body,
                    keys,
                    max_bits=max_condition_bits,
                    max_operations=max_operations - work + 1,
                    max_depth=max_depth,
                    location=location,
                )
                operations.extend(lowered.operations)
                phase += lowered.global_phase
                num_clbits = max(num_clbits, lowered.num_clbits)
                work += max(1, used) - 1
            elif isinstance(gate, cirq.WaitGate):
                raise conversion_error(
                    "TIMING_UNSUPPORTED", "IR cannot retain this wait duration.", location
                )
            elif isinstance(gate, cirq.GlobalPhaseGate):
                coefficient = gate.coefficient
                if cirq.is_parameterized(gate):
                    sympy = dependency("sympy", "cirq")
                    constant = sympy.Integer(1)
                    for factor in sympy.Mul.make_args(coefficient):
                        if not factor.free_symbols:
                            constant *= factor
                        elif factor.func == sympy.exp:
                            phase += sympy_expression(factor.args[0] / sympy.I, location)
                        else:
                            raise conversion_error(
                                "GLOBAL_PHASE", "Unsupported symbolic phase.", location
                            )
                    phase += float(np.angle(complex(constant)))
                else:
                    phase += float(np.angle(complex(coefficient)))
            elif isinstance(gate, cirq.ResetChannel):
                operations.append(Operation("reset", qubits))
            elif len(qubits) == 1 and type(gate) in {
                cirq.AmplitudeDampingChannel,
                cirq.PhaseDampingChannel,
                cirq.DepolarizingChannel,
                cirq.BitFlipChannel,
                cirq.PhaseFlipChannel,
            }:
                kinds = {
                    cirq.AmplitudeDampingChannel: ("amplitude_damping", "gamma"),
                    cirq.PhaseDampingChannel: ("phase_damping", "gamma"),
                    cirq.DepolarizingChannel: ("depolarizing", "p"),
                    cirq.BitFlipChannel: ("bit_flip", "p"),
                    cirq.PhaseFlipChannel: ("phase_flip", "p"),
                }
                kind, attribute = kinds[type(gate)]
                operations.append(Operation(kind, qubits, (getattr(gate, attribute),)))
            elif isinstance(gate, cirq.MeasurementGate):
                _, targets = record(operation, location)
                inverted = gate.full_invert_mask()
                work += len(targets) - 1 + 2 * sum(inverted)
                if work > max_operations:
                    raise conversion_error(
                        "EXPANSION_LIMIT", "Measurement expansion exceeds budget.", location
                    )
                for q, bit, flip in zip(qubits, targets, inverted, strict=True):
                    # Complement the record while restoring the physical
                    # postmeasurement state for subsequent operations.
                    if flip:
                        operations.append(Operation("x", (q,)))
                    operations.append(Operation("measure", (q,), clbits=(bit,)))
                    if flip:
                        operations.append(Operation("x", (q,)))
            else:
                name = next((name for candidate, name in fixed if gate == candidate), None)
                if name:
                    operations.append(Operation(name, qubits))
                    continue
                match = next(
                    ((kind, name) for kind, name in rotations if isinstance(gate, kind)), None
                )
                if match:
                    if type(gate) in {cirq.Rx, cirq.Ry, cirq.Rz}:
                        angle = sympy_expression(gate._rads, location)
                    else:
                        exponent = gate.exponent
                        pi = (
                            dependency("sympy", "cirq").pi
                            if cirq.is_parameterized(gate)
                            else math.pi
                        )
                        angle = sympy_expression(exponent * pi, location)
                    operations.append(Operation(match[1], qubits, (angle,)))
                    phase += angle * (float(gate.global_shift) + 0.5)
                elif gate == cirq.ControlledGate(cirq.Y):
                    operations.append(Operation("cy", qubits))
                elif isinstance(gate, cirq.CZPowGate):
                    pi = dependency("sympy", "cirq").pi if cirq.is_parameterized(gate) else math.pi
                    angle = sympy_expression(gate.exponent * pi, location)
                    operations.append(Operation("cp", qubits, (angle,)))
                    phase += angle * float(gate.global_shift)
                elif isinstance(gate, controlled_rotations):
                    pi = dependency("sympy", "cirq").pi if cirq.is_parameterized(gate) else math.pi
                    angle = sympy_expression(gate.exponent * pi, location)
                    axis = "crx" if isinstance(gate, cirq.CXPowGate) else "cry"
                    operations.append(Operation(axis, qubits, (angle,)))
                    correction = angle * 0.5
                    if correction != Expression():
                        operations.append(Operation("p", (qubits[0],), (correction,)))
                        work += 1
                    phase += angle * float(gate.global_shift)
                elif isinstance(gate, (cirq.FSimGate, cirq.ISwapPowGate)):
                    if isinstance(gate, cirq.FSimGate):
                        exchange = sympy_expression(gate.theta, location)
                        conditional = -sympy_expression(gate.phi, location)
                    else:
                        pi = (
                            dependency("sympy", "cirq").pi
                            if cirq.is_parameterized(gate)
                            else math.pi
                        )
                        angle = sympy_expression(gate.exponent * pi, location)
                        exchange = angle * -0.5
                        conditional = Expression()
                        phase += angle * float(gate.global_shift)
                    operations.extend(
                        Operation(axis, qubits, (exchange,)) for axis in ("rxx", "ryy")
                    )
                    work += 1
                    if conditional != Expression():
                        operations.append(Operation("cp", qubits, (conditional,)))
                        work += 1
                elif isinstance(gate, cirq.PhasedXPowGate):
                    pi = dependency("sympy", "cirq").pi if cirq.is_parameterized(gate) else math.pi
                    axis = sympy_expression(gate.phase_exponent * pi, location)
                    angle = sympy_expression(gate.exponent * pi, location)
                    operations.extend(
                        (
                            Operation("rz", qubits, (-axis,)),
                            Operation("rx", qubits, (angle,)),
                            Operation("rz", qubits, (axis,)),
                        )
                    )
                    phase += angle * (float(gate.global_shift) + 0.5)
                    work += 2
                elif (
                    isinstance(gate, cirq.ControlledGate)
                    and gate.num_controls() == 1
                    and gate.control_values == cirq.ProductOfSums(((1,),))
                ):
                    sub = gate.sub_gate
                    axis = next(
                        (axis for kind, axis in rotations[:3] if isinstance(sub, kind)), None
                    )
                    if axis is None:
                        check_matrix_width(len(qubits), max_matrix_qubits, location)
                        if not cirq.is_parameterized(operation) and cirq.has_unitary(operation):
                            operations.append(
                                Operation("unitary", qubits, matrix=cirq.unitary(operation))
                            )
                            continue
                        raise conversion_error(
                            "UNSUPPORTED_OPERATION",
                            "Unsupported controlled Cirq sub-gate.",
                            location,
                        )
                    pi = dependency("sympy", "cirq").pi if cirq.is_parameterized(sub) else math.pi
                    angle = sympy_expression(sub.exponent * pi, location)
                    operations.append(Operation("c" + axis, qubits, (angle,)))
                    # A sub-gate phase becomes a phase on the control, not a global phase.
                    correction = angle * (float(sub.global_shift) + 0.5)
                    if correction != Expression():
                        operations.append(Operation("p", (qubits[0],), (correction,)))
                        work += 1
                elif not cirq.is_parameterized(operation):
                    check_matrix_width(len(qubits), max_matrix_qubits, location)
                    if cirq.has_unitary(operation):
                        operations.append(
                            Operation("unitary", qubits, matrix=cirq.unitary(operation))
                        )
                    elif cirq.has_kraus(operation):
                        if cirq.measurement_key_names(operation):
                            raise conversion_error(
                                "CHANNEL_RECORD_UNSUPPORTED",
                                "Recorded Kraus indices need an instrument representation.",
                                location,
                            )
                        operations.append(Operation("kraus", qubits, kraus=cirq.kraus(operation)))
                    else:
                        raise conversion_error(
                            "UNSUPPORTED_OPERATION",
                            f"Cannot represent Cirq operation {operation!s}.",
                            location,
                        )
                else:
                    raise conversion_error(
                        "UNSUPPORTED_OPERATION",
                        f"Cannot represent Cirq operation {operation!s}.",
                        location,
                    )
        except ConversionError as exc:
            if any(d.code.endswith("_LIMIT") for d in exc.diagnostics):
                raise
            diagnostics.extend(exc.diagnostics)
        if work > max_operations:
            raise conversion_error(
                "EXPANSION_LIMIT", "Cirq import exceeds max_operations.", location
            )
    if diagnostics:
        raise ConversionError(diagnostics)
    if set(key_map) - set(keys):
        raise conversion_error("MEASUREMENT_MAP", "measurement_map contains unused keys.")
    from ...ir._control import coalesce_complementary_if_else

    return Circuit(
        len(order),
        coalesce_complementary_if_else(operations, len(order), num_clbits),
        num_clbits,
        phase,
    )


def to_cirq(circuit: Circuit, bindings=None, *, max_operations=100_000, max_depth=64):
    from ...ir.compiler import _check_circuit_limits, decompose

    _check_circuit_limits(circuit, max_operations=max_operations, max_depth=max_depth)
    circuit = bound_for_export(circuit, bindings)
    cirq = dependency("cirq", "cirq")
    from ..conversion import diagnose
    from ._cirq_loops import repeat_forms

    diagnostics = diagnose(circuit, "cirq", max_operations=max_operations, max_depth=max_depth)
    if diagnostics:
        raise ConversionError(diagnostics)
    circuit = decompose(circuit, max_operations=max_operations, max_depth=max_depth)
    loops = repeat_forms(circuit)
    qubits = cirq.LineQubit.range(circuit.num_qubits)
    fixed = {
        "id": cirq.I,
        "x": cirq.X,
        "y": cirq.Y,
        "z": cirq.Z,
        "h": cirq.H,
        "s": cirq.S,
        "sdg": cirq.S**-1,
        "t": cirq.T,
        "tdg": cirq.T**-1,
        "sx": cirq.X**0.5,
        "cx": cirq.CNOT,
        "cy": cirq.ControlledGate(cirq.Y),
        "cz": cirq.CZ,
        "swap": cirq.SWAP,
        "ccx": cirq.TOFFOLI,
    }
    native = cirq.Circuit()
    used = {q for _, op in circuit.walk_operations() for q in op.qubits}
    # Declare otherwise idle wires before measurement, so roundtrips stay terminal.
    for q in range(circuit.num_qubits):
        if q not in used:
            native.append(cirq.I(qubits[q]), strategy=cirq.InsertStrategy.NEW)
    written = set()

    def append(destination, operation, controls):
        destination.append(
            operation.with_classical_controls(*controls) if controls else operation,
            strategy=cirq.InsertStrategy.NEW,
        )

    def condition_expression(condition, bits):
        sympy = dependency("sympy", "cirq")
        return sympy.And(
            *(
                sympy.Eq(sympy.Symbol(f"c{bit}"), (condition.value >> i) & 1)
                for i, bit in enumerate(condition.bits)
                if bit in bits
            )
        )

    def emit(block, destination, controls=(), *, top=False):
        for index, op in enumerate(block.operations):
            targets = [qubits[q] for q in op.qubits]
            if top and index in loops:
                body, guard, inverted = loops[index]
                sub = cirq.Circuit()
                emit(body, sub)
                condition = condition_expression(guard, written)
                if inverted:
                    condition = dependency("sympy", "cirq").Not(condition)
                append(
                    destination,
                    cirq.CircuitOperation(
                        sub.freeze(),
                        use_repetition_ids=False,
                        repeat_until=cirq.SympyCondition(condition),
                    ),
                    controls,
                )
                continue
            if op.name == "if_else":
                sympy = dependency("sympy", "cirq")
                # Unwritten IR storage is zero; Cirq raises on missing keys.
                # Fold these constants rather than creating phantom measurements.
                expected = [
                    (bit, (op.condition.value >> i) & 1) for i, bit in enumerate(op.condition.bits)
                ]
                if any(bit not in written and value for bit, value in expected):
                    emit(op.blocks[1], destination, controls)
                else:
                    terms = [
                        sympy.Eq(sympy.Symbol(f"c{bit}"), value)
                        for bit, value in expected
                        if bit in written
                    ]
                    if not terms:
                        emit(op.blocks[0], destination, controls)
                    else:
                        predicate = sympy.And(*terms)
                        emit(op.blocks[0], destination, controls + (predicate,))
                        emit(op.blocks[1], destination, controls + (sympy.Not(predicate),))
                continue
            if op.name == "reset":
                gate = cirq.reset(targets[0])
            elif op.name in CHANNEL_GATES:
                from ...sim.density import channel_kraus

                gate = cirq.KrausChannel(channel_kraus(op), validate=True).on(*targets)
            elif op.name == "measure":
                gate = cirq.measure(*targets, key=f"c{op.clbits[0]}")
                written.add(op.clbits[0])
            elif op.name == "unitary":
                gate = cirq.MatrixGate(np.asarray(op.matrix)).on(*targets)
            elif op.name in fixed:
                gate = fixed[op.name].on(*targets)
            else:
                expr = op.params[0]
                angle = to_sympy(expr, real_symbols=False) if expr.parameters else expr.constant
                if op.name in {"rx", "ry", "rz"}:
                    gate = getattr(cirq, op.name)(angle).on(*targets)
                elif op.name == "p":
                    pi = dependency("sympy", "cirq").pi if expr.parameters else math.pi
                    gate = cirq.ZPowGate(exponent=angle / pi).on(*targets)
                else:
                    kind = {"rxx": cirq.XXPowGate, "ryy": cirq.YYPowGate, "rzz": cirq.ZZPowGate}[
                        op.name
                    ]
                    pi = dependency("sympy", "cirq").pi if expr.parameters else math.pi
                    gate = kind(exponent=angle / pi, global_shift=-0.5).on(*targets)
            append(destination, gate, controls)
        phase = block.global_phase
        if phase.parameters:
            if not qubits:
                raise conversion_error(
                    "CIRQ_SYMBOLIC_GLOBAL_PHASE",
                    "Cirq cannot represent a symbolic global phase on a 0-qubit circuit.",
                )
            sympy = dependency("sympy", "cirq")
            angle = to_sympy(phase, real_symbols=False)
            exponent = angle / sympy.pi
            # Cirq 1.7's GlobalPhaseGate crashes str(circuit) on symbolic coefficients;
            # ZPowGate(e, 0) followed by ZPowGate(-e, -1) equals exp(i * pi * e) * I.
            append(
                destination,
                cirq.ZPowGate(exponent=exponent, global_shift=0.0).on(qubits[0]),
                controls,
            )
            append(
                destination,
                cirq.ZPowGate(exponent=-exponent, global_shift=-1.0).on(qubits[0]),
                controls,
            )
        elif phase.constant:
            coefficient = np.exp(1j * phase.constant)
            append(destination, cirq.global_phase_operation(coefficient), controls)

    emit(circuit, native, top=True)
    return native
