"""PennyLane tape conversion; return measurements remain separate from IR storage writes."""

from ...errors import ConversionError, conversion_error
from ...ir.core import CHANNEL_GATES, Circuit, Operation
from ._common import bound_for_export, dependency, is_autodiff_value, numeric

_NAMES = {
    "barrier": "Barrier",
    "id": "Identity",
    "x": "PauliX",
    "y": "PauliY",
    "z": "PauliZ",
    "h": "Hadamard",
    "s": "S",
    "t": "T",
    "sx": "SX",
    "rx": "RX",
    "ry": "RY",
    "rz": "RZ",
    "p": "PhaseShift",
    "cx": "CNOT",
    "cy": "CY",
    "cz": "CZ",
    "swap": "SWAP",
    "ccx": "Toffoli",
    "rxx": "IsingXX",
    "ryy": "IsingYY",
    "rzz": "IsingZZ",
    "u": "U3",
    "cp": "ControlledPhaseShift",
    "crx": "CRX",
    "cry": "CRY",
    "crz": "CRZ",
    "ch": "CH",
    "cswap": "CSWAP",
    "iswap": "ISWAP",
    "amplitude_damping": "AmplitudeDamping",
    "phase_damping": "PhaseDamping",
    "depolarizing": "DepolarizingChannel",
    "bit_flip": "BitFlip",
    "phase_flip": "PhaseFlip",
}


def _wire_order(tape, requested):
    labels = tuple(
        dict.fromkeys(
            (
                *tape.wires,
                *(
                    wire
                    for operation in tape.operations
                    for wire in getattr(operation, "work_wires", ())
                ),
            )
        )
    )
    if requested is None:
        requested = (sorted(labels) if all(isinstance(q, int) for q in labels) else labels) or (0,)
    order = tuple(requested)
    if not order or len(set(order)) != len(order) or not set(labels) <= set(order):
        raise conversion_error("WIRE_ORDER", "wire_order must contain all used wires exactly once.")
    return order


def _expectation_readout(tape, *, description_limit, wire_limit, wire_order=None, **options):
    """Import analytic Pauli expectations in return order, including readout-only wires."""
    from numbers import Complex, Real

    from ...errors import ResourceError
    from ...ir.observables import Hamiltonian, PauliString

    qml = dependency("pennylane", "pennylane")
    if not isinstance(tape, qml.tape.QuantumScript):
        raise conversion_error("SOURCE_TYPE", "Expected a PennyLane QuantumScript/QuantumTape.")
    if tape.shots.total_shots is not None:
        raise conversion_error(
            "SHOTS_METADATA", "Certified tape expectations require analytic shots."
        )
    order = _wire_order(tape, wire_order)
    if len(order) > wire_limit or len(order) * len(tape.measurements) > description_limit:
        raise ResourceError("PennyLane readout descriptions exceed the configured budget.")
    mapping = {wire: i for i, wire in enumerate(order)}
    outputs, work = [], 0
    for index, measurement in enumerate(tape.measurements):
        location = f"measurements[{index}]"
        if type(measurement) is not qml.measurements.ExpectationMP or measurement.obs is None:
            raise conversion_error(
                "READOUT_UNSUPPORTED", "Expected an analytic Pauli expectation.", location
            )
        sentence = measurement.obs.pauli_rep
        if sentence is None:
            raise conversion_error(
                "READOUT_UNSUPPORTED", "The observable requires a Pauli expansion.", location
            )
        work += len(order) * max(1, len(sentence))
        if work > description_limit:
            raise ResourceError("PennyLane Pauli descriptions exceed the configured budget.")
        terms = []
        for word, coefficient in sentence.items():
            if (
                isinstance(coefficient, Complex)
                and not isinstance(coefficient, Real)
                and coefficient.imag == 0
            ):
                coefficient = coefficient.real
            paulis = ["I"] * len(order)
            for wire, pauli in word.items():
                paulis[mapping[wire]] = pauli
            terms.append(PauliString("".join(paulis), numeric(coefficient, location)))
        outputs.append(Hamiltonian(tuple(terms) or (PauliString("I" * len(order), 0.0),)))
    operations = qml.tape.QuantumScript(tape.operations)
    return from_pennylane(operations, wire_order=order, **options), tuple(outputs)


def _with_num_clbits(ops, n_qubits: int, n_clbits: int):
    return tuple(
        Operation(
            op.name,
            op.qubits,
            op.params,
            op.clbits,
            op.matrix,
            op.kraus,
            op.condition,
            tuple(
                Circuit(
                    n_qubits,
                    _with_num_clbits(b.operations, n_qubits, n_clbits),
                    num_clbits=n_clbits,
                    global_phase=b.global_phase,
                )
                for b in op.blocks
            ),
        )
        if op.name == "if_else"
        else op
        for op in ops
    )


def from_pennylane(
    tape,
    *,
    wire_order=None,
    expand=True,
    max_depth=64,
    max_operations=100_000,
    max_matrix_qubits=None,
) -> Circuit:
    return _from_pennylane_impl(
        tape,
        wire_order=wire_order,
        expand=expand,
        max_depth=max_depth,
        max_operations=max_operations,
        max_matrix_qubits=max_matrix_qubits,
        meas_map=None,
        op_budget=None,
    )


def _from_pennylane_impl(
    tape,
    *,
    wire_order=None,
    expand=True,
    max_depth=64,
    max_operations=100_000,
    max_matrix_qubits=None,
    meas_map=None,
    op_budget=None,
) -> Circuit:
    from ...ir.core import integer
    from ._common import check_matrix_width

    integer(max_operations, "max_operations")
    integer(max_depth, "max_depth")
    if max_matrix_qubits is not None:
        max_matrix_qubits = integer(max_matrix_qubits, "max_matrix_qubits", 1)
    qml = dependency("pennylane", "pennylane")
    if not isinstance(tape, qml.tape.QuantumScript):
        raise conversion_error("SOURCE_TYPE", "Expected a PennyLane QuantumScript/QuantumTape.")
    diagnostics, operations = [], []
    if tape.measurements:
        diagnostics.extend(
            conversion_error(
                "READOUT_UNSUPPORTED",
                "PennyLane return measurements are not IR classical bit writes.",
                "measurements",
                "Convert the operation-only tape; declare observables separately.",
            ).diagnostics
        )
    if tape.shots.total_shots is not None:
        diagnostics.extend(
            conversion_error(
                "SHOTS_METADATA",
                "IR does not store PennyLane shot configuration.",
                "shots",
                "Pass shots as an execution option.",
            ).diagnostics
        )
    from ...ir._control import coalesce_complementary_if_else
    from ...ir.core import ClassicalCondition

    wire_order = _wire_order(tape, wire_order)
    mapping = {q: i for i, q in enumerate(wire_order)}
    reverse = {v: k for k, v in _NAMES.items()}
    phase = 0.0
    if meas_map is None:
        meas_map = {}
    if op_budget is None:
        op_budget = [max_operations]
    for index, op in enumerate(tape.operations):
        location = f"operations[{index}]"
        prev_len = len(operations)
        skip_charge = False
        name = reverse.get(op.name)
        if name and type(op) is not getattr(qml, _NAMES[name]):
            name = None
        if isinstance(op, qml.ops.op_math.Adjoint):
            name = {qml.S: "sdg", qml.T: "tdg", qml.SX: "sxdg"}.get(type(op.base))
        try:
            if any(is_autodiff_value(value) for value in op.data):
                raise conversion_error(
                    "AUTODIFF_GRAPH",
                    "Use NativePennyLaneLayer to preserve a QNode training graph.",
                    location,
                )
            if type(op) is qml.GlobalPhase:
                # PennyLane GlobalPhase(phi) = exp(-i phi) I.
                phase -= numeric(op.data[0], location)
            elif type(op) is qml.Identity:
                if len(op.wires) > op_budget[0]:
                    raise conversion_error(
                        "EXPANSION_LIMIT", "Identity exceeds max_operations.", location
                    )
                operations.extend(Operation("id", (mapping[q],)) for q in op.wires)
            elif type(op) is qml.Barrier:
                wires = tuple(mapping[q] for q in (op.wires or wire_order))
                operations.append(Operation("barrier", wires))
            elif name:
                operations.append(
                    Operation(
                        name,
                        tuple(mapping[q] for q in op.wires),
                        tuple(numeric(p, location) for p in op.data),
                    )
                )
            elif type(op) is qml.U2:
                from math import pi

                operations.append(
                    Operation(
                        "u",
                        tuple(mapping[q] for q in op.wires),
                        (pi / 2,) + tuple(numeric(p, location) for p in op.data),
                    )
                )
            elif type(op) is qml.Rot:
                wire = tuple(mapping[q] for q in op.wires)
                values = tuple(numeric(p, location) for p in op.data)
                operations.extend(
                    Operation(axis, wire, (angle,))
                    for axis, angle in zip(("rz", "ry", "rz"), values, strict=True)
                )
            elif isinstance(op, qml.operation.Channel):
                check_matrix_width(len(op.wires), max_matrix_qubits, location)
                operations.append(
                    Operation(
                        "kraus", tuple(mapping[q] for q in op.wires), kraus=op.kraus_matrices()
                    )
                )
            elif (
                hasattr(qml.ops, "MidMeasureMP")
                and isinstance(op, qml.ops.MidMeasureMP)
                or type(op).__name__ in {"MidMeasure", "MidMeasureMP"}
            ):
                if getattr(op, "postselect", None) is not None:
                    raise conversion_error(
                        "UNSUPPORTED_OPERATION",
                        "Postselected mid-circuit measurements are not supported in IR.",
                        location,
                    )
                cl_idx = len(meas_map)
                meas_map[op] = cl_idx
                q_idx = mapping[op.wires[0]]
                operations.append(Operation("measure", (q_idx,), clbits=(cl_idx,)))
                if getattr(op, "reset", False):
                    operations.append(Operation("reset", (q_idx,)))
            elif (
                type(op).__name__ == "Conditional"
                and hasattr(op, "meas_val")
                and (hasattr(op, "then_op") or hasattr(op, "base"))
            ):
                mv = op.meas_val
                meas_list = getattr(mv, "measurements", ())
                branches = getattr(mv, "branches", {})
                if not meas_list or any(m not in meas_map for m in meas_list):
                    raise conversion_error(
                        "UNSUPPORTED_OPERATION",
                        "Conditional references an unmapped mid-circuit measurement.",
                        location,
                    )
                true_keys = [k for k, v in branches.items() if bool(v)]
                false_keys = [k for k, v in branches.items() if not bool(v)]
                if len(true_keys) != 1 and len(false_keys) != 1:
                    raise conversion_error(
                        "UNSUPPORTED_OPERATION",
                        "Conditional must match a single classical bitstring or its complement.",
                        location,
                    )
                is_negated = len(true_keys) != 1
                key = false_keys[0] if is_negated else true_keys[0]
                bits = tuple(meas_map[m] for m in meas_list)
                val = sum((int(b) & 1) << idx for idx, b in enumerate(key))
                if max_depth == 0:
                    raise conversion_error(
                        "EXPANSION_LIMIT", "Conditional nesting exceeds max_depth.", location
                    )
                if op_budget[0] < 1:
                    raise conversion_error(
                        "EXPANSION_LIMIT", "Expanded tape exceeds max_operations.", location
                    )
                op_budget[0] -= 1
                cond = ClassicalCondition(bits=bits, value=val)
                body_circ = _from_pennylane_impl(
                    qml.tape.QuantumScript([getattr(op, "then_op", getattr(op, "base", None))], []),
                    wire_order=wire_order,
                    expand=expand,
                    max_depth=max_depth - 1,
                    max_operations=op_budget[0],
                    max_matrix_qubits=max_matrix_qubits,
                    meas_map=meas_map,
                    op_budget=op_budget,
                )
                empty_circ = Circuit(len(wire_order), ())
                blocks = (empty_circ, body_circ) if is_negated else (body_circ, empty_circ)
                operations.append(Operation("if_else", (), condition=cond, blocks=blocks))
                skip_charge = True
            elif type(op) is qml.QubitUnitary:
                check_matrix_width(len(op.wires), max_matrix_qubits, location)
                operations.append(
                    Operation("unitary", tuple(mapping[q] for q in op.wires), matrix=qml.matrix(op))
                )
            elif expand and getattr(op, "has_decomposition", False):
                if max_depth == 0:
                    raise conversion_error(
                        "EXPANSION_LIMIT", "Template expansion exceeds max_depth.", location
                    )
                child = _from_pennylane_impl(
                    qml.tape.QuantumScript(op.decomposition(), []),
                    wire_order=wire_order,
                    expand=expand,
                    max_depth=max_depth - 1,
                    max_operations=op_budget[0],
                    max_matrix_qubits=max_matrix_qubits,
                    meas_map=meas_map,
                    op_budget=op_budget,
                )
                operations.extend(child.operations)
                phase += child.global_phase.constant
                skip_charge = True
            elif expand and getattr(op, "has_matrix", False):
                check_matrix_width(len(op.wires), max_matrix_qubits, location)
                operations.append(
                    Operation("unitary", tuple(mapping[q] for q in op.wires), matrix=qml.matrix(op))
                )
            else:
                raise conversion_error(
                    "UNSUPPORTED_OPERATION", f"Cannot represent PennyLane {op.name!r}.", location
                )
            if not skip_charge:
                op_budget[0] -= len(operations) - prev_len
            if op_budget[0] < 0:
                raise conversion_error(
                    "EXPANSION_LIMIT", "Expanded tape exceeds max_operations.", location
                )
        except ConversionError as exc:
            if any(d.code.endswith("_LIMIT") for d in exc.diagnostics):
                raise
            diagnostics.extend(exc.diagnostics)
    if diagnostics:
        raise ConversionError(diagnostics)
    n_clbits = len(meas_map)
    coalesced = coalesce_complementary_if_else(operations, len(wire_order), n_clbits)
    if n_clbits:
        coalesced = _with_num_clbits(coalesced, len(wire_order), n_clbits)
    return Circuit(len(wire_order), coalesced, num_clbits=n_clbits, global_phase=phase)


def to_pennylane(circuit: Circuit, bindings=None, *, max_operations=100_000, max_depth=64):
    from ...ir._control import flatten_static_control
    from ...ir.compiler import _check_circuit_limits

    _check_circuit_limits(circuit, max_operations=max_operations, max_depth=max_depth)
    circuit = bound_for_export(circuit, bindings)
    circuit = flatten_static_control(circuit)
    qml = dependency("pennylane", "pennylane")
    from ..conversion import diagnose

    diagnostics = diagnose(circuit, "pennylane", max_operations=max_operations, max_depth=max_depth)
    if diagnostics:
        raise ConversionError(diagnostics)
    operations = []
    with qml.QueuingManager.stop_recording():
        used = set()
        for op in circuit.operations:
            used.update(op.qubits)
            if op.name == "reset" or op.name in CHANNEL_GATES:
                from ...sim.density import channel_kraus

                operations.append(qml.QubitChannel(channel_kraus(op), wires=op.qubits))
            elif op.name == "unitary":
                import numpy as np

                operations.append(qml.QubitUnitary(np.asarray(op.matrix), wires=op.qubits))
            elif op.name in {"sdg", "tdg", "sxdg"}:
                base = {"sdg": qml.S, "tdg": qml.T, "sxdg": qml.SX}[op.name]
                operations.append(qml.adjoint(base)(wires=op.qubits))
            else:
                operations.append(
                    getattr(qml, _NAMES[op.name])(*(p.constant for p in op.params), wires=op.qubits)
                )
        for q in range(circuit.num_qubits):
            if q not in used:
                operations.append(qml.Identity(wires=q))
        if circuit.global_phase.constant:
            operations.append(qml.GlobalPhase(-circuit.global_phase.constant))
    return qml.tape.QuantumScript(operations, [])
