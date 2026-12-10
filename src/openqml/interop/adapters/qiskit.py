"""Qiskit QuantumCircuit <-> IR, preserving wire indices, angles and global phase."""

import math
from dataclasses import replace
from numbers import Real

from ...errors import ConversionError, ValidationError, conversion_error
from ...ir.core import CHANNEL_GATES, Circuit, ClassicalCondition, Operation
from ...ir.parameters import Expression
from ._common import bound_for_export, dependency, numeric, reverse_local_basis, sympy_expression


def _angle(value, location):
    parameters = getattr(value, "parameters", set())
    if not parameters:
        return Expression(constant=numeric(value, location))
    try:
        symbolic = value.sympify()
    except (AttributeError, TypeError, NotImplementedError):
        symbolic = NotImplemented
    if symbolic is not NotImplemented:
        return sympy_expression(symbolic, location)
    from qiskit.circuit import Parameter as QiskitParameter

    from ...ir.parameters import Parameter
    from .openqasm import _angle as parse_angle

    renamed = {
        parameter: QiskitParameter(f"_oq_{index}")
        for index, parameter in enumerate(sorted(parameters, key=lambda item: item.name))
    }
    symbols = {encoded.name: Parameter(original.name) for original, encoded in renamed.items()}
    return parse_angle(str(value.subs(renamed)), symbols, location).substitute(symbols)


def _logical_layout(circuit, layout, max_operations, max_depth):
    from ...ir.compiler import _check_circuit_limits

    try:
        initial = tuple(layout.initial_index_layout(filter_ancillas=True))
        final = tuple(layout.final_index_layout(filter_ancillas=True))
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise conversion_error("QISKIT_LAYOUT", "Cannot read the transpiled qubit layout.") from exc
    width = len(initial)
    if (
        not width
        or len(final) != width
        or len(set(initial)) != width
        or set(initial) != set(final)
        or any(wire < 0 or wire >= circuit.num_qubits for wire in initial)
    ):
        raise conversion_error(
            "QISKIT_LAYOUT",
            "Logical input and output must use the same physical wires. "
            "Use source_options={'layout': 'physical'} to retain the routed register.",
        )
    wires = {physical: logical for logical, physical in enumerate(initial)}
    _check_circuit_limits(circuit, max_operations=max_operations, max_depth=max_depth)
    if any(wire not in wires for op in circuit._unique_operations() for wire in op.qubits):
        raise conversion_error(
            "QISKIT_LAYOUT_ANCILLA",
            "The transpiled circuit uses auxiliary wires. "
            "Use source_options={'layout': 'physical'} to retain them.",
        )
    mapped = {}

    def remap(body):
        key = id(body)
        if key not in mapped:
            operations = tuple(
                replace(
                    op,
                    qubits=tuple(wires[q] for q in op.qubits),
                    blocks=tuple(remap(block) for block in op.blocks),
                )
                for op in body.operations
            )
            mapped[key] = Circuit(width, operations, body.num_clbits, body.global_phase)
        return mapped[key]

    result = remap(circuit)
    positions = [wires[q] for q in final]
    occupants = [0] * width
    for logical, position in enumerate(positions):
        occupants[position] = logical
    for logical in range(width):
        position = positions[logical]
        if position != logical:
            displaced = occupants[logical]
            result = result.swap(logical, position)
            occupants[position] = displaced
            positions[displaced] = position
    _check_circuit_limits(result, max_operations=max_operations, max_depth=max_depth)
    return result


def from_qiskit(
    native,
    *,
    expand=True,
    max_operations=100_000,
    max_depth=64,
    max_matrix_qubits=10,
    classical_inputs=None,
    layout="logical",
    _loop_budget=None,
    _context=None,
) -> Circuit:
    from ...ir.core import integer
    from ._common import check_matrix_width

    integer(max_operations, "max_operations")
    integer(max_depth, "max_depth")
    integer(max_matrix_qubits, "max_matrix_qubits", 1)
    qiskit = dependency("qiskit", "qiskit")
    library = dependency("qiskit.circuit.library", "qiskit")
    from qiskit.circuit import (
        AnnotatedOperation,
        Barrier,
        Delay,
        ForLoopOp,
        IfElseOp,
        Instruction,
        Measure,
        Reset,
        SwitchCaseOp,
    )

    nested = _loop_budget is not None
    if _loop_budget is None:
        _loop_budget = {"remaining": max_operations}
    if _context is None:
        _context = {"angles": {}, "bodies": {}}
    cache_key = (id(native), expand, max_depth, max_matrix_qubits)
    cached = _context["bodies"].get(cache_key)
    if cached is not None and cached[0] is native:
        _, result, cost, loop_cost = cached
        if cost > max_operations or loop_cost > _loop_budget["remaining"]:
            raise conversion_error("EXPANSION_LIMIT", "Cached body exceeds the expansion budget.")
        _loop_budget["remaining"] -= loop_cost
        return result
    loop_start = _loop_budget["remaining"]

    def angle(value, location):
        key = id(value)
        cached = _context["angles"].get(key)
        if cached is None or cached[0] is not value:
            cached = (value, _angle(value, location))
            _context["angles"][key] = cached
        return cached[1]

    standard_classes = {
        getattr(library, name)
        for name in (
            "IGate",
            "XGate",
            "YGate",
            "ZGate",
            "HGate",
            "SGate",
            "SdgGate",
            "TGate",
            "TdgGate",
            "SXGate",
            "RXGate",
            "RYGate",
            "RZGate",
            "PhaseGate",
            "U1Gate",
            "CXGate",
            "CYGate",
            "CZGate",
            "SwapGate",
            "CCXGate",
            "RXXGate",
            "RYYGate",
            "RZZGate",
            "UGate",
            "U3Gate",
            "U2Gate",
            "SXdgGate",
            "CPhaseGate",
            "CU1Gate",
            "CRXGate",
            "CRYGate",
            "CRZGate",
            "CHGate",
            "CSwapGate",
            "iSwapGate",
        )
    } | {Barrier, Measure, Reset}
    if not isinstance(native, qiskit.QuantumCircuit):
        raise conversion_error("SOURCE_TYPE", "Expected a Qiskit QuantumCircuit.")
    if layout not in ("logical", "physical"):
        raise conversion_error("QISKIT_LAYOUT", "layout must be logical or physical.")
    if not nested and layout == "logical" and native.layout is not None:
        physical = from_qiskit(
            native,
            expand=expand,
            max_operations=max_operations,
            max_depth=max_depth,
            max_matrix_qubits=max_matrix_qubits,
            classical_inputs=classical_inputs,
            layout="physical",
        )
        return _logical_layout(physical, native.layout, max_operations, max_depth)
    if not native.num_qubits and not nested:
        raise conversion_error("NO_QUBITS", "A top-level IR circuit needs at least one qubit.")
    from ._qiskit_flow import has_jumps, lower_jumps

    if has_jumps(native, max_operations):
        return lower_jumps(
            native,
            expand=expand,
            max_operations=max_operations,
            max_depth=max_depth,
            max_matrix_qubits=max_matrix_qubits,
            context=_context,
            classical_inputs=classical_inputs,
        )
    if classical_inputs:
        raise conversion_error("CLASSICAL_STORAGE", "classical_inputs has no declared inputs.")
    # Empty SDK bodies can carry only a phase/control structure. Their internal
    # placeholder has no quantum operands and is mapped onto a parent wire.
    width = max(1, native.num_qubits)
    operations, diagnostics = [], []
    used = 0

    def append(operation, location):
        nonlocal used
        cost = 1 + sum(1 for block in operation.blocks for _ in block.walk_operations())
        if used + cost > max_operations:
            raise conversion_error(
                "EXPANSION_LIMIT", "Expanded program exceeds max_operations.", location
            )
        operations.append(operation)
        used += cost

    phase = angle(native.global_phase, "global_phase")
    from ...ir.core import GATES

    for index, item in enumerate(native.data):
        op, location = item.operation, f"operations[{index}]"
        name = {"i": "id", "u1": "p", "u2": "u", "u3": "u", "cu1": "cp"}.get(op.name, op.name)
        if isinstance(op, AnnotatedOperation):
            from ._qiskit_annotations import annotated_definition

            if not expand or max_depth == 0:
                raise conversion_error(
                    "EXPANSION_LIMIT", "Deferred gates require admitted expansion depth.", location
                )
            key = id(op), max_depth, max_matrix_qubits
            cache = _context.setdefault("annotations", {})
            cached = cache.get(key)
            if cached is not None and cached[0] is op:
                definition = cached[1]
            else:
                definition = annotated_definition(
                    op,
                    max_operations=max_operations - used,
                    max_depth=max_depth,
                    max_matrix_qubits=max_matrix_qubits,
                    location=location,
                )
                cache[key] = op, definition
            child = from_qiskit(
                definition,
                expand=True,
                max_operations=max_operations - used,
                max_depth=max_depth - 1,
                max_matrix_qubits=max_matrix_qubits,
                _loop_budget=_loop_budget,
                _context=_context,
            )
            mapped = Circuit(width, num_clbits=native.num_clbits).compose(
                child,
                qubits=tuple(native.find_bit(q).index for q in item.qubits) or (0,),
                clbits=tuple(native.find_bit(c).index for c in item.clbits),
            )
            for operation in mapped.operations:
                append(operation, location)
            phase += child.global_phase
            continue
        if isinstance(op, SwitchCaseOp):
            from ._qiskit_switch import lower_switch

            lowered = lower_switch(
                op,
                native,
                item,
                width=width,
                location=location,
                expand=expand,
                max_operations=max_operations - used,
                max_depth=max_depth,
                max_matrix_qubits=max_matrix_qubits,
                loop_budget=_loop_budget,
                context=_context,
            )
            for operation in lowered.operations:
                append(operation, location)
            phase += lowered.global_phase
            continue
        if isinstance(op, IfElseOp):
            if used >= max_operations:
                raise conversion_error(
                    "EXPANSION_LIMIT", "Control node exceeds max_operations.", location
                )
            if max_depth == 0:
                raise conversion_error(
                    "EXPANSION_LIMIT", "Control blocks exceed max_depth.", location
                )
            blocks = []
            remaining = max_operations - used - 1
            for body in op.blocks:
                child = from_qiskit(
                    body,
                    expand=expand,
                    max_operations=remaining,
                    max_depth=max_depth - 1,
                    max_matrix_qubits=max_matrix_qubits,
                    _loop_budget=_loop_budget,
                    _context=_context,
                )
                remaining -= sum(1 for _ in child.walk_operations())
                blocks.append(
                    Circuit(width, num_clbits=native.num_clbits).compose(
                        child,
                        qubits=tuple(native.find_bit(q).index for q in item.qubits)
                        if body.num_qubits
                        else (0,),
                        clbits=tuple(native.find_bit(c).index for c in item.clbits),
                    )
                )
            if len(blocks) == 1:
                blocks.append(Circuit(width, num_clbits=native.num_clbits))
            try:
                condition = _condition(
                    op.condition,
                    native,
                    location,
                    max_depth=max_depth,
                    max_operations=max_operations - used,
                )
            except ConversionError:
                if isinstance(op.condition, tuple):
                    raise
                from ._classical_predicate import lower_predicate

                lowered = lower_predicate(
                    op.condition,
                    native,
                    tuple(blocks),
                    max_operations=max_operations - used,
                    max_depth=max_depth,
                    location=location,
                )
                for operation in lowered.operations:
                    append(operation, location)
                phase += lowered.global_phase
            else:
                append(
                    Operation("if_else", (), condition=condition, blocks=tuple(blocks)), location
                )
            continue
        if isinstance(op, ForLoopOp) and expand:
            from numbers import Integral

            from qiskit.circuit import Parameter

            indexset, variable, body = op.params
            if not isinstance(indexset, (range, tuple, list)):
                raise conversion_error(
                    "STATIC_LOOP_INDEX", "Use a finite integer index set.", location
                )
            try:
                count = len(indexset)
            except OverflowError as exc:
                raise conversion_error(
                    "EXPANSION_LIMIT", "Loop index set exceeds the budget.", location
                ) from exc
            if count == 0:
                continue
            if count > _loop_budget["remaining"] or max_depth == 0:
                raise conversion_error(
                    "EXPANSION_LIMIT", "Static loop exceeds the expansion budget/depth.", location
                )
            if variable is not None and not isinstance(variable, Parameter):
                raise conversion_error(
                    "CLASSICAL_LOOP_VARIABLE",
                    "Runtime loop variables need native execution.",
                    location,
                )
            if any(
                isinstance(value, bool) or not isinstance(value, Integral) for value in indexset
            ):
                raise conversion_error(
                    "STATIC_LOOP_INDEX", "Loop indices must be integers.", location
                )
            # Import one symbolic body, then bind/map immutable IR values. The
            # shared work counter also bounds nested phase-only/empty loops.
            before = _loop_budget["remaining"]
            child = from_qiskit(
                body,
                expand=expand,
                max_operations=(max_operations - used) // count,
                max_depth=max_depth - 1,
                max_matrix_qubits=max_matrix_qubits,
                _loop_budget=_loop_budget,
                _context=_context,
            )
            nested_work = before - _loop_budget["remaining"]
            extra = count + (count - 1) * nested_work
            if extra > _loop_budget["remaining"]:
                raise conversion_error(
                    "EXPANSION_LIMIT", "Nested loop work exceeds max_operations.", location
                )
            _loop_budget["remaining"] -= extra
            mapped = Circuit(width, num_clbits=native.num_clbits).compose(
                child,
                qubits=tuple(native.find_bit(q).index for q in item.qubits)
                if body.num_qubits
                else (0,),
                clbits=tuple(native.find_bit(c).index for c in item.clbits),
            )
            phases = []
            for value in indexset:
                try:
                    instance = (
                        mapped.bind({variable.name: int(value)}, partial=True)
                        if variable is not None and variable.name in mapped.parameters
                        else mapped
                    )
                except ValidationError as exc:
                    raise conversion_error(
                        "STATIC_LOOP_BINDING",
                        f"Invalid expression at loop index {value}: {exc}",
                        location,
                    ) from exc
                for operation in instance.operations:
                    append(operation, location)
                phases.append(instance.global_phase)
            # Balanced addition avoids a recursion-depth-sized phase graph.
            while len(phases) > 1:
                phases = [
                    phases[i] + phases[i + 1] if i + 1 < len(phases) else phases[i]
                    for i in range(0, len(phases), 2)
                ]
            phase += phases[0]
            continue
        native_channel = (
            op.name == "kraus" and op.base_class is Instruction and op.definition is None
        ) or (
            op.name == "quantum_channel"
            and type(op).__module__.startswith("qiskit_aer.")
            and hasattr(op, "_quantum_error")
        )
        if native_channel:
            from qiskit.quantum_info import Kraus

            check_matrix_width(len(item.qubits), max_matrix_qubits, location)
            matrices = (
                op.params
                if op.name == "kraus"
                else Kraus(op._quantum_error.to_quantumchannel()).data
            )
            append(
                Operation(
                    "kraus",
                    tuple(native.find_bit(q).index for q in item.qubits),
                    kraus=tuple(reverse_local_basis(k) for k in matrices),
                ),
                location,
            )
            continue
        if (
            name not in GATES
            or op.base_class not in standard_classes
            or getattr(op, "condition", None) is not None
            or (item.clbits and name != "measure")
        ):
            try:
                if isinstance(op, Delay):
                    raise conversion_error(
                        "TIMING_UNSUPPORTED", "IR cannot retain this delay duration/unit.", location
                    )
                if getattr(op, "condition", None) is not None or hasattr(op, "blocks"):
                    raise conversion_error(
                        "CLASSICAL_CONTROL",
                        "Use equality if/else, switch cases or finite static for loops for IR.",
                        location,
                    )
                if isinstance(op, library.UnitaryGate):
                    check_matrix_width(len(item.qubits), max_matrix_qubits, location)
                    append(
                        Operation(
                            "unitary",
                            tuple(native.find_bit(q).index for q in item.qubits),
                            matrix=reverse_local_basis(op.to_matrix()),
                        ),
                        location,
                    )
                    continue
                definition = getattr(op, "definition", None) if expand else None
                if definition is not None:
                    if max_depth == 0:
                        raise conversion_error(
                            "EXPANSION_LIMIT", "Custom gate expansion exceeds max_depth.", location
                        )
                    child = from_qiskit(
                        definition,
                        expand=expand,
                        max_operations=max_operations - used,
                        max_depth=max_depth - 1,
                        max_matrix_qubits=max_matrix_qubits,
                        _loop_budget=_loop_budget,
                        _context=_context,
                    )
                    qmap = tuple(native.find_bit(q).index for q in item.qubits)
                    cmap = tuple(native.find_bit(c).index for c in item.clbits)
                    mapped = Circuit(width, num_clbits=native.num_clbits).compose(
                        child, qubits=qmap if definition.num_qubits else (0,), clbits=cmap
                    )
                    for v in mapped.operations:
                        append(v, location)
                    phase += child.global_phase
                elif expand and not getattr(op, "parameters", set()) and not item.clbits:
                    from qiskit.quantum_info import Operator

                    check_matrix_width(len(item.qubits), max_matrix_qubits, location)
                    value = reverse_local_basis(Operator(op).data)
                    append(
                        Operation(
                            "unitary",
                            tuple(native.find_bit(q).index for q in item.qubits),
                            matrix=value,
                        ),
                        location,
                    )
                else:
                    raise conversion_error(
                        "UNSUPPORTED_OPERATION", f"Cannot expand {op.name!r}.", location
                    )
                if len(operations) > max_operations:
                    raise conversion_error(
                        "EXPANSION_LIMIT", "Expanded program exceeds max_operations.", location
                    )
                continue
            except ConversionError as exc:
                if any(d.code.endswith("_LIMIT") for d in exc.diagnostics):
                    raise
                diagnostics.extend(exc.diagnostics)
                continue
            except Exception as exc:
                diagnostics.extend(
                    conversion_error(
                        "UNSUPPORTED_OPERATION", f"Cannot import {op.name!r}: {exc}", location
                    ).diagnostics
                )
                continue
        try:
            params = tuple(angle(p, location) for p in op.params)
            if op.name == "u2":
                from math import pi

                params = (Expression(constant=pi / 2),) + params
            append(
                Operation(
                    name,
                    tuple(native.find_bit(q).index for q in item.qubits),
                    params,
                    tuple(native.find_bit(c).index for c in item.clbits),
                ),
                location,
            )
        except ConversionError as exc:
            if any(d.code.endswith("_LIMIT") for d in exc.diagnostics):
                raise
            diagnostics.extend(exc.diagnostics)
        except ValidationError as exc:
            diagnostics.extend(
                conversion_error("INVALID_OPERATION", str(exc), location).diagnostics
            )
    if diagnostics:
        raise ConversionError(diagnostics)
    result = Circuit(width, tuple(operations), native.num_clbits, phase)
    _context["bodies"][cache_key] = (native, result, used, loop_start - _loop_budget["remaining"])
    return result


def _pauli_operator(observable, width):
    SparsePauliOp = dependency("qiskit.quantum_info", "qiskit").SparsePauliOp

    from ...ir.observables import PauliString, _pauli_sites, _pauli_terms

    terms = _pauli_terms(observable)
    if isinstance(terms[0], PauliString):
        return SparsePauliOp.from_list([(term.paulis[::-1], term.coefficient) for term in terms])
    entries = []
    for term in terms:
        sites = _pauli_sites(term)
        entries.append(("".join(p for _, p in sites), [q for q, _ in sites], term.coefficient))
    return SparsePauliOp.from_sparse_list(entries, num_qubits=width)


def to_qiskit(circuit: Circuit, bindings=None, *, _symbols=None):
    circuit = bound_for_export(circuit, bindings)
    if _symbols is None:
        circuit._check_control_depth()
    for path, op in circuit.walk_operations():
        if op.name == "index_error":
            from ...ir.compiler import _operation_location

            raise conversion_error(
                "RUNTIME_INDEX_CHECK_UNSUPPORTED",
                "Qiskit circuits cannot raise an out-of-range address error.",
                _operation_location(path),
            )
    qiskit = dependency("qiskit", "qiskit")
    from qiskit.circuit import Parameter

    native = qiskit.QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
    symbols = (
        {name: Parameter(name) for name in circuit.parameters} if _symbols is None else _symbols
    )

    angle_cache = {}

    def angle(value):
        from ...ir.parameters import _postorder

        for node in _postorder((value,), angle_cache):
            if node.op is None:
                converted = node.constant + sum(c * symbols[name] for name, c in node.terms)
            else:
                args = [angle_cache[id(v)] for v in node.args]
                if node.op == "add":
                    converted = args[0] + args[1]
                elif node.op == "mul":
                    converted = args[0] * args[1]
                elif node.op == "div":
                    converted = args[0] / args[1]
                elif node.op == "pow":
                    base, exponent = args
                    converted = (
                        (math.log(base) * exponent).exp()
                        if isinstance(base, Real) and base > 0 and node.args[1].parameters
                        else base**exponent
                    )
                elif node.op == "sqrt":
                    converted = args[0] ** 0.5
                else:
                    converted = getattr(args[0], node.op)()
            angle_cache[id(node)] = converted
        return angle_cache[id(value)]

    native.global_phase = angle(circuit.global_phase)
    for op in circuit.operations:
        if op.name in {"while_loop", "if_else"}:
            from qiskit.circuit.classical import expr

            bits = op.condition.bits if op.condition is not None else ()
            if not bits:
                condition = expr.lift(True)
            elif len(bits) == 1:
                condition = (native.clbits[bits[0]], op.condition.value)
            elif len(bits) == native.num_clbits and all(
                bit == index for index, bit in enumerate(bits)
            ):
                condition = (native.cregs[0], op.condition.value)
            else:
                tests = [
                    expr.equal(native.clbits[bit], bool((op.condition.value >> i) & 1))
                    for i, bit in enumerate(bits)
                ]
                condition = tests[0]
                for test in tests[1:]:
                    condition = expr.logic_and(condition, test)
            bodies = []
            from dataclasses import replace

            for block in op.blocks:
                bodies.append(
                    to_qiskit(replace(block, num_clbits=circuit.num_clbits), _symbols=symbols)
                )
            if op.name == "while_loop":
                native.while_loop(condition, bodies[0], native.qubits, native.clbits)
            else:
                native.if_else(condition, bodies[0], bodies[1], native.qubits, native.clbits)
        elif op.name in {"break_loop", "continue_loop"}:
            from qiskit.circuit import BreakLoopOp, ContinueLoopOp

            jump = BreakLoopOp if op.name == "break_loop" else ContinueLoopOp
            native.append(jump(native.num_qubits, native.num_clbits), native.qubits, native.clbits)
        elif op.name in CHANNEL_GATES:
            if any(p.parameters for p in op.params):
                raise conversion_error(
                    "UNBOUND_CHANNEL", "Bind channel probabilities before Qiskit export."
                )
            from qiskit.quantum_info import Kraus

            from ...sim.density import channel_kraus

            instruction = Kraus(
                [reverse_local_basis(k) for k in channel_kraus(op)]
            ).to_instruction()
            native.append(instruction, list(op.qubits))
        elif op.name == "unitary":
            native.unitary(reverse_local_basis(op.matrix), list(op.qubits))
        elif op.name == "measure":
            native.measure(op.qubits[0], op.clbits[0])
        elif op.name == "classical_set":
            native.store(native.clbits[op.clbits[0]], bool(op.params[0].constant))
        elif op.name == "barrier":
            native.barrier(*op.qubits)
        else:
            getattr(native, op.name)(*(angle(p) for p in op.params), *op.qubits)
    return native


def _condition(value, native, location, *, max_depth=64, max_operations=100_000):
    from qiskit.circuit import CircuitError, Clbit

    if isinstance(value, tuple) and len(value) == 2:
        target, expected = value
        try:
            from numbers import Integral

            if not isinstance(expected, Integral):
                raise ValueError("Expected a bit or integer value.")
            bits = (target,) if isinstance(target, Clbit) else tuple(target)
            return ClassicalCondition(tuple(native.find_bit(b).index for b in bits), int(expected))
        except (CircuitError, TypeError, ValueError, ValidationError) as exc:
            raise conversion_error("CLASSICAL_CONDITION", str(exc), location) from exc
    from qiskit.circuit.classical import expr

    assignments, pending, visited = {}, [(value, 0)], 0
    while pending:
        node, depth = pending.pop()
        visited += 1
        if visited > max_operations or depth > max_depth:
            raise conversion_error(
                "CLASSICAL_EXPRESSION_DEPTH",
                "Classical condition exceeds its depth or operation budget.",
                location,
            )
        if isinstance(node, expr.Binary) and node.op.name == "LOGIC_AND":
            pending.extend(((node.right, depth + 1), (node.left, depth + 1)))
            continue
        expected = 1
        if isinstance(node, expr.Binary) and node.op.name == "EQUAL":
            if depth >= max_depth:
                raise conversion_error(
                    "CLASSICAL_EXPRESSION_DEPTH", "Classical condition exceeds max_depth.", location
                )
            left, right = node.left, node.right
            if isinstance(left, expr.Value):
                left, right = right, left
            if not isinstance(right, expr.Value) or right.value not in {0, 1}:
                raise conversion_error(
                    "CLASSICAL_CONDITION", "Only bit equality conjunctions are supported.", location
                )
            node, expected = left, int(right.value)
        if not isinstance(node, expr.Var) or not isinstance(node.var, Clbit):
            raise conversion_error(
                "CLASSICAL_CONDITION", "Unsupported classical expression.", location
            )
        index = native.find_bit(node.var).index
        if index in assignments and assignments[index] != expected:
            raise conversion_error(
                "CLASSICAL_CONDITION", "Contradictory bit constraints.", location
            )
        assignments[index] = expected

    bits = tuple(sorted(assignments))
    return ClassicalCondition(bits, sum(assignments[bit] << i for i, bit in enumerate(bits)))


def classical_storage_notes(native, num_clbits):
    from ...errors import Diagnostic

    original = getattr(native, "num_clbits", num_clbits)
    if num_clbits <= original:
        return ()
    return (
        Diagnostic(
            "CLASSICAL_STORAGE_LOWERED",
            f"Added {num_clbits - original} classical storage/snapshot bits; "
            f"original storage remains in bits [0,{original}). "
            "Select classical_bits to read the original output register.",
            "classical_storage",
            severity="info",
        ),
    )


def static_loop_notes(native):
    """Describe successful static control lowering without retaining SDK objects."""
    from qiskit.circuit import ForLoopOp, SwitchCaseOp

    from ...errors import Diagnostic

    notes = []
    stack = [(native, "")]
    while stack:
        body, prefix = stack.pop()
        for index, item in enumerate(body.data):
            op = item.operation
            path = prefix + f"operations[{index}]"
            if isinstance(op, ForLoopOp):
                try:
                    count = len(op.params[0])
                except OverflowError as exc:
                    raise conversion_error(
                        "EXPANSION_LIMIT", "Loop index set exceeds the budget.", path
                    ) from exc
                notes.append(
                    Diagnostic(
                        "STATIC_LOOP_UNROLLED",
                        f"Finite loop: {count} iterations lowered to IR operations.",
                        path,
                        severity="info",
                    )
                )
                if not count:
                    continue
            if isinstance(op, SwitchCaseOp):
                notes.append(
                    Diagnostic(
                        "SWITCH_CASE_LOWERED",
                        "Switch selection is preserved by atomic nested equality guards.",
                        path,
                        severity="info",
                    )
                )
            for i, block in enumerate(getattr(op, "blocks", ())):
                stack.append((block, path + f".blocks[{i}]."))
    return tuple(notes)
