"""Qiskit QuantumCircuit <-> IR, preserving wire indices, angles and global phase."""

import math
from dataclasses import replace
from numbers import Integral, Real

from ...errors import ConversionError, ValidationError, conversion_error
from ...ir.core import CHANNEL_GATES, GATES, Circuit, ClassicalCondition, Operation
from ...ir.parameters import Expression, _postorder, expression
from ...ir.parameters import Parameter as IRParameter
from ._common import bound_for_export, dependency, numeric, reverse_local_basis, sympy_expression

_HALF_PI_EXPR = Expression(constant=math.pi / 2)
_NAME_ALIASES = {"i": "id", "u1": "p", "u2": "u", "u3": "u", "cu1": "cp"}

# Lazily populated dispatch tables keyed by the active qiskit module identity.
_QISKIT_CACHE = None

_IMPORT_GATE_SPECS = (
    ("IGate", "id", "id", 1, 0, False),
    ("XGate", "x", "x", 1, 0, False),
    ("YGate", "y", "y", 1, 0, False),
    ("ZGate", "z", "z", 1, 0, False),
    ("HGate", "h", "h", 1, 0, False),
    ("SGate", "s", "s", 1, 0, False),
    ("SdgGate", "sdg", "sdg", 1, 0, False),
    ("TGate", "t", "t", 1, 0, False),
    ("TdgGate", "tdg", "tdg", 1, 0, False),
    ("SXGate", "sx", "sx", 1, 0, False),
    ("SXdgGate", "sxdg", "sxdg", 1, 0, False),
    ("RXGate", "rx", "rx", 1, 1, False),
    ("RYGate", "ry", "ry", 1, 1, False),
    ("RZGate", "rz", "rz", 1, 1, False),
    ("PhaseGate", "p", "p", 1, 1, False),
    ("U1Gate", "u1", "p", 1, 1, False),
    ("U2Gate", "u2", "u", 1, 2, True),
    ("UGate", "u", "u", 1, 3, False),
    ("U3Gate", "u3", "u", 1, 3, False),
    ("CXGate", "cx", "cx", 2, 0, False),
    ("CYGate", "cy", "cy", 2, 0, False),
    ("CZGate", "cz", "cz", 2, 0, False),
    ("SwapGate", "swap", "swap", 2, 0, False),
    ("CHGate", "ch", "ch", 2, 0, False),
    ("iSwapGate", "iswap", "iswap", 2, 0, False),
    ("RXXGate", "rxx", "rxx", 2, 1, False),
    ("RYYGate", "ryy", "ryy", 2, 1, False),
    ("RZZGate", "rzz", "rzz", 2, 1, False),
    ("CPhaseGate", "cp", "cp", 2, 1, False),
    ("CU1Gate", "cu1", "cp", 2, 1, False),
    ("CRXGate", "crx", "crx", 2, 1, False),
    ("CRYGate", "cry", "cry", 2, 1, False),
    ("CRZGate", "crz", "crz", 2, 1, False),
    ("CCXGate", "ccx", "ccx", 3, 0, False),
    ("CSwapGate", "cswap", "cswap", 3, 0, False),
)

_EXPORT_SINGLETON_SPECS = (
    ("id", "IGate"),
    ("x", "XGate"),
    ("y", "YGate"),
    ("z", "ZGate"),
    ("h", "HGate"),
    ("s", "SGate"),
    ("sdg", "SdgGate"),
    ("t", "TGate"),
    ("tdg", "TdgGate"),
    ("sx", "SXGate"),
    ("sxdg", "SXdgGate"),
    ("cx", "CXGate"),
    ("cy", "CYGate"),
    ("cz", "CZGate"),
    ("swap", "SwapGate"),
    ("ch", "CHGate"),
    ("iswap", "iSwapGate"),
    ("ccx", "CCXGate"),
    ("cswap", "CSwapGate"),
)

_EXPORT_PARAM_SPECS = (
    ("rx", "RXGate", 1),
    ("ry", "RYGate", 1),
    ("rz", "RZGate", 1),
    ("p", "PhaseGate", 1),
    ("rxx", "RXXGate", 1),
    ("ryy", "RYYGate", 1),
    ("rzz", "RZZGate", 1),
    ("cp", "CPhaseGate", 1),
    ("crx", "CRXGate", 1),
    ("cry", "CRYGate", 1),
    ("crz", "CRZGate", 1),
    ("u", "UGate", 3),
)


def _qiskit_tables():
    """Lazily build and cache Qiskit class and gate dispatch tables."""
    global _QISKIT_CACHE
    qiskit = dependency("qiskit", "qiskit")
    cached = _QISKIT_CACHE
    if cached is not None and cached["qiskit"] is qiskit:
        return cached
    library = dependency("qiskit.circuit.library", "qiskit")
    circuit_mod = dependency("qiskit.circuit", "qiskit")

    Barrier = circuit_mod.Barrier
    Measure = circuit_mod.Measure
    Reset = circuit_mod.Reset
    Parameter = circuit_mod.Parameter
    ParameterExpression = getattr(circuit_mod, "ParameterExpression", ())
    ParameterVectorElement = getattr(circuit_mod, "ParameterVectorElement", Parameter)
    CircuitInstruction = getattr(circuit_mod, "CircuitInstruction", None)
    from_standard = (
        getattr(CircuitInstruction, "from_standard", None) if CircuitInstruction else None
    )

    fast_import = {}
    fast_std_names = {}
    standard_classes = {Barrier, Measure, Reset}
    for cls_name, qiskit_name, ir_name, arity, nparams, is_u2 in _IMPORT_GATE_SPECS:
        cls = getattr(library, cls_name, None)
        if cls is not None:
            spec = (ir_name, arity, nparams, is_u2)
            fast_import[cls] = spec
            fast_std_names[qiskit_name] = spec
            if qiskit_name == "id":
                fast_std_names["i"] = spec
            standard_classes.add(cls)
            if nparams == 0:
                inst = cls()
                inst_type = type(inst)
                if inst_type is not cls:
                    fast_import[inst_type] = spec

    reset_inst = Reset()
    measure_inst = Measure()
    fast_import[Reset] = ("reset", 1, 0, False)
    if type(reset_inst) is not Reset:
        fast_import[type(reset_inst)] = ("reset", 1, 0, False)

    export_singletons = {"reset": reset_inst, "measure": measure_inst}
    export_std_zero = {}
    for ir_name, cls_name in _EXPORT_SINGLETON_SPECS:
        cls = getattr(library, cls_name, None)
        if cls is not None:
            inst = cls()
            export_singletons[ir_name] = inst
            std_gate = getattr(inst, "_standard_gate", None)
            if std_gate is not None:
                export_std_zero[ir_name] = std_gate

    export_param_gates = {}
    export_std_param = {}
    for ir_name, cls_name, nparams in _EXPORT_PARAM_SPECS:
        cls = getattr(library, cls_name, None)
        if cls is not None:
            export_param_gates[ir_name] = cls
            if from_standard is not None:
                std_gate = getattr(cls(*([0.0] * nparams)), "_standard_gate", None)
                if std_gate is not None:
                    export_std_param[ir_name] = std_gate

    h_cls = getattr(library, "HGate", None)
    has_condition_attr = hasattr(h_cls(), "condition") if h_cls is not None else True
    has_is_standard_gate = (
        hasattr(CircuitInstruction, "is_standard_gate") if CircuitInstruction is not None else False
    )

    tables = {
        "qiskit": qiskit,
        "library": library,
        "QuantumCircuit": qiskit.QuantumCircuit,
        "AnnotatedOperation": circuit_mod.AnnotatedOperation,
        "Barrier": Barrier,
        "Delay": circuit_mod.Delay,
        "ForLoopOp": circuit_mod.ForLoopOp,
        "IfElseOp": circuit_mod.IfElseOp,
        "Instruction": circuit_mod.Instruction,
        "Measure": Measure,
        "MeasureType": type(measure_inst),
        "Reset": Reset,
        "SwitchCaseOp": circuit_mod.SwitchCaseOp,
        "Parameter": Parameter,
        "ParameterExpression": ParameterExpression,
        "ParameterVectorElement": ParameterVectorElement,
        "CircuitInstruction": CircuitInstruction,
        "from_standard": from_standard,
        "UnitaryGate": getattr(library, "UnitaryGate", ()),
        "fast_import": fast_import,
        "fast_std_names": fast_std_names,
        "standard_classes": frozenset(standard_classes),
        "export_singletons": export_singletons,
        "export_param_gates": export_param_gates,
        "export_std_zero": export_std_zero,
        "export_std_param": export_std_param,
        "has_condition_attr": has_condition_attr,
        "has_is_standard_gate": has_is_standard_gate,
    }
    _QISKIT_CACHE = tables
    return tables


def _angle(value, location):
    val_type = type(value)
    if val_type is float:
        if math.isfinite(value):
            return Expression(constant=0.0 if value == 0.0 else value)
        return Expression(constant=numeric(value, location))
    if val_type is int:
        v = float(value)
        return Expression(constant=0.0 if v == 0.0 else v)
    parameters = getattr(value, "parameters", None)
    if not parameters:
        return Expression(constant=numeric(value, location))
    from qiskit.circuit import Parameter as QiskitParameter

    if isinstance(value, QiskitParameter):
        return expression(IRParameter(value.name))
    try:
        symbolic = value.sympify()
    except (AttributeError, TypeError, NotImplementedError):
        symbolic = NotImplemented
    if symbolic is not NotImplemented:
        return sympy_expression(symbolic, location)
    from ._common import parse_angle_expression as parse_angle

    renamed = {
        parameter: QiskitParameter(f"_oq_{index}")
        for index, parameter in enumerate(sorted(parameters, key=lambda item: item.name))
    }
    symbols = {encoded.name: IRParameter(original.name) for original, encoded in renamed.items()}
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
    swaps = []
    for logical in range(width):
        position = positions[logical]
        if position != logical:
            displaced = occupants[logical]
            swaps.append(Operation("swap", (logical, position)))
            occupants[position] = displaced
            positions[displaced] = position
    if swaps:
        result = Circuit(
            width, result.operations + tuple(swaps), result.num_clbits, result.global_phase
        )
    _check_circuit_limits(result, max_operations=max_operations, max_depth=max_depth)
    return result


def from_qiskit(
    native,
    *,
    expand=True,
    max_operations=100_000,
    max_depth=64,
    max_matrix_qubits=None,
    classical_inputs=None,
    layout="logical",
    _loop_budget=None,
    _context=None,
) -> Circuit:
    from ...ir.core import integer
    from ._common import check_matrix_width

    integer(max_operations, "max_operations")
    integer(max_depth, "max_depth")
    if max_matrix_qubits is not None:
        max_matrix_qubits = integer(max_matrix_qubits, "max_matrix_qubits", 1)
    tables = _qiskit_tables()

    nested = _loop_budget is not None
    if _loop_budget is None:
        _loop_budget = {"remaining": max_operations}
    if _context is None:
        _context = {"angles": {}, "bodies": {}, "floats": {}, "params": {}, "exprs": {}}
    else:
        _context.setdefault("floats", {})
        _context.setdefault("params", {})
        _context.setdefault("exprs", {})
    cache_key = (id(native), expand, max_depth, max_matrix_qubits)
    cached = _context["bodies"].get(cache_key)
    if cached is not None and cached[0] is native:
        _, result, cost, loop_cost = cached
        if cost > max_operations or loop_cost > _loop_budget["remaining"]:
            raise conversion_error("EXPANSION_LIMIT", "Cached body exceeds the expansion budget.")
        _loop_budget["remaining"] -= loop_cost
        return result
    loop_start = _loop_budget["remaining"]

    QiskitParameter = tables["Parameter"]
    QiskitParamVecElem = tables["ParameterVectorElement"]
    float_cache = _context["floats"]
    param_cache = _context["params"]
    expr_cache = _context["exprs"]
    id_angles = _context["angles"]

    def angle(value, location):
        val_type = type(value)
        if val_type is float:
            if math.isfinite(value):
                v = 0.0 if value == 0.0 else value
                res = float_cache.get(v)
                if res is None:
                    res = Expression(constant=v)
                    float_cache[v] = res
                return res
            return _angle(value, location)
        if val_type is int:
            v = float(value)
            v = 0.0 if v == 0.0 else v
            res = float_cache.get(v)
            if res is None:
                res = Expression(constant=v)
                float_cache[v] = res
            return res
        if val_type is QiskitParameter or val_type is QiskitParamVecElem:
            name = value.name
            res = param_cache.get(name)
            if res is None:
                res = expression(IRParameter(name))
                param_cache[name] = res
            return res
        key = id(value)
        cached_val = id_angles.get(key)
        if cached_val is not None and cached_val[0] is value:
            return cached_val[1]
        try:
            res = expr_cache.get(value)
        except TypeError:
            res = None
        if res is None:
            res = _angle(value, location)
            try:
                expr_cache[value] = res
            except TypeError:
                pass
        id_angles[key] = (value, res)
        return res

    if not isinstance(native, tables["QuantumCircuit"]):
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

    checked_jumps = False
    if getattr(native, "num_vars", 0):
        from ._qiskit_flow import lower_jumps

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
        checked_jumps = True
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
        raise conversion_error("CLASSICAL_STORAGE", "classical_inputs has no declared inputs.")

    # Empty SDK bodies can carry only a phase/control structure. Their internal
    # placeholder has no quantum operands and is mapped onto a parent wire.
    width = max(1, native.num_qubits)
    operations, diagnostics = [], []
    used = 0

    def append(operation, location):
        nonlocal used
        if operation.blocks:
            cost = 1 + sum(1 for block in operation.blocks for _ in block.walk_operations())
        else:
            cost = 1
        if used + cost > max_operations:
            raise conversion_error(
                "EXPANSION_LIMIT", "Expanded program exceeds max_operations.", location
            )
        operations.append(operation)
        used += cost

    # Precompute O(1) bit -> index lookup tables once per circuit.
    qubit_index = {bit: idx for idx, bit in enumerate(native.qubits)}
    clbit_index = {bit: idx for idx, bit in enumerate(native.clbits)} if native.num_clbits else {}
    q_get = qubit_index.__getitem__
    c_get = clbit_index.__getitem__

    fast_import = tables["fast_import"]
    fast_std_names = tables["fast_std_names"]
    standard_classes = tables["standard_classes"]
    Measure = tables["Measure"]
    MeasureType = tables["MeasureType"]
    Barrier = tables["Barrier"]
    AnnotatedOperation = tables["AnnotatedOperation"]
    SwitchCaseOp = tables["SwitchCaseOp"]
    IfElseOp = tables["IfElseOp"]
    ForLoopOp = tables["ForLoopOp"]
    Instruction = tables["Instruction"]
    Delay = tables["Delay"]
    UnitaryGate = tables["UnitaryGate"]
    has_condition_attr = tables["has_condition_attr"]
    use_rust_std = tables["has_is_standard_gate"] and not has_condition_attr

    phase = angle(native.global_phase, "global_phase")

    for index, item in enumerate(native.data):
        if use_rust_std and item.is_standard_gate():
            spec = fast_std_names.get(item.name)
            if spec is not None and not item.clbits:
                if used >= max_operations:
                    raise conversion_error(
                        "EXPANSION_LIMIT",
                        "Expanded program exceeds max_operations.",
                        f"operations[{index}]",
                    )
                ir_name, arity, nparams, is_u2 = spec
                iq = item.qubits
                if arity == 1:
                    qubits = (q_get(iq[0]),)
                elif arity == 2:
                    qubits = (q_get(iq[0]), q_get(iq[1]))
                elif arity == 3:
                    qubits = (q_get(iq[0]), q_get(iq[1]), q_get(iq[2]))
                else:
                    qubits = tuple(q_get(q) for q in iq)
                if nparams == 0:
                    operations.append(Operation(ir_name, qubits))
                    used += 1
                    continue
                location = f"operations[{index}]"
                try:
                    op_params = item.params
                    if nparams == 1:
                        params = (angle(op_params[0], location),)
                    elif is_u2:
                        params = (
                            _HALF_PI_EXPR,
                            angle(op_params[0], location),
                            angle(op_params[1], location),
                        )
                    else:
                        params = (
                            angle(op_params[0], location),
                            angle(op_params[1], location),
                            angle(op_params[2], location),
                        )
                    operations.append(Operation(ir_name, qubits, params))
                    used += 1
                except ConversionError as exc:
                    if any(d.code.endswith("_LIMIT") for d in exc.diagnostics):
                        raise
                    diagnostics.extend(exc.diagnostics)
                except ValidationError as exc:
                    diagnostics.extend(
                        conversion_error("INVALID_OPERATION", str(exc), location).diagnostics
                    )
                continue

        op = item.operation
        op_type = type(op)
        spec = fast_import.get(op_type)
        if spec is not None:
            ctrl_state = getattr(op, "ctrl_state", None)
            if (
                (not has_condition_attr or op.condition is None)
                and not item.clbits
                and (ctrl_state is None or ctrl_state == (1 << op.num_ctrl_qubits) - 1)
            ):
                if used >= max_operations:
                    raise conversion_error(
                        "EXPANSION_LIMIT",
                        "Expanded program exceeds max_operations.",
                        f"operations[{index}]",
                    )
                ir_name, arity, nparams, is_u2 = spec
                iq = item.qubits
                if arity == 1:
                    qubits = (q_get(iq[0]),)
                elif arity == 2:
                    qubits = (q_get(iq[0]), q_get(iq[1]))
                elif arity == 3:
                    qubits = (q_get(iq[0]), q_get(iq[1]), q_get(iq[2]))
                else:
                    qubits = tuple(q_get(q) for q in iq)
                if nparams == 0:
                    operations.append(Operation(ir_name, qubits))
                    used += 1
                    continue
                location = f"operations[{index}]"
                try:
                    op_params = op.params
                    if nparams == 1:
                        params = (angle(op_params[0], location),)
                    elif is_u2:
                        params = (
                            _HALF_PI_EXPR,
                            angle(op_params[0], location),
                            angle(op_params[1], location),
                        )
                    else:
                        params = (
                            angle(op_params[0], location),
                            angle(op_params[1], location),
                            angle(op_params[2], location),
                        )
                    operations.append(Operation(ir_name, qubits, params))
                    used += 1
                except ConversionError as exc:
                    if any(d.code.endswith("_LIMIT") for d in exc.diagnostics):
                        raise
                    diagnostics.extend(exc.diagnostics)
                except ValidationError as exc:
                    diagnostics.extend(
                        conversion_error("INVALID_OPERATION", str(exc), location).diagnostics
                    )
                continue
        elif op_type is Measure or op_type is MeasureType:
            if (
                (not has_condition_attr or op.condition is None)
                and len(item.qubits) == 1
                and len(item.clbits) == 1
            ):
                if used >= max_operations:
                    raise conversion_error(
                        "EXPANSION_LIMIT",
                        "Expanded program exceeds max_operations.",
                        f"operations[{index}]",
                    )
                operations.append(
                    Operation("measure", (q_get(item.qubits[0]),), (), (c_get(item.clbits[0]),))
                )
                used += 1
                continue
        elif op_type is Barrier:
            if (not has_condition_attr or op.condition is None) and not item.clbits:
                if used >= max_operations:
                    raise conversion_error(
                        "EXPANSION_LIMIT",
                        "Expanded program exceeds max_operations.",
                        f"operations[{index}]",
                    )
                location = f"operations[{index}]"
                try:
                    operations.append(Operation("barrier", tuple(q_get(q) for q in item.qubits)))
                    used += 1
                except ValidationError as exc:
                    diagnostics.extend(
                        conversion_error("INVALID_OPERATION", str(exc), location).diagnostics
                    )
                continue

        if not checked_jumps:
            checked_jumps = True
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

        location = f"operations[{index}]"
        name = _NAME_ALIASES.get(op.name, op.name)
        if isinstance(op, AnnotatedOperation):
            from ._qiskit_annotations import annotated_definition

            if not expand or max_depth == 0:
                raise conversion_error(
                    "EXPANSION_LIMIT", "Deferred gates require admitted expansion depth.", location
                )
            key = id(op), max_depth, max_matrix_qubits
            cache = _context.setdefault("annotations", {})
            cached_ann = cache.get(key)
            if cached_ann is not None and cached_ann[0] is op:
                definition = cached_ann[1]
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
                qubits=tuple(q_get(q) for q in item.qubits) or (0,),
                clbits=tuple(c_get(c) for c in item.clbits),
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
            item_qmap = tuple(q_get(q) for q in item.qubits)
            item_cmap = tuple(c_get(c) for c in item.clbits)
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
                        qubits=item_qmap if body.num_qubits else (0,),
                        clbits=item_cmap,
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
                    _clbit_index=clbit_index,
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
            if variable is not None and not isinstance(variable, QiskitParameter):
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
                qubits=tuple(q_get(q) for q in item.qubits) if body.num_qubits else (0,),
                clbits=tuple(c_get(c) for c in item.clbits),
            )
            phases = []
            has_var = variable is not None and variable.name in mapped.parameters
            for value in indexset:
                try:
                    instance = (
                        mapped.bind({variable.name: int(value)}, partial=True)
                        if has_var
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
                    tuple(q_get(q) for q in item.qubits),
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
                if isinstance(op, UnitaryGate):
                    check_matrix_width(len(item.qubits), max_matrix_qubits, location)
                    append(
                        Operation(
                            "unitary",
                            tuple(q_get(q) for q in item.qubits),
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
                    qmap = tuple(q_get(q) for q in item.qubits)
                    cmap = tuple(c_get(c) for c in item.clbits)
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
                            tuple(q_get(q) for q in item.qubits),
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
                params = (_HALF_PI_EXPR,) + params
            append(
                Operation(
                    name,
                    tuple(q_get(q) for q in item.qubits),
                    params,
                    tuple(c_get(c) for c in item.clbits),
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
    quantum_info = dependency("qiskit.quantum_info", "qiskit")
    SparsePauliOp = quantum_info.SparsePauliOp
    PauliList = getattr(quantum_info, "PauliList", None)
    from_symplectic = getattr(PauliList, "from_symplectic", None) if PauliList is not None else None

    from ...ir.observables import PauliString, _pauli_sites, _pauli_terms

    terms = _pauli_terms(observable)
    n_terms = len(terms)
    if isinstance(terms[0], PauliString):
        if from_symplectic is not None and n_terms > 8:
            import numpy as np

            n_q = len(terms[0].paulis)
            buf = np.frombuffer(
                "".join(term.paulis for term in terms).encode("ascii"), dtype=np.uint8
            ).reshape(n_terms, n_q)
            x = (buf == 88) | (buf == 89)
            z = (buf == 90) | (buf == 89)
            coeffs = np.array([term.coefficient for term in terms], dtype=np.complex128)
            return SparsePauliOp(from_symplectic(z, x), coeffs, copy=False)
        return SparsePauliOp.from_list([(term.paulis[::-1], term.coefficient) for term in terms])

    if from_symplectic is not None:
        import numpy as np

        z = np.zeros((n_terms, width), dtype=bool)
        x = np.zeros((n_terms, width), dtype=bool)
        coeffs = np.empty(n_terms, dtype=np.complex128)
        for row, term in enumerate(terms):
            coeffs[row] = term.coefficient
            for q, p in _pauli_sites(term):
                if p == "Z":
                    z[row, q] = True
                elif p == "X":
                    x[row, q] = True
                elif p == "Y":
                    x[row, q] = True
                    z[row, q] = True
        return SparsePauliOp(from_symplectic(z, x), coeffs, copy=False)

    entries = []
    for term in terms:
        sites = _pauli_sites(term)
        entries.append(("".join(p for _, p in sites), [q for q, _ in sites], term.coefficient))
    return SparsePauliOp.from_sparse_list(entries, num_qubits=width)


def _check_no_index_error(circuit: Circuit):
    """Fast scan rejecting index_error before loading Qiskit."""
    has_blocks = False
    for op in circuit.operations:
        if op.name == "index_error":
            break
        if op.blocks:
            has_blocks = True
    else:
        if not has_blocks:
            return
    for path, op in circuit.walk_operations():
        if op.name == "index_error":
            from ...ir.compiler import _operation_location

            raise conversion_error(
                "RUNTIME_INDEX_CHECK_UNSUPPORTED",
                "Qiskit circuits cannot raise an out-of-range address error.",
                _operation_location(path),
            )


def to_qiskit(circuit: Circuit, bindings=None, *, _symbols=None):
    from ...ir._traversal import run_frames

    return run_frames(_to_qiskit_body, circuit, bindings, _symbols)


def _to_qiskit_body(circuit, bindings, _symbols):
    if _symbols is None:
        circuit = bound_for_export(circuit, bindings)
        for _ in circuit._postorder_blocks():
            pass
        _check_no_index_error(circuit)
    elif bindings is not None:
        circuit = bound_for_export(circuit, bindings)

    tables = _qiskit_tables()
    Parameter = tables["Parameter"]
    native = tables["QuantumCircuit"](circuit.num_qubits, circuit.num_clbits)
    symbols = (
        {name: Parameter(name) for name in circuit.parameters} if _symbols is None else _symbols
    )

    angle_cache = {}

    def angle(value):
        if value.op is None:
            terms = value.terms
            if not terms:
                return value.constant
            key = id(value)
            cached = angle_cache.get(key)
            if cached is not None:
                return cached
            if len(terms) == 1:
                name, coeff = terms[0]
                if value.constant == 0.0:
                    converted = symbols[name] if coeff == 1.0 else coeff * symbols[name]
                else:
                    converted = value.constant + (
                        symbols[name] if coeff == 1.0 else coeff * symbols[name]
                    )
            else:
                converted = value.constant + sum(c * symbols[name] for name, c in terms)
            angle_cache[key] = converted
            return converted
        key = id(value)
        cached = angle_cache.get(key)
        if cached is not None:
            return cached
        for node in _postorder((value,), angle_cache):
            if node.op is None:
                converted = node.constant + sum(c * symbols[name] for name, c in node.terms)
            else:
                args = [angle_cache[id(v)] for v in node.args]
                op_name = node.op
                if op_name == "add":
                    converted = args[0] + args[1]
                elif op_name == "mul":
                    converted = args[0] * args[1]
                elif op_name == "div":
                    converted = args[0] / args[1]
                elif op_name == "pow":
                    base, exponent = args
                    converted = (
                        (math.log(base) * exponent).exp()
                        if isinstance(base, Real) and base > 0 and node.args[1].parameters
                        else base**exponent
                    )
                elif op_name == "sqrt":
                    converted = args[0] ** 0.5
                else:
                    converted = getattr(args[0], op_name)()
            angle_cache[id(node)] = converted
        return angle_cache[key]

    native.global_phase = angle(circuit.global_phase)

    CircuitInstruction = tables["CircuitInstruction"]
    from_standard = tables["from_standard"]
    data_obj = getattr(native, "_data", None)
    data_append = getattr(data_obj, "append", None) if data_obj is not None else None
    fast_append = (
        data_append
        if (data_append is not None and from_standard is not None)
        else getattr(native, "_append", None)
    )
    if CircuitInstruction is None:
        fast_append = None

    if fast_append is not None:
        qbits = tuple(native.qubits)
        cbits = tuple(native.clbits)
        singleton_gates = tables["export_singletons"]
        param_gates = tables["export_param_gates"]
        std_zero = tables["export_std_zero"] if from_standard is not None else None
        std_param = tables["export_std_param"] if from_standard is not None else None
        Barrier = tables["Barrier"]
    else:
        qbits = cbits = singleton_gates = param_gates = std_zero = std_param = Barrier = None

    for op in circuit.operations:
        op_name = op.name
        if fast_append is not None:
            if std_zero is not None:
                std_gate = std_zero.get(op_name)
                if std_gate is not None:
                    oq = op.qubits
                    nq = len(oq)
                    if nq == 1:
                        fast_append(from_standard(std_gate, (qbits[oq[0]],), ()))
                    elif nq == 2:
                        fast_append(from_standard(std_gate, (qbits[oq[0]], qbits[oq[1]]), ()))
                    else:
                        fast_append(
                            from_standard(std_gate, (qbits[oq[0]], qbits[oq[1]], qbits[oq[2]]), ())
                        )
                    continue
                std_gate = std_param.get(op_name)
                if std_gate is not None:
                    oq = op.qubits
                    op_params = op.params
                    if len(op_params) == 1:
                        p0 = angle(op_params[0])
                        if len(oq) == 1:
                            fast_append(from_standard(std_gate, (qbits[oq[0]],), (p0,)))
                        else:
                            fast_append(
                                from_standard(std_gate, (qbits[oq[0]], qbits[oq[1]]), (p0,))
                            )
                    else:
                        fast_append(
                            from_standard(
                                std_gate,
                                (qbits[oq[0]],),
                                (angle(op_params[0]), angle(op_params[1]), angle(op_params[2])),
                            )
                        )
                    continue
            gate = singleton_gates.get(op_name)
            if gate is not None:
                oq = op.qubits
                if op_name == "measure":
                    fast_append(CircuitInstruction(gate, (qbits[oq[0]],), (cbits[op.clbits[0]],)))
                else:
                    nq = len(oq)
                    if nq == 1:
                        fast_append(CircuitInstruction(gate, (qbits[oq[0]],), ()))
                    elif nq == 2:
                        fast_append(CircuitInstruction(gate, (qbits[oq[0]], qbits[oq[1]]), ()))
                    else:
                        fast_append(
                            CircuitInstruction(gate, (qbits[oq[0]], qbits[oq[1]], qbits[oq[2]]), ())
                        )
                continue
            gate_cls = param_gates.get(op_name)
            if gate_cls is not None:
                oq = op.qubits
                op_params = op.params
                if len(op_params) == 1:
                    inst = gate_cls(angle(op_params[0]))
                    if len(oq) == 1:
                        fast_append(CircuitInstruction(inst, (qbits[oq[0]],), ()))
                    else:
                        fast_append(CircuitInstruction(inst, (qbits[oq[0]], qbits[oq[1]]), ()))
                else:
                    inst = gate_cls(angle(op_params[0]), angle(op_params[1]), angle(op_params[2]))
                    fast_append(CircuitInstruction(inst, (qbits[oq[0]],), ()))
                continue
            if op_name == "barrier":
                oq = op.qubits
                fast_append(CircuitInstruction(Barrier(len(oq)), tuple(qbits[q] for q in oq), ()))
                continue

        if op_name in {"while_loop", "if_else"}:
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
            for block in op.blocks:
                bodies.append(
                    (yield (replace(block, num_clbits=circuit.num_clbits), None, symbols))
                )
            if op_name == "while_loop":
                native.while_loop(condition, bodies[0], native.qubits, native.clbits)
            else:
                native.if_else(condition, bodies[0], bodies[1], native.qubits, native.clbits)
        elif op_name in {"break_loop", "continue_loop"}:
            from qiskit.circuit import BreakLoopOp, ContinueLoopOp

            jump = BreakLoopOp if op_name == "break_loop" else ContinueLoopOp
            native.append(jump(native.num_qubits, native.num_clbits), native.qubits, native.clbits)
        elif op_name in CHANNEL_GATES:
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
        elif op_name == "unitary":
            native.unitary(reverse_local_basis(op.matrix), list(op.qubits))
        elif op_name == "measure":
            native.measure(op.qubits[0], op.clbits[0])
        elif op_name == "classical_set":
            native.store(native.clbits[op.clbits[0]], bool(op.params[0].constant))
        elif op_name == "barrier":
            native.barrier(*op.qubits)
        else:
            getattr(native, op_name)(*(angle(p) for p in op.params), *op.qubits)
    return native


def _condition(value, native, location, *, max_depth=64, max_operations=100_000, _clbit_index=None):
    from qiskit.circuit import CircuitError, Clbit

    clbit_index = _clbit_index
    if clbit_index is None and hasattr(native, "clbits"):
        clbit_index = {bit: idx for idx, bit in enumerate(native.clbits)}

    def bit_idx(bit):
        if clbit_index is not None:
            idx = clbit_index.get(bit)
            if idx is not None:
                return idx
        return native.find_bit(bit).index

    if isinstance(value, tuple) and len(value) == 2:
        target, expected = value
        try:
            if not isinstance(expected, Integral):
                raise ValueError("Expected a bit or integer value.")
            bits = (target,) if isinstance(target, Clbit) else tuple(target)
            return ClassicalCondition(tuple(bit_idx(b) for b in bits), int(expected))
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
        index = bit_idx(node.var)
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
