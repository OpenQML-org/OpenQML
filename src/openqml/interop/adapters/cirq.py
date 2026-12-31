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

_MEAS_KEY_RE = re.compile(r"c(?:0|[1-9][0-9]*)")
_ZERO_EXPR = Expression()
_CACHED_CIRQ = None
_CACHED_DISPATCH = None


def _get_cirq_dispatch(cirq):
    """Build and cache per-module Cirq type/gate dispatch tables lazily."""
    global _CACHED_CIRQ, _CACHED_DISPATCH
    if cirq is _CACHED_CIRQ and _CACHED_DISPATCH is not None:
        return _CACHED_DISPATCH

    fixed_items = (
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
        (cirq.ControlledGate(cirq.Y), "cy"),
    )
    fixed_by_id = {id(gate): name for gate, name in fixed_items}
    fixed_map = {}
    for gate, name in fixed_items:
        try:
            fixed_map[gate] = name
        except TypeError:
            pass

    rx_type = getattr(cirq, "Rx", None)
    ry_type = getattr(cirq, "Ry", None)
    rz_type = getattr(cirq, "Rz", None)
    rx_ry_rz_map = {}
    if rx_type is not None:
        rx_ry_rz_map[rx_type] = "rx"
    if ry_type is not None:
        rx_ry_rz_map[ry_type] = "ry"
    if rz_type is not None:
        rx_ry_rz_map[rz_type] = "rz"

    rotations = (
        (cirq.XPowGate, "rx"),
        (cirq.YPowGate, "ry"),
        (cirq.ZPowGate, "rz"),
        (cirq.XXPowGate, "rxx"),
        (cirq.YYPowGate, "ryy"),
        (cirq.ZZPowGate, "rzz"),
    )
    rot_by_type = dict(rotations)

    channel_kinds = {
        cirq.AmplitudeDampingChannel: ("amplitude_damping", "gamma"),
        cirq.PhaseDampingChannel: ("phase_damping", "gamma"),
        cirq.DepolarizingChannel: ("depolarizing", "p"),
        cirq.BitFlipChannel: ("bit_flip", "p"),
        cirq.PhaseFlipChannel: ("phase_flip", "p"),
    }

    fixed_out = {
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
    rot_xyz_out = {
        "rx": cirq.rx,
        "ry": cirq.ry,
        "rz": cirq.rz,
    }
    rot_two_out = {
        "rxx": cirq.XXPowGate,
        "ryy": cirq.YYPowGate,
        "rzz": cirq.ZZPowGate,
    }

    gate_cls = getattr(cirq, "Gate", None)
    gate_op_type = getattr(cirq, "GateOperation", None)
    base_gate_on = getattr(gate_cls, "on", None) if gate_cls is not None else None
    can_fast_gate_op = gate_op_type is not None and base_gate_on is not None
    fixed_fast_on = {
        name: (can_fast_gate_op and type(gate).on is base_gate_on)
        for name, gate in fixed_out.items()
    }
    meas_fast_on = can_fast_gate_op and getattr(cirq.MeasurementGate, "on", None) is base_gate_on

    cx_cy_pow_types = (cirq.CXPowGate,)
    if hasattr(cirq, "CYPowGate"):
        cx_cy_pow_types += (cirq.CYPowGate,)

    dispatch = SimpleNamespace(
        gate_op_type=gate_op_type,
        base_gate_on=base_gate_on,
        can_fast_gate_op=can_fast_gate_op,
        fixed_fast_on=fixed_fast_on,
        meas_fast_on=meas_fast_on,
        circuit_op_type=cirq.CircuitOperation,
        cc_op_type=cirq.ClassicallyControlledOperation,
        wait_gate_type=cirq.WaitGate,
        global_phase_type=cirq.GlobalPhaseGate,
        reset_type=cirq.ResetChannel,
        measurement_type=cirq.MeasurementGate,
        controlled_gate_type=cirq.ControlledGate,
        cz_pow_type=cirq.CZPowGate,
        cx_pow_type=cirq.CXPowGate,
        cx_cy_pow_types=cx_cy_pow_types,
        fsim_type=cirq.FSimGate,
        fsim_iswap_types=(cirq.FSimGate, cirq.ISwapPowGate),
        phased_x_type=cirq.PhasedXPowGate,
        single_control_values=cirq.ProductOfSums(((1,),)),
        open_control_values=cirq.ProductOfSums(((0,),)),
        fixed_items=fixed_items,
        fixed_by_id=fixed_by_id,
        fixed_map=fixed_map,
        rx_ry_rz_map=rx_ry_rz_map,
        rotations=rotations,
        rotations_1q=rotations[:3],
        rot_by_type=rot_by_type,
        channel_kinds=channel_kinds,
        fixed_out=fixed_out,
        rot_xyz_out=rot_xyz_out,
        rot_two_out=rot_two_out,
    )
    _CACHED_CIRQ = cirq
    _CACHED_DISPATCH = dispatch
    return dispatch


def _expanded_operations(cirq, native, max_depth, max_operations):
    circuit_op_type = cirq.CircuitOperation
    gate_op_type = getattr(cirq, "GateOperation", None)
    stack = [(iter(native.all_operations()), max_depth)]
    charged = 0
    while stack:
        pending, depth = stack[-1]
        for operation in pending:
            charged += 1
            if charged > max_operations:
                raise conversion_error("EXPANSION_LIMIT", "Cirq import exceeds max_operations.")
            if (
                type(operation) is not gate_op_type
                and isinstance(operation, circuit_op_type)
                and operation.repeat_until is None
            ):
                if not depth:
                    raise conversion_error("EXPANSION_LIMIT", "Cirq import exceeds max_depth.")
                repeats = operation.repetitions
                size = sum(1 for _ in operation.circuit.all_operations())
                if not isinstance(repeats, Integral):
                    raise conversion_error(
                        "CONTROL_FLOW_UNSUPPORTED", "Resolve Cirq repetitions first."
                    )
                if abs(repeats) * size > max_operations - charged:
                    raise conversion_error(
                        "EXPANSION_LIMIT", "Cirq repetitions exceed max_operations."
                    )
                if size and repeats:
                    mapped = operation.mapped_circuit()
                    stack.append((iter(mapped.all_operations()), depth - 1))
                    break
            else:
                yield operation
        else:
            stack.pop()


def from_cirq(
    native,
    *,
    qubit_order=None,
    measurement_map=None,
    max_matrix_qubits=None,
    max_operations=100_000,
    max_depth=64,
    max_condition_bits=None,
    max_condition_work=None,
    _incoming_keys=None,
) -> Circuit:
    from ...ir.core import integer
    from ._common import check_matrix_width

    if max_matrix_qubits is not None:
        max_matrix_qubits = integer(max_matrix_qubits, "max_matrix_qubits", 1)
    max_operations = integer(max_operations, "max_operations")
    max_depth = integer(max_depth, "max_depth")
    if max_condition_bits is not None:
        max_condition_bits = integer(max_condition_bits, "max_condition_bits")
    if max_condition_work is not None:
        max_condition_work = integer(max_condition_work, "max_condition_work", 1)
    if measurement_map is not None and not isinstance(measurement_map, Mapping):
        raise conversion_error("MEASUREMENT_MAP", "measurement_map must map keys to ordered bits.")
    key_map = {}
    if measurement_map:
        for key, record in measurement_map.items():
            if (
                not isinstance(key, str)
                or isinstance(record, (str, bytes))
                or not isinstance(record, Sequence)
            ):
                raise conversion_error(
                    "MEASUREMENT_MAP", "Use string keys and ordered bit sequences."
                )
            try:
                record = tuple(integer(bit, "measurement bit") for bit in record)
            except (TypeError, ValueError, ValidationError) as exc:
                raise conversion_error(
                    "MEASUREMENT_MAP", "Invalid measurement bit sequence."
                ) from exc
            if not record or len(set(record)) != len(record):
                raise conversion_error(
                    "MEASUREMENT_MAP", "Measurement bits must be nonempty and unique."
                )
            key_map[key] = record

    cirq = dependency("cirq", "cirq")
    if not isinstance(native, cirq.AbstractCircuit):
        raise conversion_error("SOURCE_TYPE", "Expected a Cirq Circuit/FrozenCircuit.")

    all_qubits = native.all_qubits()
    order = tuple(
        cirq.QubitOrder.DEFAULT.order_for(all_qubits) if qubit_order is None else qubit_order
    )
    mapping = {q: i for i, q in enumerate(order)}
    if (
        not order
        or len(mapping) != len(order)
        or (qubit_order is not None and not all_qubits.issubset(mapping))
        or any(q.dimension != 2 for q in order)
    ):
        raise conversion_error("WIRE_ORDER", "Provide unique qubits of dimension 2 in qubit_order.")

    d = _get_cirq_dispatch(cirq)
    gate_op_type = d.gate_op_type
    circuit_op_type = d.circuit_op_type
    cc_op_type = d.cc_op_type
    wait_gate_type = d.wait_gate_type
    global_phase_type = d.global_phase_type
    reset_type = d.reset_type
    measurement_type = d.measurement_type
    controlled_gate_type = d.controlled_gate_type
    cz_pow_type = d.cz_pow_type
    cx_pow_type = d.cx_pow_type
    cx_cy_pow_types = d.cx_cy_pow_types
    fsim_type = d.fsim_type
    fsim_iswap_types = d.fsim_iswap_types
    phased_x_type = d.phased_x_type
    single_control_values = d.single_control_values
    open_control_values = d.open_control_values
    fixed_items = d.fixed_items
    fixed_by_id = d.fixed_by_id
    fixed_map = d.fixed_map
    rx_ry_rz_map = d.rx_ry_rz_map
    rotations = d.rotations
    rotations_1q = d.rotations_1q
    rot_by_type = d.rot_by_type
    channel_kinds = d.channel_kinds

    operations, diagnostics = [], []
    ops_append = operations.append
    keys = dict(_incoming_keys or ())
    written_bits = {bit for targets in keys.values() for bit in targets}
    loop_keys = set()
    phase = _ZERO_EXPR
    phase_const = 0.0
    num_clbits = max(written_bits, default=-1) + 1
    work = 0
    has_if_else = False

    sympy_mod = None
    sympy_pi = None
    const_expr_cache = {}
    expr_cache = {}
    pi_val = math.pi
    isfinite = math.isfinite
    zero_expr = _ZERO_EXPR

    def _get_sympy():
        nonlocal sympy_mod, sympy_pi
        if sympy_mod is None:
            sympy_mod = dependency("sympy", "cirq")
            sympy_pi = sympy_mod.pi
        return sympy_mod

    def _to_expr(value, index):
        vtype = type(value)
        if vtype is float:
            if value == 0.0:
                value = 0.0
            cached = const_expr_cache.get(value)
            if cached is not None:
                return cached
            if isfinite(value):
                res = Expression(constant=value)
                const_expr_cache[value] = res
                return res
            return sympy_expression(value, f"operations[{index}]")
        if vtype is int:
            fval = float(value)
            cached = const_expr_cache.get(fval)
            if cached is None:
                cached = Expression(constant=fval)
                const_expr_cache[fval] = cached
            return cached
        try:
            cached = expr_cache.get(value)
        except TypeError:
            cached = None
        if cached is not None:
            return cached
        res = sympy_expression(value, f"operations[{index}]")
        try:
            expr_cache[value] = res
        except TypeError:
            pass
        return res

    def _exp_to_angle(exponent, gate, index):
        etype = type(exponent)
        if etype is float or etype is int:
            return _to_expr(float(exponent) * pi_val, index)
        if cirq.is_parameterized(gate):
            _get_sympy()
            return _to_expr(exponent * sympy_pi, index)
        return _to_expr(exponent * pi_val, index)

    def record(operation, location):
        nonlocal num_clbits
        gate = operation.gate
        if getattr(gate, "confusion_map", None):
            raise conversion_error(
                "MEASUREMENT_TRANSFORM",
                "Measurement confusion maps require a classical readout-noise model.",
                location,
            )
        if type(gate) is measurement_type and type(operation) is gate_op_type:
            key = gate.key
        else:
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
        elif width == 1 and key and key[0] == "c" and _MEAS_KEY_RE.fullmatch(key) is not None:
            targets = (int(key[1:]),)
        else:
            raise conversion_error(
                "MEASUREMENT_KEY",
                "Use keys c0, c1, ... or an explicit measurement_map.",
                location,
            )
        if len(targets) != width:
            raise conversion_error(
                "MEASUREMENT_MAP", "Keys need disjoint bits matching measurement arity.", location
            )
        if width == 1:
            t0 = targets[0]
            if t0 in written_bits:
                raise conversion_error(
                    "MEASUREMENT_MAP",
                    "Keys need disjoint bits matching measurement arity.",
                    location,
                )
            keys[key] = targets
            written_bits.add(t0)
            if t0 >= num_clbits:
                num_clbits = t0 + 1
        else:
            if written_bits.intersection(targets):
                raise conversion_error(
                    "MEASUREMENT_MAP",
                    "Keys need disjoint bits matching measurement arity.",
                    location,
                )
            keys[key] = targets
            written_bits.update(targets)
            max_t = max(targets)
            if max_t >= num_clbits:
                num_clbits = max_t + 1
        return key, targets

    for index, operation in enumerate(
        _expanded_operations(cirq, native, max_depth, max_operations)
    ):
        work += 1
        if work > max_operations:
            raise conversion_error(
                "EXPANSION_LIMIT", "Cirq import exceeds max_operations.", f"operations[{index}]"
            )
        op_type = type(operation)
        is_plain_gate_op = op_type is gate_op_type
        if not is_plain_gate_op and getattr(operation, "tags", ()):
            diagnostics.extend(
                conversion_error(
                    "OPERATION_TAGS",
                    "Cirq operation tags cannot be preserved by IR.",
                    f"operations[{index}]",
                ).diagnostics
            )
            continue
        op_qubits = operation.qubits
        nq = len(op_qubits)
        if nq == 1:
            qubits = (mapping[op_qubits[0]],)
        elif nq == 2:
            qubits = (mapping[op_qubits[0]], mapping[op_qubits[1]])
        elif nq == 3:
            qubits = (mapping[op_qubits[0]], mapping[op_qubits[1]], mapping[op_qubits[2]])
        else:
            qubits = tuple(mapping[q] for q in op_qubits)

        gate = operation.gate
        if is_plain_gate_op:
            # Fast path for standard GateOperation (no tags, no control flow)
            name = fixed_by_id.get(id(gate))
            if name is not None:
                ops_append(Operation(name, qubits))
                continue
            gate_type = type(gate)
            rot_name = rx_ry_rz_map.get(gate_type)
            if rot_name is not None:
                try:
                    angle = _to_expr(gate._rads, index)
                except ConversionError as exc:
                    if any(diag.code.endswith("_LIMIT") for diag in exc.diagnostics):
                        raise
                    diagnostics.extend(exc.diagnostics)
                    continue
                ops_append(Operation(rot_name, qubits, (angle,)))
                shift = float(gate.global_shift) + 0.5
                if shift:
                    if not angle.parameters:
                        phase_const += angle.constant * shift
                    else:
                        phase += angle * shift
                continue
            if gate_type is measurement_type:
                try:
                    _, targets = record(operation, f"operations[{index}]")
                    if not gate.invert_mask and nq == 1:
                        ops_append(Operation("measure", qubits, clbits=targets))
                        continue
                    inverted = gate.full_invert_mask()
                    work += len(targets) - 1 + 2 * sum(inverted)
                    if work > max_operations:
                        raise conversion_error(
                            "EXPANSION_LIMIT",
                            "Measurement expansion exceeds budget.",
                            f"operations[{index}]",
                        )
                    for q, bit, flip in zip(qubits, targets, inverted, strict=True):
                        if flip:
                            ops_append(Operation("x", (q,)))
                        ops_append(Operation("measure", (q,), clbits=(bit,)))
                        if flip:
                            ops_append(Operation("x", (q,)))
                except ConversionError as exc:
                    if any(diag.code.endswith("_LIMIT") for diag in exc.diagnostics):
                        raise
                    diagnostics.extend(exc.diagnostics)
                continue

        try:
            if not is_plain_gate_op and (
                isinstance(operation, circuit_op_type) and operation.repeat_until is not None
            ):
                from ._cirq_control import lower_controls

                location = f"operations[{index}]"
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
                    if isinstance(item, circuit_op_type):
                        raise conversion_error(
                            "CONTROL_FLOW_UNSUPPORTED",
                            "Nested Cirq repeats require a portable export.",
                            location,
                        )
                    if isinstance(item.gate, measurement_type):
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
                    max_condition_work=max_condition_work,
                    _incoming_keys=incoming_keys,
                )
                work += sum(1 for _ in body.walk_operations())
                exit_block, cost = lower_controls(
                    SimpleNamespace(classical_controls=(condition,)),
                    lambda _depth: Circuit(len(order)).break_loop(),
                    measured,
                    max_bits=max_condition_bits,
                    max_work=max_condition_work,
                    max_operations=max_operations - work,
                    max_depth=max_depth - 1,
                    location=location,
                )
                work += cost
                body = body.compose(exit_block)
                ops_append(Operation("while_loop", (), blocks=(body,)))
                loop_keys.update(measured)
            elif not is_plain_gate_op and isinstance(operation, cc_op_type):
                from ._cirq_control import lower_controls

                location = f"operations[{index}]"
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
                    if isinstance(uncontrolled, circuit_op_type) and depth == max_depth:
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
                        max_condition_work=max_condition_work,
                        _incoming_keys=keys,
                    )

                lowered, used = lower_controls(
                    operation,
                    body,
                    keys,
                    max_bits=max_condition_bits,
                    max_work=max_condition_work,
                    max_operations=max_operations - work + 1,
                    max_depth=max_depth,
                    location=location,
                )
                operations.extend(lowered.operations)
                has_if_else = True
                phase += lowered.global_phase
                if lowered.num_clbits > num_clbits:
                    num_clbits = lowered.num_clbits
                work += max(1, used) - 1
            elif isinstance(gate, wait_gate_type):
                raise conversion_error(
                    "TIMING_UNSUPPORTED",
                    "IR cannot retain this wait duration.",
                    f"operations[{index}]",
                )
            elif isinstance(gate, global_phase_type):
                coefficient = gate.coefficient
                if cirq.is_parameterized(gate):
                    sympy = _get_sympy()
                    location = f"operations[{index}]"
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
                    phase_const += float(np.angle(complex(constant)))
                else:
                    phase_const += float(np.angle(complex(coefficient)))
            elif isinstance(gate, reset_type):
                ops_append(Operation("reset", qubits))
            elif nq == 1 and type(gate) in channel_kinds:
                kind, attribute = channel_kinds[type(gate)]
                ops_append(Operation(kind, qubits, (getattr(gate, attribute),)))
            elif isinstance(gate, measurement_type):
                location = f"operations[{index}]"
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
                        ops_append(Operation("x", (q,)))
                    ops_append(Operation("measure", (q,), clbits=(bit,)))
                    if flip:
                        ops_append(Operation("x", (q,)))
            else:
                name = fixed_by_id.get(id(gate))
                if name is None:
                    try:
                        name = fixed_map.get(gate)
                    except TypeError:
                        name = next(
                            (
                                cand_name
                                for candidate, cand_name in fixed_items
                                if gate == candidate
                            ),
                            None,
                        )
                if name is not None:
                    ops_append(Operation(name, qubits))
                    continue

                gate_type = type(gate)
                rot_name = rot_by_type.get(gate_type)
                if rot_name is None:
                    rot_name = next(
                        (rname for kind, rname in rotations if isinstance(gate, kind)), None
                    )
                if rot_name is not None:
                    if gate_type in rx_ry_rz_map:
                        angle = _to_expr(gate._rads, index)
                    else:
                        angle = _exp_to_angle(gate.exponent, gate, index)
                    ops_append(Operation(rot_name, qubits, (angle,)))
                    shift = float(gate.global_shift) + 0.5
                    if shift:
                        if not angle.parameters:
                            phase_const += angle.constant * shift
                        else:
                            phase += angle * shift
                elif isinstance(gate, cz_pow_type):
                    angle = _exp_to_angle(gate.exponent, gate, index)
                    ops_append(Operation("cp", qubits, (angle,)))
                    shift = float(gate.global_shift)
                    if shift:
                        if not angle.parameters:
                            phase_const += angle.constant * shift
                        else:
                            phase += angle * shift
                elif isinstance(gate, cx_cy_pow_types):
                    angle = _exp_to_angle(gate.exponent, gate, index)
                    axis = "crx" if isinstance(gate, cx_pow_type) else "cry"
                    ops_append(Operation(axis, qubits, (angle,)))
                    correction = angle * 0.5
                    if correction != zero_expr:
                        ops_append(Operation("p", (qubits[0],), (correction,)))
                        work += 1
                    shift = float(gate.global_shift)
                    if shift:
                        if not angle.parameters:
                            phase_const += angle.constant * shift
                        else:
                            phase += angle * shift
                elif isinstance(gate, fsim_iswap_types):
                    if isinstance(gate, fsim_type):
                        exchange = _to_expr(gate.theta, index)
                        conditional = -_to_expr(gate.phi, index)
                    else:
                        angle = _exp_to_angle(gate.exponent, gate, index)
                        exchange = angle * -0.5
                        conditional = zero_expr
                        shift = float(gate.global_shift)
                        if shift:
                            if not angle.parameters:
                                phase_const += angle.constant * shift
                            else:
                                phase += angle * shift
                    ops_append(Operation("rxx", qubits, (exchange,)))
                    ops_append(Operation("ryy", qubits, (exchange,)))
                    work += 1
                    if conditional != zero_expr:
                        ops_append(Operation("cp", qubits, (conditional,)))
                        work += 1
                elif isinstance(gate, phased_x_type):
                    axis = _exp_to_angle(gate.phase_exponent, gate, index)
                    angle = _exp_to_angle(gate.exponent, gate, index)
                    ops_append(Operation("rz", qubits, (-axis,)))
                    ops_append(Operation("rx", qubits, (angle,)))
                    ops_append(Operation("rz", qubits, (axis,)))
                    shift = float(gate.global_shift) + 0.5
                    if shift:
                        if not angle.parameters:
                            phase_const += angle.constant * shift
                        else:
                            phase += angle * shift
                    work += 2
                elif (
                    isinstance(gate, controlled_gate_type)
                    and gate.num_controls() == 1
                    and gate.control_values in (single_control_values, open_control_values)
                ):
                    sub = gate.sub_gate
                    sub_type = type(sub)
                    axis = rx_ry_rz_map.get(sub_type) or rot_by_type.get(sub_type)
                    if axis not in {"rx", "ry", "rz"}:
                        axis = next(
                            (ax for kind, ax in rotations_1q if isinstance(sub, kind)), None
                        )
                    if axis is None:
                        location = f"operations[{index}]"
                        check_matrix_width(nq, max_matrix_qubits, location)
                        if not cirq.is_parameterized(operation) and cirq.has_unitary(operation):
                            ops_append(Operation("unitary", qubits, matrix=cirq.unitary(operation)))
                            continue
                        raise conversion_error(
                            "UNSUPPORTED_OPERATION",
                            "Unsupported controlled Cirq sub-gate.",
                            location,
                        )
                    angle = _exp_to_angle(sub.exponent, sub, index)
                    is_open = gate.control_values == open_control_values
                    if is_open:
                        ops_append(Operation("x", (qubits[0],)))
                        work += 1
                    ops_append(Operation("c" + axis, qubits, (angle,)))
                    # A sub-gate phase becomes a phase on the control, not a global phase.
                    correction = angle * (float(sub.global_shift) + 0.5)
                    if correction != zero_expr:
                        ops_append(Operation("p", (qubits[0],), (correction,)))
                        work += 1
                    if is_open:
                        ops_append(Operation("x", (qubits[0],)))
                        work += 1
                elif not cirq.is_parameterized(operation):
                    location = f"operations[{index}]"
                    check_matrix_width(nq, max_matrix_qubits, location)
                    if cirq.has_unitary(operation):
                        ops_append(Operation("unitary", qubits, matrix=cirq.unitary(operation)))
                    elif cirq.has_kraus(operation):
                        if cirq.measurement_key_names(operation):
                            raise conversion_error(
                                "CHANNEL_RECORD_UNSUPPORTED",
                                "Recorded Kraus indices need an instrument representation.",
                                location,
                            )
                        ops_append(Operation("kraus", qubits, kraus=cirq.kraus(operation)))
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
                        f"operations[{index}]",
                    )
        except ConversionError as exc:
            if any(diag.code.endswith("_LIMIT") for diag in exc.diagnostics):
                raise
            diagnostics.extend(exc.diagnostics)
        if work > max_operations:
            raise conversion_error(
                "EXPANSION_LIMIT", "Cirq import exceeds max_operations.", f"operations[{index}]"
            )
    if diagnostics:
        raise ConversionError(diagnostics)
    if key_map and (set(key_map) - set(keys)):
        raise conversion_error("MEASUREMENT_MAP", "measurement_map contains unused keys.")
    if phase_const:
        phase = phase + phase_const
    if has_if_else:
        from ...ir._control import coalesce_complementary_if_else

        final_ops = coalesce_complementary_if_else(operations, len(order), num_clbits)
    else:
        final_ops = tuple(operations)

    return Circuit(
        len(order),
        final_ops,
        num_clbits,
        phase,
    )


def to_cirq(circuit: Circuit, bindings=None, *, max_operations=100_000, max_depth=64):
    return _to_cirq(circuit, bindings, max_operations=max_operations, max_depth=max_depth)


def _to_cirq(circuit, bindings=None, *, max_operations=100_000, max_depth=64, density=False):
    from ...ir.compiler import _check_circuit_limits, decompose

    _check_circuit_limits(circuit, max_operations=max_operations, max_depth=max_depth)
    circuit = bound_for_export(circuit, bindings)
    cirq = dependency("cirq", "cirq")
    from ..conversion import diagnose

    diagnostics = diagnose(circuit, "cirq", max_operations=max_operations, max_depth=max_depth)
    if diagnostics:
        raise ConversionError(diagnostics)
    circuit = decompose(circuit, max_operations=max_operations, max_depth=max_depth)

    if density:
        circuit = circuit.with_global_phase(0)

    if circuit.has_runtime_control:
        from ._cirq_loops import repeat_forms

        loops = repeat_forms(circuit)
        used = {q for _, op in circuit.walk_operations() for q in op.qubits}
    else:
        loops = {}
        used = set()
        used_update = used.update
        for op in circuit.operations:
            used_update(op.qubits)

    d = _get_cirq_dispatch(cirq)
    fixed = d.fixed_out
    fixed_fast_on = d.fixed_fast_on
    rot_xyz = d.rot_xyz_out
    rot_two = d.rot_two_out
    measurement_type = d.measurement_type
    meas_fast_on = d.meas_fast_on
    gate_op_type = d.gate_op_type
    base_gate_on = d.base_gate_on
    can_fast_gate_op = d.can_fast_gate_op
    obj_new = object.__new__

    qubits = cirq.LineQubit.range(circuit.num_qubits)
    top_ops = []
    # Declare otherwise idle wires before measurement, so roundtrips stay terminal.
    if len(used) < circuit.num_qubits:
        cirq_i = cirq.I
        fast_i = fixed_fast_on["id"]
        for q in range(circuit.num_qubits):
            if q not in used:
                if fast_i:
                    idle_op = obj_new(gate_op_type)
                    idle_op._gate = cirq_i
                    idle_op._qubits = (qubits[q],)
                    top_ops.append(idle_op)
                else:
                    top_ops.append(cirq_i.on(qubits[q]))

    written = set()
    sympy_mod = None
    sympy_pi = None
    sympy_cache = {}
    param_gate_cache = {}
    channel_kraus_fn = None
    pi_val = math.pi

    def _get_sympy():
        nonlocal sympy_mod, sympy_pi
        if sympy_mod is None:
            sympy_mod = dependency("sympy", "cirq")
            sympy_pi = sympy_mod.pi
        return sympy_mod

    def _expr_to_sympy(expr):
        res = sympy_cache.get(expr)
        if res is None:
            res = to_sympy(expr, real_symbols=False)
            sympy_cache[expr] = res
        return res

    def _build_circuit(ops):
        return cirq.Circuit.from_moments(*map(cirq.Moment.from_ops, ops))

    def condition_expression(condition, bits):
        sympy = _get_sympy()
        return sympy.And(
            *(
                sympy.Eq(sympy.Symbol(f"c{bit}"), (condition.value >> i) & 1)
                for i, bit in enumerate(condition.bits)
                if bit in bits
            )
        )

    def emit(block, dest_ops, controls=(), *, top=False):
        nonlocal channel_kraus_fn
        dest_append = dest_ops.append
        has_controls = bool(controls)
        extra_phase = 0.0
        for index, op in enumerate(block.operations):
            if top and index in loops:
                body, guard, inverted = loops[index]
                sub_ops = []
                emit(body, sub_ops)
                sub = _build_circuit(sub_ops)
                condition = condition_expression(guard, written)
                if inverted:
                    condition = _get_sympy().Not(condition)
                circ_op = cirq.CircuitOperation(
                    sub.freeze(),
                    use_repetition_ids=False,
                    repeat_until=cirq.SympyCondition(condition),
                )
                dest_append(circ_op.with_classical_controls(*controls) if has_controls else circ_op)
                continue
            name = op.name
            if name == "if_else":
                sympy = _get_sympy()
                # Unwritten IR storage is zero; Cirq raises on missing keys.
                # Fold these constants rather than creating phantom measurements.
                expected = [
                    (bit, (op.condition.value >> i) & 1) for i, bit in enumerate(op.condition.bits)
                ]
                if any(bit not in written and value for bit, value in expected):
                    emit(op.blocks[1], dest_ops, controls)
                else:
                    terms = [
                        sympy.Eq(sympy.Symbol(f"c{bit}"), value)
                        for bit, value in expected
                        if bit in written
                    ]
                    if not terms:
                        emit(op.blocks[0], dest_ops, controls)
                    else:
                        predicate = sympy.And(*terms)
                        emit(op.blocks[0], dest_ops, controls + (predicate,))
                        emit(op.blocks[1], dest_ops, controls + (sympy.Not(predicate),))
                continue

            op_qubits = op.qubits
            nq = len(op_qubits)
            fixed_gate = fixed.get(name)
            if fixed_gate is not None:
                if fixed_fast_on[name]:
                    cirq_op = obj_new(gate_op_type)
                    cirq_op._gate = fixed_gate
                    if nq == 1:
                        cirq_op._qubits = (qubits[op_qubits[0]],)
                    elif nq == 2:
                        cirq_op._qubits = (qubits[op_qubits[0]], qubits[op_qubits[1]])
                    elif nq == 3:
                        cirq_op._qubits = (
                            qubits[op_qubits[0]],
                            qubits[op_qubits[1]],
                            qubits[op_qubits[2]],
                        )
                    else:
                        cirq_op._qubits = tuple(qubits[q] for q in op_qubits)
                else:
                    if nq == 1:
                        cirq_op = fixed_gate.on(qubits[op_qubits[0]])
                    elif nq == 2:
                        cirq_op = fixed_gate.on(qubits[op_qubits[0]], qubits[op_qubits[1]])
                    elif nq == 3:
                        cirq_op = fixed_gate.on(
                            qubits[op_qubits[0]], qubits[op_qubits[1]], qubits[op_qubits[2]]
                        )
                    else:
                        cirq_op = fixed_gate.on(*(qubits[q] for q in op_qubits))
            elif name == "measure":
                clbit = op.clbits[0]
                written.add(clbit)
                meas_gate = measurement_type(1, key=f"c{clbit}")
                if meas_fast_on:
                    cirq_op = obj_new(gate_op_type)
                    cirq_op._gate = meas_gate
                    cirq_op._qubits = (qubits[op_qubits[0]],)
                else:
                    cirq_op = meas_gate.on(qubits[op_qubits[0]])
            elif name == "reset":
                cirq_op = cirq.reset(qubits[op_qubits[0]])
            elif name in CHANNEL_GATES:
                if channel_kraus_fn is None:
                    from ...sim.density import channel_kraus as channel_kraus_fn
                cirq_gate = cirq.KrausChannel(channel_kraus_fn(op), validate=True)
                cirq_op = (
                    cirq_gate.on(qubits[op_qubits[0]])
                    if nq == 1
                    else cirq_gate.on(*(qubits[q] for q in op_qubits))
                )
            elif name == "unitary":
                cirq_gate = cirq.MatrixGate(np.asarray(op.matrix))
                cirq_op = cirq_gate.on(*(qubits[q] for q in op_qubits))
            else:
                expr = op.params[0]
                has_params = bool(expr.parameters)
                # A round-trip angle correction changes the moment count. A
                # noisy density simulator applies noise after each moment, so
                # it must use the same native gate for every parameter shift.
                if (
                    not density
                    and not has_params
                    and name in ("p", "rxx", "ryy", "rzz")
                    and (expr.constant / pi_val) * pi_val != expr.constant
                ):
                    ang = expr.constant
                    if name == "p":
                        extra_phase += 0.5 * ang
                        cirq_op = cirq.rz(ang).on(qubits[op_qubits[0]])
                        dest_append(
                            cirq_op.with_classical_controls(*controls) if has_controls else cirq_op
                        )
                        continue
                    qa, qb = qubits[op_qubits[0]], qubits[op_qubits[1]]
                    if name == "rzz":
                        seq = (cirq.CNOT(qa, qb), cirq.rz(ang).on(qb), cirq.CNOT(qa, qb))
                    elif name == "rxx":
                        seq = (
                            cirq.H(qa),
                            cirq.H(qb),
                            cirq.CNOT(qa, qb),
                            cirq.rz(ang).on(qb),
                            cirq.CNOT(qa, qb),
                            cirq.H(qa),
                            cirq.H(qb),
                        )
                    else:
                        s_inv = cirq.S**-1
                        seq = (
                            s_inv(qa),
                            s_inv(qb),
                            cirq.H(qa),
                            cirq.H(qb),
                            cirq.CNOT(qa, qb),
                            cirq.rz(ang).on(qb),
                            cirq.CNOT(qa, qb),
                            cirq.H(qa),
                            cirq.H(qb),
                            cirq.S(qa),
                            cirq.S(qb),
                        )
                    for sub_op in seq:
                        dest_append(
                            sub_op.with_classical_controls(*controls) if has_controls else sub_op
                        )
                    continue
                cache_key = (name, expr)
                cached = param_gate_cache.get(cache_key)
                if cached is None:
                    angle = _expr_to_sympy(expr) if has_params else expr.constant
                    rot_fn = rot_xyz.get(name)
                    if rot_fn is not None:
                        cirq_gate = rot_fn(angle)
                    elif name == "p":
                        if has_params:
                            _get_sympy()
                            cirq_gate = cirq.ZPowGate(exponent=angle / sympy_pi)
                        else:
                            cirq_gate = cirq.ZPowGate(exponent=angle / pi_val)
                    else:
                        kind = rot_two[name]
                        if has_params:
                            _get_sympy()
                            cirq_gate = kind(exponent=angle / sympy_pi, global_shift=-0.5)
                        else:
                            cirq_gate = kind(exponent=angle / pi_val, global_shift=-0.5)
                    fast_on = can_fast_gate_op and type(cirq_gate).on is base_gate_on
                    param_gate_cache[cache_key] = (cirq_gate, fast_on)
                else:
                    cirq_gate, fast_on = cached
                if fast_on:
                    cirq_op = obj_new(gate_op_type)
                    cirq_op._gate = cirq_gate
                    if nq == 1:
                        cirq_op._qubits = (qubits[op_qubits[0]],)
                    elif nq == 2:
                        cirq_op._qubits = (qubits[op_qubits[0]], qubits[op_qubits[1]])
                    else:
                        cirq_op._qubits = tuple(qubits[q] for q in op_qubits)
                else:
                    if nq == 1:
                        cirq_op = cirq_gate.on(qubits[op_qubits[0]])
                    elif nq == 2:
                        cirq_op = cirq_gate.on(qubits[op_qubits[0]], qubits[op_qubits[1]])
                    else:
                        cirq_op = cirq_gate.on(*(qubits[q] for q in op_qubits))

            dest_append(cirq_op.with_classical_controls(*controls) if has_controls else cirq_op)

        phase = block.global_phase + extra_phase if extra_phase else block.global_phase
        if phase.parameters:
            if not qubits:
                raise conversion_error(
                    "CIRQ_SYMBOLIC_GLOBAL_PHASE",
                    "Cirq cannot represent a symbolic global phase on a 0-qubit circuit.",
                )
            _get_sympy()
            angle = _expr_to_sympy(phase)
            exponent = angle / sympy_pi
            # Cirq 1.7's GlobalPhaseGate crashes str(circuit) on symbolic coefficients;
            # ZPowGate(e, 0) followed by ZPowGate(-e, -1) equals exp(i * pi * e) * I.
            g1 = cirq.ZPowGate(exponent=exponent, global_shift=0.0).on(qubits[0])
            g2 = cirq.ZPowGate(exponent=-exponent, global_shift=-1.0).on(qubits[0])
            dest_append(g1.with_classical_controls(*controls) if has_controls else g1)
            dest_append(g2.with_classical_controls(*controls) if has_controls else g2)
        elif phase.constant:
            coefficient = np.exp(1j * phase.constant)
            g = cirq.global_phase_operation(coefficient)
            dest_append(g.with_classical_controls(*controls) if has_controls else g)

    emit(circuit, top_ops, top=True)
    return _build_circuit(top_ops)
