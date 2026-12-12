"""Correctness and performance tests for OpenQML core IR (openqml.ir.core)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, fields, replace
import pickle
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir import compiler as ir_compiler
from openqml.ir.core import (
    Circuit,
    CircuitBuilder,
    ClassicalCondition,
    Expression,
    Operation,
    Parameter,
    integer,
)


def _reference_depth_and_layers(circuit: Circuit):
    """Independent reference ASAP scheduler for structural verification."""
    wire_ready: dict[int, int] = {}
    clbit_ready: dict[int, int] = {}
    layers: list[list[Operation]] = []
    for op in circuit.operations:
        if op.name == "barrier":
            sync = max((wire_ready.get(q, 0) for q in op.qubits), default=0)
            for q in op.qubits:
                wire_ready[q] = sync
            continue
        touched_q = set(op.qubits)
        for blk in op.blocks:
            touched_q.update(blk.active_wires)
        touched_c = set(op.clbits)
        if op.condition is not None:
            touched_c.update(op.condition.bits)
        layer = max(
            [wire_ready.get(q, 0) for q in touched_q]
            + [clbit_ready.get(c, 0) for c in touched_c],
            default=0,
        )
        while len(layers) <= layer:
            layers.append([])
        layers[layer].append(op)
        next_ready = layer + 1
        for q in touched_q:
            wire_ready[q] = next_ready
        for c in touched_c:
            clbit_ready[c] = next_ready
    return len(layers), tuple(tuple(ly) for ly in layers)


def _build_layered_circuit(num_qubits: int, num_gates: int, num_params: int = 20) -> Circuit:
    params = [Parameter(f"theta_{i}") for i in range(num_params)]
    builder = CircuitBuilder(num_qubits)
    for i in range(num_gates):
        q0 = i % num_qubits
        q1 = (i + 1) % num_qubits
        kind = i % 5
        if kind == 0:
            builder.h(q0)
        elif kind == 1:
            builder.ry(params[(i // 5) % num_params], q0)
        elif kind == 2:
            builder.cx(q0, q1)
        elif kind == 3:
            builder.rz(params[((i // 5) + 7) % num_params], q0)
        else:
            builder.s(q0)
    return builder.build()


def test_strict_lazy_imports():
    code = (
        "import sys; "
        "import openqml, openqml.ir, openqml.ir.core; "
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax'); "
        "leaked = [m for m in forbidden if m in sys.modules]; "
        "assert not leaked, f'Eagerly imported: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_ir_immutability_and_serialization_contracts():
    assert "__slots__" in ClassicalCondition.__dict__
    assert "__slots__" in CircuitBuilder.__dict__

    theta = Parameter("theta")
    op = Operation("ry", (0,), (theta,))
    with pytest.raises(FrozenInstanceError):
        op.name = "rx"

    cond = ClassicalCondition((0, 2), 3)
    with pytest.raises(FrozenInstanceError):
        cond.value = 1
    assert cond.matches({0, 2})
    assert not cond.matches({0})

    c = Circuit(4).h(0).ry(theta, 1).cx(0, 1).ccx(0, 1, 2).measure(2, 0)
    assert fields(Circuit)[1].default == ()
    assert asdict(c)["operations"][0]["name"] == "h"
    assert replace(c, num_clbits=3).num_clbits == 3
    assert pickle.loads(pickle.dumps(c)) == c
    assert pickle.loads(pickle.dumps(op)) == op
    legacy_op = object.__new__(Operation)
    legacy_op.__setstate__([getattr(op, field.name) for field in fields(op)])
    assert legacy_op == op
    assert pickle.loads(pickle.dumps(cond)) == cond
    assert hash(c) == hash(Circuit.from_dict(c.to_dict()))


def test_operation_validation_edge_cases():
    assert integer(0, "q") == 0
    assert integer(np.int64(3), "q") == 3
    with pytest.raises(ValidationError):
        integer(True, "q")
    with pytest.raises(ValidationError):
        integer(-1, "q")
    with pytest.raises(ValidationError):
        Operation("unknown_gate", (0,))
    with pytest.raises(ValidationError):
        Operation("cx", (1, 1))
    with pytest.raises(ValidationError):
        Operation("ccx", (0, 2, 2))
    with pytest.raises(ValidationError):
        Operation("barrier", (0, 1, 2, 1))
    with pytest.raises(ValidationError):
        Operation("h", (True,))
    with pytest.raises(ValidationError):
        Operation("h", (0,), clbits=(0,))
    with pytest.raises(ValidationError):
        Operation("measure", (0,))
    with pytest.raises(ValidationError):
        Operation("depolarizing", (0,), (1.5,))
    with pytest.raises(ValidationError):
        Operation("h", (0,), matrix=[[1, 0], [0, 1]])
    with pytest.raises(ValidationError):
        Operation("h", (0,), condition=ClassicalCondition((0,), 1))


def test_depth_layers_wires_counts_and_interactions():
    empty = Circuit(5)
    assert empty.depth == 0
    assert empty.asap_layers == ()
    assert empty.active_wires == ()
    assert empty.gate_counts == {}
    assert empty.qubit_interactions == frozenset()

    # Parallel 1q gates have depth 1; barrier synchronizes wires without adding depth.
    c_barrier = Circuit(4).h(0).x(0).barrier(0, 1).z(1)
    ref_d, ref_l = _reference_depth_and_layers(c_barrier)
    assert c_barrier.depth == ref_d == 3
    assert c_barrier.asap_layers == ref_l
    assert c_barrier.active_wires == (0, 1)
    assert c_barrier.gate_counts == {"h": 1, "x": 1, "barrier": 1, "z": 1}

    # Verify defensive copy on gate_counts cache.
    counts = c_barrier.gate_counts
    counts["h"] = 999
    assert c_barrier.gate_counts["h"] == 1

    # Mixed 1q/2q/3q + classical control + measurement.
    branch = Circuit(4).x(2).cx(2, 3)
    c_ctrl = (
        Circuit(4)
        .h(0)
        .cx(0, 1)
        .ccx(0, 1, 2)
        .measure(1, 0)
        .if_else(ClassicalCondition((0,), 1), branch)
        .rz(0.3, 3)
    )
    ref_d, ref_l = _reference_depth_and_layers(c_ctrl)
    assert c_ctrl.depth == ref_d
    assert c_ctrl.asap_layers == ref_l
    assert len(c_ctrl.asap_layers) == c_ctrl.depth
    assert c_ctrl.active_wires == (0, 1, 2, 3)
    assert c_ctrl.qubit_interactions == frozenset({(0, 1), (0, 2), (1, 2)})
    assert c_ctrl.has_measurements is True
    assert c_ctrl.has_classical_outputs is True
    assert c_ctrl.has_effects is True
    assert c_ctrl.has_runtime_control is False


def test_inverse_exact_equivalence_fast_and_fallback():
    theta, phi = Parameter("theta"), Parameter("phi")
    unitary_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)

    # Fast-path circuit (GATES_V1 + unitary + barrier).
    c_fast = (
        Circuit(3)
        .h(0)
        .s(0)
        .sdg(1)
        .t(1)
        .tdg(2)
        .sx(0)
        .rx(theta, 0)
        .ry(phi, 1)
        .rz(theta + phi, 2)
        .p(0.25, 0)
        .cx(0, 1)
        .cy(1, 2)
        .cz(0, 2)
        .swap(0, 2)
        .ccx(0, 1, 2)
        .rxx(theta, 0, 1)
        .ryy(phi, 1, 2)
        .rzz(0.5, 0, 2)
        .unitary(unitary_mat, 1)
        .barrier(0, 1, 2)
        .with_global_phase(theta / 2)
    )
    assert c_fast.inverse() == ir_compiler.inverse(c_fast)

    # Fallback circuit with non-V1 gates (u, sxdg, cp, crx, ch, cswap, iswap).
    c_ext = (
        Circuit(3)
        .u(theta, phi, 0.2, 0)
        .sxdg(1)
        .cp(theta, 0, 1)
        .crx(phi, 1, 2)
        .ch(0, 2)
        .cswap(0, 1, 2)
        .iswap(1, 2)
        .with_global_phase(phi)
    )
    assert c_ext.inverse() == ir_compiler.inverse(c_ext)

    with pytest.raises(ValidationError):
        Circuit(2).h(0).measure(0).inverse()


def test_compose_identity_remap_and_control_blocks():
    theta = Parameter("theta")
    branch = Circuit(2).x(0).measure(1, 0)
    sub = (
        Circuit(2)
        .h(0)
        .ry(theta, 1)
        .cx(0, 1)
        .measure(0, 0)
        .if_else(ClassicalCondition((0,), 1), branch)
        .with_global_phase(0.25)
    )

    # Identity compose on same width shares exact ops.
    base = Circuit(2).z(0).with_global_phase(0.5)
    comp_id = base.compose(sub)
    assert len(comp_id.operations) == 1 + len(sub.operations)
    assert comp_id.operations[1:] == sub.operations
    assert comp_id.global_phase == Expression(constant=0.75)

    # Non-identity remap into wider register.
    wide = Circuit(4).x(3)
    comp_remap = wide.compose(sub, qubits=(3, 1), clbits=(2,))
    assert comp_remap.num_qubits == 4
    assert comp_remap.num_clbits == 3
    assert comp_remap.operations[1].qubits == (3,)
    assert comp_remap.operations[2].qubits == (1,)
    assert comp_remap.operations[3].qubits == (3, 1)
    assert comp_remap.operations[4].clbits == (2,)
    if_op = comp_remap.operations[5]
    assert if_op.condition == ClassicalCondition((2,), 1)
    assert if_op.blocks[0].num_qubits == 4
    assert if_op.blocks[0].operations[0].qubits == (3,)
    assert if_op.blocks[0].operations[1].qubits == (1,)
    assert if_op.blocks[0].operations[1].clbits == (2,)


def test_bind_substitute_and_unitary_part():
    a, b = Parameter("a"), Parameter("b")
    c = Circuit(2).h(0).rx(a, 0).ry(b, 1).cx(0, 1).depolarizing(a, 0).with_global_phase(b)

    swapped = c.substitute({"a": b, "b": a})
    assert swapped.operations[1].params[0] == Expression((("b", 1.0),))
    assert swapped.operations[2].params[0] == Expression((("a", 1.0),))
    assert swapped.operations[0] is c.operations[0]  # unchanged op shared

    bound = c.bind({"a": 0.2, "b": 0.5})
    assert bound.parameters == ()
    assert bound.operations[1].params[0].constant == pytest.approx(0.2)
    assert bound.operations[0] is c.operations[0]

    with pytest.raises(ValidationError):
        c.bind({"a": 1.5, "b": 0.5})

    u_circ = Circuit(2).h(0).cx(0, 1).measure_all()
    assert u_circ.unitary_part() == Circuit(2).h(0).cx(0, 1)


@pytest.mark.parametrize("num_qubits", [20, 100])
def test_large_circuit_correctness_and_perf(num_qubits):
    num_gates = 10_000
    t0 = time.perf_counter()
    circ = _build_layered_circuit(num_qubits, num_gates, num_params=20)
    t_build = time.perf_counter() - t0
    assert len(circ.operations) == num_gates

    # Verify depth and asap_layers match reference on 10k-gate circuit.
    t0 = time.perf_counter()
    depth = circ.depth
    t_depth = time.perf_counter() - t0
    layers = circ.asap_layers
    ref_depth, ref_layers = _reference_depth_and_layers(circ)
    assert depth == ref_depth
    assert layers == ref_layers
    assert len(circ.active_wires) == num_qubits
    assert len(circ.parameters) == 20

    # Fast identity compose, remapped compose, inverse, and bind.
    base = Circuit(num_qubits)
    comp_id = base.compose(circ)
    assert len(comp_id.operations) == num_gates

    rev = tuple(range(num_qubits - 1, -1, -1))
    t0 = time.perf_counter()
    comp_rev = base.compose(circ, qubits=rev)
    t_remap = time.perf_counter() - t0
    assert comp_rev.operations[0].qubits == (num_qubits - 1,)

    t0 = time.perf_counter()
    inv = circ.inverse()
    t_inv = time.perf_counter() - t0
    assert len(inv.operations) == num_gates

    bindings = {f"theta_{i}": 0.05 * (i + 1) for i in range(20)}
    t0 = time.perf_counter()
    bound = circ.bind(bindings)
    t_bind = time.perf_counter() - t0
    assert bound.parameters == ()

    # Generous sanity bounds catching accidental quadratic regressions.
    assert t_build < 2.0
    assert t_depth < 0.2
    assert t_remap < 0.5
    assert t_inv < 0.5
    assert t_bind < 0.5
