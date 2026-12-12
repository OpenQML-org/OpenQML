"""Correctness, large-scale round-trip, and scaling tests for cross-framework IR conversion."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ConversionError
from openqml.interop.adapters.openqasm import from_openqasm
from openqml.interop.conversion import (
    ConversionResult,
    convert,
    diagnose,
    interop_capabilities,
    plan_conversion,
)
from openqml.ir.core import Circuit, ClassicalCondition, Operation
from openqml.ir.parameters import Parameter


def _build_layered_circuit(
    n_qubits: int,
    n_layers: int,
    *,
    parametric: bool = False,
    measure_all: bool = False,
    include_non_qasm: bool = False,
) -> Circuit:
    ops: list[Operation] = []
    params = [Parameter(f"theta_{i}") for i in range(n_qubits)] if parametric else None
    for layer in range(n_layers):
        angle = 0.125 * (layer + 1)
        for q in range(n_qubits):
            ops.append(Operation("ry", (q,), (params[q] if parametric else angle,)))
            if include_non_qasm and layer == 0 and q % 20 == 0 and q + 1 < n_qubits:
                ops.append(Operation("iswap", (q, q + 1)))
        for q in range(0, n_qubits - 1, 2):
            ops.append(Operation("cx", (q, q + 1)))
        for q in range(1, n_qubits - 1, 2):
            ops.append(Operation("cx", (q, q + 1)))
    if measure_all:
        for q in range(n_qubits):
            ops.append(Operation("measure", (q,), clbits=(q,)))
    return Circuit(n_qubits, tuple(ops), num_clbits=n_qubits if measure_all else 0)


def test_strict_lazy_imports_subprocess():
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.interop\n"
        "import openqml.interop.conversion\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_diagnose_all_targets_and_nested_locations():
    p = Parameter("p")
    inner_meas = Circuit(
        2,
        (
            Operation("measure", (0,), clbits=(0,)),
            Operation("barrier", (0, 1)),
            Operation("depolarizing", (0,), (p,)),
            Operation("classical_set", (), (1.0,), clbits=(1,)),
        ),
        num_clbits=2,
    )
    else_blk = Circuit(2, (Operation("index_error", ()),), num_clbits=2)
    cond = ClassicalCondition((0,), 1)
    circ = Circuit(
        2,
        (
            Operation("if_else", (), condition=cond, blocks=(inner_meas, else_blk)),
            Operation("measure", (0,), clbits=(0,)),
        ),
        num_clbits=3,
    )

    assert diagnose(circ, "ir") == ()
    assert diagnose(circ, "json") == ()

    qiskit_diags = diagnose(circ, "qiskit")
    assert [(d.code, d.location) for d in qiskit_diags] == [
        ("UNBOUND_CHANNEL", "operations[0].blocks[0].operations[2]"),
        ("RUNTIME_INDEX_CHECK_UNSUPPORTED", "operations[0].blocks[1].operations[0]"),
    ]

    cirq_diags = diagnose(circ, "cirq")
    cirq_pairs = [(d.code, d.location) for d in cirq_diags]
    assert ("CONTROL_FLOW_UNSUPPORTED", "operations[0]") in cirq_pairs
    assert ("BARRIER_UNSUPPORTED", "operations[0].blocks[0].operations[1]") in cirq_pairs
    assert ("UNBOUND_CHANNEL", "operations[0].blocks[0].operations[2]") in cirq_pairs
    assert ("CLASSICAL_STORE_UNSUPPORTED", "operations[0].blocks[0].operations[3]") in cirq_pairs
    assert ("RUNTIME_INDEX_CHECK_UNSUPPORTED", "operations[0].blocks[1].operations[0]") in cirq_pairs
    assert ("REPEATED_MEASUREMENT_KEY", "operations[1]") in cirq_pairs
    assert ("CLASSICAL_REGISTER_UNSUPPORTED", "circuit") in cirq_pairs

    qasm3_diags = diagnose(circ, "openqasm3")
    qasm3_pairs = [(d.code, d.location) for d in qasm3_diags]
    assert ("RESERVED_IDENTIFIER", "parameters") in qasm3_pairs
    assert ("CHANNEL_UNSUPPORTED", "operations[0].blocks[0].operations[2]") in qasm3_pairs
    assert ("RUNTIME_INDEX_CHECK_UNSUPPORTED", "operations[0].blocks[1].operations[0]") in qasm3_pairs

    pl_diags = diagnose(circ, "pennylane")
    pl_codes = {d.code for d in pl_diags}
    assert {
        "UNBOUND_PARAMETER",
        "CLASSICAL_REGISTER_UNSUPPORTED",
        "CONTROL_FLOW_UNSUPPORTED",
        "MEASUREMENT_UNSUPPORTED",
        "BARRIER_UNSUPPORTED",
        "UNBOUND_CHANNEL",
        "CLASSICAL_STORE_UNSUPPORTED",
        "RUNTIME_INDEX_CHECK_UNSUPPORTED",
    }.issubset(pl_codes)


def test_diagnose_openqasm3_guard_width_limit():
    bits = tuple(range(65))
    cond = ClassicalCondition(bits, 0)
    body = Circuit(1, (Operation("x", (0,)),), num_clbits=65)
    empty = Circuit(1, (), num_clbits=65)
    circ = Circuit(1, (Operation("if_else", (), condition=cond, blocks=(body, empty)),), num_clbits=65)
    diags = diagnose(circ, "openqasm3")
    assert any(d.code == "QASM_EXPORT_LIMIT" and d.location == "operations[0]" for d in diags)


def test_openqasm3_reserved_parameter_renaming_and_sweep_roundtrip():
    a = Parameter("input")
    b = Parameter("rx")
    c = Parameter("good_param")
    circ = Circuit(
        2,
        (
            Operation("ry", (0,), (a,)),
            Operation("rz", (1,), (b,)),
            Operation("rx", (0,), (c,)),
            Operation("cx", (0, 1)),
        ),
    )
    plan = plan_conversion(circ, target="openqasm3")
    assert plan.compatible
    assert set(plan.parameter_map) == {"input", "rx"}
    assert "good_param" not in plan.parameter_map

    partial_plan = plan.bind({"input": 0.25}, partial=True)
    assert "input" not in partial_plan.parameter_map
    assert "rx" in partial_plan.parameter_map
    final_res = partial_plan.bind({"rx": 0.5, "good_param": 0.75}).export()
    assert isinstance(final_res, ConversionResult)
    restored = from_openqasm(final_res.value, expected_version=3)
    assert len(restored.operations) == 4
    assert math.isclose(restored.operations[0].params[0].constant, 0.25, rel_tol=1e-12)
    assert math.isclose(restored.operations[1].params[0].constant, 0.5, rel_tol=1e-12)
    assert math.isclose(restored.operations[2].params[0].constant, 0.75, rel_tol=1e-12)

    sweep = [
        {"input": 0.1 * k, "rx": 0.2 * k, "good_param": 0.3 * k}
        for k in range(1, 5)
    ]
    results = plan.export_many(sweep)
    assert len(results) == 4
    for k, res in enumerate(results, start=1):
        reimp = from_openqasm(res.value, expected_version=3)
        assert math.isclose(reimp.operations[0].params[0].constant, 0.1 * k, rel_tol=1e-12)
        assert math.isclose(reimp.operations[1].params[0].constant, 0.2 * k, rel_tol=1e-12)
        assert math.isclose(reimp.operations[2].params[0].constant, 0.3 * k, rel_tol=1e-12)


def test_plan_to_dict_and_non_basis_decomposition():
    circ = Circuit(
        2,
        (
            Operation("iswap", (0, 1)),
            Operation("cx", (0, 1)),
        ),
    )
    plan = plan_conversion(circ, target="openqasm3")
    assert plan.compatible
    assert any(d.code == "EXACT_GATE_DECOMPOSITION" for d in plan.diagnostics)
    data = plan.to_dict()
    assert data["schema"] == "openqml.conversion_plan"
    assert data["resources"]["gates"] == 2
    assert data["prepared_resources"]["gates"] > 2
    assert isinstance(data["diagnostics"], list) and len(data["diagnostics"]) >= 1

    simple = Circuit(2, (Operation("h", (0,)), Operation("cx", (0, 1))))
    simple_plan = plan_conversion(simple, target="openqasm3")
    sdict = simple_plan.to_dict()
    assert sdict["resources"] == sdict["prepared_resources"]
    assert sdict["resources"] is not sdict["prepared_resources"]


def test_openqasm2_single_qubit_unitary_phase_rejection():
    u_phase = np.array([[1j, 0.0], [0.0, 1j]], dtype=complex)
    circ = Circuit(1, (Operation("unitary", (0,), matrix=u_phase),))
    plan = plan_conversion(circ, target="openqasm2")
    assert not plan.compatible
    assert any(d.code == "GLOBAL_PHASE_UNSUPPORTED" for d in plan.diagnostics)
    with pytest.raises(ConversionError):
        plan.export()


def test_interop_capabilities_contract():
    all_caps = interop_capabilities()
    assert set(all_caps) == {"openqasm3", "openqasm2", "qiskit", "cirq", "pennylane", "json"}
    assert interop_capabilities("qasm3").target == "openqasm3"
    with pytest.raises(ConversionError):
        interop_capabilities("unknown_target")


def test_1000_qubit_20k_gate_openqasm3_roundtrip():
    circ = _build_layered_circuit(1000, 10)
    assert circ.num_qubits == 1000
    assert len(circ.operations) == 19_990

    res = convert(circ, target="openqasm3")
    assert isinstance(res.value, str)
    assert "qubit[1000] q;" in res.value
    restored = from_openqasm(res.value, expected_version=3)
    assert restored.num_qubits == 1000
    assert len(restored.operations) == len(circ.operations)
    assert restored.operations[0].name == "ry"
    assert restored.operations[-1].name == "cx"


def test_1000_qubit_1000_param_bind_and_sweep():
    circ = _build_layered_circuit(1000, 3, parametric=True)
    assert len(circ.parameters) == 1000
    plan = plan_conversion(circ, target="openqasm3")
    assert plan.compatible

    bindings = {f"theta_{i}": 0.001 * (i + 1) for i in range(1000)}
    bound_plan = plan.bind(bindings)
    assert bound_plan.compatible
    assert bound_plan.circuit.parameters == ()
    assert bound_plan.prepared_circuit is bound_plan.circuit

    exported = bound_plan.export()
    assert "qubit[1000] q;" in exported.value

    sweep_results = plan.export_many([bindings, {k: v * 2.0 for k, v in bindings.items()}])
    assert len(sweep_results) == 2
    assert sweep_results[0].value != sweep_results[1].value


def test_1000_qubit_json_roundtrip():
    circ = _build_layered_circuit(1000, 2)
    res = convert(circ, target="json", max_output_bytes=5_000_000)
    restored = Circuit.from_json(res.value, max_bytes=5_000_000)
    assert restored == circ


def test_5000_qubit_cirq_diagnose_linear_scaling():
    ops = tuple(Operation("measure", (q,), clbits=(q,)) for q in range(5000))
    circ = Circuit(5000, ops, num_clbits=5000)

    t0 = time.perf_counter()
    diags = diagnose(circ, "cirq")
    elapsed = time.perf_counter() - t0
    assert diags == ()
    assert elapsed < 0.5, f"Expected O(n) cirq diagnose for 5000q, took {elapsed:.3f}s"

    dup_ops = ops + (Operation("measure", (0,), clbits=(0,)),)
    dup_circ = Circuit(5000, dup_ops, num_clbits=5000)
    dup_diags = diagnose(dup_circ, "cirq")
    assert [(d.code, d.location) for d in dup_diags] == [
        ("REPEATED_MEASUREMENT_KEY", "operations[5000]")
    ]


def test_2000_qubit_openqasm2_conversion():
    circ = _build_layered_circuit(2000, 1)
    res = convert(circ, target="openqasm2")
    assert "OPENQASM 2.0;" in res.value
    assert "qreg q[2000];" in res.value


def test_linear_scaling_250q_vs_1000q():
    c250 = _build_layered_circuit(250, 10)
    c1000 = _build_layered_circuit(1000, 10)

    convert(c250, target="openqasm3")
    convert(c1000, target="openqasm3")

    t250 = []
    for _ in range(3):
        t0 = time.perf_counter()
        convert(c250, target="openqasm3")
        t250.append(time.perf_counter() - t0)

    t1000 = []
    for _ in range(3):
        t0 = time.perf_counter()
        convert(c1000, target="openqasm3")
        t1000.append(time.perf_counter() - t0)

    ratio = min(t1000) / max(min(t250), 1e-6)
    assert ratio < 9.0, f"Superlinear scaling detected: 4x size took {ratio:.2f}x time"
