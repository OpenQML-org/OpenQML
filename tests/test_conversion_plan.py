import builtins
import json

import numpy as np
import pytest

from openqml import (
    Circuit,
    ClassicalCondition,
    ConversionError,
    Parameter,
    ValidationError,
    convert,
    diagnose,
    plan_conversion,
    statevector,
)
from openqml.cli import main
from tests._comparison import arrays_close


def test_planning_never_imports_target_frameworks(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"qiskit", "pennylane", "cirq"}:
            pytest.fail(f"Planning imported {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    circuit = Circuit(2).h(0).cx(0, 1)
    for target in ("qiskit", "pennylane", "cirq", "openqasm2", "openqasm3", "json", "ir"):
        plan = plan_conversion(circuit, target=target)
        if not (plan.compatible):
            pytest.fail("Unexpected result.")
        payload = json.loads(plan.to_json())
        if payload["schema"] != "openqml.conversion_plan":
            pytest.fail("Unexpected result.")
        if payload["resources"]["num_qubits"] != 2:
            pytest.fail("Unexpected result.")


def test_plan_collects_incompatibilities_and_export_refuses_them():
    circuit = (
        Circuit(1)
        .ry(Parameter("theta"), 0)
        .amplitude_damping(0.2, 0)
        .measure(0, 0)
        .if_else(ClassicalCondition((0,), 1), Circuit(1).x(0))
    )
    plan = plan_conversion(circuit, target="openqasm2")
    if plan.compatible:
        pytest.fail("Unexpected result.")
    if not (
        {d.code for d in plan.diagnostics}
        >= {
            "UNBOUND_PARAMETER",
            "CHANNEL_UNSUPPORTED",
            "CONTROL_FLOW_UNSUPPORTED",
        }
    ):
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError) as caught:
        plan.export()
    if caught.value.diagnostics != plan.diagnostics:
        pytest.fail("Unexpected result.")


def test_plan_exports_prepared_identifiers_and_preserves_original_ownership():
    circuit = Circuit(1).ry(Parameter("input"), 0).with_global_phase(0.31)
    plan = plan_conversion(circuit, target="qasm3")
    if not (plan.compatible):
        pytest.fail("Unexpected result.")
    if plan.parameter_map != {"input": "parameter_0"}:
        pytest.fail("Unexpected result.")
    if plan.circuit is not circuit:
        pytest.fail("Unexpected result.")
    result = plan.export()
    if convert(circuit, target="qasm3") != result:
        pytest.fail("Unexpected result.")
    restored = convert(result.value, source="openqasm3", target="ir").value
    if not arrays_close(
        statevector(restored, {"parameter_0": 0.41}), statevector(circuit, {"input": 0.41})
    ):
        pytest.fail("Numerical results differ.")


def test_nested_decomposition_notes_have_exact_ir_locations():
    circuit = Circuit(2).if_else(ClassicalCondition((0,), 0), Circuit(2).crx(0.4, 0, 1))
    plan = plan_conversion(circuit, target="openqasm3")
    notes = [d for d in plan.diagnostics if d.code == "EXACT_GATE_DECOMPOSITION"]
    if len(notes) != 1:
        pytest.fail("Unexpected result.")
    if notes[0].location != "operations[0].blocks[0].operations[0]":
        pytest.fail("Unexpected result.")
    if not (plan.export().value.startswith("OPENQASM 3.0;")):
        pytest.fail("Unexpected result.")


def test_plan_binding_optimization_and_source_failures():
    circuit = Circuit(1).ry(Parameter("theta"), 0).x(0).x(0)
    plan = plan_conversion(circuit, target="openqasm2", bindings={"theta": 0.27}, optimize=True)
    if not (plan.compatible and len(plan.circuit.operations) == 1):
        pytest.fail("Unexpected result.")
    if plan.optimization is None:
        pytest.fail("Unexpected result.")
    if "0.27" not in plan.export().value:
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError):
        plan_conversion("invalid qasm", source="openqasm3", target="json")
    with pytest.raises(ValidationError):
        diagnose("not a circuit", "json")


def test_cli_preflight_json_exit_codes_and_no_output_file(tmp_path, capsys):
    source = tmp_path / "circuit.json"
    source.write_text(Circuit(1).ry(Parameter("theta"), 0).to_json())
    args = ["convert", str(source), "--from", "json", "--to", "openqasm2", "--check"]
    if main(args) != 2:
        pytest.fail("Unexpected result.")
    if json.loads(capsys.readouterr().out)["compatible"]:
        pytest.fail("Unexpected result.")
    args[args.index("openqasm2")] = "openqasm3"
    if main(args) != 0:
        pytest.fail("Unexpected result.")
    if not (json.loads(capsys.readouterr().out)["compatible"]):
        pytest.fail("Unexpected result.")
    output = tmp_path / "output.qasm"
    if main(args + ["-o", str(output)]) != 2:
        pytest.fail("Unexpected result.")
    if output.exists():
        pytest.fail("Unexpected result.")


def test_qiskit_routed_state_uses_logical_order_without_idle_ancillas():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.transpiler import CouplingMap

    import openqml as oq

    source = qiskit.QuantumCircuit(4)
    source.ry(0.37, 0)
    source.h(3)
    source.cx(0, 3)
    source.ry(0.61, 1)
    source.cx(1, 2)
    source.rx(0.23, 3)
    routed = qiskit.transpile(
        source,
        basis_gates=["cx", "u"],
        coupling_map=CouplingMap.from_line(5),
        initial_layout=[3, 0, 2, 1],
        optimization_level=1,
        seed_transpiler=19,
    )
    ir = oq.convert(routed, target="ir").value
    physical = oq.convert(routed, target="ir", source_options={"layout": "physical"}).value
    reference = oq.statevector(oq.convert(source, target="ir").value, backend="numpy")
    if ir.num_qubits != 4 or physical.num_qubits != 5:
        pytest.fail("Logical and physical widths must follow the layout.")
    if not np.allclose(oq.statevector(ir, backend="numpy"), reference, rtol=0, atol=2e-12):
        pytest.fail("Routing changed the logical output state.")
