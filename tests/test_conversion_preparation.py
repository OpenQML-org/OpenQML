"""Preflight must expose target costs and phase loss before native export."""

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
    decompose,
    density_matrix,
    diagnose,
    plan_conversion,
    statevector,
)
from openqml.adapters.openqasm import from_openqasm, to_openqasm
from openqml.cli import main
from tests._comparison import arrays_close


def reject_sdks(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"qiskit", "pennylane", "cirq"}:
            pytest.fail(f"Unexpected SDK import: {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)


def test_prepared_resources_and_nested_expansion_failure_are_sdk_free(monkeypatch):
    reject_sdks(monkeypatch)
    circuit = Circuit(2).if_else(
        ClassicalCondition((0,), 0), Circuit(2).crx(0.4, 0, 1), Circuit(2).crx(0.7, 1, 0)
    )
    plan = plan_conversion(circuit, target="openqasm3")
    data = plan.to_dict()
    if data["resources"]["gates"] != 2:
        pytest.fail("Unexpected result.")
    if data["prepared_resources"]["gates"] != 12:
        pytest.fail("Unexpected result.")
    if not (data["preparation_complete"] and data["required_extras"] == []):
        pytest.fail("Unexpected result.")
    if plan.circuit is not circuit:
        pytest.fail("Unexpected result.")
    limited = plan_conversion(circuit, target="openqasm3", max_operations=10)
    if not (not limited.compatible and limited.to_dict()["prepared_resources"] is None):
        pytest.fail("Unexpected result.")
    error = next(d for d in limited.diagnostics if d.code == "DECOMPOSITION_LIMIT")
    if error.location != "operations[0].blocks[1].operations[0]":
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError, match="DECOMPOSITION_LIMIT"):
        limited.export()
    with pytest.raises(ConversionError, match="DECOMPOSITION_LIMIT"):
        decompose(circuit, basis={"h", "rz", "cx"}, max_operations=10)


def test_single_qubit_matrix_synthesis_preserves_every_column_and_phase_without_sdks(monkeypatch):
    reject_sdks(monkeypatch)
    rng = np.random.default_rng(7)
    matrices = [
        np.eye(2, dtype=complex),
        np.diag([1j, -1j]),
        np.array([[0, -1j], [1j, 0]]),
        np.array([[0, 1j], [1j, 0]]),
    ]
    for theta in (0.0, 1e-16, 1e-12, np.pi - 1e-16, np.pi - 1e-12):
        cosine, sine = np.cos(theta / 2), np.sin(theta / 2)
        matrices.append(
            np.exp(0.31j)
            * np.array(
                [
                    [cosine, -np.exp(-0.47j) * sine],
                    [np.exp(0.62j) * sine, np.exp(0.15j) * cosine],
                ]
            )
        )
    for _ in range(12):
        matrix, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
        matrices.append(matrix)
    for matrix in matrices:
        circuit = Circuit(2).h(0).cx(0, 1).unitary(matrix, 1).with_global_phase(0.23)
        plan = plan_conversion(circuit, target="openqasm3")
        if not (plan.preparation_complete and not plan.required_extras):
            pytest.fail("Unexpected result.")
        if not (all(op.name != "unitary" for _, op in plan.prepared_circuit.walk_operations())):
            pytest.fail("Unexpected result.")
        restored = from_openqasm(plan.export().value)
        for basis in (Circuit(2), Circuit(2).x(0), Circuit(2).x(1), Circuit(2).x(0).x(1)):
            if not arrays_close(
                statevector(basis.compose(restored)),
                statevector(basis.compose(circuit)),
                atol=2e-12,
            ):
                pytest.fail("Numerical results differ.")
        lowered = decompose(Circuit(1).unitary(matrix, 0), basis={"p", "ry"})
        for basis in (Circuit(1), Circuit(1).x(0)):
            if not arrays_close(
                statevector(basis.compose(lowered)), matrix[:, len(basis.operations)], atol=2e-12
            ):
                pytest.fail("Numerical results differ.")


def test_qasm2_preflight_rejects_phase_revealed_by_matrix_synthesis(monkeypatch):
    reject_sdks(monkeypatch)
    circuit = Circuit(1).unitary(1j * np.eye(2), 0)
    plan = plan_conversion(circuit, target="openqasm2")
    if plan.compatible:
        pytest.fail("Unexpected result.")
    if not (any(d.code == "GLOBAL_PHASE_UNSUPPORTED" for d in plan.diagnostics)):
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError, match="GLOBAL_PHASE_UNSUPPORTED"):
        to_openqasm(circuit, version=2)
    # Anti-diagonal matrices have free Euler angles. Their phase can be
    # preserved directly without introducing an unrepresentable phase field.
    for matrix in (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])):
        circuit = Circuit(1).unitary(matrix, 0)
        if not (plan_conversion(circuit, target="openqasm2").compatible):
            pytest.fail("Unexpected result.")
        restored = from_openqasm(to_openqasm(circuit, version=2))
        for basis in (Circuit(1), Circuit(1).x(0)):
            if not arrays_close(
                statevector(basis.compose(restored)), matrix[:, len(basis.operations)], atol=1e-12
            ):
                pytest.fail("Numerical results differ.")


def test_multi_qubit_synthesis_is_declared_instead_of_claiming_final_resources(monkeypatch):
    reject_sdks(monkeypatch)
    plan = plan_conversion(Circuit(2).unitary(np.eye(4), 0, 1), target="openqasm3")
    if not (plan.compatible and not plan.preparation_complete):
        pytest.fail("Unexpected result.")
    if not (plan.required_integrations == ("qiskit",) and plan.required_extras == ("qiskit",)):
        pytest.fail("Unexpected result.")
    if plan.to_dict()["prepared_resources"] is not None:
        pytest.fail("Unexpected result.")
    if [d.code for d in plan.diagnostics] != ["MATRIX_SYNTHESIS_REQUIRED"]:
        pytest.fail("Unexpected result.")
    if plan.diagnostics[0].location != "operations[0]":
        pytest.fail("Unexpected result.")
    if plan_conversion(Circuit(1).h(0), target="cirq").required_integrations != ("cirq",):
        pytest.fail("Unexpected result.")


def test_sdk_synthesis_result_is_rechecked_for_expansion_and_phase():
    pytest.importorskip("qiskit")
    matrix = np.diag([1, 1, 1, np.exp(0.37j)])
    circuit = Circuit(2).h(0).h(1).unitary(matrix, 1, 0)
    plan = plan_conversion(circuit, target="openqasm3")
    restored = from_openqasm(plan.export().value)
    if not arrays_close(statevector(restored), statevector(circuit), atol=2e-12):
        pytest.fail("Numerical results differ.")
    limited = plan_conversion(circuit, target="openqasm3", max_operations=4)
    if not (limited.compatible and not limited.preparation_complete):
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError, match="LIMIT"):
        limited.export()
    phase_plan = plan_conversion(
        Circuit(2).unitary(np.exp(0.3j) * np.eye(4), 0, 1), target="openqasm2"
    )
    if phase_plan.compatible:
        pytest.fail("Unexpected result.")
    if not (any(d.code == "GLOBAL_PHASE_UNSUPPORTED" for d in phase_plan.diagnostics)):
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError, match="GLOBAL_PHASE_UNSUPPORTED"):
        phase_plan.export()
    phase_free = plan_conversion(Circuit(2).unitary(np.eye(4), 0, 1), target="openqasm2")
    if not (phase_free.compatible and phase_free.preparation_complete):
        pytest.fail("Unexpected result.")
    if not (phase_free.verify().matched):
        pytest.fail("Unexpected result.")


def test_qasm_statement_budget_predicts_compact_atomic_branches_before_emission(monkeypatch):
    reject_sdks(monkeypatch)
    leaf = Circuit(1).ry(Parameter("theta"), 0).with_global_phase(0.2)
    nested = Circuit(1).if_else(ClassicalCondition((0, 1, 2), 5), Circuit(1).x(0), leaf)
    circuit = Circuit(1).if_else(ClassicalCondition((0, 1), 1), nested, nested)
    text = to_openqasm(circuit)
    lines = len(text.splitlines())
    if text.count("gphase(0.2)") != 2:
        pytest.fail("Unexpected result.")
    if "c[{0, 1}] == 1" not in text:
        pytest.fail("Unexpected result.")
    if not (lines > sum(1 for _ in circuit.walk_operations())):
        pytest.fail("Unexpected result.")
    if not (plan_conversion(circuit, target="openqasm3", max_output_statements=lines).compatible):
        pytest.fail("Unexpected result.")
    limited = plan_conversion(circuit, target="openqasm3", max_output_statements=lines - 1)
    if limited.compatible:
        pytest.fail("Unexpected result.")
    if not (any(d.code == "QASM_EXPORT_LIMIT" for d in limited.diagnostics)):
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError, match="QASM_EXPORT_LIMIT"):
        to_openqasm(circuit, max_output_statements=lines - 1)
    if not arrays_close(
        density_matrix(from_openqasm(text), {"theta": 0.4}), density_matrix(circuit, {"theta": 0.4})
    ):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("width", [65, 130, 257])
def test_wide_classical_guards_preserve_order_and_atomic_control(width):
    bits = tuple(reversed(range(width)))
    condition = ClassicalCondition(bits, (1 << (width - 1)) | 1)
    circuit = Circuit(1).classical_set(bits[0], 1).classical_set(bits[-1], 1)
    circuit = circuit.if_else(condition, Circuit(1).x(0), Circuit(1).h(0))
    circuit = circuit.while_loop(condition, Circuit(1).x(0).classical_set(bits[0], 0))
    assert plan_conversion(circuit, target="openqasm3").compatible
    text = to_openqasm(circuit)
    assert "0x" in text
    restored = from_openqasm(text)
    assert restored.operations[-2].condition == condition
    assert restored.operations[-1].condition == condition
    np.testing.assert_allclose(density_matrix(restored), [[1, 0], [0, 0]], atol=1e-12)
    with pytest.raises(ConversionError, match="QASM_EXPORT_LIMIT"):
        to_openqasm(circuit, max_output_bytes=len(text.encode()) - 1)


def test_control_depth_is_diagnosed_at_the_original_operation():
    deep = Circuit(1).if_else(ClassicalCondition((0,), 0), Circuit(1).x(0))
    if diagnose(deep, "cirq", max_depth=0)[0].code != "CONTROL_DEPTH_LIMIT":
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError, match="CONTROL_DEPTH_LIMIT"):
        plan_conversion(deep, target="openqasm3", max_depth=0)
    with pytest.raises(ConversionError, match="CONTROL_DEPTH_LIMIT"):
        decompose(deep, max_depth=0)


def test_wide_guard_uses_qiskit_compatible_single_equality():
    qasm3 = pytest.importorskip("qiskit.qasm3")
    bits = tuple(reversed(range(130)))
    condition = ClassicalCondition(bits, (1 << 129) | 7)
    circuit = Circuit(1).if_else(condition, Circuit(1).x(0))
    restored = qasm3.loads(to_openqasm(circuit))
    register, value = restored.data[0].operation.condition
    assert value == condition.value
    assert tuple(restored.find_bit(bit).index for bit in register) == bits


def test_guard_larger_than_literal_budget_stays_atomic():
    width = 16_400
    condition = ClassicalCondition(tuple(range(width)), (1 << (width - 1)) | 1)
    circuit = Circuit(1).if_else(condition, Circuit(1).x(0))
    text = to_openqasm(circuit)
    assert "&&" in text
    assert from_openqasm(text).operations[0].condition == condition


@pytest.mark.parametrize(
    "option", ["max_operations", "max_depth", "max_output_statements", "max_output_bytes"]
)
@pytest.mark.parametrize("value", [True, -1, 1.5])
def test_invalid_conversion_budgets(option, value):
    with pytest.raises(ValidationError):
        plan_conversion(Circuit(1), target="ir", **{option: value})


def test_cli_preflight_reports_target_expansion_with_configured_limits(tmp_path, capsys):
    source = tmp_path / "circuit.json"
    source.write_text(Circuit(2).crx(0.2, 0, 1).to_json())
    args = ["convert", str(source), "--from", "json", "--to", "openqasm3", "--max-operations", "3"]
    if main(args + ["--check"]) != 2:
        pytest.fail("Unexpected result.")
    plan = json.loads(capsys.readouterr().out)
    if not (not plan["compatible"] and plan["limits"]["max_operations"] == 3):
        pytest.fail("Unexpected result.")
    if main(args) != 2:
        pytest.fail("Unexpected result.")
    if "DECOMPOSITION_LIMIT" not in capsys.readouterr().err:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("framework", ["cirq", "pennylane"])
def test_native_exports_respect_explicit_operation_limits(framework):
    pytest.importorskip(framework)
    from openqml.frontends import get_adapter

    circuit = Circuit(2).h(0).cx(0, 1)
    native = plan_conversion(circuit, target=framework, max_operations=2).export().value
    restored = get_adapter(framework).importer(native)
    if not arrays_close(statevector(restored), statevector(circuit), atol=2e-12):
        pytest.fail("Numerical results differ.")
    with pytest.raises(ConversionError, match="DECOMPOSITION_LIMIT"):
        get_adapter(framework).exporter(circuit, max_operations=1)
