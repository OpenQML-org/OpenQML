"""Program text is inspected without execution or a whole-program equivalence claim."""

import ast
import json

import pytest

import openqml as oq
from openqml.cli import main


def codes(report):
    return {d.code for d in report.diagnostics}


def test_source_context_risks_have_locations_and_never_execute(tmp_path):
    marker = tmp_path / "executed"
    source = f"""from pathlib import Path
from qiskit_aer.noise import NoiseModel as NM
from qiskit.circuit import Gate as G
Path({str(marker)!r}).write_text("unsafe")
model = NM()
class Custom(G):
    pass
for index in range(3):
    if index:
        compile("x=1", "test", "exec")
service.run(backend="device", noise_model=model)
"""
    report = oq.inspect_python(source, filename="program.py")
    if marker.exists():
        pytest.fail("Unexpected result.")
    if not (report.ast_parseable and report.static_scan_complete and not report.compatible):
        pytest.fail("Unexpected result.")
    if not (
        codes(report)
        >= {
            "PYTHON_PROGRAM_UNSUPPORTED",
            "PYTHON_EXTERNAL_DEPENDENCY",
            "PYTHON_NOISE_CONTEXT",
            "PYTHON_CUSTOM_INSTRUCTION",
            "PYTHON_DYNAMIC_CONTROL",
            "PYTHON_DYNAMIC_EXECUTION",
            "PYTHON_HARDWARE_CONTEXT",
            "PYTHON_OPAQUE_DEFINITION",
        }
    ):
        pytest.fail("Unexpected result.")
    if not (all(d.location.startswith("program.py:") for d in report.diagnostics[1:])):
        pytest.fail("Unexpected result.")
    data = json.loads(report.to_json())
    if not (data["code_executed"] is False and data["whole_program_conversion_supported"] is False):
        pytest.fail("Unexpected result.")
    if data["runtime_validity"] != "requires_execution":
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ConversionError):
        oq.convert(source, source="python", target="ir")
    if marker.exists():
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("source", ["", "x=1", "return 1", "values=[x for x in range(3)]"])
def test_ast_parseability_never_certifies_runtime_validity_or_conversion(source):
    report = oq.inspect_python(source)
    if not (report.ast_parseable and report.static_scan_complete and not report.compatible):
        pytest.fail("Unexpected result.")
    if "PYTHON_PROGRAM_UNSUPPORTED" not in codes(report):
        pytest.fail("Unexpected result.")
    if "for" in source:
        if "PYTHON_DYNAMIC_CONTROL" not in codes(report):
            pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "setting,source",
    [
        ({"max_source_bytes": 2}, "aaaa"),
        ({"max_source_bytes": 3}, "éé"),
        ({"max_tokens": 2}, "x=1"),
        ({"max_nesting": 2}, "x=(((1)))"),
        ({"max_statement_tokens": 3}, "x=1+2+3"),
    ],
)
def test_lexical_preflight_rejects_before_ast_allocation(monkeypatch, setting, source):
    monkeypatch.setattr(
        ast, "parse", lambda *a, **k: pytest.fail("Allocated AST after preflight rejection")
    )
    report = oq.inspect_python(source, **setting)
    if not (not report.static_scan_complete and report.ast_parseable is None):
        pytest.fail("Unexpected result.")
    if not (codes(report) & {"PYTHON_SOURCE_LIMIT", "PYTHON_PARSE_LIMIT"}):
        pytest.fail("Unexpected result.")


def test_node_and_diagnostic_limits_are_explicit():
    report = oq.inspect_python("a=1\nb=2", max_nodes=2)
    if not (report.ast_parseable and not report.static_scan_complete):
        pytest.fail("Unexpected result.")
    if "PYTHON_AST_LIMIT" not in codes(report):
        pytest.fail("Unexpected result.")
    report = oq.inspect_python("import opaque\n" * 6, max_diagnostics=3)
    if not (report.static_scan_complete and report.diagnostics_truncated):
        pytest.fail("Unexpected result.")
    if not (
        len(report.diagnostics) == 3 and report.diagnostics[-1].code == "PYTHON_DIAGNOSTIC_LIMIT"
    ):
        pytest.fail("Unexpected result.")
    if "PYTHON_SYNTAX" not in codes(oq.inspect_python("def broken(:")):
        pytest.fail("Unexpected result.")


def test_text_subclasses_cannot_run_overridden_text_methods():
    class Text(str):
        def encode(self, *args, **kwargs):
            pytest.fail("Ran an input object's overridden encoder")

    if not (oq.inspect_python(Text("x=1")).ast_parseable):
        pytest.fail("Unexpected result.")


def test_classical_target_keyword_is_not_misidentified_as_hardware():
    report = oq.inspect_python("loss(predictions, target=labels)")
    if "PYTHON_HARDWARE_CONTEXT" in codes(report):
        pytest.fail("Unexpected result.")


def test_python_circuit_frontend_compiles_bounded_builders_and_runtime_conditions():
    source = """from qiskit import QuantumCircuit
def build(n=2):
    circuit = QuantumCircuit(n, 1)
    for q in range(n):
        circuit.x(q)
    circuit.measure(0, 0)
    with circuit.while_loop((circuit.clbits[0], True)):
        circuit.x(0)
        circuit.measure(0, 0)
    return circuit
"""
    plan = oq.plan_conversion(
        source, source="python", target="openqasm3", source_options={"arguments": {"n": 3}}
    )
    if not (plan.source_format == "python" and plan.circuit.num_qubits == 3):
        pytest.fail("Unexpected result.")
    if oq.sample(plan.circuit, 5) != {"0": 5}:
        pytest.fail("Unexpected result.")
    if not (plan.verify().matched):
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ConversionError, match="OPERATION_LIMIT"):
        oq.convert(source, source="python", target="ir", max_operations=3)


def test_python_callable_capture_only_runs_the_explicit_factory():
    calls = []

    def build(angle):
        calls.append(angle)
        return oq.Circuit(1).rx(angle, 0)

    plan = oq.plan_conversion(
        build, source="python", target="json", source_options={"args": (0.3,)}
    )
    if not (calls == [0.3] and plan.source_format == "python"):
        pytest.fail("Unexpected result.")
    if not (plan.verify().matched):
        pytest.fail("Unexpected result.")
    if calls != [0.3]:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("kwargs", [{"max_tokens": 0}, {"max_nodes": True}, {"max_diagnostics": 1}])
def test_source_inspection_options_are_validated(kwargs):
    with pytest.raises(oq.ValidationError):
        oq.inspect_python("x=1", **kwargs)


def test_python_qiskit_register_broadcast_matches_native_operations():
    qiskit = pytest.importorskip("qiskit")
    source = """from qiskit import QuantumCircuit
def build():
    qc = QuantumCircuit(4, 2, global_phase=0.125)
    qc.h(qc.qubits[:2])
    qc.cx([qc.qubits[0], -3], range(2, 4))
    qc.cz(2, [0, 1])
    qc.measure(0, qc.clbits)
    with qc.if_test((qc.clbits[-1], True)):
        qc.x(-1)
    qc.measure_all()
    return qc
"""
    native = qiskit.QuantumCircuit(4, 2, global_phase=0.125)
    native.h(native.qubits[:2])
    native.cx([native.qubits[0], -3], range(2, 4))
    native.cz(2, [0, 1])
    native.measure(0, native.clbits)
    with native.if_test((native.clbits[-1], True)):
        native.x(-1)
    native.measure_all()
    ir = oq.convert(source, source="python", target="ir").value
    reference = oq.convert(native, target="ir").value
    if not (oq.prove_equivalence(ir, reference).proven):
        pytest.fail("Unexpected result.")
    if not (ir.num_clbits == 6 and ir.global_phase == reference.global_phase):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    ("statement", "code"),
    [
        ("qc.measure(0, 4)", "PYTHON_CIRCUIT_INDEX"),
        ("qc.x(-3)", "PYTHON_CIRCUIT_INDEX"),
        ("with qc.if_test((qc.clbits[2], True)):\n        qc.x(0)", "PYTHON_CIRCUIT_INDEX"),
        ("qc.measure(qc.qubits, 0)", "operand lengths"),
        ("qc.h([0, 1])", "OPERATION_LIMIT"),
    ],
)
def test_python_qiskit_rejects_invalid_addresses_and_broadcasts(statement, code):
    source = (
        "from qiskit import QuantumCircuit\ndef build():\n    qc = QuantumCircuit(2, 2)\n    "
        + statement
        + "\n    return qc"
    )
    with pytest.raises(oq.ConversionError, match=code):
        oq.convert(
            source,
            source="python",
            target="ir",
            max_operations=2 if code == "OPERATION_LIMIT" else 100,
        )


@pytest.mark.parametrize(
    "option", ["noise_model", "backend", "calibrations", "execution_context", "hardware_options"]
)
def test_builtin_conversion_refuses_external_context_instead_of_dropping_it(option):
    with pytest.raises(oq.ConversionError) as caught:
        oq.plan_conversion(oq.Circuit(1).h(0), target="json", source_options={option: object()})
    if caught.value.diagnostics[0].code != "EXTERNAL_EXECUTION_CONTEXT_UNSUPPORTED":
        pytest.fail("Unexpected result.")
    if caught.value.diagnostics[0].location != f"source_options.{option}":
        pytest.fail("Unexpected result.")
    circuit = oq.Circuit(1).bit_flip(0.2, 0)
    if oq.Circuit.from_json(oq.convert(circuit, target="json").value) != circuit:
        pytest.fail("Unexpected result.")


def test_native_calibrations_are_rejected_and_plan_scope_is_explicit():
    qiskit = pytest.importorskip("qiskit")

    class Calibrated(qiskit.QuantumCircuit):
        @property
        def calibrations(self):
            return {"pulse": object()}

    with pytest.raises(oq.ConversionError) as caught:
        oq.plan_conversion(Calibrated(1), source="qiskit", target="ir")
    if caught.value.diagnostics[0].code != "HARDWARE_CALIBRATION_UNSUPPORTED":
        pytest.fail("Unexpected result.")
    data = oq.plan_conversion(oq.Circuit(1).h(0), target="qiskit").to_dict()
    if data["semantic_scope"]["unit"] != "circuit":
        pytest.fail("Unexpected result.")
    if data["semantic_scope"]["external_backend_configuration"] != "not_preserved":
        pytest.fail("Unexpected result.")
    if data["semantic_scope"]["numerical_verification"] != "not_run_by_planning":
        pytest.fail("Unexpected result.")


def test_custom_adapter_keeps_its_explicit_context_contract():
    name = "context_test_adapter"
    adapter = oq.FrameworkAdapter(
        name, lambda value, noise_model: oq.Circuit(1).bit_flip(noise_model, 0), lambda value: value
    )
    oq.register_adapter(adapter)
    try:
        result = oq.convert(object(), source=name, target="ir", source_options={"noise_model": 0.2})
        if not (result.value.has_effects and result.value.operations[0].name == "bit_flip"):
            pytest.fail("Unexpected result.")
    finally:
        oq.unregister_adapter(name)


def test_inspection_cli_reports_source_without_running_it(tmp_path, capsys):
    source, marker = tmp_path / "program.py", tmp_path / "side-effect"
    source.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    if main(["inspect-python", str(source)]) != 0:
        pytest.fail("Unexpected result.")
    data = json.loads(capsys.readouterr().out)
    if not (not data["whole_program_conversion_supported"] and not marker.exists()):
        pytest.fail("Unexpected result.")
