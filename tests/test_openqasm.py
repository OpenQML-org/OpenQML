import numpy as np
import pytest

from openqml import Circuit, ConversionError, Parameter, convert, diagnose, statevector
from openqml.adapters.openqasm import from_openqasm, to_openqasm
from tests._comparison import arrays_close


def test_unmatched_bracket_reports_its_line_before_parsing_later_statements():
    with pytest.raises(ConversionError, match=r"line 3.*Unmatched closing bracket"):
        from_openqasm("OPENQASM 3.0;\nqubit q;\nx q];\nh q;")


@pytest.mark.parametrize("version", [2, 3])
def test_qasm_roundtrip_all_gates(version):
    circuit = (
        Circuit(3)
        .id(0)
        .h(2)
        .x(1)
        .y(0)
        .z(1)
        .s(0)
        .sdg(2)
        .t(1)
        .tdg(0)
        .sx(1)
        .rx(0.2, 0)
        .ry(0.3, 1)
        .rz(-0.7, 2)
        .p(0.4, 0)
        .cx(2, 0)
        .cy(1, 2)
        .cz(0, 1)
        .swap(2, 1)
        .ccx(2, 0, 1)
        .rxx(0.3, 0, 2)
        .ryy(-0.41, 2, 1)
        .rzz(0.23, 1, 0)
        .barrier()
    )
    restored = from_openqasm(to_openqasm(circuit, version=version))
    if not arrays_close(statevector(restored), statevector(circuit), atol=1e-12):
        pytest.fail("Numerical results differ.")
    measured = from_openqasm(to_openqasm(circuit.measure(2, 1), version=version))
    if measured.operations[-1] != circuit.measure(2, 1).operations[-1]:
        pytest.fail("Unexpected result.")


def test_symbolic_qasm3_and_diagnostics():
    t = Parameter("theta")
    circuit = Circuit(2).ry(t * 2 + 0.4, 1).with_global_phase(t / 3)
    restored = from_openqasm(to_openqasm(circuit))
    if restored != circuit:
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError) as exc:
        to_openqasm(circuit, version=2)
    if not (
        {d.code for d in exc.value.diagnostics}
        == {
            "UNBOUND_PARAMETER",
            "GLOBAL_PHASE_UNSUPPORTED",
        }
    ):
        pytest.fail("Unexpected result.")
    if diagnose(Circuit(1).ry(Parameter("input"), 0), "openqasm3")[0].code != "RESERVED_IDENTIFIER":
        pytest.fail("Unexpected result.")


def test_multiple_registers_and_broadcast():
    text = (
        'OPENQASM 2.0; include "qelib1.inc"; qreg a[2]; qreg b[2]; '
        "creg c[2]; h a; cx a,b; measure b -> c;"
    )
    circuit = from_openqasm(text)
    if circuit.num_qubits != 4:
        pytest.fail("Unexpected result.")
    if [op.qubits for op in circuit.operations[2:4]] != [(0, 2), (1, 3)]:
        pytest.fail("Unexpected result.")
    if circuit.num_clbits != 2:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "body",
    [
        'include "../../secret.inc";',
        "delay[10ns] q[0];",
        "if (1) x q[0];",
        "gate custom a { x a; };",
        'rx(__import__("os")) q[0];',
        "rx(1/0) q[0];",
        "rx(1e999) q[0];",
        "x q[1];",
        "rx(foo) q[0];",
        "x q[0]",
        "/* unterminated",
    ],
)
def test_unsupported_or_malicious_qasm_is_rejected(body):
    with pytest.raises(ConversionError):
        from_openqasm("OPENQASM 3.0; qubit[1] q; " + body)


def test_parser_limits_and_format_contract():
    if from_openqasm("OPENQASM 3.0; qubit[999999] q;").num_qubits != 999999:
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError):
        from_openqasm("OPENQASM 3.0; qubit[999999] q;", max_register_bits=100_000)
    with pytest.raises(ConversionError):
        from_openqasm("OPENQASM 3.0; qubit[5] q; h q;", max_operations=2)
    with pytest.raises(ConversionError):
        convert("OPENQASM 3.0; qubit q;", source="openqasm2", target="ir")
    result = convert(Circuit(2).h(0), source="ir", target="openqasm3")
    if from_openqasm(result.value) != result.circuit:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "source",
    [
        "OPENQASM 2.0; qreg q[1]; creg true[1];",
        "OPENQASM 3.0; qubit q; bit[1] false;",
        "OPENQASM 3.0; qubit q; uint[2] false = 0;",
        "OPENQASM 3.0; qubit q; input float true;",
    ],
)
def test_reserved_identifiers_cannot_name_classical_storage_or_inputs(source):
    with pytest.raises(ConversionError, match="DECLARATION"):
        from_openqasm(source)


def test_unsigned_and_bit_declarations_have_disjoint_storage():
    from openqml import QuantumProgram

    circuit = from_openqasm(
        "OPENQASM 3.0; qubit q; uint[2] index = 3; bit[1_0] data; bit output_bit; "
        "output_bit = measure q;"
    )
    if circuit.num_clbits != 13:
        pytest.fail("Unexpected result.")
    if [op.clbits for op in circuit.operations] != [(11,), (12,), (10,)]:
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError, match="REGISTER_LIMIT"):
        from_openqasm("OPENQASM 3.0; qubit q; bit[1_000_000] data;", max_register_bits=1_000_000)
    with pytest.raises(ConversionError, match="REGISTER_LIMIT"):
        QuantumProgram.from_qasm(
            "OPENQASM 3.0; qubit q; bit[1_000_000] data;", max_register_bits=1_000_000
        )
    with pytest.raises(ConversionError):
        from_openqasm("OPENQASM 3.0; qubit q; uint[2] index = 3; bit[2] b_α;")


def test_capture_bind_and_run_openqasm_with_a_comment_header():
    from openqml import QuantumProgram, as_circuit

    source = "/* Model pulse */ OPENQASM 3; input float theta; qubit q; rx(theta) q;"
    program = QuantumProgram.capture(source)
    if program.framework != "openqasm3":
        pytest.fail("Unexpected result.")
    if program.to_ir() != as_circuit(source):
        pytest.fail("Unexpected result.")
    if program.bind({"theta": 0}).run(shots=5, seed=0).counts != {"0": 5}:
        pytest.fail("Unexpected result.")


def test_unused_input_is_diagnosed_and_phase_whitespace_parses():
    with pytest.raises(ConversionError, match="UNUSED_INPUT_DECLARATION"):
        from_openqasm("OPENQASM 3.0; input float theta; qubit q;")
    circuit = from_openqasm("OPENQASM 3.0; qubit q; gphase (pi/3);")
    if not arrays_close(statevector(circuit), [np.exp(1j * np.pi / 3), 0]):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("name", ["x", "y", "p", "h", "phase", "id", "rx", "U", "u3", "CX"])
def test_qasm3_standard_library_input_collisions_have_explicit_aliases(name):
    from openqml import Parameter, convert, diagnose, statevector

    original = Circuit(1).ry(Parameter(name), 0)
    if "RESERVED_IDENTIFIER" not in {d.code for d in diagnose(original, "openqasm3")}:
        pytest.fail("Unexpected result.")
    result = convert(original, target="openqasm3")
    alias = result.parameter_map[name]
    if not (alias != name and f"input float[64] {name};" not in result.value):
        pytest.fail("Unexpected result.")
    restored = convert(
        result.value, source="openqasm3", target="ir", source_options={"parser": "builtin"}
    ).value
    if not arrays_close(statevector(restored, {alias: 0.7}), statevector(original, {name: 0.7})):
        pytest.fail("Numerical results differ.")


def test_qasm3_gate_name_aliases_parse_with_official_sdk_and_avoid_existing_names():
    pytest.importorskip("qiskit_qasm3_import")
    from openqml import Parameter, QuantumProgram, convert, statevector

    c = Circuit(1).ry(Parameter("x") + Parameter("parameter_1"), 0).rz(Parameter("p"), 0)
    result = convert(c, target="openqasm3")
    if set(result.parameter_map.values()) & set(c.parameters):
        pytest.fail("Unexpected result.")
    restored = QuantumProgram.from_qasm(result.value).to_ir()
    values = {"x": 0.3, "parameter_1": 0.2, "p": 0.1}
    renamed = {result.parameter_map.get(name, name): v for name, v in values.items()}
    if not arrays_close(statevector(restored, renamed), statevector(c, values), atol=1e-13):
        pytest.fail("Numerical results differ.")


def test_qir_adaptive_profile_auto_selection_and_qasm31_modifiers():
    import numpy as np

    import openqml as oqml
    from openqml import Circuit, ClassicalCondition
    from openqml.interop import universal_convert
    from openqml.interop.qasm31 import CrossFrameworkPipeline
    from openqml.interop.transpile import BackendTarget, transpile

    c_reset = Circuit(1).h(0).reset(0).x(0)
    c_mid = Circuit(2, num_clbits=1).h(0).measure(0, 0).x(1)
    c_mid_rxx = Circuit(2, num_clbits=1).h(0).measure(0, 0).rxx(0.3, 0, 1)
    c_if = (
        Circuit(2, num_clbits=1)
        .h(0)
        .measure(0, 0)
        .if_else(
            ClassicalCondition((0,), 1),
            Circuit(2, num_clbits=1).x(1),
            Circuit(2, num_clbits=1).z(1),
        )
    )
    tgt = BackendTarget(
        name="lin2",
        num_qubits=2,
        coupling_edges=((0, 1),),
        basis_gates=frozenset({"rz", "sx", "x", "cx"}),
    )

    for circ in (c_reset, c_mid, c_mid_rxx):
        assert "define" in CrossFrameworkPipeline().run(circ, targets=("qir",)).exports["qir"]
        assert "define" in universal_convert(circ, target="qir").output
    assert "define" in transpile(c_if, target=tgt, export_format="qir").exported
    assert (
        "define"
        in transpile(Circuit(2).h(0).reset(0).x(0), target=tgt, export_format="qir").exported
    )

    for stmt in (
        "if (c[0] == 1) { ctrl @ x q[1], q[2]; }",
        "if (c[0] == 1) { ecr q[0], q[1]; }",
    ):
        qasm = (
            f'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\nbit[1] c;\nh q[0];\nc[0] = '
            f"measure q[0];\n{stmt}\n"
        )
        ir = universal_convert(qasm, target="ir").output
        assert any(op.name == "if_else" for op in ir.operations)

    qasm_gp = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\nctrl @ gphase(0.5) q[0];\n'
    )
    sv_gp = oqml.statevector(universal_convert(qasm_gp, target="ir").output)
    assert abs((sv_gp[2] / sv_gp[0]) - np.exp(0.5j)) < 1e-6

    qasm_ngp = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\nnegctrl @ gphase(0.5) '
        "q[0];\n"
    )
    sv_ngp = oqml.statevector(universal_convert(qasm_ngp, target="ir").output)
    assert abs((sv_ngp[2] / sv_ngp[0]) - np.exp(-0.5j)) < 1e-6

    qasm_c2 = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\nh q[1];\nctrl(2) @ '
        "gphase(0.5) q[0], q[1];\n"
    )
    sv_c2 = oqml.statevector(universal_convert(qasm_c2, target="ir").output)
    assert abs((sv_c2[3] / sv_c2[0]) - np.exp(0.5j)) < 1e-6

    for stmt in ("inv @ gphase(0.5);", "pow(2) @ gphase(0.5);"):
        assert (
            universal_convert(
                f'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\n{stmt}\n', target="ir"
            ).output.num_qubits
            == 1
        )

    qasm_custom = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\ngate mygp a { ctrl @ gphase(0.5) a; }\nqubit[2] '
        "q;\nh q[0];\nctrl @ mygp q[0], q[1];\n"
    )
    assert universal_convert(qasm_custom, target="ir").output.num_qubits == 2


def test_modified_custom_gate_expansion_is_stack_based_and_preserves_parameters():
    from openqml.interop.universal_ir import _preprocess_qasm3_extensions, universal_convert

    def source(depth):
        declarations = ["gate layer0(t) q { ry(t) q; }"]
        declarations.extend(f"gate layer{i}(t) q {{ layer{i - 1}(t) q; }}" for i in range(1, depth))
        return (
            'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
            + "\n".join(declarations)
            + f"\nqubit[2] q;\nx q[0];\nctrl @ layer{depth - 1}(0.4) q[0], q[1];\n"
        )

    # More than the host language's recursion depth, with an actual modifier.
    lowered = _preprocess_qasm3_extensions(source(1250))
    assert "ctrl @" not in lowered
    assert "ry(" in lowered.rsplit("qubit[2]", 1)[1]
    circuit = universal_convert(source(100), target="ir").output
    import openqml as oq

    np.testing.assert_allclose(
        oq.statevector(circuit), [0, 0, np.cos(0.2), np.sin(0.2)], atol=2e-12
    )


def test_modified_custom_gate_recursion_and_work_budget_are_checked(monkeypatch):
    from openqml.errors import ResourceError, ValidationError
    from openqml.interop import universal_ir

    header = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
    recursive = header + ("gate a q { b q; }\ngate b q { a q; }\nqubit[2] q;\nctrl @ a q[0], q[1];")
    with pytest.raises(ValidationError, match="Recursive custom gate"):
        universal_ir._preprocess_qasm3_extensions(recursive)
    monkeypatch.setattr(universal_ir, "circuit_operation_budget", lambda: 12)
    declarations = ["gate layer0 q { x q; }"]
    declarations.extend(
        f"gate layer{i} q {{ layer{i - 1} q; layer{i - 1} q; }}" for i in range(1, 8)
    )
    expanding = header + "\n".join(declarations) + "\nqubit[2] q;\nctrl @ layer7 q[0], q[1];"
    with pytest.raises(ResourceError, match="operation workspace"):
        universal_ir._preprocess_qasm3_extensions(expanding)
