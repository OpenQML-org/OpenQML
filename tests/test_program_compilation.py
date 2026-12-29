import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close, arrays_equal


def test_native_export_preserves_symbolic_and_decomposition_phases():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    theta = Parameter("theta")
    sub = qiskit.QuantumCircuit(2, name="custom")
    sub.global_phase = theta**2 + 0.37
    sub.sx(0)
    sub.rxx(theta, 0, 1)
    native = qiskit.QuantumCircuit(3)
    native.global_phase = 0.19
    native.h(2)
    native.append(sub.to_gate(), [2, 0])
    native.cry(theta, 0, 1)
    result = oq.compile_program(native, target="openqasm3")
    if not (result.route == "native_openqasm3" and "gphase" in result.value):
        pytest.fail("Unexpected result.")
    roundtrip = oq.compile_program(result.value, source="openqasm3", target="qiskit").value
    for value in (-0.53, 0.0, 0.81):
        left = native.assign_parameters({p: value for p in native.parameters})
        right = roundtrip.assign_parameters({p: value for p in roundtrip.parameters})
        if not arrays_close(Operator(left).data, Operator(right).data, atol=1e-12):
            pytest.fail("Numerical results differ.")


def test_dynamic_program_retains_loop_and_phase_scopes():
    qiskit = pytest.importorskip("qiskit")
    pytest.importorskip("qiskit_aer")
    from qiskit import qasm3, transpile
    from qiskit_aer import AerSimulator

    program = qiskit.QuantumCircuit(2, 2)
    program.x(0)
    program.measure(0, 0)
    body = qiskit.QuantumCircuit(1, 1)
    body.global_phase = 0.23
    body.x(0)
    body.measure(0, 0)
    program.while_loop((program.clbits[0], True), body, [0], [0])
    body = qiskit.QuantumCircuit(1)
    body.sx(0)
    program.for_loop(range(2), None, body, [1], [])
    program.measure(1, 1)
    captured = oq.QuantumProgram.from_callable(lambda: program)
    result = captured.compile("openqasm3")
    if not ({"while_loop", "for_loop", "scoped_global_phase"} <= set(result.features)):
        pytest.fail("Unexpected result.")
    if not ("while (" in result.value and "for int" in result.value):
        pytest.fail("Unexpected result.")
    roundtrip = oq.compile_program(result.value, source="openqasm3", target="qiskit").value
    simulator = AerSimulator()
    for circuit in (program, roundtrip):
        run = simulator.run(transpile(circuit, simulator), shots=64, seed_simulator=4).result()
        if run.get_counts() != {"10": 64}:
            pytest.fail("Unexpected result.")
    loop = next(
        x.operation for x in qasm3.loads(result.value).data if x.operation.name == "while_loop"
    )
    if float(loop.blocks[0].global_phase) != pytest.approx(0.23):
        pytest.fail("Unexpected result.")


def test_native_program_keeps_large_loops_structured():
    qiskit = pytest.importorskip("qiskit")
    body = qiskit.QuantumCircuit(1)
    body.rx(0.1, 0)
    program = qiskit.QuantumCircuit(1)
    program.for_loop(range(10**9), None, body, [0], [])
    result = oq.compile_program(program, target="openqasm3", max_operations=100)
    if not (result.static_work < 100 and len(result.value) < 1000):
        pytest.fail("Unexpected result.")
    if "999999999" not in result.value:
        pytest.fail("Unexpected result.")
    if not (result.semantic_scope["runtime_loop_iterations"].startswith("not_bounded")):
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ConversionError):
        oq.compile_program(program, target="openqasm3", strategy="ir", max_operations=100)


def test_native_failures_are_explicit_and_source_unchanged():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.circuit import Gate

    program = qiskit.QuantumCircuit(1)
    program.h(0)
    original = program.copy()
    with pytest.raises(oq.ConversionError):
        oq.compile_program(program, target="openqasm3", max_output_bytes=10)
    if program != original:
        pytest.fail("Unexpected result.")
    program.append(Gate("opaque", 1, []), [0])
    with pytest.raises(oq.ConversionError, match="OPAQUE"):
        oq.compile_program(program, target="openqasm3")
    with pytest.raises(oq.ConversionError, match="NATIVE_ROUTE"):
        oq.compile_program(original, source="qiskit", target="cirq", strategy="native")
    captured = oq.QuantumProgram(original, "qiskit", (("max_operations", 1),))
    with pytest.raises(oq.ConversionError, match="WORK_LIMIT"):
        captured.compile("openqasm3")
    with pytest.raises(oq.ConversionError, match="SOURCE_OPTIONS"):
        oq.QuantumProgram(original, "qiskit", (("backend", "ignored"),)).compile("openqasm3")


def test_native_subclass_can_be_captured():
    qiskit = pytest.importorskip("qiskit")

    class CustomCircuit(qiskit.QuantumCircuit):
        pass

    def factory():
        circuit = CustomCircuit(1)
        circuit.h(0)
        return circuit

    if oq.QuantumProgram.from_callable(factory).compile("openqasm3").route != "native_openqasm3":
        pytest.fail("Unexpected result.")


def test_native_register_switch_uses_the_outer_selector_wires():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.circuit import CASE_DEFAULT, ClassicalRegister

    selector, result = ClassicalRegister(2, "selector"), ClassicalRegister(1, "readout")
    program = qiskit.QuantumCircuit(1)
    program.add_register(result, selector)
    program.x(0)
    program.measure(0, selector[1])
    matched, fallback = qiskit.QuantumCircuit(1, 2), qiskit.QuantumCircuit(1, 2)
    matched.x(0)
    program.switch(selector, [(2, matched), (CASE_DEFAULT, fallback)], [0], list(selector))
    program.measure(0, result[0])
    compiled = oq.compile_program(program, target="openqasm3")
    ir = oq.convert(compiled.value, source="openqasm3", target="ir").circuit
    if oq.sample(ir, 3, backend="numpy") != {"001": 3}:
        pytest.fail("Unexpected result.")


def test_pennylane_tapes_use_requested_shots_and_import_wire_free_identity():
    qml = pytest.importorskip("pennylane")
    tape = qml.tape.QuantumScript([qml.PauliX(0)], [qml.sample(wires=[0])])
    program = oq.QuantumProgram.capture(tape, framework="pennylane")
    if not arrays_equal(np.asarray(program.run(shots=7, seed=13)).reshape(-1), [1] * 7):
        pytest.fail("Numerical results differ.")
    tape = qml.tape.QuantumScript([qml.Identity(), qml.Identity(wires=[0, 2])])
    ir = oq.QuantumProgram.capture(tape, framework="pennylane").to_ir()
    if not (ir.num_qubits == 2 and all(op.name == "id" for op in ir.operations)):
        pytest.fail("Unexpected result.")


def test_core_ir_program_compilation_without_optional_sdk():
    circuit = oq.CircuitBuilder(2).h(0).cx(0, 1).build()
    result = oq.compile_program(circuit, target="json")
    if result.route != "circuit_ir":
        pytest.fail("Unexpected result.")
    if oq.Circuit.from_json(result.value) != circuit:
        pytest.fail("Unexpected result.")


def test_custom_gate_with_a_builtin_name_keeps_its_own_semantics():
    qiskit = pytest.importorskip("qiskit")
    from qiskit import qasm3
    from qiskit.circuit import Gate
    from qiskit.quantum_info import Operator

    definition = qiskit.QuantumCircuit(2)
    definition.x(1)
    custom = Gate("cx", 2, [])
    custom.definition = definition
    circuit = qiskit.QuantumCircuit(2)
    circuit.append(custom, [0, 1])
    result = oq.compile_program(circuit, target="openqasm3")
    if not arrays_close(
        Operator(qasm3.loads(result.value)).data, Operator(circuit).data, atol=1e-12
    ):
        pytest.fail("Numerical results differ.")


def test_nonlinear_input_lifting_and_gate_scope_shadowing():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.quantum_info import Operator

    source = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] theta;
qubit q;
gphase(sin(theta)**2);
ry(sqrt(theta*theta+0.25)) q;
"""
    result = oq.compile_program(source, source="openqasm3", target="qiskit")
    if "symbolic_angle_lifting" not in result.features:
        pytest.fail("Unexpected result.")
    for value in (-0.8, 0.2):
        native = result.value.assign_parameters({p: value for p in result.value.parameters})
        expected = qiskit.QuantumCircuit(1, global_phase=np.sin(value) ** 2)
        expected.ry(np.sqrt(value**2 + 0.25), 0)
        if not arrays_close(Operator(native).data, Operator(expected).data, atol=1e-12):
            pytest.fail("Numerical results differ.")
    shadow = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] theta;
gate local(theta) q { ry(2*theta) q; }
qubit q;
local(theta+1) q;
"""
    result = oq.compile_program(shadow, source="openqasm3", target="qiskit")
    native = result.value.assign_parameters({p: 0.2 for p in result.value.parameters})
    expected = qiskit.QuantumCircuit(1)
    expected.ry(2 * 1.2, 0)
    if not arrays_close(Operator(native).data, Operator(expected).data, atol=1e-12):
        pytest.fail("Numerical results differ.")


def test_auto_compiler_handles_runtime_addresses_with_io_limits():
    text = (
        'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] c; '
        "uint[2] i=0; while(i<2){x q[i]; i+=1;} c=measure q;"
    )
    result = oq.compile_program(text, target="openqasm3")
    circuit = oq.convert(result.value, target="ir").value
    if oq.sample(circuit, shots=5, classical_bits=(0, 1)) != {"11": 5}:
        pytest.fail("Unexpected result.")
    for strategy in ("ir", "auto"):
        for limits in ({"max_source_bytes": 16}, {"max_output_bytes": 24}):
            with pytest.raises(oq.ConversionError, match="LIMIT"):
                oq.compile_program(text, target="openqasm3", strategy=strategy, **limits)


def test_native_compiler_deep_gate_definitions_use_explicit_continuations():
    qiskit = pytest.importorskip("qiskit")
    pytest.importorskip("openqasm3")
    from qiskit.circuit import Gate
    from qiskit.circuit.library import XGate

    child = XGate()
    for depth in range(1100):
        parent = Gate(f"nested_gate_{depth}", 1, [])
        definition = qiskit.QuantumCircuit(1)
        definition.append(child, [0])
        parent.definition = definition
        child = parent
    circuit = qiskit.QuantumCircuit(1)
    circuit.append(child, [0])
    result = oq.compile_program(circuit, target="openqasm3", strategy="native")
    assert result.route == "native_openqasm3"
    imported = oq.convert(result.value, target="ir", source_options={"parser": "builtin"}).value
    assert oq.expectation(imported, oq.PauliString("Z")) == pytest.approx(-1)
    with pytest.raises(oq.ConversionError, match="PROGRAM_DEPTH"):
        oq.compile_program(circuit, target="openqasm3", strategy="native", max_depth=64)
    with pytest.raises(oq.ConversionError, match="PROGRAM_WORK_LIMIT"):
        oq.compile_program(circuit, target="openqasm3", strategy="native", max_operations=100)


def test_portable_compile_program_preserves_deep_native_ir_budget():
    source = "OPENQASM 3; qubit q; bit c; c=1;\n" + "if (c == true) {\n" * 180
    source += "x q;\n" + "}\n" * 180
    ir = oq.convert(source, target="ir", source_options={"parser": "builtin"}).value
    result = oq.compile_program(ir, target="openqasm3", strategy="ir")
    assert result.value.count("if (") == 180
    with pytest.raises(oq.ConversionError, match="max_depth"):
        oq.compile_program(ir, target="openqasm3", strategy="ir", max_depth=64)
