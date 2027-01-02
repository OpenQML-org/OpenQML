import numpy as np
import pytest

from openqml import Circuit
from openqml.errors import ValidationError
from openqml.interop.qir import export_qir
from openqml.interop.universal_ir import UniversalConverter


def parse(source):
    return UniversalConverter().to_ir(source, source="qir")[0]


def test_static_qir_emitter_roundtrip():
    circuit = Circuit(3, num_clbits=2).h(0).cx(0, 2).rz(0.12345, 1).measure(2, 1)
    actual = parse(export_qir(circuit))
    assert actual.operations == circuit.operations
    assert actual.num_qubits == 3
    assert actual.num_clbits == 2


def test_opaque_static_pointers_extended_gates_and_hexadecimal_angles():
    actual = parse(
        "define void @main() #0 {\nentry:\n"
        "tail call void @__quantum__qis__ccx__body("
        "ptr null, ptr inttoptr (i64 2 to ptr), ptr inttoptr (i32 4 to ptr))\n"
        "call void @__quantum__qis__rxx__adj("
        "double 0x3FE0000000000000, ptr null, ptr inttoptr (i64 4 to ptr))\n"
        "call void @__quantum__qis__sx__adj(ptr inttoptr (i64 4 to ptr))\n"
        "call void @__quantum__qis__mz__body("
        "ptr inttoptr (i64 4 to ptr), ptr inttoptr (i64 1 to ptr))\n"
        "ret void\n}\n"
        'attributes #0 = { "required_num_qubits"="5" "required_num_results"="2" }\n'
    )
    assert (actual.num_qubits, actual.num_clbits) == (5, 2)
    assert tuple(op.name for op in actual.operations) == ("ccx", "rxx", "sxdg", "measure")
    assert actual.operations[0].qubits == (0, 2, 4)
    assert actual.operations[3].clbits == (1,)
    np.testing.assert_allclose(actual.operations[1].params[0].evaluate({}), -0.5)


@pytest.mark.parametrize(
    "source",
    [
        "tail call void @__quantum__qis__unknown__body(ptr null)",
        "call void @__quantum__qis__h__body(ptr %dynamic)",
        "call void @__quantum__qis__rx__body(double 0x7FF8000000000000, ptr null)",
        "call void @__quantum__qis__h__body(ptr null, i64 2)",
        "call void @__quantum__qis__mz__body(%Result* null, %Qubit* null)",
        "call void @some_external_function()",
        "br label %loop",
    ],
)
def test_static_import_never_silently_drops_unsupported_execution(source):
    with pytest.raises(ValidationError):
        parse(source)


def test_qasm_modified_gate_register_broadcast():
    converter = UniversalConverter()
    source = """
    OPENQASM 3.0;
    include "stdgates.inc";
    qubit[3] controls;
    qubit[3] targets;
    ctrl @ x controls, targets;
    inv @ s targets;
    """
    circuit, _, _ = converter.to_ir(source, source="openqasm3")
    expected = Circuit(6).cx(0, 3).cx(1, 4).cx(2, 5).sdg(3).sdg(4).sdg(5)
    from openqml.sim.dense import statevector

    for basis in range(64):
        prep = Circuit(6)
        for wire in range(6):
            if basis & (1 << wire):
                prep = prep.x(wire)
        actual = Circuit(
            6, operations=prep.operations + circuit.operations, global_phase=circuit.global_phase
        )
        reference = Circuit(6, operations=prep.operations + expected.operations)
        np.testing.assert_allclose(statevector(actual), statevector(reference), atol=1e-12)


def test_qasm_mismatched_broadcast_cannot_silently_use_first_wire():
    with pytest.raises(ValidationError, match="matching lengths"):
        UniversalConverter().to_ir(
            'OPENQASM 3.0; include "stdgates.inc"; qubit[2] a; qubit[3] b; ctrl @ x a, b;',
            source="openqasm3",
        )
