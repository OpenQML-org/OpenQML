"""Native OpenQASM control traversal follows resource budgets, not recursion limits."""

import pytest

from openqml import (
    Circuit,
    ClassicalCondition,
    ConversionError,
    QuantumProgram,
    convert,
    plan_conversion,
    sample,
)
from openqml.interop.adapters.openqasm import from_openqasm, to_openqasm


def test_deep_native_qasm_control_roundtrip_and_resource_admission():
    depth = 1100
    source = (
        "OPENQASM 3; qubit q; bit c; c = 1;\n"
        + "if (c == true) {\n" * depth
        + "x q;\n"
        + "}\n" * depth
    )
    circuit = from_openqasm(source)
    assert max(len(path) // 2 for path, _ in circuit.walk_operations()) == depth
    text = to_openqasm(circuit)
    assert text.count("if (") == depth
    assert from_openqasm(text) == circuit
    plan = plan_conversion(circuit, target="openqasm3")
    assert plan.compatible and plan.max_depth is None
    assert plan.export().value == text
    assert QuantumProgram.capture(circuit).convert("openqasm3").value == text
    assert convert(source, target="ir", source_options={"parser": "builtin"}).value == circuit
    # Caller budgets still have teeth.
    with pytest.raises(ConversionError, match="max_depth"):
        from_openqasm(source, max_depth=depth - 1)
    with pytest.raises(ConversionError, match="max_depth"):
        to_openqasm(circuit, max_depth=depth - 1)
    with pytest.raises(ConversionError, match="budget"):
        to_openqasm(circuit, max_output_bytes=512)
    with pytest.raises(ConversionError):
        from_openqasm(source, max_operations=depth)


def test_deep_native_qasm_rewrites_nested_gate_and_preserves_feedback():
    # Construct actual gate/control topology instead of expanding the source depth cap.
    depth = 180
    empty = Circuit(1, num_clbits=1)
    body = empty.sx(0).sx(0)
    for _ in range(depth):
        body = empty.if_else(ClassicalCondition((0,), 1), body, empty)
    circuit = empty.classical_set(0, 1).compose(body).measure(0, 0)
    restored = from_openqasm(to_openqasm(circuit))
    assert sample(restored, shots=2, classical_bits=(0,)) == {"1": 2}


def test_wide_computed_index_dispatch_is_not_recursion_limited():
    source = (
        "OPENQASM 3; qubit[2] q; bit out; bit[1100] idx; idx[0]=1; x q[idx + 0]; out=measure q[1];"
    )
    circuit = convert(source, target="ir", source_options={"parser": "builtin"}).value
    assert max(len(path) // 2 for path, _ in circuit.walk_operations()) >= 1100
    assert sample(circuit, shots=1, classical_bits=(0,)) == {"1": 1}
    # A wide out-of-range address must produce an explicit error, not a no-op.
    from openqml import ValidationError

    invalid = from_openqasm(source.replace("idx[0]=1", "idx[1099]=1"))
    with pytest.raises(ValidationError, match="CLASSICAL_INDEX_RANGE"):
        sample(invalid, shots=1, classical_bits=(0,))


def test_sdk_qasm_capture_keeps_unspecified_depth_and_explicit_budget_distinct():
    pytest.importorskip("qiskit")
    source = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; x q[0];'
    captured = QuantumProgram.from_qasm(source, max_depth=None)
    assert "max_depth" not in dict(captured.import_options)
    assert captured.to_ir() == Circuit(1).x(0)
    limited = QuantumProgram.from_qasm(source, max_depth=0)
    assert dict(limited.import_options)["max_depth"] == 0
    assert limited.to_ir() == Circuit(1).x(0)
