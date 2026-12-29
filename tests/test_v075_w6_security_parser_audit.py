"""W6-A4 Security, Serialization & Parser Robustness Audit Tests."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from openqml.errors import ConversionError, ResourceError, ValidationError
from openqml.interop._qasm import expand_includes
from openqml.interop.adapters.openqasm import from_openqasm
from openqml.interop.dynamic_lowering import (
    DynamicControlFlowLowerer,
    DynamicProgramIR,
    ForLoopBlock,
)
from openqml.interop.dynamic_lowering import (
    _eval_numeric_expr as dyn_eval_expr,
)
from openqml.interop.qasm31 import GateModifier, GateModifierLowerer, unitary_power, zyz_decompose
from openqml.interop.universal_ir import (
    UniversalConverter,
)
from openqml.interop.universal_ir import (
    _eval_numeric_expr as univ_eval_expr,
)
from openqml.ir.core import Circuit, Operation
from openqml.ir.parameters import Parameter
from openqml.qml._archive import check_npz_payload, check_zip_member
from openqml.qml.architecture import QuantumCellSpec

# ---------------------------------------------------------------------------
# 1. QASM2 / QASM3 Parsing & Export Robustness
# ---------------------------------------------------------------------------


def test_openqasm_malformed_inputs():
    with pytest.raises(ConversionError):
        from_openqasm("")
    with pytest.raises(ConversionError):
        from_openqasm("OPENQASM 9.0;\nqubit[1] q;\n")
    with pytest.raises(ConversionError):
        from_openqasm('OPENQASM 3.0;\ninclude "unterminated')
    with pytest.raises(ConversionError):
        from_openqasm("OPENQASM 3.0;\n/* unterminated comment\nqubit[1] q;\n")
    with pytest.raises(ConversionError):
        from_openqasm("OPENQASM 3.0;\nqubit[1] q;\nx q[0]\n")
    with pytest.raises(ConversionError):
        from_openqasm("OPENQASM 3.0;\nqubit[1] q;\nx q[1];\n")
    with pytest.raises(ConversionError):
        from_openqasm("OPENQASM 3.0;\nqubit[0] q;\n")


def test_openqasm_include_traversal_and_cycles(tmp_path: Path):
    secret = tmp_path / "secret.inc"
    secret.write_text("x q[0];\n", encoding="utf-8")
    inc_dir = tmp_path / "includes"
    inc_dir.mkdir()

    # Path traversal outside include_paths must fail cleanly
    with pytest.raises(ConversionError) as exc_info:
        expand_includes('OPENQASM 3.0;\ninclude "../secret.inc";\n', [inc_dir], 3, 100_000, 8)
    assert exc_info.value.diagnostics[0].code == "INCLUDE_PATH"

    # Include cycle must fail cleanly
    a = inc_dir / "a.inc"
    b = inc_dir / "b.inc"
    a.write_text('include "b.inc";\n', encoding="utf-8")
    b.write_text('include "a.inc";\n', encoding="utf-8")
    with pytest.raises(ConversionError) as exc_cyc:
        expand_includes('OPENQASM 3.0;\ninclude "a.inc";\n', [inc_dir], 3, 100_000, 8)
    assert exc_cyc.value.diagnostics[0].code == "INCLUDE_CYCLE"


def test_dynamic_lowering_deep_nesting_and_explicit_budgets():
    depth = 1200
    deep_if = (
        "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\n"
        + ("if (c[0] == 0) {\n" * depth)
        + "x q[0];\n"
        + ("}\n" * depth)
        + "measure q[0] -> c[0];"
    )
    with pytest.raises(ValidationError, match="max_depth"):
        DynamicProgramIR.from_openqasm3(deep_if, max_depth=64)
    lowerer = DynamicControlFlowLowerer()
    program = DynamicProgramIR.from_openqasm3(deep_if)
    unrolled = lowerer.unroll_loops(program)
    exported = lowerer.lower_to_openqasm3(unrolled)
    if exported.count("if (") != depth:
        pytest.fail("Deep control-flow export lost branches.")
    counts, _ = lowerer.simulate_dynamic(DynamicProgramIR.from_openqasm3(exported), shots=2, seed=5)
    if counts != {"1": 2}:
        pytest.fail("Deep dynamic execution did not preserve the measurement.")
    with pytest.raises(ValidationError, match="max_unroll_ops"):
        DynamicControlFlowLowerer(max_unroll_ops=100).unroll_loops(program)
    with pytest.raises(ValidationError, match="statement budget"):
        DynamicControlFlowLowerer(max_unroll_ops=100).lower_to_openqasm3(program)
    with pytest.raises(ValidationError, match="max_source_bytes"):
        DynamicProgramIR.from_openqasm3(deep_if, max_source_bytes=100)


def test_dynamic_lowering_charges_structural_work_and_preserves_custom_gates():
    lowerer = DynamicControlFlowLowerer(max_unroll_ops=5)
    program = lowerer.parse_openqasm3(
        "OPENQASM 3.0; qubit[1] q; bit[1] c; for int i in [0:30] { if (c[0]==0) {} }"
    )
    with pytest.raises(ValidationError, match="max_unroll_ops"):
        lowerer.unroll_loops(program)
    custom = lowerer.parse_openqasm3("OPENQASM 3.0; gate x a { z a; } qubit[1] q; x q[0];")
    if custom.operations[0].name != "z":
        pytest.fail("The custom gate definition was silently replaced by a built-in gate.")
    with pytest.raises(ValidationError, match="Cyclic custom gate"):
        lowerer.parse_openqasm3("OPENQASM 3.0; gate g a { g a; } qubit[1] q; g q[0];")
    symbolic = lowerer.parse_openqasm3(
        "OPENQASM 3.0; gate f(a) b { rx(a/2) b; } qubit[2] q; for int i in [0:1] { f(pi*i) q[i]; }"
    )
    ops = lowerer.unroll_loops(symbolic).operations
    if len(ops) != 2 or not np.isclose(ops[1].params[0], np.pi / 2):
        pytest.fail("Custom gate expansion lost the symbolic loop binding.")


def test_dynamic_lowering_register_and_loop_bounds():
    with pytest.raises(ValidationError, match="max_register_bits"):
        DynamicProgramIR.from_openqasm3(
            "OPENQASM 3.0;\nqubit[1000000000] q;\nx q[0];\n", max_register_bits=1_000_000
        )
    with pytest.raises(ValidationError, match="max_register_bits"):
        DynamicProgramIR.from_openqasm3(
            "OPENQASM 3.0;\nqubit[1] q;\nbit[1000000000] c;\nx q[0];\n", max_register_bits=1_000_000
        )

    # Huge loop unrolling must hit max_unroll_ops without hanging
    prog = DynamicProgramIR(
        num_qubits=1,
        operations=(ForLoopBlock(var="i", start=0, stop=10**9, body=()),),
    )
    with pytest.raises(ValidationError, match="max_unroll_ops"):
        DynamicControlFlowLowerer(max_unroll_ops=100).unroll_loops(prog)


def test_universal_ir_qasm31_register_oom_and_modifier_bounds():
    conv = UniversalConverter()
    # Oversized register in QASM 3.1 must fail in O(1) without OOM
    huge_qasm31 = "OPENQASM 3.1;\nqubit[1000000000] q;\ninv @ x q[0];\n"
    with pytest.raises(ValidationError, match="limit"):
        conv.to_ir(huge_qasm31, source="openqasm3")

    # Exponential multi-control synthesis must be bounded by memory budget (no hardcoded qubit cap)
    from openqml.errors import ResourceError

    lowerer = GateModifierLowerer()
    op = Operation("x", (40,))
    with pytest.raises(ResourceError):
        lowerer.lower_operation(
            op, [GateModifier("ctrl", num_controls=40)], control_wires=list(range(40))
        )


# ---------------------------------------------------------------------------
# 2. IR Serialization / Deserialization & Archive Safety
# ---------------------------------------------------------------------------


def test_ir_json_roundtrip_and_adversarial_rejection():
    theta = Parameter("theta")
    c = Circuit(2, num_clbits=1).h(0).cx(0, 1).rx(theta + 0.5, 0).measure(0, 0)
    payload = c.to_json()
    restored = Circuit.from_json(payload)
    assert restored == c

    # Reject NaN / Infinity
    bad_nan = (
        '{"schema":"openqml.ir","version":5,"bit_order":"q0-msb","num_qubits":1,'
        '"num_clbits":0,"global_phase":{"constant":NaN,"terms":{}},"operations":[]}'
    )
    with pytest.raises(ValidationError, match="finite"):
        Circuit.from_json(bad_nan)

    # Reject duplicate JSON keys
    bad_dup = (
        '{"schema":"openqml.ir","schema":"openqml.ir","version":5,"bit_order":"q0-msb",'
        '"num_qubits":1,"num_clbits":0,"global_phase":{"constant":0,"terms":{}},"operations":[]}'
    )
    with pytest.raises(ValidationError, match="Duplicate"):
        Circuit.from_json(bad_dup)

    # Reject oversized integer literals (>4300 digits)
    bad_int = (
        '{"schema":"openqml.ir","version":5,"bit_order":"q0-msb","num_qubits":1,'
        '"num_clbits":0,"global_phase":{"constant":' + "9" * 5000 + ',"terms":{}},"operations":[]}'
    )
    with pytest.raises(ValidationError, match="digit budget"):
        Circuit.from_json(bad_int)

    # Reject NaN in direct from_dict matrix
    with pytest.raises(ValidationError, match="finite"):
        Circuit.from_dict(
            {
                "schema": "openqml.ir",
                "version": 5,
                "bit_order": "q0-msb",
                "num_qubits": 1,
                "num_clbits": 0,
                "global_phase": {"constant": 0.0, "terms": {}},
                "operations": [
                    {
                        "name": "unitary",
                        "qubits": [0],
                        "clbits": [],
                        "params": [],
                        "matrix": [[[float("nan"), 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]],
                        "kraus": None,
                        "condition": None,
                        "blocks": [],
                    }
                ],
            }
        )


def test_detect_dialect_and_quantum_cell_deep_json():
    conv = UniversalConverter()
    deep_json = '{"a":' * 1500 + "1" + "}" * 1500
    with pytest.raises(ValidationError):
        conv.detect_dialect(deep_json)

    with pytest.raises(ValidationError):
        QuantumCellSpec(kind="custom", num_qubits=1, program_json=deep_json)


def test_archive_zip_slip_and_object_dtype_rejected():
    info = zipfile.ZipInfo("../evil.npy")
    with pytest.raises(ValidationError, match="not allowed"):
        check_zip_member(info)

    buf = io.BytesIO()
    np.savez(buf, arr=np.array([{"a": 1}], dtype=object))
    buf.seek(0)
    with pytest.raises(ValidationError, match="pickle-free"):
        check_npz_payload(buf, 10_000_000)


# ---------------------------------------------------------------------------
# 3. Expression AST Recursion, Pow DoS & NaN/Inf Propagation
# ---------------------------------------------------------------------------


def test_expression_ast_depth_pow_dos_and_nonfinite():
    deep_add = "1" + "+1" * 1000
    assert dyn_eval_expr(deep_add, {}) == 1001.0
    assert univ_eval_expr(deep_add) == 1001.0

    # Huge exponent must fail fast without hanging
    with pytest.raises(ValidationError):
        univ_eval_expr("2 ** 100000000")
    with pytest.raises(ValidationError):
        dyn_eval_expr("2 ** 100000000", {})

    # Non-finite subexpression (1e500) must be rejected, not silently turned into inf/0.0
    with pytest.raises(ValidationError):
        DynamicProgramIR.from_openqasm3("OPENQASM 3.0;\nqubit[1] q;\nrx(1.0 / (1e500)) q[0];\n")
    nested = DynamicProgramIR.from_openqasm3(
        "OPENQASM 3.0;\nqubit[1] q;\nrx(" + ("(" * 500) + "1" + (")" * 500) + ") q[0];\n"
    )
    if nested.num_qubits != 1:
        pytest.fail("Deep numeric expression was not parsed.")
    with pytest.raises(ConversionError):
        from_openqasm("OPENQASM 3.0;\nqubit[1] q;\nrx(1e500) q[0];\n")

    # Non-finite unitary / exponent in qasm31
    with pytest.raises(ValidationError):
        unitary_power(np.eye(2), float("nan"))
    with pytest.raises(ValidationError):
        zyz_decompose(np.array([[float("inf"), 0.0], [0.0, 1.0]]))


def test_no_unsafe_eval_exec_yaml_in_src():
    root = Path(__file__).resolve().parents[1] / "src" / "openqml"
    for py_file in root.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "yaml.load(" not in content, f"Unsafe yaml.load in {py_file}"
        assert "yaml.unsafe_load(" not in content, f"Unsafe yaml.unsafe_load in {py_file}"
        assert "pickle.loads(" not in content, f"Unsafe pickle.loads in {py_file}"
        assert "pickle.load(" not in content, f"Unsafe pickle.load in {py_file}"
        assert "allow_pickle=True" not in content, f"Unsafe allow_pickle=True in {py_file}"


def test_quantum_checkpoint_preflights_forged_npy_shape_before_loading(tmp_path, monkeypatch):
    import io
    import zipfile

    from openqml import quantumai

    stream = io.BytesIO()
    np.lib.format.write_array_header_2_0(
        stream, {"descr": "<c16", "fortran_order": False, "shape": (1 << 40,)}
    )
    path = tmp_path / "forged.npz"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("states.npy", stream.getvalue())
        archive.writestr("metadata.npy", stream.getvalue())

    def forbidden(*args, **kwargs):
        pytest.fail("NumPy loading started before declared tensor size was validated")

    monkeypatch.setattr(np, "load", forbidden)
    for load in (
        quantumai.NativeQuantumStateAI.load_quantum_weights,
        quantumai.QuantumStateSequenceAI.load_quantum_weights,
        quantumai.QuantumStateTransducer.load_quantum_weights,
    ):
        with pytest.raises((ValidationError, ResourceError)):
            load(path, max_memory_mb=1)


def test_npz_large_valid_header_uses_byte_budget_and_numpy_rank(tmp_path):
    from openqml.qml._archive import checked_npz

    # A structured numeric dtype with a header larger than the old 16 KiB cap.
    dtype = np.dtype([(f"coordinate_{i:05d}", np.int8) for i in range(1100)])
    expected = np.zeros(1, dtype=dtype)
    path = tmp_path / "wide_schema.npz"
    np.savez(path, data=expected)
    with checked_npz(path, 1 << 20) as (archive, _):
        np.testing.assert_array_equal(archive["data"], expected)


@pytest.mark.parametrize(
    "source, expected",
    [
        ("2 ** -2 ** 2", 0.0625),
        ("-2 ** 2", -4.0),
        ("(-2) ** 2", 4.0),
        ("(" * 1600 + "1.5" + ")" * 1600, 1.5),
    ],
)
def test_shared_numeric_parser_precedence_and_deep_grouping(source, expected):
    assert dyn_eval_expr(source, {}) == expected
    assert univ_eval_expr(source) == expected


@pytest.mark.parametrize(
    "source", ["1 2", "01", "sin(1,2)", "sin()", "1+", "(1", "1)", "x.__class__", "1e999"]
)
def test_shared_numeric_parser_rejects_invalid_syntax(source):
    with pytest.raises(ValidationError):
        dyn_eval_expr(source, {})
    with pytest.raises(ValidationError):
        univ_eval_expr(source)
