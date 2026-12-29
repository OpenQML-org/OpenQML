"""Core-only OpenQASM feedback, source limits and exact atomic block semantics."""

import subprocess
import sys

import numpy as np
import pytest

from openqml import (
    Circuit,
    ClassicalCondition,
    ConversionError,
    Parameter,
    ValidationError,
    convert,
    density_matrix,
    sample,
)
from tests._comparison import arrays_close


@pytest.mark.parametrize("value", range(4))
def test_core_qasm3_register_equality_atomic_overwrite_and_phase(value):
    c = (
        Circuit(3)
        .h(0)
        .h(1)
        .measure(0, 0)
        .measure(1, 1)
        .if_else(
            ClassicalCondition((0, 1), value),
            Circuit(3).x(0).measure(0, 0).ry(Parameter("theta") ** 2, 2).with_global_phase(0.3),
            Circuit(3).rx(Parameter("theta").sin(), 2),
        )
        .measure(2, 2)
    )
    text = convert(c, target="openqasm3").value
    restored = convert(
        text, source="openqasm3", target="ir", source_options={"parser": "builtin"}
    ).value
    values = {"theta": 0.6}
    if not arrays_close(density_matrix(restored, values), density_matrix(c, values), atol=2e-13):
        pytest.fail("Numerical results differ.")
    from openqml.density import _simulate

    states, _, _ = _simulate(restored, values, retain_classical=True)
    distribution = {
        "".join(str(int(bit in ones)) for bit in range(3)): np.trace(rho.reshape(8, 8)).real
        for ones, rho in states.items()
    }
    expected = {}
    for x in (0, 1):
        for y in (0, 1):
            selected = x + 2 * y == value
            final_x = 1 - x if selected else x
            p1 = np.sin((0.6**2 if selected else np.sin(0.6)) / 2) ** 2
            for z, prob in [(0, 1 - p1), (1, p1)]:
                key = f"{final_x}{y}{z}"
                expected[key] = expected.get(key, 0) + prob / 4
    for key in expected:
        if distribution.get(key, 0) != pytest.approx(expected[key], abs=2e-13):
            pytest.fail("Unexpected result.")
    # A direct register guard has LSB-first equality semantics as in Qiskit.
    direct = (
        "OPENQASM 3; qubit[3] q; bit[2] c; h q[0]; h q[1]; "
        f"c[0]=measure q[0]; c[1]=measure q[1]; if(c == {value}) {{ x q[2]; }}"
    )
    ir = convert(
        direct, source="openqasm3", target="ir", source_options={"parser": "builtin"}
    ).value
    expected = (
        Circuit(3)
        .h(0)
        .h(1)
        .measure(0, 0)
        .measure(1, 1)
        .if_else(ClassicalCondition((0, 1), value), Circuit(3).x(2))
    )
    if not arrays_close(density_matrix(ir), density_matrix(expected), atol=1e-13):
        pytest.fail("Numerical results differ.")


def test_nested_bare_bit_empty_else_phase_only_and_later_global_wires():
    source = """OPENQASM 3.0;
    qubit q; bit c;
    h q; c = measure q;
    if (c) {
      if(c == false) {} else { gphase(0.3); x q; }
    } else {}
    qubit later; bit after;
    after = measure later;
    """
    ir = convert(
        source, source="openqasm3", target="ir", source_options={"parser": "builtin"}
    ).value
    if (ir.num_qubits, ir.num_clbits) != (2, 2):
        pytest.fail("Unexpected result.")
    if not arrays_close(density_matrix(ir), np.diag([1, 0, 0, 0]), atol=1e-13):
        pytest.fail("Numerical results differ.")
    for _, op in ir.walk_operations():
        if not (all(b.num_qubits == 2 and b.num_clbits == 2 for b in op.blocks)):
            pytest.fail("Unexpected result.")


def test_compact_guards_preserve_sparse_bit_order_and_atomic_writes_with_native_parser():
    from openqml.adapters.openqasm import from_openqasm, to_openqasm

    circuit = (
        Circuit(3)
        .h(0)
        .h(1)
        .measure(0, 2)
        .measure(1, 0)
        .if_else(
            ClassicalCondition((2, 0), 2),
            Circuit(3).x(0).measure(0, 2).y(2),
            Circuit(3).h(2),
        )
    )
    text = to_openqasm(circuit)
    if "c[{2, 0}] == 2" not in text:
        pytest.fail("Unexpected result.")
    if text.count("h q[2]") != 1:
        pytest.fail("Unexpected result.")
    if not arrays_close(density_matrix(from_openqasm(text)), density_matrix(circuit)):
        pytest.fail("Numerical results differ.")
    qasm3 = pytest.importorskip("qiskit.qasm3")
    from openqml.adapters.qiskit import from_qiskit

    if not arrays_close(
        density_matrix(from_qiskit(qasm3.loads(text))), density_matrix(circuit), atol=2e-14
    ):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize(
    "guard,code",
    [
        ("c &&", "SYNTAX"),
        ("(c && c", "SYNTAX"),
        ("c) && c", "UNSUPPORTED_STATEMENT"),
    ],
)
def test_composite_guard_rejects_malformed_grouping(guard, code):
    from openqml.adapters.openqasm import from_openqasm

    with pytest.raises(ConversionError, match=code):
        from_openqasm(f"OPENQASM 3; qubit q; bit c; if ({guard}) {{ x q; }}")


def test_consistent_nested_guard_terms_merge_before_branch_import():
    from openqml.adapters.openqasm import from_openqasm

    ir = from_openqasm(
        "OPENQASM 3; qubit q; bit[3] c; "
        "if (((c[2] == false) && (c[0] == true)) && c[0] == true) { x q; }"
    )
    if ir.operations[0].condition != ClassicalCondition((2, 0), 2):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "tail,code",
    [
        ("if(c) { x q;", "SYNTAX"),
        ("if(c) { x q }", "SYNTAX"),
        ("} else {}", "SYNTAX"),
        ("if(c) { bit local; }", "BLOCK_DECLARATION"),
        ("if(c) {} else { qubit local; }", "BLOCK_DECLARATION"),
    ],
)
def test_conditional_syntax_errors_have_structured_diagnostics(tail, code):
    with pytest.raises(ConversionError, match=code):
        convert(
            "OPENQASM 3; qubit q; bit c; " + tail,
            source="openqasm3",
            target="ir",
            source_options={"parser": "builtin"},
        )


def test_qasm_boolean_guards_and_typed_storage():
    from openqml import sample
    from openqml.adapters.openqasm import from_openqasm

    circuit = from_openqasm(
        "OPENQASM 3; qubit q; bit[2] c; bit[2] d; uint[8] u; int[8] i = -1; "
        'c = "10"; d = c; u = uint[8](d); '
        "if ((false) || (u == 0x2)) { if ((true) && c == 4) { x q; } } "
        "if ((c == 0) && (c == 1)) { x q; } "
        "if (i < 0) { x q; } c[0] = measure q;"
    )
    if sample(circuit, 3, classical_bits=(0, 1, 2, 3)) != {"1101": 3}:
        pytest.fail("Unexpected result.")


def test_global_budget_counts_empty_decisions_phases_and_nested_gates():
    prefix = "OPENQASM 3; qubit q; bit c; "
    cases = [("if(c) {} if(c) {}", 1), ("if(c) { x q; }", 1), ("gphase(.1); gphase(.2);", 1)]
    for code, limit in cases:
        with pytest.raises(ConversionError, match="OPERATION_LIMIT"):
            convert(
                prefix + code,
                source="openqasm3",
                target="ir",
                source_options={"parser": "builtin", "max_operations": limit},
            )
    with pytest.raises(ConversionError, match="CONTROL_DEPTH_LIMIT"):
        convert(
            prefix + "if(c) { if(c) {} }",
            source="openqasm3",
            target="ir",
            source_options={"parser": "builtin", "max_depth": 1},
        )


def test_original_lines_survive_multiline_comments_and_blocks_without_sdk_import():
    source = "OPENQASM 3;\nqubit q; bit c;\n/* a\nb */\nif(c) {\nunknown q;\n}\n"
    with pytest.raises(ConversionError) as error:
        convert(source, source="openqasm3", target="ir", source_options={"parser": "builtin"})
    if error.value.diagnostics[0].location != "line 6":
        pytest.fail("Unexpected result.")
    script = """import sys
from openqml import convert
source='OPENQASM 3; qubit q; bit c; h q; c=measure q; if(c) { gphase(.3); x q; }'
result=convert(source,source='openqasm3',target='ir',source_options={'parser':'builtin'})
if not (result.value.has_measurements):
    raise RuntimeError("Unexpected result.")
if any(name in sys.modules for name in ['qiskit','cirq','pennylane','torch','jax']):
    raise RuntimeError("Unexpected result.")
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("selector,expected", [(0, "01"), (1, "10"), (2, "01"), (3, "11")])
def test_nested_switch_evaluates_one_arm_and_exits_nearest_loop(selector, expected):
    import openqml as oq

    src = f"""OPENQASM 3.1; include "stdgates.inc";
    qubit[2] q; bit[2] selector; bit[2] out; uint[2] i=0;
    selector={selector};
    while(i<2) {{
        i+=1;
        switch(selector) {{
            case 0,2 {{ selector=1; continue; }}
            case 1 {{ switch(i) {{ case 1 {{ x q[0]; }} default {{ x q[1]; }} }} break; }}
            default {{ x q[0]; x q[1]; break; }}
        }}
        x q[0];
    }}
    out=measure q;"""
    plan = oq.plan_conversion(src, target="openqasm3")
    restored = oq.convert(plan.export().value, target="ir").value
    if oq.sample(restored, shots=23, classical_bits=(2, 3)) != {expected: 23}:
        pytest.fail("Unexpected result.")
    if not (plan.verify().matched):
        pytest.fail("Unexpected result.")


def test_measurement_selects_correlated_quantum_and_classical_addresses():
    import openqml as oq

    source = """OPENQASM 3.0; include "stdgates.inc";
    qubit a; qubit[2] q; bit address; bit[2] record;
    h a; address=measure a; x q[uint(address)]; record[uint(address)]=measure q[uint(address)];"""
    plan = oq.plan_conversion(source, target="openqasm3")
    counts = oq.sample(plan.circuit, shots=512, seed=42)
    if not (set(counts) == {"010", "101"} and sum(counts.values()) == 512):
        pytest.fail("Unexpected result.")
    if not (plan.verify().matched):
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError, match="INVALID_OPERATION"):
        convert(
            source.replace("x q[uint(address)]", "cx q[uint(address)], q[uint(address)]"),
            target="ir",
        )


def test_computed_addresses_follow_the_same_bits_through_a_loop_and_measurement():
    source = """OPENQASM 3; include "stdgates.inc";
    qubit[3] q; bit[3] out; bit ready;
    uint[2] i=0; uint[2] count=2;
    ready=true;
    while ((i < count && ready) || i == 0) {
        x q[i + 1];
        out[i ^ 1]=measure q[i + 1];
        i += 1;
    }
    if (!(out[0] && out[1])) { x q[0]; }
    out[2]=measure q[0];"""
    ir = convert(source, source="openqasm3", target="ir").value
    restored = convert(ir.to_json(), source="json", target="ir").value
    if sample(restored, shots=12, classical_bits=(0, 1, 2)) != {"110": 12}:
        pytest.fail("Unexpected result.")
    if density_matrix(restored).diagonal().real.argmax() != 3:
        pytest.fail("Unexpected result.")


def test_guarded_index_checks_follow_short_circuit_and_preserve_invalid_feedback():
    source = """OPENQASM 3; include "stdgates.inc";
    qubit q; bit[3] data; uint[2] idx=2;
    data[2]=1;
    if (idx < 3 && data[idx]) { x q; }
    data[0]=measure q;"""
    for initial, expected in ((2, "1"), (3, "0")):
        ir = convert(source.replace("idx=2", f"idx={initial}"), target="ir").value
        if sample(ir, shots=3, classical_bits=(0,)) != {expected: 3}:
            pytest.fail("Unexpected result.")
    invalid = source.replace("idx=2", "idx=3").replace("idx < 3 && ", "")
    with pytest.raises(ValidationError, match="CLASSICAL_INDEX_RANGE"):
        sample(convert(invalid, target="ir").value, shots=3)
    invalid = source.replace("x q;", "x q[idx ^ 1];")
    with pytest.raises(ValidationError, match="CLASSICAL_INDEX_RANGE"):
        sample(convert(invalid, target="ir").value, shots=3)


@pytest.mark.parametrize("divisor,expected", [(0, "0"), (2, "1"), (3, "0")])
def test_unsigned_division_in_a_guard_is_proven_safe_only_where_evaluated(divisor, expected):
    source = f"""OPENQASM 3; include "stdgates.inc";
    qubit q; bit out; uint[3] a=6; uint[3] b={divisor};
    if (b != 0 && a / b == 3) {{ x q; }}
    out=measure q;"""
    if sample(convert(source, target="ir").value, shots=3, classical_bits=(0,)) != {expected: 3}:
        pytest.fail("Unexpected result.")
    with pytest.raises(ConversionError, match="CLASSICAL_DIVISOR_DOMAIN"):
        convert(source.replace("b != 0 && ", ""), target="ir")


def test_computed_address_can_use_a_wide_counter_with_a_proven_bound():
    source = """OPENQASM 3; include "stdgates.inc";
    qubit[3] q; bit[3] out; uint[64] i=0;
    while (i < 2) { x q[i + 1]; i += 1; }
    out=measure q;"""
    ir = convert(source, target="ir", max_depth=8).value
    if not (all(op.name != "index_error" for _, op in ir.walk_operations())):
        pytest.fail("Unexpected result.")
    text = convert(ir, target="openqasm3").value
    if sample(convert(text, target="ir").value, shots=3, classical_bits=(0, 1, 2)) != {"011": 3}:
        pytest.fail("Unexpected result.")


def test_index_guard_expires_after_writes_and_loop_back_edges():
    import openqml as oq

    header = 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] out; uint[2] i=0; '
    good = header + "while(i<2){x q[i]; i=i+1;} out=measure q;"
    plan = oq.plan_conversion(good, target="json", optimize=True)
    restored = convert(plan.export().value, source="json", target="ir").value
    if oq.sample(restored, shots=19, classical_bits=(0, 1)) != {"11": 19}:
        pytest.fail("Unexpected result.")
    if not (plan.verify().matched):
        pytest.fail("Unexpected result.")
    for body in ("while(i<2){i+=1; x q[i];}", "if(i<2){while(true){x q[i]; i+=1;}}"):
        checked = convert(header + body, target="ir", source_options={"parser": "builtin"}).value
        if checked.to_dict()["version"] != 7:
            pytest.fail("Unexpected result.")
        with pytest.raises(oq.ValidationError, match="CLASSICAL_INDEX_RANGE"):
            oq.sample(checked, shots=8)
    for options in ({"max_depth": 1}, {"max_operations": 4}):
        with pytest.raises(ConversionError, match="LIMIT|DEPTH"):
            convert(good, target="ir", **options)


def test_64_bit_unsigned_counter_wraps_and_drives_qubit_index():
    import openqml as oq

    src = """OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] out;
    uint[64] i=18446744073709551615; i+=1;
    while(i<2){x q[i]; i+=1;} i-=2; if(i==0){x q[0];} out=measure q;"""
    circuit = convert(src, target="ir", max_depth=8).value
    if not (sum(1 for _ in circuit.walk_operations()) < 1000):
        pytest.fail("Unexpected result.")
    if oq.sample(circuit, shots=12, classical_bits=(0, 1)) != {"01": 12}:
        pytest.fail("Unexpected result.")


def test_wide_dynamic_address_checks_high_bits_without_enumerating_them():
    import openqml as oq

    source = "OPENQASM 3; qubit[3] q; bit[3] out; uint[64] i=2; x q[i]; out=measure q;"
    plan = oq.plan_conversion(source, target="json", max_depth=6)
    restored = Circuit.from_json(plan.export().value)
    if oq.sample(restored, shots=12, classical_bits=(0, 1, 2)) != {"001": 12}:
        pytest.fail("Unexpected result.")
    unsafe = oq.convert(source.replace("i=2", "i=1099511627778"), target="ir").value
    with pytest.raises(oq.ValidationError, match="CLASSICAL_INDEX_RANGE"):
        oq.density_matrix(unsafe)
    if "RUNTIME_INDEX_CHECK_UNSUPPORTED" not in {
        d.code for d in oq.plan_conversion(unsafe, target="openqasm3").diagnostics
    }:
        pytest.fail("Unexpected result.")
    if not (oq.plan_conversion(unsafe, target="json").verify().matched):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("arms", ["case 0 {} case 0 {}", "default {} default {}", "x q;"])
def test_switch_rejects_duplicate_or_invalid_arms(arms):
    with pytest.raises(ConversionError, match="CLASSICAL_SWITCH_LABEL|SYNTAX"):
        convert(
            "OPENQASM 3.1; qubit q; bit c; switch(c){" + arms + "}",
            target="ir",
            source_options={"parser": "builtin"},
        )


@pytest.mark.parametrize(
    "clause,expected",
    [
        ("(" * 1200 + "!c" + ")" * 1200, "0"),
        ("(" * 1200 + "c" + ")" * 1200, "1"),
        (" && ".join(["c"] * 4100), "1"),
    ],
)
def test_classical_expressions_use_work_budget_not_fixed_syntax_ceiling(clause, expected):
    source = "OPENQASM 3; qubit q; bit c; c = 1; if (" + clause + ") {x q;} c=measure q;"
    circuit = convert(source, target="ir", source_options={"parser": "builtin"}).value
    if sample(circuit, 5) != {expected: 5}:
        pytest.fail("Conditional computation changed.")


def test_nested_custom_includes_use_source_budget_and_explicit_depth(tmp_path):
    from openqml.interop._qasm import expand_includes

    for i in range(150):
        text = f'include "f{i + 1}.inc";' if i < 149 else "x q;"
        (tmp_path / f"f{i}.inc").write_text(text, encoding="utf-8")
    source = 'OPENQASM 3; qubit q; include "f0.inc";'
    if "x q;" not in expand_includes(source, (tmp_path,), 3, 100_000, None):
        pytest.fail("Nested include contents lost.")
    with pytest.raises(ConversionError, match="INCLUDE_DEPTH_LIMIT"):
        expand_includes(source, (tmp_path,), 3, 100_000, 16)
    (tmp_path / "f149.inc").write_text('include "f0.inc";', encoding="utf-8")
    with pytest.raises(ConversionError, match="INCLUDE_CYCLE"):
        expand_includes(source, (tmp_path,), 3, 100_000, None)
