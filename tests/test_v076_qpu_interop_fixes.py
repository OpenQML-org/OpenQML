"""Regression tests for v0.76.2 QPU, Error Mitigation, Dynamic QASM 3 & Hardware Interop fixes."""

from __future__ import annotations

import numpy as np
import pytest

from openqml.errors import ConversionError, ValidationError
from openqml.interop.dynamic_lowering import (
    DynamicControlFlowLowerer,
    DynamicOp,
    DynamicProgramIR,
    IfElseBlock,
)
from openqml.interop.providers import CirqDensityBackend
from openqml.interop.pulse_lowering import HardwareTopology, PulseLoweringCompiler
from openqml.interop.qasm31 import GateModifier, GateModifierLowerer
from openqml.ir.core import Circuit, ClassicalCondition
from openqml.ir.observables import PauliString
from openqml.runtime.backends import ExecutionOptions
from openqml.sim.dense import expectation as exact_expectation
from openqml.sim.dense import statevector
from openqml.sim.error_mitigation import (
    NoisyDensityExecutor,
    fold_circuit_unitary,
    mitigate_cdr,
    mitigate_zne,
)

# ---------------------------------------------------------------------------
# 1. fold_circuit_unitary & mitigate_cdr reject reset / control flow
# ---------------------------------------------------------------------------


def test_fold_circuit_unitary_rejects_reset_and_control_flow() -> None:
    c_reset = Circuit(1).x(0).reset(0)
    with pytest.raises(ValidationError, match="reset"):
        fold_circuit_unitary(c_reset, 3.0)

    c_ctrl = (
        Circuit(2, num_clbits=1)
        .h(0)
        .measure(0, 0)
        .if_else(ClassicalCondition((0,), 1), Circuit(2, num_clbits=1).x(1))
    )
    with pytest.raises(ValidationError, match="control flow|classical"):
        fold_circuit_unitary(c_ctrl, 3.0)

    c_store = Circuit(1, num_clbits=1).x(0).classical_set(0, 1)
    with pytest.raises(ValidationError, match="control flow|classical"):
        fold_circuit_unitary(c_store, 3.0)


def test_mitigate_cdr_rejects_reset_and_control_flow() -> None:
    executor = NoisyDensityExecutor(single_qubit_error=0.01, two_qubit_error=0.02, seed=42)
    c_reset = Circuit(2).x(0).reset(0).ry(0.4, 0).cx(0, 1).ry(0.5, 1)
    with pytest.raises(ValidationError, match="reset"):
        mitigate_cdr(c_reset, PauliString("ZI"), executor, seed=42)

    c_store = Circuit(2, num_clbits=1).ry(0.4, 0).cx(0, 1).classical_set(0, 1)
    with pytest.raises(ValidationError, match="control flow|classical"):
        mitigate_cdr(c_store, PauliString("ZI"), executor, seed=42)


# ---------------------------------------------------------------------------
# 2. DynamicControlFlowLowerer.lower_to_openqasm3 emits boolean bit conditions
# ---------------------------------------------------------------------------


def test_lower_to_openqasm3_emits_boolean_conditions_and_parses_in_qiskit() -> None:
    ir = DynamicProgramIR(
        num_qubits=2,
        num_clbits=2,
        operations=(
            DynamicOp("h", (0,)),
            DynamicOp("measure", (0,), clbits=(0,)),
            IfElseBlock(
                clbit=0,
                value=1,
                then_ops=(DynamicOp("x", (1,)),),
                else_ops=(DynamicOp("z", (1,)),),
            ),
            IfElseBlock(
                clbit=0,
                value=0,
                then_ops=(DynamicOp("y", (1,)),),
                else_ops=(),
            ),
            DynamicOp("measure", (1,), clbits=(1,)),
        ),
    )
    lowerer = DynamicControlFlowLowerer()
    qasm_str = lowerer.lower_to_openqasm3(ir)
    assert "if (c[0] == true) {" in qasm_str
    assert "if (c[0] == false) {" in qasm_str
    assert "if (c[0] == 1)" not in qasm_str
    assert "if (c[0] == 0)" not in qasm_str

    # Round-trip through OpenQML's own parser
    ir_rt = lowerer.parse_openqasm3(qasm_str)
    assert len(ir_rt.operations) == len(ir.operations)

    # Verify compatibility with Qiskit's official OpenQASM 3 importer
    qasm3 = pytest.importorskip("qiskit.qasm3")
    qc = qasm3.loads(qasm_str)
    assert qc.num_qubits == 2
    assert qc.num_clbits == 2


# ---------------------------------------------------------------------------
# 3. mitigate_zne 1-gate circuit rounding & consistent sampling_overhead
# ---------------------------------------------------------------------------


def test_fold_circuit_unitary_half_up_rounding_and_1gate_zne() -> None:
    c1 = Circuit(1).ry(0.7, 0)
    # d=1, scale_factor=2.0 -> d*(2-1)/2 = 0.5 -> floor(0.5 + 0.5) = 1 -> eff_scale=3.0
    _, eff2 = fold_circuit_unitary(c1, 2.0)
    assert eff2 == pytest.approx(3.0)

    executor = NoisyDensityExecutor(single_qubit_error=0.02, two_qubit_error=0.02, seed=42)
    exact_val = float(exact_expectation(c1, PauliString("Z")))

    for ext in ("richardson", "linear", "exponential"):
        res = mitigate_zne(c1, PauliString("Z"), executor, extrapolator=ext)
        assert res.diagnostics["effective_scales"] == (1.0, 3.0, 5.0)
        assert abs(res.value - exact_val) < abs(res.unmitigated_value - exact_val)
        assert res.sampling_overhead >= 1.0

    # Explicitly duplicated requested scale_factors still rejected by Richardson
    with pytest.raises(ValidationError, match="distinct"):
        mitigate_zne(
            c1,
            PauliString("Z"),
            executor,
            scale_factors=(1.0, 1.0, 3.0),
            extrapolator="richardson",
        )


def test_mitigate_zne_consistent_sampling_overhead_across_extrapolators() -> None:
    c2 = Circuit(2).ry(0.7, 0).cx(0, 1)
    executor = NoisyDensityExecutor(single_qubit_error=0.02, two_qubit_error=0.02, seed=42)

    # For 2 points (1.0, 3.0), linear and Richardson weights are identical: [1.5, -0.5]
    # Squared L1 norm = (|1.5| + |-0.5|)^2 = 4.0
    r_lin2 = mitigate_zne(
        c2, PauliString("ZZ"), executor, scale_factors=(1.0, 3.0), extrapolator="linear"
    )
    r_exp2 = mitigate_zne(
        c2, PauliString("ZZ"), executor, scale_factors=(1.0, 3.0), extrapolator="exponential"
    )
    r_ric2 = mitigate_zne(
        c2, PauliString("ZZ"), executor, scale_factors=(1.0, 3.0), extrapolator="richardson"
    )
    assert r_lin2.sampling_overhead == pytest.approx(4.0)
    assert r_exp2.sampling_overhead == pytest.approx(4.0)
    assert r_ric2.sampling_overhead == pytest.approx(4.0)

    # For 3 points (1.0, 2.0, 3.0), Richardson weights are [3, -3, 1] -> (3+3+1)^2 = 49.0
    r_ric3 = mitigate_zne(
        c2, PauliString("ZZ"), executor, scale_factors=(1.0, 2.0, 3.0), extrapolator="richardson"
    )
    assert r_ric3.sampling_overhead == pytest.approx(49.0)


# ---------------------------------------------------------------------------
# 4. GateModifierLowerer.lower_circuit handles 1Q and 2Q barriers cleanly
# ---------------------------------------------------------------------------


def test_qasm31_gate_modifier_lowerer_preserves_barriers_without_spurious_cx() -> None:
    lowerer = GateModifierLowerer()

    # 2Q barrier should not crash and should produce identical statevector
    c2_no_bar = Circuit(2).h(0).cx(0, 1)
    c2_bar = Circuit(2).h(0).barrier(0, 1).cx(0, 1)
    out2_no = lowerer.lower_circuit(
        c2_no_bar, modifiers=[GateModifier("ctrl", 1)], control_wires=[2]
    )
    out2_bar = lowerer.lower_circuit(c2_bar, modifiers=[GateModifier("ctrl", 1)], control_wires=[2])
    assert any(op.name == "barrier" and op.qubits == (2, 0, 1) for op in out2_bar.operations)
    assert sum(1 for op in out2_bar.operations if op.name == "cx") == sum(
        1 for op in out2_no.operations if op.name == "cx"
    )
    prep = Circuit(3).ry(0.6, 0).ry(0.8, 1).ry(1.1, 2)
    sv_no = np.asarray(statevector(prep.compose(out2_no)), dtype=np.complex128)
    sv_bar = np.asarray(statevector(prep.compose(out2_bar)), dtype=np.complex128)
    assert float(abs(np.vdot(sv_no, sv_bar)) ** 2) == pytest.approx(1.0, abs=1e-12)

    # 1Q barrier should not emit spurious CX gates
    c1_no_bar = Circuit(1).h(0)
    c1_bar = Circuit(1).h(0).barrier(0)
    out1_no = lowerer.lower_circuit(
        c1_no_bar, modifiers=[GateModifier("ctrl", 1)], control_wires=[1]
    )
    out1_bar = lowerer.lower_circuit(c1_bar, modifiers=[GateModifier("ctrl", 1)], control_wires=[1])
    assert sum(1 for op in out1_bar.operations if op.name == "cx") == sum(
        1 for op in out1_no.operations if op.name == "cx"
    )
    assert out1_bar.operations[-1].name == "barrier"
    assert out1_bar.operations[-1].qubits == (1, 0)


# ---------------------------------------------------------------------------
# 5. CirqDensityBackend.sample_batch raises ConversionError on classical_set
# ---------------------------------------------------------------------------


def test_cirq_density_backend_classical_set_raises_conversion_error() -> None:
    pytest.importorskip("cirq")
    backend = CirqDensityBackend()
    c_store = Circuit(2, num_clbits=2).x(0).measure(0, 0).classical_set(1, 1)
    with pytest.raises(ConversionError) as exc_info:
        backend.sample_batch([c_store], shots=64, options=ExecutionOptions(seed=42))
    assert "CLASSICAL_STORE_UNSUPPORTED" in str(exc_info.value)

    # Partial measurement without classical_set still works cleanly
    c_partial = Circuit(2, num_clbits=2).x(0).measure(0, 0)
    counts = backend.sample_batch([c_partial], shots=32, options=ExecutionOptions(seed=42))
    assert counts == [{"10": 32}]


# ---------------------------------------------------------------------------
# 6. PulseLoweringCompiler supports crx, cry, crz, cp, ch with exact unitaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("basis", ["ibm_ecr", "cz_native"])
@pytest.mark.parametrize(
    ("name", "circuit"),
    [
        ("crx", Circuit(2).ry(0.4, 0).rx(0.7, 1).crx(0.83, 0, 1)),
        ("cry", Circuit(2).ry(0.4, 0).rx(0.7, 1).cry(-0.61, 0, 1)),
        ("crz", Circuit(2).ry(0.4, 0).rx(0.7, 1).crz(1.13, 0, 1)),
        ("cp", Circuit(2).ry(0.4, 0).rx(0.7, 1).cp(0.95, 0, 1)),
        ("ch", Circuit(2).ry(0.4, 0).rx(0.7, 1).ch(0, 1)),
    ],
)
def test_pulse_lowering_2q_controlled_gates_exact_equivalence(
    basis: str, name: str, circuit: Circuit
) -> None:
    topo = HardwareTopology.heavy_hex(5)
    compiler = PulseLoweringCompiler(topo, native_basis=basis)
    report = compiler.compile(circuit)
    lc = report.compiled_circuit
    fl = report.final_layout

    assert report.schedule.total_duration_ns > 0.0
    for word in ("ZI", "IZ", "XI", "YI", "ZZ", "XX", "XY", "XZ"):
        e_ref = float(exact_expectation(circuit, PauliString(word)))
        mapped = ["I"] * lc.num_qubits
        for lq, ch in enumerate(word):
            if ch != "I":
                mapped[fl[lq]] = ch
        e_low = float(exact_expectation(lc, PauliString("".join(mapped))))
        assert abs(e_ref - e_low) < 1e-10, f"{basis}/{name}/{word}: {e_ref} vs {e_low}"


def test_pennylane_nested_conditional_and_max_depth() -> None:
    qml = pytest.importorskip("pennylane")
    from openqml.interop.adapters.pennylane import from_pennylane

    with qml.queuing.AnnotatedQueue() as q:
        m0 = qml.measure(0)
        m1 = qml.measure(1)
        qml.cond(m0, lambda: qml.cond(m1, qml.PauliX)(2))()
    circ = from_pennylane(qml.tape.QuantumScript.from_queue(q))
    assert circ.num_clbits == 2
    outer = circ.operations[-1]
    assert outer.name == "if_else"
    assert outer.blocks[0].num_clbits == 2
    assert outer.blocks[0].operations[0].name == "if_else"
    assert outer.blocks[0].operations[0].blocks[0].num_clbits == 2

    with qml.queuing.AnnotatedQueue() as q2:
        m0 = qml.measure(0)
        qml.cond(m0, qml.PauliX)(1)
    with pytest.raises(ConversionError) as exc_info:
        from_pennylane(qml.tape.QuantumScript.from_queue(q2), max_depth=0)
    assert any(d.code == "EXPANSION_LIMIT" for d in exc_info.value.diagnostics)

    # Nested conditional bodies must count against global max_operations budget
    with qml.queuing.AnnotatedQueue() as q3:
        m0, m1 = qml.measure(0), qml.measure(1)
        for i in range(4):
            qml.cond(m0 if i % 2 == 0 else m1, qml.Rot)(0.1, 0.2, 0.3, wires=2)
    with pytest.raises(ConversionError) as exc_info:
        from_pennylane(qml.tape.QuantumScript.from_queue(q3), max_operations=8)
    assert any(d.code == "EXPANSION_LIMIT" for d in exc_info.value.diagnostics)


def test_qasm_roundtrip_wraps_unexpected_errors_as_conversion_error() -> None:
    from unittest.mock import patch

    from openqml.interop import qasm_roundtrip as qr

    c = Circuit(1).h(0)
    with patch("openqml.interop.conversion.convert", side_effect=RuntimeError("export boom")):
        with pytest.raises(ConversionError) as exc_info:
            qr.canonicalize_circuit(c, basis=("rz", "sx", "x", "cx"))
        assert exc_info.value.diagnostics[0].code == "CANONICAL_QASM3_EXPORT_ERROR"

    with patch.object(qr.UniversalConverter, "from_ir", side_effect=RuntimeError("rt boom")):
        with pytest.raises(ConversionError) as exc_info:
            qr.verify_cross_framework_roundtrip(
                c, basis=("rz", "sx", "x", "cx"), dialects=("qiskit",)
            )
        assert exc_info.value.diagnostics[0].code == "ROUNDTRIP_CONVERSION_ERROR"


def test_export_qir_required_num_results_includes_unmeasured_if_else_reads() -> None:
    from openqml.interop.qir import export_qir
    from openqml.ir import ClassicalCondition

    c = Circuit(1, num_clbits=2).if_else(
        ClassicalCondition((1,), 0),
        Circuit(1, num_clbits=2).x(0),
    )
    ir_text = export_qir(c, profile="adaptive")
    assert '"required_num_results"="2"' in ir_text


@pytest.mark.parametrize("exponent", [1.0, -0.5])
def test_control_modifiers_arbitrary_local_unitary(exponent):
    from openqml.interop.gate_synthesis import circuit_to_unitary
    from openqml.ir.core import Operation

    rng = np.random.default_rng(517)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    basis = np.linalg.qr(z)[0]
    phases = np.array([-0.7, 1.2, -0.3, 0.5])
    matrix = (basis * np.exp(1j * phases)) @ basis.conj().T
    powered = (basis * np.exp(1j * exponent * phases)) @ basis.conj().T
    op = Operation("unitary", (3, 0), matrix=matrix)
    mods = [GateModifier("ctrl"), GateModifier("negctrl"), GateModifier("pow", exponent)]
    lowerer = GateModifierLowerer()
    lowered_ops = lowerer.lower_operation(op, mods, control_wires=(2, 1))
    lowered = lowerer.lower_circuit(
        Circuit(4, operations=(op,), global_phase=0.2), mods, control_wires=(2, 1)
    )
    idx = [2 + (a << 0) + (b << 3) for a in (0, 1) for b in (0, 1)]
    expected = np.eye(16, dtype=complex)
    expected[np.ix_(idx, idx)] = powered
    np.testing.assert_allclose(
        circuit_to_unitary(Circuit(4, operations=tuple(lowered_ops))), expected, atol=1e-11
    )
    expected[np.ix_(idx, idx)] *= np.exp(0.2j * exponent)
    np.testing.assert_allclose(circuit_to_unitary(lowered), expected, atol=1e-11)


def test_uncontrolled_single_gate_modifier_keeps_unitary_phase():
    from openqml.interop.gate_synthesis import circuit_to_unitary
    from openqml.ir.core import Operation

    lowerer = GateModifierLowerer()
    ops = lowerer.lower_operation(Operation("p", (0,), (0.82,)), [GateModifier("inv")])
    np.testing.assert_allclose(
        circuit_to_unitary(Circuit(1, operations=tuple(ops))),
        np.diag([1.0, np.exp(-0.82j)]),
        atol=1e-12,
    )


@pytest.mark.parametrize("gate", ["ccx", "unitary"])
def test_deferred_measurement_general_nested_unitary(gate):
    target = (
        DynamicOp("ccx", (2, 3, 4))
        if gate == "ccx"
        else DynamicOp("unitary", (4, 2), matrix=np.kron([[0, 1], [1, 0]], np.eye(2)))
    )
    program = DynamicProgramIR(
        5,
        3,
        operations=(
            # The unmeasured classical bit begins at zero.
            IfElseBlock(2, 0, (DynamicOp("x", (2,)), DynamicOp("x", (3,)))),
            DynamicOp("h", (0,)),
            DynamicOp("h", (1,)),
            DynamicOp("measure", (0,), clbits=(0,)),
            DynamicOp("measure", (1,), clbits=(1,)),
            IfElseBlock(0, 1, (IfElseBlock(1, 0, (target,)),)),
            DynamicOp("measure", (4,), clbits=(2,)),
        ),
    )
    lowerer = DynamicControlFlowLowerer()
    c, report = lowerer.lower_by_deferred_measurement_with_report(program)
    psi = np.asarray(statevector(c))
    wires = report.metadata["clbit_wires"]
    probs = {}
    for index, probability in enumerate(np.abs(psi) ** 2):
        bits = "".join(str((index >> (c.num_qubits - 1 - wires[j])) & 1) for j in range(3))
        probs[bits] = probs.get(bits, 0.0) + probability
    expected = {"000": 0.25, "010": 0.25, "101": 0.25, "110": 0.25}
    np.testing.assert_allclose(
        [probs[bits] for bits in expected], list(expected.values()), atol=1e-12
    )
    assert sum(prob for bits, prob in probs.items() if bits not in expected) < 1e-12
    counts, _ = lowerer.simulate_dynamic(program, shots=600, seed=125)
    assert set(counts) == set(expected)
    np.testing.assert_allclose(
        [counts[bits] / 600 for bits in expected], list(expected.values()), atol=0.08
    )


def test_dynamic_matrix_payload_is_validated_and_owned():
    with pytest.raises(ValidationError, match="not unitary"):
        DynamicOp("unitary", (0,), matrix=2 * np.eye(2))
    with pytest.raises(ValidationError, match="matrix"):
        DynamicOp("unitary", (0,))
    with pytest.raises(ValidationError, match="matrix payload"):
        DynamicOp("h", (0,), matrix=np.eye(2))
    matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    op = DynamicOp("unitary", (0,), matrix=matrix)
    matrix[:] = 0
    np.testing.assert_array_equal(op.matrix, [[0, 1], [1, 0]])


def test_controlled_matrix_and_dynamic_statevector_memory_guard():
    from openqml.compute.kernel import ComputePolicy, compute_context
    from openqml.errors import ResourceError
    from openqml.ir.core import Operation

    with compute_context(policy=ComputePolicy(max_memory_mb=0.01)):
        with pytest.raises(ResourceError, match="Controlled local gate matrix"):
            GateModifierLowerer().lower_operation(
                Operation("swap", (0, 1)),
                [GateModifier("ctrl", num_controls=4)],
                control_wires=(2, 3, 4, 5),
            )
        with pytest.raises(ResourceError, match="Dynamic statevector"):
            DynamicControlFlowLowerer().simulate_dynamic(DynamicProgramIR(30, 0), shots=1)
