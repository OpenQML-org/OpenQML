"""Round-9 regression tests for QPU hybrid bridge, pulse lowering, MLIR & QIR fixes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ConversionError
from openqml.interop.hybrid_bridge import UniversalHybridBridge
from openqml.interop.mlir_bridge import lower_to_ssa, ssa_to_openqasm3
from openqml.interop.pulse_lowering import HardwareTopology, PulseLoweringCompiler
from openqml.interop.qir import export_qir
from openqml.ir.core import Circuit, Operation
from openqml.ir.observables import PauliString
from openqml.ir.parameters import Expression, Parameter, expression
from openqml.sim.dense import expectation as exact_expectation

# ---------------------------------------------------------------------------
# BUG-1: transpile_for_target() returns valid OpenQASM 3 string, not repr
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target", [{"rz", "sx", "x", "cz"}, {"rx", "ry", "rz", "cz"}, {"rx", "ry", "rz", "cx"}]
)
def test_bug1_transpile_for_target_returns_valid_qasm3_string(target: set[str]) -> None:
    qasm3_mod = pytest.importorskip("qiskit.qasm3")

    theta = Parameter("theta")
    phi = Parameter("phi")
    c = Circuit(2).h(0).ry(theta, 0).cx(0, 1).rz(phi, 1)
    bridge = UniversalHybridBridge(c, PauliString("ZZ"), backend="dense")
    p = np.array([0.45, -0.72], dtype=np.float64)

    rep = bridge.transpile_for_target(target, audit_params=p)
    qasm = rep["qasm3"]

    assert isinstance(qasm, str)
    assert "ConversionResult" not in qasm
    assert qasm.lstrip().startswith("OPENQASM 3")
    assert rep["audit_passed"] is True
    assert rep["audit_max_abs_error"] < 1e-12

    # Must parse cleanly with qiskit.qasm3.loads()
    qc = qasm3_mod.loads(qasm)
    assert qc.num_qubits == 2
    assert len(qc.parameters) == 2


# ---------------------------------------------------------------------------
# BUG-2: transpile_for_target() & optimize_circuit() prune canonical "id"
# ---------------------------------------------------------------------------


def test_bug2_transpile_and_optimize_prune_canonical_id_gate() -> None:
    c = Circuit(2).h(0).id(0).h(0).rx(0.4, 1).id(1).rx(-0.4, 1).cx(0, 1).id(0).cx(0, 1)
    bridge = UniversalHybridBridge(c, PauliString("ZI"), backend="dense")

    # transpile_for_target must not fail on "id" and must drop it
    for target in ({"rz", "sx", "x", "cz"}, {"rx", "ry", "rz", "cz"}, {"rx", "ry", "rz", "cx"}):
        tr = bridge.transpile_for_target(target, audit_params=[])
        assert tr["audit_passed"] is True
        assert "id" not in tr["used_gates"]
        assert "i" not in tr["used_gates"]

    # optimize_circuit must prune "id" and allow H·id·H, RX(a)·id·RX(-a), CX·id·CX to cancel
    opt = bridge.optimize_circuit(audit_params=[])
    assert opt["audit_passed"] is True
    assert opt["audit_max_abs_error"] < 1e-12
    assert opt["optimized_gate_count"] == 0
    assert opt["gates_eliminated"] == len(c.operations)


# ---------------------------------------------------------------------------
# BUG-3: optimize_circuit() handles eliminated free parameters cleanly
# ---------------------------------------------------------------------------


def test_bug3_optimize_circuit_eliminated_free_parameters() -> None:
    a = Parameter("a")
    b = Parameter("b")
    c_partial = Circuit(2).rx(a, 0).rx(-a, 0).ry(b, 1).cx(0, 1)
    bridge_partial = UniversalHybridBridge(
        c_partial, PauliString("IZ"), parameters=["a", "b"], backend="dense"
    )

    # Sequence / ndarray audit_params
    opt_seq = bridge_partial.optimize_circuit(audit_params=np.array([0.73, -0.51]))
    assert opt_seq["audit_passed"] is True
    assert opt_seq["audit_max_abs_error"] < 1e-12
    assert opt_seq["optimized_bridge"].free_parameters == ("b",)

    # Mapping audit_params
    opt_map = bridge_partial.optimize_circuit(audit_params={"a": 0.73, "b": -0.51})
    assert opt_map["audit_passed"] is True
    assert opt_map["audit_max_abs_error"] < 1e-12
    assert opt_map["optimized_bridge"].free_parameters == ("b",)

    # Full parameter elimination (0 remaining parameters)
    c_all = Circuit(1).rz(a, 0).rz(-a, 0).h(0)
    bridge_all = UniversalHybridBridge(c_all, PauliString("X"), parameters=["a"], backend="dense")
    opt_all_seq = bridge_all.optimize_circuit(audit_params=[1.23])
    assert opt_all_seq["audit_passed"] is True
    assert opt_all_seq["audit_max_abs_error"] < 1e-12
    assert opt_all_seq["optimized_bridge"].free_parameters == ()

    opt_all_map = bridge_all.optimize_circuit(audit_params={"a": 1.23})
    assert opt_all_map["audit_passed"] is True
    assert opt_all_map["optimized_bridge"].free_parameters == ()


# ---------------------------------------------------------------------------
# BUG-4: lower_to_ssa() preserves parameter-free composite global_phase
# ---------------------------------------------------------------------------


def test_bug4_lower_to_ssa_preserves_composite_parameter_free_global_phase() -> None:
    gp_expr = Expression(op="sin", args=(expression(0.5),))
    assert not gp_expr.parameters
    assert gp_expr.constant == 0.0  # composite expression has constant == 0.0
    assert abs(float(gp_expr.evaluate({})) - math.sin(0.5)) < 1e-15

    c = Circuit(1, operations=(Operation("h", (0,)),), global_phase=gp_expr)
    graph = lower_to_ssa(c)
    gp_nodes = [n for n in graph.nodes if n.op == "q_global_phase"]
    assert len(gp_nodes) == 1

    qasm = ssa_to_openqasm3(graph)
    assert "gphase(" in qasm

    # Zero-valued composite expression should NOT emit q_global_phase
    gp_zero = Expression(op="sin", args=(expression(0.0),))
    c_zero = Circuit(1, operations=(Operation("h", (0,)),), global_phase=gp_zero)
    graph_zero = lower_to_ssa(c_zero)
    assert not any(n.op == "q_global_phase" for n in graph_zero.nodes)


# ---------------------------------------------------------------------------
# BUG-5: ssa_to_openqasm3() emits standard uppercase U(...) for "u" gate
# ---------------------------------------------------------------------------


def test_bug5_ssa_to_openqasm3_emits_uppercase_U_and_qiskit_parses() -> None:
    qasm3_mod = pytest.importorskip("qiskit.qasm3")
    qinfo = pytest.importorskip("qiskit.quantum_info")

    c_num = Circuit(1, operations=(Operation("u", (0,), (0.7, 1.1, -0.4)),))
    qasm_num = ssa_to_openqasm3(lower_to_ssa(c_num))
    assert "U(" in qasm_num
    assert "\nu(" not in qasm_num

    qc = qasm3_mod.loads(qasm_num)
    u_qk = qinfo.Operator(qc).data
    # Verify exact statevector/expectation parity
    e_oq = float(exact_expectation(c_num, PauliString("Z")))
    psi0 = u_qk[:, 0]
    e_qk = float(np.real(np.vdot(psi0, np.diag([1.0, -1.0]) @ psi0)))
    assert abs(e_oq - e_qk) < 1e-12

    # Parameterized u gate
    a, b, g = Parameter("a"), Parameter("b"), Parameter("g")
    c_par = Circuit(1, operations=(Operation("u", (0,), (a, b, g)),))
    qasm_par = ssa_to_openqasm3(lower_to_ssa(c_par))
    assert "U(a, b, g)" in qasm_par
    qc_par = qasm3_mod.loads(qasm_par)
    assert len(qc_par.parameters) == 3


# ---------------------------------------------------------------------------
# BUG-6: ssa_to_openqasm3() rejects OpenQASM 3.0 reserved keywords & constants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_name",
    [
        "gate",
        "qubit",
        "bit",
        "angle",
        "input",
        "for",
        "if",
        "const",
        "gphase",
        "OPENQASM",
        "pi",
        "tau",
        "euler",
    ],
)
def test_bug6_ssa_to_openqasm3_rejects_reserved_param_names(bad_name: str) -> None:
    p = Parameter(bad_name)
    c = Circuit(1).rx(p, 0)
    graph = lower_to_ssa(c)
    with pytest.raises(ConversionError) as exc_info:
        ssa_to_openqasm3(graph)
    assert "INVALID_PARAM_NAME" in str(exc_info.value)


def test_bug6_ssa_to_openqasm3_allows_valid_param_names() -> None:
    c = Circuit(1).rx(Parameter("theta_0"), 0).ry(Parameter("q"), 0)
    qasm = ssa_to_openqasm3(lower_to_ssa(c))
    assert "input float[64] theta_0;" in qasm
    assert "input float[64] q;" in qasm


# ---------------------------------------------------------------------------
# BUG-7: PulseLoweringCompiler (cz_native) normalizes rx/ry angles & skips 0
# ---------------------------------------------------------------------------


def test_bug7_pulse_lowering_cz_native_normalizes_rx_ry_and_skips_zero() -> None:
    topo = HardwareTopology.linear(3)
    compiler = PulseLoweringCompiler(topo, native_basis="cz_native")

    # Zero and 2*k*pi rotations must emit 0 pulses with duration 0.0 and gate_fidelity 1.0
    for c_id in [
        Circuit(1).rx(0.0, 0),
        Circuit(1).ry(0.0, 0),
        Circuit(1).rx(4.0 * math.pi, 0),
        Circuit(1).ry(-2.0 * math.pi, 0),
    ]:
        rep = compiler.compile(c_id)
        assert len(rep.schedule.instructions) == 0
        assert rep.schedule.total_duration_ns == 0.0
        assert rep.gate_fidelity == 1.0

    # Large angles must wrap into [-pi, pi] so |amp| <= 0.5 and expectations stay exact
    c_large = Circuit(2).rx(10.0 * math.pi + 0.5, 0).ry(-7.0 * math.pi + 0.3, 1).cz(0, 1)
    rep_large = compiler.compile(c_large)
    rx_ry_insts = [i for i in rep_large.schedule.instructions if i.gate_name in {"rx", "ry"}]
    assert len(rx_ry_insts) == 2
    for inst in rx_ry_insts:
        assert abs(inst.params["amp"]) <= 0.5 + 1e-12

    lc = rep_large.compiled_circuit
    fl = rep_large.final_layout
    for word in ("ZI", "IZ", "ZZ", "XI", "YI"):
        e_ref = float(exact_expectation(c_large, PauliString(word)))
        mapped = ["I"] * lc.num_qubits
        for lq, ch in enumerate(word):
            if ch != "I":
                mapped[fl[lq]] = ch
        e_low = float(exact_expectation(lc, PauliString("".join(mapped))))
        assert abs(e_ref - e_low) < 1e-10


# ---------------------------------------------------------------------------
# BUG-8: export_qir() records only actually measured classical bits
# ---------------------------------------------------------------------------


def test_bug8_export_qir_tracks_actually_measured_results() -> None:
    # 1. Unmeasured circuit with pre-allocated clbits -> required_num_results="0", no record_output
    c_unmeas = Circuit(2, num_clbits=2).h(0).cx(0, 1)
    ir_unmeas = export_qir(c_unmeas, profile="base")
    assert '"required_num_results"="0"' in ir_unmeas
    assert "__quantum__rt__tuple_record_output" not in ir_unmeas
    assert "__quantum__rt__result_record_output" not in ir_unmeas

    # 2. Partial measurement: only clbit 0 measured out of 3 clbits
    c_part = Circuit(3, num_clbits=3).h(0).measure(0, 0)
    ir_part = export_qir(c_part, profile="base")
    assert '"required_num_results"="1"' in ir_part
    assert "tuple_record_output(i64 1, i8* null)" in ir_part
    assert "result_record_output(%Result* inttoptr (i64 0 to %Result*), i8* null)" in ir_part
    assert "result_record_output(%Result* inttoptr (i64 1 to %Result*)" not in ir_part
    assert "result_record_output(%Result* inttoptr (i64 2 to %Result*)" not in ir_part

    # 3. Sparse measurement: clbits 0 and 2 measured, clbit 1 unmeasured
    c_sparse = Circuit(3, num_clbits=3).h(0).x(2).measure(0, 0).measure(2, 2)
    ir_sparse = export_qir(c_sparse, profile="base")
    assert '"required_num_results"="3"' in ir_sparse
    assert "tuple_record_output(i64 2, i8* null)" in ir_sparse
    assert "result_record_output(%Result* inttoptr (i64 0 to %Result*), i8* null)" in ir_sparse
    assert "result_record_output(%Result* inttoptr (i64 2 to %Result*), i8* null)" in ir_sparse
    assert "result_record_output(%Result* inttoptr (i64 1 to %Result*)" not in ir_sparse


# ---------------------------------------------------------------------------
# BUG-9: hessian() & batched_value_and_grad() preserve torch.float64 precision
# ---------------------------------------------------------------------------


def test_bug9_hessian_and_batched_value_and_grad_preserve_torch_float64() -> None:
    torch = pytest.importorskip("torch")

    a, b = Parameter("a"), Parameter("b")
    c = Circuit(2).ry(a, 0).rx(b, 1).cx(0, 1).rz(a + 0.5 * b, 1)
    bridge = UniversalHybridBridge(c, PauliString("ZZ"), parameters=["a", "b"], backend="dense")

    # Values with significant digits beyond float32 (~7 decimal digits)
    p_np = np.array([0.123456789012345, -0.987654321098765], dtype=np.float64)
    p_t64 = torch.tensor(p_np, dtype=torch.float64, requires_grad=True)

    h_np = bridge.hessian(p_np)
    h_t64 = bridge.hessian(p_t64)
    np.testing.assert_allclose(h_t64, h_np, atol=1e-12, rtol=1e-12)

    batch_np = np.array(
        [
            [0.123456789012345, -0.987654321098765],
            [1.111111111111111, 0.222222222222222],
        ],
        dtype=np.float64,
    )
    batch_t64 = torch.tensor(batch_np, dtype=torch.float64, requires_grad=True)
    v_np, g_np = bridge.batched_value_and_grad(batch_np)
    v_t64, g_t64 = bridge.batched_value_and_grad(batch_t64)
    np.testing.assert_allclose(v_t64, v_np, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(g_t64, g_np, atol=1e-13, rtol=1e-13)
