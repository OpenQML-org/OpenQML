"""Regression tests for Round-10 QPU Dynamic Lowering, Universal IR, Gate Synthesis,
Clifford+T & Transpilation fixes (OpenQML v0.76.2).
"""

from __future__ import annotations

import math

import cirq
import numpy as np
import pennylane as qml
import pytest
import qiskit.qasm3 as qk_qasm3
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate
from qiskit.quantum_info import Operator
from scipy.stats import unitary_group

from openqml import Circuit, Parameter
from openqml.interop.clifford_t import (
    ALLOWED_CLIFFORD_T_GATES,
    CliffordTCompiler,
    SolovayKitaevSynthesizer,
    _build_clifford_24,
)
from openqml.interop.dynamic_lowering import DynamicControlFlowLowerer, DynamicOp, DynamicProgramIR
from openqml.interop.gate_synthesis import (
    GateEquivalenceRegistry,
    circuit_to_unitary,
    process_fidelity,
)
from openqml.interop.transpile import BackendTarget, TranspileResult, _is_ecr_unitary, transpile
from openqml.interop.universal_ir import _parse_qir_to_ir, universal_convert


def _align_unitary(
    u_phys: np.ndarray,
    num_qubits: int,
    initial_layout: dict[int, int],
    final_layout: dict[int, int],
) -> np.ndarray:
    """Align a physical-qubit unitary U_phys back to logical qubit ordering using
    both initial_layout (column mapping) and final_layout (row mapping).
    """
    dim = 1 << num_qubits
    row_perm = np.zeros(dim, dtype=int)
    col_perm = np.zeros(dim, dtype=int)
    for l_idx in range(dim):
        l_bits = [(l_idx >> (num_qubits - 1 - lq)) & 1 for lq in range(num_qubits)]
        p_in = sum(l_bits[lq] << (num_qubits - 1 - initial_layout[lq]) for lq in range(num_qubits))
        p_out = sum(l_bits[lq] << (num_qubits - 1 - final_layout[lq]) for lq in range(num_qubits))
        col_perm[l_idx] = p_in
        row_perm[l_idx] = p_out
    return u_phys[np.ix_(row_perm, col_perm)]


def _qiskit_msb_unitary(qc: QuantumCircuit) -> np.ndarray:
    """Convert Qiskit Operator (LSB-first) to OpenQML MSB-first basis ordering."""
    n = qc.num_qubits
    dim = 1 << n
    rev = [int(f"{i:0{n}b}"[::-1], 2) for i in range(dim)]
    return Operator(qc).data[np.ix_(rev, rev)]


# ---------------------------------------------------------------------------
# Fix 1: gate_synthesis.py — xx_plus_yy sign conventions vs PennyLane & Cirq
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theta", [0.7, -1.15, 2.3])
@pytest.mark.parametrize("beta", [math.pi / 2.0, -math.pi / 2.0])
def test_fix1_xx_plus_yy_forward_pennylane_and_cirq(theta: float, beta: float) -> None:
    reg = GateEquivalenceRegistry()
    qc = QuantumCircuit(2)
    qc.append(XXPlusYYGate(theta, beta), [0, 1])
    u_qk = _qiskit_msb_unitary(qc)

    t_pl = reg.translate_gate("xx_plus_yy", (theta, beta), "qiskit", "pennylane")
    u_pl = np.asarray(qml.matrix(qml.SingleExcitation(t_pl.params[0], wires=[0, 1])), dtype=complex)
    assert process_fidelity(u_qk, u_pl)[0] == pytest.approx(1.0, abs=1e-12)

    t_cq = reg.translate_gate("xx_plus_yy", (theta, beta), "qiskit", "cirq")
    u_cq = cirq.unitary(cirq.givens(t_cq.params[0]))
    assert process_fidelity(u_qk, u_cq)[0] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("phi", [0.7, -0.95, 1.8])
def test_fix1_xx_plus_yy_reverse_from_pennylane_and_cirq(phi: float) -> None:
    reg = GateEquivalenceRegistry()

    # PennyLane SingleExcitation(phi) -> Qiskit XXPlusYYGate(-phi, pi/2)
    u_pl = np.asarray(qml.matrix(qml.SingleExcitation(phi, wires=[0, 1])), dtype=complex)
    t_pl_to_qk = reg.translate_gate("SingleExcitation", (phi,), "pennylane", "qiskit")
    assert t_pl_to_qk.params == pytest.approx((-phi, math.pi / 2.0), abs=1e-12)
    qc_pl = QuantumCircuit(2)
    qc_pl.append(XXPlusYYGate(*t_pl_to_qk.params), [0, 1])
    assert process_fidelity(u_pl, _qiskit_msb_unitary(qc_pl))[0] == pytest.approx(1.0, abs=1e-12)

    # Cirq Givens(angle) -> Qiskit XXPlusYYGate(-2*angle, pi/2)
    angle = 0.5 * phi
    u_cq = cirq.unitary(cirq.givens(angle))
    t_cq_to_qk = reg.translate_gate("Givens", (angle,), "cirq", "qiskit")
    assert t_cq_to_qk.params == pytest.approx((-2.0 * angle, math.pi / 2.0), abs=1e-12)
    qc_cq = QuantumCircuit(2)
    qc_cq.append(XXPlusYYGate(*t_cq_to_qk.params), [0, 1])
    assert process_fidelity(u_cq, _qiskit_msb_unitary(qc_cq))[0] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Fix 2: transpile.py — TranspileResult.initial_layout & unitary equivalence
# ---------------------------------------------------------------------------


def test_fix2_transpile_result_exposes_initial_layout_and_exact_fidelity() -> None:
    c = Circuit(4).h(0).cx(0, 1).ry(0.4, 2).cx(2, 3)
    tgt_all4 = BackendTarget(
        "all4",
        4,
        ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        frozenset({"rx", "ry", "rz", "cx"}),
    )
    res = transpile(c, tgt_all4, optimization_level=0, seed=42)
    assert hasattr(res, "initial_layout")
    assert len(res.initial_layout) == 4
    assert res.swaps_inserted == 0
    assert res.initial_layout == res.final_layout
    u_orig = circuit_to_unitary(c)
    u_aligned = _align_unitary(
        circuit_to_unitary(res.circuit), 4, res.initial_layout, res.final_layout
    )
    assert process_fidelity(u_orig, u_aligned)[0] == pytest.approx(1.0, abs=1e-10)

    # With swaps on a line topology and non-zero seed
    c_swaps = Circuit(4).h(0).cx(0, 3).cx(1, 2).cx(0, 2)
    res_line = transpile(
        c_swaps,
        BackendTarget.line(4, basis_gates={"rz", "sx", "x", "cz"}),
        optimization_level=2,
        seed=7,
    )
    assert len(res_line.initial_layout) == 4
    assert set(res_line.initial_layout.values()) == {0, 1, 2, 3}
    assert set(res_line.final_layout.values()) == {0, 1, 2, 3}
    u_swaps_aligned = _align_unitary(
        circuit_to_unitary(res_line.circuit),
        4,
        res_line.initial_layout,
        res_line.final_layout,
    )
    assert process_fidelity(circuit_to_unitary(c_swaps), u_swaps_aligned)[0] == pytest.approx(
        1.0, abs=1e-10
    )

    # Backwards compatibility: TranspileResult can still be constructed without initial_layout
    compat = TranspileResult(
        circuit=c, target=tgt_all4, final_layout={0: 0, 1: 1, 2: 2, 3: 3}, swaps_inserted=0
    )
    assert compat.initial_layout == {}


# ---------------------------------------------------------------------------
# Fix 3: transpile.py — _lower_to_basis for ecr, iswap, {h, rz}, {rx, ry}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "basis_gates"),
    [
        ("ibm_eagle_ecr", frozenset({"sx", "rz", "ecr"})),
        ("h_rz_cx", frozenset({"h", "rz", "cx"})),
        ("rx_ry_cz", frozenset({"rx", "ry", "cz"})),
        ("rx_rz_iswap", frozenset({"rx", "rz", "iswap"})),
    ],
)
def test_fix3_lower_to_basis_universal_gate_sets(name: str, basis_gates: frozenset[str]) -> None:
    c = Circuit(3).h(0).ry(0.7, 1).cx(0, 2).iswap(1, 2)
    target = BackendTarget(name, 3, ((0, 1), (1, 2)), basis_gates)
    res = transpile(c, target, optimization_level=2, seed=42)

    for op in res.circuit.operations:
        assert op.name in basis_gates or ("ecr" in basis_gates and _is_ecr_unitary(op))

    u_orig = circuit_to_unitary(c)
    u_aligned = _align_unitary(
        circuit_to_unitary(res.circuit), 3, res.initial_layout, res.final_layout
    )
    assert process_fidelity(u_orig, u_aligned)[0] == pytest.approx(1.0, abs=1e-10)


def test_fix3_symbolic_1q_lowering_h_rz_and_rx_ry() -> None:
    theta = Parameter("theta")
    c = Circuit(2).rx(theta, 0).ry(theta, 1).rz(theta, 0).cx(0, 1)

    for name, bset in [
        ("h_rz_cx", frozenset({"h", "rz", "cx"})),
        ("rx_ry_cz", frozenset({"rx", "ry", "cz"})),
    ]:
        tgt = BackendTarget(name, 2, ((0, 1),), bset)
        res = transpile(c, tgt, optimization_level=0, seed=0)
        for op in res.circuit.operations:
            assert op.name in bset
        u_orig = circuit_to_unitary(c.bind({"theta": 0.65}))
        u_tr = _align_unitary(
            circuit_to_unitary(res.circuit.bind({"theta": 0.65})),
            2,
            res.initial_layout,
            res.final_layout,
        )
        assert process_fidelity(u_orig, u_tr)[0] == pytest.approx(1.0, abs=1e-10)


# ---------------------------------------------------------------------------
# Fix 4: clifford_t.py — Exact 24 single-qubit Clifford synthesis (T_count == 0)
# ---------------------------------------------------------------------------


def test_fix4_synthesize_sk_all_24_cliffords_exact_zero_t() -> None:
    c24_mats, _ = _build_clifford_24()
    assert len(c24_mats) == 24

    for max_depth, basis_depth in [(2, 5), (0, 2)]:
        sk = SolovayKitaevSynthesizer(max_depth=max_depth, basis_depth=basis_depth)
        # Explicit Pauli-Y check
        y_mat = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        seq_y = sk.synthesize_sk(y_mat)
        assert sum(1 for g in seq_y if g in ("t", "tdg")) == 0
        assert sk.approximation_error(y_mat, seq_y) < 1e-12

        # All 24 single-qubit Cliffords
        for cm in c24_mats:
            seq = sk.synthesize_sk(cm)
            t_cnt = sum(1 for g in seq if g in ("t", "tdg"))
            assert t_cnt == 0
            assert sk.approximation_error(cm, seq) < 1e-12


# ---------------------------------------------------------------------------
# Fix 5: universal_ir.py — QIR %Qubit* null and %Result* null pointers
# ---------------------------------------------------------------------------


def test_fix5_parse_qir_null_qubit_and_result_pointers() -> None:
    qir_null = """define void @main() #0 {
entry:
  call void @__quantum__qis__h__body(%Qubit* null)
  call void @__quantum__qis__cnot__body(%Qubit* null, %Qubit* inttoptr (i64 1 to %Qubit*))
  call void @__quantum__qis__cnot__body(%Qubit* inttoptr (i64 1 to %Qubit*), %Qubit* null)
  call void @__quantum__qis__mz__body(%Qubit* null, %Result* null)
  call void @__quantum__qis__mz__body(%Qubit* inttoptr (i64 1 to %Qubit*), \
%Result* inttoptr (i64 1 to %Result*))
  ret void
}"""
    circ = _parse_qir_to_ir(qir_null)
    assert circ.num_qubits == 2
    assert circ.num_clbits == 2
    assert [(op.name, op.qubits, op.clbits) for op in circ.operations] == [
        ("h", (0,), ()),
        ("cx", (0, 1), ()),
        ("cx", (1, 0), ()),
        ("measure", (0,), (0,)),
        ("measure", (1,), (1,)),
    ]


# ---------------------------------------------------------------------------
# Fix 6: transpile.py — _decompose_multi_qubit for 3+ qubit custom unitary
# ---------------------------------------------------------------------------


def test_fix6_transpile_3q_custom_unitary() -> None:
    rng = np.random.default_rng(5)
    u3 = unitary_group.rvs(8, random_state=rng)
    c_u3 = Circuit(3).unitary(u3, 0, 1, 2)
    target = BackendTarget.line(3, basis_gates={"rz", "sx", "x", "cz"})
    res = transpile(c_u3, target, optimization_level=2, seed=42)

    edges = {tuple(sorted(e)) for e in target.coupling_edges}
    for op in res.circuit.operations:
        assert op.name in target.basis_gates
        assert len(op.qubits) <= 2
        if len(op.qubits) == 2:
            assert tuple(sorted(op.qubits)) in edges

    u_aligned = _align_unitary(
        circuit_to_unitary(res.circuit), 3, res.initial_layout, res.final_layout
    )
    assert process_fidelity(u3, u_aligned)[0] == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Fix 7: clifford_t.py — CliffordTCompiler for 3+ qubit custom unitary
# ---------------------------------------------------------------------------


def test_fix7_clifford_t_compiler_3q_custom_unitary() -> None:
    rng = np.random.default_rng(11)
    u3 = unitary_group.rvs(8, random_state=rng)
    c_u3 = Circuit(3).unitary(u3, 0, 1, 2)

    report = CliffordTCompiler(max_depth=2, basis_depth=5).compile(c_u3)
    for op in report.compiled_circuit.operations:
        assert op.name in ALLOWED_CLIFFORD_T_GATES
    assert report.process_fidelity > 0.999


# ---------------------------------------------------------------------------
# Fix 8: universal_ir.py — QASM3 modifiers on user-defined custom gates
# ---------------------------------------------------------------------------


def test_fix8_qasm3_modifiers_on_user_defined_gates() -> None:
    cases = [
        (
            "inv_2q",
            'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
            "gate myg a, b { h a; cx a, b; }\n"
            "qubit[2] q;\n"
            "inv @ myg q[0], q[1];\n",
        ),
        (
            "ctrl_param_2q",
            'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
            "gate myrot(theta) a, b {\n"
            "  ry(theta) a;\n"
            "  rx(theta) b;\n"
            "  cx a, b;\n"
            "}\n"
            "qubit[3] q;\n"
            "ctrl @ myrot(0.7) q[0], q[1], q[2];\n",
        ),
        (
            "pow_1q",
            'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
            "gate my1q a { h a; s a; }\n"
            "qubit[1] q;\n"
            "pow(2) @ my1q q[0];\n",
        ),
    ]
    for label, qasm3 in cases:
        qc_ref = qk_qasm3.loads(qasm3)
        u_ref = _qiskit_msb_unitary(qc_ref)
        conv = universal_convert(qasm3, "openqml")
        u_oq = circuit_to_unitary(conv.output)
        assert process_fidelity(u_ref, u_oq)[0] == pytest.approx(1.0, abs=1e-10), label

    # Multi-parameter custom gate: verify exact parameter binding order (theta -> ry, phi -> rz)
    qasm3_two_param = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
        "gate myrot2(theta, phi) a, b {\n"
        "  ry(theta) a;\n"
        "  rz(phi) b;\n"
        "  cx a, b;\n"
        "}\n"
        "qubit[3] q;\n"
        "ctrl @ myrot2(0.7, 0.3) q[0], q[1], q[2];\n"
    )
    conv2 = universal_convert(qasm3_two_param, "openqml")
    u_exp = circuit_to_unitary(Circuit(3).cry(0.7, 0, 1).crz(0.3, 0, 2).ccx(0, 1, 2))
    assert process_fidelity(u_exp, circuit_to_unitary(conv2.output))[0] == pytest.approx(
        1.0, abs=1e-10
    )


# ---------------------------------------------------------------------------
# Fix 9: dynamic_lowering.py — lower_to_openqasm3 for u, sxdg, iswap, rxx, ryy, rzz
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gname", "qubits", "params", "ref_circuit"),
    [
        ("u", (0,), (0.5, 0.3, 0.9), Circuit(2).u(0.5, 0.3, 0.9, 0)),
        ("sxdg", (0,), (), Circuit(2).sxdg(0)),
        ("iswap", (0, 1), (), Circuit(2).iswap(0, 1)),
        ("rxx", (0, 1), (0.7,), Circuit(2).rxx(0.7, 0, 1)),
        ("ryy", (0, 1), (0.8,), Circuit(2).ryy(0.8, 0, 1)),
        ("rzz", (0, 1), (0.6,), Circuit(2).rzz(0.6, 0, 1)),
    ],
)
def test_fix9_dynamic_lower_to_openqasm3_non_stdgates_match_qiskit(
    gname: str,
    qubits: tuple[int, ...],
    params: tuple[float, ...],
    ref_circuit: Circuit,
) -> None:
    lowerer = DynamicControlFlowLowerer()
    prog = DynamicProgramIR(2, 0).gate(gname, *qubits, params=params)
    qasm3 = lowerer.lower_to_openqasm3(prog)
    qc = qk_qasm3.loads(qasm3)
    u_qk = _qiskit_msb_unitary(qc)
    u_oq = circuit_to_unitary(ref_circuit)
    assert process_fidelity(u_oq, u_qk)[0] == pytest.approx(1.0, abs=1e-10)


def test_fix9_dynamic_lower_to_openqasm3_inside_if_else() -> None:
    lowerer = DynamicControlFlowLowerer()
    prog = (
        DynamicProgramIR(2, 1)
        .gate("u", 0, params=(0.4, 0.2, 0.5))
        .measure(0, 0)
        .if_else(
            0,
            then_ops=[
                DynamicOp("sxdg", (1,)),
                DynamicOp("rzz", (0, 1), params=(0.6,)),
            ],
            else_ops=[DynamicOp("iswap", (0, 1))],
            value=1,
        )
    )
    qasm3 = lowerer.lower_to_openqasm3(prog)
    assert "U(0.4, 0.2, 0.5)" in qasm3
    assert "gate sxdg " in qasm3
    assert "gate rzz(" in qasm3
    assert "gate iswap " in qasm3
    qc = qk_qasm3.loads(qasm3)
    assert qc.num_qubits == 2


def test_semantic_diff_pauli_tier_sound_error_bound() -> None:
    from openqml.interop.semantic_diff import semantic_diff
    from openqml.ir.core import Circuit

    c1 = Circuit(1).rx(9e-9, 0)
    c2 = Circuit(1).ry(1.5e-8, 0)
    rep = semantic_diff(c1, c2, observables=["Z"])
    assert rep.status != "equivalent_up_to_global_phase"
    assert rep.max_error_bound >= 1.7e-8


def test_dynamic_lowering_oob_loop_indexing_nested_parens_and_roundtrip() -> None:
    from openqml.errors import ValidationError
    from openqml.interop.dynamic_lowering import (
        DynamicControlFlowLowerer,
        DynamicOp,
        DynamicProgramIR,
    )

    lowerer = DynamicControlFlowLowerer()

    src_pos = (
        "OPENQASM 3.0;\nqubit[2] qa;\nqubit[2] qb;\nbit[4] c;\nfor int i in [0:2] { x qa[i]; }\n"
    )
    with pytest.raises(ValidationError, match="out of bounds"):
        lowerer.unroll_loops(lowerer.parse_openqasm3(src_pos))

    src_neg = (
        "OPENQASM 3.0;\nqubit[2] qa;\nqubit[2] qb;\nbit[4] c;\nfor int i in [-1:0] { x qb[i]; }\n"
    )
    with pytest.raises(ValidationError):
        lowerer.unroll_loops(lowerer.parse_openqasm3(src_neg))

    for stmt in ["rx(sin(pi/2) + 0.1) q[0];", "rz((pi/2) + (pi/4)) q[0];"]:
        prog = lowerer.parse_openqasm3(f"OPENQASM 3.0;\nqubit[1] q;\n{stmt}\n")
        assert len(prog.operations) == 1

    for gname, qs, ps in [("sxdg", (0,), ()), ("iswap", (0, 1), ()), ("rxx", (0, 1), (0.5,))]:
        qasm = lowerer.lower_to_openqasm3(DynamicProgramIR(2, 0).gate(gname, *qs, params=ps))
        rt = lowerer.parse_openqasm3(qasm)
        assert rt.operations[0].name == gname

    p_u = DynamicProgramIR(
        1, 0, operations=(DynamicOp("unitary", (0,), matrix=((0.0, 1.0), (1.0, 0.0))),)
    )
    with pytest.raises(ValidationError):
        lowerer.lower_to_openqasm3(p_u)


def test_openqasm3_rejects_narrowing_typed_initializer() -> None:
    from openqml.errors import ConversionError
    from openqml.interop.adapters.openqasm import from_openqasm

    with pytest.raises(ConversionError, match="CLASSICAL_STORE_WIDTH"):
        from_openqasm("OPENQASM 3.0;\nqubit[1] q;\nbit[4] c;\nc[2] = 1;\nuint[2] k = c;\n")
