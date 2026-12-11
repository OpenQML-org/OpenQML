"""
Round-8 regression tests for QPU FTQC Lattice, QASM 3.1, Tensor Equiv & Program Compilation fixes.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml import Circuit, CircuitBuilder
from openqml.errors import ValidationError
from openqml.interop import ftqc_lattice, gate_synthesis
from openqml.interop.program_compilation import compile_program
from openqml.interop.qasm31 import (
    CrossFrameworkPipeline,
    GateModifier,
    GateModifierLowerer,
    PipelineConfig,
)
from openqml.interop.tensor_equiv import CircuitEquivalenceChecker
from openqml.interop.transpile import BackendTarget, transpile
from openqml.sim.dense import statevector

_PAULI_MATS = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def _pauli_matrix(label: str) -> np.ndarray:
    mat = np.array([[1.0]], dtype=np.complex128)
    for ch in label:
        mat = np.kron(mat, _PAULI_MATS[ch])
    return mat


def _basis_index(bits: tuple[int, ...]) -> int:
    idx = 0
    for b in bits:
        idx = (idx << 1) | b
    return idx


# ---------------------------------------------------------------------------
# 1. Multi-controlled circuit global phase respects the last control wire
# ---------------------------------------------------------------------------


def test_qasm31_multi_controlled_global_phase_2_and_3_controls() -> None:
    lowerer = GateModifierLowerer()
    gp = 0.73

    # 2 controls: target q0, controls (q1, q2)
    c_base = Circuit(1, global_phase=gp)
    c_ctrl2 = lowerer.lower_circuit(
        c_base,
        modifiers=[GateModifier("ctrl", num_controls=2)],
        control_wires=(1, 2),
    )
    u2 = gate_synthesis.circuit_to_unitary(c_ctrl2)

    # |q0=0, q1=1, q2=0> must get phase 1+0j; |q0=0, q1=1, q2=1> must get e^{i gp}
    idx_10 = _basis_index((0, 1, 0))
    idx_01 = _basis_index((0, 0, 1))
    idx_11 = _basis_index((0, 1, 1))
    assert np.isclose(u2[idx_10, idx_10], 1.0 + 0.0j, atol=1e-10)
    assert np.isclose(u2[idx_01, idx_01], 1.0 + 0.0j, atol=1e-10)
    assert np.isclose(u2[idx_11, idx_11], np.exp(1.0j * gp), atol=1e-10)

    # Full diagonal check for 2 controls
    expected_diag2 = np.ones(1 << 3, dtype=np.complex128)
    for q0 in (0, 1):
        expected_diag2[_basis_index((q0, 1, 1))] = np.exp(1.0j * gp)
    assert np.allclose(u2, np.diag(expected_diag2), atol=1e-10)

    # 3 controls: target q0, controls (q1, q2, q3)
    c_ctrl3 = lowerer.lower_circuit(
        c_base,
        modifiers=[GateModifier("ctrl", num_controls=3)],
        control_wires=(1, 2, 3),
    )
    u3 = gate_synthesis.circuit_to_unitary(c_ctrl3)

    idx_110 = _basis_index((0, 1, 1, 0))
    idx_111 = _basis_index((0, 1, 1, 1))
    assert np.isclose(u3[idx_110, idx_110], 1.0 + 0.0j, atol=1e-10)
    assert np.isclose(u3[idx_111, idx_111], np.exp(1.0j * gp), atol=1e-10)

    expected_diag3 = np.ones(1 << 4, dtype=np.complex128)
    for q0 in (0, 1):
        expected_diag3[_basis_index((q0, 1, 1, 1))] = np.exp(1.0j * gp)
    assert np.allclose(u3, np.diag(expected_diag3), atol=1e-10)


def test_qasm31_multi_controlled_global_phase_with_gate_and_negctrl() -> None:
    lowerer = GateModifierLowerer()
    gp = -1.15
    c_base = Circuit(1, global_phase=gp).x(0)
    c_ctrl = lowerer.lower_circuit(
        c_base,
        modifiers=[GateModifier("ctrl", num_controls=1), GateModifier("negctrl", num_controls=1)],
        control_wires=(1, 2),
    )
    # Active only when q1=1, q2=0
    prep_active = Circuit(3).x(1)
    sv_active = np.asarray(statevector(prep_active.compose(c_ctrl)), dtype=np.complex128)
    # Should map |0, 1, 0> -> e^{i gp} |1, 1, 0>
    assert np.isclose(sv_active[_basis_index((1, 1, 0))], np.exp(1.0j * gp), atol=1e-10)

    # When q1=1, q2=1: inactive -> |0, 1, 1> stays 1 * |0, 1, 1>
    prep_inactive = Circuit(3).x(1).x(2)
    sv_inactive = np.asarray(statevector(prep_inactive.compose(c_ctrl)), dtype=np.complex128)
    assert np.isclose(sv_inactive[_basis_index((0, 1, 1))], 1.0 + 0.0j, atol=1e-10)


# ---------------------------------------------------------------------------
# 2. CrossFrameworkPipeline.run certifies 0-SWAP layout permutations cleanly
# ---------------------------------------------------------------------------


def test_cross_framework_pipeline_0swap_layout_permutation_certifies() -> None:
    # Linear 3-qubit chain 0-1-2: circuit uses (0, 2) and (1, 2), so logical qubit 2
    # must map to physical center qubit 1 for a 0-SWAP layout permutation.
    target = BackendTarget(
        name="linear_3q",
        num_qubits=3,
        coupling_edges=((0, 1), (1, 2)),
        basis_gates=("rz", "sx", "x", "cx"),
    )
    circ = Circuit(3).h(0).ry(0.5, 1).cx(0, 2).cx(1, 2).rz(0.3, 2)

    tr = transpile(circ, target, optimization_level=2)
    assert tr.swaps_inserted == 0
    assert tr.final_layout != {0: 0, 1: 1, 2: 2}

    pipeline = CrossFrameworkPipeline(
        PipelineConfig(zx_optimize=True, target=target, strict_certify=True)
    )
    result = pipeline.run(circ, targets=("openqasm3",))
    assert result.swaps_inserted == 0
    assert result.certificate.status in {"equivalent", "equivalent_up_to_global_phase"}
    assert "openqasm3" in result.exports


# ---------------------------------------------------------------------------
# 3 & 4. LatticeSurgeryCompiler crx/cry/crz at +-pi, 2*pi, 3*pi, 4*pi
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate", ["crx", "cry", "crz"])
def test_lattice_surgery_controlled_rotation_2pi_applies_control_z(gate: str) -> None:
    comp = ftqc_lattice.LatticeSurgeryCompiler()

    # Controlled-R_P(2*pi) == Z_ctrl x I_tgt, so X_0 -> -X_0 under conjugation
    b_2pi = CircuitBuilder(2)
    getattr(b_2pi, gate)(2.0 * math.pi, 0, 1)
    b_2pi.rx(math.pi / 4.0, 0)
    res_2pi = comp.compile(b_2pi.build())

    assert res_2pi.clifford_count == 1
    assert res_2pi.instructions[0].pauli_string == "XI"
    assert math.isclose(res_2pi.instructions[0].angle, -math.pi / 4.0, abs_tol=1e-12)

    # 4*pi is true identity: clifford_count == 0 and no sign flip
    b_4pi = CircuitBuilder(2)
    getattr(b_4pi, gate)(4.0 * math.pi, 0, 1)
    b_4pi.rx(math.pi / 4.0, 0)
    res_4pi = comp.compile(b_4pi.build())
    assert res_4pi.clifford_count == 0
    assert res_4pi.instructions[0].pauli_string == "XI"
    assert math.isclose(res_4pi.instructions[0].angle, math.pi / 4.0, abs_tol=1e-12)


def test_lattice_surgery_cp_2pi_is_identity() -> None:
    comp = ftqc_lattice.LatticeSurgeryCompiler()
    circ = CircuitBuilder(2).cp(2.0 * math.pi, 0, 1).rx(math.pi / 4.0, 0).build()
    res = comp.compile(circ)
    assert res.clifford_count == 0
    assert res.instructions[0].pauli_string == "XI"
    assert math.isclose(res.instructions[0].angle, math.pi / 4.0, abs_tol=1e-12)


@pytest.mark.parametrize("gate", ["crx", "cry", "crz"])
@pytest.mark.parametrize("angle", [-math.pi, math.pi, 2.0 * math.pi, 3.0 * math.pi])
def test_lattice_surgery_controlled_rotation_exact_pauli_conjugation(
    gate: str, angle: float
) -> None:
    comp = ftqc_lattice.LatticeSurgeryCompiler()

    b_gate = CircuitBuilder(2)
    getattr(b_gate, gate)(angle, 0, 1)
    u_gate = gate_synthesis.circuit_to_unitary(b_gate.build())

    # Check exact conjugation U^dag P U for single-qubit Paulis on control (0) and target (1),
    # especially X_0 (control) which distinguishes S vs Sdg and Z vs I.
    for q, axis, rot in (
        (0, "X", "rx"),
        (0, "Y", "ry"),
        (0, "Z", "rz"),
        (1, "X", "rx"),
        (1, "Z", "rz"),
    ):
        b = CircuitBuilder(2)
        getattr(b, gate)(angle, 0, 1)
        getattr(b, rot)(math.pi / 4.0, q)
        res = comp.compile(b.build())

        inst = res.instructions[0]
        assert inst.opcode == "MAGIC_STATE_INJECTION"
        assert inst.angle is not None
        sign = 1.0 if inst.angle > 0.0 else -1.0
        actual = sign * _pauli_matrix(inst.pauli_string)

        p_in = axis + "I" if q == 0 else "I" + axis
        expected = u_gate.conj().T @ _pauli_matrix(p_in) @ u_gate
        assert np.allclose(actual, expected, atol=1e-12), (
            f"Mismatch for {gate}({angle}) conjugating {p_in}: "
            f"got sign={sign}, pauli={inst.pauli_string}"
        )


# ---------------------------------------------------------------------------
# 5. LatticeSurgeryCompiler updates Clifford Pauli frame on reset
# ---------------------------------------------------------------------------


def test_lattice_surgery_reset_resets_disentangled_pauli_frame() -> None:
    comp = ftqc_lattice.LatticeSurgeryCompiler()

    # H(0).reset(0).t(0): reset is in X basis, then t(0) and terminal measurement are in Z basis
    res_h = comp.compile(Circuit(1).h(0).reset(0).t(0))
    assert res_h.instructions[0].opcode == "LOGICAL_RESET"
    assert res_h.instructions[0].pauli_string == "X"
    assert res_h.instructions[1].opcode == "MAGIC_STATE_INJECTION"
    assert res_h.instructions[1].pauli_string == "Z"
    assert math.isclose(res_h.instructions[1].angle, math.pi / 4.0, abs_tol=1e-12)
    assert res_h.instructions[2].opcode == "PAULI_MEASUREMENT"
    assert res_h.instructions[2].pauli_string == "Z"

    # X(0).reset(0).t(0): reset clears the negative Z sign so t(0) has +pi/4
    res_x = comp.compile(Circuit(1).x(0).reset(0).t(0))
    assert res_x.instructions[1].pauli_string == "Z"
    assert math.isclose(res_x.instructions[1].angle, math.pi / 4.0, abs_tol=1e-12)

    # 2-qubit disentangled reset preserves the other qubit's Clifford frame
    res_2q = comp.compile(Circuit(2).h(0).h(1).reset(0).t(0))
    t_inst = next(i for i in res_2q.instructions if i.opcode == "MAGIC_STATE_INJECTION")
    assert t_inst.pauli_string == "ZI"
    assert math.isclose(t_inst.angle, math.pi / 4.0, abs_tol=1e-12)
    meas = [i for i in res_2q.instructions if i.opcode == "PAULI_MEASUREMENT"]
    assert [m.pauli_string for m in meas] == ["ZI", "IX"]


def test_lattice_surgery_reset_on_entangled_qubit_raises_validation_error() -> None:
    comp = ftqc_lattice.LatticeSurgeryCompiler()

    with pytest.raises(ValidationError, match="entangled"):
        comp.compile(Circuit(2).h(0).cx(0, 1).reset(0))

    with pytest.raises(ValidationError, match="entangled"):
        comp.compile(Circuit(2).h(0).cx(0, 1).reset(1))


# ---------------------------------------------------------------------------
# 6. LatticeSurgeryCompiler.compile includes p_synth in error rate & validation
# ---------------------------------------------------------------------------


def test_lattice_surgery_synthesis_error_included_and_validated() -> None:
    # Single continuous rotation with synthesis_error_rate >= target raises ValidationError
    comp_bad = ftqc_lattice.LatticeSurgeryCompiler(
        physical_error_rate=1e-3,
        target_logical_error_rate=1e-4,
        synthesis_error_rate=1e-3,
    )
    with pytest.raises(ValidationError, match="synthesis error"):
        comp_bad.compile(Circuit(1).rz(0.3, 0))

    # Multiple continuous rotations whose compounded p_synth >= target raises ValidationError
    comp_multi_bad = ftqc_lattice.LatticeSurgeryCompiler(
        physical_error_rate=1e-3,
        target_logical_error_rate=1e-3,
        synthesis_error_rate=4e-4,
    )
    circ_3rot = Circuit(1).rz(0.3, 0).rx(0.5, 0).ry(0.7, 0)
    with pytest.raises(ValidationError, match="synthesis error"):
        comp_multi_bad.compile(circ_3rot)

    # Valid synthesis_error_rate: estimated_logical_error_rate must include p_synth
    eps_synth = 2e-4
    comp_ok = ftqc_lattice.LatticeSurgeryCompiler(
        physical_error_rate=1e-3,
        target_logical_error_rate=1e-3,
        synthesis_error_rate=eps_synth,
    )
    rep = comp_ok.compile(Circuit(1).rz(0.3, 0))
    assert rep.continuous_rotation_count == 1
    assert rep.estimated_logical_error_rate >= eps_synth
    assert rep.estimated_logical_error_rate <= rep.target_logical_error_rate

    # Pure Clifford+T circuit (0 continuous rotations) is unaffected by large synthesis_error_rate
    rep_t = comp_bad.compile(Circuit(1).h(0).t(0))
    assert rep_t.continuous_rotation_count == 0
    assert rep_t.estimated_logical_error_rate <= rep_t.target_logical_error_rate


# ---------------------------------------------------------------------------
# 7. CircuitEquivalenceChecker.check_unitary_equivalence returns F_pro (squared)
# ---------------------------------------------------------------------------


def test_tensor_equiv_process_fidelity_is_squared_normalized_trace() -> None:
    checker = CircuitEquivalenceChecker()

    # I vs RZ(pi/2): |Tr(I^dag RZ(pi/2)) / 2|^2 = cos^2(pi/4) = 0.5
    rep_half = checker.check_unitary_equivalence(Circuit(1), Circuit(1).rz(math.pi / 2.0, 0))
    assert rep_half.equivalent is False
    assert rep_half.process_fidelity == pytest.approx(0.5, abs=1e-12)

    # I vs RZ(2*pi/3): cos^2(pi/3) = 0.25
    rep_quarter = checker.check_unitary_equivalence(
        Circuit(1), Circuit(1).rz(2.0 * math.pi / 3.0, 0)
    )
    assert rep_quarter.equivalent is False
    assert rep_quarter.process_fidelity == pytest.approx(0.25, abs=1e-12)

    # Orthogonal unitaries: I vs X -> F_pro = 0.0
    rep_orth = checker.check_unitary_equivalence(Circuit(1), Circuit(1).x(0))
    assert rep_orth.equivalent is False
    assert rep_orth.process_fidelity == pytest.approx(0.0, abs=1e-12)

    # Equivalent up to global phase -> F_pro = 1.0
    rep_eq = checker.check_unitary_equivalence(Circuit(1), Circuit(1, global_phase=0.9))
    assert rep_eq.equivalent is True
    assert rep_eq.process_fidelity == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 8. _import_structured_qasm handles ast.AngleType inputs
# ---------------------------------------------------------------------------


def test_program_compilation_qasm3_angle_type_input_to_qiskit() -> None:
    pytest.importorskip("qiskit")
    qasm_src = """
OPENQASM 3.0;
include "stdgates.inc";
input angle[64] theta;
qubit[1] q;
rx(sin(theta)) q[0];
"""
    res = compile_program(qasm_src, source="openqasm3", target="qiskit")
    qc = res.value
    assert qc.num_qubits == 1
    param_names = {p.name for p in qc.parameters}
    assert "theta" in param_names

    # Verify numerical evaluation matches RX(sin(0.6))
    theta_val = 0.6
    theta_param = next(p for p in qc.parameters if p.name == "theta")
    bound_qc = qc.assign_parameters({theta_param: theta_val})
    from qiskit.quantum_info import Operator

    u_qiskit = Operator(bound_qc).data
    u_expected = gate_synthesis.circuit_to_unitary(Circuit(1).rx(math.sin(theta_val), 0))
    assert np.allclose(u_qiskit, u_expected, atol=1e-12)
