"""Round-6 regression tests for QPU compiler, pulse/MLIR/QIR, and interop fixes (v0.76.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.interop.gate_synthesis import GateEquivalenceRegistry
from openqml.interop.mlir_bridge import lower_to_ssa, ssa_to_openqasm3
from openqml.interop.pulse_lowering import HardwareTopology, PulseLoweringCompiler
from openqml.interop.qir import export_qir
from openqml.interop.semantic_diff import semantic_diff
from openqml.interop.unified_executor import UnifiedExecutionSession
from openqml.interop.universal_ir import _synthesize_nq_unitary, universal_convert
from openqml.ir.core import Circuit, Operation
from openqml.ir.parameters import Parameter
from openqml.sim.dense import execute


def _circuit_unitary(circuit: Circuit) -> np.ndarray:
    n = circuit.num_qubits
    cols = []
    for i in range(1 << n):
        prep = Circuit(n)
        for bit in range(n):
            if (i >> (n - 1 - bit)) & 1:
                prep = prep.x(bit)
        cols.append(execute(prep.compose(circuit)).statevector)
    return np.column_stack(cols)


def _process_fidelity(u_a: np.ndarray, u_b: np.ndarray) -> float:
    d = u_a.shape[0]
    ov = abs(np.trace(u_a.conj().T @ u_b)) / float(d)
    return float(ov * ov)


# ---------------------------------------------------------------------------
# Defect 1: _synthesize_nq_unitary preserves diag_phases[0]
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "unitary_mat",
    [
        np.diag([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]).astype(np.complex128),
        np.diag([1.0j, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]).astype(np.complex128),
        np.kron(np.diag([1.0, -1.0]), np.eye(4)).astype(np.complex128),
        np.kron(np.diag([-1.0, 1.0]), np.eye(4)).astype(np.complex128),
    ],
)
def test_synthesize_nq_unitary_preserves_diag_phase_zero(unitary_mat: np.ndarray) -> None:
    ops = _synthesize_nq_unitary(unitary_mat, (0, 1, 2), atol=1e-10)
    synth_circ = Circuit(3, operations=tuple(ops))
    u_synth = _circuit_unitary(synth_circ)
    assert _process_fidelity(unitary_mat, u_synth) == pytest.approx(1.0, abs=1e-10)
    assert np.allclose(u_synth, unitary_mat, atol=1e-9)


def test_universal_convert_3q_diag_unitary_roundtrip() -> None:
    mat = np.diag([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]).astype(np.complex128)
    c = Circuit(3, operations=(Operation("unitary", (0, 1, 2), matrix=mat),))
    res = universal_convert(c, "openqasm3")
    rt = universal_convert(res.output, "openqml", source="openqasm3").output
    u_rt = _circuit_unitary(rt)
    assert _process_fidelity(mat, u_rt) == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Defect 2: Linear triangle-inequality truncation bound in semantic_diff
# ---------------------------------------------------------------------------


def test_semantic_diff_truncation_never_falsely_certifies_non_equivalent() -> None:
    # Build two equivalent non-Clifford circuits that differ structurally so
    # fast-path c1 == c2 and exact miter cancellation do not short-circuit.
    c1 = Circuit(3)
    for _ in range(4):
        c1 = c1.rx(0.37, 0).ry(0.53, 1).rz(0.41, 2)
        c1 = c1.cx(0, 1).cx(1, 2)
        c1 = c1.rx(0.29, 1).ry(0.61, 2)
    # Add cancelling pair at the end of c2 so c1 != c2 structurally, and test
    # with observables + aggressive cutoff/max_terms to trigger multi-step truncation.
    c2 = c1.rx(0.15, 0).rx(-0.15, 0)

    rep_obs = semantic_diff(
        c1,
        c2,
        observables=["ZZZ", "XXX"],
        pauli_coeff_cutoff=0.25,
        max_pauli_terms=4,
    )
    assert rep_obs.status != "non_equivalent"

    # Also test miter mode with aggressive truncation on equivalent circuits
    c3 = Circuit(3)
    for _ in range(3):
        c3 = c3.rx(0.42, 0).ry(0.33, 1).rz(0.27, 2).cx(0, 1).cx(1, 2)
    c4 = Circuit(3)
    for _ in range(3):
        c4 = c4.rx(0.42, 0).ry(0.33, 1).rz(0.27, 2).cx(0, 1).cx(1, 2)
    c4 = c4.h(0).x(0).h(0).z(0)  # H X H Z == I
    rep_miter = semantic_diff(
        c3,
        c4,
        ignore_global_phase=True,
        pauli_coeff_cutoff=0.2,
        max_pauli_terms=4,
    )
    assert rep_miter.status != "non_equivalent"


# ---------------------------------------------------------------------------
# Defect 3: PulseSchedule.to_openpulse_qasm() parameterizes theta & ry phase
# ---------------------------------------------------------------------------


def test_pulse_schedule_openpulse_qasm_cz_native_rx_ry() -> None:
    topo = HardwareTopology.linear(3)
    pipe = PulseLoweringCompiler(topo, native_basis="cz_native")
    c = Circuit(2).rx(0.3, 0).rx(1.7, 0).ry(0.5, 1).ry(1.9, 1).cz(0, 1)
    report = pipe.compile(c)
    sched = report.schedule
    qasm = sched.to_openpulse_qasm()
    q_rx = report.initial_layout[0]
    q_ry = report.initial_layout[1]

    assert f"defcal rx(angle[64] theta) ${q_rx} {{" in qasm
    assert "gaussian_drag((theta / pi) * 0.500000" in qasm
    assert f"defcal ry(angle[64] theta) ${q_ry} {{" in qasm
    # ry must shift phase by +pi/2 before play and -pi/2 after play
    ry_block = qasm.split(f"defcal ry(angle[64] theta) ${q_ry} {{")[1].split("}")[0]
    pos_pre = ry_block.index(f"shift_phase(d{q_ry}_frame, pi / 2);")
    pos_play = ry_block.index(f"play(d{q_ry}_frame, gaussian_drag((theta / pi) * 0.500000")
    pos_post = ry_block.index(f"shift_phase(d{q_ry}_frame, -pi / 2);")
    assert pos_pre < pos_play < pos_post


# ---------------------------------------------------------------------------
# Defect 4: GateEquivalenceRegistry u<->Cirq, r<->PennyLane, xx_plus_yy<->PL/Cirq
# ---------------------------------------------------------------------------


def test_gate_registry_u_to_cirq_phased_xz_exact() -> None:
    cirq = pytest.importorskip("cirq")
    reg = GateEquivalenceRegistry()
    for theta, phi, lam in [(0.7, 1.1, 0.4), (2.3, -0.5, 1.7), (math.pi, 0.2, 0.9)]:
        tr = reg.translate_gate("u", (theta, phi, lam), "openqml", "cirq")
        assert tr.name == "PhasedXZGate"
        assert len(tr.params) == 3
        u_oq = _circuit_unitary(Circuit(1, operations=(Operation("u", (0,), (theta, phi, lam)),)))
        u_cq = cirq.unitary(
            cirq.PhasedXZGate(
                x_exponent=tr.params[0],
                z_exponent=tr.params[1],
                axis_phase_exponent=tr.params[2],
            )
        )
        assert _process_fidelity(u_oq, u_cq) == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(u_oq, np.exp(1j * tr.global_phase_shift) * u_cq, atol=1e-12)

        # Round-trip Cirq -> OpenQML
        back = reg.translate_gate("PhasedXZGate", tr.params, "cirq", "openqml")
        assert back.name == "u"
        u_back = _circuit_unitary(Circuit(1, operations=(Operation("u", (0,), back.params),)))
        assert _process_fidelity(u_oq, u_back) == pytest.approx(1.0, abs=1e-12)


def test_gate_registry_r_to_pennylane_rot_exact() -> None:
    qml = pytest.importorskip("pennylane")
    qlib = pytest.importorskip("qiskit.circuit.library")
    reg = GateEquivalenceRegistry()
    for theta, phi in [(0.7, 1.1), (2.3, -0.5), (1.5, math.pi / 2.0)]:
        tr = reg.translate_gate("r", (theta, phi), "openqml", "pennylane")
        assert tr.name == "Rot"
        assert len(tr.params) == 3
        u_r = qlib.RGate(theta, phi).to_matrix()
        u_pl = qml.matrix(qml.Rot(*tr.params, wires=0))
        assert _process_fidelity(u_r, u_pl) == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(u_r, u_pl, atol=1e-12)

        # Round-trip PennyLane Rot -> OpenQML r
        back = reg.translate_gate("Rot", tr.params, "pennylane", "openqml")
        assert back.name == "r"
        assert len(back.params) == 2
        assert np.allclose(qlib.RGate(*back.params).to_matrix(), u_r, atol=1e-12)

    # Non-r Rot (phi + omega != 0 mod 2pi) must raise ValidationError
    with pytest.raises(ValidationError):
        reg.translate_gate("Rot", (0.3, 0.7, 0.5), "pennylane", "openqml")


def test_gate_registry_xx_plus_yy_pennylane_and_cirq() -> None:
    qml = pytest.importorskip("pennylane")
    qlib = pytest.importorskip("qiskit.circuit.library")
    reg = GateEquivalenceRegistry()

    # Exact match at beta = +pi/2 and -pi/2
    for theta, beta in [(0.7, math.pi / 2.0), (0.7, -math.pi / 2.0), (-1.2, math.pi / 2.0)]:
        tr = reg.translate_gate("xx_plus_yy", (theta, beta), "openqml", "pennylane")
        assert tr.name == "SingleExcitation"
        assert len(tr.params) == 1
        perm = [0, 2, 1, 3]
        u_qk_msb = qlib.XXPlusYYGate(theta, beta).to_matrix()[np.ix_(perm, perm)]
        u_pl = qml.matrix(qml.SingleExcitation(*tr.params, wires=[0, 1]))
        assert np.allclose(u_qk_msb, u_pl, atol=1e-12)

    # Reverse: PennyLane SingleExcitation(phi) -> xx_plus_yy(-phi, pi/2)
    back = reg.translate_gate("SingleExcitation", (0.85,), "pennylane", "openqml")
    assert back.name == "xx_plus_yy"
    assert len(back.params) == 2
    perm = [0, 2, 1, 3]
    assert np.allclose(
        qlib.XXPlusYYGate(*back.params).to_matrix()[np.ix_(perm, perm)],
        qml.matrix(qml.SingleExcitation(0.85, wires=[0, 1])),
        atol=1e-12,
    )

    # Unsupported beta != +/-pi/2 must raise ValidationError instead of returning 2 args
    with pytest.raises(ValidationError):
        reg.translate_gate("xx_plus_yy", (0.7, 0.0), "openqml", "pennylane")
    with pytest.raises(ValidationError):
        reg.translate_gate("xx_plus_yy", (0.7, 0.3), "openqml", "pennylane")


# ---------------------------------------------------------------------------
# Defect 5: UnifiedExecutionSession.execute(..., mode="estimator") shots & seed
# ---------------------------------------------------------------------------


def test_unified_executor_estimator_respects_shots_and_seed() -> None:
    sess = UnifiedExecutionSession()
    c = Circuit(1).h(0)  # <Z> = 0.0 exactly, variance = 1/shots

    exact_res = sess.execute(c, mode="estimator", observable="Z")
    assert exact_res.shots is None
    assert exact_res.expectation == pytest.approx(0.0, abs=1e-12)

    res_a = sess.execute(c, mode="estimator", observable="Z", shots=200, seed=123)
    res_b = sess.execute(c, mode="estimator", observable="Z", shots=200, seed=123)
    res_c = sess.execute(c, mode="estimator", observable="Z", shots=200, seed=456)
    assert res_a.shots == 200
    assert res_a.metadata["shots"] == 200
    assert res_a.expectation == res_b.expectation
    assert res_a.expectation != res_c.expectation

    # Convergence with large shots on multi-term Hamiltonian
    c2 = Circuit(2).ry(0.8, 0).cx(0, 1)
    obs = "0.5*ZZ - 0.3*XI + 0.2*II"
    exact_h = sess.execute(c2, mode="estimator", observable=obs).expectation
    noisy_h = sess.execute(c2, mode="estimator", observable=obs, shots=50000, seed=7)
    assert noisy_h.shots == 50000
    assert noisy_h.expectation == pytest.approx(exact_h, abs=0.02)

    # Invalid shots or seed raise ValidationError
    with pytest.raises(ValidationError):
        sess.execute(c, mode="estimator", observable="Z", shots=0)
    with pytest.raises(ValidationError):
        sess.execute(c, mode="estimator", observable="Z", shots=-10)
    with pytest.raises(ValidationError):
        sess.execute(c, mode="estimator", observable="Z", shots=100, seed=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Defect 6: Clifford cy gate in _propagate_pauli_op
# ---------------------------------------------------------------------------


def test_semantic_diff_10q_clifford_with_cy_symplectic() -> None:
    # Build two equivalent 10-qubit Clifford circuits using cy vs sdg-cx-s
    c1 = Circuit(10)
    c2 = Circuit(10)
    for q in range(0, 10, 2):
        c1 = c1.h(q).cy(q, q + 1)
        c2 = c2.h(q).sdg(q + 1).cx(q, q + 1).s(q + 1)
    c1 = c1.cy(1, 8).h(8)
    c2 = c2.sdg(8).cx(1, 8).s(8).h(8)

    rep = semantic_diff(c1, c2, ignore_global_phase=True)
    assert rep.status in {"equivalent", "equivalent_up_to_global_phase"}
    assert rep.method == "symplectic"
    assert rep.max_error_bound == pytest.approx(0.0, abs=1e-12)

    # Non-equivalent cy circuit must be detected as non_equivalent
    c3 = c1.z(9)
    rep_diff = semantic_diff(c1, c3, ignore_global_phase=True)
    assert rep_diff.status == "non_equivalent"
    assert rep_diff.method == "symplectic"


# ---------------------------------------------------------------------------
# Defect 7: ssa_to_openqasm3 avoids register collision with Parameter("q")
# ---------------------------------------------------------------------------


def test_ssa_to_openqasm3_parameter_q_disjoint_register() -> None:
    p_q = Parameter("q")
    c = Circuit(2).rx(p_q, 0).cx(0, 1).rzz(p_q, 0, 1)
    graph = lower_to_ssa(c)
    qasm = ssa_to_openqasm3(graph)

    assert "input float[64] q;" in qasm
    assert "qubit[2] q_reg;" in qasm
    assert "qubit[2] q;" not in qasm

    # Round-trip back to OpenQML IR via universal_convert
    rt_circ = universal_convert(qasm, "openqml", source="openqasm3").output
    u_ref = _circuit_unitary(c.bind({"q": 0.63}))
    u_rt = _circuit_unitary(rt_circ.bind({"q": 0.63}))
    assert _process_fidelity(u_ref, u_rt) == pytest.approx(1.0, abs=1e-10)

    # Also test collision with both "q" and "q_reg"
    p_qreg = Parameter("q_reg")
    c_both = Circuit(2).rx(p_q, 0).ry(p_qreg, 1)
    qasm_both = ssa_to_openqasm3(lower_to_ssa(c_both))
    assert "qubit[2] q_reg_0;" in qasm_both
    rt_both = universal_convert(qasm_both, "openqml", source="openqasm3").output
    assert _process_fidelity(
        _circuit_unitary(c_both.bind({"q": 0.4, "q_reg": 0.9})),
        _circuit_unitary(rt_both.bind({"q": 0.4, "q_reg": 0.9})),
    ) == pytest.approx(1.0, abs=1e-10)


# ---------------------------------------------------------------------------
# Defect 8: export_qir(..., profile="base") rejects reset and post-measure gates
# ---------------------------------------------------------------------------


def test_export_qir_base_profile_rejects_reset_and_post_measure_gates() -> None:
    c_reset = Circuit(1).h(0).reset(0).measure(0, 0)
    with pytest.raises(ValidationError, match="reset"):
        export_qir(c_reset, profile="base")
    # Adaptive profile allows reset
    ir_adaptive_reset = export_qir(c_reset, profile="adaptive")
    assert "__quantum__qis__reset__body" in ir_adaptive_reset

    c_post_meas = Circuit(2).h(0).measure(0, 0).x(1).measure(1, 1)
    with pytest.raises(ValidationError, match="after measurement"):
        export_qir(c_post_meas, profile="base")
    # Adaptive profile allows post-measurement gates
    ir_adaptive_pm = export_qir(c_post_meas, profile="adaptive")
    assert "__quantum__qis__x__body" in ir_adaptive_pm

    # Valid base profile circuit (all gates before terminal measurements) succeeds
    c_valid = Circuit(2).h(0).cx(0, 1).measure(0, 0).measure(1, 1)
    ir_base = export_qir(c_valid, profile="base")
    assert '"qir_profiles"="base_profile"' in ir_base
    assert "__quantum__qis__mz__body" in ir_base
