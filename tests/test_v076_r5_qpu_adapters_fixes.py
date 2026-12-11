"""Regression tests for Round-5 QPU Adapters, Transpile, Hybrid Bridge & Dynamic Lowering fixes."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm

from openqml.errors import ValidationError
from openqml.interop.dynamic_lowering import ClassicalAssignOp, DynamicControlFlowLowerer
from openqml.interop.hybrid_bridge import (
    compile_and_certify_hardware_topology,
    optimize_and_certify_t_depth,
)
from openqml.interop.transpile import BackendTarget, kak_decompose, transpile
from openqml.ir.core import Circuit
from openqml.ir.observables import PauliString
from openqml.ir.parameters import Parameter
from openqml.sim.dense import statevector
from openqml.sim.density import density_matrix


def _z_expectation_on_qubit(rho: np.ndarray, num_qubits: int, target: int) -> float:
    op = np.array([[1.0]], dtype=np.complex128)
    z = np.diag([1.0, -1.0]).astype(np.complex128)
    eye = np.eye(2, dtype=np.complex128)
    for q in range(num_qubits):
        op = np.kron(op, z if q == target else eye)
    return float(np.real(np.trace(rho @ op)))


def _unitary_fidelity_up_to_phase(psi_a: np.ndarray, psi_b: np.ndarray) -> float:
    return float(abs(np.vdot(psi_a, psi_b)))


# ---------------------------------------------------------------------------
# 1. PennyLane multi-measurement qml.cond bit order
# ---------------------------------------------------------------------------


def test_pennylane_multimeasure_cond_preserves_bit_order():
    qml = pytest.importorskip("pennylane")
    from openqml.interop.adapters.pennylane import from_pennylane

    # m0 = 1, m1 = 0 -> (m0 == 1) & (m1 == 0) must fire X(2)
    with qml.tape.QuantumTape() as tape1:
        qml.PauliX(0)
        m0 = qml.measure(0)
        m1 = qml.measure(1)
        qml.cond((m0 == 1) & (m1 == 0), qml.PauliX)(2)
    ir1 = from_pennylane(tape1)
    assert math.isclose(_z_expectation_on_qubit(density_matrix(ir1), 3, 2), -1.0, abs_tol=1e-10)

    # m0 = 1, m1 = 0 -> (m0 == 0) & (m1 == 1) must NOT fire X(2)
    with qml.tape.QuantumTape() as tape2:
        qml.PauliX(0)
        m0 = qml.measure(0)
        m1 = qml.measure(1)
        qml.cond((m0 == 0) & (m1 == 1), qml.PauliX)(2)
    ir2 = from_pennylane(tape2)
    assert math.isclose(_z_expectation_on_qubit(density_matrix(ir2), 3, 2), 1.0, abs_tol=1e-10)

    # 3-measurement asymmetric condition: m0=1, m1=0, m2=0 -> fires X(3)
    with qml.tape.QuantumTape() as tape3:
        qml.PauliX(0)
        m0 = qml.measure(0)
        m1 = qml.measure(1)
        m2 = qml.measure(2)
        qml.cond((m0 == 1) & (m1 == 0) & (m2 == 0), qml.PauliX)(3)
    ir3 = from_pennylane(tape3)
    assert math.isclose(_z_expectation_on_qubit(density_matrix(ir3), 4, 3), -1.0, abs_tol=1e-10)


# ---------------------------------------------------------------------------
# 2. optimize_and_certify_t_depth bound/unbound Expression handling
# ---------------------------------------------------------------------------


def test_optimize_and_certify_t_depth_bound_rz_expression():
    c = Circuit(2).h(0).t(0).cx(0, 1).rz(0.3, 1).cx(0, 1).tdg(0).h(0)
    rep = optimize_and_certify_t_depth(c, PauliString("ZI"))
    assert rep.passed
    assert rep.max_abs_error <= 1e-10
    assert rep.original_t_count >= 3  # T, RZ(0.3), Tdg

    # Clifford-angle RZ(pi/2) should not be counted as T-like
    c_cliff = Circuit(2).h(0).rz(math.pi / 2.0, 0).cx(0, 1)
    rep_cliff = optimize_and_certify_t_depth(c_cliff, PauliString("ZI"))
    assert rep_cliff.passed
    assert rep_cliff.original_t_count == 0


def test_optimize_and_certify_t_depth_unbound_symbolic_rz_raises_validation_error():
    th = Parameter("th")
    c = Circuit(2).h(0).rz(th, 0).cx(0, 1)
    with pytest.raises(ValidationError):
        optimize_and_certify_t_depth(c, PauliString("ZI"))


# ---------------------------------------------------------------------------
# 3. Symbolic ry / u / crx / cry lowering to {cx, rx, rz}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "builder",
    [
        lambda th: Circuit(2).ry(th, 0).cx(0, 1),
        lambda th: Circuit(2).u(th, 0.2, 0.3, 0).cx(0, 1),
        lambda th: Circuit(2).h(0).crx(th, 0, 1),
        lambda th: Circuit(2).h(0).cry(th, 0, 1),
    ],
)
def test_transpile_symbolic_ry_u_crx_cry_to_rx_rz_cx_basis(builder):
    th = Parameter("th")
    circ = builder(th)
    tgt = BackendTarget("rx_rz_cx", 2, ((0, 1),), frozenset({"cx", "rx", "rz"}))
    res = transpile(circ, tgt, optimization_level=0, seed=0)

    emitted_gates = {op.name for op in res.circuit.operations}
    assert emitted_gates.issubset({"cx", "rx", "rz"})

    for angle in (0.73, -1.25):
        sv_orig = np.asarray(statevector(circ.bind({"th": angle})), dtype=np.complex128)
        sv_trans = np.asarray(statevector(res.circuit.bind({"th": angle})), dtype=np.complex128)
        assert math.isclose(_unitary_fidelity_up_to_phase(sv_orig, sv_trans), 1.0, abs_tol=1e-10)


# ---------------------------------------------------------------------------
# 4. compile_and_certify_hardware_topology: unitary matrix & barrier handling
# ---------------------------------------------------------------------------


def test_hardware_topology_preserves_unitary_matrix():
    x_mat = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    c_u1 = Circuit(3).unitary(x_mat, 0).cx(0, 2)
    rep1 = compile_and_certify_hardware_topology(c_u1, PauliString("ZZZ"), topology="linear")
    assert rep1.passed
    assert rep1.max_abs_error <= 1e-10
    assert rep1.original_2q_gates == 1

    # Also test 2Q unitary routed across non-adjacent qubits
    cz_mat = np.diag([1, 1, 1, -1]).astype(np.complex128)
    c_u2 = Circuit(3).h(0).h(2).unitary(cz_mat, 0, 2)
    rep2 = compile_and_certify_hardware_topology(c_u2, PauliString("XIZ"), topology="linear")
    assert rep2.passed
    assert rep2.max_abs_error <= 1e-10
    assert rep2.original_2q_gates == 1


def test_hardware_topology_barrier_not_routed_or_counted_as_2q_gate():
    c_no_bar = Circuit(3).h(0).cx(0, 2)
    c_with_bar = Circuit(3).h(0).barrier(0, 2).cx(0, 2).barrier(0, 1, 2)

    rep_no_bar = compile_and_certify_hardware_topology(
        c_no_bar, PauliString("ZZZ"), topology="linear"
    )
    rep_bar = compile_and_certify_hardware_topology(
        c_with_bar, PauliString("ZZZ"), topology="linear"
    )

    assert rep_bar.passed
    assert rep_bar.original_2q_gates == 1
    assert rep_bar.routed_2q_gates == rep_no_bar.routed_2q_gates
    assert rep_bar.inserted_swaps == rep_no_bar.inserted_swaps
    assert math.isclose(rep_bar.estimated_fidelity, rep_no_bar.estimated_fidelity, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 5. kak_decompose exact global_phase sign alignment
# ---------------------------------------------------------------------------


def _reconstruct_kak(kak) -> np.ndarray:
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    cx, cy, cz = kak.coordinates
    A1, B1 = kak.left_single
    A2, B2 = kak.right_single
    mid = expm(1j * (cx * np.kron(X, X) + cy * np.kron(Y, Y) + cz * np.kron(Z, Z)))
    return np.exp(1j * kak.global_phase) * np.kron(A1, B1) @ mid @ np.kron(A2, B2)


def test_kak_decompose_exact_reconstruction_standard_and_random_u4():
    standard_gates = {
        "I": np.eye(4, dtype=np.complex128),
        "CZ": np.diag([1, 1, 1, -1]).astype(np.complex128),
        "CNOT": np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128
        ),
        "iSWAP": np.array(
            [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=np.complex128
        ),
        "SWAP": np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128
        ),
    }
    for name, U in standard_gates.items():
        U_rec = _reconstruct_kak(kak_decompose(U))
        assert np.allclose(U, U_rec, atol=1e-11), f"KAK reconstruction mismatch for {name}"

    rng = np.random.default_rng(2026)
    for idx in range(20):
        Z_mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        Q, R = np.linalg.qr(Z_mat)
        d = np.diag(R)
        U = Q * (d / np.abs(d))
        U_rec = _reconstruct_kak(kak_decompose(U))
        assert np.allclose(U, U_rec, atol=1e-11), (
            f"KAK reconstruction mismatch for random U(4) #{idx}"
        )


# ---------------------------------------------------------------------------
# 6. DynamicControlFlowLowerer boolean literal classical bit assignments
# ---------------------------------------------------------------------------


def test_dynamic_lowering_parses_true_and_false_bit_assignments():
    lowerer = DynamicControlFlowLowerer()
    prog = lowerer.parse_openqasm3(
        "OPENQASM 3.0;\nqubit[1] q;\nbit[2] c;\nc[0] = true;\nc[1] = false;\n"
    )
    assert prog.operations == (
        ClassicalAssignOp(target=0, op="const", value=1),
        ClassicalAssignOp(target=1, op="const", value=0),
    )

    # Verify simulated semantics: c[0] = true triggers X, c[0] = false does not
    prog_true = lowerer.parse_openqasm3(
        "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nc[0] = true;\nif (c[0] == 1) { x q[0]; }\n"
    )
    counts_true, _ = lowerer.simulate_dynamic(prog_true, shots=64, seed=0)
    assert counts_true == {"1": 64}

    prog_false = lowerer.parse_openqasm3(
        "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nc[0] = false;\nif (c[0] == 1) { x q[0]; }\n"
    )
    counts_false, _ = lowerer.simulate_dynamic(prog_false, shots=64, seed=0)
    assert counts_false == {"0": 64}


def test_from_pennylane_preserves_conditional_global_phase_in_block():
    import pennylane as qml

    from openqml.interop.adapters.pennylane import from_pennylane

    with qml.tape.QuantumTape() as tape:
        qml.Hadamard(0)
        m = qml.measure(0)
        qml.cond(m, qml.GlobalPhase)(np.pi / 2, wires=[1])
    circ = from_pennylane(tape)
    blk_phases = [
        b.global_phase.constant for op in circ.operations if op.name == "if_else" for b in op.blocks
    ]
    assert abs(circ.global_phase.constant) < 1e-12
    assert any(abs(ph + np.pi / 2) < 1e-12 for ph in blk_phases)
