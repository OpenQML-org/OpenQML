"""Round-4 regression tests for QPU FTQC, lattice surgery, and semantic equivalence fixes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml import Circuit, CircuitBuilder, Parameter
from openqml.interop import ftqc_lattice, gate_synthesis, qasm_roundtrip
from openqml.interop.semantic_diff import semantic_diff
from openqml.ir.observables import PauliString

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


def _pauli_rotation_matrix(label: str, angle: float) -> np.ndarray:
    p_mat = _pauli_matrix(label)
    dim = p_mat.shape[0]
    return (
        math.cos(angle / 2.0) * np.eye(dim, dtype=np.complex128)
        - 1.0j * math.sin(angle / 2.0) * p_mat
    )


# 1. semantic_diff Tier 4 dense observable verification


def test_semantic_diff_tier4_dense_observables_equivalent() -> None:
    b1 = CircuitBuilder(3)
    b1.ccx(0, 1, 2).h(2)
    b2 = CircuitBuilder(3)
    b2.ccx(0, 1, 2).x(2)
    c1, c2 = b1.build(), b2.build()

    # Both ZII and IZI commute with trailing H(2)/X(2), so U1^dag O U1 == U2^dag O U2.
    rep = semantic_diff(c1, c2, observables=["ZII", PauliString("IZI")])
    assert rep.status == "equivalent_up_to_global_phase"
    assert rep.method == "dense"
    assert rep.max_error_bound < 1e-12
    assert rep.witness is None


def test_semantic_diff_tier4_dense_observables_non_equivalent_witness() -> None:
    b1 = CircuitBuilder(3)
    b1.ccx(0, 1, 2).h(2)
    b2 = CircuitBuilder(3)
    b2.ccx(0, 1, 2).x(2)
    c1, c2 = b1.build(), b2.build()

    # ZII matches, IIZ violates; witness should report first violating observable IIZ.
    rep = semantic_diff(c1, c2, observables=["ZII", "IIZ", "IIX"])
    assert rep.status == "non_equivalent"
    assert rep.method == "dense"
    assert rep.witness is not None
    assert rep.witness["probe_pauli"] == "IIZ"
    assert rep.max_error_bound > 1.0

    # Without observables, full unitary check still reports non_equivalent.
    rep_full = semantic_diff(c1, c2)
    assert rep_full.status == "non_equivalent"


# 2. _CliffordPauliFrame signed Aaronson-Gottesman conjugation & LatticeSurgeryCompiler


def test_lattice_surgery_signed_single_qubit_rotations() -> None:
    comp = ftqc_lattice.LatticeSurgeryCompiler()

    r_t = comp.compile(CircuitBuilder(1).t(0).build())
    r_xt = comp.compile(CircuitBuilder(1).x(0).t(0).build())
    r_sht = comp.compile(CircuitBuilder(1).s(0).h(0).t(0).build())
    r_sdght = comp.compile(CircuitBuilder(1).sdg(0).h(0).t(0).build())
    r_sxt = comp.compile(CircuitBuilder(1).sx(0).t(0).build())
    r_sxdgt = comp.compile(CircuitBuilder(1).sxdg(0).t(0).build())

    assert r_t.instructions[0].pauli_string == "Z"
    assert math.isclose(r_t.instructions[0].angle, math.pi / 4.0)

    assert r_xt.instructions[0].pauli_string == "Z"
    assert math.isclose(r_xt.instructions[0].angle, -math.pi / 4.0)

    assert r_sht.instructions[0].pauli_string == "Y"
    assert math.isclose(r_sht.instructions[0].angle, -math.pi / 4.0)

    assert r_sdght.instructions[0].pauli_string == "Y"
    assert math.isclose(r_sdght.instructions[0].angle, math.pi / 4.0)

    assert r_sxt.instructions[0].pauli_string == "Y"
    assert math.isclose(r_sxt.instructions[0].angle, math.pi / 4.0)

    assert r_sxdgt.instructions[0].pauli_string == "Y"
    assert math.isclose(r_sxdgt.instructions[0].angle, -math.pi / 4.0)


@pytest.mark.parametrize("gate", ["id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg"])
def test_clifford_pauli_frame_all_1q_gates_exact_matrix(gate: str) -> None:
    for q in (0, 1):
        b = CircuitBuilder(2)
        getattr(b, gate)(q)
        u_mat = gate_synthesis.circuit_to_unitary(b.build())
        frame = ftqc_lattice._CliffordPauliFrame(2)
        frame.apply_clifford_gate(gate, (q,))
        for p0 in "IXYZ":
            for p1 in "IXYZ":
                if p0 == "I" and p1 == "I":
                    continue
                ops = tuple((i, ch) for i, ch in enumerate((p0, p1)) if ch != "I")
                sign, p_out, _ = frame.conjugate_pauli(ops)
                expected = u_mat.conj().T @ _pauli_matrix(p0 + p1) @ u_mat
                actual = sign * _pauli_matrix(p_out)
                assert np.allclose(expected, actual, atol=1e-12)


@pytest.mark.parametrize("gate", ["cx", "cz", "cy", "swap", "iswap"])
def test_clifford_pauli_frame_all_2q_gates_exact_matrix(gate: str) -> None:
    for q0, q1 in ((0, 1), (1, 0)):
        b = CircuitBuilder(2)
        getattr(b, gate)(q0, q1)
        u_mat = gate_synthesis.circuit_to_unitary(b.build())
        frame = ftqc_lattice._CliffordPauliFrame(2)
        frame.apply_clifford_gate(gate, (q0, q1))
        for p0 in "IXYZ":
            for p1 in "IXYZ":
                if p0 == "I" and p1 == "I":
                    continue
                ops = tuple((i, ch) for i, ch in enumerate((p0, p1)) if ch != "I")
                sign, p_out, _ = frame.conjugate_pauli(ops)
                expected = u_mat.conj().T @ _pauli_matrix(p0 + p1) @ u_mat
                actual = sign * _pauli_matrix(p_out)
                assert np.allclose(expected, actual, atol=1e-12)


@pytest.mark.parametrize("num_qubits", [2, 3])
def test_lattice_surgery_random_clifford_plus_rotations_exact_unitary(num_qubits: int) -> None:
    comp = ftqc_lattice.LatticeSurgeryCompiler()
    rng = np.random.default_rng(100 + num_qubits)
    cliff_1q = ["id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg"]
    cliff_2q = ["cx", "cz", "cy", "swap", "iswap"]

    for _ in range(15):
        b = CircuitBuilder(num_qubits)
        c_cliff = CircuitBuilder(num_qubits)
        for _ in range(12):
            kind = str(
                rng.choice(
                    ["cliff1", "cliff2", "t", "tdg", "rx", "ry", "rz", "rxx", "ryy", "rzz", "crot"]
                )
            )
            if kind == "cliff1":
                g = str(rng.choice(cliff_1q))
                q = int(rng.integers(0, num_qubits))
                getattr(b, g)(q)
                getattr(c_cliff, g)(q)
            elif kind == "cliff2":
                g = str(rng.choice(cliff_2q))
                q0, q1 = rng.choice(num_qubits, size=2, replace=False)
                getattr(b, g)(int(q0), int(q1))
                getattr(c_cliff, g)(int(q0), int(q1))
            elif kind == "t":
                b.t(int(rng.integers(0, num_qubits)))
            elif kind == "tdg":
                b.tdg(int(rng.integers(0, num_qubits)))
            elif kind in ("rx", "ry", "rz"):
                ang = float(rng.uniform(-math.pi, math.pi))
                getattr(b, kind)(ang, int(rng.integers(0, num_qubits)))
            elif kind in ("rxx", "ryy", "rzz"):
                q0, q1 = rng.choice(num_qubits, size=2, replace=False)
                ang = float(rng.uniform(-math.pi, math.pi))
                getattr(b, kind)(ang, int(q0), int(q1))
            else:
                g = str(rng.choice(["rx", "ry", "rz"]))
                ang = float(rng.choice([-math.pi, -math.pi / 2.0, math.pi / 2.0, math.pi]))
                q = int(rng.integers(0, num_qubits))
                getattr(b, g)(ang, q)
                getattr(c_cliff, g)(ang, q)

        circ = b.build()
        res = comp.compile(circ)

        dim = 1 << num_qubits
        u_rot = np.eye(dim, dtype=np.complex128)
        for inst in res.instructions:
            if inst.opcode in ("MAGIC_STATE_INJECTION", "SYNTHESIZED_ROTATION"):
                assert inst.angle is not None
                u_rot = _pauli_rotation_matrix(inst.pauli_string, inst.angle) @ u_rot

        u_cliff = gate_synthesis.circuit_to_unitary(c_cliff.build())
        u_reconstructed = u_cliff @ u_rot
        u_exact = gate_synthesis.circuit_to_unitary(circ)
        overlap = abs(np.trace(u_exact.conj().T @ u_reconstructed)) / dim
        assert math.isclose(overlap, 1.0, abs_tol=1e-10)


def test_lattice_surgery_symbolic_rotation_under_negative_sign() -> None:
    theta = Parameter("theta")
    circ = CircuitBuilder(1).x(0).rz(theta, 0).build()
    res = ftqc_lattice.LatticeSurgeryCompiler().compile(circ)
    assert res.instructions[0].pauli_string == "Z"
    assert res.instructions[0].angle is None


# 3. qasm_roundtrip verify_cross_framework_roundtrip fidelity_threshold=1.0


def test_qasm_roundtrip_fidelity_threshold_one_inclusive() -> None:
    rep_empty = qasm_roundtrip.verify_cross_framework_roundtrip(
        Circuit(1), basis=("rz", "sx", "x", "cx"), fidelity_threshold=1.0
    )
    assert rep_empty.process_fidelity == 1.0
    assert rep_empty.is_equivalent is True

    native_cx = CircuitBuilder(2).x(0).cx(0, 1).build()
    rep_cx = qasm_roundtrip.verify_cross_framework_roundtrip(
        native_cx,
        basis=("rz", "sx", "x", "cx"),
        dialects=("openqml",),
        fidelity_threshold=1.0,
    )
    assert rep_cx.process_fidelity == 1.0
    assert rep_cx.is_equivalent is True
