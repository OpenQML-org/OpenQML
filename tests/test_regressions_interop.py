"""Regression tests for cross-framework interop, lowering, and transpilation."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ResourceError, ValidationError
from openqml.interop.hybrid_bridge import UniversalHybridBridge
from openqml.interop.qasm31 import GateModifier, GateModifierLowerer
from openqml.sim.dense import statevector

transpile_mod = importlib.import_module("openqml.interop.transpile")


def _circuit_unitary(circuit: oq.Circuit) -> np.ndarray:
    n = circuit.num_qubits
    dim = 1 << n
    cols = []
    for idx in range(dim):
        prep = oq.Circuit(n)
        for q in range(n):
            if (idx >> (n - 1 - q)) & 1:
                prep = prep.x(q)
        full = oq.Circuit(
            n,
            operations=prep.operations + circuit.operations,
            global_phase=circuit.global_phase,
        )
        cols.append(statevector(full))
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# 1. Qiskit _pauli_operator small-term hook compatibility & symplectic path
# ---------------------------------------------------------------------------


def test_qiskit_pauli_operator_uses_from_list_for_small_and_symplectic_for_large(monkeypatch):
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import SparsePauliOp

    from openqml.interop.adapters.qiskit import _pauli_operator

    calls: list[int] = []
    original = SparsePauliOp.from_list

    def tracked_from_list(data, *args, **kwargs):
        calls.append(len(data))
        return original(data, *args, **kwargs)

    monkeypatch.setattr(SparsePauliOp, "from_list", tracked_from_list)

    small_single = oq.PauliString("Z", 1.5)
    op_single = _pauli_operator(small_single, 1)
    assert calls == [1]
    assert np.allclose(op_single.to_matrix(), np.diag([1.5, -1.5]))

    small_ham = oq.Hamiltonian(
        tuple(oq.PauliString("XY" if i % 2 == 0 else "ZZ", 0.25 * (i + 1)) for i in range(8))
    )
    op_small = _pauli_operator(small_ham, 2)
    assert calls == [1, 8]
    expected_small = original([(t.paulis[::-1], t.coefficient) for t in small_ham.terms])
    assert np.allclose(op_small.to_matrix(), expected_small.to_matrix())

    large_ham = oq.Hamiltonian(
        tuple(oq.PauliString("IZ" if i % 2 == 0 else "XI", 0.1 * (i + 1)) for i in range(12))
    )
    op_large = _pauli_operator(large_ham, 2)
    assert calls == [1, 8]  # Large Hamiltonian uses symplectic fast path
    expected_large = original([(t.paulis[::-1], t.coefficient) for t in large_ham.terms])
    assert np.allclose(op_large.to_matrix(), expected_large.to_matrix())


# ---------------------------------------------------------------------------
# 2. UniversalHybridBridge.quantum_fisher_report ResourceError handling
# ---------------------------------------------------------------------------


def test_hybrid_bridge_quantum_fisher_report_handles_resource_error(monkeypatch):
    a = oq.Parameter("a")
    circuit = oq.Circuit(2).ry(a, 0).cx(0, 1)

    mps_bridge = UniversalHybridBridge(circuit, backend="mps")

    def raise_resource_error(*args, **kwargs):
        raise ResourceError("dense statevector exceeds memory budget")

    monkeypatch.setattr("openqml.sim.dense.statevector", raise_resource_error)

    report = mps_bridge.quantum_fisher_report([0.4])
    assert report["backend"] == "mps"
    assert report["cfim"] is None
    assert report["qfim_dominates_cfim"] is None
    assert report["classical_cramer_rao_bound"] is None
    assert report["qfim"].shape == (1, 1)

    dense_bridge = UniversalHybridBridge(circuit, backend="dense")
    with pytest.raises(ResourceError):
        dense_bridge.quantum_fisher_report([0.4])


# ---------------------------------------------------------------------------
# 3. Cirq adapter parameterized open-controlled (control_values=[0]) rotations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gate_factory",
    [
        lambda sym: __import__("cirq").rx(sym),
        lambda sym: __import__("cirq").ry(sym),
        lambda sym: __import__("cirq").rz(sym),
        lambda sym: __import__("cirq").X ** sym,
        lambda sym: __import__("cirq").Y ** sym,
        lambda sym: __import__("cirq").Z ** sym,
    ],
    ids=["rx", "ry", "rz", "X**theta", "Y**theta", "Z**theta"],
)
def test_cirq_open_controlled_parameterized_rotations_exact_unitary(gate_factory):
    cirq = pytest.importorskip("cirq")
    sympy = pytest.importorskip("sympy")

    from openqml.interop.adapters.cirq import from_cirq

    theta = sympy.Symbol("theta")
    q0, q1 = cirq.LineQubit.range(2)
    gate = gate_factory(theta).controlled(control_values=[0])
    cirq_circuit = cirq.Circuit(gate.on(q0, q1))

    ir_circuit = from_cirq(cirq_circuit, qubit_order=(q0, q1))
    assert "theta" in ir_circuit.parameters

    for val in (0.37, -1.23, 2.41):
        resolved_cirq = cirq.resolve_parameters(cirq_circuit, {"theta": val})
        expected_u = cirq.unitary(resolved_cirq)
        actual_u = _circuit_unitary(ir_circuit.bind({"theta": val}))
        assert np.allclose(actual_u, expected_u, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. GateModifierLowerer.lower_circuit fractional pow() on single-gate circuits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exponent", [0.5, -0.25, 1.5])
def test_qasm31_lower_circuit_fractional_pow_single_gate(exponent):
    lowerer = GateModifierLowerer()
    base = oq.Circuit(1, global_phase=0.4).rx(1.2, 0)
    u_base = _circuit_unitary(base)
    evals, evecs = np.linalg.eig(u_base)
    # Use principal branch consistent with unitary_power for op and linear scaling for global_phase
    op_u = _circuit_unitary(oq.Circuit(1).rx(1.2, 0))
    from openqml.interop.qasm31 import unitary_power

    expected_u = np.exp(1.0j * 0.4 * exponent) * unitary_power(op_u, exponent)

    # Uncontrolled fractional pow
    lowered = lowerer.lower_circuit(base, [GateModifier("pow", exponent=exponent)])
    assert np.allclose(_circuit_unitary(lowered), expected_u, atol=1e-11)

    # Controlled (ctrl) fractional pow
    ctrl_lowered = lowerer.lower_circuit(
        base,
        [GateModifier("ctrl", num_controls=1), GateModifier("pow", exponent=exponent)],
        control_wires=(1,),
    )
    # Qubit 0 is target, qubit 1 is control -> |q0 q1> ordering
    ctrl_u = _circuit_unitary(ctrl_lowered)
    expected_ctrl = np.eye(4, dtype=np.complex128)
    for r in range(2):
        for c_idx in range(2):
            expected_ctrl[2 * r + 1, 2 * c_idx + 1] = expected_u[r, c_idx]
    assert np.allclose(ctrl_u, expected_ctrl, atol=1e-11)

    # Open-controlled (negctrl) fractional pow
    negctrl_lowered = lowerer.lower_circuit(
        base,
        [GateModifier("negctrl", num_controls=1), GateModifier("pow", exponent=exponent)],
        control_wires=(1,),
    )
    negctrl_u = _circuit_unitary(negctrl_lowered)
    expected_negctrl = np.eye(4, dtype=np.complex128)
    for r in range(2):
        for c_idx in range(2):
            expected_negctrl[2 * r, 2 * c_idx] = expected_u[r, c_idx]
    assert np.allclose(negctrl_u, expected_negctrl, atol=1e-11)


def test_qasm31_lower_circuit_fractional_pow_multi_gate_still_raises():
    lowerer = GateModifierLowerer()
    multi = oq.Circuit(1).h(0).rz(0.5, 0)
    with pytest.raises(ValidationError, match="Fractional pow"):
        lowerer.lower_circuit(multi, [GateModifier("pow", exponent=0.5)])


# ---------------------------------------------------------------------------
# 5. transpile() global phase preservation across all basis families
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "basis_gates"),
    [
        ("ibm_heron", frozenset({"cz", "rz", "sx", "x"})),
        ("clifford_rz", frozenset({"cx", "h", "rz"})),
        ("ionq_forte", frozenset({"rxx", "rz", "rx", "ry"})),
        ("rigetti", frozenset({"cz", "rx", "rz"})),
        ("google_willow", frozenset({"cz", "rz", "rx", "ry"})),
        ("ibm_eagle_ecr", frozenset({"ecr", "rz", "sx", "x"})),
        ("iswap_rx_ry", frozenset({"iswap", "rx", "ry"})),
        ("rzz_u", frozenset({"rzz", "u"})),
        ("sx_rz_no_x", frozenset({"cz", "rz", "sx"})),
    ],
)
@pytest.mark.parametrize("optimization_level", [0, 2])
def test_transpile_preserves_global_phase_across_bases(name, basis_gates, optimization_level):
    rng = np.random.default_rng(123)
    mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q_mat, r_mat = np.linalg.qr(mat)
    u4 = q_mat @ np.diag(np.exp(1j * np.angle(np.diag(r_mat))))

    circuit = (
        oq.Circuit(3, global_phase=0.37)
        .h(0)
        .s(1)
        .t(2)
        .rx(0.7, 0)
        .ry(1.3, 1)
        .rz(-0.9, 2)
        .p(0.45, 0)
        .u(0.6, 1.1, -0.4, 1)
        .cx(0, 1)
        .cz(1, 2)
        .cp(0.8, 0, 1)
        .rzz(0.5, 1, 2)
        .rxx(-0.3, 0, 1)
        .iswap(0, 1)
        .unitary(u4, 1, 2)
    )
    target = transpile_mod.BackendTarget(
        name=name,
        num_qubits=3,
        coupling_edges=((0, 1), (1, 2), (0, 2)),
        basis_gates=basis_gates,
    )
    result = transpile_mod.transpile(
        circuit,
        target,
        optimization_level=optimization_level,
        routing_trials=1,
        seed=0,
    )
    assert result.initial_layout == {0: 0, 1: 1, 2: 2}
    assert result.final_layout == {0: 0, 1: 1, 2: 2}

    diff = oq.semantic_diff(circuit, result.circuit)
    assert diff.status == "equivalent", f"{name} opt={optimization_level}: {diff}"
    assert diff.global_phase_diff < 1e-10
    assert diff.max_error_bound < 1e-10


def test_transpile_preserves_global_phase_symbolic_and_prove_equivalence():
    a, b = oq.Parameter("a"), oq.Parameter("b")
    sym_circuit = (
        oq.Circuit(2, global_phase=0.2)
        .h(0)
        .rx(a, 0)
        .ry(b, 1)
        .p(a, 1)
        .u(a, b, 0.3, 0)
        .cx(0, 1)
        .cp(b, 0, 1)
    )
    for name, basis_gates in (
        ("ibm_heron", frozenset({"cz", "rz", "sx", "x"})),
        ("ionq_forte", frozenset({"rxx", "rz", "rx", "ry"})),
        ("rzz_u", frozenset({"rzz", "u"})),
    ):
        target = transpile_mod.BackendTarget(
            name=name,
            num_qubits=2,
            coupling_edges=((0, 1),),
            basis_gates=basis_gates,
        )
        res = transpile_mod.transpile(sym_circuit, target, optimization_level=2, routing_trials=1)
        for binds in ({"a": 0.41, "b": -1.17}, {"a": 2.3, "b": 0.85}):
            diff = oq.semantic_diff(sym_circuit.bind(binds), res.circuit.bind(binds))
            assert diff.status == "equivalent"
            assert diff.global_phase_diff < 1e-10

    # Phase-sensitive prove_equivalence on Clifford+RZ circuit
    bell = oq.Circuit(2, global_phase=math.pi / 3).h(0).cx(0, 1)
    clifford_target = transpile_mod.BackendTarget(
        name="clifford_rz",
        num_qubits=2,
        coupling_edges=((0, 1),),
        basis_gates=frozenset({"cx", "h", "rz"}),
    )
    bell_res = transpile_mod.transpile(
        bell, clifford_target, optimization_level=2, routing_trials=1
    )
    proof = oq.prove_equivalence(bell, bell_res.circuit)
    assert proof.proven
