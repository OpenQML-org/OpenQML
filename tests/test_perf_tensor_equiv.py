"""Correctness, scaling, and performance tests for tensor-network equivalence checking."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.interop.tensor_equiv import (
    CircuitEquivalenceChecker,
    EquivalenceReport,
    LightConeReport,
    _circuit_unitary_tensor,
    lightcone_reduce,
)
from openqml.ir.core import Circuit
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.ir.parameters import Parameter
from openqml.sim.dense import _gate_matrix, _TensorOps


def _ref_circuit_unitary(circuit: Circuit) -> np.ndarray:
    """Reference tensordot unitary contraction for small circuits."""
    n = circuit.num_qubits
    dim = 1 << n
    ops_backend = _TensorOps("numpy")
    u_tensor = np.eye(dim, dtype=np.complex128).reshape((2,) * (2 * n))
    for op in circuit.operations:
        if op.name in {"id", "barrier"}:
            continue
        k = len(op.qubits)
        params = [float(p.evaluate({})) for p in op.params]
        gate_mat = np.asarray(
            _gate_matrix(op.name, params, ops_backend, op.matrix),
            dtype=np.complex128,
        ).reshape((2,) * (2 * k))
        contracted = np.tensordot(
            gate_mat,
            u_tensor,
            axes=(list(range(k, 2 * k)), list(op.qubits)),
        )
        u_tensor = np.moveaxis(contracted, list(range(k)), list(op.qubits))
    phase = float(circuit.global_phase.evaluate({}))
    if phase != 0.0:
        u_tensor = u_tensor * np.exp(1.0j * phase)
    return u_tensor.reshape(dim, dim)


def _ref_unitary_metrics(c_a: Circuit, c_b: Circuit) -> tuple[float, float, float]:
    """Reference (process_fidelity, global_phase_diff, operator_norm_diff)."""
    dim = 1 << c_a.num_qubits
    u_a = _ref_circuit_unitary(c_a)
    u_b = _ref_circuit_unitary(c_b)
    tau = np.vdot(u_a, u_b)
    f_pro = min(1.0, float((abs(tau) / dim) ** 2))
    phase = float(np.angle(tau)) if abs(tau) > 1e-15 else 0.0
    delta = u_b - np.exp(1.0j * phase) * u_a
    svals = np.linalg.svd(delta, compute_uv=False)
    return f_pro, phase, float(svals[0])


def _make_brickwork(n: int, layers: int = 3, *, seed: int = 0) -> Circuit:
    rng = np.random.default_rng(seed)
    c = Circuit(n)
    for layer in range(layers):
        for q in range(n):
            c = c.ry(float(rng.uniform(0.1, 2.0)), q)
            c = c.rz(float(rng.uniform(0.1, 2.0)), q)
        for q in range(layer % 2, n - 1, 2):
            c = c.cx(q, q + 1)
    return c


def test_strict_lazy_imports_subprocess() -> None:
    code = (
        "import sys; "
        "import openqml, openqml.interop, openqml.interop.tensor_equiv; "
        "bad = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_circuit_unitary_tensor_exact_match_rich_gates() -> None:
    c = (
        Circuit(4, global_phase=0.42)
        .h(0)
        .rx(0.31, 1)
        .ry(-0.77, 2)
        .rz(1.13, 3)
        .cx(0, 2)
        .cx(3, 1)
        .cz(1, 2)
        .cy(2, 0)
        .swap(3, 0)
        .iswap(1, 3)
        .cp(0.55, 2, 1)
        .crx(0.41, 0, 3)
        .cry(-0.29, 3, 2)
        .crz(0.83, 1, 0)
        .rxx(0.22, 0, 1)
        .ryy(-0.35, 2, 3)
        .rzz(0.64, 3, 1)
        .ccx(0, 2, 3)
        .cswap(1, 3, 0)
        .u(0.5, 0.7, -0.3, 2)
    )
    got = _circuit_unitary_tensor(c)
    ref = _ref_circuit_unitary(c)
    assert np.allclose(got, ref, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4, 5])
def test_exact_equivalence_vs_reference_identical_and_rewritten(n_qubits: int) -> None:
    checker = CircuitEquivalenceChecker(atol=1e-8, seed=7)
    base = _make_brickwork(n_qubits, layers=3, seed=10 + n_qubits)

    # Identical with non-zero global phase
    shifted = Circuit(n_qubits, operations=base.operations, global_phase=0.63)
    rep = checker.check_unitary_equivalence(base, shifted)
    ref_f, ref_ph, ref_op = _ref_unitary_metrics(base, shifted)
    assert rep.equivalent is True
    assert rep.process_fidelity == pytest.approx(ref_f, abs=1e-12)
    assert rep.global_phase_diff == pytest.approx(ref_ph, abs=1e-12)
    assert rep.operator_norm_diff == pytest.approx(ref_op, abs=1e-12)
    assert rep.witness_state is None

    # Local 1-qubit identity rewrites + global phase
    rewritten = Circuit(n_qubits, operations=base.operations, global_phase=-0.45)
    rewritten = rewritten.h(0).z(0).h(0).x(0).s(0).s(0).z(0)
    if n_qubits >= 2:
        rewritten = rewritten.cx(0, 1).h(1).cz(0, 1).h(1)
    rep_rw = checker.check_unitary_equivalence(base, rewritten)
    ref_f2, ref_ph2, ref_op2 = _ref_unitary_metrics(base, rewritten)
    assert rep_rw.equivalent is True
    assert rep_rw.process_fidelity == pytest.approx(ref_f2, abs=1e-12)
    assert rep_rw.global_phase_diff == pytest.approx(ref_ph2, abs=1e-12)
    assert rep_rw.operator_norm_diff == pytest.approx(ref_op2, abs=1e-12)


def test_exact_equivalence_reordered_commuting_layers() -> None:
    checker = CircuitEquivalenceChecker(atol=1e-8)
    c_a = (
        Circuit(4)
        .rx(0.4, 0)
        .ry(0.5, 1)
        .rz(0.6, 2)
        .h(3)
        .cx(0, 1)
        .cz(2, 3)
        .s(0)
        .t(2)
    )
    c_b = (
        Circuit(4)
        .h(3)
        .rz(0.6, 2)
        .ry(0.5, 1)
        .rx(0.4, 0)
        .cz(2, 3)
        .cx(0, 1)
        .t(2)
        .s(0)
    )
    rep = checker.check_unitary_equivalence(c_a, c_b)
    assert rep.equivalent is True
    assert rep.process_fidelity == pytest.approx(1.0, abs=1e-12)
    assert rep.operator_norm_diff == pytest.approx(0.0, abs=1e-12)
    assert rep.details["method"] == "structural_cancellation"


@pytest.mark.parametrize("n_qubits", [2, 3, 4, 5])
def test_exact_non_equivalence_metrics_and_witness(n_qubits: int) -> None:
    checker = CircuitEquivalenceChecker(atol=1e-8, seed=11)
    c_a = _make_brickwork(n_qubits, layers=3, seed=100 + n_qubits)
    c_b = _make_brickwork(n_qubits, layers=3, seed=200 + n_qubits)

    rep = checker.check_unitary_equivalence(c_a, c_b)
    ref_f, ref_ph, ref_op = _ref_unitary_metrics(c_a, c_b)
    assert rep.equivalent is False
    assert rep.process_fidelity == pytest.approx(ref_f, abs=1e-12)
    assert rep.global_phase_diff == pytest.approx(ref_ph, abs=1e-12)
    assert rep.operator_norm_diff == pytest.approx(ref_op, abs=1e-12)
    assert rep.max_error == pytest.approx(ref_op, abs=1e-12)
    assert rep.witness_state is not None
    assert rep.witness_state.shape == (1 << n_qubits,)
    assert np.linalg.norm(rep.witness_state) == pytest.approx(1.0, abs=1e-12)

    u_a = _ref_circuit_unitary(c_a)
    u_b = _ref_circuit_unitary(c_b)
    delta = u_b - np.exp(1.0j * rep.global_phase_diff) * u_a
    achieved = float(np.linalg.norm(delta @ rep.witness_state))
    assert achieved == pytest.approx(rep.operator_norm_diff, abs=1e-11)


def test_exact_non_equivalence_with_shared_prefix_suffix_and_witness() -> None:
    checker = CircuitEquivalenceChecker(atol=1e-8)
    prefix = _make_brickwork(5, layers=2, seed=55)
    suffix = _make_brickwork(5, layers=2, seed=56)

    c_a = Circuit(5, operations=prefix.operations + suffix.operations)
    c_b = Circuit(
        5,
        operations=prefix.operations + Circuit(5).rx(0.45, 2).operations + suffix.operations,
    )

    rep = checker.check_unitary_equivalence(c_a, c_b)
    ref_f, ref_ph, ref_op = _ref_unitary_metrics(c_a, c_b)
    assert rep.equivalent is False
    assert rep.process_fidelity == pytest.approx(ref_f, abs=1e-12)
    assert rep.global_phase_diff == pytest.approx(ref_ph, abs=1e-12)
    assert rep.operator_norm_diff == pytest.approx(ref_op, abs=1e-12)
    assert rep.witness_state is not None

    u_a = _ref_circuit_unitary(c_a)
    u_b = _ref_circuit_unitary(c_b)
    delta = u_b - np.exp(1.0j * rep.global_phase_diff) * u_a
    assert float(np.linalg.norm(delta @ rep.witness_state)) == pytest.approx(
        rep.operator_norm_diff, abs=1e-11
    )


def test_parameterized_bindings_modes() -> None:
    checker = CircuitEquivalenceChecker(atol=1e-8, n_random_params=4, seed=123)
    theta = Parameter("theta")
    phi = Parameter("phi")

    c_a = Circuit(2).rx(theta, 0).rz(phi, 1).cx(0, 1)
    c_b = Circuit(2).rx(theta, 0).rz(phi, 1).h(1).cz(0, 1).h(1)

    rep_auto = checker.check_unitary_equivalence(c_a, c_b)
    assert rep_auto.equivalent is True
    assert rep_auto.details["tested_bindings"] == 4

    rep_partial = checker.check_unitary_equivalence(c_a, c_b, bindings={"theta": 0.5})
    assert rep_partial.equivalent is True
    assert rep_partial.details["tested_bindings"] == 4

    rep_seq = checker.check_unitary_equivalence(
        c_a,
        c_b,
        bindings=[{"theta": 0.2, "phi": 0.7}, {"theta": 1.1, "phi": -0.4}],
    )
    assert rep_seq.equivalent is True
    assert rep_seq.details["tested_bindings"] == 2

    with pytest.raises(ValidationError):
        checker.check_unitary_equivalence(c_a, c_b, bindings=[{"theta": 0.2}])


@pytest.mark.parametrize("n_qubits", [100, 500, 1000])
def test_unlimited_qubit_structural_and_miter_cancellation(n_qubits: int) -> None:
    checker = CircuitEquivalenceChecker(atol=1e-8)
    c_a = Circuit(n_qubits)
    for q in range(n_qubits):
        c_a = c_a.ry(0.2 + 0.001 * q, q)
    for q in range(0, n_qubits - 1, 2):
        c_a = c_a.cx(q, q + 1)
    for q in range(1, n_qubits - 1, 2):
        c_a = c_a.cz(q, q + 1)

    # Identical circuit with global phase
    c_id = Circuit(n_qubits, operations=c_a.operations, global_phase=0.81)
    rep_id = checker.check_unitary_equivalence(c_a, c_id)
    assert rep_id.equivalent is True
    assert rep_id.process_fidelity == pytest.approx(1.0, abs=1e-12)
    assert rep_id.global_phase_diff == pytest.approx(0.81, abs=1e-12)
    assert rep_id.operator_norm_diff == pytest.approx(0.0, abs=1e-12)

    # Locally rewritten circuit (1-qubit gate fusion + self-inverse cancellation)
    c_rw = Circuit(n_qubits, operations=c_a.operations, global_phase=-0.25)
    c_rw = c_rw.h(0).z(0).h(0).x(0).rz(0.3, n_qubits - 1).rz(-0.3, n_qubits - 1)
    rep_rw = checker.check_unitary_equivalence(c_a, c_rw)
    assert rep_rw.equivalent is True
    assert rep_rw.process_fidelity == pytest.approx(1.0, abs=1e-12)
    assert rep_rw.global_phase_diff == pytest.approx(-0.25, abs=1e-12)
    assert rep_rw.operator_norm_diff == pytest.approx(0.0, abs=1e-12)

    # Localized 1-qubit perturbation on a 100..1000-qubit circuit: exact F_pro and op_norm!
    c_pert = c_a.rz(math.pi / 2.0, n_qubits // 2)
    rep_pert = checker.check_unitary_equivalence(c_a, c_pert)
    assert rep_pert.equivalent is False
    assert rep_pert.process_fidelity == pytest.approx(0.5, abs=1e-12)
    assert rep_pert.operator_norm_diff == pytest.approx(2.0 * math.sin(math.pi / 8.0), abs=1e-12)
    assert rep_pert.witness_state is None


@pytest.mark.parametrize("n_qubits", [100, 500, 1000])
def test_unlimited_qubit_clifford_pauli_propagation(n_qubits: int) -> None:
    checker = CircuitEquivalenceChecker(atol=1e-8)
    c_a = Circuit(n_qubits)
    c_b = Circuit(n_qubits)
    for q in range(n_qubits):
        c_a = c_a.h(q)
        c_b = c_b.h(q)
    for q in range(n_qubits - 1):
        c_a = c_a.cx(q, q + 1)
        c_b = c_b.h(q + 1).cz(q, q + 1).h(q + 1)
    for q in range(n_qubits):
        c_a = c_a.s(q)
        c_b = c_b.s(q)

    rep_eq = checker.check_unitary_equivalence(c_a, c_b)
    assert rep_eq.equivalent is True
    assert rep_eq.process_fidelity == pytest.approx(1.0, abs=1e-12)
    assert rep_eq.operator_norm_diff == pytest.approx(0.0, abs=1e-12)
    assert rep_eq.details["method"] == "pauli_propagation"

    # Inject a non-equivalent Clifford fault in the middle of the chain
    c_bad = c_b.x(n_qubits // 2)
    rep_neq = checker.check_unitary_equivalence(c_a, c_bad)
    assert rep_neq.equivalent is False
    assert rep_neq.operator_norm_diff > 0.5


def test_clifford_rotations_and_iswap_large_n() -> None:
    checker = CircuitEquivalenceChecker(atol=1e-8)
    n = 64
    c_a = Circuit(n)
    c_b = Circuit(n)
    for q in range(n):
        c_a = c_a.rx(math.pi / 2.0, q)
        c_b = c_b.sx(q)
    for q in range(0, n - 1, 2):
        c_a = c_a.iswap(q, q + 1)
        c_b = c_b.iswap(q, q + 1)
    for q in range(1, n - 1, 2):
        c_a = c_a.cx(q, q + 1)
        c_b = c_b.h(q + 1).cz(q, q + 1).h(q + 1)

    rep = checker.check_unitary_equivalence(c_a, c_b)
    assert rep.equivalent is True


def test_medium_n_non_clifford_randomized_probe() -> None:
    checker = CircuitEquivalenceChecker(atol=1e-8, seed=42)
    n = 12
    c_a = Circuit(n)
    c_b = Circuit(n)
    for q in range(n - 1):
        c_a = c_a.rzz(0.37, q, q + 1)
        c_b = c_b.cx(q, q + 1).rz(0.37, q + 1).cx(q, q + 1)

    rep_eq = checker.check_unitary_equivalence(c_a, c_b)
    assert rep_eq.equivalent is True
    assert rep_eq.process_fidelity == pytest.approx(1.0, abs=1e-10)
    assert rep_eq.details["method"] == "randomized_probe"

    c_bad = c_b.rz(0.3, 5)
    rep_neq = checker.check_unitary_equivalence(c_a, c_bad)
    assert rep_neq.equivalent is False
    assert rep_neq.operator_norm_diff > 0.1


def test_lightcone_reduce_and_observable_equivalence_large_n() -> None:
    checker = CircuitEquivalenceChecker(atol=1e-8, seed=7)
    n = 500
    c_a = Circuit(n)
    c_b = Circuit(n)
    for layer in range(3):
        for q in range(n):
            c_a = c_a.ry(0.25, q)
            c_b = c_b.ry(0.25, q)
        for q in range(layer % 2, n - 1, 2):
            c_a = c_a.cx(q, q + 1)
            c_b = c_b.cx(q, q + 1)

    # Modify a qubit outside the causal lightcone of qubit 250
    c_b_outside = c_b.rx(1.2, 10)
    obs = SparsePauliString(n, ((250, "Z"),))
    lc = lightcone_reduce(c_a, [250])
    assert isinstance(lc, LightConeReport)
    assert len(lc.active_qubits) <= 8
    assert lc.reduction_ratio > 0.95

    rep_out = checker.check_observable_equivalence(c_a, c_b_outside, obs)
    assert isinstance(rep_out, EquivalenceReport)
    assert rep_out.equivalent is True
    assert rep_out.max_error == pytest.approx(0.0, abs=1e-12)

    # Modify inside the lightcone of qubit 250
    c_b_inside = c_b.x(250)
    rep_in = checker.check_observable_equivalence(c_a, c_b_inside, obs)
    assert rep_in.equivalent is False
    assert rep_in.max_error > 0.1


def test_large_n_clifford_observable_equivalence() -> None:
    checker = CircuitEquivalenceChecker(atol=1e-8)
    n = 120
    c_a = Circuit(n)
    c_b = Circuit(n)
    for q in range(n):
        c_a = c_a.h(q)
        c_b = c_b.h(q)
    for q in range(n - 1):
        c_a = c_a.cx(q, q + 1)
        c_b = c_b.h(q + 1).cz(q, q + 1).h(q + 1)

    obs = SparseHamiltonian(
        (
            SparsePauliString(n, ((0, "X"), (n - 1, "X")), coefficient=0.7),
            SparsePauliString(n, ((n // 2, "Z"),), coefficient=0.3),
        )
    )
    rep_eq = checker.check_observable_equivalence(c_a, c_b, obs)
    assert rep_eq.equivalent is True
    assert rep_eq.max_error == pytest.approx(0.0, abs=1e-12)

    c_bad = c_b.z(0)
    rep_neq = checker.check_observable_equivalence(c_a, c_bad, obs)
    assert rep_neq.equivalent is False
    assert rep_neq.max_error > 0.5


def test_validation_and_edge_cases() -> None:
    checker = CircuitEquivalenceChecker()
    with pytest.raises(ValidationError):
        checker.check_unitary_equivalence(Circuit(2), Circuit(3))
    with pytest.raises(ValidationError):
        checker.check_unitary_equivalence(Circuit(1).measure(0, 0), Circuit(1))
    with pytest.raises(ValidationError):
        checker.check_unitary_equivalence(Circuit(1), Circuit(1), bindings=[])
    with pytest.raises(ValidationError):
        lightcone_reduce(Circuit(2), [5])
    with pytest.raises(ValidationError):
        checker.check_observable_equivalence(Circuit(2), Circuit(2), PauliString("Z"))

    # Empty targets and identity observable
    lc_empty = lightcone_reduce(Circuit(3).h(0), [])
    assert lc_empty.active_qubits == ()
    assert lc_empty.reduction_ratio == 1.0

    rep_id_obs = checker.check_observable_equivalence(
        Circuit(2).h(0), Circuit(2).x(1), Hamiltonian((PauliString("II"),))
    )
    assert rep_id_obs.equivalent is True
    assert rep_id_obs.details["note"] == "identity_observable"
