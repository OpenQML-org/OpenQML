"""Local Hamiltonian evolution and stateful reservoir regression tests."""

import numpy as np
import pytest
from scipy.linalg import expm

import openqml as oq
from openqml.qml.reservoir import QuantumReservoirComputer
from openqml.sim._mps import mps_tebd_evolve
from openqml.sim.tensor_train import TensorTrainState


def _zero(n):
    return [np.array([[[1.0], [0.0]]], dtype=complex) for _ in range(n)]


def test_tebd_ordered_multisite_terms_and_single_site():
    rng = np.random.default_rng(417)
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    h = (a + a.conj().T) / 12
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    terms = {(4, 0, 2): h, (2,): x, (3,): x * 0.4}
    dt = 0.21
    # First and third terms are disjoint and share a Trotter layer.
    circuit = oq.Circuit(5)
    for _ in range(3):
        circuit = (
            circuit.unitary(expm(-0.5j * dt * h), 4, 0, 2)
            .unitary(expm(-0.2j * dt * x), 3)
            .unitary(expm(-1j * dt * x), 2)
            .unitary(expm(-0.2j * dt * x), 3)
            .unitary(expm(-0.5j * dt * h), 4, 0, 2)
        )
    result, loss = mps_tebd_evolve(_zero(5), terms, dt=dt, n_steps=3, max_discarded_weight=None)
    np.testing.assert_allclose(
        TensorTrainState(result).to_dense(), oq.statevector(circuit), atol=3e-13
    )
    assert loss == 0.0
    cooled, _ = mps_tebd_evolve(_zero(1), {(0,): x}, dt=0.4, imaginary_time=True)
    target = expm(-0.4 * x)[:, 0]
    np.testing.assert_allclose(TensorTrainState(cooled).to_dense(), target / np.linalg.norm(target))
    with pytest.raises(oq.ResourceError, match="memory"):
        mps_tebd_evolve(_zero(5), terms, dt=dt, max_memory_mb=0.001)


def test_tebd_default_rank_is_not_fixed():
    # One 7-by-7 Bell-pair matching has exact central Schmidt rank 128.
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    terms = {(i, i + 7): np.kron(x, x) for i in range(7)}
    sites, loss = mps_tebd_evolve(_zero(14), terms, dt=np.pi / 4, max_discarded_weight=1e-14)
    assert sites[6].shape[-1] == 128
    assert loss < 1e-12


def _reservoir(backend, **options):
    return QuantumReservoirComputer(
        n_qubits=options.pop("n_qubits", 4),
        input_qubits=options.pop("input_qubits", 2),
        coupling_strength=0.9,
        transverse_field=0.8,
        dt=0.4,
        leak_rate=1.0,
        ridge_alpha=0.001,
        trotter_steps=2,
        seed=6,
        backend=backend,
        **options,
    )


def test_stateful_mps_reservoir_matches_projective_statevector():
    dense = _reservoir("statevector")
    mps = _reservoir("mps")
    a, b = dense._make_initial_state(), mps._make_initial_state()
    rng = np.random.default_rng(123)
    for u in rng.normal(size=(8, 2)):
        expected = dense._step_local(a, u)
        found = mps._step_local(b, u)
        np.testing.assert_allclose(found, expected, atol=2e-12)
        state = TensorTrainState(b["psi"]).to_dense()
        assert abs(np.vdot(state, a["psi"])) > 1 - 1e-12
    fresh = mps._make_initial_state()
    u = np.array([0.1, -0.2])
    # Same input, but prior evolution changes the quantum readout.
    assert not np.allclose(mps._step_local(b, u), mps._step_local(fresh, u))


def test_reservoir_admission_and_pauli_backend_semantics():
    with pytest.raises(oq.ResourceError, match="memory"):
        _reservoir("density", n_qubits=30, max_memory_mb=1)
    qrc = _reservoir("auto", n_qubits=12, include_pair_corrs=False, max_memory_mb=1)
    assert qrc.backend == "mps"
    with pytest.raises(oq.ValidationError, match="quantum memory"):
        _reservoir("pauli_prop")
    exact = _reservoir("statevector", n_qubits=2, input_qubits=2)
    pp = _reservoir("pauli_prop", n_qubits=2, input_qubits=2)
    u = np.array([0.13, 0.7])
    np.testing.assert_allclose(
        pp._step_local(pp._make_initial_state(), u),
        exact._step_local(exact._make_initial_state(), u),
        atol=1e-11,
    )


def test_generalized_krylov_local_terms():
    from openqml.qml.training import QuantumKrylovSubspaceSolver

    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    h = np.kron(x, x)
    terms = {(2, 0): h, (1,): z * 0.3}
    full = np.kron(np.kron(x, np.eye(2)), x) + 0.3 * np.kron(np.kron(np.eye(2), z), np.eye(2))
    solver = QuantumKrylovSubspaceSolver(krylov_dim=3, dt=0.4)
    expected = solver.solve_dense(full, TensorTrainState(_zero(3)).to_dense())
    result = solver.solve_mps(_zero(3), terms)
    np.testing.assert_allclose(result.eigenvalues, expected.eigenvalues, atol=1e-10)
    with pytest.raises(oq.ValidationError):
        solver.solve_mps(_zero(3), terms, trotter_steps_per_krylov=0)


def test_cardinality_refinement_uses_workspace_tiles(monkeypatch):
    from openqml.finance import quantum

    rng = np.random.default_rng(651)
    n, k = 20, 10
    a = rng.normal(size=(n, n))
    matrix = (a + a.T) / 2
    linear = rng.normal(size=n)
    problem = quantum.CardinalityProblem(matrix, linear, k)
    start = np.r_[np.ones(k, dtype=np.int8), np.zeros(n - k, dtype=np.int8)]
    expected = problem.refine(start)
    # Three candidate cells fit, forcing both held and absent tiling.
    budget = matrix.nbytes + linear.nbytes + 128 * n + 3 * 96
    monkeypatch.setattr(quantum, "memory_budget", lambda _: budget / 2**20)
    actual = problem.refine(start)
    np.testing.assert_array_equal(actual.selection, expected.selection)
    assert actual.cost == expected.cost
    assert actual.cost <= problem.cost(start)
    held, absent = np.flatnonzero(actual.selection), np.flatnonzero(1 - actual.selection)
    for i in held:
        for j in absent:
            swapped = actual.selection.copy()
            swapped[i], swapped[j] = 0, 1
            assert problem.cost(swapped) >= actual.cost - 1e-12
    with pytest.raises(oq.ResourceError, match="max_work"):
        problem.refine(start, max_work=1)


def test_quantum_walk_retains_extended_wavepacket_boundary_mass():
    from openqml.finance import QuantumWalkPricer

    walk = QuantumWalkPricer(3)
    # A packet entirely on the right edge leaves the former fixed box.
    initial = np.zeros(8)
    initial[-1] = 1
    x, p = walk.distribution(0.0, initial_state=initial, omega=0.0, coin=np.eye(2))
    assert len(x) == len(initial) + 2 * walk.steps
    assert x[np.argmax(p)] == 6
    assert p[-1] == pytest.approx(1)
    # Arbitrary four-component packet, not necessarily of the old 2*steps+1 length.
    x, p = walk.distribution(
        0.0, initial_state=(initial, initial * 0, initial * 0, initial * 0), coin=np.eye(2)
    )
    assert p[-1] == pytest.approx(1)


def test_memory_capacity_uses_all_input_coordinates():
    rng = np.random.default_rng(741)
    x = rng.normal(size=100)
    inputs = np.column_stack((np.ones_like(x), x))
    # Only the second coordinate is informative and retained one step later.
    phi = np.r_[0.0, x[:-1]][:, None]
    qrc = _reservoir("mps", memory_lags=1)
    assert qrc._compute_memory_capacity(phi, inputs) > 0.99
