"""Cross-backend tests for wide quantum-state learning and inference."""

import numpy as np
import pytest
from scipy import sparse

from openqml.errors import ResourceError, ValidationError
from openqml.quantumai import (
    CTQWMultiHopReasoner,
    MBQCClusterCognitionEngine,
    MIPTCriticalCognitionEngine,
    MonitoredMIPTMemory,
    QuantumEquilibriumPropTrainer,
)
from openqml.sim import _rust
from openqml.sim.dense import _FIXED
from openqml.sim.tensor_train import TensorTrainState


def test_mbqc_frame_contraction_matches_physical_branch_projection():
    n = 5
    angles = [-0.42, 0.3, 1.2, -0.7]
    psi = np.array([0.3 + 0.2j, 0.8j])
    psi /= np.linalg.norm(psi)
    model = MBQCClusterCognitionEngine(n)
    edges = [(i, i + 1) for i in range(n - 1)]
    resource = model.build_graph_state(edges, psi)
    expected = np.zeros(2)
    total = 0.0
    target = psi.copy()
    for angle in angles:
        target = _FIXED["h"] @ (np.diag(np.exp([-0.5j * angle, 0.5j * angle])) @ target)
    for outcomes in np.ndindex((2,) * (n - 1)):
        branch = resource.reshape((2,) * n)
        x = z = 0
        for angle, outcome in zip(angles, outcomes, strict=True):
            measurement_angle = -angle if not x else angle
            bra = np.array([1, (-1) ** outcome * np.exp(-1j * measurement_angle)]) / np.sqrt(2)
            branch = np.tensordot(bra, branch, axes=([0], [0]))
            x, z = z ^ outcome, x
        if x:
            branch = _FIXED["x"] @ branch
        if z:
            branch = _FIXED["z"] @ branch
        probability = np.vdot(branch, branch).real
        total += probability
        expected += np.abs(branch) ** 2
        assert abs(np.vdot(target, branch)) ** 2 / probability == pytest.approx(1.0)
    result = model.run_1d_gflow_teleportation(psi, angles)
    assert result.n_measurement_branches == 16
    assert result.total_branch_probability == pytest.approx(total)
    np.testing.assert_allclose(result.output_born_probs, expected)


def test_mbqc_wide_graph_and_disconnected_witness():
    n = 129
    chain = [(i, i + 1) for i in range(n - 1)]
    model = MBQCClusterCognitionEngine(n, max_memory_mb=8)
    state = model.build_graph_state(chain)
    assert isinstance(state, TensorTrainState)
    assert state.n_sites == n and state.max_bond_dim == 2
    assert state.norm() == pytest.approx(1.0)
    angles = np.linspace(-1.0, 1.0, n - 1)
    report = model.run_1d_gflow_teleportation(np.array([1.0, 0.0]), angles)
    assert report.n_measurement_branches == 1 << 128
    assert report.min_branch_fidelity == pytest.approx(1)
    assert report.total_branch_probability == pytest.approx(1)
    disconnected = MBQCClusterCognitionEngine(4).verify_stabilizers_and_gme([(0, 1), (2, 3)])
    assert disconnected == (1.0, 0.0, 0.0)
    with pytest.raises(ResourceError, match="Dense graph-state"):
        model.build_graph_state(chain, output="dense")
    with pytest.raises(ValidationError, match="Graph edges"):
        model.build_graph_state([(0, 1), (1, 0)])
    with pytest.raises(ValidationError, match="nonzero norm"):
        model.run_1d_gflow_teleportation(np.zeros(2), angles)


def test_mbqc_graph_nonlocal_edges_match_direct_amplitudes():
    n = 6
    edges = [(5, 0), (1, 4), (0, 4), (3, 5), (4, 2)]
    psi = np.array([1, 2j]) / np.sqrt(5)
    model = MBQCClusterCognitionEngine(n)
    state = model.build_graph_state(edges, psi, input_qubit=3, output="mps")
    expected = np.array([1.0 + 0j])
    for q in range(n):
        expected = np.kron(expected, psi if q == 3 else _FIXED["h"][:, 0])
    for values in np.ndindex((2,) * n):
        if sum(values[q] * values[r] for q, r in edges) % 2:
            expected[np.ravel_multi_index(values, (2,) * n)] *= -1
    np.testing.assert_allclose(state.to_dense(), expected, atol=2e-14)


@pytest.mark.parametrize("backend", ("c99", "rust"))
def test_mbqc_wide_native_pauli_stabilizers(backend):
    # The ordinary source-only install is supported, but the native CI job
    # below explicitly requires both compiled entry points.
    if backend == "rust" and _rust.propagation_kernel() is None:
        pytest.skip("Rust propagation kernel not installed")
    if backend == "c99":
        from openqml.sim.pauli_prop import _CK

        if _CK is None or not hasattr(_CK, "pauli_prop_run_mw"):
            pytest.skip("C99 multiword propagation kernel not installed")
    n = 129
    star = [(0, i) for i in range(1, n)]
    model = MBQCClusterCognitionEngine(n, pauli_backend=backend, max_memory_mb=32)
    assert model.verify_stabilizers_and_gme(star) == (1.0, -0.5, -1.0)


@pytest.mark.parametrize("measurement_rate", (0.0, 0.6, 1.0))
def test_monitored_memory_mps_matches_dense(measurement_rate):
    kwargs = dict(n_qubits=7, depth=4, p_meas=measurement_rate, p_forget=0.3, seed=7)
    dense = MonitoredMIPTMemory(**kwargs, backend="dense").run_trajectory(seed=19)
    mps = MonitoredMIPTMemory(**kwargs, backend="mps").run_trajectory(seed=19, output="dense")
    np.testing.assert_array_equal(dense.measurement_records, mps.measurement_records)
    assert abs(np.vdot(dense.final_state, mps.final_state)) ** 2 == pytest.approx(1)
    assert dense.bipartite_entropy == pytest.approx(mps.bipartite_entropy, abs=2e-12)


def test_monitored_higher_width_admission_and_continuation():
    n = 128
    model = MonitoredMIPTMemory(
        n,
        4,
        0.7,
        0.3,
        seed=7,
        max_memory_mb=16,
        adaptation_weights=np.zeros((4, n)),
        max_discarded_weight=1e-12,
    )
    result = model.run_trajectory(seed=19)
    assert result.backend == "mps"
    assert isinstance(result.final_state, TensorTrainState)
    assert result.final_state.n_sites == n
    assert result.measurement_records.shape == (4, n)
    assert result.final_state.norm() == pytest.approx(1)
    continuation = model.run_trajectory(result.final_state, seed=20)
    assert continuation.final_state.norm() == pytest.approx(1)
    with pytest.raises(ResourceError, match="Dense MIPT output"):
        model.run_trajectory(seed=19, output="dense")
    small = MonitoredMIPTMemory(3, 0, 0, 0, backend="mps")
    with pytest.raises(ValidationError, match="nonzero norm"):
        small.run_trajectory(np.zeros(8))


def test_monitored_haar_odd_width_and_controller_match_dense():
    dense = MIPTCriticalCognitionEngine(7, backend="dense")
    mps = MIPTCriticalCognitionEngine(7, backend="mps")
    np.testing.assert_allclose(
        dense.simulate_phase(0.25, 3, 1, 3), mps.simulate_phase(0.25, 3, 1, 3), atol=2e-12
    )
    np.testing.assert_allclose(
        dense.run_soc_horizon_controller(3, 0.5, 0.25, 0.8, 1, 3),
        mps.run_soc_horizon_controller(3, 0.5, 0.25, 0.8, 1, 3),
        atol=2e-12,
    )
    wide = MIPTCriticalCognitionEngine(129, max_memory_mb=32, max_discarded_weight=1e-12)
    half, reference = wide.simulate_phase(1.0, 3, 2, seed=3)
    assert half == pytest.approx(0, abs=2e-12)
    assert reference == pytest.approx(0, abs=2e-12)
    with pytest.raises(ResourceError, match="Bell-state"):
        wide.init_bell_ancilla_batch(1)


def test_qep_mpo_and_variational_ground_state_against_dense():
    kwargs = dict(
        n_qubits=5,
        input_sites=(0,),
        output_sites=(3, 4),
        coupling_j=0.9,
        temperature=0,
        seed=7,
        max_memory_mb=64,
    )
    exact = QuantumEquilibriumPropTrainer(**kwargs)
    mps = QuantumEquilibriumPropTrainer(**kwargs, backend="mps", max_bond_dimension=4)
    x = np.array([0.65])
    y = np.array([0.25, -0.35])
    # Independent explicit nearest-neighbor construction.
    h = np.zeros((32, 32), dtype=complex)
    terms = [(x[0], {0: _FIXED["z"]})]
    terms += [(t, {q: _FIXED["x"]}) for q, t in zip(exact.train_sites, exact.theta, strict=True)]
    terms += [(-0.9, {q: _FIXED["z"], q + 1: _FIXED["z"]}) for q in range(4)]
    for coefficient, local in terms:
        term = np.ones((1, 1))
        for q in range(5):
            term = np.kron(term, local.get(q, np.eye(2)))
        h += coefficient * term
    mpo = mps.build_mpo(x)
    assert mpo.max_bond_dim == 3
    np.testing.assert_allclose(mpo.to_dense(), h, atol=1e-13)
    for symmetric, count in ((True, 3), (False, 2)):
        a = exact.qep_gradient(x, y, beta=1e-3, symmetric=symmetric)
        b = mps.qep_gradient(x, y, beta=1e-3, symmetric=symmetric)
        assert a.num_equilibrium_preps == b.num_equilibrium_preps == count
        np.testing.assert_allclose(a.qep_grad, b.qep_grad, atol=1e-7)
        assert b.max_equilibrium_residual < 1e-6


def test_wide_qep_mpo_without_dense_hamiltonian():
    kwargs = dict(
        n_qubits=64, input_sites=(0,), output_sites=(63,), coupling_j=1.0, seed=7, max_memory_mb=32
    )
    model = QuantumEquilibriumPropTrainer(
        **kwargs, temperature=0, max_bond_dimension=4, dmrg_sweeps=4
    )
    result = model.qep_gradient(np.array([0.65]), np.array([0.25]), beta=0.01)
    assert result.equilibrium_backend == "mps"
    assert result.qep_grad.shape == (63,)
    assert np.isfinite(result.qep_grad).all()
    assert result.max_equilibrium_residual < 1e-4
    with pytest.raises(ResourceError, match="Dense QEP Hamiltonian"):
        model.build_hamiltonian(np.array([0.65]))
    with pytest.raises(ResourceError, match="Exact dense QEP"):
        QuantumEquilibriumPropTrainer(**kwargs, temperature=1.0)


def test_quantum_walk_sparse_graph_does_not_materialize_dense_laplacian():
    adjacency = sparse.diags([np.ones(9999), np.ones(9999)], [-1, 1], format="csr")
    engine = CTQWMultiHopReasoner(adjacency, 30, 10, max_memory_mb=16)
    initial = np.zeros(10000)
    initial[0] = 1
    result = engine.reason_multihop(initial, [1.0, -0.8])
    assert sparse.issparse(engine.l_sym) and engine.l_sym.nnz == 29998
    assert result.norm_preservation_error < 1e-12
    assert result.answer_scores.sum() == pytest.approx(1.0)
    small = adjacency[:11, :11]
    psi = np.linspace(1, 2, 11)
    expected = CTQWMultiHopReasoner(small.toarray(), 30, 10).propagate_chebyshev(psi, 0.8)
    actual = CTQWMultiHopReasoner(small.tolil(), 30, 10).propagate_chebyshev(psi, 0.8)
    np.testing.assert_allclose(actual, expected, atol=1e-13)


def test_mps_magic_and_entropy_match_dense_entangled_state():
    from openqml.quantumai import audit_quantum_magic, bipartite_von_neumann_entropy
    from openqml.sim.tensor_train import tt_from_dense

    rng = np.random.default_rng(4)
    psi = rng.normal(size=32) + 1j * rng.normal(size=32)
    psi /= np.linalg.norm(psi)
    mps = tt_from_dense(psi, cutoff=0.0)
    actual = audit_quantum_magic(mps, max_memory_mb=64)
    expected = audit_quantum_magic(psi)
    assert actual.m2_sre == pytest.approx(expected.m2_sre, abs=1e-12)
    for cut in range(6):
        assert bipartite_von_neumann_entropy(mps, 5, cut) == pytest.approx(
            bipartite_von_neumann_entropy(psi, 5, cut), abs=1e-12
        )
    with pytest.raises(ResourceError, match="Four-replica"):
        audit_quantum_magic(mps, max_memory_mb=1)


def test_1024_qubit_mps_magic_stays_in_log_domain():
    from openqml.quantumai import audit_quantum_magic, bipartite_von_neumann_entropy

    ket = np.array([1.0, np.exp(1j * np.pi / 4)]) / np.sqrt(2)
    mps = TensorTrainState([ket.reshape(1, 2, 1).copy() for _ in range(1024)])
    report = audit_quantum_magic(mps, max_memory_mb=16)
    assert report.num_qubits == 1024
    assert report.m2_sre == pytest.approx(1024 * np.log2(4 / 3), abs=1e-9)
    assert report.is_non_clifford
    assert bipartite_von_neumann_entropy(mps, 1024, max_memory_mb=16) < 1e-12


def test_mps_rank_cap_cannot_silently_exceed_requested_error():
    memory = MonitoredMIPTMemory(
        5,
        2,
        0.0,
        0.0,
        seed=7,
        backend="mps",
        max_bond_dimension=1,
        max_discarded_weight=0.0,
    )
    with pytest.raises(ResourceError, match="discarded-weight limit"):
        memory.run_trajectory(seed=7)
