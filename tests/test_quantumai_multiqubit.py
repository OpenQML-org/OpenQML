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


def test_lpdo_ordered_channel_and_reduction_match_dense():
    from openqml.quantumai import LPDOState
    from openqml.sim.tensor_train import tt_from_dense

    rng = np.random.default_rng(71)
    n = 4
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    lpdo = LPDOState.from_mps(tt_from_dense(psi, cutoff=0.0), max_discarded_weight=1e-12)
    rho = np.outer(psi, psi.conj())

    def full_gate(op, wires):
        remaining = [q for q in range(n) if q not in wires]
        perm = (*wires, *remaining)
        inv = np.argsort(perm)
        return (
            np.kron(op, np.eye(1 << len(remaining)))
            .reshape((2,) * (2 * n))
            .transpose(*inv, *(n + inv))
            .reshape(16, 16)
        )

    cx = _FIXED["cx"]
    lpdo.apply_unitary((3, 0), cx)
    u = full_gate(cx, (3, 0))
    rho = u @ rho @ u.conj().T
    gamma = 0.2
    damping = np.array([[[1, 0], [0, np.sqrt(1 - gamma)]], [[0, np.sqrt(gamma)], [0, 0]]])
    lpdo.apply_kraus((1,), damping)
    rho = sum((u := full_gate(k, (1,))) @ rho @ u.conj().T for k in damping)
    # Arbitrary Kraus rank, correlated two-wire local channel, nonadjacent and reversed.
    ops = np.concatenate(
        [
            np.tile(np.eye(4), (9, 1, 1)) * np.sqrt(0.7 / 9),
            np.tile(np.kron(_FIXED["x"], _FIXED["y"]), (8, 1, 1)) * np.sqrt(0.3 / 8),
        ]
    )
    lpdo.apply_kraus((2, 0), ops)
    rho = sum((u := full_gate(k, (2, 0))) @ rho @ u.conj().T for k in ops)
    np.testing.assert_allclose(lpdo.reduced_density_matrix(range(n)), rho, atol=2e-12)
    np.testing.assert_allclose(
        lpdo.reduced_density_matrix((3, 1)),
        np.einsum(
            "abcd ebfd->ac ef", rho.reshape((2,) * 8).transpose(3, 0, 1, 2, 7, 4, 5, 6)
        ).reshape(4, 4),
        atol=2e-12,
    )
    assert lpdo.trace() == pytest.approx(1)
    assert lpdo.born_probability([0, 1, 0, 1]) == pytest.approx(rho[5, 5].real)
    with pytest.raises(ValidationError, match="trace-preserving"):
        lpdo.apply_kraus((0,), np.array([np.eye(2) / 2]))
    np.testing.assert_allclose(lpdo.reduced_density_matrix(range(n)), rho, atol=2e-12)


def test_wide_noisy_lpdo_and_transactional_truncation():
    from openqml.quantumai import LPDOState

    n = 128
    lpdo = LPDOState(n, chi_max=4, kappa_max=4, max_discarded_weight=1e-12, max_memory_mb=16)
    gamma = 0.3
    ops = np.array([[[1, 0], [0, np.sqrt(1 - gamma)]], [[0, np.sqrt(gamma)], [0, 0]]])
    for q in range(n):
        lpdo.apply_gate_1q(q, _FIXED["h"])
    for q in range(0, n, 2):
        lpdo.apply_gate_2q(q, _FIXED["cz"])
    for q in range(n):
        lpdo.apply_kraus_1q(q, ops)
    assert lpdo.trace() == pytest.approx(1, abs=2e-12)
    np.testing.assert_allclose(lpdo.local_z_expectations(), gamma, atol=2e-12)
    reduced = lpdo.reduced_density_matrix((127, 0))
    assert np.trace(reduced) == pytest.approx(1)
    assert np.linalg.eigvalsh(reduced).min() >= -2e-12
    assert lpdo.memory_bytes() < 64 * 1024
    assert lpdo.max_step_discarded_weight <= 1e-12
    with pytest.raises(ResourceError, match="reduced density matrix"):
        lpdo.reduced_density_matrix(range(n))
    product = LPDOState(2, chi_max=1, max_discarded_weight=1e-12)
    product.apply_gate_1q(0, _FIXED["h"])
    before = product.reduced_density_matrix((0, 1))
    with pytest.raises(ResourceError, match="discarded-weight"):
        product.apply_gate_2q(0, _FIXED["cx"])
    np.testing.assert_array_equal(product.reduced_density_matrix((0, 1)), before)
    assert product.discarded_weight == 0


def test_reservoir_product_formula_converges_and_ridge_intercept():
    from openqml.quantumai import FeedbackQRCAndTDQELM

    kwargs = dict(num_qubits=5, j_coupling=0.5, hx=0.6, hz=0.4, dt=0.7, a_in=0.7, a_fb=0.2)
    rng = np.random.default_rng(94)
    windows = rng.normal(size=(3, 5))
    dense = FeedbackQRCAndTDQELM(**kwargs, backend="dense")
    reference = dense.extract_parallel_td_qelm(windows)
    errors = []
    for steps in (2, 8, 32):
        mps = FeedbackQRCAndTDQELM(**kwargs, backend="mps", trotter_steps=steps)
        result = mps.extract_parallel_td_qelm(windows)
        error = np.max(np.abs(result - reference))
        errors.append(error)
        assert error <= 2 * mps.trotter_error_bound + 2e-12
        assert mps.last_discarded_weight < 1e-9
    assert errors[2] < errors[1] / 10 < errors[0] / 100
    assert errors[2] < 1e-4
    seq = np.stack((windows, -windows), axis=1)
    np.testing.assert_allclose(
        mps.extract_feedback_qrc(seq), dense.extract_feedback_qrc(seq), atol=2e-4
    )
    y = rng.normal(size=(3, 2)) + 4
    for lam in (0.0, 0.2):
        w = mps.fit_ridge(reference, y, lam)
        x_aug = np.column_stack((reference, np.ones(3)))
        if lam:
            regularizer = np.diag([lam] * reference.shape[1] + [0])
            expected = np.linalg.solve(x_aug.T @ x_aug + regularizer, x_aug.T @ y)
            np.testing.assert_allclose(w, expected, atol=2e-12)
        else:
            np.testing.assert_allclose(mps.predict(reference), y, atol=2e-12)
        np.testing.assert_allclose(mps.predict(reference).mean(axis=0), y.mean(axis=0), atol=2e-12)


def test_wide_reservoir_auto_uses_mps_and_local_readout():
    from openqml.quantumai import FeedbackQRCAndTDQELM

    n = 129
    kwargs = dict(num_qubits=n, hx=0.3, hz=0.2, dt=0.05, a_in=0.5, a_fb=0.4, max_memory_mb=16)
    model = FeedbackQRCAndTDQELM(**kwargs, j_coupling=0.25)
    windows = np.linspace(-1.0, 1.0, n)[None, :]
    features = model.extract_parallel_td_qelm(windows)
    assert model.backend == "mps" and model.u_res is None
    assert model.trotter_error_bound <= 0.02
    assert model.last_discarded_weight < 1e-8
    assert features.shape == (1, 2 * n - 1)
    assert np.isfinite(features).all() and np.max(np.abs(features)) <= 1 + 1e-12
    feedback = model.extract_feedback_qrc(np.stack((windows, -windows), axis=1))
    assert feedback.shape == (1, 2, 2 * n - 1)
    np.testing.assert_allclose(feedback[:, 0], features, atol=2e-12)
    independent = FeedbackQRCAndTDQELM(**kwargs, j_coupling=0, trotter_steps=8)
    local = (
        FeedbackQRCAndTDQELM(**{**kwargs, "num_qubits": 1}, j_coupling=0, backend="dense")
        .extract_parallel_td_qelm(windows.reshape(-1, 1))
        .ravel()
    )
    expected = np.concatenate((local, local[:-1] * local[1:]))
    np.testing.assert_allclose(
        independent.extract_parallel_td_qelm(windows)[0], expected, atol=2e-7
    )


def test_named_lpdo_program_ordered_noisy_channels():
    from openqml import QuantumChannelProgram, QuantumChannelStep
    from openqml.quantumai import LPDOState
    from openqml.sim.tensor_train import tt_from_dense

    rng = np.random.default_rng(609)
    v = rng.normal(size=16) + 1j * rng.normal(size=16)
    v /= np.linalg.norm(v)
    gamma = 0.31
    noise = np.array([[[1, 0], [0, np.sqrt(1 - gamma)]], [[0, np.sqrt(gamma)], [0, 0]]])
    process = QuantumChannelProgram(
        {"a": 2, "b": 2, "c": 2, "d": 2},
        [
            QuantumChannelStep(("d", "a"), {"right": 2, "left": 2}, [_FIXED["cx"]]),
            QuantumChannelStep(("c",), {"noisy": 2}, noise),
            QuantumChannelStep(("left", "b"), {"b": 2, "left": 2}, [_FIXED["cz"]]),
        ],
        output_order=("noisy", "left", "right", "b"),
        max_memory_mb=32,
    )
    source = LPDOState.from_mps(tt_from_dense(v, cutoff=0), max_memory_mb=32)
    before = source.reduced_density_matrix(range(4))
    out = process.evolve(source)
    assert isinstance(out, LPDOState)
    np.testing.assert_allclose(out.reduced_density_matrix(range(4)), process.evolve(v), atol=2e-12)
    np.testing.assert_array_equal(source.reduced_density_matrix(range(4)), before)
    other = process.evolve_lpdo(tt_from_dense(v, cutoff=0), max_discarded_weight=1e-12)
    np.testing.assert_allclose(
        other.reduced_density_matrix(range(4)), process.evolve(v), atol=2e-12
    )
    with pytest.raises(ValidationError, match="Structured inputs"):
        process.evolve(source, backend="cpu")
    discard = QuantumChannelProgram(
        {"a": 2}, [QuantumChannelStep(("a",), {}, np.eye(2).reshape(2, 1, 2))]
    )
    with pytest.raises(ValidationError, match="width-preserving"):
        discard.evolve(LPDOState(1))


def test_lpdo_stinespring_projector_gradient_and_tied_channel_occurrences():
    from scipy.linalg import expm

    from openqml import QuantumChannelProgram, QuantumChannelStep
    from openqml.quantumai._channel_lpdo import _LocalTraining
    from openqml.sim.tensor_train import tt_from_dense

    rng = np.random.default_rng(912)
    w = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    w = np.linalg.qr(w)[0].reshape(2, 2, 2)
    p = QuantumChannelProgram(
        {"a": 2, "b": 2},
        [QuantumChannelStep(("a",), {"a": 2}, w), QuantumChannelStep(("a",), {"a": 2}, w)],
        output_order=("a", "b"),
        max_memory_mb=16,
    )
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v /= np.linalg.norm(v)
    target = np.array([1, 1j]) / np.sqrt(2)
    source = tt_from_dense(v, cutoff=0)
    model = _LocalTraining(p, lambda: iter(((source, target),)), ("a",), {0: "w", 1: "w"}, {})
    loss, (g,) = model.objective(model.weights, differentiate=True)
    dense = p.evolve(v)
    reduced = np.trace(dense.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    assert loss == pytest.approx(np.linalg.norm(reduced - np.outer(target, target.conj())) ** 2 / 2)
    h = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    h = (h + h.conj().T) / 2
    eps = 1e-5
    plus = (expm(1j * eps * h) @ w.reshape(4, 2)).reshape(w.shape)
    minus = (expm(-1j * eps * h) @ w.reshape(4, 2)).reshape(w.shape)
    fp = model.objective((plus,), differentiate=False)[0]
    fm = model.objective((minus,), differentiate=False)[0]
    assert np.trace(g @ h).real == pytest.approx((fp - fm) / (2 * eps), abs=2e-9)
    trained, report = p.fit_local_records(
        lambda: iter(((source, target),)),
        readout_registers=("a",),
        trainable_steps={0: "w", 1: "w"},
        iterations=2,
    )
    assert report.loss_history[-1] < report.loss_history[0]
    np.testing.assert_allclose(trained.weight_state(0), trained.weight_state(1), atol=2e-12)
    ops = trained._nodes[0].operators
    np.testing.assert_allclose(np.einsum("kij,kil->jl", ops.conj(), ops), np.eye(2), atol=2e-12)


def test_wide_lpdo_program_local_training():
    from openqml import QuantumChannelProgram, QuantumChannelStep
    from openqml.quantumai import LPDOState

    n = 129
    registers = {f"q{i}": 2 for i in range(n)}
    source = LPDOState(n, max_memory_mb=16, max_discarded_weight=1e-12)
    source.apply_gate_1q(0, _FIXED["h"])
    for i in range(n - 1):
        source.apply_gate_2q(i, _FIXED["cx"])
    program = QuantumChannelProgram(
        registers,
        [QuantumChannelStep(("q128",), {"answer": 2}, [np.eye(2)])],
        output_order=tuple(registers)[:-1] + ("answer",),
        max_memory_mb=16,
    )
    plus = np.array([1, 1, 0, 0]) / np.sqrt(2)
    minus = np.array([0, 0, 1, -1]) / np.sqrt(2)
    target = (np.outer(plus, plus) + np.outer(minus, minus)) / 2
    trained, report = program.fit_local_records(
        lambda: iter(((source, target),)),
        readout_registers=("q0", "answer"),
        iterations=8,
        learning_rate=2.0,
    )
    assert report.backend == "lpdo" and report.readout_registers == ("q0", "answer")
    assert report.loss_history[0] == pytest.approx(0.25)
    assert report.loss_history[-1] < 1e-9 and report.max_trajectory_discarded_weight == 0
    assert report.forward_evaluations > 0
    result = trained.evolve(source)
    np.testing.assert_allclose(result.reduced_density_matrix((0, 128)), target, atol=4e-6)
    assert result.trace() == pytest.approx(1)
    assert source.born_probability([0] * n) == pytest.approx(0.5)
    with pytest.raises(ResourceError, match="Local target density"):
        program.fit_local_records(
            lambda: iter(((source, target),)),
            readout_registers=tuple(program._final[i][0] for i in range(n)),
            iterations=0,
        )


def test_lpdo_mixed_geometry_against_dense():
    from openqml.quantumai import LPDOState
    from openqml.quantumai._density_metrics import bures_distance
    from openqml.sim.tensor_train import tt_from_dense

    rng = np.random.default_rng(713)
    states = []
    for k in range(2):
        v = rng.normal(size=16) + 1j * rng.normal(size=16)
        v /= np.linalg.norm(v)
        state = LPDOState.from_mps(tt_from_dense(v, cutoff=0), max_memory_mb=32)
        gamma = 0.2 + 0.2 * k
        damping = np.array([[[1, 0], [0, np.sqrt(1 - gamma)]], [[0, np.sqrt(gamma)], [0, 0]]])
        state.apply_kraus_1q(k, damping)
        state.apply_gate_2q(k + 1, _FIXED["cx"])
        states.append(state)
    a, b = states
    rho, sigma = a.reduced_density_matrix(range(4)), b.reduced_density_matrix(range(4))
    assert a.hilbert_schmidt_overlap(b) == pytest.approx(np.trace(rho @ sigma).real, abs=2e-12)
    assert b.hilbert_schmidt_overlap(a) == pytest.approx(np.trace(rho @ sigma).real, abs=2e-12)
    assert a.purity() == pytest.approx(np.trace(rho @ rho).real, abs=2e-12)
    low, high = a.bures_distance_bounds(b)
    exact = bures_distance(rho, sigma)
    assert low - 2e-12 <= exact <= high + 2e-12
    pure = LPDOState(4)
    expected = bures_distance(pure.reduced_density_matrix(range(4)), rho)
    low, high = pure.bures_distance_bounds(a)
    assert low == pytest.approx(expected, abs=2e-12)
    assert high == pytest.approx(expected, abs=2e-12)


def test_wide_lpdo_geometry_without_dense_expansion():
    from openqml.quantumai import LPDOState

    n = 257
    a = LPDOState(n, max_memory_mb=8)
    b = LPDOState(n, max_memory_mb=8)
    p, q = 0.2, 0.35
    x = _FIXED["x"]
    for i in (0, n // 2, n - 1):
        a.apply_kraus_1q(i, [np.sqrt(1 - p) * np.eye(2), np.sqrt(p) * x])
        b.apply_kraus_1q(i, [np.sqrt(1 - q) * np.eye(2), np.sqrt(q) * x])
    assert a.purity() == pytest.approx(((1 - p) ** 2 + p**2) ** 3)
    assert a.hilbert_schmidt_overlap(b) == pytest.approx(((1 - p) * (1 - q) + p * q) ** 3)
    exact_fidelity = (np.sqrt((1 - p) * (1 - q)) + np.sqrt(p * q)) ** 6
    expected = np.sqrt(2 - 2 * np.sqrt(exact_fidelity))
    low, high = a.bures_distance_bounds(b)
    assert low <= expected <= high
    assert a.bures_distance_bounds(a) == (0, 0)


def test_enormous_dense_channel_admission_stays_resource_error():
    from openqml import QuantumChannelProgram

    process = QuantumChannelProgram({f"q{i}": 2 for i in range(15000)}, [], max_memory_mb=8)
    with pytest.raises(ResourceError, match="Quantum channel program"):
        process.evolve(np.array([1.0, 0.0]))


def test_global_lpdo_loss_and_gradient_match_dense_mixed_targets():
    from scipy.linalg import expm

    from openqml import QuantumChannelProgram, QuantumChannelStep
    from openqml.quantumai import LPDOState
    from openqml.quantumai._channel_lpdo import _LocalTraining
    from openqml.sim.tensor_train import tt_from_dense

    rng = np.random.default_rng(329)
    raw = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    w = np.linalg.qr(raw)[0].reshape(2, 2, 2)
    program = QuantumChannelProgram(
        {"a": 2, "b": 2},
        [QuantumChannelStep(("a",), {"renamed": 2}, w)],
        output_order=("b", "renamed"),
        max_memory_mb=16,
    )
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v /= np.linalg.norm(v)
    source = tt_from_dense(v, cutoff=0)
    target = LPDOState(2, max_memory_mb=16)
    target.apply_gate_1q(0, _FIXED["h"])
    target.apply_gate_2q(0, _FIXED["cx"])
    target.apply_kraus_1q(0, [np.sqrt(0.7) * np.eye(2), np.sqrt(0.3) * _FIXED["x"]])
    model = _LocalTraining(program, lambda: iter(((source, target),)), None, None, {})
    loss, (g,) = model.objective(model.weights, differentiate=True)
    exact = program.evolve(v) - target.reduced_density_matrix(range(2))
    assert loss == pytest.approx(np.vdot(exact, exact).real / 2, abs=2e-12)
    h = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    h = (h + h.conj().T) / 2
    eps = 1e-5
    p = (expm(1j * eps * h) @ w.reshape(4, 2)).reshape(w.shape)
    m = (expm(-1j * eps * h) @ w.reshape(4, 2)).reshape(w.shape)
    assert np.trace(g @ h).real == pytest.approx(
        (
            model.objective((p,), differentiate=False)[0]
            - model.objective((m,), differentiate=False)[0]
        )
        / (2 * eps),
        abs=3e-9,
    )


def test_wide_lpdo_global_training_resolves_invisible_local_phase():
    from openqml import QuantumChannelProgram, QuantumChannelStep
    from openqml.quantumai import LPDOState

    n = 129
    names = tuple(f"q{i}" for i in range(n))
    source = LPDOState(n, max_memory_mb=32, max_discarded_weight=1e-12)
    source.apply_gate_1q(0, _FIXED["h"])
    for q in range(n - 1):
        source.apply_gate_2q(q, _FIXED["cx"])
    program = QuantumChannelProgram(
        dict.fromkeys(names, 2),
        [QuantumChannelStep((names[-1],), {names[-1]: 2}, [np.eye(2)])],
        output_order=names,
        max_memory_mb=32,
    )
    target = program.evolve(source)
    target.apply_gate_1q(n - 1, _FIXED["s"])
    # The global GHZ phase does not change any one- or two-qubit reduced state.
    np.testing.assert_allclose(
        source.reduced_density_matrix((0, n - 1)), target.reduced_density_matrix((0, n - 1))
    )
    trained, report = program.fit_records(
        lambda: iter(((source, target),)), backend="lpdo", iterations=6
    )
    assert report.objective_scope == "global_state"
    assert report.loss_history[0] == pytest.approx(0.5)
    assert report.loss_history[-1] < 1e-9
    assert report.max_trajectory_discarded_weight == 0
    assert trained.evolve(source).hilbert_schmidt_overlap(target) == pytest.approx(1, abs=1e-9)
    assert source.hilbert_schmidt_overlap(target) == pytest.approx(0.5)


def test_structured_operator_moments_match_pure_and_noisy_dense():
    from openqml.quantumai import LPDOState, QuantumMetrologyHeisenbergEngine
    from openqml.sim.tensor_train import TensorTrainOperator, tt_from_dense

    rng = np.random.default_rng(29)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    state = tt_from_dense(psi)
    operator = TensorTrainOperator.from_pauli_sum(
        4, [(0.7, "XIIY"), (-0.3, "IZZI"), (0.4, "IIIY"), (0.1, "IIII")]
    )
    h = operator.to_dense()
    mean = np.vdot(psi, h @ psi)
    variance = np.linalg.norm(h @ psi - mean * psi) ** 2
    np.testing.assert_allclose(state.operator_moments(operator), (mean, variance), atol=1e-12)
    assert QuantumMetrologyHeisenbergEngine.pure_qfi(state, operator) == pytest.approx(4 * variance)

    mixed = LPDOState.from_mps(state)
    k0 = np.diag([1, np.sqrt(0.6)])
    k1 = np.array([[0, np.sqrt(0.4)], [0, 0]])
    mixed.apply_kraus_1q(1, [k0, k1])
    rho = mixed.reduced_density_matrix(tuple(range(4)))
    mean = np.trace(rho @ h)
    centered = h - mean * np.eye(16)
    variance = np.trace(rho @ centered.conj().T @ centered).real
    np.testing.assert_allclose(mixed.operator_moments(operator), (mean, variance), atol=1e-12)
    upper = QuantumMetrologyHeisenbergEngine.mixed_qfi_upper_bound(mixed, operator)
    assert upper == pytest.approx(4 * variance)
    assert upper >= QuantumMetrologyHeisenbergEngine.mixed_sld_qfi(rho, h) - 1e-12
    with pytest.raises(ResourceError):
        mixed.operator_moments(operator, max_memory_mb=0.001)


def test_wide_sparse_mpo_moments_ghz_without_dense_expansion():
    from openqml.ir.observables import SparsePauliString
    from openqml.quantumai import LPDOState, QuantumMetrologyHeisenbergEngine
    from openqml.sim.tensor_train import TensorTrainOperator

    n = 4096
    mpo = TensorTrainOperator.from_pauli_sum(
        n, (SparsePauliString(n, ((q, "Z"),), 0.5) for q in range(n)), max_memory_mb=16
    )
    assert mpo.max_bond_dim == 2
    a = np.zeros((1, 2, 2))
    a[0, 0, 0] = a[0, 1, 1] = 1 / np.sqrt(2)
    b = np.zeros((2, 2, 2))
    b[0, 0, 0] = b[1, 1, 1] = 1
    c = np.zeros((2, 2, 1))
    c[0, 0, 0] = c[1, 1, 0] = 1
    state = TensorTrainState([a, *([b] * (n - 2)), c])
    assert QuantumMetrologyHeisenbergEngine.pure_qfi(state, mpo, max_memory_mb=16) == pytest.approx(
        n**2, rel=1e-12
    )
    lpdo = LPDOState.from_mps(state, max_memory_mb=16)
    assert QuantumMetrologyHeisenbergEngine.mixed_qfi_upper_bound(lpdo, mpo) == pytest.approx(
        n**2, rel=1e-12
    )


def test_matrix_free_dicke_metrology_matches_explicit_and_scales():
    from openqml.quantumai import QuantumMetrologyHeisenbergEngine

    for n in (1, 6, 9):
        engine = QuantumMetrologyHeisenbergEngine(n)
        psi = engine._css()
        np.testing.assert_allclose(engine.Jx @ psi, engine.J * psi, atol=1e-12)
        np.testing.assert_allclose(engine._spin_action(psi, "y"), engine.Jy @ psi, atol=1e-12)
        np.testing.assert_allclose(engine._spin_action(psi, "z"), engine.Jz @ psi, atol=1e-12)
        phase = -0.17
        result = engine.run_heisenberg_sensing(phase, 0.3, twist_angles=[0, 0.15, 0.3])
        assert result.ghz_dephased_sld_qfi == pytest.approx(0.7**2 * n**2)
        assert result.born_parity_probs[0] == pytest.approx((1 + np.cos(n * phase)) / 2)
    wide = QuantumMetrologyHeisenbergEngine(20_000, max_memory_mb=16)
    report = wide.run_heisenberg_sensing(0.07, 0.2)
    assert report.css_qfi == pytest.approx(20_000)
    assert report.ghz_qfi == pytest.approx(400_000_000)
    assert report.oat_wineland_xi_r2 < 0.01
    assert not any(key in wide.__dict__ for key in ("Jx", "Jy", "Jz"))
    with pytest.raises(ResourceError, match="Dicke spin matrix"):
        _ = wide.Jx


@pytest.mark.parametrize("wires", [(3, 0, 2), (4, 0, 2, 1)])
def test_lpdo_arbitrary_local_arity_retains_correlations(wires):
    from openqml import QuantumChannelProgram, QuantumChannelStep
    from openqml.quantumai import LPDOState
    from openqml.sim.tensor_train import tt_from_dense

    rng = np.random.default_rng(917)
    n = 5
    state = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    state /= np.linalg.norm(state)
    source = LPDOState.from_mps(tt_from_dense(state), max_memory_mb=64, max_discarded_weight=1e-12)
    # The input is mixed before the multiwire operation.
    source.apply_kraus((1,), [np.eye(2) * np.sqrt(0.8), _FIXED["x"] * np.sqrt(0.2)])
    rho = source.reduced_density_matrix(range(n))
    d = 1 << len(wires)
    unitary, _ = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    other, _ = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    ops = np.stack([unitary * np.sqrt(0.7), other * np.sqrt(0.3)])
    names = tuple(f"q{i}" for i in range(n))
    selected = tuple(names[i] for i in wires)
    process = QuantumChannelProgram(
        dict.fromkeys(names, 2),
        [
            QuantumChannelStep(selected, dict.fromkeys(selected, 2), [unitary]),
            QuantumChannelStep(selected, dict.fromkeys(selected, 2), ops),
        ],
        output_order=names,
        max_memory_mb=64,
    )
    # Explicit full-system operator construction independently checks axis order.
    remaining = tuple(q for q in range(n) if q not in wires)
    inverse = np.argsort((*wires, *remaining))

    def full(matrix):
        return (
            np.kron(matrix, np.eye(1 << len(remaining)))
            .reshape((2,) * (2 * n))
            .transpose(*inverse, *(n + inverse))
            .reshape(2**n, 2**n)
        )

    u = full(unitary)
    expected = u @ rho @ u.conj().T
    expected = sum((k := full(op)) @ expected @ k.conj().T for op in ops)
    result = process.evolve(source)
    np.testing.assert_allclose(result.reduced_density_matrix(range(n)), expected, atol=5e-12)
    np.testing.assert_allclose(process.evolve(rho), expected, atol=5e-12)
    np.testing.assert_array_equal(source.reduced_density_matrix(range(n)), rho)
    assert result.trace() == pytest.approx(1)


def test_multiwire_lpdo_high_width_and_transactional_budget():
    from openqml import QuantumChannelProgram, QuantumChannelStep
    from openqml.quantumai import LPDOState

    width = 73
    names = tuple(f"q{i}" for i in range(width))
    selected = (names[-1], names[0], names[36])
    x_last = np.kron(np.eye(4), _FIXED["x"])
    # A correlated noise mixture on a noncontiguous ordered triple.
    ops = np.stack([np.eye(8) * np.sqrt(0.75), x_last * np.sqrt(0.25)])
    program = QuantumChannelProgram(
        dict.fromkeys(names, 2),
        [QuantumChannelStep(selected, dict.fromkeys(selected, 2), ops)],
        output_order=names,
        max_memory_mb=4,
    )
    source = LPDOState(width, max_memory_mb=4, max_discarded_weight=1e-12)
    state = program.evolve(source)
    np.testing.assert_allclose(
        state.reduced_density_matrix((36,)), np.diag([0.75, 0.25]), atol=1e-12
    )
    assert state.num_qubits == width and state.trace() == pytest.approx(1)
    assert source.born_probability([0] * width) == pytest.approx(1)
    small = LPDOState(5, chi_max=1, max_discarded_weight=1e-12, max_memory_mb=4)
    # A 3-wire unitary generating a GHZ-like state cannot fit bond rank one.
    u = np.eye(8, dtype=complex)
    u[:, 0] = u[:, 7] = 0
    u[0, 0] = u[7, 0] = u[0, 7] = 1 / np.sqrt(2)
    u[7, 7] = -1 / np.sqrt(2)
    before = small.reduced_density_matrix(range(5))
    with pytest.raises(ResourceError, match="discarded-weight"):
        small.apply_unitary((4, 1, 0), u)
    np.testing.assert_array_equal(small.reduced_density_matrix(range(5)), before)
    assert small.discarded_weight == 0


def test_multiwire_channel_weight_training_preserves_trace_and_learns():
    from openqml import QuantumChannelProgram, QuantumChannelStep
    from openqml.quantumai import LPDOState

    source = LPDOState(3, max_memory_mb=8, max_discarded_weight=1e-12)
    names = ("left", "memory", "answer")
    program = QuantumChannelProgram(
        dict.fromkeys(names, 2),
        [QuantumChannelStep(names, dict.fromkeys(names, 2), [np.eye(8)])],
        output_order=names,
        max_memory_mb=8,
    )
    target = np.full((2, 2), 0.5, dtype=complex)
    trained, report = program.fit_local_records(
        lambda: iter(((source, target),)),
        readout_registers=("answer",),
        learning_rate=0.5,
        iterations=3,
    )
    assert report.backend == "lpdo" and report.loss_history[-1] < report.loss_history[0]
    result = trained.evolve(source)
    assert result.trace() == pytest.approx(1)
    actual = result.reduced_density_matrix((2,))
    assert np.linalg.norm(actual - target) < np.linalg.norm(np.diag([1, 0]) - target)
