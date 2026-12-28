"""Joint native sampling and direct sparse evolution of quantum AI states."""

import numpy as np
import pytest

import openqml as oq
from openqml.sim import PauliLindbladPlan, _rust
from openqml.sim._mps_readout import read_words
from openqml.sim._mps_sampling import _CanonicalMPSSampler
from openqml.sim.tensor_train import TensorTrainState, tt_from_dense


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_gauged_long_ghz_measured_without_dense_state(backend):
    if backend == "rust" and _rust.mps_sampling_kernel() is None:
        pytest.skip("Rust MPS kernel unavailable")
    first = np.zeros((1, 2, 2), complex)
    middle = np.zeros((2, 2, 2), complex)
    last = np.zeros((2, 2, 1), complex)
    first[0, 0, 0], first[0, 1, 1] = 2, 3j
    middle[0, 0, 0] = middle[1, 1, 1] = 1
    last[0, 0, 0], last[1, 1, 0] = 0.5, 1 / (3j)
    state = TensorTrainState([first] + [middle.copy() for _ in range(71)] + [last])
    before = [c.copy() for c in state.cores]
    shots = 4096
    a = state.sample(shots=shots, seed=23, backend=backend, workers=1)
    b = state.sample(shots=shots, seed=23, backend=backend, workers=4, max_memory_mb=2)
    assert a.shape == (shots, 73) and a.dtype == np.uint8
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, np.broadcast_to(a[:, :1], a.shape))
    assert a[:, 0].mean() == pytest.approx(0.5, abs=0.025)
    for actual, expected in zip(state.cores, before, strict=True):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(oq.ResourceError):
        state.sample(shots=shots, max_memory_mb=0.1)


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_sampling_matches_dense_marginal_with_rank_one_cut(backend):
    if backend == "rust" and _rust.mps_sampling_kernel() is None:
        pytest.skip("Rust MPS kernel unavailable")
    rng = np.random.default_rng(512)
    a, b = (rng.normal(size=8) + 1j * rng.normal(size=8) for _ in range(2))
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    state = TensorTrainState(tt_from_dense(a).cores + tt_from_dense(b).cores).canonicalize()
    # The sixth qubit is an unmeasured environment, so a non-unit
    # final measured bond is essential to the test.
    reference = abs(np.kron(a, b).reshape(32, 2)) ** 2
    ref = reference.sum(axis=1)
    s = _CanonicalMPSSampler(state.cores[:-1], 8 << 20, backend=backend)
    rows = np.concatenate(list(s.batches(30_000, np.random.default_rng(821))))
    codes = rows @ (1 << np.arange(4, -1, -1))
    mass = np.bincount(codes, minlength=32) / len(codes)
    np.testing.assert_allclose(mass, ref, atol=0.009)
    python = _CanonicalMPSSampler(state.cores[:-1], 1 << 20, backend="numpy")
    np.testing.assert_array_equal(
        rows, np.concatenate(list(python.batches(len(rows), np.random.default_rng(821))))
    )


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("time", [0.0, 0.71])
def test_quantumai_mps_drives_lindblad_value_and_jvp(backend, time):
    if backend == "rust" and not all(_rust.lindblad_jvp_api()):
        pytest.skip("Rust JVP kernel unavailable")
    model = oq.NativeQuantumStateAI(
        oq.NativeQuantumAIConfig(num_qubits=3, encoding_layers=2, born_order=2)
    )
    state = model.encode_mps([0.4, -0.8, 0.2, 0.13, 0.7])
    dense = state.to_dense()
    assert state.norm() == pytest.approx(1, abs=1e-12)
    paulis = dict(
        I=np.eye(2),
        X=np.array([[0, 1], [1, 0]]),
        Y=np.array([[0, -1j], [1j, 0]]),
        Z=np.diag([1, -1]),
    )

    def moment(word):
        letters = dict(word.sites)
        op = np.kron(
            np.kron(paulis[letters.get(0, "I")], paulis[letters.get(1, "I")]),
            paulis[letters.get(2, "I")],
        )
        return float(np.clip(np.vdot(dense, op @ dense).real, -1, 1))

    hamiltonian = oq.Hamiltonian([oq.PauliString("XZY", 0.3), oq.PauliString("ZZI", 0.12)])
    direction = oq.Hamiltonian([oq.PauliString("IXZ", -0.2), oq.PauliString("XZY", 0.04)])
    plan = PauliLindbladPlan(hamiltonian, {(1, "X"): 0.6})
    observable = oq.PauliString("ZIX", -0.7)
    kwargs = dict(
        hamiltonian_tangent=direction,
        rate_tangents={(1, "X"): 0.09},
        time_tangent=0.3,
        backend=backend,
    )
    expected = plan.value_and_jvp(observable, time, initial_expectation=moment, **kwargs)
    actual = plan.value_and_jvp(observable, time, initial_mps=state, **kwargs)
    np.testing.assert_allclose(
        [actual.value, actual.jvp], [expected.value, expected.jvp], atol=2e-13
    )
    kwargs = dict(samples=1000, seed=351, backend=backend)
    expected = plan.estimate(observable, time, initial_expectation=moment, **kwargs)
    actual = plan.estimate(observable, time, initial_mps=state, **kwargs)
    np.testing.assert_allclose(
        [actual.value, actual.standard_error], [expected.value, expected.standard_error], atol=2e-13
    )
    assert actual.jumps == expected.jumps
    with pytest.raises(oq.ValidationError):
        plan.value_and_jvp(observable, time, initial_mps=state, initial_expectation=moment)
    with pytest.raises(oq.ValidationError):
        plan.estimate(observable, time, initial_mps=state, initial_expectation=moment, **kwargs)


def test_large_mps_and_sparse_orbit_share_initial_moments():
    width = 513
    m = oq.NativeQuantumStateAI(
        oq.NativeQuantumAIConfig(num_qubits=width, encoding_layers=1, max_bond_dim=1, born_order=2)
    )
    state = m.encode_mps(np.linspace(-1, 1, width))
    assert state.max_bond_dim == 1
    assert len(state.sample(shots=10, seed=52)) == 10
    h = oq.SparseHamiltonian([oq.SparsePauliString(width, {width - 1: "X"}, 0.3)])
    plan = PauliLindbladPlan(h, {(width - 1, "Z"): 0.4})
    obs = oq.SparsePauliString(width, {width - 1: "Z"})

    def moment(word):
        if not word.sites:
            return 1.0
        return float(
            np.clip(
                read_words(state.cores, range(width), [word.sites], 1 << 20)[0][word.sites], -1, 1
            )
        )

    expected = plan.value_and_jvp(obs, 2.0, initial_expectation=moment, time_tangent=0.7)
    actual = plan.value_and_jvp(obs, 2.0, initial_mps=state, time_tangent=0.7)
    np.testing.assert_allclose(
        [actual.value, actual.jvp], [expected.value, expected.jvp], atol=2e-12
    )


def test_encoder_simulator_state_and_truncation_bound():
    value = [0.4, -1.2, 0.6, 0.1, 1.0, 0.3]
    model = oq.NativeQuantumStateAI(
        oq.NativeQuantumAIConfig(num_qubits=4, encoding_layers=2, born_order=2, max_bond_dim=1)
    )
    state = model.encode_mps(value)
    exact = oq.statevector(model.to_circuit(value))
    overlap = abs(np.vdot(exact, state.to_dense()))
    distance = np.sqrt(max(0, 1 - overlap**2))
    assert distance <= state.truncation_error + 1e-12
    assert state.truncation_error <= 1.0


def test_learned_channel_and_prototype_return_detached_tensor_trains():
    model = oq.QuantumChannelLearner(3, task="sequence", backend="cpu", seed=21)
    xs = [[0.1, -0.2], [0.1, 0.7], [0.0, 1.0]]
    model.fit(xs, ["ab", "ba", ""], iterations=3)
    conditioned = model.condition(xs[0])
    tt = conditioned.to_mps()
    assert tt.norm() == pytest.approx(1, abs=1e-12)
    reference = model.sample(xs[0], shots=512, backend="numpy", seed=123)
    assert model.sample(xs[0], shots=512, backend="auto", seed=123) == reference
    tt.cores[0] *= 0
    assert conditioned.to_mps().norm() == pytest.approx(1, abs=1e-12)

    prototype = oq.NativeQuantumStateAI(
        oq.NativeQuantumAIConfig(num_qubits=3, born_order=2, encoding_layers=1)
    )
    prototype.fit(xs[:2], ["a", "b"], epochs=1, learning_rate=0.2, repulsion_scale=0.5, lr_decay=1)
    weight = prototype.weight_states[0]
    tt = weight.to_mps()
    assert tt.norm() == pytest.approx(1, abs=1e-12)
    tt.cores[0] *= 0
    assert weight.norm_squared() == pytest.approx(1, abs=1e-12)
