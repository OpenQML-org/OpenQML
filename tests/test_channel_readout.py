"""Shared-state measurements, noncommuting channels and support-aware recovery."""

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ResourceError, ValidationError
from openqml.quantumai._state_transfer import _sequence_loss_numpy, sequence_loss


def _pure(vector):
    return np.outer(vector, vector.conj())


def _bell(sign):
    first = np.eye(2).reshape(1, 2, 2) / np.sqrt(2)
    last = np.diag([1, sign]).reshape(2, 2, 1)
    return oq.QuantumSequenceOutput([first, last], 0.0)


def test_nonlocal_joint_povm_distinguishes_identical_local_marginals():
    assert oq.QuantumChannelReadout is oq.quantumai.QuantumChannelReadout
    a, b = _bell(1j), _bell(-1j)
    for output in (a, b):
        for wire in (0, 1):
            np.testing.assert_allclose(output.reduced_density([wire]), np.eye(2) / 2)
    states = [output.reduced_density([0, 1]) for output in (a, b)]
    classifier = oq.QuantumStateClassifier(backend="numpy").fit(states, [3, 7])
    joint = oq.QuantumChannelReadout(classifier, unitaries=[np.eye(4)], kraus=[np.eye(4)])
    assert joint.measure(a, wires=[0, 1])[0] > 0.999
    assert joint.measure(b, wires=[0, 1])[1] > 0.999
    with pytest.raises(ValidationError, match="dimension"):
        joint.measure(a, wires=[1])
    with pytest.raises(ValidationError, match="distinct"):
        a.reduced_density([0, 0])


def test_reduction_follows_requested_order_and_does_not_expand_hidden_sites():
    rng = np.random.default_rng(52)
    sites = [
        rng.normal(size=(left, 2, right)) + 1j * rng.normal(size=(left, 2, right))
        for left, right in ((1, 2), (2, 3), (3, 2), (2, 1))
    ]
    vector = np.einsum("iab,bcd,def,fgh->aceg", *sites)
    vector /= np.linalg.norm(vector)
    sites[0] /= np.linalg.norm(np.einsum("iab,bcd,def,fgh->aceg", *sites))
    matrix = vector.transpose(3, 0, 1, 2).reshape(4, 4)
    expected = matrix @ matrix.conj().T
    np.testing.assert_allclose(
        oq.QuantumSequenceOutput(sites, 0).reduced_density([3, 0]), expected, atol=1e-13
    )
    filler = np.array([1, 0]).reshape(1, 2, 1)
    output = oq.QuantumSequenceOutput([filler] * 1100 + sites, 0)
    np.testing.assert_allclose(
        output.reduced_density([1103, 1100], max_memory_mb=1), expected, atol=1e-13
    )
    with pytest.raises(ResourceError):
        output.reduced_density(range(1100), max_memory_mb=1)


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda"])
def test_ordered_channel_petz_and_compiled_povm(backend):
    if backend == "cpu":
        pytest.importorskip("openqml.sim._cpu_kernels")
    if backend == "cuda" and not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("CUDA unavailable")
    states = np.array([[1, 0], [0, 1], [1, 1j]], complex)
    states[-1] /= np.sqrt(2)
    classifier = oq.QuantumStateClassifier(backend=backend).fit(states, [1, 2, 1])
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    s = np.diag([1, 1j])
    noise = [np.diag([1, np.sqrt(0.65)]), np.array([[0, np.sqrt(0.35)], [0, 0]])]
    r = oq.QuantumChannelReadout(classifier, unitaries=[h, s], kraus=noise)
    evolved = r.evolve(states[0])
    np.testing.assert_allclose(evolved, sum(_pure(k @ s @ h @ states[0]) for k in noise))
    swapped = oq.QuantumChannelReadout(classifier, unitaries=[s, h], kraus=noise)
    assert np.linalg.norm(evolved - swapped.evolve(states[0])) > 0.1
    sigma = r.reference_state
    np.testing.assert_allclose(r.recover(r.evolve(sigma)), sigma, atol=1e-11)
    for effects in (r.effects, r.compiled_effects):
        np.testing.assert_allclose(effects.sum(axis=0), np.eye(2), atol=1e-11)
        assert np.min(np.linalg.eigvalsh(effects)) > -1e-12
    for state in [*states, sigma]:
        recovered = r.recover(r.evolve(state))
        assert np.trace(recovered) == pytest.approx(1.0)
        probs = np.trace(r.effects @ recovered, axis1=-2, axis2=-1).real
        np.testing.assert_allclose(r.probabilities(state), probs, atol=1e-11)


def test_rectangular_channel_completes_null_support_and_rejects_invalid_inputs():
    m = oq.QuantumStateClassifier(backend="numpy").fit(np.eye(3), [0, 1, 2])
    isometry = np.eye(4)[:, :3]
    r = oq.QuantumChannelReadout(m, unitaries=[np.eye(3)], kraus=[isometry])
    np.testing.assert_allclose(r.recover(np.eye(4)[-1]), r.reference_state, atol=1e-12)
    np.testing.assert_allclose(r.recover(r.evolve(np.eye(3)[0])), np.diag([1, 0, 0]), atol=1e-12)
    with pytest.raises(ValidationError, match="trace-preserving"):
        oq.QuantumChannelReadout(m, unitaries=[np.eye(3)], kraus=[isometry / 2])
    with pytest.raises(ValidationError, match="unitary"):
        oq.QuantumChannelReadout(m, unitaries=[2 * np.eye(3)], kraus=[isometry])
    with pytest.raises(ValidationError):
        r.probabilities(np.diag([2.0, -1.0, 0.0]))
    with pytest.raises(ValidationError):
        r.evolve([0, 0, 0])


def test_learned_transfer_output_feeds_compiled_measurement():
    model = oq.QuantumStateTransducer(oq.QuantumTransducerConfig(bond_dim=2, seed=21))
    model.fit(["0", "1"], ["0", "1"], iterations=40)
    outputs = [model.condition(s) for s in model.input_symbols]
    states = [output.reduced_density([1, 0]) for output in outputs]
    classifier = oq.QuantumStateClassifier(backend="numpy").fit(states, [0, 1])
    r = oq.QuantumChannelReadout(classifier, unitaries=[np.eye(4)], kraus=[np.eye(4)])
    for i, output in enumerate(outputs):
        assert r.measure(output, wires=[1, 0])[i] > 0.99


@pytest.mark.parametrize("bond,steps,symbols", [(1, 1, 1), (2, 1407, 3), (5, 12, 6), (24, 3, 3)])
def test_fused_transfer_matches_reference_and_accumulates(bond, steps, symbols):
    native = pytest.importorskip("openqml.sim._cpu_kernels")
    rng = np.random.default_rng(4)
    shape = (5, symbols, bond, bond)
    w = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    w /= np.linalg.norm(w)
    x = rng.integers(5, size=steps, dtype=np.int64)
    y = rng.integers(int(symbols > 1), symbols, size=steps, dtype=np.int64)
    y[-1] = 0
    ref, fused, auto = (w.copy() for _ in range(3))
    loss = _sequence_loss_numpy(w, x, y, ref)
    for fun, g in ((native.state_transfer_loss, fused), (sequence_loss, auto)):
        assert fun(w, x, y, g) == pytest.approx(loss, abs=1e-9)
        assert fun(w, x, y, None) == pytest.approx(loss, abs=1e-9)
        np.testing.assert_allclose(g, ref, atol=2e-9, rtol=1e-9)


def test_fused_transfer_validates_buffers_and_support():
    native = pytest.importorskip("openqml.sim._cpu_kernels")
    w = np.zeros((2, 2, 1, 1), complex)
    w[0, 0] = 1
    x = np.array([0], dtype=np.int64)
    assert sequence_loss(w, x, x + 1) == np.inf
    with pytest.raises(oq.NumericalError):
        sequence_loss(w, x, x + 1, np.zeros_like(w))
    for bad in (x - 1, x + 2, x.astype(np.int32), x[:0]):
        with pytest.raises(ValueError):
            native.state_transfer_loss(w, bad, x, None)
    with pytest.raises(ValueError):
        native.state_transfer_loss(w, x, x, w)


def test_joint_training_counts_input_and_bond_projection_success():
    model = oq.QuantumStateTransducer(oq.QuantumTransducerConfig(bond_dim=3, seed=17))
    queries, targets = ["01", "1", "10"], ["1", "01", "00"]
    report = model.fit(queries, targets, iterations=30, joint=True)
    assert report.loss_history[-1] < report.loss_history[0]
    losses = []
    for query, target in zip(queries, targets, strict=True):
        output = model.condition(query)
        joint = model.log_fidelity(query, target, joint=True)
        losses.append(-joint)
        assert joint == pytest.approx(
            output.log_success_probability + model.log_fidelity(query, target), abs=1e-9
        )
        ket = np.eye(3)[0]
        for pos in range(len(query) + model.extra_steps):
            ops = model.transfer_instrument(
                query[pos] if pos < len(query) else None, first=pos == 0
            )
            gram = sum(k.conj().T @ k for k in ops)
            np.testing.assert_allclose(gram, np.eye(3), atol=1e-12)
            symbol = model.output_symbols.index(target[pos]) + 1 if pos < len(target) else 0
            ket = ops[symbol] @ ket
        assert abs(ket[0]) ** 2 == pytest.approx(np.exp(joint), rel=1e-10)
    assert report.loss_history[-1] == pytest.approx(np.mean(losses), abs=1e-10)


def test_joint_gradient_in_complex_directions():
    from openqml.quantumai._state_transfer import _joint_loss_numpy

    rng = np.random.default_rng(71)
    w = rng.normal(size=(3, 4, 3, 3)) + 1j * rng.normal(size=(3, 4, 3, 3))
    w /= np.linalg.norm(w)
    x, y = [1, 2, 1, 2, 1], [2, 1, 2, 3, 0]
    actual = np.zeros_like(w)
    expected = np.zeros_like(w)
    loss = sequence_loss(w, x, y, actual, joint=True)
    assert loss == pytest.approx(_joint_loss_numpy(w, x, y, expected))
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    delta = rng.normal(size=w.shape) + 1j * rng.normal(size=w.shape)
    h = 1e-7
    plus = sequence_loss(w + h * delta, x, y, joint=True)
    minus = sequence_loss(w - h * delta, x, y, joint=True)
    assert (plus - minus) / (2 * h) == pytest.approx(np.vdot(actual, delta).real, abs=1e-6)


@pytest.mark.parametrize("dim", [2, 3, 7, 33])
def test_native_born_kernel_uses_hermitian_effects_without_transpose(dim):
    cpu = pytest.importorskip("openqml.sim._cpu_kernels")
    from openqml.quantumai._native_dense import DenseQuantumKernels

    rng = np.random.default_rng(72)
    vectors = rng.normal(size=(dim + 4, dim)) + 1j * rng.normal(size=(dim + 4, dim))
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    states = np.stack([_pure(v) for v in vectors[:4]])
    basis = np.linalg.qr(vectors[4:])[0]
    effects = np.stack([_pure(v) for v in basis])
    expected = np.einsum("nij,kji->nk", states, effects).real
    probs = np.zeros_like(expected, order="C")
    cpu.born_readout(states, effects, probs)
    np.testing.assert_allclose(probs, expected, atol=1e-13)
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    actual = DenseQuantumKernels("cpu").born(states[::-1], effects[::-1])
    np.testing.assert_allclose(actual, expected[::-1, ::-1], atol=1e-13)
    with pytest.raises(ValueError):
        cpu.born_readout(states, effects, probs.view(np.float32))
    with pytest.raises(ValueError):
        cpu.born_readout(
            states, effects, states.view(float).ravel()[: probs.size].reshape(probs.shape)
        )


def test_rectangular_petz_retrodiction_with_more_outcomes_than_dimensions():
    engine = oq.quantumai.PetzBayesianRetrodictionEngine()
    rng = np.random.default_rng(90)
    v = np.linalg.qr(rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3)))[0]
    ket = np.array([1.0, 0, 1j]) / np.sqrt(2)
    ref = np.diag([0.2, 0.3, 0.5])
    basis = np.linalg.qr(rng.normal(size=(7, 5)) + 1j * rng.normal(size=(7, 5)))[0]
    effects = [_pure(a.conj()) for a in basis]
    report = engine.run_petz_retrodiction_audit(
        state=ket, reference=ref, kraus=[v], effects=effects
    )
    np.testing.assert_allclose(report.born_probs, np.abs(basis @ v @ ket) ** 2, atol=1e-13)
    np.testing.assert_allclose(report.recovered_state, _pure(ket), atol=1e-12)
    assert report.fidelity_gain is None and report.noisy_fidelity is None
    assert report.bures_distance < 1e-6
    assert report.bayesian_total_prob_err < 1e-12
    assert report.functorial_composition_err < 1e-12
    for p, post in zip(report.prior_probs, report.posterior_states, strict=True):
        assert p > 0 and np.isclose(np.trace(post), 1)
    with pytest.raises(ValidationError):
        engine.run_petz_retrodiction_audit(
            state=ket, reference=ref, kraus=[v], effects=effects[:-1]
        )
    with pytest.raises(ValidationError):
        engine.run_petz_retrodiction_audit(state=ket, reference=ref, kraus=[v / 2], effects=effects)
    with pytest.raises(ValidationError):
        engine.run_petz_retrodiction_audit(
            state=ket, reference=ref, kraus=[v], effects=[2 * np.eye(5), -np.eye(5)]
        )
    with pytest.raises(ResourceError):
        engine.run_petz_retrodiction_audit(
            state=ket, reference=ref, kraus=[v], effects=effects, max_memory_mb=1e-4
        )


def test_petz_zero_probability_and_disjoint_support_have_no_fictitious_posterior():
    report = oq.quantumai.PetzBayesianRetrodictionEngine().run_petz_retrodiction_audit(
        state=[0, 1],
        reference=[1, 0],
        kraus=[np.eye(2)],
        effects=[np.diag(row) for row in np.eye(2)],
    )
    assert report.prior_probs == (1, 0)
    assert report.born_probs == (0, 1)
    assert report.posterior_states[1] is None and report.dpi_drop_delta_d is None
    np.testing.assert_allclose(report.recovered_state, np.diag([1, 0]))
    assert report.bures_distance == pytest.approx(np.sqrt(2))


def test_learned_channel_retrodiction_matches_second_register():
    model = oq.QuantumChannelLearner(3, task="sequence", backend="cpu", seed=42)
    data = np.random.default_rng(13).normal(size=(4, 2))
    model.fit(data, [str(i) * 2 for i in range(len(data))], iterations=2)
    ref = np.eye(3) / 3
    report = model.audit_recovery(data[0], reference=ref)
    output = model.condition(data[0])
    width = len(model.output_symbols).bit_length()
    measured = output.reduced_density(output.output_wires[width:])
    np.testing.assert_allclose(
        report.born_probs, np.diag(measured).real[: len(report.born_probs)], atol=1e-12
    )
    assert report.tp_err < 1e-10 and report.fixed_point_err < 1e-10
    assert report.bayesian_total_prob_err < 1e-10


def test_interference_embeds_all_outcomes_in_basis_order():
    from openqml.quantumai._interference import interfere

    short = np.array([0.0, 1.0])
    long = np.arange(13, dtype=float)
    long /= long.sum()
    result = interfere([0.0], [0.2, 0.7], short, long)
    expected = np.sqrt(long)
    expected[1] += 1
    np.testing.assert_allclose(result, expected / np.linalg.norm(expected))
