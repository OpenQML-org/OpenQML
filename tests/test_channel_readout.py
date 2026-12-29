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


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda"])
def test_channel_program_changes_named_register_topology_and_preserves_duality(backend):
    if backend == "cpu":
        pytest.importorskip("openqml.sim._cpu_kernels")
    if backend == "cuda" and not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(317)
    vector = rng.normal(size=6) + 1j * rng.normal(size=6)
    vector /= np.linalg.norm(vector)
    rho = _pure(vector)
    split = np.eye(4)[:, [0, 3]]
    embed = np.eye(3)[:, :2]
    merge = np.roll(np.eye(6), 1, axis=0)
    prepared = np.diag(np.sqrt([0.3, 0.7]))[:, :, None]
    program = oq.QuantumChannelProgram(
        {"a": 2, "b": 3},
        [
            oq.QuantumChannelStep(("a",), {"x": 2, "y": 2}, [split]),
            oq.QuantumChannelStep(("y",), {"q": 3}, [embed]),
            oq.QuantumChannelStep(("b", "x"), {"joined": 6}, [merge]),
            oq.QuantumChannelStep(("q",), {}, np.eye(3)[:, None, :]),
            oq.QuantumChannelStep((), {"aux": 2}, prepared),
        ],
        output_order=("aux", "joined"),
    )
    # Tracing y dephases a but must preserve b's conditional off-diagonal terms.
    blocks = rho.reshape(2, 3, 2, 3).copy()
    blocks[0, :, 1, :] = blocks[1, :, 0, :] = 0
    reordered = blocks.transpose(1, 0, 3, 2).reshape(6, 6)
    expected = np.kron(np.diag([0.3, 0.7]), merge @ reordered @ merge.T)
    actual = program.evolve(vector, backend=backend)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert program.output_registers == (("aux", 2), ("joined", 6))
    np.testing.assert_allclose(program.pullback(np.eye(12), backend=backend), np.eye(6), atol=1e-12)
    random = rng.normal(size=(2, 3, 12, 12)) + 1j * rng.normal(size=(2, 3, 12, 12))
    effects = random + random.conj().swapaxes(-1, -2)
    pulled = program.pullback(effects, backend=backend)
    np.testing.assert_allclose(
        np.einsum("ij,...ji->...", actual, effects),
        np.einsum("ij,...ji->...", rho, pulled),
        atol=1e-11,
    )
    classifier = oq.QuantumStateClassifier(backend=backend).fit(np.eye(6), [0, 0, 1, 1, 2, 2])
    readout = oq.QuantumChannelReadout(classifier, program=program)
    recovered = readout.recover(readout.evolve(vector))
    np.testing.assert_allclose(readout.evolve(vector), actual, atol=1e-12)
    np.testing.assert_allclose(
        readout.recover(readout.evolve(readout.reference_state)),
        readout.reference_state,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        readout.probabilities(vector),
        np.trace(readout.effects @ recovered, axis1=-2, axis2=-1).real,
        atol=1e-12,
    )


def test_channel_program_factorized_noise_and_nonadjacent_interaction():
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2.0)
    noise = [np.diag([1.0, np.sqrt(0.97)]), np.array([[0.0, np.sqrt(0.03)], [0, 0]])]
    cnot = np.eye(4)[[0, 1, 3, 2]]
    stages = [oq.QuantumChannelStep(("a",), {"a": 2}, [h])]
    stages.append(oq.QuantumChannelStep(("a", "c"), {"a": 2, "c": 2}, [cnot]))
    stages.extend(oq.QuantumChannelStep(("c",), {"c": 2}, noise) for _ in range(40))
    program = oq.QuantumChannelProgram(
        {"a": 2, "b": 3, "c": 2}, stages, output_order=("a", "b", "c"), max_memory_mb=1
    )
    initial = np.zeros(12)
    initial[2] = 1  # b=1, a=c=0
    bell = np.zeros(12)
    bell[[2, 9]] = 1 / np.sqrt(2.0)
    survival = 0.97**40
    expected = _pure(bell)
    expected[9, 9] *= survival
    expected[2, 9] *= np.sqrt(survival)
    expected[9, 2] *= np.sqrt(survival)
    expected[8, 8] = (1 - survival) / 2
    np.testing.assert_allclose(program.evolve(initial, backend="numpy"), expected, atol=1e-12)


def test_channel_program_validates_wires_and_physical_channels():
    identity = [np.eye(2)]
    with pytest.raises(ValidationError, match="distinct live"):
        oq.QuantumChannelProgram({"a": 2}, [oq.QuantumChannelStep(("a", "a"), {}, identity)])
    with pytest.raises(ValidationError, match="overwrite"):
        oq.QuantumChannelProgram(
            {"a": 2, "b": 2}, [oq.QuantumChannelStep(("a",), {"b": 2}, identity)]
        )
    with pytest.raises(ValidationError, match="trace-preserving"):
        oq.QuantumChannelProgram(
            {"a": 2}, [oq.QuantumChannelStep(("a",), {"b": 2}, [np.eye(2) / 2])]
        )
    with pytest.raises(ValidationError, match="Output order"):
        oq.QuantumChannelProgram({"a": 2}, [], output_order=["a", "a"])
    discard = oq.QuantumChannelProgram(
        {"a": 2}, [oq.QuantumChannelStep(("a",), {}, np.eye(2)[:, None, :])]
    )
    np.testing.assert_allclose(discard.evolve([1, 0], backend="numpy"), [[1]])
    np.testing.assert_allclose(discard.pullback([[3]], backend="numpy"), 3 * np.eye(2))
    prep = oq.QuantumChannelProgram({}, [oq.QuantumChannelStep((), {"a": 2}, [[[0], [1]]])])
    np.testing.assert_allclose(prep.evolve([[1]], backend="numpy"), np.diag([0, 1]))
    with pytest.raises(ResourceError):
        oq.QuantumChannelProgram({"a": 128}, [], max_memory_mb=1e-3).evolve(
            np.eye(128)[0], backend="numpy"
        )


def test_existing_discourse_channel_uses_ordered_general_executor():
    from openqml.quantumai.discocirc_language import apply_local_kraus, discourse_partial_trace

    rng = np.random.default_rng(271)
    vector = rng.normal(size=12) + 1j * rng.normal(size=12)
    vector /= np.linalg.norm(vector)
    rho = _pure(vector)
    swap_order = vector.reshape(2, 3, 2).transpose(2, 0, 1).reshape(4, 3)
    expected = swap_order @ swap_order.conj().T
    np.testing.assert_allclose(discourse_partial_trace(rho, [2, 0], [2, 3, 2]), expected)
    unitary = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    evolved = (unitary @ swap_order).reshape(2, 2, 3).transpose(1, 2, 0).ravel()
    np.testing.assert_allclose(
        apply_local_kraus(rho, [unitary], [2, 0], [2, 3, 2]), _pure(evolved), atol=1e-12
    )
    with pytest.raises(ValidationError, match="distinct"):
        discourse_partial_trace(rho, [0, 0], [2, 3, 2])
    with pytest.raises(ValidationError, match="trace-preserving"):
        apply_local_kraus(rho, [np.eye(3) / 2], [1], [2, 3, 2])


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda"])
def test_channel_program_trains_shared_local_weights_and_fixed_rectangular_stage(backend):
    if backend == "cpu":
        pytest.importorskip("openqml.sim._cpu_kernels")
    if backend == "cuda" and not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("CUDA unavailable")
    theta = 0.31
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    embedding = np.eye(3)[:, :2]

    def make(weight):
        return oq.QuantumChannelProgram(
            {"a": 2, "b": 2},
            [
                oq.QuantumChannelStep(("a",), {"a": 2}, [weight]),
                oq.QuantumChannelStep(("b",), {"b": 2}, [weight]),
                oq.QuantumChannelStep(("b",), {"c": 3}, [embedding]),
            ],
            output_order=("c", "a"),
        )

    original, expected = make(np.eye(2)), make(rotation)
    rng = np.random.default_rng(299)
    states = rng.normal(size=(12, 4)) + 1j * rng.normal(size=(12, 4))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    targets = [expected.evolve(state, backend="numpy") for state in states]
    trained, report = original.fit(
        states,
        targets,
        trainable_steps={0: "local", 1: "local"},
        iterations=100,
        tolerance=1e-12,
        batch_size=3,
        backend=backend,
    )
    assert isinstance(report, oq.QuantumChannelFitReport)
    assert report.trainable_groups == ((0, 1),)
    assert report.samples == len(states)
    assert report.loss_history[-1] < 1e-9
    assert np.all(np.diff(report.loss_history) <= 1e-12)
    np.testing.assert_allclose(trained.weight_state(0), trained.weight_state(1))
    np.testing.assert_allclose(trained.weight_state(2), original.weight_state(2))
    np.testing.assert_allclose(original.weight_state(0), np.eye(2).ravel() / np.sqrt(2))
    np.testing.assert_allclose(trained.pullback(np.eye(6), backend=backend), np.eye(4), atol=1e-10)


def test_channel_program_trains_rectangular_noisy_channel_with_spectator_register():
    def damping(p):
        return np.array(
            [
                [[1, 0], [0, np.sqrt(1 - p)], [0, 0]],
                [[0, np.sqrt(p)], [0, 0], [0, 0]],
            ]
        )

    def make(p, budget=None):
        return oq.QuantumChannelProgram(
            {"a": 2, "spectator": 3},
            [oq.QuantumChannelStep(("a",), {"out": 3}, damping(p))],
            output_order=("out", "spectator"),
            max_memory_mb=budget,
        )

    rng = np.random.default_rng(12)
    states = rng.normal(size=(9, 6)) + 1j * rng.normal(size=(9, 6))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    original, desired = make(0.1), make(0.48)
    targets = [desired.evolve(state, backend="numpy") for state in states]
    trained, report = original.fit_records(
        lambda: zip(states, targets, strict=True),
        backend="numpy",
        iterations=120,
        batch_size=2,
        tolerance=1e-12,
    )
    assert report.loss_history[-1] < report.loss_history[0] * 1e-5
    np.testing.assert_allclose(trained.pullback(np.eye(9), backend="numpy"), np.eye(6), atol=1e-10)
    assert np.linalg.norm(trained.weight_state(0)) == pytest.approx(1.0)
    with pytest.raises(ResourceError):
        make(0.1, 0.006).fit(states, targets, backend="numpy")
    with pytest.raises(ValidationError):
        original.fit(states, targets[:-1], backend="numpy")
    with pytest.raises(ValidationError):
        original.fit(states, targets, backend="numpy", learning_rate=True)


def test_channel_program_rejects_mutating_training_records_and_invalid_weight_groups():
    model = oq.QuantumChannelProgram(
        {"a": 2},
        [
            oq.QuantumChannelStep(("a",), {"a": 2}, [np.eye(2)]),
            oq.QuantumChannelStep(("a",), {"b": 3}, [np.eye(3)[:, :2]]),
        ],
    )
    a = np.array([1, 0])
    b = np.array([np.sqrt(0.9), np.sqrt(0.1), 0])
    with pytest.raises(ValidationError, match="same Kraus"):
        model.fit([a], [b], trainable_steps={0: "share", 1: "share"}, backend="numpy")

    calls = 0

    def records():
        nonlocal calls
        calls += 1
        yield a, b if calls == 1 else np.array([1, 0, 0])

    with pytest.raises(ValidationError, match="changed"):
        model.fit_records(records, trainable_steps=[0], backend="numpy")


def test_channel_training_recomputation_matches_reverse_tape():
    from openqml.quantumai._channel_training import _Training

    def make(budget):
        return oq.QuantumChannelProgram(
            {"a": 2, "b": 8},
            [oq.QuantumChannelStep(("a",), {"a": 2}, [np.eye(2)])] * 30,
            max_memory_mb=budget,
        )

    source = np.eye(16, dtype=complex)[0]
    target = 0.8 * source + 0.6j * np.eye(16)[8]

    def records():
        return [(source, target)]

    groups = {i: "shared" for i in range(30)}
    tape = _Training(make(4), records, groups, "numpy", None)
    recompute = _Training(make(0.13), records, groups, "numpy", None)
    assert tape.use_tape and not recompute.use_tape
    a, ga = tape.objective(tape.weights, differentiate=True)
    b, gb = recompute.objective(recompute.weights, differentiate=True)
    assert a == pytest.approx(b)
    np.testing.assert_allclose(ga, gb, atol=1e-12)


def test_complex_rectangular_local_gradient_matches_directional_derivative():
    from openqml.quantumai._channel_training import _apply, _local_gradient
    from openqml.quantumai._native_dense import DenseQuantumKernels

    rng = np.random.default_rng(236)

    def complex_array(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    q, _ = np.linalg.qr(complex_array((6, 2)))
    operators = q.reshape(2, 3, 2)
    program = oq.QuantumChannelProgram(
        {"left": 3, "right": 2},
        [oq.QuantumChannelStep(("right",), {"result": 3}, operators)],
    )
    node = program._nodes[0]
    source = complex_array((3, 6, 6))
    source = source @ source.conj().swapaxes(-1, -2)
    source /= np.trace(source, axis1=-2, axis2=-1)[:, None, None]
    effect = complex_array((3, 9, 9))
    effect = effect + effect.conj().swapaxes(-1, -2)
    direction = complex_array(operators.shape)
    k = DenseQuantumKernels("numpy")
    gradient = _local_gradient(k, node, source, effect, operators)

    def objective(ops):
        return np.vdot(effect, _apply(k, node, source, ops)).real

    epsilon = 1e-6
    finite = (
        objective(operators + epsilon * direction) - objective(operators - epsilon * direction)
    ) / (2 * epsilon)
    np.testing.assert_allclose(np.vdot(gradient, direction).real, finite, rtol=1e-7, atol=1e-8)


def test_trainable_channel_can_prepare_and_discard_registers():
    phase = 0.4
    initial = np.array([1, 0], complex)
    target = np.array([np.cos(phase), 1j * np.sin(phase)])
    program = oq.QuantumChannelProgram(
        {"discard": 3},
        [
            oq.QuantumChannelStep(("discard",), {}, np.eye(3).reshape(3, 1, 3)),
            oq.QuantumChannelStep((), {"prepared": 2}, initial.reshape(1, 2, 1)),
        ],
    )
    model, report = program.fit(
        np.eye(3),
        [target] * 3,
        trainable_steps=[1],
        iterations=80,
        backend="numpy",
    )
    assert report.loss_history[-1] < 1e-8
    np.testing.assert_allclose(model.evolve(np.eye(3)[1]), _pure(target), atol=1e-4)
    np.testing.assert_allclose(model.pullback(np.eye(2)), np.eye(3), atol=1e-10)
