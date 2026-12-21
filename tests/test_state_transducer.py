"""Checks on probability, coherent input, held-out strings and checkpoint contents."""

from itertools import accumulate, permutations, product
from operator import xor

import numpy as np
import pytest

from openqml import (
    NativeQuantumAIConfig,
    QuantumSequenceConfig,
    QuantumStateSequenceAI,
    QuantumStateTransducer,
    QuantumTransducerConfig,
)
from openqml.errors import ResourceError, ValidationError
from openqml.quantumai._state_transfer import sequence_loss
from openqml.sim._mps import _mps_add, mps_inner_product


def _dense(sites):
    vector = np.ones((1, 1), complex)
    for a in sites:
        vector = (vector @ a.reshape(a.shape[0], -1)).reshape(-1, a.shape[-1])
    return vector.ravel()


def _prefix(string):
    return "".join(map(str, accumulate(map(int, string), xor)))


def _binary(length):
    return ["".join(xs) for xs in product("01", repeat=length)]


def test_exact_forward_reverse_and_padding():
    rng = np.random.default_rng(760)
    shape = (3, 3, 2, 2)
    state = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    state /= np.linalg.norm(state)
    x = [2, 1, 2]
    target = [2, 1, 0]
    g = np.zeros_like(state)
    loss = sequence_loss(state, x, target, g)
    raw = {}
    for length in range(4):
        for out in product((1, 2), repeat=length):
            w = out + (0,) * (3 - length)
            v = np.eye(2)[0]
            for i, j in zip(x, w, strict=True):
                v = v @ state[i, j]
            raw[w] = abs(v[0]) ** 2
    assert np.exp(-loss) == pytest.approx(raw[tuple(target)] / sum(raw.values()), abs=1e-13)
    for direction in (1, 1j):
        delta = rng.normal(size=shape) * direction
        h = 1e-7
        numeric = (
            sequence_loss(state + h * delta, x, target)
            - sequence_loss(state - h * delta, x, target)
        ) / (2 * h)
        assert np.vdot(g, delta).real == pytest.approx(numeric, abs=3e-7)


def test_longer_held_out_strings_and_checkpoint(tmp_path):
    train = sum((_binary(k) for k in range(1, 4)), [])
    m = QuantumStateTransducer(QuantumTransducerConfig(bond_dim=2, seed=42))
    with pytest.raises(ValidationError, match="Train"):
        m.generate(train[0])
    report = m.fit(train, list(map(_prefix, train)), iterations=120)
    assert report.loss_history[-1] < 1e-6
    assert report.weight_norm_error < 1e-12
    sites = m.weight_state.sites
    assert mps_inner_product(sites, sites) == pytest.approx(1.0)
    path = m.save_quantum_weights(tmp_path / "trained")
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"metadata", "amplitudes"}
        assert archive["amplitudes"].dtype == np.complex128
        assert all(word not in str(archive["metadata"]) for word in _binary(6))
    loaded = QuantumStateTransducer.load_quantum_weights(path, max_memory_mb=16)
    for query in _binary(6):
        assert loaded.fidelity(query, _prefix(query)) > 0.99999
        assert loaded.generate(query, seed=7) == _prefix(query)
    query = "10" * 600
    assert loaded.fidelity(query, _prefix(query)) > 0.999
    assert len(loaded.encode_input(query)) == 2400
    assert loaded.generate(query, seed=7) == _prefix(query)
    with pytest.raises(ValidationError, match="alphabet"):
        loaded.condition(chr(0x2603))


def test_superposition_projects_coherently():
    m = QuantumStateTransducer(QuantumTransducerConfig(bond_dim=3, seed=73))
    words = _binary(2)
    m.fit(words, [s[::-1] for s in words], iterations=2)
    a, b = words[0], words[-1]
    ca, cb = m.condition(a), m.condition(b)
    a_state, b_state = m.encode_input(a), m.encode_input(b)
    np.testing.assert_allclose(
        _dense(m.condition_state(a_state).sites), _dense(ca.sites), atol=1e-12
    )
    a_state[0] /= np.sqrt(2)
    b_state[0] *= 1j / np.sqrt(2)
    superposition = _mps_add(a_state, b_state)
    joint = m.condition_state(superposition)

    def unnormalized(output):
        return np.sqrt(output.success_probability) * _dense(output.sites)

    np.testing.assert_allclose(
        unnormalized(joint), (unnormalized(ca) - 1j * unnormalized(cb)) / np.sqrt(2), atol=1e-13
    )
    superposition[0] *= 2
    with pytest.raises(ValidationError, match="norm"):
        m.condition_state(superposition)


def test_equivariant_weight_state_and_relabelled_measurements(tmp_path):
    group = "".join(chr(0x4E00 + i) for i in range(4))
    config = QuantumTransducerConfig(
        bond_dim=1, exchangeable_symbols=group, symbol_slots=2, seed=42
    )
    m = QuantumStateTransducer(config)

    def pair(a, b):
        return a + "(" + b + ")=", b + "[" + a + "]!"

    train, target = pair(*group[:2])
    m.fit([train], [target], iterations=160)
    m = QuantumStateTransducer.load_quantum_weights(
        m.save_quantum_weights(tmp_path / "equivariant")
    )
    for a, b in permutations(group, 2):
        x, y = pair(a, b)
        assert m.fidelity(x, y) > 0.9999
        assert m.generate(x, seed=8) == y
    with pytest.raises(ResourceError):
        QuantumStateTransducer(
            QuantumTransducerConfig(
                1, exchangeable_symbols=group, symbol_slots=10**9, max_memory_mb=1
            )
        )


def test_extra_steps_empty_unicode_and_budget():
    m = QuantumStateTransducer(QuantumTransducerConfig(bond_dim=2, seed=74, max_memory_mb=2))
    words = ["", "a", "b"]
    m.fit(words, [c + c for c in words], iterations=5)
    assert m.extra_steps == 1
    for x in words:
        assert sum(
            m.fidelity(x, "".join(w)) for n in range(len(x) + 2) for w in product("ab", repeat=n)
        ) == pytest.approx(1)
    before = m.amplitudes
    with pytest.raises(ResourceError):
        m.fit(["a" * 100000], ["b"], iterations=80)
    np.testing.assert_array_equal(before, m.amplitudes)
    m.fit(["\0", "😀"], ["🕊", "\0"], iterations=3)
    assert "\0" in m.output_symbols
    assert len(m.sample("😀", shots=4, seed=3)) == 4


def test_joint_register_grows_with_utf8_and_rolls_back(tmp_path):
    m = QuantumStateSequenceAI(
        QuantumSequenceConfig(
            NativeQuantumAIConfig(num_qubits=4, max_memory_mb=8, born_order=2, encoding_layers=2)
        )
    )
    a, b = [1.0, 0.0], [-1.0, 0.0]
    short = chr(0x3BB)
    long = chr(0x1F310) * 12
    m.train_step(a, short, learning_rate=0.3)
    assert m.output_qubits == 19
    assert m.fidelity(a, long) == 0
    with pytest.raises(ValidationError):
        m.train_step(b, long, learning_rate=-1)
    assert m.output_qubits == 19
    with pytest.raises(ResourceError):
        m.train_step(b, long * 100, learning_rate=0.3)
    assert m.generate(a) == short
    m.fit([a, b], [short, long], epochs=10, learning_rate=0.5, seed=42)
    assert m.output_qubits == 433
    restored = QuantumStateSequenceAI.load_quantum_weights(
        m.save_quantum_weights(tmp_path / "joint")
    )
    assert restored.config.output_qubits is None
    assert restored.output_qubits == 433
    for query, target in ((a, short), (b, long)):
        assert restored.fidelity(query, target) > 0.999
        assert restored.generate(query, seed=42) == target


def test_batched_measurement_preserves_seeded_joint_draws():
    from openqml.quantumai.state_sequence import _sample_register

    model = QuantumStateTransducer(QuantumTransducerConfig(3, seed=64, max_memory_mb=1))
    words = _binary(3)
    model.fit(words, [word[::-1] for word in words], iterations=1)
    query = "".join(words)
    rng = np.random.default_rng(14)
    sites = model.condition(query).sites
    shots = 1103
    expected = [model._decode(_sample_register(sites, rng)) for _ in range(shots)]
    assert len(set(expected)) > 1
    assert model.sample(query, shots=shots, seed=14) == expected
    with pytest.raises(ResourceError):
        model.sample(query, shots=10**12)


@pytest.mark.parametrize("bond", [1, 2, 3, 5])
def test_memory_channel_polar_gradient_and_native_path(bond):
    from openqml.quantumai._state_channel import polar_channel
    from openqml.quantumai._state_transfer import _joint_loss_numpy

    rng = np.random.default_rng(812)
    shape = (3, 4, bond, bond)

    def random_block():
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    raw = random_block()
    x, y = [1, 2, 1, 0], [2, 1, 3, 0]
    # A normalized isometry also tests equal nonzero singular values.
    for point in (raw, polar_channel(raw)[0]):
        state, pullback = polar_channel(point)
        assert np.linalg.norm(state) == pytest.approx(1)
        grad = np.zeros_like(state)
        reference = np.zeros_like(state)
        loss = sequence_loss(state, x, y, grad, channel=True)
        expected = _joint_loss_numpy(state, x, y, reference, channel=True)
        assert loss == pytest.approx(expected, abs=1e-11)
        np.testing.assert_allclose(grad, reference, atol=1e-10)
        direction = random_block()
        step = 1e-7
        plus = sequence_loss(polar_channel(point + step * direction)[0], x, y, channel=True)
        minus = sequence_loss(polar_channel(point - step * direction)[0], x, y, channel=True)
        slope = np.vdot(pullback(grad), direction).real
        assert slope == pytest.approx((plus - minus) / (2 * step), abs=2e-6)


@pytest.mark.parametrize("bond", [1, 3])
def test_complete_memory_channel_and_blank_coarse_graining(bond):
    model = QuantumStateTransducer(QuantumTransducerConfig(bond, seed=42, trace_preserving=True))
    model.fit(["a", "b", "a"], ["yz", "", "z"], iterations=2)
    for symbol in [None, *model.input_symbols]:
        ops = model.transfer_instrument(symbol, first=True)
        np.testing.assert_allclose(ops, model.transfer_instrument(symbol, first=False))
        np.testing.assert_allclose(sum(op.conj().T @ op for op in ops), np.eye(bond), atol=1e-12)
    output = model.condition("a")
    assert output.success_probability == 1
    expected = output.reduced_density(output.output_wires).diagonal().real.reshape(4, 4)
    assert model.fidelity("a", "") == pytest.approx(expected[0].sum(), abs=1e-12)
    total = model.fidelity("a", "")
    for i, y in enumerate(model.output_symbols, 1):
        for j, z in enumerate(("", *model.output_symbols)):
            p = model.fidelity("a", y + z)
            assert p == pytest.approx(expected[i, j], abs=1e-12)
            assert p == model.fidelity("a", y + z, joint=True)
            total += p
    assert total == pytest.approx(1.0, abs=1e-12)
    assert model.fidelity("a", "zzz") == 0.0
    assert all(len(s) <= 2 for s in model.sample("a", shots=64, seed=7))


def test_channel_coherent_input_retains_control_phase_and_memory():
    model = QuantumStateTransducer(QuantumTransducerConfig(3, seed=73, trace_preserving=True))
    words = _binary(2)
    model.fit(words, words, iterations=3)
    a, b = model.encode_input(words[0]), model.encode_input(words[-1])
    ca, cb = model.condition_state(a), model.condition_state(b)
    a[0] /= np.sqrt(2)
    b[0] *= 1j / np.sqrt(2)
    pure = model.condition_state(_mps_add(a, b))
    assert pure.success_probability == 1 and pure.memory_qubits == 2
    np.testing.assert_allclose(
        _dense(pure.sites), (_dense(ca.sites) + 1j * _dense(cb.sites)) / np.sqrt(2), atol=1e-12
    )
    states = [model.condition(s) for s in (words[0], words[-1])]
    reduced = [s.reduced_density(s.output_wires) for s in states]
    np.testing.assert_allclose(
        pure.reduced_density(pure.output_wires), sum(reduced) / 2, atol=1e-12
    )
    unknown = [np.array([0, 1], complex).reshape(1, 2, 1)] * 2
    with pytest.raises(ValidationError, match="alphabet"):
        model.condition_state(unknown)


def test_memory_channel_retains_success_on_long_unseen_strings(tmp_path):
    train = sum((_binary(n) for n in range(1, 4)), [])
    model = QuantumStateTransducer(QuantumTransducerConfig(2, seed=42, trace_preserving=True))
    report = model.fit(train, list(map(_prefix, train)), iterations=100, tolerance=1e-12)
    assert report.loss_history[-1] < 1e-7
    path = model.save_quantum_weights(tmp_path / "memory")
    loaded = model.load_quantum_weights(path, max_memory_mb=16)
    assert loaded.config.trace_preserving
    np.testing.assert_allclose(loaded.amplitudes, model.amplitudes)
    for query in [*_binary(6), "10" * 600]:
        assert loaded.fidelity(query, _prefix(query)) > 0.99999
    output = loaded.condition(query)
    assert output.log_success_probability == 0
    assert mps_inner_product(output.sites, output.sites) == pytest.approx(1.0, abs=1e-9)
    assert loaded.generate(query, seed=10) == _prefix(query)
    with np.load(path, allow_pickle=False) as data:
        state, metadata = data["amplitudes"], data["metadata"]
    state[0] = 0
    state /= np.linalg.norm(state)
    np.savez(path, amplitudes=state, metadata=metadata)
    with pytest.raises(ValidationError, match="trace-preserving"):
        model.load_quantum_weights(path)


def test_channel_memory_admission_and_exchangeable_inputs(tmp_path):
    cfg = QuantumTransducerConfig(
        1, exchangeable_symbols="ab", seed=11, trace_preserving=True, max_memory_mb=1
    )
    model = QuantumStateTransducer(cfg)
    model.fit(["ab"], ["ba"], iterations=3)
    restored = model.load_quantum_weights(model.save_quantum_weights(tmp_path / "state"))
    assert restored.fidelity("ab", "ba") == pytest.approx(restored.fidelity("ba", "ab"))
    with pytest.raises(ResourceError, match="Channel output"):
        restored.condition("a" * 3000)
    with pytest.raises(ValidationError, match="boolean"):
        QuantumTransducerConfig(1, trace_preserving=1)
