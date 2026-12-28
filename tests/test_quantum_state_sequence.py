"""Check the conditional quantum-state model, resource policy, and shared kernels."""

import math

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ResourceError, ValidationError
from openqml.quantumai.primitives import (
    apply_cnot_to_state,
    apply_rzz_to_state,
    apply_single_qubit_gate_to_state,
    build_ring_cnot_unitary,
    normalize_state,
    partial_trace,
    state_to_density,
    zero_state,
)
from openqml.sim._mps import mps_log_inner_product


def test_normalization_of_large_finite_amplitudes():
    values = np.array([0, 1e308, 1e308j, 0])
    expected = np.array([0, 1, 1j, 0]) / np.sqrt(2)
    np.testing.assert_allclose(normalize_state(values), expected, atol=1e-15)


def test_positional_encoding_accepts_batch_axes_and_checks_budget():
    from openqml.quantumai.encoding import QuantumPositionalEncoder

    rng = np.random.default_rng(7)
    psi = rng.normal(size=(2, 3, 8)) + 1j * rng.normal(size=(2, 3, 8))
    rho = psi[..., :, None] * psi[..., None, :].conj()
    encoder = QuantumPositionalEncoder(3)
    u = encoder.rope_unitary(5)
    np.testing.assert_allclose(encoder.apply_to_state(psi, 5), psi @ u.T, atol=1e-12)
    np.testing.assert_allclose(encoder.apply_to_density(rho, 5), u @ rho @ u.conj().T, atol=1e-12)
    shift = QuantumPositionalEncoder(3, mode="qft_shift")
    np.testing.assert_allclose(shift.apply_to_state(psi, 10**100 + 3), np.roll(psi, -3, axis=-1))
    with pytest.raises(ValidationError):
        encoder.apply_to_state(psi[..., :7], 0)
    with pytest.raises(ResourceError):
        QuantumPositionalEncoder(100, max_memory_mb=1).rope_unitary(0)


def test_character_vocabulary_growth_accounts_for_existing_parameters():
    from openqml.quantumai.config import QuantumEncodingConfig
    from openqml.quantumai.encoding import CharacterQuantumEncoder, CharacterQuantumVocabulary

    vocab = CharacterQuantumVocabulary()
    encoder = CharacterQuantumEncoder(
        vocab, QuantumEncodingConfig(3, encoding_layers=2, max_memory_mb=0.001), seed=1
    )
    previous = encoder.params.copy()
    vocab.add_char("字")
    with pytest.raises(ResourceError):
        encoder.ensure_vocab_capacity()
    np.testing.assert_array_equal(encoder.params, previous)


def test_full_sequence_training_and_pickle_free_checkpoint(tmp_path):
    model = oq.QuantumStateSequenceAI(
        oq.QuantumSequenceConfig(
            oq.NativeQuantumAIConfig(
                num_qubits=8, max_memory_mb=32, born_order=2, encoding_layers=2
            ),
            output_qubits=65,
        )
    )
    inputs = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
    targets = [chr(base) * k for base, k in ((0x4E00, 2), (65, 7))]
    report = model.fit(inputs, targets, epochs=12, learning_rate=0.5)
    assert report.loss_history[-1] < 1e-5
    assert report.weight_norm_error < 1e-9
    assert report.max_bond_dim > 1
    assert model.weight_state.num_qubits == 73
    for x, y in zip(inputs, targets, strict=True):
        assert model.fidelity(x, y) > 0.999
        assert model.generate(x, seed=3) == y
    path = model.save_quantum_weights(tmp_path / "model")
    with np.load(path, allow_pickle=False) as checkpoint:
        metadata = str(checkpoint["__meta__"])
        assert all(target not in metadata for target in targets)
        assert checkpoint["s0"].dtype == np.complex128
    loaded = oq.QuantumStateSequenceAI.load_quantum_weights(path, max_memory_mb=32)
    for x, y in zip(inputs, targets, strict=True):
        assert loaded.generate(x, seed=3) == y
        assert loaded.fidelity(x, y) == pytest.approx(model.fidelity(x, y), abs=1e-12)


@pytest.mark.parametrize("width", [1, 65, 257, 1025])
def test_quantum_state_registers_no_fixed_width_limit(width):
    cfg = oq.NativeQuantumAIConfig(
        num_qubits=width, max_memory_mb=32, born_order=2, encoding_layers=2
    )
    model = oq.QuantumStateSequenceAI(oq.QuantumSequenceConfig(cfg, 37))
    # A single qubit can represent a valid state but not arbitrarily many
    # distinguishable text encodings. Test width and training independently.
    x = [chr(65 + i) * (i + 4) for i in range(min(width, 2))]
    y = [str(sum(map(ord, text))) for text in x]
    report = model.fit(x, y, epochs=12, learning_rate=0.5, seed=25)
    assert report.num_qubits == width + 37
    assert report.weight_norm_error < 1e-8
    assert len(model.output_state(x[0])) == 37
    for query, target in zip(x, y, strict=True):
        assert model.fidelity(query, target) > 0.8
    conditional = model.condition(x[0])
    assert 0 < conditional.success_probability <= 1.0


def test_width_and_memory_admission_and_explicit_bond_cap():
    with pytest.raises(ResourceError, match="memory budget"):
        oq.NativeQuantumStateAI(
            oq.NativeQuantumAIConfig(
                num_qubits=10**12, max_memory_mb=1, born_order=2, encoding_layers=2
            )
        ).encode_input("input")
    with pytest.raises(ResourceError):
        zero_state(10**8, max_memory_mb=1)
    with pytest.raises(ResourceError):
        build_ring_cnot_unitary(25, max_memory_mb=1)
    with pytest.raises(ResourceError):
        state_to_density(np.ones(1024), max_memory_mb=1)
    model = oq.NativeQuantumStateAI(
        oq.NativeQuantumAIConfig(
            num_qubits=12, max_bond_dim=2, max_memory_mb=8, born_order=2, encoding_layers=2
        )
    )
    psi = model.encode_input(np.arange(12.0))
    assert max(max(s.shape[0], s.shape[2]) for s in psi) <= 2


def test_input_not_silently_truncated_and_one_qubit():
    model = oq.NativeQuantumStateAI(
        oq.NativeQuantumAIConfig(num_qubits=1, born_order=2, encoding_layers=2)
    )
    prefix = " ".join(["word"] * 80)
    assert len(model.to_circuit(prefix + " more").operations) > len(
        model.to_circuit(prefix).operations
    )
    assert len(model.to_circuit(np.arange(40)).operations) >= 80
    model = oq.NativeQuantumStateAI(
        oq.NativeQuantumAIConfig(
            num_qubits=1, max_encoded_tokens=2, born_order=2, encoding_layers=2
        )
    )
    with pytest.raises(ValidationError, match="token budget"):
        model.encode_input("too many words")


def test_log_overlap_survives_beyond_float_range(monkeypatch):
    import openqml.sim._mps as mps

    ket0 = np.array([1.0, 0.0], dtype=complex).reshape(1, 2, 1)
    plus = np.array([1.0, 1.0], dtype=complex).reshape(1, 2, 1) / math.sqrt(2)
    n = 3000
    for native in [mps._MPS_OVERLAP_C, None]:
        monkeypatch.setattr(mps, "_MPS_OVERLAP_C", native)
        phase, log_mag = mps_log_inner_product([ket0] * n, [plus] * n)
        assert phase == pytest.approx(1 + 0j)
        assert log_mag == pytest.approx(-n * math.log(2) / 2, abs=1e-9)


def test_dense_primitives_match_reference_without_rank_dependent_axes(monkeypatch):
    import openqml.quantumai.primitives as primitives

    monkeypatch.setattr(primitives, "_ck", None)
    rng = np.random.default_rng(330)
    n = 5
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    gate = np.array([[0, 1], [1, 0]], dtype=complex)
    for a in range(n):
        indices = np.arange(2**n)
        mask_a = 1 << (n - a - 1)
        assert np.allclose(apply_single_qubit_gate_to_state(psi, gate, a, n), psi[indices ^ mask_a])
        for b in range(n):
            if a == b:
                continue
            mask_b = 1 << (n - b - 1)
            target = indices ^ (mask_b * ((indices & mask_a) != 0))
            assert np.allclose(apply_cnot_to_state(psi, a, b, n), psi[target])
            phases = np.exp(
                -0.4j
                * (1 - 2 * (((indices & mask_a) != 0) ^ ((indices & mask_b) != 0)).astype(int))
            )
            assert np.allclose(apply_rzz_to_state(psi, a, b, 0.8, n), psi * phases)
    psi /= np.linalg.norm(psi)
    rho = state_to_density(psi)
    tensor = psi.reshape(2, 2, 2, 2, 2).transpose(1, 3, 0, 2, 4).reshape(4, 8)
    assert np.allclose(partial_trace(rho, [1, 3], n), tensor @ tensor.conj().T)


def test_encoder_matches_exported_unitary_small_width():
    from openqml.quantumai.native_quantumai import _ry_mat, _rz_mat
    from openqml.quantumai.primitives import apply_rzz_to_state, apply_single_qubit_gate_to_state

    model = oq.NativeQuantumStateAI(
        oq.NativeQuantumAIConfig(
            num_qubits=7, svd_tolerance=0, max_memory_mb=32, born_order=2, encoding_layers=2
        )
    )
    for x in ["one two three four five six seven", np.arange(15.0)]:
        sites = model.encode_input(x)
        reconstructed = sites[0].reshape(2, -1)
        for site in sites[1:]:
            reconstructed = (reconstructed @ site.reshape(site.shape[0], -1)).reshape(
                -1, site.shape[2]
            )
        dense = np.zeros(2**7, dtype=complex)
        dense[0] = 1
        for op in model.to_circuit(x).operations:
            a = float(op.params[0].evaluate({}))
            if op.name == "rzz":
                dense = apply_rzz_to_state(dense, *op.qubits, a, 7)
            else:
                matrix = _ry_mat(a) if op.name == "ry" else _rz_mat(a)
                dense = apply_single_qubit_gate_to_state(dense, matrix, op.qubits[0], 7)
        assert np.allclose(reconstructed.ravel(), dense, atol=1e-9)


def test_general_mps_backend_memory_derived_bond_limit():
    from openqml import CircuitBuilder, ExecutionOptions, PauliString
    from openqml.sim import MPSBackend

    width = 129
    builder = CircuitBuilder(width)
    builder.h(0)
    builder.cx(0, 1)
    circuit = builder.build()
    backend = MPSBackend(max_bond_dimension=None, max_operations=None, max_work=None)
    result = backend.readout(
        circuit,
        [PauliString("ZZ" + "I" * (width - 2))],
        options=ExecutionOptions(max_memory_mb=8),
    )
    assert result.values[0] == pytest.approx(1.0)
    assert result.max_bond_dimension >= 2


def test_large_input_and_output_registers():
    model = oq.QuantumStateSequenceAI(
        oq.QuantumSequenceConfig(
            oq.NativeQuantumAIConfig(
                num_qubits=8193, max_memory_mb=32, born_order=2, encoding_layers=2
            ),
            output_qubits=4097,
        )
    )
    report = model.fit(["entanglement"], ["量子"], epochs=1, learning_rate=0.3)
    assert report.num_qubits == 12290
    assert report.weight_norm_error < 1e-8
    assert model.generate("entanglement", seed=1) == "量子"


def test_cuda_factorization_when_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA accelerator is unavailable")
    from openqml.sim._mps import _mps_qr, _svd_gesdd, mps_factorization_device

    rng = np.random.default_rng(30)
    a = rng.normal(size=(256, 192)) + 1j * rng.normal(size=(256, 192))
    with mps_factorization_device("cuda"):
        u, s, vh = _svd_gesdd(a)
        q, r = _mps_qr(a)
    assert np.allclose((u * s) @ vh, a, atol=1e-9)
    assert np.allclose(q @ r, a, atol=1e-9)
