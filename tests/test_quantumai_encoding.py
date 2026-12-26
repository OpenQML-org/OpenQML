"""Character states and exported circuits use the same wire and phase conventions."""

import numpy as np
import pytest

import openqml as oq
from openqml import quantumai as qai


@pytest.mark.parametrize("mode", ["unitary", "qrac", "amplitude", "reuploading"])
@pytest.mark.parametrize("positional", ["none", "qrope", "qft_shift"])
def test_character_circuit_matches_encoded_token(mode, positional):
    vocab = qai.CharacterQuantumVocabulary(["量"])
    for width, position in ((1, -1), (3, 2), (5, -3)):
        cfg = qai.QuantumEncodingConfig(width, mode, positional, encoding_layers=2)
        encoder = qai.CharacterQuantumEncoder(vocab, cfg)
        token = vocab.add_char("子")
        circuit = encoder.to_circuit(token, position)
        state = encoder.encode_token(token, position)
        psi = oq.statevector(circuit)
        if state.statevector is not None:
            np.testing.assert_allclose(psi, state.statevector, atol=1e-12)
        np.testing.assert_allclose(np.outer(psi, psi.conj()), state.density_matrix, atol=1e-12)
        assert all(len(op.qubits) <= 2 for op in circuit.operations)


def test_shift_permutes_both_density_axes_of_qrac_state():
    vocab = qai.CharacterQuantumVocabulary()
    cfg = qai.QuantumEncodingConfig(2, "qrac", "qft_shift", encoding_layers=0)
    encoder = qai.CharacterQuantumEncoder(vocab, cfg)
    state = encoder.encode_token(2, 0, include_bloch=True)
    np.testing.assert_allclose(
        state.bloch_vectors, np.array([[1, -1, 1], [1, 1, 1]]) / np.sqrt(3), atol=1e-12
    )
    shifted = encoder.positional.apply_to_density(state.density_matrix, 1)
    np.testing.assert_allclose(shifted, np.roll(state.density_matrix, -1, axis=(0, 1)))
    np.testing.assert_allclose(shifted, encoder.encode_token(2, 1).density_matrix, atol=1e-12)


def test_wide_amplitude_export_only_prepares_the_occupied_suffix():
    cfg = qai.QuantumEncodingConfig(128, "amplitude", "none", encoding_layers=2)
    encoder = qai.CharacterQuantumEncoder(qai.CharacterQuantumVocabulary(), cfg)
    circuit = encoder.to_circuit(-1)
    assert circuit == encoder.to_circuit(encoder.vocab.unk_id)
    width = encoder.params[0].size.bit_length()
    assert min(q for op in circuit.operations for q in op.qubits) == 128 - width
    assert len(circuit.operations) < 2 ** (width + 1)
    assert "qubit[128]" in oq.convert(circuit, target="openqasm3").value


def test_export_rejects_mismatched_wires_and_lossy_angle_coercion():
    angles = np.ones((1, 2, 3))
    for invalid in (angles[:, :1], angles + 1j, angles * np.nan, angles.astype(str)):
        with pytest.raises(oq.ValidationError):
            qai.export_to_openqml_circuit(invalid, 2)


def test_character_snapshot_can_read_wide_qrac_without_materializing_a_state():
    width = 80
    cfg = qai.QuantumEncodingConfig(width, "qrac", "none", encoding_layers=0, max_memory_mb=16)
    encoder = qai.CharacterQuantumEncoder(qai.CharacterQuantumVocabulary(), cfg)
    state = encoder.encode_token(2, 0)
    np.testing.assert_allclose(
        state.expectations([oq.SparsePauliString(width, {79: "X"})]), [1 / np.sqrt(3)]
    )
    with pytest.raises(oq.ResourceError):
        _ = state.density_matrix
    with pytest.raises(oq.ResourceError):
        _ = state.statevector


def test_complex_amplitude_circuit_preserves_phases_and_global_phase():
    cfg = qai.QuantumEncodingConfig(3, "amplitude", "none", encoding_layers=1)
    encoder = qai.CharacterQuantumEncoder(qai.CharacterQuantumVocabulary(), cfg, seed=9)
    encoder.params = encoder.params.astype(complex)
    encoder.params[1].imag = np.arange(9).reshape(1, 3, 3) / 9
    state = encoder.encode_token(1, 0)
    np.testing.assert_allclose(state.statevector, encoder._amplitude_prefix(1), atol=1e-14)
    np.testing.assert_allclose(
        state.density_matrix, np.outer(state.statevector, state.statevector.conj())
    )


def test_reuploading_uses_token_bits_beyond_the_first_byte():
    vocab = qai.CharacterQuantumVocabulary([chr(0x4E00 + i) for i in range(257)])
    encoder = qai.CharacterQuantumEncoder(
        vocab, qai.QuantumEncodingConfig(2, "reuploading", "none", encoding_layers=1)
    )
    encoder.params.fill(0)
    first = encoder.encode_token(4, 0).statevector
    later = encoder.encode_token(260, 0).statevector
    if abs(np.vdot(first, later)) >= 1 - 1e-6:
        pytest.fail("Characters 256 IDs apart should have distinguishable quantum states.")
