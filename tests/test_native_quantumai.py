"""Tests for NativeQuantumStateAI (trainable MPS quantum-state weights, zero Transformer)."""

from __future__ import annotations

import numpy as np

from openqml.quantumai import (
    NativeQuantumAIConfig,
    NativeQuantumStateAI,
)


def test_native_quantumai_text_training_and_quantum_weight_norms(tmp_path):
    """Train on multilingual text, verify loss drops, 100% accuracy, and unit-norm MPS weights."""
    cfg = NativeQuantumAIConfig(num_qubits=12, max_bond_dim=12, born_order=2, encoding_layers=2)
    model = NativeQuantumStateAI(cfg)

    chars = [chr(0x4E00 + i) for i in range(3)]

    def phrase(c, suffix):
        return " ".join((c, format(ord(c), "x"), c, c, suffix))

    train_texts = [phrase(c, str(i)) for c in chars for i in range(3)]
    train_labels = [x[0] for x in train_texts]
    query = phrase(chars[0], str(len(train_texts)))
    report = model.fit(
        train_texts,
        train_labels,
        epochs=6,
        learning_rate=0.35,
        repulsion_scale=0.65,
        seed=100,
        lr_decay=0.9,
    )
    assert report.num_weight_states == 3
    assert report.max_weight_norm_error < 1e-8
    assert report.loss_history[-1] <= report.loss_history[0]
    assert report.accuracy_history[-1] == 1.0

    # Verify every weight is a normalized quantum state
    check = model.verify_quantum_weights()
    assert check["valid"] is True
    assert check["max_norm_error"] < 1e-8

    # Verify one-shot non-autoregressive inference & circuit export
    pred = model.ask(query)
    assert pred.predicted_label == chars[0]
    assert not hasattr(pred, "response")
    assert pred.probabilities[chars[0]] > 0.5
    assert pred.input_entanglement_bits >= 0.0

    circ = model.to_circuit(query)
    assert circ.num_qubits == 12
    assert len(circ.operations) > 0

    # Verify quantum fidelity matrix & entanglement diagnostics
    fmat = model.weight_fidelity_matrix()
    assert fmat.shape == (3, 3)
    assert np.allclose(np.diag(fmat), 1.0)
    entropies = model.weight_entanglement_entropies()
    assert set(entropies.keys()) == set(chars)

    # Verify save/load of exact MPS quantum weights
    ckpt = model.save_quantum_weights(tmp_path / "native_qai_weights.npz")
    loaded = NativeQuantumStateAI.load_quantum_weights(ckpt)
    pred_loaded = loaded.ask(query)
    assert pred_loaded.predicted_label == pred.predicted_label
    f_new = pred_loaded.fidelities[chars[0]]
    f_old = pred.fidelities[chars[0]]
    assert abs(f_new - f_old) < 1e-12


def test_native_quantumai_vector_training_and_online_step():
    """Train directly on continuous vectors with Riemannian MPS weight updates."""
    rng = np.random.default_rng(7)
    x_a = rng.normal(loc=1.5, scale=0.25, size=(6, 8))
    x_b = rng.normal(loc=-1.5, scale=0.25, size=(6, 8))
    X = np.vstack([x_a, x_b])
    y = ["cluster_pos"] * 6 + ["cluster_neg"] * 6

    model = NativeQuantumStateAI(
        NativeQuantumAIConfig(num_qubits=10, max_bond_dim=10, born_order=2, encoding_layers=2)
    )
    report = model.fit(
        X, y, epochs=5, learning_rate=0.35, seed=7, repulsion_scale=0.6, lr_decay=0.9
    )
    assert report.accuracy_history[-1] >= 0.9
    metrics = model.evaluate(X, y)
    assert metrics["accuracy"] >= 0.9
    assert model.verify_quantum_weights()["max_norm_error"] < 1e-8

    # Online continual learning step
    loss, _, fid = model.train_step(
        np.zeros(8), "cluster_zero", learning_rate=0.25, repulsion_scale=0.5
    )
    assert np.isfinite(loss)
    assert 0.0 <= fid <= 1.0
    assert "cluster_zero" in model.labels


def test_native_quantumai_high_qubit_100q_end_to_end():
    """Verify end-to-end training & inference at n=100 qubits (no hardcoded qubit cap)."""
    model = NativeQuantumStateAI(
        NativeQuantumAIConfig(num_qubits=100, max_bond_dim=8, born_order=2, encoding_layers=2)
    )
    texts = [" ".join([chr(65 + i)] * 4 + [str(k)]) for i in range(2) for k in range(2)]
    labels = [x[0] for x in texts]
    report = model.fit(
        texts, labels, epochs=3, learning_rate=0.35, seed=10, repulsion_scale=0.6, lr_decay=0.9
    )
    assert report.num_qubits == 100
    assert report.max_weight_norm_error < 1e-8
    assert report.accuracy_history[-1] == 1.0
    pred = model.predict(texts[0].rsplit(" ", 1)[0])
    assert pred.predicted_label == labels[0]
    assert pred.num_qubits == 100
