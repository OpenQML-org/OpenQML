"""Tests for NativeQuantumStateAI (trainable MPS quantum-state weights, zero Transformer)."""

from __future__ import annotations

import numpy as np

from openqml.quantum_ai import (
    NativeQuantumAIConfig,
    NativeQuantumStateAI,
)


def test_native_quantum_ai_text_training_and_quantum_weight_norms(tmp_path):
    """Train on multilingual text, verify loss drops, 100% accuracy, and unit-norm MPS weights."""
    cfg = NativeQuantumAIConfig(num_qubits=12, max_bond_dim=12, born_order=2)
    model = NativeQuantumStateAI(cfg)

    train_texts = [
        "量子纠缠与贝尔态非局域干涉",
        "量子门线路与希尔伯特空间演化",
        "matrix product state quantum entanglement circuit",
        "期权定价蒙特卡洛风险价值与波动率曲面",
        "投资组合风险预算与夏普比率优化",
        "black scholes option delta gamma hedging portfolio",
        "神经形态脉冲网络与生物突触可塑性",
        "膜电位动力学与脑启发认知推理",
        "spiking neural plasticity cognitive architecture",
    ]
    train_labels = [
        "quantum_physics",
        "quantum_physics",
        "quantum_physics",
        "quant_finance",
        "quant_finance",
        "quant_finance",
        "neuro_ai",
        "neuro_ai",
        "neuro_ai",
    ]
    responses = {
        "quantum_physics": "量子物理与量子线路演化域",
        "quant_finance": "量化金融定价与风控域",
        "neuro_ai": "类脑与神经动力学域",
    }

    report = model.fit(
        train_texts,
        train_labels,
        responses=responses,
        epochs=6,
        learning_rate=0.35,
        repulsion_scale=0.65,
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
    pred = model.ask("量子纠缠与量子线路干涉")
    assert pred.predicted_label == "quantum_physics"
    assert pred.response == "量子物理与量子线路演化域"
    assert pred.probabilities["quantum_physics"] > 0.5
    assert pred.input_entanglement_bits >= 0.0

    circ = model.to_circuit("量子纠缠")
    assert circ.num_qubits == 12
    assert len(circ.operations) > 0

    # Verify quantum fidelity matrix & entanglement diagnostics
    fmat = model.weight_fidelity_matrix()
    assert fmat.shape == (3, 3)
    assert np.allclose(np.diag(fmat), 1.0)
    entropies = model.weight_entanglement_entropies()
    assert set(entropies.keys()) == {"quantum_physics", "quant_finance", "neuro_ai"}

    # Verify save/load of exact MPS quantum weights
    ckpt = model.save_quantum_weights(tmp_path / "native_qai_weights.npz")
    loaded = NativeQuantumStateAI.load_quantum_weights(ckpt)
    pred_loaded = loaded.ask("量子纠缠与量子线路干涉")
    assert pred_loaded.predicted_label == pred.predicted_label
    f_new = pred_loaded.fidelities["quantum_physics"]
    f_old = pred.fidelities["quantum_physics"]
    assert abs(f_new - f_old) < 1e-12


def test_native_quantum_ai_vector_training_and_online_step():
    """Train directly on continuous vectors with Riemannian MPS weight updates."""
    rng = np.random.default_rng(7)
    x_a = rng.normal(loc=1.5, scale=0.25, size=(6, 8))
    x_b = rng.normal(loc=-1.5, scale=0.25, size=(6, 8))
    X = np.vstack([x_a, x_b])
    y = ["cluster_pos"] * 6 + ["cluster_neg"] * 6

    model = NativeQuantumStateAI(
        NativeQuantumAIConfig(num_qubits=10, max_bond_dim=10, born_order=2)
    )
    report = model.fit(X, y, epochs=5, learning_rate=0.35)
    assert report.accuracy_history[-1] >= 0.9
    metrics = model.evaluate(X, y)
    assert metrics["accuracy"] >= 0.9
    assert model.verify_quantum_weights()["max_norm_error"] < 1e-8

    # Online continual learning step
    loss, _, fid = model.train_step(np.zeros(8), "cluster_zero", response="origin")
    assert np.isfinite(loss)
    assert 0.0 <= fid <= 1.0
    assert "cluster_zero" in model.labels


def test_native_quantum_ai_high_qubit_100q_end_to_end():
    """Verify end-to-end training & inference at n=100 qubits (no hardcoded qubit cap)."""
    model = NativeQuantumStateAI(
        NativeQuantumAIConfig(num_qubits=100, max_bond_dim=8, born_order=2)
    )
    texts = [
        "quantum entanglement bell state interference",
        "quantum circuit hilbert space unitary",
        "portfolio volatility option hedging risk",
        "financial derivative pricing variance swap",
    ]
    labels = ["quantum", "quantum", "finance", "finance"]
    report = model.fit(texts, labels, epochs=3, learning_rate=0.35)
    assert report.num_qubits == 100
    assert report.max_weight_norm_error < 1e-8
    assert report.accuracy_history[-1] == 1.0
    pred = model.predict("quantum entanglement interference")
    assert pred.predicted_label == "quantum"
    assert pred.num_qubits == 100
