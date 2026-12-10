"""Self-tests for v0.58.0 differentiable QNAS and structured circuit pruning."""

from __future__ import annotations

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir import Circuit, Parameter, PauliString
from openqml.qml.qnas import (
    DifferentiableQuantumNAS,
    PruningReport,
    QNASConfig,
    QNASReport,
    QuantumCircuitPruner,
)
from openqml.sim import expectation, statevector


def test_qnas_config_and_input_validation() -> None:
    with pytest.raises(ValidationError):
        QNASConfig(n_qubits=0)
    with pytest.raises(ValidationError):
        QNASConfig(n_layers=0)
    with pytest.raises(ValidationError):
        QNASConfig(single_qubit_ops=("invalid_gate",))
    with pytest.raises(ValidationError):
        QNASConfig(entangler_ops=("invalid_ent",))
    with pytest.raises(ValidationError):
        QNASConfig(tau_schedule="unknown")
    with pytest.raises(ValidationError):
        QNASConfig(lr_theta=-0.1)

    nas = DifferentiableQuantumNAS(QNASConfig(n_qubits=2, n_layers=1, steps=2))
    with pytest.raises(ValidationError):
        nas.search(X_train=np.ones((4, 2)), y_train=None)
    with pytest.raises(ValidationError):
        nas.search(X_train=np.ones((4, 2)), y_train=np.ones(3))

    with pytest.raises(ValidationError):
        QuantumCircuitPruner(strategy="bad_strategy")
    with pytest.raises(ValidationError):
        QuantumCircuitPruner(angle_threshold=-1.0)


def test_qnas_vqe_convergence_and_export() -> None:
    # Target observable: Z0 Z1 -> minimum expectation is -1.0
    obs = PauliString("ZZ")
    cfg = QNASConfig(
        n_qubits=2,
        n_layers=2,
        steps=25,
        inner_steps=2,
        lr_theta=0.15,
        lr_alpha=0.2,
        tau_start=1.0,
        tau_end=0.2,
        tau_schedule="exponential",
        seed=7,
    )
    nas = DifferentiableQuantumNAS(cfg, observable=obs)
    report = nas.search()

    assert isinstance(report, QNASReport)
    assert len(report.train_losses) == cfg.steps
    assert len(report.val_losses) == cfg.steps
    assert report.val_losses[-1] < report.val_losses[0]
    assert np.isclose(report.final_tau, cfg.tau_end, atol=1e-6)

    p1q = report.arch_probs["single_qubit"]
    pent = report.arch_probs["entangler"]
    assert p1q.shape == (cfg.n_layers, cfg.n_qubits, len(cfg.single_qubit_ops))
    assert pent.shape == (cfg.n_layers, len(cfg.entangler_ops))
    assert np.allclose(p1q.sum(axis=-1), 1.0)
    assert np.allclose(pent.sum(axis=-1), 1.0)

    circ = report.exported_circuit
    assert isinstance(circ, Circuit)
    assert report.gate_count == len(circ.operations)
    assert report.two_qubit_count == sum(1 for op in circ.operations if len(op.qubits) == 2)

    # Exported circuit must be executable with learned theta
    bound_params = {k: report.theta[k] for k in circ.parameters}
    sv = statevector(circ, bound_params)
    exp_val = float(expectation(circ, obs, bound_params))
    assert sv.shape == (4,)
    assert np.isclose(np.linalg.norm(sv), 1.0, atol=1e-6)
    assert np.isfinite(exp_val)


def test_qnas_supervised_convergence() -> None:
    rng = np.random.default_rng(123)
    X_tr = rng.uniform(-np.pi, np.pi, size=(8, 2))
    y_tr = np.cos(X_tr[:, 0]) * np.cos(X_tr[:, 1])
    X_va = rng.uniform(-np.pi, np.pi, size=(6, 2))
    y_va = np.cos(X_va[:, 0]) * np.cos(X_va[:, 1])

    cfg = QNASConfig(
        n_qubits=2,
        n_layers=1,
        steps=18,
        inner_steps=2,
        lr_theta=0.15,
        lr_alpha=0.15,
        tau_start=1.0,
        tau_end=0.25,
        tau_schedule="cosine",
        seed=11,
    )
    nas = DifferentiableQuantumNAS(cfg, observable=PauliString("ZZ"))
    report = nas.search(X_tr, y_tr, X_va, y_va)

    assert report.train_losses[-1] < report.train_losses[0]
    assert report.val_losses[-1] < report.val_losses[0]

    circ = report.exported_circuit
    sample_bindings = {k: report.theta[k] for k in circ.parameters if k in report.theta}
    sample_bindings["__x_0"] = float(X_va[0, 0])
    sample_bindings["__x_1"] = float(X_va[0, 1])
    pred = float(expectation(circ, PauliString("ZZ"), sample_bindings))
    assert np.isfinite(pred)


def test_pruner_preserves_fidelity_and_compresses() -> None:
    t0, t1, t2, t3 = Parameter("t0"), Parameter("t1"), Parameter("t2"), Parameter("t3")
    circ = (
        Circuit(2)
        .ry(t0, 0)
        .rx(t1, 1)
        .cx(0, 1)
        .rz(t2, 0)
        .id(1)
        .ry(t3, 1)
    )
    params = {
        "t0": 1.15,          # significant rotation -> keep
        "t1": 0.002,         # tiny angle -> prune
        "t2": 2 * np.pi + 0.001,  # near 2*pi (identity) -> prune
        "t3": 0.85,          # significant rotation -> keep
    }
    obs = PauliString("ZZ")

    for strategy in ("hybrid", "magnitude", "gradient", "fisher"):
        pruner = QuantumCircuitPruner(angle_threshold=1e-2, sensitivity_threshold=1e-2, strategy=strategy)
        report = pruner.prune(circ, params, obs)
        assert isinstance(report, PruningReport)
        assert report.pruned_indices == (1, 3, 4)
        assert report.kept_indices == (0, 2, 5)
        assert np.isclose(report.compression_ratio, 3.0 / 6.0)
        assert report.state_fidelity > 0.999
        assert report.expectation_drift < 1e-2
        assert set(report.pruned_circuit.parameters) == {"t0", "t3"}
        assert set(report.rebound_params.keys()) == {"t0", "t3"}

        # Verify pruned circuit executes cleanly
        sv = statevector(report.pruned_circuit, report.rebound_params)
        assert np.isclose(np.linalg.norm(sv), 1.0, atol=1e-6)


def test_qnas_to_pruner_pipeline() -> None:
    obs = PauliString("ZZ")
    cfg = QNASConfig(n_qubits=2, n_layers=2, steps=12, inner_steps=2, seed=21)
    nas = DifferentiableQuantumNAS(cfg, observable=obs)
    qnas_report = nas.search()

    pruner = QuantumCircuitPruner(angle_threshold=0.05, sensitivity_threshold=0.05, strategy="hybrid")
    theta_sub = {k: qnas_report.theta[k] for k in qnas_report.exported_circuit.parameters}
    prune_report = pruner.prune(qnas_report.exported_circuit, theta_sub, obs)

    assert prune_report.state_fidelity > 0.98
    assert prune_report.expectation_drift < 0.05
