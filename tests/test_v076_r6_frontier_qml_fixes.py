"""Regression tests for Round-6 Frontier QML fixes in OpenQML v0.76.2."""

from __future__ import annotations

import numpy as np
import pytest

from openqml import Circuit, Parameter, PauliString, expectation, statevector
from openqml.errors import ValidationError
from openqml.qml.adapt import AdaptQNNBuilder, AdaptQNNConfig, OperatorPool, PoolOperator
from openqml.qml.ebm import QuantumBoltzmannMachine
from openqml.qml.qnas import (
    DifferentiableQuantumNAS,
    QNASConfig,
    QuantumCircuitPruner,
)
from openqml.qml.qtda_topology import QuantumTopologicalFeatureExtractor

# ---------------------------------------------------------------------------
# Defect 1: Large-N QBM fit() must branch before 2^n_visible allocation
# ---------------------------------------------------------------------------


def test_qbm_fit_large_n_64_visible_no_overflow_or_oom() -> None:
    qbm = QuantumBoltzmannMachine(
        n_visible=64,
        n_hidden=0,
        beta=1.0,
        seed=7,
        qite_steps=6,
        qite_samples=16,
        transverse_field=0.5,
    )
    data = np.zeros((4, 64), dtype=np.int64)
    res = qbm.fit(data, epochs=1, lr=0.05, l2_reg=1e-4)

    assert len(res.loss_history) == 1
    assert np.isfinite(res.loss_history[0])
    assert res.exact_gibbs_probs is None
    assert res.generated_samples.shape == (16, 64)
    assert res.final_params["b"].shape == (64,)
    assert res.final_params["J"].shape == (64, 64)


def test_qbm_fit_large_n_64_visible_with_hidden_units() -> None:
    rng = np.random.default_rng(11)
    qbm = QuantumBoltzmannMachine(
        n_visible=64,
        n_hidden=4,
        beta=1.0,
        seed=11,
        qite_steps=4,
        qite_samples=12,
        transverse_field=0.5,
    )
    data = rng.integers(0, 2, size=(6, 64), dtype=np.int64)
    res = qbm.fit(data, epochs=2, lr=0.05, l2_reg=1e-4)

    assert len(res.loss_history) == 2
    assert all(np.isfinite(x) for x in res.loss_history)
    assert res.generated_samples.shape == (16, 64)
    assert res.final_params["b"].shape == (68,)
    assert res.final_params["J"].shape == (68, 68)


# ---------------------------------------------------------------------------
# Defect 2: Negative PauliString sign in AdaptQNNBuilder fast paths & export
# ---------------------------------------------------------------------------


def test_adapt_negative_pauli_string_matches_matrix_only_everywhere() -> None:
    identity = np.eye(2, dtype=np.complex128)
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    ops_pauli = [
        PoolOperator("-YX", -np.kron(Y, X), weight=2, pauli_string=PauliString("YX", -1.0)),
        PoolOperator("-YI", -np.kron(Y, identity), weight=1, pauli_string=PauliString("YI", -2.5)),
        PoolOperator("XY", np.kron(X, Y), weight=2, pauli_string=PauliString("XY", 1.0)),
    ]
    ops_matrix = [
        PoolOperator("-YX", -np.kron(Y, X), weight=2, pauli_string=None),
        PoolOperator("-YI", -np.kron(Y, identity), weight=1, pauli_string=None),
        PoolOperator("XY", np.kron(X, Y), weight=2, pauli_string=None),
    ]

    pool_pauli = OperatorPool(ops_pauli)
    pool_matrix = OperatorPool(ops_matrix)

    H = (
        0.7 * np.kron(Z, Z)
        - 0.9 * np.kron(X, X)
        + 0.4 * np.kron(Z, identity)
        - 0.3 * np.kron(identity, Z)
    )
    psi_0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)

    def loss_and_h(psi: np.ndarray) -> tuple[float, np.ndarray]:
        return float(np.real(np.vdot(psi, H @ psi))), H

    cfg = AdaptQNNConfig(
        max_depth=3,
        grad_tol=1e-6,
        grad_norm_tol=1e-6,
        reopt_steps=20,
        reopt_lr=0.2,
        track_dla_telemetry=False,
    )
    b_pauli = AdaptQNNBuilder(pool_pauli, cfg)
    b_matrix = AdaptQNNBuilder(pool_matrix, cfg)

    # 1. screen_pool parity
    chosen_p, grads_p = b_pauli.screen_pool(psi_0, H)
    chosen_m, grads_m = b_matrix.screen_pool(psi_0, H)
    assert chosen_p.name == chosen_m.name
    assert np.allclose(grads_p, grads_m, atol=1e-12)

    # 2. fit() & adjoint optimization parity
    hist_p = b_pauli.fit(psi_0, loss_and_h)
    hist_m = b_matrix.fit(psi_0, loss_and_h)
    assert len(hist_p) == len(hist_m) and len(hist_p) > 0
    for tp, tm in zip(hist_p, hist_m, strict=True):
        assert tp.selected_operator == tm.selected_operator
        assert np.isclose(tp.max_grad, tm.max_grad, atol=1e-12)
        assert np.isclose(tp.loss_before, tm.loss_before, atol=1e-12)
        assert np.isclose(tp.loss_after, tm.loss_after, atol=1e-12)
    assert np.allclose(b_pauli.parameters, b_matrix.parameters, atol=1e-12)

    sv_p = b_pauli.statevector(psi_0)
    sv_m = b_matrix.statevector(psi_0)
    assert np.allclose(sv_p, sv_m, atol=1e-12)

    # 3. export_circuit parity (bound and symbolic)
    circ_bound = b_pauli.export_circuit(bind_parameters=True)
    sv_bound = np.asarray(statevector(circ_bound), dtype=np.complex128)
    assert np.allclose(sv_bound, sv_p, atol=1e-12)

    circ_sym = b_pauli.export_circuit(bind_parameters=False, parameter_prefix="th")
    bindings = {f"th_{i}": float(v) for i, v in enumerate(b_pauli.parameters)}
    sv_sym = np.asarray(statevector(circ_sym, bindings), dtype=np.complex128)
    assert np.allclose(sv_sym, sv_p, atol=1e-12)


def test_adapt_rejects_invalid_pauli_string_coefficients() -> None:
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    with pytest.raises(ValidationError):
        OperatorPool([PoolOperator("zero", X, weight=1, pauli_string=PauliString("X", 0.0))])
    with pytest.raises(ValidationError):
        OperatorPool([PoolOperator("imag", X, weight=1, pauli_string=PauliString("X", 1.0j))])


# ---------------------------------------------------------------------------
# Defect 3: Large-N QBM hidden-unit clamped gradients & selective L2 decay
# ---------------------------------------------------------------------------


def test_qbm_large_n_hidden_units_receive_clamped_data_gradients() -> None:
    qbm = QuantumBoltzmannMachine(
        n_visible=8,
        n_hidden=4,
        beta=1.5,
        transverse_field=0.6,
        observables=[("Z" + "I" * 11, 0.45)],
        seed=42,
        qite_steps=12,
        qite_samples=64,
    )
    # Set strong visible-hidden couplings and zero L2 so any hidden update MUST come from
    # real clamped vs. free Gibbs expectations, not L2 decay.
    qbm.b[8:] = 0.0
    qbm.J[:8, 8:] = 0.4
    qbm.J[8:, 8:] = np.triu(np.full((4, 4), 0.2), k=1)

    b_hid_before = qbm.b[8:].copy()
    J_vh_before = qbm.J[:8, 8:].copy()
    J_hh_before = qbm.J[8:, 8:].copy()
    gamma_before = qbm.gamma.copy()
    w_before = qbm.w.copy()

    # Strongly polarized visible data (all 0s -> spin +1)
    data = np.zeros((16, 8), dtype=np.int64)
    qbm.fit(data, epochs=5, lr=0.1, l2_reg=0.0)

    # Hidden biases, visible-hidden couplings, and hidden-hidden couplings must all update
    assert not np.allclose(qbm.b[8:], b_hid_before, atol=1e-6)
    assert not np.allclose(qbm.J[:8, 8:], J_vh_before, atol=1e-6)
    assert not np.allclose(qbm.J[8:, 8:], J_hh_before, atol=1e-6)
    # J remains strictly upper triangular
    assert np.allclose(np.tril(qbm.J), 0.0)
    # gamma and custom w are untouched in classical Gibbs mode
    assert np.allclose(qbm.gamma, gamma_before)
    assert np.allclose(qbm.w, w_before)


def test_qbm_large_n_l2_does_not_decay_gamma_or_custom_w() -> None:
    qbm = QuantumBoltzmannMachine(
        n_visible=8,
        n_hidden=4,
        beta=1.0,
        transverse_field=0.8,
        observables=[("ZZ" + "I" * 10, 0.75)],
        seed=99,
        qite_steps=8,
        qite_samples=32,
    )
    gamma_before = qbm.gamma.copy()
    w_before = qbm.w.copy()

    data = np.ones((8, 8), dtype=np.int64)
    qbm.fit(data, epochs=6, lr=0.1, l2_reg=0.25)

    assert np.allclose(qbm.gamma, gamma_before)
    assert np.allclose(qbm.w, w_before)
    assert np.allclose(np.tril(qbm.J), 0.0)


# ---------------------------------------------------------------------------
# Defect 4: DifferentiableQuantumNAS.export_circuit(encode_features=True, bind_params=True)
# ---------------------------------------------------------------------------


def test_qnas_export_circuit_partial_bind_with_encoded_features() -> None:
    cfg = QNASConfig(
        n_qubits=2,
        n_layers=2,
        single_qubit_ops=("rx", "ry", "rz"),
        entangler_ops=("cx_ring", "rzz_ring"),
        steps=2,
        inner_steps=1,
        seed=123,
    )
    qnas = DifferentiableQuantumNAS(cfg)
    X = np.array([[0.2, 0.5], [0.8, -0.3], [-0.4, 0.9], [0.1, -0.7]], dtype=float)
    y = np.array([0.3, -0.2, 0.4, -0.5], dtype=float)
    obs = PauliString("ZI")

    qnas.search(X, y, observable=obs)

    circ_partial = qnas.export_circuit(encode_features=True, bind_params=True)
    circ_unbound = qnas.export_circuit(encode_features=True, bind_params=False)

    assert circ_partial.parameters == ("__x_0", "__x_1")
    assert all(p.startswith("__x_") for p in circ_partial.parameters)

    # Binding only __x_* on circ_partial must match binding __x_* + theta on circ_unbound
    x_bind = {"__x_0": 0.37, "__x_1": -0.61}
    full_bind = {
        **x_bind,
        **{k: v for k, v in qnas.theta.items() if k in set(circ_unbound.parameters)},
    }
    e_partial = float(expectation(circ_partial, obs, x_bind))
    e_unbound = float(expectation(circ_unbound, obs, full_bind))
    assert np.isclose(e_partial, e_unbound, atol=1e-12)

    # encode_features=False, bind_params=True still binds everything cleanly
    circ_full = qnas.export_circuit(encode_features=False, bind_params=True)
    assert circ_full.parameters == ()
    circ_nofeat_unbound = qnas.export_circuit(encode_features=False, bind_params=False)
    theta_bind = {k: v for k, v in qnas.theta.items() if k in set(circ_nofeat_unbound.parameters)}
    assert np.isclose(
        float(expectation(circ_full, obs)),
        float(expectation(circ_nofeat_unbound, obs, theta_bind)),
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# Defect 5: QuantumCircuitPruner.prune() must not delete large fixed-angle gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["hybrid", "gradient", "fisher", "magnitude"])
def test_pruner_preserves_large_fixed_angle_rotation(strategy: str) -> None:
    circ = Circuit(2).rx(0.95, 0).ry(0.05, 1)
    pruner = QuantumCircuitPruner(
        angle_threshold=0.2,
        sensitivity_threshold=0.05,
        strategy=strategy,
    )
    report = pruner.prune(circ, observable=PauliString("ZI"))

    assert 0 in report.kept_indices
    assert 1 in report.pruned_indices
    assert len(report.pruned_circuit.operations) == 1
    assert report.pruned_circuit.operations[0].name == "rx"


def test_pruner_preserves_large_fixed_angle_in_mixed_parameterized_circuit() -> None:
    a = Parameter("a")
    circ = Circuit(2).rx(0.95, 0).ry(a, 1)
    pruner = QuantumCircuitPruner(
        angle_threshold=0.2,
        sensitivity_threshold=0.05,
        strategy="hybrid",
    )
    report = pruner.prune(circ, params={"a": 0.02}, observable=PauliString("ZI"))

    assert 0 in report.kept_indices
    assert 1 in report.pruned_indices
    assert len(report.pruned_circuit.operations) == 1
    assert report.pruned_circuit.operations[0].name == "rx"


# ---------------------------------------------------------------------------
# Defect 6: QuantumTopologicalFeatureExtractor on variable-size point-cloud batches
# ---------------------------------------------------------------------------


def test_qtda_fit_and_transform_variable_size_point_cloud_batches() -> None:
    rng = np.random.default_rng(7)
    cloud_a = rng.normal(size=(4, 2))
    cloud_b = rng.normal(scale=2.0, size=(7, 2))
    cloud_c = rng.normal(scale=0.5, size=(5, 2))
    batch_list = [cloud_a, cloud_b, cloud_c]
    batch_tuple = (cloud_a, cloud_b, cloud_c)

    ext = QuantumTopologicalFeatureExtractor(num_auto_radii=4, diffusion_times=(0.5, 1.0))
    ext.fit(batch_list)
    assert ext._fitted_radii_ is not None

    feats_list = ext.transform(batch_list)
    feats_tuple = ext.transform(batch_tuple)
    expected_dim = 2 * 4 + 4 * 4 * 2  # 2*n_r + 4*n_r*n_t
    assert feats_list.shape == (3, expected_dim)
    assert np.all(np.isfinite(feats_list))
    assert np.allclose(feats_list, feats_tuple, atol=1e-12)

    for idx, cloud in enumerate(batch_list):
        single = ext.extract(cloud, radii=ext._fitted_radii_).fingerprint
        assert np.allclose(feats_list[idx], single, atol=1e-12)

    # fit_transform on variable-size list of Python nested lists
    nested_batch = [cloud_a.tolist(), cloud_b.tolist()]
    ext2 = QuantumTopologicalFeatureExtractor(num_auto_radii=3, diffusion_times=(1.0,))
    feats_nested = ext2.fit_transform(nested_batch)
    assert feats_nested.shape == (2, 2 * 3 + 4 * 3 * 1)
    assert np.all(np.isfinite(feats_nested))


def test_qtda_transform_variable_size_without_prior_fit_and_single_list_cloud() -> None:
    rng = np.random.default_rng(19)
    c1 = rng.normal(size=(3, 2))
    c2 = rng.normal(size=(6, 2))

    ext = QuantumTopologicalFeatureExtractor(num_auto_radii=3, diffusion_times=(0.5,))
    feats = ext.transform([c1, c2])
    assert feats.shape == (2, 2 * 3 + 4 * 3 * 1)

    # Single 2D point cloud passed as Python list of points must still return 1D fingerprint
    single_list = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    fp = ext.fit_transform(single_list)
    assert fp.ndim == 1
    assert fp.shape == (2 * 3 + 4 * 3 * 1,)

    # Invalid empty list / invalid element in batch raises ValidationError
    with pytest.raises(ValidationError):
        ext.fit([])
    with pytest.raises(ValidationError):
        ext.fit([c1, np.array([1.0, 2.0])])
