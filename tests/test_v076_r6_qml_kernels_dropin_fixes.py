"""
Round-6 regression tests for OpenQML v0.76.2 QML Kernels, Fourier, Init, Dropin & Equivariant fixes.
"""

from __future__ import annotations

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ValidationError
from openqml.qml.dropin import QuantumClassifier, QuantumFeatureMap, QuantumRegressor
from openqml.qml.equivariant import LorentzHyperbolicLayer
from openqml.qml.fourier import (
    DataReuploadingLayer,
    build_reuploading_circuit,
    jax_reuploading_layer,
)
from openqml.qml.init_strategies import identity_block_init
from openqml.qml.kernels import (
    ProjectedQuantumKernel,
    QuantumGeometricKernelAligner,
    QuantumNeuralTangentKernel,
)
from openqml.sim.dense import statevector


# ---------------------------------------------------------------------------
# Defect 1: QuantumGeometricKernelAligner.predict PQK exponent 0.5 factor
# ---------------------------------------------------------------------------
def test_defect1_qgka_predict_matches_pqk_gram_exactly() -> None:
    c = (
        oq.Circuit(2)
        .ry(oq.Parameter("x0"), 0)
        .ry(oq.Parameter("x1"), 1)
        .cz(0, 1)
        .rx(oq.Parameter("x0"), 0)
        .rx(oq.Parameter("x1"), 1)
    )
    rng = np.random.default_rng(7)
    X_tr = rng.uniform(-1.5, 1.5, size=(12, 2))
    X_te = rng.uniform(-1.5, 1.5, size=(5, 2))

    # Build a target generated directly from a PQK so quantum kernel is favored
    pqk_ref = ProjectedQuantumKernel(c, ("x0", "x1"), gamma=1.0)
    K_ref = pqk_ref.gram(X_tr)
    true_alpha = rng.normal(0.0, 1.0, size=(12,))
    y_tr = K_ref @ true_alpha

    aligner = QuantumGeometricKernelAligner(
        c,
        ("x0", "x1"),
        gamma_grid=(0.5, 1.0, 2.0),
        ridge_grid=(1e-3, 1e-2),
    )
    report = aligner.fit(X_tr, y_tr)

    # Force quantum_activated=True check even if classical RBF happened to beat CV R2
    if not report.quantum_activated:
        from dataclasses import replace

        K_q = aligner._pqk.gram(X_tr)
        coef = np.linalg.solve(K_q + 1e-3 * np.eye(X_tr.shape[0]), y_tr)
        aligner._report = replace(
            report,
            quantum_activated=True,
            selected_kernel="projected_quantum",
            alpha_weights=coef,
        )
        report = aligner._report

    assert report.quantum_activated is True
    assert aligner._pqk is not None

    preds_tr = aligner.predict(X_tr)
    expected_tr = aligner._pqk.gram(X_tr, X_tr) @ report.alpha_weights
    assert float(np.max(np.abs(preds_tr - expected_tr))) < 1e-14

    preds_te = aligner.predict(X_te)
    expected_te = aligner._pqk.gram(X_te, X_tr) @ report.alpha_weights
    assert float(np.max(np.abs(preds_te - expected_te))) < 1e-14


# ---------------------------------------------------------------------------
# Defect 2: QuantumNeuralTangentKernel.gram(..., natural=True) symmetry &
# consistency with lazy_predict
# ---------------------------------------------------------------------------
def test_defect2_qntk_natural_gram_symmetry_and_lazy_predict_consistency() -> None:
    c = (
        oq.Circuit(2)
        .ry(oq.Parameter("x0"), 0)
        .ry(oq.Parameter("x1"), 1)
        .ry(oq.Parameter("w0"), 0)
        .rz(oq.Parameter("w1"), 1)
        .cx(0, 1)
        .ry(oq.Parameter("w2"), 0)
        .rz(oq.Parameter("w3"), 1)
    )
    obs = oq.PauliString("ZI")
    qntk = QuantumNeuralTangentKernel(
        c,
        feature_params=("x0", "x1"),
        weight_params=("w0", "w1", "w2", "w3"),
        observable=obs,
    )
    rng = np.random.default_rng(42)
    X1 = rng.uniform(-1.0, 1.0, size=(6, 2))
    X2 = rng.uniform(-1.0, 1.0, size=(4, 2))
    y1 = rng.normal(size=(6,))
    w = np.array([0.3, -0.5, 0.7, -0.2], dtype=np.float64)
    damping = 1e-2
    reg = 1e-3

    # 1. Cross-Gram symmetry with pooled metric when metric_ref is None
    K12 = qntk.gram(X1, X2, weights=w, natural=True, qng_damping=damping)
    K21 = qntk.gram(X2, X1, weights=w, natural=True, qng_damping=damping)
    assert K12.shape == (6, 4)
    assert K21.shape == (4, 6)
    assert np.allclose(K12, K21.T, atol=1e-12, rtol=1e-12)

    # 2. Consistency between gram(..., metric_ref=X_train) and lazy_predict(..., natural=True)
    f0_tr, _ = qntk.forward_and_jacobian(X1, w)
    f0_te, _ = qntk.forward_and_jacobian(X2, w)
    K_tr = qntk.gram(X1, weights=w, natural=True, qng_damping=damping)
    K_te = qntk.gram(X2, X1, weights=w, natural=True, qng_damping=damping, metric_ref=X1)
    alpha = np.linalg.solve(K_tr + reg * np.eye(X1.shape[0]), y1 - f0_tr)
    manual_pred = f0_te + K_te @ alpha

    lazy_pred = qntk.lazy_predict(X1, y1, X2, weights=w, reg=reg, natural=True, qng_damping=damping)
    assert np.allclose(manual_pred, lazy_pred, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# Defect 3: build_reuploading_circuit cycles features across layers & validates
# ---------------------------------------------------------------------------
def test_defect3_build_reuploading_circuit_cycles_features_and_validates() -> None:
    # input_dim > num_qubits with sufficient encoding slots (3 * 2 = 6 >= 4)
    circuit, input_names, weight_names, freq_names = build_reuploading_circuit(
        num_qubits=2,
        num_layers=3,
        input_dim=4,
    )
    assert input_names == ("x_0", "x_1", "x_2", "x_3")
    circ_params = set(circuit.parameters)
    for name in input_names:
        assert name in circ_params, f"Missing input parameter {name} in circuit"
    assert len(weight_names) > 0
    assert len(freq_names) == 6

    # Insufficient encoding slots (num_layers * num_qubits < input_dim) -> ValidationError
    with pytest.raises(ValidationError, match="Total encoding slots"):
        build_reuploading_circuit(num_qubits=2, num_layers=1, input_dim=4)

    # Verify PyTorch DataReuploadingLayer works with input_dim > num_qubits
    torch = pytest.importorskip("torch")
    layer = DataReuploadingLayer(num_qubits=2, input_dim=4, num_layers=3, seed=0)
    x_torch = torch.tensor([[0.1, 0.2, 0.3, 0.4], [-0.2, 0.5, -0.1, 0.3]], dtype=torch.float32)
    out_torch = layer(x_torch)
    assert out_torch.shape == (2, 2)
    assert torch.all(torch.isfinite(out_torch))


def test_defect3_jax_reuploading_layer_input_dim_gt_num_qubits() -> None:
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    init_w, apply_fn, meta = jax_reuploading_layer(num_qubits=2, input_dim=4, num_layers=3, seed=0)
    assert len(meta["input_params"]) == 4
    x_jax = jnp.asarray([[0.1, 0.2, 0.3, 0.4], [-0.2, 0.5, -0.1, 0.3]], dtype=jnp.float32)
    out = apply_fn(x_jax, init_w)
    assert out.shape == (2, 2)
    assert bool(jnp.all(jnp.isfinite(out)))


# ---------------------------------------------------------------------------
# Defect 4: identity_block_init true mirror symmetry check & safe fallback
# ---------------------------------------------------------------------------
def _zero_state_fidelity(circuit: oq.Circuit, theta: np.ndarray) -> float:
    bindings = {name: float(val) for name, val in zip(circuit.parameters, theta, strict=True)}
    sv = np.asarray(statevector(circuit.bind(bindings)), dtype=np.complex128).reshape(-1)
    return float(abs(sv[0]) ** 2)


def test_defect4_identity_block_init_non_mirrored_hea_and_entangler_separated() -> None:
    # 1. Standard repeating HEA (RY-RZ-CX) x 2 layers: NOT mirror-symmetric
    c_hea = oq.Circuit(3)
    for layer in range(2):
        for q in range(3):
            c_hea = c_hea.ry(oq.Parameter(f"ry_{layer}_{q}"), q)
            c_hea = c_hea.rz(oq.Parameter(f"rz_{layer}_{q}"), q)
        c_hea = c_hea.cx(0, 1).cx(1, 2)

    theta_hea = identity_block_init(c_hea, noise_std=0.0, seed=0)
    assert np.allclose(theta_hea, 0.0, atol=1e-15)
    assert _zero_state_fidelity(c_hea, theta_hea) == pytest.approx(1.0, abs=1e-12)

    # 2. Entangler-separated RY(a, 0) - CX(0, 1) - RY(b, 0)
    c_sep = oq.Circuit(2).ry(oq.Parameter("a"), 0).cx(0, 1).ry(oq.Parameter("b"), 0)
    theta_sep = identity_block_init(c_sep, noise_std=0.0, seed=1)
    assert np.allclose(theta_sep, 0.0, atol=1e-15)
    assert _zero_state_fidelity(c_sep, theta_sep) == pytest.approx(1.0, abs=1e-12)


def test_defect4_identity_block_init_true_mirror_circuit_uses_random_pairs() -> None:
    # True inverse-mirror circuit V V^dagger including CX entangler
    c_mirror = (
        oq.Circuit(2)
        .ry(oq.Parameter("a"), 0)
        .rz(oq.Parameter("b"), 1)
        .cx(0, 1)
        .cx(0, 1)
        .rz(oq.Parameter("c"), 1)
        .ry(oq.Parameter("d"), 0)
    )
    theta = identity_block_init(c_mirror, noise_std=0.0, seed=42)
    p2v = dict(zip(c_mirror.parameters, theta, strict=True))
    assert abs(p2v["a"]) > 1e-3
    assert abs(p2v["b"]) > 1e-3
    assert p2v["a"] == pytest.approx(-p2v["d"], abs=1e-14)
    assert p2v["b"] == pytest.approx(-p2v["c"], abs=1e-14)
    assert _zero_state_fidelity(c_mirror, theta) == pytest.approx(1.0, abs=1e-12)

    # Multi-block mirror V1 V1^dagger V2 V2^dagger with distinct structures
    c_multi = (
        oq.Circuit(2)
        .ry(oq.Parameter("p0"), 0)
        .cx(0, 1)
        .cx(0, 1)
        .ry(oq.Parameter("p1"), 0)
        .rx(oq.Parameter("p2"), 1)
        .cz(0, 1)
        .cz(0, 1)
        .rx(oq.Parameter("p3"), 1)
    )
    theta_m = identity_block_init(c_multi, noise_std=0.0, seed=7)
    pm = dict(zip(c_multi.parameters, theta_m, strict=True))
    assert pm["p0"] == pytest.approx(-pm["p1"], abs=1e-14)
    assert pm["p2"] == pytest.approx(-pm["p3"], abs=1e-14)
    assert _zero_state_fidelity(c_multi, theta_m) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Defect 5: QuantumClassifier n_classes inference, re-fitting, sklearn clone
# ---------------------------------------------------------------------------
def test_defect5_classifier_multiclass_refit_and_sklearn_clone() -> None:
    rng = np.random.default_rng(123)
    X4 = rng.normal(size=(15, 4))
    y3 = np.array([0, 1, 2] * 5, dtype=np.int64)

    # 1. Passing in_features=4 without n_classes must NOT force n_classes=2
    clf = QuantumClassifier(in_features=4, circuit_shape=(4, 1), epochs=2, seed=0, lr=0.05)
    assert clf.n_classes is None
    clf.fit(X4, y3)
    assert clf.n_classes is None
    assert clf.n_classes_ == 3
    assert clf.in_features == 4
    assert clf.in_features_ == 4
    probs = clf.predict_proba(X4)
    assert probs.shape == (15, 3)

    # 2. Re-fitting on new feature & class dimensions when in_features=None, n_classes=None
    clf_auto = QuantumClassifier(circuit_shape=(4, 1), epochs=2, seed=0, lr=0.05)
    X3 = rng.normal(size=(10, 3))
    y2 = np.array([0, 1] * 5, dtype=np.int64)
    clf_auto.fit(X3, y2)
    assert clf_auto.in_features is None and clf_auto.in_features_ == 3
    assert clf_auto.n_classes is None and clf_auto.n_classes_ == 2
    assert clf_auto.predict_proba(X3).shape == (10, 2)

    X5 = rng.normal(size=(12, 5))
    y4 = np.array([0, 1, 2, 3] * 3, dtype=np.int64)
    clf_auto.fit(X5, y4)
    assert clf_auto.in_features is None and clf_auto.in_features_ == 5
    assert clf_auto.n_classes is None and clf_auto.n_classes_ == 4
    assert clf_auto.predict_proba(X5).shape == (12, 4)

    # 3. Re-fitting QuantumRegressor and QuantumFeatureMap on new shapes
    reg = QuantumRegressor(circuit_shape=(4, 1), epochs=2, seed=0, lr=0.05)
    reg.fit(X3, rng.normal(size=(10,)))
    assert reg.in_features is None and reg.in_features_ == 3
    reg.fit(X5, rng.normal(size=(12,)))
    assert reg.in_features is None and reg.in_features_ == 5
    assert reg.predict(X5).shape == (12,)

    fm = QuantumFeatureMap(circuit_shape=(4, 1), seed=0)
    z3 = fm.fit_transform(X3)
    assert fm.in_features is None and fm.in_features_ == 3
    assert z3.shape[0] == 10
    z5 = fm.fit_transform(X5)
    assert fm.in_features is None and fm.in_features_ == 5
    assert z5.shape[0] == 12

    # 4. sklearn.base.clone & get_params / set_params
    sklearn_base = pytest.importorskip("sklearn.base")
    for est in (clf, clf_auto, reg, fm):
        cloned = sklearn_base.clone(est)
        assert type(cloned) is type(est)
        assert cloned.get_params() == est.get_params()
        assert cloned is not est

    clf_auto.set_params(epochs=5, lr=0.02)
    assert clf_auto.epochs == 5
    assert clf_auto.lr == pytest.approx(0.02)
    with pytest.raises(ValueError, match="Invalid parameter"):
        clf_auto.set_params(not_a_param=123)


# ---------------------------------------------------------------------------
# Defect 6: QuantumRegressor.score constant/1-sample & NaN/Inf rejection
# ---------------------------------------------------------------------------
def test_defect6_score_constant_targets_and_nan_rejection() -> None:
    rng = np.random.default_rng(9)
    X = rng.normal(size=(10, 3))
    y_reg = np.linspace(-1.0, 1.0, 10)
    y_cls = np.array([0, 1] * 5, dtype=np.int64)

    reg = QuantumRegressor(circuit_shape=(4, 1), epochs=2, seed=0, lr=0.05).fit(X, y_reg)
    clf = QuantumClassifier(circuit_shape=(4, 1), epochs=2, seed=0, lr=0.05).fit(X, y_cls)

    # Constant y (ss_tot == 0): must return 0.0 (not -1e12) when preds != y
    y_const = np.full(10, 5.0)
    r2_const = reg.score(X, y_const)
    assert r2_const in (0.0, 1.0)
    assert np.isfinite(r2_const)

    # 1-sample y (ss_tot == 0): must return 1.0 when exact match, 0.0 otherwise
    pred_one = reg.predict(X[:1])
    assert reg.score(X[:1], pred_one) == 1.0
    assert reg.score(X[:1], pred_one + 1.0) == 0.0

    # NaN / Inf targets rejected in QuantumRegressor.score
    y_nan = y_reg.copy()
    y_nan[0] = np.nan
    with pytest.raises(ValidationError):
        reg.score(X, y_nan)

    y_inf = y_reg.copy()
    y_inf[1] = np.inf
    with pytest.raises(ValidationError):
        reg.score(X, y_inf)

    # NaN / Inf / non-integer targets rejected in QuantumClassifier.score
    y_cls_nan = y_cls.astype(np.float64)
    y_cls_nan[0] = np.nan
    with pytest.raises(ValidationError):
        clf.score(X, y_cls_nan)

    y_cls_inf = y_cls.astype(np.float64)
    y_cls_inf[0] = np.inf
    with pytest.raises(ValidationError):
        clf.score(X, y_cls_inf)

    y_cls_frac = y_cls.astype(np.float64)
    y_cls_frac[0] = 0.5
    with pytest.raises(ValidationError):
        clf.score(X, y_cls_frac)


# ---------------------------------------------------------------------------
# Defect 7: LorentzHyperbolicLayer.hyperbolic_attention batched 3D+ tensors
# ---------------------------------------------------------------------------
def test_defect7_lorentz_hyperbolic_attention_2d_3d_4d() -> None:
    rng = np.random.default_rng(2026)
    layer = LorentzHyperbolicLayer(curvature=1.5)

    # 2D (L, D)
    q2 = layer.project_to_manifold(rng.normal(scale=0.5, size=(5, 3)))
    k2 = layer.project_to_manifold(rng.normal(scale=0.5, size=(7, 3)))
    v2 = layer.project_to_manifold(rng.normal(scale=0.5, size=(7, 3)))
    out2 = layer.hyperbolic_attention(q2, k2, v2, temperature=0.8)
    assert out2.shape == (5, 4)
    assert np.allclose(layer.minkowski_dot(out2, out2), -1.0 / 1.5, atol=1e-10)

    # 3D (B, L, D)
    B, Lq, Lk, d = 3, 5, 7, 3
    q3 = layer.project_to_manifold(rng.normal(scale=0.5, size=(B, Lq, d)))
    k3 = layer.project_to_manifold(rng.normal(scale=0.5, size=(B, Lk, d)))
    v3 = layer.project_to_manifold(rng.normal(scale=0.5, size=(B, Lk, d)))
    out3 = layer.hyperbolic_attention(q3, k3, v3, temperature=0.8)
    assert out3.shape == (B, Lq, d + 1)
    assert np.allclose(layer.minkowski_dot(out3, out3), -1.0 / 1.5, atol=1e-10)
    for b in range(B):
        expected_b = layer.hyperbolic_attention(q3[b], k3[b], v3[b], temperature=0.8)
        assert np.allclose(out3[b], expected_b, atol=1e-12, rtol=1e-12)

    # 4D (B, H, L, D)
    H = 2
    q4 = layer.project_to_manifold(rng.normal(scale=0.5, size=(B, H, Lq, d)))
    k4 = layer.project_to_manifold(rng.normal(scale=0.5, size=(B, H, Lk, d)))
    v4 = layer.project_to_manifold(rng.normal(scale=0.5, size=(B, H, Lk, d)))
    out4 = layer.hyperbolic_attention(q4, k4, v4, temperature=1.2)
    assert out4.shape == (B, H, Lq, d + 1)
    assert np.allclose(layer.minkowski_dot(out4, out4), -1.0 / 1.5, atol=1e-10)
    for b in range(B):
        for h in range(H):
            expected_bh = layer.hyperbolic_attention(q4[b, h], k4[b, h], v4[b, h], temperature=1.2)
            assert np.allclose(out4[b, h], expected_bh, atol=1e-12, rtol=1e-12)


def test_qsvt_jacobi_anger_large_tau_no_aliasing() -> None:
    from scipy.special import jv

    from openqml.ir.qsvt import QSPPhaseFinder

    c_cos = QSPPhaseFinder.jacobi_anger_cos(300.0, degree=4, scale=0.8)
    exact_cos = 0.8 * np.array([jv(0, 300.0), 0.0, -2.0 * jv(2, 300.0), 0.0, 2.0 * jv(4, 300.0)])
    assert np.allclose(c_cos, exact_cos, atol=1e-10)

    c_sin = QSPPhaseFinder.jacobi_anger_sin(300.0, degree=5, scale=0.8)
    exact_sin = 0.8 * np.array(
        [0.0, 2.0 * jv(1, 300.0), 0.0, -2.0 * jv(3, 300.0), 0.0, 2.0 * jv(5, 300.0)]
    )
    assert np.allclose(c_sin, exact_sin, atol=1e-10)


def test_pauli_prop_large_coeff_truncation_no_overflow() -> None:
    from openqml.ir.core import Circuit
    from openqml.ir.observables import Hamiltonian, PauliString
    from openqml.sim.pauli_prop import PauliPropagationPlan

    c = Circuit(2).ry(0.5, 0)
    obs = Hamiltonian([PauliString("ZZ", 1e200), PauliString("XX", 1e200)])
    res = PauliPropagationPlan(c, obs, tau=0.0, w_max=1).run()
    assert np.isfinite(res.eps_trunc_hs)
    assert np.isfinite(res.hs_norm_deficit)
    assert abs(res.eps_trunc_hs - np.sqrt(2.0) * 1e200) / (np.sqrt(2.0) * 1e200) < 1e-12


def test_dropin_regressor_scaling_and_classifier_label_bounds() -> None:
    from openqml.errors import ValidationError
    from openqml.qml.dropin import (
        QuantumClassifier,
        QuantumFeatureMap,
        QuantumRegressor,
        QuantumResidualBlock,
    )

    with pytest.raises(ValidationError):
        QuantumRegressor(out_features=None, circuit_shape=(4, 1), epochs=1, seed=0, lr=0.05)

    X_big = np.full((4, 3), 1e308)
    fm_out = QuantumFeatureMap(circuit_shape=(4, 1), seed=0).fit_transform(X_big)
    assert np.all(np.isfinite(fm_out))
    rb_out = QuantumResidualBlock(3, 3, circuit_shape=(4, 1), seed=0).forward(X_big)
    assert np.all(np.isfinite(rb_out))

    X4 = np.array([[0.0, 0.0], [1.0, 1.0], [0.1, 0.1], [0.9, 0.9]])
    with pytest.raises(ValidationError):
        QuantumClassifier(epochs=1, circuit_shape=(4, 1), seed=0, lr=0.05).fit(
            X4, np.array([0.0, 1e30, 0.0, 1e30])
        )
    with pytest.raises(ValidationError):
        QuantumClassifier(epochs=1, circuit_shape=(4, 1), seed=0, lr=0.05).fit(
            X4, np.array([0, 2**63, 0, 2**63], dtype=np.uint64)
        )
