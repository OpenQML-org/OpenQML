"""Tests for v0.67.0 zero-jargon drop-in AI layers (`openqml.qml.dropin`)."""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from openqml.errors import MissingDependencyError, ValidationError
from openqml.qml.dropin import (
    QuantumClassifier,
    QuantumFeatureMap,
    QuantumLinear,
    QuantumRegressor,
    QuantumResidualBlock,
)


def test_dropin_no_forbidden_top_level_imports() -> None:
    src = pathlib.Path("src/openqml/qml/dropin.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"torch", "jax", "flax", "scipy", "qiskit", "pennylane", "cirq"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden


def test_quantum_linear_and_residual_torch_end_to_end() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    model = torch.nn.Sequential(
        torch.nn.Linear(6, 4),
        QuantumLinear(4, 4, capacity="small", residual=True, seed=7).to_torch(),
        QuantumResidualBlock(4, capacity="small", seed=11).to_torch(),
        torch.nn.ReLU(),
        torch.nn.Linear(4, 2),
    )

    x = torch.randn(10, 6, dtype=torch.float32)
    y = torch.tensor([0, 1] * 5, dtype=torch.long)

    opt = torch.optim.Adam(model.parameters(), lr=0.08)
    loss_fn = torch.nn.CrossEntropyLoss()

    loss0 = float(loss_fn(model(x), y).detach())
    for _ in range(4):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        q_grad = model[1].q_layer.weights.grad
        assert q_grad is not None and torch.isfinite(q_grad).all()
        assert float(q_grad.abs().sum()) > 0.0
        opt.step()
    loss1 = float(loss_fn(model(x), y).detach())
    assert loss1 < loss0


def test_quantum_classifier_and_regressor_sklearn_style() -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 1.0, size=(32, 4))
    y_cls = (X[:, 0] * X[:, 1] > 0.0).astype(np.int64)

    clf = QuantumClassifier(4, n_classes=2, capacity="small", epochs=25, lr=0.08, seed=42)
    clf.fit(X, y_cls)
    probs = clf.predict_proba(X)
    assert probs.shape == (32, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert clf.score(X, y_cls) >= 0.7
    assert clf.loss_history_[-1] < clf.loss_history_[0]

    y_reg = np.sin(X[:, 0]) + 0.4 * X[:, 1]
    reg = QuantumRegressor(4, out_features=1, capacity="small", epochs=25, lr=0.08, seed=42)
    reg.fit(X, y_reg)
    preds = reg.predict(X)
    assert preds.shape == (32,)
    assert reg.score(X, y_reg) > 0.4
    assert reg.loss_history_[-1] < reg.loss_history_[0]


def test_quantum_feature_map_and_summary() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(12, 5))
    fmap = QuantumFeatureMap(5, out_features=4, capacity="small", seed=5)
    Z = fmap.fit_transform(X)
    assert Z.shape == (12, 4)
    K = fmap.kernel_matrix(X)
    assert K.shape == (12, 12)
    assert np.allclose(np.diag(K), 1.0, atol=1e-6)

    ql = QuantumLinear(5, 3, capacity="small", seed=5)
    assert "QuantumLinear(in_features=5, out_features=3" in ql.summary().summary()
    assert ql(X[0]).shape == (3,)


def test_dropin_validation_and_missing_jax_flax() -> None:
    with pytest.raises(ValidationError):
        QuantumLinear(0, 4)
    with pytest.raises(ValidationError):
        QuantumLinear(4, 4, capacity="huge")  # type: ignore[arg-type]

    clf = QuantumClassifier(3, n_classes=2, capacity="small")
    with pytest.raises(ValidationError, match="fitted"):
        clf.predict(np.zeros((2, 3)))

    ql = QuantumLinear(3, 3, capacity="small")
    with pytest.raises(ValidationError, match="expected 3 features"):
        ql(np.zeros((2, 5)))

    try:
        import jax  # noqa: F401
    except ImportError:
        with pytest.raises(MissingDependencyError):
            ql.as_jax()
    try:
        import flax  # noqa: F401
    except ImportError:
        with pytest.raises(MissingDependencyError):
            ql.as_flax()
