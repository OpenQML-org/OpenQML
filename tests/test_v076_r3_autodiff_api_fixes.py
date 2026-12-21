"""Regression tests for Round-3 autodiff, optimizer, math, models, and quickstart fixes."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import openqml as oq
from openqml import _math
from openqml.autodiff import QuantumNaturalGradientOptimizer
from openqml.autodiff.optimizers import MuonOptimizer
from openqml.errors import NumericalError, ValidationError


def test_openqml_models_not_shadowed_and_preserves_exports():
    import openqml.models as models_mod
    import openqml.qml.model_zoo as model_zoo
    import openqml.qml.models as qml_models

    mod_path = pathlib.Path(models_mod.__file__).resolve()
    assert mod_path.name == "models.py"
    assert mod_path.parent.name == "openqml"

    # Model zoo exports
    assert models_mod.list_models is model_zoo.list_models
    assert models_mod.create_model is model_zoo.create_model
    assert models_mod.TopologicalFeatures is model_zoo.TopologicalFeatures
    assert "topological" in set(models_mod.list_models())

    # Legacy openqml.qml.models exports
    assert models_mod.Model is qml_models.Model
    assert models_mod.Model is oq.Model
    assert models_mod._data is qml_models._data
    assert models_mod._numpy_chunks is qml_models._numpy_chunks


def test_muon_optimizer_does_not_mutate_buffer_on_numerical_error():
    # Case 1: first step overflows -> _buf stays empty and step_count stays 0
    opt = MuonOptimizer(lr=1e308, weight_decay=0.0)
    with pytest.raises(NumericalError):
        opt.step(np.array([1e308, 1e308]), np.array([-1.0, -1.0]))
    assert opt.step_count == 0
    assert opt.state_dict() == {"step_count": 0, "buf": {}}

    # Case 2: after a valid step, a subsequent failing step leaves prior buffer intact
    opt2 = MuonOptimizer(lr=0.1, weight_decay=0.0)
    opt2.step(np.array([1.0, 2.0]), np.array([0.5, -0.5]))
    assert opt2.step_count == 1
    saved_buf = opt2._buf[0].copy()

    opt2.lr = 1e308
    with pytest.raises(NumericalError):
        opt2.step(np.array([1e308, 1e308]), np.array([-0.2, -0.3]))
    assert opt2.step_count == 1
    np.testing.assert_array_equal(opt2._buf[0], saved_buf)

    # Case 3: large-gradient branch (grad_scale > 1e150) failing step leaves state intact
    opt3 = MuonOptimizer(lr=1e308, weight_decay=0.0)
    with pytest.raises(NumericalError):
        opt3.step(np.array([1e308, 1e308]), np.array([-1e160, -1e160]))
    assert opt3.step_count == 0
    assert opt3._buf == {}


def test_qng_solve_damped_pd_condition_number_on_indefinite_metric():
    qng = QuantumNaturalGradientOptimizer(damping_init=0.5)
    g = np.diag([-0.499999, 1.0])
    grad = np.array([1.0, 1.0])

    dx, used_lam, reported_cond = qng._solve_damped_pd(g, grad, 0.5)
    true_cond = float(np.linalg.cond(g + used_lam * np.eye(2)))

    assert np.all(np.isfinite(dx))
    assert used_lam == pytest.approx(0.5)
    assert reported_cond == pytest.approx(true_cond, rel=1e-6)


def test_qng_minimize_validates_max_steps_and_tolerances():
    qng = QuantumNaturalGradientOptimizer(damping_init=0.1)

    def loss_fn(x):
        return float(np.sum(x**2))

    def grad_fn(x):
        return 2.0 * x

    def metric_fn(x):
        return np.eye(1)

    x0 = np.array([0.2])

    # np.integer max_steps is accepted
    res = qng.minimize(
        loss_fn,
        x0,
        grad_fn=grad_fn,
        metric_fn=metric_fn,
        max_steps=np.int64(5),
    )
    assert res.n_steps <= 5
    assert res.loss < loss_fn(x0)

    # bool / np.bool_ max_steps rejected
    for bad_steps in (True, False, np.bool_(True), -1, np.int64(-1), 1.5):
        with pytest.raises(ValidationError):
            qng.minimize(
                loss_fn,
                x0,
                grad_fn=grad_fn,
                metric_fn=metric_fn,
                max_steps=bad_steps,  # type: ignore[arg-type]
            )

    # bool / np.bool_ / non-real grad_tol and loss_tol rejected
    for bad_tol in (True, False, np.bool_(True), np.bool_(False), "1e-6", None, 1 + 0j, -1e-6):
        with pytest.raises(ValidationError):
            qng.minimize(
                loss_fn,
                x0,
                grad_fn=grad_fn,
                metric_fn=metric_fn,
                grad_tol=bad_tol,  # type: ignore[arg-type]
                max_steps=5,
            )
        with pytest.raises(ValidationError):
            qng.minimize(
                loss_fn,
                x0,
                grad_fn=grad_fn,
                metric_fn=metric_fn,
                loss_tol=bad_tol,  # type: ignore[arg-type]
                max_steps=5,
            )


@pytest.mark.parametrize(
    "bad_axis",
    [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        (0, np.bool_(False)),
        (np.bool_(True),),
    ],
)
def test_math_logsumexp_rejects_python_and_numpy_bool_axis(bad_axis):
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="axis"):
        _math.logsumexp(arr, axis=bad_axis)


def test_quickstart_embed_quantum_layer_standalone_linear_with_self_target():
    torch = pytest.importorskip("torch")
    from openqml.quickstart import embed_quantum_layer

    lin = torch.nn.Linear(4, 4)
    lin.eval()
    upgraded = embed_quantum_layer(lin, target_layer=lin, circuit_shape=(4, 1), seed=0)
    assert upgraded is not lin
    assert upgraded.training is False

    x = torch.randn(2, 4)
    out = upgraded(x)
    assert out.shape == (2, 4)
    assert torch.isfinite(out).all()

    # Passing a different Linear instance as target_layer should still raise ValidationError
    other = torch.nn.Linear(4, 4)
    with pytest.raises(ValidationError):
        embed_quantum_layer(lin, target_layer=other, circuit_shape=(4, 1), seed=0)
