"""Validation loss, full-state selection and checkpoint continuation contracts."""

import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close

pytestmark = pytest.mark.usefixtures("release_compilations")


def make_model(framework, **options):
    pytest.importorskip("torch" if framework == "torch" else "jax")
    if framework != "torch":
        pytest.importorskip("optax")
    if framework == "flax":
        pytest.importorskip("flax")
    return oq.Model(
        framework=framework,
        backend="torch" if framework == "torch" else "jax",
        hidden_features=4,
        depth=1,
        lr=0.02,
        seed=13,
        **options,
    )


@pytest.mark.parametrize("framework", ["torch", "jax", "flax"])
def test_selection_restores_optimizer_counters_rng_and_resumes_exactly(framework, tmp_path):
    x = np.random.default_rng(2).normal(size=(6, 2)).astype("float32") * 0.2
    y = x[:, 0] * 0.3 + 0.1
    first, selected = make_model(framework), make_model(framework)
    fit = dict(batch_size=4, microbatch_size=2, shuffle=True, validation_data=(x, y))
    first.fit(x, y, **fit)
    selected.fit(x, y, epochs=10, patience=2, min_delta=1e6, **fit)
    if len(selected.history) != 3:
        pytest.fail("Unexpected result.")
    if not (selected.best_epoch == 1 and selected.stopped_epoch == 3):
        pytest.fail("Unexpected result.")
    if not (selected.trainer.updates == first.trainer.updates == 2):
        pytest.fail("Unexpected result.")
    if selected.trainer.attempts != first.trainer.attempts:
        pytest.fail("Unexpected result.")
    if selected._rng.bit_generator.state != first._rng.bit_generator.state:
        pytest.fail("Unexpected result.")
    if not arrays_close(selected.predict(x), first.predict(x), atol=1e-7):
        pytest.fail("Numerical results differ.")
    if not (
        selected.evaluate(x, y, batch_size=2)
        == pytest.approx(selected.history[0]["val_loss"], abs=1e-7)
    ):
        pytest.fail("Unexpected result.")
    if not (
        selected.evaluate(x, y) == pytest.approx(np.mean((selected.predict(x) - y) ** 2), abs=1e-7)
    ):
        pytest.fail("Unexpected result.")
    restored = oq.Model.load(selected.save(tmp_path / "selected.oqm"), backend=selected.backend)
    if restored.history != selected.history:
        pytest.fail("Unexpected result.")
    if not (restored.best_epoch == 1 and restored.stopped_epoch == 3):
        pytest.fail("Unexpected result.")
    for model in (first, selected, restored):
        model.fit(x, y, batch_size=4, microbatch_size=2, shuffle=True)
    if not arrays_close(selected.predict(x), first.predict(x), atol=1e-7):
        pytest.fail("Numerical results differ.")
    if not arrays_close(restored.predict(x), first.predict(x), atol=1e-7):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("framework", ["torch", "jax", "flax"])
def test_sequence_regression_infers_one_output_without_a_trailing_axis(framework):
    x = np.full((2, 3, 1), 0.1, dtype="float32")
    y = np.full(x.shape[:-1], 0.2, dtype="float32")
    model = make_model(framework).fit(x, y)
    if model.output_features != 1:
        pytest.fail("Unexpected result.")
    if model.predict(x).shape != y.shape:
        pytest.fail("Unexpected result.")
    if model.evaluate(x, y) != pytest.approx(model.evaluate(x, y[..., None])):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("framework", ["torch", "jax", "flax"])
@pytest.mark.parametrize("task", ["classification", "forecast"])
def test_task_loss_uses_native_evaluation_without_updating_state(framework, task):
    model = make_model(framework, task=task)
    x = np.full((4, 2), 0.1, dtype="float32")
    y = np.array([0, 1, 0, 1])
    if task == "forecast":
        x, y = x[:, None, :], np.full((4, 1, 1), 0.001, dtype="float32")
    model.fit(x, y, validation_data=(x, y))
    updates = model.trainer.updates
    expected = model.history[0]["val_loss"]
    if model.evaluate(x, y, batch_size=3) != pytest.approx(expected, abs=1e-7):
        pytest.fail("Unexpected result.")
    if model.trainer.updates != updates:
        pytest.fail("Unexpected result.")
    if task == "classification":
        p = model.predict_proba(x)
        # Native log-softmax and log(softmax) have different rounding paths.
        eps = np.finfo(p.dtype).eps
        reference = -np.log(p[np.arange(4), y].astype(np.float64)).mean()
        if not arrays_close(expected, reference, rtol=4 * eps, atol=4 * eps):
            pytest.fail("Numerical results differ.")
    if framework == "torch":
        model.module.eval()
        model.evaluate(x, y)
        if model.module.training:
            pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "options",
    [
        {"patience": 2},
        {"patience": 0},
        {"patience": True},
        {"min_delta": -1},
        {"restore_best": 1},
        {"validation_data": ()},
        {"validation_data": ([[0, 1]], [float("nan")])},
        {"validation_data": ([[0, 1, 2]], [1])},
        {"validation_data": ([[0, 1]], [1, 2])},
    ],
)
def test_selection_preflight_rejects_invalid_options_before_build(options):
    model = oq.Model()
    with pytest.raises(oq.ValidationError):
        model.fit([[0, 1], [1, 0]], [0.1, 0.2], **options)
    if model.trainer is not None:
        pytest.fail("Unexpected result.")


def test_validation_only_and_restore_best_false_keep_all_updates():
    x, y = [[0.1, 0.2], [0.2, -0.1]], [0.1, 0.2]
    for options in ({}, {"patience": 1, "min_delta": 1e6, "restore_best": False}):
        model = make_model("torch")
        model.fit(x, y, epochs=3, validation_data=(x, y), **options)
        if model.trainer.updates != len(model.history):
            pytest.fail("Unexpected result.")
        if not (all("val_loss" in row for row in model.history)):
            pytest.fail("Unexpected result.")
        if options:
            if model.stopped_epoch != 2:
                pytest.fail("Unexpected result.")


def test_evaluate_requires_fit_and_valid_class_labels():
    with pytest.raises(oq.ValidationError, match="fit"):
        oq.Model().evaluate([[0, 1]], [0])
    model = make_model("torch", task="classification")
    model.fit([[0, 1], [1, 0]], [0, 1])
    for labels in ([0.5], [2], [-1]):
        with pytest.raises(oq.ValidationError):
            model.evaluate([[0, 1]], labels)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_validation_respects_spatial_readout_pooling(task):
    pytest.importorskip("torch")
    architecture = oq.HybridArchitecture.convolutional(
        1,
        2 if task == "classification" else 1,
        spatial_dims=1,
        hidden_features=4,
        depth=1,
    )
    model = oq.Model(architecture=architecture, task=task, backend="torch")
    x = np.full((3, 4, 1), 0.1, dtype="float32")
    y = [0, 1, 0] if task == "classification" else [0.1, 0.2, 0.1]
    model.fit(x, y, validation_data=(x, y))
    if not (np.isfinite(model.evaluate(x, y))):
        pytest.fail("Unexpected result.")
    if not arrays_close(model.predict(x[0]), model.predict(x[:1])[0]):
        pytest.fail("Numerical results differ.")
    if not arrays_close(next(model.iter_predict(x[0])), model.predict(x[:1])):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("framework", ["torch", "jax", "flax"])
def test_born_classifier_fits_and_reports_native_probabilities(framework):
    arch = oq.HybridArchitecture.generative(2, 1, depth=0, hidden_features=4)
    model = make_model(framework, task="classification", architecture=arch)
    x = np.array([[[0.2, -0.3], [0.4, 0.5]], [[0.1, 0.7], [-0.2, 0.4]]], np.float32)
    labels = np.array([[0, 1], [1, 0]])

    def nll(p):
        return -np.log(np.take_along_axis(p, labels[..., None], axis=-1)).mean()

    initial = arch.evaluate(arch.initial_parameters(model.seed, dtype="float32"), x)
    model.fit(x, labels, batch_size=2, microbatch_size=1)
    if model.history[0]["loss"] != pytest.approx(nll(initial), rel=2e-5):
        pytest.fail("Unexpected result.")
    if framework == "torch":
        import torch

        native = model.module(torch.as_tensor(x)).detach().numpy()
    else:
        import jax.numpy as jnp

        native = np.asarray(model.trainer.model(model.trainer.parameters, jnp.asarray(x)))
    if not arrays_close(model.predict_proba(x), native, atol=2e-6):
        pytest.fail("Numerical results differ.")
    streamed = np.concatenate(list(model.iter_predict(x, output="probabilities", batch_size=1)))
    if not arrays_close(streamed, native, atol=2e-6):
        pytest.fail("Numerical results differ.")
    if model.evaluate(x, labels) != pytest.approx(nll(native), rel=2e-5):
        pytest.fail("Unexpected result.")


def test_empty_target_axes_raise_validation_error_before_label_reduction():
    with pytest.raises(oq.ValidationError):
        oq.Model(task="classification").fit(np.zeros((2, 3)), np.zeros((2, 0)))


@pytest.mark.parametrize("framework", ["torch", "jax", "flax"])
def test_univariate_forecast_fit_and_single_sequence_inference(framework):
    model = make_model(framework, task="forecast")
    x = np.arange(6, dtype="float32").reshape(2, 3, 1) * 0.1
    y = x[..., 0] * 0.02
    with pytest.raises(oq.ValidationError, match="batch, time, features"):
        model.fit(x[:, 0], y[:, :1])
    if model.trainer is not None:
        pytest.fail("Unexpected result.")
    model.fit(x, y, validation_data=(x, y[..., None]))
    if model.evaluate(x, y) != pytest.approx(model.evaluate(x, y[..., None])):
        pytest.fail("Unexpected result.")
    if not arrays_close(model.predict_quantiles(x[0]), model.predict_quantiles(x)[0], atol=1e-7):
        pytest.fail("Numerical results differ.")
    if next(model.iter_predict(x[0])).shape != (1, 3, 1):
        pytest.fail("Unexpected result.")
