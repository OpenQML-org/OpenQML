"""Public entry-point, native training and certified warm-start contracts."""

import gc
import importlib
import pickle
import subprocess
import sys

import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close, arrays_equal






def test_missing_framework_is_deferred_until_fit_and_never_installed():
    source = """
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split(".")[0]=="torch":
            raise ModuleNotFoundError("test blocker",name="torch")
sys.meta_path.insert(0,Block())
import openqml as oq
model=oq.Model(2,1)
if "torch" in sys.modules:
    raise RuntimeError("Unexpected result.")
try:
    model.fit([[0.,1.]],[.2])
except oq.MissingDependencyError as e:
    if "openqml[torch]" not in str(e):
        raise RuntimeError("Unexpected result.")
else:
    raise RuntimeError("missing framework was not diagnosed")
"""
    subprocess.run([sys.executable, "-c", source], check=True)


def test_lazy_loader_preserves_unrelated_import_failures(monkeypatch):
    from openqml import _lazy

    def fail(*_):
        raise ModuleNotFoundError("broken internal module", name="internal_bug")

    monkeypatch.setattr(_lazy, "import_module", fail)
    with pytest.raises(ModuleNotFoundError, match="broken internal"):
        _lazy.resolve("torch", "openqml", {}, {"torch": ".interfaces.torch"}, {})


@pytest.fixture
def native():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    pytest.importorskip("optax")
    try:
        yield torch, jax
    finally:
        jax.clear_caches()
        gc.collect()


@pytest.mark.parametrize("framework", ["torch", "jax", "flax"])
def test_model_fit_predict_learns_with_native_optimizer_and_reuses_state(framework, native):
    torch, jax = native
    if framework == "flax":
        pytest.importorskip("flax")
    rng = np.random.default_rng(7)
    x = rng.normal(size=(16, 2)).astype(np.float32) * 0.3
    y = 0.3 * x[:, 0] - 0.2 * x[:, 1] + 0.1
    model = oq.Model(
        hidden_features=4,
        depth=1,
        framework=framework,
        backend="torch" if framework == "torch" else "jax",
        lr=0.03,
    )
    if model.fit(x, y, batch_size=16) is not model:
        pytest.fail("Unexpected result.")
    first = model.history[0]["loss"]
    trainer = model.trainer
    model.fit(x, y, epochs=12, batch_size=16, microbatch_size=8)
    if not (model.trainer is trainer and trainer.updates == 13):
        pytest.fail("Unexpected result.")
    if not (model.history[-1]["loss"] < first * 0.65):
        pytest.fail("Unexpected result.")
    prediction = model.predict(x, batch_size=3)
    if not (isinstance(prediction, np.ndarray) and prediction.shape == (16,)):
        pytest.fail("Unexpected result.")
    if not arrays_close(prediction, model.predict(x), rtol=1e-5, atol=1e-6):
        pytest.fail("Numerical results differ.")
    if framework == "torch":
        if not (isinstance(model.module, torch.nn.Module)):
            pytest.fail("Unexpected result.")
        if not (model.trainer.optimizer.state):
            pytest.fail("Unexpected result.")
    else:
        if not (model.trainer.parameters):
            pytest.fail("Unexpected result.")
        if framework == "flax":
            if not arrays_close(
                model.module.apply({"params": trainer.parameters}, jax.numpy.asarray(x))[..., 0],
                prediction,
                atol=1e-6,
            ):
                pytest.fail("Numerical results differ.")




@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_model_prediction_batches_can_stay_on_the_native_device(framework, native):
    torch, jax = native
    model = oq.Model(
        task="classification", framework=framework, backend=framework, depth=1, hidden_features=4
    )
    inputs = np.array([[0.1, 0.2], [0.3, -0.1], [-0.1, 0.1]], dtype="float32")
    model.fit(inputs, [0, 1, 0], batch_size=3)
    raw = model.predict_proba(inputs, batch_size=2, as_numpy=False)
    if framework == "torch":
        if not (
            isinstance(raw, torch.Tensor) and raw.device == next(model.module.parameters()).device
        ):
            pytest.fail("Unexpected result.")
    else:
        parameter = next(iter(model.trainer.parameters.values()))
        if not (
            isinstance(raw, jax.Array) and raw.sharding.device_set == parameter.sharding.device_set
        ):
            pytest.fail("Unexpected result.")
    if not arrays_close(
        np.asarray(raw.cpu() if framework == "torch" else raw),
        model.predict_proba(inputs),
        atol=2e-6,
    ):
        pytest.fail("Numerical results differ.")
    batches = list(model.iter_predict(inputs, batch_size=2, as_numpy=False))
    if [batch.shape for batch in batches] != [(2,), (1,)]:
        pytest.fail("Unexpected result.")
    if type(model.predict(inputs[0], as_numpy=False)) is not type(batches[0]):
        pytest.fail("Unexpected result.")


def test_model_validates_labels_shapes_and_prefit_predictions():
    with pytest.raises(oq.ValidationError):
        oq.Model(task="unknown")
    with pytest.raises(oq.ValidationError):
        oq.Model().predict([[0, 1]])
    with pytest.raises(oq.ValidationError):
        oq.Model(task="forecast").predict_quantiles([[0, 1]])
    with pytest.raises(oq.ValidationError):
        oq.Model().fit([[0, 1]], [float("nan")])
    with pytest.raises(oq.ValidationError):
        oq.Model(task="classification").fit([[0, 1]], [0.5])
    with pytest.raises(oq.ValidationError):
        oq.Model(task="classification").fit([[0, 1]], [-1])






