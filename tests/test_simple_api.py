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


def test_bare_import_and_classical_finance_do_not_load_engines():
    source = """
import sys
import openqml as oq
if {"numpy", "psutil", "packaging", "torch", "jax", "flax"} & set(sys.modules):
    raise RuntimeError("Unexpected result.")
if not (len([m for m in sys.modules if m.startswith("openqml")]) <= 4):
    raise RuntimeError("Unexpected result.")
if not ({"Model", "Circuit", "finance", "torch", "jax", "flax"} <= set(dir(oq))):
    raise RuntimeError("Unexpected result.")
r = oq.finance.allocate([[.01,-.02],[-.01,.03],[.02,.01]])
if not (abs(sum(r.weights)-1)<1e-10):
    raise RuntimeError("Unexpected result.")
p = oq.finance.price([0,10,25], probabilities=[.2,.5,.3], discount=.98)
if not (abs(p.value-12.25)<1e-12 and p.oracle_queries==0):
    raise RuntimeError("Unexpected result.")
engines={"torch","jax","flax","pandas","scipy","openqml.simulator","openqml.backends","openqml.amplitude",
         "openqml.sim.dense","openqml.runtime.backends","openqml.sim.amplitude"}
if engines & set(sys.modules):
    raise RuntimeError("Unexpected result.")
"""
    subprocess.run([sys.executable, "-c", source], check=True)


def test_lazy_reexports_preserve_symbol_identity_and_old_result_pickle_path():
    from openqml._exports import EXPORTS

    for name, (module, symbol) in EXPORTS.items():
        if getattr(oq, name) is not getattr(importlib.import_module(module, "openqml"), symbol):
            pytest.fail("Unexpected result.")
    if (
        pickle.loads(b"copenqml.finance.pricing\nPayoffEstimate\n.")
        is not oq.finance.PayoffEstimate
    ):
        pytest.fail("Unexpected result.")
    if oq.finance.PayoffEstimate is not oq.finance.pricing.PayoffEstimate:
        pytest.fail("Unexpected result.")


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


@pytest.mark.parametrize("framework", ["torch", "jax", "flax"])
def test_model_classification_and_forecast_contracts(framework, native):
    if framework == "flax":
        pytest.importorskip("flax")
    backend = "torch" if framework == "torch" else "jax"
    x = np.array([[-0.3, 0], [0.3, 0], [0, -0.3], [0, 0.3]], np.float32)
    model = oq.Model(
        task="classification", framework=framework, backend=backend, hidden_features=4, depth=1
    )
    model.fit(x, [0, 1, 0, 1], epochs=2)
    p = model.predict_proba(x)
    if not arrays_close(p.sum(-1), 1, atol=1e-6):
        pytest.fail("Numerical results differ.")
    if not arrays_equal(model.predict(x), p.argmax(-1)):
        pytest.fail("Numerical results differ.")
    if np.asarray(model.predict(x[0])).shape != ():
        pytest.fail("Unexpected result.")
    forecast = oq.Model(
        task="forecast", framework=framework, backend=backend, hidden_features=4, depth=1
    )
    inputs = np.broadcast_to(x[None], (2, 4, 2)).copy()
    target = np.full((2, 4, 2), 0.001, np.float32)
    forecast.fit(inputs, target)
    q = forecast.predict_quantiles(inputs)
    if not (q.shape == (2, 4, 2, 5) and np.all(q[..., 1:] >= q[..., :-1])):
        pytest.fail("Unexpected result.")
    if not arrays_equal(forecast.predict(inputs), q[..., 2]):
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


def test_certified_warm_face_bypasses_primal_iterations_and_falls_back(monkeypatch):
    f = oq.finance
    rng = np.random.default_rng(45)
    risk = f.factor_risk(rng.normal(size=(6, 8)) * 0.01)
    previous = np.ones(8) / 8
    mean = rng.normal(size=8) * 1e-4
    plan = f.AllocationPlan(turnover=0.1)
    initial = plan.solve(mean, risk, previous=previous, caps=0.6)
    expected = plan.solve(mean + 0.00001, risk, previous=previous, caps=0.6)
    original, calls = f.AllocationPlan._identify, []

    def identify(self, *args):
        calls.append(1)
        return original(self, *args)

    monkeypatch.setattr(f.AllocationPlan, "_identify", identify)
    actual = plan.solve(
        mean + 0.00001, risk, previous=previous, caps=0.6, warm_start=initial.weights
    )
    if calls:
        pytest.fail("Unexpected result.")
    if not arrays_close(actual.weights, expected.weights, atol=1e-12):
        pytest.fail("Numerical results differ.")
    bad = np.zeros(8)
    bad[0] = 1
    recovered = plan.solve(mean + 0.00001, risk, previous=previous, caps=0.6, warm_start=bad)
    if not (calls):
        pytest.fail("Unexpected result.")
    if not arrays_close(recovered.weights, expected.weights, atol=1e-12):
        pytest.fail("Numerical results differ.")


def test_warm_solve_native_values_and_gradients_match_cold(native):
    torch, jax = native
    jnp = jax.numpy
    risk = oq.finance.factor_risk(np.random.default_rng(3).normal(size=(6, 5)) * 0.01)
    plan = oq.finance.AllocationPlan(turnover=0.1)
    previous, mean = np.ones(5) / 5, np.arange(5) * 0.0001
    warm = plan.solve(mean, risk, previous=previous).weights
    gradients = []
    for seed in (None, warm):
        mu = torch.tensor(mean, requires_grad=True)
        w = plan.solve(mu, risk, previous=previous, warm_start=seed).weights
        gradients.append(torch.autograd.grad(w.square().sum(), mu)[0].numpy())
    if not arrays_close(*gradients, atol=1e-10):
        pytest.fail("Numerical results differ.")

    def objective(mu, seed):
        w = plan.solve(mu, risk, previous=previous, warm_start=seed).weights
        return jnp.sum(w * w)

    cold = jax.jit(jax.grad(lambda mu: objective(mu, None)))(jnp.asarray(mean))
    hot = jax.jit(jax.grad(lambda mu: objective(mu, jnp.asarray(warm))))(jnp.asarray(mean))
    if not arrays_close(cold, hot, atol=2e-6):
        pytest.fail("Numerical results differ.")


def test_native_financial_shortcuts_share_low_level_results(native):
    torch, jax = native
    values = np.array([[0.01, -0.02], [-0.01, 0.03], [0.02, 0.01]])
    direct = oq.finance.allocate(values)
    risk = oq.finance.factor_risk(values)
    expected = oq.finance.AllocationPlan().solve(risk.mean, risk)
    if not arrays_equal(direct.weights, expected.weights):
        pytest.fail("Numerical results differ.")
    for xp in (torch, jax.numpy):
        p = xp.asarray([0.2, 0.5, 0.3])
        result = oq.finance.price([0, 10, 25], probabilities=p, discount=0.98)
        if not (
            float(result.value) == pytest.approx(12.25, abs=2e-6) and result.oracle_queries == 0
        ):
            pytest.fail("Unexpected result.")
    with pytest.raises(oq.ValidationError):
        oq.finance.allocate(values, risk=risk)
    with pytest.raises(oq.ValidationError):
        oq.finance.allocate(values, plan=oq.finance.AllocationPlan(), ridge=0.1)
