"""A lightweight core and optional integrations share one lazy namespace."""

import importlib
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

import openqml as oq


def test_package_version_matches_the_installed_distribution():
    if oq.__version__ != version("openqml"):
        pytest.fail("Unexpected result.")


def test_package_namespace_star_exports_are_public():
    for name in ("compute", "ir", "runtime"):
        module = importlib.import_module(f"openqml.{name}")
        if not ({"sys", "np", "dataclass", "ThreadPoolExecutor"}.isdisjoint(module.__all__)):
            pytest.fail("Unexpected result.")
        if not (all(hasattr(module, export) for export in module.__all__)):
            pytest.fail("Unexpected result.")


def test_core_import_and_discovery_do_not_eagerly_load_integrations():
    code = """
import importlib.abc
import sys

names = {
    "torch", "jax", "flax", "qiskit", "pennylane", "cirq", "qiskit_aer",
    "openqasm3", "optax", "sympy"
}

class BlockFrameworks(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in names:
            raise ModuleNotFoundError(f"Blocked integration: {fullname}")

sys.meta_path.insert(0, BlockFrameworks())
import openqml as oq

if names.intersection(sys.modules):
    raise RuntimeError("Unexpected result.")
if not (names.issubset(dir(oq))):
    raise RuntimeError("Unexpected result.")
if names.intersection(oq.__dict__):
    raise RuntimeError("Unexpected result.")
core = {}
exec("from openqml import *", core)
if core["Circuit"] is not oq.Circuit:
    raise RuntimeError("Unexpected result.")
if names.intersection(core):
    raise RuntimeError("Unexpected result.")
circuit = oq.Circuit(1).h(0)
if not (abs(oq.expectation(circuit, oq.PauliString("Z"))) < 1e-12):
    raise RuntimeError("Unexpected result.")
for name in names:
    try:
        getattr(oq, name)
    except oq.MissingDependencyError as error:
        if 'python -m pip install "openqml[' not in str(error):
            raise RuntimeError("Unexpected result.")
    else:
        raise RuntimeError(f"Missing dependency did not fail: {name}")
    if name in oq.__dict__:
        raise RuntimeError("Unexpected result.")
try:
    oq.not_a_public_api
except AttributeError as error:
    if "not_a_public_api" not in str(error):
        raise RuntimeError("Unexpected result.")
else:
    raise RuntimeError("Unknown attribute did not fail")
"""
    source = str(Path(oq.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((source, os.environ.get("PYTHONPATH", "")))}
    subprocess.run(
        [sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True
    )


@pytest.mark.parametrize("framework", ["torch", "jax", "flax"])
def test_root_namespace_reuses_the_canonical_framework_module(framework):
    pytest.importorskip(framework)
    namespace = getattr(oq, framework)
    original = importlib.import_module(f"openqml.interfaces.{framework}")
    if namespace is not original:
        pytest.fail("Unexpected result.")
    if not (callable(namespace.QuantumLayer) and callable(namespace.HybridNetwork)):
        pytest.fail("Unexpected result.")
    retired = {
        "PPOTrainer",
        "QuantumActorCritic",
        "QuantumSurrogate",
        "TreeQuantumLayer",
        "TensorNetworkAdapter",
        "TensorTrainLinear",
    }
    if not (retired.isdisjoint(vars(namespace))):
        pytest.fail("Unexpected result.")
    if getattr(oq, framework) is not namespace:
        pytest.fail("Unexpected result.")


def test_core_dependencies_and_framework_extras():
    from importlib.metadata import requires

    from packaging.requirements import Requirement

    requirements = [Requirement(value) for value in requires("openqml")]
    base = {r.name: r for r in requirements if r.marker is None or r.marker.evaluate({"extra": ""})}
    expected = {
        "numpy": "numpy",
        "torch": "torch",
        "jax": "jax",
        "flax": "flax",
        "optax": "optax",
        "qiskit": "qiskit",
        "qiskit-aer": "qiskit_aer",
        "pennylane": "pennylane",
        "cirq-core": "cirq",
        "openqasm3": "openqasm3",
        "sympy": "sympy",
    }
    assert set(base) == {"numpy", "scipy", "packaging", "psutil"}
    assert base["scipy"].specifier.contains("1.10")
    assert not base["scipy"].specifier.contains("1.9.3")
    assert [r for r in requirements if r.name == "scipy"] == [base["scipy"]]
    full = {
        r.name: r for r in requirements if r.marker is None or r.marker.evaluate({"extra": "all"})
    }
    if not (expected.keys() <= full.keys()):
        pytest.fail("Unexpected result.")
    if "qasm3-import" not in full["qiskit"].extras:
        pytest.fail("Unexpected result.")
    if "parser" not in full["openqasm3"].extras:
        pytest.fail("Unexpected result.")
    if not (all(r.name != "openqml" for r in requirements)):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "name", ["numpy", "optax", "qiskit", "pennylane", "cirq", "qiskit_aer", "openqasm3", "sympy"]
)
def test_sdk_namespaces_preserve_canonical_module_identity(name):
    native = pytest.importorskip(name)
    if getattr(oq, name) is not native:
        pytest.fail("Unexpected result.")


def test_framework_facades_preserve_native_apis_and_quantum_layers():
    for name in ("torch", "jax", "flax"):
        pytest.importorskip(name)
    if oq.torch.nn is not importlib.import_module("torch.nn"):
        pytest.fail("Unexpected result.")
    if oq.torch.optim is not importlib.import_module("torch.optim"):
        pytest.fail("Unexpected result.")
    if oq.torch.randn is not importlib.import_module("torch").randn:
        pytest.fail("Unexpected result.")
    if oq.torch.real is not importlib.import_module("torch").real:
        pytest.fail("Unexpected result.")
    if oq.jax.grad is not importlib.import_module("jax").grad:
        pytest.fail("Unexpected result.")
    if oq.jax.numpy is not importlib.import_module("jax.numpy"):
        pytest.fail("Unexpected result.")
    if oq.flax.linen is not importlib.import_module("flax.linen"):
        pytest.fail("Unexpected result.")
    if not ("randn" in dir(oq.torch) and "grad" in dir(oq.jax) and "linen" in dir(oq.flax)):
        pytest.fail("Unexpected result.")
    for name in ("torch", "jax", "flax"):
        if "QuantumLayer" not in dir(getattr(oq, name)):
            pytest.fail("Unexpected result.")


def test_single_import_supports_jax_flax_and_optax_training():
    for name in ("jax", "flax", "optax"):
        pytest.importorskip(name)
    spec = oq.data_reuploading(2, depth=1)
    layer = oq.jax.QuantumLayer.from_spec(spec)
    inputs = oq.jax.numpy.asarray([[0.2, -0.3], [0.1, 0.4]])
    key = oq.jax.random.key(7)
    weights = layer.init(key)
    optimizer = oq.optax.adam(0.01)
    state = optimizer.init(weights)
    gradients = oq.jax.jit(oq.jax.grad(lambda w: oq.jax.numpy.square(layer(w, inputs)).mean()))(
        weights
    )
    updates, _ = optimizer.update(gradients, state, weights)
    updated = oq.optax.apply_updates(weights, updates)
    if not (oq.numpy.isfinite(gradients).all() and not oq.numpy.array_equal(updated, weights)):
        pytest.fail("Unexpected result.")
    module = oq.flax.QuantumLayer.from_spec(spec)
    variables = module.init(key, inputs)
    if module.apply(variables, inputs).shape != (2, 2):
        pytest.fail("Unexpected result.")
