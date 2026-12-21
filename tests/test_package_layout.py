"""Canonical package ownership and compatibility imports share one implementation."""

import importlib
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

import openqml as oq


def test_quickstart_runs_classification_and_finance_without_torch(monkeypatch, capsys, tmp_path):
    from tests._example_inputs import example_args

    monkeypatch.setitem(sys.modules, "torch", None)
    example = Path(__file__).resolve().parents[1] / "examples" / "ten_minute_quickstart.py"
    monkeypatch.setattr(sys, "argv", [str(example), *example_args(example.name, tmp_path)])
    runpy.run_path(str(example), run_name="__main__")
    output = capsys.readouterr().out
    assert "QuantumClassifier test accuracy" in output
    assert "QuantAlphaSignal out-of-sample IC" in output


def test_retired_modules_and_exports_stay_out_of_the_public_namespace():
    modules = """rl rl_training quantum_tree adaptive_mps truncated_mps tensor_contraction
        tensor_train distributed_tensor mps network_attention network_graph network_operators
        network_training""".split()
    if not (set(modules).isdisjoint(dir(oq))):
        pytest.fail("Unexpected result.")
    if any(importlib.util.find_spec(f"openqml.{name}") for name in modules):
        pytest.fail("Unexpected result.")
    exports = """PPOConfig ppo_loss sac_loss ActorCriticOutput TensorNetworkPlan
        DistributedTensorPlan Interconnect QuantumTreePlan TensorTrainMatrix TensorTrainPlan
        MPSBackend AdaptiveMPSBackend TruncatedMPSBackend""".split()
    if not (set(exports).isdisjoint(oq.__all__)):
        pytest.fail("Unexpected result.")
    for name in exports:
        with pytest.raises(AttributeError, match=name):
            getattr(oq, name)


def test_namespaces_expose_the_same_public_objects():
    if oq.ir.Circuit is not oq.Circuit:
        pytest.fail("Unexpected result.")
    if oq.ir.Parameter is not oq.Parameter:
        pytest.fail("Unexpected result.")
    if oq.ir.PauliString is not oq.PauliString:
        pytest.fail("Unexpected result.")
    if oq.sim.statevector is not oq.statevector:
        pytest.fail("Unexpected result.")
    if oq.sim.compile_circuit is not oq.compile_circuit:
        pytest.fail("Unexpected result.")
    if oq.autodiff.compile_compute is not oq.compile_compute:
        pytest.fail("Unexpected result.")
    if oq.qml.Model is not oq.Model:
        pytest.fail("Unexpected result.")
    if oq.interop.convert is not oq.convert:
        pytest.fail("Unexpected result.")
    if oq.interop.compile_program is not oq.compile_program:
        pytest.fail("Unexpected result.")
    if oq.interop.compile_verified is not oq.compile_verified:
        pytest.fail("Unexpected result.")
    if oq.interop.prove_equivalence is not oq.prove_equivalence:
        pytest.fail("Unexpected result.")
    for group in ("ir", "sim", "compute", "runtime", "autodiff", "qml", "interop", "finance"):
        if importlib.util.find_spec("openqml." + group).submodule_search_locations is None:
            pytest.fail("Unexpected result.")


def test_parallel_legacy_and_canonical_imports_preserve_module_and_class_identity():
    code = """
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import sys
import openqml
pairs = [
    ("openqml.simulator", "openqml.sim.dense"),
    ("openqml.gradients", "openqml.autodiff.gradients"),
    ("openqml.adapters.qiskit", "openqml.interop.adapters.qiskit"),
]
if any(old in sys.modules for old, new in pairs):
    raise RuntimeError("Unexpected result.")
with ThreadPoolExecutor(8) as pool:
    list(pool.map(import_module, [name for pair in pairs for name in pair] * 4))
for old, new in pairs:
    if import_module(old) is not import_module(new):
        raise RuntimeError("Unexpected result.")
if import_module("openqml.models").Model is not openqml.Model:
    raise RuntimeError("Unexpected result.")
if {"torch", "jax", "qiskit", "cirq", "pennylane"}.intersection(sys.modules):
    raise RuntimeError("Unexpected result.")
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


def test_namespace_configuration_and_monkeypatches_have_one_owner(monkeypatch):
    import openqml.compute as compute
    from openqml.compute import kernel
    from openqml.ir import core

    original = core._validate_operation
    with monkeypatch.context() as patch:
        patch.setattr(oq.ir, "_validate_operation", lambda *args: original(*args))
        if oq.ir._validate_operation is not core._validate_operation:
            pytest.fail("Unexpected result.")
        oq.Circuit(1).x(0)
    if core._validate_operation is not original:
        pytest.fail("Unexpected result.")
    previous = compute._KERNEL
    with monkeypatch.context() as patch:
        replacement = oq.ComputeKernel()
        patch.setattr(kernel, "_KERNEL", replacement)
        if not (compute._KERNEL is compute.get_compute_kernel() is replacement):
            pytest.fail("Unexpected result.")
    if compute._KERNEL is not previous:
        pytest.fail("Unexpected result.")
