"""Regression tests for Round-3 v0.76.2 CPU & compute kernel fixes."""

from __future__ import annotations

import subprocess
import sys
import types

import numpy as np
import pytest

import openqml as oq
from openqml.compute.kernel import _torch_compiling
from openqml.density import _expectations_from_density
from openqml.runtime import backends as rt_backends
from openqml.simulator import _TensorOps


def _dense_pauli(word: str) -> np.ndarray:
    mats = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }
    out = np.ones((1, 1), dtype=np.complex128)
    for ch in word:
        out = np.kron(out, mats[ch])
    return out


class _PlainHWDevice:
    """Minimal registered device without an is_available() method."""

    def __init__(self, name: str, device_type: str = "QPU"):
        self.name = name
        self.capabilities = oq.BackendCapabilities(
            device_type=device_type,
            max_qubits=8,
            gates=frozenset({"h", "ry", "cx"}),
        )


def test_expectations_and_batch_tolerate_device_without_is_available(monkeypatch):
    """Plain Device instances without is_available() must not raise AttributeError."""
    plain_qpu = _PlainHWDevice("r3-plain-qpu", "QPU")
    plain_gpu = _PlainHWDevice("r3-plain-gpu", "GPU")
    monkeypatch.setitem(rt_backends._REGISTRY, plain_qpu.name, plain_qpu)
    monkeypatch.setitem(rt_backends._REGISTRY, plain_gpu.name, plain_gpu)

    x = oq.Parameter("x")
    circuit = oq.Circuit(1).ry(x, 0)
    obs = (oq.PauliString("Z"),)

    single = oq.expectations(circuit, obs, {"x": 0.4}, backend="auto")
    assert np.allclose(single, [np.cos(0.4)], atol=1e-12)

    batch = oq.expectations_batch(circuit, obs, [{"x": 0.0}, {"x": 0.4}], backend="auto")
    assert np.allclose(batch, [[1.0], [np.cos(0.4)]], atol=1e-12)


def test_torch_compiling_does_not_lazily_import_dynamo(monkeypatch):
    """_torch_compiling must return False without touching torch._dynamo when unloaded."""
    accessed = []

    class _LazyTorch(types.ModuleType):
        def __getattr__(self, name):
            accessed.append(name)
            raise AssertionError(f"Unexpected lazy attribute access on torch: {name}")

    fake_torch = _LazyTorch("torch")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "torch._dynamo", raising=False)

    assert _torch_compiling() is False
    assert accessed == []


def test_torch_compiling_checks_loaded_dynamo_module(monkeypatch):
    """When torch._dynamo is already in sys.modules, _torch_compiling queries it."""
    fake_dynamo = types.ModuleType("torch._dynamo")
    fake_dynamo.is_compiling = lambda: False
    monkeypatch.setitem(sys.modules, "torch._dynamo", fake_dynamo)
    assert _torch_compiling() is False

    fake_dynamo.is_compiling = lambda: True
    fake_ct = types.ModuleType("openqml.compute._torch")
    fake_ct._dynamo_tracing = lambda: True
    monkeypatch.setitem(sys.modules, "openqml.compute._torch", fake_ct)
    assert _torch_compiling() is True


def test_pure_numpy_path_never_imports_torch_dynamo():
    """Running pure-NumPy expectations in a clean interpreter must not load torch._dynamo."""
    code = (
        "import sys, openqml as oq\n"
        "c = oq.Circuit(2).h(0).cx(0, 1)\n"
        "val = oq.expectations(c, (oq.PauliString('ZZ'),), backend='numpy')\n"
        "assert 'torch._dynamo' not in sys.modules, 'torch._dynamo was imported'\n"
        "assert abs(float(val[0]) - 1.0) < 1e-12\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


@pytest.mark.parametrize(
    "observables",
    [
        (oq.PauliString("XY"),),
        (
            oq.PauliString("XY", -2),
            oq.Hamiltonian((oq.PauliString("XY", 3), oq.PauliString("ZZ"))),
            oq.PauliString("XY"),
        ),
    ],
)
def test_density_single_non_diagonal_word_delegates_to_single_pauli_expectation(
    monkeypatch, observables
):
    """Single unique non-diagonal Pauli word must delegate to _density_pauli_expectation."""
    import openqml.density as dm

    original = dm._density_pauli_expectation
    calls = []

    def counted(rho, word, *args):
        calls.append(word)
        return original(rho, word, *args)

    monkeypatch.setattr(dm, "_density_pauli_expectation", counted)

    psi = np.array([1.0, 1j, 0.3, -0.4j], dtype=np.complex128)
    rho = np.outer(psi, psi.conj())
    actual = _expectations_from_density(rho, observables, 2, _TensorOps())

    expected = []
    for obs in observables:
        terms = obs.terms if isinstance(obs, oq.Hamiltonian) else (obs,)
        mat = sum(t.coefficient * _dense_pauli(t.paulis) for t in terms)
        expected.append(np.trace(rho @ mat).real)
    assert np.allclose(actual, expected, atol=1e-12)
    assert calls == ["XY"]


def test_density_multiple_non_diagonal_words_match_reference():
    """Multiple unique non-diagonal Pauli words use batch path accurately alongside diagonals."""
    psi = np.array([0.6, 0.2j, -0.5 + 0.1j, 0.4 - 0.3j], dtype=np.complex128)
    rho = np.outer(psi, psi.conj())
    obs = (
        oq.PauliString("XY", 0.5),
        oq.PauliString("YX", -1.2),
        oq.PauliString("XX", 0.8),
        oq.PauliString("ZZ", 1.5),
    )
    actual = _expectations_from_density(rho, obs, 2, _TensorOps())
    expected = [np.trace(rho @ (o.coefficient * _dense_pauli(o.paulis))).real for o in obs]
    assert np.allclose(actual, expected, atol=1e-12)
