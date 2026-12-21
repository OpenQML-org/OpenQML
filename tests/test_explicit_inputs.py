"""Input-driven configuration and memory-based admission across public APIs."""

import json

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ResourceError, ValidationError
from openqml.finance.dropin import QuantAlphaSignal
from openqml.interop.hybrid_bridge import UniversalHybridBridge
from openqml.interop.qldpc import BivariateBicycleCode
from openqml.interop.transpile import BackendTarget
from openqml.qml.kernels import BuresWassersteinOTLayer
from openqml.quantumai.dqi_diffusion import DQIDirectCollapseSolver


def test_legacy_answer_metadata_is_discarded(tmp_path):
    model = oq.NativeQuantumStateAI(
        oq.NativeQuantumAIConfig(num_qubits=5, born_order=2, encoding_layers=2)
    )
    x = chr(0x3A3)
    with pytest.raises(ValidationError, match="no trained"):
        model.ask(x)
    label = str(ord(x))
    model.train_step(x, label, learning_rate=0.25, repulsion_scale=0.5)
    source = model.save_quantum_weights(tmp_path / "state")
    with np.load(source, allow_pickle=False) as data:
        arrays = dict(data)
    meta = json.loads(str(arrays["__meta__"].item()))
    assert set(meta["weights"][0]) == {"num_sites", "label"}
    meta["weights"][0]["response"] = x * 7
    arrays["__meta__"] = np.array(json.dumps(meta))
    np.savez(source, **arrays)
    loaded = oq.NativeQuantumStateAI.load_quantum_weights(source)
    prediction = loaded.ask(x)
    assert prediction.predicted_label == label
    assert not hasattr(prediction, "response")
    with np.load(loaded.save_quantum_weights(tmp_path / "export")) as data:
        assert "response" not in str(data["__meta__"].item())


def test_layer_dimensions_follow_features_or_explicit_shape():
    for n in (1, 3, 17, 301):
        width = n.bit_length()
        expected = width, max(1, (width - 1).bit_length())
        assert oq.suggest_config(n, 4).circuit_shape == expected
        assert oq.QuantumLinear(n, 4).summary().circuit_shape == expected
        assert oq.QuantumResidualBlock(n).summary().circuit_shape == expected
    assert oq.QuantumLinear(17, 4, circuit_shape=(7, 2)).circuit_shape == (7, 2)
    for bad in (False, (0, 1), (1, True), "medium"):
        with pytest.raises(ValidationError):
            oq.QuantumLinear(17, 4, circuit_shape=bad)
    with pytest.raises(TypeError):
        oq.QuantumLinear(17, 4, capacity="small")


def test_signal_inference_and_torch_parity():
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(41).normal(size=(9, 4))
    model = QuantAlphaSignal(epochs=1, seed=14, lr=0.05)
    assert model.resolved_shape_ is None
    model.fit(x, x[:, 1] - x[:, 0])
    assert model.resolved_shape_ == (3, 2)
    module = model.to_torch(n_features=x.shape[1], dtype=torch.float64)
    actual = module(torch.as_tensor(x)).detach().numpy().reshape(-1)
    np.testing.assert_allclose(actual, model.predict(x), atol=1e-7)


def test_hardware_and_codes_need_explicit_inputs():
    with pytest.raises(TypeError):
        BackendTarget.line(5)
    for method in ("ibm_heron", "ionq_forte", "google_willow"):
        assert not hasattr(BackendTarget, method)
    assert not hasattr(BivariateBicycleCode, "from_preset")
    solver = DQIDirectCollapseSolver(np.eye(2, 200), np.ones(2), ell=1, max_memory_mb=1)
    with pytest.raises(ResourceError, match="memory"):
        solver.prepare_interference_state()


def test_verification_and_fisher_use_active_register():
    c = oq.Circuit(12)
    for q in range(c.num_qubits):
        c = c.h(q)
    assert oq.QuantumJITCompiler().compile(c).report.fidelity_verified
    c = oq.Circuit(35).ry(oq.Parameter("x"), 34)
    report = UniversalHybridBridge(c, backend="mps", max_memory_mb=1).quantum_fisher_report([0.7])
    np.testing.assert_allclose(report["cfim"], [[1.0]], atol=1e-6)


def test_barycenter_trace_constraint_is_explicit():
    ops = [np.diag(row) for row in np.eye(2)]
    layer = BuresWassersteinOTLayer()
    np.testing.assert_allclose(layer.barycenter(ops), np.eye(2) / 4, atol=1e-7)
    np.testing.assert_allclose(layer.barycenter(ops, preserve_trace=True), np.eye(2) / 2, atol=1e-7)


def test_roundtrip_checks_process_instead_of_zero_input_only():
    from openqml.interop.qasm_roundtrip import (
        canonicalize_circuit,
        verify_cross_framework_roundtrip,
    )
    from openqml.interop.universal_ir import UniversalConverter

    source = oq.Circuit(200)
    for i in range(0, 200, 2):
        source = source.cx(i, i + 1)
    other = source.z(199)
    checked, fidelity, passed = UniversalConverter()._verify_roundtrip(source, other, "openqml")
    assert checked and fidelity == pytest.approx(0.0, abs=1e-12) and not passed
    basis = ("rz", "sx", "x", "cx")
    symbolic = oq.Circuit(1).rz(oq.Parameter("phase"), 0)
    assert canonicalize_circuit(symbolic, basis=basis).process_fidelity is None
    with pytest.raises(ValidationError, match="Bind"):
        verify_cross_framework_roundtrip(symbolic, basis=basis)
    report = verify_cross_framework_roundtrip(source.h(0), basis=basis, dialects=("openqml",))
    assert report.is_equivalent and report.process_fidelity == pytest.approx(1)
