"""Quantum AI circuit angles, checkpoints and framework gradients share one order."""

import numpy as np
import pytest

import openqml as oq
from openqml import quantum_ai as qai


@pytest.mark.parametrize("n", [1, 3])
def test_quantum_ai_angles_survive_checkpoint_and_freezing(n):
    angles = np.random.default_rng(7).normal(size=(2, n, 3))
    spec = oq.hardware_efficient_layer_spec(n, layers=2)
    checkpoint = oq.LayerCheckpoint(spec, angles.ravel())
    restored = oq.LayerCheckpoint.from_json(checkpoint.to_json())
    assert restored.spec.observables == tuple(oq.SparsePauliString(n, {q: "Z"}) for q in range(n))
    assert restored.spec.weight_parameters == spec.circuit.parameters
    expected = qai.apply_hardware_efficient_to_state(qai.zero_state(n), angles, n)
    np.testing.assert_allclose(oq.statevector(restored.freeze().spec.circuit), expected, atol=1e-13)
    np.testing.assert_allclose(
        oq.statevector(qai.export_to_openqml_circuit(angles, n)), expected, atol=1e-13
    )


def test_quantum_ai_custom_outputs_and_construction_limits():
    assert oq.hardware_efficient_layer_spec is qai.hardware_efficient_layer_spec
    outputs = (oq.PauliString("YX"),)
    spec = oq.hardware_efficient_layer_spec(
        2, input_layers=1, observables=outputs, max_operations=8
    )
    assert not spec.weight_parameters and len(spec.input_parameters) == 6
    assert spec.observables == outputs
    with pytest.raises(oq.ResourceError):
        oq.hardware_efficient_layer_spec(10**30)
    with pytest.raises(oq.ValidationError):
        oq.hardware_efficient_layer_spec(2, input_layers=2)


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_quantum_ai_framework_gradients_match_native_adjoint(framework):
    spec = oq.hardware_efficient_layer_spec(2, layers=2, input_layers=1)
    angles = np.linspace(0.2, 1.4, 12)
    features = angles[:6]
    checkpoint = oq.LayerCheckpoint(spec, angles[6:])
    bindings = dict(zip(spec.circuit.parameters, angles, strict=True))
    expected = oq.expectations(spec.circuit, spec.observables, bindings)
    gradient = oq.adjoint_vjp(spec.circuit, spec.observables, bindings, [[1, 1]])[0]
    if framework == "torch":
        torch = pytest.importorskip("torch")
        from openqml.interfaces.torch import QuantumLayer

        layer = QuantumLayer.from_checkpoint(checkpoint, device="cpu")
        x = torch.tensor(features, requires_grad=True)
        y = layer(x)
        dx, dw = torch.autograd.grad(y.sum(), (x, layer.weights))
        y = y.detach().numpy()
    else:
        jax = pytest.importorskip("jax")
        from openqml.interfaces.jax import QuantumLayer

        with oq.jax.enable_x64():
            layer, weights = QuantumLayer.from_checkpoint(checkpoint)
            y = jax.jit(layer)(weights, features)
            dw, dx = jax.grad(lambda w, x: layer(w, x).sum(), argnums=(0, 1))(weights, features)
    np.testing.assert_allclose(y, expected, atol=1e-12)
    np.testing.assert_allclose(np.concatenate((dx, dw)), gradient, atol=1e-12)
