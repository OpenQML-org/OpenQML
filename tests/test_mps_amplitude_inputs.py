"""Check feature coverage and complex quantum state preparation through MPS APIs."""

import numpy as np
import pytest

import openqml as oq


def test_amplitude_encoder_normalizes_pads_and_reports_schmidt_loss():
    values = np.array([1.0, 2j, -3.0])
    state = oq.mps_encode_amplitudes(values, num_qubits=4, max_bond_dimension=2)
    target = np.r_[values / np.linalg.norm(values), np.zeros(13)]
    np.testing.assert_allclose(state.to_dense(), target, atol=2e-15)
    np.testing.assert_allclose(state.truncation_error, 0)
    bell = oq.mps_encode_amplitudes([1, 0, 0, 1j], max_bond_dimension=1)
    np.testing.assert_allclose([bell.norm(), bell.truncation_error], [1, np.sqrt(0.5)])
    with pytest.raises(oq.ResourceError, match="budget"):
        oq.mps_encode_amplitudes(np.ones(4096), max_memory_mb=0.001)


def test_prepared_mps_evolves_on_wide_register_in_original_wire_order():
    width = 128
    state = oq.mps_encode_amplitudes([1, 0, 0, 1j], num_qubits=width, max_bond_dimension=2)
    circuit = oq.Circuit(width).z(width - 1)
    readout = oq.sim.MPSBackend(layout="auto").readout(
        circuit,
        [
            oq.SparsePauliString(width, {width - 2: "X", width - 1: "Y"}),
            oq.PauliString("Z" + "I" * (width - 1)),
        ],
        initial_state=state,
    )
    np.testing.assert_allclose(readout.values, [-1.0, 1.0], atol=1e-14)
    np.testing.assert_allclose(readout.trace_distance_bound, 0)


def test_brickwall_reuploads_every_feature_without_new_weight_parameters():
    width, inputs, depth = 20, 47, 3
    circuit, names, weights = oq.build_mps_brickwall_circuit(width, depth, inputs)
    once, once_names, once_weights = oq.build_mps_brickwall_circuit(
        width, depth, inputs, reupload=False
    )
    if once_names != names or once_weights != weights:
        pytest.fail("Reuploading should reuse the input names and existing variational weights.")
    for current, repetitions in ((circuit, depth), (once, 1)):
        counts = {name: 0 for name in names}
        for op in current.operations:
            if len(op.qubits) == 2 and abs(op.qubits[0] - op.qubits[1]) != 1:
                pytest.fail("The feature map must preserve nearest-neighbor connectivity.")
            for param in op.params:
                for name in param.parameters:
                    if name in counts:
                        counts[name] += 1
        if any(count != repetitions for count in counts.values()):
            pytest.fail("A feature was skipped or reuploaded the wrong number of times.")


def test_wide_dropin_layer_torch_forward_and_backward():
    torch = pytest.importorskip("torch")
    layer = oq.HybridLinear(3, 2, n_qubits=18, n_layers=2, seed=58)
    sample = np.array([[0.13, 0.3, -0.6], [-0.2, 0.6, 0.4]])
    inputs = torch.tensor(sample, dtype=torch.float64, requires_grad=True)
    result = layer.to_torch(dtype=torch.float64)(inputs)
    np.testing.assert_allclose(result.detach().numpy(), layer(sample), atol=1e-10, rtol=1e-10)
    result.sum().backward()
    if inputs.grad is None or not torch.isfinite(inputs.grad).all():
        pytest.fail("Input gradients failed through the wide MPS-backed hybrid layer.")


def test_wide_dropin_layer_jax_forward_and_backward():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    layer = oq.HybridLinear(3, 2, n_qubits=18, n_layers=2, seed=58)
    sample = jnp.array([[0.13, 0.3, -0.6], [-0.2, 0.6, 0.4]])
    params, apply = layer.as_jax()
    result = apply(params, sample)
    np.testing.assert_allclose(result, layer(np.asarray(sample)), atol=2e-6, rtol=2e-6)
    gradient = jax.jit(jax.grad(lambda x: apply(params, x).sum()))(sample)
    if not np.isfinite(gradient).all():
        pytest.fail("Input gradients failed through the jitted wide MPS-backed hybrid layer.")
