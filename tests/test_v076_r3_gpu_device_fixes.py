"""Regression tests for Round-3 GPU _device_ops & JAXNativeBackend fixes."""

from unittest.mock import patch

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit
from openqml.ir.observables import PauliString
from openqml.ir.parameters import Parameter
from openqml.runtime.backends import ExecutionOptions
from openqml.sim import _device_ops as device_ops

# ---------------------------------------------------------------------------
# Fix 1: PauliExpectation.backward with empty Pauli word list
# ---------------------------------------------------------------------------


def test_pauli_expectation_backward_empty_words():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.4")

    def fake_launch_pauli(state, words, weight=None):
        return state.real.new_zeros(state.shape[:-1] + (len(words),))

    device_ops._differentiable_pauli.cache_clear()
    try:
        with patch("openqml.sim._triton_kernels.launch_pauli_group", side_effect=fake_launch_pauli):
            PauliExp = device_ops._differentiable_pauli()

            for empty_words in ((), []):
                psi = torch.tensor(
                    [[1.0 + 0j, 0.0 + 0j], [0.0 + 0j, 1.0 + 0j]],
                    dtype=torch.complex128,
                    requires_grad=True,
                )
                out = PauliExp.apply(psi, empty_words)
                assert out.shape == (2, 0)
                out.sum().backward()
                assert isinstance(psi.grad, torch.Tensor)
                assert psi.grad.shape == psi.shape
                assert psi.grad.dtype == psi.dtype
                assert torch.equal(psi.grad, torch.zeros_like(psi))

            # Higher-order gradient (create_graph=True) with empty words
            psi2 = torch.tensor([1.0 + 0j, 0.0 + 0j], dtype=torch.complex128, requires_grad=True)
            out2 = PauliExp.apply(psi2, ())
            (g1,) = torch.autograd.grad(out2.sum(), (psi2,), create_graph=True)
            assert isinstance(g1, torch.Tensor)
            assert g1.shape == psi2.shape
            assert torch.equal(g1, torch.zeros_like(psi2))
    finally:
        device_ops._differentiable_pauli.cache_clear()


# ---------------------------------------------------------------------------
# Fix 2: Diagonal.backward with 0-column angles (empty values)
# ---------------------------------------------------------------------------


def test_diagonal_backward_empty_angles():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.4")

    def fake_launch_diag(state, angles, terms, **kwargs):
        return state.clone(), None

    device_ops._differentiable_diagonal.cache_clear()
    try:
        with patch("openqml.sim._triton_phase.launch_diagonal", side_effect=fake_launch_diag):
            Diag = device_ops._differentiable_diagonal()

            # Unbatched state (2,), 0-column angles (0,), constant term (index = -1)
            psi = torch.tensor([1.0 + 0j, 0.5 + 0j], dtype=torch.complex128, requires_grad=True)
            angles = torch.empty((0,), dtype=torch.float64, requires_grad=True)
            terms = ((1, 0, 0, -1, -1.0, 0.0),)
            out = Diag.apply(psi, angles, terms)
            out.real.sum().backward()
            assert angles.grad is not None
            assert angles.grad.shape == (0,)
            assert angles.grad.dtype == angles.dtype
            assert psi.grad is not None and psi.grad.shape == psi.shape

            # Batched state (3, 4), 0-column angles (3, 0), empty terms
            psi_b = torch.randn(3, 4, dtype=torch.complex128, requires_grad=True)
            angles_b = torch.empty((3, 0), dtype=torch.float64, requires_grad=True)
            out_b = Diag.apply(psi_b, angles_b, ())
            out_b.real.sum().backward()
            assert angles_b.grad is not None
            assert angles_b.grad.shape == (3, 0)
            assert angles_b.grad.dtype == angles_b.dtype
            assert psi_b.grad is not None and psi_b.grad.shape == psi_b.shape
    finally:
        device_ops._differentiable_diagonal.cache_clear()


# ---------------------------------------------------------------------------
# Fix 3: apply_device_kraus_1q rejects empty kraus_ops with ValueError
# ---------------------------------------------------------------------------


def test_apply_device_kraus_1q_empty_kraus_ops():
    torch = pytest.importorskip("torch")

    rho_torch = torch.eye(2, dtype=torch.complex128)
    for empty_ops in ([], (), torch.empty((0, 2, 2), dtype=torch.complex128)):
        with pytest.raises(ValueError):
            device_ops.apply_device_kraus_1q(rho_torch, empty_ops, 0, 1)

    rho_np = np.eye(2, dtype=np.complex128)
    for empty_ops in ([], (), np.empty((0, 2, 2), dtype=np.complex128)):
        with pytest.raises(ValueError):
            device_ops.apply_device_kraus_1q(rho_np, empty_ops, 0, 1)

    # Non-empty valid Kraus op still works on both Torch and NumPy
    eye_k = [np.eye(2, dtype=np.complex128)]
    out_t = device_ops.apply_device_kraus_1q(rho_torch.clone(), eye_k, 0, 1)
    assert torch.allclose(out_t, rho_torch)
    out_n = device_ops.apply_device_kraus_1q(rho_np.copy(), eye_k, 0, 1)
    np.testing.assert_allclose(out_n, rho_np)


# ---------------------------------------------------------------------------
# Fix 4: JAXNativeBackend.admit rejects unbound parameterized circuits
# ---------------------------------------------------------------------------


def test_jax_native_backend_admit_rejects_unbound_circuits():
    pytest.importorskip("jax")
    from openqml.qml.interfaces._jax_backend import JAXNativeBackend
    from openqml.sim.dense import expectation

    be = JAXNativeBackend()
    opts = ExecutionOptions(max_qubits=8, max_memory_mb=256)
    obs = [PauliString("ZI"), PauliString("XX")]

    # Unbound parameterized circuit rejected identically in admit() and expectations_batch()
    theta = Parameter("theta")
    cp = Circuit(2).rx(theta, 0).cx(0, 1)
    with pytest.raises(
        ValidationError, match="JAX backend execution requires fully bound circuits."
    ):
        be.admit("expectations", [cp], obs, options=opts)
    assert len(be._admitted) == 0

    with pytest.raises(
        ValidationError, match="JAX backend execution requires fully bound circuits."
    ):
        be.expectations_batch([cp], obs, options=opts)

    # Bound circuits are admitted and evaluated accurately with empty weight parameters
    c1 = Circuit(2).h(0).cx(0, 1)
    c2 = cp.bind({"theta": 0.6})
    be.admit("expectations", [c1, c2], obs, options=opts)
    assert len(be._admitted) == 2
    for layer in be._admitted.values():
        assert layer.weight_parameters == ()

    res = be.expectations_batch([c1, c2], obs, options=opts)
    assert res.shape == (2, 2)
    for i, ci in enumerate((c1, c2)):
        for j, o in enumerate(obs):
            np.testing.assert_allclose(res[i, j], expectation(ci, o), atol=1e-5)
