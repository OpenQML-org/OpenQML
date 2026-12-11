"""Regression tests for Round-4 GPU/ML interface fixes (mps_layer & unified_hybrid)."""

from unittest.mock import patch

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir import Circuit, Parameter
from openqml.ir.observables import z_observables
from openqml.qml.mps_layer import (
    RiemannianMPOLayer,
    build_mps_brickwall_circuit,
    jax_mps_hessian,
    jax_mps_hvp,
    jax_mps_layer,
)
from openqml.qml.unified_hybrid import (
    FlaxQuantumLayer,
    TorchQuantumLayer,
    UnifiedHybridLayer,
    jax_quantum_apply,
)

# ---------------------------------------------------------------------------
# Fix 1: jax_mps_hvp & jax_mps_hessian under jax.jit and jax.vmap
# ---------------------------------------------------------------------------


def test_jax_mps_hvp_and_hessian_jit_and_vmap():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    circuit, in_p, w_p = build_mps_brickwall_circuit(num_qubits=3, depth=1, input_dim=3)
    apply_vjp = jax_mps_layer(
        circuit,
        z_observables(3),
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=8,
    )
    x = jnp.array([[0.2, -0.3, 0.5]], dtype=jnp.float64)
    w = jnp.linspace(-0.3, 0.3, len(w_p), dtype=jnp.float64)
    v = jnp.ones_like(w) * 0.5
    v_zero = jnp.zeros_like(w)

    # Eager vs jit for HVP (non-zero and zero tangents)
    hvp_eager = jax_mps_hvp(apply_vjp, x, w, v)
    hvp_jit = jax.jit(lambda x_, w_, v_: jax_mps_hvp(apply_vjp, x_, w_, v_))(x, w, v)
    np.testing.assert_allclose(np.asarray(hvp_jit), np.asarray(hvp_eager), atol=1e-7)

    hvp_zero_jit = jax.jit(lambda x_, w_, v_: jax_mps_hvp(apply_vjp, x_, w_, v_))(x, w, v_zero)
    assert np.all(np.isfinite(np.asarray(hvp_zero_jit)))
    np.testing.assert_array_equal(np.asarray(hvp_zero_jit), np.zeros_like(np.asarray(w)))

    # vmap over tangents (including a zero tangent row) under jit
    vs = jnp.stack([v, v_zero, -v], axis=0)
    hvp_vmap_jit = jax.jit(jax.vmap(lambda v_: jax_mps_hvp(apply_vjp, x, w, v_)))(vs)
    assert hvp_vmap_jit.shape == (3, len(w_p))
    np.testing.assert_allclose(np.asarray(hvp_vmap_jit[0]), np.asarray(hvp_eager), atol=1e-7)
    np.testing.assert_array_equal(np.asarray(hvp_vmap_jit[1]), np.zeros_like(np.asarray(w)))
    np.testing.assert_allclose(np.asarray(hvp_vmap_jit[2]), -np.asarray(hvp_eager), atol=1e-7)

    # Eager vs jit for Hessian
    hess_eager = jax_mps_hessian(apply_vjp, x, w)
    hess_jit = jax.jit(lambda x_, w_: jax_mps_hessian(apply_vjp, x_, w_))(x, w)
    assert hess_jit.shape == (len(w_p), len(w_p))
    np.testing.assert_allclose(np.asarray(hess_jit), np.asarray(hess_eager), atol=1e-7)
    np.testing.assert_allclose(np.asarray(hess_jit), np.asarray(hess_jit).T, atol=1e-12)

    # vmap over weights for Hessian under jit
    ws = jnp.stack([w, w * 0.5], axis=0)
    hess_vmap = jax.jit(jax.vmap(lambda w_: jax_mps_hessian(apply_vjp, x, w_)))(ws)
    assert hess_vmap.shape == (2, len(w_p), len(w_p))
    np.testing.assert_allclose(np.asarray(hess_vmap[0]), np.asarray(hess_eager), atol=1e-7)

    # Shape mismatch still raises ValueError
    with pytest.raises(ValueError, match="weight_tangent shape"):
        jax_mps_hvp(apply_vjp, x, w, jnp.ones((len(w_p) + 1,), dtype=w.dtype))


# ---------------------------------------------------------------------------
# Fix 2: RiemannianMPOLayer.forward supports arbitrary leading batch dimensions
# ---------------------------------------------------------------------------


def test_riemannian_mpo_forward_arbitrary_batch_dims():
    rng = np.random.default_rng(7)
    w_dense = rng.normal(size=(8, 8))
    mpo = RiemannianMPOLayer.from_dense(w_dense, out_dims=(2, 2, 2), in_dims=(2, 2, 2), max_bond=2)
    w_recon = mpo.to_dense()

    for shape in ((8,), (4, 8), (2, 3, 8), (2, 1, 3, 8)):
        x = rng.normal(size=shape)
        y = mpo.forward(x)
        expected = x @ w_recon.T
        assert y.shape == shape[:-1] + (8,)
        np.testing.assert_allclose(y, expected, atol=1e-11)

    # Zero-sized leading batch axes preserve shape cleanly
    for empty_shape in ((0, 8), (2, 0, 8)):
        x_empty = np.zeros(empty_shape, dtype=np.float64)
        y_empty = mpo.forward(x_empty)
        assert y_empty.shape == empty_shape[:-1] + (8,)

    # Invalid trailing dim or 0D scalar rejected with ValueError
    with pytest.raises(ValueError, match="Expected input of shape"):
        mpo.forward(rng.normal(size=(2, 3, 7)))
    with pytest.raises(ValueError, match="Expected input of shape"):
        mpo.forward(np.asarray(1.0))


# ---------------------------------------------------------------------------
# Fix 3: TorchQuantumLayer supports num_inputs=0 while rejecting empty batches
# ---------------------------------------------------------------------------


def test_torch_quantum_layer_zero_inputs_parity_and_empty_batch_rejection():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    c = Circuit(2)
    w0, w1 = Parameter("w0"), Parameter("w1")
    c = c.ry(w0, 0).cx(0, 1).rx(w1, 1)
    uh = UnifiedHybridLayer(c, [], ["w0", "w1"], z_observables(2), seed=0)

    w_vals = np.array([0.1, 0.2], dtype=np.float64)
    np_out = uh.forward(np.zeros((3, 0), dtype=np.float64), weights=w_vals)
    jax_out = np.asarray(jax_quantum_apply(uh)(jnp.asarray(w_vals), jnp.zeros((3, 0))))

    tl = TorchQuantumLayer(uh, init_weights=w_vals, dtype=torch.float64)
    t_out_2d = tl(torch.zeros((3, 0), dtype=torch.float64))
    assert tuple(t_out_2d.shape) == (3, 2)
    np.testing.assert_allclose(t_out_2d.detach().numpy(), np_out, atol=1e-7)
    np.testing.assert_allclose(t_out_2d.detach().numpy(), jax_out, atol=1e-6)

    # Gradient flows cleanly through weights when num_inputs == 0
    t_out_2d.sum().backward()
    assert tl.weights.grad is not None
    assert tl.weights.grad.shape == (2,)
    assert torch.isfinite(tl.weights.grad).all()

    # Unbatched (0,) and 3D (2, 3, 0) inputs also succeed
    t_out_1d = tl(torch.zeros((0,), dtype=torch.float64))
    assert tuple(t_out_1d.shape) == (2,)
    t_out_3d = tl(torch.zeros((2, 3, 0), dtype=torch.float64))
    assert tuple(t_out_3d.shape) == (2, 3, 2)

    # Flax parity check
    flax = pytest.importorskip("flax")
    _ = flax
    fl = FlaxQuantumLayer(uh)
    fv = fl.init(jax.random.PRNGKey(0), jnp.zeros((3, 0)))
    flax_out = fl.apply(fv, jnp.zeros((3, 0)))
    assert flax_out.shape == (3, 2)

    # Empty leading batch dimensions return graph-connected zero tensors of shape (*batch, out)
    for empty_shape in ((0, 0), (2, 0, 0)):
        out_empty = tl(torch.zeros(empty_shape, dtype=torch.float64))
        assert tuple(out_empty.shape) == (*empty_shape[:-1], 2)
        assert out_empty.requires_grad

    c_in = Circuit(2).ry(Parameter("x0"), 0).rx(Parameter("w0"), 1)
    uh_in = UnifiedHybridLayer(c_in, ["x0"], ["w0"], z_observables(2), seed=0)
    tl_in = TorchQuantumLayer(uh_in, dtype=torch.float64)
    for empty_shape in ((0, 1), (2, 0, 1)):
        out_empty = tl_in(torch.zeros(empty_shape, dtype=torch.float64))
        assert tuple(out_empty.shape) == (*empty_shape[:-1], 2)
        assert out_empty.requires_grad


# ---------------------------------------------------------------------------
# Fix 4: jax_quantum_apply broadcasting, diagnostics, and max_memory_mb
# ---------------------------------------------------------------------------


def test_jax_quantum_apply_broadcasting_and_diagnostics():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    c = Circuit(2)
    x0, x1, w0, w1 = Parameter("x0"), Parameter("x1"), Parameter("w0"), Parameter("w1")
    c = c.ry(x0, 0).ry(x1, 1).cx(0, 1).rz(w0, 0).rx(w1, 1)
    uh = UnifiedHybridLayer(c, ["x0", "x1"], ["w0", "w1"], z_observables(2), seed=0)
    j_apply = jax_quantum_apply(uh)
    tl = TorchQuantumLayer(uh, dtype=torch.float64)

    # 1D input (2,) with 2D weights (2, 2) broadcasts to (2, 2)
    w_2d = np.array([[0.1, -0.2], [0.4, 0.3]], dtype=np.float64)
    x_1d = np.array([0.5, -0.4], dtype=np.float64)
    j_out_1 = j_apply(jnp.asarray(w_2d), jnp.asarray(x_1d))
    t_out_1 = tl(torch.tensor(x_1d), weights=torch.tensor(w_2d))
    assert j_out_1.shape == (2, 2)
    np.testing.assert_allclose(np.asarray(j_out_1), t_out_1.detach().numpy(), atol=1e-6)

    # 3D input (2, 3, 2) with broadcastable weights (2, 1, 2) matches Torch
    rng = np.random.default_rng(11)
    x_3d = rng.normal(size=(2, 3, 2))
    w_3d = rng.normal(size=(2, 1, 2))
    j_out_3 = jax.jit(j_apply)(jnp.asarray(w_3d), jnp.asarray(x_3d))
    t_out_3 = tl(torch.tensor(x_3d), weights=torch.tensor(w_3d))
    assert j_out_3.shape == (2, 3, 2)
    np.testing.assert_allclose(np.asarray(j_out_3), t_out_3.detach().numpy(), atol=1e-6)

    # Gradients work through broadcasted weights
    grad_w = jax.grad(lambda w_: jnp.sum(j_apply(w_, jnp.asarray(x_3d))))(jnp.asarray(w_3d))
    assert grad_w.shape == (2, 1, 2)
    assert np.all(np.isfinite(np.asarray(grad_w)))

    # Incompatible batch shapes raise clear ValidationError
    with pytest.raises(ValidationError, match="not broadcast-compatible"):
        j_apply(jnp.ones((3, 2)), jnp.ones((2, 2)))

    # Wrong trailing weight dim or 0D weights raise ValidationError
    with pytest.raises(ValidationError, match="Expected weight tensor of shape"):
        j_apply(jnp.ones((2, 3)), jnp.ones((2, 2)))
    with pytest.raises(ValidationError, match="Expected weight tensor of shape"):
        j_apply(jnp.asarray(1.0), jnp.ones((2, 2)))


def test_jax_quantum_apply_forwards_max_memory_mb():
    jnp = pytest.importorskip("jax.numpy")
    from openqml.sim import dense as dense_sim

    c = Circuit(2).ry(Parameter("x0"), 0).rx(Parameter("w0"), 1)
    uh = UnifiedHybridLayer(c, ["x0"], ["w0"], z_observables(2), max_memory_mb=128, seed=0)

    captured = {}
    orig_expectations = dense_sim.expectations

    def spy_expectations(*args, **kwargs):
        captured["max_memory_mb"] = kwargs.get("max_memory_mb")
        return orig_expectations(*args, **kwargs)

    with patch("openqml.sim.dense.expectations", side_effect=spy_expectations):
        j_apply = jax_quantum_apply(uh)
        out = j_apply(jnp.array([0.2]), jnp.array([[0.3]]))
        assert out.shape == (1, 2)
    assert captured.get("max_memory_mb") == 128
