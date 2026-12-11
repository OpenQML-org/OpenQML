"""Regression tests for native autodiff, geometry, optimizers, and framework adapters."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from openqml.autodiff.geometry import QuantumMetricPlan
from openqml.autodiff.native_geometry import (
    _polar_mix,
    native_natural_gradient,
    spectral_step,
)
from openqml.autodiff.optimizers import (
    MuonOptimizer,
    SophiaOptimizer,
    hybrid_qnm,
    newton_schulz_orthogonalize,
)
from openqml.errors import ValidationError
from openqml.ir import Circuit, Parameter
from openqml.qml.architecture import HybridArchitecture
from openqml.qml.interfaces._jax_network import HybridNetwork as JaxHybridNetwork
from openqml.qml.interfaces._torch_network import HybridNetwork as TorchHybridNetwork
from openqml.sim.dense import _TensorOps

# ---------------------------------------------------------------------------
# Polar derivatives at repeated singular values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,shape,vec_np,weights_np",
    [
        ("identity_2x2", (2, 2), [1.0, 0.0, 0.0, 1.0], [1.0, 2.0, -1.0, 0.5]),
        ("scaled_identity_2x2", (2, 2), [2.5, 0.0, 0.0, 2.5], [0.4, -0.7, 1.3, 0.9]),
        ("zero_2x2", (2, 2), [0.0, 0.0, 0.0, 0.0], [1.0, 2.0, -1.0, 0.5]),
        ("rank1_2x2", (2, 2), [1.0, 0.0, 0.0, 0.0], [0.5, 1.2, -0.8, 0.3]),
        ("generic_2x2", (2, 2), [1.0, 0.3, -0.2, 0.7], [1.0, 2.0, -1.0, 0.5]),
        (
            "rect_2x3_degenerate",
            (2, 3),
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.3, -0.5, 0.7, 0.2, 1.1, -0.4],
        ),
    ],
)
def test_jax_polar_mix_derivatives_agree_with_torch(label, shape, vec_np, weights_np):
    vt = torch.tensor(vec_np, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(weights_np, dtype=torch.float64)
    ops_t = _TensorOps("torch", vt)
    out_t = _polar_mix(vt, (shape,), 0.5, ops_t, "torch")
    (out_t * wt).sum().backward()

    wj = jnp.array(weights_np, dtype=jnp.float32)

    def loss_jax(v):
        ops_j = _TensorOps("jax", v)
        return jnp.sum(_polar_mix(v, (shape,), 0.5, ops_j, "jax") * wj)

    vj = jnp.array(vec_np, dtype=jnp.float32)
    gj = jax.grad(loss_jax)(vj)
    _, directional = jax.jvp(loss_jax, (vj,), (wj,))

    assert torch.isfinite(vt.grad).all(), f"Torch grad non-finite for {label}"
    assert bool(jnp.isfinite(gj).all()), f"JAX grad non-finite for {label}: {gj}"
    np.testing.assert_allclose(np.asarray(gj), vt.grad.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(directional, vt.grad.numpy() @ weights_np, rtol=1e-4, atol=1e-5)


def test_jax_spectral_step_end_to_end_grad_at_repeated_singular_values():
    t1, t2, t3, t4 = Parameter("t1"), Parameter("t2"), Parameter("t3"), Parameter("t4")
    c_id = Circuit(2).rx(t1, 0).ry(t2, 0).rx(t3, 1).ry(t4, 1)
    mp_id = QuantumMetricPlan(c_id, parameters=("t1", "t2", "t3", "t4"))

    weights = [1.0, 2.0, -1.0, 0.5]
    b_j = {k: jnp.array(0.0, dtype=jnp.float32) for k in ("t1", "t2", "t3", "t4")}
    g_j = jnp.array([1.0, 0.0, 0.0, 1.0], dtype=jnp.float32)

    def loss_jax(g):
        res = spectral_step(mp_id, b_j, g, block_shapes=((2, 2),), mixing=0.5, backend="jax")
        return jnp.sum(res.step * jnp.array(weights, dtype=jnp.float32))

    gj = jax.grad(loss_jax)(g_j)
    gj_jit = jax.jit(jax.grad(loss_jax))(g_j)

    b_t = {k: torch.tensor(0.0, dtype=torch.float64) for k in ("t1", "t2", "t3", "t4")}
    g_t = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.float64, requires_grad=True)
    res_t = spectral_step(mp_id, b_t, g_t, block_shapes=((2, 2),), mixing=0.5, backend="torch")
    (res_t.step * torch.tensor(weights, dtype=torch.float64)).sum().backward()

    assert bool(jnp.isfinite(gj).all())
    assert bool(jnp.isfinite(gj_jit).all())
    np.testing.assert_allclose(np.asarray(gj), g_t.grad.numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(gj_jit), np.asarray(gj), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Defect 2: Singular metric convergence in JAX float32 and Torch float32/float64
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "backend,dtype",
    [
        ("jax", jnp.float32),
        ("torch", torch.float32),
        ("torch", torch.float64),
    ],
)
def test_singular_metric_converges_cleanly_across_backends_and_dtypes(backend, dtype):
    t1, t2 = Parameter("t1"), Parameter("t2")
    c_sing = Circuit(1).rz(t1, 0).rz(t2, 0)
    mp_sing = QuantumMetricPlan(c_sing, parameters=("t1", "t2"))

    if backend == "jax":
        bindings = {"t1": jnp.array(0.3, dtype=dtype), "t2": jnp.array(0.5, dtype=dtype)}
        g_nz = jnp.array([1.0, -0.5], dtype=dtype)
        g_zero = jnp.zeros(2, dtype=dtype)
    else:
        bindings = {"t1": torch.tensor(0.3, dtype=dtype), "t2": torch.tensor(0.5, dtype=dtype)}
        g_nz = torch.tensor([1.0, -0.5], dtype=dtype)
        g_zero = torch.zeros(2, dtype=dtype)

    ng = native_natural_gradient(mp_sing, bindings, g_nz, backend=backend)
    assert bool(ng.converged)
    assert np.all(np.isfinite(np.asarray(ng.direction)))
    # Metric is identically 0 on |0>, so (0 + damping * I) d = g => d = g / damping.
    np.testing.assert_allclose(
        np.asarray(ng.direction), np.asarray(g_nz) / ng.damping, rtol=1e-4, atol=1e-4
    )

    ss = spectral_step(mp_sing, bindings, g_nz, block_shapes=((1, 2),), mixing=0.5, backend=backend)
    assert bool(ss.natural.converged)
    assert np.all(np.isfinite(np.asarray(ss.step)))
    assert float(ss.alignment) > 0.0

    ng0 = native_natural_gradient(mp_sing, bindings, g_zero, backend=backend)
    ss0 = spectral_step(
        mp_sing, bindings, g_zero, block_shapes=((1, 2),), mixing=0.5, backend=backend
    )
    assert bool(ng0.converged)
    np.testing.assert_allclose(np.asarray(ng0.direction), 0.0, atol=1e-7)
    np.testing.assert_allclose(np.asarray(ss0.step), 0.0, atol=1e-7)


# ---------------------------------------------------------------------------
# Defect 3: hybrid_qnm with TorchHybridNetwork
# ---------------------------------------------------------------------------


def test_hybrid_qnm_with_torch_hybrid_network_full_training_loop():
    torch.manual_seed(42)
    arch = HybridArchitecture(input_features=4, output_features=2, hidden_features=8, depth=2)
    model = TorchHybridNetwork(arch, dtype=torch.float32, device="cpu")
    opt = hybrid_qnm(model, lr=1e-2, quantum_lr=1e-2)

    quantum_groups = [g for g in opt.param_groups if "openqml_quantum" in g]
    classical_groups = [g for g in opt.param_groups if "openqml_quantum" not in g]
    assert len(quantum_groups) == 2
    assert {g["openqml_quantum"] for g in quantum_groups} == {
        "block_0_quantum",
        "block_1_quantum",
    }
    assert len(classical_groups) == 1
    assert len(classical_groups[0]["params"]) > 0

    x = torch.randn(4, 4)
    y = torch.randn(4, 2)
    initial_q0 = model.values["block_0_quantum"].detach().clone()
    initial_stem = model.values["stem_weight"].detach().clone()

    for _ in range(3):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()

    assert torch.isfinite(loss)
    assert not torch.equal(model.values["stem_weight"].detach(), initial_stem)
    assert not torch.equal(model.values["block_0_quantum"].detach(), initial_q0)

    # Checkpoint round-trip and cleanup
    state = opt.state_dict()
    opt.load_state_dict(state)
    opt.close()


def test_hybrid_qnm_with_nested_torch_hybrid_network_and_block_shapes():
    torch.manual_seed(7)
    arch = HybridArchitecture(input_features=4, output_features=2, hidden_features=8, depth=1)
    net = TorchHybridNetwork(arch, dtype=torch.float32, device="cpu")
    wrapper = torch.nn.Sequential(net, torch.nn.Linear(2, 2))
    n_q = net.values["block_0_quantum"].shape[0]
    opt = hybrid_qnm(wrapper, lr=1e-2, block_shapes={"0.block_0_quantum": ((1, n_q),)})
    x = torch.randn(3, 4)
    y = torch.randn(3, 2)
    for _ in range(2):
        opt.zero_grad()
        loss = ((wrapper(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    opt.close()


# ---------------------------------------------------------------------------
# Defect 4: _natural_solve validates metric_scale
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_scale",
    [
        -1.0,
        -1e-6,
        0.0,
        0,
        float("nan"),
        float("inf"),
        float("-inf"),
        "bad",
        True,
        False,
        None,
        1 + 2j,
    ],
)
def test_natural_solve_rejects_invalid_metric_scale(bad_scale):
    t1, t2 = Parameter("t1"), Parameter("t2")
    c2 = Circuit(2).rx(t1, 0).ry(t2, 1).cx(0, 1)
    mp2 = QuantumMetricPlan(c2, parameters=("t1", "t2"))
    bt2 = {
        "t1": torch.tensor(0.3, dtype=torch.float64),
        "t2": torch.tensor(0.5, dtype=torch.float64),
    }
    gt2 = torch.tensor([1.0, -0.5], dtype=torch.float64)

    with pytest.raises(ValidationError, match="metric_scale must be a finite positive real number"):
        native_natural_gradient(mp2, bt2, gt2, backend="torch", metric_scale=bad_scale)


def test_natural_solve_accepts_positive_metric_scale():
    t1, t2 = Parameter("t1"), Parameter("t2")
    c2 = Circuit(2).rx(t1, 0).ry(t2, 1).cx(0, 1)
    mp2 = QuantumMetricPlan(c2, parameters=("t1", "t2"))
    bt2 = {
        "t1": torch.tensor(0.3, dtype=torch.float64),
        "t2": torch.tensor(0.5, dtype=torch.float64),
    }
    gt2 = torch.tensor([1.0, -0.5], dtype=torch.float64)

    res = native_natural_gradient(mp2, bt2, gt2, backend="torch", metric_scale=4.0)
    assert bool(res.converged)
    assert torch.isfinite(res.direction).all()


# ---------------------------------------------------------------------------
# Defect 5: newton_schulz_orthogonalize / MuonOptimizer smooth damping at ||G||_F ~ eps
# ---------------------------------------------------------------------------


def test_newton_schulz_and_muon_smooth_transition_across_eps():
    eps = 1e-8
    # Exact zero stays exact zero
    np.testing.assert_array_equal(
        newton_schulz_orthogonalize(np.zeros((2, 2)), eps=eps), np.zeros((2, 2))
    )

    # Smooth monotonic transition across ||G||_F == eps (scale = eps / sqrt(2) ~ 0.7071e-8)
    scales = (1e-10, 0.5e-8, 0.69e-8, 0.70e-8, 0.71e-8, 0.72e-8, 1.0e-8, 1.0)
    step_norms = []
    for scale in scales:
        g = np.eye(2) * scale
        mo = MuonOptimizer(lr=0.02, momentum=0.0, nesterov=False, eps=eps)
        p1 = mo.step(np.zeros((2, 2)), g)
        step_norms.append(float(np.linalg.norm(p1, "fro")))

    assert all(step_norms[i] < step_norms[i + 1] for i in range(len(step_norms) - 1))
    # Adjacent points straddling ||G||_F == eps must not jump discontinuously
    assert step_norms[4] / step_norms[3] < 1.05
    # Extreme large and tiny non-zero matrices stay finite
    huge_out = newton_schulz_orthogonalize(np.eye(2) * 1e300, eps=eps)
    tiny_out = newton_schulz_orthogonalize(np.eye(2) * 1e-300, eps=eps)
    assert np.all(np.isfinite(huge_out))
    assert np.all(np.isfinite(tiny_out))
    assert np.linalg.norm(tiny_out, "fro") < 1e-100


# ---------------------------------------------------------------------------
# Defect 6: JaxHybridNetwork float16 & bfloat16 forward + jax.grad parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_jax_hybrid_network_low_precision_forward_and_grad(dtype):
    arch = HybridArchitecture(input_features=4, output_features=2, hidden_features=8, depth=2)
    model = JaxHybridNetwork(arch)
    params = model.init(jax.random.PRNGKey(0), dtype=dtype)
    assert all(p.dtype == jnp.dtype(dtype) for p in jax.tree_util.tree_leaves(params))

    x = jnp.ones((2, 4), dtype=dtype)
    out = model(params, x)
    assert out.dtype == jnp.dtype(dtype)
    assert out.shape == (2, 2)
    assert bool(jnp.isfinite(out).all())

    def loss_fn(p):
        return jnp.mean(model(p, x).astype(jnp.float32) ** 2)

    grads = jax.grad(loss_fn)(params)
    assert all(bool(jnp.isfinite(g).all()) for g in jax.tree_util.tree_leaves(grads))
    assert all(g.dtype == jnp.dtype(dtype) for g in jax.tree_util.tree_leaves(grads))

    # Also verify under jax.jit
    out_jit = jax.jit(model)(params, x)
    assert out_jit.dtype == jnp.dtype(dtype)
    assert bool(jnp.isfinite(out_jit).all())


def test_jax_hybrid_network_rejects_unsupported_dtype():
    arch = HybridArchitecture(input_features=4, output_features=2, hidden_features=8, depth=1)
    model = JaxHybridNetwork(arch)
    with pytest.raises(ValidationError, match="supported real floating dtype"):
        model.init(jax.random.PRNGKey(0), dtype=jnp.int32)


# ---------------------------------------------------------------------------
# Defect 7: MuonOptimizer & SophiaOptimizer validate lr * weight_decay <= 1.0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt_cls", [MuonOptimizer, SophiaOptimizer])
@pytest.mark.parametrize(
    "lr,wd",
    [
        (0.5, 3.0),
        (1.0, 1.0001),
        (1e200, 1e200),
    ],
)
def test_muon_and_sophia_reject_lr_times_weight_decay_gt_one(opt_cls, lr, wd):
    with pytest.raises(ValidationError, match="lr \\* weight_decay"):
        opt_cls(lr=lr, weight_decay=wd)


@pytest.mark.parametrize("opt_cls", [MuonOptimizer, SophiaOptimizer])
def test_muon_and_sophia_accept_boundary_lr_times_weight_decay(opt_cls):
    opt_eq = opt_cls(lr=0.5, weight_decay=2.0)
    out = opt_eq.step(np.array([1.0, 2.0]), np.zeros(2))
    np.testing.assert_allclose(out, np.zeros(2), atol=1e-12)

    opt_zero_wd = opt_cls(lr=10.0, weight_decay=0.0)
    out2 = opt_zero_wd.step(np.array([1.0, 2.0]), np.zeros(2))
    assert np.all(np.isfinite(out2))
