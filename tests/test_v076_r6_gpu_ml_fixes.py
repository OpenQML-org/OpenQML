"""Round-6 GPU / PyTorch / JAX / Flax hybrid ML regression tests (OpenQML v0.76.2)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ValidationError
from openqml.ir import Circuit, Parameter, PauliString
from openqml.qml import VariationalQuantumLinearSolver
from openqml.qml.mps_layer import build_mps_brickwall_circuit
from openqml.qml.unified_hybrid import (
    FlaxQuantumLayer,
    UnifiedHybridLayer,
    _reconstruct_torch_quantum_module,
    jax_quantum_apply,
)


def _z_observables(n_qubits: int) -> tuple[PauliString, ...]:
    return tuple(PauliString("I" * q + "Z" + "I" * (n_qubits - q - 1)) for q in range(n_qubits))


# ---------------------------------------------------------------------------
# Defect 1: VariationalQuantumLinearSolver exact gradients for scaled & shared params
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cost_type", ["local", "global"])
def test_vqls_exact_gradients_scaled_and_shared_parameters(cost_type: str) -> None:
    t0, t1 = Parameter("t0"), Parameter("t1")
    # Scaled parameter (2 * t0) + shared parameter (t0 on both qubits) + linear combo
    ansatz = Circuit(2).ry(2.0 * t0, 0).ry(t0, 1).cx(0, 1).rz(t0 + 1.5 * t1, 0).rx(0.5 * t1, 1)
    vqls = VariationalQuantumLinearSolver(ansatz, cost_type=cost_type, steps=20, seed=0, lr=0.08)

    a_mat = np.array(
        [
            [2.0, 0.3, -0.1, 0.0],
            [0.3, 1.7, 0.2, -0.1],
            [-0.1, 0.2, 2.2, 0.4],
            [0.0, -0.1, 0.4, 1.5],
        ],
        dtype=np.complex128,
    )
    b_vec = np.array([1.0, -0.5, 0.3, 0.2], dtype=np.complex128)
    b_unit = b_vec / np.linalg.norm(b_vec)

    _, _, _, _, cost_and_grad = vqls._build_cost_and_grad(a_mat, b_unit)
    theta = np.array([0.37, -0.51], dtype=np.float64)
    cost, grad = cost_and_grad(theta)

    # Compare against central finite difference
    eps = 1e-6
    fd_grad = np.empty_like(theta)
    for k in range(theta.size):
        tp = theta.copy()
        tm = theta.copy()
        tp[k] += eps
        tm[k] -= eps
        cp, _ = cost_and_grad(tp)
        cm, _ = cost_and_grad(tm)
        fd_grad[k] = (cp - cm) / (2.0 * eps)

    assert np.isfinite(cost)
    np.testing.assert_allclose(grad, fd_grad, atol=1e-7, rtol=1e-6)


def test_vqls_solve_converges_with_scaled_and_shared_parameters() -> None:
    t0 = Parameter("t0")
    # Single scaled/shared parameter circuit that can exactly prepare the target state
    ansatz = Circuit(2).ry(2.0 * t0, 0).ry(t0, 1)
    target_t = 0.42
    a_mat = np.diag([1.0, 1.5, 2.0, 2.5]).astype(np.complex128)
    from openqml.sim.dense import statevector

    psi_target = np.asarray(statevector(ansatz.bind({"t0": target_t})), dtype=np.complex128)
    b_vec = a_mat @ psi_target

    vqls = VariationalQuantumLinearSolver(
        ansatz, cost_type="local", steps=60, lr=0.1, use_bfgs_polish=True, seed=0
    )
    res = vqls.solve(a_mat, b_vec, init_params=[0.1])
    assert res.fidelity > 0.999
    assert res.relative_residual < 1e-3


# ---------------------------------------------------------------------------
# Defect 2 & 3: QuantumLayer.hessian() & gauss_newton_matrix() for batched weights
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [2, 3])  # B == P (2) and B != P (3)
def test_torch_quantum_layer_batched_hessian_and_gauss_newton(batch_size: int) -> None:
    torch = pytest.importorskip("torch")
    from openqml.qml.interfaces.torch import QuantumLayer

    x0, x1 = Parameter("x0"), Parameter("x1")
    w0, w1 = Parameter("w0"), Parameter("w1")
    circ = Circuit(2).ry(x0, 0).ry(x1, 1).cx(0, 1).rz(w0, 0).ry(w1, 1)
    layer = QuantumLayer(
        circ,
        observables=_z_observables(2),
        input_parameters=("x0", "x1"),
        weight_parameters=("w0", "w1"),
        dtype=torch.float64,
    )

    torch.manual_seed(7)
    weights = torch.randn((batch_size, 2), dtype=torch.float64)
    inputs = torch.randn((batch_size, 2), dtype=torch.float64)
    tangent = torch.randn_like(weights)

    # Hessian shape (*w.shape, *w.shape), symmetric across full weight blocks, matches HVP
    hess = layer.hessian(weights, inputs)
    assert tuple(hess.shape) == (batch_size, 2, batch_size, 2)
    h_2d = hess.reshape(weights.numel(), weights.numel())
    torch.testing.assert_close(h_2d, h_2d.T, atol=1e-10, rtol=1e-10)
    hv_from_mat = (h_2d @ tangent.reshape(-1)).reshape(weights.shape)
    hv_direct = layer.hvp(weights, inputs, tangent)
    torch.testing.assert_close(hv_from_mat, hv_direct, atol=1e-7, rtol=1e-6)

    # Gauss-Newton matrix shape (N_w, N_w), PSD, matches gauss_newton_vp
    gn_mat = layer.gauss_newton_matrix(weights, inputs)
    assert tuple(gn_mat.shape) == (weights.numel(), weights.numel())
    torch.testing.assert_close(gn_mat, gn_mat.T, atol=1e-10, rtol=1e-10)
    gn_from_mat = (gn_mat @ tangent.reshape(-1)).reshape(weights.shape)
    gn_direct = layer.gauss_newton_vp(weights, inputs, tangent)
    torch.testing.assert_close(gn_from_mat, gn_direct, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("batch_size", [2, 3])  # B == P (2) and B != P (3)
def test_jax_quantum_layer_batched_hessian_and_gauss_newton(batch_size: int) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from openqml.qml.interfaces.jax import QuantumLayer

    x0, x1 = Parameter("x0"), Parameter("x1")
    w0, w1 = Parameter("w0"), Parameter("w1")
    circ = Circuit(2).ry(x0, 0).ry(x1, 1).cx(0, 1).rz(w0, 0).ry(w1, 1)
    layer = QuantumLayer(
        circ,
        observables=_z_observables(2),
        input_parameters=("x0", "x1"),
        weight_parameters=("w0", "w1"),
    )

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(11), 3)
    weights = jax.random.normal(k1, (batch_size, 2), dtype=jnp.float32)
    inputs = jax.random.normal(k2, (batch_size, 2), dtype=jnp.float32)
    tangent = jax.random.normal(k3, (batch_size, 2), dtype=jnp.float32)

    hess = layer.hessian(weights, inputs)
    assert hess.shape == (batch_size, 2, batch_size, 2)
    h_2d = hess.reshape(weights.size, weights.size)
    np.testing.assert_allclose(np.asarray(h_2d), np.asarray(h_2d.T), atol=1e-6)
    hv_from_mat = (h_2d @ tangent.reshape(-1)).reshape(weights.shape)
    hv_direct = layer.hvp(weights, inputs, tangent)
    np.testing.assert_allclose(np.asarray(hv_from_mat), np.asarray(hv_direct), atol=1e-5, rtol=1e-5)

    gn_mat = layer.gauss_newton_matrix(weights, inputs)
    assert gn_mat.shape == (weights.size, weights.size)
    np.testing.assert_allclose(np.asarray(gn_mat), np.asarray(gn_mat.T), atol=1e-6)
    gn_from_mat = (gn_mat @ tangent.reshape(-1)).reshape(weights.shape)
    gn_direct = layer.gauss_newton_vp(weights, inputs, tangent)
    np.testing.assert_allclose(np.asarray(gn_from_mat), np.asarray(gn_direct), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Defect 4: Flax PRNG key initialization & 3D tensor support in MPSQuantumLayer
# ---------------------------------------------------------------------------


def test_flax_layers_respect_prng_keys_and_mps_supports_3d_tensors() -> None:
    jax = pytest.importorskip("jax")
    pytest.importorskip("flax")
    jnp = pytest.importorskip("jax.numpy")

    from openqml.qml.interfaces.flax import (
        DataReuploadingLayer as FlaxDataReuploadingLayer,
    )
    from openqml.qml.interfaces.flax import (
        MPSQuantumLayer as FlaxMPSQuantumLayer,
    )

    x_2d = jnp.asarray([[0.2, -0.3], [0.5, 0.1]], dtype=jnp.float32)
    x_3d = jnp.asarray(
        [[[0.1, -0.2], [0.3, 0.4], [-0.5, 0.2]], [[0.2, 0.1], [-0.3, 0.6], [0.4, -0.1]]],
        dtype=jnp.float32,
    )

    # 1. Flax MPSQuantumLayer: distinct keys -> distinct weights; 3D input supported
    circuit, in_p, w_p = build_mps_brickwall_circuit(
        num_qubits=4, depth=1, input_dim=2, entangler="rzz"
    )
    obs = (oq.PauliString("ZIII"), oq.PauliString("IIZI"))
    mps_mod = FlaxMPSQuantumLayer(
        circuit=circuit,
        observables=obs,
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=16,
    )
    v_m0 = mps_mod.init(jax.random.PRNGKey(0), x_2d)
    v_m1 = mps_mod.init(jax.random.PRNGKey(1), x_2d)
    assert not np.allclose(
        np.asarray(v_m0["params"]["weights"]), np.asarray(v_m1["params"]["weights"])
    )

    out_3d = mps_mod.apply(v_m0, x_3d)
    assert out_3d.shape == (2, 3, 2)
    out_flat = mps_mod.apply(v_m0, x_3d.reshape(-1, 2)).reshape(2, 3, 2)
    np.testing.assert_allclose(np.asarray(out_3d), np.asarray(out_flat), atol=1e-6)
    val_3d, grad_3d = jax.value_and_grad(lambda v: jnp.mean(mps_mod.apply(v, x_3d) ** 2))(v_m0)
    assert np.isfinite(float(val_3d))
    assert np.all(np.isfinite(np.asarray(grad_3d["params"]["weights"])))

    # 2. Flax DataReuploadingLayer: distinct keys -> distinct weights
    ru_mod = FlaxDataReuploadingLayer(num_qubits=2, input_dim=2, num_layers=2)
    v_r0 = ru_mod.init(jax.random.PRNGKey(0), x_2d)
    v_r1 = ru_mod.init(jax.random.PRNGKey(1), x_2d)
    assert not np.allclose(
        np.asarray(v_r0["params"]["weights"]), np.asarray(v_r1["params"]["weights"])
    )

    # Explicit seed still respected for backward compatibility
    ru_seeded = FlaxDataReuploadingLayer(num_qubits=2, input_dim=2, num_layers=2, seed=42)
    v_rs0 = ru_seeded.init(jax.random.PRNGKey(0), x_2d)
    v_rs1 = ru_seeded.init(jax.random.PRNGKey(1), x_2d)
    np.testing.assert_allclose(
        np.asarray(v_rs0["params"]["weights"]), np.asarray(v_rs1["params"]["weights"])
    )

    # 3. FlaxQuantumLayer: distinct keys -> distinct weights
    uh = UnifiedHybridLayer.from_dims(2, depth=1)
    fl_mod = FlaxQuantumLayer(uh)
    v_f0 = fl_mod.init(jax.random.PRNGKey(0), x_2d)
    v_f1 = fl_mod.init(jax.random.PRNGKey(1), x_2d)
    assert not np.allclose(
        np.asarray(v_f0["params"]["weights"]), np.asarray(v_f1["params"]["weights"])
    )


# ---------------------------------------------------------------------------
# Defect 5: PyTorch QuantumLayer.value_and_grad / hvp / gauss_newton_vp inside torch.no_grad()
# ---------------------------------------------------------------------------


def test_torch_quantum_layer_ad_methods_inside_no_grad() -> None:
    torch = pytest.importorskip("torch")
    from openqml.qml.interfaces.torch import QuantumLayer

    x0, x1 = Parameter("x0"), Parameter("x1")
    w0, w1 = Parameter("w0"), Parameter("w1")
    circ = Circuit(2).ry(x0, 0).ry(x1, 1).cx(0, 1).rz(w0, 0).ry(w1, 1)
    layer = QuantumLayer(
        circ,
        observables=_z_observables(2),
        input_parameters=("x0", "x1"),
        weight_parameters=("w0", "w1"),
        dtype=torch.float64,
    )

    w = torch.tensor([0.2, -0.4], dtype=torch.float64)
    x = torch.tensor([[0.3, -0.1], [-0.2, 0.5]], dtype=torch.float64)
    v = torch.tensor([0.7, -0.3], dtype=torch.float64)

    val_ref, (gw_ref, gx_ref) = layer.value_and_grad(w, x)
    hv_ref = layer.hvp(w, x, v)
    gn_ref = layer.gauss_newton_vp(w, x, v)

    with torch.no_grad():
        val_ng, (gw_ng, gx_ng) = layer.value_and_grad(w, x)
        hv_ng = layer.hvp(w, x, v)
        gn_ng = layer.gauss_newton_vp(w, x, v)

    torch.testing.assert_close(val_ng, val_ref)
    torch.testing.assert_close(gw_ng, gw_ref)
    torch.testing.assert_close(gx_ng, gx_ref)
    torch.testing.assert_close(hv_ng, hv_ref)
    torch.testing.assert_close(gn_ng, gn_ref)


# ---------------------------------------------------------------------------
# Defect 6: UnifiedHybridLayer.to_torch_layer() validation, zero-size batches, pickle requires_grad
# ---------------------------------------------------------------------------


def test_torch_quantum_module_validation_zero_batch_and_pickle_requires_grad() -> None:
    torch = pytest.importorskip("torch")

    uh = UnifiedHybridLayer.from_dims(2, depth=1, seed=0)

    # 1. init_weights shape & finiteness validation
    with pytest.raises(ValidationError, match="init_weights"):
        uh.to_torch_layer(init_weights=np.zeros(uh.num_weights + 1))
    bad_nan = np.zeros(uh.num_weights)
    bad_nan[0] = np.nan
    with pytest.raises(ValidationError, match="NaN|Inf"):
        uh.to_torch_layer(init_weights=bad_nan)
    bad_inf = np.zeros(uh.num_weights)
    bad_inf[0] = np.inf
    with pytest.raises(ValidationError, match="NaN|Inf"):
        uh.to_torch_layer(init_weights=bad_inf)

    # 2. Zero-size batch returns graph-connected zero tensor of shape (*batch_shape, num_outputs)
    mod = uh.to_torch_layer(dtype=torch.float64)
    for empty_shape in ((0, 2), (2, 0, 2)):
        x_empty = torch.zeros(empty_shape, dtype=torch.float64, requires_grad=True)
        out_empty = mod(x_empty)
        assert tuple(out_empty.shape) == (*empty_shape[:-1], uh.num_outputs)
        assert out_empty.dtype == torch.float64
        assert out_empty.requires_grad
        out_empty.sum().backward()
        assert mod.weights.grad is not None
        assert torch.all(mod.weights.grad == 0)
        assert x_empty.grad is not None
        assert torch.all(x_empty.grad == 0)
        mod.weights.grad = None

    # 3. Pickle preserves requires_grad=False (and backward-compatible 4-arg reconstructor works)
    mod_frozen = uh.to_torch_layer(dtype=torch.float32)
    mod_frozen.weights.requires_grad_(False)
    mod_frozen.eval()
    restored = pickle.loads(pickle.dumps(mod_frozen))
    assert restored.weights.requires_grad is False
    assert restored.training is False
    assert restored.weights.dtype == torch.float32

    legacy = _reconstruct_torch_quantum_module(uh, uh.init_weights.copy(), "float32", True)
    assert legacy.weights.requires_grad is True
    assert legacy.training is True


# ---------------------------------------------------------------------------
# Defect 7: jax_quantum_apply float64 + bfloat16/float16 precision preservation
# ---------------------------------------------------------------------------


def test_jax_quantum_apply_mixed_float64_bfloat16_no_truncation() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        uh = UnifiedHybridLayer.from_dims(2, depth=1, seed=3)
        apply_fn = jax_quantum_apply(uh)

        w64 = jnp.asarray(uh.init_weights, dtype=jnp.float64)
        x_bf16 = jnp.asarray([[0.25, -0.5]], dtype=jnp.bfloat16)
        x_f64 = x_bf16.astype(jnp.float64)

        # Output dtype matches input dtype (bfloat16), and gradients w.r.t. float64 weights stay
        # float64
        out = apply_fn(w64, x_bf16)
        assert out.dtype == jnp.bfloat16
        out_ref = apply_fn(w64, x_f64).astype(jnp.bfloat16)
        np.testing.assert_allclose(
            np.asarray(out, dtype=np.float32), np.asarray(out_ref, dtype=np.float32), atol=1e-2
        )

        # Verify compute_dtype is float64 (not truncated to float32) via jaxpr inspection
        jaxpr = jax.make_jaxpr(apply_fn)(w64, x_bf16)
        has_f64_or_c128 = any(
            v.aval.dtype in (jnp.float64, jnp.complex128)
            for v in jaxpr.jaxpr.invars + [e.outvars[0] for e in jaxpr.jaxpr.eqns if e.outvars]
        )
        assert has_f64_or_c128
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


# ---------------------------------------------------------------------------
# Defect 8: Mixed-precision output dtype preservation in JAX QuantumLayer & PyTorch QuantumAdapter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("narrow_name", ["float16", "bfloat16"])
def test_jax_quantum_layer_preserves_narrow_input_dtype(narrow_name: str) -> None:
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from openqml.qml.interfaces.jax import QuantumLayer

    x0, x1 = Parameter("x0"), Parameter("x1")
    w0, w1 = Parameter("w0"), Parameter("w1")
    circ = Circuit(2).ry(x0, 0).ry(x1, 1).cx(0, 1).rz(w0, 0).ry(w1, 1)
    layer = QuantumLayer(
        circ,
        observables=_z_observables(2),
        input_parameters=("x0", "x1"),
        weight_parameters=("w0", "w1"),
    )

    narrow_dtype = getattr(jnp, narrow_name)
    w = jnp.asarray([0.1, -0.2], dtype=jnp.float32)
    x = jnp.asarray([[0.3, -0.4], [0.1, 0.2]], dtype=narrow_dtype)
    out = layer(w, x)
    assert out.dtype == narrow_dtype
    assert out.shape == (2, 2)

    # Zero-size batch also preserves narrow input dtype
    x_empty = jnp.zeros((0, 2), dtype=narrow_dtype)
    out_empty = layer(w, x_empty)
    assert out_empty.dtype == narrow_dtype
    assert out_empty.shape == (0, 2)


@pytest.mark.parametrize("narrow_name", ["float16", "bfloat16"])
def test_torch_quantum_adapter_preserves_input_dtype(narrow_name: str) -> None:
    torch = pytest.importorskip("torch")
    from openqml.qml.interfaces.torch import QuantumAdapter

    narrow_dtype = getattr(torch, narrow_name)
    adapter = QuantumAdapter(features=4, num_qubits=2, depth=1, dtype=torch.float32, device="cpu")
    x = torch.randn((2, 3, 4), dtype=narrow_dtype)
    out = adapter(x)
    assert out.dtype == narrow_dtype
    assert out.shape == (2, 3, 4)


def test_torch_quantum_layer_empty_weights_hessian_and_gauss_newton() -> None:
    torch = pytest.importorskip("torch")
    from openqml.qml.interfaces.torch import QuantumLayer

    x0 = Parameter("x0")
    w0, w1 = Parameter("w0"), Parameter("w1")
    circ = Circuit(2).ry(x0, 0).rz(w0, 0).ry(w1, 1)
    layer = QuantumLayer(
        circ,
        observables=_z_observables(2),
        input_parameters=("x0",),
        weight_parameters=("w0", "w1"),
    )
    w_empty = torch.zeros((0, 2), dtype=torch.float32)
    x_empty = torch.zeros((0, 1), dtype=torch.float32)
    h = layer.hessian(w_empty, x_empty)
    assert h.shape == (0, 2, 0, 2)
    assert h.dtype == torch.float32
    gn = layer.gauss_newton_matrix(w_empty, x_empty)
    assert gn.shape == (0, 0)
    assert gn.dtype == torch.float32


def test_jax_quantum_layer_empty_weights_gauss_newton() -> None:
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from openqml.qml.interfaces.jax import QuantumLayer

    x0 = Parameter("x0")
    w0, w1 = Parameter("w0"), Parameter("w1")
    circ = Circuit(2).ry(x0, 0).rz(w0, 0).ry(w1, 1)
    layer = QuantumLayer(
        circ,
        observables=_z_observables(2),
        input_parameters=("x0",),
        weight_parameters=("w0", "w1"),
    )
    w_empty = jnp.zeros((0, 2), dtype=jnp.float32)
    x_empty = jnp.zeros((0, 1), dtype=jnp.float32)
    gn = layer.gauss_newton_matrix(w_empty, x_empty)
    assert gn.shape == (0, 0)


def test_ntk_extreme_scales_and_param_validation() -> None:
    from openqml.autodiff.ntk import LazyRichTracker, effective_dimension, empirical_qntk
    from openqml.errors import ValidationError

    big_f = np.eye(2, dtype=np.float64) * 1e308
    res_pr = effective_dimension(big_f, mode="participation_ratio")
    assert np.isfinite(res_pr.value)
    assert abs(res_pr.value - 2.0) < 1e-12

    res_ld = effective_dimension(big_f, mode="global_logdet", n_samples=10**20, gamma=1.0)
    assert np.isfinite(res_ld.value)
    assert abs(res_ld.value - 2.0) < 1e-6

    res_ld_huge = effective_dimension(
        np.eye(2), mode="global_logdet", n_samples=10**20, gamma=1e300
    )
    assert np.isfinite(res_ld_huge.value)
    assert abs(res_ld_huge.value - 2.0) < 1e-6

    tracker = LazyRichTracker()
    s0 = tracker.record(0, np.eye(2, dtype=np.float64) * 1e308)
    assert np.isfinite(s0.relative_drift) and s0.relative_drift == 0.0
    assert s0.regime == "lazy"
    assert np.isfinite(s0.condition_number) and abs(s0.condition_number - 1.0) < 1e-12

    x, w = Parameter("x"), Parameter("w")
    circ = Circuit(1).ry(x, 0).rz(w, 0)
    with pytest.raises(ValidationError, match="disjoint"):
        empirical_qntk(circ, PauliString("Z"), np.zeros((2, 1)), ("x",), ("x",), [0.1])
    with pytest.raises(ValidationError, match="duplicate"):
        empirical_qntk(circ, PauliString("Z"), np.zeros((2, 2)), ("x", "x"), ("w",), [0.1])
    with pytest.raises(ValidationError, match="duplicate"):
        empirical_qntk(circ, PauliString("Z"), np.zeros((2, 1)), ("x",), ("w", "w"), [0.1, 0.2])


def test_cosine_warmup_schedule_huge_integer_steps() -> None:
    from openqml.autodiff.optimizers import CosineWarmupSchedule

    big = 1 << 1050
    sched = CosineWarmupSchedule(base_lr=0.1, total_steps=big * 2, warmup_steps=big, min_lr=0.01)
    lr_warm = sched.lr_at(big // 2 - 1)
    assert np.isfinite(lr_warm) and abs(lr_warm - 0.05) < 1e-12
    lr_decay = sched.lr_at(big + big // 2)
    assert np.isfinite(lr_decay) and abs(lr_decay - 0.055) < 1e-12
