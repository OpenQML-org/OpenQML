"""Round-5 regression tests for GPU autodiff, polar geometry, and CrossFrameworkQNode."""

from __future__ import annotations

import numpy as np
import pytest

from openqml.autodiff.distance_aware import DistanceAwareQNM
from openqml.autodiff.geometry import quantum_metric
from openqml.autodiff.native_geometry import _polar_mix
from openqml.autodiff.qnode import CrossFrameworkQNode
from openqml.errors import ValidationError
from openqml.ir.core import Circuit, Operation
from openqml.ir.parameters import Parameter
from openqml.sim.batch import expectations_batch
from openqml.sim.dense import _TensorOps

torch = pytest.importorskip("torch")


class _ExactExecutor:
    def run_expectation(self, circuits, observable, *, shots=None):
        vals = expectations_batch(tuple(circuits), (observable,), backend="numpy")[:, 0]
        return np.asarray(vals, dtype=np.float64), np.zeros(len(circuits), dtype=np.float64)


# ---------------------------------------------------------------------------
# Fix 1: _polar_mix PyTorch SVD NaN backward (Sylvester/Lyapunov polar grad)
# ---------------------------------------------------------------------------


def test_polar_mix_gradcheck_nondegenerate_and_repeated_svs():
    """torch.autograd.gradcheck passes on non-degenerate, repeated-SV, and rectangular blocks."""

    def make_fn(shapes, mixing=0.35):
        def fn(v):
            ops = _TensorOps("torch", v)
            return _polar_mix(v, shapes, mixing, ops, "torch")

        return fn

    torch.manual_seed(42)
    # Non-degenerate 2x2
    v_nondeg = torch.tensor([1.2, -0.4, 0.7, 0.9], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(make_fn(((2, 2),)), (v_nondeg,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Repeated singular values (scaled identity 2x2)
    v_rep = torch.tensor([2.0, 0.0, 0.0, 2.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(make_fn(((2, 2),)), (v_rep,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Tall (3x2) and wide (2x3) blocks with repeated singular values
    q3, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    v_tall = (q3[:, :2] * 1.8).reshape(-1).detach().requires_grad_(True)
    v_wide = (q3[:2, :] * 1.4).reshape(-1).detach().requires_grad_(True)
    assert torch.autograd.gradcheck(make_fn(((3, 2),)), (v_tall,), eps=1e-6, atol=1e-5, rtol=1e-4)
    assert torch.autograd.gradcheck(make_fn(((2, 3),)), (v_wide,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Multi-block partition with mixed shapes
    v_multi = torch.cat([v_rep.detach(), v_tall.detach()]).requires_grad_(True)
    assert torch.autograd.gradcheck(
        make_fn(((2, 2), (3, 2))), (v_multi,), eps=1e-6, atol=1e-5, rtol=1e-4
    )


def test_polar_mix_zero_block_and_float32_finite_grad():
    """Zero-norm blocks and float32 repeated-SV blocks produce finite, non-NaN gradients."""
    for dtype in (torch.float32, torch.float64):
        v_zero = torch.zeros(4, dtype=dtype, requires_grad=True)
        ops = _TensorOps("torch", v_zero)
        out = _polar_mix(v_zero, ((2, 2),), 0.25, ops, "torch")
        out.sum().backward()
        assert torch.all(torch.isfinite(v_zero.grad))
        # (1 - mixing) * matrix + mixing * 0 has exact gradient (1 - mixing) at 0
        assert torch.allclose(v_zero.grad, torch.full((4,), 0.75, dtype=dtype))

        v_zero_full = torch.zeros(4, dtype=dtype, requires_grad=True)
        ops_full = _TensorOps("torch", v_zero_full)
        out_full = _polar_mix(v_zero_full, ((2, 2),), 1.0, ops_full, "torch")
        out_full.sum().backward()
        assert torch.all(torch.isfinite(v_zero_full.grad))
        assert torch.all(v_zero_full.grad == 0)

        v_id = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=dtype, requires_grad=True)
        ops_id = _TensorOps("torch", v_id)
        out_id = _polar_mix(v_id, ((2, 2),), 0.25, ops_id, "torch")
        out_id.sum().backward()
        assert torch.all(torch.isfinite(v_id.grad))


def test_spectral_step_and_distance_aware_qnm_backward_finite_and_accurate():
    """spectral_step and DistanceAwareQNM.step differentiate cleanly on zero & repeated SVs."""
    w, x, y, z = Parameter("w"), Parameter("x"), Parameter("y"), Parameter("z")
    circ = Circuit(
        4,
        (
            Operation("ry", (0,), (w,)),
            Operation("ry", (1,), (x,)),
            Operation("ry", (2,), (y,)),
            Operation("ry", (3,), (z,)),
        ),
    )
    qm = quantum_metric(circ)
    bindings = {p: torch.tensor(0.3, dtype=torch.float64) for p in qm.parameters}

    # Case A: Zero gradient in spectral_step
    g_zero = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    res_a = qm.spectral_step(bindings, g_zero, block_shapes=((2, 2),), backend="torch")
    res_a.step.sum().backward()
    assert torch.all(torch.isfinite(g_zero.grad))
    assert torch.all(g_zero.grad == 0)

    # Case B: Repeated SVs in spectral_step verified against finite differences
    g_id = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.float64, requires_grad=True)
    res_b = qm.spectral_step(bindings, g_id, block_shapes=((2, 2),), backend="torch")
    res_b.step.sum().backward()
    assert torch.all(torch.isfinite(g_id.grad))

    eps = 1e-6
    fd_b = torch.zeros(4, dtype=torch.float64)
    for i in range(4):
        gp = g_id.detach().clone()
        gm = g_id.detach().clone()
        gp[i] += eps
        gm[i] -= eps
        fp = qm.spectral_step(bindings, gp, block_shapes=((2, 2),), backend="torch").step.sum()
        fm = qm.spectral_step(bindings, gm, block_shapes=((2, 2),), backend="torch").step.sum()
        fd_b[i] = (fp - fm) / (2 * eps)
    assert torch.allclose(g_id.grad, fd_b, atol=1e-5, rtol=1e-4)

    # Case C: DistanceAwareQNM.step with repeated SVs and zero gradient
    qnm = DistanceAwareQNM(qm, block_shapes=((2, 2),))
    g_qnm = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.float64, requires_grad=True)
    res_c = qnm.step(bindings, g_qnm, backend="torch")
    res_c.step.sum().backward()
    assert torch.all(torch.isfinite(g_qnm.grad))

    fd_c = torch.zeros(4, dtype=torch.float64)
    for i in range(4):
        gp = g_qnm.detach().clone()
        gm = g_qnm.detach().clone()
        gp[i] += eps
        gm[i] -= eps
        fp = qnm.step(bindings, gp, backend="torch").step.sum()
        fm = qnm.step(bindings, gm, backend="torch").step.sum()
        fd_c[i] = (fp - fm) / (2 * eps)
    assert torch.allclose(g_qnm.grad, fd_c, atol=1e-5, rtol=1e-4)

    g_qnm_zero = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    res_cz = qnm.step(bindings, g_qnm_zero, backend="torch")
    res_cz.step.sum().backward()
    assert torch.all(torch.isfinite(g_qnm_zero.grad))
    assert torch.all(g_qnm_zero.grad == 0)


# ---------------------------------------------------------------------------
# Fix 2: CrossFrameworkQNode.vjp on parameterized noise channels under ZNE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "channel_name",
    ["bit_flip", "phase_flip", "depolarizing", "amplitude_damping", "phase_damping"],
)
def test_qnode_vjp_parameterized_noise_channels_under_zne(channel_name):
    """Parameter-shift VJP under ZNE uses _recipe for all parameterized noise channels."""
    x, y = Parameter("x"), Parameter("y")
    circ = Circuit(
        1,
        (
            Operation("ry", (0,), (x,)),
            Operation("rx", (0,), (0.4,)),
            Operation(channel_name, (0,), (y,)),
        ),
    )
    qnode = CrossFrameworkQNode(
        circ,
        ("Z", "X"),
        param_names=("x", "y"),
        mitigation="zne",
        executor=_ExactExecutor(),
    )
    theta = np.array([0.5, 0.2], dtype=np.float64)
    jac = qnode.jacobian(theta)
    assert jac.shape == (2, 2)
    assert np.all(np.isfinite(jac))

    # Unitary parameter x matches ZNE finite differences exactly
    eps = 1e-6
    tp = theta.copy()
    tm = theta.copy()
    tp[0] += eps
    tm[0] -= eps
    fd_x = (qnode(tp) - qnode(tm)) / (2.0 * eps)
    np.testing.assert_allclose(jac[:, 0], fd_x, atol=1e-5, rtol=1e-4)

    # Channel parameter y matches exact _recipe shift evaluation under ZNE
    from openqml.autodiff.gradients import _recipe

    recipe, absolute = _recipe(channel_name, theta[1])
    assert absolute is True
    expected_y = np.zeros(2, dtype=np.float64)
    for delta, weight in recipe:
        expected_y += weight * qnode(np.array([theta[0], delta], dtype=np.float64))
    np.testing.assert_allclose(jac[:, 1], expected_y, atol=1e-12)


def test_qnode_vjp_damping_channel_boundary_raises():
    """Damping channels at p=1.0 under ZNE raise ValidationError via _recipe."""
    y = Parameter("y")
    circ = Circuit(1, (Operation("amplitude_damping", (0,), (y,)),))
    qnode = CrossFrameworkQNode(
        circ, ("Z",), param_names=("y",), mitigation="zne", executor=_ExactExecutor()
    )
    with pytest.raises(ValidationError, match="below 1"):
        qnode.vjp(np.array([1.0]), np.array([1.0]))


# ---------------------------------------------------------------------------
# Fix 3: torch_apply & as_torch_module shape validation
# ---------------------------------------------------------------------------


def test_torch_apply_shape_validation_and_scalar_handling():
    """torch_apply validates trailing shape and handles 0-D scalars consistently."""
    x, y = Parameter("x"), Parameter("y")
    circ2 = Circuit(
        2,
        (
            Operation("ry", (0,), (x,)),
            Operation("cx", (0, 1), ()),
            Operation("rz", (1,), (y,)),
        ),
    )
    qnode2 = CrossFrameworkQNode(circ2, ("ZI", "IZ"), param_names=("x", "y"))

    with pytest.raises(ValidationError):
        qnode2.torch_apply(torch.tensor([0.5, 0.3, 99.0], dtype=torch.float64))
    with pytest.raises(ValidationError):
        qnode2.torch_apply(torch.tensor([0.5], dtype=torch.float64))
    with pytest.raises(ValidationError):
        qnode2.torch_apply(torch.tensor(0.5, dtype=torch.float64))
    with pytest.raises(ValidationError):
        qnode2.torch_apply(torch.zeros((3, 4), dtype=torch.float64))

    # 1-param QNode accepts 0-D scalar and preserves differentiability
    qnode1 = CrossFrameworkQNode(Circuit(1, (Operation("rx", (0,), (x,)),)), "Z")
    scalar_th = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    out = qnode1.torch_apply(scalar_th)
    assert out.shape == (1,)
    assert torch.allclose(out, torch.tensor([np.cos(0.5)], dtype=torch.float64))
    out.sum().backward()
    assert scalar_th.grad.shape == ()
    assert torch.allclose(scalar_th.grad, torch.tensor(-np.sin(0.5), dtype=torch.float64))

    # Fallback autograd path (ZNE) also validates shape
    qnode2_zne = CrossFrameworkQNode(
        circ2,
        ("ZI",),
        param_names=("x", "y"),
        mitigation="zne",
        executor=_ExactExecutor(),
    )
    with pytest.raises(ValidationError):
        qnode2_zne.torch_apply(torch.tensor([0.5, 0.3, 1.0], dtype=torch.float64))


def test_as_torch_module_init_params_validation():
    """as_torch_module validates init_params shape, finiteness, and real numeric dtype."""
    x, y = Parameter("x"), Parameter("y")
    circ2 = Circuit(2, (Operation("ry", (0,), (x,)), Operation("rz", (1,), (y,))))
    qnode2 = CrossFrameworkQNode(circ2, ("ZI", "IZ"), param_names=("x", "y"))

    with pytest.raises(ValidationError):
        qnode2.as_torch_module(init_params=[0.5, 0.3, 99.0])
    with pytest.raises(ValidationError):
        qnode2.as_torch_module(init_params=[0.5])
    with pytest.raises(ValidationError):
        qnode2.as_torch_module(init_params=[[0.5, 0.3]])
    with pytest.raises(ValidationError):
        qnode2.as_torch_module(init_params=[0.5, float("nan")])
    with pytest.raises(ValidationError):
        qnode2.as_torch_module(init_params=[float("inf"), 0.3])
    with pytest.raises(ValidationError):
        qnode2.as_torch_module(init_params=[True, False])

    mod = qnode2.as_torch_module(init_params=[0.5, 0.3])
    assert mod.theta.shape == (2,)
    assert mod().shape == (2,)


# ---------------------------------------------------------------------------
# Fix 4: 0-parameter batched evaluation (NumPy & PyTorch)
# ---------------------------------------------------------------------------


def test_zero_param_batched_numpy_and_torch():
    """0-parameter QNodes broadcast batched inputs in both NumPy and PyTorch."""
    circ0 = Circuit(1, (Operation("h", (0,), ()),))
    qnode0 = CrossFrameworkQNode(circ0, ("Z", "X"))

    # NumPy unbatched, 2D batched, 3D batched, empty batch
    np.testing.assert_allclose(qnode0(np.zeros(0)), [0.0, 1.0], atol=1e-12)
    out_np = qnode0(np.zeros((3, 0)))
    assert out_np.shape == (3, 2)
    np.testing.assert_allclose(out_np, np.tile([0.0, 1.0], (3, 1)), atol=1e-12)
    assert qnode0(np.zeros((2, 3, 0))).shape == (2, 3, 2)
    assert qnode0(np.zeros((0, 0))).shape == (0, 2)

    with pytest.raises(ValidationError):
        qnode0(np.zeros((3, 1)))
    with pytest.raises(ValidationError):
        qnode0(np.array(0.0))

    # PyTorch unbatched and batched with gradient flow
    th0 = torch.zeros((3, 0), dtype=torch.float64, requires_grad=True)
    out_th = qnode0.torch_apply(th0)
    assert out_th.shape == (3, 2)
    assert torch.allclose(out_th, torch.tensor([[0.0, 1.0]] * 3, dtype=torch.float64), atol=1e-12)
    out_th.sum().backward()
    assert th0.grad.shape == (3, 0)

    assert qnode0.torch_apply(torch.zeros((0,), dtype=torch.float64)).shape == (2,)
    assert qnode0.torch_apply(torch.zeros((2, 3, 0), dtype=torch.float64)).shape == (2, 3, 2)

    with pytest.raises(ValidationError):
        qnode0.torch_apply(torch.zeros((3, 1), dtype=torch.float64))
    with pytest.raises(ValidationError):
        qnode0.torch_apply(torch.tensor(0.0, dtype=torch.float64))


# ---------------------------------------------------------------------------
# Fix 5: Reject boolean coercion in NumPy paths
# ---------------------------------------------------------------------------


def test_qnode_numpy_rejects_boolean_inputs():
    """_binding, _eval_numpy, and vjp reject boolean (and complex) inputs with ValidationError."""
    x, y = Parameter("x"), Parameter("y")
    circ = Circuit(2, (Operation("ry", (0,), (x,)), Operation("rz", (1,), (y,))))
    qnode = CrossFrameworkQNode(circ, ("ZI", "IZ"), param_names=("x", "y"))

    with pytest.raises(ValidationError):
        qnode._binding(np.array([True, False]))
    with pytest.raises(ValidationError):
        qnode(np.array([True, False]))
    with pytest.raises(ValidationError):
        qnode([True, False])
    with pytest.raises(ValidationError):
        qnode.vjp(np.array([True, False]), np.array([1.0, 0.0]))
    with pytest.raises(ValidationError):
        qnode.vjp(np.array([0.5, 0.3]), np.array([True, False]))
    with pytest.raises(ValidationError):
        qnode(np.array([0.5 + 1j, 0.3 + 0j]))

    # Integer and float inputs remain accepted
    out_int = qnode(np.array([0, 1], dtype=np.int64))
    assert out_int.shape == (2,)
    g_int = qnode.vjp(np.array([0, 1], dtype=np.int64), np.array([1, 0], dtype=np.int64))
    assert g_int.shape == (2,)
