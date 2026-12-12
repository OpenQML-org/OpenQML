"""Round-8 regression tests for GPU Triton, device ops, MPS layer, and interface fixes."""

from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest
import torch

from openqml.ir import Circuit, Parameter, PauliString
from openqml.qml.interfaces._spec import numeric_jvp, numeric_vjp
from openqml.qml.interfaces.torch import QuantumLayer
from openqml.qml.mps_layer import (
    MPSEntanglementReport,
    MPSQuantumLayer,
    jax_mps_jvp_layer,
    jax_mps_layer,
)
from openqml.sim import _device_ops
from openqml.sim._device_ops import (
    apply_device_density_channel,
    apply_device_mps_1q_site,
    apply_device_phase_table,
    contract_device_mps_2q_gate,
    device_pauli_expectations,
    device_state_density_fidelity_batch,
    execute_device_adjoint_vjp_tape,
    execute_device_gate_tape,
    mps_local_expectation_device,
)


def _sample_mps_circuit():
    x0, x1, w0, w1, w2 = [Parameter(n) for n in ("x0", "x1", "w0", "w1", "w2")]
    circuit = Circuit(2).ry(x0, 0).ry(x1, 1).cx(0, 1).rz(w0, 0).ry(w1, 1).cx(1, 0).rx(w2, 0)
    observables = (PauliString("ZI"), PauliString("IZ"))
    return circuit, observables, ("x0", "x1"), ("w0", "w1", "w2")


def _cpu_pauli_reference(state: torch.Tensor, words: list[str]) -> torch.Tensor:
    with patch.dict(os.environ, {"TRITON_INTERPRET": "0"}):
        with patch.object(_device_ops, "supports_device_kernel", return_value=False):
            return device_pauli_expectations(state, words)


@pytest.fixture
def triton_interpreter():
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires Triton interpreter mode at process startup.")
    pytest.importorskip("triton", minversion="3.4")


# ---------------------------------------------------------------------------
# Defect 1: device_pauli_expectations mixed flip masks (1D, 2D, grad/non-grad)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(4,), (3, 4)])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_device_pauli_expectations_mixed_flip_masks_forward_and_backward(
    shape, dtype, triton_interpreter
):
    rng = np.random.default_rng(123)
    arr = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    arr = arr / np.linalg.norm(arr, axis=-1, keepdims=True)
    words = ["ZI", "XI", "YY", "IZ", "XZ"]

    # Non-grad parity under TRITON_INTERPRET=1
    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        s_triton = torch.tensor(arr, dtype=dtype)
        out_triton = device_pauli_expectations(s_triton, words)
    out_cpu = _cpu_pauli_reference(torch.tensor(arr, dtype=dtype), words)
    atol = 1e-5 if dtype == torch.complex64 else 1e-10
    assert out_triton.shape == out_cpu.shape
    assert torch.allclose(out_triton, out_cpu, atol=atol, rtol=atol)

    # Grad-enabled parity (forward + backward) under TRITON_INTERPRET=1
    weights = torch.tensor([0.3, -1.2, 0.7, 0.5, -0.4], dtype=out_cpu.dtype)
    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        s_grad_triton = torch.tensor(arr, dtype=dtype, requires_grad=True)
        res_triton = device_pauli_expectations(s_grad_triton, words)
        (res_triton * weights).sum().backward()

    s_grad_cpu = torch.tensor(arr, dtype=dtype, requires_grad=True)
    res_cpu = _cpu_pauli_reference(s_grad_cpu, words)
    (res_cpu * weights).sum().backward()

    assert torch.allclose(res_triton.detach(), res_cpu.detach(), atol=atol, rtol=atol)
    assert s_grad_triton.grad is not None
    assert torch.allclose(s_grad_triton.grad, s_grad_cpu.grad, atol=atol, rtol=atol)


def test_device_pauli_expectations_single_word_and_empty_under_triton(triton_interpreter):
    rng = np.random.default_rng(7)
    arr = rng.normal(size=4) + 1j * rng.normal(size=4)
    arr = arr / np.linalg.norm(arr)
    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        s = torch.tensor(arr, dtype=torch.complex128, requires_grad=True)
        val = device_pauli_expectations(s, "XZ")
        val.backward()
        empty = device_pauli_expectations(s.detach(), [])
    ref_s = torch.tensor(arr, dtype=torch.complex128, requires_grad=True)
    ref_val = _cpu_pauli_reference(ref_s, "XZ")
    ref_val.backward()
    assert torch.allclose(val.detach(), ref_val.detach(), atol=1e-10)
    assert torch.allclose(s.grad, ref_s.grad, atol=1e-10)
    assert empty.shape == (0,)


# ---------------------------------------------------------------------------
# Defect 2: Secondary-input requires_grad guards on Triton dispatch wrappers
# ---------------------------------------------------------------------------


def test_triton_dispatch_wrappers_fallback_when_secondary_input_requires_grad(triton_interpreter):
    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        # 1. device_state_density_fidelity_batch: rho.requires_grad
        states = torch.eye(4, dtype=torch.complex128)[:2]
        rho = torch.eye(4, dtype=torch.complex128, requires_grad=True)
        assert device_state_density_fidelity_batch(states, rho) is None

        # 2. execute_device_gate_tape: stacked Tensor and sequence of Tensors
        psi = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.complex128)
        mat_grad = torch.eye(2, dtype=torch.complex128, requires_grad=True)
        mat_nograd = torch.eye(2, dtype=torch.complex128)
        assert (
            execute_device_gate_tape(
                psi,
                torch.tensor([1], dtype=torch.int32),
                torch.tensor([[0]], dtype=torch.int32),
                mat_grad.unsqueeze(0),
            )
            is None
        )
        assert (
            execute_device_gate_tape(
                psi,
                torch.tensor([1, 1], dtype=torch.int32),
                torch.tensor([[0], [1]], dtype=torch.int32),
                [mat_nograd, mat_grad],
            )
            is None
        )

        # 2b. execute_device_adjoint_vjp_tape: inv_matrices.requires_grad
        costate = psi.clone()
        assert (
            execute_device_adjoint_vjp_tape(
                psi,
                costate,
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
                torch.tensor([[0]], dtype=torch.int32),
                [mat_grad],
            )
            is None
        )

        # 3. apply_device_mps_1q_site: matrix.requires_grad
        site = torch.zeros((1, 2, 1), dtype=torch.complex128)
        site[0, 0, 0] = 1.0
        assert apply_device_mps_1q_site(site, mat_grad) is None

        # 4. contract_device_mps_2q_gate: matrix.requires_grad
        mat4_grad = torch.eye(4, dtype=torch.complex128, requires_grad=True)
        assert contract_device_mps_2q_gate(site, site, mat4_grad) is None

        # 5. apply_device_phase_table: phases.requires_grad
        phases = torch.ones(2, dtype=torch.complex128, requires_grad=True)
        assert apply_device_phase_table(psi, (0,), phases) is None

        # 6. mps_local_expectation_device: op_matrix.requires_grad
        assert mps_local_expectation_device([site, site], [site, site], 0, 0, mat_grad) is None

        # Under torch.no_grad(), secondary requires_grad does NOT block dispatch
        with torch.no_grad():
            res = apply_device_mps_1q_site(site, mat_grad)
            assert res is not None


# ---------------------------------------------------------------------------
# Defect 3: torch.func 1st & 2nd order AD on MPSQuantumLayer
# ---------------------------------------------------------------------------


def _finite_diff_hessian(fn, w: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    n = w.numel()
    h = torch.zeros((n, n), dtype=w.dtype)
    for i in range(n):
        ei = torch.zeros_like(w)
        ei[i] = eps
        for j in range(i, n):
            ej = torch.zeros_like(w)
            ej[j] = eps
            f_pp = fn(w + ei + ej)
            f_pm = fn(w + ei - ej)
            f_mp = fn(w - ei + ej)
            f_mm = fn(w - ei - ej)
            val = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps * eps)
            h[i, j] = val
            h[j, i] = val
    return h


def test_mps_quantum_layer_torch_func_first_and_second_order_ad():
    circuit, obs, in_params, w_params = _sample_mps_circuit()
    layer = MPSQuantumLayer(
        circuit,
        obs,
        input_parameters=in_params,
        weight_parameters=w_params,
        dtype=torch.float64,
    )
    x = torch.tensor([0.3, -0.5], dtype=torch.float64)
    w = torch.tensor([0.2, -0.4, 0.7], dtype=torch.float64)

    def fn_vec(ww):
        return layer.functional(ww, x)

    def fn_scalar(ww):
        return layer.functional(ww, x).sum()

    # First-order jacrev / jacfwd parity
    j_rev = torch.func.jacrev(fn_vec)(w)
    j_fwd = torch.func.jacfwd(fn_vec)(w)
    assert torch.allclose(j_rev, j_fwd, atol=1e-7, rtol=1e-7)

    # Second-order scalar Hessian across all 4 torch.func compositions
    h_fd = _finite_diff_hessian(fn_scalar, w)
    h_hess = torch.func.hessian(fn_scalar)(w)
    h_fwd_rev = torch.func.jacfwd(torch.func.jacrev(fn_scalar))(w)
    h_rev_rev = torch.func.jacrev(torch.func.jacrev(fn_scalar))(w)
    h_rev_fwd = torch.func.jacrev(torch.func.jacfwd(fn_scalar))(w)

    for candidate in (h_hess, h_fwd_rev, h_rev_rev, h_rev_fwd):
        assert candidate.shape == (3, 3)
        assert torch.allclose(candidate, h_fd, atol=1e-5, rtol=1e-4)

    # Second-order vector-valued Jacobian-of-Jacobian across all 3 compositions
    jj_fwd_rev = torch.func.jacfwd(torch.func.jacrev(fn_vec))(w)
    jj_rev_rev = torch.func.jacrev(torch.func.jacrev(fn_vec))(w)
    jj_rev_fwd = torch.func.jacrev(torch.func.jacfwd(fn_vec))(w)
    assert jj_fwd_rev.shape == (2, 3, 3)
    assert torch.allclose(jj_fwd_rev, jj_rev_rev, atol=1e-7, rtol=1e-7)
    assert torch.allclose(jj_fwd_rev, jj_rev_fwd, atol=1e-7, rtol=1e-7)

    # Also test second-order differentiation w.r.t. inputs x
    def fn_x(xx):
        return layer.functional(w, xx).sum()

    hx_fd = _finite_diff_hessian(fn_x, x)
    hx_hess = torch.func.hessian(fn_x)(x)
    hx_rev_rev = torch.func.jacrev(torch.func.jacrev(fn_x))(x)
    hx_rev_fwd = torch.func.jacrev(torch.func.jacfwd(fn_x))(x)
    for candidate in (hx_hess, hx_rev_rev, hx_rev_fwd):
        assert torch.allclose(candidate, hx_fd, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# Defect 4: Integer inputs not truncated to zeros in PyTorch & JAX MPS layers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("int_dtype", [torch.int32, torch.int64])
def test_mps_quantum_layer_integer_input_promotion_pytorch(int_dtype):
    circuit, obs, in_params, w_params = _sample_mps_circuit()
    layer = MPSQuantumLayer(
        circuit,
        obs,
        input_parameters=in_params,
        weight_parameters=w_params,
        dtype=torch.float32,
    )
    x_int = torch.tensor([1, 2], dtype=int_dtype)
    x_flt = x_int.to(torch.float32)

    out_int = layer(x_int)
    out_flt = layer(x_flt)
    assert out_int.is_floating_point()
    assert out_int.dtype == torch.float32
    assert torch.allclose(out_int, out_flt, atol=1e-6)
    assert float(out_int.detach().abs().max()) > 1e-2

    # Ensure backward w.r.t. weights works cleanly with integer x
    out_int.sum().backward()
    assert layer.weights.grad is not None
    assert float(layer.weights.grad.abs().max()) > 1e-3


def test_jax_mps_layers_integer_input_promotion():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    circuit, obs, in_params, w_params = _sample_mps_circuit()
    vjp_fn = jax_mps_layer(circuit, obs, input_parameters=in_params, weight_parameters=w_params)
    jvp_fn = jax_mps_jvp_layer(circuit, obs, input_parameters=in_params, weight_parameters=w_params)

    x_int = jnp.array([1, 2], dtype=jnp.int32)
    x_flt = x_int.astype(jnp.float32)
    w = jnp.array([0.2, -0.4, 0.7], dtype=jnp.float32)

    out_vjp_int = vjp_fn(x_int, w)
    out_vjp_flt = vjp_fn(x_flt, w)
    assert jnp.issubdtype(out_vjp_int.dtype, jnp.floating)
    assert np.allclose(np.asarray(out_vjp_int), np.asarray(out_vjp_flt), atol=1e-6)
    assert float(np.max(np.abs(np.asarray(out_vjp_int)))) > 1e-2

    out_jvp_int = jvp_fn(x_int, w)
    out_jvp_flt = jvp_fn(x_flt, w)
    assert jnp.issubdtype(out_jvp_int.dtype, jnp.floating)
    assert np.allclose(np.asarray(out_jvp_int), np.asarray(out_jvp_flt), atol=1e-6)

    # Differentiation w.r.t. weights when x is integer
    g_vjp = jax.grad(lambda ww: jnp.sum(vjp_fn(x_int, ww)))(w)
    g_vjp_ref = jax.grad(lambda ww: jnp.sum(vjp_fn(x_flt, ww)))(w)
    assert np.allclose(np.asarray(g_vjp), np.asarray(g_vjp_ref), atol=1e-5)

    j_jvp = jax.jacfwd(lambda ww: jvp_fn(x_int, ww))(w)
    j_jvp_ref = jax.jacfwd(lambda ww: jvp_fn(x_flt, ww))(w)
    assert np.allclose(np.asarray(j_jvp), np.asarray(j_jvp_ref), atol=1e-5)


# ---------------------------------------------------------------------------
# Defect 5: numeric_vjp and numeric_jvp do not truncate integer inputs to zeros
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("int_dtype", [np.int32, np.int64])
def test_numeric_vjp_and_jvp_integer_inputs_preserve_float_gradients(int_dtype):
    circuit, obs, in_params, w_params = _sample_mps_circuit()
    layer = QuantumLayer(
        circuit,
        input_parameters=in_params,
        weight_parameters=w_params,
        observables=obs,
        backend="numpy",
    )
    x_int = np.array([1, 2], dtype=int_dtype)
    x_flt = x_int.astype(np.float64)
    w = np.array([0.2, -0.4, 0.7], dtype=np.float64)
    cot = np.array([1.0, -0.5], dtype=np.float64)

    dw_int, dx_int = numeric_vjp(layer, w, x_int, cot)
    dw_flt, dx_flt = numeric_vjp(layer, w, x_flt, cot)
    assert np.issubdtype(dx_int.dtype, np.floating)
    assert np.issubdtype(dw_int.dtype, np.floating)
    assert np.allclose(dx_int, dx_flt, atol=1e-10)
    assert np.allclose(dw_int, dw_flt, atol=1e-10)
    assert float(np.max(np.abs(dx_int))) > 1e-2

    tx = np.array([0.5, -0.25], dtype=np.float64)
    tw = np.array([0.1, 0.2, -0.3], dtype=np.float64)
    jvp_int = numeric_jvp(layer, w, x_int, tw, tx)
    jvp_flt = numeric_jvp(layer, w, x_flt, tw, tx)
    assert np.issubdtype(jvp_int.dtype, np.floating)
    assert np.allclose(jvp_int, jvp_flt, atol=1e-10)
    assert float(np.max(np.abs(jvp_int))) > 1e-2


def test_numeric_vjp_and_jvp_preserve_float32_and_float64():
    circuit, obs, in_params, w_params = _sample_mps_circuit()
    layer = QuantumLayer(
        circuit,
        input_parameters=in_params,
        weight_parameters=w_params,
        observables=obs,
        backend="numpy",
    )
    for dt in (np.float32, np.float64):
        x = np.array([0.3, -0.5], dtype=dt)
        w = np.array([0.2, -0.4, 0.7], dtype=dt)
        cot = np.array([1.0, 0.5], dtype=dt)
        dw, dx = numeric_vjp(layer, w, x, cot)
        assert dw.dtype == dt
        assert dx.dtype == dt
        jvp_out = numeric_jvp(layer, w, x, np.ones_like(w), np.ones_like(x))
        assert jvp_out.dtype == dt


# ---------------------------------------------------------------------------
# Defect 6: apply_device_density_channel returns None on 3D batched density matrices
# ---------------------------------------------------------------------------


def test_apply_device_density_channel_3d_batched_fallback(triton_interpreter):
    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        rho_3d = torch.eye(4, dtype=torch.complex128).unsqueeze(0).repeat(2, 1, 1) / 4.0
        assert apply_device_density_channel(rho_3d, "depolarizing", 0, 0.1, 2) is None
        assert apply_device_density_channel(rho_3d, "amplitude_damping", 0, 0.1, 2) is None
        assert apply_device_density_channel(rho_3d, "phase_damping", 0, 0.1, 2) is None

        # Also check 3D with batch size 1 and 2D with wrong numel
        rho_3d_b1 = torch.eye(4, dtype=torch.complex128).unsqueeze(0) / 4.0
        assert apply_device_density_channel(rho_3d_b1, "depolarizing", 0, 0.1, 2) is None
        rho_2d_batched = torch.eye(4, dtype=torch.complex128).reshape(1, 16).repeat(2, 1) / 4.0
        assert apply_device_density_channel(rho_2d_batched, "depolarizing", 0, 0.1, 2) is None

        # Single 2D density matrix still dispatches cleanly
        rho_2d = torch.eye(4, dtype=torch.complex128) / 4.0
        out_2d = apply_device_density_channel(rho_2d, "depolarizing", 0, 0.1, 2)
        assert out_2d is not None
        assert out_2d.shape == (4, 4)


# ---------------------------------------------------------------------------
# Defect 7: MPSQuantumLayer.entanglement_report on grad-enabled Torch tensors
# ---------------------------------------------------------------------------


def test_mps_quantum_layer_entanglement_report_grad_enabled_tensor():
    circuit, obs, in_params, w_params = _sample_mps_circuit()
    layer = MPSQuantumLayer(
        circuit,
        obs,
        input_parameters=in_params,
        weight_parameters=w_params,
        dtype=torch.float64,
    )
    x_grad = torch.tensor([0.3, -0.5], dtype=torch.float64, requires_grad=True)
    report_grad = layer.entanglement_report(x_grad)
    report_np = layer.entanglement_report([0.3, -0.5])
    assert isinstance(report_grad, MPSEntanglementReport)
    assert np.isclose(
        report_grad.max_von_neumann_entropy, report_np.max_von_neumann_entropy, atol=1e-10
    )
    assert report_grad.peak_bond_dimension == report_np.peak_bond_dimension


def test_mps_layer_no_grad_hvp_empty_vmap_and_cuda_graph_guard():
    """MPSQuantumLayer handles no_grad hvp/hessian, empty vmap batches, and CUDA Graph capture."""
    from unittest.mock import patch

    from openqml.errors import ResourceError
    from openqml.qml.mps_layer import build_mps_brickwall_circuit

    circ, in_p, w_p = build_mps_brickwall_circuit(2, 1, 2)
    layer = MPSQuantumLayer(
        circ,
        [PauliString("ZI")],
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=4,
        dtype=torch.float64,
    )
    x = torch.tensor([0.2, -0.4], dtype=torch.float64)
    v = torch.ones_like(layer.weights)

    with torch.no_grad():
        hv = layer.hvp(x, v)
        hess = layer.hessian(x)
    assert hv.shape == layer.weights.shape and torch.isfinite(hv).all()
    assert (
        hess.shape == (layer.weights.numel(), layer.weights.numel()) and torch.isfinite(hess).all()
    )

    # Empty vmap batch_size == 0 preserves autograd graph and backward()
    x_empty = torch.empty((0, 2), dtype=torch.float64, requires_grad=True)
    w_empty = layer.weights.detach().clone().requires_grad_(True)
    out_empty = torch.func.vmap(lambda xi: layer.functional(w_empty, xi))(x_empty)
    assert out_empty.shape == (0, 1) and out_empty.requires_grad
    out_empty.sum().backward()
    assert x_empty.grad is not None and x_empty.grad.shape == (0, 2)
    assert w_empty.grad is not None and torch.equal(w_empty.grad, torch.zeros_like(w_empty))

    # CUDA Graph capture guard raises ResourceError
    with (
        patch("openqml.qml.mps_layer._torch_capturing", return_value=True),
        pytest.raises(ResourceError, match="CUDA Graph capture"),
    ):
        layer(x)


def test_torch_interfaces_autocast_fp64_and_device_validation():
    """QuantumConv2d preserves fp64 under autocast; channel/lindblad/hybrid check devices."""
    from openqml.errors import ValidationError
    from openqml.qml.channels import QuantumChannelPlan
    from openqml.qml.interfaces.torch import (
        ChannelLayer,
        HyperQuantumAdapter,
        LindbladLayer,
        QuantumConv2d,
    )
    from openqml.qml.lindblad import LindbladPlan

    # QuantumConv2d preserves float64 under bfloat16 autocast
    conv = QuantumConv2d(1, 2, kernel_size=2, stride=2, num_qubits=2, depth=1, dtype=torch.float64)
    x64 = torch.randn(1, 1, 4, 4, dtype=torch.float64)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y64 = conv(x64)
    assert y64.dtype == torch.float64

    # ChannelLayer preserves complex128 under bfloat16 autocast and validates device
    ch = ChannelLayer(
        QuantumChannelPlan(memory_qubits=1, environment_qubits=1, depth=1), dtype=torch.float32
    )
    rho = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.complex128)
    ctrl = torch.tensor([0.3], dtype=torch.float32)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        rho_out = ch(rho, ctrl)
    assert rho_out.dtype == torch.complex128
    with pytest.raises(ValidationError, match="same device"):
        ch(torch.empty((2, 2), dtype=torch.complex128, device="meta"), ctrl)
    with pytest.raises(ValidationError, match="same device"):
        ch(rho, torch.empty((1,), dtype=torch.float32, device="meta"))
    with pytest.raises(ValidationError, match="real numbers"):
        ch(rho, torch.tensor([0.3 + 1.0j], dtype=torch.complex64))
    with pytest.raises(ValidationError, match="real numbers"):
        ch(rho, torch.tensor([True], dtype=torch.bool))

    # LindbladLayer validates state/durations/mask devices
    lplan = LindbladPlan(
        num_qubits=1,
        hamiltonians=(PauliString("X"),),
        pauli_jumps=(PauliString("Z"),),
        observables=(PauliString("Z"),),
    )
    llayer = LindbladLayer(lplan, input_features=2, dtype=torch.float32)
    lctrl = torch.randn(1, 2, 2, dtype=torch.float32)
    with pytest.raises(ValidationError, match="same device"):
        llayer(lctrl, state=torch.empty((1, 2, 2), dtype=torch.complex64, device="meta"))
    with pytest.raises(ValidationError, match="same device"):
        llayer(lctrl, durations=torch.empty((1, 2), dtype=torch.float32, device="meta"))
    with pytest.raises(ValidationError, match="same device"):
        llayer(lctrl, mask=torch.empty((1, 2), dtype=torch.bool, device="meta"))

    # HyperQuantumAdapter._metric validates device
    adapter = HyperQuantumAdapter(4, num_qubits=4, rank=2, dtype=torch.float32)
    with pytest.raises(ValidationError, match="same device"):
        adapter._metric(
            torch.empty((2, 4), dtype=torch.float32, device="meta"),
            dict(adapter.encoder.named_parameters()),
        )
