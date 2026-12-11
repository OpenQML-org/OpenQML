"""Regression tests for Round-9 GPU compute kernel, Triton phase, and CUDA/cuQuantum fixes."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
import torch

import openqml as oq
from openqml.compute.kernel import ComputeKernel, ComputePolicy
from openqml.errors import ResourceError, ValidationError
from openqml.runtime.backends import ExecutionOptions
from openqml.sim._cuda import CUDABackend, _fp32_angles
from openqml.sim._cuquantum import CuQuantumBackend


def _reference_diagonal_forward(
    psi: torch.Tensor,
    angles: torch.Tensor,
    terms: tuple[tuple[int, int, int, int, float, float], ...],
) -> torch.Tensor:
    """Pure PyTorch differentiable reference for launch_diagonal."""
    size = psi.shape[-1]
    index = torch.arange(size, device=psi.device, dtype=torch.int64)
    angles_b = torch.broadcast_to(angles, psi.shape[:-1] + (angles.shape[-1],))
    total_phase = torch.zeros(psi.shape, device=psi.device, dtype=psi.real.dtype)
    fixed_real = torch.ones((size,), device=psi.device, dtype=psi.real.dtype)
    fixed_imag = torch.zeros((size,), device=psi.device, dtype=psi.real.dtype)

    for ones, a, b, angle_idx, fr, fi in terms:
        selected = (index & ones) == ones
        if a:
            negative = ((index & a) == 0) == ((index & b) == 0)
        else:
            negative = torch.zeros_like(selected)
        sign = torch.where(selected, torch.where(negative, -1.0, 1.0), 0.0).to(psi.real.dtype)
        if angle_idx >= 0:
            theta = angles_b[..., angle_idx : angle_idx + 1].to(psi.real.dtype)
            total_phase = total_phase + theta * sign
        else:
            c = torch.where(selected, torch.as_tensor(fr, dtype=psi.real.dtype), 1.0)
            s = torch.where(
                selected,
                torch.where(
                    negative,
                    -torch.as_tensor(fi, dtype=psi.real.dtype),
                    torch.as_tensor(fi, dtype=psi.real.dtype),
                ),
                0.0,
            )
            fixed_real, fixed_imag = (
                fixed_real * c - fixed_imag * s,
                fixed_real * s + fixed_imag * c,
            )

    rot = torch.polar(torch.ones_like(total_phase), total_phase)
    fixed = torch.complex(fixed_real, fixed_imag)
    return psi * rot * fixed


def _require_triton_interpret():
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires TRITON_INTERPRET=1 on CPU")


# ---------------------------------------------------------------------------
# Fix 1: Duplicate angle gradient accumulation in _triton_phase._diagonal_run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cdtype", "rdtype", "atol"),
    [
        (torch.complex128, torch.float64, 1e-11),
        (torch.complex64, torch.float32, 1e-4),
    ],
)
@pytest.mark.parametrize("size", [16, 300])
def test_triton_phase_accumulates_duplicate_angle_gradients(
    cdtype, rdtype, atol, size, launch_diagonal
):
    _require_triton_interpret()
    gen = torch.Generator().manual_seed(42)
    batch = 3
    psi = torch.complex(
        torch.randn((batch, size), generator=gen, dtype=rdtype),
        torch.randn((batch, size), generator=gen, dtype=rdtype),
    ).to(cdtype)
    grad_out = torch.complex(
        torch.randn((batch, size), generator=gen, dtype=rdtype),
        torch.randn((batch, size), generator=gen, dtype=rdtype),
    ).to(cdtype)
    angles = torch.randn((batch, 3), generator=gen, dtype=rdtype, requires_grad=True)

    # Terms 0, 1, and 3 all share angle index 0; term 2 uses angle index 2; angle index 1 is unused.
    terms = (
        (1, 0, 0, 0, 1.0, 0.0),
        (2, 1, 2, 0, 1.0, 0.0),
        (4, 0, 0, 2, 1.0, 0.0),
        (3, 2, 4, 0, 1.0, 0.0),
    )

    out, _ = launch_diagonal(psi, angles.detach(), terms)
    dx, grad_angles = launch_diagonal(
        grad_out,
        angles.detach(),
        terms,
        result=out,
        state_grad=True,
        angle_grad=True,
        inverse=True,
    )

    psi_ref = psi.clone().detach().requires_grad_(True)
    out_ref = _reference_diagonal_forward(psi_ref, angles, terms)
    loss = (out_ref.real * grad_out.real + out_ref.imag * grad_out.imag).sum()
    dx_ref, grad_angles_ref = torch.autograd.grad(loss, (psi_ref, angles))

    torch.testing.assert_close(out, out_ref.detach(), atol=atol, rtol=atol)
    torch.testing.assert_close(dx, dx_ref, atol=atol, rtol=atol)
    torch.testing.assert_close(grad_angles, grad_angles_ref, atol=atol, rtol=atol)


def test_triton_phase_duplicate_angle_gradients_with_broadcasted_angles(launch_diagonal):
    _require_triton_interpret()
    gen = torch.Generator().manual_seed(7)
    psi = torch.complex(
        torch.randn((2, 3, 64), generator=gen, dtype=torch.float64),
        torch.randn((2, 3, 64), generator=gen, dtype=torch.float64),
    )
    grad_out = torch.complex(
        torch.randn((2, 3, 64), generator=gen, dtype=torch.float64),
        torch.randn((2, 3, 64), generator=gen, dtype=torch.float64),
    )
    angles_1d = torch.randn((2,), generator=gen, dtype=torch.float64, requires_grad=True)

    # Both terms reference angle index 0.
    terms = (
        (1, 0, 0, 0, 1.0, 0.0),
        (2, 1, 4, 0, 1.0, 0.0),
    )

    out, _ = launch_diagonal(psi, angles_1d.detach(), terms)
    _, grad_angles = launch_diagonal(
        grad_out,
        angles_1d.detach(),
        terms,
        result=out,
        state_grad=False,
        angle_grad=True,
        inverse=True,
    )

    out_ref = _reference_diagonal_forward(psi, angles_1d, terms)
    loss = (out_ref.real * grad_out.real + out_ref.imag * grad_out.imag).sum()
    (grad_angles_ref,) = torch.autograd.grad(loss, (angles_1d,))

    assert grad_angles.shape == angles_1d.shape
    torch.testing.assert_close(grad_angles, grad_angles_ref, atol=1e-11, rtol=1e-11)
    assert float(grad_angles[1]) == 0.0


# ---------------------------------------------------------------------------
# Fix 2: Zero-initialized partial buffer for unused angle slots
# ---------------------------------------------------------------------------


def test_launch_diagonal_unused_angle_slots_are_deterministically_zero(launch_diagonal):
    _require_triton_interpret()
    gen = torch.Generator().manual_seed(123)
    # Allocate and free a non-zero buffer to encourage dirty allocator pages if new_empty were used.
    dirty = torch.full((4, 6, 4), 12345.6789, dtype=torch.float64)
    del dirty

    psi = torch.complex(
        torch.randn((4, 300), generator=gen, dtype=torch.float64),
        torch.randn((4, 300), generator=gen, dtype=torch.float64),
    )
    grad_out = torch.complex(
        torch.randn((4, 300), generator=gen, dtype=torch.float64),
        torch.randn((4, 300), generator=gen, dtype=torch.float64),
    )
    angles = torch.randn((4, 6), generator=gen, dtype=torch.float64, requires_grad=True)
    # Only angle indices 1 and 4 are used; 0, 2, 3, 5 are unused.
    terms = (
        (1, 0, 0, 1, 1.0, 0.0),
        (2, 0, 0, 4, 1.0, 0.0),
    )

    out, _ = launch_diagonal(psi, angles.detach(), terms)
    _, grad_angles = launch_diagonal(
        grad_out,
        angles.detach(),
        terms,
        result=out,
        state_grad=False,
        angle_grad=True,
        inverse=True,
    )

    for unused_idx in (0, 2, 3, 5):
        assert torch.equal(grad_angles[:, unused_idx], torch.zeros(4, dtype=torch.float64))

    out_ref = _reference_diagonal_forward(psi, angles, terms)
    loss = (out_ref.real * grad_out.real + out_ref.imag * grad_out.imag).sum()
    (grad_angles_ref,) = torch.autograd.grad(loss, (angles,))
    torch.testing.assert_close(grad_angles, grad_angles_ref, atol=1e-11, rtol=1e-11)


# ---------------------------------------------------------------------------
# Fix 3: Result validation in launch_diagonal(..., angle_grad=True)
# ---------------------------------------------------------------------------


def test_launch_diagonal_angle_grad_validates_result(launch_diagonal):
    psi = torch.ones((2, 8), dtype=torch.complex128)
    angles = torch.zeros((2, 1), dtype=torch.float64)
    terms = ((1, 0, 0, 0, 1.0, 0.0),)

    # result=None
    with pytest.raises(ValueError, match="result"):
        launch_diagonal(psi, angles, terms, result=None, angle_grad=True)

    # result not a torch.Tensor
    with pytest.raises(ValueError, match="result"):
        launch_diagonal(
            psi, angles, terms, result=np.ones((2, 8), dtype=np.complex128), angle_grad=True
        )

    # result not complex
    with pytest.raises(ValueError, match="result"):
        launch_diagonal(
            psi, angles, terms, result=torch.ones((2, 8), dtype=torch.float64), angle_grad=True
        )

    # result wrong shape
    with pytest.raises(ValueError, match="result"):
        launch_diagonal(
            psi, angles, terms, result=torch.ones((2, 4), dtype=torch.complex128), angle_grad=True
        )

    # result wrong device (meta vs cpu)
    with pytest.raises(ValueError, match="result"):
        launch_diagonal(
            psi,
            angles,
            terms,
            result=torch.empty((2, 8), dtype=torch.complex128, device="meta"),
            angle_grad=True,
        )

    # Empty data with angle_grad=True still validates result
    empty_psi = torch.empty((0, 8), dtype=torch.complex128)
    with pytest.raises(ValueError, match="result"):
        launch_diagonal(empty_psi, angles[:0], terms, result=None, angle_grad=True)


# ---------------------------------------------------------------------------
# Fix 4: Empty-tensor fast path returns grad_angles with data.real.dtype & data.device
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data_dtype", "angles_dtype", "expected_grad_dtype"),
    [
        (torch.complex64, torch.float64, torch.float32),
        (torch.complex128, torch.float32, torch.float64),
        (torch.complex64, torch.int64, torch.float32),
    ],
)
@pytest.mark.parametrize("shape", [(0, 8), (2, 0)])
def test_launch_diagonal_empty_tensor_grad_angles_dtype_and_device(
    data_dtype, angles_dtype, expected_grad_dtype, shape, launch_diagonal
):
    data = torch.empty(shape, dtype=data_dtype)
    result = torch.empty(shape, dtype=data_dtype)
    angles = torch.zeros((shape[0], 3), dtype=angles_dtype)
    terms = ((1, 0, 0, 0, 1.0, 0.0),)

    out, grad_angles = launch_diagonal(
        data, angles, terms, result=result, state_grad=True, angle_grad=True
    )
    assert out.shape == shape
    assert out.dtype == data_dtype
    assert grad_angles is not None
    assert grad_angles.shape == angles.shape
    assert grad_angles.dtype == expected_grad_dtype
    assert grad_angles.device == data.device
    assert torch.equal(grad_angles, torch.zeros_like(grad_angles))

    out_fwd, grad_none = launch_diagonal(data, angles, terms, state_grad=True, angle_grad=False)
    assert out_fwd.shape == shape
    assert grad_none is None


# ---------------------------------------------------------------------------
# Fix 5: ComputeKernel.einsum and ComputeKernel.matmul on mixed Torch + NumPy
# ---------------------------------------------------------------------------


def test_compute_kernel_matmul_mixed_torch_and_numpy_preserves_autograd():
    kernel = ComputeKernel(ComputePolicy(max_memory_mb=64))
    rng = np.random.default_rng(11)
    a_np = rng.normal(size=(4, 5))
    b_np = rng.normal(size=(5, 3))

    # Torch left (requires_grad) + NumPy right (different dtype float32 vs float64)
    a_t = torch.tensor(a_np, dtype=torch.float32, requires_grad=True)
    res_lr = kernel.matmul(a_t, b_np)
    assert isinstance(res_lr, torch.Tensor)
    np.testing.assert_allclose(res_lr.detach().numpy(), a_np.astype(np.float32) @ b_np, atol=1e-6)
    res_lr.sum().backward()
    assert a_t.grad is not None
    expected_grad_a = np.ones((4, 3), dtype=np.float64) @ b_np.T
    np.testing.assert_allclose(a_t.grad.numpy(), expected_grad_a, atol=1e-5)

    # NumPy left (read-only / negative stride) + Torch right (requires_grad)
    a_ro = a_np[::-1].copy()
    a_ro.setflags(write=False)
    b_t = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)
    res_rl = kernel.matmul(a_ro, b_t)
    assert isinstance(res_rl, torch.Tensor)
    np.testing.assert_allclose(res_rl.detach().numpy(), a_ro @ b_np, atol=1e-12)
    res_rl.sum().backward()
    assert b_t.grad is not None
    expected_grad_b = a_ro.T @ np.ones((4, 3), dtype=np.float64)
    np.testing.assert_allclose(b_t.grad.numpy(), expected_grad_b, atol=1e-12)


def test_compute_kernel_einsum_mixed_torch_and_numpy_preserves_autograd():
    kernel = ComputeKernel(ComputePolicy(max_memory_mb=64))
    rng = np.random.default_rng(19)
    a_np = rng.normal(size=(4, 5))
    b_np = rng.normal(size=(5, 3))
    c_np = rng.normal(size=(3, 2))

    # 2-operand: Torch + NumPy
    a_t = torch.tensor(a_np, dtype=torch.float64, requires_grad=True)
    res = kernel.einsum("ij,jk->ik", a_t, b_np)
    assert isinstance(res, torch.Tensor)
    np.testing.assert_allclose(res.detach().numpy(), np.einsum("ij,jk->ik", a_np, b_np), atol=1e-12)
    res.sum().backward()
    assert a_t.grad is not None
    np.testing.assert_allclose(a_t.grad.numpy(), np.ones((4, 3)) @ b_np.T, atol=1e-12)

    # 3-operand: NumPy + Torch (float32) + complex NumPy
    b_t = torch.tensor(b_np, dtype=torch.float32, requires_grad=True)
    c_complex = c_np + 1j * rng.normal(size=(3, 2))
    res3 = kernel.einsum("ij,jk,kl->il", a_np, b_t, c_complex)
    assert isinstance(res3, torch.Tensor)
    assert res3.is_complex()
    ref3 = np.einsum("ij,jk,kl->il", a_np, b_np.astype(np.float32), c_complex)
    np.testing.assert_allclose(res3.detach().numpy(), ref3, atol=1e-5)
    res3.real.sum().backward()
    assert b_t.grad is not None
    expected_grad_b = np.einsum("ij,il,kl->jk", a_np, np.ones((4, 2)), c_complex.real)
    np.testing.assert_allclose(b_t.grad.numpy(), expected_grad_b, atol=1e-5)


# ---------------------------------------------------------------------------
# Fix 6: _fp32_angles does not truncate integer inputs to integers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("int_dtype", [np.int32, np.int64])
def test_fp32_angles_preserves_fractional_reduction_for_integer_inputs(int_dtype):
    raw = np.array([100, -50, 0, 3, 25], dtype=int_dtype)
    reduced = _fp32_angles(raw)

    assert np.issubdtype(reduced.dtype, np.floating)
    assert reduced.dtype == np.float64

    # Large entries must match exact 2 * atan2(sin(x/2), cos(x/2)) without integer truncation.
    for idx in (0, 1, 4):
        half = float(raw[idx]) * 0.5
        expected = 2.0 * math.atan2(math.sin(half), math.cos(half))
        assert math.isclose(float(reduced[idx]), expected, rel_tol=1e-12, abs_tol=1e-12)
        assert not float(reduced[idx]).is_integer()

    # Small entries remain exact.
    assert float(reduced[2]) == 0.0
    assert float(reduced[3]) == 3.0


def test_fp32_angles_preserves_floating_dtype():
    raw32 = np.array([100.0, 1.5], dtype=np.float32)
    red32 = _fp32_angles(raw32)
    assert red32.dtype == np.float32
    expected_0 = 2.0 * math.atan2(math.sin(50.0), math.cos(50.0))
    assert math.isclose(float(red32[0]), expected_0, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(float(red32[1]), 1.5, rel_tol=1e-6, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# Fix 7: CUDABackend.admit and CuQuantumBackend.admit output memory & observables
# ---------------------------------------------------------------------------


def test_cuda_backend_admit_rejects_expectation_output_exceeding_memory_budget(monkeypatch):
    monkeypatch.setattr(CUDABackend, "_options", lambda self, options: options)
    backend = CUDABackend()
    circuits = [oq.Circuit(1).rx(0.1 * i, 0) for i in range(4)]
    observables = [oq.PauliString("Z")] * 4
    # 8 * 4 * 4 = 128 bytes. Budget of 64 bytes (~6.1e-5 MB) must fail; 1 MB must pass.
    tight_mb = 64 / (2**20)
    with pytest.raises(ResourceError, match="GPU readout output exceeds max_memory_mb"):
        backend.admit(
            "expectations", circuits, observables, options=ExecutionOptions(max_memory_mb=tight_mb)
        )

    # Confirm expectations_batch rejects the same budget.
    with pytest.raises(ResourceError, match="GPU readout output exceeds max_memory_mb"):
        backend.expectations_batch(
            circuits, observables, options=ExecutionOptions(max_memory_mb=tight_mb)
        )

    # Generous budget succeeds.
    backend.admit(
        "expectations", circuits, observables, options=ExecutionOptions(max_memory_mb=1.0)
    )


def test_cuquantum_backend_admit_validates_observables_and_output_memory(monkeypatch):
    monkeypatch.setattr(CuQuantumBackend, "_options", lambda self, options: options)
    backend = CuQuantumBackend()
    circuits = [oq.Circuit(1).rx(0.1 * i, 0) for i in range(4)]
    observables = [oq.PauliString("Z")] * 4

    # Invalid observable width (2-qubit observable on 1-qubit circuits) must raise ValidationError.
    with pytest.raises(ValidationError):
        backend.admit(
            "expectations",
            circuits,
            [oq.PauliString("ZZ")],
            options=ExecutionOptions(max_memory_mb=1.0),
        )

    # Invalid observable type must raise ValidationError.
    with pytest.raises(ValidationError):
        backend.admit(
            "expectations",
            circuits,
            [object()],
            options=ExecutionOptions(max_memory_mb=1.0),
        )

    # Normalize single-string and sparse observables before execution.
    backend.admit("expectations", circuits, "Z", options=ExecutionOptions(max_memory_mb=1.0))
    backend.admit(
        "expectations",
        circuits,
        [oq.SparsePauliString(1, {0: "Z"})],
        options=ExecutionOptions(max_memory_mb=1.0),
    )

    # Output memory budget check: 8 * 4 * 4 = 128 bytes > 64 bytes -> ResourceError.
    tight_mb = 64 / (2**20)
    with pytest.raises(ResourceError, match="cuQuantum readout output exceeds max_memory_mb"):
        backend.admit(
            "expectations", circuits, observables, options=ExecutionOptions(max_memory_mb=tight_mb)
        )

    # Confirm expectations_batch rejects the same budget.
    with pytest.raises(ResourceError, match="cuQuantum readout output exceeds max_memory_mb"):
        backend.expectations_batch(
            circuits, observables, options=ExecutionOptions(max_memory_mb=tight_mb)
        )

    # Generous budget succeeds.
    backend.admit(
        "expectations", circuits, observables, options=ExecutionOptions(max_memory_mb=1.0)
    )
