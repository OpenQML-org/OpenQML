"""Regressions for NVIDIA CUDA, cuQuantum, Triton, and distributed execution."""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import warnings
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

import openqml
from openqml.compute.kernel import ComputeKernel
from openqml.errors import ValidationError
from openqml.ir import Circuit, Parameter
from openqml.observables import SparsePauliString
from openqml.qml.interfaces.torch import QuantumAdapter, QuantumConv2d
from openqml.runtime.backends import ExecutionOptions
from openqml.sim._cuda import CUDABackend, _fp32_circuit
from openqml.sim._cuquantum import CuQuantumBackend
from openqml.sim.multi_node import NodeTopologyConfig, _distributed_spawn_worker

# ---------------------------------------------------------------------------
# Helpers: Reference diagonal phase + Mock NVIDIA A100/H100 cuStateVec shim
# ---------------------------------------------------------------------------


def _ref_diagonal_phase(
    psi: torch.Tensor, angles: torch.Tensor, terms: list[tuple[int, int, int, int, float, float]]
) -> torch.Tensor:
    """Pure PyTorch reference for launch_diagonal in data.real.dtype precision."""
    size = psi.shape[-1]
    idx = torch.arange(size, device=psi.device)
    angles_b = torch.broadcast_to(angles, psi.shape[:-1] + (angles.shape[-1],)).to(psi.real.dtype)
    total_phase = torch.zeros(psi.shape, dtype=psi.real.dtype, device=psi.device)
    for ones, a, b, angle_idx, fixed_real, fixed_imag in terms:
        selected = (idx & ones) == ones
        if a:
            negative = ((idx & a) == 0) == ((idx & b) == 0)
        else:
            negative = torch.zeros_like(selected)
        if angle_idx >= 0:
            theta = angles_b[..., angle_idx : angle_idx + 1]
        else:
            theta = torch.tensor(math.atan2(fixed_imag, fixed_real), dtype=psi.real.dtype)
        signed = torch.where(negative, -theta, theta)
        total_phase = total_phase + torch.where(selected, signed, torch.zeros_like(signed))
    return psi * torch.polar(torch.ones_like(total_phase), total_phase)


class _MockCuStateVecSDK:
    """In-memory cuStateVec shim applying batched gate matrices via ctypes pointers."""

    class MatrixMapType:
        BROADCAST = 0
        MATRIX_INDEXED = 1

    class MatrixLayout:
        ROW = 1

    def __init__(self, sm_arch: str = "SM90-H100"):
        self.sm_arch = sm_arch
        self.calls: list[dict] = []
        self.handles_created = 0
        self.handles_destroyed = 0

    def get_version(self) -> int:
        return 10700

    def create(self) -> int:
        self.handles_created += 1
        return self.handles_created

    def destroy(self, handle: int) -> None:
        self.handles_destroyed += 1

    def set_stream(self, handle: int, stream: int) -> None:
        pass

    def apply_matrix_batched_get_workspace_size(self, *args) -> int:
        return 0

    def apply_matrix_batched(
        self,
        handle,
        sv_ptr,
        datatype,
        n_qubits,
        n_batches,
        stride,
        map_type,
        indices_ptr,
        mat_ptr,
        mat_dtype,
        layout,
        adjoint,
        n_matrices,
        targets,
        n_targets,
        controls,
        control_bits,
        n_controls,
        compute_type,
        workspace_ptr,
        workspace_size,
    ) -> None:
        self.calls.append(
            {
                "n_qubits": n_qubits,
                "n_batches": n_batches,
                "targets": tuple(targets),
                "datatype": datatype,
            }
        )
        np_dtype = np.complex64 if datatype == _MockCudaDataType.CUDA_C_32F else np.complex128
        itemsize = np.dtype(np_dtype).itemsize

        sv_buf = (ctypes.c_char * (n_batches * stride * itemsize)).from_address(sv_ptr)
        sv = np.frombuffer(sv_buf, dtype=np_dtype).reshape(n_batches, stride)

        dim = 1 << n_targets
        mat_buf = (ctypes.c_char * (n_matrices * dim * dim * itemsize)).from_address(mat_ptr)
        mats = np.frombuffer(mat_buf, dtype=np_dtype).reshape(n_matrices, dim, dim)

        # cuStateVec targets are little-endian bit indices (0 = LSB).
        # OpenQML wire w maps to bit (n_qubits - 1 - w), passed in reversed wire order.
        axes_order = [n_qubits - 1 - bit for bit in reversed(targets)]
        other_axes = [ax for ax in range(n_qubits) if ax not in axes_order]
        perm = other_axes + axes_order
        inv_perm = np.argsort(perm)

        for b in range(n_batches):
            m = mats[0] if map_type == self.MatrixMapType.BROADCAST else mats[b]
            tensor = sv[b].reshape((2,) * n_qubits).transpose(perm)
            reshaped = tensor.reshape(-1, dim)
            updated = (reshaped @ m.T).reshape([2] * len(other_axes) + [2] * n_targets)
            sv[b][:] = updated.transpose(inv_perm).reshape(stride)


class _MockCudaDataType:
    CUDA_C_32F = 5
    CUDA_C_64F = 11


class _MockComputeType:
    COMPUTE_32F = 4
    COMPUTE_64F = 8


def _make_mock_cuda_patches(sdk: _MockCuStateVecSDK, precision: str = "float32"):
    """Context helpers to emulate NVIDIA A100/H100 CUDA + cuStateVec on CPU CI."""
    dtype = torch.float32 if precision == "float32" else torch.float64
    like = torch.empty((), dtype=dtype)
    stream = SimpleNamespace(cuda_stream=0)
    return (
        patch(
            "openqml.sim._cuquantum._library",
            return_value=(sdk, _MockCudaDataType, _MockComputeType),
        ),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.device_count", return_value=4),
        patch("torch.cuda.mem_get_info", return_value=(80 * 2**30, 80 * 2**30)),
        patch("torch.cuda.device", side_effect=lambda *a, **kw: nullcontext()),
        patch("torch.cuda.current_stream", return_value=stream),
        patch.object(torch.version, "cuda", "12.4"),
        patch.object(CuQuantumBackend, "_like", return_value=like),
    )


# ---------------------------------------------------------------------------
# Fix 1: _triton_phase.launch_diagonal bfloat16/float16 precision & validation
# ---------------------------------------------------------------------------


def _run_triton_interpret(snippet: str) -> None:
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def _verify_low_precision_angles(angle_dtype: torch.dtype, state_dtype: torch.dtype) -> None:
    from openqml.sim._triton_phase import launch_diagonal

    torch.manual_seed(42)
    psi = torch.randn(3, 16, dtype=state_dtype)
    raw = torch.tensor(
        [[0.31, -1.17, 2.43], [1.05, 0.77, -0.52], [-2.11, 0.44, 1.89]],
        dtype=angle_dtype,
    )
    terms = [
        (0b0001, 0, 0, 0, 0.0, 0.0),
        (0b0010, 0b0100, 0b1000, 1, 0.0, 0.0),
        (0b0100, 0, 0, 2, 0.0, 0.0),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out, grad_none = launch_diagonal(psi, raw, terms)
    assert grad_none is None
    assert out.dtype == state_dtype
    complex_half_warnings = [w for w in caught if "ComplexHalf" in str(w.message)]
    assert not complex_half_warnings, f"Unexpected ComplexHalf warning: {complex_half_warnings}"

    expected = _ref_diagonal_phase(psi, raw, terms)
    atol = 1e-5 if state_dtype == torch.complex64 else 1e-12
    assert torch.allclose(out, expected, atol=atol, rtol=atol)

    # Also verify angle_grad=True VJP path with low-precision angles
    cotangent = torch.randn_like(psi)
    dx, grad_angles = launch_diagonal(
        cotangent, raw, terms, result=out, state_grad=True, angle_grad=True, inverse=True
    )
    assert dx.dtype == state_dtype
    assert grad_angles.dtype == psi.real.dtype
    angles_f = raw.to(psi.real.dtype).detach().requires_grad_(True)
    ref_out = _ref_diagonal_phase(psi, angles_f, terms)
    loss = (ref_out.real * cotangent.real + ref_out.imag * cotangent.imag).sum()
    (ref_grad,) = torch.autograd.grad(loss, angles_f)
    assert torch.allclose(
        grad_angles, ref_grad, atol=1e-4 if state_dtype == torch.complex64 else 1e-10
    )


@pytest.mark.parametrize(
    ("angle_dtype_name", "state_dtype_name"),
    [
        ("bfloat16", "complex64"),
        ("bfloat16", "complex128"),
        ("float16", "complex64"),
        ("float16", "complex128"),
    ],
)
def test_fix1_launch_diagonal_low_precision_angles_under_triton_interpret(
    angle_dtype_name: str, state_dtype_name: str
):
    pytest.importorskip("triton", minversion="3.4")
    if os.environ.get("TRITON_INTERPRET") == "1":
        _verify_low_precision_angles(
            getattr(torch, angle_dtype_name), getattr(torch, state_dtype_name)
        )
    else:
        _run_triton_interpret(
            "import runpy\n"
            "import torch\n"
            f"_verify_low_precision_angles = runpy.run_path({__file__!r})"
            "['_verify_low_precision_angles']\n"
            f"_verify_low_precision_angles(torch.{angle_dtype_name}, torch.{state_dtype_name})"
        )


@pytest.mark.parametrize("bad_dtype", [torch.int32, torch.int64, torch.bool, torch.complex64])
def test_fix1_launch_diagonal_rejects_non_floating_angles(bad_dtype: torch.dtype, launch_diagonal):
    psi = torch.ones((2, 8), dtype=torch.complex64)
    angles = torch.ones((2, 2), dtype=bad_dtype)
    terms = [(1, 0, 0, 0, 0.0, 0.0)]
    with pytest.raises(ValidationError, match="floating-point"):
        launch_diagonal(psi, angles, terms)


def test_fix1_launch_diagonal_rejects_device_mismatch(launch_diagonal):
    psi = torch.ones((2, 8), dtype=torch.complex64)
    angles = torch.ones((2, 2), dtype=torch.float32, device="meta")
    terms = [(1, 0, 0, 0, 0.0, 0.0)]
    with pytest.raises(ValidationError, match="same device"):
        launch_diagonal(psi, angles, terms)


# ---------------------------------------------------------------------------
# Fix 2: CuQuantumBackend.capabilities advertises sparse_observables=True
# ---------------------------------------------------------------------------


def test_fix2_cuquantum_capabilities_sparse_observables():
    cuq = CuQuantumBackend()
    cuda = CUDABackend()
    assert cuq.capabilities.sparse_observables is True
    assert cuda.capabilities.sparse_observables is False


def test_fix2_cuquantum_expectations_accepts_sparse_pauli_string():
    c = Circuit(3).h(0).cx(0, 1).ry(0.7, 2)
    obs = SparsePauliString(3, ((0, "Z"), (1, "Z")), coefficient=0.6)
    expected = openqml.expectations(c, [obs], backend="numpy")

    sdk = _MockCuStateVecSDK("SM90-H100")
    cuq = CuQuantumBackend(precision="float64")
    patches = _make_mock_cuda_patches(sdk, precision="float64")
    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patches[4],
        patches[5],
        patches[6],
        patches[7],
    ):
        actual = openqml.expectations(c, [obs], backend=cuq)

    assert np.allclose(actual, expected, atol=1e-12)
    assert len(sdk.calls) > 0
    assert sdk.handles_created == sdk.handles_destroyed


# ---------------------------------------------------------------------------
# Fix 3: CUDABackend._state FP32 modular reduction & range check on parameterized circuits
# ---------------------------------------------------------------------------


def test_fix3_cuda_state_fp32_reduces_parameterized_and_constant_angles():
    th = Parameter("th")
    huge = 1e10 + 1.0
    c = Circuit(2).rx(th, 0).rz(huge, 1).cx(0, 1)

    ref = openqml.statevector(c, {"th": huge}, backend="numpy")
    backend = CUDABackend(precision="float32")
    like = torch.empty((), dtype=torch.float32)
    opts = ExecutionOptions(max_qubits=8, max_memory_mb=256)

    for binding_val in (
        huge,
        np.asarray(huge, dtype=np.float64),
        torch.tensor(huge, dtype=torch.float64),
    ):
        state = backend._state(c, {"th": binding_val}, None, like, opts)
        assert state.dtype == torch.complex64
        # Without mod 4*pi reduction, float32 error at 1e10+1.0 is ~0.495.
        assert np.allclose(state.numpy(), ref, atol=1e-5)


def test_fix3_cuda_state_fp32_rejects_overflow_and_nonfinite_bindings():
    th = Parameter("th")
    c = Circuit(1).rx(th, 0)

    backend = CUDABackend(precision="float32")
    like = torch.empty((), dtype=torch.float32)
    opts = ExecutionOptions(max_qubits=8, max_memory_mb=256)

    for bad_val in (
        1e39,
        -1e39,
        float("nan"),
        float("inf"),
        torch.tensor(1e39, dtype=torch.float64),
    ):
        with pytest.raises(ValidationError):
            backend._state(c, {"th": bad_val}, None, like, opts)


def test_fix3_fp32_circuit_preserves_strict_default_and_supports_allow_parameters():
    th = Parameter("th")
    c = Circuit(1).rx(th, 0).rz(1e10 + 1.0, 0)
    with pytest.raises(ValidationError):
        _fp32_circuit(c)
    reduced = _fp32_circuit(c, allow_parameters=True)
    assert reduced.parameters == ("th",)
    assert abs(reduced.operations[1].params[0].constant) <= 4 * math.pi


# ---------------------------------------------------------------------------
# Fix 4: CuQuantumBackend._state FP32 modular reduction & range check
# ---------------------------------------------------------------------------


def test_fix4_cuquantum_state_fp32_reduces_parameterized_and_constant_angles():
    th = Parameter("th")
    huge = 1e10 + 1.0
    c = Circuit(2).rx(th, 0).rz(huge, 1).cx(0, 1)

    ref = openqml.statevector(c, {"th": huge}, backend="numpy")
    sdk = _MockCuStateVecSDK("SM80-A100")
    cuq = CuQuantumBackend(precision="float32")
    like = torch.empty((), dtype=torch.float32)
    opts = ExecutionOptions(max_qubits=8, max_memory_mb=256)
    patches = _make_mock_cuda_patches(sdk, precision="float32")

    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patches[4],
        patches[5],
        patches[6],
        patches[7],
    ):
        state = cuq._state(c, {"th": huge}, None, like, opts)
        assert state.dtype == torch.complex64
        assert np.allclose(state.numpy(), ref, atol=1e-5)

        with pytest.raises(ValidationError):
            cuq._state(c, {"th": 1e39}, None, like, opts)


# ---------------------------------------------------------------------------
# Fix 5: multi_node._distributed_spawn_worker binds CUDA device before NCCL init
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rank", "device_count", "expected_dev"),
    [(0, 4, 0), (1, 4, 1), (3, 4, 3), (5, 4, None), (2, 0, None), (0, 2, None)],
)
def test_fix5_distributed_spawn_worker_sets_cuda_device_before_nccl_init(
    rank: int, device_count: int, expected_dev: int | None
):
    call_order: list[tuple] = []

    def fake_set_device(idx: int) -> None:
        call_order.append(("set_device", idx))

    def fake_init_pg(backend_name: str, rank: int, world_size: int) -> None:
        call_order.append(("init_process_group", backend_name, rank, world_size))

    def fake_destroy_pg() -> None:
        call_order.append(("destroy_process_group",))

    class _FakeSim:
        def __init__(self, topology):
            self.last_report = None

        def run_distributed_rank(self, circuit, bindings, restore_order=True):
            return torch.zeros(2, dtype=torch.complex128), "ok-report", None

    ret_dict: dict = {}
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.device_count", return_value=device_count),
        patch("torch.cuda.set_device", side_effect=fake_set_device),
        patch("torch.distributed.init_process_group", side_effect=fake_init_pg),
        patch("torch.distributed.destroy_process_group", side_effect=fake_destroy_pg),
        patch("openqml.sim.multi_node.MultiNodeStateSimulator", _FakeSim),
        pytest.raises(ValidationError, match="rank|device")
        if expected_dev is None
        else nullcontext(),
    ):
        _distributed_spawn_worker(
            rank=rank,
            world_size=4,
            port=29501,
            backend_name="nccl",
            topology=NodeTopologyConfig(),
            circuit=Circuit(2),
            observables=None,
            bindings=None,
            ret_dict=ret_dict,
        )

    if expected_dev is None:
        assert not call_order
        assert not ret_dict
        return
    assert call_order[0] == ("set_device", expected_dev)
    assert call_order[1] == ("init_process_group", "nccl", rank, 4)
    assert call_order[-1] == ("destroy_process_group",)


def test_fix5_distributed_spawn_worker_skips_set_device_for_gloo():
    called = []

    class _FakeSim:
        def __init__(self, topology):
            self.last_report = None

        def run_distributed_rank(self, circuit, bindings, restore_order=True):
            return torch.zeros(2, dtype=torch.complex128), "ok-report", None

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.device_count", return_value=4),
        patch("torch.cuda.set_device", side_effect=lambda idx: called.append(idx)),
        patch("torch.distributed.init_process_group"),
        patch("torch.distributed.destroy_process_group"),
        patch("openqml.sim.multi_node.MultiNodeStateSimulator", _FakeSim),
    ):
        _distributed_spawn_worker(
            rank=2,
            world_size=4,
            port=29502,
            backend_name="gloo",
            topology=NodeTopologyConfig(),
            circuit=Circuit(2),
            observables=None,
            bindings=None,
            ret_dict={},
        )

    assert called == []


# ---------------------------------------------------------------------------
# Fix 6: ComputeKernel.solve & factorized_solve handle mixed torch / numpy operands
# ---------------------------------------------------------------------------


def test_fix6_compute_kernel_solve_mixed_torch_and_numpy():
    kernel = ComputeKernel()
    a_np = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64)
    b_np = np.array([1.0, 2.0], dtype=np.float64)
    b_mat_np = np.array([[1.0, 0.5], [2.0, -1.0]], dtype=np.float64)
    expected_vec = np.linalg.solve(a_np, b_np)
    expected_mat = np.linalg.solve(a_np, b_mat_np)

    # torch A + numpy b
    x1 = kernel.solve(torch.from_numpy(a_np), b_np)
    assert isinstance(x1, torch.Tensor)
    assert np.allclose(x1.numpy(), expected_vec, atol=1e-12)

    # numpy A + torch b
    x2 = kernel.solve(a_np, torch.from_numpy(b_np))
    assert isinstance(x2, torch.Tensor)
    assert np.allclose(x2.numpy(), expected_vec, atol=1e-12)

    # torch A (float32) + numpy matrix RHS (float64) -> promotes cleanly
    x3 = kernel.solve(torch.tensor(a_np, dtype=torch.float32), b_mat_np)
    assert isinstance(x3, torch.Tensor)
    assert np.allclose(x3.numpy(), expected_mat, atol=1e-5)


def test_fix6_compute_kernel_factorized_solve_mixed_torch_and_numpy():
    kernel = ComputeKernel()
    a_np = np.array([[5.0, 2.0], [2.0, 4.0]], dtype=np.float64)
    b_np = np.array([3.0, 1.0], dtype=np.float64)
    expected = np.linalg.solve(a_np, b_np)

    # torch matrix + numpy rhs closure
    solver_torch = kernel.factorized_solve(torch.from_numpy(a_np))
    out1 = solver_torch(b_np)
    assert isinstance(out1, torch.Tensor)
    assert np.allclose(out1.numpy(), expected, atol=1e-12)

    # torch matrix + python list rhs
    out2 = solver_torch([3.0, 1.0])
    assert isinstance(out2, torch.Tensor)
    assert np.allclose(out2.numpy(), expected, atol=1e-12)

    # numpy matrix with explicit backend="torch" + numpy rhs
    solver_explicit = kernel.factorized_solve(a_np, backend="torch")
    out3 = solver_explicit(b_np)
    assert isinstance(out3, torch.Tensor)
    assert np.allclose(out3.numpy(), expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Fix 7: QuantumConv2d.forward preserves input dtype (bfloat16 / float16 / autocast)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "input_dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64]
)
def test_fix7_quantum_conv2d_preserves_input_dtype(input_dtype: torch.dtype):
    torch.manual_seed(0)
    conv = QuantumConv2d(1, 2, kernel_size=2, stride=2, num_qubits=2, depth=1, dtype=torch.float32)
    adapter = QuantumAdapter(4, num_qubits=2, depth=1, dtype=torch.float32)

    x_img = torch.randn(2, 1, 4, 4, dtype=input_dtype, requires_grad=True)
    y_img = conv(x_img)
    assert y_img.dtype == input_dtype
    assert y_img.shape == (2, 2, 2, 2)

    # Parity with QuantumAdapter
    x_vec = torch.randn(2, 4, dtype=input_dtype)
    assert adapter(x_vec).dtype == input_dtype

    # Verify backward pass succeeds cleanly
    y_img.float().sum().backward()
    assert x_img.grad is not None
    assert torch.isfinite(x_img.grad).all()


def test_fix7_quantum_conv2d_honors_amp_autocast_bfloat16():
    torch.manual_seed(0)
    conv = QuantumConv2d(1, 2, kernel_size=2, stride=2, num_qubits=2, depth=1, dtype=torch.float32)
    x_img = torch.randn(1, 1, 4, 4, dtype=torch.float32)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_img = conv(x_img)
    assert y_img.dtype == torch.bfloat16
    assert torch.isfinite(y_img).all()


def test_cuda_and_cuquantum_fp32_preserve_scaled_and_nonlinear_parameter_expressions():
    """Float32 GPU backends must not mod-4pi reduce bindings used in scaled/nonlinear
    expressions.
    """
    th = Parameter("th")
    val = 20.0
    for circ in (
        Circuit(1).rx(0.1 * th, 0),
        Circuit(1).rz(th * th, 0).h(0),
    ):
        ref = openqml.statevector(circ, {"th": val}, backend="numpy")
        like = torch.empty((), dtype=torch.float32)
        opts = ExecutionOptions(max_qubits=8, max_memory_mb=256)

        cuda_state = CUDABackend(precision="float32")._state(circ, {"th": val}, None, like, opts)
        assert cuda_state.dtype == torch.complex64
        assert np.allclose(cuda_state.numpy(), ref, atol=1e-5)

        sdk = _MockCuStateVecSDK("SM80-A100")
        cuq = CuQuantumBackend(precision="float32")
        patches = _make_mock_cuda_patches(sdk, precision="float32")
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4],
            patches[5],
            patches[6],
            patches[7],
        ):
            cuq_state = cuq._state(circ, {"th": val}, None, like, opts)
            assert cuq_state.dtype == torch.complex64
            assert np.allclose(cuq_state.numpy(), ref, atol=1e-5)


def test_draw_born_indices_fp64_tail_negative_and_3d_batch():
    """_draw_born_indices preserves fp64 tail mass, rejects negatives, and supports 3D batches."""
    from openqml.errors import BackendError
    from openqml.sim._cuda import _draw_born_indices

    gen = torch.Generator().manual_seed(7)
    # 3D batch tensor (2, 3, 4)
    probs_3d = torch.full((2, 3, 4), 0.25, dtype=torch.float32)
    drawn = _draw_born_indices(probs_3d, 16, gen)
    assert drawn.shape == (2, 3, 16)

    # Negative probability must raise BackendError
    with pytest.raises(BackendError, match="nonnegative"):
        _draw_born_indices(torch.tensor([[0.6, -0.1, 0.5]], dtype=torch.float32), 8, gen)

    # Sub-float32-ULP tail entries (2e-8 each) remain reachable via fp64 upcast
    probs_tail = torch.tensor([[1.0] + [2e-8] * 1000], dtype=torch.float32)
    gen_tail = torch.Generator().manual_seed(123)
    out = _draw_born_indices(probs_tail, 200_000, gen_tail)
    assert int((out > 0).sum().item()) > 0


def test_cuda_admit_symbolic_and_compile_mode_inactive_param_validation():
    """CUDABackend.admit accepts symbolic expectations and compile_mode validates
    inactive params.
    """
    import threading

    from openqml.errors import ValidationError

    th = Parameter("th")
    unused = Parameter("unused")
    circ = Circuit(2).rx(th, 0).rz(unused, 1)
    opts = ExecutionOptions(max_qubits=8, max_memory_mb=256)

    backend = CUDABackend(precision="float32")
    with (
        patch.object(CUDABackend, "is_available", return_value=True),
        patch("torch.cuda.mem_get_info", return_value=(8 * 1024**3, 16 * 1024**3)),
    ):
        backend.admit("expectations", [circ], [openqml.PauliString("ZI")], options=opts)

    # Bound circuit with out-of-fp32-range inactive parameter outside ZI lightcone
    compiled_backend = CUDABackend(precision="float32", compile_mode="default")
    bad_circ = circ.bind({"th": 0.25, "unused": 1e40})
    with (
        patch.object(CUDABackend, "is_available", return_value=True),
        patch("torch.cuda.mem_get_info", return_value=(8 * 1024**3, 16 * 1024**3)),
        patch.object(CUDABackend, "_like", return_value=torch.empty((), dtype=torch.float32)),
        patch(
            "openqml.sim._cuda.CUDABackend._compiled_readout",
            return_value=(
                lambda packed: torch.zeros((packed.shape[0], 1)),
                threading.Lock(),
                ("th",),
            ),
        ),
        pytest.raises(ValidationError, match="GPU working precision"),
    ):
        compiled_backend.expectations_batch([bad_circ], [openqml.PauliString("ZI")], options=opts)


def test_cuquantum_state_datatype_follows_like_dtype():
    """CuQuantumBackend._state derives cuStateVec datatype and itemsize from like.dtype."""
    circ = Circuit(2).h(0).cx(0, 1)
    opts = ExecutionOptions(max_qubits=8, max_memory_mb=256)
    sdk = _MockCuStateVecSDK("SM80-A100")
    cuq = CuQuantumBackend(precision="float64")
    like_fp32 = torch.empty((), dtype=torch.float32)
    patches = _make_mock_cuda_patches(sdk, precision="float32")
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        state = cuq._state(circ, {}, None, like_fp32, opts)
    ref = openqml.statevector(circ, backend="numpy")
    assert state.dtype == torch.complex64
    assert np.allclose(state.numpy(), ref, atol=1e-6)
    assert sdk.calls and all(call["datatype"] == _MockCudaDataType.CUDA_C_32F for call in sdk.calls)


def test_scheduler_unused_clbits_and_empty_batch():
    """Scheduler validates unused clbit circuits by num_qubits and handles empty batches cleanly."""
    from openqml.runtime.scheduler import QPUBackend, _ObservedBackend

    circ = Circuit(2, num_clbits=1).h(0).cx(0, 1)
    assert not circ.has_classical_outputs

    from openqml.runtime.backends import BackendCapabilities

    class _FakeQPU:
        name = "fake-qpu"
        capabilities = BackendCapabilities(native_expectations=True, native_sampling=True)

        def sample_batch(self, circuits, shots, *, options):
            return [{"00": shots // 2, "11": shots - shots // 2} for _ in circuits]

        def expectations_batch(self, circuits, observables, *, options):
            return np.zeros((len(circuits), len(observables)), dtype=float)

    qpu = QPUBackend(_FakeQPU())
    validated = qpu._validate_sync_result("sample_batch", [{"00": 5, "11": 5}], ((circ,), 10), {})
    assert validated == [{"00": 5, "11": 5}]

    obs_backend = _ObservedBackend(_FakeQPU(), None, None, "expectations", (), None)
    opts = ExecutionOptions(max_qubits=8, max_memory_mb=256)
    empty_exp = obs_backend.expectations_batch([], [openqml.PauliString("Z")], options=opts)
    assert empty_exp.shape == (0, 1)
    assert obs_backend.sample_batch([], 16, options=opts) == []
