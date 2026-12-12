"""Tests for fused Triton NF4 linear, SwiGLU, and batched routed Butterfly kernels."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from openqml.errors import ValidationError
from openqml.qml import _triton_hybrid as th
from openqml.qml.ecosystem import _apply_butterfly_orthogonal
from openqml.qml.ecosystem_advanced import (
    _dequantize_int4_blockwise,
    _quantize_int4_blockwise,
    dequantize_nf4_blockwise,
    quantize_nf4_blockwise,
)


def _reference_batched_butterfly(
    x: torch.Tensor,
    expert_angles: list[torch.Tensor],
    expert_indices: torch.Tensor,
    block_size: int,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    n_tokens, top_k = expert_indices.shape
    rows = []
    for n in range(n_tokens):
        slot_rows = []
        for k in range(top_k):
            e = int(expert_indices[n, k].item())
            inp = x[n] if x.ndim == 2 else x[n, k]
            per_expert_stages = [stage[e] for stage in expert_angles]
            out_nk = _apply_butterfly_orthogonal(
                inp, per_expert_stages, block_size, inverse=inverse
            )
            slot_rows.append(out_nk)
        rows.append(torch.stack(slot_rows, dim=0))
    return torch.stack(rows, dim=0)


def test_lazy_import_and_exports_subprocess() -> None:
    code = (
        "import sys\n"
        "import openqml.qml._triton_hybrid as m\n"
        "assert 'torch' not in sys.modules, 'torch eagerly imported'\n"
        "assert 'triton' not in sys.modules, 'triton eagerly imported'\n"
        "for name in ('triton_nf4_linear', 'triton_swiglu', 'triton_batched_butterfly_apply'):\n"
        "    assert name in m.__all__, f'{name} missing from __all__'\n"
        "    assert hasattr(m, name), f'{name} missing on module'\n"
    )
    env = os.environ.copy()
    repo_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


@pytest.mark.parametrize("quant_type", ["nf4", "int4"])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize(
    ("x_shape", "out_features", "block_size"),
    [
        ((3, 7, 37), 29, 64),  # non-power-of-2, odd numel = 1073
        ((4, 17), 13, 13),  # small odd dims and odd block_size, odd numel = 221
        ((2, 64), 48, 64),  # standard aligned shapes
    ],
)
def test_triton_nf4_linear_forward_and_backward_parity(
    quant_type: str,
    with_bias: bool,
    x_shape: tuple[int, ...],
    out_features: int,
    block_size: int,
) -> None:
    torch.manual_seed(1001)
    in_features = x_shape[-1]
    w = torch.randn(out_features, in_features, dtype=torch.float32) * 0.7

    if quant_type == "nf4":
        packed, absmax, orig_shape = quantize_nf4_blockwise(w, block_size=block_size)
        w_dequant = dequantize_nf4_blockwise(
            packed, absmax, orig_shape, block_size=block_size, dtype=torch.float32
        )
    else:
        packed, absmax, orig_shape = _quantize_int4_blockwise(w, block_size=block_size)
        w_dequant = _dequantize_int4_blockwise(
            packed, absmax, orig_shape, block_size=block_size, dtype=torch.float32
        )

    x_ref = torch.randn(x_shape, dtype=torch.float32, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)

    bias_ref = (
        torch.randn(out_features, dtype=torch.float32, requires_grad=True) if with_bias else None
    )
    bias_got = bias_ref.detach().clone().requires_grad_(True) if with_bias else None

    y_ref = F.linear(x_ref, w_dequant, bias_ref)
    y_got = th.triton_nf4_linear(
        x_got,
        packed,
        absmax,
        out_features,
        in_features,
        block_size=block_size,
        quant_type=quant_type,
        bias=bias_got,
    )

    assert y_got.shape == (*x_shape[:-1], out_features)
    assert y_got.dtype == torch.float32
    assert (y_got - y_ref).abs().max().item() < 1e-4

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_got.backward(grad_out)

    assert x_got.grad is not None
    assert (x_got.grad - x_ref.grad).abs().max().item() < 1e-4
    if with_bias:
        assert bias_got is not None and bias_got.grad is not None
        assert bias_ref is not None and bias_ref.grad is not None
        assert (bias_got.grad - bias_ref.grad).abs().max().item() < 1e-4


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_triton_nf4_linear_low_precision_and_edge_cases(dtype: torch.dtype) -> None:
    torch.manual_seed(1002)
    in_features, out_features = 37, 29
    w = torch.randn(out_features, in_features, dtype=torch.float32) * 0.5
    packed, absmax, orig_shape = quantize_nf4_blockwise(w, block_size=64)
    w_dequant = dequantize_nf4_blockwise(
        packed, absmax, orig_shape, block_size=64, dtype=torch.float32
    )

    x = torch.randn(3, 7, in_features, dtype=dtype, requires_grad=True)
    bias = torch.randn(out_features, dtype=dtype, requires_grad=True)

    y = th.triton_nf4_linear(
        x,
        packed,
        absmax,
        out_features,
        in_features,
        block_size=64,
        quant_type="nf4",
        bias=bias,
    )
    assert y.dtype == dtype
    assert y.shape == (3, 7, out_features)
    assert torch.isfinite(y).all()

    y_ref = F.linear(x.detach().float(), w_dequant, bias.detach().float()).to(dtype=dtype)
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert (y.float() - y_ref.float()).abs().max().item() < tol

    grad_out = torch.randn_like(y)
    y.backward(grad_out)
    assert x.grad is not None and x.grad.dtype == dtype and torch.isfinite(x.grad).all()
    assert bias.grad is not None and bias.grad.dtype == dtype and torch.isfinite(bias.grad).all()

    # Empty batch with autograd
    x_empty = torch.empty((0, in_features), dtype=torch.float32, requires_grad=True)
    b_empty = torch.randn(out_features, dtype=torch.float32, requires_grad=True)
    y_empty = th.triton_nf4_linear(
        x_empty, packed, absmax, out_features, in_features, bias=b_empty
    )
    assert y_empty.shape == (0, out_features)
    y_empty.sum().backward()
    assert x_empty.grad is not None and x_empty.grad.shape == (0, in_features)
    assert b_empty.grad is not None and (b_empty.grad == 0.0).all()

    # Meta tensor handling without launching Triton
    x_meta = torch.empty((2, 5, in_features), device="meta", dtype=dtype)
    p_meta = torch.empty_like(packed, device="meta")
    a_meta = torch.empty_like(absmax, device="meta")
    y_meta = th.triton_nf4_linear(x_meta, p_meta, a_meta, out_features, in_features)
    assert y_meta.is_meta and y_meta.shape == (2, 5, out_features) and y_meta.dtype == dtype

    # Validation checks
    with pytest.raises(ValidationError):
        th.triton_nf4_linear(x.detach(), packed, absmax, out_features, in_features, quant_type="fp4")
    with pytest.raises(ValidationError):
        th.triton_nf4_linear(x.detach(), packed, absmax, out_features, in_features + 1)


@pytest.mark.parametrize("shape", [(4, 64), (3, 7, 37), (19,)])
def test_triton_swiglu_forward_and_backward_parity(shape: tuple[int, ...]) -> None:
    torch.manual_seed(2001)
    gate_ref = torch.randn(shape, dtype=torch.float32, requires_grad=True)
    up_ref = torch.randn(shape, dtype=torch.float32, requires_grad=True)

    gate_got = gate_ref.detach().clone().requires_grad_(True)
    up_got = up_ref.detach().clone().requires_grad_(True)

    y_ref = F.silu(gate_ref) * up_ref
    y_got = th.triton_swiglu(gate_got, up_got)

    assert y_got.shape == shape
    assert y_got.dtype == torch.float32
    assert (y_got - y_ref).abs().max().item() < 1e-5

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_got.backward(grad_out)

    assert gate_got.grad is not None and up_got.grad is not None
    assert (gate_got.grad - gate_ref.grad).abs().max().item() < 1e-5
    assert (up_got.grad - up_ref.grad).abs().max().item() < 1e-5


def test_triton_swiglu_bfloat16_noncontiguous_empty_and_meta() -> None:
    torch.manual_seed(2002)

    # bfloat16 forward + backward
    gate_bf16 = torch.randn(3, 5, 41, dtype=torch.bfloat16, requires_grad=True)
    up_bf16 = torch.randn(3, 5, 41, dtype=torch.bfloat16, requires_grad=True)
    y_bf16 = th.triton_swiglu(gate_bf16, up_bf16)
    y_ref = (F.silu(gate_bf16.detach().float()) * up_bf16.detach().float()).to(torch.bfloat16)
    assert y_bf16.dtype == torch.bfloat16
    assert (y_bf16.float() - y_ref.float()).abs().max().item() < 1e-3

    grad_out = torch.randn_like(y_bf16)
    y_bf16.backward(grad_out)
    assert gate_bf16.grad is not None and gate_bf16.grad.dtype == torch.bfloat16
    assert up_bf16.grad is not None and up_bf16.grad.dtype == torch.bfloat16
    assert torch.isfinite(gate_bf16.grad).all() and torch.isfinite(up_bf16.grad).all()

    # Non-contiguous inputs
    g_base = torch.randn(5, 3, 29, dtype=torch.float32)
    u_base = torch.randn(5, 3, 29, dtype=torch.float32)
    g_nc = g_base.transpose(0, 1).requires_grad_(True)
    u_nc = u_base.transpose(0, 1).requires_grad_(True)
    assert not g_nc.is_contiguous() and not u_nc.is_contiguous()
    y_nc = th.triton_swiglu(g_nc, u_nc)
    y_nc_ref = F.silu(g_base.transpose(0, 1)) * u_base.transpose(0, 1)
    assert (y_nc - y_nc_ref).abs().max().item() < 1e-5

    # Empty tensor edge case
    g_empty = torch.empty((0, 32), dtype=torch.float32, requires_grad=True)
    u_empty = torch.empty((0, 32), dtype=torch.float32, requires_grad=True)
    y_empty = th.triton_swiglu(g_empty, u_empty)
    assert y_empty.shape == (0, 32) and y_empty.dtype == torch.float32
    y_empty.sum().backward()
    assert g_empty.grad is not None and g_empty.grad.shape == (0, 32)
    assert u_empty.grad is not None and u_empty.grad.shape == (0, 32)

    # Meta tensor edge case
    g_meta = torch.empty((2, 17), device="meta", dtype=torch.bfloat16)
    u_meta = torch.empty((2, 17), device="meta", dtype=torch.bfloat16)
    y_meta = th.triton_swiglu(g_meta, u_meta)
    assert y_meta.is_meta and y_meta.shape == (2, 17) and y_meta.dtype == torch.bfloat16

    # Shape mismatch validation
    with pytest.raises(ValidationError):
        th.triton_swiglu(torch.randn(2, 8), torch.randn(2, 9))


@pytest.mark.parametrize("input_mode", ["2d", "3d"])
@pytest.mark.parametrize(("dim", "block_size"), [(32, 16), (37, 8), (50, 16)])
@pytest.mark.parametrize("inverse", [False, True])
def test_triton_batched_butterfly_forward_and_backward_parity(
    input_mode: str,
    dim: int,
    block_size: int,
    inverse: bool,
) -> None:
    torch.manual_seed(3001)
    n_tokens, top_k, num_experts = 9, 2, 4
    n_blocks = dim // block_size
    depth = block_size.bit_length() - 1

    x_shape = (n_tokens, dim) if input_mode == "2d" else (n_tokens, top_k, dim)
    x_ref = torch.randn(x_shape, dtype=torch.float32, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)

    expert_indices = torch.randint(0, num_experts, (n_tokens, top_k), dtype=torch.int64)

    angles_ref = []
    angles_got = []
    for stage_idx in range(depth):
        stride = 1 << stage_idx
        groups = block_size // (2 * stride)
        a = torch.randn(num_experts, n_blocks, groups, stride, dtype=torch.float32) * 0.6
        angles_ref.append(a.clone().requires_grad_(True))
        angles_got.append(a.clone().requires_grad_(True))

    y_ref = _reference_batched_butterfly(
        x_ref, angles_ref, expert_indices, block_size, inverse=inverse
    )
    y_got = th.triton_batched_butterfly_apply(
        x_got, angles_got, expert_indices, block_size, inverse=inverse
    )

    assert y_got.shape == (n_tokens, top_k, dim)
    assert y_got.dtype == torch.float32
    assert (y_got - y_ref).abs().max().item() < 1e-4

    # Tail preservation check for non-multiple of block_size
    active_dim = n_blocks * block_size
    if active_dim < dim:
        expected_tail = (
            x_ref[:, None, active_dim:].expand(n_tokens, top_k, dim - active_dim)
            if input_mode == "2d"
            else x_ref[:, :, active_dim:]
        )
        assert torch.equal(y_got[:, :, active_dim:], expected_tail)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_got.backward(grad_out)

    assert x_got.grad is not None
    assert (x_got.grad - x_ref.grad).abs().max().item() < 1e-4
    for stage_idx in range(depth):
        assert angles_got[stage_idx].grad is not None
        assert (angles_got[stage_idx].grad - angles_ref[stage_idx].grad).abs().max().item() < 1e-4


def test_triton_batched_butterfly_bfloat16_empty_and_meta() -> None:
    torch.manual_seed(3002)
    n_tokens, top_k, num_experts, dim, block_size = 7, 2, 4, 37, 8
    n_blocks = dim // block_size
    depth = block_size.bit_length() - 1

    x = torch.randn(n_tokens, dim, dtype=torch.bfloat16, requires_grad=True)
    expert_indices = torch.randint(0, num_experts, (n_tokens, top_k), dtype=torch.int64)
    angles = []
    for stage_idx in range(depth):
        stride = 1 << stage_idx
        groups = block_size // (2 * stride)
        angles.append(
            (torch.randn(num_experts, n_blocks, groups, stride, dtype=torch.bfloat16) * 0.4)
            .detach()
            .requires_grad_(True)
        )

    y = th.triton_batched_butterfly_apply(x, angles, expert_indices, block_size)
    assert y.shape == (n_tokens, top_k, dim)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()

    y_ref = _reference_batched_butterfly(
        x.detach().float(),
        [a.detach().float() for a in angles],
        expert_indices,
        block_size,
    )
    assert (y.float() - y_ref).abs().max().item() < 2e-2

    # Tail preservation in bfloat16
    active_dim = n_blocks * block_size
    assert torch.equal(
        y[:, :, active_dim:], x[:, None, active_dim:].expand(n_tokens, top_k, dim - active_dim)
    )

    y.float().sum().backward()
    assert x.grad is not None and x.grad.dtype == torch.bfloat16 and torch.isfinite(x.grad).all()
    for a in angles:
        assert a.grad is not None and a.grad.dtype == torch.bfloat16 and torch.isfinite(a.grad).all()

    # Meta tensor check
    x_meta = torch.empty((n_tokens, dim), device="meta", dtype=torch.bfloat16)
    idx_meta = torch.empty((n_tokens, top_k), device="meta", dtype=torch.int64)
    ang_meta = [torch.empty_like(a, device="meta") for a in angles]
    y_meta = th.triton_batched_butterfly_apply(x_meta, ang_meta, idx_meta, block_size)
    assert y_meta.is_meta and y_meta.shape == (n_tokens, top_k, dim) and y_meta.dtype == torch.bfloat16

    # Validation check for out-of-range expert index
    bad_idx = torch.tensor([[0, num_experts]] + [[0, 1]] * (n_tokens - 1), dtype=torch.int64)
    with pytest.raises(ValidationError):
        th.triton_batched_butterfly_apply(x.detach(), angles, bad_idx, block_size)
