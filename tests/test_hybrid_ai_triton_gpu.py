"""Tests for fused Triton GPU kernels and PyTorch fallbacks in openqml.qml._triton_hybrid."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from openqml.errors import ValidationError
from openqml.qml import _triton_hybrid as th
from openqml.qml.ecosystem import ButterflyOFTLinear, _apply_butterfly_orthogonal
from openqml.qml.ecosystem_advanced import (
    _dequantize_int4_blockwise,
    _quantize_int4_blockwise,
    dequantize_nf4_blockwise,
    quantize_nf4_blockwise,
)
from openqml.qml.ecosystem_sequence import TorchUnitarySpectralSSM, _build_rmsnorm_cls


def _reference_ssm_scan(
    u_re: torch.Tensor,
    u_im: torch.Tensor | None,
    lam_re: torch.Tensor,
    lam_im: torch.Tensor,
    h0_re: torch.Tensor | None = None,
    h0_im: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, d_state = u_re.shape
    h_re = (
        torch.zeros((bsz, d_state), dtype=torch.float32, device=u_re.device)
        if h0_re is None
        else h0_re.float()
    )
    h_im = (
        torch.zeros((bsz, d_state), dtype=torch.float32, device=u_re.device)
        if h0_im is None
        else h0_im.float()
    )
    u_re_f = u_re.float()
    u_im_f = torch.zeros_like(u_re_f) if u_im is None else u_im.float()
    lr = lam_re.float()
    li = lam_im.float()

    hs_re = []
    hs_im = []
    for t in range(seq_len):
        n_re = lr * h_re - li * h_im + u_re_f[:, t, :]
        n_im = lr * h_im + li * h_re + u_im_f[:, t, :]
        h_re, h_im = n_re, n_im
        hs_re.append(h_re)
        hs_im.append(h_im)
    return torch.stack(hs_re, dim=1), torch.stack(hs_im, dim=1)


def _reference_born_fidelity_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tau: float = 1.0,
    causal: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    q_f = q.float()
    k_f = k.float()
    v_f = v.float()
    psi_q = q_f * torch.rsqrt((q_f * q_f).sum(dim=-1, keepdim=True) + eps)
    psi_k = k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + eps)
    ip = torch.matmul(psi_q, psi_k.transpose(-2, -1))
    scores = tau * (ip * ip)
    if causal:
        tq, tk = q.shape[2], k.shape[2]
        mask = (
            torch.arange(tk, device=q.device)[None, :] <= torch.arange(tq, device=q.device)[:, None]
        )
        scores = scores.masked_fill(~mask[None, None, :, :], -float("inf"))
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, v_f)


def test_lazy_import_does_not_load_torch_or_triton() -> None:
    code = (
        "import sys\n"
        "import openqml.qml._triton_hybrid as m\n"
        "assert 'torch' not in sys.modules, 'torch eagerly imported'\n"
        "assert 'triton' not in sys.modules, 'triton eagerly imported'\n"
        "expected = [\n"
        "    'triton_batched_butterfly_apply',\n"
        "    'triton_born_fidelity_attention',\n"
        "    'triton_butterfly_orthogonal_apply',\n"
        "    'triton_hybrid_backend_info',\n"
        "    'triton_nf4_dequantize',\n"
        "    'triton_nf4_linear',\n"
        "    'triton_rmsnorm',\n"
        "    'triton_swiglu',\n"
        "    'triton_unitary_ssm_scan',\n"
        "]\n"
        "assert m.__all__ == expected, f'unexpected __all__: {m.__all__}'\n"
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


def test_backend_info_matches_environment() -> None:
    info = th.triton_hybrid_backend_info()
    assert info["torch_available"] is True
    has_triton = importlib.util.find_spec("triton") is not None
    assert info["triton_available"] is has_triton
    assert info["triton_interpret"] is (os.environ.get("TRITON_INTERPRET") == "1")
    if has_triton and info["triton_interpret"]:
        assert info["triton_interpret"] is True
        assert info["active_backend"] == "triton_interpret"
    elif has_triton and torch.cuda.is_available():
        assert info["active_backend"] == "cuda_triton"
    else:
        assert info["active_backend"] == "torch_fallback"


@pytest.mark.parametrize(
    ("dim", "block_size"),
    [
        (64, 16),
        (50, 16),
        (37, 8),
    ],
)
def test_butterfly_orthogonal_forward_and_inverse_parity(dim: int, block_size: int) -> None:
    torch.manual_seed(42)
    base = nn.Linear(32, dim, bias=False)
    adapter = ButterflyOFTLinear(base, block_size=block_size)
    with torch.no_grad():
        for p in adapter.stage_angles:
            p.uniform_(-1.2, 1.2)

    x = torch.randn(3, 7, dim, dtype=torch.float32)

    # Forward parity against ButterflyOFTLinear._apply_butterfly_orthogonal
    ref_fwd = _apply_butterfly_orthogonal(x, adapter.stage_angles, block_size, inverse=False)
    got_fwd = th.triton_butterfly_orthogonal_apply(
        x, adapter.stage_angles, block_size, inverse=False
    )
    assert (got_fwd - ref_fwd).abs().max().item() < 1e-5

    # Inverse parity
    ref_inv = _apply_butterfly_orthogonal(got_fwd, adapter.stage_angles, block_size, inverse=True)
    got_inv = th.triton_butterfly_orthogonal_apply(
        got_fwd, adapter.stage_angles, block_size, inverse=True
    )
    assert (got_inv - ref_inv).abs().max().item() < 1e-5
    assert (got_inv - x).abs().max().item() < 1e-5

    # Norm preservation (exact orthogonal operator)
    assert torch.allclose(got_fwd.norm(dim=-1), x.norm(dim=-1), atol=1e-5, rtol=1e-5)

    # Stacked tensor format parity: (depth, num_blocks, block_size // 2)
    n_blocks = dim // block_size
    stacked = torch.stack(
        [p.detach().reshape(n_blocks, block_size // 2) for p in adapter.stage_angles],
        dim=0,
    )
    got_stacked = th.triton_butterfly_orthogonal_apply(x, stacked, block_size, inverse=False)
    assert (got_stacked - ref_fwd).abs().max().item() < 1e-5


@pytest.mark.parametrize("dim", [64, 50])
@pytest.mark.parametrize("inverse", [False, True])
def test_butterfly_orthogonal_backward_gradients(dim: int, inverse: bool) -> None:
    torch.manual_seed(123)
    block_size = 16
    n_blocks = dim // block_size
    depth = 4

    x_ref = torch.randn(5, dim, dtype=torch.float32, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)

    angles_ref = []
    angles_got = []
    for k in range(depth):
        stride = 1 << k
        groups = block_size // (2 * stride)
        a = torch.randn(n_blocks, groups, stride, dtype=torch.float32) * 0.7
        angles_ref.append(a.clone().requires_grad_(True))
        angles_got.append(a.clone().requires_grad_(True))

    grad_out = torch.randn_like(x_ref)

    y_ref = _apply_butterfly_orthogonal(x_ref, angles_ref, block_size, inverse=inverse)
    y_ref.backward(grad_out)

    y_got = th.triton_butterfly_orthogonal_apply(x_got, angles_got, block_size, inverse=inverse)
    y_got.backward(grad_out)

    assert (x_got.grad - x_ref.grad).abs().max().item() < 1e-4
    for k in range(depth):
        assert (angles_got[k].grad - angles_ref[k].grad).abs().max().item() < 1e-4

    # Also verify backward through stacked tensor format
    x_s = x_ref.detach().clone().requires_grad_(True)
    stacked = torch.stack(
        [a.detach().reshape(n_blocks, block_size // 2) for a in angles_ref], dim=0
    ).requires_grad_(True)
    y_s = th.triton_butterfly_orthogonal_apply(x_s, stacked, block_size, inverse=inverse)
    y_s.backward(grad_out)
    assert (x_s.grad - x_ref.grad).abs().max().item() < 1e-4
    expected_stacked_grad = torch.stack(
        [a.grad.reshape(n_blocks, block_size // 2) for a in angles_ref], dim=0
    )
    assert (stacked.grad - expected_stacked_grad).abs().max().item() < 1e-4


def test_butterfly_orthogonal_bfloat16() -> None:
    torch.manual_seed(7)
    dim, block_size = 50, 16
    n_blocks = dim // block_size
    x = torch.randn(4, dim, dtype=torch.bfloat16, requires_grad=True)
    stacked = (
        torch.randn(4, n_blocks, block_size // 2, dtype=torch.bfloat16) * 0.5
    ).requires_grad_(True)

    y = th.triton_butterfly_orthogonal_apply(x, stacked, block_size, inverse=False)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()

    ref = _apply_butterfly_orthogonal(
        x.float(),
        [
            stacked[k].float().reshape(n_blocks, block_size // (2 * (1 << k)), 1 << k)
            for k in range(4)
        ],
        block_size,
        inverse=False,
    )
    assert (y.float() - ref).abs().max().item() < 2e-2

    y.sum().backward()
    assert x.grad is not None and x.grad.dtype == torch.bfloat16 and torch.isfinite(x.grad).all()
    assert (
        stacked.grad is not None
        and stacked.grad.dtype == torch.bfloat16
        and torch.isfinite(stacked.grad).all()
    )


@pytest.mark.parametrize("use_h0", [False, True])
@pytest.mark.parametrize("use_u_im", [False, True])
def test_unitary_ssm_scan_forward_and_backward_parity(use_h0: bool, use_u_im: bool) -> None:
    torch.manual_seed(99)
    bsz, seq_len, d_state = 3, 32, 40

    decay = torch.empty(d_state).uniform_(0.85, 0.99)
    phase = torch.empty(d_state).uniform_(-3.14, 3.14)
    lam_re_base = decay * torch.cos(phase)
    lam_im_base = decay * torch.sin(phase)

    u_re_ref = torch.randn(bsz, seq_len, d_state, requires_grad=True)
    u_im_ref = torch.randn(bsz, seq_len, d_state, requires_grad=True) if use_u_im else None
    lam_re_ref = lam_re_base.clone().requires_grad_(True)
    lam_im_ref = lam_im_base.clone().requires_grad_(True)
    h0_re_ref = torch.randn(bsz, d_state, requires_grad=True) if use_h0 else None
    h0_im_ref = torch.randn(bsz, d_state, requires_grad=True) if use_h0 else None

    u_re_got = u_re_ref.detach().clone().requires_grad_(True)
    u_im_got = u_im_ref.detach().clone().requires_grad_(True) if use_u_im else None
    lam_re_got = lam_re_base.clone().requires_grad_(True)
    lam_im_got = lam_im_base.clone().requires_grad_(True)
    h0_re_got = h0_re_ref.detach().clone().requires_grad_(True) if use_h0 else None
    h0_im_got = h0_im_ref.detach().clone().requires_grad_(True) if use_h0 else None

    h_re_ref, h_im_ref = _reference_ssm_scan(
        u_re_ref, u_im_ref, lam_re_ref, lam_im_ref, h0_re_ref, h0_im_ref
    )
    h_re_got, h_im_got = th.triton_unitary_ssm_scan(
        u_re_got, u_im_got, lam_re_got, lam_im_got, h0_re_got, h0_im_got
    )

    assert (h_re_got - h_re_ref).abs().max().item() < 1e-5
    assert (h_im_got - h_im_ref).abs().max().item() < 1e-5

    g_re = torch.randn_like(h_re_ref)
    g_im = torch.randn_like(h_im_ref)
    (h_re_ref * g_re + h_im_ref * g_im).mean().backward()
    (h_re_got * g_re + h_im_got * g_im).mean().backward()

    assert (u_re_got.grad - u_re_ref.grad).abs().max().item() < 1e-4
    if use_u_im:
        assert (u_im_got.grad - u_im_ref.grad).abs().max().item() < 1e-4
    assert (lam_re_got.grad - lam_re_ref.grad).abs().max().item() < 1e-4
    assert (lam_im_got.grad - lam_im_ref.grad).abs().max().item() < 1e-4
    if use_h0:
        assert (h0_re_got.grad - h0_re_ref.grad).abs().max().item() < 1e-4
        assert (h0_im_got.grad - h0_im_ref.grad).abs().max().item() < 1e-4


def test_unitary_ssm_scan_matches_ecosystem_sequence_and_long_seq() -> None:
    torch.manual_seed(2026)
    ssm = TorchUnitarySpectralSSM(d_model=16, d_state=48, bidirectional=False)
    bsz, seq_len = 2, 256
    u = torch.randn(bsz, seq_len, 48)
    h0 = torch.complex(torch.randn(bsz, 48), torch.randn(bsz, 48))

    with torch.no_grad():
        dt, gamma, omega = ssm._dynamics_params(backward=False)
        fft_re, fft_im = ssm._fft_causal_scan(u, dt, gamma, omega, state=h0)

        lam_mag = torch.exp(-dt * gamma)
        lam_ang = dt * omega
        lam_re = lam_mag * torch.cos(lam_ang)
        lam_im = lam_mag * torch.sin(lam_ang)
        u_scaled = u * dt.unsqueeze(0).unsqueeze(0)

        got_re, got_im = th.triton_unitary_ssm_scan(
            u_scaled, None, lam_re, lam_im, h0.real, h0.imag
        )

    seq_re, seq_im = _reference_ssm_scan(u_scaled, None, lam_re, lam_im, h0.real, h0.imag)
    assert (got_re - seq_re).abs().max().item() < 1e-5
    assert (got_im - seq_im).abs().max().item() < 1e-5
    assert (got_re - fft_re).abs().max().item() < 5e-5
    assert (got_im - fft_im).abs().max().item() < 5e-5


def test_unitary_ssm_scan_bfloat16() -> None:
    torch.manual_seed(314)
    bsz, seq_len, d_state = 2, 64, 32
    decay = torch.empty(d_state).uniform_(0.9, 0.98)
    phase = torch.empty(d_state).uniform_(-2.0, 2.0)
    lam_re = (decay * torch.cos(phase)).requires_grad_(True)
    lam_im = (decay * torch.sin(phase)).requires_grad_(True)

    u_re = torch.randn(bsz, seq_len, d_state, dtype=torch.bfloat16, requires_grad=True)
    u_im = torch.randn(bsz, seq_len, d_state, dtype=torch.bfloat16, requires_grad=True)
    h0_re = torch.randn(bsz, d_state, dtype=torch.bfloat16, requires_grad=True)
    h0_im = torch.randn(bsz, d_state, dtype=torch.bfloat16, requires_grad=True)

    h_re, h_im = th.triton_unitary_ssm_scan(u_re, u_im, lam_re, lam_im, h0_re, h0_im)
    assert h_re.dtype == torch.bfloat16
    assert h_im.dtype == torch.bfloat16
    assert torch.isfinite(h_re).all() and torch.isfinite(h_im).all()

    ref_re, ref_im = _reference_ssm_scan(
        u_re.detach(),
        u_im.detach(),
        lam_re.detach(),
        lam_im.detach(),
        h0_re.detach(),
        h0_im.detach(),
    )
    assert (h_re.float() - ref_re).abs().max().item() < 5e-2
    assert (h_im.float() - ref_im).abs().max().item() < 5e-2

    (h_re.float().sum() + h_im.float().sum()).backward()
    for t in (u_re, u_im, lam_re, lam_im, h0_re, h0_im):
        assert t.grad is not None and torch.isfinite(t.grad).all()


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(("seq_len", "head_dim"), [(45, 24), (70, 32)])
def test_born_fidelity_attention_forward_and_backward_parity(
    causal: bool, seq_len: int, head_dim: int
) -> None:
    torch.manual_seed(55)
    bsz, heads = 2, 3
    tau = 2.5

    q_ref = torch.randn(bsz, heads, seq_len, head_dim, requires_grad=True)
    k_ref = torch.randn(bsz, heads, seq_len, head_dim, requires_grad=True)
    v_ref = torch.randn(bsz, heads, seq_len, head_dim, requires_grad=True)

    q_got = q_ref.detach().clone().requires_grad_(True)
    k_got = k_ref.detach().clone().requires_grad_(True)
    v_got = v_ref.detach().clone().requires_grad_(True)

    out_ref = _reference_born_fidelity_attention(q_ref, k_ref, v_ref, tau=tau, causal=causal)
    out_got = th.triton_born_fidelity_attention(q_got, k_got, v_got, tau=tau, causal=causal)

    assert (out_got - out_ref).abs().max().item() < 1e-4

    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_got.backward(grad_out)

    assert (q_got.grad - q_ref.grad).abs().max().item() < 1e-4
    assert (k_got.grad - k_ref.grad).abs().max().item() < 1e-4
    assert (v_got.grad - v_ref.grad).abs().max().item() < 1e-4


def test_born_fidelity_attention_zero_causal_leakage() -> None:
    torch.manual_seed(77)
    bsz, heads, seq_len, head_dim = 2, 2, 48, 24
    q = torch.randn(bsz, heads, seq_len, head_dim)
    k1 = torch.randn(bsz, heads, seq_len, head_dim)
    v1 = torch.randn(bsz, heads, seq_len, head_dim)

    cutoff = 21
    k2 = k1.clone()
    v2 = v1.clone()
    k2[:, :, cutoff + 1 :, :] = torch.randn_like(k2[:, :, cutoff + 1 :, :]) * 5.0
    v2[:, :, cutoff + 1 :, :] = torch.randn_like(v2[:, :, cutoff + 1 :, :]) * 5.0

    out1 = th.triton_born_fidelity_attention(q, k1, v1, tau=3.0, causal=True)
    out2 = th.triton_born_fidelity_attention(q, k2, v2, tau=3.0, causal=True)

    prefix_diff = (out1[:, :, : cutoff + 1, :] - out2[:, :, : cutoff + 1, :]).abs().max().item()
    assert prefix_diff == 0.0
    suffix_diff = (out1[:, :, cutoff + 1 :, :] - out2[:, :, cutoff + 1 :, :]).abs().max().item()
    assert suffix_diff > 1e-3


def test_born_fidelity_attention_bfloat16() -> None:
    torch.manual_seed(88)
    bsz, heads, seq_len, head_dim = 2, 2, 40, 24
    q = torch.randn(bsz, heads, seq_len, head_dim, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(bsz, heads, seq_len, head_dim, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(bsz, heads, seq_len, head_dim, dtype=torch.bfloat16, requires_grad=True)

    out = th.triton_born_fidelity_attention(q, k, v, tau=2.0, causal=True)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    ref = _reference_born_fidelity_attention(
        q.detach(), k.detach(), v.detach(), tau=2.0, causal=True
    )
    assert (out.float() - ref).abs().max().item() < 2e-2

    out.float().sum().backward()
    for t in (q, k, v):
        assert (
            t.grad is not None and t.grad.dtype == torch.bfloat16 and torch.isfinite(t.grad).all()
        )


def _reference_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = x.dtype
    x_f = x.float()
    w_f = weight.float()
    if x.numel() == 0:
        return (x_f * w_f).to(dtype=orig_dtype)
    rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f * rstd * w_f).to(dtype=orig_dtype)


@pytest.mark.parametrize("quant_type", ["nf4", "int4"])
@pytest.mark.parametrize("shape", [(64, 64), (17, 13), (1, 1)])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_nf4_dequantize_parity(
    quant_type: str,
    shape: tuple[int, ...],
    out_dtype: torch.dtype,
) -> None:
    torch.manual_seed(2027)
    w = torch.randn(shape, dtype=torch.float32) * 1.5
    block_size = 64

    if quant_type == "nf4":
        packed, absmax, orig_shape = quantize_nf4_blockwise(w, block_size=block_size)
        ref = dequantize_nf4_blockwise(
            packed, absmax, orig_shape, block_size=block_size, dtype=out_dtype
        )
    else:
        packed, absmax, orig_shape = _quantize_int4_blockwise(w, block_size=block_size)
        ref = _dequantize_int4_blockwise(
            packed, absmax, orig_shape, block_size=block_size, dtype=out_dtype
        )

    got = th.triton_nf4_dequantize(
        packed,
        absmax,
        orig_shape,
        block_size=block_size,
        quant_type=quant_type,
        dtype=out_dtype,
    )

    assert got.shape == shape
    assert got.dtype == out_dtype
    assert torch.isfinite(got).all()
    assert (got.float() - ref.float()).abs().max().item() < 1e-6


def test_nf4_dequantize_odd_block_size_and_empty() -> None:
    torch.manual_seed(101)
    # Odd block_size causes a single byte's high and low nibbles to span two different blocks
    w = torch.randn((17, 13), dtype=torch.float32)
    packed, absmax, orig_shape = quantize_nf4_blockwise(w, block_size=13)
    ref = dequantize_nf4_blockwise(packed, absmax, orig_shape, block_size=13, dtype=torch.float32)
    got = th.triton_nf4_dequantize(
        packed, absmax, orig_shape, block_size=13, quant_type="nf4", dtype=torch.float32
    )
    assert (got - ref).abs().max().item() < 1e-6

    # Empty tensor
    empty_packed = torch.empty((0,), dtype=torch.uint8)
    empty_absmax = torch.empty((0,), dtype=torch.float32)
    empty_out = th.triton_nf4_dequantize(empty_packed, empty_absmax, (0, 16), block_size=64)
    assert empty_out.shape == (0, 16)
    assert empty_out.dtype == torch.float32

    # Validation checks
    with pytest.raises(ValidationError):
        th.triton_nf4_dequantize(packed, absmax, orig_shape, quant_type="fp4")
    with pytest.raises(ValidationError):
        th.triton_nf4_dequantize(packed.to(torch.int8), absmax, orig_shape)


@pytest.mark.parametrize("shape", [(4, 64), (2, 13, 97), (0, 64)])
def test_rmsnorm_forward_and_backward_parity_float32(shape: tuple[int, ...]) -> None:
    torch.manual_seed(303)
    dim = shape[-1]
    eps = 1e-6

    x_ref = torch.randn(shape, dtype=torch.float32, requires_grad=True)
    w_ref = (torch.ones(dim, dtype=torch.float32) + 0.25 * torch.randn(dim)).requires_grad_(True)

    x_got = x_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(True)

    y_ref = _reference_rmsnorm(x_ref, w_ref, eps=eps)
    y_got = th.triton_rmsnorm(x_got, w_got, eps=eps)

    assert y_got.shape == shape
    assert y_got.dtype == torch.float32
    if y_got.numel() > 0:
        assert (y_got - y_ref).abs().max().item() < 1e-5

        # Also check exact parity against ecosystem_sequence._RMSNorm
        rms_mod = _build_rmsnorm_cls()(dim, eps=eps)
        with torch.no_grad():
            rms_mod.weight.copy_(w_ref)
            y_mod = rms_mod(x_ref)
        assert (y_got.detach() - y_mod).abs().max().item() < 1e-5

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_got.backward(grad_out)

    assert x_got.grad is not None and x_got.grad.shape == shape
    assert w_got.grad is not None and w_got.grad.shape == (dim,)
    if y_got.numel() > 0:
        assert (x_got.grad - x_ref.grad).abs().max().item() < 1e-4
        assert (w_got.grad - w_ref.grad).abs().max().item() < 1e-4
    else:
        assert (w_got.grad == 0.0).all()


@pytest.mark.parametrize("shape", [(4, 64), (2, 13, 97), (0, 64)])
def test_rmsnorm_bfloat16_forward_and_backward(shape: tuple[int, ...]) -> None:
    torch.manual_seed(404)
    dim = shape[-1]
    eps = 1e-6

    x_ref = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    w_ref = (
        torch.ones(dim, dtype=torch.bfloat16) + 0.2 * torch.randn(dim, dtype=torch.bfloat16)
    ).requires_grad_(True)

    x_got = x_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(True)

    y_ref = _reference_rmsnorm(x_ref, w_ref, eps=eps)
    y_got = th.triton_rmsnorm(x_got, w_got, eps=eps)

    assert y_got.shape == shape
    assert y_got.dtype == torch.bfloat16
    assert torch.isfinite(y_got).all()
    if y_got.numel() > 0:
        # Both compute in float32 and cast output to bfloat16, so parity is tight
        assert (y_got.float() - y_ref.float()).abs().max().item() < 2e-2

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_got.backward(grad_out)

    assert x_got.grad is not None and x_got.grad.dtype == torch.bfloat16
    assert w_got.grad is not None and w_got.grad.dtype == torch.bfloat16
    assert torch.isfinite(x_got.grad).all() and torch.isfinite(w_got.grad).all()
    if y_got.numel() > 0:
        assert (x_got.grad.float() - x_ref.grad.float()).abs().max().item() < 5e-2
        assert (w_got.grad.float() - w_ref.grad.float()).abs().max().item() < 5e-2
    else:
        assert (w_got.grad == 0.0).all()


def test_rmsnorm_validation_and_noncontiguous() -> None:
    torch.manual_seed(505)
    x = torch.randn(3, 5, 48).transpose(0, 1)  # non-contiguous (5, 3, 48)
    assert not x.is_contiguous()
    w = torch.randn(48)
    y_ref = _reference_rmsnorm(x, w, eps=1e-5)
    y_got = th.triton_rmsnorm(x, w, eps=1e-5)
    assert (y_got - y_ref).abs().max().item() < 1e-5

    with pytest.raises(ValidationError):
        th.triton_rmsnorm(torch.tensor(1.0), torch.ones(1))
    with pytest.raises(ValidationError):
        th.triton_rmsnorm(torch.randn(2, 16), torch.ones(8))
    with pytest.raises(ValidationError):
        th.triton_rmsnorm(torch.randn(2, 16), torch.ones(16), eps=0.0)
