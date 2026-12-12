"""Performance and numerical-parity tests for chunkwise dual-form linear attention and FFT SSM."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from openqml.qml.ecosystem_sequence import (
    TorchQuantumNystromAttention,
    TorchUnitarySpectralSSM,
)


def _born_positive_features_ref(z: torch.Tensor, eps: float) -> torch.Tensor:
    amps = F.elu(z) + 1.0
    probs = amps * amps
    return probs / (probs.sum(dim=-1, keepdim=True) + eps)


def _naive_causal_born_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Direct O(T^2) reference for causal Born-rule linear attention."""
    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(float(head_dim))
    phi_q = _born_positive_features_ref(q * scale, eps)
    phi_k = _born_positive_features_ref(k * scale, eps)
    scores = torch.matmul(phi_q, phi_k.transpose(-1, -2)).tril()
    num = torch.matmul(scores, v)
    den = scores.sum(dim=-1, keepdim=True) + eps
    return num / den


def _legacy_5d_cumsum_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    chunk: int = 256,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Legacy 5D outer-product torch.cumsum causal Born-rule attention for A/B benchmarking."""
    bsz, heads, seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(float(head_dim))
    phi_q = _born_positive_features_ref(q * scale, eps)
    phi_k = _born_positive_features_ref(k * scale, eps)

    if seq_len <= chunk:
        kv = phi_k.unsqueeze(-1) * v.unsqueeze(-2)
        kv_cum = torch.cumsum(kv, dim=2)
        k_cum = torch.cumsum(phi_k, dim=2)
        num = torch.matmul(phi_q.unsqueeze(-2), kv_cum).squeeze(-2)
        den = (phi_q * k_cum).sum(dim=-1, keepdim=True) + eps
        return num / den

    running_kv = torch.zeros((bsz, heads, head_dim, head_dim), device=q.device, dtype=q.dtype)
    running_k = torch.zeros((bsz, heads, head_dim), device=q.device, dtype=q.dtype)
    outputs = []
    for start in range(0, seq_len, chunk):
        stop = min(seq_len, start + chunk)
        qc = phi_q[:, :, start:stop, :]
        kc = phi_k[:, :, start:stop, :]
        vc = v[:, :, start:stop, :]
        kv_c = kc.unsqueeze(-1) * vc.unsqueeze(-2)
        kv_cum = torch.cumsum(kv_c, dim=2) + running_kv.unsqueeze(2)
        k_cum = torch.cumsum(kc, dim=2) + running_k.unsqueeze(2)
        num = torch.matmul(qc.unsqueeze(-2), kv_cum).squeeze(-2)
        den = (qc * k_cum).sum(dim=-1, keepdim=True) + eps
        outputs.append(num / den)
        running_kv = kv_cum[:, :, -1]
        running_k = k_cum[:, :, -1]
    return torch.cat(outputs, dim=2)


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    return env


@pytest.mark.parametrize("seq_len", [1, 7, 63, 64, 65, 130, 257])
def test_chunkwise_dual_form_forward_and_backward_parity(seq_len: int) -> None:
    torch.manual_seed(100 + seq_len)
    bsz, heads, head_dim = 2, 4, 16
    d_model = heads * head_dim
    attn = TorchQuantumNystromAttention(d_model=d_model, num_heads=heads, causal=True)

    q_base = torch.randn(bsz, heads, seq_len, head_dim, dtype=torch.float32)
    k_base = torch.randn(bsz, heads, seq_len, head_dim, dtype=torch.float32)
    v_base = torch.randn(bsz, heads, seq_len, head_dim, dtype=torch.float32)
    grad_out = torch.randn_like(v_base)

    q_new = q_base.clone().requires_grad_(True)
    k_new = k_base.clone().requires_grad_(True)
    v_new = v_base.clone().requires_grad_(True)
    out_new = attn._forward_causal(q_new, k_new, v_new)
    out_new.backward(grad_out)

    q_ref = q_base.clone().requires_grad_(True)
    k_ref = k_base.clone().requires_grad_(True)
    v_ref = v_base.clone().requires_grad_(True)
    out_ref = _naive_causal_born_attention(q_ref, k_ref, v_ref, eps=attn.eps)
    out_ref.backward(grad_out)

    fwd_err = (out_new.detach() - out_ref.detach()).abs().max().item()
    dq_err = (q_new.grad - q_ref.grad).abs().max().item()
    dk_err = (k_new.grad - k_ref.grad).abs().max().item()
    dv_err = (v_new.grad - v_ref.grad).abs().max().item()

    assert fwd_err < 1e-5, f"T={seq_len} forward max error {fwd_err}"
    assert dq_err < 1e-5, f"T={seq_len} dQ max error {dq_err}"
    assert dk_err < 1e-5, f"T={seq_len} dK max error {dk_err}"
    assert dv_err < 1e-5, f"T={seq_len} dV max error {dv_err}"


def test_chunkwise_dual_form_empty_and_single_token() -> None:
    torch.manual_seed(7)
    attn = TorchQuantumNystromAttention(d_model=32, num_heads=4, causal=True).eval()

    x_empty = torch.randn(2, 0, 32)
    y_empty = attn(x_empty)
    assert y_empty.shape == (2, 0, 32)
    assert y_empty.dtype == x_empty.dtype

    q_empty = torch.randn(2, 4, 0, 8)
    assert attn._forward_causal(q_empty, q_empty, q_empty).shape == (2, 4, 0, 8)

    x_one = torch.randn(2, 1, 32, requires_grad=True)
    y_one = attn(x_one)
    assert y_one.shape == (2, 1, 32)
    assert torch.isfinite(y_one).all()
    y_one.pow(2).mean().backward()
    assert x_one.grad is not None and torch.isfinite(x_one.grad).all()


@pytest.mark.parametrize("seq_len,split", [(63, 30), (65, 63), (130, 64), (257, 192)])
def test_chunkwise_dual_form_zero_causal_leakage(seq_len: int, split: int) -> None:
    torch.manual_seed(29 + seq_len)
    attn = TorchQuantumNystromAttention(d_model=32, num_heads=4, causal=True).eval()
    x1 = torch.randn(2, seq_len, 32)
    x2 = x1.clone()
    x2[:, split + 1 :, :] = torch.randn_like(x2[:, split + 1 :, :]) * 10.0

    y1 = attn(x1)
    y2 = attn(x2)
    assert (y1[:, : split + 1, :] - y2[:, : split + 1, :]).abs().max().item() == 0.0


def test_chunkwise_dual_form_bfloat16_amp_and_torch_compile() -> None:
    torch.manual_seed(31)
    attn = TorchQuantumNystromAttention(d_model=64, num_heads=8, causal=True)

    # bfloat16 AMP across multiple chunks (T=130 > chunk=64)
    x_amp = torch.randn(2, 130, 64, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_amp = attn(x_amp)
        assert y_amp.dtype == torch.bfloat16
        loss = y_amp.float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(y_amp.float()).all()
    assert x_amp.grad is not None and torch.isfinite(x_amp.grad).all()

    # torch.compile(backend="aot_eager") on multi-chunk non-divisible length
    compiled = torch.compile(attn, backend="aot_eager")
    x_c = torch.randn(2, 130, 64, requires_grad=True)
    y_c = compiled(x_c)
    y_ref = attn(x_c.detach())
    assert torch.allclose(y_c.detach(), y_ref, atol=1e-5)
    y_c.pow(2).mean().backward()
    assert x_c.grad is not None and torch.isfinite(x_c.grad).all()


@pytest.mark.parametrize("seq_len", [1, 7, 40, 64])
def test_optimized_fft_ssm_step_parity(seq_len: int) -> None:
    torch.manual_seed(53 + seq_len)
    ssm = TorchUnitarySpectralSSM(d_model=32, d_state=24, dropout=0.0).eval()
    x = torch.randn(2, seq_len, 32, dtype=torch.float32)

    # Zero state parity
    y_par, state_par = ssm(x, state=None, return_state=True)
    h = None
    step_outs = []
    for t in range(seq_len):
        y_t, h = ssm.step(x[:, t, :], state=h)
        step_outs.append(y_t)
    y_rec = torch.stack(step_outs, dim=1)
    assert (y_par - y_rec).abs().max().item() < 1e-5
    assert (state_par - h).abs().max().item() < 1e-5

    # Non-zero state parity
    init_h = torch.complex(torch.randn(2, 24), torch.randn(2, 24))
    y_par2, state_par2 = ssm(x, state=init_h, return_state=True)
    h2 = init_h.clone()
    step_outs2 = []
    for t in range(seq_len):
        y_t, h2 = ssm.step(x[:, t, :], state=h2)
        step_outs2.append(y_t)
    y_rec2 = torch.stack(step_outs2, dim=1)
    assert (y_par2 - y_rec2).abs().max().item() < 1e-5
    assert (state_par2 - h2).abs().max().item() < 1e-5


def test_optimized_fft_ssm_long_sequence_exact_fp64_parity() -> None:
    torch.manual_seed(183)
    ssm = TorchUnitarySpectralSSM(d_model=32, d_state=24, dropout=0.0).eval()
    ssm64 = TorchUnitarySpectralSSM(d_model=32, d_state=24, dropout=0.0).double().eval()
    ssm64.load_state_dict({k: v.double() for k, v in ssm.state_dict().items()})

    x = torch.randn(2, 130, 32, dtype=torch.float32)
    init_h = torch.complex(torch.randn(2, 24), torch.randn(2, 24))

    y_par, state_par = ssm(x, state=init_h, return_state=True)
    y_exact, state_exact = ssm64(x.double(), state=init_h.to(torch.complex128), return_state=True)
    assert (y_par.double() - y_exact).abs().max().item() < 1e-5
    assert (state_par.to(torch.complex128) - state_exact).abs().max().item() < 1e-5


def test_optimized_ssm_amp_compile_and_triton_interpret() -> None:
    torch.manual_seed(71)
    ssm = TorchUnitarySpectralSSM(d_model=32, d_state=24)

    x_amp = torch.randn(2, 65, 32, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_amp = ssm(x_amp)
        assert y_amp.dtype == torch.bfloat16
        loss = y_amp.float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(y_amp.float()).all()
    assert x_amp.grad is not None and torch.isfinite(x_amp.grad).all()

    compiled = torch.compile(ssm, backend="aot_eager")
    x_c = torch.randn(2, 65, 32, requires_grad=True)
    y_c = compiled(x_c)
    assert torch.allclose(y_c.detach(), ssm(x_c.detach()), atol=1e-5)
    y_c.pow(2).mean().backward()
    assert x_c.grad is not None and torch.isfinite(x_c.grad).all()

    # Run TRITON_INTERPRET=1 in a clean subprocess so Triton reads the env var at import time
    env = _subprocess_env()
    env["TRITON_INTERPRET"] = "1"
    code = "\n".join(
        [
            "import torch",
            "from openqml.qml.ecosystem_sequence import HybridQuantumTransformerBlock",
            "torch.manual_seed(0)",
            "blk = HybridQuantumTransformerBlock(d_model=32, mixer='ssm', ffn='standard', d_state=24)",
            "y = blk(torch.randn(2, 32, 32))",
            "assert y.shape == (2, 32, 32) and torch.isfinite(y).all()",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr


def test_lazy_import_preserved() -> None:
    code = "import sys, openqml.qml.ecosystem_sequence; assert 'torch' not in sys.modules"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=_subprocess_env(),
    )
    assert proc.returncode == 0, proc.stderr


def _measure_ms_and_alloc_mb(fn, *, warmup: int = 1, iters: int = 3) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    ms = (time.perf_counter() - t0) / iters * 1000.0
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        fn()
    alloc_mb = (
        sum(e.cpu_memory_usage for e in prof.key_averages() if e.cpu_memory_usage > 0)
        / (1024.0 * 1024.0)
    )
    return ms, alloc_mb


@pytest.mark.parametrize("seq_len", [1024, 2048])
def test_chunkwise_dual_form_speedup_and_memory_reduction(seq_len: int) -> None:
    torch.manual_seed(99)
    bsz, heads, head_dim = 4, 8, 32
    d_model = heads * head_dim
    attn = TorchQuantumNystromAttention(d_model=d_model, num_heads=heads, causal=True).eval()

    q = torch.randn(bsz, heads, seq_len, head_dim)
    k = torch.randn(bsz, heads, seq_len, head_dim)
    v = torch.randn(bsz, heads, seq_len, head_dim)

    with torch.no_grad():
        old_ms, old_mb = _measure_ms_and_alloc_mb(
            lambda: _legacy_5d_cumsum_causal_attention(q, k, v, chunk=256, eps=attn.eps),
            warmup=1,
            iters=2,
        )
        new_ms, new_mb = _measure_ms_and_alloc_mb(
            lambda: attn._forward_causal(q, k, v),
            warmup=1,
            iters=3,
        )
        out_old = _legacy_5d_cumsum_causal_attention(q, k, v, chunk=256, eps=attn.eps)
        out_new = attn._forward_causal(q, k, v)

    assert (out_new - out_old).abs().max().item() < 1e-5
    assert new_ms < old_ms, f"Expected speedup at T={seq_len}: new={new_ms:.2f}ms vs old={old_ms:.2f}ms"
    assert new_mb < old_mb * 0.5, (
        f"Expected >2x allocation reduction at T={seq_len}: new={new_mb:.2f}MB vs old={old_mb:.2f}MB"
    )
