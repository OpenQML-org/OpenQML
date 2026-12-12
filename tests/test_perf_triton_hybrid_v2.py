"""Correctness and TRITON_INTERPRET=1 verification tests for fused Triton hybrid kernels."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from openqml.errors import ValidationError  # noqa: E402
from openqml.qml import _triton_hybrid as th  # noqa: E402
from openqml.qml.ecosystem_advanced import (  # noqa: E402
    dequantize_nf4_blockwise,
    quantize_nf4_blockwise,
)


def _reference_rmsnorm_residual(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    h = x.float() if residual is None else (x.float() + residual.float())
    rstd = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = h * rstd * weight.float()
    return y.to(dtype=x.dtype), h.to(dtype=x.dtype)


def _reference_dense_causal_linear_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    feature_map: str = "born",
    scale: float | None = None,
    eps: float = 1e-6,
    normalize: bool = True,
) -> torch.Tensor:
    d_k = q.shape[-1]
    s = (1.0 if feature_map in ("none", "identity") else 1.0 / math.sqrt(float(d_k))) if scale is None else scale

    def _phi(z: torch.Tensor) -> torch.Tensor:
        zf = z.float() * s
        if feature_map == "born":
            amps = F.elu(zf) + 1.0
            probs = amps * amps
            return probs / (probs.sum(dim=-1, keepdim=True) + eps)
        if feature_map == "elu":
            return F.elu(zf) + 1.0
        return zf

    pq = _phi(q)
    pk = _phi(k)
    scores = torch.matmul(pq, pk.transpose(-1, -2)).tril()
    num = torch.matmul(scores, v.float())
    if normalize:
        den = scores.sum(dim=-1, keepdim=True) + eps
        out = num / den
    else:
        out = num
    return out.to(dtype=q.dtype)


def test_strict_lazy_imports_subprocess() -> None:
    """Importing openqml, openqml.qml, and _triton_hybrid must never eagerly load torch or triton."""
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.qml\n"
        "import openqml.qml._triton_hybrid as m\n"
        "assert 'torch' not in sys.modules, 'torch eagerly imported'\n"
        "assert 'triton' not in sys.modules, 'triton eagerly imported'\n"
        "assert hasattr(m, 'triton_chunkwise_causal_attention')\n"
        "assert hasattr(m, 'triton_rmsnorm')\n"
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


@pytest.mark.parametrize("shape", [(4, 37), (2, 7, 128), (3, 5, 257)])
@pytest.mark.parametrize("return_residual", [False, True])
@pytest.mark.parametrize("use_triton", [True, False])
def test_rmsnorm_fused_residual_forward_and_backward_parity(
    shape: tuple[int, ...],
    return_residual: bool,
    use_triton: bool,
) -> None:
    torch.manual_seed(3001)
    dim = shape[-1]
    x = torch.randn(shape, dtype=torch.float32, requires_grad=True)
    res = torch.randn(shape, dtype=torch.float32, requires_grad=True)
    w = torch.randn(dim, dtype=torch.float32, requires_grad=True)

    x_ref = x.detach().clone().requires_grad_(True)
    res_ref = res.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    y_ref, h_ref = _reference_rmsnorm_residual(x_ref, w_ref, eps=1e-6, residual=res_ref)

    env_val = "1" if use_triton else "0"
    with patch.dict(os.environ, {"TRITON_INTERPRET": env_val}):
        out = th.triton_rmsnorm(x, w, eps=1e-6, residual=res, return_residual=return_residual)

    if return_residual:
        y, h = out
        assert h.shape == shape
        assert (h - h_ref).abs().max().item() < 1e-5
    else:
        y = out

    assert y.shape == shape
    assert y.dtype == torch.float32
    assert torch.isfinite(y).all()
    assert (y - y_ref).abs().max().item() < 1e-4

    grad_y = torch.randn_like(y)
    if return_residual:
        grad_h = torch.randn_like(h)
        (y * grad_y + h * grad_h).sum().backward()
        (y_ref * grad_y + h_ref * grad_h).sum().backward()
    else:
        (y * grad_y).sum().backward()
        (y_ref * grad_y).sum().backward()

    for got_g, ref_g in ((x.grad, x_ref.grad), (res.grad, res_ref.grad), (w.grad, w_ref.grad)):
        assert got_g is not None and ref_g is not None
        assert torch.isfinite(got_g).all()
        assert (got_g - ref_g).abs().max().item() < 1e-4


def test_rmsnorm_fused_residual_multiblock_and_branch_grads() -> None:
    """Verify multi-block tiling (n_cols > 4096) and single-branch backward (residual-only grad)."""
    torch.manual_seed(3002)
    shape = (2, 4113)
    x = torch.randn(shape, dtype=torch.float32, requires_grad=True)
    res = torch.randn(shape, dtype=torch.float32, requires_grad=True)
    w = torch.randn(shape[-1], dtype=torch.float32, requires_grad=True)

    x_ref = x.detach().clone().requires_grad_(True)
    res_ref = res.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        y, h = th.triton_rmsnorm(x, w, eps=1e-5, residual=res, return_residual=True)
    y_ref, h_ref = _reference_rmsnorm_residual(x_ref, w_ref, eps=1e-5, residual=res_ref)

    assert (y - y_ref).abs().max().item() < 1e-4
    assert (h - h_ref).abs().max().item() < 1e-5

    gy = torch.randn_like(y)
    gh = torch.randn_like(h)
    (y * gy + h * gh).sum().backward()
    (y_ref * gy + h_ref * gh).sum().backward()

    assert (x.grad - x_ref.grad).abs().max().item() < 1e-4
    assert (res.grad - res_ref.grad).abs().max().item() < 1e-4
    assert (w.grad - w_ref.grad).abs().max().item() < 1e-4

    # Residual-branch-only gradient (grad_out is None)
    x2 = torch.randn(3, 64, dtype=torch.float32, requires_grad=True)
    r2 = torch.randn(3, 64, dtype=torch.float32, requires_grad=True)
    w2 = torch.randn(64, dtype=torch.float32, requires_grad=True)
    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        _, h2 = th.triton_rmsnorm(x2, w2, eps=1e-6, residual=r2, return_residual=True)
    gh2 = torch.randn_like(h2)
    (h2 * gh2).sum().backward()
    assert (x2.grad - gh2).abs().max().item() < 1e-6
    assert (r2.grad - gh2).abs().max().item() < 1e-6
    assert w2.grad is not None and torch.all(w2.grad == 0)


def test_rmsnorm_residual_low_precision_edge_cases_and_validation() -> None:
    torch.manual_seed(3003)
    for dt in (torch.bfloat16, torch.float16):
        x = torch.randn(2, 5, 48, dtype=dt, requires_grad=True)
        res = torch.randn(2, 5, 48, dtype=dt, requires_grad=True)
        w = torch.randn(48, dtype=dt, requires_grad=True)
        with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
            y, h = th.triton_rmsnorm(x, w, eps=1e-5, residual=res, return_residual=True)
        y_ref, h_ref = _reference_rmsnorm_residual(x.detach(), w.detach(), eps=1e-5, residual=res.detach())
        assert y.dtype == dt and h.dtype == dt
        tol = 2e-2 if dt == torch.bfloat16 else 5e-3
        assert (y.float() - y_ref.float()).abs().max().item() < tol
        assert (h.float() - h_ref.float()).abs().max().item() < tol
        (y.float().sum() + h.float().sum()).backward()
        assert torch.isfinite(x.grad).all() and torch.isfinite(res.grad).all() and torch.isfinite(w.grad).all()

    # Empty & meta tensors
    x_empty = torch.empty((0, 32), dtype=torch.float32, requires_grad=True)
    r_empty = torch.empty((0, 32), dtype=torch.float32, requires_grad=True)
    w_empty = torch.ones(32, dtype=torch.float32, requires_grad=True)
    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        ye, he = th.triton_rmsnorm(x_empty, w_empty, residual=r_empty, return_residual=True)
    assert ye.shape == (0, 32) and he.shape == (0, 32)
    (ye.sum() + he.sum()).backward()
    assert x_empty.grad.shape == (0, 32) and r_empty.grad.shape == (0, 32) and torch.all(w_empty.grad == 0)

    xm = torch.empty((2, 32), device="meta")
    rm = torch.empty((2, 32), device="meta")
    wm = torch.empty((32,), device="meta")
    ym, hm = th.triton_rmsnorm(xm, wm, residual=rm, return_residual=True)
    assert ym.is_meta and hm.is_meta and ym.shape == (2, 32)

    # Validation
    with pytest.raises(ValidationError):
        th.triton_rmsnorm(torch.randn(2, 16), torch.ones(16), residual=torch.randn(2, 15))
    with pytest.raises(ValidationError):
        th.triton_rmsnorm(torch.randn(2, 16), torch.ones(16), return_residual="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize("feature_map", ["born", "elu", "none"])
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize(
    ("seq_len", "d_k", "d_v", "chunk_size"),
    [
        (19, 16, 16, 16),
        (53, 24, 32, 16),
        (71, 32, 20, 32),
    ],
)
def test_chunkwise_causal_attention_triton_forward_and_backward_parity(
    feature_map: str,
    normalize: bool,
    seq_len: int,
    d_k: int,
    d_v: int,
    chunk_size: int,
) -> None:
    torch.manual_seed(4001)
    bsz, heads = 2, 3
    if feature_map == "none":
        q = F.softplus(torch.randn(bsz, heads, seq_len, d_k, dtype=torch.float32)) + 0.05
        k = F.softplus(torch.randn(bsz, heads, seq_len, d_k, dtype=torch.float32)) + 0.05
        q = q.detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
    else:
        q = torch.randn(bsz, heads, seq_len, d_k, dtype=torch.float32, requires_grad=True)
        k = torch.randn(bsz, heads, seq_len, d_k, dtype=torch.float32, requires_grad=True)
    v = torch.randn(bsz, heads, seq_len, d_v, dtype=torch.float32, requires_grad=True)

    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)

    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        out = th.triton_chunkwise_causal_attention(
            q,
            k,
            v,
            feature_map=feature_map,
            eps=1e-6,
            chunk_size=chunk_size,
            normalize=normalize,
        )

    out_ref = _reference_dense_causal_linear_attn(
        q_ref,
        k_ref,
        v_ref,
        feature_map=feature_map,
        eps=1e-6,
        normalize=normalize,
    )

    assert out.shape == (bsz, heads, seq_len, d_v)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    if normalize:
        fwd_err = (out - out_ref).abs().max().item()
        assert fwd_err < 1e-4, f"Forward max err {fwd_err}"
    else:
        torch.testing.assert_close(out, out_ref, rtol=1e-4, atol=1e-4)

    grad_out = torch.randn_like(out)
    (out * grad_out).sum().backward()
    (out_ref * grad_out).sum().backward()

    for name, got_g, ref_g in (
        ("dq", q.grad, q_ref.grad),
        ("dk", k.grad, k_ref.grad),
        ("dv", v.grad, v_ref.grad),
    ):
        assert got_g is not None and ref_g is not None
        assert torch.isfinite(got_g).all()
        if normalize:
            g_err = (got_g - ref_g).abs().max().item()
            assert g_err < 1e-4, f"{name} max err {g_err}"
        else:
            torch.testing.assert_close(got_g, ref_g, rtol=1e-4, atol=1e-4)


def test_chunkwise_causal_attention_fallback_parity_and_chunk_invariance() -> None:
    """Verify Triton interpreter, PyTorch fallback, and different chunk sizes all agree."""
    torch.manual_seed(4002)
    q = torch.randn(2, 2, 97, 28, dtype=torch.float32)
    k = torch.randn(2, 2, 97, 28, dtype=torch.float32)
    v = torch.randn(2, 2, 97, 36, dtype=torch.float32)

    ref = _reference_dense_causal_linear_attn(q, k, v, feature_map="born", eps=1e-6, normalize=True)

    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        out_c16 = th.triton_chunkwise_causal_attention(q, k, v, chunk_size=16)
        out_c32 = th.triton_chunkwise_causal_attention(q, k, v, chunk_size=32)
        out_c64 = th.triton_chunkwise_causal_attention(q, k, v, chunk_size=64)

    with patch.dict(os.environ, {"TRITON_INTERPRET": "0"}):
        out_cpu = th.triton_chunkwise_causal_attention(q, k, v, chunk_size=32)

    assert (out_c16 - ref).abs().max().item() < 1e-5
    assert (out_c32 - ref).abs().max().item() < 1e-5
    assert (out_c64 - ref).abs().max().item() < 1e-5
    assert (out_cpu - ref).abs().max().item() < 1e-5
    assert (out_c16 - out_c64).abs().max().item() < 1e-5


def test_chunkwise_causal_attention_zero_future_leakage() -> None:
    """Perturbing keys/values strictly after t0 must produce zero change at positions <= t0."""
    torch.manual_seed(4003)
    seq_len = 67
    t0 = 35
    q = torch.randn(1, 2, seq_len, 24, dtype=torch.float32)
    k1 = torch.randn(1, 2, seq_len, 24, dtype=torch.float32)
    v1 = torch.randn(1, 2, seq_len, 24, dtype=torch.float32)

    k2 = k1.clone()
    v2 = v1.clone()
    k2[:, :, t0 + 1 :, :] = torch.randn_like(k2[:, :, t0 + 1 :, :]) * 5.0
    v2[:, :, t0 + 1 :, :] = torch.randn_like(v2[:, :, t0 + 1 :, :]) * 5.0

    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        o1 = th.triton_chunkwise_causal_attention(q, k1, v1, chunk_size=16)
        o2 = th.triton_chunkwise_causal_attention(q, k2, v2, chunk_size=16)

    assert (o1[:, :, : t0 + 1, :] - o2[:, :, : t0 + 1, :]).abs().max().item() == 0.0
    assert (o1[:, :, t0 + 1 :, :] - o2[:, :, t0 + 1 :, :]).abs().max().item() > 1e-3


def test_chunkwise_causal_attention_low_precision_edge_cases_and_validation() -> None:
    torch.manual_seed(4004)
    for dt in (torch.bfloat16, torch.float16):
        q = torch.randn(1, 2, 40, 24, dtype=dt, requires_grad=True)
        k = torch.randn(1, 2, 40, 24, dtype=dt, requires_grad=True)
        v = torch.randn(1, 2, 40, 24, dtype=dt, requires_grad=True)
        with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
            out = th.triton_chunkwise_causal_attention(q, k, v, chunk_size=16)
        ref = _reference_dense_causal_linear_attn(q.detach(), k.detach(), v.detach())
        assert out.dtype == dt
        tol = 2e-2 if dt == torch.bfloat16 else 5e-3
        assert (out.float() - ref.float()).abs().max().item() < tol
        out.float().sum().backward()
        assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()

    # Large head_dim fallback (D_k > 128)
    ql = torch.randn(1, 1, 35, 144, dtype=torch.float32)
    kl = torch.randn(1, 1, 35, 144, dtype=torch.float32)
    vl = torch.randn(1, 1, 35, 144, dtype=torch.float32)
    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        ol = th.triton_chunkwise_causal_attention(ql, kl, vl, chunk_size=16)
    ol_ref = _reference_dense_causal_linear_attn(ql, kl, vl)
    assert (ol - ol_ref).abs().max().item() < 1e-5

    # Empty and meta tensors
    qe = torch.empty((2, 2, 0, 16), dtype=torch.float32)
    ke = torch.empty((2, 2, 0, 16), dtype=torch.float32)
    ve = torch.empty((2, 2, 0, 24), dtype=torch.float32)
    oe = th.triton_chunkwise_causal_attention(qe, ke, ve)
    assert oe.shape == (2, 2, 0, 24)

    qm = torch.empty((1, 2, 32, 16), device="meta")
    km = torch.empty((1, 2, 32, 16), device="meta")
    vm = torch.empty((1, 2, 32, 20), device="meta")
    om = th.triton_chunkwise_causal_attention(qm, km, vm)
    assert om.is_meta and om.shape == (1, 2, 32, 20)

    # Validation errors
    with pytest.raises(ValidationError):
        th.triton_chunkwise_causal_attention(torch.randn(1, 2, 16, 16), torch.randn(1, 2, 16, 16), torch.randn(1, 2, 16, 16), chunk_size=24)
    with pytest.raises(ValidationError):
        th.triton_chunkwise_causal_attention(torch.randn(1, 2, 16, 16), torch.randn(1, 2, 16, 16), torch.randn(1, 2, 16, 16), feature_map="invalid")
    with pytest.raises(ValidationError):
        th.triton_chunkwise_causal_attention(torch.randn(1, 2, 16, 16), torch.randn(1, 2, 16, 15), torch.randn(1, 2, 16, 16))


def test_swiglu_partial_grad_and_nf4_lut_cache_parity() -> None:
    """Verify SwiGLU single-branch backward and cached NF4 LUT reuse."""
    torch.manual_seed(5001)
    # Only gate requires grad
    g1 = torch.randn(4, 33, dtype=torch.float32, requires_grad=True)
    u1 = torch.randn(4, 33, dtype=torch.float32, requires_grad=False)
    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        y1 = th.triton_swiglu(g1, u1)
    grad_out = torch.randn_like(y1)
    (y1 * grad_out).sum().backward()

    g1_ref = g1.detach().clone().requires_grad_(True)
    (F.silu(g1_ref) * u1 * grad_out).sum().backward()
    assert (g1.grad - g1_ref.grad).abs().max().item() < 1e-5
    assert u1.grad is None

    # Only up requires grad
    g2 = torch.randn(4, 33, dtype=torch.float32, requires_grad=False)
    u2 = torch.randn(4, 33, dtype=torch.float32, requires_grad=True)
    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        y2 = th.triton_swiglu(g2, u2)
    (y2 * grad_out).sum().backward()
    u2_ref = u2.detach().clone().requires_grad_(True)
    (F.silu(g2) * u2_ref * grad_out).sum().backward()
    assert (u2.grad - u2_ref.grad).abs().max().item() < 1e-5
    assert g2.grad is None

    # NF4 LUT caching and even vs odd block_size parity
    w = torch.randn(29, 37, dtype=torch.float32)
    for bsize in (64, 13):
        packed, absmax, shape = quantize_nf4_blockwise(w, block_size=bsize)
        ref = dequantize_nf4_blockwise(packed, absmax, shape, block_size=bsize, dtype=torch.float32)
        with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
            got1 = th.triton_nf4_dequantize(packed, absmax, shape, block_size=bsize)
            got2 = th.triton_nf4_dequantize(packed, absmax, shape, block_size=bsize)
        assert (got1 - ref).abs().max().item() < 1e-6
        assert torch.equal(got1, got2)
