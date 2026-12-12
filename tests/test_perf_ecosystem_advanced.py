"""Correctness and performance tests for openqml.qml.ecosystem_advanced."""

from __future__ import annotations

import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

import openqml.qml.ecosystem_advanced as adv
from openqml.qml.ecosystem import _apply_butterfly_orthogonal
from openqml.qml.ecosystem_advanced import (
    MPOQuantizedLoRALinear,
    QuantumButterflyMoE,
    _NF4_CODEBOOK,
    _dequantize_int4_blockwise,
    _quantize_int4_blockwise,
    analyze_hybrid_model,
    dequantize_nf4_blockwise,
    quantize_nf4_blockwise,
)


def _reference_nibble_dequantize(
    packed_uint8: torch.Tensor,
    absmax: torch.Tensor,
    orig_shape: tuple[int, ...],
    block_size: int,
    quant_type: str = "nf4",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference nibble-shift dequantizer for exact numerical verification."""
    numel = 1
    for s in orig_shape:
        numel *= s
    if numel == 0:
        return torch.empty(orig_shape, device=packed_uint8.device, dtype=dtype)
    flat = packed_uint8.reshape(-1)
    high = (flat >> 4) & 0x0F
    low = flat & 0x0F
    codes = torch.stack((high, low), dim=-1).reshape(-1)[:numel].long()
    if quant_type == "nf4":
        cb = torch.tensor(_NF4_CODEBOOK, device=packed_uint8.device, dtype=torch.float32)
    else:
        cb = (torch.arange(16, device=packed_uint8.device, dtype=torch.float32) - 7.0) / 7.0
    vals = cb[codes]
    n_blocks = (numel + block_size - 1) // block_size
    padded_numel = n_blocks * block_size
    if padded_numel > numel:
        vals = F.pad(vals, (0, padded_numel - numel))
    scales = absmax.to(device=packed_uint8.device, dtype=torch.float32).reshape(n_blocks, 1)
    dequant = (vals.reshape(n_blocks, block_size) * scales).reshape(-1)[:numel]
    return dequant.reshape(orig_shape).to(dtype=dtype)


def _reference_butterfly_moe_forward(
    moe: QuantumButterflyMoE,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference per-expert loop Butterfly MoE forward for exact parity checks."""
    bsz, seq_len, _ = x.shape
    out_dtype = x.dtype
    logits = moe.router(x)
    probs = F.softmax(logits.float(), dim=-1)
    topk_probs, topk_idx = torch.topk(probs, k=moe.top_k, dim=-1)
    topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)

    probs_flat = probs.reshape(-1, moe.num_experts)
    idx_flat = topk_idx.reshape(-1, moe.top_k)
    weights_flat = topk_weights.reshape(-1, moe.top_k)
    n_tokens = int(probs_flat.shape[0])

    one_hot = F.one_hot(idx_flat, num_classes=moe.num_experts).float()
    f_e = one_hot.sum(dim=(0, 1)) / float(n_tokens * moe.top_k)
    p_e = probs_flat.mean(dim=0)
    aux_loss = float(moe.num_experts) * torch.sum(f_e * p_e)

    hidden = F.silu(moe.w_gate(x)) * moe.w_up(x)
    h_base = moe.w_down(hidden).to(dtype=out_dtype)
    h_flat = h_base.reshape(n_tokens, moe.d_model)

    if moe.depth == 0 or moe.num_blocks == 0:
        return h_base, aux_loss

    out_flat = torch.zeros_like(h_flat)
    for e in range(moe.num_experts):
        mask = idx_flat == e
        if not bool(mask.any().item()):
            continue
        tok_pos, slot_pos = torch.nonzero(mask, as_tuple=True)
        h_e = h_flat[tok_pos]
        rot_e = _apply_butterfly_orthogonal(h_e, moe.expert_angles[e], moe.block_size)
        w_e = weights_flat[tok_pos, slot_pos].to(dtype=out_dtype).unsqueeze(-1)
        out_flat.index_add_(0, tok_pos, rot_e * w_e)
    return out_flat.reshape(bsz, seq_len, moe.d_model), aux_loss


@pytest.mark.parametrize("module_name", ["openqml", "openqml.qml", "openqml.qml.ecosystem_advanced"])
def test_strict_lazy_imports_in_subprocess(module_name: str) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    src_path = str(repo_root / "src")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    )
    code = (
        f"import sys; import {module_name}; "
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


@pytest.mark.parametrize(
    "shape,block_size",
    [
        ((128, 128), 64),
        ((256, 256), 32),
        ((17, 19), 64),
        ((13,), 7),
        ((7, 5, 3), 16),
        ((1, 1), 1),
        ((0, 8), 64),
    ],
)
@pytest.mark.parametrize("quant_type", ["nf4", "int4"])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_lut_dequantize_exact_equivalence(
    shape: tuple[int, ...],
    block_size: int,
    quant_type: str,
    out_dtype: torch.dtype,
) -> None:
    torch.manual_seed(123)
    w = torch.randn(shape, dtype=torch.float32) if all(s > 0 for s in shape) else torch.empty(shape)
    if quant_type == "nf4":
        packed, absmax, orig_shape = quantize_nf4_blockwise(w, block_size=block_size)
        got = dequantize_nf4_blockwise(
            packed, absmax, orig_shape, block_size=block_size, dtype=out_dtype
        )
    else:
        packed, absmax, orig_shape = _quantize_int4_blockwise(w, block_size=block_size)
        got = _dequantize_int4_blockwise(
            packed, absmax, orig_shape, block_size=block_size, dtype=out_dtype
        )
    ref = _reference_nibble_dequantize(
        packed, absmax, orig_shape, block_size=block_size, quant_type=quant_type, dtype=out_dtype
    )
    assert got.dtype == out_dtype
    assert got.shape == shape
    if got.numel() > 0:
        assert torch.equal(got, ref)


@pytest.mark.parametrize(
    "in_features,out_features,n_modes,quant_type,bias",
    [
        (8, 8, 1, "nf4", True),
        (64, 64, 2, "nf4", True),
        (128, 128, 3, "int4", False),
        (37, 53, None, "nf4", True),
        (256, 128, 3, "nf4", True),
    ],
)
def test_mpo_qlora_zero_materialization_forward_backward_equivalence(
    in_features: int,
    out_features: int,
    n_modes: int | None,
    quant_type: str,
    bias: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(42)
    base = nn.Linear(in_features, out_features, bias=bias)
    qlora = MPOQuantizedLoRALinear.from_linear(
        base,
        bond_dim=4,
        n_modes=n_modes,
        alpha=8.0,
        block_size=32,
        quant_type=quant_type,
    )
    with torch.no_grad():
        for core in qlora.mpo_cores:
            core.normal_(mean=0.0, std=0.05)

    # Compute dense reference output and gradients via delta_weight()
    x_data = torch.randn(3, 5, in_features)
    x_ref = x_data.clone().requires_grad_(True)
    w_base = qlora.dequantize_base_weight(dtype=torch.float32)
    w_delta = qlora.delta_weight(dtype=torch.float32)
    y_ref = F.linear(x_ref, w_base + w_delta, qlora.base_bias)
    y_ref.pow(2).mean().backward()
    ref_x_grad = x_ref.grad.detach().clone()
    ref_core_grads = [c.grad.detach().clone() for c in qlora.mpo_cores]

    # Verify forward never calls _materialize_mpo_weight
    qlora.zero_grad(set_to_none=True)
    def _forbid_materialize(*args, **kwargs):
        raise AssertionError("_materialize_mpo_weight must not be called in forward()")

    monkeypatch.setattr(adv, "_materialize_mpo_weight", _forbid_materialize)

    x_opt = x_data.clone().requires_grad_(True)
    y_opt = qlora(x_opt)
    y_opt.pow(2).mean().backward()

    assert torch.allclose(y_opt, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_opt.grad, ref_x_grad, atol=1e-5, rtol=1e-5)
    for c, g_ref in zip(qlora.mpo_cores, ref_core_grads, strict=True):
        assert c.grad is not None
        assert torch.allclose(c.grad, g_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "d_model,num_experts,top_k,block_size",
    [
        (64, 8, 2, 16),   # block_bmm path
        (32, 20, 2, 8),   # grouped_bmm path (num_experts > 16)
        (128, 4, 2, 64),  # grouped_stages path (block_size > 32)
        (40, 4, 2, 16),   # tail dims (active_dim=32 < d_model=40)
        (1, 2, 1, 2),     # depth == 0 degenerate edge case
    ],
)
def test_quantum_butterfly_moe_exact_forward_backward_equivalence(
    d_model: int,
    num_experts: int,
    top_k: int,
    block_size: int,
) -> None:
    torch.manual_seed(99)
    moe_ref = QuantumButterflyMoE(
        d_model=d_model,
        num_experts=num_experts,
        top_k=top_k,
        ffn_mult=2,
        block_size=block_size,
        dropout=0.0,
        router_jitter=0.0,
    )
    moe_opt = QuantumButterflyMoE(
        d_model=d_model,
        num_experts=num_experts,
        top_k=top_k,
        ffn_mult=2,
        block_size=block_size,
        dropout=0.0,
        router_jitter=0.0,
    )
    moe_opt.load_state_dict(moe_ref.state_dict())

    x_data = torch.randn(2, 10, d_model)
    x_ref = x_data.clone().requires_grad_(True)
    x_opt = x_data.clone().requires_grad_(True)

    y_ref, aux_ref = _reference_butterfly_moe_forward(moe_ref, x_ref)
    y_opt, aux_opt = moe_opt(x_opt, return_aux_loss=True)

    assert torch.allclose(y_opt, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(aux_opt, aux_ref, atol=1e-5, rtol=1e-5)

    (y_ref.pow(2).mean() + 0.01 * aux_ref).backward()
    (y_opt.pow(2).mean() + 0.01 * aux_opt).backward()

    assert torch.allclose(x_opt.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_opt) in zip(
        moe_ref.named_parameters(), moe_opt.named_parameters(), strict=True
    ):
        if p_ref.grad is None:
            assert p_opt.grad is None or torch.allclose(
                p_opt.grad, torch.zeros_like(p_opt.grad), atol=1e-6
            ), f"Unexpected nonzero grad for {name}"
        else:
            assert p_opt.grad is not None, f"Missing grad for {name}"
            assert torch.allclose(p_opt.grad, p_ref.grad, atol=1e-5, rtol=1e-5), (
                f"Grad mismatch on {name}: max_err={(p_opt.grad - p_ref.grad).abs().max().item()}"
            )


def test_quantum_butterfly_moe_bfloat16_amp_all_regimes() -> None:
    torch.manual_seed(7)
    for d_model, num_experts, block_size in [(64, 8, 16), (32, 20, 8), (128, 4, 64)]:
        moe = QuantumButterflyMoE(
            d_model=d_model, num_experts=num_experts, top_k=2, ffn_mult=2, block_size=block_size
        )
        x = torch.randn(2, 8, d_model, requires_grad=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            y, aux = moe(x, return_aux_loss=True)
            loss = y.pow(2).mean() + 0.01 * aux
        loss.backward()
        assert y.dtype == torch.bfloat16
        assert torch.isfinite(y).all()
        assert torch.isfinite(aux)
        assert x.grad is not None and torch.isfinite(x.grad).all()


def test_analyze_hybrid_model_consistency() -> None:
    torch.manual_seed(21)
    model = nn.Sequential(
        MPOQuantizedLoRALinear.from_linear(nn.Linear(64, 64, bias=True), bond_dim=4, block_size=32),
        QuantumButterflyMoE(d_model=64, num_experts=8, top_k=2, ffn_mult=2, block_size=16),
    )
    with torch.no_grad():
        model[0].mpo_cores[-1].normal_(mean=0.0, std=0.1)
    report = analyze_hybrid_model(model)
    assert report.mpo_module_count == 1
    assert report.moe_module_count == 1
    assert report.butterfly_module_count == 1
    assert report.quantized_weight_elements == 64 * 64
    assert report.mean_mpo_entanglement_entropy > 0.0
    assert report.butterfly_rms_angle > 0.0


def test_benchmark_nf4_lut_beats_nibble_reference() -> None:
    torch.manual_seed(0)
    w = torch.randn(1024, 1024, dtype=torch.float32)
    packed, absmax, orig_shape = quantize_nf4_blockwise(w, block_size=64)

    def _median_ms(fn, runs: int = 3) -> float:
        fn()
        samples = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(samples)

    t_ref = _median_ms(
        lambda: _reference_nibble_dequantize(packed, absmax, orig_shape, block_size=64)
    )
    t_opt = _median_ms(
        lambda: dequantize_nf4_blockwise(packed, absmax, orig_shape, block_size=64)
    )
    assert t_opt < t_ref


def test_benchmark_butterfly_moe_beats_per_expert_loop() -> None:
    torch.manual_seed(11)
    moe = QuantumButterflyMoE(d_model=256, num_experts=8, top_k=2, ffn_mult=4, block_size=16)
    x = torch.randn(4, 128, 256)

    def _median_ms(fn, runs: int = 3) -> float:
        fn()
        samples = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(samples)

    def run_ref() -> None:
        moe.zero_grad(set_to_none=True)
        y, aux = _reference_butterfly_moe_forward(moe, x)
        (y.pow(2).mean() + 0.01 * aux).backward()

    def run_opt() -> None:
        moe.zero_grad(set_to_none=True)
        y, aux = moe(x, return_aux_loss=True)
        (y.pow(2).mean() + 0.01 * aux).backward()

    t_ref = _median_ms(run_ref)
    t_opt = _median_ms(run_opt)
    assert t_opt < t_ref
