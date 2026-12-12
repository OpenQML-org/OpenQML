"""Performance, numerical parity, and zero-sync verification tests for hybrid AI kernels."""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from openqml.qml.ecosystem import (  # noqa: E402
    MPOLinear,
    _apply_butterfly_orthogonal,
    _contract_mpo_forward,
    _contract_mpo_forward_factorized,
    _contract_mpo_forward_materialize,
    _materialize_mpo_weight,
    _mpo_bond_schedule,
    _should_materialize_mpo,
    factorize_dimension,
)
from openqml.qml.ecosystem_advanced import (  # noqa: E402
    _INT4_BYTE_LUT_CACHE,
    _NF4_BYTE_LUT_CACHE,
    _NF4_CODEBOOK,
    MPOQuantizedLoRALinear,
    QuantumButterflyMoE,
    _dequantize_int4_blockwise,
    _quantize_int4_blockwise,
    _unpack_nibbles,
    dequantize_nf4_blockwise,
    quantize_nf4_blockwise,
)


def _reference_moe_forward(moe: QuantumButterflyMoE, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference per-expert loop implementation for numerical and gradient parity checks."""
    bsz, seq_len, _ = x.shape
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
    h_base = moe.w_down(moe.dropout(hidden))
    h_flat = h_base.reshape(n_tokens, moe.d_model)

    out_flat = torch.zeros_like(h_flat)
    for expert_id in range(moe.num_experts):
        match = idx_flat == expert_id
        token_mask = match.any(dim=-1)
        if not bool(token_mask.any().item()):
            continue
        token_indices = torch.nonzero(token_mask, as_tuple=False).squeeze(-1)
        selected_h = h_flat.index_select(0, token_indices)
        rotated = _apply_butterfly_orthogonal(
            selected_h,
            moe.expert_angles[expert_id],
            moe.block_size,
            inverse=False,
        )
        expert_w = (weights_flat[token_indices] * match[token_indices].float()).sum(
            dim=-1, keepdim=True
        )
        out_flat = out_flat.index_add(0, token_indices, rotated * expert_w)
    return out_flat.reshape(bsz, seq_len, moe.d_model), aux_loss


def _reference_dequantize_nf4(
    packed_uint8: torch.Tensor,
    absmax: torch.Tensor,
    orig_shape: tuple[int, ...],
    block_size: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    numel = 1
    for s in orig_shape:
        numel *= s
    n_blocks = (numel + block_size - 1) // block_size
    codes = _unpack_nibbles(packed_uint8, numel).long()
    codebook = torch.tensor(_NF4_CODEBOOK, device=packed_uint8.device, dtype=torch.float32)
    vals = codebook[codes]
    padded_numel = n_blocks * block_size
    if padded_numel > numel:
        vals = F.pad(vals, (0, padded_numel - numel))
    scales = absmax.to(device=packed_uint8.device, dtype=torch.float32).reshape(n_blocks, 1)
    return (vals.reshape(n_blocks, block_size) * scales).reshape(-1)[:numel].reshape(orig_shape).to(dtype)


def _reference_dequantize_int4(
    packed_uint8: torch.Tensor,
    absmax: torch.Tensor,
    orig_shape: tuple[int, ...],
    block_size: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    numel = 1
    for s in orig_shape:
        numel *= s
    n_blocks = (numel + block_size - 1) // block_size
    codes = _unpack_nibbles(packed_uint8, numel).to(dtype=torch.float32)
    vals = (codes - 7.0) / 7.0
    padded_numel = n_blocks * block_size
    if padded_numel > numel:
        vals = F.pad(vals, (0, padded_numel - numel))
    scales = absmax.to(device=packed_uint8.device, dtype=torch.float32).reshape(n_blocks, 1)
    return (vals.reshape(n_blocks, block_size) * scales).reshape(-1)[:numel].reshape(orig_shape).to(dtype)


def test_lazy_imports_no_torch_or_triton() -> None:
    code = (
        "import sys; "
        "import openqml.qml.ecosystem; "
        "import openqml.qml.ecosystem_advanced; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'triton' not in sys.modules, 'triton eagerly imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("in_features", "out_features", "bond_dim"),
    [(64, 64, 6), (77, 53, 5), (256, 128, 8)],
)
def test_mpo_contraction_path_a_vs_path_b_forward_and_grad_parity(
    in_features: int, out_features: int, bond_dim: int
) -> None:
    torch.manual_seed(42)
    layer = MPOLinear(in_features, out_features, bond_dim=bond_dim, bias=False)

    x_a = torch.randn(4, 16, in_features, requires_grad=True)
    x_b = x_a.detach().clone().requires_grad_(True)
    cores_a = [c.detach().clone().requires_grad_(True) for c in layer.cores]
    cores_b = [c.detach().clone().requires_grad_(True) for c in layer.cores]

    y_a = _contract_mpo_forward_materialize(
        x_a, cores_a, layer.in_dims, layer.out_dims, in_features, out_features
    )
    y_b = _contract_mpo_forward_factorized(
        x_b, cores_b, layer.in_dims, layer.out_dims, in_features, out_features
    )
    y_auto = _contract_mpo_forward(
        x_a.detach(), layer.cores, layer.in_dims, layer.out_dims, in_features, out_features
    )

    assert (y_a - y_b).abs().max().item() < 1e-5
    assert (y_auto - y_b).abs().max().item() < 1e-5

    grad_out = torch.randn_like(y_a)
    (y_a * grad_out).mean().backward()
    (y_b * grad_out).mean().backward()

    assert x_a.grad is not None and x_b.grad is not None
    assert (x_a.grad - x_b.grad).abs().max().item() < 1e-5
    for ca, cb in zip(cores_a, cores_b, strict=True):
        assert ca.grad is not None and cb.grad is not None
        assert (ca.grad - cb.grad).abs().max().item() < 1e-5


def test_mpo_adaptive_planner_selector_and_meta_amp() -> None:
    # Compact 512x512 chi=8: large batch selects Path A, single-token selects Path B
    mpo_512 = MPOLinear(512, 512, bond_dim=8)
    assert _should_materialize_mpo(
        1024, mpo_512.cores, mpo_512.in_dims, mpo_512.out_dims, 512, 512
    )
    assert not _should_materialize_mpo(
        1, mpo_512.cores, mpo_512.in_dims, mpo_512.out_dims, 512, 512
    )

    # Huge LLM layer (8192 x 4096 = 33.5M > 16.77M): always selects Path B (no dense alloc)
    in_dims_huge = factorize_dimension(4096, 4)
    out_dims_huge = factorize_dimension(8192, 4)
    bonds_huge = _mpo_bond_schedule(out_dims_huge, in_dims_huge, 8)
    meta_cores_huge = [
        torch.empty((bonds_huge[k], out_dims_huge[k], in_dims_huge[k], bonds_huge[k + 1]), device="meta")
        for k in range(4)
    ]
    assert not _should_materialize_mpo(
        1024, meta_cores_huge, in_dims_huge, out_dims_huge, 4096, 8192
    )

    # Meta device support for both paths
    x_meta_huge = torch.empty((2, 4, 4096), device="meta")
    y_meta_huge = _contract_mpo_forward(
        x_meta_huge, meta_cores_huge, in_dims_huge, out_dims_huge, 4096, 8192
    )
    assert y_meta_huge.is_meta and y_meta_huge.shape == (2, 4, 8192)

    mpo_meta = MPOLinear(64, 64, bond_dim=4, device="meta")
    x_meta = torch.empty((8, 16, 64), device="meta")
    y_meta = mpo_meta(x_meta)
    assert y_meta.is_meta and y_meta.shape == (8, 16, 64)

    # bfloat16 AMP support on both Path A and Path B
    mpo_amp = MPOLinear(128, 128, bond_dim=6)
    x_large = torch.randn(4, 32, 128)
    x_small = torch.randn(1, 1, 128)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_large = mpo_amp(x_large)
        y_small = mpo_amp(x_small)
    assert torch.isfinite(y_large).all() and y_large.shape == (4, 32, 128)
    assert torch.isfinite(y_small).all() and y_small.shape == (1, 1, 128)


@pytest.mark.parametrize(("d_model", "block_size"), [(64, 16), (50, 16)])
def test_vectorized_quantum_butterfly_moe_parity_gradients_and_zero_sync(
    monkeypatch: pytest.MonkeyPatch, d_model: int, block_size: int
) -> None:
    torch.manual_seed(7)
    moe = QuantumButterflyMoE(d_model, num_experts=6, top_k=2, ffn_mult=2, block_size=block_size)
    moe_ref = QuantumButterflyMoE(d_model, num_experts=6, top_k=2, ffn_mult=2, block_size=block_size)
    moe_ref.load_state_dict(moe.state_dict())

    x = torch.randn(3, 11, d_model, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    y_ref, aux_ref = _reference_moe_forward(moe_ref, x_ref)

    # Enforce zero .item() GPU-CPU syncs and zero torch.nonzero syncs during vectorized forward
    def _forbid_item(self: torch.Tensor) -> None:
        raise AssertionError("Unexpected Tensor.item() synchronization during MoE forward.")

    def _forbid_nonzero(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected torch.nonzero() synchronization during MoE forward.")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_item)
        mp.setattr(torch, "nonzero", _forbid_nonzero)
        y_vec, aux_vec = moe(x, return_aux_loss=True)

    assert (y_vec - y_ref).abs().max().item() < 1e-5
    assert (aux_vec - aux_ref).abs().item() < 1e-6

    grad_out = torch.randn_like(y_vec)
    ((y_vec * grad_out).sum() + 0.05 * aux_vec).backward()
    ((y_ref * grad_out).sum() + 0.05 * aux_ref).backward()

    assert x.grad is not None and x_ref.grad is not None
    assert (x.grad - x_ref.grad).abs().max().item() < 1e-5

    for (name, p), (_, p_ref) in zip(
        moe.named_parameters(), moe_ref.named_parameters(), strict=True
    ):
        assert p.grad is not None and p_ref.grad is not None, f"Missing grad for {name}"
        assert (p.grad - p_ref.grad).abs().max().item() < 1e-5, f"Grad mismatch for {name}"


def test_quantum_butterfly_moe_edge_cases_and_torch_compile() -> None:
    torch.manual_seed(13)
    moe = QuantumButterflyMoE(64, num_experts=4, top_k=2, ffn_mult=2, block_size=16)

    # Empty batch and empty sequence
    y0, aux0 = moe(torch.empty(0, 5, 64), return_aux_loss=True)
    assert y0.shape == (0, 5, 64) and torch.isfinite(aux0)
    y1, aux1 = moe(torch.empty(3, 0, 64), return_aux_loss=True)
    assert y1.shape == (3, 0, 64) and torch.isfinite(aux1)

    # Meta device
    moe_meta = QuantumButterflyMoE(64, num_experts=4, top_k=2, ffn_mult=2, block_size=16).to("meta")
    y_meta, aux_meta = moe_meta(torch.empty(2, 4, 64, device="meta"), return_aux_loss=True)
    assert y_meta.is_meta and y_meta.shape == (2, 4, 64)
    assert aux_meta.is_meta and aux_meta.shape == ()

    # bfloat16 AMP
    x = torch.randn(2, 8, 64)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_amp, aux_amp = moe(x, return_aux_loss=True)
    assert y_amp.dtype == torch.bfloat16 and torch.isfinite(y_amp).all()
    assert torch.isfinite(aux_amp)

    # torch.compile(backend="aot_eager")
    compiled = torch.compile(moe, backend="aot_eager")
    y_eager = moe(x)
    y_comp = compiled(x)
    assert (y_comp - y_eager).abs().max().item() < 1e-5


@pytest.mark.parametrize(
    ("shape", "block_size"),
    [
        ((64, 64), 64),
        ((17, 13), 64),
        ((1,), 16),
        ((31, 33), 32),
        ((7, 11), 8),
    ],
)
def test_lut_nf4_and_int4_dequantization_exact_parity_and_meta(
    shape: tuple[int, ...], block_size: int
) -> None:
    torch.manual_seed(21)
    w = torch.randn(shape, dtype=torch.float32)

    packed_nf4, absmax_nf4, orig_nf4 = quantize_nf4_blockwise(w, block_size=block_size)
    deq_nf4 = dequantize_nf4_blockwise(packed_nf4, absmax_nf4, orig_nf4, block_size=block_size)
    ref_nf4 = _reference_dequantize_nf4(packed_nf4, absmax_nf4, orig_nf4, block_size=block_size)
    assert (deq_nf4 - ref_nf4).abs().max().item() < 1e-6

    deq_nf4_bf16 = dequantize_nf4_blockwise(
        packed_nf4, absmax_nf4, orig_nf4, block_size=block_size, dtype=torch.bfloat16
    )
    assert deq_nf4_bf16.dtype == torch.bfloat16

    packed_i4, absmax_i4, orig_i4 = _quantize_int4_blockwise(w, block_size=block_size)
    deq_i4 = _dequantize_int4_blockwise(packed_i4, absmax_i4, orig_i4, block_size=block_size)
    ref_i4 = _reference_dequantize_int4(packed_i4, absmax_i4, orig_i4, block_size=block_size)
    assert (deq_i4 - ref_i4).abs().max().item() < 1e-6

    # Meta device must not pollute LUT caches and must return meta tensor of right shape/dtype
    meta_packed = torch.empty_like(packed_nf4, device="meta")
    meta_absmax = torch.empty_like(absmax_nf4, device="meta")
    out_meta_nf4 = dequantize_nf4_blockwise(
        meta_packed, meta_absmax, orig_nf4, block_size=block_size, dtype=torch.bfloat16
    )
    out_meta_i4 = _dequantize_int4_blockwise(
        meta_packed, meta_absmax, orig_i4, block_size=block_size, dtype=torch.float16
    )
    assert out_meta_nf4.is_meta and out_meta_nf4.shape == shape and out_meta_nf4.dtype == torch.bfloat16
    assert out_meta_i4.is_meta and out_meta_i4.shape == shape and out_meta_i4.dtype == torch.float16
    assert "meta" not in _NF4_BYTE_LUT_CACHE
    assert "meta" not in _INT4_BYTE_LUT_CACHE


def test_real_timing_smoke_mpo_qlora_and_moe() -> None:
    """Measure real execution latency for MPOLinear, MPOQuantizedLoRALinear, and QuantumButterflyMoE."""
    torch.manual_seed(0)
    b, t, d = 8, 128, 512
    x = torch.randn(b, t, d)

    lin = nn.Linear(d, d)
    mpo = MPOLinear(d, d, bond_dim=8)
    qlora = MPOQuantizedLoRALinear.from_linear(lin, bond_dim=4, quant_type="nf4")
    moe = QuantumButterflyMoE(d, num_experts=8, top_k=2, block_size=16)

    def _time_ms(fn: object, warmup: int = 2, iters: int = 5) -> float:
        with torch.no_grad():
            for _ in range(warmup):
                fn()  # type: ignore[operator]
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()  # type: ignore[operator]
            t1 = time.perf_counter()
        return (t1 - t0) * 1000.0 / iters

    mpo_ms = _time_ms(lambda: mpo(x))
    qlora_ms = _time_ms(lambda: qlora(x))
    moe_ms = _time_ms(lambda: moe(x))

    assert mpo_ms > 0.0 and qlora_ms > 0.0 and moe_ms > 0.0
