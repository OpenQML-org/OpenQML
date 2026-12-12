"""Tests for openqml.qml.ecosystem_advanced."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from openqml.qml.ecosystem import _apply_butterfly_orthogonal  # noqa: E402
from openqml.qml.ecosystem_advanced import (  # noqa: E402
    MPOQuantizedLoRALinear,
    QuantumButterflyMoE,
    QuantumSpectralReport,
    _dequantize_int4_blockwise,
    _quantize_int4_blockwise,
    analyze_hybrid_model,
    dequantize_nf4_blockwise,
    quantize_nf4_blockwise,
)
from openqml.qml.ecosystem_sequence import TorchUnitarySpectralSSM  # noqa: E402


def test_lazy_import_does_not_load_torch() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    src_path = str(repo_root / "src")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    )
    code = (
        "import sys; "
        "import openqml.qml.ecosystem_advanced as adv; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported'; "
        "assert 'QuantumSpectralReport' in adv.__all__; "
        "assert 'MPOQuantizedLoRALinear' in adv.__all__; "
        "assert 'QuantumButterflyMoE' in adv.__all__"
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


def test_nf4_blockwise_accuracy_and_nibble_packing() -> None:
    torch.manual_seed(0)
    w = torch.randn(128, 128, dtype=torch.float32)
    packed, absmax, shape = quantize_nf4_blockwise(w, block_size=64)

    assert packed.dtype == torch.uint8
    assert packed.numel() == (w.numel() + 1) // 2
    assert absmax.numel() == math.ceil(w.numel() / 64)
    assert shape == (128, 128)

    recon = dequantize_nf4_blockwise(packed, absmax, shape, block_size=64, dtype=torch.float32)
    assert recon.shape == w.shape
    rel_err = float(torch.linalg.norm(w - recon) / torch.linalg.norm(w))
    # Blockwise NF4 beats the global 4-bit Gaussian Lloyd-Max bound (~0.0975)
    assert rel_err < 0.0975

    # NF4 achieves strictly lower Gaussian quantization error than uniform symmetric INT4
    p_int4, am_int4, s_int4 = _quantize_int4_blockwise(w, block_size=64)
    recon_int4 = _dequantize_int4_blockwise(p_int4, am_int4, s_int4, block_size=64)
    rel_err_int4 = float(torch.linalg.norm(w - recon_int4) / torch.linalg.norm(w))
    assert rel_err < rel_err_int4


@pytest.mark.parametrize("shape", [(17, 19), (13,), (7, 5, 3), (1, 1)])
def test_nf4_odd_and_non_multiple_block_shapes(shape: tuple[int, ...]) -> None:
    torch.manual_seed(7)
    w = torch.randn(shape, dtype=torch.float32)
    packed, absmax, orig_shape = quantize_nf4_blockwise(w, block_size=64)

    assert packed.dtype == torch.uint8
    assert packed.numel() == (w.numel() + 1) // 2
    assert orig_shape == shape

    recon = dequantize_nf4_blockwise(packed, absmax, orig_shape, block_size=64)
    assert recon.shape == shape
    assert torch.isfinite(recon).all()
    if w.numel() > 1:
        rel_err = float(torch.linalg.norm(w - recon) / torch.linalg.norm(w))
        assert rel_err < 0.12


def test_nf4_all_zero_tensor_edge_case() -> None:
    w = torch.zeros((19, 23), dtype=torch.float32)
    packed, absmax, orig_shape = quantize_nf4_blockwise(w, block_size=16)

    assert packed.dtype == torch.uint8
    assert packed.numel() == (w.numel() + 1) // 2
    assert torch.all(absmax == 0.0)

    recon = dequantize_nf4_blockwise(packed, absmax, orig_shape, block_size=16)
    assert recon.shape == w.shape
    assert torch.isfinite(recon).all()
    assert torch.equal(recon, w)


@pytest.mark.parametrize("quant_type", ["nf4", "int4"])
def test_mpo_qlora_memory_and_zero_init_parity(quant_type: str) -> None:
    torch.manual_seed(42)
    linear = nn.Linear(256, 256, bias=True)
    qlora = MPOQuantizedLoRALinear.from_linear(
        linear,
        bond_dim=4,
        alpha=8.0,
        block_size=64,
        quant_type=quant_type,
    )

    mem = qlora.memory_footprint_bytes()
    assert mem["compression_ratio"] > 4.5
    assert mem["total_bytes"] == mem["quantized_base_bytes"] + mem["adapter_bytes"]
    assert qlora.qweight.dtype == torch.uint8
    assert not qlora.qweight.requires_grad
    assert not qlora.absmax.requires_grad

    x = torch.randn(4, 10, 256)
    y_qlora = qlora(x)
    w_deq = qlora.dequantize_base_weight()
    y_base = nn.functional.linear(x, w_deq, qlora.base_bias)
    assert torch.allclose(y_qlora, y_base, atol=1e-6, rtol=1e-5)


def test_mpo_qlora_training_gradients_and_merge_parity() -> None:
    torch.manual_seed(11)
    base = nn.Linear(64, 64, bias=True)
    qlora = MPOQuantizedLoRALinear.from_linear(base, bond_dim=4, alpha=8.0, block_size=32)

    trainable_names = [name for name, p in qlora.named_parameters() if p.requires_grad]
    assert len(trainable_names) == len(qlora.mpo_cores)
    assert all(name.startswith("mpo_cores.") for name in trainable_names)

    x = torch.randn(32, 64)
    target = torch.randn(32, 64)
    opt = torch.optim.Adam(qlora.parameters(), lr=2e-2)

    losses = []
    for _ in range(30):
        opt.zero_grad()
        pred = qlora(x)
        loss = nn.functional.mse_loss(pred, target)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.7
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in qlora.mpo_cores)

    merged = qlora.dequantize_merge()
    assert isinstance(merged, nn.Linear)
    x_eval = torch.randn(3, 5, 64)
    assert torch.allclose(qlora(x_eval), merged(x_eval), atol=1e-5, rtol=1e-5)


def test_mpo_qlora_prime_dims_and_bfloat16_amp() -> None:
    torch.manual_seed(3)
    base = nn.Linear(37, 53, bias=True)
    qlora = MPOQuantizedLoRALinear.from_linear(base, bond_dim=4, alpha=8.0, block_size=32)

    x = torch.randn(2, 7, 37)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = qlora(x)
        loss = y.pow(2).mean()
    loss.backward()

    assert y.shape == (2, 7, 53)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in qlora.mpo_cores)


def test_quantum_butterfly_moe_forward_gradients_and_param_savings() -> None:
    torch.manual_seed(19)
    moe = QuantumButterflyMoE(
        64,
        num_experts=4,
        top_k=2,
        ffn_mult=4,
        block_size=16,
        dropout=0.0,
        router_jitter=0.01,
    )

    comp = moe.parameter_comparison()
    assert comp["actual_parameters"] < comp["dense_moe_parameters"]
    assert comp["parameter_reduction_ratio"] > 3.0

    # Verify each expert butterfly operator strictly preserves Euclidean norms
    probe = torch.randn(8, 64)
    for exp_angles in moe.expert_angles:
        rot = _apply_butterfly_orthogonal(probe, exp_angles, moe.block_size)
        assert torch.allclose(rot.norm(dim=-1), probe.norm(dim=-1), atol=1e-5, rtol=1e-5)

    x = torch.randn(4, 12, 64, requires_grad=True)
    y, aux_loss = moe(x, return_aux_loss=True)
    assert y.shape == (4, 12, 64)
    assert torch.isfinite(y).all()
    assert torch.isfinite(aux_loss)
    assert float(aux_loss.item()) >= 1.0 - 1e-5

    total_loss = y.pow(2).mean() + 0.01 * aux_loss
    total_loss.backward()

    assert moe.router.weight.grad is not None and torch.isfinite(moe.router.weight.grad).all()
    assert moe.w_gate.weight.grad is not None and torch.isfinite(moe.w_gate.weight.grad).all()
    assert moe.w_up.weight.grad is not None and torch.isfinite(moe.w_up.weight.grad).all()
    assert moe.w_down.weight.grad is not None and torch.isfinite(moe.w_down.weight.grad).all()
    expert_grads_seen = sum(
        1
        for exp in moe.expert_angles
        if any(p.grad is not None and torch.isfinite(p.grad).all() for p in exp)
    )
    assert expert_grads_seen >= 2


def test_quantum_butterfly_moe_training_and_bfloat16_amp() -> None:
    torch.manual_seed(29)
    moe = QuantumButterflyMoE(32, num_experts=4, top_k=2, ffn_mult=2, block_size=8)
    x = torch.randn(4, 8, 32)
    target = torch.randn(4, 8, 32)
    opt = torch.optim.Adam(moe.parameters(), lr=1e-2)

    losses = []
    for _ in range(25):
        opt.zero_grad()
        out, aux = moe(x, return_aux_loss=True)
        loss = nn.functional.mse_loss(out, target) + 0.01 * aux
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.5

    moe.zero_grad()
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf16, aux_bf16 = moe(x, return_aux_loss=True)
        loss_bf16 = out_bf16.pow(2).mean() + 0.01 * aux_bf16
    loss_bf16.backward()

    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()
    assert torch.isfinite(aux_bf16)


def test_analyze_hybrid_model_composite_report() -> None:
    torch.manual_seed(101)

    class CompositeHybridModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ssm = TorchUnitarySpectralSSM(d_model=64, d_state=32)
            self.moe = QuantumButterflyMoE(64, num_experts=4, top_k=2, ffn_mult=2, block_size=16)
            self.head = MPOQuantizedLoRALinear.from_linear(
                nn.Linear(64, 64, bias=True),
                bond_dim=4,
                alpha=8.0,
                block_size=32,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ssm(x)
            h = self.moe(h)
            return self.head(h)

    model = CompositeHybridModel()
    # Perturb last MPO core so entanglement entropy is strictly positive
    with torch.no_grad():
        model.head.mpo_cores[-1].normal_(mean=0.0, std=0.1)

    report = analyze_hybrid_model(model)
    assert isinstance(report, QuantumSpectralReport)

    expected_total_params = sum(p.numel() for p in model.parameters())
    expected_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert report.total_parameters == expected_total_params
    assert report.trainable_parameters == expected_trainable_params
    assert report.quantized_weight_elements == 64 * 64
    assert report.quantized_buffer_bytes == (
        model.head.qweight.numel() * model.head.qweight.element_size()
        + model.head.absmax.numel() * model.head.absmax.element_size()
    )
    assert report.total_memory_bytes > report.trainable_memory_bytes
    assert report.mpo_module_count == 1
    assert report.moe_module_count == 1
    assert report.butterfly_module_count == 1
    assert report.ssm_module_count == 1
    assert math.isfinite(report.mean_mpo_entanglement_entropy)
    assert report.mean_mpo_entanglement_entropy > 0.0
    assert report.max_mpo_entanglement_entropy >= report.mean_mpo_entanglement_entropy
    assert report.butterfly_rms_angle > 0.0
    assert report.ssm_max_spectral_radius is not None
    assert 0.0 < report.ssm_max_spectral_radius < 1.0


# ---------------------------------------------------------------------------
# Edge-case, meta-device, and dtype-mutation regression tests
# ---------------------------------------------------------------------------


def test_quantum_butterfly_moe_zero_batch_returns_finite_aux_loss() -> None:
    torch = pytest.importorskip("torch")
    from openqml.qml.ecosystem_advanced import QuantumButterflyMoE

    moe = QuantumButterflyMoE(d_model=16, num_experts=4, top_k=2, block_size=8)
    x = torch.empty(0, 5, 16)
    out, aux = moe(x, return_aux_loss=True)
    assert out.shape == (0, 5, 16)
    assert torch.isfinite(aux)
    assert float(aux.item()) == 0.0


def test_meta_device_forward_and_analyze_hybrid_model() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from openqml.qml.ecosystem_advanced import (
        MPOQuantizedLoRALinear,
        QuantumButterflyMoE,
        analyze_hybrid_model,
    )
    from openqml.qml.ecosystem_sequence import TorchUnitarySpectralSSM

    with torch.device("meta"):
        qlora = MPOQuantizedLoRALinear(64, 64, bond_dim=4, block_size=32)
        moe = QuantumButterflyMoE(d_model=64, num_experts=4, top_k=2, block_size=16)
        ssm = TorchUnitarySpectralSSM(d_model=64, d_state=16)
        model = nn.Sequential(qlora, moe, ssm)

        x = torch.empty(2, 4, 64, device="meta")
        y_q = qlora(x)
        assert y_q.shape == (2, 4, 64)
        assert y_q.is_meta

        meta_dup = nn.Sequential(
            nn.Linear(16, 16, bias=False),
            nn.Linear(16, 16, bias=False),
            nn.Linear(16, 16, bias=False),
        )

    rep_dup = analyze_hybrid_model(meta_dup)
    assert rep_dup.total_parameters == 3 * 256

    rep = analyze_hybrid_model(model)
    assert rep.mpo_module_count == 1
    assert rep.moe_module_count == 1
    assert rep.ssm_module_count == 1
    assert rep.total_parameters > 0
    assert rep.ssm_max_spectral_radius is None


def test_quantize_rejects_nan_inf_and_complex() -> None:
    torch = pytest.importorskip("torch")
    from openqml.errors import ValidationError
    from openqml.qml.ecosystem_advanced import (
        _quantize_int4_blockwise,
        dequantize_nf4_blockwise,
        quantize_nf4_blockwise,
    )

    with pytest.raises(ValidationError, match="NaN or Inf"):
        quantize_nf4_blockwise(torch.tensor([1.0, float("nan"), 0.5]))
    with pytest.raises(ValidationError, match="NaN or Inf"):
        quantize_nf4_blockwise(torch.tensor([1.0, float("inf"), 0.5]))
    with pytest.raises(ValidationError, match="complex"):
        quantize_nf4_blockwise(torch.complex(torch.ones(4), torch.ones(4)))

    with pytest.raises(ValidationError, match="NaN or Inf"):
        _quantize_int4_blockwise(torch.tensor([1.0, float("inf"), 0.5]))
    with pytest.raises(ValidationError, match="complex"):
        _quantize_int4_blockwise(torch.complex(torch.ones(4), torch.ones(4)))

    with pytest.raises(ValidationError):
        dequantize_nf4_blockwise(
            torch.zeros(2, dtype=torch.uint8),
            torch.ones(1, dtype=torch.float32),
            (0, 4),
        )
    with pytest.raises(ValidationError):
        dequantize_nf4_blockwise(
            torch.zeros(2, dtype=torch.uint8),
            torch.ones(1, dtype=torch.float32),
            (2.5, 2),  # type: ignore[arg-type]
        )


def test_mpo_quantized_lora_tracks_dynamic_dtype_mutation() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from openqml.qml.ecosystem_advanced import MPOQuantizedLoRALinear

    base = nn.Linear(32, 32, bias=True)
    qlora = MPOQuantizedLoRALinear.from_linear(base, bond_dim=4, block_size=16)
    qlora = qlora.to(dtype=torch.float64)
    w_deq = qlora.dequantize_base_weight()
    assert w_deq.dtype == torch.float64
    merged = qlora.dequantize_merge()
    assert merged.weight.dtype == torch.float64
    assert merged.bias is not None and merged.bias.dtype == torch.float64
