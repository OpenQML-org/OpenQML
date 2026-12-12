"""Tests for OpenQML modern AI ecosystem adapters (MPO-LoRA, Butterfly-OFT, TT-SVD MPOLinear)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

from openqml.errors import ValidationError
from openqml.qml.ecosystem import (
    ButterflyOFTLinear,
    MPOLinear,
    MPOLoRALinear,
    QuantumAdapterConfig,
    adapter_summary,
    compress_linear_layers,
    extract_adapter_state_dict,
    factorize_dimension,
    inject_quantum_adapters,
    load_adapter_state_dict,
    load_quantum_adapter,
    merge_quantum_adapters,
    save_quantum_adapter,
    unmerge_quantum_adapters,
)

torch = pytest.importorskip("torch")
import torch.nn as nn


class _MiniTransformerBlock(nn.Module):
    """Minimal GPT/LLaMA-style attention + MLP block with standard projection names."""

    def __init__(self, d_model: int = 64, d_ff: int = 128) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=True)
        self.up_proj = nn.Linear(d_model, d_ff, bias=True)
        self.down_proj = nn.Linear(d_ff, d_model, bias=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        attn = torch.matmul(torch.softmax(scores, dim=-1), v)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        return x + self.down_proj(torch.nn.functional.gelu(self.up_proj(h2)))


def test_ecosystem_imports_are_strictly_lazy() -> None:
    code = (
        "import sys, openqml; "
        "from openqml.qml import ecosystem; "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_factorize_dimension_standard_and_prime_sizes() -> None:
    for dim in (64, 128, 256, 512, 768, 1024, 3072, 4096):
        dims = factorize_dimension(dim)
        assert math.prod(dims) == dim, f"Expected exact factorization for {dim}, got {dims}"
    for prime in (53, 77, 1009):
        dims = factorize_dimension(prime)
        assert math.prod(dims) >= prime
        assert all(d >= 2 for d in dims)


def test_mpo_linear_tt_svd_compression_and_forward_parity() -> None:
    torch.manual_seed(0)
    lin = nn.Linear(64, 64, bias=True, dtype=torch.float64)
    x = torch.randn(2, 5, 64, dtype=torch.float64)

    # Full-rank bond_dim=64 gives exact reconstruction
    mpo_exact = MPOLinear.from_linear(lin, bond_dim=64, n_modes=2)
    assert mpo_exact.relative_frobenius_error is not None
    assert mpo_exact.relative_frobenius_error < 1e-12
    assert torch.allclose(mpo_exact(x), lin(x), atol=1e-11)

    # Compressed bond_dim=4 on 256x256 yields strong compression ratio and exact to_linear parity
    lin_big = nn.Linear(256, 256, bias=True)
    mpo_comp = MPOLinear.from_linear(lin_big, bond_dim=4, n_modes=4)
    assert mpo_comp.compression_ratio > 10.0
    x_big = torch.randn(3, 4, 256)
    rebuilt = mpo_comp.to_linear()
    assert isinstance(rebuilt, nn.Linear)
    assert torch.allclose(mpo_comp(x_big), rebuilt(x_big), atol=1e-5)

    # End-to-end autograd backward pass
    mpo_comp.zero_grad()
    mpo_comp(x_big).pow(2).mean().backward()
    assert all(c.grad is not None and torch.isfinite(c.grad).all() for c in mpo_comp.cores)


@pytest.mark.parametrize(("in_f", "out_f"), [(64, 64), (77, 53)])
def test_mpo_lora_zero_init_grad_flow_and_merge_unmerge(in_f: int, out_f: int) -> None:
    torch.manual_seed(42)
    base = nn.Linear(in_f, out_f, bias=True, dtype=torch.float64)
    x = torch.randn(2, 4, in_f, dtype=torch.float64)
    ref_y = base(x).detach().clone()

    adapter = MPOLoRALinear(base, bond_dim=4, alpha=2.0, dropout=0.0)
    assert not base.weight.requires_grad
    assert torch.allclose(adapter.delta_weight(), torch.zeros(out_f, in_f, dtype=torch.float64))
    assert torch.allclose(adapter(x), ref_y, atol=1e-12)

    # Step 1 produces non-zero gradient on the zero-initialized final core
    loss = (adapter(x) - 1.0).pow(2).mean()
    loss.backward()
    assert adapter.mpo_cores[-1].grad is not None
    assert float(adapter.mpo_cores[-1].grad.abs().max()) > 0.0

    # After mutating adapter weights, merge() and unmerge() must be exact
    with torch.no_grad():
        for c in adapter.mpo_cores:
            c.add_(0.05 * torch.randn_like(c))
    y_unmerged = adapter(x).detach()
    adapter.merge()
    assert adapter.merged
    y_merged = adapter(x).detach()
    assert torch.allclose(y_unmerged, y_merged, atol=1e-11)

    adapter.unmerge()
    assert not adapter.merged
    assert torch.allclose(adapter(x).detach(), y_unmerged, atol=1e-11)


@pytest.mark.parametrize("out_f", [64, 50])
def test_butterfly_oft_exact_orthogonality_spectral_preservation_and_merge(out_f: int) -> None:
    torch.manual_seed(7)
    base = nn.Linear(48, out_f, bias=True, dtype=torch.float64)
    x = torch.randn(3, 5, 48, dtype=torch.float64)
    ref_y = base(x).detach().clone()
    orig_sv = torch.linalg.svdvals(base.weight.detach())

    adapter = ButterflyOFTLinear(base, block_size=16)
    assert not base.weight.requires_grad
    # Zero-init -> exact identity
    assert torch.allclose(adapter(x), ref_y, atol=1e-12)

    # Set non-zero Givens rotation angles
    with torch.no_grad():
        for ang in adapter.stage_angles:
            ang.copy_(0.35 * torch.randn_like(ang))

    # Verify R^T R = I and det(R) = +1
    R = adapter.orthogonal_matrix()
    eye = torch.eye(out_f, dtype=torch.float64)
    assert torch.allclose(R.T @ R, eye, atol=1e-12)
    assert float(torch.linalg.det(R).detach()) == pytest.approx(1.0, abs=1e-11)

    # Verify exact singular value preservation of R @ W_0
    y_unmerged = adapter(x).detach()
    adapter.merge()
    merged_sv = torch.linalg.svdvals(base.weight.detach())
    assert torch.allclose(merged_sv, orig_sv, atol=1e-11)
    assert torch.allclose(adapter(x).detach(), y_unmerged, atol=1e-11)

    # Verify exact hyperspherical energy preservation (bias=0 check)
    base_nobias = nn.Linear(48, out_f, bias=False, dtype=torch.float64)
    oft_nb = ButterflyOFTLinear(base_nobias, block_size=16)
    with torch.no_grad():
        for ang in oft_nb.stage_angles:
            ang.copy_(0.4 * torch.randn_like(ang))
    e_before = torch.linalg.norm(base_nobias(x), dim=-1)
    e_after = torch.linalg.norm(oft_nb(x), dim=-1)
    assert torch.allclose(e_before, e_after, atol=1e-11)

    # Unmerge restores exact original weight
    adapter.unmerge()
    assert torch.allclose(adapter(x).detach(), y_unmerged, atol=1e-11)


@pytest.mark.parametrize("method", ["mpo_lora", "butterfly_oft"])
def test_transformer_peft_surgery_training_checkpoint_and_unwrap(
    method: str, tmp_path: Path
) -> None:
    torch.manual_seed(123)
    model = _MiniTransformerBlock(d_model=64, d_ff=128)
    x = torch.randn(4, 6, 64)
    target = torch.randn(4, 6, 64)

    cfg = QuantumAdapterConfig(
        method=method,  # type: ignore[arg-type]
        target_modules=("q_proj", "v_proj", "o_proj"),
        bond_dim=4,
        alpha=2.0,
        butterfly_block_size=16,
    )
    rep = inject_quantum_adapters(model, cfg)
    assert rep.replaced_modules == ("q_proj", "v_proj", "o_proj")
    assert 0.0 < rep.trainable_ratio < 0.25

    summary = adapter_summary(model)
    assert summary.adapter_modules == ("q_proj", "v_proj", "o_proj")
    assert summary.merged_modules == ()

    # Fine-tune only quantum adapter parameters
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-2
    )
    init_loss = float((model(x) - target).pow(2).mean().item())
    for _ in range(12):
        opt.zero_grad()
        loss = (model(x) - target).pow(2).mean()
        loss.backward()
        opt.step()
    final_loss = float((model(x) - target).pow(2).mean().item())
    assert final_loss < init_loss

    # Save & auto-inject load into a fresh copy of the base model
    ckpt_dir = tmp_path / f"adapter_{method}"
    save_quantum_adapter(model, ckpt_dir, config=cfg)
    assert (ckpt_dir / "adapter_config.json").is_file()

    y_trained = model(x).detach()

    # Adapter-only state_dict round-trip
    sd = extract_adapter_state_dict(model)
    assert len(sd) > 0
    assert all("base_layer" not in k for k in sd)
    missing, unexpected = load_adapter_state_dict(model, sd, strict=True)
    assert missing == [] and unexpected == []

    # Merge + unwrap yields 100% vanilla nn.Linear layers with identical output
    n_merged = merge_quantum_adapters(model, unwrap=True)
    assert n_merged == 3
    assert isinstance(model.q_proj, nn.Linear)
    assert isinstance(model.v_proj, nn.Linear)
    assert isinstance(model.o_proj, nn.Linear)
    assert torch.allclose(model(x).detach(), y_trained, atol=1e-5)

    # Fresh model auto-injects and loads from saved directory
    fresh = _MiniTransformerBlock(d_model=64, d_ff=128)
    m2, u2 = load_quantum_adapter(fresh, ckpt_dir, strict=True)
    assert m2 == [] and u2 == []
    assert adapter_summary(fresh).adapter_modules == ("q_proj", "v_proj", "o_proj")


def test_bfloat16_amp_and_post_training_compress_linear_layers() -> None:
    torch.manual_seed(9)
    model = _MiniTransformerBlock(d_model=64, d_ff=128)
    inject_quantum_adapters(
        model,
        method="mpo_lora",
        target_modules=("q_proj", "v_proj"),
        bond_dim=4,
    )
    x = torch.randn(2, 4, 64)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = model(x)
    assert y.shape == (2, 4, 64)
    assert torch.isfinite(y).all()

    # Post-training TT-SVD compression on MLP projections
    model2 = _MiniTransformerBlock(d_model=64, d_ff=128)
    comp = compress_linear_layers(
        model2, target_modules=("up_proj", "down_proj"), bond_dim=6, n_modes=3
    )
    assert comp.compressed_modules == ("up_proj", "down_proj")
    assert comp.compression_ratio > 1.5
    assert 0.0 <= comp.mean_relative_frobenius_error <= 1.0
    assert model2(x).shape == (2, 4, 64)


def test_ecosystem_validation_errors() -> None:
    with pytest.raises(ValidationError):
        QuantumAdapterConfig(method="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        QuantumAdapterConfig(bond_dim=0)
    with pytest.raises(ValidationError):
        QuantumAdapterConfig(alpha=-1.0)
    with pytest.raises(ValidationError):
        QuantumAdapterConfig(dropout=1.0)
    with pytest.raises(ValidationError):
        QuantumAdapterConfig(butterfly_block_size=12)
    with pytest.raises(ValidationError):
        inject_quantum_adapters("not_a_module")
    with pytest.raises(ValidationError):
        MPOLoRALinear("not_a_linear")
    with pytest.raises(ValidationError):
        ButterflyOFTLinear("not_a_linear")


def test_torch_compile_and_idempotent_merge_unmerge() -> None:
    torch.manual_seed(11)
    x = torch.randn(2, 4, 64)
    mpo = MPOLoRALinear(nn.Linear(64, 64), bond_dim=4)
    oft = ButterflyOFTLinear(nn.Linear(64, 64), block_size=16)

    c_mpo = torch.compile(mpo, backend="aot_eager")
    c_oft = torch.compile(oft, backend="aot_eager")
    y1 = c_mpo(x)
    y2 = c_oft(x)
    assert torch.allclose(y1, mpo(x), atol=1e-5)
    assert torch.allclose(y2, oft(x), atol=1e-5)
    y1.sum().backward()
    y2.sum().backward()

    # Idempotent merge/unmerge on a model
    model = _MiniTransformerBlock(d_model=32, d_ff=64)
    inject_quantum_adapters(model, method="butterfly_oft", target_modules=("q_proj",), butterfly_block_size=8)
    with torch.no_grad():
        for a in model.q_proj.stage_angles:
            a.fill_(0.2)
    w_orig = model.q_proj.base_layer.weight.detach().clone()
    assert merge_quantum_adapters(model) == 1
    w_merged = model.q_proj.base_layer.weight.detach().clone()
    assert merge_quantum_adapters(model) == 1
    assert torch.allclose(model.q_proj.base_layer.weight, w_merged)
    assert unmerge_quantum_adapters(model) == 1
    assert torch.allclose(model.q_proj.base_layer.weight, w_orig, atol=1e-6)


def test_compress_linear_layers_skips_injected_adapter_base_layers():
    torch = pytest.importorskip("torch")
    from openqml.qml.ecosystem import (
        ButterflyOFTLinear,
        MPOLinear,
        MPOLoRALinear,
        QuantumAdapterConfig,
        compress_linear_layers,
        inject_quantum_adapters,
    )

    class ToyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(32, 32)
            self.up_proj = torch.nn.Linear(32, 32)

    for method, expected_name in (("mpo_lora", "MPOLoRALinear"), ("butterfly_oft", "ButterflyOFTLinear")):
        model = ToyBlock()
        inject_quantum_adapters(model, QuantumAdapterConfig(method=method, target_modules=("q_proj",)))
        report = compress_linear_layers(model, bond_dim=4)
        assert report.compressed_modules == ("up_proj",)
        assert type(model.q_proj).__name__ == expected_name
        assert isinstance(model.q_proj.base_layer, torch.nn.Linear)
        assert type(model.up_proj).__name__ == "MPOLinear"
        x = torch.randn(2, 32)
        y1 = model.q_proj(x)
        model.q_proj.merge()
        y2 = model.q_proj(x)
        model.q_proj.unmerge()
        assert torch.allclose(y1, y2, atol=1e-5)


def test_load_adapter_state_dict_while_merged_updates_weights_and_preserves_unmerge(tmp_path):
    torch = pytest.importorskip("torch")
    from openqml.qml.ecosystem import (
        QuantumAdapterConfig,
        extract_adapter_state_dict,
        inject_quantum_adapters,
        load_adapter_state_dict,
        load_quantum_adapter,
        merge_quantum_adapters,
        save_quantum_adapter,
        unmerge_quantum_adapters,
    )

    for method in ("mpo_lora", "butterfly_oft"):
        torch.manual_seed(7)
        model = torch.nn.Sequential(torch.nn.Linear(16, 16))
        w_orig = model[0].weight.detach().clone()
        cfg = QuantumAdapterConfig(method=method, bond_dim=4, butterfly_block_size=8)
        inject_quantum_adapters(model, cfg)
        x = torch.randn(3, 16)

        with torch.no_grad():
            for p in model[0].parameters():
                if p.requires_grad:
                    p.fill_(0.15)
        sd_a = extract_adapter_state_dict(model)
        y_a = model(x).detach()

        with torch.no_grad():
            for p in model[0].parameters():
                if p.requires_grad:
                    p.fill_(-0.2)
        sd_b = extract_adapter_state_dict(model)
        y_b = model(x).detach()
        ckpt_b = tmp_path / f"ckpt_{method}"
        save_quantum_adapter(model, ckpt_b, config=cfg)

        load_adapter_state_dict(model, sd_a)
        merge_quantum_adapters(model)
        assert model[0].merged is True
        assert torch.allclose(model(x), y_a, atol=1e-5)

        load_adapter_state_dict(model, sd_b)
        assert model[0].merged is True
        assert torch.allclose(model(x), y_b, atol=1e-5)
        unmerge_quantum_adapters(model)
        assert torch.allclose(model[0].base_layer.weight, w_orig, atol=1e-5)

        load_adapter_state_dict(model, sd_a)
        merge_quantum_adapters(model)
        load_quantum_adapter(model, ckpt_b, strict=True)
        assert model[0].merged is True
        assert torch.allclose(model(x), y_b, atol=1e-5)
        unmerge_quantum_adapters(model)
        assert torch.allclose(model[0].base_layer.weight, w_orig, atol=1e-5)


def test_sequential_inject_preserves_previously_injected_adapter_grad():
    torch = pytest.importorskip("torch")
    from openqml.qml.ecosystem import QuantumAdapterConfig, inject_quantum_adapters

    class TwoProj(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(16, 16)
            self.v_proj = torch.nn.Linear(16, 16)

    model = TwoProj()
    rep1 = inject_quantum_adapters(
        model, QuantumAdapterConfig(method="mpo_lora", target_modules=("q_proj",), freeze_base=True)
    )
    assert rep1.replaced_modules == ("q_proj",)
    rep2 = inject_quantum_adapters(
        model, QuantumAdapterConfig(method="mpo_lora", target_modules=("q_proj",), freeze_base=True)
    )
    assert rep2.replaced_modules == ()
    assert rep2.trainable_parameters == rep1.trainable_parameters

    rep3 = inject_quantum_adapters(
        model, QuantumAdapterConfig(method="mpo_lora", target_modules=("v_proj",), freeze_base=True)
    )
    assert rep3.replaced_modules == ("v_proj",)
    assert rep3.trainable_parameters == 2 * rep1.trainable_parameters
    assert all(p.requires_grad for p in model.q_proj.mpo_cores)
    assert all(p.requires_grad for p in model.v_proj.mpo_cores)


def test_unmerge_restores_exact_base_weight_even_if_adapter_mutated_while_merged():
    torch = pytest.importorskip("torch")
    from openqml.qml.ecosystem import ButterflyOFTLinear, MPOLoRALinear

    torch.manual_seed(11)
    base1 = torch.nn.Linear(16, 16)
    w1 = base1.weight.detach().clone()
    mpo = MPOLoRALinear(base1, bond_dim=4)
    with torch.no_grad():
        mpo.mpo_cores[-1].fill_(0.1)
    mpo.merge()
    with torch.no_grad():
        mpo.mpo_cores[-1].fill_(0.5)
    mpo.unmerge()
    assert torch.allclose(mpo.base_layer.weight, w1, atol=1e-6)

    base2 = torch.nn.Linear(16, 16)
    w2 = base2.weight.detach().clone()
    oft = ButterflyOFTLinear(base2, block_size=8)
    with torch.no_grad():
        oft.stage_angles[0].fill_(0.2)
    oft.merge()
    with torch.no_grad():
        oft.stage_angles[0].fill_(-0.3)
    oft.unmerge()
    assert torch.allclose(oft.base_layer.weight, w2, atol=1e-6)


def test_standalone_root_adapter_state_dict_and_validation_edge_cases(tmp_path):
    torch = pytest.importorskip("torch")
    from openqml.errors import ValidationError
    from openqml.qml.ecosystem import (
        ButterflyOFTLinear,
        MPOLinear,
        MPOLoRALinear,
        QuantumAdapterConfig,
        extract_adapter_state_dict,
        inject_quantum_adapters,
        load_quantum_adapter,
        save_quantum_adapter,
    )

    mpo_root = MPOLoRALinear(torch.nn.Linear(16, 16), bond_dim=4)
    sd_mpo = extract_adapter_state_dict(mpo_root)
    assert len(sd_mpo) == len(mpo_root.mpo_cores)
    save_quantum_adapter(mpo_root, tmp_path / "root_mpo")
    load_quantum_adapter(mpo_root, tmp_path / "root_mpo", strict=True)

    oft_root = ButterflyOFTLinear(torch.nn.Linear(16, 16), block_size=8)
    sd_oft = extract_adapter_state_dict(oft_root)
    assert len(sd_oft) == len(oft_root.stage_angles)

    # Zero-batch wrong last dimension must raise ValidationError
    layer = MPOLinear(16, 12, bond_dim=4)
    with pytest.raises(ValidationError, match="last dimension"):
        layer(torch.zeros(0, 7))

    # Invalid regex in target_modules must raise ValidationError
    model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    with pytest.raises(ValidationError, match="Invalid regex"):
        inject_quantum_adapters(model, QuantumAdapterConfig(target_modules=("[unterminated",)))

    # Malformed adapter checkpoints and non-Module inputs must raise ValidationError
    with pytest.raises(ValidationError, match="torch.nn.Module"):
        load_quantum_adapter("not_a_module", tmp_path / "root_mpo")

    bad_json_dir = tmp_path / "bad_json"
    bad_json_dir.mkdir()
    (bad_json_dir / "adapter_config.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValidationError, match="Malformed"):
        load_quantum_adapter(model, bad_json_dir)

    bad_keys_dir = tmp_path / "bad_keys"
    bad_keys_dir.mkdir()
    (bad_keys_dir / "adapter_model.pt").write_bytes(b"placeholder")
    (bad_keys_dir / "adapter_config.json").write_text(
        '{"config": {"unknown_key": 1}, "weights_file": "adapter_model.pt"}',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="Invalid adapter config"):
        load_quantum_adapter(model, bad_keys_dir)
