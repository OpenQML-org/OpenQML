"""Tests for end-to-end hybrid quantum-classical PyTorch AI architectures."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from openqml.errors import ValidationError  # noqa: E402
from openqml.qml.ecosystem_advanced import MPOQuantizedLoRALinear, analyze_hybrid_model  # noqa: E402
from openqml.qml.ecosystem_models import (  # noqa: E402
    HybridLMConfig,
    HybridQuantumLM,
    HybridQuantumTimeSeriesForecaster,
)


def test_lazy_import_does_not_load_torch() -> None:
    """Importing openqml.qml.ecosystem_models and using HybridLMConfig never loads torch."""
    env = os.environ.copy()
    src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path

    code = (
        "import sys\n"
        "import openqml.qml.ecosystem_models as m\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported'\n"
        "cfg = m.HybridLMConfig(vocab_size=64, d_model=32, n_layers=2, num_heads=4)\n"
        "assert cfg.vocab_size == 64\n"
        "assert m.__all__ == ['HybridLMConfig', 'HybridQuantumLM', "
        "'HybridQuantumTimeSeriesForecaster']\n"
        "assert 'torch' not in sys.modules, 'torch was imported during config creation'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_hybrid_lm_config_validation() -> None:
    """HybridLMConfig validates all fields with ValidationError."""
    cfg = HybridLMConfig(vocab_size=128, d_model=64, n_layers=3, num_heads=4)
    assert cfg.layer_mixer_type(0) == "ssm"
    assert cfg.layer_mixer_type(1) == "ssm"
    assert cfg.layer_mixer_type(2) == "nystrom"
    assert not cfg.is_all_ssm

    ssm_cfg = HybridLMConfig(
        vocab_size=128, d_model=30, n_layers=2, num_heads=8, layer_pattern=("ssm",)
    )
    assert ssm_cfg.is_all_ssm

    with pytest.raises(ValidationError):
        HybridLMConfig(vocab_size=0)
    with pytest.raises(ValidationError):
        HybridLMConfig(vocab_size=64, layer_pattern=())
    with pytest.raises(ValidationError):
        HybridLMConfig(vocab_size=64, layer_pattern=("ssm", "invalid"))
    with pytest.raises(ValidationError):
        HybridLMConfig(vocab_size=64, d_model=30, num_heads=8, layer_pattern=("ssm", "nystrom"))
    with pytest.raises(ValidationError):
        HybridLMConfig(vocab_size=64, ffn_type="unknown")
    with pytest.raises(ValidationError):
        HybridLMConfig(vocab_size=64, num_experts=2, top_k=3)
    with pytest.raises(ValidationError):
        HybridLMConfig(vocab_size=64, dropout=1.0)
    with pytest.raises(ValidationError):
        HybridLMConfig(vocab_size=64, tie_embeddings="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("layer_pattern", "ffn_type", "tie_embeddings"),
    [
        (("ssm",), "mpo", True),
        (("ssm", "nystrom"), "mpo", True),
        (("ssm", "nystrom"), "butterfly_moe", True),
        (("ssm",), "butterfly_moe", False),
        (("ssm", "nystrom"), "standard", False),
    ],
)
def test_hybrid_quantum_lm_configs_forward_and_tying(
    layer_pattern: tuple[str, ...],
    ffn_type: str,
    tie_embeddings: bool,
) -> None:
    """HybridQuantumLM runs cleanly across all mixer patterns and FFN types."""
    torch.manual_seed(7)
    cfg = HybridLMConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        d_state=16,
        num_heads=4,
        num_landmarks=8,
        ffn_mult=2,
        mpo_bond_dim=4,
        layer_pattern=layer_pattern,
        ffn_type=ffn_type,
        num_experts=4,
        top_k=2,
        tie_embeddings=tie_embeddings,
    )
    model = HybridQuantumLM(cfg)
    if tie_embeddings:
        assert model.lm_head.weight is model.token_emb.weight
    else:
        assert model.lm_head.weight is not model.token_emb.weight

    input_ids = torch.randint(0, cfg.vocab_size, (2, 12))
    logits = model(input_ids)
    assert logits.shape == (2, 12, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    labels = torch.randint(0, cfg.vocab_size, (2, 12))
    total_loss, loss_logits, aux_loss = model.compute_loss(input_ids, labels)
    assert loss_logits.shape == (2, 12, cfg.vocab_size)
    assert torch.isfinite(total_loss)
    if ffn_type == "butterfly_moe":
        assert float(aux_loss.item()) > 0.0
    else:
        assert float(aux_loss.item()) == 0.0


@pytest.mark.parametrize("ffn_type", ["mpo", "butterfly_moe"])
def test_hybrid_quantum_lm_training_loss_decreases(ffn_type: str) -> None:
    """HybridQuantumLM compute_loss decreases over 10 AdamW steps."""
    torch.manual_seed(42)
    cfg = HybridLMConfig(
        vocab_size=32,
        d_model=32,
        n_layers=2,
        d_state=16,
        num_heads=4,
        num_landmarks=8,
        ffn_mult=2,
        mpo_bond_dim=4,
        layer_pattern=("ssm", "nystrom"),
        ffn_type=ffn_type,
        num_experts=4,
        top_k=2,
    )
    model = HybridQuantumLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-2)

    tokens = torch.randint(0, cfg.vocab_size, (4, 17))
    input_ids = tokens[:, :-1]
    labels = tokens[:, 1:]

    losses: list[float] = []
    for _ in range(10):
        opt.zero_grad()
        loss, _, _ = model.compute_loss(input_ids, labels)
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()

    assert losses[-1] < losses[0], (
        f"Expected loss decrease; got {losses[0]:.4f} -> {losses[-1]:.4f}"
    )


@pytest.mark.parametrize("ffn_type", ["mpo", "butterfly_moe"])
def test_all_ssm_greedy_generate_exact_step_parity(ffn_type: str) -> None:
    """All-SSM generate() using O(1) step() matches full-sequence recompute identically."""
    torch.manual_seed(123)
    cfg = HybridLMConfig(
        vocab_size=48,
        d_model=32,
        n_layers=2,
        d_state=16,
        num_heads=4,
        ffn_mult=2,
        mpo_bond_dim=4,
        layer_pattern=("ssm",),
        ffn_type=ffn_type,
        num_experts=4,
        top_k=2,
    )
    model = HybridQuantumLM(cfg)
    model.eval()
    assert model.supports_recurrent_decoding

    prompt = torch.randint(0, cfg.vocab_size, (2, 6))
    max_new = 8

    fast_seq = model.generate(prompt, max_new_tokens=max_new, greedy=True)
    assert fast_seq.shape == (2, 6 + max_new)

    # Full-sequence recompute reference
    ref_seq = prompt.clone()
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(ref_seq)
            next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            ref_seq = torch.cat([ref_seq, next_tok], dim=1)

    assert torch.equal(fast_seq, ref_seq)

    # Also verify step logits match full-sequence logits numerically
    with torch.no_grad():
        full_logits = model(fast_seq)
        prefill_logits, states = model(prompt, return_states=True)
        assert torch.allclose(prefill_logits, full_logits[:, :6, :], atol=1e-5, rtol=1e-4)
        for t in range(max_new):
            step_logits, states = model.step(fast_seq[:, 6 + t], states=states)
            assert torch.allclose(step_logits, full_logits[:, 6 + t, :], atol=1e-5, rtol=1e-4)


def test_interleaved_generate_and_sampling() -> None:
    """Interleaved SSM+Nystrom LM generates via causal fallback cleanly."""
    torch.manual_seed(99)
    cfg = HybridLMConfig(
        vocab_size=40,
        d_model=32,
        n_layers=2,
        d_state=16,
        num_heads=4,
        num_landmarks=8,
        ffn_mult=2,
        layer_pattern=("ssm", "nystrom"),
        ffn_type="mpo",
    )
    model = HybridQuantumLM(cfg)
    model.eval()
    assert not model.supports_recurrent_decoding

    prompt = torch.randint(0, cfg.vocab_size, (2, 5))
    greedy_out = model.generate(prompt, max_new_tokens=6, greedy=True)
    sampled_out = model.generate(prompt, max_new_tokens=6, temperature=0.8, top_k=10, greedy=False)
    assert greedy_out.shape == (2, 11)
    assert sampled_out.shape == (2, 11)
    assert torch.equal(greedy_out[:, :5], prompt)
    assert torch.equal(sampled_out[:, :5], prompt)


def test_quantize_for_qlora_shrinks_memory_and_trains() -> None:
    """quantize_for_qlora replaces eligible nn.Linear layers, shrinks memory, and trains."""
    torch.manual_seed(17)
    cfg = HybridLMConfig(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        d_state=32,
        num_heads=4,
        num_landmarks=8,
        ffn_mult=2,
        layer_pattern=("ssm", "nystrom"),
        ffn_type="standard",
        tie_embeddings=True,
    )
    model = HybridQuantumLM(cfg)
    before = analyze_hybrid_model(model)

    n_quantized = model.quantize_for_qlora(bond_dim=4, block_size=64, quant_type="nf4")
    # Layer 0 (ssm): in_proj + gate/up/down = 4; Layer 1 (nystrom): q/k/v/out + gate/up/down = 7
    # lm_head is tied -> excluded
    assert n_quantized == 11
    assert model.lm_head.weight is model.token_emb.weight
    assert isinstance(model.layers[0].mixer.in_proj, MPOQuantizedLoRALinear)

    after = analyze_hybrid_model(model)
    assert after.total_memory_bytes < before.total_memory_bytes
    assert after.quantized_weight_elements > 0

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
    )
    tokens = torch.randint(0, cfg.vocab_size, (2, 13))
    losses: list[float] = []
    for _ in range(6):
        opt.zero_grad()
        loss, _, _ = model.compute_loss(tokens[:, :-1], tokens[:, 1:])
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()

    assert losses[-1] < losses[0]
    mpo_grads = [
        p.grad
        for mod in model.modules()
        if isinstance(mod, MPOQuantizedLoRALinear)
        for p in mod.mpo_cores
    ]
    assert mpo_grads and any(g is not None and torch.isfinite(g).all() for g in mpo_grads)


def test_hybrid_quantum_lm_bfloat16_amp() -> None:
    """HybridQuantumLM supports bfloat16 CPU autocast forward and backward."""
    torch.manual_seed(21)
    cfg = HybridLMConfig(
        vocab_size=48,
        d_model=32,
        n_layers=2,
        d_state=16,
        num_heads=4,
        num_landmarks=8,
        ffn_mult=2,
        layer_pattern=("ssm", "nystrom"),
        ffn_type="butterfly_moe",
        num_experts=4,
        top_k=2,
    )
    model = HybridQuantumLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 10))
    labels = torch.randint(0, cfg.vocab_size, (2, 10))

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss, logits, aux_loss = model.compute_loss(input_ids, labels)

    assert logits.shape == (2, 10, cfg.vocab_size)
    assert torch.isfinite(loss)
    assert torch.isfinite(aux_loss)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )


def test_hybrid_quantum_lm_meta_device() -> None:
    """HybridQuantumLM instantiates and traces output shapes cleanly on meta device."""
    cfg = HybridLMConfig(
        vocab_size=1024,
        d_model=64,
        n_layers=2,
        d_state=32,
        num_heads=4,
        num_landmarks=16,
        ffn_mult=2,
        mpo_bond_dim=4,
        layer_pattern=("ssm", "nystrom"),
        ffn_type="mpo",
    )
    with torch.device("meta"):
        model = HybridQuantumLM(cfg)
        meta_ids = torch.empty((2, 16), dtype=torch.long)
        meta_logits = model(meta_ids)

    assert meta_logits.device.type == "meta"
    assert meta_logits.shape == (2, 16, 1024)
    assert all(p.device.type == "meta" for p in model.parameters())


@pytest.mark.parametrize("use_moe", [True, False])
def test_timeseries_forecaster_shapes_positive_std_and_spectrum(use_moe: bool) -> None:
    """HybridQuantumTimeSeriesForecaster outputs (mean, std) with std > 0 and |lambda| < 1."""
    torch.manual_seed(5)
    model = HybridQuantumTimeSeriesForecaster(
        in_features=6,
        out_features=3,
        d_model=32,
        n_layers=2,
        d_state=16,
        pred_len=12,
        use_moe=use_moe,
        num_experts=4,
        top_k=2,
    )
    assert model.max_spectral_radius() < 1.0

    x = torch.randn(4, 24, 6)
    mean, std = model(x)
    assert mean.shape == (4, 12, 3)
    assert std.shape == (4, 12, 3)
    assert torch.isfinite(mean).all()
    assert torch.isfinite(std).all()
    assert (std > 0.0).all()


def test_timeseries_forecaster_nll_training_decreases() -> None:
    """Gaussian NLL loss decreases over multi-step AdamW training."""
    torch.manual_seed(31)
    model = HybridQuantumTimeSeriesForecaster(
        in_features=4,
        out_features=2,
        d_model=32,
        n_layers=2,
        d_state=16,
        pred_len=8,
        use_moe=True,
        num_experts=4,
        top_k=2,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    t_in = torch.linspace(0.0, 4.0, 20).unsqueeze(0).unsqueeze(-1)
    x = torch.cat(
        [
            torch.sin(t_in),
            torch.cos(t_in),
            torch.sin(2.0 * t_in),
            torch.cos(2.0 * t_in),
        ],
        dim=-1,
    ).repeat(4, 1, 1)
    t_out = torch.linspace(4.2, 5.6, 8).unsqueeze(0).unsqueeze(-1)
    target = torch.cat([torch.sin(t_out), torch.cos(t_out)], dim=-1).repeat(4, 1, 1)

    losses: list[float] = []
    for _ in range(12):
        opt.zero_grad()
        mean, std, aux_loss = model(x, return_aux_loss=True)
        nll = model.gaussian_nll_loss(mean, std, target)
        loss = nll + 0.01 * aux_loss
        losses.append(float(nll.item()))
        loss.backward()
        opt.step()

    assert losses[-1] < losses[0], f"Expected NLL decrease; got {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_timeseries_forecaster_bfloat16_amp() -> None:
    """HybridQuantumTimeSeriesForecaster supports bfloat16 CPU autocast."""
    torch.manual_seed(11)
    model = HybridQuantumTimeSeriesForecaster(
        in_features=5,
        out_features=2,
        d_model=32,
        n_layers=2,
        d_state=16,
        pred_len=10,
        use_moe=True,
        num_experts=4,
        top_k=2,
    )
    x = torch.randn(3, 16, 5)
    target = torch.randn(3, 10, 2)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        mean, std = model(x)
        nll = HybridQuantumTimeSeriesForecaster.gaussian_nll_loss(mean, std, target)

    assert mean.shape == (3, 10, 2)
    assert std.shape == (3, 10, 2)
    assert (std > 0.0).all()
    assert torch.isfinite(nll)
    nll.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
