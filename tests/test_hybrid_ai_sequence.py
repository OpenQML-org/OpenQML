"""Tests for OpenQML PyTorch long-sequence SSM, Nyström attention, and hybrid Transformer blocks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from openqml.errors import ValidationError

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from openqml.qml import ecosystem_sequence  # noqa: E402
from openqml.qml.ecosystem_sequence import (  # noqa: E402
    HybridQuantumTransformerBlock,
    TorchQuantumNystromAttention,
    TorchUnitarySpectralSSM,
)


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    return env


def test_ecosystem_sequence_imports_are_strictly_lazy() -> None:
    code = "\n".join(
        [
            "import sys, openqml, openqml.qml, openqml.qml.ecosystem_sequence",
            "assert 'torch' not in sys.modules",
            "names = dir(openqml.qml.ecosystem_sequence)",
            "assert 'TorchUnitarySpectralSSM' in names",
            "assert 'TorchQuantumNystromAttention' in names",
            "assert 'HybridQuantumTransformerBlock' in names",
            "assert 'torch' not in sys.modules",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=_subprocess_env(),
    )
    assert proc.returncode == 0, proc.stderr


def test_ecosystem_sequence_missing_torch_raises_import_error() -> None:
    code = "\n".join(
        [
            "import sys",
            "sys.modules['torch'] = None",
            "import openqml.qml.ecosystem_sequence as mod",
            "try:",
            "    _ = mod.TorchUnitarySpectralSSM",
            "    raise SystemExit('expected ImportError')",
            "except ImportError as exc:",
            "    assert 'PyTorch' in str(exc)",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=_subprocess_env(),
    )
    assert proc.returncode == 0, proc.stderr


def test_exported_symbols_and_subclass_identity() -> None:
    assert set(ecosystem_sequence.__all__) == {
        "HybridQuantumTransformerBlock",
        "TorchQuantumNystromAttention",
        "TorchUnitarySpectralSSM",
    }
    assert issubclass(TorchUnitarySpectralSSM, nn.Module)
    assert issubclass(TorchQuantumNystromAttention, nn.Module)
    assert issubclass(HybridQuantumTransformerBlock, nn.Module)


# ---------------------------------------------------------------------------
# TorchUnitarySpectralSSM
# ---------------------------------------------------------------------------


def test_unitary_ssm_forward_vs_step_exact_parity_zero_and_nonzero_state() -> None:
    torch.manual_seed(7)
    d_model, d_state, bsz, seq_len = 16, 32, 3, 40
    ssm = TorchUnitarySpectralSSM(d_model, d_state=d_state, dropout=0.0).eval()
    x = torch.randn(bsz, seq_len, d_model, dtype=torch.float32)

    # Zero initial state
    y_par, state_par = ssm(x, state=None, return_state=True)
    assert y_par.shape == (bsz, seq_len, d_model)
    assert state_par.shape == (bsz, d_state)
    assert state_par.dtype == torch.complex64

    h = None
    step_outs = []
    for t in range(seq_len):
        y_t, h = ssm.step(x[:, t, :], state=h)
        step_outs.append(y_t)
    y_rec = torch.stack(step_outs, dim=1)

    max_err = (y_par - y_rec).abs().max().item()
    state_err = (state_par - h).abs().max().item()
    assert max_err < 1e-5, f"forward vs step max error {max_err}"
    assert state_err < 1e-5, f"final state max error {state_err}"

    # Non-zero complex64 initial state
    init_h = torch.complex(
        torch.randn(bsz, d_state, dtype=torch.float32),
        torch.randn(bsz, d_state, dtype=torch.float32),
    )
    y_par2, state_par2 = ssm(x, state=init_h, return_state=True)
    h2 = init_h.clone()
    step_outs2 = []
    for t in range(seq_len):
        y_t, h2 = ssm.step(x[:, t, :], state=h2)
        step_outs2.append(y_t)
    y_rec2 = torch.stack(step_outs2, dim=1)

    assert (y_par2 - y_rec2).abs().max().item() < 1e-5
    assert (state_par2 - h2).abs().max().item() < 1e-5


def test_unitary_ssm_spectral_radius_strictly_bounded() -> None:
    ssm = TorchUnitarySpectralSSM(16, d_state=32, damping_floor=1e-3)
    assert 0.0 < ssm.spectral_radius() < 1.0

    with torch.no_grad():
        ssm.raw_gamma.fill_(-100.0)
        ssm.log_dt.fill_(-100.0)
    assert ssm.spectral_radius() < 1.0

    ssm_bi = TorchUnitarySpectralSSM(16, d_state=32, bidirectional=True)
    assert 0.0 < ssm_bi.spectral_radius() < 1.0


def test_unitary_ssm_long_sequence_stability() -> None:
    torch.manual_seed(11)
    ssm = TorchUnitarySpectralSSM(32, d_state=64)
    x = torch.randn(2, 1024, 32)
    y, final_state = ssm(x, return_state=True)
    assert y.shape == (2, 1024, 32)
    assert torch.isfinite(y).all()
    assert torch.isfinite(final_state.real).all() and torch.isfinite(final_state.imag).all()
    assert y.norm().item() < 1e4 * x.norm().item()


def test_unitary_ssm_zero_causal_leakage_and_bidirectional_context() -> None:
    torch.manual_seed(13)
    ssm = TorchUnitarySpectralSSM(16, d_state=24, bidirectional=False).eval()
    x1 = torch.randn(2, 32, 16)
    x2 = x1.clone()
    split = 15
    x2[:, split + 1 :, :] = torch.randn_like(x2[:, split + 1 :, :]) * 5.0

    # Parallel FFT causal path: zero structural leakage (within float32 FFT rounding ~1e-6)
    y1 = ssm(x1)
    y2 = ssm(x2)
    assert (y1[:, : split + 1, :] - y2[:, : split + 1, :]).abs().max().item() < 1e-5

    # Autoregressive step() path: exact bit-for-bit 0.0 difference on prefix
    h1 = h2 = None
    for t in range(split + 1):
        out1, h1 = ssm.step(x1[:, t, :], state=h1)
        out2, h2 = ssm.step(x2[:, t, :], state=h2)
        assert (out1 - out2).abs().max().item() == 0.0

    # Bidirectional model mixes future tokens and rejects step()
    ssm_bi = TorchUnitarySpectralSSM(16, d_state=24, bidirectional=True).eval()
    yb1 = ssm_bi(x1)
    yb2 = ssm_bi(x2)
    assert (yb1[:, : split + 1, :] - yb2[:, : split + 1, :]).abs().max().item() > 1e-4
    with pytest.raises(ValidationError):
        ssm_bi.step(x1[:, 0, :])


def test_unitary_ssm_gradients_and_training_step() -> None:
    torch.manual_seed(17)
    ssm = TorchUnitarySpectralSSM(16, d_state=24)
    opt = torch.optim.Adam(ssm.parameters(), lr=1e-2)
    x = torch.randn(4, 24, 16)
    target = torch.zeros_like(x)

    loss_start = None
    loss_end = None
    for step_idx in range(8):
        opt.zero_grad()
        y = ssm(x)
        loss = (y - target).pow(2).mean()
        if step_idx == 0:
            loss_start = loss.item()
        loss.backward()
        for name, param in ssm.named_parameters():
            assert param.grad is not None, f"missing grad for {name}"
            assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"
        opt.step()
        loss_end = loss.item()

    assert loss_start is not None and loss_end is not None
    assert loss_end < loss_start
    assert ssm.spectral_radius() < 1.0


def test_unitary_ssm_bfloat16_amp_and_torch_compile() -> None:
    torch.manual_seed(19)
    ssm = TorchUnitarySpectralSSM(16, d_state=24)
    x = torch.randn(2, 32, 16, requires_grad=True)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_amp = ssm(x)
        assert y_amp.dtype == torch.bfloat16
        loss = y_amp.float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(y_amp.float()).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    compiled = torch.compile(ssm, backend="aot_eager")
    x_c = torch.randn(2, 32, 16, requires_grad=True)
    y_c = compiled(x_c)
    y_ref = ssm(x_c.detach())
    assert torch.allclose(y_c.detach(), y_ref, atol=1e-5)
    y_c.pow(2).mean().backward()
    assert x_c.grad is not None and torch.isfinite(x_c.grad).all()


# ---------------------------------------------------------------------------
# TorchQuantumNystromAttention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("seq_len", [8, 32, 64])
def test_nystrom_attention_shapes_and_gradients(causal: bool, seq_len: int) -> None:
    torch.manual_seed(23)
    attn = TorchQuantumNystromAttention(d_model=32, num_heads=4, num_landmarks=16, causal=causal)
    x = torch.randn(2, seq_len, 32, requires_grad=True)
    y = attn(x)
    assert y.shape == (2, seq_len, 32)
    assert torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in attn.named_parameters():
        assert p.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"


@pytest.mark.parametrize("seq_len,split", [(48, 20), (300, 260)])
def test_nystrom_attention_causal_zero_leakage(seq_len: int, split: int) -> None:
    torch.manual_seed(29)
    attn = TorchQuantumNystromAttention(
        d_model=32, num_heads=4, num_landmarks=16, causal=True
    ).eval()
    x1 = torch.randn(2, seq_len, 32)
    x2 = x1.clone()
    x2[:, split + 1 :, :] = torch.randn_like(x2[:, split + 1 :, :]) * 10.0

    y1 = attn(x1)
    y2 = attn(x2)
    assert (y1[:, : split + 1, :] - y2[:, : split + 1, :]).abs().max().item() == 0.0


@pytest.mark.parametrize("causal", [False, True])
def test_nystrom_attention_long_sequence_and_amp_compile(causal: bool) -> None:
    torch.manual_seed(31)
    attn = TorchQuantumNystromAttention(d_model=64, num_heads=8, num_landmarks=32, causal=causal)
    x_long = torch.randn(2, 512, 64)
    y_long = attn(x_long)
    assert y_long.shape == (2, 512, 64)
    assert torch.isfinite(y_long).all()

    # bfloat16 AMP
    x_amp = torch.randn(2, 64, 64, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_amp = attn(x_amp)
        assert y_amp.dtype == torch.bfloat16
        loss = y_amp.float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(y_amp.float()).all()
    assert x_amp.grad is not None and torch.isfinite(x_amp.grad).all()

    # torch.compile(backend="aot_eager")
    compiled = torch.compile(attn, backend="aot_eager")
    x_c = torch.randn(2, 48, 64, requires_grad=True)
    y_c = compiled(x_c)
    y_ref = attn(x_c.detach())
    assert torch.allclose(y_c.detach(), y_ref, atol=1e-5)
    y_c.pow(2).mean().backward()
    assert x_c.grad is not None and torch.isfinite(x_c.grad).all()


# ---------------------------------------------------------------------------
# HybridQuantumTransformerBlock
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mixer", ["ssm", "nystrom"])
@pytest.mark.parametrize("ffn", ["mpo", "standard"])
@pytest.mark.parametrize("causal", [True, False])
def test_hybrid_block_all_combinations(mixer: str, ffn: str, causal: bool) -> None:
    torch.manual_seed(37)
    block = HybridQuantumTransformerBlock(
        d_model=32,
        mixer=mixer,
        ffn=ffn,
        d_state=24,
        num_heads=4,
        num_landmarks=16,
        causal=causal,
        ffn_mult=4,
        mpo_bond_dim=4,
        dropout=0.0,
    )
    x = torch.randn(2, 24, 32, requires_grad=True)
    y = block(x)
    assert y.shape == (2, 24, 32)
    assert torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("ffn", ["mpo", "standard"])
def test_hybrid_block_ssm_step_vs_forward_parity(ffn: str) -> None:
    torch.manual_seed(41)
    block = HybridQuantumTransformerBlock(
        d_model=32,
        mixer="ssm",
        ffn=ffn,
        d_state=24,
        causal=True,
        ffn_mult=2,
        mpo_bond_dim=4,
        dropout=0.0,
    ).eval()
    bsz, seq_len = 2, 20
    x = torch.randn(bsz, seq_len, 32)
    init_state = torch.complex(torch.randn(bsz, 24), torch.randn(bsz, 24))

    y_par, state_par = block(x, state=init_state, return_state=True)
    h = init_state.clone()
    outs = []
    for t in range(seq_len):
        y_t, h = block.step(x[:, t, :], state=h)
        outs.append(y_t)
    y_rec = torch.stack(outs, dim=1)

    assert (y_par - y_rec).abs().max().item() < 1e-5
    assert (state_par - h).abs().max().item() < 1e-5


def test_hybrid_block_mpo_parameter_compression() -> None:
    block_mpo = HybridQuantumTransformerBlock(
        d_model=64, mixer="ssm", ffn="mpo", ffn_mult=4, mpo_bond_dim=4
    )
    block_std = HybridQuantumTransformerBlock(d_model=64, mixer="ssm", ffn="standard", ffn_mult=4)
    params_mpo = sum(p.numel() for p in block_mpo.parameters())
    params_std = sum(p.numel() for p in block_std.parameters())
    assert params_mpo < params_std


@pytest.mark.parametrize("mixer", ["ssm", "nystrom"])
def test_hybrid_block_multistep_training_loss_decreases(mixer: str) -> None:
    torch.manual_seed(43)
    block = HybridQuantumTransformerBlock(
        d_model=32,
        mixer=mixer,
        ffn="mpo",
        d_state=24,
        num_heads=4,
        num_landmarks=16,
        causal=True,
        ffn_mult=2,
        mpo_bond_dim=4,
    )
    opt = torch.optim.Adam(block.parameters(), lr=1e-2)
    x = torch.randn(4, 24, 32)
    target = torch.tanh(x)

    losses = []
    for _ in range(10):
        opt.zero_grad()
        y = block(x)
        loss = (y - target).pow(2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


def test_sequence_adversarial_stability_fp64_and_state_validation():
    torch = pytest.importorskip("torch")
    from openqml.errors import ValidationError
    from openqml.qml.ecosystem_sequence import (
        HybridQuantumTransformerBlock,
        TorchQuantumNystromAttention,
        TorchUnitarySpectralSSM,
    )

    # 1. Bidirectional Nystrom stability on large-magnitude float16 & float32 inputs
    torch.manual_seed(0)
    attn_fp16 = TorchQuantumNystromAttention(32, num_heads=4, num_landmarks=8, causal=False).half()
    x16 = (torch.randn(2, 16, 32, dtype=torch.float16) * 100.0).requires_grad_(True)
    y16 = attn_fp16(x16)
    assert torch.isfinite(y16).all()
    y16.float().sum().backward()
    assert torch.isfinite(x16.grad).all()

    # 2. (B=0, T=0, return_state=True) succeeds cleanly
    ssm = TorchUnitarySpectralSSM(16, d_state=8)
    y_empty, s_empty = ssm(torch.randn(0, 0, 16), return_state=True)
    assert y_empty.shape == (0, 0, 16)
    assert s_empty.shape == (0, 8) and s_empty.is_complex()

    # 3. Non-complex state & bidirectional state misuse raise ValidationError
    with pytest.raises(ValidationError, match="complex"):
        ssm.init_state(2, dtype=torch.float32)
    with pytest.raises(ValidationError, match="complex"):
        ssm(torch.randn(2, 4, 16), state=torch.zeros(2, 8, dtype=torch.float32))
    with pytest.raises(ValidationError, match="complex"):
        ssm.step(torch.randn(2, 16), state=torch.zeros(2, 8, dtype=torch.float32))

    ssm_bi = TorchUnitarySpectralSSM(16, d_state=8, bidirectional=True)
    with pytest.raises(ValidationError):
        ssm_bi.init_state(2)
    with pytest.raises(ValidationError):
        ssm_bi(torch.randn(2, 4, 16), state="invalid")
    with pytest.raises(ValidationError):
        ssm_bi(torch.randn(2, 4, 16), return_state=True)

    # 4. float64 preserves double precision and complex128 state
    ssm64 = TorchUnitarySpectralSSM(16, d_state=8).double().eval()
    x64 = torch.randn(2, 6, 16, dtype=torch.float64)
    y_fwd, s_fwd = ssm64(x64, return_state=True)
    assert y_fwd.dtype == torch.float64 and s_fwd.dtype == torch.complex128
    s_cur = None
    ys = []
    for t in range(6):
        yt, s_cur = ssm64.step(x64[:, t, :], state=s_cur)
        ys.append(yt)
    y_step = torch.stack(ys, dim=1)
    assert torch.max(torch.abs(y_fwd - y_step)).item() < 1e-12
    assert torch.max(torch.abs(s_fwd - s_cur)).item() < 1e-12

    # 5. spectral_radius strictly < 1.0 even for tiny damping_floor / dt_min
    ssm_tiny = TorchUnitarySpectralSSM(8, d_state=4, damping_floor=1e-10, dt_min=1e-10, dt_max=1e-9)
    assert ssm_tiny.spectral_radius() < 1.0

    # 6. HybridQuantumTransformerBlock shape & state validation
    blk_nys = HybridQuantumTransformerBlock(16, mixer="nystrom", num_heads=4)
    with pytest.raises(ValidationError):
        blk_nys(torch.randn(2, 4, 12))
    with pytest.raises(ValidationError):
        blk_nys(torch.randn(2, 4, 16), state="invalid")
    with pytest.raises(ValidationError):
        blk_nys(torch.randn(2, 4, 16), return_state=True)
