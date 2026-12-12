"""Correctness and performance tests for core PyTorch ecosystem primitives."""

from __future__ import annotations

import math
import os
import statistics
import subprocess
import sys
import time

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from openqml.qml.ecosystem import (  # noqa: E402
    ButterflyOFTLinear,
    MPOLinear,
    MPOLoRALinear,
    _apply_butterfly_orthogonal,
    _build_butterfly_block_matrices,
    _contract_mpo_forward,
    _contract_mpo_forward_factorized,
    _contract_mpo_forward_materialize,
    _materialize_mpo_weight,
)


def _reference_permuted_mpo_factorized(
    x: torch.Tensor,
    cores: list[torch.Tensor],
    in_dims: tuple[int, ...],
    out_dims: tuple[int, ...],
    in_features: int,
    out_features: int,
    scale: float = 1.0,
) -> torch.Tensor:
    """Reference core-by-core MPO contraction using per-mode permute."""
    batch_shape = x.shape[:-1]
    n_rows = int(math.prod(batch_shape)) if batch_shape else 1
    h = x.reshape(n_rows, in_features)
    in_padded = int(math.prod(in_dims))
    if in_padded > in_features:
        h = F.pad(h, (0, in_padded - in_features))

    out_prod = 1
    rem_in = in_padded
    h = h.reshape(n_rows, rem_in, 1, 1)
    for core, o_k, i_k in zip(cores, out_dims, in_dims, strict=True):
        c = core.to(device=h.device, dtype=h.dtype)
        r_k = int(c.shape[0])
        r_next = int(c.shape[3])
        next_rem = rem_in // i_k
        h_2d = (
            h.reshape(n_rows, i_k, next_rem, out_prod, r_k)
            .permute(0, 2, 3, 4, 1)
            .reshape(n_rows * next_rem * out_prod, r_k * i_k)
        )
        c_2d = c.permute(0, 2, 1, 3).reshape(r_k * i_k, o_k * r_next)
        h = torch.matmul(h_2d, c_2d)
        out_prod *= o_k
        rem_in = next_rem
        h = h.reshape(n_rows, rem_in, out_prod, r_next)

    out_padded = int(math.prod(out_dims))
    y = h.reshape(n_rows, out_padded)
    if out_padded > out_features:
        y = y[:, :out_features]
    y = y.reshape(*batch_shape, out_features)
    return y * scale if scale != 1.0 else y


def _reference_einsum_mpo_weight(
    cores: list[torch.Tensor],
    in_dims: tuple[int, ...],
    out_dims: tuple[int, ...],
    in_features: int,
    out_features: int,
    scale: float = 1.0,
) -> torch.Tensor:
    """Reference dense weight materialization via sequential einsum."""
    acc = cores[0]
    for core in cores[1:]:
        acc = torch.einsum("...r,roik->...oik", acc, core)
    acc = acc.squeeze(0).squeeze(-1)
    n_modes = len(out_dims)
    if n_modes > 1:
        perm = tuple(range(0, 2 * n_modes, 2)) + tuple(range(1, 2 * n_modes, 2))
        acc = acc.permute(perm)
    dense = acc.reshape(int(math.prod(out_dims)), int(math.prod(in_dims)))
    dense = dense[:out_features, :in_features].contiguous()
    return dense * scale if scale != 1.0 else dense


def _reference_sequential_butterfly(
    x: torch.Tensor,
    stage_angles: list[torch.Tensor],
    block_size: int,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Reference stage-by-stage Givens rotation butterfly."""
    dim = x.shape[-1]
    n_blocks = dim // block_size
    if n_blocks == 0 or not stage_angles:
        return x
    active_dim = n_blocks * block_size
    prefix_shape = x.shape[:-1]
    head = x[..., :active_dim].reshape(*prefix_shape, n_blocks, block_size)
    tail = x[..., active_dim:] if active_dim < dim else None

    stages = list(enumerate(stage_angles))
    if inverse:
        stages.reverse()

    for stage_idx, theta in stages:
        stride = 1 << stage_idx
        groups = block_size // (2 * stride)
        ang = theta.to(device=head.device, dtype=head.dtype)
        if inverse:
            ang = -ang
        c = torch.cos(ang)
        s = torch.sin(ang)
        view = head.reshape(*prefix_shape, n_blocks, groups, 2, stride)
        x0 = view[..., 0, :]
        x1 = view[..., 1, :]
        y0 = c * x0 - s * x1
        y1 = s * x0 + c * x1
        head = torch.stack((y0, y1), dim=-2).reshape(*prefix_shape, n_blocks, block_size)

    head = head.reshape(*prefix_shape, active_dim)
    if tail is not None:
        return torch.cat((head, tail), dim=-1)
    return head


def _median_ms(fn, *, warmup: int = 2, runs: int = 5) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


@pytest.mark.parametrize("module_name", ["openqml", "openqml.qml", "openqml.qml.ecosystem"])
def test_strict_lazy_imports_subprocess(module_name: str) -> None:
    code = (
        f"import sys, {module_name}; "
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported: {loaded}'"
    )
    env = dict(os.environ)
    src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import failed for {module_name}: {proc.stderr}"


@pytest.mark.parametrize(
    ("in_f", "out_f", "bond_dim", "n_modes", "scale"),
    [
        (8, 8, 4, 1, 1.0),
        (64, 64, 6, 2, 1.0),
        (128, 96, 8, 3, 0.35),
        (77, 53, 5, 3, 2.5),
        (256, 256, 6, 4, 0.5),
    ],
)
def test_zero_permute_mpo_forward_backward_equivalence(
    in_f: int,
    out_f: int,
    bond_dim: int,
    n_modes: int,
    scale: float,
) -> None:
    torch.manual_seed(17)
    layer = MPOLinear(in_f, out_f, bond_dim=bond_dim, n_modes=n_modes, bias=False)
    cores_ref = [c.detach().clone().requires_grad_(True) for c in layer.cores]
    cores_opt = [c.detach().clone().requires_grad_(True) for c in layer.cores]
    x_ref = torch.randn(3, 7, in_f, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)

    y_ref = _reference_permuted_mpo_factorized(
        x_ref, cores_ref, layer.in_dims, layer.out_dims, in_f, out_f, scale=scale
    )
    y_opt = _contract_mpo_forward_factorized(
        x_opt, cores_opt, layer.in_dims, layer.out_dims, in_f, out_f, scale=scale
    )
    assert (y_ref - y_opt).abs().max().item() < 1e-5

    grad_out = torch.randn_like(y_ref)
    (y_ref * grad_out).mean().backward()
    (y_opt * grad_out).mean().backward()

    assert (x_ref.grad - x_opt.grad).abs().max().item() < 1e-5
    for cr, co in zip(cores_ref, cores_opt, strict=True):
        assert (cr.grad - co.grad).abs().max().item() < 1e-5


@pytest.mark.parametrize(
    ("in_f", "out_f", "bond_dim", "scale"),
    [
        (64, 64, 6, 1.0),
        (77, 53, 5, 0.25),
        (256, 128, 8, 1.75),
    ],
)
def test_materialize_mpo_weight_mm_chain_equivalence(
    in_f: int,
    out_f: int,
    bond_dim: int,
    scale: float,
) -> None:
    torch.manual_seed(23)
    layer = MPOLinear(in_f, out_f, bond_dim=bond_dim, bias=False)
    w_ref = _reference_einsum_mpo_weight(
        list(layer.cores), layer.in_dims, layer.out_dims, in_f, out_f, scale=scale
    )
    w_opt = _materialize_mpo_weight(
        layer.cores, layer.in_dims, layer.out_dims, in_f, out_f, scale=scale
    )
    assert w_opt.shape == (out_f, in_f)
    assert (w_ref - w_opt).abs().max().item() < 1e-5


@pytest.mark.parametrize(("in_f", "out_f", "alpha"), [(128, 128, 2.0), (77, 53, 0.75)])
def test_mpo_lora_folded_scaling_grad_and_merge_equivalence(
    in_f: int,
    out_f: int,
    alpha: float,
) -> None:
    torch.manual_seed(31)
    base_ref = nn.Linear(in_f, out_f)
    base_opt = nn.Linear(in_f, out_f)
    base_opt.load_state_dict(base_ref.state_dict())

    lora_opt = MPOLoRALinear(base_opt, bond_dim=4, alpha=alpha)
    with torch.no_grad():
        lora_opt.mpo_cores[-1].normal_(0.0, 0.05)

    cores_ref = [c.detach().clone().requires_grad_(True) for c in lora_opt.mpo_cores]
    x_ref = torch.randn(4, 12, in_f, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)

    y_ref = base_ref(x_ref) + _reference_permuted_mpo_factorized(
        x_ref,
        cores_ref,
        lora_opt.in_dims,
        lora_opt.out_dims,
        in_f,
        out_f,
        scale=lora_opt.scaling,
    )
    y_opt = lora_opt(x_opt)
    assert (y_ref - y_opt).abs().max().item() < 1e-5

    grad_out = torch.randn_like(y_ref)
    (y_ref * grad_out).mean().backward()
    (y_opt * grad_out).mean().backward()
    assert (x_ref.grad - x_opt.grad).abs().max().item() < 1e-5
    for cr, co in zip(cores_ref, lora_opt.mpo_cores, strict=True):
        assert (cr.grad - co.grad).abs().max().item() < 1e-5

    # Exact merge / unmerge parity
    with torch.no_grad():
        y_pre_merge = lora_opt(x_opt.detach())
        w_orig = lora_opt.base_layer.weight.detach().clone()
    lora_opt.merge()
    with torch.no_grad():
        y_merged = lora_opt(x_opt.detach())
    assert (y_pre_merge - y_merged).abs().max().item() < 1e-5

    lora_opt.unmerge()
    assert (lora_opt.base_layer.weight - w_orig).abs().max().item() < 1e-6


@pytest.mark.parametrize(
    ("out_f", "block_size", "depth"),
    [
        (64, 4, None),
        (64, 8, None),
        (128, 16, None),
        (128, 32, None),
        (110, 16, 3),
        (96, 32, 2),
    ],
)
def test_butterfly_block_matrix_forward_backward_inverse_and_orthogonality(
    out_f: int,
    block_size: int,
    depth: int | None,
) -> None:
    torch.manual_seed(43)
    base = nn.Linear(out_f, out_f)
    boft = ButterflyOFTLinear(base, block_size=block_size, depth=depth)
    with torch.no_grad():
        for p in boft.stage_angles:
            p.normal_(0.0, 0.35)

    # Batch large enough to trigger block-matrix SO(B) fast path (n_rows >= 2 * block_size)
    n_rows = max(64, 2 * block_size + 8)
    for inverse in (False, True):
        angles_ref = [p.detach().clone().requires_grad_(True) for p in boft.stage_angles]
        angles_opt = [p.detach().clone().requires_grad_(True) for p in boft.stage_angles]
        x_ref = torch.randn(4, n_rows // 4, out_f, requires_grad=True)
        x_opt = x_ref.detach().clone().requires_grad_(True)

        y_ref = _reference_sequential_butterfly(x_ref, angles_ref, block_size, inverse=inverse)
        y_opt = _apply_butterfly_orthogonal(x_opt, angles_opt, block_size, inverse=inverse)
        assert (y_ref - y_opt).abs().max().item() < 1e-5

        grad_out = torch.randn_like(y_ref)
        (y_ref * grad_out).mean().backward()
        (y_opt * grad_out).mean().backward()

        assert (x_ref.grad - x_opt.grad).abs().max().item() < 1e-5
        for ar, ao in zip(angles_ref, angles_opt, strict=True):
            assert (ar.grad - ao.grad).abs().max().item() < 1e-5

    # Verify exact SO(B) block orthogonality and full orthogonal_matrix() parity
    blocks = _build_butterfly_block_matrices(
        boft.stage_angles, block_size, device=base.weight.device, dtype=torch.float32
    )
    eye_b = torch.eye(block_size).unsqueeze(0).expand(boft.num_blocks, -1, -1)
    assert (torch.bmm(blocks, blocks.transpose(-1, -2)) - eye_b).abs().max().item() < 1e-5
    assert (torch.linalg.det(blocks) - 1.0).abs().max().item() < 1e-5

    R_opt = boft.orthogonal_matrix()
    R_ref = _reference_sequential_butterfly(
        torch.eye(out_f), list(boft.stage_angles), block_size, inverse=False
    ).T
    assert (R_opt - R_ref).abs().max().item() < 1e-5
    assert (R_opt.T @ R_opt - torch.eye(out_f)).abs().max().item() < 1e-5

    # Verify merge / unmerge roundtrip
    x_test = torch.randn(4, 24, out_f)
    with torch.no_grad():
        y_pre = boft(x_test)
        w_orig = boft.base_layer.weight.detach().clone()
    boft.merge()
    with torch.no_grad():
        y_merged = boft(x_test)
    assert (y_pre - y_merged).abs().max().item() < 1e-5
    boft.unmerge()
    assert (boft.base_layer.weight - w_orig).abs().max().item() < 1e-5


def test_bfloat16_amp_and_meta_device_for_core_primitives() -> None:
    torch.manual_seed(59)
    mpo = MPOLinear(256, 256, bond_dim=6)
    lora = MPOLoRALinear(nn.Linear(256, 256), bond_dim=4, alpha=2.0)
    with torch.no_grad():
        lora.mpo_cores[-1].normal_(0.0, 0.02)
    boft = ButterflyOFTLinear(nn.Linear(256, 256), block_size=16)
    with torch.no_grad():
        for p in boft.stage_angles:
            p.normal_(0.0, 0.2)

    x = torch.randn(4, 32, 256, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_mpo = mpo(x)
        y_lora = lora(x)
        y_boft = boft(x)
    assert y_mpo.dtype == torch.bfloat16 and torch.isfinite(y_mpo).all()
    assert y_lora.dtype == torch.bfloat16 and torch.isfinite(y_lora).all()
    assert y_boft.dtype == torch.bfloat16 and torch.isfinite(y_boft).all()
    (y_mpo.float().mean() + y_lora.float().mean() + y_boft.float().mean()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Meta device shape tracing for all three primitives
    mpo_meta = MPOLinear(512, 512, bond_dim=8, device="meta")
    boft_meta = ButterflyOFTLinear(nn.Linear(512, 512, device="meta"), block_size=16)
    x_meta = torch.empty((4, 32, 512), device="meta")
    y_mpo_meta = mpo_meta(x_meta)
    y_boft_meta = boft_meta(x_meta)
    assert y_mpo_meta.is_meta and y_mpo_meta.shape == (4, 32, 512)
    assert y_boft_meta.is_meta and y_boft_meta.shape == (4, 32, 512)


def test_benchmark_butterfly_block_matrix_speedup() -> None:
    torch.manual_seed(71)
    base = nn.Linear(768, 768)
    boft = ButterflyOFTLinear(base, block_size=16)
    with torch.no_grad():
        for p in boft.stage_angles:
            p.normal_(0.0, 0.2)
    x = torch.randn(8, 64, 768, requires_grad=True)

    def run_ref() -> None:
        boft.zero_grad(set_to_none=True)
        x.grad = None
        _reference_sequential_butterfly(x, list(boft.stage_angles), 16).sum().backward()

    def run_opt() -> None:
        boft.zero_grad(set_to_none=True)
        x.grad = None
        _apply_butterfly_orthogonal(x, boft.stage_angles, 16).sum().backward()

    t_ref = _median_ms(run_ref, warmup=2, runs=5)
    t_opt = _median_ms(run_opt, warmup=2, runs=5)
    assert t_opt < t_ref, f"Expected block-matrix butterfly speedup: opt={t_opt:.2f}ms >= ref={t_ref:.2f}ms"


def test_benchmark_mpo_zero_permute_speedup() -> None:
    torch.manual_seed(73)
    layer = MPOLinear(2048, 2048, bond_dim=8, bias=False)
    x = torch.randn(1, 16, 2048, requires_grad=True)

    def run_materialize_ref() -> None:
        layer.zero_grad(set_to_none=True)
        x.grad = None
        _contract_mpo_forward_materialize(
            x, layer.cores, layer.in_dims, layer.out_dims, 2048, 2048
        ).sum().backward()

    def run_opt() -> None:
        layer.zero_grad(set_to_none=True)
        x.grad = None
        _contract_mpo_forward(
            x, layer.cores, layer.in_dims, layer.out_dims, 2048, 2048
        ).sum().backward()

    t_ref = _median_ms(run_materialize_ref, warmup=2, runs=5)
    t_opt = _median_ms(run_opt, warmup=2, runs=5)
    assert t_opt < t_ref, f"Expected MPO speedup: opt={t_opt:.2f}ms >= ref={t_ref:.2f}ms"
